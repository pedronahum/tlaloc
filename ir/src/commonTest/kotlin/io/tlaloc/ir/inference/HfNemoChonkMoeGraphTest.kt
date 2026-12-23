package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * NemoChonk's FFN sublayers without a checkpoint: the latent MoE (the routed branch
 * reads the block input BEFORE the mixer write, the experts run in the latent space
 * with the norm on their output, the shared branch reads after and sums in) and the
 * dense squared-ReLU FFN. Tiny random GDP+MoE and GDP+dense models: prefill/decode
 * consistency, batch equivalence, slot reuse. The MoE op's squared-ReLU/logit-bias
 * arithmetic is PjrtNemoChonkMoeTest's; the device parity of these graphs is
 * PjrtNemoChonkMoeGraphTest.
 */
class HfNemoChonkMoeGraphTest {

    private fun paramsJson(pattern: String): String = """
        {"dim": 16, "n_layers": 2, "head_dim": 8, "hidden_dim": 24,
         "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
         "vocab_size": 31, "tied_embeddings": false, "max_position_embeddings": 64,
         "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
         "hybrid_layer_pattern": "$pattern",
         "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 4, "v_head_dim": 4,
                 "conv_kernel_size": 4, "output_gate": "mamba2", "num_householder": 3,
                 "decay": {"activation": "softplus", "lower_bound": null}},
         "dsa": {"topk": 4, "n_heads": 2, "head_dim": 4, "rope_head_dim": 0, "match_nope": true,
                 "norm_eps": 1e-6, "fp8_indexer": true, "fp8_kv_cache": true, "sharing": null},
         "moe": {"num_experts": 8, "num_experts_per_tok": 2, "expert_hidden_dim": 12, "expert_latent_dim": 6,
                 "expert_latent_rms_norm": true, "num_shared_experts": 1, "routed_scale": 3.16,
                 "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true,
                 "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4"},
         "residual": {"wide_residual": {"num_residuals": 3, "write_init_scale": 0.01,
                      "retention": {"init": 0.999, "max_forget": 0.1}}},
         "mtp": {"n_layers": 0, "depth": 3, "is_moe": true, "shortcut_moe": true, "norm_strategy": "megatron"},
         "quantization": {"qformat_weight": "fp8_e4m3", "qformat_act": "fp8_e4m3",
                          "use_ue8m0_for_qscales": true, "block_size_in": 32, "block_size_out": 1}}
    """.trimIndent()

    private fun config(pattern: String): HfDecoderConfig =
        NemoChonkConfig.parse(paramsJson(pattern)).toHfDecoderConfig().copy(weightDType = F32)

    private val bs = 4
    private val context = 32

    @Test
    fun theMoeLayerCarriesTheLatentAndShortcutParts() {
        val cfg = config("MME")
        val slots = HfDecoderGraph.weightSlots(cfg).map { it.name }
        // Layer 1 is GDP+MoE: the latent projections, the stacked experts, the shared
        // expert, the shortcut reader/pre-norm, and the FFN reader/writer.
        for (s in listOf(
            "router1", "routerBias1", "routedExpertDownProj1", "routedExpertUpProj1", "routedExpertNorm1",
            "expertsGateUp1", "expertsDown1", "sharedUpProj1", "sharedDownProj1",
            "shortcutMoePreNorm1", "shortcutMoeRead1", "wideResFfnRead1", "wideResFfnWrite1", "wideResFfnRetention1",
        )) assertTrue(s in slots, "missing $s")
        val byName = HfDecoderGraph.weightSlots(cfg).associateBy { it.name }
        // The experts run in the latent space: up [E, I, latent], down [E, latent, I].
        assertEquals(listOf(8, 12, 6), byName.getValue("expertsGateUp1").type.dims)
        assertEquals(listOf(8, 6, 12), byName.getValue("expertsDown1").type.dims)
        // The shared expert's intermediate is the experts' (12), not the dense FFN's (24).
        // Slots stage the transposed Linear: up [h, I], down [I, h].
        assertEquals(listOf(16, 12), byName.getValue("sharedUpProj1").type.dims)
        assertEquals(listOf(12, 16), byName.getValue("sharedDownProj1").type.dims)
    }

    /** A tiny model's sequences over shared pools; the GDP layers keep conv/state, no extra pools. */
    private inner class Server(val cfg: HfDecoderConfig) {
        val model = cfg.toDecodeModelShape(numBlocks = 1 + 2 * (context / bs), blockSize = bs, stateSlots = 3)
        val spec = HfDecoderGraph.spec(cfg, model, DecodeBucket(1, context))
        val weights: List<FloatArray> = run {
            val rng = Random(20261223)
            HfDecoderGraph.weightSlots(cfg).map { slot ->
                val n = slot.type.dims.fold(1) { a, b -> a * b }
                when {
                    slot.name.startsWith("gdpALog") || slot.name.startsWith("gdpDtBias") -> FloatArray(n) { rng.nextFloat() - 0.5f }
                    slot.type.dims.size == 1 -> FloatArray(n) { 0.5f * (rng.nextFloat() - 0.5f) }
                    else -> FloatArray(n) { 0.9f * (rng.nextFloat() - 0.5f) }
                }
            }
        }
        val graphs = HashMap<Pair<DecodeGraphKind, Int>, DxirFunction>()
        var pools: List<FloatArray> = (0 until cfg.numLayers).filter { spec.hasPools(it) }.flatMap { l ->
            spec.poolTypesOf(l).toList().map { FloatArray(it.dims.fold(1) { a, b -> a * b }) }
        }

        inner class Seq(val slot: Int) {
            var length = 0
        }

        fun call(kind: DecodeGraphKind, batch: Int, rows: List<Pair<Seq, IntArray>>): List<FloatArray> {
            val t = if (kind == DecodeGraphKind.DECODE) 1 else context
            fun intRows(f: (Int, Seq, IntArray) -> Int, pad: Int) = FloatArray(batch * t) { k ->
                val r = k / t
                val j = k % t
                if (r >= rows.size) return@FloatArray pad.toFloat()
                val (s, toks) = rows[r]
                val off = j - (t - toks.size)
                if (off < 0) pad.toFloat() else f(off, s, toks).toFloat()
            }
            val ins = buildList {
                add(intRows({ o, _, toks -> toks[o] }, 0))
                add(intRows({ o, s, _ -> s.length + o }, 0))
                add(FloatArray(batch * (context / bs)) { 0f })
                add(FloatArray(batch) { r -> rows.getOrNull(r)?.let { (s, toks) -> (s.length + toks.size).toFloat() } ?: 1f })
                add(intRows({ _, _, _ -> 0 }, -1))
                add(FloatArray(batch) { r -> rows.getOrNull(r)?.first?.slot?.toFloat() ?: 0f })
                addAll(pools)
                addAll(weights)
            }
            val fn = graphs.getOrPut(kind to batch) {
                HfDecoderGraph.build(HfDecoderGraph.spec(cfg, model, DecodeBucket(batch, context), kind), cfg)
            }
            val out = DxirInterpreter.evalFunction(fn, ins)
            pools = out.drop(1)
            for ((s, toks) in rows) s.length += toks.size
            val v = cfg.vocabSize
            return rows.indices.map { r -> out[0].copyOfRange(r * v, (r + 1) * v) }
        }
    }

    private val prompt = IntArray(10) { (it * 7 + 3) % 27 }

    private fun close(a: FloatArray, b: FloatArray, what: String) {
        for (i in a.indices) {
            assertTrue(abs(a[i] - b[i]) <= 2e-5f * maxOf(1f, abs(a[i])), "$what: logit $i ${a[i]} vs ${b[i]}")
        }
    }

    private fun consistency(pattern: String, what: String) {
        val cfg = config(pattern)
        val whole = Server(cfg).let { s -> s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(1) to prompt)).single() }
        val split = Server(cfg).let { s ->
            val q = s.Seq(2)
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(0, 6)))
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(6, 10))).single()
        }
        val stepped = Server(cfg).let { s ->
            val q = s.Seq(0)
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(0, 6)))
            (6 until 10).map { s.call(DecodeGraphKind.DECODE, 1, listOf(q to intArrayOf(prompt[it]))).single() }.last()
        }
        close(whole, split, "$what: two prefill calls")
        close(whole, stepped, "$what: prefill then decode")
        val other = IntArray(7) { (it * 5 + 1) % 29 }
        val together = Server(cfg).let { s ->
            s.call(DecodeGraphKind.PREFILL, 2, listOf(s.Seq(2) to prompt, s.Seq(0) to other))[0]
        }
        for (i in whole.indices) assertEquals(whole[i], together[i], "$what: batch logit $i")
    }

    @Test
    fun theLatentMoeLayerIsConsistentAcrossPrefillAndDecode() = consistency("MME", "GDP+MoE")

    @Test
    fun theDenseSquaredReluLayerIsConsistentAcrossPrefillAndDecode() = consistency("M-", "GDP+dense")
}
