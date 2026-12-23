package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * NemoChonk's DSA layer without a checkpoint: the sparse-MQA emission (LayerNorm'd
 * indexer projections, per-token indexer keys, the weighted token-level top-k, MQA
 * over the selected keys, no RoPE) through the wide-residual reader/writer. A tiny
 * one-layer random model with top_k = 4 over a 32-position context, so the selection
 * is exercised: prefill/decode consistency, batch equivalence, slot reuse. The
 * selection arithmetic itself is IndexerTopkWeightsTest's; the device parity is
 * PjrtNemoChonkDsaTest.
 */
class HfNemoChonkDsaGraphTest {

    private val params = """
        {"dim": 16, "n_layers": 1, "head_dim": 8, "hidden_dim": 24,
         "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
         "vocab_size": 31, "tied_embeddings": false, "max_position_embeddings": 64,
         "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
         "hybrid_layer_pattern": "*E",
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

    private val base = NemoChonkConfig.parse(params).toHfDecoderConfig()
    // The DSA mixer alone: the converter's DSA+MoE layer with its MoE sublayer removed.
    private val config = base.copy(
        weightDType = F32, numLayers = 1,
        layers = listOf(base.layers!![0].copy(mlp = MlpKind.NONE)),
    )

    private val bs = 4
    private val context = 32
    private val width = context / bs
    private val model = config.toDecodeModelShape(numBlocks = 17, blockSize = bs)

    @Test
    fun theDsaLayerKeepsPerTokenIndexerKeysAndNoChunkKeys() {
        val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context))
        // No linear state: the scheduler tensors are five, then the pools.
        assertEquals(5, spec.kvPoolInputBase)
        val pools = spec.inputs.drop(spec.kvPoolInputBase).take(spec.numPools)
        assertEquals(listOf("keyCache0", "valueCache0", "indexKeys0"), pools.map { it.name })
        assertEquals(DxirType(F32, listOf(17, bs, 1, 8)), pools[0].type)
        assertEquals(DxirType(F32, listOf(17, bs, 1, 4)), pools[2].type)
        assertTrue(spec.extraPools.none { it.first == "chunkKeys0" })
        // The indexer's LayerNorm biases are weights of the graph.
        val slots = HfDecoderGraph.weightSlots(config).map { it.name }
        assertTrue("dsaQInputNormBias0" in slots && "dsaKNormBias0" in slots)
        assertTrue("dsaWqB0" in slots && "dsaWeightsProj0" in slots && "dsaOProj0" in slots)
    }

    private val weights: List<FloatArray> = run {
        val rng = Random(20261223)
        HfDecoderGraph.weightSlots(config).map { slot ->
            val n = slot.type.dims.fold(1) { a, b -> a * b }
            when {
                slot.type.dims.size == 1 -> FloatArray(n) { 0.5f * (rng.nextFloat() - 0.5f) }
                else -> FloatArray(n) { 0.9f * (rng.nextFloat() - 0.5f) }
            }
        }
    }

    private val graphs = HashMap<Pair<DecodeGraphKind, Int>, DxirFunction>()

    private fun graph(kind: DecodeGraphKind, batch: Int): DxirFunction = graphs.getOrPut(kind to batch) {
        HfDecoderGraph.build(HfDecoderGraph.spec(config, model, DecodeBucket(batch, context), kind), config)
    }

    /** Sequences with their own page-table rows, over shared KV + indexer pools. */
    private inner class Server(numSeqs: Int) {
        val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context))
        val tables = IntArray(numSeqs * width) { 1 + it }
        var pools: List<FloatArray> = spec.inputs.drop(spec.kvPoolInputBase).take(spec.numPools).map { p ->
            FloatArray(p.type.dims.fold(1) { a, b -> a * b })
        }

        inner class Seq(val tableRow: Int) {
            var length = 0
            fun slot(pos: Int) = tables[tableRow * width + pos / bs] * bs + pos % bs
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
                add(FloatArray(batch * width) { k ->
                    val r = k / width
                    if (r >= rows.size) 0f else tables[rows[r].first.tableRow * width + k % width].toFloat()
                })
                add(FloatArray(batch) { r -> rows.getOrNull(r)?.let { (s, toks) -> (s.length + toks.size).toFloat() } ?: 1f })
                add(intRows({ o, s, _ -> s.slot(s.length + o) }, -1))
                addAll(pools)
                addAll(weights)
            }
            val out = DxirInterpreter.evalFunction(graph(kind, batch), ins)
            pools = out.drop(1)
            for ((s, toks) in rows) s.length += toks.size
            val v = config.vocabSize
            return rows.indices.map { r -> out[0].copyOfRange(r * v, (r + 1) * v) }
        }
    }

    private val prompt = IntArray(10) { (it * 7 + 3) % 27 }

    private fun close(a: FloatArray, b: FloatArray, what: String) {
        for (i in a.indices) {
            assertTrue(abs(a[i] - b[i]) <= 2e-5f * maxOf(1f, abs(a[i])), "$what: logit $i ${a[i]} vs ${b[i]}")
        }
    }

    @Test
    fun aPromptSplitAcrossCallsOrDecodedTokenByTokenGivesTheLogitsOfOneCall() {
        val whole = Server(1).let { s -> s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(0) to prompt)).single() }
        val split = Server(1).let { s ->
            val q = s.Seq(0)
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(0, 6)))
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(6, 10))).single()
        }
        val stepped = Server(1).let { s ->
            val q = s.Seq(0)
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(0, 6)))
            (6 until 10).map { s.call(DecodeGraphKind.DECODE, 1, listOf(q to intArrayOf(prompt[it]))).single() }.last()
        }
        close(whole, split, "two prefill calls")
        close(whole, stepped, "prefill then decode")
    }

    @Test
    fun aRowGetsTheSameLogitsInABatchAsAloneAndASlotReusedStartsFresh() {
        val other = IntArray(7) { (it * 5 + 1) % 29 }
        val alone = Server(1).let { s -> s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(0) to prompt)).single() }
        val together = Server(2).let { s ->
            s.call(DecodeGraphKind.PREFILL, 2, listOf(s.Seq(0) to prompt, s.Seq(1) to other))[0]
        }
        for (i in alone.indices) assertEquals(alone[i], together[i], "logit $i")
        // A new sequence in the same table row starts at position 0: it sees only its own
        // keys, so the same prompt gets the logits of a fresh server.
        val reused = Server(1).let { s ->
            s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(0) to other))
            s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(0) to prompt)).single()
        }
        for (i in alone.indices) assertEquals(alone[i], reused[i], "reused slot, logit $i")
    }
}
