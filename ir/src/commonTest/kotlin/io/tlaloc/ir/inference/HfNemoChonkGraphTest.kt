package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/**
 * NemoChonk's wide-residual GDP layers without a checkpoint: the roles (the learned
 * readout takes the gated mix's place), the GDP state pools (three convs in one wide
 * conv pool + the recurrent state), and the graph's consistency over a tiny model with
 * random weights — reader → norm → GDP mixer → writer, sub-step expansion, readout tail.
 * Parity with the Mistral fork is the oracle's job (checklist item 7); the device parity
 * of this same graph is PjrtNemoChonkGdpTest.
 */
class HfNemoChonkGraphTest {

    private fun paramsJson(pattern: String = "MM"): String = """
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

    private val config: HfDecoderConfig =
        NemoChonkConfig.parse(paramsJson()).toHfDecoderConfig().copy(weightDType = F32)

    @Test
    fun theWideResidualReadsOutThroughALearnedReadoutThenTheFinalNorm() {
        val roles = HfDecoderNames.roles(config)
        assertTrue(DecoderWeightRole.WideResidualReadout in roles)
        assertTrue(DecoderWeightRole.FinalNorm in roles)
        assertTrue(roles.none { it is DecoderWeightRole.Mixer })
        assertEquals(listOf(3), HfDecoderNames.expectedDims(DecoderWeightRole.WideResidualReadout, config).toList())
        assertEquals("wide_residual_readout.read_logit", HfDecoderNames.hfName(DecoderWeightRole.WideResidualReadout, config.family))
        assertEquals(DecoderWeightRole.WideResidualReadout, HfDecoderNames.role("wide_residual_readout.read_logit", config.family))
        assertTrue(!HfDecoderNames.isTransposedLinear(DecoderWeightRole.WideResidualReadout))
        val slots = HfDecoderGraph.weightSlots(config).map { it.name }
        assertTrue("wideResReadout" in slots && "finalNorm" in slots)
        assertTrue(slots.none { it.startsWith("mixer") })
        // The GDP conv kernels stage [K, C], as CAUSAL_CONV1D reads them.
        val byName = HfDecoderGraph.weightSlots(config).associateBy { it.name }
        assertEquals(listOf(4, 8), byName.getValue("gdpQConv1d0").type.dims)
        assertEquals(listOf(4, 24), byName.getValue("gdpKConv1d0").type.dims)
        assertEquals(listOf(4, 24), byName.getValue("gdpVConv1d0").type.dims)
    }

    private val bs = 4
    private val context = 32
    private val model = config.toDecodeModelShape(numBlocks = 1 + 2 * (context / bs), blockSize = bs, stateSlots = 3)

    @Test
    fun theSignatureCarriesTheWideGdpConvPoolAndTheRecurrentState() {
        val spec = HfDecoderGraph.spec(config, model, DecodeBucket(2, context))
        assertEquals(DecodeSlotRole.STATE_SLOTS, spec.inputs[5].role)
        assertEquals(6, spec.kvPoolInputBase)
        val pools = spec.inputs.drop(spec.kvPoolInputBase).take(4)
        assertEquals(listOf("convState0", "recurrentState0", "convState1", "recurrentState1"), pools.map { it.name })
        // q | k | v conv channels: Hk*Dk + nhh*Hk*Dk + nhh*Hv*Dv = 8 + 24 + 24.
        assertEquals(DxirType(F32, listOf(3, 3, 56)), pools[0].type)
        assertEquals(DxirType(F32, listOf(3, 2, 4, 4)), pools[1].type)
        for ((i, o) in spec.donationPairs) assertEquals(spec.inputs[i].type, spec.outputs[o].type)
    }

    @Test
    fun speculativeRecurrentRecordsSpanTheSubSteps() {
        val specCfg = config.copy(mtpDraftTokens = 2, mtpLayers = 1)
        val shape = specCfg.toDecodeModelShape(numBlocks = 9, blockSize = bs, stateSlots = 3)
        val spec = HfDecoderGraph.spec(specCfg, shape, DecodeBucket(1, context))
        // (1 + 2 drafts) * nhh=3 sub-step rows; the conv records stay per token.
        val rec = spec.extraPools.first { it.first == "recurrentRecords0" }.second
        assertEquals(DxirType(F32, listOf(3, 9, 2, 4 + 4 + 4)), rec)
        val convRec = spec.extraPools.first { it.first == "convRecords0" }.second
        assertEquals(DxirType(F32, listOf(3, 3, 56)), convRec)
    }

    @Test
    fun theUnwiredSublayersAreRefusedByName() {
        // A GDP+MoE layer: the latent-MoE emission is checklist item 3.
        val moe = NemoChonkConfig.parse(paramsJson("MME")).toHfDecoderConfig().copy(weightDType = F32)
        val moeShape = moe.toDecodeModelShape(numBlocks = 9, blockSize = bs, stateSlots = 3)
        assertTrue("item 3" in assertFailsWith<IllegalArgumentException> {
            HfDecoderGraph.build(HfDecoderGraph.spec(moe, moeShape, DecodeBucket(1, context)), moe)
        }.message!!)
        // A DSA+MoE layer: the DSA mixer is wired, its MoE sublayer is still item 3.
        val dsa = NemoChonkConfig.parse(paramsJson("M*E")).toHfDecoderConfig().copy(weightDType = F32)
        val dsaShape = dsa.toDecodeModelShape(numBlocks = 9, blockSize = bs, stateSlots = 3)
        assertTrue("item 3" in assertFailsWith<IllegalArgumentException> {
            HfDecoderGraph.build(HfDecoderGraph.spec(dsa, dsaShape, DecodeBucket(1, context)), dsa)
        }.message!!)
    }

    private val weights: List<FloatArray> = run {
        val rng = Random(20261223)
        HfDecoderGraph.weightSlots(config).map { slot ->
            val n = slot.type.dims.fold(1) { a, b -> a * b }
            when {
                slot.name.startsWith("gdpALog") || slot.name.startsWith("gdpDtBias") -> FloatArray(n) { rng.nextFloat() - 0.5f }
                slot.type.dims.size == 1 -> FloatArray(n) { 0.5f * (rng.nextFloat() - 0.5f) }
                else -> FloatArray(n) { 0.9f * (rng.nextFloat() - 0.5f) }
            }
        }
    }

    private val graphs = HashMap<Triple<DecodeGraphKind, Int, Int>, DxirFunction>()

    private fun graph(kind: DecodeGraphKind, batch: Int): DxirFunction = graphs.getOrPut(Triple(kind, batch, context)) {
        HfDecoderGraph.build(HfDecoderGraph.spec(config, model, DecodeBucket(batch, context), kind), config)
    }

    /** Sequences with their state slots, over shared pools (the GDP layers keep no KV pages). */
    private inner class Server {
        val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context))
        var pools: List<FloatArray> = (0 until config.numLayers).flatMap { l ->
            spec.poolTypesOf(l).toList().map { FloatArray(it.dims.fold(1) { a, b -> a * b }) }
        }

        inner class Seq(val slot: Int) {
            var length = 0
        }

        /** One call: each (sequence, tokens) a row, prefill when [kind] is PREFILL. Returns each row's logits. */
        fun call(kind: DecodeGraphKind, batch: Int, rows: List<Pair<Seq, IntArray>>): List<FloatArray> {
            val t = if (kind == DecodeGraphKind.DECODE) 1 else context
            fun intRows(f: (Int, Seq, IntArray, Int) -> Int, pad: Int, width: Int = t) = FloatArray(batch * width) { k ->
                val r = k / width
                val j = k % width
                if (r >= rows.size) return@FloatArray pad.toFloat()
                val (s, toks) = rows[r]
                val off = j - (width - toks.size)
                if (off < 0) pad.toFloat() else f(off, s, toks, j).toFloat()
            }
            val ins = buildList {
                add(intRows({ o, _, toks, _ -> toks[o] }, 0))
                add(intRows({ o, s, _, _ -> s.length + o }, 0))
                add(FloatArray(batch * (context / bs)) { 0f })
                add(FloatArray(batch) { r -> rows.getOrNull(r)?.let { (s, toks) -> (s.length + toks.size).toFloat() } ?: 1f })
                add(intRows({ _, _, _, _ -> 0 }, -1))
                add(FloatArray(batch) { r -> rows.getOrNull(r)?.first?.slot?.toFloat() ?: 0f })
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
        val whole = Server().let { s -> s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(1) to prompt)).single() }
        val split = Server().let { s ->
            val q = s.Seq(2)
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(0, 6)))
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(6, 10))).single()
        }
        val stepped = Server().let { s ->
            val q = s.Seq(0)
            s.call(DecodeGraphKind.PREFILL, 1, listOf(q to prompt.copyOfRange(0, 6)))
            (6 until 10).map { s.call(DecodeGraphKind.DECODE, 1, listOf(q to intArrayOf(prompt[it]))).single() }.last()
        }
        close(whole, split, "two prefill calls")
        close(whole, stepped, "prefill then decode")
    }

    @Test
    fun aRowGetsTheSameLogitsInABatchAsAlone() {
        val other = IntArray(7) { (it * 5 + 1) % 29 }
        val alone = Server().let { s -> s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(1) to prompt)).single() }
        val (together, _) = Server().let { s ->
            val a = s.Seq(2)
            val b = s.Seq(0)
            s.call(DecodeGraphKind.PREFILL, 2, listOf(a to prompt, b to other)).let { it[0] to it[1] }
        }
        for (i in alone.indices) assertEquals(alone[i], together[i], "logit $i")
        // A slot reused by a new sequence starts from zero state: the same prompt in slot 1
        // after another sequence used it gets the logits of a fresh server.
        val reused = Server().let { s ->
            s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(1) to other))
            s.call(DecodeGraphKind.PREFILL, 1, listOf(s.Seq(1) to prompt)).single()
        }
        for (i in alone.indices) assertEquals(alone[i], reused[i], "reused slot, logit $i")
    }
}
