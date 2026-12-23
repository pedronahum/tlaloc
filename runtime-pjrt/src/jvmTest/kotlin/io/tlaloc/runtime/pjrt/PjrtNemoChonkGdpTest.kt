package io.tlaloc.runtime.pjrt

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.GatedDeltaRuleAttrs
import io.tlaloc.ir.inference.DecodeBucket
import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.HfDecoderConfig
import io.tlaloc.ir.inference.HfDecoderGraph
import io.tlaloc.ir.inference.NemoChonkConfig
import io.tlaloc.ir.inference.gatedDeltaProductCommitted
import io.tlaloc.ir.passes.DxirInterpreter
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * NemoChonk's wide-residual GDP graph (reader → norm → [gatedDeltaProductMixer] → writer,
 * the nhh sub-step expansion, the readout tail) on the device against the interpreter:
 * the same tiny random model as HfNemoChonkGraphTest, decode and prefill, logits and
 * every state pool. The plain (non-fused) lowerings: conv with SiLU, the delta rule in
 * XLA forms. f32 dots run TF32 on the GB10, so outputs compare at the dot tolerance.
 */
class PjrtNemoChonkGdpTest {

    private val params = """
        {"dim": 16, "n_layers": 2, "head_dim": 8, "hidden_dim": 24,
         "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
         "vocab_size": 31, "tied_embeddings": false, "max_position_embeddings": 64,
         "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
         "hybrid_layer_pattern": "MM",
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
        NemoChonkConfig.parse(params).toHfDecoderConfig().copy(weightDType = F32)

    private val bs = 4
    private val context = 16
    private val model = config.toDecodeModelShape(numBlocks = 1 + 2 * (context / bs), blockSize = bs, stateSlots = 3)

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

    /** One sequence's scheduler tensors, right-aligned in T, then the zero pools and the weights. */
    private fun inputs(kind: DecodeGraphKind, fn: DxirFunction): List<FloatArray> {
        val t = if (kind == DecodeGraphKind.DECODE) 1 else context
        // Decode: one token at position 0 (the state reset); prefill: ten, right-aligned.
        val nTok = if (kind == DecodeGraphKind.DECODE) 1 else 10
        val rnd = Random(7)
        val toks = IntArray(nTok) { rnd.nextInt(31) }
        fun rows(f: (Int) -> Int, pad: Int) = FloatArray(t) { j ->
            val off = j - (t - nTok)
            if (off < 0) pad.toFloat() else f(off).toFloat()
        }
        val scheduler = listOf(
            rows({ toks[it] }, 0),
            rows({ it }, 0),
            FloatArray(context / bs) { 0f },
            floatArrayOf(nTok.toFloat()),
            rows({ 0 }, -1),
            floatArrayOf(1f),
        )
        val pools = fn.params.drop(scheduler.size).take(2 * config.numLayers).map { p ->
            FloatArray(p.type.dims.fold(1) { a, b -> a * b })
        }
        return scheduler + pools + weights
    }

    /** The committed recurrence (records span the sub-steps) on the device against the interpreter. */
    @Test
    fun theCommittedGdpRecurrenceRunsOnTheDeviceAsTheInterpreter() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        val hk = 2; val hv = 2; val dk = 8; val dv = 4; val t = 2; val nhh = 3
        val s = 3; val te = t * nhh; val width = dk + dv + 4
        val fn = DxirBuilder.function("gdpCommit") {
            val ps = listOf(
                param("q", DxirType(F32, listOf(1, t, hk, dk))),
                param("k", DxirType(F32, listOf(1, t, nhh, hk, dk))),
                param("v", DxirType(F32, listOf(1, t, nhh, hv, dv))),
                param("g", DxirType(F32, listOf(1, t, hv))),
                param("beta", DxirType(F32, listOf(1, t, nhh, hv))),
                param("state", DxirType(F32, listOf(s, hv, dk, dv))),
                param("slots", DxirType(I32, listOf(1, t))),
                param("pos", DxirType(I32, listOf(1, t))),
                param("commit", DxirType(I32, listOf(1, 3))),
                param("records", DxirType(F32, listOf(s, te, hv, width))),
            )
            val (out, st, rec) = gatedDeltaProductCommitted(
                ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7], nhh, ps[8], ps[9],
                GatedDeltaRuleAttrs.Commit.RECORDS,
            )
            listOf(out, st, rec)
        }
        val rnd = Random(11)
        fun f(n: Int, scale: Float) = FloatArray(n) { scale * (rnd.nextFloat() - 0.5f) }
        val ins = listOf(
            f(t * hk * dk, 0.4f), f(t * nhh * hk * dk, 0.4f), f(t * nhh * hv * dv, 1f),
            f(t * hv, 0.1f), f(t * nhh * hv, 0.8f), f(s * hv * dk * dv, 0.5f),
            FloatArray(t) { 1f }, FloatArray(t) { it.toFloat() },
            floatArrayOf(1f, 2f, 0f), FloatArray(s * te * hv * width),
        )
        val want = DxirInterpreter.evalFunction(fn, ins)
        TestBackend.session().use { sess ->
            val got = sess.runOn(fn, ins)
            var worst = 0f
            for ((i, w) in want.withIndex()) {
                val scale = maxOf(1f, w.maxOf { abs(it) })
                for (j in w.indices) worst = maxOf(worst, abs(got[i][j] - w[j]) / scale)
            }
            println("[pjrt-nemochonk-gdp] committed RECORDS: worst relative error $worst over out/state/records")
            assertTrue(worst <= TestBackend.defaultDotRelTolerance, "committed: worst relative error $worst")
        }
    }

    @Test
    fun theWideResidualGdpGraphRunsOnTheDeviceAsTheInterpreter() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        val tol = TestBackend.defaultDotRelTolerance
        for (kind in listOf(DecodeGraphKind.DECODE, DecodeGraphKind.PREFILL)) {
            val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context), kind)
            val fn = HfDecoderGraph.build(spec, config)
            val ins = inputs(kind, fn)
            val want = DxirInterpreter.evalFunction(fn, ins)
            TestBackend.session().use { s ->
                val got = s.runOn(fn, ins)
                var worst = 0f
                for ((i, w) in want.withIndex()) {
                    val scale = maxOf(1f, w.maxOf { abs(it) })
                    for (j in w.indices) worst = maxOf(worst, abs(got[i][j] - w[j]) / scale)
                }
                println("[pjrt-nemochonk-gdp] $kind: worst relative error $worst over logits and ${2 * config.numLayers} pools")
                assertTrue(worst <= tol, "$kind: worst relative error $worst > $tol")
            }
        }
    }
}
