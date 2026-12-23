package io.tlaloc.runtime.pjrt

import io.tlaloc.ir.inference.DecodeBucket
import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.HfDecoderGraph
import io.tlaloc.ir.inference.NemoChonkConfig
import io.tlaloc.ir.inference.WeightQuant
import io.tlaloc.ir.passes.DxirInterpreter
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * NemoChonk's latent MoE with FP8 per-output-channel experts (the full model's
 * memory path: ~90 GB of experts fit the GB10 where f32/bf16 would not) on the
 * device against the interpreter: the squared-ReLU/logit-bias MOE_EXPERTS reads
 * the e4m3 codes + scales, the rows in bf16. A tiny GDP+MoE random model, decode
 * and prefill, logits and the GDP pools.
 */
class PjrtNemoChonkMoeFp8Test {

    private val params = """
        {"dim": 16, "n_layers": 2, "head_dim": 8, "hidden_dim": 24,
         "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
         "vocab_size": 31, "tied_embeddings": false, "max_position_embeddings": 64,
         "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
         "hybrid_layer_pattern": "MME",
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

    private val config = NemoChonkConfig.parse(params).toHfDecoderConfig()
        .copy(weightDType = io.tlaloc.core.F32, weightQuant = WeightQuant.FP8)

    private val bs = 4
    private val context = 32

    @Test
    fun theFp8LatentMoeRunsOnTheDeviceAsTheInterpreter() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        val model = config.toDecodeModelShape(numBlocks = 1 + 2 * (context / bs), blockSize = bs, stateSlots = 3)
        // Random weights per slot; an fp8 codes slot stages e4m3 bytes (the interpreter
        // reads their code values), every other slot f32.
        val rng = Random(20261223)
        val slots = HfDecoderGraph.weightSlots(config)
        val hostW = ArrayList<Any>()
        val interpW = ArrayList<FloatArray>()
        for (slot in slots) {
            val n = slot.type.dims.fold(1) { a, b -> a * b }
            val scale = if (slot.type.dims.size == 1) 0.5f else 0.9f
            val vals = FloatArray(n) { scale * (rng.nextFloat() - 0.5f) }
            if (slot.type.dtype == io.tlaloc.core.F8E4M3FN) {
                val codes = ByteArray(n) { io.tlaloc.core.floatToF8e4m3fn(vals[it].coerceIn(-448f, 448f)) }
                hostW.add(codes)
                interpW.add(FloatArray(n) { io.tlaloc.core.f8e4m3fnToFloat(codes[it]) })
            } else {
                hostW.add(vals)
                interpW.add(vals)
            }
        }
        val tol = TestBackend.defaultDotRelTolerance
        for (kind in listOf(DecodeGraphKind.DECODE, DecodeGraphKind.PREFILL)) {
            val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context), kind)
            val fn = HfDecoderGraph.build(spec, config)
            val t = if (kind == DecodeGraphKind.DECODE) 1 else context
            val nTok = if (kind == DecodeGraphKind.DECODE) 1 else 10
            val rnd = Random(7)
            val toks = IntArray(nTok) { rnd.nextInt(31) }
            fun rowsI(f: (Int) -> Int, pad: Int) = IntArray(t) { j ->
                val off = j - (t - nTok)
                if (off < 0) pad else f(off)
            }
            val schedHost = listOf<Any>(
                rowsI({ toks[it] }, 0), rowsI({ it }, 0), IntArray(context / bs),
                intArrayOf(nTok), rowsI({ 0 }, -1), intArrayOf(1),
            )
            val schedInterp = schedHost.map { a -> FloatArray((a as IntArray).size) { a[it].toFloat() } }
            val poolTypes = (0 until config.numLayers).filter { spec.hasPools(it) }.flatMap { spec.poolTypesOf(it).toList() }
            val poolsInterp = poolTypes.map { p -> FloatArray(p.dims.fold(1) { a, b -> a * b }) }
            val poolsHostF = poolsInterp // the GDP pools are f32
            val want = DxirInterpreter.evalFunction(fn, schedInterp + poolsInterp + interpW)
            TestBackend.session().use { s ->
                val got = s.runOnHost(fn, schedHost + poolsHostF + hostW)
                var worst = 0f
                for ((i, w) in want.withIndex()) {
                    val g = got[i] as FloatArray
                    val scale = maxOf(1f, w.maxOf { abs(it) })
                    for (j in w.indices) worst = maxOf(worst, abs(g[j] - w[j]) / scale)
                }
                println("[pjrt-nemochonk-moe-fp8] $kind: worst relative error $worst over logits and ${want.size - 1} pools")
                assertTrue(worst <= tol, "$kind: worst relative error $worst > $tol")
            }
        }
    }
}
