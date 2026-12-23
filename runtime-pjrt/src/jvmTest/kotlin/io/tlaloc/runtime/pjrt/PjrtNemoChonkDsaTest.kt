package io.tlaloc.runtime.pjrt

import io.tlaloc.core.F32
import io.tlaloc.ir.inference.DecodeBucket
import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.HfDecoderConfig
import io.tlaloc.ir.inference.HfDecoderGraph
import io.tlaloc.ir.inference.MlpKind
import io.tlaloc.ir.inference.NemoChonkConfig
import io.tlaloc.ir.passes.DxirInterpreter
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * NemoChonk's DSA layer on the device against the interpreter: the sparse-MQA emission
 * (LayerNorm'd indexer, per-token indexer keys, the weighted token-level top-k, MQA over
 * the keep mask, no RoPE). A tiny context exercises the selection at decode and prefill;
 * a larger one (256 positions, top_k 16, a 128-token prefill chunk) exercises the keep
 * mask and attention at prefill scale. The plain XLA forms; f32 dots run TF32 on the GB10.
 */
class PjrtNemoChonkDsaTest {

    private fun params(topk: Int): String = """
        {"dim": 16, "n_layers": 1, "head_dim": 8, "hidden_dim": 24,
         "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
         "vocab_size": 31, "tied_embeddings": false, "max_position_embeddings": 512,
         "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
         "hybrid_layer_pattern": "*E",
         "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 4, "v_head_dim": 4,
                 "conv_kernel_size": 4, "output_gate": "mamba2", "num_householder": 3,
                 "decay": {"activation": "softplus", "lower_bound": null}},
         "dsa": {"topk": $topk, "n_heads": 2, "head_dim": 4, "rope_head_dim": 0, "match_nope": true,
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

    private fun config(topk: Int): HfDecoderConfig {
        val base = NemoChonkConfig.parse(params(topk)).toHfDecoderConfig()
        return base.copy(weightDType = F32, numLayers = 1, layers = listOf(base.layers!![0].copy(mlp = MlpKind.NONE)))
    }

    private val bs = 4

    private fun runCase(context: Int, topk: Int, nTokPrefill: Int, label: String, kvDtype: io.tlaloc.core.DType = F32) {
        val cfg = config(topk)
        val width = context / bs
        val model = cfg.toDecodeModelShape(numBlocks = 1 + width, blockSize = bs, kvDtype = kvDtype)
        val weights: List<FloatArray> = run {
            val rng = Random(20261223)
            HfDecoderGraph.weightSlots(cfg).map { slot ->
                val n = slot.type.dims.fold(1) { a, b -> a * b }
                when {
                    slot.type.dims.size == 1 -> FloatArray(n) { 0.5f * (rng.nextFloat() - 0.5f) }
                    else -> FloatArray(n) { 0.9f * (rng.nextFloat() - 0.5f) }
                }
            }
        }
        val table = IntArray(width) { 1 + it }
        val tol = TestBackend.defaultDotRelTolerance
        for (kind in listOf(DecodeGraphKind.DECODE, DecodeGraphKind.PREFILL)) {
            val spec = HfDecoderGraph.spec(cfg, model, DecodeBucket(1, context), kind)
            val fn = HfDecoderGraph.build(spec, cfg)
            val t = if (kind == DecodeGraphKind.DECODE) 1 else context
            val nTok = if (kind == DecodeGraphKind.DECODE) 1 else nTokPrefill
            val rnd = Random(7)
            val toks = IntArray(nTok) { rnd.nextInt(31) }
            fun rowsI(f: (Int) -> Int, pad: Int) = IntArray(t) { j ->
                val off = j - (t - nTok)
                if (off < 0) pad else f(off)
            }
            // The interpreter float-encodes integers; runOnHost stages them typed.
            val schedHost = listOf<Any>(
                rowsI({ toks[it] }, 0),
                rowsI({ it }, 0),
                table,
                intArrayOf(nTok),
                rowsI({ table[it / bs] * bs + it % bs }, -1),
            )
            val schedInterp = schedHost.map { a -> FloatArray((a as IntArray).size) { a[it].toFloat() } }
            val poolSizes = listOf((1 + width) * bs * 1 * 8, (1 + width) * bs * 1 * 8, (1 + width) * bs * 1 * 4)
            // The interpreter reads widened values; the device stages the fp8 KV pools as
            // codes (the indexer keys stay f32).
            val poolsInterp = poolSizes.map { FloatArray(it) }
            val poolsHost: List<Any> = if (kvDtype == F32) {
                poolsInterp
            } else {
                listOf(ByteArray(poolSizes[0]), ByteArray(poolSizes[1]), poolsInterp[2])
            }
            val want = DxirInterpreter.evalFunction(fn, schedInterp + poolsInterp + weights)
            TestBackend.session().use { s ->
                val got = s.runOnHost(fn, schedHost + poolsHost + weights)
                var worst = 0f
                for ((i, w) in want.withIndex()) {
                    val g = when (val gi = got[i]) {
                        is FloatArray -> gi
                        is ByteArray -> FloatArray(gi.size) { io.tlaloc.core.f8e4m3fnToFloat(gi[it]) }
                        else -> error("unexpected output ${gi::class}")
                    }
                    val scale = maxOf(1f, w.maxOf { abs(it) })
                    for (j in w.indices) worst = maxOf(worst, abs(g[j] - w[j]) / scale)
                }
                println("[pjrt-nemochonk-dsa] $label $kind: worst relative error $worst over logits and ${want.size - 1} pools")
                assertTrue(worst <= tol, "$label $kind: worst relative error $worst > $tol")
            }
        }
    }

    @Test
    fun theDsaLayerRunsOnTheDeviceAsTheInterpreter() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        runCase(context = 32, topk = 4, nTokPrefill = 10, label = "ctx32")
    }

    @Test
    fun theDsaLayerScalesToAPrefillChunk() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        // 256 positions, top_k 16, a 128-token prefill: the keep mask and MQA at scale.
        runCase(context = 256, topk = 16, nTokPrefill = 128, label = "ctx256")
    }

    @Test
    fun theDsaLayerRunsWithFp8KvPools() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        // The KV pools in e4m3 (the fork's fp8 KV cache): writes clamp+round, attention
        // widens; device and interpreter round identically.
        runCase(context = 32, topk = 4, nTokPrefill = 10, label = "fp8kv", kvDtype = io.tlaloc.core.F8E4M3FN)
    }
}
