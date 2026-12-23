package io.tlaloc.benchmarks

import io.tlaloc.core.Bool
import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirNode
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.OpKind
import io.tlaloc.runtime.pjrt.PjrtBinaries
import io.tlaloc.runtime.pjrt.PjrtSession
import io.tlaloc.runtime.pjrt.PjrtTarget
import io.tlaloc.runtime.pjrt.ffm.CompileOptions
import io.tlaloc.runtime.pjrt.ffm.PjrtBuffer
import java.nio.file.Files
import java.nio.file.Path
import java.time.Instant
import java.util.Locale
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Comprehensive 65-operation Tlaloc vs MLX benchmark suite mirroring MetalHLO's
 * `MLXComparison` / `MLXBenchmarks` suite across all 8 categories:
 *
 *  - matrix (16): GEMM, batched GEMM, transpose, reshape
 *  - arithmetic (17): binary, broadcast, unary
 *  - reduction (6): global sum, row/col sum, row max, LayerNorm & attention reductions
 *  - convolution (8): ResNet Conv2D stages + Conv2D+Bias+ReLU
 *  - normalization (4): LayerNorm (BERT-base / BERT-large / long sequence)
 *  - model_transformer (5): Softmax + 4D self-attention core (ATTN-001..004)
 *  - indexing (4): slice, gather (embedding lookup), concatenate, pad
 *  - model_mlp (5): 2-layer / 4-layer MLPs + Transformer FFN with GELU
 *
 * Every benchmark is expressed in Tlaloc DXIR ([DxirBuilder]), lowered to StableHLO,
 * compiled once through [PjrtSession] (`PjrtTarget.Metal`), and timed on GPU-resident
 * [PjrtBuffer]s (10 warmup + 50 measured iterations by default), matching MLX's
 * `eval(c); Stream.gpu.synchronize()` timing methodology and exact tensor shapes.
 */
object TlalocMlxBenchSuite {

    data class Spec(
        val id: String,
        val name: String,
        val category: String,
        val operation: String,
        val shapeSummary: String,
        val buildFunction: () -> DxirFunction,
        val stageInputs: (PjrtSession) -> List<PjrtBuffer>,
    )

    data class Timing(
        val meanMs: Double,
        val medianMs: Double,
        val stdDevMs: Double,
        val minMs: Double,
        val maxMs: Double,
        val p10Ms: Double,
        val p90Ms: Double,
        val compileMs: Double,
        val iterations: Int,
    )

    data class MlxBaseline(
        val id: String,
        val mlxMeanMs: Double,
        val mlxStdDevMs: Double,
        val metalHloMeanMs: Double?,
    )

    data class BenchRow(
        val spec: Spec,
        val timing: Timing,
        val baseline: MlxBaseline?,
    ) {
        /** > 1.0 means Tlaloc is faster than MLX. */
        val speedupVsMlx: Double? get() = baseline?.let { it.mlxMeanMs / timing.meanMs }
        /** > 1.0 means Tlaloc is faster than native MetalHLO Swift API. */
        val ratioVsMetalHlo: Double? get() = baseline?.metalHloMeanMs?.let { it / timing.meanMs }
    }

    // ---- deterministic host data generators ----

    private fun uniformF32(count: Int, seed: Int, low: Float = -1f, high: Float = 1f): FloatArray {
        val rnd = Random(seed)
        val span = high - low
        return FloatArray(count) { low + rnd.nextFloat() * span }
    }

    private fun scaledF32(count: Int, seed: Int, scale: Float): FloatArray {
        val rnd = Random(seed)
        return FloatArray(count) { (rnd.nextFloat() * 2f - 1f) * scale }
    }

    private fun stageF32(session: PjrtSession, dims: List<Int>, seed: Int, low: Float = -1f, high: Float = 1f): PjrtBuffer {
        val n = dims.fold(1) { a, b -> a * b }
        return session.bufferFromHostF32(uniformF32(n, seed, low, high), dims)
    }

    private fun stageScaledF32(session: PjrtSession, dims: List<Int>, seed: Int, scale: Float): PjrtBuffer {
        val n = dims.fold(1) { a, b -> a * b }
        return session.bufferFromHostF32(scaledF32(n, seed, scale), dims)
    }

    private fun stageConstF32(session: PjrtSession, dims: List<Int>, value: Float): PjrtBuffer {
        val n = dims.fold(1) { a, b -> a * b }
        return session.bufferFromHostF32(FloatArray(n) { value }, dims)
    }

    private fun stageI32(session: PjrtSession, dims: List<Int>, seed: Int, bound: Int): PjrtBuffer {
        val n = dims.fold(1) { a, b -> a * b }
        val rnd = Random(seed)
        return session.bufferFromHostI32(IntArray(n) { rnd.nextInt(bound) }, dims)
    }

    // ---- DXIR helpers ----

    private fun DxirBuilder.bcast(x: DxirNode, toDims: List<Int>, dims: List<Int>): DxirNode =
        op(OpKind.BROADCAST, listOf(x), DxirType(F32, toDims), mapOf("broadcast_dimensions" to dims))

    private fun DxirBuilder.scalarBcast(value: Float, toDims: List<Int>): DxirNode =
        bcast(const(value, DxirType(F32, emptyList())), toDims, emptyList())

    // ---- 1. Matrix (16) ----

    private fun matrixSpecs(): List<Spec> {
        val specs = mutableListOf<Spec>()

        val gemms = listOf(
            Triple("MAT-DOT-001", "GEMM 128x128", Triple(128, 128, 128)),
            Triple("MAT-DOT-002", "GEMM 512x512", Triple(512, 512, 512)),
            Triple("MAT-DOT-003", "GEMM 1024x1024", Triple(1024, 1024, 1024)),
            Triple("MAT-DOT-004", "GEMM 2048x2048", Triple(2048, 2048, 2048)),
            Triple("MAT-DOT-005", "GEMM 4096x4096", Triple(4096, 4096, 4096)),
            Triple("MAT-DOT-006", "GEMM 32x768 @ 768x4096", Triple(32, 4096, 768)),
            Triple("MAT-DOT-007", "GEMM 128x3072 @ 3072x768", Triple(128, 768, 3072)),
            Triple("MAT-DOT-008", "GEMM 1x4096 @ 4096x4096", Triple(1, 4096, 4096)),
        )
        for ((id, name, mnk) in gemms) {
            val (m, n, k) = mnk
            specs += Spec(
                id = id,
                name = name,
                category = "matrix",
                operation = "dot",
                shapeSummary = "${m}x${k} @ ${k}x${n}",
                buildFunction = {
                    DxirBuilder.function(id.lowercase().replace('-', '_')) {
                        val a = param("a", DxirType(F32, listOf(m, k)))
                        val b = param("b", DxirType(F32, listOf(k, n)))
                        listOf(op(OpKind.MATMUL, listOf(a, b), DxirType(F32, listOf(m, n))))
                    }
                },
                stageInputs = { s ->
                    listOf(stageF32(s, listOf(m, k), 42), stageF32(s, listOf(k, n), 43))
                },
            )
        }

        val batched = listOf(
            Triple("MAT-BATCH-001", "Batched GEMM [8] 512x512", listOf(8, 512, 512, 512)),
            Triple("MAT-BATCH-002", "Batched GEMM [32] 256x256", listOf(32, 256, 256, 256)),
            Triple("MAT-BATCH-003", "Batched GEMM [64] 128x64 @ 64x128", listOf(64, 128, 128, 64)),
            Triple("MAT-BATCH-004", "Batched GEMM [12] 64x64 @ 64x512", listOf(12, 64, 512, 64)),
        )
        for ((id, name, bmnk) in batched) {
            val (batch, m, n, k) = bmnk
            specs += Spec(
                id = id,
                name = name,
                category = "matrix",
                operation = "batched_dot",
                shapeSummary = "[${batch}] ${m}x${k} @ ${k}x${n}",
                buildFunction = {
                    DxirBuilder.function(id.lowercase().replace('-', '_')) {
                        val a = param("a", DxirType(F32, listOf(batch, m, k)))
                        val b = param("b", DxirType(F32, listOf(batch, k, n)))
                        listOf(op(OpKind.MATMUL, listOf(a, b), DxirType(F32, listOf(batch, m, n))))
                    }
                },
                stageInputs = { s ->
                    listOf(stageF32(s, listOf(batch, m, k), 42), stageF32(s, listOf(batch, k, n), 43))
                },
            )
        }

        // Transpose
        specs += Spec(
            id = "MAT-TR-001",
            name = "Transpose 1024x1024",
            category = "matrix",
            operation = "transpose",
            shapeSummary = "1024x1024 -> [1,0]",
            buildFunction = {
                DxirBuilder.function("mat_tr_001") {
                    val a = param("a", DxirType(F32, listOf(1024, 1024)))
                    listOf(op(OpKind.TRANSPOSE, listOf(a), DxirType(F32, listOf(1024, 1024)), mapOf("permutation" to listOf(1, 0))))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(1024, 1024), 42)) },
        )
        specs += Spec(
            id = "MAT-TR-002",
            name = "Transpose 3D 32x128x64",
            category = "matrix",
            operation = "transpose",
            shapeSummary = "32x128x64 -> [0,2,1]",
            buildFunction = {
                DxirBuilder.function("mat_tr_002") {
                    val a = param("a", DxirType(F32, listOf(32, 128, 64)))
                    listOf(op(OpKind.TRANSPOSE, listOf(a), DxirType(F32, listOf(32, 64, 128)), mapOf("permutation" to listOf(0, 2, 1))))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(32, 128, 64), 42)) },
        )

        // Reshape
        specs += Spec(
            id = "MAT-RSH-001",
            name = "Reshape Flatten 1024x1024",
            category = "matrix",
            operation = "reshape",
            shapeSummary = "1024x1024 -> 1048576",
            buildFunction = {
                DxirBuilder.function("mat_rsh_001") {
                    val a = param("a", DxirType(F32, listOf(1024, 1024)))
                    listOf(op(OpKind.RESHAPE, listOf(a), DxirType(F32, listOf(1048576))))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(1024, 1024), 42)) },
        )
        specs += Spec(
            id = "MAT-RSH-002",
            name = "Reshape Batch Preserve 32x64x128",
            category = "matrix",
            operation = "reshape",
            shapeSummary = "32x64x128 -> 32x8192",
            buildFunction = {
                DxirBuilder.function("mat_rsh_002") {
                    val a = param("a", DxirType(F32, listOf(32, 64, 128)))
                    listOf(op(OpKind.RESHAPE, listOf(a), DxirType(F32, listOf(32, 8192))))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(32, 64, 128), 42)) },
        )

        return specs
    }

    // ---- 2. Arithmetic (17) ----

    private fun arithmeticSpecs(): List<Spec> {
        val specs = mutableListOf<Spec>()

        // Exact MLXBenchmarks.swift binary shapes (including ARITH-B-003 at 16384x16384!)
        data class BinCfg(val id: String, val name: String, val op: OpKind?, val dims: List<Int>, val positive: Boolean = false)
        val binaries = listOf(
            BinCfg("ARITH-B-001", "Add 1024x1024", OpKind.ADD, listOf(1024, 1024)),
            BinCfg("ARITH-B-002", "Add 4096x4096", OpKind.ADD, listOf(4096, 4096)),
            BinCfg("ARITH-B-003", "Add 16384x16384", OpKind.ADD, listOf(16384, 16384)),
            BinCfg("ARITH-B-004", "Multiply 1024x1024", OpKind.MUL, listOf(1024, 1024)),
            BinCfg("ARITH-B-005", "Multiply 4096x4096", OpKind.MUL, listOf(4096, 4096)),
            BinCfg("ARITH-B-006", "Divide 1024x1024", OpKind.DIV, listOf(1024, 1024), positive = true),
            BinCfg("ARITH-B-007", "Power 1024x1024", OpKind.POW, listOf(1024, 1024), positive = true),
            BinCfg("ARITH-B-008", "Maximum 4096x4096", null, listOf(4096, 4096)),
        )
        for (cfg in binaries) {
            val shapeStr = cfg.dims.joinToString("x")
            specs += Spec(
                id = cfg.id,
                name = cfg.name,
                category = "arithmetic",
                operation = "binary",
                shapeSummary = shapeStr,
                buildFunction = {
                    DxirBuilder.function(cfg.id.lowercase().replace('-', '_')) {
                        val t = DxirType(F32, cfg.dims)
                        val a = param("a", t)
                        val b = param("b", t)
                        val out = if (cfg.op != null) {
                            op(cfg.op, listOf(a, b), t)
                        } else {
                            // Elementwise maximum(a, b) via compare + where (fuses to one kernel)
                            val pred = op(OpKind.COMPARE, listOf(a, b), DxirType(Bool, cfg.dims), mapOf("direction" to "GT"))
                            op(OpKind.WHERE, listOf(pred, a, b), t)
                        }
                        listOf(out)
                    }
                },
                stageInputs = { s ->
                    val loA = if (cfg.positive) 0.1f else -1f
                    val hiA = if (cfg.positive) 2.0f else 1f
                    val loB = if (cfg.positive) 0.5f else -1f
                    val hiB = if (cfg.positive) 2.0f else 1f
                    listOf(stageF32(s, cfg.dims, 42, loA, hiA), stageF32(s, cfg.dims, 43, loB, hiB))
                },
            )
        }

        // Broadcast binary ops
        specs += Spec(
            id = "ARITH-BC-001",
            name = "Add Row Broadcast 1024x1024",
            category = "arithmetic",
            operation = "broadcast",
            shapeSummary = "1024x1024 + 1024",
            buildFunction = {
                DxirBuilder.function("arith_bc_001") {
                    val t = DxirType(F32, listOf(1024, 1024))
                    val a = param("a", t)
                    val b = param("b", DxirType(F32, listOf(1024)))
                    listOf(op(OpKind.ADD, listOf(a, bcast(b, listOf(1024, 1024), listOf(1))), t))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(1024, 1024), 42), stageF32(s, listOf(1024), 43)) },
        )
        specs += Spec(
            id = "ARITH-BC-002",
            name = "Add Scalar Broadcast 1024x1024",
            category = "arithmetic",
            operation = "broadcast",
            shapeSummary = "1024x1024 + scalar",
            buildFunction = {
                DxirBuilder.function("arith_bc_002") {
                    val t = DxirType(F32, listOf(1024, 1024))
                    val a = param("a", t)
                    val b = param("b", DxirType(F32, emptyList()))
                    listOf(op(OpKind.ADD, listOf(a, bcast(b, listOf(1024, 1024), emptyList())), t))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(1024, 1024), 42), s.bufferFromHostF32(floatArrayOf(2.0f), emptyList())) },
        )
        specs += Spec(
            id = "ARITH-BC-003",
            name = "Multiply Last Dim Broadcast 32x64x128",
            category = "arithmetic",
            operation = "broadcast",
            shapeSummary = "32x64x128 * 128",
            buildFunction = {
                DxirBuilder.function("arith_bc_003") {
                    val t = DxirType(F32, listOf(32, 64, 128))
                    val a = param("a", t)
                    val b = param("b", DxirType(F32, listOf(128)))
                    listOf(op(OpKind.MUL, listOf(a, bcast(b, listOf(32, 64, 128), listOf(2))), t))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(32, 64, 128), 42), stageF32(s, listOf(128), 43)) },
        )

        // Unary ops
        val unaries = listOf(
            Triple("ARITH-U-001", "Exp 1024x1024", Pair(OpKind.EXP, listOf(1024, 1024))),
            Triple("ARITH-U-002", "Log 4096x4096", Pair(OpKind.LOG, listOf(4096, 4096))),
            Triple("ARITH-U-003", "Tanh 1024x1024", Pair(OpKind.TANH, listOf(1024, 1024))),
            Triple("ARITH-U-004", "Sqrt 4096x4096", Pair(OpKind.SQRT, listOf(4096, 4096))),
            Triple("ARITH-U-005", "Rsqrt 4096x4096", Pair(OpKind.RSQRT, listOf(4096, 4096))),
            Triple("ARITH-U-006", "Sigmoid 1024x1024", Pair(OpKind.SIGMOID, listOf(1024, 1024))),
        )
        for ((id, name, opDims) in unaries) {
            val (opKind, dims) = opDims
            specs += Spec(
                id = id,
                name = name,
                category = "arithmetic",
                operation = "unary",
                shapeSummary = dims.joinToString("x"),
                buildFunction = {
                    DxirBuilder.function(id.lowercase().replace('-', '_')) {
                        val t = DxirType(F32, dims)
                        val a = param("a", t)
                        listOf(op(opKind, listOf(a), t))
                    }
                },
                stageInputs = { s -> listOf(stageF32(s, dims, 42, 0.1f, 10.0f)) },
            )
        }

        return specs
    }

    // ---- 3. Reduction (6) ----

    private fun reductionSpecs(): List<Spec> {
        data class RedCfg(val id: String, val name: String, val op: OpKind, val inDims: List<Int>, val redDims: List<Int>, val outDims: List<Int>)
        val configs = listOf(
            RedCfg("RED-001", "Global Sum 1024x1024", OpKind.SUM, listOf(1024, 1024), listOf(0, 1), emptyList()),
            RedCfg("RED-002", "Row-wise Sum 1024x1024", OpKind.SUM, listOf(1024, 1024), listOf(1), listOf(1024)),
            RedCfg("RED-003", "Column-wise Sum 1024x1024", OpKind.SUM, listOf(1024, 1024), listOf(0), listOf(1024)),
            RedCfg("RED-004", "Row-wise Max 4096x4096", OpKind.MAX, listOf(4096, 4096), listOf(1), listOf(4096)),
            RedCfg("RED-005", "LayerNorm Reduction 32x128x768", OpKind.SUM, listOf(32, 128, 768), listOf(2), listOf(32, 128)),
            RedCfg("RED-006", "Attention Reduction 32x12x512x512", OpKind.SUM, listOf(32, 12, 512, 512), listOf(3), listOf(32, 12, 512)),
        )
        return configs.map { cfg ->
            Spec(
                id = cfg.id,
                name = cfg.name,
                category = "reduction",
                operation = "reduce",
                shapeSummary = "${cfg.inDims.joinToString("x")} axis=${cfg.redDims}",
                buildFunction = {
                    DxirBuilder.function(cfg.id.lowercase().replace('-', '_')) {
                        val a = param("a", DxirType(F32, cfg.inDims))
                        listOf(op(cfg.op, listOf(a), DxirType(F32, cfg.outDims), mapOf("reduction_dims" to cfg.redDims)))
                    }
                },
                stageInputs = { s -> listOf(stageF32(s, cfg.inDims, 42)) },
            )
        }
    }

    // ---- 4. Convolution (8) ----

    private fun convolutionSpecs(): List<Spec> {
        // Exact MLXBenchmarks.swift ResNet shapes, expressed in Tlaloc's native NCHW CONV2D layout
        // so FLOPs, input/output element counts, kernel sizes, strides, and paddings match 100%.
        data class ConvCfg(
            val id: String,
            val name: String,
            val n: Int,
            val h: Int,
            val w: Int,
            val cin: Int,
            val cout: Int,
            val k: Int,
            val s: Int,
            val p: Int,
            val biasRelu: Boolean = false,
        )
        val configs = listOf(
            ConvCfg("CONV-001", "Conv2D 1x224x224x3->64 k7s2p3", 1, 224, 224, 3, 64, 7, 2, 3),
            ConvCfg("CONV-002", "Conv2D 1x56x56x64->64 k3s1p1", 1, 56, 56, 64, 64, 3, 1, 1),
            ConvCfg("CONV-003", "Conv2D 1x28x28x128->128 k3s1p1", 1, 28, 28, 128, 128, 3, 1, 1),
            ConvCfg("CONV-004", "Conv2D 1x14x14x256->256 k3s1p1", 1, 14, 14, 256, 256, 3, 1, 1),
            ConvCfg("CONV-005", "Conv2D 32x56x56x64->64 k3s1p1", 32, 56, 56, 64, 64, 3, 1, 1),
            ConvCfg("CONV-006", "Conv2D 1x112x112x32->32 k1s1p0", 1, 112, 112, 32, 32, 1, 1, 0),
            ConvCfg("CONV-007", "Conv2D 1x56x56x128->128 k3s1p1", 1, 56, 56, 128, 128, 3, 1, 1),
            ConvCfg("CONV-008", "Conv2D+Bias+ReLU 1x56x56x64->64 k3s1p0", 1, 56, 56, 64, 64, 3, 1, 0, biasRelu = true),
        )
        return configs.map { cfg ->
            val outH = (cfg.h + 2 * cfg.p - cfg.k) / cfg.s + 1
            val outW = (cfg.w + 2 * cfg.p - cfg.k) / cfg.s + 1
            val inDims = listOf(cfg.n, cfg.cin, cfg.h, cfg.w)
            val kerDims = listOf(cfg.cout, cfg.cin, cfg.k, cfg.k)
            val outDims = listOf(cfg.n, cfg.cout, outH, outW)
            Spec(
                id = cfg.id,
                name = cfg.name,
                category = "convolution",
                operation = if (cfg.biasRelu) "conv2d_bias_relu" else "conv2d",
                shapeSummary = "${cfg.n}x${cfg.h}x${cfg.w}x${cfg.cin}->${cfg.cout} k${cfg.k}s${cfg.s}p${cfg.p}",
                buildFunction = {
                    DxirBuilder.function(cfg.id.lowercase().replace('-', '_')) {
                        val x = param("x", DxirType(F32, inDims))
                        val w = param("w", DxirType(F32, kerDims))
                        val outT = DxirType(F32, outDims)
                        val conv = op(
                            OpKind.CONV2D,
                            listOf(x, w),
                            outT,
                            mapOf(
                                "window_strides" to listOf(cfg.s, cfg.s),
                                "padding" to listOf(listOf(cfg.p, cfg.p), listOf(cfg.p, cfg.p)),
                            ),
                        )
                        if (cfg.biasRelu) {
                            val b = param("b", DxirType(F32, listOf(cfg.cout)))
                            val biased = op(OpKind.ADD, listOf(conv, bcast(b, outDims, listOf(1))), outT)
                            listOf(op(OpKind.RELU, listOf(biased), outT))
                        } else {
                            listOf(conv)
                        }
                    }
                },
                stageInputs = { s ->
                    val list = mutableListOf(
                        stageF32(s, inDims, 42),
                        stageScaledF32(s, kerDims, 43, 0.01f),
                    )
                    if (cfg.biasRelu) list += stageScaledF32(s, listOf(cfg.cout), 44, 0.01f)
                    list
                },
            )
        }
    }

    // ---- 5. Normalization (4) ----

    private fun normalizationSpecs(): List<Spec> {
        val configs = listOf(
            Triple("NORM-LN-001", "LayerNorm 1x128x768", listOf(1, 128, 768)),
            Triple("NORM-LN-002", "LayerNorm 32x128x768", listOf(32, 128, 768)),
            Triple("NORM-LN-003", "LayerNorm 1x512x1024", listOf(1, 512, 1024)),
            Triple("NORM-LN-004", "LayerNorm 8x2048x768", listOf(8, 2048, 768)),
        )
        return configs.map { (id, name, dims) ->
            val hidden = dims[2]
            Spec(
                id = id,
                name = name,
                category = "normalization",
                operation = "layer_norm",
                shapeSummary = dims.joinToString("x"),
                buildFunction = {
                    DxirBuilder.function(id.lowercase().replace('-', '_')) {
                        val t = DxirType(F32, dims)
                        val x = param("x", t)
                        val gamma = param("gamma", DxirType(F32, listOf(hidden)))
                        val beta = param("beta", DxirType(F32, listOf(hidden)))
                        val norm = op(OpKind.LAYERNORM, listOf(x), t, mapOf("axis" to 2, "eps" to 1e-5))
                        val scaled = op(OpKind.MUL, listOf(norm, bcast(gamma, dims, listOf(2))), t)
                        val out = op(OpKind.ADD, listOf(scaled, bcast(beta, dims, listOf(2))), t)
                        listOf(out)
                    }
                },
                stageInputs = { s ->
                    listOf(
                        stageF32(s, dims, 42),
                        stageConstF32(s, listOf(hidden), 1.0f),
                        stageConstF32(s, listOf(hidden), 0.0f),
                    )
                },
            )
        }
    }

    // ---- 6. Model Transformer (5) ----

    private fun transformerSpecs(): List<Spec> {
        val specs = mutableListOf<Spec>()

        specs += Spec(
            id = "XFMR-INF-005",
            name = "Softmax 8x12x128x128",
            category = "model_transformer",
            operation = "softmax",
            shapeSummary = "8x12x128x128 axis=-1",
            buildFunction = {
                DxirBuilder.function("xfmr_inf_005") {
                    val t = DxirType(F32, listOf(8, 12, 128, 128))
                    val x = param("x", t)
                    listOf(op(OpKind.SOFTMAX, listOf(x), t, mapOf("axis" to 3)))
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(8, 12, 128, 128), 42, -5f, 5f)) },
        )

        val attnConfigs = listOf(
            Triple("ATTN-001", "Attention 1x12x128x64", listOf(1, 12, 128, 64)),
            Triple("ATTN-002", "Attention 8x12x128x64", listOf(8, 12, 128, 64)),
            Triple("ATTN-003", "Attention 1x12x512x64", listOf(1, 12, 512, 64)),
            Triple("ATTN-004", "Attention 32x8x128x64", listOf(32, 8, 128, 64)),
        )
        for ((id, name, dims) in attnConfigs) {
            val (b, h, seq, d) = dims
            val scale = (1.0 / sqrt(d.toDouble())).toFloat()
            val qkvT = DxirType(F32, listOf(b, h, seq, d))
            val ktT = DxirType(F32, listOf(b, h, d, seq))
            val scoreDims = listOf(b, h, seq, seq)
            val scoreT = DxirType(F32, scoreDims)
            specs += Spec(
                id = id,
                name = name,
                category = "model_transformer",
                operation = "attention",
                shapeSummary = "${b}x${h}x${seq}x${d}",
                buildFunction = {
                    DxirBuilder.function(id.lowercase().replace('-', '_')) {
                        val q = param("q", qkvT)
                        val k = param("k", qkvT)
                        val v = param("v", qkvT)
                        val kt = op(OpKind.TRANSPOSE, listOf(k), ktT, mapOf("permutation" to listOf(0, 1, 3, 2)))
                        val rawScores = op(OpKind.MATMUL, listOf(q, kt), scoreT)
                        val scaled = op(OpKind.MUL, listOf(rawScores, scalarBcast(scale, scoreDims)), scoreT)
                        val weights = op(OpKind.SOFTMAX, listOf(scaled), scoreT, mapOf("axis" to 3))
                        listOf(op(OpKind.MATMUL, listOf(weights, v), qkvT))
                    }
                },
                stageInputs = { s ->
                    listOf(
                        stageF32(s, dims, 42),
                        stageF32(s, dims, 43),
                        stageF32(s, dims, 44),
                    )
                },
            )
        }

        return specs
    }

    // ---- 7. Indexing (4) ----

    private fun indexingSpecs(): List<Spec> = listOf(
        Spec(
            id = "IDX-001",
            name = "Slice 1024x1024 -> 512x512",
            category = "indexing",
            operation = "slice",
            shapeSummary = "1024x1024 [256:768, 256:768]",
            buildFunction = {
                DxirBuilder.function("idx_001") {
                    val a = param("a", DxirType(F32, listOf(1024, 1024)))
                    listOf(
                        op(
                            OpKind.SLICE,
                            listOf(a),
                            DxirType(F32, listOf(512, 512)),
                            mapOf(
                                "start_indices" to listOf(256, 256),
                                "limit_indices" to listOf(768, 768),
                                "strides" to listOf(1, 1),
                            ),
                        ),
                    )
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(1024, 1024), 42)) },
        ),
        Spec(
            id = "IDX-004",
            name = "Gather Embedding 10000x256",
            category = "indexing",
            operation = "gather",
            shapeSummary = "table 10000x256, 1024 idx",
            buildFunction = {
                DxirBuilder.function("idx_004") {
                    val table = param("table", DxirType(F32, listOf(10000, 256)))
                    val indices = param("indices", DxirType(I32, listOf(1024)))
                    listOf(op(OpKind.EMBEDDING, listOf(table, indices), DxirType(F32, listOf(1024, 256))))
                }
            },
            stageInputs = { s ->
                listOf(
                    stageF32(s, listOf(10000, 256), 42),
                    stageI32(s, listOf(1024), 43, 10000),
                )
            },
        ),
        Spec(
            id = "IDX-006",
            name = "Concatenate 4x 512x512",
            category = "indexing",
            operation = "concatenate",
            shapeSummary = "4x 512x512 -> 2048x512",
            buildFunction = {
                DxirBuilder.function("idx_006") {
                    val t = DxirType(F32, listOf(512, 512))
                    val ins = (0 until 4).map { param("a$it", t) }
                    listOf(op(OpKind.CONCAT, ins, DxirType(F32, listOf(2048, 512)), mapOf("dimension" to 0)))
                }
            },
            stageInputs = { s -> (0 until 4).map { stageF32(s, listOf(512, 512), 42 + it) } },
        ),
        Spec(
            id = "IDX-007",
            name = "Pad 512x512 -> 640x640",
            category = "indexing",
            operation = "pad",
            shapeSummary = "512x512 pad=64 -> 640x640",
            buildFunction = {
                DxirBuilder.function("idx_007") {
                    val a = param("a", DxirType(F32, listOf(512, 512)))
                    listOf(
                        op(
                            OpKind.PAD,
                            listOf(a),
                            DxirType(F32, listOf(640, 640)),
                            mapOf("low" to listOf(64, 64), "high" to listOf(64, 64)),
                        ),
                    )
                }
            },
            stageInputs = { s -> listOf(stageF32(s, listOf(512, 512), 42)) },
        ),
    )

    // ---- 8. Model MLP (5) ----

    private fun mlpSpecs(): List<Spec> {
        val specs = mutableListOf<Spec>()

        data class MlpCfg(val id: String, val name: String, val bs: Int, val layers: List<Int>)
        val mlps = listOf(
            MlpCfg("MLP-INF-001", "MLP 784->256->10 (BS=1)", 1, listOf(784, 256, 10)),
            MlpCfg("MLP-INF-002", "MLP 784->256->10 (BS=32)", 32, listOf(784, 256, 10)),
            MlpCfg("MLP-INF-003", "MLP 784->256->10 (BS=128)", 128, listOf(784, 256, 10)),
            MlpCfg("MLP-INF-004", "MLP 784->512->256->128->10 (BS=32)", 32, listOf(784, 512, 256, 128, 10)),
        )
        for (cfg in mlps) {
            specs += Spec(
                id = cfg.id,
                name = cfg.name,
                category = "model_mlp",
                operation = "mlp_inference",
                shapeSummary = "BS=${cfg.bs} ${cfg.layers.joinToString("->")}",
                buildFunction = {
                    DxirBuilder.function(cfg.id.lowercase().replace('-', '_')) {
                        var x: DxirNode = param("x", DxirType(F32, listOf(cfg.bs, cfg.layers[0])))
                        for (i in 0 until cfg.layers.size - 1) {
                            val dIn = cfg.layers[i]
                            val dOut = cfg.layers[i + 1]
                            val w = param("w$i", DxirType(F32, listOf(dIn, dOut)))
                            val b = param("b$i", DxirType(F32, listOf(dOut)))
                            val outDims = listOf(cfg.bs, dOut)
                            val outT = DxirType(F32, outDims)
                            val mm = op(OpKind.MATMUL, listOf(x, w), outT)
                            x = op(OpKind.ADD, listOf(mm, bcast(b, outDims, listOf(1))), outT)
                            if (i < cfg.layers.size - 2) {
                                x = op(OpKind.RELU, listOf(x), outT)
                            }
                        }
                        listOf(x)
                    }
                },
                stageInputs = { s ->
                    val bufs = mutableListOf(stageF32(s, listOf(cfg.bs, cfg.layers[0]), 42))
                    for (i in 0 until cfg.layers.size - 1) {
                        bufs += stageScaledF32(s, listOf(cfg.layers[i], cfg.layers[i + 1]), 50 + i, 0.01f)
                        bufs += stageConstF32(s, listOf(cfg.layers[i + 1]), 0f)
                    }
                    bufs
                },
            )
        }

        // MLP-INF-005: exact MLXBenchmarks.swift TransformerFFNBenchmark shape:
        // [32, 128, 768] -> flat [4096, 768] -> 3072 (h * sigmoid(1.702 * h)) -> 768 -> [32, 128, 768]
        val bs = 32
        val seq = 128
        val hidden = 768
        val ffn = 3072
        val m = bs * seq
        specs += Spec(
            id = "MLP-INF-005",
            name = "FFN 768->3072->768 GELU (BS=32, Seq=128)",
            category = "model_mlp",
            operation = "ffn_gelu",
            shapeSummary = "32x128x768 -> 3072 -> 768",
            buildFunction = {
                DxirBuilder.function("mlp_inf_005") {
                    val x = param("x", DxirType(F32, listOf(bs, seq, hidden)))
                    val w1 = param("w1", DxirType(F32, listOf(hidden, ffn)))
                    val b1 = param("b1", DxirType(F32, listOf(ffn)))
                    val w2 = param("w2", DxirType(F32, listOf(ffn, hidden)))
                    val b2 = param("b2", DxirType(F32, listOf(hidden)))

                    val flatT = DxirType(F32, listOf(m, hidden))
                    val hT = DxirType(F32, listOf(m, ffn))
                    val flat = op(OpKind.RESHAPE, listOf(x), flatT)
                    val h1 = op(OpKind.ADD, listOf(op(OpKind.MATMUL, listOf(flat, w1), hT), bcast(b1, listOf(m, ffn), listOf(1))), hT)
                    val scaled = op(OpKind.MUL, listOf(h1, scalarBcast(1.702f, listOf(m, ffn))), hT)
                    val gate = op(OpKind.SIGMOID, listOf(scaled), hT)
                    val act = op(OpKind.MUL, listOf(h1, gate), hT)
                    val y = op(OpKind.ADD, listOf(op(OpKind.MATMUL, listOf(act, w2), flatT), bcast(b2, listOf(m, hidden), listOf(1))), flatT)
                    listOf(op(OpKind.RESHAPE, listOf(y), DxirType(F32, listOf(bs, seq, hidden))))
                }
            },
            stageInputs = { s ->
                listOf(
                    stageF32(s, listOf(bs, seq, hidden), 42),
                    stageScaledF32(s, listOf(hidden, ffn), 43, 0.02f),
                    stageConstF32(s, listOf(ffn), 0f),
                    stageScaledF32(s, listOf(ffn, hidden), 44, 0.02f),
                    stageConstF32(s, listOf(hidden), 0f),
                )
            },
        )

        return specs
    }

    /** All 65 benchmarks in the exact same order as MetalHLO's `MLXBenchmarks.all()`. */
    val all: List<Spec> by lazy {
        matrixSpecs() +
            arithmeticSpecs() +
            reductionSpecs() +
            convolutionSpecs() +
            normalizationSpecs() +
            transformerSpecs() +
            indexingSpecs() +
            mlpSpecs()
    }

    // ---- execution & timing ----

    fun measure(
        session: PjrtSession,
        spec: Spec,
        warmup: Int = 10,
        iterations: Int = 50,
    ): Timing {
        val fn = spec.buildFunction()
        val inputs = spec.stageInputs(session)
        try {
            val tComp0 = System.nanoTime()
            session.prepare(fn, cacheKey = spec.id)
            val compileMs = (System.nanoTime() - tComp0) / 1e6

            // First warmup validates argument shapes/dtypes; subsequent calls skip redundant FFM checks.
            session.validateArguments = true
            val first = session.executeOn(fn, inputs, cacheKey = spec.id)
            require(first.size == fn.returns.size) { "${spec.id}: expected ${fn.returns.size} outputs, got ${first.size}" }
            first.forEach { it.close() }

            session.validateArguments = false
            repeat((warmup - 1).coerceAtLeast(0)) {
                val outs = session.executeOn(fn, inputs, cacheKey = spec.id)
                outs.forEach { it.close() }
            }

            val samplesMs = DoubleArray(iterations)
            for (i in 0 until iterations) {
                val t0 = System.nanoTime()
                val outs = session.executeOn(fn, inputs, cacheKey = spec.id)
                val t1 = System.nanoTime()
                outs.forEach { it.close() }
                samplesMs[i] = (t1 - t0) / 1e6
            }

            val sorted = samplesMs.sorted()
            val mean = samplesMs.average()
            val variance = samplesMs.sumOf { (it - mean) * (it - mean) } / samplesMs.size
            val median = sorted[sorted.size / 2]
            val p10 = sorted[(sorted.size * 0.10).toInt().coerceIn(0, sorted.lastIndex)]
            val p90 = sorted[(sorted.size * 0.90).toInt().coerceIn(0, sorted.lastIndex)]
            return Timing(
                meanMs = mean,
                medianMs = median,
                stdDevMs = sqrt(variance),
                minMs = sorted.first(),
                maxMs = sorted.last(),
                p10Ms = p10,
                p90Ms = p90,
                compileMs = compileMs,
                iterations = iterations,
            )
        } finally {
            inputs.forEach { it.close() }
        }
    }

    // ---- MLX baseline JSON parser (reads MetalHLO mlx-comparison OR run_mlx_bench.py output) ----

    fun loadMlxBaselines(path: Path): Map<String, MlxBaseline> {
        val root = parseJson(Files.readString(path)) as JsonObject
        val arr = root.arr("results")
        val out = LinkedHashMap<String, MlxBaseline>()
        for (el in arr.elements) {
            val obj = el as JsonObject
            val id = obj.str("id")
            val mlxMean = (obj["mlxMeanMs"] as JsonNumber).value
            val mlxStd = (obj["mlxStdDevMs"] as? JsonNumber)?.value ?: 0.0
            val mhloMean = (obj["metalHLOMeanMs"] as? JsonNumber)?.value
            out[id] = MlxBaseline(id, mlxMean, mlxStd, mhloMean)
        }
        return out
    }

    fun geomean(values: List<Double>): Double {
        if (values.isEmpty()) return 1.0
        return exp(values.sumOf { ln(it) } / values.size)
    }

    // ---- report formatting ----

    fun formatMarkdown(
        optLabel: String,
        warmup: Int,
        iterations: Int,
        rows: List<BenchRow>,
    ): String {
        val compared = rows.filter { it.speedupVsMlx != null }
        val sb = StringBuilder()
        sb.appendLine("# Tlaloc (MetalHLO $optLabel) vs MLX Comparison Report")
        sb.appendLine()
        sb.appendLine("**Timestamp:** ${Instant.now()}")
        sb.appendLine("**Config:** MetalHLO `$optLabel`, warmup=$warmup, iterations=$iterations (all 65 shapes matched 1:1 with MLX)")
        sb.appendLine()

        if (compared.isNotEmpty()) {
            val wins = compared.count { it.speedupVsMlx!! > 1.0 }
            val losses = compared.size - wins
            val geo = geomean(compared.map { it.speedupVsMlx!! })
            val avg = compared.map { it.speedupVsMlx!! }.average()
            sb.appendLine("## Summary")
            sb.appendLine()
            sb.appendLine("| Metric | Value |")
            sb.appendLine("|--------|-------|")
            sb.appendLine("| Total Benchmarks | ${compared.size} |")
            sb.appendLine("| Tlaloc Faster | $wins (${fmt(100.0 * wins / compared.size, 1)}%) |")
            sb.appendLine("| MLX Faster | $losses (${fmt(100.0 * losses / compared.size, 1)}%) |")
            sb.appendLine("| Geometric Mean Speedup (vs MLX) | **${fmt(geo, 2)}×** |")
            sb.appendLine("| Arithmetic Mean Speedup (vs MLX) | **${fmt(avg, 2)}×** |")
            sb.appendLine()

            sb.appendLine("## By Category")
            sb.appendLine()
            sb.appendLine("| Category | Count | Tlaloc Wins | Geomean vs MLX | Median Tlaloc / MLX |")
            sb.appendLine("|----------|------:|------------:|---------------:|--------------------:|")
            for ((cat, catRows) in compared.groupBy { it.spec.category }.toSortedMap()) {
                val cWins = catRows.count { it.speedupVsMlx!! > 1.0 }
                val cGeo = geomean(catRows.map { it.speedupVsMlx!! })
                val cMedRatio = catRows.map { it.speedupVsMlx!! }.sorted()[catRows.size / 2]
                sb.appendLine("| `$cat` | ${catRows.size} | $cWins/${catRows.size} | **${fmt(cGeo, 2)}×** | ${fmt(cMedRatio, 2)}× |")
            }
            sb.appendLine()
        }

        sb.appendLine("## Detailed Results")
        sb.appendLine()
        for ((cat, catRows) in rows.groupBy { it.spec.category }.toSortedMap()) {
            sb.appendLine("### ${cat.uppercase()}")
            sb.appendLine()
            sb.appendLine("| ID | Operation / Shape | Tlaloc mean (ms) | Tlaloc med (ms) | MLX mean (ms) | Speedup vs MLX | Winner |")
            sb.appendLine("|----|-------------------|-----------------:|----------------:|--------------:|---------------:|--------|")
            for (r in catRows.sortedBy { it.spec.id }) {
                val mlxStr = r.baseline?.let { fmt(it.mlxMeanMs, 3) } ?: "-"
                val spdStr = r.speedupVsMlx?.let { "${fmt(it, 2)}×" } ?: "-"
                val winStr = r.speedupVsMlx?.let { if (it > 1.0) "Tlaloc" else "MLX" } ?: "-"
                sb.appendLine(
                    "| ${r.spec.id} | ${r.spec.shapeSummary} | ${fmt(r.timing.meanMs, 3)} | " +
                        "${fmt(r.timing.medianMs, 3)} | $mlxStr | $spdStr | $winStr |",
                )
            }
            sb.appendLine()
        }
        return sb.toString()
    }

    fun formatJson(
        optLabel: String,
        warmup: Int,
        iterations: Int,
        rows: List<BenchRow>,
    ): String {
        val compared = rows.filter { it.speedupVsMlx != null }
        val wins = compared.count { it.speedupVsMlx!! > 1.0 }
        val geo = geomean(compared.map { it.speedupVsMlx!! })
        val avg = if (compared.isEmpty()) 1.0 else compared.map { it.speedupVsMlx!! }.average()
        val sb = StringBuilder()
        sb.appendLine("{")
        sb.appendLine("  \"timestamp\": \"${Instant.now()}\",")
        sb.appendLine("  \"optLevel\": \"$optLabel\",")
        sb.appendLine("  \"warmup\": $warmup,")
        sb.appendLine("  \"iterations\": $iterations,")
        sb.appendLine("  \"summary\": {")
        sb.appendLine("    \"totalBenchmarks\": ${rows.size},")
        sb.appendLine("    \"comparedBenchmarks\": ${compared.size},")
        sb.appendLine("    \"tlalocFaster\": $wins,")
        sb.appendLine("    \"mlxFaster\": ${compared.size - wins},")
        sb.appendLine("    \"geometricMeanSpeedup\": ${fmt(geo, 4)},")
        sb.appendLine("    \"averageSpeedup\": ${fmt(avg, 4)}")
        sb.appendLine("  },")
        sb.appendLine("  \"results\": [")
        rows.forEachIndexed { idx, r ->
            val comma = if (idx < rows.lastIndex) "," else ""
            val mlxField = r.baseline?.let { fmt(it.mlxMeanMs, 6) } ?: "null"
            val mhloField = r.baseline?.metalHloMeanMs?.let { fmt(it, 6) } ?: "null"
            val spdField = r.speedupVsMlx?.let { fmt(it, 4) } ?: "null"
            sb.appendLine(
                "    {\"id\": \"${r.spec.id}\", \"name\": \"${r.spec.name}\", \"category\": \"${r.spec.category}\", " +
                    "\"operation\": \"${r.spec.operation}\", \"shape\": \"${r.spec.shapeSummary}\", " +
                    "\"tlalocMeanMs\": ${fmt(r.timing.meanMs, 6)}, \"tlalocMedianMs\": ${fmt(r.timing.medianMs, 6)}, " +
                    "\"tlalocStdDevMs\": ${fmt(r.timing.stdDevMs, 6)}, \"tlalocCompileMs\": ${fmt(r.timing.compileMs, 3)}, " +
                    "\"mlxMeanMs\": $mlxField, \"metalHLOMeanMs\": $mhloField, \"speedupVsMlx\": $spdField}$comma",
            )
        }
        sb.appendLine("  ]")
        sb.appendLine("}")
        return sb.toString()
    }

    private fun fmt(v: Double, decimals: Int): String = String.format(Locale.US, "%.${decimals}f", v)
}

/**
 * CLI entry point invoked by `./gradlew :benchmarks:mlxComparison`.
 *
 * Options (CLI args or `TLALOC_MLX_*` env vars):
 *   --opt O0|O1|O2|O3      MetalHLO optimization level (default O3)
 *   --quick                3 warmup, 10 measurements (default 10 warmup, 50 measurements)
 *   --category <name>      Run only one category
 *   --filter <substring>   Run only matching IDs/names/operations
 *   --mlx-json <path>      MLX baseline JSON (from MetalHLO mlx-comparison or run_mlx_bench.py)
 *   --output <path.json>   Write JSON report and sibling .md report
 */
fun main(args: Array<String>) {
    var optStr = System.getenv("TLALOC_MLX_OPT") ?: "O3"
    var quick = System.getenv("TLALOC_MLX_QUICK") == "1"
    var category: String? = System.getenv("TLALOC_MLX_CATEGORY")?.takeIf { it.isNotBlank() }
    var filter: String? = System.getenv("TLALOC_MLX_FILTER")?.takeIf { it.isNotBlank() }
    var mlxJson: String? = System.getenv("TLALOC_MLX_BASELINE")?.takeIf { it.isNotBlank() }
    var outputPath: String? = System.getenv("TLALOC_MLX_OUT")?.takeIf { it.isNotBlank() }

    var i = 0
    while (i < args.size) {
        when (args[i]) {
            "--opt" -> { optStr = args[++i] }
            "--quick", "-q" -> { quick = true }
            "--category", "-c" -> { category = args[++i] }
            "--filter", "-f" -> { filter = args[++i] }
            "--mlx-json" -> { mlxJson = args[++i] }
            "--output", "-o" -> { outputPath = args[++i] }
            else -> if (!args[i].startsWith("-")) filter = args[i]
        }
        i++
    }

    check(PjrtBinaries.metalPluginPath != null && PjrtBinaries.metalAvailable) {
        "MetalHLO plugin / Apple Silicon GPU not available.\n${PjrtBinaries.pluginSearchReport}"
    }

    val effort = when (optStr.uppercase()) {
        "O0" -> CompileOptions.EffortLevel.O0
        "O1" -> CompileOptions.EffortLevel.O1
        "O2" -> CompileOptions.EffortLevel.O2
        "O3" -> CompileOptions.EffortLevel.O3
        else -> error("Unknown optimization level '$optStr' (expected O0, O1, O2, or O3)")
    }

    val warmup = if (quick) 3 else 10
    val iterations = if (quick) 10 else 50
    val baselines = mlxJson?.let { TlalocMlxBenchSuite.loadMlxBaselines(Path.of(it)) } ?: emptyMap()

    var specs = TlalocMlxBenchSuite.all
    if (category != null) specs = specs.filter { it.category.equals(category, ignoreCase = true) }
    if (filter != null) {
        val tokens = filter.split(',').map { it.trim() }.filter { it.isNotEmpty() }
        specs = specs.filter { spec ->
            tokens.any { tok ->
                spec.id.contains(tok, ignoreCase = true) ||
                    spec.name.contains(tok, ignoreCase = true) ||
                    spec.operation.contains(tok, ignoreCase = true)
            }
        }
    }

    println("================================================================================")
    println("  Tlaloc (MetalHLO ${effort.name}) vs MLX — ${specs.size} Benchmarks")
    println("  Warmup: $warmup | Timed: $iterations | MLX baseline: ${mlxJson ?: "none"}")
    println("================================================================================")

    val rows = mutableListOf<TlalocMlxBenchSuite.BenchRow>()
    val compileOptions = CompileOptions(optimizationLevel = effort)
    val tStart = System.nanoTime()

    PjrtSession(target = PjrtTarget.Metal, compileOptions = compileOptions).use { session ->
        println("Device platform: ${session.platformName()}")
        // Warm up JVM JIT + FFM downcall handles before timing benchmark #1 (Swift/MLX is AOT).
        if (specs.isNotEmpty()) {
            val jitSpec = TlalocMlxBenchSuite.all.first()
            TlalocMlxBenchSuite.measure(session, jitSpec, warmup = 5, iterations = 30)
        }
        println()
        for ((idx, spec) in specs.withIndex()) {
            val pct = (100 * (idx + 1)) / specs.size
            val timing = TlalocMlxBenchSuite.measure(session, spec, warmup = warmup, iterations = iterations)
            val base = baselines[spec.id]
            val row = TlalocMlxBenchSuite.BenchRow(spec, timing, base)
            rows += row
            val cmp = row.speedupVsMlx?.let { spd ->
                val who = if (spd > 1.0) "Tlaloc %.2fx faster".format(Locale.US, spd) else "MLX %.2fx faster".format(Locale.US, 1.0 / spd)
                " | MLX: %.3fms | %s".format(Locale.US, base!!.mlxMeanMs, who)
            } ?: ""
            println("[%3d%%] %-14s Tlaloc: %7.3fms (med %7.3fms)%s".format(Locale.US, pct, spec.id, timing.meanMs, timing.medianMs, cmp))
        }
    }

    val totalSec = (System.nanoTime() - tStart) / 1e9
    println()
    println(TlalocMlxBenchSuite.formatMarkdown(effort.name, warmup, iterations, rows))
    println("Total elapsed: %.1f s".format(Locale.US, totalSec))

    if (outputPath != null) {
        val jsonPath = Path.of(outputPath)
        jsonPath.parent?.let { Files.createDirectories(it) }
        Files.writeString(jsonPath, TlalocMlxBenchSuite.formatJson(effort.name, warmup, iterations, rows))
        val mdPath = Path.of(outputPath.removeSuffix(".json") + ".md")
        Files.writeString(mdPath, TlalocMlxBenchSuite.formatMarkdown(effort.name, warmup, iterations, rows))
        println("Saved JSON: $jsonPath")
        println("Saved Markdown: $mdPath")
    }
}
