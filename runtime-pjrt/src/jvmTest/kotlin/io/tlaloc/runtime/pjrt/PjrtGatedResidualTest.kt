package io.tlaloc.runtime.pjrt

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.F8E4M3FN
import io.tlaloc.core.bf16BitsToFloatArray
import io.tlaloc.core.f8e4m3fnToFloat
import io.tlaloc.core.floatArrayToBf16Bits
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.GatedResidualPrepAttrs
import io.tlaloc.ir.OpKind
import io.tlaloc.ir.passes.DxirInterpreter
import io.tlaloc.runtime.pjrt.ffm.PjrtFfiRegistry
import io.tlaloc.testing.Tolerances
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.random.Random
import kotlin.test.Test

/**
 * GPU parity tests for [OpKind.GATED_RESIDUAL_PREP] (`@tlaloc_hc_prep`) and
 * [OpKind.GATED_RESIDUAL_MIX] (`@tlaloc_hc_mix`) against [DxirInterpreter] on GB10:
 * covers both the Qwen4 fast path (`N=4, D=2048`) and generic shapes (`N=3, D=35`),
 * with and without fused residual inject.
 */
class PjrtGatedResidualTest {

    private val library = Path.of("..", "triton", "backends", "tlaloc", "libtlaloc_kernels.so").toAbsolutePath().normalize()

    private fun registered(): Boolean {
        if (!TestBackend.deviceAvailable || TestBackend.isTpu || !Files.isRegularFile(library)) return false
        PjrtFfiRegistry.registerNativeLibrary(PjrtBinaries.requireCudaPlugin("PjrtGatedResidualTest"), library)
        return true
    }

    @Test
    fun prepAndMixMatchInterpreterOnFastAndGenericShapes() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val rng = Random(42)
        fun randF(n: Int, scale: Float = 0.5f) = FloatArray(n) { (rng.nextFloat() * 2f - 1f) * scale }

        TestBackend.session().use { session ->
            for ((r, n, d) in listOf(Triple(16, 4, 2048), Triple(9, 3, 35))) {
                val nd = n * d
                val streamsF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * nd, 1.0f)))
                val normF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(nd, 0.25f)))
                val injWF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(nd * n, 0.1f)))
                val prevOutF = randF(r * d, 0.5f)
                val prevWtsF = randF(r * n, 1.0f)
                val rawUpF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * nd, 10.0f)))
                val saF = FloatArray(r) { 0.01f + rng.nextFloat() * 0.05f }
                val sbF = FloatArray(nd) { 0.01f + rng.nextFloat() * 0.05f }

                val streamsB = floatArrayToBf16Bits(streamsF)
                val normB = floatArrayToBf16Bits(normF)
                val injWB = floatArrayToBf16Bits(injWF)
                val rawUpB = floatArrayToBf16Bits(rawUpF)

                for (fuseInject in listOf(false, true)) {
                    val fn = DxirBuilder.function("hc_roundtrip_${n}_${d}_$fuseInject") {
                        val pS = op(OpKind.CAST, listOf(param("streams", DxirType(F32, listOf(r, n, d)))), DxirType(BF16, listOf(r, n, d)))
                        val pG = op(OpKind.CAST, listOf(param("normGain", DxirType(F32, listOf(nd)))), DxirType(BF16, listOf(nd)))
                        val pW = op(OpKind.CAST, listOf(param("injectW", DxirType(F32, listOf(nd, n)))), DxirType(BF16, listOf(nd, n)))
                        val pUp = op(OpKind.CAST, listOf(param("rawUp", DxirType(F32, listOf(r, nd)))), DxirType(BF16, listOf(r, nd)))
                        val pSa = param("upSa", DxirType(F32, listOf(r)))
                        val pSb = param("upSb", DxirType(F32, listOf(nd)))
                        val prepAttrs = mapOf<String, Any>(GatedResidualPrepAttrs.EPS to 1e-6)
                        val (sOut, fp8, aScale, invRms, nextWts) = if (fuseInject) {
                            val pPo = param("prevOut", DxirType(F32, listOf(r, d)))
                            val pPw = param("prevWts", DxirType(F32, listOf(r, n)))
                            val prep = opMulti(
                                OpKind.GATED_RESIDUAL_PREP,
                                listOf(pS, pG, pW, pPo, pPw),
                                listOf(
                                    DxirType(BF16, listOf(r, n, d)),
                                    DxirType(F8E4M3FN, listOf(r, nd)),
                                    DxirType(F32, listOf(r)),
                                    DxirType(F32, listOf(r, n)),
                                    DxirType(F32, listOf(r, n)),
                                ),
                                prepAttrs,
                            )
                            listOf(prep.result(0), prep.result(1), prep.result(2), prep.result(3), prep.result(4))
                        } else {
                            val prep = opMulti(
                                OpKind.GATED_RESIDUAL_PREP,
                                listOf(pS, pG, pW),
                                listOf(
                                    DxirType(F8E4M3FN, listOf(r, nd)),
                                    DxirType(F32, listOf(r)),
                                    DxirType(F32, listOf(r, n)),
                                    DxirType(F32, listOf(r, n)),
                                ),
                                prepAttrs,
                            )
                            listOf(pS, prep.result(0), prep.result(1), prep.result(2), prep.result(3))
                        }
                        val mixed = op(
                            OpKind.GATED_RESIDUAL_MIX,
                            listOf(sOut, invRms, pG, pUp, pSa, pSb),
                            DxirType(F32, listOf(r, d)),
                        )
                        val sOutF = op(OpKind.CAST, listOf(sOut), DxirType(F32, listOf(r, n, d)))
                        val fp8F = op(OpKind.CAST, listOf(fp8), DxirType(F32, listOf(r, nd)))
                        listOf(sOutF, fp8F, aScale, invRms, nextWts, mixed)
                    }

                    val interpArgs = buildList {
                        add(streamsF); add(normF); add(injWF); add(rawUpF); add(saF); add(sbF)
                        if (fuseInject) { add(prevOutF); add(prevWtsF) }
                    }

                    val want = DxirInterpreter.evalFunction(fn, interpArgs)
                    val got = session.runOnHost(fn, interpArgs).map { it as FloatArray }
                    val tag = "N=$n D=$d fuseInject=$fuseInject"
                    Tolerances.assertClose(DoubleArray(got[0].size) { got[0][it].toDouble() }, DoubleArray(want[0].size) { want[0][it].toDouble() }, 1e-4, "$tag streamsOut")
                    // FP8 quantization can differ by 1 ULP on exact midpoints because of FMA rounding in sn.
                    val fp8Want = want[1]
                    val fp8Got = got[1]
                    var maxFp8Rel = 0.0
                    for (i in fp8Want.indices) {
                        val dAbs = kotlin.math.abs(fp8Got[i] - fp8Want[i]).toDouble()
                        val denom = kotlin.math.max(1.0, kotlin.math.abs(fp8Want[i]).toDouble())
                        maxFp8Rel = kotlin.math.max(maxFp8Rel, dAbs / denom)
                    }
                    assert(maxFp8Rel < 0.07) { "$tag flatFp8 max rel diff $maxFp8Rel too high" }
                    Tolerances.assertClose(DoubleArray(got[2].size) { got[2][it].toDouble() }, DoubleArray(want[2].size) { want[2][it].toDouble() }, 1e-5, "$tag aScale")
                    Tolerances.assertClose(DoubleArray(got[3].size) { got[3][it].toDouble() }, DoubleArray(want[3].size) { want[3][it].toDouble() }, 1e-5, "$tag invRms")
                    Tolerances.assertClose(DoubleArray(got[4].size) { got[4][it].toDouble() }, DoubleArray(want[4].size) { want[4][it].toDouble() }, 5e-4, "$tag nextWts")
                    Tolerances.assertClose(DoubleArray(got[5].size) { got[5][it].toDouble() }, DoubleArray(want[5].size) { want[5][it].toDouble() }, 5e-4, "$tag mixed")
                }
            }
        }
    }

    @Test
    fun fusedUpMixMatchesInterpreterOnFastAndGenericShapes() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val rng = Random(123)
        fun randF(n: Int, scale: Float = 0.5f) = FloatArray(n) { (rng.nextFloat() * 2f - 1f) * scale }

        TestBackend.session().use { session ->
            val cases = listOf(
                // Small-R tensor-core path (HcUpMix16x64Kernel: R=70 <= 128)
                listOf(70, 4, 2048, 256),
                // Large-R tensor-core path (HcUpMix64x128Kernel: R=140 > 128)
                listOf(140, 4, 2048, 256),
                // Generic fallback path (unaligned N=3, D=35, K=12)
                listOf(9, 3, 35, 12),
            )
            for ((r, n, d, k) in cases) {
                val nd = n * d
                val streamsF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * nd, 1.0f)))
                val invRmsF = FloatArray(r * n) { 0.5f + rng.nextFloat() }
                val normF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(nd, 0.25f)))
                val lowF = randF(r * k, 1.5f)
                // Quantize upW to exact e4m3fn representable floats so interpreter and CUDA see identical values
                val upWF = FloatArray(k * nd) {
                    io.tlaloc.core.saturateToF8e4m3fn((rng.nextFloat() * 2f - 1f) * 2.0f)
                }
                val sbF = FloatArray(nd) { 0.01f + rng.nextFloat() * 0.05f }

                for (emitFp8 in listOf(false, true)) {
                    val fn = DxirBuilder.function("hc_up_mix_${r}_${n}_${d}_${k}_$emitFp8") {
                        val pS = op(OpKind.CAST, listOf(param("streams", DxirType(F32, listOf(r, n, d)))), DxirType(BF16, listOf(r, n, d)))
                        val pIr = param("invRms", DxirType(F32, listOf(r, n)))
                        val pG = op(OpKind.CAST, listOf(param("normGain", DxirType(F32, listOf(nd)))), DxirType(BF16, listOf(nd)))
                        val pLow = param("low", DxirType(F32, listOf(r, k)))
                        val pUpW = op(OpKind.CAST, listOf(param("upW", DxirType(F32, listOf(k, nd)))), DxirType(F8E4M3FN, listOf(k, nd)))
                        val pSb = param("upSb", DxirType(F32, listOf(nd)))
                        if (emitFp8) {
                            val mix = opMulti(
                                OpKind.GATED_RESIDUAL_MIX,
                                listOf(pS, pIr, pG, pLow, pUpW, pSb),
                                listOf(
                                    DxirType(F32, listOf(r, d)),
                                    DxirType(F8E4M3FN, listOf(r, d)),
                                    DxirType(F32, listOf(r)),
                                ),
                            )
                            val fp8F = op(OpKind.CAST, listOf(mix.result(1)), DxirType(F32, listOf(r, d)))
                            listOf(mix.result(0), fp8F, mix.result(2))
                        } else {
                            val x = op(
                                OpKind.GATED_RESIDUAL_MIX,
                                listOf(pS, pIr, pG, pLow, pUpW, pSb),
                                DxirType(F32, listOf(r, d)),
                            )
                            listOf(x)
                        }
                    }

                    val args = listOf(streamsF, invRmsF, normF, lowF, upWF, sbF)
                    val want = DxirInterpreter.evalFunction(fn, args)
                    val got = session.runOnHost(fn, args).map { it as FloatArray }
                    val tag = "UpMix R=$r N=$n D=$d K=$k emitFp8=$emitFp8"
                    Tolerances.assertClose(
                        DoubleArray(got[0].size) { got[0][it].toDouble() },
                        DoubleArray(want[0].size) { want[0][it].toDouble() },
                        2e-3,
                        "$tag x",
                    )
                    if (emitFp8) {
                        Tolerances.assertClose(
                            DoubleArray(got[2].size) { got[2][it].toDouble() },
                            DoubleArray(want[2].size) { want[2][it].toDouble() },
                            5e-4,
                            "$tag xScale",
                        )
                    }
                }
            }
        }
    }

    @Test
    fun decodeBf16PrepAndUnscaledMixMatchInterpreter() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val rng = Random(456)
        fun randF(n: Int, scale: Float = 0.5f) = FloatArray(n) { (rng.nextFloat() * 2f - 1f) * scale }

        TestBackend.session().use { session ->
            for ((r, n, d) in listOf(Triple(8, 4, 2048), Triple(5, 3, 35))) {
                val nd = n * d
                val streamsF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * nd, 1.0f)))
                val normF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(nd, 0.25f)))
                val injF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(nd * n, 0.1f)))
                val prevOutF = randF(r * d, 0.5f)
                val prevWtsF = FloatArray(r * n) { 0.2f + rng.nextFloat() * 1.5f }
                val rawUpF = randF(r * nd, 2.0f)

                for (fuseInject in listOf(false, true)) {
                    val fn = DxirBuilder.function("hc_decode_bf16_${r}_${n}_${d}_$fuseInject") {
                        val pS = op(OpKind.CAST, listOf(param("streams", DxirType(F32, listOf(r, n, d)))), DxirType(BF16, listOf(r, n, d)))
                        val pG = op(OpKind.CAST, listOf(param("normGain", DxirType(F32, listOf(nd)))), DxirType(BF16, listOf(nd)))
                        val pW = op(OpKind.CAST, listOf(param("injectW", DxirType(F32, listOf(nd, n)))), DxirType(BF16, listOf(nd, n)))
                        val pUp = param("rawUp", DxirType(F32, listOf(r, nd)))
                        val (sOut, flatBf16, invRms, nextWts) = if (fuseInject) {
                            val pPo = param("prevOut", DxirType(F32, listOf(r, d)))
                            val pPw = param("prevWts", DxirType(F32, listOf(r, n)))
                            val prep = opMulti(
                                OpKind.GATED_RESIDUAL_PREP,
                                listOf(pS, pG, pW, pPo, pPw),
                                listOf(
                                    DxirType(BF16, listOf(r, n, d)),
                                    DxirType(BF16, listOf(r, nd)),
                                    DxirType(F32, listOf(r, n)),
                                    DxirType(F32, listOf(r, n)),
                                ),
                                mapOf(GatedResidualPrepAttrs.EPS to 1e-6),
                            )
                            listOf(prep.result(0), prep.result(1), prep.result(2), prep.result(3))
                        } else {
                            val prep = opMulti(
                                OpKind.GATED_RESIDUAL_PREP,
                                listOf(pS, pG, pW),
                                listOf(
                                    DxirType(BF16, listOf(r, nd)),
                                    DxirType(F32, listOf(r, n)),
                                    DxirType(F32, listOf(r, n)),
                                ),
                                mapOf(GatedResidualPrepAttrs.EPS to 1e-6),
                            )
                            listOf(pS, prep.result(0), prep.result(1), prep.result(2))
                        }
                        val x = op(
                            OpKind.GATED_RESIDUAL_MIX,
                            listOf(sOut, invRms, pG, pUp),
                            DxirType(F32, listOf(r, d)),
                        )
                        val flatF32 = op(OpKind.CAST, listOf(flatBf16), DxirType(F32, listOf(r, nd)))
                        listOf(flatF32, invRms, nextWts, x)
                    }

                    val args = buildList {
                        add(streamsF); add(normF); add(injF); add(rawUpF)
                        if (fuseInject) { add(prevOutF); add(prevWtsF) }
                    }
                    val want = DxirInterpreter.evalFunction(fn, args)
                    val got = session.runOnHost(fn, args).map { it as FloatArray }
                    val tag = "DecodeBf16 R=$r N=$n D=$d inject=$fuseInject"
                    Tolerances.assertClose(DoubleArray(got[0].size) { got[0][it].toDouble() }, DoubleArray(want[0].size) { want[0][it].toDouble() }, 5e-3, "$tag flatBf16")
                    Tolerances.assertClose(DoubleArray(got[1].size) { got[1][it].toDouble() }, DoubleArray(want[1].size) { want[1][it].toDouble() }, 1e-4, "$tag invRms")
                    Tolerances.assertClose(DoubleArray(got[2].size) { got[2][it].toDouble() }, DoubleArray(want[2].size) { want[2][it].toDouble() }, 2e-3, "$tag nextWts")
                    Tolerances.assertClose(DoubleArray(got[3].size) { got[3][it].toDouble() }, DoubleArray(want[3].size) { want[3][it].toDouble() }, 2e-3, "$tag x")
                }
            }
        }
    }
}
