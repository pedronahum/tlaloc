package io.tlaloc.runtime.pjrt

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.F8E4M3FN
import io.tlaloc.core.I32
import io.tlaloc.core.bf16BitsToFloatArray
import io.tlaloc.core.floatArrayToBf16Bits
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.GatedDeltaRuleAttrs
import io.tlaloc.ir.GatedResidualPrepAttrs
import io.tlaloc.ir.GdnOutNormFp8Attrs
import io.tlaloc.ir.OpKind
import io.tlaloc.ir.passes.DxirInterpreter
import io.tlaloc.runtime.pjrt.ffm.PjrtFfiRegistry
import io.tlaloc.testing.Tolerances
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.abs
import kotlin.math.max
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * GPU parity tests for Wave 2 fused GDN & gated-residual ops against [DxirInterpreter] on GB10:
 * - [OpKind.GDN_PREP] (`@tlaloc_gdn_prep`) plain and committed (FINAL)
 * - [OpKind.GDN_OUT_NORM_FP8] (`@tlaloc_gdn_out_norm_fp8`) both GDN RMSNorm+SiLU and Attn Sigmoid gate
 * - BF16 I/O [OpKind.GATED_DELTA_RULE] (`@tlaloc_gated_delta_chunked`)
 * - 7-operand [OpKind.GATED_RESIDUAL_PREP] (fused unscaled BF16 prevOut) & 3-result [OpKind.GATED_RESIDUAL_MIX] (fused xFp8)
 */
class PjrtGdnFusedTest {

    private val library = Path.of("..", "triton", "backends", "tlaloc", "libtlaloc_kernels.so").toAbsolutePath().normalize()

    private fun registered(): Boolean {
        if (!TestBackend.deviceAvailable || TestBackend.isTpu || !Files.isRegularFile(library)) return false
        PjrtFfiRegistry.registerNativeLibrary(PjrtBinaries.requireCudaPlugin("PjrtGdnFusedTest"), library)
        return true
    }

    private fun assertFp8Close(got: FloatArray, want: FloatArray, tag: String) {
        var maxRel = 0.0
        for (i in got.indices) {
            val d = abs(got[i].toDouble() - want[i].toDouble())
            val denom = max(1.0, abs(want[i].toDouble()))
            val rel = d / denom
            if (rel > maxRel) maxRel = rel
        }
        assertTrue(maxRel <= 0.125, "$tag maxRel=$maxRel > 0.125 (1 FP8 e4m3 ULP)")
    }

    @Test
    fun gdnPrepAndBf16ChunkedDeltaMatchInterpreter() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val rng = Random(123)
        fun randF(n: Int, s: Float = 0.4f) = FloatArray(n) { (rng.nextFloat() * 2f - 1f) * s }

        val b = 1; val t = 128; val hk = 4; val dk = 128; val hv = 8; val dv = 128; val sSlots = 2
        val kw = hk * dk; val vw = hv * dv; val c = 2 * kw + vw; val wtot = c + vw; val r = b * t

        val rawF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * wtot, 8.0f)))
        val sAF = FloatArray(r) { 0.02f + rng.nextFloat() * 0.04f }
        val sBF = FloatArray(wtot) { 0.02f + rng.nextFloat() * 0.04f }
        val wF = randF(4 * c, 0.3f)
        val poolF = randF(sSlots * 3 * c, 0.2f)
        val gF = FloatArray(b * t * hv) { -0.05f - rng.nextFloat() * 0.3f }
        val betaF = FloatArray(b * t * hv) { 0.05f + rng.nextFloat() * 0.4f }
        val stateF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(sSlots * hv * dk * dv, 0.1f)))
        // First 4 tokens padding (-1), rest live at slot 1 starting at pos 5 (non-zero so history is read).
        val slots = IntArray(b * t) { if (it < 4) -1 else 1 }
        val positions = IntArray(b * t) { if (it < 4) 0 else 5 + (it - 4) }

        val fn = DxirBuilder.function("gdn_prep_and_chunked_bf16") {
            val pRaw = op(OpKind.CAST, listOf(param("raw", DxirType(F32, listOf(r, wtot)))), DxirType(BF16, listOf(r, wtot)))
            val pSa = param("sa", DxirType(F32, listOf(r)))
            val pSb = param("sb", DxirType(F32, listOf(wtot)))
            val pW = param("w", DxirType(F32, listOf(4, c)))
            val pPool = param("pool", DxirType(F32, listOf(sSlots, 3, c)))
            val pSlots = param("slots", DxirType(I32, listOf(b, t)))
            val pPos = param("pos", DxirType(I32, listOf(b, t)))
            val pG = param("g", DxirType(F32, listOf(b, t, hv)))
            val pBeta = param("beta", DxirType(F32, listOf(b, t, hv)))
            val pState = op(OpKind.CAST, listOf(param("state", DxirType(F32, listOf(sSlots, hv, dk, dv)))), DxirType(BF16, listOf(sSlots, hv, dk, dv)))

            val qnT = DxirType(BF16, listOf(b, t, hk, dk))
            val vT = DxirType(BF16, listOf(b, t, hv, dv))
            val zT = DxirType(BF16, listOf(r, vw))
            val prep = opMulti(
                OpKind.GDN_PREP,
                listOf(pRaw, pSa, pSb, pW, pPool, pSlots, pPos),
                listOf(qnT, qnT, vT, zT, pPool.type),
            )
            val rule = opMulti(
                OpKind.GATED_DELTA_RULE,
                listOf(prep.result(0), prep.result(1), prep.result(2), pG, pBeta, pState, pSlots, pPos),
                listOf(vT, pState.type),
                mapOf(GatedDeltaRuleAttrs.FUSED_KERNEL to true),
            )
            listOf(
                op(OpKind.CAST, listOf(prep.result(0)), DxirType(F32, qnT.dims)),
                op(OpKind.CAST, listOf(prep.result(1)), DxirType(F32, qnT.dims)),
                op(OpKind.CAST, listOf(prep.result(2)), DxirType(F32, vT.dims)),
                op(OpKind.CAST, listOf(prep.result(3)), DxirType(F32, zT.dims)),
                prep.result(4),
                op(OpKind.CAST, listOf(rule.result(0)), DxirType(F32, vT.dims)),
                op(OpKind.CAST, listOf(rule.result(1)), DxirType(F32, pState.type.dims)),
            )
        }

        val interpArgs = listOf(rawF, sAF, sBF, wF, poolF, FloatArray(slots.size) { slots[it].toFloat() }, FloatArray(positions.size) { positions[it].toFloat() }, gF, betaF, stateF)
        val pjrtArgs = listOf<Any>(rawF, sAF, sBF, wF, poolF, slots, positions, gF, betaF, stateF)

        val want = DxirInterpreter.evalFunction(fn, interpArgs)
        TestBackend.session().use { session ->
            val got = session.runOnHost(fn, pjrtArgs).map { it as FloatArray }
            Tolerances.assertClose(DoubleArray(got[0].size) { got[0][it].toDouble() }, DoubleArray(want[0].size) { want[0][it].toDouble() }, 2e-2, "qn")
            Tolerances.assertClose(DoubleArray(got[1].size) { got[1][it].toDouble() }, DoubleArray(want[1].size) { want[1][it].toDouble() }, 2e-2, "kn")
            Tolerances.assertClose(DoubleArray(got[2].size) { got[2][it].toDouble() }, DoubleArray(want[2].size) { want[2][it].toDouble() }, 2e-2, "v")
            Tolerances.assertClose(DoubleArray(got[3].size) { got[3][it].toDouble() }, DoubleArray(want[3].size) { want[3][it].toDouble() }, 2e-2, "z")
            Tolerances.assertClose(DoubleArray(got[4].size) { got[4][it].toDouble() }, DoubleArray(want[4].size) { want[4][it].toDouble() }, 1e-4, "convPool")
            Tolerances.assertClose(DoubleArray(got[5].size) { got[5][it].toDouble() }, DoubleArray(want[5].size) { want[5][it].toDouble() }, 3e-2, "deltaOut")
            Tolerances.assertClose(DoubleArray(got[6].size) { got[6][it].toDouble() }, DoubleArray(want[6].size) { want[6][it].toDouble() }, 3e-2, "deltaState")
        }
    }

    @Test
    fun gdnOutNormFp8AndHcExtendedModesMatchInterpreter() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        val rng = Random(456)
        fun randF(n: Int, s: Float = 0.5f) = FloatArray(n) { (rng.nextFloat() * 2f - 1f) * s }

        TestBackend.session().use { session ->
            // 1. GDN_OUT_NORM_FP8: Qwen4 GDN fast path (Hv=32, Dv=128, SiLU, RMSNorm)
            run {
                val r = 16; val hv = 32; val dv = 128; val w = hv * dv
                val oF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * w, 1.0f)))
                val zF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * w, 1.5f)))
                val wF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(dv, 1.0f)))
                val fn = DxirBuilder.function("gdn_out_norm_fp8_hv32") {
                    val pO = op(OpKind.CAST, listOf(param("o", DxirType(F32, listOf(r, w)))), DxirType(BF16, listOf(r, w)))
                    val pZ = op(OpKind.CAST, listOf(param("z", DxirType(F32, listOf(r, w)))), DxirType(BF16, listOf(r, w)))
                    val pW = op(OpKind.CAST, listOf(param("w", DxirType(F32, listOf(dv)))), DxirType(BF16, listOf(dv)))
                    val out = opMulti(
                        OpKind.GDN_OUT_NORM_FP8,
                        listOf(pO, pZ, pW),
                        listOf(DxirType(F8E4M3FN, listOf(r, w)), DxirType(F32, listOf(r))),
                        mapOf(GdnOutNormFp8Attrs.HV to hv, GdnOutNormFp8Attrs.DV to dv, GdnOutNormFp8Attrs.EPS to 1e-6, GdnOutNormFp8Attrs.SIGMOID_GATE to false),
                    )
                    listOf(op(OpKind.CAST, listOf(out.result(0)), DxirType(F32, listOf(r, w))), out.result(1))
                }
                val args = listOf(oF, zF, wF)
                val want = DxirInterpreter.evalFunction(fn, args)
                val got = session.runOnHost(fn, args).map { it as FloatArray }
                Tolerances.assertClose(DoubleArray(got[1].size) { got[1][it].toDouble() }, DoubleArray(want[1].size) { want[1][it].toDouble() }, 1e-4, "gdn aScale")
                assertFp8Close(got[0], want[0], "gdn fp8")
            }

            // 2. GDN_OUT_NORM_FP8: Qwen4 Attention gate path (Hv=1, Dv=4096, Sigmoid, no norm)
            run {
                val r = 16; val w = 4096
                val oF = randF(r * w, 1.0f)
                val zF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * w, 1.5f)))
                val fn = DxirBuilder.function("attn_out_gate_fp8_4096") {
                    val pO = param("o", DxirType(F32, listOf(r, w)))
                    val pZ = op(OpKind.CAST, listOf(param("z", DxirType(F32, listOf(r, w)))), DxirType(BF16, listOf(r, w)))
                    val out = opMulti(
                        OpKind.GDN_OUT_NORM_FP8,
                        listOf(pO, pZ),
                        listOf(DxirType(F8E4M3FN, listOf(r, w)), DxirType(F32, listOf(r))),
                        mapOf(GdnOutNormFp8Attrs.HV to 1, GdnOutNormFp8Attrs.DV to w, GdnOutNormFp8Attrs.SIGMOID_GATE to true),
                    )
                    listOf(op(OpKind.CAST, listOf(out.result(0)), DxirType(F32, listOf(r, w))), out.result(1))
                }
                val args = listOf(oF, zF)
                val want = DxirInterpreter.evalFunction(fn, args)
                val got = session.runOnHost(fn, args).map { it as FloatArray }
                Tolerances.assertClose(DoubleArray(got[1].size) { got[1][it].toDouble() }, DoubleArray(want[1].size) { want[1][it].toDouble() }, 1e-4, "attn aScale")
                assertFp8Close(got[0], want[0], "attn fp8")
            }

            // 3. 7-operand GATED_RESIDUAL_PREP + 3-result GATED_RESIDUAL_MIX (N=4, D=2048 fast path)
            run {
                val r = 16; val n = 4; val d = 2048; val nd = n * d
                val sF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * nd, 1.0f)))
                val gF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(nd, 0.25f)))
                val wF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(nd * n, 0.1f)))
                val rawPrevF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * d, 8.0f)))
                val prevWtsF = randF(r * n, 1.0f)
                val pSaF = FloatArray(r) { 0.02f + rng.nextFloat() * 0.04f }
                val pSbF = FloatArray(d) { 0.02f + rng.nextFloat() * 0.04f }
                val rawUpF = bf16BitsToFloatArray(floatArrayToBf16Bits(randF(r * nd, 8.0f)))
                val uSaF = FloatArray(r) { 0.02f + rng.nextFloat() * 0.04f }
                val uSbF = FloatArray(nd) { 0.02f + rng.nextFloat() * 0.04f }
                val fn = DxirBuilder.function("hc_7op_3res_n4_d2048") {
                    val pS = op(OpKind.CAST, listOf(param("s", DxirType(F32, listOf(r, n, d)))), DxirType(BF16, listOf(r, n, d)))
                    val pG = op(OpKind.CAST, listOf(param("g", DxirType(F32, listOf(nd)))), DxirType(BF16, listOf(nd)))
                    val pW = op(OpKind.CAST, listOf(param("w", DxirType(F32, listOf(nd, n)))), DxirType(BF16, listOf(nd, n)))
                    val pPrev = op(OpKind.CAST, listOf(param("prev", DxirType(F32, listOf(r, d)))), DxirType(BF16, listOf(r, d)))
                    val pPw = param("pw", DxirType(F32, listOf(r, n)))
                    val pPsa = param("psa", DxirType(F32, listOf(r)))
                    val pPsb = param("psb", DxirType(F32, listOf(d)))
                    val pUp = op(OpKind.CAST, listOf(param("up", DxirType(F32, listOf(r, nd)))), DxirType(BF16, listOf(r, nd)))
                    val pUsa = param("usa", DxirType(F32, listOf(r)))
                    val pUsb = param("usb", DxirType(F32, listOf(nd)))
                    val prep = opMulti(
                        OpKind.GATED_RESIDUAL_PREP,
                        listOf(pS, pG, pW, pPrev, pPw, pPsa, pPsb),
                        listOf(
                            DxirType(BF16, listOf(r, n, d)),
                            DxirType(F8E4M3FN, listOf(r, nd)),
                            DxirType(F32, listOf(r)),
                            DxirType(F32, listOf(r, n)),
                            DxirType(F32, listOf(r, n)),
                        ),
                        mapOf(GatedResidualPrepAttrs.EPS to 1e-6),
                    )
                    val mix = opMulti(
                        OpKind.GATED_RESIDUAL_MIX,
                        listOf(prep.result(0), prep.result(3), pG, pUp, pUsa, pUsb),
                        listOf(DxirType(F32, listOf(r, d)), DxirType(F8E4M3FN, listOf(r, d)), DxirType(F32, listOf(r))),
                    )
                    listOf(
                        op(OpKind.CAST, listOf(prep.result(0)), DxirType(F32, listOf(r, n, d))),
                        mix.result(0),
                        op(OpKind.CAST, listOf(mix.result(1)), DxirType(F32, listOf(r, d))),
                        mix.result(2),
                    )
                }
                val args = listOf(sF, gF, wF, rawPrevF, prevWtsF, pSaF, pSbF, rawUpF, uSaF, uSbF)
                val want = DxirInterpreter.evalFunction(fn, args)
                val got = session.runOnHost(fn, args).map { it as FloatArray }
                Tolerances.assertClose(DoubleArray(got[0].size) { got[0][it].toDouble() }, DoubleArray(want[0].size) { want[0][it].toDouble() }, 1e-4, "7op streamsOut")
                Tolerances.assertClose(DoubleArray(got[1].size) { got[1][it].toDouble() }, DoubleArray(want[1].size) { want[1][it].toDouble() }, 1e-3, "3res x")
                assertFp8Close(got[2], want[2], "3res xFp8")
                Tolerances.assertClose(DoubleArray(got[3].size) { got[3][it].toDouble() }, DoubleArray(want[3].size) { want[3][it].toDouble() }, 1e-4, "3res xScale")
            }
        }
    }
}
