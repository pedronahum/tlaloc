package io.tlaloc.runtime.pjrt

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.MoeExpertsAttrs
import io.tlaloc.ir.OpKind
import io.tlaloc.ir.passes.DxirInterpreter
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.math.abs
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * NemoChonk's squared-ReLU no-gate experts + logit-bias routing ([MoeExpertsAttrs]) on the
 * device against the interpreter: the gathered StableHLO lowering (up-only `[E,I,H]`
 * gateUp, `relu(clamp·tanh(x/clamp))²`, select by logits+bias / weight unbiased sigmoid).
 * Decode-sized so the gathered form runs (the prefill while-loop lowering is pending).
 */
class PjrtNemoChonkMoeTest {
    private fun case(rows: Int, h: Int, e: Int, inter: Int, k: Int, tol: Float) {
        val fn = DxirBuilder.function("moe") {
            val x = param("x", DxirType(F32, listOf(rows, h)))
            val l = param("logits", DxirType(F32, listOf(rows, e)))
            val gu = param("gateUp", DxirType(F32, listOf(e, inter, h))) // up-only, no gate
            val dn = param("down", DxirType(F32, listOf(e, h, inter)))
            val bias = param("bias", DxirType(F32, listOf(e)))
            listOf(
                op(
                    OpKind.MOE_EXPERTS, listOf(x, l, gu, dn, bias), DxirType(F32, listOf(rows, h)),
                    mapOf(
                        "top_k" to k,
                        MoeExpertsAttrs.ACTIVATION to MoeExpertsAttrs.SQUARED_RELU_CLAMPED,
                        MoeExpertsAttrs.CLAMP to 16.0,
                        "routing" to MoeExpertsAttrs.LOGIT_BIAS,
                        "routed_scale" to 3.16,
                    ),
                ),
            )
        }
        val rnd = Random(rows * 31 + e)
        val ins = listOf(
            FloatArray(rows * h) { rnd.nextFloat() - 0.5f },
            FloatArray(rows * e) { 3f * (rnd.nextFloat() - 0.5f) },
            FloatArray(e * inter * h) { (rnd.nextFloat() - 0.5f) * 0.4f },
            FloatArray(e * h * inter) { (rnd.nextFloat() - 0.5f) * 0.4f },
            FloatArray(e) { (rnd.nextFloat() - 0.5f) * 0.5f },
        )
        val want = DxirInterpreter.evalFunction(fn, ins)[0]
        TestBackend.session().use { s ->
            val got = s.runOn(fn, ins)[0]
            var worst = 0f
            for (j in want.indices) worst = maxOf(worst, abs(got[j] - want[j]) / maxOf(0.05f, abs(want[j])))
            println("[pjrt-nemochonk-moe] R=$rows E=$e k=$k H=$h I=$inter squared-ReLU+logit-bias: worst relative error $worst")
            assertTrue(worst <= tol, "worst relative error $worst > $tol")
        }
    }

    @Test
    fun squaredReluLogitBiasMatchesTheInterpreterOnTheDevice() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        case(rows = 4, h = 64, e = 16, inter = 32, k = 4, tol = 1e-4f)
        case(rows = 1, h = 64, e = 16, inter = 32, k = 10, tol = 1e-4f)
    }
}