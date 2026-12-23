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
 * device against the interpreter: up-only `[E,I,H]` gateUp, `relu(clamp·tanh(x/clamp))²`,
 * select by logits+bias / weight unbiased sigmoid. Decode-sized runs the gathered form;
 * prefill-sized (pairs > 160) runs the while-loop expander and the ragged-dot form.
 */
class PjrtNemoChonkMoeTest {
    private fun case(rows: Int, h: Int, e: Int, inter: Int, k: Int, tol: Float, ragged: Boolean = false) {
        val fn = DxirBuilder.function("moe") {
            val x = param("x", DxirType(F32, listOf(rows, h)))
            val l = param("logits", DxirType(F32, listOf(rows, e)))
            val gu = param("gateUp", DxirType(F32, listOf(e, inter, h))) // up-only, no gate
            val dn = param("down", DxirType(F32, listOf(e, h, inter)))
            val bias = param("bias", DxirType(F32, listOf(e)))
            listOf(
                op(
                    OpKind.MOE_EXPERTS, listOf(x, l, gu, dn, bias), DxirType(F32, listOf(rows, h)),
                    buildMap {
                        put("top_k", k)
                        put(MoeExpertsAttrs.ACTIVATION, MoeExpertsAttrs.SQUARED_RELU_CLAMPED)
                        put(MoeExpertsAttrs.CLAMP, 16.0)
                        put("routing", MoeExpertsAttrs.LOGIT_BIAS)
                        put("routed_scale", 3.16)
                        if (ragged) put(MoeExpertsAttrs.LOWERING, MoeExpertsAttrs.RAGGED_DOT)
                    },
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
            val form = if (ragged) "ragged-dot" else if (rows * k > 160) "while-loop" else "gathered"
            println("[pjrt-nemochonk-moe] R=$rows E=$e k=$k H=$h I=$inter $form squared-ReLU+logit-bias: worst relative error $worst")
            assertTrue(worst <= tol, "worst relative error $worst > $tol")
        }
    }

    @Test
    fun squaredReluLogitBiasMatchesTheInterpreterOnTheDevice() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        case(rows = 4, h = 64, e = 16, inter = 32, k = 4, tol = 1e-4f)
        case(rows = 1, h = 64, e = 16, inter = 32, k = 10, tol = 1e-4f)
    }

    @Test
    fun thePrefillLoweringsMatchTheInterpreterOnTheDevice() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        // 64 rows x top_k 4 = 256 pairs > 160: the while-loop expander.
        case(rows = 64, h = 64, e = 16, inter = 32, k = 4, tol = 1e-4f)
        // The ragged-dot form (XLA:TPU's grouped matmul), same size.
        case(rows = 64, h = 64, e = 16, inter = 32, k = 4, tol = 1e-4f, ragged = true)
        // A prefill chunk of the real model's shape: 128 tokens x top_k 2 = 256 pairs.
        case(rows = 128, h = 64, e = 32, inter = 32, k = 2, tol = 1e-4f)
    }
}