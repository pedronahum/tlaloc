package io.tlaloc.ir.passes

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.MoeExpertsAttrs
import io.tlaloc.ir.OpKind
import kotlin.math.exp
import kotlin.math.tanh
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * [MoeWalk.experts] with NemoChonk's squared-ReLU no-gate experts + logit-bias routing
 * matches a manual reference: select top-k by `logits+bias`, weight by the unbiased
 * `sigmoid(logits)` (normalized, scaled), each expert `w2·squaredReluClamped(w1·x)`.
 */
class NemoChonkMoeWalkTest {
    private val rows = 3
    private val h = 8
    private val e = 6
    private val inter = 5
    private val topk = 2
    private val clamp = 16.0
    private val scale = 3.16

    private fun sigmoid(x: Double) = 1.0 / (1.0 + exp(-x))
    private fun squaredReluClamped(x: Double): Double {
        val c = clamp
        val clamped = c * tanh(x / c)
        val r = if (clamped > 0.0) clamped else 0.0
        return r * r
    }

    @Test
    fun squaredReluExpertsWithLogitBiasRouting() {
        val rnd = Random(53)
        val x = DoubleArray(rows * h) { rnd.nextDouble() - 0.5 }
        val logits = DoubleArray(rows * e) { rnd.nextDouble() * 4 - 2 }
        val bias = DoubleArray(e) { rnd.nextDouble() * 2 - 1 }
        val w1 = DoubleArray(e * inter * h) { rnd.nextDouble() * 0.2 - 0.1 } // up-only [E,I,H]
        val w2 = DoubleArray(e * h * inter) { rnd.nextDouble() * 0.2 - 0.1 } // [E,H,I]

        // Manual reference.
        val ref = DoubleArray(rows * h)
        for (row in 0 until rows) {
            val top = (0 until e).sortedWith(compareByDescending<Int> { logits[row * e + it] + bias[it] }.thenBy { it }).take(topk)
            val sig = DoubleArray(e) { sigmoid(logits[row * e + it]) }
            val sum = top.sumOf { sig[it] } + 1e-20
            for (ex in top) {
                val w = sig[ex] / sum * scale
                val up = DoubleArray(inter) { o -> (0 until h).sumOf { c -> w1[(ex * inter + o) * h + c] * x[row * h + c] } }
                val act = DoubleArray(inter) { squaredReluClamped(up[it]) }
                for (o in 0 until h) {
                    val down = (0 until inter).sumOf { c -> w2[(ex * h + o) * inter + c] * act[c] }
                    ref[row * h + o] += w * down
                }
            }
        }

        val p = MoeExpertsAttrs.Parsed(rows, h, e, inter, topk, routedScale = scale)
        val y = MoeWalk.experts(
            p, x, logits, w1, w2, { it }, { it },
            routerBias = bias, squaredReluClamp = clamp, logitBias = true,
        )
        for (i in ref.indices) {
            assertTrue(kotlin.math.abs(ref[i] - y[i]) <= 1e-9 * maxOf(1.0, kotlin.math.abs(ref[i])),
                "i=$i: ref ${ref[i]} vs walk ${y[i]}")
        }
    }

    @Test
    fun moeExpertsOpWithSquaredReluAndLogitBiasAttrs() {
        val rnd = Random(53)
        val x = DoubleArray(rows * h) { rnd.nextDouble() - 0.5 }
        val logits = DoubleArray(rows * e) { rnd.nextDouble() * 4 - 2 }
        val bias = DoubleArray(e) { rnd.nextDouble() * 2 - 1 }
        val w1 = DoubleArray(e * inter * h) { rnd.nextDouble() * 0.2 - 0.1 }
        val w2 = DoubleArray(e * h * inter) { rnd.nextDouble() * 0.2 - 0.1 }
        val ref = manualRef(x, logits, bias, w1, w2)

        // The op: x, logits, up-only gateUp [E,I,H], down [E,H,I], bias [E]; squared-ReLU + logit-bias.
        val fn = DxirBuilder.function("moe") {
            val px = param("x", DxirType(F32, listOf(rows, h)))
            val pl = param("logits", DxirType(F32, listOf(rows, e)))
            val pg = param("gateUp", DxirType(F32, listOf(e, inter, h)))
            val pd = param("down", DxirType(F32, listOf(e, h, inter)))
            val pb = param("bias", DxirType(F32, listOf(e)))
            val y = op(
                OpKind.MOE_EXPERTS, listOf(px, pl, pg, pd, pb), DxirType(F32, listOf(rows, h)),
                attrs = mapOf(
                    "top_k" to topk,
                    MoeExpertsAttrs.ACTIVATION to MoeExpertsAttrs.SQUARED_RELU_CLAMPED,
                    MoeExpertsAttrs.CLAMP to clamp,
                    "routing" to MoeExpertsAttrs.LOGIT_BIAS,
                    "routed_scale" to scale,
                ),
            )
            listOf(y)
        }
        fun f(a: DoubleArray) = FloatArray(a.size) { a[it].toFloat() }
        val y = DxirInterpreter.evalFunction(fn, listOf(f(x), f(logits), f(w1), f(w2), f(bias)))[0]
        for (i in ref.indices) {
            assertTrue(kotlin.math.abs(ref[i] - y[i]) <= 1e-4 * maxOf(1.0, kotlin.math.abs(ref[i])),
                "i=$i: ref ${ref[i]} vs op ${y[i]}")
        }
    }

    private fun manualRef(x: DoubleArray, logits: DoubleArray, bias: DoubleArray, w1: DoubleArray, w2: DoubleArray): DoubleArray {
        val ref = DoubleArray(rows * h)
        for (row in 0 until rows) {
            val top = (0 until e).sortedWith(compareByDescending<Int> { logits[row * e + it] + bias[it] }.thenBy { it }).take(topk)
            val sig = DoubleArray(e) { sigmoid(logits[row * e + it]) }
            val sum = top.sumOf { sig[it] } + 1e-20
            for (ex in top) {
                val w = sig[ex] / sum * scale
                val up = DoubleArray(inter) { o -> (0 until h).sumOf { c -> w1[(ex * inter + o) * h + c] * x[row * h + c] } }
                val act = DoubleArray(inter) { squaredReluClamped(up[it]) }
                for (o in 0 until h) {
                    val down = (0 until inter).sumOf { c -> w2[(ex * h + o) * inter + c] * act[c] }
                    ref[row * h + o] += w * down
                }
            }
        }
        return ref
    }
}