package io.tlaloc.ir.inference

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.tanh
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * [squaredReluClamped] matches the Mistral fork's soft-clamped squared-ReLU:
 * `relu(clamp·tanh(x/clamp))²` (clamp computed in f32). Verified against a Double
 * reference over values that exercise the clamp (|x| well past 16).
 */
class NemoChonkOpsTest {
    private val rows = 4
    private val dim = 8
    private val clamp = 16.0f

    private fun ref(x: Double): Double {
        val c = clamp.toDouble()
        val clamped = c * tanh(x / c)
        val r = max(0.0, clamped)
        return r * r
    }

    private fun run(dtype: io.tlaloc.core.DType, xs: FloatArray): FloatArray {
        val t = DxirType(dtype, listOf(rows, dim))
        val f = DxirBuilder.function("act") {
            val x = param("x", t)
            listOf(squaredReluClamped(x, clamp))
        }
        return DxirInterpreter.evalFunction(f, listOf(xs))[0]
    }

    @Test
    fun matchesTheClampedSquaredReluReference() {
        val rnd = Random(7)
        val xs = FloatArray(rows * dim) { (rnd.nextDouble() * 80 - 40).toFloat() }
        val out = run(F32, xs)
        for (i in xs.indices) {
            val a = ref(xs[i].toDouble())
            val b = out[i].toDouble()
            assertTrue(kotlin.math.abs(a - b) <= 1e-3 * maxOf(1.0, kotlin.math.abs(a)),
                "x=${xs[i]}: reference $a vs graph $b")
        }
        // The clamp caps the output at clamp² = 256.
        assertTrue(out.all { it <= 256.0f + 1e-3f }, "output exceeds clamp²")
    }

    @Test
    fun bf16InputCastsThroughF32() {
        val rnd = Random(11)
        val xs = FloatArray(rows * dim) { (rnd.nextDouble() * 80 - 40).toFloat() }
        val out = run(BF16, xs)
        for (i in xs.indices) {
            // bf16 input rounds x; the clamp still runs in f32. Loose tolerance for bf16.
            val a = ref(xs[i].toDouble())
            val b = out[i].toDouble()
            assertTrue(kotlin.math.abs(a - b) <= 2e-2 * maxOf(1.0, kotlin.math.abs(a)),
                "x=${xs[i]}: reference $a vs bf16 graph $b")
        }
    }
}