package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.exp
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * [nemochonkRouter] matches the fork's `route_logit_space`: select top-k by `logits+bias`,
 * weight by the unbiased `sigmoid(logits)`, renormalize (`sum+1e-20`), scale by 3.16.
 */
class NemoChonkRouterTest {
    private val rows = 4
    private val ne = 16
    private val topk = 4
    private val scale = 3.16f

    @Test
    fun selectsByBiasWeightsByUnbiasedSigmoid() {
        val rnd = Random(31)
        val logits = FloatArray(rows * ne) { (rnd.nextDouble() * 6 - 3).toFloat() }
        val bias = FloatArray(ne) { (rnd.nextDouble() * 2 - 1).toFloat() }
        val tL = DxirType(F32, listOf(rows, ne))
        val tB = DxirType(F32, listOf(ne))
        val fn = DxirBuilder.function("router") {
            val l = param("logits", tL)
            val b = param("bias", tB)
            val (w, ids) = nemochonkRouter(l, b, topk, scale)
            listOf(w, ids)
        }
        val r = DxirInterpreter.evalFunction(fn, listOf(logits, bias))
        val w = r[0]
        val ids = r[1]

        for (row in 0 until rows) {
            // Reference: top-k by logits+bias, weight by unbiased sigmoid, normalize, scale.
            val order = (0 until ne).sortedByDescending { logits[row * ne + it] + bias[it] }.take(topk)
            val sig = order.map { 1.0 / (1.0 + exp(-logits[row * ne + it].toDouble())) }
            val sum = sig.sum() + 1e-20
            val refW = sig.map { (it / sum * scale).toFloat() }
            // Compare as (id, weight) pairs sorted by id (robust to top-k ordering).
            val refPairs = order.zip(refW).sortedBy { it.first }
            val gotPairs = (0 until topk).map { ids[row * topk + it].toInt() to w[row * topk + it] }.sortedBy { it.first }
            assertEquals(refPairs.map { it.first }, gotPairs.map { it.first }, "row $row expert ids")
            for (i in 0 until topk) {
                val a = refPairs[i].second.toDouble()
                val b = gotPairs[i].second.toDouble()
                assertTrue(kotlin.math.abs(a - b) <= 1e-4 * maxOf(1.0, kotlin.math.abs(a)), "row $row weight $i: ref $a vs $b")
            }
        }
    }
}