package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.exp
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * [wideResidualRead] / [wideResidualWrite] match the fork's wide-residual connection:
 * read mixes the streams by `sigmoid(read_logit)`; write decays each stream by
 * `1 − maxForget·sigmoid(−retention_logit)` and adds `2·sigmoid(write_logit)·update`.
 */
class NemoChonkWideResidualTest {
    private val rows = 3
    private val n = 3
    private val d = 8
    private val maxForget = 0.1f

    private fun sigmoid(x: Double) = 1.0 / (1.0 + exp(-x))

    @Test
    fun readMixesStreamsBySigmoidLogit() {
        val rnd = Random(91)
        val streams = FloatArray(rows * n * d) { (rnd.nextDouble() - 0.5).toFloat() }
        val readLogit = FloatArray(n) { (rnd.nextDouble() * 2 - 1).toFloat() }
        val fn = DxirBuilder.function("read") {
            val s = param("streams", DxirType(F32, listOf(rows, n * d)))
            val rl = param("readLogit", DxirType(F32, listOf(n)))
            listOf(wideResidualRead(s, rl))
        }
        val got = DxirInterpreter.evalFunction(fn, listOf(streams, readLogit))[0]
        for (r in 0 until rows) for (j in 0 until d) {
            var ref = 0.0
            for (k in 0 until n) ref += sigmoid(readLogit[k].toDouble()) * streams[(r * n + k) * d + j].toDouble()
            val g = got[r * d + j].toDouble()
            assertTrue(kotlin.math.abs(ref - g) <= 1e-4 * maxOf(1.0, kotlin.math.abs(ref)), "r=$r d=$j: ref $ref vs $g")
        }
    }

    @Test
    fun writeDecaysAndAddsUpdate() {
        val rnd = Random(92)
        val streams = FloatArray(rows * n * d) { (rnd.nextDouble() - 0.5).toFloat() }
        val update = FloatArray(rows * d) { (rnd.nextDouble() - 0.5).toFloat() }
        val writeLogit = FloatArray(n) { (rnd.nextDouble() * 2 - 1).toFloat() }
        val retentionLogit = FloatArray(n) { (rnd.nextDouble() * 2 - 1).toFloat() }
        val fn = DxirBuilder.function("write") {
            val s = param("streams", DxirType(F32, listOf(rows, n * d)))
            val u = param("update", DxirType(F32, listOf(rows, d)))
            val wl = param("writeLogit", DxirType(F32, listOf(n)))
            val rl = param("retentionLogit", DxirType(F32, listOf(n)))
            listOf(wideResidualWrite(s, u, wl, rl, maxForget))
        }
        val got = DxirInterpreter.evalFunction(fn, listOf(streams, update, writeLogit, retentionLogit))[0]
        for (r in 0 until rows) for (k in 0 until n) for (j in 0 until d) {
            val retention = 1.0 - maxForget.toDouble() * sigmoid(-retentionLogit[k].toDouble())
            val ref = retention * streams[(r * n + k) * d + j].toDouble() +
                2.0 * sigmoid(writeLogit[k].toDouble()) * update[r * d + j].toDouble()
            val g = got[(r * n + k) * d + j].toDouble()
            assertTrue(kotlin.math.abs(ref - g) <= 1e-4 * maxOf(1.0, kotlin.math.abs(ref)), "r=$r k=$k d=$j: ref $ref vs $g")
        }
    }
}