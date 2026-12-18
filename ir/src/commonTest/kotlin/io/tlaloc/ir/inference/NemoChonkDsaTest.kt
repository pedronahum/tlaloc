package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * [dsaIndexScores] matches the DeepSeek-V3.2-style DSA index score:
 * `score[t,s] = Σ_h weights[t,h] · relu(q[t,h] · k[s])` (no RoPE).
 */
class NemoChonkDsaTest {
    private val tokens = 3
    private val nHead = 4
    private val headDim = 8
    private val keys = 5

    @Test
    fun indexScoresAreWeightedReluQK() {
        val rnd = Random(71)
        val q = FloatArray(tokens * nHead * headDim) { (rnd.nextDouble() * 2 - 1).toFloat() }
        val k = FloatArray(keys * headDim) { (rnd.nextDouble() * 2 - 1).toFloat() }
        val weights = FloatArray(tokens * nHead) { (rnd.nextDouble() * 2 - 1).toFloat() }

        val fn = DxirBuilder.function("dsa") {
            val pq = param("q", DxirType(F32, listOf(tokens, nHead, headDim)))
            val pk = param("k", DxirType(F32, listOf(keys, headDim)))
            val pw = param("weights", DxirType(F32, listOf(tokens, nHead)))
            listOf(dsaIndexScores(pq, pk, pw))
        }
        val out = DxirInterpreter.evalFunction(fn, listOf(q, k, weights))[0]

        for (t in 0 until tokens) for (s in 0 until keys) {
            var ref = 0.0
            for (h in 0 until nHead) {
                var dot = 0.0
                for (d in 0 until headDim) dot += q[(t * nHead + h) * headDim + d].toDouble() * k[s * headDim + d].toDouble()
                val relu = if (dot > 0.0) dot else 0.0
                ref += weights[t * nHead + h].toDouble() * relu
            }
            val got = out[t * keys + s].toDouble()
            assertTrue(kotlin.math.abs(ref - got) <= 1e-4 * maxOf(1.0, kotlin.math.abs(ref)), "t=$t s=$s: ref $ref vs graph $got")
        }
    }
}