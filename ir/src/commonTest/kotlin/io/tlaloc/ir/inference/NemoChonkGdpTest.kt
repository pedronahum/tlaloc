package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * The [gatedDeltaProduct] graph component (token-expansion over GATED_DELTA_RULE)
 * reproduces the GDP Householder recurrence: per-token output and final state match a
 * Double reference of the fork's loop, at NemoChonk's 128/64 head dims.
 */
class NemoChonkGdpTest {
    private val hk = 2
    private val hv = 2
    private val dk = 128
    private val dv = 64
    private val t = 3
    private val nhh = 3
    private val slots = 2
    private val scale = 1.0 / sqrt(dk.toDouble())

    private fun f32(x: Double) = x.toFloat().toDouble()
    private fun softplus(x: Double) = if (x > 20) x else ln(1.0 + exp(x))
    private fun sigmoid(x: Double) = 1.0 / (1.0 + exp(-x))
    private fun l2norm(x: DoubleArray): DoubleArray {
        val inv = 1.0 / sqrt(x.sumOf { it * it } + 1e-6)
        return DoubleArray(x.size) { x[it] * inv }
    }

    @Test
    fun graphComponentMatchesTheHouseholderLoop() {
        val rnd = Random(20261219)
        // Per-token inputs, F32-rounded; q/k l2-normed (q scaled), beta sigmoid, g log-decay.
        val q = Array(t) { DoubleArray(hk * dk) }
        val k = Array(t) { Array(nhh) { DoubleArray(hk * dk) } }
        val v = Array(t) { Array(nhh) { DoubleArray(hv * dv) } }
        val g = Array(t) { DoubleArray(hv) }
        val beta = Array(t) { Array(nhh) { DoubleArray(hv) } }
        val aLog = DoubleArray(hv) { rnd.nextDouble() * 2 - 1 }
        val dtBias = DoubleArray(hv) { rnd.nextDouble() * 2 - 1 }
        for (tt in 0 until t) {
            val a = DoubleArray(hv) { rnd.nextDouble() * 2 - 1 }
            for (h in 0 until hv) {
                val kh = h / (hv / hk)
                g[tt][h] = f32(-exp(aLog[h]) * softplus(a[h] + dtBias[h]))
                val qn = l2norm(DoubleArray(dk) { rnd.nextDouble() - 0.5 })
                for (i in 0 until dk) q[tt][kh * dk + i] = f32(qn[i] * scale)
                for (j in 0 until nhh) {
                    beta[tt][j][h] = f32(sigmoid(rnd.nextDouble() * 4 - 2))
                    val kq = l2norm(DoubleArray(dk) { rnd.nextDouble() - 0.5 })
                    for (i in 0 until dk) k[tt][j][kh * dk + i] = f32(kq[i])
                    for (jj in 0 until dv) v[tt][j][h * dv + jj] = f32(rnd.nextDouble() - 0.5)
                }
            }
        }
        val state0 = DoubleArray(slots * hv * dk * dv) // position-0 sequence starts from zero

        // Reference: decay once, nhh delta updates, q-read last (slot 1).
        val refState = state0.copyOf()
        val headState = dk * dv
        val slotState = hv * headState
        val refOut = Array(t) { DoubleArray(hv * dv) }
        for (tt in 0 until t) for (h in 0 until hv) {
            val kh = h / (hv / hk)
            val base = slotState + h * headState
            val alpha = exp(g[tt][h])
            for (i in 0 until headState) refState[base + i] *= alpha
            for (j in 0 until nhh) {
                val kq = DoubleArray(dk) { k[tt][j][kh * dk + it] }
                val u = DoubleArray(dv) { jj -> (0 until dk).sumOf { refState[base + it * dv + jj] * kq[it] } }
                val b = beta[tt][j][h]
                for (i in 0 until dk) for (jj in 0 until dv) {
                    refState[base + i * dv + jj] = f32(refState[base + i * dv + jj] + kq[i] * b * (v[tt][j][h * dv + jj] - u[jj]))
                }
            }
            for (jj in 0 until dv) refOut[tt][h * dv + jj] = f32((0 until dk).sumOf { refState[base + it * dv + jj] * q[tt][kh * dk + it] })
        }

        // Graph component. slots/pos are per-token [1, t]; the component expands them
        // to the sub-step sequence (slot 1 repeated, positions 0..t*nhh-1).
        val tQ = DxirType(F32, listOf(1, t, hk, dk))
        val tK = DxirType(F32, listOf(1, t, nhh, hk, dk))
        val tV = DxirType(F32, listOf(1, t, nhh, hv, dv))
        val tG = DxirType(F32, listOf(1, t, hv))
        val tB = DxirType(F32, listOf(1, t, nhh, hv))
        val tS = DxirType(F32, listOf(slots, hv, dk, dv))
        val tIdx = DxirType(I32, listOf(1, t))
        val fn = DxirBuilder.function("gdp") {
            val ps = listOf(
                param("q", tQ), param("k", tK), param("v", tV), param("g", tG), param("beta", tB),
                param("state", tS), param("slots", tIdx), param("pos", tIdx),
            )
            val (out, st) = gatedDeltaProduct(ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7], nhh)
            listOf(out, st)
        }
        fun flat(a: Array<DoubleArray>) = FloatArray(a.size * a[0].size).also { var i = 0; for (r in a) for (x in r) it[i++] = x.toFloat() }
        val qF = flat(q)
        val kF = FloatArray(t * nhh * hk * dk).also { var i = 0; for (tt in 0 until t) for (j in 0 until nhh) for (x in k[tt][j]) it[i++] = x.toFloat() }
        val vF = FloatArray(t * nhh * hv * dv).also { var i = 0; for (tt in 0 until t) for (j in 0 until nhh) for (x in v[tt][j]) it[i++] = x.toFloat() }
        val gF = flat(g)
        val bF = FloatArray(t * nhh * hv).also { var i = 0; for (tt in 0 until t) for (j in 0 until nhh) for (x in beta[tt][j]) it[i++] = x.toFloat() }
        val sF = FloatArray(state0.size) { state0[it].toFloat() }
        val slotsF = FloatArray(t) { 1f }
        val posF = FloatArray(t) { it.toFloat() }
        val r = DxirInterpreter.evalFunction(fn, listOf(qF, kF, vF, gF, bF, sF, slotsF, posF))
        val out = r[0]
        val st = r[1]
        for (tt in 0 until t) for (h in 0 until hv) for (jj in 0 until dv) {
            val a = refOut[tt][h * dv + jj]
            val b = out[(tt * hv + h) * dv + jj].toDouble()
            assertTrue(kotlin.math.abs(a - b) <= 1e-4 * maxOf(1.0, kotlin.math.abs(a)), "out t=$tt h=$h d=$jj: ref $a vs graph $b")
        }
        for (i in 0 until slotState) {
            val a = refState[slotState + i]
            val b = st[slotState + i].toDouble()
            assertTrue(kotlin.math.abs(a - b) <= 1e-4 * maxOf(1.0, kotlin.math.abs(a)), "state[$i]: ref $a vs graph $b")
        }
    }
}