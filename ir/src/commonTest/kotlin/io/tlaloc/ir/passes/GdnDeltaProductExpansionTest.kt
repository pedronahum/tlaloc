package io.tlaloc.ir.passes

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.OpKind
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * NemoChonk's GDP ("Gated DeltaProduct", `gdp.num_householder=3`) is the standard
 * gated delta rule run [NHH] times per token: decay once before the loop, a rank-1
 * delta update per sub-step with its own (k, v, beta), and the q-read after the last
 * sub-step. This proves tlaloc's [OpKind.GATED_DELTA_RULE] expresses it by expanding
 * each token into [NHH] consecutive sub-steps — decay `g` on sub-step 0 (zero
 * log-decay on the others), `q` on the last sub-step only — the same layout the
 * Mistral fork's `_expand_householder_updates` uses. No new recurrence is needed.
 *
 * Reference (the fork's `gdp_recur.py`), per token t and head h:
 * ```
 * alpha = exp(-exp(A_log[h]) * softplus(a[t,h] + dt_bias[h]));  S *= alpha
 * for j < NHH:  kq = l2norm(k[t,j,h]);  S += sigmoid(b[t,j,h]) * (v[t,j,h] - S kq) (x) kq
 * out[t,h] = S (l2norm(q[t,h]) / sqrt(dk))
 * ```
 *
 * Both sides share the same F32-rounded inputs and round the state to F32 after each
 * update, exactly as [DxirInterpreter] does (`round = { it.toFloat().toDouble() }`),
 * so the parity is exact to F32 accumulation, not a loose tolerance.
 */
class GdnDeltaProductExpansionTest {
    private val hk = 2
    private val hv = 2
    private val dk = 128   // NemoChonk HEAD_K
    private val dv = 64    // NemoChonk HEAD_V
    private val tokens = 3
    private val nhh = 3    // gdp.num_householder
    private val slots = 2
    private val scale = 1.0 / sqrt(dk.toDouble())

    private fun f32(x: Double): Double = x.toFloat().toDouble()
    private fun softplus(x: Double): Double = if (x > 20) x else ln(1.0 + exp(x))
    private fun sigmoid(x: Double): Double = 1.0 / (1.0 + exp(-x))
    private fun l2norm(x: DoubleArray): DoubleArray {
        val inv = 1.0 / sqrt(x.sumOf { it * it } + 1e-6)
        return DoubleArray(x.size) { x[it] * inv }
    }

    /** The F32-rounded per-token inputs both sides read (l2norm/sigmoid/softplus applied). */
    private inner class Prep(rnd: Random, t: Int, nhh: Int, hk: Int, hv: Int, dk: Int, dv: Int, scale: Double) {
        val q = Array(t) { DoubleArray(hk * dk) }
        val k = Array(t) { Array(nhh) { DoubleArray(hk * dk) } }
        val v = Array(t) { Array(nhh) { DoubleArray(hv * dv) } }
        val g = Array(t) { DoubleArray(hv) }
        val beta = Array(t) { Array(nhh) { DoubleArray(hv) } }
        init {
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
        }
    }

    /** The reference GDP loop over [nhh] sub-steps per token, F32 state rounding. */
    private fun reference(p: Prep, state0: DoubleArray): Pair<Array<DoubleArray>, DoubleArray> {
        val state = state0.copyOf()
        val headState = dk * dv
        val slotState = hv * headState
        val out = Array(tokens) { DoubleArray(hv * dv) }
        for (t in 0 until tokens) {
            for (h in 0 until hv) {
                val kh = h / (hv / hk)
                val base = slotState + h * headState   // slot 1, matching the GDN call
                val alpha = exp(p.g[t][h])
                for (i in 0 until headState) state[base + i] *= alpha
                for (j in 0 until nhh) {
                    val kq = DoubleArray(dk) { p.k[t][j][kh * dk + it] }
                    val u = DoubleArray(dv) { jj -> (0 until dk).sumOf { state[base + it * dv + jj] * kq[it] } }
                    val b = p.beta[t][j][h]
                    for (i in 0 until dk) for (jj in 0 until dv) {
                        state[base + i * dv + jj] = f32(state[base + i * dv + jj] + kq[i] * b * (p.v[t][j][h * dv + jj] - u[jj]))
                    }
                }
                for (jj in 0 until dv) {
                    out[t][h * dv + jj] = f32((0 until dk).sumOf { state[base + it * dv + jj] * p.q[t][kh * dk + it] })
                }
            }
        }
        return out to state
    }

    private fun gdnGraph(t: Int): DxirFunction = DxirBuilder.function("gdn") {
        val tQk = DxirType(F32, listOf(1, t, hk, dk))
        val tV = DxirType(F32, listOf(1, t, hv, dv))
        val tG = DxirType(F32, listOf(1, t, hv))
        val tState = DxirType(F32, listOf(slots, hv, dk, dv))
        val tIdx = DxirType(I32, listOf(1, t))
        val ps = listOf(
            param("q", tQk), param("k", tQk), param("v", tV), param("g", tG), param("beta", tG),
            param("state", tState), param("slots", tIdx), param("pos", tIdx),
        )
        val dr = opMulti(OpKind.GATED_DELTA_RULE, ps, listOf(tV, tState))
        listOf(dr.result(0), dr.result(1))
    }

    /** Expand each token into [nhh] sub-steps and run tlaloc's GDN op over them. */
    private fun expanded(p: Prep, state0: DoubleArray): Pair<FloatArray, FloatArray> {
        val te = tokens * nhh
        val q = FloatArray(te * hk * dk)
        val k = FloatArray(te * hk * dk)
        val v = FloatArray(te * hv * dv)
        val g = FloatArray(te * hv)
        val beta = FloatArray(te * hv)
        for (t in 0 until tokens) for (j in 0 until nhh) {
            val idx = t * nhh + j
            for (h in 0 until hv) {
                val kh = h / (hv / hk)
                g[idx * hv + h] = (if (j == 0) p.g[t][h] else 0.0).toFloat()
                beta[idx * hv + h] = p.beta[t][j][h].toFloat()
                for (i in 0 until dk) k[(idx * hk + kh) * dk + i] = p.k[t][j][kh * dk + i].toFloat()
                for (jj in 0 until dv) v[(idx * hv + h) * dv + jj] = p.v[t][j][h * dv + jj].toFloat()
                if (j == nhh - 1) for (i in 0 until dk) q[(idx * hk + kh) * dk + i] = p.q[t][kh * dk + i].toFloat()
            }
        }
        val stateF = FloatArray(state0.size) { state0[it].toFloat() }
        val r = DxirInterpreter.evalFunction(
            gdnGraph(te),
            listOf(q, k, v, g, beta, stateF, FloatArray(te) { 1f }, FloatArray(te) { it.toFloat() }),
        )
        return r[0] to r[1]
    }

    @Test
    fun tokenExpandedGdnReproducesTheHouseholderDeltaProduct() {
        val rnd = Random(20261218)
        val p = Prep(rnd, tokens, nhh, hk, hv, dk, dv, scale)
        // A sequence at position 0 starts from a zero state (the GDN op resets the slot),
        // so the reference starts from zero too.
        val state0 = DoubleArray(slots * hv * dk * dv)
        val (refOut, refState) = reference(p, state0)
        val (gdnOut, gdnState) = expanded(p, state0)

        // The GDP output for token t is the GDN output at sub-step (t*nhh + nhh-1).
        for (t in 0 until tokens) {
            val idx = t * nhh + (nhh - 1)
            for (h in 0 until hv) for (jj in 0 until dv) {
                val a = refOut[t][h * dv + jj]
                val b = gdnOut[(idx * hv + h) * dv + jj].toDouble()
                assertTrue(kotlin.math.abs(a - b) <= 1e-5 * maxOf(1.0, kotlin.math.abs(a)),
                    "out token $t head $h dim $jj: reference $a vs expanded-GDN $b")
            }
        }
        val slotState = hv * dk * dv
        for (i in 0 until slotState) {
            val a = refState[slotState + i]
            val b = gdnState[slotState + i].toDouble()
            assertTrue(kotlin.math.abs(a - b) <= 1e-5 * maxOf(1.0, kotlin.math.abs(a)),
                "state[$i]: reference $a vs expanded-GDN $b")
        }
    }
}