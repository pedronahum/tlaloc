package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.GatedDeltaRuleAttrs
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * The committed GDP recurrence ([gatedDeltaProductCommitted]): the records span the
 * nhh SUB-STEPS of each token, so a verify step can roll back to any sub-step boundary.
 * Against a Double reference of the fork's loop: RECORDS writes the starting state at
 * the target and one (k, kv, g) record per sub-step; FINAL runs from the base with the
 * first `count` records applied; applying c records reproduces the state after c
 * sub-steps, and a continuation call with count = nhh resumes after one accepted token.
 */
class NemoChonkGdpCommittedTest {
    private val hk = 2
    private val hv = 2
    private val dk = 8
    private val dv = 4
    private val t = 2
    private val nhh = 3
    private val slots = 3
    private val te = t * nhh
    private val width = dk + dv + 4
    private val scale = 1.0 / sqrt(dk.toDouble())

    private fun f32(x: Double) = x.toFloat().toDouble()
    private fun softplus(x: Double) = if (x > 20) x else ln(1.0 + exp(x))
    private fun sigmoid(x: Double) = 1.0 / (1.0 + exp(-x))
    private fun l2norm(x: DoubleArray): DoubleArray {
        val inv = 1.0 / sqrt(x.sumOf { it * it } + 1e-6)
        return DoubleArray(x.size) { x[it] * inv }
    }

    private val headState = dk * dv
    private val slotState = hv * headState

    /** Per-token F32-rounded inputs, as NemoChonkGdpTest prepares them. */
    private inner class Prep(rnd: Random) {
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

    /**
     * The reference GDP loop from [state0] (slot-local, [hv, dk, dv]): per-token output,
     * the state after each sub-step (snapshots[c]), and the (k, kv, g) records per sub-step.
     * Rounds as the committed walk does: kv before the update, each state element, the read.
     */
    private fun reference(p: Prep, state0: DoubleArray): Triple<Array<DoubleArray>, Array<DoubleArray>, DoubleArray> {
        val st = state0.copyOf()
        val out = Array(t) { DoubleArray(hv * dv) }
        // One snapshot per (sub-step, head) row, plus the initial state.
        val snapshots = Array(te * hv + 1) { DoubleArray(slotState) }
        st.copyInto(snapshots[0], 0)
        val recs = DoubleArray(te * hv * width)
        // The expanded op's order: (token, sub-step, head) — record idx = (tt*nhh + j)*hv + h.
        for (tt in 0 until t) for (j in 0 until nhh) for (h in 0 until hv) {
            val kh = h / (hv / hk)
            val sb = h * headState
            val idx = (tt * nhh + j) * hv + h
            val gj = if (j == 0) p.g[tt][h] else 0.0
            val decay = exp(gj)
            for (i in 0 until headState) st[sb + i] *= decay
            val kq = DoubleArray(dk) { p.k[tt][j][kh * dk + it] }
            val kv = DoubleArray(dv) { jj ->
                val u = (0 until dk).sumOf { st[sb + it * dv + jj] * kq[it] }
                f32((p.v[tt][j][h * dv + jj] - u) * p.beta[tt][j][h])
            }
            for (i in 0 until dk) for (jj in 0 until dv) {
                st[sb + i * dv + jj] = f32(st[sb + i * dv + jj] + kq[i] * kv[jj])
            }
            if (j == nhh - 1) {
                for (jj in 0 until dv) {
                    out[tt][h * dv + jj] = f32((0 until dk).sumOf { st[sb + it * dv + jj] * p.q[tt][kh * dk + it] })
                }
            }
            val rec = idx * width
            for (i in 0 until dk) recs[rec + i] = kq[i]
            for (jj in 0 until dv) recs[rec + dk + jj] = kv[jj]
            recs[rec + dk + dv] = gj
            st.copyInto(snapshots[idx + 1], 0)
        }
        return Triple(out, snapshots, recs)
    }

    /** Apply the first [count] records of [recs] (slot-local layout) to [state0], as the walk does. */
    private fun applyRecords(state0: DoubleArray, recs: DoubleArray, count: Int): DoubleArray {
        val st = state0.copyOf()
        for (j in 0 until count) for (h in 0 until hv) {
            val rec = (j * hv + h) * width
            val decay = exp(recs[rec + dk + dv])
            val sb = h * headState
            for (i in 0 until headState) st[sb + i] *= decay
            for (i in 0 until dk) for (jj in 0 until dv) {
                st[sb + i * dv + jj] = f32(st[sb + i * dv + jj] + recs[rec + i] * recs[rec + dk + jj])
            }
        }
        return st
    }

    private fun graph(mode: GatedDeltaRuleAttrs.Commit) = DxirBuilder.function("gdpCommit") {
        val ps = listOf(
            param("q", DxirType(F32, listOf(1, t, hk, dk))),
            param("k", DxirType(F32, listOf(1, t, nhh, hk, dk))),
            param("v", DxirType(F32, listOf(1, t, nhh, hv, dv))),
            param("g", DxirType(F32, listOf(1, t, hv))),
            param("beta", DxirType(F32, listOf(1, t, nhh, hv))),
            param("state", DxirType(F32, listOf(slots, hv, dk, dv))),
            param("slotsIn", DxirType(I32, listOf(1, t))),
            param("pos", DxirType(I32, listOf(1, t))),
            param("commit", DxirType(I32, listOf(1, 3))),
            param("records", DxirType(F32, listOf(slots, te, hv, width))),
        )
        val (out, st, rec) = gatedDeltaProductCommitted(
            ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7], nhh, ps[8], ps[9], mode,
        )
        listOf(out, st, rec)
    }

    private fun flat(a: Array<DoubleArray>) = FloatArray(a.size * a[0].size).also { var i = 0; for (r in a) for (x in r) it[i++] = x.toFloat() }

    private fun inputs(p: Prep, state: FloatArray, records: FloatArray, commit: IntArray, pos0: Int): List<FloatArray> {
        val kF = FloatArray(t * nhh * hk * dk).also { var i = 0; for (tt in 0 until t) for (j in 0 until nhh) for (x in p.k[tt][j]) it[i++] = x.toFloat() }
        val vF = FloatArray(t * nhh * hv * dv).also { var i = 0; for (tt in 0 until t) for (j in 0 until nhh) for (x in p.v[tt][j]) it[i++] = x.toFloat() }
        val bF = FloatArray(t * nhh * hv).also { var i = 0; for (tt in 0 until t) for (j in 0 until nhh) for (x in p.beta[tt][j]) it[i++] = x.toFloat() }
        return listOf(
            flat(p.q), kF, vF, flat(p.g), bF, state,
            FloatArray(t) { 1f }, FloatArray(t) { (pos0 + it).toFloat() },
            FloatArray(3) { commit[it].toFloat() }, records,
        )
    }

    private fun close(a: DoubleArray, b: FloatArray, what: String, tol: Double = 1e-5) {
        for (i in a.indices) {
            assertTrue(kotlin.math.abs(a[i] - b[i]) <= tol * maxOf(1.0, kotlin.math.abs(a[i])), "$what[$i]: ref ${a[i]} vs graph ${b[i]}")
        }
    }

    @Test
    fun recordsSpanTheSubStepsAndRollbackResumesAtAnyBoundary() {
        val p = Prep(Random(20261223))
        val zero = DoubleArray(slotState)
        val (refOut, snapshots, refRecs) = reference(p, zero)
        val fn = graph(GatedDeltaRuleAttrs.Commit.RECORDS)
        val state0 = FloatArray(slots * slotState)
        val records0 = FloatArray(slots * te * hv * width)

        // RECORDS from position 0 (reset): starting state (zero) at target 2, a record per sub-step.
        val r = DxirInterpreter.evalFunction(fn, inputs(p, state0, records0, intArrayOf(1, 2, 0), 0))
        close(refOut.flatMap { it.toList() }.toDoubleArray(), r[0], "out")
        // The target holds the starting state; the base is untouched.
        for (i in 0 until slotState) {
            assertTrue(r[1][2 * slotState + i] == 0f, "target starting state[$i]")
            assertTrue(r[1][1 * slotState + i] == 0f, "base untouched[$i]")
        }
        // Records at the target: (k, kv, g) per sub-step, zero padding.
        val gotRecs = DoubleArray(te * hv * width) { r[2][2 * te * hv * width + it].toDouble() }
        close(refRecs, FloatArray(gotRecs.size) { gotRecs[it].toFloat() }, "records")

        // Applying c records reproduces the state after c sub-steps — rollback to any boundary.
        // (snapshots are per (sub-step, head) row: c whole sub-steps = c*hv rows.)
        for (c in intArrayOf(1, nhh, te - 1, te)) {
            val rolled = applyRecords(zero, refRecs, c)
            close(snapshots[c * hv], FloatArray(rolled.size) { rolled[it].toFloat() }, "rollback after $c sub-steps")
        }

        // A continuation call: base = the target, count = nhh (one accepted token), position t
        // (no reset) — runs the same tokens from the state after nhh sub-steps.
        val contState = r[1]
        val contRecs = r[2]
        val fnFinal = graph(GatedDeltaRuleAttrs.Commit.FINAL)
        val r2 = DxirInterpreter.evalFunction(fnFinal, inputs(p, contState, contRecs, intArrayOf(2, 1, nhh), t))
        // Reference: continue the loop from the state after one accepted token (nhh sub-steps).
        val (contOut, contSnaps, _) = reference(p, snapshots[nhh * hv])
        close(contOut.flatMap { it.toList() }.toDoubleArray(), r2[0], "continuation out")
        // FINAL writes the last state at the base (2).
        close(contSnaps[te * hv], r2[1].copyOfRange(2 * slotState, 3 * slotState), "continuation final state")
    }
}
