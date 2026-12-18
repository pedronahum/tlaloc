package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirEmitter
import io.tlaloc.ir.DxirNode
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.OpKind

/**
 * NemoChonk / Mistral-5 graph components, built from existing ops and verified against
 * the Mistral fork before being wired into the family (Phase 2).
 */

/**
 * The soft-clamped squared-ReLU activation (`ffn_type=squared_relu`,
 * `squared_relu_tanh_clamp_scale`): soft-clamp the pre-activation to `±clamp` with
 * `clamp·tanh(x/clamp)` (in f32), then `relu(x)²`. Matches the fork's
 * `NemotronShortcutClampedActivation` + `squared_relu`; outputs reach `clamp²` (256 at
 * clamp 16). Used by both the dense FFN and the MoE experts (no gate multiply).
 *
 * [x] is the f32 pre-activation; the result is f32 with the same shape.
 */
fun DxirEmitter.squaredReluClamped(x: DxirNode, clamp: Float): DxirNode {
    val t = x.type
    val xf = if (t.dtype == F32) x else op(OpKind.CAST, listOf(x), DxirType(F32, t.dims))
    val tf = DxirType(F32, t.dims)
    val c = const(clamp, tf)
    val scaled = op(OpKind.DIV, listOf(xf, c), tf)
    val th = op(OpKind.TANH, listOf(scaled), tf)
    val clamped = op(OpKind.MUL, listOf(c, th), tf)
    val r = op(OpKind.RELU, listOf(clamped), tf)
    return op(OpKind.MUL, listOf(r, r), tf)
}

/**
 * NemoChonk's GDP mixer recurrence ("Gated DeltaProduct", `gdp.num_householder`): the
 * gated delta rule run [nhh] times per token, expressed by expanding each token into
 * [nhh] consecutive sub-steps over the existing [OpKind.GATED_DELTA_RULE] — decay `g` on
 * sub-step 0 (zero log-decay on the others), `q` read on the last sub-step only. Proven
 * op-for-op against the Mistral fork by `GdnDeltaProductExpansionTest`; no new recurrence.
 *
 * Inputs (q/k already head-wise L2-normed, q scaled by 1/sqrt(Dk); beta post-sigmoid):
 *  - [q] `[B, T, Hk, Dk]`, [k] `[B, T, nhh, Hk, Dk]`, [v] `[B, T, nhh, Hv, Dv]`
 *  - [g] `[B, T, Hv]` log-decay, [beta] `[B, T, nhh, Hv]`
 *  - [state] `[S, Hv, Dk, Dv]`, [slots]/[pos] `[B, T*nhh]` (the expanded sequence)
 *
 * Returns the per-token output `[B, T, Hv, Dv]` (the last sub-step's read) and the final
 * state. The caller expands slots/pos (each token's slot repeated [nhh] times, positions
 * consecutive) so speculation rollback spans a token's sub-steps.
 */
fun DxirEmitter.gatedDeltaProduct(
    q: DxirNode,
    k: DxirNode,
    v: DxirNode,
    g: DxirNode,
    beta: DxirNode,
    state: DxirNode,
    slots: DxirNode,
    pos: DxirNode,
    nhh: Int,
): Pair<DxirNode, DxirNode> {
    val (b, t, hk, dk) = q.type.dims
    val hv = v.type.dims[3]
    val dv = v.type.dims[4]
    val te = t * nhh
    fun reshape(x: DxirNode, dims: List<Int>): DxirNode =
        op(OpKind.RESHAPE, listOf(x), DxirType(x.type.dtype, dims))
    fun zeros(dims: List<Int>): DxirNode = const(0f, DxirType(F32, dims))
    fun concat(xs: List<DxirNode>, dim: Int): DxirNode {
        val dims = xs[0].type.dims.toMutableList()
        dims[dim] = xs.sumOf { it.type.dims[dim] }
        return op(OpKind.CONCAT, xs, DxirType(xs[0].type.dtype, dims), attrs = mapOf("dimension" to dim))
    }

    // k/v/beta carry the sub-step axis already: fold it into the token axis.
    val kExp = reshape(k, listOf(b, te, hk, dk))
    val vExp = reshape(v, listOf(b, te, hv, dv))
    val betaExp = reshape(beta, listOf(b, te, hv))

    // g: decay on sub-step 0 only — [g, 0, …, 0] along a new sub-step axis.
    val gParts = ArrayList<DxirNode>()
    gParts.add(reshape(g, listOf(b, t, 1, hv)))
    repeat(nhh - 1) { gParts.add(zeros(listOf(b, t, 1, hv))) }
    val gExp = reshape(concat(gParts, 2), listOf(b, te, hv))

    // q: read on the last sub-step only — [0, …, 0, q].
    val qParts = ArrayList<DxirNode>()
    repeat(nhh - 1) { qParts.add(zeros(listOf(b, t, 1, hk, dk))) }
    qParts.add(reshape(q, listOf(b, t, 1, hk, dk)))
    val qExp = reshape(concat(qParts, 2), listOf(b, te, hk, dk))

    val tOut = DxirType(F32, listOf(b, te, hv, dv))
    val dr = opMulti(
        OpKind.GATED_DELTA_RULE,
        listOf(qExp, kExp, vExp, gExp, betaExp, state, slots, pos),
        listOf(tOut, state.type),
    )
    val outExp = dr.result(0)
    // Gather the last sub-step of each token: [B, T, nhh, Hv, Dv] -> [B, T, Hv, Dv].
    val out5 = reshape(outExp, listOf(b, t, nhh, hv, dv))
    val last = op(
        OpKind.SLICE, listOf(out5), DxirType(F32, listOf(b, t, 1, hv, dv)),
        attrs = mapOf(
            "start_indices" to listOf(0, 0, nhh - 1, 0, 0),
            "limit_indices" to listOf(b, t, nhh, hv, dv),
            "strides" to listOf(1, 1, 1, 1, 1),
        ),
    )
    return reshape(last, listOf(b, t, hv, dv)) to dr.result(1)
}