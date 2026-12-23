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
 *  - [state] `[S, Hv, Dk, Dv]`, [slots]/[pos] `[B, T]` (the per-token sequence)
 *
 * Returns the per-token output `[B, T, Hv, Dv]` (the last sub-step's read) and the final
 * state. slots/pos are expanded to the sub-step sequence here (each token's slot repeated
 * [nhh] times, positions `pos*nhh + j`, so only a position-0 token's first sub-step resets
 * the state) — speculation rollback will span a token's sub-steps.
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
    val dr = opMulti(
        OpKind.GATED_DELTA_RULE,
        gdpExpandedOperands(q, k, v, g, beta, state, slots, pos, nhh),
        listOf(DxirType(F32, listOf(b, t * nhh, hv, dv)), state.type),
    )
    return gdpLastSubstep(dr.result(0), b, t, nhh, hv, dv) to dr.result(1)
}

/**
 * The committed [gatedDeltaProduct] ([io.tlaloc.ir.GatedDeltaRuleAttrs.Commit]): returns
 * `(out, state', records')`. The records span the SUB-STEPS — `records [S, R, Hv, Dk+Dv+4]`
 * with `R >= T*nhh`, one record per sub-step, and the commit `count` is in sub-steps
 * (a whole accepted token is [nhh] records). [commit] is `[B, 3]` (base, target, count).
 */
fun DxirEmitter.gatedDeltaProductCommitted(
    q: DxirNode,
    k: DxirNode,
    v: DxirNode,
    g: DxirNode,
    beta: DxirNode,
    state: DxirNode,
    slots: DxirNode,
    pos: DxirNode,
    nhh: Int,
    commit: DxirNode,
    records: DxirNode,
    mode: io.tlaloc.ir.GatedDeltaRuleAttrs.Commit,
): Triple<DxirNode, DxirNode, DxirNode> {
    val (b, t, hk, dk) = q.type.dims
    val hv = v.type.dims[3]
    val dv = v.type.dims[4]
    val dr = opMulti(
        OpKind.GATED_DELTA_RULE,
        gdpExpandedOperands(q, k, v, g, beta, state, slots, pos, nhh) + listOf(commit, records),
        listOf(DxirType(F32, listOf(b, t * nhh, hv, dv)), state.type, records.type),
        mapOf(io.tlaloc.ir.GatedDeltaRuleAttrs.COMMIT to mode.attr),
    )
    return Triple(gdpLastSubstep(dr.result(0), b, t, nhh, hv, dv), dr.result(1), dr.result(2))
}

/** The eight GATED_DELTA_RULE operands over the GDP sub-step sequence ([gatedDeltaProduct]). */
private fun DxirEmitter.gdpExpandedOperands(
    q: DxirNode,
    k: DxirNode,
    v: DxirNode,
    g: DxirNode,
    beta: DxirNode,
    state: DxirNode,
    slots: DxirNode,
    pos: DxirNode,
    nhh: Int,
): List<DxirNode> {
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

    // slots/pos [B, T] -> the sub-step sequence [B, T*nhh]: each token's slot nhh times,
    // positions pos*nhh + j (consecutive; only a position-0 token's first sub-step is 0,
    // which is the delta rule's state reset).
    val idxT = slots.type.dtype
    fun exp3(x: DxirNode): DxirNode {
        val x3 = reshape(x, listOf(b, t, 1))
        return op(OpKind.BROADCAST, listOf(x3), DxirType(idxT, listOf(b, t, nhh)), attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)))
    }
    val tExp3 = DxirType(idxT, listOf(b, t, nhh))
    val slotsExp = reshape(exp3(slots), listOf(b, te))
    val jB = op(
        OpKind.BROADCAST, listOf(const(FloatArray(nhh) { it.toFloat() }, DxirType(idxT, listOf(1, 1, nhh)))), tExp3,
        attrs = mapOf("broadcast_dimensions" to listOf(0, 1, 2)),
    )
    val posExp = reshape(
        op(OpKind.ADD, listOf(op(OpKind.MUL, listOf(exp3(pos), const(nhh, tExp3)), tExp3), jB), tExp3),
        listOf(b, te),
    )
    return listOf(qExp, kExp, vExp, gExp, betaExp, state, slotsExp, posExp)
}

/** Gather the last sub-step of each token: `[B, T*nhh, Hv, Dv]` -> `[B, T, Hv, Dv]`. */
private fun DxirEmitter.gdpLastSubstep(outExp: DxirNode, b: Int, t: Int, nhh: Int, hv: Int, dv: Int): DxirNode {
    fun reshape(x: DxirNode, dims: List<Int>): DxirNode =
        op(OpKind.RESHAPE, listOf(x), DxirType(x.type.dtype, dims))
    val out5 = reshape(outExp, listOf(b, t, nhh, hv, dv))
    val last = op(
        OpKind.SLICE, listOf(out5), DxirType(F32, listOf(b, t, 1, hv, dv)),
        attrs = mapOf(
            "start_indices" to listOf(0, 0, nhh - 1, 0, 0),
            "limit_indices" to listOf(b, t, nhh, hv, dv),
            "strides" to listOf(1, 1, 1, 1, 1),
        ),
    )
    return reshape(last, listOf(b, t, hv, dv))
}

/**
 * NemoChonk's latent-MoE router (`NORMALIZED_SIGMOID`, logit-space bias): select the
 * top-[topk] experts by `logits + bias`, but weight them by the **unbiased**
 * `sigmoid(logits)` gathered at the selected ids, renormalize (`sum + 1e-20`), and scale
 * by [routedScale] (3.16). Matches the fork's `route_logit_space`. [logits] is the f32
 * gate output `[rows, numExperts]`, [bias] the `e_score_correction_bias` `[numExperts]`.
 * Returns the weights `[rows, topk]` (f32) and expert ids `[rows, topk]` (i32).
 */
fun DxirEmitter.nemochonkRouter(
    logits: DxirNode,
    bias: DxirNode,
    topk: Int,
    routedScale: Float,
): Pair<DxirNode, DxirNode> {
    val rows = logits.type.dims[0]
    val ne = logits.type.dims[1]
    val tW = DxirType(F32, listOf(rows, topk))
    val tI = DxirType(I32, listOf(rows, topk))
    fun bcast(x: DxirNode, to: List<Int>, dims: List<Int>): DxirNode =
        op(OpKind.BROADCAST, listOf(x), DxirType(F32, to), attrs = mapOf("broadcast_dimensions" to dims))

    // Select by logits + bias; weight by the unbiased sigmoid scores at those ids.
    val shifted = op(OpKind.ADD, listOf(logits, bcast(bias, listOf(rows, ne), listOf(1))), logits.type)
    val ids = op(OpKind.TOP_K, listOf(shifted), tI, attrs = mapOf("k" to topk))
    val selected = op(OpKind.TAKE_ALONG, listOf(logits, ids), tW)
    val w = op(OpKind.SIGMOID, listOf(selected), tW)
    // Renormalize over the selected experts, then apply the routed scale.
    val sum = op(OpKind.SUM, listOf(w), DxirType(F32, listOf(rows)), attrs = mapOf("reduction_dims" to listOf(1)))
    val denom = op(OpKind.ADD, listOf(bcast(sum, listOf(rows, topk), listOf(0)), const(1e-20f, tW)), tW)
    val weights = op(OpKind.MUL, listOf(op(OpKind.DIV, listOf(w, denom), tW), const(routedScale, tW)), tW)
    return weights to ids
}

/**
 * NemoChonk's DSA indexer scores (DeepSeek-V3.2 style): per query token `t` and key `s`,
 * `score[t,s] = Σ_h weights[t,h] · relu(q[t,h] · k[s])`. [q] is `[tokens, nHead, headDim]`
 * (the `wq_b(q_input_norm(x))` output), [k] `[keys, headDim]` (the `k_norm(wk(x))` output,
 * MQA — one key head), [weights] `[tokens, nHead]` (the `weights_proj` output already
 * scaled by `softmax_scale·n_head_scale`). No RoPE (NemoChonk `rope_dim=0`). Returns
 * `[tokens, keys]` f32; the top-2048 selection over these scores is the next stage.
 */
fun DxirEmitter.dsaIndexScores(q: DxirNode, k: DxirNode, weights: DxirNode): DxirNode {
    val tokens = q.type.dims[0]
    val nHead = q.type.dims[1]
    val headDim = q.type.dims[2]
    val keys = k.type.dims[0]
    fun reshape(x: DxirNode, dims: List<Int>): DxirNode =
        op(OpKind.RESHAPE, listOf(x), DxirType(F32, dims))
    fun transpose(x: DxirNode, perm: List<Int>): DxirNode =
        op(OpKind.TRANSPOSE, listOf(x), DxirType(F32, perm.map { x.type.dims[it] }), attrs = mapOf("permutation" to perm))

    // qk[t,h,s] = q[t,h,:] · k[s,:]
    val qFlat = reshape(q, listOf(tokens * nHead, headDim))
    val kT = transpose(k, listOf(1, 0))
    val qk = op(OpKind.MATMUL, listOf(qFlat, kT), DxirType(F32, listOf(tokens * nHead, keys)))
    val reluQk = op(OpKind.RELU, listOf(reshape(qk, listOf(tokens, nHead, keys))), DxirType(F32, listOf(tokens, nHead, keys)))
    // score[t,s] = Σ_h weights[t,h] · reluQk[t,h,s]  (batched matmul over tokens)
    val w3 = reshape(weights, listOf(tokens, 1, nHead))
    val score3 = op(OpKind.MATMUL, listOf(w3, reluQk), DxirType(F32, listOf(tokens, 1, keys)))
    return reshape(score3, listOf(tokens, keys))
}

/**
 * NemoChonk's wide-residual reader: mix the [streams] (`[rows, n*d]`) down to one
 * backbone-width activation `Σ_k sigmoid(readLogit_k) · stream_k` (`[rows, d]`). The
 * caller RMS-norms the result (the sublayer's input norm). Matches the fork's
 * `NemotronShortcutWideResidualConnection.read` (before its norm).
 */
/** The wide-residual logits compute in f32; widen a bf16-staged logit exactly. */
private fun DxirEmitter.wideF32(x: DxirNode): DxirNode =
    if (x.type.dtype == F32) x else op(OpKind.CAST, listOf(x), DxirType(F32, x.type.dims))

fun DxirEmitter.wideResidualRead(streams: DxirNode, readLogit: DxirNode): DxirNode {
    val rows = streams.type.dims[0]
    val nd = streams.type.dims[1]
    val rl = wideF32(readLogit)
    val n = rl.type.dims[0]
    val d = nd / n
    fun bcast(x: DxirNode, to: List<Int>, dims: List<Int>): DxirNode =
        op(OpKind.BROADCAST, listOf(x), DxirType(F32, to), attrs = mapOf("broadcast_dimensions" to dims))
    val s3 = op(OpKind.RESHAPE, listOf(streams), DxirType(F32, listOf(rows, n, d)))
    val factors = op(OpKind.SIGMOID, listOf(rl), DxirType(F32, listOf(n)))
    val weighted = op(OpKind.MUL, listOf(s3, bcast(factors, listOf(rows, n, d), listOf(1))), DxirType(F32, listOf(rows, n, d)))
    return op(OpKind.SUM, listOf(weighted), DxirType(F32, listOf(rows, d)), attrs = mapOf("reduction_dims" to listOf(1)))
}

/**
 * NemoChonk's wide-residual writer: `Y_k = retention_k · stream_k + 2·sigmoid(writeLogit_k) · update`
 * for every stream `k`, where `retention_k = 1 − maxForget·sigmoid(−retentionLogit_k)`
 * (the forget gate; null [retentionLogit] = no decay). [streams] `[rows, n*d]`, [update]
 * `[rows, d]`; returns the updated streams `[rows, n*d]`. Matches the fork's `write`.
 */
fun DxirEmitter.wideResidualWrite(
    streams: DxirNode,
    update: DxirNode,
    writeLogit: DxirNode,
    retentionLogit: DxirNode?,
    maxForget: Float,
): DxirNode {
    val rows = streams.type.dims[0]
    val nd = streams.type.dims[1]
    val wl = wideF32(writeLogit)
    val n = wl.type.dims[0]
    val d = nd / n
    fun bcast(x: DxirNode, to: List<Int>, dims: List<Int>): DxirNode =
        op(OpKind.BROADCAST, listOf(x), DxirType(F32, to), attrs = mapOf("broadcast_dimensions" to dims))
    val t3 = DxirType(F32, listOf(rows, n, d))
    var s3 = op(OpKind.RESHAPE, listOf(streams), t3)
    if (retentionLogit != null) {
        // retention = 1 - maxForget * sigmoid(-retentionLogit)
        val rl = wideF32(retentionLogit)
        val neg = op(OpKind.NEG, listOf(rl), DxirType(F32, listOf(n)))
        val sig = op(OpKind.SIGMOID, listOf(neg), DxirType(F32, listOf(n)))
        val forget = op(OpKind.MUL, listOf(const(maxForget, DxirType(F32, listOf(n))), sig), DxirType(F32, listOf(n)))
        val retention = op(OpKind.SUB, listOf(const(1f, DxirType(F32, listOf(n))), forget), DxirType(F32, listOf(n)))
        s3 = op(OpKind.MUL, listOf(s3, bcast(retention, listOf(rows, n, d), listOf(1))), t3)
    }
    val write = op(OpKind.MUL, listOf(const(2f, DxirType(F32, listOf(n))), op(OpKind.SIGMOID, listOf(wl), DxirType(F32, listOf(n)))), DxirType(F32, listOf(n)))
    val upd3 = op(OpKind.RESHAPE, listOf(update), DxirType(F32, listOf(rows, 1, d)))
    val add = op(OpKind.MUL, listOf(upd3, bcast(write, listOf(rows, n, d), listOf(1))), t3)
    val y3 = op(OpKind.ADD, listOf(s3, add), t3)
    return op(OpKind.RESHAPE, listOf(y3), DxirType(F32, listOf(rows, nd)))
}