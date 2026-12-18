package io.tlaloc.ir.inference

import io.tlaloc.core.F32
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