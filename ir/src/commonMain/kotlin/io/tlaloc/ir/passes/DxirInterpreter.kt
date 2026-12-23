package io.tlaloc.ir.passes

import io.tlaloc.ir.AllReduceAttrs
import io.tlaloc.ir.DxirBlockArg
import io.tlaloc.ir.DxirCall
import io.tlaloc.ir.DxirConst
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirNode
import io.tlaloc.ir.DxirOp
import io.tlaloc.ir.DxirOpResult
import io.tlaloc.ir.DxirParam
import io.tlaloc.ir.DxirType
import io.tlaloc.core.LinalgKernels
import io.tlaloc.core.RandomKey
import io.tlaloc.core.bf16BitsToFloat
import io.tlaloc.core.digamma
import io.tlaloc.core.floatToBf16Bits
import io.tlaloc.core.lgamma
import io.tlaloc.core.normalFloats
import io.tlaloc.core.polygamma
import io.tlaloc.core.trigamma
import io.tlaloc.core.uniformFloats
import io.tlaloc.ir.OpKind
import kotlin.math.pow

/**
 * Minimal `FloatArray`-valued interpreter for the subset of [DxirNode] emitted by
 * [VjpRegistry]'s currently-registered rules (ADD, SUB, MUL, DIV, NEG, STEP, BROADCAST,
 * TRANSPOSE, MATMUL) over [DxirParam] / [DxirConst] operands, plus structured control
 * flow (IF, WHILE). Callers supply an
 * `env` mapping SSA ids to concrete `FloatArray`s; the interpreter walks a node's
 * operand tree, materialising intermediate values in the env as it goes.
 *
 * ### Role in gradient execution
 *
 * There is no runtime value tape. Every gradient — Tracer-capture
 * API, `grad {}` intrinsics, `:nn` training — is a `DxirReverseTransform` output, and
 * this interpreter is the host-execution backend for those functions
 * ([evalFunction]). The registry remains the canonical math source-of-truth.
 *
 * ### Shape-awareness
 *
 * Each node produces a `FloatArray` whose length is derived from its [DxirType.dims]:
 * `product(dims)` for rank-N values, `1` for scalars. No single "size" parameter is
 * threaded through the walker — constants broadcast to their own typed length, ops
 * materialise to the length implied by their result type. Elementwise ops still require
 * their operands to share a length (the interpreter does not broadcast silently).
 *
 * [OpKind.BROADCAST] is supported only in the narrow shape [VjpRegistry]
 * emits (scalar → rank-N uniform, `broadcast_dimensions = []`); general rank-K → rank-N
 * broadcasting is [error]'d pending a rule that demands it. This keeps the interpreter
 * strict: if a rule produces a shape it can't evaluate, evaluation fails loudly
 * instead of silently producing wrong gradients.
 *
 * ### Scope limits
 *
 * - **No type coercion.** F32/F64 bits are both fit through `FloatArray` here — dtype
 *   is used only for const-literal conversion. Callers working in F64 get F32
 *   numeric precision through this path; [DxirInterpreterF64] evaluates F64 in Double.
 * - **Single-block, straight-line bodies only.** Multi-result ops, block-arg
 *   references, and nested regions all error.
 *
 * ### Equivalence testing
 *
 * The companion [evalFunction] evaluates an entire [DxirFunction] end-to-end: it
 * populates `env` with each param's concrete input (whose size must match the param's
 * typed length), walks body nodes in program order, and returns the evaluated returns.
 * Used by the dxir-eval equivalence tests to drive gradient functions produced by
 * [DxirReverseTransform] against concrete inputs and compare the numerical result with
 * an independent reference.
 */
object DxirInterpreter {

    /**
     * Hard cap on WHILE iteration count. Catches infinite loops in malformed test
     * primals before they hang the test suite; chosen to be large enough that any
     * realistic loop test (`iterate5(x)`, BGDHyperOpt with K=10..100) terminates
     * well below it. Increase only if a test legitimately needs more iterations.
     */
    const val WHILE_ITERATION_CAP: Int = 1_000_000

    private fun sizeOf(type: DxirType): Int =
        if (type.dims.isEmpty()) 1 else type.dims.fold(1) { acc, d -> acc * d }

    /**
     * THE BF16 VALUE CONVENTION:
     *
     * Interpreter value arrays stay `FloatArray` for EVERY dtype, bf16
     * included. A bf16-typed node's values are the F32-WIDENED FORMS OF
     * BF16-ROUNDED NUMBERS — every element of such an array is exactly
     * representable in bf16 (widening bf16→f32 is exact, so the set of
     * bf16 values IS a subset of f32 values). The invariant is enforced
     * centrally in [evalNode]: after any node whose result type is BF16
     * evaluates, its result array is snapped through the round-to-nearest-even
     * helpers (`floatToBf16Bits` then `bf16BitsToFloat`). RNE is
     * idempotent on already-representable values, so double-snapping a
     * CAST result is a no-op.
     *
     * Consequence for op semantics: an op with bf16 operands computes its
     * arithmetic in f32 on the widened forms and rounds ONCE at its own
     * output — for MATMUL/SUM this is "f32 accumulation, bf16 result",
     * XLA's own bf16 dot/reduce convention. Per-intermediate bf16
     * rounding INSIDE an op body (what a chain of separate bf16 hardware
     * instructions would do) is deliberately NOT simulated; device-level
     * agreement at bf16 granularity is a device certification question, not
     * an interpreter contract.
     */
    private fun snapToBf16(a: FloatArray): FloatArray =
        FloatArray(a.size) { bf16BitsToFloat(floatToBf16Bits(a[it])) }

    /**
     * Resolve a runtime RNG key word from operand [idx] of [op].
     * The operand must be a scalar I32. An Int-carrying [DxirConst] is read
     * VERBATIM — no float round-trip, exact for any 32-bit word (the
     * interpreter's FloatArray const materialisation would round beyond
     * 2^24). Every other node evaluates through this interpreter's F32 value
     * domain, which carries integers exactly only below 2^24 — the guard is
     * STRICT (|key| < 2^24): 2^24 + 1 rounds INTO 2^24 under f32, so an
     * inclusive bound would silently accept a corrupted key word. Beyond the
     * domain the refusal names the alternatives; the StableHLO
     * emission path carries high-bit runtime keys exactly (i32 SSA values,
     * nothing rounds).
     */
    private fun scalarKeyWord(
        op: DxirOp,
        idx: Int,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): Int {
        val node = op.operands[idx]
        require(node.type.isScalar && node.type.dtype == io.tlaloc.core.I32) {
            "${op.op} key operand $idx must be a scalar I32; got ${node.type}"
        }
        (node as? DxirConst)?.value?.let { v ->
            if (v is Int) return v
        }
        val f = evalNode(node, env, multiResults).single()
        val k = f.toInt()
        require(k.toFloat() == f && kotlin.math.abs(k) < (1 shl 24)) {
            "${op.op} key operand $idx evaluated to $f, which the interpreter's F32 " +
                "value domain cannot carry as an exact 32-bit key word (integral " +
                "|key| < 2^24 required); use the literal-attr form, an Int const " +
                "operand, or the StableHLO path for high-bit runtime keys"
        }
        return k
    }

    /**
     * Elementwise binary evaluation with NumPy implicit broadcasting.
     *
     * The result shape is the op's own type; each operand right-aligns against it
     * (operand axis `j` maps to result axis `outRank − inRank + j`), an operand axis
     * of extent 1 stretches over the result axis, and axes the operand lacks are
     * replicated. Every aligned pair must be equal, or 1 on the operand side — the
     * same contract [validateDxirShapes] checks statically for equal-rank operands
     * and the emitter's `broadcast_in_dim` injection enforces for XLA.
     *
     * EQUAL-shape operands take a flat zip: no stride arithmetic and no
     * per-element index remap. Only genuinely mixed shapes pay for the
     * broadcast walk.
     */
    private fun binaryBroadcast(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
        f: (Float, Float) -> Float,
    ): FloatArray {
        val aNode = op.operands[0]
        val bNode = op.operands[1]
        val a = evalNode(aNode, env, multiResults)
        val b = evalNode(bNode, env, multiResults)
        val aDims = aNode.type.dims
        val bDims = bNode.type.dims
        if (aDims == bDims) {
            require(a.size == b.size) {
                "DxirInterpreter: ${op.op} operands have different sizes ${a.size} vs ${b.size}"
            }
            return FloatArray(a.size) { f(a[it], b[it]) }
        }
        val outDims = op.type.dims
        val aStrides = broadcastStrides(op, aDims, outDims, a.size, 0)
        val bStrides = broadcastStrides(op, bDims, outDims, b.size, 1)
        val outStrides = IntArray(outDims.size)
        run {
            var s = 1
            for (k in outDims.indices.reversed()) { outStrides[k] = s; s *= outDims[k] }
        }
        return FloatArray(sizeOf(op.type)) { flat ->
            var rem = flat
            var ia = 0
            var ib = 0
            for (k in outDims.indices) {
                val coord = rem / outStrides[k]
                rem -= coord * outStrides[k]
                ia += coord * aStrides[k]
                ib += coord * bStrides[k]
            }
            f(a[ia], b[ib])
        }
    }

    /**
     * Per-result-axis strides for one operand of a broadcasting binary op: the
     * operand's own row-major strides right-aligned into the result rank, with 0 on
     * the axes it lacks and on its size-1 axes (both replicate, so they never
     * advance the flat index).
     */
    private fun broadcastStrides(
        op: DxirOp,
        inDims: List<Int>,
        outDims: List<Int>,
        inSize: Int,
        operandIndex: Int,
    ): IntArray {
        val r = outDims.size
        require(inDims.size <= r) {
            "DxirInterpreter: ${op.op} operand $operandIndex rank ${inDims.size} exceeds result rank $r"
        }
        var expected = 1
        for (d in inDims) expected *= d
        require(expected == inSize) {
            "DxirInterpreter: ${op.op} operand $operandIndex holds $inSize elements but its shape is $inDims"
        }
        val offset = r - inDims.size
        val own = IntArray(inDims.size)
        run {
            var s = 1
            for (k in inDims.indices.reversed()) { own[k] = s; s *= inDims[k] }
        }
        val strides = IntArray(r)
        for (k in 0 until r) {
            val ik = k - offset
            if (ik < 0) continue
            require(inDims[ik] == outDims[k] || inDims[ik] == 1) {
                "DxirInterpreter: ${op.op} operand $operandIndex axis $ik = ${inDims[ik]} cannot " +
                    "broadcast to result axis $k = ${outDims[k]} (must be equal or 1)"
            }
            if (inDims[ik] != 1) strides[k] = own[ik]
        }
        return strides
    }

    /**
     * Evaluates [node] against [env], producing a `FloatArray` whose length is derived
     * from the node's [DxirType] (params take their length from the env entry).
     *
     * @param env mutable map from SSA id to its materialised `FloatArray`. The
     *   interpreter memoizes every op result it computes back into [env] so repeated
     *   sub-trees (e.g. `x` appearing twice in `MUL(x, x)`) don't re-evaluate.
     * @param multiResults side-map for ops with N > 1 results (IF, WHILE). Keyed by
     *   `(sourceId, resultIndex)`; result index 0 also lands in [env] for the common
     *   single-result lookup path. Defaults to a fresh map; callers that build their
     *   own subtrees can ignore it. [DxirBlockArg] reads its bound value from [env]
     *   too — region-arg binding happens in the WHILE / IF arms of [evalOp].
     */
    fun evalNode(
        node: DxirNode,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray> = HashMap(),
    ): FloatArray {
        // DxirOpResult shares its source op's SSA id (see DxirNode.kt — `override val id:
        // Int get() = source.id`), so a cache check keyed on `node.id` would wrongly
        // return the source's result[0] for every index. Route DxirOpResult through its
        // own branch first, which looks up the correct slot in `multiResults`.
        if (node is DxirOpResult) {
            val src = node.source
            evalNode(src, env, multiResults)
            val result = if (node.index == 0) {
                env[src.id]
                    ?: error("DxirInterpreter: source op id=${src.id} missing from env after eval")
            } else {
                multiResults[multiResultKey(src.id, node.index)]
                    ?: error(
                        "DxirInterpreter: multi-result slot (id=${src.id}, index=${node.index}) " +
                            "not materialised — source op ${src.op} did not populate multiResults",
                    )
            }
            // NB: do NOT cache into env[node.id] here — node.id == src.id, which would
            // stomp env[src.id] with the `index`-th result instead of result[0].
            return result
        }
        env[node.id]?.let { return it }
        val result = when (node) {
            is DxirParam -> error(
                "DxirInterpreter: param '${node.name}' (id=${node.id}) missing from env",
            )
            is DxirConst -> {
                val size = sizeOf(node.type)
                when (val v = node.value) {
                    // Scalar-valued const: splat the single value over the declared
                    // output shape. Canonical form for `const(1.0f, f32)` etc.
                    is Number -> FloatArray(size) { v.toFloat() }
                    // Bool const encoded as Kotlin Boolean (the form
                    // [BreakBearingWhile.classifyBreakCond] recognises for
                    // [BreakBearingWhile.BreakCondClass.Constant]). Materialised as
                    // 1f / 0f to match the interpreter's internal Bool encoding —
                    // see `if (pred[0] == 0f) break` in [evalWhile].
                    is Boolean -> FloatArray(size) { if (v) 1f else 0f }
                    // §0.4.72 — rank-N const whose value is a full FloatArray.
                    // Capture.kt (§0.4.71 fix) uses this form to carry the tape's
                    // cached rank-N leaf value through to the captured function.
                    // The array's size must match the declared type's size — a
                    // mismatch here is a compile-pipeline bug, not a user error.
                    is FloatArray -> {
                        require(v.size == size) {
                            "DxirInterpreter: FloatArray const has size ${v.size} but type ${node.type} " +
                                "requires $size"
                        }
                        v.copyOf()
                    }
                    else -> error("DxirInterpreter: non-numeric const value ${node.value}")
                }
            }
            is DxirOp -> evalOp(node, env, multiResults)
            is DxirOpResult -> error("unreachable — handled above")
            is DxirCall -> error(
                "DxirInterpreter: DxirCall not supported (id=${node.id})",
            )
            is DxirBlockArg -> error(
                "DxirInterpreter: DxirBlockArg id=${node.id} not bound — region-arg " +
                    "binding must happen via the enclosing IF / WHILE arm of evalOp",
            )
        }
        // §0.4.456 (G1b) — central bf16 snap: see [snapToBf16]'s KDoc for the
        // convention. Every bf16-typed node's memoized array holds only
        // bf16-representable (widened) values. Multi-result index-0 slots pass
        // through here too; index>0 slots come out of region bodies whose own
        // nodes were each snapped on THEIR eval, so the invariant holds there
        // by composition.
        val snapped = if (node.type.dtype == io.tlaloc.core.BF16) snapToBf16(result) else result
        env[node.id] = snapped
        return snapped
    }

    /** Pack `(sourceId, resultIndex)` into a single Long key for [multiResults] lookup. */
    private fun multiResultKey(sourceId: Int, index: Int): Long =
        (sourceId.toLong() shl 32) or (index.toLong() and 0xFFFFFFFFL)

    private fun evalOp(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        return when (op.op) {
            // Phase A5c — the elementwise binaries evaluate with NumPy implicit
            // broadcasting when their operand shapes DIFFER: operands right-align
            // against the result shape, a size-1 axis stretches, a rank-deficient
            // operand gains replicated leading axes. Equal-shape operands keep the
            // flat zip they have always had (see [binaryBroadcast]), so every
            // pre-A5c program evaluates bit-identically.
            OpKind.ADD -> binaryBroadcast(op, env, multiResults) { x, y -> x + y }
            OpKind.SUB -> binaryBroadcast(op, env, multiResults) { x, y -> x - y }
            OpKind.MUL -> binaryBroadcast(op, env, multiResults) { x, y -> x * y }
            // An integer divide truncates toward zero, as StableHLO's does.
            OpKind.DIV -> if (op.type.dtype == io.tlaloc.core.I32 || op.type.dtype == io.tlaloc.core.I64) {
                binaryBroadcast(op, env, multiResults) { x, y -> (x / y).toInt().toFloat() }
            } else {
                binaryBroadcast(op, env, multiResults) { x, y -> x / y }
            }
            OpKind.ARGMAX -> evalArgmax(op, evalNode(op.operands[0], env, multiResults)).let { a -> FloatArray(a.size) { a[it].toFloat() } }
            OpKind.NEG -> {
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { -a[it] }
            }
            OpKind.ABS -> {
                // §0.4.167 — element-wise absolute value. AbsRule's adjoint emits
                // STEP(x) - STEP(-x) (= sign(x)); both STEPs route through this
                // interpreter via the existing arm.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.abs(a[it]) }
            }
            OpKind.STEP -> {
                // step(x) = 1 if x > 0 else 0 — matches XLA's GT+select semantics at x=0.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { if (a[it] > 0f) 1f else 0f }
            }
            OpKind.RELU -> {
                // §0.4.438 — F2: the forward twin of ReluRule's STEP mask,
                // same `> 0` convention (x = 0 → 0 both here and in the
                // gradient). Until Phase F no interpreted graph carried a
                // forward RELU — the value-tape computes forwards host-side
                // and ReluRule's contributions are STEP+MUL — but the
                // compiler-route training step evaluates the transform's
                // `includeForward` output, which re-emits the primal ops.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { if (a[it] > 0f) a[it] else 0f }
            }
            OpKind.SIGN -> {
                // §0.4.204 — sign(x) = +1 / -1 / 0 for x>0 / x<0 / x=0. Used by
                // CartPole's policy `a = sign(tanh(...) - ε)`. SignRule emits a
                // zero gradient for it (sign is non-differentiable at the origin
                // and constant elsewhere); the runtime forward path is what this
                // interpreter arm covers.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) {
                    when {
                        a[it] > 0f -> 1f
                        a[it] < 0f -> -1f
                        else -> 0f
                    }
                }
            }
            OpKind.NOT -> {
                // Boolean negation; same 0f/1f encoding as STEP. NOT is the dxir
                // primitive F3 emits when canonicalising an IF's branch order
                // (docs/plans/STAGE_B_PLAN.md §4.4).
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { if (a[it] != 0f) 0f else 1f }
            }
            OpKind.LAND -> {
                // §0.4.50 — logical AND on Bool values encoded as 0f/1f. Emitted by
                // the FIR break-hoist path: `LAND(original_cond, NOT(break_cond))`.
                val a = evalNode(op.operands[0], env, multiResults)
                val b = evalNode(op.operands[1], env, multiResults)
                require(a.size == b.size) {
                    "DxirInterpreter: LAND operands different sizes ${a.size} vs ${b.size}"
                }
                FloatArray(a.size) { if (a[it] != 0f && b[it] != 0f) 1f else 0f }
            }
            OpKind.POW -> {
                // Element-wise power: result[i] = base[i] ^ exp[i]. Stage B.3 added this
                // arm because C6's closed form for `Σ_{i=0}^{n-1} a^i` resolves to a
                // POW-bearing dxir expression when the trip count is symbolic. Math is
                // routed through `kotlin.math.pow` (Double precision then truncated to
                // Float) — both negative-base + non-integer-exp and zero^zero edge
                // cases follow `kotlin.math.pow`'s definitions; document if a benchmark
                // exposes a deviation. Phase A5c routes it through the same
                // broadcasting evaluator as ADD/SUB/MUL/DIV.
                binaryBroadcast(op, env, multiResults) { x, y ->
                    x.toDouble().pow(y.toDouble()).toFloat()
                }
            }
            OpKind.LOG -> {
                // Element-wise natural logarithm. Stage B.3 PowRule needs LOG for the
                // exp-gradient adjoint `d/dexp(base^exp) = base^exp · ln(base)`; without
                // LOG in the interpreter, grad-through-POW with a variable exponent
                // can't evaluate. `kotlin.math.ln` follows IEEE semantics: ln(0) = -∞,
                // ln(negative) = NaN.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.ln(a[it].toDouble()).toFloat() }
            }
            OpKind.EXP -> {
                // Element-wise natural exponential. Stage A §0.4.22 ExpRule evaluates
                // through this; also produces the correct `exp(x)` as a forward value.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.exp(a[it].toDouble()).toFloat() }
            }
            OpKind.SIN -> {
                // §0.4.166 — element-wise sine. SinRule's adjoint emits a fresh COS;
                // both ops route through this interpreter.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.sin(a[it].toDouble()).toFloat() }
            }
            OpKind.COS -> {
                // §0.4.166 — element-wise cosine. CosRule's adjoint emits SIN.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.cos(a[it].toDouble()).toFloat() }
            }
            OpKind.TAN -> {
                // §0.4.395 — element-wise tangent (Phase C2). TanRule's adjoint
                // recomputes TAN through this same arm (1 + tan²). IEEE at the
                // poles: tan(π/2 ± ε) is finite-but-huge in Double, ±∞ never.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.tan(a[it].toDouble()).toFloat() }
            }
            OpKind.ATAN -> {
                // §0.4.395 — element-wise arctangent (Phase C2), range (−π/2, π/2).
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.atan(a[it].toDouble()).toFloat() }
            }
            OpKind.EXPM1 -> {
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.expm1(a[it].toDouble()).toFloat() }
            }
            OpKind.LOG1P -> {
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.ln1p(a[it].toDouble()).toFloat() }
            }
            // §0.4.402 — Phase C1 special functions, through the shared Double
            // kernels in `:core/SpecialFunctions.kt` (Lanczos g=7 lgamma;
            // recurrence-to-asymptotic digamma/trigamma) — bit-for-bit the
            // tensor host ops, which call the same functions.
            OpKind.LGAMMA -> {
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { a[it].toDouble().lgamma().toFloat() }
            }
            OpKind.DIGAMMA -> {
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { a[it].toDouble().digamma().toFloat() }
            }
            OpKind.TRIGAMMA -> {
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { a[it].toDouble().trigamma().toFloat() }
            }
            // §0.4.405 — general polygamma: the order is a compile-time integer
            // attr (n ≥ 2 by the FIR-normalisation invariant, though the shared
            // kernel accepts any n in 0..100).
            OpKind.POLYGAMMA -> {
                val a = evalNode(op.operands[0], env, multiResults)
                val order = (op.attrs["order"] as? Number)?.toInt()
                    ?: error("POLYGAMMA is missing its integer 'order' attr")
                FloatArray(a.size) { a[it].toDouble().polygamma(order).toFloat() }
            }
            // §0.4.408 — Phase D1 stateless PRNG draws: creation ops whose
            // stream is determined by two key words + the `dims` attr. Both
            // arms call the SAME `:core/Random.kt` kernels the host tensor
            // surface uses, so host and interpreter agree bit-for-bit by
            // construction (asserted in DxirRngTest). The `dims` attr must
            // equal the concrete result type's dims — the shape is static in
            // BOTH key forms, so grad-{} -1 sentinels still cannot occur here.
            //
            // §0.4.432 — the runtime-key operand form: two scalar-I32
            // operands carry the key words (attrs absent, the forms are
            // exclusive), read at execution time via [scalarKeyWord]. An
            // Int-carrying DxirConst is read verbatim (exact for any 32-bit
            // word); any other node rides this interpreter's F32 value
            // domain, guarded to |key| < 2^24 with a loud named refusal —
            // the StableHLO path carries high-bit runtime keys exactly.
            OpKind.RNG_UNIFORM, OpKind.RNG_NORMAL -> {
                val dims = (op.attrs["dims"] as? List<*>)?.map {
                    (it as? Number)?.toInt() ?: error("${op.op} 'dims' attr must be List<Int>")
                } ?: error("${op.op} is missing its List<Int> 'dims' attr")
                require(dims == op.type.dims) {
                    "${op.op} 'dims' attr $dims disagrees with result type dims ${op.type.dims}"
                }
                val key = when (op.operands.size) {
                    0 -> {
                        val k0 = (op.attrs["key0"] as? Number)?.toInt()
                            ?: error("${op.op} is missing its integer 'key0' attr")
                        val k1 = (op.attrs["key1"] as? Number)?.toInt()
                            ?: error("${op.op} is missing its integer 'key1' attr")
                        RandomKey(k0, k1)
                    }
                    2 -> {
                        require("key0" !in op.attrs && "key1" !in op.attrs) {
                            "${op.op} carries both key operands and key0/key1 attrs — the " +
                                "literal-attr and runtime-operand key forms are exclusive"
                        }
                        RandomKey(
                            scalarKeyWord(op, 0, env, multiResults),
                            scalarKeyWord(op, 1, env, multiResults),
                        )
                    }
                    else -> error(
                        "${op.op} takes 0 operands (literal key0/key1 attrs) or 2 " +
                            "(scalar I32 runtime key words); got ${op.operands.size}",
                    )
                }
                val n = dims.fold(1) { acc, d -> acc * d }
                if (op.op == OpKind.RNG_UNIFORM) uniformFloats(key, n) else normalFloats(key, n)
            }
            OpKind.SQRT -> {
                // Element-wise square root. `kotlin.math.sqrt` returns NaN for negative
                // operands, matching IEEE semantics.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.sqrt(a[it].toDouble()).toFloat() }
            }
            // §0.4.479 — RSQRT and SILU had StableHLO emission
            // (`stablehlo.rsqrt`, `emitSilu`), a cost-model arm, a TileFusion
            // entry and a RECOGNIZER ANCHOR each (RmsNormRecognizer anchors on
            // RSQRT, SwiGLURecognizer on SILU) — and no interpreter arm, so
            // the reference evaluator refused the two ops every real
            // transformer graph in this repo is built out of. Found by
            // building one (H3c-2's Llama decode step). The arms follow the
            // house convention of the SQRT/SIGMOID arms directly above and
            // below: evaluate in Double, narrow once.
            OpKind.RSQRT -> {
                // 1/sqrt(x). NaN for x < 0 and +Inf at 0, which is IEEE and
                // is what `stablehlo.rsqrt` does.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { (1.0 / kotlin.math.sqrt(a[it].toDouble())).toFloat() }
            }
            OpKind.SILU -> {
                // x * σ(x) — the SAME composition the emitter's emitSilu
                // builds, so the two agree by construction rather than by a
                // shared closed form neither of them has.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) {
                    val x = a[it].toDouble()
                    (x / (1.0 + kotlin.math.exp(-x))).toFloat()
                }
            }
            OpKind.TANH -> {
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { kotlin.math.tanh(a[it].toDouble()).toFloat() }
            }
            OpKind.SIGMOID -> {
                // σ(x) = 1 / (1 + exp(-x)). Evaluated in Double precision for stability
                // at large |x| before narrowing to Float.
                val a = evalNode(op.operands[0], env, multiResults)
                FloatArray(a.size) { (1.0 / (1.0 + kotlin.math.exp(-a[it].toDouble()))).toFloat() }
            }
            OpKind.TRANSPOSE -> {
                // §0.4.136 — rank-N stride-based transpose. The original rank-2-only
                // path covered all paths VjpRules emitted (MatmulRule's `[1, 0]` swap),
                // but §0.4.135's batched-MATMUL substrate implies an eventual batched
                // MatmulRule which would emit `[0, 2, 1]`-style permutations. The
                // implementation below handles any valid permutation of any rank.
                //
                // Algorithm: the output element at multi-index (i_0, …, i_{N-1})
                // corresponds to the input element at multi-index
                // (j_0, …, j_{N-1}) where `j[perm[k]] = i_k`. Equivalently, walking
                // the output in row-major order, the input flat offset accumulates
                // `i_k * inputStrides[perm[k]]` per output axis `k`.
                val a = evalNode(op.operands[0], env, multiResults)
                val inputType = op.operands[0].type
                val perm = (op.attrs["permutation"] as? List<*>)
                    ?.map { (it as Number).toInt() }
                    ?: emptyList()
                evalTranspose(inputType, perm, a)
            }
            // Dense linear algebra: every arm widens to Double, runs the shared
            // `LinalgKernels` routine and narrows once, as the `:core` host twins do.
            // CHOLESKY, TRIANGULAR_SOLVE and TRIANGLE take leading batch axes (vmap's): one
            // kernel call per matrix; a rank-2 operand is the single call it always was.
            OpKind.CHOLESKY -> {
                val n = linalgBatchedSquareDim(op.operands[0].type, "CHOLESKY")
                val a = evalNode(op.operands[0], env, multiResults)
                perMatrix(a, n * n, matricesOf(op.operands[0].type), listOf()) { s, _ -> LinalgKernels.cholesky(widen(s), n).narrow() }
            }
            OpKind.TRIANGULAR_SOLVE -> {
                val aType = op.operands[0].type
                val n = linalgBatchedSquareDim(aType, "TRIANGULAR_SOLVE")
                val bType = op.operands[1].type
                val r = aType.rank
                require(bType.rank == r && bType.dims[r - 2] == n && bType.dims.take(r - 2) == aType.dims.take(r - 2)) {
                    "DxirInterpreter: TRIANGULAR_SOLVE needs B of shape [..., $n, k] with A's leading axes; got ${bType.dims}"
                }
                val k = bType.dims[r - 1]
                val a = evalNode(op.operands[0], env, multiResults)
                val b = evalNode(op.operands[1], env, multiResults)
                perMatrix(a, n * n, matricesOf(op.operands[0].type), listOf(b to n * k)) { sa, others ->
                    LinalgKernels.triangularSolve(
                        widen(sa), widen(others[0]), n, k,
                        lower = linalgBoolAttr(op, "lower"),
                        transposeA = linalgBoolAttr(op, "transpose_a"),
                        unitDiagonal = linalgBoolAttr(op, "unit_diagonal"),
                    ).narrow()
                }
            }
            OpKind.SOLVE -> {
                val aType = op.operands[0].type
                val n = linalgBatchedSquareDim(aType, "SOLVE")
                val bType = op.operands[1].type
                val r = aType.rank
                require(bType.rank == r && bType.dims[r - 2] == n && bType.dims.take(r - 2) == aType.dims.take(r - 2)) {
                    "DxirInterpreter: SOLVE needs B of shape [..., $n, k] with A's leading axes; got ${bType.dims}"
                }
                val k = bType.dims[r - 1]
                val a = evalNode(op.operands[0], env, multiResults)
                val b = evalNode(op.operands[1], env, multiResults)
                perMatrix(a, n * n, matricesOf(op.operands[0].type), listOf(b to n * k)) { sa, others ->
                    LinalgKernels.solve(widen(sa), widen(others[0]), n, k, linalgBoolAttr(op, "transpose_a")).narrow()
                }
            }
            OpKind.QR_Q, OpKind.QR_R -> {
                val t = op.operands[0].type
                val r = t.rank
                require(r >= 2 && t.dims[r - 2] >= t.dims[r - 1]) {
                    "DxirInterpreter: ${op.op} needs matrices (rank 2, or leading batch axes) with rows ≥ columns; got ${t.dims}"
                }
                val rows = t.dims[r - 2]
                val cols = t.dims[r - 1]
                val a = evalNode(op.operands[0], env, multiResults)
                perMatrix(a, rows * cols, matricesOf(op.operands[0].type), listOf()) { s, _ ->
                    val (q, rr) = LinalgKernels.qr(widen(s), rows, cols)
                    (if (op.op == OpKind.QR_Q) q else rr).narrow()
                }
            }
            OpKind.EIGH_W, OpKind.EIGH_V -> {
                val n = linalgBatchedSquareDim(op.operands[0].type, op.op.name)
                val a = evalNode(op.operands[0], env, multiResults)
                perMatrix(a, n * n, matricesOf(op.operands[0].type), listOf()) { s, _ ->
                    val (w, v) = LinalgKernels.eigh(widen(s), n)
                    (if (op.op == OpKind.EIGH_W) w else v).narrow()
                }
            }
            OpKind.DET -> {
                val n = linalgBatchedSquareDim(op.operands[0].type, "DET")
                val a = evalNode(op.operands[0], env, multiResults)
                perMatrix(a, n * n, matricesOf(op.operands[0].type), listOf()) { sa, _ -> floatArrayOf(LinalgKernels.det(widen(sa), n).toFloat()) }
            }
            OpKind.TRIANGLE -> {
                val t = op.operands[0].type
                require(t.rank >= 2) { "DxirInterpreter: TRIANGLE needs an operand of rank 2 or more; got ${t.dims}" }
                val rows = t.dims[t.rank - 2]
                val cols = t.dims[t.rank - 1]
                val a = evalNode(op.operands[0], env, multiResults)
                perMatrix(a, rows * cols, matricesOf(op.operands[0].type), listOf()) { s, _ ->
                    LinalgKernels.triangle(
                        widen(s), rows, cols,
                        linalgScaleAttr(op, "lower"), linalgScaleAttr(op, "diagonal"), linalgScaleAttr(op, "upper"),
                    ).narrow()
                }
            }
            OpKind.REVERSE -> {
                // §0.4.396 — flip along the listed axes (stablehlo.reverse).
                val a = evalNode(op.operands[0], env, multiResults)
                val axes = (op.attrs["dimensions"] as? List<*>)
                    ?.map { (it as Number).toInt() }
                    ?: error("DxirInterpreter: REVERSE op is missing required 'dimensions' attr")
                evalReverse(op.operands[0].type, axes, a)
            }
            OpKind.MATMUL -> if ("lhs_contracting_dims" in op.attrs || "rhs_contracting_dims" in op.attrs) {
                evalMatmulContracting(op, evalNode(op.operands[0], env, multiResults), evalNode(op.operands[1], env, multiResults))
            } else {
                // §0.4.135 — rank-2 (`(M,K) @ (K,N) → (M,N)`) plus rank-3+ batched
                // (`(B0..Bk, M, K) @ (B0..Bk, K, N) → (B0..Bk, M, N)`). The batched
                // path uses the canonical convention: all leading axes are batching
                // dims; the last two are M/K (lhs) and K/N (rhs). Equivalent to MLIR
                // `stablehlo.dot_general` with `batching_dims = [0..k]`,
                // `contracting_dims = [k+2] x [k+1]`.
                val aType = op.operands[0].type
                val bType = op.operands[1].type
                require(aType.rank >= 2 && bType.rank >= 2) {
                    "DxirInterpreter: MATMUL requires rank ≥ 2 operands, got ${aType.dims} x ${bType.dims}"
                }
                // A rank-2 rhs against a batched lhs is shared by every batch element (vmap's
                // `x · W` with W not batched): NumPy's matmul broadcasting of that one case.
                val sharedRhs = bType.rank == 2 && aType.rank > 2
                require(aType.rank == bType.rank || sharedRhs) {
                    "DxirInterpreter: MATMUL operands must have matching ranks for canonical batched " +
                        "shape; got ${aType.dims} x ${bType.dims}"
                }
                val r = aType.rank
                val m = aType.dims[r - 2]
                val k = aType.dims[r - 1]
                val kB = bType.dims[bType.rank - 2]
                val n = bType.dims[bType.rank - 1]
                require(k == kB) {
                    "DxirInterpreter: MATMUL inner dim mismatch: ${aType.dims} x ${bType.dims}"
                }
                // Batch dims (axes 0..r-3) must agree elementwise.
                for (axis in 0 until if (sharedRhs) 0 else r - 2) {
                    require(aType.dims[axis] == bType.dims[axis]) {
                        "DxirInterpreter: MATMUL batch axis $axis mismatch: ${aType.dims} x ${bType.dims}"
                    }
                }
                val a = evalNode(op.operands[0], env, multiResults)
                val b = evalNode(op.operands[1], env, multiResults)
                val batchSize = if (r == 2) 1 else aType.dims.subList(0, r - 2).reduce(Int::times)
                require(a.size == batchSize * m * k) {
                    "DxirInterpreter: MATMUL lhs size ${a.size} does not match batch*m*k=${batchSize * m * k}"
                }
                require(b.size == (if (sharedRhs) 1 else batchSize) * k * n) {
                    "DxirInterpreter: MATMUL rhs size ${b.size} does not match batch*k*n=${batchSize * k * n}"
                }
                val out = FloatArray(batchSize * m * n)
                for (batch in 0 until batchSize) {
                    val aBase = batch * m * k
                    val bBase = if (sharedRhs) 0 else batch * k * n
                    val outBase = batch * m * n
                    for (i in 0 until m) {
                        for (p in 0 until k) {
                            val aip = a[aBase + i * k + p]
                            if (aip == 0f) continue
                            val rowOff = outBase + i * n
                            val bOff = bBase + p * n
                            for (j in 0 until n) {
                                out[rowOff + j] += aip * b[bOff + j]
                            }
                        }
                    }
                }
                out
            }
            OpKind.CONV2D, OpKind.CONV_TRANSPOSE2D -> {
                val lhs = evalNode(op.operands[0], env, multiResults)
                val rhs = evalNode(op.operands[1], env, multiResults)
                evalConv2d(op, lhs, rhs)
            }
            // §0.4.385 — the fused conv adjoints (runtime-solved padding).
            OpKind.CONV2D_DATA_ADJOINT, OpKind.CONV2D_KERNEL_ADJOINT ->
                evalConvAdjoint(op, env, multiResults)
            // §0.4.391 — the fused TRANSPOSED-conv adjoints (index inversion, so no
            // padding solve is needed at all).
            OpKind.CONV_TRANSPOSE2D_DATA_ADJOINT, OpKind.CONV_TRANSPOSE2D_KERNEL_ADJOINT ->
                evalConvTransposeAdjoint(
                    op,
                    evalNode(op.operands[0], env, multiResults),
                    evalNode(op.operands[1], env, multiResults),
                )
            OpKind.MAXPOOL2D, OpKind.AVGPOOL2D -> {
                evalPool2d(op, evalNode(op.operands[0], env, multiResults))
            }
            // §0.4.386 — the fused avgpool adjoint (runtime-extent).
            OpKind.AVGPOOL2D_GRAD ->
                evalAvgPoolGrad(op, evalNode(op.operands[0], env, multiResults))
            // §0.4.389 — the fused maxpool adjoint (window inverted, no upsample).
            OpKind.MAXPOOL2D_GRAD -> evalMaxPoolGrad(
                op,
                evalNode(op.operands[0], env, multiResults),
                evalNode(op.operands[1], env, multiResults),
                evalNode(op.operands[2], env, multiResults),
            )
            OpKind.BROADCAST -> {
                val a = evalNode(op.operands[0], env, multiResults)
                val outSize = sizeOf(op.type)
                val bcastDims = (op.attrs["broadcast_dimensions"] as? List<*>)
                    ?.map { (it as Number).toInt() }
                    ?: emptyList()
                val inDims = op.operands[0].type.dims
                val outDims = op.type.dims
                // §0.4.359 — the EMPTY broadcast_dimensions form is polymorphic:
                // a scalar seed splats to rank-N (SumRule/MeanRule), and a
                // keepdims-shaped equal-rank input stretches by shape (many
                // reduction VJP rules — Tanh/Max/Min/Softmax adjoints — emit the
                // un-reduce with empty dims). §0.4.371 — the NON-empty form is
                // full `stablehlo.broadcast_in_dim`: input axis j maps to output
                // axis broadcast_dimensions[j]; a size-1 input axis stretches, an
                // unlisted output axis is a NEW replicated axis (the
                // rank-increasing broadcastTo). Matches the emitter's
                // [emitBroadcast]. Empty+equal-rank folds into the general path
                // via a synthesized identity mapping.
                val effectiveDims = if (bcastDims.isEmpty() && a.size != 1 && inDims.size == outDims.size) {
                    inDims.indices.toList()
                } else {
                    bcastDims
                }
                if (effectiveDims.isEmpty()) {
                    require(a.size == 1) {
                        "DxirInterpreter: BROADCAST with empty broadcast_dimensions requires a scalar " +
                            "(size-1) input or an equal-rank keepdims input; got shape $inDims -> $outDims"
                    }
                    FloatArray(outSize) { a[0] }
                } else {
                    val bcastDims = effectiveDims
                    require(bcastDims.size == inDims.size) {
                        "DxirInterpreter: BROADCAST broadcast_dimensions length ${bcastDims.size} " +
                            "must equal input rank ${inDims.size}"
                    }
                    require(bcastDims.all { it in outDims.indices } && bcastDims.toSet().size == bcastDims.size) {
                        "DxirInterpreter: BROADCAST broadcast_dimensions=$bcastDims out of range / " +
                            "not unique for output rank ${outDims.size}"
                    }
                    for (j in inDims.indices) {
                        val od = outDims[bcastDims[j]]
                        require(inDims[j] == od || inDims[j] == 1) {
                            "DxirInterpreter: BROADCAST input dim $j = ${inDims[j]} cannot map to " +
                                "output axis ${bcastDims[j]} = $od (must be equal or 1)"
                        }
                    }
                    val inStrides = IntArray(inDims.size)
                    var st = 1
                    for (k in inDims.indices.reversed()) { inStrides[k] = st; st *= inDims[k] }
                    val outStrides = IntArray(outDims.size)
                    st = 1
                    for (k in outDims.indices.reversed()) { outStrides[k] = st; st *= outDims[k] }
                    FloatArray(outSize) { flat ->
                        var rem = flat
                        var src = 0
                        for (k in outDims.indices) {
                            val coord = rem / outStrides[k]
                            rem %= outStrides[k]
                            val j = bcastDims.indexOf(k)
                            if (j >= 0 && inDims[j] != 1) src += coord * inStrides[j]
                        }
                        a[src]
                    }
                }
            }
            OpKind.GATHER -> {
                // §0.4.41 — original S2 shape: `GATHER(arr: rank-1, idx: scalar I32) → scalar`.
                // §0.4.111 — extended to `GATHER(arr: rank-2, idx: scalar I32) → rank-1`,
                // selecting the row at row-major offset `idx`. §0.4.132 — generalised
                // to any rank ≥ 1: `GATHER(arr: rank-r, idx: scalar I32) → rank-(r-1)`,
                // selecting the slice at axis-0 position `idx` (row-major contiguous
                // block of size `prod(arr.dims[1..])`). `idx` out-of-bounds is a
                // fail-loud runtime error; benchmark porters are expected to keep
                // indices within `0 until arr.dims[0]`.
                require(op.operands.size == 2) {
                    "DxirInterpreter: GATHER requires 2 operands (arr, idx), got ${op.operands.size}"
                }
                val arrType = op.operands[0].type
                val idxType = op.operands[1].type
                require(arrType.rank >= 1) {
                    "DxirInterpreter: GATHER arr must be rank ≥ 1, got rank=${arrType.rank}"
                }
                require(idxType.isScalar && idxType.dtype == io.tlaloc.core.I32) {
                    "DxirInterpreter: GATHER idx must be scalar I32, got $idxType"
                }
                val arr = evalNode(op.operands[0], env, multiResults)
                val idxArr = evalNode(op.operands[1], env, multiResults)
                val i = idxArr[0].toInt()
                val outer = arrType.dims[0]
                val sliceSize = if (arrType.rank == 1) 1 else arrType.dims.drop(1).reduce(Int::times)
                require(i in 0 until outer) {
                    "DxirInterpreter: GATHER idx=$i out of bounds for rank-${arrType.rank} " +
                        "array of shape ${arrType.dims}"
                }
                require(arr.size == outer * sliceSize) {
                    "DxirInterpreter: GATHER rank-${arrType.rank} arr backing size ${arr.size} " +
                        "doesn't match shape ${arrType.dims}"
                }
                FloatArray(sliceSize) { off -> arr[i * sliceSize + off] }
            }
            OpKind.SCATTER_ADD -> {
                // §0.4.45 — original shape: `base[idx] += value` with rank-1 base + scalar value.
                // §0.4.111 — extended to `base[idx, :] += value` with rank-2 base + rank-1 value
                // (the gradient shape produced by GatherRule against a rank-2 GATHER).
                // §0.4.132 — generalised to any rank ≥ 1: `base[idx, ...] += value` where
                // `value` is rank-(base.rank - 1) and matches the trailing slice shape.
                require(op.operands.size == 3) {
                    "DxirInterpreter: SCATTER_ADD requires 3 operands (base, idx, value), got ${op.operands.size}"
                }
                val baseType = op.operands[0].type
                val idxType = op.operands[1].type
                val valueType = op.operands[2].type
                require(baseType.rank >= 1) {
                    "DxirInterpreter: SCATTER_ADD base must be rank ≥ 1, got rank=${baseType.rank}"
                }
                require(idxType.isScalar && idxType.dtype == io.tlaloc.core.I32) {
                    "DxirInterpreter: SCATTER_ADD idx must be scalar I32, got $idxType"
                }
                val expectedValueRank = baseType.rank - 1
                require(valueType.rank == expectedValueRank) {
                    "DxirInterpreter: SCATTER_ADD value must be rank-${expectedValueRank} for " +
                        "rank-${baseType.rank} base, got rank=${valueType.rank}"
                }
                val base = evalNode(op.operands[0], env, multiResults)
                val idxArr = evalNode(op.operands[1], env, multiResults)
                val value = evalNode(op.operands[2], env, multiResults)
                val i = idxArr[0].toInt()
                val outer = baseType.dims[0]
                val sliceSize = if (baseType.rank == 1) 1 else baseType.dims.drop(1).reduce(Int::times)
                require(i in 0 until outer) {
                    "DxirInterpreter: SCATTER_ADD idx=$i out of bounds for rank-${baseType.rank} " +
                        "array of shape ${baseType.dims}"
                }
                require(value.size == sliceSize) {
                    "DxirInterpreter: SCATTER_ADD value size ${value.size} doesn't match slice " +
                        "size $sliceSize for rank-${baseType.rank} base of shape ${baseType.dims}"
                }
                val out = base.copyOf()
                for (off in 0 until sliceSize) out[i * sliceSize + off] += value[off]
                out
            }
            OpKind.SCATTER -> {
                // §0.4.41 — original S2 shape: `SCATTER(base: rank-1, idx: scalar I32, value: scalar) → rank-1`.
                // §0.4.114 — extended to `SCATTER(base: rank-2, idx: scalar I32, value: rank-1) → rank-2`,
                // replacing row [idx] of `base` with `value`. §0.4.132 — generalised to
                // any rank ≥ 1: `SCATTER(base: rank-r, idx: scalar I32, value: rank-(r-1)) → rank-r`,
                // replacing the slice at axis-0 position `idx`. Non-destructive: returns
                // a fresh copy. The "into zeros" variant used by GatherRule's adjoint
                // is expressed as `SCATTER(BROADCAST(const(0), arr.type), idx, value)` —
                // one op kind, composed with BROADCAST at the emit site.
                require(op.operands.size == 3) {
                    "DxirInterpreter: SCATTER requires 3 operands (base, idx, value), got ${op.operands.size}"
                }
                val baseType = op.operands[0].type
                val idxType = op.operands[1].type
                val valueType = op.operands[2].type
                require(baseType.rank >= 1) {
                    "DxirInterpreter: SCATTER base must be rank ≥ 1, got rank=${baseType.rank}"
                }
                require(idxType.isScalar && idxType.dtype == io.tlaloc.core.I32) {
                    "DxirInterpreter: SCATTER idx must be scalar I32, got $idxType"
                }
                val expectedValueRank = baseType.rank - 1
                require(valueType.rank == expectedValueRank) {
                    "DxirInterpreter: SCATTER value must be rank-${expectedValueRank} for " +
                        "rank-${baseType.rank} base, got rank=${valueType.rank}"
                }
                val base = evalNode(op.operands[0], env, multiResults)
                val idxArr = evalNode(op.operands[1], env, multiResults)
                val value = evalNode(op.operands[2], env, multiResults)
                val i = idxArr[0].toInt()
                val outer = baseType.dims[0]
                val sliceSize = if (baseType.rank == 1) 1 else baseType.dims.drop(1).reduce(Int::times)
                require(i in 0 until outer) {
                    "DxirInterpreter: SCATTER idx=$i out of bounds for rank-${baseType.rank} " +
                        "array of shape ${baseType.dims}"
                }
                require(value.size == sliceSize) {
                    "DxirInterpreter: SCATTER value size ${value.size} doesn't match slice " +
                        "size $sliceSize for rank-${baseType.rank} base of shape ${baseType.dims}"
                }
                val out = base.copyOf()
                for (off in 0 until sliceSize) out[i * sliceSize + off] = value[off]
                out
            }
            // TOP_K / TAKE_ALONG / TAKE_ALONG_GRAD through the shared host kernels
            // (io.tlaloc.core.SelectionKernels); index operands arrive as whole numbers.
            OpKind.TOP_K -> {
                val x = evalNode(op.operands[0], env, multiResults)
                val k = (op.attrs["k"] as? Number)?.toInt() ?: error("TOP_K is missing its 'k' attr")
                val dims = op.operands[0].type.dims.toIntArray()
                io.tlaloc.core.SelectionKernels.topK(x.let { DoubleArray(it.size) { i -> it[i].toDouble() } }, dims, k)
                    .let { r -> FloatArray(r.size) { r[it].toDouble().toFloat() } }
            }
            OpKind.TAKE_ALONG -> {
                val x = evalNode(op.operands[0], env, multiResults)
                val idx = evalNode(op.operands[1], env, multiResults)
                val m = op.operands[1].type.dims[1]
                io.tlaloc.core.SelectionKernels.takeAlong(
                    x.let { DoubleArray(it.size) { i -> it[i].toDouble() } }, op.operands[0].type.dims.toIntArray(), IntArray(idx.size) { idx[it].toInt() }, m,
                ).let { r -> FloatArray(r.size) { r[it].toFloat() } }
            }
            OpKind.TAKE_ALONG_GRAD -> {
                val up = evalNode(op.operands[0], env, multiResults)
                val idx = evalNode(op.operands[1], env, multiResults)
                val m = op.operands[1].type.dims[1]
                io.tlaloc.core.SelectionKernels.takeAlongGrad(
                    up.let { DoubleArray(it.size) { i -> it[i].toDouble() } }, IntArray(idx.size) { idx[it].toInt() }, m, op.operands[2].type.dims.toIntArray(),
                ).let { r -> FloatArray(r.size) { r[it].toFloat() } }
            }
            OpKind.EMBEDDING -> {
                // §0.4.370 — EMBEDDING(table: rank-2 [V, D], indices: int rank-r)
                // → [indices.dims ++ [D]]. Each output row out[p, :] = table[idx[p], :]
                // for every flat index position p (a gather along the vocab axis).
                require(op.operands.size == 2) {
                    "DxirInterpreter: EMBEDDING requires 2 operands (table, indices), got ${op.operands.size}"
                }
                val tableType = op.operands[0].type
                val idxType = op.operands[1].type
                require(tableType.rank == 2) {
                    "DxirInterpreter: EMBEDDING table must be rank-2 (V, D), got ${tableType.dims}"
                }
                require(idxType.dtype == io.tlaloc.core.I32 || idxType.dtype == io.tlaloc.core.I64) {
                    "DxirInterpreter: EMBEDDING indices must be integer, got ${idxType.dtype}"
                }
                val table = evalNode(op.operands[0], env, multiResults)
                val idx = evalNode(op.operands[1], env, multiResults)
                val vocab = tableType.dims[0]
                val embedDim = tableType.dims[1]
                val positions = idx.size
                // §0.4.409 — optional `padding_index` attr (-1 / absent = none):
                // positions whose index equals it produce EXACT-zero rows and
                // skip the bounds check (a paddingIndex outside the vocab is
                // legal — it can never gather).
                val paddingIndex = (op.attrs["padding_index"] as? Int) ?: -1
                val out = FloatArray(positions * embedDim)
                for (p in 0 until positions) {
                    val v = idx[p].toInt()
                    if (paddingIndex >= 0 && v == paddingIndex) continue
                    require(v in 0 until vocab) {
                        "DxirInterpreter: EMBEDDING index $v out of bounds for vocab $vocab"
                    }
                    for (d in 0 until embedDim) out[p * embedDim + d] = table[v * embedDim + d]
                }
                out
            }
            OpKind.EMBEDDING_GRAD -> {
                // §0.4.370 — reverse of EMBEDDING w.r.t. the table.
                // EMBEDDING_GRAD(indices: int rank-r, upstream: [indices.dims ++ [D]],
                // tableTemplate: [V, D]) → dTable [V, D]. Scatter-ADD each upstream
                // row back to the vocab slot its index selected:
                // dTable[idx[p], :] += upstream[p, :]. The result type [V, D] carries
                // V and D (indices carry no gradient). §0.4.400 — the template
                // (operand 2) is SHAPE-ONLY for the `grad {}` synthesis path, where
                // -1 sentinel dims hide V; here the concrete result type already
                // carries the extents, so the template is deliberately NOT evaluated.
                require(op.operands.size == 3) {
                    "DxirInterpreter: EMBEDDING_GRAD requires 3 operands (indices, upstream, tableTemplate), " +
                        "got ${op.operands.size}"
                }
                val vocab = op.type.dims[0]
                val embedDim = op.type.dims[1]
                val idx = evalNode(op.operands[0], env, multiResults)
                val upstream = evalNode(op.operands[1], env, multiResults)
                val positions = idx.size
                require(upstream.size == positions * embedDim) {
                    "DxirInterpreter: EMBEDDING_GRAD upstream size ${upstream.size} != positions " +
                        "$positions * embedDim $embedDim"
                }
                // §0.4.409 — `padding_index` attr: padded positions are skipped
                // by the scatter walk, so the padded vocab row's gradient stays
                // exactly zero (mirrors the padded EMBEDDING arm above).
                val paddingIndex = (op.attrs["padding_index"] as? Int) ?: -1
                val out = FloatArray(vocab * embedDim)
                for (p in 0 until positions) {
                    val v = idx[p].toInt()
                    if (paddingIndex >= 0 && v == paddingIndex) continue
                    require(v in 0 until vocab) {
                        "DxirInterpreter: EMBEDDING_GRAD index $v out of bounds for vocab $vocab"
                    }
                    for (d in 0 until embedDim) out[v * embedDim + d] += upstream[p * embedDim + d]
                }
                out
            }
            OpKind.SPARSE_MATMUL -> {
                // §0.4.418 — Phase E1b: sparse [N, C] × dense [C, D] → dense
                // [N, D] over CSR components (values, colIdx, rowPtr, dense).
                // N is rowPtr's RUNTIME extent minus one (the runtime-extent
                // house pattern — never the result type), C the dense
                // operand's leading dim. The walk is E1a's
                // `SparseTensor.matmul(dense)` bit-for-bit: per-row Double
                // accumulator, increasing-k contraction order, narrowed once
                // per row. With `transposed = true` (the SparseMatmulRule
                // adjoint form) the SAME components compute Aᵀ · dense by
                // scattering `values[k] · dense[row(k), :]` into output row
                // colIdx[k] — per output element the same Double-add sequence
                // as `transpose().matmul(dense)` (see OpKind) — with the
                // output row extent C read off the 5th, SHAPE-ONLY template
                // operand (values never evaluated).
                val transposed = (op.attrs["transposed"] as? Boolean) ?: false
                val wantOperands = if (transposed) 5 else 4
                require(op.operands.size == wantOperands) {
                    "DxirInterpreter: SPARSE_MATMUL (transposed=$transposed) requires $wantOperands operands " +
                        "(values, colIdx, rowPtr, dense${if (transposed) ", denseTemplate" else ""}), " +
                        "got ${op.operands.size}"
                }
                val denseDims = op.operands[3].type.dims
                require(denseDims.size == 2) {
                    "DxirInterpreter: SPARSE_MATMUL dense operand must be rank-2, got $denseDims"
                }
                val values = evalNode(op.operands[0], env, multiResults)
                val colIdx = evalCsrIntOperand(op, 1, "colIdx", env, multiResults)
                val rowPtr = evalCsrIntOperand(op, 2, "rowPtr", env, multiResults)
                val dense = evalNode(op.operands[3], env, multiResults)
                val d = denseDims[1]
                val n = rowPtr.size - 1
                if (!transposed) {
                    val c = denseDims[0]
                    validateCsrComponents("SPARSE_MATMUL", values.size, colIdx, rowPtr, c)
                    val out = FloatArray(n * d)
                    val acc = DoubleArray(d)
                    for (i in 0 until n) {
                        acc.fill(0.0)
                        for (k in rowPtr[i] until rowPtr[i + 1]) {
                            val v = values[k].toDouble()
                            val bOff = colIdx[k] * d
                            for (j in 0 until d) acc[j] += v * dense[bOff + j]
                        }
                        val rowOff = i * d
                        for (j in 0 until d) out[rowOff + j] = acc[j].toFloat()
                    }
                    out
                } else {
                    val templateDims = op.operands[4].type.dims
                    require(templateDims.size == 2) {
                        "DxirInterpreter: transposed SPARSE_MATMUL denseTemplate must be rank-2, got $templateDims"
                    }
                    val cOut = templateDims[0]
                    require(denseDims[0] == n) {
                        "DxirInterpreter: transposed SPARSE_MATMUL dense operand has ${denseDims[0]} rows " +
                            "but rowPtr implies N=$n"
                    }
                    validateCsrComponents("SPARSE_MATMUL(transposed)", values.size, colIdx, rowPtr, cOut)
                    val acc = DoubleArray(cOut * d)
                    for (i in 0 until n) {
                        val dOff = i * d
                        for (k in rowPtr[i] until rowPtr[i + 1]) {
                            val v = values[k].toDouble()
                            val outOff = colIdx[k] * d
                            for (j in 0 until d) acc[outOff + j] += v * dense[dOff + j]
                        }
                    }
                    FloatArray(cOut * d) { acc[it].toFloat() }
                }
            }
            OpKind.SPARSE_MATMUL_VALUES_ADJOINT -> {
                // §0.4.418 — Phase E1b: the SDDMM masked to the sparsity
                // pattern, SPARSE_MATMUL's fused values-adjoint.
                // (upstream [N, D], dense [C, D], colIdx, rowPtr) → [nnz]:
                // d_values[k] = Σ_j upstream[row(k), j] · dense[colIdx[k], j],
                // one Double-accumulated length-D dot per stored entry.
                // nnz = colIdx's runtime extent, N = rowPtr's minus one.
                require(op.operands.size == 4) {
                    "DxirInterpreter: SPARSE_MATMUL_VALUES_ADJOINT requires 4 operands " +
                        "(upstream, dense, colIdx, rowPtr), got ${op.operands.size}"
                }
                val denseDims = op.operands[1].type.dims
                require(denseDims.size == 2) {
                    "DxirInterpreter: SPARSE_MATMUL_VALUES_ADJOINT dense operand must be rank-2, got $denseDims"
                }
                val upstream = evalNode(op.operands[0], env, multiResults)
                val dense = evalNode(op.operands[1], env, multiResults)
                val colIdx = evalCsrIntOperand(op, 2, "colIdx", env, multiResults)
                val rowPtr = evalCsrIntOperand(op, 3, "rowPtr", env, multiResults)
                val c = denseDims[0]
                val d = denseDims[1]
                val n = rowPtr.size - 1
                validateCsrComponents("SPARSE_MATMUL_VALUES_ADJOINT", colIdx.size, colIdx, rowPtr, c)
                require(upstream.size == n * d) {
                    "DxirInterpreter: SPARSE_MATMUL_VALUES_ADJOINT upstream size ${upstream.size} != " +
                        "N $n * D $d"
                }
                val out = FloatArray(colIdx.size)
                for (i in 0 until n) {
                    val upOff = i * d
                    for (k in rowPtr[i] until rowPtr[i + 1]) {
                        val dOff = colIdx[k] * d
                        var acc = 0.0
                        for (j in 0 until d) acc += upstream[upOff + j].toDouble() * dense[dOff + j]
                        out[k] = acc.toFloat()
                    }
                }
                out
            }
            OpKind.PAGED_ATTENTION -> evalPagedAttention(op, env, multiResults)
            OpKind.KV_CACHE_WRITE -> evalKvCacheWrite(op, env, multiResults)
            OpKind.DEQUANTIZE_KV -> evalDequantizeKv(op, env, multiResults)
            OpKind.CAUSAL_CONV1D -> evalCausalConv1d(op, env, multiResults)
            OpKind.GATED_DELTA_RULE -> evalGatedDeltaRule(op, env, multiResults)
            OpKind.MOE_EXPERTS -> evalMoeExperts(op, env, multiResults)
            OpKind.NGRAM_HASH -> evalNgramHash(op, env, multiResults)
            OpKind.INDEXER_TOPK -> evalIndexerTopk(op, env, multiResults)
            OpKind.GATED_RESIDUAL_PREP -> evalGatedResidualPrep(op, env, multiResults)
            OpKind.GATED_RESIDUAL_MIX -> evalGatedResidualMix(op, env, multiResults)
            OpKind.GDN_PREP -> evalGdnPrep(op, env, multiResults)
            OpKind.GDN_OUT_NORM_FP8 -> evalGdnOutNormFp8(op, env, multiResults)
            OpKind.SAMPLE_TOKENS -> evalSampleTokens(op, env, multiResults)
            OpKind.NVFP4_MATMUL -> evalNvfp4Matmul(op, env, multiResults)
            OpKind.NVFP4_EMBEDDING -> evalNvfp4Embedding(op, env, multiResults)
            OpKind.IF -> evalIf(op, env, multiResults)
            OpKind.WHILE -> evalWhile(op, env, multiResults)
            OpKind.COARSENED -> evalCoarsened(op, env, multiResults)
            OpKind.MOSAIC_KERNEL -> evalMosaicKernel(op, env, multiResults)
            OpKind.CAST -> {
                // §0.4.40 — dtype conversion at evaluation time. The FloatArray
                // storage already stores every dtype as a float-width view (see
                // this file's top comment on single-buffer storage), so the only
                // arithmetic that needs adjusting is truncation for Float→Int
                // and rounding for Double→Int. For Int→Float / Long→Double / etc.
                // widening, the stored float already represents the correct
                // integer value.
                val a = evalNode(op.operands[0], env, multiResults)
                val srcDtype = op.operands[0].type.dtype
                val dstDtype = op.type.dtype
                when {
                    // Narrowing-to-integer paths truncate toward zero (Kotlin's
                    // `toInt()` / `toLong()` semantics on Float/Double). §0.4.456 —
                    // bf16 joins the float sources: its widened-form values
                    // truncate identically.
                    (srcDtype == io.tlaloc.core.F32 || srcDtype == io.tlaloc.core.F64 ||
                        srcDtype == io.tlaloc.core.BF16) &&
                        (dstDtype == io.tlaloc.core.I32 || dstDtype == io.tlaloc.core.I64) ->
                        FloatArray(a.size) { a[it].toInt().toFloat() }
                    // To int8: truncate toward zero, as StableHLO's convert does for a
                    // value in range (outside it the result is left undefined there; this
                    // wraps). Widening int8 is the copy below.
                    (srcDtype == io.tlaloc.core.F32 || srcDtype == io.tlaloc.core.F64 ||
                        srcDtype == io.tlaloc.core.BF16) && dstDtype == io.tlaloc.core.I8 ->
                        FloatArray(a.size) { a[it].toInt().toByte().toFloat() }
                    // §0.4.456 (G1b) — f32→bf16 narrows through the §0.4.455 RNE
                    // helpers and stores the WIDENED forms of the rounded numbers
                    // (the FloatArray convention, see [snapToBf16]). Written
                    // explicitly here — the central evalNode snap would produce
                    // the identical array (RNE is idempotent), but CAST is the op
                    // that OWNS the rounding and should say so.
                    dstDtype == io.tlaloc.core.BF16 ->
                        FloatArray(a.size) { bf16BitsToFloat(floatToBf16Bits(a[it])) }
                    // §0.4.456 — bf16→f32 widening is EXACT: the source array
                    // already holds the widened forms, so the copy IS the cast.
                    // All other scalar-to-scalar conversions are no-ops at the
                    // FloatArray storage level — the integer value 0, 1, 2, ...
                    // stored as 0f, 1f, 2f already reads correctly as Float/Double.
                    else -> a.copyOf()
                }
            }
            // §0.4.77 — SUM is the reverse of BROADCAST (scalar-input MVP),
            // widened in §0.4.84 to handle axis-aware partial SUM via a
            // `reduction_dims` attr.
            //   * No attrs (or empty list) → sum over all axes → scalar.
            //     Matches Tracer.sum()'s all-axis primal and §0.4.77 MVP.
            //   * `reduction_dims = [a, b, ...]` → sum over those axes in
            //     the input, preserving the remaining axes. Used by
            //     BroadcastRule's axis-aware reverse (§0.4.84).
            // §0.4.360 — shape-plumbing evals.
            OpKind.CONCAT -> {
                val parts = op.operands.map { evalNode(it, env, multiResults) }
                val dim = (op.attrs["dimension"] as? Number)?.toInt() ?: 0
                val dims0 = op.operands[0].type.dims
                var outer = 1
                for (k in 0 until dim) outer *= dims0[k]
                var inner = 1
                for (k in dim + 1 until dims0.size) inner *= dims0[k]
                val axisLens = op.operands.map { it.type.dims[dim] }
                val out = FloatArray(sizeOf(op.type))
                var dst = 0
                for (o in 0 until outer) {
                    for ((pi, part) in parts.withIndex()) {
                        val len = axisLens[pi] * inner
                        val src = o * len
                        part.copyInto(out, dst, src, src + len)
                        dst += len
                    }
                }
                out
            }
            OpKind.SLICE -> {
                val a = evalNode(op.operands[0], env, multiResults)
                val inDims = op.operands[0].type.dims
                @Suppress("UNCHECKED_CAST")
                val starts = op.attrs["start_indices"] as List<Int>
                @Suppress("UNCHECKED_CAST")
                val limits = op.attrs["limit_indices"] as List<Int>
                @Suppress("UNCHECKED_CAST")
                val strides = op.attrs["strides"] as List<Int>
                val outDims = op.type.dims
                val inStrides = IntArray(inDims.size)
                var st = 1
                for (k in inDims.indices.reversed()) { inStrides[k] = st; st *= inDims[k] }
                val outStrides = IntArray(outDims.size)
                st = 1
                for (k in outDims.indices.reversed()) { outStrides[k] = st; st *= outDims[k] }
                FloatArray(sizeOf(op.type)) { flat ->
                    var rem = flat
                    var src = 0
                    for (k in outDims.indices) {
                        val coord = rem / outStrides[k]
                        rem %= outStrides[k]
                        src += (starts[k] + coord * strides[k]) * inStrides[k]
                    }
                    if (src !in a.indices) {
                        val input = op.operands[0]
                        val producer = if (input is DxirOp) "op ${input.op}" else input::class.simpleName
                        throw IndexOutOfBoundsException(
                            "SLICE src $src out of ${a.size}: inDims $inDims, starts $starts, " +
                                "limits ${op.attrs["limit_indices"]}, strides $strides, outDims $outDims; " +
                                "input declared ${input.type.dims}, produced by $producer",
                        )
                    }
                    a[src]
                }
            }
            OpKind.WHERE -> {
                val pred = evalNode(op.operands[0], env, multiResults)
                val a = evalNode(op.operands[1], env, multiResults)
                val b = evalNode(op.operands[2], env, multiResults)
                FloatArray(a.size) { if (pred[it] != 0f) a[it] else b[it] }
            }
            OpKind.COMPARE -> {
                val a = evalNode(op.operands[0], env, multiResults)
                val b = evalNode(op.operands[1], env, multiResults)
                val dir = op.attrs["direction"] as? String ?: error("COMPARE missing `direction` attr")
                FloatArray(a.size) {
                    val hit = when (dir) {
                        "EQ" -> a[it] == b[it]
                        "NE" -> a[it] != b[it]
                        "LT" -> a[it] < b[it]
                        "LE" -> a[it] <= b[it]
                        "GT" -> a[it] > b[it]
                        "GE" -> a[it] >= b[it]
                        else -> error("COMPARE: unknown direction `$dir`")
                    }
                    if (hit) 1f else 0f
                }
            }
            OpKind.PAD -> {
                val a = evalNode(op.operands[0], env, multiResults)
                val inDims = op.operands[0].type.dims
                @Suppress("UNCHECKED_CAST")
                val low = op.attrs["low"] as List<Int>
                val outDims = op.type.dims
                val inStrides = IntArray(inDims.size)
                var st = 1
                for (k in inDims.indices.reversed()) { inStrides[k] = st; st *= inDims[k] }
                val outStrides = IntArray(outDims.size)
                st = 1
                for (k in outDims.indices.reversed()) { outStrides[k] = st; st *= outDims[k] }
                val out = FloatArray(sizeOf(op.type))
                for (flat in a.indices) {
                    var rem = flat
                    var dst = 0
                    for (k in inDims.indices) {
                        val coord = rem / inStrides[k]
                        rem %= inStrides[k]
                        dst += (coord + low[k]) * outStrides[k]
                    }
                    out[dst] = a[flat]
                }
                out
            }
            // §0.4.359 — element-count-preserving relayout: row-major copy.
            OpKind.RESHAPE -> {
                val a = evalNode(op.operands[0], env, multiResults)
                require(a.size == sizeOf(op.type)) {
                    "DxirInterpreter: RESHAPE element count ${a.size} != ${sizeOf(op.type)}"
                }
                a.copyOf()
            }
            // §0.4.359 — axis-aware max/min reduction (the SUM skeleton with a
            // different accumulator; keepdims and dropped-dims outputs have the
            // same flat size, so op.type disambiguates for free).
            OpKind.MAX, OpKind.MIN -> {
                val a = evalNode(op.operands[0], env, multiResults)
                @Suppress("UNCHECKED_CAST")
                val reduceDims = (op.attrs["reduction_dims"] as? List<Int>)
                    ?: (0 until op.operands[0].type.rank).toList()
                val inputDims = op.operands[0].type.dims
                val isMax = op.op == OpKind.MAX
                if (reduceDims.size == inputDims.size || inputDims.isEmpty()) {
                    var acc = if (isMax) Float.NEGATIVE_INFINITY else Float.POSITIVE_INFINITY
                    for (x in a) acc = if (isMax) maxOf(acc, x) else minOf(acc, x)
                    floatArrayOf(acc)
                } else {
                    val keepDims = (0 until inputDims.size).filter { it !in reduceDims }
                    val outShape = keepDims.map { inputDims[it] }
                    val outSize = if (outShape.isEmpty()) 1 else outShape.fold(1) { acc, d -> acc * d }
                    val out = FloatArray(outSize) { if (isMax) Float.NEGATIVE_INFINITY else Float.POSITIVE_INFINITY }
                    val inStrides = IntArray(inputDims.size)
                    var st = 1
                    for (k in inputDims.indices.reversed()) { inStrides[k] = st; st *= inputDims[k] }
                    for (flat in a.indices) {
                        var rem = flat
                        var outIdx = 0
                        var outStride = 1
                        // project by dropping reduced axes (matches SUM's projection).
                        val coords = IntArray(inputDims.size)
                        for (k in inputDims.indices) { coords[k] = rem / inStrides[k]; rem %= inStrides[k] }
                        for (k in keepDims.indices.reversed()) {
                            outIdx += coords[keepDims[k]] * outStride
                            outStride *= inputDims[keepDims[k]]
                        }
                        out[outIdx] = if (isMax) maxOf(out[outIdx], a[flat]) else minOf(out[outIdx], a[flat])
                    }
                    out
                }
            }
            // §0.4.359 — numerically-stable softmax along the `axis` attr
            // (default last), matching the emitter's max-subtracting lowering.
            OpKind.SOFTMAX -> {
                val a = evalNode(op.operands[0], env, multiResults)
                val dims = op.operands[0].type.dims
                val rank = dims.size
                val axisRaw = (op.attrs["axis"] as? Number)?.toInt() ?: (rank - 1)
                val axis = if (axisRaw < 0) axisRaw + rank else axisRaw
                val axisLen = dims[axis]
                var inner = 1
                for (k in axis + 1 until rank) inner *= dims[k]
                var outer = 1
                for (k in 0 until axis) outer *= dims[k]
                val out = FloatArray(a.size)
                for (o in 0 until outer) {
                    for (i in 0 until inner) {
                        val base = o * axisLen * inner + i
                        var mx = Float.NEGATIVE_INFINITY
                        for (j in 0 until axisLen) mx = maxOf(mx, a[base + j * inner])
                        var sum = 0f
                        for (j in 0 until axisLen) {
                            val e = kotlin.math.exp((a[base + j * inner] - mx).toDouble()).toFloat()
                            out[base + j * inner] = e
                            sum += e
                        }
                        for (j in 0 until axisLen) out[base + j * inner] /= sum
                    }
                }
                out
            }
            // LOG_SOFTMAX along the `axis` attr (default last): the shared kernel, bit for
            // bit the host `logSoftmax`.
            OpKind.LOG_SOFTMAX -> {
                val a = evalNode(op.operands[0], env, multiResults)
                val dims = op.operands[0].type.dims
                val rank = dims.size
                val axisRaw = (op.attrs["axis"] as? Number)?.toInt() ?: (rank - 1)
                val axis = if (axisRaw < 0) axisRaw + rank else axisRaw
                io.tlaloc.core.SoftmaxKernels.logSoftmax(DoubleArray(a.size) { a[it].toDouble() }, dims.toIntArray(), axis).let { r -> FloatArray(r.size) { r[it].toFloat() } }
            }
            // SOFT_CROSS_ENTROPY along the `axis` attr (default last), kept at extent 1: the
            // shared kernel, bit for bit the host `softCrossEntropy`.
            OpKind.SOFT_CROSS_ENTROPY -> {
                val zs = evalNode(op.operands[0], env, multiResults)
                val zt = evalNode(op.operands[1], env, multiResults)
                val dims = op.operands[0].type.dims
                val rank = dims.size
                val axisRaw = (op.attrs["axis"] as? Number)?.toInt() ?: (rank - 1)
                val axis = if (axisRaw < 0) axisRaw + rank else axisRaw
                io.tlaloc.core.SoftmaxKernels.softCrossEntropy(DoubleArray(zs.size) { zs[it].toDouble() }, DoubleArray(zt.size) { zt[it].toDouble() }, dims.toIntArray(), axis).let { r -> FloatArray(r.size) { r[it].toFloat() } }
            }
            OpKind.SUM -> {
                val a = evalNode(op.operands[0], env, multiResults)
                @Suppress("UNCHECKED_CAST")
                val reduceDims = (op.attrs["reduction_dims"] as? List<Int>) ?: emptyList()
                val inputType = op.operands[0].type
                if (reduceDims.isEmpty()) {
                    var acc = 0f
                    for (x in a) acc += x
                    floatArrayOf(acc)
                } else {
                    // Generic axis-aware sum: iterate input linearly, project each
                    // element to an output index (by dropping the reduced axes'
                    // coordinates), accumulate.
                    val inputDims = inputType.dims
                    val keepDims = (0 until inputDims.size).filter { it !in reduceDims }
                    val outShape = keepDims.map { inputDims[it] }
                    val outSize = if (outShape.isEmpty()) 1 else outShape.fold(1) { acc, d -> acc * d }
                    val out = FloatArray(outSize)
                    // Row-major strides for input dims.
                    val inStrides = IntArray(inputDims.size)
                    if (inputDims.isNotEmpty()) {
                        inStrides[inputDims.size - 1] = 1
                        for (i in inputDims.size - 2 downTo 0) {
                            inStrides[i] = inStrides[i + 1] * inputDims[i + 1]
                        }
                    }
                    val outStrides = IntArray(keepDims.size)
                    if (keepDims.isNotEmpty()) {
                        outStrides[keepDims.size - 1] = 1
                        for (i in keepDims.size - 2 downTo 0) {
                            outStrides[i] = outStrides[i + 1] * outShape[i + 1]
                        }
                    }
                    for (flat in 0 until a.size) {
                        // Decompose `flat` into input coords, then project to out-coord.
                        var rem = flat
                        var outIdx = 0
                        for (d in inputDims.indices) {
                            val coord = rem / inStrides[d]
                            rem -= coord * inStrides[d]
                            val keepPos = keepDims.indexOf(d)
                            if (keepPos >= 0) outIdx += coord * outStrides[keepPos]
                        }
                        out[outIdx] += a[flat]
                    }
                    out
                }
            }
            // §0.4.415 — Phase B5 (customVjp): runtime shape assert on a USER
            // gradient_body return. Value-identity after requiring the value's
            // dims equal the template's — the template (operand[1]) contributes
            // SHAPE ONLY and is never evaluated. A mismatch is the user's vjpFn
            // violating the VJP shape contract; fail loudly, never accumulate a
            // silently wrong-shaped d_operand (design doc §4.1).
            // Identity on operand 0; the anchors only order the device program.
            OpKind.OPTIMIZATION_BARRIER -> evalNode(op.operands[0], env, multiResults)
            OpKind.CHECK_SHAPE_LIKE -> {
                val value = evalNode(op.operands[0], env, multiResults)
                val vDims = op.operands[0].type.dims
                val tDims = op.operands[1].type.dims
                require(vDims == tDims) {
                    "DxirInterpreter: CHECK_SHAPE_LIKE failed — customVjp gradient_body " +
                        "returned shape $vDims for an operand of shape $tDims (the user vjpFn " +
                        "violates the VJP shape contract: each d_operand must match its " +
                        "operand's shape)"
                }
                value
            }
            // §0.4.373 — SUM_TO (numpy unbroadcast): reduce operand[0] (value,
            // shape U) down to operand[1] (template, shape T) — the reverse
            // mirror of BROADCAST's in-place size-1 stretch. Sum over the
            // leading (U.rank − T.rank) axes AND over aligned axes where T == 1
            // but U > 1, keeping those axes size-1. Template contributes SHAPE
            // ONLY (its values are never evaluated — we read `.type.dims`).
            OpKind.SUM_TO -> {
                val value = evalNode(op.operands[0], env, multiResults)
                val uDims = op.operands[0].type.dims
                val tDims = op.operands[1].type.dims
                val ru = uDims.size
                val rt = tDims.size
                require(rt <= ru) {
                    "DxirInterpreter: SUM_TO template rank $rt exceeds value rank $ru"
                }
                val offset = ru - rt
                for (i in 0 until rt) {
                    require(tDims[i] == uDims[offset + i] || tDims[i] == 1) {
                        "DxirInterpreter: SUM_TO template dim $i = ${tDims[i]} incompatible with " +
                            "value axis ${offset + i} = ${uDims[offset + i]} (must be equal or 1)"
                    }
                }
                var outSize = 1
                for (d in tDims) outSize *= d
                val out = FloatArray(outSize)
                // Row-major strides.
                val inStrides = IntArray(ru)
                run { var s = 1; for (i in ru - 1 downTo 0) { inStrides[i] = s; s *= uDims[i] } }
                val outStrides = IntArray(rt)
                run { var s = 1; for (i in rt - 1 downTo 0) { outStrides[i] = s; s *= tDims[i] } }
                for (flat in value.indices) {
                    var rem = flat
                    var outIdx = 0
                    for (k in 0 until ru) {
                        val coord = rem / inStrides[k]
                        rem -= coord * inStrides[k]
                        val tAxis = k - offset
                        // Leading axes (tAxis < 0) and size-1-stretched aligned
                        // axes (tDims == 1) fold into index 0 → summed.
                        if (tAxis >= 0 && tDims[tAxis] != 1) outIdx += coord * outStrides[tAxis]
                    }
                    out[outIdx] += value[flat]
                }
                out
            }
            // §0.4.399 — BROADCAST_LIKE (broadcast-to-template): stretch
            // operand[0] (value, shape U) up to operand[1] (template, shape T)
            // under NumPy right-alignment — the forward twin of SUM_TO and its
            // VJP. Each aligned axis must be equal or size-1 in the value;
            // missing leading axes are replicated. Template contributes SHAPE
            // ONLY (its values are never evaluated — we read `.type.dims`).
            OpKind.BROADCAST_LIKE -> {
                val value = evalNode(op.operands[0], env, multiResults)
                val uDims = op.operands[0].type.dims
                val tDims = op.operands[1].type.dims
                val ru = uDims.size
                val rt = tDims.size
                require(ru <= rt) {
                    "DxirInterpreter: BROADCAST_LIKE value rank $ru exceeds template rank $rt"
                }
                val offset = rt - ru
                for (i in 0 until ru) {
                    require(uDims[i] == tDims[offset + i] || uDims[i] == 1) {
                        "DxirInterpreter: BROADCAST_LIKE value dim $i = ${uDims[i]} incompatible with " +
                            "template axis ${offset + i} = ${tDims[offset + i]} (must be equal or 1)"
                    }
                }
                // Identity fast path: nothing to stretch, nothing to replicate.
                if (uDims == tDims) {
                    value.copyOf()
                } else {
                    val inStrides = IntArray(ru)
                    run { var s = 1; for (i in ru - 1 downTo 0) { inStrides[i] = s; s *= uDims[i] } }
                    val outStrides = IntArray(rt)
                    run { var s = 1; for (i in rt - 1 downTo 0) { outStrides[i] = s; s *= tDims[i] } }
                    var outSize = 1
                    for (d in tDims) outSize *= d
                    val out = FloatArray(outSize)
                    for (flat in out.indices) {
                        var rem = flat
                        var src = 0
                        for (k in 0 until rt) {
                            val coord = rem / outStrides[k]
                            rem -= coord * outStrides[k]
                            val uAxis = k - offset
                            // Leading axes (uAxis < 0) and size-1-stretched aligned
                            // axes read the value's index 0.
                            if (uAxis >= 0 && uDims[uAxis] != 1) src += coord * inStrides[uAxis]
                        }
                        out[flat] = value[src]
                    }
                    out
                }
            }
            // §0.4.419 — ZEROS_LIKE (the param-addressed structural zero): zeros
            // of the template's shape and dtype. The template contributes SHAPE
            // ONLY — its values are never evaluated (we read `.type.dims`), the
            // BROADCAST_LIKE treatment. Integer dtypes ride the FloatArray value
            // encoding like every other integer tensor here.
            OpKind.ZEROS_LIKE -> {
                require(op.operands.size == 1) {
                    "DxirInterpreter: ZEROS_LIKE requires 1 operand (template), got ${op.operands.size}"
                }
                var size = 1
                for (d in op.operands[0].type.dims) size *= d
                FloatArray(size)
            }
            // §0.4.374 — PAD_TO (zero-pad to template): place operand[0] (value,
            // shape U) into a zero tensor of operand[1] (template, shape T = op.type)
            // at offset `low` per axis — the reverse mirror of SLICE. The trailing
            // pad is derived from the template's shape (`high[i] = T[i] − low[i] −
            // U[i]`), never an attr. Template contributes SHAPE ONLY (`.type.dims`).
            OpKind.PAD_TO -> {
                val value = evalNode(op.operands[0], env, multiResults)
                val vDims = op.operands[0].type.dims
                val tDims = op.type.dims
                val r = tDims.size
                require(vDims.size == r) {
                    "DxirInterpreter: PAD_TO value rank ${vDims.size} != template rank $r"
                }
                @Suppress("UNCHECKED_CAST")
                val low = op.attrs["low"] as List<Int>
                require(low.size == r) { "DxirInterpreter: PAD_TO `low` size ${low.size} != rank $r" }
                for (i in 0 until r) {
                    require(low[i] >= 0 && low[i] + vDims[i] <= tDims[i]) {
                        "DxirInterpreter: PAD_TO axis $i: low ${low[i]} + value ${vDims[i]} exceeds template ${tDims[i]}"
                    }
                }
                val inStrides = IntArray(r)
                run { var s = 1; for (i in r - 1 downTo 0) { inStrides[i] = s; s *= vDims[i] } }
                val outStrides = IntArray(r)
                run { var s = 1; for (i in r - 1 downTo 0) { outStrides[i] = s; s *= tDims[i] } }
                val out = FloatArray(sizeOf(op.type))
                for (flat in value.indices) {
                    var rem = flat
                    var dst = 0
                    for (k in 0 until r) {
                        val coord = rem / inStrides[k]
                        rem -= coord * inStrides[k]
                        dst += (coord + low[k]) * outStrides[k]
                    }
                    out[dst] = value[flat]
                }
                out
            }
            // §0.4.399 — SLICE_AT (window extraction at a literal offset): cut
            // out of operand[0] (value, shape U) the window of operand[1]'s
            // (template, shape T = op.type) runtime shape starting at `low` per
            // axis — the reverse mirror of PAD_TO and its VJP. Template
            // contributes SHAPE ONLY (`.type.dims`).
            OpKind.SLICE_AT -> {
                val value = evalNode(op.operands[0], env, multiResults)
                val vDims = op.operands[0].type.dims
                val tDims = op.type.dims
                val r = tDims.size
                require(vDims.size == r) {
                    "DxirInterpreter: SLICE_AT value rank ${vDims.size} != template rank $r"
                }
                @Suppress("UNCHECKED_CAST")
                val low = op.attrs["low"] as List<Int>
                require(low.size == r) { "DxirInterpreter: SLICE_AT `low` size ${low.size} != rank $r" }
                for (i in 0 until r) {
                    require(low[i] >= 0 && low[i] + tDims[i] <= vDims[i]) {
                        "DxirInterpreter: SLICE_AT axis $i: low ${low[i]} + template ${tDims[i]} exceeds value ${vDims[i]}"
                    }
                }
                val inStrides = IntArray(r)
                run { var s = 1; for (i in r - 1 downTo 0) { inStrides[i] = s; s *= vDims[i] } }
                val outStrides = IntArray(r)
                run { var s = 1; for (i in r - 1 downTo 0) { outStrides[i] = s; s *= tDims[i] } }
                val out = FloatArray(sizeOf(op.type))
                for (flat in out.indices) {
                    var rem = flat
                    var src = 0
                    for (k in 0 until r) {
                        val coord = rem / outStrides[k]
                        rem -= coord * outStrides[k]
                        src += (coord + low[k]) * inStrides[k]
                    }
                    out[flat] = value[src]
                }
                out
            }
            // Phase A2b — SLICE_LIKE (CONCAT's adjoint): the window along `axis`
            // starts at the sum of the PRIOR templates' axis extents and runs for
            // `thisTemplate`'s, every other axis taken whole. Mirrors the CONCAT
            // arm's outer/inner block copy: `outer` whole rows before the axis,
            // `inner` contiguous elements after it, so each of the `outer` blocks
            // contributes one contiguous run.
            OpKind.SLICE_LIKE -> {
                val value = evalNode(op.operands[0], env, multiResults)
                val vDims = op.operands[0].type.dims
                val tDims = op.operands[1].type.dims
                val r = vDims.size
                require(tDims.size == r) {
                    "DxirInterpreter: SLICE_LIKE template rank ${tDims.size} != value rank $r"
                }
                val axis = (op.attrs["axis"] as? Number)?.toInt()
                    ?: error("DxirInterpreter: SLICE_LIKE missing `axis` attr")
                require(axis in 0 until r) { "DxirInterpreter: SLICE_LIKE axis $axis outside rank $r" }
                val start = op.operands.drop(2).sumOf { it.type.dims[axis] }
                val len = tDims[axis]
                require(start >= 0 && start + len <= vDims[axis]) {
                    "DxirInterpreter: SLICE_LIKE window [$start, ${start + len}) exceeds the value's " +
                        "axis-$axis extent ${vDims[axis]}"
                }
                for (i in 0 until r) {
                    require(i == axis || tDims[i] == vDims[i]) {
                        "DxirInterpreter: SLICE_LIKE non-axis $i template ${tDims[i]} != value ${vDims[i]}"
                    }
                }
                var outer = 1
                for (k in 0 until axis) outer *= vDims[k]
                var inner = 1
                for (k in axis + 1 until r) inner *= vDims[k]
                val out = FloatArray(outer * len * inner)
                var dst = 0
                for (o in 0 until outer) {
                    val src = o * (vDims[axis] * inner) + start * inner
                    value.copyInto(out, dst, src, src + len * inner)
                    dst += len * inner
                }
                out
            }
            // §0.4.404 — PAD_LIKE (SLICE_LIKE's transpose, and its VJP): place
            // operand[0] (value) into a zero tensor of operand[1]'s
            // (outTemplate, shape T = op.type) runtime shape at the window
            // along `axis` that starts at the sum of the PRIOR templates'
            // (operands[2..]) axis extents, every other axis at 0. Mirrors the
            // SLICE_LIKE arm's outer/inner block copy, inverted: each of the
            // `outer` blocks contributes one contiguous run INTO the zeroed
            // output. Templates contribute SHAPE ONLY (`.type.dims`).
            OpKind.PAD_LIKE -> {
                val value = evalNode(op.operands[0], env, multiResults)
                val vDims = op.operands[0].type.dims
                val tDims = op.operands[1].type.dims
                val r = vDims.size
                require(tDims.size == r) {
                    "DxirInterpreter: PAD_LIKE outTemplate rank ${tDims.size} != value rank $r"
                }
                val axis = (op.attrs["axis"] as? Number)?.toInt()
                    ?: error("DxirInterpreter: PAD_LIKE missing `axis` attr")
                require(axis in 0 until r) { "DxirInterpreter: PAD_LIKE axis $axis outside rank $r" }
                val start = op.operands.drop(2).sumOf { it.type.dims[axis] }
                val len = vDims[axis]
                require(start >= 0 && start + len <= tDims[axis]) {
                    "DxirInterpreter: PAD_LIKE window [$start, ${start + len}) exceeds the outTemplate's " +
                        "axis-$axis extent ${tDims[axis]}"
                }
                for (i in 0 until r) {
                    require(i == axis || tDims[i] == vDims[i]) {
                        "DxirInterpreter: PAD_LIKE non-axis $i outTemplate ${tDims[i]} != value ${vDims[i]}"
                    }
                }
                var outer = 1
                for (k in 0 until axis) outer *= tDims[k]
                var inner = 1
                for (k in axis + 1 until r) inner *= tDims[k]
                val out = FloatArray(sizeOf(op.type))
                var src = 0
                for (o in 0 until outer) {
                    val dst = o * (tDims[axis] * inner) + start * inner
                    value.copyInto(out, dst, src, src + len * inner)
                    src += len * inner
                }
                out
            }
            // §0.4.366 — MEAN (Phase A1): the SUM arm divided by the reduced
            // element count. Until now MEAN had no interpreter arm at all — it
            // was unreachable from the user surface (no UNARY_OP_MAP entry) and
            // MeanRule's adjoint never re-emits MEAN. The axis form reuses the
            // SUM projection via a recursive eval of a synthetic SUM op with
            // the same operands/attrs; divisor = product of reduced extents.
            OpKind.MEAN -> {
                val inputType = op.operands[0].type
                @Suppress("UNCHECKED_CAST")
                val reduceDims = (op.attrs["reduction_dims"] as? List<Int>) ?: emptyList()
                val summed = evalOp(
                    DxirOp(op.id, OpKind.SUM, op.operands, op.attrs, op.type),
                    env,
                    multiResults,
                )
                val n = if (reduceDims.isEmpty()) {
                    if (inputType.dims.isEmpty()) 1 else inputType.dims.fold(1) { acc, d -> acc * d }
                } else {
                    reduceDims.fold(1) { acc, d -> acc * inputType.dims[d] }
                }
                FloatArray(summed.size) { summed[it] / n }
            }
            // §0.4.460 — Phase G3a: ALL_REDUCE under single-process semantics
            // (the SPMD replicated-value view — see [AllReduceAttrs]).
            // This process models replica 0; every member of replica 0's group
            // holds the same value, so all-reduce-sum evaluates to
            // |group(0)| × value. With replica_count == 1 (absent attr or
            // [[0]]) the scale is 1 and the arm is EXACTLY identity — the case
            // certified end-to-end today; the multi-replica scale is exercised
            // only via these unit semantics until G2b/G4 put devices behind
            // the groups. Non-sum reductions refuse by name inside parse().
            OpKind.ALL_REDUCE -> {
                val parsed = AllReduceAttrs.parse(op, "DxirInterpreter")
                val value = evalNode(op.operands[0], env, multiResults)
                require(op.type.dims == op.operands[0].type.dims) {
                    "DxirInterpreter: ALL_REDUCE preserves shape; got " +
                        "input=${op.operands[0].type.dims} output=${op.type.dims}"
                }
                val n = parsed.groupSizeOfReplicaZero
                if (n == 1) value.copyOf() else FloatArray(value.size) { value[it] * n }
            }
            // §0.4.460 — Phase G3a: SHARD_CONSTRAINT is a value identity with
            // layout metadata (the emitter asserts shape preservation and
            // emits `sdy.sharding_constraint`); the metadata has no
            // host-evaluation meaning, so the arm is the exact copy.
            // ALL_GATHER / REDUCE_SCATTER under the same single-process semantics
            // ([io.tlaloc.ir.GatherScatterAttrs]): identity with one replica.
            OpKind.ALL_GATHER, OpKind.REDUCE_SCATTER -> {
                val x = evalNode(op.operands[0], env, multiResults)
                val y = io.tlaloc.ir.GatherScatterAttrs.evaluate(op, DoubleArray(x.size) { x[it].toDouble() }, "DxirInterpreter")
                FloatArray(y.size) { y[it].toFloat() }
            }
            OpKind.FP8_MATMUL -> {
                val (a, b, sa, sb) = op.operands.map { o -> evalNode(o, env, multiResults).let { v -> DoubleArray(v.size) { v[it].toDouble() } } }
                val y = io.tlaloc.ir.Fp8MatmulAttrs.evaluate(op, a, b, sa, sb, "DxirInterpreter")
                if (op.type.dtype == io.tlaloc.core.BF16) FloatArray(y.size) { io.tlaloc.core.bf16BitsToFloat(io.tlaloc.core.floatToBf16Bits(y[it].toFloat())) }
                else FloatArray(y.size) { y[it].toFloat() }
            }
            OpKind.RAGGED_DOT -> {
                val (l, r, s) = op.operands.map { evalNode(it, env, multiResults) }
                val y = io.tlaloc.ir.RaggedDotAttrs.evaluate(
                    op, DoubleArray(l.size) { l[it].toDouble() }, DoubleArray(r.size) { r[it].toDouble() },
                    IntArray(s.size) { s[it].toInt() }, "DxirInterpreter",
                )
                FloatArray(y.size) { y[it].toFloat() }
            }
            OpKind.ALL_TO_ALL, OpKind.COLLECTIVE_PERMUTE -> {
                val x = evalNode(op.operands[0], env, multiResults)
                val y = io.tlaloc.ir.CollectiveAttrs.evaluate(op, DoubleArray(x.size) { x[it].toDouble() }, "DxirInterpreter")
                FloatArray(y.size) { y[it].toFloat() }
            }
            OpKind.SHARD_CONSTRAINT ->
                evalNode(op.operands[0], env, multiResults).copyOf()
            // §0.4.448 — audit finding C: the demoted kinds refuse by name with
            // the sanctioned alternative in the message (see [demotedKindRefusal]),
            // instead of falling into the generic else below.
            OpKind.LAYERNORM, OpKind.SCALED_DOT_PRODUCT_ATTENTION ->
                error(demotedKindRefusal(op.op, "DxirInterpreter")!!)
            else -> error("DxirInterpreter: op ${op.op} not in the bridge's supported set")
        }
    }

    /**
     * Evaluate an IF op. The cond operand is evaluated against [env];
     * the chosen region's block body is then evaluated in program order, and its
     * terminator value(s) are returned. Multi-result IFs cache extra results in
     * [multiResults] keyed by `(op.id, i)` for `i > 0` so [DxirOpResult] lookups work.
     *
     * Uses the value `0f` for false and any non-zero for true, matching the
     * convention `OpKind.STEP` uses to encode booleans in `FloatArray`.
     */
    private fun evalIf(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val cond = evalNode(op.operands[0], env, multiResults)
        require(cond.size == 1) {
            "DxirInterpreter: IF op id=${op.id} predicate must be size-1 scalar; got ${cond.size}"
        }
        val takeThen = cond[0] != 0f
        val region = if (takeThen) op.regions[0] else op.regions[1]
        val block = region.blocks.single()
        for (n in block.body) evalNode(n, env, multiResults)
        val terms = block.terminator.map { evalNode(it, env, multiResults) }
        for (i in 1 until terms.size) {
            multiResults[multiResultKey(op.id, i)] = terms[i]
        }
        return terms[0]
    }

    /**
     * Evaluate a WHILE op. Iterates the cond + body regions until the
     * cond region's predicate evaluates to `0f` (false), or until [WHILE_ITERATION_CAP]
     * is exceeded (in which case [error] fires loudly so an infinite-loop test primal
     * doesn't hang the suite).
     *
     * Per-iteration env hygiene: every SSA id declared inside either region (block args
     * + body op ids + nested-region declarations) is removed from [env] at the start of
     * each iteration, so memoised values from iteration N do not leak into iteration N+1
     * and corrupt downstream evaluations. Outer-scope ids are never touched.
     *
     * Multi-result WHILE: result 0 is returned (per the [evalNode] convention); results
     * 1..N-1 are stashed in [multiResults] keyed by `(op.id, i)` for [DxirOpResult]
     * extraction.
     *
     * Single back-edge only. Multi-back-edge WHILEs (the `break` form, with `m > 1`
     * loop-exit φ arguments) are not supported.
     */
    private fun evalWhile(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val n = op.operands.size
        val condBlock = op.regions[0].blocks.single()
        val bodyBlock = op.regions[1].blocks.single()
        val condArgs = condBlock.args
        val bodyArgs = bodyBlock.args
        // Initialise loop-carried values from operands. Operand evaluation happens in
        // outer-scope env; their ids are NOT in `scratch` so we keep them across iters.
        var carried: List<FloatArray> = op.operands.map { evalNode(it, env, multiResults) }
        // Scratch ids = everything declared inside either region. Cleared each iteration.
        val scratch = HashSet<Int>().apply {
            addAll(condBlock.declaredIds())
            addAll(bodyBlock.declaredIds())
        }
        var iter = 0
        while (iter < WHILE_ITERATION_CAP) {
            // Clear stale per-iteration entries before re-binding args.
            for (id in scratch) env.remove(id)
            // Bind carried values to cond-region args, then evaluate cond body + predicate.
            for (i in 0 until n) env[condArgs[i].id] = carried[i]
            for (cn in condBlock.body) evalNode(cn, env, multiResults)
            val pred = evalNode(condBlock.terminator.single(), env, multiResults)
            require(pred.size == 1) {
                "DxirInterpreter: WHILE op id=${op.id} cond terminator must be size-1 scalar; got ${pred.size}"
            }
            if (pred[0] == 0f) break
            // Bind carried values to body-region args, evaluate body, capture new carried.
            for (i in 0 until n) env[bodyArgs[i].id] = carried[i]
            for (bn in bodyBlock.body) evalNode(bn, env, multiResults)
            carried = bodyBlock.terminator.map { evalNode(it, env, multiResults) }
            iter++
        }
        if (iter >= WHILE_ITERATION_CAP) {
            error(
                "DxirInterpreter: WHILE op id=${op.id} exceeded iteration cap of " +
                    "$WHILE_ITERATION_CAP — likely an infinite loop in a test primal",
            )
        }
        // Final clear so the WHILE's outer-scope post-loop ops don't see stale region entries.
        for (id in scratch) env.remove(id)
        // Materialise N results: result[0] returned (also lands in env via evalNode caller),
        // results[i>0] stashed for DxirOpResult lookups.
        for (i in 1 until n) {
            multiResults[multiResultKey(op.id, i)] = carried[i]
        }
        return carried[0]
    }

    /**
     * Evaluate [OpKind.MOSAIC_KERNEL] by its reference decomposition: the
     * Mosaic body is TPU machine code, and `reference` is the op's meaning on
     * every other executor. Results past the first go to [multiResults], as
     * for COARSENED.
     */
    private fun evalMosaicKernel(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val parsed = io.tlaloc.ir.MosaicKernelAttrs.parse(op, "DxirInterpreter")
        val inputs = op.operands.map { evalNode(it, env, multiResults) }
        val outputs = evalFunction(parsed.reference, inputs)
        for (i in 1 until outputs.size) {
            multiResults[multiResultKey(op.id, i)] = outputs[i]
        }
        return outputs[0]
    }

    /**
     * Evaluate [OpKind.COARSENED] by nesting [evalFunction] on the stored
     * `primal_body`. Operand values (from the outer env) map positionally to the
     * primal_body's params. Multi-result COARSENED stashes results[i > 0] in
     * [multiResults] via [multiResultKey] for downstream [DxirOpResult] lookups —
     * same convention as the multi-result IF/WHILE arms.
     */
    private fun evalCoarsened(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val primal = op.attrs["primal_body"] as? DxirFunction
            ?: error("DxirInterpreter: COARSENED op id=${op.id} missing `primal_body` attr")
        val inputs = op.operands.map { evalNode(it, env, multiResults) }
        val outputs = evalFunction(primal, inputs)
        require(outputs.size == op.types.size) {
            "DxirInterpreter: COARSENED op id=${op.id} primal_body returned ${outputs.size} values " +
                "but op.types has ${op.types.size}"
        }
        for (i in 1 until outputs.size) {
            multiResults[multiResultKey(op.id, i)] = outputs[i]
        }
        return outputs[0]
    }

    /**
     * Evaluate one CSR integer component operand
     * (colIdx or rowPtr) to an IntArray. The single-buffer FloatArray storage
     * (see the file top comment) holds integer dtypes as exact float-valued
     * integers, so `.toInt()` recovers them losslessly for any index the
     * tests or a real workload can reach.
     */
    /**
     * The PAGED_ATTENTION reference walk — vLLM's decode
     * primitive, attention over a block-table-indexed KV page pool.
     *
     * Per query row `s` with length `L = seqLens[s]`, the logical context
     * position `t ∈ [0, L)` lives in page `blockTables[b][t / blockSize]` at
     * slot `t % blockSize`; the last page is PARTIALLY FILLED whenever
     * `L % blockSize != 0`, and everything at or beyond `L` is not read at all
     * (it is stale or unallocated memory — reading it is the classic paged
     * bug, so the walk never indexes past `L`, and a partially-filled last
     * page is a first-class oracle case). `b` is `s`, or `s / rowsPerTable`
     * when consecutive rows share a table ([io.tlaloc.ir.PagedAttentionAttrs]).
     * With a `sliding_window` attr the
     * positions before `L - window` are dead too: they are scored (the walk
     * is simpler that way) but take no part in the softmax or the V sum.
     * With `ring` the table is a ring (logical block `b` at column
     * `b % maxBlocksPerSeq`) and the dead positions are not read at all: they
     * may have been written over. The live positions are visited in the same
     * order with the same arithmetic, so a ring and a full-width table naming
     * the same pages give bit-identical rows.
     *
     * Per (sequence, query head) the walk is the library's attention convention
     * with DOUBLE accumulators throughout — QKᵀ·scale, max-shifted softmax,
     * then the probability-weighted V sum — narrowed to F32 once at the
     * output. GQA: query head `h` reads kv head `h / group` (heads grouped
     * contiguously per kv head; see [io.tlaloc.ir.PagedAttentionAttrs]).
     *
     * NO adjoint and NO tangent by design — both transforms refuse this kind
     * by name (see [INFERENCE_ONLY_OP_KINDS]).
     */
    private fun evalPagedAttention(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.PagedAttentionAttrs.parse(op, "DxirInterpreter")
        val query = evalNode(op.operands[0], env, multiResults)
        val keyCache = evalNode(op.operands[1], env, multiResults)
        val valueCache = evalNode(op.operands[2], env, multiResults)
        val blockTables = evalCsrIntOperand(op, 3, "blockTables", env, multiResults)
        val seqLens = evalCsrIntOperand(op, 4, "seqLens", env, multiResults)
        // With a keep operand, position t of row s takes part iff keep[s, t / chunk] != 0.
        val keep = p.keepChunk?.let { evalCsrIntOperand(op, 5, "keep", env, multiResults) }
        val keepChunks = p.keepChunk?.let { p.maxContextLen / it } ?: 0

        val d = p.headDim
        val out = FloatArray(p.numSeqs * p.numHeads * d)
        val scores = DoubleArray(p.maxContextLen)
        val acc = DoubleArray(d)
        // With return_lse, each row's and head's log-sum-exp (-inf for a row with no position).
        val lse = if (p.returnLse) FloatArray(p.numSeqs * p.numHeads) { Float.NEGATIVE_INFINITY } else null
        if (lse != null) multiResults[multiResultKey(op.id, 1)] = lse

        if (p.ring) return evalRingPagedAttention(p, query, keyCache, valueCache, blockTables, seqLens)
        for (s in 0 until p.numSeqs) {
            val len = seqLens[s]
            require(len >= 0 && len <= p.maxContextLen) {
                "DxirInterpreter: PAGED_ATTENTION seqLens[$s] = $len is outside " +
                    "[0, maxBlocksPerSeq * blockSize = ${p.maxContextLen}]"
            }
            if (len == 0) continue // an empty sequence contributes nothing; its output stays zero
            // Rows that share a block table (a prefill chunk) read the same pages.
            val table = p.tableOf(s)
            val pagesUsed = (len + p.blockSize - 1) / p.blockSize
            for (h in 0 until p.numHeads) {
                val kv = h / p.group
                val qOff = (s * p.numHeads + h) * d
                // 1. scores[t] = scale · <Q[s,h,:], K[page(t), slot(t), kv, :]>
                var maxScore = Double.NEGATIVE_INFINITY
                for (page in 0 until pagesUsed) {
                    val blockId = blockTables[table * p.maxBlocksPerSeq + page]
                    require(blockId in 0 until p.numBlocks) {
                        "DxirInterpreter: PAGED_ATTENTION blockTables[$table][$page] = $blockId is " +
                            "outside [0, numBlocks = ${p.numBlocks}) — a block table must name " +
                            "allocated pages for every slot it covers"
                    }
                    val base = page * p.blockSize
                    val slots = minOf(p.blockSize, len - base)
                    for (slot in 0 until slots) {
                        val kOff = ((blockId * p.blockSize + slot) * p.numKvHeads + kv) * d
                        var dot = 0.0
                        for (j in 0 until d) dot += query[qOff + j].toDouble() * keyCache[kOff + j]
                        val sc = dot * p.scale
                        scores[base + slot] = sc
                        if (sc > maxScore) maxScore = sc
                    }
                }
                // 2. max-shifted softmax over the LIVE context only: with a
                // sliding window, the positions before firstLive(len) are dead,
                // and with a keep operand the positions it drops.
                val first = p.firstLive(len)
                fun kept(t: Int): Boolean {
                    if (keep == null) return true
                    val c = t / p.keepChunk!!
                    return if (p.keepBitpacked) {
                        val words = keepChunks / 32
                        ((keep[s * words + (c ushr 5)] ushr (c and 31)) and 1) != 0
                    } else {
                        keep[s * keepChunks + c] != 0
                    }
                }
                if (first > 0 || keep != null) {
                    maxScore = Double.NEGATIVE_INFINITY
                    for (t in first until len) if (kept(t) && scores[t] > maxScore) maxScore = scores[t]
                }
                var denom = 0.0
                for (t in first until len) {
                    if (!kept(t)) continue
                    val e = kotlin.math.exp(scores[t] - maxScore)
                    scores[t] = e
                    denom += e
                }
                if (lse != null) lse[s * p.numHeads + h] = (maxScore + kotlin.math.ln(denom)).toFloat()
                // 3. out[s,h,:] = Σ_t p[t] · V[page(t), slot(t), kv, :]
                acc.fill(0.0)
                for (page in 0 until pagesUsed) {
                    val blockId = blockTables[table * p.maxBlocksPerSeq + page]
                    val base = page * p.blockSize
                    val slots = minOf(p.blockSize, len - base)
                    for (slot in 0 until slots) {
                        if (base + slot < first || !kept(base + slot)) continue
                        val w = scores[base + slot] / denom
                        val vOff = ((blockId * p.blockSize + slot) * p.numKvHeads + kv) * d
                        for (j in 0 until d) acc[j] += w * valueCache[vOff + j]
                    }
                }
                for (j in 0 until d) out[qOff + j] = acc[j].toFloat()
            }
        }
        return out
    }

    /**
     * [evalPagedAttention] over a ring table: only the live positions
     * `[firstLive(len), len)` are read, each from column
     * `(t / blockSize) % maxBlocksPerSeq`. The max, the exponentials, the
     * denominator and the V sum are taken over the live positions in
     * ascending order, as the full-width walk takes them.
     */
    private fun evalRingPagedAttention(
        p: io.tlaloc.ir.PagedAttentionAttrs.Parsed,
        query: FloatArray,
        keyCache: FloatArray,
        valueCache: FloatArray,
        blockTables: IntArray,
        seqLens: IntArray,
    ): FloatArray {
        val d = p.headDim
        val out = FloatArray(p.numSeqs * p.numHeads * d)
        val window = p.slidingWindow!!
        val scores = DoubleArray(window)
        val acc = DoubleArray(d)
        for (s in 0 until p.numSeqs) {
            val len = seqLens[s]
            require(len >= 0) { "DxirInterpreter: PAGED_ATTENTION seqLens[$s] = $len is negative" }
            if (len == 0) continue
            val table = p.tableOf(s)
            val first = p.firstLive(len)
            fun slotOf(t: Int): Int {
                val col = p.columnOf(t / p.blockSize)
                val blockId = blockTables[table * p.maxBlocksPerSeq + col]
                require(blockId in 0 until p.numBlocks) {
                    "DxirInterpreter: PAGED_ATTENTION blockTables[$table][$col] = $blockId is " +
                        "outside [0, numBlocks = ${p.numBlocks}) — a block table must name " +
                        "allocated pages for every slot it covers"
                }
                return blockId * p.blockSize + t % p.blockSize
            }
            for (h in 0 until p.numHeads) {
                val kv = h / p.group
                val qOff = (s * p.numHeads + h) * d
                var maxScore = Double.NEGATIVE_INFINITY
                for (t in first until len) {
                    val kOff = (slotOf(t) * p.numKvHeads + kv) * d
                    var dot = 0.0
                    for (j in 0 until d) dot += query[qOff + j].toDouble() * keyCache[kOff + j]
                    val sc = dot * p.scale
                    scores[t - first] = sc
                    if (sc > maxScore) maxScore = sc
                }
                var denom = 0.0
                for (t in first until len) {
                    val e = kotlin.math.exp(scores[t - first] - maxScore)
                    scores[t - first] = e
                    denom += e
                }
                acc.fill(0.0)
                for (t in first until len) {
                    val w = scores[t - first] / denom
                    val vOff = (slotOf(t) * p.numKvHeads + kv) * d
                    for (j in 0 until d) acc[j] += w * valueCache[vOff + j]
                }
                for (j in 0 until d) out[qOff + j] = acc[j].toFloat()
            }
        }
        return out
    }

    /**
     * The KV_CACHE_WRITE reference walk — vLLM's decode
     * deposit, the step that fills the pool [evalPagedAttention] then reads.
     *
     * FUNCTIONAL: the pool is COPIED and the copy is written, because the
     * IR has value semantics and an aliasing op would be a new memory
     * model for every pass to respect. (In deployment XLA's buffer donation
     * can make the copy disappear; here correctness is the only concern and a
     * copy is exactly right.)
     *
     * The pool's row-major flattening is
     * `[numBlocks*blockSize, numKvHeads, headDim]`, and `slotMapping[i]` is
     * already the flat slot — so a token's destination is a single contiguous
     * `slotStride`-element run, and the write is one [FloatArray.copyInto] per
     * token. No index arithmetic on block/offset appears anywhere: that IS the
     * flat-slot convention's payoff (see [io.tlaloc.ir.KvCacheWriteAttrs]).
     *
     * Two refusals, both loud, both about things the GPU would do differently:
     * an out-of-range slot (a genuine allocator bug — StableHLO's scatter would
     * silently DROP it, which is the right behaviour for padding and the wrong
     * one for a bug, so the distinction is drawn here by the SIGN), and a
     * REPEATED live slot (StableHLO leaves duplicate-index scatter with a
     * non-commutative update computation implementation-defined, so "last token
     * wins" would be a promise only the interpreter keeps).
     */
    private fun evalKvCacheWrite(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.KvCacheWriteAttrs.parse(op, "DxirInterpreter")
        val cache = evalNode(op.operands[0], env, multiResults)
        val newKv = evalNode(op.operands[1], env, multiResults).let { a ->
            // An f8e4m3fn cache stores each value clamped and rounded.
            if (op.operands[0].type.dtype == io.tlaloc.core.F8E4M3FN && op.operands[1].type.dtype != io.tlaloc.core.F8E4M3FN) {
                a.map { io.tlaloc.core.saturateToF8e4m3fn(it) }.toFloatArray()
            } else {
                a
            }
        }
        val slotMapping = evalCsrIntOperand(op, 2, "slotMapping", env, multiResults)

        val out = cache.copyOf()
        val stride = p.slotStride
        val seen = HashSet<Int>()
        for (i in 0 until p.numTokens) {
            val slot = slotMapping[i]
            // A NEGATIVE slot is vLLM's padding marker: this lane of the
            // bucketed batch is not a real token. Skip it — no write, no error.
            if (slot < 0) continue
            require(slot < p.numSlots) {
                "DxirInterpreter: KV_CACHE_WRITE token $i names slot $slot but the pool holds " +
                    "${p.numSlots} slots (${p.numBlocks} blocks × ${p.blockSize}) — a slot past " +
                    "the pool is an allocator bug, not padding (padding is NEGATIVE)"
            }
            require(seen.add(slot)) {
                "DxirInterpreter: KV_CACHE_WRITE slot $slot is written by more than one token " +
                    "(token $i repeats it) — the non-negative slots must be DISTINCT: StableHLO " +
                    "leaves a duplicate-index scatter with a replace body implementation-defined, " +
                    "so a 'last one wins' rule would hold here and nowhere else"
            }
            newKv.copyInto(out, slot * stride, i * stride, (i + 1) * stride)
        }
        return out
    }

    /** [OpKind.NVFP4_EMBEDDING] through [io.tlaloc.ir.Nvfp4EmbeddingAttrs.reference]. */
    private fun evalNvfp4Embedding(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.Nvfp4EmbeddingAttrs.parse(op, "DxirInterpreter")
        fun f(i: Int) = evalNode(op.operands[i], env, multiResults).let { a -> FloatArray(a.size) { a[it].toFloat() } }
        val rows = io.tlaloc.ir.Nvfp4EmbeddingAttrs.reference(p, f(0), f(1), f(2)[0], evalCsrIntOperand(op, 3, "ids", env, multiResults))
        return FloatArray(rows.size) { rows[it] }
    }

    /** [OpKind.NVFP4_MATMUL] through [io.tlaloc.ir.Nvfp4MatmulAttrs.reference]. */
    private fun evalNvfp4Matmul(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.Nvfp4MatmulAttrs.parse(op, "DxirInterpreter")
        fun f(i: Int): FloatArray = evalNode(op.operands[i], env, multiResults)
        val y = if (io.tlaloc.ir.Nvfp4MatmulAttrs.actFp4(op)) {
            io.tlaloc.ir.Nvfp4MatmulAttrs.referenceActFp4(p, f(0), f(1), f(2), f(3))
        } else {
            io.tlaloc.ir.Nvfp4MatmulAttrs.reference(p, f(0), f(1), f(2), f(3))
        }
        return FloatArray(y.size) { y[it].toFloat() }
    }

    /** [OpKind.MOE_EXPERTS] through [MoeWalk.experts]; bf16 weights round the down projection's input. */
    private fun evalMoeExperts(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.MoeExpertsAttrs.parse(op, "DxirInterpreter")
        if (p.nvfp4) {
            val f = { i: Int -> evalNode(op.operands[i], env, multiResults).let { a -> FloatArray(a.size) { a[it].toFloat() } } }
            val bf = { v: Double -> io.tlaloc.core.bf16BitsToFloat(io.tlaloc.core.floatToBf16Bits(v.toFloat())).toDouble() }
            val x = f(0).let { a -> DoubleArray(a.size) { if (p.actFp4) a[it].toDouble() else bf(a[it].toDouble()) } }
            val logits = f(1).let { a -> DoubleArray(a.size) { a[it].toDouble() } }
            val gu = io.tlaloc.ir.Nvfp4MatmulAttrs.dequantize(f(2), f(3), f(4), p.experts, 2 * p.intermediate, p.hidden)
            val dn = io.tlaloc.ir.Nvfp4MatmulAttrs.dequantize(f(5), f(6), f(7), p.experts, p.hidden, p.intermediate)
            val bias = if (p.sigmoidBias) f(op.operands.size - 1).let { a -> DoubleArray(a.size) { a[it].toDouble() } } else null
            val sgu = if (p.sharedExpert) io.tlaloc.ir.Nvfp4MatmulAttrs.dequantize(f(8), f(9), f(10), 1, 2 * p.intermediate, p.hidden) else null
            val sdn = if (p.sharedExpert) io.tlaloc.ir.Nvfp4MatmulAttrs.dequantize(f(11), f(12), f(13), 1, p.hidden, p.intermediate) else null
            val sw = if (p.sharedExpert) f(14).let { a -> DoubleArray(a.size) { a[it].toDouble() } } else null
            val y = MoeWalk.experts(p, x, logits, gu, dn, { it.toFloat().toDouble() }, bf, routerBias = bias, sharedGateUp = sgu, sharedDown = sdn, sharedWeight = sw)
            return y.let { a -> FloatArray(a.size) { a[it].toFloat() } }
        }
        fun d(i: Int): DoubleArray = evalNode(op.operands[i], env, multiResults).let { a -> DoubleArray(a.size) { a[it].toDouble() } }
        val bf16 = op.operands[0].type.dtype == io.tlaloc.core.BF16
        val round: (Double) -> Double = { it.toFloat().toDouble() }
        val q = p.quantized
        val y = MoeWalk.experts(
            p, d(0), d(1), d(2), d(io.tlaloc.ir.MoeExpertsAttrs.downIndex(p)), round,
            if (bf16) { v -> io.tlaloc.core.bf16BitsToFloat(io.tlaloc.core.floatToBf16Bits(v.toFloat())).toDouble() } else round,
            if (q) d(3) else null,
            if (q) d(5) else null,
            if (p.sigmoidBias || p.logitBias) d(op.operands.size - 1 - if (p.expertParallel) 1 else 0) else null,
            // Expert parallel: the offset, the last operand.
            expertOffset = if (p.expertParallel) d(op.operands.size - 1)[0].toInt() else 0,
            squaredReluClamp = p.squaredReluClamp,
            logitBias = p.logitBias,
        )
        return y.let { a -> FloatArray(a.size) { a[it].toFloat() } }
    }

    /** [OpKind.NGRAM_HASH] through [io.tlaloc.ir.NgramHashAttrs.reference]: exact for ids below 2^24 (the value domain's integers). */
    private fun evalNgramHash(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.NgramHashAttrs.parse(op, "DxirInterpreter")
        val ids = io.tlaloc.ir.NgramHashAttrs.reference(p, evalCsrIntOperand(op, 0, "tokens", env, multiResults))
        return FloatArray(ids.size) { ids[it].toFloat() }
    }

    /** [OpKind.SAMPLE_TOKENS] through [io.tlaloc.ir.SampleTokensAttrs.reference]. */
    private fun evalSampleTokens(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.SampleTokensAttrs.parse(op, "DxirInterpreter")
        fun f(i: Int) = evalNode(op.operands[i], env, multiResults).let { a -> FloatArray(a.size) { a[it].toFloat() } }
        fun n(i: Int, what: String) = evalCsrIntOperand(op, i, what, env, multiResults)
        val t = io.tlaloc.ir.SampleTokensAttrs.reference(
            p, f(0), n(1, "draft"), f(2), f(3), n(4, "topK"), n(5, "seed"), n(6, "position"),
        )
        return FloatArray(t.size) { t[it].toFloat() }
    }

    /** [OpKind.INDEXER_TOPK] through [io.tlaloc.ir.IndexerTopkAttrs.reference]. */
    private fun evalIndexerTopk(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.IndexerTopkAttrs.parse(op, "DxirInterpreter")
        fun f(i: Int) = evalNode(op.operands[i], env, multiResults).let { a -> FloatArray(a.size) { a[it].toFloat() } }
        val keep = io.tlaloc.ir.IndexerTopkAttrs.reference(
            p, f(0), f(1),
            evalCsrIntOperand(op, 2, "blockTables", env, multiResults),
            evalCsrIntOperand(op, 3, "seqLens", env, multiResults),
            if (p.hasWeights) f(4) else null,
        )
        return FloatArray(keep.size) { keep[it].toFloat() }
    }

    private fun evalGatedResidualPrep(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.GatedResidualPrepAttrs.parse(op, "DxirInterpreter")
        fun f(i: Int) = evalNode(op.operands[i], env, multiResults)
        val outs = io.tlaloc.ir.GatedResidualPrepAttrs.reference(
            p, f(0), f(1), f(2),
            if (p.fuseInject) f(3) else null,
            if (p.fuseInject) f(4) else null,
            if (p.scalePrev) f(5) else null,
            if (p.scalePrev) f(6) else null,
        )
        for (i in 1 until outs.size) multiResults[multiResultKey(op.id, i)] = outs[i]
        return outs[0]
    }

    private fun evalGatedResidualMix(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.GatedResidualMixAttrs.parse(op, "DxirInterpreter")
        fun f(i: Int) = evalNode(op.operands[i], env, multiResults)
        val outs = io.tlaloc.ir.GatedResidualMixAttrs.referenceMulti(
            p, f(0), f(1), f(2), f(3),
            if (p.unscaled) null else f(4),
            if (p.unscaled) null else f(5),
        )
        for (i in 1 until outs.size) multiResults[multiResultKey(op.id, i)] = outs[i]
        return outs[0]
    }

    private fun evalGdnPrep(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.GdnPrepAttrs.parse(op, "DxirInterpreter")
        fun f(i: Int) = evalNode(op.operands[i], env, multiResults)
        val outs = io.tlaloc.ir.GdnPrepAttrs.reference(
            p, f(0), f(1), f(2), f(3), f(4),
            evalCsrIntOperand(op, 5, "slots", env, multiResults),
            evalCsrIntOperand(op, 6, "positions", env, multiResults),
            if (p.committed) evalCsrIntOperand(op, 7, "commit", env, multiResults) else null,
            if (p.committed) f(8) else null,
        )
        for (i in 1 until outs.size) multiResults[multiResultKey(op.id, i)] = outs[i]
        return outs[0]
    }

    private fun evalGdnOutNormFp8(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.GdnOutNormFp8Attrs.parse(op, "DxirInterpreter")
        fun f(i: Int) = evalNode(op.operands[i], env, multiResults)
        val outs = io.tlaloc.ir.GdnOutNormFp8Attrs.reference(
            p, f(0), f(1), if (p.doNorm) f(2) else null,
        )
        for (i in 1 until outs.size) multiResults[multiResultKey(op.id, i)] = outs[i]
        return outs[0]
    }

    /** [OpKind.CAUSAL_CONV1D] through [LinearStateWalk.causalConv1d]; the new pool is result 1. */
    private fun evalCausalConv1d(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.CausalConv1dAttrs.parse(op, "DxirInterpreter")
        fun d(i: Int): DoubleArray = evalNode(op.operands[i], env, multiResults).let { a -> DoubleArray(a.size) { a[it].toDouble() } }
        val (y, state) = if (p.commit != null) {
            val (yy, st, rec) = LinearStateWalk.causalConv1dCommitted(
                p, d(0), d(1), d(2),
                evalCsrIntOperand(op, 3, "tokenSlots", env, multiResults),
                evalCsrIntOperand(op, 4, "positions", env, multiResults),
                evalCsrIntOperand(op, 5, "commit", env, multiResults),
                d(6),
                { it.toFloat().toDouble() },
            )
            multiResults[multiResultKey(op.id, 2)] = FloatArray(rec.size) { rec[it].toFloat() }
            yy to st
        } else {
            LinearStateWalk.causalConv1d(
                p, d(0), d(1), d(2),
                evalCsrIntOperand(op, 3, "tokenSlots", env, multiResults),
                evalCsrIntOperand(op, 4, "positions", env, multiResults),
                { it.toFloat().toDouble() },
                if (p.perTokenWrites) evalCsrIntOperand(op, 5, "writeSlots", env, multiResults) else null,
            )
        }
        multiResults[multiResultKey(op.id, 1)] = state.let { a -> FloatArray(a.size) { a[it].toFloat() } }
        return y.let { a -> FloatArray(a.size) { a[it].toFloat() } }
    }

    /** [OpKind.ARGMAX] along its `axis` attribute: the first index of the largest value, as the emitted form. */
    private fun evalArgmax(op: DxirOp, x: FloatArray): IntArray {
        val dims = op.operands[0].type.dims
        val axis = ((op.attrs["axis"] as? Number)?.toInt() ?: (dims.size - 1)).let { if (it < 0) it + dims.size else it }
        val n = dims[axis]
        val inner = dims.drop(axis + 1).fold(1) { a, b -> a * b }
        val outer = dims.take(axis).fold(1) { a, b -> a * b }
        return IntArray(outer * inner) { o ->
            val base = (o / inner) * n * inner + o % inner
            var best = 0
            for (i in 1 until n) if (x[base + i * inner] > x[base + best * inner]) best = i
            best
        }
    }

    /** [OpKind.GATED_DELTA_RULE] through [LinearStateWalk.gatedDeltaRule]; the new pool is result 1. */
    private fun evalGatedDeltaRule(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.GatedDeltaRuleAttrs.parse(op, "DxirInterpreter")
        fun d(i: Int): DoubleArray = evalNode(op.operands[i], env, multiResults).let { a -> DoubleArray(a.size) { a[it].toDouble() } }
        val (out, state) = if (p.commit != null) {
            val (o, st, rec) = LinearStateWalk.gatedDeltaRuleCommitted(
                p, d(0), d(1), d(2), d(3), d(4), d(5),
                evalCsrIntOperand(op, 6, "tokenSlots", env, multiResults),
                evalCsrIntOperand(op, 7, "positions", env, multiResults),
                evalCsrIntOperand(op, 8, "commit", env, multiResults),
                d(9),
                { it.toFloat().toDouble() },
            )
            multiResults[multiResultKey(op.id, 2)] = FloatArray(rec.size) { rec[it].toFloat() }
            o to st
        } else {
            LinearStateWalk.gatedDeltaRule(
                p, d(0), d(1), d(2), d(3), d(4), d(5),
                evalCsrIntOperand(op, 6, "tokenSlots", env, multiResults),
                evalCsrIntOperand(op, 7, "positions", env, multiResults),
                { it.toFloat().toDouble() },
                if (p.perTokenWrites) evalCsrIntOperand(op, 8, "writeSlots", env, multiResults) else null,
            )
        }
        // A bf16 pool holds each written state rounded to bf16 (the slots not
        // written are bf16 already, so rounding all of it changes only those).
        val bf16 = op.types[1].dtype == io.tlaloc.core.BF16
        multiResults[multiResultKey(op.id, 1)] = state.let { a ->
            FloatArray(a.size) { if (bf16) bf16BitsToFloat(floatToBf16Bits(a[it].toFloat())) else a[it].toFloat() }
        }
        return out.let { a -> FloatArray(a.size) { a[it].toFloat() } }
    }

    /**
     * The DEQUANTIZE_KV reference walk, and it is
     * deliberately NOT a re-derivation — it delegates the arithmetic to
     * [io.tlaloc.ir.inference.KvQuantPool.dequantize], the same host codec a
     * loader uses to BUILD a quantized pool. One formula, two callers: if the
     * in-graph op and the pool builder ever disagreed, a decode step would
     * read a pool through a different scale than the one it was written with,
     * and nothing downstream would look wrong — just slightly off. The codec's
     * loud code-range check (an out-of-range code cannot come from this
     * contract) comes along with it.
     *
     * NO adjoint and NO tangent by design — both transforms refuse this kind
     * by name (see [INFERENCE_ONLY_OP_KINDS]).
     */
    private fun evalDequantizeKv(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val p = io.tlaloc.ir.DequantizeKvAttrs.parse(op, "DxirInterpreter")
        val codes = evalCsrIntOperand(op, 0, "codes", env, multiResults)
        val scales = evalNode(op.operands[1], env, multiResults)
        return io.tlaloc.ir.inference.KvQuantPool.dequantize(
            codes = codes,
            scales = scales,
            numKvHeads = p.numKvHeads,
            headDim = p.headDim,
            config = p.config,
        )
    }

    private fun evalCsrIntOperand(
        op: DxirOp,
        index: Int,
        name: String,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): IntArray {
        val t = op.operands[index].type
        require(t.dtype == io.tlaloc.core.I32 || t.dtype == io.tlaloc.core.I64) {
            "DxirInterpreter: ${op.op} $name operand must be integer, got ${t.dtype}"
        }
        val raw = evalNode(op.operands[index], env, multiResults)
        return IntArray(raw.size) { raw[it].toInt() }
    }

    /**
     * Loud validation of a CSR component triple's
     * invariant: the `SparseTensor` constructor's checks minus the
     * strictly-increasing-columns one (the SpMM/SDDMM walks are
     * order-independent in the math; canonical inputs — the only kind
     * `SparseTensor` produces — additionally get bit-for-bit
     * parity with `SparseTensor.matmul`, whose contraction order is the
     * canonical one). A sparse op that trusts its own index arrays without
     * checking them reads out of bounds silently, so nothing here is skipped.
     */
    private fun validateCsrComponents(
        opName: String,
        nnz: Int,
        colIdx: IntArray,
        rowPtr: IntArray,
        colBound: Int,
    ) {
        require(rowPtr.isNotEmpty()) { "DxirInterpreter: $opName rowPtr must have N+1 ≥ 1 entries" }
        require(colIdx.size == nnz) {
            "DxirInterpreter: $opName values (${nnz}) and colIdx (${colIdx.size}) must be parallel"
        }
        require(rowPtr[0] == 0) { "DxirInterpreter: $opName rowPtr[0] must be 0, got ${rowPtr[0]}" }
        require(rowPtr[rowPtr.size - 1] == nnz) {
            "DxirInterpreter: $opName rowPtr[${rowPtr.size - 1}] must equal nnz=$nnz, " +
                "got ${rowPtr[rowPtr.size - 1]}"
        }
        for (i in 1 until rowPtr.size) {
            require(rowPtr[i] >= rowPtr[i - 1]) {
                "DxirInterpreter: $opName rowPtr must be monotone non-decreasing: " +
                    "rowPtr[${i - 1}]=${rowPtr[i - 1]} > rowPtr[$i]=${rowPtr[i]}"
            }
        }
        for (k in 0 until nnz) {
            require(colIdx[k] in 0 until colBound) {
                "DxirInterpreter: $opName colIdx[$k]=${colIdx[k]} out of range [0, $colBound)"
            }
        }
    }

    /**
     * Rank-N stride-based transpose. Handles any valid permutation of any rank
     * (for example MatmulRule's `[1, 0]` swap and batched `[0, 2, 1]`-style
     * permutations).
     *
     * Algorithm: the output element at multi-index (i_0, …, i_{N-1}) corresponds
     * to the input element at multi-index (j_0, …, j_{N-1}) where
     * `j[perm[k]] = i_k`. Equivalently, walking the output in row-major order,
     * the input flat offset accumulates `i_k * inputStrides[perm[k]]` per output
     * axis `k`.
     *
     * Separate from the TRANSPOSE arm so [evalConvAdjoint] can run the
     * batch↔feature swap its kernel gradient needs without materialising
     * throwaway TRANSPOSE nodes.
     */
    /**
     * A rank-2 MATMUL with explicit `lhs_contracting_dims` /
     * `rhs_contracting_dims` (one axis each, no batching axes): the
     * `stablehlo.dot_general` the emitter writes for it. `[1] x [1]` is
     * `A @ B^T` without a transpose of `B` (a tied head against the embedding
     * table). The sum runs over the contracted axis in ascending order and
     * skips zero lhs terms, as the canonical MATMUL does, so `A @ B^T` here
     * gives the same bits as the canonical MATMUL of `A` and a transposed copy
     * of `B`.
     */
    private fun evalMatmulContracting(op: DxirOp, a: FloatArray, b: FloatArray): FloatArray {
        val aType = op.operands[0].type
        val bType = op.operands[1].type
        fun dims(key: String): List<Int> =
            (op.attrs[key] as? List<*>)?.map { (it as Number).toInt() }
                ?: error("DxirInterpreter: MATMUL with explicit contracting dims is missing '$key'")
        val lc = dims("lhs_contracting_dims")
        val rc = dims("rhs_contracting_dims")
        require(aType.rank == 2 && bType.rank == 2 && lc.size == 1 && rc.size == 1 &&
            lc[0] in 0..1 && rc[0] in 0..1 &&
            "lhs_batching_dims" !in op.attrs && "rhs_batching_dims" !in op.attrs
        ) {
            "DxirInterpreter: MATMUL with explicit dims is evaluated for rank-2 operands with one " +
                "contracting axis each and no batching axes; got ${aType.dims} x ${bType.dims}, " +
                "contracting $lc x $rc"
        }
        val m = aType.dims[1 - lc[0]]
        val k = aType.dims[lc[0]]
        val n = bType.dims[1 - rc[0]]
        require(bType.dims[rc[0]] == k) {
            "DxirInterpreter: MATMUL contracts ${aType.dims} axis ${lc[0]} ($k) with ${bType.dims} " +
                "axis ${rc[0]} (${bType.dims[rc[0]]})"
        }
        val out = FloatArray(m * n)
        for (i in 0 until m) {
            for (p in 0 until k) {
                val aip = if (lc[0] == 1) a[i * k + p] else a[p * m + i]
                if (aip == 0f) continue
                val rowOff = i * n
                if (rc[0] == 0) {
                    val bOff = p * n
                    for (j in 0 until n) out[rowOff + j] += aip * b[bOff + j]
                } else {
                    for (j in 0 until n) out[rowOff + j] += aip * b[j * k + p]
                }
            }
        }
        return out
    }

    private fun widen(a: FloatArray): DoubleArray = DoubleArray(a.size) { a[it].toDouble() }

    private fun DoubleArray.narrow(): FloatArray = FloatArray(size) { this[it].toFloat() }

    /** The number of matrices along [t]'s leading (batch) axes: 1 for a rank-2 operand. */
    private fun matricesOf(t: DxirType): Int = t.dims.dropLast(2).fold(1) { x, y -> x * y }

    private fun linalgBatchedSquareDim(t: DxirType, what: String): Int {
        val r = t.rank
        require(r >= 2 && t.dims[r - 1] == t.dims[r - 2] && t.dims.all { it >= 0 }) {
            "DxirInterpreter: $what needs square matrices (rank 2, or leading batch axes) with known dims; got ${t.dims}"
        }
        return t.dims[r - 1]
    }

    /**
     * [kernel] applied to each matrix of [a] (matrices of [aSize] elements along its
     * leading axes) with the matching matrices of [others] (array to matrix size), the
     * results concatenated. One matrix: one call with the arrays as they are.
     */
    private fun perMatrix(
        a: FloatArray,
        aSize: Int,
        matrices: Int,
        others: List<Pair<FloatArray, Int>>,
        kernel: (FloatArray, List<FloatArray>) -> FloatArray,
    ): FloatArray {
        if (a.size == aSize && matrices == 1) return kernel(a, others.map { it.first })
        val count = matrices
        val parts = (0 until count).map { i ->
            kernel(
                a.copyOfRange(i * aSize, (i + 1) * aSize),
                others.map { (x, n) -> x.copyOfRange(i * n, (i + 1) * n) },
            )
        }
        val out = FloatArray(parts.sumOf { it.size })
        var at = 0
        for (part in parts) { part.copyInto(out, at); at += part.size }
        return out
    }

    private fun linalgSquareDim(t: DxirType, what: String): Int {
        require(t.rank == 2 && t.dims[0] == t.dims[1] && t.dims[0] >= 0) {
            "DxirInterpreter: $what needs a square rank-2 operand with known dims; got ${t.dims}"
        }
        return t.dims[0]
    }

    private fun linalgBoolAttr(op: DxirOp, name: String): Boolean =
        op.attrs[name] as? Boolean ?: error("DxirInterpreter: ${op.op} is missing Boolean attr '$name'")

    private fun linalgScaleAttr(op: DxirOp, name: String): Double =
        (op.attrs[name] as? Number)?.toDouble() ?: error("DxirInterpreter: ${op.op} is missing numeric attr '$name'")

    private fun evalTranspose(inputType: DxirType, perm: List<Int>, a: FloatArray): FloatArray {
        val rank = inputType.rank
        require(perm.size == rank) {
            "DxirInterpreter: TRANSPOSE permutation length ${perm.size} ≠ rank $rank"
        }
        require(perm.toSet() == (0 until rank).toSet()) {
            "DxirInterpreter: TRANSPOSE permutation $perm must be a permutation of [0..${rank - 1}]"
        }
        val totalSize = if (rank == 0) 1 else inputType.dims.reduce(Int::times)
        require(a.size == totalSize) {
            "DxirInterpreter: TRANSPOSE input size ${a.size} does not match shape ${inputType.dims}"
        }
        if (rank <= 1) {
            // Rank-0 / rank-1 transpose is the identity (only valid permutation
            // is `[0]` for rank-1, `[]` for rank-0). Return a copy to preserve
            // the "fresh array per node" invariant.
            return a.copyOf()
        }
        val outputDims = perm.map { inputType.dims[it] }
        // Row-major strides for input and output. `inputStrides[a]` is the
        // flat offset increment per unit step along input axis `a`.
        val inputStrides = IntArray(rank)
        inputStrides[rank - 1] = 1
        for (i in rank - 2 downTo 0) inputStrides[i] = inputStrides[i + 1] * inputType.dims[i + 1]
        val outputStrides = IntArray(rank)
        outputStrides[rank - 1] = 1
        for (i in rank - 2 downTo 0) outputStrides[i] = outputStrides[i + 1] * outputDims[i + 1]
        return FloatArray(totalSize) { outFlat ->
            var rem = outFlat
            var inFlat = 0
            for (k in 0 until rank) {
                val idxK = rem / outputStrides[k]
                rem -= idxK * outputStrides[k]
                inFlat += idxK * inputStrides[perm[k]]
            }
            a[inFlat]
        }
    }

    /**
     * Rank-N stride-based axis flip (REVERSE). The output element at
     * multi-index (i_0, …, i_{N-1}) reads the input at (j_0, …, j_{N-1}) where
     * `j_k = dims[k] − 1 − i_k` on flipped axes and `j_k = i_k` elsewhere.
     * Shape-preserving, so input and output strides coincide; walking the
     * output in row-major order, the flat input offset accumulates
     * `j_k * strides[k]` per axis — the [evalTranspose] walk with an index
     * inversion instead of an axis permutation.
     */
    private fun evalReverse(inputType: DxirType, axes: List<Int>, a: FloatArray): FloatArray {
        val rank = inputType.rank
        require(axes.isNotEmpty()) { "DxirInterpreter: REVERSE requires at least one axis" }
        require(axes.toSet().size == axes.size) { "DxirInterpreter: REVERSE axes $axes must be distinct" }
        for (ax in axes) {
            require(ax in 0 until rank) {
                "DxirInterpreter: REVERSE axis $ax out of range for rank $rank"
            }
        }
        val totalSize = if (rank == 0) 1 else inputType.dims.reduce(Int::times)
        require(a.size == totalSize) {
            "DxirInterpreter: REVERSE input size ${a.size} does not match shape ${inputType.dims}"
        }
        val flipped = BooleanArray(rank).also { for (ax in axes) it[ax] = true }
        val strides = IntArray(rank)
        if (rank > 0) {
            strides[rank - 1] = 1
            for (i in rank - 2 downTo 0) strides[i] = strides[i + 1] * inputType.dims[i + 1]
        }
        return FloatArray(totalSize) { outFlat ->
            var rem = outFlat
            var inFlat = 0
            for (k in 0 until rank) {
                val idxK = rem / strides[k]
                rem -= idxK * strides[k]
                val srcK = if (flipped[k]) inputType.dims[k] - 1 - idxK else idxK
                inFlat += srcK * strides[k]
            }
            a[inFlat]
        }
    }

    /**
     * General 2-D convolution matching `stablehlo.convolution`
     * semantics for the layouts [StablehloEmitter] fixes: lhs NCHW
     * `[b, f, 0, 1]`, kernel OIHW `[o, i, 0, 1]` for [OpKind.CONV2D] /
     * IOHW `[i, o, 0, 1]` for [OpKind.CONV_TRANSPOSE2D], output NCHW.
     *
     * Honoured attrs: `window_strides` [sH, sW], `padding`
     * [[top, bottom], [left, right]] (negative values crop, as in
     * StableHLO), `lhs_dilation` (interior-dilates the input — the
     * transposed-conv mechanism), `rhs_dilation` (à-trous kernel), and
     * `window_reversal` [Bool, Bool] (spatially flips the kernel taps —
     * what the conv adjoint needs).
     *
     * `feature_group_count` (default 1) is honoured with
     * StableHLO's own layout convention: the kernel's input-feature dim
     * carries `Ci / g` and its output-feature dim the FULL `Co`
     * (divisible by g), so output channel `o` belongs to group
     * `o / (Co/g)` and contracts only that group's `Ci / g` lhs
     * channels. Depthwise (`g == Ci`, kernel `[C, 1, kh, kw]`) is the
     * special case and needs no arm of its own. `batch_group_count`
     * must still be 1 — nothing user-reachable sets it.
     *
     * Reference implementation, deliberately direct: for every output
     * element walk the kernel window, map each tap back through stride,
     * dilation, and padding to an input coordinate, and skip taps that
     * land in padding or between lhs-dilation holes.
     */
    private fun evalConv2d(op: DxirOp, lhs: FloatArray, rhs: FloatArray): FloatArray =
        conv2dCore(
            op.op, op.operands[0].type, op.operands[1].type, op.type, op.attrs, lhs, rhs,
        )

    /**
     * [evalConv2d]'s body, separated so a caller can supply the operand and
     * result types EXPLICITLY instead of reading them off a [DxirOp]. The fused conv
     * adjoints need that: they run the transposed/strided conv whose padding they have
     * just solved at runtime, and whose transposed operand types (the batch↔feature
     * swap) exist nowhere in the graph as nodes of their own.
     */
    private fun conv2dCore(
        kind: OpKind,
        lhsT: DxirType,
        rhsT: DxirType,
        outT: DxirType,
        attrs: Map<String, Any>,
        lhs: FloatArray,
        rhs: FloatArray,
    ): FloatArray {
        require(lhsT.rank == 4 && rhsT.rank == 4 && outT.rank == 4) {
            "DxirInterpreter: $kind requires rank-4 lhs/kernel/output; got " +
                "${lhsT.dims} / ${rhsT.dims} / ${outT.dims}"
        }
        fun intPair(key: String, def: List<Int>): List<Int> =
            (attrs[key] as? List<*>)?.map { (it as Number).toInt() } ?: def
        val strides = intPair("window_strides", listOf(1, 1))
        val lhsDil = intPair("lhs_dilation", listOf(1, 1))
        val rhsDil = intPair("rhs_dilation", listOf(1, 1))
        val reversal = (attrs["window_reversal"] as? List<*>)?.map { it as Boolean }
            ?: listOf(false, false)
        val padding = (attrs["padding"] as? List<*>)
            ?.map { row -> (row as List<*>).map { (it as Number).toInt() } }
            ?: listOf(listOf(0, 0), listOf(0, 0))
        val fgc = (attrs["feature_group_count"] as? Number)?.toInt() ?: 1
        val bgc = (attrs["batch_group_count"] as? Number)?.toInt() ?: 1
        require(fgc >= 1) { "DxirInterpreter: $kind feature_group_count must be ≥ 1; got $fgc" }
        require(bgc == 1) {
            "DxirInterpreter: $kind batch_group_count unsupported (got $bgc) — nothing " +
                "user-reachable sets it"
        }

        val (nB, cIn, h, w) = lhsT.dims
        // Kernel dims under the op's fixed layout.
        val cOut: Int
        val cKIn: Int
        val kh = rhsT.dims[2]
        val kw = rhsT.dims[3]
        if (kind == OpKind.CONV2D) {
            cOut = rhsT.dims[0]; cKIn = rhsT.dims[1]
        } else {
            cKIn = rhsT.dims[0]; cOut = rhsT.dims[1]
        }
        require(cIn % fgc == 0 && cOut % fgc == 0) {
            "DxirInterpreter: $kind feature_group_count $fgc must divide lhs channels $cIn " +
                "and output channels $cOut"
        }
        require(cKIn == cIn / fgc) {
            "DxirInterpreter: $kind kernel input channels $cKIn ≠ lhs channels $cIn / " +
                "groups $fgc"
        }

        val hDil = (h - 1) * lhsDil[0] + 1
        val wDil = (w - 1) * lhsDil[1] + 1
        val kEffH = (kh - 1) * rhsDil[0] + 1
        val kEffW = (kw - 1) * rhsDil[1] + 1
        val hOut = (hDil + padding[0][0] + padding[0][1] - kEffH) / strides[0] + 1
        val wOut = (wDil + padding[1][0] + padding[1][1] - kEffW) / strides[1] + 1
        require(outT.dims == listOf(nB, cOut, hOut, wOut)) {
            "DxirInterpreter: $kind output type ${outT.dims} ≠ derived " +
                "[$nB, $cOut, $hOut, $wOut]"
        }

        val out = FloatArray(nB * cOut * hOut * wOut)
        val coutPerGroup = cOut / fgc
        var outIdx = 0
        for (n in 0 until nB) {
            for (o in 0 until cOut) {
                // Group-local kernel channel `i` reads lhs channel `gBase + i`.
                val gBase = (o / coutPerGroup) * cKIn
                for (y in 0 until hOut) {
                    for (x in 0 until wOut) {
                        var acc = 0.0
                        for (i in 0 until cKIn) {
                            for (ky in 0 until kh) {
                                // Tap position in the dilated+padded input space.
                                val yDil = y * strides[0] + ky * rhsDil[0] - padding[0][0]
                                if (yDil < 0 || yDil % lhsDil[0] != 0) continue
                                val inY = yDil / lhsDil[0]
                                if (inY >= h) continue
                                val wKy = if (reversal[0]) kh - 1 - ky else ky
                                for (kx in 0 until kw) {
                                    val xDil = x * strides[1] + kx * rhsDil[1] - padding[1][0]
                                    if (xDil < 0 || xDil % lhsDil[1] != 0) continue
                                    val inX = xDil / lhsDil[1]
                                    if (inX >= w) continue
                                    val wKx = if (reversal[1]) kw - 1 - kx else kx
                                    val wIdx = if (kind == OpKind.CONV2D) {
                                        ((o * cKIn + i) * kh + wKy) * kw + wKx
                                    } else {
                                        ((i * cOut + o) * kh + wKy) * kw + wKx
                                    }
                                    acc += lhs[((n * cIn + gBase + i) * h + inY) * w + inX]
                                        .toDouble() * rhs[wIdx]
                                }
                            }
                        }
                        out[outIdx++] = acc.toFloat()
                    }
                }
            }
        }
        return out
    }

    /**
     * The fused conv adjoints (see [OpKind.CONV2D_DATA_ADJOINT]). Both
     * solve the classical adjoint padding from the RUNTIME extents of their
     * operands and their shape-only template, then delegate to [conv2dCore] — so
     * there is still exactly one conv evaluator, and the sentinel-safety lives
     * entirely in where the numbers come from.
     *
     * Per spatial axis, with `k` the kernel's spatial extent, `hOut` the
     * upstream's, `H` the target's, `s` the primal `window_strides`, `d` the
     * primal `rhs_dilation` and `p_low` the primal padding:
     *
     *   dX: kEff = (k−1)·d + 1,  dilSize = (hOut−1)·s + 1,
     *       low = kEff − 1 − p_low,   high = p_low + H − dilSize
     *   dW: low = p_low,   high = (k−1)·d + dilSize − H − p_low
     *
     * Algebraically these are the classical adjoint paddings; `H` (and `k`,
     * `hOut`) are read at execution, when they exist, instead of out of a type
     * that may carry -1 sentinels at transform time.
     *
     * The kernel gradient additionally fuses the batch↔feature transpose trick:
     * `dW = (Xᵀ ⋆ dYᵀ)ᵀ` with stride and rhs_dilation swapping roles, so the
     * result type is simply the kernel's and no rank-4 TRANSPOSE nodes are left
     * in the gradient body for the synthesis to type.
     */
    private fun evalConvAdjoint(
        op: DxirOp,
        env: MutableMap<Int, FloatArray>,
        multiResults: MutableMap<Long, FloatArray>,
    ): FloatArray {
        val dataAdj = op.op == OpKind.CONV2D_DATA_ADJOINT
        require(op.operands.size == 3) {
            "DxirInterpreter: ${op.op} takes (upstream, kernel, xTemplate) or " +
                "(x, upstream, wTemplate); got ${op.operands.size} operands"
        }
        // Operand order differs between the two: dX convolves the upstream with
        // the kernel, dW convolves the input with the upstream.
        val upNode = if (dataAdj) op.operands[0] else op.operands[1]
        val otherNode = if (dataAdj) op.operands[1] else op.operands[0]
        val upT = upNode.type
        val otherT = otherNode.type
        val outT = op.type
        require(upT.rank == 4 && otherT.rank == 4 && outT.rank == 4) {
            "DxirInterpreter: ${op.op} requires rank-4 operands and result; got " +
                "${upT.dims} / ${otherT.dims} / ${outT.dims}"
        }
        val up = evalNode(upNode, env, multiResults)
        val other = evalNode(otherNode, env, multiResults)
        // operands[2] is the shape template: its VALUES are never read, and its
        // extents are the result's, which `outT` already carries.

        fun intPair(key: String, def: List<Int>): List<Int> =
            (op.attrs[key] as? List<*>)?.map { (it as Number).toInt() } ?: def
        val s = intPair("window_strides", listOf(1, 1))
        val d = intPair("rhs_dilation", listOf(1, 1))
        val primalPad = (op.attrs["padding"] as? List<*>)
            ?.map { row -> (row as List<*>).map { (it as Number).toInt() } }
            ?: listOf(listOf(0, 0), listOf(0, 0))

        val padding = (0..1).map { a ->
            val dilSize = (upT.dims[2 + a] - 1) * s[a] + 1
            if (dataAdj) {
                // otherNode IS the kernel; the target is the primal input's extent.
                val kEff = (otherT.dims[2 + a] - 1) * d[a] + 1
                val low = kEff - 1 - primalPad[a][0]
                listOf(low, primalPad[a][0] + outT.dims[2 + a] - dilSize)
            } else {
                // otherNode IS the primal input; the target is the kernel's extent.
                val low = primalPad[a][0]
                listOf(
                    low,
                    (outT.dims[2 + a] - 1) * d[a] + dilSize - otherT.dims[2 + a] - low,
                )
            }
        }

        fun dataPiece(
            upST: DxirType,
            upA: FloatArray,
            kST: DxirType,
            kA: FloatArray,
            outST: DxirType,
        ): FloatArray = conv2dCore(
            OpKind.CONV_TRANSPOSE2D, upST, kST, outST,
            mapOf(
                "window_strides" to listOf(1, 1),
                "padding" to padding,
                "lhs_dilation" to s,
                "rhs_dilation" to d,
                "window_reversal" to listOf(true, true),
            ),
            upA, kA,
        )

        fun kernelPiece(
            xST: DxirType,
            xA: FloatArray,
            upST: DxirType,
            upA: FloatArray,
            outST: DxirType,
        ): FloatArray {
            val swap = listOf(1, 0, 2, 3)
            val xT = evalTranspose(xST, swap, xA)
            val upSwapped = evalTranspose(upST, swap, upA)
            val xTT = DxirType(outST.dtype, swap.map { xST.dims[it] })
            val upTT = DxirType(outST.dtype, swap.map { upST.dims[it] })
            // [Ci, Co, kh, kw] — the kernel's shape with its channel axes swapped.
            val dwtT = DxirType(outST.dtype, swap.map { outST.dims[it] })
            val dwt = conv2dCore(
                OpKind.CONV2D, xTT, upTT, dwtT,
                mapOf(
                    "window_strides" to d,
                    "padding" to padding,
                    "rhs_dilation" to s,
                ),
                xT, upSwapped,
            )
            return evalTranspose(dwtT, swap, dwt)
        }

        val fgc = (op.attrs["feature_group_count"] as? Number)?.toInt() ?: 1
        if (fgc == 1) {
            return if (dataAdj) {
                dataPiece(upT, up, otherT, other, outT)
            } else {
                kernelPiece(otherT, other, upT, up, outT)
            }
        }

        // §0.4.429 — grouped adjoints, by SYMMETRIC per-group channel slicing:
        // dX's group g reads upstream channels [g·Co/g, (g+1)·Co/g) and kernel
        // rows [g·Co/g, …) and writes input channels [g·Ci/g, …); dW's group g
        // reads input channels [g·Ci/g, …) and upstream channels [g·Co/g, …) and
        // writes kernel rows [g·Co/g, …). Each per-group call is the fgc == 1
        // adjoint VERBATIM — the padding solve above is spatial-only and shared
        // unchanged, and the inner conv never sees a group attr at all.
        val co = upT.dims[1]
        val ci = if (dataAdj) outT.dims[1] else otherT.dims[1]
        require(co % fgc == 0 && ci % fgc == 0) {
            "DxirInterpreter: ${op.op} feature_group_count $fgc must divide Co=$co and Ci=$ci"
        }
        val coG = co / fgc
        val ciG = ci / fgc
        val result = FloatArray(outT.dims.reduce(Int::times))
        for (g in 0 until fgc) {
            if (dataAdj) {
                val upST = DxirType(upT.dtype, listOf(upT.dims[0], coG, upT.dims[2], upT.dims[3]))
                val kST = DxirType(
                    otherT.dtype,
                    listOf(coG, otherT.dims[1], otherT.dims[2], otherT.dims[3]),
                )
                val outST = DxirType(
                    outT.dtype,
                    listOf(outT.dims[0], ciG, outT.dims[2], outT.dims[3]),
                )
                val piece = dataPiece(
                    upST, sliceAxis(up, upT.dims, 1, g * coG, coG),
                    kST, sliceAxis(other, otherT.dims, 0, g * coG, coG),
                    outST,
                )
                writeAxisSlice(result, outT.dims, 1, g * ciG, ciG, piece)
            } else {
                val xST = DxirType(
                    otherT.dtype,
                    listOf(otherT.dims[0], ciG, otherT.dims[2], otherT.dims[3]),
                )
                val upST = DxirType(upT.dtype, listOf(upT.dims[0], coG, upT.dims[2], upT.dims[3]))
                val outST = DxirType(
                    outT.dtype,
                    listOf(coG, outT.dims[1], outT.dims[2], outT.dims[3]),
                )
                val piece = kernelPiece(
                    xST, sliceAxis(other, otherT.dims, 1, g * ciG, ciG),
                    upST, sliceAxis(up, upT.dims, 1, g * coG, coG),
                    outST,
                )
                writeAxisSlice(result, outT.dims, 0, g * coG, coG, piece)
            }
        }
        return result
    }

    /**
     * Contiguous slice of [count] indices starting at [start] along
     * [axis] of a row-major array with extents [dims]. The grouped conv adjoints
     * are the only callers; both channel axes of every operand are axis 0 or 1,
     * but the arithmetic is rank-generic.
     */
    private fun sliceAxis(
        src: FloatArray,
        dims: List<Int>,
        axis: Int,
        start: Int,
        count: Int,
    ): FloatArray {
        var outer = 1
        for (a in 0 until axis) outer *= dims[a]
        var inner = 1
        for (a in axis + 1 until dims.size) inner *= dims[a]
        val out = FloatArray(outer * count * inner)
        for (o in 0 until outer) {
            val srcBase = (o * dims[axis] + start) * inner
            src.copyInto(out, o * count * inner, srcBase, srcBase + count * inner)
        }
        return out
    }

    /** [sliceAxis]'s inverse: writes [piece] into [dst]'s slice at the same coordinates. */
    private fun writeAxisSlice(
        dst: FloatArray,
        dims: List<Int>,
        axis: Int,
        start: Int,
        count: Int,
        piece: FloatArray,
    ) {
        var outer = 1
        for (a in 0 until axis) outer *= dims[a]
        var inner = 1
        for (a in axis + 1 until dims.size) inner *= dims[a]
        for (o in 0 until outer) {
            val dstBase = (o * dims[axis] + start) * inner
            piece.copyInto(dst, dstBase, o * count * inner, (o + 1) * count * inner)
        }
    }

    /**
     * The fused adjoints of [OpKind.CONV_TRANSPOSE2D].
     *
     * Where [evalConvAdjoint] has to SOLVE a padding so a convolution lands on a
     * target extent, these need no solve: the primal's tap maps input↔output through
     * `yDil = yo·s + ky·d − p_low` with `yDil` a multiple of the lhs dilation `L`, so
     * inverting that single equation per tap —
     * `yo = (iy·L + p_low − ky·d) / s`, kept only when it divides evenly and lands in
     * `[0, hOut)` — absorbs the padding, both dilations, the strides and the kernel
     * reversal in one step. `dX` scatters over input positions, `dW` gathers over
     * output positions; both accumulate in Double with one Float conversion, and the
     * kernel is read IOHW (`[Ci, Co, kh, kw]`) with `window_reversal` applied to the
     * tap index exactly as the primal does.
     *
     * Operand order mirrors [evalConvAdjoint]: the upstream is operand 0 for the data
     * adjoint and operand 1 for the kernel adjoint, and operand 2 is the tensor whose
     * shape the result takes — shape-only for `dX`, a VALUE operand for `dW` (its
     * gather reads `x`).
     */
    private fun evalConvTransposeAdjoint(op: DxirOp, first: FloatArray, second: FloatArray): FloatArray {
        val dataAdj = op.op == OpKind.CONV_TRANSPOSE2D_DATA_ADJOINT
        require(op.operands.size == 3) {
            "DxirInterpreter: ${op.op} takes (upstream, kernel, xTemplate) or " +
                "(x, upstream, wTemplate); got ${op.operands.size} operands"
        }
        val up = if (dataAdj) first else second
        val other = if (dataAdj) second else first
        val upT = if (dataAdj) op.operands[0].type else op.operands[1].type
        val otherT = if (dataAdj) op.operands[1].type else op.operands[0].type
        val outT = op.type
        require(upT.rank == 4 && otherT.rank == 4 && outT.rank == 4) {
            "DxirInterpreter: ${op.op} requires rank-4 operands and result; got " +
                "${upT.dims} / ${otherT.dims} / ${outT.dims}"
        }
        // §0.4.429 — grouped TRANSPOSED-conv adjoints are a recorded deferral:
        // ConvTranspose2dRule refuses fgc > 1 at transform time, and this guard is
        // the defence in depth for hand-built graphs.
        val fgcT = (op.attrs["feature_group_count"] as? Number)?.toInt() ?: 1
        require(fgcT == 1) {
            "DxirInterpreter: ${op.op} feature_group_count $fgcT unsupported — grouped " +
                "transposed-conv adjoints are not supported"
        }
        // x's type is the data adjoint's RESULT and the kernel adjoint's operand 0;
        // the kernel is IOHW either way.
        val xT = if (dataAdj) outT else otherT
        val wT = if (dataAdj) otherT else outT
        val nB = xT.dims[0]
        val cIn = xT.dims[1]
        val h = xT.dims[2]
        val w = xT.dims[3]
        val cOut = upT.dims[1]
        val hOut = upT.dims[2]
        val wOut = upT.dims[3]
        val kh = wT.dims[2]
        val kw = wT.dims[3]
        require(upT.dims[0] == nB && wT.dims[0] == cIn && wT.dims[1] == cOut) {
            "DxirInterpreter: ${op.op} operand mismatch — upstream ${upT.dims}, kernel " +
                "${wT.dims}, x ${xT.dims} (expected batch $nB, Ci $cIn, Co $cOut)"
        }

        fun intPair(key: String, def: List<Int>): List<Int> =
            (op.attrs[key] as? List<*>)?.map { (it as Number).toInt() } ?: def
        val s = intPair("window_strides", listOf(1, 1))
        val lhsDil = intPair("lhs_dilation", listOf(1, 1))
        val rhsDil = intPair("rhs_dilation", listOf(1, 1))
        val rev = (op.attrs["window_reversal"] as? List<*>)?.map { it as Boolean }
            ?: listOf(false, false)
        val padding = (op.attrs["padding"] as? List<*>)
            ?.map { row -> (row as List<*>).map { (it as Number).toInt() } }
            ?: listOf(listOf(0, 0), listOf(0, 0))

        return if (dataAdj) {
            val out = FloatArray(nB * cIn * h * w)
            var outIdx = 0
            for (n in 0 until nB) {
                for (i in 0 until cIn) {
                    for (iy in 0 until h) {
                        for (ix in 0 until w) {
                            var acc = 0.0
                            for (ky in 0 until kh) {
                                val num = iy * lhsDil[0] + padding[0][0] - ky * rhsDil[0]
                                if (num < 0 || num % s[0] != 0) continue
                                val yo = num / s[0]
                                if (yo >= hOut) continue
                                val wKy = if (rev[0]) kh - 1 - ky else ky
                                for (kx in 0 until kw) {
                                    val num2 = ix * lhsDil[1] + padding[1][0] - kx * rhsDil[1]
                                    if (num2 < 0 || num2 % s[1] != 0) continue
                                    val xo = num2 / s[1]
                                    if (xo >= wOut) continue
                                    val wKx = if (rev[1]) kw - 1 - kx else kx
                                    val upBase = ((n * cOut) * hOut + yo) * wOut + xo
                                    for (o in 0 until cOut) {
                                        acc += up[upBase + o * hOut * wOut].toDouble() *
                                            other[((i * cOut + o) * kh + wKy) * kw + wKx]
                                    }
                                }
                            }
                            out[outIdx++] = acc.toFloat()
                        }
                    }
                }
            }
            out
        } else {
            // Double accumulator, one Float conversion at the end — the same
            // discipline as every other engine here, and what the host twin mirrors
            // for bit-exactness.
            val acc = DoubleArray(cIn * cOut * kh * kw)
            for (n in 0 until nB) {
                for (o in 0 until cOut) {
                    for (yo in 0 until hOut) {
                        for (xo in 0 until wOut) {
                            val upVal = up[((n * cOut + o) * hOut + yo) * wOut + xo].toDouble()
                            for (i in 0 until cIn) {
                                for (ky in 0 until kh) {
                                    val yD = yo * s[0] + ky * rhsDil[0] - padding[0][0]
                                    if (yD < 0 || yD % lhsDil[0] != 0) continue
                                    val inY = yD / lhsDil[0]
                                    if (inY >= h) continue
                                    val wKy = if (rev[0]) kh - 1 - ky else ky
                                    for (kx in 0 until kw) {
                                        val xD = xo * s[1] + kx * rhsDil[1] - padding[1][0]
                                        if (xD < 0 || xD % lhsDil[1] != 0) continue
                                        val inX = xD / lhsDil[1]
                                        if (inX >= w) continue
                                        val wKx = if (rev[1]) kw - 1 - kx else kx
                                        acc[((i * cOut + o) * kh + wKy) * kw + wKx] +=
                                            upVal * other[((n * cIn + i) * h + inY) * w + inX].toDouble()
                                    }
                                }
                            }
                        }
                    }
                }
            }
            FloatArray(acc.size) { acc[it].toFloat() }
        }
    }

    /**
     * 2-D window pooling over NCHW, matching
     * `stablehlo.reduce_window` semantics: MAXPOOL2D reduces each window
     * with max (padding taps contribute −∞, i.e. are skipped); AVGPOOL2D
     * sums each window (padding taps contribute 0) and divides by the
     * **full** window size kh·kw — the count_include_pad convention
     * (PyTorch's AvgPool2d default), which is also what
     * `reduce_window(add) × 1/(kh·kw)` produces on XLA.
     *
     * Attrs: `window` [kh, kw], `window_strides` (default = window — the
     * classic non-overlapping pool), `padding` [[top, bottom], [left,
     * right]] (default 0).
     */
    private fun evalPool2d(op: DxirOp, lhs: FloatArray): FloatArray {
        val lhsT = op.operands[0].type
        require(lhsT.rank == 4 && op.type.rank == 4) {
            "DxirInterpreter: ${op.op} requires rank-4 NCHW input/output; got " +
                "${lhsT.dims} / ${op.type.dims}"
        }
        fun intPair(key: String, def: List<Int>): List<Int> =
            (op.attrs[key] as? List<*>)?.map { (it as Number).toInt() } ?: def
        val window = intPair("window", emptyList())
        require(window.size == 2) { "DxirInterpreter: ${op.op} needs `window` [kh, kw]; got $window" }
        val strides = intPair("window_strides", window)
        val padding = (op.attrs["padding"] as? List<*>)
            ?.map { row -> (row as List<*>).map { (it as Number).toInt() } }
            ?: listOf(listOf(0, 0), listOf(0, 0))

        val (nB, c, h, w) = lhsT.dims
        val hOut = (h + padding[0][0] + padding[0][1] - window[0]) / strides[0] + 1
        val wOut = (w + padding[1][0] + padding[1][1] - window[1]) / strides[1] + 1
        require(op.type.dims == listOf(nB, c, hOut, wOut)) {
            "DxirInterpreter: ${op.op} output type ${op.type.dims} ≠ derived [$nB, $c, $hOut, $wOut]"
        }

        val isMax = op.op == OpKind.MAXPOOL2D
        val windowSize = window[0] * window[1]
        val out = FloatArray(nB * c * hOut * wOut)
        var outIdx = 0
        for (n in 0 until nB) {
            for (ch in 0 until c) {
                val planeBase = (n * c + ch) * h * w
                for (y in 0 until hOut) {
                    for (x in 0 until wOut) {
                        var acc = if (isMax) Double.NEGATIVE_INFINITY else 0.0
                        for (ky in 0 until window[0]) {
                            val inY = y * strides[0] + ky - padding[0][0]
                            if (inY < 0 || inY >= h) continue
                            for (kx in 0 until window[1]) {
                                val inX = x * strides[1] + kx - padding[1][0]
                                if (inX < 0 || inX >= w) continue
                                val v = lhs[planeBase + inY * w + inX].toDouble()
                                acc = if (isMax) maxOf(acc, v) else acc + v
                            }
                        }
                        out[outIdx++] = if (isMax) acc.toFloat() else (acc / windowSize).toFloat()
                    }
                }
            }
        }
        return out
    }

    /**
     * [OpKind.AVGPOOL2D_GRAD]: the adjoint of [evalPool2d]'s AVGPOOL2D
     * branch, written as the mirror image of that gather. Each input element
     * collects the upstream of every output window covering it, divided by the FULL
     * window size `kh·kw` — the count_include_pad convention the primal uses, so a
     * padded tap contributes to the denominator exactly as it does on the way in.
     *
     * The window is inverted rather than solved: for a target input row `iy` and tap
     * `ky`, the covering output row is `(iy + padTop − ky) / strideH` when that
     * divides evenly and lands in range. So nothing here needs the primal's extents
     * as attrs — the upstream's runtime shape bounds the loop and the template's
     * bounds the result — which is what makes the op safe under `grad {}`'s -1
     * sentinels. Only the LOW padding participates, for the same reason as the conv
     * adjoints: the high side is implied by the upstream's shape.
     *
     * Same accumulation discipline as the primal (Double, then one Float conversion)
     * and the same loop order, so the host twin can be bit-exact against it.
     */
    private fun evalAvgPoolGrad(op: DxirOp, up: FloatArray): FloatArray {
        val upT = op.operands[0].type
        val outT = op.type
        require(upT.rank == 4 && outT.rank == 4) {
            "DxirInterpreter: ${op.op} requires rank-4 NCHW upstream/result; got " +
                "${upT.dims} / ${outT.dims}"
        }
        fun intPair(key: String, def: List<Int>): List<Int> =
            (op.attrs[key] as? List<*>)?.map { (it as Number).toInt() } ?: def
        val window = intPair("window", emptyList())
        require(window.size == 2) { "DxirInterpreter: ${op.op} needs `window` [kh, kw]; got $window" }
        val strides = intPair("window_strides", window)
        val padding = (op.attrs["padding"] as? List<*>)
            ?.map { row -> (row as List<*>).map { (it as Number).toInt() } }
            ?: listOf(listOf(0, 0), listOf(0, 0))

        val (nB, c, h, w) = outT.dims
        val hOut = upT.dims[2]
        val wOut = upT.dims[3]
        require(upT.dims[0] == nB && upT.dims[1] == c) {
            "DxirInterpreter: ${op.op} upstream batch/channels ${upT.dims.take(2)} ≠ " +
                "target ${outT.dims.take(2)}"
        }
        val windowSize = window[0] * window[1]
        val out = FloatArray(nB * c * h * w)
        var outIdx = 0
        for (n in 0 until nB) {
            for (ch in 0 until c) {
                val upBase = (n * c + ch) * hOut * wOut
                for (iy in 0 until h) {
                    for (ix in 0 until w) {
                        var acc = 0.0
                        for (ky in 0 until window[0]) {
                            val dy = iy + padding[0][0] - ky
                            if (dy < 0 || dy % strides[0] != 0) continue
                            val y = dy / strides[0]
                            if (y >= hOut) continue
                            for (kx in 0 until window[1]) {
                                val dx = ix + padding[1][0] - kx
                                if (dx < 0 || dx % strides[1] != 0) continue
                                val x = dx / strides[1]
                                if (x >= wOut) continue
                                acc += up[upBase + y * wOut + x].toDouble()
                            }
                        }
                        out[outIdx++] = (acc / windowSize).toFloat()
                    }
                }
            }
        }
        return out
    }

    /**
     * [OpKind.MAXPOOL2D_GRAD]: the adjoint of [evalPool2d]'s MAXPOOL2D
     * branch, computed by INVERTING the window per input element instead of
     * nearest-upsampling the pooled value and the upstream back to x's shape and
     * masking. Same semantics, no rank-6 intermediates — those would bake
     * `n`/`c`/`Ho`/`Wo` into their types, and under `grad {}`'s -1 sentinels
     * there is nothing to bake.
     *
     * An input element wins a window iff it EQUALS that window's max, so every
     * within-window tie receives the full upstream (the MaxRule/JAX-select
     * convention). The comparison is exact Float equality on purpose: that is what
     * the emitter's compare+select expansion does, so the engines agree even on
     * ties.
     *
     * `y` (operand 2) is the pooled value the rule materialised; reading it beats
     * recomputing the max here. `x` (operand 1) is a VALUE operand, not the
     * shape-only template the conv/avgpool adjoints take — its elements are
     * compared — though its extents still come from the runtime dims.
     */
    private fun evalMaxPoolGrad(op: DxirOp, up: FloatArray, x: FloatArray, y: FloatArray): FloatArray {
        require(op.operands.size == 3) {
            "DxirInterpreter: ${op.op} takes (upstream, x, y); got ${op.operands.size} operands"
        }
        val upT = op.operands[0].type
        val xT = op.operands[1].type
        val outT = op.type
        require(upT.rank == 4 && xT.rank == 4 && outT.rank == 4) {
            "DxirInterpreter: ${op.op} requires rank-4 NCHW operands/result; got " +
                "${upT.dims} / ${xT.dims} / ${outT.dims}"
        }
        require(xT.dims == outT.dims) {
            "DxirInterpreter: ${op.op} result ${outT.dims} must be x's shape ${xT.dims}"
        }
        fun intPair(key: String, def: List<Int>): List<Int> =
            (op.attrs[key] as? List<*>)?.map { (it as Number).toInt() } ?: def
        val window = intPair("window", emptyList())
        require(window.size == 2) { "DxirInterpreter: ${op.op} needs `window` [kh, kw]; got $window" }
        val strides = intPair("window_strides", window)
        val padding = (op.attrs["padding"] as? List<*>)
            ?.map { row -> (row as List<*>).map { (it as Number).toInt() } }
            ?: listOf(listOf(0, 0), listOf(0, 0))

        val (nB, c, h, w) = outT.dims
        val hOut = upT.dims[2]
        val wOut = upT.dims[3]
        require(upT.dims[0] == nB && upT.dims[1] == c) {
            "DxirInterpreter: ${op.op} upstream batch/channels ${upT.dims.take(2)} ≠ " +
                "target ${outT.dims.take(2)}"
        }
        val out = FloatArray(nB * c * h * w)
        var outIdx = 0
        for (n in 0 until nB) {
            for (ch in 0 until c) {
                val plane = (n * c + ch) * h * w
                val upPlane = (n * c + ch) * hOut * wOut
                for (iy in 0 until h) {
                    for (ix in 0 until w) {
                        val xv = x[plane + iy * w + ix]
                        var acc = 0.0
                        for (ky in 0 until window[0]) {
                            val dy = iy + padding[0][0] - ky
                            if (dy < 0 || dy % strides[0] != 0) continue
                            val oy = dy / strides[0]
                            if (oy >= hOut) continue
                            for (kx in 0 until window[1]) {
                                val dx = ix + padding[1][0] - kx
                                if (dx < 0 || dx % strides[1] != 0) continue
                                val ox = dx / strides[1]
                                if (ox >= wOut) continue
                                val wIdx = upPlane + oy * wOut + ox
                                if (xv == y[wIdx]) acc += up[wIdx].toDouble()
                            }
                        }
                        out[outIdx++] = acc.toFloat()
                    }
                }
            }
        }
        return out
    }

    /**
     * Evaluate an entire [DxirFunction]. [inputs] are aligned to [DxirFunction.params]
     * positionally; each input's size must match its param's typed length
     * (`product(param.type.dims)`). Body nodes are evaluated in program order; the
     * returned list pairs with [DxirFunction.returns].
     */
    fun evalFunction(fn: DxirFunction, inputs: List<FloatArray>): List<FloatArray> {
        require(fn.params.size == inputs.size) {
            "evalFunction: param count ${fn.params.size} != input count ${inputs.size}"
        }
        for ((i, p) in fn.params.withIndex()) {
            val expected = sizeOf(p.type)
            require(inputs[i].size == expected) {
                "evalFunction: param '${p.name}' expects size $expected (type ${p.type}) " +
                    "but received input of size ${inputs[i].size}"
            }
        }
        val env: MutableMap<Int, FloatArray> = HashMap()
        val multiResults: MutableMap<Long, FloatArray> = HashMap()
        // §0.4.456 — a bf16-typed param snaps its caller-supplied f32 array to
        // widened-bf16 forms on binding, so the [snapToBf16] invariant holds at
        // the leaves too (a caller passing non-representable floats gets the
        // RNE-rounded values, exactly what device transfer to bf16 would do).
        for ((i, p) in fn.params.withIndex()) {
            env[p.id] = if (p.type.dtype == io.tlaloc.core.BF16) snapToBf16(inputs[i]) else inputs[i]
        }
        for (node in fn.body) evalNode(node, env, multiResults)
        return fn.returns.map { evalNode(it, env, multiResults) }
    }
}
