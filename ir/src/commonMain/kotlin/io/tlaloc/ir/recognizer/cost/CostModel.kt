package io.tlaloc.ir.recognizer.cost

import io.tlaloc.core.ExperimentalTlalocApi
import io.tlaloc.core.F32
import io.tlaloc.core.F64
import io.tlaloc.ir.DxirConst
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirNode
import io.tlaloc.ir.DxirOp
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.OpKind
import io.tlaloc.ir.recognizer.kernel.KernelDescriptor

/**
 * Per-op + per-function cost estimator.
 *
 * Roofline-style: each op contributes a `flops` term (FLOPs needed to
 * compute it) and a `bytesMoved` term (bytes read + written if executed
 * unfused). The function aggregator sums per-op costs, with the
 * exception that `OpKind.COARSENED` ops are charged either:
 *
 * - as the sum of their `primal_body`'s op costs (if no `kernel_descriptor`
 *   attribute is present — i.e., [io.tlaloc.ir.recognizer.kernel.lowerKernelChoice] chose decompose), or
 * - as the same FLOP count but with bytes-moved limited to operand
 *   inputs + final output (if a `kernel_descriptor` is present — i.e.,
 *   a vendor-fused kernel will be emitted by StableHLO emit). This
 *   captures the headline benefit of fused attention kernels:
 *   intermediate `S` and `P` tensors never round-trip to HBM.
 *
 * # Scope (v1)
 *
 * - Single-result ops only.
 * - No region-bearing ops (IF / WHILE / MANUAL_COMPUTATION). Estimating
 *   through control flow needs a frequency model — out of v1.
 * - No collective costs (ALL_REDUCE / ALL_GATHER) — placeholder zeros.
 *   Network terms are not modelled.
 *
 * # Per-op formulas
 *
 * Documented inline at each branch of [estimateOp]. The dominant terms
 * are textbook (matmul = 2·m·k·n FLOPs; elementwise = N FLOPs; reduce =
 * N − 1 FLOPs ≈ N). Approximations preferred to vendor-specific
 * micro-models — the cost model is a *relative* estimator, not a
 * benchmark.
 */
@ExperimentalTlalocApi
fun estimateCost(fn: DxirFunction): CostEstimate {
    var total = CostEstimate.ZERO
    for (node in fn.body) {
        if (node !is DxirOp) continue
        total += estimateOp(node)
    }
    return total
}

/**
 * Estimate the cost of a single [DxirOp]. For [OpKind.COARSENED], the
 * estimate respects whether a [KernelDescriptor] is annotated (fused
 * memory cost) or absent (decompose-equivalent cost).
 */
@ExperimentalTlalocApi
fun estimateOp(op: DxirOp): CostEstimate {
    if (op.op == OpKind.COARSENED) return estimateCoarsened(op)
    if (op.op == OpKind.MOSAIC_KERNEL) return estimateMosaicKernel(op)

    val flops = computeFlops(op)
    val bytes = computeBytesMoved(op)
    return CostEstimate(flops, bytes)
}

/**
 * COARSENED cost dispatches on whether a `kernel_descriptor` is set.
 *
 * - **No descriptor** → decompose path: we charge the sum of the
 *   `primal_body`'s op costs (intermediate tensors round-trip to HBM
 *   between ops, so the bytes are conservative).
 * - **Descriptor set** → fused-kernel path: same FLOP count, but bytes
 *   capped to operand inputs + final outputs. Models the typical
 *   vendor-fused-kernel benefit.
 */
private fun estimateCoarsened(op: DxirOp): CostEstimate {
    val primal = op.attrs["primal_body"] as? DxirFunction
        ?: return CostEstimate.ZERO
    val decomposed = estimateCost(primal)

    val hasKernel = op.attrs[KernelDescriptor.ATTR_KEY] != null
    if (!hasKernel) return decomposed

    // Fused path: keep FLOPs, lower bytes to (operands + outputs) only.
    val operandBytes = op.operands.sumOf { typeBytes(it.type).toDouble() }
    val outputBytes = op.types.sumOf { typeBytes(it).toDouble() }
    return CostEstimate(decomposed.flops, operandBytes + outputBytes)
}

/**
 * MOSAIC_KERNEL: the reference's FLOPs. Unclaimed, the reference is what
 * runs, so its bytes too; claimed (a `kernel_descriptor` is set), bytes are
 * the operands plus the results, as for a claimed COARSENED.
 */
private fun estimateMosaicKernel(op: DxirOp): CostEstimate {
    val reference = op.attrs[io.tlaloc.ir.MosaicKernelAttrs.REFERENCE] as? DxirFunction
        ?: return CostEstimate.ZERO
    val decomposed = estimateCost(reference)
    if (op.attrs[KernelDescriptor.ATTR_KEY] == null) return decomposed
    val operandBytes = op.operands.sumOf { typeBytes(it.type).toDouble() }
    val outputBytes = op.types.sumOf { typeBytes(it).toDouble() }
    return CostEstimate(decomposed.flops, operandBytes + outputBytes)
}

/** The number of matrices along the first operand's leading (batch) axes: 1 at rank 2. */
private fun matrices(op: DxirOp): Double = op.operands[0].type.dims.dropLast(2).fold(1.0) { acc, d -> acc * d }

/**
 * FLOPs for a single op, by op kind. See per-branch comments for the
 * derivation.
 */
private fun computeFlops(op: DxirOp): Double = when (op.op) {
    // Linear algebra.
    //   matmul [m, k] · [k, n] → [m, n]: 2·m·k·n FLOPs (one MAC per output).
    //   Batched matmul scales by batch product.
    OpKind.MATMUL -> matmulFlops(op)
    //   cholesky of [n, n]: n³/3. triangular solve [n, n] \ [n, k]: n²·k.
    //   TRIANGLE: one select per element.
    //   Leading axes (vmap's batch) multiply each by the number of matrices.
    OpKind.CHOLESKY -> matrices(op) * op.type.dims.last().toDouble().let { it * it * it / 3.0 }
    OpKind.TRIANGULAR_SOLVE ->
        matrices(op) * (op.operands[0].type.dims.last().toDouble().let { it * it } * op.type.dims.last().toDouble())
    OpKind.TRIANGLE -> op.type.elementCount.toDouble()
    //   LU of [n, n]: 2n³/3; SOLVE adds 2·n²·k for the two triangular solves.
    //   Householder QR of [m, n] with Q formed: about 2mn² + 4m²n.
    OpKind.QR_Q, OpKind.QR_R -> matrices(op) *
        op.operands[0].type.dims.takeLast(2).let { (m, n) -> 2.0 * m * n * n + 4.0 * m * m * n }
    //   Jacobi eigh: EIGH_SWEEPS sweeps of n(n−1)/2 rotations, 12n each.
    OpKind.EIGH_W, OpKind.EIGH_V -> matrices(op) * op.operands[0].type.dims.last().toDouble().let {
        io.tlaloc.core.LinalgKernels.EIGH_SWEEPS * it * (it - 1) / 2.0 * 12.0 * it
    }
    OpKind.DET -> matrices(op) * op.operands[0].type.dims.last().toDouble().let { 2.0 * it * it * it / 3.0 }
    OpKind.SOLVE -> matrices(op) *
        op.operands[0].type.dims.last().toDouble().let { 2.0 * it * it * it / 3.0 + 2.0 * it * it * op.type.dims.last() }

    // Convolution: stub — convolutional cost in v1 isn't first-class
    // (Tlaloc's wedge audiences don't drive conv heavy work). We ship
    // a placeholder that scales with output volume × in-channels × kernel
    // volume; real IREE/StableHLO cost models can override later.
    // §0.4.385 — the fused conv adjoints cost the same order as the conv they
    // adjoint (the kernel one adds two transposes, which are pure data movement
    // and already accounted under bytes).
    // §0.4.391 — and the transposed-conv adjoints likewise.
    OpKind.CONV2D, OpKind.CONV_TRANSPOSE2D,
    OpKind.CONV2D_DATA_ADJOINT, OpKind.CONV2D_KERNEL_ADJOINT,
    OpKind.CONV_TRANSPOSE2D_DATA_ADJOINT, OpKind.CONV_TRANSPOSE2D_KERNEL_ADJOINT,
    -> {
        // Conservative: out_elements × in_channels × 9 (3×3 kernel).
        op.type.elementCount.toDouble() * 9.0 * 1.0
    }

    // §0.4.363 — window pooling: one compare/add per window tap per output.
    // §0.4.386 — AVGPOOL2D_GRAD is the same order of work spread the other way
    // (each output upstream lands on `window` input elements).
    // §0.4.389 — MAXPOOL2D_GRAD likewise, plus an equality test per visited tap.
    OpKind.MAXPOOL2D, OpKind.AVGPOOL2D,
    OpKind.AVGPOOL2D_GRAD, OpKind.MAXPOOL2D_GRAD,
    ->
        op.type.elementCount.toDouble() * 9.0

    OpKind.DOT -> {
        // Vector dot product [N] · [N] → scalar: 2N − 1 ≈ 2N.
        2.0 * op.operands[0].type.elementCount.toDouble()
    }

    // Pure data movement — zero compute, captured under bytes.
    // §0.4.396 — REVERSE (flip) is an index inversion, the same movement-only
    // cost shape as TRANSPOSE.
    OpKind.TRANSPOSE, OpKind.REVERSE, OpKind.BROADCAST, OpKind.RESHAPE,
    OpKind.SLICE, OpKind.GATHER, OpKind.SCATTER, OpKind.SCATTER_ADD,
    // §0.4.360 — PAD is data movement; WHERE/COMPARE are 1 op/element
    // (folded into the elementwise bucket below by their users; kept at
    // movement-cost here since they never dominate a kernel decision).
    // §0.4.415 — CHECK_SHAPE_LIKE is a value-identity (a runtime dims assert
    // around a customVjp user gradient): no compute, no movement of its own.
    OpKind.CONCAT, OpKind.CAST, OpKind.PAD, OpKind.WHERE, OpKind.COMPARE,
    OpKind.CHECK_SHAPE_LIKE -> 0.0
    OpKind.OPTIMIZATION_BARRIER -> 0.0

    // Elementwise binary (one op per output element).
    OpKind.ADD, OpKind.SUB, OpKind.MUL, OpKind.DIV, OpKind.POW,
    OpKind.LAND, OpKind.NOT -> op.type.elementCount.toDouble()

    // Elementwise unary.
    OpKind.NEG, OpKind.ABS, OpKind.SIGN, OpKind.STEP -> op.type.elementCount.toDouble()
    OpKind.EXP, OpKind.LOG, OpKind.SQRT, OpKind.RSQRT, OpKind.EXPM1, OpKind.LOG1P -> 4.0 * op.type.elementCount.toDouble()
    OpKind.TANH, OpKind.SIGMOID -> 6.0 * op.type.elementCount.toDouble()
    OpKind.RELU, OpKind.GELU, OpKind.SILU -> 5.0 * op.type.elementCount.toDouble()
    // §0.4.395 — TAN ≈ sin/cos + divide; ATAN's polynomial approximation lands in
    // the same transcendental bucket.
    OpKind.SIN, OpKind.COS, OpKind.TAN, OpKind.ATAN -> 8.0 * op.type.elementCount.toDouble()
    // §0.4.402 — the special functions are heavier than the trig bucket: the
    // Lanczos lgamma is ~a dozen divides + two logs; digamma/trigamma pay a
    // recurrence walk plus the asymptotic series.
    OpKind.LGAMMA, OpKind.DIGAMMA, OpKind.TRIGAMMA -> 24.0 * op.type.elementCount.toDouble()
    // §0.4.405 — general polygamma pays the same recurrence-plus-series scheme
    // with an order-lengthened recurrence walk (shift threshold 10 + n).
    OpKind.POLYGAMMA -> 32.0 * op.type.elementCount.toDouble()

    // §0.4.408 — Phase D1 stateless PRNG draws. One threefry-2x32 block is 20
    // ARX rounds (~50 adds/rotates/xors) and yields TWO output words, so
    // uniform pays ~25 integer ops + the mantissa bitcast per element; normal
    // draws two uniforms and adds Box-Muller's log/sqrt/cos transcendentals.
    OpKind.RNG_UNIFORM -> 26.0 * op.type.elementCount.toDouble()
    OpKind.RNG_NORMAL -> 64.0 * op.type.elementCount.toDouble()

    // Reductions over an axis (or all): N − 1 ≈ N adds per reduced
    // element.
    OpKind.SUM, OpKind.MEAN, OpKind.MAX, OpKind.MIN, OpKind.ARGMAX -> {
        val inputElems = op.operands[0].type.elementCount.toDouble()
        inputElems
    }

    // §0.4.373 — SUM_TO (numpy unbroadcast): one add per value element into
    // the (smaller) template-shaped accumulator, like a reduction.
    OpKind.SUM_TO -> op.operands[0].type.elementCount.toDouble()

    // §0.4.399 — BROADCAST_LIKE (runtime-extent broadcast-to-template, SUM_TO's
    // forward twin and VJP): one write per output element, like a copy.
    OpKind.BROADCAST_LIKE -> op.type.elementCount.toDouble()
    // §0.4.419 — ZEROS_LIKE (param-addressed structural zero): one write per
    // output element; the template contributes shape only, never read.
    OpKind.ZEROS_LIKE -> op.type.elementCount.toDouble()

    // §0.4.374 — PAD_TO (zero-pad to template): one write per value element
    // into the (larger) template-shaped output, like a copy.
    OpKind.PAD_TO -> op.operands[0].type.elementCount.toDouble()

    // §0.4.399 — SLICE_AT (runtime-extent window at a literal offset, PAD_TO's
    // reverse mirror and VJP): one write per output element, like a copy.
    OpKind.SLICE_AT -> op.type.elementCount.toDouble()

    // Phase A2b — SLICE_LIKE (runtime-extent window slice, CONCAT's adjoint):
    // one write per output element, like a copy.
    OpKind.SLICE_LIKE -> op.type.elementCount.toDouble()

    // §0.4.404 — PAD_LIKE (runtime-extent window placement at a prior-template
    // offset, SLICE_LIKE's transpose and VJP): one write per value element
    // into the (larger) outTemplate-shaped output, like PAD_TO.
    OpKind.PAD_LIKE -> op.operands[0].type.elementCount.toDouble()

    // Softmax = max + sub + exp + sum + div per element of the reduced
    // axis. ~5 FLOPs per input element, plus the reduction.
    OpKind.SOFTMAX, OpKind.LOG_SOFTMAX, OpKind.LOGSUMEXP -> 5.0 * op.operands[0].type.elementCount.toDouble()
    OpKind.SOFT_CROSS_ENTROPY -> 12.0 * op.operands[0].type.elementCount.toDouble()
    // A sort-free selection: about log2(k) comparisons per entry.
    OpKind.TOP_K -> op.operands[0].type.elementCount.toDouble() *
        maxOf(1.0, kotlin.math.ln(((op.attrs["k"] as? Number)?.toDouble() ?: 1.0)) / kotlin.math.ln(2.0))

    // Normalization compounds — model as weighted sums.
    OpKind.RMSNORM -> 5.0 * op.type.elementCount.toDouble()
    OpKind.LAYERNORM -> 8.0 * op.type.elementCount.toDouble()
    OpKind.BATCHNORM -> 8.0 * op.type.elementCount.toDouble()

    OpKind.SCALED_DOT_PRODUCT_ATTENTION -> {
        // Pre-fused attention: roughly 4·b·h·m·n·d FLOPs for forward
        // (two matmuls + softmax) where dims are inferred from the
        // operand shapes. v1 approximation: 4 × output volume × middle
        // dim if available.
        val outputType = op.type
        val r = outputType.rank
        val mid = if (r >= 2) outputType.dims[r - 1] else 64
        4.0 * outputType.elementCount.toDouble() * mid
    }

    // §0.4.465 — Phase H1a: paged attention costs what dense attention over
    // the WORST-CASE context window costs — 4·numSeqs·numHeads·maxContextLen·
    // headDim — because the gather-composed reference form materialises that
    // window and masks it (the mask is what keeps the SHAPE static; the FLOPs
    // are genuinely spent). A per-sequence seqLens-weighted figure would be
    // more honest about the work a FUSED H4 kernel does, but seqLens is a
    // RUNTIME value and pricing may never read tensor contents — so the cost
    // model prices the upper bound it can actually see. maxContextLen is
    // maxBlocksPerSeq · blockSize, both off operand shapes.
    OpKind.PAGED_ATTENTION -> {
        val maxContextLen = op.operands[3].type.dims[1] * op.operands[1].type.dims[1]
        4.0 * op.type.elementCount.toDouble() * maxContextLen.toDouble()
    }

    // §0.4.466 — Phase H1b: the KV-cache write is PURE DATA MOVEMENT (a
    // scatter of newKv's rows into the pool), so zero FLOPs — the movement
    // bucket above is where it belongs and where its siblings SCATTER /
    // SCATTER_ADD already sit. Deliberately NOT priced by the pool size: the
    // functional form's notional full-pool copy is an artifact of
    // value-semantics IR that XLA's buffer donation removes (the named H3
    // follow-on), and pricing a copy the deployed program does not make would
    // teach the recognizer to avoid the op for the wrong reason.
    OpKind.KV_CACHE_WRITE -> 0.0

    // §0.4.472 — Phase H5: the KV-quant read is ONE MULTIPLY PER POOL ELEMENT
    // (the convert and the scale broadcast are movement). Priced off the
    // result, which is the whole dequantized pool — and that number being
    // large is the honest signal: a materializing dequantization is exactly
    // the thing a fused DEQUANTIZE_KV → PAGED_ATTENTION kernel exists to
    // avoid, so the cost model should make the unfused pair look as expensive
    // as it is rather than flatter it to movement.
    OpKind.DEQUANTIZE_KV -> op.type.elementCount.toDouble()

    // The Gated DeltaNet steps, priced by their arithmetic: the conv is K
    // multiply-adds per output element; the delta rule is about 4 Dk Dv per
    // token and value head (decay, kᵀS, the rank-1 update, qᵀS).
    OpKind.CAUSAL_CONV1D -> {
        val p = io.tlaloc.ir.CausalConv1dAttrs.parse(op, "CostModel")
        2.0 * p.kernel * p.batch * p.tokens * p.channels
    }
    OpKind.MOE_EXPERTS -> {
        // top_k experts per row, three projections of I x H each.
        val p = io.tlaloc.ir.MoeExpertsAttrs.parse(op, "CostModel")
        6.0 * p.rows * p.topK * p.intermediate * p.hidden
    }
    OpKind.FP8_MATMUL -> {
        val p = io.tlaloc.ir.Fp8MatmulAttrs.parse(op, "CostModel")
        2.0 * p.m * p.k * p.n
    }
    OpKind.RAGGED_DOT -> {
        // Every row in at most one group: M·K·N multiply-adds in either form.
        val p = io.tlaloc.ir.RaggedDotAttrs.parse(op, "CostModel")
        2.0 * p.m * p.k * p.n
    }
    OpKind.NVFP4_MATMUL -> {
        val p = io.tlaloc.ir.Nvfp4MatmulAttrs.parse(op, "CostModel")
        2.0 * p.rows * p.inFeatures * p.outFeatures
    }
    OpKind.GATED_DELTA_RULE -> {
        val p = io.tlaloc.ir.GatedDeltaRuleAttrs.parse(op, "CostModel")
        8.0 * p.batch * p.tokens * p.valueHeads * p.keyDim * p.valueDim
    }
    // A gather and a few multiplies per value.
    OpKind.NVFP4_EMBEDDING -> {
        val p = io.tlaloc.ir.Nvfp4EmbeddingAttrs.parse(op, "CostModel")
        2.0 * p.lookups * p.dim
    }
    // A few integer multiplies and XORs per id.
    OpKind.NGRAM_HASH -> {
        val p = io.tlaloc.ir.NgramHashAttrs.parse(op, "CostModel")
        2.0 * p.rows * p.heads * p.width
    }
    // One dot product of D per head and chunk of each row's context.
    OpKind.INDEXER_TOPK -> {
        val p = io.tlaloc.ir.IndexerTopkAttrs.parse(op, "CostModel")
        2.0 * p.rows * p.heads * p.dim * p.chunks
    }
    OpKind.GATED_RESIDUAL_PREP -> {
        val p = io.tlaloc.ir.GatedResidualPrepAttrs.parse(op, "CostModel")
        (2.0 * p.streams + 6.0) * p.rows * p.flatDim
    }
    OpKind.GATED_RESIDUAL_MIX -> {
        val p = io.tlaloc.ir.GatedResidualMixAttrs.parse(op, "CostModel")
        6.0 * p.rows * p.flatDim
    }
    OpKind.GDN_PREP -> {
        val p = io.tlaloc.ir.GdnPrepAttrs.parse(op, "CostModel")
        12.0 * p.rows * p.totalWidth
    }
    OpKind.GDN_OUT_NORM_FP8 -> {
        val p = io.tlaloc.ir.GdnOutNormFp8Attrs.parse(op, "CostModel")
        8.0 * p.rows * p.width
    }
    // A few passes over each row's logits.
    OpKind.SAMPLE_TOKENS -> {
        val p = io.tlaloc.ir.SampleTokensAttrs.parse(op, "CostModel")
        16.0 * p.rows * p.vocab
    }

    OpKind.EMBEDDING -> op.type.elementCount.toDouble()
    // §0.4.370 — embedding adjoint: one scatter-add per upstream element.
    OpKind.EMBEDDING_GRAD -> op.operands[1].type.elementCount.toDouble()
    OpKind.TAKE_ALONG -> op.type.elementCount.toDouble()
    OpKind.TAKE_ALONG_GRAD -> op.operands[0].type.elementCount.toDouble()

    // §0.4.418 — Phase E1b sparse×dense matmul: one MAC per stored entry per
    // output column — 2·nnz·D FLOPs, the dense 2·N·C·D with the structural
    // zeros skipped (nnz off the values operand, D off the dense operand's
    // trailing dim). The `transposed` adjoint form does the same work
    // scattered, so the formula covers both.
    OpKind.SPARSE_MATMUL -> {
        val nnz = op.operands[0].type.elementCount.toDouble()
        val d = op.operands[3].type.dims.lastOrNull()?.toDouble() ?: 1.0
        2.0 * nnz * d
    }
    // §0.4.418 — the fused SDDMM values-adjoint: one length-D dot per stored
    // entry, 2·nnz·D FLOPs (nnz is the result's own extent).
    OpKind.SPARSE_MATMUL_VALUES_ADJOINT -> {
        val nnz = op.type.elementCount.toDouble()
        val d = op.operands[1].type.dims.lastOrNull()?.toDouble() ?: 1.0
        2.0 * nnz * d
    }
    OpKind.CROSS_ENTROPY -> 5.0 * op.operands[0].type.elementCount.toDouble()

    // Control flow: structural, no per-op compute.
    OpKind.IF, OpKind.WHILE -> 0.0

    // Sharding markers — purely metadata.
    OpKind.SHARD_CONSTRAINT -> 0.0

    // Manual computation: nested region; v1 doesn't recurse.
    OpKind.MANUAL_COMPUTATION -> 0.0

    // Collectives: placeholder. L4 adds network-cost terms.
    OpKind.ALL_REDUCE, OpKind.ALL_GATHER, OpKind.REDUCE_SCATTER, OpKind.ALL_TO_ALL, OpKind.COLLECTIVE_PERMUTE -> 0.0

    // COARSENED handled separately by [estimateCoarsened].
    OpKind.COARSENED -> error("estimateCoarsened should have been called")
    OpKind.MOSAIC_KERNEL -> error("estimateMosaicKernel should have been called")
}

/**
 * MATMUL FLOPs: for `[B0..Bk-1, M, K] · [B0..Bk-1, K, N] → [B0..Bk-1, M, N]`,
 * the count is `2·M·K·N · prod(B0..Bk-1)`. Falls back to a conservative
 * `2 * out_elements * inner_dim` if the operand shapes don't follow the
 * canonical convention.
 */
private fun matmulFlops(op: DxirOp): Double {
    val a = op.operands.getOrNull(0)?.type ?: return 0.0
    val b = op.operands.getOrNull(1)?.type ?: return 0.0
    val ar = a.rank
    val br = b.rank
    if (ar < 2 || br < 2) return 2.0 * op.type.elementCount.toDouble()
    val m = a.dims[ar - 2]
    val k = a.dims[ar - 1]
    val n = b.dims[br - 1]
    val batchProd = (0 until ar - 2).fold(1L) { acc, i -> acc * a.dims[i] }
    return 2.0 * batchProd * m * k * n
}

/**
 * Bytes-moved for a single op: read all inputs once, write all outputs
 * once. This is the unfused estimate the function aggregator uses by
 * default. Fused-kernel paths override this via [estimateCoarsened].
 */
private fun computeBytesMoved(op: DxirOp): Double {
    val inputBytes = op.operands.sumOf { typeBytes(it.type).toDouble() }
    val outputBytes = op.types.sumOf { typeBytes(it).toDouble() }
    return inputBytes + outputBytes
}

/** Total bytes for a tensor of [type], rounded to the nearest byte. */
internal fun typeBytes(type: DxirType): Long =
    type.elementCount * type.dtype.sizeBytes

/**
 * Pick the appropriate device peak for the dtype family of [op]. F32 →
 * F32 peak, BF16/FP16 (collapsed) → BF16 peak, FP8 if available else
 * BF16 fallback. Other dtypes (Int, Bool) fall back to F32 peak as a
 * rough estimate.
 */
internal fun peakForDtype(op: DxirOp, device: DeviceDescriptor): Double {
    val dtype = op.type.dtype
    return when (dtype) {
        F32 -> device.peakFlopsF32
        F64 -> device.peakFlopsF32 / 2.0  // F64 typically ½ F32 on tensor cores
        else -> device.peakFlopsBf16  // BF16 / FP16 / lower-precision fallback
    }
}

/**
 * Pick a peak appropriate for the *function's* dominant dtype. Picks
 * the mode dtype across body ops; ties broken by F32 first, then BF16.
 * Used by [estimateRooflineSeconds] when caller doesn't know the
 * function's primary dtype upfront.
 */
internal fun dominantDeviceFlops(fn: DxirFunction, device: DeviceDescriptor): Double {
    val counts = HashMap<io.tlaloc.core.DType, Int>()
    for (n in fn.body) if (n is DxirOp) counts.merge(n.type.dtype, 1) { a, b -> a + b }
    val mode = counts.maxByOrNull { it.value }?.key ?: F32
    return when (mode) {
        F32 -> device.peakFlopsF32
        F64 -> device.peakFlopsF32 / 2.0
        else -> device.peakFlopsBf16
    }
}

/**
 * Convenience: roofline-style time estimate for [fn] on [device], in
 * microseconds. Picks the dominant-dtype peak automatically.
 */
@ExperimentalTlalocApi
fun estimateRooflineMicros(fn: DxirFunction, device: DeviceDescriptor): Double {
    val cost = estimateCost(fn)
    val peak = dominantDeviceFlops(fn, device)
    return cost.roofineSeconds(device, peak) * 1e6
}
