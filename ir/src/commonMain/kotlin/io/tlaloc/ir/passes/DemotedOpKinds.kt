package io.tlaloc.ir.passes

import io.tlaloc.ir.OpKind

/**
 * The demoted OpKinds and their loud, named refusal messages.
 *
 * These kinds are DELIBERATELY partial. Recognition (cost-model pricing,
 * recognizer acceptance) and StableHLO emission are their sanctioned layers;
 * the interpreter and both AD transforms refuse them BY NAME so a hand-built
 * graph using one fails with the sanctioned alternative in the message instead
 * of a generic "unsupported op" or a silent skip (for example, a multi-result
 * op whose consumers sit at index > 0 would otherwise slip past the reverse
 * walk's index-0 upstream lookup and silently drop its gradient).
 *
 * Completing these kinds instead —
 * interpreter arms, VjpRules, forward tangents — would duplicate work the
 * coarseners already own with certification (layernorm/attention fused
 * semantics).
 *
 * Kinds that are not demoted:
 * - SPLIT does not exist; per-piece SLICE is the sanctioned spelling.
 * - ALL_REDUCE and SHARD_CONSTRAINT are fully supported: ALL_REDUCE-sum is a
 *   linear, self-adjoint op (interpreter
 *   arm with single-process semantics, AllReduceRule, forward tangent,
 *   StableHLO region emission — see [io.tlaloc.ir.AllReduceAttrs]), and
 *   SHARD_CONSTRAINT is a value-identity with layout metadata
 *   (identity adjoint/tangent are exact and cheap). GradShardingVerify keeps
 *   its sharded-pipeline collective-duality role alongside.
 */
internal val DEMOTED_OP_KINDS: Set<OpKind> = setOf(
    OpKind.LAYERNORM,
    OpKind.SCALED_DOT_PRODUCT_ATTENTION,
)

/**
 * The refusal message for a demoted kind, prefixed with the refusing [layer]
 * (e.g. `"DxirInterpreter"`), or null when [kind] is not demoted. Every
 * message names the kind AND the sanctioned alternative.
 */
internal fun demotedKindRefusal(kind: OpKind, layer: String): String? = when (kind) {
    OpKind.LAYERNORM ->
        "$layer: LAYERNORM is a coarsener-recognized/emission-only kind (cost model + " +
            "StableHLO emitter are its sanctioned layers) — spell layernorm via ops " +
            "(SUB/DIV/SQRT over MEAN, as batchNorm is decomposed) " +
            "and let the coarsener own the fused semantics"
    OpKind.SCALED_DOT_PRODUCT_ATTENTION ->
        "$layer: SCALED_DOT_PRODUCT_ATTENTION is a coarsener-recognized/emission-only " +
            "kind (FlashAttentionRecognizer + cost model + StableHLO emitter are its " +
            "sanctioned layers) — spell attention via the FlashAttention composition " +
            "(MATMUL/softmax/MATMUL) and let the coarsener own the fused semantics"
    else -> null
}

/**
 * The INFERENCE-ONLY kinds. A SIBLING of
 * [DEMOTED_OP_KINDS], not a member of it, and the difference is the whole
 * point:
 *
 * - a DEMOTED kind is partial in the *execution* layers too — no interpreter
 *   arm, because a coarsener already owns its semantics with certification;
 * - an INFERENCE-ONLY kind is COMPLETE where it runs (interpreter arm +
 *   StableHLO emission are mandatory — serving has to actually execute) and
 *   deliberately absent only in the two AD transforms.
 *
 * The rationale is not "we didn't get to it": there is no training graph in
 * which these are differentiable intermediates. Paged attention reads a KV
 * page pool that previous decode steps mutated, indexed by an integer block
 * table the allocator produced — state and bookkeeping, not a differentiable
 * value. A VJP for it would be math with no reference to check it against.
 *
 * So both transforms refuse BY NAME, with the TRAINING spelling in the
 * message — never a silent gap, never a zero. The same rule as for the
 * demoted kinds applies: any new op either renders/handles or refuses by name.
 */
internal val INFERENCE_ONLY_OP_KINDS: Set<OpKind> = setOf(
    OpKind.PAGED_ATTENTION,
    // §0.4.466 — Phase H1b: the other half of the paged decode step. Same
    // rationale, one step earlier in the loop: the write DEPOSITS into the
    // pool that paged attention then reads.
    OpKind.KV_CACHE_WRITE,
    // §0.4.472 — Phase H5: the KV-quant read. Same family, different reason —
    // not "the operands are bookkeeping" but "the map is a staircase", see the
    // refusal message.
    OpKind.DEQUANTIZE_KV,
    // The Gated DeltaNet steps: their state pools are serving state threaded
    // across calls, as the KV pool is.
    OpKind.CAUSAL_CONV1D,
    OpKind.GATED_DELTA_RULE,
    // Top-k routing: piecewise constant in the router logits.
    OpKind.MOE_EXPERTS,
    // A projection by 4-bit codes: a staircase of the weight.
    OpKind.NVFP4_MATMUL,
    // A product of 8-bit codes: the operands are already rounded.
    OpKind.FP8_MATMUL,
    OpKind.NVFP4_EMBEDDING,
    // Integer hashing, and a top-k choice of attention chunks.
    OpKind.NGRAM_HASH,
    OpKind.INDEXER_TOPK,
    OpKind.GATED_RESIDUAL_PREP,
    OpKind.GATED_RESIDUAL_MIX,
    OpKind.GDN_PREP,
    OpKind.GDN_OUT_NORM_FP8,
    // A draw of tokens.
    OpKind.SAMPLE_TOKENS,
    // An opaque TPU kernel: the Mosaic body is device code with no checked
    // derivative.
    OpKind.MOSAIC_KERNEL,
)

/**
 * The refusal message for an inference-only kind, prefixed with the refusing
 * [layer], or null when [kind] is not inference-only. Every message names the
 * kind, the inference-only RATIONALE, and the differentiable alternative.
 */
internal fun inferenceOnlyKindRefusal(kind: OpKind, layer: String): String? = when (kind) {
    OpKind.PAGED_ATTENTION ->
        "$layer: PAGED_ATTENTION is INFERENCE-ONLY BY DESIGN (" +
            "docs/audits/INFERENCE_SERVING_AUDIT.md) and carries no adjoint and no tangent — " +
            "not a gap: its key/value operands are a block-table-indexed KV PAGE POOL " +
            "mutated across decode steps and addressed by integer allocator bookkeeping, " +
            "so it is not a differentiable intermediate in any training graph. It DOES " +
            "have an interpreter arm and StableHLO emission (serving executes it). To " +
            "DIFFERENTIATE attention, use the training spelling: the FlashAttention " +
            "composition (MATMUL/softmax/MATMUL) or the GQA recognizer's coarsened form, " +
            "which the coarseners own with certified gradients"
    OpKind.KV_CACHE_WRITE ->
        "$layer: KV_CACHE_WRITE is INFERENCE-ONLY BY DESIGN (" +
            "docs/audits/INFERENCE_SERVING_AUDIT.md) and carries no adjoint and no tangent — " +
            "not a gap: it deposits a decode step's new keys/values into a KV PAGE POOL " +
            "at flat slots an allocator named, so its cache operand is serving-runtime " +
            "state threaded across steps and its slotMapping is integer bookkeeping — " +
            "neither is a differentiable intermediate in any training graph. It DOES " +
            "have an interpreter arm and StableHLO emission (serving executes it). To " +
            "DIFFERENTIATE a placement of values into a tensor, use the differentiable " +
            "spelling: the SCATTER / SCATTER_ADD family, which carries certified rules"
    OpKind.DEQUANTIZE_KV ->
        "$layer: DEQUANTIZE_KV is INFERENCE-ONLY BY DESIGN (" +
            "docs/audits/INFERENCE_SERVING_AUDIT.md) and carries no adjoint and no tangent — " +
            "not a gap: its codes operand is the output of a lossy STAIRCASE map " +
            "(round-to-nearest against a per-head scale), whose true derivative is zero " +
            "almost everywhere and undefined on the steps. Training through quantization " +
            "means a STRAIGHT-THROUGH ESTIMATOR, which is a training-time fiction chosen " +
            "per recipe (clip range, STE variant) and not a fact about this op — writing " +
            "one in here would be the const-shortcut adjoint the house forbids. It DOES " +
            "have an interpreter arm and StableHLO emission (serving executes it). To " +
            "DIFFERENTIATE a rescale, use the differentiable spelling: MUL by the scale " +
            "tensor (with a CAST if the codes really are a float quantity), which carries " +
            "certified rules for both operands"
    OpKind.CAUSAL_CONV1D, OpKind.GATED_DELTA_RULE ->
        "$layer: $kind is inference-only and has no adjoint and no tangent: its state operand " +
            "is a pool of per-sequence states carried across serving calls and addressed by " +
            "allocator slots, so it is not an intermediate of a training graph. It has an " +
            "interpreter arm and StableHLO emission. To differentiate a linear-attention layer, " +
            "write the recurrence with differentiable ops over one sequence (MATMUL, MUL, ADD, EXP)"
    OpKind.MOE_EXPERTS ->
        "$layer: MOE_EXPERTS is inference-only and has no adjoint and no tangent: its top-k " +
            "routing is piecewise constant in the router logits, so its derivative there is zero " +
            "almost everywhere, and training a mixture of experts needs a routing gradient chosen " +
            "per recipe. It has an interpreter arm and StableHLO emission. To differentiate experts, " +
            "write them with differentiable ops (MATMUL, SILU, MUL) and a routing of your choice"
    OpKind.FP8_MATMUL ->
        "$layer: FP8_MATMUL is inference-only and has no adjoint and no tangent: its operands are " +
            "8-bit codes, rounded before the product. It has an interpreter arm and StableHLO " +
            "emission. To train through an FP8 product, differentiate the bf16 MATMUL it stands for"
    OpKind.NVFP4_MATMUL ->
        "$layer: NVFP4_MATMUL is inference-only and has no adjoint and no tangent: its weight " +
            "operands are 4-bit codes of a lossy staircase map, so the derivative in them is zero " +
            "almost everywhere, and training through quantization needs a straight-through " +
            "estimator chosen per recipe. It has an interpreter arm and StableHLO emission. To " +
            "differentiate a projection, use MATMUL with a float weight"
    OpKind.NVFP4_EMBEDDING ->
        "$layer: NVFP4_EMBEDDING is inference-only and has no adjoint and no tangent: its table " +
            "is 4-bit codes of a lossy staircase map, so the derivative in them is zero almost " +
            "everywhere. It has an interpreter arm and StableHLO emission. To differentiate a " +
            "lookup, use EMBEDDING with a float table"
    OpKind.NGRAM_HASH ->
        "$layer: NGRAM_HASH is inference-only and has no adjoint and no tangent: it maps integer " +
            "token ids to integer embedding rows, so nothing in it is differentiable. It has an " +
            "interpreter arm and StableHLO emission. The embedding lookup it feeds (EMBEDDING) " +
            "carries a gradient for the table"
    OpKind.INDEXER_TOPK ->
        "$layer: INDEXER_TOPK is inference-only and has no adjoint and no tangent: its top-k " +
            "choice of attention chunks is piecewise constant in the scores, so its derivative is " +
            "zero almost everywhere. It has an interpreter arm and StableHLO emission. To " +
            "differentiate sparse attention, pass a fixed mask through differentiable ops"
    OpKind.GATED_RESIDUAL_PREP, OpKind.GATED_RESIDUAL_MIX ->
        "$layer: ${kind.name} is an inference-only fused gated-residual stream kernel with FP8 " +
            "quantization and has no adjoint or tangent. Spell gated residual streams via " +
            "differentiable RMSNorm/MUL/SIGMOID ops for training"
    OpKind.GDN_PREP, OpKind.GDN_OUT_NORM_FP8 ->
        "$layer: ${kind.name} is an inference-only fused GDN prefill kernel with FP8 " +
            "quantization/dequantization and has no adjoint or tangent. Spell GDN via " +
            "differentiable conv/norm/matmul ops for training"
    OpKind.SAMPLE_TOKENS ->
        "$layer: SAMPLE_TOKENS is inference-only and has no adjoint and no tangent: a token drawn " +
            "from the logits is piecewise constant in them. It has an interpreter arm and a CUDA kernel"
    OpKind.MOSAIC_KERNEL ->
        "$layer: MOSAIC_KERNEL is INFERENCE-ONLY (docs/design/TPU_MEGAKERNELS.md) and carries no " +
            "adjoint and no tangent — its body is a serialized Mosaic module, TPU device code " +
            "with no derivative Tlaloc can check, and differentiating its `reference` instead " +
            "would certify a gradient for code that is not what runs on the TPU. It DOES have " +
            "an interpreter arm (the reference) and StableHLO emission (tpu_custom_call). To " +
            "DIFFERENTIATE the computation, differentiate the reference body itself, written as " +
            "DXIR ops, or give the kernel a `vjp` (MosaicKernelAttrs.VJP), its gradient stated " +
            "by its author (reverse mode only)"
    else -> null
}
