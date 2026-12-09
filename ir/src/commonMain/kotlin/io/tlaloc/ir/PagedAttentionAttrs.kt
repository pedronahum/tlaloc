package io.tlaloc.ir

import io.tlaloc.core.DType
import io.tlaloc.core.I32
import io.tlaloc.core.I64

/**
 * The PAGED_ATTENTION operand/attribute convention,
 * shared by every layer that touches the kind (the interpreter, the StableHLO
 * emitter, the renderer's refusal, the cost model). ONE parser, so the layers
 * cannot disagree about what a legal paged attention looks like (the same
 * pattern as [AllReduceAttrs]).
 *
 * Operands (see [OpKind.PAGED_ATTENTION] for the full rationale):
 * ```
 *   0 query      [numSeqs, numHeads, headDim]                    float
 *   1 keyCache   [numBlocks, blockSize, numKvHeads, headDim]     float
 *   2 valueCache [numBlocks, blockSize, numKvHeads, headDim]     float
 *   3 blockTables[numTables, maxBlocksPerSeq]                    integer
 *   4 seqLens    [numSeqs]                                       integer
 *   → out        [numSeqs, numHeads, headDim]                    float
 * ```
 *
 * Each query row has its own length. The block tables are one per row
 * (`numTables == numSeqs`, a decode step), or one per group of
 * `rowsPerTable = numSeqs / numTables` consecutive rows (a prefill chunk:
 * every token of a sequence reads that sequence's pages, each with its own
 * causal length). Row `s` reads table `s / rowsPerTable`. The ratio is
 * derived from the shapes, never an attr, and a `numTables` that does not
 * divide `numSeqs` is refused. A lowering can then gather a sequence's pages
 * once for all its rows instead of once per row.
 *
 * Attributes: `scale: Number` — the softmax temperature, REQUIRED — and
 * `sliding_window: Number`, OPTIONAL: when present the row attends only to
 * its last `sliding_window` positions, `t` in `[seqLen - window, seqLen)`.
 * That is transformers' `kv_idx > q_idx - sliding_window` with the query at
 * `seqLen - 1`: the window counts the query's own position. Both are model
 * config literals, not dims.
 *
 * `ring: Boolean`, OPTIONAL and only with a sliding window: the block table
 * is a RING of the row's pages. Logical block `b` of the row is at column
 * `b % maxBlocksPerSeq`, so the table holds the last
 * `maxBlocksPerSeq * blockSize` positions and a row may be longer than that.
 * The window must fit in the ring (`sliding_window <= maxBlocksPerSeq *
 * blockSize`), and the caller promises that no position in a row's window
 * has been written over by a later one ([io.tlaloc.ir.inference.WindowedKvPool]
 * states when that holds). A sliding layer then reads a table as wide as its
 * ring instead of one as wide as the context.
 *
 * An optional sixth operand, `keep` `[numSeqs, numChunks]` (integer), keeps
 * only some positions of each row: position `t` of row `s` takes part iff
 * `keep[s, t / chunk] != 0`, with `chunk = maxBlocksPerSeq * blockSize /
 * numChunks` (which must divide exactly), on top of the length and window
 * rules. A row must keep at least one of its positions.
 * [OpKind.INDEXER_TOPK] writes such a mask (query-selective sparse attention).
 * Not with `ring`.
 *
 * Every other quantity a paged-attention kernel
 * wants (`blockSize`, `numKvHeads`, the GQA `group`, `maxBlocksPerSeq`) is
 * DERIVED from operand shapes here. The sentinel-dims rule forbids
 * baking dim-derived values into attrs, and derivation additionally makes
 * attr-vs-operand disagreement unrepresentable.
 *
 * REJECTED alternative: `scale` as a sixth (scalar tensor) operand. It would
 * be a runtime value, which reads well — but the scale is a *compile-time
 * literal* of the model config (1/sqrt(headDim), or a config override), a
 * fused kernel needs it as a kernel constant, and a tensor operand would
 * force every claiming recognizer to prove constancy first.
 *
 * GQA: `numHeads` must be a multiple of `numKvHeads`; query head `h` reads kv
 * head `h / group`. Heads are grouped CONTIGUOUSLY per kv head — the
 * `[numSeqs, numKvHeads, group, headDim]` reshape convention. The interpreter
 * and the emitter both spell it that way, and the oracle test pins that they
 * agree with a dense attention built the same way.
 */
object PagedAttentionAttrs {

    /** The parsed, validated shape story. Every field is derived or checked. */
    data class Parsed(
        val numSeqs: Int,
        val numHeads: Int,
        val headDim: Int,
        val numBlocks: Int,
        val blockSize: Int,
        val numKvHeads: Int,
        val maxBlocksPerSeq: Int,
        val scale: Double,
        /** Positions a row attends to, counting its own; null for full causal attention. */
        val slidingWindow: Int? = null,
        /** Block tables: [numSeqs], or fewer when rows share a table. */
        val numTables: Int = numSeqs,
        /** True when the block table is a ring of the row's last [maxContextLen] positions. */
        val ring: Boolean = false,
        /** Positions per entry of the `keep` operand, or null without one. */
        val keepChunk: Int? = null,
        /** A second result, each row's and head's log-sum-exp of its scaled scores ([RETURN_LSE]). */
        val returnLse: Boolean = false,
        /** True when `keep` is bitpacked 32 chunks per I32 word (`[numSeqs, numChunks / 32]`). */
        val keepBitpacked: Boolean = false,
    ) {
        /** The constructor without [ring], as it was before rings (a full-width table). */
        constructor(
            numSeqs: Int,
            numHeads: Int,
            headDim: Int,
            numBlocks: Int,
            blockSize: Int,
            numKvHeads: Int,
            maxBlocksPerSeq: Int,
            scale: Double,
            slidingWindow: Int?,
            numTables: Int,
        ) : this(
            numSeqs, numHeads, headDim, numBlocks, blockSize, numKvHeads, maxBlocksPerSeq, scale,
            slidingWindow, numTables, false,
        )

        /** Consecutive query rows that read one block table: 1 for a decode step. */
        val rowsPerTable: Int get() = numSeqs / numTables

        /** The block table row query row [row] reads. */
        fun tableOf(row: Int): Int = row / rowsPerTable

        /** The first live position of a row whose sequence has [seqLen] positions. */
        fun firstLive(seqLen: Int): Int =
            if (slidingWindow == null) 0 else maxOf(0, seqLen - slidingWindow)

        /** GQA grouping: how many query heads share one kv head. */
        val group: Int get() = numHeads / numKvHeads

        /**
         * The positions the block table covers, which is the dense width the
         * gather-composed reference form materialises: a row's whole context,
         * or with [ring] its last [maxContextLen] positions.
         */
        val maxContextLen: Int get() = maxBlocksPerSeq * blockSize

        /** The table column that holds logical block [block] of a row. */
        fun columnOf(block: Int): Int = if (ring) block % maxBlocksPerSeq else block
    }

    /**
     * Parse and validate [op], refusing loudly with [layer] in the message.
     * Every refusal names the offending shape so a hand-built graph fails with
     * the arity/rank story rather than an array-index crash deep in a walk.
     */
    fun parse(op: DxirOp, layer: String): Parsed {
        require(op.op == OpKind.PAGED_ATTENTION) {
            "$layer: PagedAttentionAttrs.parse called on ${op.op} (a compiler bug)"
        }
        require(op.operands.size == 5 || op.operands.size == 6) {
            "$layer: PAGED_ATTENTION requires 5 operands (query, keyCache, valueCache, " +
                "blockTables, seqLens), or 6 with keep, got ${op.operands.size}"
        }
        val q = op.operands[0].type
        val k = op.operands[1].type
        val v = op.operands[2].type
        val t = op.operands[3].type
        val l = op.operands[4].type

        require(q.rank == 3) { "$layer: PAGED_ATTENTION query must be rank-3 [numSeqs, numHeads, headDim], got ${q.dims}" }
        require(k.rank == 4) {
            "$layer: PAGED_ATTENTION keyCache must be rank-4 " +
                "[numBlocks, blockSize, numKvHeads, headDim], got ${k.dims}"
        }
        require(v.dims == k.dims) {
            "$layer: PAGED_ATTENTION valueCache shape ${v.dims} must match keyCache ${k.dims} " +
                "(the two pools are indexed by the SAME block table)"
        }
        require(t.rank == 2) { "$layer: PAGED_ATTENTION blockTables must be rank-2 [numTables, maxBlocksPerSeq], got ${t.dims}" }
        require(l.rank == 1) { "$layer: PAGED_ATTENTION seqLens must be rank-1 [numSeqs], got ${l.dims}" }
        require(isIntegral(t.dtype)) { "$layer: PAGED_ATTENTION blockTables must be an integer tensor, got ${t.dtype}" }
        require(isIntegral(l.dtype)) { "$layer: PAGED_ATTENTION seqLens must be an integer tensor, got ${l.dtype}" }

        val numSeqs = q.dims[0]
        val numHeads = q.dims[1]
        val headDim = q.dims[2]
        val numBlocks = k.dims[0]
        val blockSize = k.dims[1]
        val numKvHeads = k.dims[2]
        val maxBlocksPerSeq = t.dims[1]

        require(k.dims[3] == headDim) {
            "$layer: PAGED_ATTENTION keyCache headDim ${k.dims[3]} must match query headDim $headDim"
        }
        require(t.dims[0] >= 1 && numSeqs % t.dims[0] == 0) {
            "$layer: PAGED_ATTENTION blockTables has ${t.dims[0]} rows but query has $numSeqs rows; " +
                "the tables must be one per row or one per equal group of consecutive rows"
        }
        require(l.dims[0] == numSeqs) {
            "$layer: PAGED_ATTENTION seqLens has ${l.dims[0]} entries but query has $numSeqs sequences"
        }
        require(numKvHeads > 0 && numHeads % numKvHeads == 0) {
            "$layer: PAGED_ATTENTION numHeads $numHeads must be a positive multiple of " +
                "numKvHeads $numKvHeads (GQA grouping is derived, never an attr)"
        }
        require(blockSize > 0 && numBlocks > 0 && maxBlocksPerSeq > 0) {
            "$layer: PAGED_ATTENTION needs positive numBlocks/blockSize/maxBlocksPerSeq, " +
                "got $numBlocks/$blockSize/$maxBlocksPerSeq"
        }
        require(op.type.dims == q.dims) {
            "$layer: PAGED_ATTENTION result shape ${op.type.dims} must match the query shape ${q.dims}"
        }
        val returnLse = op.attrs[RETURN_LSE]?.let { f ->
            require(f is Boolean) { "$layer: PAGED_ATTENTION '$RETURN_LSE' must be a Boolean, got $f" }
            f
        } ?: false
        if (returnLse) {
            require(op.types.size == 2 && op.types[1] == DxirType(io.tlaloc.core.F32, listOf(numSeqs, numHeads))) {
                "$layer: PAGED_ATTENTION with '$RETURN_LSE' returns the output and f32 [$numSeqs, $numHeads], got ${op.types}"
            }
            for (a in listOf(SLIDING_WINDOW, RING, FUSED_KERNEL)) {
                require(a !in op.attrs) { "$layer: PAGED_ATTENTION '$RETURN_LSE' is for full-attention tables, without '$a'" }
            }
            require(op.operands.size == 5) { "$layer: PAGED_ATTENTION '$RETURN_LSE' takes no keep operand" }
        } else {
            require(op.types.size == 1) { "$layer: PAGED_ATTENTION returns one result without '$RETURN_LSE', got ${op.types}" }
        }

        val scale = (op.attrs["scale"] as? Number)?.toDouble()
            ?: error(
                "$layer: PAGED_ATTENTION requires a 'scale' attr (the softmax temperature — " +
                    "typically 1/sqrt(headDim)); got ${op.attrs["scale"]}",
            )
        require(scale.isFinite()) { "$layer: PAGED_ATTENTION scale must be finite, got $scale" }
        for (forbidden in listOf("block_size", "blockSize", "num_kv_heads", "numKvHeads")) {
            require(forbidden !in op.attrs) {
                "$layer: PAGED_ATTENTION attr '$forbidden' is refused by name — it is derived " +
                    "from keyCache's shape ${k.dims}, and the house sentinel-dims rule forbids " +
                    "baking a dim-derived value into an attr that could then disagree with it"
            }
        }

        val window = op.attrs[SLIDING_WINDOW]?.let { w ->
            val n = (w as? Number)
                ?: error("$layer: PAGED_ATTENTION '$SLIDING_WINDOW' must be a number, got $w")
            require(n.toDouble() == n.toInt().toDouble() && n.toInt() >= 1) {
                "$layer: PAGED_ATTENTION '$SLIDING_WINDOW' must be a whole number >= 1, got $w"
            }
            n.toInt()
        }

        val ring = op.attrs[RING]?.let { f ->
            require(f is Boolean) { "$layer: PAGED_ATTENTION '$RING' must be a Boolean, got $f" }
            f
        } ?: false
        if (ring) {
            require(window != null) {
                "$layer: PAGED_ATTENTION '$RING' needs a '$SLIDING_WINDOW': a row reads its whole " +
                    "context, and a ring holds only its last ${maxBlocksPerSeq * blockSize} positions"
            }
            require(window <= maxBlocksPerSeq * blockSize) {
                "$layer: PAGED_ATTENTION ring of $maxBlocksPerSeq pages of $blockSize holds " +
                    "${maxBlocksPerSeq * blockSize} positions, fewer than the sliding window $window"
            }
        }

        val keepBitpacked = (op.attrs[KEEP_BITPACKED] as? Boolean) ?: false
        val keepChunk = if (op.operands.size == 6) {
            val kt = op.operands[5].type
            require(kt.rank == 2 && kt.dims[0] == numSeqs && isIntegral(kt.dtype)) {
                "$layer: PAGED_ATTENTION keep must be an integer [$numSeqs, numChunks], got ${kt.dtype}${kt.dims}"
            }
            val ctx = maxBlocksPerSeq * blockSize
            val numChunks = if (keepBitpacked) {
                require(kt.dtype == I32) { "$layer: PAGED_ATTENTION '$KEEP_BITPACKED' requires I32 keep, got ${kt.dtype}" }
                kt.dims[1] * 32
            } else {
                kt.dims[1]
            }
            require(numChunks >= 1 && ctx % numChunks == 0) {
                "$layer: PAGED_ATTENTION keep has $numChunks chunks, which do not divide the $ctx positions"
            }
            require(!ring) { "$layer: PAGED_ATTENTION keep is not read with '$RING'" }
            ctx / numChunks
        } else {
            require(!keepBitpacked) { "$layer: PAGED_ATTENTION '$KEEP_BITPACKED' requires a 6th keep operand" }
            null
        }

        return Parsed(
            numSeqs = numSeqs,
            numHeads = numHeads,
            headDim = headDim,
            numBlocks = numBlocks,
            blockSize = blockSize,
            numKvHeads = numKvHeads,
            maxBlocksPerSeq = maxBlocksPerSeq,
            scale = scale,
            slidingWindow = window,
            numTables = t.dims[0],
            ring = ring,
            keepChunk = keepChunk,
            returnLse = returnLse,
            keepBitpacked = keepBitpacked,
        )
    }

    /**
     * `return_lse = true`: a second result, f32 `[numSeqs, numHeads]`, each row's and head's
     * `log(sum_t exp(scale q.k_t))` over its live positions (-inf, with an output of 0, for a
     * row with none). Attention over several slices of a context merges from the slices'
     * outputs and log-sum-exps: `lse = log(sum_i exp(lse_i))`, `out = sum_i exp(lse_i - lse)
     * out_i` ([io.tlaloc.ir.inference.ContextParallel]), as decode context parallelism does
     * across devices. Full-attention tables only.
     */
    const val RETURN_LSE: String = "return_lse"

    /** The attr key of the optional sliding window. */
    const val SLIDING_WINDOW: String = "sliding_window"

    /** The attr key of the optional ring flag. */
    const val RING: String = "ring"

    /**
     * Boolean: run the op as the fused paged-attention kernel
     * (`tlaloc_paged_attention`, a CUDA typed-FFI custom call registered by
     * `libtlaloc_kernels.so`) where it can, instead of XLA's gather-composed
     * form. The arithmetic is the same; the interpreters ignore it.
     */
    const val FUSED_KERNEL: String = "fused_kernel"

    /**
     * Boolean, with [FUSED_KERNEL]: prefill rows (the kernel's prefill form) take
     * the queries and probabilities as single f16 values, FlashAttention's
     * precision, at twice the rate of the default form, which keeps about 22 bits
     * of each (a high and a low f16 part). The keys and values of an e4m3fn pool
     * are exact either way. The interpreters ignore it.
     */
    const val PREFILL_F16: String = "prefill_f16"

    /** Boolean: the 6th `keep` operand is bitpacked 32 chunks per I32 word (`[numSeqs, numChunks / 32]`). */
    const val KEEP_BITPACKED: String = "keep_bitpacked"

    private fun isIntegral(d: DType): Boolean = d == I32 || d == I64
}
