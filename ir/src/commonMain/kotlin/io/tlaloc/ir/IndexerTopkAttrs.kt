package io.tlaloc.ir

import io.tlaloc.core.I32
import io.tlaloc.core.I64

/**
 * [OpKind.INDEXER_TOPK]'s operands and attributes, one parser for every layer
 * that touches the kind, and the selection both interpreters run.
 * ```
 *   0 query       [R, H, D]                        float: the indexer's queries
 *   1 chunkKeys   [numBlocks, blockSize, 1, D]     float: a chunk's key at the slot of its last position
 *   2 blockTables [numTables, maxBlocksPerSeq]     integer
 *   3 seqLens     [R]                              integer
 *   4 weights     [R, H]                           float, optional: per-head score weights
 *   -> keep       [R, maxBlocksPerSeq * blockSize / chunk]   I32
 * attrs: chunk: Int (divides blockSize), top_k: Int (>= 1), scale: Number,
 *        fused_kernel: Boolean (optional, [FUSED_KERNEL])
 * ```
 * The positions of a row are cut into chunks of `chunk`; with `L = seqLens[r]`
 * the first `L / chunk` are complete. A complete chunk `c` scores
 * `scale * sum over heads h of w[r, h] * relu(query[r, h] · chunkKeys[position c * chunk + chunk - 1])`
 * (`w = 1` without the weights operand), and the `top_k` highest are kept (all
 * of them when there are no more; equal scores keep the lower chunk). The
 * incomplete chunk at the end, when `L % chunk != 0`, is kept too. `keep` is 1
 * for a kept chunk and 0 for the others, and is what [OpKind.PAGED_ATTENTION]'s
 * keep operand reads. That is transformers' `Qwen4ExpTextQSAIndexer`
 * (query-selective sparse attention): the chunk keys are its pooled block keys,
 * the mean of the chunk's keys normalized and rotated at the chunk's first
 * position, which the graph computes and writes where the chunk ends.
 *
 * NemoChonk's DSA (DeepSeek-V3.2 style) is the `chunk = 1` form with weights:
 * the keys are the per-token indexer keys (`k_norm(wk(x))`, no RoPE), and
 * `weights` the `weights_proj` output — the per-head weighting after the relu
 * is what the uniform Qwen4 sum cannot express.
 *
 * Rows share block tables as [PagedAttentionAttrs] rows do: row `r` reads
 * table `r / (R / numTables)`.
 */
object IndexerTopkAttrs {

    /**
     * Boolean attr: emit the CUDA kernel `tlaloc_indexer_topk` (triton/kernels/indexer.cu)
     * where it applies (f32 queries and keys, at most [KERNEL_MAX_HEADS] heads of at most
     * [KERNEL_MAX_DIM]); the XLA form otherwise.
     */
    const val FUSED_KERNEL: String = "fused_kernel"

    /** The most heads the kernel takes. */
    const val KERNEL_MAX_HEADS: Int = 8

    /** The largest head dim the kernel takes. */
    const val KERNEL_MAX_DIM: Int = 256

    /**
     * Boolean attr: bitpack the `keep` mask 32 chunks per I32 word (`[R, chunks / 32]`, bit `c & 31`
     * of word `c >> 5` is 1 iff chunk `c` is kept). Requires `chunks % 32 == 0`.
     */
    const val BITPACKED: String = "bitpacked"

    data class Parsed(
        val rows: Int,
        val heads: Int,
        val dim: Int,
        val numBlocks: Int,
        val blockSize: Int,
        val numTables: Int,
        val maxBlocksPerSeq: Int,
        val chunk: Int,
        val topK: Int,
        val scale: Double,
        val bitpacked: Boolean = false,
        /** Whether operand 4, the per-head `weights [R, H]`, is present (NemoChonk's DSA). */
        val hasWeights: Boolean = false,
    ) {
        val rowsPerTable: Int get() = rows / numTables
        val chunks: Int get() = maxBlocksPerSeq * blockSize / chunk
        val keepCols: Int get() = if (bitpacked) chunks / 32 else chunks
    }

    fun parse(op: DxirOp, layer: String): Parsed {
        require(op.op == OpKind.INDEXER_TOPK) { "$layer: IndexerTopkAttrs.parse called on ${op.op}" }
        require(op.operands.size == 4 || op.operands.size == 5) {
            "$layer: INDEXER_TOPK takes 4 operands (query, chunkKeys, blockTables, seqLens), " +
                "or 5 with the per-head weights, got ${op.operands.size}"
        }
        val (q, k, t, l) = op.operands.map { it.type }
        require(q.rank == 3) { "$layer: INDEXER_TOPK query must be [R, H, D], got ${q.dims}" }
        val (rows, heads, dim) = q.dims
        val hasWeights = op.operands.size == 5
        if (hasWeights) {
            val w = op.operands[4].type
            require(w.dtype == io.tlaloc.core.F32 && w.dims == listOf(rows, heads)) {
                "$layer: INDEXER_TOPK weights must be f32 [$rows, $heads], got ${w.dtype}${w.dims}"
            }
        }
        require(k.rank == 4 && k.dims[2] == 1 && k.dims[3] == dim) {
            "$layer: INDEXER_TOPK chunkKeys must be [numBlocks, blockSize, 1, $dim], got ${k.dims}"
        }
        require(t.rank == 2 && (t.dtype == I32 || t.dtype == I64)) { "$layer: INDEXER_TOPK blockTables must be an integer [numTables, maxBlocksPerSeq], got ${t.dtype}${t.dims}" }
        require(l.rank == 1 && l.dims[0] == rows && (l.dtype == I32 || l.dtype == I64)) {
            "$layer: INDEXER_TOPK seqLens must be an integer [$rows], got ${l.dtype}${l.dims}"
        }
        require(t.dims[0] >= 1 && rows % t.dims[0] == 0) {
            "$layer: INDEXER_TOPK has ${t.dims[0]} block tables for $rows rows; one per row or per equal group of rows"
        }
        val chunk = (op.attrs["chunk"] as? Number)?.toInt() ?: error("$layer: INDEXER_TOPK needs a 'chunk' attr")
        val topK = (op.attrs["top_k"] as? Number)?.toInt() ?: error("$layer: INDEXER_TOPK needs a 'top_k' attr")
        val scale = (op.attrs["scale"] as? Number)?.toDouble() ?: error("$layer: INDEXER_TOPK needs a 'scale' attr")
        val blockSize = k.dims[1]
        require(chunk >= 1 && blockSize % chunk == 0) { "$layer: INDEXER_TOPK chunk $chunk must divide the block size $blockSize" }
        require(topK >= 1 && scale.isFinite()) { "$layer: INDEXER_TOPK top_k must be >= 1 and scale finite, got $topK and $scale" }
        val bitpacked = (op.attrs[BITPACKED] as? Boolean) ?: false
        val p = Parsed(rows, heads, dim, k.dims[0], blockSize, t.dims[0], t.dims[1], chunk, topK, scale, bitpacked, hasWeights)
        if (bitpacked) {
            require(p.chunks % 32 == 0) { "$layer: INDEXER_TOPK bitpacked requires chunks (${p.chunks}) divisible by 32" }
        }
        require(op.type.dtype == I32 && op.type.dims == listOf(rows, p.keepCols)) {
            "$layer: INDEXER_TOPK result must be I32 [$rows, ${p.keepCols}], got ${op.type.dtype}${op.type.dims}"
        }
        return p
    }

    /**
     * The keep mask (`[R, keepCols]` row-major, 0/1 or 32-bit bitmask when bitpacked), with
     * scores summed in doubles. [weights] (`[R, H]`, or null for the uniform Qwen4 sum)
     * scales each head's relu'd dot before the sum (NemoChonk's DSA).
     */
    fun reference(
        p: Parsed,
        query: FloatArray,
        chunkKeys: FloatArray,
        blockTables: IntArray,
        seqLens: IntArray,
        weights: FloatArray? = null,
    ): IntArray {
        require((weights != null) == p.hasWeights) { "INDEXER_TOPK: weights present iff the op carries them" }
        val keep = IntArray(p.rows * p.keepCols)
        val scores = DoubleArray(p.chunks)
        fun setKeep(r: Int, c: Int) {
            if (p.bitpacked) {
                val idx = r * p.keepCols + (c ushr 5)
                keep[idx] = keep[idx] or (1 shl (c and 31))
            } else {
                keep[r * p.chunks + c] = 1
            }
        }
        for (r in 0 until p.rows) {
            val len = seqLens[r]
            require(len in 0..p.maxBlocksPerSeq * p.blockSize) {
                "INDEXER_TOPK: seqLens[$r] = $len is outside [0, ${p.maxBlocksPerSeq * p.blockSize}]"
            }
            val table = r / p.rowsPerTable
            val complete = len / p.chunk
            for (c in 0 until complete) {
                val pos = c * p.chunk + p.chunk - 1
                val page = blockTables[table * p.maxBlocksPerSeq + pos / p.blockSize]
                require(page in 0 until p.numBlocks) { "INDEXER_TOPK: blockTables[$table] names page $page of ${p.numBlocks}" }
                val kOff = (page * p.blockSize + pos % p.blockSize) * p.dim
                var s = 0.0
                for (h in 0 until p.heads) {
                    val qOff = (r * p.heads + h) * p.dim
                    var dot = 0.0
                    for (j in 0 until p.dim) dot += query[qOff + j].toDouble() * chunkKeys[kOff + j]
                    if (dot > 0) s += (weights?.get(r * p.heads + h)?.toDouble() ?: 1.0) * dot
                }
                scores[c] = s * p.scale
            }
            val order = (0 until complete).sortedWith(compareByDescending<Int> { scores[it] }.thenBy { it })
            for (c in order.take(p.topK)) setKeep(r, c)
            if (len % p.chunk != 0) setKeep(r, complete)
        }
        return keep
    }
}
