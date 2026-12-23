package io.tlaloc.runtime.pjrt

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirOp
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.IndexerTopkAttrs
import io.tlaloc.ir.OpKind
import io.tlaloc.runtime.pjrt.ffm.PjrtFfiRegistry
import io.tlaloc.stablehlo.toStablehlo
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * NemoChonk's DSA selection on the device: INDEXER_TOPK with the per-head weights at
 * chunk = 1 (token-level), both the XLA form and the CUDA kernel `tlaloc_indexer_topk`
 * (the weight applies AFTER the relu), against the reference's keep masks — mixed
 * lengths, ties at zero, negative weights, the bf16 tensor-core scorer (>= 128 query
 * rows) and the 12-bit fast select (C >= 4096).
 */
class PjrtDsaIndexerTopkTest {
    private val heads = 4
    private val d = 16
    private val bs = 16

    private val library = java.nio.file.Path.of("..", "triton", "backends", "tlaloc", "libtlaloc_kernels.so").toAbsolutePath().normalize()

    private fun registered(): Boolean {
        if (!TestBackend.deviceAvailable || TestBackend.isTpu || !java.nio.file.Files.isRegularFile(library)) return false
        PjrtFfiRegistry.registerNativeLibrary(PjrtBinaries.requireCudaPlugin("PjrtDsaIndexerTopkTest"), library)
        return true
    }

    private fun fn(rows: Int, numBlocks: Int, tables: Int, width: Int, topK: Int, fused: Boolean): DxirFunction =
        DxirBuilder.function("dsaTopk") {
            val q = param("q", DxirType(F32, listOf(rows, heads, d)))
            val k = param("keys", DxirType(F32, listOf(numBlocks, bs, 1, d)))
            val t = param("tables", DxirType(I32, listOf(tables, width)))
            val l = param("lens", DxirType(I32, listOf(rows)))
            val w = param("weights", DxirType(F32, listOf(rows, heads)))
            val attrs = buildMap<String, Any> {
                put("chunk", 1); put("top_k", topK); put("scale", 0.25)
                if (fused) put(IndexerTopkAttrs.FUSED_KERNEL, true)
            }
            listOf(op(OpKind.INDEXER_TOPK, listOf(q, k, t, l, w), DxirType(I32, listOf(rows, width * bs)), attrs))
        }

    private fun case(rows: Int, tables: Int, width: Int, topK: Int, lens: IntArray, seed: Int) {
        val numBlocks = 1 + tables * width
        val rnd = Random(seed)
        val q = FloatArray(rows * heads * d) { rnd.nextFloat() - 0.5f }
        val keys = FloatArray(numBlocks * bs * d) { rnd.nextFloat() - 0.5f }
        val w = FloatArray(rows * heads) { 2f * rnd.nextFloat() - 1f }
        val table = IntArray(tables * width) { 1 + (it * 7) % (numBlocks - 1) }
        val plain = fn(rows, numBlocks, tables, width, topK, false)
        val fused = fn(rows, numBlocks, tables, width, topK, true)
        assertTrue("tlaloc_indexer_topk" in fused.toStablehlo(), "the weighted form must emit the CUDA kernel")
        val p = IndexerTopkAttrs.parse(plain.returns[0] as DxirOp, "test")
        val want = IndexerTopkAttrs.reference(p, q, keys, table, lens, w)
        TestBackend.session().use { s ->
            val xla = s.runOnHost(plain, listOf(q, keys, table, lens, w))[0] as IntArray
            assertContentEquals(want, xla, "XLA form: rows=$rows seed=$seed")
            val kernel = s.runOnHost(fused, listOf(q, keys, table, lens, w))[0] as IntArray
            assertContentEquals(want, kernel, "CUDA kernel: rows=$rows seed=$seed")
        }
    }

    @Test
    fun theWeightedTokenLevelSelectionRunsOnTheDeviceAsTheReference() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        case(rows = 6, tables = 2, width = 4, topK = 5, lens = intArrayOf(0, 7, 31, 64, 17, 48), seed = 1)
        case(rows = 6, tables = 2, width = 4, topK = 100, lens = intArrayOf(0, 7, 31, 64, 17, 48), seed = 2)
        case(rows = 8, tables = 1, width = 8, topK = 20, lens = IntArray(8) { 100 + it }, seed = 3)
        // Prefill rows sharing one table.
        case(rows = 32, tables = 1, width = 16, topK = 20, lens = IntArray(32) { 100 + it }, seed = 4)
        // C = 4096: the 12-bit fast select, negative scores included.
        case(rows = 4, tables = 1, width = 256, topK = 64, lens = intArrayOf(0, 1000, 3000, 4096), seed = 6)
    }

    @Test
    fun theBf16ScorerWeightsTheHeadsAfterTheRelu() {
        assumeTrue(registered(), "no CUDA device or no libtlaloc_kernels.so (triton/build_backend.sh)")
        // >= 128 query rows run the bf16 tensor-core scorer: q/k round to bf16, so a
        // near-tie at the top-k threshold can flip a chunk. The kept COUNT is exact and
        // the mask overlaps the f32 reference's almost entirely — a wrong weight order
        // (before the relu) would change the scores by O(1) and flip most selections.
        val rows = 128; val tables = 1; val width = 16; val topK = 20
        val numBlocks = 1 + width
        val C = width * bs
        val rnd = Random(5)
        val q = FloatArray(rows * heads * d) { rnd.nextFloat() - 0.5f }
        val keys = FloatArray(numBlocks * bs * d) { rnd.nextFloat() - 0.5f }
        val w = FloatArray(rows * heads) { 2f * rnd.nextFloat() - 1f }
        val table = IntArray(width) { 1 + it }
        val lens = IntArray(rows) { 100 + it % 100 }
        val fused = fn(rows, numBlocks, tables, width, topK, true)
        val plain = fn(rows, numBlocks, tables, width, topK, false)
        assertTrue("tlaloc_indexer_topk" in fused.toStablehlo(), "the weighted form must emit the CUDA kernel")
        val p = IndexerTopkAttrs.parse(plain.returns[0] as DxirOp, "test")
        val want = IndexerTopkAttrs.reference(p, q, keys, table, lens, w)
        TestBackend.session().use { s ->
            val keep = s.runOnHost(fused, listOf(q, keys, table, lens, w))[0] as IntArray
            var minOverlap = 1.0
            for (r in 0 until rows) {
                val cnt = (0 until C).count { keep[r * C + it] == 1 }
                assertEquals(minOf(topK, lens[r]), cnt, "row $r kept count")
                val agree = (0 until C).count { keep[r * C + it] == want[r * C + it] }
                minOverlap = minOf(minOverlap, agree.toDouble() / C)
            }
            println("[pjrt-dsa-topk] bf16 scorer: min per-row mask overlap with the f32 reference $minOverlap")
            assertTrue(minOverlap >= 0.90, "bf16 scorer mask overlap $minOverlap — the weights apply after the relu")
        }
    }
}
