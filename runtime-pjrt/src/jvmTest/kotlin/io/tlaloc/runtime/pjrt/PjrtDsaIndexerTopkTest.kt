package io.tlaloc.runtime.pjrt

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.DxirBuilder
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.DxirOp
import io.tlaloc.ir.DxirType
import io.tlaloc.ir.IndexerTopkAttrs
import io.tlaloc.ir.OpKind
import io.tlaloc.stablehlo.toStablehlo
import org.junit.jupiter.api.Assumptions.assumeTrue
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

/**
 * NemoChonk's DSA selection on the device: INDEXER_TOPK with the per-head weights
 * at chunk = 1 (token-level), the XLA form against the reference's keep masks —
 * mixed lengths, ties at zero, negative weights. The CUDA kernel sums the heads
 * uniformly, so the weighted form must NOT emit it even when asked.
 */
class PjrtDsaIndexerTopkTest {
    private val heads = 4
    private val d = 16
    private val bs = 16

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
        assertTrue("tlaloc_indexer_topk" !in fused.toStablehlo(), "the weighted form must stay in the XLA form")
        val p = IndexerTopkAttrs.parse(plain.returns[0] as DxirOp, "test")
        val want = IndexerTopkAttrs.reference(p, q, keys, table, lens, w)
        TestBackend.session().use { s ->
            val got = s.runOnHost(plain, listOf(q, keys, table, lens, w))[0] as IntArray
            assertContentEquals(want, got, "rows=$rows seed=$seed")
        }
    }

    @Test
    fun theWeightedTokenLevelSelectionRunsOnTheDeviceAsTheReference() {
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        case(rows = 6, tables = 2, width = 4, topK = 5, lens = intArrayOf(0, 7, 31, 64, 17, 48), seed = 1)
        case(rows = 6, tables = 2, width = 4, topK = 100, lens = intArrayOf(0, 7, 31, 64, 17, 48), seed = 2)
        case(rows = 8, tables = 1, width = 8, topK = 20, lens = IntArray(8) { 100 + it }, seed = 3)
        // Prefill rows sharing one table (ctx = 16 * 16 = 256 >= the longest row).
        case(rows = 32, tables = 1, width = 16, topK = 20, lens = IntArray(32) { 100 + it }, seed = 4)
    }
}
