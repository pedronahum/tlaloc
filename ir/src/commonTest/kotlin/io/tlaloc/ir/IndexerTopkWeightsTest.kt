package io.tlaloc.ir

import io.tlaloc.core.F32
import io.tlaloc.core.I32
import io.tlaloc.ir.passes.DxirInterpreter
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

/**
 * INDEXER_TOPK's per-head weights (NemoChonk's DSA): the `chunk = 1` token-level
 * selection weights each head's relu'd dot BEFORE the sum — a negative weight
 * suppresses a head's positive dot, which folding the weight into the query
 * (relu(w·dot) instead of w·relu(dot)) would not. Against the reference: mixed
 * lengths, ties at zero, negative weights, and the uniform (no-weights) form
 * unchanged.
 */
class IndexerTopkWeightsTest {
    private val heads = 4
    private val d = 16
    private val bs = 16

    private fun fn(rows: Int, numBlocks: Int, tables: Int, width: Int, topK: Int, weights: Boolean): DxirFunction =
        DxirBuilder.function("topk") {
            val q = param("q", DxirType(F32, listOf(rows, heads, d)))
            val k = param("keys", DxirType(F32, listOf(numBlocks, bs, 1, d)))
            val t = param("tables", DxirType(I32, listOf(tables, width)))
            val l = param("lens", DxirType(I32, listOf(rows)))
            val operands = buildList {
                add(q); add(k); add(t); add(l)
                if (weights) add(param("weights", DxirType(F32, listOf(rows, heads))))
            }
            listOf(
                op(
                    OpKind.INDEXER_TOPK, operands, DxirType(I32, listOf(rows, width * bs)),
                    mapOf("chunk" to 1, "top_k" to topK, "scale" to 0.25),
                ),
            )
        }

    private fun case(rows: Int, tables: Int, width: Int, topK: Int, lens: IntArray, seed: Int, weights: Boolean) {
        val numBlocks = 1 + tables * width
        val rnd = Random(seed)
        val q = FloatArray(rows * heads * d) { rnd.nextFloat() - 0.5f }
        val keys = FloatArray(numBlocks * bs * d) { rnd.nextFloat() - 0.5f }
        val w = FloatArray(rows * heads) { 2f * rnd.nextFloat() - 1f }
        val table = IntArray(tables * width) { 1 + (it * 7) % (numBlocks - 1) }
        val plain = fn(rows, numBlocks, tables, width, topK, weights)
        val p = IndexerTopkAttrs.parse(plain.returns[0] as DxirOp, "test")
        val want = IndexerTopkAttrs.reference(p, q, keys, table, lens, if (weights) w else null)
        val ins = buildList {
            add(q); add(keys)
            add(FloatArray(table.size) { table[it].toFloat() })
            add(FloatArray(rows) { lens[it].toFloat() })
            if (weights) add(w)
        }
        val got = DxirInterpreter.evalFunction(plain, ins)[0]
        assertContentEquals(want, IntArray(got.size) { got[it].toInt() }, "rows=$rows seed=$seed weights=$weights")
    }

    @Test
    fun weightedTokenLevelSelectionMatchesTheReference() {
        // Mixed lengths (empty, partial page, full), top_k below and above the complete count.
        case(rows = 6, tables = 2, width = 4, topK = 5, lens = intArrayOf(0, 7, 31, 64, 17, 48), seed = 1, weights = true)
        case(rows = 6, tables = 2, width = 4, topK = 100, lens = intArrayOf(0, 7, 31, 64, 17, 48), seed = 2, weights = true)
        case(rows = 8, tables = 1, width = 8, topK = 20, lens = IntArray(8) { 100 + it }, seed = 3, weights = true)
        // The uniform form is unchanged.
        case(rows = 6, tables = 2, width = 4, topK = 5, lens = intArrayOf(0, 7, 31, 64, 17, 48), seed = 4, weights = false)
    }

    @Test
    fun theWeightAppliesAfterTheReluNotBefore() {
        // One query row, two context tokens, top_k = 1, weights [-0.5, 1, 0, 0]:
        //   token 0: head 0 dot -4 (anti-aligned), head 1 dot +1
        //   token 1: head 0 dot +3, head 1 dot +3
        // relu-then-weight:  token 0 = 0 + 1 = 1,   token 1 = -1.5 + 3 = 1.5 → keep token 1.
        // weight-then-relu:  token 0 = 2 + 1 = 3,   token 1 = 0 + 3 = 3     → tie, keep token 0.
        // The kept token flips, so the mask pins the order.
        val rows = 1; val width = 1; val numBlocks = 2
        val q = FloatArray(heads * d)
        val keys = FloatArray(numBlocks * bs * d)
        q[0] = 1f          // head 0 = e0
        q[d + 1] = 1f      // head 1 = e1
        keys[bs * d + 0] = -4f; keys[bs * d + 1] = 1f   // page 1, position 0
        keys[bs * d + d + 0] = 3f; keys[bs * d + d + 1] = 3f // page 1, position 1
        val w = floatArrayOf(-0.5f, 1f, 0f, 0f)
        val plain = fn(rows, numBlocks, 1, width, topK = 1, weights = true)
        val got = DxirInterpreter.evalFunction(
            plain,
            listOf(q, keys, floatArrayOf(1f), floatArrayOf(2f), w),
        )[0]
        // keep [1, ctx=16]: only token 1 (column 1) is kept.
        assertTrue(got[1] == 1f && got[0] == 0f, "relu-then-weight keeps token 1; got ${got.take(4)}")
        val p = IndexerTopkAttrs.parse(plain.returns[0] as DxirOp, "test")
        val want = IndexerTopkAttrs.reference(p, q, keys, intArrayOf(1), intArrayOf(2), w)
        assertContentEquals(want, IntArray(got.size) { got[it].toInt() })
    }
}
