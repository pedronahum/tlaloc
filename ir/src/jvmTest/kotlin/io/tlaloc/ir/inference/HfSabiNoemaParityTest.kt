package io.tlaloc.ir.inference

import io.tlaloc.core.F32
import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import io.tlaloc.ir.DxirFunction
import io.tlaloc.ir.passes.DxirInterpreter
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Sabi-Noema-1.5's LoopRes recurrent core against the oracle on a tiny random
 * checkpoint committed with it (`tiny_sabi_noema/`, written by
 * `harness/python/sabi_noema_fixture.py`): a dense qwen3_5 backbone of 16
 * hybrid layers whose core (layers 4..11, two superblocks of 4) runs twice,
 * the second pass routed by the FP32 adapter over its own KV and DeltaNet
 * state pools. The oracle drives transformers' own Qwen3_5 layers through
 * the schedule published in the checkpoint's vllm-loopres plugin, one
 * DynamicCache per pass (A_FULL).
 *
 * Two prompts, greedy: the ids are the oracle's and every logit of every
 * step is within [TOL] of its. A control builds the same checkpoint WITHOUT
 * the adapter and checks the logits move — the loop is not silently dropped.
 */
class HfSabiNoemaParityTest {

    private val dir: Path = Path.of(javaClass.getResource("tiny_sabi_noema/config.json")!!.toURI()).parent
    private val fixture = parseJson(Files.readString(dir.resolve("greedy.json"))) as JsonObject

    @Test
    fun theTinyCheckpointReadsAsQwen35WithLoopRes() {
        HfCheckpoint.open(dir).use { ckpt ->
            val c = ckpt.config
            assertEquals(HfModelFamily.Qwen3_5, c.family)
            val lr = c.loopRes!!
            assertEquals(LoopResConfig(loopStart = 4, loopEnd = 12, numLoops = 2, maxLoops = 3, numHeads = 8, queryRank = 8, window = 2), lr)
            assertEquals(2, lr.numSuperblocks)
            assertEquals(3, lr.numSites)
            assertEquals(7, lr.keyIds)
            // The router's tensors are mapped (5 + 2 per site; the released model's 9 sites give 23); nothing else is left over.
            assertEquals(emptyList(), ckpt.verifyInventory())
            assertEquals(11, HfDecoderNames.loopResRoles(lr).size)
            // The adapter's tensors are BF16 in the file and staged F32.
            val e = ckpt.entry(DecoderWeightRole.LoopRes(LoopResPart.K_LOOP))
            assertEquals("BF16", e.wireDType)
            assertEquals(listOf(7, 32), e.dims)
        }
    }

    @Test
    fun theRouterSourceTableMatchesTheReference() {
        val lr = LoopResConfig(loopStart = 16, loopEnd = 48, numLoops = 2, maxLoops = 3, numHeads = 8, queryRank = 128, window = 2)
        // Pass 2, site 0: prelude + pass 1's eight superblocks.
        val (keys0, kids0, rids0) = lr.sources(2, 0)
        assertEquals(listOf("pre") + (0 until 8).map { "1_$it" }, keys0)
        assertContentEquals(intArrayOf(0) + IntArray(8) { it + 1 }, kids0)
        assertContentEquals(intArrayOf(0) + IntArray(8) { it + 9 }, rids0)
        // Pass 2, site 3: adds the current pass's superblocks 0..2.
        val (keys3, kids3, rids3) = lr.sources(2, 3)
        assertEquals(keys0 + listOf("2_0", "2_1", "2_2"), keys3)
        assertContentEquals(kids0 + intArrayOf(9, 10, 11), kids3)
        assertContentEquals(rids0 + intArrayOf(1, 2, 3), rids3)
        // The exit site reads every superblock of both passes.
        val (keysX, _, _) = lr.sources(2, 8)
        assertEquals(keys0 + (0 until 8).map { "2_$it" }, keysX)
        assertEquals(17, keysX.size)
    }

    @Test
    fun greedyDecodingMatchesTheOracleLogitForLogit() {
        val (config, weights) = HfCheckpoint.open(dir).use { ckpt ->
            val c = ckpt.config.copy(weightDType = F32)
            c to HfStagedWeights.stage(ckpt, c)
        }
        val bs = 4
        val context = 32
        val model = config.toDecodeModelShape(numBlocks = 1 + context / bs, blockSize = bs, stateSlots = 2)
        fun build(kind: DecodeGraphKind): DxirFunction =
            HfDecoderGraph.build(HfDecoderGraph.spec(config, model, DecodeBucket(1, context), kind), config)
        val prefill = build(DecodeGraphKind.PREFILL)
        val decode = build(DecodeGraphKind.DECODE)
        val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context))
        // Pass 2's pools are extra pools: 2 per core layer, state for GDN, KV for attention.
        assertEquals(2 * 8, spec.extraPools.size)
        assertTrue(spec.extraPools.all { (name, _, _) -> name.endsWith("P2") })
        val poolTypes = spec.inputs.filter { it.role == DecodeSlotRole.KV_POOL_IN || it.role == DecodeSlotRole.STATE_POOL_IN }.map { it.type }
        var worst = 0.0
        for (p in (fixture["prompts"] as JsonArray).elements.map { it as JsonObject }) {
            fun ints(k: String) = (p[k] as JsonArray).elements.map { (it as JsonNumber).value.toInt() }
            val prompt = ints("promptTokens")
            val want = ints("generatedTokens")
            val wantLogits = (p["logits"] as JsonArray).elements.map { row ->
                (row as JsonArray).elements.map { (it as JsonNumber).value }
            }
            var pools: List<FloatArray> = poolTypes.map { FloatArray(it.dims.fold(1) { a, b -> a * b }) }
            val pad = context - prompt.size
            val tables = FloatArray(context / bs) { (1 + it).toFloat() }
            val out = DxirInterpreter.evalFunction(prefill, buildList {
                add(FloatArray(context) { if (it < pad) 0f else prompt[it - pad].toFloat() })
                add(FloatArray(context) { if (it < pad) 0f else (it - pad).toFloat() })
                add(tables)
                add(floatArrayOf(prompt.size.toFloat()))
                add(FloatArray(context) { if (it < pad) -1f else (bs + it - pad).toFloat() })
                add(floatArrayOf(1f))
                addAll(pools)
                addAll(weights)
            })
            pools = out.drop(1)
            val logits = arrayListOf(out[0])
            fun argmax(v: FloatArray) = v.indices.maxByOrNull { v[it] }!!
            val got = arrayListOf(argmax(out[0]))
            while (got.size < want.size) {
                val pos = prompt.size + got.size - 1
                val step = DxirInterpreter.evalFunction(decode, buildList {
                    add(floatArrayOf(got.last().toFloat()))
                    add(floatArrayOf(pos.toFloat()))
                    add(tables)
                    add(floatArrayOf((pos + 1).toFloat()))
                    add(floatArrayOf((bs + pos).toFloat()))
                    add(floatArrayOf(1f))
                    addAll(pools)
                    addAll(weights)
                })
                pools = step.drop(1)
                logits += step[0]
                got += argmax(step[0])
            }
            assertEquals(want, got, "greedy ids for prompt $prompt")
            // The oracle also records the step after the last compared token.
            assertEquals(wantLogits.size, logits.size + 1)
            for ((s, row) in logits.withIndex()) {
                for (v in row.indices) {
                    val e = abs(row[v] - wantLogits[s][v])
                    worst = maxOf(worst, e)
                    assertTrue(e <= TOL, "step $s logit $v: ${row[v]} vs ${wantLogits[s][v]}")
                }
            }
        }
        println("tiny Sabi-Noema parity: ids exact, worst |logit difference| $worst")
    }

    /**
     * Both prompts in one bucket of two, each prefilled in calls of 3 tokens
     * (so the superblocks and the per-pass states cross calls) and decoded
     * together: the same ids and logits as the oracle's.
     */
    @Test
    fun twoSequencesPrefilledInPiecesMatchTheOracle() {
        val (config, weights) = HfCheckpoint.open(dir).use { ckpt ->
            val c = ckpt.config.copy(weightDType = F32)
            c to HfStagedWeights.stage(ckpt, c)
        }
        val prompts = (fixture["prompts"] as JsonArray).elements.map { it as JsonObject }
        fun ints(p: JsonObject, k: String) = (p[k] as JsonArray).elements.map { (it as JsonNumber).value.toInt() }
        val bs = 4
        val context = 32
        val pages = context / bs
        val model = config.toDecodeModelShape(numBlocks = 1 + 2 * pages, blockSize = bs, stateSlots = 2)
        val bucket = DecodeBucket(2, context)
        val piece = 3
        val prefill = HfDecoderGraph.build(HfDecoderGraph.spec(config, model, bucket, DecodeGraphKind.PREFILL, prefillChunk = piece), config)
        val decode = HfDecoderGraph.build(HfDecoderGraph.spec(config, model, bucket), config)
        val spec = HfDecoderGraph.spec(config, model, bucket)
        var pools: List<FloatArray> = spec.inputs.filter { it.role == DecodeSlotRole.KV_POOL_IN || it.role == DecodeSlotRole.STATE_POOL_IN }
            .map { FloatArray(it.type.dims.fold(1) { a, b -> a * b }) }
        val tables = FloatArray(2 * pages) { (1 + it).toFloat() }
        fun slot(row: Int, pos: Int) = ((1 + row * pages + pos / bs) * bs + pos % bs).toFloat()
        val toks = prompts.map { ints(it, "promptTokens") }
        val calls = toks.maxOf { (it.size + piece - 1) / piece }
        var last = FloatArray(0)
        for (c in 0 until calls) {
            fun cell(row: Int, i: Int): Triple<Int, Int, Int>? {
                val pr = toks[row]
                val from = c * piece
                val n = minOf(piece, pr.size - from)
                if (n <= 0) return null
                val k = i - (piece - n)
                return if (k < 0) null else Triple(pr[from + k], from + k, 0)
            }
            val out = DxirInterpreter.evalFunction(prefill, buildList {
                add(FloatArray(2 * piece) { cell(it / piece, it % piece)?.first?.toFloat() ?: 0f })
                add(FloatArray(2 * piece) { cell(it / piece, it % piece)?.second?.toFloat() ?: 0f })
                add(tables)
                add(FloatArray(2) { 1f })
                add(FloatArray(2 * piece) { i -> cell(i / piece, i % piece)?.let { slot(i / piece, it.second) } ?: -1f })
                add(floatArrayOf(0f, 1f))
                addAll(pools)
                addAll(weights)
            })
            pools = out.drop(1)
            last = if (c == 0) out[0] else FloatArray(out[0].size) { i ->
                val row = i / config.vocabSize
                if ((toks[row].size + piece - 1) / piece - 1 == c) out[0][i] else last[i]
            }
        }
        fun argmax(v: FloatArray, row: Int) = (0 until config.vocabSize).maxByOrNull { v[row * config.vocabSize + it] }!!
        val got = List(2) { arrayListOf(argmax(last, it)) }
        val logits = List(2) { row -> arrayListOf(last.copyOfRange(row * config.vocabSize, (row + 1) * config.vocabSize)) }
        val want = prompts.map { ints(it, "generatedTokens") }
        while (got[0].size < want[0].size) {
            val pos = List(2) { toks[it].size + got[it].size - 1 }
            val step = DxirInterpreter.evalFunction(decode, buildList {
                add(FloatArray(2) { got[it].last().toFloat() })
                add(FloatArray(2) { pos[it].toFloat() })
                add(tables)
                add(FloatArray(2) { (pos[it] + 1).toFloat() })
                add(FloatArray(2) { slot(it, pos[it]) })
                add(floatArrayOf(0f, 1f))
                addAll(pools)
                addAll(weights)
            })
            pools = step.drop(1)
            for (row in 0 until 2) {
                got[row] += argmax(step[0], row)
                logits[row] += step[0].copyOfRange(row * config.vocabSize, (row + 1) * config.vocabSize)
            }
        }
        var worst = 0.0
        for (row in 0 until 2) {
            assertEquals(want[row], got[row], "greedy ids for prompt ${toks[row]}")
            val wantLogits = (prompts[row]["logits"] as JsonArray).elements.map { r -> (r as JsonArray).elements.map { (it as JsonNumber).value } }
            for ((st, lg) in logits[row].withIndex()) {
                for (v in lg.indices) worst = maxOf(worst, abs(lg[v] - wantLogits[st][v]))
            }
        }
        println("tiny Sabi-Noema, two sequences prefilled in pieces of $piece: ids exact, worst |logit difference| $worst")
        assertTrue(worst <= TOL, "worst logit difference $worst")
    }

    /** The loop is load-bearing: without the adapter the same checkpoint's logits move. */
    @Test
    fun withoutTheAdapterTheLogitsDiffer() {
        val prompt = ((fixture["prompts"] as JsonArray).elements[0] as JsonObject)
            .let { (it["promptTokens"] as JsonArray).elements.map { t -> (t as JsonNumber).value.toInt() } }
        val oracleLogits = ((fixture["prompts"] as JsonArray).elements[0] as JsonObject)
            .let { (it["logits"] as JsonArray).elements[0] as JsonArray }.elements.map { (it as JsonNumber).value }
        val bs = 4
        val context = 32
        fun prefillLogits(withLoop: Boolean): FloatArray {
            val (config, weights) = HfCheckpoint.open(dir).use { ckpt ->
                val c = ckpt.config.copy(weightDType = F32, loopRes = if (withLoop) ckpt.config.loopRes else null)
                c to HfStagedWeights.stage(ckpt, c)
            }
            val model = config.toDecodeModelShape(numBlocks = 1 + context / bs, blockSize = bs, stateSlots = 2)
            val prefill = HfDecoderGraph.build(HfDecoderGraph.spec(config, model, DecodeBucket(1, context), DecodeGraphKind.PREFILL), config)
            val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context))
            val pools = spec.inputs.filter { it.role == DecodeSlotRole.KV_POOL_IN || it.role == DecodeSlotRole.STATE_POOL_IN }
                .map { FloatArray(it.type.dims.fold(1) { a, b -> a * b }) }
            val pad = context - prompt.size
            val out = DxirInterpreter.evalFunction(prefill, buildList {
                add(FloatArray(context) { if (it < pad) 0f else prompt[it - pad].toFloat() })
                add(FloatArray(context) { if (it < pad) 0f else (it - pad).toFloat() })
                add(FloatArray(context / bs) { (1 + it).toFloat() })
                add(floatArrayOf(prompt.size.toFloat()))
                add(FloatArray(context) { if (it < pad) -1f else (bs + it - pad).toFloat() })
                add(floatArrayOf(1f))
                addAll(pools)
                addAll(weights)
            })
            return out[0]
        }
        val with = prefillLogits(true)
        val without = prefillLogits(false)
        var maxDiff = 0.0
        for (v in with.indices) {
            assertTrue(abs(with[v] - oracleLogits[v]) <= TOL)
            maxDiff = maxOf(maxDiff, abs(with[v] - without[v]).toDouble())
        }
        assertTrue(maxDiff > 1e-3, "the LoopRes pass moved the logits by only $maxDiff")
        println("tiny Sabi-Noema control: R=2 vs R=1 max |logit difference| $maxDiff")
    }

    private companion object {
        const val TOL = 1e-6
    }
}
