package io.tlaloc.runtime.pjrt

import io.tlaloc.autograd.captureMulti
import io.tlaloc.core.DTensor
import io.tlaloc.core.DType
import io.tlaloc.core.F32
import io.tlaloc.core.HostF32Storage
import io.tlaloc.core.HostI32Storage
import io.tlaloc.core.I32
import io.tlaloc.core.Shape
import io.tlaloc.core.hostF32
import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import io.tlaloc.nn.InklingCheckpoint
import io.tlaloc.nn.InklingDSpark
import io.tlaloc.nn.InklingDSparkConfig
import io.tlaloc.nn.InklingDraftInputs
import io.tlaloc.nn.InklingLoop
import io.tlaloc.runtime.pjrt.ffm.PjrtBuffer
import io.tlaloc.runtime.pjrt.serving.InklingModel
import io.tlaloc.stablehlo.toStablehlo
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

/**
 * [InklingLoop.speculativeRound] on the tiny checkpoint, with a draft model of random weights (the
 * rounds are given their drafts, so what it drafts does not matter here): a round accepts exactly
 * the drafts before the first wrong one, returns the target's greedy tokens for the kept
 * positions, and leaves a state (caches, convolution histories as of the last kept token) from
 * which later rounds still give the greedy tokens of plain one-token decoding.
 */
class PjrtInklingSpeculativeTest {
    private val dir = Path.of("../nn/src/jvmTest/resources/io/tlaloc/nn/tiny_inkling")
    private val ctx = 40
    private val block = 4

    private fun run(session: PjrtSession) {
        val fixture = parseJson(Files.readString(dir.resolve("logits.json"))) as JsonObject
        val prompt = ((fixture["prompts"] as JsonArray).elements.map { it as JsonObject }
            .maxBy { (it["ids"] as JsonArray).elements.size }["ids"] as JsonArray).elements.map { (it as JsonNumber).value.toInt() }.toIntArray()
        InklingCheckpoint(dir).use { ck ->
            val c = ck.config
            val v = c.unpaddedVocabSize
            val hd = c.hidden
            val apps = InklingLoop.applications(c).size
            val dc = InklingDSparkConfig(
                layers = 2, heads = 2, kvHeads = 1, headDim = 8, hidden = hd, intermediate = 16, eps = 1e-6, local = setOf(0),
                window = 6, block = block, markovRank = 4, taps = listOf(1, 5, 10, apps), ropeTheta = 1e4,
            )
            val r = Random(3)
            fun rnd(vararg d: Int, scale: Float = 0.3f) = DTensor<Shape, F32>(HostF32Storage(FloatArray(d.fold(1) { a, b -> a * b }) { (r.nextFloat() - 0.5f) * 2 * scale }), d, F32)
            fun ones(n: Int) = DTensor<Shape, F32>(HostF32Storage(FloatArray(n) { 1f + (r.nextFloat() - 0.5f) * 0.2f }), intArrayOf(n), F32)
            val kvd = dc.kvDim
            val qd = dc.heads * dc.headDim
            val dw = LinkedHashMap<String, DTensor<*, *>>()
            dw["fuse_weight"] = rnd(4, 4, scale = 1f)
            dw["mask_embed"] = rnd(hd)
            dw["norm.weight"] = ones(hd)
            for (l in 0 until dc.layers) {
                for (n in listOf("dflare_norm", "input_layernorm", "post_attention_layernorm")) dw["layers.$l.$n.weight"] = ones(hd)
                for (n in listOf("k_norm", "k_norm_ctx", "q_norm")) dw["layers.$l.self_attn.$n.weight"] = ones(dc.headDim)
                for (n in listOf("k_proj", "k_proj_ctx", "v_proj", "v_proj_ctx")) dw["layers.$l.self_attn.$n.weight"] = rnd(hd, kvd)
                dw["layers.$l.self_attn.q_proj.weight"] = rnd(hd, qd)
                dw["layers.$l.self_attn.o_proj.weight"] = rnd(qd, hd)
                dw["layers.$l.mlp.gate_proj.weight"] = rnd(hd, dc.intermediate)
                dw["layers.$l.mlp.up_proj.weight"] = rnd(hd, dc.intermediate)
                dw["layers.$l.mlp.down_proj.weight"] = rnd(dc.intermediate, hd)
            }
            val rk = dc.markovRank
            dw["markov_head.dflare_norm.weight"] = ones(hd)
            dw["markov_head.markov_w1.weight"] = rnd(v, rk)
            dw["markov_head.rnn_proj.weight"] = rnd(2 * rk + 2 * hd, 3 * rk)
            dw["markov_head.rnn_proj.bias"] = rnd(3 * rk)
            dw[InklingDSpark.FOLDED_HEAD] = rnd(rk, v)
            dw[InklingDSpark.FOLDED_BIAS] = rnd(v)
            val (cos, sin) = InklingDSpark.ropeTables(dc, ctx + block)
            val tables = listOf(
                DTensor<Shape, F32>(HostF32Storage(cos), intArrayOf(ctx + block, dc.headDim / 2), F32),
                DTensor<Shape, F32>(HostF32Storage(sin), intArrayOf(ctx + block, dc.headDim / 2), F32),
            )

            val weights = ck.hostWeights()
            val keys = weights.keys.toList()
            val dkeys = dw.keys.toList()
            fun up(t: DTensor<*, *>): PjrtBuffer = session.bufferFromHostF32((t as DTensor<*, F32>).hostF32(), t.dims.toList())
            val wBufs = weights.values.map(::up)
            val dBufs = (dw.values + tables).map(::up)
            val pd = InklingLoop.poolDims(c, ctx, 1)
            val dpd = InklingDraftInputs.poolDims(dc, ctx, 1)
            fun zeros(dims: List<IntArray>) = dims.map { d -> session.bufferFromHostF32(FloatArray(d.fold(1) { a, b -> a * b }), d.toList()) }
            fun i32(vararg d: Int) = DTensor<Shape, I32>(HostI32Storage(IntArray(d.fold(1) { a, b -> a * b })), d, I32)
            fun f32s(dims: List<IntArray>) = dims.map { DTensor<Shape, DType>(HostF32Storage(FloatArray(0)), it, F32) }
            fun finish(fn: io.tlaloc.ir.DxirFunction, aliasFrom: Int, firstOut: Int, n: Int) =
                fn.toStablehlo(outputAliases = (0 until n).associate { j -> aliasFrom + j to firstOut + j }).let { InklingModel.highestF32Dots(it) }
            val nw = keys.size + dkeys.size + 2
            fun draftInputs(l: List<io.tlaloc.autograd.Tracer<Shape>>, pools: List<io.tlaloc.autograd.Tracer<Shape>>): InklingDraftInputs {
                val off = 4 + keys.size
                return InklingDraftInputs(dc, pools, l[off + dkeys.size], l[off + dkeys.size + 1], InklingCheckpoint.DraftLeaves(dkeys.withIndex().associate { (i, k) -> k to l[off + i] }))
            }
            val ins = { t: Int -> listOf<DTensor<*, *>>(i32(1, t), i32(1, t), i32(t), i32(1)) + weights.values + dw.values + tables + f32s(pd + dpd) }
            val chunkProgram = HashMap<Int, String>()
            fun chunk(t: Int) = chunkProgram.getOrPut(t) {
                finish(captureMulti(ins(t), "spec_chunk_$t", symbolic = true) { l ->
                    val pools = l.drop(4 + nw)
                    InklingLoop.batchChunk(c, ctx, l[0], l[1], l[2], l[3], pools.take(pd.size), InklingCheckpoint.Leaves(keys.withIndex().associate { (i, k) -> k to l[4 + i] }, F32), false, ctx, draftInputs(l, pools.drop(pd.size)))
                }, 4 + nw, 1, pd.size + dpd.size)
            }
            val round = finish(captureMulti(ins(block), "spec_round", symbolic = true) { l ->
                val pools = l.drop(4 + nw)
                InklingLoop.speculativeRound(c, ctx, l[0], l[1], l[2], l[3], pools.take(pd.size), InklingCheckpoint.Leaves(keys.withIndex().associate { (i, k) -> k to l[4 + i] }, F32), draftInputs(l, pools.drop(pd.size)))
            }, 4 + nw, 3, pd.size + dpd.size)

            var state = zeros(pd + dpd)
            var position = 0
            fun req(ids: IntArray): List<PjrtBuffer> {
                val pos = IntArray(ids.size) { position + it }
                return listOf(session.bufferFromHostI32(ids, listOf(1, ids.size)), session.bufferFromHostI32(pos, listOf(1, ids.size)), session.bufferFromHostI32(pos, listOf(ids.size)), session.bufferFromHostI32(intArrayOf(0), listOf(1)))
            }
            fun step(ids: IntArray): Int {
                val q = req(ids)
                val out = session.executeStablehlo(chunk(ids.size), q + wBufs + dBufs + state)
                q.forEach { it.close() }
                state = out.drop(1)
                position += ids.size
                return out[0].use { b -> b.toFloatArray(v).let { lg -> lg.indices.maxBy { lg[it] } } }
            }
            // Plain greedy decoding: the prompt, then one token at a time.
            val p0 = 6
            val greedy = ArrayList<Int>()
            greedy += step(prompt.copyOf(p0))
            repeat(16) { greedy += step(intArrayOf(greedy.last())) }
            println("tiny_inkling greedy after $p0 prompt tokens: $greedy")

            // The same from a fresh state, by speculative rounds with chosen drafts.
            state.forEach { it.close() }
            state = zeros(pd + dpd)
            position = 0
            assertEquals(greedy[0], step(prompt.copyOf(p0)))
            var at = 0 // greedy[at] is the anchor: returned, not yet in the state
            for ((round_, wrongAt) in listOf(3, block, 1, 2, block).withIndex()) {
                // Drafts greedy[at + 1 ..], the one at index wrongAt (1-based in the block) wrong.
                val ids = IntArray(block) { i -> if (i == 0) greedy[at] else if (i == wrongAt) (greedy[at + i] + 1) % v else greedy[at + i] }
                val q = req(ids)
                val out = session.executeStablehlo(round, q + wBufs + dBufs + state)
                q.forEach { it.close() }
                state = out.drop(3)
                val targ = out[0].use { it.toIntArray(block) }
                val n = out[1].use { it.toIntArray(1)[0] }
                out[2].close()
                val want = wrongAt - 1
                println("round $round_ at position $position: drafts ${ids.drop(1)}, accepted $n (want $want), target ${targ.toList()}, greedy ${greedy.subList(at + 1, at + 1 + block)}")
                assertEquals(want, n, "round $round_: accepted drafts")
                assertContentEquals(greedy.subList(at + 1, at + 2 + n).toIntArray(), targ.copyOf(n + 1), "round $round_: the kept tokens")
                position += n + 1
                at += n + 1
            }
            // One-token decoding continues from the rounds' state.
            val nextPlain = step(intArrayOf(greedy[at]))
            assertEquals(greedy[at + 1], nextPlain, "decoding after the rounds")
            (wBufs + dBufs + state).forEach { runCatching { it.close() } }
        }
    }

    @Test
    fun speculativeRoundsKeepTheGreedyTokensOnTheCpuPlugin() {
        val plugin = PjrtBinaries.cpuPluginPath
        assumeTrue(plugin != null, "no XLA CPU plugin; scripts/pjrt-cpu-plugin/build.sh")
        PjrtSession(plugin = plugin!!, target = PjrtTarget.LlvmCpu, options = null).use { run(it) }
    }

    @Test
    fun speculativeRoundsKeepTheGreedyTokensOnTheGpu() {
        assumeTrue(TestBackend.pluginResolved, TestBackend.noPlugin)
        assumeTrue(TestBackend.deviceAvailable, TestBackend.noDevice)
        PjrtSession(target = PjrtTarget.Cuda).use { run(it) }
    }
}
