package io.tlaloc.runtime.pjrt.serving

import io.tlaloc.autograd.Tracer
import io.tlaloc.autograd.captureMulti
import io.tlaloc.autograd.slice
import io.tlaloc.core.BF16
import io.tlaloc.core.DTensor
import io.tlaloc.core.F32
import io.tlaloc.core.HostBf16Storage
import io.tlaloc.core.HostBytesStorage
import io.tlaloc.core.HostF32Storage
import io.tlaloc.core.HostI32Storage
import io.tlaloc.core.I32
import io.tlaloc.core.Shape
import io.tlaloc.core.hostF32
import io.tlaloc.nn.InklingCheckpoint
import io.tlaloc.nn.InklingConfig
import io.tlaloc.nn.InklingDSpark
import io.tlaloc.nn.InklingDSparkConfig
import io.tlaloc.nn.InklingDraftInputs
import io.tlaloc.nn.InklingLoop
import io.tlaloc.nn.InklingNames
import io.tlaloc.runtime.pjrt.PjrtBinaries
import io.tlaloc.runtime.pjrt.PjrtSession
import io.tlaloc.runtime.pjrt.PjrtTarget
import io.tlaloc.runtime.pjrt.ffm.PjrtBuffer
import io.tlaloc.stablehlo.toStablehlo
import java.nio.file.Path

/**
 * Inkling 2 (`inkling2_loop`, Thinking Machines' Inkling-2-Mini) in the calling JVM: the weights on
 * the device, [InklingLoop.batchChunk] (one row, one state slot) compiled for chunks of 1, 16 and
 * [maxChunk] tokens (each on first use; a shorter piece is padded, and padding changes nothing),
 * and the model's state (K/V caches of [contextLength] rows and the short-convolution histories of
 * every layer application) kept on the device and updated in place.
 *
 * Each chunk attends over a span of the caches: the smallest power of two at least [minSpan] that
 * holds `position + n` (capped at [contextLength]), with one program per (chunk size, span), so a
 * short conversation does not pay for long caches.
 *
 * [append] runs tokens at the current [position] in chunks of at most [maxChunk]; a later turn of a
 * chat appends to the same state. [generate] samples a continuation. Not thread-safe: one sequence at a time.
 *
 * With a draft model ([open] with `speculative`: the snapshot's `mtp.safetensors`), the chunks also
 * give it its context, and a greedy [generate] runs [InklingLoop.speculativeRound]s: the target checks
 * a block of drafts at once and keeps the ones its own greedy tokens agree with.
 *
 * ```kotlin
 * InklingModel.open(snapshot, contextLength = 8192).use { m ->
 *     val out = m.generate(promptIds, maxTokens = 256, stop = setOf(endId))
 * }
 * ```
 */
class InklingModel private constructor(
    private val session: PjrtSession,
    val config: InklingConfig,
    val contextLength: Int,
    val maxChunk: Int,
    val minSpan: Int,
    private val exactF32Dots: Boolean,
    private val routedExperts: Boolean,
    private val weights: DeviceWeights,
    private val ownsSession: Boolean,
    private val draft: DraftModel? = null,
    /** The drafts a speculative round checks (1 to the draft model's block − 1); the draft model drafts a block's worth. */
    val draftsPerRound: Int = draft?.config?.let { it.block - 1 } ?: 0,
) : AutoCloseable {
    private val dims = InklingLoop.poolDims(config, contextLength, 1) + (draft?.poolDims ?: emptyList())
    private var state: List<PjrtBuffer> = zeroState()
    private val programs = HashMap<Pair<Int, Int>, String>()
    private val rounds = HashMap<Pair<Int, Int>, String>()
    private val held = ArrayList<Int>()

    /** The tokens in the state: the next token goes at this position. */
    var position: Int = 0
        private set

    /** The tokens the state holds, in order ([position] of them). */
    val tokens: List<Int> get() = held

    /** Whether a greedy [generate] drafts with the snapshot's draft model. */
    val speculative: Boolean get() = draft != null

    /** Speculative rounds since the model was opened, and the drafts the target accepted in them. */
    var speculativeRounds: Int = 0
        private set
    var acceptedDrafts: Int = 0
        private set

    /** Vocabulary size of the logits [append] and [generate] see. */
    val vocabSize: Int get() = config.unpaddedVocabSize

    private fun zeroState(): List<PjrtBuffer> = dims.map { d -> session.bufferFromHostF32(FloatArray(d.fold(1) { a, b -> a * b }), d.toList()) }

    /** Forgets every token: the state is zeros, [position] 0. */
    fun reset() {
        state.forEach { runCatching { it.close() } }
        state = zeroState()
        position = 0
        held.clear()
    }

    /** The cache rows a chunk ending at [end] attends: a power of two ≥ [minSpan] and ≥ [end], at most [contextLength]. */
    fun spanFor(end: Int): Int {
        var s = minSpan
        while (s < end) s *= 2
        return minOf(s, contextLength)
    }

    /**
     * The program for chunks of [n] tokens attending [span] cache rows: ids and positions `[1, n]`,
     * the slot mapping `[n]` (negative for padding), the state slot, the weights and the state in;
     * the last row's logits `[1, 1, V]` and the new state out (each state input aliased to its output).
     */
    private fun program(n: Int, span: Int): String = programs.getOrPut(n to span) {
        fun i32(vararg d: Int) = DTensor<Shape, I32>(HostI32Storage(IntArray(d.fold(1) { a, b -> a * b })), d, I32)
        val ins = listOf<DTensor<*, *>>(i32(1, n), i32(1, n), i32(n), i32(1)) + weights.specs + (draft?.specs ?: emptyList()) +
            dims.map { DTensor<Shape, F32>(HostF32Storage(FloatArray(0)), it, F32) }
        val nw = weights.keys.size + (draft?.specs?.size ?: 0)
        val fn = captureMulti(ins, "inkling_chunk_${n}_${span}_$contextLength", symbolic = true) { leaves ->
            val pools = leaves.drop(4 + nw)
            val nt = pools.size - (draft?.poolDims?.size ?: 0)
            InklingLoop.batchChunk(
                config, contextLength, leaves[0], leaves[1], leaves[2], leaves[3], pools.take(nt), weights.leaves(leaves, 4), routedExperts, span,
                draft?.inputs(leaves, 4 + weights.keys.size, pools.drop(nt)),
            )
        }
        val aliases = dims.indices.associate { j -> 4 + nw + j to 1 + j }
        fn.toStablehlo(outputAliases = aliases)
            .let { if (session.portableF32Dots) io.tlaloc.stablehlo.portableF32Dots(it) else it }
            .let { if (exactF32Dots) highestF32Dots(it) else it }
    }

    /** The speculative round attending [span] cache rows ([InklingLoop.speculativeRound]): the target's tokens, n and the drafts out, then the state. */
    private fun roundProgram(span: Int, b: Int): String = rounds.getOrPut(span to b) {
        val d = draft!!
        fun i32(vararg dd: Int) = DTensor<Shape, I32>(HostI32Storage(IntArray(dd.fold(1) { a, x -> a * x })), dd, I32)
        val ins = listOf<DTensor<*, *>>(i32(1, b), i32(1, b), i32(b), i32(1)) + weights.specs + d.specs +
            dims.map { DTensor<Shape, F32>(HostF32Storage(FloatArray(0)), it, F32) }
        val nw = weights.keys.size + d.specs.size
        val fn = captureMulti(ins, "inkling_round_${b}_${span}_$contextLength", symbolic = true) { leaves ->
            val pools = leaves.drop(4 + nw)
            val nt = pools.size - d.poolDims.size
            InklingLoop.speculativeRound(
                config, contextLength, leaves[0], leaves[1], leaves[2], leaves[3], pools.take(nt), weights.leaves(leaves, 4),
                d.inputs(leaves, 4 + weights.keys.size, pools.drop(nt)), span,
            )
        }
        val aliases = dims.indices.associate { j -> 4 + nw + j to 3 + j }
        fn.toStablehlo(outputAliases = aliases)
            .let { if (session.portableF32Dots) io.tlaloc.stablehlo.portableF32Dots(it) else it }
            .let { if (exactF32Dots) highestF32Dots(it) else it }
    }

    /** Compiles the chunk programs of [sizes] at the spans of [spans] now rather than on first use. */
    fun warmUp(sizes: List<Int> = chunkSizes(), spans: List<Int> = listOf(spanFor(1))) {
        for (sp in spans) for (n in sizes) if (n <= sp) session.prepareStablehlo(program(n, sp))
    }

    /** [minSpan], twice it, … up to [contextLength]: the spans a conversation can reach. */
    fun spans(): List<Int> = generateSequence(minSpan) { it * 2 }.takeWhile { it < contextLength }.toList() + contextLength

    /** The chunk sizes programs are compiled for: 1, 16 and [maxChunk] (those up to it). */
    fun chunkSizes(): List<Int> = listOf(1, 16, maxChunk).filter { it <= maxChunk }.distinct().sorted()

    /** [ids] (at most [maxChunk]) as one chunk, right-aligned in the smallest chunk size that holds them. */
    private fun run(ids: IntArray): FloatArray {
        val n = ids.size
        val t = chunkSizes().first { it >= n }
        val tok = IntArray(t)
        val pos = IntArray(t)
        val map = IntArray(t) { -1 }
        for (j in 0 until n) {
            tok[t - n + j] = ids[j]
            pos[t - n + j] = position + j
            map[t - n + j] = position + j
        }
        val req = listOf(
            session.bufferFromHostI32(tok, listOf(1, t)), session.bufferFromHostI32(pos, listOf(1, t)),
            session.bufferFromHostI32(map, listOf(t)), session.bufferFromHostI32(intArrayOf(0), listOf(1)),
        )
        val out = try {
            session.executeStablehlo(program(t, spanFor(maxOf(position + n, t))), req + weights.buffers + (draft?.buffers ?: emptyList()) + state)
        } finally {
            req.forEach { it.close() }
        }
        state.forEach { runCatching { it.close() } }
        state = out.drop(1)
        val logits = out[0].toFloatArray(config.unpaddedVocabSize)
        out[0].close()
        position += n
        held += ids.toList()
        return logits
    }

    /**
     * One speculative round at [position] ([InklingLoop.speculativeRound]; a model opened with
     * `speculative`): [block] holds the last chosen token (not yet in the state) and the drafts
     * after it, a draft block's worth. Returns the target's greedy tokens after the kept ones (the n
     * accepted drafts and the next anchor: n + 1 tokens) and the draft model's drafts after that anchor.
     */
    fun speculate(block: IntArray): Pair<IntArray, IntArray> {
        require(draft != null) { "InklingModel.speculate: no draft model (open with speculative = true)" }
        require(block.size in 2..draft.config.block) { "InklingModel.speculate: ${block.size} tokens for a block of ${draft.config.block}" }
        require(position + block.size <= contextLength) { "InklingModel.speculate: past the caches' $contextLength rows" }
        val d = draft
        val b = block.size
        val pos = IntArray(b) { position + it }
        val req = listOf(
            session.bufferFromHostI32(block, listOf(1, b)), session.bufferFromHostI32(pos, listOf(1, b)),
            session.bufferFromHostI32(pos, listOf(b)), session.bufferFromHostI32(intArrayOf(0), listOf(1)),
        )
        val out = try {
            session.executeStablehlo(roundProgram(spanFor(position + b), b), req + weights.buffers + d.buffers + state)
        } finally {
            req.forEach { it.close() }
        }
        state.forEach { runCatching { it.close() } }
        state = out.drop(3)
        val targ = out[0].use { it.toIntArray(b) }
        val n = out[1].use { it.toIntArray(1)[0] }
        val drafts = out[2].use { it.toIntArray(d.config.block - 1) }
        // The state now holds the anchor and the n accepted drafts.
        held += block[0]
        for (i in 1..n) held += block[i]
        position += n + 1
        speculativeRounds++
        acceptedDrafts += n
        return targ.copyOf(n + 1) to drafts
    }

    /** Runs [ids] at [position] in chunks of at most [maxChunk] and returns the logits after the last of them. */
    fun append(ids: IntArray): FloatArray {
        require(ids.isNotEmpty()) { "InklingModel.append: no tokens" }
        require(position + ids.size <= contextLength) { "InklingModel: ${position + ids.size} tokens; the caches hold $contextLength" }
        var logits = FloatArray(0)
        var i = 0
        while (i < ids.size) {
            val n = minOf(maxChunk, ids.size - i)
            logits = run(ids.copyOfRange(i, i + n))
            i += n
        }
        return logits
    }

    /**
     * Appends [prompt], then up to [maxTokens] tokens chosen by [sample] from each step's logits
     * (greedy by default), stopping after a token in [stop]. Greedy with a draft model, the tokens come
     * from speculative rounds unless [speculate] is false (the same tokens, up to the rounding of a
     * block against single tokens where two logits nearly tie); a stop inside a round's accepted
     * drafts leaves the tokens after it in the state ([tokens]). Each chosen token goes to [onToken] as
     * it is chosen. Returns the chosen tokens; the state then holds all but the last of them (the
     * last is fed on the next [append]).
     */
    fun generate(
        prompt: IntArray,
        maxTokens: Int,
        stop: Set<Int> = emptySet(),
        sample: (FloatArray) -> Int = ::argmax,
        speculate: Boolean = true,
        onToken: (Int) -> Unit = {},
    ): IntArray {
        var logits = append(prompt)
        val out = ArrayList<Int>()
        if (draft != null && speculate && sample == ::argmax) {
            // Greedy with the draft model: rounds of a block while the caches hold one. The first
            // round has no drafts (the anchor repeated): it keeps the anchor and drafts the next block.
            val b = draftsPerRound + 1
            var anchor = argmax(logits)
            out += anchor
            onToken(anchor)
            if (anchor in stop || out.size >= maxTokens) return out.toIntArray()
            var drafts = IntArray(b - 1) { anchor }
            while (position + b <= contextLength) {
                val (kept, next) = speculate(intArrayOf(anchor) + drafts.copyOf(draftsPerRound))
                for (tok in kept) {
                    out += tok
                    onToken(tok)
                    if (tok in stop || out.size >= maxTokens) return out.toIntArray()
                }
                anchor = kept.last()
                drafts = next
            }
            // Past the last block: one token at a time, from the anchor (returned, not in the state).
            logits = run(intArrayOf(anchor))
        }
        while (out.size < maxTokens) {
            val next = sample(logits)
            out += next
            onToken(next)
            if (next in stop || out.size == maxTokens || position >= contextLength) break
            logits = run(intArrayOf(next))
        }
        return out.toIntArray()
    }

    override fun close() {
        state.forEach { runCatching { it.close() } }
        draft?.close()
        weights.close()
        if (ownsSession) session.close()
    }

    /**
     * The draft model on the device: its weights (bf16 as stored, linears transposed), the Markov
     * head folded through [target]'s unembedding ([InklingDSpark.foldHead], computed here once),
     * and RoPE tables for every position of [contextLength] plus a block.
     */
    class DraftModel(session: PjrtSession, ck: InklingCheckpoint, target: DeviceWeights, contextLength: Int) : AutoCloseable {
        val config: InklingDSparkConfig = requireNotNull(ck.draftConfig) { "InklingModel: no draft model in ${ck.dir}" }
        private val keys = ArrayList<String>()
        val specs = ArrayList<DTensor<*, *>>()
        val buffers = ArrayList<PjrtBuffer>()
        val poolDims: List<IntArray> = InklingDraftInputs.poolDims(config, contextLength, 1)

        init {
            try {
                ck.forEachDraftWeight(bf16 = true) { k, t ->
                    keys += k
                    buffers += session.bufferFromHostBf16((t.storage as HostBf16Storage).data, t.dims.toList())
                    specs += DTensor<Shape, BF16>(HostBf16Storage(ShortArray(0)), t.dims, BF16)
                }
                val u = target.keys.indexOf(InklingNames.UNEMBED)
                val wi = keys.indexOf("markov_head.hidden_out.weight")
                val bi = keys.indexOf("markov_head.hidden_out.bias")
                val v = ck.config.unpaddedVocabSize
                val fold = captureMulti(listOf(target.specs[u], specs[wi], specs[bi]), "inkling_dspark_fold", symbolic = true) { (un, w, b) ->
                    InklingDSpark.foldHead(if (v < un.dims[0]) un.slice<Shape>(0, v, 0) else un, w, b)
                }
                val folded = session.executeStablehlo(
                    fold.toStablehlo()
                        .let { if (session.portableF32Dots) io.tlaloc.stablehlo.portableF32Dots(it) else it }
                        .let(::highestF32Dots),
                    listOf(target.buffers[u], buffers[wi], buffers[bi]),
                )
                keys += InklingDSpark.FOLDED_HEAD
                keys += InklingDSpark.FOLDED_BIAS
                buffers += folded
                specs += DTensor<Shape, F32>(HostF32Storage(FloatArray(0)), intArrayOf(config.markovRank, v), F32)
                specs += DTensor<Shape, F32>(HostF32Storage(FloatArray(0)), intArrayOf(v), F32)
                val rows = contextLength + config.block
                val (cos, sin) = InklingDSpark.ropeTables(config, rows)
                for (table in listOf(cos, sin)) {
                    buffers += session.bufferFromHostF32(table, listOf(rows, config.headDim / 2))
                    specs += DTensor<Shape, F32>(HostF32Storage(FloatArray(0)), intArrayOf(rows, config.headDim / 2), F32)
                }
            } catch (e: Throwable) {
                close()
                throw e
            }
        }

        /** The draft model's side of a capture whose inputs from [offset] on are [specs], with its [pools]. */
        fun inputs(leaves: List<Tracer<Shape>>, offset: Int, pools: List<Tracer<Shape>>): InklingDraftInputs {
            val byKey = keys.withIndex().associate { (i, k) -> k to leaves[offset + i] }
            return InklingDraftInputs(config, pools, leaves[offset + keys.size], leaves[offset + keys.size + 1], InklingCheckpoint.DraftLeaves(byKey))
        }

        override fun close() = buffers.forEach { runCatching { it.close() } }
    }

    /**
     * The weights on the device, in [InklingCheckpoint.forEachWeight]'s order. Each is uploaded as
     * the reader produces it and only its shape is kept (a symbolic capture reads no values), so
     * the host never holds the model.
     */
    class DeviceWeights(
        val session: PjrtSession,
        ck: InklingCheckpoint,
        val bf16: Boolean,
        log: (String) -> Unit = {},
        quantizedExperts: Boolean = false,
    ) : AutoCloseable {
        val keys = ArrayList<String>()
        val specs = ArrayList<DTensor<*, *>>()
        val buffers = ArrayList<PjrtBuffer>()

        init {
            try {
                ck.forEachWeight(bf16, log, quantizedExperts) { k, t ->
                    keys += k
                    when (val s = t.storage) {
                        is HostBytesStorage -> {
                            buffers += session.bufferFromHostBytes(s.data, t.dims.toList(), t.dtype)
                            specs += DTensor<Shape, io.tlaloc.core.DType>(HostBytesStorage(ByteArray(0)), t.dims, t.dtype)
                        }
                        is HostBf16Storage -> {
                            buffers += session.bufferFromHostBf16(s.data, t.dims.toList())
                            specs += DTensor<Shape, BF16>(HostBf16Storage(ShortArray(0)), t.dims, BF16)
                        }
                        else -> {
                            @Suppress("UNCHECKED_CAST")
                            buffers += session.bufferFromHostF32((t as DTensor<*, F32>).hostF32(), t.dims.toList())
                            specs += DTensor<Shape, F32>(HostF32Storage(FloatArray(0)), t.dims, F32)
                        }
                    }
                }
            } catch (e: Throwable) {
                close()
                throw e
            }
        }

        /** The weight tracers of a capture whose inputs from [offset] on are [specs]. */
        fun leaves(from: List<Tracer<Shape>>, offset: Int): InklingLoop.Weights =
            InklingCheckpoint.Leaves(keys.withIndex().associate { (i, k) -> k to from[offset + i] }, if (bf16) BF16 else F32)

        override fun close() = buffers.forEach { runCatching { it.close() } }
    }

    companion object {
        /** The index of the largest logit. */
        fun argmax(logits: FloatArray): Int {
            var best = 0
            for (i in 1 until logits.size) if (logits[i] > logits[best]) best = i
            return best
        }

        private val F32_DOT = Regex("""(stablehlo\.dot_general [^\n]*?)( : \(tensor<[^>]*xf32>, tensor<[^>]*xf32>\))""")

        /**
         * [mlir] with every f32 `dot_general` at `precision = [HIGHEST, HIGHEST]`. The emitter leaves a
         * MATMUL's precision to XLA, which runs f32 dots as TF32 on recent NVIDIA GPUs; Inkling's
         * routing (top-k of sigmoid scores) can flip on that rounding.
         */
        fun highestF32Dots(mlir: String): String = F32_DOT.replace(mlir) { m ->
            if ("algorithm" in m.groupValues[1] || "precision" in m.groupValues[1]) m.value
            else m.groupValues[1] + ", precision = [HIGHEST, HIGHEST]" + m.groupValues[2]
        }

        /**
         * Reads the checkpoint in [dir] (a snapshot of `thinkingmachines/Inkling-2-Mini`) onto the
         * device: projections in bf16 when [bf16] (as stored), experts dequantized from NVFP4 and
         * MXFP8. [contextLength] sizes the caches (a multiple of nothing in particular; every
         * position below it is usable); [maxChunk] is the largest chunk [append] runs at once (a
         * power of two); [quantizedExperts] keeps the experts the files hold in NVFP4 or MXFP8 as FP8
         * codes with their block scales on the device (about 1.1 bytes a weight instead of bf16's 2) and
         * dequantizes them in each program, to the same values; [minSpan] is the shortest span of the caches a chunk attends (see the class).
         * [exactF32Dots] runs the f32 dots at full precision (see [highestF32Dots]).
         * [routedExperts] runs a chunk's experts as ragged dots on their own tokens rather than every
         * expert on every token. It is on by default for a TPU only: XLA:CPU has no `ragged_dot`, and
         * XLA:GPU rewrites one into a masked product over every (token, expert) pair and every expert,
         * eight times the dense product's work at Inkling's top 8 (one MoE layer on a 256-token chunk:
         * 98 ms against 15.5 ms on the GB10). [speculative] loads the snapshot's draft model
         * (`mtp.safetensors`) and decodes greedy [generate]s speculatively, each round checking
         * [draftsPerRound] drafts.
         */
        fun open(
            dir: Path,
            contextLength: Int = 4096,
            maxChunk: Int = 256,
            minSpan: Int = minOf(512, contextLength),
            bf16: Boolean = true,
            quantizedExperts: Boolean = true,
            target: PjrtTarget = PjrtBinaries.defaultGpuTarget ?: PjrtTarget.Cuda,
            exactF32Dots: Boolean = true,
            routedExperts: Boolean = target == PjrtTarget.Tpu,
            speculative: Boolean = false,
            draftsPerRound: Int = 7,
            log: (String) -> Unit = {},
        ): InklingModel {
            require(maxChunk > 0 && maxChunk and (maxChunk - 1) == 0) { "InklingModel: maxChunk $maxChunk is not a power of two" }
            require(maxChunk <= contextLength) { "InklingModel: maxChunk $maxChunk past the context $contextLength" }
            require(minSpan in 1..contextLength) { "InklingModel: minSpan $minSpan outside 1..$contextLength" }
            val session = PjrtSession(plugin = PjrtBinaries.requirePluginFor(target, "InklingModel"), target = target)
            try {
                InklingCheckpoint(dir).use { ck ->
                    val weights = DeviceWeights(session, ck, bf16, log, quantizedExperts)
                    val draft = if (speculative) DraftModel(session, ck, weights, contextLength) else null
                    return InklingModel(session, ck.config, contextLength, maxChunk, minSpan, exactF32Dots, routedExperts, weights, ownsSession = true, draft, if (draft == null) 0 else draftsPerRound.coerceIn(1, draft.config.block - 1))
                }
            } catch (e: Throwable) {
                runCatching { session.close() }
                throw e
            }
        }

        /**
         * As [open], on a [session] the caller owns (and closes after this model) and an open
         * checkpoint [ck] (read here; it may be closed afterwards).
         */
        fun open(
            session: PjrtSession,
            ck: InklingCheckpoint,
            contextLength: Int = 4096,
            maxChunk: Int = 256,
            minSpan: Int = minOf(512, contextLength),
            bf16: Boolean = true,
            quantizedExperts: Boolean = true,
            exactF32Dots: Boolean = true,
            routedExperts: Boolean = session.target == PjrtTarget.Tpu,
            speculative: Boolean = false,
            draftsPerRound: Int = 7,
            log: (String) -> Unit = {},
        ): InklingModel {
            require(maxChunk > 0 && maxChunk and (maxChunk - 1) == 0) { "InklingModel: maxChunk $maxChunk is not a power of two" }
            require(maxChunk <= contextLength) { "InklingModel: maxChunk $maxChunk past the context $contextLength" }
            require(minSpan in 1..contextLength) { "InklingModel: minSpan $minSpan outside 1..$contextLength" }
            val weights = DeviceWeights(session, ck, bf16, log, quantizedExperts)
            val draft = if (speculative) DraftModel(session, ck, weights, contextLength) else null
            return InklingModel(session, ck.config, contextLength, maxChunk, minSpan, exactF32Dots, routedExperts, weights, ownsSession = false, draft, if (draft == null) 0 else draftsPerRound.coerceIn(1, draft.config.block - 1))
        }
    }
}
