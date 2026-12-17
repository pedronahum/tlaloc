package io.tlaloc.runtime.pjrt

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import io.tlaloc.ir.inference.DecodeBucket
import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.DecodeGraphSpec
import io.tlaloc.ir.inference.DecodeSlotRole
import io.tlaloc.ir.inference.HfCheckpoint
import io.tlaloc.ir.inference.HfDecoderConfig
import io.tlaloc.ir.inference.HfDecoderGraph
import io.tlaloc.ir.inference.HfStagedWeights
import io.tlaloc.runtime.pjrt.ffm.PjrtBuffer
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertTrue

/**
 * The released sabicap/sabi-noema-1.5 checkpoint (bf16, 64 layers, the LoopRes
 * core run twice) on the GB10 against the greedy oracle of
 * `harness/python/sabi_noema_real_oracle.py` (transformers' own qwen3_5 layers
 * through the published schedule, one DynamicCache per pass). Weights stream
 * slot by slot to device buffers once; each prompt prefills in one call and
 * decodes one token per call, the pools carried across calls as buffers.
 *
 * Env-gated: `TLALOC_SABI_NOEMA_CHECKPOINT` (else the HF cache snapshot) and
 * `TLALOC_SABI_NOEMA_ORACLE` (the oracle.json; the test skips without it).
 * The claim is >= 95% of the oracle's greedy tokens (the repo's real-bf16
 * convention — the oracle runs bf16 activations, Tlaloc f32 activations over
 * the same bf16 weights, so a near-tie argmax can flip late); every divergence
 * and the worst prefill logit difference are printed. The tiny fixture's f32
 * parity is the exact-math certificate.
 */
class PjrtSabiNoemaRealParityTest {

    private fun checkpointDir(): Path? {
        System.getenv("TLALOC_SABI_NOEMA_CHECKPOINT")?.let { return Path.of(it).takeIf { p -> Files.isDirectory(p) } }
        val snapshots = Path.of(
            System.getProperty("user.home"),
            ".cache/huggingface/hub/models--sabicap--sabi-noema-1.5/snapshots",
        )
        if (!Files.isDirectory(snapshots)) return null
        return Files.list(snapshots).use { s ->
            s.filter { Files.isRegularFile(it.resolve("config.json")) }.findFirst().orElse(null)
        }
    }

    @Test
    fun greedyMatchesTheOracleOnTheReleasedCheckpoint() {
        assumeTrue(PjrtBinaries.available && PjrtBinaries.cudaAvailable, "needs the PJRT CUDA plugin")
        val dir = checkpointDir()
        assumeTrue(dir != null, "sabi-noema-1.5 is not in the HF cache; set TLALOC_SABI_NOEMA_CHECKPOINT")
        val oracleEnv = System.getenv("TLALOC_SABI_NOEMA_ORACLE")
        assumeTrue(oracleEnv != null && Files.isRegularFile(Path.of(oracleEnv)), "set TLALOC_SABI_NOEMA_ORACLE to the oracle.json")
        val oracle = parseJson(Files.readString(Path.of(oracleEnv!!))) as JsonObject
        val prompts = (oracle["prompts"] as JsonArray).elements.map { it as JsonObject }

        HfCheckpoint.open(dir!!).use { ckpt ->
            // TLALOC_SABI_NOEMA_STOCK=1 runs the stock backbone (no adapter) against a
            // stock oracle: the control that splits harness bugs from LoopRes-at-scale bugs.
            val stock = System.getenv("TLALOC_SABI_NOEMA_STOCK") == "1"
            val config = ckpt.config.copy(weightDType = BF16, loopRes = if (stock) null else ckpt.config.loopRes)
            val blockSize = 16
            val context = 128
            val model = config.toDecodeModelShape(numBlocks = 1 + context / blockSize, blockSize = blockSize, stateSlots = 2)
            val bucket = DecodeBucket(1, context)
            val prefillSpec = HfDecoderGraph.spec(config, model, bucket, DecodeGraphKind.PREFILL, prefillChunk = context)
            val decodeSpec = HfDecoderGraph.spec(config, model, bucket)
            val prefill = HfDecoderGraph.build(prefillSpec, config)
            val decode = HfDecoderGraph.build(decodeSpec, config)
            val vocab = config.vocabSize
            val pages = context / blockSize
            val tables = IntArray(pages) { it }
            fun slot(pos: Int) = (pos / blockSize) * blockSize + pos % blockSize

            PjrtSession(target = PjrtTarget.Cuda).use { session ->
                val weights = uploadWeights(session, ckpt, config)
                var worst = 0.0
                for (p in prompts) {
                    fun ints(k: String) = (p[k] as JsonArray).elements.map { (it as JsonNumber).value.toInt() }
                    val prompt = ints("promptTokens")
                    val want = ints("generatedTokens")
                    val wantLogits = (p["prefillLogits"] as JsonArray).elements.map { (it as JsonNumber).value }
                    val pad = context - prompt.size

                    var pools = zeroPools(session, prefillSpec)
                    val created = ArrayList<PjrtBuffer>()
                    fun inputs(spec: DecodeGraphSpec, scalars: Map<DecodeSlotRole, IntArray>): List<PjrtBuffer> =
                        spec.inputs.map { s ->
                            when (s.role) {
                                DecodeSlotRole.WEIGHT -> weights.getValue(s.name)
                                DecodeSlotRole.KV_POOL_IN, DecodeSlotRole.STATE_POOL_IN -> pools.getValue(s.name)
                                else -> session.bufferFromHostI32(scalars.getValue(s.role), s.type.dims).also { created += it }
                            }
                        }
                    fun step(fn: io.tlaloc.ir.DxirFunction, spec: DecodeGraphSpec, scalars: Map<DecodeSlotRole, IntArray>): List<PjrtBuffer> {
                        val out = session.executeOn(fn, inputs(spec, scalars))
                        created.forEach { runCatching { it.close() } }
                        created.clear()
                        return out
                    }

                    val prefillOut = step(prefill, prefillSpec, mapOf(
                        DecodeSlotRole.TOKEN_IDS to IntArray(context) { if (it < pad) 0 else prompt[it - pad] },
                        DecodeSlotRole.POSITIONS to IntArray(context) { if (it < pad) 0 else it - pad },
                        DecodeSlotRole.BLOCK_TABLES to tables,
                        DecodeSlotRole.SEQ_LENS to intArrayOf(prompt.size),
                        DecodeSlotRole.SLOT_MAPPING to IntArray(context) { if (it < pad) -1 else slot(it - pad) },
                        DecodeSlotRole.STATE_SLOTS to intArrayOf(1),
                    ))
                    val logits0 = prefillOut[0].toFloatArray(vocab)
                    for (v in 0 until vocab) worst = maxOf(worst, abs(logits0[v] - wantLogits[v]))
                    println("[pjrt-sabi-noema-real] stock=$stock prompt of ${prompt.size} tokens: worst |prefill logit diff| $worst")
                    println("[pjrt-sabi-noema-real]   got logits[0..7]  ${logits0.take(8)}")
                    println("[pjrt-sabi-noema-real]   want logits[0..7] ${wantLogits.take(8)}")
                    println("[pjrt-sabi-noema-real]   got argmax ${argmax(logits0)} (logit ${logits0[argmax(logits0)]}), want argmax ${wantLogits.indices.maxByOrNull { wantLogits[it] }}")
                    pools = adoptPools(prefillSpec, prefillOut, pools)

                    val got = arrayListOf(argmax(logits0))
                    while (got.size < want.size) {
                        val pos = prompt.size + got.size - 1
                        val stepOut = step(decode, decodeSpec, mapOf(
                            DecodeSlotRole.TOKEN_IDS to intArrayOf(got.last()),
                            DecodeSlotRole.POSITIONS to intArrayOf(pos),
                            DecodeSlotRole.BLOCK_TABLES to tables,
                            DecodeSlotRole.SEQ_LENS to intArrayOf(pos + 1),
                            DecodeSlotRole.SLOT_MAPPING to intArrayOf(slot(pos)),
                            DecodeSlotRole.STATE_SLOTS to intArrayOf(1),
                        ))
                        val lg = stepOut[0].toFloatArray(vocab)
                        pools = adoptPools(decodeSpec, stepOut, pools)
                        got += argmax(lg)
                    }
                    // The oracle runs bf16 activations; Tlaloc runs f32 activations over the
                    // same bf16 weights, so a near-tie argmax can flip late in a generation
                    // (the repo's real-bf16 convention: TwIL 99.5%, Muse Glimmer 31/32). The
                    // tiny fixture's f32 parity is the exact-math certificate; here require
                    // >= 95% of the oracle's greedy tokens and report every divergence.
                    val matches = got.zip(want).count { (a, b) -> a == b }
                    val divergences = got.zip(want).withIndex().filter { (_, ab) -> ab.first != ab.second }
                        .map { (i, ab) -> "token $i: oracle ${ab.second}, tlaloc ${ab.first}" }
                    println("[pjrt-sabi-noema-real] prompt of ${prompt.size} tokens: $matches of ${want.size} greedy ids == oracle" +
                        (if (divergences.isEmpty()) "" else "; divergences: $divergences"))
                    assertTrue(matches >= (want.size * 19 + 19) / 20, "only $matches of ${want.size} greedy ids match the oracle")
                }
                println("[pjrt-sabi-noema-real] worst |prefill logit difference| $worst (bf16 both sides)")
                weights.values.forEach { runCatching { it.close() } }
            }
        }
    }

    private fun argmax(v: FloatArray) = v.indices.maxByOrNull { v[it] }!!

    /** The pool outputs (named `<input>Out`) become the next call's pools; the old ones close. */
    private fun adoptPools(spec: DecodeGraphSpec, outs: List<PjrtBuffer>, old: Map<String, PjrtBuffer>): Map<String, PjrtBuffer> {
        val next = HashMap<String, PjrtBuffer>()
        for ((i, s) in spec.outputs.withIndex()) {
            if (s.role == DecodeSlotRole.KV_POOL_OUT || s.role == DecodeSlotRole.STATE_POOL_OUT) {
                next[s.name.removeSuffix("Out")] = outs[i]
            }
        }
        old.values.forEach { runCatching { it.close() } }
        return next
    }

    private fun zeroPools(session: PjrtSession, spec: DecodeGraphSpec): Map<String, PjrtBuffer> =
        spec.inputs.filter { it.role == DecodeSlotRole.KV_POOL_IN || it.role == DecodeSlotRole.STATE_POOL_IN }
            .associate { s ->
                val n = s.type.dims.fold(1) { a, b -> a * b }
                s.name to when (s.type.dtype) {
                    F32 -> session.bufferFromHostF32(FloatArray(n), s.type.dims)
                    BF16 -> session.bufferFromHostBf16(ShortArray(n), s.type.dims)
                    else -> error("pool ${s.name} dtype ${s.type.dtype}")
                }
            }

    /** Stream each staged weight slot to a device buffer; the embedding table exceeds a byte[] and a single mmap. */
    private fun uploadWeights(session: PjrtSession, ckpt: HfCheckpoint, config: HfDecoderConfig): Map<String, PjrtBuffer> {
        val out = HashMap<String, PjrtBuffer>()
        val tmp = Files.createTempFile("sabi-noema-weight", ".bin")
        val chunk = 1L shl 30  // 1 GiB: under mmap's Integer.MAX_VALUE, a multiple of 4 for either dtype
        try {
            for ((i, slot) in HfDecoderGraph.weightSlots(config).withIndex()) {
                Files.newOutputStream(tmp).use { HfStagedWeights.writeSlot(ckpt, config, i, it) }
                val n = slot.type.dims.fold(1) { a, b -> a * b }
                FileChannel.open(tmp, StandardOpenOption.READ).use { ch ->
                    val total = ch.size()
                    fun <A> fill(arr: A, get: (java.nio.ByteBuffer, A, Int, Int) -> Int): A {
                        var pos = 0L
                        var off = 0
                        while (pos < total) {
                            val len = minOf(chunk, total - pos).toInt()
                            val m = ch.map(FileChannel.MapMode.READ_ONLY, pos, len.toLong()).order(ByteOrder.LITTLE_ENDIAN)
                            off += get(m, arr, off, len)
                            pos += len
                        }
                        return arr
                    }
                    out[slot.name] = when (slot.type.dtype) {
                        F32 -> session.bufferFromHostF32(
                            fill(FloatArray(n)) { m, a, o, _ -> val b = m.asFloatBuffer(); val k = b.remaining(); b.get(a, o, k); k },
                            slot.type.dims,
                        )
                        BF16 -> session.bufferFromHostBf16(
                            fill(ShortArray(n)) { m, a, o, _ -> val b = m.asShortBuffer(); val k = b.remaining(); b.get(a, o, k); k },
                            slot.type.dims,
                        )
                        else -> error("weight slot ${slot.name} dtype ${slot.type.dtype}")
                    }
                }
            }
        } finally {
            Files.deleteIfExists(tmp)
        }
        return out
    }
}
