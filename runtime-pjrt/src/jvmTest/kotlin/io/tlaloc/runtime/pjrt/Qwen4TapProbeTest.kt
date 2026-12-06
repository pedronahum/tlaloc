package io.tlaloc.runtime.pjrt

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import io.tlaloc.ir.inference.DecodeBucket
import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.DecodeSlotRole
import io.tlaloc.ir.inference.DFlash2Config
import io.tlaloc.ir.inference.HfCheckpoint
import io.tlaloc.ir.inference.HfDecoderGraph
import io.tlaloc.ir.inference.HfStagedWeights
import io.tlaloc.ir.inference.WeightQuant
import io.tlaloc.runtime.pjrt.ffm.PjrtBuffer
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test

/**
 * Dumps the Qwen4 target's real widened gated-residual streams at the DFlash2 tap
 * layers, to settle the draft's tap reduction offline (docs/work-log/qwen4-progress.md).
 * Env-gated: TLALOC_TAP_CKPT (checkpoint dir), TLALOC_TAP_DRAFTER (drafter config.json),
 * TLALOC_TAP_PROMPT (json array of prompt ids), TLALOC_TAP_OUT (output dir).
 *
 * bf16 weights (weightQuant NONE): the Kotlin PJRT runner stages f32/bf16, not the NVFP4
 * codes; bf16 precision is ample to tell the tap reductions apart. Writes each tap layer's
 * entering and after streams (`tapEnter$l.f32` / `tapAfter$l.f32`, `[rows, streams, hidden]`)
 * and a meta.json with the prompt ids, the greedy next token and the tap dims.
 */
class Qwen4TapProbeTest {

    @Test
    fun dumpTheWidenedTaps() {
        val ckptEnv = System.getenv("TLALOC_TAP_CKPT")
        val drafterEnv = System.getenv("TLALOC_TAP_DRAFTER")
        val promptEnv = System.getenv("TLALOC_TAP_PROMPT")
        val outEnv = System.getenv("TLALOC_TAP_OUT")
        assumeTrue(ckptEnv != null && drafterEnv != null && promptEnv != null && outEnv != null, "set TLALOC_TAP_* to run the tap probe")
        assumeTrue(PjrtBinaries.available && PjrtBinaries.cudaAvailable, "needs the PJRT CUDA plugin")
        val out = Path.of(outEnv!!).also { Files.createDirectories(it) }
        val prompt = (parseJson(Files.readString(Path.of(promptEnv!!))) as JsonArray).elements.map { (it as JsonNumber).value.toInt() }

        HfCheckpoint.open(Path.of(ckptEnv!!)).use { ckpt ->
            val drafter = DFlash2Config.parse(Files.readString(Path.of(drafterEnv!!)), ckpt.config)
            val config = ckpt.config.copy(dflash = drafter, mtpDraftTokens = 7, weightDType = BF16, weightQuant = WeightQuant.NONE)
            val blockSize = 16
            val context = 64
            val model = config.toDecodeModelShape(numBlocks = 8, blockSize = blockSize, stateSlots = 9)
            val spec = HfDecoderGraph.spec(config, model, DecodeBucket(1, context), DecodeGraphKind.PREFILL, prefillChunk = context)
                .copy(tapLayers = drafter.targetLayers)
            val fn = HfDecoderGraph.build(spec, config)

            PjrtSession(target = PjrtTarget.Cuda).use { session ->
                val weights = HashMap<String, PjrtBuffer>()
                val tmp = Files.createTempFile("qwen4-tap-weight", ".bin")
                for ((i, slot) in spec.weightSlots.withIndex()) {
                    Files.newOutputStream(tmp).use { HfStagedWeights.writeSlot(ckpt, config, i, it) }
                    val buf = ByteBuffer.wrap(Files.readAllBytes(tmp)).order(ByteOrder.LITTLE_ENDIAN)
                    val n = slot.type.dims.fold(1) { a, d -> a * d }
                    weights[slot.name] = when (slot.type.dtype) {
                        F32 -> session.bufferFromHostF32(FloatArray(n) { buf.getFloat(it * 4) }, slot.type.dims)
                        BF16 -> session.bufferFromHostBf16(ShortArray(n) { buf.getShort(it * 2) }, slot.type.dims)
                        else -> error("weight slot ${slot.name} dtype ${slot.type.dtype} not staged")
                    }
                }
                Files.deleteIfExists(tmp)

                val t = context
                val pad = t - prompt.size
                val mbs = spec.inputs.first { it.role == DecodeSlotRole.BLOCK_TABLES }.type.dims[1]
                val tokens = IntArray(t) { 0 }
                val positions = IntArray(t) { 0 }
                val slots = IntArray(t) { -1 }
                val tables = IntArray(mbs) { 0 }
                for (j in prompt.indices) {
                    tokens[pad + j] = prompt[j]
                    positions[pad + j] = j
                    slots[pad + j] = (j / blockSize) * blockSize + j % blockSize
                }
                val pages = (prompt.size + blockSize - 1) / blockSize
                for (j in 0 until pages) tables[j] = j
                val args = mapOf(
                    DecodeSlotRole.TOKEN_IDS to tokens, DecodeSlotRole.POSITIONS to positions,
                    DecodeSlotRole.SLOT_MAPPING to slots, DecodeSlotRole.BLOCK_TABLES to tables,
                    DecodeSlotRole.SEQ_LENS to intArrayOf(prompt.size),
                )
                val inputs = spec.inputs.map { slot ->
                    when (slot.role) {
                        DecodeSlotRole.WEIGHT -> weights.getValue(slot.name)
                        DecodeSlotRole.TOKEN_IDS, DecodeSlotRole.POSITIONS, DecodeSlotRole.SLOT_MAPPING,
                        DecodeSlotRole.BLOCK_TABLES, DecodeSlotRole.SEQ_LENS ->
                            session.bufferFromHostI32(args.getValue(slot.role), slot.type.dims)
                        else -> {
                            val n = slot.type.dims.fold(1) { a, d -> a * d }
                            when (slot.type.dtype) {
                                F32 -> session.bufferFromHostF32(FloatArray(n), slot.type.dims)
                                BF16 -> session.bufferFromHostBf16(ShortArray(n), slot.type.dims)
                                else -> session.bufferFromHostI32(IntArray(n), slot.type.dims)
                            }
                        }
                    }
                }
                val outs = session.executeOn(fn, inputs)
                val tapsJson = StringBuilder()
                var count = 0
                for ((idx, slot) in spec.outputs.withIndex()) {
                    if (!slot.name.startsWith("tap")) continue
                    val n = slot.type.dims.fold(1) { a, d -> a * d }
                    val data = outs[idx].toFloatArray(n)
                    val bb = ByteBuffer.allocate(4 * n).order(ByteOrder.LITTLE_ENDIAN)
                    data.forEach { bb.putFloat(it) }
                    Files.write(out.resolve(slot.name + ".f32"), bb.array())
                    if (count > 0) tapsJson.append(',')
                    tapsJson.append("\"${slot.name}\":[${slot.type.dims.joinToString(",")}]")
                    count++
                }
                val nextIdx = spec.outputs.indexOfFirst { it.role == DecodeSlotRole.NEXT_TOKENS }
                val next = outs[nextIdx].toFloatArray(1)[0].toInt()
                Files.writeString(out.resolve("meta.json"),
                    "{\"promptTokens\":[${prompt.joinToString(",")}],\"greedyNext\":$next,\"taps\":{$tapsJson}}")
                println("dumped $count tap tensors to $out; greedy next token $next")
                weights.values.forEach { runCatching { it.close() } }
                outs.forEach { runCatching { it.close() } }
            }
        }
    }
}
