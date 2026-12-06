package io.tlaloc.ir.inference

import io.tlaloc.core.BF16
import io.tlaloc.core.F32
import io.tlaloc.core.I8
import io.tlaloc.core.floatToBf16Bits
import io.tlaloc.core.io.JsonException
import java.io.OutputStream

// The bridge from "a tensor by role" to "the operand list a decode graph is
// called with". Its one job is the transpose of the Linears.

/**
 * Stage a checkpoint's weights into [HfDecoderGraph.weightSlots] order.
 *
 * ## The transpose, performed
 *
 * HF stores every
 * `nn.Linear` weight as `[out_features, in_features]` — because
 * `F.linear(x, W)` is `x @ W.T`. Tlaloc's [io.tlaloc.ir.OpKind.MATMUL]
 * contracts `last(A) × first(B)`, so a projection wants `[in, out]`. This
 * function is where the two meet, and it is deliberately the ONLY place: the
 * graph has no transpose node, and every downstream reader of a staged buffer
 * can assume math layout.
 *
 * WHY HOST-SIDE AND ONCE. The weight is a graph PARAMETER (see
 * [DecodeGraphSpec.weightSlots]), so an in-graph
 * [io.tlaloc.ir.OpKind.TRANSPOSE] has no constant to fold into and would
 * re-lay-out every projection matrix on every decode step — at TinyLlama's
 * shapes, ~1.1e9 element moves per token, to save a one-off pass at load.
 *
 * WHICH TENSORS. Exactly the ones [HfDecoderNames.isTransposedLinear] says: the
 * seven projections per layer and `lm_head`. A tied head has no slot: the
 * graph contracts the final hidden state against the embedding table's hidden
 * axis, so the table is on the device once (a separate transposed copy was
 * 594 MiB in f32 for Qwen3-0.6B). [HfDecoderConfig.tiedHeadCopy] stages the
 * copy anyway, as a control. The two RMSNorm gains are rank-1
 * and the embedding table is a LOOKUP, not a Linear — transposing either would
 * be a bug that a square model could not detect, which is why the inventory
 * check and this function both go through the same predicate rather than a
 * second list.
 *
 * ## Dtype
 *
 * A slot is staged in [HfDecoderConfig.weightDType]. For **f32** (Llama,
 * Qwen3) [io.tlaloc.core.io.WeightSource] widens bf16 bytes exactly
 * (bf16→f32 is lossless, it is a 16-bit left shift), and [stageAt] returns
 * the floats. For **bf16** (Muse Glimmer, 28 billion parameters, whose f32
 * copy would not fit the device) [writeSlot] copies the file's bf16 bytes to
 * the artifact a block at a time, transposing the Linears on the way, so no
 * tensor is ever widened and no JVM array holds more than [BLOCK_BYTES].
 *
 * Under [WeightQuant.INT8] a layer's Linear is staged as int8 codes and its
 * f32 per-output-channel scales, two slots ([quantizeInt8]); the codes are
 * the one array held whole, one byte per element.
 */
object HfStagedWeights {

    /**
     * Read every slot of [HfDecoderGraph.weightSlots] for [config] out of
     * [ckpt], transposing the Linears, and return them in call order.
     *
     * [config] may be a REDUCED copy of the checkpoint's own config (fewer
     * layers); the roles it implies are then a prefix-by-layer of the file's,
     * which is exactly what a reduced-layer certification wants. Everything
     * else — hidden size, head counts, vocab — must still match, and [load]
     * refuses per tensor if it does not because the dim check is
     * against the config it is handed.
     */
    fun stage(ckpt: HfCheckpoint, config: HfDecoderConfig = ckpt.config): List<FloatArray> {
        require(config.numLayers <= ckpt.config.numLayers) {
            "HfStagedWeights.stage: asked for ${config.numLayers} layers but the " +
                "checkpoint has ${ckpt.config.numLayers}"
        }
        val slots = HfDecoderGraph.weightSlots(config)
        val sources = HfDecoderGraph.weightSlotSources(config)
        check(slots.size == sources.size) {
            "HfStagedWeights: ${slots.size} slots vs ${sources.size} sources — " +
                "HfDecoderGraph.weightSlots and .weightSlotSources must stay in lockstep"
        }
        return slots.indices.map { i -> stageAt(ckpt, config, i) }
    }

    /**
     * One slot of [stage], by index, with nothing else resident.
     *
     * `ServingArtifactWriter` writes the staged weights
     * one file at a time, and a `List<FloatArray>` of TinyLlama-1.1B is 4.4 GB
     * of live heap for no reason — the exporter only ever looks at one tensor.
     * [stage] is now this function in a loop, so the two cannot disagree.
     */
    fun stageAt(ckpt: HfCheckpoint, config: HfDecoderConfig, index: Int): FloatArray {
        val slots = HfDecoderGraph.weightSlots(config)
        val sources = HfDecoderGraph.weightSlotSources(config)
        require(index in slots.indices) {
            "HfStagedWeights.stageAt: slot $index is outside 0..${slots.size - 1}"
        }
        val source = sources[index]
        if (source.fp4 != null && source.role.layerPart == DecoderLayerPart.PLE_TABLE) {
            val q = PleTableNvfp4.whole(ckpt, config, source.role)
            return when (source.fp4) {
                HfDecoderGraph.Fp4Slot.CODES -> FloatArray(q.codes.size) { (q.codes[it].toInt() and 0xFF).toFloat() }
                HfDecoderGraph.Fp4Slot.SCALES -> FloatArray(q.scales.size) { (q.scales[it].toInt() and 0xFF).toFloat() }
                HfDecoderGraph.Fp4Slot.SCALE2 -> floatArrayOf(q.scale2)
            }
        }
        if (source.fp4 != null) {
            val p = nvfp4(ckpt, config, source)
            return when (source.fp4) {
                HfDecoderGraph.Fp4Slot.CODES -> FloatArray(p.codes.size) { (p.codes[it].toInt() and 0xFF).toFloat() }
                HfDecoderGraph.Fp4Slot.SCALES -> FloatArray(p.scales.size) { (p.scales[it].toInt() and 0xFF).toFloat() }
                HfDecoderGraph.Fp4Slot.SCALE2 -> p.scale2.copyOf()
            }
        }
        if (HfDecoderNames.isQuantized(source.role, config)) {
            // The codes' values (the interpreter's convention for every dtype), or the scales.
            val q = if (isExperts(source.role)) quantizeExperts(ckpt, config, source.role) else quantize(ckpt, config, source)
            return if (source.scale) q.scales.copyOf() else q.codeValues()
        }
        if (source.fused.isNotEmpty()) return stageFused(ckpt, config, source)
        ckpt.expertParts(source.role)?.let { return stackExperts(ckpt, config, source.role, it) }
        return run {
            val i = index
            val role = source.role
            val slot = slots[i]
            if (readsHead(role, config)) ckpt.verifyTiedHead()
            val t = loadFor(ckpt, role, config)
            val data = t.toF32Array()
            val fileDims = t.dims
            val staged = if (HfDecoderNames.isTransposedLinear(role)) {
                require(fileDims.size == 2) {
                    "HfStagedWeights: $role is a Linear but its file tensor is " +
                        "${fileDims.toList()} — expected rank 2"
                }
                transpose(data, fileDims[0], fileDims[1])
            } else if (isConvKernel(role)) {
                // [C, 1, K] -> [K, C]: the middle axis is 1, so this is a transpose of [C, K].
                transpose(data, fileDims[0], fileDims[2])
            } else {
                data
            }
            val want = slot.type.dims.fold(1) { a, b -> a * b }
            check(staged.size == want) {
                "HfStagedWeights: slot '${slot.name}' wants $want elements " +
                    "(${slot.type.dims}) but $role staged ${staged.size} from " +
                    "${fileDims.toList()}"
            }
            staged
        }
    }

    /**
     * Load one role, verifying against [config] rather than the checkpoint's
     * own — so a reduced-layer config still gets the dim check, and a
     * reduced config that quietly disagrees about hidden size or head count
     * is caught at the tensor, by name, instead of inside a matmul.
     */
    private fun loadFor(
        ckpt: HfCheckpoint,
        role: DecoderWeightRole,
        config: HfDecoderConfig,
    ): io.tlaloc.core.io.LoadedTensor {
        val t = ckpt.load(role)
        val want = HfDecoderNames.expectedDims(role, config)
        // The drafts' head over a prefix of the vocabulary: the whole head, whose first rows the caller takes.
        val prefix = role == DecoderWeightRole.DraftHead && t.dims.size == 2 && t.dims[1] == want[1] && t.dims[0] >= want[0]
        if (!t.dims.contentEquals(want) && !prefix) {
            throw JsonException(
                "HfStagedWeights: ${ckpt.resolveName(role)} is ${t.dims.toList()} but the " +
                    "config this graph is being built for says ${want.toList()} — the reduced " +
                    "config disagrees with the checkpoint about something other than layer count",
            )
        }
        return t
    }

    /**
     * Whether staging [role] stages the head: the head's own slot, or the
     * embedding table when a tied head reads it directly. A tied checkpoint
     * that also stores `lm_head.weight` is then checked to store the table.
     */
    private fun readsHead(role: DecoderWeightRole, config: HfDecoderConfig): Boolean =
        role == DecoderWeightRole.LmHead ||
            (role == DecoderWeightRole.EmbedTokens && HfDecoderGraph.headReadsEmbedding(config))

    /**
     * A slot of several Linear weights ([HfDecoderGraph.WeightSlotSource.fused]):
     * the file tensors `[out_i, in]` stacked along the output axis, then
     * transposed to `[in, sum out_i]`.
     */
    private fun stageFused(ckpt: HfCheckpoint, config: HfDecoderConfig, source: HfDecoderGraph.WeightSlotSource): FloatArray {
        val parts = (listOf(source.role) + source.fused).map { loadFor(ckpt, it, config) }
        val cols = parts.first().dims[1]
        require(parts.all { it.dims.size == 2 && it.dims[1] == cols }) {
            "HfStagedWeights: the fused roles of ${source.role} do not share an input width: ${parts.map { it.dims.toList() }}"
        }
        val rows = parts.sumOf { it.dims[0] }
        val stacked = FloatArray(rows * cols)
        var at = 0
        for (t in parts) {
            val a = t.toF32Array()
            a.copyInto(stacked, at)
            at += a.size
        }
        return transpose(stacked, rows, cols)
    }

    /** Experts stored one by one ([HfCheckpoint.expertParts]), stacked into the role's `[E, ...]` tensor. */
    private fun stackExperts(ckpt: HfCheckpoint, config: HfDecoderConfig, role: DecoderWeightRole, parts: List<String>): FloatArray {
        val want = HfDecoderNames.expectedDims(role, config)
        val total = want.fold(1) { a, b -> a * b }
        val out = FloatArray(total)
        var at = 0
        val each = total / parts.size
        for (name in parts) {
            val t = ckpt.loadNamed(name)
            require(t.size == each) {
                "HfStagedWeights: '$name' is ${t.dims.toList()}; stacking ${parts.size} of them into ${want.toList()} needs $each elements each"
            }
            t.toF32Array().copyInto(out, at)
            at += each
        }
        return out
    }

    private fun isConvKernel(role: DecoderWeightRole): Boolean =
        role.layerPart?.isConvKernel == true

    /** The largest piece of a tensor [writeSlot] holds at once, in bytes. */
    const val BLOCK_BYTES: Int = 256 * 1024 * 1024

    /**
     * Write slot [index] to [out] as little-endian bytes of the slot's dtype
     * (math layout, the Linears transposed), and return the byte count.
     *
     * F32 slots are [stageAt]'s floats. BF16 slots whose file tensor is bf16
     * are copied without decoding, in blocks: a Linear stored `[rows, cols]`
     * is written `[cols, rows]` a band of output rows at a time, each band
     * filled by reading the source in chunks of input rows, so the embedding
     * table and the head (2.7 GB each for Muse Glimmer, more than a JVM array
     * holds) never sit in memory whole. A BF16 slot whose file tensor is not
     * bf16 is narrowed from [stageAt]'s floats, round to nearest even.
     *
     * @param blockBytes the largest piece held at once ([BLOCK_BYTES]; a test
     *   passes a small one to exercise the banded path on a small tensor).
     */
    fun writeSlot(
        ckpt: HfCheckpoint,
        config: HfDecoderConfig,
        index: Int,
        out: OutputStream,
        blockBytes: Int = BLOCK_BYTES,
    ): Long {
        require(blockBytes >= 2) { "HfStagedWeights.writeSlot: blockBytes must be >= 2, got $blockBytes" }
        val slots = HfDecoderGraph.weightSlots(config)
        val sources = HfDecoderGraph.weightSlotSources(config)
        require(index in slots.indices) {
            "HfStagedWeights.writeSlot: slot $index is outside 0..${slots.size - 1}"
        }
        val slot = slots[index]
        val role = sources[index].role
        sources[index].fp4?.let { kind ->
            if (role.layerPart == DecoderLayerPart.PLE_TABLE) return PleTableNvfp4.write(ckpt, config, role, kind, out)
            val p = nvfp4(ckpt, config, sources[index])
            when (kind) {
                HfDecoderGraph.Fp4Slot.CODES -> out.write(p.codes)
                HfDecoderGraph.Fp4Slot.SCALES -> out.write(p.scales)
                HfDecoderGraph.Fp4Slot.SCALE2 -> {
                    val buf = java.nio.ByteBuffer.allocate(4 * p.scale2.size).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                    for (v in p.scale2) buf.putFloat(v)
                    out.write(buf.array())
                }
            }
            return when (kind) {
                HfDecoderGraph.Fp4Slot.CODES -> p.codes.size.toLong()
                HfDecoderGraph.Fp4Slot.SCALES -> p.scales.size.toLong()
                HfDecoderGraph.Fp4Slot.SCALE2 -> 4L * p.scale2.size
            }
        }
        // An n-gram table stored in row shards: stream shard by shard, an FP8
        // shard dequantized by the table's one per-tensor scale. The whole table
        // is larger than a JVM array (Qwen4-35B-A3B: 160M rows x 128).
        ckpt.tableShards(role)?.let { shards ->
            return writeTableShards(ckpt, role, shards, slot.type.dtype, out)
        }
        when (slot.type.dtype) {
            I8, io.tlaloc.core.F8E4M3FN -> {
                val q = if (isExperts(role)) quantizeExperts(ckpt, config, role) else quantize(ckpt, config, sources[index], blockBytes)
                out.write(q.codes)
                return q.codes.size.toLong()
            }
            F32 -> {
                val data = stageAt(ckpt, config, index)
                val buf = java.nio.ByteBuffer.allocate(4 * 65536).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                var i = 0
                while (i < data.size) {
                    buf.clear()
                    val n = minOf(65536, data.size - i)
                    for (k in 0 until n) buf.putFloat(data[i + k])
                    out.write(buf.array(), 0, 4 * n)
                    i += n
                }
                return 4L * data.size
            }
            BF16 -> {
                if (sources[index].fused.isNotEmpty()) {
                    // bf16 -> f32 -> bf16 is exact, so the fused slot goes through the floats.
                    val data = stageAt(ckpt, config, index)
                    val bytes = ByteArray(2 * data.size)
                    for (k in data.indices) {
                        val b = floatToBf16Bits(data[k]).toInt()
                        bytes[2 * k] = b.toByte()
                        bytes[2 * k + 1] = (b shr 8).toByte()
                    }
                    out.write(bytes)
                    return bytes.size.toLong()
                }
                val parts = ckpt.expertParts(role)
                if (parts != null) {
                    // Expert by expert, as stored: a stack needs no transpose.
                    var written = 0L
                    for (name in parts) {
                        val pe = ckpt.entryNamed(name)
                        if (pe.wireDType != "BF16") {
                            val data = ckpt.loadNamed(name).toF32Array()
                            val bytes = ByteArray(2 * data.size)
                            for (k in data.indices) {
                                val b = floatToBf16Bits(data[k]).toInt()
                                bytes[2 * k] = b.toByte()
                                bytes[2 * k + 1] = (b shr 8).toByte()
                            }
                            out.write(bytes)
                            written += bytes.size
                        } else {
                            val buf = ByteArray(maxOf(1L, minOf(pe.byteLength, blockBytes.toLong())).toInt())
                            var off = 0L
                            while (off < pe.byteLength) {
                                val n = minOf(buf.size.toLong(), pe.byteLength - off).toInt()
                                ckpt.readBytesNamed(name, off, buf, 0, n)
                                out.write(buf, 0, n)
                                off += n
                            }
                            written += pe.byteLength
                        }
                    }
                    return written
                }
                if (readsHead(role, config)) ckpt.verifyTiedHead()
                if (ckpt.storesQuantized(role)) {
                    // Dequantized from the file's codes, then narrowed: bf16 of the exact values.
                    return writeBf16(stageAt(ckpt, config, index), out)
                }
                val e = ckpt.entry(role)
                val want = HfDecoderNames.expectedDims(role, config)
                if (e.dims != want.toList()) {
                    throw JsonException(
                        "HfStagedWeights: ${ckpt.resolveName(role)} is ${e.dims} but the config " +
                            "this graph is being built for says ${want.toList()}",
                    )
                }
                if (e.wireDType != "BF16") return writeBf16(stageAt(ckpt, config, index), out)
                return if (HfDecoderNames.isTransposedLinear(role) || isConvKernel(role)) {
                    copyTransposedBf16(ckpt, role, e.dims[0], e.dims.last(), out, blockBytes)
                } else {
                    copyBf16(ckpt, role, e.byteLength, out, blockBytes)
                }
            }
            else -> throw JsonException(
                "HfStagedWeights.writeSlot: slot '${slot.name}' is ${slot.type.dtype}; weights are " +
                    "staged as F32, BF16 or (quantized) I8",
            )
        }
    }

    /** One n-gram table shard at a time: [writeSlot]'s streaming path for a sharded table. */
    private fun writeTableShards(
        ckpt: HfCheckpoint,
        role: DecoderWeightRole,
        shards: List<String>,
        dtype: io.tlaloc.core.DType,
        out: OutputStream,
    ): Long {
        val scale = ckpt.tableScale(role)
        var written = 0L
        for (name in shards) {
            val pe = ckpt.entryNamed(name)
            require(pe.dims.size == 2) { "HfStagedWeights: table shard '$name' is ${pe.dims.toList()}, not [rows, dim]" }
            val n = pe.dims[0] * pe.dims[1]
            val values = FloatArray(n)
            if (pe.wireDType == "F8_E4M3") {
                val sc = scale ?: throw JsonException("HfStagedWeights: '$name' is fp8 with no weight_scale for its table")
                val codes = ByteArray(n)
                ckpt.readBytesNamed(name, 0, codes, 0, n)
                for (i in 0 until n) values[i] = io.tlaloc.core.f8e4m3fnToFloat(codes[i]) * sc
            } else {
                ckpt.loadNamed(name).toF32Array().copyInto(values)
            }
            written += when (dtype) {
                BF16 -> writeBf16(values, out)
                F32 -> {
                    val buf = java.nio.ByteBuffer.allocate(4 * 65536).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                    var i = 0
                    while (i < values.size) {
                        buf.clear()
                        val k = minOf(65536, values.size - i)
                        for (j in 0 until k) buf.putFloat(values[i + j])
                        out.write(buf.array(), 0, 4 * k)
                        i += k
                    }
                    4L * values.size
                }
                else -> throw JsonException("HfStagedWeights: table slot is $dtype; weights are staged as F32 or BF16")
            }
        }
        return written
    }

    /**
     * A Linear, or a fused group of Linears, quantized per output channel
     * ([WeightQuant]): [codes] in math layout `[in, out]` (int8 values or
     * e4m3fn bytes) and one [scales] entry per output channel.
     */
    class QuantizedLinear(val codes: ByteArray, val scales: FloatArray, val format: WeightQuant) {
        /** The codes' values: the int8 integers, or the e4m3fn numbers. */
        fun codeValues(): FloatArray = when (format) {
            WeightQuant.INT8 -> FloatArray(codes.size) { codes[it].toFloat() }
            WeightQuant.FP8 -> FloatArray(codes.size) { io.tlaloc.core.f8e4m3fnToFloat(codes[it]) }
            WeightQuant.NONE, WeightQuant.NVFP4 -> error("QuantizedLinear: ${format} is not per-channel codes")
        }
    }

    /**
     * Quantize [source]'s weight (its role, then its fused roles stacked along
     * the output axis) as [HfDecoderConfig.weightQuant] describes, per output
     * channel (a row of the file's `[out, in]`), from the checkpoint's values
     * widened (or dequantized) to f32:
     * - INT8: `scale = max|w| / 127`, `code = clamp(rint(w / scale), -127, 127)`;
     * - FP8: `scale = max|w| / 448`, `code = e4m3fn(w / scale)`.
     * A row of zeros has scale 1.
     *
     * The rows are read [blockBytes] at a time, so only the codes (one byte
     * per element) are held whole. The last result is kept, because the
     * exporter writes a weight's codes and then its scales as two slots.
     */
    fun quantize(
        ckpt: HfCheckpoint,
        config: HfDecoderConfig,
        source: HfDecoderGraph.WeightSlotSource,
        blockBytes: Int = BLOCK_BYTES,
    ): QuantizedLinear {
        val format = HfDecoderNames.quantOf(source.role, config)
        require(format != WeightQuant.NONE) { "HfStagedWeights.quantize: the config does not quantize ${source.role}" }
        val roles = listOf(source.role) + source.fused
        val key = Triple(ckpt, source.role, format)
        synchronized(this) {
            val hit = lastQuantized
            if (hit != null && hit.first == key) return hit.second
        }
        val dims = roles.map { r -> HfDecoderNames.expectedDims(r, config) }
        val cols = dims.first()[1]
        require(dims.all { it.size == 2 && it[1] == cols }) {
            "HfStagedWeights.quantize: the roles $roles do not share an input width: ${dims.map { it.toList() }}"
        }
        val rows = dims.sumOf { it[0] }
        require(rows.toLong() * cols <= Int.MAX_VALUE - 8) {
            "HfStagedWeights.quantize: ${source.role} has ${rows.toLong() * cols} elements, more than one array of codes holds"
        }
        val codes = ByteArray(rows * cols)
        val scales = FloatArray(rows)
        val row = FloatArray(cols)
        var r0 = 0
        for ((role, d) in roles.zip(dims)) {
            val wire = if (ckpt.storesQuantized(role)) "" else ckpt.entry(role).also { e ->
                // The drafts' head may read the head's first rows (HfDecoderConfig.mtpDraftVocab).
                val prefix = role == DecoderWeightRole.DraftHead && e.dims.size == 2 && e.dims[1] == d[1] && e.dims[0] >= d[0]
                if (e.dims != d.toList() && !prefix) {
                    throw JsonException(
                        "HfStagedWeights: ${ckpt.resolveName(role)} is ${e.dims} but the config this graph is being built for says ${d.toList()}",
                    )
                }
            }.wireDType
            forEachRow(ckpt, role, wire, d[0], cols, blockBytes, row) { r ->
                val o = r0 + r
                var max = 0f
                for (c in 0 until cols) max = maxOf(max, kotlin.math.abs(row[c]))
                when (format) {
                    WeightQuant.INT8 -> {
                        val scale = if (max == 0f) 1f else max / 127f
                        scales[o] = scale
                        for (c in 0 until cols) {
                            codes[c * rows + o] = Math.rint((row[c] / scale).toDouble()).coerceIn(-127.0, 127.0).toInt().toByte()
                        }
                    }
                    WeightQuant.FP8 -> {
                        val scale = if (max == 0f) 1f else max / io.tlaloc.core.F8E4M3FN_MAX
                        scales[o] = scale
                        for (c in 0 until cols) {
                            val q = (row[c] / scale).coerceIn(-io.tlaloc.core.F8E4M3FN_MAX, io.tlaloc.core.F8E4M3FN_MAX)
                            codes[c * rows + o] = io.tlaloc.core.floatToF8e4m3fn(q)
                        }
                    }
                    WeightQuant.NONE, WeightQuant.NVFP4 -> error("unreachable")
                }
            }
            r0 += d[0]
        }
        val result = QuantizedLinear(codes, scales, format)
        synchronized(this) { lastQuantized = key to result }
        return result
    }

    /** [data] narrowed to bf16 and written in pieces (a head's 2.5 GB is more than one array holds). */
    private fun writeBf16(data: FloatArray, out: OutputStream): Long {
        val piece = ByteArray(2 * 65536)
        var i = 0
        while (i < data.size) {
            val n = minOf(65536, data.size - i)
            for (k in 0 until n) {
                val b = floatToBf16Bits(data[i + k]).toInt()
                piece[2 * k] = b.toByte()
                piece[2 * k + 1] = (b shr 8).toByte()
            }
            out.write(piece, 0, 2 * n)
            i += n
        }
        return 2L * data.size
    }

    private var lastQuantized: Pair<Triple<HfCheckpoint, DecoderWeightRole, WeightQuant>, QuantizedLinear>? = null

    /** An NVFP4 weight packed for [io.tlaloc.ir.OpKind.NVFP4_MATMUL]: codes, group scales, a tensor scale per output row. */
    class PackedNvfp4(val codes: ByteArray, val scales: ByteArray, val scale2: FloatArray)

    /**
     * [source]'s weight (its role, then its fused roles stacked along the
     * output axis) as NVFP4, packed ([io.tlaloc.ir.Nvfp4MatmulAttrs.pack]): as
     * the checkpoint stores it when that is NVFP4, else rounded to NVFP4 from
     * its f32 values ([Nvfp4Quantizer]). Each part keeps its tensor scale, in
     * the row scales. The last result is kept: a weight's three slots are
     * written one after another.
     */
    fun nvfp4(ckpt: HfCheckpoint, config: HfDecoderConfig, source: HfDecoderGraph.WeightSlotSource): PackedNvfp4 {
        synchronized(this) {
            val hit = lastNvfp4
            if (hit != null && hit.first.first === ckpt && hit.first.second == source.role) return hit.second
        }
        if (source.role.layerPart?.isExperts == true) {
            val result = nvfp4Experts(ckpt, config, source.role)
            synchronized(this) { lastNvfp4 = (ckpt to source.role) to result }
            return result
        }
        val parts = (listOf(source.role) + source.fused).map { role ->
            val dims = HfDecoderNames.expectedDims(role, config)
            val (rows, cols) = dims[0] to dims[1]
            require(source.fused.isEmpty() || rows % 16 == 0) {
                "HfStagedWeights: $role has $rows rows; a stacked NVFP4 weight needs each part's rows in whole tiles of 16"
            }
            // The drafts' head over part of the vocabulary takes the head's first
            // rows, then its last (HfDecoderConfig.mtpDraftVocab and mtpDraftVocabTail).
            val tail = if (role == DecoderWeightRole.DraftHead) config.mtpDraftVocabTail else 0
            fun rowsOf(b: ByteArray, perRow: Int): ByteArray {
                val all = b.size / perRow
                return b.copyOf((rows - tail) * perRow) + b.copyOfRange((all - tail) * perRow, all * perRow)
            }
            fun prefix(q: Nvfp4Quantizer.Quantized): Nvfp4Quantizer.Quantized =
                if (role != DecoderWeightRole.DraftHead || q.codes.size.toLong() == rows.toLong() * cols / 2) {
                    q
                } else {
                    Nvfp4Quantizer.Quantized(rowsOf(q.codes, cols / 2), rowsOf(q.scales, cols / 16), q.scale2)
                }
            val q = ckpt.nvfp4(role)?.let(::prefix)?.also { q ->
                require(q.codes.size.toLong() == rows.toLong() * cols / 2 && q.scales.size.toLong() == rows.toLong() * cols / 16) {
                    "HfStagedWeights: ${ckpt.resolveName(role)} stores ${q.codes.size} NVFP4 code bytes and ${q.scales.size} scales; " +
                        "the config says [$rows, $cols]"
                }
            } ?: loadFor(ckpt, role, config).toF32Array().let { w ->
                val all = w.size / cols
                Nvfp4Quantizer.quantize(w.copyOf((rows - tail) * cols) + w.copyOfRange((all - tail) * cols, all * cols), rows, cols)
            }
            val (codes, scales) = io.tlaloc.ir.Nvfp4MatmulAttrs.pack(q.codes, q.scales, rows, cols)
            Triple(codes, scales, FloatArray(rows) { q.scale2 })
        }
        fun cat(xs: List<ByteArray>): ByteArray {
            val o = ByteArray(xs.sumOf { it.size })
            var at = 0
            for (x in xs) { x.copyInto(o, at); at += x.size }
            return o
        }
        val scale2 = FloatArray(parts.sumOf { it.third.size })
        var at = 0
        for (p in parts) { p.third.copyInto(scale2, at); at += p.third.size }
        val result = PackedNvfp4(cat(parts.map { it.first }), cat(parts.map { it.second }), scale2)
        synchronized(this) { lastNvfp4 = (ckpt to source.role) to result }
        return result
    }

    /**
     * A stack of experts `[E, N, K]` as NVFP4, each expert packed on its own:
     * from the checkpoint's per-expert tensors (an expert's gate and up
     * stacked), as stored when NVFP4, else rounded; or from a stacked tensor,
     * rounded expert by expert.
     */
    private fun nvfp4Experts(ckpt: HfCheckpoint, config: HfDecoderConfig, role: DecoderWeightRole): PackedNvfp4 {
        val (e, n, k) = HfDecoderNames.expectedDims(role, config).toList()
        val names = ckpt.expertParts(role)
        val stacked = if (names == null) ckpt.load(role).toF32Array() else null
        val perExpert = names?.let { it.size / e }
        val codes = java.io.ByteArrayOutputStream()
        val scales = java.io.ByteArrayOutputStream()
        val scale2 = FloatArray(e * n)
        for (ex in 0 until e) {
            val parts: List<Pair<Nvfp4Quantizer.Quantized, Int>> = if (names != null) {
                names.subList(ex * perExpert!!, (ex + 1) * perExpert).map { name ->
                    val rows = ckpt.entryNamed(name).dims[0].toInt()
                    (ckpt.nvfp4Named(name) ?: Nvfp4Quantizer.quantize(ckpt.loadNamed(name).toF32Array(), rows, k)) to rows
                }
            } else {
                listOf(Nvfp4Quantizer.quantize(stacked!!.copyOfRange(ex * n * k, (ex + 1) * n * k), n, k) to n)
            }
            require(parts.sumOf { it.second } == n) { "HfStagedWeights: expert $ex of $role has ${parts.sumOf { it.second }} rows, the config says $n" }
            val c = java.io.ByteArrayOutputStream()
            val s = java.io.ByteArrayOutputStream()
            var row = 0
            for ((q, rows) in parts) {
                c.write(q.codes)
                s.write(q.scales)
                for (i in 0 until rows) scale2[ex * n + row + i] = q.scale2
                row += rows
            }
            val (pc, ps) = io.tlaloc.ir.Nvfp4MatmulAttrs.pack(c.toByteArray(), s.toByteArray(), n, k)
            codes.write(pc)
            scales.write(ps)
        }
        return PackedNvfp4(codes.toByteArray(), scales.toByteArray(), scale2)
    }

    private var lastNvfp4: Pair<Pair<HfCheckpoint, DecoderWeightRole>, PackedNvfp4>? = null

    private fun isExperts(role: DecoderWeightRole) = role.layerPart?.isExperts == true

    /**
     * A stacked expert weight (`[E, out, in]`) quantized as [quantize] does,
     * per expert and output channel: [QuantizedLinear.codes] in the stored
     * layout `[E, out, in]` (not transposed: [io.tlaloc.ir.OpKind.MOE_EXPERTS]
     * reads it as stored) and scales `[E, out]`. Each expert's rows come from
     * the stacked tensor or from its own tensors ([HfCheckpoint.expertParts]),
     * dequantized when the checkpoint stores them quantized.
     */
    fun quantizeExperts(ckpt: HfCheckpoint, config: HfDecoderConfig, role: DecoderWeightRole): QuantizedLinear {
        val format = HfDecoderNames.quantOf(role, config)
        val key = Triple(ckpt, role, format)
        synchronized(this) {
            val hit = lastQuantized
            if (hit != null && hit.first == key) return hit.second
        }
        val dims = HfDecoderNames.expectedDims(role, config)
        val (e, out, cols) = dims.toList()
        val rows = e * out
        require(rows.toLong() * cols <= Int.MAX_VALUE - 8) { "HfStagedWeights.quantizeExperts: $role has ${rows.toLong() * cols} elements" }
        val codes = ByteArray(rows * cols)
        val scales = FloatArray(rows)
        fun quantRow(o: Int, row: FloatArray, from: Int) {
            var max = 0f
            for (c in 0 until cols) max = maxOf(max, kotlin.math.abs(row[from + c]))
            when (format) {
                WeightQuant.INT8 -> {
                    val scale = if (max == 0f) 1f else max / 127f
                    scales[o] = scale
                    for (c in 0 until cols) codes[o * cols + c] = Math.rint((row[from + c] / scale).toDouble()).coerceIn(-127.0, 127.0).toInt().toByte()
                }
                WeightQuant.FP8 -> {
                    val scale = if (max == 0f) 1f else max / io.tlaloc.core.F8E4M3FN_MAX
                    scales[o] = scale
                    for (c in 0 until cols) {
                        codes[o * cols + c] = io.tlaloc.core.floatToF8e4m3fn(
                            (row[from + c] / scale).coerceIn(-io.tlaloc.core.F8E4M3FN_MAX, io.tlaloc.core.F8E4M3FN_MAX),
                        )
                    }
                }
                WeightQuant.NONE, WeightQuant.NVFP4 -> error("unreachable")
            }
        }
        val parts = ckpt.expertParts(role)
        if (parts != null) {
            var o = 0
            for (name in parts) {
                val t = ckpt.loadNamed(name).toF32Array()
                val n = t.size / cols
                for (r in 0 until n) quantRow(o + r, t, r * cols)
                o += n
            }
        } else {
            val wire = if (ckpt.storesQuantized(role)) "" else ckpt.entry(role).wireDType
            val row = FloatArray(cols)
            forEachRow(ckpt, role, wire, rows, cols, BLOCK_BYTES, row) { r -> quantRow(r, row, 0) }
        }
        val result = QuantizedLinear(codes, scales, format)
        synchronized(this) { lastQuantized = key to result }
        return result
    }

    /**
     * Call [body] with each row of a `[rows, cols]` tensor widened to f32 in
     * [row], reading whole rows [blockBytes] at a time. BF16 and F32 files
     * are read in place; any other wire dtype is loaded whole.
     */
    private inline fun forEachRow(
        ckpt: HfCheckpoint,
        role: DecoderWeightRole,
        wire: String,
        rows: Int,
        cols: Int,
        blockBytes: Int,
        row: FloatArray,
        body: (Int) -> Unit,
    ) {
        val width = when (wire) {
            "BF16" -> 2
            "F32" -> 4
            else -> 0
        }
        if (width == 0) {
            val all = ckpt.load(role).toF32Array()
            for (r in 0 until rows) {
                System.arraycopy(all, r * cols, row, 0, cols)
                body(r)
            }
            return
        }
        val chunkRows = maxOf(1, minOf(rows.toLong(), blockBytes / (width.toLong() * cols)).toInt())
        val chunk = ByteArray(width * chunkRows * cols)
        val buf = java.nio.ByteBuffer.wrap(chunk).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        var r0 = 0
        while (r0 < rows) {
            val rc = minOf(chunkRows, rows - r0)
            ckpt.readBytes(role, width.toLong() * r0 * cols, chunk, 0, width * rc * cols)
            for (r in 0 until rc) {
                val base = width * r * cols
                if (width == 2) {
                    for (c in 0 until cols) {
                        val bits = (buf.getShort(base + 2 * c).toInt() and 0xFFFF) shl 16
                        row[c] = Float.fromBits(bits)
                    }
                } else {
                    for (c in 0 until cols) row[c] = buf.getFloat(base + 4 * c)
                }
                body(r0 + r)
            }
            r0 += rc
        }
    }

    private fun copyBf16(
        ckpt: HfCheckpoint,
        role: DecoderWeightRole,
        length: Long,
        out: OutputStream,
        blockBytes: Int,
    ): Long {
        val buf = ByteArray(maxOf(1L, minOf(length, blockBytes.toLong())).toInt())
        var at = 0L
        while (at < length) {
            val n = minOf(buf.size.toLong(), length - at).toInt()
            ckpt.readBytes(role, at, buf, 0, n)
            out.write(buf, 0, n)
            at += n
        }
        return length
    }

    /**
     * `[rows, cols]` bf16 in the file → `[cols, rows]` in [out], in bands of
     * output rows. Each band reads the whole source once, in chunks of whole
     * input rows; a matrix up to `blockBytes` is one band and one read.
     */
    private fun copyTransposedBf16(
        ckpt: HfCheckpoint,
        role: DecoderWeightRole,
        rows: Int,
        cols: Int,
        out: OutputStream,
        blockBytes: Int,
    ): Long {
        val bandCols = maxOf(1, minOf(cols.toLong(), blockBytes / (2L * rows)).toInt())
        val chunkRows = maxOf(1, minOf(rows.toLong(), blockBytes / (2L * cols)).toInt())
        val band = ByteArray(2 * bandCols * rows)
        val chunk = ByteArray(2 * chunkRows * cols)
        var c0 = 0
        while (c0 < cols) {
            val bc = minOf(bandCols, cols - c0)
            var r0 = 0
            while (r0 < rows) {
                val rc = minOf(chunkRows, rows - r0)
                ckpt.readBytes(role, 2L * r0 * cols, chunk, 0, 2 * rc * cols)
                for (r in 0 until rc) {
                    val src = 2 * (r * cols + c0)
                    for (c in 0 until bc) {
                        val dst = 2 * (c * rows + r0 + r)
                        band[dst] = chunk[src + 2 * c]
                        band[dst + 1] = chunk[src + 2 * c + 1]
                    }
                }
                r0 += rc
            }
            out.write(band, 0, 2 * bc * rows)
            c0 += bc
        }
        return 2L * rows * cols
    }

    /** Row-major `[rows, cols]` → `[cols, rows]`. */
    fun transpose(src: FloatArray, rows: Int, cols: Int): FloatArray {
        require(src.size == rows * cols) {
            "HfStagedWeights.transpose: ${src.size} elements is not $rows x $cols"
        }
        val out = FloatArray(src.size)
        for (r in 0 until rows) {
            val base = r * cols
            for (c in 0 until cols) out[c * rows + r] = src[base + c]
        }
        return out
    }
}
