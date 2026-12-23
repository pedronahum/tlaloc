package io.tlaloc.ir.inference

import io.tlaloc.core.io.JsonException
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.LoadedTensor
import io.tlaloc.core.io.SafetensorsEntry
import io.tlaloc.core.io.SafetensorsFile
import io.tlaloc.core.io.SafetensorsIndex
import io.tlaloc.core.io.WeightSource
import io.tlaloc.core.io.parseJson
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path

// The only part of HF checkpoint ingestion that touches a filesystem: open a
// checkpoint directory, read its config.json, and hand back tensors by
// [DecoderWeightRole]. Names, shapes and the [out, in] Linear layout are
// HfDecoder.kt in commonMain. Sharding is SafetensorsIndex.openCheckpoint's
// job: it returns one WeightSource over `model.safetensors` or
// `model.safetensors.index.json`.

/**
 * A HuggingFace decoder-only checkpoint directory (any [HfModelFamily]),
 * opened for reading by role.
 *
 * ```
 * HfCheckpoint.open(dir).use { ckpt ->
 *     val q = ckpt.load(DecoderWeightRole.Layer(0, DecoderLayerPart.Q_PROJ))
 *     val shape = ckpt.config.toDecodeModelShape(numBlocks = 64, blockSize = 16)
 * }
 * ```
 *
 * **Every [load] verifies dims against [HfDecoderNames.expectedDims] before
 * returning.** REJECTED: loading first and letting the graph builder discover
 * the mismatch — by then the tensor is a `FloatArray` with no name attached,
 * and the report degenerates to a shape error from inside a matmul. The whole
 * value of a name mapping is that it can say *`model.layers.7.mlp.down_proj.weight`
 * is `[5632, 2048]` and this config says `[2048, 5632]`* at the moment the
 * bytes are read.
 */
/** A target's tensors and, under [HfDecoderNames.DRAFT_PREFIX], its draft's. */
private class PrefixedDraftSource(private val target: WeightSource, private val draft: WeightSource) : WeightSource {
    override val names: Set<String> = target.names + draft.names.map { HfDecoderNames.DRAFT_PREFIX + it }
    private fun own(name: String) = name.removePrefix(HfDecoderNames.DRAFT_PREFIX)
    private fun source(name: String) = if (name.startsWith(HfDecoderNames.DRAFT_PREFIX)) draft else target
    override fun load(name: String) = source(name).load(own(name))
    override fun entry(name: String) = source(name).entry(own(name))
    override fun readBytes(name: String, byteOffset: Long, into: ByteArray, offset: Int, length: Int) =
        source(name).readBytes(own(name), byteOffset, into, offset, length)
    override fun close() {
        target.close()
        draft.close()
    }
}

/**
 * A target's tensors plus its LoopRes router's, from the
 * `loopres_adapter/adapter.safetensors` side-car. The adapter's tensors are
 * already named `loopres.*`, so no prefix is added; a name the adapter holds
 * comes from it, everything else from the target.
 */
private class LoopResAdapterSource(private val target: WeightSource, private val adapter: SafetensorsFile) : WeightSource {
    override val names: Set<String> = target.names + adapter.names
    private fun isAdapter(name: String) = name in adapter.names
    override fun load(name: String) = if (isAdapter(name)) adapter.load(name) else target.load(name)
    override fun entry(name: String) = if (isAdapter(name)) adapter.entry(name) else target.entry(name)
    override fun readBytes(name: String, byteOffset: Long, into: ByteArray, offset: Int, length: Int) =
        if (isAdapter(name)) adapter.readBytes(name, byteOffset, into, offset, length)
        else target.readBytes(name, byteOffset, into, offset, length)
    override fun close() {
        target.close()
        adapter.close()
    }
}

class HfCheckpoint private constructor(
    val dir: Path,
    val config: HfDecoderConfig,
    private val weights: WeightSource,
    /**
     * Whether `lm_head.weight` is present in the file. A tied checkpoint may
     * carry it too (Qwen3-0.6B does, as a copy of the embedding table); see
     * [open] for what is refused.
     */
    val lmHeadPresent: Boolean,
) : AutoCloseable {

    /** Every tensor name the checkpoint holds, from the header (or the index). */
    val names: Set<String> get() = weights.names

    /** True when the head reuses the embedding table, as config.json says. */
    val tiedEmbeddings: Boolean get() = config.tieWordEmbeddings

    /**
     * The name in the file that a role's bytes come from. Under tied
     * embeddings [DecoderWeightRole.LmHead] resolves to
     * [HfDecoderNames.EMBED_TOKENS], which is what transformers does: it ties
     * `lm_head.weight` to the embedding table and ignores a stored copy.
     * That is sound because both are `[vocab, hidden]` (the head is `x @ E^T`,
     * the lookup is `E[token]`).
     */
    fun resolveName(role: DecoderWeightRole): String {
        val name = if ((role == DecoderWeightRole.LmHead || role == DecoderWeightRole.DraftHead) && tiedEmbeddings) {
            HfDecoderNames.hfName(DecoderWeightRole.EmbedTokens, config.family)
        } else {
            HfDecoderNames.hfName(role, config.family)
        }
        // NemoChonk's layers.N indices are the hybrid pattern's character positions, not the
        // physical layer index (the MoE sublayer shares its mixer's index).
        if (config.family == HfModelFamily.NemoChonk && role is DecoderWeightRole.Layer && config.checkpointLayerIndices.isNotEmpty()) {
            val ci = config.checkpointLayerIndices[role.layer]
            return "layers.$ci." + name.substringAfter("layers.${role.layer}.")
        }
        return name
    }

    /**
     * The file tensors of a stacked expert role ([DecoderLayerPart.isExperts])
     * in stacking order, when the checkpoint stores its experts one by one
     * (`mlp.experts.N.gate_proj.weight`, `.up_proj`, `.down_proj`: what
     * transformers' `save_pretrained` writes); null when it stores the stack
     * under the role's own name (`mlp.experts.gate_up_proj`, the Hub layout)
     * or the role is not an expert stack. `gate_up` interleaves each expert's
     * gate and up, so expert `e` is rows `[2e I, 2(e+1) I)` of the stack.
     */
    fun expertParts(role: DecoderWeightRole): List<String>? {
        val part = role.layerPart
        if (part?.isExperts != true) return null
        val stacked = resolveName(role)
        if (stacked in weights.names) return null
        val m = config.moe ?: return null
        // `...mlp.experts.gate_up_proj` -> `...mlp.experts.`, for a layer of the model or of the MTP head.
        val base = stacked.substringBeforeLast("experts.") + "experts."
        // NemoChonk stores one up-only w1 (squared-ReLU, no gate) and w2 per expert.
        if (config.family == HfModelFamily.NemoChonk) {
            return (0 until m.numExperts).map { e ->
                if (part == DecoderLayerPart.EXPERTS_GATE_UP) "$base$e.w1.weight" else "$base$e.w2.weight"
            }
        }
        return (0 until m.numExperts).flatMap { e ->
            if (part == DecoderLayerPart.EXPERTS_GATE_UP) {
                listOf("$base$e.gate_proj.weight", "$base$e.up_proj.weight")
            } else {
                listOf("$base$e.down_proj.weight")
            }
        }
    }

    /**
     * The row shards of an n-gram table ([DecoderLayerPart.PLE_TABLE]) in order
     * (`ngram_embedding.shard_N.weight`, as transformers' `save_pretrained` and
     * the Hub store it), or null when the file holds the table under its own
     * name or [role] is not a table.
     */
    fun tableShards(role: DecoderWeightRole): List<String>? {
        if (role.layerPart != DecoderLayerPart.PLE_TABLE) return null
        val whole = resolveName(role)
        if (whole in weights.names) return null
        val base = whole.removeSuffix(".weight")
        val shards = generateSequence(0) { it + 1 }.map { "$base.shard_$it.weight" }.takeWhile { it in weights.names }.toList()
        return shards.ifEmpty { null }
    }

    /** The per-tensor scale of an FP8 n-gram table stored in shards, or null when it is stored unquantized. */
    fun tableScale(role: DecoderWeightRole): Float? {
        val name = resolveName(role).removeSuffix(".weight") + ".weight_scale"
        return if (name in weights.names) weights.load(name).toF32Array().single() else null
    }

    /** An n-gram table's shards read and stacked to f32 `[rows, dim]`, an FP8 table times its scale. */
    private fun loadTable(role: DecoderWeightRole, shards: List<String>): LoadedTensor {
        val scale = tableScale(role)
        val parts = shards.map { name ->
            val t = weights.load(name)
            if (weights.entry(name).wireDType == "F8_E4M3") {
                val c = t.bytes()
                val sc = scale ?: throw JsonException("HfCheckpoint: '$name' is fp8 with no weight_scale for its table")
                t.dims to FloatArray(c.size) { io.tlaloc.core.f8e4m3fnToFloat(c[it]) * sc }
            } else {
                t.dims to t.toF32Array()
            }
        }
        val cols = parts.first().first[1]
        require(parts.all { it.first.size == 2 && it.first[1] == cols }) { "HfCheckpoint: the shards of $role differ in width: ${parts.map { it.first.toList() }}" }
        val rows = parts.sumOf { it.first[0] }
        val out = FloatArray(rows * cols)
        var at = 0
        for ((_, a) in parts) {
            a.copyInto(out, at)
            at += a.size
        }
        return LoadedTensor(resolveName(role), io.tlaloc.core.F32, intArrayOf(rows, cols), io.tlaloc.core.HostF32Storage(out))
    }

    /**
     * Check that the n-gram hash constants the file stores for layer [layer]
     * (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`)
     * are the ones [PleConfig] computes, and return their names.
     */
    fun verifyPleBuffers(layer: Int): List<String> {
        val p = config.ple ?: throw JsonException("HfCheckpoint: $dir has no n-gram memory")
        val i = p.layers.indexOf(layer)
        require(i >= 0) { "HfCheckpoint: layer $layer has no n-gram memory" }
        val base = "${config.family.modelPrefix}layers.$layer.ple.ple_embedding."
        val want = mapOf(
            "${base}layer_multipliers" to p.multipliers(i),
            "${base}ngram_heads_vocab_sizes" to p.moduli(i),
            "${base}ngram_heads_offsets" to p.offsets(i),
        )
        for ((name, values) in want) {
            if (name !in weights.names) continue
            val b = java.nio.ByteBuffer.wrap(weights.load(name).bytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            val got = List(b.remaining() / 8) { b.getLong() }
            if (got != values) {
                throw JsonException("HfCheckpoint: '$name' is $got but the config's hash gives $values; refused by name")
            }
        }
        return want.keys.filter { it in weights.names }
    }

    /** One file tensor by name (an expert part of [expertParts]), dequantized when the file stores it quantized. */
    fun loadNamed(name: String): LoadedTensor = dequantized(name) ?: weights.load(name)

    /** True when the file stores [role]'s weight quantized ([dequantized] reads it). */
    fun storesQuantized(role: DecoderWeightRole): Boolean {
        val parts = expertParts(role)
        val name = parts?.firstOrNull() ?: resolveName(role)
        return name in weights.names && quantFormat(name) != null
    }

    /**
     * [role]'s weight as the file stores it when that is NVFP4: codes `[out, in / 2]`,
     * e4m3 group scales `[out, in / 16]` and the tensor scale; null for any other storage.
     */
    fun nvfp4(role: DecoderWeightRole): Nvfp4Quantizer.Quantized? = nvfp4Named(resolveName(role))

    /** [nvfp4] for one file tensor by name (an expert part of [expertParts]). */
    fun nvfp4Named(name: String): Nvfp4Quantizer.Quantized? {
        if (name !in weights.names) return null
        val base = name.removeSuffix(".weight")
        return when (quantFormat(name)) {
            QuantFormat.NVFP4 -> Nvfp4Quantizer.Quantized(
                weights.load(name).bytes(),
                weights.load("$base.weight_scale").bytes(),
                weights.load("$base.weight_scale_2").toF32Array()[0],
            )
            // NemoChonk's MXFP4 experts convert to NVFP4 for the fused experts (item 5).
            QuantFormat.MXFP4 -> {
                val codes = weights.load(name)
                val rows = codes.dims[0]
                val cols = 2 * codes.dims[1]
                Mxfp4.toNvfp4(codes.bytes(), weights.load("$base.weight_scale").bytes(), rows, cols)
            }
            else -> null
        }
    }

    private enum class QuantFormat { FP8_TENSOR, FP8_BLOCK, NVFP4, MXFP4, MXFP8 }

    private fun quantFormat(name: String): QuantFormat? {
        if (!name.endsWith(".weight")) return null
        val base = name.removeSuffix(".weight")
        return when (weights.entry(name).wireDType) {
            "F8_E4M3" -> when {
                "$base.weight_scale" in weights.names -> QuantFormat.FP8_TENSOR
                "$base.weight_scale_inv" in weights.names -> QuantFormat.FP8_BLOCK
                // NemoChonk's MXFP8 trunk: e4m3 codes with a ue8m0 scale per 32 (qscale_weight).
                "$base.qscale_weight" in weights.names -> QuantFormat.MXFP8
                else -> throw JsonException("HfCheckpoint: '$name' is fp8 with no weight_scale, weight_scale_inv or qscale_weight beside it")
            }
            "U8" -> when {
                "$base.weight_scale" in weights.names && "$base.weight_scale_2" in weights.names -> QuantFormat.NVFP4
                // NemoChonk's MXFP4 experts: packed e2m1 with a ue8m0 scale per 32, no tensor scale.
                "$base.weight_scale" in weights.names -> QuantFormat.MXFP4
                else -> throw JsonException("HfCheckpoint: '$name' is U8 without NVFP4's weight_scale and weight_scale_2, or MXFP4's weight_scale, beside it")
            }
            else -> null
        }
    }

    /**
     * A quantized weight read back to f32, exactly:
     * - ModelOpt FP8: `w = code * weight_scale` (one scale, or one per output row);
     * - block FP8: `w[o, i] = code * weight_scale_inv[o / 128, i / 128]`;
     * - ModelOpt NVFP4: two e2m1 codes per byte (low nibble first),
     *   `w[o, i] = code * weight_scale[o, i / 16] * weight_scale_2` (e4m3 scales per 16, one f32).
     * Null for a tensor stored unquantized.
     */
    private fun dequantized(name: String): LoadedTensor? {
        if (name !in weights.names) return null
        val format = quantFormat(name) ?: return null
        val base = name.removeSuffix(".weight")
        val codes = weights.load(name)
        val rows = codes.dims[0]
        val out: FloatArray
        val cols: Int
        when (format) {
            QuantFormat.FP8_TENSOR -> {
                cols = codes.dims[1]
                val c = codes.bytes()
                val s = weights.load("$base.weight_scale").toF32Array()
                require(s.size == 1 || s.size == rows) { "HfCheckpoint: '$base.weight_scale' has ${s.size} values for $rows rows" }
                out = FloatArray(rows * cols) { k -> io.tlaloc.core.f8e4m3fnToFloat(c[k]) * s[if (s.size == 1) 0 else k / cols] }
            }
            QuantFormat.FP8_BLOCK -> {
                cols = codes.dims[1]
                val c = codes.bytes()
                val st = weights.load("$base.weight_scale_inv")
                val s = st.toF32Array()
                val sc = st.dims[1]
                require(st.dims[0] == (rows + FP8_BLOCK - 1) / FP8_BLOCK && sc == (cols + FP8_BLOCK - 1) / FP8_BLOCK) {
                    "HfCheckpoint: '$base.weight_scale_inv' is ${st.dims.toList()}; blocks of $FP8_BLOCK x $FP8_BLOCK over " +
                        "[$rows, $cols] need [${(rows + FP8_BLOCK - 1) / FP8_BLOCK}, ${(cols + FP8_BLOCK - 1) / FP8_BLOCK}]"
                }
                out = FloatArray(rows * cols) { k ->
                    io.tlaloc.core.f8e4m3fnToFloat(c[k]) * s[(k / cols) / FP8_BLOCK * sc + (k % cols) / FP8_BLOCK]
                }
            }
            QuantFormat.NVFP4 -> {
                cols = 2 * codes.dims[1]
                val c = codes.bytes()
                val s = weights.load("$base.weight_scale")
                val sb = s.bytes()
                val groups = s.dims[1]
                require(groups * 16 == cols) { "HfCheckpoint: '$base.weight_scale' has $groups groups for $cols columns (NVFP4 scales per 16)" }
                val g = weights.load("$base.weight_scale_2").toF32Array()[0]
                out = FloatArray(rows * cols) { k ->
                    val o = k / cols
                    val i = k % cols
                    val b = c[o * (cols / 2) + i / 2].toInt()
                    val code = if (i % 2 == 0) b and 0xF else (b ushr 4) and 0xF
                    io.tlaloc.core.f4e2m1ToFloat(code) * io.tlaloc.core.f8e4m3fnToFloat(sb[o * groups + i / 16]) * g
                }
            }
            QuantFormat.MXFP4 -> {
                // NemoChonk's routed experts: packed e2m1 (even element low nibble) + ue8m0 per 32.
                cols = 2 * codes.dims[1]
                val s = weights.load("$base.weight_scale")
                require(s.dims[1] * Mxfp4.GROUP == cols) {
                    "HfCheckpoint: '$base.weight_scale' has ${s.dims[1]} groups for $cols columns (MXFP4 scales per ${Mxfp4.GROUP})"
                }
                out = Mxfp4.dequantize(codes.bytes(), s.bytes(), rows, cols)
            }
            QuantFormat.MXFP8 -> {
                // NemoChonk's MXFP8 trunk/shared/dense: e4m3 codes + ue8m0 per 32 (qscale_weight).
                cols = codes.dims[1]
                val c = codes.bytes()
                val s = weights.load("$base.qscale_weight")
                val groups = s.dims[1]
                require(groups * Mxfp4.GROUP == cols) {
                    "HfCheckpoint: '$base.qscale_weight' has $groups groups for $cols columns (MXFP8 scales per ${Mxfp4.GROUP})"
                }
                val sb = s.bytes()
                out = FloatArray(rows * cols) { k ->
                    val o = k / cols
                    val i = k % cols
                    io.tlaloc.core.f8e4m3fnToFloat(c[k]) * Mxfp4.scale(sb[o * groups + i / Mxfp4.GROUP].toInt() and 0xFF)
                }
            }
        }
        return LoadedTensor(name, io.tlaloc.core.F32, intArrayOf(rows, cols), io.tlaloc.core.HostF32Storage(out))
    }

    /** The header entry of one file tensor by name. */
    fun entryNamed(name: String): SafetensorsEntry = weights.entry(name)

    /** Raw bytes of one file tensor by name. */
    fun readBytesNamed(name: String, byteOffset: Long, into: ByteArray, offset: Int = 0, length: Int = into.size - offset) =
        weights.readBytes(name, byteOffset, into, offset, length)

    /** Load one role's tensor, dims verified against the config. */
    fun load(role: DecoderWeightRole): LoadedTensor {
        val name = resolveName(role)
        tableShards(role)?.let { shards ->
            val t = loadTable(role, shards)
            val want = HfDecoderNames.expectedDims(role, config)
            if (!t.dims.contentEquals(want)) {
                throw JsonException("HfCheckpoint: the shards of '$name' stack to ${t.dims.toList()} but this config says ${want.toList()}")
            }
            return t
        }
        if (name !in weights.names) {
            throw JsonException(
                "HfCheckpoint: $dir has no tensor '$name' for role $role — the checkpoint " +
                    "holds ${weights.names.size} tensors and this mapping expected " +
                    "${HfDecoderNames.roles(config).size} roles",
            )
        }
        val t = dequantized(name) ?: weights.load(name)
        val want = HfDecoderNames.expectedDims(role, config)
        if (!t.dims.contentEquals(want)) {
            throw JsonException(
                "HfCheckpoint: '$name' is ${t.dims.toList()} but this config " +
                    "(hidden=${config.hiddenSize}, heads=${config.numHeads}, " +
                    "kvHeads=${config.numKvHeads}, headDim=${config.headDim}, " +
                    "intermediate=${config.intermediateSize}, vocab=${config.vocabSize}) says " +
                    "${want.toList()}. HF stores Linear weights TRANSPOSED as [out, in]; if the " +
                    "two are reverses of each other, that convention is what disagrees",
            )
        }
        return t
    }

    /**
     * The header entry of one role's tensor, dims verified against the
     * config, without reading its bytes. Pair with [readBytes] to read a
     * tensor too large for one JVM array.
     */
    fun entry(role: DecoderWeightRole): SafetensorsEntry {
        val name = resolveName(role)
        if (name !in weights.names) {
            throw JsonException("HfCheckpoint: $dir has no tensor '$name' for role $role")
        }
        val e = weights.entry(name)
        val want = HfDecoderNames.expectedDims(role, config)
        if (e.dims != want.toList()) {
            throw JsonException(
                "HfCheckpoint: '$name' is ${e.dims} but this config says ${want.toList()}",
            )
        }
        return e
    }

    /** Raw bytes of one role's tensor, [length] of them from [byteOffset]; see [WeightSource.readBytes]. */
    fun readBytes(role: DecoderWeightRole, byteOffset: Long, into: ByteArray, offset: Int = 0, length: Int = into.size - offset) =
        weights.readBytes(resolveName(role), byteOffset, into, offset, length)

    /**
     * Check the whole inventory WITHOUT reading a single weight byte: every
     * role the config implies has a name in the file, every mapped dim agrees,
     * and nothing in the file is left unmapped. Returns the unmapped names,
     * which are a fact rather than an error (`model.rotary_emb.inv_freq` is a
     * derived buffer some transformers vintages persisted).
     *
     * This is the cheap gate a serving loader wants before it commits memory,
     * and it is the test hook that lets a 1.1B checkpoint be verified in
     * milliseconds. [with] is the config whose roles are checked: the
     * checkpoint's, or a copy with MTP drafts to check the head's tensors too.
     */
    fun verifyInventory(with: HfDecoderConfig = config): List<String> {
        val expected = LinkedHashSet<String>()
        for (role in HfDecoderNames.roles(with)) {
            val name = resolveName(role)
            val parts = expertParts(role)
            if (parts != null && parts.all { it in weights.names }) {
                expected += parts
                // Each part's scales are read with it (block FP8's weight_scale_inv included).
                // input_scale is ModelOpt's static activation calibration, inert for the
                // dynamic-activation quantization the graph runs.
                for (p in parts) {
                    val base = p.removeSuffix(".weight")
                    expected += listOf("$base.weight_scale", "$base.weight_scale_2", "$base.weight_scale_inv", "$base.input_scale", "$base.qscale_weight").filter { it in weights.names }
                }
                continue
            }
            val shards = tableShards(role)
            if (shards != null) {
                expected += shards
                if (tableScale(role) != null) expected += name.removeSuffix(".weight") + ".weight_scale"
                expected += verifyPleBuffers((role as DecoderWeightRole.Layer).layer)
                continue
            }
            expected += name
            if (name !in weights.names) {
                throw JsonException(
                    "HfCheckpoint: $dir is missing '$name' (role $role)",
                )
            }
            // A quantized weight's scales are read with it; input_scale is inert (above).
            val base = name.removeSuffix(".weight")
            expected += listOf("$base.weight_scale", "$base.weight_scale_2", "$base.weight_scale_inv", "$base.input_scale", "$base.qscale_weight").filter { it in weights.names }
        }
        // A tied checkpoint's stored copy of the head is accounted for by
        // verifyTiedHead, not left over.
        if (tiedEmbeddings && lmHeadPresent) expected += HfDecoderNames.LM_HEAD
        return weights.names.filter { it !in expected }
    }

    /**
     * For a tied checkpoint that also stores `lm_head.weight`: check that the
     * stored head is bit-for-bit the embedding table. transformers ignores
     * the stored copy of a tied head, and so does [resolveName]; if the two
     * differ, the file's head is not the one config.json describes and
     * serving either would disagree with somebody, so it is refused by name.
     * A no-op for an untied checkpoint or a tied one without the copy.
     */
    fun verifyTiedHead() {
        if (!tiedEmbeddings || !lmHeadPresent) return
        val head = weights.load(HfDecoderNames.LM_HEAD)
        val table = weights.load(HfDecoderNames.hfName(DecoderWeightRole.EmbedTokens, config.family))
        val a = head.toF32Array()
        val b = table.toF32Array()
        val same = head.dims.contentEquals(table.dims) && a.size == b.size &&
            a.indices.all { a[it].toRawBits() == b[it].toRawBits() }
        if (!same) {
            throw JsonException(
                "HfCheckpoint: $dir says tie_word_embeddings=true and also stores " +
                    "'${HfDecoderNames.LM_HEAD}', but the stored head is not the embedding " +
                    "table. Refused BY NAME: transformers would use the table and ignore the " +
                    "stored head, and a server reading either one would disagree with the other",
            )
        }
    }

    override fun close() = weights.close()

    companion object {
        /** Rows and columns per scale of a block-FP8 checkpoint (`weight_block_size`). */
        const val FP8_BLOCK: Int = 128

        /** The config file every HF checkpoint directory carries. */
        const val CONFIG_JSON: String = "config.json"

        /** Mistral's config file (NemoChonk), converted by [NemoChonkConfig.toHfDecoderConfig]. */
        const val PARAMS_JSON: String = "params.json"

        /**
         * [draftDir], a DFlash2 draft's checkpoint ([DFlash2Config]), adds its config to [HfCheckpoint.config]
         * and its tensors to this checkpoint's, as [HfDecoderNames.DRAFT_PREFIX]`name`.
         */
        fun open(dir: Path, strictArchitecture: Boolean = true, draftDir: Path? = null): HfCheckpoint {
            val cfgPath = dir.resolve(CONFIG_JSON)
            val paramsPath = dir.resolve(PARAMS_JSON)
            val target = when {
                Files.isRegularFile(cfgPath) -> HfDecoderConfig.parse(
                    String(Files.readAllBytes(cfgPath), StandardCharsets.UTF_8),
                    strictArchitecture,
                )
                // Mistral's params.json (NemoChonk): a dedicated converter, not the HF parse.
                Files.isRegularFile(paramsPath) ->
                    NemoChonkConfig.parse(String(Files.readAllBytes(paramsPath), StandardCharsets.UTF_8))
                        .toHfDecoderConfig()
                else -> throw JsonException(
                    "HfCheckpoint: $dir has no $CONFIG_JSON (or $PARAMS_JSON) — a directory of " +
                        "safetensors without it states no shape, and this loader will not infer one " +
                        "from tensor dims (the inference is ambiguous exactly where it matters: " +
                        "head_dim vs hidden/heads, and tied vs untied)",
                )
            }
            // The LoopRes side-car: a qwen3_5 derivative whose core layers run twice
            // (sabi-noema-1.5). R=1 is the stock backbone, the adapter bypassed.
            val adapterCfgPath = dir.resolve(LoopResConfig.ADAPTER_DIR).resolve(LoopResConfig.ADAPTER_CONFIG)
            val loopRes = if (Files.isRegularFile(adapterCfgPath)) {
                val json = String(Files.readAllBytes(adapterCfgPath), StandardCharsets.UTF_8)
                val root = parseJson(json) as? JsonObject
                    ?: throw JsonException("HfCheckpoint: $adapterCfgPath is not a JSON object")
                val numLoops = (root["num_loops"] as? JsonNumber)?.asInt("LoopResConfig: num_loops") ?: 2
                if (numLoops >= 2) LoopResConfig.parse(json, target) else null
            } else {
                null
            }
            val config = (
                if (draftDir == null) target else target.copy(
                    dflash = DFlash2Config.parse(String(Files.readAllBytes(draftDir.resolve(CONFIG_JSON)), StandardCharsets.UTF_8), target),
                )
                ).let { if (loopRes != null) it.copy(loopRes = loopRes) else it }
            val base = if (draftDir == null) {
                SafetensorsIndex.openCheckpoint(dir)
            } else {
                PrefixedDraftSource(SafetensorsIndex.openCheckpoint(dir), SafetensorsIndex.openCheckpoint(draftDir))
            }
            val weights = if (loopRes == null) {
                base
            } else {
                val adapterPath = dir.resolve(LoopResConfig.ADAPTER_DIR).resolve(LoopResConfig.ADAPTER_WEIGHTS)
                if (!Files.isRegularFile(adapterPath)) {
                    base.close()
                    throw JsonException(
                        "HfCheckpoint: $dir has ${LoopResConfig.ADAPTER_CONFIG} but no " +
                            "${LoopResConfig.ADAPTER_WEIGHTS} beside it; the router's tensors are missing",
                    )
                }
                try {
                    LoopResAdapterSource(base, SafetensorsFile.open(adapterPath))
                } catch (t: Throwable) {
                    base.close()
                    throw t
                }
            }
            try {
                // NemoChonk spells the head Megatron-style (`output.weight`), not `lm_head.weight`.
                val headName = if (config.family == HfModelFamily.NemoChonk) NemoChonkNames.LM_HEAD else HfDecoderNames.LM_HEAD
                val present = headName in weights.names
                if (!present && !config.tieWordEmbeddings) {
                    throw JsonException(
                        "HfCheckpoint: $dir disagrees with itself — the config says " +
                            "tie_word_embeddings=false but '$headName' is ABSENT " +
                            "in the checkpoint. Refused BY NAME: an untied head is a separately " +
                            "trained matrix, and reading the embedding table in its place would " +
                            "change every logit this model produces",
                    )
                }
                return HfCheckpoint(dir.toAbsolutePath(), config, weights, present)
            } catch (t: Throwable) {
                weights.close()
                throw t
            }
        }
    }
}
