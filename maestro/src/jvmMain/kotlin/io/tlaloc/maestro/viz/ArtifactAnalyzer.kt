package io.tlaloc.maestro.viz

import io.tlaloc.ir.inference.DecodeGraphKind
import io.tlaloc.ir.inference.DecodeSlotRole
import io.tlaloc.maestro.serving.ServingEntry
import io.tlaloc.maestro.serving.ServingManifest
import java.io.BufferedReader
import java.nio.file.Files
import java.nio.file.Path

/**
 * Parses a Tlaloc serving artifact (`tlaloc-serving.json` + MLIR bodies in `bodies/`) into
 * [ModelArchitectureSummary] and per-entry [EntryStaticSummary] objects without needing a GPU.
 *
 * MLIR bodies can contain multi-megabyte `stablehlo.constant dense<...>` lines (e.g., RoPE tables);
 * [parseEntryBody] streams line-by-line and skips dense constant literals safely in O(file) with
 * minimal heap overhead.
 */
object ArtifactAnalyzer {

    data class AnalyzedArtifact(
        val manifest: ServingManifest,
        val architecture: ModelArchitectureSummary,
        val entries: List<EntryStaticSummary>,
    )

    private val DTYPE_BYTES = mapOf(
        "f64" to 8, "s64" to 8, "u64" to 8, "i64" to 8,
        "f32" to 4, "s32" to 4, "u32" to 4, "i32" to 4,
        "bf16" to 2, "f16" to 2, "s16" to 2, "u16" to 2, "i16" to 2,
        "f8E4M3FN" to 1, "f8e4m3fn" to 1, "f8E5M2" to 1, "f8e5m2" to 1,
        "s8" to 1, "u8" to 1, "i8" to 1, "ui8" to 1, "i1" to 1, "pred" to 1,
    )

    private val SSA_DEF_REGEX = Regex("^\\s*(%[\\w.]+)(?::\\d+)?\\s*=\\s*(\\S+)")
    private val CUSTOM_CALL_REGEX = Regex("stablehlo\\.custom_call\\s+@([\\w.]+)\\(([^)]*)\\)")
    private val DOT_GENERAL_REGEX = Regex("stablehlo\\.dot_general\\s+(%[\\w.#]+),\\s*(%[\\w.#]+),\\s*batching_dims\\s*=\\s*\\[([^]]*)]\\s*x\\s*\\[([^]]*)],\\s*contracting_dims\\s*=\\s*\\[([^]]*)]\\s*x\\s*\\[([^]]*)]")
    private val DOT_GENERAL_NO_BATCH_REGEX = Regex("stablehlo\\.dot_general\\s+(%[\\w.#]+),\\s*(%[\\w.#]+),\\s*contracting_dims\\s*=\\s*\\[([^]]*)]\\s*x\\s*\\[([^]]*)]")
    private val TENSOR_TYPE_REGEX = Regex("tensor<([^>]+)>")
    private val ALIAS_OP_REGEX = Regex("stablehlo\\.(?:convert|reshape|bitcast_convert|transpose|broadcast_in_dim|slice|dynamic_slice)\\s+(%[\\w.#]+)")

    /**
     * Load and analyze a Tlaloc serving artifact directory (or `tlaloc-serving.json` path).
     *
     * @param artifactPath directory containing `tlaloc-serving.json`, or the JSON file itself.
     * @param maxBodyEntriesToParseDeeply maximum number of entries whose MLIR bodies get
     *   full per-layer op extraction (all entries get metadata + custom call counts; preferring the
     *   largest prefill and smallest decode entries for full per-layer breakdown so huge artifacts
     *   parse in under 1 second).
     */
    fun analyze(
        artifactPath: Path,
        maxBodyEntriesToParseDeeply: Int = 4,
    ): AnalyzedArtifact {
        val manifestFile = if (Files.isDirectory(artifactPath)) {
            artifactPath.resolve(ServingManifest.FILE_NAME)
        } else {
            artifactPath
        }
        val artifactDir = manifestFile.parent
        val manifest = ServingManifest.fromJson(Files.readString(manifestFile))
        val arch = summarizeArchitecture(manifest)

        // Pick which entries get detailed per-layer op breakdown (largest prefill, smallest decode, etc.).
        val deepEntryIds = buildSet {
            manifest.entries.filter { it.kind == DecodeGraphKind.PREFILL }
                .maxByOrNull { it.context.toLong() * it.tokensPerSeq }?.let { add(it.entryId) }
            manifest.entries.filter { it.kind == DecodeGraphKind.PREFILL }
                .minByOrNull { it.tokensPerSeq }?.let { add(it.entryId) }
            manifest.entries.filter { it.kind == DecodeGraphKind.DECODE }
                .minByOrNull { it.batch.toLong() * it.context }?.let { add(it.entryId) }
            manifest.entries.filter { it.kind == DecodeGraphKind.DECODE }
                .maxByOrNull { it.batch.toLong() * it.context }?.let { add(it.entryId) }
        }.take(maxBodyEntriesToParseDeeply).toSet()

        val bodyCache = mutableMapOf<String, EntryStaticSummary>()
        val entries = manifest.entries.map { entry ->
            val wantDeep = entry.entryId in deepEntryIds
            val cacheKey = "${entry.bodyHash}:$wantDeep"
            bodyCache[cacheKey]?.copy(
                entryId = entry.entryId,
                kind = entry.kind.name.lowercase(),
                batch = entry.batch,
                context = entry.context,
                tokensPerSeq = entry.tokensPerSeq,
                drafts = entry.verifyDrafts ?: manifest.model.mtpDraftTokens,
            ) ?: parseEntry(artifactDir, manifest, entry, wantDeep).also { bodyCache[cacheKey] = it }
        }
        return AnalyzedArtifact(manifest, arch, entries)
    }

    fun summarizeArchitecture(manifest: ServingManifest): ModelArchitectureSummary {
        val m = manifest.model
        val linearSet = m.linearState?.layers?.toSet().orEmpty()
        val slidingSet = m.windowedKv?.layers?.toSet().orEmpty()

        val pleLayers = mutableSetOf<Int>()
        val indexerLayers = mutableSetOf<Int>()
        val moeLayers = mutableSetOf<Int>()
        val hcLayers = mutableSetOf<Int>()
        val weightsBySubsystem = mutableMapOf<Subsystem, MutableList<Pair<String, Pair<String, Long>>>>()

        var totalBytes = 0L
        for (w in manifest.weights.table) {
            totalBytes += w.byteLength
            val wc = KernelClassifier.classifyWeight(w.name)
            weightsBySubsystem.getOrPut(wc.subsystem) { mutableListOf() }
                .add(w.name to (w.dtype to w.byteLength))
            val li = wc.layerIndex
            if (li != null && li in 0 until m.numLayers) {
                when (wc.subsystem) {
                    Subsystem.PLE -> pleLayers.add(li)
                    Subsystem.INDEXER -> indexerLayers.add(li)
                    Subsystem.MOE -> moeLayers.add(li)
                    Subsystem.GATED_RESIDUAL -> hcLayers.add(li)
                    else -> {}
                }
            }
        }

        // Detect recurrent state dtype from first entry's STATE_POOL_IN slot if present.
        val stateDtype = manifest.entries.firstOrNull()?.inputs
            ?.firstOrNull { it.role == DecodeSlotRole.STATE_POOL_IN && "recurrent" in it.name.lowercase() }
            ?.type?.dtype
            ?: manifest.entries.firstOrNull()?.inputs
                ?.firstOrNull { it.role == DecodeSlotRole.STATE_POOL_IN }
                ?.type?.dtype

        val layers = (0 until m.numLayers).map { i ->
            val isLin = i in linearSet
            val isSlide = i in slidingSet
            val isIdx = i in indexerLayers
            val isPle = i in pleLayers
            val isMoe = i in moeLayers
            val isHc = i in hcLayers
            val baseKind = when {
                isLin -> "GDN"
                isIdx -> "Sparse Attn"
                isSlide -> "Sliding Attn"
                else -> "Full Attn"
            }
            val kind = buildString {
                append(baseKind)
                if (isPle) append(" + PLE")
                if (isMoe) append(" + MoE")
            }
            val shortTag = when {
                isLin && isPle -> "L$i (GDN+PLE)"
                isLin -> "L$i (GDN)"
                isIdx -> "L$i (Attn)"
                isSlide -> "L$i (Win)"
                else -> "L$i"
            }
            LayerInfo(
                index = i,
                label = shortTag,
                kind = kind,
                hasLinearState = isLin,
                hasSparseIndex = isIdx,
                hasPle = isPle,
                hasSlidingWindow = isSlide,
                hasMoe = isMoe,
                hasGatedResidual = isHc,
            )
        }

        val weightGroups = weightsBySubsystem.entries
            .map { (sub, list) ->
                val sum = list.sumOf { it.second.second }
                val byDt = list.groupBy { it.second.first }.mapValues { (_, v) -> v.sumOf { it.second.second } }
                WeightGroupSummary(
                    subsystem = sub,
                    tensorCount = list.size,
                    totalBytes = sum,
                    sharePct = if (totalBytes > 0L) sum * 100.0 / totalBytes else 0.0,
                    dtypes = byDt,
                    sampleTensors = list.sortedByDescending { it.second.second }.take(6).map { it.first },
                )
            }
            .sortedByDescending { it.totalBytes }

        return ModelArchitectureSummary(
            modelName = manifest.modelName,
            modelHash = manifest.modelHash,
            schemaVersion = manifest.schemaVersion,
            numLayers = m.numLayers,
            hiddenSize = m.hiddenSize,
            numHeads = m.numHeads,
            numKvHeads = m.numKvHeads,
            headDim = m.headDim,
            vocabSize = m.vocabSize,
            kvDtype = m.kvDtype,
            stateDtype = stateDtype,
            numBlocks = m.numBlocks,
            blockSize = m.blockSize,
            mtpDraftTokens = m.mtpDraftTokens,
            totalWeightBytes = totalBytes,
            totalWeightTensors = manifest.weights.table.size,
            linearLayers = linearSet.sorted(),
            slidingLayers = slidingSet.sorted(),
            layers = layers,
            weightGroups = weightGroups,
        )
    }

    private fun parseEntry(
        artifactDir: Path,
        manifest: ServingManifest,
        entry: ServingEntry,
        includePerLayerOps: Boolean,
    ): EntryStaticSummary {
        val bodyFile = artifactDir.resolve(entry.bodyPath)
        val numLayers = manifest.model.numLayers
        val drafts = when {
            manifest.model.mtpDraftTokens <= 0 -> 0
            entry.kind == DecodeGraphKind.PREFILL -> manifest.model.mtpDraftTokens
            else -> entry.verifyDrafts ?: manifest.model.mtpDraftTokens
        }
        if (!Files.exists(bodyFile)) {
            return EntryStaticSummary(
                entryId = entry.entryId,
                kind = entry.kind.name.lowercase(),
                batch = entry.batch,
                context = entry.context,
                tokensPerSeq = entry.tokensPerSeq,
                drafts = drafts,
                totalOps = 0,
                customCallCounts = emptyMap(),
                dotGeneralCount = 0,
                estimatedTotalFlops = 0L,
                estimatedWeightReadBytes = 0L,
                opsByLayer = emptyMap(),
                staticOpBreakdown = emptyMap(),
            )
        }

        // Map %<idx> -> (slotName, role, weightBytes)
        val paramNames = HashMap<String, String>(entry.inputs.size * 2)
        val paramRoles = HashMap<String, DecodeSlotRole>(entry.inputs.size * 2)
        val weightBytesByName = manifest.weights.table.associate { it.name to it.byteLength }
        for ((idx, slot) in entry.inputs.withIndex()) {
            val key = "%$idx"
            paramNames[key] = slot.name
            paramRoles[key] = slot.role
        }

        // Track shallow SSA -> weight name aliases (through convert/reshape/transpose/broadcast).
        val ssaWeightRef = HashMap<String, String>(4096)
        val customCallCounts = LinkedHashMap<String, Int>()
        val staticOpBreakdown = LinkedHashMap<Subsystem, Int>()
        val opsByLayer = LinkedHashMap<Int, MutableList<StaticOpSummary>>()
        var totalOps = 0
        var dotGeneralCount = 0
        var totalFlops = 0L
        var totalWeightReadBytes = 0L

        fun resolveWeightName(ssa: String): String? {
            val base = ssa.substringBefore('#')
            if (paramRoles[base] == DecodeSlotRole.WEIGHT) return paramNames[base]
            return ssaWeightRef[base]
        }

        fun resolvePoolLayer(ssa: String): Int? {
            val base = ssa.substringBefore('#')
            val role = paramRoles[base] ?: return null
            if (role == DecodeSlotRole.KV_POOL_IN || role == DecodeSlotRole.STATE_POOL_IN ||
                role == DecodeSlotRole.WINDOW_KV_POOL_IN
            ) {
                return KernelClassifier.extractLayerIndex(paramNames[base] ?: "")
            }
            return null
        }

        Files.newBufferedReader(bodyFile).use { br ->
            parseMlirStream(br) { line ->
                val defMatch = SSA_DEF_REGEX.find(line) ?: return@parseMlirStream
                val lhs = defMatch.groupValues[1]
                val op = defMatch.groupValues[2]
                totalOps++

                // Propagate weight identity across unary layout/type ops.
                if (op.startsWith("stablehlo.") && op != "stablehlo.custom_call" && op != "stablehlo.dot_general") {
                    val alias = ALIAS_OP_REGEX.find(line)
                    if (alias != null) {
                        val w = resolveWeightName(alias.groupValues[1])
                        if (w != null) ssaWeightRef[lhs] = w
                    }
                    return@parseMlirStream
                }

                if (op == "stablehlo.custom_call") {
                    val m = CUSTOM_CALL_REGEX.find(line) ?: return@parseMlirStream
                    val target = "@" + m.groupValues[1]
                    customCallCounts[target] = (customCallCounts[target] ?: 0) + 1
                    val args = m.groupValues[2].split(',').map { it.trim() }.filter { it.startsWith("%") }
                    val weights = args.mapNotNull { resolveWeightName(it) }.distinct()
                    val poolLayer = args.firstNotNullOfOrNull { resolvePoolLayer(it) }
                    val baseCls = KernelClassifier.classifyCustomCall(target)

                    val weightCls = weights.firstOrNull()?.let { KernelClassifier.classifyWeight(it) }
                    val layerIdx = when {
                        weightCls?.isDraft == true -> numLayers + 1
                        weightCls?.isHead == true -> numLayers
                        weightCls?.isEmbed == true -> -1
                        weightCls?.layerIndex != null -> weightCls.layerIndex
                        poolLayer != null -> poolLayer
                        else -> null
                    }
                    val subsystem = when {
                        weightCls?.isDraft == true -> Subsystem.DRAFT
                        baseCls.subsystem == Subsystem.HEAD_EMBED && weightCls != null -> weightCls.subsystem
                        else -> baseCls.subsystem
                    }
                    val sublayer = when {
                        weightCls?.isDraft == true -> "${weightCls.sublayer} · ${baseCls.sublayer}"
                        else -> baseCls.sublayer
                    }
                    staticOpBreakdown[subsystem] = (staticOpBreakdown[subsystem] ?: 0) + 1

                    val bytes = weights.sumOf { weightBytesByName[it] ?: 0L }
                    totalWeightReadBytes += bytes

                    if (includePerLayerOps) {
                        val shapesStr = summarizeTensorShapes(line)
                        val key = layerIdx ?: -2
                        opsByLayer.getOrPut(key) { mutableListOf() }.add(
                            StaticOpSummary(
                                name = target,
                                kind = "custom_call",
                                subsystem = subsystem,
                                origin = baseCls.origin,
                                layerIndex = layerIdx,
                                sublayer = sublayer,
                                shapes = shapesStr,
                                weights = weights.take(4),
                                estimatedFlops = 0L,
                                estimatedBytes = bytes,
                                sourceHint = baseCls.sourceHint,
                            ),
                        )
                    }
                } else if (op == "stablehlo.dot_general") {
                    dotGeneralCount++
                    val mBatch = DOT_GENERAL_REGEX.find(line)
                    val mNoBatch = if (mBatch == null) DOT_GENERAL_NO_BATCH_REGEX.find(line) else null
                    val lhsArg = mBatch?.groupValues?.get(1) ?: mNoBatch?.groupValues?.get(1)
                    val rhsArg = mBatch?.groupValues?.get(2) ?: mNoBatch?.groupValues?.get(2)
                    val lhsContract = mBatch?.groupValues?.get(5) ?: mNoBatch?.groupValues?.get(3) ?: ""

                    val weights = listOfNotNull(lhsArg, rhsArg).mapNotNull { resolveWeightName(it) }.distinct()
                    val weightCls = weights.firstOrNull()?.let { KernelClassifier.classifyWeight(it) }
                    val layerIdx = when {
                        weightCls?.isDraft == true -> numLayers + 1
                        weightCls?.isHead == true -> numLayers
                        weightCls?.isEmbed == true -> -1
                        weightCls?.layerIndex != null -> weightCls.layerIndex
                        else -> null
                    }
                    val subsystem = weightCls?.subsystem ?: Subsystem.DENSE_GEMM
                    val sublayer = weightCls?.sublayer ?: "Dense GEMM"
                    staticOpBreakdown[subsystem] = (staticOpBreakdown[subsystem] ?: 0) + 1

                    val (flops, shapesStr) = estimateDotFlopsAndShape(line, lhsContract)
                    totalFlops += flops
                    val bytes = weights.sumOf { weightBytesByName[it] ?: 0L }
                    totalWeightReadBytes += bytes

                    if (includePerLayerOps) {
                        val key = layerIdx ?: -2
                        opsByLayer.getOrPut(key) { mutableListOf() }.add(
                            StaticOpSummary(
                                name = weights.firstOrNull()?.let { "dot_general ($it)" } ?: "dot_general",
                                kind = "dot_general",
                                subsystem = subsystem,
                                origin = KernelOrigin.CUBLAS_GEMM,
                                layerIndex = layerIdx,
                                sublayer = sublayer,
                                shapes = shapesStr,
                                weights = weights.take(3),
                                estimatedFlops = flops,
                                estimatedBytes = bytes,
                                sourceHint = null,
                            ),
                        )
                    }
                }
            }
        }

        return EntryStaticSummary(
            entryId = entry.entryId,
            kind = entry.kind.name.lowercase(),
            batch = entry.batch,
            context = entry.context,
            tokensPerSeq = entry.tokensPerSeq,
            drafts = drafts,
            totalOps = totalOps,
            customCallCounts = customCallCounts.entries.sortedByDescending { it.value }.associate { it.key to it.value },
            dotGeneralCount = dotGeneralCount,
            estimatedTotalFlops = totalFlops,
            estimatedWeightReadBytes = totalWeightReadBytes,
            opsByLayer = opsByLayer,
            staticOpBreakdown = staticOpBreakdown,
        )
    }

    /**
     * Streams an MLIR file line-by-line while skipping multi-megabyte `dense<...>` constant lines
     * without allocating them into a huge String.
     */
    private fun parseMlirStream(br: BufferedReader, onLine: (String) -> Unit) {
        val buf = StringBuilder(512)
        val chunk = CharArray(8192)
        var skipUntilNewline = false
        while (true) {
            val n = br.read(chunk)
            if (n < 0) break
            var i = 0
            while (i < n) {
                val c = chunk[i++]
                if (c == '\n') {
                    if (!skipUntilNewline && buf.isNotEmpty()) {
                        onLine(buf.toString())
                    }
                    buf.setLength(0)
                    skipUntilNewline = false
                } else if (!skipUntilNewline) {
                    if (buf.length < 16_384) {
                        buf.append(c)
                    } else {
                        // Huge line (e.g., 50 MB RoPE constant or function signature) — skip remainder cleanly.
                        skipUntilNewline = true
                        buf.setLength(0)
                    }
                }
            }
        }
        if (!skipUntilNewline && buf.isNotEmpty()) {
            onLine(buf.toString())
        }
    }

    private fun parseTensorSpec(spec: String): Pair<List<Long>, String> {
        val parts = spec.split('x')
        if (parts.size == 1) return emptyList<Long>() to parts[0]
        val dtype = parts.last()
        val dims = parts.dropLast(1).mapNotNull { it.toLongOrNull() }
        return dims to dtype
    }

    private fun summarizeTensorShapes(line: String): String {
        val colonIdx = line.lastIndexOf(" : ")
        val tail = if (colonIdx >= 0) line.substring(colonIdx + 3) else line
        val tensors = TENSOR_TYPE_REGEX.findAll(tail).map { it.groupValues[1] }.toList()
        if (tensors.isEmpty()) return ""
        return if (tensors.size <= 4) {
            tensors.joinToString(", ")
        } else {
            tensors.take(2).joinToString(", ") + " … -> " + tensors.last()
        }
    }

    private fun estimateDotFlopsAndShape(line: String, lhsContractRaw: String): Pair<Long, String> {
        val colonIdx = line.lastIndexOf(" : ")
        val tail = if (colonIdx >= 0) line.substring(colonIdx + 3) else line
        val tensors = TENSOR_TYPE_REGEX.findAll(tail).map { it.groupValues[1] }.toList()
        if (tensors.size < 3) return 0L to tensors.joinToString(" -> ")
        val (lhsDims, _) = parseTensorSpec(tensors[0])
        val (outDims, _) = parseTensorSpec(tensors.last())
        val contractAxes = lhsContractRaw.split(',').mapNotNull { it.trim().toIntOrNull() }
        var k = 1L
        for (ax in contractAxes) {
            if (ax in lhsDims.indices) k *= lhsDims[ax]
        }
        val outElems = outDims.fold(1L) { a, b -> a * b }
        val flops = 2L * outElems * k
        val shapeStr = "${tensors[0]} × ${tensors[1]} → ${tensors.last()}"
        return flops to shapeStr
    }

    fun tensorBytes(dims: List<Int>, dtype: String): Long {
        val elems = dims.fold(1L) { a, b -> a * b }
        return elems * (DTYPE_BYTES[dtype] ?: 4)
    }
}
