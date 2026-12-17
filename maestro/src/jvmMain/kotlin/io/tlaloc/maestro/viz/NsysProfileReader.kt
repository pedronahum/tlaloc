package io.tlaloc.maestro.viz

import io.tlaloc.ir.inference.DecodeSlotRole
import io.tlaloc.maestro.serving.ServingManifest
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.max
import kotlin.math.min

/**
 * Reads an Nsight Systems SQLite export (`.sqlite`, as written by `triton/profile.sh MODE=nsys`)
 * plus optional XLA HLO dump (`XLA_DUMP=1`) and optional [ServingManifest], and produces a
 * rich [ProfileRun] attributing every GPU kernel launch to its exact model layer, sublayer,
 * subsystem, origin, weights, and hardware metrics.
 *
 * Uses the standard `sqlite3` CLI (streaming tab-separated output) so `:maestro` requires zero
 * external JDBC/native SQLite dependencies.
 */
object NsysProfileReader : ProfileReader {

    override val id: String = "nsys-sqlite"
    override val defaultAccelerator: AcceleratorKind = AcceleratorKind.CUDA

    override fun supports(path: Path): Boolean {
        val name = path.fileName.toString().lowercase()
        return name.endsWith(".sqlite") || name.endsWith(".db")
    }

    override fun read(
        input: ProfileInput,
        manifest: ServingManifest?,
        arch: ModelArchitectureSummary?,
    ): ProfileRun = readProfile(input, manifest, arch)

    data class ProfileInput(
        val label: String,
        val sqlitePath: Path,
        val xlaDumpDir: Path? = null,
        val tokensProcessed: Int? = null,
        val executionIndex: Int? = null, // null -> representative (median-kernel-time execution)
        val workloadType: String? = null, // "prefill" | "decode" | null (auto-detect)
    )

    internal data class RawKernel(
        val startNs: Long,
        val endNs: Long,
        val shortName: String,
        val demangledName: String,
        val gridX: Int,
        val gridY: Int,
        val gridZ: Int,
        val blockX: Int,
        val blockY: Int,
        val blockZ: Int,
        val registersPerThread: Int,
        val sharedMemoryBytes: Int,
        val graphId: Long,
        val streamId: Int,
    )

    internal data class RawMemcpy(
        val startNs: Long,
        val endNs: Long,
        val copyKind: Int, // 1 = H2D, 2 = D2H
        val bytes: Long,
    )

    internal data class ExecutionSlice(
        val index: Int,
        val kernels: List<RawKernel>,
        val beginNs: Long,
        val endNs: Long,
        val kernelBusyNs: Long,
        val memcpyNs: Long,
        val hostGapNs: Long?,
        val h2dSizes: List<Long>,
    )

    fun readProfile(
        input: ProfileInput,
        manifest: ServingManifest? = null,
        arch: ModelArchitectureSummary? = null,
    ): ProfileRun {
        val rawKernels = queryKernels(input.sqlitePath)
        val rawCopies = queryMemcpys(input.sqlitePath)
        val hardwareName = queryGpuName(input.sqlitePath)
        require(rawKernels.isNotEmpty()) { "NsysProfileReader: ${input.sqlitePath} has no GPU kernels in CUPTI_ACTIVITY_KIND_KERNEL" }

        val execs = splitExecutions(rawKernels, rawCopies)
        val chosen = if (input.executionIndex != null) {
            execs[input.executionIndex.coerceIn(0, execs.lastIndex)]
        } else {
            // Pick steady-state representative execution: skip exec 0 if >= 2 executions, pick median kernel time.
            val pool = if (execs.size >= 2) execs.drop(1) else execs
            pool.sortedBy { it.kernelBusyNs }[pool.size / 2]
        }

        val hloAttribution = input.xlaDumpDir?.takeIf { Files.isDirectory(it) }?.let { dumpDir ->
            XlaDumpMatcher.attributeExecution(dumpDir, manifest, chosen.kernels, chosen.h2dSizes)
        }

        return buildProfileRun(
            input = input,
            exec = chosen,
            totalExecutions = execs.size,
            hardwareName = hardwareName,
            manifest = manifest,
            arch = arch,
            hloMatch = hloAttribution,
        )
    }

    internal fun buildProfileRun(
        input: ProfileInput,
        exec: ExecutionSlice,
        totalExecutions: Int,
        hardwareName: String?,
        manifest: ServingManifest?,
        arch: ModelArchitectureSummary?,
        hloMatch: XlaDumpMatcher.MatchResult?,
    ): ProfileRun {
        val numLayers = arch?.numLayers ?: manifest?.model?.numLayers ?: inferNumLayers(exec.kernels)
        val layerInfos = arch?.layers ?: (0 until numLayers).map { LayerInfo(it, "L$it", "Layer") }
        val t0Ns = exec.kernels.minOf { it.startNs }

        // First pass: base classification + HLO attribution if available.
        val attributed = attributeKernelsToLayers(
            kernels = exec.kernels,
            t0Ns = t0Ns,
            numLayers = numLayers,
            layerInfos = layerInfos,
            hloMatch = hloMatch,
        )

        val gpuKernelTimeMs = exec.kernelBusyNs / 1e6
        val deviceSpanMs = max(gpuKernelTimeMs, (exec.endNs - exec.beginNs) / 1e6)
        val idleGapMs = max(0.0, deviceSpanMs - gpuKernelTimeMs)
        val gpuBusyPct = if (deviceSpanMs > 0.0) min(100.0, gpuKernelTimeMs * 100.0 / deviceSpanMs) else 0.0
        val memcpyTimeMs = exec.memcpyNs / 1e6
        val hostGapMs = exec.hostGapNs?.let { it / 1e6 }

        val distinctGraphs = exec.kernels.map { it.graphId }.filter { it > 0L }.distinct().size
        val graphCapturedCount = exec.kernels.count { it.graphId > 0L }
        val graphCapturedPct = if (exec.kernels.isNotEmpty()) graphCapturedCount * 100.0 / exec.kernels.size else 0.0

        val inferredWorkload = input.workloadType ?: inferWorkloadType(input.label, input.sqlitePath.fileName.toString(), exec.kernels)
        val inferredTokens = input.tokensProcessed ?: inferTokens(inferredWorkload, input.label, input.sqlitePath.fileName.toString(), exec.kernels)
        val throughput = if (inferredTokens != null && inferredTokens > 0 && deviceSpanMs > 0.0) {
            inferredTokens * 1000.0 / deviceSpanMs
        } else {
            null
        }

        // Aggregate by Subsystem
        val bySubsystem = Subsystem.entries.mapNotNull { sub ->
            val ks = attributed.filter { it.subsystem == sub }
            if (ks.isEmpty()) return@mapNotNull null
            val ms = ks.sumOf { it.durationUs } / 1000.0
            val bytes = ks.sumOf { it.estimatedBytes }
            val flops = ks.sumOf { it.estimatedFlops }
            SubsystemStats(
                subsystem = sub,
                totalMs = ms,
                sharePct = if (gpuKernelTimeMs > 0.0) ms * 100.0 / gpuKernelTimeMs else 0.0,
                launches = ks.size,
                totalBytes = bytes,
                totalFlops = flops,
                impliedBandwidthGbs = if (bytes > 0L && ms > 0.0) bytes / (ms * 1e6) else null,
                impliedTflops = if (flops > 0L && ms > 0.0) flops / (ms * 1e9) else null,
            )
        }.sortedByDescending { it.totalMs }

        // Aggregate by Origin
        val byOrigin = KernelOrigin.entries.mapNotNull { org ->
            val ks = attributed.filter { it.origin == org }
            if (ks.isEmpty()) return@mapNotNull null
            val ms = ks.sumOf { it.durationUs } / 1000.0
            OriginStats(
                origin = org,
                totalMs = ms,
                sharePct = if (gpuKernelTimeMs > 0.0) ms * 100.0 / gpuKernelTimeMs else 0.0,
                launches = ks.size,
            )
        }.sortedByDescending { it.totalMs }

        // Group by Layer (in execution order: Embed (-1), L0..L{N-1}, LM Head (N), Draft (N+1), Global (-2))
        val layerOrder = buildList {
            add(-1)
            for (i in 0 until numLayers) add(i)
            add(numLayers)
            add(numLayers + 1)
            add(-2)
        }
        val groupedByLayer = attributed.groupBy { it.layerIndex ?: -2 }
        val layers = layerOrder.mapNotNull { lidx ->
            val ks = groupedByLayer[lidx] ?: return@mapNotNull null
            val ms = ks.sumOf { it.durationUs } / 1000.0
            val subMap = ks.groupBy { it.subsystem }.mapValues { (_, v) -> v.sumOf { it.durationUs } / 1000.0 }
            LayerProfileSummary(
                layerIndex = lidx,
                label = KernelClassifier.layerLabel(lidx, numLayers, layerInfos),
                kind = KernelClassifier.layerKind(lidx, numLayers, layerInfos),
                totalMs = ms,
                sharePct = if (gpuKernelTimeMs > 0.0) ms * 100.0 / gpuKernelTimeMs else 0.0,
                launchCount = ks.size,
                startUs = ks.minOf { it.startUs },
                endUs = ks.maxOf { it.endUs },
                bySubsystem = subMap,
                launches = ks,
            )
        }

        // Aggregate by unique (shortName, subsystem, origin)
        val kernels = attributed
            .groupBy { Triple(it.shortName, it.subsystem, it.origin) }
            .map { (key, list) ->
                val durs = list.map { it.durationUs }.sorted()
                val totalMs = durs.sum() / 1000.0
                val rep = list.maxByOrNull { it.durationUs } ?: list.first()
                val bytes = list.sumOf { it.estimatedBytes }
                val flops = list.sumOf { it.estimatedFlops }
                KernelAggregate(
                    shortName = key.first,
                    demangledName = rep.demangledName,
                    subsystem = key.second,
                    origin = key.third,
                    sourceHint = rep.sourceHint,
                    count = list.size,
                    totalMs = totalMs,
                    sharePct = if (gpuKernelTimeMs > 0.0) totalMs * 100.0 / gpuKernelTimeMs else 0.0,
                    meanUs = durs.average(),
                    medianUs = durs[durs.size / 2],
                    minUs = durs.first(),
                    maxUs = durs.last(),
                    p95Us = durs[((durs.size - 1) * 0.95).toInt()],
                    sampleGrid = "${rep.gridX}×${rep.gridY}×${rep.gridZ}",
                    sampleBlock = "${rep.blockX}×${rep.blockY}×${rep.blockZ}",
                    registersPerThread = list.maxOf { it.registersPerThread },
                    sharedMemoryBytes = list.maxOf { it.sharedMemoryBytes },
                    totalBytes = bytes,
                    totalFlops = flops,
                    impliedBandwidthGbs = if (bytes > 0L && totalMs > 0.0) bytes / (totalMs * 1e6) else null,
                    impliedTflops = if (flops > 0L && totalMs > 0.0) flops / (totalMs * 1e9) else null,
                    sampleWeights = list.flatMap { it.weights }.distinct().take(5),
                    sublayers = list.map { it.sublayer }.distinct().take(4),
                    layerCount = list.mapNotNull { it.layerIndex }.filter { it >= 0 && it < numLayers }.distinct().size,
                )
            }
            .sortedByDescending { it.totalMs }

        val totalBytes = attributed.sumOf { it.estimatedBytes }
        val totalFlops = attributed.sumOf { it.estimatedFlops }

        val id = input.label.lowercase().replace(Regex("[^a-z0-9]+"), "-").trim('-')
            .ifEmpty { "profile-${exec.index}" }

        return ProfileRun(
            id = id,
            label = input.label,
            sourceFile = input.sqlitePath.fileName.toString(),
            entryId = hloMatch?.matchedEntryId,
            workloadType = inferredWorkload,
            tokensProcessed = inferredTokens,
            throughputTokPerSec = throughput,
            hardwareName = hardwareName,
            executionIndex = exec.index,
            totalExecutions = totalExecutions,
            gpuKernelTimeMs = gpuKernelTimeMs,
            deviceSpanMs = deviceSpanMs,
            idleGapMs = idleGapMs,
            gpuBusyPct = gpuBusyPct,
            memcpyTimeMs = memcpyTimeMs,
            hostGapMs = hostGapMs,
            launchCount = attributed.size,
            distinctGraphIds = distinctGraphs,
            graphCapturedPct = graphCapturedPct,
            peakRegistersPerThread = attributed.maxOfOrNull { it.registersPerThread } ?: 0,
            maxSharedMemoryBytes = attributed.maxOfOrNull { it.sharedMemoryBytes } ?: 0,
            estimatedTotalBytes = totalBytes,
            estimatedTotalFlops = totalFlops,
            impliedBandwidthGbs = if (totalBytes > 0L && gpuKernelTimeMs > 0.0) totalBytes / (gpuKernelTimeMs * 1e6) else null,
            impliedTflops = if (totalFlops > 0L && gpuKernelTimeMs > 0.0) totalFlops / (gpuKernelTimeMs * 1e9) else null,
            hasXlaDump = hloMatch != null,
            hloModuleName = hloMatch?.hloModuleName,
            bySubsystem = bySubsystem,
            byOrigin = byOrigin,
            layers = layers,
            kernels = kernels,
            timeline = attributed,
        )
    }

    /**
     * Attributes every chronological kernel launch to its exact model layer (`-1` Embed, `0..L-1`
     * Transformer Layers, `L` LM Head, `L+1` Draft) and refined sublayer.
     *
     * When [hloMatch] is present, HLO instruction weight parameters provide exact ground-truth
     * layer/weight attribution. Otherwise, chronological anchor segmentation uses structural
     * per-layer anchors (`HcPrep` 2×/layer, or `ExpertGemmFp4`/`MoeRoute`/`GatedDelta`/`PrefillKernel`/
     * `DecodeKernel`) to map every launch cleanly onto its layer and sublayer.
     */
    internal fun attributeKernelsToLayers(
        kernels: List<RawKernel>,
        t0Ns: Long,
        numLayers: Int,
        layerInfos: List<LayerInfo>,
        hloMatch: XlaDumpMatcher.MatchResult?,
    ): List<KernelLaunch> {
        // Count HC Prep launches to see if we have 2x-per-layer gated-residual anchors (Qwen4 prefill).
        val hcPrepIndices = kernels.indices.filter { "HcPrep" in kernels[it].shortName }
        val useHcAnchors = numLayers > 0 && hcPrepIndices.size == 2 * numLayers

        // Fallback anchor: MoE router or lists per layer (Qwen4 decode / other MoE models).
        val moeRouteIndices = kernels.indices.filter {
            "RouteKernel" in kernels[it].shortName || "MoeRoute" in kernels[it].shortName ||
                "WideLists" in kernels[it].shortName || "ListsKernel" in kernels[it].shortName
        }.let { raw ->
            // Prefer RouteKernel / ListsKernel singly if both exist (each occurs once per layer).
            val routes = kernels.indices.filter { "RouteKernel" in kernels[it].shortName || "MoeRoute" in kernels[it].shortName }
            val lists = kernels.indices.filter { "WideLists" in kernels[it].shortName || "ListsKernel" in kernels[it].shortName }
            when {
                routes.size == numLayers -> routes
                lists.size == numLayers -> lists
                else -> raw
            }
        }
        val useMoeEndAnchors = !useHcAnchors && numLayers > 0 && moeRouteIndices.size == numLayers

        // Compute layer boundary ranges for anchor-based fallback.
        // Each anchor entry maps kernel index -> (layerIndex, phase: "pre_mixer" | "mixer" | "pre_moe" | "moe" | "head" | "draft")
        val fallbackLayer = IntArray(kernels.size) { -2 }
        val fallbackPhase = Array(kernels.size) { "" }

        if (useHcAnchors) {
            // hcPrepIndices[2*L] = start of Layer L (Pre-Mixer HC); hcPrepIndices[2*L + 1] = Pre-MoE HC of Layer L.
            val firstHc = hcPrepIndices.first()
            for (i in 0 until firstHc) {
                fallbackLayer[i] = -1
                fallbackPhase[i] = "Embed / Setup"
            }
            // Find end of last layer (last ExpertGemmFp4 / MoeCombine after last HcPrep).
            val lastHc = hcPrepIndices.last()
            var lastLayerEnd = kernels.lastIndex
            for (i in kernels.lastIndex downTo lastHc) {
                val nm = kernels[i].shortName
                if ("ExpertGemmFp4" in nm || "MoeCombine" in nm || "HcPrep" in nm) {
                    lastLayerEnd = min(kernels.lastIndex, i + 1)
                    break
                }
            }
            for (l in 0 until numLayers) {
                val preMixerStart = hcPrepIndices[2 * l]
                val preMoeStart = hcPrepIndices[2 * l + 1]
                val nextLayerStart = if (l + 1 < numLayers) hcPrepIndices[2 * (l + 1)] else (lastLayerEnd + 1)

                // Find HcMix inside preMixer..preMoe to split Pre-Mixer HC vs Mixer body
                val mix1 = (preMixerStart until preMoeStart).firstOrNull { "HcMix" in kernels[it].shortName }
                val mix2 = (preMoeStart until nextLayerStart).firstOrNull { "HcMix" in kernels[it].shortName }
                val lKind = layerInfos.getOrNull(l)
                val mixerName = when {
                    lKind?.hasLinearState == true -> "GDN"
                    lKind?.hasSparseIndex == true -> "Sparse Attn"
                    else -> "Attention"
                }

                for (i in preMixerStart until nextLayerStart) {
                    fallbackLayer[i] = l
                    fallbackPhase[i] = when {
                        mix1 != null && i <= mix1 -> "Pre-Mixer HC"
                        i < preMoeStart -> mixerName
                        mix2 != null && i <= mix2 -> "Pre-MoE HC"
                        else -> "MoE"
                    }
                }
            }
            // Tail after last layer: LM Head vs DFlash2 Draft
            var inDraft = false
            for (i in (lastLayerEnd + 1) until kernels.size) {
                val nm = kernels[i].shortName
                if (!inDraft && ("DecodeKernel" in nm || "PrefillKernel" in nm || "Fp4Gemm" in nm && i > lastLayerEnd + 8)) {
                    // First Fp4Gemm after layers is LM Head; subsequent attention/MLP/Fp4Gemm is DFlash2 draft.
                }
                if ("SampleKernel" in nm) {
                    fallbackLayer[i] = numLayers
                    fallbackPhase[i] = "Sampling"
                } else if ("Fp4Gemm" in nm && !inDraft && i < kernels.lastIndex - 5) {
                    fallbackLayer[i] = numLayers
                    fallbackPhase[i] = "LM Head"
                    inDraft = true
                } else if (inDraft) {
                    fallbackLayer[i] = numLayers + 1
                    fallbackPhase[i] = "DFlash2 Draft"
                } else {
                    fallbackLayer[i] = numLayers
                    fallbackPhase[i] = "LM Head"
                }
            }
        } else if (useMoeEndAnchors) {
            // Decode path: each layer ends right after its MoE (WideLists -> ExpertGemmFp4 -> combine).
            // Find end of each layer's MoE block.
            val layerEnds = IntArray(numLayers)
            for (l in 0 until numLayers) {
                val r = moeRouteIndices[l]
                val nextLimit = if (l + 1 < numLayers) moeRouteIndices[l + 1] else kernels.size
                var end = r
                for (i in r until min(nextLimit, r + 16)) {
                    val nm = kernels[i].shortName
                    if ("ExpertGemm" in nm || "QuantizeRows" in nm || "WideLists" in nm || "ListsKernel" in nm || "Moe" in nm) {
                        end = i
                    }
                }
                layerEnds[l] = end
            }
            var curStart = 0
            // Anything before layer 0's first mixer/norm is Embed (small heuristic: first 2 kernels).
            val embedEnd = min(2, moeRouteIndices.first())
            for (i in 0 until embedEnd) {
                fallbackLayer[i] = -1
                fallbackPhase[i] = "Embed"
            }
            curStart = embedEnd
            for (l in 0 until numLayers) {
                val end = layerEnds[l]
                val moeStart = max(curStart, moeRouteIndices[l] - 2)
                val lKind = layerInfos.getOrNull(l)
                val mixerName = if (lKind?.hasLinearState == true) "GDN" else "Attention"
                for (i in curStart..end) {
                    fallbackLayer[i] = l
                    fallbackPhase[i] = if (i >= moeStart) "MoE" else mixerName
                }
                curStart = end + 1
            }
            // Tail: LM Head (up to first Fp4Gemm/Sample) then Draft
            var sawHead = false
            for (i in curStart until kernels.size) {
                val nm = kernels[i].shortName
                if ("Sample" in nm) {
                    fallbackLayer[i] = numLayers
                    fallbackPhase[i] = "Sampling"
                } else if ("Fp4Gemm" in nm && !sawHead) {
                    fallbackLayer[i] = numLayers
                    fallbackPhase[i] = "LM Head"
                    sawHead = true
                } else if (sawHead) {
                    fallbackLayer[i] = numLayers + 1
                    fallbackPhase[i] = "DFlash2 Draft"
                } else {
                    fallbackLayer[i] = numLayers
                    fallbackPhase[i] = "LM Head"
                }
            }
        } else {
            // Generic model (e.g., dense Llama / Qwen3 / TwIL): segment evenly by attention kernel anchors if present.
            val attnAnchors = kernels.indices.filter {
                val nm = kernels[it].shortName
                "PrefillKernel" in nm || "DecodeKernel" in nm || "GdnChunkRecurrence" in nm || "GatedDelta" in nm
            }
            if (numLayers > 0 && attnAnchors.size == numLayers) {
                for (l in 0 until numLayers) {
                    val s = if (l == 0) 0 else (attnAnchors[l - 1] + attnAnchors[l]) / 2
                    val e = if (l + 1 < numLayers) (attnAnchors[l] + attnAnchors[l + 1]) / 2 else kernels.size
                    for (i in s until e) {
                        fallbackLayer[i] = l
                        fallbackPhase[i] = "Layer $l"
                    }
                }
            }
        }

        return kernels.mapIndexed { idx, rk ->
            val base = KernelClassifier.classifyCudaKernel(rk.shortName, rk.demangledName)
            val hlo = hloMatch?.perLaunch?.getOrNull(idx)

            var layerIdx = hlo?.layerIndex ?: fallbackLayer[idx].takeIf { it != -2 }
            val phase = fallbackPhase[idx]
            var subsystem = base.subsystem
            var sublayer = base.sublayer

            // Refine subsystem & sublayer using HLO weight attribution first, then anchor phase context.
            if (hlo != null && hlo.weights.isNotEmpty()) {
                val wc = KernelClassifier.classifyWeight(hlo.weights.first())
                if (wc.isDraft) {
                    subsystem = Subsystem.DRAFT
                    layerIdx = numLayers + 1
                    sublayer = "${wc.sublayer} · ${base.sublayer}"
                } else if (base.origin != KernelOrigin.TLALOC_CUDA) {
                    // For generic cuBLAS GEMMs & XLA fusions, attribute to the weight's subsystem!
                    subsystem = wc.subsystem
                    sublayer = "${wc.sublayer} (${hlo.weights.first()})"
                }
            } else if (phase.isNotEmpty()) {
                when {
                    phase == "DFlash2 Draft" -> {
                        subsystem = Subsystem.DRAFT
                        sublayer = "Draft · ${base.sublayer}"
                    }
                    phase == "LM Head" && base.origin == KernelOrigin.TLALOC_CUDA && "Fp4Gemm" in rk.shortName -> {
                        subsystem = Subsystem.HEAD_EMBED
                        sublayer = "LM Head NVFP4 GEMM"
                    }
                    phase == "Pre-Mixer HC" && base.origin == KernelOrigin.CUBLAS_GEMM -> {
                        subsystem = Subsystem.GATED_RESIDUAL
                        sublayer = "HC Down/Up FP8 GEMM (Pre-Mixer)"
                    }
                    phase == "Pre-MoE HC" && base.origin == KernelOrigin.CUBLAS_GEMM -> {
                        subsystem = Subsystem.GATED_RESIDUAL
                        sublayer = "HC Down/Up FP8 GEMM (Pre-MoE)"
                    }
                    phase == "GDN" && base.origin == KernelOrigin.CUBLAS_GEMM -> {
                        subsystem = Subsystem.DENSE_GEMM
                        sublayer = if ("Kernel2" in rk.shortName) "GDN Gate/Alpha/Beta GEMM" else "GDN qkvz / out_proj FP8 GEMM"
                    }
                    phase == "Sparse Attn" && base.origin == KernelOrigin.CUBLAS_GEMM -> {
                        subsystem = Subsystem.DENSE_GEMM
                        sublayer = "Attn Q/K/V/O or Indexer GEMM"
                    }
                    phase == "MoE" && base.origin == KernelOrigin.CUBLAS_GEMM -> {
                        subsystem = Subsystem.MOE
                        sublayer = "MoE Router / Shared Gate GEMM"
                    }
                    phase.isNotEmpty() && base.subsystem == Subsystem.XLA_GLUE -> {
                        sublayer = "$phase · ${base.sublayer}"
                    }
                }
            }

            // Special case: PLE layer 1 has massive PLE projections & conv; tag if known.
            if (layerIdx != null && layerIdx in layerInfos.indices && layerInfos[layerIdx].hasPle &&
                "nvjet_sm121_tss" in rk.shortName
            ) {
                subsystem = Subsystem.PLE
                sublayer = "PLE BF16 Key/Value Projection"
            }

            KernelLaunch(
                index = idx,
                startUs = (rk.startNs - t0Ns) / 1e3,
                endUs = (rk.endNs - t0Ns) / 1e3,
                durationUs = (rk.endNs - rk.startNs) / 1e3,
                shortName = rk.shortName,
                demangledName = rk.demangledName,
                subsystem = subsystem,
                origin = base.origin,
                layerIndex = layerIdx,
                sublayer = sublayer,
                sourceHint = base.sourceHint,
                gridX = rk.gridX,
                gridY = rk.gridY,
                gridZ = rk.gridZ,
                blockX = rk.blockX,
                blockY = rk.blockY,
                blockZ = rk.blockZ,
                registersPerThread = rk.registersPerThread,
                sharedMemoryBytes = rk.sharedMemoryBytes,
                graphId = rk.graphId,
                streamId = rk.streamId,
                hloInstruction = hlo?.instruction,
                weights = hlo?.weights.orEmpty(),
                estimatedBytes = hlo?.bytes ?: 0L,
                estimatedFlops = hlo?.flops ?: 0L,
            )
        }
    }

    private fun splitExecutions(kernels: List<RawKernel>, copies: List<RawMemcpy>): List<ExecutionSlice> {
        val d2h = copies.filter { it.copyKind == 2 }
        val h2d = copies.filter { it.copyKind == 1 }

        if (d2h.isEmpty()) {
            val begin = kernels.minOf { it.startNs }
            val end = kernels.maxOf { it.endNs }
            return listOf(
                ExecutionSlice(
                    index = 0,
                    kernels = kernels,
                    beginNs = begin,
                    endNs = end,
                    kernelBusyNs = kernels.sumOf { it.endNs - it.startNs },
                    memcpyNs = copies.sumOf { it.endNs - it.startNs },
                    hostGapNs = null,
                    h2dSizes = h2d.map { it.bytes },
                ),
            )
        }

        val slices = mutableListOf<ExecutionSlice>()
        var prevEnd: Long? = null
        var ki = 0
        for (c in d2h) {
            val ks = mutableListOf<RawKernel>()
            while (ki < kernels.size && kernels[ki].startNs < c.endNs) {
                ks.add(kernels[ki])
                ki++
            }
            if (ks.isEmpty()) {
                prevEnd = c.endNs
                continue
            }
            val firstK = ks.first().startNs
            val matchingH2d = h2d.filter { (prevEnd == null || it.startNs >= prevEnd) && it.startNs <= firstK }
            val begin = matchingH2d.firstOrNull()?.startNs ?: firstK
            val copyNs = matchingH2d.sumOf { it.endNs - it.startNs } + (c.endNs - c.startNs)
            slices.add(
                ExecutionSlice(
                    index = slices.size,
                    kernels = ks,
                    beginNs = begin,
                    endNs = max(c.endNs, ks.maxOf { it.endNs }),
                    kernelBusyNs = ks.sumOf { it.endNs - it.startNs },
                    memcpyNs = copyNs,
                    hostGapNs = prevEnd?.let { max(0L, begin - it) },
                    h2dSizes = matchingH2d.map { it.bytes },
                ),
            )
            prevEnd = c.endNs
        }
        // Any remaining kernels after last D2H
        if (ki < kernels.size) {
            val rem = kernels.subList(ki, kernels.size)
            val begin = rem.first().startNs
            slices.add(
                ExecutionSlice(
                    index = slices.size,
                    kernels = rem,
                    beginNs = begin,
                    endNs = rem.maxOf { it.endNs },
                    kernelBusyNs = rem.sumOf { it.endNs - it.startNs },
                    memcpyNs = 0L,
                    hostGapNs = prevEnd?.let { max(0L, begin - it) },
                    h2dSizes = emptyList(),
                ),
            )
        }
        return slices
    }

    private fun inferNumLayers(kernels: List<RawKernel>): Int {
        val hc = kernels.count { "HcPrep" in it.shortName }
        if (hc > 0 && hc % 2 == 0) return hc / 2
        val route = kernels.count { "RouteKernel" in it.shortName || "MoeRoute" in it.shortName }
        if (route > 0) return route
        val moe = kernels.count { "WideLists" in it.shortName || "ListsKernel" in it.shortName }
        if (moe > 0) return moe
        val attn = kernels.count { "PrefillKernel" in it.shortName || "DecodeKernel" in it.shortName }
        return max(1, attn)
    }

    private fun inferWorkloadType(label: String, file: String, kernels: List<RawKernel>): String {
        val l = (label + " " + file).lowercase()
        return when {
            "prefill" in l -> "prefill"
            "decode" in l -> "decode"
            kernels.any { "PrefillKernelSparse" in it.shortName || "GdnChunk" in it.shortName } -> "prefill"
            kernels.any { "DecodeKernel" in it.shortName || "GatedDeltaKernel" in it.shortName } -> "decode"
            else -> "custom"
        }
    }

    private fun inferTokens(workload: String, label: String, file: String, kernels: List<RawKernel>): Int? {
        if (workload == "prefill") {
            // HcPrepFastN4Kernel gridX == tokens (e.g. 4096)
            kernels.firstOrNull { "HcPrep" in it.shortName }?.gridX?.takeIf { it >= 16 }?.let { return it }
            kernels.firstOrNull { "QuantizeRows" in it.shortName }?.gridX?.takeIf { it >= 16 }?.let { return it }
            Regex("(?:t|chunk|p)(\\d{3,5})").find(label + " " + file)?.groupValues?.get(1)?.toIntOrNull()?.let { return it }
        }
        return null
    }

    private fun queryKernels(sqlitePath: Path): List<RawKernel> {
        val sql = """
            SELECT k.start, k.end,
                   COALESCE(sn.value, '?'),
                   COALESCE(dn.value, COALESCE(sn.value, '?')),
                   k.gridX, k.gridY, k.gridZ,
                   k.blockX, k.blockY, k.blockZ,
                   k.registersPerThread,
                   (COALESCE(k.staticSharedMemory, 0) + COALESCE(k.dynamicSharedMemory, 0)),
                   COALESCE(k.graphId, 0),
                   COALESCE(k.streamId, 0)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds sn ON k.shortName = sn.id
            LEFT JOIN StringIds dn ON k.demangledName = dn.id
            ORDER BY k.start ASC;
        """.trimIndent()
        return runSqliteQuery(sqlitePath, sql).mapNotNull { cols ->
            if (cols.size < 14) return@mapNotNull null
            RawKernel(
                startNs = cols[0].toLongOrNull() ?: return@mapNotNull null,
                endNs = cols[1].toLongOrNull() ?: return@mapNotNull null,
                shortName = cols[2],
                demangledName = cols[3],
                gridX = cols[4].toIntOrNull() ?: 1,
                gridY = cols[5].toIntOrNull() ?: 1,
                gridZ = cols[6].toIntOrNull() ?: 1,
                blockX = cols[7].toIntOrNull() ?: 1,
                blockY = cols[8].toIntOrNull() ?: 1,
                blockZ = cols[9].toIntOrNull() ?: 1,
                registersPerThread = cols[10].toIntOrNull() ?: 0,
                sharedMemoryBytes = cols[11].toIntOrNull() ?: 0,
                graphId = cols[12].toLongOrNull() ?: 0L,
                streamId = cols[13].toIntOrNull() ?: 0,
            )
        }
    }

    private fun queryMemcpys(sqlitePath: Path): List<RawMemcpy> {
        val sql = "SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start ASC;"
        return runSqliteQuery(sqlitePath, sql).mapNotNull { cols ->
            if (cols.size < 4) return@mapNotNull null
            RawMemcpy(
                startNs = cols[0].toLongOrNull() ?: return@mapNotNull null,
                endNs = cols[1].toLongOrNull() ?: return@mapNotNull null,
                copyKind = cols[2].toIntOrNull() ?: 0,
                bytes = cols[3].toLongOrNull() ?: 0L,
            )
        }
    }

    private fun queryGpuName(sqlitePath: Path): String? {
        val rows = runSqliteQuery(sqlitePath, "SELECT name FROM TARGET_INFO_GPU LIMIT 1;", allowError = true)
        return rows.firstOrNull()?.firstOrNull()?.takeIf { it.isNotBlank() }
    }

    private fun runSqliteQuery(sqlitePath: Path, sql: String, allowError: Boolean = false): List<List<String>> {
        require(Files.exists(sqlitePath)) { "SQLite profile does not exist: $sqlitePath" }
        val pb = ProcessBuilder(
            "sqlite3", "-batch", "-noheader", "-separator", "\t",
            sqlitePath.toAbsolutePath().toString(),
            sql,
        )
        pb.redirectErrorStream(false)
        val proc = pb.start()
        val out = mutableListOf<List<String>>()
        proc.inputStream.bufferedReader().use { r ->
            r.forEachLine { line ->
                if (line.isNotEmpty()) out.add(line.split('\t'))
            }
        }
        val err = proc.errorStream.bufferedReader().readText()
        val code = proc.waitFor()
        if (code != 0 && !allowError) {
            error("sqlite3 exited with code $code on $sqlitePath: $err")
        }
        return out
    }
}

/**
 * Optional XLA HLO dump (`--xla_dump_to`) matcher that maps GPU kernel launches to exact HLO
 * instructions, weight tensor parameters, estimated byte traffic, and FLOPs.
 */
internal object XlaDumpMatcher {

    data class LaunchAttribution(
        val instruction: String,
        val layerIndex: Int?,
        val weights: List<String>,
        val bytes: Long,
        val flops: Long,
    )

    data class MatchResult(
        val hloModuleName: String,
        val matchedEntryId: String?,
        val perLaunch: List<LaunchAttribution?>,
    )

    private val DT_BYTES = mapOf(
        "f32" to 4L, "bf16" to 2L, "f16" to 2L, "s32" to 4L, "u32" to 4L, "s8" to 1L, "u8" to 1L,
        "pred" to 1L, "s64" to 8L, "u64" to 8L, "f64" to 8L, "s16" to 2L, "u16" to 2L,
        "f8e4m3fn" to 1L, "f8e5m2" to 1L,
    )
    private val SHAPE_RE = Regex("\\b(f32|bf16|f16|s32|u32|s8|u8|pred|s64|u64|f64|s16|u16|f8e4m3fn|f8e5m2)\\[([0-9,]*)]")
    private val ENTRY_PARAM_RE = Regex("(?:ROOT )?%([\\w.\\-]+) = (.*?) parameter\\((\\d+)\\)")
    private val INSTR_DEF_RE = Regex("(?:ROOT )?%([\\w.\\-]+) = ")
    private val THUNK_LINE_RE = Regex("\\s*(\\d+): (k\\w+)")
    private val THUNK_KERNEL_RE = Regex("kernel=([\\w.\\-]+), profile_annotation=([\\w.\\-]+)")
    // Newer XLA writes the kernel name as a bare token after the bracket block:
    // "005: kCustomKernel [prev=... | next=...] gemm_fusion_dot_739 grid: ...".
    private val THUNK_BRACKET_RE = Regex("\\]\\s+([\\w.\\-]+)")
    private val THUNK_META_RE = Regex("profile_annotation: \"([^\"]+)\"\\s*thunk_id: (\\d+)")

    fun attributeExecution(
        dumpDir: Path,
        manifest: ServingManifest?,
        kernels: List<NsysProfileReader.RawKernel>,
        h2dSizes: List<Long>,
    ): MatchResult? {
        val candidates = Files.list(dumpDir).use { stream ->
            stream.filter { it.fileName.toString().endsWith("gpu_after_optimizations.txt") }.toList()
        }
        if (candidates.isEmpty()) return null

        val kernelNames = kernels.map { it.shortName }.toSet()
        var bestPath: Path? = null
        var bestScore = Double.NEGATIVE_INFINITY

        for (p in candidates) {
            val base = p.toString().substringBefore(".sm_")
            val seqFile = Path.of("$base.thunk_sequence.txt")
            if (!Files.exists(seqFile)) continue
            val seqText = Files.readString(seqFile)
            val seqKernels = (Regex("kernel=([\\w.\\-]+)").findAll(seqText).map { it.groupValues[1] } +
                THUNK_BRACKET_RE.findAll(seqText).map { it.groupValues[1] })
                .map { it.replace('.', '_') }.toSet()
            val overlap = kernelNames.intersect(seqKernels).size.toDouble() / max(1, kernelNames.size)
            val score = overlap * 100.0 + (if (h2dSizes.isNotEmpty()) 1.0 else 0.0)
            if (score > bestScore) {
                bestScore = score
                bestPath = p
            }
        }
        val chosen = bestPath ?: return null
        val hloText = Files.readString(chosen)
        val base = chosen.toString().substringBefore(".sm_")

        // Parse computations & instructions
        val comps = LinkedHashMap<String, MutableList<String>>()
        val instrMap = HashMap<String, String>(8192)
        var curComp: String? = null
        var entryComp: String? = null
        for (line in hloText.lineSequence()) {
            if (!line.startsWith(" ")) {
                val m = Regex("^(ENTRY )?%?([\\w.\\-]+) .*\\{\\s*$").find(line)
                if (m != null) {
                    curComp = m.groupValues[2]
                    comps[curComp] = mutableListOf()
                    if (m.groupValues[1].isNotEmpty()) entryComp = curComp
                }
            } else if (curComp != null) {
                val trimmed = line.trim()
                comps[curComp]?.add(trimmed)
                INSTR_DEF_RE.find(trimmed)?.let { instrMap[it.groupValues[1]] = trimmed }
            }
        }

        // Entry params
        val params = HashMap<String, Triple<Int, String, List<Int>>>()
        for (ln in comps[entryComp].orEmpty()) {
            val m = ENTRY_PARAM_RE.find(ln) ?: continue
            val shape = firstShape(m.groupValues[2]) ?: continue
            params[m.groupValues[1]] = Triple(m.groupValues[3].toInt(), shape.first, shape.second)
        }

        // Match manifest entry by parameter dims
        var matchedEntryId: String? = null
        val paramNames = HashMap<Int, String>()
        val paramRoles = HashMap<Int, DecodeSlotRole>()
        if (manifest != null && params.isNotEmpty()) {
            val sortedParams = params.values.sortedBy { it.first }
            for (e in manifest.entries) {
                if (e.inputs.size != sortedParams.size) continue
                val ok = e.inputs.zip(sortedParams).all { (slot, p) -> slot.type.dims == p.third }
                if (ok) {
                    matchedEntryId = e.entryId
                    for ((k, slot) in e.inputs.withIndex()) {
                        paramNames[k] = slot.name
                        paramRoles[k] = slot.role
                    }
                    break
                }
            }
        }

        // Parse thunk sequence + metadata
        val metaMap = HashMap<Int, String>()
        val metaFile = Path.of("$base.thunk_metadata.txt")
        if (Files.exists(metaFile)) {
            for (m in THUNK_META_RE.findAll(Files.readString(metaFile))) {
                metaMap[m.groupValues[2].toInt()] = m.groupValues[1]
            }
        }
        val thunks = mutableListOf<Triple<String, String?, String>>()
        val seqFile = Path.of("$base.thunk_sequence.txt")
        if (Files.exists(seqFile)) {
            for (ln in Files.readAllLines(seqFile)) {
                val tm = THUNK_LINE_RE.find(ln) ?: continue
                val tid = tm.groupValues[1].toInt()
                val kind = tm.groupValues[2]
                val km = THUNK_KERNEL_RE.find(ln)
                val bm = THUNK_BRACKET_RE.find(ln)
                if (km != null) {
                    thunks.add(Triple(km.groupValues[2], km.groupValues[1], kind))
                } else if (kind == "kCustomCall") {
                    // The sequence names no kernel for custom calls; the metadata's
                    // profile_annotation is the HLO instruction, and the launch is
                    // consumed positionally by the walk.
                    thunks.add(Triple(metaMap[tid] ?: "custom-call.$tid", null, kind))
                } else if (kind !in setOf("kSequential", "kCommandBuffer", "kWhile", "kConditional")) {
                    thunks.add(Triple(metaMap[tid] ?: bm?.groupValues?.get(1) ?: "thunk$tid", bm?.groupValues?.get(1), kind))
                }
            }
        }

        fun resolve(name: String, depth: Int = 0): String {
            if (name in params || depth > 8) return name
            val ln = instrMap[name] ?: return name
            val m = Regex("= .*? (?:bitcast|get-tuple-element|copy|reshape)\\(%([\\w.\\-]+)").find(ln)
            return if (m != null) resolve(m.groupValues[1], depth + 1) else name
        }

        fun operands(instr: String): List<String> {
            val ln = instrMap[instr] ?: return emptyList()
            val m = Regex("= .*? (?:fusion|custom-call)\\(([^)]*)\\)").find(ln) ?: return emptyList()
            return m.groupValues[1].split(',').map { it.trim().removePrefix("%") }.filter { it.isNotEmpty() }
        }

        fun valueBytes(name: String): Long {
            val r = resolve(name)
            params[r]?.let { (_, dt, dims) ->
                return dims.fold(1L) { a, b -> a * b } * (DT_BYTES[dt] ?: 4L)
            }
            val ln = instrMap[name] ?: return 0L
            val rhs = ln.substringAfter(" = ", "")
            val head = rhs.split(Regex(" [\\w\\-]+\\("), limit = 2).firstOrNull() ?: return 0L
            return shapeBytes(head.replace(Regex("s8\\[[0-9]*]"), ""))
        }

        val numLayers = manifest?.model?.numLayers ?: 0
        val attrCache = HashMap<String, LaunchAttribution>()
        fun buildAttr(raw: String, alt: String?): LaunchAttribution = attrCache.getOrPut("$raw|$alt") {
            // Annotations and kernel names arrive with underscores where the HLO
            // instruction names use dots (and sometimes without the specialization
            // suffix); try the raw name, its dotted form, and the kernel's own name.
            val instr = listOfNotNull(raw, raw.replace('_', '.'), alt?.replace('_', '.'))
                .firstOrNull { it in instrMap } ?: raw
            val ops = operands(instr).map { resolve(it) }
            val weights = mutableListOf<String>()
            var layerIdx: Int? = null
            for (o in ops) {
                val p = params[o] ?: continue
                val nm = paramNames[p.first] ?: continue
                val role = paramRoles[p.first]
                if (role == DecodeSlotRole.WEIGHT) {
                    weights.add(nm)
                    if (layerIdx == null) {
                        val wc = KernelClassifier.classifyWeight(nm)
                        layerIdx = when {
                            wc.isDraft -> numLayers + 1
                            wc.isHead -> numLayers
                            wc.isEmbed -> -1
                            else -> wc.layerIndex
                        }
                    }
                } else if (role == DecodeSlotRole.KV_POOL_IN || role == DecodeSlotRole.STATE_POOL_IN) {
                    if (layerIdx == null) layerIdx = KernelClassifier.extractLayerIndex(nm)
                }
            }
            val bytes = valueBytes(instr) + operands(instr).sumOf { valueBytes(it) }
            val flops = estimateHloFlops(instr, instrMap, comps)
            LaunchAttribution(instr, layerIdx, weights.distinct(), bytes, flops)
        }

        // Walk kernels in chronological order against thunk sequence (matching profile_report.py)
        val perLaunch = ArrayList<LaunchAttribution?>(kernels.size)
        var ti = 0
        var libTaken = 0
        for (rk in kernels) {
            var instr: String? = null
            var j = ti
            while (j < thunks.size && j < ti + 256) {
                val (ann, kname, _) = thunks[j]
                if (kname == rk.shortName) {
                    instr = ann
                    ti = j + 1
                    libTaken = 0
                    break
                }
                j++
            }
            if (instr == null && ti < thunks.size && thunks[ti].second == null) {
                if (libTaken >= 1 && ti + 1 < thunks.size && thunks[ti + 1].second == null) {
                    ti++
                    libTaken = 0
                }
                instr = thunks[ti].first
                libTaken++
            }
            if (instr == null) {
                val idxDot = rk.shortName.lastIndexOf('_')
                if (idxDot > 0 && rk.shortName.substring(idxDot + 1).all { it.isDigit() }) {
                    val guess = rk.shortName.substring(0, idxDot) + "." + rk.shortName.substring(idxDot + 1)
                    if (guess in instrMap) instr = guess
                } else if (rk.shortName in instrMap) {
                    instr = rk.shortName
                }
            }
            perLaunch.add(instr?.let { buildAttr(it, rk.shortName) })
        }

        return MatchResult(chosen.fileName.toString(), matchedEntryId, perLaunch)
    }

    private fun firstShape(text: String): Pair<String, List<Int>>? {
        val m = SHAPE_RE.find(text) ?: return null
        val dims = m.groupValues[2].split(',').mapNotNull { it.trim().toIntOrNull() }
        return m.groupValues[1] to dims
    }

    private fun shapeBytes(text: String): Long {
        var total = 0L
        for (m in SHAPE_RE.findAll(text)) {
            val dt = m.groupValues[1]
            val dims = m.groupValues[2].split(',').mapNotNull { it.trim().toLongOrNull() }
            val elems = dims.fold(1L) { a, b -> a * b }
            total += elems * (DT_BYTES[dt] ?: 4L)
        }
        return total
    }

    private fun estimateHloFlops(instr: String, instrMap: Map<String, String>, comps: Map<String, List<String>>): Long {
        val ln = instrMap[instr] ?: return 0L
        val lines = mutableListOf(ln)
        Regex("calls=%([\\w.\\-]+)").find(ln)?.groupValues?.get(1)?.let { c ->
            comps[c]?.let { lines.addAll(it) }
        }
        val local = HashMap<String, String>()
        for (l in lines) INSTR_DEF_RE.find(l)?.let { local[it.groupValues[1]] = l }
        var total = 0L
        for (l in lines) {
            val isDot = " dot(" in l
            val isCublas = "__cublas" in l && "custom-call(" in l
            if (!isDot && !isCublas) continue
            val lhsRef = if (isDot) Regex(" dot\\(%([\\w.\\-]+),").find(l)?.groupValues?.get(1)
            else Regex("custom-call\\(%([\\w.\\-]+),").find(l)?.groupValues?.get(1)
            val cdRaw = if (isDot) Regex("lhs_contracting_dims=\\{([0-9,]*)}").find(l)?.groupValues?.get(1)
            else Regex("\"lhs_contracting_dimensions\":\\[([^]]*)]").find(l)?.groupValues?.get(1)
            if (lhsRef == null || cdRaw == null) continue
            val lhsLine = local[lhsRef] ?: instrMap[lhsRef] ?: continue
            val ldims = firstShape(lhsLine.substringAfter(" = ", ""))?.second ?: continue
            val rdims = firstShape(l.substringAfter(" = ", ""))?.second ?: continue
            var k = 1L
            for (d in Regex("\\d+").findAll(cdRaw).map { it.value.toInt() }) {
                if (d in ldims.indices) k *= ldims[d]
            }
            val n = rdims.fold(1L) { a, b -> a * b }
            total += 2L * n * k
        }
        return total
    }
}
