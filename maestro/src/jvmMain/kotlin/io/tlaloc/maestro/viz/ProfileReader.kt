package io.tlaloc.maestro.viz

import io.tlaloc.core.io.JsonArray
import io.tlaloc.core.io.JsonNumber
import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.JsonString
import io.tlaloc.core.io.parseJson
import io.tlaloc.maestro.serving.ServingManifest
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.max
import kotlin.math.min

/**
 * Pluggable accelerator profile reader SPI.
 *
 * Implement [ProfileReader] and register it with [ProfileReaderRegistry] to add native support
 * for new hardware profilers (e.g., Google TPU XProf `.xplane.pb` / `.trace.json`, Apple Metal
 * `.gputrace`, AMD ROCm `.rpd`, or Perfetto `.pftrace`) without changing the visualizer UI or
 * [VisualizationBundle] schema.
 */
interface ProfileReader {
    val id: String
    val defaultAccelerator: AcceleratorKind

    /** Returns true if this reader handles [path] (by extension or content sniff). */
    fun supports(path: Path): Boolean

    fun read(
        input: NsysProfileReader.ProfileInput,
        manifest: ServingManifest? = null,
        arch: ModelArchitectureSummary? = null,
    ): ProfileRun
}

/**
 * Registry of accelerator [ProfileReader] implementations. Ships with:
 * - [NsysProfileReader]: NVIDIA CUDA / Nsight Systems `.sqlite` + optional XLA HLO dump.
 * - [ChromeTraceProfileReader]: TPU XProf / JAX / Perfetto / Chrome Trace `.trace.json` / `.json`.
 */
object ProfileReaderRegistry {
    private val readers = mutableListOf<ProfileReader>(
        NsysProfileReader,
        ChromeTraceProfileReader,
    )

    fun register(reader: ProfileReader) {
        readers.removeAll { it.id == reader.id }
        readers.add(0, reader)
    }

    fun all(): List<ProfileReader> = readers.toList()

    fun readerFor(path: Path): ProfileReader =
        readers.firstOrNull { it.supports(path) }
            ?: throw IllegalArgumentException(
                "No ProfileReader registered for '${path.fileName}'. Supported readers: " +
                    readers.joinToString { "${it.id} (${it.defaultAccelerator.label})" },
            )
}

/**
 * Accelerator-agnostic reader for Chrome Trace / Perfetto / Google TPU XProf `.trace.json` / `.json`
 * files (`{"traceEvents": [{"ph":"X", "name":..., "ts":..., "dur":..., "pid":..., "tid":..., "args":...}]}`).
 *
 * Automatically detects TPU (XProf / Pallas / Mosaic / MXU / ICI collectives), Apple Metal,
 * AMD ROCm, CUDA, or CPU traces from process/event metadata, classifies ops into Tlaloc's
 * [Subsystem] and [KernelOrigin] taxonomy, and preserves accelerator-specific attributes
 * (such as TPU `flops`, `bytes_accessed`, `vmem_bytes`, `mxu_utilization`, `hlo_op`, `hlo_module`)
 * in [KernelLaunch.extraMetrics].
 */
object ChromeTraceProfileReader : ProfileReader {
    override val id: String = "chrome-trace"
    override val defaultAccelerator: AcceleratorKind = AcceleratorKind.TPU

    override fun supports(path: Path): Boolean {
        val name = path.fileName.toString().lowercase()
        return name.endsWith(".json") || name.endsWith(".trace.json") || name.endsWith(".chrome_trace")
    }

    override fun read(
        input: NsysProfileReader.ProfileInput,
        manifest: ServingManifest?,
        arch: ModelArchitectureSummary?,
    ): ProfileRun {
        require(Files.exists(input.sqlitePath)) { "Trace file does not exist: ${input.sqlitePath}" }
        val root = parseJson(Files.readString(input.sqlitePath))
        val eventsArr: JsonArray = when (root) {
            is JsonArray -> root
            is JsonObject -> (root["traceEvents"] as? JsonArray)
                ?: throw IllegalArgumentException("Chrome trace JSON ${input.sqlitePath} lacks 'traceEvents' array")
            else -> throw IllegalArgumentException("Chrome trace JSON ${input.sqlitePath} is neither array nor object")
        }

        val processNames = mutableMapOf<String, String>()
        val rawEvents = mutableListOf<TraceEvent>()
        var detectedHardware: String? = null

        for (item in eventsArr.elements) {
            val obj = item as? JsonObject ?: continue
            val ph = (obj["ph"] as? JsonString)?.value ?: continue
            val pid = jsonScalarStr(obj["pid"]) ?: "0"
            if (ph == "M") {
                val mname = (obj["name"] as? JsonString)?.value
                val args = obj["args"] as? JsonObject
                if (mname == "process_name" && args != null) {
                    val pname = (args["name"] as? JsonString)?.value
                    if (pname != null) {
                        processNames[pid] = pname
                        if (detectedHardware == null && ("tpu" in pname.lowercase() || "metal" in pname.lowercase() || "gpu" in pname.lowercase())) {
                            detectedHardware = pname
                        }
                    }
                }
                continue
            }
            if (ph != "X") continue
            val name = (obj["name"] as? JsonString)?.value ?: continue
            val ts = (obj["ts"] as? JsonNumber)?.value ?: continue
            val dur = (obj["dur"] as? JsonNumber)?.value ?: continue
            if (dur <= 0.0) continue
            val tid = jsonScalarStr(obj["tid"])?.toIntOrNull() ?: pid.hashCode().and(0xFF)
            val cat = (obj["cat"] as? JsonString)?.value ?: ""
            val args = obj["args"] as? JsonObject
            rawEvents.add(TraceEvent(name, cat, ts, dur, pid, tid, args))
        }
        require(rawEvents.isNotEmpty()) { "Chrome trace ${input.sqlitePath} contains no complete ('X') duration events" }
        rawEvents.sortBy { it.tsUs }

        val accel = detectAccelerator(processNames.values, rawEvents)
        val numLayers = arch?.numLayers ?: manifest?.model?.numLayers ?: 0
        val layerInfos = arch?.layers ?: (0 until numLayers).map { LayerInfo(it, "L$it", "Layer") }
        val t0Us = rawEvents.minOf { it.tsUs }

        val launches = rawEvents.mapIndexed { idx, ev ->
            val cls = classifyTraceEvent(ev, accel)
            val hloOp = (ev.args?.get("hlo_op") as? JsonString)?.value
                ?: (ev.args?.get("long_name") as? JsonString)?.value
            val flops = (ev.args?.get("flops") as? JsonNumber)?.value?.toLong() ?: 0L
            val bytes = (ev.args?.get("bytes_accessed") as? JsonNumber)?.value?.toLong()
                ?: (ev.args?.get("bytes") as? JsonNumber)?.value?.toLong() ?: 0L
            val vmem = (ev.args?.get("vmem_bytes") as? JsonNumber)?.value?.toInt()
                ?: (ev.args?.get("shared_memory") as? JsonNumber)?.value?.toInt() ?: 0
            val mxuOrRegs = (ev.args?.get("mxu_utilization_pct") as? JsonNumber)?.value?.toInt()
                ?: (ev.args?.get("registers") as? JsonNumber)?.value?.toInt() ?: 0
            val layerIdx = (ev.args?.get("layer") as? JsonNumber)?.value?.toInt()
                ?: KernelClassifier.extractLayerIndex(ev.name)
                ?: hloOp?.let { KernelClassifier.extractLayerIndex(it) }

            val extra = LinkedHashMap<String, String>()
            if (ev.cat.isNotEmpty()) extra["category"] = ev.cat
            processNames[ev.pid]?.let { extra["device_plane"] = it }
            ev.args?.fields?.entries?.forEach { (k, v) ->
                if (k !in setOf("flops", "bytes_accessed", "bytes", "hlo_op", "long_name") && extra.size < 8) {
                    jsonScalarStr(v)?.let { extra[k] = it }
                }
            }

            KernelLaunch(
                index = idx,
                startUs = ev.tsUs - t0Us,
                endUs = (ev.tsUs - t0Us) + ev.durUs,
                durationUs = ev.durUs,
                shortName = ev.name,
                demangledName = hloOp ?: ev.name,
                subsystem = cls.subsystem,
                origin = cls.origin,
                layerIndex = layerIdx,
                sublayer = cls.sublayer,
                sourceHint = cls.sourceHint,
                gridX = 1, gridY = 1, gridZ = 1,
                blockX = 1, blockY = 1, blockZ = 1,
                registersPerThread = mxuOrRegs,
                sharedMemoryBytes = vmem,
                graphId = 1L,
                streamId = ev.tid,
                hloInstruction = hloOp,
                weights = emptyList(),
                estimatedBytes = bytes,
                estimatedFlops = flops,
                extraMetrics = extra,
            )
        }

        val gpuKernelTimeMs = launches.sumOf { it.durationUs } / 1000.0
        val deviceSpanMs = max(gpuKernelTimeMs, (launches.maxOf { it.endUs } - launches.minOf { it.startUs }) / 1000.0)
        val idleGapMs = max(0.0, deviceSpanMs - gpuKernelTimeMs)
        val busyPct = if (deviceSpanMs > 0.0) min(100.0, gpuKernelTimeMs * 100.0 / deviceSpanMs) else 0.0
        val totalBytes = launches.sumOf { it.estimatedBytes }
        val totalFlops = launches.sumOf { it.estimatedFlops }
        val workload = input.workloadType ?: if ("decode" in input.label.lowercase()) "decode" else "prefill"
        val throughput = input.tokensProcessed?.takeIf { it > 0 && deviceSpanMs > 0.0 }?.let { it * 1000.0 / deviceSpanMs }

        val bySubsystem = Subsystem.entries.mapNotNull { sub ->
            val ks = launches.filter { it.subsystem == sub }
            if (ks.isEmpty()) return@mapNotNull null
            val ms = ks.sumOf { it.durationUs } / 1000.0
            val b = ks.sumOf { it.estimatedBytes }
            val f = ks.sumOf { it.estimatedFlops }
            SubsystemStats(
                subsystem = sub,
                totalMs = ms,
                sharePct = if (gpuKernelTimeMs > 0.0) ms * 100.0 / gpuKernelTimeMs else 0.0,
                launches = ks.size,
                totalBytes = b,
                totalFlops = f,
                impliedBandwidthGbs = if (b > 0L && ms > 0.0) b / (ms * 1e6) else null,
                impliedTflops = if (f > 0L && ms > 0.0) f / (ms * 1e9) else null,
            )
        }.sortedByDescending { it.totalMs }

        val byOrigin = KernelOrigin.entries.mapNotNull { org ->
            val ks = launches.filter { it.origin == org }
            if (ks.isEmpty()) return@mapNotNull null
            val ms = ks.sumOf { it.durationUs } / 1000.0
            OriginStats(org, ms, if (gpuKernelTimeMs > 0.0) ms * 100.0 / gpuKernelTimeMs else 0.0, ks.size)
        }.sortedByDescending { it.totalMs }

        val groupedLayers = launches.groupBy { it.layerIndex ?: -2 }
        val layers = groupedLayers.entries.sortedBy { it.key }.map { (lidx, ks) ->
            val ms = ks.sumOf { it.durationUs } / 1000.0
            LayerProfileSummary(
                layerIndex = lidx,
                label = KernelClassifier.layerLabel(lidx, numLayers, layerInfos),
                kind = KernelClassifier.layerKind(lidx, numLayers, layerInfos),
                totalMs = ms,
                sharePct = if (gpuKernelTimeMs > 0.0) ms * 100.0 / gpuKernelTimeMs else 0.0,
                launchCount = ks.size,
                startUs = ks.minOf { it.startUs },
                endUs = ks.maxOf { it.endUs },
                bySubsystem = ks.groupBy { it.subsystem }.mapValues { (_, v) -> v.sumOf { it.durationUs } / 1000.0 },
                launches = ks,
            )
        }

        val kernels = launches.groupBy { Triple(it.shortName, it.subsystem, it.origin) }.map { (key, list) ->
            val durs = list.map { it.durationUs }.sorted()
            val totalMs = durs.sum() / 1000.0
            val rep = list.maxByOrNull { it.durationUs } ?: list.first()
            val b = list.sumOf { it.estimatedBytes }
            val f = list.sumOf { it.estimatedFlops }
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
                sampleGrid = "1×1×1",
                sampleBlock = "1×1×1",
                registersPerThread = list.maxOf { it.registersPerThread },
                sharedMemoryBytes = list.maxOf { it.sharedMemoryBytes },
                totalBytes = b,
                totalFlops = f,
                impliedBandwidthGbs = if (b > 0L && totalMs > 0.0) b / (totalMs * 1e6) else null,
                impliedTflops = if (f > 0L && totalMs > 0.0) f / (totalMs * 1e9) else null,
                sampleWeights = emptyList(),
                sublayers = list.map { it.sublayer }.distinct().take(4),
                layerCount = list.mapNotNull { it.layerIndex }.filter { it >= 0 }.distinct().size,
            )
        }.sortedByDescending { it.totalMs }

        val id = input.label.lowercase().replace(Regex("[^a-z0-9]+"), "-").trim('-').ifEmpty { "trace" }
        return ProfileRun(
            id = id,
            label = input.label,
            sourceFile = input.sqlitePath.fileName.toString(),
            entryId = null,
            workloadType = workload,
            tokensProcessed = input.tokensProcessed,
            throughputTokPerSec = throughput,
            hardwareName = detectedHardware ?: accel.label,
            accelerator = accel,
            executionIndex = 0,
            totalExecutions = 1,
            gpuKernelTimeMs = gpuKernelTimeMs,
            deviceSpanMs = deviceSpanMs,
            idleGapMs = idleGapMs,
            gpuBusyPct = busyPct,
            memcpyTimeMs = 0.0,
            hostGapMs = null,
            launchCount = launches.size,
            distinctGraphIds = 1,
            graphCapturedPct = 100.0,
            peakRegistersPerThread = launches.maxOfOrNull { it.registersPerThread } ?: 0,
            maxSharedMemoryBytes = launches.maxOfOrNull { it.sharedMemoryBytes } ?: 0,
            estimatedTotalBytes = totalBytes,
            estimatedTotalFlops = totalFlops,
            impliedBandwidthGbs = if (totalBytes > 0L && gpuKernelTimeMs > 0.0) totalBytes / (gpuKernelTimeMs * 1e6) else null,
            impliedTflops = if (totalFlops > 0L && gpuKernelTimeMs > 0.0) totalFlops / (gpuKernelTimeMs * 1e9) else null,
            hasXlaDump = false,
            hloModuleName = null,
            bySubsystem = bySubsystem,
            byOrigin = byOrigin,
            layers = layers,
            kernels = kernels,
            timeline = launches,
        )
    }

    private data class TraceEvent(
        val name: String,
        val cat: String,
        val tsUs: Double,
        val durUs: Double,
        val pid: String,
        val tid: Int,
        val args: JsonObject?,
    )

    private fun detectAccelerator(procNames: Collection<String>, events: List<TraceEvent>): AcceleratorKind {
        val hay = (procNames.joinToString(" ") + " " + events.take(40).joinToString(" ") { it.name + " " + it.cat }).lowercase()
        return when {
            "tpu" in hay || "pallas" in hay || "mosaic" in hay || "mxu" in hay || "vmem" in hay || "xprof" in hay -> AcceleratorKind.TPU
            "metal" in hay || "mps" in hay || "apple" in hay -> AcceleratorKind.METAL
            "rocm" in hay || "hip" in hay || "mi300" in hay -> AcceleratorKind.ROCM
            "cuda" in hay || "cublas" in hay || "nvjet" in hay -> AcceleratorKind.CUDA
            else -> AcceleratorKind.GENERIC
        }
    }

    private fun classifyTraceEvent(ev: TraceEvent, accel: AcceleratorKind): KernelClassifier.KernelClassification {
        val low = ev.name.lowercase()
        // TPU / XProf / Pallas / Mosaic / Metal / collective patterns
        return when {
            "all-reduce" in low || "all_reduce" in low || "all-gather" in low || "reduce-scatter" in low ||
                "all-to-all" in low || "collective" in low || "nccl" in low || "ici" in low ->
                KernelClassifier.KernelClassification(Subsystem.OTHER, KernelOrigin.RUNTIME_OTHER, "Collective / Interconnect", null)
            "pallas" in low || "mosaic" in low || "flash_attention" in low || "splash_attention" in low -> {
                val sub = when {
                    "attn" in low || "attention" in low -> Subsystem.ATTENTION
                    "moe" in low || "gmm" in low || "megablox" in low -> Subsystem.MOE
                    "gdn" in low || "delta" in low -> Subsystem.GDN
                    else -> Subsystem.OTHER
                }
                KernelClassifier.KernelClassification(sub, KernelOrigin.TLALOC_CUDA, "Custom ${accel.label} Kernel", null)
            }
            "moe" in low || "gmm" in low || "expert" in low ->
                KernelClassifier.KernelClassification(Subsystem.MOE, KernelOrigin.CUBLAS_GEMM, "MoE / Grouped GEMM", null)
            "attention" in low || "sdpa" in low || "paged_attn" in low ->
                KernelClassifier.KernelClassification(Subsystem.ATTENTION, KernelOrigin.TLALOC_CUDA, "Attention", null)
            "gdn" in low || "gated_delta" in low || "linear_attn" in low ->
                KernelClassifier.KernelClassification(Subsystem.GDN, KernelOrigin.TLALOC_CUDA, "Gated DeltaNet", null)
            "dot" in low || "matmul" in low || "gemm" in low || "mxu" in low ->
                KernelClassifier.KernelClassification(Subsystem.DENSE_GEMM, KernelOrigin.CUBLAS_GEMM, "${accel.unitNoun} Matmul / MXU", null)
            "fusion" in low || "reduce" in low || "transpose" in low || "copy" in low || "convert" in low ->
                KernelClassifier.KernelClassification(Subsystem.XLA_GLUE, KernelOrigin.XLA_FUSION, "XLA Fusion / VPU", null)
            else -> KernelClassifier.classifyCudaKernel(ev.name, ev.name)
        }
    }

    private fun jsonScalarStr(v: Any?): String? = when (v) {
        is JsonString -> v.value
        is JsonNumber -> if (v.value == kotlin.math.floor(v.value)) v.value.toLong().toString() else v.value.toString()
        else -> null
    }
}
