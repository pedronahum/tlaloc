package io.tlaloc.maestro.viz

/**
 * High-level model subsystem a kernel, StableHLO op, or weight tensor belongs to.
 * Colors are chosen to stay distinct in both dark and light UI themes.
 */
enum class Subsystem(
    val id: String,
    val label: String,
    val color: String,
    val shortLabel: String,
) {
    MOE("moe", "MoE (NVFP4 Experts)", "#f97316", "MoE"),
    ATTENTION("attention", "Attention (Sparse / Paged)", "#38bdf8", "Attn"),
    GDN("gdn", "GDN (Gated DeltaNet)", "#a855f7", "GDN"),
    INDEXER("indexer", "Indexer (Top-K)", "#06b6d4", "Idx"),
    GATED_RESIDUAL("hc", "Gated Residual (HC)", "#eab308", "HC"),
    DENSE_GEMM("gemm", "Dense GEMM (FP8 / BF16)", "#3b82f6", "GEMM"),
    PLE("ple", "PLE (N-Gram Memory)", "#ec4899", "PLE"),
    HEAD_EMBED("head", "Embed / LM Head / Sample", "#10b981", "Head"),
    DRAFT("draft", "Speculative Draft (DFlash2 / MTP)", "#14b8a6", "Draft"),
    XLA_GLUE("glue", "XLA Elementwise / Glue", "#94a3b8", "Glue"),
    OTHER("other", "Other / Runtime", "#64748b", "Other"),
}

/** Target hardware accelerator family for a profiled execution. */
enum class AcceleratorKind(
    val id: String,
    val label: String,
    val unitNoun: String,
    val graphNoun: String,
    val laneNoun: String,
    val resourceColLabel: String,
    val memoryColLabel: String,
) {
    CUDA("cuda", "NVIDIA CUDA", "GPU", "CUDA graph(s)", "CUDA Stream", "Regs", "Smem"),
    TPU("tpu", "Google TPU", "TPU", "XLA program(s)", "TPU Core / Plane", "MXU / Regs", "VMEM"),
    METAL("metal", "Apple Metal", "GPU", "Cmd buffer(s)", "Metal Queue", "SIMD", "TG Mem"),
    ROCM("rocm", "AMD ROCm", "GPU", "HIP graph(s)", "HIP Stream", "VGPRs", "LDS"),
    CPU("cpu", "CPU / Host", "CPU", "Graph(s)", "Thread", "Threads", "Stack"),
    GENERIC("generic", "Accelerator", "Device", "Graph(s)", "Lane", "Res", "Scratch"),
}

/** Where a kernel / device op implementation originates (accelerator-agnostic). */
enum class KernelOrigin(
    val id: String,
    val label: String,
    val color: String,
) {
    TLALOC_CUDA("tlaloc", "Tlaloc Custom Kernel", "#22c55e"),
    CUBLAS_GEMM("cublas", "Vendor GEMM / MXU", "#3b82f6"),
    XLA_FUSION("xla", "XLA / Compiler Fusion", "#f59e0b"),
    RUNTIME_OTHER("other", "Collective / Runtime", "#94a3b8"),
}

data class LayerInfo(
    val index: Int,
    val label: String,
    val kind: String, // e.g. "GDN", "GDN + PLE", "Sparse Attn", "Sliding Attn", "Full Attn"
    val hasLinearState: Boolean = false,
    val hasSparseIndex: Boolean = false,
    val hasPle: Boolean = false,
    val hasSlidingWindow: Boolean = false,
    val hasMoe: Boolean = false,
    val hasGatedResidual: Boolean = false,
)

data class WeightGroupSummary(
    val subsystem: Subsystem,
    val tensorCount: Int,
    val totalBytes: Long,
    val sharePct: Double,
    val dtypes: Map<String, Long>,
    val sampleTensors: List<String>,
)

data class ModelArchitectureSummary(
    val modelName: String,
    val modelHash: String,
    val schemaVersion: String,
    val numLayers: Int,
    val hiddenSize: Int,
    val numHeads: Int,
    val numKvHeads: Int,
    val headDim: Int,
    val vocabSize: Int,
    val kvDtype: String,
    val stateDtype: String?,
    val numBlocks: Int,
    val blockSize: Int,
    val mtpDraftTokens: Int,
    val totalWeightBytes: Long,
    val totalWeightTensors: Int,
    val linearLayers: List<Int>,
    val slidingLayers: List<Int>,
    val layers: List<LayerInfo>,
    val weightGroups: List<WeightGroupSummary>,
)

data class StaticOpSummary(
    val name: String,
    val kind: String, // "custom_call" | "dot_general" | "other"
    val subsystem: Subsystem,
    val origin: KernelOrigin,
    val layerIndex: Int?,
    val sublayer: String,
    val shapes: String,
    val weights: List<String>,
    val estimatedFlops: Long,
    val estimatedBytes: Long,
    val sourceHint: String?,
)

data class EntryStaticSummary(
    val entryId: String,
    val kind: String, // "prefill" | "decode"
    val batch: Int,
    val context: Int,
    val tokensPerSeq: Int,
    val drafts: Int,
    val totalOps: Int,
    val customCallCounts: Map<String, Int>,
    val dotGeneralCount: Int,
    val estimatedTotalFlops: Long,
    val estimatedWeightReadBytes: Long,
    val opsByLayer: Map<Int, List<StaticOpSummary>>,
    val staticOpBreakdown: Map<Subsystem, Int>,
)

data class KernelLaunch(
    val index: Int,
    val startUs: Double,
    val endUs: Double,
    val durationUs: Double,
    val shortName: String,
    val demangledName: String,
    val subsystem: Subsystem,
    val origin: KernelOrigin,
    val layerIndex: Int?, // -1 = Embed, 0..L-1 = Layer, L = LM Head, L+1 = Draft, null = Unassigned
    val sublayer: String,
    val sourceHint: String?,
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
    val hloInstruction: String? = null,
    val weights: List<String> = emptyList(),
    val estimatedBytes: Long = 0L,
    val estimatedFlops: Long = 0L,
    val extraMetrics: Map<String, String> = emptyMap(),
)

data class KernelAggregate(
    val shortName: String,
    val demangledName: String,
    val subsystem: Subsystem,
    val origin: KernelOrigin,
    val sourceHint: String?,
    val count: Int,
    val totalMs: Double,
    val sharePct: Double,
    val meanUs: Double,
    val medianUs: Double,
    val minUs: Double,
    val maxUs: Double,
    val p95Us: Double,
    val sampleGrid: String,
    val sampleBlock: String,
    val registersPerThread: Int,
    val sharedMemoryBytes: Int,
    val totalBytes: Long,
    val totalFlops: Long,
    val impliedBandwidthGbs: Double?,
    val impliedTflops: Double?,
    val sampleWeights: List<String>,
    val sublayers: List<String>,
    val layerCount: Int,
)

data class SubsystemStats(
    val subsystem: Subsystem,
    val totalMs: Double,
    val sharePct: Double,
    val launches: Int,
    val totalBytes: Long,
    val totalFlops: Long,
    val impliedBandwidthGbs: Double?,
    val impliedTflops: Double?,
)

data class OriginStats(
    val origin: KernelOrigin,
    val totalMs: Double,
    val sharePct: Double,
    val launches: Int,
)

data class LayerProfileSummary(
    val layerIndex: Int, // -1 = Embed, 0..N-1 = Layer, N = LM Head, N+1 = Draft, -2 = Other/Global
    val label: String,
    val kind: String,
    val totalMs: Double,
    val sharePct: Double,
    val launchCount: Int,
    val startUs: Double,
    val endUs: Double,
    val bySubsystem: Map<Subsystem, Double>,
    val launches: List<KernelLaunch>,
)

data class ProfileRun(
    val id: String,
    val label: String,
    val sourceFile: String,
    val entryId: String?,
    val workloadType: String, // "prefill" | "decode" | "custom"
    val tokensProcessed: Int?,
    val throughputTokPerSec: Double?,
    val hardwareName: String?,
    val accelerator: AcceleratorKind = AcceleratorKind.CUDA,
    val executionIndex: Int,
    val totalExecutions: Int,
    val gpuKernelTimeMs: Double,
    val deviceSpanMs: Double,
    val idleGapMs: Double,
    val gpuBusyPct: Double,
    val memcpyTimeMs: Double,
    val hostGapMs: Double?,
    val launchCount: Int,
    val distinctGraphIds: Int,
    val graphCapturedPct: Double,
    val peakRegistersPerThread: Int,
    val maxSharedMemoryBytes: Int,
    val estimatedTotalBytes: Long,
    val estimatedTotalFlops: Long,
    val impliedBandwidthGbs: Double?,
    val impliedTflops: Double?,
    val hasXlaDump: Boolean,
    val hloModuleName: String?,
    val bySubsystem: List<SubsystemStats>,
    val byOrigin: List<OriginStats>,
    val layers: List<LayerProfileSummary>,
    val kernels: List<KernelAggregate>,
    val timeline: List<KernelLaunch>,
)

data class VisualizationBundle(
    val title: String,
    val generatedAtIso: String,
    val hardwareName: String?,
    val peakBandwidthGbs: Double,
    val artifact: ModelArchitectureSummary?,
    val entries: List<EntryStaticSummary>,
    val profiles: List<ProfileRun>,
) {
    fun toJson(): String = VizJsonWriter().apply { writeBundle(this@VisualizationBundle) }.toString()
}

/**
 * Compact, deterministic, zero-dependency JSON serializer for [VisualizationBundle].
 * Produces clean JSON safe for embedding inside an HTML `<script type="application/json">` tag
 * (escapes `</` as `<\/` so script tags can never be prematurely closed).
 */
internal class VizJsonWriter {
    private val sb = StringBuilder(65_536)

    override fun toString(): String = sb.toString()

    private fun str(s: String?) {
        if (s == null) {
            sb.append("null")
            return
        }
        sb.append('"')
        for (i in 0 until s.length) {
            when (val c = s[i]) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                '<' -> sb.append("\\u003c")
                '>' -> sb.append("\\u003e")
                '&' -> sb.append("\\u0026")
                else -> if (c.code < 0x20) {
                    sb.append("\\u").append(c.code.toString(16).padStart(4, '0'))
                } else {
                    sb.append(c)
                }
            }
        }
        sb.append('"')
    }

    private fun num(v: Double?) {
        if (v == null || !v.isFinite()) {
            sb.append("null")
        } else {
            val r = kotlin.math.round(v * 1000.0) / 1000.0
            if (r == kotlin.math.floor(r) && kotlin.math.abs(r) < 1e12) {
                sb.append(r.toLong())
            } else {
                sb.append(r)
            }
        }
    }

    private fun num(v: Long?) {
        if (v == null) sb.append("null") else sb.append(v)
    }

    private fun num(v: Int?) {
        if (v == null) sb.append("null") else sb.append(v)
    }

    private fun bool(v: Boolean) {
        sb.append(if (v) "true" else "false")
    }

    private inline fun obj(block: () -> Unit) {
        sb.append('{')
        block()
        sb.append('}')
    }

    private inline fun <T> arr(items: Iterable<T>, write: (T) -> Unit) {
        sb.append('[')
        var first = true
        for (item in items) {
            if (!first) sb.append(',')
            first = false
            write(item)
        }
        sb.append(']')
    }

    private fun field(name: String, first: Boolean = false) {
        if (!first) sb.append(',')
        str(name)
        sb.append(':')
    }

    fun writeBundle(b: VisualizationBundle) = obj {
        field("title", first = true); str(b.title)
        field("generatedAtIso"); str(b.generatedAtIso)
        field("hardwareName"); str(b.hardwareName)
        field("peakBandwidthGbs"); num(b.peakBandwidthGbs)
        field("subsystems"); arr(Subsystem.entries) { s ->
            obj {
                field("id", first = true); str(s.id)
                field("label"); str(s.label)
                field("shortLabel"); str(s.shortLabel)
                field("color"); str(s.color)
            }
        }
        field("origins"); arr(KernelOrigin.entries) { o ->
            obj {
                field("id", first = true); str(o.id)
                field("label"); str(o.label)
                field("color"); str(o.color)
            }
        }
        field("accelerators"); arr(AcceleratorKind.entries) { a ->
            obj {
                field("id", first = true); str(a.id)
                field("label"); str(a.label)
                field("unitNoun"); str(a.unitNoun)
                field("graphNoun"); str(a.graphNoun)
                field("laneNoun"); str(a.laneNoun)
                field("resourceColLabel"); str(a.resourceColLabel)
                field("memoryColLabel"); str(a.memoryColLabel)
            }
        }
        field("artifact")
        if (b.artifact == null) sb.append("null") else writeArtifact(b.artifact)
        field("entries"); arr(b.entries) { writeEntry(it) }
        field("profiles"); arr(b.profiles) { writeProfile(it) }
    }

    private fun writeArtifact(a: ModelArchitectureSummary) = obj {
        field("modelName", first = true); str(a.modelName)
        field("modelHash"); str(a.modelHash)
        field("schemaVersion"); str(a.schemaVersion)
        field("numLayers"); num(a.numLayers)
        field("hiddenSize"); num(a.hiddenSize)
        field("numHeads"); num(a.numHeads)
        field("numKvHeads"); num(a.numKvHeads)
        field("headDim"); num(a.headDim)
        field("vocabSize"); num(a.vocabSize)
        field("kvDtype"); str(a.kvDtype)
        field("stateDtype"); str(a.stateDtype)
        field("numBlocks"); num(a.numBlocks)
        field("blockSize"); num(a.blockSize)
        field("mtpDraftTokens"); num(a.mtpDraftTokens)
        field("totalWeightBytes"); num(a.totalWeightBytes)
        field("totalWeightTensors"); num(a.totalWeightTensors)
        field("linearLayers"); arr(a.linearLayers) { num(it) }
        field("slidingLayers"); arr(a.slidingLayers) { num(it) }
        field("layers"); arr(a.layers) { l ->
            obj {
                field("index", first = true); num(l.index)
                field("label"); str(l.label)
                field("kind"); str(l.kind)
                field("hasLinearState"); bool(l.hasLinearState)
                field("hasSparseIndex"); bool(l.hasSparseIndex)
                field("hasPle"); bool(l.hasPle)
                field("hasSlidingWindow"); bool(l.hasSlidingWindow)
                field("hasMoe"); bool(l.hasMoe)
                field("hasGatedResidual"); bool(l.hasGatedResidual)
            }
        }
        field("weightGroups"); arr(a.weightGroups) { g ->
            obj {
                field("subsystem", first = true); str(g.subsystem.id)
                field("tensorCount"); num(g.tensorCount)
                field("totalBytes"); num(g.totalBytes)
                field("sharePct"); num(g.sharePct)
                field("dtypes"); obj {
                    var f = true
                    for ((k, v) in g.dtypes) {
                        field(k, first = f); f = false; num(v)
                    }
                }
                field("sampleTensors"); arr(g.sampleTensors) { str(it) }
            }
        }
    }

    private fun writeEntry(e: EntryStaticSummary) = obj {
        field("entryId", first = true); str(e.entryId)
        field("kind"); str(e.kind)
        field("batch"); num(e.batch)
        field("context"); num(e.context)
        field("tokensPerSeq"); num(e.tokensPerSeq)
        field("drafts"); num(e.drafts)
        field("totalOps"); num(e.totalOps)
        field("dotGeneralCount"); num(e.dotGeneralCount)
        field("estimatedTotalFlops"); num(e.estimatedTotalFlops)
        field("estimatedWeightReadBytes"); num(e.estimatedWeightReadBytes)
        field("customCallCounts"); obj {
            var f = true
            for ((k, v) in e.customCallCounts) {
                field(k, first = f); f = false; num(v)
            }
        }
        field("staticOpBreakdown"); obj {
            var f = true
            for ((k, v) in e.staticOpBreakdown) {
                field(k.id, first = f); f = false; num(v)
            }
        }
        field("opsByLayer"); obj {
            var f = true
            for ((layerIdx, ops) in e.opsByLayer.entries.sortedBy { it.key }) {
                field(layerIdx.toString(), first = f); f = false
                arr(ops) { op ->
                    obj {
                        field("name", first = true); str(op.name)
                        field("kind"); str(op.kind)
                        field("subsystem"); str(op.subsystem.id)
                        field("origin"); str(op.origin.id)
                        field("layerIndex"); num(op.layerIndex)
                        field("sublayer"); str(op.sublayer)
                        field("shapes"); str(op.shapes)
                        field("weights"); arr(op.weights) { str(it) }
                        field("estimatedFlops"); num(op.estimatedFlops)
                        field("estimatedBytes"); num(op.estimatedBytes)
                        field("sourceHint"); str(op.sourceHint)
                    }
                }
            }
        }
    }

    private fun writeProfile(p: ProfileRun) = obj {
        field("id", first = true); str(p.id)
        field("label"); str(p.label)
        field("sourceFile"); str(p.sourceFile)
        field("entryId"); str(p.entryId)
        field("workloadType"); str(p.workloadType)
        field("tokensProcessed"); num(p.tokensProcessed)
        field("throughputTokPerSec"); num(p.throughputTokPerSec)
        field("hardwareName"); str(p.hardwareName)
        field("accelerator"); str(p.accelerator.id)
        field("executionIndex"); num(p.executionIndex)
        field("totalExecutions"); num(p.totalExecutions)
        field("gpuKernelTimeMs"); num(p.gpuKernelTimeMs)
        field("deviceSpanMs"); num(p.deviceSpanMs)
        field("idleGapMs"); num(p.idleGapMs)
        field("gpuBusyPct"); num(p.gpuBusyPct)
        field("memcpyTimeMs"); num(p.memcpyTimeMs)
        field("hostGapMs"); num(p.hostGapMs)
        field("launchCount"); num(p.launchCount)
        field("distinctGraphIds"); num(p.distinctGraphIds)
        field("graphCapturedPct"); num(p.graphCapturedPct)
        field("peakRegistersPerThread"); num(p.peakRegistersPerThread)
        field("maxSharedMemoryBytes"); num(p.maxSharedMemoryBytes)
        field("estimatedTotalBytes"); num(p.estimatedTotalBytes)
        field("estimatedTotalFlops"); num(p.estimatedTotalFlops)
        field("impliedBandwidthGbs"); num(p.impliedBandwidthGbs)
        field("impliedTflops"); num(p.impliedTflops)
        field("hasXlaDump"); bool(p.hasXlaDump)
        field("hloModuleName"); str(p.hloModuleName)
        field("bySubsystem"); arr(p.bySubsystem) { s ->
            obj {
                field("subsystem", first = true); str(s.subsystem.id)
                field("totalMs"); num(s.totalMs)
                field("sharePct"); num(s.sharePct)
                field("launches"); num(s.launches)
                field("totalBytes"); num(s.totalBytes)
                field("totalFlops"); num(s.totalFlops)
                field("impliedBandwidthGbs"); num(s.impliedBandwidthGbs)
                field("impliedTflops"); num(s.impliedTflops)
            }
        }
        field("byOrigin"); arr(p.byOrigin) { o ->
            obj {
                field("origin", first = true); str(o.origin.id)
                field("totalMs"); num(o.totalMs)
                field("sharePct"); num(o.sharePct)
                field("launches"); num(o.launches)
            }
        }
        field("layers"); arr(p.layers) { l ->
            obj {
                field("layerIndex", first = true); num(l.layerIndex)
                field("label"); str(l.label)
                field("kind"); str(l.kind)
                field("totalMs"); num(l.totalMs)
                field("sharePct"); num(l.sharePct)
                field("launchCount"); num(l.launchCount)
                field("startUs"); num(l.startUs)
                field("endUs"); num(l.endUs)
                field("bySubsystem"); obj {
                    var f = true
                    for ((sub, ms) in l.bySubsystem) {
                        field(sub.id, first = f); f = false; num(ms)
                    }
                }
                field("launchIndices"); arr(l.launches) { num(it.index) }
            }
        }
        field("kernels"); arr(p.kernels) { k ->
            obj {
                field("shortName", first = true); str(k.shortName)
                field("demangledName"); str(k.demangledName)
                field("subsystem"); str(k.subsystem.id)
                field("origin"); str(k.origin.id)
                field("sourceHint"); str(k.sourceHint)
                field("count"); num(k.count)
                field("totalMs"); num(k.totalMs)
                field("sharePct"); num(k.sharePct)
                field("meanUs"); num(k.meanUs)
                field("medianUs"); num(k.medianUs)
                field("minUs"); num(k.minUs)
                field("maxUs"); num(k.maxUs)
                field("p95Us"); num(k.p95Us)
                field("sampleGrid"); str(k.sampleGrid)
                field("sampleBlock"); str(k.sampleBlock)
                field("registersPerThread"); num(k.registersPerThread)
                field("sharedMemoryBytes"); num(k.sharedMemoryBytes)
                field("totalBytes"); num(k.totalBytes)
                field("totalFlops"); num(k.totalFlops)
                field("impliedBandwidthGbs"); num(k.impliedBandwidthGbs)
                field("impliedTflops"); num(k.impliedTflops)
                field("sampleWeights"); arr(k.sampleWeights) { str(it) }
                field("sublayers"); arr(k.sublayers) { str(it) }
                field("layerCount"); num(k.layerCount)
            }
        }
        // Compact timeline payload (demangledName is looked up from kernels[] by shortName to cut size ~4x).
        field("timeline"); arr(p.timeline) { t ->
            obj {
                field("i", first = true); num(t.index)
                field("s"); num(t.startUs)
                field("e"); num(t.endUs)
                field("d"); num(t.durationUs)
                field("n"); str(t.shortName)
                field("sub"); str(t.subsystem.id)
                field("org"); str(t.origin.id)
                field("l"); num(t.layerIndex)
                field("sl"); str(t.sublayer)
                if (t.sourceHint != null) { field("src"); str(t.sourceHint) }
                field("g"); str("${t.gridX}x${t.gridY}x${t.gridZ}")
                field("b"); str("${t.blockX}x${t.blockY}x${t.blockZ}")
                field("r"); num(t.registersPerThread)
                field("sm"); num(t.sharedMemoryBytes)
                field("gid"); num(t.graphId)
                field("st"); num(t.streamId)
                if (t.hloInstruction != null) { field("hlo"); str(t.hloInstruction) }
                if (t.weights.isNotEmpty()) { field("w"); arr(t.weights) { str(it) } }
                if (t.estimatedBytes > 0L) { field("by"); num(t.estimatedBytes) }
                if (t.estimatedFlops > 0L) { field("fl"); num(t.estimatedFlops) }
                if (t.extraMetrics.isNotEmpty()) {
                    field("xm"); obj {
                        var firstMetric = true
                        for ((mk, mv) in t.extraMetrics) {
                            field(mk, first = firstMetric); firstMetric = false; str(mv)
                        }
                    }
                }
            }
        }
    }
}
