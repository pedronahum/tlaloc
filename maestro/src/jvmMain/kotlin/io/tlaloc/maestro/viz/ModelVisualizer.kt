package io.tlaloc.maestro.viz

import java.nio.file.Files
import java.nio.file.Path
import java.time.Instant

/**
 * High-level Kotlin entry point for building Tlaloc model kernel visualizations from a serving
 * artifact (`tlaloc-serving.json` + MLIR bodies in `bodies/`), Nsight Systems `.sqlite` captures, and
 * optional XLA HLO dumps.
 */
object ModelVisualizer {

    fun buildBundle(
        artifactPath: Path? = null,
        profiles: List<NsysProfileReader.ProfileInput> = emptyList(),
        title: String? = null,
        peakBandwidthGbs: Double = 273.0,
    ): VisualizationBundle {
        require(artifactPath != null || profiles.isNotEmpty()) {
            "ModelVisualizer: provide at least an artifactPath or one Nsight .sqlite profile"
        }
        val analyzed = artifactPath?.let { ArtifactAnalyzer.analyze(it) }
        val runs = profiles.map { p ->
            ProfileReaderRegistry.readerFor(p.sqlitePath).read(
                input = p,
                manifest = analyzed?.manifest,
                arch = analyzed?.architecture,
            )
        }
        val resolvedTitle = title
            ?: analyzed?.architecture?.modelName?.let { "$it — Kernel Breakdown" }
            ?: runs.firstOrNull()?.label
            ?: "Tlaloc Model Kernel Visualizer"
        val hw = runs.firstNotNullOfOrNull { it.hardwareName }
        return VisualizationBundle(
            title = resolvedTitle,
            generatedAtIso = Instant.now().toString(),
            hardwareName = hw,
            peakBandwidthGbs = peakBandwidthGbs,
            artifact = analyzed?.architecture,
            entries = analyzed?.entries.orEmpty(),
            profiles = runs,
        )
    }

    fun writeHtml(bundle: VisualizationBundle, outPath: Path): Path {
        outPath.parent?.let { Files.createDirectories(it) }
        Files.writeString(outPath, KernelVizHtmlRenderer.render(bundle))
        return outPath
    }

    fun writeJson(bundle: VisualizationBundle, outPath: Path): Path {
        outPath.parent?.let { Files.createDirectories(it) }
        Files.writeString(outPath, bundle.toJson())
        return outPath
    }

    /** Formats a concise terminal summary of the bundle for CLI stdout. */
    fun formatTextSummary(bundle: VisualizationBundle): String = buildString {
        appendLine("=== ${bundle.title} ===")
        bundle.artifact?.let { a ->
            val lin = a.linearLayers.size
            val attn = a.numLayers - lin
            appendLine(
                "Model: ${a.modelName} | ${a.numLayers} layers ($lin GDN + $attn Attn) | " +
                    "weights %.2f GiB (%d tensors) | %d entries".format(
                        a.totalWeightBytes / 1073741824.0, a.totalWeightTensors, bundle.entries.size,
                    ),
            )
        }
        for (p in bundle.profiles) {
            appendLine()
            append(
                "Profile [${p.label}]: %.2f ms kernels / %.2f ms span (%.1f%% busy) | %d launches | %d CUDA graph(s)"
                    .format(p.gpuKernelTimeMs, p.deviceSpanMs, p.gpuBusyPct, p.launchCount, p.distinctGraphIds),
            )
            p.throughputTokPerSec?.let { append(" | %.0f tok/s".format(it)) }
            appendLine()
            appendLine("  Subsystems:")
            for (s in p.bySubsystem.take(8)) {
                appendLine(
                    "    %-26s %7.2f ms (%5.1f%%)  x%-4d".format(
                        s.subsystem.label, s.totalMs, s.sharePct, s.launches,
                    ),
                )
            }
            appendLine("  Top kernels:")
            for (k in p.kernels.take(8)) {
                appendLine(
                    "    %-42s %7.2f ms (%5.1f%%)  x%-4d  mean %7.1f us  regs=%-3d  [%s]".format(
                        k.shortName.take(42), k.totalMs, k.sharePct, k.count, k.meanUs, k.registersPerThread,
                        k.origin.id,
                    ),
                )
            }
        }
    }
}
