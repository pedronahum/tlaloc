package io.tlaloc.maestro.serving

import com.sun.net.httpserver.HttpServer
import io.tlaloc.maestro.viz.ModelVisualizer
import io.tlaloc.maestro.viz.NsysProfileReader
import java.net.InetSocketAddress
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path

/**
 * `:maestro:visualizeModel` — native Kotlin CLI that breaks a Tlaloc serving artifact and/or
 * Nsight Systems `.sqlite` captures down into their GPU kernels, maps every kernel to its
 * model layer and subsystem, and writes a self-contained interactive HTML visualizer.
 *
 * Usage:
 * ```
 * ./gradlew :maestro:visualizeModel --args="\
 *   artifact=/path/to/artifact \
 *   profile=v17-prefill-4k:/path/prefill_p1_n1.sqlite@tokens=4096 \
 *   profile=v17-prefill-24k:/path/prefill_p24576_n1.sqlite@tokens=4096 \
 *   profile=v17-decode:/path/decode_p64_n4.sqlite \
 *   out=/path/to/report.html [json=/path/to/data.json] [title=...] [bandwidth=273] [serve=8765]"
 * ```
 *
 * Each `profile=` spec accepts:
 *   `<label>:<sqlite_path>[:<xla_dump_dir>][@tokens=<N>][@exec=<idx>][@type=prefill|decode]`
 */
fun main(args: Array<String>) {
    if (args.isEmpty() || args.any { it == "--help" || it == "-h" }) {
        printUsage()
        return
    }
    var artifactPath: Path? = null
    val profiles = mutableListOf<NsysProfileReader.ProfileInput>()
    var outPath: Path = Path.of("build/viz/model-kernels.html")
    var jsonPath: Path? = null
    var title: String? = null
    var bandwidth = 273.0
    var servePort: Int? = null
    var bindHost = "127.0.0.1"

    for (raw in args) {
        val eq = raw.indexOf('=')
        require(eq > 0) { "visualizeModel: expected key=value argument, got '$raw'" }
        val key = raw.substring(0, eq).trim()
        val value = raw.substring(eq + 1).trim()
        when (key) {
            "artifact" -> artifactPath = expandPath(value)
            "profile" -> profiles.add(parseProfileSpec(value))
            "out" -> outPath = expandPath(value)
            "json" -> jsonPath = expandPath(value)
            "title" -> title = value
            "bandwidth" -> bandwidth = value.toDouble()
            "serve" -> servePort = value.toInt()
            "bind" -> bindHost = value
            else -> throw IllegalArgumentException("visualizeModel: unknown option '$key'")
        }
    }

    val bundle = ModelVisualizer.buildBundle(
        artifactPath = artifactPath,
        profiles = profiles,
        title = title,
        peakBandwidthGbs = bandwidth,
    )
    val htmlFile = ModelVisualizer.writeHtml(bundle, outPath.toAbsolutePath())
    jsonPath?.let { ModelVisualizer.writeJson(bundle, it.toAbsolutePath()) }

    println(ModelVisualizer.formatTextSummary(bundle))
    println("Wrote interactive visualizer: ${htmlFile.toAbsolutePath()} (${Files.size(htmlFile) / 1024} KiB)")
    jsonPath?.let { println("Wrote JSON data: ${it.toAbsolutePath()}") }

    if (servePort != null) {
        val bytes = Files.readAllBytes(htmlFile)
        val server = HttpServer.create(InetSocketAddress(bindHost, servePort), 0)
        server.createContext("/") { ex ->
            ex.responseHeaders.add("Content-Type", "text/html; charset=utf-8")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/data.json") { ex ->
            val jb = bundle.toJson().toByteArray(StandardCharsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json; charset=utf-8")
            ex.sendResponseHeaders(200, jb.size.toLong())
            ex.responseBody.use { it.write(jb) }
        }
        server.start()
        println("Serving visualizer at http://$bindHost:$servePort/ (Ctrl+C to stop)")
        Thread.currentThread().join()
    }
}

private fun expandPath(raw: String): Path =
    if (raw.startsWith("~/")) Path.of(System.getProperty("user.home"), raw.removePrefix("~/")) else Path.of(raw)

private fun parseProfileSpec(spec: String): NsysProfileReader.ProfileInput {
    // Split optional @key=val modifiers from the right
    val parts = spec.split('@')
    val base = parts[0]
    var tokens: Int? = null
    var execIdx: Int? = null
    var workloadType: String? = null
    for (mod in parts.drop(1)) {
        val eq = mod.indexOf('=')
        require(eq > 0) { "profile modifier '$mod' must be key=value (in '$spec')" }
        val mk = mod.substring(0, eq)
        val mv = mod.substring(eq + 1)
        when (mk) {
            "tokens" -> tokens = mv.toInt()
            "exec" -> execIdx = mv.toInt()
            "type" -> workloadType = mv
            else -> throw IllegalArgumentException("unknown profile modifier '@$mk' in '$spec'")
        }
    }
    val segs = base.split(':')
    require(segs.size in 2..3) {
        "profile must be <label>:<sqlitePath>[:<xlaDumpDir>][@tokens=N][@exec=I][@type=prefill|decode], got '$spec'"
    }
    return NsysProfileReader.ProfileInput(
        label = segs[0],
        sqlitePath = expandPath(segs[1]),
        xlaDumpDir = segs.getOrNull(2)?.takeIf { it.isNotBlank() }?.let { expandPath(it) },
        tokensProcessed = tokens,
        executionIndex = execIdx,
        workloadType = workloadType,
    )
}

private fun printUsage() {
    println(
        """
        Tlaloc Model Kernel Visualizer (:maestro:visualizeModel)
        Usage:
          ./gradlew :maestro:visualizeModel --args="artifact=<dir> [profile=<spec> ...] [out=<file.html>] [json=<file.json>] [title=...] [bandwidth=273] [serve=<port>]"

        Profile spec:
          profile=<label>:<path.sqlite>[:<xla_dump_dir>][@tokens=<N>][@exec=<idx>][@type=prefill|decode]
        """.trimIndent(),
    )
}
