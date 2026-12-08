package io.tlaloc.maestro.viz

import java.nio.charset.StandardCharsets

/**
 * Renders a [VisualizationBundle] into a single, offline, self-contained HTML file with zero
 * external network/CDN dependencies.
 *
 * The HTML/CSS/JS shell lives in `io/tlaloc/maestro/viz/visualizer.html` on the JVM classpath;
 * [render] substitutes the page title and embeds the bundle JSON cleanly.
 */
object KernelVizHtmlRenderer {

    private const val RESOURCE_PATH = "/io/tlaloc/maestro/viz/visualizer.html"
    private const val DATA_PLACEHOLDER = "__TLALOC_VIZ_JSON_PAYLOAD__"
    private const val TITLE_PLACEHOLDER = "__TLALOC_VIZ_PAGE_TITLE__"

    private val template: String by lazy {
        val stream = KernelVizHtmlRenderer::class.java.getResourceAsStream(RESOURCE_PATH)
            ?: error("Missing visualizer HTML template resource: $RESOURCE_PATH")
        stream.use { it.readBytes().toString(StandardCharsets.UTF_8) }
    }

    fun render(bundle: VisualizationBundle): String {
        val json = bundle.toJson()
        val safeTitle = escapeHtml(bundle.title)
        return template
            .replace(TITLE_PLACEHOLDER, safeTitle)
            .replace(DATA_PLACEHOLDER, json)
    }

    private fun escapeHtml(s: String): String = buildString(s.length) {
        for (c in s) {
            when (c) {
                '&' -> append("&amp;")
                '<' -> append("&lt;")
                '>' -> append("&gt;")
                '"' -> append("&quot;")
                else -> append(c)
            }
        }
    }
}
