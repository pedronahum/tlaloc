package io.tlaloc.ir.inference

import io.tlaloc.core.io.SafetensorsIndex
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.abs
import kotlin.math.pow
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The MXFP4 unpack against the REAL NemoChonk checkpoint (skipped without it):
 * an expert's packed w1 + ue8m0 scales dequantize to finite values bounded by
 * 6·2^(max scale), match an independent per-element reference exactly, and
 * convert to NVFP4 of the right sizes. The format itself is the fork's
 * (mxfp4_utils.dequantize_mxfp4_e8m0: even element low nibble, 2^(b-127) per 32).
 */
class Mxfp4CheckpointTest {

    private fun checkpointDir(): Path? {
        val override = System.getProperty("nemochonk.checkpoint")
        val candidates = listOfNotNull(
            override?.let { Path.of(it) },
            Path.of(System.getProperty("user.home"), ".cache", "tlaloc-checkpoints", "nemochonk"),
        )
        return candidates.firstOrNull { Files.isRegularFile(it.resolve("consolidated.safetensors.index.json")) }
    }

    @Test
    fun aRealExpertDequantizesAndConverts() {
        val dir = checkpointDir()
        assumeTrue(dir != null, "no NemoChonk checkpoint (~/.cache/tlaloc-checkpoints/nemochonk)")
        dir!!
        val name = "layers.7.experts.0.w1.weight"
        val scaleName = name.removeSuffix(".weight") + ".weight_scale"
        val (packed, scales, dims) = SafetensorsIndex.open(dir.resolve("consolidated.safetensors.index.json")).use { idx ->
            val w = idx.load(name)
            val s = idx.load(scaleName)
            Triple(w.bytes(), s.bytes(), w.dims)
        }
        val rows = dims[0]
        val cols = dims[1] * 2 // packed two per byte
        assertEquals(4096, rows)
        assertEquals(768, cols)
        val w = Mxfp4.dequantize(packed, scales, rows, cols)

        // An independent per-element reference (hardcoded e2m1 table, pow scales).
        val e2m1 = floatArrayOf(0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f, -0f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f)
        var maxScale = 0.0
        for (b in scales) maxScale = maxOf(maxScale, 2.0.pow((b.toInt() and 0xFF) - 127))
        var nonZero = 0
        for (r in 0 until rows) for (c in 0 until cols) {
            val byte = packed[r * (cols / 2) + c / 2].toInt() and 0xFF
            val code = if (c % 2 == 0) byte and 0xF else byte ushr 4
            val s = 2.0.pow((scales[r * (cols / 32) + c / 32].toInt() and 0xFF) - 127)
            val want = (e2m1[code] * s).toFloat()
            assertEquals(want, w[r * cols + c], "($r,$c)")
            assertTrue(w[r * cols + c].isFinite(), "($r,$c) finite")
            assertTrue(abs(w[r * cols + c]) <= 6.0 * maxScale, "($r,$c) bounded")
            if (w[r * cols + c] != 0f) nonZero++
        }
        assertTrue(nonZero > rows * cols / 2, "the expert is mostly non-zero")

        val q = Mxfp4.toNvfp4(packed, scales, rows, cols)
        assertEquals(rows * cols / 2, q.codes.size)
        assertEquals(rows * cols / 16, q.scales.size)
        assertTrue(q.scale2 > 0f && q.scale2.isFinite())
    }
}
