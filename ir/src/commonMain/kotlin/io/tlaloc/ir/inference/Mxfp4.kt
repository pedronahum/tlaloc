package io.tlaloc.ir.inference

import io.tlaloc.core.f4e2m1ToFloat

/**
 * NemoChonk's MXFP4 expert weights (OCP MX): two e2m1 codes per byte, the EVEN
 * element in the low nibble, and one ue8m0 scale per group of 32 along the last
 * axis (`weight [rows, cols/2]` u8, `weight_scale [rows, cols/32]` u8, the scale
 * `2^(b - 127)`, 0xFF = NaN). The fork's serving path converts these to NVFP4
 * (block-16 e4m3 scales + a tensor scale) for its fused experts; [toNvfp4] is
 * tlaloc's export-time conversion: dequantize to f32, then [Nvfp4Quantizer].
 */
object Mxfp4 {

    const val GROUP = 32

    /** The ue8m0 scale `2^(b - 127)`; 0xFF is NaN. */
    fun scale(b: Int): Float = when (b) {
        0xFF -> Float.NaN
        else -> Math.pow(2.0, (b - 127).toDouble()).toFloat()
    }

    /**
     * Dequantize `[rows, cols]` MXFP4 values: [packed] is `[rows, cols/2]` bytes
     * (even element low nibble), [scales] `[rows, cols/32]` ue8m0 bytes.
     */
    fun dequantize(packed: ByteArray, scales: ByteArray, rows: Int, cols: Int): FloatArray {
        require(cols % GROUP == 0) { "Mxfp4: $cols columns are not groups of $GROUP" }
        require(packed.size.toLong() == rows.toLong() * (cols / 2)) {
            "Mxfp4: ${packed.size} packed bytes for [$rows, $cols]"
        }
        require(scales.size.toLong() == rows.toLong() * (cols / GROUP)) {
            "Mxfp4: ${scales.size} scales for [$rows, $cols]"
        }
        val out = FloatArray(rows * cols)
        val groups = cols / GROUP
        for (r in 0 until rows) {
            for (g in 0 until groups) {
                val s = scale(scales[r * groups + g].toInt() and 0xFF)
                val base = r * cols + g * GROUP
                for (i in 0 until GROUP step 2) {
                    val byte = packed[(r * (cols / 2) + (g * GROUP + i) / 2)].toInt()
                    out[base + i] = f4e2m1ToFloat(byte and 0xF) * s
                    out[base + i + 1] = f4e2m1ToFloat(byte ushr 4) * s
                }
            }
        }
        return out
    }

    /** MXFP4 → NVFP4 (the export conversion): dequantize, then [Nvfp4Quantizer.quantize]. */
    fun toNvfp4(packed: ByteArray, scales: ByteArray, rows: Int, cols: Int): Nvfp4Quantizer.Quantized =
        Nvfp4Quantizer.quantize(dequantize(packed, scales, rows, cols), rows, cols)
}
