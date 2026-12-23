package io.tlaloc.ir.inference

import io.tlaloc.core.f4e2m1ToFloat
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * NemoChonk's MXFP4 expert weights: the OCP MX unpack (even element low nibble,
 * ue8m0 scale 2^(b-127) per group of 32) and the export conversion to NVFP4
 * (dequantize -> Nvfp4Quantizer). The real-checkpoint cross-check against an
 * independent dequantization is Mxfp4CheckpointTest.
 */
class Mxfp4Test {

    @Test
    fun theEvenElementIsTheLowNibbleAndTheScaleIsPer32() {
        // One row, 32 columns: byte 0x21 = low 1 (0.5), high 2 (1.0); scale b=128 -> 2.0.
        val packed = ByteArray(16) { 0x21.toByte() }
        val scales = byteArrayOf(128.toByte())
        val w = Mxfp4.dequantize(packed, scales, 1, 32)
        for (i in 0 until 32) {
            assertEquals(if (i % 2 == 0) 1.0f else 2.0f, w[i], "element $i")
        }
        // The next group's scale is independent: b=126 -> 0.5.
        val packed2 = ByteArray(32) { 0x21.toByte() }
        val scales2 = byteArrayOf(128.toByte(), 126.toByte())
        val w2 = Mxfp4.dequantize(packed2, scales2, 1, 64)
        assertEquals(1.0f, w2[0])
        assertEquals(0.25f, w2[32])
    }

    @Test
    fun theE2m1CodesAndTheUe8m0Bias() {
        assertEquals(1.0f, Mxfp4.scale(127))
        assertEquals(2.0f, Mxfp4.scale(128))
        assertEquals(0.5f, Mxfp4.scale(126))
        assertTrue(Mxfp4.scale(0xFF).isNaN())
        // The e2m1 table: sign in the high bit.
        assertEquals(0.0f, f4e2m1ToFloat(0))
        assertEquals(0.5f, f4e2m1ToFloat(1))
        assertEquals(6.0f, f4e2m1ToFloat(7))
        assertEquals(-6.0f, f4e2m1ToFloat(15))
        // A negative code: 0xF8 = low 8 (-0.0), high 15 (-6.0), scale 1.
        val w = Mxfp4.dequantize(byteArrayOf(0xF8.toByte()) + ByteArray(15), ByteArray(1) { 127.toByte() }, 1, 32)
        assertTrue(w[0] == 0f) // code 8 is -0.0
        assertEquals(-6.0f, w[1])
    }

    @Test
    fun theNvfp4ConversionStaysWithinNvfp4Rounding() {
        // Random MXFP4 weights (codes + scales), converted to NVFP4 and back: the
        // result is within the NVFP4 step of the dequantized MXFP4 value.
        val rows = 8
        val cols = 64
        val rnd = kotlin.random.Random(7)
        val packed = ByteArray(rows * cols / 2) { rnd.nextInt(256).toByte() }
        val scales = ByteArray(rows * cols / 32) { (120 + rnd.nextInt(16)).toByte() }
        val w = Mxfp4.dequantize(packed, scales, rows, cols)
        val q = Mxfp4.toNvfp4(packed, scales, rows, cols)
        assertEquals(rows * cols / 2, q.codes.size)
        assertEquals(rows * cols / 16, q.scales.size)
        // Dequantize the NVFP4 result and compare.
        var worst = 0f
        for (r in 0 until rows) for (c in 0 until cols) {
            val g = c / 16
            val sb = q.scales[r * (cols / 16) + g]
            val step = io.tlaloc.core.f8e4m3fnToFloat(sb) * q.scale2
            val byte = q.codes[(r * cols + c) / 2].toInt()
            val code = if (c % 2 == 0) byte and 0xF else byte ushr 4
            val back = f4e2m1ToFloat(code) * step
            val want = w[r * cols + c]
            // The NVFP4 step bounds the rounding (the group scale rounds to e4m3 too).
            val tol = maxOf(step, abs(want) * 0.12f) + 1e-6f
            worst = maxOf(worst, abs(back - want))
            assertTrue(abs(back - want) <= tol, "($r,$c): $back vs $want (step $step)")
        }
        assertTrue(worst > 0f, "the conversion actually rounds")
    }
}
