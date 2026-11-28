package io.tlaloc.stablehlo

import io.tlaloc.core.BF16
import kotlin.test.Test
import kotlin.test.assertEquals

/** [denseFromArray]: a uniform tensor as a splat, anything else as nested lists of one rank. */
class DenseLiteralTest {
    @Test
    fun aUniformTensorIsOneSplatLiteral() {
        assertEquals("4.0", denseFromArray(FloatArray(2 * 3 * 4) { 4f }, listOf(2, 3, 4)))
        assertEquals("0x7F80", denseFromArray(FloatArray(5) { Float.POSITIVE_INFINITY }, listOf(5), BF16))
    }

    @Test
    fun aUniformRowInsideAMixedTensorKeepsItsRank() {
        // Row 0 is uniform: it must not become a scalar among lists.
        assertEquals("[[1.0, 1.0], [1.0, 2.0]]", denseFromArray(floatArrayOf(1f, 1f, 1f, 2f), listOf(2, 2)))
        assertEquals("[[[0.0, 0.0]], [[0.0, 3.0]]]", denseFromArray(floatArrayOf(0f, 0f, 0f, 3f), listOf(2, 1, 2)))
    }

    @Test
    fun zeroAndNegativeZeroAreNotOneValue() {
        assertEquals("[0.0, -0.0]", denseFromArray(floatArrayOf(0f, -0f), listOf(2)))
    }
}
