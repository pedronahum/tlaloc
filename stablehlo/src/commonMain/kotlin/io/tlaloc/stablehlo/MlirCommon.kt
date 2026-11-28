package io.tlaloc.stablehlo

import io.tlaloc.core.BF16
import io.tlaloc.core.Bool
import io.tlaloc.core.DType
import io.tlaloc.core.F32
import io.tlaloc.core.F64
import io.tlaloc.core.I32
import io.tlaloc.core.I64
import io.tlaloc.core.I8
import io.tlaloc.ir.DxirType

/**
 * MLIR formatting helpers shared across emitters in this module.
 *
 * Currently only [StablehloEmitter] consumes these. They live in their own
 * file so a parallel emitter for a different MLIR dialect (Nagual, Linalg)
 * can pull them in by import without touching StableHLO-specific code.
 *
 * Nothing here is StableHLO-specific: the tensor-type printer, dtype-to-
 * MLIR-element-type map, dense-literal serialiser, and infinity-bit-pattern
 * literals are all generic MLIR-text utilities.
 */

/**
 * Print a [DxirType] in MLIR tensor syntax: `tensor<f32>` (rank 0),
 * `tensor<RxCxf32>` (rank 2), etc. The element-type segment matches what
 * MLIR's parser expects for any dialect built on the standard tensor type.
 */
fun DxirType.toMlir(): String {
    val elem = mlirElementType(dtype)
    return if (dims.isEmpty()) "tensor<$elem>"
    else "tensor<${dims.joinToString("x")}x$elem>"
}

internal fun mlirElementType(dtype: DType): String = when (dtype) {
    is F32 -> "f32"
    is F64 -> "f64"
    is I8 -> "i8"
    is I32 -> "i32"
    is I64 -> "i64"
    is Bool -> "i1"
    // §0.4.456 (G1b) — the §0.4.455 refusal lifts: `bf16` is MLIR's builtin
    // bfloat16 element type, ingested natively by XLA. Tensor types, casts
    // (stablehlo.convert), and elementwise/matmul/reduce ops all spell it
    // through here; GPU EXECUTION of bf16 modules is G1c and not claimed.
    is BF16 -> "bf16"
    // Weights staged as f8 codes: widened by stablehlo.convert where they are used.
    is io.tlaloc.core.F8E4M3FN -> "f8E4M3FN"
    is io.tlaloc.core.U8 -> "ui8"
}

/**
 * Format a row-major [FloatArray] as an MLIR dense literal matching [dims].
 * Rank-1 produces `[1.0, 2.0, 3.0]`; rank-2 produces `[[1.0, 2.0], [3.0, 4.0]]`;
 * rank-N is recursive. The output is the body that sits inside `dense<...>`.
 * Infinities and NaNs are written as [dtype]'s bit pattern: MLIR has no literal for them.
 */
internal fun denseFromArray(values: FloatArray, dims: List<Int>, dtype: DType = F32): String {
    require(dims.isNotEmpty()) { "denseFromArray: empty dims (use the scalar arm instead)" }
    // Every element the same bits: MLIR's splat form, one literal for the whole tensor. A trace
    // that scales a large tensor by a float (`x / 4f`) makes such a constant the size of x.
    if (values.size > 1) {
        val first = values[0].toRawBits()
        if (values.all { it.toRawBits() == first }) return floatLiteral(values[0], dtype)
    }
    return nestedDense(values, dims, dtype)
}

/** [values] as nested `[...]` lists, one level per dim (no splat inside: every level has the same rank). */
private fun nestedDense(values: FloatArray, dims: List<Int>, dtype: DType): String {
    if (dims.size == 1) return values.joinToString(prefix = "[", postfix = "]") { floatLiteral(it, dtype) }
    val outer = dims[0]
    val inner = dims.drop(1)
    val chunkSize = values.size / outer
    val chunks = (0 until outer).map { i ->
        val slice = FloatArray(chunkSize) { j -> values[i * chunkSize + j] }
        nestedDense(slice, inner, dtype)
    }
    return chunks.joinToString(prefix = "[", postfix = "]")
}

/** [denseFromArray] for a row-major [DoubleArray] (F64 constants), full precision. */
internal fun denseFromDoubleArray(values: DoubleArray, dims: List<Int>): String {
    require(dims.isNotEmpty()) { "denseFromDoubleArray: empty dims (use the scalar arm instead)" }
    if (dims.size == 1) return values.joinToString(prefix = "[", postfix = "]") { if (it.isFinite()) it.toString() else "0x%016X".format(it.toRawBits()) }
    val outer = dims[0]
    val inner = dims.drop(1)
    val chunkSize = values.size / outer
    val chunks = (0 until outer).map { i ->
        denseFromDoubleArray(DoubleArray(chunkSize) { j -> values[i * chunkSize + j] }, inner)
    }
    return chunks.joinToString(prefix = "[", postfix = "]")
}

/** One element of [denseFromArray]: the decimal form, or the bit pattern of [dtype] for a non-finite value. */
private fun floatLiteral(v: Float, dtype: DType): String = when {
    v.isFinite() -> v.toString()
    dtype is BF16 -> "0x%04X".format(v.toRawBits() ushr 16)
    dtype is F64 -> "0x%016X".format(v.toDouble().toRawBits())
    else -> "0x%08X".format(v.toRawBits())
}

/**
 * [denseFromArray]'s integer twin: format a row-major [FloatArray]
 * (the dxir const carrier — integer consts store their values in the same
 * float-width view the interpreter uses) as an INTEGER dense literal. Without
 * this, an I32 index const (`embedding`'s gradient graphs clone them) would
 * print `[0.0, 2.0]` against `tensor<2xi32>` — invalid MLIR.
 */
internal fun denseIntFromArray(values: FloatArray, dims: List<Int>): String {
    require(dims.isNotEmpty()) { "denseIntFromArray: empty dims (use the scalar arm instead)" }
    if (dims.size == 1) return values.joinToString(prefix = "[", postfix = "]") { it.toLong().toString() }
    val outer = dims[0]
    val inner = dims.drop(1)
    val chunkSize = values.size / outer
    val chunks = (0 until outer).map { i ->
        val slice = FloatArray(chunkSize) { j -> values[i * chunkSize + j] }
        denseIntFromArray(slice, inner)
    }
    return chunks.joinToString(prefix = "[", postfix = "]")
}

/**
 * MLIR bit-pattern literal for `-Inf` / `Int.MIN` / `false` for the given
 * [dtype]. Used as the identity element for MAX-style reductions.
 */
internal fun negInfLiteral(dtype: DType): String = when (dtype) {
    is F32 -> "0xFF800000"
    is F64 -> "0xFFF0000000000000"
    is I8 -> Byte.MIN_VALUE.toString()
    is I32 -> Int.MIN_VALUE.toString()
    is I64 -> Long.MIN_VALUE.toString()
    is Bool -> "false"
    // §0.4.456 (G1b) — bf16 -Inf bit pattern (sign 1, exponent 0xFF,
    // mantissa 0): the top 16 bits of f32's 0xFF800000. MLIR hex float
    // literals are sized to the element type's bit width.
    is BF16 -> "0xFF80"
    // e4m3fn has no infinity: its most negative finite value.
    is io.tlaloc.core.F8E4M3FN -> "0xFE"
    is io.tlaloc.core.U8 -> "0"
}

/**
 * MLIR bit-pattern literal for `+Inf` / `Int.MAX` / `true` for the given
 * [dtype]. Used as the identity element for MIN-style reductions.
 */
internal fun posInfLiteral(dtype: DType): String = when (dtype) {
    is F32 -> "0x7F800000"
    is F64 -> "0x7FF0000000000000"
    is I8 -> Byte.MAX_VALUE.toString()
    is I32 -> Int.MAX_VALUE.toString()
    is I64 -> Long.MAX_VALUE.toString()
    is Bool -> "true"
    // §0.4.456 (G1b) — bf16 +Inf: the top 16 bits of f32's 0x7F800000.
    is BF16 -> "0x7F80"
    is io.tlaloc.core.F8E4M3FN -> "0x7E"
    is io.tlaloc.core.U8 -> "255"
}
