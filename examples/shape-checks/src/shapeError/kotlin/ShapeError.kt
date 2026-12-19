@file:OptIn(io.tlaloc.core.ExperimentalTlalocApi::class)

/**
 * THIS FILE IS SUPPOSED TO FAIL TO COMPILE.
 *
 * It is real Kotlin in a real source set — not a comment, not a string — and
 * `./gradlew -p examples/shape-checks shapeError` compiles it on purpose to show
 * five distinct compile-time shape errors:
 *
 *   1. Named-axis mismatch in `contract` (Kotlin type checker).
 *   2. Constant size over a `DimBound` (Tlaloc plugin: BOUNDED_DIM_EXCEEDED).
 *   3. Mixing two different `DimBound`s in broadcasting `+` (Tlaloc plugin: BOUNDED_AXIS_MISMATCH).
 *   4. Concrete mismatch after literal `reshape` inside `grad { }` (Tlaloc plugin: LAMBDA_NOT_LOWERABLE).
 *   5. Runtime variable passed to `reshape(rows, cols)` inside `grad { }` (Tlaloc plugin: LAMBDA_NOT_LOWERABLE).
 */
import io.tlaloc.autograd.grad
import io.tlaloc.core.Batch
import io.tlaloc.core.Bounded
import io.tlaloc.core.DTensor
import io.tlaloc.core.DimBound
import io.tlaloc.core.F32
import io.tlaloc.core.Hidden
import io.tlaloc.core.Named
import io.tlaloc.core.Rank2
import io.tlaloc.core.SeqLen
import io.tlaloc.core.Sym
import io.tlaloc.core.Tensors
import io.tlaloc.core.Vocab
import io.tlaloc.core.ops.contract
import io.tlaloc.core.ops.plus
import io.tlaloc.core.ops.reshape
import io.tlaloc.core.ops.sum
import io.tlaloc.core.ops.times
import io.tlaloc.core.ops.toFloat

object MaxSeqErr : DimBound(512)
object MaxQueryErr : DimBound(512)

// (1) Named-axis mismatch: SeqLen != Vocab (Kotlin type checker).
fun err1NamedAxisMismatch(
    a: DTensor<Rank2<Named<Batch, Sym>, Named<SeqLen, Sym>>, F32>,
    b: DTensor<Rank2<Named<Vocab, Sym>, Named<Hidden, Sym>>, F32>,
) {
    val c = a contract b
    println(c.dims.size)
}

// (2) Constant size 600 exceeds MaxSeqErr(512) (Tlaloc plugin).
fun err2ConstantOverBound() {
    val x = Tensors.f32Zeros<Named<SeqLen, Bounded<MaxSeqErr>>, Sym>(600, 4)
    println(x.dims.size)
}

// (3) Mixing two different dynamic bounds in broadcasting `+` (Tlaloc plugin).
fun err3DifferentBoundsInBroadcast(
    a: DTensor<Rank2<Bounded<MaxSeqErr>, Sym>, F32>,
    b: DTensor<Rank2<Bounded<MaxQueryErr>, Sym>, F32>,
) {
    val c = a + b
    println(c.dims.size)
}

// (4) Concrete mismatch after literal `reshape` inside `grad { }` (Tlaloc plugin).
fun err4ConcreteReshapeMismatchInGrad() {
    val g = grad { x: DTensor<Rank2<Sym, Sym>, F32> ->
        (x.reshape(4, 1) * x.reshape(3, 1)).sum().toFloat()
    }
    println(g)
}

// (5) Runtime variable passed as reshape dim inside `grad { }` (Tlaloc plugin).
fun err5RuntimeReshapeInGrad(rows: Int, cols: Int) {
    val g = grad { x: DTensor<Rank2<Sym, Sym>, F32> ->
        (x.reshape(rows, cols) * x.reshape(rows, cols)).sum().toFloat()
    }
    println(g)
}
