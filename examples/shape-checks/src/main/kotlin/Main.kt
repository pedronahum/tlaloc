// Bounded axes (`DimBound`, `Bounded`, `boundedProgram`) are marked @ExperimentalTlalocApi
// while their surface settles.
@file:OptIn(io.tlaloc.core.ExperimentalTlalocApi::class)

/**
 * Compile-time vs. runtime shape checks — what Tlaloc catches when you build,
 * and what is checked when the program runs.
 *
 * Four parts:
 *
 *   [1] Static structure (compile time): named contraction and bounded axes.
 *   [2] Dynamic runtime values with `Bounded<MaxSeq>`: a runtime variable `n`
 *       compiles, runs in the smallest static bucket that fits it, and rejects
 *       sizes above the bound at runtime (never silently clamping).
 *   [3] Non-trivial shape ops (`flatten`, `reshape`, `concat`): their Kotlin
 *       result type erases to `DTensor<Shape, F32>`, so downstream element-count
 *       and runtime-extent mismatches are caught at runtime — both directly and
 *       when differentiating through `grad { }`.
 *   [4] The file that does NOT compile: five compile-time shape errors caught
 *       by Kotlin's type checker and the Tlaloc K2 compiler plugin.
 */
import java.io.File
import io.tlaloc.autograd.BucketLadders
import io.tlaloc.autograd.boundedProgram
import io.tlaloc.autograd.broadcastAlong
import io.tlaloc.autograd.div
import io.tlaloc.autograd.grad
import io.tlaloc.autograd.specOf
import io.tlaloc.autograd.sum
import io.tlaloc.autograd.times
import io.tlaloc.core.Batch
import io.tlaloc.core.Bounded
import io.tlaloc.core.DTensor
import io.tlaloc.core.DimBound
import io.tlaloc.core.F32
import io.tlaloc.core.Hidden
import io.tlaloc.core.HostF32Storage
import io.tlaloc.core.Named
import io.tlaloc.core.Rank1
import io.tlaloc.core.Rank2
import io.tlaloc.core.SeqLen
import io.tlaloc.core.Shape
import io.tlaloc.core.Sym
import io.tlaloc.core.Tensors
import io.tlaloc.core.hostF32
import io.tlaloc.core.ops.concat
import io.tlaloc.core.ops.contract
import io.tlaloc.core.ops.flatten
import io.tlaloc.core.ops.matmul
import io.tlaloc.core.ops.reshape
import io.tlaloc.core.ops.sum
import io.tlaloc.core.ops.times
import io.tlaloc.core.ops.toFloat

object MaxSeq : DimBound(512)

// ---------------------------------------------------------------------------
// Part 1 — static structure checked at compile time.
// ---------------------------------------------------------------------------

private fun part1StaticStructure() {
    val activations: DTensor<Rank2<Named<Batch, Sym>, Named<SeqLen, Sym>>, F32> =
        Tensors.f32Matrix(2, 3, floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))
    val weights: DTensor<Rank2<Named<SeqLen, Sym>, Named<Hidden, Sym>>, F32> =
        Tensors.f32Matrix(3, 2, floatArrayOf(1f, 0f, 0f, 1f, 1f, 1f))

    // Compile-time check: both operands name the contracted axis `SeqLen`.
    val hidden: DTensor<Rank2<Named<Batch, Sym>, Named<Hidden, Sym>>, F32> =
        activations contract weights

    // Compile-time check: constant size 300 is within MaxSeq(512).
    // Passing 600 here fails to compile (see ShapeError.kt).
    val tokens: DTensor<Rank2<Named<SeqLen, Bounded<MaxSeq>>, Named<Hidden, Sym>>, F32> =
        Tensors.f32Zeros(300, 4)

    println("[1] compile-time structure checks")
    println("    (Batch x SeqLen) contract (SeqLen x Hidden) -> dims=${hidden.dims.toList()}, data=${hidden.hostF32().toList()}")
    println("    Bounded<MaxSeq(512)> constructed with constant 300 -> dims=${tokens.dims.toList()}")
}

// ---------------------------------------------------------------------------
// Part 2 — dynamic runtime values: compile time vs. runtime bucketing.
// ---------------------------------------------------------------------------

private fun part2DynamicRuntimeValues(args: Array<String>) {
    println()
    println("[2] dynamic runtime values (Sym and Bounded<MaxSeq>)")

    // `n` is a runtime value, not a compile-time constant.
    // The compiler cannot prove `n <= 512`, so this call compiles cleanly and
    // leaves the numeric check to runtime.
    val runtimeLen = args.firstOrNull()?.toIntOrNull() ?: 5
    val runtimeTokens: DTensor<Rank2<Bounded<MaxSeq>, Sym>, F32> =
        Tensors.f32Zeros(runtimeLen, 3)
    println("    runtime size n=$runtimeLen compiles for Bounded<MaxSeq(512)> -> dims=${runtimeTokens.dims.toList()}")

    // A bounded program compiles one static program per bucket (16, 32, ..., 512),
    // pads each input to the smallest bucket that fits, and masks padding positions.
    val meanOverTokens = boundedProgram(
        "masked_mean",
        listOf(specOf<Rank2<Bounded<MaxSeq>, Sym>>(F32, 3)),
        specOf<Rank1<Sym>>(F32, 3),
    ) { xs, ctx ->
        val x = xs[0]
        val masked = x * x.broadcastAlong<Shape>(ctx.validMask(MaxSeq), 0)
        masked.sum<Rank1<Sym>>(intArrayOf(0)) / ctx.validLength(MaxSeq)
    }
    val ladders = BucketLadders.powersOfTwo(meanOverTokens.bounds)

    val x = DTensor<Shape, F32>(
        HostF32Storage(FloatArray(runtimeLen * 3) { it.toFloat() }),
        intArrayOf(runtimeLen, 3),
        F32,
    )
    val y = meanOverTokens.runBucketed(listOf(x), ladders)
    println(
        "    boundedProgram(n=$runtimeLen): bucket=${ladders.bucketFor(MaxSeq, runtimeLen)}, " +
            "result=${y.hostF32().toList()} (exact column means)",
    )

    // Over the bound at runtime: refused immediately, never silently clamped.
    val tooLong = DTensor<Shape, F32>(HostF32Storage(FloatArray(600 * 3)), intArrayOf(600, 3), F32)
    val overBoundMsg = runCatching { meanOverTokens.runBucketed(listOf(tooLong), ladders) }
        .exceptionOrNull()?.message
    println("    boundedProgram(n=600 > 512) at runtime -> IllegalArgumentException: $overBoundMsg")

    // `Sym` carries NO number in the type, so two Rank2<Sym, Sym> matrices with
    // mismatched runtime sizes compile for `matmul` and fail at runtime.
    val a = Tensors.f32Zeros<Sym, Sym>(2, 3)
    val b = Tensors.f32Zeros<Sym, Sym>(5, 4)
    val symMatmulMsg = runCatching { a matmul b }.exceptionOrNull()?.message
    println("    Rank2<Sym, Sym> [2, 3] matmul [5, 4] at runtime -> IllegalArgumentException: $symMatmulMsg")
}

// ---------------------------------------------------------------------------
// Part 3 — non-trivial shape ops: flatten, reshape, concat (erased to Shape).
// ---------------------------------------------------------------------------

private fun part3NonTrivialShapeOps() {
    println()
    println("[3] non-trivial shape ops (flatten, reshape, concat -> DTensor<Shape, F32>)")

    val m: DTensor<Rank2<Sym, Sym>, F32> =
        Tensors.f32Matrix(2, 3, floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f))

    // `flatten()`, `reshape(...)`, and `concat(...)` erase their static Kotlin
    // type to `DTensor<Shape, F32>` because Kotlin generics cannot compute
    // arbitrary rank/dimension formulas.
    val flat: DTensor<Shape, F32> = m.flatten()
    val reshaped: DTensor<Shape, F32> = m.reshape(3, 2)
    val joined: DTensor<Shape, F32> = concat(axis = 1, m, m)
    println("    [2, 3].flatten()      -> dims=${flat.dims.toList()} (static type: DTensor<Shape, F32>)")
    println("    [2, 3].reshape(3, 2)  -> dims=${reshaped.dims.toList()} (static type: DTensor<Shape, F32>)")
    println("    concat(1, [2,3],[2,3])-> dims=${joined.dims.toList()} (static type: DTensor<Shape, F32>)")

    // Element-count mismatch on `reshape` is checked at runtime.
    val badReshapeMsg = runCatching { m.reshape(4, 2) }.exceptionOrNull()?.message
    println("    [2, 3].reshape(4, 2) at runtime -> IllegalArgumentException: $badReshapeMsg")

    // Inside `grad { }`, the plugin differentiates through `flatten()` and
    // literal `reshape(6, 1)` on a symbolic `Rank2<Sym, Sym>` input.
    val gFlat = grad { x: DTensor<Rank2<Sym, Sym>, F32> ->
        (x.flatten() * x.flatten()).sum().toFloat()
    }
    val gReshape = grad { x: DTensor<Rank2<Sym, Sym>, F32> ->
        (x.reshape(6, 1) * x.reshape(6, 1)).sum().toFloat()
    }
    println("    grad through flatten() on [2, 3]     -> ${gFlat(m).hostF32().toList()}")
    println("    grad through reshape(6, 1) on [2, 3] -> ${gReshape(m).hostF32().toList()}")

    // Because `x` is symbolic (`Sym, Sym`), `grad { x -> x.reshape(6, 1) ... }`
    // could not know the input's element count at compile time: passing a [2, 2]
    // tensor (4 elements != 6) is caught at runtime.
    val wrongSize = Tensors.f32Zeros<Sym, Sym>(2, 2)
    val badGradReshapeMsg = runCatching { gReshape(wrongSize) }.exceptionOrNull()?.message
    println("    gReshape([2, 2]) at runtime -> IllegalArgumentException: $badGradReshapeMsg")
}

// ---------------------------------------------------------------------------
// Part 4 — what the compiler rejects before a single float is allocated.
// ---------------------------------------------------------------------------

private fun part4CompileTimeRejections() {
    println()
    println("[4] five shape bugs the compiler rejects (compile time)")
    println()
    val source = System.getProperty("tlaloc.example.shapeErrorSource")?.let(::File)
    if (source != null && source.isFile) {
        source.readLines()
            .dropWhile { !it.startsWith("object MaxSeqErr") }
            .forEach { println("    $it") }
    } else {
        println("    (source not found — run via `./gradlew -p examples/shape-checks run`)")
    }
    println()
    println("    Watch the compiler reject all five in one command:")
    println()
    println("        ./gradlew -p examples/shape-checks shapeError")
    println()
    println("shape-checks OK")
}

fun main(args: Array<String>) {
    part1StaticStructure()
    part2DynamicRuntimeValues(args)
    part3NonTrivialShapeOps()
    part4CompileTimeRejections()
}
