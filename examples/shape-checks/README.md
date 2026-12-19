# shape-checks — compile-time vs. runtime shape checking

**What it shows.** Not every shape bug can be caught when you compile — Kotlin has no
integer or dependent types — so Tlaloc splits checking cleanly into two layers:

- **Compile time** catches *structure and identity*: wrong ranks, wrong axis names
  (`SeqLen` vs `Vocab`), constant sizes above a `DimBound`, mixing two different
  `DimBound`s (even in broadcasting `+`), concrete shape mismatches after literal
  `reshape` inside `grad { }`, and runtime variables passed as `reshape`/`squeeze`
  dimensions inside `grad { }`.
- **Run time** catches *actual numbers and erased shape changes*: runtime sizes (`Sym`,
  or a runtime variable `n` for `Bounded<MaxSeq>`), element counts when reshaping a
  symbolic tensor, and anything downstream of `flatten()`, `reshape()`, or `concat()`,
  which erase their Kotlin return type to `DTensor<Shape, F32>`.

See [docs/SHAPE_CHECKS.md](../../docs/SHAPE_CHECKS.md) for the full guide.

## Running it

This is a standalone Gradle project. It resolves Tlaloc from **mavenLocal**,
so publish once from the repo root:

```bash
./gradlew publishToMavenLocal -x test
./gradlew -p examples/shape-checks run
```

Then run the negative-compilation task to watch the compiler reject all five
compile-time bugs in one shot:

```bash
./gradlew -p examples/shape-checks shapeError
```

`shapeError` is **supposed to fail** — it fails the build if
[`src/shapeError/kotlin/ShapeError.kt`](src/shapeError/kotlin/ShapeError.kt) ever
compiles. It is not part of `run`, `build` or `check`.

## Expected output

### `./gradlew -p examples/shape-checks run`

Verbatim, from this machine (JDK 25, Kotlin 2.4.20):

```text
[1] compile-time structure checks
    (Batch x SeqLen) contract (SeqLen x Hidden) -> dims=[2, 2], data=[4.0, 5.0, 10.0, 11.0]
    Bounded<MaxSeq(512)> constructed with constant 300 -> dims=[300, 4]

[2] dynamic runtime values (Sym and Bounded<MaxSeq>)
    runtime size n=5 compiles for Bounded<MaxSeq(512)> -> dims=[5, 3]
    boundedProgram(n=5): bucket=16, result=[6.0, 7.0, 8.0] (exact column means)
    boundedProgram(n=600 > 512) at runtime -> IllegalArgumentException: BoundedProgram 'masked_mean': input 0 axis 0 is 600, outside 1..512 of MaxSeq(<= 512)
    Rank2<Sym, Sym> [2, 3] matmul [5, 4] at runtime -> IllegalArgumentException: matmul inner dim mismatch: [2, 3] x [5, 4]

[3] non-trivial shape ops (flatten, reshape, concat -> DTensor<Shape, F32>)
    [2, 3].flatten()      -> dims=[6] (static type: DTensor<Shape, F32>)
    [2, 3].reshape(3, 2)  -> dims=[3, 2] (static type: DTensor<Shape, F32>)
    concat(1, [2,3],[2,3])-> dims=[2, 6] (static type: DTensor<Shape, F32>)
    [2, 3].reshape(4, 2) at runtime -> IllegalArgumentException: reshape: element count mismatch — [2, 3] (6) vs [4, 2] (8)
    grad through flatten() on [2, 3]     -> [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    grad through reshape(6, 1) on [2, 3] -> [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    gReshape([2, 2]) at runtime -> IllegalArgumentException: reshapeToRank: element count mismatch [2, 2] vs [6, 1]

[4] five shape bugs the compiler rejects (compile time)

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

    Watch the compiler reject all five in one command:

        ./gradlew -p examples/shape-checks shapeError

shape-checks OK
```

### `./gradlew -p examples/shape-checks shapeError`

Verbatim diagnostics from the compiler (abridged only for the long fallback help
text on the last two):

```text
e: ShapeError.kt:44:24 Argument type mismatch: actual type is
   'DTensor<Rank2<Named<Vocab, Sym>, Named<Hidden, Sym>>, F32>', but
   'DTensor<Rank2<Named<SeqLen, Sym>, ...>>, F32>' was expected.
e: ShapeError.kt:50:13 Tlaloc bounded dimension exceeded: axis 0 is
   Bounded<MaxSeqErr>, of size 1..512, but `rows` is 600
e: ShapeError.kt:59:13 Tlaloc bounded axis mismatch: `plus` aligns axis 0 of
   the left operand, Bounded<MaxSeqErr>, with axis 0 of the right operand,
   Bounded<MaxQueryErr>; axes of different bounds have unrelated sizes
e: ShapeError.kt:65:13 Tlaloc could not lower this lambda at compile time:
   'io.tlaloc.core.ops.times' operand shapes [4, 1] and [3, 1] are not
   broadcast-compatible at result axis 0 (4 vs 3, neither is 1)
e: ShapeError.kt:73:13 Tlaloc could not lower this lambda at compile time:
   shape op 'io.tlaloc.core.ops.reshape' arguments must be integer literals
```

## What to read in the source

| Look at | For |
|---|---|
| [`src/main/kotlin/Main.kt`](src/main/kotlin/Main.kt) | Compile-time safe ops, runtime `Bounded<MaxSeq>` bucketing, `flatten`/`reshape`/`concat` type erasure, and `grad { }` through shape ops |
| [`src/shapeError/kotlin/ShapeError.kt`](src/shapeError/kotlin/ShapeError.kt) | Five compile-time rejections in one file (`./gradlew -p examples/shape-checks shapeError`) |
| [docs/SHAPE_CHECKS.md](../../docs/SHAPE_CHECKS.md) | The full plain-English guide to compile-time vs. runtime shape checks |

## Notes

- Uses `@file:OptIn(ExperimentalTlalocApi::class)` because `DimBound`, `Bounded`, and
  `boundedProgram` are marked experimental while their API settles.
- Needs no GPU, no Python, and no checkpoint — runs on the JVM in about a second.
