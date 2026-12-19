# Shape checks: compile time vs. run time

Tlaloc catches many shape bugs at compile time, **not all of them**. Kotlin does not
have integer or dependent types — you cannot write a type-level formula like
`Rank3<B, H, W> → Rank2<B, H * W>` in Kotlin generics — so Tlaloc splits checking into
two clear layers:

- **Compile time** checks **structure and identity**: rank, axis names, which dynamic
  axes share a bound, constant sizes against a bound, and literal shape-op arguments
  inside `grad { }`.
- **Run time** checks **actual numbers and erased shape changes**: runtime lengths
  (`Sym`, or a runtime variable `n` for a `Bounded` axis), element counts when
  reshaping a dynamically sized tensor, and anything downstream of an op whose output
  rank or dimensions cannot be expressed in Kotlin generics (`flatten`, `reshape`,
  `concat`, `stack`, `squeeze`, `unsqueeze`, arbitrary-rank `transpose`, and
  mixed-shape broadcasting).

To see every case below run (and fail) on your machine, try
[`examples/shape-checks/`](../examples/shape-checks/).

---

## At a glance

| Situation | Checked when | By whom | Why |
|---|---|---|---|
| Wrong rank in `matmul`, `contract`, or same-shape `+`/`*` | **Compile time** | Kotlin type checker | `Rank1`..`Rank6` are distinct generic types |
| Wrong axis name in `contract` (`SeqLen` vs `Vocab`) | **Compile time** | Kotlin type checker (+ K2 plugin inside `grad { }`) | `contract` unifies a shared `IndexName` type parameter |
| Mixing two different `DimBound`s (`Bounded<MaxA>` vs `Bounded<MaxB>`) in `contract`, `matmul`, or broadcasting `+`/`-`/`*`/`/` | **Compile time** | Kotlin type checker / K2 plugin (`BOUNDED_AXIS_MISMATCH`) | Each `DimBound` object is an axis identity; different objects mean unrelated sizes |
| Constant size outside `1..max` for `Bounded<MaxSeq>` (e.g. `600` for `DimBound(512)`) | **Compile time** | K2 plugin (`BOUNDED_DIM_EXCEEDED`) | The plugin reads constant arguments at construction calls (for bounds declared in the same module) |
| Invalid `DimBound(0)` or wrong number of fixed sizes in `specOf<S>(...)` | **Compile time** | K2 plugin | Checked at the bound declaration / `specOf` call |
| Out-of-range axis, bad permutation, or non-positive dims in `squeeze`/`unsqueeze`/`transpose`/`reshape` inside `grad { }` | **Compile time** | K2 plugin (`LAMBDA_NOT_LOWERABLE`) | Shape-op arguments inside `grad { }` must be valid integer literals |
| Concrete shape mismatch after literal `reshape` inside `grad { }` (e.g. `x.reshape(4, 1) * x.reshape(3, 1)`) | **Compile time** | K2 plugin | Literal `reshape` produces concrete dims `[4, 1]` and `[3, 1]` in the IR, which the plugin checks immediately |
| Runtime variable passed as a shape-op arg inside `grad { }` (e.g. `x.reshape(rows, cols)`) | **Compile time** | K2 plugin (`LAMBDA_NOT_LOWERABLE`) | `grad { }` needs static rank structure to synthesize the derivative |
| Two `Rank2<Sym, Sym>` matrices with mismatched sizes (`[2, 3] matmul [5, 4]`) | **Run time** | Host op / runtime `require` | `Sym` carries no number in the type |
| Runtime variable `n` passed to `Bounded<MaxSeq>` (`Tensors.f32Zeros(n, 4)`) | **Run time** | `boundedProgram` / runtime check | The compiler cannot prove `1 <= n <= max` for a non-constant `Int` |
| Result of `flatten()`, `reshape()`, `concat()`, `stack()`, `squeeze()`, `unsqueeze()`, `transpose(vararg)`, or mixed-shape `a + b` | **Run time** | Host op / runtime `require` | Return type erases to `DTensor<Shape, F32>` (drops `RankN` and `Named`) |
| Element count of `x.reshape(6, 1)` when `x` is symbolic (`Rank2<Sym, Sym>`), even inside `grad { }` | **Run time** | Host op (`reshapeToRank`) | `x`'s input dims are symbolic (`-1`) at compile time |
| Arithmetic on bounds (e.g. `concat` of two `Bounded<MaxSeq>` axes) | **Run time** | Runtime `require` | No type-level arithmetic on bounds |
| `:nn` layers (`Flatten`, `Dense`, etc.) under `capture` | **Trace / run time** | Tracer (`require`) | `capture` traces concrete example tensors (`Tracer<Shape>`) |

---

## 1. What compile-time checks guarantee

### Rank and axis names (`RankN` and `Named`)

A `DTensor<S, T>` carries its rank and optional axis names in its Kotlin type:

```kotlin
val activations: DTensor<Rank2<Named<Batch, Sym>, Named<SeqLen, Sym>>, F32> = ...
val weights:     DTensor<Rank2<Named<Vocab, Sym>, Named<Hidden, Sym>>, F32> = ...

val bad = activations contract weights   // compile error: SeqLen != Vocab
```

Here `Sym` means "the numeric length is unknown until run time", while `Batch`,
`SeqLen`, `Vocab`, and `Hidden` are plain Kotlin objects implementing `IndexName`.
`contract` requires the contracted axis to share the same `IndexName` type, so
contracting `SeqLen` against `Vocab` (or accidentally transposing a weight matrix) is
rejected by **Kotlin's own type checker** — no compiler plugin is even required
([`examples/named-indices/`](../examples/named-indices/)).

This covers operations whose output rank and axes follow a fixed structural rule:
`contract` (ranks 1–4), `matmul` (rank 2), no-arg rank-2 `transpose()`, and
same-shape elementwise `+`, `-`, `*`, `/`.

### Bounded dynamic axes (`Bounded<B>`, experimental)

When an axis size varies at run time up to a known cap, declare a `DimBound` object:

```kotlin
object MaxSeq : DimBound(512)
object MaxQuery : DimBound(512)
```

Even though the actual lengths are dynamic, the compiler still checks two things:

1. **Constant sizes at construction:** `Tensors.f32Zeros<Bounded<MaxSeq>, Sym>(600, 4)`
   fails to compile (`BOUNDED_DIM_EXCEEDED`: `600` is outside `1..512`). This applies
   to bounds declared in the module being compiled; bounds imported from another
   pre-compiled module are checked at run time only.
2. **Axis identity across operations:** Each `DimBound` object is a distinct axis
   identity, even if two bounds have the same `max`. Mixing `Bounded<MaxSeq>` with
   `Bounded<MaxQuery>` in `contract`, `matmul`, or broadcasting elementwise ops
   (`a + b`, `a * b`) is a compile error (`BOUNDED_AXIS_MISMATCH`).

---

## 2. Ops with non-trivial output shapes (`flatten`, `reshape`, `concat`, …)

Some operations change rank or compute new dimensions from their inputs:

- `x.flatten()` collapses every axis into one (`[2, 3]` → `[6]`)
- `x.reshape(3, 2)` relayouts elements to a new rank and dimensions
- `concat(axis, a, b)` sums lengths along `axis` (`[2, 3]` + `[2, 3]` → `[2, 6]`)
- `stack(axis, a, b)` inserts a new axis and concatenates
- `x.squeeze(axis)` / `x.unsqueeze(axis)` remove or insert a size-1 axis
- `x.transpose(vararg perm)` permutes arbitrary axes
- `a + b` when `a` and `b` have different shapes (NumPy-style broadcasting)

Because Kotlin generics cannot compute arbitrary rank changes or dimension products
at type-checking time, **all of these erase their Kotlin result type to
`DTensor<Shape, F32>`**. Once a value has type `DTensor<Shape, F32>`, Kotlin's type
checker no longer knows its `RankN` or `Named` tags, so downstream checks on that
value happen at run time.

### What changes inside `grad { }`

Inside a `grad { }` lambda, the K2 compiler plugin lowers the body to Tlaloc's IR
(DXIR) at compile time, so it sees a bit more than plain Kotlin generics do:

- **What the plugin *does* catch at compile time:**
  - Passing a runtime `Int` variable to `reshape(rows, cols)`, `squeeze(axis)`,
    `unsqueeze(axis)`, or `transpose(...)` is rejected at compile time (shape-op
    arguments inside `grad { }` must be integer literals so the derivative's rank
    structure is known statically).
  - Out-of-range axes (e.g. `x.squeeze(5)` on a rank-2 tensor), invalid permutations,
    or non-positive reshape dims fail to compile.
  - If an op produces **concrete** dimensions in DXIR — for example,
    `x.reshape(4, 1) * x.reshape(3, 1)` — the plugin rejects the incompatible `[4, 1]`
    vs `[3, 1]` broadcast at compile time.
- **What still waits until run time:**
  - Symbolic input dimensions (`Sym`, `Bounded<B>`) are represented as `-1` in DXIR.
    So `x.flatten()` on `Rank2<Sym, Sym>` has DXIR shape `[-1]`, and
    `x.reshape(6, 1)` cannot check `rows * cols == 6` at compile time.
  - Calling that compiled gradient with a `[2, 2]` tensor (4 elements instead of 6)
    raises an `IllegalArgumentException` at run time.

In `:nn`, the `Flatten` layer works on traced tensors (`Tracer<Shape>`) inside
`capture`: it collapses `[N, d1, ..., dk]` → `[N, d1 * ... * dk]` using the concrete
shapes of the example inputs at trace time, and rejects rank `< 2` with a `require`
check.

---

## 3. Dynamic runtime values

### Plain symbolic axes (`Sym`)

`Sym` is a single marker class — it carries no numeric value in the type:

```kotlin
val a: DTensor<Rank2<Sym, Sym>, F32> = Tensors.f32Zeros(2, 3)
val b: DTensor<Rank2<Sym, Sym>, F32> = Tensors.f32Zeros(5, 4)
val c = a matmul b   // compiles; fails at runtime: [2, 3] x [5, 4]
```

Kotlin verifies that both are rank-2 `F32` matrices, and `matmul` checks `3 == 5` at
run time. If you want the compiler to catch swapped or unrelated axes even when their
lengths are `Sym`, give the axes names with `Named<..., Sym>` and use `contract`.

### Runtime values with `Bounded<MaxSeq>`

If the length comes from a runtime variable (user input, token count, batch size):

```kotlin
val n: Int = args.firstOrNull()?.toIntOrNull() ?: 5
val tokens: DTensor<Rank2<Bounded<MaxSeq>, Sym>, F32> = Tensors.f32Zeros(n, 3)
```

- **At compile time:** this compiles cleanly (the compiler cannot prove `n <= 512`),
  while still preventing you from mixing `Bounded<MaxSeq>` with a different bound
  like `Bounded<MaxQuery>`.
- **At run time:** running through `boundedProgram` checks `1 <= n <= 512`, pads `n`
  up to the smallest static bucket that holds it (e.g. `n = 5` runs in bucket `16`),
  and masks padding positions. Passing `n = 600` throws an `IllegalArgumentException`
  at run time — sizes above the bound are refused, never silently clamped.

See [DYNAMIC_SHAPES.md](DYNAMIC_SHAPES.md) for how bucketing, padding masks, and
exported bounded artifacts work.

---

## Try it yourself

- [`examples/shape-checks/`](../examples/shape-checks/) — runs both halves side by
  side: valid named/bounded ops, runtime `Bounded<MaxSeq>` bucketing and over-bound
  rejection, `flatten()`/`reshape()`/`concat()` erasure and `grad { }` through shape
  ops, plus `./gradlew -p examples/shape-checks shapeError` which triggers five
  compile-time shape errors in one build.
- [`examples/named-indices/`](../examples/named-indices/) — focused example of
  pure-Kotlin named-axis contractions (rank-2 and rank-4 attention `QKᵀ`).
- [`examples/quickstart/`](../examples/quickstart/) — smallest `grad { }` example with
  a compile-time named-axis error.
- [DYNAMIC_SHAPES.md](DYNAMIC_SHAPES.md) — bounded dimensions, bucket ladders, and
  serving variable sequence lengths.
