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

---

## Research directions: pushing more checks to compile time

Today's boundary is pragmatic, not theoretical: Tlaloc checks what plain Kotlin
generics and fast, local K2 FIR passes can decide reliably. Pushing more of the
runtime column into the compiler is an active design space. Below are the main
technical options — ordered from incremental extensions of the current K2 plugin to
full constraint-solving approaches — followed by how to evaluate where to draw the
line.

### Option 1 — Richer K2 plugin analysis (no new Kotlin syntax)

These keep user-facing types simple and push more intelligence into Tlaloc's K2
compiler plugin:

- **Symbolic dimension algebra in DXIR.** Today the plugin maps every `Sym` and
  `Bounded<B>` axis to `-1` ("unknown"), so `x.flatten()` becomes `[-1]` and loses
  its relation to `x`. Replacing `-1` with named symbolic variables (`d0`, `d1`, …)
  and lightweight algebraic expressions (`d0 * d1`, `d0 + d2`) lets the plugin:
  - track `flatten()` (`[d0, d1, d2]` → `[d0 * d1 * d2]`) and catch mismatches when
    two flattened tensors have provably unrelated symbolic products;
  - verify round-trip reshapes (flattening and unflattening back to `[d0, d1]`);
  - propagate derived upper bounds through `concat` (`Bounded<A>` + `Bounded<B>` →
    `<= A.max + B.max`) and `flatten` (`<= A.max * B.max`).
- **Cross-module bound metadata.** Today `DimBound(max)` is only checked at compile
  time when the bound object is declared in the same module being compiled (because
  FIR can inspect its constructor call). Recording `max` in an annotation or Kotlin
  plugin metadata would let constant-bound checks work across pre-compiled libraries.
- **Flow-sensitive guards (smart-cast style).** Recognize simple runtime guards such
  as `require(n in 1..MaxSeq.max)` or `if (n <= 512)` in FIR/IR, so the compiler can
  distinguish *checked* dynamic sizes from *unchecked* ones (and optionally warn when
  an unguarded `Int` enters a `Bounded<B>` constructor).

### Option 2 — Computed return types (preserving static shapes through shape ops)

Today `flatten()`, `reshape()`, `squeeze()`, `unsqueeze()`, and `concat()` erase
their Kotlin return type to `DTensor<Shape, F32>`, which cuts off compile-time checks
for every operation after them:

- **Typed overloads for common rank transitions.** Without any compiler magic, fixed
  helpers such as `flattenLast2` (`Rank3<A, B, C>` → `Rank2<A, Mul<B, C>>`) or
  per-axis `squeeze0` / `unsqueeze0` can preserve `RankN` and `Named` tags for the
  90% case (for example, collapsing `(Batch, Heads, Dim)` or `(Batch, C, H, W)` in a
  CNN/transformer). `Shape.kt` already has `Mul<A, B>` and `Add<A, B>` atoms that
  could carry these symbolic products and sums.
- **K2 FIR type refinement.** A FIR expression-resolution extension could compute
  precise `RankN<...>` return types from literal arguments — e.g. knowing that
  `Rank4<B, C, H, W>.squeeze(1)` returns `Rank3<B, H, W>`, or supporting arbitrary-rank
  named `contract` beyond the hand-written rank 1–4 overloads.
- **Distinct symbolic extents (`Sym<Name>`).** Right now `Sym` is one Kotlin class,
  so two `Rank2<Sym, Sym>` matrices can have different lengths at run time. Lifting
  dimension identity into phantom types (like `Named` or `DimBound` already do, or
  the pattern used in Dex and Haskell's `singletons`) lets Kotlin reject
  `[M, K] matmul [J, N]` whenever `K` and `J` are different symbolic witnesses —
  without knowing their numeric values.
- **Explicit re-entry ("narrowing") helpers.** When an op truly must erase to
  `DTensor<Shape, F32>`, a checked cast like `tensor.requireRank2<Batch, Hidden>()`
  (one runtime check at the boundary) lets downstream code regain full compile-time
  checking instead of staying untyped for the rest of the model.

### Option 3 — Constraint solving and refinement types

For operations whose output dimensions are non-trivial arithmetic formulas of their
inputs — `conv2d` (`(H + 2*pad - K) / stride + 1`), `slice`, `pad`, `concat`,
broadcasting, and element-count preservation in `reshape` (`B * C * H * W == B * F`):

- **Shape constraint solver (Presburger / SMT).** A compiler pass collects equations
  and inequalities from a function's ops (`0 < n <= 512`, `outH == (H - K)/S + 1`,
  `a0 * a1 == b0 * b1`) and hands them to a lightweight solver (linear/Presburger
  arithmetic, or an SMT solver such as Z3 for non-linear products) — the idea behind
  Liquid Types, F\*, PyTEA, and TVM Relax's symbolic shape relations.
- **Gradual (hybrid) verification.** The practical sweet spot is a three-way outcome
  instead of all-or-nothing static typing:
  1. **Provably invalid** → **compile error** at the offending call.
  2. **Provably valid** → **compile succeeds**, and the runtime `require(...)` check
     can be elided.
  3. **Genuinely unknown at compile time** (e.g. a runtime input `n` or data-dependent
     length from `topK` / boolean masking) → **insert a runtime check** (or require an
     explicit user guard in an opt-in strict mode).

### How to investigate where to draw the line

Pushing *everything* into the type system has real costs: unreadable compiler errors,
slow IDE feedback, and brittle signatures. A structured way to investigate how far to
push Tlaloc's compiler checks:

1. **Audit a corpus of real models.** Take existing Tlaloc models (CNNs like MNIST,
   transformers like `CausalLM` / Qwen, MoE, `boundedProgram`) and classify every
   shape operation into four buckets:
   - already caught by `RankN` / `Named` / `Bounded`;
   - solvable by simple **symbolic equality** (`d0 == d1`);
   - solvable by **affine or multiplicative algebra** (`d0 + d1`, `d0 * d1`, `conv2d`
     stride formulas);
   - genuinely **data-dependent** at run time (cannot be proven statically without
     runtime guards).
   This tells you how much real-world bug surface each technique actually covers.
2. **Compare type-level encodings vs. plugin diagnostics.** Benchmark error-message
   clarity on realistic mistakes. Deep nested generic types
   (`Rank2<Batch, Mul<Heads, Add<Dim, Lit<1>>>>`) tend to produce confusing Kotlin
   mismatch errors, whereas a K2 plugin pass over DXIR can keep Kotlin types readable
   and print domain-specific messages (`reshape [B, 4, 8] -> [B, 16]: 32 != 16`).
3. **Measure IDE and build latency.** Kotlin runs FIR checkers on every keystroke in
   the IDE. Symbolic unification and bound propagation take microseconds; invoking an
   SMT solver is much heavier and would likely belong in a build-time IR pass or an
   opt-in verification task rather than the live editor checker.
4. **Measure user friction ("annotation tax").** Track how many extra type
   annotations, bound objects, or narrowing assertions a user has to write per 100
   lines of model code. The best checks are the ones that catch real bugs while
   leaving ordinary model code nearly unchanged.
