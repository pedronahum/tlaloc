# Tlaloc (MetalHLO) vs MLX Benchmark

A reproducible **65-operation** benchmark comparing **Tlaloc** (Kotlin/JVM → DXIR → StableHLO → Java 25 FFM → PJRT → [MetalHLO](https://github.com/pedronahum/MetalHLO)) against **Apple MLX** on Apple Silicon across the exact same 65 operations and 8 categories as MetalHLO's `MLXComparison` suite.

## What We Built

To answer *"is Tlaloc still faster than MLX once we go through Kotlin/JVM, DXIR, StableHLO, and PJRT?"* with zero hand-waving, we implemented an apples-to-apples benchmark suite directly in Tlaloc:

1. **65-op DXIR benchmark suite** ([`benchmarks/src/jvmTest/kotlin/io/tlaloc/benchmarks/TlalocMlxBenchSuite.kt`](../benchmarks/src/jvmTest/kotlin/io/tlaloc/benchmarks/TlalocMlxBenchSuite.kt)):
   - Mirrors all 65 benchmarks across all 8 categories from MetalHLO's `MLXBenchmarks.swift`: `matrix` (16), `arithmetic` (17), `reduction` (6), `convolution` (8), `normalization` (4), `model_transformer` (5), `indexing` (4), and `model_mlp` (5).
   - Builds each workload natively with `DxirBuilder`, lowers to StableHLO, compiles with `PjrtSession(target = PjrtTarget.Metal)` at the requested optimization level (`-O2` or `-O3`), and writes structured JSON + Markdown reports.
2. **Gradle task & one-command runner** ([`benchmarks/build.gradle.kts`](../benchmarks/build.gradle.kts), [`scripts/mlx-comparison.sh`](../scripts/mlx-comparison.sh)):
   - `:benchmarks:mlxComparison` runs the suite with `-Xmx6g --enable-native-access=ALL-UNNAMED`.
   - `scripts/mlx-comparison.sh` collects a live MLX baseline on the same machine first (using a sibling `../MetalHLO` release `mlx-comparison` binary if present, or falling back to Python `mlx`), then executes Tlaloc and prints the side-by-side comparison.
3. **Standalone Python MLX fallback** ([`harness/python/run_mlx_bench.py`](../harness/python/run_mlx_bench.py)):
   - Implements the same 65 MLX operations in `mlx.core` and emits the same JSON schema for environments without Xcode / Swift.
4. **Automated verification test** ([`benchmarks/src/jvmTest/kotlin/io/tlaloc/benchmarks/TlalocMlxBenchTest.kt`](../benchmarks/src/jvmTest/kotlin/io/tlaloc/benchmarks/TlalocMlxBenchTest.kt)):
   - JUnit 5 test verifying all 65 specs have unique IDs, cover all 8 categories, emit valid StableHLO, and execute cleanly on MetalHLO `-O3` across every category.

## Methodology & 1:1 Shape-Parity Audit

- **Hardware:** Apple M5 Pro, 48 GB unified memory, macOS 26.6.2 (Metal 4 MPP / Apple9+).
- **JVM:** OpenJDK 25 (`-Xmx6g --enable-native-access=ALL-UNNAMED`).
- **100% 1:1 shape parity with MLX:** Auditing MetalHLO's own Swift `mlx-comparison` suite uncovered 9 benchmarks where MetalHLO's `OperationBenchmarks`/`ModelBenchmarks` used different shapes or padding than `MLXBenchmarks.swift` (`ARITH-B-003` at `8192²` vs MLX `16384²`, `MLP-INF-005` at `[32, 768]` SiLU vs MLX `[32, 128, 768]` GELU, and 7 convolution padding/channel mismatches). Tlaloc's suite matches **`MLXBenchmarks.swift` 100% 1:1 on all 65 operations** so every ratio is an honest apples-to-apples comparison.
- **End-to-end wall-clock timing:** Inputs are staged once into GPU-resident `PjrtBuffer`s (`session.stage*`), programs are pre-compiled ahead of timing (`session.prepare(fn, cacheKey = spec.id)`), argument validation runs on warmup 0 (`validateArguments = true`) and is disabled for steady-state dispatch, and a one-time JVM JIT pre-warmup runs before benchmark #1 so cold C2 compilation does not skew `MAT-DOT-001` relative to AOT-compiled Swift/MLX. Every benchmark runs **10 warmup + 50 timed iterations** measuring full wall-clock time (`System.nanoTime()` around `session.executeOn(...)`, including JVM → FFM → PJRT → Metal command submission and GPU completion).

## Headline Results

**Yes — Tlaloc on MetalHLO is faster than MLX across all 8 benchmark categories at both `-O2` and `-O3`.**

| Configuration | Wins (of 65) | Geometric Mean vs MLX | Arithmetic Mean vs MLX | Categories Won |
|---------------|-------------:|----------------------:|-----------------------:|---------------:|
| **Tlaloc (`-O3`, Metal 4 MPP)** | **56 / 65 (86.2%)** | **1.21×** (1.24× by median) | **1.28×** | **8 / 8** |
| **Tlaloc (`-O2`, default)** | **55 / 65 (84.6%)** | **1.15×** | **1.20×** | **8 / 8** |

### By Category (all 65 ops, 1:1 shape parity)

| Category | Ops | Tlaloc `-O2` Wins | `-O2` Geomean vs MLX | Tlaloc `-O3` Wins | `-O3` Geomean vs MLX | Highlight (`-O3`) |
|----------|----:|------------------:|---------------------:|------------------:|---------------------:|-------------------|
| `normalization` | 4 | 4/4 | 2.40× | **4/4** | **2.42×** | `NORM-LN-004` (`8×2048×768`): **5.37×** (`0.567 ms` vs `3.042 ms`) |
| `model_transformer` | 5 | 3/5 | 1.05× | **5/5** | **1.57×** | `ATTN-004` (`32×8×128×64` FlashAttention-2): **1.98×** (`0.391 ms` vs `0.775 ms`) |
| `matrix` | 16 | 14/16 | 1.15× | **15/16** | **1.26×** | `MAT-DOT-002` (`512²`): **2.40×**; `MAT-DOT-005` (`4096²`): **1.02×** |
| `arithmetic` | 17 | 16/17 | 1.11× | **16/17** | **1.11×** | `ARITH-B-007` (`pow 1024²`): **1.39×**; `ARITH-BC-001`: **1.24×** |
| `indexing` | 4 | 4/4 | 1.09× | **4/4** | **1.11×** | `IDX-001` (`slice 1024²`): **1.21×**; `IDX-004` (gather): **1.13×** |
| `model_mlp` | 5 | 3/5 | 1.05× | **3/5** | **1.05×** | `MLP-INF-001`: **1.18×**; `MLP-INF-005` (`32×128×768` FFN): **1.10×** |
| `reduction` | 6 | 5/6 | 1.06× | **4/6** | **1.04×** | `RED-005` (`32×128×768`): **1.13×**; `RED-001`: **1.11×** |
| `convolution` | 8 | 6/8 | 1.01× | **5/8** | **1.02×** | `CONV-006` (`1×112×112×32` 1×1 MPP): **1.20×**; `CONV-004`: **1.13×** |
| **Overall** | **65** | **55/65 (84.6%)** | **1.15×** | **56/65 (86.2%)** | **1.21×** | **All 8/8 categories faster than MLX** |

### 3-Way Parity: Tlaloc (JVM + PJRT) vs Native Swift MetalHLO vs MLX

On the **56 benchmarks** where MetalHLO's own Swift `mlx-comparison` binary and `MLXBenchmarks` share identical shapes (excluding the 9 mismatched benchmarks noted above):

| Stack | Wins vs MLX (of 56) | Geomean vs MLX | Relative to Native MetalHLO |
|-------|--------------------:|---------------:|----------------------------:|
| MetalHLO Native (Swift, `-O3`) | 52 / 56 | 1.250× | 1.000× |
| **Tlaloc (Kotlin/JVM + FFM + PJRT, `-O3`)** | **49 / 56** | **1.241×** | **0.993× (99.3%)** |

The entire Kotlin → DXIR → StableHLO → Java 25 FFM → PJRT C API → MetalHLO stack adds only **+2.1 µs median** (`-3.9 µs` to `+6.7 µs` IQR) over calling MetalHLO directly from Swift.

## Optimizations Made During Benchmarking

The initial unoptimized Tlaloc `-O3` run measured `1.00×` geomean (36/65 wins). Profiling the gaps against MLX and native MetalHLO surfaced five concrete bottlenecks across Tlaloc and MetalHLO, lifting `-O3` to **`1.21×` geomean (56/65 wins)**:

1. **Default `gpu_only` policy for `PjrtTarget.Metal`** ([`PjrtSession.kt`](../runtime-pjrt/src/jvmMain/kotlin/io/tlaloc/runtime/pjrt/PjrtSession.kt) & MetalHLO `Client.swift`): Stopped PJRTMetalHLO's `.auto` default from routing batched matmuls, MLPs, and convolutions through `HeterogeneousExecutor` (1.5×–2× slower), paired with a safety guard in MetalHLO's `Client.swift` keeping interior-padded (`conv_transpose2d`), grouped/depthwise, dilated, reversed, and 1D/3D convolutions on `IntegratedExecutor` codegen.
2. **Cached `ProcessInfo.processInfo.environment` lookups** (MetalHLO `IntegratedExecutor.swift`, `PJRTExecutable.swift`): Eliminated POSIX `environ` dictionary copies on every kernel dispatch (~25 µs saved per call).
3. **`div(centered, sqrt(var + eps))` LayerNorm fusion** (MetalHLO `Analyzer.swift`): Extended MetalHLO's fused LayerNorm matcher (which previously recognized only JAX's `mul(..., rsqrt(...))`) to also match Tlaloc's `OpKind.LAYERNORM` StableHLO lowering (`NORM-LN-004` dropped from `1.338 ms` → `0.567 ms`, **5.37× faster than MLX**).
4. **NCHW 1×1 pointwise conv MPP GEMM** (MetalHLO `Client.swift`, `CodeGenerator.swift`): Enabled zero-transpose NCHW batch=1 1×1 conv cooperative-tensor GEMM with `BN=128` spatial coalescing (`CONV-006` dropped from `0.258 ms` → `0.163 ms`, **1.20× faster than MLX**).
5. **Direct output buffers for input/constant reshapes** (MetalHLO `StaticMemoryPlanner.swift`): Allowed `kernel_reshape` on function inputs/constants to write straight into caller-owned `MTLBuffer`s instead of copying through the unified slab (`MAT-RSH-001` dropped from `0.259 ms` → `0.173 ms`, **1.07× faster than MLX**).

## Verification

- **Tlaloc:** `:benchmarks:jvmTest` (`TlalocMlxBenchTest`), full `:runtime-pjrt:jvmTest` with `TLALOC_TEST_PJRT_TARGET=metal` (all 238/238 executed tests), `checkKotlinAbi`, and `publishToMavenLocal` — 0 failures.
- **MetalHLO:** `swift test --build-system native --filter "PJRTMetalHLOTests|ZeroAllocExecutionTests|StaticMemoryPlannerTests|O3CorrectnessTests"` — 47/47 tests passed.

## Reproducing

```bash
# Full 65-op comparison at -O3 (collects live MLX baseline automatically)
scripts/mlx-comparison.sh --opt O3

# Full 65-op comparison at -O2
scripts/mlx-comparison.sh --opt O2

# Quick smoke run (3 warmup, 10 timed) or filtered by category / ID
scripts/mlx-comparison.sh --quick --category model_transformer
scripts/mlx-comparison.sh --filter NORM-LN,ATTN
```

If a sibling `../MetalHLO` checkout has a built `mlx-comparison` binary, `scripts/mlx-comparison.sh` uses it to collect the live MLX baseline; otherwise it falls back to [`harness/python/run_mlx_bench.py`](../harness/python/run_mlx_bench.py) (requires `pip install mlx`).
