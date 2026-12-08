# Tlaloc Model Kernel Visualizer

**Break any Tlaloc model down into its compiled operations and hardware kernels, see where every millisecond goes across layers and subsystems, and compare optimizations side by side — offline, in pure Kotlin, with an accelerator-agnostic profiling architecture.**

`:maestro:visualizeModel` turns a Tlaloc serving artifact (`tlaloc-serving.json` + StableHLO MLIR bodies) and optional hardware profiler captures (NVIDIA Nsight Systems `.sqlite` + optional XLA HLO dumps, or Chrome Trace / Google TPU XProf `.trace.json` traces) into a **single, self-contained, zero-CDN HTML report** (or serves it locally via `serve=8765`).

---

## Visual Walkthrough (Qwen4-35B-A3B NVFP4 on NVIDIA DGX Spark / GB10)

All screenshots below are rendered directly from live GB10 Nsight Systems captures of `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` (`qwen4-dflash2-v17`, 40 layers: 30 Gated DeltaNet + 10 Sparse-Indexed Attention, 31.19 GiB weights, 17 compiled StableHLO entries).

### 1. Model Map & Per-Layer Breakdown ("Where All the Kernels Go")

Maps every GPU kernel launch onto the end-to-end model pipeline (`Input & Embed → Gated Residual → Dense GEMM → Gated DeltaNet → Indexer Top-K → Sparse Attention → MoE NVFP4 → XLA Glue / PLE → LM Head & Draft`) and plots a stacked bar for every single layer (`Embed`, `L0..L39`, `LM Head`, `Draft`).

- The repeating **3:1 hybrid architecture** (3 GDN layers followed by 1 Sparse Attention layer) and **PLE layer 1** stand out immediately.
- Clicking any layer bar opens the **Layer Inspector** below with a proportional chronological kernel waterfall, per-kernel launch offsets, source-file pointers (`triton/kernels/*.cu`), grid/block geometry, register count, shared memory, and a one-click **"Zoom GPU Timeline to Layer →"** button.

![Model Map, 40-Layer Stacked Breakdown, and Layer Inspector](images/kernel-visualizer/01-model-map.png)

---

### 2. Interactive GPU Execution Timeline

A 60 FPS zoomable and pannable HTML5 `<canvas>` waterfall (Perfetto / Nsight style) with a full-execution minimap scrubber at the top, layer bracket annotations, search highlighting, and lane-grouping modes (**Stream / Device Core**, **Subsystem**, or **Kernel Origin**).

Clicking any bar populates the **Launch Inspector** with the full demangled signature, exact relative timestamps, gap before launch, grid × block dimensions, registers/thread, shared memory (or VMEM on TPU), CUDA graph / program ID, source file hint, and any accelerator-specific metadata (`extraMetrics`).

![Interactive GPU Timeline zoomed to Layer 3 Sparse Attention](images/kernel-visualizer/02-gpu-timeline.png)

---

### 3. Kernels & Bottlenecks

Combines a clickable **Subsystem Donut**, a proportional **Kernel Time Treemap**, and a searchable/sortable **Aggregated Kernel Table** showing launch counts, total/mean/min/max latency, share bars, grid × block geometry, and diagnostic badges:

- `var` flags kernels with high min/max latency spread (e.g., imbalanced MoE routing or growing KV context across layers).
- Register badges highlight high register-pressure kernels (`>= 240 regs/thread`) that may cap SM occupancy.

![Subsystem Donut, Kernel Treemap, and Bottleneck Table](images/kernel-visualizer/03-kernels-bottlenecks.png)

---

### 4. Static Blueprint & Weights (Works Without a GPU)

Even with **no profiler trace attached**, passing only `artifact=...` parses `tlaloc-serving.json` and streams the StableHLO MLIR bodies (safely skipping multi-megabyte `dense<...>` constant tables) to show:

- **Weight Memory Treemap & Table** broken down by subsystem and dtype (e.g., `MoE 17.14 GiB`, `PLE 10.77 GiB`, `Head/Embed 1.21 GiB`, `GDN 0.96 GiB`, `Draft 523 MiB`).
- **Compiled Serving Entry Ladder** (all 17 decode & prefill buckets, `dot_general` counts, estimated GFLOPs, and `@tlaloc_*` custom-call inventories).
- **Static StableHLO Layer Op Inspector** showing every custom call and matrix multiplication traced directly from `bodies/*.mlir`.

![Static Weight Breakdown, Entry Ladder, and StableHLO Layer Op Inspector](images/kernel-visualizer/04-blueprint-weights.png)

---

### 5. Compare / Diff View (Before vs After)

Bundling two or more profiles automatically unlocks the **Compare / Diff** tab. Below, comparing `v15b` (`901.9 ms` kernels / 2,339 launches) against `v17` (`698.0 ms` kernels / 2,049 launches) on the exact same 8K-context 4K prefill chunk immediately shows:

- **-203.9 ms saved (`1.29×` faster)** and **-290 eliminated launches**.
- Diverging subsystem waterfall: **XLA Elementwise / Glue `-124.7 ms`**, **Sparse Attention `-31.5 ms`**, **MoE `-29.0 ms`**, **Indexer `-10.4 ms`**.
- Kernel-by-kernel `ELIMINATED` / `NEW` / `FASTER` / `SLOWER` attribution (`PrefillKernelF16 → PrefillKernelSparseF16_TQ8`, `GdnChunkRecurrenceKernel → GdnChunkRecurrence32Kernel`, FP32 `sm89_xmma` → BF16 output fusion).

![Before vs After Profile Comparison (v15b vs v17)](images/kernel-visualizer/05-compare-diff.png)

---

## What You Can Do Right Now

### 1. Run from the CLI (`:maestro:visualizeModel`)

```bash
# Static-only inspection (no GPU or profiler trace needed):
./gradlew :maestro:visualizeModel --args="artifact=/path/to/artifact out=build/viz/model.html"

# Multi-profile report (prefill + decode + before/after diff) with local HTTP server:
./gradlew :maestro:visualizeModel --args="artifact=$HOME/.cache/tlaloc-artifacts/qwen4-dflash2-v17/artifact \
  profile=v17-Prefill-8K-chunk:triton/build/profile/qwen4-dflash2-v17-nsys/prefill_p4096_n1.sqlite@tokens=4096 \
  profile=v17-Prefill-28K-chunk:triton/build/profile/qwen4-dflash2-v17-nsys/prefill_p24576_n1.sqlite@tokens=4096 \
  profile=v17-Decode-x1:triton/build/profile/qwen4-dflash2-v17-nsys/decode_p64_n4.sqlite \
  profile=v15b-Prefill-8K-chunk:triton/build/profile/qwen4-dflash2-v15b-nsys/prefill_p4096_n1.sqlite@tokens=4096 \
  out=triton/build/viz/qwen4-v17-kernels.html \
  serve=8765"
```

Supported CLI options:
- `artifact=<dir|tlaloc-serving.json>` — Tlaloc serving artifact directory or manifest file.
- `profile=<label>:<path>[:<xla_dump_dir>][@tokens=<N>][@exec=<idx>][@type=prefill|decode]` — Repeatable; accepts Nsight Systems `.sqlite` captures (with optional `XLA_DUMP=1` HLO dump for exact weight/FLOP/GB/s attribution) **or** Chrome Trace / TPU XProf `.trace.json` / `.json` files.
- `out=<file.html>` — Self-contained HTML output path (zero external JS/CSS/font dependencies).
- `json=<file.json>` — Optional structured JSON export for custom scripts or CI gates.
- `serve=<port>` / `bind=<host>` — Launch a built-in local HTTP server (defaults to `127.0.0.1`; pass `bind=0.0.0.0` to view from another machine over LAN/Tailscale).
- **Deep-linking URL parameters:** `?tab=map|timeline|kernels|blueprint|diff`, `?profile=<idx>`, `?layer=<idx>`, `?zoomLayer=<idx>`, `?theme=dark|light`.

### 2. Call Programmatically from Kotlin

```kotlin
import io.tlaloc.maestro.viz.ModelVisualizer
import io.tlaloc.maestro.viz.NsysProfileReader
import java.nio.file.Path

val bundle = ModelVisualizer.buildBundle(
    artifactPath = Path.of("/path/to/artifact"),
    profiles = listOf(
        NsysProfileReader.ProfileInput(
            label = "Prefill 8K",
            sqlitePath = Path.of("triton/build/profile/qwen4-dflash2-v17-nsys/prefill_p4096_n1.sqlite"),
            tokensProcessed = 4096,
        ),
    ),
)
ModelVisualizer.writeHtml(bundle, Path.of("build/viz/report.html"))
println(ModelVisualizer.formatTextSummary(bundle))
```

---

## Multi-Accelerator Architecture (CUDA, TPU, Metal, ROCm, CPU)

The visualizer is intentionally split into an **accelerator-agnostic core model + UI** and a **pluggable `ProfileReader` SPI** so adding Google TPUs, Apple Metal (MetalHLO), AMD ROCm, or CPU profilers requires zero changes to the HTML UI or bundle schema:

| Component | File | Role |
|---|---|---|
| Core Data Model & `AcceleratorKind` | [KernelVizModel.kt](../maestro/src/jvmMain/kotlin/io/tlaloc/maestro/viz/KernelVizModel.kt) | Defines `AcceleratorKind` (`CUDA`, `TPU`, `METAL`, `ROCM`, `CPU`, `GENERIC`), `Subsystem`, `KernelOrigin`, `KernelLaunch` (including extensible `extraMetrics`), and `VisualizationBundle`. |
| Pluggable Reader SPI & Registry | [ProfileReader.kt](../maestro/src/jvmMain/kotlin/io/tlaloc/maestro/viz/ProfileReader.kt) | `ProfileReader` interface + `ProfileReaderRegistry.register(...)` auto-dispatch + built-in `ChromeTraceProfileReader` (reads TPU XProf / JAX / Perfetto `.trace.json` events, preserving `flops`, `bytes_accessed`, `vmem_bytes`, `mxu_utilization_pct`, and `device_plane`). |
| NVIDIA CUDA Reader | [NsysProfileReader.kt](../maestro/src/jvmMain/kotlin/io/tlaloc/maestro/viz/NsysProfileReader.kt) | Reads Nsight Systems `.sqlite` + optional XLA HLO dumps (`thunk_sequence.txt`, `after_optimizations.txt`), splitting executions at D2H copies and attributing every kernel to its layer and sublayer. |
| Static Artifact & MLIR Analyzer | [ArtifactAnalyzer.kt](../maestro/src/jvmMain/kotlin/io/tlaloc/maestro/viz/ArtifactAnalyzer.kt) | Accelerator-independent parser for `ServingManifest` and StableHLO MLIR bodies (`@tlaloc_*` custom calls, `dot_general` shapes/FLOPs, weight breakdown). |
| Kernel & Weight Classifier | [KernelClassifier.kt](../maestro/src/jvmMain/kotlin/io/tlaloc/maestro/viz/KernelClassifier.kt) | Maps CUDA, TPU (Pallas/Mosaic/MXU/ICI), Metal, XLA fusion, and weight tensor names into unified subsystems and origins. |
| Offline UI Renderer | [KernelVizHtmlRenderer.kt](../maestro/src/jvmMain/kotlin/io/tlaloc/maestro/viz/KernelVizHtmlRenderer.kt) & [visualizer.html](../maestro/src/jvmMain/resources/io/tlaloc/maestro/viz/visualizer.html) | Dynamically adapts axis/table labels to `ProfileRun.accelerator` (`CUDA Stream` / `Regs` / `Smem` on CUDA vs `TPU Core / Plane` / `MXU` / `VMEM` on TPU vs `Metal Queue` / `SIMD` / `TG Mem` on Metal). |

Adding a new native profiler format (for example, a direct TPU `.xplane.pb` protobuf reader) only requires implementing `ProfileReader` and calling `ProfileReaderRegistry.register(MyReader)`.

---

## Roadmap & Potential Next Steps

1. **Google TPU Native XProf Integration (`TpuXPlaneProfileReader`):**
   - Today, `ChromeTraceProfileReader` already ingests TPU XProf `.trace.json` exports (detecting `/device:TPU:*`, Pallas/Mosaic custom kernels, MXU matmuls, VPU fusions, and ICI collectives like `all-reduce` / `all-gather` / `reduce-scatter`).
   - Next: add a native `.xplane.pb` reader (or lightweight protobuf decoder) directly inside `:maestro` to ingest raw `jax.profiler` / PJRT TPU captures without needing a JSON conversion step, surfacing **MXU duty cycle**, **HBM vs VMEM bandwidth**, **ICI/DCN collective overlap**, and **multi-chip SPMD sharding planes** (`Core 0..N`) side by side.
2. **Apple Silicon / MetalHLO Profiling (`MetalTraceProfileReader`):**
   - Map MetalHLO / MPSGraph dispatches, Apple GPU command buffers, SIMD occupancy, and unified-memory bandwidth into the exact same 5-tab UI (`AcceleratorKind.METAL`).
3. **Interactive Roofline Scatter Plot:**
   - Plot every kernel by operational intensity (`FLOPs / byte`) against measured throughput (`TFLOPS`) and hardware ceilings (e.g., GB10 273 GB/s DRAM & FP4/FP8/BF16 tensor ceilings, or TPU v5e/v6e HBM & MXU ceilings) so compute-bound vs memory-bound bottlenecks pop out visually.
4. **HLO Graph & Memory-Lifetime Overlay:**
   - Correlate XLA buffer assignments (`buffer_assignment.txt`) with the timeline to visualize peak temporary activation memory over time (pinpointing exactly which layer causes transient memory spikes).
5. **CI Performance Regression Gates:**
   - Feed `json=<out.json>` into a lightweight diff check that fails a build if any subsystem regresses beyond a configured millisecond or launch-count budget across commits.
6. **Live Triton Streaming Mode:**
   - Optionally connect the local `serve=<port>` UI directly to Triton's `TLALOC_TIMELINE=1` stream to watch live prefill/decode batching, continuous-batching cohorts, and speculative acceptance rates in real time.
