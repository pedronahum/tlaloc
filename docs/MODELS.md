---
description: Every model Tlaloc runs, measured on one NVIDIA DGX Spark — and the Kernel Visualizer that shows where every millisecond goes.
---

# Models

**Every model below runs end to end in Kotlin and XLA on a single NVIDIA DGX Spark
(GB10, 128 GB unified memory) — trained, served, or both. Every number is measured
on that machine against an independent reference (Hugging Face transformers or
vLLM), not claimed.** Tlaloc compiles each checkpoint's decoder into typed
StableHLO graphs, fuses the hot paths into hand-written CUDA kernels, and serves
them through Triton or its own OpenAI-compatible endpoint.

[:material-chart-box: Open the live Kernel Visualizer demo](viz/qwen4-v17-kernels.html){ .md-button .md-button--primary }
[:material-github: pedronahum/tlaloc](https://github.com/pedronahum/tlaloc){ .md-button }

---

## Supported models

<div class="grid cards" markdown>

-   :material-flash: **Qwen4-35B-A3B** — NVFP4 MoE · DFlash2 draft

    ---

    The flagship: 40 hybrid layers (Gated DeltaNet + sparse-indexed attention),
    256 experts, a 256K-context bitpacked indexer, speculative decoding.

    | | |
    |---|---|
    | Decode ×1 | **84–104 tok/s** (TTFT 60 ms) |
    | Peak | **255 tok/s ×8 · 347 tok/s ×16** |
    | Prefill | **6,623 tok/s @4K → 4,937 @256K** |
    | Quality | GSM8K & MATH-500 **10/10**, NIAH **15/15 @250K** |

    Beats TensorFold's published DGX Spark numbers at every concurrency and
    every context length.

    [:material-arrow-right: Performance status](QWEN4_PERFORMANCE.md)

-   :material-repeat: **Sabi-Noema-1.5** — LoopRes R=2 · 27B hybrid

    ---

    Qwen3.8-27B's backbone with a recurrent core: layers 16–47 run **twice**,
    an FP32 router mixes the banked hidden states, pass 2 keeps its own KV and
    state pools.

    | | |
    |---|---|
    | Decode ×1 | bf16 **2.9** · int8 **5.2** · FP8 **5.2 tok/s** |
    | Peak | **12.5 tok/s ×4** (int8) |
    | Long context | 32K prompt: TTFT 114 s |
    | Correctness | gate **47/48** oracle tokens, negative control fails |

    [:material-arrow-right: Work-log](https://github.com/pedronahum/tlaloc/blob/main/docs/work-log/sabi-noema-progress.md)

-   :material-water: **Ripple-65B Preview** — NVFP4 · DFlash2

    ---

    65B with sliding windows, value residual, sandwich norms — and a DFlash2
    draft over 131K contexts.

    | | |
    |---|---|
    | Decode ×1 | **7.2 tok/s** (388 ms/step, AL 2.3) |
    | Quality | GSM8K 5-shot **0.923** (vLLM 0.916) |
    | Context | **131,072**, four streams |
    | Precision | NVFP4 MLP · bf16 attention · FP8 KV |

    [:material-arrow-right: Recipe](https://github.com/pedronahum/tlaloc/blob/main/docs/work-log/ripple-plan.md)

-   :material-school: **TwIL-8B** — Granite · bf16 / NVFP4

    ---

    webAI's reasoning model, served through the Kotlin endpoint; also fine-tuned
    by Tlaloc (the Brooklyn-eats agent beats its teacher).

    | | |
    |---|---|
    | Decode ×1 | bf16 **12.2** · NVFP4 **27.8 tok/s** |
    | Quality | MATH-500 **0.91 / 0.90** (vLLM 0.92) |
    | Context | **131,072**, eight streams |
    | Precision | NVFP4 MLP · FP8 attention + KV |

    [:material-arrow-right: Case study](case-studies/brooklyn-eats.md)

-   :material-eye: **Muse Glimmer 30B** — bf16 / int8 · text only

    ---

    Meta's multimodal model, text decoder: 39 sliding-window layers in windowed
    KV rings, soft-capping, layers without RoPE.

    | | |
    |---|---|
    | Decode ×1 | bf16 **4.1** · int8 **7.1 tok/s** |
    | Correctness | **32/32** greedy ids equal transformers |
    | Context | **32,768**, four sequences |
    | KV memory | 4.1 GiB vs 13.3 GiB full-history (4×32K) |

    [:material-arrow-right: Capabilities](CAPABILITIES.md)

-   :material-chip: **Qwen3.8-27B** — FP8 dense hybrid

    ---

    The dense qwen3_5 backbone (48 Gated DeltaNet + 16 attention layers),
    FP8 weights and KV.

    | | |
    |---|---|
    | Decode ×1 | **15.5 tok/s** (FP8 weights + KV) |
    | Concurrency | four 32K requests batch at once |
    | Quality | long-thinking probe 0.80 (vLLM 0.867) |
    | State | 155 MB per sequence, fixed at any context |

    [:material-arrow-right: Serving architecture](SERVING_ARCHITECTURE.md)

-   :material-infinity: **Inkling-2-Mini** — 26.4B MoE · looped layers

    ---

    Thinking Machines' model: layers 6–17 looped 3×, attention residuals,
    no RoPE, NVFP4/MXFP8 experts.

    | | |
    |---|---|
    | Decode | **19.7 tok/s** (FP8 experts, 8K context) |
    | Correctness | **24/24** greedy ids equal transformers 5.24 |
    | Serving | Triton + endpoint, four conversations |
    | Memory | 53 GiB at 8,192 context |

    [:material-arrow-right: Example](examples/inkling-chat.md)

-   :material-rocket-launch: **Small models** — Qwen3 · TinyLlama · Qwen3.5 MTP

    ---

    The fast lane and the speculative lane.

    | | |
    |---|---|
    | Qwen3-0.6B | **93 tok/s** ×1 (10.7 ms/step) |
    | TinyLlama-1.1B | **46 tok/s** ×1, trained on device |
    | Qwen3.5-0.8B | 3 MTP drafts, chained verify steps |
    | Correctness | ids equal transformers, alone and batched |

    [:material-arrow-right: Getting started](GETTING_STARTED.md)

</div>

!!! info "How these numbers are taken"
    One stream on an idle GPU with a short context unless stated otherwise;
    3-run medians for the step times, closed-loop ladders for concurrency
    (`:maestro:servedSloBench`). Quantized formats are gated against an oracle
    run with the same weight round-trip, and every gate has a negative control
    that must fail. The full tables live in the [README](README.md),
    [CAPABILITIES](CAPABILITIES.md) and each model's work-log.

---

## The Kernel Visualizer — where every millisecond goes

Tlaloc ships a **multi-accelerator Kernel Visualizer** (`:maestro:visualizeModel`):
it breaks any serving artifact down into its compiled operations and hardware
kernels, maps **every GPU kernel launch onto the model pipeline**, and compares
optimizations side by side — offline, in pure Kotlin, as a single self-contained
HTML report with zero CDN dependencies. CUDA, TPU and Metal profiles render in
the same five tabs.

[:material-chart-box: Open the live interactive report](viz/qwen4-v17-kernels.html){ .md-button .md-button--primary }

The demo above is a **real report**, not a mockup: live Nsight Systems captures
of Qwen4-35B-A3B NVFP4 + DFlash2 on the GB10 (17 compiled entries, prefill and
decode, plus a before/after comparison). Zoom the timeline, click any kernel,
switch tabs — it is the same artifact the CLI produces.

### 1 · Model map — every kernel, every layer

Every launch mapped to the pipeline (`Embed → Gated Residual → Dense GEMM →
Gated DeltaNet → Indexer Top-K → Sparse Attention → MoE NVFP4 → XLA Glue / PLE →
LM Head & Draft`), a stacked time bar per layer, and a Layer Inspector with the
chronological kernel waterfall, launch offsets, source-file pointers, grid/block
geometry, registers and shared memory.

![Model map and per-layer breakdown](images/kernel-visualizer/01-model-map.png)

### 2 · GPU timeline — a 60 FPS zoomable waterfall

Perfetto-style canvas with a minimap scrubber, layer brackets, search
highlighting and lane grouping (stream / subsystem / kernel origin). Clicking a
bar opens the Launch Inspector: demangled signature, timestamps, gap before
launch, grid × block, registers/thread, shared memory, program ID.

![Interactive GPU timeline](images/kernel-visualizer/02-gpu-timeline.png)

### 3 · Kernels & bottlenecks

Subsystem donut, kernel-time treemap, and a sortable table with launch counts,
total/mean/min/max latency, share bars and diagnostic badges (`var` for high
latency spread, register-pressure flags).

![Kernels and bottlenecks](images/kernel-visualizer/03-kernels-bottlenecks.png)

### 4 · Static blueprint — works without a GPU

From the artifact alone: weight memory by subsystem and dtype, the compiled
entry ladder with `dot_general` counts and estimated GFLOPs, and the StableHLO
op inspector tracing every custom call from the MLIR bodies.

![Static blueprint and weights](images/kernel-visualizer/04-blueprint-weights.png)

### 5 · Compare / diff — before vs after

Two profiles unlock the diff tab: milliseconds saved, speedup factor, launches
eliminated, diverging subsystem waterfalls, and kernel-by-kernel
`ELIMINATED / NEW / FASTER / SLOWER` attribution. The screenshot compares v15b
(901.9 ms, 2,339 launches) against v17 (698.0 ms, 2,049): **−203.9 ms, 1.29×
faster, −290 launches**.

![Before/after comparison](images/kernel-visualizer/05-compare-diff.png)

### What the visualizer measures

| Group | Stats |
|---|---|
| **Per layer** | kernel time stacked by subsystem, for every layer (`Embed`, `L0..Ln`, `LM Head`, `Draft`); chronological kernel waterfall with launch offsets |
| **Per kernel** | launch count, total / mean / min / max latency, share of step, grid × block geometry, registers per thread, shared memory (VMEM on TPU, TG mem on Metal), demangled signature, source-file hint, gap before launch, CUDA graph / program ID |
| **Subsystems** | donut + treemap shares: Gated DeltaNet, attention, MoE, indexer, residual streams, XLA glue, embed/head, draft |
| **Diagnostics** | `var` badge for high min/max spread (imbalanced routing, growing KV), register-pressure badges (≥ 240 regs/thread caps occupancy) |
| **Weights & blueprint** | weight memory by subsystem and dtype, compiled entry ladder (buckets, `dot_general` counts, estimated GFLOPs), `@tlaloc_*` custom-call inventory, static StableHLO op inspector |
| **With XLA dumps** | exact bytes accessed and FLOPs per kernel → GB/s and TFLOPS attribution |
| **Compare / diff** | ms saved, × speedup, launches eliminated, per-subsystem deltas, per-kernel `ELIMINATED / NEW / FASTER / SLOWER` |
| **Accelerators** | CUDA (Nsight `.sqlite`), TPU (XProf / Chrome traces: MXU utilization, VMEM, ICI collectives), Metal — same UI, adapted labels |

[:material-book-open: Full visualizer guide](KERNEL_VISUALIZER.md){ .md-button }

---

## Serve one yourself

```bash
git clone https://github.com/pedronahum/tlaloc && cd tlaloc
./gradlew :examples:triton-llm:run     # export, serve and chat with Qwen3-0.6B
```

The [serving runbook](SERVING_RUNBOOK.md) covers the bigger models, the
[getting-started guide](GETTING_STARTED.md) the library, and
[examples](examples/index.md) the training side.
