<div align="center">
<img src="docs/images/tlaloc_logo.svg" alt="Tlaloc logo: a rain cloud raining three drops joined as a graph" width="180">

# Tlaloc

**Compile-time automatic differentiation and GPU serving for Kotlin**

[![build](https://github.com/pedronahum/tlaloc/actions/workflows/build.yml/badge.svg)](https://github.com/pedronahum/tlaloc/actions/workflows/build.yml)
[![Maven Central](https://img.shields.io/maven-central/v/io.github.pedronahum/tlaloc-core)](https://central.sonatype.com/namespace/io.github.pedronahum)
[![docs](https://img.shields.io/badge/docs-pedronahum.github.io%2Ftlaloc-2f7f8c)](https://pedronahum.github.io/tlaloc/)

[**Transformations**](#transformations)
| [**Training**](#training)
| [**Serving**](#serving)
| [**Install**](#installation)
| [**Examples**](examples/)
| [**Changelog**](CHANGELOG.md)
| [**Docs**](https://pedronahum.github.io/tlaloc/)

</div>

## What is Tlaloc?

Tlaloc is a Kotlin library for differentiable array programs. A K2 compiler
plugin turns `grad { }` into gradient code at compile time. Tensors carry their
rank, dtype and axis names in the Kotlin type. Programs lower to
[StableHLO](https://openxla.org/stablehlo) and run on NVIDIA GPUs through
[PJRT](https://openxla.org/xla/pjrt) or [IREE](https://iree.dev), on
**Apple-silicon GPUs through [MetalHLO](https://github.com/pedronahum/MetalHLO)**
([below](#apple-silicon-gpus-metal)), or on the CPU through a reference interpreter.

<!-- doc-test: readme-first-gradient -->

```kotlin
import io.tlaloc.autograd.grad
import io.tlaloc.core.*
import io.tlaloc.core.ops.*

fun main() {
    // Rewritten at compile time: d/dA sum(A·A) = 1·Aᵀ + Aᵀ·1
    val g = grad { a: DTensor<Rank2<Sym, Sym>, F32> -> (a matmul a).sum().toFloat() }

    val a = Tensors.f32Matrix<Sym, Sym>(2, 2, floatArrayOf(1f, 2f, 3f, 4f))
    println(g(a).hostF32().toList())   // [7.0, 11.0, 9.0, 13.0]
}
```

`grad { f }` returns a plain Kotlin function that runs on the JVM over host tensors,
with no tape and no tracing. To run on a GPU, `capture` traces the model once at run
time and differentiates the traced graph
([HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)). A model compiled for serving is a directory of StableHLO plus weights;
serving it needs a PJRT plugin and a GPU driver, not a JVM.

This is an alpha, `0.1.0-alpha06`. APIs can change between alphas without a
deprecation cycle ([COMPATIBILITY.md](docs/COMPATIBILITY.md)).

### Contents

* [Transformations](#transformations)
* [Typed tensors](#typed-tensors)
* [Training](#training)
* [Serving](#serving)
* [Supported platforms](#supported-platforms)
* [Installation](#installation)
* [Sharp edges](#sharp-edges)
* [Examples](#examples)
* [Documentation](#documentation)

## Transformations

Each transformation takes a lambda and returns a function. The compiler plugin
builds the derivative when your code compiles.

### Reverse mode: `grad`

<!-- doc-test: readme-grad-scalar -->

```kotlin
val df = grad { x: Float -> x * x * x }
df(2f)                                    // 12.0

val dfdxy = grad2 { x: Float, y: Float -> x * y + x }
```

`grad2` and `grad3` take two and three arguments. `valueAndGrad` returns the
value too.

### Forward mode and higher order

<!-- doc-test: readme-forward-mode -->

```kotlin
val f   = jvp { x: Float -> x * x * x }
f(2f, 1f)                                 // 12.0, the directional derivative

val j = jacobian { x: DTensor<Rank1<Sym>, F32> -> x * x }                   // diag(2x)
val h = hessian  { x: DTensor<Rank1<Sym>, F32> -> (x * x).sum().toFloat() } // 2·I
```

`vjp` and `jacobianReverse` are also available, and the transformations nest.

### Batching: `vmap` (experimental)

<!-- doc-test: readme-vmap -->

```kotlin
// one gradient of w1 per example; w1 and w2 are shared by every example
val g1 = vmap2(batchAxis(Batch), Batched, Batched) { x: X, y: Y ->
    grad { w: W1 -> crossEntropyLoss((x matmul w).tanh() matmul w2, y).toFloat() }(w1)
}
g1(xs, ys)  // DTensor<Rank3<Named<Batch, Sym>, Named<Feature, Sym>, Named<Hidden, Sym>>, F32>
```

`vmap` writes the batched function at compile time. The batch axis is a named axis in
the type, so a batch of another axis does not compile. `grad { vmap { } }`
differentiates a batched loss; `vmap2` shares or batches each of two arguments.
[`examples/per-example-gradients`](examples/per-example-gradients/) computes
per-example gradient norms. → [design/vmap.md](docs/design/vmap.md)

### Double precision

`grad {}` programs run in F64: literals, captured `Double`s and inputs are never
rounded to F32, and F32 and F64 never mix implicitly (mixing them is a compile error
at the call). `capture`, `:nn` training, bounded programs and IREE are F32 only and
refuse F64 by name.

<!-- doc-test: readme-linalg-f64 -->

```kotlin
val g = grad { k: DTensor<Rank2<Sym, Sym>, F64> -> k.logDetSpd().toDouble() }   // K⁻¹
val h = hessian { k: DTensor<Rank2<Sym, Sym>, F64> -> k.logDetSpd().toDouble() } // matches JAX x64 to 1e-11
```

[`examples/gaussian-process`](examples/gaussian-process/) fits a Gaussian process in F64.

### Loops, branches and custom rules

`if`, `when` and `for` loops inside the lambda are differentiated.
[`examples/differentiable-physics`](examples/differentiable-physics/)
differentiates a 38-step Euler integrator. `customVjp`, `customJvp` and
`customVjpJvp` supply your own derivative for a function.

The lambda can use values declared outside it. Compile-time constants are
folded in; other values become parameters of the generated function. A lambda
the plugin cannot differentiate is a compile error that names the reason.

### Read the derivative

```kotlin
tlaloc {
    dumpGradSource.set(true)                                   // print it
    dumpGradSourceDir.set(layout.buildDirectory.dir("grads"))  // one .kt per lambda
}
```

The plugin prints the derivative of a scalar `grad {}` as Kotlin source; a tensor
`grad {}` prints a note saying why it cannot, and the capture route prints through
`step.gradSource()`. That source compiles without the plugin and returns the same bits
as the compiled gradient.
[`examples/readable-gradients`](examples/readable-gradients/) checks this at 7
points. → [READABLE_REVERSE.md](docs/READABLE_REVERSE.md)

## Typed tensors

<!-- doc-test: readme-named-contract -->

```kotlin
val activations: DTensor<Rank2<Named<Batch, Sym>, Named<SeqLen, Sym>>, F32> = Tensors.f32Zeros(2, 3)
val weights:     DTensor<Rank2<Named<SeqLen, Sym>, Named<Hidden, Sym>>, F32> = Tensors.f32Zeros(3, 4)

val hidden = activations contract weights   // compiles: both have SeqLen
```

With a `Hidden × Hidden` weight the call does not compile. Shape and
differentiability errors are reported at the call's file, line and column.
For what is checked at compile time vs. run time (including `flatten`, `reshape`,
and dynamic runtime sizes), see [SHAPE_CHECKS.md](docs/SHAPE_CHECKS.md) and
[`examples/shape-checks`](examples/shape-checks/).
→ [`examples/named-indices`](examples/named-indices/)

An axis can carry an upper bound (experimental):

<!-- doc-test: readme-bounded-axis -->

```kotlin
object MaxSeq : DimBound(4096)

val x = Tensors.f32Zeros<Named<SeqLen, Bounded<MaxSeq>>, Sym>(5000, 64)  // compile error: 5000 > 4096
```

A program over bounded axes runs at any size up to the bound, and exports as
one program per bucket, so a server or a training loop compiles once per
bucket instead of once per length.
→ [design/bounded-dims.md](docs/design/bounded-dims.md)

| | |
|---|---|
| dtypes | F32, F64, I32, BF16 (I8 for quantized serving weights); `grad {}` differentiates F32 and F64 |
| Ops | elementwise, broadcasting, reductions, shape ops, matmul, conv2d, pooling, softmax, embedding, losses, batch norm |
| Special functions | `lgamma`, `digamma`, `polygamma`, `integral` |
| Linear algebra | `cholesky`, `triangularSolve`, `solveSpd`, `logDetSpd`, `invSpd`, `solve`, `det`, `qrQ`/`qrR`, `eighValues`/`eighVectors`; rank 2; gradients and Hessians tested |
| Random numbers | stateless threefry-2x32; keys, `split`, `foldIn` and uniforms are bit-exact with JAX under `jax_threefry_partitionable=False` (not JAX's default stream); normals are Box-Muller, unlike JAX's |
| Sparse | rank-2 CSR, sparse × dense matmul under `grad` (CPU only) |

## Training

`:nn` has immutable layers and pure optimizers: a training step returns a new
model and a new optimizer state.

<!-- doc-test: readme-training -->

```kotlin
val keys = RandomKey.fromSeed(7).split(2)
val model0 = Sequential(Dense(2, 16, keys[0]), ReluLayer, Dense(16, 1, keys[1]))

val step = capture(model0, listOf(x), name = "mlp") { prediction ->
    val residual = prediction - prediction.constant<Shape>(targets, intArrayOf(n, 1))
    (residual * residual).mean()
}

val optimizer = Adam(learningRate = 0.02f)
var model = model0
var state = optimizer.initialState()
repeat(60) {
    val out = step.run(model, listOf(x))   // loss and gradients
    val (nextModel, nextState) = optimizer.step(model, out.gradients, state)
    model = nextModel; state = nextState
}

saveCheckpoint(path, model, optimizer, state)   // one safetensors file
```

| | |
|---|---|
| Layers | Dense, Conv2d, MaxPool, AvgPool, BatchNorm, Dropout, Embedding, EmbeddingBag, GRU, Flatten |
| Transformers | LayerNorm, RMSNorm, RoPE, MultiHeadAttention (causal, grouped-query), SwiGLU, TransformerBlock, CausalLM; gradients match PyTorch to 2.4e-6. MixtureOfTopKAttention (MiTA: landmark queries, top-k routed keys); MixtureOfExperts (top-k routed SwiGLU experts as ragged dots, trainable) |
| Losses | crossEntropy (with oneHot targets or ids), the LM head's cross-entropy in chunks, distillationLoss (soft targets from teacher logits, the gradient kept accurate as the student nears the teacher), lmHeadSparseCrossEntropy (the chunked LM head against sparse soft targets: a teacher's top-k and the true token per position; equal to torch to 1e-7) |
| Optimizers | SGD, Momentum, RMSprop, Adam, AdamW |
| Also | learning-rate schedules, gradient clipping, bf16 mixed precision, checkpoints that resume bit for bit |
| On the GPU | [`examples/gpu-training`](examples/gpu-training/): 600 Adam steps in 2.02 s on a GB10, 98.0 % held-out accuracy; [`examples/mnist`](examples/mnist/): 93.66 % on MNIST |
| Hugging Face models | `HfCausalLm` reads a Llama, Qwen3, Granite (TwIL-8B) or Ripple checkpoint into a `CausalLM` and writes one back; [`examples/fine-tune`](examples/fine-tune/) fine-tunes Qwen3-0.6B on the GPU |
| LoRA | `Lora.apply` adds adapters to the layers PEFT's `target_modules` names select, `capture(..., Lora.frozen)` trains them with the base frozen, `HfLoraAdapter` reads and writes PEFT's adapter files, `Lora.merge` folds them in for serving; [`examples/lora-finetune`](examples/lora-finetune/) trains Qwen3-0.6B on the GPU, AdamW in the compiled step, at about 0.1 s a step |
| Inkling 2 | `InklingLoop` runs Thinking Machines' [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B MoE, layers 6-17 looped 3 times, attention residuals, no RoPE, NVFP4 and MXFP8 experts) as a trace: a forward, a prefill and a decode step, compiled through PJRT. On a tiny checkpoint it matches transformers, gradients included (`InklingLoopTest`, `PjrtInklingTest`); the released checkpoint on a GB10 generates 24 of 24 greedy tokens equal to transformers 5.24.0. Chat template, tokenizer and output parser (reasoning, answer, tool calls) in Kotlin. `InklingModel` runs it in a JVM with its experts kept in FP8 on the device (19.7 tokens/s decode, 53 GiB at an 8,192-token context); `InklingServingExport` writes it for the Triton backend, four conversations in their own state slots behind `tlaloc-endpoint` ([`examples/inkling-chat`](examples/inkling-chat/)) → [work-log/inkling-plan.md](docs/work-log/inkling-plan.md) |
| Sabi-Noema-1.5 | The decode graph runs [sabicap/sabi-noema-1.5](https://huggingface.co/sabicap/sabi-noema-1.5) (Qwen3.8-27B with a **LoopRes** recurrent core: layers 16-47 run twice, an FP32 router mixing the banked hidden states before each second-pass superblock, per-pass KV and Gated DeltaNet states). The `loopres_adapter/` side-car is read with the checkpoint (`LoopResConfig`, refused by name beyond the implemented schedule); on a tiny fixture the greedy ids equal the oracle's and every logit is within 4.8e-7 on the host and 1e-3 on the GPU (`HfSabiNoemaParityTest`, `PjrtSabiNoemaParityTest`), the released 55 GB checkpoint's 1,184 tensors all map (`HfSabiNoemaCheckpointTest`) and its greedy output on the GB10 matches the transformers-driven oracle's 47 of 48 tokens (`PjrtSabiNoemaRealParityTest`, bf16), and `HfServingExport` writes it with the second pass's pools (`LoopResArtifactExportTest`). Its Qwen3.5/3.8 chat template renders in Kotlin (`ChatTemplate.QWEN35`, 126 golden chats), tokenizer included (`GoldenTest.sabiNoema`, 1,125 checks) → [work-log/sabi-noema-progress.md](docs/work-log/sabi-noema-progress.md) |
| Teacher scoring | `TeacherScorer` (`:runtime-pjrt`) gives every position's top-k next tokens and log-probabilities under a checkpoint quantized as its serving export is, in the calling JVM: Ripple-65B NVFP4 scores at 119 tokens/s on a GB10, for distillation |
| Tokenizers | `HfTokenizer` (`:tokenizer`) reads a checkpoint's `tokenizer.json` and gives the ids, decoded text and chat prompts transformers gives, for Qwen3, Qwen3.5, Qwen4, Muse Glimmer, Ripple, TwIL-8B, Inkling 2, Sabi-Noema-1.5 (the Qwen3.5/3.8 template), TinyLlama, GPT-2 and Gemma 4 |

## Serving

> **→ [The models page](https://pedronahum.github.io/tlaloc/models/)** — every supported
> model with its measured numbers, and a live, interactive Kernel Visualizer demo
> (real GB10 Nsight captures of Qwen4-35B-A3B: where every kernel goes, millisecond by
> millisecond).

Kotlin reads a Hugging Face checkpoint and writes a serving artifact: StableHLO
prefill and decode programs, the weights as safetensors, and a manifest. Three
runtimes load it without a JVM, and one inside the JVM — **for a v1/v2 artifact**.
The Python runtime reads only `tlaloc-serving-v1` and `-v2` and refuses a later
schema by name (a v3 gets a message naming its windowed KV pool); the vLLM plugin
shares that gate; `ServingModel` refuses windowed and quantized KV. Only Triton
loads a v3 or later artifact. All four compile it with a PJRT plugin.
`:runtime-pjrt:runtimeParity` prints what each runtime actually says about a given
artifact, so the boundary is an observation rather than a claim:

    ./gradlew :runtime-pjrt:runtimeParity --args="<artifactDir> [<artifactDir> ...]"

| Runtime | What it is |
|---|---|
| NVIDIA Triton | `libtriton_tlaloc.so`, a Triton backend. HTTP and gRPC, Triton's sequence batcher, KV cache held by the backend. → [triton/](triton/README.md) |
| vLLM | a vLLM platform plugin; `LLM.generate()` runs a Tlaloc artifact |
| Python | a small runtime that calls the PJRT C API through ctypes, with no JAX, PyTorch or NumPy |
| The JVM itself | `ServingModel` (`:runtime-pjrt`) loads the artifact in the calling JVM, with plain-Java signatures: [`examples/java-inference`](examples/java-inference/) serves a fine-tuned Qwen3-0.6B from Java at about 15 ms a token, [`examples/spark-inference`](examples/spark-inference/) inside a Spark map function |

**Models.** TinyLlama and Qwen3-0.6B generate the same greedy token ids as Hugging Face
transformers on the real checkpoints; Muse Glimmer matches 31 of 32, and the 32nd is where
two transformers runs differ. Ripple and TwIL match transformers on tiny
checkpoints; their real checkpoints were compared with vLLM. Sabi-Noema-1.5 (Qwen3.8-27B
with the LoopRes recurrent core) matches its oracle on a tiny checkpoint on the host and
the GPU; on the released 55 GB checkpoint its GB10 greedy output matches the
transformers-driven oracle's 47 of 48 tokens (bf16), and all 1,184 tensors map and export
with the second pass's pools. Step times are one stream on
an idle GPU with a short context.

| Model | Weights | Decode step (GB10, Triton) |
|---|---|---|
| [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | f32 | 21.7 ms |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | bf16 | 10.7 ms |
| [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B), text only | bf16, 53 GB | 244 ms |
| Muse Glimmer 30B, text only | int8 (opt-in), 29 GB | 140 ms |
| [Ripple-65B Preview](https://www.ricursive.com/ripple) with DFlash2, 15 drafts | NVFP4 MLP, bf16 attention, 65 GB | 388 ms, 7.2 tokens |
| [Qwen4-35B-A3B](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with DFlash2, 7 drafts | NVFP4 MoE/heads/PLE, FP8 attn/KV, 32 GB | 27.9 ms, 2.3–2.9 tokens (**84–104 tok/s** ×1, **255 tok/s** ×8, **345–347 tok/s** ×16; **6,623 → 4,937 tok/s** prefill 4K–256K) |
| [TwIL-8B](https://huggingface.co/webAI-Official/TwIL-8B) | bf16, 17 GB | 82 ms |
| TwIL-8B | NVFP4 MLP, FP8 attention, 6.5 GB | 36 ms |
| [Sabi-Noema-1.5](https://huggingface.co/sabicap/sabi-noema-1.5) (LoopRes R=2) | bf16, 55 GB | 347 ms (**2.9 tok/s** ×1; prefill 786 ms for 64 tokens — the core's weights read twice, memory-bound) |
| Sabi-Noema-1.5 (LoopRes R=2) | int8 linears, bf16 rest, 28 GB | 193 ms (**5.2 tok/s** ×1, **12.5 tok/s** ×4; prefill 995 ms — dequantization overhead in the dense GEMMs; 32K context: TTFT 114 s, TPOT p99 284 ms) |
| Sabi-Noema-1.5 (LoopRes R=2) | FP8 linears + FP8 KV, 28 GB | 193 ms (**5.2 tok/s** ×1; prefill 833 ms — native FP8 GEMMs; decode ties int8, memory-bound) |
| Sabi-Noema-1.5 (LoopRes R=2) | NVFP4 + FP8 KV, 21 GB | 141 ms (**7.0 tok/s** ×1, **16.0 tok/s** ×4 — ~270 GB/s, the bandwidth ceiling; 2.4× bf16) |
| Qwen3.8-27B | NVFP4 + MTP(3 drafts), FP8 KV, 21 GB | 49 ms (**20.4 tok/s** ×1, ~2.4 tokens accepted per verify; 4.7× bf16) |
| TwIL-8B | NVFP4 MLP, FP8 attn+KV, 6.5 GB | 43 ms (**23 tok/s** ×1, **53 tok/s** ×4) |
| Ripple-65B Preview | NVFP4 MLP, FP8 attn+KV, DFlash2 | 22.8 ms p50 accepted (**11.2 tok/s** ×1 amortized, 7.0 ×4; 100% greedy agreement with the bf16-attention config) |

**Qwen4-35B-A3B** (40-layer hybrid Gated DeltaNet + sparse-indexed attention, 4-stream gated residuals, per-layer n-gram memory / PLE, 256-expert MoE, DFlash2 speculative decoding) runs end to end in Kotlin + XLA + Tlaloc's CUDA custom calls on a single NVIDIA DGX Spark (GB10), passing **10/10** on the GSM8K/MATH quality gate and **15/15** Needle-in-a-Haystack up to **250K tokens**. In sampled decode (`temp=0.7, top_k=20`, thinking on) Tlaloc outperforms published TensorFold numbers across ×1–×16 concurrency (**83.8–84.2 tok/s** prose ×1, **103.5 tok/s** code ×1, **255.5 tok/s** prose ×8 beating TensorFold MTP's 231.4, **345–347 tok/s** aggregate at ×16, **60 ms** TTFT); prefill reaches **6,623 / 6,418 / 6,247 / 6,033 / 5,764 / 5,522 / 4,937 tok/s** across **4K–256K** (**3.46×** over baseline, beating TensorFold at every single length from 4K through 256K). → [QWEN4_PERFORMANCE.md](docs/QWEN4_PERFORMANCE.md)

**Model Kernel Visualizer (`:maestro:visualizeModel`):** Break any serving artifact and profiler capture (NVIDIA Nsight Systems `.sqlite` + optional XLA HLO dumps, or TPU XProf / Chrome Trace `.trace.json` via a pluggable `ProfileReader` SPI) into an offline, interactive HTML report mapping every kernel to its layer, subsystem, timeline, bottlenecks, and before/after diffs. → [KERNEL_VISUALIZER.md](docs/KERNEL_VISUALIZER.md)

[![Tlaloc Model Kernel Visualizer — Qwen4-35B-A3B Layer Map](docs/images/kernel-visualizer/01-model-map.png)](docs/KERNEL_VISUALIZER.md)

Muse Glimmer runs contexts up to 32,768 tokens and several sequences at once. A
31,744-token prompt prefills in 62 s. Int8 weights keep its fixture answers and
change perplexity from 5.610 to 5.602. Ripple scores 0.921 to 0.923 on GSM8K 5-shot (vLLM: 0.916, about one standard error lower) and serves
four streams at 33 tokens/s in total. TwIL-8B, a Granite reasoning model, scores 0.91 on
MATH-500's first 100 problems in bf16 and 0.90 in NVFP4 (vLLM bf16: 0.92), and 99.5 % of the tokens
Tlaloc generates in bf16 are vLLM's own greedy choice, the rest within a bf16 rounding of it.

**Serving features:** paged attention; sliding-window layers whose KV cache is
bounded by the window; chunked and batched prefill; KV cache updated in place;
continuous batching of decode steps; CUDA shared-memory inputs and outputs;
dynamic batching for stateless models; speculative decoding with MTP heads and
DFlash2 drafts; requests cancelled when their client goes away.

**OpenAI-compatible endpoint** (`:endpoint`, Kotlin): chat and completions over a
model in Triton, chat templates and tokenization in Kotlin, reasoning and tool calls
parsed for Ripple and TwIL-8B, prefix reuse across turns. → [triton/README.md](triton/README.md#the-openai-compatible-endpoint)

[`examples/triton-llm`](examples/triton-llm/) exports Qwen3-0.6B, starts Triton
and streams a chat answer in one script.

**Programs with bounded axes** (experimental) export as one StableHLO program
per bucket and a manifest. The Python runtime and Triton pad each request to
the smallest bucket that holds it: 200 requests of lengths 1..512 compile 6
programs instead of 163.
→ [SERVING_ARCHITECTURE.md](docs/SERVING_ARCHITECTURE.md)

## Supported platforms

|  | Linux aarch64 | Linux x86_64 | macOS arm64 | Windows |
|---|---|---|---|---|
| Build, library, CPU interpreter | ✅ | ✅ | ✅ | not tested |
| NVIDIA GPU (PJRT) | ✅ | expected, not tested | n/a | not tested |
| Triton serving | ✅ | expected, not tested | n/a | n/a |
| Google TPU | written, never run | written, never run | n/a | n/a |
| Apple GPU (PJRT via [MetalHLO](https://github.com/pedronahum/MetalHLO)) | n/a | n/a | ✅ (f64 runs as f32) | n/a |
| Cerebras WSE simulator (PJRT via [CerebrasStableHLO](https://github.com/pedronahum/CerebrasStableHLO)) | n/a | n/a | work in progress (f64 runs as f32) | n/a |

NVIDIA results come from one machine, an NVIDIA GB10 (Blackwell, aarch64); Metal
results from an Apple M-series Mac. CI builds and tests the library on the three
operating systems in the table, with no GPU. → [CAPABILITIES.md](docs/CAPABILITIES.md)
lists every capability and the test that certifies it.

### Apple-silicon GPUs (Metal)

Tlaloc runs on the GPU of an Apple-silicon Mac through
[MetalHLO](https://github.com/pedronahum/MetalHLO)'s PJRT plugin: the same
StableHLO programs, the same `PjrtSession` API, `PjrtTarget.Metal` as the target
(with automatic GPU selection via `PjrtBinaries.defaultGpuTarget` / `PjrtBinaries.gpuAvailable`).
On Apple M5 Pro (macOS 26.6.2, Metal 4 MPP), the `runtime-pjrt` device suite — training
steps, rematerialization and chunked LM-head memory savings (2.2×–3.1× lower peak device
memory), linear algebra, `vmap`, RNG, paged attention, MoE (`chlo.ragged_dot`), FP8 KV
caches, NVFP4 embeddings, Inkling speculative decode, Qwen4-Exp/MTP, and StableHLO token
sampling (`chlo.top_k`, `stablehlo.if`) — passes **238 of 238 executed tests** (0 failures,
131 skipped for CUDA/TPU/multi-device/on-demand benchmarks). No CI lane runs it.

Measured on Apple M5 Pro with MetalHLO's release PJRT plugin (`-O2` default, Metal 4 MPP):
- [`examples/training-step-on-device`](examples/training-step-on-device/) (2-layer CausalLM,
  311,936 params, batch 4×16, parity ≤ `2.0e-6` over 10 steps): **1.30 ms/step** with
  on-device donated AdamW (**437.8× faster** than the 569.55 ms host JVM interpreter;
  2.08 ms/step / **273.6×** with host AdamW).
- [`examples/gpu-training`](examples/gpu-training/): 600 full-batch Adam steps in **0.563 s**
  (`0.94 ms/step`, `6.0e-8` relative diff vs interpreter, 98.5% held-out accuracy).
- `BenchRegistry` (`-O2` custom Metal/MPP pipeline vs `-O0` MPSGraph): **1.94× faster** on
  `log_softmax_cross_entropy_grad_256x32k` (`3.18 ms` vs `6.18 ms`) and **1.76× faster** on
  `causal_lm_device_adamw_step` (`1.28 ms` vs `2.25 ms`), with 33.5 MB lower peak device memory.
- **65-op Tlaloc vs MLX benchmark** ([`docs/METALHLO_VS_MLX.md`](docs/METALHLO_VS_MLX.md),
  `scripts/mlx-comparison.sh`, 100% 1:1 shape parity): **1.21× geomean faster than MLX**
  at `-O3` (**56/65 wins**, winning all 8/8 categories; **1.15×** / 55/65 wins at `-O2`),
  reaching **99.3%** of native Swift MetalHLO speed (**+2.1 µs** median JVM/FFM/PJRT overhead).

```bash
git clone https://github.com/pedronahum/MetalHLO.git   # next to your tlaloc checkout
cd MetalHLO && swift build -c release --product PJRTMetalHLO
```

<!-- doc-test: readme-metal -->

```kotlin
PjrtSession(target = PjrtTarget.Metal).use { session ->
    val out = session.runOn(fn, inputs)
}
```

The plugin is resolved automatically from a sibling `MetalHLO` checkout, a Python venv,
or `METALHLO_PLUGIN_PATH` ([GETTING_STARTED.md](docs/GETTING_STARTED.md#the-metalhlo-plugin-apple-silicon)).
Pass `CompileOptions(optimizationLevel = CompileOptions.EffortLevel.O3)` (or set
`METALHLO_OPT_LEVEL=O3`) to enable aggressive O3 passes (including Metal 4 MPP
FlashAttention-2), and pair with `PjrtExecutableCache` for v2 on-disk executable caching.
Run the device suite on Metal with
`TLALOC_TEST_PJRT_TARGET=metal ./gradlew :runtime-pjrt:jvmTest`.
Metal has no double precision, so f64 programs compute in f32.

### Cerebras Wafer-Scale Engine (work in progress)

Tlaloc also runs on the Cerebras SDK's simulator of the Wafer-Scale Engine (WSE);
nothing has run on wafer hardware. It goes through the PJRT plugin of
[CerebrasStableHLO](https://github.com/pedronahum/CerebrasStableHLO), with
`PjrtTarget.Cerebras` as the target. The plugin lowers each StableHLO program
to CSL through [CerebrasHLO](https://github.com/pedronahum/CerebrasHLO), its
compiler for the wafer, and compiles it with `cslc`.

> **Work in progress.** CerebrasStableHLO and CerebrasHLO are not public yet;
> they will be made public soon. Until then the links above do not resolve.

Status of the `runtime-pjrt` device suite on the simulator: at the last full
run, 134 tests passed, 68 were skipped and 11 failed (Metal: 147 passed, 66
skipped). Two of the five failing classes, GatedDeltaOps and
BlockwisePagedAttention, have since been fixed by spreading a computation that
is too big for one processing element over a group of them. The other three
(MoeExperts, Qwen35MoeParity, CausalLmTraining) still fail with typed compile
errors about scale; no wrong result has been measured. The simulator is slow:
a test class takes minutes, and the biggest take hours.

```bash
# CerebrasStableHLO and CerebrasHLO checked out next to your tlaloc checkout,
# plus the Cerebras SDK in a Lima VM named cs_sdk
cd CerebrasStableHLO && cmake -G Ninja -B build \
  -DMLIR_DIR=/opt/homebrew/opt/llvm/lib/cmake/mlir \
  -DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm && cmake --build build
```

<!-- doc-test: readme-cerebras -->

```kotlin
PjrtSession(plugin = PjrtBinaries.requireCerebrasPlugin("app"), target = PjrtTarget.Cerebras).use { session ->
    val out = session.runOn(fn, inputs)
}
```

The plugin is found next to the checkout, or through
`CEREBRASSTABLEHLO_PLUGIN_PATH`
([GETTING_STARTED.md](docs/GETTING_STARTED.md#the-cerebrasstablehlo-plugin-cerebras-wafer-scale-engine)).
Set `CEREBRASSTABLEHLO_BACKEND=simulator` to run on the wafer simulator; without
it the plugin runs a host interpreter. Run one device test class with
`CEREBRASSTABLEHLO_BACKEND=simulator TLALOC_TEST_PJRT_TARGET=cerebras ./gradlew :runtime-pjrt:jvmTest --tests <class>`.
The WSE has no double
precision, so f64 programs compute in f32.

## Installation

From Maven Central. The Gradle plugin is also on Maven Central, not on the
Gradle Plugin Portal, so `pluginManagement` needs `mavenCentral()`.

```kotlin
// settings.gradle.kts
pluginManagement { repositories { mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement { repositories { mavenCentral() } }
```

```kotlin
// build.gradle.kts
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    kotlin("jvm") version "2.4.20"
    id("io.github.pedronahum.tlaloc") version "0.1.0-alpha06"  // makes `grad { }` compile-time
    application
}
kotlin {
    jvmToolchain(25)                                     // to BUILD
    compilerOptions { jvmTarget.set(JvmTarget.JVM_21) }  // to RUN on JDK 21
}
java {                                                   // Java tasks match Kotlin's target
    sourceCompatibility = JavaVersion.VERSION_21
    targetCompatibility = JavaVersion.VERSION_21
}

dependencies {
    implementation(platform("io.github.pedronahum:tlaloc-bom:0.1.0-alpha06"))
    implementation("io.github.pedronahum:tlaloc-autograd")
    implementation("io.github.pedronahum:tlaloc-nn")           // layers + optimizers
    implementation("io.github.pedronahum:tlaloc-runtime-pjrt") // GPU execution; runs on JDK 25 only
}
```

| Requirement | |
|---|---|
| Kotlin | 2.4.20 – 2.4.29; other versions are refused at compile time. On Kotlin 2.3.x, use `0.1.0-alpha01`. |
| JDK | 25 to build code that uses `grad { }`. 21 to run it, except GPU execution, which needs 25. |
| GPU | NVIDIA: a driver and a PJRT CUDA plugin, e.g. `pip install "jax[cuda12]"` in a virtual environment ([GETTING_STARTED.md](docs/GETTING_STARTED.md#5-running-on-a-gpu)). Apple silicon: MetalHLO's PJRT plugin ([Apple-silicon GPUs](#apple-silicon-gpus-metal)) |
| Cerebras (work in progress) | CerebrasStableHLO's PJRT plugin, CerebrasHLO, and the Cerebras SDK in a Lima VM ([Cerebras](#cerebras-wafer-scale-engine-work-in-progress)) |
| Triton serving | Docker and `nvcr.io/nvidia/tritonserver:25.11-py3` ([triton/](triton/README.md)) |

To build from source, run `./gradlew publishToMavenLocal -x test` in a checkout
and put `mavenLocal()` first in both repository blocks.

Walkthrough, plugin options, configuration and troubleshooting:
[GETTING_STARTED.md](docs/GETTING_STARTED.md).

## Sharp edges

- **Alpha.** Names and signatures can change between alphas.
- **f64 on Metal and Cerebras is f32.** Apple GPUs and the WSE have no double
  precision; f64 programs run and return doubles with f32 accuracy.
- **Cerebras is a work in progress.** It runs on the SDK's simulator only, slowly,
  and three test classes still fail on programs too big for the current lowering.
- **The CPU interpreter is for correctness, not speed.** Performance numbers are
  for the GPU path.
- **Tlaloc does not generate GPU code.** XLA and IREE do. KPTX, a PTX kernel DSL,
  can replace a recognized op, but no kernel is on by default: its paged
  attention wins at large shapes and loses at small ones
  ([KPTX_PAGED_PERF.md](docs/design/KPTX_PAGED_PERF.md)).
- **One Kotlin release per Tlaloc version**, because the plugin uses compiler
  internals.
- **No Python API.** Other languages use the StableHLO artifact.
- **Not written yet or never run:** TPU, multi-host training, more than one GPU
  per Triton model, preempting a live sequence, image input for Muse Glimmer.
- **Symja** (LGPL-3.0), used to differentiate loops whose trip count is not a
  compile-time constant, is optional and not in your dependency graph unless you
  add it.

## Examples

Standalone projects under [`examples/`](examples/). Each has its own Gradle build
and skips by name when its hardware is missing.

| | | Needs |
|---|---|---|
| [`quickstart/`](examples/quickstart/) | `grad {}` over a matmul, and a shape error the compiler rejects | JDK |
| [`readable-gradients/`](examples/readable-gradients/) | the derivative printed as Kotlin, recompiled, same bits | JDK |
| [`differentiable-physics/`](examples/differentiable-physics/) | gradient descent through a physics simulation | JDK |
| [`named-indices/`](examples/named-indices/) | axis names in the tensor type | JDK |
| [`shape-checks/`](examples/shape-checks/) | compile-time vs. runtime shape checks (named axes, bounds, `flatten`/`reshape`, runtime sizes) | JDK |
| [`gaussian-process/`](examples/gaussian-process/) | GP hyperparameters fitted through a Cholesky solve and log-determinant | JDK |
| [`per-example-gradients/`](examples/per-example-gradients/) | per-example gradient norms with `vmap { grad { } }` | JDK |
| [`mnist/`](examples/mnist/) | MNIST to 93.66 % | CUDA or Metal |
| [`gpu-training/`](examples/gpu-training/) | 600 Adam steps on the GPU | CUDA or Metal |
| [`training-step-on-device/`](examples/training-step-on-device/) | 2-layer CausalLM training step with donated on-device AdamW (host vs GPU benchmark) | CUDA or Metal |
| [`fine-tune/`](examples/fine-tune/) | Qwen3-0.6B fine-tuned on the GPU with AdamW, saved as a Hugging Face checkpoint | CUDA or Metal |
| [`lora-finetune/`](examples/lora-finetune/) | LoRA on Qwen3-0.6B, the adapter saved in PEFT's format and merged for serving | CUDA or Metal |
| [`java-inference/`](examples/java-inference/) | the fine-tuned model served in-process from plain Java | CUDA or Metal |
| [`spark-inference/`](examples/spark-inference/) | the same model inside a Spark map function | CUDA or Metal |
| [`gpu-inference/`](examples/gpu-inference/) | TinyLlama compiled from Kotlin, served by plain `python3` | CUDA |
| [`triton-llm/`](examples/triton-llm/) | Qwen3-0.6B or Muse Glimmer on Triton, with a streaming chat client | CUDA, Docker |
| [`inkling-chat/`](examples/inkling-chat/) | Inkling-2-Mini in one JVM (a terminal chat, or an OpenAI-compatible server with reasoning and tool calls), or exported for Triton | CUDA or Metal |
| [`brooklyn-eats/`](examples/brooklyn-eats/) | a restaurant agent end to end: open data behind tools, Ripple-65B teacher trajectories, LoRA SFT, distillation and a rejection-sampling round of TwIL-8B, checked evaluation (dev 68% base, 87% after SFT), pinned for reproduction, student [on Hugging Face](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft) | CUDA, Docker, 128 GB |

## Documentation

**[pedronahum.github.io/tlaloc](https://pedronahum.github.io/tlaloc/)**: the guides, the
examples, the case studies and the changelog, with search. The same pages, as files:

| | |
|---|---|
| [GETTING_STARTED.md](docs/GETTING_STARTED.md) | install, first gradient, GPU setup, configuration, troubleshooting |
| [HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | where derivatives are taken, when programs compile, buffers and device memory |
| [CAPABILITIES.md](docs/CAPABILITIES.md) | every capability, its status, and the test behind it |
| [NUMERICAL_PRECISION.md](docs/NUMERICAL_PRECISION.md) | what each backend computes in f32, f64 and bf16, and the tolerances the tests use |
| [PERFORMANCE.md](docs/PERFORMANCE.md) · [METALHLO_VS_MLX.md](docs/METALHLO_VS_MLX.md) · [QWEN4_PERFORMANCE.md](docs/QWEN4_PERFORMANCE.md) · [KERNEL_VISUALIZER.md](docs/KERNEL_VISUALIZER.md) | timing, profiling, 65-op Apple Silicon vs MLX benchmark, interactive multi-accelerator kernel visualizer, and Qwen4-35B-A3B GB10 status |
| [SHAPE_CHECKS.md](docs/SHAPE_CHECKS.md) · [DYNAMIC_SHAPES.md](docs/DYNAMIC_SHAPES.md) · [DISTRIBUTED.md](docs/DISTRIBUTED.md) · [CUSTOM_KERNELS.md](docs/CUSTOM_KERNELS.md) | compile-time vs. runtime shape checks; bounded axes; sharding and collectives; custom derivatives and kernels |
| [SERVING_ARCHITECTURE.md](docs/SERVING_ARCHITECTURE.md) | how serving works, and where the time goes |
| [FAQ.md](docs/FAQ.md) · [COMPATIBILITY.md](docs/COMPATIBILITY.md) · [CHANGELOG.md](CHANGELOG.md) | short answers; what may change, and what did |
| [API reference](https://javadoc.io/doc/io.github.pedronahum/tlaloc-core-jvm) | per module on javadoc.io; `./gradlew apiDocs` builds all modules locally |

Every guide is listed in [docs/README.md](docs/README.md). `scripts/docs.sh serve`
previews the site from a checkout at http://127.0.0.1:8100. The Kotlin snippets in this
README and the guides compile and run in CI (`scripts/check-doc-snippets.py`).

## How it works

```
  your Kotlin            K2 plugin              :ir                 backends
  ───────────            ─────────              ───                 ────────
  grad { f }   ──────►   reverse transform ──► DXIR ──► StableHLO ──► PJRT  (CUDA, Metal, TPU*)
  typed tensors          on the lambda's IR     │       + Shardy  ──► IREE  (CPU, CUDA)
  named axes             (also: Kotlin source)  │                  ──► host interpreter
                                                └── recognize + coarsen (attention,
                                                    RMSNorm, RoPE, SwiGLU, …)
```

The arrow from `grad { f }` is the capture route: a tensor `grad { }` compiles to JVM
bytecode and stays on the host. \*Programs compile for XLA:TPU; none has run on a TPU.

Loops are coarsened before differentiation, following Shen et al., *Coarsening
Optimization for Differentiable Programming* ([OOPSLA 2021](https://doi.org/10.1145/3485507)).

## Development

```bash
./gradlew test                    # the suite
./gradlew test --rerun-tasks      # re-run everything
bash scripts/onboarding-smoke.sh  # publish, then build the README's install blocks
bash triton/verify.sh             # Triton backend, end to end (GPU + Docker)
```

Tests that need a GPU, Docker or a model download skip by name without it.
Contributions: [CONTRIBUTING.md](CONTRIBUTING.md). Security reports:
[SECURITY.md](SECURITY.md).

## Acknowledgments

φ-calculus coarsening follows Shen, Zhang, Dea et al., *Coarsening Optimization for
Differentiable Programming*, Proc. ACM Program. Lang. 5, OOPSLA, Article 130 (2021)
— [DOI 10.1145/3485507](https://doi.org/10.1145/3485507). The op surface and model
layer take their parity target from
[facebookresearch/diffkt](https://github.com/facebookresearch/diffkt) (MIT); the
readable-derivative idea comes from
[google/tangent](https://github.com/google/tangent). Lowering targets
[OpenXLA](https://github.com/openxla) StableHLO, Shardy and PJRT. Orchestration
vendors [Netflix Maestro](https://github.com/Netflix/maestro).

## License

Copyright 2026 Pedro N. Rodriguez. Licensed under [Apache-2.0](LICENSE).

`third-party/maestro/` vendors [Netflix Maestro](https://github.com/Netflix/maestro)
(Apache-2.0); [NOTICE](NOTICE) credits it. Tlaloc does not publish it. The paper text in
`docs/papers/` is CC-BY-4.0; see [its README](docs/papers/README.md).

Symja (`org.matheclipse:matheclipse-core`), the optional CAS, is **LGPL-3.0** by its
published POM, while its upstream repository's `license.txt` is GPL-3.0; upstream's
position is that the published Maven modules are LGPL. Tlaloc links it across the
`SymbolicEngine` interface and never modifies or redistributes it. It is
`compileOnly`, so it is not in your dependency graph unless you add it.
