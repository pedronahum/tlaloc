# Qwen4-35B-A3B Serving Performance (1× NVIDIA DGX Spark / GB10)

Current performance, accuracy, and optimization status for **Qwen4-35B-A3B** (`qwen4_exp`: 40 layers, 30 Gated DeltaNet + 10 sparse-indexed attention layers, 4-stream gated residuals, per-layer n-gram memory / PLE, 256-expert MoE, DFlash2 speculative decoding) compiled from Kotlin through StableHLO + XLA + Tlaloc's CUDA custom calls and served via Triton (`libtriton_tlaloc.so`).

## Headline status

- **Decode (prose & code, ×1 to ×16):** **Ahead of TensorFold** (`mia-ai.net`) on single-stream throughput, TTFT, and high-concurrency aggregate throughput — reaching **84.9 tok/s** prose ×1 (TTFT **65 ms**), **105.0 tok/s** code ×1, and **283–308 tok/s** aggregate at ×16.
- **Prefill (4K to 32K):** Improved **2.19×–2.56×** from the initial 2K baseline (`1,912 → 4,892 tok/s` at 4K), with **3.4× lower temporary memory** (`2,467 → 730 MiB`), **still ~1.2×–1.3× behind** TensorFold's FP8 prefill (`5,378–6,444 tok/s`). Closing the remaining prefill gap is the primary active performance work item.
- **Accuracy & long-context recall:** **10/10** on the GSM8K/MATH greedy quality gate and **9/9** on Needle-in-a-Haystack across 4K, 16K, and 31.5K tokens (20% / 50% / 85% depths).

## Test setup & apples-to-apples notes

| Parameter | Tlaloc (`qwen4-dflash2-v15b`) | Reference: [TensorFold (`mia-ai.net`)](https://mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark) |
|---|---|---|
| Hardware | 1× NVIDIA DGX Spark (GB10, `sm_121a`, 121 GiB unified memory) | 1× NVIDIA DGX Spark (GB10) |
| Target weights | `RadixArk/Qwen4-35B-A3B-NVFP4` (NVFP4 MoE/heads/PLE, FP8 attn/HC, BF16 GDN state; **31.9 GiB**) | `Qwen4-35B-A3B-FP8` (FP8 target) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (7 drafts, NVFP4 layers & draft head over `65536+288` vocab) | DFlash2 and MTP recipes |
| KV cache | FP8 (`F8E4M3FN`), 4,096 pages × 16 tokens | FP8 KV |
| Context bucket | Up to **32K** (`context=2048,32768`, `prefillChunk=32,128,2048,4096`) | 512K max context |
| Sampling | `temperature=0.7`, `top_k=20`, `top_p=0.95`, `effort=high` (thinking on), 256 output tokens | `temp=0.7`, `top_k=20`, thinking on |
| Harness | Native Kotlin `:maestro:qwen4Bench` (`TritonClient` + `HfTokenizer` + `ChatTemplate.QWEN4`) | Published recipe benchmarks |
| Free host/GPU RAM | **72.1 GiB `MemAvailable`** after full benchmark | — |

> **Scope note:** Tlaloc serves the NVFP4 target (31.9 GiB weights) at a 32K context ladder, whereas the published TensorFold recipe runs the FP8 target at 512K max context. Both use FP8 KV caches, DFlash2 speculative decoding, and `temp=0.7, top_k=20` with thinking enabled.

## Decode throughput (prose & code, ×1 to ×16)

Measured on GB10 with `:maestro:qwen4Bench` (`temp=0.7, topK=20, effort=high`, 256 tokens):

### Prose

| Concurrency | **Tlaloc `v15b`** | TensorFold DFlash2 | TensorFold MTP | Tlaloc notes |
|---|---|---|---|---|
| ×1 | **84.9 tok/s** | 79.4 tok/s | 70.9 tok/s | TTFT **65 ms** (vs 93 / 83 ms), AL 2.44, 28.9 ms/step |
| ×2 | **104.3–114.8 agg** | 104.6 agg | 107.8 agg | 55.5–60.0 tok/s per stream, TTFT 105 ms |
| ×4 | **166.2 agg** | 146.2 agg | 155.1 agg | 44.4 tok/s per stream, TTFT 223 ms |
| ×8 | **234.1 agg** | 190.1 agg | 231.4 agg | 32.0 tok/s per stream, TTFT 430 ms |
| ×16 | **282.7–300.3 agg** | 233.2 agg | — | **20.4–21.0 tok/s per stream** (vs 15.5/str), TTFT 834–841 ms |

### Code

| Concurrency | **Tlaloc `v15b`** | TensorFold DFlash2 | TensorFold MTP | Tlaloc notes |
|---|---|---|---|---|
| ×1 | **105.0 tok/s** | 86.1 tok/s | 85.0 tok/s | AL 3.06, 29.3 ms/step, up to 112.2 tok/s (`ringbuf`) |
| ×2 | **138.4 agg** | 148.7 agg | 111.5 agg | 73.6 tok/s per stream (vs 80.0/str) |
| ×4 | **185.7 agg** | 172.7 agg | 156.7 agg | 52.2 tok/s per stream |
| ×8 | **232.9 agg** | 202.6 agg | 223.5 agg | 37.1 tok/s per stream |
| ×16 | **307.9 agg** | — | — | 23.8 tok/s per stream |

## Prefill progression (4K to 32K)

Prefill has improved **2.19×–2.56×** across 4K–32K prompts, though closing the remaining **~1.2×–1.3×** gap to TensorFold is still in progress:

| Prompt length | `v10` (2K baseline) | `v11` (4K, TF32 GDN) | `v12` (BF16 GDN + 128-row MoE) | `v15` (Fused HC + BF16 Conv) | **`v15b` (Zero-spill HC Prep)** | TensorFold (FP8) |
|---|---|---|---|---|---|---|
| 4K (4,096) | 1,912 tok/s | 2,795 tok/s | 3,476 tok/s | 4,532 tok/s (904 ms) | **4,892 tok/s** (**837.2 ms**) | 6,444 tok/s |
| 8K (8,192) | 2,068 tok/s | 3,103 tok/s | 3,751 tok/s | 4,453 tok/s (1,840 ms) | **4,850 tok/s** (**1,689.2 ms**) | 5,776 tok/s |
| 16K (16,384) | 1,977 tok/s | 2,943 tok/s | 3,541 tok/s | 4,139 tok/s (3,959 ms) | **4,501 tok/s** (**3,640.2 ms**) | 5,551 tok/s |
| 32K (32,700) | 1,839 tok/s | 2,682 tok/s | 3,251 tok/s | 3,755 tok/s (8,708 ms) | **4,020 tok/s** (**8,134.3 ms**) | 5,378 tok/s |

### What drove the prefill gains so far

1. **Chunked WY Tensor-Core GDN (`triton/kernels/gated_delta.cu`, `@tlaloc_gated_delta_chunked`):** 64-token chunks with BF16 `m16n8k16` MMA, 4-warp parallel Block-16 exact F32 `(I + A)^-1` inversion, and register-pinned F32 state `S`. Cut GDN prefill **11×** (`~850 ms → 77.2 ms/4K`) and eliminated all 61 CUDA graph breaks (`Distinct graphIds: 1`).
2. **Fused Gated-Residual Kernels (`triton/kernels/gated_residual.cu`, `@tlaloc_hc_prep` & `@tlaloc_hc_mix`):** Zero-spill `HcPrepFastN4Kernel` (`REG:64, STACK:0`) fuses prior sublayer residual inject + per-stream RMSNorm + row-absmax FP8 quantization + `injectW` projection without materializing `[4096, 4, 2048]` normalized streams; `HcMixVec8Kernel` fuses unscaled BF16 `HC UP` scale epilogue + `mean_s(sigmoid(up) * sn)` in registers.
3. **Zero-Spill BF16+SiLU Depthwise Causal Conv1D (`triton/kernels/causal_conv.cu`, `@tlaloc_causal_conv1d`):** Specialized `K=4` BF16/F32 kernels with fused `SILU` cut conv+silu to **18.7 ms/4K** and lowered `t4096` temporary memory from **2,467 MiB → 730 MiB** (3.4× reduction).
4. **Native W8A8 FP8 Dense GEMMs + BF16 `dot_general` Output (`pjrt_runtime.cc`, `StablehloEmitter.kt`):** Disables SM121's buggy Triton FP8 GEMM path only on FP8 programs (keeping decode on fast Triton GEMM) and emits BF16 `dot_general` output to halve output bandwidth on `HC UP` and `GDN qkvz`.
5. **128-row NVFP4 W4A4 MoE (`triton/kernels/moe_fp4.cu`) & BF16 Tensor-Core Indexer (`triton/kernels/indexer.cu`):** Reduced MoE prefill by `-41.5 ms/4K` and indexer scoring from `106.3 ms/2K → 9.2 ms/4K`.

### Remaining prefill work (closing the gap to 5,500–6,400+ tok/s)

Per-4K-chunk Nsight profile (`triton/build/profile/qwen4-dflash2-v15-nsys/`) shows where the remaining ~837 ms goes and what is left to optimize:

- **MoE `ExpertGemmFp4Kernel` + `QuantizeRowsKernel` (~213 ms):** 16.1 GiB of NVFP4 expert weights across 40 layers plus activation quantization; further gains come from persistent/split-M scheduling for imbalanced token routing and fused post-router quantization.
- **Dense FP8 GEMMs (~118 ms):** `qkvz`, `HC UP`, `Attn qkv`, and `o_proj` still fall back to `sm89_xmma` instead of Blackwell native TMA `nvjet_sm121` kernels (~40 ms headroom).
- **GDN elementwise glue (~57 ms):** `qkvz` slicing, `q/k` L2-norm, and gated RMSNorm around `CausalConv` and `GdnChunkPrepKernel` can be fused directly into `CausalConv` / `GdnChunkPrepKernel` (~40–45 ms headroom).
- **Sparse Paged Attention (`PrefillKernelF16`, ~133 ms at 8K ctx):** Uses exact F32-accumulated FP16 MMA; longer contexts benefit more from sparse chunk skipping, and extending the context bucket ladder beyond 32K (64K–256K) is tracked as follow-up work.

## Accuracy & recall gates (`v15b`, greedy)

- **Needle-in-a-Haystack:** **9/9 PASS** across `4,096` (`802–829 ms` TTFT), `16,384` (`3,572–3,595 ms`), and `31,500` (`7,408–7,452 ms`) tokens at 20%, 50%, and 85% depths.
- **GSM8K/MATH 10-problem Quality Gate (`effort=high`, greedy):** **10/10 PASS** (`Q01..Q10` exact answers, AL **4.71–6.95 tok/step**, **149.7–223.5 tok/s**).

## Reproducing

```bash
# 1. Build CUDA kernels + Triton backend
triton/build_backend.sh

# 2. Export Qwen4-35B-A3B-NVFP4 + DFlash2 serving artifact and Triton repository
./gradlew :maestro:exportHfServingArtifact \
  -PexportHeap=24g -PckptDir=<qwen4-nvfp4-dir> -PdraftCkptDir=<dflash2-dir> \
  -PoutDir=<out>/artifact -PmaxBatch=16 -PprefillMaxBatch=1 \
  -PcontextLadder=2048,32768 -PprefillChunk=32,128,2048,4096 \
  -PnumBlocks=4096 -PstateSlots=36 -PwindowedKv=false \
  -PweightDType=bf16 -PweightQuant=nvfp4 -PattentionQuant=fp8 -PkvDtype=fp8 \
  -PstateDtype=bf16 -PpleTableQuant=nvfp4 -PheadQuant=nvfp4 \
  -PmtpDraftHeadQuant=nvfp4 -PmtpDraftVocab=65536+288 -PmtpLayerQuant=nvfp4 \
  -PmtpDraftTokens=7 -PprefillActQuant=nvfp4 -Psampling=true -PcudaKernels=true

./gradlew :maestro:exportTritonModel \
  -PartifactDir=<out>/artifact -PoutDir=<out>/repository \
  -PmodelName=qwen4-dflash2 -Pdecoupled=true

# 3. Run the native Kotlin benchmark (decode + prefill + needle + quality gate)
./gradlew :maestro:qwen4Bench --args="localhost:8001 qwen4-dflash2 \
  tokenizer=<qwen4-tokenizer-compat-dir> suite=prose,code tokens=256 \
  concurrency=1,2,4,8,16 effort=high temperature=0.7 topK=20 \
  prefill=4096,8192,16384,32700 warmup=1"
```

Full engineering history and intermediate experiment logs live in [docs/work-log/qwen4-progress.md](work-log/qwen4-progress.md).
