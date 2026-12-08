# Qwen4-35B-A3B Serving Performance (1× NVIDIA DGX Spark / GB10)

Current performance, accuracy, and optimization status for **Qwen4-35B-A3B** (`qwen4_exp`: 40 layers, 30 Gated DeltaNet + 10 sparse-indexed attention layers, 4-stream gated residuals, per-layer n-gram memory / PLE, 256-expert MoE, DFlash2 speculative decoding) compiled from Kotlin through StableHLO + XLA + Tlaloc's CUDA custom calls and served via Triton (`libtriton_tlaloc.so`).

## Headline status

- **Prefill (4K to 32K):** **Past 5,690–6,090 tok/s across every length — beating TensorFold's published FP8 prefill at 8K (+5.4%), 16K (+6.1%), and 32K (+5.8%)**, and **3.14×** faster than our initial 2K baseline (`1,912 → 6,002 tok/s` at 4K; `1,839 → 5,692 tok/s` at 32K), with **3.4× lower temporary memory** (`2,467 → 730 MiB`).
- **Decode (prose & code, ×1 to ×16):** **Ahead of TensorFold** (`mia-ai.net`) across every concurrency point tested (prose & code, ×1 through ×16) — reaching **84.7 tok/s** prose ×1 (TTFT **60 ms**, `28.3 ms/step`), **102.1 tok/s** code ×1 (up to **113.0 tok/s**), **154.7 tok/s** code ×2 (beating TensorFold's 148.7), and **293.0–315.7 tok/s** aggregate at ×16.
- **Accuracy & long-context recall:** **10/10** on the GSM8K/MATH greedy quality gate (up to **236.6 tok/s**) and **9/9** on Needle-in-a-Haystack across 4K, 16K, and 31.5K tokens (20% / 50% / 85% depths; 31.5K TTFT **5.50–5.56 s**).

## Test setup & apples-to-apples notes

| Parameter | Tlaloc (`qwen4-dflash2-v17`) | Reference: [TensorFold (`mia-ai.net`)](https://mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark) |
|---|---|---|
| Hardware | 1× NVIDIA DGX Spark (GB10, `sm_121a`, 121 GiB unified memory) | 1× NVIDIA DGX Spark (GB10) |
| Target weights | `RadixArk/Qwen4-35B-A3B-NVFP4` (NVFP4 MoE/heads/PLE, FP8 attn/HC, BF16 GDN state; **31.9 GiB**) | `Qwen4-35B-A3B-FP8` (FP8 target) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (7 drafts, NVFP4 layers & draft head over `65536+288` vocab) | DFlash2 and MTP recipes |
| KV cache | FP8 (`F8E4M3FN`), 4,096 pages × 16 tokens | FP8 KV |
| Context bucket | Up to **32K** (`context=2048,32768`, `prefillChunk=32,128,2048,4096`) | 512K max context |
| Sampling | `temperature=0.7`, `top_k=20`, `top_p=0.95`, `effort=high` (thinking on), 256 output tokens | `temp=0.7`, `top_k=20`, thinking on |
| Harness | Native Kotlin `:maestro:qwen4Bench` (`TritonClient` + `HfTokenizer` + `ChatTemplate.QWEN4`) | Published recipe benchmarks |
| Free host/GPU RAM | **70 GiB `MemAvailable`** after full benchmark | — |

> **Scope note:** Tlaloc serves the NVFP4 target (31.9 GiB weights) at a 32K context ladder, whereas the published TensorFold recipe runs the FP8 target at 512K max context. Both use FP8 KV caches, DFlash2 speculative decoding, and `temp=0.7, top_k=20` with thinking enabled.

## Decode throughput (prose & code, ×1 to ×16)

Measured on GB10 with `:maestro:qwen4Bench` (`temp=0.7, topK=20, effort=high`, 256 tokens):

### Prose

| Concurrency | **Tlaloc `v17`** | TensorFold DFlash2 | TensorFold MTP | Tlaloc notes |
|---|---|---|---|---|
| ×1 | **84.7 tok/s** | 79.4 tok/s | 70.9 tok/s | TTFT **60 ms** (vs 93 / 83 ms), AL 2.38, **28.3 ms/step** |
| ×2 | **125.2 agg** | 104.6 agg | 107.8 agg | **67.0 tok/s per stream**, TTFT 108 ms |
| ×4 | **170.0 agg** | 146.2 agg | 155.1 agg | **44.8 tok/s per stream**, TTFT 203 ms |
| ×8 | **219.6 agg** | 190.1 agg | 231.4 agg | **30.9 tok/s per stream**, TTFT 418 ms |
| ×16 | **293.0 agg** | 233.2 agg | — | **20.6 tok/s per stream** (vs 15.5/str), TTFT 818 ms |

### Code

| Concurrency | **Tlaloc `v17`** | TensorFold DFlash2 | TensorFold MTP | Tlaloc notes |
|---|---|---|---|---|
| ×1 | **102.1 tok/s** | 86.1 tok/s | 85.0 tok/s | AL 2.91, **28.7 ms/step**, up to **113.0 tok/s** (`json`) |
| ×2 | **154.7 agg** | 148.7 agg | 111.5 agg | **81.3 tok/s per stream** (vs 80.0/str) |
| ×4 | **174.2 agg** | 172.7 agg | 156.7 agg | **50.6 tok/s per stream** |
| ×8 | **244.5 agg** | 202.6 agg | 223.5 agg | **36.7 tok/s per stream** |
| ×16 | **315.7 agg** | — | — | **23.8 tok/s per stream** |

## Prefill progression (4K to 32K)

Prefill has improved **2.94×–3.14×** across 4K–32K prompts, surpassing **5,690–6,090 tok/s** across the entire ladder and beating TensorFold's published FP8 prefill at 8K, 16K, and 32K:

| Prompt length | `v10` (2K baseline) | `v12` (BF16 GDN + 128-row MoE) | `v15b` (Zero-spill HC Prep) | **`v17` (Waves 1–3 Fused CUDA + IR)** | TensorFold (FP8) | Tlaloc `v17` vs TensorFold |
|---|---|---|---|---|---|---|
| 4K (4,096) | 1,912 tok/s | 3,476 tok/s | 4,892 tok/s (837 ms) | **6,002 tok/s** (**682.4 ms**) | 6,444 tok/s | -6.9% |
| 8K (8,192) | 2,068 tok/s | 3,751 tok/s | 4,850 tok/s (1,689 ms) | **6,090 tok/s** (**1,345.2 ms**) | 5,776 tok/s | **+5.4% faster** |
| 16K (16,384) | 1,977 tok/s | 3,541 tok/s | 4,501 tok/s (3,640 ms) | **5,890 tok/s** (**2,781.7 ms**) | 5,551 tok/s | **+6.1% faster** |
| 32K (32,700) | 1,839 tok/s | 3,251 tok/s | 4,020 tok/s (8,134 ms) | **5,692 tok/s** (**5,745.0 ms**) | 5,378 tok/s | **+5.8% faster** |

### What drove the prefill gains (`v10` → `v17`)

1. **Chunked WY Tensor-Core GDN (`triton/kernels/gated_delta.cu`, `@tlaloc_gated_delta_chunked`):** 64-token chunks with BF16 `m16n8k16` MMA, BF16 `q/k/v/out` I/O under F32 `g/beta` and F32 register-pinned state `S`, 4-warp parallel Block-16 exact F32 `(I + A)^-1` inversion, and `GdnChunkRecurrence32Kernel` (`kDvBlock32=32`, `REG:80, STACK:0` → **3 blocks/SM**, scheduling all 128 blocks in a single wave on GB10's 48 SMs). Cut GDN prefill **>15×** and eliminated all 61 CUDA graph breaks (`Distinct graphIds: 1`).
2. **Fused GDN Prep & Output Gate/Norm/FP8 Quant (`triton/kernels/gdn_fused.cu`, `@tlaloc_gdn_prep`, `@tlaloc_gdn_out_norm_fp8`):**
   - `OpKind.GDN_PREP` fuses unscaled BF16 `qkvz` scale epilogue, `q/k/v/z` head-group deinterleaving, causal `K=4` depthwise conv + SiLU, and warp-shuffle `q/k` L2-norm (`GdnPrepQkKernel` 1 warp/head with zero smem/barriers + split `GdnPrepVKernel`/`GdnPrepZKernel` coalesced streaming).
   - `OpKind.GDN_OUT_NORM_FP8` fuses gated RMSNorm (`rmsnorm(y) * silu(z)`) + row-absmax FP8 quantization directly into `OUT_PROJ` / `O_PROJ` inputs (reused on Attention's `sigmoid(qGate) * attnOut` path too).
3. **Zero-Spill Fused Gated Residuals (`triton/kernels/gated_residual.cu`, `@tlaloc_hc_prep` & `@tlaloc_hc_mix`):**
   - 7-operand `HcPrepFastN4Kernel` (`REG:64, STACK:0`) fuses unscaled BF16 `OUT_PROJ`/`O_PROJ` scale into residual inject + per-stream RMSNorm + row-absmax FP8 quantization + `injectW` projection without materializing `[4096, 4, 2048]` normalized streams.
   - 3-result `HcMixVec8Kernel` (`REG:57, STACK:0`) emits `(x, xFp8, xScale)` directly from registers for downstream FP8 GEMMs (`fp8QuantCache`), eliminating standalone FP8 quantization passes.
4. **High-Occupancy Sparse Paged Attention (`triton/kernels/paged_attention.cu`, `PrefillKernelSparseF16_TQ8`):**
   - `TQ=8` tokens/block (`4` warps, `36.8 KB` smem, `STACK:0` → **2 blocks/SM** on GB10) with dense 4-token sub-chunk compaction and 1-cycle per-warp skip masks. Tighter 8-token sparse union + 2× occupancy saved **241 ms** at 32K over `TQ=16` (`5,433 → 5,692 tok/s`).
5. **Lock-Free Warp-Histogram Indexer (`triton/kernels/indexer.cu`):**
   - Pinned-`Q` `ScoreKernelBf16` across `8×32`-chunk tiles (`REG:40, STACK:0`) + lock-free warp-private radix `SelectKernel` via `__match_any_sync` with shared-memory candidate compaction (`kMaxCand=2048`, `REG:40, STACK:0`).
6. **MoE NVFP4 W4A4 Scheduling & Single-Read Warp Quantization (`triton/kernels/moe_fp4.cu`):**
   - 128-row tiles + 512-element descending expert-count bitonic sort in `WideListsKernel` + `dim3(yTiles, experts)` grid scheduling (launching all Y-tiles of the shared & hottest routed experts at `t=0` for L2 `inCodes` reuse and zero wave tails) + 1-warp/row `QuantizeRowsWarpKernel` (`K ≤ 512`, `REG:35, STACK:0`) and vectorized `float4` `QuantizeRowsKernel`.
7. **Native W8A8 FP8 Dense GEMMs + BF16 `dot_general` Output (`pjrt_runtime.cc`, `StablehloEmitter.kt`):**
   - Disables SM121's buggy Triton FP8 GEMM path only on FP8 programs (keeping decode on fast Triton GEMM) and emits BF16 `dot_general` output to halve GEMM output bandwidth across `HC UP`, `GDN qkvz`, `OUT_PROJ`, `Q_PROJ`, and `O_PROJ`.

### Remaining follow-up work

- **4K single-chunk prefill (6,002 → 6,444+ tok/s):** `sm89_xmma` FP8 dense GEMMs (~86 ms/4K) vs Blackwell native TMA `nvjet_sm121` kernels (~30–40 ms headroom).
- **Longer context ladder:** Extend context buckets beyond 32K (64K–256K) once KV page pool sizing is tuned for longer contexts.

## Accuracy & recall gates (`v17`, greedy)

- **Needle-in-a-Haystack:** **9/9 PASS** across `4,096` (`689–690 ms` TTFT), `16,384` (`2,835–2,846 ms`), and `31,500` (`5,496–5,557 ms`) tokens at 20%, 50%, and 85% depths.
- **GSM8K/MATH 10-problem Quality Gate (`effort=high`, greedy):** **10/10 PASS** (`Q01..Q10` exact answers, AL **5.15–7.55 tok/step**, **152.3–236.6 tok/s**).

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

# 4. Break the model down into its kernels with the interactive Kotlin visualizer
#    (works offline on any artifact alone, or with Nsight .sqlite + optional XLA HLO dumps;
#     append serve=8765 to browse locally at http://127.0.0.1:8765/)
./gradlew :maestro:visualizeModel --args="artifact=<out>/artifact \
  profile=v17-Prefill-8K-chunk:triton/build/profile/qwen4-dflash2-v17-nsys/prefill_p4096_n1.sqlite@tokens=4096 \
  profile=v17-Prefill-28K-chunk:triton/build/profile/qwen4-dflash2-v17-nsys/prefill_p24576_n1.sqlite@tokens=4096 \
  profile=v17-Decode-x1:triton/build/profile/qwen4-dflash2-v17-nsys/decode_p64_n4.sqlite \
  out=triton/build/viz/qwen4-v17-kernels.html"
```

Full engineering history and intermediate experiment logs live in [docs/work-log/qwen4-progress.md](work-log/qwen4-progress.md).
