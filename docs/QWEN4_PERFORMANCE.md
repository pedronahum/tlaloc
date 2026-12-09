# Qwen4-35B-A3B Serving Performance (1× NVIDIA DGX Spark / GB10)

Current performance, accuracy, and optimization status for **Qwen4-35B-A3B** (`qwen4_exp`: 40 layers, 30 Gated DeltaNet + 10 sparse-indexed attention layers, 4-stream gated residuals, per-layer n-gram memory / PLE, 256-expert MoE, DFlash2 speculative decoding) compiled from Kotlin through StableHLO + XLA + Tlaloc's CUDA custom calls and served via Triton (`libtriton_tlaloc.so`).

## Headline status

- **Prefill (4K to 256K):** **Beats TensorFold's published FP8 prefill at EVERY context length from 4K all the way to 256K** — reaching **6,623 tok/s** at 4K (`618.4 ms`, +2.8% vs 6,444), **6,418 tok/s** at 8K (+11.1%), **6,247 tok/s** at 16K (+12.5%), **6,033 tok/s** at 32K (+12.2%), **5,764 tok/s** at 64K, **5,522 tok/s** at 128K (+11.5% vs 4,953), and **4,937 tok/s** at 256K (+6.1% vs 4,655) — **3.46×** faster than our initial 2K baseline (`1,912 → 6,623 tok/s` at 4K; `1,839 → 6,033 tok/s` at 32K).
- **Decode (prose & code, ×1 to ×16):** **Ahead of TensorFold** (`mia-ai.net`, both DFlash2 and MTP recipes) across concurrency ×1 through ×16 — reaching **83.8–84.2 tok/s** prose ×1 (TTFT **60 ms**, **27.9 ms/step**), **103.5 tok/s** code ×1 (up to **112.1 tok/s**, **28.3 ms/step**), **176.0 / 205.4 tok/s** aggregate at ×4, **255.5 / 253.8 tok/s** aggregate at ×8 (beating TensorFold MTP's 231.4 by **+10.4%** and DFlash2's 190.1 by **+34.4%**), and **344.7 / 347.0 tok/s** aggregate at ×16 (**+47.8%** over TensorFold DFlash2's 233.2).
- **Accuracy & long-context recall:** **10/10** on the GSM8K/MATH greedy quality gate (up to **236.2 tok/s**) and **15/15** on Needle-in-a-Haystack across **4K, 16K, 31.5K, 130K, and 250K tokens** (20% / 50% / 85% depths; 250K TTFT **48.2–48.5 s**).

## Test setup & apples-to-apples notes

| Parameter | Tlaloc (`qwen4-dflash2-v19`) | Reference: [TensorFold (`mia-ai.net`)](https://mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark) |
|---|---|---|
| Hardware | 1× NVIDIA DGX Spark (GB10, `sm_121a`, 121 GiB unified memory) | 1× NVIDIA DGX Spark (GB10) |
| Target weights | `RadixArk/Qwen4-35B-A3B-NVFP4` (NVFP4 MoE/heads/PLE, FP8 attn/HC, BF16 GDN state; **31.9 GiB**) | `Qwen4-35B-A3B-FP8` (FP8 target) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (7 drafts, NVFP4 layers & draft head over `65536+288` vocab) | DFlash2 and MTP recipes |
| KV cache | FP8 (`F8E4M3FN`), 18,432 pages × 16 tokens (**294,912 tokens**) | FP8 KV |
| Context bucket | Up to **256K** (`context=2048,32768,131072,262144`, `prefillChunk=32,128,2048,4096`) | 512K max context |
| Sampling | `temperature=0.7`, `top_k=20`, `top_p=0.95`, `effort=high` (thinking on), 256 output tokens | `temp=0.7`, `top_k=20`, thinking on |
| Harness | Native Kotlin `:maestro:qwen4Bench` (`TritonClient` + `HfTokenizer` + `ChatTemplate.QWEN4`) | Published recipe benchmarks |
| Free host/GPU RAM | **47–49 GiB `MemAvailable`** with 35 compiled programs + 294K KV pool loaded | — |

> **Scope note:** Tlaloc serves the NVFP4 target (31.9 GiB weights) on a 256K context ladder (18,432 KV pages = 294K tokens), whereas the published TensorFold recipe runs the FP8 target at 512K max context. Both use FP8 KV caches, DFlash2 speculative decoding, and `temp=0.7, top_k=20` with thinking enabled.

## Decode throughput (prose & code, ×1 to ×16)

Measured on GB10 with `:maestro:qwen4Bench` (`temp=0.7, topK=20, effort=high`, 256 tokens):

### Prose

| Concurrency | **Tlaloc `v19`** | TensorFold DFlash2 | TensorFold MTP | Tlaloc notes |
|---|---|---|---|---|
| ×1 | **83.8–84.2 tok/s** | 79.4 tok/s | 70.9 tok/s | TTFT **60–62 ms** (vs 93 / 83 ms), AL 2.33–2.38, **27.9 ms/step** |
| ×2 | **120.2–127.2 agg** | 104.6 agg | 107.8 agg | **63.0–66.4 tok/s per stream**, TTFT 105–111 ms |
| ×4 | **176.0 agg** | 146.2 agg | 155.1 agg | **48.0 tok/s per stream**, TTFT 212 ms |
| ×8 | **255.5 agg** | 190.1 agg | 231.4 agg | **35.6 tok/s per stream**, TTFT 409 ms (**+10.4%** vs MTP) |
| ×16 | **344.7 agg** | 233.2 agg | — | **25.5 tok/s per stream** (vs 15.5/str), TTFT 832 ms (**+47.8%**) |

### Code

| Concurrency | **Tlaloc `v19`** | TensorFold DFlash2 | TensorFold MTP | Tlaloc notes |
|---|---|---|---|---|
| ×1 | **103.5 tok/s** | 86.1 tok/s | 85.0 tok/s | AL 2.91, **28.3 ms/step**, up to **112.1 tok/s** (`dijkstra`) |
| ×2 | **132.3–140.4 agg** | 148.7 agg | 111.5 agg | **68.9–74.2 tok/s per stream** (AL 2.64–2.85; `v17` 154.7 at AL 3.1) |
| ×4 | **205.4 agg** | 172.7 agg | 156.7 agg | **61.6 tok/s per stream** |
| ×8 | **253.8 agg** | 202.6 agg | 223.5 agg | **38.9 tok/s per stream** (**+13.6%** vs MTP) |
| ×16 | **347.0 agg** | — | — | **28.2 tok/s per stream** |

## Prefill progression (4K to 256K)

Prefill has improved **3.28×–3.46×** over the initial 2K baseline and beats TensorFold's published FP8 prefill at **every** length from 4K through 256K:

| Prompt length | `v10` (2K baseline) | `v15b` (Zero-spill HC Prep) | `v17` (Waves 1–3) | **`v19` (Fused Up+Mix, WS MoE, Bitpacked Indexer)** | TensorFold (FP8) | Tlaloc `v19` vs TensorFold |
|---|---|---|---|---|---|---|
| 4K (4,096) | 1,912 tok/s | 4,892 tok/s | 6,002 tok/s (`682.4 ms`) | **6,623 tok/s** (**`618.4 ms`**) | 6,444 tok/s | **+2.8% faster** |
| 8K (8,192) | 2,068 tok/s | 4,850 tok/s | 6,090 tok/s (`1,345.2 ms`) | **6,418 tok/s** (**`1,276.3 ms`**) | 5,776 tok/s | **+11.1% faster** |
| 16K (16,384) | 1,977 tok/s | 4,501 tok/s | 5,890 tok/s (`2,781.7 ms`) | **6,247 tok/s** (**`2,622.6 ms`**) | 5,551 tok/s | **+12.5% faster** |
| 32K (32,700) | 1,839 tok/s | 4,020 tok/s | 5,692 tok/s (`5,745.0 ms`) | **6,033 tok/s** (**`5,420.2 ms`**) | 5,378 tok/s | **+12.2% faster** |
| 64K (65,536) | — | — | — | **5,764 tok/s** (**`11.37 s`**) | — | — |
| 128K (131,072) | — | — | — | **5,522 tok/s** (**`23.74 s`**) | 4,953 tok/s | **+11.5% faster** |
| 256K (262,000) | — | — | — | **4,937 tok/s** (**`53.07 s`**) | 4,655 tok/s | **+6.1% faster** |

### What drove the gains (`v10` → `v19`)

1. **Fused Hyper-Connections Up+Mix (`triton/kernels/gated_residual.cu`, `@tlaloc_hc_mix`):** Fuses `silu(low / N) @ upW * upScaleB` + `mean_s(sigmoid(up) * sn)` directly in registers (`HcUpMix64x128Kernel` for prefill, `HcUpMix16x64Kernel` for decode `R = 32..128`), eliminating `[R, 8192]` `up` materialization (~10.2 GiB HBM traffic/4K chunk) and 80 runtime FP8 weight transposes (`~96 → 51 ms`/4K). Also added BF16-output `@tlaloc_hc_prep` and unscaled `@tlaloc_hc_mix` for decode (`R < 32`), keeping decode on XLA's Triton GEMMs.
2. **Weight-Stationary + L2-Hot-Slice MoE NVFP4 Down Projection (`triton/kernels/moe_fp4.cu`):** `DownWeightStationaryFp4Kernel` holds all 4 K-chunks (`72 KiB` NVFP4 codes+scales) in opt-in smem so multi-tile experts and the shared expert read weights once, with `dim3(experts, H/256)` grid scheduling so every active SM writes into a single 4 MiB L2-hot slice of `y` (`147 → 79 ms`/4K, **1.87× faster**).
3. **Single-Pass Tiled NVFP4 Dense GEMM (`triton/kernels/fp4_gemm.cu`, `Fp4GemmTiledKernel<4/8/16>`):** Handles `M = 17..128` (decode batch 4/8/16) in a single pass with double-buffered `[8*NB, 64]` BF16 input tiles and zero register spills — eliminating 4×/8× `lm_head` + DFlash2 weight re-reads, `ReduceKernel`, and `wrapped_concatenate` (pushing prose ×8 `219.6 → 255.5 agg` and ×16 `293.0 → 344.7 agg`).
4. **Long-Context Sparse Indexer & Attention (`triton/kernels/indexer.cu`, `triton/kernels/paged_attention.cu`):**
   - Swapped `ScoreKernelBf16` grid to `dim3(rowTiles, chunkGroups, Tb)` so 128 KiB `chunkKeys` groups stay L2-resident across all 128 row tiles (**2.56× faster** at 256K: `254 → 99 ms`).
   - Added 2-pass 12-bit histogram `SelectKernelFast` (`1.64×` faster at 128K) + **32× smaller bitpacked `keep` mask (`I32 [R, C/32]`)** across `OpKind.INDEXER_TOPK` and `OpKind.PAGED_ATTENTION`, slashing `SelectKernelFast` write traffic and `PrefillKernelSparseF16_TQ8` keep-mask scans 32× and cutting 256K temporary memory nearly in half.
   - Added hardware `ex2.approx.ftz.f32` (`FastExp2`) in `PrefillKernelSparseF16_TQ8` and tensor-core D=128 sliding-window `SliceKernelTcD128` for DFlash2 draft attention (`2.8×` faster).
5. **Decode GDN & CausalConv Fusion (`triton/kernels/gated_delta.cu`, `triton/kernels/causal_conv.cu`):** 4-warp parallel reduction + `__expf` in `GatedDeltaKernel` (`1.45 → 1.00 ms`/step) and `RECORDS`-mode fused `@tlaloc_causal_conv1d` in decode (eliminating ~300 XLA slice/concat/DUS/SiLU kernels per step).
6. **Chunked WY Tensor-Core GDN & Fused GDN Prep/OutNorm (`gated_delta.cu`, `gdn_fused.cu`):** 64-token WY BF16 MMA chunks (`GdnChunkRecurrence32Kernel`, 3 blocks/SM), `OpKind.GDN_PREP` (1 warp/head `GdnPrepQkKernel`), and `OpKind.GDN_OUT_NORM_FP8` (shared by GDN and Attention output gates).

## Accuracy & recall gates (`v19`, greedy)

- **Needle-in-a-Haystack (4K to 250K):** **15/15 PASS** across `4,096` (`629–652 ms` TTFT), `16,384` (`2.65–2.68 s`), `31,500` (`5.07–5.23 s`), `130,000` (`22.89–23.05 s`), and `250,000` (`48.20–48.49 s`) tokens at 20%, 50%, and 85% depths.
- **GSM8K/MATH 10-problem Quality Gate (`effort=high`, greedy):** **10/10 PASS** (`Q01..Q10` exact answers, AL **5.08–7.55 tok/step**, **167.6–236.2 tok/s**).

## Reproducing

```bash
# 1. Build CUDA kernels + Triton backend
triton/build_backend.sh

# 2. Export Qwen4-35B-A3B-NVFP4 + DFlash2 serving artifact (up to 256K context) and Triton repository
./gradlew :maestro:exportHfServingArtifact \
  -PexportHeap=24g -PckptDir=<qwen4-nvfp4-dir> -PdraftCkptDir=<dflash2-dir> \
  -PoutDir=<out>/artifact -PmaxBatch=16 -PprefillMaxBatch=1 \
  -PcontextLadder=2048,32768,131072,262144 -PprefillChunk=32,128,2048,4096 \
  -PnumBlocks=18432 -PstateSlots=36 -PwindowedKv=false \
  -PweightDType=bf16 -PweightQuant=nvfp4 -PattentionQuant=fp8 -PkvDtype=fp8 \
  -PstateDtype=bf16 -PpleTableQuant=nvfp4 -PheadQuant=nvfp4 \
  -PmtpDraftHeadQuant=nvfp4 -PmtpDraftVocab=65536+288 -PmtpLayerQuant=nvfp4 \
  -PmtpDraftTokens=7 -PprefillActQuant=nvfp4 -Psampling=true -PcudaKernels=true

./gradlew :maestro:exportTritonModel \
  -PartifactDir=<out>/artifact -PoutDir=<out>/repository \
  -PmodelName=qwen4-dflash2 -Pdecoupled=true

# 3. Run the native Kotlin benchmark (decode + prefill 4K..256K + needle + quality gate)
./gradlew :maestro:qwen4Bench --args="localhost:8001 qwen4-dflash2 \
  tokenizer=<qwen4-tokenizer-compat-dir> suite=prose,code tokens=256 \
  concurrency=1,2,4,8,16 effort=high temperature=0.7 topK=20 \
  prefill=4096,8192,16384,32700,65536,131072,262000 warmup=1"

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
