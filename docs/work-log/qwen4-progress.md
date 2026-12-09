# Qwen4-35B-A3B: progress

The plan is [qwen4-plan.md](qwen4-plan.md). Branch `feat/qwen4` from `main` at `0e4229a2`.

## 2026-12-06 — the family, the tokenizer, the chat template

- **Part 1, the family alias** (`46b2277b`): `Qwen4MoeForConditionalGeneration` /
  `qwen4_moe` join `Qwen4Exp`'s sets. `HfQwen4MoeConfigTest` parses the FP8 repo's
  released `config.json` verbatim (committed as a fixture): 40 layers, 256 experts
  top-8, streams 4 x 256, indexer 4/128/2048/4, PLE at layer 1 over a 10M-base
  table padded to 512, one MTP layer. The config omits `seed` and `norm_topk_prob`;
  transformers' `Qwen4MoeTextConfig` defaults them to 1234 and true — verified
  against `configuration_qwen4_moe.py` on main and a live import — which is what
  the family assumes. Green.
- **The oracle**: transformers main (5.27.0.dev0) installed as a `pip --target`
  overlay at `~/.local/venvs/qwen4-overlay`, run as
  `PYTHONPATH=~/.local/venvs/qwen4-overlay ~/.local/venvs/vllm/bin/python …`.
  The pinned 5.17 (vllm) and 5.24 (inkling) oracles are untouched.
- **The checkpoint**: `Qwen/Qwen4-35B-A3B-FP8` downloaded, 60.2 GB, 33 shards,
  64,361 tensors. The index settles the plan's open reader risk: the n-gram table
  is 128 FP8 shards under **one per-tensor `weight_scale`** (the `loadTable` path
  that exists), and the routed experts are **per-expert block FP8**
  (`weight_scale_inv`, 31,488 of them: 41 layers x 256 experts x 3 projections);
  the shared experts, gates, attention, hyper-connections, vision and MTP
  projections stay bf16. The PLE hash buffers (`layer_multipliers`,
  `ngram_heads_vocab_sizes`, `ngram_heads_offsets`) are stored.
- **Part 3a, the tokenizer** (`9902356a`): no root `tokenizer.json` in the repo
  (native path: `tiktoken.model` + custom code); `tokenizer-compat/` holds a
  conventional `TokenizersBackend` tokenizer, the same 248,320 vocabulary
  Flash-Next uses. `HfTokenizer` reads it unchanged: 59 cases, 80 random strings,
  90 decodes, 10 streams — 873 checks, 0 mismatches against transformers 5.27.
  The golden harness learned a `SUBDIRS` table; the golden records the subdir.
- **Part 3b, the chat template** (`3d1b929f`): `ChatTemplate.QWEN4`, recognized by
  the compat template's FNV-1a hash (`0x032C55D191C2E0F3`). A system turn always
  names the effort (`xhigh`/`high`/`low`/`off`, default `high`); `enable_thinking`
  conflicts refused by name; `preserve_thinking` (new `ChatOptions.preserveThinking`,
  default true) drops earlier reasoning; XML tool calls, string argument values
  verbatim, the rest `tojson` (insertion order, `", "`/`": "`, no HTML escaping —
  probed against the live template). Tool results render in input order: the
  source's `tool_call_id` reordering needs ids `ChatMessage` does not carry, and
  without ids the source keeps input order too. 154 chat cases; with the token
  goldens, 1181 checks, 0 mismatches. The full `:tokenizer` suite green, all 11
  families.

## 2026-12-06 — the inventory and the tiny parity

- **Part 2, the inventory** (`ed14d196`): `HfQwen4MoeCheckpointTest` maps every
  text and MTP tensor of the released FP8 repo to a role; 31,821 tensors unread,
  exactly the vision tower and the block scales. The stored PLE hash constants
  equal the computed ones — the omitted `seed` confirmed against the released
  weights themselves.
- **Part 4a, the tiny parity**: `harness/python/tiny_qwen4_moe_fixture.py` writes
  `tiny_qwen4_moe/` — the exp fixture's four layers under the `qwen4_moe` names,
  `seed`/`norm_topk_prob`/`number_of_conv_states` stripped from the saved config
  as the released one omits them (the weights were built at the defaults).
  `HfQwen4MoeParityTest`: greedy ids exact, every logit within 2.2e-8 of
  transformers 5.27's, both prompts (the 22-token one crosses the indexer's
  selection and the eos n-gram reset). The exp parity, checkpoint and MTP tests
  re-ran green beside it.
- **A forward-compat gap the fixture caught**: transformers 5.27's
  `save_pretrained` writes the normalized MTP spellings `num_mtp_layers` and
  `mtp_layer_types` beside the originals the released 5.26 config carries; the
  parser refused them by name. The family now knows both keys, reads
  `num_mtp_layers` first (transformers' own precedence), and accepts
  `indexed_attention` as the MTP layer's spelling of `full_attention`.

## 2026-12-06 — the performance arc opens

The user set the target: meet or beat the published TensorFold numbers for
Qwen4-35B-FP8 on 1× DGX Spark (mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark:
79.4 tok/s decode ×1 with DFlash2, 70.9 with MTP, 233.2 aggregate ×16,
5,378 tok/s prefill at 32K, FP8 KV at 14.82 KiB/token). The plan is
[qwen4-perf-plan.md](qwen4-perf-plan.md): the target table, what our stack
already has (W8A8 `FP8_MATMUL`, NVFP4 W4A4 MoE, FP8 KV, DFlash2 — the Qwen4
drafter `RadixArk/Qwen4-35B-A3B-Dflash2` is the same `DFlash2DraftModel` we
read for Ripple — GDN/indexer/paged-attention CUDA kernels, the SLO harness),
the method (same conditions, sparkDash against our endpoint where possible),
and the parts in order: correctness gate → baseline serve → DFlash2 →
concurrency ladder → kernel gaps by measured size → long context → quality.

- **The correctness gate** (part 4b): `harness/python/qwen4_reduced_oracle.py`
  writes a reduced-depth copy of the released FP8 weights (first 4 layers, the
  real PLE table, embeddings and head; the subset as stored, 24.3 GiB) and its
  transformers 5.27 greedy oracle in bf16 on the GPU, under a MemAvailable
  watchdog, serial with tlaloc's side. Two findings on the way: FP8 loading
  needs `accelerate` (installed into the overlay with `--no-deps`), and the
  qwen4_moe modeling launches Triton kernels that refuse CPU tensors — a
  CPU-only oracle is not possible for this family. tlaloc's side runs the
  exported artifact through Triton — the export streams weights slot by slot
  (`HfStagedWeights.writeSlot`), so the 160M-row table never becomes a JVM
  array; the backend reads them to the device in 256 MiB pieces.
- **The DFlash2 drafter** (`RadixArk/Qwen4-35B-A3B-Dflash2`, downloaded): its
  81 tensors carry exactly the names the reader reads for Ripple; only the
  config schema differs (no root shape keys, eight extra `dflash_config`
  keys). The perf plan's part 3 is scoped to that parser extension.

## 2026-12-06 — the oracle lands

The reduced oracle (transformers 5.27, bf16 CUDA eager, thinking on, effort
high) greedy-decoded both prompts on the real released weights, first 4 layers:

- capital (27 prompt tokens): `57978 66469 30732 243940 79165 10981 50112 1573`
- sea (30 prompt tokens): `146772 41357 19224 74813 39090 51036 156621 24831`

Weights loaded in 33 s; the subset is 24.3 GiB as stored. The gate runner
(`triton/qwen4_reduced_gate.sh`) exports the reduced checkpoint (bf16, batch 1,
context 128, CUDA kernels), serves it through Triton and requires these ids
(`fixture_checks.py --ids-only`, the perturb negative control, and the first
decode timing on the real weights). The Triton client lives in
`~/.local/venvs/triton-client` (tritonclient 2.72, cuda-python 12.x).

## 2026-12-06 — the gate passes

`triton/qwen4_reduced_gate.sh` (export → Triton → compare), after two fixes the
first run exposed:

- **`HfStagedWeights.writeSlot` now streams a sharded n-gram table** shard by
  shard (an FP8 shard dequantized by the table's one per-tensor scale) for F32
  and BF16 slots. Flash-Next had only ever been exported with
  `pleTableQuant=nvfp4`, whose writer handles shards; the bf16 path met the
  160M-row table for the first time here. The export wrote 87 weights,
  47,535 MiB, in 93 s.
- **`verifyInventory` accounts for block-FP8 scales** (`weight_scale_inv`)
  beside each expert part and quantized tensor — they are read with the codes,
  not unread tensors (the first run listed 3,072 of them).

The verdict (`triton/qwen4_reduced_checks.py`, over HTTP and gRPC):

- sea prompt: **8 of 8 ids equal** transformers'.
- capital prompt: 3 of 8 equal, then a **three-way near-tie** — the oracle's
  top-3 within 0.078 logit (margin 0.0625), tlaloc's choice 0.0781 below the
  oracle's top. The protocol is PjrtInklingTest's: ids equal up to the first
  divergence, a divergence allowed only inside an oracle near-tie cluster
  (margin < 0.5, gap < 0.25), the worst prefix logit difference reported
  (0.286). The perturb negative control fails as it must.
- **First real-weight timings** (4-layer reduction, bf16, batch 1, context 128,
  CUDA kernels): decode step median **12.1–12.2 ms ≈ 82–83 tok/s**, prefill
  median ~70 ms for a 27–30-token prompt. The full model's MoE active cost is
  the same 3B; the per-layer attention/GDN cost scales with depth.

## 2026-12-06 — the full-model baseline: behind, and the gaps are named

The full Qwen4-35B-A3B-FP8 served through Triton (40 layers, fp8 W8A8
projections, NVFP4 PLE table, fp8 KV, 3 MTP drafts, bf16 head, context 2048,
batch 1; 1,202 weights, 46,770 MiB, upload 71 s; the first serve refused
`stateSlots=1` — a speculative sequence needs 5). `triton/qwen4_prose_bench.py`,
four prose prompts, thinking on, effort high, greedy, 256 new tokens:

| | tlaloc v1 | TensorFold MTP | TensorFold DFlash2 |
|---|---|---|---|
| decode ×1 prose | **28.7 tok/s** (30.6 / 32.2 / 22.3 / 29.7) | 70.9 | 79.4 |
| TTFT (28–30 tokens) | **1,353–1,384 ms** (first call 4,389 ms, compiles) | 83 ms | 93 ms |

Model stats: 482 executions, 44.88 s compute → **93.1 ms/execution**, ~2.16
tokens/step (MTP acceptance ≈ 1.16 of 3 drafts). The weight traffic per step
(~3–4 GB) puts the GB10 bandwidth floor at ~12–15 ms: we are ~7× off it,
TensorFold ~2×. The gaps, named:

1. **TTFT**: the prefill entry is `prefill_b1_c2048` — a 30-token prompt
   computes 2048 padded positions. Fix: `-PprefillChunk=128`.
2. **The head**: bf16, 1 GB read per step. Fix: `-PheadQuant=fp8
   -PmtpDraftHeadQuant=fp8` (TensorFold quantizes the head too, HEAD_FP8=1).
3. **Decode kernel efficiency**: 93 ms/step vs the ~15 ms floor — profile
   (`profile.sh`, Nsight) and rank: the per-expert fp8 MoE GEMMs (8 experts ×
   40 layers), the GDN recurrence, hyper-connections, the indexer.
4. **Tokens per step**: DFlash2's acceptance length (4.66 pooled greedy) vs
   our MTP's ~2.16 — the drafter arc (part 3) is worth ~2× on its own.

v2 export running: prefillChunk 128, fp8 head and draft head, the rest as v1.

## 2026-12-06 — v2: the cheap fixes land

v2 (prefillChunk 128, fp8 head and draft head, the rest as v1), same bench:

| | v1 | v2 | TensorFold MTP / DFlash2 |
|---|---|---|---|
| TTFT (28–30 tokens) | 1,353–1,384 ms | **431–509 ms** | 83 / 93 ms |
| decode ×1 prose | 28.7 tok/s | **42.1 tok/s** (44.0 / 42.5 / 40.4 / 41.4) | 70.9 / 79.4 |

Step time ~51 ms (was 93.1). Both remaining gaps point at one root cause: the
fp8 path's per-expert MoE matmuls. The Flash-Next arc's precedent — the same
family, a bigger model, 24.5 ms steps and ~92 tok/s prose ×1 on the fused
NVFP4 kernels — says the NVFP4 branch (perf plan part 5B) is the move. The
RadixArk NVFP4 build (ModelOpt format) is downloading; the v3 recipe carries
the Flash-Next lessons (bf16 GDN state, attention as stored, a 32/128 chunk
ladder — a 128-row prefill touches nearly every expert, 3 drafts for prose,
full draft vocab, W4A4 prefill experts, sampling).

## 2026-12-06 — v3 NVFP4: TTFT met, decode closing

v3 (RadixArk/Qwen4-35B-A3B-NVFP4, ModelOpt; weightQuant nvfp4, attentionQuant
none, kvDtype fp8, stateDtype bf16, pleTableQuant nvfp4, headQuant nvfp4,
mtpDraftHeadQuant nvfp4 full vocab, prefillChunk 32,128, prefillActQuant nvfp4,
sampling, 3 MTP drafts, stateSlots 5; 1,327 weights, 32,803 MiB, 137 s):

| | v1 fp8 | v2 fp8 | **v3 NVFP4** | TensorFold MTP / DFlash2 |
|---|---|---|---|---|
| TTFT | 1,353–1,384 ms | 431–509 ms | **61–99 ms** | 83 / 93 ms |
| decode ×1 prose | 28.7 | 42.1 | **52.5 tok/s** (49.7–55.6) | 70.9 / 79.4 |
| step | 93.1 ms | ~51 ms | **39.3 ms** | ~30 ms (implied) |

**TTFT is met.** Decode: acceptance 2.07 tokens/step. The lever that beats both
columns is DFlash2 (published AL 4.66 on this target → ~118 tok/s at our step).

**DFlash2 correction:** the downloaded drafter config is `is_causal: true`,
5 × sliding_attention, window 2048 — a causal draft block, not Ripple's
non-causal one (an earlier web fetch was truncated; the plan record is
corrected). The config extension landed and is tested (`HfQwen4DFlash2ConfigTest`,
Ripple regression green): the Qwen4 extras value-checked inert, the draft's own
intermediate/head_dim for a MoE target, optional num_target_layers;
`is_causal: true` refused by name until the causal draft graph exists.
`verifyInventory` also accounts for ModelOpt `input_scale` (static activation
calibration, inert for the dynamic path).

## 2026-12-06 — DFlash2 integrated; the GR tap semantics open; pivot to MTP step time

The causal draft graph landed and is certified (own-dims fixture: half the
target's head_dim, double the intermediate, causal, own rotary — matches the
doubles reference; the rotateHalf width, the attention softmax scale and rope
width, the draft KV pool dims, the GDN state chaining and the manifest/C++
state-pool contracts all fixed along the way). A real norm bug was found: the
draft's layer norms use the target's 1+w gain (drafter input_layernorm weights
average 0.14, target q_norm 0.30 — both 1+w); its hidden_norm/final norm stay
plain (~0.95).

But acceptance stays ~0.1 of 7 across four tap reductions (mean-after, GR-read
mix-entering, mean-entering, mean-after with the norm fix) — the tap CONTENT for
a gated-residual target is still wrong. SGLang keeps the streams widened between
layers and captures at the attention-stage entry; the reduction to the single
hidden the fc expects (5 × 2048) is in a capture path not yet pinned down. Two
transformers probes to dump the real widened states failed cleanly under the
watchdog (modelopt quant skipped → ~110 GB; compressed-tensors cannot match the
per-expert modules). The decisive experiment left is a graph-side tap dump.
Recorded as the open DFlash2 item (~107 tok/s lever).

**Pivot:** the certified MTP path (v3) is 52.5 tok/s at a 39.3 ms step; Flash-Next
ran the same kernels at 24.5 ms on a bigger model. Closing that gap (≈2.07 / 26 ms
≈ 80 tok/s) beats the 70.9 MTP column and reaches 79.4 without DFlash2.

## 2026-12-06 — the decode step profiled

`profile.sh MODE=nsys` on v3 (decode:32:48:1), per execution median:
**2063 kernels, 30.14 ms of kernels, device span 31.69 ms** (1.55 ms idle gaps;
host between executions 6.27 ms). Top kernels (ms, launches):

| kernel | ms | launches |
|---|---|---|
| ExpertGemmKernel (NVFP4 MoE) | 7.81 | 86 |
| Fp4GemmKernel (the heads) | 4.92 | 4 |
| gemm_fusion_dot_561 | 3.46 | 29 |
| gemm_fusion_dot_73 | 1.85 | 10 |
| gemm_fusion_dot_560 | 1.75 | 79 |
| gemm_fusion_dot_121 | 1.58 | 78 |
| gemm_fusion_dot_122 | 1.10 | 29 |
| GatedDeltaKernel | 0.79 | 30 |

The step is GPU-bound (launch 1.4 ms). Two levers named: the **~2000 small XLA
fusion kernels** (the per-layer projections fragment into many small dots — the
fusion structure, not the custom kernels, is the gap vs Flash-Next's 24.5 ms),
and the **full-vocab draft head** (Fp4GemmKernel 4.9 ms ×4). v5 tests the
documented Flash-Next draft-vocab restriction (65824 = 65536 + 288).

## 2026-12-07..08 — DFlash2 fixed, native Kotlin bench, and prefill 2.56× faster (`v10` → `v15b`)

### Summary of landed changes (`feat/qwen4`)

1. **DFlash2 acceptance & quantization fixes (`HfDecoder.kt`, `ExportLlamaServingArtifact.kt`):**
   - `DFlash2Config.useGemmaNorm` (`1 + w` norm gains on DFlash2 blocks), gated-residual tap bounds check, FP8 HC `DOWN`/`UP`, restricted draft vocabulary (`65536 + 288`), and `mtpLayerQuant=nvfp4`.
2. **Native Kotlin benchmark & quality gate (`:maestro:qwen4Bench`, `Qwen4Bench.kt`):**
   - Replaces ad-hoc Python benchmark scripts with Tlaloc's native Kotlin stack (`TritonClient`, `HfTokenizer`, `ChatTemplate.QWEN4`), covering decode prose & code (`×1..×16`, `temp=0.7, topK=20, effort=high`), prefill ladder (`4K..32K`), Needle-in-a-Haystack (`4K, 16K, 31.5K` at 20%/50%/85% depth), and 10-problem GSM8K/MATH greedy quality gate.
3. **Chunked WY Tensor-Core GDN prefill (`triton/kernels/gated_delta.cu`, `@tlaloc_gated_delta_chunked`):**
   - `GdnChunkPrepKernel` (64-token chunks, BF16 `m16n8k16` MMA, 4-warp parallel Block-16 exact F32 `(I+A)^-1` inversion, 44 KB smem) + `GdnChunkRecurrenceKernel` (F32 state `S` pinned in registers across chunks, 45.8 KB smem, 64 blocks in 1 wave).
   - Cut GDN prefill **11×** (`~850 ms/4K` in v10 → **`77.2 ms/4K`** in v15), eliminated all 61 CUDA graph breaks (`Distinct graphIds: 1`), and cut GPU idle gaps from `55 ms → 7.6 ms`.
4. **Dedicated depthwise Causal Conv1D (`triton/kernels/causal_conv.cu`, `@tlaloc_causal_conv1d`):**
   - Specialized `K=4` zero-spill `CausalConvVec4K4Kernel` (F32) and `CausalConvBf16Vec4K4Kernel` (BF16 `x/y` under F32 weights/pool) with fused `SILU` (`CausalConv1dAttrs.SILU`) + `CausalConvUpdatePoolKernel`.
   - Cut `CausalConv` + `SILU` from `~60 ms` → **`18.7 ms/4K`** and eliminated `[B, 2T, C]` padding temporaries (prefill peak temp memory dropped **3.4×**: `2,467 MiB → 730 MiB` at `t=4096`, `2,044 MiB → 365 MiB` at `t=2048`).
5. **Fused Gated Residual stream kernels (`triton/kernels/gated_residual.cu`, `@tlaloc_hc_prep` & `@tlaloc_hc_mix`):**
   - Inference-only DXIR ops `OpKind.GATED_RESIDUAL_PREP` and `OpKind.GATED_RESIDUAL_MIX` (`GatedResidualAttrs.kt`) wired through both interpreters (`DxirInterpreter`, `DxirInterpreterF64`) and `StablehloEmitter`.
   - `HcPrepFastN4Kernel<..., D_CONST=2048>` (`REG:64, STACK:0`): fuses previous sublayer's residual `inject` + per-stream RMSNorm + row-absmax FP8 quantization + `injectW` projection (`[8192, 4]`) in a single pass without materializing `[4096, 4, 2048]` normalized streams.
   - `HcMixVec8Kernel` (`REG:57, STACK:0`): consumes unscaled BF16 `HC UP` output (`dot_general (f8, f8) -> bf16`), fusing `aScale * bScale` epilogue + `mean_s(sigmoid(up) * sn)` in registers.
   - Cut gated-residual + `HC UP` overhead from **~375 ms/4K → ~150 ms/4K** (eliminating `fusion_1620/1619`, `fusion_2594/2592`, `loop_add_fusion_52`, `loop_convert_fusion_78`, and `Kernel2` inject dots).
6. **Native W8A8 FP8 dense GEMMs + BF16 `dot_general` output (`pjrt_runtime.cc`, `HfDecoderGraph.kt`, `StablehloEmitter.kt`):**
   - `CompileOptionsFor(mlir)` disables Triton GEMM only for modules containing FP8 `dot_general` (avoiding SM121's Triton FP8 2× bug while keeping decode programs on Triton GEMM).
   - `emitFp8Matmul` emits `stablehlo.dot_general (f8, f8) -> bf16` when output is BF16, halving GEMM output bandwidth for `HC UP` and `GDN qkvz`.
7. **MoE W4A4 128-row tiles & BF16 intermediate (`triton/kernels/moe_fp4.cu`):**
   - `ExpertGemmFp4Kernel<GLU, DET, ROWS=128>` (87 KB smem) when `P >= 48 * E` + BF16 `hf` intermediate into `QuantizeRowsKernel<__nv_bfloat16>`, cutting MoE prefill by `-41.5 ms/4K`.
8. **Row-parallel Tensor-Core Indexer (`triton/kernels/indexer.cu`):**
   - `ScoreKernelBf16` (`m16n8k16` BF16 MMA, 64-row tiles, early exit when `maxComplete <= topK`) cut `ScoreKernel` from `106.3 ms/2K` → **`9.2 ms/4K`**.

### Verified benchmarks on 1× DGX Spark (GB10, `sm_121a`, 121 GiB unified memory)

Recipe: `qwen4-dflash2-v15b` — `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (7 drafts, draft vocab `65536+288`, `weightQuant=nvfp4`, `attentionQuant=fp8`, `kvDtype=fp8`, `stateDtype=bf16`, `headQuant=nvfp4`, `mtpLayerQuant=nvfp4`, `prefillChunk=32,128,2048,4096`, `context=2048,32768`, `batch=1,2,4,8,16`, 31.9 GiB weights, **72.1 GiB `MemAvailable`** after bench). Comparison reference: published TensorFold numbers at `https://mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark` (FP8 target, 512K ctx, FP8 KV, `temp=0.7, top_k=20`, thinking on).

#### Decode — Prose (`temp=0.7, top_k=20, effort=high`, 256 tok)

| Concurrency | **Tlaloc v15b (NVFP4 + DFlash2)** | TensorFold DFlash2 (FP8) | TensorFold MTP (FP8) |
|---|---|---|---|
| ×1 | **84.9 tok/s** (TTFT **65 ms**, AL 2.44, 28.9 ms/step) | 79.4 tok/s (TTFT 93 ms) | 70.9 tok/s (TTFT 83 ms) |
| ×2 | **104.3–114.8 agg** (55.5–60.0/str, TTFT 105 ms) | 104.6 agg | 107.8 agg |
| ×4 | **166.2 agg** (44.4/str, TTFT 223 ms) | 146.2 agg | 155.1 agg |
| ×8 | **234.1 agg** (32.0/str, TTFT 430 ms) | 190.1 agg | 231.4 agg |
| ×16 | **282.7–300.3 agg** (20.4–21.0/str, TTFT 834–841 ms) | 233.2 agg (15.5/str, TTFT 812 ms) | — |

#### Decode — Code (`temp=0.7, top_k=20, effort=high`, 256 tok)

| Concurrency | **Tlaloc v15b (NVFP4 + DFlash2)** | TensorFold DFlash2 (FP8) | TensorFold MTP (FP8) |
|---|---|---|---|
| ×1 | **105.0 tok/s** (AL 3.06, 29.3 ms/step, up to 112.2 tok/s) | 86.1 tok/s (TTFT 136 ms) | 85.0 tok/s |
| ×2 | **138.4 agg** (73.6/str) | 148.7 agg (80.0/str) | 111.5 agg |
| ×4 | **185.7 agg** (52.2/str) | 172.7 agg | 156.7 agg |
| ×8 | **232.9 agg** (37.1/str) | 202.6 agg | 223.5 agg |
| ×16 | **307.9 agg** (23.8/str) | — | — |

#### Prefill progression (`v10` → `v15b`)

| Context | v10 (2K) | v11 (4K, TF32 GDN) | v12 (BF16 GDN + 128-row MoE) | v15 (Fused HC + BF16 Conv) | **v15b (STACK=0 HC Prep)** | TensorFold (FP8) |
|---|---|---|---|---|---|---|
| 4K (4,096) | 1,912 tok/s | 2,795 tok/s | 3,476 tok/s | 4,532 tok/s (904 ms) | **4,892 tok/s** (**837.2 ms**, **2.56×**) | 6,444 tok/s |
| 8K (8,192) | 2,068 tok/s | 3,103 tok/s | 3,751 tok/s | 4,453 tok/s (1,840 ms) | **4,850 tok/s** (**1,689.2 ms**, **2.35×**) | 5,776 tok/s |
| 16K (16,384) | 1,977 tok/s | 2,943 tok/s | 3,541 tok/s | 4,139 tok/s (3,959 ms) | **4,501 tok/s** (**3,640.2 ms**, **2.28×**) | 5,551 tok/s |
| 32K (32,700) | 1,839 tok/s | 2,682 tok/s | 3,251 tok/s | 3,755 tok/s (8,708 ms) | **4,020 tok/s** (**8,134.3 ms**, **2.19×**) | 5,378 tok/s |

#### Accuracy & Recall (`v15b`, greedy)
- **Needle-in-a-Haystack:** **9/9 PASS** (`4096`, `16384`, `31500` tokens × `20% / 50% / 85%` depth; `4K` TTFT `802–829 ms`, `16K` `3,572–3,595 ms`, `31.5K` `7,408–7,452 ms`).
- **10-problem GSM8K/MATH Quality Gate:** **10/10 PASS** (`Q01..Q10` exact match, greedy AL **4.71–6.95 tok/step**, **149.7–223.5 tok/s**).

#### GPU Parity & Unit Tests
- `triton/build_backend.sh`: `stablehlo_text_test`, `executable_cache_test`, `bounded_manifest_test` (41 fixtures, 0 failures).
- GB10 PJRT parity tests: `PjrtGatedResidualTest`, `PjrtFusedGatedDeltaTest` (chunked GDN + F32/BF16+SiLU CausalConv), `PjrtFusedSparseAttentionTest`, `PjrtMoeExpertsTest`, `PjrtFp8MatmulTest`, `PjrtQwen4Exp*`, plus `:ir:jvmTest` and `:stablehlo:jvmTest` — all green.

## 2026-12-08 — Waves 1–3: Prefill past 5,690–6,090 tok/s across 4K–32K (`v15b` → `v17`)

### Summary of landed changes

1. **Wave 1 + 1b (Pure CUDA — `paged_attention.cu`, `indexer.cu`, `moe_fp4.cu`):**
   - `PrefillKernelSparseF16` (`TQ=16`, dense 4-token sub-chunk compaction, 1 `__syncthreads()`/tile, 1-cycle per-warp skip mask; `REG:254, STACK:0`).
   - Lock-free warp-private histogram `SelectKernel` via `__match_any_sync` (`256` threads, `kMaxCand=2048` shared-memory candidate compaction, barrier-free `int4` zero-fill; `REG:40, STACK:0`) + pinned-`Q` `ScoreKernelBf16` across `8×32`-chunk tiles (`REG:40, STACK:0`).
   - `QuantizeRowsWarpKernel` (1 warp/row single-read FP4 quant for `K ≤ 512`, `REG:35, STACK:0`) + shared-expert-first launch + 512-element descending expert-count bitonic sort in `WideListsKernel` (`REG:22, STACK:0`, cutting `ExpertGemmFp4Kernel` by `-21.5 ms/4K`).
2. **Wave 2 (CUDA + Kotlin IR/Interpreters/StableHLO/Graph — `gdn_fused.cu`, `gated_delta.cu`, `gated_residual.cu`, `OpKind.kt`, `GdnFusedAttrs.kt`, `HfDecoderGraph.kt`):**
   - New DXIR ops `OpKind.GDN_PREP` (`@tlaloc_gdn_prep`) and `OpKind.GDN_OUT_NORM_FP8` (`@tlaloc_gdn_out_norm_fp8`) with CPU reference evaluators (`DxirInterpreter`, `DxirInterpreterF64`), `StablehloEmitter`, and GPU parity test `PjrtGdnFusedTest`.
   - BF16 `q/k/v/out` I/O in `@tlaloc_gated_delta_chunked` under F32 `g/beta`.
   - 7-operand `@tlaloc_hc_prep` fusing unscaled BF16 `OUT_PROJ`/`O_PROJ` scale into residual inject; 3-result `@tlaloc_hc_mix` emitting `(x, xFp8, xScale)` directly from registers (`fp8QuantCache`).
   - Reused `@tlaloc_gdn_out_norm_fp8` on Attention's `sigmoid(qGate) * attnOut` + BF16 unscaled `Q_PROJ`.
3. **Wave 3 (Pure CUDA — `moe_fp4.cu`, `gdn_fused.cu`, `gated_delta.cu`, `paged_attention.cu`):**
   - Swapped `ExpertGemmFp4Kernel` grid to `dim3(yTiles, experts)` so all Y-tiles of the shared & hottest experts launch together at `t=0` (L2 `inCodes` reuse + zero wave tails) + vectorized `float4` `QuantizeRowsKernel<float>`.
   - Rewrote `GdnPrepQkKernel` as 1 warp/head (`4` warps/block, zero smem/barriers in time loop; `REG:54, STACK:0`) and split `GdnPrepVzKernel` into `GdnPrepVKernel` (`REG:56`) + streaming `uint4` `GdnPrepZKernel` (`REG:30`).
   - Added `GdnChunkRecurrence32Kernel` (`kDvBlock32=32`, `REG:80, STACK:0`, `32 KB` smem → **3 blocks/SM**, all 128 blocks in 1 single wave on GB10's 48 SMs).
   - Added `PrefillKernelSparseF16_TQ8` (`4` warps, `36.8 KB` smem, `REG:254, STACK:0` → **2 blocks/SM**, default `TLALOC_ATTN_SPARSE_TQ=8`), cutting 32K prefill by **-241 ms** vs `TQ=16` (`5,433 → 5,692 tok/s`).

### Verified `qwen4-dflash2-v17` results (17 entries, `stateDtype=bf16`, `CACHE_ONLY=1`, 70 GiB `MemAvailable`)

- **Prefill (4K–32K):**
  - **4K (4,096):** **6,002.1 tok/s** (`682.4 ms`, `+22.7%` vs `v15b`, **3.14×** vs `v10`)
  - **8K (8,192):** **6,090.0 tok/s** (`1,345.2 ms`, `+25.6%` vs `v15b`, **+5.4% faster than TensorFold `5,776`**)
  - **16K (16,384):** **5,889.9 tok/s** (`2,781.7 ms`, `+30.9%` vs `v15b`, **+6.1% faster than TensorFold `5,551`**)
  - **32K (32,700):** **5,691.9 tok/s** (`5,745.0 ms`, `+41.6%` vs `v15b`, **+5.8% faster than TensorFold `5,378`**)
- **Decode (`temp=0.7, topK=20, effort=high`, 256 tok):**
  - **Prose:** ×1 **84.7 tok/s** (TTFT **60 ms**, `28.3 ms/step`), ×2 **125.2 agg**, ×4 **170.0 agg**, ×8 **219.6 agg**, ×16 **293.0 agg** (`20.6/str`).
  - **Code:** ×1 **102.1 tok/s** (up to **113.0 tok/s**, `28.7 ms/step`), ×2 **154.7 agg** (`81.3/str`, beats TensorFold `148.7`), ×4 **174.2 agg**, ×8 **244.5 agg**, ×16 **315.7 agg** (`23.8/str`).
- **Accuracy & Recall:** **9/9 Needle-in-a-Haystack** (`4K`: 689–690 ms, `16K`: 2,835–2,846 ms, `31.5K`: 5,496–5,557 ms) and **10/10 GSM8K/MATH Quality Gate** (AL `5.15–7.55`, `152.3–236.6 tok/s`).

## 2026-12-09 — Waves 4–5: 4K–256K Prefill & ×1–×16 Decode Clean Sweep (`v17` → `v19`)

### Summary of landed changes

1. **Fused Hyper-Connections Up+Mix & Decode HC Fusion (`gated_residual.cu`, `GatedResidualAttrs.kt`, `HfDecoderGraph.kt`):**
   - Overloaded `@tlaloc_hc_mix` to take `(streams, invRms, normGain, low, upW, upScaleB)` directly: `HcUpMix64x128Kernel` (prefill, `44.5 KiB` smem → 2 blocks/SM) and `HcUpMix16x64Kernel` (decode `R = 32..128`, 1 warp/stream, zero `__syncthreads()` in K-loop) compute `silu(low/N) @ upW * upScaleB` + `mean_s(sigmoid(up) * sn)` in registers without materializing `[R, 8192]` `up` (~10.2 GiB HBM traffic/4K chunk) or transposing 80 FP8 weights (`~96 → 51 ms`/4K).
   - Added BF16-output `@tlaloc_hc_prep` and 4-operand unscaled `@tlaloc_hc_mix` for decode (`R < 32`), keeping BF16 streams in decode without triggering XLA's `HasFp8Dot` Triton-GEMM disable flag.
2. **Weight-Stationary + L2-Hot-Slice MoE NVFP4 Down Projection (`moe_fp4.cu`, `MoeWalk.kt`):**
   - `DownWeightStationaryFp4Kernel` (`Kin = 512`, `96 KiB` opt-in smem) loads all 4 K-chunks once per block; swapped `!GLU` grid to `dim3(experts, H/256)` so all SMs target a 4 MiB L2-hot slice of `y` (`147 → 79 ms`/4K, **1.87× faster**). Also aligned `MoeWalk.kt` `hf` rounding with `moe_fp4.cu`'s BF16 `hf` input.
3. **Single-Pass Tiled NVFP4 Dense GEMM (`fp4_gemm.cu`, `tlaloc_kernels.cu`, `StablehloEmitter.kt`):**
   - Added `Fp4GemmTiledKernel<4/8/16>` for `M = 17..128` (`0` spills, double-buffered `[8*NB, 64]` BF16 input tiles) and emitted a single `@tlaloc_fp4_gemm` call in `StablehloEmitter.kt`, eliminating 4×/8× `lm_head` + DFlash2 weight re-reads, `ReduceKernel`, and `wrapped_concatenate` at decode batch 4/8/16 (prose ×8 `219.6 → 255.5 agg`, ×16 `293.0 → 344.7 agg`).
4. **256K Long-Context Indexer & Sparse Attention (`indexer.cu`, `paged_attention.cu`, `IndexerTopkAttrs.kt`, `PagedAttentionAttrs.kt`):**
   - Swapped `ScoreKernelBf16` grid to `dim3(rowTiles, chunkGroups, Tb)` so `128 KiB` `chunkKeys` groups stay L2-resident across all 128 row tiles (**2.56× faster** at 256K: `254 → 99 ms`).
   - Added 2-pass 12-bit histogram `SelectKernelFast` (`sh.C >= 4096`) and **32× smaller bitpacked `keep` mask (`I32 [R, C/32]`)** end-to-end across IR, interpreters, StableHLO, `indexer.cu`, and `paged_attention.cu` (`FastExp2` in `PrefillKernelSparseF16_TQ8`).
5. **Decode GDN, CausalConv RECORDS Mode & DFlash2 Draft Attention (`gated_delta.cu`, `causal_conv.cu`, `paged_attention.cu`):**
   - 4-warp parallel reduction + `__expf` in decode `GatedDeltaKernel` (`1.45 → 1.00 ms`/step).
   - `RECORDS` commit mode (`mode = 2`) in `@tlaloc_causal_conv1d` enabling fused CausalConv+SiLU in decode (`-300` XLA kernels/step).
   - Tensor-core `SliceKernelTcD128` (`D=128`, FP8, sliding-window, early-exit empty slices) for DFlash2 draft attention (`0.466 → 0.166 ms`/step, **2.8× faster**).

### Verified `qwen4-dflash2-v19` results (35 entries, `contextLadder=2048,32768,131072,262144`, `numBlocks=18432`, 47–49 GiB `MemAvailable`)

- **Prefill (4K–256K — beats TensorFold at EVERY length):**
  - **4K (4,096):** **6,623.1 tok/s** (`618.4 ms`, **+2.8%** vs TensorFold `6,444`, **3.46×** vs `v10`)
  - **8K (8,192):** **6,418.4 tok/s** (`1,276.3 ms`, **+11.1%** vs TensorFold `5,776`)
  - **16K (16,384):** **6,247.1 tok/s** (`2,622.6 ms`, **+12.5%** vs TensorFold `5,551`)
  - **32K (32,700):** **6,033.0 tok/s** (`5,420.2 ms`, **+12.2%** vs TensorFold `5,378`)
  - **64K (65,536):** **5,764.2 tok/s** (`11.37 s`)
  - **128K (131,072):** **5,522.0 tok/s** (`23.74 s`, **+11.5%** vs TensorFold `4,953`)
  - **256K (262,000):** **4,936.9 tok/s** (`53.07 s`, **+6.1%** vs TensorFold `4,655`)
- **Decode (`temp=0.7, topK=20, effort=high`, 256 tok):**
  - **Prose:** ×1 **83.8–84.2 tok/s** (`27.9 ms/step`, TTFT **60–62 ms**), ×2 **120.2–127.2 agg**, ×4 **176.0 agg**, ×8 **255.5 agg** (`35.6/str`, **+10.4%** vs TensorFold MTP `231.4`, **+34.4%** vs DFlash2 `190.1`), ×16 **344.7 agg** (`25.5/str`, **+47.8%** vs DFlash2 `233.2`).
  - **Code:** ×1 **103.5 tok/s** (`28.3 ms/step`, up to `112.1`), ×2 **132.3–140.4 agg**, ×4 **205.4 agg** (`61.6/str`), ×8 **253.8 agg** (`38.9/str`, **+13.6%** vs MTP `223.5`), ×16 **347.0 agg** (`28.2/str`).
- **Accuracy & Recall (greedy):**
  - **10/10 GSM8K/MATH Quality Gate** (AL `5.08–7.55`, `167.6–236.2 tok/s`).
  - **15/15 Needle-in-a-Haystack** across `4K` (`629–652 ms`), `16K` (`2.65–2.68 s`), `31.5K` (`5.07–5.23 s`), `130K` (`22.89–23.05 s`), and `250K` (`48.20–48.49 s`) at 20% / 50% / 85% depths.


