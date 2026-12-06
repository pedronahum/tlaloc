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

## Next

- v5 (restricted draft vocab) result; then the fusion-structure work (the big
  lever) and the ExpertGemm efficiency.
- The DFlash2 GR tap-dump experiment (the ~107 tok/s acceptance lever).
- Quality gate (GSM8K/MATH); the sampled (temp 0.7) comparison; the concurrency
  ladder.
