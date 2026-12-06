# Qwen4-35B-A3B-FP8 on the GB10: performance plan

Branch `feat/qwen4`. Companion to [qwen4-plan.md](qwen4-plan.md) (correctness)
and [qwen4-progress.md](qwen4-progress.md). Goal: meet or beat the published
TensorFold numbers for the same checkpoint on the same machine, with every
claim measured here, and close the gaps that remain.

## The target (mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark, fetched 2026-12-06)

TensorFold (`flashnext`, Zig + CUDA, sm_121), 1× DGX Spark, `Qwen4-35B-A3B-FP8`,
512K context, FP8 KV, temp 0.7 / top_k 20, thinking on, measured with sparkDash
(github.com/MiaAI-Lab/sparkDash). DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`
(block 8) by default; `DFLASH=0` selects the built-in MTP drafter.

| Metric | DFlash2 | MTP |
|---|---|---|
| Decode prose ×1 | **79.4 tok/s**, TTFT 93 ms | 70.9 tok/s, TTFT 83 ms |
| Decode prose ×2 | 104.6 agg | 107.8 agg |
| Decode prose ×4 | 146.2 agg | 155.1 agg |
| Decode prose ×8 | 190.1 agg | 231.4 agg |
| Decode prose ×16 | 233.2 agg | — |
| Decode code ×1 | 86.1 tok/s | 85.0 tok/s |
| Prefill 4K / 32K / 128K / 256K | 6,444 / 5,378 / 4,953 / 4,655 tok/s | ≈ same |

Their stack: FP8 weights (1×64 E4M3 for dense/head/HC, 128×128 block for routed
experts), W8A8 prefill, BM=128/BK=64 3-stage MoE prefill, chunked WY tensor-core
GDN prefill (2.14×), Split-K hyper-connections, hardened QSA sparse attention,
FP8 KV at 14.82 KiB/token (55.43 GiB ≈ 3.89M tokens, 256-token pages),
SSD-backed PLE (0 VRAM), 16 streams, prefill chunk 4352.

## What we have (verified in the code, 2026-12-06)

- The `qwen4_exp` graph reads Qwen4 (this arc, parts 1–4a): GDN, PLE, indexer,
  MoE, hyper-connections, MTP — host and PJRT, tiny-fixture parity 2.2e-8.
- Serving: Triton backend + Kotlin endpoint, sequence mode, batched decode,
  chunked prefill, cohort wait, paged KV with reclaim. Flash-Next served at
  97.7 GiB of weights; Qwen3.6-35B-A3B NVFP4 served with 3 MTP drafts;
  Ripple-65B NVFP4 with its DFlash2 draft at 131K context, 4 streams.
- Quantized residency: `-PweightQuant=fp8` (per-channel e4m3 + f32 scales;
  `FP8_MATMUL` is **W8A8** with per-row activation scales), `nvfp4`
  (`fp4_gemm.cu`, `moe_fp4.cu` incl. W4A4), `pleTableQuant`, `headQuant`,
  `mtpLayerQuant`, `-PkvDtype=fp8`, `-PprefillActQuant`, `-PattentionQuant`.
  A block-FP8 checkpoint is dequantized on load and requantized to the chosen
  format — Qwen4-FP8 fits at ~57–60 GB of weights, not the ~110 GB of bf16.
- Custom CUDA kernels (`triton/kernels/`): `gated_delta.cu`, `indexer.cu`,
  `paged_attention.cu`, `moe_fp4.cu`, `moe_route.cu`, `fp4_gemm.cu`, `sample.cu`.
- DFlash2: `DFlash2DraftModel` read for Ripple; the Qwen4 drafter
  (`RadixArk/Qwen4-35B-A3B-Dflash2`) is the same architecture — block 8,
  5 layers, taps [19,23,27,31,35], mask id 248077, conv k=2, selector rank 256
  top-16. Export carries `draftCkptDir` and `:dflash2` in the model hash.
- Measurement: `triton/context_bench.py`, `multi_user_bench.py`,
  `:maestro:servedSloBench` (the November SLO sweeps), `profile.sh` + Nsight.

## Method

Same machine, same checkpoint, same conditions: prose and code prompts,
temp 0.7 / top_k 20 / thinking on for the decode ladder (sampling changes
speculative acceptance — greedy numbers are reported separately), TTFT at the
same prompt lengths, prefill ladder 4K–256K. Where possible run **sparkDash
itself against our OpenAI-compatible endpoint** so the client and prompts are
identical; otherwise our harness with the conditions written down. Every
number lands in the progress log with its command, commit and memory reading.
Heavy GPU steps run serially under a MemAvailable watchdog (the GB10's OOM
killer kills bystanders; cgroup caps do not constrain CUDA).

## Parts, in order

1. **Correctness gate (qwen4-plan part 4b).** A reduced-depth copy of the
   released FP8 weights (first 4 layers — 3 GDN + 1 indexed attention, the real
   PLE table, embeddings and head; ~50 GB bf16) greedy-decoded by transformers
   5.27 and by tlaloc on the GB10: ids equal, logits reported. No performance
   claim before this passes.
2. **The baseline serve.** Export Qwen4-FP8 with `weightQuant=fp8`,
   `pleTableQuant=fp8`, `kvDtype=fp8`, MTP drafts; serve through Triton and the
   endpoint; measure decode ×1 (prose, code), TTFT, prefill 4K/32K, memory.
   Compare against the MTP column (70.9 tok/s ×1). Tune cohort wait and
   prefill chunk with the November method.
3. **The DFlash2 drafter.** Downloaded 2026-12-06 (81 bf16 tensors, ~0.75 GiB).
   Its tensor names are exactly the ones the DFlash2 reader already reads for
   Ripple (`candidate_selector.*`, `attention_conv.*`, `mlp_conv.*`, the 5-tap
   `fc` [2048, 10240]); **only the config schema differs**: a minimal spelling
   with no root shape keys (heads, vocab, rope_theta, layer_types, …) and eight
   `dflash_config` keys the strict parser refuses (`attention_mode: gqa`,
   `mask_token`, `num_target_layers: null`, `output_multiplier: 1.0`,
   `final_logit_softcapping: null`, `projector_type: null`,
   `attention_sink_bias: false`, `attention_value_scale: null`). The work:
   extend `DFlash2Config.parse` to take the shapes from the target where the
   draft omits them, accept the inert-at-default keys with their values checked
   (refuse a non-default by name, as everywhere), and cross-check `mask_token`
   against `mask_token_id`. Then serve with it and measure against 79.4 tok/s ×1
   and the concurrency ladder; acceptance rate per prompt class recorded.
   The drafter's README (fetched 2026-12-06): 5 GQA layers (16 q / 2 kv heads,
   window 2048), verification width 8 (anchor + 7), 395M bf16 params; acceptance
   length greedy 5.80 GSM8K / 4.66 pooled (SpecForge, GB300, NVFP4 target,
   40,960 context). **Resolved against SGLang's source (2026-12-06):**
   `dflash.py`'s `_get_dflash_layer_attention_params` — no `layer_types` (the
   Qwen4 config's case) gives every layer `ENCODER_ONLY`, **non-causal full
   attention**, the graph we already read for Ripple; the README's "causal /
   window 2048" describes training, not this config's inference path.
   `dflash_utils.py`'s defaults: `attention_mode gqa`, `output_multiplier 1.0`,
   `attention_sink_bias false`, `attention_value_scale null`,
   `final_logit_softcapping null`, `projector_type null`, `mask_token
   "<|MASK|>"`. The extension: detect the minimal spelling, take heads/kv/
   vocab/rope from the target (the worker merges them), `head_dim =
   hidden_size / num_attention_heads` (128, not the target's 256 — sglang's own
   fallback), the draft's own `intermediate_size` (6144), five non-causal
   layers bounded by TRAINING_CONTEXT, and accept the inert-at-default keys
   with their values checked, refusing a non-default by name.
   **An alternative target exists:** `RadixArk/Qwen4-35B-A3B-NVFP4` — our
   native NVFP4 W4A4 MoE path (the Ripple kernels) could serve it; the published
   comparison is FP8, so FP8 stays the apples-to-apples baseline and NVFP4 is a
   candidate edge, quality-gated.
4. **The concurrency ladder.** ×2/×4/×8/×16 prose and code, aggregate and
   per-stream, TTFT; KV pool sized for the streams (FP8 KV, 256-token pages);
   cohort wait per the measured recommendations. Targets: 107.8 / 155.1 /
   231.4 / 233.2 aggregate.
5. **The kernel gaps, in measured order.** The v1 baseline (2026-12-06) named
   them: 93.1 ms/execution vs a ~12–15 ms bandwidth floor, ~2.16 tokens/step.
   **The fused MoE kernel is NVFP4-only** (`moe_fp4.cu`); the fp8 path runs
   per-expert matmuls (8 experts × 40 layers = 320/step) — the prime suspect.
   Two branches, both legitimate:
   - **B, the NVFP4 edge (first):** serve `RadixArk/Qwen4-35B-A3B-NVFP4`
     (ModelOpt format, our reader's) with the existing fused MoE (the
     Ripple/Qwen3.6 path), quality-gated (GSM8K/MATH subsets, the Ripple
     method). TensorFold's own drafter evaluation used this build.
     **The Flash-Next arc is the precedent** (`flash-next-plan.md`): the same
     family on NVFP4 ran 24.5 ms steps with 3 drafts, ~92 tok/s prose ×1 —
     above both TensorFold columns. Its lessons, applied to the v3 export:
     `-PstateDtype=bf16` (GDN state; −2.6 ms/step at 4 streams),
     `-PattentionQuant=none` (attention/GDN projections stay bf16 as stored —
     vLLM's acceptance came from that), `-PprefillChunk=32,128` (a 128-row
     prefill touches nearly every expert, ~18 GB; short prompts want short
     chunks), 3 drafts for prose ×1 (5 and 7 cost more step than they accept
     on prose), draft-head precision/vocab acceptance-neutral (full vocab
     kept), `-PprefillActQuant=nvfp4` (W4A4 prefill experts, opt-in, text
     changes slightly — quality gate), `-Psampling=true` (the temp 0.7/top_k 20
     comparison).
   - **A, FP8 parity:** a fused fp8 MoE kernel (new CUDA), for the
     apples-to-apples FP8 comparison. After B shows where the ceiling is.
   Profile a decode step and a prefill chunk (`profile.sh`, Nsight) and close
   the largest gaps first:
   - GDN prefill: chunked WY tensor-core form (their 2.14× claim) vs our
     `gated_delta.cu` prefill path.
   - MoE prefill: W8A8 tiling (their BM=128/BK=64 3-stage) vs our fp8/fp4 MoE.
   - Hyper-connections: Split-K over the streams (their −5.7 GB/chunk claim).
   - Indexer: long-context QSA kernel (their ~100× fewer global atomics).
   - PLE residency: our table is device-resident (~20 GB fp8); their SSD-backed
     0-VRAM form frees KV memory. Decide by measurement whether an SSD/mmap
     path beats device residency at 16 streams.
6. **Long context.** Prefill ladder to 128K–256K (targets 4,953 / 4,655 tok/s),
   512K default context, needle recall at several depths (their 100% claim),
   KV pool at 3.89M tokens.
7. **Quality gates.** GSM8K/MATH subsets and needle recall through the served
   endpoint (the Ripple/TwIL method), so a speed claim never rests on a
   degraded model. The FP8 requantization is ours, not the checkpoint's block
   layout — perplexity/argmax agreement against the bf16-dequantized reference
   recorded, as for Qwen3-0.6B int8.

## Honest risks

- Their numbers are unaudited here; sparkDash against both engines is the
  arbiter. If their page's conditions differ from what we can reproduce
  (e.g. output lengths), report both, never a silently easier setting.
- Our fp8 requantization is per-channel, theirs 1×64 dense / 128×128 experts;
  numerics differ slightly. Quality gates decide acceptability.
- 16 streams × 512K context × FP8 KV is 55+ GiB of KV beside ~58 GiB of
  weights: the pool arithmetic must be measured, not assumed.
- The GB10 is shared with the desktop: every heavy step under the watchdog,
  serially, and nothing else GPU-heavy running.
