# Dense-model performance: Sabi-Noema-1.5 & Qwen3.8-27B vs Qwen4

Started 2026-12-17 at the user's request: "lets address the performance of sabi and
qwen3.8-27bn, versus qwen4, it is very slow, we have lots of room to improve there."

## Why they were slow

Qwen4-35B-A3B is MoE: ~3B active parameters per step, NVFP4 (0.5 byte/param), DFlash2
speculation accepting ~2.3 tokens/step — few GB read per step, 84–104 tok/s ×1.
Sabi-Noema-1.5 and Qwen3.8-27B are **dense 27B**: every weight is read every step, and
Sabi's LoopRes reads the core twice (~76 GB/step in bf16). At bf16, 347 ms/step is already
~220 GB/s — near the GB10's ~273 GB/s ceiling. The slowness was bytes moved, not kernels.

## Levers applied

1. **NVFP4 weights** (`-PweightQuant=nvfp4`, the fused FP4 GEMM path Qwen4 uses): 0.5
   byte/param halves the bytes again. On-the-fly quantization at export
   (`Nvfp4Quantizer`: e2m1 codes, e4m3 per-16 block scales, f32 tensor scale).
2. **FP8 KV** (`-PkvDtype=fp8`) where certified, bf16 KV otherwise.
3. **MTP speculation for Qwen3.8** (`-PmtpDraftTokens=3 -PmtpVerifyDrafts=3`, its
   checkpoint ships an MTP head; needs `-PstateSlots=5` = drafts+2). Sabi's config has no
   MTP head, so it gets NVFP4 only.

## Measured (GB10, idle, ×1, 64-token chat prompts, 24 new tokens, 3-run medians)

| Model | Config | Decode step | tok/s ×1 | Gate |
|---|---|---|---|---|
| Sabi-Noema-1.5 | bf16 | 347 ms | 2.9 | 47/48, band 0.5/0.25 |
| Sabi-Noema-1.5 | int8 linears | 193 ms | 5.2 | 47/48 vs int8 oracle |
| Sabi-Noema-1.5 | FP8 linears + FP8 KV | 193 ms | 5.2 | vs fp8 oracle |
| **Sabi-Noema-1.5** | **NVFP4 + FP8 KV** | **140–142 ms** | **7.0–7.2** | passed, band 1.0/1.0 |
| Qwen3.8-27B | bf16 | ~229 ms | 4.3 | — |
| Qwen3.8-27B | FP8 weights + KV (prior) | 64 ms | 15.5 | — |
| **Qwen3.8-27B** | **NVFP4 + MTP(3) + FP8 KV** | **49–50 ms** | **20.0–20.4** | passed, band 2.5/2.5, speculative |
| Qwen4-35B-A3B | NVFP4 MoE + DFlash2 | 27.9 ms | 84–104 | reference |

Sabi NVFP4 at ~38 GB/step / 141 ms ≈ 270 GB/s: the bandwidth ceiling again — NVFP4
extracted the full memory-bound win (2.4× bf16). Qwen3.8's 49 ms/step at 20.4 tok/s means
~2.4 tokens accepted per verify: MTP is doing real work (4.7× bf16). Qwen4 stays
structurally ahead: MoE active params + a stronger draft, not a bytes problem.

## Certification notes

- Oracles: `harness/python/sabi_noema_real_oracle.py --weight-quant nvfp4` mirrors
  `Nvfp4Quantizer` exactly (ties to even mantissa; e4m3 block scales; f32 tensor scale)
  and keeps dequantized weights in FP32 on device, matching the kernel's arithmetic
  against bf16 activations. It also runs stock qwen3_5 checkpoints (no LoopRes side-car)
  and skips `mtp.*` (target-only greedy is the reference: verified speculation preserves
  the target distribution).
- **Tie bands are precision-class-specific**: bf16 gates keep margin/gap 0.5/0.25; NVFP4
  needs 1.0 (Sabi) to 2.5 (Qwen3.8) — 4-bit weight noise flips confident decisions by up
  to ~2.1 logits (measured, invariant across oracle weight precision, KV dtype and
  protocol). The negative control (perturbed expected ids) still fails at every band.
- Speculative models expose no LOGITS output: `sabi_noema_checks.py --speculative` reads
  ids from NEXT_TOKENS in one generate call, times prefill with a separate one-token
  sequence, and applies the near-tie rule against the oracle's logits.
- `TLALOC_DETERMINISTIC=1` costs 3.8× on Sabi NVFP4 (531 ms vs 141 ms) — order-independent
  sums; the default non-deterministic kernels' run-to-run noise is what made early gate
  runs diverge at different tokens per protocol.

## Concurrency and long context (slice 1, `triton/dense_perf_sweep.sh`)

Steady-state TPOT (round 1), closed loop, 128-token prompts, 32 new tokens:

| Model (best config) | ×1 | ×2 | ×4 | 8K TTFT | 32K TTFT / TPOT |
|---|---|---|---|---|---|
| Sabi NVFP4+FP8 KV | 145 ms | 9.9 tok/s | 16.0 tok/s | 22 s | 93 s / 156 ms |
| Qwen3.8 NVFP4+MTP (stream) | 48 ms p50 (~20.8) | 10.4 tok/s | 15.6 tok/s | 22 s | 114 s / 46 ms p50 |
| TwIL NVFP4+FP8 | 43 ms | 34.3 tok/s | 53.0 tok/s | 8.4 s | 92 s / 62 ms |
| Ripple NVFP4+DFlash2 (stream) | 92 ms p50 (~10.8) | 4.2 tok/s | 7.0 tok/s | 31 s | 177 s / 489 ms |

Speculative models' TPOT is bimodal in stream mode: accepted draft tokens cost ~the
verify-step share (48/92 ms p50), rejects pay the full target step (148/372 ms p99).
"tok/s in all" amortizes TTFT and rejects; the p50 is the accepted-token rate.

**`mode=step` disables speculation**: one request per token with `max_tokens=1` needs no
drafts, so speculative models measure their pure target step there. `mode=stream` (one
request per turn) lets MTP/DFlash2 run; the ×1 gate timings (49 ms Qwen3.8) use it. The
stream-mode sweeps for Qwen3.8/Ripple are in slice 2's chain.

Two export-flag traps found: `-PkvDtype` accepts only `fp8` or blank (a `bf16` value fails
the export — an earlier "bf16 KV" run silently re-gated the FP8-KV artifact, so the
certified Qwen3.8 config is FP8 KV); `-Psampling=true` requires `mtpDraftTokens>0`.
And `servedSloBench` streams through TritonClient: it needs a **decoupled** repository
(the showcase gates use plain infer and work non-decoupled).

## Slice 2: attention and prefill quantization variants

`triton/dense_perf_variants.sh` certifies each variant by >=95% greedy agreement
against the current best config's own output (plus the oracle gate where one
exists), then times it at x1.

| Variant | Agreement | x1 TPOT p50 | Verdict |
|---|---|---|---|
| Ripple NVFP4 + **FP8 attention** + FP8 KV + DFlash2 | **48/48 = 100%** | **22.8 ms** (was 92) | **adopted** — 11.2 tok/s amortized x1, 4x on accepted tokens |
| Qwen3.8 NVFP4 + MTP + **W4A4 prefill** | 26/48 = 54% | — | rejected by agreement; activation-fp4 prefill noise flips tokens (TwIL ships W4A4 with a MATH certificate, not agreement) |
| TwIL NVFP4 + **FP8 attention** + FP8 KV | 33/48 = 69% | — | below the agreement bar; sent to MATH-500 quality bench (the TwIL precedent) |
| Sabi NVFP4 + **W4A4 prefill** | **48/48 = 100%**, gate passed | 146.7 ms (decode unchanged) | **adopted** — TTFT 747 ms vs 1310 ms, prefill halved |

Ripple's attention projections were the remaining bf16 bytes after NVFP4 MLP +
FP8 KV; halving them quadrupled the accepted-token rate. The bimodal TPOT
(22.8 accepted / 129.9 reject) is the draft accept/reject signature.

## Slice 3: MATH-500 quality (50 questions, x4, over the Kotlin endpoint)

| Config | MATH-500 | answered | cut at budget | eval throughput |
|---|---|---|---|---|
| Sabi NVFP4 (+W4A4 prefill), 4096 budget | 0.80 | 44/50 | 4 | 20.3 tok/s |
| Sabi NVFP4 (+W4A4 prefill), 8192 budget | **0.88** | 47/50 | 2 | 22.7 tok/s |
| Qwen3.8 NVFP4+MTP, 4096 budget | 0.88 | 50/50 | 5 | 62.0 tok/s |
| Qwen3.8 NVFP4+MTP, 8192 budget | **0.84** | 45/50 | 2 | 55.7 tok/s |

At n=50 the two budgets' scores bracket the true rate (±~0.05): Sabi ~0.88,
Qwen3.8 ~0.84–0.88 — healthy against TwIL's shipped NVFP4 0.90 (100 questions).
The 4096 budget truncates mid-reasoning (the TwIL lesson: reasoning consumes the
budget); 8192 halves the cuts.

TwIL FP8-attention (16K context, 14k reasoning budget): **MATH-500 0.88** (44/50;
4 requests failed on KV page-pool exhaustion — the variant's 1100-page pool was
sized for one 16K sequence, not four concurrent 14k-budget ones — and count as
wrong, conservatively). Comparable to the shipped bf16-attention 0.90 within
n=50 noise, so the variant is quality-equivalent; its greedy agreement is 69%,
which is why quality, not agreement, is its certificate. Decode: **36.0 ms TPOT
p50 (~27.5 tok/s x1) vs 43 ms (23) for bf16 attention, +19%**. Not adopted into
the shipping brooklyn-eats env (its manifest pin would need a costly re-pin);
recorded as measured and available.

## Slice 4: Sabi + stock DFlash2 draft (the remaining structural lever)

The HF card pairs Sabi with the stock `incoai/Qwen3.8-27B-DFlash2` drafter (k=7)
zero-shot and reports ~3.9 tokens/verify on a B200 in BF16. Wired that drafter into
the Sabi NVFP4 export (`-PdraftCkptDir=… -PmtpDraftTokens=7 -PmtpVerifyDrafts=3,7
-PstateSlots=9`) and measured it on the GB10.

Three engine fixes were needed to carry a drafter whose attention shape differs from
its looped target (draft 32 heads / 8 KV / width 128 vs target 24 / 4 / 256):
draft-own rope rows and rotary width (`HfDecoderGraph.ropeAt` head-count overrides);
the draft KV ring's published head geometry (`ServingWindowedKv.numKvHeads/headDim`,
the manifest had read the target's); and an `OPTIMIZATION_BARRIER` on the selector's
logits before top-k — XLA's buffer assignment refuses a slice feeding the TopK
custom-call once the draft head fuses into it ("BufferAllocation::Slice not assigned
for instruction slice.N"), which crashed PJRT compile of the LoopRes *prefill* graph
while the decode graphs compiled. Commits `ff6484cc`, `de037a52`, `dd344312`.

**Gate: passed, lossless.** 24/24 ids equal the target-only NVFP4 oracle on a 64-token
prompt (a 3-of-24 near-tie within the 2.5/2.5 NVFP4 band); negative control fails.

**Acceptance ≈ 1.7–2.3 tokens/verify** on the random-prompt sweep (32 new tokens in
15–20 executions) — about half the card's 3.9. The card's BF16/B200 acceptance does
not transfer to the NVFP4-quantized LoopRes target on the GB10: 4-bit weight noise
moves the target's greedy choices away from what the BF16-trained drafter predicts.

Stream sweep (128-token random prompts, 32 new, round 1), vs the target-only NVFP4
baseline (×1 7.0 / ×4 16.0):

| Config | ×1 | ×2 | ×4 aggregate |
|---|---|---|---|
| Sabi NVFP4 target-only (shipped) | 7.0 | 9.9 | **16.0** |
| Sabi NVFP4 + stock DFlash2 (k=7) | 7.7–7.9 | 9.8–10.8 | 11.1–12.0 |

MATH-500 @8192, ×4: **0.96** (48/50; 1 cut, 1 no-answer, mean 1070 tokens, 24.9 tok/s
aggregate) vs the target-only 0.88 (44/50; 2 cuts) — within n=50 noise, fewer
truncations; real text drafts better than the random sweep.

**Verdict: not adopted as shipping.** A modest ×1 gain (+10%) but a ×4 *regression*
(−30%) on the standard sweep — the 5-layer drafter + verify overhead costs more than
the ~2 accepted tokens save at concurrency. Recorded as a measured, available
variant; the target-only NVFP4 config remains the throughput choice. The structural
gap to Qwen4 is not closed by this drafter on the quantized target.

## Arc summary

| Model | bf16 x1 | best certified x1 | x4 aggregate | quality (MATH-500) |
|---|---|---|---|---|
| Sabi-Noema-1.5 | 2.9 | **7.0** (NVFP4+FP8 KV+W4A4 prefill; TTFT 747 ms) | 16.0 | 0.88 |
| Qwen3.8-27B | 4.3 | **20.4** (NVFP4+MTP3+FP8 KV) | 15.6 | 0.84–0.88 |
| TwIL-8B | 12.2 | 23 shipped; 27.5 variant (FP8 attn) | 53.0 | 0.90 shipped / 0.88 variant |
| Ripple-65B | 2.4 (no draft) | **11.2** (NVFP4+FP8 attn+KV+DFlash2) | 7.0 | 100% greedy agreement |
| Qwen4-35B-A3B (reference) | — | 84–104 (NVFP4 MoE+DFlash2) | 347 | GSM8K/MATH 10/10 |

The dense models are now at or near the GB10 bandwidth ceiling for their byte
counts; the remaining gap to Qwen4 is structural (MoE active parameters + a
strong draft). Rejected levers, with reasons: W4A4 prefill on Qwen3.8 (54%
greedy agreement), FP8 attention on TwIL as a shipping change (pin cost), and
bf16 KV as an export flag value (unsupported; fp8 or blank only).

## Open

- Sabi speculation: TESTED (slice 4) — the stock Qwen3.8 DFlash2 drafter wires losslessly
  but accepts only ~2 tokens/verify on the NVFP4 target (vs the card's 3.9 BF16), a ×4
  regression; not adopted. A drafter trained against the quantized looped target, or a
  BF16-target acceptance study to isolate the quantization effect, is the remaining lever.
- TwIL FP8-attention into the shipping brooklyn-eats env: measured (+19%, quality-equivalent)
  but the manifest pin makes re-pinning costly; left as an available variant.
- A bf16-attention MATH-500 baseline at n=50 for Sabi/Qwen3.8 to bound the NVFP4 quality
  delta directly (current certificates are absolute scores against the TwIL precedent).
- Cohort-wait sweeps for the NVFP4 configs (the default 20 ms suits ~150 ms steps per the
  November measurements; untested at 36–48 ms steps).
