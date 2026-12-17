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
| **Qwen3.8-27B** | **NVFP4 + MTP(3) + bf16 KV** | **49–50 ms** | **20.0–20.4** | passed, band 2.5/2.5, speculative |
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

## Open

- Concurrency (×2/×4) and long-context sweeps for the NVFP4 configs.
- A quality benchmark (GSM8K/MATH subset) for NVFP4, as TwIL NVFP4 has — the tie-band gate
  certifies greedy agreement, not task quality.
- Sabi speculation: no MTP head in the checkpoint; a trained draft (DFlash2-style) is the
  remaining lever toward Qwen4-class rates.
- Prefill: 1.17–1.31 s for 64 tokens is compute-bound; W4A4 prefill
  (`-PprefillActQuant=projections`) is untested here.
