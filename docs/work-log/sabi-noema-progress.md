# Sabi-Noema-1.5 (LoopRes) — progress

Branch `feat/sabi-noema`, started 2026-12-17. Goal: run
[`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) in Tlaloc and
document it.

## What the model is

Sabi-Noema-1.5 is Qwen3.8-27B (`model_type: qwen3_5`, 64 hybrid Gated DeltaNet + full-attention
layers, dense MLP, 248,320 vocab) with a **LoopRes** recurrent core published as a 24 MB
side-car (`loopres_adapter/adapter_config.json` + `adapter.safetensors`, 23 BF16 tensors):

- Layers 16..47 — 8 superblocks of 4 — run **twice** (`num_loops=2`, capacity `max_loops=3`).
  The shipped adapter has `lora_rank=0`: both passes run the stock layer weights.
- Before every superblock of pass 2, and once at the pass exit (site 8), a router **replaces**
  the hidden state with a per-token, per-head softmax mixture over banked hidden states: the
  prelude's output, all 8 pass-1 superblock outputs, and the current pass's earlier superblock
  outputs (window 2). Keys are the banked states under a Gemma-style (`1+w`) RMSNorm plus a
  learned per-slot offset (`k_loop[25,5120]`); the query is a static pseudo-query
  (`w_pseudo[2,9,5120]`) plus a SiLU low-rank token correction (`A_q/B_q` per site, rank 128);
  the logits add a per-site per-head relative bias (`rel_bias[9,8,25]`). All FP32.
- Pass 2 keeps its **own** KV and Gated DeltaNet states (`state_policy: A_FULL`); it never
  reads pass 1's cache.
- `loopres_seq_prior`, `use_parcae_anchor`, `pass_gate_init` are training-only knobs; the
  serving router loads none of them.

The reference implementation is the checkpoint's bundled `vllm-loopres` plugin
(`model.py`, `loopres_router.py`); transformers has no LoopRes class. The chat template is
byte-identical to Qwen3.8-27B's; the tokenizer's vocab, merges and added tokens are identical,
but its `tokenizer.json` Split regex omits `\p{M}` and its `tokenizer_config.json` states a
`pretokenize_regex` (with `\p{M}`) that transformers 5.27 uses instead of the file's.

## What is implemented

- **`LoopResConfig`** (`ir`, `HfDecoder.kt`): parses `adapter_config.json` against the backbone
  config, strict — unknown keys, LoRA ranks, other granularities/state policies are refused by
  name. `sources(pass, site)` ports the reference's static source table. `HfDecoderConfig.loopRes`
  carries it; `unsupportedFeatures` refuses gated-residual/hyper/PLE/indexer/sliding core layers
  and speculative drafts beside the loop.
- **Ingestion** (`HfCheckpoint.open`): detects the side-car, overlays its `loopres.*` tensors on
  the checkpoint's weight source (`LoopResAdapterSource`), attaches the config. R=1 is the stock
  path (adapter bypassed). `verifyInventory` maps every backbone tensor; only the vision tower's
  are left over (text-only graph).
- **Weight roles**: `DecoderWeightRole.LoopRes` / `LoopResQuery` (23 roles for the released
  model), staged F32 (BF16 upcast), `A_q/B_q` transposed to math layout.
- **Decode contract** (`DecodeGraphSpec`): pass-r pools as `extraPools`
  (`convState$l`/`recurrentState$l`/`keyCache$l`/`valueCache$l` suffixed `P$r`), same geometry,
  pages and slots as pass 1's; the executable cache key names the loop.
- **Graph** (`HfDecoderGraph.build`): the plain-layer path is shared (`runPlainLayer`); under
  LoopRes the schedule is prelude+pass 1 (banking superblock outputs) → routed pass 2 over its
  own pools → exit route → coda. The router is FP32 StableHLO (slices, broadcasts, softmax over
  the source slots, convex mixture).
- **Serving**: `HfServingExport` writes the artifact (the loop in the model hash, the router
  tensors in the weight digest); `ServingManifest` carries `model.loopRes` and validates the
  extra state pools; the Triton backend parses it, allocates the extra pools as the per-layer
  ones and counts them in its state-pool check.
- **Tokenizer/chat**: `ChatTemplate.QWEN35` renders the Qwen3.5/3.8 template (thinking on by
  default, effort xhigh/medium/low, `preserve_thinking`, qwen3_xml tools, tool results folded
  into user turns); `outputParser` reuses the qwen3_xml `TwilOutputParser`; the endpoint passes
  `preserve_thinking` through. `Qwen2Tokenizer`'s transformers rules honor the config's
  `pretokenize_regex`.

## Evidence

- `HfSabiNoemaParityTest` (host interpreter, tiny 16-layer fixture
  `ir/.../tiny_sabi_noema/`, oracle `harness/python/sabi_noema_fixture.py` driving transformers'
  own qwen3_5 layers through the schedule with one DynamicCache per pass): greedy ids exact,
  worst |logit diff| **4.8e-7**, two prompts; chunked two-sequence prefill (pieces of 3) the
  same; control: without the adapter the logits move (max diff 0.157).
- `PjrtSabiNoemaParityTest` (GB10): ids exact, worst |logit diff| **8e-4** ≤ 1e-3 (the device's
  f32 matmuls run as TF32 and accumulate over the core's two passes; the sibling
  `PjrtQwen35MoeParityTest` uses the same tolerance).
- `HfSabiNoemaCheckpointTest` (released 55 GB checkpoint, headers only): config reads as
  qwen3_5 + LoopRes(16..48, R=2, 8 superblocks, heads 8, rank 128); all 1,184 tensors map but
  the vision tower's; adapter shapes/dtypes verified; the decode shape carries 64 second-pass
  pools; the graph builds and matches the contract; an adapter with `lora_rank=16` is refused
  by name.
- `GoldenTest.sabiNoema`: **1,125 checks** (encode/decode/streaming + 126 chat renderings)
  equal to transformers 5.27. The qwen35 goldens were regenerated for the `pretokenize_regex`
  behavior (9 combining-mark cases); the full `:tokenizer` and `:endpoint` suites pass.
- `LoopResArtifactExportTest`: the artifact is v4 with `model.loopRes`, 36 state pools + 12 KV
  pools per entry (12 + 4 of them pass 2's), the router tensors in the weight table, the loop
  in the model hash; manifest round-trips; the Triton config caps sequences at the state slots.
- Regression: the qwen3_5/qwen4 parity, graph, padding-invariant and checkpoint suites pass
  unchanged (29 tests).
- **Real-checkpoint oracle (2026-12-17):** `harness/python/sabi_noema_real_oracle.py` on the
  released bf16 checkpoint (GB10, transformers 5.27 layers through the schedule, FP32 router,
  per-pass DynamicCache) generates coherent, correct greedy output for two chat prompts
  (64 tokens each, thinking on): the capital-of-France prompt reasons briefly and answers
  **"Paris"**; the Fibonacci prompt reasons about the request. 24 tokens each, recorded in
  `.qwen/tmp/sabi-noema-1.5/real-oracle/oracle.json` (not committed — regenerate with the
  script). `PjrtSabiNoemaRealParityTest` runs the same prompts through Tlaloc's decode graph
  on the device (bf16 weights streamed slot by slot, pools carried as buffers): **47 of 48
  greedy tokens equal the oracle's** — prompt 0 exact 24/24, prompt 1 23/24 (the last token
  flips within bf16 rounding: the oracle runs bf16 activations, Tlaloc f32 activations over
  the same bf16 weights); worst prefill logit difference 0.30. Env-gated on
  `TLALOC_SABI_NOEMA_ORACLE`.

## Serving gate and first performance (2026-12-17)

`triton/sabi_noema_gate.sh` exports the released bf16 checkpoint
(`:maestro:exportHfServingArtifact`, maxBatch 1, context ladder 512/2048, prefill
chunk 512, 160 pages, 2 state slots, fused CUDA kernels; 4 entries, 730 staged
weights, 51,345 MiB, 165 s), writes the Triton repository, serves it, and runs
`triton/sabi_noema_checks.py` against the real oracle:

- **GATE PASSED** over HTTP and gRPC: prompt 0 24/24 ids exact; prompt 1 23/24 with
  the last token a perfect bf16 tie in the oracle (margin 0.0000, tlaloc's choice
  0.0000 below the top). Worst logit difference over the agreeing prefix: 0.2986.
  The negative control (perturbed expected ids) fails as it must.
- **First decode measurement on the real weights (GB10, ×1, 64-token prompts,
  24 new tokens, 3-run medians): prefill 828 ms, decode step 355 ms — 2.8 tokens/s.**
  The step reads the stock weights twice for the core (about 76 GB of the 51 GB
  checkpoint's tensors per step): 76 GB / 355 ms ≈ 214 GB/s, about 78% of the
  GB10's ~273 GB/s — memory-bound as expected for bf16 with the doubled core.
  Stock Qwen3.8-27B in FP8 serves at 15.5 tokens/s; the LoopRes equivalent needs
  a quantized weight path (no FP8/NVFP4 variant is published; `-PweightQuant=int8`
  is the on-the-fly option, at changed numerics).

## int8 weights (2026-12-17)

`-PweightQuant=int8` stages the layers' 496 linears as per-output-channel symmetric
int8 (`scale = max|w|/127`, `code = clamp(rint(w/scale), -127, 127)`); embeddings,
head, norms and the router stay as stored. The artifact is 28,205 MiB against
51,345 bf16 (1,178 staged weights: codes + scales), hash `...:qint8:lr16-48x2h8q128:...`.

The oracle script grew `--weight-quant int8` (the same round-trip on the layers' 2D
weights) so the gate compares like for like. int8 vs bf16 oracle: prompt 1 24/24
identical; prompt 0's reasoning wording drifts (6/24) but still answers "Paris" —
normal quantization drift, as TwIL NVFP4 vs bf16.

**Gate passed** (`MODEL_NAME=sabi-noema-int8 GATE_DIR=...-int8`): 4/4 checks over
HTTP and gRPC, stable across 5 consecutive runs (20 generations); the negative
control fails as it must. Prompt 0 6/24 then a perfect tie (margin 0.0000), prompt 1
23/24 then a perfect tie; worst prefix logit differences 0.4174 / 0.3481. One
one-off anomaly on the very first post-load run (a gRPC generation diverged at
token 10 with a large margin) did not reproduce in any of the 5 later runs; noted
for observation, not explained.

**Measurement (GB10, ×1, 64-token prompts, 3-run medians): decode step 199 ms —
5.0 tokens/s, 1.78× the bf16 step**, as the memory-bound halving predicts
(~38 GB read/step at ~190 GB/s). Prefill is *slower* than bf16: 1,106 ms against
828 — the int8 codes dequantize for prefill's dense GEMMs, overhead the decode
step's small matmuls amortize better.

## Concurrency and long context (int8, 2026-12-17)

`triton/sabi_noema_sweep.sh`: the int8 artifact at maxBatch 4, context ladder
2048/8192/32768, 8,320 pages, 5 state slots, decoupled (servedSloBench streams
through TritonClient), pool fraction 0.45; `:maestro:servedSloBench`, closed loop,
cohort_wait at the backend default 20,000 us. Peak device memory 76.7 GiB.

**Concurrency ladder (128-token prompts, 32 new tokens, 2 rounds):**

| N | TPOT p99 (ms) | TTFT p99 (ms) | aggregate tok/s |
|---|---|---|---|
| 1 | 246 / 273 | 1,477 / 1,140 | 4.0 / 4.3 |
| 2 | 241 / 208 | 2,306 / 2,123 | 7.4 / 7.7 |
| 4 | 241 / 209 | 3,810 / 3,796 | 12.1 / 12.4 |

Near-linear to ×4 — a batched decode step reads the weights once for all rows,
so the memory-bound step barely grows with N (TPOT p99 ~210-240 ms at every N).
Goodput at p99 TPOT 400 ms / TTFT 8 s: **12.24 tok/s at N=4**. At stricter targets
(≤200 ms TPOT) no concurrency qualifies — the int8 step's ~200 ms floor is the
binding constraint; FP8 weights are the path below it.

**Long context (one sequence):** 8,192-token prompt: TTFT 20.0 s (~410 tok/s
prefill), decode TPOT p99 210-250 ms — unchanged from short context, attention
not yet dominant at 8K. 32,768-token prompt: **TTFT 114.0 s (~287 tok/s prefill),
decode TPOT p50/p99 240/284 ms** — attention at 32K adds ~30-70 ms over the
~200 ms short-context step. Three boundary issues found and fixed on the way,
all encoded in the sweep script: the repository must be decoupled
(`-Pdecoupled=true`, servedSloBench streams through TritonClient); the
sequence-idle timeout must outlast the prefill (`-PmaxSequenceIdleMicros=600000000`
— Triton counts a sequence idle while the backend holds its request, FOLLOWUPS
§8's known issue); the top context bucket must cover prompt + generation
(33,792 for a 32,768-token prompt + 16); and `servedSloBench` grew
`responseTimeoutMs=` (default 120 s unchanged) for prefills that outlast the
client's per-response wait.

## FP8 conversion and idle-machine re-measurement (2026-12-17)

`harness/python/sabi_noema_convert_fp8.py` converts the released bf16 checkpoint
to ModelOpt-style FP8: the 496 layer linears become F8_E4M3 codes with one f32
scale per output row (`max|row| / 448`), the format `HfCheckpoint` dequantizes as
FP8_TENSOR; embeddings, head, norms, GDN 1D/3D parameters, vision and the LoopRes
adapter stay as stored; shard layout preserved, `quantization_config: modelopt`
added. 30.4 GB of shards against 55 bf16. The oracle script grew
`--weight-quant fp8` (the identical round-trip) and a memory fix: `del state`
after `load_state_dict` so the CUDA transfer frees each CPU copy as it goes —
holding both peaked at ~102 GB and tripped the MemAvailable watchdog.

Export: `-PweightQuant=fp8 -PkvDtype=fp8` (28,205 MiB artifact, hash `...:qfp8:...`).
FP8 decode dequantizes to bf16 (W8A16, as int8); the native FP8 matmul fusion is
prefill-only. Re-measured on an **idle** GPU (the first session's numbers were
taken while the machine was busy; they held up within noise):

| Config | Decode ×1 | Prefill (64 tok) | Gate |
|---|---|---|---|
| bf16, 51 GB | 347 ms / 2.9 tok/s | 786 ms | 47/48, last token a perfect tie |
| int8, 28 GB | 193 ms / 5.2 tok/s | 995 ms | 47/48 vs its round-tripped oracle |
| fp8 + fp8 KV, 28 GB | 193 ms / 5.2 tok/s | 833 ms | prompt 1 24/24; prompt 0 flips a 0.125-margin near-tie at token 3, both protocols agree |

Decode is memory-bound: int8 and fp8 read the same ~28 GB a step and tie; fp8's
native GEMMs help prefill (833 vs int8's 995 ms) but not decode. e4m3's coarser
mantissa (~6% relative per value vs int8's ~0.8%) flips near-ties earlier — the
fp8 gate passes the near-tie rule, but a quality benchmark (as TwIL NVFP4's MATH)
is its proper certificate. Concurrency re-run (int8): ×1 4.2-4.5, ×2 7.7-7.8,
×4 12.3-12.5 tok/s — confirms the earlier sweep.

**Open observation**: two one-off gRPC check failures across the session (int8's
first post-load run, bf16's first idle re-run) diverged at a late token with a
large oracle margin (10.4 / 6.6) — never reproduced in 5+ later runs of either
format. Not explained; noted for observation.

## Open (see FOLLOWUPS §22)

- Measured serving performance/quality on the GB10 (Triton gate on the released checkpoint).
- Quantized weights, R=3, speculative decoding beside the loop, the vision tower, the
  reference's `EosGuard`.
