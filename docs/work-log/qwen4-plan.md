# Qwen4-35B-A3B, and the December model updates: plan

Branch `feat/qwen4` from `main` at `0e4229a2` (2026-12-06).

Goal: read, certify and serve **Qwen4-35B-A3B-FP8** on the GB10, then work through
the other provider releases that can be tested on this machine. The survey behind
this plan (2026-12-06) compared every supported family's provider org against its
latest releases; only models that fit the GB10's 128 GiB unified pool are in scope
here. Qwen4 first: it is the newest flagship release (~2026-12-04, Apache-2.0) and
the smallest decoder delta of any new model.

## The release

`Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8`:
`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`, text only for us
(the vision tower is left unread, as for Flash-Next). 40 layers, hidden 2048,
vocab 248,320, native 1M context. 35B total / 3B active in the language model,
plus a 20B-parameter n-gram table and a 2B MTP head; the bf16 repo is ~114 GB
(too big for this host), the FP8 repo ~57 GB (fits).

The architecture is the one `qwen4_exp` already reads for Qwen3.8-Flash-Next:
10 × (3 × Gated DeltaNet + 1 × indexed attention), four gated residual streams,
PLE n-gram memory at layer 2, the MQA sparse-attention indexer, MoE with a shared
expert, one MTP layer. Verified against the released `config.json` (2026-12-06):

- **The text config's keys are a strict subset of `Qwen4Exp`'s known keys.**
  Only values differ: 40 layers (48), 256 experts top-8 (512 top-10), expert
  intermediate 512 (640), `hc_lowrank` 256 (320), n-gram base 10M (20M),
  divisibility 512 (128), 1M positions (262,144).
- The config omits `seed`, `norm_topk_prob` and `number_of_conv_states`.
  transformers' `Qwen4MoeTextConfig` defaults them to **1234**, **true** and 3 —
  the first two equal what `Qwen4Exp.refine` already assumes (checked against
  `configuration_qwen4_moe.py` on transformers main, 2026-12-06). The seed drives
  the PLE n-gram hashing, so this was the one silent-wrong-answer risk; it is closed.
- transformers renames `full_attention` to `indexed_attention` internally; the
  family's `layers()` already accepts both spellings.
- The FP8 quantization is block FP8 (`quant_method: fp8`, `weight_block_size`
  [128, 128], dynamic activations): **only the routed experts and the PLE n-gram
  table are quantized**; attention, shared experts, gates, hyper-connections,
  vision and MTP stay bf16. `HfCheckpoint` detects block FP8 per tensor by the
  `weight_scale_inv` beside it, so the ~700-entry `modules_to_not_convert` list
  is honored by construction.

## What exists

- `HfModelFamily.Qwen4Exp` (`ir/.../inference/HfDecoder.kt`): the family, its
  config parser, the decode/prefill graph (Gated DeltaNet, gated residual
  streams, PLE, indexer, MoE), the MTP head and speculative entries.
- `HfCheckpoint` (`ir/.../inference/HfCheckpoint.kt`): NVFP4, ModelOpt FP8 and
  block FP8 dequantization; per-expert parts and stacked expert tensors; the
  n-gram table's row shards (`shard_N.weight`) and its hash-buffer verification.
- `HfTokenizer` (`:tokenizer`): byte-level BPE from `tokenizer.json`; the
  248,320 vocab is the one Flash-Next and Ornith-1.5 already use.
- Serving: the Triton backend, `ServingModel`, the endpoint; `qwen4_exp`
  artifacts serve Flash-Next NVFP4 today.
- Oracles run in `~/.local/venvs/vllm` (transformers 5.17) and
  `~/.local/venvs/inkling` (5.24). **Neither has `qwen4_moe`** — the config says
  transformers 5.26.0.dev0.

## Parts, in order

1. **The family alias.** Add `Qwen4MoeForConditionalGeneration` / `qwen4_moe` to
   `Qwen4Exp`'s architectures and model types (one family per architecture, as
   `qwen3_5` covers Qwen3.5/3.6/3.8). A config test parses the released
   `config.json` verbatim: layers, streams, indexer, PLE, MoE, MTP. No checkpoint
   needed.
2. **The checkpoint inventory.** Download the FP8 repo (~57 GB; 265 GB free on
   the disk). A header-only test like `HfQwen4ExpCheckpointTest`: every text and
   MTP tensor mapped to a role, the expert storage layout (stacked vs per-expert)
   as the file actually writes it, the n-gram table's shards and hash buffers.
   **Resolved (2026-12-06):** the released index stores the table as 128 FP8
   shards under one *per-tensor* `weight_scale` — the `loadTable` path that
   exists — and the routed experts as per-expert *block* FP8 (`weight_scale_inv`),
   which `expertParts` + `loadNamed` already read. No reader change was needed;
   `HfQwen4MoeCheckpointTest` pins the inventory, and the stored PLE hash
   constants equal the ones computed at the default seed.
3. **Tokenizer and chat template.** The repo ships no root `tokenizer.json`
   (native path: `tiktoken.model` + custom code); `tokenizer-compat/` holds a
   standard `tokenizer.json`, `vocab.json`, `merges.txt` and `chat_template.jinja`.
   Load the compat tokenizer with `HfTokenizer` and pin it against transformers'
   `AutoTokenizer` goldens. New chat controls — `reasoning_effort`
   (`xhigh`/`high`/`low`/`off`, default `high`) and `preserve_thinking` (default
   on) — need a `ChatTemplate` renderer and goldens against the compat Jinja
   template. The native tiktoken path (different splitting of special-token-like
   text, `sanitize_control_tokens`) is a follow-up, not a blocker: the compat
   tokenizer is what transformers itself serves with `trust_remote_code=False`.
4. **The oracle.** transformers main (5.26.0.dev0) as a `pip --target` overlay
   over the vllm venv (`PYTHONPATH` precedence), leaving the pinned 5.17/5.24
   oracles untouched. Then the usual two parities: a tiny random `qwen4_moe`
   checkpoint (host interpreter and PJRT, logits and greedy ids against the
   modeling code), and the released FP8 model's greedy continuation on the GB10,
   gated by an environment variable. Reasoning model: budgets sized for thinking
   tokens (2048+/step), `finish_reason` checked.
5. **Serving on the GB10.** Export the FP8 checkpoint through the existing
   `qwen4_exp` serving path, serve it (Triton and `ServingModel`), measure decode
   rate and memory with the MemAvailable watchdog, and run the MTP speculative
   entries. The 1M context is config, not a target: serve at the contexts the
   machine can hold.

Each part lands with its tests; the progress log is
[qwen4-progress.md](qwen4-progress.md).

## Next arcs (testable on this machine, in priority order)

1. **Xing4.0-29B-Intent** (2026-11-18): config-identical to the supported
   Xing4.0-29B-A4B (`xing4_0`, MLA + hyper-connections + MoE). Zero code: a
   verification run and a greedy fixture.
2. **Qwen3.8-27B drafts** (nvidia, 2026-11-17): `Llama-3.2-1B-Qwen3.8-27B-Draft`
   and `Qwen3.5-0.8B-/4B-Qwen3.8-27B-Draft` — speculative decoding for a model
   already served. Check each draft's architecture against the readers first.
3. **Nemotron-3.5-Lightning-30B-A3B-NVFP4** (2026-08-11, already cached here,
   OpenMDW-1.1): hybrid Mamba-2 + MoE + attention + MTP. A new token mixer
   (Mamba-2) and a new family; NVFP4 fits the GB10 easily. The largest arc of
   this list.
4. **Ornith-1.5-122B-NVFP4** (~65 GB, fits) and the **DFlash v1 drafts**
   (`DFlashDraftModel`, block 16, eight target-layer taps — not the DFlash2 the
   Ripple path reads): a new draft reader for speculative decoding.

## Out of scope on this host

Too big for the 128 GiB pool even quantized: Xing4.1-Preview (287B,
`DeepseekV32ForCausalLM` — DSA indexer, no hyper-connections; a fixture-only arc
if wanted), Muse-Spark-Open-816B-A42B, Inkling-2-Small, Ornith-1.5-397B,
Qwen4-35B-A3B bf16 (~114 GB). Separate arcs, not updates: Gemma-4 decoder
(per-layer embeddings, MatFormer; tokenizer already supported), Granite-Switch
(multi-adapter LoRA switching + memory head), TML-d24-varloop-research (variable
loop counts). No new releases: Ripple, Muse-Glimmer-30B, TwIL-8B.
