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

## Next

- Part 4b: the released FP8 model's greedy continuation on the GB10, env-gated.
  The full model dequantized to bf16 (~110 GB) does not fit the pool beside an
  oracle; the check runs a reduced-depth copy (the first four layers, the real
  PLE table, embeddings and head, ~50 GB bf16) on both sides, under a
  MemAvailable watchdog. Reasoning budgets: 2048+/step, `finish_reason` checked.
- Part 5: the serving export and decode/memory measurements on the GB10.
