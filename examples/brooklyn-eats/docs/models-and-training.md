# Models, serving and training

The pinned models, the agent loop and its serving stack, the baseline evaluation, the teacher pass, LoRA training, distillation and NVFP4 serving.

[Back to the overview](../README.md)

## Models

```bash
B=build/install/tlaloc-brooklyn-eats/bin/tlaloc-brooklyn-eats
$B models                      # download what is missing at the pinned commits, check every file (run.sh models)
$B models check                # check only, no network
$B models --all                # also the optional bf16 teacher (120.7 GiB)
$B models ripple_65b_dflash2   # one model
$B models --rehash             # read every file again instead of trusting remembered hashes
$B models --repair             # download again a cached file whose SHA-256 is wrong
$B models path twil_8b         # the snapshot directory the later stages load
```

| Key | Repository | Commit | Files | Size | Used for |
|---|---|---|---|---|---|
| `twil_8b` | webAI-Official/TwIL-8B | `9563ba7dfb70eeca4a26654b195011cbf818e7d9` | 10 | 16.4 GiB | student ("balanced" checkpoint at the repository root) |
| `ripple_65b_nvfp4` | ricursiveAI/Ripple-65B-Preview-NVFP4 | `99eea4477a001a41b86914e41feb4b2ed86105e5` | 15 | 53.3 GiB | served teacher and its tokenizer |
| `ripple_65b_dflash2` | ricursiveAI/Ripple-65B-Preview-DFlash2 | `35609b3be3dd08a822b3ba1257c1ea5dd6f87632` | 4 | 7.5 GiB | teacher's speculative draft |
| `ripple_65b_bf16` (optional) | ricursiveAI/Ripple-65B-Preview | `e27e171792f303d74c048184e8259ba663cfa0d5` | 24 | 120.7 GiB | not used by the pipeline; pinned for reference |

`manifest.json` `stages.models.inputs` holds, per model, the commit and, per file, the size and
SHA-256: the LFS oid from the Hub API for weight files, and for the small files the SHA-256 of
the file at the commit (its git blob id is checked against the API when pinning). Only the files
the pipeline reads are pinned (`*.json`, `*.jinja`, `*.safetensors`, licences and `README.md` at
the repository root); GGUF files, TwIL's `verbose/` checkpoint, `benchmarks.png` and Ripple's
Python reference code are not downloaded.

Files go into the standard Hugging Face cache: `HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub` (`--cache DIR` overrides),
as `models--<org>--<name>/blobs/<LFS oid or git blob id>` with
`snapshots/<commit>/<path>` linked to it. A file whose blob is already in the cache (from another
snapshot) is linked, not downloaded. Downloads are plain HTTPS from
`https://huggingface.co/<repo>/resolve/<commit>/<path>` (`HF_ENDPOINT` overrides the host), into
`<blob>.incomplete`, resumed with a Range request after an interruption (in the same run with
backoff, or by the next run), and moved into place only when size and SHA-256 match.
`HF_TOKEN` is sent only when set, and only to the Hub host, never to the storage host it
redirects to; the token file of `huggingface-cli login` is not read. None of the four
repositories is gated.

Checked SHA-256 values are remembered in `build/data/model-sha256.tsv` by real path, size and
modification time, so a check of unchanged files does not read 200 GiB again. A change that
keeps both the size and the modification time is found only with `--rehash`.

Pinning is a maintainer step, not part of `run.sh`:
`models pin <key> <repo> <revision> --role TEXT [--include GLOBS] [--optional]` resolves the
revision to a commit through `/api/models/<repo>/revision/<revision>?blobs=true` and writes the
entry. TwIL-8B's history on the Hub was replaced by a single commit on 2026-11-08: the revision
first downloaded here (`58d49f0d...`) no longer resolves, and every file of the pinned
`9563ba7d` has the same LFS oid or git blob id as that download.

## Agent

```bash
examples/brooklyn-eats/run.sh agent             # serve TwIL-8B, 10 dev questions, parity check, stop the server
examples/brooklyn-eats/run.sh server start      # only serve (export when needed); prints http://127.0.0.1:8120/v1
examples/brooklyn-eats/run.sh server stop
B=build/install/tlaloc-brooklyn-eats/bin/tlaloc-brooklyn-eats
$B agent run [--split dev] [--n 10] [--concurrency 1] [--temperature 0] [--max-calls 8] [--max-tokens 12000] [--out FILE]
$B agent parity build/data/agent/dev-10.jsonl   # trainer ids of the recorded episodes against what the endpoint was given
$B agent show build/data/agent/dev-10.jsonl --n 3
```

Serving needs Docker with GPU access and this Tlaloc checkout (the exporter and the Triton backend
are built from it; nothing else is installed). `serving/server.sh` does, for the config
`serving/twil-bf16.env`:

1. Export: `:maestro:exportHfServingArtifact` from the pinned checkpoint (`models path twil_8b`)
   with the config's settings (bf16 weights as stored, f32 KV, 4 sequences per batch, contexts
   8,192 and 16,384, 4,352 KV blocks of 16 tokens, prefill 512 tokens per call), then
   `:maestro:exportTritonModel` (decoupled). Into `build/serving/twil-bf16/`; skipped when
   `export.stamp` (settings, checkpoint, last commit of the exporting modules, clean or not) is
   current.
2. Backend: `triton/build_backend.sh` in the pinned Triton image when the backend's sources
   changed since the last build (`build/serving/backend.stamp`); the PJRT plugin from
   `triton/fetch_pjrt_plugin.sh` (pinned wheel SHA-256).
3. Triton (`nvcr.io/nvidia/tritonserver` pinned by digest) on 127.0.0.1:8110-8112, PJRT memory
   fraction 0.3, compiled executables kept in `build/serving/pjrt-cache`; then
   `tlaloc-brooklyn-eats endpoint` (tlaloc-endpoint from this application's classpath, so the
   server renders requests with the same template code as the trainer) on 127.0.0.1:8120 with
   `--sampling`. `stop` ends the endpoint (which ends its sequences) and the container, and prints
   the peak of the machine's used memory while serving. Ports: `BROOKLYN_TRITON_PORT`,
   `BROOKLYN_ENDPOINT_PORT`.
4. Memory guard: while the container runs, machine memory is sampled every 2 s into
   `mem.log`. When `MemAvailable` falls below `BROOKLYN_MEM_GUARD_GIB` GiB (default 8; 0 turns
   it off), the guard kills the endpoint and the container and writes the reason to
   `mem-guard.log`; `start`, `stop` and `status` print it, and a running evaluation fails with
   endpoint errors instead of the machine running out of unified memory. Checked on TwIL-8B:
   a 200 GiB threshold stopped `start` 6 s in; with 45 GiB, a 20 GiB allocation beside the running
   server (61 GiB available before it) killed the endpoint and Triton at 44.1 GiB available.
   While Ripple-65B is served (machine memory in use peaked at 87.1 GiB of 121 over the 7.5 h
   baseline run), run no Gradle build, no other JVM over 2 GiB and no Python data job; the machine
   rebooted once (2026-11-14) when a Gradle test run and an 8 GiB rescore ran beside the Ripple
   server. The `agent` and `baseline` stages of `run.sh` stop Gradle daemons before they start a
   server.

The agent sends the system prompt (`systemPrompt` in `Agent.kt`: Brooklyn, today is the cutoff,
use the tools, do not guess), the question and the eight tool definitions; runs each tool call
through the tool server (snapshot mode) after checking its arguments against the schema; appends
the result as a `tool` message; and stops when a turn has no tool call (`answer`), when a call
would pass the call budget (`call_budget`, 8), when the episode's completion tokens reach 12,000
(`token_budget`), or when the 16,384-token context leaves fewer than 64 tokens (`context`). A
turn's `max_tokens` is the smallest of 4,096, the tokens left in the budget and the context left
after the prompt (counted with the trainer's rendering). Sampling: temperature 0 (greedy); each
episode's seed is 24 bits of SHA-256 of `seeds.agent` and the task id, plus the turn index per
turn, sent with every request. The 10 questions are taken from the offline dev tasks, one
category at a time, each category ordered by SHA-256 of `seeds.agent_sample` and the task id.

`build/data/agent/dev-10.jsonl` (per scope, under `BROOKLYN_DATA`) holds one episode per line:
the messages as sent (with `reasoning_content` and tool calls; call ids `call_<turn>_<i>`), the
settings and seeds, per turn the seed, `max_tokens`, finish reason, the endpoint's
`prompt_tokens`, the trainer's `rendered_prompt_tokens`, completion tokens and time, per call the
arguments, schema errors, the tool's error and the result's length, the stop reason, the answer,
totals, and the offline verifier's verdict. Times and the endpoint's cached-token counts are under
`timing` keys, which the manifest's hash leaves out.

### Trainer and endpoint parity

`renderForTraining` (`Render.kt`) renders a recorded conversation once with
`HfTokenizer.applyChatTemplate` (`ChatTemplate.TWIL` or `RIPPLE`), tool definitions and call
arguments through tlaloc-endpoint's `pythonJson`, and encodes it. For each assistant message the
chat before it, rendered with the generation prompt, must be a prefix of the ids, and the mask
runs from there to the turn's `<|im_end|>` inclusive: for TwIL the reasoning (the generation
prompt holds `<think>\n`), `</think>`, the answer text and the tool calls. A conversation that
breaks the prefix rule is reported, not trained on: TwIL renders an assistant turn without
reasoning as `<think></think>`, which its generation prompt does not start.

`AgentTest` runs the real `OpenAiEndpoint` in front of a scripted model that replies with the
trainer's tokens of each assistant turn and records what the model would be given before each
turn (the sequence's tokens, as the backend's KV holds them). On a synthetic three-turn episode
with four tool calls (a nested object and numbers among the arguments, two calls in one turn,
text before calls) driven by the agent loop: the model's input before every turn equals the
trainer's ids up to that turn, for the first request (rendered fresh) and for the later ones (the
endpoint extends the live sequence with the reply as generated); a fresh endpoint per request
gives the same; the endpoint's `prompt_tokens` and the recorded messages match; the masked text
is exactly the assistant turns (written out by hand in the test) and the rest is the system
prompt, the question and the tool results. The test runs for TwIL and for Ripple with their
tokenizers from the Hugging Face cache (skipped when a tokenizer is not there).
`agent parity` applies the same prefix rule to recorded episodes and compares each turn's
`prompt_tokens` with the trainer's prompt length.

## Baseline

```bash
examples/brooklyn-eats/run.sh baseline          # TwIL-8B bf16, then Ripple-65B NVFP4 + DFlash2; runs without current results only
BROOKLYN_FRESH=1 examples/brooklyn-eats/run.sh baseline   # every run again
$B eval run --config twil-bf16 --split dev [--run 2] [--n N] [--concurrency 4] [--fresh]   # against a running server
$B eval rescore build/data/baseline/*/*.jsonl   # verdicts and metrics again with the current verifier (no server)
$B eval spread build/data/baseline/twil-bf16/dev-r1.jsonl build/data/baseline/twil-bf16/dev-r2.jsonl
$B baseline report                              # the table below; writes build/data/baseline/summary.json
$B baseline pending [--all]                     # runs without current results
```

`run.sh baseline` serves one model at a time (`serving/twil-bf16.env`, then
`serving/ripple-nvfp4.env`), runs that model's evaluations whose results are missing or were
produced with other settings, serving config or tasks, and stops the server. Runs: TwIL dev twice
(the run-to-run spread), TwIL test, Ripple dev, Ripple test.

`eval run` takes every offline task of the split (full: 382 dev, 375 test; quick: 4 per split,
categories interleaved by `seeds.eval`), runs the agent with snapshot tools (the agent settings
above: greedy, 8 calls, 12,000 completion tokens, 16,384-token context), 4 conversations in
flight (the configs' batch size), and writes `build/data/baseline/<config>/<split>-r<run>.jsonl`
(episodes with verdicts) and `.json` (key, code commit, wall time, metrics). An interrupted run
resumes from `<split>-r<run>.partial.jsonl` when its key matches; episodes the endpoint failed run
again. Deterministic mode is off for both configs (see Agent), so concurrent sequences share
batches in varying order and greedy outputs can differ between runs.

Metrics: task success (the verifier passes the answer), fact recall (required facts found / required),
fact precision (found / (found + invented items + extra items: restaurants a filter answer lists that do not match the question)), answers with
invented items, schema-valid calls, calls per task, completion tokens per task, completion tokens
per second over the run (all four streams), median and 90th-percentile episode time.

Ripple-65B config (`serving/ripple-nvfp4.env`): NVFP4 MLP weights, bf16 attention, FP8 KV, the
DFlash2 draft (bf16) with 15 draft tokens and verify entries for 3 and 7, 4 sequences per batch,
contexts 8,192 and 16,384, 4,352 KV blocks of 16 tokens, prefill chunks 128 and 512 with NVFP4
activations, PJRT memory fraction 0.1 (weights outside the pool), endpoint `--max-sequences 4`.

## Teach and SFT

```bash
examples/brooklyn-eats/run.sh teach    # serves Ripple-65B, samples the training questions, stops it; renders and checks the shards
examples/brooklyn-eats/run.sh probe    # one LoRA step per sequence bucket (no server)
examples/brooklyn-eats/run.sh train    # train run, then train merge (no server); both keep current outputs
examples/brooklyn-eats/run.sh eval     # serves the merged student (serving/twil-sft-bf16.env), dev and test, stops it
$B teach report                        # yield per category, lengths, shard identities
$B train report                        # build/data/train/summary.json
$B train run [--epochs N] [--lr X] [--fresh]
$B train merge [--adapter DIR] [--out DIR] [--fresh]
```

`teach run` runs the agent loop with Ripple-65B on 300 questions of the training split (full
scope; categories interleaved by `seeds.teach_sample`, in an order where a larger count keeps the
recorded episodes), snapshot tools, temperature 0.7, top-p 0.95, a seed per episode from
`seeds.teach`, four conversations in flight. An interrupted pass resumes from its partial file.
The endpoint refusing a prompt plus `max_tokens` past the context (a speculative step writes 31
positions past its tokens) ends the episode with the `context` stop, as the client's own check does.

`teach render` keeps an episode the verifier passed that ended with an answer, whose rendering in
TwIL-8B's chat template has every assistant turn's prompt as a prefix of the chat and fits the
served context; it writes `teach/shards/` (`BKEATS01`: token ids and a mask of the assistant
tokens, in an order seeded by `seeds.teach_shuffle`). `teach check` renders them again and
compares bytes, and parses every sequence back to its turns and calls. The adapters start from
`seeds.train`.

`probe` measures one training step per sequence length bucket (4,096, 8,192, 16,384 tokens) and
writes `train/probe.json`; `train run` uses the buckets that ran. TwIL-8B gets rank-16 LoRA
adapters (alpha 32) on every linear layer; the frozen base is held in bf16 (17.6 GB), the
adapters and AdamW state in f32 on the device. The step is captured symbolically per bucket
(`captureCausalLm(..., symbolic = true)`, MIXED_BF16, LM-head loss in chunks of 1,024, every
block recomputed in the backward pass) and compiled once. One sequence a step, padded to the
smallest bucket that holds it; sequences longer than the largest are left out. The loss is the
mean cross-entropy over the assistant tokens. Learning rate 1e-4 after 10 warmup steps, cosine
to 1e-5; 2 epochs (quick scope: 1), each a shuffle seeded by `seeds.train_shuffle`. The adapters
are written per epoch in PEFT's format (`train/adapter-epoch<N>`), the loss of every step to
`train/loss.jsonl`. A memory guard ends the process when the machine has less than 6 GiB
available (`BROOKLYN_MEM_GUARD_GIB`).

`train merge` folds the last epoch's adapters into the base and writes a bf16 Hugging Face
checkpoint to `train/merged` with `brooklyn-merge.json` (base, adapter path and its SHA-256).
`serving/twil-sft-bf16.env` serves it as `twil-bf16.env` serves the base (`CKPT_DIR`); the export
stamp and the evaluation key include the merge record, so a new merge exports again and makes
earlier results stale. `run.sh eval` writes `build/data/baseline/twil-sft-bf16/<split>-r<run>.*`
(`BROOKLYN_EVAL_SPLITS`, default `dev test`; `BROOKLYN_EVAL_RUNS`, default `1 2`, the second run
for the run-to-run spread). The merged student and its adapter are published on Hugging Face
([merged bf16](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft),
[LoRA adapter](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft-lora));
[the release page](hf-release.md) records what was verified.

## Serve and chat

```bash
examples/brooklyn-eats/run.sh serve    # exports the merged student in NVFP4 (serving/twil-sft-nvfp4.env), dev and test, stops it
examples/brooklyn-eats/run.sh chat     # serves the student (BROOKLYN_CHAT_CONFIG, default twil-sft-bf16); questions from standard input
BROOKLYN_CHAT_PROMPT="Which taco restaurants in East New York-New Lots have an A health grade?" \
  BROOKLYN_CHAT_CONFIG=twil-sft-nvfp4 examples/brooklyn-eats/run.sh chat   # one question, then exit
$B chat --config twil-sft-nvfp4 [--prompt Q]... [--tool-mode snapshot]   # against a running server
```

`serve` exports `train/merged` with NVFP4 MLP weights and FP8 attention weights quantized at
export, and an FP8 KV cache; everything else is as `twil-sft-bf16.env` serves it, so the two
evaluations compare. `run.sh serve` writes `build/data/baseline/twil-sft-nvfp4/<split>-r<run>.*`
(`BROOKLYN_SERVE_SPLITS`, default `dev test`; `BROOKLYN_EVAL_RUNS`, default `1 2`), then
`twil-sft-nvfp4-mlp-fp8kv` and `twil-sft-nvfp4-mlp` on dev once each (see [Parts of the NVFP4
recipe](results.md#parts-of-the-nvfp4-recipe)). `chat` runs the agent loop with the live tools by
default and prints each tool call and its result before the answer.
