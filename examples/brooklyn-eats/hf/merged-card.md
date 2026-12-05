---
language:
  - en
library_name: transformers
pipeline_tag: text-generation
base_model: webAI-Official/TwIL-8B
license: other
license_name: webai-non-commercial-license-ver.-1.0
license_link: LICENSE.md
tags:
  - granite
  - twil
  - lora
  - fine-tuned
  - agent
  - tool-use
  - reasoning
  - brooklyn-eats
  - tlaloc
---

# Brooklyn Eats — TwIL-8B SFT

An 8B tool-using agent for Brooklyn restaurants that **passes more held-out tasks than the
65B teacher it learned from**. This repository is the fine-tuned student as a merged bf16
Hugging Face checkpoint, ready to load in transformers or serve with vLLM.

It is the model behind the [Brooklyn Eats case study](https://github.com/pedronahum/tlaloc/blob/main/docs/case-studies/brooklyn-eats.md)
in [Tlaloc](https://github.com/pedronahum/tlaloc): data ingest, question generation, LoRA
training, evaluation and serving, all in Kotlin on one NVIDIA DGX Spark (GB10).

- **Base:** [webAI-Official/TwIL-8B](https://huggingface.co/webAI-Official/TwIL-8B) (Granite architecture, 8.8B dense), revision `9563ba7dfb70eeca4a26654b195011cbf818e7d9`
- **Fine-tune:** rank-16 LoRA on every linear layer, merged into the base in bf16 (this repo)
- **LoRA-only version:** [pedronahum/brooklyn-eats-twil-8b-sft-lora](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft-lora) (189 MB, PEFT format)
- **License:** webAI Non-Commercial 1.0 — non-commercial research and education only

## Results

Held-out questions about Brooklyn restaurants, answered by the agent with eight offline tools
and scored by a deterministic verifier against the database (greedy decoding):

| Model | Dev (382 tasks) | Test (375 tasks) |
|---|---|---|
| TwIL-8B, base | 259 (67.8%) | 235 (62.7%) |
| Ripple-65B NVFP4, the teacher | 318 (83.2%) | 309 (82.4%) |
| **This model (bf16, two runs)** | **334, 335 (87.6%)** | **318, 318 (84.8%)** |

The student passes 16 more dev tasks and 9 more test tasks than its teacher. Serving is not
bitwise reproducible, so the model was evaluated twice on fresh server starts; the two runs
differ on 7 of 382 dev verdicts. Every run, metric and per-category table is in the
[results doc](https://github.com/pedronahum/tlaloc/blob/main/examples/brooklyn-eats/docs/results.md).

## What it does

The agent answers questions such as health grades, inspection history, 311 food complaints,
reviews and menu prices for **9,233 Brooklyn restaurants**, joined from open data pinned to one
cutoff day (2026-11-13): OpenStreetMap, NYC health inspections, NYC 311 complaints, the UCSD
Google Local reviews and Internet Archive menu captures. It was trained only on teacher
trajectories that a verifier could prove right against that database — required facts present,
nothing invented, no extra places.

The model alone is half the experience: the tools, the database and the chat demo live in the
[example directory](https://github.com/pedronahum/tlaloc/tree/main/examples/brooklyn-eats).
Without them the model still chats and reasons, but its restaurant answers are only as good as
its training data (cutoff 2026-11-13).

## Usage

### Read this first: it is a reasoning model

TwIL thinks before it answers. Reasoning tokens count against the same generation budget as
the visible answer, and most of a short budget goes to thinking. Give it **at least 2048 new
tokens per tool step and ~3072 for a final answer**, and check the stop reason before trusting
an answer's completeness — a small `max_new_tokens` yields truncated or empty content.

### transformers

Tested with transformers 5.17.0 and torch 2.13.0 (a recent transformers is recommended; the
config uses the current `dtype` / `rope_parameters` fields).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "pedronahum/brooklyn-eats-twil-8b-sft"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "What is 17 * 23 + 19? Think it through."}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=3072, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

The chat template ships with the checkpoint (`chat_template.jinja`); it also renders tool
definitions and tool responses when you pass them, in TwIL's format.

### vLLM

```bash
vllm serve pedronahum/brooklyn-eats-twil-8b-sft --max-model-len 16384
```

The weights are ~17 GB in bf16. The model supports contexts to 131,072; it was trained and
evaluated at 8,192–16,384. On the GB10 it was served through Tlaloc's Triton backend at
~85 ms per decode step (bf16, batch of 4).

### The full agent

To run the agent with its eight tools and the pinned database (and the live chat demo):

```bash
git clone https://github.com/pedronahum/tlaloc
cd tlaloc
examples/brooklyn-eats/run.sh chat   # serves this model and chats with live tools
```

See [Running Brooklyn Eats](https://github.com/pedronahum/tlaloc/blob/main/examples/brooklyn-eats/docs/running.md).

## Training recipe

- **Teacher:** [Ripple-65B](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) served in NVFP4,
  running the same agent loop on 300 training questions. The verifier passed 222 answers;
  217 render exactly in the student's chat template (826,440 tokens, 115,364 of them the
  assistant's). The trainer checks that the tokens it learns from are the tokens the server
  will see.
- **Student:** TwIL-8B, frozen base in bf16, rank-16 LoRA (alpha 32) on every linear layer
  (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Optimization:** AdamW, peak lr 1e-4, linear warmup over 10 steps then cosine decay to 10%,
  2 epochs (430 steps, ~2.1 hours on one GB10). Loss on assistant tokens only.
- **Merge:** adapters folded into the base, stored bf16 (this checkpoint).

Plain SFT on verified trajectories beat the alternatives tried: a rejection-sampling round
(84.6% dev) and three forms of distillation from the teacher's top-16 next-token distributions
(84.3% dev best).

## Provenance

- Base: `webAI-Official/TwIL-8B` @ `9563ba7dfb70eeca4a26654b195011cbf818e7d9`
- Adapter SHA-256: `6dd99928e88539b73dbd8096c14461f9c42e1762541d6049b9b153fd012315ff`
- `brooklyn-merge.json` beside the weights records the merge inputs.
- The example's [manifest.json](https://github.com/pedronahum/tlaloc/blob/main/examples/brooklyn-eats/manifest.json)
  pins every input and output — data queries, model commits and file hashes, seeds, serving
  configurations, adapters and evaluation pass counts — and `run.sh verify` recomputes them.
- Lineage: `ibm-granite/granite-4.2-8b` → webAI TwIL-8B → this fine-tune.

## Limitations

- Brooklyn restaurants only, at the 2026-11-13 data cutoff; it has no live knowledge.
- Trained and scored on verifier-checked task distributions, not general assistant benchmarks.
- A reasoning model: budget for thinking (see above).
- Non-commercial research and education use only (license below).
- Evaluation numbers carry serving noise (±1 pass between runs).

## License

This model inherits the **webAI Non-Commercial License 1.0** from TwIL-8B: use, reproduction
and distribution are permitted **for non-commercial research and educational purposes only**,
under this license, with a complete copy of it (see `LICENSE.md`) and all upstream notices
retained. `apache-2.0-LICENSE.txt` is retained as received from the upstream checkpoint
(Granite lineage).

TwIL is a model of webAI, Inc. This fine-tune is not affiliated with, endorsed by, or
sponsored by webAI, Inc. or IBM.

## Links

- [Tlaloc repository](https://github.com/pedronahum/tlaloc)
- [Case study: an 8B restaurant agent that beats its 65B teacher](https://github.com/pedronahum/tlaloc/blob/main/docs/case-studies/brooklyn-eats.md)
- [Brooklyn Eats example](https://github.com/pedronahum/tlaloc/tree/main/examples/brooklyn-eats)
- [LoRA adapter (PEFT)](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft-lora)
