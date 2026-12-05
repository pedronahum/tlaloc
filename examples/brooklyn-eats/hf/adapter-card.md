---
language:
  - en
library_name: peft
pipeline_tag: text-generation
base_model: webAI-Official/TwIL-8B
license: other
license_name: webai-non-commercial-license-ver.-1.0
license_link: LICENSE.md
tags:
  - lora
  - peft
  - granite
  - twil
  - agent
  - tool-use
  - reasoning
  - brooklyn-eats
  - tlaloc
---

# Brooklyn Eats — TwIL-8B SFT (LoRA adapter)

The rank-16 LoRA adapter that turns [webAI-Official/TwIL-8B](https://huggingface.co/webAI-Official/TwIL-8B)
into the Brooklyn Eats restaurant agent — an 8B student that passes more held-out tasks than
its 65B teacher (87.6% dev / 84.8% test vs 83.2% / 82.4%). PEFT format, 189 MB.

- **Merged, ready-to-run checkpoint:** [pedronahum/brooklyn-eats-twil-8b-sft](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft)
- **Full story, tools and database:** [Brooklyn Eats case study](https://github.com/pedronahum/tlaloc/blob/main/docs/case-studies/brooklyn-eats.md) in [Tlaloc](https://github.com/pedronahum/tlaloc)
- **License:** webAI Non-Commercial 1.0 — non-commercial research and education only

## Load it

The adapter was trained against base revision
`9563ba7dfb70eeca4a26654b195011cbf818e7d9` — pin it, since the base repository's head moves:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "webAI-Official/TwIL-8B",
    revision="9563ba7dfb70eeca4a26654b195011cbf818e7d9",
    dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "pedronahum/brooklyn-eats-twil-8b-sft-lora")
tok = AutoTokenizer.from_pretrained("webAI-Official/TwIL-8B")
```

Tested with peft 0.21.0, transformers 5.17.0, torch 2.13.0.

`model.merge_and_unload()` folds the adapter into the base and reproduces the merged
checkpoint up to bf16 rounding; the exact evaluated bytes are in the
[merged repo](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft).

## Configuration

| | |
|---|---|
| Rank / alpha | 16 / 32 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (every linear layer) |
| Dropout / bias | 0.0 / none |
| Task | CAUSAL_LM |
| Training | AdamW, peak lr 1e-4, 10-step linear warmup + cosine decay to 10%, 2 epochs (430 steps) on 217 verifier-passed Ripple-65B trajectories; loss on assistant tokens only |
| Trained with | [Tlaloc](https://github.com/pedronahum/tlaloc) (Kotlin, one NVIDIA DGX Spark), saved in PEFT format |

## Reasoning budget

TwIL is a reasoning model: thinking counts against the generation budget. Give it ≥2048 new
tokens per tool step and ~3072 for a final answer, and check the stop reason — small budgets
produce truncated or empty visible content.

## Provenance

- Adapter SHA-256: `6dd99928e88539b73dbd8096c14461f9c42e1762541d6049b9b153fd012315ff` (the pin in the example's [manifest.json](https://github.com/pedronahum/tlaloc/blob/main/examples/brooklyn-eats/manifest.json))
- `brooklyn-adapter.json` records the base repo and revision.
- Lineage: `ibm-granite/granite-4.2-8b` → webAI TwIL-8B → this adapter.

## License

Inherits the **webAI Non-Commercial License 1.0** from TwIL-8B: non-commercial research and
education only, under this license, with a complete copy of it (`LICENSE.md`) and upstream
notices retained. Not affiliated with, endorsed by, or sponsored by webAI, Inc. or IBM.
