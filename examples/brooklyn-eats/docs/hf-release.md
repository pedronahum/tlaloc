# Hugging Face release

The fine-tuned student is published on Hugging Face, so anyone can load it without running
the pipeline:

| Repository | Contents | Size |
|---|---|---|
| [pedronahum/brooklyn-eats-twil-8b-sft](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft) | the merged student — `train merge`'s bf16 checkpoint, drop-in for transformers and vLLM | ~17 GB, 13 shards |
| [pedronahum/brooklyn-eats-twil-8b-sft-lora](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft-lora) | the epoch-1 LoRA adapter in PEFT's format, for the pinned base | 189 MB |

Both inherit the webAI Non-Commercial 1.0 licence (non-commercial research and education
only); each repository carries the full licence text and the upstream notices. The model
cards, kept here verbatim, cover usage, the reasoning-budget caveat and provenance:
[merged card](../hf/merged-card.md), [adapter card](../hf/adapter-card.md).

## Verified before publishing

- The merged checkpoint loads in transformers 5.17.0 (torch 2.13.0) as `GraniteForCausalLM`
  in bf16 and generates greedily: a math probe answers correctly; a Brooklyn question
  without tools refuses to invent health grades.
- The adapter loads with PEFT 0.21.0 on the pinned base revision; its greedy continuation
  of the math probe is token-identical to the merged checkpoint's. Longer free-form answers
  diverge — PEFT computes the LoRA path in bf16 at runtime while the merge folded with f32
  accumulation — so the adapter card says "up to bf16 rounding".
- Every uploaded file matches the staged bytes by size, and the adapter's SHA-256 is the
  manifest's pin (`6dd99928…`).

## Provenance and republication

The base is `webAI-Official/TwIL-8B` @ `9563ba7dfb70eeca4a26654b195011cbf818e7d9`;
`brooklyn-merge.json` beside the weights records the merge inputs. Publishing used
`huggingface_hub`'s resumable `upload_large_folder`: private first, an API check of the file
list, sizes and licence tag, then public. The staged release directories and the upload
scripts live under `build/hf-release/` (not committed); the cards above are the durable
copies.
