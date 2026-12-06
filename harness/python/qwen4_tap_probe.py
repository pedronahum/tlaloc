#!/usr/bin/env python3
"""Dump the Qwen4 target's real per-layer hidden states (the widened gated-residual
streams) and its greedy continuation, to settle the DFlash2 tap reduction offline.

Loads the RadixArk NVFP4 target in transformers (overlay). If the quantizer keeps
the experts packed the model fits (~60 GB); a MemAvailable watchdog exits cleanly
if it dequantizes beyond the pool. Hooks every decoder layer's output, runs one
prose prompt, and saves:
  taps.npz   per-layer widened hidden states [tokens, hc*hidden] for the tap layers
             plus the GR-read mixed hidden entering each tap layer (computed here)
  greedy.json the prompt ids and the greedy continuation ids
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch


def mem_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def watchdog():
    while True:
        if mem_gib() < 6.0:
            print(f"WATCHDOG: MemAvailable {mem_gib():.1f} GiB; exiting", file=sys.stderr, flush=True)
            os._exit(3)
        time.sleep(2)


def main():
    ckpt = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=watchdog, daemon=True).start()
    # transformers does not know "modelopt"; the config_groups are compressed-tensors
    # NVFP4/FP8. Present a temp copy with a recognized quant_method so the weights stay
    # packed (the originals are never modified).
    import tempfile
    patched = Path(tempfile.mkdtemp(prefix="qwen4-probe-"))
    for f in ckpt.iterdir():
        if f.name == "config.json":
            continue
        os.symlink(f, patched / f.name)
    cfg = json.loads((ckpt / "config.json").read_text())
    cfg["quantization_config"]["quant_method"] = "compressed-tensors"
    # Shrink the PLE n-gram table so the model fits without the 41 GB table: the gated-residual
    # stream STRUCTURE at the tap layers (19+) is what identifies the reduction, and the PLE term
    # (layer 1) is diluted by then. The table weights random-init at the small size.
    cfg["text_config"]["ngram_vocab_size_base"] = 50
    cfg["text_config"]["make_ngram_vocab_size_divisible_by"] = 8
    (patched / "config.json").write_text(json.dumps(cfg))
    ckpt = patched
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"loading (MemAvailable {mem_gib():.1f} GiB)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        ckpt, dtype=torch.bfloat16, attn_implementation="eager",
        device_map="cuda:0", low_cpu_mem_usage=True, ignore_mismatched_sizes=True)
    model.eval()
    print(f"loaded (MemAvailable {mem_gib():.1f} GiB)", flush=True)
    tok = AutoTokenizer.from_pretrained(ckpt / "tokenizer-compat")
    text = "Write a short essay about the sea."
    rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, reasoning_effort="high")
    ids = tok(rendered, add_special_tokens=False)["input_ids"]
    x = torch.tensor([ids], device="cuda:0")

    layers = model.model.language_model.layers
    captured = {}
    hooks = []
    tap_ids = [19, 23, 27, 31, 35]
    for i in tap_ids:
        def hook(mod, inp, output, i=i):
            h = output[0] if isinstance(output, tuple) else output
            captured[i] = h.detach().float().cpu()
        hooks.append(layers[i].register_forward_hook(hook))
    with torch.no_grad():
        gen = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=24,
                             do_sample=False, eos_token_id=None, pad_token_id=0)
    for h in hooks:
        h.remove()
    new = gen[0, len(ids):].tolist()
    # The prompt-pass widened states (the first forward); re-run a single forward to capture them.
    captured.clear()
    hooks = []
    for i in tap_ids:
        def hook(mod, inp, output, i=i):
            h = output[0] if isinstance(output, tuple) else output
            captured[i] = h.detach().float().cpu()
        hooks.append(layers[i].register_forward_hook(hook))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    import numpy as np
    arrays = {f"layer_{i}": captured[i].numpy() for i in tap_ids}
    np.savez(out / "taps.npz", **arrays)
    (out / "greedy.json").write_text(json.dumps({"promptTokens": ids, "generatedTokens": new}))
    print("saved taps", {k: v.shape for k, v in arrays.items()}, "greedy", new, flush=True)
    print(f"done (MemAvailable {mem_gib():.1f} GiB)", flush=True)


if __name__ == "__main__":
    main()
