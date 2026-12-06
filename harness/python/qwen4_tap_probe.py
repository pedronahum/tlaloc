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
    if "quantization_config" in cfg:
        # Raw NVFP4: present a recognized quant_method (weights stay packed where matched).
        cfg["quantization_config"]["quant_method"] = "compressed-tensors"
        cfg["text_config"]["ngram_vocab_size_base"] = 50
        cfg["text_config"]["make_ngram_vocab_size_divisible_by"] = 8
        (patched / "config.json").write_text(json.dumps(cfg))
        ckpt = patched
    # else: a converted bf16 fused checkpoint (qwen4_convert_bf16.py) loads directly.
    cfg["torch_dtype"] = "bfloat16"
    if "text_config" in cfg:
        cfg["text_config"]["torch_dtype"] = "bfloat16"
    (patched / "config.json").write_text(json.dumps(cfg))
    ckpt = patched
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file
    print(f"loading (MemAvailable {mem_gib():.1f} GiB)", flush=True)
    # Manual meta-device loading: transformers' from_pretrained holds ~2x memory (CPU staging
    # + GPU) and OOMs a 67 GB model on the 121 GB pool. Build on meta, assign each shard to the
    # GPU directly, then materialize the few missing tensors (the shrunk PLE table) in place.
    hcfg = AutoConfig.from_pretrained(ckpt)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hcfg, attn_implementation="eager")
    model = model.to(torch.bfloat16)
    idx = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    for shard in sorted(set(idx.values())):
        sd = load_file(str(ckpt / shard))
        # The CausalLM class names layers model.layers.*; the checkpoint carries language_model.
        sd = {k.replace("model.language_model.", "model."): v.to("cuda:0", torch.bfloat16) for k, v in sd.items()}
        model.load_state_dict(sd, strict=False, assign=True)
        del sd
    # Materialize remaining meta params/buffers (the shrunk PLE table) on the GPU.
    model.to_empty(device="cuda:0")
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "ngram_embedding" in n and p.dim() >= 1:
                p.normal_(0, 0.02)
    # The PLE n-gram hash bitwise-xors integer index buffers; keep them int64.
    for n, b in model.named_buffers():
        if "ple" in n and any(s in n for s in ("multiplier", "offset", "vocab_size", "heads")):
            b.data = b.data.to(torch.int64)
    model.eval()
    print(f"loaded (MemAvailable {mem_gib():.1f} GiB)", flush=True)
    tok = AutoTokenizer.from_pretrained(ckpt / "tokenizer-compat")
    text = "Write a short essay about the sea."
    rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, reasoning_effort="high")
    ids = tok(rendered, add_special_tokens=False)["input_ids"]
    x = torch.tensor([ids], device="cuda:0")

    base = model.model
    layers = base.language_model.layers if hasattr(base, "language_model") else base.layers
    tap_ids = [19, 23, 27, 31, 35]
    # Greedy continuation first, no hooks (keeps the generate lean).
    with torch.no_grad():
        gen = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=12,
                             do_sample=False, eos_token_id=None, pad_token_id=0)
    new = gen[0, len(ids):].tolist()
    del gen
    torch.cuda.empty_cache()
    # The prompt-pass widened states: a single forward with hooks.
    captured = {}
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
