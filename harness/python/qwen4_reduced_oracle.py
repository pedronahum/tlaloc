#!/usr/bin/env python3
"""A reduced-depth copy of the released Qwen4-35B-A3B-FP8 weights and its greedy
oracle: the correctness gate before any performance claim (qwen4-perf-plan.md
part 1). The first --layers layers (3 Gated DeltaNet + 1 indexed attention at
the default 4), the real PLE n-gram table, embeddings, final norm and head —
~50 GB dequantized to bf16, which fits the GB10's pool where the full model's
~110 GB does not. The MTP head and vision are dropped on both sides.

Writes:
  <out>/checkpoint/   the reduced config + the selected tensors AS STORED
                      (FP8 codes and scales), for tlaloc's own dequantization
  <out>/oracle.json   transformers 5.27 greedy ids and f32 logits, CUDA bf16
                      eager, thinking on, the compat chat template

The oracle runs on the GPU (the modeling's Triton kernels refuse CPU tensors),
serial with tlaloc's side; a watchdog thread exits if MemAvailable falls below
6 GiB (the GB10's OOM killer kills bystanders). Run with the qwen4 overlay:

    PYTHONPATH=~/.local/venvs/qwen4-overlay ~/.local/venvs/vllm/bin/python \
        harness/python/qwen4_reduced_oracle.py <fp8-snapshot-dir> <out> [--layers 4] [--tokens 8]
"""
import argparse
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

import torch


def mem_available_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def watchdog(floor_gib: float = 6.0):
    while True:
        if mem_available_gib() < floor_gib:
            print(f"WATCHDOG: MemAvailable {mem_available_gib():.1f} GiB < {floor_gib}; exiting", file=sys.stderr, flush=True)
            os._exit(3)
        time.sleep(2)


def read_safetensors(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return {k: v for k, v in header.items() if k != "__metadata__"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=8)
    args = ap.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()

    ckpt = args.checkpoint
    out = args.out
    (out / "checkpoint").mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt / "config.json").read_text())
    t = cfg["text_config"]
    k = args.layers
    assert t["layer_types"][:k].count("full_attention") >= 1, "need an attention layer in the reduction"
    t["num_hidden_layers"] = k
    t["layer_types"] = t["layer_types"][:k]
    t["ple_layer_ids"] = [i for i in t.get("ple_layer_ids", []) if i <= k]
    for key in ("mtp", "mtp_layer_types"):
        t.pop(key, None)
    t["mtp_num_hidden_layers"] = 0
    t["num_mtp_layers"] = 0
    t["mtp_use_dedicated_embeddings"] = False
    cfg["architectures"] = ["Qwen4MoeForConditionalGeneration"]
    (out / "checkpoint" / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    # Select the tensors the reduced forward reads, as stored.
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    prefixes = ["model.language_model.embed_tokens.", "model.language_model.norm.",
                "model.language_model.hyper_connection_mixer.", "lm_head.",
                "model.language_model.ple."] + [f"model.language_model.layers.{i}." for i in range(k)]
    selected = {name: shard for name, shard in index.items() if any(name.startswith(p) for p in prefixes)}
    print(f"selected {len(selected)} tensors from {len(set(selected.values()))} shards", flush=True)

    # Write the subset as one safetensors file, codes and scales untouched.
    by_shard = {}
    for name, shard in selected.items():
        by_shard.setdefault(shard, []).append(name)
    entries, blob = {}, bytearray()
    for shard, names in sorted(by_shard.items()):
        header = read_safetensors(ckpt / shard)
        with open(ckpt / shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            base = 8 + n
            for name in sorted(names):
                meta = header[name]
                s, e = meta["data_offsets"]
                f.seek(base + s)
                data = f.read(e - s)
                entries[name] = {"dtype": meta["dtype"], "shape": meta["shape"],
                                 "data_offsets": [len(blob), len(blob) + len(data)]}
                blob += data
        print(f"  {shard}: {len(names)} tensors, {len(blob)/2**30:.1f} GiB total", flush=True)
    hj = json.dumps(entries).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(out / "checkpoint" / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(blob)
    del blob
    (out / "checkpoint" / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {name: "model.safetensors" for name in entries}}))
    for extra in ("generation_config.json", "tokenizer-compat"):
        src = ckpt / extra
        dst = out / "checkpoint" / extra
        if src.is_dir():
            if not dst.exists():
                os.symlink(src, dst)
        elif src.is_file():
            dst.write_bytes(src.read_bytes())

    # The oracle: transformers loads the reduced checkpoint, dequantizing FP8,
    # straight onto the GPU (the qwen4_moe modeling launches Triton kernels that
    # refuse CPU tensors). Serial with tlaloc's side, so the pool is free.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"loading the reduced model (MemAvailable {mem_available_gib():.1f} GiB)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        out / "checkpoint", dtype=torch.bfloat16, attn_implementation="eager",
        device_map="cuda:0", low_cpu_mem_usage=True)
    model.eval()
    tok = AutoTokenizer.from_pretrained(ckpt / "tokenizer-compat")
    prompts = [
        ("capital", "The capital of France is"),
        ("sea", "Write a short paragraph about the sea."),
    ]
    fixture = {"oracle": "transformers Qwen4MoeForConditionalGeneration, reduced to the first "
                         f"{k} layers, bf16 CUDA eager, greedy, thinking on",
               "layers": k, "maxNew": args.tokens, "prompts": []}
    for kind, text in prompts:
        msgs = [{"role": "user", "content": text}]
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           reasoning_effort="high")
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids])
        with torch.no_grad():
            gen = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=args.tokens,
                                 do_sample=False, eos_token_id=None, pad_token_id=0,
                                 output_logits=True, return_dict_in_generate=True)
        new = gen.sequences[0, len(ids):].tolist()
        fixture["prompts"].append({
            "kind": kind, "promptTokens": ids, "generatedTokens": new,
            "logits": [lg[0].float().tolist() for lg in gen.logits],
        })
        print(f"  {text!r}: {new}", flush=True)
    (out / "oracle.json").write_text(json.dumps(fixture))
    print(f"done; MemAvailable {mem_available_gib():.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
