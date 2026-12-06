#!/usr/bin/env python3
"""Convert the RadixArk Qwen4 NVFP4 checkpoint (per-expert, modelopt) to bf16 fused
shards transformers' Qwen4Moe loads directly (fused gate_up_proj/down_proj), with a
shrunk PLE table so it fits the GB10 pool. For the tap-dump probe (qwen4_tap_probe.py).
Memory-safe: one layer at a time, bf16 shards via safetensors.torch.

  qwen4_convert_bf16.py <nvfp4-ckpt-dir> <out-dir>
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def e4m3(b):
    b = b.astype(np.uint32)
    s = (b >> 7) & 1
    e = (b >> 3) & 0xF
    m = b & 0x7
    v = np.where(e == 0, (m / 8.0) * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.int32) - 7))
    return np.where(s == 1, -v, v).astype(np.float32)


class Reader:
    def __init__(self, src, idx):
        self.src = src
        self.idx = idx
        self.cache = {}

    def _shard(self, shard):
        if shard not in self.cache:
            fh = open(self.src / shard, "rb")
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
            self.cache[shard] = (fh, 8 + n, h)
        return self.cache[shard]

    def raw(self, name):
        fh, base, h = self._shard(self.idx[name])
        m = h[name]
        s, e = m["data_offsets"]
        fh.seek(base + s)
        return fh.read(e - s), m["dtype"], m["shape"]

    def tensor(self, name):
        raw, dt, shape = self.raw(name)
        if dt == "BF16":
            a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            a = np.frombuffer(raw, dtype=np.float32)
        elif dt == "F8_E4M3":
            a = e4m3(np.frombuffer(raw, dtype=np.uint8))
        elif dt in ("U8", "I8"):
            a = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        elif dt == "I64":
            return np.frombuffer(raw, dtype=np.int64).reshape(shape)
        else:
            raise ValueError(f"{name}: {dt}")
        return a.reshape(shape)

    def dequant(self, name):
        codes = self.tensor(name)  # [out, in/2]
        out, half = codes.shape
        codes = codes.astype(np.uint8)
        vals = np.stack([E2M1[codes & 0xF], E2M1[codes >> 4]], -1).reshape(out, half * 2)
        sc = self.tensor(name.replace(".weight", ".weight_scale")).reshape(out, half * 2 // 16)
        sc2 = self.tensor(name.replace(".weight", ".weight_scale_2")).reshape(-1)
        vals = (vals.reshape(out, -1, 16) * sc[:, :, None]).reshape(out, -1)
        vals = vals * (sc2[:, None] if sc2.size == out else sc2[0])
        return vals

    def is_nvfp4(self, name):
        return name.endswith(".weight") and (name[:-len(".weight")] + ".weight_scale_2") in self.idx

    def close(self):
        for fh, _, _ in self.cache.values():
            fh.close()


def bf16(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16)


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((src / "config.json").read_text())
    t = cfg["text_config"]
    nl, ne = t["num_hidden_layers"], t["num_experts"]
    inter, hidden = t["moe_intermediate_size"], t["hidden_size"]
    r = Reader(src, idx)
    weight_map = {}
    shard_no = 0

    def save(tensors):
        nonlocal shard_no
        shard_no += 1
        fn = f"model-{shard_no:05d}.safetensors"
        save_file(tensors, str(out / fn))
        for k in tensors:
            weight_map[k] = fn

    # Non-expert, non-table weights (dequant NVFP4 linears, copy the rest), one shard.
    misc = {}
    for name in idx:
        if ".mlp.experts." in name or "ple_embedding.ngram_embedding" in name:
            continue
        if name.endswith((".weight_scale", ".weight_scale_2", ".input_scale")):
            continue
        if r.is_nvfp4(name):
            misc[name] = bf16(r.dequant(name))
        else:
            a = r.tensor(name)
            misc[name] = torch.from_numpy(np.ascontiguousarray(a)) if a.dtype == np.int64 else bf16(a)
    save(misc)
    del misc
    # Fused experts, one shard per layer.
    for l in range(nl):
        gu = torch.zeros((ne, 2 * inter, hidden), dtype=torch.bfloat16)
        dn = torch.zeros((ne, hidden, inter), dtype=torch.bfloat16)
        for e in range(ne):
            p = f"model.language_model.layers.{l}.mlp.experts.{e}."
            g = r.dequant(p + "gate_proj.weight")
            u = r.dequant(p + "up_proj.weight")
            d = r.dequant(p + "down_proj.weight")
            gu[e] = bf16(np.concatenate([g, u], 0))
            dn[e] = bf16(d)
        save({f"model.language_model.layers.{l}.mlp.experts.gate_up_proj": gu,
              f"model.language_model.layers.{l}.mlp.experts.down_proj": dn})
        print(f"layer {l} fused", flush=True)
    r.close()
    cfg.pop("quantization_config", None)
    t["ngram_vocab_size_base"] = 50
    t["make_ngram_vocab_size_divisible_by"] = 8
    (out / "config.json").write_text(json.dumps(cfg))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    for extra in ("tokenizer-compat", "generation_config.json"):
        s, d = src / extra, out / extra
        if s.exists() and not d.exists():
            os.symlink(s, d)
    print(f"converted to {out} ({shard_no} shards)", flush=True)


if __name__ == "__main__":
    main()
