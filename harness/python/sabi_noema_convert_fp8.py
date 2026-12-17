#!/usr/bin/env python3
"""Convert sabicap/sabi-noema-1.5's bf16 checkpoint to ModelOpt-style FP8.

The layers' 2D linears become F8_E4M3 codes with one f32 scale per output row
(scale = max|row| / 448, the e4m3fn max), the format tlaloc's HfCheckpoint
dequantizes as FP8_TENSOR (`w = f8e4m3fnToFloat(code) * weight_scale[row]`).
Embeddings, the LM head, norms, the Gated DeltaNet's 1D/3D parameters, the
vision tower and the LoopRes adapter stay as stored; config.json gains
quantization_config {quant_method: modelopt}. The shard layout and index are
preserved (each scale lands in its weight's shard).

One shard at a time (~5 GB), so the whole 55 GB never sits in memory twice.

  ~/.local/venvs/vllm/bin/python harness/python/sabi_noema_convert_fp8.py \
      <bf16-snapshot> <out-dir>
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

E4M3_MAX = 448.0


def is_layer_linear(name: str, t: torch.Tensor) -> bool:
    return ".layers." in name and name.endswith(".weight") and t.dim() == 2


def quantize_rowwise(w: torch.Tensor):
    """ModelOpt FP8 per-output-row: codes e4m3fn, scale = max|row| / 448."""
    w = w.float()
    scale = w.abs().amax(dim=1) / E4M3_MAX
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = (w / scale[:, None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return codes, scale.float()


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    new_map = {}
    total = 0
    n_q = 0
    for shard in shards:
        tensors = load_file(str(src / shard))
        out_tensors = {}
        for name, t in tensors.items():
            if is_layer_linear(name, t):
                codes, scale = quantize_rowwise(t)
                out_tensors[name] = codes
                scale_name = name[: -len(".weight")] + ".weight_scale"
                out_tensors[scale_name] = scale
                new_map[scale_name] = shard
                n_q += 1
            else:
                out_tensors[name] = t
            new_map[name] = shard
        save_file(out_tensors, str(out / shard))
        total += sum(t.numel() * t.element_size() for t in out_tensors.values())
        print(f"{shard}: {len(out_tensors)} tensors ({n_q} linears quantized so far)", flush=True)
    index["weight_map"] = new_map
    index["metadata"] = {"total_size": total}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "modelopt", "fmt": "e4m3"}
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for f in src.iterdir():
        if f.is_file() and f.name not in {"config.json", "model.safetensors.index.json"} and f.suffix != ".safetensors":
            shutil.copy2(f, out / f.name)
    if (src / "loopres_adapter").is_dir():
        shutil.copytree(src / "loopres_adapter", out / "loopres_adapter", dirs_exist_ok=True)
    print(f"converted {n_q} linears to FP8 (per-row scales); {total / 1e9:.1f} GB of shards at {out}", flush=True)


if __name__ == "__main__":
    main()
