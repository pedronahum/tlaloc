#!/usr/bin/env python3
"""Greedy oracle for the released sabicap/sabi-noema-1.5 checkpoint (bf16, CUDA).

transformers has no LoopRes class and the bundled vllm-loopres plugin needs
vllm >= 0.34 (this host has 0.29), so this drives transformers' own Qwen3_5TextModel
layers through the LoopRes R=2 schedule with the same `Router`/`LoopResSchedule`
ports used by the tiny fixture (sabi_noema_fixture.py): prelude 0..15, core 16..47
twice (8 superblocks of 4, router before each pass-2 superblock and at the exit),
coda 48..63, one DynamicCache per pass (A_FULL). Vision is dropped; the router
stays FP32 while the backbone runs bf16 eager, as the plugin does.

Writes <out>/oracle.json: chat-rendered prompt ids, greedy ids, f32 logits of the
prefill's last position and the first decode step, and hidden-state probes.

A watchdog thread exits if MemAvailable falls below 6 GiB (the GB10's OOM killer
kills bystanders). Run with the qwen4 overlay:

    PYTHONPATH=~/.local/venvs/qwen4-overlay ~/.local/venvs/vllm/bin/python \
        harness/python/sabi_noema_real_oracle.py <snapshot-dir> <out> [--tokens 24]
"""
import argparse
import json
import os
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

sys.path.insert(0, str(Path(__file__).parent))
from sabi_noema_fixture import LoopResSchedule, Router  # noqa: E402

PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Write a Python function that returns the n-th Fibonacci number.",
]


def mem_available_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def watchdog(floor_gib: float = 6.0):
    while True:
        if mem_available_gib() < floor_gib:
            print(f"WATCHDOG: MemAvailable {mem_available_gib():.1f} GiB < {floor_gib}; exiting",
                  file=sys.stderr, flush=True)
            os._exit(3)
        time.sleep(2)


class RealSabi(torch.nn.Module):
    def __init__(self, text_config: Qwen3_5TextConfig):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = q35.Qwen3_5TextModel(text_config)
        self.lm_head = torch.nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--loops", type=int, default=None, help="override num_loops (1 = stock backbone control)")
    ap.add_argument("--weight-quant", choices=["none", "int8", "fp8", "nvfp4"], default="none",
                    help="int8: per-output-channel symmetric int8 (max|w|/127); "
                         "fp8: per-output-row ModelOpt e4m3 (max|row|/448); "
                         "nvfp4: Nvfp4Quantizer's e2m1 codes, e4m3 per-16 block scales, f32 tensor "
                         "scale amax/(6*448), ties to even mantissa; "
                         "embeddings, head, norms and the router stay as stored")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=watchdog, daemon=True).start()

    cfg = json.loads((args.checkpoint / "config.json").read_text())
    apath = args.checkpoint / "loopres_adapter" / "adapter_config.json"
    acfg = json.loads(apath.read_text()) if apath.exists() else None
    text_config = Qwen3_5TextConfig(**cfg["text_config"])
    text_config._attn_implementation = "eager"

    with torch.device("meta"):
        model = RealSabi(text_config)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(index.values()))
    state = {}
    for shard in shards:
        for k, v in load_file(str(args.checkpoint / shard)).items():
            # Vision tower and MTP head are not part of the target-only greedy
            # reference: verified speculation preserves the target distribution.
            if k.startswith("model.visual.") or k.startswith("mtp."):
                continue
            state[k] = v
        print(f"read {shard}: {len(state)} tensors, MemAvailable {mem_available_gib():.1f} GiB", flush=True)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    assert not missing, f"missing keys: {missing[:5]}"
    # The parameters now own the tensors; drop the dict so the CUDA transfer can
    # free each CPU copy as it goes (holding both peaks at ~2x the model and has
    # tripped the MemAvailable watchdog on the 121 GiB pool).
    n_tensors = len(state)
    del state
    import gc
    gc.collect()
    # Non-persistent buffers (the rotary tables) were built on meta and are not
    # in the state dict; give them real data before the move, then rebuild them
    # in FP32 on the device (the move narrows them to bf16 with the rest).
    model.model.language_model.rotary_emb = q35.Qwen3_5TextRotaryEmbedding(config=text_config)
    model = model.to(dtype=torch.bfloat16, device="cuda").eval()
    model.model.language_model.rotary_emb = q35.Qwen3_5TextRotaryEmbedding(config=text_config).to("cuda")
    print(f"loaded {n_tensors} tensors to CUDA bf16", flush=True)
    # Quantization round-trip on device, after the bf16 move: for nvfp4 the
    # dequantized weights stay FP32 (the serving kernel dequantizes in fp32
    # against bf16 activations); a later global cast would re-narrow them.
    if args.weight_quant in ("int8", "fp8", "nvfp4"):
        n_q = 0
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
        with torch.no_grad():
            for name, p in model.named_parameters():
                if ".layers." in name and name.endswith(".weight") and p.dim() == 2:
                    w = p.float()
                    if args.weight_quant == "int8":
                        scale = w.abs().amax(dim=1, keepdim=True) / 127.0
                        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
                        codes = torch.clamp(torch.round(w / scale), -127, 127)
                        p.copy_((codes * scale).to(p.dtype))
                    elif args.weight_quant == "fp8":
                        scale = w.abs().amax(dim=1, keepdim=True) / 448.0
                        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
                        codes = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                        p.copy_((codes.float() * scale).to(p.dtype))
                    else:
                        rows, cols = w.shape
                        amax = w.abs().max()
                        s2 = (amax / (6.0 * 448.0)) if amax > 0 else torch.tensor(1.0, device="cuda")
                        g = w.reshape(rows, cols // 16, 16)
                        gmax = g.abs().amax(dim=-1, keepdim=True)
                        sb = (gmax / 6.0 / s2).clamp(max=448.0).to(torch.float8_e4m3fn).float()
                        step = sb * s2
                        x = (g / step).clamp(-6.0, 6.0)
                        a = x.abs()
                        best = torch.zeros_like(a, dtype=torch.long)
                        bd = (e2m1[0] - a).abs()
                        for m in range(1, 8):
                            d = (e2m1[m] - a).abs()
                            upd = (d < bd) | ((d == bd) & (m % 2 == 0))
                            best = torch.where(upd, torch.full_like(best, m), best)
                            bd = torch.where(upd, d, bd)
                        sign = torch.where(x < 0, -1.0, 1.0)
                        deq = e2m1[best] * sign * step
                        p.data = deq.reshape(rows, cols)
                    n_q += 1
        print(f"{args.weight_quant} round-tripped {n_q} layer linears", flush=True)

    if acfg is not None:
        adapter = load_file(str(args.checkpoint / "loopres_adapter" / "adapter.safetensors"))
        router = Router(
            adapter, text_config.hidden_size, acfg["loopres_num_heads"],
            (acfg["loop_end"] - acfg["loop_start"]) // 4, acfg["max_loops"],
            acfg["loopres_window"], text_config.rms_norm_eps, acfg["loopres_query_rank"],
            acfg["loopres_include_prelude"], acfg["loopres_exit_attn"],
        ).to("cuda")
        sched = LoopResSchedule(model.model.language_model, model.lm_head, router, text_config,
                                acfg["loop_start"], acfg["loop_end"], args.loops or acfg["num_loops"])
    else:
        # Stock qwen3_5 checkpoint (no LoopRes side-car): a single pass, no router.
        sched = LoopResSchedule(model.model.language_model, model.lm_head, None, text_config,
                                0, 0, 1)

    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint))
    entries = []
    for pi, prompt in enumerate(PROMPTS):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True,
        )
        # BatchEncoding is a UserDict, not a dict — check the Mapping protocol.
        ids = rendered["input_ids"] if isinstance(rendered, Mapping) else rendered
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        sched.reset()
        logits = sched.step(ids, probe=(pi == 0))
        prefill_logits = logits[0, -1].float().cpu().tolist()
        step_logits = [prefill_logits]
        generated, decode_logits = [], None
        nxt = int(logits[0, -1].argmax())
        for step in range(args.tokens):
            generated.append(nxt)
            lg = sched.step([nxt])
            row = lg[0, -1].float().cpu().tolist()
            step_logits.append(row)
            if step == 0:
                decode_logits = row
            nxt = int(lg[0, -1].argmax())
        entry = {
            "kind": "chat",
            "prompt": prompt,
            "promptTokens": ids,
            "generatedTokens": generated,
            "generatedText": tokenizer.decode(generated),
            "prefillLogits": prefill_logits,
            "firstDecodeLogits": decode_logits,
            # One row per step (prefill first), the qwen4 fixture format the
            # serving gate's near-tie rule reads.
            "logits": step_logits,
        }
        if pi == 0:
            entry["probes"] = sched.probes
        entries.append(entry)
        print(f"prompt {pi} ({len(ids)} tokens): {generated}\n  {entry['generatedText']!r}", flush=True)
        # Write after every prompt so a late failure still leaves the earlier results.
        oracle = {
            "model": "sabicap/sabi-noema-1.5",
            "oracle": "transformers Qwen3_5TextModel layers through the LoopRes R=2 schedule "
                      "(vllm-loopres port), bf16 CUDA eager backbone, FP32 router, "
                      "per-pass DynamicCache (A_FULL), greedy, thinking on",
            "tokens": args.tokens,
            "maxNew": args.tokens,
            "weightQuant": args.weight_quant,
            "prompts": entries,
        }
        (args.out / "oracle.json").write_text(json.dumps(oracle, indent=1) + "\n")

    print(f"wrote {args.out / 'oracle.json'}", flush=True)


if __name__ == "__main__":
    main()
