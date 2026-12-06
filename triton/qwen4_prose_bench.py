#!/usr/bin/env python3
# Copyright 2026 Pedro N. Rodriguez
# SPDX-License-Identifier: Apache-2.0
"""Prose decode and TTFT of the served Qwen4 against the TensorFold conditions
(mia-ai.net/models/Qwen4-35B-FP8-DGX-Spark): one stream, thinking on, effort
high, 256 new tokens. Greedy here (the artifact without -Psampling=true); the
sampled comparison (temp 0.7, top_k 20) needs the sampling export and is
reported separately.

Two stages, two venvs:
  1. the qwen4 overlay renders the compat chat template and tokenizes:
     PYTHONPATH=~/.local/venvs/qwen4-overlay ~/.local/venvs/vllm/bin/python \
         triton/qwen4_prose_bench.py --prepare <tokenizer-compat-dir> prompts.json
  2. the Triton client venv measures:
     ~/.local/venvs/triton-client/bin/python triton/qwen4_prose_bench.py \
         --model qwen4-fp8 --prompts prompts.json [--tokens 256]

Per prompt: a 1-token generation gives the TTFT (prefill + first step), a
1+tokens generation the decode wall; decode tok/s = tokens / (long - short).
"""

import argparse
import json
import sys
import time


def prepare(compat_dir, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(compat_dir)
    texts = [
        "Write a short essay about the sea.",
        "Explain how a bicycle stays upright.",
        "Describe a morning in a city.",
        "What makes a good story?",
    ]
    prompts = []
    for text in texts:
        rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True, reasoning_effort="high")
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        prompts.append({"text": text, "ids": ids})
    with open(out, "w") as f:
        json.dump(prompts, f)
    print(f"wrote {len(prompts)} prompts ({[len(p['ids']) for p in prompts]} tokens)")


def bench(args):
    sys.path.insert(0, "/home/pedro/programming/tlaloc/triton")
    from sequence_client import SequenceClient
    prompts = json.load(open(args.prompts))
    client = SequenceClient(args.grpc, args.model, "grpc")
    corrid = 20000
    rates = []
    for p in prompts:
        corrid += 1
        t0 = time.perf_counter()
        first = client.generate_tokens(corrid, p["ids"], 1, start=True, end=True)
        t1 = time.perf_counter()
        corrid += 1
        long = client.generate_tokens(corrid, p["ids"], 1 + args.tokens, start=True, end=True)
        t2 = time.perf_counter()
        ttft_ms = (t1 - t0) * 1000
        decode_s = t2 - t1
        n = len(long) - 1
        rate = n / decode_s if decode_s > 0 else 0.0
        rates.append(rate)
        print(f"{p['text']!r} ({len(p['ids'])} prompt tokens): TTFT {ttft_ms:.0f} ms, "
              f"{n} tokens in {decode_s:.2f} s = {rate:.1f} tok/s (greedy, thinking on)")
    if rates:
        print(f"mean decode {sum(rates)/len(rates):.1f} tok/s over {len(rates)} prose prompts")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prepare", nargs=2, metavar=("COMPAT_DIR", "OUT"))
    ap.add_argument("--model", default="qwen4-fp8")
    ap.add_argument("--grpc", default="localhost:8001")
    ap.add_argument("--prompts")
    ap.add_argument("--tokens", type=int, default=256)
    args = ap.parse_args()
    if args.prepare:
        prepare(*args.prepare)
    else:
        if not args.prompts:
            ap.error("--prompts required (run --prepare first)")
        bench(args)


if __name__ == "__main__":
    main()
