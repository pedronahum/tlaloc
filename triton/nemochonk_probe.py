#!/usr/bin/env python3
# Copyright 2026 Pedro N. Rodriguez
# SPDX-License-Identifier: Apache-2.0
"""A generation probe for a served NemoChonk artifact: greedy-decode a short
prompt and print the token ids and timing. Validates the serving path (prefill
+ decode + the wide-residual/GDP/DSA/MoE graphs) end to end.

  nemochonk_probe.py --model nemochonk-reduced [--prompt "text"] [--max-new 16]

The prompt is tokenized with the checkpoint's tekken.json when --tekken is given
(default ~/.cache/tlaloc-checkpoints/nemochonk/tekken.json via mistral_common);
otherwise a few fixed token ids are used (the reduced model's output is not
meaningful text — the probe checks that it generates).
"""
import argparse
import os
import sys

from sequence_client import SequenceClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", default="localhost:8000")
    ap.add_argument("--grpc", default="localhost:8001")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--tekken", default=os.path.expanduser("~/.cache/tlaloc-checkpoints/nemochonk/tekken.json"))
    ap.add_argument("--ids", default="")
    args = ap.parse_args()

    if args.ids:
        prompt = [int(x) for x in args.ids.split(",")]
    else:
        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
            tok = MistralTokenizer.from_file(args.tekken)
            prompt = tok.encode(args.prompt, bos=True).ids
        except Exception as e:
            print(f"(tekken unavailable: {e}; using fixed ids)", file=sys.stderr)
            prompt = [1, 100, 200, 300, 400]

    client = SequenceClient(args.grpc, args.model, "grpc")
    ids, pre, steps, logits = client.generate(9001, prompt, args.max_new)
    print(f"prompt ({len(prompt)} ids): {prompt[:12]}{'...' if len(prompt) > 12 else ''}")
    print(f"generated {len(ids)} ids: {ids}")
    if steps:
        med = sorted(steps)[len(steps) // 2]
        print(f"prefill {pre:.1f} ms, decode step median {med:.1f} ms ({1000.0 / med:.1f} tok/s)")
    print(f"logits shape: {len(logits)} x {len(logits[0]) if logits else 0}")
    print("PROBE OK")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
