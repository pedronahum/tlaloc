#!/usr/bin/env python3
# Copyright 2026 Pedro N. Rodriguez
# SPDX-License-Identifier: Apache-2.0
"""The NemoChonk correctness gate: tlaloc serving against a reference oracle's
greedy token ids (the sm_121-patched recipe, eval/kl.py gen). The protocol is the
Qwen4 reduced gate's: the ids equal the oracle's up to the first divergence, and
at a divergence the oracle's top-2 margin is below --margin and tlaloc's choice
lies within --gap logit of the oracle's top — a near-tie cluster (two quantized
arithmetics order it differently), not a wrong answer.

  nemochonk_checks.py --model nemochonk --fixture <oracle.json> [--perturb]

Fixture: {"maxNew": N, "prompts": [{"kind": str, "promptTokens": [...],
"generatedTokens": [...], "logits": [[...]] (optional, per generated step)}]}.
"""
import argparse
import json
import sys

from sequence_client import SequenceClient

failures = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", default="localhost:8000")
    ap.add_argument("--grpc", default="localhost:8001")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--gap", type=float, default=0.25)
    ap.add_argument("--perturb", action="store_true")
    args = ap.parse_args()

    with open(args.fixture) as fh:
        fx = json.load(fh)
    max_new = int(fx["maxNew"])
    corrid = 9000
    client = SequenceClient(args.grpc, args.model, "grpc")
    for p in fx["prompts"]:
        corrid += 1
        want = list(p["generatedTokens"])
        if args.perturb:
            want[-1] += 1
        ids, _, _, logits = client.generate(corrid, p["promptTokens"], max_new)
        n = next((i for i, (a, b) in enumerate(zip(ids, want)) if a != b), len(want))
        kind = p.get("kind", "prompt")
        if n == len(want):
            check(ids == want, f"{kind} ({len(p['promptTokens'])} tokens): {n} of {max_new} ids equal the oracle's")
            continue
        if "logits" not in p:
            check(False, f"{kind}: diverged at {n} (no oracle logits to judge a near-tie); ids {ids[:n + 1]} vs {want[:n + 1]}")
            continue
        orow = p["logits"][n]
        top = max(range(len(orow)), key=lambda j: orow[j])
        second = max((j for j in range(len(orow)) if j != top), key=lambda j: orow[j])
        omargin = orow[top] - orow[second]
        ogap = orow[top] - orow[ids[n]]
        ok = not args.perturb and omargin < args.margin and ogap < args.gap
        check(ok, f"{kind}: {n} of {max_new} ids equal, then a near-tie (margin {omargin:.4f}, choice {ogap:.4f} below top)")
        worst = max(abs(a - b) for i in range(n) for a, b in zip(logits[i], p["logits"][i]))
        print(f"     worst |logit difference| over the agreeing prefix: {worst:.4f}")

    if failures:
        print(f"{len(failures)} check(s) FAILED")
        return 1
    print("all NemoChonk gate checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())