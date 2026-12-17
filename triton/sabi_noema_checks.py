#!/usr/bin/env python3
# Copyright 2026 Pedro N. Rodriguez
# SPDX-License-Identifier: Apache-2.0
"""The Sabi-Noema-1.5 serving gate's comparison: a bf16 oracle against bf16 serving.

The oracle (harness/python/sabi_noema_real_oracle.py) greedy-decodes the released
weights in transformers bf16 eager through the LoopRes schedule; tlaloc serves the
same weights with bf16 projections and f32 accumulation. Two bf16 arithmetics order
a near-tie differently, so the protocol is the one qwen4_reduced_checks.py uses:
the ids equal the oracle's up to the first divergence, and at the divergence the
oracle's top-2 margin is below --margin (0.5) and tlaloc's choice lies within
--gap (0.25) logit of the oracle's top — a near-tie cluster, not a wrong answer.
The worst logit difference up to the divergence is reported, and the timing of
each prompt is printed.

With --perturb the last expected id is wrong, so the run must fail.

  sabi_noema_checks.py --model sabi-noema --fixture <out>/oracle.json
"""

import argparse
import json
import sys
import time

from sequence_client import SequenceClient

failures = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        failures.append(what)


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


def gen_spec(client, corrid, prompt, max_new):
    """Greedy ids for a speculative model: one generate call (the backend verifies
    drafts internally; empty-token continuation is not a v5 request). Prefill is
    timed with a separate one-token sequence; the decode step is the remaining
    wall time spread over the tokens after the first."""
    t0 = time.perf_counter()
    ids = list(client.generate_tokens(corrid, prompt, max_new, start=True, end=True))
    wall = (time.perf_counter() - t0) * 1e3
    t1 = time.perf_counter()
    client.generate_tokens(corrid + 100000, prompt, 1, start=True, end=True)
    prefill = (time.perf_counter() - t1) * 1e3
    n_rest = max(1, len(ids) - 1)
    steps = [max(0.0, wall - prefill) / n_rest] * n_rest
    return ids, prefill, steps, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--http", default="localhost:8000")
    ap.add_argument("--grpc", default="localhost:8001")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--gap", type=float, default=0.25)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--speculative", action="store_true",
                    help="the model verifies drafts (v5): no LOGITS output; ids come from "
                         "NEXT_TOKENS and the near-tie rule uses the oracle's logits only")
    args = ap.parse_args()

    with open(args.fixture) as fh:
        fx = json.load(fh)
    max_new = int(fx["maxNew"])
    corrid = 9000
    for proto, url in (("http", args.http), ("grpc", args.grpc)):
        client = SequenceClient(url, args.model, proto)
        for p in fx["prompts"]:
            corrid += 1
            want = list(p["generatedTokens"])
            if args.perturb:
                want[-1] += 1
            ids, _, _, logits = (gen_spec(client, corrid, p["promptTokens"], max_new)
                                 if args.speculative else
                                 client.generate(corrid, p["promptTokens"], max_new))
            n = next((i for i, (a, b) in enumerate(zip(ids, want)) if a != b), len(want))
            if n == len(want):
                check(ids == want, f"{proto} {p['kind']} prompt ({len(p['promptTokens'])} tokens): {n} of {max_new} ids equal the oracle's")
                continue
            # A divergence is allowed only at an oracle near-tie that tlaloc's
            # choice lies inside: the two bf16 arithmetics order it differently.
            orow = p["logits"][n]
            top = max(range(len(orow)), key=lambda j: orow[j])
            second = max((j for j in range(len(orow)) if j != top), key=lambda j: orow[j])
            omargin = orow[top] - orow[second]
            ogap = orow[top] - orow[ids[n]]
            ok = not args.perturb and omargin < args.margin and ogap < args.gap
            check(
                ok,
                f"{proto} {p['kind']} prompt: {n} of {max_new} ids equal, then a near-tie "
                f"(oracle margin {omargin:.4f}, tlaloc's choice {ogap:.4f} below the oracle's top; "
                f"limits {args.margin}/{args.gap})",
            )
            if logits is not None:
                worst = max(abs(a - b) for i in range(n) for a, b in zip(logits[i], p["logits"][i]))
                print(f"     worst |logit difference| over the agreeing prefix: {worst:.4f}")

    if not args.perturb and args.repeat > 0:
        client = SequenceClient(args.grpc, args.model, "grpc")
        for p in fx["prompts"]:
            prefills, steps = [], []
            for _ in range(args.repeat):
                corrid += 1
                _, pre, st, _ = (gen_spec(client, corrid, p["promptTokens"], max_new)
                                 if args.speculative else
                                 client.generate(corrid, p["promptTokens"], max_new))
                prefills.append(pre)
                steps.extend(st)
            step = median(steps)
            print(
                f"timing (gRPC, {args.repeat} runs, {p['kind']} prompt of "
                f"{len(p['promptTokens'])} tokens): prefill median {median(prefills):.1f} ms, "
                f"decode step median {step:.1f} ms ({1000.0 / step:.1f} tokens/s for one sequence)"
            )

    if failures:
        print(f"{len(failures)} check(s) FAILED")
        return 1
    print("all sabi-noema gate checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
