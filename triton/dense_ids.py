#!/usr/bin/env python3
"""Dump or compare greedy ids of a served model (v2 LOGITS or v5 NEXT_TOKENS).

  dense_ids.py dump <http> <model> <out.json> [--speculative]
  dense_ids.py compare <a.json> <b.json>

Prompts are the two fixed chat prompts of the showcase gates, rendered as plain
token sequences by the server's own tokenizer? No — ids come from the model's
tokenizer via transformers is not available here; instead the prompts are the
same fixed id sequences the gates use (64-token chat prompts), read from the
oracle json given by --oracle.
"""
import argparse
import json
import sys

from sequence_client import SequenceClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "compare"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("c", nargs="?")
    ap.add_argument("--oracle", required=False)
    ap.add_argument("--speculative", action="store_true")
    ap.add_argument("--max-new", type=int, default=24)
    args = ap.parse_args()

    if args.cmd == "compare":
        a, b = json.load(open(args.a)), json.load(open(args.b))
        tot = agree = 0
        for pa, pb in zip(a["prompts"], b["prompts"]):
            ia, ib = pa["ids"], pb["ids"]
            n = min(len(ia), len(ib))
            agree += sum(x == y for x, y in zip(ia[:n], ib[:n]))
            tot += n
            first = next((i for i in range(n) if ia[i] != ib[i]), n)
            print(f"prompt: {first}/{n} agree before first divergence")
        print(f"agreement {agree}/{tot} = {100.0 * agree / tot:.1f}%")
        return 0 if agree / tot >= 0.95 else 1

    oracle = json.load(open(args.oracle))
    client = SequenceClient(args.a, args.b, "http")
    # Decoupled models refuse plain HTTP infer; stream over gRPC instead.
    # Create the gRPC client lazily: its channel threads keep the process alive
    # at exit even when unused.
    import urllib.request
    cfg = json.load(urllib.request.urlopen(f"http://{args.a}/v2/models/{args.b}/config"))
    decoupled = bool(cfg.get("model_transaction_policy", {}).get("decoupled", False))
    grpc = None
    out = {"prompts": []}
    corrid = 7000
    for p in oracle["prompts"]:
        corrid += 1
        prompt = p["promptTokens"]
        if args.speculative or decoupled:
            if grpc is None:
                grpc = SequenceClient(args.a.rsplit(":", 1)[0] + ":8001", args.b, "grpc")
            ids = []
            for _, toks in grpc.stream_tokens(corrid, prompt, args.max_new, None, start=True, end=True):
                ids.extend(toks)
        else:
            ids, _, _, _ = client.generate(corrid, prompt, args.max_new)
        out["prompts"].append({"promptTokens": prompt, "ids": ids})
        print(f"prompt {len(prompt)} tokens -> {len(ids)} ids", flush=True)
    json.dump(out, open(args.c, "w"), indent=1)
    print(f"wrote {args.c}")
    # gRPC channel threads are non-daemon: exit hard once the file is on disk.
    import os
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
