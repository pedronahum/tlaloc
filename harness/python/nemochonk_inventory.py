#!/usr/bin/env python3
"""NemoChonk-Nano (Mistral 5 Nano) checkpoint inventory — Phase 1a ground truth.

Reads the Mistral `params.json` and the `consolidated.safetensors.index.json`,
decodes the `hybrid_layer_pattern` into the physical layer map, cross-checks it
against the tensor names, and prints a structural inventory (layer kinds, per-type
tensor patterns, quantization). Stdlib only; no weights are downloaded.

    python3 harness/python/nemochonk_inventory.py [--dir harness/python/nemochonk]
    python3 harness/python/nemochonk_inventory.py --self-test

The pattern encodes each physical layer as one or two characters:
    M  = GDP (Gated DeltaProduct) attention, no FFN
    ME = GDP attention + latent MoE FFN
    *E = DSA (sparse MQA + indexer) attention + latent MoE FFN
    -  = dense squared-ReLU FFN, no attention
"""
import argparse
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE / "nemochonk"
HF_BASE = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main"
INDEX_NAME = "consolidated.safetensors.index.json"


def load(dirpath: Path):
    params = json.loads((dirpath / "params.json").read_text())
    index_path = dirpath / INDEX_NAME
    if not index_path.is_file():
        # The index is regenerable ground truth (the model is not gated); fetch it
        # rather than committing the ~5 MB file. No weights are downloaded.
        print(f"# fetching {INDEX_NAME} from HF (not cached locally)", file=sys.stderr)
        with urllib.request.urlopen(f"{HF_BASE}/{INDEX_NAME}") as r:
            index_path.write_bytes(r.read())
    index = json.loads(index_path.read_text())
    return params, index["weight_map"]


def decode_pattern(pattern: str):
    """Yield (mixer, ffn) per physical layer. mixer in {GDP, DSA, None}, ffn in {MoE, dense, None}."""
    layers = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "M":
            if i + 1 < len(pattern) and pattern[i + 1] == "E":
                layers.append(("GDP", "MoE")); i += 2
            else:
                layers.append(("GDP", None)); i += 1
        elif c == "*":
            assert i + 1 < len(pattern) and pattern[i + 1] == "E", "a '*' must be followed by 'E'"
            layers.append(("DSA", "MoE")); i += 2
        elif c == "-":
            layers.append((None, "dense")); i += 1
        else:
            raise ValueError(f"unexpected pattern char {c!r} at {i}")
    return layers


def physical_components(weight_map):
    """Map physical layer index -> set of component markers, from tensor names."""
    comp = {}
    for name in weight_map:
        m = re.match(r"layers\.(\d+)\.(.*)", name)
        if not m:
            continue
        layer, rest = int(m.group(1)), m.group(2)
        s = comp.setdefault(layer, set())
        if rest.startswith("attention.q_conv1d"):
            s.add("GDP")
        if rest.startswith("attention.indexer"):
            s.add("DSA")
        if rest.startswith("experts.0."):
            s.add("MoE")
        if rest.startswith("ffn.ffn"):
            s.add("dense")
    return comp


def tensor_patterns(weight_map):
    pat = Counter()
    for name in weight_map:
        pat[re.sub(r"\.\d+\.", ".N.", name)] += 1
    return pat


def inventory(dirpath: Path, verbose=True):
    params, wm = load(dirpath)
    pattern = params["hybrid_layer_pattern"]
    layers = decode_pattern(pattern)
    comp = physical_components(wm)

    # Cross-check: the decoded kind of each physical layer must match its tensors.
    # Physical indices are sparse (the pattern's E-only positions carry no own block).
    phys = sorted(comp)
    mismatches = []
    for layer, (mixer, ffn) in zip(phys, layers):
        have = comp[layer]
        if mixer and mixer not in have:
            mismatches.append((layer, "mixer", mixer, sorted(have)))
        if ffn and ffn not in have:
            mismatches.append((layer, "ffn", ffn, sorted(have)))

    counts = Counter(f"{m or '-'}/{f or '-'}" for m, f in layers)
    summary = {
        "model": "NemoChonk-Nano-95B-A7B-Preview",
        "dim": params["dim"],
        "n_layers_pattern": len(pattern),
        "physical_layers": len(layers),
        "vocab_size": params["vocab_size"],
        "max_position_embeddings": params["max_position_embeddings"],
        "layer_kinds": dict(counts),
        "mixer_counts": dict(Counter(m for m, _ in layers if m)),
        "ffn_counts": dict(Counter(f for _, f in layers if f)),
        "total_tensors": len(wm),
        "ffn_type": params.get("ffn_type"),
        "gdp_num_householder": params.get("gdp", {}).get("num_householder"),
        "dsa_topk": params.get("dsa", {}).get("topk"),
        "moe_num_experts": params.get("moe", {}).get("num_experts"),
        "moe_top_k": params.get("moe", {}).get("num_experts_per_tok"),
        "moe_expert_latent_dim": params.get("moe", {}).get("expert_latent_dim"),
        "wide_residual_streams": params.get("residual", {}).get("wide_residual", {}).get("num_residuals"),
        "experts_fake_quant": params.get("moe", {}).get("experts_fake_quant"),
        "mtp_depth": params.get("mtp", {}).get("depth"),
        "pattern_tensor_mismatches": mismatches,
    }
    if verbose:
        print(json.dumps(summary, indent=2))
        print("\n# tensor name patterns (layer/expert indices collapsed to N):")
        for p, c in sorted(tensor_patterns(wm).items()):
            print(f"{c:6d}  {p}")
    return summary


def self_test(dirpath: Path):
    s = inventory(dirpath, verbose=False)
    assert s["physical_layers"] == 44, s["physical_layers"]
    assert s["mixer_counts"] == {"GDP": 32, "DSA": 8}, s["mixer_counts"]
    assert s["ffn_counts"] == {"MoE": 28, "dense": 4}, s["ffn_counts"]
    assert s["layer_kinds"] == {"GDP/-": 12, "GDP/MoE": 20, "DSA/MoE": 8, "-/dense": 4}, s["layer_kinds"]
    assert s["pattern_tensor_mismatches"] == [], s["pattern_tensor_mismatches"]
    assert s["gdp_num_householder"] == 3
    assert s["dsa_topk"] == 2048
    assert s["moe_num_experts"] == 512 and s["moe_top_k"] == 10
    assert s["moe_expert_latent_dim"] == 768
    assert s["ffn_type"] == "squared_relu"
    assert s["experts_fake_quant"] == "mxfp4"
    assert s["vocab_size"] == 262144
    print("SELF-TEST PASS: 44 physical layers (12 GDP-only, 20 GDP+MoE, 8 DSA+MoE, 4 dense), "
          "pattern matches tensors, key dims confirmed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(args.dir)
    else:
        inventory(args.dir)


if __name__ == "__main__":
    sys.exit(main())