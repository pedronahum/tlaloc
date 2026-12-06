#!/usr/bin/env python3
"""Sweep the DFlash2 tap reduction against the real drafter, offline, on the target's
dumped widened streams (Qwen4TapProbeTest). For each candidate reduction of the widened
gated-residual streams at the tap layers, build the drafter's fc input, run the drafter
forward (a numpy port of the certified DraftReference), and compare its unary drafts
(top-1 per mask row) to the target's greedy continuation. The reduction whose drafts
match is the one SGLang captures.

  qwen4_tap_sweep.py <taps-dir> <drafter-safetensors> <fp8-ckpt-dir> <greedy.json>

The head/embed come from the FP8 checkpoint (bf16 there). greedy.json holds the target's
greedy {"promptTokens":[...], "generatedTokens":[...]}.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

HIDDEN = 2048
HEADS = 16
KV = 2
HD = 128
TAPS = 2
GROUP = HIDDEN // 16
MASK = 248077
THETA = 1e7
WINDOW = 2048
DRAFT_LAYERS = 5
TARGET_LAYERS = [19, 23, 27, 31, 35]


def load_bf16_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, m in h.items():
            if name == "__metadata__" or m["dtype"] not in ("BF16", "F32"):
                continue
            s, e = m["data_offsets"]
            f.seek(base + s)
            raw = f.read(e - s)
            if m["dtype"] == "BF16":
                a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                a = np.frombuffer(raw, dtype=np.float32)
            out[name] = a.reshape(m["shape"]).astype(np.float64)
        return out


def load_indexed(target_dir, name):
    idx = json.loads((target_dir / "model.safetensors.index.json").read_text())["weight_map"]
    f = target_dir / idx[name]
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
        base = 8 + n
        m = h[name]
        s, e = m["data_offsets"]
        fh.seek(base + s)
        raw = fh.read(e - s)
        if m["dtype"] == "BF16":
            return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(m["shape"]).astype(np.float64)
        return np.frombuffer(raw, dtype=np.float32).reshape(m["shape"]).astype(np.float64)


def rms(x, gain, plus_one=False):
    g = gain + 1.0 if plus_one else gain
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * g


def proj(x, w):
    return x @ w.T


def rope(x, pos):
    half = x.shape[-1] // 2
    i = np.arange(x.shape[-1])
    a = pos / THETA ** (2.0 * (i % half) / x.shape[-1])
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return x * np.cos(a) + rot * np.sin(a)


def split_heads(v, count):
    return np.stack([v[..., i * HD:(i + 1) * HD] for i in range(count)], -2)  # [..., count, HD]


def convolve(x, base, delta, side):
    rows = x.shape[0]
    out = np.zeros((rows, HIDDEN))
    for row in range(rows):
        for tap in range(TAPS):
            if row < tap:
                continue
            coef = base[(side * TAPS + tap) * HIDDEN:(side * TAPS + tap + 1) * HIDDEN] \
                + np.repeat(delta[row, side * TAPS + tap], GROUP)
            out[row] += coef * x[row - tap]
    return out


def main():
    taps_dir = Path(sys.argv[1])
    drafter = load_bf16_safetensors(sys.argv[2])
    fp8_dir = Path(sys.argv[3])
    greedy = json.loads(Path(sys.argv[4]).read_text())
    want = greedy["generatedTokens"]
    n = len(greedy["promptTokens"])
    anchor = want[0]
    k = 7
    # taps.npz: layer_{i} = the widened output of layer i, [tokens, hc*hidden].
    z = np.load(taps_dir / "taps.npz")
    hc = 4
    enter, after = {}, {}
    for l in TARGET_LAYERS:
        after[l] = z[f"layer_{l}"].reshape(-1, hc, HIDDEN).astype(np.float64)
        if f"layer_{l-1}" in z:
            enter[l] = z[f"layer_{l-1}"].reshape(-1, hc, HIDDEN).astype(np.float64)
        else:
            enter[l] = after[l]  # predecessor not captured; entering reductions approximate
    table = load_indexed(fp8_dir, "model.language_model.embed_tokens.weight")
    head = load_indexed(fp8_dir, "lm_head.weight")

    def unary_drafts(features):
        cat = np.concatenate([features[l] for l in TARGET_LAYERS], -1)
        fc = rms(proj(cat, drafter["fc.weight"]), drafter["hidden_norm.weight"])
        tokens = [anchor] + [MASK] * k
        h = np.stack([table[t] for t in tokens])
        positions = [n + i for i in range(k + 1)]
        for l in range(DRAFT_LAYERS):
            p = f"layers.{l}."
            nope = l == DRAFT_LAYERS - 1
            window = 16384 if nope else WINDOW
            x = rms(h, drafter[p + "input_layernorm.weight"], plus_one=True)
            dA = proj(x, drafter[p + "attention_conv.kernel_projection.weight"]).reshape(k + 1, 2 * TAPS, HIDDEN // GROUP)
            baseA = drafter[p + "attention_conv.base_kernel"]
            xc = convolve(x, baseA, dA, 0)
            cq = split_heads(rms(proj(fc, drafter[p + "self_attn.k_proj.weight"]), drafter[p + "self_attn.k_norm.weight"], True), KV)
            cq = np.stack([rope(cq[t], t) for t in range(n)]) if not nope else cq
            cv = split_heads(proj(fc, drafter[p + "self_attn.v_proj.weight"]), KV)
            xq = split_heads(rms(proj(xc, drafter[p + "self_attn.k_proj.weight"]), drafter[p + "self_attn.k_norm.weight"], True), KV)
            xq = np.stack([rope(xq[r], positions[r]) for r in range(k + 1)]) if not nope else xq
            xv = split_heads(proj(xc, drafter[p + "self_attn.v_proj.weight"]), KV)
            K = np.concatenate([cq, xq], 0)  # [n+k+1, KV, HD]
            V = np.concatenate([cv, xv], 0)
            q = split_heads(rms(proj(xc, drafter[p + "self_attn.q_proj.weight"]), drafter[p + "self_attn.q_norm.weight"], True), HEADS)
            q = np.stack([rope(q[r], positions[r]) for r in range(k + 1)]) if not nope else q
            att = np.zeros((k + 1, HIDDEN))
            for r in range(k + 1):
                end = n + r + 1
                frm = max(0, end - window)
                flat = np.zeros(HIDDEN)
                for hi in range(HEADS):
                    kh = hi // (HEADS // KV)
                    scores = (K[frm:end, kh] @ q[r, hi]) / np.sqrt(HD)
                    a = np.exp(scores - scores.max())
                    a /= a.sum()
                    flat[hi * HD:(hi + 1) * HD] = a @ V[frm:end, kh]
                att[r] = proj(flat, drafter[p + "self_attn.o_proj.weight"])
            hA = convolve(att, baseA, dA, 1) + h
            y = rms(hA, drafter[p + "post_attention_layernorm.weight"], plus_one=True)
            dM = proj(y, drafter[p + "mlp_conv.kernel_projection.weight"]).reshape(k + 1, 2 * TAPS, HIDDEN // GROUP)
            baseM = drafter[p + "mlp_conv.base_kernel"]
            m = convolve(y, baseM, dM, 0)
            g = proj(m, drafter[p + "mlp.gate_proj.weight"])
            u = proj(m, drafter[p + "mlp.up_proj.weight"])
            out = proj(g / (1 + np.exp(-g)) * u, drafter[p + "mlp.down_proj.weight"])
            h = convolve(out, baseM, dM, 1) + hA
        rows = rms(h[1:], drafter["norm.weight"])
        logits = proj(rows, head)
        return np.argmax(logits, -1).tolist()

    reductions = {
        "mean_after": lambda l: after[l].mean(1),
        "mean_enter": lambda l: enter[l].mean(1),
        "sum_after": lambda l: after[l].sum(1),
        "stream0_after": lambda l: after[l][:, 0],
        "stream0_enter": lambda l: enter[l][:, 0],
        "stream3_after": lambda l: after[l][:, 3],
    }
    print("target greedy:", want[:k + 1])
    for name, red in reductions.items():
        feats = {l: red(l) for l in TARGET_LAYERS}
        drafts = unary_drafts(feats)
        match = sum(1 for a, b in zip(drafts, want[1:k + 1]) if a == b)
        print(f"{name:16s} match={match}/{k} drafts={drafts}")


if __name__ == "__main__":
    main()
