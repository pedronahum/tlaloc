"""Oracle for Inkling-2-Mini's DSpark block drafter (mtp.safetensors) on transformers' target.

Imports torch and transformers on purpose: this is the oracle side of a comparison, not serving
code (the venv of inkling_real_oracle.py; about 57 GB on the device). transformers has no
implementation of the drafter; this one follows llama.cpp's (ggml-org/llama.cpp PR 32218 and
realugbun/llama.cpp PR 3):

- taps: the hidden state entering layer applications 5, 23 and 41 (of 48: the loop layers
  6-17 run three times) and the output of the final norm (48), mixed per drafter layer (rows 0-2
  of softmax(fuse_weight)) and for the Markov head (row 3);
- context: per drafter layer, keys and values of every earlier token from its mixed taps
  (dflare_norm, k_proj_ctx with k_norm_ctx, v_proj_ctx), RoPE (theta 1e6) at its position;
- block: the anchor (the last accepted token: the target's normed embedding) and seven
  copies of mask_embed at positions p .. p + 7, through three dense layers attending the context
  and the block (sliding window 1024 in layers 0 and 2); then norm;
- Markov head (rnn_hidden): state 0, prev = anchor; for slot i = 1..7, g = rnn_proj([state,
  markov_w1[prev], h_i, f_rnn]) (f_rnn: the head's dflare_norm of row 3's mix at position p - 1),
  z = sigmoid(g0), c = tanh(g1), state = c + z (state - c), logits = unembed(h_i +
  hidden_out(tanh(g2))), prev = argmax.

It drafts from every position of a greedy continuation and reports how many of the seven drafts
the target's own next tokens accept, for the RoPE pairing and block masking given (wrong choices
accept almost nothing), and writes the drafts for PjrtInklingTest.

  ~/.local/venvs/inkling/bin/python -I harness/python/inkling_dspark_oracle.py \\
      --model <snapshot> --out build/inkling-dspark-oracle.json
"""

import argparse
import json
import sys
import time

import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

PINNED_TRANSFORMERS = "5.24.0"
PROMPTS = [
    "Name three boroughs of New York City, in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number, with a short docstring.",
]
TAPS = [5, 23, 41, 48]
BLOCK = 8
WINDOW = 1024
EPS = 1e-6


def rms(x, w=None, eps=EPS):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def rope(x, pos, neox, theta=1e6):
    """x [T, heads, d] at positions pos [T]."""
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float64) / d))
    ang = (pos.double()[:, None] * inv[None, :]).float()  # [T, d/2]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    if neox:
        a, b = x[..., : d // 2], x[..., d // 2:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


class Drafter:
    def __init__(self, path, cfg, embed, unembed, dev):
        w = {k: v.to(dev).float() for k, v in load_file(path).items()}
        self.w, self.cfg = w, cfg
        self.embed, self.unembed = embed, unembed  # embed: ids [n] -> the target's normed embeddings [n, H]
        self.alpha = torch.softmax(w["fuse_weight"], -1)  # [4 rows, 4 taps]
        self.nl = cfg["num_hidden_layers"]
        self.nh, self.nkv, self.hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.local = set(cfg["local_layer_ids"])

    def lin(self, name, x):
        return x @ self.w[name].T

    def context(self, taps, l, pos, neox):
        """K, V [T, kv, d] of tokens with taps [T, 4, H] at positions pos, for drafter layer l."""
        p = f"layers.{l}."
        x = rms((self.alpha[l][None, :, None] * taps).sum(1), self.w[p + "dflare_norm.weight"])
        k = rms(self.lin(p + "self_attn.k_proj_ctx.weight", x).view(-1, self.nkv, self.hd), self.w[p + "self_attn.k_norm_ctx.weight"])
        v = self.lin(p + "self_attn.v_proj_ctx.weight", x).view(-1, self.nkv, self.hd)
        return rope(k, pos, neox), v

    def draft(self, taps, anchor, p, neox, causal, n_ctx=None):
        """Seven drafts after the anchor token at position p, the context being taps[:p]."""
        dev = taps.device
        ctx_pos = torch.arange(p, device=dev)
        blk_pos = torch.arange(p, p + BLOCK, device=dev)
        x = torch.cat([self.embed(torch.tensor([anchor], device=dev)).float(), self.w["mask_embed"][None].expand(BLOCK - 1, -1)], 0)
        for l in range(self.nl):
            pre = f"layers.{l}."
            kc, vc = self.context(taps[:p], l, ctx_pos, neox)
            a = rms(x, self.w[pre + "input_layernorm.weight"])
            q = rms(self.lin(pre + "self_attn.q_proj.weight", a).view(BLOCK, self.nh, self.hd), self.w[pre + "self_attn.q_norm.weight"])
            k = rms(self.lin(pre + "self_attn.k_proj.weight", a).view(BLOCK, self.nkv, self.hd), self.w[pre + "self_attn.k_norm.weight"])
            v = self.lin(pre + "self_attn.v_proj.weight", a).view(BLOCK, self.nkv, self.hd)
            q, k = rope(q, blk_pos, neox), rope(k, blk_pos, neox)
            keys, vals = torch.cat([kc, k], 0), torch.cat([vc, v], 0)  # [p + 8, kv, d]
            kpos = torch.cat([ctx_pos, blk_pos])
            g = self.nh // self.nkv
            kk = keys.repeat_interleave(g, 1).transpose(0, 1)  # [nh, n, d]
            vv = vals.repeat_interleave(g, 1).transpose(0, 1)
            s = q.transpose(0, 1) @ kk.transpose(1, 2) / self.hd ** 0.5  # [nh, 8, n]
            ok = torch.ones(BLOCK, kpos.numel(), dtype=torch.bool, device=dev)
            if causal:
                ok &= kpos[None, :] <= blk_pos[:, None]
            if l in self.local:
                ok &= kpos[None, :] > p - 1 - WINDOW  # W positions before the anchor (block-uniform)
            s = s.masked_fill(~ok[None], float("-inf"))
            o = (s.softmax(-1) @ vv).transpose(0, 1).reshape(BLOCK, self.nh * self.hd)
            x = x + self.lin(pre + "self_attn.o_proj.weight", o)
            m = rms(x, self.w[pre + "post_attention_layernorm.weight"])
            x = x + self.lin(pre + "mlp.down_proj.weight", torch.nn.functional.silu(self.lin(pre + "mlp.gate_proj.weight", m)) * self.lin(pre + "mlp.up_proj.weight", m))
        h = rms(x, self.w["norm.weight"])
        f_rnn = rms((self.alpha[3][:, None] * taps[p - 1]).sum(0), self.w["markov_head.dflare_norm.weight"])
        state = torch.zeros(256, device=dev)
        prev = anchor
        out = []
        for i in range(1, BLOCK):
            inp = torch.cat([state, self.w["markov_head.markov_w1.weight"][prev], h[i], f_rnn])
            gg = self.w["markov_head.rnn_proj.weight"] @ inp + self.w["markov_head.rnn_proj.bias"]
            z, c, lat = torch.sigmoid(gg[:256]), torch.tanh(gg[256:512]), torch.tanh(gg[512:])
            state = c + z * (state - c)
            delta = self.w["markov_head.hidden_out.weight"] @ lat + self.w["markov_head.hidden_out.bias"]
            logits = (h[i] + delta) @ self.unembed.T
            prev = int(logits.argmax())
            out.append(prev)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--new", type=int, default=96)
    a = ap.parse_args()
    if transformers.__version__ != PINNED_TRANSFORMERS:
        sys.exit(f"transformers {transformers.__version__}, not the pinned {PINNED_TRANSFORMERS}")
    cfg = json.load(open(f"{a.model}/config.json"))["mtp_config"]
    tok = AutoTokenizer.from_pretrained(a.model)
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager").to("cuda").eval()
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    text = [m for n, m in model.named_modules() if hasattr(m, "layers") and hasattr(m, "norm") and hasattr(m, "final_input")]
    assert len(text) == 1, [type(m).__name__ for m in text]
    text = text[0]
    unembed = model.get_output_embeddings().weight.float()[: json.load(open(f"{a.model}/config.json")).get("text_config", {}).get("unpadded_vocab_size", 200058)]
    drafter = Drafter(f"{a.model}/mtp.safetensors", cfg, text.embed_tokens, unembed, "cuda")

    captured = []
    for layer in text.layers:
        layer.register_forward_pre_hook(lambda mod, args, kw: captured.append((args[0] if args else kw["hidden_states"]).detach()), with_kwargs=True)
    text.norm.register_forward_hook(lambda mod, args, out: captured.append(out.detach()))

    results = []
    variants = [(True, False), (False, False), (True, True), (False, True)]
    for prompt in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = [int(i) for i in ids]
        with torch.no_grad():
            gen = model.generate(torch.tensor([ids], device="cuda"), max_new_tokens=a.new, do_sample=False, use_cache=True)
            seq = [int(t) for t in gen[0]]
            captured.clear()
            model(input_ids=torch.tensor([seq], device="cuda"), use_cache=False)
            assert len(captured) == 49, len(captured)
            taps = torch.stack([captured[i][0].float() for i in TAPS], 1)  # [T, 4, H]
            anchors = list(range(len(ids), len(seq) - BLOCK))
            rep = {"prompt": prompt, "ids": seq, "prompt_len": len(ids)}
            for neox, causal in variants:
                acc, drafts = [], []
                for p in anchors:
                    d = drafter.draft(taps, seq[p], p, neox, causal)
                    n = 0
                    while n < BLOCK - 1 and d[n] == seq[p + 1 + n]:
                        n += 1
                    acc.append(n)
                    drafts.append(d)
                key = f"{'neox' if neox else 'gptj'}_{'causal' if causal else 'bidir'}"
                mean = sum(acc) / len(acc)
                print(f"{key}: mean accepted {mean:.2f} of 7 over {len(acc)} anchors; first draft right {sum(1 for x in acc if x > 0) / len(acc):.2f}", flush=True)
                rep[key] = {"mean_accepted": mean, "accepted": acc, "drafts": drafts, "anchors": anchors}
            results.append(rep)
    with open(a.out, "w") as f:
        json.dump({"transformers": transformers.__version__, "torch": torch.__version__, "taps": TAPS, "results": results}, f)


if __name__ == "__main__":
    main()
