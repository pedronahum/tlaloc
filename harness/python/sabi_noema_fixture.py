#!/usr/bin/env python3
"""Tiny Sabi-Noema-1.5 fixture: a dense qwen3_5 backbone plus the LoopRes R=2 adapter.

sabicap/sabi-noema-1.5 is Qwen3.8-27B (model_type qwen3_5) with a LoopRes recurrent
core: layers [loop_start, loop_end) run twice, and before every superblock of pass 2
(and at the pass exit) a small FP32 router replaces the hidden state with a per-token,
per-head softmax mixture over banked hidden states (prelude output, all pass-1
superblock outputs, current-pass earlier superblock outputs). Pass 2 gets its own KV
and Gated DeltaNet state slots (A_FULL). The shipped adapter has lora_rank=0, so both
passes run the stock layer weights; the adapter holds only the 23 router tensors.

transformers has no LoopRes class, so this oracle drives transformers' own
Qwen3_5TextModel layers through the schedule published in the checkpoint's
vllm-loopres plugin (model.py + loopres_router.py), with one DynamicCache per pass:

    prelude  layers [0, loop_start)          base cache
    pass 1   superblocks of 4 layers         pass-1 cache, stock weights
    pass 2   route -> superblock -> bank     pass-2 cache, stock weights
    exit     route at site num_superblocks
    coda     layers [loop_end, num_layers)   base cache, then final norm + lm_head

The router math is a direct port of ServingLoopResRouter (FP32 reference path):
Gemma-style (1+w) RMSNorm key/query scales, pseudo-query + SiLU low-rank token query,
logits = q.(norm_key + k_loop) / sqrt(d_h) + rel_bias, softmax over source slots,
convex combination of the raw banked states. Adapter tensors are saved BF16 (as in
the real repo) and upcast to FP32 on load, exactly as the plugin does.

Float32, CPU, eager attention. A sanity check asserts the layer driver equals a plain
transformers forward before the R=2 oracle is written.

`Router` and `LoopResSchedule` are dimension-agnostic and reused by
sabi_noema_real_oracle.py on the released checkpoint.

Run in ~/.local/venvs/vllm with the qwen4-overlay PYTHONPATH (transformers >= 5.26):
    PYTHONPATH=~/.local/venvs/qwen4-overlay ~/.local/venvs/vllm/bin/python \
        harness/python/sabi_noema_fixture.py \
        [ir/src/jvmTest/resources/io/tlaloc/ir/inference/tiny_sabi_noema]
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

HIDDEN = 32
LAYERS = 16
LOOP_START = 4
LOOP_END = 12
SB_SIZE = 4
NUM_SB = (LOOP_END - LOOP_START) // SB_SIZE  # 2
VOCAB = 64
ROUTER_HEADS = 8
QUERY_RANK = 8
MAX_LOOPS = 3
NUM_LOOPS = 2
WINDOW = 2
EPS = 1e-6
MAX_NEW = 12
PROMPTS = [[1, 5, 9, 2, 33, 7], [3, 17, 4, 42, 8]]

TEXT_CONFIG = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "bos_token_id": None,
    "eos_token_id": None,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": HIDDEN,
    "initializer_range": 0.02,
    "intermediate_size": 64,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * (LAYERS // 4),
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 4,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 128,
    "model_type": "qwen3_5_text",
    "num_attention_heads": 2,
    "num_hidden_layers": LAYERS,
    "num_key_value_heads": 1,
    "output_gate_type": "swish",
    "pad_token_id": None,
    "rms_norm_eps": EPS,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [1, 1, 0],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "rope_type": "default",
    },
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": VOCAB,
}

ADAPTER_CONFIG = {
    "loop_start": LOOP_START,
    "loop_end": LOOP_END,
    "state_policy": "A_FULL",
    "num_loops": NUM_LOOPS,
    "max_loops": MAX_LOOPS,
    "lora_rank": 0,
    "gate_lora_rank": 0,
    "lora_alpha": 0.0,
    "lora_dropout": 0.0,
    "lora_targets": [
        "in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b",
        "q_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "k_proj", "v_proj",
    ],
    "mixer_type": "loopres",
    "mixer_bottleneck": 1024,
    "use_parcae_anchor": True,
    "anchor_init": 0.0,
    "pass_gate_init": 0.1,
    "loopres_granularity": "superblock",
    "loopres_window": WINDOW,
    "loopres_include_prelude": True,
    "loopres_query_rank": QUERY_RANK,
    "loopres_exit_attn": True,
    "loopres_seq_prior": 2.5,
    "loopres_num_heads": ROUTER_HEADS,
    "per_pass_lora": False,
    "coda_lora_rank": 0,
    "coda_lora_alpha": None,
    "unfreeze_core": False,
    "unfreeze_coda": False,
    "attn_implementation": "sdpa",
    "kv_policy": "a_full",
    "lpt_local_window": 256,
    "index_cache_k": 512,
    "index_cache_sink": 4,
    "index_cache_local": 128,
    "xkv_rank": 64,
}


class TinySabi(torch.nn.Module):
    """Weight layout of sabicap/sabi-noema-1.5: model.language_model.* + lm_head."""

    def __init__(self, text_config: Qwen3_5TextConfig):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.language_model = q35.Qwen3_5TextModel(text_config)
        self.lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False)


def static_sources(pass_idx: int, site_idx: int, num_sb: int, window: int,
                   include_prelude: bool = True):
    """Port of ServingLoopResRouter._compute_static_sources (superblock granularity)."""
    keys, kids, rids = [], [], []
    if include_prelude:
        keys.append("pre"); kids.append(0); rids.append(0)
    r_start = 1 if window == 0 else max(1, pass_idx - window)
    for r_prev in range(r_start, pass_idx):
        lag = pass_idx - r_prev
        for s_prev in range(num_sb):
            keys.append((r_prev, s_prev))
            kids.append(1 + (r_prev - 1) * num_sb + s_prev)
            rids.append(1 + lag * num_sb + s_prev)
    if site_idx > 0:
        s_upper = num_sb if site_idx >= num_sb else site_idx
        for s_cur in range(s_upper):
            keys.append((pass_idx, s_cur))
            kids.append(1 + (pass_idx - 1) * num_sb + s_cur)
            rids.append(1 + s_cur)
    return keys, kids, rids


class Router:
    """FP32 port of ServingLoopResRouter's PyTorch reference path.

    All math in FP32 regardless of the backbone dtype; the mixture is returned in
    the banked dtype, as the plugin does (`.to(h_curr.dtype)`).
    """

    def __init__(self, adapter: dict, hidden: int, heads: int, num_sb: int,
                 max_loops: int, window: int, eps: float, query_rank: int,
                 include_prelude: bool = True, exit_attn: bool = True):
        g = lambda k: adapter[k].float()
        self.hidden = hidden
        self.heads = heads
        self.num_sb = num_sb
        self.window = window
        self.include_prelude = include_prelude
        self.eps = eps
        self.head_dim = hidden // heads
        self.scale = self.head_dim ** -0.5
        self.num_sites = num_sb + (1 if exit_attn else 0)
        self.norm_key = 1.0 + g("loopres.norm_key.weight")
        self.norm_query = 1.0 + g("loopres.norm_query.weight") if query_rank > 0 else None
        self.k_loop = g("loopres.k_loop")
        self.w_pseudo = g("loopres.w_pseudo")
        self.rel_bias = g("loopres.rel_bias")  # [sites, heads, rel_slots]
        self.query_rank = query_rank
        self.A_q = [g(f"loopres.A_q.{s}") for s in range(self.num_sites)] if query_rank > 0 else None
        self.B_q = [g(f"loopres.B_q.{s}") for s in range(self.num_sites)] if query_rank > 0 else None

    def to(self, device):
        for name in ("norm_key", "norm_query", "k_loop", "w_pseudo", "rel_bias"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.to(device))
        if self.A_q is not None:
            self.A_q = [t.to(device) for t in self.A_q]
            self.B_q = [t.to(device) for t in self.B_q]
        return self

    def key_norm(self, v: torch.Tensor) -> torch.Tensor:
        v_f = v.float()
        var = v_f.pow(2).mean(dim=-1, keepdim=True)
        return v_f * torch.rsqrt(var + self.eps) * self.norm_key

    def route(self, bank, norm_bank, pass_idx: int, site_idx: int):
        keys, kids, rids = static_sources(pass_idx, site_idx, self.num_sb, self.window,
                                          self.include_prelude)
        h_curr = bank[keys[-1]]
        B, T, D = h_curr.shape
        p_idx = min(pass_idx - 2, self.w_pseudo.shape[0] - 1)
        q = self.w_pseudo[p_idx, site_idx].unsqueeze(0)
        hc_f = h_curr.float()
        if self.query_rank > 0:
            var = hc_f.pow(2).mean(dim=-1, keepdim=True)
            hc = hc_f * torch.rsqrt(var + self.eps) * self.norm_query
            q = q + F.linear(F.silu(F.linear(hc, self.A_q[site_idx])), self.B_q[site_idx])
        else:
            q = q.expand(B, T, D)
        q_h = q.view(B, T, self.heads, self.head_dim)
        k_g = self.k_loop[kids].view(len(kids), self.heads, self.head_dim)
        b_g = self.rel_bias[site_idx][:, rids]  # [H, K]
        logits = []
        for j, k in enumerate(keys):
            k_h = norm_bank[k].view(B, T, self.heads, self.head_dim) + k_g[j]
            logits.append((q_h * k_h).sum(dim=-1) * self.scale)
        logits = torch.stack(logits, dim=-1) + b_g.unsqueeze(0).unsqueeze(0)
        alpha = F.softmax(logits, dim=-1)
        acc = torch.zeros(B, T, D, dtype=torch.float32, device=h_curr.device)
        for j, k in enumerate(keys):
            a = alpha[..., j].unsqueeze(-1).expand(B, T, self.heads, self.head_dim).reshape(B, T, D)
            acc = acc + a * bank[k].float()
        return acc.to(h_curr.dtype), alpha


class LoopResSchedule:
    """Drives transformers Qwen3_5TextModel layers through the LoopRes schedule.

    One DynamicCache per pass (A_FULL): prelude+coda share the base cache, pass 1
    and each later pass get their own. `lm` is the text model, `head` the LM head.
    """

    def __init__(self, lm, head, router: Router, config, loop_start: int,
                 loop_end: int, num_loops: int, sb_size: int = 4):
        self.lm = lm
        self.head = head
        self.router = router
        self.config = config
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.num_loops = num_loops
        self.sb_size = sb_size
        self.num_sb = (loop_end - loop_start) // sb_size
        self.num_layers = config.num_hidden_layers
        self.reset()

    def reset(self):
        cfg = self.config
        self.cache_base = q35.DynamicCache(config=cfg)
        self.cache_pass = [q35.DynamicCache(config=cfg) for _ in range(self.num_loops)]
        self.offset = 0
        self.probes = {}

    def _masks(self, embeds, cache, position_ids):
        kw = dict(config=self.config, inputs_embeds=embeds, attention_mask=None,
                  cache=cache, position_ids=position_ids)
        return {"full_attention": create_causal_mask(**kw),
                "linear_attention": create_recurrent_attention_mask(**kw)}

    def _run_layers(self, indices, h, cache, pe, masks, position_ids, cache_position):
        for i in indices:
            h = self.lm.layers[i](
                h, position_embeddings=pe,
                attention_mask=masks[self.config.layer_types[i]],
                position_ids=position_ids, cache=cache, use_cache=True,
                cache_position=cache_position,
            )
        return h

    @torch.no_grad()
    def step(self, tokens, probe: bool = False):
        ids = tokens if isinstance(tokens, torch.Tensor) else torch.tensor([tokens], dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        ids = ids.to(self.lm.embed_tokens.weight.device)
        B, T = ids.shape
        embeds = self.lm.embed_tokens(ids)
        pos = torch.arange(self.offset, self.offset + T, device=ids.device)
        position_ids = pos.view(1, 1, -1).expand(4, B, -1)
        text_pos = position_ids[0]
        cache_position = pos.clone()
        pe = self.lm.rotary_emb(embeds, position_ids[1:])
        masks_base = self._masks(embeds, self.cache_base, text_pos)
        masks_pass = [self._masks(embeds, c, text_pos) for c in self.cache_pass]

        h = self._run_layers(range(0, self.loop_start), embeds, self.cache_base, pe,
                             masks_base, text_pos, cache_position)
        bank = {"pre": h}
        norm_bank = {"pre": self.router.key_norm(h)} if self.router is not None else {}

        def run_pass(r, h_in, routed):
            for s in range(self.num_sb):
                if routed:
                    h_in, _ = self.router.route(bank, norm_bank, r, s)
                base = self.loop_start + self.sb_size * s
                h_in = self._run_layers(range(base, base + self.sb_size), h_in,
                                        self.cache_pass[r - 1], pe, masks_pass[r - 1],
                                        text_pos, cache_position)
                bank[(r, s)] = h_in
                if self.router is not None:
                    norm_bank[(r, s)] = self.router.key_norm(h_in)
            return h_in

        h1 = run_pass(1, h, routed=False)
        h_core = h1
        alpha = None
        for r in range(2, self.num_loops + 1):
            run_pass(r, None, routed=True)
            h_core, alpha = self.router.route(bank, norm_bank, r, self.num_sb)

        h = self._run_layers(range(self.loop_end, self.num_layers), h_core, self.cache_base,
                             pe, masks_base, text_pos, cache_position)
        h = self.lm.norm(h)
        logits = self.head(h)
        self.offset += T
        if probe and self.router is not None:
            last = lambda t: t[0, -1, :8].float().tolist()
            self.probes = {
                "hPre": last(bank["pre"]),
                "bank10": last(bank[(1, 0)]),
                "bank11": last(bank[(1, self.num_sb - 1)]),
                "bank20": last(bank[(2, 0)]),
                "exitAlpha": alpha[0, -1].float().tolist(),
                "hCore": last(h_core),
                "hFinal": last(h),
            }
        return logits

    @torch.no_grad()
    def stock_step(self, tokens, cache):
        """R=1 bypass: plain sequential forward, for the wiring sanity check."""
        ids = torch.tensor([tokens], dtype=torch.long, device=self.lm.embed_tokens.weight.device)
        T = ids.shape[1]
        embeds = self.lm.embed_tokens(ids)
        pos = torch.arange(cache.get_seq_length(), cache.get_seq_length() + T, device=ids.device)
        position_ids = pos.view(1, 1, -1).expand(4, 1, -1)
        text_pos = position_ids[0]
        pe = self.lm.rotary_emb(embeds, position_ids[1:])
        masks = self._masks(embeds, cache, text_pos)
        h = self._run_layers(range(self.num_layers), embeds, cache, pe, masks, text_pos, pos.clone())
        return self.head(self.lm.norm(h))


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "ir/src/jvmTest/resources/io/tlaloc/ir/inference/tiny_sabi_noema")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261217)
    torch.set_num_threads(4)

    text_config = Qwen3_5TextConfig(**TEXT_CONFIG)
    text_config._attn_implementation = "eager"
    model = TinySabi(text_config).float().eval()

    # Router adapter: random FP32, saved BF16 exactly like the real repo.
    torch.manual_seed(7)
    sites = NUM_SB + 1
    key_ids = 1 + MAX_LOOPS * NUM_SB
    adapter = {
        "loopres.norm_key.weight": torch.randn(HIDDEN) * 0.02,
        "loopres.norm_query.weight": torch.randn(HIDDEN) * 0.02,
        "loopres.k_loop": torch.randn(key_ids, HIDDEN) * 0.05,
        "loopres.w_pseudo": torch.randn(MAX_LOOPS - 1, sites, HIDDEN) * 0.05,
        "loopres.rel_bias": torch.randn(sites, ROUTER_HEADS, key_ids) * 0.5,
    }
    for s in range(sites):
        adapter[f"loopres.A_q.{s}"] = torch.randn(QUERY_RANK, HIDDEN) * 0.02
        adapter[f"loopres.B_q.{s}"] = torch.randn(HIDDEN, QUERY_RANK) * 0.02
    adapter_bf16 = {k: v.to(torch.bfloat16) for k, v in adapter.items()}

    save_file(model.state_dict(), str(out / "model.safetensors"))
    (out / "loopres_adapter").mkdir(exist_ok=True)
    save_file(adapter_bf16, str(out / "loopres_adapter" / "adapter.safetensors"))
    (out / "loopres_adapter" / "adapter_config.json").write_text(json.dumps(ADAPTER_CONFIG, indent=2) + "\n")

    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "dtype": "float32",
        "image_token_id": 62,
        "model_type": "qwen3_5",
        "text_config": TEXT_CONFIG,
        "tie_word_embeddings": False,
        "transformers_version": "5.27.0",
        "video_token_id": 63,
        "vision_config": {
            "depth": 1, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 16,
            "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 16,
            "model_type": "qwen3_5_vision", "num_heads": 2, "num_position_embeddings": 16,
            "out_hidden_size": HIDDEN, "patch_size": 2, "spatial_merge_size": 1,
            "temporal_patch_size": 1,
        },
        "vision_end_token_id": 60,
        "vision_start_token_id": 61,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "generation_config.json").write_text(json.dumps({
        "bos_token_id": None, "do_sample": False, "eos_token_id": None,
        "pad_token_id": None, "transformers_version": "5.27.0",
    }, indent=2) + "\n")

    # Sanity: driving the layers directly (masks, positions, cache) must equal a
    # plain transformers forward, so any R=2 diff is the schedule, not the wiring.
    router = Router(load_file(str(out / "loopres_adapter" / "adapter.safetensors")),
                    HIDDEN, ROUTER_HEADS, NUM_SB, MAX_LOOPS, WINDOW, EPS, QUERY_RANK)
    sched = LoopResSchedule(model.model.language_model, model.lm_head, router, text_config,
                            LOOP_START, LOOP_END, NUM_LOOPS)
    stock_cache = q35.DynamicCache(config=text_config)
    tokens = PROMPTS[0]
    lg_stock = sched.stock_step(tokens, stock_cache)
    stock_cache = q35.DynamicCache(config=text_config)
    ids = torch.tensor([tokens], dtype=torch.long)
    embeds = sched.lm.embed_tokens(ids)
    pos = torch.arange(len(tokens))
    position_ids = pos.view(1, 1, -1).expand(4, 1, -1)
    pe = sched.lm.rotary_emb(embeds, position_ids[1:])
    masks = sched._masks(embeds, stock_cache, position_ids[0])
    h = sched._run_layers(range(LAYERS), embeds, stock_cache, pe, masks, position_ids[0], pos.clone())
    lg_driver = model.lm_head(sched.lm.norm(h))
    diff = (lg_driver - lg_stock).abs().max().item()
    assert diff == 0.0, f"layer driver wiring differs from stock forward: {diff}"
    print(f"wiring check: driver == stock forward (max diff {diff})")

    prompts_out = []
    for pi, prompt in enumerate(PROMPTS):
        sched.reset()
        logits = sched.step(prompt, probe=(pi == 0))
        generated = []
        step_logits = [logits[0, -1].float().tolist()]
        nxt = int(logits[0, -1].argmax())
        for _ in range(MAX_NEW):
            generated.append(nxt)
            lg = sched.step([nxt])
            step_logits.append(lg[0, -1].float().tolist())
            nxt = int(lg[0, -1].argmax())
        entry = {
            "promptTokens": prompt,
            "generatedTokens": generated,
            "logits": step_logits,
        }
        if pi == 0:
            entry["probes"] = sched.probes
        prompts_out.append(entry)
        print(f"prompt {pi}: {prompt} -> {generated}")

    greedy = {
        "oracle": "transformers Qwen3_5TextModel layers driven through the LoopRes R=2 schedule "
                  "(vllm-loopres model.py + loopres_router.py port), float32, CPU, eager, greedy; "
                  "adapter BF16 upcast to FP32; per-pass DynamicCache (A_FULL)",
        "maxNew": MAX_NEW,
        "loopres": {"loopStart": LOOP_START, "loopEnd": LOOP_END, "numLoops": NUM_LOOPS,
                    "numSuperblocks": NUM_SB, "routerHeads": ROUTER_HEADS, "queryRank": QUERY_RANK},
        "prompts": prompts_out,
    }
    (out / "greedy.json").write_text(json.dumps(greedy, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
