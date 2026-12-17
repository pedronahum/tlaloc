#!/usr/bin/env python3
"""Generate docs/MODELS.md — the mia-ai.net-style model showcase.

Reads the per-model capture stats (build/showcase/<key>-stats.json, written by
triton/showcase_capture.sh) and emits model cards in Mia's design language:
pearl-ivory ground, champagne-gold accents, serif display headlines with italic
accents, pill chips, big-number stat tiles — each card carrying its model's
real "where all the kernels go" screenshot and measured kernel stats.

Every number carries its unit and a plain-language caption (what it measures,
at what concurrency / prompt size); all type scales with the viewport via
clamp(), and the stat tiles reflow from 2x2 to one column on narrow screens.

  ~/.local/venvs/vllm/bin/python harness/python/showcase_page.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATS = ROOT / "build" / "showcase"

# key, name, chips, decode (value, caption), peak (value, caption),
# prefill (value, caption) or None to take the capture's 512-token prefill,
# evidence link, evidence label, note
MODELS = [
    ("qwen4", "Qwen4-35B-A3B", ["NVFP4 MoE", "DFlash2 draft", "40 hybrid layers", "256K context"],
     ("84–104", "one stream, prose to code"), ("347", "16 streams at once"), ("6,623", "4K-token prompt"),
     "QWEN4_PERFORMANCE.md", "Performance status",
     "Beats TensorFold's published DGX Spark numbers at every concurrency and context length. GSM8K &amp; MATH-500 10/10, needle-in-haystack 15/15 at 250K."),
    ("sabi", "Sabi-Noema-1.5", ["LoopRes R=2", "int8 linears", "27B hybrid", "32K context"],
     ("5.2", "one stream, int8 weights"), ("12.5", "4 streams at once"), None,
     "https://github.com/pedronahum/tlaloc/blob/main/docs/work-log/sabi-noema-progress.md", "Work-log",
     "Qwen3.8-27B's backbone with a recurrent core: layers 16–47 run twice, an FP32 router mixes the banked hidden states, pass 2 keeps its own KV and state pools. NVFP4 linears reach 7.0 tok/s at the bandwidth ceiling; gate 47/48 oracle tokens."),
    ("ripple", "Ripple-65B Preview", ["NVFP4 MLP", "DFlash2 draft", "FP8 KV", "131K context"],
     ("7.2", "one stream, with drafts"), ("4", "streams at 131K context"), None,
     "https://github.com/pedronahum/tlaloc/blob/main/docs/work-log/ripple-plan.md", "Recipe",
     "Sliding windows, value residual, sandwich norms — and a DFlash2 draft. GSM8K 5-shot 0.923 against vLLM's 0.916; a code word found across 102,530 tokens."),
    ("twil", "TwIL-8B", ["Granite", "bf16 / NVFP4", "FP8 attn+KV", "131K context"],
     ("12.2 / 27.8", "one stream, bf16 / NVFP4"), ("8", "streams at 131K context"), None,
     "case-studies/brooklyn-eats.md", "Case study",
     "webAI's reasoning model, served through the Kotlin endpoint — and fine-tuned by Tlaloc: the Brooklyn-eats agent beats its teacher. MATH-500 0.91 bf16 / 0.90 NVFP4 (vLLM 0.92)."),
    ("muse", "Muse Glimmer 30B", ["bf16 / int8", "39 sliding layers", "windowed KV rings", "32K context"],
     ("4.1 / 7.1", "one stream, bf16 / int8"), ("4", "sequences at 32K context"), None,
     "CAPABILITIES.md", "Capabilities",
     "Meta's multimodal model, text decoder: soft-capping, layers without RoPE, windowed KV rings cut 4×32K pool memory from 13.3 to 4.1 GiB. 32/32 greedy ids equal transformers."),
    ("qwen38", "Qwen3.8-27B", ["bf16 dense hybrid", "48 GDN + 16 attn", "fixed state / seq", "32K context"],
     (None, "one stream, bf16 weights"), ("4", "requests at 32K, batched"), None,
     "SERVING_ARCHITECTURE.md", "Serving architecture",
     "The dense qwen3_5 backbone: 155 MB of state per sequence at any context, against 128 KiB per token of KV for its 16 attention layers. NVFP4 + MTP(3 drafts) decodes at 20.4 tok/s, ~2.4 tokens accepted per verify."),
    ("inkling", "Inkling-2-Mini", ["26.4B MoE", "layers 6–17 looped 3×", "NVFP4 / MXFP8", "no RoPE"],
     ("19.7", "one stream, FP8 experts"), ("4", "conversations, own slots"), None,
     "examples/inkling-chat.md", "Example",
     "Thinking Machines' model: attention residuals, looped layers, FP8 experts on the device. 24/24 greedy ids equal transformers 5.24; served behind the Kotlin endpoint."),
    ("qwen3", "Qwen3-0.6B", ["bf16", "28 layers", "MTP sibling", "the fast lane"],
     ("93", "one stream"), ("batched", "ids equal transformers"), ("25", "ms for a 128-token prompt"),
     "GETTING_STARTED.md", "Getting started",
     "The quickstart model: ids equal transformers alone and batched; its Qwen3.5-0.8B sibling runs 3 MTP drafts with chained verify steps."),
    ("tinyllama", "TinyLlama-1.1B", ["bf16", "22 layers", "trained on device", "Zephyr chat"],
     ("46", "one stream"), ("batched", "6/6 ids equal transformers"), None,
     "examples/gpu-training.md", "GPU training",
     "Trained end to end on the GB10 — a compiled AdamW step at about 0.1 s — and served at 46 tokens/s; 6/6 ids equal transformers driven directly and through vLLM."),
]

CSS = """
<style>
.tl-showcase { --bg:#f8f4ef; --bg2:#f1e9df; --surface:#fffdfa; --surface2:#faf6f0;
  --line:rgba(92,70,42,.12); --line2:rgba(92,70,42,.22); --text:#1d1a17; --muted:#62584e; --dim:#95897c;
  --gold:#a4804c; --gold-deep:#7a5a2e; --gold-light:#e8d3a6; --live:#2f8a57;
  --serif:"Instrument Serif","Iowan Old Style","Palatino Linotype",Georgia,serif;
  --sans:"Geist",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --mono:"Geist Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  background:var(--bg); color:var(--text); font-family:var(--sans);
  margin:-1.2rem -0.8rem 0; padding:clamp(1.2rem,3vw,2.4rem) clamp(0.9rem,2.5vw,1.6rem) 2rem; border-radius:12px; }
.tl-showcase * { box-sizing:border-box; min-width:0; }
.tl-showcase .eyebrow { display:inline-flex; align-items:center; gap:12px; margin:0 0 10px;
  font:500 clamp(10px,1.3vw,11.5px)/1.6 var(--sans); letter-spacing:.3em; text-transform:uppercase; color:var(--gold-deep); }
.tl-showcase h1.tl-title { font-family:var(--serif); font-weight:400; font-size:clamp(2rem,5.2vw,3.6rem);
  line-height:1.05; margin:.2rem 0 1rem; color:var(--text); overflow-wrap:break-word; }
.tl-showcase h1.tl-title em { font-style:italic; color:var(--gold-deep); }
.tl-showcase .tl-lede { max-width:64ch; color:var(--muted); font-size:clamp(.92rem,1.8vw,1.05rem); line-height:1.65; margin:0 0 1.4rem; }
.tl-showcase .tl-aggregate { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:clamp(14px,3vw,44px);
  padding:18px 0 4px; border-top:1px solid var(--line2); margin-top:18px; }
.tl-showcase .tl-aggregate div { display:flex; flex-direction:column; gap:2px; }
.tl-showcase .tl-aggregate b { font-family:var(--serif); font-size:clamp(1.5rem,3.4vw,2rem); font-weight:400; color:var(--text); }
.tl-showcase .tl-aggregate span { font:400 clamp(10px,1.4vw,12px)/1.4 var(--mono); color:var(--dim); }
.tl-showcase .tl-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(100%,360px),1fr)); gap:clamp(14px,2.4vw,22px); margin-top:26px; }
.tl-showcase .tl-card { position:relative; isolation:isolate; border-radius:18px; padding:clamp(14px,2.2vw,20px);
  background:radial-gradient(60% 70% at 85% 0%, rgba(209,173,110,.07), transparent 60%), linear-gradient(180deg,#fffefb,#fdf9f3);
  box-shadow:0 10px 30px rgba(92,70,42,.08), inset 0 0 0 1px var(--line);
  display:flex; flex-direction:column; gap:12px; transition:box-shadow .4s, transform .5s; }
.tl-showcase .tl-card:hover { box-shadow:0 16px 44px rgba(92,70,42,.14), inset 0 0 0 1px var(--line2); transform:translateY(-2px); }
.tl-showcase .tl-name { font-family:var(--serif); font-size:clamp(1.3rem,2.8vw,1.6rem); font-weight:400; margin:0; color:var(--text); overflow-wrap:break-word; }
.tl-showcase .tl-chips { display:flex; flex-wrap:wrap; gap:6px; }
.tl-showcase .tl-chip { display:inline-flex; align-items:center; padding:4px 10px; border-radius:999px;
  background:var(--surface2); box-shadow:inset 0 0 0 1px var(--line); font:400 clamp(10px,1.5vw,11.5px)/1.4 var(--mono); color:var(--muted); }
.tl-showcase .tl-chip.hw { color:var(--gold-deep); box-shadow:inset 0 0 0 1px rgba(164,128,76,.4); }
.tl-showcase .tl-shot { border-radius:12px; overflow:hidden; box-shadow:inset 0 0 0 1px var(--line2); background:#0b0e14; }
.tl-showcase .tl-shot img { display:block; width:100%; height:auto; }
.tl-showcase .tl-shotcap { font:400 clamp(9.5px,1.4vw,11px)/1.5 var(--mono); color:var(--dim); margin-top:-4px; }
.tl-showcase .tl-stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:14px 12px; padding-top:14px; border-top:1px solid var(--line2); }
.tl-showcase .tl-stat { display:flex; flex-direction:column; gap:3px; container-type:inline-size; }
.tl-showcase .tl-stat .tl-label { font:500 clamp(9px,1.3vw,10.5px)/1.3 var(--mono); letter-spacing:.12em; text-transform:uppercase; color:var(--gold-deep); }
.tl-showcase .tl-stat .tl-value { font-family:var(--serif); font-size:clamp(1.15rem,3.2vw,1.8rem); font-weight:400; color:var(--text); line-height:1.1; white-space:nowrap; }
/* Size the value against its own tile, not the viewport: a nowrap value+unit
   must never spill into the neighbouring tile at mid widths. */
@supports (font-size: 1cqw) { .tl-showcase .tl-stat .tl-value { font-size:clamp(1.05rem,11cqw,1.8rem); } }
.tl-showcase .tl-stat .tl-value small { font-family:var(--mono); font-size:.55em; color:var(--muted); margin-left:4px; }
.tl-showcase .tl-stat .tl-cap { font:400 clamp(10px,1.5vw,11.5px)/1.45 var(--sans); color:var(--dim); }
.tl-showcase .tl-subs { display:flex; flex-direction:column; gap:5px; }
.tl-showcase .tl-sub { display:grid; grid-template-columns:minmax(56px,86px) 1fr 44px; align-items:center; gap:8px;
  font:400 clamp(10px,1.5vw,11px)/1.4 var(--mono); color:var(--muted); }
.tl-showcase .tl-bar { height:6px; border-radius:3px; background:var(--bg2); overflow:hidden; }
.tl-showcase .tl-bar i { display:block; height:100%; border-radius:3px; background:linear-gradient(90deg,#b38b4f,#d7b77c); }
.tl-showcase .tl-note { color:var(--muted); font-size:clamp(.72rem,1.45vw,.8rem); line-height:1.55; margin:0; }
.tl-showcase .tl-cta { margin-top:auto; padding-top:6px; font:500 clamp(12px,1.7vw,13px)/1.5 var(--sans); display:flex; flex-wrap:wrap; gap:4px 10px; }
.tl-showcase .tl-cta a { color:var(--gold-deep); text-decoration:none; border-bottom:1px solid rgba(164,128,76,.35); }
.tl-showcase .tl-cta a:hover { border-bottom-color:var(--gold-deep); }
.tl-showcase .tl-pending { border-radius:12px; padding:26px 16px; text-align:center; background:var(--surface2);
  box-shadow:inset 0 0 0 1px var(--line); font:400 12px/1.6 var(--mono); color:var(--dim); }
.tl-showcase h2.tl-h2 { font-family:var(--serif); font-weight:400; font-size:clamp(1.5rem,3.4vw,1.9rem); margin:2.4rem 0 .6rem; color:var(--text); }
.tl-showcase .tl-method { margin-top:26px; padding:16px 18px; border-radius:14px; background:var(--surface2);
  box-shadow:inset 0 0 0 1px var(--line); color:var(--muted); font-size:clamp(.82rem,1.7vw,.9rem); line-height:1.65; }
</style>
"""


def fmt_ms(v):
    return f"{v:.1f}" if v is not None else "—"


def tile(label, value, unit, cap):
    u = f"<small>{unit}</small>" if unit else ""
    return (f'<div class="tl-stat"><span class="tl-label">{label}</span>'
            f'<span class="tl-value">{value}{u}</span>'
            f'<span class="tl-cap">{cap}</span></div>')


def card(key, name, chips, decode, peak, prefill, link, label, note):
    st = {}
    sp = STATS / f"{key}-stats.json"
    if sp.exists():
        st = json.loads(sp.read_text())
    dec = st.get("decode") or {}
    pre = st.get("prefill") or {}

    dval, dcap = decode
    if dval is None:
        span = dec.get("deviceSpanMs")
        dval = f"{1000.0 / span:.1f}" if span else "—"
    pval, pcap = prefill if prefill else (None, None)
    if pval is None:
        tp = pre.get("throughputTokPerSec")
        pval = f"{tp:,.0f}" if tp else "—"
        pcap = "512-token prompt (captured)"
        punit = "tok/s"
    else:
        punit = "ms" if "ms" in pcap else "tok/s"

    shot = ROOT / "docs" / "images" / "models" / f"{key}-map.png"
    if shot.exists():
        visual = (f'<div class="tl-shot" markdown>\n\n'
                  f'![{name} — where all the kernels go](images/models/{key}-map.png)\n\n'
                  f'</div>'
                  f'<div class="tl-shotcap">LIVE CAPTURE · GB10 · Nsight Systems → Kernel Visualizer, model-map tab</div>')
    else:
        visual = '<div class="tl-pending">kernel capture in progress…</div>'

    subs = ""
    tops = dec.get("topSubsystems") or []
    if tops:
        rows = "".join(
            f'<div class="tl-sub"><span>{s["label"]}</span><span class="tl-bar"><i style="width:{min(100, s["pct"]):.0f}%"></i></span><span>{s["pct"]:.1f}%</span></div>'
            for s in tops)
        subs = f'<div class="tl-subs">{rows}</div>'

    step_word = "captured execution" if key in ("ripple",) else "decode step"
    kernel_tile = tile("GPU kernel time", fmt_ms(dec.get("gpuKernelTimeMs")), "ms",
                       f'{dec.get("launchCount", "—")} kernel launches per {step_word}') if dec else \
                  tile("GPU kernel time", "—", "", "capture pending")
    chips_html = "".join(f'<span class="tl-chip">{c}</span>' for c in chips)
    tiles = "\n".join([
        tile("Decode speed", dval, "tok/s", dcap),
        tile("Peak throughput", peak[0], "tok/s" if peak[0].replace(".", "").isdigit() else "", peak[1]),
        tile("Prefill speed", pval, punit, pcap),
        kernel_tile,
    ])
    return f"""
<div class="tl-card" markdown>
<h3 class="tl-name">{name}</h3>
<div class="tl-chips"><span class="tl-chip hw">1 DGX Spark · GB10</span>{chips_html}</div>
{visual}
<div class="tl-stats">
{tiles}
</div>
{subs}
<p class="tl-note">{note}</p>
<div class="tl-cta"><a href="{link}">{label} →</a><span>·</span><a href="viz/{key}.html">Interactive kernel report →</a></div>
</div>
"""


def main():
    cards = "\n".join(card(*m) for m in MODELS)
    n_captured = sum(1 for m in MODELS if (STATS / f"{m[0]}-stats.json").exists())
    page = f"""---
description: Every model Tlaloc runs, measured on one NVIDIA DGX Spark — each with its live kernel-map capture from the Kernel Visualizer.
---

{CSS}
<div class="tl-showcase" markdown>

<p class="eyebrow">Measured on one NVIDIA DGX Spark · GB10</p>
<h1 class="tl-title">Every model, <em>run in the open.</em></h1>
<p class="tl-lede">Tlaloc compiles each checkpoint's decoder into typed StableHLO graphs, fuses the hot
paths into hand-written CUDA kernels, and serves them through Triton or its own OpenAI-compatible
endpoint — training and inference in Kotlin. Every number below is measured on this one machine
against an independent reference (Hugging Face transformers or vLLM), and every card carries a
<b>live capture</b> of where its kernels go.</p>
<div class="tl-aggregate">
<div><b>{len(MODELS)}</b><span>MODELS SERVED</span></div>
<div><b>1</b><span>GPU · GB10 · 128 GB</span></div>
<div><b>{n_captured}</b><span>LIVE KERNEL CAPTURES</span></div>
<div><b>0</b><span>CHERRY-PICKED NUMBERS</span></div>
</div>

<div class="tl-grid" markdown>
{cards}
</div>

<div class="tl-method"><b>How to read a card.</b> <i>Decode speed</i> is generated tokens per second
for one stream; <i>peak throughput</i> is the combined rate with several streams decoding at once;
<i>Prefill speed</i> is how fast a prompt is ingested (tokens per second, at the stated
prompt size); <i>GPU kernel time</i> is the sum of every GPU kernel in one captured execution —
a decode step, or one verify chunk for speculative models — with its launch count; the bar
breakdown below it shows which subsystems own that time, layer by layer. One stream
on an idle GPU with a short context unless stated otherwise; 3-run medians for step times,
closed-loop ladders for concurrency (<code>:maestro:servedSloBench</code>). Each kernel capture is an
Nsight Systems trace of a real served session (<code>triton/profile.sh</code>, idle-GPU gated),
rendered by <code>:maestro:visualizeModel</code>. Quantized formats are gated against an oracle run
with the same weight round-trip, and every gate has a negative control that must fail. Full tables:
<a href="README.md">README</a>, <a href="CAPABILITIES.md">CAPABILITIES</a>, and each model's work-log.</div>

</div>

## The Kernel Visualizer — where every millisecond goes

The captures above come from Tlaloc's **multi-accelerator Kernel Visualizer**
(`:maestro:visualizeModel`): it breaks any serving artifact into its compiled operations and hardware
kernels, maps **every GPU kernel launch onto the model pipeline**, and compares optimizations side by
side — offline, in pure Kotlin, as a single self-contained HTML report with zero CDN dependencies.
CUDA, TPU and Metal profiles render in the same five tabs.

[:material-chart-box: Open the live interactive report](viz/qwen4-v17-kernels.html){{ .md-button .md-button--primary }}

The demo is a **real report**, not a mockup: live Nsight Systems captures of Qwen4-35B-A3B NVFP4 +
DFlash2 on the GB10 (17 compiled entries, prefill and decode, plus a before/after comparison). Zoom
the timeline, click any kernel, switch tabs — it is the same artifact the CLI produces.

### What the visualizer measures

| Group | Stats |
|---|---|
| **Per layer** | kernel time stacked by subsystem for every layer (`Embed`, `L0..Ln`, `LM Head`, `Draft`); chronological kernel waterfall with launch offsets |
| **Per kernel** | launch count, total / mean / min / max latency, share of step, grid × block geometry, registers per thread, shared memory (VMEM on TPU, TG mem on Metal), demangled signature, source-file hint, gap before launch, CUDA graph / program ID |
| **Subsystems** | donut + treemap shares: Gated DeltaNet, attention, MoE, indexer, residual streams, XLA glue, embed/head, draft |
| **Diagnostics** | `var` badge for high min/max spread (imbalanced routing, growing KV), register-pressure badges (≥ 240 regs/thread caps occupancy) |
| **Weights & blueprint** | weight memory by subsystem and dtype, compiled entry ladder (buckets, `dot_general` counts, estimated GFLOPs), `@tlaloc_*` custom-call inventory, static StableHLO op inspector |
| **With XLA dumps** | exact bytes accessed and FLOPs per kernel → GB/s and TFLOPS attribution |
| **Compare / diff** | ms saved, × speedup, launches eliminated, per-subsystem deltas, per-kernel `ELIMINATED / NEW / FASTER / SLOWER` |
| **Accelerators** | CUDA (Nsight `.sqlite`), TPU (XProf / Chrome traces: MXU utilization, VMEM, ICI collectives), Metal — same UI, adapted labels |

### The five tabs

=== "1 · Model map"

    Every launch mapped to the pipeline, a stacked time bar per layer, and a Layer Inspector with
    the chronological kernel waterfall, launch offsets, source-file pointers, grid/block geometry,
    registers and shared memory.

    ![Model map and per-layer breakdown](images/kernel-visualizer/01-model-map.png)

=== "2 · GPU timeline"

    A 60 FPS zoomable canvas waterfall with a minimap scrubber, layer brackets, search highlighting
    and lane grouping. Clicking a bar opens the Launch Inspector.

    ![Interactive GPU timeline](images/kernel-visualizer/02-gpu-timeline.png)

=== "3 · Kernels & bottlenecks"

    Subsystem donut, kernel-time treemap, and a sortable table with launch counts, latency spread,
    share bars and diagnostic badges.

    ![Kernels and bottlenecks](images/kernel-visualizer/03-kernels-bottlenecks.png)

=== "4 · Static blueprint"

    From the artifact alone, no GPU needed: weight memory by subsystem and dtype, the entry ladder
    with GFLOPs, and the StableHLO op inspector.

    ![Static blueprint and weights](images/kernel-visualizer/04-blueprint-weights.png)

=== "5 · Compare / diff"

    Two profiles unlock the diff: ms saved, × speedup, launches eliminated, and per-kernel
    `ELIMINATED / NEW / FASTER / SLOWER` attribution (v15b → v17: −203.9 ms, 1.29×, −290 launches).

    ![Before/after comparison](images/kernel-visualizer/05-compare-diff.png)

[:material-book-open: Full visualizer guide](KERNEL_VISUALIZER.md){{ .md-button }}

---

## Serve one yourself

```bash
git clone https://github.com/pedronahum/tlaloc && cd tlaloc
./gradlew :examples:triton-llm:run     # export, serve and chat with Qwen3-0.6B
```

The [serving runbook](SERVING_RUNBOOK.md) covers the bigger models, the
[getting-started guide](GETTING_STARTED.md) the library, and [examples](examples/index.md) the
training side.
"""
    (ROOT / "docs" / "MODELS.md").write_text(page)
    print(f"wrote docs/MODELS.md ({n_captured}/{len(MODELS)} captures present)")


if __name__ == "__main__":
    main()
