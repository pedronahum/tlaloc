"""Writes the README's figures to docs/images/brooklyn-eats/ (SVG, light and dark).

Python 3 standard library only. The numbers are the example's recorded results: the pass counts
pinned in manifest.json and the tables of docs/results.md. Run from anywhere:

  python3 -I examples/brooklyn-eats/docs/charts.py
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "docs", "images", "brooklyn-eats"))

W = 760
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Entity colours, the same in every figure: the fine-tuned student, the teacher, the base student.
STYLE = """
  .surface { fill: #fcfcfb; }
  .t1 { fill: #0b0b0b; } .t2 { fill: #52514e; } .t3 { fill: #6f6e69; }
  .grid { stroke: #e4e3df; stroke-width: 1; } .axis { stroke: #c9c8c2; stroke-width: 1; }
  .sft { fill: #2a78d6; } .teacher { fill: #eb6834; } .base { fill: #1baf7a; }
  .sft-s { stroke: #2a78d6; } .teacher-s { stroke: #eb6834; } .base-s { stroke: #1baf7a; }
  .box { fill: #f3f2ee; stroke: #d6d5cf; } .arrow { stroke: #8d8c86; fill: none; }
  .arrowhead { fill: #8d8c86; } .band { fill: #2a78d6; fill-opacity: 0.10; }
  .ring { stroke: #fcfcfb; stroke-width: 2; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; }
    .t1 { fill: #f0efec; } .t2 { fill: #c3c2b7; } .t3 { fill: #a3a29a; }
    .grid { stroke: #2e2e2c; } .axis { stroke: #4a4a47; }
    .sft { fill: #3987e5; } .teacher { fill: #d95926; } .base { fill: #199e70; }
    .sft-s { stroke: #3987e5; } .teacher-s { stroke: #d95926; } .base-s { stroke: #199e70; }
    .box { fill: #242423; stroke: #3a3a38; } .arrow { stroke: #8a8984; } .arrowhead { fill: #8a8984; }
    .band { fill: #3987e5; fill-opacity: 0.16; } .ring { stroke: #1a1a19; }
  }
"""


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, cls="t2", size=12, anchor="start", weight=400, family=FONT):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" font-family="{family}">{esc(s)}</text>')


def svg(h, body, title, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
            f'role="img" aria-labelledby="t d">\n<title id="t">{esc(title)}</title>\n<desc id="d">{esc(desc)}</desc>\n'
            f'<style>{STYLE}</style>\n<rect class="surface" x="0" y="0" width="{W}" height="{h}" rx="8"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def hbar(x0, y, length, thick, cls, tip):
    """A horizontal bar from x0, its data end (right) rounded 4 px."""
    r = min(4, thick / 2, max(length, 0))
    x1 = x0 + length
    return (f'<path class="{cls}" d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + thick - r:.1f} Q{x1:.1f},{y + thick:.1f} {x1 - r:.1f},{y + thick:.1f} H{x0:.1f} Z">'
            f'<title>{esc(tip)}</title></path>')


def legend(x, y, items):
    out = []
    for cls, label in items:
        out.append(f'<rect class="{cls}" x="{x}" y="{y - 9}" width="10" height="10" rx="2"/>')
        out.append(text(x + 15, y, label, "t2", 12))
        x += 15 + 7 * len(label) + 22
    return out


# ---- 1. Headline: share of held-out tasks passed ------------------------------------------------

MODELS = [  # (class, label, dev passed (mean of runs), test passed)
    ("base", "TwIL-8B, base", 259, 235),
    ("teacher", "Ripple-65B, the teacher", 318, 309),
    ("sft", "TwIL-8B, fine-tuned", (334 + 335) / 2, (318 + 318) / 2),
]
SPLITS = [("Dev", 382), ("Test", 375)]


def headline():
    body = [text(24, 34, "A fine-tuned 8B student beats its 65B teacher", "t1", 16, weight=600),
            text(24, 56, "Share of held-out questions answered correctly, trained on the teacher's checked answers", "t2", 13)]
    x0, panel_w, gap = 200, 230, 60
    top = 96
    for p, (split, n) in enumerate(SPLITS):
        px = x0 + p * (panel_w + gap)
        body.append(text(px, top - 14, f"{split} ({n} questions)", "t1", 13, weight=600))
        for tick in (0, 25, 50, 75, 100):
            gx = px + panel_w * tick / 100
            body.append(f'<line class="grid" x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + 3 * 34 - 6}"/>')
            body.append(text(gx, top + 3 * 34 + 10, f"{tick}%", "t3", 11, "middle"))
        for i, (cls, label, dev, test) in enumerate(MODELS):
            passed = dev if p == 0 else test
            share = 100 * passed / n
            y = top + i * 34 + 4
            if p == 0:
                body.append(text(x0 - 12, y + 14, label, "t1" if cls == "sft" else "t2", 13, "end", 600 if cls == "sft" else 400))
            body.append(hbar(px, y, panel_w * share / 100, 20, cls, f"{label}, {split.lower()}: {share:.1f}%"))
            body.append(text(px + panel_w * share / 100 + 6, y + 14.5, f"{share:.1f}%", "t1" if cls == "sft" else "t2", 12, weight=600 if cls == "sft" else 400))
    body.append(text(24, top + 3 * 34 + 34, "Fine-tuned: mean of two runs (dev 334 and 335, test 318 and 318). Verifier at eea3403a.", "t3", 11))
    return svg(top + 3 * 34 + 48, body, "Held-out task success",
               "Dev: base 67.8%, teacher 83.2%, fine-tuned 87.6%. Test: base 62.7%, teacher 82.4%, fine-tuned 84.8%.")


# ---- 2. By category ------------------------------------------------------------------------------

CATEGORIES = [  # dev tasks; passes of base, teacher, fine-tuned (verifier at 4ecde514)
    ("Lookup", 112, 79, 98, 109),
    ("Multi-hop", 48, 19, 39, 44),
    ("Menu price", 21, 17, 20, 21),
    ("Complaints", 40, 31, 37, 36),
    ("Unanswerable", 49, 25, 35, 33),
    ("Comparison", 40, 28, 30, 29),
    ("Filter", 72, 58, 57, 58),
]


def by_category():
    body = [text(24, 34, "Where the student learned from the teacher", "t1", 16, weight=600),
            text(24, 56, "Dev questions passed, per category (share of the category)", "t2", 13)]
    body += legend(200, 82, [("base", "TwIL-8B, base"), ("teacher", "Ripple-65B, teacher"), ("sft", "TwIL-8B, fine-tuned")])
    x0, pw, top, bar, gap, group = 200, 500, 104, 10, 2, 44
    n = len(CATEGORIES)
    for tick in (0, 25, 50, 75, 100):
        gx = x0 + pw * tick / 100
        body.append(f'<line class="grid" x1="{gx:.1f}" y1="{top - 4}" x2="{gx:.1f}" y2="{top + n * group - 8}"/>')
        body.append(text(gx, top + n * group + 6, f"{tick}%", "t3", 11, "middle"))
    for i, (name, tasks, *passes) in enumerate(CATEGORIES):
        y = top + i * group
        body.append(text(x0 - 12, y + 14, name, "t1", 13, "end"))
        body.append(text(x0 - 12, y + 28, f"{tasks} questions", "t3", 11, "end"))
        for j, (cls, v) in enumerate(zip(("base", "teacher", "sft"), passes)):
            share = 100 * v / tasks
            by = y + j * (bar + gap)
            body.append(hbar(x0, by, pw * share / 100, bar, cls, f"{name}: {v} of {tasks} ({share:.0f}%)"))
            body.append(text(x0 + pw * share / 100 + 5, by + 9, f"{share:.0f}%", "t2", 10))
    body.append(text(24, top + n * group + 30, "One dev run each, scored by the verifier at 4ecde514 (fine-tuned: 330 of 382).", "t3", 11))
    return svg(top + n * group + 44, body, "Dev success by category",
               "; ".join(f"{c}: base {b}, teacher {t}, fine-tuned {s} of {n}" for c, n, b, t, s in CATEGORIES))


# ---- 3. Training methods -------------------------------------------------------------------------

METHODS = [  # label, detail, dev passes
    ("Supervised fine-tuning (SFT)", "217 verified teacher trajectories", [334, 335]),
    ("SFT + rejection sampling", "a round on the student's own passes", [323]),
    ("Distillation, weight 0.8", "teacher's top-16 next-token distribution", [322]),
    ("Distillation, answer only", "teacher's candidates on answer text", [321]),
    ("Distillation, weight 0.5", "", [317]),
]


def methods():
    body = [text(24, 34, "Plain fine-tuning on verified trajectories was the best recipe", "t1", 16, weight=600),
            text(24, 56, "Dev questions passed (of 382); each dot is one evaluation run", "t2", 13)]
    x0, pw, top, row = 300, 420, 92, 40
    lo, hi = 300, 340
    sx = lambda v: x0 + pw * (v - lo) / (hi - lo)
    n = len(METHODS)
    for tick in range(lo, hi + 1, 10):
        body.append(f'<line class="grid" x1="{sx(tick):.1f}" y1="{top - 8}" x2="{sx(tick):.1f}" y2="{top + n * row - 14}"/>')
        body.append(text(sx(tick), top + n * row + 2, str(tick), "t3", 11, "middle"))
    # the teacher's line
    body.append(f'<line class="teacher-s" x1="{sx(318):.1f}" y1="{top - 8}" x2="{sx(318):.1f}" y2="{top + n * row - 14}" stroke-width="2"/>')
    body.append(text(sx(318) + 5, top - 12, "Ripple-65B teacher: 318", "t2", 11))
    for i, (label, detail, runs) in enumerate(METHODS):
        y = top + i * row + 8
        body.append(text(x0 - 14, y + 1, label, "t1", 13, "end", 600 if i == 0 else 400))
        if detail:
            body.append(text(x0 - 14, y + 16, detail, "t3", 11, "end"))
        body.append(f'<line class="grid" x1="{x0}" y1="{y - 4}" x2="{x0 + pw}" y2="{y - 4}"/>')
        for v in runs:
            body.append(f'<circle class="sft ring" cx="{sx(v):.1f}" cy="{y - 4}" r="6"><title>{esc(label)}: {v}</title></circle>')
        body.append(text(sx(max(runs)) + 11, y, " / ".join(map(str, runs)), "t2", 12))
    body.append(text(24, top + n * row + 26, "The base TwIL-8B passes 259. Two runs of one model differ by up to 4 tasks.", "t3", 11))
    return svg(top + n * row + 40, body, "Training recipes compared",
               "; ".join(f"{l}: {', '.join(map(str, r))}" for l, _, r in METHODS) + "; teacher 318; base 259.")


# ---- 4. NVFP4 ------------------------------------------------------------------------------------

SERVING = [  # label, dev passes, tokens/s over 4 streams (run 1), machine memory peak GiB
    ("bf16", "17 GiB of weights", [334, 335], 26.4, 72.0),
    ("NVFP4 MLP, FP8 attn + KV", "the shipped recipe, 6.4 GiB", [326, 325], 37.5, 30.7),
    ("NVFP4 MLP, FP8 KV", "attention bf16", [324], 35.0, 35.2),
    ("NVFP4 MLP only", "attention bf16, KV f32", [320], 29.9, 59.2),
]


def nvfp4():
    body = [text(24, 34, "Serving in NVFP4: 42% more throughput, 2.4 points lower", "t1", 16, weight=600),
            text(24, 56, "The fine-tuned student exported four ways; the loss comes with the 4-bit MLP weights", "t2", 13)]
    x0, top, row = 210, 104, 42
    panels = [("Dev passed (of 382)", 314, 338, [314, 326, 338]), ("Tokens/s, 4 streams", 0, 40, [0, 20, 40]),
              ("Memory peak, GiB", 0, 80, [0, 40, 80])]
    pw, pg = 150, 28
    n = len(SERVING)
    for k, (title, lo, hi, ticks) in enumerate(panels):
        px = x0 + k * (pw + pg)
        sx = lambda v, px=px, lo=lo, hi=hi: px + pw * (v - lo) / (hi - lo)
        body.append(text(px, top - 18, title, "t1", 12, weight=600))
        for t in ticks:
            body.append(f'<line class="grid" x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{top + n * row - 14}"/>')
            body.append(text(sx(t), top + n * row + 2, str(t), "t3", 11, "middle"))
        for i, (label, _, passes, tps, mem) in enumerate(SERVING):
            y = top + i * row
            if k == 0:
                for v in passes:
                    body.append(f'<circle class="sft ring" cx="{sx(v):.1f}" cy="{y + 8}" r="6"><title>{esc(label)}: {v}</title></circle>')
                lab = " / ".join(map(str, passes))
                body.append(text(sx(min(passes)) - 10, y + 12, lab, "t2", 11, "end"))
            else:
                v = tps if k == 1 else mem
                body.append(hbar(px, y, sx(v) - px, 16, "sft", f"{label}: {v}"))
                body.append(text(sx(v) + 4, y + 12.5, f"{v:.1f}", "t2", 11))
    for i, (label, detail, *_r) in enumerate(SERVING):
        y = top + i * row
        body.append(text(x0 - 14, y + 12, label, "t1", 12, "end", 600 if i == 1 else 400))
        if detail:
            body.append(text(x0 - 14, y + 26, detail, "t3", 11, "end"))
    body.append(text(24, top + n * row + 26, "Dev split, verifier at eea3403a; tokens/s is completion tokens over the run's wall time; memory is the whole machine's (unified).", "t3", 11))
    return svg(top + n * row + 40, body, "NVFP4 serving trade-off",
               "; ".join(f"{l}: dev {', '.join(map(str, p))}, {t} tokens/s, {m} GiB" for l, _, p, t, m in SERVING))


# ---- 5. Pipeline ---------------------------------------------------------------------------------

STEPS = [  # (title, two detail lines, run.sh stage)
    [("Open data", ["OSM, NYC inspections, 311,", "Google reviews, archived menus"], "ingest"),
     ("SQLite + 8 tools", ["search, inspections, reviews,", "menus, complaints, geocode..."], "tools"),
     ("4,582 checked questions", ["train 3,825 · dev 382 · test 375", "split by restaurant"], "tasks")],
    [("Teacher answers", ["Ripple-65B (NVFP4) runs the", "agent on 300 train questions"], "teach"),
     ("Verifier keeps correct ones", ["222 pass, 217 rendered", "for the student's template"], "teach"),
     ("LoRA fine-tune TwIL-8B", ["rank 16, 2 epochs,", "2.1 h on one GB10"], "train")],
    [("Evaluate on held-out splits", ["dev 382 · test 375,", "offline tools, greedy"], "eval"),
     ("Export NVFP4 + serve", ["Triton + PJRT backend,", "OpenAI-compatible endpoint"], "serve"),
     ("Chat with live tools", ["the student answers", "with today's data"], "chat")],
]
ROWS = ["Build the world", "Learn from the teacher", "Ship the student"]


def pipeline():
    body = [text(24, 34, "The pipeline: one run.sh, one DGX Spark", "t1", 16, weight=600),
            text(24, 56, "Every stage is Kotlin on Tlaloc; manifest.json pins each input and output", "t2", 13)]
    colgap, x0 = 36, 24
    bw = (W - 2 * x0 - 2 * colgap) / 3
    bh, top, rowgap = 74, 100, 58
    centers = []
    for r, row in enumerate(STEPS):
        y = top + r * (bh + rowgap)
        body.append(text(x0, y - 10, f"{r + 1}. {ROWS[r]}", "t1", 12, weight=600))
        cols = range(3) if r % 2 == 0 else range(2, -1, -1)  # a snake: left to right, then back
        for c, (title, lines, stage) in zip(cols, row):
            x = x0 + c * (bw + colgap)
            body.append(f'<rect class="box" x="{x:.1f}" y="{y}" width="{bw:.1f}" height="{bh}" rx="8"/>')
            body.append(text(x + 12, y + 21, title, "t1", 13, weight=600))
            body.append(text(x + 12, y + 39, lines[0], "t2", 11))
            body.append(text(x + 12, y + 53, lines[1], "t2", 11))
            body.append(text(x + bw - 10, y + bh - 8, stage, "t3", 10, "end", family="ui-monospace, SFMono-Regular, Menlo, monospace"))
            centers.append((x, y, c))

    def arrow(x1, y1, x2, y2):
        return f'<line class="arrow" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke-width="1.5"/>'

    def head(x, y, direction):
        d = {"right": f"M{x:.1f},{y:.1f} l-7,-4 v8 Z", "left": f"M{x:.1f},{y:.1f} l7,-4 v8 Z", "down": f"M{x:.1f},{y:.1f} l-4,-7 h8 Z"}[direction]
        return f'<path class="arrowhead" d="{d}"/>'

    for i in range(len(centers) - 1):
        (xa, ya, ca), (xb, yb, cb) = centers[i], centers[i + 1]
        if ya == yb:
            if cb > ca:
                body += [arrow(xa + bw, ya + bh / 2, xb - 1, yb + bh / 2), head(xb - 1, yb + bh / 2, "right")]
            else:
                body += [arrow(xa, ya + bh / 2, xb + bw + 1, yb + bh / 2), head(xb + bw + 1, yb + bh / 2, "left")]
        else:
            cx = xa + bw * 0.8  # clear of the row labels at the left
            body += [arrow(cx, ya + bh, cx, yb - 1), head(cx, yb - 1, "down")]
    h = top + 3 * (bh + rowgap) - rowgap + 24
    return svg(h, body, "Brooklyn Eats pipeline",
               "Open data, a SQLite database with eight tools, checked questions; the teacher's answers, the verifier's filter, "
               "LoRA fine-tuning; evaluation, NVFP4 serving, chat.")


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("results", headline), ("categories", by_category), ("methods", methods), ("nvfp4", nvfp4), ("pipeline", pipeline)]:
        with open(os.path.join(OUT, f"{name}.svg"), "w", encoding="utf-8") as f:
            f.write(fn())
        print(os.path.join(OUT, f"{name}.svg"))


if __name__ == "__main__":
    main()
