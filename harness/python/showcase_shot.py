#!/usr/bin/env python3
"""Screenshot a Kernel Visualizer report's model-map tab and extract its stats.

  showcase_shot.py <report.html> <out.png> <stats.json>

Renders ?tab=map&theme=dark at 1600x900 with Playwright's headless Chromium
(the visualizer is canvas-heavy; a real browser is required), then pulls the
card stats out of the report's sibling JSON (same basename, .json).
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    html, png, stats = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1600, "height": 900})
        pg.goto(html.resolve().as_uri() + "?tab=map&theme=dark")
        pg.wait_for_timeout(3000)
        pg.screenshot(path=str(png))
        b.close()
    print(f"screenshot {png}")

    jpath = html.with_suffix(".json")
    if not jpath.exists():
        print(f"no stats JSON beside {html}", file=sys.stderr)
        return
    j = json.loads(jpath.read_text())
    labels = {s["id"]: s.get("shortLabel") or s.get("label") for s in j.get("subsystems", [])}
    out = {"title": j.get("title"), "hardware": j.get("hardwareName")}
    for prof in j.get("profiles", []):
        kind = prof.get("workloadType", "decode")
        subs = sorted(prof.get("bySubsystem", []), key=lambda s: -s.get("totalMs", 0))[:3]
        out[kind] = {
            "label": prof.get("label"),
            "gpuKernelTimeMs": prof.get("gpuKernelTimeMs"),
            "deviceSpanMs": prof.get("deviceSpanMs"),
            "launchCount": prof.get("launchCount"),
            "throughputTokPerSec": prof.get("throughputTokPerSec"),
            "gpuBusyPct": prof.get("gpuBusyPct"),
            "peakRegistersPerThread": prof.get("peakRegistersPerThread"),
            "impliedBandwidthGbs": prof.get("impliedBandwidthGbs"),
            "topSubsystems": [
                {"label": labels.get(s.get("subsystem"), s.get("subsystem")),
                 "ms": s.get("totalMs"), "pct": s.get("sharePct")}
                for s in subs
            ],
        }
    stats.write_text(json.dumps(out, indent=1) + "\n")
    print(f"stats {stats}")


if __name__ == "__main__":
    main()
