# Running Brooklyn Eats

How to build the example, the stages of `run.sh`, and how long each one took on the DGX Spark.

[Back to the overview](../README.md)

## Build

Needs a JDK 17 or newer to run Gradle; the build compiles and runs on JDK 25, which Gradle
downloads through the Foojay toolchain resolver (`settings.gradle.kts`) when none is installed.
Also needs network access for the first ingest, and Docker
for the `web_search` tool's SearXNG (optional: without Docker the live `web_search` check is
skipped and reported). Tlaloc `0.1.0-alpha06` resolves from Maven Central; mavenLocal is searched
first, so a locally published Tlaloc of the same version takes precedence (`run.sh verify`
reports the SHA-256 of the runtime classpath; see [Reproducibility](reproducibility.md)). `probe`, `train` and `rft`
need the symbolic capture (`captureCausalLm(..., symbolic = true)`, BF16 leaves), new in
`0.1.0-alpha05`; `distill` needs `TeacherScorer` and `lmHeadSparseCrossEntropy`, new in
`0.1.0-alpha06`. `TLALOC_VERSION` builds against another, locally published version
(`./gradlew publishToMavenLocal -PtlalocVersion=0.1.0-alpha07-dev -x test -x jvmTest -x allTests`
from the repo root, then `TLALOC_VERSION=0.1.0-alpha07-dev examples/brooklyn-eats/run.sh ...`). The
[results](results.md) were produced with `0.1.0-alpha05` (through RFT) and a local `0.1.0-alpha06-dev`
(distill, serve, chat); the manifest's `build` entry pins `0.1.0-alpha06` from Maven Central.

```bash
./gradlew -p examples/brooklyn-eats build    # from the repo root: compiles and runs the tests
examples/brooklyn-eats/run.sh --quick        # every stage, reduced sizes
examples/brooklyn-eats/run.sh                # every stage, full sizes
examples/brooklyn-eats/run.sh ingest tools   # selected stages
examples/brooklyn-eats/run.sh models         # download the pinned models that are missing, check every file
examples/brooklyn-eats/run.sh snapshot       # download the pinned data snapshot, unpack what is missing
examples/brooklyn-eats/run.sh verify         # compare inputs, derived data and models with manifest.json
```

`run.sh` prints each stage's wall time and the peak RSS of its process.
A stage that is not implemented yet prints `not built yet` and exits with code 3.

## Stages

| Subcommand | Stage | Status |
|---|---|---|
| `models` | The pinned Hugging Face models: download what is missing, check every file's SHA-256 | built |
| `snapshot` | The pinned data snapshot (raw rolling sources, sampled passes and shards): download, check, unpack (see [Data snapshot](reproducibility.md#data-snapshot)) | built |
| `ingest` | Snapshot the sources into one SQLite file with FTS5; entity resolution | built |
| `tools` | Tool server: search, restaurant, inspections, complaints, reviews, menu, geocode, web search | built |
| `tasks` | Questions with ground truth and verifiers; splits by restaurant | built |
| `agent` | Agent loop against `tlaloc-endpoint` with tools; serves TwIL-8B for it | built |
| `baseline` | Base TwIL-8B and Ripple-65B on dev and test (`eval run` per model and split) | built |
| `teach` | Ripple-65B trajectories on the training split, verified, re-rendered for TwIL | built |
| `probe` | One LoRA step per sequence bucket: peak memory and step time | built |
| `train` | LoRA SFT on assistant tokens; merge into a bf16 checkpoint | built |
| `distill` | Ripple's top-16 next-token log-probabilities on the kept teacher episodes, LoRA on the base student against them and the written tokens, merge, dev and test (`BROOKLYN_DISTILL_VARIANT`: `half`, weight 0.5 on the written token; `w08`, 0.8; `answer`, 0.5 with the teacher's candidates on the answer text only) | built (no gain over SFT) |
| `rft` | Rejection-sampling round: the SFT student on more training questions, new adapters on its passes | built (no gain on dev) |
| `eval` | The tuned student on dev and test, offline tools | built |
| `serve` | The SFT student exported with NVFP4 MLP weights, FP8 attention and FP8 KV (`serving/twil-sft-nvfp4.env`), served by Triton + `tlaloc-endpoint`, dev and test; then two variants with bf16 attention (`twil-sft-nvfp4-mlp-fp8kv`, `twil-sft-nvfp4-mlp`), one dev run each | built |
| `chat` | A conversation with the served student and the tools, live by default (`BROOKLYN_CHAT_PROMPT` for one question) | built |

`check` loads the SQLite driver, creates an FTS5 table and prints the SQLite version.

## Pipeline time

`run.sh` prints each stage's wall time and the peak RSS of its process (DGX Spark, 2026-11-14):

| Run | Wall time | Stages |
|---|---|---|
| `run.sh --quick ingest tools`, clean-room clone, empty `build/`, empty Gradle user home and mavenLocal | 620 s | Gradle distribution, Tlaloc and dependencies from Maven Central, compile and SearXNG start 48 s; ingest 550 s (fetch 504 s: OSM, DOHMH, 311, NTA, 219 Wayback captures in 219 s, Google Local 2.5 GB in 145 s; build 46 s; peak RSS 2.7 GB); tools 22 s (peak RSS 0.4 GB) |
| `run.sh ingest tools`, same clone after the quick run (raw files present, 3,072 more captures to fetch) | 3,369 s | ingest 3,346 s (Wayback 3,290 s, about 1 capture per second; build 55 s; peak RSS 2.5 GB); tools 19 s (peak RSS 0.4 GB) |
| `run.sh ingest tools`, every raw file and capture present | 82 to 87 s | ingest 60 to 65 s (peak RSS 3.0 to 4.2 GB), tools 13 to 21 s (peak RSS 0.4 GB) |
| `run.sh --quick ingest tools`, raw files present | 70 to 95 s | ingest 47 to 49 s (peak RSS 2.4 GB), tools 18 to 41 s |
| `run.sh tasks` (full: generate 4,719 tasks 30 to 31 s, reference and mutation checks 21 s) | 54.0 to 54.4 s | peak RSS 2.6 to 3.2 GB |
| `run.sh --quick tasks` (372 tasks) | 8.8 to 9.0 s | peak RSS 1.9 to 2.4 GB |
| `tasks check` (full: regenerate, overlap, references, mutations) | 52.8 s | peak RSS 2.6 GB |
| `run.sh verify` (reruns the 12 snapshot smoke calls; model hashes remembered) | 3.0 to 3.3 s | peak RSS 1.3 to 1.4 GB |
| `run.sh verify`, model hashes not yet remembered (4 models, 198 GiB read) | 67.6 s | peak RSS 1.3 GB |
| `run.sh models`, models in the cache, hashes not yet remembered (TwIL-8B linked from its blobs, 77 GiB read) | 63 s | peak RSS 0.09 GB |
| `run.sh models`, hashes remembered | 0.5 s | peak RSS 0.09 GB |
| `models ripple_65b_dflash2` into an empty cache (7.5 GiB), interrupted at 1.3 GiB and run again | 45 s + 243 s | 25 to 36 MB/s from the Hub here; resumed at 1.3 GiB with a Range request; peak RSS 1.3 GB |
| `serving/server.sh export` (TwIL-8B bf16; Gradle compiles the exporter on the first run) | 44 to 68 s | machine memory in use 13.2 GiB before, 15.8 GiB at the peak; two exports gave byte-identical artifacts (384 files) |
| `run.sh agent` (full): server start 47 s (Triton load with the executable cache 46 s), 10 episodes 910 s, parity 0.6 s, stop | 964 s | agent client peak RSS 0.77 GB; machine memory in use 15.3 GiB before Triton, 68.2 GiB at the peak while serving |
| `run.sh --quick agent` | 787 s | start 47 s, 10 episodes 733 s (peak RSS 0.74 GB), machine memory peak 68.2 GiB |
| First server start (backend build in the Triton container, Triton load and compiles without the executable cache) | 178 s | Triton ready after 116 s |
| `run.sh baseline`, TwIL-8B bf16 (start 47 s; dev r1, test, dev r2) | 10,209 s, 9,835 s, 10,591 s per run | eval client peak RSS 1.7 GB; machine memory in use 72.0 GiB at the peak while serving |
| `run.sh baseline`, Ripple-65B NVFP4 + DFlash2 (start 132-137 s with the executable cache; dev, test) | 13,496 s (5,440 s before the reboot + 8,056 s), 13,342 s | eval client peak RSS 1.8 GB; machine memory in use 7.6 GiB before Triton, 87.1 GiB at the peak (2 s samples); MemAvailable at least 34.6 GiB (1 min samples) |
| `run.sh --quick baseline` (4 tasks per split; both models, one after the other) | 845 s | TwIL start 37 s, runs 116-212 s, peak 60.8 GiB; Ripple start 77 s, runs 126-145 s, peak 84.7 GiB |
| `eval rescore` of the five full runs | 2.9 s | peak RSS 1.6 GB |
| `run.sh --quick teach` (4 questions, 2 samples) | 447 s | start 72 s, passes 364 s (client peak RSS 0.85 GB), render 1.2 s, check 1.4 s |
| `run.sh teach` (300 questions; interrupted once for the probe) | 12,142 s in two runs | starts 379 s and 313 s; passes 1,352 s (32 episodes) and 10,097 s (268); machine memory peak 88.9 GiB; client peak RSS 1.3 GB |
| `run.sh probe` (buckets 4,096, 8,192, 16,384) | 737 s | load 63 s, compiles 119 s and 152 s, 3 steps each; peak RSS 61.2 GB; machine peak 102.2 GiB |
| `run.sh train`: `train run` (2 epochs, 430 steps) | 7,645 s | load 63 s, compiles 117 s and 149 s, steps 10.45 s and 32.65 s; peak RSS 61.0 GB; machine peak 100.6 GiB |
| `train merge` | 122 s | peak RSS 95.3 GB (`-Xmx96g`) |
| `run.sh eval` (twil-sft-bf16; export 52 s, start 89 s; dev, test) | 15,115 s | dev 7,304 s, test 7,716 s; eval client peak RSS 1.7-1.8 GB |
| `run.sh rft` (student start 47 s, 300 sampled episodes, render, check, train, merge, export 51 s, start 89 s, dev) | 20,110 s | passes 8,141 s; render 2.9 s; check 3.2 s; train 4,815 s (peak RSS 61.1 GB); merge 121 s; dev 6,877 s |
| `distill score` (217 episodes; 4 of them scored earlier in trial runs) | 6,972 s | Ripple staged 124 s, compile 38 s, 213 episodes 6,806 s (119 tokens/s); machine peak 88.4 GiB |
| `run.sh distill` after scoring (render, train, merge, server start 94 s, dev, test) | 23,054 s | render 2.9 s; train 7,828 s (peak RSS 60.7 GB); merge 113 s (peak RSS 95.3 GB); dev 7,462 s; test 7,547 s |
| `BROOKLYN_DISTILL_VARIANT=w08 run.sh distill` (scores present; server start 88 s) | 22,855 s | render 2.9 s; train 7,853 s (peak RSS 60.7 GB); merge 120 s (peak RSS 95.8 GB); dev 7,287 s; test 7,488 s |
| `BROOKLYN_DISTILL_VARIANT=answer run.sh distill` (scores present; server start 105 s) | 23,242 s | render 2.9 s; train 7,826 s (peak RSS 61.0 GB); merge 120 s (peak RSS 95.8 GB); dev 7,664 s; test 7,524 s |
| `run.sh serve` (twil-sft-nvfp4; export 138 s, start 220 s; dev, test) | 11,116 s | dev 5,415 s, test 5,470 s; eval client peak RSS 1.7-1.8 GB; machine memory peak 30.7 GiB |

A run from scratch also downloads the 77 GiB of required models (`run.sh models`); its time
depends on the connection and was not measured here beyond the DFlash2 download above. The
`--quick` and full runs at e08e5c36 (`run.sh --quick models ingest tools`: 65 s; `run.sh models
ingest tools`: 78 s; raw files and models present) matched all 26 manifest entries.
