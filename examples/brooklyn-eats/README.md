# Brooklyn Eats: an 8B agent that beats its 65B teacher

An agent that answers questions about Brooklyn's restaurants, such as health grades,
inspections, 311 complaints, reviews and menu prices, by calling tools over a database built
from open data. A 65B model (Ripple-65B) answers training questions, a verifier keeps the
answers it can prove right, and an 8B model (TwIL-8B) is fine-tuned on them with LoRA. On
held-out questions the fine-tuned student passes more than its teacher.

The whole pipeline is Kotlin on Tlaloc: data ingest, tools, question generation, serving with
Triton, LoRA training, evaluation and chat. It runs on one NVIDIA DGX Spark, and
`manifest.json` pins every input and output.

![Held-out success: TwIL-8B base 67.8% dev and 62.7% test, Ripple-65B 83.2% and 82.4%, TwIL-8B fine-tuned 87.6% and 84.8%](../../docs/images/brooklyn-eats/results.svg)

- **The student beats the teacher.** 87.6% of the dev questions against the teacher's 83.2%,
  and 84.8% of test against 82.4%. The base student passes 67.8% and 62.7%.
- **Plain fine-tuning was the best recipe.** Distilling the teacher's next-token
  distributions and a rejection-sampling round both scored lower.
- **NVFP4 serving is 42% faster and needs 6.4 GiB of weights instead of 17 GiB.** It costs 2.4
  points on dev and 1.1 on test; on dev the loss comes with the 4-bit MLP weights.
- **Published on Hugging Face.** The [merged bf16 checkpoint](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft)
  and the [LoRA adapter](https://huggingface.co/pedronahum/brooklyn-eats-twil-8b-sft-lora) are public;
  [the release page](docs/hf-release.md) records what was verified.

## How it works

![The pipeline in three rows: build the world (open data, SQLite and 8 tools, 4,582 checked questions); learn from the teacher (teacher answers, verifier keeps correct ones, LoRA fine-tune); ship the student (evaluate, export NVFP4 and serve, chat)](../../docs/images/brooklyn-eats/pipeline.svg)

**1. Build the world.** `ingest` pins the public sources to one cutoff day (2026-11-13) so
every later run sees the same rows: OpenStreetMap, NYC health inspections, NYC 311 food
complaints, the UCSD Google Local reviews and the Internet Archive's copies of restaurant
menus. Entity resolution joins them into 9,233 restaurants in one SQLite file. Eight tools
(`search_restaurants`, `get_inspections`, `get_menu`, and so on) read it offline, or the live
sources online. [Data and tools](docs/data-and-tools.md)

**2. Questions with checked answers.** `tasks` generates 4,582 questions from the database
through the same tools the agent has, so every fact in an answer is one the agent can see.
There are 13 kinds in 7 categories: lookups, filters, comparisons, multi-hop questions,
complaints, menu prices, and questions to refuse. The split is by restaurant (train 3,825, dev
382, test 375). A verifier scores an answer against the database: required facts present,
nothing invented, no extra places. It rejects every one of the corrupted references it was
tested with. [Questions and the verifier](docs/tasks-and-verifier.md)

**3. Learn from the teacher.** Ripple-65B, served in NVFP4 with a speculative draft, runs the
agent on 300 training questions. The verifier passes 222 of its answers, and 217 render
exactly in the student's chat template; the trainer checks that the tokens it learns from
are the tokens the server will see. TwIL-8B gets rank-16 LoRA adapters on every linear layer,
trained for 2 epochs (2.1 hours on the GB10), then merged into a bf16 checkpoint.
[Models, serving and training](docs/models-and-training.md)

**4. Ship the student.** `eval` serves the merged model through Triton and an
OpenAI-compatible endpoint and runs all dev and test questions. `serve` exports it in NVFP4,
and `chat` lets you ask it questions with live tools:

```bash
BROOKLYN_CHAT_PROMPT="Which taco restaurants in East New York-New Lots have an A health grade?" \
  BROOKLYN_CHAT_CONFIG=twil-sft-nvfp4 examples/brooklyn-eats/run.sh chat
```

## What we found

![Dev success by category: the fine-tuned student gains most on lookups, multi-hop questions and menus](../../docs/images/brooklyn-eats/categories.svg)

The student gains most where the teacher was ahead of the base model: lookups, multi-hop
questions (40% to 92%) and menu prices (81% to 100%). On filters all three models are level.
The student also learned to be brief: 2.98 tool calls and 505 completion tokens per question,
against 3.39 and 798 for the base model.

![Dev passes per training recipe: SFT 334 and 335, SFT plus rejection sampling 323, distillation 317 to 322, teacher 318](../../docs/images/brooklyn-eats/methods.svg)

Fine-tuning on the teacher's verified trajectories beat every alternative tried: a
rejection-sampling round on the student's own passes, and three forms of distillation from
the teacher's top-16 next-token log-probabilities.

![NVFP4 serving: dev passes, tokens per second and memory for bf16 and three NVFP4 variants](../../docs/images/brooklyn-eats/nvfp4.svg)

In NVFP4 the student decodes 37.5 tokens/s over four streams instead of 26.4, and the median
episode drops from 66 s to 46 s. Keeping attention in bf16, or attention and the KV cache,
recovers none of the 2.4 points: the cost comes with the 4-bit MLP weights.

The numbers come with their noise. Serving is not bitwise reproducible, so each final model ran
twice: the bf16 student's two runs differ on 7 of 382 dev verdicts and their pass counts by
1. Every run, metric and per-category table is in [Results](docs/results.md).

## Run it

Tested on one DGX Spark (GB10, 128 GB unified memory) with Docker and GPU access. Gradle needs
JDK 17 or newer and fetches JDK 25 itself. Tlaloc `0.1.0-alpha06` comes from Maven Central.
The models take 77 GiB.

```bash
./gradlew -p examples/brooklyn-eats build      # from the repo root: compile and run the tests
examples/brooklyn-eats/run.sh --quick          # every stage at reduced sizes (about 2 hours)
examples/brooklyn-eats/run.sh                  # every stage at full size
examples/brooklyn-eats/run.sh ingest tools     # selected stages
examples/brooklyn-eats/run.sh verify           # compare everything with manifest.json
```

The full run, with every experiment above, took about 70 hours of machine time. Most of it is
evaluation: 1.5 to 3.7 hours per model and split. [Running Brooklyn
Eats](docs/running.md) lists every stage, its options and its measured time and memory.

## Reproducible by construction

- `manifest.json` pins the data queries and their results, the model commits and every file's
  SHA-256, the seeds, the serving configurations, the Tlaloc version and the runtime
  classpath. It also records each output: database tables, question splits, trajectories,
  training shards, adapters and every evaluation's pass count.
- `run.sh verify` recomputes all of it and names what changed.
- A data snapshot (a release asset) holds the sources that change from day to day, and the
  teacher's sampled trajectories, so a later run rebuilds the same database and trains on the
  same shards.
- A fresh clone with an empty Gradle home matched 60 of the 61 entries after the whole quick
  pipeline. GPU training and serving are not bit-for-bit reproducible, so adapters are reported
  and evaluation passes are compared within the measured spread.

[Reproducibility](docs/reproducibility.md)

## Reference

| Page | What it covers |
|---|---|
| [Running Brooklyn Eats](docs/running.md) | Build, the `run.sh` stages and their status, time and memory of every stage |
| [Data and tools](docs/data-and-tools.md) | Sources and their pinned queries, entity resolution, archived menus, the eight tools and their modes, ingest counts and match precision |
| [Questions and the verifier](docs/tasks-and-verifier.md) | Question kinds and templates, the split, menu ground truth, the verifier's checks and the corrupted references it rejects |
| [Models, serving and training](docs/models-and-training.md) | Pinned models, the agent loop, serving through Triton, trainer and endpoint parity, baseline, teach, LoRA training, distillation, NVFP4 |
| [Results](docs/results.md) | Every evaluation run with its metrics, per-category tables, run-to-run spread, each variant's result |
| [Reproducibility](docs/reproducibility.md) | What the manifest compares, the data snapshot, clean-room runs |
| [Case study](../../docs/case-studies/brooklyn-eats.md) | The arc in a few pages |

The figures are written by `python3 -I examples/brooklyn-eats/docs/charts.py` from the recorded
results.

TwIL-8B is under the webAI Non-Commercial 1.0 licence (research and education only); the
adapter and merged checkpoint this example produces inherit it. Downloaded data, reviews, menus
and model outputs derived from them stay under `build/` and are never committed.
