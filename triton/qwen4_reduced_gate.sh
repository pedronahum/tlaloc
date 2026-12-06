#!/usr/bin/env bash
# The Qwen4 correctness gate (docs/work-log/qwen4-perf-plan.md part 1): export
# the reduced-depth copy of the released Qwen4-35B-A3B-FP8 weights, serve it
# through Triton, and require transformers' greedy ids (fixture_checks.py
# --ids-only: the oracle is bf16, a reference for the tokens, not the logits).
# The timing it prints is the first decode measurement on the real weights.
#
#   triton/qwen4_reduced_gate.sh
#
# Environment:
#   REDUCED   [~/.cache/tlaloc-checkpoints/qwen4-reduced-4l]  the harness's out
#             dir: checkpoint/ (the subset as stored) and oracle.json
#   GATE_DIR  [~/.cache/tlaloc-artifacts/qwen4-reduced-4l]    artifact + repository
#   TRITON_CLIENT_PYTHON  a python with tritonclient[all] (cuda-python 12.x)
#   REEXPORT=1            export again even if the repository exists
#
# Gradle runs only while no server is up; the server is stopped on exit.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
REDUCED="${REDUCED:-$HOME/.cache/tlaloc-checkpoints/qwen4-reduced-4l}"
GATE_DIR="${GATE_DIR:-$HOME/.cache/tlaloc-artifacts/qwen4-reduced-4l}"
PY="${TRITON_CLIENT_PYTHON:-python3}"
NAME="qwen4-reduced"
CONTAINER="tlaloc-qwen4-gate"
LOG="$GATE_DIR/server.log"

[[ -f "$REDUCED/oracle.json" ]] || { echo "no oracle at $REDUCED/oracle.json; run harness/python/qwen4_reduced_oracle.py first" >&2; exit 1; }
[[ -f "$REDUCED/checkpoint/config.json" ]] || { echo "no reduced checkpoint at $REDUCED/checkpoint" >&2; exit 1; }

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

if [[ "${REEXPORT:-}" == 1 || ! -f "$GATE_DIR/repository/$NAME/config.pbtxt" ]]; then
  mkdir -p "$GATE_DIR"
  (cd "$ROOT" && ./gradlew -q :maestro:exportHfServingArtifact \
    -PckptDir="$REDUCED/checkpoint" -PoutDir="$GATE_DIR/artifact" \
    -PmodelName=Qwen/Qwen4-35B-A3B-FP8-reduced4l \
    -PmaxBatch=1 -PmaxContext=128 -PweightDType=bf16 -PstateSlots=1 \
    -PcudaKernels=true -PexportHeap=16g)
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$GATE_DIR/artifact" -PoutDir="$GATE_DIR/repository" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=60000000 -PmaxRequestMicros=0)
fi

# The PLE table's bf16 fusion autotunes inside the pool: the fraction must hold
# it once (the README's Flash-Next note). Weights sit outside the pool.
export CONTAINER_NAME="$CONTAINER" MODEL_REPOSITORY="$GATE_DIR/repository"
export TLALOC_PJRT_MEMORY_FRACTION="${TLALOC_PJRT_MEMORY_FRACTION:-0.5}"
export TLALOC_PJRT_CACHE_DIR="${TLALOC_PJRT_CACHE_DIR:-$GATE_DIR/pjrt-cache}"
"$HERE/run_server.sh" --detach >"$LOG" 2>&1
for i in $(seq 1 120); do
  if curl -sf "localhost:${HTTP_PORT:-8000}/v2/health/ready" >/dev/null 2>&1; then break; fi
  sleep 5
  if [[ "$i" == 120 ]]; then echo "server not ready; tail of $LOG:" >&2; tail -30 "$LOG" >&2; exit 1; fi
done
grep -ao "uploaded [0-9]* weights.*" "$LOG" | head -1 || true

"$PY" "$HERE/fixture_checks.py" --model "$NAME" --fixture "$REDUCED/oracle.json" --ids-only --repeat 3
echo "== negative control (must fail)"
if "$PY" "$HERE/fixture_checks.py" --model "$NAME" --fixture "$REDUCED/oracle.json" --ids-only --perturb --repeat 0 >"$GATE_DIR/negative.log" 2>&1; then
  echo "FAIL: the gate passed with wrong expected ids" >&2; cat "$GATE_DIR/negative.log" >&2; exit 1
fi
echo "negative control failed as it must"
echo "GATE PASSED"
