#!/usr/bin/env bash
# The Sabi-Noema-1.5 serving gate: export the released bf16 checkpoint (the
# LoopRes core's second pass and its pools included), serve it through Triton,
# and require the transformers-driven oracle's greedy ids (sabi_noema_checks.py:
# the oracle is bf16, a reference for the tokens, not the logits). The timing it
# prints is the first decode measurement on the real weights.
#
#   triton/sabi_noema_gate.sh
#
# Environment:
#   CKPT      [the HF cache snapshot]   the released checkpoint
#   ORACLE    [~/.cache/tlaloc-checkpoints/sabi-noema-1.5/oracle.json]
#             harness/python/sabi_noema_real_oracle.py's output
#   GATE_DIR  [~/.cache/tlaloc-artifacts/sabi-noema-1.5]  artifact + repository
#   TRITON_CLIENT_PYTHON  a python with tritonclient[all]
#   CUDA_KERNELS  [true]  the fused attention/GDN kernels; false for XLA's forms
#   REEXPORT=1            export again even if the repository exists
#
# Gradle runs only while no server is up; the server is stopped on exit.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CKPT="${CKPT:-$(echo "$HOME"/.cache/huggingface/hub/models--sabicap--sabi-noema-1.5/snapshots/* | awk '{print $1}')}"
ORACLE="${ORACLE:-$HOME/.cache/tlaloc-checkpoints/sabi-noema-1.5/oracle.json}"
GATE_DIR="${GATE_DIR:-$HOME/.cache/tlaloc-artifacts/sabi-noema-1.5}"
PY="${TRITON_CLIENT_PYTHON:-$HOME/.local/venvs/triton-client/bin/python}"
NAME="${MODEL_NAME:-sabi-noema}"
CONTAINER="${CONTAINER_NAME:-tlaloc-sabi-noema-gate}"
LOG="$GATE_DIR/server.log"

[[ -f "$ORACLE" ]] || { echo "no oracle at $ORACLE; run harness/python/sabi_noema_real_oracle.py first" >&2; exit 1; }
[[ -f "$CKPT/config.json" ]] || { echo "no checkpoint at $CKPT" >&2; exit 1; }
[[ -f "$CKPT/loopres_adapter/adapter_config.json" ]] || { echo "$CKPT has no loopres_adapter side-car" >&2; exit 1; }

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

if [[ "${REEXPORT:-}" == 1 || ! -f "$GATE_DIR/repository/$NAME/config.pbtxt" ]]; then
  mkdir -p "$GATE_DIR"
  (cd "$ROOT" && ./gradlew -q :maestro:exportHfServingArtifact \
    -PckptDir="$CKPT" -PoutDir="$GATE_DIR/artifact" \
    -PmodelName=sabicap/sabi-noema-1.5 \
    -PmaxBatch=1 -PmaxContext=2048 -PcontextLadder=512,2048 -PprefillChunk=512 \
    -PnumBlocks=160 -PweightDType=bf16 -PstateSlots=2 \
    -PcudaKernels="${CUDA_KERNELS:-true}" -PexportHeap=16g)
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$GATE_DIR/artifact" -PoutDir="$GATE_DIR/repository" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=60000000 -PmaxRequestMicros=0)
fi

# Weights (51 GB bf16) sit outside the pool; the pool holds the KV and state
# pools (the LoopRes second pass's included) and the executions' temporaries.
export CONTAINER_NAME="$CONTAINER" MODEL_REPOSITORY="$GATE_DIR/repository"
export TLALOC_PJRT_MEMORY_FRACTION="${TLALOC_PJRT_MEMORY_FRACTION:-0.35}"
export TLALOC_PJRT_CACHE_DIR="${TLALOC_PJRT_CACHE_DIR:-$GATE_DIR/pjrt-cache}"
"$HERE/run_server.sh" --detach >"$LOG" 2>&1
for i in $(seq 1 120); do
  if curl -sf "localhost:${HTTP_PORT:-8000}/v2/health/ready" >/dev/null 2>&1; then break; fi
  sleep 5
  if [[ "$i" == 120 ]]; then echo "server not ready; tail of $LOG:" >&2; tail -30 "$LOG" >&2; exit 1; fi
done
grep -ao "uploaded [0-9]* weights.*" "$LOG" | head -1 || true

"$PY" "$HERE/sabi_noema_checks.py" --model "$NAME" --fixture "$ORACLE" --repeat 3 "$@"
echo "== negative control (must fail)"
if "$PY" "$HERE/sabi_noema_checks.py" --model "$NAME" --fixture "$ORACLE" --perturb --repeat 0 "$@" >"$GATE_DIR/negative.log" 2>&1; then
  echo "FAIL: the gate passed with wrong expected ids" >&2; cat "$GATE_DIR/negative.log" >&2; exit 1
fi
echo "negative control failed as it must"
echo "GATE PASSED"
