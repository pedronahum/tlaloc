#!/usr/bin/env bash
# The Sabi-Noema-1.5 concurrency and long-context sweeps: export the int8
# artifact at maxBatch 4 with a 2K/8K/32K context ladder, serve it, and run
# :maestro:servedSloBench (closed loop, p99 TPOT/TTFT) over a concurrency
# ladder at a short prompt and over long prompts at one sequence.
#
#   triton/sabi_noema_sweep.sh
#
# Environment:
#   CKPT      [the HF cache snapshot]   the released checkpoint
#   SWEEP_DIR [~/.cache/tlaloc-artifacts/sabi-noema-1.5-sweep]
#   REEXPORT=1  export again even if the repository exists
#
# The server is stopped on exit. Results: $SWEEP_DIR/slo-*.json.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CKPT="${CKPT:-$(echo "$HOME"/.cache/huggingface/hub/models--sabicap--sabi-noema-1.5/snapshots/* | awk '{print $1}')}"
SWEEP_DIR="${SWEEP_DIR:-$HOME/.cache/tlaloc-artifacts/sabi-noema-1.5-sweep}"
NAME="sabi-noema-sweep"
CONTAINER="tlaloc-sabi-noema-sweep"
LOG="$SWEEP_DIR/server.log"

[[ -f "$CKPT/config.json" ]] || { echo "no checkpoint at $CKPT" >&2; exit 1; }

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

if [[ "${REEXPORT:-}" == 1 || ! -f "$SWEEP_DIR/artifact/tlaloc-serving.json" ]]; then
  mkdir -p "$SWEEP_DIR"
  # 4 sequences x 33K context / 16-token pages = 8448 pages, plus the padding
  # page and slack; the f32 KV of the 16 attention layers (8 per pass) is ~36 GB.
  # The top bucket must cover prompt + generation (32768 + 16), not just the prompt.
  (cd "$ROOT" && ./gradlew -q :maestro:exportHfServingArtifact \
    -PckptDir="$CKPT" -PoutDir="$SWEEP_DIR/artifact" \
    -PmodelName=sabicap/sabi-noema-1.5 \
    -PmaxBatch=4 -PmaxContext=33792 -PcontextLadder=2048,8192,33792 -PprefillChunk=512 \
    -PnumBlocks=8576 -PweightDType=bf16 -PweightQuant=int8 -PstateSlots=5 \
    -PcudaKernels=true -PexportHeap=16g)
fi
if [[ "${REEXPORT:-}" == 1 || ! -f "$SWEEP_DIR/repository/$NAME/config.pbtxt" ]]; then
  # servedSloBench streams through TritonClient: the model must be decoupled.
  # The idle timeout must outlast the longest prefill (32K takes ~2 min):
  # Triton counts a sequence idle while the backend holds its request.
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$SWEEP_DIR/artifact" -PoutDir="$SWEEP_DIR/repository" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=600000000 -PmaxRequestMicros=0 -Pdecoupled=true)
fi

# int8 weights (~26 GB) outside the pool; the pool holds the KV (~35 GB at full
# occupancy), the state slots and the executions' temporaries.
export CONTAINER_NAME="$CONTAINER" MODEL_REPOSITORY="$SWEEP_DIR/repository"
export TLALOC_PJRT_MEMORY_FRACTION="${TLALOC_PJRT_MEMORY_FRACTION:-0.45}"
export TLALOC_PJRT_CACHE_DIR="${TLALOC_PJRT_CACHE_DIR:-$SWEEP_DIR/pjrt-cache}"
"$HERE/run_server.sh" --detach >"$LOG" 2>&1
for i in $(seq 1 240); do
  if curl -sf "localhost:${HTTP_PORT:-8000}/v2/health/ready" >/dev/null 2>&1; then break; fi
  sleep 5
  if [[ "$i" == 240 ]]; then echo "server not ready; tail of $LOG:" >&2; tail -30 "$LOG" >&2; exit 1; fi
done
grep -ao "uploaded [0-9]* weights.*" "$LOG" | head -1 || true

mkdir -p "$SWEEP_DIR/slo"
bench() {  # bench <json-name> <bench-args...>
  local out="$1"; shift
  (cd "$ROOT" && ./gradlew -q :maestro:servedSloBench --args="localhost:8001 $NAME http=localhost:8000 $* json=$SWEEP_DIR/slo/$out.json") \
    | tee "$SWEEP_DIR/slo/$out.txt"
}

PHASES="${BENCHES:-concurrency ctx8192 ctx32768}"
echo "== concurrency ladder, 128-token prompts, 32 new tokens"
if [[ "$PHASES" == *concurrency* ]]; then
  bench concurrency "concurrency=1,2,4 rounds=2 promptTokens=128 maxNew=32 mode=step"
fi
echo "== long context, one sequence, 32 new tokens"
if [[ "$PHASES" == *ctx8192* ]]; then
  bench ctx8192 "concurrency=1 rounds=2 promptTokens=8192 maxNew=32 mode=step"
fi
if [[ "$PHASES" == *ctx32768* ]]; then
  bench ctx32768 "concurrency=1 rounds=1 promptTokens=32768 maxNew=16 mode=step responseTimeoutMs=600000"
fi
echo "SWEEPS DONE; results in $SWEEP_DIR/slo/"
