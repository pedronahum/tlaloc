#!/usr/bin/env bash
# Serve a NemoChonk serving artifact through Triton on the GB10 and probe generation.
#
#   triton/nemochonk_serve.sh <artifactDir> [modelName] [maxContext]
#
# Writes the artifact into a Triton repository beside it, starts the server
# detached, waits for readiness, and runs nemochonk_probe.py. The server is left
# running (stop with: docker rm -f tlaloc-nemochonk). Gradle runs only while no
# server is up.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
ARTIFACT="${1:?usage: nemochonk_serve.sh <artifactDir> [modelName] [maxContext]}"
NAME="${2:-nemochonk}"
REPO="$(dirname "$ARTIFACT")/repository"
PY="${TRITON_CLIENT_PYTHON:-$HOME/.local/venvs/triton-client/bin/python}"
CONTAINER="tlaloc-nemochonk"
LOG="$(dirname "$ARTIFACT")/server.log"

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
cleanup

if [[ ! -f "$REPO/$NAME/config.pbtxt" ]]; then
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$ARTIFACT" -PoutDir="$REPO" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=60000000 -PmaxRequestMicros=0)
fi

export CONTAINER_NAME="$CONTAINER" MODEL_REPOSITORY="$REPO"
# The full model's ~98 GB of weights sit in device memory outside the PJRT pool;
# the pool (KV + activation scratch) must leave room for them on the 128 GB GB10.
export TLALOC_PJRT_MEMORY_FRACTION="${TLALOC_PJRT_MEMORY_FRACTION:-0.12}"
export TLALOC_PJRT_CACHE_DIR="${TLALOC_PJRT_CACHE_DIR:-$(dirname "$ARTIFACT")/pjrt-cache}"
export TLALOC_COMPILE_THREADS="${TLALOC_COMPILE_THREADS:-2}"
"$HERE/run_server.sh" --detach >"$LOG" 2>&1
for i in $(seq 1 180); do
  if curl -sf "localhost:${HTTP_PORT:-8000}/v2/health/ready" >/dev/null 2>&1; then
    echo "READY after $((i * 5))s"; break
  fi
  sleep 5
  if [[ "$i" == 180 ]]; then echo "server not ready; tail of $LOG:" >&2; tail -40 "$LOG" >&2; exit 1; fi
done
grep -ao "uploaded [0-9]* weights.*" "$LOG" | head -1 || true

cd "$HERE"
"$PY" nemochonk_probe.py --model "$NAME" --max-new "${MAX_NEW:-16}"
echo "serving; stop with: docker rm -f $CONTAINER"