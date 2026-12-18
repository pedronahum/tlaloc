#!/usr/bin/env bash
# Slice 3 of the dense-perf arc: MATH-500 quality of the NVFP4 configs over the
# Kotlin endpoint (the TwIL-NVFP4 precedent: a quality benchmark, not a token
# gate, certifies a quantized model). 50 questions, concurrency 4.
#
#   triton/dense_quality.sh <sabi|q38>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
KEY="${1:?usage: dense_quality.sh <sabi|q38>}"
A="$HOME/.cache/tlaloc-artifacts"
DIR="$A/dense-sweep-$KEY"
OUT="$ROOT/build/dense-sweep/$KEY-quality${QUAL_TAG:-}"
NAME="$KEY-sweep"
CONTAINER="tlaloc-quality-$KEY"
DATA="$HOME/.cache/tlaloc-checkpoints/eval/MATH-500/test.jsonl"
mkdir -p "$OUT"

snap() {
  local d
  for d in "$HOME/.cache/huggingface/hub/models--${1//\//--}"/snapshots/*; do
    [[ -f "$d/config.json" ]] && { echo "$d"; return; }
  done
  echo "no cached snapshot of $1" >&2; return 1
}
case "$KEY" in
  sabi) CKPT="$(snap sabicap/sabi-noema-1.5)"; MAXTOK=4096 ;;
  q38) CKPT="$(snap Qwen/Qwen3.8-27B)"; MAXTOK=4096 ;;
  twil-attnfp8)
    CKPT="$(snap webAI-Official/TwIL-8B)"; MAXTOK=14000
    DIR="$A/dense-var-twil-attnfp8"; NAME="twil-attnfp8"
    ;;
  sabi-dflash)
    CKPT="$(snap sabicap/sabi-noema-1.5)"; MAXTOK=8192
    DIR="$A/dense-var-sabi-dflash"; NAME="sabi-dflash"
    ;;
  *) echo "unknown key $KEY" >&2; exit 2 ;;
esac
MAXTOK="${MAXTOK_OVERRIDE:-$MAXTOK}"

# The endpoint streams: it needs a decoupled repository.
if [[ ! -f "$DIR/rep-decoupled/$NAME/config.pbtxt" ]]; then
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$DIR/artifact" -PoutDir="$DIR/rep-decoupled" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=600000000 -PmaxRequestMicros=0 -Pdecoupled=true)
fi
(cd "$ROOT" && ./gradlew -q :endpoint:installEndpoint)

cleanup() {
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  [[ -f "$OUT/endpoint.pid" ]] && kill "$(cat "$OUT/endpoint.pid")" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup

CONTAINER_NAME="$CONTAINER" MODEL_REPOSITORY="$DIR/rep-decoupled" \
TLALOC_PJRT_MEMORY_FRACTION=0.45 TLALOC_PJRT_CACHE_DIR="$DIR/pjrt-cache" TLALOC_COMPILE_THREADS=4 \
  "$HERE/run_server.sh" --detach >"$OUT/server.log" 2>&1
for i in $(seq 1 240); do
  curl -sf "localhost:${HTTP_PORT:-8000}/v2/health/ready" >/dev/null 2>&1 && break
  sleep 5
  if [[ "$i" == 240 ]]; then echo "server not ready" >&2; exit 1; fi
done

setsid nohup "$ROOT/endpoint/build/endpoint/bin/tlaloc-endpoint" \
  --model "$NAME" --tokenizer "$CKPT" --triton "localhost:${GRPC_PORT:-8001}" --port 8100 \
  >"$OUT/endpoint.log" 2>&1 &
echo $! > "$OUT/endpoint.pid"
for i in $(seq 1 60); do
  curl -sf localhost:8100/health >/dev/null 2>&1 && break
  sleep 2
  if [[ "$i" == 60 ]]; then echo "endpoint not ready; see $OUT/endpoint.log" >&2; exit 1; fi
done

(cd "$ROOT" && ./gradlew -q :maestro:servedChatEval \
  --args="http://localhost:8100 $NAME math500 $DATA $OUT/results.jsonl 50 4 $MAXTOK") \
  | tee "$OUT/eval.txt"
echo "QUALITY $KEY DONE"
