#!/usr/bin/env bash
# Slice 1 of the dense-perf arc: concurrency and long-context sweeps for the
# best certified config of each slow dense model.
#
#   triton/dense_perf_sweep.sh <sabi|q38|ripple|twil>
#
# Exports the sweep artifact if missing (maxBatch 4, 2K/8K/33K ladder), serves
# it, and runs :maestro:servedSloBench: concurrency 1/2/4 at 128-token prompts,
# then 8K and 32K prompts at one sequence. Results: build/dense-sweep/<key>/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
KEY="${1:?usage: dense_perf_sweep.sh <sabi|q38|ripple|twil>}"
A="$HOME/.cache/tlaloc-artifacts"
DIR="$A/dense-sweep-$KEY"
OUT="$ROOT/build/dense-sweep/$KEY"
NAME="$KEY-sweep"
CONTAINER="tlaloc-dense-sweep-$KEY"
mkdir -p "$OUT"

snap() {
  local d
  for d in "$HOME/.cache/huggingface/hub/models--${1//\//--}"/snapshots/*; do
    [[ -f "$d/config.json" ]] && { echo "$d"; return; }
  done
  d="$HOME/.cache/tlaloc-checkpoints/${1//\//__}"
  [[ -f "$d/config.json" ]] && { echo "$d"; return; }
  echo "no cached snapshot of $1" >&2; return 1
}

CKPT=""; FLAGS=()
case "$KEY" in
  sabi)
    CKPT="$(snap sabicap/sabi-noema-1.5)"
    FLAGS=(-PweightQuant=nvfp4 -PkvDtype=fp8 -PstateSlots=5)
    ;;
  q38)
    CKPT="$(snap Qwen/Qwen3.8-27B)"
    FLAGS=(-PweightQuant=nvfp4 -PmtpDraftTokens=3 -PmtpVerifyDrafts=3 -PstateSlots=20)
    ;;
  ripple)
    CKPT="$(snap ricursiveAI/Ripple-65B-Preview-NVFP4)"
    FLAGS=(-PdraftCkptDir="$(snap ricursiveAI/Ripple-65B-Preview-DFlash2)" -PweightQuant=nvfp4 -PattentionQuant=none
           -PkvDtype=fp8 -PmtpDraftTokens=15 -PmtpVerifyDrafts=3,7 -PstateSlots=68 -PprefillActQuant=projections -Psampling=true)
    ;;
  twil)
    CKPT="$(snap webAI-Official/TwIL-8B)"
    FLAGS=(-PweightQuant=nvfp4 -PattentionQuant=none -PkvDtype=fp8 -PstateSlots=5 -PprefillActQuant=projections)
    ;;
  *) echo "unknown key $KEY" >&2; exit 2 ;;
esac
MODE=step
case "$KEY" in q38*|ripple*) MODE=stream ;; esac
VOCAB="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['text_config']['vocab_size'] if 'text_config' in json.load(open(sys.argv[1])) else json.load(open(sys.argv[1]))['vocab_size'])" "$CKPT/config.json")"

if [[ ! -f "$DIR/artifact/tlaloc-serving.json" ]]; then
  mkdir -p "$DIR"
  (cd "$ROOT" && ./gradlew -q :maestro:exportHfServingArtifact \
    -PckptDir="$CKPT" -PoutDir="$DIR/artifact" -PmodelName="$NAME" \
    -PmaxBatch=4 -PmaxContext=33792 -PcontextLadder=2048,8192,33792 -PprefillChunk=512 \
    -PnumBlocks=8576 -PweightDType=bf16 -PcudaKernels=true -PexportHeap=24g "${FLAGS[@]}")
fi
if [[ ! -f "$DIR/repository/$NAME/config.pbtxt" ]] || ! grep -q "decoupled: true" "$DIR/repository/$NAME/config.pbtxt"; then
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$DIR/artifact" -PoutDir="$DIR/repository" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=600000000 -PmaxRequestMicros=0 -Pdecoupled=true)
fi

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup
export CONTAINER_NAME="$CONTAINER" MODEL_REPOSITORY="$DIR/repository"
export TLALOC_PJRT_MEMORY_FRACTION="${TLALOC_PJRT_MEMORY_FRACTION:-0.45}"
export TLALOC_PJRT_CACHE_DIR="$DIR/pjrt-cache" TLALOC_COMPILE_THREADS=4
"$HERE/run_server.sh" --detach >"$OUT/server.log" 2>&1
for i in $(seq 1 240); do
  curl -sf "localhost:${HTTP_PORT:-8000}/v2/health/ready" >/dev/null 2>&1 && break
  sleep 5
  if [[ "$i" == 240 ]]; then echo "server not ready; see $OUT/server.log" >&2; exit 1; fi
done

bench() {
  local name="$1"; shift
  (cd "$ROOT" && ./gradlew -q :maestro:servedSloBench \
    --args="localhost:8001 $NAME http=localhost:8000 maxId=$VOCAB $* json=$OUT/$name.json") \
    | tee "$OUT/$name.txt"
}
bench concurrency "concurrency=1,2,4 rounds=2 promptTokens=128 maxNew=32 mode=$MODE"
bench ctx8192 "concurrency=1 rounds=1 promptTokens=8192 maxNew=32 mode=step responseTimeoutMs=600000"
bench ctx32768 "concurrency=1 rounds=1 promptTokens=32768 maxNew=16 mode=$MODE responseTimeoutMs=600000"
echo "SWEEP $KEY DONE"
