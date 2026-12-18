#!/usr/bin/env bash
# Slices 2+4 of the dense-perf arc: one variant at a time, certified against the
# current best config's own greedy output (>=95% token agreement) and, where an
# oracle exists, the full gate; then timed at x1.
#
#   triton/dense_perf_variants.sh <sabi-w4a4|q38-w4a4|twil-attnfp8|ripple-attnfp8>
#
# sabi-w4a4 / q38-w4a4: W4A4 prefill (-PprefillActQuant=projections), the lever
# TwIL already ships. twil-attnfp8 / ripple-attnfp8: FP8 attention projections
# (-PattentionQuant=fp8), the bytes left after NVFP4 MLP + FP8 KV.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
KEY="${1:?usage: dense_perf_variants.sh <key>}"
A="$HOME/.cache/tlaloc-artifacts"
T="$ROOT/.qwen/tmp/sabi-noema-1.5"
DIR="$A/dense-var-$KEY"
OUT="$ROOT/build/dense-sweep/$KEY"
NAME="$KEY"
CONTAINER="tlaloc-dense-var-$KEY"
PY="$HOME/.local/venvs/triton-client/bin/python"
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

BASE=""; CKPT=""; FLAGS=(); SPEC=0; ORACLE=""; BAND="1.0"
case "$KEY" in
  sabi-w4a4)
    BASE=sabi; CKPT="$(snap sabicap/sabi-noema-1.5)"; ORACLE="$T/oracle-sabi-nvfp4/oracle.json"; BAND=2.5
    FLAGS=(-PweightQuant=nvfp4 -PkvDtype=fp8 -PstateSlots=5 -PprefillActQuant=projections)
    ;;
  q38-w4a4)
    BASE=q38; CKPT="$(snap Qwen/Qwen3.8-27B)"; ORACLE="$T/oracle-q38-nvfp4/oracle.json"; BAND=2.5; SPEC=1
    FLAGS=(-PweightQuant=nvfp4 -PmtpDraftTokens=3 -PmtpVerifyDrafts=3 -PstateSlots=5 -PprefillActQuant=projections)
    ;;
  twil-attnfp8)
    BASE=twil; CKPT="$(snap webAI-Official/TwIL-8B)"; SPEC=0
    FLAGS=(-PweightQuant=nvfp4 -PattentionQuant=fp8 -PkvDtype=fp8 -PstateSlots=5 -PprefillActQuant=projections)
    ;;
  ripple-attnfp8)
    BASE=ripple; CKPT="$(snap ricursiveAI/Ripple-65B-Preview-NVFP4)"; SPEC=1
    FLAGS=(-PdraftCkptDir="$(snap ricursiveAI/Ripple-65B-Preview-DFlash2)" -PweightQuant=nvfp4 -PattentionQuant=fp8
           -PkvDtype=fp8 -PmtpDraftTokens=15 -PmtpVerifyDrafts=3,7 -PstateSlots=17 -PprefillActQuant=projections -Psampling=true)
    ;;
  *) echo "unknown key $KEY" >&2; exit 2 ;;
esac
MODE=step
case "$KEY" in q38*|ripple*) MODE=stream ;; esac
VOCAB="$(python3 -c "import json,sys; c=json.load(open(sys.argv[1])); print(c.get('text_config',c)['vocab_size'])" "$CKPT/config.json")"
PROMPTS="$ORACLE"
if [[ -z "$PROMPTS" ]]; then
  # No oracle for this family: render the two fixed chat prompts with the
  # model's own tokenizer.
  PROMPTS="$OUT/prompts.json"
  PYTHONPATH="$HOME/.local/venvs/qwen4-overlay" "$HOME/.local/venvs/vllm/bin/python" - "$CKPT" "$PROMPTS" <<'EOF'
import json, sys
from collections.abc import Mapping
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
prompts = ["What is the capital of France? Answer in one word.",
           "Write a Python function that returns the n-th Fibonacci number."]
out = {"prompts": []}
for p in prompts:
    ids = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True)
    if isinstance(ids, Mapping):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    out["prompts"].append({"promptTokens": ids})
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("prompts rendered", flush=True)
EOF
fi

if [[ ! -f "$DIR/artifact/tlaloc-serving.json" ]]; then
  mkdir -p "$DIR"
  (cd "$ROOT" && ./gradlew -q :maestro:exportHfServingArtifact \
    -PckptDir="$CKPT" -PoutDir="$DIR/artifact" -PmodelName="$NAME" \
    -PmaxBatch=1 -PmaxContext=2048 -PcontextLadder=512,2048 -PprefillChunk=512 \
    -PnumBlocks=160 -PweightDType=bf16 -PcudaKernels=true -PexportHeap=24g "${FLAGS[@]}")
fi
if [[ ! -f "$DIR/repository/$NAME/config.pbtxt" ]]; then
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$DIR/artifact" -PoutDir="$DIR/repository" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=600000000 -PmaxRequestMicros=0)
fi
# servedSloBench streams: it needs a decoupled repository of the same artifact.
if [[ ! -f "$DIR/rep-decoupled/$NAME/config.pbtxt" ]]; then
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$DIR/artifact" -PoutDir="$DIR/rep-decoupled" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=600000000 -PmaxRequestMicros=0 -Pdecoupled=true)
fi

cleanup() { docker rm -f "$CONTAINER" "tlaloc-dense-base-$BASE" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

serve() {  # serve <container> <repository> <logfile>
  CONTAINER_NAME="$1" MODEL_REPOSITORY="$2" \
  TLALOC_PJRT_MEMORY_FRACTION=0.35 TLALOC_PJRT_CACHE_DIR="$DIR/pjrt-cache-$1" TLALOC_COMPILE_THREADS=4 \
    "$HERE/run_server.sh" --detach >"$3" 2>&1
  for i in $(seq 1 240); do
    curl -sf "localhost:${HTTP_PORT:-8000}/v2/health/ready" >/dev/null 2>&1 && return 0
    sleep 5
  done
  echo "server $1 not ready; see $3" >&2; return 1
}

# Reference: the current best config's own greedy ids.
serve "tlaloc-dense-base-$BASE" "$A/dense-sweep-$BASE/repository" "$OUT/base-server.log"
SPECFLAG=""; (( SPEC )) && SPECFLAG="--speculative"
"$PY" "$HERE/dense_ids.py" dump "localhost:${HTTP_PORT:-8000}" "$BASE-sweep" "$OUT/base-ids.json" --oracle "$PROMPTS" $SPECFLAG
docker rm -f "tlaloc-dense-base-$BASE" >/dev/null 2>&1 || true

# Variant.
serve "$CONTAINER" "$DIR/repository" "$OUT/server.log"
"$PY" "$HERE/dense_ids.py" dump "localhost:${HTTP_PORT:-8000}" "$NAME" "$OUT/var-ids.json" --oracle "$PROMPTS" $SPECFLAG
"$PY" "$HERE/dense_ids.py" compare "$OUT/base-ids.json" "$OUT/var-ids.json" | tee "$OUT/agreement.txt"

if [[ -n "$ORACLE" ]]; then
  GATEARGS=(--margin "$BAND" --gap "$BAND"); (( SPEC )) && GATEARGS+=(--speculative)
  ORACLE="$ORACLE" GATE_DIR="$DIR" MODEL_NAME="$NAME" CONTAINER_NAME="$CONTAINER" \
    bash "$HERE/sabi_noema_gate.sh" "${GATEARGS[@]}" > "$OUT/gate.log" 2>&1 && echo "gate PASSED" || echo "gate rc=$? (see $OUT/gate.log)"
fi

# Timing needs the decoupled repository (servedSloBench streams).
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
serve "$CONTAINER" "$DIR/rep-decoupled" "$OUT/server-decoupled.log"
(cd "$ROOT" && ./gradlew -q :maestro:servedSloBench \
  --args="localhost:8001 $NAME http=localhost:8000 maxId=$VOCAB concurrency=1 rounds=3 promptTokens=64 maxNew=24 mode=$MODE json=$OUT/timing.json") \
  | tee "$OUT/timing.txt"
echo "VARIANT $KEY DONE"
