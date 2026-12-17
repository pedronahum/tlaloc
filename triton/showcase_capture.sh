#!/usr/bin/env bash
# Capture one model for the Models-page showcase, end to end:
# export the artifact if missing, serve it under an nsys capture (profile.sh,
# idle-GPU gated), build the Kernel Visualizer report, screenshot its
# "where all the kernels go" map, and extract the card stats.
#
#   triton/showcase_capture.sh <key>
#
# Keys: qwen4 sabi qwen3 tinyllama twil muse qwen38 ripple inkling
# Outputs: docs/images/models/<key>-map.png, build/showcase/<key>-stats.json,
#          build/showcase/<key>.html (the interactive report).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
KEY="${1:?usage: showcase_capture.sh <key>}"
PY=~/.local/venvs/vllm/bin/python
CLIENT_PY=~/.local/venvs/triton-client/bin/python
OUT="$ROOT/build/showcase"
mkdir -p "$OUT" "$ROOT/docs/images/models"
ARTROOT="$HOME/.cache/tlaloc-artifacts"

snap() {  # snap <org/name>: first cached snapshot with a config.json
  local d
  for d in "$HOME/.cache/huggingface/hub/models--${1//\//--}"/snapshots/*; do
    [[ -f "$d/config.json" ]] && { echo "$d"; return; }
  done
  d="$HOME/.cache/tlaloc-checkpoints/${1//\//__}"
  [[ -f "$d/config.json" ]] && { echo "$d"; return; }
  echo "no cached snapshot of $1" >&2; return 1
}

CKPT=""; DRAFT=""; NAME="$KEY"; EXPORT_ARGS=(); PROFILE=1; VIZ_PROFILES=()
case "$KEY" in
  qwen4)
    # The v17 repository is decoupled (endpoint streaming); profile.sh's client
    # needs a plain one. Reuse its artifact through a symlink, export our own
    # non-decoupled repository beside it.
    DIR="$ARTROOT/showcase-qwen4"; NAME="qwen4"
    mkdir -p "$DIR"
    [[ -e "$DIR/artifact" ]] || ln -s "$ARTROOT/qwen4-dflash2-v17/artifact" "$DIR/artifact"
    ;;
  sabi)
    DIR="$ARTROOT/sabi-noema-1.5-int8"; NAME="sabi-noema-int8"
    ;;
  qwen3)
    CKPT="$(snap Qwen/Qwen3-0.6B)"; DIR="$ARTROOT/showcase-qwen3"
    EXPORT_ARGS=(-PweightDType=bf16 -PmaxBatch=1 -PmaxContext=2048 -PcontextLadder=512,2048 -PprefillChunk=512 -PnumBlocks=160 -PstateSlots=2)
    ;;
  tinyllama)
    CKPT="$(snap TinyLlama/TinyLlama-1.1B-Chat-v1.0)"; DIR="$ARTROOT/showcase-tinyllama"
    EXPORT_ARGS=(-PweightDType=bf16 -PmaxBatch=1 -PmaxContext=2048 -PcontextLadder=512,2048 -PprefillChunk=512 -PnumBlocks=160)
    ;;
  twil)
    CKPT="$(snap webAI-Official/TwIL-8B)"; DIR="$ARTROOT/showcase-twil"
    EXPORT_ARGS=(-PweightDType=bf16 -PmaxBatch=1 -PmaxContext=8192 -PcontextLadder=2048,8192 -PprefillChunk=512 -PnumBlocks=600 -PstateSlots=2)
    ;;
  muse)
    CKPT="$(snap meta-models/Muse-Glimmer-30B)"; DIR="$ARTROOT/showcase-muse"
    EXPORT_ARGS=(-PweightDType=bf16 -PmaxBatch=1 -PmaxContext=8192 -PcontextLadder=2048,8192 -PprefillChunk=512 -PnumBlocks=600 -PstateSlots=2)
    ;;
  qwen38)
    CKPT="$(snap Qwen/Qwen3.8-27B)"; DIR="$ARTROOT/showcase-qwen38"
    EXPORT_ARGS=(-PweightDType=bf16 -PmaxBatch=1 -PmaxContext=8192 -PcontextLadder=2048,8192 -PprefillChunk=512 -PnumBlocks=600 -PstateSlots=2)
    ;;
  ripple)
    CKPT="$(snap ricursiveAI/Ripple-65B-Preview-NVFP4)"; DRAFT="$(snap ricursiveAI/Ripple-65B-Preview-DFlash2)"
    DIR="$ARTROOT/showcase-ripple"
    EXPORT_ARGS=(-PdraftCkptDir="$DRAFT" -PweightDType=bf16 -PweightQuant=nvfp4 -PattentionQuant=none -PkvDtype=fp8
                 -PmtpDraftTokens=15 -PmtpVerifyDrafts=3,7 -PmaxBatch=1 -PmaxContext=8192 -PcontextLadder=8192
                 -PnumBlocks=1200 -PprefillChunk=512 -Psampling=true -PexportHeap=24g)
    ;;
  inkling)
    CKPT="$(snap thinkingmachines/Inkling-2-Mini)"; DIR="$ARTROOT/showcase-inkling"
    ;;
  *) echo "unknown key $KEY" >&2; exit 2 ;;
esac

# 1. Export if the artifact is missing.
if [[ ! -f "$DIR/artifact/tlaloc-serving.json" ]]; then
  mkdir -p "$DIR"
  if [[ "$KEY" == inkling ]]; then
    (cd "$ROOT" && ./gradlew -q -p examples/inkling-chat export --args="$CKPT $DIR/artifact --contexts 2048,8192 --slots 2")
  else
    (cd "$ROOT" && ./gradlew -q :maestro:exportHfServingArtifact \
      -PckptDir="$CKPT" -PoutDir="$DIR/artifact" -PmodelName="$NAME" -PcudaKernels=true -PexportHeap=16g "${EXPORT_ARGS[@]}")
  fi
fi
if [[ ! -f "$DIR/repository/$NAME/config.pbtxt" ]]; then
  (cd "$ROOT" && ./gradlew -q :maestro:exportTritonModel \
    -PartifactDir="$DIR/artifact" -PoutDir="$DIR/repository" -PmodelName="$NAME" \
    -PkvMode=sequence -PmaxSequenceIdleMicros=60000000 -PmaxRequestMicros=0)
fi

# 2. Profile under nsys (idle-GPU gated) unless reusing an existing capture.
# XLA_DUMP=1 writes each compiled program's HLO: without it, compiler-fused
# kernels (the GEMM majority on most models) cannot be attributed to layers
# and the per-layer breakdown collapses to one "Global" bar.
PDIR="$ROOT/triton/build/profile/showcase-$KEY"
if (( PROFILE )) && [[ ! -f "$PDIR/decode_p64_n8.sqlite" ]]; then
  MODE=nsys REPEAT=1 XLA_DUMP=1 OUT_DIR="$PDIR" TRITON_CLIENT_PYTHON="$CLIENT_PY" \
    bash "$HERE/profile.sh" "$DIR" "$NAME" decode:64:8 prefill:512:1
fi
if (( PROFILE )); then
  # Speculative models chain many executions per step; pick the largest (the
  # target verify) unless EXEC overrides.
  if [[ "$KEY" == ripple && -z "${EXEC:-}" ]]; then
    EXEC="$("$PY" - "$PDIR/decode_p64_n8.sqlite" <<'EOF'
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
ks = [(s, e) for s, e in db.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
d2h = [c for c in db.execute("select start, end, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start") if c[2] == 2]
ex, ki = [], 0
for c in d2h:
    win = []
    while ki < len(ks) and ks[ki][0] < c[1]:
        win.append(ks[ki]); ki += 1
    if win: ex.append(sum(e - s for s, e in win))
print(max(range(len(ex)), key=lambda i: ex[i]))
EOF
)"
  fi
  # EXEC selects the capture's execution (speculative models chain many per
  # step; the target verify is the large one — find it in the sqlite).
  VIZ_PROFILES=("profile=Decode-x1:$PDIR/decode_p64_n8.sqlite:$PDIR/xla_dump@type=decode${EXEC:+@exec=$EXEC}"
                "profile=Prefill-512:$PDIR/prefill_p512_n1.sqlite:$PDIR/xla_dump@tokens=512@type=prefill")
fi

# 3. Visualizer report + JSON (the HLO dump attributes fused kernels to layers).
(cd "$ROOT" && ./gradlew -q :maestro:visualizeModel --args="artifact=$DIR/artifact ${VIZ_PROFILES[*]} out=$OUT/$KEY.html json=$OUT/$KEY.json")
rm -rf "$PDIR/xla_dump"

# 4. Screenshot the model map + extract stats, and host the interactive report.
"$PY" "$ROOT/harness/python/showcase_shot.py" "$OUT/$KEY.html" "$ROOT/docs/images/models/$KEY-map.png" "$OUT/$KEY-stats.json"
mkdir -p "$ROOT/docs/viz"
cp "$OUT/$KEY.html" "$ROOT/docs/viz/$KEY.html"

# 5. The showcase artifact is a regenerable intermediate (tens of GB); the
# capture's stats, screenshot and report are kept. Drop it to bound disk use.
if [[ "$DIR" == *"/showcase-"* ]]; then
  rm -rf "$DIR"
fi
echo "CAPTURED $KEY"
