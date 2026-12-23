#!/usr/bin/env bash
# Run the 65-op Tlaloc (MetalHLO) vs MLX comparison benchmark on Apple Silicon.
#
# Usage:
#   scripts/mlx-comparison.sh [--opt O2|O3] [--quick] [--mlx-json FILE] [--output FILE]
#
# If --mlx-json is omitted, the script automatically collects a live MLX baseline
# using either a sibling MetalHLO `mlx-comparison` release binary or Python `mlx`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OPT="${TLALOC_MLX_OPT:-O3}"
QUICK=""
MLX_JSON=""
OUTPUT="$ROOT/benchmarks/build/tlaloc-vs-mlx-${OPT}.json"
CATEGORY=""
FILTER=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --opt) OPT="$2"; shift 2 ;;
    --quick|-q) QUICK="1"; shift ;;
    --mlx-json) MLX_JSON="$2"; shift 2 ;;
    --output|-o) OUTPUT="$2"; shift 2 ;;
    --category|-c) CATEGORY="$2"; shift 2 ;;
    --filter|-f) FILTER="$2"; shift 2 ;;
    *) FILTER="$1"; shift ;;
  esac
done

mkdir -p "$(dirname "$OUTPUT")"

if [[ -z "$MLX_JSON" ]]; then
  MLX_JSON="$ROOT/benchmarks/build/mlx-baseline.json"
  SWIFT_BIN="$ROOT/../MetalHLO/.build/arm64-apple-macosx/release/mlx-comparison"
  if [[ -x "$SWIFT_BIN" ]]; then
    echo "Collecting live MLX baseline via MetalHLO mlx-comparison..."
    EXTRA=()
    [[ -n "$QUICK" ]] && EXTRA+=("-q")
    [[ -n "$CATEGORY" ]] && EXTRA+=("-c" "$CATEGORY")
    [[ -n "$FILTER" ]] && EXTRA+=("-f" "$FILTER")
    "$SWIFT_BIN" "-${OPT}" "${EXTRA[@]}" -o "$MLX_JSON"
  else
    echo "Collecting live MLX baseline via harness/python/run_mlx_bench.py..."
    EXTRA=()
    [[ -n "$QUICK" ]] && EXTRA+=("--quick")
    [[ -n "$CATEGORY" ]] && EXTRA+=("--category" "$CATEGORY")
    [[ -n "$FILTER" ]] && EXTRA+=("--filter" "$FILTER")
    python3 "$ROOT/harness/python/run_mlx_bench.py" "${EXTRA[@]}" --output "$MLX_JSON"
  fi
fi

TLALOC_MLX_OPT="$OPT" \
TLALOC_MLX_QUICK="$QUICK" \
TLALOC_MLX_CATEGORY="$CATEGORY" \
TLALOC_MLX_FILTER="$FILTER" \
TLALOC_MLX_BASELINE="$MLX_JSON" \
TLALOC_MLX_OUT="$OUTPUT" \
  "$ROOT/gradlew" -p "$ROOT" :benchmarks:mlxComparison
