#!/usr/bin/env bash
# Train a single model on MATH with either GRPO or V-GRPO.
#
# Usage:
#     scripts/train_math.sh grpo   [extra trl flags ...]
#     scripts/train_math.sh vgrpo  [extra trl flags ...]
#
# Defaults are read from configs/qwen25_math_7b_math.yaml. Override any
# flag on the command line; CLI wins over the YAML.
#
# Multi-GPU: launch via `accelerate launch` or `torchrun` instead of `python`.

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 {grpo|vgrpo} [extra args...]" >&2
    exit 2
fi

METHOD="$1"
shift || true

case "$METHOD" in
    grpo|vgrpo) ;;
    *) echo "Unknown method '$METHOD'; expected 'grpo' or 'vgrpo'" >&2; exit 2;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/checkpoints/${METHOD}-math}"

cd "$ROOT"
mkdir -p "$OUTPUT_DIR"

LAUNCHER="${LAUNCHER:-python}"

exec $LAUNCHER scripts/train.py \
    --method "$METHOD" \
    --config "$ROOT/configs/qwen25_math_7b_math.yaml" \
    --output-dir "$OUTPUT_DIR" \
    --run-name "${METHOD}-math-$(date +%Y%m%d-%H%M%S)" \
    "$@"