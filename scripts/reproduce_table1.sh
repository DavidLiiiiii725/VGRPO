#!/usr/bin/env bash
# End-to-end reproduction of the paper's MATH per-difficulty table:
#     1. Train GRPO baseline on MATH                     (configs/qwen2_7b_instruct_math.yaml)
#     2. Train V-GRPO on MATH with identical hyperparams (same config)
#     3. Greedy-decode both checkpoints on the MATH test split
#     4. Print per-Level accuracy and the V-GRPO - GRPO Delta
#
# Hardware target: 8x A100 80GB; runtime ~ 24-36 hours total.
# Override OUTPUT_ROOT, CONFIG, or LAUNCHER via the environment.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG:-$ROOT/configs/qwen2_7b_instruct_math.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/checkpoints}"
EVAL_DIR="${EVAL_DIR:-$ROOT/eval}"
LAUNCHER="${LAUNCHER:-python}"
TP="${TP:-1}"

CKPT_GRPO="$OUTPUT_ROOT/grpo-math"
CKPT_VGRPO="$OUTPUT_ROOT/vgrpo-math"
mkdir -p "$EVAL_DIR" "$CKPT_GRPO" "$CKPT_VGRPO"

echo "===== [1/4] Training GRPO baseline on MATH ====="
$LAUNCHER scripts/train.py \
    --method grpo \
    --config "$CONFIG" \
    --output-dir "$CKPT_GRPO" \
    --run-name "grpo-math-$(date +%Y%m%d-%H%M%S)"

echo
echo "===== [2/4] Training V-GRPO on MATH (same hyperparameters) ====="
$LAUNCHER scripts/train.py \
    --method vgrpo \
    --config "$CONFIG" \
    --output-dir "$CKPT_VGRPO" \
    --run-name "vgrpo-math-$(date +%Y%m%d-%H%M%S)"

echo
echo "===== [3/4] Evaluating both on MATH test (greedy, pass@1) ====="
$LAUNCHER scripts/eval.py \
    --ckpt "$CKPT_GRPO"  --dataset math --split test \
    --n-samples 1 --ks 1 --temperature 0.0 --tp "$TP" \
    --output "$EVAL_DIR/grpo_math_test.json"
$LAUNCHER scripts/eval.py \
    --ckpt "$CKPT_VGRPO" --dataset math --split test \
    --n-samples 1 --ks 1 --temperature 0.0 --tp "$TP" \
    --output "$EVAL_DIR/vgrpo_math_test.json"

echo
echo "===== [4/4] V-GRPO vs GRPO on MATH (Table 1 format) ====="
$LAUNCHER scripts/eval.py \
    --diff "$EVAL_DIR/vgrpo_math_test.json" "$EVAL_DIR/grpo_math_test.json" \
    --diff-name-a "V-GRPO" --diff-name-b "GRPO"