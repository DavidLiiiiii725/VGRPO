#!/usr/bin/env bash
# Evaluate one or more checkpoints on MATH (test) and AIME 2024, then print
# a side-by-side diff table so you can read the V-GRPO vs GRPO Delta the same
# way Table 1 in the paper does.
#
# Usage:
#     scripts/eval_all.sh CKPT_GRPO CKPT_VGRPO [n_samples] [k1,k2,...]
#
# Defaults: n_samples=1, ks=1   (i.e. greedy pass@1, the headline number)
#
# Examples:
#     scripts/eval_all.sh checkpoints/grpo-math checkpoints/vgrpo-math
#     scripts/eval_all.sh checkpoints/grpo-math checkpoints/vgrpo-math 8 1,8

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 CKPT_GRPO CKPT_VGRPO [n_samples] [k1,k2,...]" >&2
    exit 2
fi

CKPT_GRPO="$1"
CKPT_VGRPO="$2"
N_SAMPLES="${3:-1}"
KS="${4:-1}"

# Comma -> space for argparse nargs="+".
KS_ARGS=()
IFS=',' read -ra _arr <<< "$KS"
for k in "${_arr[@]}"; do
    KS_ARGS+=("$k")
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/eval}"
mkdir -p "$OUT_DIR"
cd "$ROOT"

LAUNCHER="${LAUNCHER:-python}"
TEMP="${TEMP:-0.0}"
TP="${TP:-1}"

# When n_samples > 1 we must sample (temperature > 0).
if [[ "$N_SAMPLES" -gt 1 && "${TEMP%.*}" == "0" ]]; then
    TEMP=1.0
fi

run_one() {
    local ckpt="$1"
    local dataset="$2"
    local split="$3"
    local tag="$4"  # grpo / vgrpo
    local out="$OUT_DIR/${tag}_${dataset}_${split}.json"
    echo
    echo ">>> Evaluating $ckpt on $dataset/$split (n_samples=$N_SAMPLES, ks=$KS) -> $out"
    $LAUNCHER scripts/eval.py \
        --ckpt "$ckpt" \
        --dataset "$dataset" \
        --split "$split" \
        --n-samples "$N_SAMPLES" \
        --ks "${KS_ARGS[@]}" \
        --temperature "$TEMP" \
        --tp "$TP" \
        --output "$out"
}

# MATH test split.
run_one "$CKPT_GRPO"  math test grpo
run_one "$CKPT_VGRPO" math test vgrpo
echo
echo "===== MATH test: V-GRPO vs GRPO ====="
$LAUNCHER scripts/eval.py \
    --diff "$OUT_DIR/vgrpo_math_test.json" "$OUT_DIR/grpo_math_test.json" \
    --diff-name-a "V-GRPO" --diff-name-b "GRPO"

# AIME 2024 (entire dataset; no train/test split).
run_one "$CKPT_GRPO"  aime2024 train grpo
run_one "$CKPT_VGRPO" aime2024 train vgrpo
echo
echo "===== AIME 2024: V-GRPO vs GRPO ====="
$LAUNCHER scripts/eval.py \
    --diff "$OUT_DIR/vgrpo_aime2024_train.json" "$OUT_DIR/grpo_aime2024_train.json" \
    --diff-name-a "V-GRPO" --diff-name-b "GRPO"