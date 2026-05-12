# V-GRPO: Task-Global Variance Normalization for GRPO

Reference implementation for training and evaluating V-GRPO on **MATH** and
**AIME**. The only algorithmic change versus standard GRPO is the advantage
normalization (Eqs. 2 + 4 of the paper); all other RL machinery — PPO ratio
clip, KL penalty, optimizer, sampling, generation backend — is inherited
unchanged from `trl.GRPOTrainer` so the V-GRPO vs GRPO comparison isolates
the contribution of the proposed change.

## Layout

```
vgrpo/
  advantage.py    GlobalSigmaEMA tracker, GRPO/V-GRPO advantage formulas (Eqs. 1-4)
  trainer.py      VGRPOTrainer = trl.GRPOTrainer with advantage override
  rewards.py      MATH/AIME boxed exact-match reward (sparse 0/1)
  data.py         MATH and AIME (2024/2025) dataset loaders + per-tier accuracy
configs/
  qwen2_7b_instruct_math.yaml      Paper headline (Qwen2-7B-Instruct on MATH)
  qwen25_math_7b_math.yaml         Stronger base (Qwen2.5-Math-7B on MATH)
  qwen25_math_7b_aime.yaml         AIME 2024 training recipe
scripts/
  train.py                Unified training entry (--method grpo|vgrpo)
  eval.py                 Per-difficulty accuracy + diff tables
  train_math.sh           One-line train on MATH
  train_aime.sh           One-line train on AIME 2024
  eval_all.sh             Evaluate two checkpoints + print diff
  reproduce_table1.sh     End-to-end reproduction of the paper Table 1
```

## Install

```bash
git clone <this-repo> vgrpo && cd vgrpo
pip install -e .[vllm]      # vLLM is optional but strongly recommended
```

## Quick start: reproduce Table 1 of the paper

```bash
# 8x A100-80GB; ~24-36 hours total
bash scripts/reproduce_table1.sh
```

This runs:
1. GRPO baseline training on MATH train (`configs/qwen2_7b_instruct_math.yaml`)
2. V-GRPO training on MATH train (same config, `--method vgrpo`)
3. Greedy pass@1 evaluation of both checkpoints on the MATH test split
4. Side-by-side diff table in the same shape as the paper

## Train a single configuration

```bash
# GRPO baseline on MATH
scripts/train_math.sh grpo

# V-GRPO on MATH
scripts/train_math.sh vgrpo

# Same on AIME 2024
scripts/train_aime.sh vgrpo
```

Override any flag from the YAML on the command line; CLI wins:

```bash
scripts/train_math.sh vgrpo --ema-alpha 0.05 --clip-c 5.0 --max-steps 2000
```

For multi-GPU, set `LAUNCHER`:

```bash
LAUNCHER="accelerate launch --num_processes 8" scripts/train_math.sh vgrpo
# or
LAUNCHER="torchrun --nproc_per_node 8" scripts/train_math.sh vgrpo
```

## Evaluate a checkpoint

Greedy pass@1 with per-difficulty breakdown:

```bash
python scripts/eval.py \
    --ckpt checkpoints/vgrpo-math \
    --dataset math --split test \
    --n-samples 1 --ks 1 --temperature 0.0
```

Sampled pass@k (e.g. pass@1 and pass@8 from 8 samples at T=1):

```bash
python scripts/eval.py \
    --ckpt checkpoints/vgrpo-math \
    --dataset aime2024 \
    --n-samples 8 --ks 1 8 --temperature 1.0
```

Compare two existing JSON results without re-running generation:

```bash
python scripts/eval.py --diff \
    eval/vgrpo_math_test.json eval/grpo_math_test.json \
    --diff-name-a V-GRPO --diff-name-b GRPO
```

## Datasets

| `--dataset`         | HF id                          | Notes                                    |
|---------------------|--------------------------------|------------------------------------------|
| `math`              | `hendrycks/competition_math`   | Train (7.5k) / Test (5k); 5 levels       |
| `aime2024`          | `HuggingFaceH4/aime_2024`      | 30 problems; default AIME mirror         |
| `aime2024_maxwell`  | `Maxwell-Jia/AIME_2024`        | Alternative AIME 2024 mirror             |
| `aime2025`          | `opencompass/AIME2025`         | Pass `--dataset-config AIME2025-{I,II}`  |

## Algorithmic changes vs `trl.GRPOTrainer`

The entire algorithmic delta lives in two places:

1. `vgrpo/advantage.py::compute_vgrpo_advantages` — replaces the per-group
   denominator `sigma_G` with the EMA-tracked `sigma_hat(T)` and applies the
   advantage clip `clip(., -C, C)`.
2. `vgrpo/trainer.py::VGRPOTrainer._prepare_inputs` — overwrites the
   `advantages` field of the prepared batch with the V-GRPO computation
   before it reaches `_compute_loss`. PPO ratio clip, KL, and optimizer code
   are untouched.

Pass `--method grpo` and `--method vgrpo` with otherwise identical flags to
get an apples-to-apples A/B comparison.

## Outputs and logs

* `train_args.json` — full resolved CLI/YAML args (in `--output-dir`)
* `vgrpo_sigma_ema.json` — final per-task `sigma_hat^2(T)` snapshot,
  saved with each checkpoint
* `eval_<dataset>_<split>.json` — per-tier and overall pass@k

## License

Apache 2.0.