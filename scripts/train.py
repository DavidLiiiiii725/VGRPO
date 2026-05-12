"""Unified training entry for V-GRPO and the GRPO baseline.

Trains a HuggingFace causal LM with either standard GRPO or V-GRPO (Eqs. 2
+ 4 of the paper). The two methods share every hyperparameter except the
advantage formula, so passing ``--method grpo`` and ``--method vgrpo`` with
otherwise identical flags produces a clean A/B comparison.

Datasets:
    --dataset math               Hendrycks MATH (train split)
    --dataset aime2024           HuggingFaceH4/aime_2024 (train split, 30 problems)
    --dataset aime2024_maxwell   Maxwell-Jia/AIME_2024
    --dataset aime2025           opencompass/AIME2025 (--dataset-config AIME2025-I or -II)

Reward:
    Sparse boxed-exact-match (Eq. matches reward used by DeepSeekMath / TRL
    examples). Pass ``--reward shaped`` to enable a small format bonus.

Example (Qwen2.5-Math-7B, 8x A100 80GB):
    python scripts/train.py \
        --method vgrpo \
        --dataset math \
        --model Qwen/Qwen2.5-Math-7B \
        --output-dir checkpoints/vgrpo-math \
        --num-generations 8 \
        --per-device-batch 1 \
        --grad-accum 8 \
        --lr 1e-6 \
        --max-steps 1000 \
        --ema-alpha 0.1 \
        --clip-c 10.0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import yaml

# Make the repo root importable when running from anywhere.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vgrpo.data import load_dataset_unified  # noqa: E402
from vgrpo.rewards import (  # noqa: E402
    boxed_exact_match_reward,
    format_plus_correctness_reward,
)

logger = logging.getLogger("vgrpo.train")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)


# -----------------------------------------------------------------------------
# Argument parsing.
# -----------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a causal LM with GRPO or V-GRPO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Core method/dataset/model -----------------------------------------
    p.add_argument("--method", choices=["grpo", "vgrpo"], required=True,
                   help="Advantage formula: standard GRPO (Eq. 1) or V-GRPO (Eqs. 2+4).")
    p.add_argument("--dataset", required=True,
                   help="One of: math, aime2024, aime2024_maxwell, aime2025.")
    p.add_argument("--dataset-config", default=None,
                   help="HF dataset config (only AIME 2025 needs this: "
                        "AIME2025-I or AIME2025-II).")
    p.add_argument("--dataset-split", default="train",
                   help="Dataset split (used only for MATH; AIME loaders ignore).")
    p.add_argument("--max-train-examples", type=int, default=None,
                   help="Cap on training examples (for smoke runs).")
    p.add_argument("--model", required=True,
                   help="HuggingFace model id or local path.")
    p.add_argument("--output-dir", required=True,
                   help="Where to write checkpoints, logs, and EMA state.")
    p.add_argument("--config", default=None,
                   help="Optional YAML file with default values for any flag below.")

    # --- Optimizer ---------------------------------------------------------
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lr-scheduler-type", default="cosine")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--num-train-epochs", type=float, default=1.0)
    p.add_argument("--per-device-batch", type=int, default=1,
                   help="Per-device prompt batch size (each prompt is sampled "
                        "num_generations times).")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    # --- GRPO sampling -----------------------------------------------------
    p.add_argument("--num-generations", type=int, default=8,
                   help="Group size n in Eq. (1)/(2): responses sampled per prompt.")
    p.add_argument("--max-prompt-length", type=int, default=1024)
    p.add_argument("--max-completion-length", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.04,
                   help="KL coefficient against the reference policy.")

    # --- V-GRPO specific ---------------------------------------------------
    p.add_argument("--ema-alpha", type=float, default=0.1,
                   help="EMA coefficient on per-batch within-task variance (Eq. 3).")
    p.add_argument("--clip-c", type=float, default=10.0,
                   help="Hard advantage clip threshold (Eq. 4); 0 to disable.")
    p.add_argument("--task-tag-field", default="task",
                   help="Dataset column carrying the task tag for the EMA tracker.")
    p.add_argument("--per-level-tag", action="store_true",
                   help="MATH only: use per-difficulty EMA buckets "
                        "(task = math/Level X) instead of a single 'math' tag.")

    # --- Reward ------------------------------------------------------------
    p.add_argument("--reward", choices=["em", "shaped"], default="em",
                   help="em = boxed exact match (paper headline); "
                        "shaped = format bonus + correctness (early-training stability).")

    # --- Generation backend ------------------------------------------------
    p.add_argument("--use-vllm", action="store_true",
                   help="Use vLLM for rollout generation (recommended on multi-GPU).")
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.6)

    # --- Precision / hardware ---------------------------------------------
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--fp16", action="store_true", default=False)
    p.add_argument("--gradient-checkpointing", action="store_true", default=True)

    # --- Logging / checkpoint ---------------------------------------------
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--save-total-limit", type=int, default=3)
    p.add_argument("--report-to", default="none",
                   help="trl/transformers report_to value (e.g. 'wandb', 'tensorboard').")
    p.add_argument("--run-name", default=None)

    return p


def apply_yaml_defaults(args: argparse.Namespace, parser: argparse.ArgumentParser):
    """If --config is given, overwrite any defaults the user did NOT pass on
    the command line with values from the YAML. Explicit CLI values win.
    """
    if args.config is None:
        return args
    with open(args.config) as f:
        cfg = yaml.safe_load(f) or {}

    # Identify which flags came from the CLI.
    cli_flags = {a.lstrip("-").replace("-", "_") for a in sys.argv[1:] if a.startswith("--")}
    for k, v in cfg.items():
        norm_k = k.replace("-", "_")
        if norm_k in cli_flags:
            continue
        if hasattr(args, norm_k):
            setattr(args, norm_k, v)
        else:
            logger.warning("Ignoring unknown config key %r", k)
    return args


# -----------------------------------------------------------------------------
# Trainer construction.
# -----------------------------------------------------------------------------


def build_grpo_config(args: argparse.Namespace):
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=args.output_dir,
        run_name=args.run_name or os.path.basename(args.output_dir.rstrip("/")),
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        bf16=args.bf16 and not args.fp16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to=args.report_to,
        # GRPO-specific:
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        use_vllm=args.use_vllm,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
    )


def build_trainer(args: argparse.Namespace, train_dataset):
    from trl import GRPOTrainer

    grpo_cfg = build_grpo_config(args)

    reward_fn = (
        boxed_exact_match_reward if args.reward == "em" else format_plus_correctness_reward
    )
    reward_fn.__name__ = f"{args.reward}_reward"  # surfaces in trl logs

    if args.method == "grpo":
        logger.info("Building standard trl.GRPOTrainer (baseline).")
        return GRPOTrainer(
            model=args.model,
            reward_funcs=[reward_fn],
            args=grpo_cfg,
            train_dataset=train_dataset,
        )

    # V-GRPO branch.
    from vgrpo.trainer import VGRPOConfig, VGRPOTrainer

    vgrpo_cfg = VGRPOConfig(
        ema_alpha=args.ema_alpha,
        clip_C=(None if args.clip_c <= 0 else args.clip_c),
        task_tag_field=args.task_tag_field,
        baseline_grpo=False,
    )
    logger.info(
        "Building VGRPOTrainer with ema_alpha=%.3f, clip_C=%s, task_tag_field=%r",
        vgrpo_cfg.ema_alpha, vgrpo_cfg.clip_C, vgrpo_cfg.task_tag_field,
    )
    return VGRPOTrainer(
        model=args.model,
        reward_funcs=[reward_fn],
        args=grpo_cfg,
        train_dataset=train_dataset,
        vgrpo_config=vgrpo_cfg,
    )


# -----------------------------------------------------------------------------
# Main.
# -----------------------------------------------------------------------------


def main():
    parser = build_argparser()
    args = parser.parse_args()
    args = apply_yaml_defaults(args, parser)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    logger.info("Loading dataset %r ...", args.dataset)
    train_ds = load_dataset_unified(
        args.dataset,
        split=args.dataset_split,
        per_level_tag=args.per_level_tag,
        max_examples=args.max_train_examples,
        dataset_config=args.dataset_config,
    )
    logger.info("Loaded %d examples; columns: %s", len(train_ds), train_ds.column_names)

    trainer = build_trainer(args, train_ds)
    trainer.train()
    trainer.save_model(args.output_dir)
    logger.info("Training complete; checkpoint written to %s", args.output_dir)


if __name__ == "__main__":
    main()