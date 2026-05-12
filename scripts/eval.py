"""Evaluate a trained checkpoint on MATH or AIME.

Generates ``--n-samples`` completions per problem and reports:
    * pass@1 overall
    * pass@k overall (k <= n_samples)
    * pass@1 broken down by ``level`` (MATH: Level 1 ... Level 5; AIME: AIME)

Output is printed in the exact format used by Table 1 of the paper, and
saved as JSON next to a row-by-row predictions file for downstream analysis.

Two generation backends are supported:
    --backend hf    : transformers.generate (slower, no extra deps)
    --backend vllm  : vLLM (recommended, default if vllm is installed)

Example: head-to-head V-GRPO vs GRPO on MATH test:
    python scripts/eval.py --ckpt checkpoints/grpo-math    --dataset math \
        --split test --output eval/grpo-math-test.json
    python scripts/eval.py --ckpt checkpoints/vgrpo-math   --dataset math \
        --split test --output eval/vgrpo-math-test.json
    python scripts/eval.py --diff eval/vgrpo-math-test.json eval/grpo-math-test.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Optional

# Make the repo root importable when running from anywhere.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vgrpo.data import load_dataset_unified  # noqa: E402
from vgrpo.rewards import _extract_boxed, _is_correct  # noqa: E402

logger = logging.getLogger("vgrpo.eval")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)


# -----------------------------------------------------------------------------
# Generation backends.
# -----------------------------------------------------------------------------


def _generate_vllm(
    model_path: str,
    prompts: list[str],
    *,
    n_samples: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
) -> list[list[str]]:
    """Return a list of ``n_samples`` completions per prompt, using vLLM."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=seed,
    )
    params = SamplingParams(
        n=n_samples,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    out = llm.generate(prompts, params)
    # vLLM preserves prompt order and returns one RequestOutput per prompt.
    return [[o.text for o in req.outputs] for req in out]


def _generate_hf(
    model_path: str,
    prompts: list[str],
    *,
    n_samples: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    batch_size: int,
) -> list[list[str]]:
    """Return a list of ``n_samples`` completions per prompt, using transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    do_sample = temperature > 0.0 or n_samples > 1
    out: list[list[str]] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True).to(
                model.device
            )
            gen = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=n_samples,
                pad_token_id=tok.pad_token_id,
            )
            # gen has shape (batch * n_samples, seq_len); decode only the
            # generated suffix per sequence.
            input_lens = enc["attention_mask"].sum(dim=-1).tolist()
            gen = gen.view(len(chunk), n_samples, -1)
            for i, ilen in enumerate(input_lens):
                samples = []
                for j in range(n_samples):
                    seq = gen[i, j, ilen:]
                    samples.append(tok.decode(seq, skip_special_tokens=True))
                out.append(samples)
    return out


# -----------------------------------------------------------------------------
# Pass@k scoring.
# -----------------------------------------------------------------------------


def _is_pred_correct(pred: str, gold: str) -> bool:
    return _is_correct(_extract_boxed(pred), gold)


def score_pass_at_k(
    samples_per_prompt: list[list[str]],
    dataset,
    ks: list[int],
) -> dict[str, dict]:
    """Compute pass@k overall and per-level for each k in ``ks``.

    Args:
        samples_per_prompt: List length N (= len(dataset)); each entry is a
            list of n_samples completion strings for that prompt.
        dataset: The dataset, providing ``answer`` and ``level`` per row.
        ks: List of k values to report.

    Returns:
        Mapping ``"pass@k" -> {level: acc, ..., "overall": acc}`` for each k.
    """
    from collections import defaultdict

    if len(samples_per_prompt) != len(dataset):
        raise ValueError(
            f"samples_per_prompt has length {len(samples_per_prompt)} but "
            f"dataset has length {len(dataset)}"
        )

    # Pre-score every (prompt, sample).
    correct: list[list[bool]] = [
        [_is_pred_correct(s, ex["answer"]) for s in samples]
        for samples, ex in zip(samples_per_prompt, dataset)
    ]

    out: dict[str, dict] = {}
    for k in ks:
        n_correct_lvl: dict[str, int] = defaultdict(int)
        n_total_lvl: dict[str, int] = defaultdict(int)
        n_correct_all = 0
        for ex, sample_correct in zip(dataset, correct):
            lvl = ex["level"]
            hit = any(sample_correct[:k])
            n_total_lvl[lvl] += 1
            if hit:
                n_correct_lvl[lvl] += 1
                n_correct_all += 1
        per_level = {lvl: n_correct_lvl[lvl] / n_total_lvl[lvl] for lvl in n_total_lvl}
        per_level["overall"] = n_correct_all / max(1, len(dataset))
        out[f"pass@{k}"] = per_level
    return out


# -----------------------------------------------------------------------------
# Reporting.
# -----------------------------------------------------------------------------


# Canonical row order for MATH; AIME falls back to ["AIME"].
MATH_LEVEL_ORDER = ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"]


def _row_order(per_level_dict: dict[str, float]) -> list[str]:
    keys = [k for k in per_level_dict if k != "overall"]
    if all(k in keys for k in MATH_LEVEL_ORDER[:1]) and any(k.startswith("Level") for k in keys):
        # MATH: keep canonical order; append any extras at the end.
        ordered = [k for k in MATH_LEVEL_ORDER if k in keys]
        ordered += sorted(set(keys) - set(MATH_LEVEL_ORDER))
    else:
        ordered = sorted(keys)
    return ordered + ["overall"]


def print_table(results: dict[str, dict], header: str) -> None:
    """Print results in the same shape as the paper's Table 1."""
    print()
    print("=" * len(header))
    print(header)
    print("=" * len(header))
    for k_label, per_level in results.items():
        rows = _row_order(per_level)
        print(f"\n[{k_label}]")
        print(f"{'Level':<12} {'Acc (%)':>10}")
        print("-" * 24)
        for lvl in rows:
            acc = per_level[lvl]
            print(f"{lvl:<12} {acc * 100:>9.2f}")
    print()


def print_diff_table(
    results_a: dict[str, dict],
    results_b: dict[str, dict],
    name_a: str,
    name_b: str,
) -> None:
    """Print A - B Delta in the same shape as the paper's Table 1."""
    print()
    title = f"{name_a} vs {name_b}  (Delta = {name_a} - {name_b})"
    print("=" * len(title))
    print(title)
    print("=" * len(title))
    for k_label in results_a:
        if k_label not in results_b:
            continue
        pa, pb = results_a[k_label], results_b[k_label]
        rows = _row_order(pa)
        print(f"\n[{k_label}]")
        print(f"{'Level':<12} {name_b + ' (%)':>14} {name_a + ' (%)':>14} {'Delta':>8}")
        print("-" * (12 + 14 + 14 + 8 + 3))
        for lvl in rows:
            if lvl not in pb:
                continue
            a, b = pa[lvl] * 100, pb[lvl] * 100
            sign = "+" if a - b >= 0 else ""
            print(f"{lvl:<12} {b:>13.2f} {a:>13.2f} {sign}{a - b:>7.2f}")
    print()


# -----------------------------------------------------------------------------
# CLI.
# -----------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate a checkpoint on MATH or AIME with per-level accuracy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Core
    p.add_argument("--ckpt", help="Checkpoint directory (or HF model id).")
    p.add_argument("--dataset", default="math",
                   help="math | aime2024 | aime2024_maxwell | aime2025")
    p.add_argument("--dataset-config", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--output", default=None,
                   help="Where to write the JSON result; default: alongside ckpt.")
    p.add_argument("--predictions-out", default=None,
                   help="Optional path to dump per-prompt completions for inspection.")

    # Sampling
    p.add_argument("--n-samples", type=int, default=1,
                   help="Number of samples per prompt for pass@k.")
    p.add_argument("--ks", type=int, nargs="+", default=[1],
                   help="Values of k to report; each must be <= n_samples.")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="Sampling temperature; 0.0 = greedy.")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)

    # Backend
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--tp", type=int, default=1, help="vLLM tensor-parallel size.")
    p.add_argument("--gpu-mem", type=float, default=0.9,
                   help="vLLM gpu_memory_utilization.")
    p.add_argument("--hf-batch-size", type=int, default=4,
                   help="HF backend batch size.")

    # Diff mode (no generation; compare two existing JSON results).
    p.add_argument("--diff", nargs=2, metavar=("A.json", "B.json"),
                   help="Skip generation; print A vs B diff table from existing JSONs.")
    p.add_argument("--diff-name-a", default="A")
    p.add_argument("--diff-name-b", default="B")

    return p


def _validate_ks(args) -> None:
    bad = [k for k in args.ks if k > args.n_samples or k < 1]
    if bad:
        raise SystemExit(
            f"--ks values {bad} are out of range; must satisfy 1 <= k <= n_samples "
            f"(n_samples={args.n_samples})."
        )


def _do_diff(args):
    with open(args.diff[0]) as f:
        a = json.load(f)
    with open(args.diff[1]) as f:
        b = json.load(f)
    print_diff_table(
        a["results"], b["results"], args.diff_name_a, args.diff_name_b
    )


def _generate(args, prompts: list[str]) -> list[list[str]]:
    if args.backend == "vllm":
        return _generate_vllm(
            args.ckpt, prompts,
            n_samples=args.n_samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            tensor_parallel_size=args.tp,
            gpu_memory_utilization=args.gpu_mem,
        )
    return _generate_hf(
        args.ckpt, prompts,
        n_samples=args.n_samples,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        batch_size=args.hf_batch_size,
    )


def main():
    args = build_argparser().parse_args()

    if args.diff is not None:
        _do_diff(args)
        return

    if not args.ckpt:
        raise SystemExit("--ckpt is required unless using --diff.")
    _validate_ks(args)

    logger.info("Loading dataset %r split=%r ...", args.dataset, args.split)
    ds = load_dataset_unified(
        args.dataset,
        split=args.split,
        max_examples=args.max_examples,
        dataset_config=args.dataset_config,
    )
    prompts = [ex["prompt"] for ex in ds]
    logger.info("Dataset has %d prompts; generating %d samples each via %s.",
                len(prompts), args.n_samples, args.backend)

    samples = _generate(args, prompts)

    results = score_pass_at_k(samples, ds, args.ks)

    header = (
        f"{os.path.basename(args.ckpt.rstrip('/'))} on "
        f"{args.dataset} ({args.split})"
    )
    print_table(results, header)

    out_path = args.output or os.path.join(
        args.ckpt, f"eval_{args.dataset}_{args.split}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "ckpt": args.ckpt,
                "dataset": args.dataset,
                "split": args.split,
                "n_samples": args.n_samples,
                "ks": args.ks,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "results": results,
            },
            f,
            indent=2,
        )
    logger.info("Results written to %s", out_path)

    if args.predictions_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.predictions_out)) or ".", exist_ok=True)
        with open(args.predictions_out, "w") as f:
            for ex, samps in zip(ds, samples):
                f.write(json.dumps({
                    "prompt": ex["prompt"],
                    "answer": ex["answer"],
                    "level": ex["level"],
                    "samples": samps,
                }) + "\n")
        logger.info("Per-prompt predictions written to %s", args.predictions_out)


if __name__ == "__main__":
    main()