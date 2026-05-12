"""Dataset loading for V-GRPO training and evaluation.

Two dataset families are supported, both end-to-end ready for
``trl.GRPOTrainer`` and our ``VGRPOTrainer``:

    * MATH (Hendrycks et al., 2021): ``hendrycks/competition_math`` on the Hub.
      Each example carries problem, solution, level, type. Used for both
      training and per-difficulty evaluation (Table 1 in the paper).

    * AIME: a unified loader that defaults to the most reliable public
      mirror, ``HuggingFaceH4/aime_2024`` (30 problems), with optional
      extension to ``Maxwell-Jia/AIME_2024`` and ``opencompass/AIME2025``.
      Used for harder-task evaluation; AIME 2024 is small enough to use as a
      held-out test set when training on MATH.

Every loader returns a ``datasets.Dataset`` with at least the columns:
    prompt   : full prompt string fed to the policy
    answer   : gold final answer (string), used by the boxed-EM reward
    task     : task tag for the V-GRPO EMA tracker (default "math" / "aime")
    level    : difficulty tag for per-tier accuracy reporting (MATH only;
               AIME is reported as a single tier)
"""
from __future__ import annotations

import logging
from typing import Optional

from .rewards import _extract_boxed

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a careful math reasoner. Solve the following problem step by step. "
    "End your answer with \\boxed{ANSWER} where ANSWER is the final result."
)


def build_prompt(problem: str) -> str:
    """Wrap a problem in the V-GRPO training prompt template.

    Returns a plain string. The trl trainer applies the model's chat template
    internally when a chat dataset is detected; callers wanting tokenizer-side
    formatting can format via the tokenizer themselves and pass `prompt`
    pre-formatted.
    """
    return f"{SYSTEM_PROMPT}\n\nProblem: {problem.strip()}\n\nSolution:"


def _gold_answer_from_solution(solution: str) -> str:
    """Extract the boxed gold answer from a MATH reference solution."""
    boxed = _extract_boxed(solution)
    if boxed is None:
        logger.warning("Example missing \\boxed{} answer; using full solution.")
        return solution.strip()
    return boxed.strip()


# -----------------------------------------------------------------------------
# MATH.
# -----------------------------------------------------------------------------


def load_math_dataset(
    split: str = "train",
    *,
    dataset_name: str = "hendrycks/competition_math",
    task_tag: str = "math",
    per_level_tag: bool = False,
    max_examples: Optional[int] = None,
):
    """Load and preprocess the MATH dataset.

    Args:
        split: ``"train"`` or ``"test"``.
        dataset_name: HuggingFace dataset id. Override to a mirror if
            upstream is unavailable; the mirror
            ``DigitalLearningGmbH/MATH-lighteval`` exposes the same fields.
        task_tag: Default task tag attached to every example. Used by
            ``VGRPOTrainer`` to bucket the per-task EMA tracker.
        per_level_tag: If True, set ``task = f"{task_tag}/{level}"`` so each
            difficulty becomes its own EMA bucket. Headline numbers in the
            paper use a single ``"math"`` tag; this is the ablation switch.
        max_examples: Optional cap, useful for smoke runs.

    Returns:
        ``datasets.Dataset`` with columns
        ``[problem, solution, level, type, prompt, answer, task]``.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "load_math_dataset requires `datasets`. "
            "Install with `pip install datasets`."
        ) from e

    ds = load_dataset(dataset_name, split=split)
    if max_examples is not None:
        ds = ds.select(range(min(max_examples, len(ds))))

    def _map(ex):
        ex["prompt"] = build_prompt(ex["problem"])
        ex["answer"] = _gold_answer_from_solution(ex["solution"])
        ex["task"] = f"{task_tag}/{ex['level']}" if per_level_tag else task_tag
        return ex

    return ds.map(_map, desc=f"Preprocess MATH ({split})")


# -----------------------------------------------------------------------------
# AIME.
# -----------------------------------------------------------------------------

# AIME mirrors expose slightly different schemas; we normalize them here.
AIME_DATASET_REGISTRY: dict[str, dict] = {
    "aime2024": {
        "hf_id": "HuggingFaceH4/aime_2024",
        "split": "train",
        "problem_field": "problem",
        "answer_field": "answer",
        "config": None,
    },
    "aime2024_maxwell": {
        "hf_id": "Maxwell-Jia/AIME_2024",
        "split": "train",
        "problem_field": "Problem",
        "answer_field": "Answer",
        "config": None,
    },
    "aime2025": {
        "hf_id": "opencompass/AIME2025",
        "split": "test",
        "problem_field": "question",
        "answer_field": "answer",
        "config": "AIME2025-I",  # Part I; pass "AIME2025-II" via dataset_config
    },
}


def load_aime_dataset(
    variant: str = "aime2024",
    *,
    task_tag: str = "aime",
    max_examples: Optional[int] = None,
    dataset_config: Optional[str] = None,
):
    """Load and preprocess an AIME dataset variant.

    Args:
        variant: Key into ``AIME_DATASET_REGISTRY``; one of ``aime2024``,
            ``aime2024_maxwell``, ``aime2025``.
        task_tag: Task tag for the V-GRPO EMA tracker.
        max_examples: Optional cap.
        dataset_config: HuggingFace dataset config name. For ``aime2025`` the
            registry default is ``AIME2025-I``; pass ``"AIME2025-II"`` to
            load Part II.

    Returns:
        ``datasets.Dataset`` with columns ``[problem, prompt, answer, task, level]``.
        ``level`` is set to a constant ``"AIME"`` so the per-level evaluation
        machinery still applies (a single tier).
    """
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "load_aime_dataset requires `datasets`. "
            "Install with `pip install datasets`."
        ) from e

    if variant not in AIME_DATASET_REGISTRY:
        raise ValueError(
            f"Unknown AIME variant {variant!r}; "
            f"available: {sorted(AIME_DATASET_REGISTRY)}"
        )
    info = AIME_DATASET_REGISTRY[variant]
    config = dataset_config if dataset_config is not None else info.get("config")

    if config is not None:
        ds = load_dataset(info["hf_id"], config, split=info["split"])
    else:
        ds = load_dataset(info["hf_id"], split=info["split"])

    if max_examples is not None:
        ds = ds.select(range(min(max_examples, len(ds))))

    pf = info["problem_field"]
    af = info["answer_field"]
    keep_cols = {pf, af}

    def _map(ex):
        problem = str(ex[pf]).strip()
        gold = str(ex[af]).strip()
        return {
            "problem": problem,
            "prompt": build_prompt(problem),
            "answer": gold,
            "task": task_tag,
            "level": "AIME",
        }

    drop = [c for c in ds.column_names if c not in keep_cols]
    return ds.map(_map, remove_columns=drop, desc=f"Preprocess AIME ({variant})")


# -----------------------------------------------------------------------------
# Unified entry point.
# -----------------------------------------------------------------------------


def load_dataset_unified(
    name: str,
    split: str = "train",
    *,
    task_tag: Optional[str] = None,
    per_level_tag: bool = False,
    max_examples: Optional[int] = None,
    dataset_config: Optional[str] = None,
):
    """Single dispatch entry: load MATH or any AIME variant by short name.

    Args:
        name: ``"math"`` or one of the AIME variants
            (``"aime2024"``, ``"aime2024_maxwell"``, ``"aime2025"``).
        split: Used for MATH only.
        task_tag: Override the default task tag.
        per_level_tag: MATH only; enable per-level EMA buckets.
        max_examples: Optional cap.
        dataset_config: AIME 2025 only; e.g. ``"AIME2025-I"`` or ``"AIME2025-II"``.
    """
    name = name.lower()
    if name == "math":
        return load_math_dataset(
            split=split,
            task_tag=task_tag or "math",
            per_level_tag=per_level_tag,
            max_examples=max_examples,
        )
    if name in AIME_DATASET_REGISTRY:
        return load_aime_dataset(
            variant=name,
            task_tag=task_tag or "aime",
            max_examples=max_examples,
            dataset_config=dataset_config,
        )
    raise ValueError(
        f"Unknown dataset {name!r}; supported: 'math', "
        f"{sorted(AIME_DATASET_REGISTRY)}"
    )


# -----------------------------------------------------------------------------
# Per-level / per-tier accuracy reporting.
# -----------------------------------------------------------------------------


def per_level_accuracy(predictions: list[str], dataset) -> dict[str, float]:
    """Accuracy broken down by the ``level`` field; adds an ``overall`` key.

    Args:
        predictions: Model completion strings, one per example, in the same
            order as ``dataset``.
        dataset: A dataset object with ``level`` and ``answer`` columns.

    Returns:
        Mapping ``level -> accuracy``, plus ``"overall" -> accuracy``.
    """
    from collections import defaultdict

    from .rewards import _extract_boxed, _is_correct

    if len(predictions) != len(dataset):
        raise ValueError(
            f"predictions ({len(predictions)}) and dataset ({len(dataset)}) "
            "must have the same length."
        )

    correct: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    n_correct = 0
    for pred, ex in zip(predictions, dataset):
        lvl = ex["level"]
        gold = ex["answer"]
        ok = _is_correct(_extract_boxed(pred), gold)
        total[lvl] += 1
        if ok:
            correct[lvl] += 1
            n_correct += 1

    out = {lvl: correct[lvl] / total[lvl] for lvl in total}
    out["overall"] = n_correct / max(1, len(predictions))
    return out