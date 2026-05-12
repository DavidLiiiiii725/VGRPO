"""Reward functions for V-GRPO MATH training and evaluation.

We use the standard "exact-match on the boxed final answer" reward used by
DeepSeekMath / TRL examples: the model is prompted to wrap its final answer
in ``\\boxed{...}``, the boxed expression is extracted and normalized
(strip whitespace, fractions, units), and compared to the gold answer.

Two reward variants are exposed:

    * ``boxed_exact_match_reward``: 1.0 on match, 0.0 otherwise. Sparse and
      noise-free; this is what the paper uses for the MATH evaluation.
    * ``format_plus_correctness_reward``: 0.1 for producing a parseable
      \\boxed{...}, +0.9 for correctness. Useful for early-training stability;
      not used in the headline numbers.

Both functions follow the trl reward-function signature:

    f(prompts: list[str], completions: list[str], **kwargs) -> list[float]

with all gold answers passed via the ``answer`` keyword (provided by the
dataset column of the same name).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any


# -----------------------------------------------------------------------------
# Boxed-answer extraction. Logic adapted from the official MATH evaluation
# scripts (Hendrycks et al., 2021); kept dependency-free.
# -----------------------------------------------------------------------------

_BOXED_RE = re.compile(r"\\boxed\s*\{")


def _extract_boxed(s: str) -> str | None:
    """Return the contents of the LAST ``\\boxed{...}`` in ``s``, balanced.

    Handles nested braces correctly. Returns None if no balanced
    ``\\boxed{...}`` is present.
    """
    last_match = None
    for m in _BOXED_RE.finditer(s):
        last_match = m
    if last_match is None:
        return None
    i = last_match.end()  # position right after the opening '{'
    depth = 1
    start = i
    while i < len(s) and depth > 0:
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start:i]
        i += 1
    return None


# -----------------------------------------------------------------------------
# Answer normalization. We collapse whitespace, strip trailing punctuation,
# remove a few common LaTeX wrappers, and canonicalize a/b vs \frac{a}{b}.
# This is intentionally conservative: false negatives (gold is correct but
# we report it as wrong) hurt the policy uniformly across GRPO and V-GRPO
# and therefore do not bias the comparison; false positives would.
# -----------------------------------------------------------------------------

_FRAC_RE = re.compile(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_TEXT_RE = re.compile(r"\\(text|mathrm|mbox)\s*\{([^{}]*)\}")
_SPACE_RE = re.compile(r"\s+")


def _normalize_answer(s: str) -> str:
    if s is None:
        return ""
    s = s.strip()
    # Strip $ delimiters.
    s = s.strip("$")
    # \text{...} -> ...
    s = _TEXT_RE.sub(lambda m: m.group(2), s)
    # \frac{a}{b} -> a/b
    s = _FRAC_RE.sub(lambda m: f"{m.group(1)}/{m.group(2)}", s)
    # \left( -> (, \right) -> )
    s = s.replace("\\left", "").replace("\\right", "")
    # Trim trailing units / punctuation noise.
    s = s.rstrip(".,;:")
    s = _SPACE_RE.sub("", s)
    return s


def _is_correct(pred_boxed: str | None, gold: str) -> bool:
    if pred_boxed is None:
        return False
    return _normalize_answer(pred_boxed) == _normalize_answer(gold)


# -----------------------------------------------------------------------------
# Public reward functions (trl-compatible signatures).
# -----------------------------------------------------------------------------


def boxed_exact_match_reward(
    prompts: Sequence[str],
    completions: Sequence[str],
    answer: Sequence[str],
    **_: Any,
) -> list[float]:
    """Sparse 0/1 reward on boxed exact-match. The "MATH headline" reward.

    Args:
        prompts: Prompt strings (unused; included for trl compatibility).
        completions: Model completion strings.
        answer: Gold answers, one per completion.

    Returns:
        List of float rewards (1.0 for correct, 0.0 otherwise).
    """
    if len(completions) != len(answer):
        raise ValueError(
            f"completions ({len(completions)}) and answer ({len(answer)}) "
            "must have the same length."
        )
    out: list[float] = []
    for c, gold in zip(completions, answer):
        boxed = _extract_boxed(c)
        out.append(1.0 if _is_correct(boxed, gold) else 0.0)
    return out


def format_plus_correctness_reward(
    prompts: Sequence[str],
    completions: Sequence[str],
    answer: Sequence[str],
    *,
    format_weight: float = 0.1,
    correct_weight: float = 0.9,
    **_: Any,
) -> list[float]:
    """Shaped reward: small bonus for parseable boxed format, large for correctness.

    Useful for early training when most completions fail to produce a
    parseable boxed answer at all. NOT used for the headline MATH numbers
    in the paper.
    """
    if len(completions) != len(answer):
        raise ValueError(
            f"completions ({len(completions)}) and answer ({len(answer)}) "
            "must have the same length."
        )
    out: list[float] = []
    for c, gold in zip(completions, answer):
        boxed = _extract_boxed(c)
        r = 0.0
        if boxed is not None:
            r += format_weight
            if _is_correct(boxed, gold):
                r += correct_weight
        out.append(r)
    return out