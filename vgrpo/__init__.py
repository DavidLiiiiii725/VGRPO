"""V-GRPO: Task-Global Variance Normalization for GRPO.

Reference:
    Task-Global Variance Normalization for GRPO: Reallocating Gradient Budget
    by Within-Group Reward Dispersion. (this paper)

Public API:
    - GlobalSigmaEMA: per-task EMA tracker for the global reward dispersion
    - compute_grpo_advantages: standard GRPO baseline (Eq. 1)
    - compute_vgrpo_advantages: V-GRPO advantages with clip (Eq. 2 + Eq. 4)
    - VGRPOConfig, VGRPOTrainer: trl-compatible drop-in trainer
"""
from .advantage import (
    GlobalSigmaEMA,
    compute_grpo_advantages,
    compute_vgrpo_advantages,
)

__all__ = [
    "GlobalSigmaEMA",
    "compute_grpo_advantages",
    "compute_vgrpo_advantages",
]

try:
    # trl is an optional runtime dep; the advantage module works without it.
    from .trainer import VGRPOConfig, VGRPOTrainer  # noqa: F401

    __all__ += ["VGRPOConfig", "VGRPOTrainer"]
except ImportError:  # pragma: no cover - exercised only when trl is missing
    pass

__version__ = "0.1.0"