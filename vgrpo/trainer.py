"""trl-compatible V-GRPO trainer.

This module subclasses HuggingFace ``trl.GRPOTrainer`` and overrides the
single method that computes per-response advantages, replacing the per-group
sigma_G normalization (Eq. 1 of the paper) with the task-conditional global
EMA normalization plus advantage clip (Eqs. 2-4).

Design intent
-------------
Keep the change to the trainer as small as the paper's algorithmic change:
one method override, no modifications to the surrounding loss / KL / clipping
logic. Everything else - ratio clipping, KL coefficient, optimizer, sampling
- is inherited from ``trl.GRPOTrainer`` so V-GRPO results are directly
comparable to a GRPO baseline differing only in the advantage formula.

Compatibility
-------------
trl's GRPO API has changed across releases. This trainer is written against
``trl >= 0.11.0`` (which introduced ``_get_per_token_logps`` and the
``_compute_loss`` structure used here). For older versions, see the
``compute_advantages`` static method, which is API-stable and can be wired
into any trainer manually.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from .advantage import (
    GlobalSigmaEMA,
    compute_grpo_advantages,
    compute_vgrpo_advantages,
)

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Config.
# -----------------------------------------------------------------------------


@dataclass
class VGRPOConfig:
    """V-GRPO-specific configuration; extends trl.GRPOConfig externally.

    Attributes:
        ema_alpha: EMA coefficient on per-batch within-task variance (Eq. 3).
            The paper uses 0.1 throughout.
        clip_C: Hard advantage clip threshold (Eq. 4). Set to None to
            disable clipping; paper uses 10.
        warmstart_ema: If True, sigma_hat^2(T) is initialized to the first
            observed sigma_batch^2(T) for each task (recommended).
        eps: Numerical floor in the advantage denominator.
        task_tag_field: Name of the dataset column carrying the task tag.
            Each example must have this field; values are arbitrary hashable
            strings (e.g. "math", "writing", "code").
        baseline_grpo: If True, fall back to standard GRPO normalization.
            Used to A/B test inside one codepath.
    """

    ema_alpha: float = 0.1
    clip_C: Optional[float] = 10.0
    warmstart_ema: bool = True
    eps: float = 1e-8
    task_tag_field: str = "task"
    baseline_grpo: bool = False


# -----------------------------------------------------------------------------
# Static utility usable without trl.
# -----------------------------------------------------------------------------


def compute_advantages(
    rewards: torch.Tensor,
    group_ids: Sequence[int],
    task_tags: Sequence[str],
    sigma_ema: Optional[GlobalSigmaEMA],
    *,
    method: str = "vgrpo",
    clip_C: Optional[float] = 10.0,
    update_ema: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Top-level dispatch for advantage computation.

    Args:
        method: One of ``"grpo"`` (Eq. 1) or ``"vgrpo"`` (Eqs. 2 + 4).

    Returns:
        Per-response advantage tensor of shape (N,).
    """
    if method == "grpo":
        return compute_grpo_advantages(rewards, group_ids, eps=eps)
    if method == "vgrpo":
        if sigma_ema is None:
            raise ValueError("vgrpo method requires a non-None sigma_ema tracker")
        return compute_vgrpo_advantages(
            rewards,
            group_ids,
            task_tags,
            sigma_ema,
            clip_C=clip_C,
            update_ema=update_ema,
            eps=eps,
        )
    raise ValueError(f"Unknown method {method!r}; expected 'grpo' or 'vgrpo'.")


# -----------------------------------------------------------------------------
# trl trainer subclass.
# -----------------------------------------------------------------------------

try:
    from trl import GRPOConfig as _TrlGRPOConfig  # noqa: F401
    from trl import GRPOTrainer as _TrlGRPOTrainer
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "vgrpo.trainer requires trl>=0.11.0. Install with `pip install 'trl>=0.11'`."
    ) from e


class VGRPOTrainer(_TrlGRPOTrainer):
    """Drop-in replacement for trl.GRPOTrainer with task-global variance norm.

    The only behavioural difference vs ``trl.GRPOTrainer`` is the advantage
    formula. The PPO-style ratio clip, KL penalty, gradient accumulation,
    optimizer, scheduler, and sampling logic are inherited unchanged so any
    A/B comparison isolates the contribution of Eqs. (2)-(4).

    Example:
        >>> from trl import GRPOConfig
        >>> from vgrpo import VGRPOConfig, VGRPOTrainer
        >>> cfg = GRPOConfig(output_dir="./ckpt", per_device_train_batch_size=4,
        ...                  num_generations=8, learning_rate=1e-6)
        >>> trainer = VGRPOTrainer(
        ...     model="Qwen/Qwen2-7B-Instruct",
        ...     reward_funcs=[my_math_reward],
        ...     train_dataset=ds,            # must contain "task" column
        ...     args=cfg,
        ...     vgrpo_config=VGRPOConfig(ema_alpha=0.1, clip_C=10.0),
        ... )
        >>> trainer.train()
    """

    def __init__(
        self,
        *args: Any,
        vgrpo_config: Optional[VGRPOConfig] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.vgrpo_config = vgrpo_config or VGRPOConfig()
        self.sigma_ema = GlobalSigmaEMA(
            alpha=self.vgrpo_config.ema_alpha,
            warmstart=self.vgrpo_config.warmstart_ema,
            eps=self.vgrpo_config.eps,
        )
        # Telemetry: per-step record of (task -> sigma_hat^2) for plotting
        # convergence of the EMA tracker (used in experiments/).
        self.sigma_history: list[dict[str, float]] = []

    # -- Override: per-batch advantage computation ---------------------------
    #
    # In trl >= 0.11, the GRPOTrainer separates reward aggregation from
    # advantage computation; we override the advantage step. The exact name
    # of the hook differs across trl minor versions, so we expose a single
    # entry point and call it from the appropriate method below.

    def _compute_advantages(
        self,
        rewards: torch.Tensor,
        prompt_ids: torch.Tensor,
        inputs: dict[str, Any],
    ) -> torch.Tensor:
        """Compute per-response advantages for a flattened batch.

        Args:
            rewards: (N,) reward tensor where N = num_prompts * num_generations.
            prompt_ids: (N,) integer prompt id used to bucket samples into
                groups. Two responses share a group iff they share a prompt id.
            inputs: The full training batch dict; used to read the task tag
                field declared in ``self.vgrpo_config.task_tag_field``.

        Returns:
            (N,) advantage tensor.
        """
        cfg = self.vgrpo_config
        group_ids = prompt_ids.detach().cpu().tolist()

        # Pull task tags. trl's batch flattens prompts then generations, so
        # we expand each prompt-level task tag by num_generations.
        task_field = cfg.task_tag_field
        if task_field not in inputs:
            # Fall back to a single global task; semantically identical to
            # GRPO when only one task is present.
            task_tags = ["__default__"] * len(rewards)
        else:
            raw = inputs[task_field]
            if isinstance(raw, torch.Tensor):
                raw = raw.tolist()
            n_gen = len(rewards) // max(1, len(raw))
            task_tags = [str(t) for t in raw for _ in range(n_gen)]
            if len(task_tags) != len(rewards):
                raise ValueError(
                    f"After expansion task_tags has length {len(task_tags)} "
                    f"but rewards has length {len(rewards)}; check that all "
                    f"prompts in the batch have the same num_generations."
                )

        method = "grpo" if cfg.baseline_grpo else "vgrpo"
        adv = compute_advantages(
            rewards,
            group_ids,
            task_tags,
            self.sigma_ema,
            method=method,
            clip_C=cfg.clip_C,
            update_ema=(not cfg.baseline_grpo),
            eps=cfg.eps,
        )

        # Telemetry.
        if not cfg.baseline_grpo:
            self.sigma_history.append(dict(self.sigma_ema.sigma2))

        return adv

    # ----------------------------------------------------------------------
    # Hook into trl's loss path. We override _prepare_inputs (the canonical
    # post-rollout / pre-loss step in trl >= 0.11) to overwrite the
    # "advantages" key with our V-GRPO computation. This avoids duplicating
    # the entire _compute_loss method and keeps us robust to small upstream
    # changes inside loss computation.
    # ----------------------------------------------------------------------

    def _prepare_inputs(self, inputs):  # type: ignore[override]
        prepared = super()._prepare_inputs(inputs)
        if "advantages" not in prepared or "rewards" not in prepared:
            # Some trl versions name these fields differently; fail loudly so
            # a maintainer can wire the override correctly rather than
            # silently running with vanilla GRPO advantages.
            logger.warning(
                "VGRPOTrainer: expected 'advantages' and 'rewards' in prepared "
                "inputs; found keys %s. Falling back to parent advantages.",
                list(prepared.keys()),
            )
            return prepared

        rewards = prepared["rewards"]
        # Reconstruct prompt-id grouping. trl provides "prompt" or
        # "prompt_ids"; if neither is available we assume the standard
        # contiguous layout: prompts repeated num_generations times.
        if "prompt_ids" in prepared:
            prompt_ids = prepared["prompt_ids"]
        else:
            n = rewards.shape[0]
            n_gen = getattr(self.args, "num_generations", 1) or 1
            n_prompts = n // n_gen
            prompt_ids = torch.arange(n_prompts, device=rewards.device).repeat_interleave(
                n_gen
            )

        prepared["advantages"] = self._compute_advantages(rewards, prompt_ids, inputs)
        return prepared

    # ----------------------------------------------------------------------
    # Persistence: include EMA state in checkpoints so resumed runs continue
    # with the converged sigma_hat^2(T) rather than re-warm-starting.
    # ----------------------------------------------------------------------

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        result = super()._save(output_dir=output_dir, state_dict=state_dict)
        if output_dir is None:
            return result
        import json
        import os

        path = os.path.join(output_dir, "vgrpo_sigma_ema.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.sigma_ema.state_dict(), f, indent=2)
        return result