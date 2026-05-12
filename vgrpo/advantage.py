"""Core V-GRPO advantage computation.

Implements Equations (1)-(4) from the paper:

    Eq. (1) GRPO baseline:        A_i = (R_i - mu_G) / (sigma_G + eps)
    Eq. (2) V-GRPO numerator:     A_i^TG = (R_i - mu_G) / (sigma_hat(T_i) + eps)
    Eq. (3) EMA update:           sigma_hat^2(T) <- alpha * sigma_batch^2(T)
                                                     + (1 - alpha) * sigma_hat^2(T)
    Eq. (4) Hard clip:            A_i^final = clip(A_i^TG, -C, C)

Notation:
    A "group" is the set of n responses sampled for a single prompt q.
    "Task" T is a discrete tag (e.g. "math", "writing") shared across many
    prompts; the EMA tracker maintains one variance estimate per task.

Design choices:
    * sigma_hat is stored as the EMA of the *variance* (sigma^2), exactly as
      written in Eq. (3). The square root is taken at use-time. This avoids
      bias from EMA-ing a non-linear transform of the per-batch dispersion.
    * sigma_batch^2(T) is the within-task variance computed across all
      (prompt, response) pairs whose task tag is T in the current batch,
      pooled over groups. The pooled estimator is the natural choice: it
      gives equal weight to each (prompt, response) sample of the task and
      avoids degeneracy when a batch contains only one prompt for some task.
    * The first time a task is seen, sigma_hat^2(T) is *initialized* to the
      observed sigma_batch^2(T) rather than EMA-blended with an arbitrary
      initial value. This is the warm-start convention used in our
      experiments and corresponds to Assumption A3 (EMA stationarity) being
      approximately satisfied from the first training step.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

import torch

# -----------------------------------------------------------------------------
# Per-task EMA tracker for global reward dispersion.
# -----------------------------------------------------------------------------


@dataclass
class GlobalSigmaEMA:
    """EMA tracker for the per-task global reward variance sigma_hat^2(T).

    Args:
        alpha: EMA coefficient on the *new* per-batch variance. The paper
            uses alpha = 0.1 (Eq. 3).
        warmstart: If True, the first observation of a task initializes
            sigma_hat^2(T) directly to sigma_batch^2(T). If False, the
            standard EMA update is applied against an initial value of 1.0.
        eps: Numerical floor added when returning sigma_hat (not sigma_hat^2)
            to avoid division by zero. Matches the eps in Eq. (1)/(2).

    State:
        sigma2: Map task tag -> running EMA of sigma^2.
        n_updates: Map task tag -> number of EMA updates applied.
    """

    alpha: float = 0.1
    warmstart: bool = True
    eps: float = 1e-8
    sigma2: dict[str, float] = field(default_factory=dict)
    n_updates: dict[str, int] = field(default_factory=dict)

    def update(self, task: str, batch_sigma2: float) -> float:
        """Update the EMA for a single task; return the new sigma_hat^2(T).

        Implements Eq. (3) with optional first-observation warm-start.
        """
        if not math.isfinite(batch_sigma2) or batch_sigma2 < 0.0:
            raise ValueError(
                f"batch_sigma2 must be a finite non-negative scalar, got {batch_sigma2!r}"
            )
        if task in self.sigma2:
            new = self.alpha * batch_sigma2 + (1.0 - self.alpha) * self.sigma2[task]
        else:
            new = batch_sigma2 if self.warmstart else (
                self.alpha * batch_sigma2 + (1.0 - self.alpha) * 1.0
            )
        self.sigma2[task] = float(new)
        self.n_updates[task] = self.n_updates.get(task, 0) + 1
        return self.sigma2[task]

    def update_from_rewards(
        self,
        rewards: torch.Tensor,
        task_tags: Sequence[str],
        group_ids: Sequence[int],
    ) -> dict[str, float]:
        """Convenience: update one EMA step per task observed in a batch.

        For each task T that appears in `task_tags`, computes the pooled
        within-group variance over all groups belonging to T, and applies
        one EMA step. Returns the post-update sigma_hat^2(T) for each task
        touched.

        Pooled within-group variance:
            For task T, let G_T = {groups whose task is T}. For each
            group g in G_T, compute (R_i - mu_g)^2 for i in g, then average
            *all* of these squared deviations together (equal per-sample
            weighting). This is the natural cross-prompt estimator of
            within-task dispersion and matches Assumption A3.

        Args:
            rewards: (N,) flat reward tensor for the whole batch.
            task_tags: length-N sequence of task tags, one per response.
            group_ids: length-N sequence of integer group ids; responses
                sharing a group_id come from the same prompt.
        """
        if rewards.ndim != 1:
            raise ValueError(f"rewards must be 1-D, got shape {tuple(rewards.shape)}")
        if not (len(rewards) == len(task_tags) == len(group_ids)):
            raise ValueError(
                "rewards, task_tags and group_ids must have the same length"
            )

        out: dict[str, float] = {}
        # Bucket sample indices by (task, group).
        from collections import defaultdict

        by_task_group: dict[str, dict[int, list[int]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for i, (t, g) in enumerate(zip(task_tags, group_ids)):
            by_task_group[t][int(g)].append(i)

        for task, groups in by_task_group.items():
            sq_devs: list[torch.Tensor] = []
            for _, idx_list in groups.items():
                idx = torch.as_tensor(idx_list, dtype=torch.long, device=rewards.device)
                r = rewards.index_select(0, idx)
                # Population variance (1/n), matching sigma_G in Eq. (1).
                mu = r.mean()
                sq_devs.append((r - mu).pow(2))
            pooled = torch.cat(sq_devs).mean().item()
            out[task] = self.update(task, pooled)
        return out

    def sigma(self, task: str) -> float:
        """Return sigma_hat(T) = sqrt(sigma_hat^2(T)) for the given task.

        Falls back to 1.0 when the task has never been observed; this matches
        the convention that an unknown task incurs no rescaling relative to
        baseline GRPO until enough data has been seen.
        """
        s2 = self.sigma2.get(task, 1.0)
        return math.sqrt(s2 + self.eps)

    def state_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "warmstart": self.warmstart,
            "eps": self.eps,
            "sigma2": dict(self.sigma2),
            "n_updates": dict(self.n_updates),
        }

    def load_state_dict(self, state: dict) -> None:
        self.alpha = state["alpha"]
        self.warmstart = state["warmstart"]
        self.eps = state["eps"]
        self.sigma2 = dict(state["sigma2"])
        self.n_updates = dict(state["n_updates"])


# -----------------------------------------------------------------------------
# Advantage computations.
# -----------------------------------------------------------------------------


def _grouped_mean_std(
    rewards: torch.Tensor, group_ids: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mu_G, sigma_G) broadcast to per-sample shape (N,).

    mu_G[i] is the mean reward of the group containing sample i.
    sigma_G[i] is the population standard deviation of that group.
    """
    if rewards.ndim != 1:
        raise ValueError(f"rewards must be 1-D, got shape {tuple(rewards.shape)}")
    if len(rewards) != len(group_ids):
        raise ValueError("rewards and group_ids must have the same length")

    g = torch.as_tensor(group_ids, dtype=torch.long, device=rewards.device)
    n = rewards.shape[0]
    if n == 0:
        return rewards.clone(), rewards.clone()

    n_groups = int(g.max().item()) + 1 if n > 0 else 0
    counts = torch.zeros(n_groups, dtype=rewards.dtype, device=rewards.device)
    counts.scatter_add_(0, g, torch.ones_like(rewards))
    sums = torch.zeros(n_groups, dtype=rewards.dtype, device=rewards.device)
    sums.scatter_add_(0, g, rewards)
    means = sums / counts.clamp_min(1)
    centred = rewards - means.gather(0, g)
    sq = torch.zeros(n_groups, dtype=rewards.dtype, device=rewards.device)
    sq.scatter_add_(0, g, centred.pow(2))
    var = sq / counts.clamp_min(1)
    std = var.clamp_min(0.0).sqrt()
    return means.gather(0, g), std.gather(0, g)


def compute_grpo_advantages(
    rewards: torch.Tensor,
    group_ids: Sequence[int],
    eps: float = 1e-8,
) -> torch.Tensor:
    """Standard GRPO advantage, Eq. (1) in the paper.

        A_i = (R_i - mu_G(i)) / (sigma_G(i) + eps)

    Args:
        rewards: (N,) per-response reward.
        group_ids: length-N integer group ids; responses sharing a group_id
            were sampled from the same prompt.
        eps: Numerical floor added to sigma_G to avoid division by zero.

    Returns:
        (N,) advantage tensor, same dtype/device as `rewards`.
    """
    mu, sigma = _grouped_mean_std(rewards, group_ids)
    return (rewards - mu) / (sigma + eps)


def compute_vgrpo_advantages(
    rewards: torch.Tensor,
    group_ids: Sequence[int],
    task_tags: Sequence[str],
    sigma_ema: GlobalSigmaEMA,
    clip_C: Optional[float] = 10.0,
    update_ema: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """V-GRPO advantage with optional clip, Eqs. (2) + (4) in the paper.

        A_i^TG    = (R_i - mu_G(i)) / (sigma_hat(T_i) + eps)        [Eq. 2]
        A_i^final = clip(A_i^TG, -C, C)                             [Eq. 4]

    Args:
        rewards: (N,) per-response reward.
        group_ids: length-N integer group ids.
        task_tags: length-N task tags (strings).
        sigma_ema: per-task EMA tracker (modified in-place if update_ema).
        clip_C: Hard advantage clip (Eq. 4); pass None to disable. Paper uses C = 10.
        update_ema: If True (default), update the EMA *before* computing the
            advantage. This matches the paper's training-loop semantics: the
            current batch contributes to sigma_hat^2(T) and is then normalized
            by it. Set False for evaluation / ablation.
        eps: Same numerical floor as for GRPO.

    Returns:
        (N,) advantage tensor, same dtype/device as `rewards`.
    """
    if not (len(rewards) == len(group_ids) == len(task_tags)):
        raise ValueError(
            "rewards, group_ids and task_tags must have the same length"
        )

    mu, _ = _grouped_mean_std(rewards, group_ids)

    if update_ema:
        sigma_ema.update_from_rewards(rewards.detach(), task_tags, group_ids)

    # Build per-sample sigma_hat(T_i) tensor.
    sigma_hat_list = [sigma_ema.sigma(t) for t in task_tags]
    sigma_hat = torch.tensor(
        sigma_hat_list, dtype=rewards.dtype, device=rewards.device
    )
    adv = (rewards - mu) / (sigma_hat + eps)

    if clip_C is not None:
        if clip_C <= 0:
            raise ValueError(f"clip_C must be positive, got {clip_C}")
        adv = adv.clamp(min=-clip_C, max=clip_C)
    return adv