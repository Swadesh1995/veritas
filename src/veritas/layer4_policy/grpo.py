"""Group Relative Policy Optimisation (GRPO).

Reference: arXiv:2506.13351 (DRO), building on GRPO.

GRPO replaces PPO's value-function baseline with a *group-relative*
advantage: for each prompt, G rollouts are sampled, rewards are
normalised within the group, and the policy is updated against these
normalised advantages.  This eliminates the need for a separate critic
network and reduces memory footprint.

GRPO objective:
  L_GRPO = -E_{(x,y*), {o_i}^G}[
    sum_i 1/|o_i| sum_t min(r_t * Â_t, clip(r_t, 1-ε, 1+ε) * Â_t)
  ]
where:
  r_t = π_θ(o_{i,t} | x, o_{i,<t}) / π_ref(o_{i,t} | x, o_{i,<t})
  Â_t = (reward_i - mean(rewards)) / std(rewards)
"""
from __future__ import annotations

import numpy as np


def compute_group_advantages(rewards: np.ndarray) -> np.ndarray:
    """Group-relative advantage normalisation.

    Â_i = (reward_i - mean(rewards)) / std(rewards)

    Returns zeros if all rewards are equal (std = 0) to avoid div-by-zero.
    """
    rewards = np.asarray(rewards, dtype=float)
    std = float(np.std(rewards))
    if std < 1e-9:
        return np.zeros_like(rewards)
    return (rewards - np.mean(rewards)) / std


def clipped_surrogate(
    ratios: np.ndarray,
    advantages: np.ndarray,
    epsilon: float = 0.2,
) -> np.ndarray:
    """PPO-style clipped surrogate objective per token.

    clip_term = clip(r_t, 1-ε, 1+ε) * Â_t
    obj_t     = min(r_t * Â_t, clip_term)
    """
    clipped = np.clip(ratios, 1.0 - epsilon, 1.0 + epsilon)
    return np.minimum(ratios * advantages, clipped * advantages)


def compute_grpo_loss(
    ratios: np.ndarray,
    advantages: np.ndarray,
    epsilon: float = 0.2,
) -> float:
    """Compute the GRPO loss for a batch of rollouts.

    Args:
        ratios:     Shape (G, T) — π_θ / π_ref per token per rollout.
        advantages: Shape (G,)  — group-relative advantage per rollout.
        epsilon:    Clipping range.

    Returns:
        Scalar loss (negative expected clipped surrogate, averaged over tokens).
    """
    ratios = np.asarray(ratios, dtype=float)
    advantages = np.asarray(advantages, dtype=float)

    # Broadcast advantages (G,) → (G, T) for vectorised clipped surrogate
    adv_broadcast = advantages[:, np.newaxis] * np.ones_like(ratios)
    obj = clipped_surrogate(ratios, adv_broadcast, epsilon)  # (G, T)
    # Mean over tokens per rollout, then mean over rollouts
    return float(-obj.mean())
