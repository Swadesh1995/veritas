"""R3: Reasoning Reflection Reward (token-level dense reward).

Reference: arXiv:2506.13351 "Direct Reasoning Optimization: Token-Level
Reasoning Reflectivity Meets Rubric Gates for Unverifiable Tasks"

The R3 metric assigns dense rewards at the *token level* of a chain-of-
thought (CoT) prefix, resolving the credit assignment problem of standard
RLHF which applies a single scalar to the entire sequence.

R3(t_k) = Var_{c ~ π_θ(·|x)} [ log P_θ(y* | x, c_{1:k}) ]

Tokens with high variance across sampled reasoning paths are "reasoning-
reflective": they determine whether the model reaches the correct answer.
These tokens receive amplified gradient signals during training.

.. warning::
   R3 is a *token-level diagnostic* that scores which reasoning tokens are
   pivotal — it is **not** a rollout-level reward.  ``np.var`` is large when
   the sampled continuations *disagree* about the reference answer's
   likelihood, so using ``aggregate_r3(...)`` directly as the GRPO scalar
   reward optimises the policy toward *inconsistency*.  The DRO trainer's
   rollout reward is answer correctness (``log P(y*|x, rollout)``, see
   ``veritas.layer4_policy.dro._correctness_reward``); R3 is retained here
   for token-attribution analysis, not for the reward path.

Convergence: 2-3× faster than PPO/DPO (arXiv:2506.13351).
"""
from __future__ import annotations

import warnings

import numpy as np

from veritas.core.types import LLMClient


def compute_r3_reward(
    prompt: str,
    reasoning_tokens: list[str],
    reference_answer: str,
    policy: LLMClient,
    n_samples: int = 8,
) -> np.ndarray:
    """Compute token-level R3 rewards for a reasoning chain.

    For each prefix length k ∈ [1, len(reasoning_tokens)]:
      1. Sample n_samples reasoning-path continuations from position k.
      2. Compute log P_θ(y* | x, c_{1:k}) for each sampled continuation.
      3. R3(t_k) = Var over the n_samples log-prob values.

    High variance at token k means that k is a "pivotal" reasoning token.

    Args:
        prompt:           The original question x.
        reasoning_tokens: The CoT token sequence [t_1, ..., t_K].
        reference_answer: The reference correct answer y*.
        policy:           LLMClient whose log-probs are used.
        n_samples:        Number of reasoning-path samples per prefix.
            Must be ≥ 1.  With ``n_samples == 1`` the per-prefix variance is
            identically zero (``np.var`` on one element with ``ddof=0``), so
            every advantage and gradient in GRPO collapses to zero — a
            behaviour some legacy tests deliberately pin to exercise the
            "no learning signal" branch.  A ``UserWarning`` is emitted in
            that case so it is not silent.

    Returns:
        np.ndarray of shape (K,) with R3 reward per reasoning token.

    Raises:
        ValueError: If ``n_samples < 1``.
    """
    if n_samples < 1:
        raise ValueError(
            f"R3 requires n_samples >= 1; got n_samples={n_samples}"
        )
    if n_samples == 1:
        warnings.warn(
            "compute_r3_reward called with n_samples=1: variance is "
            "identically zero, so every R3 reward will be 0.0 and no "
            "GRPO learning signal will flow through the advantages. "
            "Pass n_samples >= 2 for a non-degenerate signal.",
            UserWarning,
            stacklevel=2,
        )
    K = len(reasoning_tokens)
    r3_rewards = np.zeros(K)

    for k in range(K):
        prefix = " ".join(reasoning_tokens[: k + 1])
        log_probs = []
        for _ in range(n_samples):
            # Sample a continuation from the current prefix
            continuation = policy.generate(
                prompt + " " + prefix, temperature=1.0
            ).text
            # Evaluate how likely the reference answer is given (prompt, prefix, continuation)
            context = f"{prompt} {prefix} {continuation}"
            lp = policy.log_prob(reference_answer, context)
            log_probs.append(lp)

        r3_rewards[k] = float(np.var(log_probs))

    return r3_rewards


def aggregate_r3(r3_rewards: np.ndarray) -> float:
    """Mean R3 reward across all reasoning tokens."""
    return float(np.mean(r3_rewards))
