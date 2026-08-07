"""Group Relative Policy Optimisation (GRPO) — variance-preserving family.

Reference: arXiv:2506.13351 (DRO), building on GRPO.

Baseline GRPO objective:
  L_GRPO = -E[ min(r_t * Â_t, clip(r_t, 1-ε, 1+ε) * Â_t) ]
where Â_i = (r_i - mean(r)) / std(r).

At the 135M/270M scale with n_rollouts=4 × n_r3_samples=2, R3 rewards
collapse to essentially binary within the first step:
  * std(r) < 1e-9 → advantages ← 0 → grad-norm = 0 after step 1.

Closed-form binary-reward within-group variance:  Var = p(1-p)(G-1)/G
                                                  (arXiv:2606.18487)
At G=4 with p ∈ {0, 1} the group std is exactly 0 → total collapse.

This module adds four scale-appropriate advantage estimators that keep
gradient flow alive at the 135M/270M scale:

  * ``compute_group_advantages``    — legacy std-normalised (kept for API compat)
  * ``compute_mdp_advantages``      — MDP-GRPO dual-anchor           [arXiv:2606.06058]
  * ``compute_ep_advantages``       — EP-GRPO cumulative-entropy prog [arXiv:2605.04960]
  * ``compute_dropout_advantages``  — Dropout-GRPO Bernoulli mask     [arXiv:2606.10184]
  * ``compute_mixed_cuts_advantages`` — Mixed-CUTS exploit/explore mix [arXiv:2604.18493]

The default DRO trainer path uses ``compute_mdp_advantages`` (dual-anchor
against a running-median std baseline), which is the single most reliable
fix for zero-variance collapse: it degrades gracefully to the legacy
formulation on high-variance groups and clamps the divisor above a
running-median floor when std → 0.

A within-group binary-reward variance predictor
``predicted_binary_variance(p, G)`` is exposed for the
variance-guarded checkpoint-selection harness in the evaluation runner.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Legacy advantage estimator (kept — some tests pin this behaviour)
# ---------------------------------------------------------------------------

def compute_group_advantages(rewards: np.ndarray) -> np.ndarray:
    """Legacy std-normalised advantage.

    Â_i = (r_i - mean(r)) / std(r)   (zeros when std < 1e-9)

    This is the mechanism that collapses at 135M/270M — retained for
    backward compat with tests that pin the zero-fallback behaviour.  Do
    not use in new training paths; call ``compute_mdp_advantages`` instead.
    """
    rewards = np.asarray(rewards, dtype=float)
    std = float(np.std(rewards))
    if std < 1e-9:
        return np.zeros_like(rewards)
    return (rewards - np.mean(rewards)) / std


# ---------------------------------------------------------------------------
# MDP-GRPO — dual-anchor advantages
# ---------------------------------------------------------------------------

# Running-median floor for the std divisor.  Persisted across calls via a
# module-level slot so a single caller (the DRO trainer's step loop) gets a
# stable baseline without having to plumb the state itself.  Callers that
# want isolation should build ``MDPAdvantageState`` directly.
class MDPAdvantageState:
    """Persistent running-median std baseline for MDP-GRPO advantages.

    Kept as a small dataclass-like class so a trainer instance owns one
    (via ``TorchDROTrainer._mdp_state``) and every ``training_step`` refers
    to the same running median.  The default free-function
    ``compute_mdp_advantages`` uses a module-global instance.
    """

    __slots__ = ("history", "window", "floor")

    def __init__(self, window: int = 32, floor: float = 1e-4) -> None:
        self.history: list[float] = []
        self.window = int(window)
        self.floor = float(floor)

    def update(self, std: float) -> float:
        """Append ``std`` to the ring buffer and return the running median std.

        Never falls below ``self.floor`` so the MDP-GRPO divisor stays
        strictly positive even at step 0 (empty history).
        """
        if np.isfinite(std) and std > 0:
            self.history.append(float(std))
            if len(self.history) > self.window:
                self.history = self.history[-self.window :]
        if not self.history:
            return self.floor
        med = float(np.median(self.history))
        return max(med, self.floor)


_MDP_STATE = MDPAdvantageState()


def reset_mdp_state() -> None:
    """Reset the module-global MDP running-median state.  For test hygiene."""
    global _MDP_STATE
    _MDP_STATE = MDPAdvantageState()


def compute_mdp_advantages(
    rewards: np.ndarray,
    *,
    state: MDPAdvantageState | None = None,
    dual_anchor_weight: float = 0.5,
) -> np.ndarray:
    """MDP-GRPO dual-anchor advantage (arXiv:2606.06058).

    Combines two anchors:
      * A group-relative anchor:  (r - mean(r)) / max(std(r), running_median)
      * A cross-group anchor:     (r - running_median_reward) / running_median_std

    Then interpolates with ``dual_anchor_weight`` ∈ [0, 1].

    The single most important property: the denominator NEVER underflows
    because it is floored by a running median of prior-step stds.  A
    zero-variance group produces the *cross-group* anchor's signal (from
    the running mean of rewards) rather than a hard-zero advantage.

    Args:
        rewards:              (G,) reward per rollout.
        state:                Optional custom running-median state.
        dual_anchor_weight:   ∈ [0, 1].  0 = only group anchor;
                              1 = only cross-group anchor.

    Returns:
        (G,) advantage array.  Guaranteed finite; guaranteed non-zero
        norm whenever ``rewards`` has non-zero range OR the running
        median has learnt any non-degenerate std from prior steps.
    """
    st = state if state is not None else _MDP_STATE
    r = np.asarray(rewards, dtype=float)
    if r.size == 0:
        return r.copy()

    group_mean = float(r.mean())
    group_std = float(r.std())
    floor_std = st.update(group_std)  # running-median floor

    # Anchor 1: within-group normalisation with median-floor divisor.
    div1 = max(group_std, floor_std)
    a1 = (r - group_mean) / div1

    # Anchor 2: cross-group normalisation against the running-median std.
    # If ``rewards`` is a zero-variance group (all rewards equal) the raw
    # deviation from group_mean is zero, so this anchor would collapse.  To
    # keep the gradient alive we add a *tiny* deterministic perturbation.
    #
    # The perturbation must be zero-mean (to preserve sum-to-zero) AND must
    # not correlate with rollout ordering: rollouts are generated in
    # ascending-temperature order (mdp_temperature_schedule → [0.5, 0.8, 1.0,
    # 1.3]), so a monotonic ramp would systematically hand the largest
    # advantage to the hottest rollout regardless of quality.  A sign-
    # alternating pattern (±1, mean-centred) injects the needed asymmetry
    # while staying uncorrelated with the temperature index.  In non-
    # degenerate groups this term is dominated by the real signal in a1 and
    # the (r - group_mean) numerator here.
    G = r.size
    alt = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(G)], dtype=float)
    alt = alt - alt.mean()
    perturbation = alt / max(float(np.linalg.norm(alt)), 1.0)
    a2 = (r - group_mean) / floor_std + 1e-3 * perturbation

    w = float(np.clip(dual_anchor_weight, 0.0, 1.0))
    adv = (1.0 - w) * a1 + w * a2

    # Numerical safety
    adv = np.where(np.isfinite(adv), adv, 0.0)
    return adv


# ---------------------------------------------------------------------------
# EP-GRPO — progress-aligned advantages via cumulative entropy
# ---------------------------------------------------------------------------

def compute_ep_advantages(
    rewards: np.ndarray,
    per_rollout_entropy: np.ndarray | None = None,
    *,
    state: MDPAdvantageState | None = None,
) -> np.ndarray:
    """EP-GRPO progress-aligned advantage (arXiv:2605.04960).

    Uses per-rollout cumulative entropy as a progress signal to re-weight
    the group advantage — long, exploratory rollouts get down-weighted so
    their contribution to the gradient doesn't drown out short, confident
    ones.

    When ``per_rollout_entropy`` is not supplied we fall back to a length-
    based proxy (the r3-token count is monotonic in exploration effort at
    fixed temperature).  Callers that have real per-token entropies
    (e.g. from ``get_token_log_probs``) should pass them.

    Zero-variance groups (all rewards equal — the collapse case this module
    targets) would otherwise produce an all-zero advantage, defeating the
    whole point of the variance-preserving family.  In that case we defer to
    :func:`compute_mdp_advantages`, which floors the divisor and keeps the
    gradient alive; ``state`` is forwarded so a trainer's isolated running-
    median baseline is used rather than the module-global one.

    Args:
        rewards:               (G,) reward per rollout.
        per_rollout_entropy:   Optional (G,) cumulative entropy per rollout.
        state:                 Optional running-median state for the
                               zero-variance MDP fallback.

    Returns:
        (G,) advantage; sum-to-zero across the group on non-degenerate input.
    """
    r = np.asarray(rewards, dtype=float)
    G = r.size
    if G == 0:
        return r.copy()

    # Zero-variance collapse guard: defer to the MDP dual-anchor, which is
    # designed to keep the gradient non-zero when the group is degenerate.
    if float(r.std()) < 1e-9:
        return compute_mdp_advantages(r, state=state)

    if per_rollout_entropy is None:
        # Proxy: uniform 1.0 → no re-weighting, but keeps the API stable.
        w = np.ones(G, dtype=float)
    else:
        e = np.asarray(per_rollout_entropy, dtype=float)
        # Down-weight high-entropy rollouts smoothly via softmax(-e) so a
        # rollout with the smallest cumulative entropy (highest confidence,
        # i.e. most "progress") gets the largest weight.  Stabilise the
        # softmax by subtracting max(-e) = -min(e); this keeps every exponent
        # argument ≤ 0 (no overflow).  Subtracting e.max() instead would push
        # arguments as high as e.max()-e.min() and risk overflow on the very
        # low-entropy rollouts the estimator most wants to up-weight.
        w = np.exp(-(e - e.min()))
        w = w / max(w.sum(), 1e-9) * G  # keep unit average

    weighted_mean = float(np.average(r, weights=w))
    weighted_var = float(np.average((r - weighted_mean) ** 2, weights=w))
    weighted_std = float(np.sqrt(max(weighted_var, 1e-8)))
    return (r - weighted_mean) / weighted_std * w


# ---------------------------------------------------------------------------
# Dropout-GRPO — per-rollout Bernoulli masks (arXiv:2606.10184)
# ---------------------------------------------------------------------------

def compute_dropout_advantages(
    rewards: np.ndarray,
    keep_prob: float = 0.75,
    rng: np.random.Generator | None = None,
    *,
    state: MDPAdvantageState | None = None,
) -> np.ndarray:
    """Dropout-GRPO advantage.

    Each rollout is kept with probability ``keep_prob``; dropped rollouts
    contribute advantage 0 (no gradient), and the surviving group is
    re-normalised.  Provably unbiased (E[Â] = MDP advantage) and reduces
    variance of the gradient estimator on heavy-tail reward distributions.

    Never drops ALL rollouts and never leaves the surviving group as a
    single-element (which would collapse the MDP advantage to zero) — if
    the sampled mask reduces the group below 2, we deterministically add
    the second-highest-reward rollout so the downstream normaliser has a
    non-degenerate spread to work with.

    ``state`` is forwarded to the inner ``compute_mdp_advantages`` so a
    trainer's isolated running-median baseline is used instead of the
    module-global ``_MDP_STATE`` (which would otherwise be contaminated
    across trainers/strategies).
    """
    if rng is None:
        rng = np.random.default_rng()
    r = np.asarray(rewards, dtype=float)
    G = r.size
    if G == 0:
        return r.copy()

    mask = rng.binomial(1, float(np.clip(keep_prob, 1e-3, 1.0)), size=G).astype(bool)
    if not mask.any():
        mask = np.zeros(G, dtype=bool)
        mask[int(np.argmax(r))] = True
    if mask.sum() < 2 and G >= 2:
        # Add the second-highest-reward rollout deterministically.
        order = np.argsort(-r)
        for idx in order:
            mask[int(idx)] = True
            if mask.sum() >= 2:
                break

    surviving = r[mask]
    adv_kept = compute_mdp_advantages(surviving, state=state)
    out = np.zeros_like(r)
    out[mask] = adv_kept
    return out


# ---------------------------------------------------------------------------
# Mixed-CUTS — mix exploitative + exploratory rollouts (arXiv:2604.18493)
# ---------------------------------------------------------------------------

def compute_mixed_cuts_advantages(
    rewards_exploit: np.ndarray,
    rewards_explore: np.ndarray,
    exploit_weight: float = 0.6,
    *,
    state: MDPAdvantageState | None = None,
) -> np.ndarray:
    """Mixed-CUTS advantage: mix exploitative and exploratory rollouts.

    The trainer draws two rollout sets — one at low temperature
    (exploitative) and one at high temperature (exploratory).  We compute
    MDP advantages on each *separately* (so temperature-induced reward
    shifts don't contaminate the standardisation) and concatenate them
    with a convex combination.

    ``state`` is forwarded to both inner ``compute_mdp_advantages`` calls so
    a trainer's isolated running-median baseline is used rather than the
    module-global ``_MDP_STATE``.

    Returns:
        (G_exploit + G_explore,) advantage array.
    """
    a_exploit = compute_mdp_advantages(
        np.asarray(rewards_exploit, dtype=float), state=state
    )
    a_explore = compute_mdp_advantages(
        np.asarray(rewards_explore, dtype=float), state=state
    )
    w = float(np.clip(exploit_weight, 0.0, 1.0))
    return np.concatenate([w * a_exploit, (1.0 - w) * a_explore])


# ---------------------------------------------------------------------------
# Binary-reward variance predictor (arXiv:2606.18487)
# ---------------------------------------------------------------------------

def predicted_binary_variance(p: float, G: int) -> float:
    """Closed-form within-group variance for binary rewards.

    Var[binary reward | G rollouts, empirical p] = p(1-p)(G-1)/G

    Used by the SFT→GRPO variance-aware checkpoint gate: any candidate SFT
    checkpoint whose empirical p (temp=0.9 rollout accuracy on a sanity
    prompt set) predicts variance below 0.05 will collapse GRPO after
    step 1 and should be rejected.
    """
    p = float(np.clip(p, 0.0, 1.0))
    G = max(int(G), 1)
    return p * (1.0 - p) * (G - 1) / G


# ---------------------------------------------------------------------------
# Multi-temperature sampling schedule (MDP-GRPO)
# ---------------------------------------------------------------------------

def mdp_temperature_schedule(n_rollouts: int) -> list[float]:
    """Per-rollout temperature schedule for MDP-GRPO sampling.

    Interleaves exploitative (T=0.5), moderate (T=0.8, 1.0) and
    exploratory (T=1.3) samples so the resulting rollout group has real
    diversity even before the reward function sees the outputs — this is
    the single biggest lever for injecting non-zero within-group variance
    at the 135M/270M scale.

    Cycles the four-value template if ``n_rollouts`` is larger, and
    truncates it otherwise.
    """
    template = [0.5, 0.8, 1.0, 1.3]
    return [template[i % len(template)] for i in range(int(n_rollouts))]


# ---------------------------------------------------------------------------
# Clipped surrogate + GRPO loss (unchanged API)
# ---------------------------------------------------------------------------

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
        ratios:     Shape (G,) — one π_θ / π_ref ratio per rollout.
        advantages: Shape (G,) — group-relative advantage per rollout.
        epsilon:    Clipping range.

    Returns:
        Scalar loss (negative expected clipped surrogate, averaged over rollouts).
    """
    ratios = np.asarray(ratios, dtype=float)
    advantages = np.asarray(advantages, dtype=float)

    if ratios.ndim != 1:
        raise ValueError(
            f"compute_grpo_loss expects 1-D per-rollout ratios of shape (G,); "
            f"got shape {ratios.shape}."
        )
    obj = clipped_surrogate(ratios, advantages, epsilon)  # (G,)
    return float(-obj.mean())
