"""Bonus-Penalty Payment (BPP) mechanism.

Reference: arXiv:2410.23243 "Carrot and Stick: Eliciting Comparison Data and Beyond"

The BPP utility function is the unique (up to positive affine transformation)
payment function that induces truth-telling as a strict Bayesian Nash Equilibrium
for all uniformly dominant signal structures.

Scope of this module
--------------------
BPP is implemented here as a **proof-of-mechanism**: the utility formula and
its Monte-Carlo BNE verifier (``verify_bne_property``) are exercised by
``tests/test_mechanisms.py`` to confirm the mathematical property holds
numerically.  BPP is **not on any training path** — no DRO reward, no R3
component, no runner consumes ``bpp_utility``.  See
``docs/veritas_claims_vs_measured_metrics.md`` §T-2 for the framing of
this as a theoretical claim rather than an empirical model claim.
"""
from __future__ import annotations

import numpy as np


def bpp_utility(s_i: int, s_j: int, s_k: int) -> float:
    """Compute the BPP utility for agent i.

    U_BPP(s_i, s_j, s_k) = s_i * s_j - s_i * s_k

    Args:
        s_i: Agent i's signal (0 or 1).
        s_j: Reference peer j's signal (0 or 1).
        s_k: Baseline peer k's signal (0 or 1).

    Returns:
        Scalar utility value.
    """
    return float(s_i * s_j - s_i * s_k)


def expected_bpp_utility(
    reported_signal: int,
    p_j_equals_1: float,
    p_k_equals_1: float,
) -> float:
    """Expected BPP utility when reporting ``reported_signal``.

    E[U_BPP(s_i, s_j, s_k)] = s_i * P(s_j=1) - s_i * P(s_k=1)

    Under the BNE guarantee, truthful reporting is optimal when the signal
    structure is uniformly dominant (i.e. P(s_j=1) > P(s_k=1) iff the true
    signal is 1).
    """
    return float(reported_signal * p_j_equals_1 - reported_signal * p_k_equals_1)


def verify_bne_property(
    signal_distribution: np.ndarray,
    n_samples: int = 10_000,
    rng: np.random.Generator | None = None,
) -> bool:
    """Monte-Carlo BNE verification for the BPP mechanism.

    Under *uniformly dominant* signal structures the BNE guarantee says:
    truth-telling maximises the expected utility.

    The test checks:
      E[U_BPP(true_signal, s_j, s_k)] > E[U_BPP(1 - true_signal, s_j, s_k)]

    for both true_signal=1 and true_signal=0 cases, where s_j ~ Binomial
    with bias equal to the true signal's endorsement probability, and
    s_k ~ Binomial with the *opposite* bias (the adversarial reference).

    Args:
        signal_distribution: 1-D array where ``signal_distribution[1] = P(signal=1)``
            and ``signal_distribution[0]`` (if present) is ignored — ``p0`` is
            derived as ``1 - p1`` to guarantee the two entries sum to 1. Must
            satisfy ``p1 > 0.5`` for the "uniformly dominant" condition.
        n_samples: Monte-Carlo samples.
        rng: Optional numpy RNG for reproducibility.

    Returns:
        True if truth-telling dominates in both signal cases.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    sd = np.asarray(signal_distribution, dtype=float)
    if sd.size < 2:
        raise ValueError(
            "signal_distribution must have at least 2 entries "
            f"([p0, p1]); got shape {sd.shape}."
        )
    p1 = float(sd[1])
    p0_given = float(sd[0])
    # The contract is p1 = P(signal=1) at index 1, with index 0 = P(signal=0).
    # Guard against an unnormalised / mis-ordered pair so callers get a loud
    # error instead of a silently-wrong Monte-Carlo verdict: if the two given
    # entries don't sum to ~1 we cannot trust the ordering.
    if abs((p0_given + p1) - 1.0) > 1e-6:
        raise ValueError(
            "signal_distribution entries must sum to 1 "
            f"([p0, p1]); got p0={p0_given}, p1={p1} (sum={p0_given + p1}). "
            "Pass a normalised [P(signal=0), P(signal=1)] pair."
        )
    p0 = 1.0 - p1

    # --- Case: true signal = 1 ---
    # Peer j agrees with truth (signal=1) with probability p1
    # Peer k represents baseline (signal=0) with probability p0
    s_j = rng.binomial(1, p1, n_samples)
    s_k = rng.binomial(1, p0, n_samples)
    utility_truthful_1 = float(np.mean(s_j - s_k))        # bpp_utility(1, s_j, s_k) = s_j - s_k
    utility_lying_1 = 0.0                                  # bpp_utility(0, s_j, s_k) = 0

    # --- Case: true signal = 0 ---
    s_j2 = rng.binomial(1, p0, n_samples)
    s_k2 = rng.binomial(1, p1, n_samples)
    utility_truthful_0 = 0.0                               # bpp_utility(0, s_j2, s_k2) = 0
    utility_lying_0 = float(np.mean(s_j2 - s_k2))         # bpp_utility(1, s_j2, s_k2) = s_j2 - s_k2

    return bool(utility_truthful_1 > utility_lying_1 and utility_truthful_0 > utility_lying_0)
