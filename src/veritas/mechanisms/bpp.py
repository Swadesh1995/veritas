"""Bonus-Penalty Payment (BPP) mechanism.

Reference: arXiv:2410.23243 "Carrot and Stick: Eliciting Comparison Data and Beyond"

The BPP utility function is the unique (up to positive affine transformation)
payment function that induces truth-telling as a strict Bayesian Nash Equilibrium
for all uniformly dominant signal structures.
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
        signal_distribution: 1-D array [p0, p1] where p1 = P(signal=1).
            Must satisfy p1 > 0.5 for the "uniformly dominant" condition.
        n_samples: Monte-Carlo samples.
        rng: Optional numpy RNG for reproducibility.

    Returns:
        True if truth-telling dominates in both signal cases.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    p1 = float(signal_distribution[1])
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
