"""Shared mathematical utilities used across the framework."""
from __future__ import annotations

import numpy as np

_EPS = 1e-10


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax, normalised along the last axis.

    An empty last axis or an all-``-inf`` row has no valid distribution to
    return; rather than emit silent ``nan`` (0/0), we return a uniform
    distribution over the axis (or the empty array unchanged), so downstream
    consumers get a well-defined, finite result.
    """
    x = np.asarray(x, dtype=float)
    if x.shape[-1] == 0:
        return x.copy()
    mx = np.max(x, axis=-1, keepdims=True)
    # All-(-inf) rows would make (x - mx) = nan; detect and fall back to uniform.
    finite_max = np.isfinite(mx)
    safe_mx = np.where(finite_max, mx, 0.0)
    e = np.exp(x - safe_mx)
    denom = e.sum(axis=-1, keepdims=True)
    out = np.divide(e, denom, out=np.zeros_like(e), where=denom > 0)
    # Rows with no finite entries → uniform.
    if not finite_max.all():
        uniform = np.full_like(out, 1.0 / x.shape[-1])
        out = np.where(finite_max, out, uniform)
    return out


def log_softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax, normalised along the last axis.

    Returns the empty array unchanged for an empty last axis.  All-``-inf``
    rows fall back to a uniform log-distribution rather than propagating nan.
    """
    x = np.asarray(x, dtype=float)
    if x.shape[-1] == 0:
        return x.copy()
    mx = np.max(x, axis=-1, keepdims=True)
    finite_max = np.isfinite(mx)
    safe_mx = np.where(finite_max, mx, 0.0)
    shifted = x - safe_mx
    # All-(-inf) rows make ``exp(shifted).sum() == 0`` → ``log(0) = -inf``; the
    # subtraction then yields nan.  Compute under errstate to silence the
    # transient warning, then overwrite those rows with a uniform fallback.
    with np.errstate(divide="ignore", invalid="ignore"):
        out = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    if not finite_max.all():
        uniform = np.full_like(out, -np.log(x.shape[-1]))
        out = np.where(finite_max, out, uniform)
    return out


def brier_score(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Negated Brier score: ``-mean((predictions - targets) ** 2)``.

    Higher is better (value in ``[-1, 0]``). Returned negated so it can be
    used directly as a reward signal, matching AceMAD's convention of
    rewarding accurate agents with larger scores.
    """
    predictions = np.asarray(predictions, dtype=float)
    targets = np.asarray(targets, dtype=float)
    return -float(np.mean((predictions - targets) ** 2))


def pmi(log_conditional: float, log_marginal: float) -> float:
    """Pointwise Mutual Information: log P(a|b) - log P(a).

    Args:
        log_conditional: log P(a | b) — probability of a given b.
        log_marginal:    log P(a)     — marginal probability of a.

    Returns PMI clamped to [-50, 50] to avoid ±∞.
    """
    return float(np.clip(log_conditional - log_marginal, -50.0, 50.0))


def entropy(probs: np.ndarray) -> float:
    """Shannon entropy in nats."""
    p = np.clip(probs, _EPS, 1.0)
    return float(-np.sum(p * np.log(p)))
