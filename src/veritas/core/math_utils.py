"""Shared mathematical utilities used across the framework."""
from __future__ import annotations

import numpy as np

_EPS = 1e-10


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    e = np.exp(x - np.max(x))
    return e / e.sum()


def log_softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax."""
    shifted = x - np.max(x)
    return shifted - np.log(np.exp(shifted).sum())


def brier_score(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Brier score: mean squared error between predictions and binary targets.

    Lower is better; used as a proper scoring rule in AceMAD.
    Note: we return the negated value so that higher = better (matches the
    paper's convention of rewarding accurate agents with positive scores).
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


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """Cross-entropy loss for one-hot targets over a sequence."""
    log_probs = log_softmax(logits)
    return float(-np.mean(log_probs[np.arange(len(targets)), targets]))
