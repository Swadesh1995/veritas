"""Evaluation metrics for VERITAS.

Includes:
  - AUROC (wraps sklearn)
  - HalluScore — weighted harmonic mean (HalluScan composite)
  - HaluBOK — entity-level error rate (KGHaluBench breadth-of-knowledge)
  - HaluDOK — fact-level error rate (KGHaluBench depth-of-knowledge)
  - Recall@k — for HART attribution evaluation
  - Precision / Recall / F1 helpers
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC for hallucination detection.

    Args:
        scores: Hallucination scores ∈ [0, 1], shape (N,).
        labels: Binary ground-truth labels (1 = hallucination), shape (N,).

    Returns:
        AUROC ∈ [0, 1].
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2:
        raise ValueError("AUROC requires at least one positive and one negative sample.")
    return float(roc_auc_score(labels, scores))


def halluscore(
    precision: float,
    recall: float,
    f1: float,
    weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3),
) -> float:
    """HalluScan composite score: weighted harmonic mean of P, R, F1.

    The default equal weights match the HalluScan paper (arXiv:2605.02443).
    """
    w_p, w_r, w_f = weights
    if abs(w_p + w_r + w_f - 1.0) > 1e-6:
        raise ValueError("Weights must sum to 1.0")
    values = np.array([precision, recall, f1])
    w = np.array([w_p, w_r, w_f])
    if np.any(values <= 0):
        return 0.0
    harmonic_denom = np.sum(w / values)
    return float(1.0 / harmonic_denom)


def halubok(entity_errors: int, total_entities: int) -> float:
    """HaluBOK: entity-level error rate (Hallucination Breadth of Knowledge).

    Lower is better; KGHaluBench (arXiv:2602.19643).
    """
    if total_entities == 0:
        return 0.0
    return float(entity_errors / total_entities)


def haludok(fact_errors: int, total_facts: int) -> float:
    """HaluDOK: fact-level error rate (Hallucination Depth of Knowledge).

    Lower is better; KGHaluBench (arXiv:2602.19643).
    """
    if total_facts == 0:
        return 0.0
    return float(fact_errors / total_facts)


def recall_at_k(
    predictions: list,
    ground_truth: list,
    k: int = 1,
) -> float:
    """Recall@k for attribution / retrieval tasks.

    Args:
        predictions: Ranked list of predicted items.
        ground_truth: Set of correct items.
        k: Cutoff rank.

    Returns:
        1.0 if any ground_truth item appears in the top-k predictions,
        else 0.0.
    """
    if not ground_truth:
        return 0.0
    top_k = set(predictions[:k])
    relevant = set(ground_truth)
    return float(len(top_k & relevant) > 0)


def precision_recall_f1(
    tp: int,
    fp: int,
    fn: int,
) -> tuple[float, float, float]:
    """Compute precision, recall, and F1 from confusion matrix counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return float(precision), float(recall), float(f1)
