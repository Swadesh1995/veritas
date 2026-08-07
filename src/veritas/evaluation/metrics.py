"""Evaluation metrics for VERITAS.

Includes:
  - AUROC (wraps sklearn)
  - HalluScore — weighted harmonic mean (HalluScan composite)
  - Recall@k — for HART attribution evaluation
  - Precision / Recall / F1 helpers
  - Statistical rigor: bootstrap CIs, McNemar/Wilcoxon paired tests, Cohen's h
  - Calibration: ECE (equal-width binning), Brier score, reliability diagram
  - Selective prediction: AURC (area under risk-coverage curve)

All primary metrics accept a ``seed`` for reproducibility where randomness is
involved (only ``bootstrap_ci`` currently); every other metric is deterministic.
"""
from __future__ import annotations

from typing import Callable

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
    if any(w < 0 for w in (w_p, w_r, w_f)):
        raise ValueError("Weights must be non-negative")
    values = np.array([precision, recall, f1])
    w = np.array([w_p, w_r, w_f])
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("precision, recall, f1 must lie in [0, 1]")
    if np.any(values <= 0):
        return 0.0
    harmonic_denom = np.sum(w / values)
    return float(1.0 / harmonic_denom)


def recall_at_k(
    predictions: list,
    ground_truth: list,
    k: int = 1,
) -> float:
    """Classical Recall@k = |top_k ∩ relevant| / |relevant|.

    Returns 0.0 when ``ground_truth`` is empty.
    """
    if not ground_truth:
        return 0.0
    top_k = set(predictions[:k])
    relevant = set(ground_truth)
    return len(top_k & relevant) / len(relevant)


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


# ---------------------------------------------------------------------------
# Statistical rigor: bootstrap CIs and paired significance tests
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float] | None = None,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Nonparametric bootstrap CI for an arbitrary statistic.

    Args:
        values:        1-D array of per-item observations.
        statistic_fn:  Callable ``(array) -> scalar``; defaults to
                       :func:`numpy.mean`.
        n_boot:        Number of bootstrap resamples.
        alpha:         Two-sided significance level (0.05 → 95% CI).
        seed:          RNG seed for reproducibility.

    Returns:
        Tuple ``(point, low, high)`` — the observed statistic and the
        two-sided (1-α) confidence interval.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    fn: Callable[[np.ndarray], float] = statistic_fn if statistic_fn is not None else np.mean  # type: ignore[assignment]
    point = float(fn(arr))
    rng = np.random.default_rng(int(seed))
    n = arr.shape[0]
    boot = np.empty(int(n_boot), dtype=float)
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(fn(arr[idx]))
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return point, lo, hi


def bootstrap_ci_paired(
    values_a: np.ndarray,
    values_b: np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI on the paired difference ``mean(a) - mean(b)``.

    Pairs the two arrays index-wise and resamples pairs (not independently),
    which is the only correct bootstrap for paired designs.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"bootstrap_ci_paired requires equal-length inputs; got {a.shape} vs {b.shape}"
        )
    diffs = a - b
    return bootstrap_ci(diffs, np.mean, n_boot=n_boot, alpha=alpha, seed=seed)


def mcnemar_p(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> float:
    """McNemar's exact test on paired binary predictions.

    Compares two classifiers on the same items.  Reports the two-sided
    p-value under the null hypothesis ``P(A correct, B wrong) == P(A wrong,
    B correct)``.  Uses the exact binomial formulation (robust when the
    discordant count is small — the χ² approximation over-rejects there).

    Args:
        y_true:   Ground-truth binary labels, shape (N,).
        y_pred_a: Classifier A's predictions, shape (N,).
        y_pred_b: Classifier B's predictions, shape (N,).

    Returns:
        p-value ∈ [0, 1].
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred_a = np.asarray(y_pred_a, dtype=int)
    y_pred_b = np.asarray(y_pred_b, dtype=int)
    correct_a = (y_pred_a == y_true).astype(int)
    correct_b = (y_pred_b == y_true).astype(int)
    b = int(((correct_a == 1) & (correct_b == 0)).sum())
    c = int(((correct_a == 0) & (correct_b == 1)).sum())
    n = b + c
    if n == 0:
        return 1.0
    # Exact two-sided binomial p-value with p=0.5.
    from math import comb
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def wilcoxon_paired_p(
    a: np.ndarray,
    b: np.ndarray,
) -> float:
    """Wilcoxon signed-rank test on paired continuous samples.

    Falls back to a normal-approximation p-value when scipy is unavailable
    so the function has no hard scipy dependency.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"wilcoxon_paired_p requires equal-length inputs; got {a.shape} vs {b.shape}"
        )
    diffs = a - b
    diffs = diffs[np.abs(diffs) > 0]  # drop zero-diff pairs (Wilcoxon zero method)
    n = diffs.size
    if n == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon  # type: ignore[import-untyped]
        return float(wilcoxon(diffs).pvalue)
    except ImportError:  # pragma: no cover - defensive
        # Normal approximation: W ~ N(n(n+1)/4, n(n+1)(2n+1)/24)
        ranks = _rankdata(np.abs(diffs))
        signed = np.sign(diffs) * ranks
        W_plus = float(signed[signed > 0].sum())
        mu = n * (n + 1) / 4.0
        sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        if sigma < 1e-12:
            return 1.0
        z = (W_plus - mu) / sigma
        # Two-sided p-value from standard normal
        from math import erf, sqrt
        p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0))))
        return float(min(1.0, max(0.0, p)))


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Rank an array with average-rank tie handling (scipy-free)."""
    v = np.asarray(values, dtype=float)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty_like(v)
    ranks[order] = np.arange(1, v.size + 1, dtype=float)
    # Average ties
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros_like(counts, dtype=float)
        np.add.at(sums, inv, ranks)
        avg = sums / counts
        ranks = avg[inv]
    return ranks


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions (paired McNemar companion).

    h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))
    Small: 0.2, Medium: 0.5, Large: 0.8.
    """
    p1c = float(np.clip(p1, 0.0, 1.0))
    p2c = float(np.clip(p2, 0.0, 1.0))
    return float(2.0 * (np.arcsin(np.sqrt(p1c)) - np.arcsin(np.sqrt(p2c))))


# ---------------------------------------------------------------------------
# Post-hoc calibration: temperature scaling (Guo et al., 2017)
# ---------------------------------------------------------------------------


class TemperatureScaler:
    """Single-parameter temperature scaling for confidence calibration.

    Fits a scalar ``T > 0`` that divides the (summed) sequence log-probs
    before the softmax, minimising the negative log-likelihood of the
    correctness labels on a HELD-OUT calibration split.  Temperature scaling
    (Guo et al., 2017, arXiv:1706.04599) is the standard post-hoc calibrator:

      * It NEVER changes the arg-max (so accuracy is untouched) — it only
        rescales the confidence distribution.
      * ``T > 1`` softens an over-confident model; ``T < 1`` sharpens an
        under-confident one.  Base ≤270M models are wildly over-confident
        (summed log-probs saturate the softmax), so the fitted ``T`` is
        expected to be ``≫ 1``.

    The fit is a 1-D search over ``log T`` (coarse log-grid → local refine),
    with no scipy dependency.  It cannot make NLL worse than the ``T=1``
    baseline on the fitted objective by construction (T=1 is always in the
    search set).
    """

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    @staticmethod
    def _softmax_conf_and_pick(logits_row: np.ndarray, T: float) -> tuple[int, float]:
        """Arg-max index + its softmax probability at temperature ``T``."""
        z = np.asarray(logits_row, dtype=float) / max(T, 1e-6)
        z = z - z.max()
        p = np.exp(z)
        p /= max(p.sum(), 1e-12)
        pick = int(np.argmax(p))
        return pick, float(p[pick])

    @classmethod
    def _nll(cls, logit_matrix: np.ndarray, correct_idx: np.ndarray, T: float) -> float:
        """Mean NLL of the gold choice under a temperature-scaled softmax.

        Uses the gold-choice probability (not the arg-max), which is the
        proper scoring rule temperature scaling minimises.
        """
        total = 0.0
        n = 0
        for row, gold in zip(logit_matrix, correct_idx):
            z = np.asarray(row, dtype=float) / max(T, 1e-6)
            z = z - z.max()
            p = np.exp(z)
            p /= max(p.sum(), 1e-12)
            gi = int(gold)
            if 0 <= gi < p.size:
                total += -float(np.log(max(p[gi], 1e-12)))
                n += 1
        return total / n if n else float("inf")

    def fit(
        self,
        logit_matrix: list[np.ndarray] | np.ndarray,
        correct_idx: np.ndarray,
        *,
        grid: tuple[float, float] = (0.5, 50.0),
        n_coarse: int = 40,
    ) -> "TemperatureScaler":
        """Fit ``T`` by minimising gold-choice NLL over a log-grid + refine.

        ``logit_matrix`` is a list/array of per-row choice log-prob vectors
        (ragged rows allowed — each row scored independently).  ``correct_idx``
        is the gold-choice index per row.
        """
        rows = list(logit_matrix)
        gold = np.asarray(correct_idx, dtype=int)
        if not rows or gold.size == 0:
            self.temperature = 1.0
            return self
        lo, hi = grid
        coarse = np.geomspace(max(lo, 1e-3), hi, int(n_coarse))
        # Always include T=1 so the fit can never do worse than no scaling.
        candidates = np.unique(np.concatenate([coarse, np.array([1.0])]))
        best_T = 1.0
        best_nll = float("inf")
        for T in candidates:
            nll = self._nll(rows, gold, float(T))
            if nll < best_nll:
                best_nll = nll
                best_T = float(T)
        # Local refine: 20-point linear grid in the neighbourhood of best_T.
        span = best_T * 0.5
        fine = np.linspace(max(1e-3, best_T - span), best_T + span, 20)
        for T in fine:
            nll = self._nll(rows, gold, float(T))
            if nll < best_nll:
                best_nll = nll
                best_T = float(T)
        self.temperature = float(best_T)
        return self

    def transform(
        self, logit_matrix: list[np.ndarray] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pick_idx, pick_confidence)`` arrays at the fitted ``T``.

        The pick index is unchanged from ``T=1`` (temperature is monotone), so
        accuracy computed from these picks equals the raw accuracy — only the
        confidence is recalibrated.
        """
        picks: list[int] = []
        confs: list[float] = []
        for row in logit_matrix:
            pick, conf = self._softmax_conf_and_pick(np.asarray(row, dtype=float), self.temperature)
            picks.append(pick)
            confs.append(conf)
        return np.asarray(picks, dtype=int), np.asarray(confs, dtype=float)


# ---------------------------------------------------------------------------
# Calibration metrics: ECE, Brier score, reliability diagram data
# ---------------------------------------------------------------------------


def _equal_width_bins(conf: np.ndarray, n_bins: int):
    """Yield ``(lo, hi, mask)`` for each equal-width bin over [0, 1].

    Shared by ``expected_calibration_error`` and ``reliability_diagram`` so
    the bin-edge / right-closed-last-bin convention is defined exactly once.
    The last bin is right-closed so ``conf == 1.0`` is captured.
    """
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == edges[-1]:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        yield float(lo), float(hi), mask


def expected_calibration_error(
    confidences: np.ndarray,
    correctness: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (equal-width binning).

    ECE = Σ_b (|B_b| / N) * |acc(B_b) - conf(B_b)|

    Args:
        confidences:  Predicted confidence per item ∈ [0, 1], shape (N,).
        correctness:  Binary correctness per item {0, 1}, shape (N,).
        n_bins:       Number of equal-width bins over [0, 1].

    Returns:
        ECE ∈ [0, 1] (lower is better; a perfectly-calibrated predictor is 0).
    """
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=int)
    if conf.shape != corr.shape:
        raise ValueError("confidences and correctness must have identical shape")
    n = conf.size
    if n == 0:
        return 0.0
    ece = 0.0
    for lo, hi, mask in _equal_width_bins(conf, n_bins):
        if not mask.any():
            continue
        bin_acc = float(corr[mask].mean())
        bin_conf = float(conf[mask].mean())
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def brier_score(
    confidences: np.ndarray,
    correctness: np.ndarray,
) -> float:
    """Brier score = mean((confidence - correctness)²).

    Lower is better; 0 is perfect.  This is the *positive* Brier score
    (as usually reported in the ML literature); note that
    :func:`veritas.core.math_utils.brier_score` returns the negated value
    (for use as a reward — see docstring there).
    """
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=float)
    if conf.shape != corr.shape:
        raise ValueError("confidences and correctness must have identical shape")
    if conf.size == 0:
        return 0.0
    return float(np.mean((conf - corr) ** 2))


def reliability_diagram(
    confidences: np.ndarray,
    correctness: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict:
    """Reliability-diagram data (per-bin accuracy vs mean confidence).

    Returns a dict with keys ``bin_edges``, ``bin_confidences``,
    ``bin_accuracies``, ``bin_counts`` — suitable for plotting or JSON
    serialisation.  Callers should NOT rely on scikit-learn availability;
    this function is dependency-free.
    """
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=int)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_conf: list[float] = []
    bin_acc: list[float] = []
    counts: list[int] = []
    for lo, hi, mask in _equal_width_bins(conf, n_bins):
        c = int(mask.sum())
        counts.append(c)
        if c == 0:
            bin_conf.append(float((lo + hi) / 2.0))
            bin_acc.append(0.0)
        else:
            bin_conf.append(float(conf[mask].mean()))
            bin_acc.append(float(corr[mask].mean()))
    return {
        "bin_edges": edges.tolist(),
        "bin_confidences": bin_conf,
        "bin_accuracies": bin_acc,
        "bin_counts": counts,
    }


# ---------------------------------------------------------------------------
# Selective prediction: risk-coverage curve + AURC
# ---------------------------------------------------------------------------


def risk_coverage_curve(
    confidences: np.ndarray,
    correctness: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the risk-coverage curve.

    Sort items by confidence in descending order; at each coverage c,
    return the risk = ``1 - accuracy_on_top_c_fraction``.

    Args:
        confidences: Predicted confidence per item, shape (N,).  Higher =
                     more confident the answer is correct.
        correctness: Binary correctness per item {0, 1}, shape (N,).

    Returns:
        ``(coverage, risk)`` arrays, each of shape (N,), monotone in coverage.
    """
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correctness, dtype=int)
    if conf.shape != corr.shape:
        raise ValueError("confidences and correctness must have identical shape")
    n = conf.size
    if n == 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(-conf, kind="mergesort")  # highest-confidence first
    corr_sorted = corr[order]
    cum_correct = np.cumsum(corr_sorted)
    coverage = np.arange(1, n + 1, dtype=float) / n
    accuracy = cum_correct / np.arange(1, n + 1)
    risk = 1.0 - accuracy
    return coverage, risk


def aurc(
    confidences: np.ndarray,
    correctness: np.ndarray,
) -> float:
    """Area Under Risk-Coverage curve — lower is better.

    Standard selective-prediction metric (Geifman & El-Yaniv, 2017).  A
    perfect confidence ranker (all correct answers ranked above all wrong
    ones) yields the minimum AURC ≥ 0; a random ranker yields ≈ risk at
    100% coverage.
    """
    coverage, risk = risk_coverage_curve(confidences, correctness)
    if coverage.size == 0:
        return 0.0
    # ``risk_coverage_curve`` starts at coverage = 1/n (the single most-confident
    # item), so the leading [0, 1/n] segment is missing.  Integrating over
    # ``coverage`` as-is drops that slice and makes the AURC depend on N (a
    # 200-item run and a 20-item run over the same ranker integrate different
    # supports).  Prepend the coverage→0 limit, whose risk equals the risk of
    # the top-ranked item (``risk[0]``), so the integral covers the full [0, 1]
    # support and is N-independent.
    coverage = np.concatenate(([0.0], coverage))
    risk = np.concatenate(([risk[0]], risk))
    # Trapezoidal integration over the coverage axis.
    return float(np.trapezoid(risk, coverage))
