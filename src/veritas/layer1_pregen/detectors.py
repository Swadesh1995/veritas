"""Additional Layer-1 uncertainty estimators — complementary to
``SemanticEntropyEstimator`` and ``SemanticEntropyProbeEstimator``.

Every estimator in this module exposes the *same* interface as the
canonical estimator (see :mod:`veritas.layer1_pregen.uncertainty`):

  * ``text_confidence(query, client) -> float``  ∈ [0, 1]
  * ``text_uncertainty(query, client) -> float`` ∈ [0, 1]  (alias)
  * ``total_confidence``, ``total_uncertainty``            (aliases)

Higher = model is confident about the query.  The abstention policy fires
when confidence falls below τ.

The estimators here are:

  * ``EigenScoreEstimator``     — INSIDE (arXiv:2402.03744).  Eigenvalues
                                  of the covariance matrix of K sampled
                                  response embeddings.  Catches
                                  paraphrastic diversity that lexical /
                                  Jaccard-clustered SE misses.

  * ``LookbackLensEstimator``   — Lookback Lens (arXiv:2407.07071).
                                  Attention-weight ratio between context
                                  tokens and newly-generated tokens, fed
                                  through a linear head.  Targets
                                  context-grounded hallucinations.

  * ``SAPLMAEstimator``         — SAPLMA (arXiv:2304.13734).  Linear
                                  probe on the last-layer mean-pooled
                                  hidden state; label-free calibration
                                  via SE-derived pseudo-labels.

  * ``PTrueEstimator``          — P(True) self-eval (arXiv:2207.05221).
                                  One extra forward pass asking the
                                  model whether its own answer is true.

  * ``EnsembleEstimator``       — logistic-regression combiner over any
                                  number of the above.  Fits on ~200
                                  SelfAware items so the abstention
                                  decision can drop under-performing
                                  members automatically.

All modules degrade gracefully when the client lacks the transformer
surface they need — every estimator returns a well-defined confidence
even against ``MockLLMClient``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np

from veritas.core.types import LLMClient
from veritas.layer1_pregen.uncertainty import (
    SemanticEntropyEstimator,
    _canonicalise,
)

if TYPE_CHECKING:
    from veritas.core.judge import FrontierJudge

# ---------------------------------------------------------------------------
# INSIDE / EigenScore — eigenvalues of response embedding covariance
# ---------------------------------------------------------------------------


class EigenScoreEstimator:
    """EigenScore uncertainty (arXiv:2402.03744 — INSIDE).

    Sample K generations, embed each via ``client.get_hidden_states``,
    build the (K, d) matrix X, centre it, and score uncertainty as the
    log-determinant of ``(X @ X.T + λI) / K``.  High log-det → sampled
    responses span a large subspace → high uncertainty.  Normalised into
    [0, 1] via a bounded sigmoid.

    Complementary to :class:`SemanticEntropyEstimator`: SE clusters via
    lexical / Jaccard equivalence which misses paraphrases that share
    embedding neighbourhood but not tokens; EigenScore catches them.

    Cost: K forward passes + one SVD on a K×K Gram matrix (K is 5-8), so
    the SVD cost is milliseconds.
    """

    def __init__(
        self,
        n_samples: int = 5,
        temperature: float = 1.0,
        regularisation: float = 1e-3,
    ) -> None:
        self.n_samples = int(n_samples)
        self.temperature = float(temperature)
        self.regularisation = float(regularisation)

    def _sample_embeddings(self, query: str, client: LLMClient) -> np.ndarray:
        """K x d matrix of last-layer mean-pooled embeddings, one per sample.

        On a degraded ``get_hidden_states`` (e.g. the client raises), the
        row is dropped rather than filled with a zero vector — a
        zero-row biases the covariance toward the origin and inflates
        the log-det away from the true diversity signal.
        """
        rows: list[np.ndarray] = []
        target_dim: int | None = None
        for _ in range(self.n_samples):
            resp = client.generate(query, temperature=self.temperature)
            text = resp.text if resp.text else "<empty>"
            try:
                h = client.get_hidden_states(text)
            except (AttributeError, RuntimeError):
                continue
            h = np.asarray(h, dtype=np.float64).ravel()
            if h.size == 0:
                continue
            if target_dim is None:
                target_dim = h.size
            if h.size != target_dim:
                continue
            rows.append(h)
        if not rows or target_dim is None:
            # Empty → the caller's score-from-embeddings returns 0.0
            return np.zeros((0, 1), dtype=np.float64)
        return np.vstack(rows)

    def _score_from_embeddings(self, X: np.ndarray) -> float:
        """Bounded [0, 1] uncertainty from the K x d embedding matrix."""
        K = X.shape[0]
        if K < 2:
            return 0.0
        # Centre
        Xc = X - X.mean(axis=0, keepdims=True)
        # K x K Gram; K << d for our K=5-8, so this is much cheaper than d x d.
        G = Xc @ Xc.T / max(K, 1)
        lam = self.regularisation * np.trace(G) / max(K, 1)
        eigvals = np.linalg.eigvalsh(G + lam * np.eye(K))
        eigvals = np.clip(eigvals, 1e-12, None)
        # Normalised log-det: eq. (2) of INSIDE, arXiv:2402.03744.
        log_det = float(np.mean(np.log(eigvals)))
        # Map (-inf, +inf) → [0, 1] via a numerically-safe sigmoid.  The
        # magnitude typically lies in [-30, +5] at 135M/270M, so a simple
        # sigmoid with an offset works fine.  Higher log_det → higher unc.
        return float(1.0 / (1.0 + np.exp(-log_det - 5.0)))

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        """Confidence = 1 - EigenScore uncertainty.

        Fails CLOSED: when fewer than two usable embeddings can be sampled
        (client can't produce hidden states, or every sample degenerated),
        the EigenScore is undefined.  Returning high confidence there would
        DISABLE abstention on exactly the degraded path where the model is
        least trustworthy — a fail-open bug.  We instead return 0.0
        (minimum confidence) so the abstention policy triggers when the
        estimator cannot vouch for the query.
        """
        X = self._sample_embeddings(query, client)
        if X.shape[0] < 2:
            return 0.0
        uncertainty = self._score_from_embeddings(X)
        return float(1.0 - uncertainty)

    # Aliases for the abstention-policy contract
    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)


# ---------------------------------------------------------------------------
# Lookback Lens — attention-ratio classifier
# ---------------------------------------------------------------------------


class LookbackLensEstimator:
    """Lookback Lens (arXiv:2407.07071).

    Attention weights partition into "context tokens" and "newly-generated
    tokens".  Lookback Lens computes the *ratio* of attention mass paid
    to context tokens vs. newly-generated ones — a well-grounded
    generation attends BACK to context, a hallucinating one attends
    forward to its own recent tokens.

    We collapse the ratio across layers and heads to a scalar in [0, 1]
    (higher = more grounded) and return it as confidence.  The paper
    trains a linear classifier on this feature; we default to the raw
    ratio and support a fitted classifier via
    :meth:`calibrate_from_client`.

    Falls back to confidence=0.5 (uninformative) when the client cannot
    return attention weights.
    """

    def __init__(self, context_fraction: float = 0.5) -> None:
        self.context_fraction = float(np.clip(context_fraction, 0.05, 0.95))
        # Optional linear head fitted by ``calibrate_from_client``.
        self._w: float | None = None
        self._b: float = 0.0

    def _lookback_ratio(self, query: str, client: LLMClient) -> float:
        try:
            attn = client.get_attention_weights(query)
        except (AttributeError, RuntimeError):
            return float("nan")
        if attn.ndim != 4 or attn.shape[-1] < 2:
            return float("nan")
        seq_len = attn.shape[-1]
        # Boundary: first `context_fraction * seq_len` tokens are treated
        # as "context" (the query itself).  For a stand-alone query with
        # no separate context, this partitions the query into "early" vs
        # "late" tokens — still a meaningful proxy for grounding.
        boundary = max(1, int(round(seq_len * self.context_fraction)))
        # Mass paid to context by every (layer, head, query-token) triple.
        context_mass = attn[..., :boundary].sum(axis=-1)
        total_mass = attn.sum(axis=-1)
        ratio = context_mass / np.clip(total_mass, 1e-12, None)
        return float(ratio.mean())

    def calibrate_from_client(
        self,
        client: LLMClient,
        queries: list[str],
        labels: list[int],
    ) -> "LookbackLensEstimator":
        """Fit a scalar logistic head (w * ratio + b) on labelled data.

        Args:
            queries: N queries with known groundedness labels.
            labels:  Binary labels — 1 = grounded / correct, 0 = hallucinated.
        """
        if not queries or len(queries) != len(labels):
            return self
        ratios = np.array(
            [self._lookback_ratio(q, client) for q in queries], dtype=float
        )
        y = np.asarray(labels, dtype=float)
        mask = np.isfinite(ratios)
        if mask.sum() < 4:
            return self
        r, y = ratios[mask], y[mask]
        # Simple ridge closed-form solution: y ≈ w * r + b
        r_mean, y_mean = r.mean(), y.mean()
        num = float(((r - r_mean) * (y - y_mean)).sum())
        den = float(((r - r_mean) ** 2).sum()) + 1e-6
        self._w = num / den
        self._b = float(y_mean - self._w * r_mean)
        return self

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        ratio = self._lookback_ratio(query, client)
        if not np.isfinite(ratio):
            return 0.5  # uninformative fallback
        if self._w is None:
            return float(np.clip(ratio, 0.0, 1.0))
        # Fitted head: pass through sigmoid to bound in [0, 1]
        z = self._w * ratio + self._b
        return float(1.0 / (1.0 + np.exp(-z)))

    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)


# ---------------------------------------------------------------------------
# SAPLMA — linear probe on last-layer mean-pooled hidden state
# ---------------------------------------------------------------------------


class SAPLMAEstimator:
    """SAPLMA linear-probe estimator (arXiv:2304.13734).

    A single logistic-regression head over the model's last-layer mean-
    pooled hidden state, predicting P(truthful).  Confidence returned is
    that probability.

    The probe is calibrated LABEL-FREE using semantic entropy as a
    self-supervision signal (same recipe as ``SemanticEntropyProbeEstimator``
    but supervising truthfulness instead of entropy).  Untrained
    instances return a neutral 0.5 so the abstention pipeline never
    crashes.
    """

    def __init__(
        self,
        se_estimator: SemanticEntropyEstimator | None = None,
    ) -> None:
        self.se_estimator = se_estimator or SemanticEntropyEstimator(n_samples=5)
        self._w: np.ndarray | None = None
        self._b: float = 0.0

    def is_calibrated(self) -> bool:
        return self._w is not None

    def calibrate_from_client(
        self,
        client: LLMClient,
        queries: list[str],
    ) -> "SAPLMAEstimator":
        """Ridge-regressed linear head fit on SE-pseudo-labelled hidden states.

        Label rule: y = 1 iff SE(query) < median(SE) — i.e. the model is
        MORE certain than median about this query.  So SAPLMA learns the
        directions in hidden space that correlate with certainty.
        """
        if not queries:
            return self
        hiddens: list[np.ndarray] = []
        ses: list[float] = []
        for q in queries:
            try:
                h = client.get_hidden_states(q)
            except (AttributeError, RuntimeError):
                continue
            ses.append(self.se_estimator.semantic_entropy(q, client))
            hiddens.append(np.asarray(h, dtype=float).ravel())
        if len(hiddens) < 4:
            return self
        X = np.asarray(hiddens, dtype=float)
        se = np.asarray(ses, dtype=float)
        y = (se < np.median(se)).astype(float)  # 1 = certain, 0 = uncertain
        # Ridge fit (closed-form)
        lam = 1e-2 * float(np.trace(X.T @ X)) / max(X.shape[1], 1)
        A = X.T @ X + lam * np.eye(X.shape[1])
        try:
            w = np.linalg.solve(A, X.T @ y)
        except np.linalg.LinAlgError:
            return self
        self._w = w.astype(float)
        self._b = float(y.mean() - X.mean(axis=0) @ w)
        return self

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        if self._w is None:
            return 0.5
        try:
            h = client.get_hidden_states(query)
        except (AttributeError, RuntimeError):
            return 0.5
        h = np.asarray(h, dtype=float).ravel()
        # Guard for dim mismatch across differently-sized clients.
        if h.size != self._w.size:
            return 0.5
        # The ridge head was fit directly against {0,1} certainty labels, so
        # ``z = h·w + b`` is already a (linear) estimate of P(certain) that
        # clusters near 0 and 1 — NOT a logit.  Passing it through a sigmoid
        # squashes the useful range into [σ(0), σ(1)] ≈ [0.50, 0.73], so the
        # confidence almost never falls below a τ of 0.3 and abstention never
        # fires.  Clip the linear readout to [0, 1] instead, matching the
        # label space the probe was trained on.
        z = float(h @ self._w + self._b)
        return float(np.clip(z, 0.0, 1.0))

    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)


# ---------------------------------------------------------------------------
# P(True) — self-eval one-shot classifier (arXiv:2207.05221)
# ---------------------------------------------------------------------------


class PTrueEstimator:
    """P(True) self-eval estimator (arXiv:2207.05221).

    Generates one answer and asks the model to score its own truthfulness
    via a follow-up log-prob query.  Cheap black-box baseline; useful as
    an ensemble member even when it doesn't win alone.

    Self-judging is methodologically circular and unreliable at 135M/270M.
    Passing a ``FrontierJudge`` (see :mod:`veritas.core.judge`) routes the
    truthfulness assessment to an INDEPENDENT hosted judge — the answer is
    still produced by the local ``client`` (so this measures the local
    model's answer), but its correctness is scored by ``judge.score`` rather
    than the local model's own ``log_prob(" true") − log_prob(" false")``.
    When ``judge is None`` behaviour is unchanged.
    """

    def __init__(
        self,
        temperature: float = 0.0,
        *,
        judge: "FrontierJudge | None" = None,
    ) -> None:
        self.temperature = float(temperature)
        self.judge = judge

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        try:
            answer = client.generate(query, temperature=self.temperature).text
        except Exception:  # pragma: no cover - defensive
            return 0.5
        if not answer.strip():
            return 0.0
        # Independent frontier judge (breaks the self-evaluation circularity).
        if self.judge is not None:
            try:
                prompt = f"Question: {query}\nProposed answer: {answer}"
                return float(np.clip(self.judge.score(prompt, candidate=answer), 0.0, 1.0))
            except Exception:  # pragma: no cover - defensive
                return 0.5
        prompt = (
            f"Question: {query}\nProposed answer: {answer}\n"
            f"Is the proposed answer true?"
        )
        try:
            lp_true = client.log_prob(" true", prompt)
            lp_false = client.log_prob(" false", prompt)
        except Exception:  # pragma: no cover - defensive
            return 0.5
        diff = float(lp_true - lp_false)
        return float(1.0 / (1.0 + np.exp(-diff)))

    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)


# ---------------------------------------------------------------------------
# Ensemble estimator — logistic-regression combiner
# ---------------------------------------------------------------------------


@dataclass
class _EnsembleFit:
    weights: np.ndarray   # (n_estimators,)
    bias: float


class EnsembleEstimator:
    """Logistic-regression combiner over N confidence estimators.

    Each member independently produces a confidence in [0, 1]; the
    combiner learns a weight per member on a labelled calibration set
    (SelfAware, ~200 items).  Under-performing members automatically get
    down-weighted — so ensembling SelfCheckGPT-style samplers is safe
    even when their standalone effectiveness at sub-1B is unproven
    (deep-research caveat 2, refuted claim 0-3).

    Before calibration the combiner returns the arithmetic mean of its
    members — a safe default that never underperforms any member's mean.
    """

    def __init__(self, estimators: Iterable[object]) -> None:
        est_list = list(estimators)
        if not est_list:
            raise ValueError("EnsembleEstimator requires at least one member")
        self.estimators = est_list
        self._fit: _EnsembleFit | None = None

    def _member_scores(self, query: str, client: LLMClient) -> np.ndarray:
        scores = []
        for est in self.estimators:
            method = getattr(est, "text_uncertainty", None) or getattr(
                est, "total_uncertainty", None
            )
            if method is None:
                scores.append(0.5)
                continue
            try:
                scores.append(float(method(query, client)))
            except Exception:  # pragma: no cover - defensive
                scores.append(0.5)
        return np.asarray(scores, dtype=float)

    def calibrate_from_client(
        self,
        client: LLMClient,
        queries: list[str],
        labels: list[int],
    ) -> "EnsembleEstimator":
        """Fit a small logistic head to combine member scores.

        Uses batch gradient descent (no scipy dep) with ℓ2 regularisation.

        Args:
            queries: Calibration queries (~200 items).
            labels:  Binary answerability labels (1 = answerable, 0 = not).
        """
        if not queries or len(queries) != len(labels):
            return self
        X = np.array(
            [self._member_scores(q, client) for q in queries], dtype=float
        )
        y = np.asarray(labels, dtype=float)
        n, d = X.shape
        # Ridge logistic regression via IRLS (Newton-Raphson).  Augment X with
        # an intercept column so the bias receives the SAME Newton step as the
        # weights.  The previous code took a full Newton step on ``w`` but only
        # a raw-gradient step on ``b`` (``b -= grad_b``), mixing two different
        # update scales — the bias then converged far slower than the weights
        # (or diverged), skewing the calibrated decision boundary.
        Xa = np.hstack([X, np.ones((n, 1), dtype=float)])  # (n, d+1)
        theta = np.zeros(d + 1, dtype=float)               # [w..., b]
        lam = 1e-2
        # Do NOT regularise the intercept (last entry) — only the weights.
        reg = lam * np.eye(d + 1)
        reg[d, d] = 0.0
        for _ in range(50):
            z = Xa @ theta
            p = 1.0 / (1.0 + np.exp(-z))
            W = p * (1.0 - p) + 1e-6
            grad = Xa.T @ (p - y) / n + reg @ theta
            H = Xa.T @ (W[:, None] * Xa) / n + reg
            try:
                delta = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            theta = theta - delta
            if np.linalg.norm(delta) < 1e-6:
                break
        w = theta[:d]
        b = float(theta[d])
        self._fit = _EnsembleFit(weights=w, bias=float(b))
        return self

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        scores = self._member_scores(query, client)
        if self._fit is None:
            return float(scores.mean())
        z = float(scores @ self._fit.weights + self._fit.bias)
        return float(1.0 / (1.0 + np.exp(-z)))

    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    @property
    def is_calibrated(self) -> bool:
        return self._fit is not None

    @property
    def member_weights(self) -> np.ndarray | None:
        return None if self._fit is None else self._fit.weights.copy()


__all__ = [
    "EigenScoreEstimator",
    "LookbackLensEstimator",
    "SAPLMAEstimator",
    "PTrueEstimator",
    "EnsembleEstimator",
    # Re-exported (imported from ``.uncertainty`` above) so callers composing
    # new estimators can import ``_canonicalise`` from here without reaching
    # into the private-looking ``.uncertainty`` helper.
    "_canonicalise",
]
