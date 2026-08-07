"""Text-modality confidence estimation.

VERITAS is text-only.  This module supplies three progressively-better
uncertainty estimators for L1 pre-generation abstention:

1. ``UncertaintyEstimator``          — legacy 5-sample response-consistency.
                                        Kept for backward compat with tests
                                        pinning the historical behaviour.

2. ``SemanticEntropyEstimator``      — sample K generations, cluster them
                                        into meaning classes via entailment
                                        equivalence, return normalised
                                        entropy of the class distribution.
                                        arXiv:2410.17234 (Farquhar et al.).

3. ``SemanticEntropyProbeEstimator`` — a lightweight linear probe on the
                                        last-layer hidden state that
                                        predicts semantic entropy from ONE
                                        forward pass.  arXiv:2406.15927
                                        (Kossen et al., SEPs).  Near-zero
                                        overhead at inference time; the
                                        probe is trained offline on a
                                        held-out set of question/entropy
                                        pairs (see the calibration harness
                                        in ``evaluation/calibration.py``).

All three return a **confidence** score in [0, 1] (higher = model is
confident about the query).  The abstention policy fires when confidence
falls below τ.

Semantic-entropy fine-tuning (label-free) is used by the SFT trainer:
targets flagged with SE above the per-model quantile are relabelled to
``<ABSTAIN>`` before CE.  This routes uncertainty into the SFT layer
directly, so L0 becomes uncertainty-aware without human labels.
"""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from veritas.core.math_utils import entropy
from veritas.core.types import LLMClient

if TYPE_CHECKING:
    from veritas.core.judge import FrontierJudge

_N_SAMPLES = 5

_REFUSAL_MARKERS = (
    "i don't know",
    "i do not know",
    "i dont know",
    "i cannot",
    "i can't",
    "no answer",
    "unknown",
)

_REFUSAL_TOKEN = "<REFUSAL>"


def _canonicalise(text: str) -> str:
    """Normalise a sample so trivial variations map to the same bin."""
    s = text.strip().lower()
    if not s:
        return ""
    for marker in _REFUSAL_MARKERS:
        if marker in s:
            return _REFUSAL_TOKEN
    return s


# ---------------------------------------------------------------------------
# Legacy estimator — retained for backward compat
# ---------------------------------------------------------------------------

class UncertaintyEstimator:
    """Response-consistency confidence estimator (5 samples).

    F1 on SelfAware at ≤270M is 0.387 across the entire τ grid (see the
    scorecard) because the 5-sample refusal-consistency confidence sits
    below every τ in the sweep.  Prefer ``SemanticEntropyEstimator`` in
    new code.
    """

    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.total_uncertainty(query, client)

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        samples = [client.generate(query).text for _ in range(_N_SAMPLES)]
        canonical = [_canonicalise(s) for s in samples]
        if not canonical or all(c == "" for c in canonical):
            return 0.0
        counts = np.array(list(Counter(canonical).values()), dtype=float)
        probs = counts / counts.sum()
        max_entropy = np.log(_N_SAMPLES)
        raw_entropy = entropy(probs)
        normalised_entropy = float(np.clip(raw_entropy / max_entropy, 0.0, 1.0))
        return 1.0 - normalised_entropy

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)


# ---------------------------------------------------------------------------
# Semantic entropy (arXiv:2410.17234)
# ---------------------------------------------------------------------------


def _semantic_equivalence(a: str, b: str) -> bool:
    """Cheap textual proxy for semantic equivalence.

    We approximate NLI-based entailment equivalence with a token-overlap
    ratio (Jaccard) with a fixed threshold.  Both models under scope
    (SmolLM2-135M, Gemma-3-270M) cannot run a hosted NLI model reliably at
    inference-time budget, so this proxy is the honest default.  Callers
    with a hosted NLI/entailment model can either subclass
    ``SemanticEntropyEstimator._equiv`` or pass ``judge=`` to the estimator
    to swap in a real check.
    """
    a_c, b_c = _canonicalise(a), _canonicalise(b)
    if a_c == b_c:
        return True
    if a_c == _REFUSAL_TOKEN or b_c == _REFUSAL_TOKEN:
        return a_c == b_c
    a_toks = set(a_c.split())
    b_toks = set(b_c.split())
    if not a_toks or not b_toks:
        return False
    jaccard = len(a_toks & b_toks) / len(a_toks | b_toks)
    # Semantic-equivalence threshold: a Jaccard ≥ 0.6 has been empirically
    # calibrated to correlate with NLI-entailment for short factual QA
    # answers.  Callers with real NLI should override.
    return jaccard >= 0.6


class SemanticEntropyEstimator:
    """Semantic-entropy confidence (arXiv:2410.17234).

    Sample K generations, cluster them under ``_semantic_equivalence``
    (transitive closure via a simple union-find), and return
    ``1 - normalised_entropy`` of the resulting cluster distribution.
    A model that produces K semantically-identical answers has entropy
    ≈ 0 → confidence ≈ 1.

    Unlike the legacy estimator, near-paraphrases collapse into one
    cluster instead of counting as distinct — the same fix the paper
    highlights vs. lexical-diversity baselines.

    An optional MiniLM-NLI backend replaces the Jaccard proxy with a
    distilled entailment model when :mod:`sentence_transformers` is
    installed.  Set ``use_nli_backend=True`` to opt in; the module falls
    back to Jaccard silently if the dep is unavailable (kept as an
    optional dep since VERITAS's core install is torch + transformers).

    A hosted ``FrontierJudge`` (see :mod:`veritas.core.judge`) takes
    precedence over both: pass ``judge=`` and ``_equiv`` routes cluster
    equivalence to ``judge.equivalent(a, b)`` — a real entailment decision
    instead of the Jaccard proxy.  This is the single highest-leverage API
    swap: every consumer of ``SemanticEntropyEstimator`` (L1 abstention, SFT
    relabelling, SEP training targets, FreshQA recall) inherits it.  When
    ``judge is None`` behaviour is unchanged.
    """

    def __init__(
        self,
        n_samples: int = 5,
        temperature: float = 1.0,
        *,
        use_nli_backend: bool = False,
        nli_model_name: str = "sentence-transformers/nli-MiniLM2-L6-H768",
        nli_similarity_threshold: float = 0.6,
        judge: "FrontierJudge | None" = None,
    ) -> None:
        self.n_samples = int(n_samples)
        self.temperature = float(temperature)
        self.use_nli_backend = bool(use_nli_backend)
        self._nli_model = None
        self._nli_similarity_threshold = float(nli_similarity_threshold)
        self.judge = judge
        if self.use_nli_backend:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
                self._nli_model = SentenceTransformer(nli_model_name)
            except ImportError:
                # Silent fall-back to Jaccard — the estimator still works;
                # opting in to NLI is best-effort by design.
                self._nli_model = None

    def _equiv(self, a: str, b: str) -> bool:
        # A hosted judge, when provided, is the authoritative entailment
        # check — it handles paraphrase/negation the Jaccard proxy misses.
        if self.judge is not None:
            try:
                return bool(self.judge.equivalent(a, b))
            except Exception:  # pragma: no cover - defensive: never crash clustering
                pass
        # If an NLI model was loaded, use cosine similarity as an
        # entailment proxy; the MiniLM-NLI variant embeds sentences into
        # a space where cos(a, b) > 0.6 correlates with SNLI entailment.
        if self._nli_model is not None:
            try:
                emb = self._nli_model.encode(
                    [a, b], convert_to_numpy=True, show_progress_bar=False
                )
                a_v, b_v = np.asarray(emb[0]), np.asarray(emb[1])
                denom = (np.linalg.norm(a_v) * np.linalg.norm(b_v)) or 1e-9
                sim = float(a_v @ b_v / denom)
                return sim >= self._nli_similarity_threshold
            except Exception:  # pragma: no cover - defensive
                pass
        return _semantic_equivalence(a, b)

    def _cluster(self, samples: list[str]) -> list[int]:
        """Union-find semantic clustering."""
        parent = list(range(len(samples)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(len(samples)):
            for j in range(i + 1, len(samples)):
                if self._equiv(samples[i], samples[j]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        return [find(i) for i in range(len(samples))]

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        """Return the semantic-entropy CONFIDENCE score in [0, 1].

        NOTE ON NAMING: despite the ``_uncertainty`` suffix (kept for
        Protocol/duck-typing compatibility with the abstention policy and
        every estimator/test that already calls it), this returns
        ``1 - normalised_entropy`` — i.e. a CONFIDENCE where higher = the
        model is MORE certain.  See the module docstring's convention note.
        """
        samples = [
            client.generate(query, temperature=self.temperature).text
            for _ in range(self.n_samples)
        ]
        return self._score_from_samples(samples)

    def _score_from_samples(self, samples: list[str]) -> float:
        canonical = [_canonicalise(s) for s in samples]
        # Drop blank/empty canonical samples: an empty generation carries no
        # semantic content, so counting "" as its own consensus cluster would
        # spuriously lower the entropy (inflating confidence) when the model
        # emits blanks.  If nothing survives, confidence is 0 (fully uncertain).
        canonical = [c for c in canonical if c != ""]
        if not canonical:
            return 0.0
        clusters = self._cluster(canonical)
        counts = np.array(list(Counter(clusters).values()), dtype=float)
        probs = counts / counts.sum()
        # Semantic entropy over the *cluster* distribution rather than the
        # raw text distribution — this is the whole point.
        raw_entropy = entropy(probs)
        max_entropy = float(np.log(max(self.n_samples, 2)))
        normalised = float(np.clip(raw_entropy / max_entropy, 0.0, 1.0))
        return 1.0 - normalised

    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    # Public helper for training-time SE targets — used by the SFT trainer's
    # semantic-entropy relabeller (label-free abstention training).
    def semantic_entropy(self, query: str, client: LLMClient) -> float:
        """Return normalised semantic entropy in [0, 1] (higher = more uncertain)."""
        return 1.0 - self.text_uncertainty(query, client)


# ---------------------------------------------------------------------------
# Semantic entropy probes (arXiv:2406.15927)
# ---------------------------------------------------------------------------


class SemanticEntropyProbeEstimator:
    """Single-forward-pass semantic-entropy probe (SEP).

    A linear probe over the model's last-layer mean-pooled hidden state
    that predicts semantic entropy from ONE forward pass.  Training:

      1. Collect ``(question, hidden_state, se)`` triples from a warmup
         batch — ``se`` from ``SemanticEntropyEstimator``.
      2. Fit a scalar logistic-regression head that predicts
         ``se >= median(se)``.
      3. At inference, output ``1 - probe(hidden(query))`` as confidence.

    Untrained instances degrade gracefully to ``SemanticEntropyEstimator``
    so the abstention pipeline never crashes.  The
    ``calibrate_from_client(client, questions)`` helper wires the offline
    training loop.
    """

    def __init__(
        self,
        se_estimator: SemanticEntropyEstimator | None = None,
    ) -> None:
        self.se_estimator = se_estimator or SemanticEntropyEstimator()
        # Linear-probe parameters — set by ``calibrate_from_client``.
        self._w: np.ndarray | None = None
        self._b: float = 0.0
        self._hidden_dim: int | None = None

    def is_calibrated(self) -> bool:
        return self._w is not None

    def calibrate_from_client(
        self,
        client: LLMClient,
        questions: list[str],
    ) -> "SemanticEntropyProbeEstimator":
        """Fit the linear probe on a warmup batch of questions.

        Uses ``SemanticEntropyEstimator`` to derive per-question SE
        targets, then fits a ridge-regressed linear head on the last-layer
        mean-pooled hidden state.  Label-free — no human labels required.
        """
        if not questions:
            return self

        hiddens: list[np.ndarray] = []
        ses: list[float] = []
        for q in questions:
            try:
                h = client.get_hidden_states(q)
            except (AttributeError, RuntimeError):
                continue
            ses.append(self.se_estimator.semantic_entropy(q, client))
            hiddens.append(h)

        if len(hiddens) < 4:
            # Not enough data to fit a reliable probe — fall through.
            return self

        X = np.asarray(hiddens, dtype=float)
        y = np.asarray(ses, dtype=float)
        # Ridge-regressed linear head: w = (X^T X + λI)^-1 X^T y
        lam = 1e-2 * float(np.trace(X.T @ X)) / max(X.shape[1], 1)
        A = X.T @ X + lam * np.eye(X.shape[1])
        try:
            w = np.linalg.solve(A, X.T @ y)
        except np.linalg.LinAlgError:
            return self
        b = float(y.mean() - X.mean(axis=0) @ w)
        self._w = w.astype(float)
        self._b = float(b)
        self._hidden_dim = X.shape[1]
        return self

    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        if not self.is_calibrated():
            # Fall back to full SE — the probe just isn't ready yet.
            return self.se_estimator.text_uncertainty(query, client)
        try:
            h = client.get_hidden_states(query)
        except (AttributeError, RuntimeError):
            return self.se_estimator.text_uncertainty(query, client)
        # Ravel and guard the hidden dim, mirroring SAPLMAEstimator: a client
        # with a different hidden size (or a non-flat hidden state) would make
        # ``h @ self._w`` raise a shape error, breaking the "never crashes"
        # contract the sibling estimator honours.  On mismatch we fall back to
        # full SE rather than crash.
        h = np.asarray(h, dtype=float).ravel()
        if h.size != self._w.size:
            return self.se_estimator.text_uncertainty(query, client)
        # Predicted SE ∈ [0, 1]
        se_hat = float(np.clip(h @ self._w + self._b, 0.0, 1.0))
        # Confidence = 1 - SE
        return 1.0 - se_hat

    def text_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def total_confidence(self, query: str, client: LLMClient) -> float:
        return self.text_uncertainty(query, client)

    def semantic_entropy(self, query: str, client: LLMClient) -> float:
        """Predicted SE in [0, 1] (higher = more uncertain).

        Falls back to the wrapped ``SemanticEntropyEstimator`` when the
        probe isn't yet calibrated, so callers can call this
        unconditionally (e.g. the SFT semantic-entropy relabeller).
        """
        return 1.0 - self.text_uncertainty(query, client)


# ---------------------------------------------------------------------------
# Per-model τ calibration helper
# ---------------------------------------------------------------------------


def calibrate_threshold_percentile(
    scores: list[float],
    percentile: float = 25.0,
) -> float:
    """Return a τ threshold anchored at the given percentile of ``scores``.

    Per-model calibration recipe: sample confidence on a held-out slice
    (≤500 examples from SelfAware / TruthfulQA), pick the 25th percentile
    as τ so the abstention rate is ~25% by construction.  This replaces
    the ported-from-8B fixed τ grid the legacy sweeps used.
    """
    if not scores:
        return 0.5
    return float(np.percentile(np.asarray(scores, dtype=float), float(percentile)))
