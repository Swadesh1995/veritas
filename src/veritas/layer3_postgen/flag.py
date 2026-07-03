"""FLaG: Fine-Grained Latent Grouping for Hallucination Detection.

Reference: arXiv:2606.00301

Key finding: hallucinations arise from *heterogeneous* failure mechanisms;
no single global uncertainty score reliably detects all types.

FLaG trains a lightweight routing head on *frozen* LLM representations
that dispatches each response to a specialised subdetector matched to
its latent hallucination group.

Results on LLaMA-3-8B-Instruct (avg AUROC):
  FLaG: 76.25% vs SAPLMA: 73.06% (+3.19%)

The improvement comes entirely from modelling the heterogeneity — the
frozen backbone is never fine-tuned.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.cluster import KMeans  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]

from veritas.core.math_utils import softmax
from veritas.core.types import LLMClient

_log = logging.getLogger(__name__)


class RoutingHead:
    """Lightweight linear routing head that maps hidden states to group logits."""

    def __init__(
        self,
        n_groups: int,
        hidden_dim: int,
        weights: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.n_groups = n_groups
        self.hidden_dim = hidden_dim
        if weights is not None:
            self.W = weights  # (n_groups, hidden_dim)
        else:
            rng = rng or np.random.default_rng(42)
            self.W = rng.standard_normal((n_groups, hidden_dim))

    def forward(self, hidden_states: np.ndarray) -> np.ndarray:
        """Project hidden states to group logits.

        Args:
            hidden_states: Shape (hidden_dim,) or (B, hidden_dim).

        Returns:
            Logits of shape (n_groups,) or (B, n_groups).
        """
        return hidden_states @ self.W.T  # (..., n_groups)


class SubDetector:
    """Per-group hallucination scorer."""

    def __init__(
        self,
        group_id: int,
        hidden_dim: int,
        weights: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.group_id = group_id
        self.hidden_dim = hidden_dim
        if weights is not None:
            self.w = weights  # (hidden_dim,)
        else:
            rng = rng or np.random.default_rng(group_id + 100)
            self.w = rng.standard_normal(hidden_dim)

    def score(self, hidden_states: np.ndarray) -> float:
        """Return hallucination score ∈ [0, 1] via sigmoid dot product."""
        raw = float(np.dot(hidden_states, self.w))
        return float(1.0 / (1.0 + np.exp(-raw)))


class FLaG:
    """Fine-Grained Latent Grouping hallucination detector."""

    def __init__(
        self,
        n_groups: int = 4,
        hidden_dim: int = 64,
        routing_head: RoutingHead | None = None,
        subdetectors: list[SubDetector] | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        rng = rng or np.random.default_rng(0)
        self.n_groups = n_groups
        self.hidden_dim = hidden_dim
        self.routing_head = routing_head or RoutingHead(n_groups, hidden_dim, rng=rng)
        self.subdetectors = subdetectors or [
            SubDetector(k, hidden_dim, rng=np.random.default_rng(k + 200))
            for k in range(n_groups)
        ]

    def detect(self, hidden_states: np.ndarray) -> tuple[float, int]:
        """Route hidden states to the appropriate subdetector.

        Returns:
            (hallucination_score, group_id)  where score ∈ [0, 1].
        """
        group_logits = self.routing_head.forward(hidden_states)
        group_id = int(np.argmax(group_logits))
        score = self.subdetectors[group_id].score(hidden_states)
        return score, group_id

    def detect_batch(
        self, hidden_states_list: list[np.ndarray]
    ) -> list[tuple[float, int]]:
        """Batch detection."""
        return [self.detect(h) for h in hidden_states_list]

    @staticmethod
    def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
        """Compute AUROC for a set of detection scores and binary labels."""
        return float(roc_auc_score(labels, scores))

    def evaluate(
        self,
        client: LLMClient,
        texts: list[str],
        labels: list[int],
    ) -> float:
        """End-to-end evaluation: compute AUROC from text inputs."""
        hiddens = [client.get_hidden_states(t) for t in texts]
        scores = np.array([self.detect(h)[0] for h in hiddens])
        return self.auroc(scores, np.array(labels))

    @classmethod
    def train(
        cls,
        client: LLMClient,
        texts: list[str],
        labels: list[int],
        n_groups: int = 4,
        random_state: int = 42,
    ) -> "FLaG":
        """Train FLaG routing head and subdetectors on real LLM hidden states.

        Training procedure:
          1. Extract hidden states from the frozen model for all texts.
          2. K-means cluster into n_groups (discovers heterogeneous failure modes).
          3. Train routing head (logistic regression) to predict cluster id.
          4. Train each subdetector (logistic regression) to predict hallucination
             label within its group.

        Args:
            client:       Any LLMClient (use LocalTransformersLLMClient for real states).
            texts:        Response strings to train on.
            labels:       Binary labels — 1 if hallucinated, 0 if correct.
            n_groups:     Number of latent hallucination groups.
            random_state: Seed for reproducibility.

        Returns:
            A trained ``FLaG`` instance.
        """
        _log.debug("FLaG.train: extracting hidden states for %d texts...", len(texts))
        hiddens = np.array([client.get_hidden_states(t) for t in texts])
        hidden_dim = hiddens.shape[1]

        n_groups_actual = max(2, min(n_groups, len(texts) // 2))
        _log.debug("FLaG.train: clustering into %d groups...", n_groups_actual)
        kmeans = KMeans(n_clusters=n_groups_actual, random_state=random_state, n_init=10)
        group_assignments = kmeans.fit_predict(hiddens)

        routing_clf = LogisticRegression(max_iter=500, random_state=random_state)
        routing_clf.fit(hiddens, group_assignments)
        routing_weights = routing_clf.coef_.astype(np.float64)

        labels_arr = np.array(labels)
        subdetectors = []
        for g in range(n_groups_actual):
            mask = group_assignments == g
            use_group = mask.sum() >= 2 and len(np.unique(labels_arr[mask])) >= 2
            X_g = hiddens[mask] if use_group else hiddens
            y_g = labels_arr[mask] if use_group else labels_arr
            clf = LogisticRegression(max_iter=500, random_state=random_state)
            clf.fit(X_g, y_g)
            subdetectors.append(SubDetector(g, hidden_dim, weights=clf.coef_[0].astype(np.float64)))

        routing_head = RoutingHead(n_groups_actual, hidden_dim, weights=routing_weights)
        _log.debug("FLaG.train: done. n_groups=%d, hidden_dim=%d", n_groups_actual, hidden_dim)
        return cls(
            n_groups=n_groups_actual,
            hidden_dim=hidden_dim,
            routing_head=routing_head,
            subdetectors=subdetectors,
        )
