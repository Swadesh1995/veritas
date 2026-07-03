"""Uncertainty estimation for text and visual modalities.

Reference: MoHoBench (AAAI 2026) arXiv:2507.21503 — strong visual priors
override linguistic uncertainty, forcing models to guess when they should
abstain.  We therefore maintain *separate* estimators per modality and
combine them with a learnable weight α.

U_total(q) = α * U_text(q) + (1-α) * U_visual(q)

Semantics: U values are FAMILIARITY / CONFIDENCE scores (high = model is
familiar with / confident about the query).  The abstention policy fires
when U_total < τ — i.e. when the model lacks sufficient knowledge.
This matches the paper's description of U_text as "embedding-space
familiarity" and U_visual as "patch-level confidence scores" (§4.1.1),
and the condition "when U_total(q) < τ, the abstention reward exceeds
the expected reward for answering" (§4.1.2 / §5.3).
"""
from __future__ import annotations

import numpy as np

from veritas.core.math_utils import entropy, softmax
from veritas.core.types import LLMClient

_N_LOGPROB_SAMPLES = 5


class UncertaintyEstimator:
    """Computes cross-modal uncertainty for an LLM response.

    Args:
        alpha: Weight for text uncertainty vs visual uncertainty.
               alpha=1.0 → text-only (default for pure-text tasks).
    """

    def __init__(self, alpha: float = 0.5) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha

    # ------------------------------------------------------------------
    def text_uncertainty(self, query: str, client: LLMClient) -> float:
        """Estimate text-modality familiarity (embedding-space familiarity).

        Proxy: 1 − normalised_entropy over multiple independent samples of
        the response.  A consistent model (low entropy) yields a high
        familiarity score; an erratic model (high entropy) yields a low one.

        Returns value in [0, 1], where 1 = fully familiar / confident.
        """
        log_probs = np.array(
            [client.log_prob(client.generate(query).text, query) for _ in range(_N_LOGPROB_SAMPLES)]
        )
        # Convert log-probs to probabilities (relative within the sample)
        probs = softmax(log_probs)
        # Normalise entropy to [0, 1] by dividing by max entropy = log(N)
        max_entropy = np.log(_N_LOGPROB_SAMPLES)
        raw_entropy = entropy(probs)
        normalised_entropy = float(np.clip(raw_entropy / max_entropy, 0.0, 1.0))
        # Invert: high entropy → low familiarity
        return 1.0 - normalised_entropy

    def visual_uncertainty(self, query: str, client: LLMClient) -> float:
        """Estimate visual-modality confidence (patch-level confidence score).

        For models without a true visual pathway this falls back to the
        hidden-state std as a proxy.  A low-std, concentrated hidden state
        signals that the model is focused / confident; a high-std diffuse
        state signals low confidence.

        Returns value in [0, 1], where 1 = fully confident.
        """
        hiddens = client.get_hidden_states(query)
        # Map std via sigmoid; invert so that low std → high confidence.
        # Calibrate so std~1 (typical for normalised hidden states) → ≈ 0.27
        std = float(np.std(hiddens))
        return float(1.0 / (1.0 + np.exp(std - 1.0)))

    def total_uncertainty(self, query: str, client: LLMClient) -> float:
        """Combined uncertainty weighted by α.

        U_total = α * U_text + (1-α) * U_visual
        """
        u_text = self.text_uncertainty(query, client) if self.alpha > 0.0 else 0.0
        u_visual = self.visual_uncertainty(query, client) if self.alpha < 1.0 else 0.0
        return float(self.alpha * u_text + (1.0 - self.alpha) * u_visual)
