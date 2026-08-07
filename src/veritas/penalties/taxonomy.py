"""Hallucination penalty taxonomy.

Reference: Section 6 of the framework paper.

Four hallucination types with distinct detection mechanisms and penalty
structures (VERITAS is a text-only framework):

  Type 1 FACTUAL    — contradiction of verifiable world knowledge
  Type 2 LOGICAL    — internal inconsistency / broken CoT reasoning
  Type 3 ATTRIBUTION — hallucinated / unsupportive citations
  Type 4 MECHANISTIC — heterogeneous internal mechanism (FLaG-detected)

Penalty formula (HART-derived):
  Penalty(t) = -λ_m · 1[t ∈ [s, e]] · CausalScore(t, m)

Variance penalty for multi-agent disagreement:
  R_variance = -β · Var({s_i}_{i=1}^N)
"""
from __future__ import annotations

import numpy as np

from veritas.core.types import HallucinationType

# Default penalty weights λ_m per hallucination type
PENALTY_WEIGHTS: dict[HallucinationType, float] = {
    HallucinationType.FACTUAL: 1.0,      # High — verifiable violation
    HallucinationType.LOGICAL: 0.7,      # Medium — internal inconsistency
    HallucinationType.ATTRIBUTION: 1.0,  # High — total rollout rejection level
    HallucinationType.MECHANISTIC: 0.5,  # Mechanism-specific (routed by FLaG)
}


class PenaltyCalculator:
    """Compute token-level and sequence-level penalties."""

    def __init__(self, lambda_weights: dict[HallucinationType, float] | None = None) -> None:
        self.lambda_weights = lambda_weights or dict(PENALTY_WEIGHTS)

    def compute(
        self,
        hallucination_type: HallucinationType,
        causal_score: float,
        in_span: bool,
    ) -> float:
        """Token-level penalty.

        Penalty(t) = -λ_m · 1[in_span] · CausalScore

        Returns 0.0 when the token is outside the hallucination span.
        """
        lam = self.lambda_weights.get(hallucination_type, 1.0)
        return float(-lam * int(in_span) * causal_score)

    def sequence_penalty(
        self,
        hallucination_type: HallucinationType,
        causal_score: float,
        span: tuple[int, int],
        sequence_length: int,
    ) -> np.ndarray:
        """Per-token penalty array for an entire sequence.

        Returns shape (sequence_length,) with negative values in [span[0], span[1]].
        """
        penalties = np.zeros(sequence_length)
        lam = self.lambda_weights.get(hallucination_type, 1.0)
        lo = span[0]
        hi = min(span[1] + 1, sequence_length)
        if lo < hi:
            penalties[lo:hi] = -lam * causal_score
        return penalties

    def variance_penalty(
        self,
        scores: np.ndarray,
        beta: float = 0.5,
    ) -> float:
        """Variance penalty for multi-agent disagreement.

        R_variance = -β · Var({s_i}_{i=1}^N)

        High variance among discriminator scores → ambiguous/risky claim.
        """
        return float(-beta * np.var(scores))

    def attribution_rejection(self, hallucination_type: HallucinationType) -> bool:
        """Return True if the hallucination type warrants full rollout rejection.

        Attribution hallucinations (Type 3 in the framework paper, Section 6)
        trigger *total rollout rejection* — the SFT/RL trainer is expected to
        drop the sample or zero its loss weight when this returns True.

        This helper is exposed as a public surface for downstream consumers
        (RL loops, evaluation runners) that gate rollouts on attribution
        classifier output.  It is currently exercised only by the unit tests
        in this repository — production wiring is intentionally left to the
        trainer that owns the rollout lifecycle.
        """
        return hallucination_type == HallucinationType.ATTRIBUTION
