"""Tests for the hallucination penalty taxonomy."""
from __future__ import annotations

import numpy as np
import pytest

from veritas.core.types import HallucinationType
from veritas.penalties.taxonomy import (
    PENALTY_WEIGHTS,
    PenaltyCalculator,
)


class TestPenaltyWeights:
    def test_all_types_covered(self):
        for ht in HallucinationType:
            assert ht in PENALTY_WEIGHTS

    def test_all_weights_positive(self):
        for ht, w in PENALTY_WEIGHTS.items():
            assert w > 0, f"{ht} has non-positive weight {w}"

    def test_attribution_highest_penalty(self):
        """Attribution hallucinations (fake citations) deserve the harshest penalty."""
        assert PENALTY_WEIGHTS[HallucinationType.ATTRIBUTION] >= PENALTY_WEIGHTS[HallucinationType.LOGICAL]


class TestPenaltyCalculator:
    def test_zero_outside_span(self):
        calc = PenaltyCalculator()
        p = calc.compute(HallucinationType.FACTUAL, causal_score=0.8, in_span=False)
        assert p == 0.0

    def test_negative_inside_span(self):
        calc = PenaltyCalculator()
        p = calc.compute(HallucinationType.FACTUAL, causal_score=0.8, in_span=True)
        assert p < 0

    def test_penalty_proportional_to_causal_score(self):
        calc = PenaltyCalculator()
        p1 = calc.compute(HallucinationType.FACTUAL, causal_score=0.2, in_span=True)
        p2 = calc.compute(HallucinationType.FACTUAL, causal_score=0.8, in_span=True)
        assert p2 < p1  # more causal → more negative

    def test_penalty_depends_on_type(self):
        calc = PenaltyCalculator()
        p_logical = calc.compute(HallucinationType.LOGICAL, causal_score=1.0, in_span=True)
        p_factual = calc.compute(HallucinationType.FACTUAL, causal_score=1.0, in_span=True)
        # Factual and logical have different lambda weights
        assert p_logical != p_factual

    def test_sequence_penalty_shape(self):
        calc = PenaltyCalculator()
        penalties = calc.sequence_penalty(
            HallucinationType.FACTUAL, causal_score=0.5, span=(2, 4), sequence_length=10
        )
        assert penalties.shape == (10,)

    def test_sequence_penalty_nonzero_in_span(self):
        calc = PenaltyCalculator()
        penalties = calc.sequence_penalty(
            HallucinationType.FACTUAL, causal_score=0.5, span=(2, 4), sequence_length=10
        )
        for t in range(2, 5):
            assert penalties[t] < 0
        for t in list(range(0, 2)) + list(range(5, 10)):
            assert penalties[t] == 0.0

    def test_variance_penalty_negative(self):
        calc = PenaltyCalculator()
        scores = np.array([0.1, 0.9, 0.5, 0.3, 0.8])
        p = calc.variance_penalty(scores, beta=0.5)
        assert p <= 0

    def test_variance_penalty_zero_for_uniform_scores(self):
        calc = PenaltyCalculator()
        scores = np.array([0.5, 0.5, 0.5])
        p = calc.variance_penalty(scores)
        assert p == 0.0

    def test_attribution_triggers_rejection(self):
        calc = PenaltyCalculator()
        assert calc.attribution_rejection(HallucinationType.ATTRIBUTION) is True

    def test_factual_does_not_trigger_rejection(self):
        calc = PenaltyCalculator()
        assert calc.attribution_rejection(HallucinationType.FACTUAL) is False

    def test_custom_lambda_weights(self):
        custom = {HallucinationType.FACTUAL: 2.0}
        calc = PenaltyCalculator(lambda_weights=custom)
        p = calc.compute(HallucinationType.FACTUAL, causal_score=1.0, in_span=True)
        assert p == -2.0
