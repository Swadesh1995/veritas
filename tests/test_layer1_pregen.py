"""Tests for Layer 1 (Pre-Generation): uncertainty estimation + abstention."""
from __future__ import annotations

import numpy as np
import pytest

from veritas.core.llm_client import MockLLMClient
from veritas.layer1_pregen.abstention import (
    ABSTAIN_TEXT,
    AbstentionPolicy,
)
from veritas.layer1_pregen.uncertainty import UncertaintyEstimator


# ---------------------------------------------------------------------------
# UncertaintyEstimator
# ---------------------------------------------------------------------------

class TestUncertaintyEstimator:
    def test_text_uncertainty_in_range(self):
        estimator = UncertaintyEstimator(alpha=1.0)
        client = MockLLMClient()
        u = estimator.text_uncertainty("What is the capital of France?", client)
        assert 0.0 <= u <= 1.0

    def test_visual_uncertainty_in_range(self):
        estimator = UncertaintyEstimator(alpha=0.0)
        client = MockLLMClient()
        u = estimator.visual_uncertainty("Describe this image.", client)
        assert 0.0 <= u <= 1.0

    def test_total_uncertainty_weighted_combination(self):
        """U_total = α * U_text + (1-α) * U_visual — verify formula."""
        estimator = UncertaintyEstimator(alpha=0.7)
        client = MockLLMClient()
        query = "test"
        u_text = estimator.text_uncertainty(query, client)
        u_vis = estimator.visual_uncertainty(query, client)
        u_total = estimator.total_uncertainty(query, client)
        expected = 0.7 * u_text + 0.3 * u_vis
        assert abs(u_total - expected) < 1e-6

    def test_alpha_one_ignores_visual(self):
        """With alpha=1.0, visual uncertainty has no influence."""
        estimator = UncertaintyEstimator(alpha=1.0)
        client = MockLLMClient()
        query = "test"
        u_text = estimator.text_uncertainty(query, client)
        u_total = estimator.total_uncertainty(query, client)
        assert abs(u_total - u_text) < 1e-6

    def test_alpha_out_of_range(self):
        with pytest.raises(ValueError):
            UncertaintyEstimator(alpha=1.5)
        with pytest.raises(ValueError):
            UncertaintyEstimator(alpha=-0.1)


# ---------------------------------------------------------------------------
# AbstentionPolicy
# ---------------------------------------------------------------------------

class TestAbstentionPolicy:
    def _make_low_uncertainty_client(self) -> MockLLMClient:
        """Client that generates very consistent (low-entropy) outputs."""
        # Fixed log_prob → all samples identical → zero entropy → low uncertainty
        return MockLLMClient(fixed_log_prob=-0.5)

    def test_should_abstain_when_below_threshold(self):
        """Model abstains when U_total < τ AND abstain_reward > expected_answer_reward."""
        # Use a custom estimator that always returns low uncertainty
        class LowUncertaintyEstimator(UncertaintyEstimator):
            def total_uncertainty(self, query, client):
                return 0.05  # always below any reasonable threshold

        policy = AbstentionPolicy(
            threshold=0.5,            # 0.05 < 0.5 → should abstain
            abstain_reward=0.9,
            expected_answer_reward=0.3,
            estimator=LowUncertaintyEstimator(alpha=1.0),
        )
        client = MockLLMClient()
        assert policy.should_abstain("q", client) is True

    def test_should_not_abstain_when_uncertainty_high(self):
        """Model answers when U_total ≥ τ."""
        estimator = UncertaintyEstimator(alpha=1.0)
        client = MockLLMClient()

        # Set threshold to 0 so the policy never abstains
        policy = AbstentionPolicy(
            threshold=0.0,
            abstain_reward=0.9,
            expected_answer_reward=0.3,
            estimator=estimator,
        )
        assert policy.should_abstain("q", client) is False

    def test_abstain_reward_must_exceed_answer_reward(self):
        """No abstention when abstain_reward ≤ expected_answer_reward even at low uncertainty."""
        estimator = UncertaintyEstimator(alpha=1.0)
        client = self._make_low_uncertainty_client()

        policy = AbstentionPolicy(
            threshold=1.0,
            abstain_reward=0.2,       # lower than expected_answer_reward
            expected_answer_reward=0.5,
            estimator=estimator,
        )
        assert policy.should_abstain("q", client) is False

    def test_respond_returns_abstain_token(self):
        class LowUncertaintyEstimator(UncertaintyEstimator):
            def total_uncertainty(self, query, client):
                return 0.05
        policy = AbstentionPolicy(
            threshold=0.5, abstain_reward=0.9, expected_answer_reward=0.3,
            estimator=LowUncertaintyEstimator(alpha=1.0),
        )
        client = MockLLMClient()
        response = policy.respond("q", client)
        assert response.text == ABSTAIN_TEXT
        assert "reason" in response.metadata

    def test_respond_returns_real_response_when_not_abstaining(self):
        estimator = UncertaintyEstimator(alpha=1.0)
        client = MockLLMClient()
        policy = AbstentionPolicy(
            threshold=0.0, abstain_reward=0.9, expected_answer_reward=0.3,
            estimator=estimator,
        )
        response = policy.respond("q", client)
        assert response.text != ABSTAIN_TEXT

    def test_decision_uncertainty_value_recorded(self):
        estimator = UncertaintyEstimator(alpha=1.0)
        client = MockLLMClient()
        policy = AbstentionPolicy(threshold=0.5, estimator=estimator)
        decision = policy.decide("test query", client)
        assert 0.0 <= decision.uncertainty <= 1.0
