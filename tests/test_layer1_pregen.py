"""Tests for Layer 1 (Pre-Generation): uncertainty estimation + abstention."""
from __future__ import annotations

import pytest

from veritas.layer1_pregen.abstention import (
    ABSTAIN_TEXT,
    AbstentionPolicy,
)
from veritas.layer1_pregen.uncertainty import UncertaintyEstimator


class LowUncertaintyEstimator(UncertaintyEstimator):
    """Test double: always reports zero-ish uncertainty so the abstention
    policy fires whenever the configured threshold is above ~0.05.

    Extracted to module scope to avoid re-declaring the same subclass inline
    in each test that needs it.
    """

    def total_uncertainty(self, query, client):
        return 0.05


# ---------------------------------------------------------------------------
# UncertaintyEstimator (text-only)
# ---------------------------------------------------------------------------

class TestUncertaintyEstimator:
    def test_text_uncertainty_in_range(self, mock_client):
        estimator = UncertaintyEstimator()
        u = estimator.text_uncertainty("What is the capital of France?", mock_client)
        assert 0.0 <= u <= 1.0

    def test_total_equals_text_uncertainty(self, mock_client):
        """VERITAS is text-only: total_uncertainty must equal text_uncertainty."""
        estimator = UncertaintyEstimator()
        query = "test"
        u_text = estimator.text_uncertainty(query, mock_client)
        u_total = estimator.total_uncertainty(query, mock_client)
        assert abs(u_total - u_text) < 1e-6


# ---------------------------------------------------------------------------
# AbstentionPolicy
# ---------------------------------------------------------------------------

class TestAbstentionPolicy:
    def test_should_abstain_when_below_threshold(self, mock_client):
        """Model abstains when U_total < τ AND abstain_reward > expected_answer_reward."""
        policy = AbstentionPolicy(
            threshold=0.5,            # 0.05 < 0.5 → should abstain
            abstain_reward=0.9,
            expected_answer_reward=0.3,
            estimator=LowUncertaintyEstimator(),
        )
        assert policy.should_abstain("q", mock_client) is True

    def test_should_not_abstain_when_uncertainty_high(self, mock_client):
        """Model answers when U_total ≥ τ."""
        estimator = UncertaintyEstimator()

        # Set threshold to 0 so the policy never abstains
        policy = AbstentionPolicy(
            threshold=0.0,
            abstain_reward=0.9,
            expected_answer_reward=0.3,
            estimator=estimator,
        )
        assert policy.should_abstain("q", mock_client) is False

    def test_abstain_reward_must_exceed_answer_reward(self):
        """AbstentionPolicy rejects configs where abstain_reward ≤ expected_answer_reward.

        Enforced at ``__init__`` so a misconfigured policy fails loudly at
        construction rather than silently answering forever on every call
        (which was the pre-fix behaviour — the guard was inside ``decide``
        and re-evaluated per call, meaning users of the class could not
        tell they had misconfigured it).
        """
        estimator = UncertaintyEstimator()
        with pytest.raises(ValueError, match="abstain_reward > expected_answer_reward"):
            AbstentionPolicy(
                threshold=1.0,
                abstain_reward=0.2,       # lower than expected_answer_reward
                expected_answer_reward=0.5,
                estimator=estimator,
            )

    def test_respond_returns_abstain_token(self, mock_client):
        policy = AbstentionPolicy(
            threshold=0.5, abstain_reward=0.9, expected_answer_reward=0.3,
            estimator=LowUncertaintyEstimator(),
        )
        response = policy.respond("q", mock_client)
        assert response.text == ABSTAIN_TEXT
        assert "reason" in response.metadata

    def test_respond_returns_real_response_when_not_abstaining(self, mock_client):
        estimator = UncertaintyEstimator()
        policy = AbstentionPolicy(
            threshold=0.0, abstain_reward=0.9, expected_answer_reward=0.3,
            estimator=estimator,
        )
        response = policy.respond("q", mock_client)
        assert response.text != ABSTAIN_TEXT

    def test_decision_confidence_value_recorded(self, mock_client):
        estimator = UncertaintyEstimator()
        policy = AbstentionPolicy(threshold=0.5, estimator=estimator)
        decision = policy.decide("test query", mock_client)
        assert 0.0 <= decision.confidence <= 1.0
