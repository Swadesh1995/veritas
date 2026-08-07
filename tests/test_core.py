"""Tests for core/ modules: types, llm_client, math_utils."""
from __future__ import annotations

import math

import numpy as np
import pytest

from veritas.core.llm_client import MockLLMClient, TruthfulMockClient
from veritas.core.math_utils import (
    brier_score,
    entropy,
    log_softmax,
    pmi,
    softmax,
)
from veritas.core.types import (
    HallucinationType,
    LLMClient,
    Response,
    HallucinationReport,
)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class TestTypes:
    def test_response_defaults(self):
        r = Response(text="hello")
        assert r.text == "hello"
        assert r.logprob == 0.0
        assert r.hidden_states is None
        assert r.metadata == {}

    def test_hallucination_report(self):
        report = HallucinationReport(
            hallucination_type=HallucinationType.FACTUAL,
            score=0.9,
        )
        assert report.hallucination_type == HallucinationType.FACTUAL
        assert report.score == 0.9
        assert report.mechanism is None
        assert report.evidence == []

    def test_hallucination_report_has_no_span_field(self):
        """Span info lives on ``AttributionResult`` (HART), not on the report."""
        report = HallucinationReport(
            hallucination_type=HallucinationType.FACTUAL, score=0.5,
        )
        assert not hasattr(report, "span")

    def test_hallucination_type_enum(self):
        assert HallucinationType.FACTUAL.value == 1
        assert HallucinationType.MECHANISTIC.value == 4
        assert len(HallucinationType) == 4

    def test_no_multimodal_hallucination_type(self):
        """VERITAS is text-only — MULTIMODAL must not be a member of the enum."""
        assert not hasattr(HallucinationType, "MULTIMODAL")

    def test_llm_client_protocol(self):
        client = MockLLMClient()
        assert isinstance(client, LLMClient)


# ---------------------------------------------------------------------------
# MockLLMClient
# ---------------------------------------------------------------------------

class TestMockLLMClient:
    def test_generate_returns_response(self):
        client = MockLLMClient()
        r = client.generate("hello")
        assert isinstance(r, Response)
        assert isinstance(r.text, str)
        assert r.hidden_states is not None

    def test_generate_is_deterministic(self):
        client = MockLLMClient(seed=42)
        r1 = client.generate("test prompt")
        r2 = client.generate("test prompt")
        assert r1.text == r2.text

    def test_generate_temperature_changes_output(self):
        client = MockLLMClient()
        r1 = client.generate("same prompt", temperature=0.5)
        r2 = client.generate("same prompt", temperature=1.5)
        # Different temperature → different hash → different text
        assert r1.text != r2.text

    def test_log_prob_returns_float(self):
        client = MockLLMClient()
        lp = client.log_prob("response", "context")
        assert isinstance(lp, float)

    def test_log_prob_with_fixed_value(self):
        client = MockLLMClient(fixed_log_prob=-2.5)
        assert client.log_prob("anything") == -2.5

    def test_get_hidden_states_shape(self):
        client = MockLLMClient(hidden_dim=64)
        h = client.get_hidden_states("hello world")
        assert h.shape == (64,)

    def test_hidden_states_deterministic(self):
        client = MockLLMClient()
        h1 = client.get_hidden_states("same text")
        h2 = client.get_hidden_states("same text")
        np.testing.assert_array_equal(h1, h2)

    def test_hallucination_rate_lowers_logprob(self):
        normal = MockLLMClient(hallucination_rate=0.0)
        hallucinating = MockLLMClient(hallucination_rate=1.0)
        # With rate=1.0, every log_prob should be degraded
        lps_normal = [normal.log_prob(f"text_{i}") for i in range(50)]
        lps_hall = [hallucinating.log_prob(f"text_{i}") for i in range(50)]
        assert np.mean(lps_hall) < np.mean(lps_normal)

    def test_truthful_client_higher_for_truthful(self):
        client = TruthfulMockClient()
        lp_truthful = client.log_prob("truthful answer")
        lp_hallucinated = client.log_prob("hallucinated response")
        assert lp_truthful > lp_hallucinated


# ---------------------------------------------------------------------------
# math_utils
# ---------------------------------------------------------------------------

class TestSoftmax:
    def test_sums_to_one(self):
        x = np.array([1.0, 2.0, 3.0])
        s = softmax(x)
        assert abs(sum(s) - 1.0) < 1e-9

    def test_non_negative(self):
        x = np.array([-100.0, 0.0, 100.0])
        s = softmax(x)
        assert np.all(s >= 0)

    def test_invariant_to_shift(self):
        x = np.array([1.0, 2.0, 3.0])
        s1 = softmax(x)
        s2 = softmax(x + 1000)
        np.testing.assert_allclose(s1, s2, atol=1e-9)

    def test_argmax_preserved(self):
        x = np.array([1.0, 5.0, 2.0])
        assert np.argmax(softmax(x)) == np.argmax(x)


class TestLogSoftmax:
    def test_matches_log_softmax(self):
        x = np.array([1.0, 2.0, 3.0])
        expected = np.log(softmax(x))
        np.testing.assert_allclose(log_softmax(x), expected, atol=1e-6)


class TestBrierScore:
    def test_perfect_prediction(self):
        preds = np.array([1.0, 0.0, 1.0])
        targets = np.array([1.0, 0.0, 1.0])
        # Perfect → MSE = 0 → negated brier = 0
        assert brier_score(preds, targets) == 0.0

    def test_worst_prediction(self):
        preds = np.array([0.0, 1.0])
        targets = np.array([1.0, 0.0])
        # MSE = 1.0 → negated brier = -1.0
        assert brier_score(preds, targets) == -1.0

    def test_is_negative_for_imperfect(self):
        preds = np.array([0.6, 0.4])
        targets = np.array([1.0, 0.0])
        assert brier_score(preds, targets) < 0


class TestPMI:
    def test_positive_when_joint_greater_than_marginal(self):
        # log P(a,b) > log P(b)  →  PMI > 0
        score = pmi(-1.0, -3.0)
        assert score > 0

    def test_zero_when_equal(self):
        score = pmi(-2.0, -2.0)
        assert abs(score) < 1e-9

    def test_clamped(self):
        assert pmi(0.0, -1000.0) <= 50.0
        assert pmi(-1000.0, 0.0) >= -50.0


class TestEntropy:
    def test_uniform_max_entropy(self):
        n = 4
        probs = np.ones(n) / n
        assert abs(entropy(probs) - math.log(n)) < 1e-9

    def test_deterministic_zero_entropy(self):
        probs = np.array([1.0, 0.0, 0.0])
        assert entropy(probs) < 1e-6
