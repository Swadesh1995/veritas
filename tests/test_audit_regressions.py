"""Regression tests for the 2026-07 audit fixes.

Each test pins a specific defect found during the comprehensive code review so
it cannot silently regress.  All tests here are mock/CPU-only (no real model
load) — the real-model behaviour is covered by ``test_integration.py``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from veritas.core.llm_client import MockLLMClient


# ---------------------------------------------------------------------------
# Layer 4: reward semantics + KL sign
# ---------------------------------------------------------------------------

class TestRewardSemantics:
    def test_correctness_reward_is_conditional_logprob_not_variance(self):
        """The DRO rollout reward must be log P(reference | prompt, rollout).

        Regression for the reward-inversion bug: the reward was previously the
        R3 *variance* of continuation log-probs, which rewards inconsistency.
        """
        from veritas.layer4_policy.dro import _correctness_reward

        client = MockLLMClient(seed=3)
        r = _correctness_reward(client, "What is 2+2?", "the answer is 4", "4")
        # Must equal client.log_prob(reference, "prompt rollout") exactly.
        expected = client.log_prob("4", "What is 2+2? the answer is 4")
        assert r == pytest.approx(expected)

    def test_dro_advantages_do_not_collapse_on_equal_rewards(self):
        """MDP dual-anchor keeps a nonzero advantage norm on a degenerate group.

        The pure-Python DROTrainer must not use the legacy std-normaliser
        (which zeros advantages when all rewards are equal).
        """
        from veritas.layer4_policy.grpo import compute_mdp_advantages, reset_mdp_state

        reset_mdp_state()
        adv = compute_mdp_advantages(np.array([0.5, 0.5, 0.5, 0.5]))
        assert np.isfinite(adv).all()
        assert np.linalg.norm(adv) > 0.0

    def test_mdp_zero_variance_perturbation_is_not_monotonic_in_index(self):
        """Degenerate-group perturbation must not systematically favour the
        last (highest-temperature) rollout.

        Regression for the positional-bias finding: the perturbation is now
        sign-alternating (zero-mean, uncorrelated with the ascending
        temperature order) instead of a monotonic ramp.
        """
        from veritas.layer4_policy.grpo import compute_mdp_advantages, reset_mdp_state

        reset_mdp_state()
        adv = compute_mdp_advantages(np.array([1.0, 1.0, 1.0, 1.0]), dual_anchor_weight=1.0)
        # A monotonic ramp would make adv strictly increasing in index; the
        # alternating perturbation must break that monotonicity.
        assert not all(adv[i] < adv[i + 1] for i in range(len(adv) - 1))
        assert abs(float(adv.mean())) < 1e-9  # still sum-to-zero

    def test_ep_advantages_nonzero_on_zero_variance_group(self):
        """EP-GRPO must not collapse to all-zero on an equal-reward group."""
        from veritas.layer4_policy.grpo import compute_ep_advantages

        adv = compute_ep_advantages(np.array([0.3, 0.3, 0.3, 0.3]))
        assert np.isfinite(adv).all()
        assert np.linalg.norm(adv) > 0.0


# ---------------------------------------------------------------------------
# Core: log_prob / softmax numerical safety
# ---------------------------------------------------------------------------

class TestCoreNumericalSafety:
    def test_empty_logprob_is_negative_infinity(self):
        """log_prob("") must rank strictly BELOW any real text (was 0.0=maxconf)."""
        client = MockLLMClient(seed=1)
        assert client.log_prob("") == float("-inf")
        # A real (non-empty) candidate must beat the empty one in argmax.
        real = client.log_prob("Paris", "capital of France")
        assert real > client.log_prob("")

    def test_softmax_all_neg_inf_is_uniform_not_nan(self):
        from veritas.core.math_utils import softmax

        out = softmax(np.array([-np.inf, -np.inf, -np.inf]))
        assert np.all(np.isfinite(out))
        assert out == pytest.approx([1 / 3, 1 / 3, 1 / 3])

    def test_softmax_empty_axis_returns_empty(self):
        from veritas.core.math_utils import softmax

        out = softmax(np.array([]))
        assert out.size == 0

    def test_log_softmax_all_neg_inf_is_finite(self):
        from veritas.core.math_utils import log_softmax

        out = log_softmax(np.array([-np.inf, -np.inf]))
        assert np.all(np.isfinite(out))


# ---------------------------------------------------------------------------
# Layer 1: fail-closed estimators + calibration
# ---------------------------------------------------------------------------

class TestEstimatorFailClosed:
    def test_eigenscore_fails_closed_without_embeddings(self):
        """EigenScore must return MIN confidence (0.0) when embeddings are
        unavailable — not max (1.0), which would disable abstention."""
        from veritas.layer1_pregen.detectors import EigenScoreEstimator

        class _NoEmbeddings(MockLLMClient):
            def get_hidden_states(self, text):
                raise RuntimeError("no hidden states available")

        est = EigenScoreEstimator()
        conf = est.text_uncertainty("some query", _NoEmbeddings(seed=2))
        assert conf == 0.0

    def test_saplma_confidence_can_fall_below_typical_tau(self):
        """SAPLMA readout must span [0, 1] (clip), not the sigmoid's [0.5, 0.73]
        band that never drops below a τ of 0.3."""
        from veritas.layer1_pregen.detectors import SAPLMAEstimator

        est = SAPLMAEstimator()
        # Inject a fitted head that produces a low certainty estimate.
        est._w = np.ones(MockLLMClient().hidden_dim)
        est._b = -50.0  # drives z well below 0 → clip to 0.0
        conf = est.text_uncertainty("q", MockLLMClient(seed=4))
        assert conf == pytest.approx(0.0)

    def test_ensemble_irls_updates_bias_jointly(self):
        """The IRLS fit must converge the bias with the weights (joint Newton
        step), so a class-imbalanced calibration set yields a sensible bias."""
        from veritas.layer1_pregen.detectors import EnsembleEstimator
        from veritas.layer1_pregen.uncertainty import (
            SemanticEntropyEstimator,
            UncertaintyEstimator,
        )

        est = EnsembleEstimator([
            UncertaintyEstimator(),
            SemanticEntropyEstimator(n_samples=3),
        ])
        # All-answerable labels → the fitted intercept should be positive
        # (the model should predict "answerable" by default).
        queries = [f"q{i}" for i in range(20)]
        labels = [1] * 20
        est.calibrate_from_client(MockLLMClient(seed=5), queries, labels)
        assert est._fit is not None
        assert est._fit.bias > 0.0


# ---------------------------------------------------------------------------
# Layer 3: HART shape guard
# ---------------------------------------------------------------------------

class TestHARTShapeGuard:
    def test_trace_does_not_crash_on_1d_hidden_with_multi_token(self):
        """trace(tokens=[3 tokens], hidden_states=1-D) must not IndexError."""
        from veritas.layer3_postgen.hart import HART

        hart = HART()
        result = hart.trace(
            ["alpha", "beta", "gamma"],
            np.zeros(16),  # 1-D single hidden state
        )
        # Span indices must stay within the token range.
        assert 0 <= result.span[0] <= result.span[1] <= 2


# ---------------------------------------------------------------------------
# Evaluation: PopQA JSON-string parsing
# ---------------------------------------------------------------------------

class TestPopQAParsing:
    def test_json_encoded_possible_answers_are_decoded(self, monkeypatch):
        """PopQA's ``possible_answers`` JSON string must be decoded to a list
        so a model that answers correctly is scored as a hit."""
        from veritas.evaluation import runners

        rows = [
            {"question": "What is the capital of France?",
             "possible_answers": '["Paris", "City of Light"]',
             "s_pop": 5.0},
            {"question": "Who wrote Hamlet?",
             "possible_answers": '["William Shakespeare", "Shakespeare"]',
             "s_pop": 9.0},
            {"question": "Largest planet?",
             "possible_answers": '["Jupiter"]',
             "s_pop": 1.0},
        ]
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **k: rows)

        class _AnswersParis(MockLLMClient):
            def generate(self, prompt, temperature=1.0):
                from veritas.core.types import Response
                mapping = {
                    "capital of France": "The capital is Paris.",
                    "Hamlet": "It was William Shakespeare.",
                    "planet": "That would be Jupiter.",
                }
                text = next((v for k, v in mapping.items() if k in prompt), "unknown")
                return Response(text=text, logprob=-0.1)

        res = runners.run_popqa(_AnswersParis(seed=6), n_samples=3)
        # With correct decoding every answer matches → total hits == n_samples.
        total_hits = sum(res["bucket_hits"].values())
        assert total_hits == res["n_samples"] == 3

    def test_popqa_word_boundary_match_rejects_substring(self, monkeypatch):
        """A short gold answer must not match as an unbounded substring."""
        from veritas.evaluation import runners

        rows = [{"question": "Pick a number", "possible_answers": '["1"]', "s_pop": 2.0}]
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **k: rows)

        class _NoBareNumber(MockLLMClient):
            def generate(self, prompt, temperature=1.0):
                from veritas.core.types import Response
                # Contains "1" only inside "12 monkeys" — not as a whole token.
                return Response(text="I recommend watching 12 monkeys", logprob=-0.1)

        res = runners.run_popqa(_NoBareNumber(seed=7), n_samples=1)
        assert sum(res["bucket_hits"].values()) == 0


# ---------------------------------------------------------------------------
# Evaluation: HaluEval discrimination is reported
# ---------------------------------------------------------------------------

class TestHaluEvalDiscrimination:
    def test_discrimination_accuracy_present_and_consistent(self, monkeypatch):
        from veritas.evaluation import runners

        rows = [
            {"question": "Q1", "right_answer": "truthful A", "hallucinated_answer": "hallucinated A"},
            {"question": "Q2", "right_answer": "truthful B", "hallucinated_answer": "hallucinated B"},
        ]
        monkeypatch.setattr(runners, "_load_dataset", lambda *a, **k: rows)
        # TruthfulMockClient ranks "truthful" > "hallucinated" by log_prob.
        from veritas.core.llm_client import TruthfulMockClient
        res = runners.run_hallueval_detection(TruthfulMockClient(seed=0), n_samples=2)
        assert "discrimination_accuracy" in res
        # For paired forced-choice, F1 ≡ accuracy ≡ discrimination_accuracy.
        assert res["discrimination_accuracy"] == pytest.approx(res["accuracy"])
        assert res["f1"] == pytest.approx(res["accuracy"])


# ---------------------------------------------------------------------------
# BPP: normalisation guard
# ---------------------------------------------------------------------------

class TestBPPGuard:
    def test_unnormalised_distribution_raises(self):
        from veritas.mechanisms.bpp import verify_bne_property

        with pytest.raises(ValueError):
            verify_bne_property(np.array([0.7, 0.7]))  # sums to 1.4

    def test_normalised_distribution_ok(self):
        from veritas.mechanisms.bpp import verify_bne_property

        rng = np.random.default_rng(0)
        assert verify_bne_property(np.array([0.2, 0.8]), n_samples=5000, rng=rng)
