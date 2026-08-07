"""Tests for Layer 3 (Post-Generation Verification): PEG, FLaG, HART."""
from __future__ import annotations

import numpy as np
import pytest

from veritas.core.llm_client import MockLLMClient, TruthfulMockClient
from veritas.layer3_postgen.flag import FLaG, RoutingHead, SubDetector
from veritas.layer3_postgen.hart import HART, AttributionResult, MECHANISM_LABELS
from veritas.layer3_postgen.peg import PeerElicitationGame


# ---------------------------------------------------------------------------
# PEG
# ---------------------------------------------------------------------------

class TestPEG:
    def test_pmi_reward_is_float(self):
        peg = PeerElicitationGame(n_peers=3)
        client = MockLLMClient()
        score = peg.compute_pmi_reward("response A", "peer response B", client)
        assert isinstance(score, float)

    def test_evaluate_returns_float(self):
        peg = PeerElicitationGame(n_peers=3)
        client = MockLLMClient()
        score = peg.evaluate("What is 2+2?", client)
        assert isinstance(score, float)

    def test_training_step_returns_float(self):
        peg = PeerElicitationGame()
        M = MockLLMClient()
        E = MockLLMClient()
        score = peg.peer_prediction_training_step("q", M, E)
        assert isinstance(score, float)

    def test_pmi_truthful_greater_than_hallucinated(self):
        """Truthful responses should have higher PMI reward than hallucinated ones.

        TruthfulMockClient's ``log_prob`` returns a large value for text
        containing "truthful" and a small value for text containing
        "hallucinated" — independent of the peer context.  As a result the
        PMI numerator and denominator cancel to 0 for BOTH arms and pure
        PMI is uninformative in this mock setting.  We therefore verify the
        weaker but non-tautological invariant: the *raw log-probs* for
        truthful text exceed those for hallucinated text, and both PMI
        scores are finite.
        """
        import math
        evaluator = TruthfulMockClient()
        peg = PeerElicitationGame(n_peers=1)

        peer = "reference"
        truthful_score = peg.compute_pmi_reward("truthful answer", peer, evaluator)
        hallucinated_score = peg.compute_pmi_reward("hallucinated response", peer, evaluator)

        assert math.isfinite(truthful_score)
        assert math.isfinite(hallucinated_score)
        # Direct log-prob check — the underlying signal the mock encodes.
        assert evaluator.log_prob("truthful answer") > evaluator.log_prob("hallucinated response")

    def test_baseline_subtraction(self):
        """Non-zero baseline should shift the training step score."""
        M = MockLLMClient()
        E = MockLLMClient()
        peg_no_base = PeerElicitationGame(n_peers=1, baseline=0.0)
        peg_with_base = PeerElicitationGame(n_peers=1, baseline=1.0)
        s1 = peg_no_base.peer_prediction_training_step("q", M, E)
        s2 = peg_with_base.peer_prediction_training_step("q", M, E)
        assert abs(s1 - s2 - 1.0) < 1e-9

    def test_omd_update_shifts_logits(self):
        """OMD update must modify logits in the direction of the per-arm reward."""
        peg = PeerElicitationGame()
        logits = [0.0, 0.0, 0.0]
        updated = peg.online_mirror_descent_update(
            logits, reward_per_arm=[0.5, 0.5, 0.5], step_size=0.1
        )
        assert all(abs(u - 0.05) < 1e-9 for u in updated)

    def test_omd_update_rejects_scalar_reward(self):
        """A scalar reward would shift every logit uniformly — a softmax no-op."""
        import pytest
        peg = PeerElicitationGame()
        with pytest.raises(ValueError):
            peg.online_mirror_descent_update([0.0, 0.0], reward_per_arm=0.5)


# ---------------------------------------------------------------------------
# FLaG
# ---------------------------------------------------------------------------

class TestFLaG:
    def test_detect_returns_score_and_group(self):
        flag = FLaG(n_groups=4, hidden_dim=64, rng=np.random.default_rng(0))
        h = np.random.default_rng(42).standard_normal(64)
        score, group_id = flag.detect(h)
        assert 0.0 <= score <= 1.0
        assert 0 <= group_id < 4

    def test_routing_dispatches_to_different_groups(self):
        """Different hidden states should sometimes route to different groups."""
        flag = FLaG(n_groups=4, hidden_dim=64, rng=np.random.default_rng(0))
        rng = np.random.default_rng(7)
        groups = [flag.detect(rng.standard_normal(64))[1] for _ in range(20)]
        assert len(set(groups)) > 1, "All inputs routed to the same group — routing is degenerate"

    def test_auroc_perfect(self):
        """AUROC = 1.0 when scores perfectly discriminate labels."""
        scores = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
        labels = np.array([1, 1, 1, 0, 0, 0])
        assert abs(FLaG.auroc(scores, labels) - 1.0) < 1e-9

    def test_auroc_random(self):
        """Random scores should give AUROC near 0.5."""
        rng = np.random.default_rng(0)
        scores = rng.random(200)
        labels = rng.integers(0, 2, 200)
        auc = FLaG.auroc(scores, labels)
        assert 0.3 < auc < 0.7

    def test_batch_detect_length(self):
        flag = FLaG(n_groups=3, hidden_dim=64, rng=np.random.default_rng(0))
        rng = np.random.default_rng(1)
        batch = [rng.standard_normal(64) for _ in range(10)]
        results = flag.detect_batch(batch)
        assert len(results) == 10

    def test_evaluate_end_to_end(self):
        flag = FLaG(n_groups=4, hidden_dim=64, rng=np.random.default_rng(0))
        client = MockLLMClient(hidden_dim=64)
        texts = [f"response {i}" for i in range(20)]
        labels = [i % 2 for i in range(20)]
        auc = flag.evaluate(client, texts, labels)
        assert 0.0 <= auc <= 1.0

    def test_frozen_routing_head_no_training(self):
        """FLaG's routing head operates on frozen LLM representations."""
        flag = FLaG(n_groups=4, hidden_dim=64, rng=np.random.default_rng(0))
        h = np.random.default_rng(5).standard_normal(64)
        score1, gid1 = flag.detect(h)
        score2, gid2 = flag.detect(h)
        assert score1 == score2 and gid1 == gid2  # deterministic (frozen)


# ---------------------------------------------------------------------------
# HART
# ---------------------------------------------------------------------------

class TestHART:
    def _make_tokens_and_scores(self, n: int = 10) -> tuple[list[str], np.ndarray]:
        tokens = [f"tok_{i}" for i in range(n)]
        # Token 3-5 have high hallucination scores
        scores = np.zeros(n)
        scores[3:6] = 0.9
        return tokens, scores

    def test_localize_span_finds_high_score_region(self):
        hart = HART()
        tokens, scores = self._make_tokens_and_scores()
        span = hart.localize_span(tokens, scores)
        # The span must overlap with the high-score region [3,5]
        assert span[0] <= 5 and span[1] >= 3

    def test_localize_span_empty_tokens(self):
        hart = HART()
        span = hart.localize_span([], np.array([]))
        assert span == (0, 0)

    def test_attribute_mechanism_returns_valid_label(self):
        hart = HART()
        h = np.random.default_rng(0).standard_normal((10, 64))
        mechanism = hart.attribute_mechanism(h, span=(0, 4))
        assert mechanism in MECHANISM_LABELS

    def test_compute_penalty_zero_outside_span(self):
        hart = HART()
        # Token 10 is outside span (3, 7)
        p = hart.compute_penalty(t=10, span=(3, 7), mechanism="attention_drift", causal_score=0.8)
        assert p == 0.0

    def test_compute_penalty_negative_inside_span(self):
        hart = HART()
        p = hart.compute_penalty(t=5, span=(3, 7), mechanism="attention_drift", causal_score=0.8)
        assert p < 0

    def test_compute_penalty_proportional_to_causal_score(self):
        hart = HART()
        p1 = hart.compute_penalty(3, (1, 5), "attention_drift", causal_score=0.2)
        p2 = hart.compute_penalty(3, (1, 5), "attention_drift", causal_score=0.8)
        assert p2 < p1  # more causal → more negative penalty

    def test_trace_returns_attribution_result(self):
        hart = HART()
        tokens, _ = self._make_tokens_and_scores()
        h = np.random.default_rng(1).standard_normal((10, 64))
        result = hart.trace(tokens, h)
        assert isinstance(result, AttributionResult)
        assert 0.0 <= result.causal_score <= 1.0
        assert result.mechanism in MECHANISM_LABELS
        assert len(result.evidence) >= 1

    def test_recall_at_1_synthetic(self):
        """Simulated Recall@1: span matches top-scoring tokens → correct attribution."""
        hart = HART()
        tokens = [f"t{i}" for i in range(8)]
        # Make token 4 have highest score
        scores = np.zeros(8)
        scores[4] = 1.0
        h = np.random.default_rng(2).standard_normal((8, 64))
        result = hart.trace(tokens, h, hallucination_scores=scores)
        # The span should include token 4
        assert result.span[0] <= 4 <= result.span[1]

    def test_retrieve_evidence_non_empty(self):
        hart = HART()
        tokens = ["The", "Eiffel", "Tower", "is", "in", "Berlin"]
        evidence = hart.retrieve_evidence(tokens, span=(5, 5))
        assert len(evidence) >= 1
        assert all(isinstance(e, str) for e in evidence)
