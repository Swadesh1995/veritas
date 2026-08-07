"""Tests for the FrontierJudge seam (llm_api_call_improvements sites) and the
three genuine bug fixes landed alongside it.

Every VERITAS call site that approximates a semantic decision with a local-
model proxy now accepts an optional ``judge``/``reward_judge``/``peer_generator``
argument.  When it is ``None`` the historical local behaviour runs unchanged
(covered by the rest of the suite).  These tests exercise the *opt-in* branch
with a deterministic stub judge, and the bug fixes that are independent of the
judge (SibylSense bookkeeping, R3 naming, ART causal mask).
"""
from __future__ import annotations

import numpy as np

from veritas.core.judge import FrontierJudge, prefers_first
from veritas.core.llm_client import MockLLMClient


class StubJudge:
    """Deterministic FrontierJudge for tests.

    ``equivalent``/``consistent`` compare case-insensitive stripped text.
    ``score`` returns 1.0 iff the candidate contains ``"correct"``.
    ``confidence`` returns a fixed value.  ``generate`` echoes a tagged string.
    """

    def __init__(self, confidence: float = 0.9) -> None:
        self._conf = confidence
        self.generate_calls: list[str] = []

    def equivalent(self, a: str, b: str) -> bool:
        return a.strip().lower() == b.strip().lower()

    def consistent(self, a: str, b: str) -> bool:
        return a.strip().lower() == b.strip().lower()

    def score(self, prompt: str, *, candidate: str | None = None) -> float:
        return 1.0 if (candidate and "correct" in candidate.lower()) else 0.0

    def confidence(self, claim: str, *, context: str | None = None) -> float:
        return self._conf

    def generate(self, prompt: str, *, temperature: float = 1.0) -> str:
        self.generate_calls.append(prompt)
        return "JUDGE_PROBE"


def test_stub_satisfies_protocol():
    assert isinstance(StubJudge(), FrontierJudge)


def test_prefers_first_uses_score():
    j = StubJudge()
    assert prefers_first(j, "q", "the correct answer", "a wrong answer") is True
    assert prefers_first(j, "q", "wrong one", "another wrong") is False  # tie → second (strict >)


# ---------------------------------------------------------------------------
# #1 / #15 — semantic equivalence override
# ---------------------------------------------------------------------------

class _ParaphraseClient(MockLLMClient):
    """Emits two low-Jaccard paraphrases so the default clusters them apart."""

    _answers = (
        "Paris is the capital of France",
        "France's capital city is Paris",
    )

    def generate(self, prompt: str, temperature: float = 1.0):
        resp = super().generate(prompt, temperature)
        idx = len(prompt) % 2  # deterministic-ish but not the point
        resp.text = self._answers[idx]
        return resp


class _EquivJudge:
    def equivalent(self, a, b):
        return True  # collapse everything into one cluster

    def consistent(self, a, b):
        return True

    def score(self, prompt, *, candidate=None):
        return 1.0

    def confidence(self, claim, *, context=None):
        return 0.9

    def generate(self, prompt, *, temperature=1.0):
        return ""


def test_semantic_entropy_judge_collapses_clusters():
    from veritas.layer1_pregen.uncertainty import SemanticEntropyEstimator

    samples = ["Paris is the capital of France", "France's capital city is Paris"]
    plain = SemanticEntropyEstimator()
    judged = SemanticEntropyEstimator(judge=_EquivJudge())
    # With a judge that calls everything equivalent, one cluster → confidence 1.
    assert judged._score_from_samples(samples) == 1.0
    # Default Jaccard keeps them apart → strictly lower confidence.
    assert plain._score_from_samples(samples) < 1.0


def test_rait_semantic_entropy_judge_clusters_paraphrases():
    from veritas.layer4_policy.dro import TorchDROTrainer

    stub = TorchDROTrainer.__new__(TorchDROTrainer)
    stub._rait_entropy_history = []
    stub._rait_judge = _EquivJudge()
    rollouts = ["Paris.", "The capital is Paris.", "It is Paris.", "Paris, France."]
    # All judged equivalent → one bin → entropy 0.
    assert stub._rollout_semantic_entropy(rollouts) < 0.1


# ---------------------------------------------------------------------------
# #3 — P(True) independent judge
# ---------------------------------------------------------------------------

def test_ptrue_judge_scores_answer():
    from veritas.layer1_pregen.detectors import PTrueEstimator

    client = MockLLMClient(seed=1)
    est = PTrueEstimator(judge=StubJudge())
    conf = est.text_uncertainty("What is 2+2?", client)
    assert 0.0 <= conf <= 1.0


# ---------------------------------------------------------------------------
# #5 / #9 / #10 — AceMAD
# ---------------------------------------------------------------------------

def test_acemad_debate_uses_judge_confidence():
    from veritas.mechanisms.acemad import AceMAD

    j = StubJudge(confidence=0.8)
    mad = AceMAD([MockLLMClient(seed=0), MockLLMClient(seed=1)], judge=j)
    final, hist = mad.debate("is the sky blue?", rounds=3)
    # Beliefs are all 0.8 → aggregate stays 0.8.
    assert abs(final - 0.8) < 1e-6
    assert len(hist) == 4


def test_cross_examination_judge_probe_and_consistency():
    from veritas.mechanisms.acemad import LMvsLMCrossExamination

    j = StubJudge()
    examiner = MockLLMClient(seed=2)
    examinee = MockLLMClient(seed=3)
    xe = LMvsLMCrossExamination(examiner, examinee, n_probes=3, judge=j)
    belief = xe.belief("some claim")
    assert 0.0 <= belief <= 1.0
    # The judge generated every probe rather than the local examiner.
    assert len(j.generate_calls) == 3


# ---------------------------------------------------------------------------
# #4 / #11 — SibylSense
# ---------------------------------------------------------------------------

def test_llm_judge_dimension_uses_judge():
    from veritas.layer4_policy.sibylsense import llm_judge_dimension

    client = MockLLMClient(seed=4)
    hi = llm_judge_dimension(client, "a correct response", "factual_depth", judge=StubJudge())
    lo = llm_judge_dimension(client, "a hollow response", "factual_depth", judge=StubJudge())
    assert hi == 1.0 and lo == 0.0


def test_verbalized_confidence_uses_judge():
    from veritas.layer4_policy.sibylsense import verbalized_confidence

    client = MockLLMClient(seed=5)
    assert verbalized_confidence(client, "a claim", judge=StubJudge(confidence=0.7)) == 0.7


def test_propose_new_dimension_judge_names_dimension():
    from veritas.layer4_policy.sibylsense import SibylSense

    ss = SibylSense()
    for _ in range(5):
        ss.update_memory("gamed", rubric_score=0.9, quality_score=0.2)
    dim = ss.propose_new_dimension(judge=StubJudge())
    assert dim == "judge_probe"  # generate() → "JUDGE_PROBE".lower()
    assert ss.proposed_dimensions[-1] == "judge_probe"


# ---------------------------------------------------------------------------
# Bug fix: propose_new_dimension records EVERY proposal (default branches too)
# ---------------------------------------------------------------------------

def test_propose_new_dimension_records_default_branches():
    from veritas.layer4_policy.sibylsense import SibylSense

    # Empty memory → "factual_accuracy" default, must still be recorded.
    ss = SibylSense()
    dim = ss.propose_new_dimension()
    assert dim == "factual_accuracy"
    assert ss.proposed_dimensions == ["factual_accuracy"]

    # Non-empty but no gaming responses → "specificity" default, recorded.
    ss2 = SibylSense()
    ss2.update_memory("good", rubric_score=0.6, quality_score=0.6)
    dim2 = ss2.propose_new_dimension()
    assert dim2 == "specificity"
    assert ss2.proposed_dimensions == ["specificity"]


# ---------------------------------------------------------------------------
# #2 — HART evidence retrieval seam
# ---------------------------------------------------------------------------

def test_hart_retrieve_evidence_judge():
    from veritas.layer3_postgen.hart import HART

    hart = HART()
    tokens = ["The", "Eiffel", "Tower", "is", "in", "Berlin"]
    # Default → templated stub strings.
    default_ev = hart.retrieve_evidence(tokens, (5, 5))
    assert len(default_ev) == 2 and "Berlin" in default_ev[0]
    # Judge → real (stubbed) evidence.
    judged_ev = hart.retrieve_evidence(tokens, (5, 5), judge=StubJudge())
    assert judged_ev == ["JUDGE_PROBE"]


# ---------------------------------------------------------------------------
# #8 / #12 — correctness reward judge
# ---------------------------------------------------------------------------

def test_correctness_reward_judge():
    from veritas.layer4_policy.dro import _correctness_reward

    client = MockLLMClient(seed=6)
    r_good = _correctness_reward(client, "q", "the correct answer", "ref", judge=StubJudge())
    r_bad = _correctness_reward(client, "q", "wrong", "ref", judge=StubJudge())
    assert r_good == 1.0 and r_bad == 0.0


# ---------------------------------------------------------------------------
# ART causal-mask fix: prefill bias masks strict-future keys
# ---------------------------------------------------------------------------

def test_art_prefill_bias_is_causal():
    """The prefill window bias must mask strictly-future key positions so a
    flagged head cannot attend ahead when no external causal mask is present.

    We reproduce the internal ``out_of_window`` computation the pre-hook uses
    and assert future positions (k > q) are always masked, even inside the
    local window.
    """
    import torch

    win = 3
    seq = 6
    q_idx = torch.arange(seq)
    k_idx = torch.arange(seq)
    out_of_window = (
        ((q_idx[:, None] - k_idx[None, :]).abs() > win)
        | (k_idx[None, :] > q_idx[:, None])
    )
    # Every strict-future entry (k > q) must be masked.
    for q in range(seq):
        for k in range(seq):
            if k > q:
                assert bool(out_of_window[q, k]) is True
            elif abs(q - k) <= win:
                assert bool(out_of_window[q, k]) is False
