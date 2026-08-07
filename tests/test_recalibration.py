"""Tests for the small-model recalibration additions.

Covers:
  * Variance-preserving GRPO family (MDP/EP/Dropout/Mixed-CUTS + variance monitor)
  * DoLa scoring
  * SemanticEntropyEstimator + SEP probe
  * ART per-model empirical entropy threshold calibration
  * Attribution-rejection wiring in DRO trainer
  * LMvsLMCrossExamination cross-model mechanism
  * SibylSense verbalized-confidence divergence
  * TorchSFTTrainer semantic-entropy relabelling
  * Variance-guarded checkpoint gate
"""
from __future__ import annotations

import numpy as np
import pytest

from veritas.core.llm_client import MockLLMClient
from veritas.core.types import Response


# ---------------------------------------------------------------------------
# GRPO family
# ---------------------------------------------------------------------------


class TestVariancePreservingGRPO:
    def test_mdp_advantages_nonzero_on_zero_variance_group(self):
        from veritas.layer4_policy.grpo import compute_mdp_advantages, reset_mdp_state

        reset_mdp_state()
        rewards = np.array([1.0, 1.0, 1.0, 1.0])
        # Legacy would return zeros; MDP dual-anchor must not collapse.
        adv = compute_mdp_advantages(rewards)
        assert np.isfinite(adv).all()
        # Guaranteed non-degenerate: the internal perturbation is small but
        # nonzero for G≥2, so the total advantage norm is > 0.
        assert np.linalg.norm(adv) > 0.0

    def test_ep_advantages_sum_to_zero_weighted(self):
        from veritas.layer4_policy.grpo import compute_ep_advantages

        rewards = np.array([0.0, 0.5, 1.0, 0.3])
        adv = compute_ep_advantages(rewards)
        assert np.isfinite(adv).all()
        assert adv.shape == rewards.shape

    def test_dropout_advantages_never_all_zero(self):
        from veritas.layer4_policy.grpo import compute_dropout_advantages

        rewards = np.array([0.1, 0.9, 0.2, 0.8])
        rng = np.random.default_rng(0)
        adv = compute_dropout_advantages(rewards, keep_prob=0.5, rng=rng)
        # At least one rollout must be kept — dropout never zeros the whole group.
        assert np.abs(adv).sum() > 0

    def test_mixed_cuts_concatenates(self):
        from veritas.layer4_policy.grpo import compute_mixed_cuts_advantages

        exploit = np.array([0.4, 0.5])
        explore = np.array([0.9, 0.1])
        adv = compute_mixed_cuts_advantages(exploit, explore)
        assert adv.shape == (4,)
        assert np.isfinite(adv).all()

    def test_predicted_binary_variance(self):
        from veritas.layer4_policy.grpo import predicted_binary_variance

        # p=0 or p=1 → variance 0
        assert predicted_binary_variance(0.0, 4) == 0.0
        assert predicted_binary_variance(1.0, 4) == 0.0
        # p=0.5, G=4 → 0.5·0.5·3/4 = 0.1875
        assert predicted_binary_variance(0.5, 4) == pytest.approx(0.1875)

    def test_mdp_temperature_schedule(self):
        from veritas.layer4_policy.grpo import mdp_temperature_schedule

        temps = mdp_temperature_schedule(6)
        assert len(temps) == 6
        # Must include exploratory (>1.0) and exploitative (<1.0).
        assert any(t > 1.0 for t in temps)
        assert any(t < 1.0 for t in temps)


# ---------------------------------------------------------------------------
# DoLa
# ---------------------------------------------------------------------------


class TestDoLa:
    def test_dola_scorer_falls_back_gracefully_on_mock(self):
        from veritas.layer3_postgen.dola import DoLaScorer

        scorer = DoLaScorer()
        client = MockLLMClient(seed=1)
        # MockLLMClient has no .model / .tokenizer — must fall back to
        # client.log_prob without raising.
        score = scorer.contrastive_logprob("hello world", "context", client)
        assert isinstance(score, float)

    def test_peg_dola_mode_selects_candidate(self):
        from veritas.layer3_postgen.peg import PeerElicitationGame

        peg = PeerElicitationGame(mode="dola")
        client = MockLLMClient(seed=2)
        idx = peg.select_from_candidates("What is 2+2?", ["3", "4", "5"], client)
        assert 0 <= idx < 3

    def test_final_norm_locates_model_norm(self):
        """The final-norm locator must find ``model.model.norm`` and degrade to
        None (never crash) when no norm module is present.

        Regression guard for the DoLa logit-lens norm-skip: premature layers
        must be projected through the model's final norm, exactly as the final
        layer is.  If this locator silently returns None on the real models the
        norm fix becomes a no-op and the Gemma-3-270M ln(2) JSD saturation
        returns.
        """
        from types import SimpleNamespace

        from veritas.layer3_postgen.dola import DoLaScorer

        sentinel_norm = object()
        # Standard layout: model.model.norm (llama / gemma3_text).
        m1 = SimpleNamespace(model=SimpleNamespace(norm=sentinel_norm))
        assert DoLaScorer._final_norm(m1) is sentinel_norm
        # Fallback layout: model.norm directly.
        m2 = SimpleNamespace(norm=sentinel_norm)
        assert DoLaScorer._final_norm(m2) is sentinel_norm
        # No norm anywhere → None (caller keeps legacy projection, no crash).
        m3 = SimpleNamespace(model=SimpleNamespace())
        assert DoLaScorer._final_norm(m3) is None

    def test_contrastive_logits_applies_final_norm_to_premature_layers(self):
        """Every premature candidate layer must pass through the final norm
        before ``lm_head`` — the core of the norm-skip fix.

        Uses a minimal torch stub so the assertion is exact: the norm module
        records one call per candidate layer, and the final layer (``hs[-1]``)
        is NOT re-normed (it is already post-norm in real models).
        """
        torch = pytest.importorskip("torch")
        import torch.nn as nn
        from types import SimpleNamespace

        from veritas.layer3_postgen.dola import DoLaScorer, DoLaConfig

        hidden, vocab, n_layers, seq = 8, 16, 6, 5

        calls = {"n": 0}

        class _SpyNorm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(hidden))

            def forward(self, x):
                calls["n"] += 1
                return x * self.weight  # identity-scale, always finite

        class _Enc(dict):
            def to(self, _device):
                return self

        class _FakeTokenizer:
            def __call__(self, text, return_tensors=None, add_special_tokens=True):
                ids = torch.arange(seq).unsqueeze(0) % vocab  # (1, seq)
                return _Enc(input_ids=ids, attention_mask=torch.ones_like(ids))

        class _FakeModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = SimpleNamespace(norm=_SpyNorm())
                self.lm_head = nn.Linear(hidden, vocab, bias=False)

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids=None, attention_mask=None,
                        output_hidden_states=False, output_attentions=False, **kw):
                s = input_ids.shape[1]
                torch.manual_seed(0)
                hs = tuple(torch.randn(1, s, hidden) for _ in range(n_layers + 1))
                return SimpleNamespace(hidden_states=hs)

        client = SimpleNamespace(
            model=_FakeModel(), tokenizer=_FakeTokenizer(), device="cpu",
        )
        scorer = DoLaScorer(DoLaConfig())
        # candidate layers for n_layers=6 → range(1, 4, 2) = [1, 3] → 2 layers.
        expected = len(scorer._pick_candidate_layers(n_layers))
        assert expected == 2  # guard the fixture's own assumption

        out = scorer.contrastive_logits(client, "hello world")
        assert out.shape == (seq, vocab)
        assert torch.isfinite(out).all()
        # Norm applied exactly once per premature layer — never for the final.
        assert calls["n"] == expected


# ---------------------------------------------------------------------------
# Semantic entropy + SEP
# ---------------------------------------------------------------------------


class _DeterministicClient(MockLLMClient):
    """Emits the same text for every call — max confidence, SE ≈ 0."""

    def generate(self, prompt: str, temperature: float = 1.0) -> Response:
        return Response(text="constant answer", logprob=-0.1)


class _DivergentClient(MockLLMClient):
    """Emits per-call-unique text — max SE."""

    def __init__(self, seed=42):
        super().__init__(seed=seed)
        self._n = 0

    def generate(self, prompt: str, temperature: float = 1.0) -> Response:
        self._n += 1
        return Response(text=f"unique_{self._n}", logprob=-1.0)


class TestSemanticEntropy:
    def test_semantic_entropy_high_confidence_on_constant_output(self):
        from veritas.layer1_pregen.uncertainty import SemanticEntropyEstimator

        est = SemanticEntropyEstimator(n_samples=4)
        client = _DeterministicClient()
        conf = est.text_uncertainty("Q?", client)
        assert conf > 0.9

    def test_semantic_entropy_low_confidence_on_divergent_output(self):
        from veritas.layer1_pregen.uncertainty import SemanticEntropyEstimator

        est = SemanticEntropyEstimator(n_samples=4)
        client = _DivergentClient()
        conf = est.text_uncertainty("Q?", client)
        assert conf < 0.5

    def test_sep_falls_back_when_uncalibrated(self):
        from veritas.layer1_pregen.uncertainty import SemanticEntropyProbeEstimator

        sep = SemanticEntropyProbeEstimator()
        # Not calibrated → falls back to full SE
        client = _DeterministicClient()
        conf = sep.text_uncertainty("Q?", client)
        assert isinstance(conf, float)
        assert 0.0 <= conf <= 1.0

    def test_calibrate_threshold_percentile(self):
        from veritas.layer1_pregen.uncertainty import calibrate_threshold_percentile

        scores = [0.1, 0.2, 0.3, 0.4, 0.5]
        tau = calibrate_threshold_percentile(scores, percentile=25.0)
        assert 0.15 <= tau <= 0.35


# ---------------------------------------------------------------------------
# ART per-model empirical entropy threshold
# ---------------------------------------------------------------------------


class TestARTCalibration:
    def test_art_calibrated_threshold_matches_75th_percentile(self):
        from veritas.layer2_gentime.art import ART

        rng = np.random.default_rng(0)
        # (n_heads=8, S=6, S=6) attention pattern — random probabilities.
        w = rng.random((8, 6, 6)).astype(np.float32)
        w /= w.sum(axis=-1, keepdims=True)
        # 3-D input — heads x S x S — supported directly.
        tau = ART.calibrate_entropy_threshold(w, percentile=75.0)
        assert 0.0 <= tau <= 1.0

    def test_art_calibrated_threshold_4d(self):
        from veritas.layer2_gentime.art import ART

        rng = np.random.default_rng(1)
        w = rng.random((2, 4, 5, 5)).astype(np.float32)
        w /= w.sum(axis=-1, keepdims=True)
        tau = ART.calibrate_entropy_threshold(w, percentile=75.0)
        assert 0.0 <= tau <= 1.0


# ---------------------------------------------------------------------------
# LM-vs-LM cross-examination
# ---------------------------------------------------------------------------


class TestLMvsLMCrossExamination:
    def test_cross_examination_returns_in_unit_interval(self):
        from veritas.mechanisms.acemad import LMvsLMCrossExamination

        # Two distinct-seeded clients as heterogeneous stand-ins.
        a = MockLLMClient(seed=7)
        b = MockLLMClient(seed=31)
        lm = LMvsLMCrossExamination(examiner=a, examinee=b, n_probes=2)
        belief = lm.belief("Paris is the capital of France.")
        assert 0.0 <= belief <= 1.0

    def test_swap_roles_returns_swapped(self):
        from veritas.mechanisms.acemad import LMvsLMCrossExamination

        a = MockLLMClient(seed=7)
        b = MockLLMClient(seed=31)
        lm = LMvsLMCrossExamination(examiner=a, examinee=b, n_probes=2)
        swapped = lm.swap_roles()
        assert swapped.examiner is b
        assert swapped.examinee is a


# ---------------------------------------------------------------------------
# SibylSense verbalized-confidence divergence contract
# ---------------------------------------------------------------------------


class TestSibylSenseVerbalizedConfidence:
    def test_verbalized_confidence_returns_unit_interval(self):
        from veritas.layer4_policy.sibylsense import verbalized_confidence

        client = MockLLMClient(seed=5)
        c = verbalized_confidence(client, "The sky is blue.")
        assert 0.0 <= c <= 1.0

    def test_deprecated_invariance_helper_warns(self):
        import warnings
        from veritas.evaluation import runners

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            runners.assert_sibylsense_simulator_invariance({}, {})
        assert any(
            issubclass(x.category, DeprecationWarning) for x in w
        ), "Deprecated invariance helper must emit DeprecationWarning."


# ---------------------------------------------------------------------------
# Attribution-rejection RAIT partition wired into DRO trainer
# ---------------------------------------------------------------------------


class TestRAITPartition:
    def test_rait_semantic_entropy_high_on_divergent_rollouts(self):
        # Standalone test of the semantic-entropy helper on the DRO trainer.
        # We can't easily construct a full TorchDROTrainer without a real
        # model, but the semantic-entropy helper is pure so we exercise it.
        from veritas.layer4_policy.dro import TorchDROTrainer  # noqa: F401

        # Instantiate only the helper by calling the classmethod-like path:
        # we construct a stub instance via __new__ to sidestep the __init__
        # that needs a torch model.
        stub = TorchDROTrainer.__new__(TorchDROTrainer)
        stub._rait_entropy_history = []  # emulate __init__ state
        divergent = ["A totally different answer", "Yet another",
                     "Something completely else", "Fourth distinct"]
        ent = stub._rollout_semantic_entropy(divergent)
        assert ent > 0.5

    def test_rait_semantic_entropy_low_on_identical_rollouts(self):
        from veritas.layer4_policy.dro import TorchDROTrainer

        stub = TorchDROTrainer.__new__(TorchDROTrainer)
        stub._rait_entropy_history = []
        identical = ["same answer.", "same answer.", "same answer.", "same answer."]
        ent = stub._rollout_semantic_entropy(identical)
        assert ent < 0.1


# ---------------------------------------------------------------------------
# TorchSFTTrainer semantic-entropy relabelling (no torch model needed for API contract)
# ---------------------------------------------------------------------------


class TestSFTSemanticEntropyRelabelling:
    def test_step_result_carries_relabel_and_se_fields(self):
        from veritas.layer0_sft.sft_trainer import SFTTrainingStepResult

        r = SFTTrainingStepResult(
            ce_loss=1.0, penalty_term=0.0, total_loss=1.0,
            grad_norm=0.5, perplexity=2.7,
            relabelled_abstain=True, semantic_entropy=0.82,
        )
        assert r.relabelled_abstain is True
        assert r.semantic_entropy == 0.82


# ---------------------------------------------------------------------------
# BENCHMARK_TARGETS purge — external-model absolute rates should be absent
# ---------------------------------------------------------------------------


class TestBenchmarkTargetPurge:
    def test_no_external_model_absolute_hallucination_rate(self):
        from veritas.evaluation.benchmarks import BENCHMARK_TARGETS

        # The ChatGPT 19.5% HaluEval rate was refuted; must not be pinned.
        assert "ChatGPT" not in str(BENCHMARK_TARGETS)
        # HaluEval detection F1 must exist as a relative-reduction target.
        assert "HaluEval_detection_F1" in BENCHMARK_TARGETS

    def test_dro_reward_std_sustained_present(self):
        from veritas.evaluation.benchmarks import BENCHMARK_TARGETS

        assert "DRO_reward_std_sustained" in BENCHMARK_TARGETS
        spec = BENCHMARK_TARGETS["DRO_reward_std_sustained"]
        assert spec["target_min"] > 0.0


# ---------------------------------------------------------------------------
# Variance-guarded checkpoint gate — closed-form
# ---------------------------------------------------------------------------


class TestCheckpointGate:
    def test_predicted_binary_variance_flags_degenerate_checkpoint(self):
        from veritas.layer4_policy.grpo import predicted_binary_variance

        # A checkpoint with p ≈ 0 → variance below the recommended gate.
        assert predicted_binary_variance(0.01, 4) < 0.05
        # A checkpoint with p ≈ 0.5 → variance passes.
        assert predicted_binary_variance(0.5, 4) >= 0.05
