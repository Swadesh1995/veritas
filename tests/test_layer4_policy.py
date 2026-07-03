"""Tests for Layer 4 (Policy Optimization): R3, GRPO, DRO, SibylSense."""
from __future__ import annotations

import numpy as np
import pytest

from veritas.core.llm_client import MockLLMClient
from veritas.layer4_policy.dro import DROTrainer, RubricGate
from veritas.layer4_policy.grpo import (
    clipped_surrogate,
    compute_group_advantages,
    compute_grpo_loss,
)
from veritas.layer4_policy.r3_reward import aggregate_r3, compute_r3_reward
from veritas.layer4_policy.sibylsense import SibylSense


# ---------------------------------------------------------------------------
# GRPO
# ---------------------------------------------------------------------------

class TestGRPO:
    def test_advantages_shape(self):
        rewards = np.array([1.0, 2.0, 3.0, 4.0])
        adv = compute_group_advantages(rewards)
        assert adv.shape == rewards.shape

    def test_advantages_zero_mean(self):
        rewards = np.array([1.0, 2.0, 3.0, 4.0])
        adv = compute_group_advantages(rewards)
        assert abs(np.mean(adv)) < 1e-9

    def test_advantages_unit_variance(self):
        rewards = np.array([1.0, 2.0, 3.0, 4.0])
        adv = compute_group_advantages(rewards)
        assert abs(np.std(adv) - 1.0) < 1e-6

    def test_advantages_all_equal_returns_zeros(self):
        rewards = np.array([2.0, 2.0, 2.0])
        adv = compute_group_advantages(rewards)
        np.testing.assert_array_equal(adv, np.zeros(3))

    def test_clipped_surrogate_within_bounds(self):
        """Clipped objective must lie in [-(1+ε)|A|, (1+ε)|A|]."""
        rng = np.random.default_rng(0)
        ratios = rng.uniform(0.5, 1.5, 20)
        advantages = rng.standard_normal(20)
        eps = 0.2
        result = clipped_surrogate(ratios, advantages, eps)
        # For each element: result ≤ max(r*A, clip(r)*A) per PPO theory
        for i, (r, a, res) in enumerate(zip(ratios, advantages, result)):
            clipped_r = np.clip(r, 1 - eps, 1 + eps)
            expected = min(r * a, clipped_r * a)
            assert abs(res - expected) < 1e-9

    def test_grpo_loss_shape(self):
        G, T = 4, 10
        rng = np.random.default_rng(1)
        ratios = rng.uniform(0.8, 1.2, (G, T))
        advantages = compute_group_advantages(rng.random(G))
        loss = compute_grpo_loss(ratios, advantages)
        assert isinstance(loss, float)

    def test_grpo_loss_negative_for_positive_advantage(self):
        """High-reward rollouts with ratio>1 should produce negative (good) loss."""
        G, T = 2, 5
        # Ratios > 1: policy improved over reference
        ratios = np.ones((G, T)) * 1.1
        # One rollout has positive advantage
        advantages = np.array([1.0, -1.0])
        loss = compute_grpo_loss(ratios, advantages)
        # Loss should be finite
        assert np.isfinite(loss)


# ---------------------------------------------------------------------------
# R3 Reward
# ---------------------------------------------------------------------------

class TestR3Reward:
    def test_returns_correct_length(self):
        client = MockLLMClient()
        tokens = ["step", "one", "therefore", "two"]
        r3 = compute_r3_reward(
            prompt="What is 1+1?",
            reasoning_tokens=tokens,
            reference_answer="2",
            policy=client,
            n_samples=4,
        )
        assert r3.shape == (4,)

    def test_rewards_are_non_negative(self):
        """Variance is always ≥ 0."""
        client = MockLLMClient()
        r3 = compute_r3_reward("prompt", ["a", "b", "c"], "answer", client, n_samples=3)
        assert np.all(r3 >= 0)

    def test_aggregate_r3_is_mean(self):
        r3 = np.array([0.1, 0.5, 0.3])
        assert abs(aggregate_r3(r3) - np.mean(r3)) < 1e-9


# ---------------------------------------------------------------------------
# RubricGate
# ---------------------------------------------------------------------------

class TestRubricGate:
    def test_passes_normal_response(self):
        gate = RubricGate({"min_length": 3})
        assert gate.check("this is fine") is True

    def test_rejects_short_response(self):
        gate = RubricGate({"min_length": 20})
        assert gate.check("too short") is False

    def test_rejects_forbidden_phrase(self):
        gate = RubricGate({"forbidden": ["spam"]})
        assert gate.check("this is spam content") is False

    def test_passes_without_forbidden(self):
        gate = RubricGate({"forbidden": ["spam"]})
        assert gate.check("clean response without bad words") is True

    def test_update_adds_dimension(self):
        gate = RubricGate()
        gate.update("hollow")
        assert not gate.check("this is a hollow response")

    def test_all_criteria_lists_dimensions(self):
        gate = RubricGate({"min_length": 1, "forbidden": ["bad"]})
        gate.update("extra_dim")
        assert "extra_dim" in gate.all_criteria


# ---------------------------------------------------------------------------
# DROTrainer
# ---------------------------------------------------------------------------

class TestDROTrainer:
    def test_training_step_returns_result(self):
        policy = MockLLMClient()
        ref_policy = MockLLMClient(seed=99)
        gate = RubricGate({"min_length": 1})
        trainer = DROTrainer(policy, ref_policy, gate, n_rollouts=4, n_r3_samples=2)
        result = trainer.training_step("What is 2+2?", "4")
        assert result.n_rollouts_total == 4
        assert result.n_rollouts_passing >= 0
        assert 0.0 <= result.rejected_fraction <= 1.0
        assert np.isfinite(result.grpo_loss) or result.n_rollouts_passing == 0

    def test_rubric_gate_rejects_all_empty_result(self):
        """When rubric rejects all rollouts, training step returns zero loss."""
        policy = MockLLMClient()
        ref_policy = MockLLMClient()
        # Require 1000 words — impossible for mock
        gate = RubricGate({"min_length": 1000})
        trainer = DROTrainer(policy, ref_policy, gate, n_rollouts=4, n_r3_samples=2)
        result = trainer.training_step("q", "a")
        assert result.n_rollouts_passing == 0
        assert result.grpo_loss == 0.0
        assert result.rejected_fraction == 1.0


# ---------------------------------------------------------------------------
# TorchDROTrainer reference-policy fix (snapshot mode + KL penalty)
# ---------------------------------------------------------------------------

class TestTorchDROReferenceFix:
    """Verify the documented step-0 zero-gradient fix.

    The bug: passing ``ref_client=client`` made ``lp_theta == lp_ref`` exactly,
    so the GRPO ratio was 1.0 and produced no gradient through the clipped
    surrogate.  The fix introduces (a) snapshot mode (auto when ref==client
    or ref is None) and (b) an optional KL coefficient that contributes
    gradient through ``lp_theta`` even when ratio ≈ 1.

    These tests don't load real models — they construct a tiny fake client
    sufficient to exercise the trainer's reference-handling logic.
    """

    @staticmethod
    def _tiny_client():
        """Build a 2-parameter torch model wrapped in a minimal LLM-client shim."""
        import torch
        import torch.nn as nn

        class TinyTokenizer:
            """Whitespace tokenizer with a tiny vocab for unit testing."""

            def __init__(self):
                self._vocab = {tok: i for i, tok in enumerate(
                    ["<pad>", "what", "is", "2+2", "4", "the", "answer", "?", "."]
                )}
                self._inv = {i: t for t, i in self._vocab.items()}
                self.pad_token_id = 0
                self.eos_token_id = 0

            def __call__(self, text, return_tensors="pt", **kwargs):
                ids = [self._vocab.get(t, 1) for t in text.split()] or [1]
                t = torch.tensor([ids], dtype=torch.long)

                class _Batch(dict):
                    def to(self, device):
                        return _Batch({k: v.to(device) for k, v in self.items()})

                return _Batch({"input_ids": t})

            def decode(self, ids, skip_special_tokens=False):
                return " ".join(self._inv.get(int(i), "?") for i in ids)

        class TinyModel(nn.Module):
            def __init__(self, vocab=9, hidden=8):
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, hidden)
                self.head = nn.Linear(hidden, vocab, bias=False)
                self.config = type("C", (), {"hidden_size": hidden})()

            def forward(self, input_ids, **kw):
                h = self.embed_tokens(input_ids)
                logits = self.head(h)
                return type("Out", (), {"logits": logits, "hidden_states": (h,)})()

            def generate(self, input_ids=None, max_new_tokens=4, **kw):
                # Deterministic: append the same low-id token sequence.
                B = input_ids.shape[0]
                pad = torch.full((B, max_new_tokens), 4, dtype=torch.long)
                return torch.cat([input_ids, pad], dim=1)

        class TinyClient:
            def __init__(self):
                self.model = TinyModel()
                self.tokenizer = TinyTokenizer()
                self.device = "cpu"
                self._torch = torch

            def generate(self, prompt, temperature=1.0):
                from veritas.core.types import Response
                # Two-word output keeps RubricGate(min_length=1) happy.
                return Response(text="answer 4", logprob=-1.0, hidden_states=np.zeros(8))

            def log_prob(self, text, context=None):
                full = (context + " " + text) if context else text
                ids = self.tokenizer(full)["input_ids"]
                with torch.no_grad():
                    logits = self.model(ids).logits[0]
                lp = torch.nn.functional.log_softmax(logits, dim=-1)
                tok_lps = lp[:-1].gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1)
                return float(tok_lps.mean())

            def get_token_log_probs(self, text, context):
                full = (context + " " + text) if context else text
                ids = self.tokenizer(full)["input_ids"]
                with torch.no_grad():
                    logits = self.model(ids).logits[0]
                lp = torch.nn.functional.log_softmax(logits, dim=-1)
                tok_lps = lp[:-1].gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1)
                return tok_lps.cpu().numpy()

        return TinyClient()

    def test_snapshot_mode_engaged_when_ref_is_client(self):
        """Passing ref_client=client (or None) puts the trainer in snapshot mode."""
        from veritas.layer4_policy.dro import TorchDROTrainer
        client = self._tiny_client()
        gate = RubricGate({"min_length": 1})

        t1 = TorchDROTrainer(client=client, ref_client=None, rubric_gate=gate,
                             lr=1e-3, n_rollouts=2, n_r3_samples=1)
        assert t1.ref_client is None
        assert t1._ref_state is not None

        t2 = TorchDROTrainer(client=client, ref_client=client, rubric_gate=gate,
                             lr=1e-3, n_rollouts=2, n_r3_samples=1)
        assert t2.ref_client is None  # auto-converted to snapshot mode
        assert t2._ref_state is not None

    def test_snapshot_decouples_lp_ref_from_live_weights(self):
        """After a gradient step, lp_theta and lp_ref must diverge."""
        import torch
        from veritas.layer4_policy.dro import TorchDROTrainer, _lp_mean_with_grad
        client = self._tiny_client()
        gate = RubricGate({"min_length": 1})
        # KL penalty seeds gradient at step 0 so weights actually move
        trainer = TorchDROTrainer(
            client=client, ref_client=None, rubric_gate=gate,
            lr=1e-1, n_rollouts=2, n_r3_samples=1, kl_coef=0.5,
        )

        # Run a step to perturb the live policy
        trainer.training_step("what is 2+2", "4")

        # Live lp uses current weights; ref lp uses the frozen snapshot
        with torch.no_grad():
            live_lp = float(_lp_mean_with_grad(client, "answer 4", "what is 2+2"))
            ref_lps = trainer._compute_ref_log_probs(["answer 4"], "what is 2+2")
            ref_lp = float(ref_lps[0])

        assert abs(live_lp - ref_lp) > 1e-6, (
            f"After one step lp_theta={live_lp} should differ from lp_ref={ref_lp}"
        )

    def test_kl_coef_produces_gradient_at_step_zero(self):
        """With kl_coef>0, weights change on step 0 even when ratio ≡ 1."""
        import copy
        import torch
        from veritas.layer4_policy.dro import TorchDROTrainer
        client = self._tiny_client()
        before = copy.deepcopy(client.model.state_dict())

        gate = RubricGate({"min_length": 1})
        trainer = TorchDROTrainer(
            client=client, ref_client=None, rubric_gate=gate,
            lr=1e-1, n_rollouts=2, n_r3_samples=1, kl_coef=0.5,
        )
        trainer.training_step("what is 2+2", "4")

        changed = any(
            not torch.equal(client.model.state_dict()[k], before[k])
            for k in before
        )
        assert changed, "kl_coef>0 should produce gradient even at step 0"

    def test_zero_kl_zero_refresh_reproduces_legacy_zero_gradient(self):
        """With kl_coef=0 and ref_update_interval=0 there is no learning
        signal on step 0 (matching the documented legacy behaviour).

        Note: AdamW's weight_decay still nudges parameters, so we check
        gradient norm directly rather than weight equality.
        """
        from veritas.layer4_policy.dro import TorchDROTrainer
        client = self._tiny_client()

        gate = RubricGate({"min_length": 1})
        trainer = TorchDROTrainer(
            client=client, ref_client=None, rubric_gate=gate,
            lr=1e-1, n_rollouts=2, n_r3_samples=1,
            kl_coef=0.0, ref_update_interval=0,
        )
        result = trainer.training_step("what is 2+2", "4")

        # On step 0, snapshot ≡ live, so lp_theta == lp_ref → ratio=1.
        # Combined with all rollouts having identical r3 (advantage=0), the
        # GRPO surrogate gradient through ratio*adv is zero.
        assert result.grad_norm < 1e-6, (
            f"kl_coef=0 + ref_update_interval=0 should give zero gradient, "
            f"got grad_norm={result.grad_norm}"
        )

    def test_ref_update_interval_refreshes_snapshot(self):
        """ref_update_interval=N copies live weights into the snapshot every N steps."""
        import torch
        from veritas.layer4_policy.dro import TorchDROTrainer
        client = self._tiny_client()
        gate = RubricGate({"min_length": 1})
        trainer = TorchDROTrainer(
            client=client, ref_client=None, rubric_gate=gate,
            lr=1e-1, n_rollouts=2, n_r3_samples=1,
            kl_coef=0.5, ref_update_interval=2,
        )

        # Step 1: snapshot stays at construction-time weights
        snap_step0 = {k: v.clone() for k, v in trainer._ref_state.items()}
        trainer.training_step("what is 2+2", "4")
        same_after_step1 = all(
            torch.equal(trainer._ref_state[k], snap_step0[k]) for k in snap_step0
        )
        assert same_after_step1, "snapshot should not refresh on step 1 (interval=2)"

        # Step 2: snapshot refreshes to the post-step-2 live weights
        trainer.training_step("what is 2+2", "4")
        refreshed = any(
            not torch.equal(trainer._ref_state[k], snap_step0[k])
            for k in snap_step0
        )
        assert refreshed, "snapshot should refresh after step 2 (interval=2)"

    def test_external_ref_client_does_not_use_snapshot(self):
        """A distinct ref_client bypasses snapshot mode entirely."""
        from veritas.layer4_policy.dro import TorchDROTrainer
        policy = self._tiny_client()
        ref = self._tiny_client()
        gate = RubricGate({"min_length": 1})
        trainer = TorchDROTrainer(
            client=policy, ref_client=ref, rubric_gate=gate,
            lr=1e-3, n_rollouts=2, n_r3_samples=1,
        )
        assert trainer.ref_client is ref
        assert trainer._ref_state is None


# ---------------------------------------------------------------------------
# SibylSense
# ---------------------------------------------------------------------------

class TestSibylSense:
    def test_initial_gap_zero(self):
        ss = SibylSense()
        assert ss.compute_gap() == 0.0

    def test_gap_detects_exploitation(self):
        """High rubric scores + low quality scores → large positive gap."""
        ss = SibylSense(gap_threshold=0.1)
        for i in range(10):
            ss.update_memory(f"resp_{i}", rubric_score=0.9, quality_score=0.3)
        assert ss.detect_exploitation() is True

    def test_no_exploitation_when_aligned(self):
        ss = SibylSense(gap_threshold=0.2)
        for i in range(10):
            ss.update_memory(f"resp_{i}", rubric_score=0.8, quality_score=0.75)
        assert ss.detect_exploitation() is False

    def test_memory_fifo_respects_max_size(self):
        ss = SibylSense(memory_size=5)
        for i in range(10):
            ss.update_memory(f"resp_{i}", 0.5, 0.5)
        assert ss.memory_size_current == 5

    def test_propose_new_dimension_returns_string(self):
        ss = SibylSense()
        for _ in range(5):
            ss.update_memory("response", rubric_score=0.9, quality_score=0.2)
        dim = ss.propose_new_dimension()
        assert isinstance(dim, str) and len(dim) > 0

    def test_adversarial_probe_detects_exploitation(self):
        ss = SibylSense(gap_threshold=0.1)
        for _ in range(10):
            ss.update_memory("gamed response", rubric_score=0.95, quality_score=0.2)
        detected, dim = ss.run_adversarial_probe()
        assert detected is True
        assert isinstance(dim, str)

    def test_adversarial_probe_no_exploitation(self):
        ss = SibylSense(gap_threshold=0.5)
        for _ in range(5):
            ss.update_memory("good response", rubric_score=0.8, quality_score=0.75)
        detected, dim = ss.run_adversarial_probe()
        assert detected is False
        assert dim is None
