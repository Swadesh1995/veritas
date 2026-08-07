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
        """Clipping never increases the objective — the PPO guarantee.

        Non-tautological invariants verified without re-implementing the
        formula:
          1. Whenever the ratio lies inside ``[1-ε, 1+ε]`` the clip is a
             no-op, so ``result == ratio * advantage``.
          2. For every element ``result ≤ max(r·A, r_clip·A)`` (result is
             the min of the two, so this is by construction — but importantly
             the *unclipped* ratio·advantage is never below the clipped one
             beyond the surrogate's own choice).
          3. Positive-advantage cap: when ``A ≥ 0``, ``result ≤ (1+ε)·A``
             (the clip enforces the upper bound on the "good" direction).
        """
        rng = np.random.default_rng(0)
        ratios = rng.uniform(0.5, 1.5, 20)
        advantages = rng.standard_normal(20)
        eps = 0.2
        result = clipped_surrogate(ratios, advantages, eps)

        # (1) In-range ratios: clipping is a no-op.
        in_range = (ratios >= 1.0 - eps) & (ratios <= 1.0 + eps)
        assert np.allclose(result[in_range], ratios[in_range] * advantages[in_range])

        # (2) result ≤ max(r·A, clip·A) always (by min-definition).
        r_clipped = np.clip(ratios, 1.0 - eps, 1.0 + eps)
        assert np.all(result <= np.maximum(ratios * advantages, r_clipped * advantages) + 1e-9)

        # (3) Positive-advantage upper bound.
        pos = advantages >= 0
        assert np.all(result[pos] <= (1.0 + eps) * advantages[pos] + 1e-9)

    def test_grpo_loss_shape(self):
        """compute_grpo_loss returns a scalar float and is finite."""
        import math
        G = 4
        rng = np.random.default_rng(1)
        ratios = rng.uniform(0.8, 1.2, G)  # (G,) — the only shape the API accepts
        advantages = compute_group_advantages(rng.random(G))
        loss = compute_grpo_loss(ratios, advantages)
        assert isinstance(loss, float)
        assert math.isfinite(loss)

    def test_grpo_loss_accepts_scalar_ratios(self):
        """1-D ratios of shape (G,) — one scalar ratio per rollout — must work."""
        rng = np.random.default_rng(2)
        G = 4
        ratios = rng.uniform(0.8, 1.2, G)
        advantages = compute_group_advantages(rng.random(G))
        loss = compute_grpo_loss(ratios, advantages)
        assert isinstance(loss, float)

    def test_grpo_loss_rejects_2d_ratios(self):
        """Per-token (G, T) inputs were removed — must raise ValueError."""
        G, T = 2, 5
        ratios = np.ones((G, T)) * 1.1
        advantages = np.array([1.0, -1.0])
        with pytest.raises(ValueError):
            compute_grpo_loss(ratios, advantages)

    def test_grpo_loss_negative_for_positive_advantage(self):
        """High-reward rollouts with ratio>1 should produce negative (good) loss."""
        G = 2
        # Ratios > 1: policy improved over reference
        ratios = np.array([1.1, 1.1])
        # Both rollouts have positive advantage — the surrogate becomes
        # min(1.1·1, 1.1·1) = 1.1 for each, so mean = 1.1 and loss = -1.1.
        # With mixed advantages (e.g. [+1, -1]) the contributions cancel and
        # loss is exactly 0.0, which would not exercise the "negative" claim.
        advantages = np.array([1.0, 1.0])
        loss = compute_grpo_loss(ratios, advantages)
        assert np.isfinite(loss)
        # Direction check — matches the test name and the paper's intent.
        assert loss < 0, (
            f"Positive-advantage rollouts should produce negative loss, got {loss}"
        )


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

    def test_semantic_dimension_gate_rejects_low_satisfaction(self):
        """With a client bound and a low-scoring stub, the gate rejects."""

        class _StubLow:
            def log_prob(self, text, context=None):
                # lp_yes = -5, lp_no = 0 → σ(-5) ≈ 0.0067 < threshold
                return -5.0 if text == "yes" else 0.0

        gate = RubricGate({"min_length": 1}, client=_StubLow(), dim_threshold=0.5)
        gate.update("specificity")
        # Response literally contains no word "specificity" — the legacy
        # substring gate would let it pass; the semantic gate must reject.
        assert gate.check("a perfectly fine response") is False

    def test_semantic_dimension_gate_passes_high_satisfaction(self):
        class _StubHigh:
            def log_prob(self, text, context=None):
                # lp_yes = 0, lp_no = -5 → σ(5) ≈ 0.993 > threshold
                return 0.0 if text == "yes" else -5.0

        gate = RubricGate({"min_length": 1}, client=_StubHigh(), dim_threshold=0.5)
        gate.update("specificity")
        assert gate.check("a perfectly fine response") is True

    def test_bind_client_switches_to_semantic_check(self):
        """Late-bound client should upgrade the extra-dim check from substring."""
        gate = RubricGate({"min_length": 1})
        gate.update("specificity")
        # Without a client, substring check passes (no 'specificity' literal).
        assert gate.check("a response") is True

        class _StubLow:
            def log_prob(self, text, context=None):
                return -5.0 if text == "yes" else 0.0

        gate.bind_client(_StubLow())
        # After binding, the same response must be judged and rejected.
        assert gate.check("a response") is False

    def test_bind_client_updates_dim_threshold_when_provided(self):
        """`bind_client(client, dim_threshold=X)` must update the gate's threshold.

        The gate's satisfaction score for the stub client sits ~0.5. With a
        high threshold (0.99) the response is rejected; passing a low
        threshold via ``bind_client`` should flip that to accept — exercising
        the ``if dim_threshold is not None:`` branch on dro.py:114 that is
        otherwise dead from the test suite's perspective.
        """
        class _StubMid:
            def log_prob(self, text, context=None):
                # σ(0) = 0.5 → boundary case controlled entirely by threshold.
                return 0.0

        # Construct with a *high* threshold — the stub's ~0.5 score will not clear it.
        gate = RubricGate({"min_length": 1}, client=_StubMid(), dim_threshold=0.99)
        gate.update("specificity")
        assert gate.check("a perfectly fine response") is False

        # Rebind with a low threshold; same client, same response — must now pass.
        gate.bind_client(_StubMid(), dim_threshold=0.01)
        assert gate.check("a perfectly fine response") is True

    def test_bind_client_without_threshold_preserves_existing(self):
        """`bind_client(client)` (no dim_threshold) must not touch the current threshold.

        Pins the docstring contract that omitting the parameter preserves the
        previously configured threshold — a regression that coerced None→0.0
        would silently accept everything.
        """
        class _Stub:
            def log_prob(self, text, context=None):
                return 0.0

        gate = RubricGate({"min_length": 1}, dim_threshold=0.99)
        gate.update("specificity")
        gate.bind_client(_Stub())  # no dim_threshold arg
        # Threshold must still be 0.99, so the stub's 0.5 score is rejected.
        assert gate._dim_threshold == pytest.approx(0.99)
        assert gate.check("a perfectly fine response") is False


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

    def test_reward_diversity_produces_gradient_at_step_zero(self):
        """Reward diversity across rollouts must produce a gradient on step 0.

        The GRPO learning signal at step 0 (where the frozen snapshot equals
        the live policy, so ratio ≡ 1) comes from *advantage* — i.e. the
        rollouts earning different correctness rewards ``log P(y*|x, rollout)``.
        Even at ratio ≡ 1 the surrogate ``ratio·A`` has a nonzero gradient
        through ``lp_theta`` whenever ``A ≠ 0``.

        Note: this deliberately does NOT rely on the KL term for the step-0
        signal.  With the correct (Schulman k3) KL estimator the penalty sits
        at its minimum when π_θ == π_ref, so its gradient at step 0 is zero —
        the earlier ``kl_term = log_ratio`` produced a spurious step-0 gradient
        only because the raw signed log-ratio is not a valid divergence.
        """
        from veritas.core.types import Response
        from veritas.layer4_policy.dro import TorchDROTrainer
        client = self._tiny_client()

        # Make rollouts differ so their correctness rewards differ → nonzero
        # advantage.  Cycle through distinct token strings the tiny vocab knows.
        _rollouts = iter(["answer 4", "the answer", "4 the answer", "answer answer 4"])

        def _diverse_generate(prompt, temperature=1.0):
            try:
                text = next(_rollouts)
            except StopIteration:
                text = "answer 4"
            return Response(text=text, logprob=-1.0, hidden_states=np.zeros(8))

        client.generate = _diverse_generate

        gate = RubricGate({"min_length": 1})
        trainer = TorchDROTrainer(
            client=client, ref_client=None, rubric_gate=gate,
            lr=1e-1, n_rollouts=4, n_r3_samples=1, kl_coef=0.0,
        )
        result = trainer.training_step("what is 2+2", "4")

        assert result.grad_norm > 1e-6, (
            f"Reward diversity should produce a nonzero gradient at step 0, "
            f"got grad_norm={result.grad_norm}"
        )

    def test_correct_kl_penalty_is_non_negative_and_zero_at_step_zero(self):
        """The Schulman k3 KL penalty is ≥ 0 and adds no gradient at ratio ≡ 1.

        Regression guard for the KL-sign bug: the old ``kl_term = log_ratio``
        was the signed mean log-ratio (unbounded below, minimised by driving
        the policy's own log-probs down — i.e. rewarding divergence).  The
        corrected estimator ``exp(-Δ)+Δ-1`` is non-negative and, at step 0
        where π_θ == π_ref (Δ = 0), sits exactly at its minimum with zero
        gradient — so with identical rollouts (no reward diversity) the total
        gradient is ~0 even though kl_coef > 0.
        """
        from veritas.layer4_policy.dro import TorchDROTrainer
        client = self._tiny_client()  # identical rollouts → no reward diversity

        gate = RubricGate({"min_length": 1})
        trainer = TorchDROTrainer(
            client=client, ref_client=None, rubric_gate=gate,
            lr=1e-1, n_rollouts=2, n_r3_samples=1, kl_coef=0.5,
        )
        result = trainer.training_step("what is 2+2", "4")

        assert np.isfinite(result.grpo_loss)
        assert result.grad_norm < 1e-3, (
            f"A correct KL penalty adds no step-0 gradient at ratio≡1; "
            f"got grad_norm={result.grad_norm}"
        )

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
