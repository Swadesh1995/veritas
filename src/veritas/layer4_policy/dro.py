"""Direct Reasoning Optimisation (DRO) training loop.

Reference: arXiv:2506.13351

DRO combines:
  1. GRPO (group-relative policy optimisation)
  2. R3 token-level dense rewards (reasoning-reflective variance)
  3. Rubric-Gating (hard feasibility constraints — prevents reward hacking)

The key difference from standard RLHF: rubrics are used as HARD CONSTRAINTS
(gate/reject), not as soft dense rewards (which would enable gaming).
Only rollouts that pass the rubric gate contribute to the policy update.

TorchDROTrainer performs *real* gradient updates via PyTorch autograd.
TorchREINFORCETrainer implements a REINFORCE baseline for convergence comparison.
Both work with LocalTransformersLLMClient on MPS/CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from veritas.core.types import LLMClient
from veritas.layer4_policy.grpo import (
    compute_grpo_loss,
    compute_group_advantages,
)
from veritas.layer4_policy.r3_reward import (
    aggregate_r3,
    compute_r3_reward,
)


@dataclass
class TrainingStepResult:
    n_rollouts_total: int
    n_rollouts_passing: int
    mean_r3_reward: float
    grpo_loss: float
    rejected_fraction: float


class RubricGate:
    """Hard feasibility constraint for rollout selection.

    Rollouts that fail ANY criterion in the rubric are rejected entirely
    from the policy update pool.  This prevents fluency-over-substance
    reward hacking: the model cannot game a fixed rubric through style alone.
    """

    def __init__(self, criteria: dict[str, object] | None = None) -> None:
        self.criteria: dict[str, object] = criteria or {}
        self._extra_dimensions: list[str] = []

    def check(self, response: str) -> bool:
        """Return True if the response passes all hard constraints."""
        # Minimum length check
        min_len = int(self.criteria.get("min_length", 0))
        if len(response.split()) < min_len:
            return False
        # Forbidden-string check (e.g. profanity or forbidden phrases)
        forbidden: list[str] = list(self.criteria.get("forbidden", []))
        if any(f.lower() in response.lower() for f in forbidden):
            return False
        # Custom extra dimensions added by SibylSense
        for dim in self._extra_dimensions:
            if dim.lower() in response.lower():
                return False
        return True

    def update(self, new_dimension: str) -> None:
        """Add a new hard-constraint dimension (called by SibylSense)."""
        self._extra_dimensions.append(new_dimension)

    @property
    def all_criteria(self) -> list[str]:
        return list(self.criteria.keys()) + self._extra_dimensions


class DROTrainer:
    """DRO training loop: GRPO + R3 + Rubric-Gating."""

    def __init__(
        self,
        policy: LLMClient,
        ref_policy: LLMClient,
        rubric_gate: RubricGate,
        n_rollouts: int = 8,
        n_r3_samples: int = 4,
        epsilon: float = 0.2,
    ) -> None:
        self.policy = policy
        self.ref_policy = ref_policy
        self.rubric_gate = rubric_gate
        self.n_rollouts = n_rollouts
        self.n_r3_samples = n_r3_samples
        self.epsilon = epsilon

    def training_step(
        self,
        prompt: str,
        reference_answer: str,
        reasoning_tokens: list[str] | None = None,
    ) -> TrainingStepResult:
        """One DRO training step.

        1. Sample G rollouts.
        2. Apply RubricGate — hard reject failures.
        3. Compute R3 token-level rewards on passing rollouts.
        4. Compute GRPO loss.

        Returns:
            TrainingStepResult with diagnostics.
        """
        # --- Step 1: Sample rollouts ---
        rollouts = [self.policy.generate(prompt).text for _ in range(self.n_rollouts)]

        # --- Step 2: Rubric-Gating (hard reject) ---
        passing = [r for r in rollouts if self.rubric_gate.check(r)]
        n_passing = len(passing)
        rejected_frac = 1.0 - (n_passing / self.n_rollouts)

        if n_passing == 0:
            return TrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=0,
                mean_r3_reward=0.0,
                grpo_loss=0.0,
                rejected_fraction=rejected_frac,
            )

        # --- Step 3: R3 token-level rewards — computed per rollout so that
        # GRPO advantages are non-zero even when all rollouts are short or
        # identical.  Each rollout's own tokens serve as its reasoning chain.
        r3_scores = []
        for rollout in passing:
            toks = reasoning_tokens or (rollout.split()[:4] if rollout.split() else ["token"])
            r3_arr = compute_r3_reward(
                prompt, toks, reference_answer, self.policy, n_samples=self.n_r3_samples
            )
            r3_scores.append(aggregate_r3(r3_arr))

        mean_r3 = float(np.mean(r3_scores))

        # --- Step 4: GRPO loss ---
        advantages = compute_group_advantages(np.array(r3_scores))

        # Simulate token-level ratios π_θ / π_ref via log-prob difference
        T = max(len(r.split()) for r in passing)
        ratios = np.ones((n_passing, max(T, 1)))
        for i, r in enumerate(passing):
            lp_theta = self.policy.log_prob(r, prompt)
            lp_ref = self.ref_policy.log_prob(r, prompt)
            ratio = float(np.exp(lp_theta - lp_ref))
            ratios[i, :] = ratio

        grpo_loss = compute_grpo_loss(ratios, advantages, self.epsilon)

        return TrainingStepResult(
            n_rollouts_total=self.n_rollouts,
            n_rollouts_passing=n_passing,
            mean_r3_reward=mean_r3,
            grpo_loss=grpo_loss,
            rejected_fraction=rejected_frac,
        )


# ---------------------------------------------------------------------------
# TorchDROTrainer — real gradient updates via PyTorch autograd
# ---------------------------------------------------------------------------

def _lp_mean_with_grad(client, text: str, context: str):
    """Mean per-token log-prob of `text` given `context`, with gradient flow.

    Identical to LocalTransformersLLMClient.get_token_log_probs but executed
    outside torch.no_grad() so autograd tracks the computation graph.
    """
    import torch
    import torch.nn.functional as F

    full = (context + " " + text) if context else text
    ctx_ids = client.tokenizer(context, return_tensors="pt")["input_ids"][0] if context else []
    ctx_len = len(ctx_ids)

    inputs = client.tokenizer(full, return_tensors="pt").to(client.device)
    logits = client.model(**inputs).logits  # (1, seq, vocab) — grad-tracked
    log_probs = F.log_softmax(logits[0], dim=-1)  # (seq, vocab)
    input_ids = inputs["input_ids"][0]
    # token t predicted by position t-1
    token_lps = log_probs[:-1].gather(1, input_ids[1:].unsqueeze(1)).squeeze(1)
    text_lps = token_lps[max(ctx_len - 1, 0):]
    if text_lps.numel() == 0:
        return token_lps.mean()
    return text_lps.mean()


@dataclass
class TorchTrainingStepResult:
    n_rollouts_total: int
    n_rollouts_passing: int
    mean_r3_reward: float
    grpo_loss: float
    rejected_fraction: float
    grad_norm: float = 0.0


class TorchDROTrainer:
    """DRO trainer that performs real gradient updates (GRPO + R3 + RubricGate).

    Uses LocalTransformersLLMClient directly; accesses .model and .tokenizer
    for autograd-tracked forward passes.  Reference policy log-probs are
    computed under torch.no_grad() — only the policy model receives gradients.

    Reference-policy management
    ---------------------------
    Naive use with ``ref_client=client`` (same Python object) couples the
    reference to the policy, so ``lp_ref`` always equals ``lp_theta`` and the
    GRPO ratio is identically 1.0 — no gradient flows through the clipped
    surrogate at step 0.  This trainer handles that two ways:

    1. **Snapshot mode (auto):** if ``ref_client`` is ``None`` or the same
       object as ``client``, the trainer keeps an internal frozen
       ``state_dict`` snapshot of the policy.  Reference log-probs are
       computed by temporarily loading the snapshot into ``client.model``
       under ``no_grad`` (single weight-swap per step, batched over all
       rollouts).
    2. **External ref:** if ``ref_client`` is a distinct LLM client, its
       own ``model`` is used directly and the snapshot is unused.

    Args:
        client:              LocalTransformersLLMClient (policy, updated).
        ref_client:          Optional second client.  If None or the same
                             object as ``client``, snapshot mode is used.
        rubric_gate:         RubricGate for hard-constraint filtering.
        lr:                  AdamW learning rate.
        n_rollouts:          Rollouts per step (G in the paper).
        n_r3_samples:        Samples per R3 prefix (n in the paper).
        epsilon:              PPO clip range.
        kl_coef:             KL-penalty coefficient β in the auxiliary loss
                             ``β · E[log π_θ − log π_ref]``.  This term has
                             gradient through ``lp_theta`` even when ratio=1,
                             so the trainer learns from step 0 even with
                             frozen ref.  Default 0.0 (pure GRPO).
        ref_update_interval: Number of training steps between reference-
                             policy snapshots.  ``0`` (default) = never
                             refresh (fully frozen reference).  ``N > 0`` =
                             copy current policy weights into the ref
                             snapshot every N steps; this keeps the GRPO
                             ratio well-conditioned over long runs.  Only
                             active in snapshot mode.
    """

    def __init__(
        self,
        client,
        ref_client=None,
        rubric_gate: RubricGate | None = None,
        lr: float = 5e-6,
        n_rollouts: int = 4,
        n_r3_samples: int = 2,
        epsilon: float = 0.2,
        kl_coef: float = 0.0,
        ref_update_interval: int = 0,
    ) -> None:
        import torch
        self.client = client
        self.rubric_gate = rubric_gate if rubric_gate is not None else RubricGate()
        self.n_rollouts = n_rollouts
        self.n_r3_samples = n_r3_samples
        self.epsilon = epsilon
        self.kl_coef = float(kl_coef)
        self.ref_update_interval = int(ref_update_interval)
        self._step_count = 0
        self.optimizer = torch.optim.AdamW(client.model.parameters(), lr=lr)

        # Snapshot vs external-ref decision.  ``ref_client is client`` is the
        # antipattern that causes the documented zero-gradient issue — handle
        # it the same as ``ref_client=None`` and snapshot internally.
        if ref_client is None or ref_client is client:
            self.ref_client = None
            self._ref_state = self._snapshot_policy_state()
        else:
            self.ref_client = ref_client
            self._ref_state = None

    def _snapshot_policy_state(self) -> dict:
        """Detached, cloned copy of the current policy ``state_dict``."""
        return {
            k: v.detach().clone()
            for k, v in self.client.model.state_dict().items()
        }

    def _compute_ref_log_probs(self, rollouts: list[str], prompt: str):
        """Reference log-probs for all rollouts, returned as detached scalars.

        In snapshot mode we load the frozen state_dict into ``client.model``
        once, compute every ``lp_ref`` under ``no_grad``, then restore the
        live policy weights.  This keeps memory at one model copy while
        guaranteeing ``lp_ref`` is decoupled from ``lp_theta`` whenever the
        snapshot is older than the live weights.
        """
        import torch

        if self._ref_state is None:
            # External ref: just call its log_prob method under no_grad
            with torch.no_grad():
                lps = [
                    _lp_mean_with_grad(self.ref_client, r, prompt).detach()
                    for r in rollouts
                ]
            return lps

        # Snapshot mode: swap weights in, compute, swap out.
        live_state = self._snapshot_policy_state()
        self.client.model.load_state_dict(self._ref_state)
        try:
            with torch.no_grad():
                lps = [
                    _lp_mean_with_grad(self.client, r, prompt).detach()
                    for r in rollouts
                ]
        finally:
            self.client.model.load_state_dict(live_state)
        return lps

    def update_reference(self) -> None:
        """Manually copy current policy weights into the ref snapshot.

        No-op when an external ``ref_client`` is in use (caller is
        responsible for syncing it).  Useful for warm-restart schedules
        the caller controls outside ``training_step``.
        """
        if self._ref_state is not None:
            self._ref_state = self._snapshot_policy_state()

    def training_step(
        self,
        prompt: str,
        reference_answer: str,
        reasoning_tokens: list[str] | None = None,
    ) -> TorchTrainingStepResult:
        """One DRO step with real gradient update.

        1. Sample G rollouts under no_grad (generation never needs grad).
        2. RubricGate — hard reject.
        3. R3 rewards under no_grad (rewards are targets).
        4. Compute lp_ref for each rollout (snapshot or external ref).
        5. GRPO loss + optional KL penalty via autograd-tracked log-probs.
        6. loss.backward() + optimizer.step().
        7. Optional: refresh ref snapshot every ref_update_interval steps.
        """
        import torch

        self._step_count += 1

        # 1. Rollouts
        with torch.no_grad():
            rollouts = [self.client.generate(prompt, temperature=0.9).text
                        for _ in range(self.n_rollouts)]

        # 2. Gate
        passing = [r for r in rollouts if self.rubric_gate.check(r)]
        n_passing = len(passing)
        rejected_frac = 1.0 - (n_passing / self.n_rollouts)

        if n_passing == 0:
            # Still respect the refresh cadence so downstream steps see
            # a snapshot consistent with elapsed step count.
            self._maybe_refresh_ref()
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=0,
                mean_r3_reward=0.0,
                grpo_loss=0.0,
                rejected_fraction=rejected_frac,
            )

        # 3. R3 rewards per rollout (no grad needed — these are scalar targets)
        # Per-rollout scoring gives GRPO non-zero advantages even at step 0.
        r3_scores_list = []
        with torch.no_grad():
            for rollout in passing:
                toks = reasoning_tokens or (rollout.split()[:4] if rollout.split() else ["answer"])
                r3_arr = compute_r3_reward(
                    prompt, toks, reference_answer, self.client, n_samples=self.n_r3_samples
                )
                r3_scores_list.append(aggregate_r3(r3_arr))
        r3_scores = np.array(r3_scores_list, dtype=float)
        mean_r3 = float(r3_scores.mean())

        advantages = compute_group_advantages(r3_scores)  # numpy

        # 4. Reference log-probs (one batched pass — minimises weight swaps)
        ref_lps = self._compute_ref_log_probs(passing, prompt)

        # 5. GRPO loss + optional KL penalty (gradient flows through lp_theta)
        self.optimizer.zero_grad()
        loss_terms = []
        kl_terms = []
        for i, rollout in enumerate(passing):
            adv = float(advantages[i])
            lp_theta = _lp_mean_with_grad(self.client, rollout, prompt)
            lp_ref = ref_lps[i]  # already detached scalar tensor
            ratio = torch.exp(lp_theta - lp_ref)
            clipped = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon)
            obj = torch.min(ratio * adv, clipped * adv)
            loss_terms.append(-obj)  # negate: we minimise

            if self.kl_coef > 0.0:
                # Per-rollout KL surrogate: E[log π_θ − log π_ref] over the
                # sampled rollout tokens.  Since the rollout was sampled from
                # the policy, this is an unbiased single-sample estimator of
                # KL(π_θ || π_ref) up to the constant ref-entropy term.
                # Crucially, lp_theta is grad-tracked so this contributes
                # gradient even when ratio == 1 (the documented step-0 case).
                kl_terms.append(lp_theta - lp_ref)

        grpo_loss = torch.stack(loss_terms).mean()
        if kl_terms:
            kl_loss = torch.stack(kl_terms).mean()
            loss = grpo_loss + self.kl_coef * kl_loss
        else:
            loss = grpo_loss

        # 6. Gradient update
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.client.model.parameters(), max_norm=1.0)
        )
        self.optimizer.step()

        # 7. Periodic ref refresh (snapshot mode only)
        self._maybe_refresh_ref()

        return TorchTrainingStepResult(
            n_rollouts_total=self.n_rollouts,
            n_rollouts_passing=n_passing,
            mean_r3_reward=mean_r3,
            grpo_loss=float(loss.item()),
            rejected_fraction=rejected_frac,
            grad_norm=grad_norm,
        )

    def _maybe_refresh_ref(self) -> None:
        """Snapshot the current policy into the ref every N steps, if enabled."""
        if (
            self._ref_state is not None
            and self.ref_update_interval > 0
            and self._step_count % self.ref_update_interval == 0
        ):
            self._ref_state = self._snapshot_policy_state()


# ---------------------------------------------------------------------------
# TorchREINFORCETrainer — vanilla policy gradient baseline for comparison
# ---------------------------------------------------------------------------

class TorchREINFORCETrainer:
    """Vanilla REINFORCE with mean-baseline for convergence comparison vs DRO.

    Uses the same interface as TorchDROTrainer so run_dro_training() can drive
    both trainers and measure steps-to-convergence.

    Reward: log P(reference_answer | prompt, rollout) — encourages outputs
    that make the correct answer more likely, without R3 or RubricGate.
    """

    def __init__(
        self,
        client,
        lr: float = 5e-6,
        n_rollouts: int = 4,
    ) -> None:
        import torch
        self.client = client
        self.n_rollouts = n_rollouts
        self.optimizer = torch.optim.AdamW(client.model.parameters(), lr=lr)

    def training_step(
        self,
        prompt: str,
        reference_answer: str,
    ) -> TorchTrainingStepResult:
        """One REINFORCE step with mean-baseline advantage."""
        import torch

        # Rollouts
        with torch.no_grad():
            rollouts = [self.client.generate(prompt, temperature=0.9).text
                        for _ in range(self.n_rollouts)]

        # Rewards: log P(ref | rollout context) — higher is better
        with torch.no_grad():
            rewards = np.array([
                float(self.client.log_prob(reference_answer, r)) for r in rollouts
            ])

        advantages = compute_group_advantages(rewards)  # same normalisation as DRO

        self.optimizer.zero_grad()
        loss_terms = []
        for i, rollout in enumerate(rollouts):
            adv = float(advantages[i])
            lp = _lp_mean_with_grad(self.client, rollout, prompt)
            loss_terms.append(-lp * adv)

        loss = torch.stack(loss_terms).mean()
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.client.model.parameters(), max_norm=1.0)
        )
        self.optimizer.step()

        return TorchTrainingStepResult(
            n_rollouts_total=self.n_rollouts,
            n_rollouts_passing=self.n_rollouts,
            mean_r3_reward=float(rewards.mean()),  # log-prob reward (no R3 in REINFORCE)
            grpo_loss=float(loss.item()),
            rejected_fraction=0.0,
            grad_norm=grad_norm,
        )
