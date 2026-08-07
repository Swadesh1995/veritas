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
from typing import TYPE_CHECKING

import numpy as np

from veritas.core.types import HallucinationType, LLMClient
from veritas.layer4_policy.grpo import (
    MDPAdvantageState,
    compute_dropout_advantages,
    compute_ep_advantages,
    compute_grpo_loss,
    compute_group_advantages,
    compute_mdp_advantages,
    compute_mixed_cuts_advantages,
    mdp_temperature_schedule,
    predicted_binary_variance,
)
from veritas.penalties.taxonomy import PenaltyCalculator

if TYPE_CHECKING:
    from veritas.core.judge import FrontierJudge


# ---------------------------------------------------------------------------
# Rollout-level reward
# ---------------------------------------------------------------------------

def _correctness_reward(
    client: LLMClient,
    prompt: str,
    rollout: str,
    reference: str,
    *,
    judge: "FrontierJudge | None" = None,
) -> float:
    """Answer-correctness reward for a single rollout.

    Returns ``log P(reference | prompt, rollout)`` — how likely the
    reference answer is once the model has produced ``rollout``.  Higher
    (closer to 0) is better.

    This is the GRPO reward signal.  Earlier revisions used the *variance*
    of R3 token-reflectivity (``aggregate_r3(compute_r3_reward(...))``) as
    the scalar reward, which inverted the objective: a rollout that
    reliably reaches the correct answer has LOW variance across sampled
    continuations and was therefore assigned a LOW reward, so the policy
    was optimised toward inconsistency.  R3 (``r3_reward.compute_r3_reward``)
    remains available as a token-level *diagnostic*, but must not be used as
    the rollout-level reward.

    When a ``FrontierJudge`` is supplied (#8/#12), the reward is an
    INDEPENDENT correctness score in ``[0, 1]`` from the judge
    (``judge.score``) rather than the policy's own ``log_prob`` of the
    reference — breaking the self-evaluation circularity that contributes to
    the reward-variance collapse at 135M/270M.  The judge is called outside
    any autograd graph (no backprop through it is needed), so it is valid in
    both the numpy and Torch trainers.  When ``judge is None`` behaviour is
    unchanged (local ``log_prob``).
    """
    if judge is not None:
        try:
            question = f"{prompt}\nReference answer: {reference}"
            return float(np.clip(judge.score(question, candidate=rollout), 0.0, 1.0))
        except Exception:  # pragma: no cover - defensive
            return 0.0
    context = f"{prompt} {rollout}".strip()
    return float(client.log_prob(reference, context))


# ---------------------------------------------------------------------------
# Advantage-estimator dispatch (variance-preserving GRPO family)
# ---------------------------------------------------------------------------

# Named advantage strategies — the DRO trainer's ``advantage_strategy`` arg
# selects among these.  Default is "mdp" (dual-anchor) because it is the
# single most reliable fix for the 135M/270M zero-variance collapse.
_ADVANTAGE_STRATEGIES = frozenset({"mdp", "ep", "dropout", "mixed_cuts", "legacy"})


def _empty_device_cache() -> None:
    """Best-effort MPS/CUDA cache flush between training steps.

    Import ``torch`` lazily so this module still imports cleanly in envs
    where torch is optional (mock-only unit tests).  Both backends' cache
    APIs are hints — they release the allocator's free list without
    touching live tensors, so calling unconditionally is safe.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dep in prod
        return
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class TrainingStepResult:
    n_rollouts_total: int
    n_rollouts_passing: int
    mean_r3_reward: float
    grpo_loss: float
    rejected_fraction: float
    # GRPO-health telemetry: within-group reward std, closed-form binary-
    # variance predictor p(1-p)(G-1)/G, empirical p, and a boolean flag that
    # trips when std < 1e-6 for the current step.  These populate the
    # ``variance_collapse_detected`` event stream the runner logs.
    reward_std: float = 0.0
    predicted_binary_var: float = 0.0
    empirical_p: float = 0.0
    variance_collapse_detected: bool = False
    # Attribution-rejection telemetry: RAIT partitioned this step into
    # "within parametric" vs "beyond parametric" (via semantic-entropy or
    # rollout consistency).  When True, the entire rollout group was
    # dropped from the policy update (Type-3 rejection).
    attribution_rejected: bool = False


class RubricGate:
    """Hard feasibility constraint for rollout selection.

    Rollouts that fail ANY criterion in the rubric are rejected entirely
    from the policy update pool.  This prevents fluency-over-substance
    reward hacking: the model cannot game a fixed rubric through style alone.

    Extra dimensions added by :class:`SibylSense.propose_new_dimension` are
    natural-language quality labels (``'specificity'``, ``'conciseness'``,
    ...).  A literal substring check for these labels is effectively a
    no-op — the labels almost never appear verbatim in model outputs, so
    the SibylSense adaptive-rubric mechanism would be dormant during DRO.
    Instead, when a ``client`` is provided we use
    :func:`veritas.layer4_policy.sibylsense.llm_judge_dimension` to obtain a
    semantic satisfaction score in [0, 1]; rollouts whose satisfaction
    falls below ``dim_threshold`` are rejected.  Falls back to the legacy
    substring check when no client is available (unit tests, mocks).
    """

    def __init__(
        self,
        criteria: dict[str, object] | None = None,
        *,
        client: LLMClient | None = None,
        dim_threshold: float = 0.5,
    ) -> None:
        self.criteria: dict[str, object] = criteria or {}
        self._extra_dimensions: list[str] = []
        self._client = client
        self._dim_threshold = float(dim_threshold)
        self._judge = None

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
        # Custom extra dimensions added by SibylSense.  When a client is
        # available the check is semantic (log-prob-based judge); otherwise
        # we fall back to the legacy substring behaviour so unit tests that
        # don't pass a client keep working.
        for dim in self._extra_dimensions:
            if self._client is not None:
                # Local import to avoid a circular import: sibylsense already
                # depends transitively on DRO's RubricGate through the runner.
                from veritas.layer4_policy.sibylsense import llm_judge_dimension
                score = llm_judge_dimension(self._client, response, dim, judge=self._judge)
                if score < self._dim_threshold:
                    return False
            else:
                if dim.lower() in response.lower():
                    return False
        return True

    def update(self, new_dimension: str) -> None:
        """Add a new hard-constraint dimension (called by SibylSense)."""
        self._extra_dimensions.append(new_dimension)

    def bind_client(self, client: LLMClient, dim_threshold: float | None = None, *, judge: "FrontierJudge | None" = None) -> None:
        """Attach an LLM client for semantic dimension judgement.

        Trainers (:class:`DROTrainer`, :class:`TorchDROTrainer`) call this in
        ``__init__`` so the same policy that generates rollouts also judges
        proposed dimensions.  ``dim_threshold`` is optional; if omitted the
        existing threshold is preserved.  When ``judge`` is provided, the
        dimension-satisfaction check routes to that independent frontier judge
        (``judge.score``, site #11) instead of the policy's own log-prob —
        breaking the self-evaluation loop on the DRO rollout-gating path.
        """
        self._client = client
        if dim_threshold is not None:
            self._dim_threshold = float(dim_threshold)
        if judge is not None:
            self._judge = judge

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
        *,
        reward_judge: "FrontierJudge | None" = None,
    ) -> None:
        self.policy = policy
        self.ref_policy = ref_policy
        self.rubric_gate = rubric_gate
        # Give the gate access to the policy so SibylSense's proposed
        # dimensions are enforced by semantic judgement rather than the
        # never-firing substring check.
        self.rubric_gate.bind_client(policy, judge=reward_judge)
        self.n_rollouts = n_rollouts
        self.n_r3_samples = n_r3_samples
        self.epsilon = epsilon
        # Optional independent reward judge (#8/#12).  When set, the GRPO
        # rollout reward is ``judge.score`` instead of the policy's own
        # ``log_prob`` of the reference — no self-evaluation circularity.
        self.reward_judge = reward_judge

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

        # --- Step 3: Rollout-level correctness reward — log P(y* | x, rollout).
        # Computed per rollout so GRPO advantages reflect which rollouts
        # actually make the reference answer more likely.  (The reward is NOT
        # R3 variance: variance rewards inconsistency; see _correctness_reward.)
        # Named ``correctness_rewards`` — NOT ``r3_scores`` — because these are
        # answer-correctness log-probs, not R3 token-reflectivity variances.
        # The ``mean_r3_reward`` result field keeps its historical name for
        # API/telemetry stability but carries this correctness mean.
        correctness_rewards = [
            _correctness_reward(
                self.policy, prompt, rollout, reference_answer,
                judge=self.reward_judge,
            )
            for rollout in passing
        ]

        mean_reward = float(np.mean(correctness_rewards))

        # --- Step 4: GRPO loss ---
        # MDP dual-anchor advantages: never collapse to all-zero on a
        # zero-variance group (the legacy std-normaliser does), which is the
        # documented 135M/270M failure mode.
        advantages = compute_mdp_advantages(np.array(correctness_rewards))

        # Simulate token-level ratios π_θ / π_ref via log-prob difference.
        # ``compute_grpo_loss`` accepts only per-rollout scalar ratios of
        # shape (G,) — the per-token (G, T) formulation was removed after
        # verification that no training path ever populated it.
        ratios = np.empty(n_passing, dtype=np.float64)
        for i, r in enumerate(passing):
            lp_theta = self.policy.log_prob(r, prompt)
            lp_ref = self.ref_policy.log_prob(r, prompt)
            ratios[i] = float(np.exp(lp_theta - lp_ref))

        grpo_loss = compute_grpo_loss(ratios, advantages, self.epsilon)

        return TrainingStepResult(
            n_rollouts_total=self.n_rollouts,
            n_rollouts_passing=n_passing,
            mean_r3_reward=mean_reward,
            grpo_loss=grpo_loss,
            rejected_fraction=rejected_frac,
        )


# ---------------------------------------------------------------------------
# TorchDROTrainer — real gradient updates via PyTorch autograd
# ---------------------------------------------------------------------------

def _lp_mean_with_grad(client, text: str, context: str):
    """Mean per-token log-prob of `text` given `context`, with gradient flow.

    Uses the same tail-slicing convention as
    ``LocalTransformersLLMClient.get_token_log_probs``'s FALLBACK path:
    tokenize ``text`` alone (without special tokens) to count how many
    trailing token log-probs belong to it, then tail-slice.  (The non-grad
    ``get_token_log_probs`` additionally prefers an ``offset_mapping``-based
    count when available; this grad-tracked path keeps the simpler standalone
    count so the autograd graph stays clean.  The two agree except on rare
    leading-space subword merges at the context/text junction, where this path
    may differ by ±1 token — acceptable for the GRPO ratio/KL scalars.)

    Numerical safety: ``log_softmax`` upcasts to float32 before the softmax to
    avoid fp16/bf16 underflow on MPS — otherwise a rare NaN in the logits
    (typically after a very large gradient step on a small model) propagates
    into ``lp_theta`` and later into ``torch.exp(lp_theta - lp_ref)``, blowing
    up the loss for every subsequent step.
    """
    import torch
    import torch.nn.functional as F

    full = (context + " " + text) if context else text
    inputs = client.tokenizer(full, return_tensors="pt").to(client.device)
    logits = client.model(**inputs).logits  # (1, seq, vocab) — grad-tracked
    # Upcast to fp32 in log_softmax so a mildly-numerically-degenerate logit
    # row (e.g. a single tail token pushed to +inf by an earlier grad step)
    # doesn't leak NaN into the returned scalar.
    log_probs = F.log_softmax(logits[0].float(), dim=-1)  # (seq, vocab)
    input_ids = inputs["input_ids"][0]
    # token t is predicted by position t-1
    token_lps = log_probs[:-1].gather(1, input_ids[1:].unsqueeze(1)).squeeze(1)

    text_token_count = len(client.tokenizer(
        text, return_tensors="pt", add_special_tokens=False
    )["input_ids"][0])
    # Empty/whitespace-only rollouts: return a well-defined zero rather than
    # falling through to the mean over context tokens.  Falling through would
    # score the *prompt* likelihood as if it were the rollout's log-prob,
    # silently biasing GRPO ratios and the KL term.
    if text_token_count == 0 or token_lps.numel() == 0:
        return torch.zeros((), device=client.device, dtype=logits.dtype)
    text_lps = token_lps[-text_token_count:]
    return text_lps.mean()


@dataclass
class TorchTrainingStepResult:
    n_rollouts_total: int
    n_rollouts_passing: int
    mean_r3_reward: float
    grpo_loss: float
    rejected_fraction: float
    grad_norm: float = 0.0
    # GRPO-health telemetry (see TrainingStepResult docstring above)
    reward_std: float = 0.0
    predicted_binary_var: float = 0.0
    empirical_p: float = 0.0
    variance_collapse_detected: bool = False
    attribution_rejected: bool = False
    # MDP-GRPO diagnostics
    advantage_strategy: str = "mdp"
    temperature_schedule: list[float] = field(default_factory=list)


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
        kl_coef:             KL-penalty coefficient β for the auxiliary loss
                             ``β · KL(π_θ ‖ π_ref)``, estimated with the
                             always-non-negative Schulman k3 estimator
                             ``exp(-Δ) + Δ − 1`` (Δ = log π_θ − log π_ref).
                             The penalty is 0 exactly when π_θ == π_ref and
                             grows as the policy diverges, so it regularises
                             the policy toward the reference rather than
                             rewarding divergence.  Its gradient at step 0
                             (ratio ≡ 1) is 0 — the k3 estimator sits at its
                             minimum — so the step-0 learning signal comes
                             from GRPO reward diversity across rollouts, not
                             from the KL term.  Default 0.0 (pure GRPO).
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
        *,
        advantage_strategy: str = "mdp",
        mdp_dual_anchor_weight: float = 0.5,
        dropout_keep_prob: float = 0.75,
        mixed_cuts_exploit_weight: float = 0.6,
        use_temperature_schedule: bool = True,
        rait_partition_client: LLMClient | None = None,
        rait_entropy_threshold: float | None = None,
        rait_judge: "FrontierJudge | None" = None,
        reward_judge: "FrontierJudge | None" = None,
        variance_collapse_std_threshold: float = 1e-6,
        rait_calibration_window: int = 8,
        rait_percentile: float = 90.0,
        rait_max_reject_fraction: float = 0.40,
        rait_normalize_by_temperature: bool = True,
    ) -> None:
        import torch

        if advantage_strategy not in _ADVANTAGE_STRATEGIES:
            raise ValueError(
                f"advantage_strategy must be one of {_ADVANTAGE_STRATEGIES}; "
                f"got {advantage_strategy!r}"
            )
        self.client = client
        self.rubric_gate = rubric_gate if rubric_gate is not None else RubricGate()
        # SibylSense-proposed dimensions are judged via ``llm_judge_dimension``
        # against the *policy* itself; the substring fallback is only used
        # when the gate is constructed without a client.
        self.rubric_gate.bind_client(client, judge=reward_judge)
        self.n_rollouts = n_rollouts
        self.n_r3_samples = n_r3_samples
        self.epsilon = epsilon
        self.kl_coef = float(kl_coef)
        self.ref_update_interval = int(ref_update_interval)
        self._step_count = 0
        self.optimizer = torch.optim.AdamW(client.model.parameters(), lr=lr)

        # Variance-preserving GRPO family — per-trainer MDP running-median
        # state so multiple trainers on the same process don't share the
        # module-global slot.
        self.advantage_strategy = advantage_strategy
        self.mdp_dual_anchor_weight = float(mdp_dual_anchor_weight)
        self.dropout_keep_prob = float(dropout_keep_prob)
        self.mixed_cuts_exploit_weight = float(mixed_cuts_exploit_weight)
        self.use_temperature_schedule = bool(use_temperature_schedule)
        self._mdp_state = MDPAdvantageState()

        # RAIT (attribution-rejection) partition.  When ``rait_partition_client``
        # is provided, before every training step we assess whether the
        # prompt is *within parametric knowledge* (all rollouts converge on
        # roughly the same answer) or *beyond parametric* (rollouts diverge
        # semantically — hallucination-prone).  Beyond-parametric prompts
        # trigger a Type-3 total-rollout rejection via the taxonomy hook.
        self._rait_client = rait_partition_client
        # Optional hosted judge for semantic rollout clustering (#15).  When
        # provided, ``_rollout_semantic_entropy`` clusters rollouts by
        # ``judge.equivalent`` instead of exact canonical first-sentence
        # identity, so paraphrased-but-agreeing rollouts no longer inflate the
        # entropy estimate and mis-trigger Type-3 rejection.
        self._rait_judge = rait_judge
        # Optional independent reward judge (#8/#12) for the Torch trainer.
        self.reward_judge = reward_judge
        # If threshold is None, we compute a per-model ``rait_percentile``
        # (default 90th) calibrated value the first time we see enough data,
        # then freeze it (see the C1 stabilization note below).
        self._rait_entropy_threshold = rait_entropy_threshold
        self._rait_entropy_history: list[float] = []
        # C1 — RAIT stabilization.  The measured DRO collapse (rejects steps
        # 8–15 wholesale, rait_rejection_fraction ≈ 0.533) traced to an
        # UNSTABLE, SELF-PUNISHING threshold: a 75th-percentile quantile
        # recomputed over a GROWING history each step, so once the early
        # distribution stabilizes every later step exceeds the early quantile
        # and is rejected.  The fix:
        #   * Freeze the threshold after ``rait_calibration_window`` steps
        #     (compute the percentile ONCE, then hold it) — no more ratchet.
        #   * Raise the percentile (default 90th, not 75th) so a stationary
        #     distribution rejects ~10%, not 25%, by construction.
        #   * Enforce a hard live-step floor: never reject more than
        #     ``rait_max_reject_fraction`` of steps in a run, so DRO always has
        #     enough live steps to demonstrate convergence.
        #   * Normalize entropy by the step's exploration temperature so the
        #     temperature schedule (which deliberately raises later-cycle
        #     diversity → entropy) is not self-punishing.
        self._rait_calibration_window = int(rait_calibration_window)
        self._rait_percentile = float(rait_percentile)
        self._rait_max_reject_fraction = float(rait_max_reject_fraction)
        self._rait_normalize_by_temperature = bool(rait_normalize_by_temperature)
        self._rait_frozen_threshold: float | None = None
        self._rait_steps_seen = 0
        self._rait_steps_rejected = 0
        self._penalty_calc = PenaltyCalculator()
        self.variance_collapse_std_threshold = float(variance_collapse_std_threshold)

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
        """Detached, CPU-hosted copy of the current policy ``state_dict``.

        Cloning to CPU keeps the ref snapshot off the model's device (MPS,
        specifically) so the trainer's memory footprint stays at one full-
        precision copy of the model plus one activation graph — instead of
        doubling under a device-local clone.  ``_compute_ref_log_probs``
        moves each tensor back to the model device on the fly during the
        in-place swap.
        """
        return {
            k: v.detach().to("cpu").clone()
            for k, v in self.client.model.state_dict().items()
        }

    def _compute_ref_log_probs(self, rollouts: list[str], prompt: str):
        """Reference log-probs for all rollouts, returned as detached scalars.

        In snapshot mode we swap the frozen state_dict into ``client.model``
        in-place (single ``.data.copy_`` per parameter, no full clone of the
        live weights) and swap the live tensors back at the end.  This
        guarantees ``lp_ref`` is decoupled from ``lp_theta`` whenever the
        snapshot is older than the live weights.  Both the ref snapshot and
        the live backup are CPU-hosted, so at any moment we hold at most one
        extra device-side tensor at a time (during the per-key swap loop),
        keeping peak memory at ~one model copy plus activations.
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

        # Snapshot mode: swap in ref weights in-place using views of the live
        # tensor storage so we don't clone the entire model twice.  Both the
        # ref snapshot (see ``_snapshot_policy_state``) and the live backup
        # live on CPU; at any moment the only extra device-side tensor is the
        # single parameter currently being copied in or out.  This keeps peak
        # device memory at ~1× model + activations rather than 2×.
        state = self.client.model.state_dict()
        live_backup = {
            k: state[k].detach().to("cpu", copy=True) for k in self._ref_state
        }
        try:
            with torch.no_grad():
                for k, ref_tensor in self._ref_state.items():
                    state[k].copy_(ref_tensor.to(state[k].device, non_blocking=True))
                lps = [
                    _lp_mean_with_grad(self.client, r, prompt).detach()
                    for r in rollouts
                ]
        finally:
            with torch.no_grad():
                for k, live_tensor in live_backup.items():
                    state[k].copy_(live_tensor.to(state[k].device, non_blocking=True))
        return lps

    def update_reference(self) -> None:
        """Manually copy current policy weights into the ref snapshot.

        No-op when an external ``ref_client`` is in use (caller is
        responsible for syncing it).  Useful for warm-restart schedules
        the caller controls outside ``training_step``.
        """
        if self._ref_state is not None:
            self._ref_state = self._snapshot_policy_state()

    # ------------------------------------------------------------------
    # Variance-preserving advantage dispatch
    # ------------------------------------------------------------------
    def _compute_advantages(
        self,
        rewards: np.ndarray,
        *,
        rewards_explore: np.ndarray | None = None,
    ) -> np.ndarray:
        """Dispatch to the configured advantage estimator.

        For the ``mixed_cuts`` strategy the caller must supply
        ``rewards_explore``; other strategies ignore it.
        """
        strat = self.advantage_strategy
        if strat == "legacy":
            return compute_group_advantages(rewards)
        if strat == "mdp":
            return compute_mdp_advantages(
                rewards,
                state=self._mdp_state,
                dual_anchor_weight=self.mdp_dual_anchor_weight,
            )
        if strat == "ep":
            return compute_ep_advantages(rewards, state=self._mdp_state)
        if strat == "dropout":
            return compute_dropout_advantages(
                rewards, keep_prob=self.dropout_keep_prob, state=self._mdp_state
            )
        if strat == "mixed_cuts":
            if rewards_explore is None:
                # Degrade to MDP if the caller didn't split rollouts.
                return compute_mdp_advantages(rewards, state=self._mdp_state)
            return compute_mixed_cuts_advantages(
                rewards, rewards_explore,
                exploit_weight=self.mixed_cuts_exploit_weight,
                state=self._mdp_state,
            )
        # Unknown → MDP fallback (defensive; __init__ enforces the whitelist).
        return compute_mdp_advantages(rewards, state=self._mdp_state)

    # ------------------------------------------------------------------
    # RAIT (attribution-rejection) partition
    # ------------------------------------------------------------------
    def _rollout_semantic_entropy(self, rollouts: list[str]) -> float:
        """Semantic-entropy proxy over sampled rollouts.

        Groups identical-canonical answers into bins and returns the
        Shannon entropy of the resulting distribution normalised to [0, 1].
        High entropy → rollouts disagree semantically → the prompt is
        "beyond parametric knowledge" → Type-3 attribution rejection.

        The canonical form is a stripped, lower-cased first-sentence hash;
        we don't need SEP-quality semantic clustering here — the goal is
        to detect obvious divergence and gate the training update.

        When a ``FrontierJudge`` is attached (``self._rait_judge``), rollouts
        are instead clustered by ``judge.equivalent`` (transitive union-find),
        so paraphrased-but-agreeing rollouts collapse into one bin rather than
        inflating the entropy — the #15 semantic-equivalence upgrade.
        """
        if not rollouts:
            return 0.0
        # ``getattr`` default keeps this a pure helper even when the instance
        # was built via ``__new__`` (some unit tests bypass ``__init__``).
        if getattr(self, "_rait_judge", None) is not None:
            labels = self._judge_cluster_rollouts(rollouts)
            counts_arr: dict[int, int] = {}
            for lbl in labels:
                counts_arr[lbl] = counts_arr.get(lbl, 0) + 1
            probs = np.array(list(counts_arr.values()), dtype=float)
        else:
            canon = [r.strip().lower().split(".")[0].strip() for r in rollouts]
            counts: dict[str, int] = {}
            for c in canon:
                counts[c] = counts.get(c, 0) + 1
            probs = np.array(list(counts.values()), dtype=float)
        probs = probs / probs.sum()
        raw_ent = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        max_ent = np.log(max(len(rollouts), 2))
        return float(raw_ent / max_ent) if max_ent > 0 else 0.0

    def _judge_cluster_rollouts(self, rollouts: list[str]) -> list[int]:
        """Union-find semantic clustering of rollouts via ``self._rait_judge``."""
        n = len(rollouts)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                try:
                    same = bool(self._rait_judge.equivalent(rollouts[i], rollouts[j]))
                except Exception:  # pragma: no cover - defensive
                    same = False
                if same:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        return [find(i) for i in range(n)]

    def _rait_should_reject(
        self, rollouts: list[str], temps: list[float] | None = None
    ) -> bool:
        """Decide whether to Type-3-reject the whole rollout group (C1).

        Uses the attribution_rejection hook in ``penalties.taxonomy`` as the
        single source of truth for the rejection semantics.  The gate is a
        STABILIZED semantic-entropy threshold:

          * The threshold is FROZEN after ``rait_calibration_window`` steps
            (computed once at the ``rait_percentile`` quantile of the
            calibration-window entropies, then held fixed) — this stops the
            "later steps always exceed the early quantile" ratchet that caused
            the measured wholesale rejection of steps 8–15.
          * A hard LIVE-STEP FLOOR caps rejection at ``rait_max_reject_fraction``
            of steps seen so far, so DRO always retains enough live steps.
          * Entropy is normalized by the step's mean exploration temperature so
            the multi-temperature schedule isn't self-punishing.
        """
        if (
            self._rait_client is None
            and self._rait_entropy_threshold is None
            and self._rait_judge is None
        ):
            return False
        se = self._rollout_semantic_entropy(rollouts)
        self._rait_steps_seen += 1

        # Explicit user-supplied threshold: compare against the RAW semantic
        # entropy on its native [0,1] scale.  Temperature-normalizing here would
        # silently shift the user's calibrated operating point (se/0.9 > se), so
        # the explicit path is left untouched.  It still records history and
        # respects the shared live-step floor below.
        if self._rait_entropy_threshold is not None:
            self._rait_entropy_history.append(se)
            return self._reject_if_over(se, self._rait_entropy_threshold)

        # C1 percentile path — normalize by the step's mean exploration
        # temperature so a future PER-STEP-VARYING schedule can't self-punish the
        # high-temperature (deliberately more diverse) cycles.  With the default
        # per-step-CONSTANT schedule ``mean_t`` is a per-run constant, so the
        # division cancels against the calibration-window quantile and is a
        # harmless no-op — the ratchet fix here is the FREEZING + live-step
        # floor, not this term.
        if self._rait_normalize_by_temperature and temps:
            mean_t = float(np.mean(temps)) if len(temps) else 1.0
            se_gated = se / max(mean_t, 1e-6)
        else:
            se_gated = se
        self._rait_entropy_history.append(se_gated)

        # Resolve the (frozen) threshold.
        if self._rait_frozen_threshold is not None:
            threshold = self._rait_frozen_threshold
        elif len(self._rait_entropy_history) < self._rait_calibration_window:
            # Still in the calibration window — never reject yet.
            return False
        else:
            # Freeze the threshold ONCE at the raised percentile, then hold.
            self._rait_frozen_threshold = float(
                np.quantile(self._rait_entropy_history, self._rait_percentile / 100.0)
            )
            threshold = self._rait_frozen_threshold

        return self._reject_if_over(se_gated, threshold)

    def _reject_if_over(self, value: float, threshold: float) -> bool:
        """Fire Type-3 rejection iff ``value >= threshold`` AND the run-level
        live-step floor still permits a rejection.

        The floor (``rait_max_reject_fraction``) is the C1 guarantee that DRO
        always keeps enough un-rejected steps to demonstrate convergence — it
        applies on BOTH the explicit-threshold and frozen-percentile paths.
        """
        if value < threshold:
            return False
        prospective_rejected = self._rait_steps_rejected + 1
        if prospective_rejected / max(self._rait_steps_seen, 1) > self._rait_max_reject_fraction:
            return False
        return self._maybe_attribution_reject()

    def _maybe_attribution_reject(self) -> bool:
        """Fire the Type-3 attribution-rejection gate and bump the reject count."""
        fire = self._penalty_calc.attribution_rejection(HallucinationType.ATTRIBUTION)
        if fire:
            self._rait_steps_rejected += 1
        return fire

    def training_step(
        self,
        prompt: str,
        reference_answer: str,
        reasoning_tokens: list[str] | None = None,
    ) -> TorchTrainingStepResult:
        """One DRO step with real gradient update.

        1. Sample G rollouts under no_grad — using a per-rollout
           **multi-temperature schedule** (T ∈ {0.5, 0.8, 1.0, 1.3}) when
           ``use_temperature_schedule=True`` so the resulting group has
           real diversity (MDP-GRPO recipe).
        2. RAIT partition — if the semantic entropy of the rollout group
           exceeds the per-model ``rait_percentile`` threshold (default 90th,
           frozen once after the calibration window; see the C1 stabilization
           note above), invoke ``attribution_rejection`` and skip the update
           (Type-3 gate).
        3. RubricGate — hard reject failures.
        4. R3 rewards under no_grad.
        5. Compute lp_ref for each rollout (snapshot or external ref).
        6. Advantage via the configured strategy (default MDP dual-anchor).
        7. GRPO loss + optional KL penalty via autograd-tracked log-probs.
        8. loss.backward() + optimizer.step().
        9. Optional: refresh ref snapshot every ref_update_interval steps.
        """
        import torch

        self._step_count += 1

        # 1. Rollouts — per-rollout temperature schedule for MDP-GRPO
        if self.use_temperature_schedule:
            temps = mdp_temperature_schedule(self.n_rollouts)
        else:
            temps = [0.9] * self.n_rollouts
        with torch.no_grad():
            rollouts = [
                self.client.generate(prompt, temperature=t).text for t in temps
            ]

        # 2. RAIT (attribution) partition — Type-3 total-rollout rejection
        attribution_rejected = self._rait_should_reject(rollouts, temps)
        if attribution_rejected:
            self._maybe_refresh_ref()
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=0,
                mean_r3_reward=0.0,
                grpo_loss=0.0,
                rejected_fraction=1.0,
                grad_norm=0.0,
                reward_std=0.0,
                predicted_binary_var=0.0,
                empirical_p=0.0,
                variance_collapse_detected=False,
                attribution_rejected=True,
                advantage_strategy=self.advantage_strategy,
                temperature_schedule=list(temps),
            )

        # 3. Rubric gate
        passing_pairs = [
            (r, t) for r, t in zip(rollouts, temps) if self.rubric_gate.check(r)
        ]
        passing = [p[0] for p in passing_pairs]
        passing_temps = [p[1] for p in passing_pairs]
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
                advantage_strategy=self.advantage_strategy,
                temperature_schedule=list(temps),
            )

        # 4. Rollout-level correctness reward — log P(y* | x, rollout).
        # Per-rollout scoring gives GRPO non-zero advantages even at step 0.
        # This is the answer-correctness signal, NOT R3 variance (which would
        # reward inconsistency — see _correctness_reward).
        with torch.no_grad():
            correctness_rewards_list = [
                _correctness_reward(
                    self.client, prompt, rollout, reference_answer,
                    judge=self.reward_judge,
                )
                for rollout in passing
            ]
        correctness_rewards = np.array(correctness_rewards_list, dtype=float)
        mean_reward = float(correctness_rewards.mean())

        # Health telemetry.
        #  * reward_std: the REAL within-group signal — with continuous
        #    correctness rewards this (not the binary predictor) is what
        #    indicates whether GRPO has usable variance this step.
        #  * empirical_above_mean_frac: fraction of rollouts above the group
        #    mean.  This is a dispersion proxy, NOT a success probability — for
        #    any non-degenerate continuous reward it hovers near 0.5.
        #  * predicted_binary_var: closed-form p(1-p)(G-1)/G.  Only meaningful
        #    in the BINARY-reward regime; fed the above-mean fraction it is a
        #    coarse upper-bound diagnostic (peaks at the ~0.5 the fraction
        #    naturally sits at), retained for continuity with the binary
        #    checkpoint-gate telemetry rather than as a per-step signal.
        reward_std = float(correctness_rewards.std())
        empirical_p = float((correctness_rewards > correctness_rewards.mean()).mean())
        pred_var = predicted_binary_variance(empirical_p, n_passing)
        variance_collapse_detected = reward_std < self.variance_collapse_std_threshold

        # 5. Advantage — variance-preserving family.
        # For Mixed-CUTS we split the group into exploitative (T<=0.9) vs
        # exploratory (T>0.9) buckets so the estimator sees the two arms
        # separately.
        if self.advantage_strategy == "mixed_cuts":
            exploit_mask = np.array([t <= 0.9 for t in passing_temps])
            explore_mask = ~exploit_mask
            if exploit_mask.any() and explore_mask.any():
                advantages = self._compute_advantages(
                    correctness_rewards[exploit_mask],
                    rewards_explore=correctness_rewards[explore_mask],
                )
                # Re-order to match ``passing`` (advantages returned as
                # [exploit_advs..., explore_advs...])
                exploit_advs = advantages[: int(exploit_mask.sum())]
                explore_advs = advantages[int(exploit_mask.sum()):]
                advantages_ordered = np.zeros(n_passing)
                advantages_ordered[exploit_mask] = exploit_advs
                advantages_ordered[explore_mask] = explore_advs
                advantages = advantages_ordered
            else:
                advantages = self._compute_advantages(correctness_rewards)
        else:
            advantages = self._compute_advantages(correctness_rewards)

        # 6. Reference log-probs (one batched pass — minimises weight swaps)
        ref_lps = self._compute_ref_log_probs(passing, prompt)

        # 7. GRPO loss + optional KL penalty (gradient flows through lp_theta)
        self.optimizer.zero_grad()
        loss_terms = []
        kl_terms = []
        # Cap on |log(π_θ / π_ref)| before ``exp``.  Without this, a single
        # rollout with ``lp_theta - lp_ref = 50`` produces ratio ≈ 5·10²¹ and,
        # once multiplied by an advantage of order 1, its gradient dominates
        # the optimizer step and injects NaNs into the model weights.
        PPO_LOG_RATIO_CLAMP = 10.0
        for i, rollout in enumerate(passing):
            adv = float(advantages[i])
            lp_theta = _lp_mean_with_grad(self.client, rollout, prompt)
            lp_ref = ref_lps[i]  # already detached scalar tensor
            log_ratio = torch.clamp(
                lp_theta - lp_ref, -PPO_LOG_RATIO_CLAMP, PPO_LOG_RATIO_CLAMP
            )
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, 1.0 - self.epsilon, 1.0 + self.epsilon)
            obj = torch.min(ratio * adv, clipped * adv)
            if not torch.isfinite(obj):
                continue
            loss_terms.append(-obj)  # negate: we minimise

            if self.kl_coef > 0.0:
                # Schulman k3 KL estimator: KL(π_θ ‖ π_ref) ≈
                # exp(-log_ratio) + log_ratio - 1.  This is ALWAYS ≥ 0 and is
                # minimised (=0) exactly when π_θ == π_ref, so adding it to the
                # loss penalises *divergence* from the reference in either
                # direction.  The earlier ``kl_term = log_ratio`` was the raw
                # signed log-ratio: unbounded below and minimised by driving
                # the policy's own log-probs down (rewarding divergence), which
                # fights the GRPO objective.
                kl_term = torch.exp(-log_ratio) + log_ratio - 1.0
                if torch.isfinite(kl_term):
                    kl_terms.append(kl_term)

        if not loss_terms:
            self._maybe_refresh_ref()
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=n_passing,
                mean_r3_reward=mean_reward,
                grpo_loss=0.0,
                rejected_fraction=rejected_frac,
                grad_norm=0.0,
                reward_std=reward_std,
                predicted_binary_var=pred_var,
                empirical_p=empirical_p,
                variance_collapse_detected=variance_collapse_detected,
                advantage_strategy=self.advantage_strategy,
                temperature_schedule=list(temps),
            )

        grpo_loss = torch.stack(loss_terms).mean()
        if kl_terms:
            kl_loss = torch.stack(kl_terms).mean()
            loss = grpo_loss + self.kl_coef * kl_loss
        else:
            loss = grpo_loss

        if not torch.isfinite(loss):
            self._maybe_refresh_ref()
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=n_passing,
                mean_r3_reward=mean_reward,
                grpo_loss=float("nan"),
                rejected_fraction=rejected_frac,
                grad_norm=0.0,
                reward_std=reward_std,
                predicted_binary_var=pred_var,
                empirical_p=empirical_p,
                variance_collapse_detected=variance_collapse_detected,
                advantage_strategy=self.advantage_strategy,
                temperature_schedule=list(temps),
            )

        # 8. Gradient update
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.client.model.parameters(), max_norm=1.0)
        )
        if not np.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            self._maybe_refresh_ref()
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=n_passing,
                mean_r3_reward=mean_reward,
                grpo_loss=float(loss.item()),
                rejected_fraction=rejected_frac,
                grad_norm=grad_norm,
                reward_std=reward_std,
                predicted_binary_var=pred_var,
                empirical_p=empirical_p,
                variance_collapse_detected=variance_collapse_detected,
                advantage_strategy=self.advantage_strategy,
                temperature_schedule=list(temps),
            )
        self.optimizer.step()

        # 9. Periodic ref refresh (snapshot mode only)
        self._maybe_refresh_ref()

        # Free MPS transient allocations before the caller loops back into
        # ``client.generate`` / the next step.
        _empty_device_cache()

        return TorchTrainingStepResult(
            n_rollouts_total=self.n_rollouts,
            n_rollouts_passing=n_passing,
            mean_r3_reward=mean_reward,
            grpo_loss=float(loss.item()),
            rejected_fraction=rejected_frac,
            grad_norm=grad_norm,
            reward_std=reward_std,
            predicted_binary_var=pred_var,
            empirical_p=empirical_p,
            variance_collapse_detected=variance_collapse_detected,
            advantage_strategy=self.advantage_strategy,
            temperature_schedule=list(temps),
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
            term = -lp * adv
            if not torch.isfinite(term):
                # Skip pathological rollouts (e.g. lp is NaN from a fp16
                # underflow) rather than letting a single bad term poison the
                # entire optimiser step.  Mirrors the DRO safety net above.
                continue
            loss_terms.append(term)

        if not loss_terms:
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=self.n_rollouts,
                mean_r3_reward=float(rewards.mean()),
                grpo_loss=0.0,
                rejected_fraction=0.0,
                grad_norm=0.0,
            )

        loss = torch.stack(loss_terms).mean()
        if not torch.isfinite(loss):
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=self.n_rollouts,
                mean_r3_reward=float(rewards.mean()),
                grpo_loss=float("nan"),
                rejected_fraction=0.0,
                grad_norm=0.0,
            )
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.client.model.parameters(), max_norm=1.0)
        )
        if not np.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            return TorchTrainingStepResult(
                n_rollouts_total=self.n_rollouts,
                n_rollouts_passing=self.n_rollouts,
                mean_r3_reward=float(rewards.mean()),
                grpo_loss=float(loss.item()),
                rejected_fraction=0.0,
                grad_norm=grad_norm,
            )
        self.optimizer.step()

        # Free per-step transient allocations to keep the MPS shared pool
        # from creeping toward its 22.6 GiB ceiling.  See the matching call
        # in ``TorchDROTrainer.training_step`` for the rationale.
        _empty_device_cache()

        return TorchTrainingStepResult(
            n_rollouts_total=self.n_rollouts,
            n_rollouts_passing=self.n_rollouts,
            mean_r3_reward=float(rewards.mean()),  # log-prob reward (no R3 in REINFORCE)
            grpo_loss=float(loss.item()),
            rejected_fraction=0.0,
            grad_norm=grad_norm,
        )
