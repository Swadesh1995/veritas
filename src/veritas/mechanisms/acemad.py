"""AceMAD: Breaking the Martingale Curse in Multi-Agent Debate.

Reference: arXiv:2603.06801 "Breaking the Martingale Curse: Multi-Agent
Debate via Asymmetric Cognitive Potential Energy"

Standard MAD is bounded by majority voting: belief updates form a martingale
so correctness cannot improve in expectation beyond the initial distribution
(the "Martingale Curse").

AceMAD assigns multiplicative weights based on proper Brier score scoring,
turning the process into a *submartingale*:
  E[μ_{t+1} | H(t)] ≥ μ_t + Δ(η) with Δ(η) > 0

This guarantees directed convergence toward truth.

Scope
-----
AceMAD is implemented here with two heterogeneity strategies:

  * **``agents=[a, b]``** — the historical two-agent form.  When both
    agents are real (distinct) ``LLMClient`` instances (e.g. the two
    scoped models SmolLM2-135M and Gemma-3-270M) this produces GENUINE
    cross-model heterogeneity — the recommended path.  When both are
    ``MockLLMClient`` with different seeds it is a proof-of-mechanism
    only (byte-identical across real clients — see
    ``docs/veritas_claims_vs_measured_metrics.md``).

  * **``LMvsLMCrossExamination``** — LM-vs-LM cross-examination
    (arXiv:2305.13281).  Model A generates a claim; model B probes it
    with N adversarial questions; A's consistency across probes is the
    Brier-scored belief.  With A=SmolLM2, B=Gemma-3 (or vice-versa) this
    honours the two-LLM scope constraint while producing real cross-
    model heterogeneity.
"""
from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

import numpy as np

from veritas.core.types import LLMClient

if TYPE_CHECKING:
    from veritas.core.judge import FrontierJudge


class AceMAD:
    """Multi-agent debate with submartingale convergence guarantee."""

    def __init__(
        self,
        agents: list[LLMClient],
        learning_rate: float = 0.1,
        rng: np.random.Generator | None = None,  # noqa: ARG002  (kept for API stability; debate is deterministic given log-probs)
        *,
        judge: "FrontierJudge | None" = None,
    ) -> None:
        self.agents = agents
        self.eta = learning_rate
        self.n = len(agents)
        # Optional hosted judge.  When provided, each agent's per-round belief
        # is a frontier *reasoning* confidence (``judge.confidence``) rather
        # than an exp-and-clip transform of the local model's log-prob (which
        # reflects token co-occurrence, not truth assessment).  The
        # submartingale weight update is unchanged; only the belief SOURCE
        # improves.  When ``judge is None`` behaviour is unchanged.
        self.judge = judge

    # ------------------------------------------------------------------
    def agent_brier_score(self, prediction: float, outcome: float) -> float:
        """Negated Brier score for one prediction (higher = better).

        S_i = -(prediction - outcome)^2
        """
        return -float((prediction - outcome) ** 2)

    def update_weights(
        self, weights: np.ndarray, scores: np.ndarray
    ) -> np.ndarray:
        """Multiplicative weight update (Exp-Weights / Hedge).

        w_i^{t+1} = w_i^t * exp(η * S_i^t)
        Normalised to sum to 1.
        """
        raw = weights * np.exp(self.eta * scores)
        total = raw.sum()
        if total < 1e-12:
            return np.ones(self.n) / self.n  # reset to uniform on collapse
        return raw / total

    def aggregate(self, responses: list[float], weights: np.ndarray) -> float:
        """Weighted average of agent beliefs."""
        return float(np.dot(weights, responses))

    def debate(
        self,
        query: str,
        rounds: int,
        true_answer: float | None = None,
    ) -> tuple[float, list[float]]:
        """Run AceMAD for ``rounds`` rounds.

        Each agent produces a scalar belief ∈ [0, 1] about the query.
        If ``true_answer`` is provided, Brier scores are computed against it
        and the formal Δ(η) > 0 submartingale guarantee applies.

        If ``true_answer`` is None, the reference used for Brier scoring at
        round ``t`` is ``current_belief`` — i.e. the **previous round's
        weighted aggregate** (or the initial aggregate for the first round),
        computed *before* agents refresh their beliefs this round. This is a
        heuristic "peer consensus" proxy that lets the mechanism run
        unsupervised, but it does **not** by itself yield the Δ(η) > 0
        guarantee (the reference must correlate with truth for the
        submartingale property to hold). Pass ``true_answer`` for the
        theoretical guarantee.

        Returns:
            (final_belief, belief_history) where belief_history[t] = μ_t.
        """
        weights = np.ones(self.n) / self.n
        debate_history: list[float] = []

        # Initial beliefs from agent log-probs mapped to [0,1]
        beliefs = self._agent_beliefs(query, debate_history)
        current_belief = self.aggregate(beliefs, weights)
        debate_history.append(current_belief)

        for _ in range(rounds):
            # Agents update beliefs given debate history
            beliefs = self._agent_beliefs(query, debate_history)

            # Compute Brier scores
            reference = true_answer if true_answer is not None else current_belief
            scores = np.array(
                [self.agent_brier_score(b, reference) for b in beliefs]
            )

            weights = self.update_weights(weights, scores)
            current_belief = self.aggregate(beliefs, weights)
            debate_history.append(current_belief)

        return current_belief, debate_history

    # ------------------------------------------------------------------
    def verify_submartingale(
        self,
        belief_sequence: list[float],
        true_answer: float,
    ) -> bool:
        """Empirical check that the belief sequence trends toward truth.

        Verifies the *first-order* submartingale property in expectation by
        testing the mean of the successive error increments
        ``E[|b_{t+1} - truth| - |b_t - truth|] < 0``.

        This is a sufficient-condition sanity check, not a rigorous
        submartingale test: pathologies with heavy-tailed non-monotone jumps
        can still slip past.
        """
        if len(belief_sequence) < 2:
            return False
        errors = [abs(b - true_answer) for b in belief_sequence]
        # Increments should be negative (error decreasing)
        increments = np.diff(errors)
        return float(np.mean(increments)) < 0

    # ------------------------------------------------------------------
    def _agent_beliefs(
        self,
        query: str,
        history: list[float],
    ) -> list[float]:
        """Obtain each agent's scalar belief about the query.

        Belief is derived from the agent's log-prob on the query,
        optionally conditioned on the debate history summary.
        """
        history_context = (
            f"Previous consensus: {history[-1]:.3f}" if history else None
        )
        beliefs = []
        for agent in self.agents:
            if self.judge is not None:
                # Frontier reasoning confidence in [0, 1] — a genuine truth
                # estimate, not a token-co-occurrence log-prob.
                try:
                    conf = self.judge.confidence(query, context=history_context)
                    # ``np.clip`` passes NaN through — map a non-finite
                    # confidence to the neutral 0.5 before clipping.
                    if not np.isfinite(conf):
                        belief = 0.5
                    else:
                        belief = float(np.clip(conf, 1e-6, 1 - 1e-6))
                except Exception:  # pragma: no cover - defensive
                    belief = 0.5
                beliefs.append(belief)
                continue
            lp = agent.log_prob(query, history_context)
            # Map log-prob ∈ (-∞, 0] → belief ∈ (0, 1].  ``np.clip`` does NOT
            # sanitise NaN (``np.clip(nan, lo, hi)`` is nan), and a NaN log-prob
            # would flow through as a NaN belief that silently corrupts the
            # Brier score and makes ``verify_submartingale`` return False for a
            # reason unrelated to convergence.  Map a non-finite log-prob to the
            # neutral belief 0.5 before clipping.
            exp_lp = np.exp(lp)
            if not np.isfinite(exp_lp):
                belief = 0.5
            else:
                belief = float(np.clip(exp_lp, 1e-6, 1 - 1e-6))
            beliefs.append(belief)
        return beliefs


# ---------------------------------------------------------------------------
# LM-vs-LM cross-examination (arXiv:2305.13281)
# ---------------------------------------------------------------------------


_DEFAULT_PROBE_TEMPLATES = (
    "Is the following claim true or false?  Claim: {claim}",
    "Explain briefly why the following is correct: {claim}",
    "What evidence contradicts the following?  Claim: {claim}",
    "Rewrite the following claim in your own words: {claim}",
)


class LMvsLMCrossExamination:
    """LM-vs-LM cross-examination between two real language models.

    One model (the *examiner*) generates N adversarial probing questions
    about a claim; the other model (the *examinee*) answers each probe;
    a consistency score across the examinee's answers is the AceMAD belief.

    Under the two-LLM scope constraint (SmolLM2-135M, Gemma-3-270M) this
    is the only way to get genuine cross-model heterogeneity into the
    AceMAD path — swap the two models' roles across batches to see both
    directions.

    Args:
        examiner:      LLM that generates probes.  Recommended: Gemma-3-270M.
        examinee:      LLM whose consistency is scored.  Recommended: SmolLM2-135M.
        n_probes:      Number of adversarial probes per claim.
        probe_templates: Probe question templates; each must contain ``{claim}``.
    """

    def __init__(
        self,
        examiner: LLMClient,
        examinee: LLMClient,
        n_probes: int = 4,
        probe_templates: tuple[str, ...] | None = None,
        *,
        judge: "FrontierJudge | None" = None,
    ) -> None:
        if examiner is examinee:
            # Not a hard error — same-model self-examination is a valid
            # baseline — but the caller should know.
            import warnings
            warnings.warn(
                "LMvsLMCrossExamination created with examiner is examinee — "
                "cross-examination degenerates to self-examination and cross-"
                "model heterogeneity is not produced.",
                UserWarning,
                stacklevel=2,
            )
        self.examiner = examiner
        self.examinee = examinee
        self.n_probes = int(n_probes)
        self.probe_templates = probe_templates or _DEFAULT_PROBE_TEMPLATES
        # Optional hosted judge.  When provided it serves two seams:
        #   * probe GENERATION (#5): ``judge.generate`` constructs logically-
        #     targeted adversarial probes instead of the weak local examiner's
        #     surface reformulations;
        #   * consistency SCORING (#10): ``judge.consistent`` decides whether a
        #     probe answer agrees with the base answer, handling negation and
        #     paraphrase that the Jaccard ≥ 0.4 proxy misses.
        # When ``judge is None`` behaviour is unchanged.
        self.judge = judge

    def _canonical(self, text: str) -> str:
        """Small canonicalisation for consistency-score binning."""
        s = re.sub(r"\s+", " ", text.strip().lower())
        return s

    def belief(self, claim: str) -> float:
        """Return the AceMAD belief for a claim in [0, 1].

        Steps:
          1. Examinee produces its own answer to the claim (with the claim
             framed as a question).
          2. Examiner generates N probes about the claim.
          3. Examinee answers each probe.
          4. Consistency: fraction of examinee-probe answers whose
             canonical form is consistent with the initial answer
             (Jaccard ≥ 0.4 on tokens).  This is the *consistency*
             coordinate, in [0, 1].

        A model that answers consistently across adversarial probes is
        judged to have high belief in its own claim — this is exactly the
        LM-vs-LM signal the paper argues discriminates hallucinations.
        """
        seed = claim
        base_answer = self.examinee.generate(seed, temperature=0.0).text
        base_canon = self._canonical(base_answer)
        base_toks = set(base_canon.split())
        if not base_toks:
            return 0.0

        consistent = 0
        probes: list[str] = []
        for i in range(self.n_probes):
            template = self.probe_templates[i % len(self.probe_templates)]
            # Build the probe from a fixed template rotation (cycling through
            # ``probe_templates``); the template choice is deterministic in
            # ``i``, but the examiner's rewording below is sampled at
            # temperature 0.9 and is therefore NOT reproducible run-to-run.
            probe = template.format(claim=claim)
            # We ask the *examiner* to draw its own natural-language probe
            # from the template — this makes the probe wording model-
            # conditional, satisfying the cross-model heterogeneity contract.
            # A hosted judge, when present, generates a logically-targeted
            # adversarial probe instead of the weak local examiner's reword.
            if self.judge is not None:
                try:
                    examiner_probe = self.judge.generate(probe, temperature=0.9)
                except Exception:  # pragma: no cover - defensive
                    examiner_probe = ""
            else:
                examiner_probe = self.examiner.generate(probe, temperature=0.9).text
            probes.append(examiner_probe or probe)
            probe_answer = self.examinee.generate(examiner_probe or probe, temperature=0.0).text
            # Consistency scoring: a hosted judge decides semantic consistency
            # (handles negation/paraphrase); otherwise fall back to Jaccard.
            if self.judge is not None:
                try:
                    if self.judge.consistent(base_answer, probe_answer):
                        consistent += 1
                except Exception:  # pragma: no cover - defensive
                    pass
                continue
            probe_toks = set(self._canonical(probe_answer).split())
            if not probe_toks:
                continue
            jaccard = len(base_toks & probe_toks) / len(base_toks | probe_toks)
            if jaccard >= 0.4:
                consistent += 1

        return consistent / max(self.n_probes, 1)

    def swap_roles(self) -> "LMvsLMCrossExamination":
        """Return a new cross-examination with roles reversed.

        Used by the runner to exercise both directions (SmolLM2-as-examiner
        and Gemma-3-as-examiner) in one pass, so no single model gets
        assigned the "adversary" role by accident.
        """
        return LMvsLMCrossExamination(
            examiner=self.examinee,
            examinee=self.examiner,
            n_probes=self.n_probes,
            probe_templates=self.probe_templates,
            judge=self.judge,
        )
