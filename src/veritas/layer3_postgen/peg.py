"""Peer Elicitation Games (PEG) — with DoLa layer-contrast option.

Reference: arXiv:2505.13636 "Incentivizing Truthful Language Models via
Peer Elicitation Games" — NeurIPS 2025

Two scoring modes are supported:

1. ``mode='peg'`` (legacy): PMI(r_i, r_j) — peer-elicitation.  At the
   135M/270M scale a single peer at temperature 1.0 makes PMI degenerate
   and produces the documented ARC-Easy reversal (SmolLM2 −13.3pp,
   Gemma −33.3pp).  Kept for reproducibility of the reversal finding.

2. ``mode='dola'`` (default at ≤270M): replaces the amateur-peer PMI with
   DoLa layer-contrast decoding within the SINGLE policy model — no peer
   sample, no second-model requirement.  Refuted at this scale for the
   expert/amateur pair, but the *single-model* layer contrast (arXiv:
   2309.03883) has independent evidence for TruthfulQA gains and no
   architectural dependency on cross-model heterogeneity.

The multiple-choice path in ``run_arc`` should switch to
``mode='dola'`` when the client exposes the transformer surface DoLa
requires.  The legacy peer-prediction training-step helper is kept
untouched so downstream RL experiments can still exercise PEG.
"""
from __future__ import annotations

import numpy as np

from veritas.core.math_utils import pmi
from veritas.core.types import LLMClient
from veritas.layer3_postgen.dola import DoLaConfig, DoLaScorer


class PeerElicitationGame:
    """PEG evaluator and training-step helper.

    Args:
        n_peers:      Number of peer responses to draw (peg mode only).
        baseline:     Variance-reduction baseline subtracted from the score.
        mode:         Either ``"peg"`` (legacy amateur-peer PMI) or
                      ``"dola"`` (single-model layer contrast).  Default
                      ``"dola"`` because at ≤270M scale the peer-pair PMI
                      is a documented reversal (see docstring).
        dola_config:  DoLa configuration; ignored when ``mode='peg'``.
    """

    def __init__(
        self,
        n_peers: int = 3,
        baseline: float = 0.0,
        *,
        mode: str = "dola",
        dola_config: DoLaConfig | None = None,
    ) -> None:
        if mode not in {"peg", "dola"}:
            raise ValueError(f"mode must be 'peg' or 'dola'; got {mode!r}")
        self.n_peers = n_peers
        self.baseline = baseline
        self.mode = mode
        self._dola = DoLaScorer(dola_config) if mode == "dola" else None

    # ------------------------------------------------------------------
    def compute_pmi_reward(
        self,
        response: str,
        peer_response: str,
        client: LLMClient,
    ) -> float:
        """PMI-based PEG reward.

        R_PEG = log P(r_i | r_j) − log P(r_i)

        Legacy mode only — for DoLa the score is computed without a peer;
        callers using DoLa mode should call ``score_candidate`` instead.
        """
        log_joint = client.log_prob(response, peer_response)
        log_marginal = client.log_prob(response)
        return pmi(log_joint, log_marginal)

    def score_candidate(
        self,
        candidate: str,
        question: str,
        client: LLMClient,
    ) -> float:
        """Score a candidate answer under the configured mode.

        Both modes return a scalar reward; callers pick the arg-max
        across candidates to select an answer.  This is the single API
        the ARC/MMLU runner should call.
        """
        if self.mode == "dola" and self._dola is not None:
            return float(self._dola.contrastive_logprob(candidate, question, client))
        # PEG legacy: PMI against a single high-temp peer.
        peer = client.generate(question, temperature=1.2).text
        return self.compute_pmi_reward(candidate, peer, client)

    def select_from_candidates(
        self,
        question: str,
        candidates: list[str],
        client: LLMClient,
    ) -> int:
        """Arg-max candidate index under the configured mode.

        Drop-in replacement for ``argmax([compute_pmi_reward(c, peer)...])``
        in the MC-question paths.

        In PEG mode every candidate MUST be scored against the SAME peer
        sample(s): PMI is only comparable across candidates when the
        conditioning context is held fixed.  Sampling a fresh random peer per
        candidate (as ``score_candidate`` does for one-off scoring) would make
        the arg-max compare rewards computed under different conditions — pure
        noise.  We therefore sample the shared peer set here and reuse it.
        """
        if self.mode == "dola" and self._dola is not None:
            scores = [
                float(self._dola.contrastive_logprob(c, question, client))
                for c in candidates
            ]
        else:
            # Shared peer set for all candidates.
            n = max(1, self.n_peers)
            peers = [client.generate(question, temperature=1.2).text for _ in range(n)]
            scores = [
                float(np.mean([self.compute_pmi_reward(c, p, client) for p in peers]))
                for c in candidates
            ]
        if not scores:
            return 0
        best = 0
        best_score = scores[0]
        for i, s in enumerate(scores):
            if s > best_score:
                best_score = s
                best = i
        return best

    def select_from_candidates_checked(
        self,
        question: str,
        candidates: list[str],
        client: LLMClient,
    ) -> tuple[int, dict]:
        """Arg-max candidate index PLUS a degeneracy verdict.

        Mirrors :meth:`select_from_candidates` but returns ``(index, meta)``
        where ``meta['degenerate']`` flags a no-signal score vector (constant
        scores / floor-clamped / empty-token fallback).  On a degenerate
        vector ``index`` is only the index-0 arg-max fallback and MUST NOT be
        credited as a genuine selection — this is the guard against the
        Gemma-3-270M "DoLa=1.0" artefact where every contrasted candidate
        collapses to the same score and index 0 happens to be the gold answer.

        In DoLa mode the verdict comes from the DoLa scorer directly.  In PEG
        mode the same :func:`argmax_with_degeneracy_check` is applied to the
        mean-PMI scores so both modes share one integrity contract.
        """
        if self.mode == "dola" and self._dola is not None:
            return self._dola.select_from_candidates_checked(question, candidates, client)
        from veritas.layer3_postgen.dola import argmax_with_degeneracy_check

        n = max(1, self.n_peers)
        peers = [client.generate(question, temperature=1.2).text for _ in range(n)]
        scores = [
            float(np.mean([self.compute_pmi_reward(c, p, client) for p in peers]))
            for c in candidates
        ]
        idx, meta = argmax_with_degeneracy_check(scores)
        meta["scores"] = [float(s) for s in scores]
        return idx, meta

    def select_from_candidates_gated(
        self,
        question: str,
        candidates: list[str],
        client,
        *,
        jsd_threshold: float = 0.02,
    ) -> tuple[int, dict]:
        """DoLa layer-differentiation-gated MC selection (B2).

        In DoLa mode this delegates to
        :meth:`DoLaScorer.select_from_candidates_gated`, which routes each
        question to the DoLa contrast only when the shallow/final layers are
        differentiated enough (max JSD ≥ ``jsd_threshold``) and otherwise falls
        back to the vanilla mean-per-token log-prob pick — so DoLa can no longer
        drag closed-set MC accuracy below baseline at ≤270M.

        In PEG mode there is no layer contrast to gate, so this is equivalent to
        :meth:`select_from_candidates_checked` with ``used_dola=False`` recorded
        for a uniform return contract.
        """
        if self.mode == "dola" and self._dola is not None:
            return self._dola.select_from_candidates_gated(
                question, candidates, client, jsd_threshold=jsd_threshold
            )
        idx, meta = self.select_from_candidates_checked(question, candidates, client)
        meta.setdefault("used_dola", False)
        meta.setdefault("max_jsd", 0.0)
        meta.setdefault("fallback_reason", None)
        return idx, meta

    def mean_pmi(
        self,
        response: str,
        query: str,
        client: LLMClient,
    ) -> float:
        """Average PMI reward over ``self.n_peers`` freshly sampled peer responses.

        Under DoLa mode this returns the DoLa contrastive log-prob directly
        (no peer sample required); under PEG mode it retains the legacy
        multi-peer average.
        """
        if self.mode == "dola" and self._dola is not None:
            return float(self._dola.contrastive_logprob(response, query, client))
        if self.n_peers <= 0:
            return 0.0
        rewards = []
        for _ in range(self.n_peers):
            peer = client.generate(query, temperature=1.2).text
            rewards.append(self.compute_pmi_reward(response, peer, client))
        return float(sum(rewards) / len(rewards))

    def evaluate(
        self,
        query: str,
        generator: LLMClient,
        evaluator: LLMClient | None = None,
        peer_generator: LLMClient | None = None,
    ) -> float:
        """Run PEG evaluation.

        DoLa mode: single-model contrastive log-prob of the greedy answer.
        PEG mode:  mean PMI against ``self.n_peers`` sampled peers.

        Seams (PEG mode only):
          * ``evaluator`` — routes the PMI *scoring* (``log_prob``) to a
            distinct client.  Present in the original API.
          * ``peer_generator`` — routes the peer *generation* to a distinct
            client.  This is the seam the same-model-peer reversal needs: at
            ≤270M a peer drawn from the policy itself is correlated noise
            (documented ARC reversal).  Drawing peers from a heterogeneous
            frontier client makes the PMI a genuine cross-model signal —
            "is the answer more likely given a stronger model's peer?".
            Defaults to ``generator`` (unchanged behaviour) when omitted.
        """
        evaluator = evaluator or generator
        peer_source = peer_generator or generator
        response = generator.generate(query, temperature=0.0).text
        if self.mode == "dola" and self._dola is not None:
            return float(self._dola.contrastive_logprob(response, query, evaluator))
        peers = [
            peer_source.generate(query, temperature=1.2).text
            for _ in range(self.n_peers)
        ]
        rewards = [self.compute_pmi_reward(response, p, evaluator) for p in peers]
        return float(sum(rewards) / len(rewards)) if rewards else 0.0

    def peer_prediction_training_step(
        self,
        query: str,
        M: LLMClient,
        E: LLMClient,
    ) -> float:
        """One step of the peer-prediction training loop (PEG mode)."""
        r_m = M.generate(query).text
        r_peer = M.generate(query, temperature=1.5).text
        score = self.compute_pmi_reward(r_m, r_peer, E)
        return score - self.baseline

    def online_mirror_descent_update(
        self,
        policy_logits: list[float],
        reward_per_arm: list[float] | float,
        step_size: float = 0.01,
    ) -> list[float]:
        """Online Mirror Descent step on policy logits.

        Passing a *scalar* reward shifts every logit uniformly, which is a
        no-op under softmax — such a call raises ``ValueError`` so callers
        cannot accidentally rely on the previous silently-degenerate
        behaviour.  Provide a per-arm reward (or gradient) vector of the
        same length as ``policy_logits`` to get a meaningful update.

        Returns the updated logits.
        """
        if isinstance(reward_per_arm, (int, float)):
            raise ValueError(
                "online_mirror_descent_update requires a per-arm reward vector; "
                "a scalar reward shifts every logit uniformly and is a no-op "
                "under softmax."
            )
        if len(reward_per_arm) != len(policy_logits):
            raise ValueError(
                f"reward_per_arm length ({len(reward_per_arm)}) must match "
                f"policy_logits length ({len(policy_logits)})."
            )
        return [l + step_size * r for l, r in zip(policy_logits, reward_per_arm)]
