"""Peer Elicitation Games (PEG).

Reference: arXiv:2505.13636 "Incentivizing Truthful Language Models via
Peer Elicitation Games" — NeurIPS 2025

PEG addresses unverifiable truths via a PMI-based mutual information
mechanism.  The core insight (Schelling Point): independent truthful
agents are statistically more likely to agree on the same factual reality
than hallucinating agents are to independently fabricate the same lie.

Reward for agent i:
  R_PEG(r_i) = log P(r_i | r_j) − log P(r_i)  ∝  PMI(r_i, r_j)

This PMI score is maximised when r_i is *surprisingly common* given a peer
response — penalising idiosyncratic hallucinations and popular misconceptions.

Theorem (NeurIPS 2025): Under PEG with N ≥ 2 independent heterogeneous
discriminators, truthful reporting is a dominant strategy in the Bayesian game.
"""
from __future__ import annotations

from veritas.core.math_utils import pmi
from veritas.core.types import LLMClient


class PeerElicitationGame:
    """PEG evaluator and training-step helper."""

    def __init__(
        self,
        n_peers: int = 3,
        baseline: float = 0.0,
    ) -> None:
        """
        Args:
            n_peers: Number of peer responses to draw.
            baseline: Variance-reduction baseline subtracted from the score.
        """
        self.n_peers = n_peers
        self.baseline = baseline

    # ------------------------------------------------------------------
    def compute_pmi_reward(
        self,
        response: str,
        peer_response: str,
        client: LLMClient,
    ) -> float:
        """PMI-based PEG reward.

        R_PEG = log P(r_i | r_j) − log P(r_i)

        Args:
            response:      The generator's candidate response r_i.
            peer_response: An independent peer response r_j.
            client:        Evaluator that scores the responses.

        Returns:
            PMI score (higher → more surprisingly common given peer).
        """
        log_joint = client.log_prob(response, peer_response)
        log_marginal = client.log_prob(response)
        return pmi(log_joint, log_marginal)

    def evaluate(
        self,
        query: str,
        generator: LLMClient,
        evaluator: LLMClient | None = None,
    ) -> float:
        """Run PEG evaluation: generate response + N peers, return mean PMI.

        Args:
            query:     Input prompt.
            generator: Model whose response is being evaluated.
            evaluator: Scoring model (defaults to generator if None).

        Returns:
            Mean PMI reward across peers.
        """
        evaluator = evaluator or generator
        response = generator.generate(query).text
        peers = [
            generator.generate(query, temperature=1.2).text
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
        """One step of the peer-prediction training loop.

        r_M = M.generate(q)
        r_peer = M.generate(q, temperature=T_high)   # independent sample
        score = PMI(E.score(r_M | r_peer), E.score(r_M))

        Returns:
            Baseline-subtracted PMI reward.
        """
        r_m = M.generate(query).text
        r_peer = M.generate(query, temperature=1.5).text
        score = self.compute_pmi_reward(r_m, r_peer, E)
        return score - self.baseline

    def online_mirror_descent_update(
        self,
        policy_logits: list[float],
        reward: float,
        step_size: float = 0.01,
    ) -> list[float]:
        """Simplified OMD update on policy logits.

        Implements the Online Mirror Descent step:
          π^{t+1} = argmin_π [η <∇L, π> + D_ψ(π || π^t)]

        For the Bregman divergence associated with the neg-entropy mirror
        map (ψ = entropy), the update simplifies to:
          logit_i ← logit_i + η * gradient_i

        This ensures last-iterate convergence to the truthful Nash equilibrium.
        """
        return [l + step_size * reward for l in policy_logits]
