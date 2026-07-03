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
"""
from __future__ import annotations

import numpy as np

from veritas.core.math_utils import brier_score
from veritas.core.types import LLMClient


class AceMAD:
    """Multi-agent debate with submartingale convergence guarantee."""

    def __init__(
        self,
        agents: list[LLMClient],
        learning_rate: float = 0.1,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.agents = agents
        self.eta = learning_rate
        self.n = len(agents)
        self._rng = rng or np.random.default_rng(42)

    # ------------------------------------------------------------------
    def agent_brier_score(self, prediction: float, outcome: float) -> float:
        """Negated Brier score for one prediction (higher = better).

        S_i = -(prediction - outcome)^2
        """
        return brier_score(np.array([prediction]), np.array([outcome]))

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
        If ``true_answer`` is provided, Brier scores are computed against it;
        otherwise peer consensus is used as a proxy.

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
        """Check whether the belief sequence is a submartingale toward truth.

        Returns True when the mean error increment is negative (error decreasing).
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
            lp = agent.log_prob(query, history_context)
            # Map log-prob ∈ (-∞, 0] → belief ∈ (0, 1]
            belief = float(np.clip(np.exp(lp), 1e-6, 1 - 1e-6))
            beliefs.append(belief)
        return beliefs
