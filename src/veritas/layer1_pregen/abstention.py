"""Abstention policy (SALU — Self-Aware LLM for Unanswerability).

Reference: arXiv:2507.16951

The policy creates a *rational*, learned abstention strategy: when the
estimated uncertainty of the model falls below the threshold τ, the
expected reward for answering is exceeded by the abstention reward, so
refusing is the utility-maximising action.

R_abstain > E_{o~π}[R_answer(o, w)]  when U_total(q) < τ
"""
from __future__ import annotations

from dataclasses import dataclass

from veritas.core.types import LLMClient, Response
from veritas.layer1_pregen.uncertainty import UncertaintyEstimator

ABSTAIN_TEXT = "<ABSTAIN>"


@dataclass
class AbstentionDecision:
    should_abstain: bool
    uncertainty: float
    threshold: float
    reward: float


class AbstentionPolicy:
    """SALU-style abstention policy.

    Args:
        threshold: Uncertainty threshold τ below which the model abstains.
        abstain_reward: Constant reward for choosing to abstain (R_abstain).
        expected_answer_reward: Estimated E[R_answer] — the reward the model
            would receive if it attempted to answer.  When abstain_reward
            exceeds this value AND uncertainty is below the threshold the
            model abstains.
        estimator: UncertaintyEstimator used to compute U_total.
    """

    def __init__(
        self,
        threshold: float = 0.3,
        abstain_reward: float = 0.5,
        expected_answer_reward: float = 0.3,
        estimator: UncertaintyEstimator | None = None,
    ) -> None:
        self.threshold = threshold
        self.abstain_reward = abstain_reward
        self.expected_answer_reward = expected_answer_reward
        self.estimator = estimator or UncertaintyEstimator()

    def decide(self, query: str, client: LLMClient) -> AbstentionDecision:
        """Determine whether the model should abstain.

        Returns an AbstentionDecision with full diagnostic information.
        """
        u = self.estimator.total_uncertainty(query, client)
        should_abstain = u < self.threshold and self.abstain_reward > self.expected_answer_reward
        reward = self.abstain_reward if should_abstain else self.expected_answer_reward
        return AbstentionDecision(
            should_abstain=should_abstain,
            uncertainty=u,
            threshold=self.threshold,
            reward=reward,
        )

    def should_abstain(self, query: str, client: LLMClient) -> bool:
        """Convenience wrapper."""
        return self.decide(query, client).should_abstain

    def respond(self, query: str, client: LLMClient) -> Response:
        """Generate a response, substituting ABSTAIN when policy fires."""
        decision = self.decide(query, client)
        if decision.should_abstain:
            return Response(
                text=ABSTAIN_TEXT,
                logprob=0.0,
                metadata={"reason": "below_knowledge_boundary", "uncertainty": decision.uncertainty},
            )
        return client.generate(query)
