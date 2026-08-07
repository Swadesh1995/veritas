"""Abstention policy (SALU — Self-Aware LLM for Unanswerability).

Reference: arXiv:2507.16951

The policy creates a *rational*, learned abstention strategy: when the
estimated **confidence** of the model falls below the threshold τ, the
expected reward for answering is exceeded by the abstention reward, so
refusing is the utility-maximising action.

R_abstain > E_{o~π}[R_answer(o, w)]  when U_conf(q) < τ

Here ``U_conf`` is the familiarity/confidence score produced by an
uncertainty estimator (high = model is confident about the query).  The
policy accepts ANY estimator exposing either ``total_uncertainty`` or
``total_confidence`` — the SE estimator, the SEP probe, the ensemble
combiner in :mod:`veritas.layer1_pregen.detectors`, or a plain 5-sample
consistency estimator.  All are interchangeable.

The reward inequality is a *policy configuration invariant* — it depends
only on the constructor arguments — and is therefore validated once at
construction rather than on every ``decide`` call.
"""
from __future__ import annotations

from dataclasses import dataclass

from veritas.core.types import LLMClient, Response
from veritas.layer1_pregen.uncertainty import UncertaintyEstimator

ABSTAIN_TEXT = "<ABSTAIN>"


@dataclass
class AbstentionDecision:
    should_abstain: bool
    # ``UncertaintyEstimator`` returns a FAMILIARITY / CONFIDENCE score in
    # [0, 1] (high = model is confident).  The field name mirrors the
    # semantics rather than the paper's ``U_total`` symbol.
    confidence: float
    threshold: float
    reward: float


class AbstentionPolicy:
    """SALU-style abstention policy.

    Args:
        threshold: Confidence threshold τ below which the model abstains.
        abstain_reward: Constant reward for choosing to abstain (R_abstain).
        expected_answer_reward: Estimated E[R_answer] — the reward the model
            would receive if it attempted to answer.  Must be strictly less
            than ``abstain_reward``; otherwise the utility inequality that
            justifies the policy never holds and abstention would never be
            selected.  This invariant is checked once in ``__init__``.
        estimator: UncertaintyEstimator used to compute the confidence
            score.

    Raises:
        ValueError: if ``abstain_reward <= expected_answer_reward`` — the
            policy would be inert (never abstain), which is almost
            certainly a config bug.
    """

    def __init__(
        self,
        threshold: float = 0.3,
        abstain_reward: float = 0.5,
        expected_answer_reward: float = 0.3,
        estimator: UncertaintyEstimator | None = None,
    ) -> None:
        if not abstain_reward > expected_answer_reward:
            raise ValueError(
                "AbstentionPolicy requires abstain_reward > expected_answer_reward "
                f"(got abstain_reward={abstain_reward!r}, "
                f"expected_answer_reward={expected_answer_reward!r}); "
                "otherwise the utility inequality R_abstain > E[R_answer] never "
                "holds and the policy would never abstain."
            )
        self.threshold = threshold
        self.abstain_reward = abstain_reward
        self.expected_answer_reward = expected_answer_reward
        self.estimator = estimator or UncertaintyEstimator()

    def decide(self, query: str, client: LLMClient) -> AbstentionDecision:
        """Determine whether the model should abstain.

        Returns an AbstentionDecision with full diagnostic information.
        The reward-inequality guard lives in ``__init__``; here we only
        compare the confidence score against τ.

        Estimator dispatch: prefer ``total_uncertainty`` when the object
        exposes it (this is the historical spelling and the one every
        duck-typed test stub / evaluation-runner cached estimator
        implements).  Fall back to ``total_confidence`` for callers that
        only implement the newer name.  The two return the same
        *confidence* score in [0, 1] — see the module docstring for the
        method-naming history.
        """
        if hasattr(self.estimator, "total_uncertainty"):
            conf = self.estimator.total_uncertainty(query, client)
        else:
            conf = self.estimator.total_confidence(query, client)
        should_abstain = conf < self.threshold
        reward = self.abstain_reward if should_abstain else self.expected_answer_reward
        return AbstentionDecision(
            should_abstain=should_abstain,
            confidence=conf,
            threshold=self.threshold,
            reward=reward,
        )

    def should_abstain(self, query: str, client: LLMClient) -> bool:
        """Convenience wrapper."""
        return self.decide(query, client).should_abstain

    def respond(self, query: str, client: LLMClient) -> Response:
        """Generate a response, substituting ABSTAIN when policy fires.

        Reuses the confidence score from ``decide`` so the estimator's
        (potentially expensive) sampling loop runs only once per call.
        """
        decision = self.decide(query, client)
        if decision.should_abstain:
            return Response(
                text=ABSTAIN_TEXT,
                logprob=0.0,
                metadata={"reason": "below_knowledge_boundary", "confidence": decision.confidence},
            )
        return client.generate(query)
