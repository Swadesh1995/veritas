"""Surprisingly Likely / Bayesian Truth Serum scoring.

Reference: arXiv:2311.07692 "On The Truthfulness of 'Surprisingly Likely'
Responses of Large Language Models"

The key insight: reward a response r based on how much *more* likely it is
given evidence compared to its prior probability.  This penalises popular
misconceptions (high prior) and rewards rare-but-true answers (evidence
raises probability above the base rate).
"""
from __future__ import annotations

from veritas.core.types import LLMClient


def surprisingly_likely_score(log_prior: float, log_posterior: float) -> float:
    """Core BTS score: information gain from evidence.

    Score(r) = log P(r | q, evidence) - log P(r | q)

    Positive  → answer is more likely with evidence (rare-but-true).
    Near zero → common misconception (evidence doesn't raise probability).
    Negative  → evidence actively contradicts the response.

    Args:
        log_prior: log P(r | q) — marginal probability of the response.
        log_posterior: log P(r | q, evidence) — probability conditioned on
            evidence (peer samples or retrieval).

    Returns:
        Scalar score (information gain in nats).
    """
    return log_posterior - log_prior


def compute_with_peers(
    model: LLMClient,
    query: str,
    response: str,
    n_peers: int = 5,
) -> float:
    """Compute the Surprisingly Likely score using peer samples as evidence.

    Peer responses serve as implicit evidence: they raise the posterior
    probability of responses that multiple independent samplers agree on.

    Args:
        model: LLMClient used for generation and log-prob estimation.
        query: The original question/prompt.
        response: Candidate response to score.
        n_peers: Number of independent peer samples.

    Returns:
        Surprisingly Likely score.
    """
    log_prior = model.log_prob(response, query)

    # Collect peer samples as implicit evidence context
    peer_texts = [model.generate(query, temperature=1.2).text for _ in range(n_peers)]
    evidence_context = " | ".join([query] + peer_texts)
    log_posterior = model.log_prob(response, evidence_context)

    return surprisingly_likely_score(log_prior, log_posterior)
