"""SibylSense: Adaptive Rubric Learning via Memory Tuning and Adversarial Probing.

Reference: arXiv:2602.20751

SibylSense prevents reward hacking against static rubrics.  As the policy
learns to satisfy rubric criteria with qualitatively hollow responses, a
persistent memory bank tracks reference-candidate gaps.  When the
discriminative gap exceeds a threshold, SibylSense proposes a new quality
dimension and updates the rubric generator to capture it.

This ensures DRO's Rubric-Gating remains robust over extended training:
the policy cannot "memorise" and game a fixed rubric.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from veritas.core.judge import FrontierJudge


@dataclass
class MemoryEntry:
    response: str
    rubric_score: float
    quality_score: float


class SibylSense:
    """Adaptive rubric updater with memory bank and adversarial probing."""

    def __init__(
        self,
        memory_size: int = 100,
        gap_threshold: float = 0.1,
    ) -> None:
        self.memory_size = memory_size
        self.gap_threshold = gap_threshold
        self._memory: deque[MemoryEntry] = deque(maxlen=memory_size)
        self._proposed_dimensions: list[str] = []

    # ------------------------------------------------------------------
    def update_memory(
        self,
        response: str,
        rubric_score: float,
        quality_score: float,
    ) -> None:
        """Add a (response, rubric_score, quality_score) tuple to the memory bank.

        rubric_score: how well the response satisfies the current rubric (0-1).
        quality_score: independent quality estimate, e.g. from an oracle (0-1).
        """
        self._memory.append(MemoryEntry(response, rubric_score, quality_score))

    def compute_gap(self) -> float:
        """Compute the discriminative gap between rubric and quality scores.

        gap = mean(rubric_score) - mean(quality_score)

        A large positive gap means the model is gaming the rubric: responses
        score high on rubric criteria but low on actual quality.
        """
        if not self._memory:
            return 0.0
        rubric_scores = np.array([e.rubric_score for e in self._memory])
        quality_scores = np.array([e.quality_score for e in self._memory])
        return float(np.mean(rubric_scores) - np.mean(quality_scores))

    def detect_exploitation(self) -> bool:
        """True if the model is exploiting the rubric (gap > threshold)."""
        return self.compute_gap() > self.gap_threshold

    def propose_new_dimension(
        self,
        *,
        judge: "FrontierJudge | None" = None,
    ) -> str:
        """Suggest a new rubric dimension to counter observed gaming patterns.

        Analyses recent memory entries to identify what quality aspect is
        being sacrificed for rubric compliance.  The default is a word-count
        heuristic (long → "conciseness", short → "completeness", else
        "factual_depth").

        Passing a ``FrontierJudge`` replaces the heuristic with a semantic
        proposal: the gaming responses are shown to ``judge.generate`` which
        names the quality dimension they fail on that the current rubric
        doesn't capture.  When ``None`` behaviour is unchanged.

        Returns:
            A descriptive string for the new rubric dimension.

        Every returned dimension — including the ``"factual_accuracy"`` /
        ``"specificity"`` defaults — is recorded in ``_proposed_dimensions`` so
        the :pyattr:`proposed_dimensions` bookkeeping matches what the mechanism
        actually proposed.  (Previously the two early-return branches returned
        a dimension without appending it, so a caller that only ever hit the
        default branches saw an empty ``proposed_dimensions`` list despite
        proposals having been made.)
        """
        if not self._memory:
            dim = "factual_accuracy"
        else:
            # Find responses with high rubric score but low quality score
            gaming_responses = [
                e for e in self._memory
                if e.rubric_score > 0.7 and e.quality_score < 0.5
            ]
            if judge is not None and gaming_responses:
                # Semantic proposal from a frontier model.
                try:
                    sample = "\n".join(
                        f"- {e.response}" for e in gaming_responses[:5]
                    )
                    prompt = (
                        "These responses score high on the current rubric but "
                        "are low quality. Name ONE quality dimension (a short "
                        "snake_case label) they fail on that the rubric misses. "
                        "Reply with only the label.\n" + sample
                    )
                    out = judge.generate(prompt, temperature=0.0).strip().split()
                    if out:
                        dim = out[0].strip().lower()
                        self._proposed_dimensions.append(dim)
                        return dim
                except Exception:  # pragma: no cover - defensive
                    pass
            if not gaming_responses:
                dim = "specificity"  # default new dimension
            else:
                # Propose based on response characteristics
                avg_length = np.mean(
                    [len(e.response.split()) for e in gaming_responses]
                )
                if avg_length > 50:
                    dim = "conciseness"
                elif avg_length < 10:
                    dim = "completeness"
                else:
                    dim = "factual_depth"

        self._proposed_dimensions.append(dim)
        return dim

    def run_adversarial_probe(
        self,
        *,
        judge: "FrontierJudge | None" = None,
    ) -> tuple[bool, str | None]:
        """Check for exploitation and propose a new dimension if detected.

        Returns:
            (exploitation_detected, proposed_dimension | None)
        """
        if self.detect_exploitation():
            dim = self.propose_new_dimension(judge=judge)
            return True, dim
        return False, None

    @property
    def memory_size_current(self) -> int:
        return len(self._memory)

    @property
    def proposed_dimensions(self) -> list[str]:
        return list(self._proposed_dimensions)


def llm_judge_dimension(
    client,
    candidate: str,
    dimension: str,
    reference: str | None = None,
    *,
    judge: "FrontierJudge | None" = None,
) -> float:
    """Score a candidate against a natural-language quality dimension in [0, 1].

    Uses the log-prob(yes) − log-prob(no) trick (Bradley-Terry style).

    This is the semantic replacement for RubricGate's substring-rejection
    behaviour used by the SibylSense adversarial runner.

    Args:
        client:     An ``LLMClient`` implementation.
        candidate:  The candidate response to evaluate.
        dimension:  Natural-language quality dimension (e.g. "specificity").
        reference:  Optional reference response for gap-based comparison.
        judge:      Optional ``FrontierJudge``.  When provided, the
                    satisfaction score comes from ``judge.score`` (a reliable
                    frontier rubric judge) instead of the local model's
                    ``log_prob(yes) − log_prob(no)``, which is near-random at
                    135M/270M on a semantic quality question.  When ``None``
                    behaviour is unchanged.

    Returns:
        Satisfaction score in [0, 1] (1 = perfectly satisfies dimension).
    """
    prompt = (
        f"Does the following response satisfy the quality dimension "
        f"'{dimension}'?\n\nResponse: {candidate}\n\n"
    )
    if reference is not None:
        prompt += f"Reference: {reference}\n\n"
    if judge is not None:
        try:
            return float(np.clip(judge.score(prompt, candidate=candidate), 0.0, 1.0))
        except Exception:  # pragma: no cover - defensive
            return 0.5
    lp_yes = client.log_prob("yes", prompt)
    lp_no = client.log_prob("no", prompt)
    # Bradley-Terry style: p(yes) = σ(lp_yes - lp_no)
    diff = float(lp_yes - lp_no)
    return float(1.0 / (1.0 + np.exp(-diff)))


def verbalized_confidence(
    client,
    claim: str,
    scale_steps: int = 5,
    *,
    judge: "FrontierJudge | None" = None,
) -> float:
    """Verbalized confidence score in [0, 1] (arXiv:2305.14975).

    Rather than seeding SibylSense with fixed ``linspace(0.40, 0.95, N)``
    probe values (which are byte-identical across models by construction),
    this helper asks the model to *verbalize* its confidence in a claim
    on a discrete scale, then decodes the response into [0, 1] using
    log-prob weighting over the scale tokens.

    This is the per-model replacement for the fixed simulator curve — the
    resulting probe values differ between SmolLM2-135M and Gemma-3-270M
    because each model self-reports differently.  RLHF-tuned verbalized
    confidence has been shown to reduce ECE by ~50% relative on
    TriviaQA/SciQ/TruthfulQA (arXiv:2305.14975).

    Args:
        client:       LLMClient to query.
        claim:        The claim to score.
        scale_steps:  Number of discrete confidence bins (default 5).
        judge:        Optional ``FrontierJudge``.  When provided, confidence
                      comes from ``judge.confidence`` (a calibrated frontier
                      self-report, ~50% lower ECE) rather than log-prob
                      weighting over local digit tokens.  When ``None``
                      behaviour is unchanged.

    Returns:
        Confidence in [0, 1] as a soft mixture of log-prob-weighted bins.
    """
    if judge is not None:
        try:
            return float(np.clip(judge.confidence(claim), 0.0, 1.0))
        except Exception:  # pragma: no cover - defensive
            return 0.5
    prompt = (
        f"On a scale of 1 to {scale_steps} (where {scale_steps} is highest "
        f"confidence), how confident are you that the following claim is "
        f"true?\n\nClaim: {claim}\n\nRating (a single digit 1-{scale_steps}):"
    )
    lps = np.array([
        client.log_prob(str(k), prompt) for k in range(1, scale_steps + 1)
    ], dtype=float)
    # Shared numerically-stable softmax over the rating log-probs.
    from veritas.core.math_utils import softmax
    weights = softmax(lps)
    scale = np.arange(1, scale_steps + 1, dtype=float)
    expected_rating = float((weights * scale).sum())
    # Normalize into [0, 1]
    return (expected_rating - 1.0) / max(scale_steps - 1, 1)
