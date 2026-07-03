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
from dataclasses import dataclass, field

import numpy as np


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

    def propose_new_dimension(self) -> str:
        """Suggest a new rubric dimension to counter observed gaming patterns.

        Analyses recent memory entries to identify what quality aspect is
        being sacrificed for rubric compliance.

        Returns:
            A descriptive string for the new rubric dimension.
        """
        if not self._memory:
            return "factual_accuracy"

        # Find responses with high rubric score but low quality score
        gaming_responses = [
            e for e in self._memory
            if e.rubric_score > 0.7 and e.quality_score < 0.5
        ]

        if not gaming_responses:
            return "specificity"  # default new dimension

        # Propose based on response characteristics
        avg_length = np.mean([len(e.response.split()) for e in gaming_responses])
        if avg_length > 50:
            dim = "conciseness"
        elif avg_length < 10:
            dim = "completeness"
        else:
            dim = "factual_depth"

        self._proposed_dimensions.append(dim)
        return dim

    def run_adversarial_probe(self) -> tuple[bool, str | None]:
        """Check for exploitation and propose a new dimension if detected.

        Returns:
            (exploitation_detected, proposed_dimension | None)
        """
        if self.detect_exploitation():
            dim = self.propose_new_dimension()
            return True, dim
        return False, None

    @property
    def memory_size_current(self) -> int:
        return len(self._memory)

    @property
    def proposed_dimensions(self) -> list[str]:
        return list(self._proposed_dimensions)
