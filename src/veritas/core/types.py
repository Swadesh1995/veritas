"""Core types and protocols for VERITAS."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

import numpy as np


class HallucinationType(Enum):
    FACTUAL = 1
    LOGICAL = 2
    ATTRIBUTION = 3
    MECHANISTIC = 4


@dataclass
class Response:
    """Structured LLM response.

    ``metadata`` is an open dict used by pipeline stages to attach
    supplementary structured facts about the response.  It is intentionally
    typed as ``dict`` rather than a typed subclass so downstream code can
    coexist with plain ``client.generate()`` outputs without adapters.

    Well-known keys (populated by their respective producers; readers should
    treat every key as optional):

      * ``"reason"``       — ``str``: mechanism responsible for the response
        shape.  Currently only set by
        :class:`veritas.layer1_pregen.abstention.AbstentionPolicy.respond`,
        which uses ``"below_knowledge_boundary"`` on the abstain branch.
      * ``"confidence"``   — ``float`` in [0, 1]: model familiarity /
        confidence estimate available at generation time.  Also populated by
        the abstention policy alongside ``"reason"``.

    Adding a new writer: pick a lowercase snake_case key, document it above,
    and populate the field unconditionally (never conditionally on a flag) so
    readers can safely rely on ``if key in response.metadata``.
    """

    text: str
    logprob: float = 0.0
    hidden_states: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class HallucinationReport:
    """Summary report for a detected hallucination.

    Note: span information belongs on
    :class:`veritas.layer3_postgen.hart.AttributionResult` (which carries
    inclusive indices into a caller-supplied ``list[str]`` — word- or
    subword-level depending on the caller).  ``HallucinationReport`` here
    stays span-free to avoid two parallel span types with divergent units.

    Framework surface: this dataclass is a canonical VERITAS output type
    defined by the framework paper.  Within this repository it is currently
    only constructed by unit tests — no in-tree runtime module returns it
    (the pipeline emits :class:`AttributionResult` / ``PipelineResult``
    instead).  It is intentionally kept as part of the public API so
    downstream consumers building on VERITAS can produce it from their own
    detection stacks; do not remove it just because in-repo callers are
    absent.
    """

    hallucination_type: HallucinationType
    score: float
    mechanism: str | None = None
    evidence: list[str] = field(default_factory=list)


@runtime_checkable
class LLMClient(Protocol):
    def generate(self, prompt: str, temperature: float = 1.0) -> Response: ...
    def log_prob(self, text: str, context: str | None = None) -> float: ...
    def get_hidden_states(self, text: str) -> np.ndarray: ...
    # Extended methods for real transformer access (optional in Protocol;
    # concrete implementations provide them, mocks may raise NotImplementedError).
    def get_layer_hidden_states(self, text: str, layers: list[int]) -> dict[int, np.ndarray]: ...
    def get_attention_weights(self, text: str) -> np.ndarray: ...
    def get_token_log_probs(self, text: str, context: str) -> np.ndarray: ...
    def generate_with_kv_override(self, prompt: str, kv_override: dict) -> Response: ...
