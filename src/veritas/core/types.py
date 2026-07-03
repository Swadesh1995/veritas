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
    MULTIMODAL = 4
    MECHANISTIC = 5


@dataclass
class Response:
    text: str
    logprob: float = 0.0
    hidden_states: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class HallucinationReport:
    hallucination_type: HallucinationType
    score: float
    span: tuple[int, int] | None = None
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
