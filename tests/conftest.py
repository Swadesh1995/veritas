"""Shared test fixtures."""
from __future__ import annotations

import numpy as np
import pytest

from veritas.core.llm_client import MockLLMClient, TruthfulMockClient


@pytest.fixture
def mock_client() -> MockLLMClient:
    return MockLLMClient(seed=42)


@pytest.fixture
def truthful_client() -> TruthfulMockClient:
    return TruthfulMockClient(seed=0)


@pytest.fixture
def hallucinating_client() -> MockLLMClient:
    return MockLLMClient(hallucination_rate=0.8, seed=1)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def hidden_dim() -> int:
    return 64


@pytest.fixture
def random_hiddens(rng: np.random.Generator, hidden_dim: int) -> np.ndarray:
    return rng.standard_normal(hidden_dim)


@pytest.fixture
def random_hidden_seq(rng: np.random.Generator, hidden_dim: int) -> np.ndarray:
    """Shape (10, hidden_dim) sequence of hidden states."""
    return rng.standard_normal((10, hidden_dim))
