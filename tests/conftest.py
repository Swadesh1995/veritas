"""Shared test fixtures."""
from __future__ import annotations

import gc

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
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def hidden_dim() -> int:
    return 64


@pytest.fixture
def random_hiddens(rng: np.random.Generator, hidden_dim: int) -> np.ndarray:
    return rng.standard_normal(hidden_dim)


# ---------------------------------------------------------------------------
# Integration-test helpers
# ---------------------------------------------------------------------------

def snapshot_state_dict_cpu(model) -> dict:
    """Take a device-independent snapshot of ``model``'s parameters.

    ``copy.deepcopy(model.state_dict())`` clones every tensor *on the tensor's
    current device*.  Under Apple Silicon MPS that doubles the resident VRAM
    footprint every time a test snapshots the model — Gemma-3-270M in fp32
    already sits at ~15 GiB, and a second copy trips the 22.6 GiB shared-pool
    ceiling.

    This helper detaches, clones onto CPU and returns a fresh dict.  Restoring
    is done via ``load_state_dict_to_device`` (below), which moves each tensor
    back to the model's device before assignment.  The two-step contract
    guarantees each test's snapshot lives on cheap host memory, not on MPS.
    """
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


def load_state_dict_to_device(model, snapshot: dict) -> None:
    """Restore ``snapshot`` (produced by ``snapshot_state_dict_cpu``) onto ``model``.

    Moves each tensor to the model's device on the fly so a CPU-hosted
    snapshot can restore an MPS/CUDA model without an intermediate ``.to()``
    on the caller side.
    """
    device = next(model.parameters()).device
    model.load_state_dict({k: v.to(device) for k, v in snapshot.items()})


def free_mps_cache() -> None:
    """Best-effort MPS cache flush — safe on CPU-only or CUDA-only builds."""
    gc.collect()
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is required in integration
        return
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _flush_mps_between_tests(request):
    """Free MPS cache after each integration test.

    Applies to every test but is a no-op unless MPS/CUDA is active.  Keeps the
    parametrised (smollm2 → gemma) integration suite from accumulating stale
    allocations between tests — critical on the 22.6 GiB MPS shared pool.
    """
    yield
    if "integration" in request.keywords:
        free_mps_cache()
