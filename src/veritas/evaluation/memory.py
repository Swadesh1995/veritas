"""Memory-hygiene utilities for test/benchmark isolation.

Deep-research doctrine (§5 of the improvement strategy):

  * DEPENDENT phases (SFT → GRPO/DRO → SibylSense/RAIT) share weights and
    optimizer state.  DO NOT flush between them — you'd lose the trained
    checkpoint and re-load ~30s of MPS weights.
  * INDEPENDENT phases (FLaG detection, HART attribution, PEG/DoLa
    scoring, L1 abstention, ART/SinkTrack) touch the model READ-ONLY.
    Flushing between them keeps the MPS shared pool below its 22.6 GiB
    ceiling without any correctness cost — the model itself stays loaded.

The module exposes two entry points:

  * ``flush_between_tests(client=None)``   — hard flush; safe between any
    two independent tests.  Optionally drops the client reference for the
    caller (only useful when switching MODELS, not tests on the same
    model).

  * ``preserve_state_across(*deps)``       — context manager that installs
    a guard forbidding accidental flushes inside a dependent block.  A
    concurrent ``flush_between_tests`` call inside the block raises
    ``RuntimeError`` with the dependency name for diagnostics.

Anti-patterns explicitly forbidden by this module:

  * ``torch.cuda.empty_cache()`` alone doesn't free memory — it only
    releases the allocator's free list.  Must be preceded by
    ``del <obj>; gc.collect()``.  ``flush_between_tests`` does both.
  * Never flush inside a training loop between optimizer steps — the
    optimizer state is the checkpoint.
  * Never flush between dependent eval phases that share hidden states
    (e.g. "score with DoLa, then FLaG on the same hidden states") —
    recomputing costs more than the flush saves.
"""
from __future__ import annotations

import gc
import threading
from contextlib import contextmanager
from typing import Iterator


# Thread-local guard state.  A non-empty stack means we're inside at least
# one ``preserve_state_across`` block, and ``flush_between_tests`` must
# error out rather than silently mutate device state.
_local = threading.local()


def _guard_stack() -> list[tuple[str, ...]]:
    stack = getattr(_local, "guard_stack", None)
    if stack is None:
        stack = []
        _local.guard_stack = stack
    return stack


def flush_between_tests(client=None) -> None:  # noqa: ARG001 (kept for API compat; see docstring)
    """Full inter-test memory flush.

    Call BETWEEN independent tests only; NEVER between dependent training
    or evaluation phases.  If a ``preserve_state_across`` context is
    active, this raises ``RuntimeError`` naming the guarded dependency.

    Args:
        client: Accepted for backward-compatible call sites.  NOTE: this
                function cannot free the caller's model — ``del`` on a
                parameter only drops the local binding while the caller still
                holds the real reference.  To actually release a model when
                SWITCHING MODELS, the CALLER must drop its own reference
                (e.g. ``del client``) before calling this, then let the
                ``gc.collect()`` + ``empty_cache()`` here reclaim the freed
                allocations.  For same-model tests, don't pass a client — keep
                it and only reclaim transient tensors.
    """
    stack = _guard_stack()
    if stack:
        deps = stack[-1]
        raise RuntimeError(
            "flush_between_tests() called inside preserve_state_across("
            f"{', '.join(repr(d) for d in deps)}) — refusing to invalidate "
            "the shared training/eval state.  Move the flush outside the "
            "dependent block, or drop the guard if the flush is intended."
        )

    # Intentionally do NOT ``del client`` here: it would only drop this
    # function's local binding, not the caller's, so it created a false
    # impression of freeing the model.  Reclaiming freed allocations is the
    # gc + empty_cache below; freeing the model itself is the caller's job.
    gc.collect()

    try:
        import torch  # local import: torch is optional in mock-only unit tests
    except ImportError:  # pragma: no cover - torch is a hard dep in prod
        return

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        # ``synchronize`` forces the MPS command-buffer drain; without it,
        # queued kernels can hold on to allocations well past ``empty_cache``.
        # Wrap in try/except: ``torch.mps.synchronize`` is available from
        # torch 2.3+ but the getter is `torch.mps.synchronize()` on some
        # builds and absent on older ones.
        try:
            torch.mps.synchronize()
        except (AttributeError, RuntimeError):  # pragma: no cover - defensive
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except (AttributeError, RuntimeError):  # pragma: no cover - defensive
            pass


@contextmanager
def preserve_state_across(*deps: str) -> Iterator[None]:
    """Guard a dependent block against accidental memory flushes.

    Example::

        with preserve_state_across("sft", "dro"):
            sft_result = run_sft_training(client, ...)
            dro_result = run_dro_training(client, ...)   # same optimizer state
        # flush is safe again here

    Any ``flush_between_tests()`` call inside the ``with`` block raises
    ``RuntimeError`` with the dependency chain name.  Nested blocks stack
    (innermost dep chain wins in the error message).
    """
    if not deps:
        raise ValueError("preserve_state_across requires at least one dep name")
    stack = _guard_stack()
    stack.append(tuple(deps))
    try:
        yield
    finally:
        stack.pop()


def is_dependent_block_active() -> bool:
    """Return True iff at least one ``preserve_state_across`` is active.

    Callers can use this to skip mid-run housekeeping that would otherwise
    trip the guard — e.g. a benchmark harness that opts into a lighter
    ``gc.collect()`` when inside a dependent block.
    """
    return bool(_guard_stack())
