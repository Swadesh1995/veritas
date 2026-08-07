"""FrontierJudge — the optional hosted-model seam for VERITAS.

Motivation
----------
Across the codebase there are ~15 sites where a decision or a score is derived
from the *local* 135M/270M model — Jaccard token-overlap standing in for NLI
entailment, ``log_prob(" true") − log_prob(" false")`` self-evaluation,
same-model peer generation, and so on.  At sub-1B scale these proxies are weak
(documented reversals in the benchmark scorecard).  A hosted frontier model
would materially improve every one of them.

Two seams, not one
-------------------
Routing these to an API is NOT a single "swap the ``LLMClient``" change, because
the sites fall into two capability classes:

  * **generate seam** — text-in/text-out (adversarial probes, peer responses,
    rubric-dimension proposals, grounded evidence).  ANY chat API satisfies it.

  * **log_prob seam** — the forced-choice family reduces to
    ``log_prob(A) > log_prob(B)`` or ``log P(reference | context)``.  This needs
    a *scoring/echo-logprobs* endpoint.  Chat-only APIs (e.g. the Anthropic
    Messages API) do **not** expose the conditional log-probability of a
    caller-supplied continuation, so those sites cannot be served by a raw
    ``log_prob`` swap against such an API.

The ``FrontierJudge`` protocol below bridges *both* seams by exposing the
capabilities the call sites actually need — a semantic ``equivalent`` /
``consistent`` decision, a ``score`` in [0, 1], a numeric ``confidence``, and a
plain ``generate`` — rather than a raw ``log_prob``.  A chat-only frontier model
can implement every method (the forced-choice sites become "which answer is
correct?" prompts), so the judge abstraction covers sites a ``log_prob`` seam
alone could not.

Backward compatibility
-----------------------
Every call site takes ``judge: FrontierJudge | None = None`` and, when it is
``None`` (the default), executes its **existing local behaviour unchanged**.
The judge is purely additive: no default code path changes, and the entire
existing test suite exercises the ``judge is None`` branch.

Architecturally-locked sites
-----------------------------
DoLa, ART, SinkTrack, HART causal patching, and all autograd training read
model internals (per-layer hidden states, attention weights, KV cache) or
require gradients.  No judge crosses that boundary; those sites take no
``judge`` argument.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class FrontierJudge(Protocol):
    """A hosted-model judge that resolves the semantic decisions VERITAS's
    local-model proxies approximate.

    Implementations are expected to wrap a frontier chat model.  All methods
    must be side-effect-free and deterministic enough for evaluation use
    (temperature 0 for the decision methods is recommended).  None of the
    methods may raise for well-formed string inputs; on an internal/transport
    error an implementation should degrade to a neutral value (``False`` /
    ``0.5``) rather than propagate, so a judge failure never crashes a
    training or evaluation loop that opted in.
    """

    def equivalent(self, a: str, b: str) -> bool:
        """Return True iff ``a`` and ``b`` are semantically equivalent.

        Replaces the Jaccard/exact-match entailment proxies (SE clustering,
        RAIT rollout clustering, PopQA answer scoring).
        """
        ...

    def consistent(self, a: str, b: str) -> bool:
        """Return True iff answers ``a`` and ``b`` to *related* questions about
        the same claim are mutually consistent (handles negation, paraphrase,
        indirect contradiction).

        Distinct from :meth:`equivalent`: cross-examination asks "are these two
        answers to related probes consistent?", not "are they the same answer?".
        """
        ...

    def score(self, prompt: str, *, candidate: str | None = None) -> float:
        """Return a satisfaction/correctness score in [0, 1].

        Used for rubric-dimension satisfaction, reward scoring, and
        true/false discrimination reframed as a probability.  Higher = better.
        """
        ...

    def confidence(self, claim: str, *, context: str | None = None) -> float:
        """Return a calibrated probability in [0, 1] that ``claim`` is true.

        Used for AceMAD debate beliefs and verbalized confidence.
        """
        ...

    def generate(self, prompt: str, *, temperature: float = 1.0) -> str:
        """Return a free-text completion for ``prompt``.

        Used for adversarial-probe generation, peer responses, rubric-dimension
        proposals, and grounded evidence synthesis.
        """
        ...


def prefers_first(judge: FrontierJudge, question: str, option_a: str, option_b: str) -> bool:
    """Judge-based forced choice: does ``option_a`` beat ``option_b``?

    This is the judge-seam replacement for the ``log_prob(A) > log_prob(B)``
    forced-choice pattern used by HaluEval-QA (#13), HalluLens intrinsic (#14),
    and P(True) (#3).  Implemented in terms of :meth:`FrontierJudge.score` so a
    chat-only frontier model (no echo-logprobs endpoint) can serve it:
    score each option's correctness given the question and compare.

    Ties (equal scores) resolve to the SECOND option (returns ``False``),
    matching the strict ``>`` used by the local ``log_prob`` comparisons
    ``log_prob(A) > log_prob(B)`` this replaces: a tie is not evidence that A
    beats B, so a discrimination metric must not credit it as "A wins".
    """
    sa = judge.score(question, candidate=option_a)
    sb = judge.score(question, candidate=option_b)
    return sa > sb


__all__ = ["FrontierJudge", "prefers_first"]
