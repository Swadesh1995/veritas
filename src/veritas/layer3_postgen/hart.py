"""HART: Data-Driven Hallucination Attribution and Evidence-Based Tracing.

Reference: arXiv:2603.05828

HART provides interpretable, token-level attribution of detected
hallucinations through a four-stage pipeline:

  1. Span Localization  — isolate the exact phrase containing the hallucination.
  2. Mechanism Attribution — determine if the error stems from attention drift,
                             training data artifacts, or logical collapse.
  3. Evidence Retrieval  — fetch counterfactual evidence for the localised span.
  4. Causal Tracing      — map the error back to specific network layers /
                           neuron activations.

HART Recall@1 = 0.8024 (arXiv:2603.05828).

Penalty formula:
  Penalty(t) = -λ_m · 1[t ∈ [s, e]] · CausalScore(t, m)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


MECHANISM_LABELS = ("attention_drift", "training_artifact", "logical_collapse")

_DEFAULT_LAMBDA: dict[str, float] = {
    "attention_drift": 0.6,
    "training_artifact": 0.8,
    "logical_collapse": 1.0,
}


@dataclass
class AttributionResult:
    span: tuple[int, int]          # [start, end] inclusive token indices
    mechanism: str                  # one of MECHANISM_LABELS
    causal_score: float             # ∈ [0, 1]
    evidence: list[str] = field(default_factory=list)


class HART:
    """Four-stage hallucination attribution pipeline."""

    def __init__(self, lambda_weights: dict[str, float] | None = None) -> None:
        self.lambda_weights = lambda_weights or dict(_DEFAULT_LAMBDA)

    # ------------------------------------------------------------------
    # Stage 1
    def localize_span(
        self,
        tokens: list[str],
        hallucination_scores: np.ndarray,
    ) -> tuple[int, int]:
        """Identify the contiguous span with the highest total hallucination score.

        Uses Kadane's maximum-subarray algorithm (O(n)).

        Args:
            tokens:               List of token strings.
            hallucination_scores: Per-token scores, shape (N,), higher = more
                                  likely to be hallucinated.

        Returns:
            (start, end) indices of the most suspicious span (inclusive).
        """
        n = len(tokens)
        if n == 0:
            return (0, 0)

        best_score = float("-inf")
        best_start = best_end = 0
        current_score = 0.0
        current_start = 0

        for i in range(n):
            current_score += hallucination_scores[i]
            if current_score > best_score:
                best_score = current_score
                best_start = current_start
                best_end = i
            if current_score < 0:
                current_score = 0.0
                current_start = i + 1

        return (best_start, best_end)

    # ------------------------------------------------------------------
    # Stage 2
    def attribute_mechanism(
        self,
        hidden_states: np.ndarray,
        span: tuple[int, int],
    ) -> str:
        """Classify the hallucination mechanism for the identified span.

        Uses layer-wise hidden-state statistics as a proxy:
        - Low variance across layers → attention drift
        - High kurtosis (heavy tails) → training artifact
        - Otherwise → logical collapse

        In a real deployment this would use patching experiments or
        circuit-level analysis.
        """
        span_hiddens = hidden_states[span[0] : span[1] + 1] if hidden_states.ndim == 2 else hidden_states
        if span_hiddens.ndim == 1:
            span_hiddens = span_hiddens[np.newaxis, :]

        variance = float(np.var(span_hiddens))
        # scipy kurtosis equivalent via fourth-moment / std^4
        std = float(np.std(span_hiddens))
        if std < 1e-9:
            kurtosis = 0.0
        else:
            kurtosis = float(np.mean(((span_hiddens - span_hiddens.mean()) / std) ** 4) - 3.0)

        if variance < 0.1:
            return "attention_drift"
        if kurtosis > 1.0:
            return "training_artifact"
        return "logical_collapse"

    # ------------------------------------------------------------------
    # Stage 3
    def retrieve_evidence(
        self,
        tokens: list[str],
        span: tuple[int, int],
    ) -> list[str]:
        """Retrieve counterfactual evidence strings for the span.

        In production this would query a knowledge base.  Here we return
        a templated evidence array based on the span text.
        """
        span_text = " ".join(tokens[span[0] : span[1] + 1])
        return [
            f"Fact-check: '{span_text}' does not match known records.",
            f"Alternative: consider verifying '{span_text}' against a KB.",
        ]

    # ------------------------------------------------------------------
    # Stage 4
    def causal_trace(
        self,
        hidden_states: np.ndarray,
        span: tuple[int, int],
        mechanism: str,
    ) -> float:
        """Compute causal attribution strength for the identified span.

        Standalone (no model): uses the mean-direction cosine similarity proxy.
        With a model client, use ``causal_trace_with_patching`` instead.

        Returns CausalScore ∈ [0, 1].
        """
        span_h = hidden_states[span[0] : span[1] + 1] if hidden_states.ndim == 2 else hidden_states
        if span_h.ndim == 1:
            span_h = span_h[np.newaxis, :]

        mean_h = span_h.mean(axis=0)
        # Mechanism direction: mean difference between span and non-span states
        if hidden_states.ndim == 2 and hidden_states.shape[0] > span[1] + 1:
            non_span_mask = np.ones(hidden_states.shape[0], dtype=bool)
            non_span_mask[span[0] : span[1] + 1] = False
            non_span_mean = hidden_states[non_span_mask].mean(axis=0)
            direction = mean_h - non_span_mean
        else:
            seed = sum(ord(c) for c in mechanism)
            direction = np.random.default_rng(seed).standard_normal(mean_h.shape)

        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            return 0.0
        direction = direction / norm
        cos_sim = float(np.dot(mean_h, direction) / (np.linalg.norm(mean_h) + 1e-9))
        return float(np.clip(abs(cos_sim), 0.0, 1.0))

    def causal_trace_with_patching(
        self,
        client,
        tokens: list[str],
        span: tuple[int, int],
        mechanism: str,
    ) -> float:
        """Real activation patching: zero-ablate the span and measure logit change.

        Requires a ``LocalTransformersLLMClient``.

        Procedure:
          1. Get per-token log-probs of the full text (baseline).
          2. Re-run with a forward hook that zeros out the hidden states of
             all layers at the span positions.
          3. CausalScore = mean absolute logit change in the span region,
             normalised to [0, 1] via sigmoid.
        """
        try:
            import torch
        except ImportError:
            return self.causal_trace(
                client.get_hidden_states(" ".join(tokens)), span, mechanism
            )

        full_text = " ".join(tokens)
        span_token_indices = list(range(span[0], span[1] + 1))

        # Baseline log-probs
        baseline_lps = client.get_token_log_probs(full_text, "")

        # Patched log-probs: zero-ablate span positions
        handles = []
        model = client.model

        def _zero_span_hook(module, inputs, output):
            # output may be a tuple or a plain tensor (LlamaDecoderLayer returns tensor)
            if isinstance(output, tuple):
                h = output[0]
            else:
                h = output
            # Guard: skip empty sequences (seq_len == 0)
            if h.shape[-2] == 0:
                return output
            h = h.clone()
            for pos in span_token_indices:
                if pos < h.shape[-2]:  # seq_len is the second-to-last dim
                    h[0, pos, :] = 0.0
            if isinstance(output, tuple):
                return (h,) + output[1:]
            return h

        for layer in model.model.layers:
            handles.append(layer.register_forward_hook(_zero_span_hook))

        try:
            patched_lps = client.get_token_log_probs(full_text, "")
        finally:
            for h in handles:
                h.remove()

        # Measure absolute change in span log-probs
        span_slice = slice(
            max(0, span[0] - 1),
            min(len(baseline_lps), span[1] + 1),
        )
        baseline_span = baseline_lps[span_slice]
        patched_span = patched_lps[span_slice]
        if len(baseline_span) == 0:
            return 0.0

        mean_abs_change = float(np.abs(baseline_span - patched_span).mean())
        # Sigmoid normalisation: change of ~3 nats maps to ~0.95
        return float(1.0 / (1.0 + np.exp(-mean_abs_change + 1.5)))

    # ------------------------------------------------------------------
    def compute_penalty(
        self,
        t: int,
        span: tuple[int, int],
        mechanism: str,
        causal_score: float,
        lambda_weights: dict[str, float] | None = None,
    ) -> float:
        """Token-level hallucination penalty.

        Penalty(t) = -λ_m · 1[t ∈ [s, e]] · CausalScore(t, m)

        Returns 0.0 for tokens outside the span; negative for tokens inside.
        """
        lw = lambda_weights or self.lambda_weights
        lam = lw.get(mechanism, 1.0)
        in_span = span[0] <= t <= span[1]
        return -lam * int(in_span) * causal_score

    # ------------------------------------------------------------------
    def trace(
        self,
        tokens: list[str],
        hidden_states: np.ndarray,
        hallucination_scores: np.ndarray | None = None,
        client=None,
    ) -> AttributionResult:
        """Full four-stage HART pipeline.

        Args:
            tokens:               List of token strings, length N.
            hidden_states:        Shape (N, d) or (d,) for a single state.
            hallucination_scores: Per-token scores (N,).  If None, defaults
                                  to the L2 norm of each token's hidden state.
            client:               Optional ``LocalTransformersLLMClient``.
                                  When provided, Stage 4 uses real activation
                                  patching instead of the cosine-similarity proxy.

        Returns:
            AttributionResult with span, mechanism, causal_score, evidence.
        """
        if hidden_states.ndim == 1:
            hidden_states = hidden_states[np.newaxis, :]

        N = len(tokens)
        if hallucination_scores is None:
            hallucination_scores = np.linalg.norm(hidden_states, axis=-1)[:N]

        # Stage 1
        span = self.localize_span(tokens, hallucination_scores[:N])

        # Stage 2
        mechanism = self.attribute_mechanism(hidden_states, span)

        # Stage 3
        evidence = self.retrieve_evidence(tokens, span)

        # Stage 4 — real patching if client provided
        if client is not None:
            causal_score = self.causal_trace_with_patching(client, tokens, span, mechanism)
        else:
            causal_score = self.causal_trace(hidden_states, span, mechanism)

        return AttributionResult(
            span=span,
            mechanism=mechanism,
            causal_score=causal_score,
            evidence=evidence,
        )
