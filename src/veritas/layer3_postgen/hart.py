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

HART Recall@1 = 0.8024 (arXiv:2603.05828) — reported on the paper's full
4-stage pipeline over an unreleased causal-attribution corpus. This is a
provenance anchor for the method, NOT a target our Stage-1 spliced-span
proxy at 135M/270M is graded against; the two are not comparable.

Penalty formula:
  Penalty(t) = -λ_m · 1[t ∈ [s, e]] · CausalScore(t, m)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from veritas.core.judge import FrontierJudge


MECHANISM_LABELS = ("attention_drift", "training_artifact", "logical_collapse")

_DEFAULT_LAMBDA: dict[str, float] = {
    "attention_drift": 0.6,
    "training_artifact": 0.8,
    "logical_collapse": 1.0,
}


@dataclass
class AttributionResult:
    # Inclusive [start, end] indices into the caller-supplied ``tokens: list[str]``.
    # The unit (word-level vs subword-level) is whatever the caller passed:
    # ``InferencePipeline`` uses ``response.text.split()`` so those are
    # whitespace-delimited *word* indices; ``causal_trace_with_patching``
    # documents the same word-level convention and maps to subwords
    # internally via ``_map_word_span_to_subwords``.
    span: tuple[int, int]
    mechanism: str                  # one of MECHANISM_LABELS
    causal_score: float             # ∈ [0, 1]
    evidence: list[str] = field(default_factory=list)


class HART:
    """Four-stage hallucination attribution pipeline."""

    # Default thresholds for `attribute_mechanism`.  The variance threshold is
    # expressed as a ratio of the span's variance to the full sequence's
    # variance (so it is scale-invariant across model families); kurtosis is
    # already scale-invariant so its threshold is an absolute value.
    DEFAULT_VARIANCE_RATIO: float = 0.1
    DEFAULT_KURTOSIS_THRESHOLD: float = 1.0

    def __init__(
        self,
        lambda_weights: dict[str, float] | None = None,
        variance_ratio_threshold: float = DEFAULT_VARIANCE_RATIO,
        kurtosis_threshold: float = DEFAULT_KURTOSIS_THRESHOLD,
    ) -> None:
        self.lambda_weights = lambda_weights or dict(_DEFAULT_LAMBDA)
        self.variance_ratio_threshold = float(variance_ratio_threshold)
        self.kurtosis_threshold = float(kurtosis_threshold)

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
        - Low span variance relative to the full-sequence variance
          → attention drift (scale-invariant across model families).
        - High kurtosis (heavy tails; scale-invariant) → training artifact.
        - Otherwise → logical collapse.

        Thresholds are configurable via ``HART.__init__``
        (``variance_ratio_threshold`` and ``kurtosis_threshold``).

        In a real deployment this would use patching experiments or
        circuit-level analysis.
        """
        span_hiddens = hidden_states[span[0] : span[1] + 1] if hidden_states.ndim == 2 else hidden_states
        if span_hiddens.ndim == 1:
            span_hiddens = span_hiddens[np.newaxis, :]

        variance = float(np.var(span_hiddens))
        # Reference scale = variance over the full hidden-state sequence.  This
        # normalises away the activation-magnitude difference between backbones
        # so the "low variance" branch is not silently unreachable (or always
        # taken) purely because of model family.
        ref_variance = float(np.var(hidden_states)) if hidden_states.size else 0.0
        # scipy kurtosis equivalent via fourth-moment / std^4
        std = float(np.std(span_hiddens))
        if std < 1e-9:
            kurtosis = 0.0
        else:
            kurtosis = float(np.mean(((span_hiddens - span_hiddens.mean()) / std) ** 4) - 3.0)

        if ref_variance > 1e-12 and variance < self.variance_ratio_threshold * ref_variance:
            return "attention_drift"
        if kurtosis > self.kurtosis_threshold:
            return "training_artifact"
        return "logical_collapse"

    # ------------------------------------------------------------------
    # Stage 3
    def retrieve_evidence(
        self,
        tokens: list[str],
        span: tuple[int, int],
        *,
        judge: "FrontierJudge | None" = None,
    ) -> list[str]:
        """Retrieve counterfactual evidence strings for the span.

        By default (``judge is None``) there is no knowledge source available,
        so this returns templated placeholder strings derived from the span
        text — Stage 4 causal patching then runs on synthetic evidence.  This
        is the documented highest-priority stub.

        Passing a ``FrontierJudge`` (see :mod:`veritas.core.judge`) turns the
        stub into a real retrieval step: the hallucinated span is sent to
        ``judge.generate`` (a frontier model with web-search / RAG tool use)
        and the returned text is actual evidence for or against the span's
        factual claim.  This is the only VERITAS site whose local default has
        NO information seam at all — the judge argument *is* the seam.
        """
        span_text = " ".join(tokens[span[0] : span[1] + 1])
        if judge is not None:
            try:
                evidence_prompt = (
                    "Fact-check the following claim. Provide concise evidence "
                    "for or against it, citing what is actually known:\n"
                    f"Claim: '{span_text}'"
                )
                out = judge.generate(evidence_prompt, temperature=0.0)
                if out and out.strip():
                    return [out.strip()]
            except Exception:  # pragma: no cover - defensive: never crash the pipeline
                pass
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
        # Mechanism direction: mean difference between span and non-span states.
        # Use a boolean mask so spans reaching the last position are handled
        # correctly (the previous ``shape[0] > span[1] + 1`` guard failed
        # whenever the span extended to the end of the sequence).
        non_span_mean = None
        if hidden_states.ndim == 2:
            non_span_mask = np.ones(hidden_states.shape[0], dtype=bool)
            lo, hi = span
            non_span_mask[lo : hi + 1] = False
            if non_span_mask.any():
                non_span_mean = hidden_states[non_span_mask].mean(axis=0)

        if non_span_mean is not None:
            direction = mean_h - non_span_mean
        else:
            # Deterministic fallback keyed by the mechanism label so identical
            # inputs still produce identical scores across calls.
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

        ``tokens`` is treated as whitespace-delimited words; the span indices
        refer to *word* positions.  Before ablating, we map each word position
        back to the underlying tokenizer subword positions so that BPE splits
        are handled correctly.

        Procedure:
          1. Get per-token log-probs of the full text (baseline).
          2. Re-run with a forward hook that zeros out the hidden states of
             all layers at the mapped subword positions.
          3. CausalScore = mean absolute logit change in the span region,
             normalised to [0, 1] via sigmoid.
        """
        try:
            import torch  # noqa: F401
        except ImportError:
            return self.causal_trace(
                client.get_hidden_states(" ".join(tokens)), span, mechanism
            )

        full_text = " ".join(tokens)

        # Map word-level span to subword-level positions using the tokenizer's
        # offset_mapping.  This handles BPE splits where one word maps to
        # multiple subword tokens.
        subword_positions = self._map_word_span_to_subwords(client, full_text, tokens, span)
        if not subword_positions:
            return 0.0

        # Baseline log-probs
        baseline_lps = client.get_token_log_probs(full_text, "")

        # Patched log-probs: zero-ablate the mapped subword positions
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
            seq_len = h.shape[-2]
            for pos in subword_positions:
                if 0 <= pos < seq_len:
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

        # Measure absolute change at the prediction indices the ablation can
        # actually affect.  ``token_log_probs[j]`` is the log-prob of the token
        # at position ``j+1``, predicted FROM position ``j``.  Under the causal
        # mask, zeroing the hidden state at subword position ``pos`` can only
        # influence predictions made from position ``pos`` onward — i.e.
        # log-prob array indices ``>= pos`` (the token at ``pos`` itself,
        # array index ``pos-1``, attends only to ``0..pos-1`` and is
        # unaffected).  The earlier code read index ``pos-1``, which is exactly
        # the one position the ablation provably cannot change, so it measured
        # ~0 signal.  We read index ``pos`` (the first affected prediction).
        aligned = [p for p in subword_positions if 0 <= p < len(baseline_lps)]
        if not aligned:
            return 0.0
        baseline_span = baseline_lps[aligned]
        patched_span = patched_lps[aligned]

        mean_abs_change = float(np.abs(baseline_span - patched_span).mean())
        # Sigmoid normalisation: change of ~3 nats maps to ~0.95
        return float(1.0 / (1.0 + np.exp(-mean_abs_change + 1.5)))

    @staticmethod
    def _map_word_span_to_subwords(
        client,
        full_text: str,
        tokens: list[str],
        span: tuple[int, int],
    ) -> list[int]:
        """Map a word-level span onto subword-token positions in ``full_text``.

        Uses the tokenizer's ``offset_mapping`` where available; falls back to
        prefix-length arithmetic when ``offset_mapping`` is not supported.
        """
        lo, hi = span
        if not tokens or lo > hi:
            return []
        # Character-offset span of the target word range.
        pre_chars = sum(len(t) for t in tokens[:lo]) + lo  # +lo for whitespace separators
        span_text = " ".join(tokens[lo : hi + 1])
        span_start = pre_chars
        span_end = pre_chars + len(span_text)

        tokenizer = client.tokenizer
        try:
            enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
            offsets = enc["offset_mapping"]
        except (TypeError, KeyError, NotImplementedError):
            return []

        positions = [
            i for i, (s, e) in enumerate(offsets)
            if e > s and s < span_end and e > span_start
        ]
        return positions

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
        *,
        judge: "FrontierJudge | None" = None,
    ) -> AttributionResult:
        """Full four-stage HART pipeline.

        Args:
            tokens:               List of token strings, length N.
            hidden_states:        Shape (N, d) or (d,) for a single state.
            hallucination_scores: Per-token scores (N,).  If None, defaults
                                  to the *mean-centered* L2 norm of each
                                  token's hidden state.  Centering is required
                                  because Kadane's maximum-subarray algorithm
                                  in ``localize_span`` degenerates to the
                                  whole sequence when all scores are
                                  non-negative — callers supplying their own
                                  scores should ensure they are sign-varying
                                  (typically zero-centered) for the localised
                                  span to be non-trivial.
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
            # Raw L2 norms are always non-negative, which collapses Kadane's
            # algorithm to (0, N-1).  Centering restores a proper contrastive
            # score so the localised span is meaningful.
            norms = np.linalg.norm(hidden_states, axis=-1)[:N]
            hallucination_scores = norms - norms.mean() if norms.size else norms

        # localize_span iterates over ``range(len(tokens))`` and indexes the
        # score vector positionally, so the score vector MUST be at least as
        # long as ``tokens``.  When fewer scores are available than tokens
        # (e.g. a single 1-D hidden state paired with a multi-token span, or a
        # tokenizer that emitted fewer states than whitespace tokens), pad the
        # tail with zeros (neutral, below-mean suspicion) rather than crashing
        # with an IndexError.
        hallucination_scores = np.asarray(hallucination_scores, dtype=float)
        if hallucination_scores.shape[0] < N:
            hallucination_scores = np.concatenate([
                hallucination_scores,
                np.zeros(N - hallucination_scores.shape[0], dtype=float),
            ])

        # Stage 1
        span = self.localize_span(tokens, hallucination_scores[:N])

        # Stage 2
        mechanism = self.attribute_mechanism(hidden_states, span)

        # Stage 3
        evidence = self.retrieve_evidence(tokens, span, judge=judge)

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
