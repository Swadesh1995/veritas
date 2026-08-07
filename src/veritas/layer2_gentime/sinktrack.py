"""SinkTrack: BOS-Token Context Anchoring (text-only).

Reference: arXiv:2604.10027 "SinkTrack: Attention Sink based Context
Anchoring for Large Language Models" — ICLR 2026

LLMs naturally assign disproportionately high attention to the initial
<BOS> token (the "attention sink").  SinkTrack transforms this sink into
an active information anchor: critical contextual features are infused
into the BOS hidden state via cross-attention during the prefill stage.

Mechanism (dual-track attention):
  Track 1 (anchor): h_BOS* = CrossAttn(query=h_BOS, key=h_ctx, value=h_ctx)
  Track 2 (standard): causal self-attention for all subsequent tokens.

The anchored BOS is stored in the KV-cache once and reused across all
decoding steps — negligible inference overhead.
"""
from __future__ import annotations

import numpy as np

from veritas.core.math_utils import softmax


def cross_attention_single(
    h_bos: np.ndarray,
    h_context: np.ndarray,
) -> np.ndarray:
    """Cross-attention for a single BOS vector and context matrix.

    h_bos:     shape (d,)
    h_context: shape (S, d)  — S context token representations.

    Returns: anchored BOS representation of shape (d,).

    Scores are cosine similarities (query/keys L2-normalized), so the softmax
    temperature is invariant to embedding scale.  Architectures such as
    Gemma-3 multiply input embeddings by ``sqrt(hidden_size)`` (layer-0 norms
    ~26); with a raw ``(h_context @ h_bos) / sqrt(d)`` score the BOS
    self-similarity term dominates and collapses the softmax to a one-hot,
    leaving the anchor identical to the raw BOS (a silent no-op — the observed
    Gemma delta of exactly 0).  Cosine scoring keeps the attention diffuse and
    the anchoring effective on both scaled- and unscaled-embedding models.
    Values stay the original (unnormalized) context rows, so the output
    remains in their convex hull.
    """
    _eps = 1e-12
    q = h_bos / (np.linalg.norm(h_bos) + _eps)
    k = h_context / (np.linalg.norm(h_context, axis=1, keepdims=True) + _eps)
    scores = k @ q  # (S,) cosine similarities in [-1, 1]
    weights = softmax(scores)  # (S,)
    return weights @ h_context  # (d,)


class SinkTrack:
    """SinkTrack BOS-token anchoring module."""

    def anchor_bos(
        self,
        h_bos: np.ndarray,
        h_context: np.ndarray,
    ) -> np.ndarray:
        """Infuse context into the BOS hidden state.

        Args:
            h_bos:     BOS token embedding, shape (d,).
            h_context: Context token representations, shape (S, d)
                       or (d,) for a single context token.

        Returns:
            Anchored BOS representation of the same shape as h_bos.
        """
        if h_context.ndim == 1:
            h_context = h_context[np.newaxis, :]  # (1, d)
        return cross_attention_single(h_bos, h_context)

    def update_kv_cache(
        self,
        kv_cache: dict,
        h_bos_anchored: np.ndarray,
    ) -> dict:
        """Store the anchored BOS in the KV-cache (one-time prefill op).

        Returns:
            Updated kv_cache dict with 'bos' key.
        """
        kv_cache = dict(kv_cache)  # shallow copy
        kv_cache["bos"] = h_bos_anchored
        return kv_cache

    def prefill(
        self,
        h_bos: np.ndarray,
        h_context: np.ndarray,
        kv_cache: dict | None = None,
    ) -> dict:
        """Full SinkTrack prefill: anchor BOS and update KV-cache.

        Returns:
            Updated kv_cache.
        """
        if kv_cache is None:
            kv_cache = {}
        h_anchored = self.anchor_bos(h_bos, h_context)
        return self.update_kv_cache(kv_cache, h_anchored)

    def prefill_from_client(self, client, prompt: str, context: str) -> dict:
        """Convenience: extract real BOS and context embeddings from a
        ``LocalTransformersLLMClient`` and run the full SinkTrack prefill.

        Requires a client that exposes ``_forward`` (i.e. ``LocalTransformersLLMClient``).
        For clients lacking ``_forward`` (mocks, HuggingFace inference API), the
        BOS-anchoring transform is not meaningful, so we fall back to the
        untouched last-layer hidden as an inert anchor with a metadata marker.

        Returns the kv_override dict suitable for
        ``client.generate_with_kv_override()``.
        """
        if not hasattr(client, "_forward"):
            # Inert anchor: no real per-token hidden states are available,
            # so we cannot cross-attend.  Pass the plain hidden through and
            # flag the degraded path so callers can detect it.
            return {"bos": client.get_hidden_states(context), "degraded": True}

        # Real path: extract per-token EMBEDDING-LAYER hidden states.  The
        # anchor produced here is injected by ``_install_bos_hook`` into the
        # output of ``model.get_input_embeddings()`` — i.e. the layer-0
        # embedding space.  Using ``hidden_states[-1]`` (the FINAL layer) would
        # place a final-layer representation into the embedding slot, a layer
        # mismatch that corrupts the anchored forward pass (and is the likely
        # root cause of the documented SinkTrack log-prob-delta REVERSAL at
        # 135M/270M).  ``hidden_states[0]`` is the embedding-layer output, which
        # matches the injection point.  We only need hidden states, not
        # attentions — skipping attention export halves the forward-pass cost.
        fwd = getattr(client, "_forward_with", client._forward)
        try:
            prompt_out = fwd(prompt, output_hidden_states=True, output_attentions=False)
            context_out = fwd(context, output_hidden_states=True, output_attentions=False)
        except TypeError:  # pragma: no cover - client without keyword support
            prompt_out = client._forward(prompt)
            context_out = client._forward(context)
        h_bos = prompt_out.hidden_states[0][0, 0, :].detach().cpu().float().numpy()
        # (S, d) per-token embedding-layer hidden states — genuine context
        # tokens for cross-attention, in the same space as the injection point.
        h_context = context_out.hidden_states[0][0].detach().cpu().float().numpy()
        return self.prefill(h_bos, h_context)
