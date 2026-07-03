"""SinkTrack: BOS-Token Context Anchoring.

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

Verified result: +22.8% on M3CoT (44.11% → 66.94%) with Qwen2.5-VL-7B.
NOT IMPLEMENTED: the +21.6% SQuAD2.0 claim (refuted in Section 8.4).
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
    """
    d = h_bos.shape[0]
    scores = (h_context @ h_bos) / np.sqrt(d)  # (S,)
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

        BOS hidden state is the first-token vector from the last layer.
        Context hidden state is the mean-pooled last-layer representation.

        Returns the kv_override dict suitable for
        ``client.generate_with_kv_override()``.
        """
        if hasattr(client, "_forward"):
            out = client._forward(prompt)
            h_bos = out.hidden_states[-1][0, 0, :].detach().cpu().float().numpy()
        else:
            h_bos = client.get_layer_hidden_states(prompt, [0])[0]
        h_context = client.get_hidden_states(context)
        return self.prefill(h_bos, h_context)
