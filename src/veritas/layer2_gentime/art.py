"""Attention Replacement Technique (ART).

Reference: ACL 2026 "ART: Attention Replacement Technique to Improve
Factuality in LLMs"

ART targets *uniform* attention heads in shallow transformer layers that
correlate with factual confabulation.  These heads are identified by low
attention-weight entropy (they spread attention uniformly across tokens
rather than attending to specific relevant context), then replaced with
local-window attention heads.

Local attention forces the model to ground generation in immediate context
rather than long-range, statistically-probable-but-factually-incorrect
associations stored in its weights.

ART is TRAINING-FREE: it modifies the attention mask pattern post-hoc.
"""
from __future__ import annotations

import numpy as np

from veritas.core.math_utils import entropy

_NEG_INF = -1e9  # used as -∞ in attention masks


class ART:
    """Attention Replacement Technique module."""

    def __init__(self, window_size: int = 3) -> None:
        """
        Args:
            window_size: Half-width w of the local attention window.
                         Token j is attended from token i only if |i-j| <= w.
        """
        self.window_size = window_size

    def build_local_mask(self, seq_len: int) -> np.ndarray:
        """Build a local-window additive attention mask.

        Returns an (seq_len, seq_len) array where:
          mask[i, j] = 0       if |i - j| <= window_size
          mask[i, j] = -∞      otherwise
        """
        return self._build_mask(seq_len, self.window_size)

    def apply_local_attention(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        window: int | None = None,
    ) -> np.ndarray:
        """Compute local-window attention.

        Args:
            Q: Query matrix of shape (S, d).
            K: Key matrix of shape (S, d).
            V: Value matrix of shape (S, d_v).
            window: Override instance window_size if provided.

        Returns:
            Attention output of shape (S, d_v).
        """
        w = window if window is not None else self.window_size
        S, d = Q.shape
        scores = (Q @ K.T) / np.sqrt(d)  # (S, S)
        scores = scores + self._build_mask(S, w)
        # Numerically stable row-wise softmax
        scores -= scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores)
        weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)  # (S, S)
        return weights @ V  # (S, d_v)

    def _build_mask(self, seq_len: int, window: int) -> np.ndarray:
        """Build local-window additive attention mask (internal helper)."""
        idx = np.arange(seq_len)
        dist = np.abs(idx[:, None] - idx[None, :])  # (seq_len, seq_len)
        mask = np.where(dist <= window, 0.0, _NEG_INF)
        return mask

    def identify_uniform_heads(
        self,
        attention_weights: np.ndarray,
        entropy_threshold: float = 0.8,
    ) -> list[int]:
        """Identify attention heads with suspiciously high entropy.

        A head is "uniform" (and a candidate for replacement) when its
        average per-token entropy exceeds the threshold.

        Args:
            attention_weights: Shape (n_heads, seq_len, seq_len).  Each
                row [h, i, :] should be a valid probability distribution.
            entropy_threshold: Normalised entropy threshold ∈ [0, 1].
                Heads above this value are flagged.

        Returns:
            List of head indices to replace.
        """
        n_heads, S, _ = attention_weights.shape
        max_ent = np.log(S) if S > 1 else 1.0
        uniform_heads = []
        for h in range(n_heads):
            # Mean per-token entropy across the sequence
            mean_ent = float(
                np.mean([entropy(attention_weights[h, i, :]) for i in range(S)])
            )
            normalised = mean_ent / max_ent
            if normalised > entropy_threshold:
                uniform_heads.append(h)
        return uniform_heads

    def replace_head(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
    ) -> np.ndarray:
        """Drop-in replacement: run local attention instead of global.

        Convenience wrapper that uses ``apply_local_attention`` with the
        instance's window_size.
        """
        return self.apply_local_attention(Q, K, V)

    def apply_to_model(self, model, attention_weights: np.ndarray) -> list:
        """Register forward pre-hooks on a HuggingFace transformer model that
        inject a causal local-window attention bias into uniform heads.

        For each layer that has at least one uniform head, a pre-hook intercepts
        the ``attention_mask`` argument (position 1 of the attention module's
        forward call) and adds a per-head bias:
          - heads NOT flagged as uniform: unchanged (bias = 0)
          - flagged heads: bias set to -∞ outside the local window

        The bias tensor is shaped (batch, n_heads, seq_q, seq_k) and added to
        the raw QK scores before softmax, which is exactly how HuggingFace
        LlamaAttention applies attention masks internally.

        Returns a list of hook handles.  Call ``h.remove()`` on each when done.

        Args:
            model: A ``transformers`` model (e.g. LlamaForCausalLM / Gemma3ForCausalLM).
            attention_weights: Shape (n_layers, n_heads, seq_len, seq_len)
                as returned by ``LocalTransformersLLMClient.get_attention_weights()``.
        """
        try:
            import torch
        except ImportError as exc:
            raise ImportError("pip install torch") from exc

        handles = []
        n_layers = len(model.model.layers)
        window = self.window_size

        for layer_idx in range(min(n_layers, attention_weights.shape[0])):
            layer_attn_weights = attention_weights[layer_idx]  # (n_heads, S, S)
            uniform_heads = self.identify_uniform_heads(layer_attn_weights)
            if not uniform_heads:
                continue

            uniform_heads_set = set(uniform_heads)
            n_heads = layer_attn_weights.shape[0]

            def _make_pre_hook(flagged: set, n_h: int, win: int):
                def _hook(module, args, kwargs):
                    # hidden_states may be the first positional arg or a kwarg
                    if args:
                        hidden_states = args[0]
                    else:
                        hidden_states = kwargs.get("hidden_states")
                    if hidden_states is None:
                        return args, kwargs

                    batch, seq_len = hidden_states.shape[:2]
                    device = hidden_states.device
                    dtype = hidden_states.dtype

                    # Build per-head local-window bias (n_h, seq_len, seq_len)
                    bias = torch.zeros(n_h, seq_len, seq_len, device=device, dtype=dtype)
                    neg_inf = torch.finfo(dtype).min / 2  # safe -∞ for the dtype
                    for h in range(n_h):
                        if h in flagged:
                            for i in range(seq_len):
                                lo = max(0, i - win)
                                hi = min(seq_len - 1, i + win)
                                if lo > 0:
                                    bias[h, i, :lo] = neg_inf
                                if hi < seq_len - 1:
                                    bias[h, i, hi + 1:] = neg_inf

                    # bias: (n_h, seq_len, seq_len) → (batch, n_h, seq_len, seq_len)
                    bias = bias.unsqueeze(0).expand(batch, -1, -1, -1)

                    # attention_mask may come as positional arg[1] or as a kwarg
                    if len(args) > 1:
                        existing_mask = args[1]
                        combined = (existing_mask + bias) if existing_mask is not None else bias
                        return (args[0], combined) + args[2:], kwargs
                    else:
                        existing_mask = kwargs.get("attention_mask")
                        combined = (existing_mask + bias) if existing_mask is not None else bias
                        kwargs = dict(kwargs, attention_mask=combined)
                        return args, kwargs

                return _hook

            attn_module = model.model.layers[layer_idx].self_attn
            handle = attn_module.register_forward_pre_hook(
                _make_pre_hook(uniform_heads_set, n_heads, window), with_kwargs=True
            )
            handles.append(handle)

        return handles
