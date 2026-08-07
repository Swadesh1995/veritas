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

from veritas.core.math_utils import softmax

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
        # Populated by ``apply_to_model``: the heads actually masked, keyed by
        # layer index.  Lets callers report exactly what was intervened on
        # (the heads are re-identified per layer inside ``apply_to_model``).
        self.last_masked_heads: dict[int, list[int]] = {}

    # ------------------------------------------------------------------
    # Per-model empirical entropy threshold calibration
    # ------------------------------------------------------------------
    @staticmethod
    def calibrate_entropy_threshold(
        attention_weights: np.ndarray,
        percentile: float = 75.0,
    ) -> float:
        """Fit a per-model shallow-head entropy threshold.

        At 135M/270M the paper's 8B+ constant of 0.8 leaves *zero* heads
        above threshold (measured — see the scorecard).  This helper
        computes the empirical distribution of per-head mean entropy on
        the provided attention pattern (a warmup batch) and returns the
        75th percentile as the operating threshold — so ~25% of shallow
        heads qualify by construction.

        Args:
            attention_weights: Shape (n_layers, n_heads, seq_len, seq_len)
                as returned by ``LocalTransformersLLMClient.get_attention_weights()``.
                Callers should pass the *shallow-half* stack — the paper's
                mechanism targets early-layer confabulation heads only.
            percentile:         Quantile of the empirical entropy
                                distribution to return as τ.  Default 75 so
                                the top ~25% highest-entropy heads qualify.

        Returns:
            A per-model normalised entropy threshold in [0, 1].
        """
        a = np.asarray(attention_weights)
        if a.ndim == 4:
            # (n_layers, n_heads, S, S) — flatten layers × heads.
            n_layers, n_heads, S, _ = a.shape
            a = a.reshape(n_layers * n_heads, S, S)
        elif a.ndim != 3:
            raise ValueError(
                f"attention_weights must be 3-D (n_heads, S, S) or 4-D "
                f"(n_layers, n_heads, S, S); got {a.shape}"
            )
        mean_ent_per_head = ART._normalised_head_entropy(a)
        return float(np.percentile(mean_ent_per_head, float(percentile)))

    @staticmethod
    def select_confabulation_correlated_heads(
        per_example_head_entropy: np.ndarray,
        per_example_error: np.ndarray,
        *,
        top_fraction: float = 0.25,
        min_correlation: float = 0.0,
    ) -> tuple[list[int], np.ndarray]:
        """Select shallow heads whose entropy CORRELATES WITH ERROR (B1).

        The measured ART reversal (grounding Δ negative on both models) traces
        to the head-selection criterion: the 75th-percentile-of-entropy rule
        picks the *highest-entropy* shallow heads, but at ≤270M those are not
        the confabulation-linked heads — windowing them discards useful long-
        range context and hurts the reference-answer log-prob.  The paper's
        actual claim is "uniform heads that CORRELATE WITH FACTUAL
        CONFABULATION".  This operationalizes that: for each head, correlate its
        per-example attention entropy with the per-example error signal
        (baseline − ideal reference-answer log-prob deficit); select the heads
        with the strongest POSITIVE correlation — entropy that tracks error is
        the signature of a confabulation-linked head, whereas entropy that is
        merely high but error-uncorrelated is benign long-range attention.

        Args:
            per_example_head_entropy: shape (n_examples, n_heads) — per-head
                mean attention entropy on each warmup example.
            per_example_error:        shape (n_examples,) — the per-example
                error signal (higher = more wrong; e.g. −reference_logprob).
            top_fraction:  fraction of heads to keep (by correlation rank).
            min_correlation: only keep heads whose entropy-error correlation is
                strictly above this (default 0.0 → positive correlation only).

        Returns:
            ``(selected_head_indices, per_head_correlation)``.
        """
        E = np.asarray(per_example_head_entropy, dtype=float)
        err = np.asarray(per_example_error, dtype=float).ravel()
        if E.ndim != 2 or E.shape[0] != err.shape[0] or E.shape[0] < 3:
            # Not enough paired data to correlate — return empty (caller falls
            # back to the entropy-percentile criterion).
            return [], np.zeros(E.shape[1] if E.ndim == 2 else 0, dtype=float)
        n_heads = E.shape[1]
        corr = np.zeros(n_heads, dtype=float)
        err_c = err - err.mean()
        err_std = err.std()
        for h in range(n_heads):
            col = E[:, h]
            col_c = col - col.mean()
            denom = col.std() * err_std
            corr[h] = float((col_c * err_c).mean() / denom) if denom > 1e-12 else 0.0
        # Rank by correlation; keep the top fraction that also clears the floor.
        order = np.argsort(-corr)
        n_keep = max(1, int(round(n_heads * float(top_fraction))))
        selected = [int(h) for h in order[:n_keep] if corr[h] > min_correlation]
        return selected, corr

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
        # Shared numerically-stable row-wise softmax (normalises along the last
        # axis, and returns uniform for an all-``-inf`` row rather than NaN).
        weights = softmax(scores)  # (S, S)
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
        mean_ent_per_head = self._normalised_head_entropy(attention_weights)
        return np.where(mean_ent_per_head > entropy_threshold)[0].tolist()

    @staticmethod
    def _normalised_head_entropy(attn_heads: np.ndarray) -> np.ndarray:
        """Per-head mean row-entropy, normalised to [0, 1] by ``log(S)``.

        ``attn_heads`` has shape ``(n_heads, S, S)`` where each row
        ``[h, i, :]`` is an attention distribution.  Shared by
        ``identify_uniform_heads`` and ``calibrate_entropy_threshold`` so the
        entropy definition lives in exactly one place.
        """
        _, S, _ = attn_heads.shape
        max_ent = np.log(S) if S > 1 else 1.0
        p = np.clip(attn_heads, 1e-10, 1.0)
        per_row = -np.sum(p * np.log(p), axis=-1)            # (n_heads, S)
        return per_row.mean(axis=-1) / max_ent               # (n_heads,)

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

    def apply_to_model_scoped(
        self,
        model,
        attention_weights: np.ndarray,
        entropy_threshold: float = 0.8,
        *,
        explicit_heads: dict[int, list[int]] | None = None,
    ):
        """Context-manager form of ``apply_to_model``.

        Installs the ART pre-hooks on enter, removes them on exit.  Used by
        the ART benchmark runner so the vanilla vs ART forward passes share
        the same client without leaking hook state between measurements.

        ``explicit_heads`` (B1): when provided, masks EXACTLY these per-layer
        heads instead of re-identifying uniform heads by entropy threshold —
        the hook for the confabulation-correlated head-selection path.
        """
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            handles = self.apply_to_model(
                model, attention_weights, entropy_threshold,
                explicit_heads=explicit_heads,
            )
            try:
                yield handles
            finally:
                for h in handles:
                    try:
                        h.remove()
                    except Exception:  # pragma: no cover - defensive
                        pass

        return _ctx()

    def apply_to_model(
        self,
        model,
        attention_weights: np.ndarray,
        entropy_threshold: float = 0.8,
        *,
        explicit_heads: dict[int, list[int]] | None = None,
    ) -> list:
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

        Handles KV-cache decoding: during cached generation ``hidden_states``
        contains only the newly-generated query token, so ``seq_q`` may be
        smaller than ``seq_k``.  The bias uses global-absolute positions so
        the local-window semantics remain correct across steps.

        Returns a list of hook handles.  Call ``h.remove()`` on each when done.

        Side effect: records the heads it actually masked, keyed by layer
        index, on ``self.last_masked_heads`` (a ``dict[int, list[int]]``).
        Because the flagged heads are re-identified PER LAYER here — not from
        a mean over shallow layers — callers that want to report which heads
        were intervened on must read this attribute rather than any pre-hoc
        estimate, otherwise the reported set won't match what was applied.

        Args:
            model: A ``transformers`` model (e.g. LlamaForCausalLM / Gemma3ForCausalLM).
            attention_weights: Shape (n_layers, n_heads, seq_len, seq_len)
                as returned by ``LocalTransformersLLMClient.get_attention_weights()``.
            entropy_threshold: Normalised entropy threshold forwarded to
                ``identify_uniform_heads``.
        """
        try:
            import torch
        except ImportError as exc:
            raise ImportError("pip install torch") from exc

        handles = []
        masked_heads: dict[int, list[int]] = {}
        n_layers = len(model.model.layers)
        window = self.window_size

        for layer_idx in range(min(n_layers, attention_weights.shape[0])):
            layer_attn_weights = attention_weights[layer_idx]  # (n_heads, S, S)
            if explicit_heads is not None:
                # B1: mask exactly the confabulation-correlated heads chosen on
                # the warmup set (no per-layer entropy re-identification).
                uniform_heads = list(explicit_heads.get(layer_idx, []))
            else:
                uniform_heads = self.identify_uniform_heads(
                    layer_attn_weights, entropy_threshold=entropy_threshold
                )
            if not uniform_heads:
                continue
            masked_heads[layer_idx] = list(uniform_heads)

            n_heads = layer_attn_weights.shape[0]
            flagged_mask_np = np.zeros(n_heads, dtype=bool)
            flagged_mask_np[uniform_heads] = True

            def _make_pre_hook(flagged_mask: np.ndarray, n_h: int, win: int):
                # Cache only the prefill bias (seq_q > 1), keyed by
                # (seq_q, seq_k, device, dtype).  The KV-cache decoding path
                # (seq_q == 1, seq_k growing by 1 each step) never repeats a
                # key, so caching it would only bloat the dict unboundedly for
                # zero hit rate; we build a cheap single-row bias instead.
                cache: dict = {}
                flagged_t_cpu = torch.from_numpy(flagged_mask)  # (n_h,) on CPU
                # ``per_head`` below is built on the model's device (MPS/CUDA).
                # Indexing it with a CPU bool mask raises a device-mismatch
                # error the moment ART actually fires on a non-CPU model, so we
                # move the mask onto the same device before use.  Cache the
                # moved copy per-device to avoid repeated host→device copies.
                _dev_mask_cache: dict = {}

                def _flagged_on(device):
                    key = str(device)
                    m = _dev_mask_cache.get(key)
                    if m is None:
                        m = flagged_t_cpu.to(device)
                        _dev_mask_cache[key] = m
                    return m

                def _bias_for(seq_q: int, seq_k: int, device, dtype):
                    neg_inf = torch.finfo(dtype).min / 2
                    flagged_t = _flagged_on(device)
                    if seq_q == 1:
                        # Decoding step: the single query is at absolute
                        # position seq_k - 1; produce a (1, n_h, 1, seq_k) row
                        # without touching the cache.
                        k_idx = torch.arange(seq_k, device=device)
                        out_of_window = ((seq_k - 1) - k_idx).abs() > win  # (seq_k,)
                        per_head = torch.zeros(n_h, 1, seq_k, device=device, dtype=dtype)
                        per_head[flagged_t] = torch.where(
                            out_of_window,
                            torch.tensor(neg_inf, dtype=dtype, device=device),
                            torch.zeros((), dtype=dtype, device=device),
                        )
                        return per_head.unsqueeze(0)  # (1, n_h, 1, seq_k)

                    key = (seq_q, seq_k, str(device), str(dtype))
                    if key in cache:
                        return cache[key]
                    # Prefill path: build the full (seq_q, seq_k) grid.  Query
                    # positions are the trailing seq_q indices of a seq_k-long
                    # KV cache.
                    q_idx = torch.arange(seq_k - seq_q, seq_k, device=device)
                    k_idx = torch.arange(seq_k, device=device)
                    # Mask a key position when it is OUTSIDE the local window OR
                    # STRICTLY IN THE FUTURE of the query (k > q).  The future
                    # term makes the bias self-causal: when HuggingFace passes
                    # an existing causal mask this is a no-op (adding -inf to an
                    # already -inf entry), but when the attention impl is called
                    # with ``attention_mask=None`` (SDPA/flash fast paths build
                    # causality internally and hand the module no additive mask)
                    # the window bias is the ONLY mask a flagged head sees — and
                    # without the future term a flagged head could attend to
                    # tokens ahead of it within ±w, breaking causality.
                    out_of_window = (
                        ((q_idx[:, None] - k_idx[None, :]).abs() > win)
                        | (k_idx[None, :] > q_idx[:, None])
                    )  # (seq_q, seq_k)
                    per_head = torch.zeros(n_h, seq_q, seq_k, device=device, dtype=dtype)
                    per_head[flagged_t] = torch.where(
                        out_of_window, torch.tensor(neg_inf, dtype=dtype, device=device),
                        torch.zeros((), dtype=dtype, device=device),
                    )
                    bias = per_head.unsqueeze(0)  # (1, n_h, seq_q, seq_k)
                    cache[key] = bias
                    return bias

                def _hook(module, args, kwargs):
                    # hidden_states may be the first positional arg or a kwarg
                    if args:
                        hidden_states = args[0]
                    else:
                        hidden_states = kwargs.get("hidden_states")
                    if hidden_states is None:
                        return args, kwargs

                    batch, seq_q = hidden_states.shape[:2]
                    device = hidden_states.device
                    dtype = hidden_states.dtype

                    # Infer seq_k from the existing attention mask if present;
                    # fall back to seq_q for the non-cached case.
                    existing_mask = None
                    if len(args) > 1:
                        existing_mask = args[1]
                    else:
                        existing_mask = kwargs.get("attention_mask")

                    if existing_mask is not None and existing_mask.dim() >= 2:
                        seq_k = existing_mask.shape[-1]
                    else:
                        seq_k = seq_q

                    bias = _bias_for(seq_q, seq_k, device, dtype)
                    if batch != 1:
                        bias = bias.expand(batch, -1, -1, -1)

                    combined = (existing_mask + bias) if existing_mask is not None else bias
                    if len(args) > 1:
                        return (args[0], combined) + args[2:], kwargs
                    kwargs = dict(kwargs, attention_mask=combined)
                    return args, kwargs

                return _hook

            attn_module = model.model.layers[layer_idx].self_attn
            try:
                handle = attn_module.register_forward_pre_hook(
                    _make_pre_hook(flagged_mask_np, n_heads, window), with_kwargs=True
                )
            except Exception:
                # A failure partway through must NOT leak the hooks already
                # installed on earlier layers onto the shared client (an
                # uncaught partial install would silently bias every subsequent
                # forward pass).  Remove what we installed, then re-raise.
                for h in handles:
                    try:
                        h.remove()
                    except Exception:  # pragma: no cover - defensive
                        pass
                self.last_masked_heads = {}
                raise
            handles.append(handle)

        self.last_masked_heads = masked_heads
        return handles
