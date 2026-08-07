"""Tests for Layer 2 (Generation-Time): SinkTrack + ART."""
from __future__ import annotations

import math

import numpy as np
import pytest

from veritas.layer2_gentime.art import ART
from veritas.layer2_gentime.sinktrack import (
    SinkTrack,
    cross_attention_single,
)

_NEG_INF = -1e9


# ---------------------------------------------------------------------------
# SinkTrack
# ---------------------------------------------------------------------------

class TestSinkTrack:
    def test_anchor_bos_same_shape(self, random_hiddens: np.ndarray):
        st = SinkTrack()
        h_context = np.random.default_rng(1).standard_normal((5, len(random_hiddens)))
        h_anchored = st.anchor_bos(random_hiddens, h_context)
        assert h_anchored.shape == random_hiddens.shape

    def test_anchor_bos_differs_from_original(self, random_hiddens: np.ndarray):
        """Anchoring must change the BOS representation (unless context is trivial)."""
        st = SinkTrack()
        h_context = np.random.default_rng(99).standard_normal((5, len(random_hiddens)))
        h_anchored = st.anchor_bos(random_hiddens, h_context)
        # With random non-trivial context, anchored ≠ original
        assert not np.allclose(h_anchored, random_hiddens)

    def test_anchor_bos_single_context_token(self, random_hiddens: np.ndarray):
        """Single context token (1D) should be handled."""
        st = SinkTrack()
        h_context = np.random.default_rng(2).standard_normal(len(random_hiddens))
        h_anchored = st.anchor_bos(random_hiddens, h_context)
        assert h_anchored.shape == random_hiddens.shape

    def test_update_kv_cache_adds_bos(self, random_hiddens: np.ndarray):
        st = SinkTrack()
        cache = {"key": "value"}
        new_cache = st.update_kv_cache(cache, random_hiddens)
        assert "bos" in new_cache
        np.testing.assert_array_equal(new_cache["bos"], random_hiddens)

    def test_update_kv_cache_does_not_mutate_original(self, random_hiddens: np.ndarray):
        st = SinkTrack()
        cache = {}
        st.update_kv_cache(cache, random_hiddens)
        assert "bos" not in cache  # original unchanged

    def test_prefill_returns_updated_cache(self, random_hiddens: np.ndarray):
        st = SinkTrack()
        h_context = np.random.default_rng(3).standard_normal((4, len(random_hiddens)))
        cache = st.prefill(random_hiddens, h_context)
        assert "bos" in cache

    def test_cross_attention_output_shape(self):
        d = 32
        h_bos = np.random.default_rng(0).standard_normal(d)
        h_ctx = np.random.default_rng(1).standard_normal((6, d))
        out = cross_attention_single(h_bos, h_ctx)
        assert out.shape == (d,)

    def test_cross_attention_weights_sum_to_one(self):
        """The attention output must lie in the convex hull of the context rows.

        With ``h_ctx = np.eye(d)[:4]`` (four standard-basis rows), the softmax
        of the attention scores is a probability distribution, so the output
        vector must have (a) each entry in [0, 1], and (b) the entries of the
        first four components summing to exactly 1 (the weights themselves).
        """
        d = 16
        h_bos = np.ones(d)
        h_ctx = np.eye(d)[:4]
        out = cross_attention_single(h_bos, h_ctx)
        # First four entries are the softmax weights over context rows.
        weights = out[:4]
        assert np.all(weights >= -1e-9)
        assert np.all(weights <= 1.0 + 1e-9)
        assert abs(float(weights.sum()) - 1.0) < 1e-9
        # Remaining components are zero — h_ctx has no support there.
        assert np.all(np.abs(out[4:]) < 1e-9)


# ---------------------------------------------------------------------------
# ART
# ---------------------------------------------------------------------------

class TestART:
    def test_local_mask_shape(self):
        art = ART(window_size=2)
        mask = art.build_local_mask(seq_len=5)
        assert mask.shape == (5, 5)

    def test_local_mask_diagonal_is_zero(self):
        """Token always attends to itself."""
        art = ART(window_size=1)
        mask = art.build_local_mask(seq_len=6)
        for i in range(6):
            assert mask[i, i] == 0.0

    def test_local_mask_outside_window_is_neg_inf(self):
        art = ART(window_size=1)
        mask = art.build_local_mask(seq_len=5)
        # Token 0 cannot attend to token 3 (distance 3 > window 1)
        assert mask[0, 3] <= _NEG_INF * 0.99

    def test_local_mask_inside_window_is_zero(self):
        art = ART(window_size=2)
        mask = art.build_local_mask(seq_len=10)
        # Token 5 can attend to tokens 3-7
        for j in range(3, 8):
            assert mask[5, j] == 0.0

    def test_apply_local_attention_output_shape(self):
        art = ART(window_size=2)
        S, d = 8, 16
        rng = np.random.default_rng(0)
        Q = rng.standard_normal((S, d))
        K = rng.standard_normal((S, d))
        V = rng.standard_normal((S, d))
        out = art.apply_local_attention(Q, K, V)
        assert out.shape == (S, d)

    def test_identify_uniform_heads_detects_uniform(self):
        """A head with uniform attention weights should be flagged."""
        art = ART()
        S = 8
        # Uniform attention: equal weights for all tokens
        uniform_weights = np.ones((3, S, S)) / S
        flagged = art.identify_uniform_heads(uniform_weights, entropy_threshold=0.8)
        assert len(flagged) == 3

    def test_identify_uniform_heads_spares_peaked(self):
        """A head attending only to position 0 should not be flagged."""
        art = ART()
        S = 8
        peaked = np.zeros((1, S, S))
        peaked[0, :, 0] = 1.0  # all tokens attend only to position 0
        flagged = art.identify_uniform_heads(peaked, entropy_threshold=0.8)
        assert len(flagged) == 0

    def test_replace_head_same_shape(self):
        art = ART(window_size=3)
        S, d = 6, 32
        rng = np.random.default_rng(5)
        Q = rng.standard_normal((S, d))
        K = rng.standard_normal((S, d))
        V = rng.standard_normal((S, d))
        out = art.replace_head(Q, K, V)
        assert out.shape == (S, d)
