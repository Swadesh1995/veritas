"""InferencePipeline: end-to-end VERITAS inference stack.

Connects the inference layers of the VERITAS framework in a single call:

  Layer 1 (Pre-Generation)   : knowledge boundary check → abstention
  Layer 2 (Generation-Time)  : SinkTrack BOS anchoring + ART head replacement
  Layer 3 (Post-Generation)  : FLaG detection + HART attribution + PEG verification

Layer 0 (SFT) and Layer 4 (Policy Optimisation) are training-time components
and are not part of the inference pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from veritas.core.types import Response
from veritas.layer1_pregen.abstention import AbstentionPolicy
from veritas.layer2_gentime.art import ART
from veritas.layer2_gentime.sinktrack import SinkTrack
from veritas.layer3_postgen.flag import FLaG
from veritas.layer3_postgen.hart import HART, AttributionResult
from veritas.layer3_postgen.peg import PeerElicitationGame


@dataclass
class PipelineResult:
    """Full result of one InferencePipeline.run() call."""
    query: str
    response: Response | None          # None when abstained
    abstained: bool = False
    abstain_reason: str | None = None
    # Layer 3 outputs
    hallucination_score: float = 0.0   # FLaG score ∈ [0, 1]
    hallucination_group: int = -1      # FLaG group id
    peg_score: float = 0.0             # PEG PMI reward
    attribution: AttributionResult | None = None
    # Metadata
    layer2_used_sinktrack: bool = False
    layer2_uniform_heads: list[int] = field(default_factory=list)


class InferencePipeline:
    """End-to-end inference pipeline wiring all four VERITAS layers.

    Usage::

        from veritas.core.llm_client import LocalTransformersLLMClient, GEMMA3_DIR
        from veritas.pipeline import InferencePipeline

        client = LocalTransformersLLMClient()               # SmolLM2-135M (default)
        # client = LocalTransformersLLMClient(str(GEMMA3_DIR))  # Gemma-3-270M
        pipeline = InferencePipeline(client)
        result = pipeline.run("What is the capital of France?")
        print(result.response.text, result.hallucination_score)
    """

    def __init__(
        self,
        client,
        *,
        abstention_threshold: float = 0.3,
        abstain_reward: float = 0.5,
        sinktrack_enabled: bool = True,
        art_enabled: bool = True,
        art_window: int = 3,
        art_entropy_threshold: float = 0.8,
        flag: FLaG | None = None,
        hart: HART | None = None,
        peg_n_peers: int = 2,
        use_real_patching: bool = True,
    ) -> None:
        self.client = client
        self.use_real_patching = use_real_patching

        # Layer 1
        self._abstention = AbstentionPolicy(
            threshold=abstention_threshold,
            abstain_reward=abstain_reward,
        )

        # Layer 2
        self._sinktrack = SinkTrack() if sinktrack_enabled else None
        self._art = ART(window_size=art_window) if art_enabled else None
        self._art_entropy_threshold = art_entropy_threshold

        # Layer 3
        hidden_dim = getattr(client, "hidden_dim", 64)
        self._flag = flag or FLaG(hidden_dim=hidden_dim)
        self._hart = hart or HART()
        self._peg = PeerElicitationGame(n_peers=peg_n_peers)

    # ------------------------------------------------------------------
    def run(self, query: str, context: str = "") -> PipelineResult:
        """Run the full inference pipeline for a single query.

        Args:
            query:   The user's question or prompt.
            context: Optional grounding context (used by SinkTrack).

        Returns:
            PipelineResult with response, hallucination score, and attribution.
        """
        # ---- Layer 1: Pre-Generation ----
        should_abstain = self._abstention.should_abstain(query, self.client)
        if should_abstain:
            return PipelineResult(
                query=query,
                response=None,
                abstained=True,
                abstain_reason="below_knowledge_boundary",
            )

        # ---- Layer 2: Generation-Time ----
        layer2_sinktrack_used = False
        layer2_uniform_heads: list[int] = []
        art_handles: list = []

        if self._art is not None:
            # Profile attention on the query to find uniform heads
            attn_weights = self.client.get_attention_weights(query)
            # Check shallow layers (first half) as ART paper targets these
            n_shallow = max(1, attn_weights.shape[0] // 2)
            shallow_attn = attn_weights[:n_shallow]
            mean_attn = shallow_attn.mean(axis=0)  # (n_heads, S, S)
            layer2_uniform_heads = self._art.identify_uniform_heads(
                mean_attn, self._art_entropy_threshold
            )
            # Apply local-window mask hooks to flagged heads before generation
            if layer2_uniform_heads and hasattr(self.client, "model"):
                art_handles = self._art.apply_to_model(
                    self.client.model, shallow_attn
                )

        try:
            if self._sinktrack is not None and context:
                # Anchor BOS with context and generate with KV override
                kv_override = self._sinktrack.prefill_from_client(
                    self.client, query, context
                )
                response = self.client.generate_with_kv_override(query, kv_override)
                layer2_sinktrack_used = True
            else:
                response = self.client.generate(query)
        finally:
            # Always remove ART hooks — even if generation raises
            for h in art_handles:
                h.remove()

        # ---- Layer 3: Post-Generation Verification ----
        hidden = self.client.get_hidden_states(response.text)
        hal_score, hal_group = self._flag.detect(hidden)

        # HART attribution
        tokens = response.text.split()
        if len(tokens) == 0:
            tokens = [response.text or "<empty>"]

        # Per-token hidden states for HART (use layer-wise if available)
        token_hiddens = self._get_token_hiddens(response.text, len(tokens))
        hal_scores_per_token = np.array([hal_score] * len(tokens))

        attribution = self._hart.trace(
            tokens,
            token_hiddens,
            hal_scores_per_token,
            client=self.client if self.use_real_patching else None,
        )

        # PEG verification
        peer_response = self.client.generate(query, temperature=1.2).text
        peg_score = self._peg.compute_pmi_reward(response.text, peer_response, self.client)

        return PipelineResult(
            query=query,
            response=response,
            abstained=False,
            hallucination_score=hal_score,
            hallucination_group=hal_group,
            peg_score=peg_score,
            attribution=attribution,
            layer2_used_sinktrack=layer2_sinktrack_used,
            layer2_uniform_heads=layer2_uniform_heads,
        )

    def _get_token_hiddens(self, text: str, n_tokens: int) -> np.ndarray:
        """Get per-token hidden states as a (n_tokens, hidden_dim) array.

        If the client supports layer-wise extraction we use the last layer;
        otherwise we replicate the mean-pooled state for each token position.
        """
        hidden_dim = getattr(self.client, "hidden_dim", 64)
        # Try to get token-level states via forward pass
        if hasattr(self.client, "_forward"):
            try:
                out = self.client._forward(text)
                last_layer = out.hidden_states[-1]  # (1, seq, hidden)
                hs = last_layer[0].detach().cpu().float().numpy()  # (seq, hidden)
                # Align to token count (tokenizer may split differently)
                if hs.shape[0] >= n_tokens:
                    return hs[:n_tokens]
                # Pad by repeating last state
                pad = np.tile(hs[-1:], (n_tokens - hs.shape[0], 1))
                return np.vstack([hs, pad])
            except (AttributeError, IndexError, RuntimeError):
                pass
        # Fallback: replicate mean-pooled state
        mean_h = self.client.get_hidden_states(text)
        return np.tile(mean_h, (n_tokens, 1))
