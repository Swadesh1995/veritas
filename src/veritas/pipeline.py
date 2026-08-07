"""InferencePipeline: end-to-end VERITAS inference stack.

Connects the inference layers of the VERITAS framework in a single call:

  Layer 1 (Pre-Generation)   : knowledge boundary check → abstention
  Layer 2 (Generation-Time)  : SinkTrack BOS anchoring + ART head replacement
  Layer 3 (Post-Generation)  : FLaG detection + HART attribution + PEG verification

Layer 0 (SFT) and Layer 4 (Policy Optimisation) are training-time components
and are not part of the inference pipeline.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from veritas.core.types import Response
from veritas.layer1_pregen.abstention import AbstentionPolicy
from veritas.layer2_gentime.art import ART
from veritas.layer2_gentime.sinktrack import SinkTrack
from veritas.layer3_postgen.flag import FLaG
from veritas.layer3_postgen.hart import HART, AttributionResult
from veritas.layer3_postgen.peg import PeerElicitationGame

_log = logging.getLogger(__name__)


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
    # Heads ART actually masked (union across shallow layers, deduped/sorted).
    # When the client has no `.model` (mocks/remote), this holds the pre-hoc
    # shallow-mean estimate instead and `layer2_art_applied` is False.
    layer2_uniform_heads: list[int] = field(default_factory=list)
    layer2_art_applied: bool = False   # True iff ART hooks were actually registered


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
        sinktrack_enabled: bool = False,
        art_enabled: bool = True,
        art_window: int = 3,
        art_entropy_threshold: float = 0.8,
        flag: FLaG | None = None,
        hart: HART | None = None,
        peg_n_peers: int = 2,
        use_real_patching: bool = True,
    ) -> None:
        """InferencePipeline default configuration.

        ``sinktrack_enabled`` defaults to ``False`` starting with the small-
        model recalibration: at 135M/270M SinkTrack REVERSES the log-prob
        delta on both TruthfulQA and TriviaQA
        (see ``docs/veritas_claims_vs_measured_metrics.md``).  The module
        remains available as an opt-in diagnostic (``sinktrack_enabled=True``)
        so we can reproduce the reversal finding; do NOT enable it in the
        default inference stack.
        """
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
            # Pre-hoc estimate (mean over shallow layers) — only used to decide
            # WHETHER to attempt masking.  The heads actually masked are
            # re-identified per layer inside apply_to_model and reported below,
            # so the metadata describes what was applied, not this estimate.
            candidate_uniform_heads = self._art.identify_uniform_heads(
                mean_attn, self._art_entropy_threshold
            )
            # Apply local-window mask hooks to flagged heads before generation
            if candidate_uniform_heads:
                if hasattr(self.client, "model"):
                    art_handles = self._art.apply_to_model(
                        self.client.model,
                        shallow_attn,
                        entropy_threshold=self._art_entropy_threshold,
                    )
                    # Report the union of per-layer heads ART actually masked
                    # (deduped, sorted) and set the applied flag based on
                    # whether any hook was registered — not merely on the
                    # pre-hoc estimate having been non-empty.
                    masked = self._art.last_masked_heads
                    layer2_uniform_heads = sorted(
                        {h for heads in masked.values() for h in heads}
                    )
                    layer2_art_applied = len(art_handles) > 0
                    if not layer2_art_applied:
                        _log.warning(
                            "ART's shallow-mean estimate flagged %d head(s) but "
                            "per-layer re-identification masked none; no hooks "
                            "were registered.",
                            len(candidate_uniform_heads),
                        )
                else:
                    # Protocol-only clients (mocks, remote APIs) can't accept
                    # forward hooks — surface this so callers don't mistake
                    # identified heads for masked ones.
                    layer2_art_applied = False
                    layer2_uniform_heads = list(candidate_uniform_heads)
                    _log.warning(
                        "ART identified %d uniform head(s) but client %s "
                        "has no `.model` attribute; hooks were NOT applied.",
                        len(candidate_uniform_heads),
                        type(self.client).__name__,
                    )
            else:
                layer2_art_applied = False
        else:
            layer2_art_applied = False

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
        # Per-token hallucination score derived from the L2 norm of each
        # token's hidden state, then scaled by the sequence-level FLaG score.
        # Constant scores would collapse HART's Kadane span search to the
        # trivial "whole sequence" answer, so on a flat norm profile we fall
        # back to a *small deterministic centering* (positional taper) that
        # still lets Stage 1 return a non-degenerate span.
        per_token_norms = np.linalg.norm(token_hiddens, axis=-1)
        norm_range = per_token_norms.max() - per_token_norms.min()
        if norm_range < 1e-9:
            # Deterministic taper — highest weight in the middle third —
            # matches the empirical prior that hallucinated content most often
            # lands mid-response after a plausible-looking opener.
            n = len(tokens)
            taper = np.abs(np.arange(n) - (n - 1) / 2.0)
            taper = 1.0 - taper / max(taper.max(), 1.0)
            hal_scores_per_token = hal_score * (taper - taper.mean())
        else:
            centred = per_token_norms - per_token_norms.mean()
            hal_scores_per_token = hal_score * centred / (norm_range + 1e-9)

        attribution = self._hart.trace(
            tokens,
            token_hiddens,
            hal_scores_per_token,
            client=self.client if self.use_real_patching else None,
        )

        # PEG verification.  ``mean_pmi`` behaves per the PEG mode: in the
        # default ``mode='dola'`` it returns the single-model DoLa contrastive
        # log-prob and ``peg_n_peers`` is IGNORED (no peers are sampled); only
        # in legacy ``mode='peg'`` does it average PMI over ``peg_n_peers``
        # sampled peers.  The pipeline constructs ``PeerElicitationGame`` with
        # its default mode, so at 135M/270M this is the DoLa path.
        peg_score = self._peg.mean_pmi(response.text, query, self.client)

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
            layer2_art_applied=layer2_art_applied,
        )

    def _get_token_hiddens(self, text: str, n_tokens: int) -> np.ndarray:
        """Get per-token hidden states as a (n_tokens, hidden_dim) array.

        If the client supports layer-wise extraction we use the last layer;
        otherwise we replicate the mean-pooled state for each token position.
        """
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
