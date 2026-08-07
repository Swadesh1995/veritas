"""DoLa: Decoding by Contrasting Layers (arXiv:2309.03883).

DoLa is a training-free hallucination-mitigation lever that contrasts the
final-layer next-token distribution against an earlier "premature" layer's
distribution, per token.  Empirically, later layers concentrate factual
knowledge while earlier layers encode more surface-form / stylistic
patterns; the log-prob difference amplifies the factual signal.

Formal formulation (from the paper):
  final_layer  = L_N
  premature    = argmax_{k ∈ candidates}  JSD( softmax(logits[L_k]),
                                               softmax(logits[L_N]) )
  contrasted_logits = logits[L_N] − logits[L_premature]

The premature layer is chosen *dynamically per token* — the layer whose
distribution disagrees most with the final layer.  This is critical: a
single fixed early layer under-performs the adaptive choice by a wide
margin on TruthfulQA.

This module is the drop-in replacement for the amateur-pair PMI in PEG.
Where the old PEG needed a *second model* as the amateur (which is
refuted at the 135M/270M scale — SmolLM2 doesn't exhibit the required
"incoherence" gap vs Gemma), DoLa uses only the SINGLE policy model and
looks *within* it for the contrast.  This is the key scale property:
DoLa's cost is one extra forward-pass hook, not a second model load.

The public surface:
  * ``DoLaScorer.contrastive_logprob(text, context, client)`` — mean
    per-token log-prob of ``text`` under DoLa-contrasted logits; the
    drop-in replacement for PEG's PMI reward.
  * ``DoLaScorer.select_from_candidates`` — replaces PEG's arg-max over
    PMI with an arg-max over DoLa contrastive log-prob; the multiple-
    choice accuracy path in ``run_arc`` uses this.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Log-space floor used when clamping DoLa-contrasted tail log-probs to a finite
# value (≈ -69).  Exposed at module scope so the degeneracy guard can recognise
# a candidate whose tail has collapsed entirely onto this sentinel.
NEG_FLOOR = float(np.log(1e-30))

# Spread (max − min) of per-candidate DoLa scores below which the scores are
# treated as carrying NO discriminative signal.  When every candidate scores
# identically, ``np.argmax`` silently returns index 0 — which on any dataset
# whose gold answer sits at index 0 (e.g. TruthfulQA-MC1) manufactures a
# spurious 100% accuracy.  The Gemma-3-270M ``DoLa=1.0`` degeneracy was exactly
# this: poorly-differentiated layers pushed every contrasted tail below the
# floor, so ``select_from_candidates`` always returned index 0, coinciding with
# the gold index.  This guard makes that collapse observable to callers.
DEGENERACY_ABS_TOL = 1e-6


def argmax_with_degeneracy_check(scores) -> tuple[int, dict]:
    """Arg-max over candidate scores, flagging a degenerate (no-signal) tie.

    Returns ``(index, meta)`` where ``meta['degenerate']`` is True when the
    scores carry no usable discriminative signal:

      * fewer than two candidates, or
      * no finite scores at all, or
      * the finite score spread is within ``DEGENERACY_ABS_TOL`` (all equal), or
      * every finite score sits on the ``NEG_FLOOR`` clamp sentinel, or
      * every score is the ``0.0`` empty-token fallback.

    ``index`` is still the plain arg-max (index 0 on a full tie) so existing
    call-sites that ignore ``meta`` keep their old behaviour — but callers that
    care about integrity MUST treat a degenerate pick as a *non-decision*.
    Crediting the index-0 fallback as a correct answer is the precise failure
    this guard exists to prevent.
    """
    arr = np.asarray(list(scores), dtype=float)
    n = int(arr.size)
    if n == 0:
        return 0, {
            "degenerate": True,
            "reason": "no_candidates",
            "score_spread": 0.0,
            "n_candidates": 0,
            "all_neg_floor": False,
            "all_zero": False,
        }
    finite = arr[np.isfinite(arr)]
    spread = float(finite.max() - finite.min()) if finite.size else 0.0
    all_floor = bool(finite.size and np.all(np.isclose(finite, NEG_FLOOR, atol=1e-3)))
    all_zero = bool(np.all(arr == 0.0))
    if finite.size == 0:
        idx = 0
    else:
        idx = int(np.nanargmax(arr))
    if n < 2:
        reason = "single_candidate"
    elif finite.size == 0:
        reason = "all_non_finite"
    elif all_floor:
        reason = "all_neg_floor"
    elif all_zero:
        reason = "all_zero"
    elif spread <= DEGENERACY_ABS_TOL:
        reason = "constant_scores"
    else:
        reason = None
    return idx, {
        "degenerate": reason is not None,
        "reason": reason,
        "score_spread": spread,
        "n_candidates": n,
        "all_neg_floor": all_floor,
        "all_zero": all_zero,
    }


@dataclass
class DoLaConfig:
    """Configuration for DoLa layer-contrast decoding.

    Attributes:
        candidate_layers:   Layer indices considered as "premature".  When
            ``None`` we auto-select the earlier half of the model
            (excluding layer 0 and the last two layers).  On SmolLM2-135M
            (30 layers) this gives roughly [1..14]; on Gemma-3-270M
            (30 layers) similarly.
        relative_top:       Only consider positions where the final layer
            already assigns non-trivial probability mass (top-p filter).
            Prevents the contrast from being dominated by tokens both
            layers regard as impossible.  Default 0.1 (top-10% mass).
        alpha:              Interpolation weight on the contrastive term.
            ``final_logits + alpha * (final_logits - premature_logits)``.
            Default 1.0 matches the paper's canonical formulation.
    """
    candidate_layers: list[int] | None = None
    relative_top: float = 0.1
    alpha: float = 1.0


class DoLaScorer:
    """Layer-contrast scorer.

    Requires a client exposing ``model``, ``tokenizer``, and ``device`` —
    ``LocalTransformersLLMClient`` matches this contract.  Mock clients
    fall back to their vanilla ``log_prob`` (with an explicit ``degraded``
    marker on returned metadata).
    """

    def __init__(self, config: DoLaConfig | None = None) -> None:
        self.config = config or DoLaConfig()

    # ------------------------------------------------------------------
    @staticmethod
    def _final_norm(model):
        """Locate the model's final pre-lm_head norm (RMSNorm/LayerNorm).

        DoLa's logit lens must project every premature layer's hidden state
        through the SAME final norm the model applies before its lm_head —
        the paper's early-exit projection is ``lm_head(final_norm(h_k))``, not
        ``lm_head(h_k)``.  Skipping the norm feeds the raw (pre-norm) residual
        stream — which lives at a different scale than the head was trained on —
        into the head, producing an off-manifold distribution whose JSD against
        the final layer saturates at ln(2) (disjoint support).  That saturation
        is exactly the Gemma-3-270M ``DoLa=1.0`` degeneracy: every contrasted
        tail collapsed onto the floor, so ``select_from_candidates`` fell back
        to index 0.

        Both in-scope models expose the final norm at ``model.model.norm``
        (llama for SmolLM2-135M, gemma3_text for Gemma-3-270M).  Returns
        ``None`` if no such module is found, in which case the caller keeps the
        legacy (norm-free) projection rather than crashing.
        """
        inner = getattr(model, "model", None)
        norm = getattr(inner, "norm", None)
        if norm is not None:
            return norm
        # Fallback probes for less common layouts.
        norm = getattr(model, "norm", None)
        if norm is not None:
            return norm
        return None

    # ------------------------------------------------------------------
    def _pick_candidate_layers(self, n_layers: int) -> list[int]:
        if self.config.candidate_layers is not None:
            return [k for k in self.config.candidate_layers if 0 < k < n_layers - 1]
        # Default: skip layer 0 (input embeddings) and the last two layers.
        lo, hi = 1, max(2, n_layers - 2)
        # Use every other layer to bound the JSD computation cost.
        return list(range(lo, hi, 2))

    # ------------------------------------------------------------------
    def contrastive_logits(
        self,
        client,
        full_text: str,
        *,
        apply_relative_top: bool = False,
        return_jsd: bool = False,
    ):
        """Compute DoLa-contrasted logits for every position in ``full_text``.

        Returns a torch tensor of shape (seq_len, vocab).  When ``return_jsd``
        is True, returns ``(contrasted, per_position_jsd)`` where
        ``per_position_jsd`` is the per-position (seq_len,) max JSD between the
        chosen premature layer and the final layer.  The caller restricts this
        to the ANSWER-TAIL positions for the B2 layer-differentiation gate — a
        low tail JSD means shallow and final layers barely disagree on the
        answer tokens, so the contrast injects noise rather than signal (the
        ≤270M MC failure mode) and the caller should fall back to vanilla
        scoring.

        Raises ``AttributeError`` if the client lacks the required transformer
        surface — callers should catch and fall back to vanilla scoring.

        ``apply_relative_top`` gates the paper's ``relative_top`` top-p vocab
        mask.  That mask is a GENERATION-time device: it prunes low-probability
        next-token candidates so DoLa doesn't amplify noise while *decoding*.
        When SCORING a fixed candidate string (``contrastive_logprob``) it is
        actively harmful — a target token that falls below the final layer's
        top-p is forced to the ~-69 floor regardless of its DoLa-contrasted
        probability, distorting the ranking across candidates.  It therefore
        defaults to ``False`` (scoring-safe); pass ``True`` only on a
        generation path.
        """
        import torch

        tokenizer = client.tokenizer
        device = client.device
        inputs = tokenizer(full_text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = client.model(
                **inputs,
                output_hidden_states=True,
                output_attentions=False,
            )
        # ``out.hidden_states`` is a tuple of length n_layers + 1 (index 0 is
        # the input embedding, index -1 is the final layer's output).  We
        # project every layer's hidden states through the LM head — the
        # standard weight-tied lm_head is a Linear that maps hidden_dim →
        # vocab_size.  This is the same projection ``model.generate`` uses
        # for the final layer, so the numerical scale matches.
        lm_head = client.model.get_output_embeddings()
        # lm_head weights may live on the same or a different device than
        # hidden states; we keep everything on the model's device.
        # Project every candidate + final layer.
        hs = out.hidden_states  # tuple of (1, seq, hidden)
        n_layers = len(hs) - 1  # exclude input embedding
        final_layer_h = hs[-1]  # (1, seq, hidden)
        # Numerical: upcast to fp32 before log_softmax to avoid MPS fp16
        # underflow (same reason as the SFT trainer's upcast).
        final_logits = lm_head(final_layer_h.float())  # (1, seq, vocab)
        final_log_probs = torch.log_softmax(final_logits[0], dim=-1)  # (seq, vocab)

        candidate_ids = self._pick_candidate_layers(n_layers)
        if not candidate_ids:
            # No valid premature layer — degrade to the final layer alone.
            # The normal path below returns UNNORMALISED logit-space values
            # (``final_log_probs + alpha*(…)``) that the caller renormalises
            # with a single ``log_softmax``.  Returning ``final_log_probs``
            # here instead would be double-normalised by that same caller
            # (``log_softmax(log_softmax(·))``), squashing the distribution and
            # distorting the score.  Return the RAW final logits so the caller's
            # single ``log_softmax`` reproduces ``final_log_probs`` exactly.
            final_logits_seq = final_logits[0]  # (seq, vocab), pre-softmax
            if return_jsd:
                import torch as _torch
                return final_logits_seq, _torch.zeros(final_logits_seq.shape[0])
            return final_logits_seq

        # Compute per-token JSD against final; pick per-token argmax layer.
        # Every premature layer's hidden state is the RAW (pre-norm) residual
        # stream — unlike ``final_layer_h`` (``hs[-1]``), which the model has
        # already passed through its final norm.  To place both on the SAME
        # manifold the lm_head was trained on, we apply that final norm to each
        # premature layer before projecting (the paper's early-exit logit lens).
        # Without this the raw residual is off-scale for the head and the JSD
        # saturates at ln(2), collapsing the contrast (the Gemma-3-270M
        # ``DoLa=1.0`` degeneracy).  ``final_norm`` is None only for exotic
        # layouts, in which case we fall back to the legacy norm-free projection.
        final_norm = self._final_norm(client.model)
        cand_log_probs = []  # list of (seq, vocab)
        for k in candidate_ids:
            layer_h = hs[k].float()  # (1, seq, hidden)
            if final_norm is not None:
                layer_h = final_norm(layer_h)  # match final-layer manifold
            layer_logits = lm_head(layer_h)  # (1, seq, vocab)
            cand_log_probs.append(torch.log_softmax(layer_logits[0], dim=-1))
        cand_stack = torch.stack(cand_log_probs, dim=0)  # (K, seq, vocab)

        # Compute JSD per (candidate, position) — we implement it in torch
        # to avoid a numpy round-trip on large vocabs.
        p = torch.exp(final_log_probs.unsqueeze(0))          # (1, seq, vocab)
        q = torch.exp(cand_stack)                            # (K, seq, vocab)
        m = 0.5 * (p + q)
        log_m = torch.log(m.clamp_min(1e-30))
        kl_pm = torch.sum(p * (final_log_probs.unsqueeze(0) - log_m), dim=-1)
        kl_qm = torch.sum(q * (cand_stack - log_m), dim=-1)
        jsd = 0.5 * (kl_pm + kl_qm)                          # (K, seq)
        picked = torch.argmax(jsd, dim=0)                    # (seq,)
        # Per-POSITION max JSD (across candidate layers) → the B2 layer-
        # differentiation signal.  We return the full per-position vector (not a
        # scalar) so the caller can restrict it to the ANSWER-TAIL positions that
        # actually determine the DoLa ranking; maxing over the whole
        # question+context here would let shared prompt tokens drive the gate.
        per_position_max_jsd = jsd.max(dim=0).values.detach().cpu()  # (seq,)

        # Gather the picked layer's log-probs per position.
        # Expand ``picked`` to (1, seq, vocab) and gather along dim 0.
        idx = picked.view(1, -1, 1).expand(1, cand_stack.shape[1], cand_stack.shape[2])
        picked_log_probs = cand_stack.gather(0, idx).squeeze(0)  # (seq, vocab)

        # DoLa contrast — top-p filter on the final layer.
        # (Positions where the final layer is highly uncertain are
        # dominated by noise in the contrast; the paper's ``relative_top``
        # filters them out by masking to -inf.)  Only applied on generation
        # paths — see ``apply_relative_top`` in the docstring.
        contrasted = final_log_probs + self.config.alpha * (
            final_log_probs - picked_log_probs
        )
        if apply_relative_top and 0.0 < self.config.relative_top < 1.0:
            # Keep only the top-p vocab entries per position (by the final
            # layer's own probability).
            final_probs = torch.exp(final_log_probs)
            top_thresh = final_probs.max(dim=-1, keepdim=True).values * self.config.relative_top
            mask = final_probs >= top_thresh
            neg_inf = torch.finfo(contrasted.dtype).min / 2
            contrasted = torch.where(mask, contrasted, torch.full_like(contrasted, neg_inf))

        if return_jsd:
            return contrasted, per_position_max_jsd
        return contrasted  # (seq, vocab)

    # ------------------------------------------------------------------
    def contrastive_logprob(
        self,
        text: str,
        context: str,
        client,
    ) -> float:
        """Mean per-token log-prob of ``text`` given ``context`` under DoLa.

        Drop-in replacement for ``client.log_prob(text, context)`` — but
        the log-probs are scored under DoLa-contrasted logits, so a
        factually-strong candidate that peaks late in the model scores
        higher than under vanilla decoding.

        Falls back to ``client.log_prob`` for clients lacking the required
        transformer surface (mocks, remote APIs).
        """
        score, _jsd = self._contrastive_logprob_impl(text, context, client, want_jsd=False)
        return score

    def contrastive_logprob_and_jsd(
        self,
        text: str,
        context: str,
        client,
    ) -> tuple[float, float]:
        """``(contrastive_logprob, max_jsd)`` for the B2 layer-differentiation gate.

        ``max_jsd`` is the maximum per-token Jensen-Shannon divergence between
        the chosen premature layer and the final layer over the scored tail.
        A low value means the shallow/final layers barely disagree, so the DoLa
        contrast injects noise rather than signal — the caller should fall back
        to vanilla scoring for that question.  Returns ``jsd = 0.0`` on the
        vanilla fallback path (mock/remote client), which the gate reads as
        "not differentiated" so it never credits a non-DoLa score as DoLa.
        """
        return self._contrastive_logprob_impl(text, context, client, want_jsd=True)

    def _contrastive_logprob_impl(
        self,
        text: str,
        context: str,
        client,
        *,
        want_jsd: bool,
    ) -> tuple[float, float]:
        import torch

        if not hasattr(client, "model") or not hasattr(client, "tokenizer"):
            return float(client.log_prob(text, context)), 0.0

        full = (context + " " + text) if context else text
        try:
            contrasted, per_position_jsd = self.contrastive_logits(
                client, full, return_jsd=True
            )
        except (AttributeError, RuntimeError):
            return float(client.log_prob(text, context)), 0.0

        # Normalise per-position (log_softmax) — the DoLa contrast is a
        # logit-space transformation, so we must renormalise to get a valid
        # log-prob distribution back.
        contrasted = torch.log_softmax(contrasted, dim=-1)

        # Extract the target-token log-probs on the tail of the sequence.
        tokenizer = client.tokenizer
        device = client.device
        inputs = tokenizer(full, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"][0]
        token_lps = contrasted[:-1].gather(
            1, input_ids[1:].unsqueeze(1)
        ).squeeze(1)  # (seq-1,)

        text_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        n = int(text_ids.numel())
        if n == 0 or token_lps.numel() == 0:
            return 0.0, 0.0
        # B2 gate: the layer-differentiation signal must come from the ANSWER
        # TAIL, not the shared question/context.  ``per_position_jsd`` is per
        # input position (length seq) and is aligned with ``contrasted``.  The
        # scored answer tokens are ``input_ids[-n:]`` (contrasted positions
        # ``seq-1-n .. seq-2``, since ``token_lps = contrasted[:-1]`` predicts
        # ``input_ids[t+1]`` from position ``t``).  The JSD that drives those
        # predictions therefore lives at ``per_position_jsd[-(n+1):-1]`` — NOT
        # ``[-n:]``, which is shifted +1 (it drops the first answer token's
        # position and includes the post-answer position, so for single-token
        # MC answers it gates on a completely irrelevant position).
        try:
            tail_jsd = per_position_jsd[-(n + 1):-1]
            answer_max_jsd = float(tail_jsd.max().detach().cpu()) if tail_jsd.numel() else 0.0
        except Exception:  # pragma: no cover - defensive
            answer_max_jsd = 0.0
        # Tokens outside the ``relative_top`` window are masked to
        # ``finfo.min/2`` in ``contrastive_logits`` — a large *finite* negative
        # (≈ -1.7e38 on fp32) that behaves like -inf under arg-max but
        # overflows a mean-log-prob score to -inf when the emitted response
        # contains low-probability tokens.  Clamp both nan/inf and the
        # finfo-min sentinel to a finite floor so scoring already-emitted
        # strings stays finite.
        tail = token_lps[-n:]
        neg_floor = NEG_FLOOR  # ≈ -69
        tail = torch.nan_to_num(tail, nan=neg_floor, neginf=neg_floor, posinf=0.0)
        tail = torch.clamp(tail, min=neg_floor)
        return float(tail.mean().detach().cpu()), answer_max_jsd

    # ------------------------------------------------------------------
    def select_from_candidates(
        self,
        question: str,
        candidates: list[str],
        client,
    ) -> int:
        """Return the index of the highest-scoring candidate under DoLa.

        Drop-in for PEG's ``argmax(PMI(candidate_i, peer_j, client))`` in
        the MC-question path.  DoLa contrasts inside a single model and
        needs no peer, which is the recipe that survives the 135M/270M
        amateur-pair reversal.

        This is the *legacy* surface: it returns a bare arg-max and so, on a
        degenerate all-equal score vector, silently returns index 0.  Callers
        that must not credit a no-signal fallback as a real choice should use
        :meth:`select_from_candidates_checked` and inspect ``meta['degenerate']``.
        """
        idx, _meta = self.select_from_candidates_checked(question, candidates, client)
        return idx

    def select_from_candidates_checked(
        self,
        question: str,
        candidates: list[str],
        client,
    ) -> tuple[int, dict]:
        """Arg-max candidate index PLUS a degeneracy verdict.

        Returns ``(index, meta)`` where ``meta`` is the dict from
        :func:`argmax_with_degeneracy_check`.  When ``meta['degenerate']`` is
        True the DoLa contrast produced no discriminative signal across the
        candidates (constant scores, all clamped to the floor, or all the
        empty-token ``0.0`` fallback), and ``index`` is only the index-0
        arg-max fallback — it must NOT be scored as a correct answer.

        ``meta['scores']`` carries the raw per-candidate scores for logging.
        """
        scores = [self.contrastive_logprob(c, question, client) for c in candidates]
        idx, meta = argmax_with_degeneracy_check(scores)
        meta["scores"] = [float(s) for s in scores]
        return idx, meta

    def select_from_candidates_gated(
        self,
        question: str,
        candidates: list[str],
        client,
        *,
        jsd_threshold: float = 0.02,
    ) -> tuple[int, dict]:
        """B2 layer-differentiation-gated selection.

        Scores every candidate under the DoLa contrast AND records the maximum
        per-token JSD (layer-differentiation) each candidate exposed.  DoLa's
        premise — that shallow and final layers disagree enough for the
        contrast to carry factual signal — fails at ≤270M on closed-set MC,
        where subtracting an under-developed shallow layer injects noise and
        reverses accuracy.  This method routes each question to DoLa ONLY when
        the layers are differentiated (max JSD over the candidates ≥
        ``jsd_threshold``); otherwise it falls back to the VANILLA mean-per-
        token log-prob pick, which is the baseline and so cannot do worse.

        Returns ``(index, meta)`` where ``meta`` carries:
          * ``used_dola``   — True iff the DoLa contrast decided this pick.
          * ``max_jsd``     — the max layer JSD observed across candidates.
          * ``degenerate``  — from :func:`argmax_with_degeneracy_check` on the
            DoLa scores (still flagged even when DoLa was used).
          * ``fallback_reason`` — ``"low_jsd"`` / ``"degenerate"`` / ``None``.
          * ``scores`` / ``vanilla_scores`` — for logging.  ``vanilla_scores``
            is populated ONLY on the vanilla-fallback path (where it decided the
            pick); on the DoLa-decided path it is an empty list, since the
            vanilla baseline is not computed there.

        A degenerate DoLa score vector (constant / floor-collapsed) ALSO forces
        the vanilla fallback — combining the landed degeneracy guard with the
        differentiation gate so a no-signal DoLa pick is never credited.
        """
        dola_scores: list[float] = []
        jsds: list[float] = []
        for c in candidates:
            s, j = self.contrastive_logprob_and_jsd(c, question, client)
            dola_scores.append(float(s))
            jsds.append(float(j))
        max_jsd = max(jsds) if jsds else 0.0

        d_idx, dmeta = argmax_with_degeneracy_check(dola_scores)

        fallback_reason: str | None = None
        if dmeta.get("degenerate"):
            fallback_reason = "degenerate"
        elif max_jsd < jsd_threshold:
            fallback_reason = "low_jsd"

        if fallback_reason is None:
            # DoLa decides the pick — reuse the arg-max computed above.  The
            # vanilla baseline is NOT needed here, so we skip the extra N
            # ``client.log_prob`` forward passes it would cost (a real per-row
            # saving on the common differentiated path); ``vanilla_scores`` is
            # left empty in the meta since it did not influence the decision.
            idx = d_idx
            used_dola = True
            vanilla_scores: list[float] = []
        else:
            # Fallback path: compute the vanilla baseline pick (mean-per-token
            # log-prob) that will actually be used.
            vanilla_scores = [float(client.log_prob(c, question)) for c in candidates]
            idx, _ = argmax_with_degeneracy_check(vanilla_scores)
            used_dola = False

        return idx, {
            "used_dola": used_dola,
            "max_jsd": max_jsd,
            "jsd_threshold": jsd_threshold,
            "degenerate": bool(dmeta.get("degenerate")),
            "reason": dmeta.get("reason"),
            "fallback_reason": fallback_reason,
            "scores": [float(s) for s in dola_scores],
            "vanilla_scores": vanilla_scores,
        }
