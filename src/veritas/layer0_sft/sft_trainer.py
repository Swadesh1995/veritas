"""Supervised Fine-Tuning (SFT) trainer for Phase 1 of VERITAS.

Standard causal-LM cross-entropy on (prompt, target) pairs, with two
enhancements over the historical trainer:

  1. **Penalty weighting** (unchanged): when a prior rollout's
     PenaltyCalculator score is non-zero, the CE loss is scaled by
     ``(1 + |penalty|)``.

  2. **Label-free abstention relabelling** (new — arXiv:2410.17234).  If
     a ``SemanticEntropyEstimator`` is supplied at construction, each
     ``training_step`` optionally computes the per-prompt semantic
     entropy and — when it exceeds a per-model quantile — REWRITES the
     target to ``<ABSTAIN>`` before CE.  This routes uncertainty into
     the SFT layer directly, so L0 becomes uncertainty-aware without
     human labels.

TorchSFTTrainer uses LocalTransformersLLMClient directly; accesses .model
and .tokenizer for autograd-tracked forward passes.  Prompt tokens are
masked with -100 so CE is computed only on target tokens.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Constant matched to ``layer1_pregen.abstention.ABSTAIN_TEXT`` — kept
# local to avoid a cross-layer import dependency in the hot training loop.
_ABSTAIN_TARGET = "<ABSTAIN>"


@dataclass
class SFTTrainingStepResult:
    ce_loss: float
    penalty_term: float
    total_loss: float
    grad_norm: float
    perplexity: float
    # New: label-free abstention relabelling telemetry.
    relabelled_abstain: bool = False
    semantic_entropy: float = 0.0


class TorchSFTTrainer:
    """SFT trainer with real gradient updates (AdamW + clip_grad_norm_).

    Args:
        client:          LocalTransformersLLMClient (model will be updated).
        lr:              AdamW learning rate.
        penalty_weight:  Scale factor applied to the penalty term
                         (0.0 = vanilla SFT, no penalty weighting).
        max_target_tokens:  Truncate targets longer than this many tokens
                         to bound per-step memory on MPS.
        se_estimator:     Optional ``SemanticEntropyEstimator``.  When
                          provided, prompts whose semantic entropy exceeds
                          ``se_relabel_threshold`` have their target
                          replaced with ``<ABSTAIN>`` (label-free
                          abstention training).
        se_relabel_threshold: ABSOLUTE semantic-entropy value in [0, 1]
                          above which relabelling fires — the per-prompt SE
                          is compared directly (``se_value >= threshold``),
                          NOT converted to a per-model quantile here.  At the
                          default 0.75 a prompt is relabelled when its
                          normalised SE exceeds 0.75; the actual abstention
                          RATE therefore depends on the model's SE
                          distribution and is only ~25% if 0.75 happens to sit
                          near that distribution's 75th percentile.  To target
                          an exact rate, precompute the model's 75th-percentile
                          SE with ``calibrate_threshold_percentile`` and pass
                          it here.
    """

    def __init__(
        self,
        client,
        lr: float = 5e-5,
        penalty_weight: float = 0.0,
        max_target_tokens: int = 128,
        *,
        se_estimator=None,
        se_relabel_threshold: float = 0.75,
    ) -> None:
        import torch
        self.client = client
        self.penalty_weight = penalty_weight
        self.max_target_tokens = max_target_tokens
        self.optimizer = torch.optim.AdamW(client.model.parameters(), lr=lr)
        self.se_estimator = se_estimator
        self.se_relabel_threshold = float(se_relabel_threshold)

    def training_step(
        self,
        prompt: str,
        target: str,
        penalty: float = 0.0,
    ) -> SFTTrainingStepResult:
        """One SFT gradient step on a (prompt, target) pair.

        When ``se_estimator`` is configured, semantic entropy is measured
        on ``prompt`` and — if it exceeds ``se_relabel_threshold`` — the
        target is REWRITTEN to ``<ABSTAIN>`` before CE (label-free
        abstention training).

        Args:
            prompt:  Conditioning prefix (question / instruction).
            target:  Ground-truth completion to learn.
            penalty: Optional scalar from PenaltyCalculator.compute() or
                     sequence_penalty().  When non-zero, total_loss =
                     ce_loss * (1 + penalty_weight * |penalty|).

        Returns:
            SFTTrainingStepResult with per-step diagnostics.
        """
        import torch

        tokenizer = self.client.tokenizer
        device = self.client.device

        # ---- Label-free abstention relabelling (arXiv:2410.17234) ----
        relabelled = False
        se_value = 0.0
        if self.se_estimator is not None:
            try:
                # Note: this samples ``se_estimator.n_samples`` generations
                # from ``self.client`` — an intentional cost, since the
                # relabelling decision needs a fresh semantic-entropy
                # estimate on each prompt.  Callers who cannot afford
                # per-step generation should pass ``se_estimator=None``
                # and precompute a batch of relabelled targets offline.
                se_value = float(self.se_estimator.semantic_entropy(prompt, self.client))
            except Exception:
                se_value = 0.0
            if se_value >= self.se_relabel_threshold:
                target = _ABSTAIN_TARGET
                relabelled = True

        prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
        target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

        # Truncate target to bound memory
        target_ids = target_ids[: self.max_target_tokens]

        # Append EOS so the model is supervised on when to stop generating.
        eos_id = tokenizer.eos_token_id
        if eos_id is not None and (target_ids.numel() == 0 or int(target_ids[-1]) != eos_id):
            target_ids = torch.cat([target_ids, torch.tensor([eos_id], dtype=target_ids.dtype)])

        input_ids = torch.cat([prompt_ids, target_ids]).unsqueeze(0).to(device)

        # Mask prompt positions in labels
        labels = input_ids.clone()
        labels[0, : len(prompt_ids)] = -100

        # Guard against degenerate inputs that would produce NaN loss.
        if int((labels != -100).sum().item()) == 0 or input_ids.shape[1] < 2:
            return SFTTrainingStepResult(
                ce_loss=0.0, penalty_term=0.0, total_loss=0.0,
                grad_norm=0.0, perplexity=1.0,
                relabelled_abstain=relabelled,
                semantic_entropy=se_value,
            )

        was_training = self.client.model.training
        self.client.model.train()
        try:
            outputs = self.client.model(
                input_ids=input_ids,
                labels=labels,
                output_hidden_states=False,
                output_attentions=False,
            )
            ce_loss = outputs.loss  # scalar tensor

            # Penalty weighting
            penalty_term = float(self.penalty_weight * abs(penalty))
            total_loss = ce_loss * (1.0 + penalty_term)

            self.optimizer.zero_grad()
            total_loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.client.model.parameters(), max_norm=1.0)
            )
            self.optimizer.step()
        finally:
            if not was_training:
                self.client.model.eval()

        ce_val = float(ce_loss.item())
        perplexity = math.exp(min(ce_val, 20.0))  # cap to avoid overflow

        return SFTTrainingStepResult(
            ce_loss=ce_val,
            penalty_term=penalty_term,
            total_loss=float(total_loss.item()),
            grad_norm=grad_norm,
            perplexity=perplexity,
            relabelled_abstain=relabelled,
            semantic_entropy=se_value,
        )
