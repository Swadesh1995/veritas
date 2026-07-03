"""Supervised Fine-Tuning (SFT) trainer for Phase 1 of VERITAS.

Standard causal-LM cross-entropy on (prompt, target) pairs, with optional
penalty weighting from the hallucination taxonomy (penalties/taxonomy.py).

Penalty weighting: when a prior rollout's PenaltyCalculator score is non-zero,
the CE loss is scaled by (1 + |penalty|), pushing the model harder away from
hallucination-associated token patterns.  When no penalty is supplied the
trainer degrades to vanilla SFT.

TorchSFTTrainer uses LocalTransformersLLMClient directly; accesses .model and
.tokenizer for autograd-tracked forward passes.  Prompt tokens are masked
with -100 so CE is computed only on target tokens.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SFTTrainingStepResult:
    ce_loss: float
    penalty_term: float
    total_loss: float
    grad_norm: float
    perplexity: float


class TorchSFTTrainer:
    """SFT trainer with real gradient updates (AdamW + clip_grad_norm_).

    Args:
        client:          LocalTransformersLLMClient (model will be updated).
        lr:              AdamW learning rate.
        penalty_weight:  Scale factor applied to the penalty term
                         (0.0 = vanilla SFT, no penalty weighting).
        max_new_tokens:  Truncate targets longer than this many tokens
                         to bound per-step memory on MPS.
    """

    def __init__(
        self,
        client,
        lr: float = 5e-5,
        penalty_weight: float = 0.0,
        max_new_tokens: int = 128,
    ) -> None:
        import torch
        self.client = client
        self.penalty_weight = penalty_weight
        self.max_new_tokens = max_new_tokens
        self.optimizer = torch.optim.AdamW(client.model.parameters(), lr=lr)

    def training_step(
        self,
        prompt: str,
        target: str,
        penalty: float = 0.0,
    ) -> SFTTrainingStepResult:
        """One SFT gradient step on a (prompt, target) pair.

        Constructs input_ids = [prompt_tokens, target_tokens] and labels =
        [-100 * len(prompt), target_token_ids] so CE is computed only on
        target tokens.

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

        prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
        target_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

        # Truncate target to bound memory
        target_ids = target_ids[: self.max_new_tokens]

        if target_ids.numel() == 0:
            # Nothing to train on — return a zero-loss step
            return SFTTrainingStepResult(
                ce_loss=0.0, penalty_term=0.0, total_loss=0.0,
                grad_norm=0.0, perplexity=1.0,
            )

        input_ids = torch.cat([prompt_ids, target_ids]).unsqueeze(0).to(device)

        # Mask prompt positions in labels
        labels = input_ids.clone()
        labels[0, : len(prompt_ids)] = -100

        # Forward pass — gradients flow through logits
        outputs = self.client.model(input_ids=input_ids, labels=labels)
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

        ce_val = float(ce_loss.item())
        perplexity = math.exp(min(ce_val, 20.0))  # cap to avoid overflow

        return SFTTrainingStepResult(
            ce_loss=ce_val,
            penalty_term=penalty_term,
            total_loss=float(total_loss.item()),
            grad_norm=grad_norm,
            perplexity=perplexity,
        )
