"""Native MTP adapter wrapper for models shipping with built-in Multi-Token Prediction
(e.g., Qwen3.5, GLM, DeepSeek): freezes native MTP weights and attaches a rank-16 personal
LoRA residual + decoupled confidence gate for Turn-1 Day-0 acceleration (`K = 1..3`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from unispec.hooks.tap_resolver import TargetContract
from unispec.models.dflash2_head import DecoupledConfidenceHead


@dataclass
class NativeMTPOutput:
    draft_tokens: torch.Tensor
    truncated_lengths: torch.Tensor
    cond_survival: torch.Tensor
    prefix_survival: torch.Tensor
    confidence_logits: torch.Tensor
    logits: torch.Tensor


class NativeMTPAdapter(nn.Module):
    """Wraps a frozen native MTP module with rank-16 personal LoRA + confidence gate."""

    def __init__(
        self,
        native_mtp_module: nn.Module,
        hidden_size: int,
        *,
        num_mtp_steps: int = 3,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        init_confidence_logit: float = 1.0,  # Native MTP is pre-trained -> unlocked on Turn 1
    ) -> None:
        super().__init__()
        self.native_mtp = native_mtp_module
        for p in self.native_mtp.parameters():
            p.requires_grad_(False)

        self.hidden_size = hidden_size
        self.num_mtp_steps = num_mtp_steps
        self.lora_rank = lora_rank
        self.lora_scale = lora_alpha / lora_rank

        # Personal rank-16 LoRA residual adapter on top of native MTP hidden states
        self.lora_a = nn.Parameter(torch.empty(lora_rank, hidden_size))
        self.lora_b = nn.Parameter(torch.zeros(hidden_size, lora_rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        self.confidence_head = DecoupledConfidenceHead(
            hidden_size=hidden_size,
            cold_start_init_logit=init_confidence_logit,
        )

    def forward(
        self,
        contract: TargetContract,
        last_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        *,
        break_even_thresholds: Sequence[float] | torch.Tensor | None = None,
        k_max: int | None = None,
    ) -> NativeMTPOutput:
        """Run native MTP head for `K = num_mtp_steps`, apply personal LoRA + confidence gate."""
        K = self.num_mtp_steps if k_max is None else min(self.num_mtp_steps, k_max)
        B = anchor_token_ids.shape[0]
        device = anchor_token_ids.device

        curr_h = last_hidden  # [B, H]
        curr_tok = anchor_token_ids  # [B]
        h_steps = []
        logits_steps = []
        tok_steps = []
        margins = []

        for _ in range(K):
            tok_emb = contract.embed(curr_tok)
            with torch.no_grad():
                base_h = self.native_mtp(curr_h, tok_emb)
            # Add zero-initialized personal LoRA residual
            delta = F.linear(F.linear(base_h, self.lora_a), self.lora_b) * self.lora_scale
            adapted_h = base_h + delta
            logits = contract.project_logits(adapted_h)  # [B, V]
            top2 = torch.topk(logits, k=2, dim=-1)
            next_tok = top2.indices[:, 0]
            margin = top2.values[:, 0] - top2.values[:, 1]

            h_steps.append(adapted_h)
            logits_steps.append(logits)
            tok_steps.append(next_tok)
            margins.append(margin)
            curr_h = adapted_h
            curr_tok = next_tok

        h_stack = torch.stack(h_steps, dim=1)  # [B, K, H]
        logits_stack = torch.stack(logits_steps, dim=1)  # [B, K, V]
        tok_stack = torch.stack(tok_steps, dim=1)  # [B, K]
        margin_stack = torch.stack(margins, dim=1)  # [B, K]

        conf_logits, c_k, a_j = self.confidence_head(h_stack, margin_stack)
        if break_even_thresholds is None:
            break_even_thresholds = [0.25] * K
        trunc_lens = self.confidence_head.compute_truncated_lengths(
            a_j, break_even_thresholds, k_max=K
        )

        return NativeMTPOutput(
            draft_tokens=tok_stack,
            truncated_lengths=trunc_lens,
            cond_survival=c_k,
            prefix_survival=a_j,
            confidence_logits=conf_logits,
            logits=logits_stack,
        )

    def trainable_adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if not k.startswith("native_mtp.")
        }
