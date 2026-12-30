"""LiLiCorr Candidate-Lattice Reranker Head (arXiv:2608.20530 / vllm-project/speculators v0.10.0 #1391).

Scores per-slot top-k draft candidates jointly via a lightweight lattice transformer with relative
and same-slot attention biases plus unit-norm bilinear cosine transition scores, so serving commits
a coherent greedy left-to-right path through the lattice instead of independent per-position argmaxes.

Training objective (`base` objective from arXiv:2608.20530):
    loss = w_ce * CE_prefix + w_pen * distractor_penalty
Both terms are teacher-forced on the ground-truth predecessor and masked to the valid prefix of
slots whose ground truth appears inside the top-k shortlist at that slot and every earlier slot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LatticeRerankerConfig",
    "LatticeScores",
    "LiLiCorrHead",
    "compute_lilicorr_loss",
]

# [log_p, p, log_p - max_log_p, rank / max(k - 1, 1), is_top1]
_NUM_CANDIDATE_FEATURES = 5


@dataclass
class LatticeRerankerConfig:
    model_hidden_size: int = 640
    block_size: int = 8  # num_slots = block_size - 1
    candidate_topk: int = 4  # power of two in 1..16
    hidden_size: int | None = 256
    factor_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    mlp_ratio: float = 2.0
    logit_scale: float = 16.0
    vector_eps: float = 1e-6
    rms_norm_eps: float = 1e-6
    w_ce: float = 0.25
    w_pen: float = 0.25


class LatticeScores(NamedTuple):
    candidate_ids: torch.Tensor  # [N, S, K]
    start: torch.Tensor          # [N, K] fp32
    pairs: torch.Tensor          # [N, S - 1, K, K] fp32

    @torch.no_grad()
    def greedy_ids(self) -> torch.Tensor:
        """Walk the highest-scoring transition path left-to-right from the anchor."""
        current = self.start.argmax(dim=-1)
        picks = [current]
        if self.pairs.shape[1] > 0:
            for edges in self.pairs.unbind(dim=1):
                row = edges.gather(1, current[:, None, None].expand(-1, 1, edges.size(-1)))
                current = row.squeeze(1).argmax(dim=-1)
                picks.append(current)
        indices = torch.stack(picks, dim=1).unsqueeze(-1)
        return self.candidate_ids.gather(-1, indices).squeeze(-1)

    @torch.no_grad()
    def viterbi_ids(self) -> torch.Tensor:
        """Exact max-sum dynamic programming path through the `[S, K]` candidate lattice."""
        N, S, K = self.candidate_ids.shape
        dp = self.start.float()  # [N, K]
        if S == 1:
            return self.candidate_ids.gather(-1, dp.argmax(dim=-1, keepdim=True).unsqueeze(-1)).squeeze(-1)
        backptrs: list[torch.Tensor] = []
        for s in range(S - 1):
            # score[n, prev, cur] = dp[n, prev] + pairs[n, s, prev, cur]
            tot = dp.unsqueeze(-1) + self.pairs[:, s].float()  # [N, K, K]
            dp, bp = tot.max(dim=1)  # [N, K]
            backptrs.append(bp)
        cur = dp.argmax(dim=-1)  # [N]
        picks = [cur]
        for bp in reversed(backptrs):
            cur = bp.gather(1, cur.unsqueeze(-1)).squeeze(-1)
            picks.append(cur)
        picks.reverse()
        indices = torch.stack(picks, dim=1).unsqueeze(-1)
        return self.candidate_ids.gather(-1, indices).squeeze(-1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(dtype=x.dtype) * self.weight


class _LiLiCorrMLP(nn.Module):
    def __init__(self, input_size: int, intermediate_size: int, output_size: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(input_size, intermediate_size)
        self.down_proj = nn.Linear(intermediate_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x)))


class _LiLiCorrAttention(nn.Module):
    """Unmasked lattice self-attention with additive relative/same-slot bias."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"LiLiCorr hidden_size={hidden_size} must be divisible by num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * hidden_size))
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        nn.init.xavier_uniform_(self.in_proj_weight)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        q, k, v = (
            F.linear(x, self.in_proj_weight, self.in_proj_bias)
            .view(bsz, seq_len, 3, self.num_heads, -1)
            .permute(2, 0, 3, 1, 4)
        )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return self.out_proj(out.transpose(1, 2).reshape(bsz, seq_len, hidden))


class _LiLiCorrLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, eps: float) -> None:
        super().__init__()
        self.attn_norm = _RMSNorm(hidden_size, eps=eps)
        self.attn = _LiLiCorrAttention(hidden_size, num_heads)
        self.mlp_norm = _RMSNorm(hidden_size, eps=eps)
        self.mlp = _LiLiCorrMLP(hidden_size, max(1, int(hidden_size * mlp_ratio)), hidden_size)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), bias)
        return x + self.mlp(self.mlp_norm(x))


class LiLiCorrHead(nn.Module):
    """Joint candidate-lattice reranker scoring `[N, S, K]` candidates in one pass."""

    def __init__(self, cfg: LatticeRerankerConfig) -> None:
        super().__init__()
        topk = int(cfg.candidate_topk)
        if topk < 1 or topk > 16 or (topk & (topk - 1)) != 0:
            raise ValueError(f"candidate_topk must be a power of two in 1..16, got {topk}")
        if int(cfg.block_size) < 2:
            raise ValueError(f"block_size must be >= 2, got {cfg.block_size}")
        self.cfg = cfg
        model_h = int(cfg.model_hidden_size)
        hidden_size = int(cfg.hidden_size or model_h)
        self.block_size = int(cfg.block_size)
        self.num_slots = self.block_size - 1
        self.candidate_topk = topk
        self.logit_scale = float(cfg.logit_scale)
        self.vector_eps = float(cfg.vector_eps)

        self.token_proj: nn.Module = (
            nn.Identity() if hidden_size == model_h else nn.Linear(model_h, hidden_size)
        )
        self.pass_hidden_proj = nn.Linear(model_h, hidden_size)
        self.feature_norm = nn.LayerNorm(_NUM_CANDIDATE_FEATURES)
        self.feature_mlp = _LiLiCorrMLP(_NUM_CANDIDATE_FEATURES, hidden_size, hidden_size)
        self.slot_embedding = nn.Parameter(torch.zeros(1, 1, self.num_slots, 1, hidden_size))
        self.rank_embedding = nn.Parameter(torch.zeros(1, 1, 1, topk, hidden_size))
        self.relative_slot_bias = nn.Parameter(torch.zeros(int(cfg.num_heads), 2 * self.block_size - 1))
        self.same_slot_bias = nn.Parameter(torch.zeros(int(cfg.num_heads)))
        self.context_proj = nn.Linear(model_h, hidden_size)
        self.layers = nn.ModuleList(
            _LiLiCorrLayer(hidden_size, int(cfg.num_heads), float(cfg.mlp_ratio), float(cfg.rms_norm_eps))
            for _ in range(int(cfg.num_layers))
        )
        self.output_norm = _RMSNorm(hidden_size, eps=float(cfg.rms_norm_eps))
        self.anchor_norm = _RMSNorm(hidden_size, eps=float(cfg.rms_norm_eps))
        self.factor_input_proj = nn.Linear(3 * hidden_size, hidden_size)
        self.out_head = nn.Linear(hidden_size, int(cfg.factor_dim))
        self.in_head = nn.Linear(hidden_size, int(cfg.factor_dim))
        self.anchor_out_head = nn.Linear(hidden_size, int(cfg.factor_dim))
        self.reset_parameters()

    def reset_parameters(self, std: float = 0.02) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def _attention_bias(self, num_slots: int, device: torch.device) -> torch.Tensor:
        slot_ids = torch.arange(num_slots, device=device).repeat_interleave(self.candidate_topk)
        rel = slot_ids[:, None] - slot_ids[None, :]
        bias = self.relative_slot_bias[:, rel + self.block_size - 1]
        bias = bias + (rel == 0) * self.same_slot_bias[:, None, None]
        return bias.unsqueeze(0)

    def forward(
        self,
        token_embeddings: torch.Tensor,     # [N, S, K, H_model]
        candidate_log_probs: torch.Tensor,  # [N, S, K]
        pass_hidden: torch.Tensor,          # [N, S, H_model]
        anchor_hidden: torch.Tensor,        # [N, H_model]
        anchor_valid: torch.Tensor | None = None,  # [N] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(log_start [N, K], log_pair [N, S - 1, K, K])` in fp32."""
        N, S, K = candidate_log_probs.shape
        if S > self.num_slots:
            raise ValueError(f"num_slots={S} exceeds configured block_size-1={self.num_slots}")
        if K != self.candidate_topk:
            raise ValueError(f"candidate_topk={K} != configured {self.candidate_topk}")

        log_probs = torch.nan_to_num(candidate_log_probs.float(), nan=-20.0, posinf=0.0, neginf=-20.0).clamp(-40.0, 0.0)
        rank = torch.arange(K, device=log_probs.device, dtype=torch.float32) / float(max(K - 1, 1))
        features = torch.stack(
            [
                log_probs,
                log_probs.exp(),
                log_probs - log_probs.amax(dim=-1, keepdim=True),
                rank.expand_as(log_probs),
                (rank == 0).float().expand_as(log_probs),
            ],
            dim=-1,
        )

        x = self.token_proj(token_embeddings) + self.pass_hidden_proj(pass_hidden).unsqueeze(-2)
        x = x + self.feature_mlp(self.feature_norm(features.to(x.dtype)))
        x = x + self.slot_embedding[0, :, :S] + self.rank_embedding[0]
        x = x.reshape(N, S * K, -1)

        bias = self._attention_bias(S, x.device)
        for layer in self.layers:
            x = layer(x, bias)
        x = self.output_norm(x).view(N, S, K, -1)

        a_raw = self.context_proj(anchor_hidden)
        if anchor_valid is not None:
            a_raw = a_raw * anchor_valid.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
        anchor = self.anchor_norm(a_raw)
        a = anchor[:, None, None, :].expand_as(x)
        factors = F.silu(self.factor_input_proj(torch.cat([x, a, x * a], dim=-1)))

        out_vec = F.normalize(self.out_head(factors), dim=-1, eps=self.vector_eps)
        in_vec = F.normalize(self.in_head(factors), dim=-1, eps=self.vector_eps)
        anchor_out = F.normalize(self.anchor_out_head(anchor), dim=-1, eps=self.vector_eps)

        start = (anchor_out[:, None, :] * in_vec[:, 0]).sum(dim=-1)
        if S > 1:
            pair = out_vec[:, :-1] @ in_vec[:, 1:].transpose(-1, -2)
        else:
            pair = start.new_zeros((N, 0, K, K))
        return self.logit_scale * start.float(), self.logit_scale * pair.float()


def compute_lilicorr_loss(
    scores: LatticeScores,
    target_ids: torch.Tensor,          # [N, S] int64/int32 (-1 for invalid)
    *,
    w_ce: float = 0.25,
    w_pen: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute teacher-forced prefix-valid LiLiCorr lattice loss (`w_ce * CE + w_pen * distractor_penalty`).

    Only supervises slots where `target_ids[:, s]` is present in `scores.candidate_ids[:, s]` AND
    every earlier slot `0..s-1` also hit the candidate shortlist (strict prefix validity).
    """
    cand = scores.candidate_ids  # [N, S, K]
    N, S, K = cand.shape
    tgt = target_ids.to(device=cand.device, dtype=cand.dtype)
    valid_tgt = tgt >= 0
    matches = (cand == tgt.unsqueeze(-1)) & valid_tgt.unsqueeze(-1)  # [N, S, K]
    hit_slot = matches.any(dim=-1)  # [N, S]
    # Cast bool to float32 before cumprod (Speculators v0.10.0 #1532 fix for CUDA/ROCm stability!)
    prefix_valid = torch.cumprod(hit_slot.float(), dim=1)  # [N, S]
    gold_k = matches.float().argmax(dim=-1)  # [N, S]

    ce_sum = cand.new_zeros((), dtype=torch.float32)
    pen_sum = cand.new_zeros((), dtype=torch.float32)
    denom = prefix_valid.sum().clamp(min=1.0)

    # Slot 0: conditioned on anchor
    w0 = prefix_valid[:, 0]
    ce0 = F.cross_entropy(scores.start.float(), gold_k[:, 0], reduction="none")
    ce_sum = ce_sum + (ce0 * w0).sum()
    p0 = F.softmax(scores.start.float(), dim=-1)
    gold_p0 = p0.gather(-1, gold_k[:, 0:1]).squeeze(-1)
    # Distractor penalty: mass placed on non-gold candidates
    pen_sum = pen_sum + ((1.0 - gold_p0) * w0).sum()

    # Slots 1..S-1: teacher-forced on gold predecessor at slot s-1
    for s in range(1, S):
        ws = prefix_valid[:, s]
        prev_k = gold_k[:, s - 1]
        row_logits = scores.pairs[:, s - 1].float().gather(
            1, prev_k[:, None, None].expand(N, 1, K)
        ).squeeze(1)  # [N, K]
        ces = F.cross_entropy(row_logits, gold_k[:, s], reduction="none")
        ce_sum = ce_sum + (ces * ws).sum()
        ps = F.softmax(row_logits, dim=-1)
        gold_ps = ps.gather(-1, gold_k[:, s : s + 1]).squeeze(-1)
        pen_sum = pen_sum + ((1.0 - gold_ps) * ws).sum()

    ce_loss = ce_sum / denom
    pen_loss = pen_sum / denom
    total = float(w_ce) * ce_loss + float(w_pen) * pen_loss
    metrics = {
        "lilicorr_ce": ce_loss.detach(),
        "lilicorr_pen": pen_loss.detach(),
        "lilicorr_prefix_hit_rate": prefix_valid.mean().detach(),
    }
    return total, metrics
