"""Disposable DFlash 2 + DSpark Confidence Hybrid Draft Head.

Features:
  - Mounted onto any target's frozen `embed_tokens` and `lm_head` via `TargetContract`.
  - 5-layer discrete masked block-diffusion backbone with NeoX RoPE, explicit `head_dim`,
    2-tap grouped dynamic convolutions (`DFlashGroupedConv`), and incremental sliding-window
    target-context K/V caching (`DraftContextKVCache`, 512-1024 tokens) so context K/V is
    never redundantly re-projected on every decode step.
  - Optional `torch.compile(mode="reduce-overhead")` CUDA-graph acceleration for the draft pass.
  - Direct loader (`from_pretrained_dflash2`) for stock `vllm-project/speculators` DFlash 2
    checkpoints (e.g., `mgoin/Qwen3-4B-speculator.dflash2`) with zero-init rank-16 personal LoRA.
  - Top-16 pairwise selector `S_t(a, b) = U_t(b) + (A(a) * H(h_t))^T B(b)` + decoupled
    DSpark confidence scheduler `a_j = prod_{i<=j} c_i` with Sequential Temperature Scaling.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from unispec.hooks.tap_resolver import TargetContract
from unispec.models.config import UniSpecDFlash2Config


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.weight.shape[0],), w, self.eps)
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """NeoX-style rotary positional embedding matching Qwen3 / vLLM DFlash2."""

    def __init__(self, head_dim: int, theta: float = 1_000_000.0, max_seq_len: int = 8192) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=torch.device("cpu"))

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, head_dim]
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._max_cached = seq_len

    def get_cos_sin(
        self, start_pos: int, length: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = start_pos + length
        if needed > self._max_cached or self.cos_cached.device != device:
            new_max = max(needed + 256, self._max_cached, 2048)
            self._build_cache(new_max, device=device)
        cos = self.cos_cached[start_pos:needed].to(dtype=dtype)  # [L, D]
        sin = self.sin_cached[start_pos:needed].to(dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [L, D]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return (x * c) + (_rotate_half(x) * s)


class LoRALinear(nn.Module):
    """Linear layer with optional rank-r personal LoRA adapter (zero-initialized B)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.lora_rank = lora_rank
        self.lora_scale = (lora_alpha / lora_rank) if lora_rank > 0 else 0.0
        self.lora_active: bool = False  # Fast-path bypass while B is all zeros (zero extra GEMMs!)
        if lora_rank > 0:
            self.lora_a = nn.Parameter(torch.empty(lora_rank, in_features))
            self.lora_b = nn.Parameter(torch.zeros(out_features, lora_rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if (
            self.lora_a is not None
            and self.lora_b is not None
            and (self.training or self.lora_active)
        ):
            # Compute low-rank LoRA delta in the adapter's dtype (FP32 for stable AdamW updates)
            xa = x.to(self.lora_a.dtype)
            delta = F.linear(F.linear(xa, self.lora_a), self.lora_b)
            out = out + (delta * self.lora_scale).to(out.dtype)
        return out


class DFlashGroupedConv(nn.Module):
    """2-tap causal block-local grouped dynamic convolution around draft sublayers."""

    def __init__(
        self,
        hidden_size: int,
        taps: int = 2,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        if hidden_size % group_size != 0:
            raise ValueError(
                f"group_size={group_size} must divide hidden_size={hidden_size}"
            )
        self.hidden_size = hidden_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size

        base = torch.zeros(2, taps, hidden_size)
        base[:, 0, :] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * taps * self.num_groups, bias=False
        )
        nn.init.zeros_(self.kernel_projection.weight)

    def _convolve(
        self, x: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        B, K, _H = x.shape
        blocks = x.view(B, K, self.num_groups, self.group_size)
        base = self.base_kernel[side].view(1, 1, self.taps, self.num_groups, self.group_size)
        coeffs = base + delta.unsqueeze(-1)
        out = coeffs[:, :, 0] * blocks
        for tap in range(1, self.taps):
            if tap < K:
                shifted = F.pad(blocks[:, :-tap], (0, 0, 0, 0, tap, 0))
                out = out + coeffs[:, :, tap] * shifted
        return out.reshape(B, K, self.hidden_size)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, _ = x.shape
        coeffs = self.kernel_projection(x).view(B, K, 2, self.taps, self.num_groups)
        return self._convolve(x, coeffs[:, :, 0], 0), coeffs[:, :, 1]

    def finish(self, x: torch.Tensor, finish_coeffs: torch.Tensor) -> torch.Tensor:
        return self._convolve(x, finish_coeffs, 1)


@dataclass
class DraftContextKVCache:
    """Incremental sliding-window K/V cache for DFlash 2 target context projections.

    Eliminates re-projecting the full prompt on every decode step: only newly committed
    target tokens (`1..1+accepted`) are fused & projected per step, keeping a fixed
    sliding window (`512–1024` tokens) aligned to the current anchor position.
    """

    num_layers: int
    sliding_window: int = 512
    k_caches: list[torch.Tensor | None] = field(default_factory=list)
    v_caches: list[torch.Tensor | None] = field(default_factory=list)
    total_seen_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.k_caches:
            self.k_caches = [None] * self.num_layers
        if not self.v_caches:
            self.v_caches = [None] * self.num_layers

    def reset(self) -> None:
        self.k_caches = [None] * self.num_layers
        self.v_caches = [None] * self.num_layers
        self.total_seen_tokens = 0

    @property
    def cached_len(self) -> int:
        if self.k_caches[0] is None:
            return 0
        return int(self.k_caches[0].shape[2])


class DFlash2Attention(nn.Module):
    """Block-diffusion attention with passive target context KV + NeoX RoPE."""

    def __init__(self, cfg: UniSpecDFlash2Config) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim or (cfg.hidden_size // cfg.num_attention_heads)
        self.kv_repeat = self.num_heads // self.num_kv_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.use_rope = cfg.use_rope

        self.q_proj = LoRALinear(
            cfg.hidden_size, self.q_dim, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha
        )
        self.k_proj = LoRALinear(
            cfg.hidden_size, self.kv_dim, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha
        )
        self.v_proj = LoRALinear(
            cfg.hidden_size, self.kv_dim, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha
        )
        self.o_proj = LoRALinear(
            self.q_dim, cfg.hidden_size, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha
        )
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def project_context_kv(
        self,
        target_context: torch.Tensor,
        ctx_cos: torch.Tensor | None = None,
        ctx_sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, _ = target_context.shape
        k_ctx = self.k_proj(target_context).view(B, C, self.num_kv_heads, self.head_dim)
        k_ctx = self.k_norm(k_ctx).transpose(1, 2)  # [B, H_kv, C, D]
        if self.use_rope and ctx_cos is not None and ctx_sin is not None:
            k_ctx = apply_rope(k_ctx, ctx_cos, ctx_sin)
        v_ctx = (
            self.v_proj(target_context)
            .view(B, C, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        return k_ctx, v_ctx

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_kv: tuple[torch.Tensor, torch.Tensor],
        q_cos: torch.Tensor | None = None,
        q_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Q, _ = hidden_states.shape
        k_ctx, v_ctx = context_kv

        q = self.q_proj(hidden_states).view(B, Q, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)  # [B, H, Q, D]

        k_draft = self.k_proj(hidden_states).view(B, Q, self.num_kv_heads, self.head_dim)
        k_draft = self.k_norm(k_draft).transpose(1, 2)
        v_draft = (
            self.v_proj(hidden_states)
            .view(B, Q, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        if self.use_rope and q_cos is not None and q_sin is not None:
            q = apply_rope(q, q_cos, q_sin)
            k_draft = apply_rope(k_draft, q_cos, q_sin)

        k_all = torch.cat([k_ctx, k_draft], dim=2)
        v_all = torch.cat([v_ctx, v_draft], dim=2)

        if self.kv_repeat > 1:
            k_all = k_all.repeat_interleave(self.kv_repeat, dim=1)
            v_all = v_all.repeat_interleave(self.kv_repeat, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, Q, self.q_dim)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: UniSpecDFlash2Config) -> None:
        super().__init__()
        inter = cfg.intermediate_size
        self.gate_proj = LoRALinear(
            cfg.hidden_size, inter, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha
        )
        self.up_proj = LoRALinear(
            cfg.hidden_size, inter, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha
        )
        self.down_proj = LoRALinear(
            inter, cfg.hidden_size, lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2DecoderLayer(nn.Module):
    """Single DFlash 2 block-diffusion layer with optional 2-tap grouped dynamic convs."""

    def __init__(self, cfg: UniSpecDFlash2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.use_conv = layer_idx >= cfg.conv_start_layer
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = DFlash2Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

        if self.use_conv:
            self.attention_conv = DFlashGroupedConv(
                cfg.hidden_size, taps=cfg.conv_kernel_size, group_size=cfg.conv_group_size
            )
            self.mlp_conv = DFlashGroupedConv(
                cfg.hidden_size, taps=cfg.conv_kernel_size, group_size=cfg.conv_group_size
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None

    def forward_with_kv(
        self,
        hidden_states: torch.Tensor,
        context_kv: tuple[torch.Tensor, torch.Tensor],
        q_cos: torch.Tensor | None = None,
        q_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        if self.attention_conv is not None:
            h, attn_c = self.attention_conv.prepare(h)
            h = self.self_attn(h, context_kv, q_cos=q_cos, q_sin=q_sin)
            h = self.attention_conv.finish(h, attn_c)
        else:
            h = self.self_attn(h, context_kv, q_cos=q_cos, q_sin=q_sin)
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        if self.mlp_conv is not None:
            h, mlp_c = self.mlp_conv.prepare(h)
            h = self.mlp(h)
            h = self.mlp_conv.finish(h, mlp_c)
        else:
            h = self.mlp(h)
        return residual + h

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_context: torch.Tensor,
        ctx_cos: torch.Tensor | None = None,
        ctx_sin: torch.Tensor | None = None,
        q_cos: torch.Tensor | None = None,
        q_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        context_kv = self.self_attn.project_context_kv(
            target_context, ctx_cos=ctx_cos, ctx_sin=ctx_sin
        )
        return self.forward_with_kv(hidden_states, context_kv, q_cos=q_cos, q_sin=q_sin)


class PairwiseCandidateSelector(nn.Module):
    """DFlash 2 top-16 adjacent pairwise path scorer:

        S_t(a, b) = U_t(b) + (A(a) * H(h_t))^T B(b)
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int = 32,
        top_k: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.rank = rank
        self.top_k = top_k

        self.predecessor_codebook = nn.Parameter(torch.empty(vocab_size, rank))
        self.successor_codebook = nn.Parameter(torch.empty(vocab_size, rank))
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)

        nn.init.normal_(self.predecessor_codebook, mean=0.0, std=0.02)
        nn.init.normal_(self.successor_codebook, mean=0.0, std=0.02)
        nn.init.zeros_(self.hidden_projection.weight)

    def score_edges(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        B, K, top_k = candidate_ids.shape
        safe_anchor = anchor_token_ids.clamp(0, self.vocab_size - 1)
        safe_cands = candidate_ids.clamp(0, self.vocab_size - 1)

        pred_ids = torch.cat(
            [
                safe_anchor[:, None, None].expand(B, 1, top_k),
                safe_cands[:, :-1, :],
            ],
            dim=1,
        )

        A_pred = self.predecessor_codebook[pred_ids].float()
        B_succ = self.successor_codebook[safe_cands].float()
        H_proj = self.hidden_projection(hidden_states).float()

        pairwise = torch.einsum("bkpr,bkcr->bkpc", A_pred * H_proj[:, :, None, :], B_succ)
        return unary_logits.float()[:, :, None, :] + pairwise

    @torch.no_grad()
    def walk_candidates(
        self,
        candidate_ids: torch.Tensor,
        edge_scores: torch.Tensor,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, top_k, _ = edge_scores.shape
        device = edge_scores.device
        selected = torch.empty(B, K, dtype=torch.long, device=device)
        realized = torch.empty(B, K, top_k, dtype=torch.float32, device=device)
        batch_idx = torch.arange(B, device=device)
        prev_idx = torch.zeros(B, dtype=torch.long, device=device)

        for t in range(K):
            row_scores = edge_scores[batch_idx, t, prev_idx, :]
            realized[:, t, :] = row_scores
            if temperature > 0.0:
                probs = F.softmax(row_scores / temperature, dim=-1)
                chosen_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                chosen_idx = row_scores.argmax(dim=-1)
            selected[:, t] = candidate_ids[batch_idx, t, chosen_idx]
            prev_idx = chosen_idx
        return selected, realized

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DecoupledConfidenceHead(nn.Module):
    """DSpark decoupled confidence head (`--no-confidence-head-with-markov` mode)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        cold_start_init_logit: float = -2.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size + 1, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, cold_start_init_logit)
        self.log_sts_temperature = nn.Parameter(torch.zeros(()))

    @property
    def sts_temperature(self) -> torch.Tensor:
        return torch.exp(self.log_sts_temperature).clamp(min=0.05, max=20.0)

    def set_sts_temperature(self, temp: float) -> None:
        clamped = max(0.05, min(20.0, float(temp)))
        with torch.no_grad():
            self.log_sts_temperature.fill_(math.log(clamped))

    def raw_logits(
        self, hidden_states: torch.Tensor, top1_top2_margin: torch.Tensor
    ) -> torch.Tensor:
        w_dtype = self.proj.weight.dtype
        feats = torch.cat(
            [hidden_states.to(w_dtype), top1_top2_margin.to(w_dtype).unsqueeze(-1)], dim=-1
        )
        return self.proj(feats).squeeze(-1).float()

    def forward(
        self, hidden_states: torch.Tensor, top1_top2_margin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.raw_logits(hidden_states, top1_top2_margin)
        c = torch.sigmoid(z / self.sts_temperature)
        a = torch.cumprod(c, dim=-1)
        return z, c, a

    @staticmethod
    def compute_truncated_lengths(
        prefix_survival: torch.Tensor,
        break_even_thresholds: Sequence[float] | torch.Tensor,
        k_max: int | None = None,
        *,
        step_cost_ratios: Sequence[float] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute optimal per-request draft length `K* in [0, k_max]`.

        When `step_cost_ratios = [1.0, (t_draft + t_verify(1))/t_AR, ..., (t_draft + t_verify(K))/t_AR]`
        from `StartupHardwareProfiler` is provided, selects:
            K* = argmax_{k in 0..lim} (1 + sum_{j=1}^k a_j) / step_cost_ratios[k]
        so slow verify backends (e.g. HF hybrid recurrent-state cloning) automatically clamp
        low-confidence steps to `K* = 0` (>= 0.98x AR) rather than regressing throughput.
        Otherwise applies marginal survival threshold `a_j >= break_even_thresholds[j]`.
        """
        B, K = prefix_survival.shape
        lim = K if k_max is None else min(K, k_max)
        if lim == 0:
            return torch.zeros(B, dtype=torch.long, device=prefix_survival.device)

        if step_cost_ratios is not None:
            if not isinstance(step_cost_ratios, torch.Tensor):
                ratios = torch.tensor(
                    list(step_cost_ratios)[: lim + 1],
                    dtype=torch.float32,
                    device=prefix_survival.device,
                )
            else:
                ratios = step_cost_ratios[: lim + 1].to(
                    device=prefix_survival.device, dtype=torch.float32
                )
            if ratios.numel() < lim + 1:
                pad_v = float(ratios[-1].item()) if ratios.numel() > 0 else 1.0
                ratios = F.pad(ratios, (0, lim + 1 - ratios.numel()), value=pad_v)
            # Expected tokens emitted E[tau(k)] = 1 + cumsum(a_1..a_k), with E[tau(0)] = 1.0
            a_f = prefix_survival[:, :lim].float()
            cum_expected = torch.cat(
                [torch.ones((B, 1), dtype=torch.float32, device=prefix_survival.device), 1.0 + torch.cumsum(a_f, dim=-1)],
                dim=-1,
            )  # [B, lim + 1]
            expected_tps_gain = cum_expected / ratios.unsqueeze(0).clamp(min=1e-4)
            return expected_tps_gain.argmax(dim=-1).to(torch.long)

        if not isinstance(break_even_thresholds, torch.Tensor):
            thr = torch.tensor(
                list(break_even_thresholds)[:lim],
                dtype=prefix_survival.dtype,
                device=prefix_survival.device,
            )
        else:
            thr = break_even_thresholds[:lim].to(
                device=prefix_survival.device, dtype=prefix_survival.dtype
            )
        if thr.numel() < lim:
            pad_val = thr[-1] if thr.numel() > 0 else torch.tensor(0.5, device=prefix_survival.device)
            thr = F.pad(thr, (0, lim - thr.numel()), value=float(pad_val))

        passing = prefix_survival[:, :lim] >= thr.unsqueeze(0)
        prefix_ok = torch.cumprod(passing.to(torch.int64), dim=-1)
        return prefix_ok.sum(dim=-1)


@dataclass
class DraftHeadOutput:
    draft_tokens: torch.Tensor
    truncated_lengths: torch.Tensor
    cond_survival: torch.Tensor
    prefix_survival: torch.Tensor
    confidence_logits: torch.Tensor
    candidate_ids: torch.Tensor
    realized_scores: torch.Tensor
    edge_scores: torch.Tensor
    unary_logits: torch.Tensor


class UniSpecDFlash2Head(nn.Module):
    """Disposable 5-layer DFlash 2 + Confidence plugin mounted onto a frozen TargetContract."""

    def __init__(self, cfg: UniSpecDFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.context_fuse = nn.Linear(
            cfg.num_target_taps * cfg.hidden_size, cfg.hidden_size, bias=False
        )
        self.context_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.slot_pos_embed = nn.Parameter(
            torch.zeros(1, cfg.block_size + 1, cfg.hidden_size)
        )
        if cfg.use_slot_pos_embed:
            nn.init.normal_(self.slot_pos_embed, mean=0.0, std=0.02)

        self.rope = (
            RotaryEmbedding(
                head_dim=cfg.head_dim or (cfg.hidden_size // cfg.num_attention_heads),
                theta=cfg.rope_theta,
            )
            if cfg.use_rope
            else None
        )

        self.layers = nn.ModuleList(
            [DFlash2DecoderLayer(cfg, idx) for idx in range(cfg.num_layers)]
        )
        self.final_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.selector = PairwiseCandidateSelector(
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
            rank=cfg.selector_rank,
            top_k=cfg.selector_top_k,
        )
        self.confidence_head = DecoupledConfidenceHead(
            hidden_size=cfg.hidden_size,
            cold_start_init_logit=cfg.cold_start_init_logit,
        )
        # Optional compiled block-forward callable (CUDA Graph via torch.compile reduce-overhead)
        self._compiled_blocks: Any = None
        # Optional checkpoint-specific frozen embed/lm_head override (used only if checkpoint vocab/head differs)
        self._override_embed_weight: torch.Tensor | None = None
        self._override_lm_head_weight: torch.Tensor | None = None

    def new_context_cache(self, sliding_window: int | None = None) -> DraftContextKVCache:
        win = sliding_window if sliding_window is not None else self.cfg.sliding_context_window
        return DraftContextKVCache(num_layers=self.cfg.num_layers, sliding_window=win)

    def fuse_target_taps(self, target_taps: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(target_taps) != self.cfg.num_target_taps:
            raise ValueError(
                f"Expected {self.cfg.num_target_taps} target taps, got {len(target_taps)}"
            )
        cat = torch.cat(list(target_taps), dim=-1)
        if cat.dtype != self.context_fuse.weight.dtype:
            cat = cat.to(self.context_fuse.weight.dtype)
        return self.context_norm(self.context_fuse(cat))

    @torch.no_grad()
    def append_context_kv(
        self,
        cache: DraftContextKVCache,
        new_target_taps: Sequence[torch.Tensor],
    ) -> DraftContextKVCache:
        """Incrementally project ONLY newly committed target tokens into each draft layer's
        K/V cache (with RoPE at their exact sequence positions) and apply the sliding window."""
        target_ctx = self.fuse_target_taps(new_target_taps)  # [B, C_new, H]
        C_new = target_ctx.shape[1]
        if C_new == 0:
            return cache

        start_pos = cache.total_seen_tokens
        ctx_cos = ctx_sin = None
        if self.rope is not None:
            ctx_cos, ctx_sin = self.rope.get_cos_sin(
                start_pos, C_new, device=target_ctx.device, dtype=target_ctx.dtype
            )

        for idx, layer in enumerate(self.layers):
            k_new, v_new = layer.self_attn.project_context_kv(
                target_ctx, ctx_cos=ctx_cos, ctx_sin=ctx_sin
            )
            if cache.k_caches[idx] is None:
                k_cat, v_cat = k_new, v_new
            else:
                k_cat = torch.cat([cache.k_caches[idx], k_new], dim=2)
                v_cat = torch.cat([cache.v_caches[idx], v_new], dim=2)
            # Enforce DFlash 2 anchor-based sliding context window (512-1024 tokens)
            if k_cat.shape[2] > cache.sliding_window:
                k_cat = k_cat[:, :, -cache.sliding_window :, :].contiguous()
                v_cat = v_cat[:, :, -cache.sliding_window :, :].contiguous()
            cache.k_caches[idx] = k_cat
            cache.v_caches[idx] = v_cat

        cache.total_seen_tokens += C_new
        return cache

    def _run_layers_with_cached_kv(
        self,
        h: torch.Tensor,
        k_list: list[torch.Tensor],
        v_list: list[torch.Tensor],
        q_cos: torch.Tensor | None,
        q_sin: torch.Tensor | None,
    ) -> torch.Tensor:
        for idx, layer in enumerate(self.layers):
            h = layer.forward_with_kv(h, (k_list[idx], v_list[idx]), q_cos=q_cos, q_sin=q_sin)
        return self.final_norm(h)

    def compile_draft_pass(self, mode: str = "reduce-overhead") -> "UniSpecDFlash2Head":
        """Wrap the 5-layer draft block forward in `torch.compile(mode=...)` (CUDA Graphs)."""
        self._compiled_blocks = torch.compile(
            self._run_layers_with_cached_kv,
            mode=mode,
            dynamic=True,
        )
        return self

    def _embed_block_ids(self, contract: TargetContract, block_ids: torch.Tensor) -> torch.Tensor:
        if self._override_embed_weight is not None:
            emb = F.embedding(block_ids, self._override_embed_weight)
            if contract.metadata.embed_scale != 1.0:
                emb = emb * contract.metadata.embed_scale
            return emb
        return contract.embed(block_ids)

    def _project_logits(self, contract: TargetContract, hidden: torch.Tensor) -> torch.Tensor:
        if self._override_lm_head_weight is not None:
            logits = F.linear(hidden.to(self._override_lm_head_weight.dtype), self._override_lm_head_weight)
            softcap = contract.metadata.logit_softcap
            if softcap is not None and softcap > 0.0:
                logits = softcap * torch.tanh(logits / softcap)
            return logits
        return contract.project_logits(hidden)

    def _run_backbone(
        self,
        contract: TargetContract,
        anchor_token_ids: torch.Tensor,
        target_taps: Sequence[torch.Tensor] | None,
        num_spec_tokens: int,
        *,
        sample_from_anchor: bool | None = None,
        context_kv_cache: DraftContextKVCache | None = None,
    ) -> torch.Tensor:
        use_anchor = (
            self.cfg.sample_from_anchor
            if sample_from_anchor is None
            else sample_from_anchor
        )
        num_queries = num_spec_tokens if use_anchor else (num_spec_tokens + 1)
        B = anchor_token_ids.shape[0]
        device = anchor_token_ids.device

        block_ids = torch.full(
            (B, num_queries),
            fill_value=contract.metadata.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        block_ids[:, 0] = anchor_token_ids

        h = self._embed_block_ids(contract, block_ids)
        target_dtype = self.context_fuse.weight.dtype
        if h.dtype != target_dtype:
            h = h.to(target_dtype)
        if self.cfg.use_slot_pos_embed:
            h = h + self.slot_pos_embed[:, :num_queries, :].to(device=device, dtype=h.dtype)

        if context_kv_cache is not None and context_kv_cache.cached_len > 0:
            # Fast incremental cached-context path!
            q_start = context_kv_cache.total_seen_tokens
            q_cos = q_sin = None
            if self.rope is not None:
                q_cos, q_sin = self.rope.get_cos_sin(
                    q_start, num_queries, device=device, dtype=h.dtype
                )
            k_list = [k for k in context_kv_cache.k_caches]
            v_list = [v for v in context_kv_cache.v_caches]
            runner = (
                self._compiled_blocks
                if (self._compiled_blocks is not None and not self.training)
                else self._run_layers_with_cached_kv
            )
            h = runner(h, k_list, v_list, q_cos, q_sin)
        else:
            if target_taps is None:
                raise ValueError("Either `target_taps` or populated `context_kv_cache` is required")
            # Apply sliding window on full-taps fallback path too
            win = self.cfg.sliding_context_window
            if target_taps[0].shape[1] > win:
                taps_win = [t[:, -win:, :] for t in target_taps]
            else:
                taps_win = list(target_taps)
            target_ctx = self.fuse_target_taps(taps_win)
            C = target_ctx.shape[1]
            ctx_cos = ctx_sin = q_cos = q_sin = None
            if self.rope is not None:
                ctx_cos, ctx_sin = self.rope.get_cos_sin(0, C, device=device, dtype=h.dtype)
                q_cos, q_sin = self.rope.get_cos_sin(C, num_queries, device=device, dtype=h.dtype)
            for layer in self.layers:
                h = layer(
                    h,
                    target_ctx,
                    ctx_cos=ctx_cos,
                    ctx_sin=ctx_sin,
                    q_cos=q_cos,
                    q_sin=q_sin,
                )
            h = self.final_norm(h)

        return h if use_anchor else h[:, 1:, :]

    def forward(
        self,
        contract: TargetContract,
        anchor_token_ids: torch.Tensor,
        target_taps: Sequence[torch.Tensor] | None,
        *,
        block_size: int | None = None,
        sample_from_anchor: bool | None = None,
        context_kv_cache: DraftContextKVCache | None = None,
        break_even_thresholds: Sequence[float] | torch.Tensor | None = None,
        k_max: int | None = None,
        temperature: float = 0.0,
        return_full_logits: bool = False,
    ) -> DraftHeadOutput:
        K = block_size if block_size is not None else self.cfg.num_speculative_tokens
        if K > self.cfg.block_size:
            raise ValueError(f"Requested K={K} > cfg.block_size={self.cfg.block_size}")

        hidden = self._run_backbone(
            contract,
            anchor_token_ids,
            target_taps,
            num_spec_tokens=K,
            sample_from_anchor=sample_from_anchor,
            context_kv_cache=context_kv_cache,
        )  # [B, K, H]
        full_logits = self._project_logits(contract, hidden)  # [B, K, V]

        top_k = min(self.cfg.selector_top_k, full_logits.shape[-1])
        unary_vals, cand_ids = torch.topk(full_logits, k=top_k, dim=-1)

        edge_scores = self.selector.score_edges(
            cand_ids, unary_vals, hidden, anchor_token_ids
        )
        draft_tokens, realized_scores = self.selector.walk_candidates(
            cand_ids, edge_scores, temperature=temperature
        )

        top2 = torch.topk(realized_scores, k=min(2, top_k), dim=-1).values
        margin = (top2[..., 0] - top2[..., 1]) if top2.shape[-1] >= 2 else top2[..., 0]

        conf_logits, c_k, a_j = self.confidence_head(hidden, margin)

        if break_even_thresholds is None:
            break_even_thresholds = [0.25] * K
        trunc_lens = self.confidence_head.compute_truncated_lengths(
            a_j, break_even_thresholds, k_max=k_max
        )

        return DraftHeadOutput(
            draft_tokens=draft_tokens,
            truncated_lengths=trunc_lens,
            cond_survival=c_k,
            prefix_survival=a_j,
            confidence_logits=conf_logits,
            candidate_ids=cand_ids,
            realized_scores=realized_scores,
            edge_scores=edge_scores,
            unary_logits=full_logits if return_full_logits else full_logits.new_empty(0),
        )

    def set_lora_active(self, active: bool) -> None:
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.lora_active = active

    def freeze_base_for_lora(self) -> None:
        """Freeze stock backbone weights; train only rank-16 LoRA + selector + confidence head."""
        for name, param in self.named_parameters():
            trainable = (
                "lora_a" in name
                or "lora_b" in name
                or name.startswith("selector.")
                or name.startswith("confidence_head.")
            )
            param.requires_grad_(trainable)

    def unfreeze_all_head_params(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.load_state_dict(state, strict=False)
        # Enable LoRA fast path once any non-zero lora_b weights exist
        has_nonzero_lora = any(
            "lora_b" in k and float(v.abs().max().item()) > 0.0 for k, v in state.items()
        )
        if has_nonzero_lora:
            self.set_lora_active(True)

    @classmethod
    def from_pretrained_dflash2(
        cls,
        checkpoint_dir_or_repo: str | Path,
        contract: TargetContract,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        lora_rank: int = 16,
        sliding_context_window: int = 512,
        init_confidence_logit: float = 2.0,
    ) -> "UniSpecDFlash2Head":
        """Load a real pretrained `vllm-project/speculators` DFlash 2 checkpoint (e.g.,
        `mgoin/Qwen3-4B-speculator.dflash2`) directly onto a live `TargetContract`.

        Automatically:
          - Re-binds `contract.set_tap_indices(...)` to the checkpoint's exact distilled
            `aux_hidden_state_layer_ids` (converting HF 1-based hidden_states index -> 0-based layer).
          - Binds `mask_token_id` from checkpoint config and verifies non-zero embedding norm.
          - Maps all 5 DFlash2 layers, 2-tap grouped convs, RMSNorms, and top-16 pairwise selector.
          - Attaches zero-initialized rank-16 personal LoRA + unlocked confidence gate.
        """
        p = Path(checkpoint_dir_or_repo)
        if p.exists() and p.is_dir():
            cfg_path = p / "config.json"
            wt_path = p / "model.safetensors"
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(str(checkpoint_dir_or_repo), "config.json"))
            wt_path = Path(hf_hub_download(str(checkpoint_dir_or_repo), "model.safetensors"))

        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tl = raw_cfg.get("transformer_layer_config", raw_cfg)
        aux_ids = raw_cfg.get(
            "aux_hidden_state_layer_ids",
            (raw_cfg.get("dflash_config") or {}).get("target_layer_ids", [1, 9, 17, 25, 33]),
        )
        # In HF/SpecForge DFlash2, aux_hidden_state_layer_ids are 1-indexed hidden_states indices
        # (hidden_states[1] = output of 0-indexed layer 0).
        zero_based_taps = [max(0, int(i) - 1) for i in aux_ids]
        contract.set_tap_indices(zero_based_taps, include_final_norm_tap=False)

        mask_id = int(
            raw_cfg.get(
                "mask_token_id",
                (raw_cfg.get("dflash_config") or {}).get("mask_token_id", contract.metadata.mask_token_id),
            )
        )
        object.__setattr__(contract.metadata, "mask_token_id", mask_id)
        if contract.mask_embed_norm() <= 1e-3:
            raise ValueError(
                f"Checkpoint mask_token_id={mask_id} points to zero-norm row on target!"
            )

        rope_params = tl.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", tl.get("rope_theta", 1_000_000.0)))

        cfg = UniSpecDFlash2Config(
            hidden_size=int(tl["hidden_size"]),
            vocab_size=int(raw_cfg.get("draft_vocab_size", tl["vocab_size"])),
            num_layers=int(tl["num_hidden_layers"]),
            num_attention_heads=int(tl["num_attention_heads"]),
            num_key_value_heads=int(tl["num_key_value_heads"]),
            head_dim=int(tl.get("head_dim", tl["hidden_size"] // tl["num_attention_heads"])),
            intermediate_size=int(tl["intermediate_size"]),
            num_target_taps=len(zero_based_taps),
            block_size=int(raw_cfg.get("block_size", 8)),
            sample_from_anchor=bool(raw_cfg.get("sample_from_anchor", False)),
            conv_kernel_size=int(raw_cfg.get("conv_kernel_size", 2)),
            conv_group_size=int(raw_cfg.get("conv_group_size", 16)),
            conv_start_layer=0,  # Stock DFlash2 has 2-tap dynamic convs on all 5 layers (0..4)
            selector_top_k=int(raw_cfg.get("selector_top_k", 16)),
            selector_rank=int(raw_cfg.get("selector_rank", 256)),
            lora_rank=lora_rank,
            confidence_head_with_markov=False,
            cold_start_init_logit=init_confidence_logit,
            mask_token_id=mask_id,
            embed_scale=contract.metadata.embed_scale,
            logit_softcap=contract.metadata.logit_softcap,
            rms_norm_eps=float(tl.get("rms_norm_eps", 1e-6)),
            use_rope=True,
            rope_theta=rope_theta,
            sliding_context_window=sliding_context_window,
            use_slot_pos_embed=False,
        )

        # Instantiate and populate weights on CPU first (skipping target-shared embed_tokens & lm_head!)
        # so zero duplicate GPU buffers are ever allocated on 12 GB cards.
        head = cls(cfg).to(dtype=dtype)
        head.confidence_head.float()

        mapped: dict[str, torch.Tensor] = {}
        with safe_open(str(wt_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in ("embed_tokens.weight", "lm_head.weight"):
                    continue
                t = f.get_tensor(k)
                if k == "fc.weight":
                    mapped["context_fuse.weight"] = t
                elif k == "hidden_norm.weight":
                    mapped["context_norm.weight"] = t
                elif k == "norm.weight":
                    mapped["final_norm.weight"] = t
                elif k.startswith("candidate_selector."):
                    mapped[k.replace("candidate_selector.", "selector.", 1)] = t
                elif k.startswith("layers."):
                    if any(
                        proj in k
                        for proj in (
                            ".q_proj.weight",
                            ".k_proj.weight",
                            ".v_proj.weight",
                            ".o_proj.weight",
                            ".gate_proj.weight",
                            ".up_proj.weight",
                            ".down_proj.weight",
                        )
                    ):
                        mapped[k.replace(".weight", ".base.weight")] = t
                    else:
                        mapped[k] = t

        missing, unexpected = head.load_state_dict(mapped, strict=False)
        del mapped
        non_lora_missing = [
            m
            for m in missing
            if "lora_" not in m
            and not m.startswith("confidence_head.")
            and m != "slot_pos_embed"
        ]
        if non_lora_missing:
            raise RuntimeError(
                f"Unexpected missing weights loading DFlash2 checkpoint: {non_lora_missing}"
            )
        if unexpected:
            raise RuntimeError(f"Unexpected extra keys loading DFlash2 checkpoint: {unexpected}")

        head = head.to(device=device)
        # Keep rank-16 LoRA parameters and confidence head strictly in FP32 for exact AdamW updates
        for m in head.modules():
            if isinstance(m, LoRALinear) and m.lora_a is not None and m.lora_b is not None:
                m.lora_a.data = m.lora_a.data.float()
                m.lora_b.data = m.lora_b.data.float()
        head.confidence_head.float()
        head.freeze_base_for_lora()
        head.set_lora_active(False)  # Zero-overhead until sidecar trains non-zero LoRA deltas
        head.eval()
        return head
