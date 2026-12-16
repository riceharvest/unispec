"""Anchor-Frame Universal Header (`AF-Header`): ~18M-param (`36 MB` BF16) persistent
neural draft core that lives strictly in the frozen 512-d canonical UTF-8 anchor frame
and transfers zero-shot across arbitrary models, architectures, and tokenizers.

Core components (`universal_header.safetensors`):
  1. Target-agnostic input stem: anchor-aligned final hidden state `h_tilde in R^512`,
     anchor-aligned token embedding `e_tilde in R^512`, and learned `utf8_byte_len(x_t)`
     embedding compensating for BPE granularity shifts across tokenizers.
  2. 8-anchor causal Conv1d history ring (`AnchorHistoryRing` + causal depthwise/pointwise conv).
  3. 3 x `512-d` dynamic-conv SwiGLU blocks (`intermediate=3072`, 2-tap `DFlashGroupedConv`,
     8-head block-diffusion attention conditioned on the 8-anchor ring).
  4. Vocab-invariant Top-16 Viterbi transition scorer indexing `W_up^{(T)}[cand_ids]`.
  5. Decoupled DSpark confidence gate (`[h_k, top1_top2_margin_k] -> c_k`) with STS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from unispec.models.anchor_frame import (
    ANCHOR_FRAME_DIM,
    MAX_UTF8_BYTE_LEN_BUCKET,
    MountedAnchorBridge,
)
from unispec.models.dflash2_head import (
    DecoupledConfidenceHead,
    DFlashGroupedConv,
    RMSNorm,
)


@dataclass
class AFHeaderConfig:
    dim: int = ANCHOR_FRAME_DIM              # Frozen canonical anchor dimension (512)
    num_blocks: int = 3                      # 3 x 512-d dynamic-conv SwiGLU blocks (~18M total)
    num_heads: int = 8                       # 8 x 64 = 512
    intermediate_size: int = 3072            # ~5.7M per block => ~18M total persistent core
    history_ring_len: int = 8                # 8-anchor causal conv ring
    max_draft_len: int = 8                   # Max parallel draft slots K
    conv_kernel_size: int = 2                # 2-tap grouped dynamic conv around sublayers
    conv_group_size: int = 32                # 16 groups of 32 channels
    byte_len_embed_dim: int = 64             # Learned utf8_byte_len(x_t) embedding
    viterbi_top_k: int = 16                  # Top-16 Viterbi transition scorer
    viterbi_rank: int = 64                   # Universal 512 -> 64 bilinear transition rank
    rms_norm_eps: float = 1e-6
    cold_start_init_logit: float = 1.5       # Unlocked once pretrained; can be set -2.2 if cold
    stitch_noise_std: float = 0.04           # Training-time domain randomization for zero-shot transfer
    hidden_projection_mode: str = "linear_pi_in"  # "linear_pi_in" (v1.0) | "tail_clamped" (v2 1-teacher)
    tail_clamp_beta: float = 10.0            # Reference-anchored tail clamp window in nats


class AnchorHistoryRing:
    """Fixed-capacity 8-anchor history ring buffer in the canonical 512-d coordinate frame.

    Supports BOTH:
      - `mode="local"` (`max_num_seqs=1`): static `[1, 8, 512]` GPU buffer (`push_sequence`).
      - `mode="cluster"` (`max_num_seqs=256`, `~2.1 MB` per tensor BF16): slot-indexed by
        `req_id` with per-request `step_counts` (`0..8`) and `ring_valid_mask` so continuous
        batching compaction/reordering, preemption, and `1P1D` post-prefill decode turns `1..7`
        never bleed history across sequences or attend to unpopulated slots.
    """

    def __init__(
        self,
        ring_len: int = 8,
        dim: int = ANCHOR_FRAME_DIM,
        *,
        max_num_seqs: int = 1,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.ring_len = ring_len
        self.dim = dim
        self.max_num_seqs = max(1, int(max_num_seqs))
        self.device = torch.device(device)
        self.dtype = dtype
        self.h_ring = torch.zeros(self.max_num_seqs, ring_len, dim, device=self.device, dtype=dtype)
        self.e_ring = torch.zeros(self.max_num_seqs, ring_len, dim, device=self.device, dtype=dtype)
        self.blen_ring = torch.ones(self.max_num_seqs, ring_len, device=self.device, dtype=torch.long)
        self.step_counts = torch.zeros(self.max_num_seqs, device=self.device, dtype=torch.long)
        self.count: int = 0
        self._req_to_slot: dict[int, int] = {}
        self._free_slots: list[int] = list(range(self.max_num_seqs - 1, -1, -1))
        self._pos_arange = torch.arange(ring_len, device=self.device, dtype=torch.long)

    def reset(self) -> None:
        self.h_ring.zero_()
        self.e_ring.zero_()
        self.blen_ring.fill_(1)
        self.step_counts.zero_()
        self.count = 0
        self._req_to_slot.clear()
        self._free_slots = list(range(self.max_num_seqs - 1, -1, -1))

    @torch.no_grad()
    def allocate_req(self, req_id: int) -> int:
        """Bind `req_id` to a clean, zeroed slot (safe against recycled-slot history bleed)."""
        rid = int(req_id)
        if rid in self._req_to_slot:
            return self._req_to_slot[rid]
        if not self._free_slots:
            raise RuntimeError(f"AnchorHistoryRing full (max_num_seqs={self.max_num_seqs})")
        slot = self._free_slots.pop()
        self.h_ring[slot].zero_()
        self.e_ring[slot].zero_()
        self.blen_ring[slot].fill_(1)
        self.step_counts[slot] = 0
        self._req_to_slot[rid] = slot
        return slot

    @torch.no_grad()
    def free_req(self, req_id: int) -> bool:
        """Release a completed or preempted request slot and scrub its history."""
        slot = self._req_to_slot.pop(int(req_id), None)
        if slot is None:
            return False
        self.h_ring[slot].zero_()
        self.e_ring[slot].zero_()
        self.blen_ring[slot].fill_(1)
        self.step_counts[slot] = 0
        self._free_slots.append(slot)
        return True

    def get_slot(self, req_id: int) -> int:
        return self._req_to_slot[int(req_id)]

    @torch.no_grad()
    def push_req_sequence(
        self,
        req_id: int,
        h_seq: torch.Tensor,      # [L, 512] or [1, L, 512]
        e_seq: torch.Tensor,      # [L, 512] or [1, L, 512]
        blen_seq: torch.Tensor,   # [L] or [1, L]
    ) -> None:
        """Append `L` newly committed anchor-aligned states into `req_id`'s isolated slot."""
        slot = self.allocate_req(req_id)
        if h_seq.ndim == 3:
            h_seq = h_seq[0]
            e_seq = e_seq[0]
            blen_seq = blen_seq[0]
        L = int(h_seq.shape[0])
        if L == 0:
            return
        if L >= self.ring_len:
            self.h_ring[slot].copy_(h_seq[-self.ring_len :].to(self.dtype))
            self.e_ring[slot].copy_(e_seq[-self.ring_len :].to(self.dtype))
            self.blen_ring[slot].copy_(blen_seq[-self.ring_len :])
            self.step_counts[slot] = self.ring_len
        else:
            keep = self.ring_len - L
            self.h_ring[slot, :keep].copy_(self.h_ring[slot, L:].clone())
            self.h_ring[slot, keep:].copy_(h_seq.to(self.dtype))
            self.e_ring[slot, :keep].copy_(self.e_ring[slot, L:].clone())
            self.e_ring[slot, keep:].copy_(e_seq.to(self.dtype))
            self.blen_ring[slot, :keep].copy_(self.blen_ring[slot, L:].clone())
            self.blen_ring[slot, keep:].copy_(blen_seq)
            self.step_counts[slot] = (self.step_counts[slot] + L).clamp(max=self.ring_len)

    @torch.no_grad()
    def push_direct_slots_gpu(
        self,
        slots: torch.Tensor,          # [B] int64 slot indices directly in [0, max_num_seqs)
        new_h: torch.Tensor,          # [B, R, 512] aligned so the last `L[b]` cols are the new items
        new_e: torch.Tensor,          # [B, R, 512]
        new_blen: torch.Tensor,       # [B, R]
        num_new: torch.Tensor,        # [B] int64 in [0..R]
    ) -> None:
        """100% pure-GPU, ZERO host-sync batched ring shift+append for vLLM continuous batching.

        Avoids all `.item()` / `.tolist()` syncs and Python per-request loops: every row `b`
        independently shifts its existing ring left by `L = num_new[b]` and fills the rightmost
        `L` entries from `new_h[b, R-L:]`, `new_e[b, R-L:]`, `new_blen[b, R-L:]`.
        """
        R = self.ring_len
        L = num_new.to(torch.long).clamp(0, R)  # [B]
        keep = R - L  # [B]
        pos = self._pos_arange.unsqueeze(0)  # [1, R]
        is_new = pos >= keep.unsqueeze(1)  # [B, R]
        old_src_col = (pos + L.unsqueeze(1)).clamp(max=R - 1)  # [B, R]

        cur_h = self.h_ring[slots]        # [B, R, D]
        cur_e = self.e_ring[slots]        # [B, R, D]
        cur_b = self.blen_ring[slots]     # [B, R]

        idx_3d = old_src_col.unsqueeze(-1).expand(-1, -1, self.dim)
        old_h_shifted = torch.gather(cur_h, 1, idx_3d)
        old_e_shifted = torch.gather(cur_e, 1, idx_3d)
        old_b_shifted = torch.gather(cur_b, 1, old_src_col)

        mask_3d = is_new.unsqueeze(-1)
        self.h_ring[slots] = torch.where(mask_3d, new_h.to(self.dtype), old_h_shifted)
        self.e_ring[slots] = torch.where(mask_3d, new_e.to(self.dtype), old_e_shifted)
        self.blen_ring[slots] = torch.where(is_new, new_blen.to(torch.long), old_b_shifted)
        self.step_counts[slots] = (self.step_counts[slots] + L).clamp(max=R)

    @torch.no_grad()
    def gather_direct_slots_gpu(
        self, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """100% pure-GPU, ZERO host-sync gather for vLLM `idx_mapping` direct slots."""
        counts = self.step_counts[slots].unsqueeze(1)  # [B, 1]
        valid_mask = self._pos_arange.unsqueeze(0) >= (self.ring_len - counts)
        return (
            self.h_ring[slots],
            self.e_ring[slots],
            self.blen_ring[slots],
            valid_mask,
        )

    @torch.no_grad()
    def clear_direct_slot(self, slot: int) -> None:
        """Zero a direct vLLM `req_index` slot on add_request / on_requests_finished."""
        s = int(slot)
        if 0 <= s < self.max_num_seqs:
            self.h_ring[s].zero_()
            self.e_ring[s].zero_()
            self.blen_ring[s].fill_(1)
            self.step_counts[s] = 0

    @torch.no_grad()
    def push_batch_step(
        self,
        req_ids: Sequence[int],
        h_step: torch.Tensor,     # [B, 512]
        e_step: torch.Tensor,     # [B, 512]
        blen_step: torch.Tensor,  # [B]
    ) -> None:
        """Vectorized O(1) continuous-batching step append for arbitrary reordered `req_ids`."""
        slots = torch.tensor(
            [self.allocate_req(rid) for rid in req_ids], dtype=torch.long, device=self.device
        )
        self.h_ring[slots, :-1] = self.h_ring[slots, 1:].clone()
        self.h_ring[slots, -1] = h_step.to(self.dtype)
        self.e_ring[slots, :-1] = self.e_ring[slots, 1:].clone()
        self.e_ring[slots, -1] = e_step.to(self.dtype)
        self.blen_ring[slots, :-1] = self.blen_ring[slots, 1:].clone()
        self.blen_ring[slots, -1] = blen_step
        self.step_counts[slots] = (self.step_counts[slots] + 1).clamp(max=self.ring_len)

    @torch.no_grad()
    def gather_batch(
        self, req_ids: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather `[B, 8, 512]` rings + `[B, 8]` `ring_valid_mask` for arbitrary compacted `req_ids`.

        On `1P1D` decode workers (or decode turns 1..7 post-prefill where fewer than 8 `h_final`
        vectors exist), `ring_valid_mask` masks out unpopulated prefix positions so attention and
        causal conv never bleed zeros or stale state.
        """
        slots = torch.tensor(
            [self.allocate_req(rid) for rid in req_ids], dtype=torch.long, device=self.device
        )
        counts = self.step_counts[slots].unsqueeze(1)  # [B, 1]
        valid_mask = self._pos_arange.unsqueeze(0) >= (self.ring_len - counts)  # [B, 8] bool
        return (
            self.h_ring[slots],
            self.e_ring[slots],
            self.blen_ring[slots],
            valid_mask,
        )

    @torch.no_grad()
    def push_sequence(
        self,
        h_seq: torch.Tensor,      # [1, L, 512]
        e_seq: torch.Tensor,      # [1, L, 512]
        blen_seq: torch.Tensor,   # [1, L]
    ) -> None:
        """Single-sequence local-mode convenience API (`slot 0`)."""
        L = h_seq.shape[1]
        if L == 0:
            return
        if L >= self.ring_len:
            self.h_ring[:1].copy_(h_seq[:, -self.ring_len :, :].to(self.dtype))
            self.e_ring[:1].copy_(e_seq[:, -self.ring_len :, :].to(self.dtype))
            self.blen_ring[:1].copy_(blen_seq[:, -self.ring_len :])
            self.count = self.ring_len
        else:
            keep = self.ring_len - L
            self.h_ring[:1, :keep, :].copy_(self.h_ring[:1, L:, :].clone())
            self.h_ring[:1, keep:, :].copy_(h_seq.to(self.dtype))
            self.e_ring[:1, :keep, :].copy_(self.e_ring[:1, L:, :].clone())
            self.e_ring[:1, keep:, :].copy_(e_seq.to(self.dtype))
            self.blen_ring[:1, :keep].copy_(self.blen_ring[:1, L:].clone())
            self.blen_ring[:1, keep:].copy_(blen_seq)
            self.count = min(self.ring_len, self.count + L)
        self.step_counts[0] = self.count


SlottedAnchorHistoryRing = AnchorHistoryRing


class CausalAnchorRingConv(nn.Module):
    """8-anchor causal depthwise + pointwise Conv1d mixer over the history ring."""

    def __init__(self, dim: int, ring_len: int = 8, eps: float = 1e-6) -> None:
        super().__init__()
        self.ring_len = ring_len
        self.dw_conv = nn.Conv1d(
            dim, dim, kernel_size=ring_len, groups=dim, bias=True
        )
        self.pw_proj = nn.Linear(dim, dim, bias=False)
        self.norm = RMSNorm(dim, eps=eps)

    def forward(self, ring_states: torch.Tensor) -> torch.Tensor:
        """Apply causal conv across the 8-anchor ring `[B, 8, 512] -> [B, 8, 512]`."""
        x_t = ring_states.transpose(1, 2)  # [B, D, 8]
        # Left-pad by `ring_len - 1` for strictly causal output at every ring position
        x_pad = F.pad(x_t, (self.ring_len - 1, 0))
        conv_out = self.dw_conv(x_pad).transpose(1, 2)  # [B, 8, D]
        return self.norm(ring_states + self.pw_proj(F.silu(conv_out)))


class AFDynamicConvSwiGLUBlock(nn.Module):
    """512-d dynamic-conv SwiGLU block attending over the 8-anchor ring + K draft slots."""

    def __init__(self, cfg: AFHeaderConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.dim // cfg.num_heads

        self.in_norm = RMSNorm(cfg.dim, eps=cfg.rms_norm_eps)
        self.attn_conv = DFlashGroupedConv(
            cfg.dim, taps=cfg.conv_kernel_size, group_size=cfg.conv_group_size
        )
        self.q_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.o_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

        self.post_norm = RMSNorm(cfg.dim, eps=cfg.rms_norm_eps)
        self.mlp_conv = DFlashGroupedConv(
            cfg.dim, taps=cfg.conv_kernel_size, group_size=cfg.conv_group_size
        )
        self.gate_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False)

    def forward(
        self,
        draft_h: torch.Tensor,     # [B, K, 512]
        ring_ctx: torch.Tensor,    # [B, 8 or 9, 512]
        *,
        block_idx: int = 0,
        slora_pool: Any | None = None,
        adapter_ids: torch.Tensor | None = None,
        kv_valid_mask: torch.Tensor | None = None,  # [B, R + K] bool (True = attendable)
    ) -> torch.Tensor:
        B, K, D = draft_h.shape
        R = ring_ctx.shape[1]

        res = draft_h
        h = self.in_norm(draft_h)
        h, attn_c = self.attn_conv.prepare(h)

        # Project ring context + draft slots into K/V; draft slots attend to valid keys
        kv_in = torch.cat([ring_ctx, h], dim=1)  # [B, R+K, D]
        q = self.q_norm(self.q_proj(h).view(B, K, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(kv_in).view(B, R + K, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, R + K, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if kv_valid_mask is not None:
            # Broadcast [B, 1, 1, R+K] bool mask (True = attend; bonus & draft slots are always True)
            attn_mask = kv_valid_mask[:, None, None, :].expand(B, 1, K, R + K)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn_out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, K, D))
        attn_out = self.attn_conv.finish(attn_out, attn_c)
        draft_h = res + attn_out

        res = draft_h
        h = self.post_norm(draft_h)
        h, mlp_c = self.mlp_conv.prepare(h)
        gate = self.gate_proj(h)
        if slora_pool is not None and adapter_ids is not None:
            gate = gate + slora_pool.apply_delta(
                h, block_idx=block_idx, proj="gate", adapter_ids=adapter_ids
            )
        mid = F.silu(gate) * self.up_proj(h)
        out = self.down_proj(mid)
        if slora_pool is not None and adapter_ids is not None:
            out = out + slora_pool.apply_delta(
                mid, block_idx=block_idx, proj="down", adapter_ids=adapter_ids
            )
        out = self.mlp_conv.finish(out, mlp_c)
        return res + out


class UniversalViterbiScorer(nn.Module):
    """Vocab-size-invariant Top-16 Viterbi transition scorer operating on `W_up^{(T)}[cand_ids]`.

    Instead of storing target-vocab codebooks (`V_T x R`), projects the mounted target's
    universal unembedding rows `W_up^{(T)}[a], W_up^{(T)}[b] in R^{512}` into a shared
    rank-64 transition space:
      S_t(a, b) = U_t(b) + (P(W_up[a]) * H(h_t))^T Q(W_up[b])
    and runs exact max-sum Viterbi path decoding over the `[K, 16, 16]` trellis!
    """

    def __init__(self, dim: int = ANCHOR_FRAME_DIM, rank: int = 64, top_k: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.top_k = top_k
        self.pred_proj = nn.Linear(dim, rank, bias=False)
        self.succ_proj = nn.Linear(dim, rank, bias=False)
        self.hidden_proj = nn.Linear(dim, rank, bias=False)
        # Small init so untrained scorer starts near unary logits
        nn.init.normal_(self.pred_proj.weight, std=0.02)
        nn.init.normal_(self.succ_proj.weight, std=0.02)
        nn.init.zeros_(self.hidden_proj.weight)

    @staticmethod
    def gather_viterbi_rows(
        bridge: MountedAnchorBridge,
        candidate_ids: torch.Tensor,    # [B, K, top_k]
        anchor_token_ids: torch.Tensor, # [B]
        *,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deduplicated single-collective TP-safe row gather (`~16.4 KB/slot` `all_reduce(SUM)`).

        In TP-sharded mode, winning global top-16 `candidate_ids` and `anchor_token_ids` live
        across remote vocab shards. Gathering `[anchor_token_ids, candidate_ids]` once via
        `bridge.w_up.gather_rows()` populates local owned rows and runs ONE micro `all_reduce(SUM)`
        across `tp_group`, then reconstructs `w_pred` and `w_succ` with zero duplicate traffic.
        """
        B, K, top_k = candidate_ids.shape
        unique_ids = torch.cat(
            [anchor_token_ids[:, None], candidate_ids.reshape(B, K * top_k)], dim=1
        )  # [B, 1 + K*top_k]
        gathered = bridge.w_up.gather_rows(unique_ids, dtype=dtype)  # [B, 1 + K*top_k, 512]
        w_bonus = gathered[:, 0:1, :]  # [B, 1, 512]
        w_succ = gathered[:, 1:, :].view(B, K, top_k, -1)  # [B, K, top_k, 512]
        w_pred = torch.cat(
            [w_bonus[:, None, :, :].expand(B, 1, top_k, -1), w_succ[:, :-1, :, :]], dim=1
        )
        return w_pred, w_succ

    def score_edges(
        self,
        bridge: MountedAnchorBridge,
        candidate_ids: torch.Tensor,      # [B, K, top_k]
        unary_logits: torch.Tensor,       # [B, K, top_k]
        hidden_states: torch.Tensor,      # [B, K, 512]
        anchor_token_ids: torch.Tensor,   # [B]
    ) -> torch.Tensor:
        # Single deduplicated TP-safe gather for both anchor bonus token and all K*16 candidates
        w_dtype = self.pred_proj.weight.dtype
        w_pred, w_succ = self.gather_viterbi_rows(
            bridge, candidate_ids, anchor_token_ids, dtype=w_dtype
        )

        # Normalize rows so transition scores remain scale-invariant across target models
        w_pred = F.rms_norm(w_pred, (self.dim,))
        w_succ = F.rms_norm(w_succ, (self.dim,))

        A_p = self.pred_proj(w_pred).float()
        B_s = self.succ_proj(w_succ).float()
        H_t = self.hidden_proj(hidden_states.to(w_dtype)).float()

        pairwise = torch.einsum("bkpr,bkcr->bkpc", A_p * H_t[:, :, None, :], B_s)
        return unary_logits.float()[:, :, None, :] + pairwise

    @torch.no_grad()
    def viterbi_decode(
        self,
        candidate_ids: torch.Tensor,      # [B, K, top_k]
        edge_scores: torch.Tensor,        # [B, K, top_k, top_k]
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact max-sum Viterbi decoding (at T=0) or forward stochastic walk (at T>0)."""
        B, K, top_k, _ = edge_scores.shape
        device = edge_scores.device
        batch_idx = torch.arange(B, device=device)

        if temperature > 0.0:
            selected = torch.empty(B, K, dtype=torch.long, device=device)
            realized = torch.empty(B, K, top_k, dtype=torch.float32, device=device)
            prev_idx = torch.zeros(B, dtype=torch.long, device=device)
            for t in range(K):
                row_scores = edge_scores[batch_idx, t, prev_idx, :]
                realized[:, t, :] = row_scores
                probs = F.softmax(row_scores / temperature, dim=-1)
                chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)
                selected[:, t] = candidate_ids[batch_idx, t, chosen]
                prev_idx = chosen
            return selected, realized

        # Exact max-sum Viterbi dynamic program over [K, top_k] trellis
        dp = edge_scores[:, 0, 0, :]  # [B, top_k] (slot 0 anchors on predecessor row 0)
        backptrs = torch.zeros(B, K, top_k, dtype=torch.long, device=device)
        for t in range(1, K):
            # trans[b, p, c] = dp[b, p] + edge_scores[b, t, p, c]
            trans = dp.unsqueeze(2) + edge_scores[:, t, :, :]  # [B, top_k, top_k]
            dp, best_prev = trans.max(dim=1)  # [B, top_k]
            backptrs[:, t, :] = best_prev

        # Backtrack optimal path
        path_idx = torch.empty(B, K, dtype=torch.long, device=device)
        path_idx[:, K - 1] = dp.argmax(dim=-1)
        for t in range(K - 2, -1, -1):
            path_idx[:, t] = backptrs[batch_idx, t + 1, path_idx[:, t + 1]]

        selected = torch.empty(B, K, dtype=torch.long, device=device)
        realized = torch.empty(B, K, top_k, dtype=torch.float32, device=device)
        for t in range(K):
            prev = torch.zeros(B, dtype=torch.long, device=device) if t == 0 else path_idx[:, t - 1]
            realized[:, t, :] = edge_scores[batch_idx, t, prev, :]
            selected[:, t] = candidate_ids[batch_idx, t, path_idx[:, t]]
        return selected, realized


@dataclass
class AFHeaderOutput:
    draft_tokens: torch.Tensor        # [B, K] native target token IDs
    truncated_lengths: torch.Tensor   # [B] hardware-scheduled K*
    cond_survival: torch.Tensor       # [B, K] c_k
    prefix_survival: torch.Tensor     # [B, K] a_j
    confidence_logits: torch.Tensor   # [B, K]
    candidate_ids: torch.Tensor       # [B, K, 16]
    realized_scores: torch.Tensor     # [B, K, 16]
    edge_scores: torch.Tensor         # [B, K, 16, 16]
    unary_logits: torch.Tensor        # [B, K, V_T] (populated when return_full_logits=True)


class AFHeader(nn.Module):
    """Persistent Universal Anchor-Frame Draft Header (`~18M` params, `~36 MB` BF16).

    Survives untouched across arbitrary target models, architectures, and tokenizers via
    the zero-training analytical `MountedAnchorBridge`.
    """

    def __init__(self, cfg: AFHeaderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AFHeaderConfig()
        D = self.cfg.dim

        self.byte_len_embed = nn.Embedding(
            MAX_UTF8_BYTE_LEN_BUCKET + 1, self.cfg.byte_len_embed_dim
        )
        # Fuse [norm(h_tilde), norm(e_tilde), byte_len_embed(x_t)] -> 512
        self.step_fuse = nn.Linear(
            D * 2 + self.cfg.byte_len_embed_dim, D, bias=False
        )
        self.step_norm = RMSNorm(D, eps=self.cfg.rms_norm_eps)

        # 8-anchor causal conv ring mixer + learned ring position embeddings
        self.ring_conv = CausalAnchorRingConv(
            D, ring_len=self.cfg.history_ring_len, eps=self.cfg.rms_norm_eps
        )
        self.ring_pos_embed = nn.Parameter(
            torch.randn(1, self.cfg.history_ring_len, D) * 0.02
        )

        # Draft slot queries + fusion of just-emitted bonus token embedding
        self.slot_queries = nn.Parameter(
            torch.randn(1, self.cfg.max_draft_len, D) * 0.02
        )
        self.bonus_fuse = nn.Linear(
            D + self.cfg.byte_len_embed_dim, D, bias=False
        )

        # 3 x 512-d dynamic-conv SwiGLU blocks
        self.blocks = nn.ModuleList(
            [AFDynamicConvSwiGLUBlock(self.cfg) for _ in range(self.cfg.num_blocks)]
        )
        self.out_norm = RMSNorm(D, eps=self.cfg.rms_norm_eps)
        # Learnable universal output gain (1/rms(U_A) = sqrt(16384) = 128); divided by bridge.sigma_lm
        # at forward time so logit temperature, Viterbi balance, and confidence margins are 100%
        # invariant to target unembedding scale across arbitrary models!
        self.out_gain = nn.Parameter(torch.tensor(128.0, dtype=torch.float32))

        self.viterbi = UniversalViterbiScorer(
            dim=D, rank=self.cfg.viterbi_rank, top_k=self.cfg.viterbi_top_k
        )
        self.confidence_head = DecoupledConfidenceHead(
            hidden_size=D, cold_start_init_logit=self.cfg.cold_start_init_logit
        )

        self._compiled_core: Any = None
        self._compiled_tail: Any = None
        self._cached_thr_key: tuple[tuple[float, ...], str] | None = None
        self._cached_thr_tensor: torch.Tensor | None = None

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def new_history_ring(
        self,
        *,
        max_num_seqs: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> AnchorHistoryRing:
        dev = device or next(self.parameters()).device
        dt = dtype or self.step_fuse.weight.dtype
        return AnchorHistoryRing(
            ring_len=self.cfg.history_ring_len,
            dim=self.cfg.dim,
            max_num_seqs=max_num_seqs,
            device=dev,
            dtype=dt,
        )

    def _run_core(
        self,
        ring_h: torch.Tensor,      # [B, 8, 512]
        ring_e: torch.Tensor,      # [B, 8, 512]
        ring_blen: torch.Tensor,   # [B, 8]
        bonus_e: torch.Tensor,     # [B, 512]
        bonus_blen: torch.Tensor,  # [B]
        num_steps: int,
    ) -> torch.Tensor:
        """Pure universal 512-d core forward -> `[B, K, 512]` (CUDA-graph compilable)."""
        D = self.cfg.dim
        w_dtype = self.step_fuse.weight.dtype

        # Per-token RMSNorm strips target-specific hidden-state norm differences zero-shot!
        h_n = F.rms_norm(ring_h.to(w_dtype), (D,))
        e_n = F.rms_norm(ring_e.to(w_dtype), (D,))
        be_n = F.rms_norm(bonus_e.to(w_dtype), (D,))

        if self.training and self.cfg.stitch_noise_std > 0.0:
            # Domain randomization over minor cross-model ridge stitching residuals
            h_n = h_n + torch.randn_like(h_n) * self.cfg.stitch_noise_std
            e_n = e_n + torch.randn_like(e_n) * self.cfg.stitch_noise_std
            be_n = be_n + torch.randn_like(be_n) * self.cfg.stitch_noise_std

        r_blen_emb = self.byte_len_embed(ring_blen)  # [B, 8, 64]
        ring_fused = self.step_norm(
            self.step_fuse(torch.cat([h_n, e_n, r_blen_emb], dim=-1))
        )
        ring_ctx = self.ring_conv(ring_fused) + self.ring_pos_embed.to(ring_fused.dtype)  # [B, 8, 512]

        # Seed draft slots from the latest anchor state + just-emitted bonus token + slot queries
        b_blen_emb = self.byte_len_embed(bonus_blen)  # [B, 64]
        bonus_vec = self.bonus_fuse(torch.cat([be_n, b_blen_emb], dim=-1))  # [B, 512]
        kv_ctx = torch.cat([ring_ctx, bonus_vec.unsqueeze(1)], dim=1)  # [B, 9, 512]
        seed = (ring_ctx[:, -1:, :] + bonus_vec.unsqueeze(1))  # [B, 1, 512]
        draft_h = seed + self.slot_queries[:, :num_steps, :]  # [B, K, 512]

        for blk in self.blocks:
            draft_h = blk(draft_h, kv_ctx)

        return self.out_norm(draft_h)

    def _run_greedy_tail(
        self,
        w_pred: torch.Tensor,      # [B, K, top_k, 512]
        w_succ: torch.Tensor,      # [B, K, top_k, 512]
        unary_vals: torch.Tensor,  # [B, K, top_k]
        cand_ids: torch.Tensor,    # [B, K, top_k]
        u_hidden: torch.Tensor,    # [B, K, 512]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure tensor Viterbi + confidence tail (CUDA-graph compilable for <0.1 ms runtime)."""
        D = self.cfg.dim
        w_dtype = self.viterbi.pred_proj.weight.dtype
        wp = F.rms_norm(w_pred.to(w_dtype), (D,))
        ws = F.rms_norm(w_succ.to(w_dtype), (D,))
        A_p = self.viterbi.pred_proj(wp).float()
        B_s = self.viterbi.succ_proj(ws).float()
        H_t = self.viterbi.hidden_proj(u_hidden.to(w_dtype)).float()
        pairwise = torch.einsum("bkpr,bkcr->bkpc", A_p * H_t[:, :, None, :], B_s)
        edge_scores = unary_vals.float()[:, :, None, :] + pairwise

        B, K, top_k, _ = edge_scores.shape
        device = edge_scores.device
        batch_idx = torch.arange(B, device=device)

        dp = edge_scores[:, 0, 0, :]
        backptrs = []
        for t in range(1, K):
            trans = dp.unsqueeze(2) + edge_scores[:, t, :, :]
            dp, best_prev = trans.max(dim=1)
            backptrs.append(best_prev)

        path_rev = [dp.argmax(dim=-1)]
        for t in range(K - 2, -1, -1):
            path_rev.append(backptrs[t][batch_idx, path_rev[-1]])
        path_list = path_rev[::-1]

        sel_list = []
        real_list = []
        zero_prev = torch.zeros(B, dtype=torch.long, device=device)
        for t in range(K):
            prev = zero_prev if t == 0 else path_list[t - 1]
            real_list.append(edge_scores[batch_idx, t, prev, :])
            sel_list.append(cand_ids[batch_idx, t, path_list[t]])
        draft_tokens = torch.stack(sel_list, dim=1)
        realized_scores = torch.stack(real_list, dim=1)

        top2 = torch.topk(realized_scores, k=min(2, top_k), dim=-1).values
        margin = (top2[..., 0] - top2[..., 1]) if top2.shape[-1] >= 2 else top2[..., 0]
        conf_logits, c_k, a_j = self.confidence_head(u_hidden, margin)
        return draft_tokens, realized_scores, edge_scores, conf_logits, c_k, a_j

    def compile_core(self, mode: str = "reduce-overhead") -> "AFHeader":
        """Compile the fixed-shape 512-d core and Viterbi/confidence tail into CUDA graphs."""
        self._compiled_core = torch.compile(self._run_core, mode=mode)
        self._compiled_tail = torch.compile(self._run_greedy_tail, mode=mode)
        return self

    def _run_core_with_slora(
        self,
        ring_h: torch.Tensor,
        ring_e: torch.Tensor,
        ring_blen: torch.Tensor,
        bonus_e: torch.Tensor,
        bonus_blen: torch.Tensor,
        num_steps: int,
        slora_pool: Any | None,
        adapter_ids: torch.Tensor | None,
        ring_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cluster-mode continuous-batching pass supporting mixed-tenant `TenantSLoRAPool` and
        per-sequence `ring_valid_mask` (`1P1D` / post-prefill turns 1..7)."""
        D = self.cfg.dim
        w_dtype = self.step_fuse.weight.dtype
        h_n = F.rms_norm(ring_h.to(w_dtype), (D,))
        e_n = F.rms_norm(ring_e.to(w_dtype), (D,))
        be_n = F.rms_norm(bonus_e.to(w_dtype), (D,))
        r_blen_emb = self.byte_len_embed(ring_blen)
        ring_fused = self.step_norm(self.step_fuse(torch.cat([h_n, e_n, r_blen_emb], dim=-1)))
        if ring_valid_mask is not None:
            # Zero unpopulated prefill-gap positions before causal Conv1d mixer
            ring_fused = ring_fused * ring_valid_mask.to(ring_fused.dtype).unsqueeze(-1)
        ring_ctx = self.ring_conv(ring_fused) + self.ring_pos_embed.to(ring_fused.dtype)
        b_blen_emb = self.byte_len_embed(bonus_blen)
        bonus_vec = self.bonus_fuse(torch.cat([be_n, b_blen_emb], dim=-1))
        kv_ctx = torch.cat([ring_ctx, bonus_vec.unsqueeze(1)], dim=1)
        if ring_valid_mask is not None:
            last_valid = ring_valid_mask[:, -1:].to(ring_ctx.dtype).unsqueeze(-1)
            seed = ring_ctx[:, -1:, :] * last_valid + bonus_vec.unsqueeze(1)
            B = ring_h.shape[0]
            # Bonus token (1) + K draft slots are ALWAYS attendable -> never NaN even on 1P1D Turn 1!
            always_on = torch.ones((B, 1 + num_steps), dtype=torch.bool, device=ring_h.device)
            kv_valid_mask: torch.Tensor | None = torch.cat([ring_valid_mask, always_on], dim=1)
        else:
            seed = ring_ctx[:, -1:, :] + bonus_vec.unsqueeze(1)
            kv_valid_mask = None
        draft_h = seed + self.slot_queries[:, :num_steps, :]
        for idx, blk in enumerate(self.blocks):
            draft_h = blk(
                draft_h,
                kv_ctx,
                block_idx=idx,
                slora_pool=slora_pool,
                adapter_ids=adapter_ids,
                kv_valid_mask=kv_valid_mask,
            )
        return self.out_norm(draft_h)

    def forward(
        self,
        bridge: MountedAnchorBridge,
        *,
        ring_h: torch.Tensor,          # [B, 8, 512]
        ring_e: torch.Tensor,          # [B, 8, 512]
        ring_blen: torch.Tensor,       # [B, 8]
        bonus_e: torch.Tensor,         # [B, 512]
        bonus_token_ids: torch.Tensor, # [B]
        num_steps: int = 4,
        break_even_thresholds: Sequence[float] | torch.Tensor | None = None,
        step_cost_ratios: Sequence[float] | torch.Tensor | None = None,
        cost_table: Any | None = None,
        k_max: int | None = None,
        temperature: float = 0.0,
        return_full_logits: bool = False,
        adapter_ids: torch.Tensor | None = None,
        slora_pool: Any | None = None,
        ring_valid_mask: torch.Tensor | None = None,
        mode: str = "local",
    ) -> AFHeaderOutput:
        if num_steps > self.cfg.max_draft_len:
            raise ValueError(f"num_steps={num_steps} > max_draft_len={self.cfg.max_draft_len}")

        use_cluster_core = (
            ring_valid_mask is not None
            or ((mode == "cluster" or slora_pool is not None) and slora_pool is not None and adapter_ids is not None)
        )
        if not use_cluster_core and self._compiled_core is not None and not self.training:
            torch.compiler.cudagraph_mark_step_begin()
        bonus_blen = bridge.get_byte_lens(bonus_token_ids)
        if use_cluster_core:
            u_hidden = self._run_core_with_slora(
                ring_h,
                ring_e,
                ring_blen,
                bonus_e,
                bonus_blen,
                num_steps,
                slora_pool,
                adapter_ids,
                ring_valid_mask=ring_valid_mask,
            )
        else:
            runner = (
                self._compiled_core
                if (self._compiled_core is not None and not self.training)
                else self._run_core
            )
            u_hidden = runner(ring_h, ring_e, ring_blen, bonus_e, bonus_blen, num_steps)  # [B, K, 512]

        # Project canonical 512-d output through quantized (optionally TP-sharded) W_up^{(T)}
        eff_gain = self.out_gain / max(float(bridge.sigma_lm), 1e-6)
        scaled_u = u_hidden * eff_gain.to(u_hidden.dtype)
        top_k = min(self.cfg.viterbi_top_k, bridge.w_up.vocab_size)
        if bridge.w_up.tp_world_size > 1:
            unary_vals, cand_ids, full_logits = bridge.w_up.topk_logits_tp(
                scaled_u, top_k=top_k, logit_softcap=bridge.logit_softcap
            )
        else:
            full_logits = bridge.project_logits(scaled_u)  # [B, K, V_T]
            unary_vals, cand_ids = torch.topk(full_logits, k=top_k, dim=-1)  # [B, K, 16]

        if self._compiled_tail is not None and not self.training and temperature <= 0.0:
            w_dtype = self.viterbi.pred_proj.weight.dtype
            w_pred, w_succ = self.viterbi.gather_viterbi_rows(
                bridge, cand_ids, bonus_token_ids, dtype=w_dtype
            )
            draft_tokens, realized_scores, edge_scores, conf_logits, c_k, a_j = self._compiled_tail(
                w_pred, w_succ, unary_vals, cand_ids, u_hidden
            )
        else:
            edge_scores = self.viterbi.score_edges(
                bridge, cand_ids, unary_vals, u_hidden, bonus_token_ids
            )
            draft_tokens, realized_scores = self.viterbi.viterbi_decode(
                cand_ids, edge_scores, temperature=temperature
            )
            top2 = torch.topk(realized_scores, k=min(2, top_k), dim=-1).values
            margin = (top2[..., 0] - top2[..., 1]) if top2.shape[-1] >= 2 else top2[..., 0]
            conf_logits, c_k, a_j = self.confidence_head(u_hidden, margin)

        # Scale conditional survival by analytical bridge fidelity on misaligned/permuted bridges
        # (valid models have r2_out >= 0.65 -> factor 1.0; shuffled/corrupted bridges < 0.25 -> 0.0 -> K=0).
        if bridge.r2_out > 0.0 and bridge.r2_out < 0.50:
            fidelity = max(0.0, min(1.0, (bridge.r2_out - 0.25) / 0.25))
            c_k = c_k * fidelity
            a_j = torch.cumprod(c_k, dim=-1)

        eff_cost_ratios: Sequence[float] | torch.Tensor | None = step_cost_ratios
        if eff_cost_ratios is None and cost_table is not None and hasattr(cost_table, "step_cost_ratios"):
            eff_cost_ratios = cost_table.step_cost_ratios(num_steps)
            if k_max is None and hasattr(cost_table, "k_max"):
                k_max = int(cost_table.k_max)

        if break_even_thresholds is None:
            if cost_table is not None and hasattr(cost_table, "break_even_thresholds"):
                break_even_thresholds = cost_table.break_even_thresholds[:num_steps]
            else:
                break_even_thresholds = [0.20] * num_steps
        if isinstance(break_even_thresholds, torch.Tensor):
            thr_arg: Sequence[float] | torch.Tensor = break_even_thresholds
        else:
            t_key = (tuple(float(v) for v in break_even_thresholds), str(a_j.device))
            if self._cached_thr_key != t_key:
                self._cached_thr_tensor = torch.tensor(
                    t_key[0], dtype=a_j.dtype, device=a_j.device
                )
                self._cached_thr_key = t_key
            thr_arg = self._cached_thr_tensor  # type: ignore[assignment]
        trunc_lens = self.confidence_head.compute_truncated_lengths(
            a_j, thr_arg, k_max=k_max, step_cost_ratios=eff_cost_ratios
        )

        return AFHeaderOutput(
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

    def save_universal_checkpoint(
        self, path: str | Path, *, metadata: dict[str, str] | None = None
    ) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".safetensors.tmp")
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        meta = {
            "hidden_projection_mode": str(self.cfg.hidden_projection_mode),
            "tail_clamp_beta": str(float(self.cfg.tail_clamp_beta)),
        }
        if metadata:
            meta.update({str(k): str(v) for k, v in metadata.items()})
        save_safetensors(state, str(tmp), metadata=meta)
        tmp.replace(p)
        return p

    def load_universal_checkpoint(self, path: str | Path, device: torch.device | str = "cpu") -> None:
        with safe_open(str(path), framework="pt", device=str(device)) as f:
            meta = f.metadata() or {}
            state = {k: f.get_tensor(k) for k in f.keys()}
        with torch.no_grad():
            self.load_state_dict(state, strict=True)
        if "hidden_projection_mode" in meta:
            self.cfg.hidden_projection_mode = str(meta["hidden_projection_mode"])
        if "tail_clamp_beta" in meta:
            self.cfg.tail_clamp_beta = float(meta["tail_clamp_beta"])

    def clone_with_zeroed_core(self) -> "AFHeader":
        """Control #2 ablation (`Theta_core = 0`): zero out the 3 Conv-SwiGLU blocks and
        Viterbi pairwise transition weights while keeping stem/bridge projections intact."""
        import copy

        cloned = copy.deepcopy(self)
        cloned._compiled_core = None
        cloned._compiled_tail = None
        with torch.no_grad():
            for blk in cloned.blocks:
                for p in blk.parameters():
                    p.zero_()
            for p in cloned.viterbi.parameters():
                p.zero_()
        return cloned

    @torch.no_grad()
    def bridge_passthrough_forward(
        self,
        bridge: MountedAnchorBridge,
        *,
        ring_h: torch.Tensor,          # [B, 8, 512]
        num_steps: int = 4,
        break_even_thresholds: Sequence[float] | torch.Tensor | None = None,
        step_cost_ratios: Sequence[float] | torch.Tensor | None = None,
        cost_table: Any | None = None,
        k_max: int | None = None,
    ) -> AFHeaderOutput:
        """Pure linear bridge pass-through (`C0` floor): projects `h_tilde_t = Pi_in h_final`
        directly through `W_up` for all K slots with zero neural core transformation."""
        B = ring_h.shape[0]
        D = self.cfg.dim
        h_last = F.rms_norm(ring_h[:, -1:, :].to(self.step_fuse.weight.dtype), (D,))  # [B, 1, 512]
        u_hidden = h_last.expand(B, num_steps, D).contiguous()
        eff_gain = self.out_gain / max(float(bridge.sigma_lm), 1e-6)
        full_logits = bridge.project_logits(u_hidden * eff_gain.to(u_hidden.dtype))
        top_k = min(self.cfg.viterbi_top_k, full_logits.shape[-1])
        unary_vals, cand_ids = torch.topk(full_logits, k=top_k, dim=-1)
        draft_tokens = cand_ids[..., 0]
        top2 = unary_vals[..., : min(2, top_k)].float()
        margin = (top2[..., 0] - top2[..., 1]) if top2.shape[-1] >= 2 else top2[..., 0]
        conf_logits, c_k, a_j = self.confidence_head(u_hidden, margin)
        # Scale conditional survival by analytical bridge fidelity on misaligned/permuted bridges
        # (valid models have r2_out >= 0.65 -> factor 1.0; shuffled/corrupted bridges < 0.25 -> 0.0 -> K=0).
        if bridge.r2_out > 0.0 and bridge.r2_out < 0.50:
            fidelity = max(0.0, min(1.0, (bridge.r2_out - 0.25) / 0.25))
            c_k = c_k * fidelity
            a_j = torch.cumprod(c_k, dim=-1)

        if break_even_thresholds is None:
            break_even_thresholds = [0.20] * num_steps
        trunc_lens = self.confidence_head.compute_truncated_lengths(
            a_j, break_even_thresholds, k_max=k_max
        )
        edge_dummy = unary_vals.float().unsqueeze(2).expand(B, num_steps, top_k, top_k)
        return AFHeaderOutput(
            draft_tokens=draft_tokens,
            truncated_lengths=trunc_lens,
            cond_survival=c_k,
            prefix_survival=a_j,
            confidence_logits=conf_logits,
            candidate_ids=cand_ids,
            realized_scores=unary_vals.float(),
            edge_scores=edge_dummy,
            unary_logits=full_logits.new_empty(0),
        )


# Public alias matching enterprise cluster integration docs
UniSpecAFHeader = AFHeader
