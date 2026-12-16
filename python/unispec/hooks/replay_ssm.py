"""Dual-path state rollback for speculative decoding across Attention + Hybrid SSM layers.

Path A (Attention KV caches — MHA, GQA, MLA, sliding window):
  Truncates sequence length / slot pointers on rejected draft tokens in O(1).

Path B (Hybrid recurrent/linear layers — Mamba-2, Gated DeltaNet / KDA):
  Implements `ReplaySSM` input ring buffers of size `L + num_spec + 1` caching
  state-building inputs `(alpha_j, beta_j, k_j, v_j)` instead of cloning `(1 + num_spec)`
  full recurrent states. Draft rejection is an O(1) cursor rewind.
  Checkpoint state `S_ckpt` is strictly maintained in FP32 while draft output-only
  verification may execute in BF16/FP8, preventing cumulative FP16/BF16 drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

GDN_MAX_BUFFER_LEN = 32


@dataclass
class KVCacheSlotState:
    """Tracks sequence length and optional sliding window for an attention layer."""

    layer_idx: int
    kind: Literal["mha", "gqa", "mla", "sliding_window"] = "gqa"
    window_size: int | None = None
    seq_lens: dict[int, int] = None  # req_id -> committed token length

    def __post_init__(self) -> None:
        if self.seq_lens is None:
            self.seq_lens = {}


class KVCacheRollbackController:
    """O(1) sequence-length / slot-index rollback for attention KV caches."""

    def __init__(self) -> None:
        self.layers: dict[int, KVCacheSlotState] = {}
        # Optional live tensor KV buffers (req_id -> (K, V)) for standalone verification tests
        self._kv_tensors: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def register_layer(
        self,
        layer_idx: int,
        kind: Literal["mha", "gqa", "mla", "sliding_window"] = "gqa",
        window_size: int | None = None,
    ) -> None:
        self.layers[layer_idx] = KVCacheSlotState(
            layer_idx=layer_idx, kind=kind, window_size=window_size
        )

    def set_seq_len(self, req_id: int, seq_len: int) -> None:
        for st in self.layers.values():
            st.seq_lens[req_id] = seq_len

    def get_seq_len(self, layer_idx: int, req_id: int) -> int:
        return self.layers[layer_idx].seq_lens.get(req_id, 0)

    def advance_speculative(self, req_id: int, num_tokens: int) -> None:
        for st in self.layers.values():
            st.seq_lens[req_id] = st.seq_lens.get(req_id, 0) + num_tokens

    def rollback_rejected(self, req_id: int, num_rejected: int) -> None:
        """Truncate sequence length / KV cache slots by `num_rejected` in O(1)."""
        if num_rejected <= 0:
            return
        for layer_idx, st in self.layers.items():
            curr = st.seq_lens.get(req_id, 0)
            new_len = max(0, curr - num_rejected)
            st.seq_lens[req_id] = new_len
            key = (layer_idx, req_id)
            if key in self._kv_tensors:
                k, v = self._kv_tensors[key]
                self._kv_tensors[key] = (k[..., :new_len, :], v[..., :new_len, :])

    def append_kv_tensor(
        self, layer_idx: int, req_id: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_idx, req_id)
        if key in self._kv_tensors:
            k_old, v_old = self._kv_tensors[key]
            k_cat = torch.cat([k_old, k_new], dim=-2)
            v_cat = torch.cat([v_old, v_new], dim=-2)
        else:
            k_cat, v_cat = k_new, v_new
        st = self.layers[layer_idx]
        if st.window_size is not None and k_cat.shape[-2] > st.window_size:
            k_cat = k_cat[..., -st.window_size :, :]
            v_cat = v_cat[..., -st.window_size :, :]
        self._kv_tensors[key] = (k_cat, v_cat)
        st.seq_lens[req_id] = k_cat.shape[-2]
        return k_cat, v_cat


def _expand_gdn_kq_heads(t: torch.Tensor, num_v_heads: int, head_dim_axis: int) -> torch.Tensor:
    """Expand asymmetric GDN key/query heads (e.g. H_k=16 -> H_v=32 in Qwen3.5-4B)."""
    h_k = t.shape[head_dim_axis]
    if h_k == num_v_heads:
        return t
    if num_v_heads % h_k != 0:
        raise ValueError(f"num_v_heads={num_v_heads} must be a multiple of num_k_heads={h_k}")
    return t.repeat_interleave(num_v_heads // h_k, dim=head_dim_axis)


def step_gdn_exact(
    state_fp32: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-step Gated DeltaNet recurrence in FP32.

    Supports both symmetric (`H_k == H_v`) and asymmetric (`H_k != H_v`, e.g., Qwen3.5-4B
    `H_k = 16, H_v = 32, d = 128`, state `[32, 128, 128]`) head layouts.

    Shapes:
      state_fp32: [H_v, d_k, d_v] (float32)
      alpha:      [H_v]           decay factor in (0, 1]
      beta:       [H_v]           delta write gate in [0, 1]
      k, q:       [H_k, d_k]      (auto-expanded to H_v if H_k < H_v)
      v:          [H_v, d_v]
    """
    s = state_fp32.float()
    h_v = s.shape[0]
    a = alpha.float().view(h_v, 1, 1)
    b = beta.float().view(h_v, 1)
    kf = _expand_gdn_kq_heads(k.float(), h_v, head_dim_axis=0)
    vf = v.float()
    qf = _expand_gdn_kq_heads(q.float(), h_v, head_dim_axis=0)

    s_dec = a * s
    pred_v = torch.einsum("hd,hdv->hv", kf, s_dec)
    delta_v = b * (vf - pred_v)
    s_next = s_dec + torch.einsum("hd,hv->hdv", kf, delta_v)
    out = torch.einsum("hd,hdv->hv", qf, s_next)
    return out, s_next


def verify_gdn_triangular(
    state_ckpt_fp32: torch.Tensor,
    alphas: torch.Tensor,
    betas: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    qs: torch.Tensor,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Output-only parallel verification for Gated DeltaNet / KDA via a T x T triangular solve.

    Supports symmetric (`H_k == H_v`) and asymmetric (`H_k < H_v`, e.g. Qwen3.5-4B `H_k=16, H_v=32`)
    heads. Uses FP32 checkpoint state `state_ckpt_fp32` WITHOUT mutating or cloning per-token
    recurrent state matrices.

    Shapes:
      state_ckpt_fp32: [H_v, d_k, d_v]
      alphas, betas:   [T, H_v]
      ks, qs:          [T, H_k, d_k]
      vs:              [T, H_v, d_v]
    Returns:
      outputs:         [T, H_v, d_v] in `output_dtype`
    """
    T = ks.shape[0]
    H_v = state_ckpt_fp32.shape[0]
    device = ks.device
    if T == 0:
        return vs.new_empty((0, H_v, vs.shape[-1]), dtype=output_dtype)

    s0 = state_ckpt_fp32.float()  # [H_v, dk, dv]
    a = alphas.float().clamp(min=1e-7)  # [T, H_v]
    b = betas.float()  # [T, H_v]
    kf = _expand_gdn_kq_heads(ks.float(), H_v, head_dim_axis=1).transpose(0, 1)  # [H_v, T, dk]
    vf = vs.float().transpose(0, 1)  # [H_v, T, dv]
    qf = _expand_gdn_kq_heads(qs.float(), H_v, head_dim_axis=1).transpose(0, 1)  # [H_v, T, dk]

    # Cumulative log-decays: log_g[h, t] = sum_{m=0..t} log(alpha_m)
    log_a = torch.log(a.transpose(0, 1))  # [H, T]
    cum_log = torch.cumsum(log_a, dim=-1)  # [H, T]
    # Gamma_0[h, t] = prod_{m=0..t} alpha_m (decay from S_ckpt to step t)
    gamma_0 = torch.exp(cum_log)  # [H, T]

    # Pairwise decay matrix Gamma[h, i, j] = prod_{m=j+1..i} alpha_m for i >= j, 0 for i < j
    diff = cum_log.unsqueeze(2) - cum_log.unsqueeze(1)  # [H, T, T]
    tril_mask = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))
    strict_tril = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=-1)
    gamma_mat = torch.where(tril_mask, torch.exp(diff.clamp(max=20.0)), torch.zeros_like(diff))

    # Build unit lower-triangular system M = I + strict_tril(diag(beta) * Gamma * (K K^T))
    kk = torch.bmm(kf, kf.transpose(1, 2))  # [H, T, T]
    b_ht = b.transpose(0, 1)  # [H, T]
    lower = torch.where(
        strict_tril,
        b_ht.unsqueeze(2) * gamma_mat * kk,
        torch.zeros_like(kk),
    )
    eye = torch.eye(T, device=device, dtype=torch.float32).unsqueeze(0)
    M = eye + lower  # [H, T, T], unit lower-triangular

    # RHS: beta_t * (v_t - gamma_0[t] * (k_t^T S_ckpt))
    k_s0 = torch.bmm(kf, s0)  # [H, T, dv]
    rhs = b_ht.unsqueeze(2) * (vf - gamma_0.unsqueeze(2) * k_s0)  # [H, T, dv]

    # Solve M U = rhs via fast batched triangular solve
    U = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)  # [H, T, dv]

    # Output: o_t = gamma_0[t] * (q_t^T S_ckpt) + sum_{j<=t} gamma_{t,j} * (q_t^T k_j) * U_j
    q_s0 = torch.bmm(qf, s0)  # [H, T, dv]
    qk = torch.bmm(qf, kf.transpose(1, 2))  # [H, T, T]
    causal_attn = gamma_mat * qk  # [H, T, T] (already zeroed for j > i)
    out = gamma_0.unsqueeze(2) * q_s0 + torch.bmm(causal_attn, U)  # [H, T, dv]
    return out.transpose(0, 1).to(output_dtype)


class ReplaySSMBuffer:
    """ReplaySSM input ring buffer for Gated DeltaNet / KDA or Mamba-2 hybrid layers.

    Stores a checkpoint state `S_ckpt` in FP32 plus a fixed-capacity input ring buffer of
    size `B_window + num_spec + 1` (default window L=16). Draft verification runs
    output-only over `[committed_window .. committed_window + num_spec]` without mutating
    `S_ckpt`. On draft rejection, rewinding is an O(1) cursor update.
    """

    def __init__(
        self,
        num_heads: int,
        d_k: int,
        d_v: int,
        *,
        num_k_heads: int | None = None,
        window_len: int = 16,
        max_spec_tokens: int = 16,
        mode: Literal["gdn", "mamba2"] = "gdn",
        compute_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        if window_len > GDN_MAX_BUFFER_LEN:
            raise ValueError(
                f"window_len={window_len} exceeds GDN_MAX_BUFFER_LEN={GDN_MAX_BUFFER_LEN}"
            )
        self.num_heads = num_heads  # H_v (number of value / recurrent state heads)
        self.num_k_heads = num_k_heads if num_k_heads is not None else num_heads
        if self.num_heads % self.num_k_heads != 0:
            raise ValueError(
                f"num_heads (H_v={self.num_heads}) must be divisible by num_k_heads (H_k={self.num_k_heads})"
            )
        self.d_k = d_k
        self.d_v = d_v
        self.window_len = window_len
        self.max_spec_tokens = max_spec_tokens
        self.capacity = window_len + max_spec_tokens + 1
        self.mode = mode
        self.compute_dtype = compute_dtype
        self.device = torch.device(device)

        # Checkpoint state strictly in FP32 to prevent recurrent state rounding drift: [H_v, d_k, d_v]
        self.state_ckpt_fp32 = torch.zeros(
            num_heads, d_k, d_v, dtype=torch.float32, device=self.device
        )

        # Preallocated ring buffers (CUDA-graph friendly static shapes)
        self.alpha_buf = torch.ones(
            self.capacity, num_heads, dtype=torch.float32, device=self.device
        )
        self.beta_buf = torch.zeros(
            self.capacity, num_heads, dtype=torch.float32, device=self.device
        )
        self.k_buf = torch.zeros(
            self.capacity, self.num_k_heads, d_k, dtype=compute_dtype, device=self.device
        )
        self.v_buf = torch.zeros(
            self.capacity, num_heads, d_v, dtype=compute_dtype, device=self.device
        )

        # Number of committed (accepted, unflushed) inputs currently in the buffer
        self.committed_len: int = 0
        # Active cursor (committed_len + speculative pending tokens)
        self.cursor: int = 0
        self.flush_count: int = 0
        self.rewind_count: int = 0

    def reset(self) -> None:
        self.state_ckpt_fp32.zero_()
        self.committed_len = 0
        self.cursor = 0
        self.flush_count = 0
        self.rewind_count = 0

    def _flush_committed_to_ckpt(self, num_to_flush: int) -> None:
        """Advance FP32 checkpoint state `S_ckpt` over the oldest `num_to_flush` committed records."""
        if num_to_flush <= 0:
            return
        s = self.state_ckpt_fp32
        for idx in range(num_to_flush):
            if self.mode == "gdn":
                _, s = step_gdn_exact(
                    s,
                    self.alpha_buf[idx],
                    self.beta_buf[idx],
                    self.k_buf[idx],
                    self.v_buf[idx],
                    self.k_buf[idx],
                )
            else:
                # Mamba-2 linear SSM recurrence: S_t = alpha_t * S_{t-1} + outer(k_t, v_t)
                a = self.alpha_buf[idx].float().view(-1, 1, 1)
                kf = self.k_buf[idx].float()
                vf = self.v_buf[idx].float()
                s = a * s + torch.einsum("hd,hv->hdv", kf, vf)
        self.state_ckpt_fp32.copy_(s)

        rem = self.committed_len - num_to_flush
        if rem > 0:
            self.alpha_buf[:rem].copy_(self.alpha_buf[num_to_flush : self.committed_len])
            self.beta_buf[:rem].copy_(self.beta_buf[num_to_flush : self.committed_len])
            self.k_buf[:rem].copy_(self.k_buf[num_to_flush : self.committed_len])
            self.v_buf[:rem].copy_(self.v_buf[num_to_flush : self.committed_len])
        self.committed_len = rem
        self.cursor = rem
        self.flush_count += 1

    def verify_speculative_chunk(
        self,
        alphas: torch.Tensor,
        betas: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        qs: torch.Tensor,
    ) -> torch.Tensor:
        """Run output-only speculative verification over a chunk of `S` tokens without cloning S_ckpt.

        Writes the `S` candidate inputs into `[committed_len .. committed_len + S)` and
        computes the exact outputs for those `S` tokens using `S_ckpt` (FP32) + all
        unflushed inputs in `[0 .. committed_len + S)`.
        """
        S = ks.shape[0]
        if self.committed_len + S > self.capacity:
            self._flush_committed_to_ckpt(self.committed_len)
        if S > self.capacity:
            raise ValueError(f"Speculative chunk size {S} exceeds ring capacity {self.capacity}")

        start = self.committed_len
        end = start + S
        self.alpha_buf[start:end].copy_(alphas.float())
        self.beta_buf[start:end].copy_(betas.float())
        self.k_buf[start:end].copy_(ks.to(self.compute_dtype))
        self.v_buf[start:end].copy_(vs.to(self.compute_dtype))
        self.cursor = end

        # Build query tensor for the full active window [0 .. end)
        # Only outputs for [start .. end) are returned to the verifier.
        q_full = torch.zeros(end, self.num_k_heads, self.d_k, dtype=qs.dtype, device=self.device)
        q_full[start:end].copy_(qs)

        if self.mode == "gdn":
            out_full = verify_gdn_triangular(
                self.state_ckpt_fp32,
                self.alpha_buf[:end],
                self.beta_buf[:end],
                self.k_buf[:end],
                self.v_buf[:end],
                q_full,
                output_dtype=self.compute_dtype,
            )
            return out_full[start:end]
        else:
            # Output-only Mamba-2 replay against FP32 S_ckpt (never mutating S_ckpt)
            s = self.state_ckpt_fp32.clone()
            outs = []
            for idx in range(end):
                a = self.alpha_buf[idx].float().view(-1, 1, 1)
                kf = self.k_buf[idx].float()
                vf = self.v_buf[idx].float()
                s = a * s + torch.einsum("hd,hv->hdv", kf, vf)
                if idx >= start:
                    qf = q_full[idx].float()
                    outs.append(torch.einsum("hd,hdv->hv", qf, s).to(self.compute_dtype))
            return torch.stack(outs, dim=0)

    def commit_and_rewind(self, num_accepted: int) -> None:
        """O(1) cursor rewind on rejection; flushes to FP32 S_ckpt only when window fills."""
        pending = self.cursor - self.committed_len
        if num_accepted < 0 or num_accepted > pending:
            raise ValueError(
                f"num_accepted={num_accepted} out of bounds for pending={pending}"
            )
        num_rejected = pending - num_accepted
        if num_rejected > 0:
            self.rewind_count += 1
        self.committed_len += num_accepted
        self.cursor = self.committed_len
        if self.committed_len >= self.window_len:
            self._flush_committed_to_ckpt(self.committed_len)

    def materialize_current_state_fp32(self) -> torch.Tensor:
        """Materialize the exact FP32 recurrent state at `committed_len` (for parity testing)."""
        s = self.state_ckpt_fp32.clone()
        for idx in range(self.committed_len):
            if self.mode == "gdn":
                _, s = step_gdn_exact(
                    s,
                    self.alpha_buf[idx],
                    self.beta_buf[idx],
                    self.k_buf[idx],
                    self.v_buf[idx],
                    self.k_buf[idx],
                )
            else:
                a = self.alpha_buf[idx].float().view(-1, 1, 1)
                s = a * s + torch.einsum(
                    "hd,hv->hdv", self.k_buf[idx].float(), self.v_buf[idx].float()
                )
        return s


class DualPathRollbackManager:
    """Unified dual-path rollback across Attention KV caches and ReplaySSM hybrid layers."""

    def __init__(self) -> None:
        self.kv = KVCacheRollbackController()
        self.ssm_layers: dict[tuple[int, int], ReplaySSMBuffer] = {}

    def register_attention_layer(
        self,
        layer_idx: int,
        kind: Literal["mha", "gqa", "mla", "sliding_window"] = "gqa",
        window_size: int | None = None,
    ) -> None:
        self.kv.register_layer(layer_idx, kind=kind, window_size=window_size)

    def register_ssm_buffer(
        self, layer_idx: int, req_id: int, buf: ReplaySSMBuffer
    ) -> None:
        self.ssm_layers[(layer_idx, req_id)] = buf

    def commit_and_rollback(
        self, req_id: int, num_drafted: int, num_accepted: int
    ) -> None:
        """Apply O(1) rollback across both KV caches and ReplaySSM buffers."""
        num_rejected = max(0, num_drafted - num_accepted)
        self.kv.rollback_rejected(req_id, num_rejected)
        for (_layer_idx, r_id), buf in self.ssm_layers.items():
            if r_id == req_id:
                buf.commit_and_rewind(num_accepted)
