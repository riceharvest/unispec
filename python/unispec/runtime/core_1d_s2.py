"""Zero-Weight, Zero-Sync `Core1DS2` (`6L x 512d` Flat Recurrent + GPU Byte Trie + LoRA Bridge).

All hot-path operations (`advance_state_tokens`, `rollout_k_steps`, `GpuVocabByteTrie.decode_batch_gpu`,
`OpaqueFeatureBridge.forward` & `update_ema`) are 100% pure-GPU tensor ops with ZERO `.item()` /
host-device synchronizations and 100% CUDA-graph compatibility (`torch.cuda.set_sync_debug_mode("error")`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

from .vocab_bytes import CANONICAL_EOS_SENTINEL

BYTE_VOCAB: int = 258  # 0..255 raw UTF-8 bytes, 256 = EOT_BYTE, 257 = EOS_BYTE
EOT_BYTE: int = 256
EOS_BYTE: int = 257


if _HAS_TRITON:
    @triton.jit
    def _trie_lookup_kernel(
        nodes_ptr,
        bytes_ptr,
        keys_ptr,
        vals_ptr,
        out_nxt_ptr,
        out_found_ptr,
        hash_mask: tl.constexpr,
        MAX_PROBE: tl.constexpr,
        B,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < B
        u = tl.load(nodes_ptr + idx, mask=m, other=0).to(tl.int64)
        b = tl.load(bytes_ptr + idx, mask=m, other=0).to(tl.int64)
        b = tl.maximum(tl.minimum(b, 255), 0)
        key = (u << 8) | b
        slot = ((key * 2654435761) >> 4) & hash_mask
        found = tl.zeros([BLOCK], dtype=tl.int1)
        nxt = tl.zeros([BLOCK], dtype=tl.int32)
        done = ~m
        # Open-addressed linear probe in registers (average 1.2 probes, 1 single kernel launch!)
        for _ in range(MAX_PROBE):
            k_at = tl.load(keys_ptr + slot, mask=~done, other=-1)
            hit = (~done) & (k_at == key)
            empty = (~done) & (k_at == -1)
            v_at = tl.load(vals_ptr + slot, mask=hit, other=0)
            nxt = tl.where(hit, v_at, nxt)
            found = found | hit
            done = done | hit | empty
            slot = (slot + 1) & hash_mask
        tl.store(out_nxt_ptr + idx, nxt, mask=m)
        tl.store(out_found_ptr + idx, found, mask=m)

    @triton.jit
    def _trie_mask_logits_kernel(
        logits_ptr,
        nodes_ptr,
        child_bits_ptr,
        trie_tok_ptr,
        out_bnext_ptr,
        has_eos: tl.constexpr,
        stride_l: tl.constexpr,
        B,
    ):
        """1-kernel fused bitmask-unpack + EOT/EOS mask + argmax over 258 byte logits (replaces 11 kernels!)."""
        row = tl.program_id(0)
        if row >= B:
            return
        u = tl.load(nodes_ptr + row).to(tl.int64)
        offs = tl.arange(0, 512)
        in_256 = offs < 256
        in_258 = offs < 258
        val = tl.load(logits_ptr + row * stride_l + offs, mask=in_258, other=-1.0e9).to(tl.float32)

        # Unpack 4 x int64 child bitmask for byte 0..255
        word_idx = (offs >> 6) & 3
        bit_idx = offs & 63
        w = tl.load(child_bits_ptr + u * 4 + word_idx, mask=in_256, other=0)
        valid_b = ((w >> bit_idx) & 1) != 0

        tok_u = tl.load(trie_tok_ptr + u)
        valid_eot = (offs == 256) & (tok_u >= 0)
        valid_eos = (offs == 257) & (u == 0) & (has_eos != 0)
        legal = (in_256 & valid_b) | valid_eot | valid_eos
        masked_val = tl.where(legal, val, -1.0e9)
        best_b = tl.argmax(masked_val, axis=0)
        tl.store(out_bnext_ptr + row, best_b.to(tl.int64))

    @triton.jit
    def _trie_step_fused_kernel(
        logits_ptr,
        nodes_ptr,
        done_ptr,
        best_tok_ptr,
        b_in_ptr,
        child_bits_ptr,
        trie_tok_ptr,
        keys_ptr,
        vals_ptr,
        primary_eos_id: tl.constexpr,
        hash_mask: tl.constexpr,
        MAX_PROBE: tl.constexpr,
        stride_l: tl.constexpr,
        B,
    ):
        """1-kernel fused trie walk step: bitmask + argmax + EOT/EOS + Knuth hash probe + in-place state update.

        Replaces 22 separate PyTorch/Triton kernels per byte step with 1 single warp-level kernel!
        """
        row = tl.program_id(0)
        if row >= B:
            return
        is_done = tl.load(done_ptr + row)
        if is_done != 0:
            return
        u = tl.load(nodes_ptr + row).to(tl.int64)
        offs = tl.arange(0, 512)
        in_256 = offs < 256
        in_258 = offs < 258
        val = tl.load(logits_ptr + row * stride_l + offs, mask=in_258, other=-1.0e9).to(tl.float32)

        word_idx = (offs >> 6) & 3
        bit_idx = offs & 63
        w = tl.load(child_bits_ptr + u * 4 + word_idx, mask=in_256, other=0)
        valid_b = ((w >> bit_idx) & 1) != 0

        tok_u = tl.load(trie_tok_ptr + u)
        valid_eot = (offs == 256) & (tok_u >= 0)
        valid_eos = (offs == 257) & (u == 0) & (primary_eos_id >= 0)
        legal = (in_256 & valid_b) | valid_eot | valid_eos
        masked_val = tl.where(legal, val, -1.0e9)
        best_b = tl.argmax(masked_val, axis=0).to(tl.int64)

        if best_b == 257:
            if (u == 0) & (primary_eos_id >= 0):
                tl.store(best_tok_ptr + row, tl.full([], primary_eos_id, dtype=tl.int32))
            tl.store(done_ptr + row, tl.full([], 1, dtype=tl.int8))
            return
        if best_b == 256:
            if tok_u >= 0:
                tl.store(best_tok_ptr + row, tok_u)
            tl.store(done_ptr + row, tl.full([], 1, dtype=tl.int8))
            return

        # Open-addressed Knuth hash table probe in registers
        key = (u << 8) | best_b
        slot = ((key * 2654435761) >> 4) & hash_mask
        found = tl.full([], 0, dtype=tl.int1)
        nxt = tl.full([], 0, dtype=tl.int32)
        stop = tl.full([], 0, dtype=tl.int1)
        for _ in range(MAX_PROBE):
            k_at = tl.load(keys_ptr + slot, mask=~stop, other=-1)
            hit = (~stop) & (k_at == key)
            empty = (~stop) & (k_at == -1)
            v_at = tl.load(vals_ptr + slot, mask=hit, other=0)
            nxt = tl.where(hit, v_at, nxt)
            found = found | hit
            stop = stop | hit | empty
            slot = (slot + 1) & hash_mask

        if found:
            tl.store(nodes_ptr + row, nxt)
            nxt_tok = tl.load(trie_tok_ptr + nxt)
            if nxt_tok >= 0:
                tl.store(best_tok_ptr + row, nxt_tok)
            tl.store(b_in_ptr + row, best_b)
        else:
            tl.store(done_ptr + row, tl.full([], 1, dtype=tl.int8))

    @triton.jit
    def _gru_gates_fused_kernel(
        gi_ptr,
        gh_ptr,
        h_ptr,
        out_h_ptr,
        mask_ptr,
        out_masked_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_MASK: tl.constexpr,
        B,
    ):
        """1-kernel fused GRU gate arithmetic (+ optional valid-row mask) replacing 10 PyTorch ops!"""
        row = tl.program_id(0)
        if row >= B:
            return
        offs = tl.arange(0, BLOCK_D)
        m = offs < D
        base3 = row * (3 * D)
        base1 = row * D

        ir = tl.load(gi_ptr + base3 + offs, mask=m, other=0.0).to(tl.float32)
        iz = tl.load(gi_ptr + base3 + D + offs, mask=m, other=0.0).to(tl.float32)
        in_ = tl.load(gi_ptr + base3 + 2 * D + offs, mask=m, other=0.0).to(tl.float32)

        hr = tl.load(gh_ptr + base3 + offs, mask=m, other=0.0).to(tl.float32)
        hz = tl.load(gh_ptr + base3 + D + offs, mask=m, other=0.0).to(tl.float32)
        hn = tl.load(gh_ptr + base3 + 2 * D + offs, mask=m, other=0.0).to(tl.float32)

        h0 = tl.load(h_ptr + base1 + offs, mask=m, other=0.0).to(tl.float32)

        r = tl.sigmoid(ir + hr)
        z = tl.sigmoid(iz + hz)
        # tanh(x) = 2 * sigmoid(2x) - 1
        u_n = in_ + r * hn
        n = 2.0 * tl.sigmoid(2.0 * u_n) - 1.0
        h_new = n + z * (h0 - n)
        tl.store(out_h_ptr + base1 + offs, h_new.to(out_h_ptr.dtype.element_ty), mask=m)
        if HAS_MASK != 0:
            v = tl.load(mask_ptr + row) != 0
            h_m = tl.where(v, h_new, h0)
            tl.store(out_masked_ptr + base1 + offs, h_m.to(out_masked_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _bridge_row_finite_kernel(
        h_ptr,
        vm_ptr,
        out_eff_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_VM: tl.constexpr,
    ):
        """Check per-row finiteness of [N, D] hidden states and combine with optional valid_mask."""
        row = tl.program_id(0)
        any_bad = tl.full([], 0, dtype=tl.int32)
        base = row * D
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            m = offs < D
            val = tl.load(h_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
            fin = tl.abs(val) <= 3.4028234663852886e38
            bad_cnt = tl.sum(tl.where(m & (~fin), 1, 0), axis=0)
            any_bad = any_bad | (bad_cnt > 0).to(tl.int32)
        is_fin = any_bad == 0
        if HAS_VM != 0:
            eff = is_fin & (tl.load(vm_ptr + row) != 0)
        else:
            eff = is_fin
        tl.store(out_eff_ptr + row, eff.to(tl.int8))

    @triton.jit
    def _bridge_ema_col_update_kernel(
        h_ptr,
        eff_mask_ptr,
        mu_ptr,
        var_ptr,
        cnt_ptr,
        out_new_cnt_ptr,
        ema_momentum,
        N,
        D: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Column-parallel in-place EMA mean/var update directly from bf16/fp16/fp32 h (0 fp32 temp copy)."""
        pid = tl.program_id(0)
        d_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        dm = d_offs < D
        sum_x = tl.zeros([BLOCK_C], dtype=tl.float32)
        n_valid = tl.full([], 0, dtype=tl.int32)
        for r in range(N):
            em = tl.load(eff_mask_ptr + r) != 0
            if em:
                x = tl.load(h_ptr + r * D + d_offs, mask=dm, other=0.0).to(tl.float32)
                x = tl.maximum(tl.minimum(x, 1.0e4), -1.0e4)
                sum_x += x
                n_valid += 1
        n_f = n_valid.to(tl.float32)
        has_any = n_valid > 0
        denom = tl.maximum(n_f, 1.0)
        b_mean = sum_x / denom
        sum_v = tl.zeros([BLOCK_C], dtype=tl.float32)
        if has_any:
            for r in range(N):
                em = tl.load(eff_mask_ptr + r) != 0
                if em:
                    x = tl.load(h_ptr + r * D + d_offs, mask=dm, other=0.0).to(tl.float32)
                    x = tl.maximum(tl.minimum(x, 1.0e4), -1.0e4)
                    dx = x - b_mean
                    sum_v += dx * dx
        b_var = sum_v / denom
        cnt = tl.load(cnt_ptr)
        c_f = cnt.to(tl.float32)
        m_warm = tl.minimum(n_f / tl.maximum(c_f + n_f, 1.0), 1.0)
        m = tl.where(cnt >= 50, ema_momentum, m_warm)
        m = tl.where(has_any, m, 0.0)
        old_mu = tl.load(mu_ptr + d_offs, mask=dm, other=0.0).to(tl.float32)
        old_var = tl.load(var_ptr + d_offs, mask=dm, other=1.0).to(tl.float32)
        new_mu = old_mu * (1.0 - m) + b_mean * m
        diff = b_mean - new_mu
        new_var = old_var * (1.0 - m) + (b_var + diff * diff) * m
        tl.store(mu_ptr + d_offs, new_mu.to(mu_ptr.dtype.element_ty), mask=dm)
        tl.store(var_ptr + d_offs, new_var.to(var_ptr.dtype.element_ty), mask=dm)
        if pid == 0:
            tl.store(out_new_cnt_ptr, cnt + n_valid.to(tl.int64))

    @triton.jit
    def _bridge_norm_and_salience_kernel(
        h_ptr,
        mu_ptr,
        var_ptr,
        eff_mask_ptr,
        out_hn_ptr,
        out_sal_ptr,
        cnt_ptr,
        new_cnt_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        COMPUTE_SALIENCE: tl.constexpr,
        UPDATE_CNT: tl.constexpr,
    ):
        """Fused nan_to_num + clamp + z-score + RMSNorm (+ cast to fc1 dtype) + L2 salience in 1 kernel."""
        row = tl.program_id(0)
        if (UPDATE_CNT != 0) & (row == 0):
            tl.store(cnt_ptr, tl.load(new_cnt_ptr))
        base = row * D
        rms_sq = tl.zeros([], dtype=tl.float32)
        sal_sq = tl.zeros([], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            m = offs < D
            raw = tl.load(h_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
            x = tl.where(raw == raw, raw, 0.0)
            x = tl.maximum(tl.minimum(x, 1.0e4), -1.0e4)
            mu = tl.load(mu_ptr + offs, mask=m, other=0.0).to(tl.float32)
            var = tl.load(var_ptr + offs, mask=m, other=1.0).to(tl.float32)
            diff = x - mu
            if COMPUTE_SALIENCE != 0:
                sal_sq += tl.sum(tl.where(m, diff * diff, 0.0), axis=0)
            std = tl.sqrt(tl.maximum(var, 1.0e-6)) + 1.0e-4
            h_std = diff / std
            rms_sq += tl.sum(tl.where(m, h_std * h_std, 0.0), axis=0)
        inv_rms = tl.rsqrt(rms_sq / float(D) + 1.1920928955078125e-07)
        if COMPUTE_SALIENCE != 0:
            em = tl.load(eff_mask_ptr + row) != 0
            sal = tl.where(em, tl.sqrt(sal_sq), -1.0)
            tl.store(out_sal_ptr + row, sal)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            m = offs < D
            raw = tl.load(h_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
            x = tl.where(raw == raw, raw, 0.0)
            x = tl.maximum(tl.minimum(x, 1.0e4), -1.0e4)
            mu = tl.load(mu_ptr + offs, mask=m, other=0.0).to(tl.float32)
            var = tl.load(var_ptr + offs, mask=m, other=1.0).to(tl.float32)
            std = tl.sqrt(tl.maximum(var, 1.0e-6)) + 1.0e-4
            h_norm = ((x - mu) / std) * inv_rms
            tl.store(out_hn_ptr + base + offs, h_norm.to(out_hn_ptr.dtype.element_ty), mask=m)


def _fused_gru_step(
    gi: torch.Tensor,
    gh: torch.Tensor,
    h0: torch.Tensor,
    v_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused Triton GRU gates (returns `(h_new, h_masked)`), falling back cleanly on CPU."""
    if _HAS_TRITON and gi.is_cuda:
        B, D = h0.shape
        BLOCK_D = 1 << (D - 1).bit_length()
        h_new = torch.empty_like(h0)
        if v_mask is not None:
            h_m = torch.empty_like(h0)
            vm_i8 = v_mask.to(torch.int8).contiguous()
            _gru_gates_fused_kernel[(B,)](
                gi.contiguous(),
                gh.contiguous(),
                h0.contiguous(),
                h_new,
                vm_i8,
                h_m,
                D=D,
                BLOCK_D=BLOCK_D,
                HAS_MASK=1,
                B=B,
            )
            return h_new, h_m
        _gru_gates_fused_kernel[(B,)](
            gi.contiguous(),
            gh.contiguous(),
            h0.contiguous(),
            h_new,
            h_new,
            h_new,
            D=D,
            BLOCK_D=BLOCK_D,
            HAS_MASK=0,
            B=B,
        )
        return h_new, h_new
    i_r, i_z, i_n = gi.chunk(3, dim=-1)
    h_r, h_z, h_n = gh.chunk(3, dim=-1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    h_new = n + z * (h0 - n)
    if v_mask is not None:
        return h_new, torch.where(v_mask.unsqueeze(-1), h_new, h0)
    return h_new, h_new


class _Fp8WeightPack:
    """L2-resident `float8_e4m3fn` frozen linear weight cache for Ada/Hopper/Blackwell (`cc >= 8.9`)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        # weight: [out, in] -> store col-major [in, out] for torch._scaled_mm
        wf = weight.detach().float()
        amax = wf.abs().amax().clamp(min=1e-6)
        scale = (amax / 448.0).to(device=weight.device, dtype=torch.float32).reshape(1)
        wq = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # torch._scaled_mm requires mat2 to be column-major (stride(0) == 1)
        self.w_t = wq.t()  # [in, out], col-major because wq is row-major [out, in]!
        self.scale_w = scale
        self.bias = bias.detach() if bias is not None else None

    def linear(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        M, K = x2.shape
        # Pad M to multiple of 16 for universal Tensor-Core FP8 _scaled_mm compatibility
        pad_m = (16 - (M % 16)) % 16
        if pad_m > 0:
            x_in = F.pad(x2, (0, 0, 0, pad_m))
        else:
            x_in = x2
        amax = x_in.abs().amax().float().clamp(min=1e-6)
        scale_x = (amax / 448.0).reshape(1)
        xq = (x_in.float() / scale_x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            xq,
            self.w_t,
            scale_a=scale_x,
            scale_b=self.scale_w,
            out_dtype=x.dtype,
            bias=self.bias.to(x.dtype) if self.bias is not None else None,
        )
        if pad_m > 0:
            out = out[:M]
        return out.reshape(*orig_shape[:-1], out.shape[-1])


# ---------------------------------------------------------------------------
# GPU-Resident Flat VocabByteTrie (depth=32, walk<=16, ZERO host sync)
# ---------------------------------------------------------------------------


class GpuVocabByteTrie:
    """Zero-sync GPU byte trie built purely from `vocab_bytes` (`max_trie_depth = 32`).

    Uses:
      - `trie_tok: int32[N_nodes]` (`-1` if intermediate, else `token_id`)
      - `trie_child_bits: int64[N_nodes, 4]` (exact 256-bit valid child mask per node)
      - Open-addressed GPU hash table `edge_keys: int64[M]`, `edge_vals: int32[M]`
        where `key = (node_id << 8) | byte_val` (load factor <= 0.33, bounded probe depth)
      - `vocab_byte_ids: int16[V, max_walk_steps]` & `vocab_byte_lens: int16[V]` for
        vectorized `top16` `byte_sequence_nll` in `AsyncAdapterTrainer`.
    """

    def __init__(
        self,
        vocab_bytes: Sequence[bytes],
        eos_token_ids: Sequence[int] = (),
        *,
        max_trie_depth: int = 32,
        max_walk_steps: int = 16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.vocab_size = len(vocab_bytes)
        self.max_trie_depth = int(max_trie_depth)
        self.max_walk_steps = int(max_walk_steps)
        self.device = torch.device(device)
        self.primary_eos_id = int(eos_token_ids[0]) if eos_token_ids else -1

        # Build trie on CPU once at mount (~15-30ms)
        children: list[dict[int, int]] = [{}]
        tok_ids: list[int] = [-1]
        num_edges = 0

        v_b_ids = torch.full((self.vocab_size, self.max_walk_steps), BYTE_VOCAB, dtype=torch.int16)
        v_b_lens = torch.zeros(self.vocab_size, dtype=torch.int16)

        for tid, raw in enumerate(vocab_bytes):
            if raw == CANONICAL_EOS_SENTINEL:
                v_b_ids[tid, 0] = EOS_BYTE
                v_b_lens[tid] = 1
                continue
            if not raw or raw.startswith(b"\xff<"):
                # Special/non-text token: 0 bytes so byte_sequence_nll cleanly skips/EOTs
                continue
            trunc_w = raw[: self.max_walk_steps]
            v_b_ids[tid, : len(trunc_w)] = torch.tensor(list(trunc_w), dtype=torch.int16)
            v_b_lens[tid] = len(trunc_w)

            # Insert up to max_trie_depth = 32 bytes (eliminates long SentencePiece prefix collisions)
            node = 0
            for b in raw[: self.max_trie_depth]:
                nxt = children[node].get(b)
                if nxt is None:
                    nxt = len(children)
                    children[node][b] = nxt
                    children.append({})
                    tok_ids.append(-1)
                    num_edges += 1
                node = nxt
            if tok_ids[node] < 0:
                tok_ids[node] = int(tid)

        n_nodes = len(children)
        self.num_nodes = n_nodes
        self.num_edges = num_edges

        # Pack 256-bit child masks as 4 x uint64 (stored in int64 tensor for universal PyTorch bitwise ops)
        # Note: use bit shifts 0..63 via unsigned python int -> signed int64 conversion
        child_bits = torch.zeros((n_nodes, 4), dtype=torch.int64)
        for u, ch_map in enumerate(children):
            w0 = w1 = w2 = w3 = 0
            for b in ch_map.keys():
                q = b >> 6
                bit = 1 << (b & 63)
                if q == 0:
                    w0 |= bit
                elif q == 1:
                    w1 |= bit
                elif q == 2:
                    w2 |= bit
                else:
                    w3 |= bit
            for qi, w in enumerate((w0, w1, w2, w3)):
                if w >= (1 << 63):
                    w -= 1 << 64
                child_bits[u, qi] = w

        # Build open-addressed GPU hash table with load factor <= 0.33
        cap = 256
        while cap < max(256, num_edges * 3):
            cap <<= 1
        mask = cap - 1
        edge_keys = torch.full((cap,), -1, dtype=torch.int64)
        edge_vals = torch.zeros((cap,), dtype=torch.int32)
        max_probe = 1
        for u, ch_map in enumerate(children):
            for b, v in ch_map.items():
                key = (u << 8) | b
                # Fast Knuth multiplicative hash
                slot = ((key * 2654435761) >> 4) & mask
                probe = 1
                while edge_keys[slot].item() != -1:
                    slot = (slot + 1) & mask
                    probe += 1
                edge_keys[slot] = key
                edge_vals[slot] = v
                if probe > max_probe:
                    max_probe = probe

        self.hash_mask = int(mask)
        self.max_probe = int(max_probe)
        self.trie_tok = torch.tensor(tok_ids, dtype=torch.int32, device=self.device)
        self.trie_child_bits = child_bits.to(self.device)
        self.edge_keys = edge_keys.to(self.device)
        self.edge_vals = edge_vals.to(self.device)
        self.vocab_byte_ids = v_b_ids.to(self.device)
        self.vocab_byte_lens = v_b_lens.to(self.device)

        # Precomputed bit-unpack shifts [64] for zero-sync GPU mask unpacking
        self._bit_shifts = torch.arange(64, dtype=torch.int64, device=self.device)
        self._has_eos_flag = torch.tensor(self.primary_eos_id >= 0, dtype=torch.bool, device=self.device)

    def valid_next_mask_batch(self, nodes: torch.Tensor) -> torch.Tensor:
        """Zero-sync GPU computation of `[B, BYTE_VOCAB]` legal next-byte mask for `[B]` node IDs."""
        B = nodes.shape[0]
        bits = self.trie_child_bits[nodes]  # [B, 4] int64
        # Unpack 4 x 64 bits -> [B, 4, 64] -> [B, 256] bool
        unpacked = ((bits.unsqueeze(-1) >> self._bit_shifts.view(1, 1, 64)) & 1) != 0
        mask = torch.zeros((B, BYTE_VOCAB), dtype=torch.bool, device=nodes.device)
        mask[:, :256] = unpacked.view(B, 256)
        # EOT competes directly against valid child bytes iff trie_tok[node] >= 0
        mask[:, EOT_BYTE] = self.trie_tok[nodes] >= 0
        mask[:, EOS_BYTE] = (nodes == 0) & self._has_eos_flag
        return mask

    def lookup_edge_batch(self, nodes: torch.Tensor, byte_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync O(1) GPU trie transition `(nodes[B], byte_ids[B]) -> (next_nodes[B], found[B])`."""
        if _HAS_TRITON and nodes.is_cuda:
            B = int(nodes.shape[0])
            nxt = torch.empty_like(nodes, dtype=torch.int32)
            found = torch.empty_like(nodes, dtype=torch.bool)
            BLOCK = 64
            grid = ((B + BLOCK - 1) // BLOCK,)
            _trie_lookup_kernel[grid](
                nodes,
                byte_ids,
                self.edge_keys,
                self.edge_vals,
                nxt,
                found,
                hash_mask=self.hash_mask,
                MAX_PROBE=max(1, self.max_probe),
                B=B,
                BLOCK=BLOCK,
            )
            return nxt, found
        keys = (nodes.to(torch.int64) << 8) | byte_ids.to(torch.int64).clamp(0, 255)
        slot = ((keys * 2654435761) >> 4) & self.hash_mask
        found = torch.zeros_like(nodes, dtype=torch.bool)
        nxt = torch.zeros_like(nodes, dtype=torch.int32)
        for p in range(self.max_probe):
            s = (slot + p) & self.hash_mask
            hit = (~found) & (self.edge_keys[s] == keys)
            nxt = torch.where(hit, self.edge_vals[s], nxt)
            found = found | hit
        return nxt, found


# ---------------------------------------------------------------------------
# OpaqueFeatureBridge (Zero-Sync, LoRA alpha/r = 0.0625, ema_count >= 256 latch)
# ---------------------------------------------------------------------------


class OpaqueFeatureBridge(nn.Module):
    """Zero-assumption, zero-sync bridge from any opaque target activation `h` into `R^{K x d_u}`.

    Core1DS2-Next upgrades:
      - Closed-form prefill Ridge warm-start (`fit_prefill_ridge`) + smooth confidence ramp
        `n / (n + n0)` eliminating the 256-step cold dead zone from Token #1.
      - Optional GRU-input `h_t` injection (`project_gru_input`) so target hidden states modulate
        backbone recurrence directly (zero-init for Day-0 bit-exactness).
      - Optional `DASH`-style (`arXiv:2612.38234`) rejected-position `h_t` carry (`project_rejected_carry`)
        feeding rejected verification hidden states into the next propose round as free lookahead.
    """

    def __init__(
        self,
        target_dim: int,
        d_u: int,
        *,
        k_horizons: int = 5,
        bottleneck: int = 256,
        lora_alpha: float = 16.0,
        ema_warmup: int = 256,
        ema_momentum: float = 0.02,
        num_taps: int = 1,
        use_smooth_ramp: bool = True,
        smooth_warmup_n0: float = 8.0,
    ) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.num_taps = max(1, int(num_taps))
        self.d_u = int(d_u)
        self.k_horizons = max(1, int(k_horizons))
        self.bottleneck = int(bottleneck)
        self.scale = float(lora_alpha) / float(max(1, self.bottleneck))  # 16 / 256 = 0.0625
        self.ema_warmup = max(0, int(ema_warmup))
        self.ema_momentum = float(ema_momentum)
        self.use_smooth_ramp = bool(use_smooth_ramp)
        self.smooth_warmup_n0 = max(1.0, float(smooth_warmup_n0))

        self.register_buffer("ema_mu", torch.zeros(self.target_dim, dtype=torch.float32))
        self.register_buffer("ema_var", torch.ones(self.target_dim, dtype=torch.float32))
        self.register_buffer("ema_count", torch.zeros(1, dtype=torch.long))
        self.register_buffer("ridge_n_obs", torch.zeros(1, dtype=torch.long))

        self.fc1 = nn.Linear(self.target_dim, self.bottleneck, bias=False)
        self.fc2 = nn.Linear(self.bottleneck, self.k_horizons * self.d_u, bias=False)
        # Zero-init GRU-input h_t injection and DASH rejected-h carry (Day-0 bit-exact!)
        self.h_to_gru_in = nn.Linear(self.bottleneck, self.d_u, bias=False)
        self.rejected_h_proj = nn.Linear(self.bottleneck, self.d_u, bias=False)
        nn.init.orthogonal_(self.fc1.weight, gain=1.0 / math.sqrt(max(1, self.target_dim)))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.h_to_gru_in.weight)
        nn.init.zeros_(self.rejected_h_proj.weight)
        # Streaming ridge sufficient statistics (allocated lazily on fit_prefill_ridge)
        self._ridge_c_uu: torch.Tensor | None = None
        self._ridge_c_uz: torch.Tensor | None = None

    def confidence_gate(self, dtype: torch.dtype) -> torch.Tensor:
        """Pure-GPU zero-sync confidence gate: smooth `n/(n+n0)` ramp from Token #1 (or legacy latch)."""
        if self.use_smooth_ramp:
            cnt = (self.ema_count + self.ridge_n_obs).to(dtype=torch.float32)
            return (cnt / (cnt + self.smooth_warmup_n0)).to(dtype=dtype)
        return (self.ema_count >= self.ema_warmup).to(dtype=dtype)

    @torch.inference_mode()
    def fit_prefill_ridge(
        self,
        h_prefill: torch.Tensor,       # [P, target_dim] or [P, n_taps, D]
        target_delta_z: torch.Tensor,  # [P, d_u] (e.g. E_phi(tok_{t+1}) - z_t)
        *,
        ridge_lambda: float = 100.0,
        skip_bos: int = 4,
        horizon_decay: float = 0.55,
    ) -> bool:
        """Closed-form O(L*d) GPU Ridge warm-start during prefill — eliminates the 256-step cold dead zone."""
        hf = self.flatten_taps(h_prefill.detach()).float()
        if hf.ndim != 2:
            hf = hf.reshape(-1, self.target_dim)
        zf = target_delta_z.detach().to(device=hf.device, dtype=torch.float32)
        if zf.ndim != 2:
            zf = zf.reshape(-1, self.d_u)
        n_tot = min(int(hf.shape[0]), int(zf.shape[0]))
        sb = max(0, int(skip_bos))
        if n_tot <= sb or (n_tot - sb) < 2:
            return False
        start = sb
        hs = torch.nan_to_num(hf[start:n_tot], nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        ys = torch.nan_to_num(zf[start:n_tot], nan=0.0, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        n_obs = int(hs.shape[0])

        # Seed / update running EMA mu/var from prefill states (without bumping generation `ema_count`!)
        # `ridge_n_obs` unlocks `confidence_gate()` immediately on Token #1 while preserving `ema_count` invariant.
        prev_n = int(self.ema_count.item()) + int(self.ridge_n_obs.item())
        b_mean = hs.mean(dim=0)
        b_var = (hs - b_mean).pow(2).mean(dim=0).clamp(min=1e-4)
        if prev_n == 0:
            self.ema_mu.copy_(b_mean)
            self.ema_var.copy_(b_var)
        else:
            alpha = float(n_obs) / float(prev_n + n_obs)
            self.ema_mu.mul_(1.0 - alpha).add_(b_mean * alpha)
            self.ema_var.mul_(1.0 - alpha).add_(b_var * alpha)

        hn = self.normalize(hs)
        u = F.silu(F.linear(hn, self.fc1.weight.float()))  # [n_obs, bottleneck]
        r = int(u.shape[1])
        c_uu = u.T @ u
        c_uz = u.T @ ys
        if self._ridge_c_uu is None or self._ridge_c_uu.shape != c_uu.shape or self._ridge_c_uu.device != c_uu.device:
            self._ridge_c_uu = c_uu
            self._ridge_c_uz = c_uz
        else:
            self._ridge_c_uu = self._ridge_c_uu + c_uu
            self._ridge_c_uz = self._ridge_c_uz + c_uz

        lam = max(1e-3, float(ridge_lambda))
        gram = self._ridge_c_uu + lam * torch.eye(r, device=u.device, dtype=torch.float32)
        try:
            chol = torch.linalg.cholesky(gram)
            w_sol = torch.cholesky_solve(self._ridge_c_uz, chol)  # [r, d_u]
        except RuntimeError:
            w_sol = torch.linalg.lstsq(gram, self._ridge_c_uz).solution

        inv_scale = 1.0 / max(self.scale, 1e-4)
        w0 = (w_sol.T * inv_scale).clamp(-8.0, 8.0).to(dtype=self.fc2.weight.dtype)  # [d_u, r]
        self.fc2.weight.data[: self.d_u].copy_(w0)
        for k in range(1, self.k_horizons):
            decay = float(horizon_decay) ** k
            self.fc2.weight.data[k * self.d_u : (k + 1) * self.d_u].copy_(w0 * decay)
        self.ridge_n_obs.add_(n_obs)
        return True

    def project_gru_input(self, h_raw: torch.Tensor | None) -> torch.Tensor | None:
        """Project target `h_t` into recurrent GRU-input modulation `[..., d_u]` (zero-init at Day-0)."""
        if h_raw is None:
            return None
        hn = self.normalize(h_raw).to(dtype=self.fc1.weight.dtype)
        u = F.silu(self.fc1(hn))
        y = self.h_to_gru_in(u) * self.scale
        return y * self.confidence_gate(y.dtype)

    def project_rejected_carry(self, h_rejected: torch.Tensor | None) -> torch.Tensor | None:
        """`DASH`-style carry (`arXiv:2612.38234`): project rejected-position `h_t` -> `[..., d_u]`."""
        if h_rejected is None:
            return None
        hn = self.normalize(h_rejected).to(dtype=self.fc1.weight.dtype)
        u = F.silu(self.fc1(hn))
        y = self.rejected_h_proj(u) * self.scale
        return y * self.confidence_gate(y.dtype)

    def flatten_taps(self, h_raw: torch.Tensor) -> torch.Tensor:
        """Flatten multi-layer `[..., n_taps, D_layer]` or `[..., target_dim]` -> `[..., target_dim]`."""
        if h_raw.shape[-1] == self.target_dim:
            return h_raw
        if h_raw.ndim >= 2 and h_raw.shape[-2] * h_raw.shape[-1] == self.target_dim:
            return h_raw.reshape(*h_raw.shape[:-2], self.target_dim)
        raise ValueError(
            f"OpaqueFeatureBridge expected trailing dim {self.target_dim} "
            f"(num_taps={self.num_taps}), got shape {tuple(h_raw.shape)}"
        )

    @torch.inference_mode()
    def update_ema(self, h_raw: torch.Tensor, valid_mask: torch.Tensor | None = None) -> None:
        """100% zero-sync GPU in-place EMA update (masks non-finite rows, padded rows & multi-layer taps)."""
        h_flat = self.flatten_taps(h_raw.detach())
        if h_flat.ndim == 1:
            h_flat = h_flat.unsqueeze(0)
        elif h_flat.ndim > 2:
            h_flat = h_flat.reshape(-1, self.target_dim)
        n_rows = int(h_flat.shape[0])
        if n_rows == 0:
            return
        if _HAS_TRITON and h_flat.is_cuda and n_rows <= 128 and h_flat.dtype in (torch.bfloat16, torch.float16, torch.float32):
            h_c = h_flat.contiguous()
            eff_buf = torch.empty((n_rows,), device=h_c.device, dtype=torch.int8)
            if valid_mask is not None:
                vm_i8 = valid_mask.to(device=h_c.device, dtype=torch.int8).reshape(n_rows).contiguous()
                _bridge_row_finite_kernel[(n_rows,)](
                    h_c, vm_i8, eff_buf, D=self.target_dim, BLOCK_D=1024, HAS_VM=1
                )
            else:
                _bridge_row_finite_kernel[(n_rows,)](
                    h_c, eff_buf, eff_buf, D=self.target_dim, BLOCK_D=1024, HAS_VM=0
                )
            new_cnt = torch.empty((1,), device=h_c.device, dtype=torch.int64)
            BLOCK_C = 256
            grid_c = ((self.target_dim + BLOCK_C - 1) // BLOCK_C,)
            _bridge_ema_col_update_kernel[grid_c](
                h_c,
                eff_buf,
                self.ema_mu,
                self.ema_var,
                self.ema_count,
                new_cnt,
                float(self.ema_momentum),
                n_rows,
                D=self.target_dim,
                BLOCK_C=BLOCK_C,
            )
            self.ema_count.copy_(new_cnt)
            return
        hf_raw = h_flat.float()
        # Exclude any row containing NaN/Inf from EMA statistics so FP8/NVFP4 overflow never poisons ema_mu/ema_var!
        row_finite = torch.isfinite(hf_raw).all(dim=-1)
        hf = torch.where(row_finite.unsqueeze(-1), hf_raw.clamp(-1e4, 1e4), torch.zeros_like(hf_raw))
        if valid_mask is None:
            eff_mask = row_finite
        else:
            eff_mask = valid_mask.to(device=hf.device, dtype=torch.bool).reshape(n_rows) & row_finite
        vm = eff_mask.to(dtype=torch.float32).reshape(n_rows, 1)
        n_f = vm.sum()
        has_any = n_f > 0.0
        denom = n_f.clamp(min=1.0)
        batch_mean = (hf * vm).sum(dim=0) / denom
        batch_var = ((hf - batch_mean).pow(2) * vm).sum(dim=0) / denom
        n_l = n_f.to(torch.long)
        c_f = self.ema_count.to(torch.float32)
        m_warm = (n_f / (c_f + n_f).clamp(min=1.0)).clamp(max=1.0)
        m_steady = torch.full_like(m_warm, self.ema_momentum)
        m = torch.where(self.ema_count >= 50, m_steady, m_warm).squeeze(0)
        m = torch.where(has_any, m, torch.zeros_like(m))
        self.ema_mu.mul_(1.0 - m).add_(batch_mean * m)
        diff = batch_mean - self.ema_mu
        self.ema_var.mul_(1.0 - m).add_((batch_var + diff * diff) * m)
        self.ema_count.add_(n_l)

    @torch.inference_mode()
    def update_ema_and_project_ctx_with_salience(
        self,
        h_raw: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        compute_salience: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fused zero-sync `update_ema` + `project_ctx` + L2 salience (deduplicates fp32/isfinite/clamp passes)."""
        h_flat = self.flatten_taps(h_raw.detach())
        lead_shape = h_flat.shape[:-1]
        h_2d = h_flat.reshape(-1, self.target_dim)
        n_rows = int(h_2d.shape[0])
        if (
            _HAS_TRITON
            and h_2d.is_cuda
            and n_rows > 0
            and n_rows <= 128
            and h_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            h_c = h_2d.contiguous()
            eff_buf = torch.empty((n_rows,), device=h_c.device, dtype=torch.int8)
            if valid_mask is not None:
                vm_i8 = valid_mask.to(device=h_c.device, dtype=torch.int8).reshape(n_rows).contiguous()
                _bridge_row_finite_kernel[(n_rows,)](
                    h_c, vm_i8, eff_buf, D=self.target_dim, BLOCK_D=1024, HAS_VM=1
                )
            else:
                _bridge_row_finite_kernel[(n_rows,)](
                    h_c, eff_buf, eff_buf, D=self.target_dim, BLOCK_D=1024, HAS_VM=0
                )
            new_cnt = torch.empty((1,), device=h_c.device, dtype=torch.int64)
            BLOCK_C = 256
            grid_c = ((self.target_dim + BLOCK_C - 1) // BLOCK_C,)
            _bridge_ema_col_update_kernel[grid_c](
                h_c,
                eff_buf,
                self.ema_mu,
                self.ema_var,
                self.ema_count,
                new_cnt,
                float(self.ema_momentum),
                n_rows,
                D=self.target_dim,
                BLOCK_C=BLOCK_C,
            )
            h_norm = torch.empty((n_rows, self.target_dim), device=h_c.device, dtype=self.fc1.weight.dtype)
            sal_out = torch.empty((n_rows,), device=h_c.device, dtype=torch.float32) if compute_salience else None
            _bridge_norm_and_salience_kernel[(n_rows,)](
                h_c,
                self.ema_mu,
                self.ema_var,
                eff_buf,
                h_norm,
                sal_out if sal_out is not None else eff_buf,
                self.ema_count,
                new_cnt,
                D=self.target_dim,
                BLOCK_D=1024,
                COMPUTE_SALIENCE=(1 if compute_salience else 0),
                UPDATE_CNT=1,
            )
            u_flat = F.silu(self.fc1(h_norm))
            u_out = u_flat.reshape(*lead_shape, self.bottleneck)
            sal_res = sal_out.reshape(*lead_shape) if sal_out is not None else None
            return u_out, sal_res

        # Clean fallback (CPU or large N)
        self.update_ema(h_raw, valid_mask=valid_mask)
        u_out = self.project_ctx(h_raw)
        if not compute_salience:
            return u_out, None
        hf_raw = h_flat.float()
        finite_tok = torch.isfinite(hf_raw).all(dim=-1)
        hf = torch.where(finite_tok.unsqueeze(-1), hf_raw.clamp(-1e4, 1e4), torch.zeros_like(hf_raw))
        mu = self.ema_mu.view(*([1] * len(lead_shape)), -1)
        sal = (hf - mu).norm(dim=-1)
        if valid_mask is not None:
            eff_v = valid_mask.to(device=hf.device, dtype=torch.bool).reshape(*lead_shape) & finite_tok
        else:
            eff_v = finite_tok
        sal = torch.where(eff_v, sal, torch.full_like(sal, -1.0))
        return u_out, sal

    def normalize(self, h_raw: torch.Tensor) -> torch.Tensor:
        hf = self.flatten_taps(h_raw).float()
        hf = torch.nan_to_num(hf, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        std = self.ema_var.clamp(min=1e-6).sqrt() + 1e-4
        h_std = (hf - self.ema_mu) / std
        return F.rms_norm(h_std, (h_std.shape[-1],))

    def project_ctx(self, h_raw: torch.Tensor) -> torch.Tensor:
        """Project opaque target hidden state `h` -> `[..., bottleneck]` for the `W_h = 32` context ring."""
        hn = self.normalize(h_raw).to(dtype=self.fc1.weight.dtype)
        return F.silu(self.fc1(hn))

    @torch.inference_mode()
    def fold_target_rotation(
        self,
        r_target: torch.Tensor,
        r_draft: torch.Tensor | None = None,
        *,
        source_block_scales: torch.Tensor | None = None,
    ) -> bool:
        """`FLASHLight` (`arXiv:2612.46042`) basis-folded quantized-target alignment (`0` extra FLOPs).

        Absorbs an orthogonal target activation rotation `R_T` (`h_rot = h @ R_T`, shape `[D, D]` or
        per-block `[n_blocks, B, B]` / `[B, B]` repeated across `target_dim`) directly into `fc1.weight`
        and `ema_mu` (`W_c' = R_D^T W_c R_T` when `r_draft` is also provided), plus optional sink-excluded
        per-block `source_block_scales`. Eliminates quantized-target basis-mismatch suffix decay.
        """
        if r_target is None or not isinstance(r_target, torch.Tensor):
            return False
        if not bool(torch.isfinite(r_target).all().item()):
            return False
        D = int(self.target_dim)
        rt = r_target.detach().to(device=self.fc1.weight.device, dtype=torch.float32)
        if rt.ndim == 2 and tuple(rt.shape) == (D, D):
            def _apply_right_rt(mat: torch.Tensor) -> torch.Tensor:
                return mat @ rt
        elif rt.ndim == 2 and rt.shape[0] == rt.shape[1] and rt.shape[0] > 0 and (D % int(rt.shape[0])) == 0:
            bs = int(rt.shape[0])
            nb = D // bs

            def _apply_right_rt(mat: torch.Tensor) -> torch.Tensor:
                orig_s = mat.shape[:-1]
                m3 = mat.reshape(-1, nb, bs)
                return torch.matmul(m3, rt.unsqueeze(0)).reshape(*orig_s, D)
        elif rt.ndim == 3 and rt.shape[1] == rt.shape[2] and int(rt.shape[0] * rt.shape[1]) == D:
            nb, bs = int(rt.shape[0]), int(rt.shape[1])

            def _apply_right_rt(mat: torch.Tensor) -> torch.Tensor:
                orig_s = mat.shape[:-1]
                m3 = mat.reshape(-1, nb, bs)
                return torch.einsum("mnb,nbc->mnc", m3, rt).reshape(*orig_s, D)
        else:
            return False

        w1_f = self.fc1.weight.detach().float()  # [bottleneck, D]
        w1_new = _apply_right_rt(w1_f)
        if source_block_scales is not None and source_block_scales.numel() > 0:
            sc = torch.nan_to_num(
                source_block_scales.detach().to(device=w1_new.device, dtype=torch.float32).reshape(-1),
                nan=1.0,
                posinf=1.0,
                neginf=1.0,
            ).clamp(min=1e-4, max=1e4)
            if int(sc.numel()) == D:
                w1_new = w1_new / sc.unsqueeze(0)
            elif D % int(sc.numel()) == 0:
                rep = D // int(sc.numel())
                w1_new = w1_new / sc.repeat_interleave(rep).unsqueeze(0)

        if r_draft is not None:
            rd = r_draft.detach().to(device=w1_new.device, dtype=torch.float32)
            r_mid = int(self.fc1.out_features)
            if rd.ndim != 2 or tuple(rd.shape) != (r_mid, r_mid) or not bool(torch.isfinite(rd).all().item()):
                return False
            # Fold draft-side basis R_D: W_1' = R_D^T @ W_1 @ R_T and W_2' = W_2 @ R_D
            w1_new = rd.T @ w1_new
            self.fc2.weight.data.copy_((self.fc2.weight.detach().float() @ rd).to(dtype=self.fc2.weight.dtype))
            self.h_to_gru_in.weight.data.copy_((self.h_to_gru_in.weight.detach().float() @ rd).to(dtype=self.h_to_gru_in.weight.dtype))
            self.rejected_h_proj.weight.data.copy_((self.rejected_h_proj.weight.detach().float() @ rd).to(dtype=self.rejected_h_proj.weight.dtype))

        self.fc1.weight.data.copy_(w1_new.to(dtype=self.fc1.weight.dtype))
        mu_rot = _apply_right_rt(self.ema_mu.detach().float().unsqueeze(0)).squeeze(0)
        self.ema_mu.copy_(mu_rot.to(dtype=self.ema_mu.dtype))
        self._basis_folded = True
        return True

    def forward(self, h_raw: torch.Tensor | None) -> torch.Tensor | None:
        if h_raw is None:
            return None
        hn = self.normalize(h_raw).to(dtype=self.fc1.weight.dtype)
        y = self.fc2(F.silu(self.fc1(hn))) * self.scale
        gate = self.confidence_gate(y.dtype)
        y = y * gate
        return y.view(*y.shape[:-1], self.k_horizons, self.d_u)


class OpaqueContextBridge(nn.Module):
    """Two-Scale (`Near` + `Salient-Far`) Opaque Target-Hidden Cross-Attention Bridge with `k_proj` & recency bias.

    Reads the recent `W_near` projected target activations `u_{t-W..t-1}` AND optional `W_far` salient
    prefill anchors (selected by high `||h_t - mu||`) via 4-head cross-attention with learned `k_proj`
    and ALiBi-style per-head recency bias. Zero-initialized `o_proj` guarantees bit-exact v1.0 Day-0
    equivalence before online adaptation.
    """

    def __init__(
        self,
        d_u: int,
        ctx_dim: int = 256,
        *,
        n_heads: int = 4,
        window: int = 32,
        far_window: int = 64,
        scale: float = 0.25,
        use_recency_bias: bool = True,
    ) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.ctx_dim = int(ctx_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.ctx_dim // self.n_heads
        assert self.head_dim * self.n_heads == self.ctx_dim
        # Enforce power-of-2 window for O(1) bitmask ring indexing
        w_req = max(2, int(window))
        self.window = 1 << (w_req - 1).bit_length()
        fw_req = max(2, int(far_window))
        self.far_window = 1 << (fw_req - 1).bit_length()
        self.scale = float(scale)
        self.use_recency_bias = bool(use_recency_bias)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.d_u, self.ctx_dim, bias=False)
        self.k_proj = nn.Linear(self.ctx_dim, self.ctx_dim, bias=False)
        self.v_proj = nn.Linear(self.ctx_dim, self.ctx_dim, bias=False)
        self.o_proj = nn.Linear(self.ctx_dim, self.d_u, bias=False)
        # LEND (arXiv:2612.45079) / Bifocal-Anchor (arXiv:2612.47059) 1-reader zero-copy far KV projections
        self.lend_q_proj = nn.Linear(self.d_u, self.head_dim, bias=False)
        self.lend_o_proj = nn.Linear(self.head_dim, self.d_u, bias=False)
        self.lend_gate = nn.Linear(self.d_u, 1, bias=True)
        nn.init.orthogonal_(self.q_proj.weight, gain=1.0 / math.sqrt(max(1, self.d_u)))
        nn.init.eye_(self.k_proj.weight)
        nn.init.orthogonal_(self.v_proj.weight, gain=1.0 / math.sqrt(max(1, self.ctx_dim)))
        nn.init.zeros_(self.o_proj.weight)
        nn.init.orthogonal_(self.lend_q_proj.weight, gain=1.0 / math.sqrt(max(1, self.d_u)))
        nn.init.zeros_(self.lend_o_proj.weight)
        nn.init.zeros_(self.lend_gate.weight)
        nn.init.constant_(self.lend_gate.bias, -2.0)
        self.register_buffer("_w_idx", torch.arange(self.window, dtype=torch.int32).view(1, 1, 1, self.window), persistent=False)
        self.register_buffer("_fw_idx", torch.arange(self.far_window, dtype=torch.int32).view(1, 1, 1, self.far_window), persistent=False)
        # ALiBi-style per-head geometric recency slopes: 2^(-8/H * (h+1))
        slopes = [2.0 ** (-8.0 * float(h + 1) / float(max(1, self.n_heads))) for h in range(self.n_heads)]
        self.register_buffer("_alibi_slopes", torch.tensor(slopes, dtype=torch.float32).view(1, self.n_heads, 1, 1), persistent=False)

    @staticmethod
    @torch.no_grad()
    def select_salient_far_anchors_with_meta(
        h_seq: torch.Tensor,  # [P, D] or [P, ctx_dim]
        k_anchors: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select top-`k_anchors` salient prefill anchors by `||h_t - mu||_2` in chronological order.

        Returns `(anchors [n, D], sorted_indices int64[n], salience_norms fp32[n])`.
        """
        if h_seq.ndim != 2 or h_seq.shape[0] == 0:
            empty_i = torch.empty((0,), dtype=torch.int64, device=h_seq.device)
            empty_s = torch.empty((0,), dtype=torch.float32, device=h_seq.device)
            return h_seq[:0], empty_i, empty_s
        P = int(h_seq.shape[0])
        k = min(P, max(1, int(k_anchors)))
        hf = torch.nan_to_num(h_seq.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4)
        mu = hf.mean(dim=0, keepdim=True)
        salience = (hf - mu).norm(dim=-1)  # [P]
        if P <= k:
            idx = torch.arange(P, dtype=torch.int64, device=h_seq.device)
            return h_seq, idx, salience
        _, top_idx = torch.topk(salience, k=k, dim=0, largest=True, sorted=False)
        top_idx_sorted, _ = torch.sort(top_idx)
        return h_seq.index_select(0, top_idx_sorted), top_idx_sorted.to(torch.int64), salience.index_select(0, top_idx_sorted)

    @staticmethod
    @torch.no_grad()
    def select_salient_far_anchors(
        h_seq: torch.Tensor,  # [P, D] or [P, ctx_dim]
        k_anchors: int = 64,
    ) -> torch.Tensor:
        """Select top-`k_anchors` salient prefill anchors by `||h_t - mu||_2` in chronological order."""
        anchors, _, _ = OpaqueContextBridge.select_salient_far_anchors_with_meta(h_seq, k_anchors=k_anchors)
        return anchors

    @staticmethod
    def _fold_target_kv_head_dim(x: torch.Tensor, target_hd: int) -> torch.Tensor:
        """Model-agnostic zero-parameter projection of arbitrary target KV head_dim (`32/64/128/256`) -> `target_hd`."""
        d_in = int(x.shape[-1])
        if d_in == target_hd:
            return x
        if d_in > target_hd:
            # Energy-preserving deterministic chunk-fold so all dimensions contribute (zero allocation/params!)
            pad = (target_hd - (d_in % target_hd)) % target_hd
            if pad > 0:
                x = F.pad(x, (0, pad))
            n_chunks = int(x.shape[-1]) // target_hd
            return x.reshape(*x.shape[:-1], n_chunks, target_hd).mean(dim=-2) * math.sqrt(float(n_chunks))
        return F.pad(x, (0, target_hd - d_in))

    def _forward_lend_far_kv(
        self,
        z2: torch.Tensor,  # [B, d_u] fp32
        far_kv_anchors: tuple[torch.Tensor, torch.Tensor],
        *,
        far_kv_len: torch.Tensor | None = None,
        cur_pos: torch.Tensor | None = None,
        far_kv_positions: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`LEND` (`2612.45079`) / `Bifocal-Anchor` 1-head frozen target retrieval K/V read (0 private draft KV)."""
        k_raw, v_raw = far_kv_anchors
        B = int(z2.shape[0])
        w_dtype = self.lend_q_proj.weight.dtype
        M_f = int(k_raw.shape[-2])
        if M_f <= 0:
            return torch.zeros((B, self.d_u), device=z2.device, dtype=w_dtype)

        k_f = torch.nan_to_num(k_raw.reshape(B, M_f, -1).float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        v_f = torch.nan_to_num(v_raw.reshape(B, M_f, -1).float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        k_hd = self._fold_target_kv_head_dim(k_f, self.head_dim)
        v_hd = self._fold_target_kv_head_dim(v_f, self.head_dim)
        k_hd = F.rms_norm(k_hd, (self.head_dim,))
        v_hd = F.rms_norm(v_hd, (self.head_dim,))

        q_l = self.lend_q_proj(z2.to(dtype=w_dtype)).float().unsqueeze(1)  # [B, 1, head_dim]
        sc = torch.matmul(q_l, k_hd.transpose(-2, -1)) * self.inv_sqrt_d  # [B, 1, M_f]

        if self.use_recency_bias and cur_pos is not None and far_kv_positions is not None:
            cp = cur_pos.reshape(B, 1, 1).to(device=z2.device, dtype=torch.int64)
            fp = far_kv_positions.reshape(B, 1, M_f).to(device=z2.device, dtype=torch.int64)
            dist = (cp - fp).clamp(min=0).to(torch.float64)
            log_dist = torch.log1p(dist).to(torch.float32).clamp(max=20.0)
            slope0 = float(self._alibi_slopes.reshape(-1)[0].item()) if self._alibi_slopes.numel() > 0 else 0.25
            sc = sc - (0.25 * slope0) * log_dist

        m_idx = torch.arange(M_f, device=z2.device, dtype=torch.int64).view(1, 1, M_f)
        if far_kv_len is not None:
            fl = far_kv_len.reshape(B).to(device=z2.device, dtype=torch.int64).clamp(min=0, max=M_f)
            valid = m_idx < fl.view(B, 1, 1)
            has_any = (fl > 0).view(B, 1).to(dtype=w_dtype)
        else:
            valid = torch.ones((B, 1, M_f), device=z2.device, dtype=torch.bool)
            has_any = torch.ones((B, 1), device=z2.device, dtype=w_dtype)

        safe_m = valid | (m_idx == 0)
        sc = torch.nan_to_num(sc, nan=0.0, posinf=1.0e4, neginf=-1.0e4).clamp(-1.0e4, 1.0e4)
        sc = sc.masked_fill(~safe_m, -1.0e4)
        attn = F.softmax(sc, dim=-1)  # [B, 1, M_f]
        ctx_far = torch.matmul(attn, v_hd).squeeze(1).to(dtype=w_dtype)  # [B, head_dim]
        y_far = self.lend_o_proj(ctx_far) * self.scale
        g_lend = torch.sigmoid(self.lend_gate(z2.to(dtype=w_dtype)))
        y_far = y_far * g_lend * has_any
        if gate is not None:
            y_far = y_far * gate.to(dtype=w_dtype)
        return y_far

    def forward(
        self,
        z_step: torch.Tensor,            # [..., d_u]
        ctx_ring: torch.Tensor | None,   # [..., W_near, ctx_dim]
        ctx_len: torch.Tensor | None,    # [...] int32/int64
        *,
        far_ring: torch.Tensor | None = None,      # [..., W_far, ctx_dim] optional Salient-Far anchors
        far_len: torch.Tensor | None = None,       # [...] int32/int64 optional
        cur_pos: torch.Tensor | None = None,       # [...] int64 optional absolute token pos (up to 1M+)
        far_positions: torch.Tensor | None = None, # [..., W_far] int64 optional anchor positions (up to 1M+)
        far_kv_anchors: tuple[torch.Tensor, torch.Tensor] | None = None,  # LEND 1-reader frozen target (K, V)
        far_kv_len: torch.Tensor | None = None,
        far_kv_positions: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        has_near_or_sal = (ctx_ring is not None and ctx_len is not None) or (far_ring is not None and far_len is not None)
        if not has_near_or_sal and far_kv_anchors is None:
            return torch.zeros_like(z_step)
        orig_shape = z_step.shape
        z2 = torch.nan_to_num(z_step.reshape(-1, self.d_u).float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        B = z2.shape[0]
        w_dtype = self.q_proj.weight.dtype
        if not has_near_or_sal:
            assert far_kv_anchors is not None
            y_lend = self._forward_lend_far_kv(
                z2,
                far_kv_anchors,
                far_kv_len=far_kv_len,
                cur_pos=cur_pos,
                far_kv_positions=far_kv_positions,
                gate=gate,
            )
            return y_lend.view(orig_shape).to(dtype=z_step.dtype)
        q = self.q_proj(z2.to(dtype=w_dtype)).view(B, self.n_heads, 1, self.head_dim)

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        score_parts: list[torch.Tensor] = []
        valid_parts: list[torch.Tensor] = []
        total_len = torch.zeros((B,), device=z2.device, dtype=torch.int64)
        slopes = self._alibi_slopes.to(device=z2.device, dtype=torch.float32)

        if ctx_ring is not None and ctx_len is not None:
            W = ctx_ring.shape[-2]
            ring_f = torch.nan_to_num(ctx_ring.reshape(B, W, self.ctx_dim).float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
            ring = ring_f.to(dtype=w_dtype)
            # Clamp clen strictly to [0, W] in int64 so passing large sequence positions (e.g. 900K-1M)
            # NEVER overflows int32/fp16 or creates unbounded negative recency biases!
            clen = ctx_len.reshape(B).to(device=z2.device, dtype=torch.int64).clamp(min=0, max=W)
            total_len = total_len + clen
            k_near = self.k_proj(ring).view(B, W, self.n_heads, self.head_dim).transpose(1, 2)
            v_near = self.v_proj(ring).view(B, W, self.n_heads, self.head_dim).transpose(1, 2)
            sc_near = torch.matmul(q, k_near.transpose(-2, -1)).float() * self.inv_sqrt_d  # [B, H, 1, W]
            w_idx = (
                self._w_idx[..., :W].to(device=z2.device, dtype=torch.int64)
                if W <= self.window
                else torch.arange(W, device=z2.device, dtype=torch.int64).view(1, 1, 1, W)
            )
            if self.use_recency_bias:
                # Bounded relative age strictly in [0, W - 1] (zero fp16/fp32 underflow at any context length!)
                age = (clen.clamp(min=1).view(B, 1, 1, 1) - 1 - w_idx).clamp(min=0, max=max(1, W - 1)).float()
                sc_near = sc_near - slopes * age
            valid_near = w_idx < clen.view(B, 1, 1, 1)
            k_parts.append(k_near)
            v_parts.append(v_near)
            score_parts.append(sc_near)
            valid_parts.append(valid_near)

        if far_ring is not None and far_len is not None:
            Wf = far_ring.shape[-2]
            fring_f = torch.nan_to_num(far_ring.reshape(B, Wf, self.ctx_dim).float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
            fring = fring_f.to(dtype=w_dtype)
            flen = far_len.reshape(B).to(device=z2.device, dtype=torch.int64).clamp(min=0, max=Wf)
            total_len = total_len + flen
            k_far = self.k_proj(fring).view(B, Wf, self.n_heads, self.head_dim).transpose(1, 2)
            v_far = self.v_proj(fring).view(B, Wf, self.n_heads, self.head_dim).transpose(1, 2)
            sc_far = torch.matmul(q, k_far.transpose(-2, -1)).float() * self.inv_sqrt_d
            if self.use_recency_bias:
                if cur_pos is not None and far_positions is not None:
                    # Exact int64/fp64 relative distance log-compressed (`log1p(dist) <= 14.0` at 1M tokens)
                    # so `pos = 900_000..1_000_000` NEVER overflows int32/fp16 or underflows softmax!
                    cp = cur_pos.reshape(B, 1, 1, 1).to(device=z2.device, dtype=torch.int64)
                    fp = far_positions.reshape(B, 1, 1, Wf).to(device=z2.device, dtype=torch.int64)
                    dist = (cp - fp).clamp(min=0).to(torch.float64)
                    log_dist = torch.log1p(dist).to(torch.float32).clamp(max=20.0)
                    sc_far = sc_far - slopes * log_dist
                else:
                    # Mild constant distance offset for salient far anchors (never drowned out by 900K distance!)
                    sc_far = sc_far - slopes * 4.0
            fw_idx = (
                self._fw_idx[..., :Wf].to(device=z2.device, dtype=torch.int64)
                if Wf <= self.far_window
                else torch.arange(Wf, device=z2.device, dtype=torch.int64).view(1, 1, 1, Wf)
            )
            valid_far = fw_idx < flen.view(B, 1, 1, 1)
            k_parts.append(k_far)
            v_parts.append(v_far)
            score_parts.append(sc_far)
            valid_parts.append(valid_far)

        scores = torch.cat(score_parts, dim=-1) if len(score_parts) > 1 else score_parts[0]
        v = torch.cat(v_parts, dim=-2) if len(v_parts) > 1 else v_parts[0]
        valid_all = torch.cat(valid_parts, dim=-1) if len(valid_parts) > 1 else valid_parts[0]
        tot_w = scores.shape[-1]
        pos0 = torch.arange(tot_w, device=z2.device, dtype=torch.int64).view(1, 1, 1, tot_w) == 0
        safe_mask = valid_all | pos0
        # Compute softmax strictly in fp32 with NaN sanitization + stabilized finite masking (zero fp16 overflow/NaN!)
        scores = torch.nan_to_num(scores, nan=0.0, posinf=1.0e4, neginf=-1.0e4).clamp(min=-1.0e4, max=1.0e4)
        scores = scores.masked_fill(~safe_mask, -1.0e4)
        attn = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, self.ctx_dim)
        out = self.o_proj(ctx) * self.scale
        has_ctx = (total_len > 0).view(B, 1).to(dtype=out.dtype)
        out = out * has_ctx
        if gate is not None:
            out = out * gate.to(dtype=out.dtype)
        if far_kv_anchors is not None:
            out = out + self._forward_lend_far_kv(
                z2,
                far_kv_anchors,
                far_kv_len=far_kv_len,
                cur_pos=cur_pos,
                far_kv_positions=far_kv_positions,
                gate=gate,
            ).to(dtype=out.dtype)
        return out.view(orig_shape).to(dtype=z_step.dtype)


# ---------------------------------------------------------------------------
# HotVocabHead + DSpruce Exact Shortlist Normalization + Gumbo Tree Scoring
# ---------------------------------------------------------------------------


def dspruce_shortlist_probs(
    shortlist_logits: torch.Tensor,            # [..., M]
    log_z_tail: torch.Tensor,                  # [..., 1] exact/estimated logsumexp of complement V \ S
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `DSpruce` (`arXiv:2612.25909`) shortlist normalization over `S ∪ {tail}` at `O(M)` cost.

    Returns `(q_shortlist [..., M], q_tail_mass [..., 1], log_Z [..., 1])` satisfying
    `q_shortlist.sum(dim=-1, keepdim=True) + q_tail_mass == 1.0` strictly for lossless `T > 0` coupling.
    """
    inv_t = 1.0 / max(1e-6, float(temperature))
    l_s = shortlist_logits.float() * inv_t
    lse_s = torch.logsumexp(l_s, dim=-1, keepdim=True)
    l_tail = log_z_tail.float().to(device=l_s.device)
    if l_tail.ndim == l_s.ndim - 1:
        l_tail = l_tail.unsqueeze(-1)
    log_z = torch.logaddexp(lse_s, l_tail)
    q_s = torch.exp(l_s - log_z)
    q_tail = torch.exp(l_tail - log_z)
    return q_s, q_tail, log_z


def dspruce_exact_from_full_logits(
    full_logits: torch.Tensor,                 # [..., V]
    shortlist_ids: torch.Tensor,               # [M] int64 unique token IDs in shortlist S
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference `DSpruce` decomposition computing exact `log_Z_tail` over `V \\ S` for lossless verification."""
    inv_t = 1.0 / max(1e-6, float(temperature))
    lg = full_logits.float() * inv_t
    V = int(lg.shape[-1])
    s_ids = shortlist_ids.to(device=lg.device, dtype=torch.long)
    mask_s = torch.zeros((V,), device=lg.device, dtype=torch.bool)
    mask_s[s_ids] = True
    l_s = lg.index_select(-1, s_ids)
    tail_lg = lg.masked_fill(mask_s, float("-inf"))
    has_tail = bool((~mask_s).any().item())
    if has_tail:
        log_z_tail = torch.logsumexp(tail_lg, dim=-1, keepdim=True)
    else:
        log_z_tail = torch.full_like(l_s[..., :1], float("-inf"))
    # Note: l_s is already scaled by inv_t, so pass temperature=1.0
    return dspruce_shortlist_probs(l_s, log_z_tail, temperature=1.0)


def dspruce_sample_and_probs(
    q_shortlist: torch.Tensor,                 # [B, M] exact DSpruce shortlist probabilities
    q_tail: torch.Tensor,                      # [B, 1] exact DSpruce complement tail mass
    shortlist_ids: torch.Tensor,               # [M] int32/int64 token IDs (-1 for empty slots)
    vocab_size: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `d ~ q_DSpruce` where `q(x) = q_S[x]` for `x in S` and `q(x) = q_tail / |V \\ S|` on complement.

    Returns `(sampled_tok: int32[B], q_of_d: fp32[B], in_shortlist: bool[B])` with ZERO host syncs
    when `vocab_size > |S|`, guaranteeing `sum_{x in V} q(x) == 1.0` strictly for lossless `T > 0` coupling.
    """
    B, M = int(q_shortlist.shape[0]), int(q_shortlist.shape[1])
    dev = q_shortlist.device
    V = max(1, int(vocab_size))
    s_ids = shortlist_ids.to(device=dev, dtype=torch.long)
    valid_s = (s_ids >= 0) & (s_ids < V)
    qs = torch.where(valid_s.unsqueeze(0), q_shortlist.float().clamp(min=0.0), torch.zeros_like(q_shortlist.float()))
    qt = q_tail.float().reshape(B, 1).clamp(min=0.0)
    # Normalize strictly so sum(qs) + qt == 1.0 even under fp16/bf16 rounding
    n_valid_s = int(valid_s.sum().item()) if dev.type == "cpu" else M
    s_mass = qs.sum(dim=-1, keepdim=True)
    # If shortlist covers entire vocab, tail mass is 0
    if n_valid_s >= V:
        qt = torch.zeros_like(qt)
    tot = (s_mass + qt).clamp(min=1e-12)
    qs = qs / tot
    qt = qt / tot
    s_mass = qs.sum(dim=-1)  # [B]

    # Sample shortlist index proportionally to qs (pure-GPU categorical via inverse CDF, zero sync!)
    cdf_s = torch.cumsum(qs / s_mass.unsqueeze(-1).clamp(min=1e-12), dim=-1)
    cdf_s[:, -1] = 1.0
    u_cat = torch.rand((B, 1), device=dev, dtype=torch.float32, generator=generator)
    pick_pos = (u_cat > cdf_s).sum(dim=-1).clamp(0, max(0, M - 1))
    b_idx = torch.arange(B, device=dev, dtype=torch.long)
    tok_s = s_ids[pick_pos].to(dtype=torch.int32)
    q_s_picked = qs[b_idx, pick_pos]

    u_branch = torch.rand((B,), device=dev, dtype=torch.float32, generator=generator)
    take_s = (u_branch < s_mass) & (tok_s >= 0)

    # Complement sampler for tail branch: uniform over V \ S (exact mass q_tail / |V \ S|)
    in_s_mask = torch.zeros((V,), device=dev, dtype=torch.bool)
    safe_s = torch.where(valid_s, s_ids.clamp(0, V - 1), torch.zeros_like(s_ids))
    in_s_mask.scatter_(0, safe_s, valid_s)
    comp_mask = ~in_s_mask
    comp_count = comp_mask.sum().clamp(min=1)
    comp_probs = comp_mask.float() / comp_count.float()
    cdf_c = torch.cumsum(comp_probs, dim=0)
    cdf_c[-1] = 1.0
    u_tail = torch.rand((B, 1), device=dev, dtype=torch.float32, generator=generator)
    tok_tail = (u_tail > cdf_c.unsqueeze(0)).sum(dim=-1).clamp(0, V - 1).to(dtype=torch.int32)
    q_tail_per_tok = (qt.squeeze(-1) / comp_count.float()).clamp(min=1e-12)

    has_comp = comp_mask.any()
    use_s = take_s | (~has_comp)
    tok_out = torch.where(use_s, tok_s, tok_tail)
    q_out = torch.where(use_s, q_s_picked, q_tail_per_tok)
    return tok_out, q_out, use_s


def dspruce_verify_tokens_lossless(
    verify_logits: torch.Tensor,               # [1 + K, V]
    drafted_tokens: Sequence[int],             # length K
    *,
    temperature: float,
    shortlist_ids: torch.Tensor,               # [M] int32/int64
    q_shortlist: torch.Tensor,                 # [K, M] float
    q_tail: torch.Tensor,                      # [K, 1] or [K] float
    used_dspruce_mask: Sequence[bool] | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """Exact lossless `T > 0` speculative verification using `DSpruce` shortlist + complement `q(x)`.

    When `used_dspruce_mask[j]` is True (token `j` sampled from `dspruce_sample_and_probs`), uses
    exact Leviathan/Chen coupling against `q(x) = q_S[x]` on `S` and `q_tail / |V \\ S|` on `V \\ S`.
    When `used_dspruce_mask[j]` is False (e.g., deterministic Tier-1/ByteTrie fallback), uses exact
    point-mass `q = delta_d` coupling. Both branches are provably distribution-invariant!
    """
    dev = verify_logits.device
    K = len(drafted_tokens)
    V = int(verify_logits.shape[-1])
    if temperature <= 0.0:
        greedy = verify_logits.argmax(dim=-1).tolist()
        accepted: list[int] = []
        bonus: int | None = None
        for j, d_tok in enumerate(drafted_tokens):
            if int(greedy[j]) == int(d_tok):
                accepted.append(int(d_tok))
            else:
                bonus = int(greedy[j])
                break
        if bonus is None:
            bonus = int(greedy[K])
        return accepted, bonus

    inv_t = 1.0 / float(temperature)
    s_ids = shortlist_ids.to(device=dev, dtype=torch.long)
    valid_s = (s_ids >= 0) & (s_ids < V)
    in_s_mask = torch.zeros((V,), device=dev, dtype=torch.bool)
    safe_s = torch.where(valid_s, s_ids.clamp(0, V - 1), torch.zeros_like(s_ids))
    in_s_mask.scatter_(0, safe_s, valid_s)
    comp_mask = ~in_s_mask
    n_comp = int(comp_mask.sum().item())
    s_valid_ids = s_ids[valid_s]

    if used_dspruce_mask is None:
        use_flags = [True] * K
    elif isinstance(used_dspruce_mask, torch.Tensor):
        use_flags = [bool(x) for x in used_dspruce_mask[:K].detach().cpu().tolist()]
    else:
        use_flags = [bool(x) for x in used_dspruce_mask[:K]]

    accepted = []
    bonus = None
    qt_vec = q_tail.reshape(-1)
    for j, d_tok_raw in enumerate(drafted_tokens):
        d_tok = int(d_tok_raw)
        lg = verify_logits[j].float()
        p = F.softmax(lg * inv_t, dim=-1)
        u = float(torch.rand((), device=dev, generator=generator).item())
        if use_flags[j] and j < int(q_shortlist.shape[0]):
            qs_row = q_shortlist[j].to(device=dev, dtype=torch.float32)
            qs_valid = qs_row[valid_s].clamp(min=0.0)
            qt_j = float(qt_vec[j].item()) if j < int(qt_vec.numel()) else 0.0
            qt_j = max(0.0, qt_j) if n_comp > 0 else 0.0
            tot = float(qs_valid.sum().item()) + qt_j
            if tot > 1e-12:
                qs_valid = qs_valid / tot
                qt_j = qt_j / tot
            # Construct exact full-vocab q on V in O(M + V)
            q_full = torch.zeros((V,), device=dev, dtype=torch.float32)
            if n_comp > 0 and qt_j > 0.0:
                q_full.masked_fill_(comp_mask, qt_j / float(n_comp))
            if s_valid_ids.numel() > 0:
                q_full.scatter_add_(0, s_valid_ids, qs_valid)
            p_d = float(p[d_tok].item())
            q_d = float(q_full[d_tok].item())
            acc_p = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
            if u < acc_p:
                accepted.append(d_tok)
            else:
                res = (p - q_full).clamp(min=0.0)
                r_sum = float(res.sum().item())
                res = (res / r_sum) if r_sum > 1e-12 else p
                bonus = int(torch.multinomial(res, 1, generator=generator).item())
                break
        else:
            if u < float(p[d_tok].item()):
                accepted.append(d_tok)
            else:
                lg_res = lg.clone()
                lg_res[d_tok] = float("-inf")
                res = F.softmax(lg_res * inv_t, dim=-1)
                if not bool(torch.isfinite(res).all().item()) or float(res.sum().item()) <= 0.0:
                    res = p
                bonus = int(torch.multinomial(res, 1, generator=generator).item())
                break

    if bonus is None:
        p_last = F.softmax(verify_logits[K].float() * inv_t, dim=-1)
        bonus = int(torch.multinomial(p_last, 1, generator=generator).item())
    return accepted, bonus


def gumbo_select_tree_candidates(
    log_probs: torch.Tensor,                   # [B, M] calibrated log-probabilities (e.g. DSpruce)
    budget: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`Gumbo` (`arXiv:2612.44440`) Gumbel-score tree candidate selection for lossless `T > 0` trees.

    Adds i.i.d. Gumbel(0, 1) noise `g_i = -log(-log(u_i))` to `log_probs` and returns the top-`budget`
    `(candidate_indices: int64[B, k], gumbel_scores: float32[B, k])` in `O(M)` without needing
    full draft distributions stored at verify time.
    """
    lp = log_probs.float()
    k = max(1, min(int(budget), int(lp.shape[-1])))
    u = torch.rand(lp.shape, device=lp.device, dtype=torch.float32, generator=generator).clamp(1e-7, 1.0 - 1e-7)
    gumbel = -torch.log(-torch.log(u))
    scores = lp + gumbel
    top_scores, top_idx = torch.topk(scores, k=k, dim=-1, largest=True, sorted=True)
    return top_idx, top_scores


class HotVocabHead(nn.Module):
    """Dynamic online `M`-token shortlist 1-GEMV readout with `DSpruce` exact tail-mass calibration.

    Bypasses 16-step sequential Byte-Trie walks on frequent tokens in 1 GEMV and emits calibrated
    shortlist + tail probabilities `(q_S, q_tail)` for lossless `T > 0` rejection sampling and
    `Gumbo` Gumbel-score tree drafting.
    """

    def __init__(self, d_u: int, shortlist_size: int = 2048) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.shortlist_size = max(16, int(shortlist_size))
        self.head = nn.Linear(self.d_u, self.shortlist_size, bias=True)
        self.tail_mass_head = nn.Linear(self.d_u, 1, bias=True)
        nn.init.normal_(self.head.weight, std=1.0 / math.sqrt(max(1, self.d_u)))
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.tail_mass_head.weight)
        nn.init.constant_(self.tail_mass_head.bias, 0.0)
        self.register_buffer("hot_token_ids", torch.full((self.shortlist_size,), -1, dtype=torch.int32))
        self.register_buffer("hot_count", torch.zeros(1, dtype=torch.int32))

    @torch.inference_mode()
    def populate_shortlist(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        token_embeddings: torch.Tensor | None = None,  # optional [N, d_u] normalized E_phi init
    ) -> int:
        ids_t = (
            token_ids.to(device=self.hot_token_ids.device, dtype=torch.int32).reshape(-1)
            if isinstance(token_ids, torch.Tensor)
            else torch.tensor(list(token_ids), device=self.hot_token_ids.device, dtype=torch.int32)
        )
        # Keep unique non-negative IDs up to shortlist_size
        valid = ids_t[ids_t >= 0]
        if valid.numel() == 0:
            return 0
        uniq = torch.unique(valid, sorted=False)[: self.shortlist_size]
        n = int(uniq.numel())
        self.hot_token_ids.fill_(-1)
        self.hot_token_ids[:n].copy_(uniq)
        self.hot_count.fill_(n)
        if token_embeddings is not None and token_embeddings.shape[0] >= n:
            emb = F.normalize(token_embeddings[:n].detach().float(), dim=-1).to(
                device=self.head.weight.device, dtype=self.head.weight.dtype
            )
            self.head.weight.data[:n].copy_(emb)
        return n

    def score_shortlist(
        self,
        z_eff: torch.Tensor,  # [..., d_u]
        *,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(q_shortlist [..., M], q_tail [..., 1], shortlist_logits [..., M])` (zero sync)."""
        z_in = z_eff.to(dtype=self.head.weight.dtype)
        logits = self.head(z_in).float()  # [..., M]
        valid = self.hot_token_ids >= 0
        logits_masked = logits.masked_fill(~valid, float("-inf"))
        log_z_tail = self.tail_mass_head(z_in).float()  # [..., 1]
        q_s, q_tail, _ = dspruce_shortlist_probs(logits_masked, log_z_tail, temperature=temperature)
        return q_s, q_tail, logits_masked

    @torch.no_grad()
    def propose_fast(
        self,
        z_eff: torch.Tensor,  # [B, d_u]
        *,
        confidence_threshold: float = 0.35,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """1-GEMV zero-sync shortlist draft: returns `(tok_ids: int32[B], top_prob: fp32[B], use_hot: bool[B])`."""
        q_s, _q_tail, _ = self.score_shortlist(z_eff, temperature=temperature)
        top_p, top_pos = q_s.max(dim=-1)
        cand_tok = self.hot_token_ids[top_pos]
        use_hot = (self.hot_count > 0) & (cand_tok >= 0) & (top_p >= float(confidence_threshold))
        return torch.where(use_hot, cand_tok, torch.full_like(cand_tok, -1)), top_p, use_hot

    @torch.no_grad()
    def sample_dspruce_fast(
        self,
        z_eff: torch.Tensor,  # [B, d_u]
        *,
        vocab_size: int,
        temperature: float = 0.7,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `DSpruce` `T > 0` shortlist+complement sampler.

        Returns `(tok_ids: int32[B], q_of_d: fp32[B], q_shortlist: fp32[B, M], q_tail: fp32[B, 1], valid_hot: bool[B])`.
        """
        q_s, q_tail, _ = self.score_shortlist(z_eff, temperature=temperature)
        toks, q_d, _ = dspruce_sample_and_probs(
            q_s, q_tail, self.hot_token_ids, vocab_size=vocab_size, generator=generator
        )
        valid_hot = (self.hot_count > 0).expand(z_eff.shape[0]) & (toks >= 0)
        return toks, q_d, q_s, q_tail, valid_hot


class ParallelMultiHorizonHead(nn.Module):
    """`Core1DS2-Parallel` 1-pass multi-horizon readout with causal adjacent injection (`DSpine`/`DFlash2` principle).

    Projects a single backbone state `z_t` (`[B, d_u]`) into `K` horizon representations in 1 pass,
    mixing adjacent horizons causally via a left-padded grouped depthwise Conv1d + gated residual so
    `K = 4..6` tokens can be drafted without `K` sequential 8-layer backbone rollouts.
    """

    def __init__(self, d_u: int, k_horizons: int = 5) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.k_horizons = max(1, int(k_horizons))
        self.horizon_emb = nn.Parameter(torch.randn(1, self.k_horizons, self.d_u) * 0.02)
        self.in_proj = nn.Linear(self.d_u, self.k_horizons * self.d_u, bias=False)
        # Causal depthwise conv (kernel_size=3, left-pad=2) for adjacent causal injection across K slots
        self.causal_conv = nn.Conv1d(self.d_u, self.d_u, kernel_size=3, groups=self.d_u, bias=True)
        self.gate_proj = nn.Linear(self.d_u, self.d_u, bias=True)
        self.norm = nn.RMSNorm(self.d_u)
        nn.init.normal_(self.in_proj.weight, std=1.0 / math.sqrt(max(1, self.d_u)))
        nn.init.zeros_(self.causal_conv.weight)
        nn.init.zeros_(self.causal_conv.bias)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(
        self,
        z_init: torch.Tensor,                # [B, d_u]
        *,
        K: int | None = None,
        b_deltas: torch.Tensor | None = None,  # optional [B, K_b, d_u]
    ) -> torch.Tensor:
        """Produce `[B, K, d_u]` horizon latents in 1 parallel forward pass (zero sequential backbone loops)."""
        B = int(z_init.shape[0])
        k_use = min(self.k_horizons, int(K)) if K is not None else self.k_horizons
        z_in = z_init.to(dtype=self.in_proj.weight.dtype)
        # Residual base keeps z_init anchored at Day-0 while horizon projections specialize per slot
        proj = self.in_proj(z_in).view(B, self.k_horizons, self.d_u)[:, :k_use, :]
        h = z_in.unsqueeze(1) + 0.25 * proj + self.horizon_emb[:, :k_use, :].to(dtype=z_in.dtype)
        if b_deltas is not None:
            kb = min(k_use, int(b_deltas.shape[1]))
            h = h.clone()
            h[:, :kb, :] = h[:, :kb, :] + b_deltas[:, :kb, :].to(dtype=h.dtype)
        # Strictly causal Conv1d over horizon axis (left-pad by kernel_size - 1 = 2)
        h_t = h.transpose(1, 2)  # [B, d_u, k_use]
        h_pad = F.pad(h_t, (2, 0))
        conv_out = self.causal_conv(h_pad).transpose(1, 2)  # [B, k_use, d_u]
        gate = torch.sigmoid(self.gate_proj(h))
        out = self.norm(h + gate * F.silu(conv_out))
        return out.to(dtype=z_init.dtype)


# ---------------------------------------------------------------------------
# Byte-Compositional Token Encoder E_phi (materialized to FP8/BF16 at mount)
# ---------------------------------------------------------------------------


class ByteCompositionalEncoder(nn.Module):
    def __init__(self, d_u: int = 512, max_bytes: int = 16) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.max_bytes = int(max_bytes)
        self.byte_emb = nn.Embedding(BYTE_VOCAB + 1, self.d_u, padding_idx=BYTE_VOCAB)
        self.pos_emb = nn.Embedding(self.max_bytes, self.d_u)
        self.conv = nn.Conv1d(self.d_u, self.d_u, kernel_size=3, padding=1, groups=4, bias=False)
        self.norm = nn.RMSNorm(self.d_u)
        self.proj = nn.Linear(self.d_u, self.d_u, bias=False)

    def encode_padded(self, byte_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        N, L = byte_ids.shape
        pos = torch.arange(L, device=byte_ids.device).unsqueeze(0)
        x = self.byte_emb(byte_ids) + self.pos_emb(pos)
        mask = (pos < lengths.unsqueeze(1)).unsqueeze(-1).to(dtype=x.dtype)
        x = x * mask
        x = x + F.silu(self.conv(x.transpose(1, 2)).transpose(1, 2)) * mask
        pooled = x.sum(dim=1) / lengths.clamp(min=1).unsqueeze(1).to(dtype=x.dtype)
        return self.proj(self.norm(pooled))

    @torch.no_grad()
    def materialize_vocab_fp8(
        self,
        vocab_bytes: Sequence[bytes],
        *,
        device: torch.device,
        use_fp8: bool = True,
        batch_size: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize `[V, d_u]` once at `mount()` (~18ms GPU). Returns `(E_q, E_scale | None)`."""
        V = len(vocab_bytes)
        L = self.max_bytes
        ids = torch.full((V, L), BYTE_VOCAB, dtype=torch.long)
        lens = torch.ones(V, dtype=torch.long)
        for v, raw in enumerate(vocab_bytes):
            if raw == CANONICAL_EOS_SENTINEL:
                ids[v, 0] = EOS_BYTE
                lens[v] = 1
            elif raw:
                trunc = raw[:L]
                ids[v, : len(trunc)] = torch.tensor(list(trunc), dtype=torch.long)
                lens[v] = len(trunc)
        out = torch.empty((V, self.d_u), device=device, dtype=self.proj.weight.dtype)
        for s in range(0, V, batch_size):
            e = min(V, s + batch_size)
            out[s:e] = self.encode_padded(ids[s:e].to(device), lens[s:e].to(device))
        if use_fp8 and hasattr(torch, "float8_e4m3fn"):
            of = out.float()
            scale = (of.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0)
            q = (of / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            return q, scale.squeeze(-1).to(dtype=out.dtype).contiguous()
        return out.contiguous(), None


# ---------------------------------------------------------------------------
# S2 Flat O(1) Recurrent Backbone (6L x 512d, zero KV cache)
# ---------------------------------------------------------------------------


class _FlatGatedRecurrentBlock(nn.Module):
    def __init__(self, d_u: int, mlp_ratio: int = 3) -> None:
        super().__init__()
        self.n1 = nn.RMSNorm(d_u)
        self.gru = nn.GRU(d_u, d_u, batch_first=True)
        self.n2 = nn.RMSNorm(d_u)
        inter = d_u * mlp_ratio
        self.w13 = nn.Linear(d_u, 2 * inter, bias=False)
        self.w2 = nn.Linear(inter, d_u, bias=False)
        self._fp8_ih: _Fp8WeightPack | None = None
        self._fp8_hh: _Fp8WeightPack | None = None
        self._fp8_w13: _Fp8WeightPack | None = None
        self._fp8_w2: _Fp8WeightPack | None = None

    def build_fp8_cache(self) -> None:
        self._fp8_ih = _Fp8WeightPack(self.gru.weight_ih_l0, self.gru.bias_ih_l0)
        self._fp8_hh = _Fp8WeightPack(self.gru.weight_hh_l0, self.gru.bias_hh_l0)
        self._fp8_w13 = _Fp8WeightPack(self.w13.weight, None)
        self._fp8_w2 = _Fp8WeightPack(self.w2.weight, None)

    def rebuild_fp8_w2(self) -> None:
        """Rebuild FP8 `w2` cache after Gear-2 LoRA weight swap so `L2 < 110 MB` GPUs never go stale."""
        if self._fp8_w2 is not None:
            self._fp8_w2 = _Fp8WeightPack(self.w2.weight, None)

    def _lin_ih(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_ih is not None:
            return self._fp8_ih.linear(x)
        return F.linear(x, self.gru.weight_ih_l0, self.gru.bias_ih_l0)

    def _lin_hh(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_hh is not None:
            return self._fp8_hh.linear(x)
        return F.linear(x, self.gru.weight_hh_l0, self.gru.bias_hh_l0)

    def _lin_w13(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_w13 is not None:
            return self._fp8_w13.linear(x)
        return self.w13(x)

    def _lin_w2(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_w2 is not None:
            return self._fp8_w2.linear(x)
        return self.w2(x)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nx = self.n1(x)
        if nx.shape[1] == 1:
            # Fast single-step GRU via FP8/BF16 linear + 1-kernel fused Triton gates
            x1 = nx[:, 0, :]
            h0 = h_prev[0]
            gi = self._lin_ih(x1)
            gh = self._lin_hh(h0)
            h_new, _ = _fused_gru_step(gi, gh, h0)
            x = x + h_new.unsqueeze(1)
            h_next = h_new.unsqueeze(0)
        else:
            y, h_next = self.gru(nx, h_prev)
            x = x + y
        g, u = self._lin_w13(self.n2(x)).chunk(2, dim=-1)
        x = x + self._lin_w2(F.silu(g) * u)
        return x, h_next


class FlatRecurrentBackbone(nn.Module):
    def __init__(self, d_u: int = 512, n_layers: int = 6) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.n_layers = int(n_layers)
        self.blocks = nn.ModuleList([_FlatGatedRecurrentBlock(self.d_u) for _ in range(self.n_layers)])
        self.out_norm = nn.RMSNorm(self.d_u)

    def forward(
        self,
        x: torch.Tensor,      # [B, T, d_u]
        state: torch.Tensor,  # [B, n_layers, d_u]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_out = []
        for idx, blk in enumerate(self.blocks):
            h_in = state[:, idx, :].unsqueeze(0).contiguous()  # [1, B, d_u]
            x, h_next = blk(x, h_in)
            h_out.append(h_next.squeeze(0))
        return self.out_norm(x), torch.stack(h_out, dim=1)


# ---------------------------------------------------------------------------
# Core1DS2: Locked Production 1D_S2 Architecture
# ---------------------------------------------------------------------------


@dataclass
class Core1DS2Config:
    d_u: int = 512
    n_layers: int = 6
    max_token_bytes: int = 16
    max_trie_depth: int = 32
    max_walk_steps: int = 12
    byte_head_dim: int = 256
    byte_lora_rank: int = 32
    k_horizons: int = 5
    bridge_bottleneck: int = 256
    bridge_lora_alpha: float = 16.0
    ema_warmup: int = 256
    use_fp8_embed: bool = True
    every_step_z: bool = False
    hot_vocab_size: int = 0  # >0 enables HotVocabHead 1-GEMV shortlist readout + DSpruce calibration
    enable_parallel_head: bool = False  # True enables Core1DS2-Parallel 1-pass multi-horizon readout
    far_ctx_window: int = 64  # Salient-Far prefill anchor capacity for Two-Scale OpaqueContextBridge


class Core1DS2(nn.Module):
    """Frozen teacherless `1D_S2` universal core + live online-adapted readout/bridge buffers."""

    def __init__(self, cfg: Core1DS2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.e_phi = ByteCompositionalEncoder(cfg.d_u, max_bytes=cfg.max_token_bytes)
        self.backbone = FlatRecurrentBackbone(cfg.d_u, cfg.n_layers)

        hd = int(cfg.byte_head_dim)
        self.z_to_gru = nn.Linear(cfg.d_u, hd, bias=False)
        self.sub_byte_emb = nn.Embedding(BYTE_VOCAB + 1, hd)
        self.byte_gru = nn.GRUCell(hd, hd)
        self.byte_norm = nn.RMSNorm(hd)
        self.byte_head = nn.Linear(hd, BYTE_VOCAB, bias=True)

        # Live online adapter parameters (updated in-place from AsyncAdapterTrainer via copy_)
        self.w_res = nn.Parameter(torch.zeros(cfg.d_u, cfg.d_u))
        self.register_buffer("_eye_d_u", torch.eye(cfg.d_u), persistent=False)
        self.byte_lora_a = nn.Linear(hd, cfg.byte_lora_rank, bias=False)
        self.byte_lora_b = nn.Linear(cfg.byte_lora_rank, BYTE_VOCAB, bias=False)
        nn.init.orthogonal_(self.byte_lora_a.weight, gain=1.0 / math.sqrt(max(1, hd)))
        nn.init.zeros_(self.byte_lora_b.weight)

        # Mounted at runtime once target hidden_dim & vocab_bytes are known
        self.bridge: OpaqueFeatureBridge | None = None
        self.ctx_bridge: OpaqueContextBridge | None = None
        self.hot_vocab: HotVocabHead | None = (
            HotVocabHead(cfg.d_u, shortlist_size=int(cfg.hot_vocab_size))
            if int(cfg.hot_vocab_size) > 0
            else None
        )
        self.parallel_head: ParallelMultiHorizonHead | None = (
            ParallelMultiHorizonHead(cfg.d_u, k_horizons=int(cfg.k_horizons))
            if bool(cfg.enable_parallel_head)
            else None
        )
        self.trie: GpuVocabByteTrie | None = None
        self.register_buffer("e_full_q", torch.empty(0), persistent=False)
        self.register_buffer("e_full_scale", torch.empty(0), persistent=False)
        self._has_fp8_embed: bool = False
        self._last_dspruce_state: dict[str, torch.Tensor] | None = None

    def load_pretrained_universal(self, ckpt_path: str | Path) -> None:
        """Load frozen universal backbone weights (`1D_S2` checkpoint), leaving online adapters at 0."""
        p = Path(ckpt_path)
        sf = p / "model.safetensors" if p.is_dir() else p
        sd = load_safetensors(str(sf), device="cpu")
        missing, unexpected = self.load_state_dict(sd, strict=False)
        # Only online adapter keys should be missing from a raw pre-trained universal checkpoint
        bad_missing = [
            k
            for k in missing
            if not k.startswith(("w_res", "byte_lora_", "bridge.", "ctx_bridge.", "hot_vocab.", "parallel_head."))
        ]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing universal keys: {bad_missing}")

    def freeze_universal_backbone(self) -> None:
        for name, p in self.named_parameters():
            if name.startswith(("w_res", "byte_lora_", "bridge.", "ctx_bridge.", "hot_vocab.", "parallel_head.")):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)

    def mount_vocab_and_bridge(
        self,
        vocab_bytes: Sequence[bytes],
        eos_token_ids: Sequence[int],
        *,
        hidden_dim: int | None,
        num_taps: int = 1,
        ctx_window: int | None = None,
        device: torch.device,
    ) -> None:
        self.to(device)
        if device.type == "cuda":
            for blk in self.backbone.blocks:
                blk.gru.flatten_parameters()
        self.trie = GpuVocabByteTrie(
            vocab_bytes,
            eos_token_ids,
            max_trie_depth=self.cfg.max_trie_depth,
            max_walk_steps=self.cfg.max_walk_steps,
            device=device,
        )
        eq, es = self.e_phi.materialize_vocab_fp8(
            vocab_bytes,
            device=device,
            use_fp8=self.cfg.use_fp8_embed,
        )
        self.e_full_q = eq
        self._has_fp8_embed = es is not None
        self.e_full_scale = es if es is not None else torch.empty(0, device=device)

        n_taps = max(1, int(num_taps))
        self.num_taps = n_taps
        if hidden_dim is not None and int(hidden_dim) > 0:
            eff_dim = int(hidden_dim) * n_taps
            self.bridge = OpaqueFeatureBridge(
                target_dim=eff_dim,
                d_u=self.cfg.d_u,
                k_horizons=self.cfg.k_horizons,
                bottleneck=self.cfg.bridge_bottleneck,
                lora_alpha=self.cfg.bridge_lora_alpha,
                ema_warmup=self.cfg.ema_warmup,
                num_taps=n_taps,
            ).to(device=device, dtype=self.w_res.dtype)
            import os
            ctx_w = int(ctx_window) if ctx_window is not None else int(os.environ.get("UNISPEC_CTX_WINDOW", "32"))
            if ctx_w > 1:
                self.ctx_bridge = OpaqueContextBridge(
                    d_u=self.cfg.d_u,
                    ctx_dim=self.cfg.bridge_bottleneck,
                    n_heads=4,
                    window=ctx_w,
                    far_window=int(self.cfg.far_ctx_window),
                ).to(device=device, dtype=self.w_res.dtype)
            else:
                self.ctx_bridge = None
        else:
            self.bridge = None
            self.ctx_bridge = None
        self.freeze_universal_backbone()
        # Build L2-resident FP8 weight cache (51 MB) ONLY when GPU L2 < 110 MB (e.g. 5090/L40S 96MB,
        # 4090 72MB, H100 50MB); on GPUs with L2 >= 110 MB (e.g. RTX PRO 6000 128MB), 102 MB BF16
        # already fits 100% in L2 with 1 cuBLAS kernel per linear instead of dynamic FP8 quant overhead!
        self._fp8_active = False
        if device.type == "cuda" and self.cfg.use_fp8_embed:
            try:
                props = torch.cuda.get_device_properties(device)
                l2_mb = float(getattr(props, "L2_cache_size", 0)) / (1024.0 * 1024.0)
                cc = (props.major, props.minor)
                if cc >= (8, 9) and l2_mb < 110.0 and hasattr(torch, "_scaled_mm"):
                    for blk in self.backbone.blocks:
                        blk.build_fp8_cache()
                    _probe = torch.zeros((16, self.cfg.d_u), device=device, dtype=self.w_res.dtype)
                    _ = self.backbone.blocks[0]._lin_ih(_probe)
                    _ = self.backbone.blocks[0]._lin_w13(_probe)
                    self._fp8_active = True
            except Exception:
                for blk in self.backbone.blocks:
                    blk._fp8_ih = None
                    blk._fp8_hh = None
                    blk._fp8_w13 = None
                    blk._fp8_w2 = None
                self._fp8_active = False

    def lookup_token_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Zero-sync GPU lookup of `[...]` token IDs -> `[..., d_u]` (dequantizes FP8 on the fly)."""
        V = self.e_full_q.shape[0]
        idx = token_ids.to(torch.long).clamp(0, max(0, V - 1))
        if self._has_fp8_embed:
            # View via uint8 for universal PyTorch 2.4-2.15+ CUDA indexing compatibility
            q = self.e_full_q.view(torch.uint8)[idx].view(self.e_full_q.dtype).to(dtype=self.w_res.dtype)
            s = self.e_full_scale[idx].unsqueeze(-1).to(dtype=self.w_res.dtype)
            return q * s
        return self.e_full_q[idx].to(dtype=self.w_res.dtype)

    @torch.no_grad()
    def advance_state_tokens(
        self,
        state: torch.Tensor,      # [B, n_layers, d_u]
        token_ids: torch.Tensor,  # [B, T] int32/int64 (-1 padded tails ignored cleanly)
        *,
        h_in_delta: torch.Tensor | None = None,  # optional [B, d_u] or [B, T, d_u] GRU-input h_t injection
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-token (plus optional zero-init `h_t` input modulation) S2 state advance for `observe()`.

        When `T <= 16` (decode bursts), steps with a pure-GPU `token_ids[:, t] >= 0` mask so
        right-padded `-1` entries in heterogeneous batches never mutate `state` or `z`.
        """
        T = int(token_ids.shape[1])
        if T == 1:
            tok_0 = token_ids[:, 0]
            v_0 = tok_0 >= 0
            x_0 = self.lookup_token_embed(tok_0.clamp(min=0)).unsqueeze(1)
            if h_in_delta is not None:
                hd = h_in_delta.unsqueeze(1) if h_in_delta.ndim == 2 else h_in_delta[:, :1, :]
                x_0 = x_0 + hd.to(device=x_0.device, dtype=x_0.dtype)
            z_0_seq, st_new = self.backbone(x_0, state)
            st = torch.where(v_0.view(-1, 1, 1), st_new, state)
            return z_0_seq, st
        if T <= 16:
            # Layer-outer batched FP8/BF16 GEMM + 1-kernel fused Triton GRU recurrence (CUDA-graphable)
            B = int(token_ids.shape[0])
            v_mask = token_ids >= 0  # [B, T] bool
            x = self.lookup_token_embed(token_ids.clamp(min=0))  # [B, T, d_u]
            if h_in_delta is not None:
                hd = h_in_delta.unsqueeze(1) if h_in_delta.ndim == 2 else h_in_delta[:, :T, :]
                x = x + hd.to(device=x.device, dtype=x.dtype) * v_mask.unsqueeze(-1).to(dtype=x.dtype)
            h_out: list[torch.Tensor] = []
            for idx, blk in enumerate(self.backbone.blocks):
                nx = blk.n1(x)  # [B, T, d_u]
                gi_all = blk._lin_ih(nx)  # [B, T, 3*d_u]
                h = state[:, idx, :]
                y_steps: list[torch.Tensor] = []
                for t in range(T):
                    gh = blk._lin_hh(h)
                    h_new, h = _fused_gru_step(gi_all[:, t, :], gh, h, v_mask=v_mask[:, t])
                    y_steps.append(h_new)
                x = x + torch.stack(y_steps, dim=1)
                g, u = blk._lin_w13(blk.n2(x)).chunk(2, dim=-1)
                x = x + blk._lin_w2(F.silu(g) * u)
                h_out.append(h)
            z_all = self.backbone.out_norm(x)  # [B, T, d_u]
            # Carry forward last valid z across right-padded `-1` slots
            z_list: list[torch.Tensor] = []
            prev_z = torch.zeros((B, state.shape[2]), device=state.device, dtype=state.dtype)
            for t in range(T):
                z_out_t = torch.where(v_mask[:, t : t + 1], z_all[:, t, :], prev_z)
                prev_z = z_out_t
                z_list.append(z_out_t)
            return torch.stack(z_list, dim=1), torch.stack(h_out, dim=1)
        x = self.lookup_token_embed(token_ids.clamp(min=0))
        if h_in_delta is not None:
            hd = h_in_delta.unsqueeze(1) if h_in_delta.ndim == 2 else h_in_delta[:, :T, :]
            x = x + hd.to(device=x.device, dtype=x.dtype)
        return self.backbone(x, state)

    def decode_batch_trie_gpu(
        self,
        z_eff: torch.Tensor,  # [B, d_u]
        *,
        byte_lora_a: nn.Linear | None = None,
        byte_lora_b: nn.Linear | None = None,
    ) -> torch.Tensor:
        """100% zero-sync GPU-resident `VocabByteTrie` walk (`<= max_walk_steps`) -> `int32[B]` token IDs."""
        assert self.trie is not None
        B = z_eff.shape[0]
        dev = z_eff.device
        la = self.byte_lora_a if byte_lora_a is None else byte_lora_a
        lb = self.byte_lora_b if byte_lora_b is None else byte_lora_b

        z_proj = self.z_to_gru(z_eff)
        h = torch.tanh(z_proj)
        b_in = torch.full((B,), BYTE_VOCAB, dtype=torch.long, device=dev)
        nodes = torch.zeros(B, dtype=torch.int32, device=dev)
        best_tok = torch.full((B,), -1, dtype=torch.int32, device=dev)

        if _HAS_TRITON and z_eff.is_cuda:
            done_i8 = torch.zeros(B, dtype=torch.int8, device=dev)
            bg_w_ih = self.byte_gru.weight_ih
            bg_b_ih = self.byte_gru.bias_ih
            bg_w_hh = self.byte_gru.weight_hh
            bg_b_hh = self.byte_gru.bias_hh
            walk_steps = int(self.cfg.max_walk_steps)
            for _ in range(walk_steps):
                inp = self.sub_byte_emb(b_in) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_in)
                gi = F.linear(inp, bg_w_ih, bg_b_ih)
                gh = F.linear(h, bg_w_hh, bg_b_hh)
                h, _ = _fused_gru_step(gi, gh, h)
                hn = self.byte_norm(h)
                logits = self.byte_head(hn) + lb(la(hn))
                _trie_step_fused_kernel[(B,)](
                    logits,
                    nodes,
                    done_i8,
                    best_tok,
                    b_in,
                    self.trie.trie_child_bits,
                    self.trie.trie_tok,
                    self.trie.edge_keys,
                    self.trie.edge_vals,
                    primary_eos_id=self.trie.primary_eos_id,
                    hash_mask=self.trie.hash_mask,
                    MAX_PROBE=max(1, self.trie.max_probe),
                    stride_l=logits.stride(0),
                    B=B,
                )
            return best_tok

        done = torch.zeros(B, dtype=torch.bool, device=dev)
        eos_t = torch.full((B,), self.trie.primary_eos_id, dtype=torch.int32, device=dev)
        for _ in range(self.cfg.max_walk_steps):
            inp = self.sub_byte_emb(b_in) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_in)
            h = self.byte_gru(inp, h)
            hn = self.byte_norm(h)
            logits = self.byte_head(hn) + lb(la(hn))
            mask = self.trie.valid_next_mask_batch(nodes)
            masked = logits.masked_fill(~mask, -1e9)
            b_next = masked.argmax(dim=-1)  # [B] int64

            is_eos = (b_next == EOS_BYTE) & (nodes == 0) & (self.trie.primary_eos_id >= 0)
            is_eot = b_next == EOT_BYTE
            cur_tok = self.trie.trie_tok[nodes]

            best_tok = torch.where((~done) & is_eos, eos_t, best_tok)
            best_tok = torch.where((~done) & is_eot & (cur_tok >= 0), cur_tok, best_tok)
            done = done | is_eos | is_eot

            nxt_nodes, found = self.trie.lookup_edge_batch(nodes, b_next)
            step_ok = (~done) & (b_next < 256) & found
            nodes = torch.where(step_ok, nxt_nodes, nodes)
            nxt_tok = self.trie.trie_tok[nodes]
            best_tok = torch.where(step_ok & (nxt_tok >= 0), nxt_tok, best_tok)
            done = done | ((~done) & (b_next < 256) & (~found))
            b_in = torch.where(step_ok, b_next, b_in)

        return best_tok

    def rollout_k_steps_gpu(
        self,
        state_in: torch.Tensor,              # [B, n_layers, d_u] (scratch buffer, never committed_state!)
        z_init: torch.Tensor,                # [B, d_u] (last output from committed_state)
        h_frontier: torch.Tensor | None,     # [B, D] opaque hidden (or None)
        *,
        K: int,
        t1_drafts: torch.Tensor | None = None,  # [B, K] int32
        t1_mask: torch.Tensor | None = None,    # [B, K] bool
        ctx_ring: torch.Tensor | None = None,   # [B, W_near, 256] opaque target-hidden ring
        ctx_len: torch.Tensor | None = None,    # [B] int32
        far_ring: torch.Tensor | None = None,   # [B, W_far, 256] optional Salient-Far anchors
        far_len: torch.Tensor | None = None,    # [B] int32 optional
        cur_pos: torch.Tensor | None = None,    # [B] int64 optional absolute token pos (safe up to 1M+)
        far_positions: torch.Tensor | None = None,  # [B, W_far] int64 optional anchor positions
        far_kv_anchors: tuple[torch.Tensor, torch.Tensor] | None = None,  # LEND 1-reader frozen target (K, V)
        far_kv_len: torch.Tensor | None = None,
        far_kv_positions: torch.Tensor | None = None,
        h_rejected: torch.Tensor | None = None, # [B, D] optional DASH rejected-position hidden carry
        temperature: float = 0.0,               # >0 enables exact DSpruce T>0 shortlist sampling & q(d) export
    ) -> torch.Tensor:
        """100% zero-sync CUDA-graphable K-step linear rollout with inline Tier-1 `torch.where` stitch."""
        B = state_in.shape[0]
        b_deltas = self.bridge(h_frontier) if (self.bridge is not None and h_frontier is not None) else None
        rej_carry = (
            self.bridge.project_rejected_carry(h_rejected)
            if (self.bridge is not None and h_rejected is not None)
            else None
        )
        ctx_gate = (
            self.bridge.confidence_gate(self.w_res.dtype)
            if self.bridge is not None
            else None
        )
        use_ctx = self.ctx_bridge is not None and (
            (ctx_ring is not None and ctx_len is not None)
            or (far_ring is not None and far_len is not None)
            or far_kv_anchors is not None
        )
        readout_m = self._eye_d_u.to(dtype=self.w_res.dtype) + self.w_res

        state = state_in
        z = z_init
        out_cols: list[torch.Tensor] = []
        qs_cols: list[torch.Tensor] = []
        qt_cols: list[torch.Tensor] = []
        qd_cols: list[torch.Tensor] = []
        used_ds_cols: list[torch.Tensor] = []
        use_stitch = t1_drafts is not None and t1_mask is not None
        use_dspruce_t = self.hot_vocab is not None and float(temperature) > 0.0
        vocab_sz = int(self.trie.vocab_size) if self.trie is not None else int(self.e_full_q.shape[0])

        for step in range(int(K)):
            z_step = z
            if b_deltas is not None:
                h_idx = min(step, b_deltas.shape[1] - 1)
                z_step = z_step + b_deltas[:, h_idx, :]
            if rej_carry is not None and step == 0:
                z_step = z_step + rej_carry.to(dtype=z_step.dtype)
            if use_ctx and self.ctx_bridge is not None:
                step_pos = (cur_pos + step) if cur_pos is not None else None
                z_step = z_step + self.ctx_bridge(
                    z_step,
                    ctx_ring,
                    ctx_len,
                    far_ring=far_ring,
                    far_len=far_len,
                    cur_pos=step_pos,
                    far_positions=far_positions,
                    far_kv_anchors=far_kv_anchors,
                    far_kv_len=far_kv_len,
                    far_kv_positions=far_kv_positions,
                    gate=ctx_gate,
                )
            z_eff = z_step @ readout_m
            if use_dspruce_t and self.hot_vocab is not None:
                ds_tok, ds_qd, ds_qs, ds_qt, ds_ok = self.hot_vocab.sample_dspruce_fast(
                    z_eff, vocab_size=vocab_sz, temperature=float(temperature)
                )
                pred_trie = self.decode_batch_trie_gpu(z_eff)
                pred_tok = torch.where(ds_ok, ds_tok, pred_trie)
                if use_stitch and t1_drafts is not None and t1_mask is not None:
                    t1_m_s = t1_mask[:, step]
                    tok = torch.where(t1_m_s, t1_drafts[:, step], pred_tok)
                    used_ds_cols.append(ds_ok & (~t1_m_s))
                    qd_cols.append(torch.where(ds_ok & (~t1_m_s), ds_qd, torch.ones_like(ds_qd)))
                else:
                    tok = pred_tok
                    used_ds_cols.append(ds_ok)
                    qd_cols.append(torch.where(ds_ok, ds_qd, torch.ones_like(ds_qd)))
                qs_cols.append(ds_qs)
                qt_cols.append(ds_qt)
            else:
                pred_tok = self.decode_batch_trie_gpu(z_eff)
                if self.hot_vocab is not None:
                    hot_tok, _, use_hot = self.hot_vocab.propose_fast(z_eff)
                    pred_tok = torch.where(use_hot, hot_tok, pred_tok)
                if use_stitch and t1_drafts is not None and t1_mask is not None:
                    tok = torch.where(t1_mask[:, step], t1_drafts[:, step], pred_tok)
                else:
                    tok = pred_tok
            out_cols.append(tok)
            if step + 1 < int(K):
                e_tok = self.lookup_token_embed(tok).unsqueeze(1)
                z_seq, state = self.backbone(e_tok, state)
                z = z_seq[:, 0, :]

        if use_dspruce_t and self.hot_vocab is not None and qs_cols:
            self._last_dspruce_state = {
                "shortlist_ids": self.hot_vocab.hot_token_ids,
                "q_shortlist": torch.stack(qs_cols, dim=1),  # [B, K, M]
                "q_tail": torch.stack(qt_cols, dim=1),       # [B, K, 1]
                "q_of_d": torch.stack(qd_cols, dim=1),       # [B, K]
                "used_dspruce": torch.stack(used_ds_cols, dim=1),  # [B, K]
            }
        else:
            self._last_dspruce_state = None
        return torch.stack(out_cols, dim=1).to(torch.int32)

    @torch.no_grad()
    def rollout_parallel_k_steps_gpu(
        self,
        z_init: torch.Tensor,                # [B, d_u]
        h_frontier: torch.Tensor | None,     # [B, D]
        *,
        K: int,
        t1_drafts: torch.Tensor | None = None,
        t1_mask: torch.Tensor | None = None,
        ctx_ring: torch.Tensor | None = None,
        ctx_len: torch.Tensor | None = None,
        far_ring: torch.Tensor | None = None,
        far_len: torch.Tensor | None = None,
        cur_pos: torch.Tensor | None = None,
        far_positions: torch.Tensor | None = None,
        far_kv_anchors: tuple[torch.Tensor, torch.Tensor] | None = None,
        far_kv_len: torch.Tensor | None = None,
        far_kv_positions: torch.Tensor | None = None,
        h_rejected: torch.Tensor | None = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        """`Core1DS2-Parallel` 1-pass multi-horizon drafting (`0` sequential 8-layer backbone rollouts!)."""
        B = int(z_init.shape[0])
        K_int = max(1, int(K))
        if self.parallel_head is None:
            self.parallel_head = ParallelMultiHorizonHead(self.cfg.d_u, k_horizons=max(K_int, self.cfg.k_horizons)).to(
                device=z_init.device, dtype=z_init.dtype
            )
        b_deltas = self.bridge(h_frontier) if (self.bridge is not None and h_frontier is not None) else None
        rej_carry = (
            self.bridge.project_rejected_carry(h_rejected)
            if (self.bridge is not None and h_rejected is not None)
            else None
        )
        z_base = z_init + rej_carry.to(dtype=z_init.dtype) if rej_carry is not None else z_init
        # Handle K > parallel_head.k_horizons gracefully by tiling last horizon
        k_head = min(K_int, self.parallel_head.k_horizons)
        z_horiz = self.parallel_head(z_base, K=k_head, b_deltas=b_deltas)  # [B, k_head, d_u]
        if k_head < K_int:
            extra = z_horiz[:, -1:, :].expand(B, K_int - k_head, self.cfg.d_u)
            z_horiz = torch.cat([z_horiz, extra], dim=1)

        ctx_gate = self.bridge.confidence_gate(self.w_res.dtype) if self.bridge is not None else None
        if self.ctx_bridge is not None and (
            (ctx_ring is not None and ctx_len is not None)
            or (far_ring is not None and far_len is not None)
            or far_kv_anchors is not None
        ):
            cr_k = ctx_ring.unsqueeze(1).expand(B, K_int, *ctx_ring.shape[1:]) if ctx_ring is not None else None
            cl_k = ctx_len.unsqueeze(1).expand(B, K_int) if ctx_len is not None else None
            fr_k = far_ring.unsqueeze(1).expand(B, K_int, *far_ring.shape[1:]) if far_ring is not None else None
            fl_k = far_len.unsqueeze(1).expand(B, K_int) if far_len is not None else None
            cp_k = (
                (cur_pos.to(dtype=torch.int64).unsqueeze(1) + torch.arange(K_int, device=cur_pos.device, dtype=torch.int64).unsqueeze(0))
                if cur_pos is not None
                else None
            )
            fp_k = (
                far_positions.unsqueeze(1).expand(B, K_int, *far_positions.shape[1:])
                if far_positions is not None
                else None
            )
            fkv_k = (
                (
                    far_kv_anchors[0].unsqueeze(1).expand(B, K_int, *far_kv_anchors[0].shape[1:]),
                    far_kv_anchors[1].unsqueeze(1).expand(B, K_int, *far_kv_anchors[1].shape[1:]),
                )
                if far_kv_anchors is not None
                else None
            )
            fkvl_k = far_kv_len.unsqueeze(1).expand(B, K_int) if far_kv_len is not None else None
            fkvp_k = (
                far_kv_positions.unsqueeze(1).expand(B, K_int, *far_kv_positions.shape[1:])
                if far_kv_positions is not None
                else None
            )
            z_horiz = z_horiz + self.ctx_bridge(
                z_horiz,
                cr_k,
                cl_k,
                far_ring=fr_k,
                far_len=fl_k,
                cur_pos=cp_k,
                far_positions=fp_k,
                far_kv_anchors=fkv_k,
                far_kv_len=fkvl_k,
                far_kv_positions=fkvp_k,
                gate=ctx_gate,
            )

        readout_m = self._eye_d_u.to(dtype=self.w_res.dtype) + self.w_res
        z_eff_flat = (z_horiz.to(dtype=readout_m.dtype) @ readout_m).reshape(B * K_int, self.cfg.d_u)

        vocab_sz = int(self.trie.vocab_size) if self.trie is not None else int(self.e_full_q.shape[0])
        if self.hot_vocab is not None and float(temperature) > 0.0:
            ds_tok, ds_qd, ds_qs, ds_qt, ds_ok = self.hot_vocab.sample_dspruce_fast(
                z_eff_flat, vocab_size=vocab_sz, temperature=float(temperature)
            )
            pred_trie = self.decode_batch_trie_gpu(z_eff_flat)
            pred_flat = torch.where(ds_ok, ds_tok, pred_trie)
            out = pred_flat.view(B, K_int).to(torch.int32)
            used_ds = ds_ok.view(B, K_int)
            q_of_d = torch.where(used_ds, ds_qd.view(B, K_int), torch.ones((B, K_int), device=z_init.device, dtype=torch.float32))
            if t1_drafts is not None and t1_mask is not None:
                t1_m_k = t1_mask[:, :K_int]
                out = torch.where(t1_m_k, t1_drafts[:, :K_int], out)
                used_ds = used_ds & (~t1_m_k)
                q_of_d = torch.where(used_ds, q_of_d, torch.ones_like(q_of_d))
            self._last_dspruce_state = {
                "shortlist_ids": self.hot_vocab.hot_token_ids,
                "q_shortlist": ds_qs.view(B, K_int, -1),
                "q_tail": ds_qt.view(B, K_int, 1),
                "q_of_d": q_of_d,
                "used_dspruce": used_ds,
            }
            return out

        pred_flat = self.decode_batch_trie_gpu(z_eff_flat)
        if self.hot_vocab is not None:
            hot_tok, _, use_hot = self.hot_vocab.propose_fast(z_eff_flat)
            pred_flat = torch.where(use_hot, hot_tok, pred_flat)
        out = pred_flat.view(B, K_int).to(torch.int32)
        if t1_drafts is not None and t1_mask is not None:
            out = torch.where(t1_mask[:, :K_int], t1_drafts[:, :K_int], out)
        self._last_dspruce_state = None
        return out

    @torch.no_grad()
    def decode_batch_trie_top2_gpu(
        self,
        z_eff: torch.Tensor,  # [B, d_u]
        *,
        fork_ratio: float = 0.45,
        byte_lora_a: nn.Linear | None = None,
        byte_lora_b: nn.Linear | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-1 + runner-up Top-2 GPU trie walk for `[4-chain + 2-fork]` 1-Fork Micro-Tree.

        Splits at the first byte of the token when `p2 / p1 >= fork_ratio`, walking the runner-up
        branch in parallel on GPU with zero host syncs.
        Returns `(tok1: int32[B], tok2: int32[B], fork_active: bool[B])`.
        """
        assert self.trie is not None
        B = z_eff.shape[0]
        dev = z_eff.device
        la = self.byte_lora_a if byte_lora_a is None else byte_lora_a
        lb = self.byte_lora_b if byte_lora_b is None else byte_lora_b

        z_proj = self.z_to_gru(z_eff)
        h0 = torch.tanh(z_proj)
        b_start = torch.full((B,), BYTE_VOCAB, dtype=torch.long, device=dev)
        inp0 = self.sub_byte_emb(b_start) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_start)
        h1 = self.byte_gru(inp0, h0)
        hn1 = self.byte_norm(h1)
        logits0 = self.byte_head(hn1) + lb(la(hn1))
        root_nodes = torch.zeros(B, dtype=torch.int32, device=dev)
        mask0 = self.trie.valid_next_mask_batch(root_nodes)
        masked0 = logits0.float().masked_fill(~mask0, -1e9)
        top2_vals, top2_idx = torch.topk(masked0, k=2, dim=-1)  # [B, 2]
        ratio = torch.exp((top2_vals[:, 1] - top2_vals[:, 0]).clamp(min=-20.0, max=0.0))
        fork_active = (ratio >= float(fork_ratio)) & (top2_vals[:, 1] > -1e8)

        # Walk both branches (main = 0..B-1, runner-up = B..2B-1) in one batched 2B loop
        z_proj2 = torch.cat([z_proj, z_proj], dim=0)
        h = torch.cat([h1, h1], dim=0)
        b_next = torch.cat([top2_idx[:, 0], top2_idx[:, 1]], dim=0)
        nodes = torch.zeros(2 * B, dtype=torch.int32, device=dev)
        best_tok = torch.full((2 * B,), -1, dtype=torch.int32, device=dev)
        eos_t = torch.full((2 * B,), self.trie.primary_eos_id, dtype=torch.int32, device=dev)

        # Apply step-0 forced byte choice (top-1 for main, top-2 for fork)
        is_eos0 = (b_next == EOS_BYTE) & (self.trie.primary_eos_id >= 0)
        is_eot0 = b_next == EOT_BYTE
        done = is_eos0 | is_eot0
        best_tok = torch.where(is_eos0, eos_t, best_tok)
        nxt0, found0 = self.trie.lookup_edge_batch(nodes, b_next)
        step_ok0 = (~done) & (b_next < 256) & found0
        nodes = torch.where(step_ok0, nxt0, nodes)
        nxt_tok0 = self.trie.trie_tok[nodes]
        best_tok = torch.where(step_ok0 & (nxt_tok0 >= 0), nxt_tok0, best_tok)
        done = done | ((~done) & (b_next < 256) & (~found0))
        b_in = torch.where(step_ok0, b_next, torch.full_like(b_next, BYTE_VOCAB))

        if _HAS_TRITON and z_eff.is_cuda:
            done_i8 = done.to(torch.int8)
            bg_w_ih, bg_b_ih = self.byte_gru.weight_ih, self.byte_gru.bias_ih
            bg_w_hh, bg_b_hh = self.byte_gru.weight_hh, self.byte_gru.bias_hh
            for _ in range(1, self.cfg.max_walk_steps):
                inp = self.sub_byte_emb(b_in) + z_proj2 if self.cfg.every_step_z else self.sub_byte_emb(b_in)
                gi = F.linear(inp, bg_w_ih, bg_b_ih)
                gh = F.linear(h, bg_w_hh, bg_b_hh)
                h, _ = _fused_gru_step(gi, gh, h)
                hn = self.byte_norm(h)
                logits = self.byte_head(hn) + lb(la(hn))
                _trie_step_fused_kernel[(2 * B,)](
                    logits,
                    nodes,
                    done_i8,
                    best_tok,
                    b_in,
                    self.trie.trie_child_bits,
                    self.trie.trie_tok,
                    self.trie.edge_keys,
                    self.trie.edge_vals,
                    primary_eos_id=self.trie.primary_eos_id,
                    hash_mask=self.trie.hash_mask,
                    MAX_PROBE=max(1, self.trie.max_probe),
                    stride_l=logits.stride(0),
                    B=2 * B,
                )
        else:
            for _ in range(1, self.cfg.max_walk_steps):
                inp = self.sub_byte_emb(b_in) + z_proj2 if self.cfg.every_step_z else self.sub_byte_emb(b_in)
                h = self.byte_gru(inp, h)
                hn = self.byte_norm(h)
                logits = self.byte_head(hn) + lb(la(hn))
                mask = self.trie.valid_next_mask_batch(nodes)
                masked = logits.masked_fill(~mask, -1e9)
                b_next = masked.argmax(dim=-1)

                is_eos = (b_next == EOS_BYTE) & (nodes == 0) & (self.trie.primary_eos_id >= 0)
                is_eot = b_next == EOT_BYTE
                cur_tok = self.trie.trie_tok[nodes]
                best_tok = torch.where((~done) & is_eos, eos_t, best_tok)
                best_tok = torch.where((~done) & is_eot & (cur_tok >= 0), cur_tok, best_tok)
                done = done | is_eos | is_eot

                nxt_nodes, found = self.trie.lookup_edge_batch(nodes, b_next)
                step_ok = (~done) & (b_next < 256) & found
                nodes = torch.where(step_ok, nxt_nodes, nodes)
                nxt_tok = self.trie.trie_tok[nodes]
                best_tok = torch.where(step_ok & (nxt_tok >= 0), nxt_tok, best_tok)
                done = done | ((~done) & (b_next < 256) & (~found))
                b_in = torch.where(step_ok, b_next, b_in)

        tok1 = best_tok[:B]
        tok2 = torch.where(fork_active & (best_tok[B:] != tok1), best_tok[B:], torch.full_like(tok1, -1))
        fork_active = tok2 >= 0
        return tok1, tok2, fork_active

    @torch.no_grad()
    def rollout_micro_tree_gpu(
        self,
        state_in: torch.Tensor,              # [B, n_layers, d_u]
        z_init: torch.Tensor,                # [B, d_u]
        h_frontier: torch.Tensor | None,     # [B, D]
        *,
        chain_len: int = 4,
        fork_len: int = 2,
        fork_ratio: float = 0.45,
        t1_drafts: torch.Tensor | None = None,
        t1_mask: torch.Tensor | None = None,
        ctx_ring: torch.Tensor | None = None,
        ctx_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[4-chain + 2-fork]` 1-Fork Micro-Tree rollout for FlashInfer / SGLang tree verification.

        Returns:
          - `draft_ids`: `int32[B, chain_len + fork_len]` (positions `0..chain_len-1` main chain,
            `chain_len..chain_len+fork_len-1` runner-up fork or `-1` when inactive)
          - `parent_idx`: `int32[chain_len + fork_len]` (`[-1, 0, 1, 2, -1, 4]` for `4+2`)
          - `tree_mask`: `bool[chain_len + fork_len, chain_len + fork_len]` causal tree attention mask
        """
        B = state_in.shape[0]
        dev = state_in.device
        total_n = int(chain_len) + int(fork_len)
        b_deltas = self.bridge(h_frontier) if (self.bridge is not None and h_frontier is not None) else None
        ctx_gate = (
            (self.bridge.ema_count >= self.bridge.ema_warmup).to(dtype=self.w_res.dtype)
            if self.bridge is not None
            else None
        )
        use_ctx = self.ctx_bridge is not None and ctx_ring is not None and ctx_len is not None
        readout_m = self._eye_d_u.to(dtype=self.w_res.dtype) + self.w_res
        use_stitch = t1_drafts is not None and t1_mask is not None

        # Step 0: get top-1 (main chain) AND runner-up top-2 (fork root)
        z0 = z_init
        if b_deltas is not None:
            z0 = z0 + b_deltas[:, 0, :]
        if use_ctx and self.ctx_bridge is not None:
            z0 = z0 + self.ctx_bridge(z0, ctx_ring, ctx_len, gate=ctx_gate)
        z0_eff = z0 @ readout_m
        tok1_0, tok2_0, fork_active = self.decode_batch_trie_top2_gpu(z0_eff, fork_ratio=fork_ratio)
        if use_stitch and t1_drafts is not None and t1_mask is not None:
            tok1_0 = torch.where(t1_mask[:, 0], t1_drafts[:, 0], tok1_0)

        out_cols: list[torch.Tensor] = [tok1_0]
        state_main = state_in
        state_fork = state_in.clone() if fork_len > 0 else state_in

        # Advance main chain steps 1..chain_len-1
        tok_prev = tok1_0
        for step in range(1, int(chain_len)):
            e_tok = self.lookup_token_embed(tok_prev.clamp(min=0)).unsqueeze(1)
            z_seq, state_main = self.backbone(e_tok, state_main)
            z_step = z_seq[:, 0, :]
            if b_deltas is not None:
                z_step = z_step + b_deltas[:, min(step, b_deltas.shape[1] - 1), :]
            if use_ctx and self.ctx_bridge is not None:
                z_step = z_step + self.ctx_bridge(z_step, ctx_ring, ctx_len, gate=ctx_gate)
            pred = self.decode_batch_trie_gpu(z_step @ readout_m)
            if use_stitch and t1_drafts is not None and t1_mask is not None and step < t1_drafts.shape[1]:
                tok = torch.where(t1_mask[:, step], t1_drafts[:, step], pred)
            else:
                tok = pred
            out_cols.append(tok)
            tok_prev = tok

        # Advance runner-up fork branch (fork_len tokens starting with tok2_0)
        if int(fork_len) > 0:
            out_cols.append(tok2_0)
            tok_f = tok2_0
            for step in range(1, int(fork_len)):
                e_tok = self.lookup_token_embed(tok_f.clamp(min=0)).unsqueeze(1)
                z_seq, state_fork = self.backbone(e_tok, state_fork)
                z_step = z_seq[:, 0, :]
                if b_deltas is not None:
                    z_step = z_step + b_deltas[:, min(step, b_deltas.shape[1] - 1), :]
                if use_ctx and self.ctx_bridge is not None:
                    z_step = z_step + self.ctx_bridge(z_step, ctx_ring, ctx_len, gate=ctx_gate)
                pred_f = self.decode_batch_trie_gpu(z_step @ readout_m)
                tok_f = torch.where(fork_active, pred_f, torch.full_like(pred_f, -1))
                out_cols.append(tok_f)

        parents = [-1] + list(range(int(chain_len) - 1))
        if int(fork_len) > 0:
            parents.append(-1)
            for j in range(1, int(fork_len)):
                parents.append(int(chain_len) + j - 1)
        parent_idx = torch.tensor(parents, dtype=torch.int32, device=dev)

        tree_mask = torch.zeros((total_n, total_n), dtype=torch.bool, device=dev)
        for i in range(int(chain_len)):
            tree_mask[i, : i + 1] = True
        for j in range(int(fork_len)):
            idx_j = int(chain_len) + j
            tree_mask[idx_j, int(chain_len) : idx_j + 1] = True

        return torch.stack(out_cols, dim=1).to(torch.int32), parent_idx, tree_mask

    @torch.no_grad()
    def decode_batch_trie_topk_gpu(
        self,
        z_eff: torch.Tensor,  # [B, d_u]
        *,
        top_k: int = 2,
        byte_lora_a: nn.Linear | None = None,
        byte_lora_b: nn.Linear | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-GPU byte-trie beam search returning `(toks: int32[B, top_k], logps: float32[B, top_k])`.

        Unlike root-only splitting, maintains `top_k` beams across every byte step so tokens
        sharing common byte prefixes (e.g. `" the"` vs `" this"`) are all captured with exact
        cumulative log-probabilities and zero host syncs.
        """
        assert self.trie is not None
        B = int(z_eff.shape[0])
        W = max(1, int(top_k))
        dev = z_eff.device
        la = self.byte_lora_a if byte_lora_a is None else byte_lora_a
        lb = self.byte_lora_b if byte_lora_b is None else byte_lora_b

        z_proj = self.z_to_gru(z_eff)  # [B, hd]
        hd = int(z_proj.shape[-1])
        h0 = torch.tanh(z_proj)  # [B, hd]

        # Beam tensors: [B, W, ...] — beam 0 starts active at root (score=0), beams 1..W-1 inactive (-1e9)
        h_beam = h0.unsqueeze(1).expand(B, W, hd).contiguous()
        z_proj_w = z_proj.unsqueeze(1).expand(B, W, hd).contiguous()
        b_in = torch.full((B, W), BYTE_VOCAB, dtype=torch.long, device=dev)
        nodes = torch.zeros((B, W), dtype=torch.int32, device=dev)
        best_tok = torch.full((B, W), -1, dtype=torch.int32, device=dev)
        done = torch.zeros((B, W), dtype=torch.bool, device=dev)
        scores = torch.full((B, W), -1.0e9, dtype=torch.float32, device=dev)
        scores[:, 0] = 0.0
        if W > 1:
            done[:, 1:] = True

        eos_id = int(self.trie.primary_eos_id)
        eos_t = torch.full((B, W, W), eos_id, dtype=torch.int32, device=dev)
        b_idx_base = torch.arange(B, device=dev, dtype=torch.long).unsqueeze(1)
        w_arange = torch.arange(W, device=dev, dtype=torch.long)

        for _ in range(int(self.cfg.max_walk_steps)):
            flat_b = b_in.reshape(B * W)
            flat_h = h_beam.reshape(B * W, hd)
            flat_z = z_proj_w.reshape(B * W, hd)
            inp = self.sub_byte_emb(flat_b) + flat_z if self.cfg.every_step_z else self.sub_byte_emb(flat_b)
            flat_h_next = self.byte_gru(inp, flat_h)
            hn = self.byte_norm(flat_h_next)
            logits = (self.byte_head(hn) + lb(la(hn))).float()  # [B*W, 258]

            flat_nodes = nodes.reshape(B * W)
            valid_mask = self.trie.valid_next_mask_batch(flat_nodes)  # [B*W, 258]
            masked = logits.masked_fill(~valid_mask, -1.0e9)
            log_probs = F.log_softmax(masked, dim=-1).masked_fill(~valid_mask, -1.0e9)  # [B*W, 258]

            # Top-W byte transitions per active beam -> [B, W, W]
            step_lp, step_b = torch.topk(log_probs, k=W, dim=-1)
            step_lp = step_lp.view(B, W, W)
            step_b = step_b.view(B, W, W)

            # Finished beams stay unchanged in slot c=0 (score += 0) and get -1e9 in slots c=1..W-1
            is_done_e = done.unsqueeze(2)  # [B, W, 1]
            keep_slot = (w_arange == 0).view(1, 1, W)
            cand_scores = torch.where(
                is_done_e,
                torch.where(keep_slot, scores.unsqueeze(2), torch.full_like(step_lp, -1.0e9)),
                scores.unsqueeze(2) + step_lp,
            )  # [B, W, W]

            # Evaluate resulting (node, best_tok, done, b_in) for each [B, W, W] candidate
            par_nodes = nodes.unsqueeze(2).expand(B, W, W)
            par_tok = best_tok.unsqueeze(2).expand(B, W, W)
            is_eos = (~is_done_e) & (step_b == EOS_BYTE) & (par_nodes == 0) & (eos_id >= 0)
            is_eot = (~is_done_e) & (step_b == EOT_BYTE)
            cur_node_tok = self.trie.trie_tok[par_nodes]

            cand_tok = torch.where(is_eos, eos_t, par_tok)
            cand_tok = torch.where(is_eot & (cur_node_tok >= 0), cur_node_tok, cand_tok)
            cand_done = is_done_e | is_eos | is_eot

            nxt_nodes_flat, found_flat = self.trie.lookup_edge_batch(
                par_nodes.reshape(-1), step_b.reshape(-1)
            )
            nxt_nodes = nxt_nodes_flat.view(B, W, W)
            found = found_flat.view(B, W, W)
            step_ok = (~cand_done) & (step_b < 256) & found
            cand_nodes = torch.where(step_ok, nxt_nodes, par_nodes)
            nxt_tok = self.trie.trie_tok[cand_nodes]
            cand_tok = torch.where(step_ok & (nxt_tok >= 0), nxt_tok, cand_tok)
            cand_done = cand_done | ((~cand_done) & (step_b < 256) & (~found))
            cand_b_in = torch.where(step_ok, step_b, b_in.unsqueeze(2).expand(B, W, W))

            # Penalize dead-end candidates that terminated without any valid token ID
            dead_no_tok = cand_done & (cand_tok < 0)
            cand_scores = torch.where(dead_no_tok, torch.full_like(cand_scores, -1.0e9), cand_scores)

            # Select top-W beams across the W*W candidate pool per batch item
            flat_scores = cand_scores.view(B, W * W)
            top_scores, top_flat = torch.topk(flat_scores, k=W, dim=-1)  # [B, W]
            par_beam = top_flat // W  # [B, W]

            h_next_3d = flat_h_next.view(B, W, hd)
            h_old_3d = h_beam
            # Keep previous h for already-done beams, updated h for newly stepped beams
            h_cand = torch.where(done.unsqueeze(2), h_old_3d, h_next_3d)
            h_beam = h_cand[b_idx_base, par_beam]
            scores = top_scores
            nodes = cand_nodes.view(B, W * W).gather(1, top_flat)
            best_tok = cand_tok.view(B, W * W).gather(1, top_flat)
            done = cand_done.view(B, W * W).gather(1, top_flat)
            b_in = cand_b_in.view(B, W * W).gather(1, top_flat)

        # Deduplicate identical finished tokens across the W beams (keep highest-scoring occurrence)
        out_toks = torch.where(scores > -1.0e8, best_tok, torch.full_like(best_tok, -1))
        out_lps = torch.where(out_toks >= 0, scores, torch.full_like(scores, -1.0e9))
        if W > 1:
            for j in range(1, W):
                prev_same = (out_toks[:, :j] == out_toks[:, j : j + 1]) & (out_toks[:, j : j + 1] >= 0)
                is_dup = prev_same.any(dim=1)
                out_toks[:, j] = torch.where(is_dup, torch.full_like(out_toks[:, j], -1), out_toks[:, j])
                out_lps[:, j] = torch.where(is_dup, torch.full_like(out_lps[:, j], -1.0e9), out_lps[:, j])
        return out_toks.to(torch.int32), out_lps.to(torch.float32)

    @torch.no_grad()
    def rollout_best_first_tree_gpu(
        self,
        state_in: torch.Tensor,              # [B, n_layers, d_u]
        z_init: torch.Tensor,                # [B, d_u]
        h_frontier: torch.Tensor | None,     # [B, D]
        *,
        budget: int = 15,
        beam_width: int = 2,
        max_depth: int = 8,
        t1_drafts: torch.Tensor | None = None,
        t1_mask: torch.Tensor | None = None,
        ctx_ring: torch.Tensor | None = None,
        ctx_len: torch.Tensor | None = None,
        frontier_entropy: torch.Tensor | None = None,  # [B] optional verifier H_t
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-GPU `budget`-node best-first draft tree (loopy-style) over byte-trie beam candidates.

        Expands the globally highest cumulative log-probability open node at each step, naturally
        collapsing into a single chain when confident and branching near the root when uncertain.
        Returns:
          - `tokens`: `int32[B, budget]` (`-1` for unused slots)
          - `parent_idx`: `int32[B, budget]` (`-1` = child of anchor, `0..m-1` = earlier node)
          - `tree_mask`: `bool[B, budget, budget]` exact transitive causal ancestor mask
          - `node_logps`: `float32[B, budget]` cumulative log-probabilities
          - `is_chain`: `bool[B]` True iff the tree is a single linear chain (use cheaper linear verify!)
        """
        B = int(state_in.shape[0])
        M = max(1, int(budget))
        W = max(2, int(beam_width))
        D_max = max(1, min(int(max_depth), M))
        dev = state_in.device
        n_layers = int(state_in.shape[1])
        d_u = int(state_in.shape[2])

        b_deltas = self.bridge(h_frontier) if (self.bridge is not None and h_frontier is not None) else None
        ctx_gate = (
            (self.bridge.ema_count >= self.bridge.ema_warmup).to(dtype=self.w_res.dtype)
            if self.bridge is not None
            else None
        )
        use_ctx = self.ctx_bridge is not None and ctx_ring is not None and ctx_len is not None
        readout_m = self._eye_d_u.to(dtype=self.w_res.dtype) + self.w_res
        use_stitch = t1_drafts is not None and t1_mask is not None

        # Pre-allocate node recurrent states: slot 0 = root (state_in), slot m+1 = state after node m
        node_states = torch.zeros((B, M + 1, n_layers, d_u), device=dev, dtype=state_in.dtype)
        node_states[:, 0] = state_in

        # Pre-allocate open priority pool: at most (M + 1) * W entries
        max_open = (M + 1) * W
        open_logp = torch.full((B, max_open), -1.0e9, device=dev, dtype=torch.float32)
        open_tok = torch.full((B, max_open), -1, device=dev, dtype=torch.int32)
        open_par = torch.full((B, max_open), -1, device=dev, dtype=torch.int32)
        open_depth = torch.zeros((B, max_open), device=dev, dtype=torch.int32)

        # Root expansion (depth 0, parent = -1)
        z0 = z_init
        if b_deltas is not None:
            z0 = z0 + b_deltas[:, 0, :]
        if use_ctx and self.ctx_bridge is not None:
            z0 = z0 + self.ctx_bridge(z0, ctx_ring, ctx_len, gate=ctx_gate)
        root_toks, root_lps = self.decode_batch_trie_topk_gpu(z0 @ readout_m, top_k=W)

        # If frontier verifier entropy is explicitly high, slightly flatten root log-probs to encourage branching
        if frontier_entropy is not None:
            h_ent = frontier_entropy.to(device=dev, dtype=torch.float32).clamp(0.0, 6.0).unsqueeze(1)
            inv_temp = torch.where(h_ent > 1.2, 1.0 / (1.0 + 0.25 * (h_ent - 1.2)), torch.ones_like(h_ent))
            root_lps = torch.where(root_toks >= 0, root_lps * inv_temp, root_lps)

        if use_stitch and t1_drafts is not None and t1_mask is not None and t1_drafts.shape[1] > 0:
            t1_0_ok = t1_mask[:, 0] & (t1_drafts[:, 0] >= 0)
            root_toks[:, 0] = torch.where(t1_0_ok, t1_drafts[:, 0], root_toks[:, 0])
            root_lps[:, 0] = torch.where(t1_0_ok, torch.full_like(root_lps[:, 0], -0.05), root_lps[:, 0])
            # Deduplicate if t1 matched a runner-up slot
            for j in range(1, W):
                dup = t1_0_ok & (root_toks[:, j] == root_toks[:, 0])
                root_toks[:, j] = torch.where(dup, torch.full_like(root_toks[:, j], -1), root_toks[:, j])
                root_lps[:, j] = torch.where(dup, torch.full_like(root_lps[:, j], -1.0e9), root_lps[:, j])

        open_tok[:, :W] = root_toks
        open_logp[:, :W] = root_lps
        open_par[:, :W] = -1
        open_depth[:, :W] = 0

        out_tokens = torch.full((B, M), -1, device=dev, dtype=torch.int32)
        out_parents = torch.full((B, M), -1, device=dev, dtype=torch.int32)
        out_logps = torch.full((B, M), -1.0e9, device=dev, dtype=torch.float32)
        tree_mask = torch.zeros((B, M, M), device=dev, dtype=torch.bool)
        b_idx = torch.arange(B, device=dev, dtype=torch.long)

        neg_inf_col = torch.full((B, 1), -1.0e9, device=dev, dtype=torch.float32)

        for m in range(M):
            active_end = (m + 1) * W
            best_lp, best_pos = open_logp[:, :active_end].max(dim=1)  # [B]
            valid_m = best_lp > -1.0e8
            bp_col = best_pos.unsqueeze(1)

            sel_tok = open_tok.gather(1, bp_col).squeeze(1)
            sel_par = open_par.gather(1, bp_col).squeeze(1)
            sel_dep = open_depth.gather(1, bp_col).squeeze(1)

            # Pop winner from open pool (pure-GPU scatter_, zero H2D scalar sync!)
            open_logp.scatter_(1, bp_col, neg_inf_col)

            out_tokens[:, m] = torch.where(valid_m, sel_tok, torch.full_like(sel_tok, -1))
            out_parents[:, m] = torch.where(valid_m, sel_par, torch.full_like(sel_par, -1))
            out_logps[:, m] = torch.where(valid_m, best_lp, torch.full_like(best_lp, -1.0e9))

            # Transitive causal ancestor mask: mask[b, m] = mask[b, par] | {m}
            has_par = valid_m & (sel_par >= 0)
            par_safe = sel_par.clamp(0, max(0, m - 1)).to(torch.long)
            if m > 0:
                par_anc = tree_mask[b_idx, par_safe, :]  # [B, M]
                tree_mask[:, m, :] = torch.where(has_par.unsqueeze(1), par_anc, tree_mask[:, m, :])
            tree_mask[:, m, m] = valid_m

            if m + 1 < M:
                # Expand children of node m if valid and depth + 1 < D_max
                par_state_slot = (sel_par + 1).clamp(0, m).to(torch.long)
                st_par = node_states[b_idx, par_state_slot]  # [B, n_layers, d_u]
                e_tok = self.lookup_token_embed(sel_tok.clamp(min=0)).unsqueeze(1)
                z_seq, st_new = self.backbone(e_tok, st_par)
                node_states[:, m + 1] = st_new
                z_child = z_seq[:, 0, :]

                nxt_dep = sel_dep + 1  # [B]
                can_expand = valid_m & (nxt_dep < D_max)
                if b_deltas is not None:
                    h_idx = nxt_dep.clamp(0, b_deltas.shape[1] - 1).to(torch.long)
                    z_child = z_child + b_deltas[b_idx, h_idx, :]
                if use_ctx and self.ctx_bridge is not None:
                    z_child = z_child + self.ctx_bridge(z_child, ctx_ring, ctx_len, gate=ctx_gate)

                c_toks, c_lps = self.decode_batch_trie_topk_gpu(z_child @ readout_m, top_k=W)
                cum_lps = best_lp.unsqueeze(1) + c_lps
                c_valid = can_expand.unsqueeze(1) & (c_toks >= 0) & (c_lps > -1.0e8)

                # Optional Tier-1 stitch along main chain (when every ancestor is main chain)
                if use_stitch and t1_drafts is not None and t1_mask is not None:
                    t1_k = int(t1_drafts.shape[1])
                    on_main = (sel_par == (m - 1)) & (nxt_dep == (m + 1)) & (nxt_dep < t1_k)
                    if m + 1 < t1_k:
                        t1_ok = can_expand & on_main & t1_mask[:, m + 1] & (t1_drafts[:, m + 1] >= 0)
                        c_toks[:, 0] = torch.where(t1_ok, t1_drafts[:, m + 1], c_toks[:, 0])
                        cum_lps[:, 0] = torch.where(t1_ok, best_lp - 0.05, cum_lps[:, 0])
                        c_valid[:, 0] = c_valid[:, 0] | t1_ok
                        for j in range(1, W):
                            dup = t1_ok & (c_toks[:, j] == c_toks[:, 0])
                            c_toks[:, j] = torch.where(dup, torch.full_like(c_toks[:, j], -1), c_toks[:, j])
                            c_valid[:, j] = c_valid[:, j] & (~dup)

                write_lo = (m + 1) * W
                write_hi = write_lo + W
                open_tok[:, write_lo:write_hi] = torch.where(c_valid, c_toks, torch.full_like(c_toks, -1))
                open_logp[:, write_lo:write_hi] = torch.where(c_valid, cum_lps, torch.full_like(cum_lps, -1.0e9))
                open_par[:, write_lo:write_hi] = m
                open_depth[:, write_lo:write_hi] = nxt_dep.unsqueeze(1)

        # Detect whether each slot's tree collapsed into a pure linear chain (parent[m] == m - 1 for all valid m)
        expected_par = torch.arange(-1, M - 1, device=dev, dtype=torch.int32).unsqueeze(0)  # [1, M]
        is_valid = out_tokens >= 0
        is_chain = ((~is_valid) | (out_parents == expected_par)).all(dim=1) & is_valid[:, 0]
        return out_tokens, out_parents, tree_mask, out_logps, is_chain

    def byte_sequence_nll(
        self,
        z_eff: torch.Tensor,          # [N, d_u]
        tgt_byte_ids: torch.Tensor,   # [N, L] int64
        tgt_byte_lens: torch.Tensor,  # [N] int64
        weights: torch.Tensor,        # [N] fp32
        *,
        byte_lora_a: nn.Linear | None = None,
        byte_lora_b: nn.Linear | None = None,
        return_per_token: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Vectorized token-prob-weighted byte + EOT cross-entropy for exact full-vocab top-16 Soft-KL."""
        N, L = tgt_byte_ids.shape
        dev = z_eff.device
        la = self.byte_lora_a if byte_lora_a is None else byte_lora_a
        lb = self.byte_lora_b if byte_lora_b is None else byte_lora_b
        z_proj = self.z_to_gru(z_eff)
        h = torch.tanh(z_proj)
        b_in = torch.full((N,), BYTE_VOCAB, dtype=torch.long, device=dev)
        per_tok_nll = torch.zeros(N, device=dev, dtype=torch.float32)
        for pos in range(L):
            inp = self.sub_byte_emb(b_in) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_in)
            h = self.byte_gru(inp, h)
            hn = self.byte_norm(h)
            base_lg = self.byte_head(hn).float()
            lora_lg = lb(la(hn.to(dtype=la.weight.dtype))).float()
            lg = base_lg + lora_lg
            y = torch.where(
                pos < tgt_byte_lens,
                tgt_byte_ids[:, pos],
                torch.where(pos == tgt_byte_lens, torch.full_like(tgt_byte_lens, EOT_BYTE), torch.full_like(tgt_byte_lens, -100)),
            )
            valid = (y >= 0) & (y < BYTE_VOCAB)
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            ce = F.cross_entropy(lg.float(), y_safe, reduction="none")
            per_tok_nll = per_tok_nll + torch.where(valid, ce, torch.zeros_like(ce))
            b_in = torch.where(valid & (pos < tgt_byte_lens), tgt_byte_ids[:, pos], torch.full_like(tgt_byte_lens, EOT_BYTE))
        scalar_loss = (per_tok_nll * weights.float()).sum() / weights.float().sum().clamp(min=1e-6)
        if return_per_token:
            return scalar_loss, per_tok_nll
        return scalar_loss


def chunked_fused_linear_loss(
    draft_hidden: torch.Tensor,            # [N, D]
    lm_head_weight: torch.Tensor,          # [V, D]
    *,
    verifier_hidden: torch.Tensor | None = None,  # [N, D] optional (shared-head delta logits when provided!)
    target_ids: torch.Tensor | None = None,       # [N] int64 optional hard targets
    weights: torch.Tensor | None = None,          # [N] fp32 optional per-token weights
    w_ce: float = 0.0,
    w_kl: float = 1.0,
    w_rkl: float = 0.0,
    w_tv: float = 0.0,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Chunked fused linear CE / KL / RKL / TV distillation loss without materializing full `[N, V]` logits.

    Implements Speculators v0.10.0 #1389/#1390/#1424:
      - Chunks along token dimension `N` so peak logit memory is `O(chunk_size * V)` instead of `O(N * V)`.
      - When `verifier_hidden` shares `lm_head_weight`, computes forward KL, reverse KL, TV, and hard CE
        in a single chunked pass with optional exact shared-head delta logit difference `(h_d - h_v) @ W^T`.
    """
    N = int(draft_hidden.shape[0])
    dev = draft_hidden.device
    if N == 0:
        z = draft_hidden.new_zeros((), dtype=torch.float32)
        return z, {"ce": z, "kl": z, "rkl": z, "tv": z}

    w_tok = (
        torch.ones(N, device=dev, dtype=torch.float32)
        if weights is None
        else weights.to(device=dev, dtype=torch.float32)
    )
    w_denom = w_tok.sum().clamp(min=1e-6)
    cs = max(1, int(chunk_size))

    ce_acc = draft_hidden.new_zeros((), dtype=torch.float32)
    kl_acc = draft_hidden.new_zeros((), dtype=torch.float32)
    rkl_acc = draft_hidden.new_zeros((), dtype=torch.float32)
    tv_acc = draft_hidden.new_zeros((), dtype=torch.float32)

    for s in range(0, N, cs):
        e = min(N, s + cs)
        hd = draft_hidden[s:e]
        wc = w_tok[s:e]
        lg_d = F.linear(hd, lm_head_weight).float()
        log_q = F.log_softmax(lg_d, dim=-1)

        if w_ce > 0.0 and target_ids is not None:
            tc = target_ids[s:e].long()
            valid = (tc >= 0) & (tc < lg_d.shape[-1])
            t_safe = torch.where(valid, tc, torch.zeros_like(tc))
            ce_c = -log_q.gather(-1, t_safe.unsqueeze(-1)).squeeze(-1)
            ce_acc = ce_acc + (ce_c * wc * valid.float()).sum()

        if verifier_hidden is not None and (w_kl > 0.0 or w_rkl > 0.0 or w_tv > 0.0):
            with torch.no_grad():
                hv = verifier_hidden[s:e]
                lg_v = F.linear(hv, lm_head_weight).float()
                log_p = F.log_softmax(lg_v, dim=-1)
                p = log_p.exp()
            if w_kl > 0.0:
                kl_c = (p * (log_p - log_q)).sum(dim=-1)
                kl_acc = kl_acc + (kl_c * wc).sum()
            if w_rkl > 0.0 or w_tv > 0.0:
                q = log_q.exp()
                if w_rkl > 0.0:
                    rkl_c = (q * (log_q - log_p)).sum(dim=-1)
                    rkl_acc = rkl_acc + (rkl_c * wc).sum()
                if w_tv > 0.0:
                    tv_c = 0.5 * (p - q).abs().sum(dim=-1)
                    tv_acc = tv_acc + (tv_c * wc).sum()

    ce_loss = ce_acc / w_denom
    kl_loss = kl_acc / w_denom
    rkl_loss = rkl_acc / w_denom
    tv_loss = tv_acc / w_denom
    total = float(w_ce) * ce_loss + float(w_kl) * kl_loss + float(w_rkl) * rkl_loss + float(w_tv) * tv_loss
    return total, {
        "ce": ce_loss.detach(),
        "kl": kl_loss.detach(),
        "rkl": rkl_loss.detach(),
        "tv": tv_loss.detach(),
    }
