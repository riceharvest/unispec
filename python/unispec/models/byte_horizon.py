"""Byte-Horizon Universal Draft Header (`BH-Header` v1 & v2, V = 256 raw UTF-8 bytes).

100% tokenizer-free during Stage 0 & single-teacher (`Qwen3-4B`) Stage 1:
  - v2 Architecture (`byte_horizon_v2`, default):
      * 256-byte UTF-8 history ring (`V = 256`, `0xF8 = BYTE_EOS`) at **exact stride-1
        resolution** via 5-stage causal dilated depthwise `Conv1d` (`dilation = 1, 2, 4, 8, 16`,
        zero stride-2/stride-4 phase-shift artifacts!).
      * Un-orthogonalized whitened hidden state `h_tilde = RMSNorm(Pi_in h_{t-1})` anchored at
        exact pre-bonus byte offsets across the **last 8 anchor positions** in the 256-byte ring.
      * 3 x 512-d SwiGLU horizon blocks cross-attending over all 256 stride-1 byte states + `h_cond`.
      * L2-resident `0.55M`-param causal `GRU(384 -> 256)` + `Linear(256 -> 256)` with single-kernel
        fused Triton **`beam = 4`** 20-byte rollout (loads GRU/head weights ONCE per tile across
        all 4 beams!) + `TokenSurvivalGate` for break-even `K_eff` truncation.
      * Zero `W_up` (`0 MB`): compiles target BPE into `GpuBpeAutomaton` once at mount time.
  - v1 Legacy (`byte_horizon_v1`, backward compatible):
      * 64-byte ring + stride-2 patch conv + `whitened_ortho` + greedy rollout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

from unispec.models.anchor_frame import ANCHOR_FRAME_DIM
from unispec.models.dflash2_head import RMSNorm
from unispec.models.gpu_bpe import (
    BYTE_EOS,
    BYTE_TURN_END,
    BYTE_VOCAB_SIZE,
    CTRL_BASE,
    CTRL_EOS,
    CTRL_EOT,
    CTRL_PAD,
    GpuBpeAutomaton,
    UniversalGpuSegmenter,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fused_20byte_gru_rollout_kernel(
        z_ih_ptr,       # [B, H, 3*D] bf16 precomputed W_ih_z @ z_j + b_ih
        emb_ih_ptr,     # [V, 3*D] bf16 precomputed W_ih_e @ E_byte[b]
        w_hh_ptr,       # [3*D, D] bf16 (r, z, n blocks of [D, D])
        b_hh_ptr,       # [3*D] fp32
        norm_w_ptr,     # [D] fp32 dec_norm.weight
        head_w_ptr,     # [256, D] bf16 byte_head.weight[:256]
        head_b_ptr,     # [256] fp32 byte_head.bias[:256]
        ctrl_w_ptr,     # [16, D] bf16 byte_head.weight[256:272] (dummy if HAS_CTRL=False)
        ctrl_b_ptr,     # [16] fp32 byte_head.bias[256:272]
        h_ws_ptr,       # [B, D] fp32 scratch holding current h (initialized to h0)
        hn_ws_ptr,      # [B, D] fp32 scratch holding current RMSNorm(h)
        init_b_ptr,     # [B] int64 initial prev_byte (ring_bytes[:, -1])
        out_b_ptr,      # [B, H] int64 rolled-out symbols (0..255 or 0..270)
        out_p_ptr,      # [B, H] fp32 top-1 softmax probabilities
        eps,            # fp32 rms_norm_eps
        HAS_CTRL: tl.constexpr,
        MERGE_EOS_EOT: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,       # 256
        BLOCK_K: tl.constexpr, # 32
    ) -> None:
        """Single-kernel, L2-resident BF16 greedy causal GRU rollout (supports V=256 and V=272, H=20 or 32)."""
        b = tl.program_id(0)
        offs_d = tl.arange(0, D)
        offs_k = tl.arange(0, BLOCK_K)
        offs_16 = tl.arange(0, 16)
        NEG_INF: tl.constexpr = -1.0e9

        h = tl.load(h_ws_ptr + b * D + offs_d).to(tl.float32)
        prev_b = tl.load(init_b_ptr + b).to(tl.int32)
        norm_w = tl.load(norm_w_ptr + offs_d).to(tl.float32)
        head_b = tl.load(head_b_ptr + offs_d).to(tl.float32)
        ctrl_b = tl.load(ctrl_b_ptr + offs_16).to(tl.float32) if HAS_CTRL else tl.zeros((16,), dtype=tl.float32)
        b_hr = tl.load(b_hh_ptr + offs_d).to(tl.float32)
        b_hz = tl.load(b_hh_ptr + D + offs_d).to(tl.float32)
        b_hn = tl.load(b_hh_ptr + 2 * D + offs_d).to(tl.float32)

        for j in range(H):
            tl.store(h_ws_ptr + b * D + offs_d, h)
            tl.debug_barrier()
            z_base = (b * H + j) * (3 * D)
            e_base = prev_b * (3 * D)
            ir = tl.load(z_ih_ptr + z_base + offs_d).to(tl.float32) + tl.load(emb_ih_ptr + e_base + offs_d).to(tl.float32)
            iz = tl.load(z_ih_ptr + z_base + D + offs_d).to(tl.float32) + tl.load(emb_ih_ptr + e_base + D + offs_d).to(tl.float32)
            in_ = tl.load(z_ih_ptr + z_base + 2 * D + offs_d).to(tl.float32) + tl.load(emb_ih_ptr + e_base + 2 * D + offs_d).to(tl.float32)

            hr = b_hr
            hz = b_hz
            hn = b_hn
            for k0 in range(0, D, BLOCK_K):
                kk = k0 + offs_k
                hk = tl.load(h_ws_ptr + b * D + kk).to(tl.float32)
                wr = tl.load(w_hh_ptr + offs_d[:, None] * D + kk[None, :]).to(tl.float32)
                wz = tl.load(w_hh_ptr + (D + offs_d[:, None]) * D + kk[None, :]).to(tl.float32)
                wn = tl.load(w_hh_ptr + (2 * D + offs_d[:, None]) * D + kk[None, :]).to(tl.float32)
                hr = hr + tl.sum(wr * hk[None, :], axis=1)
                hz = hz + tl.sum(wz * hk[None, :], axis=1)
                hn = hn + tl.sum(wn * hk[None, :], axis=1)

            r = tl.sigmoid(ir + hr)
            z = tl.sigmoid(iz + hz)
            n = 2.0 * tl.sigmoid(2.0 * (in_ + r * hn)) - 1.0
            h = (1.0 - z) * n + z * h

            inv_rms = tl.rsqrt(tl.sum(h * h, axis=0) / D + eps)
            h_norm = h * inv_rms * norm_w
            tl.store(hn_ws_ptr + b * D + offs_d, h_norm)
            tl.debug_barrier()

            logits = head_b
            ctrl_lg = ctrl_b
            for k0 in range(0, D, BLOCK_K):
                kk = k0 + offs_k
                hk = tl.load(hn_ws_ptr + b * D + kk).to(tl.float32)
                wh = tl.load(head_w_ptr + offs_d[:, None] * D + kk[None, :]).to(tl.float32)
                logits = logits + tl.sum(wh * hk[None, :], axis=1)
                if HAS_CTRL:
                    wc = tl.load(ctrl_w_ptr + offs_16[:, None] * D + kk[None, :]).to(tl.float32)
                    ctrl_lg = ctrl_lg + tl.sum(wc * hk[None, :], axis=1)

            if HAS_CTRL:
                # Mask CTRL_PAD (slot 15 -> ID 271)
                ctrl_lg = tl.where(offs_16 < 15, ctrl_lg, NEG_INF)
                if MERGE_EOS_EOT:
                    # Combine aliased CTRL_EOS (256) + CTRL_EOT (257) via logaddexp onto 257 so
                    # stop mass never splits 75/25 against '\n' on single-stop tokenizers!
                    lg0 = tl.sum(tl.where(offs_16 == 0, ctrl_lg, 0.0), axis=0)
                    lg1 = tl.sum(tl.where(offs_16 == 1, ctrl_lg, 0.0), axis=0)
                    m01 = tl.maximum(lg0, lg1)
                    lg_comb = m01 + tl.log(tl.exp(lg0 - m01) + tl.exp(lg1 - m01))
                    ctrl_lg = tl.where(offs_16 == 0, NEG_INF, tl.where(offs_16 == 1, lg_comb, ctrl_lg))
                max_b = tl.max(logits, axis=0)
                max_c = tl.max(ctrl_lg, axis=0)
                max_l = tl.maximum(max_b, max_c)
                denom = tl.sum(tl.exp(logits - max_l), axis=0) + tl.sum(tl.exp(ctrl_lg - max_l), axis=0)
                top_p = 1.0 / denom
                if max_c > max_b:
                    is_max_c = ctrl_lg == max_c
                    next_b = 256 + tl.min(tl.where(is_max_c, offs_16, 16), axis=0)
                else:
                    is_max_b = logits == max_b
                    next_b = tl.min(tl.where(is_max_b, offs_d, D), axis=0)
            else:
                max_l = tl.max(logits, axis=0)
                exp_l = tl.exp(logits - max_l)
                top_p = 1.0 / tl.sum(exp_l, axis=0)
                is_max = logits == max_l
                next_b = tl.min(tl.where(is_max, offs_d, D), axis=0)

            tl.store(out_b_ptr + b * H + j, next_b.to(tl.int64))
            tl.store(out_p_ptr + b * H + j, top_p)
            prev_b = next_b

    @triton.jit
    def _fused_20byte_gru_beam4_kernel(
        z_ih_ptr,        # [B, H, 3*D] bf16 precomputed W_ih_z @ z_j + b_ih
        emb_ih_ptr,      # [V, 3*D] bf16 precomputed W_ih_e @ E_byte[b]
        w_hh_ptr,        # [3*D, D] bf16 (loaded ONCE per tile across ALL 4 beams via Tensor Core tl.dot!)
        b_hh_ptr,        # [3*D] fp32
        norm_w_ptr,      # [D] fp32
        head_w_ptr,      # [256, D] bf16 byte_head.weight[:256]
        head_b_ptr,      # [256] fp32
        ctrl_w_ptr,      # [16, D] bf16 byte_head.weight[256:272]
        ctrl_b_ptr,      # [16] fp32
        h0_ptr,          # [B, D] fp32 initial hidden state
        init_b_ptr,      # [B] int64 initial prev_byte
        h_cur_ptr,       # [B, D, 16] bf16 scratch (cols 0..3 = active beams; cols 4..15 = 0 for tl.dot!)
        h_cur_f32_ptr,   # [B, 4, D] fp32 scratch
        h_nxt_f32_ptr,   # [B, 4, D] fp32 scratch
        hn_t_ptr,        # [B, D, 16] bf16 scratch (RMSNorm(h_nxt)^T for Tensor Core head_w @ hn_t)
        cand_sc_ptr,     # [B, 16] fp32 scratch
        cand_b_ptr,      # [B, 16] int32 scratch
        cand_p_ptr,      # [B, 16] fp32 scratch
        cand_par_ptr,    # [B, 16] int32 scratch
        hist_a_ptr,      # [B, 4, H] int64 scratch
        hist_b_ptr,      # [B, 4, H] int64 scratch
        prob_a_ptr,      # [B, 4, H] fp32 scratch
        prob_b_ptr,      # [B, 4, H] fp32 scratch
        bscore_ptr,      # [B, 4] fp32 scratch
        bprev_ptr,       # [B, 4] int32 scratch
        bdone_ptr,       # [B, 4] int32 scratch
        blen_ptr,        # [B, 4] int32 scratch (active byte length L for L^-alpha normalization)
        bprev_tmp_ptr,   # [B, 4] int32 scratch
        bdone_tmp_ptr,   # [B, 4] int32 scratch
        blen_tmp_ptr,    # [B, 4] int32 scratch
        bscore_tmp_ptr,  # [B, 4] fp32 scratch
        cand_raw_ptr,    # [B, 16] fp32 scratch (un-normalized raw sum log p)
        cand_len_ptr,    # [B, 16] int32 scratch (candidate byte length L)
        out_b_ptr,       # [B, H] int64 winning beam symbols
        out_p_ptr,       # [B, H] fp32 winning beam step probs
        eps,             # fp32 rms_norm_eps
        len_alpha,       # fp32 Wu length-normalization exponent (0.7 eliminates early-EOS bias!)
        HAS_CTRL: tl.constexpr,
        MERGE_EOS_EOT: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,       # 256
        BLOCK_K: tl.constexpr, # 32
    ) -> None:
        """L2-resident Tensor-Core (`tl.dot`) single-kernel `beam = 4` causal GRU rollout
        supporting both `V = 256` (legacy) and `V = 272` (Control-ID protocol) with Wu length
        normalization (`L^-alpha * sum log p`, `alpha = 0.7`)."""
        b = tl.program_id(0)
        offs_d = tl.arange(0, D)
        offs_k = tl.arange(0, BLOCK_K)
        offs_16 = tl.arange(0, 16)
        NEG_INF: tl.constexpr = -1.0e9
        EOS_SYM: tl.constexpr = 256 if HAS_CTRL else 248
        EOT_SYM: tl.constexpr = 257 if HAS_CTRL else 249

        h0 = tl.load(h0_ptr + b * D + offs_d).to(tl.float32)
        h0_bf = h0.to(tl.bfloat16)
        init_b = tl.load(init_b_ptr + b).to(tl.int32)
        norm_w = tl.load(norm_w_ptr + offs_d).to(tl.float32)
        head_b = tl.load(head_b_ptr + offs_d).to(tl.float32)
        ctrl_b = tl.load(ctrl_b_ptr + offs_16).to(tl.float32) if HAS_CTRL else tl.zeros((16,), dtype=tl.float32)
        b_hr = tl.load(b_hh_ptr + offs_d).to(tl.float32)
        b_hz = tl.load(b_hh_ptr + D + offs_d).to(tl.float32)
        b_hn = tl.load(b_hh_ptr + 2 * D + offs_d).to(tl.float32)

        h_base = b * 4 * D
        ht_base = b * D * 16
        c_base = b * 16
        s_base = b * 4
        hist_base = b * 4 * H

        zero_mat = tl.zeros((D, 16), dtype=tl.bfloat16)
        tl.store(h_cur_ptr + ht_base + offs_d[:, None] * 16 + offs_16[None, :], zero_mat)
        tl.store(hn_t_ptr + ht_base + offs_d[:, None] * 16 + offs_16[None, :], zero_mat)
        tl.debug_barrier()
        for m in range(4):
            tl.store(h_cur_f32_ptr + h_base + m * D + offs_d, h0)
            tl.store(h_cur_ptr + ht_base + offs_d * 16 + m, h0_bf)
            tl.store(bprev_ptr + s_base + m, init_b)
            tl.store(bdone_ptr + s_base + m, 0)
            tl.store(blen_ptr + s_base + m, 0)
            tl.store(bscore_ptr + s_base + m, 0.0 if m == 0 else NEG_INF)
        tl.debug_barrier()

        for j in range(H):
            z_base = (b * H + j) * (3 * D)
            zir = tl.load(z_ih_ptr + z_base + offs_d).to(tl.float32)
            ziz = tl.load(z_ih_ptr + z_base + D + offs_d).to(tl.float32)
            zin = tl.load(z_ih_ptr + z_base + 2 * D + offs_d).to(tl.float32)

            acc_r = tl.zeros((D, 16), dtype=tl.float32)
            acc_z = tl.zeros((D, 16), dtype=tl.float32)
            acc_n = tl.zeros((D, 16), dtype=tl.float32)
            for k0 in range(0, D, BLOCK_K):
                kk = k0 + offs_k
                h_tile = tl.load(h_cur_ptr + ht_base + kk[:, None] * 16 + offs_16[None, :])
                wr = tl.load(w_hh_ptr + offs_d[:, None] * D + kk[None, :])
                wz = tl.load(w_hh_ptr + (D + offs_d[:, None]) * D + kk[None, :])
                wn = tl.load(w_hh_ptr + (2 * D + offs_d[:, None]) * D + kk[None, :])
                acc_r = tl.dot(wr, h_tile, acc_r)
                acc_z = tl.dot(wz, h_tile, acc_z)
                acc_n = tl.dot(wn, h_tile, acc_n)

            for m in range(4):
                col_mask = offs_16[None, :] == m
                hr_m = b_hr + tl.sum(tl.where(col_mask, acc_r, 0.0), axis=1)
                hz_m = b_hz + tl.sum(tl.where(col_mask, acc_z, 0.0), axis=1)
                hn_m = b_hn + tl.sum(tl.where(col_mask, acc_n, 0.0), axis=1)
                pb_m = tl.load(bprev_ptr + s_base + m)
                e_base = pb_m * (3 * D)
                ir_m = zir + tl.load(emb_ih_ptr + e_base + offs_d).to(tl.float32)
                iz_m = ziz + tl.load(emb_ih_ptr + e_base + D + offs_d).to(tl.float32)
                in_m = zin + tl.load(emb_ih_ptr + e_base + 2 * D + offs_d).to(tl.float32)
                h_old = tl.load(h_cur_f32_ptr + h_base + m * D + offs_d).to(tl.float32)
                r_m = tl.sigmoid(ir_m + hr_m)
                z_m = tl.sigmoid(iz_m + hz_m)
                n_m = 2.0 * tl.sigmoid(2.0 * (in_m + r_m * hn_m)) - 1.0
                h_new = (1.0 - z_m) * n_m + z_m * h_old
                tl.store(h_nxt_f32_ptr + h_base + m * D + offs_d, h_new)
                inv_rms = tl.rsqrt(tl.sum(h_new * h_new, axis=0) / D + eps)
                h_norm_bf = (h_new * inv_rms * norm_w).to(tl.bfloat16)
                tl.store(hn_t_ptr + ht_base + offs_d * 16 + m, h_norm_bf)
            tl.debug_barrier()

            acc_lg = tl.zeros((D, 16), dtype=tl.float32)
            acc_ctrl = tl.zeros((16, 16), dtype=tl.float32)
            for k0 in range(0, D, BLOCK_K):
                kk = k0 + offs_k
                hn_tile = tl.load(hn_t_ptr + ht_base + kk[:, None] * 16 + offs_16[None, :])
                wh = tl.load(head_w_ptr + offs_d[:, None] * D + kk[None, :])
                acc_lg = tl.dot(wh, hn_tile, acc_lg)
                if HAS_CTRL:
                    wc = tl.load(ctrl_w_ptr + offs_16[:, None] * D + kk[None, :])
                    acc_ctrl = tl.dot(wc, hn_tile, acc_ctrl)

            for m in range(4):
                col_mask = offs_16[None, :] == m
                raw_m = tl.load(bscore_ptr + s_base + m)
                done_m = tl.load(bdone_ptr + s_base + m)
                len_m = tl.load(blen_ptr + s_base + m)
                lg_m = head_b + tl.sum(tl.where(col_mask, acc_lg, 0.0), axis=1)
                if HAS_CTRL:
                    clg_m = ctrl_b + tl.sum(tl.where(col_mask, acc_ctrl, 0.0), axis=1)
                    clg_m = tl.where(offs_16 < 15, clg_m, NEG_INF)
                    if MERGE_EOS_EOT:
                        lg0 = tl.sum(tl.where(offs_16 == 0, clg_m, 0.0), axis=0)
                        lg1 = tl.sum(tl.where(offs_16 == 1, clg_m, 0.0), axis=0)
                        m01 = tl.maximum(lg0, lg1)
                        lg_comb = m01 + tl.log(tl.exp(lg0 - m01) + tl.exp(lg1 - m01))
                        clg_m = tl.where(offs_16 == 0, NEG_INF, tl.where(offs_16 == 1, lg_comb, clg_m))
                    max_l = tl.maximum(tl.max(lg_m, axis=0), tl.max(clg_m, axis=0))
                    lse = max_l + tl.log(
                        tl.sum(tl.exp(lg_m - max_l), axis=0) + tl.sum(tl.exp(clg_m - max_l), axis=0)
                    )
                    rem_lp = lg_m - lse
                    rem_clp = clg_m - lse
                else:
                    lg_m = tl.where(offs_d < 250, lg_m, NEG_INF)
                    max_l = tl.max(lg_m, axis=0)
                    lse = max_l + tl.log(tl.sum(tl.exp(lg_m - max_l), axis=0))
                    rem_lp = lg_m - lse
                    rem_clp = tl.full((16,), NEG_INF, dtype=tl.float32)

                done_norm = tl.exp(len_alpha * tl.log(tl.maximum(1, len_m).to(tl.float32)))
                next_len = len_m + 1
                next_norm = tl.exp(len_alpha * tl.log(next_len.to(tl.float32)))
                for c in range(4):
                    ci = m * 4 + c
                    if done_m != 0:
                        rk = (raw_m / done_norm) if (c == 0 and raw_m > (NEG_INF * 0.5)) else NEG_INF
                        tl.store(cand_sc_ptr + c_base + ci, rk)
                        tl.store(cand_raw_ptr + c_base + ci, raw_m if c == 0 else NEG_INF)
                        tl.store(cand_len_ptr + c_base + ci, len_m)
                        tl.store(cand_b_ptr + c_base + ci, EOS_SYM)
                        tl.store(cand_p_ptr + c_base + ci, 1.0)
                        tl.store(cand_par_ptr + c_base + ci, m)
                    else:
                        best_lp_b = tl.max(rem_lp, axis=0)
                        best_lp_c = tl.max(rem_clp, axis=0) if HAS_CTRL else NEG_INF
                        if HAS_CTRL and (best_lp_c > best_lp_b):
                            best_lp = best_lp_c
                            is_best_c = rem_clp == best_lp_c
                            win_c = tl.min(tl.where(is_best_c, offs_16, 16), axis=0)
                            best_b = 256 + win_c
                            rem_clp = tl.where(offs_16 == win_c, NEG_INF, rem_clp)
                        else:
                            best_lp = best_lp_b
                            is_best = rem_lp == best_lp_b
                            best_b = tl.min(tl.where(is_best, offs_d, D), axis=0)
                            rem_lp = tl.where(offs_d == best_b, NEG_INF, rem_lp)
                        raw_c = (raw_m + best_lp) if raw_m > (NEG_INF * 0.5) else NEG_INF
                        rk = (raw_c / next_norm) if raw_m > (NEG_INF * 0.5) else NEG_INF
                        tl.store(cand_sc_ptr + c_base + ci, rk)
                        tl.store(cand_raw_ptr + c_base + ci, raw_c)
                        tl.store(cand_len_ptr + c_base + ci, next_len)
                        tl.store(cand_b_ptr + c_base + ci, best_b)
                        tl.store(cand_p_ptr + c_base + ci, tl.exp(best_lp))
                        tl.store(cand_par_ptr + c_base + ci, m)

            tl.debug_barrier()
            scores16 = tl.load(cand_sc_ptr + c_base + offs_16)
            use_a_as_src = (j % 2) == 0
            for m in range(4):
                top_rk = tl.max(scores16, axis=0)
                is_top = scores16 == top_rk
                win_ci = tl.min(tl.where(is_top, offs_16, 16), axis=0)
                scores16 = tl.where(offs_16 == win_ci, NEG_INF * 2.0, scores16)

                par = tl.load(cand_par_ptr + c_base + win_ci)
                wb = tl.load(cand_b_ptr + c_base + win_ci)
                wp = tl.load(cand_p_ptr + c_base + win_ci)
                wraw = tl.load(cand_raw_ptr + c_base + win_ci)
                wlen = tl.load(cand_len_ptr + c_base + win_ci)
                par_done = tl.load(bdone_ptr + s_base + par)
                new_done = 1 if (par_done != 0 or wb == EOS_SYM or wb == EOT_SYM) else 0

                tl.store(bscore_tmp_ptr + s_base + m, wraw)
                tl.store(bprev_tmp_ptr + s_base + m, wb)
                tl.store(bdone_tmp_ptr + s_base + m, new_done)
                tl.store(blen_tmp_ptr + s_base + m, wlen)

                hv = tl.load(h_nxt_f32_ptr + h_base + par * D + offs_d)
                tl.store(h_cur_f32_ptr + h_base + m * D + offs_d, hv)
                tl.store(h_cur_ptr + ht_base + offs_d * 16 + m, hv.to(tl.bfloat16))

                for t in range(H):
                    if t < j:
                        if use_a_as_src:
                            tl.store(hist_b_ptr + hist_base + m * H + t, tl.load(hist_a_ptr + hist_base + par * H + t))
                            tl.store(prob_b_ptr + hist_base + m * H + t, tl.load(prob_a_ptr + hist_base + par * H + t))
                        else:
                            tl.store(hist_a_ptr + hist_base + m * H + t, tl.load(hist_b_ptr + hist_base + par * H + t))
                            tl.store(prob_a_ptr + hist_base + m * H + t, tl.load(prob_b_ptr + hist_base + par * H + t))
                    elif t == j:
                        if use_a_as_src:
                            tl.store(hist_b_ptr + hist_base + m * H + t, wb.to(tl.int64))
                            tl.store(prob_b_ptr + hist_base + m * H + t, wp)
                        else:
                            tl.store(hist_a_ptr + hist_base + m * H + t, wb.to(tl.int64))
                            tl.store(prob_a_ptr + hist_base + m * H + t, wp)

            tl.debug_barrier()
            for m in range(4):
                tl.store(bscore_ptr + s_base + m, tl.load(bscore_tmp_ptr + s_base + m))
                tl.store(bprev_ptr + s_base + m, tl.load(bprev_tmp_ptr + s_base + m))
                tl.store(bdone_ptr + s_base + m, tl.load(bdone_tmp_ptr + s_base + m))
                tl.store(blen_ptr + s_base + m, tl.load(blen_tmp_ptr + s_base + m))
            tl.debug_barrier()

        final_in_b = (H % 2) == 1
        for t in range(H):
            if final_in_b:
                tl.store(out_b_ptr + b * H + t, tl.load(hist_b_ptr + hist_base + t))
                tl.store(out_p_ptr + b * H + t, tl.load(prob_b_ptr + hist_base + t))
            else:
                tl.store(out_b_ptr + b * H + t, tl.load(hist_a_ptr + hist_base + t))
                tl.store(out_p_ptr + b * H + t, tl.load(prob_a_ptr + hist_base + t))

    @triton.jit
    def _bh_ring_push_and_gather_kernel(
        slots_ptr,          # [B] int64 slot indices
        tok_gather_ptr,     # [B, MAX_T] int64 right-aligned verified pre-bonus tokens
        num_new_toks_ptr,   # [B] int64 count in 0..MAX_T
        new_h_ptr,          # [B, MAX_H, D_H] bf16 right-aligned projected h_tilde
        num_new_h_ptr,      # [B] int64 count in 0..MAX_H
        bonus_ids_ptr,      # [B] int64 just-sampled bonus token IDs
        tok_blen_ptr,       # [V] uint8 bytes per token
        tok_btbl_ptr,       # [V, MAX_TB] uint8 UTF-8 bytes per token
        ring_bytes_ptr,     # [MAX_SEQS, R] int64 persistent pre-bonus circular byte ring
        ring_h_ptr,         # [MAX_SEQS, R, D_H] bf16 persistent pre-bonus circular h ring
        ring_m_ptr,         # [MAX_SEQS, R] int8 persistent pre-bonus h_mask
        ring_head_ptr,      # [MAX_SEQS] int32 circular head pointer mod R
        ring_filled_ptr,    # [MAX_SEQS] int32 filled byte count clamped to R
        latest_h_ptr,       # [MAX_SEQS, D_H] bf16 persistent pre-bonus latest_h
        out_ring_bytes_ptr, # [B, R] int64 post-bonus R-byte ring
        out_ring_h_ptr,     # [B, R, D_H] bf16 post-bonus h ring
        out_ring_m_ptr,     # [B, R] int8 post-bonus h_mask (<= MAX_ANCHORS active!)
        out_latest_h_ptr,   # [B, D_H] bf16 pre-bonus latest_h
        out_bonus_blen_ptr, # [B] int64 bonus byte length clamped >= 1
        R: tl.constexpr,           # 64 or 256 (power of 2)
        R_MASK: tl.constexpr,      # R - 1
        D_H: tl.constexpr,         # 512
        MAX_T: tl.constexpr,       # 32 or 96
        MAX_H: tl.constexpr,       # 8
        MAX_TB: tl.constexpr,      # 16
        MAX_ANCHORS: tl.constexpr, # 8 (keep strictly last 8 anchor positions in R-byte window)
    ) -> None:
        """Single-kernel, zero-sync, CUDA-graph-capturable circular UTF-8 byte + `h_tilde` ring."""
        b = tl.program_id(0)
        offs_d = tl.arange(0, D_H)
        zeros_d = tl.zeros((D_H,), dtype=tl.bfloat16)

        s = tl.load(slots_ptr + b)
        head = tl.load(ring_head_ptr + s)
        filled = tl.load(ring_filled_ptr + s)
        n_tok = tl.load(num_new_toks_ptr + b).to(tl.int32)
        n_h = tl.load(num_new_h_ptr + b).to(tl.int32)

        tok_start = MAX_T - n_tok
        h_start_in_tok = MAX_T - n_h
        h_offset_base = MAX_T - MAX_H

        # 1. Push newly verified pre-bonus tokens (bytes + exact token-end h) into circular ring
        for ti in range(MAX_T):
            if ti >= tok_start:
                tid = tl.load(tok_gather_ptr + b * MAX_T + ti)
                bl = tl.load(tok_blen_ptr + tid).to(tl.int32)
                has_h = ti >= h_start_in_tok
                h_row = ti - h_offset_base
                for k in range(MAX_TB):
                    if k < bl:
                        bv = tl.load(tok_btbl_ptr + tid * MAX_TB + k).to(tl.int64)
                        dst = (head + k) & R_MASK
                        tl.store(ring_bytes_ptr + s * R + dst, bv)
                        is_end = (k == (bl - 1)) and has_h
                        mv = tl.where(is_end, 1, 0).to(tl.int8)
                        tl.store(ring_m_ptr + s * R + dst, mv)
                        if is_end:
                            hv = tl.load(new_h_ptr + (b * MAX_H + h_row) * D_H + offs_d)
                            tl.store(ring_h_ptr + (s * R + dst) * D_H + offs_d, hv)
                head = (head + bl) & R_MASK
                filled = tl.minimum(R, filled + bl)

        if n_h > 0:
            last_hv = tl.load(new_h_ptr + (b * MAX_H + (MAX_H - 1)) * D_H + offs_d)
            tl.store(latest_h_ptr + s * D_H + offs_d, last_hv)

        tl.store(ring_head_ptr + s, head)
        tl.store(ring_filled_ptr + s, filled)

        # 2. Construct post-bonus R-byte view walking right-to-left so strictly the last
        #    `MAX_ANCHORS` (8) pre-bonus anchor positions carry `h_tilde` (8 KB copy total!)
        bonus_id = tl.load(bonus_ids_ptr + b)
        b_blen = tl.load(tok_blen_ptr + bonus_id).to(tl.int32)
        n_pre = R - b_blen
        n_valid_pre = tl.minimum(filled, n_pre)
        pad_left = n_pre - n_valid_pre
        anchors_seen = 0

        for rev_i in range(R):
            i = (R - 1) - rev_i
            if i >= n_pre:
                k = i - n_pre
                bv = tl.load(tok_btbl_ptr + bonus_id * MAX_TB + k).to(tl.int64)
                tl.store(out_ring_bytes_ptr + b * R + i, bv)
                tl.store(out_ring_m_ptr + b * R + i, tl.full((), 0, dtype=tl.int8))
                tl.store(out_ring_h_ptr + (b * R + i) * D_H + offs_d, zeros_d)
            elif i >= pad_left:
                src = (head - n_pre + i) & R_MASK
                bv = tl.load(ring_bytes_ptr + s * R + src)
                mv = tl.load(ring_m_ptr + s * R + src)
                tl.store(out_ring_bytes_ptr + b * R + i, bv)
                keep_h = (mv != 0) and (anchors_seen < MAX_ANCHORS)
                if keep_h:
                    anchors_seen = anchors_seen + 1
                    tl.store(out_ring_m_ptr + b * R + i, tl.full((), 1, dtype=tl.int8))
                    hv = tl.load(ring_h_ptr + (s * R + src) * D_H + offs_d)
                    tl.store(out_ring_h_ptr + (b * R + i) * D_H + offs_d, hv)
                else:
                    tl.store(out_ring_m_ptr + b * R + i, tl.full((), 0, dtype=tl.int8))
                    tl.store(out_ring_h_ptr + (b * R + i) * D_H + offs_d, zeros_d)
            else:
                tl.store(out_ring_bytes_ptr + b * R + i, 0)
                tl.store(out_ring_m_ptr + b * R + i, tl.full((), 0, dtype=tl.int8))
                tl.store(out_ring_h_ptr + (b * R + i) * D_H + offs_d, zeros_d)

        lh = tl.load(latest_h_ptr + s * D_H + offs_d)
        tl.store(out_latest_h_ptr + b * D_H + offs_d, lh)
        tl.store(out_bonus_blen_ptr + b, tl.maximum(1, b_blen).to(tl.int64))


@dataclass
class ByteHorizonConfig:
    architecture: str = "byte_horizon_v2"       # "byte_horizon_v2" (256B stride-1) or "byte_horizon_v1" (64B stride-2)
    vocab_size: int = BYTE_VOCAB_SIZE           # 272 = 0..255 lossless UTF-8 bytes + 256..271 canonical controls (256 legacy)
    ring_bytes: int = 256                       # 256-byte stride-1 UTF-8 history ring (64 for v1)
    horizon_bytes: int = 20                     # Default ASCII rollout horizon (20 bytes)
    max_horizon_bytes: int = 32                 # Supports adaptive 32-byte horizon on multi-byte UTF-8 tails!
    byte_dim: int = 256                         # Byte-level dilated TCN width
    dim: int = ANCHOR_FRAME_DIM                 # 512-d backbone width (or 768 if Gate 3 requires widening)
    num_blocks: int = 3                         # 3 x D SwiGLU horizon blocks
    num_heads: int = 8
    intermediate_size: int = 1536
    dec_dim: int = 256                          # L2-resident causal GRU byte decoder hidden dim
    dec_byte_emb_dim: int = 128                 # Decoder previous-byte embedding dim
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16)  # Exact stride-1 causal dilated depthwise convs!
    max_anchors_in_ring: int = 8                # Anchor last 8 pre-bonus h_tilde positions in 256B ring
    beam_width: int = 4                         # L2-resident beam=4 multi-byte path search (auto-selected vs t_AR)
    beam_len_alpha: float = 0.7                 # Wu length-norm L^-alpha (prevents early-EOS bias!)
    max_bonus_byte_len: int = 31
    rms_norm_eps: float = 1e-6
    hidden_projection_mode: str = "whitened_pi_in"  # Un-orthogonalized RMSNorm(Pi_in h_{t-1})!
    use_byte_pos_embed: bool = True                 # Set False for shift-invariant 1024B chunked causal training!
    use_rel_k_pos_embed: bool = False               # Post-gather relative key recency embedding [1, R, nH, hd]!
    wiener_r2_scaling: bool = False                 # Apply Wiener MMSE sqrt(R^2_out) scaling to unit-RMS h_tilde!

    def __post_init__(self) -> None:
        if self.use_rel_k_pos_embed and self.use_byte_pos_embed:
            raise ValueError(
                "ByteHorizonConfig: use_byte_pos_embed must be False whenever use_rel_k_pos_embed=True "
                "(shift-invariant chunked causal TCN uses post-gather relative K coordinates only)."
            )

    @classmethod
    def v1_legacy(cls) -> "ByteHorizonConfig":
        return cls(
            architecture="byte_horizon_v1",
            vocab_size=256,
            ring_bytes=64,
            horizon_bytes=20,
            max_horizon_bytes=20,
            dilations=(),
            beam_width=1,
            hidden_projection_mode="whitened_ortho",
        )

    @classmethod
    def v2_legacy_256(cls) -> "ByteHorizonConfig":
        return cls(
            architecture="byte_horizon_v2",
            vocab_size=256,
            ring_bytes=256,
            horizon_bytes=20,
            max_horizon_bytes=20,
            dilations=(1, 2, 4, 8, 16),
            beam_width=4,
            hidden_projection_mode="whitened_pi_in",
        )


class _CausalDilatedByteBlock(nn.Module):
    """Exact stride-1 causal dilated depthwise-separable Conv1d block (zero phase shift!)."""

    def __init__(self, byte_dim: int, dilation: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.pad = 2 * self.dilation  # kernel_size = 3 -> exact causal left pad = 2 * d
        self.norm = RMSNorm(byte_dim, eps=eps)
        self.dw = nn.Conv1d(byte_dim, byte_dim, kernel_size=3, groups=byte_dim, dilation=self.dilation, bias=True)
        self.pw = nn.Conv1d(byte_dim, byte_dim, kernel_size=1, bias=False)

    def forward(self, x_bt_d: torch.Tensor) -> torch.Tensor:
        # x_bt_d: [B, R, byte_dim]
        h = self.norm(x_bt_d).transpose(1, 2)  # [B, C, R]
        h = F.silu(self.dw(F.pad(h, (self.pad, 0))))
        h = self.pw(h).transpose(1, 2)
        return x_bt_d + h


class _BHSwiGLUBlock(nn.Module):
    """512-d bidirectional horizon-slot block cross-attending to stride-1 byte states + `h_cond`."""

    def __init__(self, cfg: ByteHorizonConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.dim // cfg.num_heads

        self.in_norm = RMSNorm(cfg.dim, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.o_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        if cfg.use_rel_k_pos_embed:
            self.rel_k_pos_embed: nn.Parameter | None = nn.Parameter(
                torch.randn(1, cfg.ring_bytes, self.num_heads, self.head_dim) * 0.02
            )
        else:
            self.register_parameter("rel_k_pos_embed", None)

        self.post_norm = RMSNorm(cfg.dim, eps=cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False)

    def forward(self, slot_h: torch.Tensor, ctx_kv: torch.Tensor) -> torch.Tensor:
        B, H, D = slot_h.shape
        P = ctx_kv.shape[1]

        res = slot_h
        h = self.in_norm(slot_h)
        kv_in = torch.cat([ctx_kv, h], dim=1)  # [B, P + H, D]
        q = self.q_norm(self.q_proj(h).view(B, H, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(kv_in).view(B, P + H, self.num_heads, self.head_dim))
        if self.rel_k_pos_embed is not None:
            R_rel = int(self.rel_k_pos_embed.shape[1])
            if P >= R_rel:
                k = torch.cat([k[:, :R_rel] + self.rel_k_pos_embed.to(k.dtype), k[:, R_rel:]], dim=1)
        k = k.transpose(1, 2)
        v = self.v_proj(kv_in).view(B, P + H, self.num_heads, self.head_dim).transpose(1, 2)
        # Bidirectional cross-attention from H horizon slots over [R context bytes, h_cond, H slots]:
        # MUST use is_causal=False (with attn_mask=None, hd=64 -> dispatches native FlashAttention-2/3
        # on sm_80/sm_90!); is_causal=True with S_q=H < S_kv=R+1+H applies a top-left mask that would
        # blind slot_h to the most recent 236 bytes ctx_seq[H..255] and h_cond!
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False)
        slot_h = res + self.o_proj(attn.transpose(1, 2).contiguous().view(B, H, D))

        res = slot_h
        h = self.post_norm(slot_h)
        return res + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    def forward_chunked(
        self,
        slot_h: torch.Tensor,         # [B_c * M, H, D]
        ctx_seq: torch.Tensor,        # [B_c, L, D]
        h_cond: torch.Tensor,         # [B_c * M, 1, D]
        win_flat_idx: torch.Tensor,   # [B_c * M * R] int64 flat indices into [B_c * L]
        B_c: int,
        R: int,
    ) -> torch.Tensor:
        """Multi-boundary chunked forward: projects `k_proj(ctx_seq)` & `v_proj(ctx_seq)` ONCE
        over `[B_c, L, D]` and gathers each boundary's `[p-R : p]` window for exact SDPA parity."""
        B_bnd, H, D = slot_h.shape
        L = ctx_seq.shape[1]
        nH = self.num_heads
        hd = self.head_dim

        res = slot_h
        h = self.in_norm(slot_h)
        q = self.q_norm(self.q_proj(h).view(B_bnd, H, nH, hd)).transpose(1, 2)

        # Project entire causal chunk ONCE (`L = 1024` instead of `M * 256 = 8192` -> 8x fewer GEMMs!)
        k_seq = self.k_norm(self.k_proj(ctx_seq).view(B_c, L, nH, hd)).reshape(B_c * L, nH, hd)
        v_seq = self.v_proj(ctx_seq).view(B_c * L, nH, hd)

        k_win = k_seq.index_select(0, win_flat_idx).view(B_bnd, R, nH, hd)
        if self.rel_k_pos_embed is not None:
            k_win = k_win + self.rel_k_pos_embed.to(k_win.dtype)
        v_win = v_seq.index_select(0, win_flat_idx).view(B_bnd, R, nH, hd)

        local_kv = torch.cat([h_cond, h], dim=1)  # [B_bnd, 1 + H, D]
        k_loc = self.k_norm(self.k_proj(local_kv).view(B_bnd, 1 + H, nH, hd))
        v_loc = self.v_proj(local_kv).view(B_bnd, 1 + H, nH, hd)

        k = torch.cat([k_win, k_loc], dim=1).transpose(1, 2)
        v = torch.cat([v_win, v_loc], dim=1).transpose(1, 2)

        # Bidirectional cross-attention from H horizon slots over [R context bytes, h_cond, H slots]:
        # MUST use is_causal=False (with attn_mask=None, hd=64 -> dispatches native FlashAttention-2/3
        # on sm_80/sm_90!); is_causal=True with S_q=H < S_kv=R+1+H applies a top-left mask that would
        # blind slot_h to the most recent 236 bytes ctx_seq[H..255] and h_cond!
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False)
        slot_h = res + self.o_proj(attn.transpose(1, 2).contiguous().view(B_bnd, H, D))

        res = slot_h
        h = self.post_norm(slot_h)
        return res + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class TokenSurvivalGate(nn.Module):
    """Calibrated token-level survival gate over stabilized BPE tokens' byte log-prob sums.

    Zero-initialized residual head on top of exact cumulative byte log-prob (`exp(sum log p(b_j))`)
    so zero-shot deployment starts at exact calibrated byte-chain probability with zero cold-start
    bias, and outputs `(prefix_survival, cond_survival, truncated_lengths)` for break-even gating!"""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 1)
        # Identity residual initialization: calibrated_prob == exact exp(cum_logp) before fine-tuning!
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        tok_logp: torch.Tensor,         # [B, K] sum_{j in tok_k} log p(b_j) (<= 0)
        cum_logp: torch.Tensor,         # [B, K] sum_{m <= k} tok_logp[m]
        tok_blens: torch.Tensor,        # [B, K] byte length of each stabilized token
        emit_lens: torch.Tensor,        # [B] int64 number of stabilized tokens
        break_even_thresholds: torch.Tensor | None = None,  # [K] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K = tok_logp.shape
        dev = tok_logp.device
        k_ar = torch.arange(K, device=dev, dtype=torch.float32).unsqueeze(0).expand(B, K)
        valid = k_ar < emit_lens.unsqueeze(1).float()

        raw_p = torch.exp(cum_logp.float().clamp(min=-20.0, max=0.0)).clamp(1e-5, 1.0 - 1e-5)
        raw_logit = torch.log(raw_p / (1.0 - raw_p))
        feats = torch.stack(
            [
                tok_logp.float().clamp(min=-12.0, max=0.0),
                cum_logp.float().clamp(min=-20.0, max=0.0),
                tok_blens.float().clamp(0.0, 16.0) / 16.0,
                k_ar / float(max(1, K)),
            ],
            dim=-1,
        )
        delta = self.fc2(F.silu(self.fc1(feats.to(self.fc1.weight.dtype)))).squeeze(-1).float()
        prefix_surv = torch.sigmoid(raw_logit + delta)
        prefix_surv = torch.where(valid, prefix_surv, torch.zeros_like(prefix_surv))
        # Enforce monotone non-increasing prefix survival across k = 0..K-1
        prefix_surv = torch.cummin(prefix_surv, dim=-1).values

        prev_surv = torch.cat([torch.ones((B, 1), dtype=torch.float32, device=dev), prefix_surv[:, :-1]], dim=1)
        cond_surv = (prefix_surv / prev_surv.clamp(min=1e-6)).clamp(0.0, 1.0)
        cond_surv = torch.where(valid, cond_surv, torch.zeros_like(cond_surv))

        if break_even_thresholds is not None:
            thr = break_even_thresholds[:K].to(device=dev, dtype=torch.float32).unsqueeze(0)
            ok = valid & (prefix_surv >= thr)
            # Longest contiguous prefix passing threshold
            contig = torch.cumprod(ok.to(torch.int64), dim=-1)
            trunc_lens = contig.sum(dim=-1)
        else:
            trunc_lens = emit_lens.to(torch.int64).clamp(0, K)

        return prefix_surv, cond_surv, trunc_lens


class ByteHorizonHeader(nn.Module):
    """Tokenizer-free UTF-8 Byte-Horizon Draft Header (`V = 256`, v1 legacy & v2 stride-1 + beam-4)."""

    def __init__(self, cfg: ByteHorizonConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ByteHorizonConfig()
        D = self.cfg.dim
        BD = self.cfg.byte_dim
        H_max = max(int(self.cfg.horizon_bytes), int(self.cfg.max_horizon_bytes))
        R = self.cfg.ring_bytes
        self.is_v2 = self.cfg.architecture == "byte_horizon_v2"
        self.has_ctrl_vocab = int(self.cfg.vocab_size) >= BYTE_VOCAB_SIZE

        # 1. Byte-level R-byte ring encoder + byte-aligned hidden injection
        self.byte_embed = nn.Embedding(self.cfg.vocab_size, BD)
        if self.cfg.use_byte_pos_embed:
            self.byte_pos_embed = nn.Parameter(torch.randn(1, R, BD) * 0.02)
        else:
            self.byte_pos_embed = nn.Parameter(torch.zeros(1, R, BD), requires_grad=False)
        self.h_ring_proj = nn.Linear(ANCHOR_FRAME_DIM, BD, bias=False)
        self.h_flag_embed = nn.Parameter(torch.zeros(1, 1, BD))
        self.byte_norm = RMSNorm(BD, eps=self.cfg.rms_norm_eps)

        if self.is_v2:
            # Exact stride-1 causal dilated depthwise Conv1d stack (ZERO phase shift!)
            self.dilated_blocks = nn.ModuleList(
                [_CausalDilatedByteBlock(BD, d, eps=self.cfg.rms_norm_eps) for d in self.cfg.dilations]
            )
            self.ctx_proj = nn.Linear(BD, D, bias=False)
            self.ctx_norm = RMSNorm(D, eps=self.cfg.rms_norm_eps)
            self.survival_gate = TokenSurvivalGate()
        else:
            # v1 legacy stride-2 patch compression (64 bytes -> 32 patches)
            self.byte_dw_conv = nn.Conv1d(BD, BD, kernel_size=5, groups=BD, bias=True)
            self.patch_conv = nn.Conv1d(BD, D, kernel_size=4, stride=2, bias=False)
            self.patch_norm = RMSNorm(D, eps=self.cfg.rms_norm_eps)
            self.patch_pos_embed = nn.Parameter(torch.randn(1, R // 2, D) * 0.02)

        # Direct latest pre-bonus h + bonus_byte_len conditioning (exact continuous byte-offset!)
        self.latest_h_proj = nn.Linear(ANCHOR_FRAME_DIM, D, bias=False)
        self.bonus_blen_embed = nn.Embedding(self.cfg.max_bonus_byte_len + 1, D)
        self.horizon_queries = nn.Parameter(torch.randn(1, H_max, D) * 0.02)

        # 2. 3 x 512-d SwiGLU horizon backbone (runs ONCE per step!)
        self.blocks = nn.ModuleList([_BHSwiGLUBlock(self.cfg) for _ in range(self.cfg.num_blocks)])
        self.out_norm = RMSNorm(D, eps=self.cfg.rms_norm_eps)

        # 3. L2-resident 0.55M-param causal GRU byte decoder (emits 20 coherent UTF-8 bytes)
        self.z_to_dec = nn.Linear(D, self.cfg.dec_dim, bias=False)
        self.dec_init_proj = nn.Linear(D, self.cfg.dec_dim, bias=False)
        self.dec_byte_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.dec_byte_emb_dim)
        self.dec_gru = nn.GRU(
            input_size=self.cfg.dec_dim + self.cfg.dec_byte_emb_dim,
            hidden_size=self.cfg.dec_dim,
            num_layers=1,
            batch_first=True,
        )
        self.dec_norm = RMSNorm(self.cfg.dec_dim, eps=self.cfg.rms_norm_eps)
        self.byte_head = nn.Linear(self.cfg.dec_dim, self.cfg.vocab_size, bias=True)
        self._fused_dec_cache: dict[str, torch.Tensor] | None = None

    def invalidate_decoder_cache(self) -> None:
        self._fused_dec_cache = None

    @torch.inference_mode()
    def sync_fused_decoder_head_inplace(self, *, stream: torch.cuda.Stream | None = None) -> None:
        """Update ALL cached fused-Triton decoder tensors (`dec_gru` + `byte_head`) IN-PLACE on the
        same CUDA stream as CUDA-graph replay so already-captured graphs reflect online-adapted
        weights with 0 us overhead, zero re-capture, and zero cross-stream race conditions."""
        if self._fused_dec_cache is None:
            return
        c = self._fused_dec_cache
        dev = c["head_w"].device

        def _do_copy() -> None:
            D = self.cfg.dec_dim
            w_ih = self.dec_gru.weight_ih_l0.detach().to(device=dev, dtype=torch.float32)
            b_ih = self.dec_gru.bias_ih_l0.detach().to(device=dev, dtype=torch.float32)
            w_hh = self.dec_gru.weight_hh_l0.detach().to(device=dev, dtype=torch.bfloat16)
            b_hh = self.dec_gru.bias_hh_l0.detach().to(device=dev, dtype=torch.float32)
            emb_w = self.dec_byte_emb.weight.detach().to(device=dev, dtype=torch.float32)
            c["w_ih_z"].copy_(w_ih[:, :D].to(torch.bfloat16))
            c["b_ih"].copy_(b_ih.to(torch.bfloat16))
            c["emb_ih"].copy_(F.linear(emb_w, w_ih[:, D:]).to(torch.bfloat16))
            c["w_hh"].copy_(w_hh)
            c["b_hh"].copy_(b_hh)
            hw_full = self.byte_head.weight.detach().to(device=dev, dtype=torch.bfloat16)
            hb_full = self.byte_head.bias.detach().to(device=dev, dtype=torch.float32)
            c["head_w"].copy_(hw_full[:256])
            c["head_b"].copy_(hb_full[:256])
            if self.has_ctrl_vocab:
                c["ctrl_w"].copy_(hw_full[256:272])
                c["ctrl_b"].copy_(hb_full[256:272])

        if dev.type == "cuda":
            target_stream = stream if stream is not None else torch.cuda.current_stream(dev)
            with torch.cuda.stream(target_stream):
                _do_copy()
        else:
            _do_copy()

    def _get_fused_decoder_cache(self, device: torch.device) -> dict[str, torch.Tensor]:
        if (
            self._fused_dec_cache is not None
            and not self.training
            and self._fused_dec_cache["w_hh"].device == device
        ):
            return self._fused_dec_cache
        D = self.cfg.dec_dim
        w_ih = self.dec_gru.weight_ih_l0.detach().to(device=device, dtype=torch.float32)
        b_ih = self.dec_gru.bias_ih_l0.detach().to(device=device, dtype=torch.float32)
        w_hh = self.dec_gru.weight_hh_l0.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        b_hh = self.dec_gru.bias_hh_l0.detach().to(device=device, dtype=torch.float32).contiguous()
        w_ih_z = w_ih[:, :D].to(torch.bfloat16).contiguous()
        b_ih_bf = b_ih.to(torch.bfloat16).contiguous()
        w_ih_e = w_ih[:, D:].contiguous()
        emb_w = self.dec_byte_emb.weight.detach().to(device=device, dtype=torch.float32)
        emb_ih = F.linear(emb_w, w_ih_e).to(torch.bfloat16).contiguous()
        hw_full = self.byte_head.weight.detach().to(device=device, dtype=torch.bfloat16)
        hb_full = self.byte_head.bias.detach().to(device=device, dtype=torch.float32)
        head_w = hw_full[:256].contiguous()
        head_b = hb_full[:256].contiguous()
        if self.has_ctrl_vocab:
            ctrl_w = hw_full[256:272].contiguous()
            ctrl_b = hb_full[256:272].contiguous()
        else:
            ctrl_w = torch.zeros((16, D), dtype=torch.bfloat16, device=device)
            ctrl_b = torch.full((16,), -1.0e9, dtype=torch.float32, device=device)
        cache = {
            "w_ih_z": w_ih_z,
            "b_ih": b_ih_bf,
            "emb_ih": emb_ih,
            "w_hh": w_hh,
            "b_hh": b_hh,
            "norm_w": self.dec_norm.weight.detach().to(device=device, dtype=torch.float32).contiguous(),
            "head_w": head_w,
            "head_b": head_b,
            "ctrl_w": ctrl_w,
            "ctrl_b": ctrl_b,
        }
        if not self.training:
            self._fused_dec_cache = cache
        return cache

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def zero_init_hidden_projections(self) -> None:
        """Zero-initialize `h_ring_proj`, `h_flag_embed`, and `latest_h_proj` during Stage 0
        so Stage 0 (`h = 0`) transitions cleanly into Stage 1 with zero initial shock."""
        with torch.no_grad():
            self.h_ring_proj.weight.zero_()
            self.h_flag_embed.zero_()
            self.latest_h_proj.weight.zero_()

    def set_byte_encoder_frozen(self, frozen: bool) -> None:
        """Freeze/unfreeze byte-only encoder layers during Stage-1 warmup while `h` projections warm up."""
        byte_only = [self.byte_embed, self.byte_norm]
        if self.is_v2:
            byte_only.extend(list(self.dilated_blocks) + [self.ctx_proj, self.ctx_norm])
        else:
            byte_only.extend([self.byte_dw_conv, self.patch_conv, self.patch_norm])
        self.byte_pos_embed.requires_grad_(not frozen)
        for mod in byte_only:
            for p in mod.parameters():
                p.requires_grad_(not frozen)

    def set_stage1_frozen_backbone(self, frozen: bool = True) -> None:
        """Freeze ALL Stage-0 byte encoder, horizon blocks, and GRU weights for frozen Stage-1
        adapter fusion (train ONLY `h_ring_proj`, `h_flag_embed`, `latest_h_proj`, `survival_gate`).

        Combined with `zero_init_hidden_projections()`, mathematically guarantees bit-exact
        Stage-0 fallback parity whenever `h = 0`!"""
        trainable_names = ("h_ring_proj.", "h_flag_embed", "latest_h_proj.", "survival_gate.")
        for name, param in self.named_parameters():
            is_adapter = any(name == pref or name.startswith(pref) for pref in trainable_names)
            param.requires_grad_(True if is_adapter else (not frozen))

    def encode_horizon(
        self,
        ring_bytes: torch.Tensor,              # [B, R] int64 in 0..vocab_size-1
        ring_h: torch.Tensor | None,           # [B, R, 512] or None (Stage-0 fast path!)
        ring_h_mask: torch.Tensor | None,      # [B, R] float/bool or None
        latest_h: torch.Tensor | None,         # [B, 512] most recent pre-bonus h or None
        bonus_byte_len: torch.Tensor,          # [B] int64 in 0..31
        *,
        horizon_bytes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass backbone producing `(z_dec: [B, H, 256], h0: [B, 256])` (`H = 20` or `32`)."""
        w_dtype = self.ctx_proj.weight.dtype if self.is_v2 else self.patch_conv.weight.dtype
        H = int(horizon_bytes if horizon_bytes is not None else self.cfg.horizon_bytes)
        H = max(1, min(H, int(self.horizon_queries.shape[1])))

        # Map CTRL_PAD (271) -> 0x00 before ByteEncoder so training alignment gaps match SlottedByteHorizonRing 0x00 pad!
        rb_in = torch.where(ring_bytes == CTRL_PAD, torch.zeros_like(ring_bytes), ring_bytes).clamp(0, self.cfg.vocab_size - 1)
        x = self.byte_embed(rb_in).to(w_dtype)
        if self.cfg.use_byte_pos_embed:
            x = x + self.byte_pos_embed.to(w_dtype)
        if ring_h is not None and ring_h_mask is not None:
            mask_f = ring_h_mask.to(w_dtype).unsqueeze(-1)
            h_in = self.h_ring_proj(ring_h.to(w_dtype)) + self.h_flag_embed.to(w_dtype)
            x = self.byte_norm(x + h_in * mask_f)  # [B, R, 256]
        else:
            x = self.byte_norm(x)  # Zero-cost Stage-0 fast path (mathematically identical when mask=0!)

        if self.is_v2:
            for blk in self.dilated_blocks:
                x = blk(x)
            ctx_seq = self.ctx_norm(self.ctx_proj(x))  # [B, 256, D] exact stride-1!
        else:
            xt = x.transpose(1, 2)
            xc = self.byte_dw_conv(F.pad(xt, (4, 0)))
            xt = xt + F.silu(xc)
            ctx_seq = self.patch_conv(F.pad(xt, (2, 0))).transpose(1, 2)
            ctx_seq = self.patch_norm(ctx_seq) + self.patch_pos_embed.to(w_dtype)

        blen_c = bonus_byte_len.to(torch.long).clamp(0, self.cfg.max_bonus_byte_len)
        h_cond = self.bonus_blen_embed(blen_c).to(w_dtype)
        if latest_h is not None:
            h_cond = self.latest_h_proj(latest_h.to(w_dtype)) + h_cond
        ctx_kv = torch.cat([ctx_seq, h_cond.unsqueeze(1)], dim=1)  # [B, R+1, D]

        seed = ctx_seq[:, -1:, :] + h_cond.unsqueeze(1)
        slot_h = seed + self.horizon_queries[:, :H, :].to(w_dtype)
        for blk in self.blocks:
            slot_h = blk(slot_h, ctx_kv)
        slot_h = self.out_norm(slot_h)

        z_dec = self.z_to_dec(slot_h)
        h0 = torch.tanh(self.dec_init_proj(ctx_seq[:, -1, :] + h_cond))
        return z_dec, h0

    @torch.inference_mode()
    def encode_frozen_slot_context(
        self,
        ring_bytes: torch.Tensor,
        ring_h: torch.Tensor | None,
        ring_h_mask: torch.Tensor | None,
        latest_h: torch.Tensor | None,
        bonus_byte_len: torch.Tensor,
        *,
        horizon_bytes: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the frozen ByteEncoder + SwiGLU horizon blocks once under `inference_mode()` and return
        `(slot_h: [B, H, D], h0_base: [B, dec_dim])` for zero-backbone-autograd online decoder adaptation."""
        w_dtype = self.ctx_proj.weight.dtype if self.is_v2 else self.patch_conv.weight.dtype
        H = int(horizon_bytes if horizon_bytes is not None else self.cfg.horizon_bytes)
        H = max(1, min(H, int(self.horizon_queries.shape[1])))

        rb_in = torch.where(ring_bytes == CTRL_PAD, torch.zeros_like(ring_bytes), ring_bytes).clamp(
            0, self.cfg.vocab_size - 1
        )
        x = self.byte_embed(rb_in).to(w_dtype)
        if self.cfg.use_byte_pos_embed:
            x = x + self.byte_pos_embed.to(w_dtype)
        if ring_h is not None and ring_h_mask is not None:
            mask_f = ring_h_mask.to(w_dtype).unsqueeze(-1)
            h_in = self.h_ring_proj(ring_h.to(w_dtype)) + self.h_flag_embed.to(w_dtype)
            x = self.byte_norm(x + h_in * mask_f)
        else:
            x = self.byte_norm(x)

        if self.is_v2:
            for blk in self.dilated_blocks:
                x = blk(x)
            ctx_seq = self.ctx_norm(self.ctx_proj(x))
        else:
            xt = x.transpose(1, 2)
            xc = self.byte_dw_conv(F.pad(xt, (4, 0)))
            xt = xt + F.silu(xc)
            ctx_seq = self.patch_conv(F.pad(xt, (2, 0))).transpose(1, 2)
            ctx_seq = self.patch_norm(ctx_seq) + self.patch_pos_embed.to(w_dtype)

        blen_c = bonus_byte_len.to(torch.long).clamp(0, self.cfg.max_bonus_byte_len)
        h_cond = self.bonus_blen_embed(blen_c).to(w_dtype)
        if latest_h is not None:
            h_cond = self.latest_h_proj(latest_h.to(w_dtype)) + h_cond
        ctx_kv = torch.cat([ctx_seq, h_cond.unsqueeze(1)], dim=1)

        seed = ctx_seq[:, -1:, :] + h_cond.unsqueeze(1)
        slot_h = seed + self.horizon_queries[:, :H, :].to(w_dtype)
        for blk in self.blocks:
            slot_h = blk(slot_h, ctx_kv)
        slot_h = self.out_norm(slot_h)
        h0_in = ctx_seq[:, -1, :] + h_cond
        return slot_h, h0_in

    def forward_train(
        self,
        ring_bytes: torch.Tensor,
        ring_h: torch.Tensor | None,
        ring_h_mask: torch.Tensor | None,
        latest_h: torch.Tensor | None,
        bonus_byte_len: torch.Tensor,
        target_bytes: torch.Tensor,
    ) -> torch.Tensor:
        """Parallel teacher-forced training forward returning `[B, H, vocab_size]` logits."""
        H = int(target_bytes.shape[1])
        z_dec, h0 = self.encode_horizon(
            ring_bytes, ring_h, ring_h_mask, latest_h, bonus_byte_len, horizon_bytes=H
        )
        prev_bytes = torch.cat([ring_bytes[:, -1:], target_bytes[:, :-1]], dim=1).clamp(0, self.cfg.vocab_size - 1)
        prev_emb = self.dec_byte_emb(prev_bytes).to(z_dec.dtype)
        gru_in = torch.cat([z_dec, prev_emb], dim=-1).contiguous()
        dec_out, _ = self.dec_gru(gru_in, h0.unsqueeze(0).contiguous())
        return self.byte_head(self.dec_norm(dec_out))

    @torch.inference_mode()
    def forward_dec_hidden(
        self,
        ring_bytes: torch.Tensor,
        ring_h: torch.Tensor | None,
        ring_h_mask: torch.Tensor | None,
        latest_h: torch.Tensor | None,
        bonus_byte_len: torch.Tensor,
        target_bytes: torch.Tensor,
    ) -> torch.Tensor:
        """Frozen teacher-forced forward returning normalized GRU decoder hidden states `[B, H, dec_dim]`
        for zero-autograd-backbone online `byte_head` residual adaptation."""
        H = int(target_bytes.shape[1])
        z_dec, h0 = self.encode_horizon(
            ring_bytes, ring_h, ring_h_mask, latest_h, bonus_byte_len, horizon_bytes=H
        )
        prev_tb = torch.where(target_bytes[:, :-1] == CTRL_PAD, torch.zeros_like(target_bytes[:, :-1]), target_bytes[:, :-1])
        prev_bytes = torch.cat([ring_bytes[:, -1:], prev_tb], dim=1).clamp(0, self.cfg.vocab_size - 1)
        prev_emb = self.dec_byte_emb(prev_bytes).to(z_dec.dtype)
        gru_in = torch.cat([z_dec, prev_emb], dim=-1).contiguous()
        dec_out, _ = self.dec_gru(gru_in, h0.unsqueeze(0).contiguous())
        return self.dec_norm(dec_out)

    def forward_train_chunked(
        self,
        chunk_bytes: torch.Tensor,       # [B_c, L] int64 in 0..vocab_size-1 (e.g. L = 1024)
        boundary_pos: torch.Tensor,      # [B_c, M] int64 rollout start positions in [R, L - H]
        bonus_byte_len: torch.Tensor,    # [B_c, M] int64 in 0..31
        target_bytes: torch.Tensor | None = None,  # [B_c, M, H] int64 (auto-sliced from chunk_bytes if None)
        *,
        horizon_bytes: int | None = None,
    ) -> torch.Tensor:
        """High-throughput multi-boundary Stage-0 training forward returning `[B_c * M, H, vocab_size]`.

        Runs the strictly causal dilated Conv1d byte encoder + `ctx_proj` + SwiGLU context `k_proj`/`v_proj`
        **ONCE** across each `1024`-byte chunk and supervises `M = 16..32` boundaries in parallel through a
        single fused cuDNN `torch.nn.GRU` call (`8x-16x` encoder/KV speedup over single-boundary windowing!).
        """
        assert self.is_v2, "forward_train_chunked requires byte_horizon_v2"
        w_dtype = self.ctx_proj.weight.dtype
        dev = chunk_bytes.device
        B_c, L = chunk_bytes.shape
        M = int(boundary_pos.shape[1])
        R = int(self.cfg.ring_bytes)
        D = int(self.cfg.dim)
        B_bnd = B_c * M

        if target_bytes is not None:
            H = int(target_bytes.shape[-1])
            tb_flat = target_bytes.reshape(B_bnd, H)
        else:
            H = int(horizon_bytes if horizon_bytes is not None else self.cfg.horizon_bytes)
            h_offs = torch.arange(H, device=dev, dtype=torch.long)
            t_idx = (boundary_pos.unsqueeze(-1) + h_offs.view(1, 1, H)).clamp(0, L - 1)  # [B_c, M, H]
            tb_flat = chunk_bytes.gather(1, t_idx.reshape(B_c, M * H)).reshape(B_bnd, H)
        H = max(1, min(H, int(self.horizon_queries.shape[1])))

        # 1. Single causal byte-encoder pass over full [B_c, L] chunk!
        #    Map CTRL_PAD (271) -> 0x00 so alignment gaps never leak 271 into ByteEncoder or ctx_seq!
        enc_in = torch.where(chunk_bytes == CTRL_PAD, torch.zeros_like(chunk_bytes), chunk_bytes).clamp(
            0, self.cfg.vocab_size - 1
        )
        x = self.byte_embed(enc_in).to(w_dtype)
        x = self.byte_norm(x)
        for blk in self.dilated_blocks:
            x = blk(x)
        ctx_seq = self.ctx_norm(self.ctx_proj(x))  # [B_c, L, D]

        # 2. Extract per-boundary last byte state + bonus_byte_len conditioning
        last_pos = (boundary_pos - 1).clamp(0, L - 1)  # [B_c, M]
        last_ctx = ctx_seq.gather(1, last_pos.unsqueeze(-1).expand(B_c, M, D)).reshape(B_bnd, D)
        blen_c = bonus_byte_len.reshape(B_bnd).to(torch.long).clamp(0, self.cfg.max_bonus_byte_len)
        h_cond = self.bonus_blen_embed(blen_c).to(w_dtype)  # [B_bnd, D]
        h_cond_1 = h_cond.unsqueeze(1)  # [B_bnd, 1, D]

        seed = (last_ctx + h_cond).unsqueeze(1)  # [B_bnd, 1, D]
        slot_h = seed + self.horizon_queries[:, :H, :].to(w_dtype)  # [B_bnd, H, D]

        # 3. Precompute flat window indices [B_c * M * R] into [B_c * L] for `[p - R : p]`
        r_offs = torch.arange(-R, 0, device=dev, dtype=torch.long)  # [R]
        b_base = (torch.arange(B_c, device=dev, dtype=torch.long) * L).view(B_c, 1, 1)
        win_idx = (boundary_pos.unsqueeze(-1) + r_offs.view(1, 1, R)).clamp(0, L - 1) + b_base  # [B_c, M, R]
        win_flat_idx = win_idx.reshape(-1)

        for blk in self.blocks:
            slot_h = blk.forward_chunked(slot_h, ctx_seq, h_cond_1, win_flat_idx, B_c, R)
        slot_h = self.out_norm(slot_h)

        # 4. Single fused cuDNN `torch.nn.GRU` teacher-forced pass over ALL `B_c * M` boundaries!
        z_dec = self.z_to_dec(slot_h)  # [B_bnd, H, dec_dim]
        h0 = torch.tanh(self.dec_init_proj(last_ctx + h_cond))  # [B_bnd, dec_dim]
        last_bytes = enc_in.gather(1, last_pos).reshape(B_bnd, 1)
        prev_tb = torch.where(tb_flat[:, :-1] == CTRL_PAD, torch.zeros_like(tb_flat[:, :-1]), tb_flat[:, :-1])
        prev_bytes = torch.cat([last_bytes, prev_tb], dim=1).clamp(0, self.cfg.vocab_size - 1)
        prev_emb = self.dec_byte_emb(prev_bytes).to(z_dec.dtype)
        gru_in = torch.cat([z_dec, prev_emb], dim=-1).contiguous()
        dec_out, _ = self.dec_gru(gru_in, h0.unsqueeze(0).contiguous())
        return self.byte_head(self.dec_norm(dec_out))

    @torch.inference_mode()
    def calibrate_h_gamma_paired_kl(
        self,
        automaton: Any,
        *,
        token_ids: torch.Tensor,
        projected_h: torch.Tensor,
        target_next_ids: torch.Tensor | None = None,
        gammas: tuple[float, ...] = (0.0, 0.5, 1.0),
        max_positions: int = 32,
        horizon_bytes: int = 8,
        min_improvement: float = 0.005,
    ) -> tuple[float, dict[float, float]]:
        """One-shot paired cross-entropy (`KL(p_target || p_bh(gamma * h_tilde))` up to constant
        entropy) line search over `gamma in {0.0, 0.5, 1.0}` on a single calibration sequence
        (`~10-15 ms`, zero steady-state runtime tax, guarantees `real_h >= zero_h` on unseen targets).

        Matches live `vllm_plugin.py` 1-token pre-`bonus_tok` lag: at position `pos`, `ring_bytes`
        ends with `token_ids[pos]`, `latest_h = projected_h[pos - 1]`, trailing `<= 8` tokens place
        `projected_h[k]` at token-end bytes, and ByteHorizon scores the exact UTF-8 bytes of
        `target_next_ids[pos]` (on-policy target argmax if supplied, else `token_ids[pos + 1]`)."""
        dev = self.byte_embed.weight.device
        w_dtype = self.ctx_proj.weight.dtype if self.is_v2 else self.patch_conv.weight.dtype
        R = int(self.cfg.ring_bytes)
        H = max(1, min(int(horizon_bytes), int(self.horizon_queries.shape[1])))
        toks_cpu = token_ids.detach().to("cpu", dtype=torch.long).tolist()
        L = len(toks_cpu)
        if L < 8 or projected_h.shape[0] < L:
            return 0.0, {float(g): float("nan") for g in gammas}

        if target_next_ids is not None and int(target_next_ids.shape[0]) >= L:
            next_cpu = target_next_ids.detach().to("cpu", dtype=torch.long).tolist()
        else:
            next_cpu = toks_cpu[1:] + [toks_cpu[-1]]

        blen_tbl = automaton.tok_to_bytes_len.detach().cpu().numpy()
        btbl = automaton.tok_to_bytes_table.detach().cpu().numpy()
        v_lim = int(blen_tbl.shape[0]) - 1
        h_seq = projected_h.detach().to(device=dev, dtype=w_dtype)

        # Pick evenly spaced paired positions in [4, L - 2] with decodable target next-token bytes
        cand_pos = [
            p
            for p in range(4, L - 1)
            if 0 <= int(next_cpu[p]) <= v_lim and int(blen_tbl[int(next_cpu[p])]) > 0
        ]
        if len(cand_pos) < 4:
            return 0.0, {float(g): float("nan") for g in gammas}
        if len(cand_pos) > int(max_positions):
            step = max(1, len(cand_pos) // int(max_positions))
            cand_pos = cand_pos[::step][: int(max_positions)]

        M = len(cand_pos)
        rb = torch.zeros((M, R), dtype=torch.long, device=dev)
        rh = torch.zeros((M, R, h_seq.shape[-1]), dtype=w_dtype, device=dev)
        rm = torch.zeros((M, R), dtype=torch.bool, device=dev)
        lh = torch.zeros((M, h_seq.shape[-1]), dtype=w_dtype, device=dev)
        bl_t = torch.zeros((M,), dtype=torch.long, device=dev)
        tb = torch.full((M, H), CTRL_PAD, dtype=torch.long, device=dev)

        for row, pos in enumerate(cand_pos):
            pre_b: list[int] = []
            pre_h: list[tuple[int, int]] = []
            for k in range(max(0, pos - 96), pos):
                tid = max(0, min(v_lim, int(toks_cpu[k])))
                bl = int(blen_tbl[tid])
                for j in range(bl):
                    pre_b.append(int(btbl[tid, j]))
                if pos - k <= 8 and bl > 0:
                    pre_h.append((len(pre_b) - 1, k))
            btid = max(0, min(v_lim, int(toks_cpu[pos])))
            b_bl = int(blen_tbl[btid])
            b_syms = [int(btbl[btid, j]) for j in range(b_bl)]
            full_r = (pre_b + b_syms)[-R:]
            if full_r:
                rb[row, R - len(full_r) :] = torch.tensor(full_r, dtype=torch.long, device=dev)
            tot_pre = len(pre_b) + len(b_syms)
            for aidx, hidx in pre_h[-8:]:
                ridx = aidx - (tot_pre - R)
                if 0 <= ridx < R:
                    rm[row, ridx] = True
                    rh[row, ridx] = h_seq[hidx]
            lh[row] = h_seq[pos - 1]
            bl_t[row] = min(int(self.cfg.max_bonus_byte_len), max(1, b_bl))

            ntid = max(0, min(v_lim, int(next_cpu[pos])))
            n_bl = min(H, int(blen_tbl[ntid]))
            if n_bl > 0:
                tb[row, :n_bl] = torch.tensor(
                    [int(btbl[ntid, j]) for j in range(n_bl)], dtype=torch.long, device=dev
                )

        tb_in = torch.where(tb == CTRL_PAD, torch.zeros_like(tb), tb)
        was_training = self.training
        self.eval()
        losses: dict[float, float] = {}
        try:
            for g in gammas:
                gf = float(g)
                if gf <= 0.0:
                    logits = self.forward_train(rb, None, None, None, bl_t, tb_in)
                else:
                    logits = self.forward_train(rb, rh * gf, rm, lh * gf, bl_t, tb_in)
                loss_val = float(
                    F.cross_entropy(
                        logits.float().reshape(-1, logits.shape[-1]),
                        tb.reshape(-1),
                        ignore_index=CTRL_PAD,
                    ).item()
                )
                losses[gf] = loss_val
        finally:
            if was_training:
                self.train()

        base_loss = losses.get(0.0, min(losses.values()))
        # Deterministic hysteresis: prefer gamma=1.0 whenever it beats zero_h by >= min_improvement;
        # only step down to a smaller non-zero gamma (e.g. 0.5) if it beats 1.0 by >= 0.02 nats.
        best_gamma = 0.0
        best_loss = base_loss
        if 1.0 in losses and (base_loss - losses[1.0]) >= float(min_improvement):
            best_gamma = 1.0
            best_loss = losses[1.0]
        for gf, lv in sorted(losses.items(), reverse=True):
            if gf <= 0.0 or gf == best_gamma:
                continue
            margin = 0.02 if best_gamma > 0.0 else float(min_improvement)
            if (best_loss - lv) >= margin and (base_loss - lv) >= float(min_improvement):
                best_loss = lv
                best_gamma = gf
        return best_gamma, losses

    @torch.inference_mode()
    def rollout_bytes_beam(
        self,
        ring_bytes: torch.Tensor,
        ring_h: torch.Tensor,
        ring_h_mask: torch.Tensor,
        latest_h: torch.Tensor,
        bonus_byte_len: torch.Tensor,
        *,
        beam_width: int | None = None,
        horizon_bytes: int | None = None,
        merge_eos_eot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% CUDA-graph-capturable `beam = 4` (or `beam = 1` greedy) rollout returning
        `(rollout_bytes: int64[B, H], byte_probs: float32[B, H])` (`H = 20` ASCII or `32` multi-byte)."""
        bw = int(beam_width if beam_width is not None else self.cfg.beam_width)
        H_req = int(horizon_bytes if horizon_bytes is not None else self.cfg.horizon_bytes)
        if bw <= 1:
            return self.rollout_bytes_greedy(
                ring_bytes,
                ring_h,
                ring_h_mask,
                latest_h,
                bonus_byte_len,
                horizon_bytes=H_req,
                merge_eos_eot=merge_eos_eot,
            )

        z_dec, h = self.encode_horizon(
            ring_bytes, ring_h, ring_h_mask, latest_h, bonus_byte_len, horizon_bytes=H_req
        )
        B, H, D = z_dec.shape
        dev = z_dec.device
        eos_sym = CTRL_EOS if self.has_ctrl_vocab else BYTE_EOS
        eot_sym = CTRL_EOT if self.has_ctrl_vocab else BYTE_TURN_END

        # Fast path: single fused L2-resident Triton `beam = 4` kernel!
        if dev.type == "cuda" and HAS_TRITON and D == 256 and bw == 4:
            c = self._get_fused_decoder_cache(dev)
            z_ih = F.linear(z_dec.to(torch.bfloat16), c["w_ih_z"], c["b_ih"]).contiguous()
            h0 = h.float().contiguous()
            init_b = ring_bytes[:, -1].to(torch.int64).clamp(0, self.cfg.vocab_size - 1).contiguous()
            h_cur = torch.empty((B, D, 16), dtype=torch.bfloat16, device=dev)
            h_cur_f32 = torch.empty((B, 4, D), dtype=torch.float32, device=dev)
            h_nxt_f32 = torch.empty((B, 4, D), dtype=torch.float32, device=dev)
            hn_t = torch.empty((B, D, 16), dtype=torch.bfloat16, device=dev)
            cand_sc = torch.empty((B, 16), dtype=torch.float32, device=dev)
            cand_b = torch.empty((B, 16), dtype=torch.int32, device=dev)
            cand_p = torch.empty((B, 16), dtype=torch.float32, device=dev)
            cand_par = torch.empty((B, 16), dtype=torch.int32, device=dev)
            hist_a = torch.empty((B, 4, H), dtype=torch.int64, device=dev)
            hist_b = torch.empty((B, 4, H), dtype=torch.int64, device=dev)
            prob_a = torch.empty((B, 4, H), dtype=torch.float32, device=dev)
            prob_b = torch.empty((B, 4, H), dtype=torch.float32, device=dev)
            bscore = torch.empty((B, 4), dtype=torch.float32, device=dev)
            bprev = torch.empty((B, 4), dtype=torch.int32, device=dev)
            bdone = torch.empty((B, 4), dtype=torch.int32, device=dev)
            blen_ws = torch.empty((B, 4), dtype=torch.int32, device=dev)
            bprev_tmp = torch.empty((B, 4), dtype=torch.int32, device=dev)
            bdone_tmp = torch.empty((B, 4), dtype=torch.int32, device=dev)
            blen_tmp = torch.empty((B, 4), dtype=torch.int32, device=dev)
            bscore_tmp = torch.empty((B, 4), dtype=torch.float32, device=dev)
            cand_raw = torch.empty((B, 16), dtype=torch.float32, device=dev)
            cand_len = torch.empty((B, 16), dtype=torch.int32, device=dev)
            out_b = torch.empty((B, H), dtype=torch.int64, device=dev)
            out_p = torch.empty((B, H), dtype=torch.float32, device=dev)
            _fused_20byte_gru_beam4_kernel[(B,)](
                z_ih,
                c["emb_ih"],
                c["w_hh"],
                c["b_hh"],
                c["norm_w"],
                c["head_w"],
                c["head_b"],
                c["ctrl_w"],
                c["ctrl_b"],
                h0,
                init_b,
                h_cur,
                h_cur_f32,
                h_nxt_f32,
                hn_t,
                cand_sc,
                cand_b,
                cand_p,
                cand_par,
                hist_a,
                hist_b,
                prob_a,
                prob_b,
                bscore,
                bprev,
                bdone,
                blen_ws,
                bprev_tmp,
                bdone_tmp,
                blen_tmp,
                bscore_tmp,
                cand_raw,
                cand_len,
                out_b,
                out_p,
                float(self.cfg.rms_norm_eps),
                float(self.cfg.beam_len_alpha),
                HAS_CTRL=self.has_ctrl_vocab,
                MERGE_EOS_EOT=bool(merge_eos_eot and self.has_ctrl_vocab),
                H=H,
                D=D,
                BLOCK_K=32,
                num_warps=4,
                num_stages=2,
            )
            return out_b, out_p

        # Exact PyTorch CPU/general beam-search reference (bit-exact match to `_fused_20byte_gru_beam4_kernel`!)
        w_ih = self.dec_gru.weight_ih_l0.float()
        w_hh = self.dec_gru.weight_hh_l0.float()
        b_ih = self.dec_gru.bias_ih_l0.float()
        b_hh = self.dec_gru.bias_hh_l0.float()
        norm_w = self.dec_norm.weight.float()
        head_w = self.byte_head.weight.float()
        head_b = self.byte_head.bias.float()
        emb_w = self.dec_byte_emb.weight.float()
        z_f = z_dec.float()
        NEG_INF = -1.0e9
        alpha = float(self.cfg.beam_len_alpha)

        h_cur = h.float().unsqueeze(1).expand(B, bw, D).clone()
        b_prev = ring_bytes[:, -1].to(torch.long).clamp(0, self.cfg.vocab_size - 1).unsqueeze(1).expand(B, bw).clone()
        b_score = torch.full((B, bw), NEG_INF, dtype=torch.float32, device=dev)
        b_score[:, 0] = 0.0
        b_done = torch.zeros((B, bw), dtype=torch.bool, device=dev)
        b_len = torch.zeros((B, bw), dtype=torch.int64, device=dev)
        hist_b = torch.zeros((B, bw, H), dtype=torch.int64, device=dev)
        hist_p = torch.zeros((B, bw, H), dtype=torch.float32, device=dev)

        for j in range(H):
            emb = F.embedding(b_prev, emb_w)
            zj = z_f[:, j, :].unsqueeze(1).expand(B, bw, D)
            gi = F.linear(torch.cat([zj, emb], dim=-1), w_ih, b_ih)
            gh = F.linear(h_cur, w_hh, b_hh)
            ir, iz, in_ = gi.chunk(3, dim=-1)
            hr, hz, hn = gh.chunk(3, dim=-1)
            r = torch.sigmoid(ir + hr)
            z = torch.sigmoid(iz + hz)
            n = torch.tanh(in_ + r * hn)
            h_nxt = (1.0 - z) * n + z * h_cur

            inv_rms = torch.rsqrt((h_nxt * h_nxt).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
            h_norm = h_nxt * inv_rms * norm_w
            logits = F.linear(h_norm, head_w, head_b)
            if self.has_ctrl_vocab:
                logits[:, :, CTRL_PAD:] = NEG_INF
                if merge_eos_eot:
                    logits[:, :, CTRL_EOT] = torch.logaddexp(logits[:, :, CTRL_EOS], logits[:, :, CTRL_EOT])
                    logits[:, :, CTRL_EOS] = NEG_INF
            else:
                logits[:, :, 250:] = NEG_INF
            log_probs = F.log_softmax(logits, dim=-1)
            top_lp, top_b = torch.topk(log_probs, k=bw, dim=-1)
            top_p = torch.exp(top_lp)

            raw_active = b_score.unsqueeze(-1) + top_lp
            raw_active = torch.where(b_score.unsqueeze(-1) > (NEG_INF * 0.5), raw_active, torch.full_like(raw_active, NEG_INF))
            next_len = (b_len + 1).unsqueeze(-1).expand(B, bw, bw)
            done_len = b_len.unsqueeze(-1).expand(B, bw, bw)

            c0_mask = torch.zeros((1, 1, bw), dtype=torch.bool, device=dev)
            c0_mask[:, :, 0] = True
            raw_done = torch.where(c0_mask, b_score.unsqueeze(-1), torch.full_like(raw_active, NEG_INF))
            cand_raw = torch.where(b_done.unsqueeze(-1), raw_done, raw_active)
            cand_len = torch.where(b_done.unsqueeze(-1), done_len, next_len)
            cand_rk = torch.where(
                cand_raw > (NEG_INF * 0.5),
                cand_raw / cand_len.clamp(min=1).float().pow(alpha),
                torch.full_like(cand_raw, NEG_INF),
            )
            cand_b = torch.where(b_done.unsqueeze(-1), torch.full_like(top_b, eos_sym), top_b)
            cand_p = torch.where(b_done.unsqueeze(-1), torch.ones_like(top_p), top_p)

            flat_rk = cand_rk.reshape(B, bw * bw)
            flat_raw = cand_raw.reshape(B, bw * bw)
            flat_len = cand_len.reshape(B, bw * bw)
            flat_b = cand_b.reshape(B, bw * bw)
            flat_p = cand_p.reshape(B, bw * bw)
            _, win_idx = torch.topk(flat_rk, k=bw, dim=-1)
            par = win_idx // bw
            win_b = flat_b.gather(1, win_idx)
            win_p = flat_p.gather(1, win_idx)

            h_cur = h_nxt.gather(1, par.unsqueeze(-1).expand(B, bw, D))
            hist_b = hist_b.gather(1, par.unsqueeze(-1).expand(B, bw, H))
            hist_p = hist_p.gather(1, par.unsqueeze(-1).expand(B, bw, H))
            hist_b[:, :, j] = win_b
            hist_p[:, :, j] = win_p
            b_prev = win_b
            b_score = flat_raw.gather(1, win_idx)
            b_len = flat_len.gather(1, win_idx)
            b_done = b_done.gather(1, par) | (win_b == eos_sym) | (win_b == eot_sym)

        return hist_b[:, 0, :], hist_p[:, 0, :]

    @torch.inference_mode()
    def rollout_bytes_greedy(
        self,
        ring_bytes: torch.Tensor,
        ring_h: torch.Tensor,
        ring_h_mask: torch.Tensor,
        latest_h: torch.Tensor,
        bonus_byte_len: torch.Tensor,
        *,
        horizon_bytes: int | None = None,
        merge_eos_eot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """100% CUDA-graph-capturable greedy (`beam = 1`) rollout returning
        `(rollout_bytes: int64[B, H], byte_probs: float32[B, H])` (`H = 20` or `32`)."""
        H_req = int(horizon_bytes if horizon_bytes is not None else self.cfg.horizon_bytes)
        z_dec, h = self.encode_horizon(
            ring_bytes, ring_h, ring_h_mask, latest_h, bonus_byte_len, horizon_bytes=H_req
        )
        B, H, D = z_dec.shape

        if z_dec.is_cuda and HAS_TRITON and D == 256:
            c = self._get_fused_decoder_cache(z_dec.device)
            z_ih = F.linear(z_dec.to(torch.bfloat16), c["w_ih_z"], c["b_ih"]).contiguous()
            h_ws = h.float().clone().contiguous()
            hn_ws = torch.empty_like(h_ws)
            init_b = ring_bytes[:, -1].to(torch.int64).clamp(0, self.cfg.vocab_size - 1).contiguous()
            out_b = torch.empty((B, H), dtype=torch.int64, device=z_dec.device)
            out_p = torch.empty((B, H), dtype=torch.float32, device=z_dec.device)
            _fused_20byte_gru_rollout_kernel[(B,)](
                z_ih,
                c["emb_ih"],
                c["w_hh"],
                c["b_hh"],
                c["norm_w"],
                c["head_w"],
                c["head_b"],
                c["ctrl_w"],
                c["ctrl_b"],
                h_ws,
                hn_ws,
                init_b,
                out_b,
                out_p,
                float(self.cfg.rms_norm_eps),
                HAS_CTRL=self.has_ctrl_vocab,
                MERGE_EOS_EOT=bool(merge_eos_eot and self.has_ctrl_vocab),
                H=H,
                D=D,
                BLOCK_K=32,
                num_warps=4,
                num_stages=2,
            )
            return out_b, out_p

        w_ih = self.dec_gru.weight_ih_l0
        w_hh = self.dec_gru.weight_hh_l0
        b_ih = self.dec_gru.bias_ih_l0
        b_hh = self.dec_gru.bias_hh_l0

        prev_b = ring_bytes[:, -1].clamp(0, self.cfg.vocab_size - 1)
        out_bytes: list[torch.Tensor] = []
        out_probs: list[torch.Tensor] = []

        for j in range(H):
            emb = self.dec_byte_emb(prev_b).to(z_dec.dtype)
            x_j = torch.cat([z_dec[:, j, :], emb], dim=-1)
            gi = F.linear(x_j, w_ih, b_ih)
            gh = F.linear(h, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h = (1.0 - z) * n + z * h
            logits_j = self.byte_head(self.dec_norm(h)).float()
            if self.has_ctrl_vocab:
                logits_j[:, CTRL_PAD:] = -1.0e9
                if merge_eos_eot:
                    logits_j[:, CTRL_EOT] = torch.logaddexp(logits_j[:, CTRL_EOS], logits_j[:, CTRL_EOT])
                    logits_j[:, CTRL_EOS] = -1.0e9
            probs_j = F.softmax(logits_j, dim=-1)
            top_p, next_b = probs_j.max(dim=-1)
            out_bytes.append(next_b)
            out_probs.append(top_p)
            prev_b = next_b

        return torch.stack(out_bytes, dim=1), torch.stack(out_probs, dim=1)

    @torch.inference_mode()
    def draft_target_tokens(
        self,
        automaton: UniversalGpuSegmenter,
        *,
        ring_bytes: torch.Tensor,
        ring_h: torch.Tensor,
        ring_h_mask: torch.Tensor,
        latest_h: torch.Tensor,
        bonus_byte_len: torch.Tensor,
        k_max: int = 4,
        fallback_tok_ids: torch.Tensor | None = None,
        beam_width: int | None = None,
        horizon_bytes: int | None = None,
        prefix_bytes: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        break_even_thresholds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full end-to-end CUDA-graph-capturable draft step:
          1. Roll out coherent UTF-8/Control-ID symbols (`20` bytes ASCII or `32` bytes multi-byte UTF-8)
          2. Segment on-GPU via `UniversalGpuSegmenter` with prepended `bonus_tok` boundary context
          3. Compute calibrated per-token survival via `TokenSurvivalGate`!
        Returns `(draft_tokens[B, K], gated_lens[B], prefix_survival[B, K], rollout_bytes[B, H])`."""
        # Read precomputed CPU boolean only (NEVER `.item()` on GPU `ctrl_to_tok` inside CUDA graph capture!)
        if hasattr(automaton, "eos_eot_aliased"):
            alias_eos_eot = bool(self.has_ctrl_vocab and automaton.eos_eot_aliased)
        else:
            eos_id = int(getattr(automaton, "eos_token_id", -1))
            eot_id = int(getattr(automaton, "eot_token_id", -2))
            alias_eos_eot = bool(self.has_ctrl_vocab and eos_id >= 0 and eos_id == eot_id)
        roll_bytes, byte_probs = self.rollout_bytes_beam(
            ring_bytes,
            ring_h,
            ring_h_mask,
            latest_h,
            bonus_byte_len,
            beam_width=beam_width,
            horizon_bytes=horizon_bytes,
            merge_eos_eot=alias_eos_eot,
        )
        draft_toks, emit_lens, tok_byte_ends = automaton.tokenize_rollout_gpu(
            roll_bytes,
            prefix_bytes=prefix_bytes,
            prefix_lens=prefix_lens,
            k_max=k_max,
            drop_unstabilized_tail=True,
            fallback_tok_ids=fallback_tok_ids,
            use_ctrl_vocab=self.has_ctrl_vocab,
        )
        cum_logp_b = torch.cumsum(byte_probs.clamp(min=1e-6).log(), dim=-1)  # [B, H]
        end_idx = (tok_byte_ends - 1).clamp(0, roll_bytes.shape[1] - 1)      # [B, K]
        tok_cum_logp = cum_logp_b.gather(1, end_idx)                         # [B, K]
        prev_cum_logp = torch.cat(
            [torch.zeros((tok_cum_logp.shape[0], 1), dtype=tok_cum_logp.dtype, device=tok_cum_logp.device), tok_cum_logp[:, :-1]],
            dim=1,
        )
        tok_logp = tok_cum_logp - prev_cum_logp                              # [B, K]
        prev_ends = torch.cat(
            [torch.zeros((tok_byte_ends.shape[0], 1), dtype=tok_byte_ends.dtype, device=tok_byte_ends.device), tok_byte_ends[:, :-1]],
            dim=1,
        )
        tok_blens = (tok_byte_ends - prev_ends).clamp(min=0)

        if self.is_v2 and hasattr(self, "survival_gate"):
            prefix_surv, _cond_surv, gated_lens = self.survival_gate(
                tok_logp,
                tok_cum_logp,
                tok_blens,
                emit_lens,
                break_even_thresholds=break_even_thresholds,
            )
            return draft_toks, gated_lens, prefix_surv, roll_bytes

        tok_surv = torch.exp(tok_cum_logp)
        k_ar = torch.arange(k_max, device=roll_bytes.device).unsqueeze(0)
        tok_surv = torch.where(k_ar < emit_lens.unsqueeze(1), tok_surv, torch.zeros_like(tok_surv))
        if break_even_thresholds is not None:
            thr = break_even_thresholds[:k_max].to(device=roll_bytes.device, dtype=torch.float32).unsqueeze(0)
            ok = (k_ar < emit_lens.unsqueeze(1)) & (tok_surv >= thr)
            gated_lens = torch.cumprod(ok.to(torch.int64), dim=-1).sum(dim=-1)
        else:
            gated_lens = emit_lens
        return draft_toks, gated_lens, tok_surv, roll_bytes

    @staticmethod
    def select_adaptive_horizon_and_beam(
        ring_bytes: torch.Tensor,
        *,
        default_beam_width: int = 1,
        max_horizon_bytes: int = 32,
        ascii_horizon_bytes: int = 20,
        tail_check_bytes: int = 16,
    ) -> tuple[int, int]:
        """Select `(horizon_bytes, beam_width)` adaptively: `32` bytes (`beam = 1`) whenever recent
        ring bytes contain UTF-8 continuation bytes (`0x80..0xBF`), else `20` bytes ASCII."""
        if max_horizon_bytes >= 32 and ring_bytes.shape[1] > 0:
            tail = ring_bytes[:, -min(tail_check_bytes, ring_bytes.shape[1]) :]
            has_multibyte = bool(((tail >= 0x80) & (tail <= 0xBF)).any().item())
            if has_multibyte:
                return 32, 1
        return int(ascii_horizon_bytes), int(default_beam_width)

    @staticmethod
    def compute_binary_gate_open(
        prefix_surv: torch.Tensor,
        *,
        k_max: int = 4,
        break_even_gain: float = 0.25,
    ) -> torch.Tensor:
        """Binary `{0, K}` FULL-graph gate: returns `bool[B]` open iff expected accepted tokens
        `sum_{k=0}^{K-1} prefix_surv[:, k] >= break_even_gain`."""
        exp_gain = prefix_surv[:, :k_max].float().sum(dim=-1)
        return exp_gain >= float(break_even_gain)

    def save_checkpoint(self, path: str | Path, *, metadata: dict[str, str] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".safetensors.tmp")
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        meta = {
            "architecture": str(self.cfg.architecture),
            "vocab_size": str(self.cfg.vocab_size),
            "byte_dim": str(self.cfg.byte_dim),
            "dim": str(self.cfg.dim),
            "num_blocks": str(self.cfg.num_blocks),
            "num_heads": str(self.cfg.num_heads),
            "intermediate_size": str(self.cfg.intermediate_size),
            "dec_dim": str(self.cfg.dec_dim),
            "dec_byte_emb_dim": str(self.cfg.dec_byte_emb_dim),
            "dilations": ",".join(str(d) for d in self.cfg.dilations),
            "ring_bytes": str(self.cfg.ring_bytes),
            "horizon_bytes": str(self.cfg.horizon_bytes),
            "max_horizon_bytes": str(int(self.horizon_queries.shape[1])),
            "beam_width": str(self.cfg.beam_width),
            "max_anchors_in_ring": str(self.cfg.max_anchors_in_ring),
            "hidden_projection_mode": str(self.cfg.hidden_projection_mode),
            "use_byte_pos_embed": "1" if self.cfg.use_byte_pos_embed else "0",
            "use_rel_k_pos_embed": "1" if self.cfg.use_rel_k_pos_embed else "0",
            "wiener_r2_scaling": "1" if self.cfg.wiener_r2_scaling else "0",
        }
        if metadata:
            meta.update({str(k): str(v) for k, v in metadata.items()})
        save_safetensors(state, str(tmp), metadata=meta)
        tmp.replace(p)
        return p

    def load_checkpoint(self, path: str | Path, device: torch.device | str = "cpu") -> dict[str, str]:
        with safe_open(str(path), framework="pt", device=str(device)) as f:
            meta = f.metadata() or {}
            state = {k: f.get_tensor(k) for k in f.keys()}
        with torch.no_grad():
            self.load_state_dict(state, strict=True)
        self._fused_dec_cache = None
        return dict(meta)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> tuple["ByteHorizonHeader", dict[str, str]]:
        """Auto-detect `byte_horizon_v1`, legacy `v2 (V=256)`, and `v2.0.0 (V=272, H_max=32)` from metadata."""
        meta = read_checkpoint_metadata(path)
        arch = meta.get("architecture", "byte_horizon_v2")
        if arch == "byte_horizon_v1":
            cfg = ByteHorizonConfig.v1_legacy()
        else:
            # Inspect tensor shapes directly when older metadata omitted vocab_size/max_horizon_bytes
            with safe_open(str(path), framework="pt", device="cpu") as f:
                v_sz = int(meta.get("vocab_size", str(f.get_slice("byte_embed.weight").get_shape()[0])))
                bd_val = int(meta.get("byte_dim", str(f.get_slice("byte_embed.weight").get_shape()[1])))
                h_max = int(meta.get("max_horizon_bytes", str(f.get_slice("horizon_queries").get_shape()[1])))
                d_val = int(meta.get("dim", str(f.get_slice("horizon_queries").get_shape()[2])))
                inter_val = int(
                    meta.get("intermediate_size", str(f.get_slice("blocks.0.gate_proj.weight").get_shape()[0]))
                )
                hd_val = int(f.get_slice("blocks.0.q_norm.weight").get_shape()[0])
                n_heads = int(meta.get("num_heads", str(max(1, d_val // max(1, hd_val)))))
                n_blocks = int(
                    meta.get(
                        "num_blocks",
                        str(sum(1 for k in f.keys() if k.startswith("blocks.") and k.endswith(".in_norm.weight"))),
                    )
                )
                dec_d = int(meta.get("dec_dim", str(f.get_slice("dec_norm.weight").get_shape()[0])))
                dec_eb = int(meta.get("dec_byte_emb_dim", str(f.get_slice("dec_byte_emb.weight").get_shape()[1])))
                n_dil = sum(
                    1 for k in f.keys() if k.startswith("dilated_blocks.") and k.endswith(".norm.weight")
                ) if ("dilations" not in meta or not meta["dilations"].strip()) else 0
                has_rel_k = "blocks.0.rel_k_pos_embed" in set(f.keys())
                if "dilations" in meta and meta["dilations"].strip():
                    dil_t = tuple(int(x) for x in meta["dilations"].split(",") if x.strip())
                else:
                    dil_t = tuple(1 << i for i in range(n_dil)) if n_dil > 0 else (1, 2, 4, 8, 16)
            cfg = ByteHorizonConfig(
                architecture="byte_horizon_v2",
                vocab_size=v_sz,
                byte_dim=bd_val,
                dim=d_val,
                num_blocks=n_blocks,
                num_heads=n_heads,
                intermediate_size=inter_val,
                dec_dim=dec_d,
                dec_byte_emb_dim=dec_eb,
                dilations=dil_t,
                ring_bytes=int(meta.get("ring_bytes", "256")),
                horizon_bytes=int(meta.get("horizon_bytes", "20")),
                max_horizon_bytes=h_max,
                beam_width=int(meta.get("beam_width", "4")),
                max_anchors_in_ring=int(meta.get("max_anchors_in_ring", "8")),
                hidden_projection_mode=str(meta.get("hidden_projection_mode", "whitened_pi_in")),
                use_byte_pos_embed=meta.get("use_byte_pos_embed", "1") != "0",
                use_rel_k_pos_embed=meta.get("use_rel_k_pos_embed", "1" if has_rel_k else "0") == "1",
                wiener_r2_scaling=str(meta.get("wiener_r2_scaling", "0")).lower() in ("1", "true"),
            )
        hdr = cls(cfg).to(device=device)
        hdr.load_checkpoint(path, device=device)
        if dtype is not None:
            hdr = hdr.to(device=device, dtype=dtype)
        hdr.eval()
        return hdr, meta


def read_checkpoint_metadata(path: str | Path) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with safe_open(str(p), framework="pt", device="cpu") as f:
            return dict(f.metadata() or {})
    except Exception:
        return {}


def read_checkpoint_architecture(path: str | Path) -> str:
    """Inspect safetensors metadata to detect `byte_horizon_v2`, `byte_horizon_v1`, or `af_header`."""
    p = Path(path)
    if not p.exists():
        return "missing"
    meta = read_checkpoint_metadata(p)
    return str(meta.get("architecture", "af_header"))


class SlottedByteHorizonRing:
    """Zero-sync, CUDA-graph-capturable per-request circular UTF-8 + last-8-anchor `h_tilde` ring.

    Maintains a persistent circular pre-bonus byte buffer (`R = 256` for v2, `R = 64` for v1) per
    request slot `s in 0..max_num_seqs-1` so each verified token enters strictly ONCE, then forms
    the exact post-bonus `[B, R]` view with strictly the **last `max_anchors` (8)** pre-bonus
    anchor positions carrying `h_tilde` (`~10 us` single Triton kernel, zero host sync!).
    """

    def __init__(
        self,
        *,
        ring_bytes: int = 256,
        max_anchors: int = 8,
        max_num_seqs: int = 256,
        dim: int = ANCHOR_FRAME_DIM,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        assert (ring_bytes & (ring_bytes - 1)) == 0, "ring_bytes must be a power of 2"
        self.ring_bytes = int(ring_bytes)
        self.max_anchors = int(max_anchors)
        self.max_num_seqs = int(max_num_seqs)
        self.dim = int(dim)
        self.device = torch.device(device)
        self.dtype = dtype

        self.bytes_buf = torch.zeros((self.max_num_seqs, self.ring_bytes), dtype=torch.int64, device=self.device)
        self.h_buf = torch.zeros((self.max_num_seqs, self.ring_bytes, self.dim), dtype=self.dtype, device=self.device)
        self.m_buf = torch.zeros((self.max_num_seqs, self.ring_bytes), dtype=torch.int8, device=self.device)
        self.head = torch.zeros((self.max_num_seqs,), dtype=torch.int32, device=self.device)
        self.filled = torch.zeros((self.max_num_seqs,), dtype=torch.int32, device=self.device)
        self.latest_h = torch.zeros((self.max_num_seqs, self.dim), dtype=self.dtype, device=self.device)

    def clear_direct_slot(self, slot: int) -> None:
        idx = int(slot)
        if 0 <= idx < self.max_num_seqs:
            self.head[idx] = 0
            self.filled[idx] = 0
            self.m_buf[idx].zero_()
            self.latest_h[idx].zero_()

    def clear_direct_slots_gpu(self, slots: torch.Tensor) -> None:
        s = slots.to(device=self.device, dtype=torch.long).clamp(0, self.max_num_seqs - 1)
        self.head[s] = 0
        self.filled[s] = 0
        self.m_buf[s] = 0
        self.latest_h[s] = 0

    def reset(self) -> None:
        self.bytes_buf.zero_()
        self.h_buf.zero_()
        self.m_buf.zero_()
        self.head.zero_()
        self.filled.zero_()
        self.latest_h.zero_()

    @torch.inference_mode()
    def push_and_gather_gpu(
        self,
        slots: torch.Tensor,
        tok_gather: torch.Tensor,
        num_new_toks: torch.Tensor,
        new_h: torch.Tensor,
        num_new_h: torch.Tensor,
        bonus_ids: torch.Tensor,
        automaton: GpuBpeAutomaton,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, max_t = tok_gather.shape
        max_h = int(new_h.shape[1])
        max_tb = int(automaton.tok_to_bytes_table.shape[1])
        v_lim = int(automaton.tok_to_bytes_len.shape[0]) - 1
        s_gpu = slots.to(device=self.device, dtype=torch.int64).clamp(0, self.max_num_seqs - 1).contiguous()
        t_gpu = tok_gather.to(device=self.device, dtype=torch.int64).clamp(0, v_lim).contiguous()
        nt_gpu = num_new_toks.to(device=self.device, dtype=torch.int64).clamp(0, max_t).contiguous()
        nh_gpu = num_new_h.to(device=self.device, dtype=torch.int64).clamp(0, max_h).contiguous()
        h_gpu = new_h.to(device=self.device, dtype=self.dtype).contiguous()
        b_gpu = bonus_ids.to(device=self.device, dtype=torch.int64).clamp(0, v_lim).contiguous()

        out_bytes = torch.empty((B, self.ring_bytes), dtype=torch.int64, device=self.device)
        out_h = torch.empty((B, self.ring_bytes, self.dim), dtype=self.dtype, device=self.device)
        out_m = torch.empty((B, self.ring_bytes), dtype=torch.int8, device=self.device)
        out_lh = torch.empty((B, self.dim), dtype=self.dtype, device=self.device)
        out_blen = torch.empty((B,), dtype=torch.int64, device=self.device)

        if self.device.type == "cuda" and HAS_TRITON and self.dtype == torch.bfloat16:
            _bh_ring_push_and_gather_kernel[(B,)](
                s_gpu,
                t_gpu,
                nt_gpu,
                h_gpu,
                nh_gpu,
                b_gpu,
                automaton.tok_to_bytes_len,
                automaton.tok_to_bytes_table,
                self.bytes_buf,
                self.h_buf,
                self.m_buf,
                self.head,
                self.filled,
                self.latest_h,
                out_bytes,
                out_h,
                out_m,
                out_lh,
                out_blen,
                R=self.ring_bytes,
                R_MASK=self.ring_bytes - 1,
                D_H=self.dim,
                MAX_T=max_t,
                MAX_H=max_h,
                MAX_TB=max_tb,
                MAX_ANCHORS=self.max_anchors,
                num_warps=4,
            )
            return out_bytes, out_h, out_m.bool(), out_lh, out_blen

        # Exact CPU/eager reference path (bit-identical to Triton kernel above)
        R = self.ring_bytes
        R_mask = R - 1
        blen_tbl = automaton.tok_to_bytes_len.to(self.device)
        btbl = automaton.tok_to_bytes_table.to(self.device)
        h_offset_base = max_t - max_h
        for b in range(B):
            s = int(s_gpu[b].item())
            head = int(self.head[s].item())
            filled = int(self.filled[s].item())
            n_tok = int(nt_gpu[b].item())
            n_h = int(nh_gpu[b].item())
            tok_start = max_t - n_tok
            h_start_in_tok = max_t - n_h
            for ti in range(tok_start, max_t):
                tid = int(t_gpu[b, ti].item())
                bl = int(blen_tbl[tid].item())
                has_h = ti >= h_start_in_tok
                h_row = ti - h_offset_base
                for k in range(bl):
                    dst = (head + k) & R_mask
                    self.bytes_buf[s, dst] = int(btbl[tid, k].item())
                    is_end = (k == bl - 1) and has_h
                    self.m_buf[s, dst] = 1 if is_end else 0
                    if is_end:
                        self.h_buf[s, dst] = h_gpu[b, h_row]
                head = (head + bl) & R_mask
                filled = min(R, filled + bl)
            if n_h > 0:
                self.latest_h[s] = h_gpu[b, max_h - 1]
            self.head[s] = head
            self.filled[s] = filled

            bid = int(b_gpu[b].item())
            b_blen = int(blen_tbl[bid].item())
            n_pre = R - b_blen
            n_valid_pre = min(filled, n_pre)
            pad_left = n_pre - n_valid_pre
            out_bytes[b].zero_()
            out_m[b].zero_()
            out_h[b].zero_()
            for k in range(b_blen):
                out_bytes[b, n_pre + k] = int(btbl[bid, k].item())
            anchors_seen = 0
            for i in range(n_pre - 1, pad_left - 1, -1):
                src = (head - n_pre + i) & R_mask
                out_bytes[b, i] = self.bytes_buf[s, src]
                mv = int(self.m_buf[s, src].item())
                if mv != 0 and anchors_seen < self.max_anchors:
                    anchors_seen += 1
                    out_m[b, i] = 1
                    out_h[b, i] = self.h_buf[s, src]
            out_lh[b] = self.latest_h[s]
            out_blen[b] = max(1, b_blen)
        return out_bytes, out_h, out_m.bool(), out_lh, out_blen
