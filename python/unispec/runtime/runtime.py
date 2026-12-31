"""Zero-Weight, Model- & Engine-Agnostic `UniSpecRuntime` (4-Hook Contract).

Contract:
    runtime.mount(vocab_bytes, eos_token_ids, hidden_dim=None, tp_group=None, ...)
    runtime.observe(slot_ids, token_ids, accepted_mask=None, hidden=None,
                    target_topk_ids=None, target_topk_logprobs=None)
    runtime.propose(slot_ids, K=5) -> Tensor[B, K]  # int32 (-1 for abstained tail)
    runtime.on_finish(slot_ids) -> None

Key Invariants:
  - Zero access to target `embed_tokens` or `lm_head` weights.
  - `committed_state[max_slots, n_layers, d_u]` is strictly pure-token and ONLY mutated inside
    `observe()` (never in `propose()`), guaranteeing bit-exact state across Tier-1 early-exits,
    neural drafts, `B > 32` bypasses, and rejections.
  - Zero CPU-GPU synchronizations inside `observe()` and `propose()` (`sync_debug_mode="error"`).
  - Bucketed CUDA graphs (`B in {1, 2, 4, 8, 16, 32}`) with 0 recaptures across async weight swaps.
  - Rank-0 TP master (`0 MB` on ranks `1..TP-1`, `<1 KB` `int32[B, K]` broadcast).
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Sequence
import weakref

logger = logging.getLogger(__name__)

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_MAX_CG_POOL_ENTRIES: int = 64


if _HAS_TRITON:
    @triton.jit
    def _tier1_append_kernel(
        slot_ids_ptr,
        valid_slot_ptr,
        toks_ptr,
        hist_ptr,
        lens_ptr,
        toks_stride_b,
        MAX_SLOTS: tl.constexpr,
        W: tl.constexpr,
        T: tl.constexpr,
        BLOCK_W: tl.constexpr,
        HAS_VS: tl.constexpr,
    ):
        """1-kernel zero-clobber Tier-1 shift-and-append over [B, W] (skips invalid/padded rows)."""
        b = tl.program_id(0)
        if HAS_VS != 0:
            if tl.load(valid_slot_ptr + b) == 0:
                return
        sid = tl.load(slot_ids_ptr + b).to(tl.int64)
        if (sid < 0) | (sid >= MAX_SLOTS):
            return
        t_offs = tl.arange(0, 16)
        tm = t_offs < T
        tv = tl.load(toks_ptr + b * toks_stride_b + t_offs, mask=tm, other=-1)
        n_valid = tl.sum((tm & (tv >= 0)).to(tl.int32), axis=0)
        if n_valid == 0:
            return
        row_base = sid * W
        for off in range(0, W, BLOCK_W):
            pos = off + tl.arange(0, BLOCK_W)
            pm = pos < W
            src_pos = pos + n_valid
            in_old = pm & (src_pos < W)
            old_v = tl.load(hist_ptr + row_base + tl.minimum(src_pos, W - 1), mask=in_old, other=-1)
            new_idx = tl.maximum(tl.minimum(src_pos - W, T - 1), 0)
            new_v = tl.load(toks_ptr + b * toks_stride_b + new_idx, mask=pm & (~in_old), other=-1)
            tl.store(hist_ptr + row_base + pos, tl.where(in_old, old_v, new_v), mask=pm)
        cur_len = tl.load(lens_ptr + sid)
        tl.store(lens_ptr + sid, tl.minimum(cur_len + n_valid, W))

    @triton.jit
    def _tier1_propose_kernel(
        slot_ids_ptr,
        hist_ptr,
        out_drafts_ptr,
        out_mask_ptr,
        out_mask_u8_ptr,
        out_mlen_ptr,
        MAX_SLOTS: tl.constexpr,
        W: tl.constexpr,
        K: tl.constexpr,
        MAX_M: tl.constexpr,
        START_POS: tl.constexpr,
        SEARCH_END: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_K: tl.constexpr,
        WRITE_U8: tl.constexpr,
    ):
        """1-kernel fused 2..8-gram suffix match + horizon cap + draft gather + uint8 mask."""
        b = tl.program_id(0)
        sid = tl.load(slot_ids_ptr + b).to(tl.int64)
        k_offs = tl.arange(0, BLOCK_K)
        km = k_offs < K
        if (sid < 0) | (sid >= MAX_SLOTS):
            tl.store(out_drafts_ptr + b * K + k_offs, tl.full([BLOCK_K], -1, dtype=tl.int32), mask=km)
            tl.store(out_mask_ptr + b * K + k_offs, tl.zeros([BLOCK_K], dtype=tl.int8).to(out_mask_ptr.dtype.element_ty), mask=km)
            if WRITE_U8 != 0:
                tl.store(out_mask_u8_ptr + b * K + k_offs, tl.zeros([BLOCK_K], dtype=tl.uint8), mask=km)
            tl.store(out_mlen_ptr + b, tl.full([], 0, dtype=tl.int32))
            return

        row_base = sid * W
        t1 = tl.load(hist_ptr + row_base + (W - 1))
        t2 = tl.load(hist_ptr + row_base + (W - 2))
        if (t1 < 0) | (t2 < 0):
            tl.store(out_drafts_ptr + b * K + k_offs, tl.full([BLOCK_K], -1, dtype=tl.int32), mask=km)
            tl.store(out_mask_ptr + b * K + k_offs, tl.zeros([BLOCK_K], dtype=tl.int8).to(out_mask_ptr.dtype.element_ty), mask=km)
            if WRITE_U8 != 0:
                tl.store(out_mask_u8_ptr + b * K + k_offs, tl.zeros([BLOCK_K], dtype=tl.uint8), mask=km)
            tl.store(out_mlen_ptr + b, tl.full([], 0, dtype=tl.int32))
            return

        t3 = tl.load(hist_ptr + row_base + (W - 3)) if MAX_M >= 3 else -1
        t4 = tl.load(hist_ptr + row_base + (W - 4)) if MAX_M >= 4 else -1
        t5 = tl.load(hist_ptr + row_base + (W - 5)) if MAX_M >= 5 else -1
        t6 = tl.load(hist_ptr + row_base + (W - 6)) if MAX_M >= 6 else -1
        t7 = tl.load(hist_ptr + row_base + (W - 7)) if MAX_M >= 7 else -1
        t8 = tl.load(hist_ptr + row_base + (W - 8)) if MAX_M >= 8 else -1

        best_score = tl.full([], -1, dtype=tl.int32)
        for c0 in range(START_POS, SEARCH_END, BLOCK_W):
            pos = c0 + tl.arange(0, BLOCK_W)
            pm = pos < SEARCH_END
            h0 = tl.load(hist_ptr + row_base + pos, mask=pm, other=-2)
            h1 = tl.load(hist_ptr + row_base + (pos - 1), mask=pm, other=-2)
            cur_m = pm & (h0 == t1) & (h1 == t2)
            sc = tl.where(cur_m, pos + 200000, -1)
            if MAX_M >= 3:
                h_m = tl.load(hist_ptr + row_base + (pos - 2), mask=cur_m, other=-2)
                cur_m = cur_m & (t3 >= 0) & (h_m == t3)
                sc = tl.where(cur_m, pos + 300000, sc)
            if MAX_M >= 4:
                h_m = tl.load(hist_ptr + row_base + (pos - 3), mask=cur_m, other=-2)
                cur_m = cur_m & (t4 >= 0) & (h_m == t4)
                sc = tl.where(cur_m, pos + 400000, sc)
            if MAX_M >= 5:
                h_m = tl.load(hist_ptr + row_base + (pos - 4), mask=cur_m, other=-2)
                cur_m = cur_m & (t5 >= 0) & (h_m == t5)
                sc = tl.where(cur_m, pos + 500000, sc)
            if MAX_M >= 6:
                h_m = tl.load(hist_ptr + row_base + (pos - 5), mask=cur_m, other=-2)
                cur_m = cur_m & (t6 >= 0) & (h_m == t6)
                sc = tl.where(cur_m, pos + 600000, sc)
            if MAX_M >= 7:
                h_m = tl.load(hist_ptr + row_base + (pos - 6), mask=cur_m, other=-2)
                cur_m = cur_m & (t7 >= 0) & (h_m == t7)
                sc = tl.where(cur_m, pos + 700000, sc)
            if MAX_M >= 8:
                h_m = tl.load(hist_ptr + row_base + (pos - 7), mask=cur_m, other=-2)
                cur_m = cur_m & (t8 >= 0) & (h_m == t8)
                sc = tl.where(cur_m, pos + 800000, sc)
            best_score = tl.maximum(best_score, tl.max(sc, axis=0))

        has_hit = best_score >= 0
        best_mlen = tl.where(has_hit, best_score // 100000, 0)
        best_pos = tl.where(has_hit, best_score - best_mlen * 100000, 0)
        cap_k3 = K if K < 9 else 9
        cap_k2 = K if K < 2 else 2
        cap_k = tl.where(best_mlen >= 4, K, tl.where(best_mlen == 3, cap_k3, tl.where(best_mlen == 2, cap_k2, 0)))

        g_idx = tl.minimum(best_pos + 1 + k_offs, W - 1)
        d_val = tl.load(hist_ptr + row_base + g_idx, mask=km, other=-1)
        m_val = has_hit & ((k_offs + 1) <= cap_k) & (d_val >= 0)
        d_out = tl.where(m_val, d_val, -1)
        tl.store(out_drafts_ptr + b * K + k_offs, d_out, mask=km)
        tl.store(out_mask_ptr + b * K + k_offs, m_val.to(out_mask_ptr.dtype.element_ty), mask=km)
        if WRITE_U8 != 0:
            tl.store(out_mask_u8_ptr + b * K + k_offs, m_val.to(tl.uint8), mask=km)
        tl.store(out_mlen_ptr + b, best_mlen)

    @triton.jit
    def _observe_slot_update_kernel(
        slots_ptr,
        toks_ptr,
        z_buf_ptr,
        acc_ptr,
        h_in_ptr,
        h_rej_ptr,
        has_rej_ptr,
        cur_pos_ptr,
        slot_has_rej_ptr,
        slot_rej_h_ptr,
        comm_z_ptr,
        slot_alpha_ptr,
        slot_last_h_ptr,
        slot_has_h_ptr,
        out_valid_slot_ptr,
        out_toks_train_ptr,
        out_seq_valid_ptr,
        out_prev_h_ptr,
        MAX_SLOTS: tl.constexpr,
        T: tl.constexpr,
        D_U: tl.constexpr,
        BLOCK_DU: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        HAS_CUR_POS: tl.constexpr,
        HAS_REJ_BUF: tl.constexpr,
        HAS_REJ_IN: tl.constexpr,
        HAS_REJ_MASK: tl.constexpr,
        HAS_Z: tl.constexpr,
        HAS_SLOT_ALPHA: tl.constexpr,
        HAS_H: tl.constexpr,
        H_IS_SEQ: tl.constexpr,
        SAVE_PREV_H: tl.constexpr,
    ):
        """1-kernel per-slot state update + prev_h snapshot + seq_valid/toks_train (zero slot-0 clobber)."""
        b = tl.program_id(0)
        sid = tl.load(slots_ptr + b).to(tl.int64)
        valid = (sid >= 0) & (sid < MAX_SLOTS)
        tl.store(out_valid_slot_ptr + b, valid.to(out_valid_slot_ptr.dtype.element_ty))

        t_offs = tl.arange(0, 16)
        tm = t_offs < T
        tv = tl.load(toks_ptr + b * T + t_offs, mask=tm, other=-1)
        tok_ok = valid & tm & (tv >= 0)
        tl.store(out_toks_train_ptr + b * T + t_offs, tl.where(valid, tv, -1), mask=tm)
        tl.store(out_seq_valid_ptr + b * T + t_offs, tok_ok.to(out_seq_valid_ptr.dtype.element_ty), mask=tm)
        if not valid:
            return

        n_val = tl.sum(tok_ok.to(tl.int32), axis=0)
        if HAS_CUR_POS != 0:
            tl.store(cur_pos_ptr + sid, tl.load(cur_pos_ptr + sid) + n_val.to(tl.int64))

        if HAS_REJ_BUF != 0:
            if HAS_REJ_IN != 0:
                do_rej = tl.full([], 1, dtype=tl.int1) if HAS_REJ_MASK == 0 else (tl.load(has_rej_ptr + b) != 0)
                tl.store(slot_has_rej_ptr + sid, do_rej.to(slot_has_rej_ptr.dtype.element_ty))
                if do_rej:
                    for d0 in range(0, D_H, BLOCK_DH):
                        offs = d0 + tl.arange(0, BLOCK_DH)
                        dm = offs < D_H
                        rv = tl.load(h_rej_ptr + b * D_H + offs, mask=dm, other=0.0)
                        tl.store(slot_rej_h_ptr + sid * D_H + offs, rv.to(slot_rej_h_ptr.dtype.element_ty), mask=dm)
            else:
                tl.store(slot_has_rej_ptr + sid, tl.full([], 0, dtype=tl.int8).to(slot_has_rej_ptr.dtype.element_ty))

        if HAS_Z != 0:
            if n_val > 0:
                du_offs = tl.arange(0, BLOCK_DU)
                dum = du_offs < D_U
                zv = tl.load(z_buf_ptr + (b * T + (T - 1)) * D_U + du_offs, mask=dum, other=0.0)
                tl.store(comm_z_ptr + sid * D_U + du_offs, zv.to(comm_z_ptr.dtype.element_ty), mask=dum)

        if HAS_SLOT_ALPHA != 0:
            av = tl.load(acc_ptr + b)
            if av >= 0.0:
                cur_sa = tl.load(slot_alpha_ptr + sid)
                av_c = tl.maximum(tl.minimum(av, 1.0), 0.0)
                tl.store(slot_alpha_ptr + sid, cur_sa * 0.75 + av_c * 0.25)

        if (SAVE_PREV_H != 0) | (HAS_H != 0):
            last_idx = tl.max(tl.where(tok_ok, t_offs, 0), axis=0)
            if HAS_H != 0:
                tl.store(slot_has_h_ptr + sid, tl.full([], 1, dtype=tl.int8).to(slot_has_h_ptr.dtype.element_ty))
            h_src_base = (b * T + last_idx) * D_H if H_IS_SEQ != 0 else b * D_H
            for d0 in range(0, D_H, BLOCK_DH):
                offs = d0 + tl.arange(0, BLOCK_DH)
                dm = offs < D_H
                if SAVE_PREV_H != 0:
                    old_h = tl.load(slot_last_h_ptr + sid * D_H + offs, mask=dm, other=0.0)
                    tl.store(out_prev_h_ptr + b * D_H + offs, old_h, mask=dm)
                if HAS_H != 0:
                    new_h = tl.load(h_in_ptr + h_src_base + offs, mask=dm, other=0.0)
                    tl.store(slot_last_h_ptr + sid * D_H + offs, new_h.to(slot_last_h_ptr.dtype.element_ty), mask=dm)

    @triton.jit
    def _ctx_ring_push_and_far_kernel(
        slots_ptr,
        u_all_ptr,
        seq_valid_ptr,
        sal_ptr,
        ctx_ring_ptr,
        ctx_ptr_ptr,
        ctx_len_ptr,
        far_ring_ptr,
        far_len_ptr,
        far_sal_ptr,
        far_pos_ptr,
        cur_pos_ptr,
        u_stride_t,
        MAX_SLOTS: tl.constexpr,
        T_H: tl.constexpr,
        W_CTX: tl.constexpr,
        CTX_DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        DO_FAR: tl.constexpr,
        W_FAR: tl.constexpr,
        BLOCK_F: tl.constexpr,
        HAS_CUR_POS: tl.constexpr,
    ):
        """1-kernel vectorized near ctx_ring scatter + Two-Scale Salient-Far update (zero slot-0 clobber)."""
        b = tl.program_id(0)
        sid = tl.load(slots_ptr + b).to(tl.int64)
        if (sid < 0) | (sid >= MAX_SLOTS):
            return
        ptr = tl.load(ctx_ptr_ptr + sid).to(tl.int64)
        clen = tl.load(ctx_len_ptr + sid)
        w_mask = W_CTX - 1
        c_offs = tl.arange(0, BLOCK_C)
        cm = c_offs < CTX_DIM

        for t in tl.static_range(T_H):
            vt = tl.load(seq_valid_ptr + b * T_H + t) != 0
            if vt:
                uv = tl.load(u_all_ptr + (b * T_H + t) * u_stride_t + c_offs, mask=cm, other=0.0)
                tl.store(ctx_ring_ptr + (sid * W_CTX + ptr) * CTX_DIM + c_offs, uv.to(ctx_ring_ptr.dtype.element_ty), mask=cm)
                ptr = (ptr + 1) & w_mask
                clen = tl.minimum(clen + 1, W_CTX)
        tl.store(ctx_ptr_ptr + sid, ptr.to(tl.int32))
        tl.store(ctx_len_ptr + sid, clen)

        if DO_FAR != 0:
            best_sal = tl.full([], -1.0, dtype=tl.float32)
            best_t = tl.full([], 0, dtype=tl.int32)
            for t in tl.static_range(T_H):
                sv = tl.load(sal_ptr + b * T_H + t)
                better = sv > best_sal
                best_sal = tl.where(better, sv, best_sal)
                best_t = tl.where(better, t, best_t)
            if best_sal >= 0.0:
                cur_flen = tl.load(far_len_ptr + sid)
                f_offs = tl.arange(0, BLOCK_F)
                fm = f_offs < W_FAR
                cur_sals = tl.load(far_sal_ptr + sid * W_FAR + f_offs, mask=fm, other=1.0e30)
                min_sal = tl.min(cur_sals, axis=0)
                min_idx = tl.argmin(cur_sals, axis=0)
                not_full = cur_flen < W_FAR
                do_write = not_full | (best_sal > min_sal)
                if do_write:
                    w_idx = tl.where(not_full, cur_flen, min_idx).to(tl.int64)
                    w_idx = tl.maximum(tl.minimum(w_idx, W_FAR - 1), 0)
                    u_best = tl.load(u_all_ptr + (b * T_H + best_t) * u_stride_t + c_offs, mask=cm, other=0.0)
                    tl.store(
                        far_ring_ptr + (sid * W_FAR + w_idx) * CTX_DIM + c_offs,
                        u_best.to(far_ring_ptr.dtype.element_ty),
                        mask=cm,
                    )
                    tl.store(far_sal_ptr + sid * W_FAR + w_idx, best_sal)
                    if HAS_CUR_POS != 0:
                        tl.store(far_pos_ptr + sid * W_FAR + w_idx, tl.load(cur_pos_ptr + sid))
                    if not_full:
                        tl.store(far_len_ptr + sid, tl.minimum(cur_flen + 1, W_FAR))

    @triton.jit
    def _propose_circuit_breaker_kernel(
        out_in_ptr,
        slots_ptr,
        alpha_ema_ptr,
        propose_steps_ptr,
        out_ptr,
        alpha_min,
        probe_interval,
        probe_k,
        MAX_SLOTS: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-kernel rolling-acceptance circuit breaker + valid_slot mask (avoids out.clone() + 10 PyTorch ops)."""
        b = tl.program_id(0)
        sid = tl.load(slots_ptr + b).to(tl.int64)
        valid = (sid >= 0) & (sid < MAX_SLOTS)
        low_alpha = tl.load(alpha_ema_ptr) < alpha_min
        is_probe = (tl.load(propose_steps_ptr) % probe_interval) == 0
        k_offs = tl.arange(0, BLOCK_K)
        km = k_offs < K
        allow = valid & ((~low_alpha) | (is_probe & (k_offs < probe_k)))
        vals = tl.load(out_in_ptr + b * K + k_offs, mask=km, other=-1)
        tl.store(out_ptr + b * K + k_offs, tl.where(allow, vals, -1), mask=km)

    @triton.jit
    def _observe_global_scalars_kernel(
        acc_ptr,
        alpha_ema_ptr,
        alpha_cnt_ptr,
        obs_steps_ptr,
        B: tl.constexpr,
        BLOCK_B: tl.constexpr,
        HAS_CNT: tl.constexpr,
    ):
        """1-kernel global alpha_ema + alpha_ema_obs_count + observe_steps update (replaces 14 PyTorch ops)."""
        b = tl.arange(0, BLOCK_B)
        bm = b < B
        av = tl.load(acc_ptr + b, mask=bm, other=-1.0)
        valid = bm & (av >= 0.0)
        denom = tl.sum(valid.to(tl.float32), axis=0)
        has_any = denom > 0.0
        if has_any:
            acc_sum = tl.sum(tl.where(valid, av, 0.0), axis=0)
            acc_rate = acc_sum / denom
            cur_ema = tl.load(alpha_ema_ptr)
            tl.store(alpha_ema_ptr, cur_ema * 0.95 + acc_rate * 0.05)
            if HAS_CNT != 0:
                tl.store(alpha_cnt_ptr, tl.load(alpha_cnt_ptr) + 1)
        tl.store(obs_steps_ptr, tl.load(obs_steps_ptr) + 1)

from .async_trainer import AsyncAdapterTrainer, ReplayConfig
from .core_1d_s2 import (
    Core1DS2,
    Core1DS2Config,
    OpaqueContextBridge,
    dspruce_verify_tokens_lossless,
)
from .native_cuda import NativeCudaBatchEngine
from .supercharge import TenantIsolatedSuffixCache, allocate_knapsack_k, normalize_lora_id
from .vocab_bytes import VocabTable, build_vocab_table


LOOKUP_STEPS: tuple[int, ...] = (0, 16, 48, 112)


def _env_trusted_team_mode() -> bool:
    return os.environ.get("UNISPEC_TRUSTED_TEAM_MODE", "").strip().lower() in ("1", "true", "yes")


_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_EPHEMERAL_REQ_PREFIXES: tuple[str, ...] = (
    "chatcmpl-",
    "chatcmpl_",
    "cmpl-",
    "cmpl_",
    "vllm-",
    "req-",
    "request-",
)


def _is_ephemeral_request_id(tid: str) -> bool:
    """Return True for auto-generated per-request IDs (e.g. `chatcmpl-...`, UUIDs) with no real tenant/session."""
    s = tid.strip()
    if not s:
        return True
    sl = s.lower()
    if sl.startswith(_EPHEMERAL_REQ_PREFIXES):
        return True
    return bool(_UUID_RE.match(s))


def format_adapter_key(
    tenant_id: str | None,
    lora_id: Any | None = None,
    *,
    tenant_isolation_mode: str = "request_local",
    trusted_team_mode: bool = False,
) -> str | None:
    """Resolve canonical adapter-bank key for `(tenant_id, lora_id)` under current isolation policy.

    - `trusted_team_mode=True`: shares one online adapter across all sessions on the SAME `lora_id`
      (`team::lora=<id>`) while keeping different LoRAs strictly isolated (0 cross-LoRA contamination).
    - Default strict mode (`trusted_team_mode=False`, `tenant_isolation_mode='request_local'` or `'per_tenant'`):
      isolates both cross-tenant AND cross-LoRA states (`tenant=<tid>::lora=<lid>` or `<tid>` for base).
      When no real tenant/session ID is supplied (only an ephemeral `chatcmpl-...` / UUID request ID)
      under `request_local`, falls back cleanly to `lora=<lid>` (matching base-model sharing) instead
      of filling the 16-slot LRU with throwaway per-request entries.
    """
    lid = normalize_lora_id(lora_id)
    if trusted_team_mode:
        return f"team::lora={lid or 'base'}"
    iso = str(tenant_isolation_mode or "request_local").strip().lower()
    tid = str(tenant_id).strip() if (tenant_id is not None and str(tenant_id).strip()) else None
    if lid is not None:
        if iso == "shared" or tid is None or (iso == "request_local" and _is_ephemeral_request_id(tid)):
            return f"lora={lid}"
        return f"tenant={tid}::lora={lid}"
    if tid is not None and iso == "per_tenant":
        return tid
    return None


def extract_session_tenant_id(
    req_id: Any,
    *,
    session_id: Any | None = None,
    tenant_id: Any | None = None,
) -> str:
    """Derive a deterministic per-agent session/tenant key from vLLM metadata or `request_id` prefix.

    Supports explicit `tenant_id` / `session_id` attributes or structured request IDs such as
    `"agent-7:turn-42"`, `"tenant_A/req_9"`, `"sess_12#step5"`, or `"agent_3__turn_10"`.
    Plain unstructured request IDs stay request-local (`str(req_id)`) so distinct requests never leak.
    """
    if tenant_id is not None and str(tenant_id).strip():
        return str(tenant_id).strip()
    if session_id is not None and str(session_id).strip():
        return str(session_id).strip()
    s = str(req_id)
    for sep in ("::", "/", ":", "#", "__"):
        idx = s.find(sep)
        if idx > 0:
            return s[:idx]
    return s


class ParallelAgentZeroRegressionGuard:
    """O(1) `<50 us` fast-path `K=0` zero-regression guard for parallel long-context agent serving.

    Short-circuits before GPU tensor slicing / observe / propose whenever active batch `B`,
    compute-bound / long-context (128K+) / KV pressure, or rolling net speedup EWMA falls below
    `min_speedup` (`1.02x`). Supports:
      - Periodic low-cost probe re-entry (`probe_interval` steps) to detect workload recovery.
      - Instant same-session suffix-burst override (code diffs / JSON tool schemas) via bounded LRU hints.
    """

    def __init__(
        self,
        *,
        min_speedup: float = 1.02,
        probe_interval: int = 32,
        max_spec_batch: int = 32,
        long_ctx_threshold: int = 131_072,
        kv_pressure_threshold: float = 0.85,
        min_samples: int = 6,
        max_sessions: int = 512,
    ) -> None:
        self.min_speedup = float(min_speedup)
        self.probe_interval = max(1, int(probe_interval))
        self.max_spec_batch = max(1, int(max_spec_batch))
        self.long_ctx_threshold = max(1024, int(long_ctx_threshold))
        self.kv_pressure_threshold = float(kv_pressure_threshold)
        self.min_samples = max(1, int(min_samples))
        self.max_sessions = max(16, int(max_sessions))

        self.t_ar_ewma_ms: float = 0.0
        self.t_spec_ewma_ms: float = 0.0
        self.tau_ewma: float = 1.50
        self.rolling_speedup_ewma: float = 1.15
        self.ar_samples: int = 0
        self.spec_samples: int = 0

        self.in_bypass: bool = False
        self.bypass_steps: int = 0
        self._eff_probe_interval: int = self.probe_interval
        self.bypass_reason: str = "ok"
        self.total_bypasses: int = 0
        self.total_probes: int = 0
        self.total_suffix_overrides: int = 0
        self.kv_demotion_active: bool = False
        self.kv_demotion_k_cap: int = 2
        self.total_kv_demotion_throttles: int = 0
        self._session_suffix_burst: dict[str, int] = {}

    def set_kv_pressure(self, demoting: bool, *, k_cap: int | None = None) -> None:
        """Throttle burst depth `K` whenever `ManifoldKV` enters active burst demotion (`K4V4 -> K4V2/K2V2`)."""
        self.kv_demotion_active = bool(demoting)
        if k_cap is not None:
            self.kv_demotion_k_cap = max(0, int(k_cap))

    def effective_k_cap(self, k_steps: int) -> int:
        """Return effective draft depth `K` after applying active `ManifoldKV` burst-demotion throttle."""
        k = max(0, int(k_steps))
        if self.kv_demotion_active and k > self.kv_demotion_k_cap:
            self.total_kv_demotion_throttles += 1
            return int(self.kv_demotion_k_cap)
        return k

    def mark_suffix_burst(self, session_id: str, *, ttl_steps: int = 4) -> None:
        """Record an O(1) high-confidence same-session suffix-burst hint (code diff / JSON tool copy)."""
        sid = str(session_id)
        if sid in self._session_suffix_burst:
            del self._session_suffix_burst[sid]
        elif len(self._session_suffix_burst) >= self.max_sessions:
            oldest = next(iter(self._session_suffix_burst))
            del self._session_suffix_burst[oldest]
        self._session_suffix_burst[sid] = max(1, int(ttl_steps))

    def clear_session(self, session_id: str) -> None:
        self._session_suffix_burst.pop(str(session_id), None)

    def record_step(
        self,
        dt_ms: float,
        *,
        is_spec: bool,
        committed_tokens: int,
        batch_size: int,
        is_prefill: bool = False,
    ) -> None:
        if is_prefill or dt_ms <= 0.0 or batch_size <= 0:
            return
        ema = 0.20
        if is_spec:
            self.t_spec_ewma_ms = dt_ms if self.spec_samples == 0 else (1.0 - ema) * self.t_spec_ewma_ms + ema * dt_ms
            self.spec_samples += 1
            tau_obs = float(max(1, committed_tokens)) / float(max(1, batch_size))
            self.tau_ewma = tau_obs if self.spec_samples == 1 else (1.0 - ema) * self.tau_ewma + ema * tau_obs
            if self.ar_samples >= 1 and self.t_ar_ewma_ms > 0.0:
                obs_spd = (tau_obs * self.t_ar_ewma_ms) / max(1e-3, dt_ms)
                self.rolling_speedup_ewma = (
                    obs_spd
                    if self.spec_samples == 1
                    else (1.0 - ema) * self.rolling_speedup_ewma + ema * obs_spd
                )
        else:
            self.t_ar_ewma_ms = dt_ms if self.ar_samples == 0 else (1.0 - ema) * self.t_ar_ewma_ms + ema * dt_ms
            self.ar_samples += 1
            if self.spec_samples >= 1 and self.t_spec_ewma_ms > 0.0:
                obs_spd = (self.tau_ewma * self.t_ar_ewma_ms) / max(1e-3, self.t_spec_ewma_ms)
                self.rolling_speedup_ewma = (1.0 - ema) * self.rolling_speedup_ewma + ema * obs_spd

    def should_bypass_fast(
        self,
        batch_size: int,
        k_steps: int,
        *,
        n_prefill_chunk: int = 0,
        kv_cache_usage: float | None = None,
        max_ctx_len: int = 0,
        pad_slack: int = 0,
        m_budget: int = 256,
        session_ids: Sequence[str] | None = None,
        has_suffix_burst: bool = False,
    ) -> tuple[bool, bool, str]:
        """O(1) `<50 us` fast-path bypass check -> `(bypass_k0, is_probe, reason)`."""
        B = int(batch_size)
        K = int(k_steps)
        if B <= 0 or K <= 0:
            self.in_bypass = True
            self.bypass_reason = "k_zero"
            return True, False, "k_zero"

        # Hard KV OOM safety never overridden
        if kv_cache_usage is not None and float(kv_cache_usage) >= 0.95:
            self.in_bypass = True
            self.bypass_steps += 1
            self.total_bypasses += 1
            self.bypass_reason = "kv_oom_hard"
            return True, False, "kv_oom_hard"

        # Instant same-session suffix-burst override (copying code diffs / JSON tool schemas):
        # At high concurrency (B >= max_spec_batch), require either explicit batch-level `has_suffix_burst`
        # or >= 25% of active agents bursting so 1 agent never forces 31 saturated agents into a p99 ITL spike!
        burst_hit = bool(has_suffix_burst)
        if not burst_hit and session_ids is not None and self._session_suffix_burst:
            n_hit = 0
            hit_sids: list[str] = []
            for sid in session_ids:
                rem = self._session_suffix_burst.get(sid)
                if rem is not None and rem > 0:
                    n_hit += 1
                    hit_sids.append(sid)
            min_need = 1 if B < self.max_spec_batch else max(1, B // 4)
            if n_hit >= min_need:
                burst_hit = True
            for sid in hit_sids:
                rem = self._session_suffix_burst.get(sid, 0)
                if rem <= 1:
                    self._session_suffix_burst.pop(sid, None)
                else:
                    self._session_suffix_burst[sid] = rem - 1

        calibrated = self.ar_samples >= 2 and self.spec_samples >= self.min_samples
        reason = ""
        if kv_cache_usage is not None and float(kv_cache_usage) >= self.kv_pressure_threshold:
            reason = "kv_pressure"
        elif n_prefill_chunk > 0 and (B + int(n_prefill_chunk)) >= int(m_budget):
            reason = "prefill_saturation"
        elif max_ctx_len >= self.long_ctx_threshold and B >= 16 and (not calibrated or self.rolling_speedup_ewma < 1.15):
            reason = "long_ctx_pressure"
        elif B >= self.max_spec_batch and int(pad_slack) < B * K:
            if (not calibrated) or (self.rolling_speedup_ewma < self.min_speedup) or (B > self.max_spec_batch):
                reason = "high_batch_saturation"
        elif calibrated and self.rolling_speedup_ewma < self.min_speedup:
            reason = "speedup_ewma_below_floor"

        if not reason:
            self.in_bypass = False
            self.bypass_steps = 0
            self._eff_probe_interval = self.probe_interval
            self.bypass_reason = "ok"
            return False, False, "ok"

        if burst_hit:
            self.in_bypass = False
            self.bypass_steps = 0
            self._eff_probe_interval = self.probe_interval
            self.total_suffix_overrides += 1
            self.bypass_reason = f"suffix_burst_override:{reason}"
            return False, False, self.bypass_reason

        self.in_bypass = True
        self.bypass_steps += 1
        self.bypass_reason = reason
        if (self.bypass_steps % self._eff_probe_interval) == 0 and (
            kv_cache_usage is None or float(kv_cache_usage) < 0.92
        ):
            self.total_probes += 1
            return False, True, f"probe:{reason}"
        self.total_bypasses += 1
        return True, False, reason

    def reset(self) -> None:
        self.t_ar_ewma_ms = 0.0
        self.t_spec_ewma_ms = 0.0
        self.tau_ewma = 1.50
        self.rolling_speedup_ewma = 1.15
        self.ar_samples = 0
        self.spec_samples = 0
        self.in_bypass = False
        self.bypass_steps = 0
        self._eff_probe_interval = self.probe_interval
        self.bypass_reason = "ok"
        self._session_suffix_burst.clear()


@dataclass
class RuntimeConfig:
    core: Core1DS2Config = field(default_factory=Core1DS2Config)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    max_slots: int = 256
    history_window: int = 4096
    prompt_s2_warmup_tokens: int = 512
    prompt_s2_warmup_max: int = 1024
    max_draft_batch: int = 128
    graph_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    enable_tier1: bool = True
    tier1_max_ngram: int = 8
    # Multi-layer opaque taps & wider OpaqueContextBridge window (power-of-2, e.g. 32..512)
    num_taps: int = 1
    ctx_window: int | None = None
    # P0 Multi-tenant isolation (`arXiv:2612.26615`): "request_local" (default, zero cross-tenant leakage) | "per_tenant" | "shared"
    tenant_isolation_mode: str = "request_local"
    # Opt-in (`UNISPEC_TRUSTED_TEAM_MODE=1`): share online adaptation across same-LoRA sessions on a trusted local server
    # while preserving strict per-`lora_id` isolation (zero cross-LoRA contamination). Default OFF.
    trusted_team_mode: bool = field(default_factory=_env_trusted_team_mode)
    # LRU-bounded per-`lora_id` / `(tenant_id, lora_id)` online adapter bank capacity (concurrent LoRAs never freeze!)
    max_lora_adapters: int = 16
    enable_poisoning_watchdog: bool = True
    # P1 Core1DS2-Next upgrades
    profile: str = "default"
    enable_prefill_ridge_warmstart: bool = True
    enable_parallel_readout: bool = False
    enable_two_scale_ctx: bool = True
    enable_dash_carry: bool = True
    enable_dspruce_shortlist: bool = False
    enable_draft_bridge_chain: bool = False
    enable_caltree_lr: bool = False
    # P1 Hard Zero-Regression Parallel-Agent Guard (`profile="agent-parallel"` / `UNISPEC_PROFILE=agent-parallel`)
    enable_parallel_agent_guard: bool = False
    enforce_sm_speculate_gate: bool = False
    fast_bypass_min_speedup: float = 1.02
    fast_bypass_probe_interval: int = 32
    fast_bypass_max_batch: int = 32
    fast_bypass_long_ctx_threshold: int = 131_072
    # P1 MoE-footprint & CUDA-graph-padding-aware controller (`2612.32635`, `2612.31105`, `2612.00081`)
    moe_num_experts: int = 0
    moe_top_k: int = 0
    cudagraph_capture_sizes: tuple[int, ...] | None = None
    enable_speculate_or_learn: bool = True
    sm_itl_budget_ms: float = 25.0
    sm_max_train_batch: int = 16
    # Loopy-style dynamic copy-lookup ramp ([0, 16, 48, 112]) + post-neural suffix chaining
    enable_dynamic_copy_ramp: bool = False
    lookup_steps: tuple[int, ...] = LOOKUP_STEPS
    copy_lookup_max: int = 112
    copy_lookup_min_match: int = 3
    copy_lookup_strong_match: int = 12
    copy_lookup_strong_level: int = 3
    copy_lookup_ramp: int = 2
    copy_lookup_max_match: int = 32
    # Calibrated per-T verify-cost dynamic K selector
    enable_verify_cost_k: bool = False
    verify_cost_max_t: int = 16
    draft_cost_ms: float = 0.45
    verify_conf_pow: float = 1.60
    # Target architecture & vLLM CUDA-graph awareness (Speculators v0.10.0 #1292/#1326/#1365)
    is_recurrent_target: bool = False
    max_cudagraph_capture_size: int | None = None
    # Optional LiLiCorr candidate-lattice reranker head (Speculators v0.10.0 #1391)
    enable_lattice_reranker: bool = False
    lattice_candidate_topk: int = 4
    # None = auto (enabled on CPU/MPS/XPU or eager CUDA; disabled on CUDA-graph steady-state to preserve 0 host syncs)
    enable_lazy_neural_flush: bool | None = None
    enable_cuda_graphs: bool = True
    eager_capture_on_mount: bool = False
    eager_capture_k: int = 5
    eager_capture_k_values: tuple[int, ...] | None = None
    enable_online_training: bool = True
    adapter_cache_dir: str | None = None
    adapter_save_every_swaps: int = 20
    alpha_min: float = 0.05
    probe_interval: int = 32
    probe_k: int = 2
    enable_knapsack: bool = False
    m_budget: int = 256
    knapsack_min_marginal_gain: float = 0.15
    moe_spare_ratio: float = 0.55
    use_native_cuda_batch: bool = True
    enable_roofline_guard: bool = False
    roofline_margin: float = 1.03
    roofline_min_samples: int = 8
    roofline_probe_interval: int = 32
    roofline_min_ema_count: int = 64
    roofline_buckets: tuple[int, ...] = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
    dtype: torch.dtype = torch.bfloat16
    device: str = "cuda"

    @classmethod
    def for_profile(cls, profile: str = "agent-parallel", **overrides: Any) -> "RuntimeConfig":
        """Build a production `RuntimeConfig` for a named serving profile (e.g. `'agent-parallel'`)."""
        p = str(profile or os.environ.get("UNISPEC_PROFILE", "default") or "default").strip().lower()
        core_ov = overrides.pop("core", None)
        replay_ov = overrides.pop("replay", None)
        if p == "agent-parallel":
            core_cfg = core_ov if isinstance(core_ov, Core1DS2Config) else Core1DS2Config(
                hot_vocab_size=2048,
                enable_parallel_head=True,
                far_ctx_window=64,
            )
            replay_cfg = replay_ov if isinstance(replay_ov, ReplayConfig) else ReplayConfig(
                buf_h_mode="bf16",
                max_train_batch=16,
            )
            base: dict[str, Any] = {
                "core": core_cfg,
                "replay": replay_cfg,
                "profile": "agent-parallel",
                "ctx_window": 64,
                "tenant_isolation_mode": "per_tenant",
                "enable_poisoning_watchdog": True,
                "enable_prefill_ridge_warmstart": True,
                "enable_parallel_readout": True,
                "enable_two_scale_ctx": True,
                "enable_dash_carry": True,
                "enable_dspruce_shortlist": True,
                "enable_draft_bridge_chain": True,
                "enable_speculate_or_learn": True,
                "enforce_sm_speculate_gate": True,
                "enable_verify_cost_k": True,
                "enable_knapsack": True,
                "enable_roofline_guard": True,
                "roofline_margin": 1.02,
                "enable_parallel_agent_guard": True,
                "fast_bypass_min_speedup": 1.02,
                "fast_bypass_probe_interval": 32,
                "fast_bypass_max_batch": 32,
            }
            base.update(overrides)
            return cls(**base)
        kwargs: dict[str, Any] = {"profile": p}
        if core_ov is not None:
            kwargs["core"] = core_ov
        if replay_ov is not None:
            kwargs["replay"] = replay_ov
        kwargs.update(overrides)
        return cls(**kwargs)


def moe_expected_active_experts(
    total_tokens: int,
    *,
    num_experts: int,
    top_k: int,
) -> float:
    """Coupon-collector expected distinct active MoE experts (`arXiv:2612.32635`).

    `E_active(T) = N * (1 - (1 - top_k / N)^T)`. Captures the non-linear verify cost jump on MoEs
    when verifying `B * (1 + K)` tokens instead of `B` AR tokens.
    """
    n_exp = int(num_experts)
    tk = int(top_k)
    if n_exp <= 0 or tk <= 0 or total_tokens <= 0:
        return 1.0
    p_miss = max(0.0, 1.0 - min(1.0, float(tk) / float(n_exp)))
    return float(n_exp) * (1.0 - (p_miss ** float(total_tokens)))


def cudagraph_padding_slack(
    active_tokens: int,
    capture_sizes: Sequence[int] | None,
) -> int:
    """Unused fixed-shape CUDA-graph padding slots (`arXiv:2612.31105`) reusable at zero marginal cost."""
    if not capture_sizes or active_tokens <= 0:
        return 0
    for sz in sorted(int(s) for s in capture_sizes if int(s) > 0):
        if sz >= int(active_tokens):
            return int(sz) - int(active_tokens)
    return 0


class CalTreeLRCalibrator:
    """29-parameter zero-shot logistic suffix-match probability calibrator (`arXiv:2612.31111`).

    Replaces heuristic Tier-1 `mlen` ladders with calibrated per-position survival probabilities
    `P(accept_k | mlen, recency, depth, history_len)` using 29 compact logistic weights.
    """

    NUM_PARAMS: int = 29

    def __init__(self, weights: Sequence[float] | None = None) -> None:
        if weights is not None and len(weights) == self.NUM_PARAMS:
            self.weights = [float(w) for w in weights]
        else:
            # 29-param calibrated prior: bias + 8 mlen buckets + 8 depth decays + 4 recency bins +
            # 4 context-length bins + 4 interaction terms (transfers zero-shot across targets)
            self.weights = [
                -1.35,  # [0] bias
                -0.80, 0.35, 1.15, 1.85, 2.35, 2.75, 3.05, 3.30,  # [1..8] mlen 1..8
                0.00, -0.22, -0.45, -0.70, -0.95, -1.20, -1.45, -1.70,  # [9..16] horizon depth 0..7
                0.55, 0.25, 0.00, -0.20,  # [17..20] recency quartile
                -0.15, 0.05, 0.15, 0.20,  # [21..24] history length bin
                0.30, -0.25, 0.15, -0.10,  # [25..28] interactions (mlen*recency, depth/mlen, exact>=4, exact>=6)
            ]

    def _features(self, mlen: int, depth: int, recency_frac: float, hist_len: int) -> list[float]:
        f = [0.0] * self.NUM_PARAMS
        f[0] = 1.0
        if mlen >= 1:
            f[min(8, max(1, int(mlen)))] = 1.0
        f[9 + min(7, max(0, int(depth)))] = 1.0
        r_bin = min(3, max(0, int(float(recency_frac) * 4.0)))
        f[17 + r_bin] = 1.0
        h_bin = 0 if hist_len < 64 else (1 if hist_len < 512 else (2 if hist_len < 2048 else 3))
        f[21 + h_bin] = 1.0
        f[25] = min(1.0, float(mlen) / 8.0) * (1.0 - min(1.0, max(0.0, float(recency_frac))))
        f[26] = float(depth) / float(max(1, mlen))
        f[27] = 1.0 if mlen >= 4 else 0.0
        f[28] = 1.0 if mlen >= 6 else 0.0
        return f

    def predict_prob(self, mlen: int, depth: int = 0, *, recency_frac: float = 0.0, hist_len: int = 512) -> float:
        if mlen <= 0:
            return 0.0
        feats = self._features(mlen, depth, recency_frac, hist_len)
        logit = sum(w * x for w, x in zip(self.weights, feats))
        logit = max(-20.0, min(20.0, logit))
        import math as _m
        return 1.0 / (1.0 + _m.exp(-logit))

    def select_horizon_k(
        self,
        mlen: int,
        *,
        max_k: int,
        min_cum_prob: float = 0.25,
        recency_frac: float = 0.0,
        hist_len: int = 512,
    ) -> int:
        if mlen <= 0 or max_k <= 0:
            return 0
        cum = 1.0
        k_sel = 0
        for d in range(int(max_k)):
            p = self.predict_prob(mlen, d, recency_frac=recency_frac, hist_len=hist_len)
            cum *= p
            if cum < float(min_cum_prob):
                break
            k_sel += 1
        return k_sel

    def update_online(
        self,
        mlen: int,
        depth: int,
        accepted: bool,
        *,
        recency_frac: float = 0.0,
        hist_len: int = 512,
        lr: float = 0.05,
    ) -> None:
        if mlen <= 0:
            return
        feats = self._features(mlen, depth, recency_frac, hist_len)
        p = self.predict_prob(mlen, depth, recency_frac=recency_frac, hist_len=hist_len)
        err = p - (1.0 if accepted else 0.0)
        for i in range(self.NUM_PARAMS):
            if feats[i] != 0.0:
                self.weights[i] -= float(lr) * err * feats[i]


@dataclass(frozen=True)
class FrozenTreeTopology:
    """Static CUDA-graphable draft tree topology (`arXiv:2612.18604` Throughput Oracle portfolio)."""

    name: str
    chain_len: int
    fork_len: int
    parent_idx: tuple[int, ...]

    @property
    def num_nodes(self) -> int:
        return len(self.parent_idx)


class FrozenTreePortfolio:
    """Hardware-calibrated 4-topology frozen portfolio retaining >91-99% of Oracle throughput (100% graphable)."""

    DEFAULT_PORTFOLIO: tuple[FrozenTreeTopology, ...] = (
        FrozenTreeTopology("chain_k2", chain_len=2, fork_len=0, parent_idx=(-1, 0)),
        FrozenTreeTopology("chain_k4", chain_len=4, fork_len=0, parent_idx=(-1, 0, 1, 2)),
        FrozenTreeTopology("micro_4_2", chain_len=4, fork_len=2, parent_idx=(-1, 0, 1, 2, -1, 4)),
        FrozenTreeTopology("wide_3_2_1", chain_len=3, fork_len=3, parent_idx=(-1, 0, 1, -1, 3, -1)),
    )

    def __init__(self, topologies: Sequence[FrozenTreeTopology] | None = None) -> None:
        self.topologies = tuple(topologies) if topologies else self.DEFAULT_PORTFOLIO

    def select(
        self,
        *,
        batch_size: int,
        alpha_ema: float,
        frontier_entropy: float = 1.0,
    ) -> FrozenTreeTopology:
        """Deterministic O(1) topology selection from the frozen hardware-calibrated portfolio."""
        if int(batch_size) >= 16 or float(alpha_ema) < 0.30:
            return self.topologies[0]  # chain_k2 under high batch or low acceptance
        if float(alpha_ema) >= 0.72 and float(frontier_entropy) < 0.9:
            return self.topologies[1]  # confident chain_k4
        if float(frontier_entropy) >= 1.8 and int(batch_size) <= 4 and len(self.topologies) >= 4:
            return self.topologies[3]  # wide_3_2_1 when uncertain at low batch
        return self.topologies[min(2, len(self.topologies) - 1)]  # micro_4_2 default


class SpeculateOrLearnController:
    """Workload-aware SM & concurrency controller (`arXiv:2612.00081`, `2612.32635`, `2612.31105`).

    Decides per step:
      1. Whether online `AsyncAdapterTrainer` should pause to protect decode ITL / TTFT.
      2. Whether speculation should abstain (`K = 0`) on fast/small targets, high-batch compute walls,
         or MoE expert-footprint saturation unless free CUDA-graph padding slots cover the verify cost.
    """

    def __init__(
        self,
        *,
        itl_budget_ms: float = 25.0,
        max_train_batch: int = 16,
        moe_num_experts: int = 0,
        moe_top_k: int = 0,
        cudagraph_capture_sizes: Sequence[int] | None = None,
        min_expected_speedup: float = 1.02,
    ) -> None:
        self.itl_budget_ms = float(itl_budget_ms)
        self.max_train_batch = int(max_train_batch)
        self.moe_num_experts = int(moe_num_experts)
        self.moe_top_k = int(moe_top_k)
        self.cudagraph_capture_sizes = tuple(int(s) for s in cudagraph_capture_sizes) if cudagraph_capture_sizes else None
        self.min_expected_speedup = float(min_expected_speedup)

    def decide(
        self,
        *,
        batch_size: int,
        k_spec: int,
        alpha_ema: float,
        t_ar_ms: float,
        draft_cost_ms: float = 0.45,
        step_itl_ms: float = 0.0,
        n_prefill_chunk: int = 0,
        m_budget: int = 256,
    ) -> tuple[bool, bool]:
        """Return `(allow_speculate, allow_train)`."""
        B = max(1, int(batch_size))
        K = max(0, int(k_spec))
        # 1. SM training gate: pause background backprop under high occupancy, prefill bursts, or ITL pressure
        allow_train = (
            B <= self.max_train_batch
            and int(n_prefill_chunk) <= 0
            and (step_itl_ms <= 0.0 or step_itl_ms <= 0.85 * self.itl_budget_ms)
        )
        if K == 0:
            return False, allow_train

        # 2. Free CUDA-graph padding slack reuse (`2612.31105`)
        total_no_spec = B + max(0, int(n_prefill_chunk))
        pad_slack = cudagraph_padding_slack(total_no_spec, self.cudagraph_capture_sizes)
        needed_extra = B * K
        fits_in_padding = pad_slack >= needed_extra

        # 3. Compute expected accepted tokens E[tau] = 1 + sum_{j=1..K} alpha^j
        a = max(0.0, min(0.99, float(alpha_ema)))
        exp_tau = 1.0 + sum(a ** j for j in range(1, K + 1))

        # 4. Estimate verify time inflation from MoE distinct-expert activation + batch saturation
        t_ar = max(0.1, float(t_ar_ms))
        if fits_in_padding:
            verify_ratio = 1.0
        else:
            if self.moe_num_experts > 0 and self.moe_top_k > 0:
                e_ar = moe_expected_active_experts(total_no_spec, num_experts=self.moe_num_experts, top_k=self.moe_top_k)
                e_sp = moe_expected_active_experts(total_no_spec + needed_extra, num_experts=self.moe_num_experts, top_k=self.moe_top_k)
                # Amdahl MoE routed-expert fraction (~0.50 of step time; remainder is attn/shared/launch)
                moe_mult = 0.50 + 0.50 * max(1.0, e_sp / max(1e-3, e_ar))
            else:
                moe_mult = 1.0
            # Exact roofline compute saturation: max(T_spec, ridge) / max(T_ar, ridge)
            # Below ridge: 1.0 (memory-BW bound); above ridge: linear in (1+K) -> automatic abstention!
            ridge_toks = max(32.0, 0.25 * float(max(1, m_budget)))
            compute_mult = max(float(total_no_spec + needed_extra), ridge_toks) / max(float(total_no_spec), ridge_toks)
            verify_ratio = max(1.0, moe_mult, compute_mult)

        t_spec = float(draft_cost_ms) + t_ar * verify_ratio
        expected_speedup = (exp_tau * t_ar) / max(1e-3, t_spec)
        allow_speculate = expected_speedup >= self.min_expected_speedup
        return allow_speculate, allow_train


class VerifyCostCalibrator:
    """Online per-verify-size `t_verify(T)` EMA + MoE-footprint & CUDA-graph-padding-aware dynamic `K` selector.

    Incorporates Speculators v0.10.0 (#1292, #1326, #1365) plus Dec-2026 systems results:
      - Excludes mixed-prefill steps (`is_prefill=True`) and steps exceeding `max_cudagraph_capture_size`.
      - Seeds a steeper per-token slope for hybrid recurrent targets (GDN/ShortConv/Mamba).
      - Models MoE distinct-expert activation footprint (`arXiv:2612.32635`) and free CUDA-graph padding
        slot reuse (`arXiv:2612.31105`) so high-batch/fast/saturated regimes cleanly abstain (`K = 0`).
    """

    def __init__(
        self,
        max_t: int = 16,
        base_ms: float = 3.0,
        per_tok_slope: float | None = None,
        *,
        is_recurrent_target: bool = False,
        max_cudagraph_capture_size: int | None = None,
        moe_num_experts: int = 0,
        moe_top_k: int = 0,
        cudagraph_capture_sizes: Sequence[int] | None = None,
    ) -> None:
        self.max_t = max(2, int(max_t))
        self.is_recurrent_target = bool(is_recurrent_target)
        self.max_cudagraph_capture_size = int(max_cudagraph_capture_size) if max_cudagraph_capture_size else None
        self.moe_num_experts = int(moe_num_experts)
        self.moe_top_k = int(moe_top_k)
        self.cudagraph_capture_sizes = tuple(int(s) for s in cudagraph_capture_sizes) if cudagraph_capture_sizes else None
        slope = float(per_tok_slope) if per_tok_slope is not None else (0.14 if self.is_recurrent_target else 0.06)
        self.costs_ms: list[float] = [
            float(base_ms) * (1.0 + slope * max(0, t - 1))
            for t in range(self.max_t + 1)
        ]
        self.counts: list[int] = [0] * (self.max_t + 1)
        self.skipped_prefill_steps: int = 0
        self.skipped_eager_overflow_steps: int = 0

    def record(
        self,
        verify_tokens: int,
        elapsed_ms: float,
        *,
        is_prefill: bool = False,
        total_tokens: int | None = None,
    ) -> None:
        if is_prefill:
            self.skipped_prefill_steps += 1
            return
        if (
            self.max_cudagraph_capture_size is not None
            and total_tokens is not None
            and int(total_tokens) > self.max_cudagraph_capture_size
        ):
            self.skipped_eager_overflow_steps += 1
            return
        t = int(verify_tokens)
        if t < 1 or t > self.max_t or not (0.01 <= float(elapsed_ms) <= 5000.0):
            return
        if self.counts[t] == 0:
            self.costs_ms[t] = float(elapsed_ms)
        else:
            self.costs_ms[t] = 0.85 * self.costs_ms[t] + 0.15 * float(elapsed_ms)
        self.counts[t] += 1

    def select_optimal_k(
        self,
        confs: Sequence[float] | torch.Tensor,
        *,
        max_k: int,
        draft_cost_ms: float = 0.45,
        conf_pow: float = 1.60,
        frontier_entropy: float | None = None,
        batch_size: int = 1,
        m_budget: int = 256,
    ) -> int:
        """Choose `k in 0..max_k` maximizing `E[emitted_tokens(k)] / (draft_cost_ms + t_verify(B, k))`.

        Abstains (`k = 0`) when baseline AR (`1 / t_verify(B, 0)`) beats all speculative `k >= 1`
        (e.g. fast small targets where `draft_cost_ms` dominates, high-batch saturation, or MoE
        expert-footprint explosion).
        """
        vals = confs.detach().float().cpu().tolist() if isinstance(confs, torch.Tensor) else [float(x) for x in confs]
        B = max(1, int(batch_size))
        eff_max_k = max(0, int(max_k))
        if self.max_cudagraph_capture_size is not None and B > 0:
            # Stay inside captured CUDA-graph region when batch*(k+1) would otherwise overflow into eager (#1365)
            cap_k = max(0, (self.max_cudagraph_capture_size // B) - 1)
            eff_max_k = min(eff_max_k, cap_k)
        avail = min(len(vals), eff_max_k)
        if avail <= 0:
            return 0
        eff_pow = float(conf_pow)
        if frontier_entropy is not None and frontier_entropy >= 0.0:
            eff_pow = max(0.85, min(2.60, eff_pow + 0.25 * (float(frontier_entropy) - 1.0)))
        t1 = max(1e-3, self.costs_ms[1])
        # AR baseline pays ZERO draft_cost_ms! (Fixes fast-model LFM3-1.7B over-speculation bug!)
        best_k = 0
        best_rate = 1.0 / t1
        pad_slack = cudagraph_padding_slack(B, self.cudagraph_capture_sizes)
        e_ar = moe_expected_active_experts(B, num_experts=self.moe_num_experts, top_k=self.moe_top_k)

        exp_toks = 1.0
        cum_p = 1.0
        for idx in range(avail):
            k_cand = idx + 1
            p = max(0.0, min(1.0, float(vals[idx]))) ** eff_pow
            cum_p *= p
            exp_toks += cum_p
            t_idx = min(idx + 2, self.max_t)
            base_v = max(1e-3, self.costs_ms[t_idx])
            if pad_slack >= B * k_cand:
                # Reusing unused fixed-shape CUDA graph padding slots has ~zero marginal verify cost!
                eff_v = t1
            else:
                moe_mult = 1.0
                if self.moe_num_experts > 0 and self.moe_top_k > 0:
                    e_sp = moe_expected_active_experts(
                        B * (1 + k_cand), num_experts=self.moe_num_experts, top_k=self.moe_top_k
                    )
                    moe_mult = 0.50 + 0.50 * max(1.0, e_sp / max(1e-3, e_ar))
                ridge_toks = max(32.0, 0.25 * float(max(1, m_budget)))
                compute_mult = max(float(B * (1 + k_cand)), ridge_toks) / max(float(B), ridge_toks)
                eff_v = max(base_v, t1 * max(moe_mult, compute_mult))
            rate = exp_toks / (max(0.0, float(draft_cost_ms)) + eff_v)
            if rate > best_rate:
                best_rate = rate
                best_k = k_cand
        return best_k


def compute_frontier_entropy_and_margin(
    topk_logprobs: torch.Tensor,  # [B, K_top] or [B, T, K_top]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-GPU exact verifier entropy `H_t` and top-2 margin `lp_0 - lp_1` (zero host sync, NaN-safe)."""
    lp = topk_logprobs.detach().float()
    if lp.ndim == 3:
        lp = lp[:, -1, :]
    elif lp.ndim == 1:
        lp = lp.unsqueeze(0)
    # Guard against NaN/+Inf/-Inf rows
    finite = torch.isfinite(lp)
    any_finite = finite.any(dim=-1)
    safe_lp = torch.where(finite, lp.clamp(-40.0, 40.0), torch.full_like(lp, -40.0))
    probs = F.softmax(safe_lp, dim=-1)
    probs = torch.where(finite, probs, torch.zeros_like(probs))
    psum = probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    probs = probs / psum
    ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1)
    ent = torch.where(any_finite, ent, torch.full_like(ent, -1.0))
    if safe_lp.shape[-1] >= 2:
        top2, _ = torch.topk(torch.where(finite, safe_lp, torch.full_like(safe_lp, -1e9)), k=2, dim=-1)
        has_two = finite.sum(dim=-1) >= 2
        margin = torch.where(has_two, (top2[:, 0] - top2[:, 1]).clamp(min=0.0), torch.full_like(ent, -1.0))
    else:
        margin = torch.full_like(ent, -1.0)
    return ent, margin


class _RooflineBucket:
    __slots__ = ("t_ar_ms", "t_spec_ms", "ar_samples", "spec_samples", "rolling_tau", "auto_shadow", "shadow_steps")

    def __init__(self) -> None:
        self.t_ar_ms: float = 0.0
        self.t_spec_ms: float = 0.0
        self.ar_samples: int = 0
        self.spec_samples: int = 0
        self.rolling_tau: float = 1.5
        self.auto_shadow: bool = False
        self.shadow_steps: int = 0


class LiveStepCostRoofline:
    """Enforces a `>= 1.00x` Vanilla AR floor per batch bucket via live `t_spec / t_ar` vs. rolling `tau` auto-shadowing."""

    _BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)

    def __init__(
        self,
        *,
        margin: float = 1.03,
        min_samples: int = 8,
        probe_interval: int = 32,
        buckets: Sequence[int] | None = None,
    ) -> None:
        self.margin = float(margin)
        self.min_samples = int(min_samples)
        self.probe_interval = max(1, int(probe_interval))
        raw_b = tuple(sorted({int(b) for b in (buckets if buckets is not None else self._BUCKETS) if int(b) > 0}))
        self.buckets: tuple[int, ...] = raw_b if raw_b else self._BUCKETS
        self._buckets: dict[int, _RooflineBucket] = {}
        self._last_bucket: int = 1
        self._cal_ar_target: int = max(3, min(4, self.min_samples))
        self._global_t_ar_ms: float = 0.0
        self._global_ar_samples: int = 0
        self.prefill_steps: int = 0
        self.prefill_avg_ms: float = 0.0

    def _bucket_for(self, batch_size: int) -> int:
        b = max(1, int(batch_size))
        for cap in self.buckets:
            if b <= cap:
                return cap
        return self.buckets[-1]

    def _get(self, batch_size: int = 1) -> _RooflineBucket:
        bk = self._bucket_for(batch_size)
        st = self._buckets.get(bk)
        if st is None:
            st = _RooflineBucket()
            self._buckets[bk] = st
        return st

    def record_step(
        self,
        step_ms: float,
        *,
        is_spec: bool,
        committed_tokens: int = 1,
        batch_size: int = 1,
        is_prefill: bool = False,
    ) -> None:
        if step_ms <= 0.0:
            return
        # Separate mixed-prefill steps from decode-only EMAs (Speculators v0.10.0 #1292):
        # eager prefill steps (~80ms) must not distort pure decode t_spec / t_ar ratios!
        if is_prefill:
            self.prefill_steps += 1
            self.prefill_avg_ms = (
                step_ms if self.prefill_steps == 1 else 0.85 * self.prefill_avg_ms + 0.15 * step_ms
            )
            return
        bk = self._bucket_for(batch_size)
        self._last_bucket = bk
        st = self._get(bk)
        ema = 0.15
        if is_spec:
            st.t_spec_ms = step_ms if st.spec_samples == 0 else (1.0 - ema) * st.t_spec_ms + ema * step_ms
            st.spec_samples += 1
            tau_obs = float(max(1, committed_tokens)) / float(max(1, batch_size))
            st.rolling_tau = tau_obs if st.spec_samples == 1 else (1.0 - ema) * st.rolling_tau + ema * tau_obs
        else:
            st.t_ar_ms = step_ms if st.ar_samples == 0 else (1.0 - ema) * st.t_ar_ms + ema * step_ms
            st.ar_samples += 1
            self._global_t_ar_ms = (
                step_ms if self._global_ar_samples == 0 else (1.0 - ema) * self._global_t_ar_ms + ema * step_ms
            )
            self._global_ar_samples += 1

        eff_ar_samples = st.ar_samples if st.ar_samples >= self._cal_ar_target else self._global_ar_samples
        eff_t_ar = st.t_ar_ms if st.ar_samples >= self._cal_ar_target else self._global_t_ar_ms
        if eff_ar_samples >= self._cal_ar_target and st.spec_samples >= self.min_samples and eff_t_ar > 0.0:
            ratio = st.t_spec_ms / max(1e-3, eff_t_ar)
            st.auto_shadow = st.rolling_tau < (self.margin * ratio)

    def should_shadow(self, batch_size: int | None = None) -> bool:
        bk = self._last_bucket if batch_size is None else self._bucket_for(batch_size)
        st = self._buckets.get(bk)
        if st is None:
            return False
        # One-time 4-step AR baseline calibration per batch bucket once min_samples spec steps exist
        eff_ar = st.ar_samples if batch_size is not None else max(st.ar_samples, self._global_ar_samples)
        if st.spec_samples >= self.min_samples and eff_ar < self._cal_ar_target and not st.auto_shadow:
            return True
        if not st.auto_shadow:
            return False
        st.shadow_steps += 1
        if (st.shadow_steps % self.probe_interval) == 0:
            return False
        return True

    @property
    def t_ar_ms(self) -> float:
        st = self._get(self._last_bucket)
        return st.t_ar_ms if st.ar_samples > 0 else self._global_t_ar_ms

    @property
    def t_spec_ms(self) -> float:
        return self._get(self._last_bucket).t_spec_ms

    @property
    def ar_samples(self) -> int:
        st = self._get(self._last_bucket)
        return st.ar_samples if st.ar_samples > 0 else self._global_ar_samples

    @property
    def spec_samples(self) -> int:
        return self._get(self._last_bucket).spec_samples

    @property
    def rolling_tau(self) -> float:
        return self._get(self._last_bucket).rolling_tau

    @property
    def auto_shadow(self) -> bool:
        return self._get(self._last_bucket).auto_shadow

    @auto_shadow.setter
    def auto_shadow(self, val: bool) -> None:
        b = bool(val)
        self._get(self._last_bucket).auto_shadow = b
        for st in self._buckets.values():
            st.auto_shadow = b

    @property
    def step_ratio(self) -> float:
        st = self._get(self._last_bucket)
        eff_ar = st.t_ar_ms if st.ar_samples > 0 else self._global_t_ar_ms
        if eff_ar <= 0.0 or st.spec_samples == 0:
            return 1.0
        return st.t_spec_ms / max(1e-3, eff_ar)

    def reset(self) -> None:
        self._buckets.clear()
        self._last_bucket = 1
        self._global_t_ar_ms = 0.0
        self._global_ar_samples = 0
        self._shadow_steps = 0


class _GpuTier1SuffixRing:
    """Zero-sync pure-GPU local suffix matcher over `slot_history[max_slots, W]` (CUDA-graph safe).

    Scans the trailing window of each active slot in parallel on GPU without any `.item()` or
    host-device syncs, returning `(t1_drafts: int32[B, K], t1_mask: bool[B, K])`.
    """

    def __init__(self, max_slots: int, window: int, device: torch.device) -> None:
        self.max_slots = int(max_slots)
        self.window = int(window)
        self.device = device
        self._sink_slot = self.max_slots
        self._sink_slot_t = torch.tensor(self._sink_slot, dtype=torch.long, device=device)
        # +1 dedicated sink slot so invalid/padded rows NEVER collide with slot 0!
        self.hist = torch.full((self.max_slots + 1, self.window), -1, dtype=torch.int32, device=device)
        self.lens = torch.zeros((self.max_slots + 1,), dtype=torch.int32, device=device)
        self._w_arange = torch.arange(self.window, dtype=torch.long, device=device).unsqueeze(0)

    @torch.no_grad()
    def reset_slots(self, slot_ids: torch.Tensor) -> None:
        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid = (s_raw >= 0) & (s_raw < self.max_slots)
        s = torch.where(valid, s_raw.clamp(0, self.max_slots - 1), self._sink_slot_t)
        self.hist[s] = -1
        self.lens[s] = 0

    @torch.no_grad()
    def append_tokens(
        self,
        slot_ids: torch.Tensor,
        token_ids: torch.Tensor,
        valid_slot: torch.Tensor | None = None,
    ) -> None:
        """Append `[B, T]` tokens into `hist[slot_ids]` with zero host sync (shifts left if full)."""
        toks = token_ids.to(device=self.device, dtype=torch.int32)
        if toks.ndim == 1:
            toks = toks.unsqueeze(1)
        B, T = toks.shape
        if T == 0 or B == 0:
            return
        if _HAS_TRITON and self.device.type == "cuda" and T <= 16:
            s_in = slot_ids.to(device=self.device)
            if not s_in.is_contiguous():
                s_in = s_in.contiguous()
            toks_c = toks if toks.is_contiguous() else toks.contiguous()
            if valid_slot is not None:
                vs_i8 = valid_slot.to(device=self.device, dtype=torch.int8).contiguous()
                has_vs = 1
            else:
                vs_i8 = toks_c
                has_vs = 0
            _tier1_append_kernel[(B,)](
                s_in,
                vs_i8,
                toks_c,
                self.hist,
                self.lens,
                int(toks_c.stride(0)),
                MAX_SLOTS=self.max_slots,
                W=self.window,
                T=T,
                BLOCK_W=512,
                HAS_VS=has_vs,
            )
            return
        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        in_bounds = (s_raw >= 0) & (s_raw < self.max_slots)
        vs = (valid_slot.to(device=self.device, dtype=torch.bool) & in_bounds) if valid_slot is not None else in_bounds
        # Route invalid/padded rows to dedicated sink slot so they NEVER clobber slot 0!
        s = torch.where(vs, s_raw.clamp(0, self.max_slots - 1), self._sink_slot_t)
        if T >= self.window:
            new_h = toks[:, -self.window :]
            new_l = torch.full((B,), self.window, dtype=torch.int32, device=self.device)
            self.hist[s] = torch.where(vs.unsqueeze(1), new_h, self.hist[s])
            self.lens[s] = torch.where(vs, new_l, self.lens[s])
            return
        if T <= 16:
            # Single-pass shift-and-scatter over [B, W] (zero torch.cat loop, 6x less bandwidth, CUDA-graphable)
            cur = self.hist[s]
            n_valid = (toks >= 0).sum(dim=1).to(torch.long)  # [B]
            n_valid = torch.where(vs, n_valid, torch.zeros_like(n_valid))
            base_idx = self._w_arange + n_valid.unsqueeze(1)  # [B, W]
            in_old = base_idx < self.window
            old_vals = cur.gather(1, base_idx.clamp(max=self.window - 1))
            new_pos = (base_idx - self.window).clamp(0, T - 1)
            new_vals = toks.gather(1, new_pos)
            self.hist[s] = torch.where(in_old, old_vals, new_vals)
            self.lens[s] = (self.lens[s] + n_valid.to(torch.int32)).clamp(max=self.window)
            return
        # Always maintain right-aligned trailing window in hist[s] (zero branching, zero sync!)
        cur = self.hist[s]  # [B, W]
        shifted = torch.cat([cur[:, T:], toks], dim=1)
        new_l = (self.lens[s] + T).clamp(max=self.window)
        self.hist[s] = torch.where(vs.unsqueeze(1), shifted, cur)
        self.lens[s] = torch.where(vs, new_l, self.lens[s])

    @torch.no_grad()
    def propose_batch_with_mlen(
        self, slot_ids: torch.Tensor, K: int, *, max_ngram: int = 8, return_mask_u8: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """Pure-GPU 2..8-gram exact suffix match with confidence-scaled horizon caps (zero sync).

        Longest match wins (`score = pos + m * 100_000`), most-recent wins ties:
          - `mlen >= 4`: full `K` (supports `K <= 15` Tier-1 fast-exit!)
          - `mlen == 3`: `min(K, 9)`
          - `mlen == 2`: `min(K, 2)` (lets neural Core1DS2 finish remaining steps instead of
            overwriting with low-confidence 2-gram continuations)
        """
        B = int(slot_ids.shape[0])
        W = self.window
        K = int(K)
        max_m = max(2, min(int(max_ngram), 8, W - 2 - K))
        start_pos = max_m - 1
        search_end = W - 1 - K
        if B == 0 or K <= 0 or search_end <= start_pos:
            d0 = torch.full((B, max(0, K)), -1, dtype=torch.int32, device=self.device)
            m0 = torch.zeros((B, max(0, K)), dtype=torch.bool, device=self.device)
            ml0 = torch.zeros((B,), dtype=torch.int32, device=self.device)
            if return_mask_u8:
                return d0, m0, ml0, torch.zeros((B, max(0, K)), dtype=torch.uint8, device=self.device)
            return d0, m0, ml0

        if _HAS_TRITON and self.device.type == "cuda" and K <= 32:
            s_in = slot_ids.to(device=self.device)
            if not s_in.is_contiguous():
                s_in = s_in.contiguous()
            drafts = torch.empty((B, K), dtype=torch.int32, device=self.device)
            mask = torch.empty((B, K), dtype=torch.bool, device=self.device)
            mlen = torch.empty((B,), dtype=torch.int32, device=self.device)
            mask_u8 = torch.empty((B, K), dtype=torch.uint8, device=self.device) if return_mask_u8 else None
            BLOCK_K = max(16, 1 << (K - 1).bit_length())
            _tier1_propose_kernel[(B,)](
                s_in,
                self.hist,
                drafts,
                mask,
                mask_u8 if mask_u8 is not None else mask,
                mlen,
                MAX_SLOTS=self.max_slots,
                W=W,
                K=K,
                MAX_M=max_m,
                START_POS=start_pos,
                SEARCH_END=search_end,
                BLOCK_W=512,
                BLOCK_K=BLOCK_K,
                WRITE_U8=(1 if return_mask_u8 else 0),
            )
            if return_mask_u8:
                assert mask_u8 is not None
                return drafts, mask, mlen, mask_u8
            return drafts, mask, mlen

        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid = (s_raw >= 0) & (s_raw < self.max_slots)
        s = torch.where(valid, s_raw.clamp(0, self.max_slots - 1), self._sink_slot_t)
        h = self.hist[s]  # [B, W], most recent token is at W - 1

        # Match trailing m-grams (m = 2..max_m) across positions [start_pos .. search_end - 1]
        pos_idx = torch.arange(start_pos, search_end, device=self.device, dtype=torch.int32).unsqueeze(0)
        score = torch.full((B, search_end - start_pos), -1, dtype=torch.int32, device=self.device)

        t1 = h[:, -1].unsqueeze(1)
        t2 = h[:, -2].unsqueeze(1)
        cur_match = (t1 >= 0) & (t2 >= 0) & (h[:, start_pos:search_end] == t1) & (h[:, start_pos - 1 : search_end - 1] == t2)
        score = torch.where(cur_match, pos_idx + 200_000, score)

        for m in range(3, max_m + 1):
            tm = h[:, -m].unsqueeze(1)
            pm = h[:, start_pos - (m - 1) : search_end - (m - 1)]
            cur_match = cur_match & (tm >= 0) & (pm == tm)
            score = torch.where(cur_match, pos_idx + (m * 100_000), score)

        best_score, rel_idx = score.max(dim=1)  # [B]
        has_hit = best_score >= 0
        best_mlen = torch.where(has_hit, best_score // 100_000, torch.zeros_like(best_score))
        best_pos = rel_idx.to(torch.long) + start_pos  # index in [0..W-1]

        # Confidence-scaled horizon cap: mlen>=4 -> K, mlen==3 -> min(K, 9), mlen==2 -> min(K, 2)
        cap_k = torch.where(
            best_mlen >= 4,
            torch.full_like(best_mlen, K),
            torch.where(
                best_mlen == 3,
                torch.full_like(best_mlen, min(K, 9)),
                torch.where(best_mlen == 2, torch.full_like(best_mlen, min(K, 2)), torch.zeros_like(best_mlen)),
            ),
        )

        k_offs = torch.arange(1, K + 1, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, K]
        gather_idx = (best_pos.unsqueeze(1) + k_offs).clamp(0, W - 1)  # [B, K]
        drafts = h.gather(1, gather_idx)  # [B, K]
        mask = has_hit.unsqueeze(1) & (k_offs <= cap_k.unsqueeze(1)) & (drafts >= 0)
        drafts = torch.where(mask, drafts, torch.full_like(drafts, -1))
        if return_mask_u8:
            return drafts, mask, best_mlen, mask.to(torch.uint8)
        return drafts, mask, best_mlen

    @torch.no_grad()
    def propose_batch(self, slot_ids: torch.Tensor, K: int, *, max_ngram: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-GPU 2..8-gram exact suffix match over right-aligned trailing window (zero sync)."""
        drafts, mask, _ = self.propose_batch_with_mlen(slot_ids, K, max_ngram=max_ngram)
        return drafts, mask

    @torch.no_grad()
    def lookup_continuation_after(
        self,
        slot_ids: torch.Tensor,
        tail_tokens: torch.Tensor | None,  # [B, n_tail] int32 (optional neural block appended before lookup)
        *,
        min_match: int = 3,
        max_cont: int = 112,
        max_match: int = 32,
        max_scan_window: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loopy-style longest-suffix continuation lookup over `[hist[slot] || tail_tokens]` (zero sync).

        Finds the most recent earlier occurrence of the longest ending of length `l in [min_match, max_match]`
        and returns up to `max_cont` following tokens (clamped cleanly to tokens present before the end).
        Returns `(cont_toks: int32[B, max_cont], cont_len: int32[B], matched_len: int32[B])`.
        """
        s = slot_ids.to(device=self.device, dtype=torch.long)
        B = int(s.shape[0])
        C = max(0, int(max_cont))
        min_m = max(1, int(min_match))
        if B == 0 or C == 0:
            return (
                torch.full((B, C), -1, dtype=torch.int32, device=self.device),
                torch.zeros((B,), dtype=torch.int32, device=self.device),
                torch.zeros((B,), dtype=torch.int32, device=self.device),
            )

        h = self.hist[s]  # [B, W] right-aligned (-1 padded on left)
        if max_scan_window is not None and int(max_scan_window) > 0 and h.shape[1] > int(max_scan_window):
            h = h[:, -int(max_scan_window) :]
        if tail_tokens is not None and tail_tokens.numel() > 0:
            tt = tail_tokens.to(device=self.device, dtype=torch.int32)
            if tt.ndim == 1:
                tt = tt.unsqueeze(1)
            # Only right-append valid tokens per row while keeping sequence right-aligned
            seq = torch.cat([h, tt], dim=1)  # [B, W + n_tail]
            # Pure-GPU right-alignment for tail with possible -1s: shift left-to-right only over valid entries
            n_tail = int(tt.shape[1])
            n_val_t = (tt >= 0).sum(dim=1).to(torch.long)  # [B]
            W = int(h.shape[1])
            L_tot = W + n_tail
            ar = torch.arange(L_tot, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, L_tot]
            # For each row, valid tail tokens sit at [L_tot - n_val_t .. L_tot - 1], hist at [n_tail - n_val_t .. L_tot - n_val_t - 1]
            # Equivalently, shift `cat([h, tt])` right by (n_tail - n_val_t) when tt is contiguous prefix-valid
            shift = (n_tail - n_val_t).unsqueeze(1)  # [B, 1]
            src_idx = ar - shift
            valid_src = src_idx >= 0
            seq = torch.where(valid_src, seq.gather(1, src_idx.clamp(0, L_tot - 1)), torch.full_like(seq, -1))
        else:
            seq = h

        L = int(seq.shape[1])
        max_m = max(min_m, min(int(max_match), L - 1))
        # Candidate end positions `end` in [1 .. L - 1] (meaning ending token sits at index `end - 1`,
        # continuation starts at index `end` and has `L - end` available tokens before the end of `seq`).
        n_pos = L - 1
        if n_pos <= 0:
            return (
                torch.full((B, C), -1, dtype=torch.int32, device=self.device),
                torch.zeros((B,), dtype=torch.int32, device=self.device),
                torch.zeros((B,), dtype=torch.int32, device=self.device),
            )

        end_idx = torch.arange(1, L, device=self.device, dtype=torch.int64).unsqueeze(0)  # [1, L-1], values 1..L-1
        stride_m = L + 1
        score = torch.full((B, n_pos), -1, dtype=torch.int64, device=self.device)

        # m = 1 match: seq[:, end - 1] == seq[:, L - 1]
        t_last = seq[:, L - 1].unsqueeze(1)
        cur_match = (t_last >= 0) & (seq[:, : L - 1] == t_last)
        if min_m <= 1:
            score = torch.where(cur_match, stride_m + end_idx, score)

        # Grow suffix length m = 2 .. max_m
        for m in range(2, max_m + 1):
            t_m = seq[:, L - m].unsqueeze(1)  # [B, 1]
            # Position `end - m` is valid iff `end >= m` (i.e. array index `pos = end - 1 >= m - 1`)
            prev_idx = (end_idx - m).clamp(min=0)
            prev_tok = seq.gather(1, prev_idx.expand(B, n_pos))
            cur_match = cur_match & (end_idx >= m) & (t_m >= 0) & (prev_tok == t_m)
            if m >= min_m:
                score = torch.where(cur_match, (m * stride_m) + end_idx, score)

        best_score, rel_idx = score.max(dim=1)  # [B]
        has_hit = best_score >= 0
        matched_len = torch.where(has_hit, (best_score // stride_m).to(torch.int32), torch.zeros((B,), dtype=torch.int32, device=self.device))
        best_end = rel_idx + 1  # in [1 .. L - 1]; continuation starts at `best_end`

        avail = torch.where(has_hit, (L - best_end).clamp(min=0, max=C).to(torch.int32), torch.zeros((B,), dtype=torch.int32, device=self.device))
        c_offs = torch.arange(C, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, C]
        g_idx = (best_end.unsqueeze(1) + c_offs).clamp(0, L - 1)
        cont = seq.gather(1, g_idx)
        c_mask = has_hit.unsqueeze(1) & (c_offs < avail.unsqueeze(1)) & (cont >= 0)
        cont = torch.where(c_mask, cont, torch.full_like(cont, -1))
        cont_len = c_mask.sum(dim=1).to(torch.int32)
        return cont.to(torch.int32), cont_len, matched_len


def compute_adapter_cache_path(
    cache_dir: str | Path,
    vocab_bytes: Sequence[bytes],
    hidden_dim: int | None,
    model_id: str | None = None,
) -> Path:
    """Deterministic adapter cache filename keyed by `(model_id, sha256(vocab_bytes)[:8], hidden_dim)`."""
    h = hashlib.sha256()
    for b in vocab_bytes:
        h.update(b)
        h.update(b"\x00")
    vhash = h.hexdigest()[:8]
    raw_id = str(model_id or "model")
    mhash = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:8]
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("_")[:32] or "model"
    d_tag = int(hidden_dim) if (hidden_dim is not None and int(hidden_dim) > 0) else 0
    return Path(cache_dir) / f"{safe_id}_{mhash}_{vhash}_d{d_tag}.safetensors"


class UniSpecRuntime:
    """Unified Zero-Weight, Zero-Sync Speculative Runtime (`1D_S2` + Tier-1 + Async Replay + TP Broadcast)."""

    def __init__(self, cfg: RuntimeConfig | None = None) -> None:
        self.cfg = cfg or RuntimeConfig()
        req_dev = str(self.cfg.device)
        if req_dev.startswith("cuda") and not torch.cuda.is_available():
            req_dev = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
        elif req_dev.startswith("xpu") and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            req_dev = "cpu"
        self.device = torch.device(req_dev)
        self.dtype = self.cfg.dtype if self.device.type in ("cuda", "xpu") else torch.float32

        self.mounted: bool = False
        self.tp_group: Any = None
        self.tp_rank: int = 0
        self.tp_src_rank: int = 0
        self.is_tp_master: bool = True

        self.vocab: VocabTable | None = None
        self.core: Core1DS2 | None = None
        self.trainer: AsyncAdapterTrainer | None = None
        self.tier1: _GpuTier1SuffixRing | None = None

        # Pure-token committed state (ONLY mutated inside observe(), NEVER inside propose()!)
        self.committed_state: torch.Tensor | None = None  # [max_slots, n_layers, d_u]
        self.committed_z: torch.Tensor | None = None      # [max_slots, d_u]
        self.slot_last_h: torch.Tensor | None = None      # [max_slots, D]
        self.slot_has_h: torch.Tensor | None = None       # [max_slots] bool
        self.pending_neural_toks: torch.Tensor | None = None  # [max_slots, 32] int32 (lazy Tier-1 deferral)
        self.pending_neural_len: torch.Tensor | None = None   # [max_slots] int32

        # Pure-GPU rolling acceptance, verifier entropy/margin, and dynamic copy-lookup ramp state (zero host sync!)
        self.alpha_ema: torch.Tensor | None = None        # fp32[1]
        self.alpha_ema_obs_count: torch.Tensor | None = None  # int64[1] (unbiased first-sample init)
        self.slot_alpha_ema: torch.Tensor | None = None   # fp32[max_slots]
        self.slot_last_entropy: torch.Tensor | None = None  # fp32[max_slots] (-1.0 when unavailable)
        self.slot_last_margin: torch.Tensor | None = None   # fp32[max_slots] (-1.0 when unavailable)
        self.slot_lookup_level: torch.Tensor | None = None  # int32[max_slots] in 0..3
        self.slot_last_n_block: torch.Tensor | None = None  # int32[max_slots]
        self.slot_last_n_more: torch.Tensor | None = None   # int32[max_slots]
        self.observe_steps: torch.Tensor | None = None    # int64[1]
        self.propose_steps: torch.Tensor | None = None    # int64[1]
        self.verify_cost = VerifyCostCalibrator(
            max_t=max(2, int(self.cfg.verify_cost_max_t)),
            is_recurrent_target=bool(self.cfg.is_recurrent_target),
            max_cudagraph_capture_size=self.cfg.max_cudagraph_capture_size,
            moe_num_experts=int(self.cfg.moe_num_experts),
            moe_top_k=int(self.cfg.moe_top_k),
            cudagraph_capture_sizes=self.cfg.cudagraph_capture_sizes,
        )
        self.caltree_lr = CalTreeLRCalibrator()
        self.tree_portfolio = FrozenTreePortfolio()
        self.sm_controller = SpeculateOrLearnController(
            itl_budget_ms=float(self.cfg.sm_itl_budget_ms),
            max_train_batch=int(self.cfg.sm_max_train_batch),
            moe_num_experts=int(self.cfg.moe_num_experts),
            moe_top_k=int(self.cfg.moe_top_k),
            cudagraph_capture_sizes=self.cfg.cudagraph_capture_sizes,
            min_expected_speedup=float(self.cfg.fast_bypass_min_speedup),
        )
        self.parallel_guard = ParallelAgentZeroRegressionGuard(
            min_speedup=float(self.cfg.fast_bypass_min_speedup),
            probe_interval=int(self.cfg.fast_bypass_probe_interval),
            max_spec_batch=int(self.cfg.fast_bypass_max_batch),
            long_ctx_threshold=int(self.cfg.fast_bypass_long_ctx_threshold),
        )
        self.tenant_suffix_cache: TenantIsolatedSuffixCache | None = (
            TenantIsolatedSuffixCache(max_ngram=max(2, min(8, int(self.cfg.tier1_max_ngram))))
            if (str(self.cfg.tenant_isolation_mode).strip().lower() == "per_tenant" or bool(self.cfg.trusted_team_mode))
            else None
        )
        self.lattice_reranker: Any = None
        self.last_dspruce_state: dict[str, torch.Tensor] | None = None
        # Live hot-path wiring instrumentation counters
        self._ridge_fits: int = 0
        self._dash_carry_calls: int = 0
        self._far_ctx_updates: int = 0
        self._parallel_readout_calls: int = 0
        self._dspruce_calls: int = 0
        self._sm_controller_calls: int = 0
        self._verify_cost_k_calls: int = 0
        self._moe_knapsack_calls: int = 0
        self._tenant_suffix_hits: int = 0
        self._native_observe_calls: int = 0
        self._native_propose_calls: int = 0
        self._cuda_graph_replays: int = 0
        self._lend_far_kv_calls: int = 0
        self._any_far_anchors_cpu: bool = False
        self._any_rejected_h_cpu: bool = False
        self._slot_far_kv_anchors: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
        self._slot_prefix_hash: dict[int, int] = {}

        # Bucketed CUDA-graph pools keyed by (B_bucket, K) / (B_bucket, T) sharing one memory pool
        self._cg_pool: dict[tuple[int, int], dict[str, Any]] = {}
        self._par_cg_pool: dict[tuple[int, int], dict[str, Any]] = {}
        self._obs_cg_pool: dict[tuple[int, int], dict[str, Any]] = {}
        self._tier1_cg_pool: OrderedDict[tuple[int, int, int], dict[str, Any]] = OrderedDict()
        self._native_obs_cg_pool: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._slot_sink: int = int(self.cfg.max_slots)
        self._slot_sink_t: torch.Tensor = torch.tensor(self._slot_sink, device=self.device, dtype=torch.long)
        self._any_dynamic_burst_active: bool = bool(self.cfg.enable_dynamic_copy_ramp)
        self._cg_mem_pool: Any = None
        self.graph_capture_count: int = 0
        self.obs_graph_capture_count: int = 0
        self._auto_adapter_path: Path | None = None
        self._last_saved_swaps: int = 0
        self._native: NativeCudaBatchEngine | None = None
        self._native_z_scratch: torch.Tensor | None = None
        self._native_out_scratch: torch.Tensor | None = None
        self._native_ema_dirty: bool = False
        self._native_synced_adapter_version: int = -1
        self._adapter_loaded: bool = False
        self._init_ema_snapshot: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._bypass_override: bool | None = None
        self._hud_stop_event: threading.Event | None = None
        self._hud_thread: threading.Thread | None = None
        self._hud_paused: bool = False
        self._hud_last_k: int = max(1, int(self.cfg.eager_capture_k))
        self._hud_committed_tokens: int = 0
        self._hud_requests_finished: int = 0
        self._hud_observe_steps_cpu: int = 0
        self._hud_propose_steps_cpu: int = 0
        self._hud_alpha_ema_cpu: float = 1.0
        self._adapter_saved_on_close: bool = False
        self._atexit_close_cb: Any = None
        self._save_lock = threading.Lock()
        self._save_in_progress: bool = False
        self._slot_tenants: dict[int, str] = {}
        self._slot_loras: dict[int, str] = {}
        self._slot_tail_cpu: dict[int, list[int]] = {}
        self._mixed_tenant_batch_blocked: int = 0
        self._lora_routed_batches: int = 0
        self._observe_hidden_rows_cpu: int = 0
        self.slot_ctx_ring: torch.Tensor | None = None
        self.slot_ctx_ptr: torch.Tensor | None = None
        self.slot_ctx_len: torch.Tensor | None = None
        self.slot_far_ring: torch.Tensor | None = None
        self.slot_far_len: torch.Tensor | None = None
        self.slot_far_positions: torch.Tensor | None = None
        self.slot_far_salience: torch.Tensor | None = None
        self.slot_cur_pos: torch.Tensor | None = None
        self.slot_rejected_h: torch.Tensor | None = None
        self.slot_has_rejected_h: torch.Tensor | None = None
        self.roofline = LiveStepCostRoofline(
            margin=self.cfg.roofline_margin,
            min_samples=self.cfg.roofline_min_samples,
            probe_interval=self.cfg.roofline_probe_interval,
            buckets=self.cfg.roofline_buckets,
        )

    def should_roofline_shadow(self, batch_size: int) -> bool:
        """Zero-sync warmup-gated roofline shadow decision (avoids latching during cold 4-tap warmup)."""
        if not self.cfg.enable_roofline_guard:
            return False
        min_ema = int(self.cfg.roofline_min_ema_count)
        if min_ema > 0 and not self._adapter_loaded and self.core is not None and self.core.bridge is not None:
            if self._observe_hidden_rows_cpu < min_ema:
                return False
        return self.roofline.should_shadow(batch_size=batch_size)

    def mount(
        self,
        vocab_bytes: Sequence[bytes],
        eos_token_ids: Sequence[int],
        *,
        hidden_dim: int | None = None,
        num_taps: int | None = None,
        ctx_window: int | None = None,
        tp_group: Any | None = None,
        pretrained_ckpt: str | Path | None = None,
        adapter_path: str | Path | None = None,
        model_id: str | None = None,
    ) -> None:
        """Mount zero-weight `1D_S2` universal runtime onto any model's `vocab_bytes`."""
        # Unwrap vLLM / SGLang GroupCoordinator -> raw PyTorch NCCL CUDA ProcessGroup
        if tp_group is not None and hasattr(tp_group, "device_group") and tp_group.device_group is not None:
            tp_group = tp_group.device_group
        self.tp_group = tp_group
        if tp_group is not None and dist.is_initialized():
            self.tp_rank = int(dist.get_rank(tp_group))
            # Source global rank for rank 0 of tp_group
            self.tp_src_rank = int(dist.get_global_rank(tp_group, 0)) if hasattr(dist, "get_global_rank") else 0
            self.is_tp_master = self.tp_rank == 0
        else:
            self.tp_rank = 0
            self.tp_src_rank = 0
            self.is_tp_master = True

        self._cg_pool.clear()
        self._par_cg_pool.clear()
        self._obs_cg_pool.clear()
        self._tier1_cg_pool.clear()
        self._native_obs_cg_pool.clear()
        self._cg_mem_pool = torch.cuda.graphs.graph_pool_handle() if self.device.type == "cuda" else None
        self.graph_capture_count = 0
        self.obs_graph_capture_count = 0

        if not self.is_tp_master:
            # Non-master TP ranks allocate 0 MB of UniSpec model/trie/replay state!
            self.mounted = True
            return

        self.vocab = build_vocab_table(vocab_bytes, eos_token_ids, device=self.device)
        # Gate 8: Air-gapped VPC boot via UNISPEC_MODEL_PATH, or auto-download `unispec-v1` from HuggingFace
        if pretrained_ckpt is None:
            env_ckpt = os.environ.get("UNISPEC_MODEL_PATH", "").strip()
            if env_ckpt:
                pretrained_ckpt = env_ckpt
            elif os.environ.get("UNISPEC_AUTO_DOWNLOAD", "0").strip().lower() in ("1", "true", "yes"):
                hf_repo = os.environ.get("UNISPEC_HF_REPO", "darioooooo0o/unispec-v1").strip()
                from huggingface_hub import snapshot_download

                pretrained_ckpt = snapshot_download(
                    repo_id=hf_repo,
                    allow_patterns=["model.safetensors", "config.json"],
                )
        if pretrained_ckpt is not None:
            import json
            from dataclasses import fields

            p_ck = Path(pretrained_ckpt)
            expected_sha = os.environ.get("UNISPEC_MODEL_SHA256", "").strip().lower()
            if expected_sha:
                w_file = (p_ck / "model.safetensors") if p_ck.is_dir() else p_ck
                h_sha = hashlib.sha256()
                with open(w_file, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h_sha.update(chunk)
                actual_sha = h_sha.hexdigest().lower()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"UniSpec checkpoint SHA256 mismatch for {w_file}: expected {expected_sha}, got {actual_sha}"
                    )
            cfg_p = (p_ck / "config.json") if p_ck.is_dir() else (p_ck.parent / "config.json")
            if cfg_p.exists():
                raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                valid_keys = {f.name for f in fields(Core1DS2Config)}
                for k_c, v_c in raw_cfg.items():
                    if k_c in valid_keys:
                        setattr(self.cfg.core, k_c, v_c)
        if self.cfg.enable_dspruce_shortlist and int(self.cfg.core.hot_vocab_size) <= 0:
            self.cfg.core.hot_vocab_size = min(2048, max(16, len(self.vocab.vocab_bytes)))
        if self.cfg.enable_parallel_readout:
            self.cfg.core.enable_parallel_head = True
        self.core = Core1DS2(self.cfg.core).to(device=self.device, dtype=self.dtype)
        if pretrained_ckpt is not None:
            self.core.load_pretrained_universal(pretrained_ckpt)
            self.core = self.core.to(device=self.device, dtype=self.dtype)
        n_taps = max(1, int(num_taps if num_taps is not None else self.cfg.num_taps))
        ctx_w_req = ctx_window if ctx_window is not None else self.cfg.ctx_window
        eff_hidden_dim = (int(hidden_dim) * n_taps) if (hidden_dim is not None and int(hidden_dim) > 0) else None
        self.core.mount_vocab_and_bridge(
            self.vocab.vocab_bytes,
            self.vocab.eos_token_ids,
            hidden_dim=hidden_dim,
            num_taps=n_taps,
            ctx_window=ctx_w_req,
            device=self.device,
        )
        # Auto-seed HotVocabHead shortlist from initial vocab embeddings when enabled so DSpruce is live from Token #1
        if self.core.hot_vocab is not None and int(self.core.hot_vocab.hot_count.item()) == 0:
            n_seed = min(int(self.core.hot_vocab.shortlist_size), len(self.vocab.vocab_bytes))
            if n_seed > 0:
                seed_ids = torch.arange(n_seed, device=self.device, dtype=torch.int32)
                seed_emb = self.core.lookup_token_embed(seed_ids)
                self.core.hot_vocab.populate_shortlist(seed_ids, token_embeddings=seed_emb)
        self.core.eval()

        if int(self.cfg.max_lora_adapters) > 0 and int(self.cfg.replay.max_lora_adapters) == 16 and int(self.cfg.max_lora_adapters) != 16:
            self.cfg.replay.max_lora_adapters = int(self.cfg.max_lora_adapters)
        self.trainer = AsyncAdapterTrainer(self.core, self.cfg.replay)
        self._auto_adapter_path = None
        self._last_saved_swaps = 0
        self._adapter_loaded = False
        self._init_ema_snapshot = None
        if adapter_path is not None:
            p_ad = Path(adapter_path)
            if p_ad.exists():
                self._adapter_loaded = bool(self.trainer.load_adapter(p_ad))
            self._auto_adapter_path = p_ad if self.cfg.adapter_cache_dir is not None else None
        elif self.cfg.adapter_cache_dir is not None:
            self._auto_adapter_path = compute_adapter_cache_path(
                self.cfg.adapter_cache_dir,
                self.vocab.vocab_bytes,
                eff_hidden_dim,
                model_id=model_id,
            )
            if self._auto_adapter_path.exists():
                self._adapter_loaded = bool(self.trainer.load_adapter(self._auto_adapter_path))
        if self._auto_adapter_path is not None:
            loaded_bank = self.trainer.load_adapter_bank(self._auto_adapter_path)
            if loaded_bank > 0:
                self._adapter_loaded = True
            if self._atexit_close_cb is None:
                _rt_ref = weakref.ref(self)

                def _atexit_persist() -> None:
                    inst = _rt_ref()
                    if inst is not None:
                        try:
                            inst.close()
                        except Exception:
                            pass

                self._atexit_close_cb = _atexit_persist
                atexit.register(_atexit_persist)
        if self._adapter_loaded and self.core.bridge is not None:
            self._init_ema_snapshot = (
                self.core.bridge.ema_mu.detach().clone(),
                self.core.bridge.ema_var.detach().clone(),
                self.core.bridge.ema_count.detach().clone(),
            )

        self._slot_sink = int(self.cfg.max_slots)
        self._slot_sink_t = torch.tensor(self._slot_sink, device=self.device, dtype=torch.long)
        alloc_slots = self.cfg.max_slots + 1  # +1 dedicated sink slot prevents slot-0 clobber on B < B_bucket / slot -1!
        self.tier1 = _GpuTier1SuffixRing(self.cfg.max_slots, self.cfg.history_window, self.device)
        self.committed_state = torch.zeros(
            (alloc_slots, self.cfg.core.n_layers, self.cfg.core.d_u),
            device=self.device,
            dtype=self.dtype,
        )
        self.committed_z = torch.zeros(
            (alloc_slots, self.cfg.core.d_u),
            device=self.device,
            dtype=self.dtype,
        )
        if eff_hidden_dim is not None and eff_hidden_dim > 0:
            # Store per-slot hidden states in runtime dtype (BF16 on CUDA = 2x VRAM savings + zero-copy native BF16!)
            h_slot_dtype = self.dtype
            self.slot_last_h = torch.zeros((alloc_slots, eff_hidden_dim), device=self.device, dtype=h_slot_dtype)
            self.slot_rejected_h = torch.zeros((alloc_slots, eff_hidden_dim), device=self.device, dtype=h_slot_dtype)
            self.slot_has_rejected_h = torch.zeros((alloc_slots,), device=self.device, dtype=torch.bool)
            ctx_w = int(self.core.ctx_bridge.window) if self.core.ctx_bridge is not None else 32
            far_w = int(self.core.ctx_bridge.far_window) if self.core.ctx_bridge is not None else 64
            ctx_d = int(self.core.ctx_bridge.ctx_dim) if self.core.ctx_bridge is not None else 256
            self.slot_ctx_ring: torch.Tensor | None = torch.zeros(
                (alloc_slots, ctx_w, ctx_d), device=self.device, dtype=self.dtype
            )
            self.slot_ctx_ptr: torch.Tensor | None = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int32)
            self.slot_ctx_len: torch.Tensor | None = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int32)
            self.slot_far_ring = torch.zeros(
                (alloc_slots, far_w, ctx_d), device=self.device, dtype=self.dtype
            )
            self.slot_far_len = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int32)
            self.slot_far_positions = torch.zeros(
                (alloc_slots, far_w), device=self.device, dtype=torch.int64
            )
            self.slot_far_salience = torch.full(
                (alloc_slots, far_w), -1.0, device=self.device, dtype=torch.float32
            )
        else:
            self.slot_last_h = None
            self.slot_rejected_h = None
            self.slot_has_rejected_h = None
            self.slot_ctx_ring = None
            self.slot_ctx_ptr = None
            self.slot_ctx_len = None
            self.slot_far_ring = None
            self.slot_far_len = None
            self.slot_far_positions = None
            self.slot_far_salience = None
        self.slot_cur_pos = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int64)
        self.slot_has_h = torch.zeros((alloc_slots,), device=self.device, dtype=torch.bool)
        self.pending_neural_toks = torch.full((alloc_slots, 32), -1, device=self.device, dtype=torch.int32)
        self.pending_neural_len = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int32)
        self._pending_arange = torch.arange(32, device=self.device, dtype=torch.long).unsqueeze(0)

        self.alpha_ema = torch.ones(1, device=self.device, dtype=torch.float32)
        self.alpha_ema_obs_count = torch.zeros(1, device=self.device, dtype=torch.int64)
        self.slot_alpha_ema = torch.full((alloc_slots,), 0.65, device=self.device, dtype=torch.float32)
        self.slot_last_entropy = torch.full((alloc_slots,), -1.0, device=self.device, dtype=torch.float32)
        self.slot_last_margin = torch.full((alloc_slots,), -1.0, device=self.device, dtype=torch.float32)
        self.slot_lookup_level = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int32)
        self.slot_last_n_block = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int32)
        self.slot_last_n_more = torch.zeros((alloc_slots,), device=self.device, dtype=torch.int32)
        l_steps = tuple(int(x) for x in self.cfg.lookup_steps) if self.cfg.lookup_steps else LOOKUP_STEPS
        self._lookup_steps_lut = torch.tensor(l_steps, device=self.device, dtype=torch.int32)
        self.observe_steps = torch.zeros(1, device=self.device, dtype=torch.long)
        self.propose_steps = torch.zeros(1, device=self.device, dtype=torch.long)
        if self.trainer is not None:
            self.trainer.attach_alpha_ema_ref(
                self.alpha_ema,
                enabled=bool(self.cfg.enable_poisoning_watchdog),
                on_alpha_read=self._set_hud_alpha_ema_cpu,
            )
        if self.cfg.enable_lattice_reranker:
            from unispec.models.lattice_reranker import LatticeRerankerConfig, LiLiCorrHead

            self.lattice_reranker = LiLiCorrHead(
                LatticeRerankerConfig(
                    model_hidden_size=int(self.cfg.core.d_u),
                    block_size=max(2, int(self.cfg.eager_capture_k) + 1),
                    candidate_topk=int(self.cfg.lattice_candidate_topk),
                )
            ).to(device=self.device, dtype=self.dtype)
        self.mounted = True
        self._native = None
        self._native_z_scratch = None
        self._native_out_scratch = None
        self._native_ema_dirty = False
        self._native_synced_adapter_version = -1

        ctx_w_active = int(self.core.ctx_bridge.window) if self.core.ctx_bridge is not None else 0
        if self.cfg.use_native_cuda_batch and self.device.type == "cuda" and ctx_w_active <= 512:
            want_max_b = min(1024, max(128, int(self.cfg.max_draft_batch)))
            want_max_k = min(
                16,
                max(
                    8,
                    int(self.cfg.eager_capture_k),
                    int(self.cfg.copy_lookup_max),
                    *(int(x) for x in (self.cfg.eager_capture_k_values or ())),
                ),
            )
            want_max_t = min(32, max(16, want_max_k + 1))
            self._native = NativeCudaBatchEngine.from_core(
                self.core,
                max_slots=self.cfg.max_slots,
                max_walk_steps=max(20, int(self.cfg.core.max_walk_steps)),
                max_b=want_max_b,
                max_t=want_max_t,
                max_k=want_max_k,
                ctx_win=ctx_w_active,
            )
            if self._native is not None:
                self._native_z_scratch = torch.empty(
                    (self._native.max_b, self._native.max_t, self.cfg.core.d_u),
                    device=self.device,
                    dtype=torch.float16,
                )
                self._native_out_scratch = torch.empty(
                    (self._native.max_b, self._native.max_k),
                    device=self.device,
                    dtype=torch.int32,
                )
                if self.trainer is not None:
                    self._native_synced_adapter_version = int(self.trainer._adapter_version)

        # Trap 1 & 2 guard: eagerly pre-capture bucketed CUDA graphs on a private non-default
        # stream during mount (skipped when native C++/CUDA batch engine already captured 2D graphs!).
        if self._native is None and self.cfg.eager_capture_on_mount and self.cfg.enable_cuda_graphs and self.device.type == "cuda":
            ks = self.cfg.eager_capture_k_values or (self.cfg.eager_capture_k,)
            self.eager_capture_graphs(k_values=ks)
        self._start_hud_publisher_if_configured()

    @torch.no_grad()
    def eager_capture_graphs(self, k_values: Sequence[int] = (5,)) -> None:
        """Pre-capture all `(B_bucket, K)` propose and `(B_bucket, T)` observe CUDA graphs on a private stream."""
        if not self.mounted or not self.is_tp_master or self.device.type != "cuda":
            return
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        obs_t_vals = sorted({1, *(int(k) + 1 for k in k_values)})
        with torch.cuda.stream(cap_stream):
            use_par_cg = bool(self.cfg.enable_parallel_readout or (self.core is not None and self.core.parallel_head is not None))
            for k in k_values:
                for b in self.cfg.graph_buckets:
                    if use_par_cg:
                        self._get_or_capture_parallel_graph(int(b), int(k))
                    else:
                        self._get_or_capture_graph(int(b), int(k))
            for t in obs_t_vals:
                for b in self.cfg.graph_buckets:
                    self._get_or_capture_observe_graph(int(b), int(t))
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)

    @torch.no_grad()
    def reset_all_state(self) -> None:
        """Trap 3 guard: wipe all dummy `profile_run` / `capture_model` warmup artifacts so Request #1 starts pristine."""
        if not self.mounted or not self.is_tp_master:
            return
        assert self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.slot_has_h is not None
        assert self.alpha_ema is not None and self.observe_steps is not None and self.propose_steps is not None

        if self.trainer is not None:
            self.trainer.wait_idle()
            self.trainer._fifo_ptr.zero_()
            self.trainer._res_ptr.zero_()
            self.trainer._total_ingested_cpu = 0
            self.trainer._ingests_since_train = 0
            self.trainer._any_topk_cpu = False
            self.trainer.buf_toks.fill_(-1)
            self.trainer.buf_has_h.zero_()
            self.trainer.buf_has_topk.zero_()

        self.committed_state.zero_()
        self.committed_z.zero_()
        if self.slot_last_h is not None:
            self.slot_last_h.zero_()
        if self.slot_rejected_h is not None:
            self.slot_rejected_h.zero_()
        if self.slot_has_rejected_h is not None:
            self.slot_has_rejected_h.zero_()
        if self.slot_ctx_ring is not None:
            self.slot_ctx_ring.zero_()
        if self.slot_ctx_ptr is not None:
            self.slot_ctx_ptr.zero_()
        if self.slot_ctx_len is not None:
            self.slot_ctx_len.zero_()
        if self.slot_far_ring is not None:
            self.slot_far_ring.zero_()
        if self.slot_far_len is not None:
            self.slot_far_len.zero_()
        if self.slot_far_positions is not None:
            self.slot_far_positions.zero_()
        if self.slot_far_salience is not None:
            self.slot_far_salience.fill_(-1.0)
        if self.slot_cur_pos is not None:
            self.slot_cur_pos.zero_()
        self._any_far_anchors_cpu = False
        self._any_rejected_h_cpu = False
        self._slot_tail_cpu.clear()
        self._slot_far_kv_anchors.clear()
        self._slot_prefix_hash.clear()
        self.last_dspruce_state = None
        self.parallel_guard.reset()
        self.slot_has_h.zero_()
        if self.pending_neural_toks is not None:
            self.pending_neural_toks.fill_(-1)
        if self.pending_neural_len is not None:
            self.pending_neural_len.zero_()
        self.tier1.hist.fill_(-1)
        self.tier1.lens.zero_()
        self.alpha_ema.fill_(1.0)
        if self.alpha_ema_obs_count is not None:
            self.alpha_ema_obs_count.zero_()
        self._hud_alpha_ema_cpu = 1.0
        if self.slot_alpha_ema is not None:
            self.slot_alpha_ema.fill_(0.65)
        if self.slot_last_entropy is not None:
            self.slot_last_entropy.fill_(-1.0)
        if self.slot_last_margin is not None:
            self.slot_last_margin.fill_(-1.0)
        if self.slot_lookup_level is not None:
            self.slot_lookup_level.zero_()
        if self.slot_last_n_block is not None:
            self.slot_last_n_block.zero_()
        if self.slot_last_n_more is not None:
            self.slot_last_n_more.zero_()
        self.observe_steps.zero_()
        self.propose_steps.zero_()
        self._observe_hidden_rows_cpu = 0

        if self.core is not None and self.core.bridge is not None:
            if self._adapter_loaded and self._init_ema_snapshot is not None:
                # Preserve warm-loaded adapter EMA stats across vLLM profile_run/capture_model!
                mu0, var0, cnt0 = self._init_ema_snapshot
                self.core.bridge.ema_mu.copy_(mu0)
                self.core.bridge.ema_var.copy_(var0)
                self.core.bridge.ema_count.copy_(cnt0)
                if self.trainer is not None and self.trainer.shadow_bridge is not None:
                    self.trainer.shadow_bridge.ema_mu.copy_(mu0)
                    self.trainer.shadow_bridge.ema_var.copy_(var0)
                    self.trainer.shadow_bridge.ema_count.copy_(cnt0)
            else:
                self.core.bridge.ema_mu.zero_()
                self.core.bridge.ema_var.fill_(1.0)
                self.core.bridge.ema_count.zero_()
        if self._native is not None:
            self._native.reset_all()
            if self.core is not None:
                self._native.sync_adapter_from_core(self.core)

    @torch.no_grad()
    def _warmup_slot_ctx_hidden(
        self,
        slot_id: int,
        prompt_hidden: torch.Tensor | None,
        *,
        prompt_len: int | None = None,
    ) -> None:
        """Seed `slot_ctx_ring[slot_id]`, Two-Scale `slot_far_ring[slot_id]` (with int64 positions), and `slot_last_h[slot_id]`."""
        if (
            prompt_hidden is None
            or self.core is None
            or self.core.bridge is None
            or self.slot_last_h is None
        ):
            return
        ph = prompt_hidden.to(device=self.device, dtype=torch.float32)
        eff_d = int(self.core.bridge.target_dim)
        if ph.ndim == 1:
            ph = ph.unsqueeze(0)
        elif ph.ndim == 2 and ph.shape[-1] != eff_d and ph.shape[0] * ph.shape[1] == eff_d:
            ph = ph.reshape(1, eff_d)
        elif ph.ndim == 3 and ph.shape[-2] * ph.shape[-1] == eff_d:
            ph = ph.reshape(ph.shape[0], eff_d)
        if ph.ndim != 2 or ph.shape[-1] != eff_d or ph.shape[0] == 0:
            return
        ph = torch.nan_to_num(ph, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        self.slot_last_h[slot_id] = ph[-1].to(dtype=self.slot_last_h.dtype)
        if self.slot_has_h is not None:
            self.slot_has_h[slot_id] = True
        if self.slot_ctx_ring is not None and self.slot_ctx_ptr is not None and self.slot_ctx_len is not None:
            W_ctx = int(self.slot_ctx_ring.shape[1])
            tail_h = ph[-W_ctx:]  # [N_t, eff_d]
            n_t = int(tail_h.shape[0])
            u_tail = self.core.bridge.project_ctx(tail_h).to(dtype=self.dtype)
            self.slot_ctx_ring[slot_id].zero_()
            self.slot_ctx_ring[slot_id, :n_t] = u_tail
            self.slot_ctx_ptr[slot_id] = n_t & (W_ctx - 1)
            self.slot_ctx_len[slot_id] = n_t
        # Two-Scale Salient-Far prefill anchor selection (`Near-64 + Salient-Far-64`, safe up to pos=1,000,000+)
        if self.cfg.enable_two_scale_ctx and self.slot_far_ring is not None and self.slot_far_len is not None:
            W_far = int(self.slot_far_ring.shape[1])
            W_near = int(self.slot_ctx_ring.shape[1]) if self.slot_ctx_ring is not None else 0
            # Select salient anchors from the prefill body outside the near window (or full prefill if short)
            far_pool = ph[:-W_near] if ph.shape[0] > W_near else ph
            if far_pool.shape[0] > 0:
                anchors_h, rel_idx, sal_norms = OpaqueContextBridge.select_salient_far_anchors_with_meta(
                    far_pool, k_anchors=W_far
                )
                n_f = int(anchors_h.shape[0])
                u_far = self.core.bridge.project_ctx(anchors_h).to(dtype=self.dtype)
                self.slot_far_ring[slot_id].zero_()
                self.slot_far_ring[slot_id, :n_f] = u_far
                self.slot_far_len[slot_id] = n_f
                if self.slot_far_positions is not None:
                    if prompt_len is not None:
                        # Account for pre-frontier prompt hidden slice (length prompt_len - 1) starting at pos 0
                        base_pos = max(0, int(prompt_len) - int(ph.shape[0]) - (1 if int(ph.shape[0]) == int(prompt_len) - 1 else 0))
                    else:
                        base_pos = 0
                    self.slot_far_positions[slot_id].zero_()
                    self.slot_far_positions[slot_id, :n_f] = (rel_idx.to(device=self.device, dtype=torch.int64) + base_pos)
                if self.slot_far_salience is not None:
                    self.slot_far_salience[slot_id].fill_(-1.0)
                    self.slot_far_salience[slot_id, :n_f] = sal_norms.to(device=self.device, dtype=torch.float32)
                self._any_far_anchors_cpu = True
                self._far_ctx_updates += 1

    @torch.no_grad()
    def set_slot_rejected_hidden(
        self,
        slot_ids: torch.Tensor,
        h_rejected: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> None:
        """`DASH`-style carry (`arXiv:2612.38234`): stash target `h_t` at rejected position for next propose (zero sync)."""
        if not self.mounted or not self.is_tp_master or self.slot_rejected_h is None or self.slot_has_rejected_h is None:
            return
        s_raw = slot_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        valid = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        if mask is not None:
            m_t = mask.to(device=self.device, dtype=torch.bool).reshape(-1)
            if m_t.shape[0] == valid.shape[0]:
                valid = valid & m_t
        s = torch.where(valid, s_raw.clamp(0, self.cfg.max_slots - 1), self._slot_sink_t)
        hr = h_rejected.to(device=self.device, dtype=self.slot_rejected_h.dtype).reshape(s.shape[0], -1)
        if hr.shape[-1] != self.slot_rejected_h.shape[-1]:
            return
        self.slot_rejected_h[s] = torch.where(valid.view(-1, 1), hr, self.slot_rejected_h[s])
        self.slot_has_rejected_h[s] = torch.where(valid, torch.ones_like(valid), self.slot_has_rejected_h[s])
        self._dash_carry_calls += 1
        self._any_rejected_h_cpu = True

    def bind_slot_tenant(self, slot_id: int, tenant_id: str | None) -> None:
        """Bind a slot to a `tenant_id` for strict multi-tenant suffix & adapter isolation (`2612.26615`)."""
        if slot_id < 0 or slot_id >= self.cfg.max_slots:
            return
        if tenant_id is None:
            self._slot_tenants.pop(int(slot_id), None)
        else:
            self._slot_tenants[int(slot_id)] = str(tenant_id)

    def bind_slot_lora(self, slot_id: int, lora_id: Any | None) -> None:
        """Bind a slot to a normalized `lora_id` for concurrent per-LoRA online adaptation (`None` = base model)."""
        if slot_id < 0 or slot_id >= self.cfg.max_slots:
            return
        lid = normalize_lora_id(lora_id)
        if lid is None:
            self._slot_loras.pop(int(slot_id), None)
        else:
            self._slot_loras[int(slot_id)] = lid

    def resolve_slot_adapter_key(self, slot_id: int) -> str | None:
        """Resolve the online adapter-bank key for `slot_id` (`lora_id`, `(tenant_id, lora_id)`, or `team::lora=<id>`)."""
        sid = int(slot_id)
        if sid < 0 or sid >= self.cfg.max_slots:
            return None
        tid = self._slot_tenants.get(sid)
        lid = self._slot_loras.get(sid)
        return format_adapter_key(
            tid,
            lid,
            tenant_isolation_mode=str(self.cfg.tenant_isolation_mode),
            trusted_team_mode=bool(self.cfg.trusted_team_mode),
        )

    def resolve_slot_suffix_key(self, slot_id: int) -> str | None:
        """Resolve suffix-cache scope key for `slot_id` (isolating cross-LoRA and cross-tenant suffixes)."""
        sid = int(slot_id)
        if sid < 0 or sid >= self.cfg.max_slots:
            return None
        tid = self._slot_tenants.get(sid)
        lid = self._slot_loras.get(sid)
        if self.cfg.trusted_team_mode:
            return TenantIsolatedSuffixCache.make_scoped_key(tid, lid, trusted_team_mode=True)
        if tid is None:
            return None
        return TenantIsolatedSuffixCache.make_scoped_key(tid, lid, trusted_team_mode=False)

    @torch.no_grad()
    def reset_lora(self, lora_id: Any) -> int:
        """Purge all cached adapters, replay partitions, and suffix entries for `lora_id`."""
        lid = normalize_lora_id(lora_id)
        if lid is None:
            return 0
        owned_slots = [s for s, l in list(self._slot_loras.items()) if l == lid]
        for s in owned_slots:
            self._slot_loras.pop(s, None)
        if self.tenant_suffix_cache is not None:
            self.tenant_suffix_cache.clear_lora(lid)
        if self.trainer is not None:
            self.trainer.reset_lora(lid)
        return len(owned_slots)

    def bind_slot_prefix_hash(self, slot_id: int, prefix_hash: int | None) -> None:
        """Bind a slot to a `(tenant_id, prefix_hash)` shared-prefix scope for same-tenant repo sharing."""
        if slot_id < 0 or slot_id >= self.cfg.max_slots:
            return
        if prefix_hash is None:
            self._slot_prefix_hash.pop(int(slot_id), None)
        else:
            self._slot_prefix_hash[int(slot_id)] = int(prefix_hash) & 0xFFFFFFFF

    def bind_slot_far_kv_anchors(
        self,
        slot_id: int,
        k_anchors: torch.Tensor | None,
        v_anchors: torch.Tensor | None,
        *,
        positions: torch.Tensor | None = None,
    ) -> None:
        """`LEND` (`2612.45079`) / `Bifocal-Anchor` zero-copy bind of 1-head frozen target K/V anchors (`0 B` draft KV)."""
        if slot_id < 0 or slot_id >= self.cfg.max_slots:
            return
        if k_anchors is None or v_anchors is None:
            self._slot_far_kv_anchors.pop(int(slot_id), None)
            return
        self._slot_far_kv_anchors[int(slot_id)] = (k_anchors, v_anchors, positions)

    def set_kv_pressure(self, demoting: bool, *, k_cap: int | None = None) -> None:
        """Throttle UniSpec burst depth `K` when `ManifoldKV` enters burst demotion."""
        self.parallel_guard.set_kv_pressure(demoting, k_cap=k_cap)

    @torch.no_grad()
    def apply_flashlight_basis_fold(
        self,
        r_target: torch.Tensor,
        r_draft: torch.Tensor | None = None,
        *,
        source_block_scales: torch.Tensor | None = None,
    ) -> bool:
        """Fold `FLASHLight` (`2612.46042`) quantized-target rotation `R_T` into live + shadow bridges (`0` extra FLOPs)."""
        if not self.mounted or self.core is None or self.core.bridge is None:
            return False
        ok = self.core.bridge.fold_target_rotation(r_target, r_draft, source_block_scales=source_block_scales)
        if ok:
            if self.trainer is not None and self.trainer.shadow_bridge is not None:
                self.trainer.shadow_bridge.fold_target_rotation(r_target, r_draft, source_block_scales=source_block_scales)
            self._native_ema_dirty = True
        return ok

    @torch.no_grad()
    def reset_tenant(self, tenant_id: str) -> int:
        """Cryptographically purge all slots, suffix history, and online adapters for `tenant_id` (`2612.26615`)."""
        tid = str(tenant_id)
        owned_slots = [s for s, t in list(self._slot_tenants.items()) if t == tid]
        for s in owned_slots:
            self._slot_tenants.pop(s, None)
        if owned_slots and self.mounted and self.is_tp_master:
            s_t = torch.tensor(owned_slots, dtype=torch.int32, device=self.device)
            self.on_finish(s_t)
        if self.tenant_suffix_cache is not None:
            self.tenant_suffix_cache.clear_tenant(tid)
        self.parallel_guard.clear_session(tid)
        if self.trainer is not None:
            self.trainer.reset_tenant(tid)
        return len(owned_slots)

    def check_poisoning_watchdog(
        self,
        alpha_ema_override: float | None = None,
        *,
        day0_floor: float | None = None,
    ) -> bool:
        """Run live poisoning watchdog check; reverts to LKG + activates cooldown if acceptance collapsed."""
        if not self.mounted or not self.is_tp_master or self.trainer is None:
            return False
        if alpha_ema_override is not None:
            val = float(alpha_ema_override)
        elif self.alpha_ema is not None:
            val = float(self.alpha_ema.item())
        else:
            return False
        self._hud_alpha_ema_cpu = val
        return bool(self.trainer.check_poisoning_watchdog(val, day0_floor=day0_floor))

    @torch.no_grad()
    def warmup_prompt(
        self,
        slot_id: int,
        prompt_ids: torch.Tensor,  # [P] int32/int64
        *,
        prompt_hidden: torch.Tensor | None = None,  # optional [P_h, D] or [P_h, n_taps, D]
    ) -> None:
        """Bounded cold-slot prompt warmup protecting 128k prefix-cache TTFT:
          - Feeds `prompt_ids[-history_window:]` into Tier-1 suffix ring (<5 µs)
          - Feeds `prompt_ids[-prompt_s2_warmup_tokens:]` into S2 `committed_state` (<0.25 ms)
          - Optionally seeds `slot_ctx_ring` with tail-`W_h` prefill hidden states
        Never ingests into online training or EMA (avoids BOS/prompt attention-sink outliers).
        """
        if not self.mounted or not self.is_tp_master or slot_id < 0 or slot_id >= self.cfg.max_slots:
            return
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None
        p = prompt_ids.to(device=self.device, dtype=torch.int32).reshape(-1)
        if p.numel() == 0:
            return
        # Collapse long consecutive runs (>=8 identical tokens, e.g. 256-1024 VLM <image_soft_token>/<|image_pad|>)
        # only on long prompts (>256 tokens) so normal text prompts incur ZERO host-device syncs!
        if p.numel() > 256:
            vals, counts = torch.unique_consecutive(p, return_counts=True)
            if int(counts.max().item()) >= 8:
                capped = torch.where(counts >= 8, torch.ones_like(counts), counts)
                p = torch.repeat_interleave(vals, capped)
        s = torch.tensor([slot_id], device=self.device, dtype=torch.long)
        self.tier1.reset_slots(s)
        self.tier1.append_tokens(s, p[-self.cfg.history_window :].unsqueeze(0))
        self.committed_state[slot_id].zero_()
        self.committed_z[slot_id].zero_()
        if self.pending_neural_toks is not None and self.pending_neural_len is not None:
            self.pending_neural_toks[slot_id].fill_(-1)
            self.pending_neural_len[slot_id] = 0
        if self.slot_lookup_level is not None:
            self.slot_lookup_level[slot_id] = 0
        if self.slot_last_n_block is not None:
            self.slot_last_n_block[slot_id] = 0
        if self.slot_last_n_more is not None:
            self.slot_last_n_more[slot_id] = 0
        if self.slot_cur_pos is not None:
            self.slot_cur_pos[slot_id] = int(p.numel())
        if prompt_hidden is not None:
            self._warmup_slot_ctx_hidden(slot_id, prompt_hidden, prompt_len=int(p.numel()))
        if self.tenant_suffix_cache is not None:
            tail_list = p[-self.cfg.history_window :].detach().cpu().tolist()
            self._slot_tail_cpu[int(slot_id)] = tail_list[-8:]
            tid_slot = self.resolve_slot_suffix_key(int(slot_id))
            if tid_slot is not None and len(tail_list) >= 2:
                ph_slot = self._slot_prefix_hash.get(int(slot_id))
                if ph_slot is None and len(tail_list) >= 8:
                    ph_slot = TenantIsolatedSuffixCache.prefix_hash_for_tokens(tail_list[:64])
                    self._slot_prefix_hash[int(slot_id)] = ph_slot
                self.tenant_suffix_cache.ingest(tid_slot, tail_list, prefix_hash=ph_slot)
        # Lift legacy 36-token neural prompt clamp to configurable 512-1024 tokens!
        s2_cap = max(1, min(int(self.cfg.prompt_s2_warmup_tokens), int(self.cfg.prompt_s2_warmup_max)))
        tail = p[-s2_cap:].unsqueeze(0)
        if self._native is not None:
            s_i32 = torch.tensor([slot_id], device=self.device, dtype=torch.int32)
            self._native.reset_slots_dev(s_i32)
            t_len = int(tail.shape[1])
            step_t = max(1, min(int(self._native.max_t), 8))
            for pos in range(0, t_len, step_t):
                chunk = tail[:, pos : pos + step_t].contiguous()
                self._native.observe_dev(s_i32, chunk, None)
            if (
                self.cfg.enable_prefill_ridge_warmstart
                and prompt_hidden is not None
                and self.core.bridge is not None
                and not self._adapter_loaded
                and int(self.core.bridge.ridge_n_obs.item()) == 0
            ):
                # Closed-form prefill Ridge warm-start on tail tokens (eliminates 256-step cold dead zone!)
                z_seq_r, _ = self.core.advance_state_tokens(self.committed_state[s], tail)
                self._maybe_fit_prefill_ridge(prompt_hidden, tail[0], z_seq_r[0])
            return
        # Chunked scan over up to 512-1024 prompt tokens so VRAM stays bounded
        st_cur = self.committed_state[s]
        z_chunks: list[torch.Tensor] = []
        t_len = int(tail.shape[1])
        for pos in range(0, t_len, 256):
            z_c, st_cur = self.core.advance_state_tokens(st_cur, tail[:, pos : pos + 256])
            z_chunks.append(z_c)
        z_seq = torch.cat(z_chunks, dim=1) if len(z_chunks) > 1 else z_chunks[0]
        self.committed_state[slot_id] = st_cur[0]
        self.committed_z[slot_id] = z_seq[0, -1, :]
        if (
            self.cfg.enable_prefill_ridge_warmstart
            and prompt_hidden is not None
            and self.core.bridge is not None
            and not self._adapter_loaded
            and int(self.core.bridge.ridge_n_obs.item()) == 0
        ):
            self._maybe_fit_prefill_ridge(prompt_hidden, tail[0], z_seq[0])

    @torch.no_grad()
    def _maybe_fit_prefill_ridge(
        self,
        prompt_hidden: torch.Tensor,
        tail_toks: torch.Tensor,  # [L]
        z_tail: torch.Tensor,     # [L, d_u]
    ) -> bool:
        """Fit closed-form prefill Ridge warm-start mapping `h_{t} -> E_phi(tok_{t+1}) - z_t`."""
        if self.core is None or self.core.bridge is None:
            return False
        L = int(tail_toks.shape[0])
        if L < 6 or prompt_hidden.shape[0] < 6:
            return False
        ph = prompt_hidden.to(device=self.device, dtype=torch.float32)
        eff_d = int(self.core.bridge.target_dim)
        if ph.ndim == 3 and ph.shape[-2] * ph.shape[-1] == eff_d:
            ph = ph.reshape(ph.shape[0], eff_d)
        if ph.ndim != 2 or ph.shape[-1] != eff_d:
            return False
        n = min(int(ph.shape[0]), L) - 1
        if n < 4:
            return False
        h_in = ph[-(n + 1) : -1]
        z_in = z_tail[-(n + 1) : -1].float()
        e_next = self.core.lookup_token_embed(tail_toks[-n:].clamp(min=0)).float()
        delta_z = e_next - z_in
        ok = self.core.bridge.fit_prefill_ridge(h_in, delta_z)
        if ok:
            self._ridge_fits += 1
            if self.trainer is not None and self.trainer.shadow_bridge is not None:
                self.trainer.shadow_bridge.fc2.weight.data.copy_(self.core.bridge.fc2.weight.data)
                self.trainer.shadow_bridge.ema_mu.copy_(self.core.bridge.ema_mu)
                self.trainer.shadow_bridge.ema_var.copy_(self.core.bridge.ema_var)
                self.trainer.shadow_bridge.ema_count.copy_(self.core.bridge.ema_count)
                self.trainer.shadow_bridge.ridge_n_obs.copy_(self.core.bridge.ridge_n_obs)
            self._native_ema_dirty = True
        return ok

    @torch.no_grad()
    def warmup_prompts_batch(
        self,
        slot_ids: list[int],
        prompts: list[torch.Tensor],
        *,
        prompt_hiddens: Sequence[torch.Tensor | None] | None = None,
    ) -> None:
        """Batched cold-slot prompt warmup: warms all B_cold requests in <=6 batched GPU calls (~2.5 ms for B=64)."""
        if not self.mounted or not self.is_tp_master or not slot_ids:
            return
        if len(slot_ids) == 1:
            ph0 = prompt_hiddens[0] if (prompt_hiddens is not None and len(prompt_hiddens) > 0) else None
            self.warmup_prompt(slot_ids[0], prompts[0], prompt_hidden=ph0)
            return
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None

        valid_sids: list[int] = []
        tails: list[torch.Tensor] = []
        hist_tails: list[torch.Tensor] = []
        valid_phs: list[torch.Tensor | None] = []
        s2_cap = max(1, min(int(self.cfg.prompt_s2_warmup_tokens), int(self.cfg.prompt_s2_warmup_max)))
        hist_win = int(self.cfg.history_window)

        for idx_p, (sid, p_raw) in enumerate(zip(slot_ids, prompts)):
            if sid < 0 or sid >= self.cfg.max_slots:
                continue
            p = p_raw.to(device=self.device, dtype=torch.int32).reshape(-1)
            if p.numel() == 0:
                continue
            if p.numel() > 256:
                vals, counts = torch.unique_consecutive(p, return_counts=True)
                if int(counts.max().item()) >= 8:
                    capped = torch.where(counts >= 8, torch.ones_like(counts), counts)
                    p = torch.repeat_interleave(vals, capped)
            if self.slot_cur_pos is not None:
                self.slot_cur_pos[sid] = int(p.numel())
            ph_i = prompt_hiddens[idx_p] if (prompt_hiddens is not None and idx_p < len(prompt_hiddens)) else None
            if ph_i is not None:
                self._warmup_slot_ctx_hidden(sid, ph_i, prompt_len=int(p.numel()))
            valid_sids.append(sid)
            tails.append(p[-s2_cap:])
            hist_tails.append(p[-hist_win:])
            valid_phs.append(ph_i)

        if not valid_sids:
            return

        B_c = len(valid_sids)
        max_t = max(int(t.numel()) for t in tails)
        s_long = torch.tensor(valid_sids, device=self.device, dtype=torch.long)

        # Single batched Tier-1 reset + append (eliminates B per-slot CUDA launches!)
        self.tier1.reset_slots(s_long)
        max_h = max(int(ht.numel()) for ht in hist_tails)
        padded_hist = torch.full((B_c, max_h), -1, device=self.device, dtype=torch.int32)
        for i, ht in enumerate(hist_tails):
            padded_hist[i, : int(ht.numel())] = ht
        self.tier1.append_tokens(s_long, padded_hist)

        # Single batched CPU copy for per-tenant suffix cache (instead of B separate GPU->CPU syncs!)
        if self.tenant_suffix_cache is not None:
            hist_cpu = padded_hist.detach().cpu().tolist()
            for i, sid in enumerate(valid_sids):
                ht_len = int(hist_tails[i].numel())
                row_list = hist_cpu[i][:ht_len]
                self._slot_tail_cpu[int(sid)] = row_list[-8:]
                tid_slot = self.resolve_slot_suffix_key(int(sid))
                if tid_slot is not None and len(row_list) >= 2:
                    ph_slot = self._slot_prefix_hash.get(int(sid))
                    if ph_slot is None and len(row_list) >= 8:
                        ph_slot = TenantIsolatedSuffixCache.prefix_hash_for_tokens(row_list[:64])
                        self._slot_prefix_hash[int(sid)] = ph_slot
                    self.tenant_suffix_cache.ingest(tid_slot, row_list, prefix_hash=ph_slot)
        self.committed_state[s_long] = 0
        self.committed_z[s_long] = 0
        if self.pending_neural_toks is not None and self.pending_neural_len is not None:
            self.pending_neural_toks[s_long] = -1
            self.pending_neural_len[s_long] = 0

        padded = torch.full((B_c, max_t), -1, device=self.device, dtype=torch.int32)
        for i, t in enumerate(tails):
            padded[i, : int(t.numel())] = t

        need_ridge = (
            self.cfg.enable_prefill_ridge_warmstart
            and self.core.bridge is not None
            and not self._adapter_loaded
            and any(ph is not None for ph in valid_phs)
            and int(self.core.bridge.ridge_n_obs.item()) == 0
        )

        if self._native is not None:
            s_i32 = s_long.to(dtype=torch.int32)
            self._native.reset_slots_dev(s_i32)
            step_t = max(1, min(int(self._native.max_t), 8))
            for pos in range(0, max_t, step_t):
                chunk = padded[:, pos : pos + step_t].contiguous()
                self._native.observe_dev(s_i32, chunk, None)
            if need_ridge:
                # Fit closed-form turn-0 prefill Ridge on the first eligible prompt in the cold batch!
                for i_r, (t_r, ph_r) in enumerate(zip(tails, valid_phs)):
                    if ph_r is not None and int(t_r.numel()) >= 6 and int(ph_r.shape[0]) >= 6:
                        z_r, _ = self.core.advance_state_tokens(
                            torch.zeros((1, self.cfg.core.n_layers, self.cfg.core.d_u), device=self.device, dtype=self.dtype),
                            t_r.unsqueeze(0),
                        )
                        if self._maybe_fit_prefill_ridge(ph_r, t_r, z_r[0]):
                            break
            return

        st_cur = self.committed_state[s_long]
        z_chunks_b: list[torch.Tensor] = []
        for pos in range(0, max_t, 256):
            z_seq, st_cur = self.core.advance_state_tokens(st_cur, padded[:, pos : pos + 256])
            if need_ridge:
                z_chunks_b.append(z_seq)
            z_last = z_seq[:, -1, :]
        self.committed_state[s_long] = st_cur
        self.committed_z[s_long] = z_last
        if need_ridge and z_chunks_b:
            z_all_b = torch.cat(z_chunks_b, dim=1) if len(z_chunks_b) > 1 else z_chunks_b[0]
            for i_r, (t_r, ph_r) in enumerate(zip(tails, valid_phs)):
                lt = int(t_r.numel())
                if ph_r is not None and lt >= 6 and int(ph_r.shape[0]) >= 6:
                    if self._maybe_fit_prefill_ridge(ph_r, t_r, z_all_b[i_r, :lt]):
                        break

    @torch.no_grad()
    def _update_alpha_ema_gpu(self, acc_rate: torch.Tensor, has_any: torch.Tensor) -> None:
        """Zero-sync, CUDA-graphable alpha_ema update (preserves exact 0.95 decay contract)."""
        assert self.alpha_ema is not None
        new_ema = self.alpha_ema * 0.95 + acc_rate * 0.05
        self.alpha_ema.copy_(torch.where(has_any, new_ema, self.alpha_ema))
        if self.alpha_ema_obs_count is not None:
            self.alpha_ema_obs_count.add_(has_any.to(torch.int64))

    def _observe_core_body(
        self,
        slot_ids: torch.Tensor,          # [B] int64/int32 (-1 padded)
        toks: torch.Tensor,              # [B, T] int32 (-1 padded)
        acc_mask: torch.Tensor,          # [B] fp32 (-1.0 for ignored)
        h_in: torch.Tensor | None,       # [B, D] fp32 (or None)
        has_h_flag: torch.Tensor | None, # [1] bool (or None -> True when h_in is not None)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Pure-GPU, zero-sync, CUDA-graphable body of `observe()`."""
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.slot_has_h is not None
        assert self.alpha_ema is not None and self.observe_steps is not None

        B, T = toks.shape
        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)  # [B] bool
        s = torch.where(valid_slot, s_raw.clamp(0, self.cfg.max_slots - 1), self._slot_sink_t)

        prev_z0 = self.committed_z[s]  # [B, d_u]
        prev_h = self.slot_last_h[s].clone() if (self.slot_last_h is not None) else None

        st_in = self.committed_state[s]  # [B, n_layers, d_u]
        h_gru_delta = (
            self.core.bridge.project_gru_input(prev_h)
            if (self.core.bridge is not None and prev_h is not None)
            else None
        )
        z_seq, st_out = self.core.advance_state_tokens(st_in, toks, h_in_delta=h_gru_delta)  # z_seq: [B, T, d_u]
        has_any_tok = (toks >= 0).any(dim=1)
        upd_slot = valid_slot & has_any_tok
        self.committed_state[s] = torch.where(upd_slot.view(B, 1, 1), st_out, st_in)
        self.committed_z[s] = torch.where(upd_slot.view(B, 1), z_seq[:, -1, :], prev_z0)

        am = acc_mask.to(device=self.device, dtype=torch.float32)
        valid_am = am >= 0.0
        denom = valid_am.sum()
        has_any = denom > 0
        acc_rate = torch.where(valid_am, am, torch.zeros_like(am)).sum() / denom.clamp(min=1.0)
        self._update_alpha_ema_gpu(acc_rate, has_any)
        if self.slot_alpha_ema is not None:
            upd_sa = valid_slot & valid_am
            cur_sa = self.slot_alpha_ema[s]
            nxt_sa = cur_sa * 0.75 + am.clamp(0.0, 1.0) * 0.25
            self.slot_alpha_ema[s] = torch.where(upd_sa, nxt_sa, cur_sa)
        self.observe_steps.add_(1)

        if T == 1:
            z_steps = prev_z0.unsqueeze(1)
        else:
            z_steps = torch.cat([prev_z0.unsqueeze(1), z_seq[:, :-1, :]], dim=1)
        toks_for_train = torch.where(valid_slot.view(B, 1), toks, torch.full_like(toks, -1))

        if h_in is not None and self.slot_last_h is not None:
            h_f = h_in.to(device=self.device, dtype=torch.float32)
            if has_h_flag is not None:
                upd_h = valid_slot & has_h_flag.expand(B)
            else:
                upd_h = valid_slot
            self.slot_last_h[s] = torch.where(upd_h.view(B, 1), h_f.to(dtype=self.slot_last_h.dtype), self.slot_last_h[s])
            self.slot_has_h[s] = torch.where(upd_h, torch.ones_like(upd_h), self.slot_has_h[s])
            if self.core.bridge is not None:
                self.core.bridge.update_ema(h_f, valid_mask=upd_h)

        return z_steps, toks_for_train, prev_h

    def _get_or_capture_observe_graph(self, B_bucket: int, T: int) -> dict[str, Any]:
        key = (int(B_bucket), int(T))
        entry = self._obs_cg_pool.get(key)
        if entry is not None:
            return entry

        assert self.core is not None and self.observe_steps is not None
        dev = self.device
        D = int(self.slot_last_h.shape[1]) if self.slot_last_h is not None else 0

        if self.trainer is not None:
            self.trainer.wait_idle()
        with torch.inference_mode(False):
            with torch.no_grad():
                cg_slots = torch.full((B_bucket,), -1, device=dev, dtype=torch.int32)
                cg_toks = torch.full((B_bucket, T), -1, device=dev, dtype=torch.int32)
                cg_acc = torch.full((B_bucket,), -1.0, device=dev, dtype=torch.float32)
                cg_h = torch.zeros((B_bucket, D), device=dev, dtype=torch.float32) if D > 0 else None
                cg_has_h = torch.zeros((1,), device=dev, dtype=torch.bool) if D > 0 else None

                saved_obs_steps = self.observe_steps.clone()
                _ = self._observe_core_body(cg_slots, cg_toks, cg_acc, cg_h, cg_has_h)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._cg_mem_pool):
                    cg_z_steps, cg_toks_train, cg_prev_h = self._observe_core_body(
                        cg_slots, cg_toks, cg_acc, cg_h, cg_has_h
                    )
                self.observe_steps.copy_(saved_obs_steps)

        self.obs_graph_capture_count += 1
        entry = {
            "graph": g,
            "slots": cg_slots,
            "toks": cg_toks,
            "acc": cg_acc,
            "h": cg_h,
            "has_h": cg_has_h,
            "z_steps": cg_z_steps,
            "toks_train": cg_toks_train,
            "prev_h": cg_prev_h,
        }
        self._obs_cg_pool[key] = entry
        return entry

    def _lazy_flush_enabled(self) -> bool:
        if self.cfg.enable_lazy_neural_flush is not None:
            return bool(self.cfg.enable_lazy_neural_flush)
        # Preserve strict 0-host-sync CUDA-graph contract on CUDA (both PyTorch graphs and native CUDA batch graphs)
        return not (self.device.type == "cuda" and (self.cfg.enable_cuda_graphs or self._native is not None))

    @torch.no_grad()
    def _queue_pending_neural(self, s_idx: torch.Tensor, toks: torch.Tensor, valid_slot: torch.Tensor) -> None:
        """Append `[B, T]` committed tokens into the pre-allocated `[max_slots, 32]` lazy queue (0 cudaMalloc)."""
        if self.pending_neural_toks is None or self.pending_neural_len is None:
            return
        B, T = toks.shape
        if B == 0 or T == 0:
            return
        if T >= 32:
            tail = toks[:, -32:]
            new_l = (tail >= 0).sum(dim=1).to(torch.int32)
            self.pending_neural_toks[s_idx] = torch.where(valid_slot.view(B, 1), tail, self.pending_neural_toks[s_idx])
            self.pending_neural_len[s_idx] = torch.where(valid_slot, new_l, self.pending_neural_len[s_idx])
            return
        cur = self.pending_neural_toks[s_idx]  # [B, 32]
        n_valid = (toks >= 0).sum(dim=1).to(torch.long)
        n_valid = torch.where(valid_slot, n_valid, torch.zeros_like(n_valid))
        base_idx = self._pending_arange + n_valid.unsqueeze(1)  # [B, 32]
        in_old = base_idx < 32
        old_vals = cur.gather(1, base_idx.clamp(max=31))
        new_pos = (base_idx - 32).clamp(0, T - 1)
        new_vals = toks.gather(1, new_pos)
        self.pending_neural_toks[s_idx] = torch.where(in_old, old_vals, new_vals)
        self.pending_neural_len[s_idx] = (self.pending_neural_len[s_idx] + n_valid.to(torch.int32)).clamp(max=32)

    @torch.no_grad()
    def _flush_pending_neural(self, sel_s: torch.Tensor) -> None:
        """Catch up neural GRU state on any slots that skipped observe() during Tier-1 bursts."""
        if (
            self.pending_neural_toks is None
            or self.pending_neural_len is None
            or self.core is None
            or self.committed_state is None
            or self.committed_z is None
            or sel_s.numel() == 0
        ):
            return
        if not self._lazy_flush_enabled():
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        lens = self.pending_neural_len[sel_s]
        if not bool((lens > 0).any().item()):
            return
        need_mask = lens > 0
        s_flush = sel_s[need_mask]
        max_len = int(lens[need_mask].max().item())
        if max_len <= 0:
            return
        toks_flush = self.pending_neural_toks[s_flush, 32 - max_len :]  # [B_f, max_len] right-aligned
        if self._native is not None and int(s_flush.shape[0]) <= self._native.max_b:
            s_i32 = s_flush.to(device=self.device, dtype=torch.int32).contiguous()
            step_t = max(1, min(6, self._native.max_t))
            for pos in range(0, max_len, step_t):
                chunk = toks_flush[:, pos : pos + step_t].contiguous()
                self._native.observe_dev(s_i32, chunk, None)
        else:
            st = self.committed_state[s_flush]
            z_seq, st_out = self.core.advance_state_tokens(st, toks_flush)
            self.committed_state[s_flush] = st_out
            self.committed_z[s_flush] = z_seq[:, -1, :]
        self.pending_neural_toks[s_flush] = -1
        self.pending_neural_len[s_flush] = 0

    @torch.no_grad()
    def _unpack_observe_hidden(
        self,
        hidden: torch.Tensor | None,
        toks: torch.Tensor,         # [B, T] int32
        valid_slot: torch.Tensor,   # [B] bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Normalize `[B, D]`, `[B, n_taps, D]`, `[B, T_h, D]`, or `[B, T_h, n_taps, D]` hidden states.

        Returns `(h_frontier: fp32[B, eff_D], h_seq: fp32[B, T_h, eff_D], h_seq_valid: bool[B, T_h])`
        with ZERO host syncs. When `T_h > 1`, `h_frontier` selects each row's LAST valid accepted
        position (never a right-padded `-1` slot!).
        """
        if hidden is None or self.slot_last_h is None:
            return None, None, None
        B, T = int(toks.shape[0]), int(toks.shape[1])
        eff_d = int(self.slot_last_h.shape[1])
        hf = hidden.to(device=self.device, dtype=torch.float32)
        if hf.ndim == 4 and hf.shape[-2] * hf.shape[-1] == eff_d:
            hf = hf.reshape(B, hf.shape[1], eff_d)
        elif hf.ndim == 3 and hf.shape[-2] * hf.shape[-1] == eff_d and (hf.shape[1] != T or self.core is not None and self.core.bridge is not None and self.core.bridge.num_taps == hf.shape[1] and hf.shape[2] != eff_d):
            hf = hf.reshape(B, eff_d)
        elif hf.ndim == 1 and eff_d == hf.shape[0] and B == 1:
            hf = hf.unsqueeze(0)

        if hf.ndim == 2:
            return hf, hf.unsqueeze(1), valid_slot.unsqueeze(1)
        if hf.ndim == 3:
            T_h = int(hf.shape[1])
            if T_h == T:
                seq_v = valid_slot.unsqueeze(1) & (toks >= 0)
            elif T_h > T:
                hf = hf[:, -T:, :]
                T_h = T
                seq_v = valid_slot.unsqueeze(1) & (toks >= 0)
            else:
                seq_v = valid_slot.unsqueeze(1) & (toks[:, :T_h] >= 0)
            pos_grid = torch.arange(T_h, device=self.device, dtype=torch.long).unsqueeze(0)
            last_idx = torch.where(seq_v, pos_grid, torch.zeros_like(pos_grid)).max(dim=1).values
            b_idx = torch.arange(B, device=self.device, dtype=torch.long)
            h_front = hf[b_idx, last_idx, :]
            return h_front, hf, seq_v
        raise ValueError(f"Unsupported hidden shape {tuple(hidden.shape)} for eff_hidden_dim={eff_d}")

    @torch.no_grad()
    def _push_hidden_seq_to_ctx_ring(
        self,
        s_idx: torch.Tensor,        # [B] long (invalid rows mapped to _slot_sink or out of [0, max_slots))
        h_seq: torch.Tensor | None, # [B, T_h, eff_D]
        seq_valid: torch.Tensor | None,  # [B, T_h] bool
        *,
        u_all_pre: torch.Tensor | None = None,
        sal_pre: torch.Tensor | None = None,
    ) -> None:
        """Push all `T_h` valid accepted hidden states chronologically into `slot_ctx_ring` (zero sync)."""
        if (
            (h_seq is None and u_all_pre is None)
            or seq_valid is None
            or self.core is None
            or self.core.bridge is None
            or self.slot_ctx_ring is None
            or self.slot_ctx_ptr is None
            or self.slot_ctx_len is None
        ):
            return
        if u_all_pre is not None:
            u_all = u_all_pre.to(dtype=self.dtype)
        else:
            assert h_seq is not None
            u_all = self.core.bridge.project_ctx(h_seq).to(dtype=self.dtype)  # [B, T_h, ctx_dim]
        B, T_h, ctx_dim = int(u_all.shape[0]), int(u_all.shape[1]), int(u_all.shape[2])
        W_ctx = int(self.slot_ctx_ring.shape[1])
        do_far = bool(
            self.cfg.enable_two_scale_ctx
            and self.slot_far_ring is not None
            and self.slot_far_len is not None
            and self.slot_far_salience is not None
            and self.slot_far_positions is not None
        )

        if _HAS_TRITON and self.device.type == "cuda" and T_h <= 16:
            if do_far:
                if sal_pre is not None:
                    sal_t = sal_pre.to(device=self.device, dtype=torch.float32).contiguous()
                else:
                    assert h_seq is not None
                    hf_raw = h_seq.detach().float()
                    finite_tok = torch.isfinite(hf_raw).all(dim=-1)
                    hf = torch.where(finite_tok.unsqueeze(-1), hf_raw.clamp(-1e4, 1e4), torch.zeros_like(hf_raw))
                    mu = self.core.bridge.ema_mu.view(1, 1, -1)
                    sal_t = (hf - mu).norm(dim=-1)
                    sal_t = torch.where(seq_valid.to(torch.bool) & finite_tok, sal_t, torch.full_like(sal_t, -1.0)).contiguous()
            else:
                sal_t = u_all
            u_c = u_all if u_all.is_contiguous() else u_all.contiguous()
            s_in = s_idx if s_idx.is_contiguous() else s_idx.contiguous()
            sv_i8 = seq_valid.to(device=self.device, dtype=torch.int8).contiguous()
            W_far = int(self.slot_far_ring.shape[1]) if (do_far and self.slot_far_ring is not None) else 1
            BLOCK_C = max(16, 1 << (ctx_dim - 1).bit_length())
            BLOCK_F = max(16, 1 << (W_far - 1).bit_length())
            _ctx_ring_push_and_far_kernel[(B,)](
                s_in,
                u_c,
                sv_i8,
                sal_t,
                self.slot_ctx_ring,
                self.slot_ctx_ptr,
                self.slot_ctx_len,
                self.slot_far_ring if self.slot_far_ring is not None else self.slot_ctx_ring,
                self.slot_far_len if self.slot_far_len is not None else self.slot_ctx_len,
                self.slot_far_salience if self.slot_far_salience is not None else sal_t,
                self.slot_far_positions if self.slot_far_positions is not None else s_in,
                self.slot_cur_pos if self.slot_cur_pos is not None else s_in,
                int(u_c.stride(1)),
                MAX_SLOTS=self.cfg.max_slots,
                T_H=T_h,
                W_CTX=W_ctx,
                CTX_DIM=ctx_dim,
                BLOCK_C=BLOCK_C,
                DO_FAR=(1 if do_far else 0),
                W_FAR=W_far,
                BLOCK_F=BLOCK_F,
                HAS_CUR_POS=(1 if self.slot_cur_pos is not None else 0),
            )
            if do_far:
                self._any_far_anchors_cpu = True
                self._far_ctx_updates += 1
            return

        w_mask = W_ctx - 1
        sv_bool = seq_valid.to(device=self.device, dtype=torch.bool)
        for t in range(T_h):
            vt = sv_bool[:, t]
            ptrs = self.slot_ctx_ptr[s_idx].long()
            cur_ring = self.slot_ctx_ring[s_idx, ptrs]
            self.slot_ctx_ring[s_idx, ptrs] = torch.where(vt.view(B, 1), u_all[:, t, :], cur_ring)
            self.slot_ctx_ptr[s_idx] = torch.where(vt, (self.slot_ctx_ptr[s_idx] + 1) & w_mask, self.slot_ctx_ptr[s_idx])
            self.slot_ctx_len[s_idx] = torch.where(
                vt, (self.slot_ctx_len[s_idx] + 1).clamp(max=W_ctx), self.slot_ctx_len[s_idx]
            )
        # Two-Scale Salient-Far live retention across 100+ turns (100% pure-GPU, zero sync, safe up to pos=1M+!)
        if do_far:
            assert self.slot_far_ring is not None and self.slot_far_len is not None
            assert self.slot_far_salience is not None and self.slot_far_positions is not None
            if sal_pre is not None:
                sal = sal_pre.to(device=self.device, dtype=torch.float32)
            else:
                assert h_seq is not None
                hf_raw = h_seq.detach().float()
                finite_tok = torch.isfinite(hf_raw).all(dim=-1)  # [B, T_h] — reject NaN/Inf tokens from far-anchor promotion!
                hf = torch.where(finite_tok.unsqueeze(-1), hf_raw.clamp(-1e4, 1e4), torch.zeros_like(hf_raw))
                mu = self.core.bridge.ema_mu.view(1, 1, -1)
                sal = (hf - mu).norm(dim=-1)  # [B, T_h]
                sal = torch.where(sv_bool & finite_tok, sal, torch.full_like(sal, -1.0))
            best_sal, best_t = sal.max(dim=1)  # [B]
            b_ar = torch.arange(B, device=self.device, dtype=torch.long)
            best_u = u_all[b_ar, best_t, :]  # [B, ctx_dim]
            has_best = best_sal >= 0.0

            W_far = int(self.slot_far_ring.shape[1])
            cur_flen = self.slot_far_len[s_idx]  # [B] int32
            cur_sals = self.slot_far_salience[s_idx]  # [B, W_far]
            min_sal, min_idx = cur_sals.min(dim=1)  # [B]
            not_full = cur_flen < W_far
            write_idx = torch.where(not_full, cur_flen.long(), min_idx.long()).clamp(0, W_far - 1)
            do_write = has_best & (not_full | (best_sal > min_sal))

            cur_far_vec = self.slot_far_ring[s_idx, write_idx]
            self.slot_far_ring[s_idx, write_idx] = torch.where(do_write.view(B, 1), best_u, cur_far_vec)
            cur_far_s = self.slot_far_salience[s_idx, write_idx]
            self.slot_far_salience[s_idx, write_idx] = torch.where(do_write, best_sal, cur_far_s)
            if self.slot_cur_pos is not None:
                cur_far_p = self.slot_far_positions[s_idx, write_idx]
                self.slot_far_positions[s_idx, write_idx] = torch.where(
                    do_write, self.slot_cur_pos[s_idx], cur_far_p
                )
            self.slot_far_len[s_idx] = torch.where(
                do_write & not_full, (cur_flen + 1).clamp(max=W_far), cur_flen
            )
            self._any_far_anchors_cpu = True
            self._far_ctx_updates += 1

    @torch.no_grad()
    def _update_slot_telemetry_and_ramp(
        self,
        s_idx: torch.Tensor,
        valid_slot: torch.Tensor,
        toks: torch.Tensor,
        target_topk_logprobs: torch.Tensor | None,
    ) -> None:
        """Update per-slot live verifier entropy/margin and dynamic copy-lookup ramp level (zero sync)."""
        if target_topk_logprobs is not None and self.slot_last_entropy is not None and self.slot_last_margin is not None:
            ent, margin = compute_frontier_entropy_and_margin(target_topk_logprobs.to(device=self.device))
            if ent.shape[0] == s_idx.shape[0]:
                upd_e = valid_slot & (ent >= 0.0)
                self.slot_last_entropy[s_idx] = torch.where(upd_e, ent, self.slot_last_entropy[s_idx])
                upd_m = valid_slot & (margin >= 0.0)
                self.slot_last_margin[s_idx] = torch.where(upd_m, margin, self.slot_last_margin[s_idx])

        if (
            self._any_dynamic_burst_active
            and self.slot_lookup_level is not None
            and self.slot_last_n_block is not None
            and self.slot_last_n_more is not None
        ):
            n_block = self.slot_last_n_block[s_idx]
            n_more = self.slot_last_n_more[s_idx]
            has_burst = valid_slot & (n_block > 0)
            n_emitted = (toks >= 0).sum(dim=1).to(torch.int32)
            n_acc = (n_emitted - 1).clamp(min=0)
            more_hits = (n_acc - n_block).clamp(min=0)
            lvl = self.slot_lookup_level[s_idx]
            max_lvl = max(0, int(self._lookup_steps_lut.numel()) - 1)
            ramp = max(1, int(self.cfg.copy_lookup_ramp))

            # Map n_more to used level index in configurable `lookup_steps` (zero sync)
            used = torch.searchsorted(self._lookup_steps_lut, n_more).to(dtype=torch.int32).clamp(1 if max_lvl >= 1 else 0, max_lvl)
            nxt_lvl = torch.where(
                n_acc < n_block,
                (lvl - 1).clamp(min=0),
                torch.where(
                    n_more == 0,
                    lvl.clamp(min=1),
                    torch.where(
                        more_hits >= n_more,
                        (torch.maximum(used, lvl) + ramp).clamp(max=max_lvl),
                        torch.where(
                            more_hits * 2 < n_more,
                            (lvl - 1).clamp(min=1),
                            lvl,
                        ),
                    ),
                ),
            )
            self.slot_lookup_level[s_idx] = torch.where(has_burst, nxt_lvl, lvl)
            self.slot_last_n_block[s_idx] = torch.where(has_burst, torch.zeros_like(n_block), n_block)
            self.slot_last_n_more[s_idx] = torch.where(has_burst, torch.zeros_like(n_more), n_more)

    @torch.no_grad()
    def observe(
        self,
        slot_ids: torch.Tensor,
        token_ids: torch.Tensor,
        accepted_mask: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        target_topk_ids: torch.Tensor | None = None,
        target_topk_logprobs: torch.Tensor | None = None,
        *,
        rejected_hidden: torch.Tensor | None = None,
        has_rejected: torch.Tensor | None = None,
        active_sids_cpu: Sequence[int] | None = None,
        committed_tokens_cpu: Sequence[Sequence[int]] | None = None,
    ) -> None:
        """100% zero-sync state advance over committed tokens + EMA update + async replay ingest.

        Supports both single-token `[B]` and multi-token burst / prefix-warmup `[B, T]` `token_ids`,
        single-layer `[B, D]` or multi-layer `[B, n_taps, D]` / `[B, T, n_taps, D]` hidden states,
        and all-accepted hidden sequences `[B, T, D]` pushed chronologically into `OpaqueContextBridge`.
        Rows with `slot_id == -1` (graceful overflow) are masked off without corrupting any slot.
        `committed_state` is strictly pure-token and ONLY updated here.
        """
        if not self.mounted or not self.is_tp_master:
            return
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.trainer is not None and self.slot_has_h is not None
        assert self.alpha_ema is not None and self.observe_steps is not None

        toks_raw = token_ids.unsqueeze(1) if token_ids.ndim == 1 else token_ids
        B, T = int(toks_raw.shape[0]), int(toks_raw.shape[1])
        if B == 0 or T == 0:
            return
        vocab_n = len(self.vocab.vocab_bytes) if self.vocab is not None else 0

        is_capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        self._hud_observe_steps_cpu += 1

        # Multi-tenant & concurrent-LoRA online adapter routing (`arXiv:2612.26615`):
        # - Concurrent LoRAs NEVER freeze: rows are partitioned strictly by `(tenant_id, lora_id)`
        #   (or `team::lora=<id>` under opt-in `trusted_team_mode=True`) into an LRU-bounded adapter bank.
        # - Strict default isolation (`trusted_team_mode=False`) still blocks mixed-tenant batches
        #   when no distinct LoRAs separate the tenants, preventing cross-tenant leakage & side-channels.
        allow_online_this_step = bool(self.cfg.enable_online_training)
        row_adapter_keys: list[str | None] | None = None
        obs_sids_cpu: Sequence[int] | None = (
            active_sids_cpu
            if active_sids_cpu is not None
            else (slot_ids.tolist() if slot_ids.device.type == "cpu" else None)
        )
        if allow_online_this_step and (self._slot_tenants or self._slot_loras or self.cfg.trusted_team_mode):
            iso_mode = str(self.cfg.tenant_isolation_mode).strip().lower()
            has_any_lora = bool(self._slot_loras)
            if obs_sids_cpu is not None:
                active_tenants = {self._slot_tenants.get(int(x)) for x in obs_sids_cpu if int(x) >= 0}
                active_tenants.discard(None)
                active_loras = {self._slot_loras.get(int(x)) for x in obs_sids_cpu if int(x) >= 0}
                active_loras.discard(None)
                if (
                    not self.cfg.trusted_team_mode
                    and iso_mode == "per_tenant"
                    and len(active_tenants) > 1
                    and len(active_loras) == 0
                ):
                    allow_online_this_step = False
                    self._mixed_tenant_batch_blocked += 1
                else:
                    row_adapter_keys = [
                        (self.resolve_slot_adapter_key(int(x)) if int(x) >= 0 else None)
                        for x in obs_sids_cpu[:B]
                    ]
                    uniq_rk = [k for k in dict.fromkeys(row_adapter_keys) if k is not None]
                    if len(uniq_rk) == 1:
                        self.trainer.switch_adapter(uniq_rk[0])
                    elif len(uniq_rk) > 1:
                        self._lora_routed_batches += 1
            elif not self.cfg.trusted_team_mode and iso_mode == "per_tenant" and not has_any_lora:
                # On CUDA without host slot IDs, avoid GPU->CPU sync: check registered tenants across bound slots
                distinct_t = set(self._slot_tenants.values())
                if len(distinct_t) > 1:
                    allow_online_this_step = False
                    self._mixed_tenant_batch_blocked += 1
                elif len(distinct_t) == 1:
                    self.trainer.switch_adapter(next(iter(distinct_t)))
            elif has_any_lora or self.cfg.trusted_team_mode:
                # Zero-sync fallback when host sids weren't passed on CUDA: if all registered slots share one key, switch
                reg_keys = {
                    self.resolve_slot_adapter_key(s_k)
                    for s_k in (set(self._slot_tenants.keys()) | set(self._slot_loras.keys()))
                }
                reg_keys.discard(None)
                if len(reg_keys) == 1:
                    self.trainer.switch_adapter(next(iter(reg_keys)))
                elif len(reg_keys) > 1 and not self.cfg.trusted_team_mode:
                    allow_online_this_step = False
                    self._mixed_tenant_batch_blocked += 1

        # Fast bucketed CUDA-graph path for native CUDA observe + all PyTorch state updates + trainer.ingest_gpu
        # Eliminates ~130 tiny eager PyTorch kernel launches per step (~3.8 ms -> ~0.2 ms) with 0 host syncs!
        if (
            self._native is not None
            and self.cfg.enable_cuda_graphs
            and self.device.type == "cuda"
            and not is_capturing
            and not self._lazy_flush_enabled()
            and not self._any_dynamic_burst_active
            and B <= self._native.max_b
            and B <= self.cfg.max_draft_batch
            and T <= self._native.max_t
            and T <= 16
        ):
            # Only use single-graph ingest when batch has 0 or 1 uniform adapter key (mixed multi-LoRA stays eager)
            single_or_base_adapter = True
            active_keys_for_train: list[str] | None = None
            if row_adapter_keys is not None and any(k is not None for k in row_adapter_keys):
                uniq_ak = [k for k in dict.fromkeys(row_adapter_keys) if k is not None]
                if len(uniq_ak) == 1 and all(k == uniq_ak[0] for k in row_adapter_keys):
                    active_keys_for_train = uniq_ak
                else:
                    single_or_base_adapter = False

            # Normalize optional hidden/rejected/topk shapes without GPU sync to check graph-key eligibility
            h_staged: torch.Tensor | None = None
            h_is_seq = False
            h_cg_ok = True
            if hidden is not None and self.slot_last_h is not None:
                eff_d = int(self.slot_last_h.shape[1])
                h_v = hidden.detach()
                if h_v.ndim == 4 and h_v.shape[0] == B and h_v.shape[-2] * h_v.shape[-1] == eff_d:
                    h_v = h_v.reshape(B, h_v.shape[1], eff_d)
                elif (
                    h_v.ndim == 3
                    and h_v.shape[0] == B
                    and h_v.shape[-2] * h_v.shape[-1] == eff_d
                    and (
                        h_v.shape[1] != T
                        or (self.core.bridge is not None and self.core.bridge.num_taps == h_v.shape[1] and h_v.shape[2] != eff_d)
                    )
                ):
                    h_v = h_v.reshape(B, eff_d)
                elif h_v.ndim == 1 and eff_d == h_v.shape[0] and B == 1:
                    h_v = h_v.unsqueeze(0)
                if h_v.ndim == 2 and h_v.shape == (B, eff_d):
                    h_staged = h_v
                    h_is_seq = False
                elif h_v.ndim == 3 and h_v.shape == (B, T, eff_d):
                    h_staged = h_v
                    h_is_seq = True
                else:
                    h_cg_ok = False

            rej_staged: torch.Tensor | None = None
            if (
                self.cfg.enable_dash_carry
                and rejected_hidden is not None
                and self.slot_rejected_h is not None
                and self.slot_has_rejected_h is not None
            ):
                eff_d_r = int(self.slot_rejected_h.shape[1])
                hr_v = rejected_hidden.detach().reshape(B, -1)
                if hr_v.shape == (B, eff_d_r):
                    rej_staged = hr_v
                else:
                    h_cg_ok = False

            topk_ok = True
            has_topk_cg = False
            ti_staged: torch.Tensor | None = None
            tlp_staged: torch.Tensor | None = None
            if target_topk_ids is not None and target_topk_logprobs is not None:
                ti_v = target_topk_ids.unsqueeze(1) if target_topk_ids.ndim == 2 else target_topk_ids
                tlp_v = target_topk_logprobs.unsqueeze(1) if target_topk_logprobs.ndim == 2 else target_topk_logprobs
                if (
                    ti_v.ndim == 3
                    and tlp_v.ndim == 3
                    and ti_v.shape[0] == B
                    and tlp_v.shape[0] == B
                    and ti_v.shape[1] == T
                    and tlp_v.shape[1] == T
                    and ti_v.shape[2] == self.trainer.k_soft
                    and tlp_v.shape[2] == self.trainer.k_soft
                ):
                    has_topk_cg = True
                    ti_staged = ti_v
                    tlp_staged = tlp_v
                else:
                    topk_ok = False
            elif target_topk_logprobs is not None:
                topk_ok = False

            if single_or_base_adapter and h_cg_ok and topk_ok:
                B_bucket = self._select_bucket(B)
                has_h_cg = h_staged is not None
                has_rej_cg = rej_staged is not None
                entry = self._get_or_capture_native_observe_post_graph(
                    B_bucket,
                    T,
                    has_h=has_h_cg,
                    h_is_seq=h_is_seq,
                    h_dtype=(h_staged.dtype if h_staged is not None else None),
                    has_rej=has_rej_cg,
                    has_topk=has_topk_cg,
                    allow_online=allow_online_this_step,
                )
                # Stage slot_ids + toks into graph input buffers (in-place vocab mask avoids extra toks/full_like alloc!)
                entry["slots"][:B].copy_(slot_ids)
                entry["toks"][:B].copy_(toks_raw)
                if vocab_n > 0:
                    entry["toks"][:B].masked_fill_(entry["toks"][:B] >= vocab_n, -1)
                if B < B_bucket:
                    entry["slots"][B:].fill_(-1)
                    entry["toks"][B:].fill_(-1)

                # Keep tenant_suffix_cache in sync if enabled (exact same logic as eager path)
                if self.tenant_suffix_cache is not None and (self._slot_tenants or self._slot_loras or self.cfg.trusted_team_mode):
                    sids_obs_cpu: Sequence[int] | None = (
                        active_sids_cpu
                        if active_sids_cpu is not None
                        else (slot_ids.tolist() if slot_ids.device.type == "cpu" else None)
                    )
                    sync_allowed = int(torch.cuda.get_sync_debug_mode()) == 0
                    if sids_obs_cpu is None and sync_allowed:
                        sids_obs_cpu = slot_ids.detach().cpu().tolist()
                    toks_rows_cpu: Sequence[Sequence[int]] | None = None
                    if committed_tokens_cpu is not None:
                        toks_rows_cpu = committed_tokens_cpu
                    elif toks_raw.device.type == "cpu":
                        toks_rows_cpu = [
                            [(-1 if (vocab_n > 0 and int(v) >= vocab_n) else int(v)) for v in row]
                            for row in toks_raw.tolist()
                        ]
                    elif sync_allowed:
                        toks_rows_cpu = entry["toks"][:B].detach().cpu().tolist()
                    if sids_obs_cpu is not None and toks_rows_cpu is not None:
                        for b_i, raw_s in enumerate(sids_obs_cpu):
                            if b_i >= len(toks_rows_cpu) or raw_s < 0 or raw_s >= self.cfg.max_slots:
                                continue
                            raw_row = toks_rows_cpu[b_i]
                            row_toks = [int(x) for x in (raw_row if isinstance(raw_row, (list, tuple)) else [raw_row]) if int(x) >= 0]
                            if row_toks:
                                prev_t = self._slot_tail_cpu.get(int(raw_s), [])
                                merged_t = (prev_t + row_toks)[-8:]
                                self._slot_tail_cpu[int(raw_s)] = merged_t
                                tid_b = self.resolve_slot_suffix_key(int(raw_s))
                                if tid_b is not None and len(merged_t) >= 2:
                                    self.tenant_suffix_cache.ingest(tid_b, merged_t)
                    elif sids_obs_cpu is not None:
                        for raw_s in sids_obs_cpu:
                            self._slot_tail_cpu.pop(int(raw_s), None)
                    else:
                        self._slot_tail_cpu.clear()

                # Step 1: Native CUDA observe graph writes directly into entry["z_buf"][:B] (0 extra copies!)
                self._native_observe_calls += 1
                z_out_view = entry["z_buf"][:B] if entry["z_buf"] is not None else None
                self._native.observe_dev(entry["slots"][:B], entry["toks"][:B], z_out_view)

                # Stage remaining graph inputs
                if accepted_mask is not None and accepted_mask.numel() > 0:
                    am_in = accepted_mask.to(device=self.device, dtype=torch.float32)
                    if am_in.ndim > 1:
                        am_in = am_in.mean(dim=-1)
                    n_am = min(B, int(am_in.numel()))
                    entry["acc"][:n_am].copy_(am_in.reshape(-1)[:n_am])
                    if n_am < B_bucket:
                        entry["acc"][n_am:].fill_(-1.0)
                else:
                    entry["acc"].fill_(-1.0)
                if has_h_cg and entry["h"] is not None and h_staged is not None:
                    entry["h"][:B].copy_(h_staged)
                if has_rej_cg and entry["h_rej"] is not None and entry["has_rej"] is not None and rej_staged is not None:
                    entry["h_rej"][:B].copy_(rej_staged)
                    if has_rejected is not None and has_rejected.numel() >= B:
                        entry["has_rej"][:B].copy_(has_rejected.reshape(-1)[:B].to(device=self.device, dtype=torch.bool))
                    else:
                        entry["has_rej"][:B].fill_(True)
                    if B < B_bucket:
                        entry["has_rej"][B:].fill_(False)
                if has_topk_cg and entry["topk_ids"] is not None and entry["topk_lp"] is not None:
                    entry["topk_ids"][:B].copy_(ti_staged)
                    entry["topk_lp"][:B].copy_(tlp_staged)
                if allow_online_this_step and entry["do_res"] is not None:
                    entry["do_res"].fill_(self.trainer._total_ingested_cpu % 4 == 0)

                # Step 2: Single CUDA graph replay for all ~130 PyTorch observe + ctx-ring + trainer.ingest_gpu ops!
                entry["graph"].replay()

                # Lightweight host bookkeeping (zero GPU sync)
                if has_h_cg:
                    self._observe_hidden_rows_cpu += int(B)
                    if self.core.bridge is not None:
                        self._native_ema_sync_ctr = int(getattr(self, "_native_ema_sync_ctr", 0)) + 1
                        if (self._native_ema_sync_ctr & 15) == 0:
                            self._native_ema_dirty = True
                        if (
                            self.cfg.enable_two_scale_ctx
                            and self.slot_far_ring is not None
                            and self.slot_far_len is not None
                            and self.slot_far_salience is not None
                            and self.slot_far_positions is not None
                        ):
                            self._any_far_anchors_cpu = True
                            self._far_ctx_updates += 1
                if has_rej_cg:
                    self._dash_carry_calls += 1
                    self._any_rejected_h_cpu = True
                if allow_online_this_step:
                    self.trainer.record_ingest_bookkeeping(
                        B,
                        has_topk=has_topk_cg,
                        has_ctx=bool(self.cfg.replay.enable_gear2_w2_lora),
                    )
                    if not self.cfg.replay.train_only_on_finish:
                        if active_keys_for_train is not None:
                            self.trainer.train_ready_adapters(batch_size=B, active_keys=active_keys_for_train)
                        else:
                            self.trainer.maybe_trigger_train(batch_size=B)
                return

        toks = toks_raw.to(device=self.device, dtype=torch.int32)
        if vocab_n > 0:
            # Gate #5: mask out phantom padded vocab IDs (>= len(tokenizer)) before state/Tier-1/replay
            toks = torch.where(toks < vocab_n, toks, torch.full_like(toks, -1))
        s_raw_all = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot_all = (s_raw_all >= 0) & (s_raw_all < self.cfg.max_slots)
        s_idx_all = torch.where(valid_slot_all, s_raw_all.clamp(0, self.cfg.max_slots - 1), self._slot_sink_t)

        # Clear any stale DASH rejected-h carry once new verified tokens are observed,
        # then immediately stash any new rejected-position h_t from this verify step!
        if self.slot_has_rejected_h is not None:
            self.slot_has_rejected_h[s_idx_all] = torch.where(
                valid_slot_all, torch.zeros_like(valid_slot_all), self.slot_has_rejected_h[s_idx_all]
            )
        if self.cfg.enable_dash_carry and rejected_hidden is not None:
            self.set_slot_rejected_hidden(slot_ids, rejected_hidden, mask=has_rejected)

        # Advance int64 absolute token position per slot (safe up to pos=1,000,000+, zero sync)
        if self.slot_cur_pos is not None:
            n_val_toks = (toks >= 0).sum(dim=1).to(dtype=torch.int64)
            self.slot_cur_pos[s_idx_all] = torch.where(
                valid_slot_all, self.slot_cur_pos[s_idx_all] + n_val_toks, self.slot_cur_pos[s_idx_all]
            )

        h_f, h_seq, h_seq_valid = self._unpack_observe_hidden(hidden, toks, valid_slot_all)
        if h_f is not None:
            self._observe_hidden_rows_cpu += int(B)
        self._update_slot_telemetry_and_ramp(s_idx_all, valid_slot_all, toks, target_topk_logprobs)

        # Snapshot pre-append Gear-2 context before updating Tier-1 history once for all paths
        ctx_toks_snap_pre = (
            self.tier1.hist[s_idx_all, -self.cfg.replay.gear2_ctx_len :].clone()
            if (allow_online_this_step and self.cfg.replay.enable_gear2_w2_lora)
            else None
        )
        self.tier1.append_tokens(s_idx_all, toks, valid_slot=valid_slot_all)
        # Keep `_slot_tail_cpu` & `tenant_suffix_cache` strictly in sync on BOTH CPU and CUDA (never off-by-1!)
        if self.tenant_suffix_cache is not None and (self._slot_tenants or self._slot_loras or self.cfg.trusted_team_mode):
            sids_obs_cpu: Sequence[int] | None = (
                active_sids_cpu
                if active_sids_cpu is not None
                else (slot_ids.tolist() if slot_ids.device.type == "cpu" else None)
            )
            sync_allowed = (
                self.device.type != "cuda"
                or (not is_capturing and int(torch.cuda.get_sync_debug_mode()) == 0)
            )
            if sids_obs_cpu is None and sync_allowed:
                sids_obs_cpu = slot_ids.detach().cpu().tolist()
            toks_rows_cpu: Sequence[Sequence[int]] | None = None
            if committed_tokens_cpu is not None:
                toks_rows_cpu = committed_tokens_cpu
            elif toks.device.type == "cpu":
                toks_rows_cpu = toks.tolist()
            elif sync_allowed:
                # Single batched D2H transfer for all B slots (~15 us) when host tokens weren't supplied
                toks_rows_cpu = toks.detach().cpu().tolist()

            if sids_obs_cpu is not None and toks_rows_cpu is not None:
                for b_i, raw_s in enumerate(sids_obs_cpu):
                    if b_i >= len(toks_rows_cpu) or raw_s < 0 or raw_s >= self.cfg.max_slots:
                        continue
                    raw_row = toks_rows_cpu[b_i]
                    row_toks = [int(x) for x in (raw_row if isinstance(raw_row, (list, tuple)) else [raw_row]) if int(x) >= 0]
                    if row_toks:
                        prev_t = self._slot_tail_cpu.get(int(raw_s), [])
                        merged_t = (prev_t + row_toks)[-8:]
                        self._slot_tail_cpu[int(raw_s)] = merged_t
                        tid_b = self.resolve_slot_suffix_key(int(raw_s))
                        if tid_b is not None and len(merged_t) >= 2:
                            self.tenant_suffix_cache.ingest(tid_b, merged_t)
            elif sids_obs_cpu is not None:
                # Under strict sync_debug_mode without host tokens, invalidate tail rather than serving stale off-by-1!
                for raw_s in sids_obs_cpu:
                    self._slot_tail_cpu.pop(int(raw_s), None)
            else:
                self._slot_tail_cpu.clear()

        # Lazy Neural Flush: if Tier-1 is enabled and EVERY valid slot already has a full >=3-gram
        # exact match (>=5 tokens) after appending `toks`, skip the neural GRU observe (~0.3 ms -> ~0.01 ms)
        # and queue `toks` into the pre-allocated 32-token ring for lazy catchup when Tier-1 misses.
        if self.cfg.enable_tier1 and self._lazy_flush_enabled() and not is_capturing:
            _, t1_m_after, t1_mlen_after = self.tier1.propose_batch_with_mlen(
                s_idx_all, 5, max_ngram=self.cfg.tier1_max_ngram
            )
            tier1_ready = ((t1_mlen_after >= 3) & t1_m_after.all(dim=1)) | (~valid_slot_all)
            if bool(tier1_ready.all().item()) and bool(valid_slot_all.any().item()):
                self._queue_pending_neural(s_idx_all, toks, valid_slot_all)
                if accepted_mask is not None and accepted_mask.numel() > 0:
                    am = accepted_mask.to(device=self.device, dtype=torch.float32)
                    if am.ndim > 1:
                        am = am.mean(dim=-1)
                    valid_am = am >= 0.0
                    denom = valid_am.sum()
                    has_any = denom > 0
                    acc_rate = torch.where(valid_am, am, torch.zeros_like(am)).sum() / denom.clamp(min=1.0)
                    self._update_alpha_ema_gpu(acc_rate, has_any)
                    if self.device.type == "cpu":
                        self._hud_alpha_ema_cpu = float(self.alpha_ema.item())
                    if self.slot_alpha_ema is not None:
                        upd_sa = valid_slot_all & valid_am
                        cur_sa = self.slot_alpha_ema[s_idx_all]
                        self.slot_alpha_ema[s_idx_all] = torch.where(
                            upd_sa, cur_sa * 0.75 + am.clamp(0.0, 1.0) * 0.25, cur_sa
                        )
                self.observe_steps.add_(1)
                if h_f is not None and self.slot_last_h is not None:
                    self.slot_last_h[s_idx_all] = torch.where(
                        valid_slot_all.view(B, 1), h_f.to(dtype=self.slot_last_h.dtype), self.slot_last_h[s_idx_all]
                    )
                    self.slot_has_h[s_idx_all] = torch.where(valid_slot_all, torch.ones_like(valid_slot_all), self.slot_has_h[s_idx_all])
                    if self.core.bridge is not None:
                        if h_seq is not None and h_seq_valid is not None:
                            self.core.bridge.update_ema(h_seq, valid_mask=h_seq_valid)
                        else:
                            self.core.bridge.update_ema(h_f, valid_mask=valid_slot_all)
                        self._push_hidden_seq_to_ctx_ring(s_idx_all, h_seq, h_seq_valid)
                return
            self._flush_pending_neural(s_idx_all)
        elif not is_capturing:
            self._flush_pending_neural(s_idx_all)

        if (
            self._native is not None
            and (self.device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
        ):
            self._native_observe_calls += 1
            s_i32 = slot_ids.to(device=self.device, dtype=torch.int32).contiguous()
            toks_c = toks.contiguous()
            need_z = allow_online_this_step
            nb = self._native.max_b
            nt = self._native.max_t
            want_z_buf = need_z or (self.core.hot_vocab is not None and B <= nb and T <= nt and self._native_z_scratch is not None)
            if B <= nb and T <= nt:
                z_buf = (
                    self._native_z_scratch.view(-1)[: B * T * self.cfg.core.d_u].view(B, T, self.cfg.core.d_u)
                    if (want_z_buf and self._native_z_scratch is not None)
                    else None
                )
                self._native.observe_dev(s_i32, toks_c, z_buf)
            else:
                # Chunk along B and T so native comm_state never splits from PyTorch state
                z_buf = (
                    torch.empty((B, T, self.cfg.core.d_u), device=self.device, dtype=torch.float16)
                    if need_z
                    else None
                )
                for b0 in range(0, B, nb):
                    b1 = min(B, b0 + nb)
                    sb = s_i32[b0:b1].contiguous()
                    for t0 in range(0, T, nt):
                        t1 = min(T, t0 + nt)
                        tb = toks_c[b0:b1, t0:t1].contiguous()
                        zb = (
                            self._native_z_scratch.view(-1)[: (b1 - b0) * (t1 - t0) * self.cfg.core.d_u].view(
                                b1 - b0, t1 - t0, self.cfg.core.d_u
                            )
                            if (z_buf is not None and self._native_z_scratch is not None)
                            else None
                        )
                        self._native.observe_dev(sb, tb, zb)
                        if z_buf is not None and zb is not None:
                            z_buf[b0:b1, t0:t1].copy_(zb)

            s_raw = s_i32.to(torch.long)
            valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
            s_idx = torch.where(valid_slot, s_raw.clamp(0, self.cfg.max_slots - 1), self._slot_sink_t)
            # Keep PyTorch committed_z mirror warm for T>0 DSpruce fallback (zero host sync!)
            if z_buf is not None and self.committed_z is not None:
                upd_z = valid_slot & (toks_c >= 0).any(dim=1)
                self.committed_z[s_idx] = torch.where(
                    upd_z.view(B, 1), z_buf[:, -1, :].to(dtype=self.committed_z.dtype), self.committed_z[s_idx]
                )
            ctx_toks_snap = ctx_toks_snap_pre

            if accepted_mask is not None and accepted_mask.numel() > 0:
                am = accepted_mask.to(device=self.device, dtype=torch.float32)
                if am.ndim > 1:
                    am = am.mean(dim=-1)
                valid_am = am >= 0.0
                denom = valid_am.sum()
                has_any = denom > 0
                acc_rate = torch.where(valid_am, am, torch.zeros_like(am)).sum() / denom.clamp(min=1.0)
                self._update_alpha_ema_gpu(acc_rate, has_any)
                if self.slot_alpha_ema is not None:
                    upd_sa = valid_slot & valid_am
                    cur_sa = self.slot_alpha_ema[s_idx]
                    self.slot_alpha_ema[s_idx] = torch.where(upd_sa, cur_sa * 0.75 + am.clamp(0.0, 1.0) * 0.25, cur_sa)
            self.observe_steps.add_(1)

            prev_h = self.slot_last_h[s_idx].clone() if (need_z and self.slot_last_h is not None) else None
            prev_ctx_ring = self.slot_ctx_ring[s_idx].clone() if (need_z and self.slot_ctx_ring is not None) else None
            prev_ctx_len = self.slot_ctx_len[s_idx].clone() if (need_z and self.slot_ctx_len is not None) else None
            if h_f is not None and self.slot_last_h is not None:
                self.slot_last_h[s_idx] = torch.where(
                    valid_slot.view(B, 1), h_f.to(dtype=self.slot_last_h.dtype), self.slot_last_h[s_idx]
                )
                self.slot_has_h[s_idx] = torch.where(valid_slot, torch.ones_like(valid_slot), self.slot_has_h[s_idx])
                if self.core.bridge is not None:
                    if h_seq is not None and h_seq_valid is not None:
                        self.core.bridge.update_ema(h_seq, valid_mask=h_seq_valid)
                    else:
                        self.core.bridge.update_ema(h_f, valid_mask=valid_slot)
                    self._native_ema_sync_ctr = int(getattr(self, "_native_ema_sync_ctr", 0)) + 1
                    if (self._native_ema_sync_ctr & 15) == 0:
                        self._native_ema_dirty = True
                    self._push_hidden_seq_to_ctx_ring(s_idx, h_seq, h_seq_valid)

            if need_z and z_buf is not None:
                toks_for_train = torch.where(valid_slot.view(B, 1), toks_c, torch.full_like(toks_c, -1))
                if row_adapter_keys is not None and any(k is not None for k in row_adapter_keys):
                    ingested_keys = self.trainer.ingest_gpu_for_adapters(
                        row_adapter_keys,
                        z_steps=z_buf.to(dtype=self.dtype),
                        target_toks=toks_for_train,
                        h_raw=prev_h,
                        topk_ids=target_topk_ids,
                        topk_lp=target_topk_logprobs,
                        ctx_toks=ctx_toks_snap,
                        ctx_ring=prev_ctx_ring,
                        ctx_len=prev_ctx_len,
                    )
                    if not self.cfg.replay.train_only_on_finish:
                        self.trainer.train_ready_adapters(batch_size=B, active_keys=ingested_keys)
                else:
                    self.trainer.ingest_gpu(
                        z_steps=z_buf.to(dtype=self.dtype),
                        target_toks=toks_for_train,
                        h_raw=prev_h,
                        topk_ids=target_topk_ids,
                        topk_lp=target_topk_logprobs,
                        ctx_toks=ctx_toks_snap,
                        ctx_ring=prev_ctx_ring,
                        ctx_len=prev_ctx_len,
                        valid_mask=valid_slot,
                    )
                    if not self.cfg.replay.train_only_on_finish:
                        self.trainer.maybe_trigger_train(batch_size=B)
            return

        use_cg = (
            self.cfg.enable_cuda_graphs
            and self.device.type == "cuda"
            and B <= self.cfg.max_draft_batch
            and T <= 16
            and (self.device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
        )
        ctx_toks_snap_cg = ctx_toks_snap_pre
        if use_cg:
            B_bucket = self._select_bucket(B)
            entry = self._get_or_capture_observe_graph(B_bucket, T)
            entry["slots"].fill_(-1)
            entry["slots"][:B].copy_(slot_ids.to(device=self.device, dtype=torch.int32))
            entry["toks"].fill_(-1)
            entry["toks"][:B].copy_(toks)
            entry["acc"].fill_(-1.0)
            if accepted_mask is not None and accepted_mask.numel() > 0:
                am_in = accepted_mask.to(device=self.device, dtype=torch.float32)
                if am_in.ndim > 1:
                    am_in = am_in.mean(dim=-1)
                n_am = min(B, int(am_in.numel()))
                entry["acc"][:n_am].copy_(am_in.reshape(-1)[:n_am])
            if entry["h"] is not None:
                if h_f is not None:
                    entry["h"][:B].copy_(h_f)
                    entry["has_h"].fill_(True)
                else:
                    entry["has_h"].fill_(False)
            entry["graph"].replay()
            z_steps = entry["z_steps"][:B]
            toks_for_train = entry["toks_train"][:B]
            prev_h = entry["prev_h"][:B] if entry["prev_h"] is not None else None
        else:
            if accepted_mask is not None and accepted_mask.numel() > 0:
                acc_in = accepted_mask.to(device=self.device, dtype=torch.float32)
                if acc_in.ndim > 1:
                    acc_in = acc_in.mean(dim=-1)
            else:
                acc_in = torch.full((B,), -1.0, device=self.device, dtype=torch.float32)
            z_steps, toks_for_train, prev_h = self._observe_core_body(
                slot_ids, toks, acc_in, h_f, None
            )

        s_raw_cg = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot_cg = (s_raw_cg >= 0) & (s_raw_cg < self.cfg.max_slots)
        s_idx_cg = torch.where(valid_slot_cg, s_raw_cg.clamp(0, self.cfg.max_slots - 1), self._slot_sink_t)
        prev_ctx_ring_cg = self.slot_ctx_ring[s_idx_cg].clone() if (self.cfg.enable_online_training and self.slot_ctx_ring is not None) else None
        prev_ctx_len_cg = self.slot_ctx_len[s_idx_cg].clone() if (self.cfg.enable_online_training and self.slot_ctx_len is not None) else None
        if h_f is not None:
            self._push_hidden_seq_to_ctx_ring(s_idx_cg, h_seq, h_seq_valid)

        if allow_online_this_step:
            if row_adapter_keys is not None and any(k is not None for k in row_adapter_keys):
                ingested_keys_cg = self.trainer.ingest_gpu_for_adapters(
                    row_adapter_keys,
                    z_steps=z_steps,
                    target_toks=toks_for_train,
                    h_raw=prev_h,
                    topk_ids=target_topk_ids,
                    topk_lp=target_topk_logprobs,
                    ctx_toks=ctx_toks_snap_cg,
                    ctx_ring=prev_ctx_ring_cg,
                    ctx_len=prev_ctx_len_cg,
                )
                if not self.cfg.replay.train_only_on_finish:
                    self.trainer.train_ready_adapters(batch_size=B, active_keys=ingested_keys_cg)
            else:
                self.trainer.ingest_gpu(
                    z_steps=z_steps,
                    target_toks=toks_for_train,
                    h_raw=prev_h,
                    topk_ids=target_topk_ids,
                    topk_lp=target_topk_logprobs,
                    ctx_toks=ctx_toks_snap_cg,
                    ctx_ring=prev_ctx_ring_cg,
                    ctx_len=prev_ctx_len_cg,
                    valid_mask=valid_slot_cg,
                )
                if not self.cfg.replay.train_only_on_finish:
                    self.trainer.maybe_trigger_train(batch_size=B)
        # Keep CPU-side HUD alpha_ema fresh on CPU path (CUDA updates zero-sync via trainer._worker_loop callback!)
        if self.device.type == "cpu" and self.alpha_ema is not None:
            self._hud_alpha_ema_cpu = float(self.alpha_ema.item())
            if self.cfg.enable_poisoning_watchdog and self.trainer is not None:
                self.trainer.check_poisoning_watchdog(self._hud_alpha_ema_cpu)

    def _select_bucket(self, B: int) -> int:
        for b in self.cfg.graph_buckets:
            if B <= b:
                return int(b)
        return int(self.cfg.max_draft_batch)

    def _get_or_capture_tier1_propose_graph(self, B_bucket: int, K: int, max_ngram: int) -> dict[str, Any]:
        """Capture bucketed Tier-1 suffix match + uint8 mask conversion into a single CUDA graph."""
        key = (int(B_bucket), int(K), int(max_ngram))
        entry = self._tier1_cg_pool.get(key)
        if entry is not None:
            self._tier1_cg_pool.move_to_end(key)
            return entry
        assert self.tier1 is not None
        if self.trainer is not None:
            self.trainer.wait_idle()
        dev = self.device
        with torch.inference_mode(False):
            with torch.no_grad():
                cg_s = torch.full((B_bucket,), -1, device=dev, dtype=torch.int32)
                _ = self.tier1.propose_batch_with_mlen(cg_s, K, max_ngram=max_ngram, return_mask_u8=True)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._cg_mem_pool):
                    cg_d, cg_m, cg_ml, cg_m_u8 = self.tier1.propose_batch_with_mlen(
                        cg_s, K, max_ngram=max_ngram, return_mask_u8=True
                    )
        entry = {
            "graph": g,
            "s": cg_s,
            "drafts": cg_d,
            "mask": cg_m,
            "mlen": cg_ml,
            "mask_u8": cg_m_u8,
        }
        if len(self._tier1_cg_pool) >= _MAX_CG_POOL_ENTRIES:
            self._tier1_cg_pool.popitem(last=False)
        self._tier1_cg_pool[key] = entry
        return entry

    def _native_observe_post_body(
        self,
        cg_slots: torch.Tensor,
        cg_toks: torch.Tensor,
        cg_z_buf: torch.Tensor | None,
        cg_acc: torch.Tensor,
        cg_h: torch.Tensor | None,
        cg_h_rej: torch.Tensor | None,
        cg_has_rej: torch.Tensor | None,
        cg_topk_ids: torch.Tensor | None,
        cg_topk_lp: torch.Tensor | None,
        cg_do_res: torch.Tensor | None,
        *,
        allow_online: bool,
    ) -> None:
        """Pure-GPU, zero-sync, CUDA-graphable post-native observe body + `trainer.ingest_gpu`."""
        assert self.core is not None and self.tier1 is not None and self.trainer is not None
        assert self.observe_steps is not None
        B, T = int(cg_toks.shape[0]), int(cg_toks.shape[1])
        # Snapshot pre-update replay inputs WITHOUT redundant `.clone()` (fancy indexing already allocates!)
        need_s_idx = bool(
            allow_online
            or (cg_topk_lp is not None and self.slot_last_entropy is not None and self.slot_last_margin is not None)
            or not (_HAS_TRITON and self.device.type == "cuda" and T <= 16)
        )
        if need_s_idx:
            s_raw = cg_slots.to(dtype=torch.long)
            valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
            s_idx = torch.where(valid_slot, s_raw.clamp(0, self.cfg.max_slots - 1), self._slot_sink_t)
        else:
            valid_slot = None
            s_idx = None

        ctx_toks_snap = (
            self.tier1.hist[s_idx, -self.cfg.replay.gear2_ctx_len :]
            if (allow_online and self.cfg.replay.enable_gear2_w2_lora and s_idx is not None)
            else None
        )
        prev_ctx_ring = self.slot_ctx_ring[s_idx] if (allow_online and self.slot_ctx_ring is not None and s_idx is not None) else None
        prev_ctx_len = self.slot_ctx_len[s_idx] if (allow_online and self.slot_ctx_len is not None and s_idx is not None) else None

        if _HAS_TRITON and self.device.type == "cuda" and T <= 16:
            has_h_in = cg_h is not None and self.slot_last_h is not None
            h_is_seq = bool(has_h_in and cg_h.ndim == 3)
            eff_d = int(self.slot_last_h.shape[1]) if self.slot_last_h is not None else 1
            save_prev_h = bool(allow_online and self.slot_last_h is not None)
            has_rej_in = bool(
                self.cfg.enable_dash_carry
                and cg_h_rej is not None
                and self.slot_rejected_h is not None
                and self.slot_has_rejected_h is not None
            )
            valid_slot_out = torch.empty((B,), device=self.device, dtype=torch.bool)
            toks_for_train = torch.empty((B, T), device=self.device, dtype=torch.int32)
            seq_valid_out = torch.empty((B, T), device=self.device, dtype=torch.bool)
            prev_h = (
                torch.empty((B, eff_d), device=self.device, dtype=self.slot_last_h.dtype)
                if (save_prev_h and self.slot_last_h is not None)
                else None
            )
            BLOCK_DU = 1 << (self.cfg.core.d_u - 1).bit_length()
            dummy = cg_slots
            _observe_slot_update_kernel[(B,)](
                cg_slots,
                cg_toks,
                cg_z_buf if cg_z_buf is not None else dummy,
                cg_acc,
                cg_h if has_h_in else dummy,
                cg_h_rej if has_rej_in else dummy,
                cg_has_rej if (has_rej_in and cg_has_rej is not None) else dummy,
                self.slot_cur_pos if self.slot_cur_pos is not None else dummy,
                self.slot_has_rejected_h if self.slot_has_rejected_h is not None else dummy,
                self.slot_rejected_h if self.slot_rejected_h is not None else dummy,
                self.committed_z if self.committed_z is not None else dummy,
                self.slot_alpha_ema if self.slot_alpha_ema is not None else dummy,
                self.slot_last_h if self.slot_last_h is not None else dummy,
                self.slot_has_h if self.slot_has_h is not None else dummy,
                valid_slot_out,
                toks_for_train,
                seq_valid_out,
                prev_h if prev_h is not None else dummy,
                MAX_SLOTS=self.cfg.max_slots,
                T=T,
                D_U=self.cfg.core.d_u,
                BLOCK_DU=BLOCK_DU,
                D_H=eff_d,
                BLOCK_DH=1024,
                HAS_CUR_POS=(1 if self.slot_cur_pos is not None else 0),
                HAS_REJ_BUF=(1 if self.slot_has_rejected_h is not None else 0),
                HAS_REJ_IN=(1 if has_rej_in else 0),
                HAS_REJ_MASK=(1 if (has_rej_in and cg_has_rej is not None) else 0),
                HAS_Z=(1 if (cg_z_buf is not None and self.committed_z is not None) else 0),
                HAS_SLOT_ALPHA=(1 if self.slot_alpha_ema is not None else 0),
                HAS_H=(1 if has_h_in else 0),
                H_IS_SEQ=(1 if h_is_seq else 0),
                SAVE_PREV_H=(1 if save_prev_h else 0),
            )

            if cg_topk_lp is not None and self.slot_last_entropy is not None and self.slot_last_margin is not None:
                ent, margin = compute_frontier_entropy_and_margin(cg_topk_lp)
                upd_e = valid_slot_out & (ent >= 0.0)
                self.slot_last_entropy[s_idx] = torch.where(upd_e, ent, self.slot_last_entropy[s_idx])
                upd_m = valid_slot_out & (margin >= 0.0)
                self.slot_last_margin[s_idx] = torch.where(upd_m, margin, self.slot_last_margin[s_idx])

            self.tier1.append_tokens(cg_slots, cg_toks)

            BLOCK_B_SC = max(16, 1 << (B - 1).bit_length())
            assert self.alpha_ema is not None
            _observe_global_scalars_kernel[(1,)](
                cg_acc,
                self.alpha_ema,
                self.alpha_ema_obs_count if self.alpha_ema_obs_count is not None else self.observe_steps,
                self.observe_steps,
                B=B,
                BLOCK_B=BLOCK_B_SC,
                HAS_CNT=(1 if self.alpha_ema_obs_count is not None else 0),
            )

            if has_h_in and self.core.bridge is not None:
                assert cg_h is not None
                h_seq_in = cg_h if h_is_seq else cg_h.unsqueeze(1)
                seq_v_in = seq_valid_out if h_is_seq else valid_slot_out.unsqueeze(1)
                do_far = bool(
                    self.cfg.enable_two_scale_ctx
                    and self.slot_far_ring is not None
                    and self.slot_far_len is not None
                    and self.slot_far_salience is not None
                    and self.slot_far_positions is not None
                )
                if self.slot_ctx_ring is not None:
                    u_all, sal_all = self.core.bridge.update_ema_and_project_ctx_with_salience(
                        h_seq_in, valid_mask=seq_v_in, compute_salience=do_far
                    )
                    self._push_hidden_seq_to_ctx_ring(
                        cg_slots, None, seq_v_in, u_all_pre=u_all, sal_pre=sal_all
                    )
                else:
                    self.core.bridge.update_ema(h_seq_in, valid_mask=seq_v_in)

            if allow_online and cg_z_buf is not None:
                self.trainer.ingest_gpu(
                    z_steps=cg_z_buf,
                    target_toks=toks_for_train,
                    h_raw=prev_h,
                    topk_ids=cg_topk_ids,
                    topk_lp=cg_topk_lp,
                    ctx_toks=ctx_toks_snap,
                    ctx_ring=prev_ctx_ring,
                    ctx_len=prev_ctx_len,
                    valid_mask=valid_slot_out,
                    do_reservoir_t=cg_do_res,
                    skip_host_bookkeeping=True,
                )
            return

        if self.slot_has_rejected_h is not None:
            self.slot_has_rejected_h[s_idx] = torch.where(
                valid_slot, torch.zeros_like(valid_slot), self.slot_has_rejected_h[s_idx]
            )
        if self.cfg.enable_dash_carry and cg_h_rej is not None and self.slot_rejected_h is not None and self.slot_has_rejected_h is not None:
            rej_valid = valid_slot & cg_has_rej if cg_has_rej is not None else valid_slot
            self.slot_rejected_h[s_idx] = torch.where(
                rej_valid.view(B, 1), cg_h_rej.to(dtype=self.slot_rejected_h.dtype), self.slot_rejected_h[s_idx]
            )
            self.slot_has_rejected_h[s_idx] = torch.where(
                rej_valid, torch.ones_like(rej_valid), self.slot_has_rejected_h[s_idx]
            )

        if self.slot_cur_pos is not None:
            n_val_toks = (cg_toks >= 0).sum(dim=1).to(dtype=torch.int64)
            self.slot_cur_pos[s_idx] = torch.where(
                valid_slot, self.slot_cur_pos[s_idx] + n_val_toks, self.slot_cur_pos[s_idx]
            )

        h_f, h_seq, h_seq_valid = self._unpack_observe_hidden(cg_h, cg_toks, valid_slot)
        if cg_topk_lp is not None and self.slot_last_entropy is not None and self.slot_last_margin is not None:
            ent, margin = compute_frontier_entropy_and_margin(cg_topk_lp)
            upd_e = valid_slot & (ent >= 0.0)
            self.slot_last_entropy[s_idx] = torch.where(upd_e, ent, self.slot_last_entropy[s_idx])
            upd_m = valid_slot & (margin >= 0.0)
            self.slot_last_margin[s_idx] = torch.where(upd_m, margin, self.slot_last_margin[s_idx])

        self.tier1.append_tokens(s_idx, cg_toks, valid_slot=valid_slot)

        if cg_z_buf is not None and self.committed_z is not None:
            upd_z = valid_slot & (cg_toks >= 0).any(dim=1)
            self.committed_z[s_idx] = torch.where(
                upd_z.view(B, 1), cg_z_buf[:, -1, :].to(dtype=self.committed_z.dtype), self.committed_z[s_idx]
            )

        valid_am = cg_acc >= 0.0
        denom = valid_am.sum()
        has_any = denom > 0
        acc_rate = torch.where(valid_am, cg_acc, torch.zeros_like(cg_acc)).sum() / denom.clamp(min=1.0)
        self._update_alpha_ema_gpu(acc_rate, has_any)
        if self.slot_alpha_ema is not None:
            upd_sa = valid_slot & valid_am
            cur_sa = self.slot_alpha_ema[s_idx]
            self.slot_alpha_ema[s_idx] = torch.where(upd_sa, cur_sa * 0.75 + cg_acc.clamp(0.0, 1.0) * 0.25, cur_sa)
        self.observe_steps.add_(1)

        prev_h = self.slot_last_h[s_idx] if (allow_online and self.slot_last_h is not None) else None

        if h_f is not None and self.slot_last_h is not None:
            self.slot_last_h[s_idx] = torch.where(
                valid_slot.view(B, 1), h_f.to(dtype=self.slot_last_h.dtype), self.slot_last_h[s_idx]
            )
            self.slot_has_h[s_idx] = torch.where(valid_slot, torch.ones_like(valid_slot), self.slot_has_h[s_idx])
            if self.core.bridge is not None:
                if h_seq is not None and h_seq_valid is not None:
                    self.core.bridge.update_ema(h_seq, valid_mask=h_seq_valid)
                else:
                    self.core.bridge.update_ema(h_f, valid_mask=valid_slot)
                self._push_hidden_seq_to_ctx_ring(s_idx, h_seq, h_seq_valid)

        if allow_online and cg_z_buf is not None:
            toks_for_train = torch.where(valid_slot.view(B, 1), cg_toks, torch.full_like(cg_toks, -1))
            self.trainer.ingest_gpu(
                z_steps=cg_z_buf.to(dtype=self.dtype),
                target_toks=toks_for_train,
                h_raw=prev_h,
                topk_ids=cg_topk_ids,
                topk_lp=cg_topk_lp,
                ctx_toks=ctx_toks_snap,
                ctx_ring=prev_ctx_ring,
                ctx_len=prev_ctx_len,
                valid_mask=valid_slot,
                do_reservoir_t=cg_do_res,
                skip_host_bookkeeping=True,
            )

    def _get_or_capture_native_observe_post_graph(
        self,
        B_bucket: int,
        T: int,
        *,
        has_h: bool,
        h_is_seq: bool,
        h_dtype: torch.dtype | None = None,
        has_rej: bool,
        has_topk: bool,
        allow_online: bool,
    ) -> dict[str, Any]:
        """Capture post-native observe PyTorch body + `trainer.ingest_gpu` into a single CUDA graph."""
        eff_h_dtype = h_dtype if (has_h and h_dtype is not None) else (self.dtype if has_h else None)
        key = (
            int(B_bucket),
            int(T),
            bool(has_h),
            bool(h_is_seq),
            eff_h_dtype,
            bool(has_rej),
            bool(has_topk),
            bool(allow_online),
        )
        entry = self._native_obs_cg_pool.get(key)
        if entry is not None:
            self._native_obs_cg_pool.move_to_end(key)
            return entry

        assert self.core is not None and self.observe_steps is not None and self.trainer is not None
        if self.trainer is not None:
            self.trainer.wait_idle()
        dev = self.device
        want_z_buf = bool(allow_online) or (self.core.hot_vocab is not None)
        eff_d = int(self.slot_last_h.shape[1]) if self.slot_last_h is not None else 0

        with torch.inference_mode(False):
            with torch.no_grad():
                cg_slots = torch.full((B_bucket,), -1, device=dev, dtype=torch.int32)
                cg_toks = torch.full((B_bucket, T), -1, device=dev, dtype=torch.int32)
                cg_z_buf = (
                    torch.zeros((B_bucket, T, self.cfg.core.d_u), device=dev, dtype=torch.float16)
                    if want_z_buf
                    else None
                )
                cg_acc = torch.full((B_bucket,), -1.0, device=dev, dtype=torch.float32)
                cg_h: torch.Tensor | None = None
                if has_h and eff_d > 0:
                    h_shape = (B_bucket, T, eff_d) if h_is_seq else (B_bucket, eff_d)
                    cg_h = torch.zeros(h_shape, device=dev, dtype=(eff_h_dtype or self.dtype))
                cg_h_rej = (
                    torch.zeros((B_bucket, eff_d), device=dev, dtype=self.dtype)
                    if (has_rej and eff_d > 0 and self.cfg.enable_dash_carry)
                    else None
                )
                cg_has_rej = (
                    torch.zeros((B_bucket,), device=dev, dtype=torch.bool)
                    if cg_h_rej is not None
                    else None
                )
                cg_topk_ids = (
                    torch.full((B_bucket, T, self.trainer.k_soft), -1, device=dev, dtype=torch.int32)
                    if has_topk
                    else None
                )
                cg_topk_lp = (
                    torch.full((B_bucket, T, self.trainer.k_soft), -20.0, device=dev, dtype=torch.bfloat16)
                    if has_topk
                    else None
                )
                cg_do_res = torch.zeros((1,), device=dev, dtype=torch.bool) if allow_online else None

                # Warmup + capture with slots=-1 & do_res=False so ZERO live state mutates (save/restore observe_steps)
                saved_obs_steps = self.observe_steps.clone()
                saved_far_flag = self._any_far_anchors_cpu
                saved_far_cnt = self._far_ctx_updates
                self._native_observe_post_body(
                    cg_slots, cg_toks, cg_z_buf, cg_acc, cg_h, cg_h_rej, cg_has_rej,
                    cg_topk_ids, cg_topk_lp, cg_do_res, allow_online=allow_online,
                )
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._cg_mem_pool):
                    self._native_observe_post_body(
                        cg_slots, cg_toks, cg_z_buf, cg_acc, cg_h, cg_h_rej, cg_has_rej,
                        cg_topk_ids, cg_topk_lp, cg_do_res, allow_online=allow_online,
                    )
                self.observe_steps.copy_(saved_obs_steps)
                self._any_far_anchors_cpu = saved_far_flag
                self._far_ctx_updates = saved_far_cnt

        self.obs_graph_capture_count += 1
        entry = {
            "graph": g,
            "slots": cg_slots,
            "toks": cg_toks,
            "z_buf": cg_z_buf,
            "acc": cg_acc,
            "h": cg_h,
            "h_rej": cg_h_rej,
            "has_rej": cg_has_rej,
            "topk_ids": cg_topk_ids,
            "topk_lp": cg_topk_lp,
            "do_res": cg_do_res,
        }
        if len(self._native_obs_cg_pool) >= _MAX_CG_POOL_ENTRIES:
            self._native_obs_cg_pool.popitem(last=False)
        self._native_obs_cg_pool[key] = entry
        return entry

    def _get_or_capture_graph(self, B_bucket: int, K: int) -> dict[str, Any]:
        key = (int(B_bucket), int(K))
        entry = self._cg_pool.get(key)
        if entry is not None:
            return entry

        assert self.core is not None
        dev = self.device
        D = int(self.core.bridge.target_dim) if self.core.bridge is not None else 0

        if self.trainer is not None:
            self.trainer.wait_idle()
        with torch.inference_mode(False):
            with torch.no_grad():
                cg_state = torch.zeros((B_bucket, self.cfg.core.n_layers, self.cfg.core.d_u), device=dev, dtype=self.dtype)
                cg_z = torch.zeros((B_bucket, self.cfg.core.d_u), device=dev, dtype=self.dtype)
                cg_h = torch.zeros((B_bucket, D), device=dev, dtype=torch.float32) if D > 0 else None
                cg_h_rej = torch.zeros((B_bucket, D), device=dev, dtype=torch.float32) if D > 0 else None
                cg_ctx_ring = (
                    torch.zeros((B_bucket, self.core.ctx_bridge.window, self.core.ctx_bridge.ctx_dim), device=dev, dtype=self.dtype)
                    if self.core.ctx_bridge is not None
                    else None
                )
                cg_ctx_len = (
                    torch.zeros((B_bucket,), device=dev, dtype=torch.int32)
                    if self.core.ctx_bridge is not None
                    else None
                )
                cg_far_ring = (
                    torch.zeros((B_bucket, self.core.ctx_bridge.far_window, self.core.ctx_bridge.ctx_dim), device=dev, dtype=self.dtype)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_far_len = (
                    torch.zeros((B_bucket,), device=dev, dtype=torch.int32)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_cur_pos = (
                    torch.zeros((B_bucket,), device=dev, dtype=torch.int64)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_far_pos = (
                    torch.zeros((B_bucket, self.core.ctx_bridge.far_window), device=dev, dtype=torch.int64)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_t1_d = torch.full((B_bucket, K), -1, device=dev, dtype=torch.int32)
                cg_t1_m = torch.zeros((B_bucket, K), device=dev, dtype=torch.bool)

                # Warmup eager run before capture
                _ = self.core.rollout_k_steps_gpu(
                    cg_state,
                    cg_z,
                    cg_h,
                    K=K,
                    t1_drafts=cg_t1_d,
                    t1_mask=cg_t1_m,
                    ctx_ring=cg_ctx_ring,
                    ctx_len=cg_ctx_len,
                    far_ring=cg_far_ring,
                    far_len=cg_far_len,
                    cur_pos=cg_cur_pos,
                    far_positions=cg_far_pos,
                    h_rejected=cg_h_rej,
                )

                # Capture CUDA graph on a side stream sharing the unified graph memory pool
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._cg_mem_pool):
                    cg_out = self.core.rollout_k_steps_gpu(
                        cg_state,
                        cg_z,
                        cg_h,
                        K=K,
                        t1_drafts=cg_t1_d,
                        t1_mask=cg_t1_m,
                        ctx_ring=cg_ctx_ring,
                        ctx_len=cg_ctx_len,
                        far_ring=cg_far_ring,
                        far_len=cg_far_len,
                        cur_pos=cg_cur_pos,
                        far_positions=cg_far_pos,
                        h_rejected=cg_h_rej,
                    )

        self.graph_capture_count += 1
        entry = {
            "graph": g,
            "state": cg_state,
            "z": cg_z,
            "h": cg_h,
            "h_rej": cg_h_rej,
            "ctx_ring": cg_ctx_ring,
            "ctx_len": cg_ctx_len,
            "far_ring": cg_far_ring,
            "far_len": cg_far_len,
            "cur_pos": cg_cur_pos,
            "far_pos": cg_far_pos,
            "t1_d": cg_t1_d,
            "t1_m": cg_t1_m,
            "out": cg_out,
        }
        self._cg_pool[key] = entry
        return entry

    def _get_or_capture_parallel_graph(self, B_bucket: int, K: int) -> dict[str, Any]:
        """Capture bucketed `Core1DS2-Parallel` (`rollout_parallel_k_steps_gpu`) CUDA graph at `T = 0`."""
        key = (int(B_bucket), int(K))
        entry = self._par_cg_pool.get(key)
        if entry is not None:
            return entry

        assert self.core is not None
        dev = self.device
        D = int(self.core.bridge.target_dim) if self.core.bridge is not None else 0

        if self.trainer is not None:
            self.trainer.wait_idle()
        with torch.inference_mode(False):
            with torch.no_grad():
                cg_z = torch.zeros((B_bucket, self.cfg.core.d_u), device=dev, dtype=self.dtype)
                cg_h = torch.zeros((B_bucket, D), device=dev, dtype=torch.float32) if D > 0 else None
                cg_h_rej = torch.zeros((B_bucket, D), device=dev, dtype=torch.float32) if D > 0 else None
                cg_ctx_ring = (
                    torch.zeros((B_bucket, self.core.ctx_bridge.window, self.core.ctx_bridge.ctx_dim), device=dev, dtype=self.dtype)
                    if self.core.ctx_bridge is not None
                    else None
                )
                cg_ctx_len = (
                    torch.zeros((B_bucket,), device=dev, dtype=torch.int32)
                    if self.core.ctx_bridge is not None
                    else None
                )
                cg_far_ring = (
                    torch.zeros((B_bucket, self.core.ctx_bridge.far_window, self.core.ctx_bridge.ctx_dim), device=dev, dtype=self.dtype)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_far_len = (
                    torch.zeros((B_bucket,), device=dev, dtype=torch.int32)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_cur_pos = (
                    torch.zeros((B_bucket,), device=dev, dtype=torch.int64)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_far_pos = (
                    torch.zeros((B_bucket, self.core.ctx_bridge.far_window), device=dev, dtype=torch.int64)
                    if (self.core.ctx_bridge is not None and self.cfg.enable_two_scale_ctx)
                    else None
                )
                cg_t1_d = torch.full((B_bucket, K), -1, device=dev, dtype=torch.int32)
                cg_t1_m = torch.zeros((B_bucket, K), device=dev, dtype=torch.bool)

                _ = self.core.rollout_parallel_k_steps_gpu(
                    cg_z,
                    cg_h,
                    K=K,
                    t1_drafts=cg_t1_d,
                    t1_mask=cg_t1_m,
                    ctx_ring=cg_ctx_ring,
                    ctx_len=cg_ctx_len,
                    far_ring=cg_far_ring,
                    far_len=cg_far_len,
                    cur_pos=cg_cur_pos,
                    far_positions=cg_far_pos,
                    h_rejected=cg_h_rej,
                    temperature=0.0,
                )

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._cg_mem_pool):
                    cg_out = self.core.rollout_parallel_k_steps_gpu(
                        cg_z,
                        cg_h,
                        K=K,
                        t1_drafts=cg_t1_d,
                        t1_mask=cg_t1_m,
                        ctx_ring=cg_ctx_ring,
                        ctx_len=cg_ctx_len,
                        far_ring=cg_far_ring,
                        far_len=cg_far_len,
                        cur_pos=cg_cur_pos,
                        far_positions=cg_far_pos,
                        h_rejected=cg_h_rej,
                        temperature=0.0,
                    )

        self.graph_capture_count += 1
        entry = {
            "graph": g,
            "z": cg_z,
            "h": cg_h,
            "h_rej": cg_h_rej,
            "ctx_ring": cg_ctx_ring,
            "ctx_len": cg_ctx_len,
            "far_ring": cg_far_ring,
            "far_len": cg_far_len,
            "cur_pos": cg_cur_pos,
            "far_pos": cg_far_pos,
            "t1_d": cg_t1_d,
            "t1_m": cg_t1_m,
            "out": cg_out,
        }
        self._par_cg_pool[key] = entry
        return entry

    @torch.no_grad()
    def propose(
        self,
        slot_ids: torch.Tensor,
        K: int = 5,
        *,
        n_prefill_chunk: int = 0,
        temperature: float = 0.0,
        active_sids_cpu: Sequence[int] | None = None,
        bypass_controllers: bool = False,
        _in_lora_dispatch: bool = False,
    ) -> torch.Tensor:
        """100% zero-sync `[B, K]` int32 draft proposal (Rank-0 TP master broadcasts to all ranks).

        Wires all Core1DS2-Next P1 upgrades live on the hot path:
          - `SpeculateOrLearnController` (SM training pause + compute/MoE abstention gate)
          - `VerifyCostCalibrator.select_optimal_k` dynamic horizon K
          - Two-Scale `OpaqueContextBridge` (`Near-64 + Salient-Far-64` up to `pos=1,000,000+`)
          - `DASH` rejected-`h` carry (`slot_rejected_h`)
          - `Core1DS2-Parallel` 1-pass multi-horizon readout (`rollout_parallel_k_steps_gpu`)
          - `DSpruce` exact shortlist normalization (`T > 0` lossless `q(d)` in `self.last_dspruce_state`)
          - `NativeCudaBatchEngine.moe_knapsack_dev` (with `graph_bucket_tokens` & MoE expert footprint)
          - Per-tenant `TenantIsolatedSuffixCache` same-session compounding across 100+ turns
        """
        B = int(slot_ids.shape[0])
        K = int(K)
        self.last_dspruce_state = None

        if not self.mounted:
            return torch.full((B, K), -1, dtype=torch.int32, device=self.device)

        if not self.is_tp_master:
            out = torch.empty((B, K), dtype=torch.int32, device=self.device)
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        # Gate 8 + LiveStepCostRoofline auto-shadow guard (SPMD-safe: still broadcasts -1s to TP ranks!)
        if self.is_bypass_active() or self.should_roofline_shadow(batch_size=B):
            out = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.trainer is not None
        assert self.alpha_ema is not None and self.propose_steps is not None

        # Concurrent per-`lora_id` / `(tenant_id, lora_id)` adapter routing on propose():
        # Swaps live weights in-place (`copy_`, 0 CUDA-graph recaptures!) and partitions heterogeneous
        # multi-LoRA batches so each request drafts with its exact own LoRA adapter (zero bleed!).
        _is_cap_prop = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if (
            not _in_lora_dispatch
            and not _is_cap_prop
            and B > 0
            and K > 0
            and self.cfg.enable_online_training
            and (self._slot_loras or self._slot_tenants or self.cfg.trusted_team_mode)
            and self.trainer._adapter_bank
        ):
            sids_prop = (
                active_sids_cpu
                if active_sids_cpu is not None
                else (slot_ids.tolist() if slot_ids.device.type == "cpu" else None)
            )
            if sids_prop is not None and len(sids_prop) >= B:
                prop_keys = [
                    (self.resolve_slot_adapter_key(int(sids_prop[i])) if int(sids_prop[i]) >= 0 else None)
                    for i in range(B)
                ]
                uniq_pk = [k for k in dict.fromkeys(prop_keys) if k is not None]
                if len(uniq_pk) == 1:
                    if uniq_pk[0] != self.trainer._active_adapter_key:
                        self.trainer.switch_adapter(uniq_pk[0])
                        if self._native is not None:
                            self._native.sync_adapter_from_core(self.core)
                            self._native_synced_adapter_version = int(self.trainer._adapter_version)
                elif len(uniq_pk) > 1:
                    groups_p: dict[str | None, list[int]] = {}
                    for i_p, k_p in enumerate(prop_keys):
                        groups_p.setdefault(k_p, []).append(i_p)
                    out_mixed = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
                    for k_p, r_idxs in groups_p.items():
                        if k_p is not None and k_p != self.trainer._active_adapter_key:
                            self.trainer.switch_adapter(k_p)
                            if self._native is not None:
                                self._native.sync_adapter_from_core(self.core)
                                self._native_synced_adapter_version = int(self.trainer._adapter_version)
                        idx_t_p = torch.tensor(r_idxs, dtype=torch.long, device=slot_ids.device)
                        sub_sids_cpu = [int(sids_prop[i_r]) for i_r in r_idxs]
                        sub_out = self.propose(
                            slot_ids.index_select(0, idx_t_p),
                            K=K,
                            n_prefill_chunk=n_prefill_chunk,
                            temperature=temperature,
                            active_sids_cpu=sub_sids_cpu,
                            bypass_controllers=bypass_controllers,
                            _in_lora_dispatch=True,
                        )
                        out_mixed[idx_t_p.to(device=self.device)] = sub_out
                    self.propose_steps.add_(1)
                    self._hud_propose_steps_cpu += 1
                    if self.tp_group is not None and dist.is_initialized():
                        dist.broadcast(out_mixed, src=self.tp_src_rank, group=self.tp_group)
                    return out_mixed

        # Non-blocking 2 µs in-place adapter swap (0 CUDA-graph recaptures!)
        swapped = False
        if self.cfg.enable_online_training:
            swapped = self.trainer.maybe_swap_live_weights()
        adapter_ver_dirty = (
            self.trainer is not None
            and int(self.trainer._adapter_version) != int(self._native_synced_adapter_version)
        )
        if self._native is not None and (swapped or self._native_ema_dirty or adapter_ver_dirty):
            self._native.sync_adapter_from_core(self.core)
            self._native_ema_dirty = False
            if self.trainer is not None:
                self._native_synced_adapter_version = int(self.trainer._adapter_version)

        if not _in_lora_dispatch:
            self.propose_steps.add_(1)
            self._hud_propose_steps_cpu += 1

        if B == 0 or K <= 0:
            out = torch.full((B, max(0, K)), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        # ManifoldKV burst-demotion throttle: cap draft horizon K while KV cache is actively demoting
        K_orig = K
        K = self.parallel_guard.effective_k_cap(K)
        if K <= 0:
            self._hud_last_k = 0
            out = torch.full((B, K_orig), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out
        self._hud_last_k = int(K)

        # Speculate-or-Learn SM controller (`2612.00081`): pause background training AND gate saturated speculation
        if self.cfg.enable_speculate_or_learn:
            self._sm_controller_calls += 1
            allow_spec_sm, allow_train_sm = self.sm_controller.decide(
                batch_size=B,
                k_spec=(1 if self.cfg.enable_knapsack else K),
                alpha_ema=self._hud_alpha_ema_cpu,
                t_ar_ms=max(1.0, self.roofline.t_ar_ms if self.roofline.ar_samples > 0 else self.verify_cost.costs_ms[1]),
                draft_cost_ms=float(self.cfg.draft_cost_ms),
                n_prefill_chunk=int(n_prefill_chunk),
                m_budget=int(self.cfg.m_budget),
            )
            if self.trainer is not None:
                self.trainer.set_sm_pause(not allow_train_sm)
            if self.cfg.enforce_sm_speculate_gate and (not allow_spec_sm) and (not bypass_controllers):
                out = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
                if self.tp_group is not None and dist.is_initialized():
                    dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
                return out

        # VerifyCostCalibrator dynamic K selection (MoE + CUDA-graph padding + fast-target abstention!)
        if self.cfg.enable_verify_cost_k and K > 0 and (not bypass_controllers):
            self._verify_cost_k_calls += 1
            a_cpu = max(0.05, min(0.98, float(self._hud_alpha_ema_cpu)))
            confs_vc = [a_cpu ** (j + 1) for j in range(K)]
            k_opt = self.verify_cost.select_optimal_k(
                confs_vc,
                max_k=K,
                draft_cost_ms=float(self.cfg.draft_cost_ms),
                conf_pow=float(self.cfg.verify_conf_pow),
                batch_size=B,
                m_budget=int(self.cfg.m_budget),
            )
            if k_opt <= 0:
                out = torch.full((B, K_orig), -1, dtype=torch.int32, device=self.device)
                if self.tp_group is not None and dist.is_initialized():
                    dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
                return out
            K = min(K_orig, int(k_opt))

        # Enterprise Knapsack fast-exit when chunked prefill or B >= m_budget saturates compute ridge
        if self.cfg.enable_knapsack:
            spare_budget = max(0, int(self.cfg.m_budget) - int(n_prefill_chunk) - B)
            if spare_budget == 0:
                out = torch.full((B, K_orig), -1, dtype=torch.int32, device=self.device)
                if self.tp_group is not None and dist.is_initialized():
                    dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
                return out
        elif B > self.cfg.max_draft_batch:
            # Legacy high-batch circuit breaker (B > max_draft_batch -> bypass drafting)
            out = torch.full((B, K_orig), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = s_raw.clamp(0, self.cfg.max_slots - 1)

        # Tier-1 GPU 2..8-gram suffix consensus lookup across all B requests (CUDA-graphed 1-kernel Triton -> ~8 us!)
        t1_mask_u8_cached: torch.Tensor | None = None
        is_capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if self.cfg.enable_tier1:
            if (
                self.cfg.enable_cuda_graphs
                and self.device.type == "cuda"
                and not is_capturing
                and B <= self.cfg.max_draft_batch
                and K > 0
            ):
                B_t1 = self._select_bucket(B)
                t1_entry = self._get_or_capture_tier1_propose_graph(B_t1, K, int(self.cfg.tier1_max_ngram))
                t1_entry["s"][:B].copy_(slot_ids.to(device=self.device, dtype=torch.int32))
                if B < B_t1:
                    t1_entry["s"][B:].fill_(-1)
                t1_entry["graph"].replay()
                t1_drafts = t1_entry["drafts"][:B]
                t1_mask = t1_entry["mask"][:B]
                t1_mlen = t1_entry["mlen"][:B]
                t1_mask_u8_cached = t1_entry["mask_u8"][:B]
            elif _HAS_TRITON and self.device.type == "cuda" and K > 0 and K <= 32:
                t1_drafts, t1_mask, t1_mlen, t1_mask_u8_cached = self.tier1.propose_batch_with_mlen(
                    slot_ids, K, max_ngram=self.cfg.tier1_max_ngram, return_mask_u8=True
                )
            else:
                t1_drafts, t1_mask, t1_mlen = self.tier1.propose_batch_with_mlen(
                    s, K, max_ngram=self.cfg.tier1_max_ngram
                )
            # Same-session per-tenant / per-LoRA suffix cache lookup (single batched H2D transfer on CUDA, zero per-slot sync!)
            sids_for_tsc: Sequence[int] | None = None
            if self.tenant_suffix_cache is not None and (self._slot_tenants or self._slot_loras or self.cfg.trusted_team_mode):
                if active_sids_cpu is not None:
                    sids_for_tsc = active_sids_cpu
                elif slot_ids.device.type == "cpu":
                    sids_for_tsc = slot_ids.tolist()
            if sids_for_tsc is not None and self.tenant_suffix_cache is not None:
                hit_rows: list[int] = []
                hit_drafts: list[list[int]] = []
                hit_masks: list[list[bool]] = []
                hit_mlens: list[int] = []
                for b_i, raw_s in enumerate(sids_for_tsc):
                    if b_i >= B or raw_s < 0 or raw_s >= self.cfg.max_slots:
                        continue
                    tid_b = self.resolve_slot_suffix_key(int(raw_s))
                    if tid_b is None:
                        continue
                    tail_ctx = self._slot_tail_cpu.get(int(raw_s))
                    if (not tail_ctx or len(tail_ctx) < 2) and self.device.type == "cpu":
                        tail_ctx = [int(x) for x in self.tier1.hist[int(raw_s), -8:].tolist() if int(x) >= 0]
                    if not tail_ctx or len(tail_ctx) < 2:
                        continue
                    cont, mlen_t = self.tenant_suffix_cache.query_continuation(
                        tid_b,
                        tail_ctx,
                        K,
                        prefix_hash=self._slot_prefix_hash.get(int(raw_s)),
                    )
                    if cont and mlen_t >= 2:
                        n_c = min(len(cont), K)
                        hit_rows.append(b_i)
                        hit_drafts.append(cont[:n_c] + [-1] * (K - n_c))
                        hit_masks.append([True] * n_c + [False] * (K - n_c))
                        hit_mlens.append(int(mlen_t))
                        self._tenant_suffix_hits += 1
                        if mlen_t >= 4 and B < int(self.cfg.fast_bypass_max_batch):
                            self.parallel_guard.mark_suffix_burst(tid_b, ttl_steps=1)
                if hit_rows:
                    if t1_mask_u8_cached is not None:
                        t1_drafts = t1_drafts.clone()
                        t1_mask = t1_mask.clone()
                        t1_mlen = t1_mlen.clone()
                        t1_mask_u8_cached = None
                    hr_t = torch.tensor(hit_rows, dtype=torch.long, device=self.device)
                    hd_t = torch.tensor(hit_drafts, dtype=torch.int32, device=self.device)
                    hm_t = torch.tensor(hit_masks, dtype=torch.bool, device=self.device)
                    hl_t = torch.tensor(hit_mlens, dtype=torch.int32, device=self.device)
                    cur_m = t1_mask.index_select(0, hr_t)
                    fill_m = (~cur_m) & hm_t
                    t1_drafts[hr_t] = torch.where(fill_m, hd_t, t1_drafts.index_select(0, hr_t))
                    t1_mask[hr_t] = cur_m | fill_m
                    t1_mlen[hr_t] = torch.maximum(t1_mlen.index_select(0, hr_t), hl_t)
        else:
            t1_drafts = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
            t1_mask = torch.zeros((B, K), dtype=torch.bool, device=self.device)
            t1_mlen = torch.zeros((B,), dtype=torch.int32, device=self.device)

        use_cg = (
            self.cfg.enable_cuda_graphs
            and self.device.type == "cuda"
            and not is_capturing
            and float(temperature) <= 0.0
        )

        # Fast Tier-1 Early-Exit: when every valid slot has a >=3-gram exact match covering at least
        # min(K, 5) tokens, skip the neural GPU backbone completely (<0.02 ms) and return up to K<=15 tokens!
        k_req_t1 = min(K, 5)
        t1_fast_exit = (
            self.cfg.enable_tier1
            and self._lazy_flush_enabled()
            and not is_capturing
            and k_req_t1 > 0
            and bool((((t1_mlen >= 3) & t1_mask[:, :k_req_t1].all(dim=1)) | (~valid_slot)).all().item())
        )

        used_native_propose_full_batch = False

        # Assemble zero-copy LEND 1-reader frozen target far K/V anchor batch when bound for active slots
        far_kv_batch: tuple[torch.Tensor, torch.Tensor] | None = None
        far_kv_len_batch: torch.Tensor | None = None
        far_kv_pos_batch: torch.Tensor | None = None
        if self._slot_far_kv_anchors and self.core.ctx_bridge is not None:
            sids_lend = active_sids_cpu if active_sids_cpu is not None else (slot_ids.tolist() if slot_ids.device.type == "cpu" else None)
            if sids_lend is not None:
                bound = [self._slot_far_kv_anchors.get(int(rs)) for rs in sids_lend[:B]]
                if any(b_item is not None for b_item in bound):
                    first_k, first_v, _ = next(b_item for b_item in bound if b_item is not None)
                    max_m = max(int(b_item[0].shape[-2]) for b_item in bound if b_item is not None)
                    d_kv = int(first_k.shape[-1])
                    if B == 1 and bound[0] is not None:
                        # Strictly zero-copy view for B=1!
                        k0, v0, p0 = bound[0]
                        far_kv_batch = (k0.unsqueeze(0).to(device=self.device), v0.unsqueeze(0).to(device=self.device))
                        far_kv_len_batch = torch.tensor([int(k0.shape[-2])], dtype=torch.int32, device=self.device)
                        far_kv_pos_batch = p0.unsqueeze(0).to(device=self.device, dtype=torch.int64) if p0 is not None else None
                    else:
                        k_pad = torch.zeros((B, max_m, d_kv), device=self.device, dtype=first_k.dtype)
                        v_pad = torch.zeros((B, max_m, d_kv), device=self.device, dtype=first_v.dtype)
                        l_pad = torch.zeros((B,), device=self.device, dtype=torch.int32)
                        has_any_pos = any((b_item is not None and b_item[2] is not None) for b_item in bound)
                        p_pad = torch.zeros((B, max_m), device=self.device, dtype=torch.int64) if has_any_pos else None
                        for b_i, b_item in enumerate(bound):
                            if b_item is None:
                                continue
                            ki, vi, pi = b_item
                            mi = int(ki.shape[-2])
                            k_pad[b_i, :mi] = ki.to(device=self.device, dtype=first_k.dtype)
                            v_pad[b_i, :mi] = vi.to(device=self.device, dtype=first_v.dtype)
                            l_pad[b_i] = mi
                            if p_pad is not None and pi is not None:
                                p_pad[b_i, :mi] = pi.to(device=self.device, dtype=torch.int64)
                        far_kv_batch = (k_pad, v_pad)
                        far_kv_len_batch = l_pad
                        far_kv_pos_batch = p_pad
                    self._lend_far_kv_calls += 1

        def _run_neural(sel_s: torch.Tensor, sel_t1_d: torch.Tensor, sel_t1_m: torch.Tensor, *, full_batch: bool = True) -> torch.Tensor:
            nonlocal used_native_propose_full_batch
            self._flush_pending_neural(sel_s)
            n_sel = int(sel_s.shape[0])
            # Keep neural rollout horizon identical between native CUDA and PyTorch (hybrid copy+neural when K > 8)
            k_neural = min(K, 5) if K > 8 else K
            sub_t1_d = sel_t1_d[:, :k_neural]
            sub_t1_m = sel_t1_m[:, :k_neural]
            use_lend_this_step = far_kv_batch is not None and full_batch and n_sel == B
            if (
                self._native is not None
                and self._native_out_scratch is not None
                and not use_lend_this_step
                and float(temperature) <= 0.0
                and n_sel <= self._native.max_b
                and k_neural <= self._native.max_k
                and not is_capturing
            ):
                s_i32 = sel_s.to(device=self.device, dtype=torch.int32).contiguous()
                if self.slot_last_h is not None:
                    h_sel = self.slot_last_h[sel_s]
                    # Zero-copy BF16 dispatch into unispec_batch_propose_bf16_dev (or fp32 directly)
                    h_in = h_sel.contiguous() if h_sel.dtype in (torch.bfloat16, torch.float32) else h_sel.float().contiguous()
                else:
                    h_in = None
                ctx_r_in = self.slot_ctx_ring[sel_s] if self.slot_ctx_ring is not None else None
                ctx_l_in = self.slot_ctx_len[sel_s] if self.slot_ctx_len is not None else None
                out_buf = self._native_out_scratch.view(-1)[: n_sel * k_neural].view(n_sel, k_neural)
                t1_u8_arg = (
                    t1_mask_u8_cached
                    if (t1_mask_u8_cached is not None and full_batch and n_sel == B and k_neural == K)
                    else sub_t1_m.to(torch.uint8).contiguous()
                )
                self._native.propose_dev(
                    s_i32,
                    k_neural,
                    h_in,
                    sub_t1_d if sub_t1_d.is_contiguous() else sub_t1_d.contiguous(),
                    t1_u8_arg if t1_u8_arg.is_contiguous() else t1_u8_arg.contiguous(),
                    out_buf,
                    ctx_ring_f16=ctx_r_in,
                    ctx_len_i32=ctx_l_in,
                )
                self._native_propose_calls += 1
                self._cuda_graph_replays += 1
                if full_batch and n_sel == B and k_neural == K:
                    used_native_propose_full_batch = True
                    # Avoid extra out_buf.clone() when Triton circuit-breaker immediately writes a fresh output!
                    neural_out = out_buf if (_HAS_TRITON and self.device.type == "cuda" and K <= 32 and not self.cfg.enable_draft_bridge_chain) else out_buf.clone()
                else:
                    neural_out = out_buf.clone()
            elif self.cfg.enable_parallel_readout or self.core.parallel_head is not None:
                self._parallel_readout_calls += 1
                if use_cg and not use_lend_this_step:
                    B_bucket = self._select_bucket(n_sel)
                    entry = self._get_or_capture_parallel_graph(B_bucket, k_neural)
                    entry["z"][:n_sel].copy_(self.committed_z[sel_s])
                    if entry["h"] is not None and self.slot_last_h is not None:
                        entry["h"][:n_sel].copy_(self.slot_last_h[sel_s].float())
                    if entry["h_rej"] is not None:
                        if self.cfg.enable_dash_carry and self.slot_rejected_h is not None and self.slot_has_rejected_h is not None:
                            hr_m = self.slot_has_rejected_h[sel_s].view(-1, 1)
                            entry["h_rej"][:n_sel].copy_(
                                torch.where(hr_m, self.slot_rejected_h[sel_s].float(), torch.zeros_like(self.slot_rejected_h[sel_s].float()))
                            )
                        else:
                            entry["h_rej"][:n_sel].zero_()
                    if entry["ctx_ring"] is not None and self.slot_ctx_ring is not None and self.slot_ctx_len is not None:
                        entry["ctx_ring"][:n_sel].copy_(self.slot_ctx_ring[sel_s])
                        entry["ctx_len"][:n_sel].copy_(self.slot_ctx_len[sel_s])
                        if n_sel < B_bucket:
                            entry["ctx_len"][n_sel:].zero_()
                    if entry["far_ring"] is not None and self.slot_far_ring is not None and self.slot_far_len is not None:
                        entry["far_ring"][:n_sel].copy_(self.slot_far_ring[sel_s])
                        entry["far_len"][:n_sel].copy_(self.slot_far_len[sel_s])
                        if entry["cur_pos"] is not None and self.slot_cur_pos is not None:
                            entry["cur_pos"][:n_sel].copy_(self.slot_cur_pos[sel_s])
                        if entry["far_pos"] is not None and self.slot_far_positions is not None:
                            entry["far_pos"][:n_sel].copy_(self.slot_far_positions[sel_s])
                        if n_sel < B_bucket:
                            entry["far_len"][n_sel:].zero_()
                    entry["t1_d"][:n_sel].copy_(sub_t1_d)
                    entry["t1_m"][:n_sel].copy_(sub_t1_m)
                    if n_sel < B_bucket:
                        entry["t1_m"][n_sel:].zero_()
                    entry["graph"].replay()
                    self._cuda_graph_replays += 1
                    neural_out = entry["out"][:n_sel].clone()
                else:
                    z_scratch = self.committed_z[sel_s].clone()
                    h_scratch = self.slot_last_h[sel_s].float() if self.slot_last_h is not None else None
                    ctx_r_scratch = self.slot_ctx_ring[sel_s] if self.slot_ctx_ring is not None else None
                    ctx_l_scratch = self.slot_ctx_len[sel_s] if self.slot_ctx_len is not None else None
                    far_r_scratch = (
                        self.slot_far_ring[sel_s]
                        if (self.cfg.enable_two_scale_ctx and self.slot_far_ring is not None)
                        else None
                    )
                    far_l_scratch = (
                        self.slot_far_len[sel_s]
                        if (self.cfg.enable_two_scale_ctx and self.slot_far_len is not None)
                        else None
                    )
                    cur_p_scratch = self.slot_cur_pos[sel_s] if self.slot_cur_pos is not None else None
                    far_p_scratch = (
                        self.slot_far_positions[sel_s]
                        if (self.cfg.enable_two_scale_ctx and self.slot_far_positions is not None)
                        else None
                    )
                    h_rej_scratch = None
                    if self.cfg.enable_dash_carry and self.slot_rejected_h is not None and self.slot_has_rejected_h is not None:
                        hr_m = self.slot_has_rejected_h[sel_s].view(-1, 1)
                        h_rej_scratch = torch.where(
                            hr_m,
                            self.slot_rejected_h[sel_s].float(),
                            torch.zeros_like(self.slot_rejected_h[sel_s].float()),
                        )
                    neural_out = self.core.rollout_parallel_k_steps_gpu(
                        z_scratch,
                        h_scratch,
                        K=k_neural,
                        t1_drafts=sub_t1_d,
                        t1_mask=sub_t1_m,
                        ctx_ring=ctx_r_scratch,
                        ctx_len=ctx_l_scratch,
                        far_ring=far_r_scratch,
                        far_len=far_l_scratch,
                        cur_pos=cur_p_scratch,
                        far_positions=far_p_scratch,
                        far_kv_anchors=(far_kv_batch if use_lend_this_step else None),
                        far_kv_len=(far_kv_len_batch if use_lend_this_step else None),
                        far_kv_positions=(far_kv_pos_batch if use_lend_this_step else None),
                        h_rejected=h_rej_scratch,
                        temperature=float(temperature),
                    )
            elif use_cg and not use_lend_this_step:
                B_bucket = self._select_bucket(n_sel)
                entry = self._get_or_capture_graph(B_bucket, k_neural)
                entry["state"][:n_sel].copy_(self.committed_state[sel_s])
                entry["z"][:n_sel].copy_(self.committed_z[sel_s])
                if entry["h"] is not None and self.slot_last_h is not None:
                    entry["h"][:n_sel].copy_(self.slot_last_h[sel_s].float())
                if entry["h_rej"] is not None:
                    if self.cfg.enable_dash_carry and self.slot_rejected_h is not None and self.slot_has_rejected_h is not None:
                        hr_m = self.slot_has_rejected_h[sel_s].view(-1, 1)
                        entry["h_rej"][:n_sel].copy_(
                            torch.where(hr_m, self.slot_rejected_h[sel_s].float(), torch.zeros_like(self.slot_rejected_h[sel_s].float()))
                        )
                    else:
                        entry["h_rej"][:n_sel].zero_()
                if entry["ctx_ring"] is not None and self.slot_ctx_ring is not None and self.slot_ctx_len is not None:
                    entry["ctx_ring"][:n_sel].copy_(self.slot_ctx_ring[sel_s])
                    entry["ctx_len"][:n_sel].copy_(self.slot_ctx_len[sel_s])
                    if n_sel < B_bucket:
                        entry["ctx_len"][n_sel:].zero_()
                if entry["far_ring"] is not None and self.slot_far_ring is not None and self.slot_far_len is not None:
                    entry["far_ring"][:n_sel].copy_(self.slot_far_ring[sel_s])
                    entry["far_len"][:n_sel].copy_(self.slot_far_len[sel_s])
                    if entry["cur_pos"] is not None and self.slot_cur_pos is not None:
                        entry["cur_pos"][:n_sel].copy_(self.slot_cur_pos[sel_s])
                    if entry["far_pos"] is not None and self.slot_far_positions is not None:
                        entry["far_pos"][:n_sel].copy_(self.slot_far_positions[sel_s])
                    if n_sel < B_bucket:
                        entry["far_len"][n_sel:].zero_()
                entry["t1_d"][:n_sel].copy_(sub_t1_d)
                entry["t1_m"][:n_sel].copy_(sub_t1_m)
                if n_sel < B_bucket:
                    entry["t1_m"][n_sel:].zero_()
                entry["graph"].replay()
                self._cuda_graph_replays += 1
                neural_out = entry["out"][:n_sel].clone()
            else:
                st_scratch = self.committed_state[sel_s].clone()
                z_scratch = self.committed_z[sel_s].clone()
                h_scratch = self.slot_last_h[sel_s].float().clone() if self.slot_last_h is not None else None
                ctx_r_scratch = self.slot_ctx_ring[sel_s].clone() if self.slot_ctx_ring is not None else None
                ctx_l_scratch = self.slot_ctx_len[sel_s].clone() if self.slot_ctx_len is not None else None
                far_r_scratch = (
                    self.slot_far_ring[sel_s].clone()
                    if (self.cfg.enable_two_scale_ctx and self.slot_far_ring is not None)
                    else None
                )
                far_l_scratch = (
                    self.slot_far_len[sel_s].clone()
                    if (self.cfg.enable_two_scale_ctx and self.slot_far_len is not None)
                    else None
                )
                cur_p_scratch = self.slot_cur_pos[sel_s].clone() if self.slot_cur_pos is not None else None
                far_p_scratch = (
                    self.slot_far_positions[sel_s].clone()
                    if (self.cfg.enable_two_scale_ctx and self.slot_far_positions is not None)
                    else None
                )
                h_rej_scratch = None
                if self.cfg.enable_dash_carry and self.slot_rejected_h is not None and self.slot_has_rejected_h is not None:
                    hr_m = self.slot_has_rejected_h[sel_s].view(-1, 1)
                    h_rej_scratch = torch.where(
                        hr_m,
                        self.slot_rejected_h[sel_s].float(),
                        torch.zeros_like(self.slot_rejected_h[sel_s].float()),
                    )
                neural_out = self.core.rollout_k_steps_gpu(
                    st_scratch,
                    z_scratch,
                    h_scratch,
                    K=k_neural,
                    t1_drafts=sub_t1_d,
                    t1_mask=sub_t1_m,
                    ctx_ring=ctx_r_scratch,
                    ctx_len=ctx_l_scratch,
                    far_ring=far_r_scratch,
                    far_len=far_l_scratch,
                    cur_pos=cur_p_scratch,
                    far_positions=far_p_scratch,
                    far_kv_anchors=(far_kv_batch if use_lend_this_step else None),
                    far_kv_len=(far_kv_len_batch if use_lend_this_step else None),
                    far_kv_positions=(far_kv_pos_batch if use_lend_this_step else None),
                    h_rejected=h_rej_scratch,
                    temperature=float(temperature),
                )
            if self.core._last_dspruce_state is not None:
                self.last_dspruce_state = self.core._last_dspruce_state
                self._dspruce_calls += 1
            if k_neural == K:
                return neural_out
            # Hybrid K > 8 stitch: preserve exact Tier-1 tokens across all 0..K, fill non-Tier-1 prefix with neural
            full_out = torch.where(sel_t1_m, sel_t1_d, torch.full_like(sel_t1_d, -1))
            full_out[:, :k_neural] = torch.where(sub_t1_m, sub_t1_d, neural_out)
            return full_out

        if t1_fast_exit:
            out = torch.where(t1_mask, t1_drafts, torch.full_like(t1_drafts, -1))
        elif self.cfg.enable_knapsack and B > self.cfg.max_draft_batch:
            # Top-M high-yield slot pre-selection (0 extra CUDA-graph buckets, ~0.8 ms flat at B=128!)
            slot_a = (
                self.slot_alpha_ema[s]
                if self.slot_alpha_ema is not None
                else torch.full((B,), 0.50, device=self.device, dtype=torch.float32)
            )
            has_t1 = t1_mask.any(dim=1).float()
            req_score = torch.where(valid_slot, slot_a + 0.35 * has_t1, torch.full_like(slot_a, -1.0))
            top_m = int(self.cfg.max_draft_batch)
            _, top_idx = torch.topk(req_score, k=top_m, sorted=False)
            neural_sub = _run_neural(s[top_idx], t1_drafts[top_idx], t1_mask[top_idx], full_batch=False)
            # Non-selected rows still keep exact Tier-1 suffix hits; top-M rows get full neural+Tier-1
            out = torch.where(t1_mask, t1_drafts, torch.full_like(t1_drafts, -1))
            out.index_copy_(0, top_idx, neural_sub)
        else:
            out = _run_neural(s, t1_drafts, t1_mask, full_batch=True)

        # Prefix-chained DraftBridge (`arXiv:2612.23924`): probe suffix matches on [hist || neural_prefix]
        # so 1-2 novel tokens re-enter long verbatim copies cleanly with zero host sync!
        if self.cfg.enable_draft_bridge_chain and self.cfg.enable_tier1 and K >= 3 and not t1_fast_exit:
            n_pref = min(2, K - 1)
            rem_k = K - n_pref
            db_cont, db_len, db_mlen = self.tier1.lookup_continuation_after(
                s,
                out[:, :n_pref],
                min_match=max(2, int(self.cfg.copy_lookup_min_match)),
                max_cont=rem_k,
                max_match=min(16, int(self.cfg.copy_lookup_max_match)),
                max_scan_window=512,
            )
            db_cols = torch.arange(rem_k, device=self.device, dtype=torch.int32).unsqueeze(0)
            db_use = (~t1_mask[:, n_pref:]) & (db_mlen.unsqueeze(1) >= 2) & (db_cols < db_len.unsqueeze(1)) & (db_cont >= 0)
            out = torch.cat([out[:, :n_pref], torch.where(db_use, db_cont, out[:, n_pref:])], dim=1)

        # Pure-GPU rolling-acceptance circuit breaker with 32-step K=2 probe un-latching (zero sync!)
        if _HAS_TRITON and self.device.type == "cuda" and K <= 32:
            out_in = out if out.is_contiguous() else out.contiguous()
            s_cb = slot_ids.to(device=self.device)
            if not s_cb.is_contiguous():
                s_cb = s_cb.contiguous()
            out_masked = torch.empty((B, K), dtype=torch.int32, device=self.device)
            BLOCK_K_CB = max(16, 1 << (K - 1).bit_length())
            _propose_circuit_breaker_kernel[(B,)](
                out_in,
                s_cb,
                self.alpha_ema,
                self.propose_steps,
                out_masked,
                float(self.cfg.alpha_min),
                int(max(1, self.cfg.probe_interval)),
                int(self.cfg.probe_k),
                MAX_SLOTS=self.cfg.max_slots,
                K=K,
                BLOCK_K=BLOCK_K_CB,
            )
            out = out_masked
            k_cols = None
        else:
            low_alpha = self.alpha_ema < self.cfg.alpha_min
            is_probe = (self.propose_steps % max(1, self.cfg.probe_interval)) == 0
            k_cols = torch.arange(K, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, K]
            allow_col = ((~low_alpha) | (is_probe & (k_cols < self.cfg.probe_k))) & valid_slot.unsqueeze(1)
            out = torch.where(allow_col, out, torch.full_like(out, -1))

        # Enterprise Batch-Wide / MoE Knapsack Token Budgeting (zero sync, <50 us parallel CUDA kernel!)
        if self.cfg.enable_knapsack and B >= 2:
            dispatched_native = False
            if self._native is not None and B <= self._native.max_b and K <= self._native.max_k:
                moe_tot = int(self.cfg.moe_num_experts)
                m_moe_spare = (
                    min(spare_budget, max(4, int(round(spare_budget * float(self.cfg.moe_spare_ratio)))))
                    if moe_tot > 0
                    else spare_budget
                )
                pad_bucket = 0
                if self.cfg.cudagraph_capture_sizes:
                    pad_slack = cudagraph_padding_slack(B + int(n_prefill_chunk), self.cfg.cudagraph_capture_sizes)
                    if pad_slack > 0:
                        pad_bucket = B + int(n_prefill_chunk) + pad_slack
                        m_moe_spare = max(m_moe_spare, pad_slack)
                if B * K > m_moe_spare or moe_tot > 0 or pad_bucket > 0:
                    out = out.contiguous()
                    moe_act = (
                        max(1, int(self.cfg.moe_top_k))
                        if moe_tot > 0
                        else 0
                    )
                    surv_ov: torch.Tensor | None = None
                    if not used_native_propose_full_batch:
                        slot_a_ov = (
                            self.slot_alpha_ema[s].clamp(0.05, 0.95)
                            if self.slot_alpha_ema is not None
                            else torch.full((B,), 0.65, device=self.device, dtype=torch.float32)
                        )
                        surv_ov = torch.where(
                            t1_mask,
                            torch.full((B, K), 0.92, device=self.device, dtype=torch.float32),
                            slot_a_ov.unsqueeze(1).expand(B, K),
                        )
                        surv_ov = torch.where(out >= 0, surv_ov, torch.zeros_like(surv_ov)).contiguous()
                    try:
                        dispatched_native = bool(
                            self._native.moe_knapsack_dev(
                                out,
                                m_moe_spare=m_moe_spare,
                                min_cum_surv=float(self.cfg.knapsack_min_marginal_gain),
                                graph_bucket_tokens=pad_bucket,
                                moe_active_experts=moe_act,
                                moe_total_experts=moe_tot,
                                moe_footprint_weight=(0.50 if moe_tot > 0 else 0.0),
                                surv_override_f32=surv_ov,
                            )
                        )
                    except TypeError:
                        dispatched_native = bool(
                            self._native.moe_knapsack_dev(
                                out,
                                m_moe_spare=m_moe_spare,
                                min_cum_surv=float(self.cfg.knapsack_min_marginal_gain),
                            )
                        )
                    if dispatched_native:
                        self._moe_knapsack_calls += 1
            if (not dispatched_native) and B * K > spare_budget:
                slot_a = (
                    self.slot_alpha_ema[s].clamp(0.05, 0.95)
                    if self.slot_alpha_ema is not None
                    else torch.full((B,), 0.65, device=self.device, dtype=torch.float32)
                )
                surv = torch.where(
                    t1_mask,
                    torch.full((B, K), 0.92, device=self.device, dtype=torch.float32),
                    slot_a.unsqueeze(1).expand(B, K),
                )
                surv = torch.where(out >= 0, surv, torch.zeros_like(surv))
                k_per_req = allocate_knapsack_k(
                    surv,
                    m_budget=self.cfg.m_budget,
                    n_prefill_chunk=n_prefill_chunk,
                    min_marginal_gain=self.cfg.knapsack_min_marginal_gain,
                )
                if k_cols is None:
                    k_cols = torch.arange(K, device=self.device, dtype=torch.long).unsqueeze(0)
                out = torch.where(k_cols < k_per_req.unsqueeze(1), out, torch.full_like(out, -1))
                self._moe_knapsack_calls += 1

        if K < K_orig:
            pad_tail = torch.full((B, K_orig - K), -1, dtype=torch.int32, device=self.device)
            out = torch.cat([out, pad_tail], dim=1)

        if self.tp_group is not None and dist.is_initialized():
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
        return out

    def verify_drafts_dspruce(
        self,
        verify_logits: torch.Tensor,
        drafted_tokens: Sequence[int],
        *,
        temperature: float = 0.7,
        batch_row: int = 0,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], int]:
        """Verify drafted tokens losslessly at `T > 0` using `last_dspruce_state` exact `q(d)`."""
        ds = self.last_dspruce_state
        if ds is not None and float(temperature) > 0.0 and batch_row < int(ds["q_shortlist"].shape[0]):
            return dspruce_verify_tokens_lossless(
                verify_logits,
                drafted_tokens,
                temperature=float(temperature),
                shortlist_ids=ds["shortlist_ids"],
                q_shortlist=ds["q_shortlist"][batch_row],
                q_tail=ds["q_tail"][batch_row],
                used_dspruce_mask=ds["used_dspruce"][batch_row],
                generator=generator,
            )
        from unispec.engines.hf_shim import HFUniSpecShim

        return HFUniSpecShim.verify_draft_tokens_lossless(
            verify_logits,
            drafted_tokens,
            temperature=float(temperature),
            generator=generator,
        )

    @torch.no_grad()
    def propose_micro_tree(
        self,
        slot_ids: torch.Tensor,
        *,
        chain_len: int = 4,
        fork_len: int = 2,
        fork_ratio: float = 0.45,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[4-chain + 2-fork]` 1-Fork Micro-Tree proposal for SGLang / FlashInfer tree verification."""
        B = int(slot_ids.shape[0])
        total_n = int(chain_len) + int(fork_len)
        parents = [-1] + list(range(int(chain_len) - 1)) + ([-1] + [int(chain_len) + j - 1 for j in range(1, int(fork_len))] if fork_len > 0 else [])
        parent_idx = torch.tensor(parents, dtype=torch.int32, device=self.device)
        tree_mask = torch.zeros((total_n, total_n), dtype=torch.bool, device=self.device)
        for i in range(int(chain_len)):
            tree_mask[i, : i + 1] = True
        for j in range(int(fork_len)):
            tree_mask[int(chain_len) + j, int(chain_len) : int(chain_len) + j + 1] = True

        if not self.mounted or B == 0:
            return torch.full((B, total_n), -1, dtype=torch.int32, device=self.device), parent_idx, tree_mask

        if not self.is_tp_master:
            out = torch.empty((B, total_n), dtype=torch.int32, device=self.device)
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out, parent_idx, tree_mask

        if self.is_bypass_active():
            out = torch.full((B, total_n), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out, parent_idx, tree_mask

        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.trainer is not None
        if self.cfg.enable_online_training:
            self.trainer.maybe_swap_live_weights()

        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = s_raw.clamp(0, self.cfg.max_slots - 1)
        if self.cfg.enable_tier1:
            t1_d, t1_m = self.tier1.propose_batch(s, int(chain_len))
        else:
            t1_d = torch.full((B, int(chain_len)), -1, dtype=torch.int32, device=self.device)
            t1_m = torch.zeros((B, int(chain_len)), dtype=torch.bool, device=self.device)

        st_scratch = self.committed_state[s].clone()
        z_scratch = self.committed_z[s].clone()
        h_scratch = self.slot_last_h[s].clone() if self.slot_last_h is not None else None
        ctx_r = self.slot_ctx_ring[s].clone() if self.slot_ctx_ring is not None else None
        ctx_l = self.slot_ctx_len[s].clone() if self.slot_ctx_len is not None else None
        out, parent_idx, tree_mask = self.core.rollout_micro_tree_gpu(
            st_scratch,
            z_scratch,
            h_scratch,
            chain_len=int(chain_len),
            fork_len=int(fork_len),
            fork_ratio=float(fork_ratio),
            t1_drafts=t1_d,
            t1_mask=t1_m,
            ctx_ring=ctx_r,
            ctx_len=ctx_l,
        )
        out = torch.where(valid_slot.unsqueeze(1), out, torch.full_like(out, -1))
        if self.tp_group is not None and dist.is_initialized():
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
        return out, parent_idx, tree_mask

    @torch.no_grad()
    def propose_dynamic_burst(
        self,
        slot_ids: torch.Tensor,
        *,
        k_neural: int = 5,
        max_burst: int = 128,
        n_prefill_chunk: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loopy-style dynamic copy-lookup burst: `[neural_block (k_neural)] + [copy_continuation (0..112)]`.

        Automatically ramps copy-lookup extension through `LOOKUP_STEPS = (0, 16, 48, 112)` whenever
        the neural block is accepted whole OR a strong suffix match (`>= copy_lookup_strong_match`)
        is detected on `[slot_history || neural_block]`.
        Returns `(drafts: int32[B, L_max], k_eff: int32[B], n_lookup: int32[B])` (zero host sync).
        """
        B = int(slot_ids.shape[0])
        self._any_dynamic_burst_active = True
        k_n = max(1, int(k_neural))
        cap_burst = max(k_n, int(max_burst))
        lookup_cap = 0 if self.parallel_guard.kv_demotion_active else min(int(self.cfg.copy_lookup_max), max(0, cap_burst - k_n))
        total_cols = k_n + lookup_cap

        if not self.mounted or B == 0:
            z = torch.zeros((B,), dtype=torch.int32, device=self.device)
            return torch.full((B, total_cols), -1, dtype=torch.int32, device=self.device), z, z

        if not self.is_tp_master:
            out = torch.empty((B, total_cols), dtype=torch.int32, device=self.device)
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            k_eff = (out >= 0).sum(dim=1).to(torch.int32)
            n_lkp = (k_eff - k_n).clamp(min=0)
            return out, k_eff, n_lkp

        if self.is_bypass_active() or self.should_roofline_shadow(batch_size=B):
            out = torch.full((B, total_cols), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            z = torch.zeros((B,), dtype=torch.int32, device=self.device)
            return out, z, z

        assert self.tier1 is not None
        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = s_raw.clamp(0, self.cfg.max_slots - 1)

        # Step 1: Produce base neural/Tier-1 block of length k_n
        base_block = self.propose(slot_ids, K=k_n, n_prefill_chunk=n_prefill_chunk)  # [B, k_n]
        n_block = (base_block >= 0).sum(dim=1).to(torch.int32)  # [B]

        # Step 2: Check post-neural copy-lookup continuation on [hist[s] || base_block]
        if lookup_cap > 0 and self.cfg.enable_tier1:
            lvl = (
                self.slot_lookup_level[s]
                if self.slot_lookup_level is not None
                else torch.zeros((B,), dtype=torch.int32, device=self.device)
            )
            strong_m = int(self.cfg.copy_lookup_strong_match)
            max_lvl = max(0, int(self._lookup_steps_lut.numel()) - 1)
            strong_lvl = min(max_lvl, max(0, int(self.cfg.copy_lookup_strong_level)))
            steps_lut = self._lookup_steps_lut

            cont_toks, cont_len, matched_len = self.tier1.lookup_continuation_after(
                s,
                base_block,
                min_match=int(self.cfg.copy_lookup_min_match),
                max_cont=lookup_cap,
                max_match=int(self.cfg.copy_lookup_max_match),
            )
            is_strong = (strong_m > 0) & (matched_len >= strong_m)
            eff_lvl = torch.where(
                is_strong,
                torch.maximum(lvl, torch.full_like(lvl, strong_lvl)),
                lvl,
            ).clamp(0, max_lvl)
            allowed_more = steps_lut[eff_lvl.long()].clamp(max=lookup_cap)
            # Only append lookup when full base block is valid and (lvl > 0 or strong match)
            can_append = valid_slot & (n_block == k_n) & ((lvl > 0) | is_strong)
            n_more = torch.where(can_append, torch.minimum(cont_len, allowed_more), torch.zeros_like(cont_len))

            c_offs = torch.arange(lookup_cap, device=self.device, dtype=torch.int32).unsqueeze(0)
            c_keep = c_offs < n_more.unsqueeze(1)
            cont_masked = torch.where(c_keep, cont_toks, torch.full_like(cont_toks, -1))
            out = torch.cat([base_block, cont_masked], dim=1)
        else:
            n_more = torch.zeros((B,), dtype=torch.int32, device=self.device)
            out = base_block

        if self.slot_last_n_block is not None and self.slot_last_n_more is not None:
            self.slot_last_n_block[s] = torch.where(valid_slot, n_block, self.slot_last_n_block[s])
            self.slot_last_n_more[s] = torch.where(valid_slot, n_more, self.slot_last_n_more[s])

        out = torch.where(valid_slot.unsqueeze(1), out, torch.full_like(out, -1))
        k_eff = (out >= 0).sum(dim=1).to(torch.int32)
        if self.tp_group is not None and dist.is_initialized():
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
        return out, k_eff, n_more

    @torch.no_grad()
    def propose_best_first_tree(
        self,
        slot_ids: torch.Tensor,
        *,
        budget: int = 15,
        beam_width: int = 2,
        max_depth: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loopy-style `budget`-node best-first draft tree via byte-trie beam search + verifier entropy.

        Returns `(tokens [B, budget], parent_idx [B, budget], tree_mask [B, budget, budget],
        node_logps [B, budget], is_chain [B])`.
        """
        B = int(slot_ids.shape[0])
        M = max(1, int(budget))
        if not self.mounted or B == 0:
            return (
                torch.full((B, M), -1, dtype=torch.int32, device=self.device),
                torch.full((B, M), -1, dtype=torch.int32, device=self.device),
                torch.zeros((B, M, M), dtype=torch.bool, device=self.device),
                torch.full((B, M), -1.0e9, dtype=torch.float32, device=self.device),
                torch.zeros((B,), dtype=torch.bool, device=self.device),
            )

        if not self.is_tp_master:
            tokens = torch.empty((B, M), dtype=torch.int32, device=self.device)
            parent_idx = torch.empty((B, M), dtype=torch.int32, device=self.device)
            dist.broadcast(tokens, src=self.tp_src_rank, group=self.tp_group)
            dist.broadcast(parent_idx, src=self.tp_src_rank, group=self.tp_group)
            tree_mask = torch.zeros((B, M, M), dtype=torch.bool, device=self.device)
            b_idx = torch.arange(B, device=self.device, dtype=torch.long)
            for m in range(M):
                vm = tokens[:, m] >= 0
                pm = parent_idx[:, m]
                if m > 0:
                    par_anc = tree_mask[b_idx, pm.clamp(0, m - 1).long(), :]
                    tree_mask[:, m, :] = torch.where((vm & (pm >= 0)).unsqueeze(1), par_anc, tree_mask[:, m, :])
                tree_mask[:, m, m] = vm
            exp_par = torch.arange(-1, M - 1, device=self.device, dtype=torch.int32).unsqueeze(0)
            is_valid = tokens >= 0
            is_chain = ((~is_valid) | (parent_idx == exp_par)).all(dim=1) & is_valid[:, 0]
            return tokens, parent_idx, tree_mask, torch.zeros((B, M), dtype=torch.float32, device=self.device), is_chain

        if self.is_bypass_active():
            tokens = torch.full((B, M), -1, dtype=torch.int32, device=self.device)
            parent_idx = torch.full((B, M), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(tokens, src=self.tp_src_rank, group=self.tp_group)
                dist.broadcast(parent_idx, src=self.tp_src_rank, group=self.tp_group)
            return (
                tokens,
                parent_idx,
                torch.zeros((B, M, M), dtype=torch.bool, device=self.device),
                torch.full((B, M), -1.0e9, dtype=torch.float32, device=self.device),
                torch.zeros((B,), dtype=torch.bool, device=self.device),
            )

        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.trainer is not None
        if self.cfg.enable_online_training:
            self.trainer.maybe_swap_live_weights()

        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = s_raw.clamp(0, self.cfg.max_slots - 1)
        self._flush_pending_neural(s)

        if self.cfg.enable_tier1:
            t1_d, t1_m = self.tier1.propose_batch(s, min(M, int(max_depth)))
        else:
            t1_d = None
            t1_m = None

        st_scratch = self.committed_state[s].clone()
        z_scratch = self.committed_z[s].clone()
        h_scratch = self.slot_last_h[s].clone() if self.slot_last_h is not None else None
        ctx_r = self.slot_ctx_ring[s].clone() if self.slot_ctx_ring is not None else None
        ctx_l = self.slot_ctx_len[s].clone() if self.slot_ctx_len is not None else None
        f_ent = self.slot_last_entropy[s] if self.slot_last_entropy is not None else None

        tokens, parent_idx, tree_mask, node_logps, is_chain = self.core.rollout_best_first_tree_gpu(
            st_scratch,
            z_scratch,
            h_scratch,
            budget=M,
            beam_width=int(beam_width),
            max_depth=int(max_depth),
            t1_drafts=t1_d,
            t1_mask=t1_m,
            ctx_ring=ctx_r,
            ctx_len=ctx_l,
            frontier_entropy=f_ent,
        )
        tokens = torch.where(valid_slot.unsqueeze(1), tokens, torch.full_like(tokens, -1))
        parent_idx = torch.where(valid_slot.unsqueeze(1), parent_idx, torch.full_like(parent_idx, -1))
        tree_mask = torch.where(valid_slot.view(B, 1, 1), tree_mask, torch.zeros_like(tree_mask))
        node_logps = torch.where(valid_slot.unsqueeze(1), node_logps, torch.full_like(node_logps, -1.0e9))
        is_chain = is_chain & valid_slot

        if self.tp_group is not None and dist.is_initialized():
            dist.broadcast(tokens, src=self.tp_src_rank, group=self.tp_group)
            dist.broadcast(parent_idx, src=self.tp_src_rank, group=self.tp_group)
        return tokens, parent_idx, tree_mask, node_logps, is_chain

    @torch.no_grad()
    def rerank_candidate_lattice(
        self,
        candidate_ids: torch.Tensor,      # [B, S, K_cand] int64/int32
        candidate_log_probs: torch.Tensor,# [B, S, K_cand] float
        pass_hidden: torch.Tensor,        # [B, S, d_u]
        anchor_hidden: torch.Tensor,      # [B, d_u]
        *,
        mode: str = "greedy",             # "greedy" | "viterbi"
    ) -> torch.Tensor:
        """Score a `[B, S, K_cand]` draft candidate lattice jointly via `LiLiCorrHead` (#1391)."""
        if self.lattice_reranker is None or self.core is None:
            return candidate_ids[:, :, 0].to(dtype=torch.int32)
        from unispec.models.lattice_reranker import LatticeScores

        B, S, Kc = candidate_ids.shape
        flat_ids = candidate_ids.reshape(-1).clamp(min=0)
        tok_emb = self.core.lookup_token_embed(flat_ids).view(B, S, Kc, -1).to(dtype=self.dtype)
        start, pairs = self.lattice_reranker(
            tok_emb,
            candidate_log_probs,
            pass_hidden.to(dtype=self.dtype),
            anchor_hidden.to(dtype=self.dtype),
        )
        scores = LatticeScores(candidate_ids=candidate_ids, start=start, pairs=pairs)
        picked = scores.viterbi_ids() if mode == "viterbi" else scores.greedy_ids()
        return picked.to(dtype=torch.int32)

    @torch.no_grad()
    def on_finish(self, slot_ids: torch.Tensor, *, freed_sids_cpu: Sequence[int] | None = None) -> None:
        """Reset finished slots' committed state & Tier-1 history (zero sync, safe on -1)."""
        if not self.mounted or not self.is_tp_master or slot_ids.numel() == 0:
            return
        assert self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.slot_has_h is not None
        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = torch.where(valid, s_raw.clamp(0, self.cfg.max_slots - 1), self._slot_sink_t)
        B = s.shape[0]
        if self._native is not None:
            self._native.reset_slots_dev(slot_ids.to(device=self.device, dtype=torch.int32).contiguous())
        self.committed_state[s] = torch.where(valid.view(B, 1, 1), torch.zeros_like(self.committed_state[s]), self.committed_state[s])
        self.committed_z[s] = torch.where(valid.view(B, 1), torch.zeros_like(self.committed_z[s]), self.committed_z[s])
        if self.slot_last_h is not None:
            self.slot_last_h[s] = torch.where(valid.view(B, 1), torch.zeros_like(self.slot_last_h[s]), self.slot_last_h[s])
        if self.slot_rejected_h is not None and self.slot_has_rejected_h is not None:
            self.slot_rejected_h[s] = torch.where(valid.view(B, 1), torch.zeros_like(self.slot_rejected_h[s]), self.slot_rejected_h[s])
            self.slot_has_rejected_h[s] = torch.where(valid, torch.zeros_like(valid), self.slot_has_rejected_h[s])
        if self.slot_ctx_ring is not None and self.slot_ctx_ptr is not None and self.slot_ctx_len is not None:
            self.slot_ctx_ptr[s] = torch.where(valid, torch.zeros_like(self.slot_ctx_ptr[s]), self.slot_ctx_ptr[s])
            self.slot_ctx_len[s] = torch.where(valid, torch.zeros_like(self.slot_ctx_len[s]), self.slot_ctx_len[s])
            self.slot_ctx_ring[s] = torch.where(valid.view(B, 1, 1), torch.zeros_like(self.slot_ctx_ring[s]), self.slot_ctx_ring[s])
        if self.slot_far_ring is not None and self.slot_far_len is not None:
            self.slot_far_len[s] = torch.where(valid, torch.zeros_like(self.slot_far_len[s]), self.slot_far_len[s])
            self.slot_far_ring[s] = torch.where(valid.view(B, 1, 1), torch.zeros_like(self.slot_far_ring[s]), self.slot_far_ring[s])
        if self.slot_far_positions is not None:
            self.slot_far_positions[s] = torch.where(valid.view(B, 1), torch.zeros_like(self.slot_far_positions[s]), self.slot_far_positions[s])
        if self.slot_far_salience is not None:
            self.slot_far_salience[s] = torch.where(valid.view(B, 1), torch.full_like(self.slot_far_salience[s], -1.0), self.slot_far_salience[s])
        if self.slot_cur_pos is not None:
            self.slot_cur_pos[s] = torch.where(valid, torch.zeros_like(self.slot_cur_pos[s]), self.slot_cur_pos[s])
        self.slot_has_h[s] = torch.where(valid, torch.zeros_like(valid), self.slot_has_h[s])
        if self.pending_neural_toks is not None and self.pending_neural_len is not None:
            self.pending_neural_toks[s] = torch.where(
                valid.view(B, 1), torch.full_like(self.pending_neural_toks[s], -1), self.pending_neural_toks[s]
            )
            self.pending_neural_len[s] = torch.where(
                valid, torch.zeros_like(self.pending_neural_len[s]), self.pending_neural_len[s]
            )
        self.tier1.hist[s] = torch.where(valid.view(B, 1), torch.full_like(self.tier1.hist[s], -1), self.tier1.hist[s])
        self.tier1.lens[s] = torch.where(valid, torch.zeros_like(self.tier1.lens[s]), self.tier1.lens[s])
        if self.slot_alpha_ema is not None:
            self.slot_alpha_ema[s] = torch.where(valid, torch.full_like(self.slot_alpha_ema[s], 0.65), self.slot_alpha_ema[s])
        if self.slot_last_entropy is not None:
            self.slot_last_entropy[s] = torch.where(valid, torch.full_like(self.slot_last_entropy[s], -1.0), self.slot_last_entropy[s])
        if self.slot_last_margin is not None:
            self.slot_last_margin[s] = torch.where(valid, torch.full_like(self.slot_last_margin[s], -1.0), self.slot_last_margin[s])
        if self.slot_lookup_level is not None:
            self.slot_lookup_level[s] = torch.where(valid, torch.zeros_like(self.slot_lookup_level[s]), self.slot_lookup_level[s])
        if self.slot_last_n_block is not None:
            self.slot_last_n_block[s] = torch.where(valid, torch.zeros_like(self.slot_last_n_block[s]), self.slot_last_n_block[s])
        if self.slot_last_n_more is not None:
            self.slot_last_n_more[s] = torch.where(valid, torch.zeros_like(self.slot_last_n_more[s]), self.slot_last_n_more[s])

        if self._slot_tail_cpu or self._slot_far_kv_anchors or self._slot_prefix_hash or self._slot_loras:
            if freed_sids_cpu is not None:
                for raw_s in freed_sids_cpu:
                    self._slot_tail_cpu.pop(int(raw_s), None)
                    self._slot_far_kv_anchors.pop(int(raw_s), None)
                    self._slot_prefix_hash.pop(int(raw_s), None)
                    self._slot_loras.pop(int(raw_s), None)
            elif slot_ids.device.type == "cpu":
                for raw_s in slot_ids.tolist():
                    self._slot_tail_cpu.pop(int(raw_s), None)
                    self._slot_far_kv_anchors.pop(int(raw_s), None)
                    self._slot_prefix_hash.pop(int(raw_s), None)
                    self._slot_loras.pop(int(raw_s), None)
            elif (
                self.device.type != "cuda"
                or (not torch.cuda.is_current_stream_capturing() and int(torch.cuda.get_sync_debug_mode()) == 0)
            ):
                for raw_s in slot_ids.detach().cpu().tolist():
                    self._slot_tail_cpu.pop(int(raw_s), None)
                    self._slot_far_kv_anchors.pop(int(raw_s), None)
                    self._slot_prefix_hash.pop(int(raw_s), None)
                    self._slot_loras.pop(int(raw_s), None)
            else:
                self._slot_tail_cpu.clear()
                self._slot_far_kv_anchors.clear()
                self._slot_prefix_hash.clear()
                self._slot_loras.clear()
        self._hud_requests_finished += int(B)
        if self.cfg.enable_online_training and self.cfg.replay.train_only_on_finish and self.trainer is not None:
            self.trainer.maybe_trigger_train()

        # Periodic non-hot-path off-thread async adapter persistence (serialized; never piles up threads!)
        if (
            self._auto_adapter_path is not None
            and self.trainer is not None
            and self.cfg.adapter_save_every_swaps > 0
            and (self.trainer._swaps_applied - self._last_saved_swaps) >= self.cfg.adapter_save_every_swaps
        ):
            should_spawn = False
            with self._save_lock:
                if not self._save_in_progress:
                    self._save_in_progress = True
                    self._last_saved_swaps = int(self.trainer._swaps_applied)
                    should_spawn = True
            if should_spawn:
                def _bg_save(p_save: Path) -> None:
                    try:
                        self.save_adapter(p_save)
                    finally:
                        with self._save_lock:
                            self._save_in_progress = False

                threading.Thread(
                    target=_bg_save,
                    args=(self._auto_adapter_path,),
                    daemon=True,
                ).start()

    def _start_hud_publisher_if_configured(self) -> None:
        hud_path = os.environ.get("UNISPEC_HUD_STATS_PATH", "").strip()
        if not hud_path or not self.is_tp_master or self._hud_thread is not None:
            return
        stop_ev = threading.Event()
        self._hud_stop_event = stop_ev
        t0 = time.monotonic()

        def _loop() -> None:
            prev_t = t0
            prev_obs = 0
            prev_toks = 0
            while not stop_ev.wait(0.5):
                if self._hud_paused:
                    continue
                try:
                    # Zero-sync metrics read on the 2 Hz HUD thread (NEVER execute GPU .item() stalls!)
                    m = self.get_metrics(allow_gpu_sync=False)
                    now = time.monotonic()
                    dt = max(1e-3, now - prev_t)
                    obs = int(m.get("observe_steps", 0))
                    toks = int(self._hud_committed_tokens)
                    alpha = float(m.get("alpha_ema", 0.0))
                    k_active = int(self._hud_last_k)
                    tau_est = 1.0 + sum((alpha ** j) for j in range(1, max(1, k_active) + 1)) if obs > 0 else 1.0
                    tok_s = float(max(0, toks - prev_toks)) / dt
                    if tok_s <= 0.0 and obs > prev_obs:
                        tok_s = float(obs - prev_obs) * tau_est / dt
                    prev_t, prev_obs, prev_toks = now, obs, toks
                    m.update(
                        {
                            "ts": now,
                            "uptime_s": round(now - t0, 1),
                            "k_active": k_active,
                            "tau_est": round(tau_est, 3),
                            "tok_s": round(tok_s, 1),
                            "requests_finished": int(self._hud_requests_finished),
                            "phase": (
                                "GEAR-2 ACTIVE"
                                if m.get("gear2_trained")
                                else ("WARMING" if m.get("swaps_applied", 0) > 0 else "COLD")
                            ),
                        }
                    )
                    tmp = f"{hud_path}.{os.getpid()}.tmp"
                    with open(tmp, "w", encoding="utf-8") as fh:
                        json.dump(m, fh)
                    os.replace(tmp, hud_path)
                except Exception:
                    pass

        th = threading.Thread(target=_loop, name="unispec-hud-pub", daemon=True)
        th.start()
        self._hud_thread = th

    def set_bypass(self, enabled: bool | None) -> None:
        """Zero-restart runtime kill-switch (`True` = bypass to Vanilla AR, `False` = force on, `None` = follow env)."""
        self._bypass_override = enabled

    def is_bypass_active(self) -> bool:
        if self._bypass_override is not None:
            return bool(self._bypass_override)
        return os.environ.get("UNISPEC_BYPASS", "0").strip().lower() in ("1", "true", "yes", "on")

    def get_metrics(self, *, allow_gpu_sync: bool = True) -> dict[str, Any]:
        """Export structured live telemetry for Prometheus / SRE observability.

        Pass `allow_gpu_sync=False` (used by the 2 Hz HUD thread) to avoid ANY `.item()` GPU stalls!
        """
        if not self.mounted or not self.is_tp_master:
            return {"mounted": self.mounted, "tp_rank": self.tp_rank, "bypass_active": self.is_bypass_active()}
        if allow_gpu_sync:
            alpha_val = round(float(self.alpha_ema.item()), 4) if self.alpha_ema is not None else 0.0
            self._hud_alpha_ema_cpu = alpha_val
            prop_steps = int(self.propose_steps.item()) if self.propose_steps is not None else 0
            obs_steps = int(self.observe_steps.item()) if self.observe_steps is not None else 0
            ema_cnt = (
                int(self.core.bridge.ema_count.item())
                if (self.core is not None and self.core.bridge is not None)
                else 0
            )
        else:
            alpha_val = round(float(self._hud_alpha_ema_cpu), 4)
            prop_steps = int(self._hud_propose_steps_cpu)
            obs_steps = int(self._hud_observe_steps_cpu)
            ema_cnt = int(self._observe_hidden_rows_cpu)
        return {
            "mounted": True,
            "tp_rank": self.tp_rank,
            "bypass_active": self.is_bypass_active(),
            "alpha_ema": alpha_val,
            "propose_steps": prop_steps,
            "observe_steps": obs_steps,
            "train_steps": int(self.trainer._train_steps_done) if self.trainer is not None else 0,
            "gear2_trained": bool(self.trainer._g2_trained) if self.trainer is not None else False,
            "swaps_applied": int(self.trainer._swaps_applied) if self.trainer is not None else 0,
            "watchdog_resets": int(self.trainer.watchdog_resets) if self.trainer is not None else 0,
            "ema_count": ema_cnt,
            "profile": str(self.cfg.profile),
            "tenant_isolation_mode": str(self.cfg.tenant_isolation_mode),
            "trusted_team_mode": bool(self.cfg.trusted_team_mode),
            "max_lora_adapters": int(self.trainer._effective_max_adapters()) if self.trainer is not None else int(self.cfg.max_lora_adapters),
            "adapter_bank": self.trainer.get_adapter_bank_stats() if self.trainer is not None else {},
            "lora_routed_batches": int(self._lora_routed_batches),
            "mixed_tenant_blocked": int(self._mixed_tenant_batch_blocked),
            "ridge_fits": int(self._ridge_fits),
            "dash_carry_calls": int(self._dash_carry_calls),
            "far_ctx_updates": int(self._far_ctx_updates),
            "parallel_readout_calls": int(self._parallel_readout_calls),
            "dspruce_calls": int(self._dspruce_calls),
            "sm_controller_calls": int(self._sm_controller_calls),
            "verify_cost_k_calls": int(self._verify_cost_k_calls),
            "moe_knapsack_calls": int(self._moe_knapsack_calls),
            "tenant_suffix_hits": int(self._tenant_suffix_hits),
            "native_cuda_batch_active": bool(self._native is not None),
            "enable_cuda_graphs": bool(self.cfg.enable_cuda_graphs),
            "native_observe_calls": int(self._native_observe_calls),
            "native_propose_calls": int(self._native_propose_calls),
            "cuda_graph_replays": int(self._cuda_graph_replays),
            "lend_far_kv_calls": int(self._lend_far_kv_calls),
            "narrow_margin_steps": int(self.trainer._narrow_margin_steps) if self.trainer is not None else 0,
            "kv_demotion_active": bool(self.parallel_guard.kv_demotion_active),
            "kv_demotion_throttles": int(self.parallel_guard.total_kv_demotion_throttles),
            "graph_capture_count": int(self.graph_capture_count),
            "obs_graph_capture_count": int(self.obs_graph_capture_count),
            "fast_guard_bypasses": int(self.parallel_guard.total_bypasses),
            "fast_guard_probes": int(self.parallel_guard.total_probes),
            "fast_guard_suffix_overrides": int(self.parallel_guard.total_suffix_overrides),
        }

    def _set_hud_alpha_ema_cpu(self, val: float) -> None:
        if math.isfinite(val):
            self._hud_alpha_ema_cpu = float(val)

    def close(self) -> None:
        """Stop background trainer/HUD threads, persist cached adapters, and release native CUDA & graph pools cleanly."""
        if self._hud_stop_event is not None:
            self._hud_stop_event.set()
            self._hud_stop_event = None
        if (
            not self._adapter_saved_on_close
            and self.is_tp_master
            and self.trainer is not None
            and self._auto_adapter_path is not None
            and (self.trainer._train_steps_done > 0 or bool(self.trainer._adapter_bank))
        ):
            self._adapter_saved_on_close = True
            try:
                self.save_adapter(self._auto_adapter_path)
            except Exception:
                pass
        if self.trainer is not None:
            try:
                self.trainer.stop()
            except Exception:
                pass
        self._cg_pool.clear()
        self._par_cg_pool.clear()
        self._obs_cg_pool.clear()
        self._tier1_cg_pool.clear()
        self._native_obs_cg_pool.clear()
        self._native = None

    def save_adapter(self, path: str | Path) -> Path | None:
        if not self.is_tp_master or self.trainer is None:
            return None
        p_out = self.trainer.save_adapter(path)
        if self.trainer._adapter_bank:
            self.trainer.save_adapter_bank(path)
        return p_out

    def load_adapter(self, path: str | Path) -> bool:
        if not self.is_tp_master or self.trainer is None:
            return False
        ok = bool(self.trainer.load_adapter(path))
        loaded_bank = self.trainer.load_adapter_bank(path)
        return ok or (loaded_bank > 0)
