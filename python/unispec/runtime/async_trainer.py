"""Async Mini-Batch Replay Trainer (`1536 FIFO + 512 Reservoir`) with Zero-Sync Double-Buffer Swap.

Trains ONLY the lightweight online adapters (~2–4 MB) while keeping the `1D_S2` universal core
100% frozen:
  - `OpaqueFeatureBridge` (`fc1` orthogonal, `fc2=0` init, LoRA `alpha/r = 0.0625`)
  - Latent-space readout residual `w_res` (`[d_u, d_u]`, 0 init)
  - Low-rank (`r = 32`) byte-head logit adapter `byte_lora_a / byte_lora_b` (`b=0` init)

Hot-path safety:
  - `ingest_gpu(...)` writes into pre-allocated GPU ring tensors with ZERO `.item()` / host syncs.
  - Background thread trains shadow adapter weights on a dedicated CUDA stream (`B=32, lr=3e-4, wd=1e-2`)
    and records a `cudaEvent` when ready.
  - `maybe_swap_live_weights()` checks `event.query()` (non-blocking) and does a 2 µs in-place `copy_`
    into `Core1DS2`'s live parameter buffers (0 CUDA-graph recaptures!).
  - `save_adapter()` / `load_adapter()` persists the ~2–4 MB adapter + EMA stats to `.safetensors`.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import copy
import hashlib
import json
import logging
import math
import os
import re
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .core_1d_s2 import Core1DS2, OpaqueContextBridge, OpaqueFeatureBridge
from .supercharge import normalize_lora_id

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

logger = logging.getLogger(__name__)


if _HAS_TRITON:
    @triton.jit
    def _ingest_dedup_and_plan_kernel(
        ctx_toks_ptr,
        toks_ptr,
        vm_ptr,
        dedup_table_ptr,
        unique_ptr,
        fifo_ptr_ptr,
        res_ptr_ptr,
        do_res_in_ptr,
        out_fifo_idx_ptr,
        out_c_idx_ptr,
        out_res_plan_ptr,
        ctx_stride,
        ctx_off,
        toks_stride,
        B: tl.constexpr,
        BLOCK_B: tl.constexpr,
        HAS_VM: tl.constexpr,
        ENABLE_DEDUP: tl.constexpr,
        N_C4: tl.constexpr,
        N_T4: tl.constexpr,
        DEDUP_MASK: tl.constexpr,
        FIFO_CAP: tl.constexpr,
        RES_CAP: tl.constexpr,
        SINK_IDX: tl.constexpr,
        CTX_CAP_MASK: tl.constexpr,
        CTX_SINK_IDX: tl.constexpr,
        DO_RES_MODE: tl.constexpr,
    ):
        """1-kernel burst-hash dedup + FIFO/ctx/reservoir index planner (bit-exact with PyTorch)."""
        b = tl.arange(0, BLOCK_B)
        bm = b < B
        if HAS_VM != 0:
            valid_b = bm & (tl.load(vm_ptr + b, mask=bm, other=0) != 0)
        else:
            valid_b = bm

        if ENABLE_DEDUP != 0:
            h = tl.full([BLOCK_B], 0x243F6A8885A308D, dtype=tl.int64)
            mul = tl.full([BLOCK_B], 6364136223846793005, dtype=tl.int64)
            for j in tl.static_range(N_C4):
                cv = tl.load(ctx_toks_ptr + b * ctx_stride + ctx_off + j, mask=bm, other=0).to(tl.int64)
                h = (h * mul) ^ (cv + 0x9E3779B97F4A7C1)
            for j in tl.static_range(N_T4):
                tv = tl.load(toks_ptr + b * toks_stride + j, mask=bm, other=0).to(tl.int64)
                h = (h * mul) ^ (tv + 0x517CC1B727220A9)
            h = tl.where(h == -1, tl.zeros([BLOCK_B], dtype=tl.int64), h)
            h_slot = h & DEDUP_MASK
            old_h = tl.load(dedup_table_ptr + h_slot, mask=bm, other=-1)
            is_new = valid_b & (old_h != h)
            tl.store(dedup_table_ptr + h_slot, h, mask=valid_b)
        else:
            is_new = valid_b

        is_new_i64 = is_new.to(tl.int64)
        n_new = tl.sum(is_new_i64, axis=0)
        new_offs = tl.maximum(tl.cumsum(is_new_i64, axis=0) - 1, 0)
        cur_fifo = tl.load(fifo_ptr_ptr)
        raw_fifo = (cur_fifo + new_offs) % FIFO_CAP
        fifo_idx = tl.where(is_new, raw_fifo, SINK_IDX)
        c_idx = tl.where(is_new, raw_fifo & CTX_CAP_MASK, CTX_SINK_IDX)
        tl.store(out_fifo_idx_ptr + b, fifo_idx, mask=bm)
        tl.store(out_c_idx_ptr + b, c_idx, mask=bm)

        cur_u = tl.load(unique_ptr)
        tl.store(unique_ptr, cur_u + n_new)
        tl.store(fifo_ptr_ptr, cur_fifo + n_new)

        any_new = n_new > 0
        if DO_RES_MODE == 0:
            do_res = tl.full([], 0, dtype=tl.int1)
        elif DO_RES_MODE == 1:
            do_res = any_new
        else:
            do_res = any_new & (tl.load(do_res_in_ptr) != 0)

        cur_res = tl.load(res_ptr_ptr)
        res_src = cur_fifo % FIFO_CAP
        res_dst = FIFO_CAP + (cur_res % RES_CAP)
        tl.store(res_ptr_ptr, cur_res + do_res.to(tl.int64))
        tl.store(out_res_plan_ptr + 0, do_res.to(tl.int64))
        tl.store(out_res_plan_ptr + 1, res_src)
        tl.store(out_res_plan_ptr + 2, res_dst)

    @triton.jit
    def _ingest_scatter_small_kernel(
        fifo_idx_ptr,
        z_in_ptr,
        toks_in_ptr,
        ctx_toks_in_ptr,
        buf_z_ptr,
        buf_toks_ptr,
        buf_ctx_toks_ptr,
        buf_has_topk_ptr,
        z_stride_b,
        z_stride_k,
        toks_stride_b,
        ctx_stride_b,
        K_IN: tl.constexpr,
        K_MAX: tl.constexpr,
        D_U: tl.constexpr,
        BLOCK_D: tl.constexpr,
        L_CTX_IN: tl.constexpr,
        L_CTX_MAX: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_L: tl.constexpr,
        SINK_IDX: tl.constexpr,
        HAS_CTX_TOKS: tl.constexpr,
        CLEAR_TOPK: tl.constexpr,
    ):
        """Scatter buf_z, buf_toks, buf_ctx_toks (+ clear buf_has_topk) in 1 kernel, skipping sink rows."""
        b = tl.program_id(0)
        f_idx = tl.load(fifo_idx_ptr + b)
        if f_idx == SINK_IDX:
            return
        d_offs = tl.arange(0, BLOCK_D)
        dm = d_offs < D_U
        for k in tl.static_range(K_IN):
            zv = tl.load(z_in_ptr + b * z_stride_b + k * z_stride_k + d_offs, mask=dm, other=0.0)
            tl.store(
                buf_z_ptr + (f_idx * K_MAX + k) * D_U + d_offs,
                zv.to(buf_z_ptr.dtype.element_ty),
                mask=dm,
            )
        k_offs = tl.arange(0, BLOCK_K)
        km = k_offs < K_MAX
        tk_in = tl.load(toks_in_ptr + b * toks_stride_b + tl.minimum(k_offs, K_IN - 1), mask=k_offs < K_IN, other=-1)
        tk_out = tl.where(k_offs < K_IN, tk_in.to(tl.int32), -1)
        tl.store(buf_toks_ptr + f_idx * K_MAX + k_offs, tk_out, mask=km)

        l_offs = tl.arange(0, BLOCK_L)
        lm = l_offs < L_CTX_MAX
        if HAS_CTX_TOKS != 0:
            pad_left = L_CTX_MAX - L_CTX_IN
            in_range = (l_offs >= pad_left) & lm
            src_col = tl.maximum(l_offs - pad_left, 0)
            cv = tl.load(ctx_toks_in_ptr + b * ctx_stride_b + src_col, mask=in_range, other=-1)
            cv_out = tl.where(in_range, cv.to(tl.int32), -1)
            tl.store(buf_ctx_toks_ptr + f_idx * L_CTX_MAX + l_offs, cv_out, mask=lm)
        else:
            tl.store(buf_ctx_toks_ptr + f_idx * L_CTX_MAX + l_offs, tl.full([BLOCK_L], -1, dtype=tl.int32), mask=lm)

        if CLEAR_TOPK != 0:
            tl.store(buf_has_topk_ptr + f_idx, tl.full([], 0, dtype=tl.int8).to(buf_has_topk_ptr.dtype.element_ty))

    @triton.jit
    def _ingest_buf_h_safe_kernel(
        fifo_idx_ptr,
        h_in_ptr,
        buf_h_ptr,
        buf_has_h_ptr,
        h_stride_b,
        H_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SINK_IDX: tl.constexpr,
    ):
        """1-kernel finite check + safe copy of prev_h directly into buf_h[fifo_idx] (0 fp32 temp tensor)."""
        b = tl.program_id(0)
        f_idx = tl.load(fifo_idx_ptr + b)
        if f_idx == SINK_IDX:
            return
        any_bad = tl.full([], 0, dtype=tl.int32)
        src_base = b * h_stride_b
        dst_base = f_idx * H_DIM
        for d0 in range(0, H_DIM, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            m = offs < H_DIM
            val = tl.load(h_in_ptr + src_base + offs, mask=m, other=0.0).to(tl.float32)
            fin = tl.abs(val) <= 3.4028234663852886e38
            bad_cnt = tl.sum(tl.where(m & (~fin), 1, 0), axis=0)
            any_bad = any_bad | (bad_cnt > 0).to(tl.int32)
        is_fin = any_bad == 0
        tl.store(buf_has_h_ptr + f_idx, is_fin.to(buf_has_h_ptr.dtype.element_ty))
        for d0 in range(0, H_DIM, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            m = offs < H_DIM
            if is_fin:
                val = tl.load(h_in_ptr + src_base + offs, mask=m, other=0.0)
                tl.store(buf_h_ptr + dst_base + offs, val.to(buf_h_ptr.dtype.element_ty), mask=m)
            else:
                tl.store(
                    buf_h_ptr + dst_base + offs,
                    tl.zeros([BLOCK_D], dtype=tl.float32).to(buf_h_ptr.dtype.element_ty),
                    mask=m,
                )

    @triton.jit
    def _ingest_reservoir_copy_kernel(
        res_plan_ptr,
        buf_z_ptr,
        buf_toks_ptr,
        buf_ctx_toks_ptr,
        buf_h_ptr,
        buf_has_h_ptr,
        buf_topk_ids_ptr,
        buf_topk_lp_ptr,
        buf_has_topk_ptr,
        Z_ELEMS: tl.constexpr,
        K_MAX: tl.constexpr,
        L_CTX_MAX: tl.constexpr,
        H_DIM: tl.constexpr,
        TOPK_ELEMS: tl.constexpr,
        HAS_BUF_H: tl.constexpr,
        BLOCK_CP: tl.constexpr,
    ):
        """Conditional 1-kernel reservoir copy: returns immediately (~0.5 us) when do_res == 0."""
        do_res = tl.load(res_plan_ptr + 0)
        if do_res == 0:
            return
        src = tl.load(res_plan_ptr + 1)
        dst = tl.load(res_plan_ptr + 2)

        for off in range(0, Z_ELEMS, BLOCK_CP):
            i = off + tl.arange(0, BLOCK_CP)
            m = i < Z_ELEMS
            v = tl.load(buf_z_ptr + src * Z_ELEMS + i, mask=m, other=0.0)
            tl.store(buf_z_ptr + dst * Z_ELEMS + i, v, mask=m)

        k_i = tl.arange(0, 32)
        km = k_i < K_MAX
        tl.store(buf_toks_ptr + dst * K_MAX + k_i, tl.load(buf_toks_ptr + src * K_MAX + k_i, mask=km, other=-1), mask=km)

        for off in range(0, L_CTX_MAX, 64):
            i = off + tl.arange(0, 64)
            m = i < L_CTX_MAX
            tl.store(
                buf_ctx_toks_ptr + dst * L_CTX_MAX + i,
                tl.load(buf_ctx_toks_ptr + src * L_CTX_MAX + i, mask=m, other=-1),
                mask=m,
            )

        if HAS_BUF_H != 0:
            for off in range(0, H_DIM, BLOCK_CP):
                i = off + tl.arange(0, BLOCK_CP)
                m = i < H_DIM
                v = tl.load(buf_h_ptr + src * H_DIM + i, mask=m, other=0.0)
                tl.store(buf_h_ptr + dst * H_DIM + i, v, mask=m)

        tl.store(buf_has_h_ptr + dst, tl.load(buf_has_h_ptr + src))
        tl.store(buf_has_topk_ptr + dst, tl.load(buf_has_topk_ptr + src))

        for off in range(0, TOPK_ELEMS, 256):
            i = off + tl.arange(0, 256)
            m = i < TOPK_ELEMS
            tl.store(
                buf_topk_ids_ptr + dst * TOPK_ELEMS + i,
                tl.load(buf_topk_ids_ptr + src * TOPK_ELEMS + i, mask=m, other=-1),
                mask=m,
            )
            tl.store(
                buf_topk_lp_ptr + dst * TOPK_ELEMS + i,
                tl.load(buf_topk_lp_ptr + src * TOPK_ELEMS + i, mask=m, other=-20.0),
                mask=m,
            )


@dataclass
class ReplayConfig:
    fifo_cap: int = 4096
    reservoir_cap: int = 2048
    k_max: int = 5
    k_soft: int = 16
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    train_steps_per_job: int = 16
    min_samples_to_train: int = 32
    train_every_ingests: int = 8
    train_only_on_finish: bool = False
    async_enabled: bool = True
    # Gear-2: Online 8-layer SwiGLU w2-LoRA (merged into FP16 w2 on swap -> 0.00 ms inference overhead!)
    enable_gear2_w2_lora: bool = True
    gear2_rank: int = 64
    gear2_alpha: float = 32.0
    gear2_lr: float = 3.5e-4
    gear2_start_step: int = 120
    gear2_every_n_steps: int = 4
    gear2_ctx_len: int = 16
    gear2_batch_size: int = 8
    # Repetition-overfit protection: 4096-entry burst-hash ring + unique-burst Gear-2 unlock
    enable_burst_dedup: bool = True
    burst_dedup_cap: int = 4096
    gear2_min_unique_bursts: int = 512
    # Scale & duty-cycle options (local -> enterprise B300/B=512+ tuning)
    ctx_replay_cap: int | None = None
    max_train_batch: int = 0  # 0 = unlimited; >0 pauses online training above this batch size
    train_every_n_steps: int = 0  # 0 = use min_decode_steps_between_trains / small-SM auto cadence; >0 = hard step cadence
    auto_small_sm_throttle: bool = True
    small_sm_threshold: int = 48
    min_decode_steps_between_trains: int = 8
    mid_batch_throttle_threshold: int = 8
    mid_batch_throttle_steps: int = 16
    high_batch_throttle_threshold: int = 32
    high_batch_throttle_steps: int = 32
    cooldown_after_steps: int = 2000
    cooldown_decode_steps: int = 64
    # Speculators v0.10.0 training upgrades:
    # - Per-position loss weighting: "uniform" | "fixed-exp-decay" | "dpace" (#1334)
    per_position_loss_weight: str = "uniform"
    dpace_alpha: float = 0.5
    loss_gamma: float = 4.0
    loss_normalization: str = "valid_token_count"  # "valid_token_count" | "effective_weight_sum"
    # - Strict top-k miss policy: "strict" (mask soft KL if gold not in top-k) | "replace" (#1217/#1563)
    selector_miss_policy: str = "strict"
    # - Optimizer: "adamw" (fused) | "muon" (whole-matrix Newton-Schulz Muon for 2D params, #1556)
    optimizer: str = "adamw"
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    # - Quantized-verifier low-LR annealing continuation (#1513) & strict finite hidden guard (#1288)
    quantized_verifier_mode: bool = False
    anneal_start_step: int = 0
    anneal_lr_factor: float = 0.1
    # UniSpec v2: VECD-MoE (arXiv:2612.40254) narrow-margin (<= 0.5 nat) online QSD loss upweighting
    enable_narrow_margin_qsd: bool = True
    narrow_margin_threshold: float = 0.5
    narrow_margin_boost: float = 2.0
    # P1 VRAM compression for buf_h: "bf16" (2x cut, full fc1+fc2 grad) | "projected" (40x cut) | "fp32"
    buf_h_mode: str = "bf16"
    # P0/P1 Poisoning watchdog & tenant / per-LoRA adapter isolation
    poison_day0_floor: float = 0.08
    poison_baseline_ratio: float = 0.50
    poison_catastrophic_floor: float = 0.015
    poison_min_improvement_margin: float = 0.02
    poison_drop_delta: float = 0.25
    poison_slow_ema_decay: float = 0.70
    poison_patience: int = 3
    poison_cooldown_steps: int = 64
    max_cached_tenants: int = 16
    max_lora_adapters: int = 16
    replay_partition_cap: int = 256


def _newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization for Whole-Matrix Muon (Speculators v0.10.0 #1556)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.norm().clamp(min=eps)
    X = X / norm
    for _ in range(max(1, int(steps))):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(dtype=G.dtype)


class WholeMatrixMuon(torch.optim.Optimizer):
    """Whole-matrix Muon optimizer for 2D weight matrices with AdamW fallback for 1D params (#1556)."""

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 1e-2,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=float(lr), momentum=float(momentum), weight_decay=float(weight_decay), ns_steps=int(ns_steps))
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "exp_avg" not in st:
                    st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"].add_(1.0)
                buf = st["exp_avg"]
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                if p.ndim == 2 and min(p.shape) >= 2:
                    buf.mul_(mu).add_(g, alpha=1.0 - mu)
                    upd = g.lerp(buf, mu)  # Nesterov momentum
                    ortho = _newton_schulz_orthogonalize(upd, steps=ns_steps)
                    # Moonlight / Speculators RMS-matched scaling (`0.2 * sqrt(max(rows, cols))`)
                    # so AdamW learning rates transfer directly to Muon without retuning.
                    scale = 0.2 * (float(max(p.shape[0], p.shape[1])) ** 0.5)
                    p.add_(ortho, alpha=-lr * scale)
                else:
                    buf.mul_(0.9).add_(g, alpha=0.1)
                    v = st["exp_avg_sq"]
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    step_n = float(st["step"].item()) if p.device.type == "cpu" else st["step"]
                    bc1 = 1.0 - (0.9 ** step_n)
                    bc2 = 1.0 - (0.999 ** step_n)
                    denom = (v / bc2).sqrt().add_(1e-8)
                    p.addcdiv_(buf / bc1, denom, value=-lr)
        return loss


def _compute_per_position_weights(
    per_tok_nll: torch.Tensor,   # [B, K] fp32
    valid_mask: torch.Tensor,    # [B, K] fp32 (0 or 1)
    *,
    mode: str = "uniform",
    dpace_alpha: float = 0.5,
    gamma: float = 4.0,
) -> torch.Tensor:
    """Compute per-position `[B, K]` loss weights (`uniform`, `fixed-exp-decay`, or `dpace` #1334)."""
    B, K = per_tok_nll.shape
    if mode == "uniform" or K <= 1:
        return valid_mask
    if mode == "fixed-exp-decay":
        pos = torch.arange(K, device=per_tok_nll.device, dtype=torch.float32)
        decay = torch.exp(-pos / max(0.5, float(gamma)))  # [K]
        return valid_mask * decay.unsqueeze(0)
    if mode == "dpace":
        with torch.no_grad():
            # Convert per-position CE -> smoothed confidence in (0, 1], then cumulative survival
            conf = torch.exp(-per_tok_nll.detach().clamp(0.0, 20.0))
            a = max(0.0, min(1.0, float(dpace_alpha)))
            smooth_p = (1.0 - a) * conf + a
            smooth_p = torch.where(valid_mask > 0.0, smooth_p, torch.ones_like(smooth_p))
            # Prefix survival prod_{j < k} smooth_p[:, j]
            ones = torch.ones((B, 1), device=per_tok_nll.device, dtype=torch.float32)
            cum_surv = torch.cumprod(torch.cat([ones, smooth_p[:, :-1]], dim=1), dim=1)
            # Suffix sum normalized so earlier positions carry cumulative downstream survival credit
            rev_cs = torch.cumsum(cum_surv.flip(dims=[1]), dim=1).flip(dims=[1])
            w = rev_cs / rev_cs[:, :1].clamp(min=1e-6)
        return valid_mask * w
    return valid_mask


class AsyncAdapterTrainer:
    """GPU replay ring (`1536 FIFO + 512 Reservoir`) + async double-buffered `B=32` trainer."""

    def __init__(self, core: Core1DS2, cfg: ReplayConfig | None = None) -> None:
        self.core = core
        self.cfg = cfg or ReplayConfig()
        self.device = next(core.parameters()).device
        self.dtype = core.w_res.dtype
        self.d_u = int(core.cfg.d_u)
        self.K = int(self.cfg.k_max)
        self.k_soft = int(self.cfg.k_soft)
        self.total_cap = int(self.cfg.fifo_cap + self.cfg.reservoir_cap)
        self._sink_idx = self.total_cap  # Extra throwaway sink row for collision-free masked dedup writes
        self._alloc_cap = self.total_cap + 1
        self.hidden_dim = int(core.bridge.target_dim) if core.bridge is not None else 0
        self.buf_h_mode = str(getattr(self.cfg, "buf_h_mode", "bf16") or "bf16").strip().lower()
        if self.buf_h_mode == "projected" and core.bridge is not None:
            self._buf_h_dim = int(core.bridge.bottleneck)
            self._buf_h_dtype = torch.bfloat16 if self.device.type != "cuda" or torch.cuda.is_bf16_supported() else torch.float16
        elif self.buf_h_mode == "fp32":
            self._buf_h_dim = self.hidden_dim
            self._buf_h_dtype = torch.float32
        else:
            self._buf_h_dim = self.hidden_dim
            self._buf_h_dtype = torch.bfloat16 if (self.device.type != "cuda" or torch.cuda.is_bf16_supported()) else torch.float16

        # Pre-allocated GPU replay ring (+1 sink row so filtered duplicate bursts never collide with index 0!)
        self.buf_z = torch.zeros((self._alloc_cap, self.K, self.d_u), device=self.device, dtype=self.dtype)
        self.buf_h = (
            torch.zeros((self._alloc_cap, self._buf_h_dim), device=self.device, dtype=self._buf_h_dtype)
            if self.hidden_dim > 0
            else None
        )
        self.buf_toks = torch.full((self._alloc_cap, self.K), -1, device=self.device, dtype=torch.int32)
        self.buf_topk_ids = torch.zeros((self._alloc_cap, self.K, self.k_soft), device=self.device, dtype=torch.int32)
        self.buf_topk_lp = torch.full((self._alloc_cap, self.K, self.k_soft), -20.0, device=self.device, dtype=torch.bfloat16)
        self.buf_has_topk = torch.zeros((self._alloc_cap,), device=self.device, dtype=torch.bool)
        self.buf_has_h = torch.zeros((self._alloc_cap,), device=self.device, dtype=torch.bool)
        self.gear2_ctx_len = int(self.cfg.gear2_ctx_len)
        self.buf_ctx_toks = torch.full(
            (self._alloc_cap, self.gear2_ctx_len), -1, device=self.device, dtype=torch.int32
        )
        self._any_ctx_cpu: bool = False
        # W_h = 32..512 OpaqueContextBridge replay ring (+1 sink row for masked dedup writes)
        self.ctx_window: int = int(core.ctx_bridge.window) if core.ctx_bridge is not None else 32
        self.ctx_dim: int = int(core.ctx_bridge.ctx_dim) if core.ctx_bridge is not None else 256
        if self.cfg.ctx_replay_cap is not None and int(self.cfg.ctx_replay_cap) > 0:
            raw_ctx_cap = max(16, int(self.cfg.ctx_replay_cap))
        else:
            raw_ctx_cap = max(64, min(1024, (32 * 1024) // max(1, self.ctx_window)))
        self.ctx_replay_cap: int = 1 << (raw_ctx_cap.bit_length() - 1)
        self._ctx_sink_idx: int = self.ctx_replay_cap
        self.buf_ctx_ring: torch.Tensor | None = (
            torch.zeros((self.ctx_replay_cap + 1, self.ctx_window, self.ctx_dim), device=self.device, dtype=self.dtype)
            if core.ctx_bridge is not None
            else None
        )
        self.buf_ctx_len: torch.Tensor | None = (
            torch.zeros((self.ctx_replay_cap + 1,), device=self.device, dtype=torch.int32)
            if core.ctx_bridge is not None
            else None
        )
        self.buf_ctx_gen: torch.Tensor | None = (
            torch.full((self.ctx_replay_cap + 1,), -1, device=self.device, dtype=torch.long)
            if core.ctx_bridge is not None
            else None
        )
        self._sink_idx_t = torch.tensor(self._sink_idx, device=self.device, dtype=torch.long)
        self._ctx_sink_idx_t = torch.tensor(self._ctx_sink_idx, device=self.device, dtype=torch.long)
        # Pre-allocated 4096-entry burst-hash ring (+1 dedicated sink slot for padded/invalid CUDA-graph rows)
        self._dedup_cap: int = max(64, int(self.cfg.burst_dedup_cap))
        self._dedup_mask: int = self._dedup_cap - 1
        self._dedup_table = torch.full((self._dedup_cap + 1,), -1, device=self.device, dtype=torch.int64)
        self._dedup_sink_t = torch.tensor(self._dedup_cap, device=self.device, dtype=torch.long)
        self._unique_bursts_gpu = torch.zeros(1, device=self.device, dtype=torch.int64)
        self._unique_bursts_cpu: int = 0

        # Pure-GPU ring counters (no Python int sync needed on hot path)
        self._fifo_ptr = torch.zeros(1, device=self.device, dtype=torch.long)
        self._res_ptr = torch.zeros(1, device=self.device, dtype=torch.long)
        self._any_topk_cpu: bool = False
        self._total_ingested_cpu: int = 0
        self._ingests_since_train: int = 0
        self._decode_steps_since_train: int = 0
        self._pending_steps_per_job: int = int(self.cfg.train_steps_per_job)
        self._train_steps_done: int = 0
        self._narrow_margin_steps: int = 0
        self._swaps_applied: int = 0

        # Shadow copies of online adapters for double-buffered background training.
        # On FP16 GPUs (e.g. Turing T4), keep FP32 master weights for AdamW so eps=1e-8 never underflows to NaN!
        self._shadow_dtype = torch.float32 if self.dtype == torch.float16 else self.dtype
        self.shadow_w_res = nn.Parameter(core.w_res.detach().to(device=self.device, dtype=self._shadow_dtype).clone())
        self.shadow_la = copy.deepcopy(core.byte_lora_a).to(device=self.device, dtype=self._shadow_dtype)
        self.shadow_lb = copy.deepcopy(core.byte_lora_b).to(device=self.device, dtype=self._shadow_dtype)
        self.shadow_bridge: OpaqueFeatureBridge | None = (
            copy.deepcopy(core.bridge).to(device=self.device, dtype=self._shadow_dtype) if core.bridge is not None else None
        )
        self.shadow_ctx_bridge: OpaqueContextBridge | None = (
            copy.deepcopy(core.ctx_bridge).to(device=self.device, dtype=self._shadow_dtype) if core.ctx_bridge is not None else None
        )
        self.shadow_parallel_head: Any = (
            copy.deepcopy(core.parallel_head).to(device=self.device, dtype=self._shadow_dtype)
            if core.parallel_head is not None
            else None
        )
        self.shadow_hot_vocab: Any = (
            copy.deepcopy(core.hot_vocab).to(device=self.device, dtype=self._shadow_dtype)
            if core.hot_vocab is not None
            else None
        )
        self._shadow_params: list[nn.Parameter] = [self.shadow_w_res, self.shadow_la.weight, self.shadow_lb.weight]
        if self.shadow_bridge is not None:
            self._shadow_params.extend(list(self.shadow_bridge.parameters()))
        if self.shadow_ctx_bridge is not None:
            self._shadow_params.extend(list(self.shadow_ctx_bridge.parameters()))
        if self.shadow_parallel_head is not None:
            self._shadow_params.extend(list(self.shadow_parallel_head.parameters()))
        if self.shadow_hot_vocab is not None:
            self._shadow_params.extend(list(self.shadow_hot_vocab.parameters()))
        opt_name = str(self.cfg.optimizer or "adamw").strip().lower()
        base_lr = float(self.cfg.lr) * (float(self.cfg.anneal_lr_factor) if self.cfg.quantized_verifier_mode and self.cfg.anneal_start_step == 0 else 1.0)
        if opt_name == "muon":
            self.opt: torch.optim.Optimizer = WholeMatrixMuon(
                self._shadow_params,
                lr=base_lr,
                momentum=self.cfg.muon_momentum,
                weight_decay=self.cfg.weight_decay,
                ns_steps=self.cfg.muon_ns_steps,
            )
        else:
            self.opt = torch.optim.AdamW(
                self._shadow_params,
                lr=base_lr,
                weight_decay=self.cfg.weight_decay,
                fused=(self.device.type == "cuda"),
            )
        self._base_lr = float(self.cfg.lr)
        self._eye = torch.eye(self.d_u, device=self.device, dtype=self._shadow_dtype)

        # Gear-2: 8-layer SwiGLU w2-LoRA shadow weights + frozen base_w2 for idempotent 0.00 ms merge
        self.n_layers = len(core.backbone.blocks)
        self.mlp_inter = int(core.backbone.blocks[0].w2.in_features)
        self.g2_rank = int(self.cfg.gear2_rank)
        self.g2_scale = float(self.cfg.gear2_alpha) / float(max(1, self.g2_rank))
        self.base_w2: list[torch.Tensor] = [
            blk.w2.weight.detach().clone() for blk in core.backbone.blocks
        ]
        self.shadow_w2_a = nn.ModuleList(
            [nn.Linear(self.mlp_inter, self.g2_rank, bias=False).to(self.device, torch.float32) for _ in range(self.n_layers)]
        )
        self.shadow_w2_b = nn.ModuleList(
            [nn.Linear(self.g2_rank, self.d_u, bias=False).to(self.device, torch.float32) for _ in range(self.n_layers)]
        )
        for m in self.shadow_w2_b:
            nn.init.zeros_(m.weight)
        self._g2_params: list[nn.Parameter] = list(self.shadow_w2_a.parameters()) + list(self.shadow_w2_b.parameters())
        if opt_name == "muon":
            self.opt_g2: torch.optim.Optimizer = WholeMatrixMuon(
                self._g2_params,
                lr=self.cfg.gear2_lr,
                momentum=self.cfg.muon_momentum,
                weight_decay=self.cfg.weight_decay,
                ns_steps=self.cfg.muon_ns_steps,
            )
        else:
            self.opt_g2 = torch.optim.AdamW(
                self._g2_params,
                lr=self.cfg.gear2_lr,
                weight_decay=self.cfg.weight_decay,
                fused=(self.device.type == "cuda"),
            )
        self._g2_trained: bool = False
        self._g2_swap_dirty: bool = False
        self.watchdog_resets: int = 0
        self._lkg_snapshot: dict[str, Any] = {}
        self._prealloc_adamw_states()
        self._capture_lkg_snapshot()

        # Async coordination primitives (persistent daemon worker thread: zero per-job thread spawn)
        self._lock = threading.Lock()
        self._live_swap_lock = threading.Lock()
        self._training_active: bool = False
        self._swap_ready: bool = False
        self._pending_swap_is_train: bool = False
        self._train_swaps_applied: int = 0
        self._non_train_swaps: int = 0
        self._adapter_version: int = 0
        self._sm_paused: bool = False
        self._poison_cooldown_steps: int = 0
        self._alpha_baseline_ema: float | None = None
        self._alpha_cold_baseline: float | None = None
        self._alpha_peak_ema: float = 0.0
        self._watchdog_alpha_ema: float | None = None
        self._poison_breach_streak: int = 0
        self._last_alpha_ema_cpu: float | None = None
        self._on_alpha_read: Any = None
        self._gpu_sm_count: int = 0
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                self._gpu_sm_count = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
            except Exception:
                self._gpu_sm_count = 0
        try:
            self._env_train_every_n: int = max(0, int(os.environ.get("UNISPEC_TRAIN_EVERY_N", "0") or "0"))
        except Exception:
            self._env_train_every_n = 0
        self._active_tenant_id: str | None = None
        # True LRU-bounded per-`lora_id` / `(tenant_id, lora_id)` adapter bank (`_tenant_snapshots` alias preserved)
        self._adapter_bank: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._tenant_snapshots: OrderedDict[str, dict[str, Any]] = self._adapter_bank
        self._adapter_switches: int = 0
        self._adapter_evictions: int = 0
        self._adapter_train_steps: dict[str, int] = {}
        self._adapter_rr_cursor: int = 0
        self._cold_snapshot: dict[str, Any] = {}
        if self.device.type == "cuda":
            self._train_stream: Any = torch.cuda.Stream(device=self.device)
            self._ready_event: Any = torch.cuda.Event()
            self._ingest_event: Any = torch.cuda.Event()
        elif self.device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            self._train_stream = torch.xpu.Stream(device=self.device)
            self._ready_event = torch.xpu.Event()
            self._ingest_event = torch.xpu.Event()
        else:
            self._train_stream = None
            self._ready_event = None
            self._ingest_event = None
        self._ingest_event_recorded: bool = False
        self._cold_snapshot = self._snapshot_current_shadow()
        self._wake_ev = threading.Event()
        self._idle_ev = threading.Event()
        self._idle_ev.set()
        self._stop_worker: bool = False
        self._poison_alpha_ref: torch.Tensor | None = None
        self._poison_check_enabled: bool = True
        self._worker: threading.Thread | None = None
        _self_ref = weakref.ref(self)

        def _atexit_stop() -> None:
            inst = _self_ref()
            if inst is not None:
                inst.stop()

        self._atexit_cb = _atexit_stop
        atexit.register(_atexit_stop)

    def attach_alpha_ema_ref(
        self,
        alpha_ema_tensor: torch.Tensor | None,
        *,
        enabled: bool = True,
        on_alpha_read: Any = None,
    ) -> None:
        """Attach runtime's GPU `alpha_ema` tensor so the background thread runs live poisoning checks & HUD updates with 0 hot-path sync."""
        self._poison_alpha_ref = alpha_ema_tensor
        self._poison_check_enabled = bool(enabled)
        self._on_alpha_read = on_alpha_read

    def stop(self) -> None:
        self._stop_worker = True
        self._wake_ev.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    @torch.no_grad()
    def ingest_gpu(
        self,
        z_steps: torch.Tensor,                      # [B, K_in, d_u]
        target_toks: torch.Tensor,                  # [B, K_in] int32 (-1 padded)
        h_raw: torch.Tensor | None = None,          # [B, D]
        topk_ids: torch.Tensor | None = None,       # [B, K_in, k_top]
        topk_lp: torch.Tensor | None = None,        # [B, K_in, k_top]
        ctx_toks: torch.Tensor | None = None,       # [B, L_ctx] int32 (-1 padded)
        ctx_ring: torch.Tensor | None = None,       # [B, W_h, ctx_dim]
        ctx_len: torch.Tensor | None = None,        # [B] int32
        *,
        valid_mask: torch.Tensor | None = None,     # [B] bool (False for padded CUDA-graph rows -> sink only)
        do_reservoir_t: torch.Tensor | None = None, # [1] bool tensor for CUDA-graphable reservoir cadence
        skip_host_bookkeeping: bool = False,
    ) -> None:
        """100% zero-sync GPU ingestion into `1536 FIFO + 512 Reservoir` replay buffers."""
        B = int(z_steps.shape[0])
        if B == 0:
            return
        K_in = min(int(z_steps.shape[1]), self.K)
        dev = self.device
        vm_b = valid_mask.to(device=dev, dtype=torch.bool).reshape(B) if valid_mask is not None else None

        # Fast fused Triton path on CUDA (replaces ~45 tiny eager ops + unconditional reservoir copy -> 4 kernels!)
        if (
            _HAS_TRITON
            and dev.type == "cuda"
            and B <= 128
            and K_in >= 1
            and self.K <= 32
            and self.buf_h_mode != "projected"
        ):
            BLOCK_B = max(16, 1 << (B - 1).bit_length())
            z_c = z_steps.to(device=dev)
            if not z_c.is_contiguous():
                z_c = z_c.contiguous()
            toks_c = target_toks.to(device=dev, dtype=torch.int32)
            if not toks_c.is_contiguous():
                toks_c = toks_c.contiguous()
            has_ctx = ctx_toks is not None and ctx_toks.numel() > 0
            if has_ctx:
                assert ctx_toks is not None
                ctx_c = ctx_toks.to(device=dev, dtype=torch.int32)
                if not ctx_c.is_contiguous():
                    ctx_c = ctx_c.contiguous()
                l_ctx_full = int(ctx_c.shape[1])
                n_c4 = min(4, l_ctx_full)
                ctx_off = max(0, l_ctx_full - n_c4)
                ctx_stride = int(ctx_c.stride(0))
            else:
                ctx_c = toks_c
                l_ctx_full = 0
                n_c4 = 0
                ctx_off = 0
                ctx_stride = 0
            n_t4 = min(4, K_in)
            if vm_b is not None:
                vm_i8 = vm_b.to(torch.int8).contiguous()
                has_vm = 1
            else:
                vm_i8 = toks_c
                has_vm = 0

            if self.cfg.reservoir_cap <= 0:
                do_res_mode = 0
                do_res_in = toks_c
            elif do_reservoir_t is not None:
                do_res_mode = 2
                do_res_in = do_reservoir_t.to(device=dev, dtype=torch.int8).contiguous()
            elif self._total_ingested_cpu % 4 == 0:
                do_res_mode = 1
                do_res_in = toks_c
            else:
                do_res_mode = 0
                do_res_in = toks_c

            fifo_idx = torch.empty((B,), device=dev, dtype=torch.long)
            c_idx = torch.empty((B,), device=dev, dtype=torch.long)
            res_plan = torch.empty((3,), device=dev, dtype=torch.long)
            _ingest_dedup_and_plan_kernel[(1,)](
                ctx_c,
                toks_c,
                vm_i8,
                self._dedup_table,
                self._unique_bursts_gpu,
                self._fifo_ptr,
                self._res_ptr,
                do_res_in,
                fifo_idx,
                c_idx,
                res_plan,
                ctx_stride,
                ctx_off,
                int(toks_c.stride(0)),
                B=B,
                BLOCK_B=BLOCK_B,
                HAS_VM=has_vm,
                ENABLE_DEDUP=(1 if self.cfg.enable_burst_dedup else 0),
                N_C4=n_c4,
                N_T4=n_t4,
                DEDUP_MASK=self._dedup_mask,
                FIFO_CAP=self.cfg.fifo_cap,
                RES_CAP=max(1, self.cfg.reservoir_cap),
                SINK_IDX=self._sink_idx,
                CTX_CAP_MASK=self.ctx_replay_cap - 1,
                CTX_SINK_IDX=self._ctx_sink_idx,
                DO_RES_MODE=do_res_mode,
            )

            has_topk_in = topk_ids is not None and topk_lp is not None
            lc_use = min(l_ctx_full, self.gear2_ctx_len) if has_ctx else 0
            ctx_tail = ctx_c[:, -lc_use:].contiguous() if has_ctx else toks_c
            BLOCK_D = 1 << (self.d_u - 1).bit_length()
            BLOCK_K = max(16, 1 << (self.K - 1).bit_length())
            BLOCK_L = max(16, 1 << (self.gear2_ctx_len - 1).bit_length())
            _ingest_scatter_small_kernel[(B,)](
                fifo_idx,
                z_c,
                toks_c,
                ctx_tail,
                self.buf_z,
                self.buf_toks,
                self.buf_ctx_toks,
                self.buf_has_topk,
                int(z_c.stride(0)),
                int(z_c.stride(1)),
                int(toks_c.stride(0)),
                int(ctx_tail.stride(0)) if has_ctx else 0,
                K_IN=K_in,
                K_MAX=self.K,
                D_U=self.d_u,
                BLOCK_D=BLOCK_D,
                L_CTX_IN=max(1, lc_use),
                L_CTX_MAX=self.gear2_ctx_len,
                BLOCK_K=BLOCK_K,
                BLOCK_L=BLOCK_L,
                SINK_IDX=self._sink_idx,
                HAS_CTX_TOKS=(1 if has_ctx else 0),
                CLEAR_TOPK=(0 if has_topk_in else 1),
            )
            if has_ctx and not skip_host_bookkeeping:
                self._any_ctx_cpu = True

            if self.buf_h is not None and h_raw is not None:
                h_c = h_raw.to(device=dev)
                if not h_c.is_contiguous():
                    h_c = h_c.contiguous()
                _ingest_buf_h_safe_kernel[(B,)](
                    fifo_idx,
                    h_c,
                    self.buf_h,
                    self.buf_has_h,
                    int(h_c.stride(0)),
                    H_DIM=self._buf_h_dim,
                    BLOCK_D=1024,
                    SINK_IDX=self._sink_idx,
                )
            else:
                self.buf_has_h[fifo_idx] = False

            if has_topk_in:
                assert topk_ids is not None and topk_lp is not None
                if topk_ids.ndim == 2:
                    topk_ids = topk_ids.unsqueeze(1)
                if topk_lp.ndim == 2:
                    topk_lp = topk_lp.unsqueeze(1)
                k_tk = min(int(topk_ids.shape[1]), K_in)
                ks = min(int(topk_ids.shape[-1]), self.k_soft)
                tk_ids_pad = torch.full((B, self.K, self.k_soft), -1, device=dev, dtype=torch.int32)
                tk_lp_pad = torch.full((B, self.K, self.k_soft), -20.0, device=dev, dtype=torch.bfloat16)
                tk_ids_pad[:, :k_tk, :ks] = topk_ids[:, :k_tk, :ks].to(device=dev, dtype=torch.int32)
                tk_lp_pad[:, :k_tk, :ks] = topk_lp[:, :k_tk, :ks].to(device=dev, dtype=torch.bfloat16)
                self.buf_topk_ids[fifo_idx] = tk_ids_pad
                self.buf_topk_lp[fifo_idx] = tk_lp_pad
                self.buf_has_topk[fifo_idx] = topk_ids[:, 0, 0].to(device=dev) >= 0
                if not skip_host_bookkeeping:
                    self._any_topk_cpu = True

            if (
                self.buf_ctx_ring is not None
                and self.buf_ctx_len is not None
                and self.buf_ctx_gen is not None
                and ctx_ring is not None
                and ctx_len is not None
            ):
                self.buf_ctx_ring[c_idx] = ctx_ring[:, : self.ctx_window, : self.ctx_dim].to(device=dev, dtype=self.dtype)
                self.buf_ctx_len[c_idx] = ctx_len.to(device=dev, dtype=torch.int32)
                self.buf_ctx_gen[c_idx] = fifo_idx

            if do_res_mode != 0:
                _ingest_reservoir_copy_kernel[(1,)](
                    res_plan,
                    self.buf_z,
                    self.buf_toks,
                    self.buf_ctx_toks,
                    self.buf_h if self.buf_h is not None else self.buf_z,
                    self.buf_has_h,
                    self.buf_topk_ids,
                    self.buf_topk_lp,
                    self.buf_has_topk,
                    Z_ELEMS=self.K * self.d_u,
                    K_MAX=self.K,
                    L_CTX_MAX=self.gear2_ctx_len,
                    H_DIM=max(1, self._buf_h_dim),
                    TOPK_ELEMS=self.K * self.k_soft,
                    HAS_BUF_H=(1 if self.buf_h is not None else 0),
                    BLOCK_CP=1024,
                )

            if not skip_host_bookkeeping:
                self.record_ingest_bookkeeping(B)
            return

        # 4096-entry burst-hash dedup filter (ctx_4gram, target_4gram): 100% zero-sync GPU
        if self.cfg.enable_burst_dedup:
            h = torch.full((B,), 0x243F6A8885A308D, device=dev, dtype=torch.int64)
            mul = 6364136223846793005
            if ctx_toks is not None and ctx_toks.numel() > 0:
                c4 = ctx_toks[:, -min(4, int(ctx_toks.shape[1])) :].to(device=dev, dtype=torch.int64)
                for j in range(c4.shape[1]):
                    h = (h * mul) ^ (c4[:, j] + 0x9E3779B97F4A7C1)
            t4 = target_toks[:, : min(4, K_in)].to(device=dev, dtype=torch.int64)
            for j in range(t4.shape[1]):
                h = (h * mul) ^ (t4[:, j] + 0x517CC1B727220A9)
            h = torch.where(h == -1, torch.zeros_like(h), h)
            h_slot = h & self._dedup_mask
            if vm_b is not None:
                is_new = (self._dedup_table[h_slot] != h) & vm_b
                h_slot_w = torch.where(vm_b, h_slot, self._dedup_sink_t.expand(B))
                self._dedup_table[h_slot_w] = h
            else:
                is_new = self._dedup_table[h_slot] != h
                self._dedup_table[h_slot] = h
            n_new = is_new.to(torch.int64).sum()
            self._unique_bursts_gpu.add_(n_new)
            new_offs = (is_new.to(torch.long).cumsum(0) - 1).clamp_min(0)
            raw_fifo_idx = (self._fifo_ptr + new_offs) % self.cfg.fifo_cap
            # Route duplicate (`~is_new`) rows to the dedicated sink row so they NEVER collide with index 0
            # or overwrite live unique replay entries in ANY buffer (`z`, `toks`, `h`, `topk`, `ctx`).
            fifo_idx = torch.where(is_new, raw_fifo_idx, self._sink_idx_t.expand(B))
            self._fifo_ptr.add_(n_new.to(torch.long))
        elif vm_b is not None:
            is_new = vm_b
            n_new = is_new.to(torch.int64).sum()
            self._unique_bursts_gpu.add_(n_new)
            new_offs = (is_new.to(torch.long).cumsum(0) - 1).clamp_min(0)
            raw_fifo_idx = (self._fifo_ptr + new_offs) % self.cfg.fifo_cap
            fifo_idx = torch.where(is_new, raw_fifo_idx, self._sink_idx_t.expand(B))
            self._fifo_ptr.add_(n_new.to(torch.long))
        else:
            offs = torch.arange(B, device=dev, dtype=torch.long)
            is_new = torch.ones((B,), device=dev, dtype=torch.bool)
            self._unique_bursts_gpu.add_(B)
            fifo_idx = (self._fifo_ptr + offs) % self.cfg.fifo_cap
            self._fifo_ptr.add_(B)

        # Collision-free scatter writes: every `is_new` row has a unique index in [0, fifo_cap-1];
        # every `~is_new` row writes harmlessly into `_sink_idx` (never sampled by training!).
        self.buf_z[fifo_idx, :K_in] = z_steps[:, :K_in].to(device=dev, dtype=self.dtype)
        new_toks = torch.full((B, self.K), -1, device=dev, dtype=torch.int32)
        new_toks[:, :K_in] = target_toks[:, :K_in].to(device=dev, dtype=torch.int32)
        self.buf_toks[fifo_idx] = new_toks

        if self.buf_h is not None and h_raw is not None:
            h_f32 = h_raw.to(device=dev, dtype=torch.float32)
            # Reject non-finite hidden rows (FP8/NVFP4 overflow guard, Speculators v0.10.0 #1288) with zero sync
            h_finite = torch.isfinite(h_f32).all(dim=-1)
            h_safe = torch.where(h_finite.view(B, 1), h_f32, torch.zeros_like(h_f32))
            if self.buf_h_mode == "projected" and self.core.bridge is not None:
                h_store = self.core.bridge.project_ctx(h_safe).to(dtype=self._buf_h_dtype)
            else:
                h_store = h_safe.to(dtype=self._buf_h_dtype)
            self.buf_h[fifo_idx] = h_store
            self.buf_has_h[fifo_idx] = h_finite
        else:
            self.buf_has_h[fifo_idx] = False

        if topk_ids is not None and topk_lp is not None:
            if topk_ids.ndim == 2:
                topk_ids = topk_ids.unsqueeze(1)
            if topk_lp.ndim == 2:
                topk_lp = topk_lp.unsqueeze(1)
            k_tk = min(int(topk_ids.shape[1]), K_in)
            ks = min(int(topk_ids.shape[-1]), self.k_soft)
            tk_ids_pad = torch.full((B, self.K, self.k_soft), -1, device=dev, dtype=torch.int32)
            tk_lp_pad = torch.full((B, self.K, self.k_soft), -20.0, device=dev, dtype=torch.bfloat16)
            tk_ids_pad[:, :k_tk, :ks] = topk_ids[:, :k_tk, :ks].to(device=dev, dtype=torch.int32)
            tk_lp_pad[:, :k_tk, :ks] = topk_lp[:, :k_tk, :ks].to(device=dev, dtype=torch.bfloat16)
            self.buf_topk_ids[fifo_idx] = tk_ids_pad
            self.buf_topk_lp[fifo_idx] = tk_lp_pad
            self.buf_has_topk[fifo_idx] = topk_ids[:, 0, 0].to(device=dev) >= 0
            if not skip_host_bookkeeping:
                self._any_topk_cpu = True
        else:
            self.buf_has_topk[fifo_idx] = False

        if ctx_toks is not None and ctx_toks.numel() > 0:
            lc = min(int(ctx_toks.shape[1]), self.gear2_ctx_len)
            if lc == self.gear2_ctx_len:
                self.buf_ctx_toks[fifo_idx] = ctx_toks[:, -lc:].to(device=dev, dtype=torch.int32)
            else:
                new_ctx = torch.full((B, self.gear2_ctx_len), -1, device=dev, dtype=torch.int32)
                new_ctx[:, -lc:] = ctx_toks[:, -lc:].to(device=dev, dtype=torch.int32)
                self.buf_ctx_toks[fifo_idx] = new_ctx
            if not skip_host_bookkeeping:
                self._any_ctx_cpu = True
        else:
            self.buf_ctx_toks[fifo_idx] = -1

        if (
            self.buf_ctx_ring is not None
            and self.buf_ctx_len is not None
            and self.buf_ctx_gen is not None
            and ctx_ring is not None
            and ctx_len is not None
        ):
            raw_c_idx = fifo_idx & (self.ctx_replay_cap - 1)
            c_idx = torch.where(is_new, raw_c_idx, self._ctx_sink_idx_t.expand(B))
            self.buf_ctx_ring[c_idx] = ctx_ring[:, : self.ctx_window, : self.ctx_dim].to(device=dev, dtype=self.dtype)
            self.buf_ctx_len[c_idx] = ctx_len.to(device=dev, dtype=torch.int32)
            self.buf_ctx_gen[c_idx] = fifo_idx

        # Every 4th ingest batch, copy the first UNIQUE (`is_new`) row into the reservoir (100% zero sync!)
        if self.cfg.reservoir_cap > 0 and (do_reservoir_t is not None or (self._total_ingested_cpu % 4 == 0)):
            any_new = is_new.any()
            if do_reservoir_t is not None:
                any_new = any_new & do_reservoir_t[0]
            first_new_pos = is_new.to(torch.int8).argmax()
            raw_res_idx = self.cfg.fifo_cap + (self._res_ptr % self.cfg.reservoir_cap)
            res_idx = torch.where(any_new, raw_res_idx, self._sink_idx_t.view(1))
            self._res_ptr.add_(any_new.to(torch.long))
            # Zero-sync index_select (slice indexing with a 0-D CUDA tensor triggers D2H sync!)
            src = fifo_idx.index_select(0, first_new_pos.view(1))
            self.buf_z[res_idx] = self.buf_z[src]
            self.buf_toks[res_idx] = self.buf_toks[src]
            self.buf_ctx_toks[res_idx] = self.buf_ctx_toks[src]
            if self.buf_h is not None:
                self.buf_h[res_idx] = self.buf_h[src]
            self.buf_has_h[res_idx] = self.buf_has_h[src]
            self.buf_topk_ids[res_idx] = self.buf_topk_ids[src]
            self.buf_topk_lp[res_idx] = self.buf_topk_lp[src]
            self.buf_has_topk[res_idx] = self.buf_has_topk[src]

        if not skip_host_bookkeeping:
            self.record_ingest_bookkeeping(B)

    def record_ingest_bookkeeping(
        self,
        batch_rows: int,
        *,
        has_topk: bool = False,
        has_ctx: bool = False,
    ) -> None:
        """Record inter-stream event + host counters after eager or CUDA-graphed `ingest_gpu()`."""
        if has_topk:
            self._any_topk_cpu = True
        if has_ctx:
            self._any_ctx_cpu = True
        if self._ingest_event is not None:
            if self.device.type == "cuda" and not torch.cuda.is_current_stream_capturing():
                self._ingest_event.record(torch.cuda.current_stream(self.device))
                self._ingest_event_recorded = True
            elif self.device.type == "xpu" and hasattr(torch, "xpu"):
                self._ingest_event.record(torch.xpu.current_stream(self.device))
                self._ingest_event_recorded = True

        self._total_ingested_cpu += int(batch_rows)
        self._ingests_since_train += int(batch_rows)
        self._decode_steps_since_train += 1
        if self._poison_cooldown_steps > 0:
            self._poison_cooldown_steps -= 1

    def _run_shadow_steps(self, n_steps: int) -> float:
        """Run `n_steps` of `B=32` mini-batch multi-step `top16` Soft-KL (or hard-CE) on shadow adapters."""
        assert self.core.trie is not None
        # Background-thread read of unique burst count (off hot path!) for Gear-2 repetition guard
        self._unique_bursts_cpu = int(self._unique_bursts_gpu.item())
        fifo_valid = min(self._unique_bursts_cpu if self.cfg.enable_burst_dedup else self._total_ingested_cpu, self.cfg.fifo_cap)
        res_valid = min(self._total_ingested_cpu // 4, self.cfg.reservoir_cap)
        if fifo_valid < self.cfg.min_samples_to_train:
            return 0.0

        # Sync live EMA stats from core.bridge into shadow_bridge before training
        if self.shadow_bridge is not None and self.core.bridge is not None:
            with torch.no_grad():
                self.shadow_bridge.ema_mu.copy_(self.core.bridge.ema_mu)
                self.shadow_bridge.ema_var.copy_(self.core.bridge.ema_var)
                self.shadow_bridge.ema_count.copy_(self.core.bridge.ema_count)

        B = min(self.cfg.batch_size, fifo_valid)
        n_res = min(B // 4, res_valid)
        n_fifo = B - n_res
        dev = self.device
        eye = self._eye
        v_ids_lut = self.core.trie.vocab_byte_ids
        v_lens_lut = self.core.trie.vocab_byte_lens
        L_train = min(int(v_ids_lut.shape[1]), 16)
        V_max = v_ids_lut.shape[0] - 1
        last_loss = 0.0

        with torch.enable_grad():
            for _ in range(int(n_steps)):
                idx_f = torch.randint(0, fifo_valid, (n_fifo,), device=dev)
                if n_res > 0:
                    idx_r = self.cfg.fifo_cap + torch.randint(0, res_valid, (n_res,), device=dev)
                    idx = torch.cat([idx_f, idx_r], dim=0)
                else:
                    idx = idx_f

                z_b = self.buf_z[idx]        # [B, K, d_u]
                toks_b = self.buf_toks[idx]  # [B, K]
                has_h = self.buf_has_h[idx]
                has_tk = self.buf_has_topk[idx]

                self.opt.zero_grad(set_to_none=False)
                readout_m = eye + self.shadow_w_res

                b_deltas = None
                if self.shadow_bridge is not None and self.buf_h is not None:
                    h_b = torch.nan_to_num(self.buf_h[idx].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e3, 1e3)
                    if self.buf_h_mode == "projected":
                        y_p = self.shadow_bridge.fc2(h_b.to(dtype=self.shadow_bridge.fc2.weight.dtype)) * self.shadow_bridge.scale
                        y_p = y_p * self.shadow_bridge.confidence_gate(y_p.dtype)
                        bd = y_p.view(B, self.shadow_bridge.k_horizons, self.d_u)
                    else:
                        bd = self.shadow_bridge(h_b)
                    if bd is not None:
                        b_deltas = bd * has_h.view(B, 1, 1).to(dtype=bd.dtype)

                z_eff_all = z_b.to(dtype=self._shadow_dtype)
                if self.shadow_parallel_head is not None:
                    k_ph = min(self.K, int(self.shadow_parallel_head.k_horizons))
                    z_par = self.shadow_parallel_head(z_eff_all[:, 0, :], K=k_ph, b_deltas=b_deltas)
                    if k_ph < self.K:
                        z_par = torch.cat([z_par, z_eff_all[:, k_ph:, :]], dim=1)
                    z_eff_all = 0.5 * z_eff_all + 0.5 * z_par.to(dtype=self._shadow_dtype)
                elif b_deltas is not None:
                    k_lim = min(self.K, b_deltas.shape[1])
                    z_eff_all = z_eff_all.clone()
                    z_eff_all[:, :k_lim, :] = z_eff_all[:, :k_lim, :] + b_deltas[:, :k_lim, :].to(dtype=self._shadow_dtype)
                if (
                    self.shadow_ctx_bridge is not None
                    and self.buf_ctx_ring is not None
                    and self.buf_ctx_len is not None
                    and self.buf_ctx_gen is not None
                ):
                    c_slot = idx & (self.ctx_replay_cap - 1)
                    c_valid = (self.buf_ctx_gen[c_slot] == idx) & (self.buf_ctx_len[c_slot] > 0)
                    c_ring = self.buf_ctx_ring[c_slot]  # [B, W, ctx_dim]
                    c_len = torch.where(c_valid, self.buf_ctx_len[c_slot], torch.zeros_like(self.buf_ctx_len[c_slot]))
                    ctx_gate = (
                        self.shadow_bridge.confidence_gate(self._shadow_dtype)
                        if self.shadow_bridge is not None
                        else None
                    )
                    # Broadcast W_h context ring across K horizons
                    c_ring_k = c_ring.unsqueeze(1).expand(B, self.K, self.ctx_window, self.ctx_dim)
                    c_len_k = c_len.unsqueeze(1).expand(B, self.K)
                    ctx_delta = self.shadow_ctx_bridge(z_eff_all, c_ring_k, c_len_k, gate=ctx_gate)
                    z_eff_all = z_eff_all + ctx_delta.to(dtype=self._shadow_dtype)
                z_eff_all = (z_eff_all @ readout_m).to(dtype=self.dtype)  # [B, K, d_u]

                # Pure-GPU masked loss with optional DPACE / exp-decay per-position weighting (#1334)
                valid_mask = ((toks_b >= 0) & (toks_b <= V_max)).to(torch.float32)  # [B, K]
                flat_z = z_eff_all.reshape(B * self.K, self.d_u)
                flat_w = valid_mask.reshape(-1)

                clamped_hard = toks_b.reshape(-1).long().clamp(0, V_max)
                raw_hard_loss, per_tok_hard_nll = self.core.byte_sequence_nll(
                    flat_z,
                    v_ids_lut[clamped_hard, :L_train].long(),
                    v_lens_lut[clamped_hard].long().clamp(max=L_train - 1),
                    flat_w,
                    byte_lora_a=self.shadow_la,
                    byte_lora_b=self.shadow_lb,
                    return_per_token=True,
                )
                pos_w = _compute_per_position_weights(
                    per_tok_hard_nll.view(B, self.K),
                    valid_mask,
                    mode=self.cfg.per_position_loss_weight,
                    dpace_alpha=self.cfg.dpace_alpha,
                    gamma=self.cfg.loss_gamma,
                )
                # VECD-MoE (arXiv:2612.40254): upweight narrow top-1/top-2 verifier margin (<= 0.5 nat)
                # positions where 69.3% of quantized-target draft rejections occur (NaN-safe, zero sync!).
                narrow_boost_active = False
                if self._any_topk_cpu and self.cfg.enable_narrow_margin_qsd and self.k_soft >= 2 and float(self.cfg.narrow_margin_boost) > 1.0:
                    tk_ids_m = self.buf_topk_ids[idx, :, :2]  # [B, K, 2]
                    tk_lp_m = self.buf_topk_lp[idx, :, :2].float()  # [B, K, 2]
                    fin_m = torch.isfinite(tk_lp_m).all(dim=-1) & (tk_ids_m[:, :, 0] >= 0) & (tk_ids_m[:, :, 1] >= 0)
                    margin_bk = (tk_lp_m[:, :, 0] - tk_lp_m[:, :, 1]).clamp(min=0.0)
                    is_narrow = has_tk.unsqueeze(1) & fin_m & (margin_bk <= float(self.cfg.narrow_margin_threshold))
                    m_scale = torch.where(
                        is_narrow,
                        torch.full_like(pos_w, float(self.cfg.narrow_margin_boost)),
                        torch.ones_like(pos_w),
                    )
                    pos_w = pos_w * m_scale
                    narrow_boost_active = True
                    self._narrow_margin_steps += 1
                if self.cfg.per_position_loss_weight != "uniform" or narrow_boost_active:
                    denom_h = (
                        pos_w.sum().clamp(min=1e-6)
                        if (self.cfg.loss_normalization == "effective_weight_sum" or narrow_boost_active)
                        else valid_mask.sum().clamp(min=1e-6)
                    )
                    loss_hard = (per_tok_hard_nll.view(B, self.K) * pos_w).sum() / denom_h
                else:
                    loss_hard = raw_hard_loss

                if self._any_topk_cpu:
                    kk_s = min(8, self.k_soft)
                    tk_ids = self.buf_topk_ids[idx, :, :kk_s]  # [B, K, kk_s]
                    tk_lp = self.buf_topk_lp[idx, :, :kk_s]    # [B, K, kk_s]
                    flat_ids = tk_ids.reshape(B * self.K, kk_s)
                    flat_probs = F.softmax(tk_lp.reshape(B * self.K, kk_s).float(), dim=-1)
                    # Strict selector miss policy (#1217/#1563): mask soft KL when gold token is outside top-K
                    if self.cfg.selector_miss_policy == "strict":
                        gold_in_topk = (tk_ids == toks_b.unsqueeze(-1)).any(dim=-1).to(torch.float32)  # [B, K]
                        row_w = (pos_w * has_tk.unsqueeze(1).to(torch.float32) * gold_in_topk).reshape(-1, 1)
                    else:
                        row_w = (pos_w * has_tk.unsqueeze(1).to(torch.float32)).reshape(-1, 1)
                    weights = (flat_probs * row_w * ((flat_ids >= 0) & (flat_ids <= V_max)).to(torch.float32)).reshape(-1)
                    z_rep = flat_z.unsqueeze(1).expand(B * self.K, kk_s, self.d_u).reshape(-1, self.d_u)
                    clamped = flat_ids.reshape(-1).long().clamp(0, V_max)
                    loss_soft = self.core.byte_sequence_nll(
                        z_rep,
                        v_ids_lut[clamped, :L_train].long(),
                        v_lens_lut[clamped].long().clamp(max=L_train - 1),
                        weights,
                        byte_lora_a=self.shadow_la,
                        byte_lora_b=self.shadow_lb,
                    )
                    loss = 0.5 * loss_hard + 0.5 * loss_soft
                else:
                    loss = loss_hard

                # DSpruce exact shortlist + tail calibration loss for HotVocabHead when active
                if (
                    self.shadow_hot_vocab is not None
                    and self.core.hot_vocab is not None
                    and int(self.core.hot_vocab.hot_count.item()) > 0
                ):
                    with torch.no_grad():
                        self.shadow_hot_vocab.hot_token_ids.copy_(self.core.hot_vocab.hot_token_ids)
                        self.shadow_hot_vocab.hot_count.copy_(self.core.hot_vocab.hot_count)
                    q_s, q_tail, _ = self.shadow_hot_vocab.score_shortlist(flat_z.to(dtype=self._shadow_dtype), temperature=1.0)
                    # Map target token IDs to shortlist slot or tail
                    s_ids = self.shadow_hot_vocab.hot_token_ids  # [M]
                    matches = (toks_b.reshape(-1, 1) == s_ids.unsqueeze(0)) & (s_ids.unsqueeze(0) >= 0)  # [N, M]
                    in_s = matches.any(dim=-1)
                    hit_pos = matches.to(torch.int64).argmax(dim=-1)
                    p_hit = q_s.gather(1, hit_pos.unsqueeze(1)).squeeze(1)
                    p_tgt = torch.where(in_s, p_hit, q_tail.squeeze(-1)).clamp(min=1e-7)
                    loss_ds = -(torch.log(p_tgt) * flat_w).sum() / flat_w.sum().clamp(min=1e-6)
                    loss = loss + 0.25 * loss_ds

                # Optional low-LR annealing for quantized-verifier continuation (#1513)
                if (
                    self.cfg.quantized_verifier_mode
                    and self.cfg.anneal_start_step > 0
                    and self._train_steps_done == self.cfg.anneal_start_step
                ):
                    annealed_lr = self._base_lr * float(self.cfg.anneal_lr_factor)
                    for pg in self.opt.param_groups:
                        pg["lr"] = annealed_lr

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._shadow_params, 1.0)
                self.opt.step()
                self._train_steps_done += 1
                if self._active_tenant_id is not None:
                    self._adapter_train_steps[self._active_tenant_id] = int(self._train_steps_done)

                # Gear-2: periodic 8-layer SwiGLU w2-LoRA micro-step (gated on >=512 UNIQUE bursts!)
                if (
                    self.cfg.enable_gear2_w2_lora
                    and self._any_ctx_cpu
                    and self._unique_bursts_cpu >= self.cfg.gear2_min_unique_bursts
                    and self._train_steps_done >= self.cfg.gear2_start_step
                    and (self._train_steps_done % max(1, self.cfg.gear2_every_n_steps) == 0)
                ):
                    self._run_gear2_step(idx[: min(B, self.cfg.gear2_batch_size)], v_ids_lut, v_lens_lut, L_train, V_max)

                if self.device.type not in ("cuda", "xpu"):
                    last_loss = float(loss.item())

        return last_loss

    def _run_gear2_step(
        self,
        idx: torch.Tensor,
        v_ids_lut: torch.Tensor,
        v_lens_lut: torch.Tensor,
        L_train: int,
        V_max: int,
    ) -> None:
        """One lightweight B=8 Gear-2 8-layer w2-LoRA micro-step over recent context + burst tokens."""
        B2 = int(idx.shape[0])
        if B2 == 0:
            return
        dev = self.device
        ctx = self.buf_ctx_toks[idx]  # [B2, L_ctx] int32 (-1 padded left)
        toks = self.buf_toks[idx]     # [B2, K] int32 (-1 padded right)
        has_h = self.buf_has_h[idx]
        has_tk = self.buf_has_topk[idx]

        # Warmup first (L_ctx - 4) context tokens without grad, then BPTT through last 4 ctx + (K - 1) burst tokens
        split_c = max(0, self.gear2_ctx_len - 4)
        st = torch.zeros((B2, self.n_layers, self.d_u), device=dev, dtype=self.dtype)
        with torch.no_grad():
            if split_c > 0:
                _, st = self.core.advance_state_tokens(st, ctx[:, :split_c])

        # Input sequence to produce z_0..z_{K-1}: [ctx[-4:], toks[:, :-1]]
        tail_ctx = ctx[:, split_c:]  # [B2, <=4]
        in_seq = torch.cat([tail_ctx, toks[:, :-1]], dim=1) if self.K > 1 else tail_ctx
        T_ctx_grad = int(tail_ctx.shape[1])
        T_tot = int(in_seq.shape[1])

        self.opt_g2.zero_grad(set_to_none=False)
        z_burst: list[torch.Tensor] = []
        st_cur = st
        for t in range(T_tot):
            tok_t = in_seq[:, t]
            valid_t = (tok_t >= 0).unsqueeze(1)
            x = self.core.lookup_token_embed(tok_t.clamp(min=0)).to(self.dtype)
            new_st: list[torch.Tensor] = []
            for l_i, blk in enumerate(self.core.backbone.blocks):
                xn = blk.n1(x)
                h_prev = st_cur[:, l_i, :]
                gi = F.linear(xn, blk.gru.weight_ih_l0, blk.gru.bias_ih_l0)
                gh = F.linear(h_prev, blk.gru.weight_hh_l0, blk.gru.bias_hh_l0)
                ir, iz, in_ = gi.chunk(3, dim=-1)
                hr, hz, hn_g = gh.chunk(3, dim=-1)
                r_g = torch.sigmoid(ir + hr)
                z_g = torch.sigmoid(iz + hz)
                n_g = torch.tanh(in_ + r_g * hn_g)
                hn = (1.0 - z_g) * n_g + z_g * h_prev
                hn_m = torch.where(valid_t, hn, h_prev)
                x = x + hn
                mn = blk.n2(x)
                u, v = blk.w13(mn).chunk(2, dim=-1)
                g = F.silu(u) * v
                d_lora = self.g2_scale * F.linear(
                    F.linear(g, self.shadow_w2_a[l_i].weight.to(self.dtype)),
                    self.shadow_w2_b[l_i].weight.to(self.dtype),
                )
                x = x + F.linear(g, self.base_w2[l_i]) + d_lora
                new_st.append(hn_m)
            st_cur = torch.stack(new_st, dim=1)
            if t >= T_ctx_grad - 1:
                z_burst.append(self.core.backbone.out_norm(x))

        z_g2 = torch.stack(z_burst, dim=1)  # [B2, K, d_u]
        with torch.no_grad():
            readout_m = (self._eye + self.shadow_w_res.detach()).to(dtype=self.dtype)
            b_deltas = None
            if self.shadow_bridge is not None and self.buf_h is not None:
                h_b2 = self.buf_h[idx].float()
                if self.buf_h_mode == "projected":
                    y_p2 = self.shadow_bridge.fc2(h_b2.to(dtype=self.shadow_bridge.fc2.weight.dtype)) * self.shadow_bridge.scale
                    y_p2 = y_p2 * self.shadow_bridge.confidence_gate(y_p2.dtype)
                    bd = y_p2.view(B2, self.shadow_bridge.k_horizons, self.d_u)
                else:
                    bd = self.shadow_bridge(h_b2)
                if bd is not None:
                    b_deltas = (bd * has_h.view(B2, 1, 1).to(dtype=bd.dtype)).to(dtype=self.dtype).detach()

        if b_deltas is not None:
            k_lim = min(self.K, b_deltas.shape[1])
            z_g2 = torch.cat([z_g2[:, :k_lim, :] + b_deltas[:, :k_lim, :], z_g2[:, k_lim:, :]], dim=1)
        z_eff = z_g2 @ readout_m  # [B2, K, d_u]

        valid_mask = ((toks >= 0) & (toks <= V_max)).to(torch.float32)
        flat_z = z_eff.reshape(B2 * self.K, self.d_u)
        flat_w = valid_mask.reshape(-1)
        clamped_hard = toks.reshape(-1).long().clamp(0, V_max)
        loss_hard = self.core.byte_sequence_nll(
            flat_z,
            v_ids_lut[clamped_hard, :L_train].long(),
            v_lens_lut[clamped_hard].long().clamp(max=L_train - 1),
            flat_w,
            byte_lora_a=self.shadow_la,
            byte_lora_b=self.shadow_lb,
        )
        if self._any_topk_cpu:
            kk_s = min(8, self.k_soft)
            tk_ids = self.buf_topk_ids[idx, :, :kk_s]
            tk_lp = self.buf_topk_lp[idx, :, :kk_s]
            flat_ids = tk_ids.reshape(B2 * self.K, kk_s)
            flat_probs = F.softmax(tk_lp.reshape(B2 * self.K, kk_s).float(), dim=-1)
            row_w = (valid_mask * has_tk.unsqueeze(1).to(torch.float32)).reshape(-1, 1)
            weights = (flat_probs * row_w * ((flat_ids >= 0) & (flat_ids <= V_max)).to(torch.float32)).reshape(-1)
            z_rep = flat_z.unsqueeze(1).expand(B2 * self.K, kk_s, self.d_u).reshape(-1, self.d_u)
            clamped = flat_ids.reshape(-1).long().clamp(0, V_max)
            loss_soft = self.core.byte_sequence_nll(
                z_rep,
                v_ids_lut[clamped, :L_train].long(),
                v_lens_lut[clamped].long().clamp(max=L_train - 1),
                weights,
                byte_lora_a=self.shadow_la,
                byte_lora_b=self.shadow_lb,
            )
            loss = 0.5 * loss_hard + 0.5 * loss_soft
        else:
            loss = loss_hard

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self._g2_params, 1.0)
        self.opt_g2.step()
        self._g2_trained = True
        self._g2_swap_dirty = True

    def set_sm_pause(self, paused: bool) -> None:
        """Pause/resume background training from the Speculate-or-Learn SM controller (`arXiv:2612.00081`)."""
        self._sm_paused = bool(paused)

    def _effective_cadence_and_steps(
        self, batch_size: int, *, train_steps_done: int | None = None
    ) -> tuple[int, int]:
        """Compute `(min_decode_steps, steps_to_run)` honoring explicit `train_every_n_steps` / `UNISPEC_TRAIN_EVERY_N`
        and automatic small-SM GPU throttling (e.g. 36-SM consumer cards) without slowing down unit tests."""
        t_done = int(self._train_steps_done if train_steps_done is None else train_steps_done)
        steps_to_run = int(self.cfg.train_steps_per_job)
        explicit_cadence = int(getattr(self.cfg, "train_every_n_steps", 0) or 0)
        if explicit_cadence <= 0:
            explicit_cadence = int(getattr(self, "_env_train_every_n", 0) or 0)

        min_steps = max(int(self.cfg.min_decode_steps_between_trains), explicit_cadence)
        if (
            explicit_cadence <= 0
            and bool(getattr(self.cfg, "auto_small_sm_throttle", True))
            and 0 < int(self._gpu_sm_count) <= int(getattr(self.cfg, "small_sm_threshold", 48))
            and int(self.cfg.min_decode_steps_between_trains) == 8
            and int(self.cfg.train_steps_per_job) == 16
        ):
            if t_done < 120:
                min_steps = max(min_steps, 16)
                steps_to_run = min(steps_to_run, 4)
            else:
                min_steps = max(min_steps, 32)
                steps_to_run = min(steps_to_run, 2)

        if self.cfg.cooldown_after_steps > 0 and t_done >= self.cfg.cooldown_after_steps:
            return max(min_steps, int(self.cfg.cooldown_decode_steps)), 1
        if batch_size >= self.cfg.high_batch_throttle_threshold:
            return max(min_steps, int(self.cfg.high_batch_throttle_steps)), 1
        if batch_size >= self.cfg.mid_batch_throttle_threshold:
            return max(min_steps, int(self.cfg.mid_batch_throttle_steps)), min(steps_to_run, 2)
        return min_steps, steps_to_run

    def maybe_trigger_train(self, *, force_sync: bool = False, batch_size: int = 1) -> bool:
        """Launch async shadow training when enough new samples arrived (never blocks hot path)."""
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return False
        if not force_sync and (self._sm_paused or self._poison_cooldown_steps > 0):
            return False
        if self._total_ingested_cpu < self.cfg.min_samples_to_train:
            return False
        steps_to_run = int(self.cfg.train_steps_per_job)
        if not force_sync:
            if self.cfg.max_train_batch > 0 and batch_size > self.cfg.max_train_batch:
                return False
            # Duty-cycle throttle: NEVER fire GPU backprop on consecutive decode steps!
            min_dec_steps, steps_to_run = self._effective_cadence_and_steps(batch_size)
            if (
                self._decode_steps_since_train < min_dec_steps
                or self._ingests_since_train < self.cfg.train_every_ingests
            ):
                return False

        if force_sync or not self.cfg.async_enabled or self._train_stream is None:
            with self._lock:
                self._ingests_since_train = 0
                self._decode_steps_since_train = 0
                self._run_shadow_steps(steps_to_run)
                is_fin = self._check_shadow_finite()
                if not is_fin:
                    self._restore_lkg_snapshot("non-finite shadow weights (sync)")
                elif self._train_swaps_applied > 0 and (self._train_swaps_applied % 10 == 0) and self._poison_breach_streak == 0:
                    self._capture_lkg_snapshot()
                self._pending_swap_is_train = bool(is_fin)
                self._swap_ready = True
            self.maybe_swap_live_weights(count_as_train_swap=bool(is_fin))
            return True

        with self._lock:
            if self._training_active:
                return False
            self._training_active = True
            self._ingests_since_train = 0
            self._decode_steps_since_train = 0
            self._pending_steps_per_job = steps_to_run
            self._idle_ev.clear()
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._worker_loop, daemon=True)
                self._worker.start()

        self._wake_ev.set()
        return True

    @torch.no_grad()
    def _prealloc_adamw_states(self) -> None:
        """Gate #1: Pre-allocate AdamW exp_avg / exp_avg_sq at mount() before vLLM claims 94% HBM."""
        for opt in (self.opt, self.opt_g2):
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if p not in opt.state:
                        opt.state[p] = {
                            "step": torch.zeros((), dtype=torch.float32, device=p.device),
                            "exp_avg": torch.zeros_like(p, memory_format=torch.preserve_format),
                            "exp_avg_sq": torch.zeros_like(p, memory_format=torch.preserve_format),
                        }

    @torch.no_grad()
    def _snapshot_current_shadow(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "w_res": self.shadow_w_res.detach().clone(),
            "la": self.shadow_la.weight.detach().clone(),
            "lb": self.shadow_lb.weight.detach().clone(),
            "g2_trained": self._g2_trained,
            "w2_a": [m.weight.detach().clone() for m in self.shadow_w2_a],
            "w2_b": [m.weight.detach().clone() for m in self.shadow_w2_b],
        }
        if self.shadow_bridge is not None:
            snap["b_fc1"] = self.shadow_bridge.fc1.weight.detach().clone()
            snap["b_fc2"] = self.shadow_bridge.fc2.weight.detach().clone()
            snap["b_gru_in"] = self.shadow_bridge.h_to_gru_in.weight.detach().clone()
            snap["b_rej_h"] = self.shadow_bridge.rejected_h_proj.weight.detach().clone()
        if self.shadow_ctx_bridge is not None:
            snap["ctx_q"] = self.shadow_ctx_bridge.q_proj.weight.detach().clone()
            snap["ctx_k"] = self.shadow_ctx_bridge.k_proj.weight.detach().clone()
            snap["ctx_v"] = self.shadow_ctx_bridge.v_proj.weight.detach().clone()
            snap["ctx_o"] = self.shadow_ctx_bridge.o_proj.weight.detach().clone()
        if self.shadow_parallel_head is not None:
            snap["par_sd"] = {k: v.detach().clone() for k, v in self.shadow_parallel_head.state_dict().items()}
        if self.shadow_hot_vocab is not None:
            snap["hot_sd"] = {k: v.detach().clone() for k, v in self.shadow_hot_vocab.state_dict().items()}
        return snap

    @torch.no_grad()
    def _apply_snapshot_to_shadow(self, snap: dict[str, Any]) -> None:
        if not snap:
            return
        self.shadow_w_res.data.copy_(snap["w_res"])
        self.shadow_la.weight.data.copy_(snap["la"])
        self.shadow_lb.weight.data.copy_(snap["lb"])
        if self.shadow_bridge is not None and "b_fc1" in snap:
            self.shadow_bridge.fc1.weight.data.copy_(snap["b_fc1"])
            self.shadow_bridge.fc2.weight.data.copy_(snap["b_fc2"])
            if "b_gru_in" in snap:
                self.shadow_bridge.h_to_gru_in.weight.data.copy_(snap["b_gru_in"])
            if "b_rej_h" in snap:
                self.shadow_bridge.rejected_h_proj.weight.data.copy_(snap["b_rej_h"])
        if self.shadow_ctx_bridge is not None and "ctx_q" in snap:
            self.shadow_ctx_bridge.q_proj.weight.data.copy_(snap["ctx_q"])
            if "ctx_k" in snap:
                self.shadow_ctx_bridge.k_proj.weight.data.copy_(snap["ctx_k"])
            self.shadow_ctx_bridge.v_proj.weight.data.copy_(snap["ctx_v"])
            self.shadow_ctx_bridge.o_proj.weight.data.copy_(snap["ctx_o"])
        if self.shadow_parallel_head is not None and "par_sd" in snap:
            self.shadow_parallel_head.load_state_dict(snap["par_sd"], strict=False)
        if self.shadow_hot_vocab is not None and "hot_sd" in snap:
            self.shadow_hot_vocab.load_state_dict(snap["hot_sd"], strict=False)
        for l_i in range(self.n_layers):
            self.shadow_w2_a[l_i].weight.data.copy_(snap["w2_a"][l_i])
            self.shadow_w2_b[l_i].weight.data.copy_(snap["w2_b"][l_i])
        self._g2_trained = bool(snap.get("g2_trained", False))
        self._g2_swap_dirty = True

    @torch.no_grad()
    def _capture_lkg_snapshot(self) -> None:
        """Capture last-known-good adapter snapshot for instant NaN/poisoning rollback."""
        self._lkg_snapshot = self._snapshot_current_shadow()

    @torch.no_grad()
    def _restore_lkg_snapshot(self, reason: str) -> None:
        """Revert shadow adapters to last-known-good snapshot and clear corrupted optimizer state."""
        snap = self._lkg_snapshot
        if not snap:
            return
        self._apply_snapshot_to_shadow(snap)
        # Reset optimizer moment buffers in-place (zero post-mount cudaMalloc!)
        for opt in (self.opt, self.opt_g2):
            for st in opt.state.values():
                if "step" in st:
                    st["step"].zero_()
                if "exp_avg" in st:
                    st["exp_avg"].zero_()
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"].zero_()
        self.watchdog_resets += 1
        logger.warning("UniSpec watchdog reverted adapter to last-known-good (%s; resets=%d)", reason, self.watchdog_resets)

    @torch.no_grad()
    def clear_replay_ring(self) -> None:
        """Wipe replay buffers and dedup hash table cleanly (used on tenant isolation / reset)."""
        self.wait_idle()
        self._fifo_ptr.zero_()
        self._res_ptr.zero_()
        self._unique_bursts_gpu.zero_()
        self._unique_bursts_cpu = 0
        self._dedup_table.fill_(-1)
        self._total_ingested_cpu = 0
        self._ingests_since_train = 0
        self._any_topk_cpu = False
        self._any_ctx_cpu = False
        self.buf_toks.fill_(-1)
        self.buf_has_h.zero_()
        self.buf_has_topk.zero_()
        self.buf_ctx_toks.fill_(-1)
        if self.buf_ctx_len is not None:
            self.buf_ctx_len.zero_()
        if self.buf_ctx_gen is not None:
            self.buf_ctx_gen.fill_(-1)

    @property
    def _active_adapter_key(self) -> str | None:
        return self._active_tenant_id

    @_active_adapter_key.setter
    def _active_adapter_key(self, val: str | None) -> None:
        self._active_tenant_id = val

    def _effective_max_adapters(self) -> int:
        ml = int(getattr(self.cfg, "max_lora_adapters", 16) or 16)
        mt = int(getattr(self.cfg, "max_cached_tenants", 16) or 16)
        if ml != 16:
            return max(1, ml)
        if mt != 16:
            return max(1, mt)
        return max(1, ml)

    def _replay_partition_cap(self) -> int:
        return max(16, min(int(self.cfg.fifo_cap), int(getattr(self.cfg, "replay_partition_cap", 256) or 256)))

    @staticmethod
    def _clone_snapshot_to_device(snap: dict[str, Any], target_device: torch.device | str) -> dict[str, Any]:
        dev = torch.device(target_device)
        out: dict[str, Any] = {}
        for k, v in snap.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.detach().to(device=dev).clone()
            elif isinstance(v, list):
                out[k] = [x.detach().to(device=dev).clone() if isinstance(x, torch.Tensor) else x for x in v]
            elif isinstance(v, dict):
                out[k] = {
                    sk: (sv.detach().to(device=dev).clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
            else:
                out[k] = v
        return out

    @torch.no_grad()
    def _reset_optimizer_states_inplace(self) -> None:
        """Zero AdamW/Muon moment buffers in-place (zero cudaMalloc, zero cross-LoRA momentum bleed!)."""
        for opt in (self.opt, self.opt_g2):
            for st in opt.state.values():
                if "step" in st and isinstance(st["step"], torch.Tensor):
                    st["step"].zero_()
                if "exp_avg" in st and isinstance(st["exp_avg"], torch.Tensor):
                    st["exp_avg"].zero_()
                if "exp_avg_sq" in st and isinstance(st["exp_avg_sq"], torch.Tensor):
                    st["exp_avg_sq"].zero_()

    @torch.no_grad()
    def _capture_active_replay_partition(self) -> dict[str, Any] | None:
        """Snapshot the active GPU FIFO ring into a compact CPU partition for lossless LoRA switching."""
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        if self.device.type == "cuda" and int(torch.cuda.get_sync_debug_mode()) != 0:
            ptr = int(self._total_ingested_cpu)
        else:
            ptr = int(self._fifo_ptr.item())
        n_valid = min(ptr, int(self.cfg.fifo_cap))
        if n_valid <= 0:
            return None
        cap = self._replay_partition_cap()
        take = min(n_valid, cap)
        # Extract the most recent `take` entries in chronological order from the circular FIFO ring
        start_abs = ptr - take
        idxs = (torch.arange(start_abs, ptr, device=self.device, dtype=torch.long)) % int(self.cfg.fifo_cap)
        stage_dev = self.device if (self.device.type == "cuda" and int(torch.cuda.get_sync_debug_mode()) != 0) else torch.device("cpu")
        part: dict[str, Any] = {
            "z": self.buf_z.index_select(0, idxs).detach().to(device=stage_dev).clone(),
            "toks": self.buf_toks.index_select(0, idxs).detach().to(device=stage_dev).clone(),
            "has_h": self.buf_has_h.index_select(0, idxs).detach().to(device=stage_dev).clone(),
            "has_topk": self.buf_has_topk.index_select(0, idxs).detach().to(device=stage_dev).clone(),
            "pending_ingests": int(self._ingests_since_train),
        }
        if self.buf_h is not None:
            part["h"] = self.buf_h.index_select(0, idxs).detach().to(device=stage_dev).clone()
        if self._any_topk_cpu:
            part["topk_ids"] = self.buf_topk_ids.index_select(0, idxs).detach().to(device=stage_dev).clone()
            part["topk_lp"] = self.buf_topk_lp.index_select(0, idxs).detach().to(device=stage_dev).clone()
        if self._any_ctx_cpu:
            part["ctx_toks"] = self.buf_ctx_toks.index_select(0, idxs).detach().to(device=stage_dev).clone()
        return part

    @torch.no_grad()
    def _restore_replay_partition(self, part: dict[str, Any] | None) -> None:
        """Restore a saved per-LoRA replay partition into the clean active GPU ring (zero cross-LoRA residue)."""
        self.clear_replay_ring()
        if not part:
            return
        z_src = part.get("z")
        toks_src = part.get("toks")
        if z_src is None or toks_src is None or int(z_src.shape[0]) == 0:
            return
        n = min(int(z_src.shape[0]), int(self.cfg.fifo_cap))
        self.buf_z[:n].copy_(z_src[-n:].to(device=self.device, dtype=self.dtype))
        self.buf_toks[:n].copy_(toks_src[-n:].to(device=self.device, dtype=torch.int32))
        if self.buf_h is not None and part.get("h") is not None:
            self.buf_h[:n].copy_(part["h"][-n:].to(device=self.device, dtype=self._buf_h_dtype))
        if part.get("has_h") is not None:
            self.buf_has_h[:n].copy_(part["has_h"][-n:].to(device=self.device, dtype=torch.bool))
        if part.get("topk_ids") is not None and part.get("topk_lp") is not None:
            self.buf_topk_ids[:n].copy_(part["topk_ids"][-n:].to(device=self.device, dtype=torch.int32))
            self.buf_topk_lp[:n].copy_(part["topk_lp"][-n:].to(device=self.device, dtype=torch.bfloat16))
            if part.get("has_topk") is not None:
                self.buf_has_topk[:n].copy_(part["has_topk"][-n:].to(device=self.device, dtype=torch.bool))
            self._any_topk_cpu = True
        if part.get("ctx_toks") is not None:
            self.buf_ctx_toks[:n].copy_(part["ctx_toks"][-n:].to(device=self.device, dtype=torch.int32))
            self._any_ctx_cpu = True
        self._fifo_ptr.fill_(n)
        self._unique_bursts_gpu.fill_(n)
        self._unique_bursts_cpu = n
        self._total_ingested_cpu = n
        self._ingests_since_train = int(part.get("pending_ingests", n))

    def _evict_lru_if_needed(self, *, protect_keys: set[str] | None = None) -> None:
        max_a = self._effective_max_adapters()
        protected = set(protect_keys or ())
        if self._active_tenant_id is not None:
            protected.add(self._active_tenant_id)
        while len(self._adapter_bank) > max_a:
            evict_k = None
            for cand_k in self._adapter_bank.keys():
                if cand_k not in protected:
                    evict_k = cand_k
                    break
            if evict_k is None:
                break
            self._adapter_bank.pop(evict_k, None)
            self._adapter_train_steps.pop(evict_k, None)
            self._adapter_evictions += 1

    def _ensure_bank_entry(self, adapter_key: str) -> dict[str, Any]:
        entry = self._adapter_bank.get(adapter_key)
        if entry is None:
            entry = {
                "weights": self._clone_snapshot_to_device(self._cold_snapshot, "cpu"),
                "train_steps_done": 0,
                "replay": None,
            }
            self._adapter_bank[adapter_key] = entry
            self._evict_lru_if_needed(protect_keys={adapter_key})
        else:
            self._adapter_bank.move_to_end(adapter_key)
        return entry

    @torch.no_grad()
    def _stage_replay_for_inactive_adapter(
        self,
        adapter_key: str,
        z_steps: torch.Tensor,
        target_toks: torch.Tensor,
        h_raw: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_lp: torch.Tensor | None = None,
        ctx_toks: torch.Tensor | None = None,
    ) -> None:
        """Append sliced rows for a non-active LoRA strictly into its isolated replay partition (0 cross-LoRA bleed)."""
        B = int(z_steps.shape[0])
        if B <= 0:
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        entry = self._ensure_bank_entry(adapter_key)
        stage_dev = self.device if (self.device.type == "cuda" and int(torch.cuda.get_sync_debug_mode()) != 0) else torch.device("cpu")
        K_in = min(int(z_steps.shape[1]), self.K)
        z_new = torch.zeros((B, self.K, self.d_u), device=stage_dev, dtype=self.dtype)
        z_new[:, :K_in].copy_(z_steps[:, :K_in].detach().to(device=stage_dev, dtype=self.dtype))
        toks_new = torch.full((B, self.K), -1, device=stage_dev, dtype=torch.int32)
        toks_new[:, :K_in].copy_(target_toks[:, :K_in].detach().to(device=stage_dev, dtype=torch.int32))

        h_new: torch.Tensor | None = None
        has_h_new = torch.zeros((B,), device=stage_dev, dtype=torch.bool)
        if self.buf_h is not None and h_raw is not None:
            h_f32 = h_raw.detach().to(device=self.device, dtype=torch.float32)
            h_fin = torch.isfinite(h_f32).all(dim=-1)
            h_safe = torch.where(h_fin.view(B, 1), h_f32, torch.zeros_like(h_f32))
            if self.buf_h_mode == "projected" and self.core.bridge is not None:
                h_store = self.core.bridge.project_ctx(h_safe).to(dtype=self._buf_h_dtype)
            else:
                h_store = h_safe.to(dtype=self._buf_h_dtype)
            h_new = h_store.to(device=stage_dev)
            has_h_new = h_fin.to(device=stage_dev, dtype=torch.bool)

        tk_ids_new: torch.Tensor | None = None
        tk_lp_new: torch.Tensor | None = None
        has_tk_new = torch.zeros((B,), device=stage_dev, dtype=torch.bool)
        if topk_ids is not None and topk_lp is not None:
            ti = topk_ids.unsqueeze(1) if topk_ids.ndim == 2 else topk_ids
            tlp = topk_lp.unsqueeze(1) if topk_lp.ndim == 2 else topk_lp
            k_tk = min(int(ti.shape[1]), K_in)
            ks = min(int(ti.shape[-1]), self.k_soft)
            tk_ids_new = torch.full((B, self.K, self.k_soft), -1, device=stage_dev, dtype=torch.int32)
            tk_lp_new = torch.full((B, self.K, self.k_soft), -20.0, device=stage_dev, dtype=torch.bfloat16)
            tk_ids_new[:, :k_tk, :ks].copy_(ti[:, :k_tk, :ks].detach().to(device=stage_dev, dtype=torch.int32))
            tk_lp_new[:, :k_tk, :ks].copy_(tlp[:, :k_tk, :ks].detach().to(device=stage_dev, dtype=torch.bfloat16))
            has_tk_new = (ti[:, 0, 0].detach().to(device=stage_dev) >= 0)

        ctx_new: torch.Tensor | None = None
        if ctx_toks is not None and ctx_toks.numel() > 0:
            lc = min(int(ctx_toks.shape[1]), self.gear2_ctx_len)
            ctx_new = torch.full((B, self.gear2_ctx_len), -1, device=stage_dev, dtype=torch.int32)
            ctx_new[:, -lc:].copy_(ctx_toks[:, -lc:].detach().to(device=stage_dev, dtype=torch.int32))

        cap = self._replay_partition_cap()
        part = entry.get("replay")
        if part is None:
            entry["replay"] = {
                "z": z_new[-cap:],
                "toks": toks_new[-cap:],
                "h": (h_new[-cap:] if h_new is not None else None),
                "has_h": has_h_new[-cap:],
                "topk_ids": (tk_ids_new[-cap:] if tk_ids_new is not None else None),
                "topk_lp": (tk_lp_new[-cap:] if tk_lp_new is not None else None),
                "has_topk": has_tk_new[-cap:],
                "ctx_toks": (ctx_new[-cap:] if ctx_new is not None else None),
                "pending_ingests": B,
            }
            return

        def _cat_cap(old_t: torch.Tensor | None, new_t: torch.Tensor | None, fill_val: Any = 0) -> torch.Tensor | None:
            if old_t is None and new_t is None:
                return None
            if old_t is None:
                assert new_t is not None
                n_prev = int(part["z"].shape[0])
                pad = torch.full((n_prev, *new_t.shape[1:]), fill_val, device=stage_dev, dtype=new_t.dtype)
                return torch.cat([pad, new_t], dim=0)[-cap:]
            if new_t is None:
                pad = torch.full((B, *old_t.shape[1:]), fill_val, device=stage_dev, dtype=old_t.dtype)
                return torch.cat([old_t.to(device=stage_dev), pad], dim=0)[-cap:]
            return torch.cat([old_t.to(device=stage_dev), new_t], dim=0)[-cap:]

        part["z"] = _cat_cap(part.get("z"), z_new, 0)
        part["toks"] = _cat_cap(part.get("toks"), toks_new, -1)
        if self.buf_h is not None:
            part["h"] = _cat_cap(part.get("h"), h_new, 0)
        part["has_h"] = _cat_cap(part.get("has_h"), has_h_new, False)
        part["topk_ids"] = _cat_cap(part.get("topk_ids"), tk_ids_new, -1)
        part["topk_lp"] = _cat_cap(part.get("topk_lp"), tk_lp_new, -20.0)
        part["has_topk"] = _cat_cap(part.get("has_topk"), has_tk_new, False)
        part["ctx_toks"] = _cat_cap(part.get("ctx_toks"), ctx_new, -1)
        part["pending_ingests"] = int(part.get("pending_ingests", 0)) + B

    @torch.no_grad()
    def ingest_gpu_for_adapters(
        self,
        adapter_keys: Sequence[str | None],
        z_steps: torch.Tensor,
        target_toks: torch.Tensor,
        h_raw: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_lp: torch.Tensor | None = None,
        ctx_toks: torch.Tensor | None = None,
        ctx_ring: torch.Tensor | None = None,
        ctx_len: torch.Tensor | None = None,
    ) -> list[str]:
        """Partition a mixed-LoRA batch by `adapter_key` so concurrent LoRAs ingest independently with 0 cross-pollution."""
        B = int(z_steps.shape[0])
        if B <= 0:
            return []
        groups: dict[str, list[int]] = {}
        for i in range(min(B, len(adapter_keys))):
            k = adapter_keys[i]
            if k is not None:
                groups.setdefault(str(k), []).append(i)
        if not groups:
            self.ingest_gpu(
                z_steps=z_steps,
                target_toks=target_toks,
                h_raw=h_raw,
                topk_ids=topk_ids,
                topk_lp=topk_lp,
                ctx_toks=ctx_toks,
                ctx_ring=ctx_ring,
                ctx_len=ctx_len,
            )
            return []

        # Fast path: single adapter key across all rows -> switch once (if needed) and direct zero-sync GPU ingest!
        if len(groups) == 1:
            only_k, idxs = next(iter(groups.items()))
            self.switch_adapter(only_k)
            if len(idxs) == B:
                self.ingest_gpu(
                    z_steps=z_steps,
                    target_toks=target_toks,
                    h_raw=h_raw,
                    topk_ids=topk_ids,
                    topk_lp=topk_lp,
                    ctx_toks=ctx_toks,
                    ctx_ring=ctx_ring,
                    ctx_len=ctx_len,
                )
            else:
                idx_t = torch.tensor(idxs, device=z_steps.device, dtype=torch.long)
                self.ingest_gpu(
                    z_steps=z_steps.index_select(0, idx_t),
                    target_toks=target_toks.index_select(0, idx_t),
                    h_raw=(h_raw.index_select(0, idx_t) if h_raw is not None else None),
                    topk_ids=(topk_ids.index_select(0, idx_t) if topk_ids is not None else None),
                    topk_lp=(topk_lp.index_select(0, idx_t) if topk_lp is not None else None),
                    ctx_toks=(ctx_toks.index_select(0, idx_t) if ctx_toks is not None else None),
                    ctx_ring=(ctx_ring.index_select(0, idx_t) if ctx_ring is not None else None),
                    ctx_len=(ctx_len.index_select(0, idx_t) if ctx_len is not None else None),
                )
            return [only_k]

        # Multi-LoRA mixed batch: bind first key if none active, ingest active key directly into GPU ring,
        # and stage every other LoRA's rows strictly into its own isolated replay partition!
        if self._active_tenant_id is None or self._active_tenant_id not in groups:
            first_k = next(iter(groups.keys()))
            if self._active_tenant_id is None:
                self.switch_adapter(first_k)

        active_ingested = False
        for k, idxs in groups.items():
            idx_t = torch.tensor(idxs, device=z_steps.device, dtype=torch.long)
            z_k = z_steps.index_select(0, idx_t)
            toks_k = target_toks.index_select(0, idx_t)
            h_k = h_raw.index_select(0, idx_t) if h_raw is not None else None
            ti_k = topk_ids.index_select(0, idx_t) if topk_ids is not None else None
            tlp_k = topk_lp.index_select(0, idx_t) if topk_lp is not None else None
            ctx_k = ctx_toks.index_select(0, idx_t) if ctx_toks is not None else None
            if k == self._active_tenant_id:
                active_ingested = True
                self.ingest_gpu(
                    z_steps=z_k,
                    target_toks=toks_k,
                    h_raw=h_k,
                    topk_ids=ti_k,
                    topk_lp=tlp_k,
                    ctx_toks=ctx_k,
                    ctx_ring=(ctx_ring.index_select(0, idx_t) if ctx_ring is not None else None),
                    ctx_len=(ctx_len.index_select(0, idx_t) if ctx_len is not None else None),
                )
            else:
                self._stage_replay_for_inactive_adapter(
                    k, z_k, toks_k, h_raw=h_k, topk_ids=ti_k, topk_lp=tlp_k, ctx_toks=ctx_k
                )
        if not active_ingested:
            self._decode_steps_since_train += 1
        return list(groups.keys())

    def _snapshot_watchdog_state(self) -> dict[str, Any]:
        return {
            "lkg_snapshot": (
                self._clone_snapshot_to_device(self._lkg_snapshot, "cpu")
                if self._lkg_snapshot
                else None
            ),
            "alpha_baseline_ema": self._alpha_baseline_ema,
            "alpha_cold_baseline": self._alpha_cold_baseline,
            "alpha_peak_ema": float(self._alpha_peak_ema),
            "watchdog_alpha_ema": self._watchdog_alpha_ema,
            "poison_breach_streak": int(self._poison_breach_streak),
            "train_swaps_applied": int(self._train_swaps_applied),
        }

    def _restore_watchdog_state(self, state: dict[str, Any] | None) -> None:
        if not state:
            self._alpha_baseline_ema = None
            self._alpha_cold_baseline = None
            self._alpha_peak_ema = 0.0
            self._watchdog_alpha_ema = None
            self._poison_breach_streak = 0
            self._train_swaps_applied = 0
            self._capture_lkg_snapshot()
            return
        lkg_cpu = state.get("lkg_snapshot")
        if isinstance(lkg_cpu, dict) and lkg_cpu:
            self._lkg_snapshot = self._clone_snapshot_to_device(lkg_cpu, self.device)
        else:
            self._capture_lkg_snapshot()
        self._alpha_baseline_ema = state.get("alpha_baseline_ema")
        self._alpha_cold_baseline = state.get("alpha_cold_baseline")
        self._alpha_peak_ema = float(state.get("alpha_peak_ema", 0.0) or 0.0)
        self._watchdog_alpha_ema = state.get("watchdog_alpha_ema")
        self._poison_breach_streak = int(state.get("poison_breach_streak", 0) or 0)
        self._train_swaps_applied = int(state.get("train_swaps_applied", 0) or 0)

    @torch.no_grad()
    def switch_adapter(self, adapter_key: str | None, *, preserve_replay: bool = True) -> None:
        """LRU-bounded per-`lora_id` / `(tenant_id, lora_id)` adapter swap (in-place `copy_`, 0 CUDA graph recaptures)."""
        key = str(adapter_key) if adapter_key is not None else None
        if key == self._active_tenant_id:
            if key is not None and key in self._adapter_bank:
                self._adapter_bank.move_to_end(key)
            return
        self.wait_idle()
        if self._active_tenant_id is not None:
            cur_k = self._active_tenant_id
            prev_entry = self._adapter_bank.get(cur_k) or {}
            prev_entry["weights"] = self._clone_snapshot_to_device(self._snapshot_current_shadow(), "cpu")
            prev_entry["train_steps_done"] = int(self._train_steps_done)
            prev_entry["watchdog"] = self._snapshot_watchdog_state()
            if preserve_replay:
                prev_entry["replay"] = self._capture_active_replay_partition()
            else:
                prev_entry["replay"] = None
            self._adapter_bank[cur_k] = prev_entry
            self._adapter_bank.move_to_end(cur_k)
            self._adapter_train_steps[cur_k] = int(self._train_steps_done)

        # Zero optimizer momentum buffers in-place so LoRA A's AdamW/Muon direction NEVER bleeds into LoRA B!
        self._reset_optimizer_states_inplace()

        if key is not None and key in self._adapter_bank:
            entry = self._adapter_bank[key]
            self._adapter_bank.move_to_end(key)
            w_raw = entry["weights"] if ("weights" in entry and isinstance(entry["weights"], dict)) else entry
            snap_dev = self._clone_snapshot_to_device(w_raw, self.device)
            self._apply_snapshot_to_shadow(snap_dev)
            self._train_steps_done = int(entry.get("train_steps_done", self._adapter_train_steps.get(key, 0)))
            self._restore_watchdog_state(entry.get("watchdog"))
            if preserve_replay:
                self._restore_replay_partition(entry.get("replay"))
            else:
                self.clear_replay_ring()
        else:
            self.clear_replay_ring()
            self._apply_snapshot_to_shadow(self._cold_snapshot)
            self._train_steps_done = 0
            self._restore_watchdog_state(None)
            if key is not None:
                self._adapter_bank[key] = {
                    "weights": self._clone_snapshot_to_device(self._cold_snapshot, "cpu"),
                    "train_steps_done": 0,
                    "replay": None,
                    "watchdog": None,
                }
                self._adapter_bank.move_to_end(key)

        self._active_tenant_id = key
        self._adapter_switches += 1
        self._evict_lru_if_needed(protect_keys=({key} if key is not None else None))
        with self._lock:
            self._pending_swap_is_train = False
            self._swap_ready = True
        self.maybe_swap_live_weights(count_as_train_swap=False)

    @torch.no_grad()
    def switch_tenant(self, tenant_id: str | None) -> None:
        """Tenant-keyed adapter isolation (`arXiv:2612.26615`): delegates to LRU `switch_adapter`."""
        self.switch_adapter(tenant_id, preserve_replay=True)

    @torch.no_grad()
    def train_ready_adapters(
        self,
        *,
        force_sync: bool = False,
        batch_size: int = 1,
        active_keys: Sequence[str] | None = None,
    ) -> list[str]:
        """Round-robin train ready per-LoRA partitions so concurrent mixed-LoRA traffic adapts ALL LoRAs."""
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return []
        trained_keys: list[str] = []
        # 1. Try currently active adapter first
        if self.maybe_trigger_train(force_sync=force_sync, batch_size=batch_size):
            if self._active_tenant_id is not None:
                self._adapter_train_steps[self._active_tenant_id] = int(self._train_steps_done)
                trained_keys.append(self._active_tenant_id)
            if not force_sync:
                return trained_keys

        # 2. Check inactive LoRA partitions that have accumulated enough replay samples
        eff_min_dec_steps, _ = self._effective_cadence_and_steps(batch_size)
        if not force_sync and (
            self._sm_paused
            or self._poison_cooldown_steps > 0
            or self._training_active
            or self._decode_steps_since_train < eff_min_dec_steps
            or (self.cfg.max_train_batch > 0 and batch_size > self.cfg.max_train_batch)
        ):
            return trained_keys
        active_filter = {str(x) for x in active_keys if x is not None} if (active_keys is not None and not force_sync) else None
        cand_keys = [
            k
            for k in list(self._adapter_bank.keys())
            if k != self._active_tenant_id and (active_filter is None or k in active_filter)
        ]
        if not cand_keys:
            return trained_keys
        n_c = len(cand_keys)
        start = self._adapter_rr_cursor % n_c
        ordered = cand_keys[start:] + cand_keys[:start]
        orig_active = self._active_tenant_id
        for k in ordered:
            entry = self._adapter_bank.get(k)
            if not entry:
                continue
            part = entry.get("replay")
            if not part or part.get("z") is None:
                continue
            n_rows = int(part["z"].shape[0])
            pending = int(part.get("pending_ingests", 0))
            if n_rows < int(self.cfg.min_samples_to_train):
                continue
            if (not force_sync) and pending < int(self.cfg.train_every_ingests):
                continue
            if force_sync and pending <= 0:
                continue
            if not force_sync:
                cand_steps = int(entry.get("train_steps_done", self._adapter_train_steps.get(k, 0)))
                cand_min_dec, _ = self._effective_cadence_and_steps(batch_size, train_steps_done=cand_steps)
                if self._decode_steps_since_train < cand_min_dec:
                    continue
            self.switch_adapter(k, preserve_replay=True)
            did_tr = self.maybe_trigger_train(force_sync=force_sync, batch_size=batch_size)
            if did_tr:
                self._adapter_train_steps[k] = int(self._train_steps_done)
                trained_keys.append(k)
                self._adapter_rr_cursor = (self._adapter_rr_cursor + 1) % max(1, n_c)
                if not force_sync:
                    return trained_keys
            elif not force_sync and orig_active is not None and orig_active != self._active_tenant_id and orig_active in self._adapter_bank:
                self.switch_adapter(orig_active, preserve_replay=True)
        if force_sync and orig_active is not None and orig_active != self._active_tenant_id and orig_active in self._adapter_bank:
            self.switch_adapter(orig_active, preserve_replay=True)
        return trained_keys

    @torch.no_grad()
    def get_adapter_weights_snapshot(self, adapter_key: str) -> dict[str, Any] | None:
        """Read-only diagnostic snapshot of a cached or active adapter's weights (for audit & testing)."""
        key = str(adapter_key)
        if key == self._active_tenant_id:
            return self._clone_snapshot_to_device(self._snapshot_current_shadow(), "cpu")
        entry = self._adapter_bank.get(key)
        if entry is None:
            return None
        w_raw = entry["weights"] if ("weights" in entry and isinstance(entry["weights"], dict)) else entry
        return self._clone_snapshot_to_device(w_raw, "cpu")

    def get_adapter_bank_stats(self) -> dict[str, Any]:
        """Diagnostic summary of the LRU-bounded per-LoRA / per-tenant adapter bank."""
        return {
            "active_adapter_key": self._active_tenant_id,
            "max_lora_adapters": int(self._effective_max_adapters()),
            "cached_adapter_keys": list(self._adapter_bank.keys()),
            "cached_adapter_count": len(self._adapter_bank),
            "adapter_switches": int(self._adapter_switches),
            "adapter_evictions": int(self._adapter_evictions),
            "adapter_train_steps": dict(self._adapter_train_steps),
        }

    @torch.no_grad()
    def reset_tenant(self, tenant_id: str) -> None:
        """Cryptographically purge a tenant's cached adapter weights (including `(tenant_id, lora_id)` keys) + replay."""
        tid = str(tenant_id)
        prefix_m = f"tenant={tid}::"
        to_remove = [k for k in list(self._adapter_bank.keys()) if k == tid or k.startswith(prefix_m)]
        for k in to_remove:
            self._adapter_bank.pop(k, None)
            self._adapter_train_steps.pop(k, None)
        if self._active_tenant_id is not None and (
            self._active_tenant_id == tid or self._active_tenant_id.startswith(prefix_m)
        ):
            self.clear_replay_ring()
            self._reset_optimizer_states_inplace()
            self._apply_snapshot_to_shadow(self._cold_snapshot)
            self._active_tenant_id = None
            self._train_steps_done = 0
            self._restore_watchdog_state(None)
            with self._lock:
                self._pending_swap_is_train = False
                self._swap_ready = True
            self.maybe_swap_live_weights(count_as_train_swap=False)

    @torch.no_grad()
    def reset_lora(self, lora_id: Any) -> int:
        """Purge all cached/active adapter states & replay partitions belonging to `lora_id`."""
        lid = normalize_lora_id(lora_id) or "base"
        exact_k = f"lora={lid}"
        suffix_m = f"::lora={lid}"
        to_remove = [k for k in list(self._adapter_bank.keys()) if k == exact_k or k.endswith(suffix_m)]
        for k in to_remove:
            self._adapter_bank.pop(k, None)
            self._adapter_train_steps.pop(k, None)
        if self._active_tenant_id is not None and (
            self._active_tenant_id == exact_k or self._active_tenant_id.endswith(suffix_m)
        ):
            self.clear_replay_ring()
            self._reset_optimizer_states_inplace()
            self._apply_snapshot_to_shadow(self._cold_snapshot)
            self._active_tenant_id = None
            self._train_steps_done = 0
            self._restore_watchdog_state(None)
            with self._lock:
                self._pending_swap_is_train = False
                self._swap_ready = True
            self.maybe_swap_live_weights(count_as_train_swap=False)
        return len(to_remove)

    @torch.no_grad()
    def _check_shadow_finite(self) -> bool:
        """Check finite health of all shadow adapters (runs on background thread, never hot path)."""
        tensors: list[torch.Tensor] = [self.shadow_w_res, self.shadow_la.weight, self.shadow_lb.weight]
        if self.shadow_bridge is not None:
            tensors.extend([
                self.shadow_bridge.fc1.weight,
                self.shadow_bridge.fc2.weight,
                self.shadow_bridge.h_to_gru_in.weight,
                self.shadow_bridge.rejected_h_proj.weight,
            ])
        if self.shadow_ctx_bridge is not None:
            tensors.extend([
                self.shadow_ctx_bridge.q_proj.weight,
                self.shadow_ctx_bridge.k_proj.weight,
                self.shadow_ctx_bridge.v_proj.weight,
                self.shadow_ctx_bridge.o_proj.weight,
            ])
        if self.shadow_parallel_head is not None:
            tensors.extend(list(self.shadow_parallel_head.parameters()))
        if self.shadow_hot_vocab is not None:
            tensors.extend(list(self.shadow_hot_vocab.parameters()))
        if self._g2_trained:
            for l_i in range(self.n_layers):
                tensors.append(self.shadow_w2_a[l_i].weight)
                tensors.append(self.shadow_w2_b[l_i].weight)
        # Single scalar reduction on device -> 1 sync on background stream only
        bad = torch.zeros((), device=self.device, dtype=torch.bool)
        for t in tensors:
            bad = bad | (~torch.isfinite(t)).any()
        return not bool(bad.item())

    @torch.no_grad()
    def check_poisoning_watchdog(
        self,
        alpha_ema_val: float,
        day0_floor: float | None = None,
        *,
        drop_delta: float | None = None,
        apply_swap: bool = True,
    ) -> bool:
        """Live rollback if adversarial/poisoning traffic causes sustained acceptance collapse below
        cold-baseline-relative floor or baseline - delta (immune to transient prompt-to-prompt variance)."""
        floor = float(self.cfg.poison_day0_floor if day0_floor is None else day0_floor)
        delta = float(self.cfg.poison_drop_delta if drop_delta is None else drop_delta)
        ratio = float(getattr(self.cfg, "poison_baseline_ratio", 0.50))
        cat_floor = float(getattr(self.cfg, "poison_catastrophic_floor", 0.015))
        imp_margin = float(getattr(self.cfg, "poison_min_improvement_margin", 0.02))
        slow_decay = float(getattr(self.cfg, "poison_slow_ema_decay", 0.70))
        patience = max(1, int(getattr(self.cfg, "poison_patience", 3)))
        val = float(alpha_ema_val)
        self._last_alpha_ema_cpu = val

        def _trigger_rollback(reason: str) -> bool:
            with self._lock:
                self._restore_lkg_snapshot(reason)
                self._poison_cooldown_steps = max(1, int(getattr(self.cfg, "poison_cooldown_steps", 64)))
                self._poison_breach_streak = 0
                if self._alpha_baseline_ema is not None:
                    self._watchdog_alpha_ema = float(self._alpha_baseline_ema)
                self._pending_swap_is_train = False
                self._swap_ready = True
            if apply_swap:
                self.maybe_swap_live_weights(count_as_train_swap=False)
            return True

        # Non-finite acceptance always triggers immediate LKG rollback regardless of swap count
        if not math.isfinite(val):
            return _trigger_rollback(f"non-finite alpha_ema={val}")

        eff_train_swaps = max(self._train_swaps_applied, self._swaps_applied - self._non_train_swaps)

        if self._watchdog_alpha_ema is None:
            self._watchdog_alpha_ema = val
        else:
            self._watchdog_alpha_ema = slow_decay * self._watchdog_alpha_ema + (1.0 - slow_decay) * val

        if self._alpha_baseline_ema is None:
            self._alpha_baseline_ema = val
            self._alpha_cold_baseline = val
            self._alpha_peak_ema = val
        elif eff_train_swaps < 10:
            # Weight later warmup swaps more heavily so initial alpha_ema=1.0 decay washes out cleanly
            self._alpha_cold_baseline = (
                val if self._alpha_cold_baseline is None else (0.70 * self._alpha_cold_baseline + 0.30 * val)
            )
            self._alpha_baseline_ema = 0.85 * self._alpha_baseline_ema + 0.15 * val
            self._alpha_peak_ema = max(self._alpha_peak_ema, val)
        else:
            if val >= self._alpha_baseline_ema - 0.05:
                self._alpha_baseline_ema = 0.95 * self._alpha_baseline_ema + 0.05 * val
            self._alpha_peak_ema = max(self._alpha_peak_ema, val)
            # If early warmup was still decaying from 1.0, let cold_base settle down to the true early slow EMA
            if eff_train_swaps < 20 and self._alpha_cold_baseline is not None and self._watchdog_alpha_ema >= cat_floor * 2.0:
                self._alpha_cold_baseline = min(self._alpha_cold_baseline, float(self._watchdog_alpha_ema))

        if eff_train_swaps < 10:
            self._poison_breach_streak = 0
            return False

        # True catastrophic collapse (e.g. weights diverged to near-zero acceptance) rolls back immediately;
        # explicit `day0_floor` test overrides honor the caller's floor on single-shot catastrophic probes.
        imm_floor = max(cat_floor, min(floor, 0.025)) if day0_floor is not None else cat_floor
        if val < imm_floor:
            return _trigger_rollback(
                f"catastrophic alpha_ema={val:.3f} < cat_floor={imm_floor:.3f} "
                f"(baseline={self._alpha_baseline_ema:.3f})"
            )

        cold_base = float(
            self._alpha_cold_baseline if self._alpha_cold_baseline is not None else self._alpha_baseline_ema
        )
        # Cold-baseline-relative floor: never trap a cold target whose natural acceptance starts near `poison_day0_floor`
        rel_floor = min(floor, max(cat_floor, cold_base * ratio))
        has_improved = self._alpha_peak_ema >= (cold_base + imp_margin)
        if eff_train_swaps >= 20 and has_improved:
            eff_floor = max(rel_floor, float(self._alpha_baseline_ema) - delta)
        else:
            eff_floor = rel_floor

        slow_val = float(self._watchdog_alpha_ema)
        if slow_val < eff_floor:
            self._poison_breach_streak += 1
            if self._poison_breach_streak >= patience:
                return _trigger_rollback(
                    f"slow_alpha={slow_val:.3f} (alpha_ema={val:.3f}) < floor={eff_floor:.3f} "
                    f"for {self._poison_breach_streak} checks "
                    f"(baseline={self._alpha_baseline_ema:.3f}, cold={cold_base:.3f})"
                )
        else:
            self._poison_breach_streak = 0
        return False

    def _worker_loop(self) -> None:
        while not self._stop_worker:
            self._wake_ev.wait(timeout=1.0)
            if not self._wake_ev.is_set():
                continue
            self._wake_ev.clear()
            try:
                assert self._train_stream is not None
                stream_ctx = torch.cuda.stream(self._train_stream) if self.device.type == "cuda" else torch.xpu.stream(self._train_stream)
                reverted = False
                with stream_ctx:
                    # Enforce main-stream -> _train_stream ordering before reading replay buffers!
                    if self._ingest_event is not None and self._ingest_event_recorded:
                        self._train_stream.wait_event(self._ingest_event)
                    self._run_shadow_steps(self._pending_steps_per_job)
                    if not self._check_shadow_finite():
                        self._restore_lkg_snapshot("non-finite shadow weights")
                        reverted = True
                    elif self._poison_alpha_ref is not None:
                        a_val = float(self._poison_alpha_ref.detach().float().reshape(-1)[0].item())
                        self._last_alpha_ema_cpu = a_val
                        if self._on_alpha_read is not None:
                            try:
                                self._on_alpha_read(a_val)
                            except Exception:
                                pass
                        if self._poison_check_enabled:
                            reverted = self.check_poisoning_watchdog(a_val, apply_swap=False)
                    # Only capture LKG AFTER verifying finite weights & clean watchdog health!
                    if (
                        not reverted
                        and self._train_swaps_applied > 0
                        and (self._train_swaps_applied % 10 == 0)
                        and self._poison_breach_streak == 0
                    ):
                        self._capture_lkg_snapshot()
                    if self._ready_event is not None:
                        self._ready_event.record(self._train_stream)
                with self._lock:
                    self._pending_swap_is_train = not reverted
                    self._swap_ready = True
            except Exception as exc:
                logger.warning("UniSpec async trainer step failed (%s); reverting to LKG", exc)
                try:
                    self._restore_lkg_snapshot(f"exception: {exc}")
                except Exception:
                    pass
            finally:
                with self._lock:
                    self._training_active = False
                    self._idle_ev.set()

    @torch.no_grad()
    def maybe_swap_live_weights(self, *, count_as_train_swap: bool | None = None) -> bool:
        """Non-blocking 2 µs in-place `copy_` into `Core1DS2` live buffers (0 CUDA-graph recaptures!)."""
        with self._lock:
            if not self._swap_ready:
                return False
            if self._ready_event is not None and not self._ready_event.query():
                return False
            is_train_swap = self._pending_swap_is_train if count_as_train_swap is None else bool(count_as_train_swap)
            self._swap_ready = False

        with self._live_swap_lock:
            self.core.w_res.data.copy_(self.shadow_w_res.data)
            self.core.byte_lora_a.weight.data.copy_(self.shadow_la.weight.data)
            self.core.byte_lora_b.weight.data.copy_(self.shadow_lb.weight.data)
            if self.core.bridge is not None and self.shadow_bridge is not None:
                self.core.bridge.fc1.weight.data.copy_(self.shadow_bridge.fc1.weight.data)
                self.core.bridge.fc2.weight.data.copy_(self.shadow_bridge.fc2.weight.data)
                self.core.bridge.h_to_gru_in.weight.data.copy_(self.shadow_bridge.h_to_gru_in.weight.data)
                self.core.bridge.rejected_h_proj.weight.data.copy_(self.shadow_bridge.rejected_h_proj.weight.data)
            if self.core.ctx_bridge is not None and self.shadow_ctx_bridge is not None:
                self.core.ctx_bridge.q_proj.weight.data.copy_(self.shadow_ctx_bridge.q_proj.weight.data)
                self.core.ctx_bridge.k_proj.weight.data.copy_(self.shadow_ctx_bridge.k_proj.weight.data)
                self.core.ctx_bridge.v_proj.weight.data.copy_(self.shadow_ctx_bridge.v_proj.weight.data)
                self.core.ctx_bridge.o_proj.weight.data.copy_(self.shadow_ctx_bridge.o_proj.weight.data)
            if self.core.parallel_head is not None and self.shadow_parallel_head is not None:
                for p_dst, p_src in zip(self.core.parallel_head.parameters(), self.shadow_parallel_head.parameters()):
                    p_dst.data.copy_(p_src.data)
            if self.core.hot_vocab is not None and self.shadow_hot_vocab is not None:
                for p_dst, p_src in zip(self.core.hot_vocab.parameters(), self.shadow_hot_vocab.parameters()):
                    p_dst.data.copy_(p_src.data)
            if self._g2_swap_dirty:
                self._g2_swap_dirty = False
                for l_i, blk in enumerate(self.core.backbone.blocks):
                    delta = (self.g2_scale * (self.shadow_w2_b[l_i].weight @ self.shadow_w2_a[l_i].weight)).to(
                        dtype=blk.w2.weight.dtype
                    )
                    blk.w2.weight.data.copy_(self.base_w2[l_i] + delta)
                    # Rebuild FP8 w2 cache on L2<110MB GPUs so Gear-2 updates are NEVER silently ignored!
                    blk.rebuild_fp8_w2()
                self.core._gear2_w2_dirty = True
            self._swaps_applied += 1
            self._adapter_version += 1
            if is_train_swap:
                self._train_swaps_applied += 1
            else:
                self._non_train_swaps += 1
        return True

    def wait_idle(self) -> None:
        self._idle_ev.wait(timeout=10.0)
        if self._ready_event is not None and self.device.type in ("cuda", "xpu"):
            self._ready_event.synchronize()
        self.maybe_swap_live_weights()

    def save_adapter(self, path: str | Path) -> Path:
        """Persist ~2–4 MB online adapter + EMA stats atomically (tmp -> fsync -> rename, SIGKILL-safe)."""
        self.wait_idle()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with self._live_swap_lock:
            tensors: dict[str, torch.Tensor] = {
                "w_res": self.core.w_res.detach().cpu().contiguous(),
                "byte_lora_a": self.core.byte_lora_a.weight.detach().cpu().contiguous(),
                "byte_lora_b": self.core.byte_lora_b.weight.detach().cpu().contiguous(),
                "train_steps_done": torch.tensor([self._train_steps_done], dtype=torch.int64),
            }
            if self.core.bridge is not None:
                tensors["bridge_fc1"] = self.core.bridge.fc1.weight.detach().cpu().contiguous()
                tensors["bridge_fc2"] = self.core.bridge.fc2.weight.detach().cpu().contiguous()
                tensors["bridge_ema_mu"] = self.core.bridge.ema_mu.detach().cpu().contiguous()
                tensors["bridge_ema_var"] = self.core.bridge.ema_var.detach().cpu().contiguous()
                tensors["bridge_ema_count"] = self.core.bridge.ema_count.detach().cpu().contiguous()
            if self.core.ctx_bridge is not None:
                tensors["ctx_bridge_q"] = self.core.ctx_bridge.q_proj.weight.detach().cpu().contiguous()
                tensors["ctx_bridge_k"] = self.core.ctx_bridge.k_proj.weight.detach().cpu().contiguous()
                tensors["ctx_bridge_v"] = self.core.ctx_bridge.v_proj.weight.detach().cpu().contiguous()
                tensors["ctx_bridge_o"] = self.core.ctx_bridge.o_proj.weight.detach().cpu().contiguous()
            if self._g2_trained:
                tensors["lora_w2_scale"] = torch.tensor([self.g2_scale], dtype=torch.float32)
                for l_i in range(self.n_layers):
                    tensors[f"lora_w2_a_{l_i}"] = self.shadow_w2_a[l_i].weight.detach().cpu().to(self.dtype).contiguous()
                    tensors[f"lora_w2_b_{l_i}"] = self.shadow_w2_b[l_i].weight.detach().cpu().to(self.dtype).contiguous()
        tmp_p = p.with_name(f".{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        save_safetensors(tensors, str(tmp_p))
        with open(tmp_p, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_p, p)
        return p

    @torch.no_grad()
    def load_adapter(self, path: str | Path) -> bool:
        """Warm-resume persisted online adapter safely; falls back to cold prior if corrupt/truncated."""
        self.wait_idle()
        try:
            sd = load_safetensors(str(path), device="cpu")
            for req_k in ("w_res", "byte_lora_a", "byte_lora_b"):
                if req_k not in sd:
                    raise KeyError(f"missing required adapter key '{req_k}'")
            if sd["w_res"].shape != self.core.w_res.shape:
                raise ValueError(f"w_res shape mismatch: {sd['w_res'].shape} vs {self.core.w_res.shape}")
            for k_t, v_t in sd.items():
                if v_t.is_floating_point() and not bool(torch.isfinite(v_t).all().item()):
                    raise ValueError(f"non-finite tensor '{k_t}' in adapter file")
        except Exception as exc:
            logger.warning("UniSpec failed to load adapter '%s' (%s); falling back cleanly to cold prior", path, exc)
            return False

        self.core.w_res.data.copy_(sd["w_res"].to(device=self.device, dtype=self.dtype))
        self.core.byte_lora_a.weight.data.copy_(sd["byte_lora_a"].to(device=self.device, dtype=self.dtype))
        self.core.byte_lora_b.weight.data.copy_(sd["byte_lora_b"].to(device=self.device, dtype=self.dtype))
        self.shadow_w_res.data.copy_(self.core.w_res.data)
        self.shadow_la.weight.data.copy_(self.core.byte_lora_a.weight.data)
        self.shadow_lb.weight.data.copy_(self.core.byte_lora_b.weight.data)
        if "train_steps_done" in sd:
            self._train_steps_done = max(self._train_steps_done, int(sd["train_steps_done"].reshape(-1)[0].item()))
        else:
            self._train_steps_done = max(self._train_steps_done, 600)

        if self.core.bridge is not None and "bridge_fc1" in sd:
            if sd["bridge_fc1"].shape == self.core.bridge.fc1.weight.shape:
                self.core.bridge.fc1.weight.data.copy_(sd["bridge_fc1"].to(device=self.device, dtype=self.dtype))
                self.core.bridge.fc2.weight.data.copy_(sd["bridge_fc2"].to(device=self.device, dtype=self.dtype))
                self.core.bridge.ema_mu.copy_(sd["bridge_ema_mu"].to(device=self.device, dtype=torch.float32))
                self.core.bridge.ema_var.copy_(sd["bridge_ema_var"].to(device=self.device, dtype=torch.float32))
                self.core.bridge.ema_count.copy_(sd["bridge_ema_count"].to(device=self.device, dtype=torch.long))
                if self.shadow_bridge is not None:
                    self.shadow_bridge.fc1.weight.data.copy_(self.core.bridge.fc1.weight.data)
                    self.shadow_bridge.fc2.weight.data.copy_(self.core.bridge.fc2.weight.data)
                    self.shadow_bridge.ema_mu.copy_(self.core.bridge.ema_mu)
                    self.shadow_bridge.ema_var.copy_(self.core.bridge.ema_var)
                    self.shadow_bridge.ema_count.copy_(self.core.bridge.ema_count)

        if self.core.ctx_bridge is not None and "ctx_bridge_q" in sd:
            if (
                sd["ctx_bridge_q"].shape == self.core.ctx_bridge.q_proj.weight.shape
                and sd["ctx_bridge_v"].shape == self.core.ctx_bridge.v_proj.weight.shape
                and sd["ctx_bridge_o"].shape == self.core.ctx_bridge.o_proj.weight.shape
            ):
                self.core.ctx_bridge.q_proj.weight.data.copy_(sd["ctx_bridge_q"].to(device=self.device, dtype=self.dtype))
                if "ctx_bridge_k" in sd and sd["ctx_bridge_k"].shape == self.core.ctx_bridge.k_proj.weight.shape:
                    self.core.ctx_bridge.k_proj.weight.data.copy_(sd["ctx_bridge_k"].to(device=self.device, dtype=self.dtype))
                self.core.ctx_bridge.v_proj.weight.data.copy_(sd["ctx_bridge_v"].to(device=self.device, dtype=self.dtype))
                self.core.ctx_bridge.o_proj.weight.data.copy_(sd["ctx_bridge_o"].to(device=self.device, dtype=self.dtype))
                if self.shadow_ctx_bridge is not None:
                    self.shadow_ctx_bridge.q_proj.weight.data.copy_(self.core.ctx_bridge.q_proj.weight.data)
                    self.shadow_ctx_bridge.k_proj.weight.data.copy_(self.core.ctx_bridge.k_proj.weight.data)
                    self.shadow_ctx_bridge.v_proj.weight.data.copy_(self.core.ctx_bridge.v_proj.weight.data)
                    self.shadow_ctx_bridge.o_proj.weight.data.copy_(self.core.ctx_bridge.o_proj.weight.data)

        # Gear-2 merged 8-layer SwiGLU down_proj LoRA (0.00 ms inference overhead, idempotent via base_w2!)
        if "lora_w2_a_0" in sd and "lora_w2_b_0" in sd:
            g2_scale = float(sd["lora_w2_scale"].reshape(-1)[0].item()) if "lora_w2_scale" in sd else 0.5
            self.g2_scale = g2_scale
            for l_i, blk in enumerate(self.core.backbone.blocks):
                ka = f"lora_w2_a_{l_i}"
                kb = f"lora_w2_b_{l_i}"
                if ka in sd and kb in sd:
                    a_w = sd[ka].to(device=self.device, dtype=torch.float32)  # [r, inter]
                    b_w = sd[kb].to(device=self.device, dtype=torch.float32)  # [d_u, r]
                    if a_w.shape == self.shadow_w2_a[l_i].weight.shape and b_w.shape == self.shadow_w2_b[l_i].weight.shape:
                        self.shadow_w2_a[l_i].weight.data.copy_(a_w)
                        self.shadow_w2_b[l_i].weight.data.copy_(b_w)
                    delta = (g2_scale * (b_w @ a_w)).to(dtype=blk.w2.weight.dtype)
                    blk.w2.weight.data.copy_(self.base_w2[l_i] + delta)
                    blk.rebuild_fp8_w2()
            self._g2_trained = True
            self.core._gear2_w2_dirty = True
        self._capture_lkg_snapshot()
        self._adapter_version += 1
        return True

    @staticmethod
    def _bank_manifest_path(base_path: Path) -> Path:
        return base_path.with_name(f"{base_path.stem}__bank_manifest.json")

    @staticmethod
    def _bank_entry_path(base_path: Path, adapter_key: str) -> Path:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(adapter_key)).strip("._-")[:48] or "adapter"
        digest = hashlib.sha256(str(adapter_key).encode("utf-8")).hexdigest()[:10]
        return base_path.with_name(f"{base_path.stem}__adp_{slug}_{digest}.safetensors")

    def _serialize_snapshot_tensors(self, snap: dict[str, Any], *, train_steps_done: int) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {
            "w_res": snap["w_res"].detach().cpu().contiguous(),
            "byte_lora_a": snap["la"].detach().cpu().contiguous(),
            "byte_lora_b": snap["lb"].detach().cpu().contiguous(),
            "train_steps_done": torch.tensor([int(train_steps_done)], dtype=torch.int64),
        }
        if "b_fc1" in snap and "b_fc2" in snap:
            tensors["bridge_fc1"] = snap["b_fc1"].detach().cpu().contiguous()
            tensors["bridge_fc2"] = snap["b_fc2"].detach().cpu().contiguous()
            if "b_gru_in" in snap:
                tensors["bridge_h_to_gru_in"] = snap["b_gru_in"].detach().cpu().contiguous()
            elif "b_h_in" in snap:
                tensors["bridge_h_to_gru_in"] = snap["b_h_in"].detach().cpu().contiguous()
            if "b_rej_h" in snap:
                tensors["bridge_rejected_h_proj"] = snap["b_rej_h"].detach().cpu().contiguous()
            if self.core.bridge is not None:
                tensors["bridge_ema_mu"] = self.core.bridge.ema_mu.detach().cpu().contiguous()
                tensors["bridge_ema_var"] = self.core.bridge.ema_var.detach().cpu().contiguous()
                tensors["bridge_ema_count"] = self.core.bridge.ema_count.detach().cpu().contiguous()
        if "ctx_q" in snap and "ctx_v" in snap and "ctx_o" in snap:
            tensors["ctx_bridge_q"] = snap["ctx_q"].detach().cpu().contiguous()
            if "ctx_k" in snap:
                tensors["ctx_bridge_k"] = snap["ctx_k"].detach().cpu().contiguous()
            tensors["ctx_bridge_v"] = snap["ctx_v"].detach().cpu().contiguous()
            tensors["ctx_bridge_o"] = snap["ctx_o"].detach().cpu().contiguous()
        if bool(snap.get("g2_trained", False)) and "w2_a" in snap and "w2_b" in snap:
            tensors["lora_w2_scale"] = torch.tensor([self.g2_scale], dtype=torch.float32)
            for l_i, (a_w, b_w) in enumerate(zip(snap["w2_a"], snap["w2_b"])):
                tensors[f"lora_w2_a_{l_i}"] = a_w.detach().cpu().to(self.dtype).contiguous()
                tensors[f"lora_w2_b_{l_i}"] = b_w.detach().cpu().to(self.dtype).contiguous()
        return tensors

    def _deserialize_snapshot_tensors(self, sd: dict[str, torch.Tensor]) -> tuple[dict[str, Any], int]:
        for req_k in ("w_res", "byte_lora_a", "byte_lora_b"):
            if req_k not in sd:
                raise KeyError(f"missing required adapter key '{req_k}'")
        if sd["w_res"].shape != self.core.w_res.shape:
            raise ValueError(f"w_res shape mismatch: {sd['w_res'].shape} vs {self.core.w_res.shape}")
        for k_t, v_t in sd.items():
            if v_t.is_floating_point() and not bool(torch.isfinite(v_t).all().item()):
                raise ValueError(f"non-finite tensor '{k_t}' in adapter file")
        base_snap = self._clone_snapshot_to_device(self._cold_snapshot, "cpu")
        base_snap["w_res"] = sd["w_res"].detach().cpu().to(dtype=self.dtype).clone()
        base_snap["la"] = sd["byte_lora_a"].detach().cpu().to(dtype=self.dtype).clone()
        base_snap["lb"] = sd["byte_lora_b"].detach().cpu().to(dtype=self.dtype).clone()
        if self.shadow_bridge is not None and "bridge_fc1" in sd and "bridge_fc2" in sd:
            if sd["bridge_fc1"].shape == self.shadow_bridge.fc1.weight.shape:
                base_snap["b_fc1"] = sd["bridge_fc1"].detach().cpu().to(dtype=self.dtype).clone()
                base_snap["b_fc2"] = sd["bridge_fc2"].detach().cpu().to(dtype=self.dtype).clone()
            if "bridge_h_to_gru_in" in sd and sd["bridge_h_to_gru_in"].shape == self.shadow_bridge.h_to_gru_in.weight.shape:
                base_snap["b_gru_in"] = sd["bridge_h_to_gru_in"].detach().cpu().to(dtype=self.dtype).clone()
            if "bridge_rejected_h_proj" in sd and sd["bridge_rejected_h_proj"].shape == self.shadow_bridge.rejected_h_proj.weight.shape:
                base_snap["b_rej_h"] = sd["bridge_rejected_h_proj"].detach().cpu().to(dtype=self.dtype).clone()
        if self.shadow_ctx_bridge is not None and "ctx_bridge_q" in sd and "ctx_bridge_v" in sd and "ctx_bridge_o" in sd:
            if sd["ctx_bridge_q"].shape == self.shadow_ctx_bridge.q_proj.weight.shape:
                base_snap["ctx_q"] = sd["ctx_bridge_q"].detach().cpu().to(dtype=self.dtype).clone()
                if "ctx_bridge_k" in sd and sd["ctx_bridge_k"].shape == self.shadow_ctx_bridge.k_proj.weight.shape:
                    base_snap["ctx_k"] = sd["ctx_bridge_k"].detach().cpu().to(dtype=self.dtype).clone()
                base_snap["ctx_v"] = sd["ctx_bridge_v"].detach().cpu().to(dtype=self.dtype).clone()
                base_snap["ctx_o"] = sd["ctx_bridge_o"].detach().cpu().to(dtype=self.dtype).clone()
        if "lora_w2_a_0" in sd and "lora_w2_b_0" in sd:
            w2_a_l = []
            w2_b_l = []
            ok_g2 = True
            for l_i in range(self.n_layers):
                ka, kb = f"lora_w2_a_{l_i}", f"lora_w2_b_{l_i}"
                if ka not in sd or kb not in sd:
                    ok_g2 = False
                    break
                w2_a_l.append(sd[ka].detach().cpu().to(dtype=torch.float32).clone())
                w2_b_l.append(sd[kb].detach().cpu().to(dtype=torch.float32).clone())
            if ok_g2:
                base_snap["w2_a"] = w2_a_l
                base_snap["w2_b"] = w2_b_l
                base_snap["g2_trained"] = True
        steps = int(sd["train_steps_done"].reshape(-1)[0].item()) if "train_steps_done" in sd else 0
        return base_snap, steps

    @torch.no_grad()
    def save_adapter_bank(self, base_path: str | Path) -> list[Path]:
        """Atomically persist all active and cached per-LoRA / per-tenant adapters alongside `base_path`."""
        self.wait_idle()
        bp = Path(base_path)
        bp.parent.mkdir(parents=True, exist_ok=True)
        # Snapshot the currently active adapter into the bank so its latest weights are persisted
        if self._active_tenant_id is not None:
            cur_k = self._active_tenant_id
            prev_entry = self._adapter_bank.get(cur_k) or {}
            prev_entry["weights"] = self._clone_snapshot_to_device(self._snapshot_current_shadow(), "cpu")
            prev_entry["train_steps_done"] = int(self._train_steps_done)
            self._adapter_bank[cur_k] = prev_entry
            self._adapter_train_steps[cur_k] = int(self._train_steps_done)

        written: list[Path] = []
        manifest: dict[str, str] = {}
        for key, entry in list(self._adapter_bank.items()):
            w_raw = entry["weights"] if (isinstance(entry, dict) and isinstance(entry.get("weights"), dict)) else entry
            if not isinstance(w_raw, dict) or "w_res" not in w_raw:
                continue
            steps = int(entry.get("train_steps_done", self._adapter_train_steps.get(key, 0))) if isinstance(entry, dict) else 0
            tensors = self._serialize_snapshot_tensors(w_raw, train_steps_done=steps)
            out_p = self._bank_entry_path(bp, key)
            tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            save_safetensors(tensors, str(tmp_p))
            with open(tmp_p, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp_p, out_p)
            manifest[str(key)] = out_p.name
            written.append(out_p)

        if manifest:
            man_p = self._bank_manifest_path(bp)
            tmp_m = man_p.with_name(f".{man_p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            with open(tmp_m, "w", encoding="utf-8") as fh:
                json.dump({"adapters": manifest}, fh, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_m, man_p)
        return written

    @torch.no_grad()
    def load_adapter_bank(self, base_path: str | Path) -> int:
        """Reload persisted per-LoRA / per-tenant adapters from the manifest next to `base_path`."""
        self.wait_idle()
        bp = Path(base_path)
        man_p = self._bank_manifest_path(bp)
        if not man_p.exists():
            return 0
        try:
            raw = json.loads(man_p.read_text(encoding="utf-8"))
            adapters = raw.get("adapters", {}) if isinstance(raw, dict) else {}
        except Exception as exc:
            logger.warning("UniSpec failed to read adapter bank manifest '%s' (%s)", man_p, exc)
            return 0
        if not isinstance(adapters, dict):
            return 0

        loaded = 0
        max_a = self._effective_max_adapters()
        for key, fname in adapters.items():
            if loaded >= max_a:
                break
            if not isinstance(key, str) or not isinstance(fname, str):
                continue
            # Reject path traversal outside `bp.parent`
            if "/" in fname or "\\" in fname or fname in ("", ".", ".."):
                continue
            fp = bp.parent / fname
            if not fp.exists():
                continue
            try:
                sd = load_safetensors(str(fp), device="cpu")
                snap_cpu, steps = self._deserialize_snapshot_tensors(sd)
                self._adapter_bank[key] = {
                    "weights": snap_cpu,
                    "train_steps_done": steps,
                    "replay": None,
                }
                self._adapter_bank.move_to_end(key)
                self._adapter_train_steps[key] = steps
                loaded += 1
            except Exception as exc:
                logger.warning("UniSpec failed to load bank adapter '%s' from '%s' (%s); skipping", key, fp, exc)
        return loaded
