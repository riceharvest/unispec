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
import copy
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .core_1d_s2 import Core1DS2, OpaqueContextBridge, OpaqueFeatureBridge

logger = logging.getLogger(__name__)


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
        self.hidden_dim = int(core.bridge.target_dim) if core.bridge is not None else 0

        # Pre-allocated GPU replay ring (zero dynamic allocation, zero host sync on ingest!)
        self.buf_z = torch.zeros((self.total_cap, self.K, self.d_u), device=self.device, dtype=self.dtype)
        self.buf_h = (
            torch.zeros((self.total_cap, self.hidden_dim), device=self.device, dtype=torch.float32)
            if self.hidden_dim > 0
            else None
        )
        self.buf_toks = torch.full((self.total_cap, self.K), -1, device=self.device, dtype=torch.int32)
        self.buf_topk_ids = torch.zeros((self.total_cap, self.K, self.k_soft), device=self.device, dtype=torch.int32)
        self.buf_topk_lp = torch.full((self.total_cap, self.K, self.k_soft), -20.0, device=self.device, dtype=torch.bfloat16)
        self.buf_has_topk = torch.zeros((self.total_cap,), device=self.device, dtype=torch.bool)
        self.buf_has_h = torch.zeros((self.total_cap,), device=self.device, dtype=torch.bool)
        self.gear2_ctx_len = int(self.cfg.gear2_ctx_len)
        self.buf_ctx_toks = torch.full(
            (self.total_cap, self.gear2_ctx_len), -1, device=self.device, dtype=torch.int32
        )
        self._any_ctx_cpu: bool = False
        # W_h = 32 OpaqueContextBridge replay ring (1024 recent snapshots = 16 MB, generation-tagged)
        self.ctx_window: int = int(core.ctx_bridge.window) if core.ctx_bridge is not None else 32
        self.ctx_dim: int = int(core.ctx_bridge.ctx_dim) if core.ctx_bridge is not None else 256
        self.ctx_replay_cap: int = 1024
        self.buf_ctx_ring: torch.Tensor | None = (
            torch.zeros((self.ctx_replay_cap, self.ctx_window, self.ctx_dim), device=self.device, dtype=self.dtype)
            if core.ctx_bridge is not None
            else None
        )
        self.buf_ctx_len: torch.Tensor | None = (
            torch.zeros((self.ctx_replay_cap,), device=self.device, dtype=torch.int32)
            if core.ctx_bridge is not None
            else None
        )
        self.buf_ctx_gen: torch.Tensor | None = (
            torch.full((self.ctx_replay_cap,), -1, device=self.device, dtype=torch.long)
            if core.ctx_bridge is not None
            else None
        )
        # Pre-allocated 4096-entry burst-hash ring for zero-sync GPU replay deduplication
        self._dedup_cap: int = max(64, int(self.cfg.burst_dedup_cap))
        self._dedup_mask: int = self._dedup_cap - 1
        self._dedup_table = torch.full((self._dedup_cap,), -1, device=self.device, dtype=torch.int64)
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
        self._swaps_applied: int = 0

        # Shadow copies of online adapters for double-buffered background training
        self.shadow_w_res = nn.Parameter(core.w_res.detach().clone())
        self.shadow_la = copy.deepcopy(core.byte_lora_a).to(self.device)
        self.shadow_lb = copy.deepcopy(core.byte_lora_b).to(self.device)
        self.shadow_bridge: OpaqueFeatureBridge | None = (
            copy.deepcopy(core.bridge).to(self.device) if core.bridge is not None else None
        )
        self.shadow_ctx_bridge: OpaqueContextBridge | None = (
            copy.deepcopy(core.ctx_bridge).to(self.device) if core.ctx_bridge is not None else None
        )
        self._shadow_params: list[nn.Parameter] = [self.shadow_w_res, self.shadow_la.weight, self.shadow_lb.weight]
        if self.shadow_bridge is not None:
            self._shadow_params.extend(list(self.shadow_bridge.parameters()))
        if self.shadow_ctx_bridge is not None:
            self._shadow_params.extend(list(self.shadow_ctx_bridge.parameters()))
        self.opt = torch.optim.AdamW(
            self._shadow_params,
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
            fused=(self.device.type == "cuda"),
        )
        self._eye = torch.eye(self.d_u, device=self.device, dtype=self.dtype)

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
        self._training_active: bool = False
        self._swap_ready: bool = False
        if self.device.type == "cuda":
            self._train_stream: Any = torch.cuda.Stream(device=self.device)
            self._ready_event: Any = torch.cuda.Event()
        elif self.device.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            self._train_stream = torch.xpu.Stream(device=self.device)
            self._ready_event = torch.xpu.Event()
        else:
            self._train_stream = None
            self._ready_event = None
        self._wake_ev = threading.Event()
        self._idle_ev = threading.Event()
        self._idle_ev.set()
        self._stop_worker: bool = False
        self._worker: threading.Thread | None = None
        atexit.register(self.stop)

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
    ) -> None:
        """100% zero-sync GPU ingestion into `1536 FIFO + 512 Reservoir` replay buffers."""
        B = int(z_steps.shape[0])
        if B == 0:
            return
        K_in = min(int(z_steps.shape[1]), self.K)
        dev = self.device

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
            is_new = self._dedup_table[h_slot] != h
            self._dedup_table[h_slot] = h
            n_new = is_new.to(torch.int64).sum()
            self._unique_bursts_gpu.add_(n_new)
            new_offs = (is_new.to(torch.long).cumsum(0) - 1).clamp_min(0)
            fifo_idx = (self._fifo_ptr + new_offs) % self.cfg.fifo_cap
            self._fifo_ptr.add_(n_new.to(torch.long))
        else:
            offs = torch.arange(B, device=dev, dtype=torch.long)
            is_new = torch.ones((B,), device=dev, dtype=torch.bool)
            self._unique_bursts_gpu.add_(B)
            fifo_idx = (self._fifo_ptr + offs) % self.cfg.fifo_cap
            self._fifo_ptr.add_(B)

        # Masked write into FIFO ring so duplicate bursts never overwrite unique replay slots
        m2 = is_new.view(B, 1)
        m3 = is_new.view(B, 1, 1)
        self.buf_z[fifo_idx, :K_in] = torch.where(
            m3, z_steps[:, :K_in].to(device=dev, dtype=self.dtype), self.buf_z[fifo_idx, :K_in]
        )
        new_toks = torch.full((B, self.K), -1, device=dev, dtype=torch.int32)
        new_toks[:, :K_in] = target_toks[:, :K_in].to(device=dev, dtype=torch.int32)
        self.buf_toks[fifo_idx] = torch.where(m2, new_toks, self.buf_toks[fifo_idx])

        if self.buf_h is not None and h_raw is not None:
            self.buf_h[fifo_idx] = torch.where(
                m2, h_raw.to(device=dev, dtype=torch.float32), self.buf_h[fifo_idx]
            )
            self.buf_has_h[fifo_idx] = torch.where(is_new, torch.ones_like(is_new), self.buf_has_h[fifo_idx])
        else:
            self.buf_has_h[fifo_idx] = torch.where(is_new, torch.zeros_like(is_new), self.buf_has_h[fifo_idx])

        if topk_ids is not None and topk_lp is not None:
            ks = min(int(topk_ids.shape[-1]), self.k_soft)
            self.buf_topk_ids[fifo_idx, :K_in, :ks] = topk_ids[:, :K_in, :ks].to(device=dev, dtype=torch.int32)
            self.buf_topk_lp[fifo_idx, :K_in, :ks] = topk_lp[:, :K_in, :ks].to(device=dev, dtype=torch.bfloat16)
            self.buf_has_topk.index_copy_(0, fifo_idx, topk_ids[:, 0, 0].to(device=dev) >= 0)
            self._any_topk_cpu = True
        else:
            self.buf_has_topk.index_fill_(0, fifo_idx, False)

        if ctx_toks is not None and ctx_toks.numel() > 0:
            lc = min(int(ctx_toks.shape[1]), self.gear2_ctx_len)
            if lc == self.gear2_ctx_len:
                self.buf_ctx_toks.index_copy_(0, fifo_idx, ctx_toks[:, -lc:].to(device=dev, dtype=torch.int32))
            else:
                new_ctx = torch.full((B, self.gear2_ctx_len), -1, device=dev, dtype=torch.int32)
                new_ctx[:, -lc:] = ctx_toks[:, -lc:].to(device=dev, dtype=torch.int32)
                self.buf_ctx_toks.index_copy_(0, fifo_idx, new_ctx)
            self._any_ctx_cpu = True
        else:
            self.buf_ctx_toks.index_fill_(0, fifo_idx, -1)

        if (
            self.buf_ctx_ring is not None
            and self.buf_ctx_len is not None
            and self.buf_ctx_gen is not None
            and ctx_ring is not None
            and ctx_len is not None
        ):
            c_idx = fifo_idx & (self.ctx_replay_cap - 1)
            self.buf_ctx_ring[c_idx] = ctx_ring[:, : self.ctx_window, : self.ctx_dim].to(device=dev, dtype=self.dtype)
            self.buf_ctx_len[c_idx] = ctx_len.to(device=dev, dtype=torch.int32)
            self.buf_ctx_gen[c_idx] = fifo_idx

        # Every 4th ingest batch, also copy row 0 into the 512-slot long-term reservoir
        if self.cfg.reservoir_cap > 0 and (self._total_ingested_cpu % 4 == 0):
            res_idx = self.cfg.fifo_cap + (self._res_ptr % self.cfg.reservoir_cap)
            self._res_ptr.add_(1)
            src = fifo_idx[0:1]
            self.buf_z[res_idx] = self.buf_z[src]
            self.buf_toks[res_idx] = self.buf_toks[src]
            self.buf_ctx_toks[res_idx] = self.buf_ctx_toks[src]
            if self.buf_h is not None:
                self.buf_h[res_idx] = self.buf_h[src]
            self.buf_has_h[res_idx] = self.buf_has_h[src]
            self.buf_topk_ids[res_idx] = self.buf_topk_ids[src]
            self.buf_topk_lp[res_idx] = self.buf_topk_lp[src]
            self.buf_has_topk[res_idx] = self.buf_has_topk[src]

        self._total_ingested_cpu += B
        self._ingests_since_train += B
        self._decode_steps_since_train += 1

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
                    h_b = torch.nan_to_num(self.buf_h[idx], nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e3, 1e3)
                    bd = self.shadow_bridge(h_b)
                    if bd is not None:
                        b_deltas = bd * has_h.view(B, 1, 1).to(dtype=bd.dtype)

                z_eff_all = z_b
                if b_deltas is not None:
                    k_lim = min(self.K, b_deltas.shape[1])
                    z_eff_all = z_b.clone()
                    z_eff_all[:, :k_lim, :] = z_b[:, :k_lim, :] + b_deltas[:, :k_lim, :]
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
                        (self.shadow_bridge.ema_count >= self.shadow_bridge.ema_warmup).to(dtype=z_eff_all.dtype)
                        if self.shadow_bridge is not None
                        else None
                    )
                    # Broadcast W_h=32 context ring across K horizons
                    c_ring_k = c_ring.unsqueeze(1).expand(B, self.K, self.ctx_window, self.ctx_dim)
                    c_len_k = c_len.unsqueeze(1).expand(B, self.K)
                    ctx_delta = self.shadow_ctx_bridge(z_eff_all, c_ring_k, c_len_k, gate=ctx_gate)
                    z_eff_all = z_eff_all + ctx_delta
                z_eff_all = z_eff_all @ readout_m  # [B, K, d_u]

                # Pure-GPU masked loss (zero host-device syncs; masks phantom padded vocab IDs > V_max!)
                valid_mask = ((toks_b >= 0) & (toks_b <= V_max)).to(torch.float32)  # [B, K]
                flat_z = z_eff_all.reshape(B * self.K, self.d_u)
                flat_w = valid_mask.reshape(-1)

                clamped_hard = toks_b.reshape(-1).long().clamp(0, V_max)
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
                    tk_ids = self.buf_topk_ids[idx, :, :kk_s]  # [B, K, kk_s]
                    tk_lp = self.buf_topk_lp[idx, :, :kk_s]    # [B, K, kk_s]
                    flat_ids = tk_ids.reshape(B * self.K, kk_s)
                    flat_probs = F.softmax(tk_lp.reshape(B * self.K, kk_s).float(), dim=-1)
                    row_w = (valid_mask * has_tk.unsqueeze(1).to(torch.float32)).reshape(-1, 1)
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

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._shadow_params, 1.0)
                self.opt.step()
                self._train_steps_done += 1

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
            readout_m = self._eye + self.shadow_w_res.detach()
            b_deltas = None
            if self.shadow_bridge is not None and self.buf_h is not None:
                bd = self.shadow_bridge(self.buf_h[idx])
                if bd is not None:
                    b_deltas = (bd * has_h.view(B2, 1, 1).to(dtype=bd.dtype)).detach()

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

    def maybe_trigger_train(self, *, force_sync: bool = False, batch_size: int = 1) -> bool:
        """Launch async shadow training when enough new samples arrived (never blocks hot path)."""
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return False
        if self._total_ingested_cpu < self.cfg.min_samples_to_train:
            return False
        steps_to_run = int(self.cfg.train_steps_per_job)
        if not force_sync:
            # Duty-cycle throttle: NEVER fire GPU backprop on consecutive decode steps!
            # Previously, `_ingests_since_train += B` triggered a full 4-step training job on EVERY
            # single decode step at B >= 32 (100% SM contention -> 3-5x step latency blowup).
            if self._train_steps_done >= 2000:
                if self._decode_steps_since_train < 64:
                    return False
                steps_to_run = 1
            elif batch_size >= 32:
                if self._decode_steps_since_train < 32:
                    return False
                steps_to_run = 1
            elif batch_size >= 8:
                if self._decode_steps_since_train < 16:
                    return False
                steps_to_run = min(steps_to_run, 2)
            elif self._decode_steps_since_train < 8 or self._ingests_since_train < self.cfg.train_every_ingests:
                return False

        if force_sync or not self.cfg.async_enabled or self._train_stream is None:
            with self._lock:
                self._ingests_since_train = 0
                self._decode_steps_since_train = 0
                self._run_shadow_steps(steps_to_run)
                if not self._check_shadow_finite():
                    self._restore_lkg_snapshot("non-finite shadow weights (sync)")
                elif self._swaps_applied > 0 and (self._swaps_applied % 10 == 0):
                    self._capture_lkg_snapshot()
                self._swap_ready = True
            self.maybe_swap_live_weights()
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
    def _capture_lkg_snapshot(self) -> None:
        """Capture last-known-good adapter snapshot for instant NaN/poisoning rollback."""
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
        if self.shadow_ctx_bridge is not None:
            snap["ctx_q"] = self.shadow_ctx_bridge.q_proj.weight.detach().clone()
            snap["ctx_v"] = self.shadow_ctx_bridge.v_proj.weight.detach().clone()
            snap["ctx_o"] = self.shadow_ctx_bridge.o_proj.weight.detach().clone()
        self._lkg_snapshot = snap

    @torch.no_grad()
    def _restore_lkg_snapshot(self, reason: str) -> None:
        """Revert shadow adapters to last-known-good snapshot and clear corrupted optimizer state."""
        snap = self._lkg_snapshot
        if not snap:
            return
        self.shadow_w_res.data.copy_(snap["w_res"])
        self.shadow_la.weight.data.copy_(snap["la"])
        self.shadow_lb.weight.data.copy_(snap["lb"])
        if self.shadow_bridge is not None and "b_fc1" in snap:
            self.shadow_bridge.fc1.weight.data.copy_(snap["b_fc1"])
            self.shadow_bridge.fc2.weight.data.copy_(snap["b_fc2"])
        if self.shadow_ctx_bridge is not None and "ctx_q" in snap:
            self.shadow_ctx_bridge.q_proj.weight.data.copy_(snap["ctx_q"])
            self.shadow_ctx_bridge.v_proj.weight.data.copy_(snap["ctx_v"])
            self.shadow_ctx_bridge.o_proj.weight.data.copy_(snap["ctx_o"])
        for l_i in range(self.n_layers):
            self.shadow_w2_a[l_i].weight.data.copy_(snap["w2_a"][l_i])
            self.shadow_w2_b[l_i].weight.data.copy_(snap["w2_b"][l_i])
        self._g2_trained = bool(snap.get("g2_trained", False))
        self._g2_swap_dirty = True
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
    def _check_shadow_finite(self) -> bool:
        """Check finite health of all shadow adapters (runs on background thread, never hot path)."""
        tensors: list[torch.Tensor] = [self.shadow_w_res, self.shadow_la.weight, self.shadow_lb.weight]
        if self.shadow_bridge is not None:
            tensors.extend([self.shadow_bridge.fc1.weight, self.shadow_bridge.fc2.weight])
        if self.shadow_ctx_bridge is not None:
            tensors.extend([
                self.shadow_ctx_bridge.q_proj.weight,
                self.shadow_ctx_bridge.v_proj.weight,
                self.shadow_ctx_bridge.o_proj.weight,
            ])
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
    def check_poisoning_watchdog(self, alpha_ema_val: float, day0_floor: float = 0.08) -> bool:
        """Off-hot-path rollback if sustained adversarial traffic collapses acceptance below Day-0 floor."""
        if self._swaps_applied >= 10 and alpha_ema_val < day0_floor:
            with self._lock:
                self._restore_lkg_snapshot(f"alpha_ema={alpha_ema_val:.3f} < floor={day0_floor:.3f}")
                self._swap_ready = True
            self.maybe_swap_live_weights()
            return True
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
                with stream_ctx:
                    self._run_shadow_steps(self._pending_steps_per_job)
                    if not self._check_shadow_finite():
                        self._restore_lkg_snapshot("non-finite shadow weights")
                    elif self._swaps_applied > 0 and (self._swaps_applied % 10 == 0):
                        self._capture_lkg_snapshot()
                    if self._ready_event is not None:
                        self._ready_event.record(self._train_stream)
                with self._lock:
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
    def maybe_swap_live_weights(self) -> bool:
        """Non-blocking 2 µs in-place `copy_` into `Core1DS2` live buffers (0 CUDA-graph recaptures!)."""
        with self._lock:
            if not self._swap_ready:
                return False
            if self._ready_event is not None and not self._ready_event.query():
                return False
            self._swap_ready = False

        self.core.w_res.data.copy_(self.shadow_w_res.data)
        self.core.byte_lora_a.weight.data.copy_(self.shadow_la.weight.data)
        self.core.byte_lora_b.weight.data.copy_(self.shadow_lb.weight.data)
        if self.core.bridge is not None and self.shadow_bridge is not None:
            self.core.bridge.fc1.weight.data.copy_(self.shadow_bridge.fc1.weight.data)
            self.core.bridge.fc2.weight.data.copy_(self.shadow_bridge.fc2.weight.data)
        if self.core.ctx_bridge is not None and self.shadow_ctx_bridge is not None:
            self.core.ctx_bridge.q_proj.weight.data.copy_(self.shadow_ctx_bridge.q_proj.weight.data)
            self.core.ctx_bridge.v_proj.weight.data.copy_(self.shadow_ctx_bridge.v_proj.weight.data)
            self.core.ctx_bridge.o_proj.weight.data.copy_(self.shadow_ctx_bridge.o_proj.weight.data)
        if self._g2_swap_dirty:
            self._g2_swap_dirty = False
            for l_i, blk in enumerate(self.core.backbone.blocks):
                delta = (self.g2_scale * (self.shadow_w2_b[l_i].weight @ self.shadow_w2_a[l_i].weight)).to(
                    dtype=blk.w2.weight.dtype
                )
                blk.w2.weight.data.copy_(self.base_w2[l_i] + delta)
            self.core._gear2_w2_dirty = True
        self._swaps_applied += 1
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
                self.core.ctx_bridge.v_proj.weight.data.copy_(sd["ctx_bridge_v"].to(device=self.device, dtype=self.dtype))
                self.core.ctx_bridge.o_proj.weight.data.copy_(sd["ctx_bridge_o"].to(device=self.device, dtype=self.dtype))
                if self.shadow_ctx_bridge is not None:
                    self.shadow_ctx_bridge.q_proj.weight.data.copy_(self.core.ctx_bridge.q_proj.weight.data)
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
            self._g2_trained = True
            self.core._gear2_w2_dirty = True
        self._capture_lkg_snapshot()
        return True
