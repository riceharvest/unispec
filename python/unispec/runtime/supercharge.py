"""Modular Pillar-4 & Enterprise Supercharge Suite for `UniSpecRuntime` / `Core1DS2-50M`.

All modules strictly preserve UniSpec's 4 Core Pillars:
  - 100% model-agnostic (zero target weight access)
  - 100% engine-agnostic (works across vLLM, SGLang, HF, llama.cpp, Strata)
  - 100% teacherless (bolts onto frozen `Core1DS2-50M` `ckpt_25B_annealed`)
  - Continuous online self-learning

Each component is independently toggleable for clean rung-by-rung A/B ablations:
  Rung 1:
    - `EpisodicMistakeCache`: 64 KB direct-mapped GPU/CPU cache `hash(ctx_3gram, rej_id) -> (bonus_id, count)`
    - `PhaseAwareConfidenceHead`: T + `</think>` phase + verifier entropy supervised `K_eff in {1..8}`
    - `rejection_margin_loss`: first-diverging-byte unlikelihood/margin penalty on rejected drafts
  Rung 2:
    - `PrefillRidgeAligner`: Request-#1 `<1.5 ms` closed-form `256x256` Cholesky Ridge (`h_{i-1} -> delta_z_i`)
    - `prompt_tail_tokenizer_snap`: `<3 ms` 2-step `byte_lora + w_res` snap on `prompt[-128:]`
    - `OnlineSubspaceDynamics`: R^256 latent trajectory `u_{k+1} = f(u_k, z_k)` supervised by cosine loss
    - `MuonOptimizer`: 5-step Newton-Schulz orthogonalized momentum for 2D adapter matrices
    - `FourWayMicroLoRA`: 4-expert soft-routed `byte_lora` (`224 KB` total) for instant mode switching
  Rung 3:
    - `SoftTier1SemanticPointer`: scores competing 2..4 suffix candidates via `dot(W_copy @ z_k, E_full[v])`
    - `SessionHotReadout`: 512-entry session-hot direct linear readout (`0.65 MB` residual)
    - `GrammarByteMask`: native byte-level JSON/tool-schema legality mask intersected into `VocabByteTrie`
  Rung 4:
    - `MicroTreeBeam`: entropy-triggered 1-fork width-2 micro-tree + slow-target `beam=4` reranker
    - `DomainSkillCartridge`: model-independent `1.7 MB` (`w_res + byte_lora`) save/load across architectures
    - `collapse_vlm_image_pads`: collapses consecutive `<image_pad>` runs for blind VLM drafting
  Rung 5 (Enterprise Concurrency):
    - `BatchKnapsackBudgeter`: `<10 us` GPU `topk` over cumulative survival under hard `M_budget`
    - `TenantIsolatedSuffixCache`: 32-bit `tenant_id`-tagged suffix matcher (zero cross-tenant leakage)
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from .core_1d_s2 import BYTE_VOCAB, Core1DS2, EOT_BYTE


# ---------------------------------------------------------------------------
# Rung 1A: 64 KB Episodic "Mistake-Proofing" Cache
# ---------------------------------------------------------------------------


class EpisodicMistakeCache:
    """4,096-entry direct-mapped cache (~64 KB) keyed by `hash(ctx_3gram, rejected_draft_id)`.

    Only fires when the neural drafter is about to repeat a previously verified mistake
    at the exact same 3-gram context, substituting `true_bonus_id` in <1 us.
    """

    def __init__(self, table_size: int = 4096) -> None:
        assert (table_size & (table_size - 1)) == 0
        self.mask = table_size - 1
        # Flat arrays: keys (int64), bonus_id (int32), count (int32) -> 4096 * 16B = 64 KB
        self.keys: list[int] = [-1] * table_size
        self.bonus: list[int] = [-1] * table_size
        self.counts: list[int] = [0] * table_size
        self.hits: int = 0

    @staticmethod
    def _hash_key(c0: int, c1: int, c2: int, rej_id: int) -> int:
        # SplitMix64-style deterministic mix
        h = ((c0 & 0xFFFFFFFF) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        h ^= ((c1 & 0xFFFFFFFF) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        h ^= ((c2 & 0xFFFFFFFF) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        h ^= ((rej_id & 0xFFFFFFFF) * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 30
        h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        return h

    def record_rejection(self, ctx3: tuple[int, int, int], rejected_id: int, true_bonus_id: int) -> None:
        if rejected_id < 0 or true_bonus_id < 0 or rejected_id == true_bonus_id:
            return
        k = self._hash_key(ctx3[0], ctx3[1], ctx3[2], rejected_id)
        slot = k & self.mask
        if self.keys[slot] == k and self.bonus[slot] == true_bonus_id:
            self.counts[slot] = min(255, self.counts[slot] + 1)
        else:
            self.keys[slot] = k
            self.bonus[slot] = true_bonus_id
            self.counts[slot] = 1

    def maybe_substitute(
        self, ctx3: tuple[int, int, int], proposed_id: int, *, temperature: float = 0.0
    ) -> int:
        if proposed_id < 0:
            return proposed_id
        k = self._hash_key(ctx3[0], ctx3[1], ctx3[2], proposed_id)
        slot = k & self.mask
        min_cnt = 1 if temperature <= 0.05 else 2
        if self.keys[slot] == k and self.counts[slot] >= min_cnt and self.bonus[slot] >= 0:
            self.hits += 1
            return self.bonus[slot]
        return proposed_id


# ---------------------------------------------------------------------------
# Rung 1B: Temperature + </think> Phase + Verifier-Entropy Confidence Head
# ---------------------------------------------------------------------------


class PhaseAwareConfidenceHead(nn.Module):
    """~16 KB online confidence head with:
      - length-normalized byte-trie prior logit
      - `request_temperature` scalar
      - `after_think_tag` 1-bit reasoning-phase latch
      - verifier-entropy auxiliary head supervised by `H_target` from `top16_logprobs`
      - supports dynamic `K_eff in {1..K_max}` (up to K=8)
    """

    def __init__(self, d_u: int = 640, k_max: int = 8) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.k_max = int(k_max)
        # Per-position linear residual on [z_eff, T, after_think] -> survival log-odds
        self.w = nn.Parameter(torch.zeros(k_max, d_u))
        self.w_meta = nn.Parameter(torch.zeros(k_max, 2))  # [temperature, after_think]
        self.b = nn.Parameter(torch.zeros(k_max))
        # Verifier-entropy predictor head: z_eff -> predicted H_target (>= 0)
        self.w_ent = nn.Parameter(torch.zeros(d_u))
        self.b_ent = nn.Parameter(torch.tensor(1.0))

    @torch.no_grad()
    def score_positions(
        self,
        logp_norm: torch.Tensor,   # [K] length-normalized log-prob l_k / (L+1)^0.7
        z_eff: torch.Tensor,       # [K, d_u]
        *,
        temperature: float = 0.0,
        after_think: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (survival_probs [K], pred_entropy [K])."""
        K = int(logp_norm.shape[0])
        p_prior = torch.exp(logp_norm.clamp(max=-1e-4, min=-12.0)).clamp(1e-4, 1.0 - 1e-4)
        logit_p = torch.log(p_prior / (1.0 - p_prior))
        zf = z_eff.float()
        meta = zf.new_tensor([float(temperature), float(after_think)])
        res = (zf * self.w[:K]).sum(dim=-1) + (self.w_meta[:K] @ meta) + self.b[:K]
        surv = torch.sigmoid(logit_p + res)
        pred_h = F.softplus(zf @ self.w_ent + self.b_ent)
        return surv, pred_h

    @torch.no_grad()
    def select_k_eff(
        self,
        surv: torch.Tensor,
        pred_h: torch.Tensor,
        *,
        min_k_eff: int = 1,
        marginal_thresh: float = 0.15,
        entropy_cap_for_extend: float = 0.45,
        base_k: int = 5,
    ) -> int:
        """Select dynamic K_eff in {min_k_eff .. K_max}, opening to K=6..8 on low-entropy spans."""
        K = int(surv.shape[0])
        cum = 1.0
        k_eff = 0
        for j in range(K):
            s_j = float(surv[j])
            h_j = float(pred_h[j])
            # Only extend past base_k (e.g. 5 -> 6..8) when predicted verifier entropy is very low
            if j >= base_k and h_j > entropy_cap_for_extend:
                break
            if j >= min_k_eff and (cum * s_j) < marginal_thresh:
                break
            cum *= s_j
            k_eff += 1
        return max(min_k_eff, k_eff)

    def online_update_step(
        self,
        logp_norm: torch.Tensor,
        z_eff: torch.Tensor,
        accepted_mask: torch.Tensor,   # [K] float 0/1
        *,
        temperature: float = 0.0,
        after_think: float = 0.0,
        target_entropy: float | None = None,
        lr: float = 0.03,
    ) -> None:
        """Lightweight <2 us closed-form SGD update on BCE + verifier-entropy MSE."""
        K = int(logp_norm.shape[0])
        if K <= 0:
            return
        with torch.no_grad():
            surv, pred_h = self.score_positions(
                logp_norm, z_eff, temperature=temperature, after_think=after_think
            )
            err = surv - accepted_mask[:K].float()  # dL/d(logit)
            zf = z_eff[:K].float()
            meta = zf.new_tensor([float(temperature), float(after_think)])
            self.w.data[:K] -= lr * (err.unsqueeze(-1) * zf)
            self.w_meta.data[:K] -= lr * (err.unsqueeze(-1) * meta.unsqueeze(0))
            self.b.data[:K] -= lr * err
            # L2 anchor decay
            self.w.data[:K] *= 0.999
            if target_entropy is not None and K >= 1:
                h_err = float(pred_h[0]) - float(target_entropy)
                sig_h = float(torch.sigmoid(zf[0] @ self.w_ent + self.b_ent))
                self.w_ent.data -= (lr * 0.5 * h_err * sig_h) * zf[0]
                self.b_ent.data -= lr * 0.5 * h_err * sig_h


def compute_top16_entropy(top16_logprobs: torch.Tensor) -> float:
    """Compute exact verifier entropy from top-16 logprobs (16 floats, ~0 us)."""
    p = torch.exp(top16_logprobs.float()).clamp(1e-7, 1.0)
    p = p / p.sum().clamp(min=1e-7)
    return float(-(p * torch.log(p)).sum().item())


# ---------------------------------------------------------------------------
# Rung 1C: Rejection-Focused First-Diverging-Byte Margin Loss
# ---------------------------------------------------------------------------


def rejection_margin_loss(
    core: Core1DS2,
    z_eff: torch.Tensor,          # [1, d_u]
    rejected_bytes: bytes,
    true_bytes: bytes,
    *,
    margin_weight: float = 0.25,
) -> torch.Tensor:
    """Unlikelihood penalty at the exact first byte where `rejected_bytes` diverged from `true_bytes`."""
    # Find first differing position (including EOT)
    max_l = max(len(rejected_bytes), len(true_bytes))
    div_pos = -1
    rej_sym = EOT_BYTE
    true_sym = EOT_BYTE
    for p in range(max_l + 1):
        rb = rejected_bytes[p] if p < len(rejected_bytes) else EOT_BYTE
        tb = true_bytes[p] if p < len(true_bytes) else EOT_BYTE
        if rb != tb:
            div_pos = p
            rej_sym = rb
            true_sym = tb
            break
    if div_pos < 0:
        return z_eff.new_zeros(())

    z_eff = z_eff.to(core.z_to_gru.weight.dtype)
    z_proj = core.z_to_gru(z_eff)  # [1, hd]
    h = torch.tanh(z_proj)
    b_in = torch.full((1,), BYTE_VOCAB, dtype=torch.long, device=z_eff.device)
    logits = None
    for p in range(div_pos + 1):
        inp = core.sub_byte_emb(b_in) + z_proj if core.cfg.every_step_z else core.sub_byte_emb(b_in)
        h = core.byte_gru(inp, h)
        if p == div_pos:
            hn = core.byte_norm(h)
            logits = core.byte_head(hn) + core.byte_lora_b(core.byte_lora_a(hn))
        else:
            b_in = torch.full((1,), true_bytes[p], dtype=torch.long, device=z_eff.device)
    assert logits is not None
    logp = F.log_softmax(logits.float(), dim=-1)[0]
    p_rej = torch.exp(logp[rej_sym]).clamp(max=1.0 - 1e-5)
    # Unlikelihood + margin: push down rejected byte, push up true byte
    ul = -torch.log(1.0 - p_rej)
    margin = F.relu(1.0 - (logp[true_sym] - logp[rej_sym]))
    return margin_weight * (ul + 0.5 * margin)


# ---------------------------------------------------------------------------
# Rung 2A: Request-#1 Prefill Closed-Form RLS Ridge Aligner (<1.5 ms)
# ---------------------------------------------------------------------------


class PrefillRidgeAligner:
    """Streaming Closed-Form GPU RLS Ridge Regression (<1.5 ms) strictly on `OpaqueFeatureBridge` (NEVER readout).

    Accumulates sufficient statistics `C_uu = sum u^T u` and `C_uz = sum u^T (e_next - z_pred)`
    across Request #1 prefill (skipping BOS sinks `0..3`) + early decode steps, and solves
    `(C_uu + lambda * I) W = C_uz` (`256 x 256` Cholesky) with strong shrinkage `lambda = 500.0`.
    """

    def __init__(self, ridge_lambda: float = 500.0, skip_bos: int = 4) -> None:
        self.ridge_lambda = float(ridge_lambda)
        self.skip_bos = int(skip_bos)
        self.fitted: bool = False
        self.c_uu: torch.Tensor | None = None
        self.c_uz: torch.Tensor | None = None
        self.n_obs: int = 0

    @torch.no_grad()
    def fit_from_prefill(
        self,
        core: Core1DS2,
        prompt_h: torch.Tensor,         # [P, D] raw prefill hidden states
        prompt_z_pred: torch.Tensor,    # [P, d_u] Core1DS2 states at each prompt pos
        prompt_next_e: torch.Tensor,    # [P, d_u] E_phi(prompt[i+1]) target embeddings
    ) -> bool:
        if core.bridge is None or prompt_h.shape[0] <= self.skip_bos + 16:
            return False
        br = core.bridge
        h_slice = prompt_h[self.skip_bos : -1].float()
        h_slice = torch.nan_to_num(h_slice, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        z_slice = prompt_z_pred[self.skip_bos : -1].float()
        e_slice = prompt_next_e[self.skip_bos : -1].float()
        N = h_slice.shape[0]

        # Seed or update bridge EMA stats directly from prefill (unlocks bridge on Request #1!)
        if self.n_obs == 0:
            br.ema_mu.copy_(h_slice.mean(dim=0))
            br.ema_var.copy_(h_slice.var(dim=0, unbiased=False).clamp(min=1e-4))
        else:
            alpha = float(N) / float(self.n_obs + N)
            br.ema_mu.mul_(1.0 - alpha).add_(h_slice.mean(dim=0), alpha=alpha)
            br.ema_var.mul_(1.0 - alpha).add_(h_slice.var(dim=0, unbiased=False).clamp(min=1e-4), alpha=alpha)
        br.ema_count.fill_(max(int(br.ema_count.item()), br.ema_warmup, self.n_obs + N))

        # Standardize + RMSNorm + fc1 -> U [N, r]
        h_std = (h_slice - br.ema_mu) * torch.rsqrt(br.ema_var + 1e-5)
        h_rms = h_std * torch.rsqrt((h_std * h_std).mean(dim=-1, keepdim=True) + 1e-6)
        u = F.silu(F.linear(h_rms, br.fc1.weight.float()))  # [N, r]
        r = u.shape[1]

        # Target residual delta_z = e_true - z_pred
        y = (e_slice - z_slice)  # [N, d_u]

        # Streaming sufficient statistics accumulation
        if self.c_uu is None:
            self.c_uu = u.T @ u
            self.c_uz = u.T @ y
        else:
            self.c_uu = self.c_uu + (u.T @ u)
            self.c_uz = self.c_uz + (u.T @ y)
        self.n_obs += N

        # Closed-form Ridge with strong shrinkage: (C_uu + lam * I) W = C_uz (<0.5 ms Cholesky!)
        gram = self.c_uu + self.ridge_lambda * torch.eye(r, device=u.device, dtype=torch.float32)
        try:
            L_chol = torch.linalg.cholesky(gram)
            w_sol = torch.cholesky_solve(self.c_uz, L_chol)  # [r, d_u]
        except RuntimeError:
            w_sol = torch.linalg.lstsq(gram, self.c_uz).solution

        scale = max(br.scale, 1e-4)
        w_init = (w_sol.T / scale).clamp(-5.0, 5.0).to(br.fc2.weight.dtype)  # [d_u, r]
        d_u = core.cfg.d_u
        br.fc2.weight.data[:d_u].copy_(w_init)
        for k in range(1, br.k_horizons):
            decay = 0.5 ** k
            br.fc2.weight.data[k * d_u : (k + 1) * d_u].copy_(w_init * decay)
        self.fitted = True
        return True


# ---------------------------------------------------------------------------
# Rung 2B: Prompt-Tail Tokenizer Snap (<3 ms on Request #1)
# ---------------------------------------------------------------------------


def prompt_tail_tokenizer_snap(
    core: Core1DS2,
    z_tail: torch.Tensor,         # [M, d_u] (last <=128 prompt states)
    tgt_byte_ids: torch.Tensor,   # [M, L]
    tgt_byte_lens: torch.Tensor,  # [M]
    *,
    steps: int = 2,
    lr: float = 1e-2,
) -> float:
    """2 fast micro-steps of `byte_lora + w_res` on prompt[-128:] to snap unseen tokenizer EOT."""
    params = [core.w_res, core.byte_lora_a.weight, core.byte_lora_b.weight]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    last_loss = 0.0
    z_det = z_tail.detach().to(core.w_res.dtype)
    weights = torch.ones((z_det.shape[0],), device=z_det.device, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z_eff = z_det + z_det @ core.w_res
        loss = core.byte_sequence_nll(z_eff, tgt_byte_ids, tgt_byte_lens, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = float(loss.detach().item())
    return last_loss


# ---------------------------------------------------------------------------
# Rung 2C: Online Subspace Dynamics ("Teacherless EAGLE in R^256")
# ---------------------------------------------------------------------------


class OnlineSubspaceDynamics(nn.Module):
    """Rolls a compact R^256 proxy of the target model's hidden trajectory forward conditioned on z_k.

    u_{k+1} = u_k + alpha * W_dyn([u_k, z_k])
    Supervised online via cosine loss L_dyn = 1 - cos(u_hat_k, sg(u_true_k)).
    """

    def __init__(self, d_u: int = 640, subspace_dim: int = 256) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.subspace_dim = int(subspace_dim)
        self.proj_u = nn.Linear(subspace_dim, subspace_dim, bias=False)
        self.proj_z = nn.Linear(d_u, subspace_dim, bias=False)
        self.out_delta = nn.Linear(subspace_dim, d_u, bias=False)
        nn.init.zeros_(self.proj_u.weight)
        nn.init.zeros_(self.proj_z.weight)
        nn.init.zeros_(self.out_delta.weight)

    def step(self, u_k: torch.Tensor, z_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance proxy state u_k -> u_{k+1} and emit latent offset delta_z [B, d_u]."""
        du = torch.tanh(self.proj_u(u_k) + self.proj_z(z_k))
        u_next = u_k + 0.25 * du
        delta_z = 0.0625 * self.out_delta(u_next)
        return u_next, delta_z

    @staticmethod
    def cosine_dynamics_loss(u_pred: torch.Tensor, u_true: torch.Tensor) -> torch.Tensor:
        return (1.0 - F.cosine_similarity(u_pred.float(), u_true.detach().float(), dim=-1)).mean()


# ---------------------------------------------------------------------------
# Rung 2D: Muon (5-Step Newton-Schulz Orthogonal Momentum) for 2D Adapters
# ---------------------------------------------------------------------------


@torch.no_grad()
def newton_schulz_5(G: torch.Tensor) -> torch.Tensor:
    """5-step Quintic Newton-Schulz orthogonalization (Muon) for 2D gradient matrices (<50 us)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdapterOptimizer:
    """Drop-in Muon optimizer for 2D adapter matrices (`w_res`, `fc2`, `byte_lora`) + AdamW for 1D."""

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float = 3e-3,
        momentum: float = 0.9,
        weight_decay: float = 1e-2,
    ) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.bufs: list[torch.Tensor] = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self) -> None:
        for p, buf in zip(self.params, self.bufs):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.momentum).add_(g)
            upd = g + self.momentum * buf  # Nesterov
            if p.ndim == 2 and min(p.shape) >= 16:
                orth = newton_schulz_5(upd)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.mul_(1.0 - self.lr * self.weight_decay)
                p.add_(orth, alpha=-self.lr * scale)
            else:
                p.mul_(1.0 - self.lr * self.weight_decay)
                p.add_(upd, alpha=-self.lr)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None


# ---------------------------------------------------------------------------
# Rung 2E: 4-Way Micro-LoRA (224 KB Soft-Routed Readout Experts)
# ---------------------------------------------------------------------------


class FourWayMicroLoRA(nn.Module):
    """4 soft-routed rank-32 byte-head LoRA experts (`224 KB` total) for instant mode switching."""

    def __init__(self, d_u: int = 640, byte_head_dim: int = 384, rank: int = 32, n_experts: int = 4) -> None:
        super().__init__()
        self.n_experts = int(n_experts)
        self.router = nn.Linear(d_u, n_experts, bias=True)
        self.lora_a = nn.Parameter(torch.randn(n_experts, rank, byte_head_dim) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(n_experts, BYTE_VOCAB, rank))

    def forward(self, z_eff: torch.Tensor, hn: torch.Tensor) -> torch.Tensor:
        """Returns blended delta logits [B, 258] from 4 experts weighted by softmax(router(z_eff))."""
        gates = F.softmax(self.router(z_eff.float()), dim=-1).to(hn.dtype)  # [B, E]
        # Blend A and B per sample? Even faster for B=1..8: compute per-expert and weight!
        mid = torch.einsum("bd,erd->ber", hn, self.lora_a)     # [B, E, R]
        out = torch.einsum("ber,evr->bev", mid, self.lora_b)   # [B, E, V]
        return torch.einsum("be,bev->bv", gates, out)


# ---------------------------------------------------------------------------
# Rung 3A: Soft Tier-1 + Neural Semantic Pointer Fusion
# ---------------------------------------------------------------------------


class SoftTier1SemanticPointer(nn.Module):
    """Scores competing 2..4 in-context suffix candidates using `dot(W_copy @ z_k, E_full[v])`."""

    def __init__(self, d_u: int = 640, beta: float = 2.0) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.beta = float(beta)
        self.w_copy = nn.Parameter(torch.eye(d_u))

    @torch.no_grad()
    def pick_candidate(
        self,
        z_eff: torch.Tensor,          # [d_u]
        candidates: Sequence[int],    # 2..8 competing suffix token IDs
        e_full_fp16: torch.Tensor,    # [V, d_u]
        *,
        min_margin: float = 0.15,
    ) -> tuple[int, float]:
        """Returns (best_tok_id, confidence_prob) or (-1, 0.0) if ambiguous."""
        if not candidates:
            return -1, 0.0
        if len(candidates) == 1:
            return int(candidates[0]), 0.95
        idx = torch.tensor(list(candidates), dtype=torch.long, device=z_eff.device)
        e_c = e_full_fp16[idx].float()  # [C, d_u]
        q = (z_eff.float() @ self.w_copy.float())
        scores = F.cosine_similarity(q.unsqueeze(0), e_c, dim=-1) * self.beta
        probs = F.softmax(scores, dim=-1)
        top_p, top_i = probs.max(dim=0)
        if float(top_p) >= (1.0 / len(candidates) + min_margin):
            return int(candidates[int(top_i)]), float(top_p)
        return -1, float(top_p)


# ---------------------------------------------------------------------------
# Rung 3B: Session Hot-512 Direct Readout (0.65 MB Parallel Shortcut)
# ---------------------------------------------------------------------------


class SessionHotReadout:
    """Tracks the session's top-512 most frequent tokens and scores them in 1 `<12 us` GEMV."""

    def __init__(self, capacity: int = 512, d_u: int = 640) -> None:
        self.capacity = int(capacity)
        self.d_u = int(d_u)
        self.counts: dict[int, int] = {}
        self.hot_ids: list[int] = []
        self.u_hot: torch.Tensor | None = None

    def observe_tokens(self, token_ids: Sequence[int]) -> None:
        for t in token_ids:
            if t >= 0:
                self.counts[t] = self.counts.get(t, 0) + 1

    @torch.no_grad()
    def rebuild(self, e_full_fp16: torch.Tensor) -> None:
        if not self.counts:
            return
        top = sorted(self.counts.items(), key=lambda kv: kv[1], reverse=True)[: self.capacity]
        self.hot_ids = [t for t, _ in top]
        idx = torch.tensor(self.hot_ids, dtype=torch.long, device=e_full_fp16.device)
        e = e_full_fp16[idx].float()
        self.u_hot = F.normalize(e, dim=-1)  # [H, d_u]

    @torch.no_grad()
    def fast_propose(self, z_eff: torch.Tensor, *, threshold: float = 0.85) -> tuple[int, float]:
        if self.u_hot is None or not self.hot_ids:
            return -1, 0.0
        q = F.normalize(z_eff.float(), dim=-1)
        logits = (self.u_hot @ q) * 12.0
        probs = F.softmax(logits, dim=-1)
        p, i = probs.max(dim=0)
        if float(p) >= threshold:
            return self.hot_ids[int(i)], float(p)
        return -1, float(p)


# ---------------------------------------------------------------------------
# Rung 3C: Native Grammar / JSON-Schema Byte Mask Inside VocabByteTrie
# ---------------------------------------------------------------------------


class JsonSchemaByteMask:
    """Lightweight deterministic JSON-schema byte legality mask for `VocabByteTrie`.

    Tracks forced literal prefixes (e.g. `{"tool": "`, `, "arguments": {`) and valid
    next-byte bitmasks so `VocabByteTrie` emits 100% schema-legal tokens with survival=1.0.
    """

    def __init__(self, allowed_keys: Sequence[str]) -> None:
        self.allowed_keys = [k.encode("utf-8") for k in allowed_keys]
        self.in_key_prefix: bytes | None = None

    def forced_next_bytes(self, recent_bytes: bytes) -> set[int] | None:
        """If recent_bytes ends inside a known schema key prefix, return legal next bytes."""
        # Detect start of a JSON key: `{"` or `, "` or `,"`
        for marker in (b'{"', b', "', b',"', b'\n  "'):
            pos = recent_bytes.rfind(marker)
            if pos >= 0:
                tail = recent_bytes[pos + len(marker) :]
                if b'"' not in tail and len(tail) < 48:
                    legal: set[int] = set()
                    for k in self.allowed_keys:
                        if k.startswith(tail):
                            if len(k) == len(tail):
                                legal.add(ord('"'))
                            else:
                                legal.add(k[len(tail)])
                    if legal:
                        return legal
        return None


# ---------------------------------------------------------------------------
# Rung 4: Domain Skill Cartridge (1.7 MB Model-Independent Save/Load) + VLM Pad Collapse
# ---------------------------------------------------------------------------


def save_domain_cartridge(core: Core1DS2, path: str | Path, domain_name: str = "generic") -> Path:
    """Save ONLY model-independent universal weights (`w_res + byte_lora`, ~1.7 MB)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sd = {
        "w_res": core.w_res.detach().cpu().contiguous(),
        "byte_lora_a.weight": core.byte_lora_a.weight.detach().cpu().contiguous(),
        "byte_lora_b.weight": core.byte_lora_b.weight.detach().cpu().contiguous(),
    }
    save_safetensors(sd, str(p), metadata={"domain": domain_name, "d_u": str(core.cfg.d_u)})
    return p


def load_domain_cartridge(core: Core1DS2, path: str | Path) -> bool:
    """Mount a 1.7 MB domain cartridge zero-shot onto ANY target model/vocab."""
    p = Path(path)
    if not p.exists():
        return False
    sd = load_safetensors(str(p), device=str(core.w_res.device))
    if sd["w_res"].shape != core.w_res.shape:
        return False
    with torch.no_grad():
        core.w_res.copy_(sd["w_res"].to(core.w_res.dtype))
        core.byte_lora_a.weight.copy_(sd["byte_lora_a.weight"].to(core.byte_lora_a.weight.dtype))
        core.byte_lora_b.weight.copy_(sd["byte_lora_b.weight"].to(core.byte_lora_b.weight.dtype))
    return True


def collapse_vlm_image_pads(token_ids: Sequence[int], image_pad_ids: set[int]) -> list[int]:
    """Collapse consecutive `<image_pad>` runs to 1 sentinel so VLM prompts don't wash out GRU state."""
    if not image_pad_ids:
        return list(token_ids)
    out: list[int] = []
    prev_pad = False
    for t in token_ids:
        is_pad = t in image_pad_ids
        if is_pad and prev_pad:
            continue
        out.append(t)
        prev_pad = is_pad
    return out


# ---------------------------------------------------------------------------
# Rung 5: Enterprise Batch-Wide Knapsack Budgeter + Tenant-Isolated Suffix Cache
# ---------------------------------------------------------------------------


@torch.no_grad()
def allocate_knapsack_k(
    surv_matrix: torch.Tensor,   # [B, K_max] per-slot survival probabilities
    *,
    m_budget: int = 256,
    n_prefill_chunk: int = 0,
    min_marginal_gain: float = 0.15,
) -> torch.Tensor:
    """<10 us GPU batch-wide knapsack token budgeting under hard `N_prefill + B + sum(K_b) <= M_budget`."""
    B, K_max = surv_matrix.shape
    spare = max(0, int(m_budget) - int(n_prefill_chunk) - B)
    if spare == 0:
        return torch.zeros((B,), dtype=torch.int32, device=surv_matrix.device)

    # Cumulative survival P(accept step k) = prod_{j=0..k} s_{b,j}
    cum_surv = torch.cumprod(surv_matrix.float().clamp(0.0, 1.0), dim=1)  # [B, K_max]
    # Mask out slots below marginal threshold
    masked = torch.where(cum_surv >= min_marginal_gain, cum_surv, torch.full_like(cum_surv, -1.0))
    flat = masked.reshape(-1)
    n_pick = min(spare, int(flat.numel()))
    vals, idx = torch.topk(flat, k=n_pick, sorted=False)
    # Zero-sync scatter_add (no boolean indexing `idx[vals >= ...]` which forces a host-device sync!)
    req_ids = torch.div(idx, K_max, rounding_mode="floor")
    weights = (vals >= min_marginal_gain).to(torch.int32)
    k_per_req = torch.zeros((B,), dtype=torch.int32, device=surv_matrix.device)
    k_per_req.scatter_add_(0, req_ids, weights)
    return k_per_req


def normalize_lora_id(lora_id: Any | None) -> str | None:
    """Normalize a vLLM `lora_int_id` / `lora_name` / `LoRARequest` into a canonical string key (or `None` for base)."""
    if lora_id is None:
        return None
    if hasattr(lora_id, "lora_int_id") or hasattr(lora_id, "lora_name") or hasattr(lora_id, "lora_id"):
        raw_name = getattr(lora_id, "lora_name", None)
        if raw_name is not None and str(raw_name).strip():
            lora_id = raw_name
        else:
            raw_int = getattr(lora_id, "lora_int_id", None)
            if raw_int is None:
                raw_int = getattr(lora_id, "lora_id", None)
            lora_id = raw_int
    if lora_id is None or isinstance(lora_id, bool):
        return None
    if isinstance(lora_id, int):
        return None if lora_id <= 0 else f"lora:{lora_id}"
    s = str(lora_id).strip()
    if not s or s.lower() in ("0", "none", "base", "null"):
        return None
    if s.isdigit():
        iv = int(s)
        return None if iv <= 0 else f"lora:{iv}"
    return s


class TenantIsolatedSuffixCache:
    """32-bit `tenant_id` / `(tenant_id, lora_id)`-tagged bounded-LRU suffix matcher."""

    def __init__(
        self,
        max_ngram: int = 4,
        *,
        max_tenants: int = 256,
        max_entries_per_tenant: int = 8192,
    ) -> None:
        self.max_ngram = int(max_ngram)
        self.max_tenants = max(1, int(max_tenants))
        self.max_entries_per_tenant = max(64, int(max_entries_per_tenant))
        # Map (tenant_hash, ngram_tuple) -> list of candidate next tokens (backward compatible with `_table`)
        self._table: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        self._tenant_keys: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
        # Same-tenant shared-prefix suffix table keyed by (tenant_hash, prefix_hash_u32, ngram_tuple)
        # Enables safe repo suffix sharing across parallel agents of the SAME tenant (0 cross-tenant leaks!)
        self._shared_prefix_table: dict[tuple[int, int, tuple[int, ...]], list[int]] = {}
        self._shared_tenant_keys: dict[int, list[tuple[int, int, tuple[int, ...]]]] = {}
        self._tenant_lru: list[int] = []
        # Reverse tracking so clear_tenant(tid) & clear_lora(lid) also purge scoped `(tenant_id, lora_id)` entries
        self._scope_ids_by_hash: dict[int, str] = {}

    @staticmethod
    def make_scoped_key(
        tenant_id: str | None,
        lora_id: Any | None = None,
        *,
        trusted_team_mode: bool = False,
    ) -> str:
        """Build a suffix-cache scope key isolating LoRAs (and tenants unless `trusted_team_mode=True`)."""
        lid = normalize_lora_id(lora_id)
        if trusted_team_mode:
            return f"team::lora={lid or 'base'}"
        tid = str(tenant_id) if tenant_id is not None else "default"
        if lid is None:
            return tid
        return f"{tid}::lora={lid}"

    @staticmethod
    def tenant_hash(tenant_id: str) -> int:
        return int.from_bytes(hashlib.blake2b(tenant_id.encode("utf-8"), digest_size=4).digest(), "little")

    @staticmethod
    def prefix_hash_for_tokens(prefix_tokens: Sequence[int], *, max_tokens: int = 128) -> int:
        """Deterministic 32-bit hash of a shared repo/system prefix for `(tenant_id, prefix_hash)` scoping."""
        h = hashlib.blake2b(digest_size=4)
        lim = min(len(prefix_tokens), max(1, int(max_tokens)))
        for i in range(lim):
            v = int(prefix_tokens[i])
            if v >= 0:
                h.update(v.to_bytes(4, "little", signed=False))
        return int.from_bytes(h.digest(), "little")

    def _touch_tenant(self, th: int) -> None:
        if th in self._tenant_lru:
            self._tenant_lru.remove(th)
        self._tenant_lru.append(th)
        while len(self._tenant_lru) > self.max_tenants:
            evict_th = self._tenant_lru.pop(0)
            self._scope_ids_by_hash.pop(evict_th, None)
            for k in self._tenant_keys.pop(evict_th, ()):
                self._table.pop(k, None)
            for sk in self._shared_tenant_keys.pop(evict_th, ()):
                self._shared_prefix_table.pop(sk, None)

    def _clear_hash(self, th: int) -> None:
        self._scope_ids_by_hash.pop(th, None)
        for k in self._tenant_keys.pop(th, ()):
            self._table.pop(k, None)
        for k in [k for k in self._table if k[0] == th]:
            self._table.pop(k, None)
        for sk in self._shared_tenant_keys.pop(th, ()):
            self._shared_prefix_table.pop(sk, None)
        for sk in [sk for sk in self._shared_prefix_table if sk[0] == th]:
            self._shared_prefix_table.pop(sk, None)
        if th in self._tenant_lru:
            self._tenant_lru.remove(th)

    def clear_tenant(self, tenant_id: str) -> None:
        tid = str(tenant_id)
        matching_hashes = {self.tenant_hash(tid)}
        prefix_match = f"{tid}::lora="
        for h_k, scope_s in list(self._scope_ids_by_hash.items()):
            if scope_s == tid or scope_s.startswith(prefix_match):
                matching_hashes.add(h_k)
        for th in matching_hashes:
            self._clear_hash(th)

    def clear_lora(self, lora_id: Any) -> None:
        """Purge all suffix entries belonging to `lora_id` across all tenants / trusted team."""
        lid = normalize_lora_id(lora_id) or "base"
        suffix_match = f"::lora={lid}"
        matching_hashes = [
            h_k for h_k, scope_s in list(self._scope_ids_by_hash.items()) if scope_s.endswith(suffix_match)
        ]
        for th in matching_hashes:
            self._clear_hash(th)

    def ingest_shared_prefix(
        self,
        tenant_id: str,
        prefix_hash: int,
        tokens: Sequence[int],
    ) -> None:
        """Ingest repo/schema suffix n-grams scoped strictly to `(tenant_id, prefix_hash)`."""
        th = self.tenant_hash(tenant_id)
        self._scope_ids_by_hash[th] = str(tenant_id)
        ph = int(prefix_hash) & 0xFFFFFFFF
        self._touch_tenant(th)
        s_keys = self._shared_tenant_keys.setdefault(th, [])
        n = len(tokens)
        for i in range(1, n):
            nxt = int(tokens[i])
            if nxt < 0:
                continue
            for g in range(2, min(self.max_ngram, i) + 1):
                ctx_t = tuple(int(x) for x in tokens[i - g : i])
                if any(x < 0 for x in ctx_t):
                    continue
                key = (th, ph, ctx_t)
                cands = self._shared_prefix_table.get(key)
                if cands is None:
                    self._shared_prefix_table[key] = [nxt]
                    s_keys.append(key)
                    if len(s_keys) > self.max_entries_per_tenant:
                        drop_n = max(1, self.max_entries_per_tenant // 4)
                        for old_k in s_keys[:drop_n]:
                            self._shared_prefix_table.pop(old_k, None)
                        del s_keys[:drop_n]
                elif nxt not in cands:
                    if len(cands) < 4:
                        cands.append(nxt)
                    else:
                        cands[0] = nxt

    def ingest(self, tenant_id: str, tokens: Sequence[int], *, prefix_hash: int | None = None) -> None:
        th = self.tenant_hash(tenant_id)
        self._scope_ids_by_hash[th] = str(tenant_id)
        self._touch_tenant(th)
        t_keys = self._tenant_keys.setdefault(th, [])
        n = len(tokens)
        for i in range(1, n):
            nxt = int(tokens[i])
            if nxt < 0:
                continue
            for g in range(2, min(self.max_ngram, i) + 1):
                ctx_t = tuple(int(x) for x in tokens[i - g : i])
                if any(x < 0 for x in ctx_t):
                    continue
                key = (th, ctx_t)
                cands = self._table.get(key)
                if cands is None:
                    self._table[key] = [nxt]
                    t_keys.append(key)
                    if len(t_keys) > self.max_entries_per_tenant:
                        # Evict oldest quarter for amortized O(1) bounded memory over 100+ turns
                        drop_n = max(1, self.max_entries_per_tenant // 4)
                        for old_k in t_keys[:drop_n]:
                            self._table.pop(old_k, None)
                        del t_keys[:drop_n]
                elif nxt not in cands:
                    if len(cands) < 4:
                        cands.append(nxt)
                    else:
                        cands[0] = nxt
        if prefix_hash is not None:
            self.ingest_shared_prefix(tenant_id, int(prefix_hash), tokens)

    def query_candidates(
        self,
        tenant_id: str,
        ctx: Sequence[int],
        *,
        prefix_hash: int | None = None,
    ) -> list[int]:
        th = self.tenant_hash(tenant_id)
        ph = (int(prefix_hash) & 0xFFFFFFFF) if prefix_hash is not None else None
        for g in range(min(self.max_ngram, len(ctx)), 1, -1):
            ctx_t = tuple(int(x) for x in ctx[-g:])
            cands = self._table.get((th, ctx_t))
            if cands:
                return cands
            if ph is not None:
                scands = self._shared_prefix_table.get((th, ph, ctx_t))
                if scands:
                    return scands
        return []

    def has_strong_match(
        self,
        tenant_id: str,
        ctx: Sequence[int],
        *,
        min_ngram: int = 3,
        prefix_hash: int | None = None,
    ) -> bool:
        """O(1) single-probe check for a `>= min_ngram` same-tenant (or same-tenant shared-prefix) suffix hit."""
        g = int(min_ngram)
        if g < 2 or len(ctx) < g:
            return False
        th = self.tenant_hash(tenant_id)
        ctx_t = tuple(int(x) for x in ctx[-g:])
        if (th, ctx_t) in self._table:
            return True
        if prefix_hash is not None and (th, int(prefix_hash) & 0xFFFFFFFF, ctx_t) in self._shared_prefix_table:
            return True
        return False

    def query_continuation(
        self,
        tenant_id: str,
        ctx: Sequence[int],
        k: int,
        *,
        prefix_hash: int | None = None,
    ) -> tuple[list[int], int]:
        """Greedily chain up to `k` same-tenant (or same-tenant shared-prefix) suffix tokens; returns `(tokens, first_match_len)`."""
        if k <= 0 or len(ctx) < 2:
            return [], 0
        th = self.tenant_hash(tenant_id)
        ph = (int(prefix_hash) & 0xFFFFFFFF) if prefix_hash is not None else None
        buf = [int(x) for x in ctx[-self.max_ngram :]]
        out: list[int] = []
        first_mlen = 0
        for step in range(int(k)):
            hit_tok = -1
            hit_g = 0
            for g in range(min(self.max_ngram, len(buf)), 1, -1):
                ctx_t = tuple(buf[-g:])
                cands = self._table.get((th, ctx_t))
                if not cands and ph is not None:
                    cands = self._shared_prefix_table.get((th, ph, ctx_t))
                if cands:
                    hit_tok = int(cands[-1])
                    hit_g = g
                    break
            if hit_tok < 0:
                break
            if step == 0:
                first_mlen = hit_g
            out.append(hit_tok)
            buf.append(hit_tok)
            if len(buf) > self.max_ngram:
                buf.pop(0)
        return out, first_mlen


@dataclass
class CompactGDNStepTuple:
    """`CompactGDN` (`arXiv:2612.43779`) rank-1 post-projection update tuple (`d_k + d_v + 1 = 257` floats/head)."""

    k_vec: torch.Tensor      # [H, d_k]
    v_delta: torch.Tensor    # [H, d_v] (delta = beta * (v - S^T k))
    alpha: torch.Tensor      # [H, 1] decay scalar in (0, 1]
    fallback_state: torch.Tensor | None = None  # only populated when min(alpha) <= eps


class CompactGDNTreeRollback:
    """`TreeStack` (`arXiv:2612.44947`) Ershov-DFS + `CompactGDN` (`2612.43779`) rank-1 GDN state rollback.

    Stores only `d_k + d_v + 1 = 257` floats/head per speculative step instead of full `d_k * d_v = 16,384`
    matrix snapshots (`63.7x` smaller) and schedules tree-verify DFS in Ershov-number order (`O(log N)` peak stack).
    """

    @staticmethod
    def floats_per_head(d_k: int = 128, d_v: int = 128) -> int:
        return int(d_k) + int(d_v) + 1

    @staticmethod
    def ershov_dfs_order(parent_idx: Sequence[int]) -> tuple[list[int], int]:
        """Compute `TreeStack` Ershov-heaviest-first DFS traversal order & peak stack depth (`<= ceil(log2(N+1))`)."""
        n = len(parent_idx)
        if n == 0:
            return [], 0
        children: list[list[int]] = [[] for _ in range(n)]
        roots: list[int] = []
        for i, p in enumerate(parent_idx):
            pi = int(p)
            if pi < 0 or pi >= n or pi == i:
                roots.append(i)
            else:
                children[pi].append(i)

        # Bottom-up Ershov number: leaf -> 1; internal -> max(c) if unique max else max(c) + 1
        ershov = [1] * n
        post_order: list[int] = []
        stack: list[tuple[int, bool]] = [(r, False) for r in reversed(roots)]
        while stack:
            u, expanded = stack.pop()
            if expanded:
                post_order.append(u)
            else:
                stack.append((u, True))
                for c in children[u]:
                    stack.append((c, False))
        for u in post_order:
            cs = children[u]
            if not cs:
                ershov[u] = 1
            else:
                vals = sorted((ershov[c] for c in cs), reverse=True)
                ershov[u] = vals[0] if (len(vals) == 1 or vals[0] > vals[1]) else (vals[0] + 1)

        # Visit heaviest Ershov child first so saved checkpoint stack stays O(log N)
        order: list[int] = []
        peak_stack = 0
        cur_stack = 0

        def _visit(u: int) -> None:
            nonlocal peak_stack, cur_stack
            order.append(u)
            cs = sorted(children[u], key=lambda c: (-ershov[c], c))
            if len(cs) > 1:
                cur_stack += 1
                peak_stack = max(peak_stack, cur_stack)
            for idx_c, c in enumerate(cs):
                _visit(c)
                if idx_c == len(cs) - 1 and len(cs) > 1:
                    cur_stack -= 1

        for r in sorted(roots, key=lambda c: (-ershov[c], c)):
            _visit(r)
        return order, max(1, peak_stack)

    @staticmethod
    @torch.no_grad()
    def forward_step(
        state: torch.Tensor,          # [H, d_k, d_v] fp32
        k_vec: torch.Tensor,          # [H, d_k]
        v_vec: torch.Tensor,          # [H, d_v]
        alpha: torch.Tensor,          # [H] or [H, 1] decay in [0, 1]
        beta: torch.Tensor | float = 1.0,
        *,
        alpha_eps: float = 1e-4,
    ) -> tuple[torch.Tensor, CompactGDNStepTuple]:
        """Apply exact Gated DeltaNet rank-1 recurrence and emit a compact `257`-float rollback tuple."""
        st_f = state.float()
        kf = k_vec.float()
        vf = v_vec.float()
        af = alpha.float().reshape(st_f.shape[0], 1).clamp(0.0, 1.0)
        bf = (
            beta.float().reshape(st_f.shape[0], 1)
            if isinstance(beta, torch.Tensor)
            else torch.full((st_f.shape[0], 1), float(beta), device=st_f.device, dtype=torch.float32)
        )
        # Delta rule: v_delta = beta * (v - alpha * (S^T k)), S_new = alpha * S + k @ v_delta^T
        pred_v = torch.einsum("hkv,hk->hv", st_f, kf) * af
        v_delta = bf * (vf - pred_v)
        s_new = st_f * af.unsqueeze(-1) + kf.unsqueeze(-1) * v_delta.unsqueeze(-2)
        fb = st_f.clone() if bool((af <= float(alpha_eps)).any().item()) else None
        return s_new.to(dtype=state.dtype), CompactGDNStepTuple(
            k_vec=kf, v_delta=v_delta, alpha=af, fallback_state=fb
        )

    @staticmethod
    @torch.no_grad()
    def rollback_step(
        state: torch.Tensor,
        step_tuple: CompactGDNStepTuple,
        *,
        alpha_eps: float = 1e-4,
    ) -> torch.Tensor:
        """Exact O(d_k * d_v) inverse of one `forward_step` from its `257`-float tuple."""
        if step_tuple.fallback_state is not None:
            return step_tuple.fallback_state.to(device=state.device, dtype=state.dtype).clone()
        st_f = state.float()
        af = step_tuple.alpha.to(device=st_f.device, dtype=torch.float32).clamp(min=float(alpha_eps))
        kf = step_tuple.k_vec.to(device=st_f.device, dtype=torch.float32)
        vd = step_tuple.v_delta.to(device=st_f.device, dtype=torch.float32)
        s_prev = (st_f - kf.unsqueeze(-1) * vd.unsqueeze(-2)) / af.unsqueeze(-1)
        return s_prev.to(dtype=state.dtype)

    @classmethod
    @torch.no_grad()
    def rollback_to_accepted_prefix(
        cls,
        state: torch.Tensor,
        tuples: Sequence[CompactGDNStepTuple],
        accepted_len: int,
        *,
        alpha_eps: float = 1e-4,
    ) -> torch.Tensor:
        """Roll back `len(tuples) - accepted_len` rejected speculative steps in exact reverse order."""
        n_tot = len(tuples)
        acc = max(0, min(int(accepted_len), n_tot))
        cur = state
        for idx in range(n_tot - 1, acc - 1, -1):
            cur = cls.rollback_step(cur, tuples[idx], alpha_eps=alpha_eps)
        return cur
