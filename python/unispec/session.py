"""Engine-Agnostic Core Runtime for UniSpec (`UniSpecSession`).

Zero imports from `vllm`, `sglang`, or `llama_cpp`. Any inference engine (vLLM V1, SGLang,
HuggingFace/PyTorch, llama.cpp Python bindings, custom servers) plugs into the exact same
`UniSpecSession` via four minimal calls:
  1. `session.mount(tokenizer, lm_head_weight, ...)`
  2. `session.observe_verified(req_id, token_ids, hidden_states=..., tenant_id=..., lora_id=...)`
  3. `proposal = session.propose(req_id, k_max=4, ...)`
  4. `session.finish_request(req_id, tenant_id=..., lora_id=...)`

Self-Learning Over Usage (Pillar 2):
  - **Tier-1 (`ProbabilisticSuffixMemory`):** Strict `(tenant_id, lora_id)`-isolated empirical
    continuation counts `p_T1(next | prefix) = count(prefix, next) / (count(prefix) + lambda(L))`
    with depth-calibrated Dirichlet smoothing. Overrides Tier-2 strictly when Tier-1 expected
    survival exceeds Tier-2 expected survival, preserving `tau(T1 + T2) >= max(tau(T1), tau(T2))`.
  - **Tier-2 (`OnlineRidgeProjector`):** Closed-form Bayesian ridge update on `W_proj` (`Pi_in`)
    from each step's free verified `(h_{t-1}, verified_next_tokens)` pairs, anchored at the
    cold-start analytical prior `Pi_in^(0)` (zero autograd, ~2 ms Cholesky refresh, tracks
    unbiased pre-update held-out `R^2_live` for exact Wiener MMSE gain scaling).
  - **Tier-2 Optional Byte-Head Residual (`OnlineByteHeadAdapter`):** Lightweight rank-16 residual
    adapter on `ByteHorizonHeader`'s 272-byte output head (`8.4K` params, zero-initialized so
    cold start is bit-exact), adapting to novel target/domain byte distributions online.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from unispec.models.anchor_frame import ANCHOR_FRAME_DIM, AnchorFrame
from unispec.models.byte_horizon import ByteHorizonHeader, CTRL_PAD
from unispec.models.online_causal_head import (
    OnlineCausalDraftTrainer,
    OnlineCausalHeadConfig,
    OnlineRoPECausalDraftHead,
)
from unispec.models.gpu_bpe import (
    UniversalGpuSegmenter,
    get_decodable_text_token_mask,
    map_prefix_cone_to_tokenizer,
    project_hidden_whitened_direct,
    solve_prefix_cone_mount_bridge,
)
from unispec.roofline import RooflineKSelector
from unispec.runtime_guards import fetch_verified_hub_artifact


def make_tenant_lora_key(tenant_id: int = 1, lora_id: int = 0) -> int:
    """Composite 64-bit isolation key for `(tenant_id, lora_id)`."""
    t_id = max(0, int(tenant_id))
    l_id = max(0, int(lora_id))
    if l_id == 0:
        return t_id
    return ((t_id & 0xFFFFFFFF) << 32) | (l_id & 0xFFFFFFFF)


@dataclass
class ProposalResult:
    """Engine-agnostic draft proposal returned by `UniSpecSession.propose()`."""

    draft_token_ids: list[int]
    survival_probs: list[float]
    source: str  # "tier1" | "tier2" | "hybrid" | "none"
    t1_expected_gain: float = 0.0
    t2_expected_gain: float = 0.0
    t1_match_len: int = 0
    t1_draft_ids: list[int] = field(default_factory=list)
    t2_draft_ids: list[int] = field(default_factory=list)
    k_star: int = 0
    expected_speedup: float = 1.0
    tree_branches: list[list[int]] = field(default_factory=list)


class ProbabilisticSuffixMemory:
    """Tenant+LoRA-isolated empirical suffix continuation table with exact count-based confidence.

    Maintains per-`(tenant_id, lora_id)` suffix n-gram counts for depths `L = 1..max_depth`
    plus active-request context counts. Computes Dirichlet-smoothed continuation probabilities:

        p_T1(d | ctx) = count(ctx, d) / (count(ctx) + lambda(L))

    Depth-calibrated pseudocounts `lambda(L)` ensure a noisy 1-time 1-token coincidence gets
    `1 / (1 + 4.0) = 0.20` (never overriding confident Tier-2 predictions), whereas recurring
    domain patterns (`count -> 20+`) or exact deep repeats (`L >= 3`) smoothly approach `0.90+`.
    """

    DEFAULT_DEPTH_LAMBDA: dict[int, float] = {
        1: 4.0,
        2: 2.0,
        3: 1.0,
        4: 0.5,
        5: 0.25,
    }

    def __init__(
        self,
        *,
        max_depth: int = 6,
        min_corpus_depth: int = 3,
        min_corpus_count: int = 2,
        max_entries_per_tenant: int = 250_000,
    ) -> None:
        self.max_depth = max(1, int(max_depth))
        self.min_corpus_depth = max(1, min(self.max_depth, int(min_corpus_depth)))
        self.min_corpus_count = max(1, int(min_corpus_count))
        self.max_entries_per_tenant = int(max_entries_per_tenant)
        # tenant_lora_key -> depth L -> prefix tuple[int, ...] -> Counter[next_tok]
        self._tables: dict[int, list[dict[tuple[int, ...], Counter[int]]]] = {}
        self._total_ingested: dict[int, int] = defaultdict(int)
        # Per-key incremental bigram inverted position index for O(1) full-context (256K+) active suffix matching.
        self._active_pos_index: dict[int, dict[tuple[int, int], list[int]]] = {}
        self._active_indexed_len: dict[int, int] = {}
        self._active_sig: dict[int, tuple[int, ...]] = {}
        self._max_occ_per_bigram: int = 128

    def _get_table(self, key: int) -> list[dict[tuple[int, ...], Counter[int]]]:
        tbl = self._tables.get(key)
        if tbl is None:
            tbl = [{} for _ in range(self.max_depth + 1)]
            self._tables[key] = tbl
        return tbl

    def _lambda_for_depth(self, depth: int) -> float:
        if depth <= 1:
            return self.DEFAULT_DEPTH_LAMBDA[1]
        if depth == 2:
            return self.DEFAULT_DEPTH_LAMBDA[2]
        if depth == 3:
            return self.DEFAULT_DEPTH_LAMBDA[3]
        if depth == 4:
            return self.DEFAULT_DEPTH_LAMBDA[4]
        return self.DEFAULT_DEPTH_LAMBDA[5]

    def reset_tenant(self, tenant_lora_key: int) -> None:
        k = int(tenant_lora_key)
        self._tables.pop(k, None)
        self._total_ingested.pop(k, None)
        self._active_pos_index.pop(k, None)
        self._active_indexed_len.pop(k, None)
        self._active_sig.pop(k, None)

    def reset_all(self) -> None:
        self._tables.clear()
        self._total_ingested.clear()
        self._active_pos_index.clear()
        self._active_indexed_len.clear()
        self._active_sig.clear()

    def observe_tokens(self, tenant_lora_key: int, tokens: Sequence[int], *, start_pos: int = 1) -> int:
        """Incrementally ingest verified tokens `[start_pos .. len(tokens)-1]` into empirical counts."""
        n = len(tokens)
        if n < 2:
            return 0
        key = int(tenant_lora_key)
        tbl = self._get_table(key)
        added = 0
        lo = max(1, int(start_pos))
        for pos in range(lo, n):
            nxt = int(tokens[pos])
            max_l = min(self.max_depth, pos)
            for L in range(self.min_corpus_depth, max_l + 1):
                pref = tuple(int(tokens[i]) for i in range(pos - L, pos))
                cnt = tbl[L].get(pref)
                if cnt is None:
                    if len(tbl[L]) >= self.max_entries_per_tenant:
                        continue
                    cnt = Counter()
                    tbl[L][pref] = cnt
                cnt[nxt] += 1
            added += 1
        self._total_ingested[key] += added
        return added

    def _query_one_step(
        self,
        tenant_lora_key: int,
        history: Sequence[int],
        active_window: Sequence[int] | None = None,
    ) -> tuple[int | None, float, int]:
        """Return `(best_next_tok, empirical_prob, match_depth)` combining tenant corpus counts
        and exact active-request repeats (highest smoothed probability wins)."""
        n = len(history)
        if n == 0:
            return None, 0.0, 0
        tbl = self._tables.get(int(tenant_lora_key))

        best_tok: int | None = None
        best_prob: float = 0.0
        best_depth: int = 0

        # 1. Cross-request empirical counts scored with a pessimistic Beta-Dirichlet Lower Credible Bound
        # (90% one-sided credible bound, z = 1.28): low-count (n = 1..3) cross-request coincidences have
        # wide posterior variance and naturally yield to strong ByteHorizon T2 rollouts, while high-count
        # repeated idioms tighten around their empirical frequency with zero hard count cutoffs!
        if tbl is not None and n >= self.min_corpus_depth:
            max_l = min(self.max_depth, n)
            z_lcb = 1.28
            for L in range(max_l, self.min_corpus_depth - 1, -1):
                pref = tuple(int(history[i]) for i in range(n - L, n))
                cnt = tbl[L].get(pref)
                if not cnt:
                    continue
                total = sum(cnt.values())
                if total < self.min_corpus_count:
                    continue
                tok, top_c = cnt.most_common(1)[0]
                alpha = float(top_c) + 0.5
                beta = float(total - top_c) + self._lambda_for_depth(L)
                denom = alpha + beta
                mu = alpha / denom
                std = math.sqrt(max(0.0, mu * (1.0 - mu) / (denom + 1.0)))
                prob = max(0.0, mu - z_lcb * std)
                if prob > best_prob or (prob == best_prob and L > best_depth):
                    best_tok = int(tok)
                    best_prob = prob
                    best_depth = L

        # 2. Intra-request active-context match (reserves 2-token matches strictly for the active window!)
        if active_window is not None and len(active_window) >= 4:
            aw = active_window
            m = len(aw)
            last_t = int(history[-1])
            best_act_l = 0
            best_act_nxt: int | None = None
            scan_start = max(0, m - 2048)
            for p in range(m - 2, scan_start - 1, -1):
                if int(aw[p]) != last_t:
                    continue
                L = 1
                max_back = min(32, p + 1, n)
                while L < max_back and int(aw[p - L]) == int(history[n - 1 - L]):
                    L += 1
                if L >= 2 and L > best_act_l:
                    best_act_l = L
                    best_act_nxt = int(aw[p + 1])
            if best_act_nxt is not None:
                act_prob = float(best_act_l - 1) / (float(best_act_l) + 4.0)
                if act_prob > best_prob:
                    best_tok = best_act_nxt
                    best_prob = act_prob
                    best_depth = best_act_l

        return best_tok, best_prob, best_depth

    def _sync_active_index(self, tenant_lora_key: int, history: Sequence[int]) -> dict[tuple[int, int], list[int]]:
        """Incrementally maintain a bigram (t_{p-1}, t_p)->positions index over full active history (256K+)."""
        key = int(tenant_lora_key)
        n = len(history)
        target_end = max(0, n - 1)  # index end-positions 1 .. n-2 (position n-1 is query end)
        prev_len = self._active_indexed_len.get(key, 0)
        prev_sig = self._active_sig.get(key)
        sig_head = tuple(int(history[i]) for i in range(min(4, target_end)))
        same_prefix = (
            prev_sig is not None
            and target_end >= prev_len
            and prev_len > 0
            and prev_sig[:4] == sig_head
            and int(history[prev_len - 1]) == prev_sig[-1]
        )
        if not same_prefix:
            idx: dict[tuple[int, int], list[int]] = {}
            start = 1
        else:
            idx = self._active_pos_index[key]
            start = max(1, prev_len)

        cap = self._max_occ_per_bigram
        for p in range(start, target_end):
            bg = (int(history[p - 1]), int(history[p]))
            lst = idx.get(bg)
            if lst is None:
                idx[bg] = [p]
            else:
                lst.append(p)
                if len(lst) > cap * 2:
                    del lst[:-cap]

        self._active_pos_index[key] = idx
        self._active_indexed_len[key] = target_end
        if target_end > 0:
            self._active_sig[key] = sig_head + (int(history[target_end - 1]),)
        else:
            self._active_sig[key] = ()
        return idx

    def _find_active_match_chain(
        self,
        history: Sequence[int],
        *,
        k_max: int,
        tenant_lora_key: int | None = None,
    ) -> tuple[list[int], list[float], int]:
        """Find deepest verbatim intra-request active match (`L >= 2`, reserved for active window)
        and roll out up to `k_max` continuation tokens in O(occ(last_bigram)) across full 256K+ context."""
        n = len(history)
        if n < 4 or k_max <= 0:
            return [], [], 0
        last_t = int(history[-1])
        best_l = 0
        best_p = -1
        if tenant_lora_key is not None:
            pos_idx = self._sync_active_index(tenant_lora_key, history)
            occ = pos_idx.get((int(history[-2]), last_t))
            if occ:
                cap = self._max_occ_per_bigram
                checked = 0
                for p in reversed(occ):
                    if p >= n - 1:
                        continue
                    L = 2
                    max_back = min(32, p + 1, n)
                    while L < max_back and int(history[p - L]) == int(history[n - 1 - L]):
                        L += 1
                    if L > best_l:
                        best_l = L
                        best_p = p
                        if best_l >= 32:
                            break
                    checked += 1
                    if checked >= cap:
                        break
        else:
            scan_start = max(0, n - 16384)
            for p in range(n - 2, scan_start - 1, -1):
                if int(history[p]) != last_t:
                    continue
                L = 1
                max_back = min(32, p + 1, n)
                while L < max_back and int(history[p - L]) == int(history[n - 1 - L]):
                    L += 1
                if L >= 2 and L > best_l:
                    best_l = L
                    best_p = p
        if best_p < 0:
            return [], [], 0
        # Length-calibrated intra-request copy survival (SuffixDecoding contract: accidental collision
        # probability scales as |x| / V^L, NOT corpus count-LCB! At L >= 3 inside x || o, verbatim
        # prompt/tool copies carry high survival across all K=8 slots even when count == 1!)
        if best_l == 2:
            step_p = 1.0 / 6.0  # Conservative L=2 (avoids 2-token accidental collision overrides)
        elif best_l == 3:
            step_p = 0.85       # Exact 3-token intra-prompt match (accidental collision ~ |x|/V^3 < 1e-12!)
        elif best_l == 4:
            step_p = 0.90
        else:
            step_p = min(0.96, 0.90 + 0.015 * float(best_l - 4))
        drafts: list[int] = []
        survs: list[float] = []
        cum = 1.0
        for s in range(int(k_max)):
            idx = best_p + 1 + s
            if idx >= n:
                break
            cum *= step_p
            drafts.append(int(history[idx]))
            survs.append(cum)
        return drafts, survs, best_l

    def propose(
        self,
        tenant_lora_key: int,
        history: Sequence[int],
        *,
        k_max: int = 4,
    ) -> tuple[list[int], list[float], int]:
        """Roll out up to `k_max` draft tokens with cumulative survival probabilities `S(j) = prod p_i`."""
        if not history or k_max <= 0:
            return [], [], 0
        ctx = list(int(x) for x in history[-64:])
        drafts: list[int] = []
        survs: list[float] = []
        cum_p = 1.0
        first_depth = 0
        for step in range(int(k_max)):
            tok, prob, depth = self._query_one_step(tenant_lora_key, ctx, active_window=None)
            if tok is None or prob <= 0.0:
                break
            if step == 0:
                first_depth = depth
            cum_p *= prob
            drafts.append(tok)
            survs.append(cum_p)
            ctx.append(tok)

        act_d, act_s, act_l = self._find_active_match_chain(history, k_max=k_max, tenant_lora_key=tenant_lora_key)
        if sum(act_s) > sum(survs):
            return act_d, act_s, act_l
        return drafts, survs, first_depth


class OnlineRidgeProjector:
    """Closed-form Bayesian online ridge self-learner for `W_proj` (`Pi_in: [512, d_T]`).

    Maps each target hidden state `h_t` to the exact canonical 512-d PMI semantic target
    `u_t = RMSNorm(0.75 * U_A[anc(tok_{t+1})] + 0.25 * U_A[anc(tok_{t+2})])` observed from
    verified target rollouts. Anchored to the analytical cold-start prior `Pi_in^(0)` so:
      - At `N = 0` tokens: bit-identical to cold-start `Pi_in^(0)`.
      - As verified tokens `N` accumulate: Cholesky solve monotonically improves live `R^2_live`
        on the target model's true hidden covariance without autograd or instability.
    """

    def __init__(
        self,
        pi_in_prior: torch.Tensor | None,  # [512, d_T] from lm_head lstsq, or None on black-box mounts (W_0 = 0)
        u_anchors: torch.Tensor,           # [M, 512] unit-RMS PMI basis
        tok_to_anchor: torch.Tensor,       # [V] int32 mapping vocab token -> anchor idx (-1 if unmapped)
        *,
        hidden_size: int | None = None,
        r2_prior: float = 0.4,
        prior_strength: float = 64.0,
        forget_factor: float = 0.995,
        refresh_every_tokens: int = 256,
        device: torch.device | str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.dim_out = int(u_anchors.shape[-1])
        if pi_in_prior is not None:
            raw_prior = pi_in_prior.detach().to(device=self.device, dtype=torch.float32).contiguous()
            self.dim_out, self.dim_in = int(raw_prior.shape[0]), int(raw_prior.shape[1])
            # Scale-match W_0 to unit-RMS output coordinates on unit-RMS H_n:
            # E[||(W_0 h)||^2 / dim_out] = ||W_0||_F^2 / dim_out -> normalize ||W_0||_F = sqrt(dim_out)
            # so W_0 sits on the exact same O(1) scale as S_hu = H_n^T U_v (never 300x lm_head norm!).
            frob = float(raw_prior.norm().item())
            if frob > 1e-6:
                self.pi_in_prior = (raw_prior * (math.sqrt(float(self.dim_out)) / frob)).contiguous()
            else:
                self.pi_in_prior = torch.zeros_like(raw_prior)
            self.has_lm_head_prior: bool = True
        else:
            assert hidden_size is not None and int(hidden_size) > 0, "hidden_size required when pi_in_prior is None"
            self.dim_in = int(hidden_size)
            self.pi_in_prior = torch.zeros((self.dim_out, self.dim_in), dtype=torch.float32, device=self.device)
            self.has_lm_head_prior = False
        self.pi_in = self.pi_in_prior.clone()  # [512, d_T]
        self.u_anchors = F.rms_norm(
            u_anchors.detach().to(device=self.device, dtype=torch.float32), (self.dim_out,), eps=1e-6
        )
        self.tok_to_anchor = tok_to_anchor.detach().to(device=self.device, dtype=torch.long)

        self.prior_strength = float(prior_strength)
        self.forget_factor = float(forget_factor)
        self.refresh_every_tokens = max(16, int(refresh_every_tokens))

        # Sufficient statistics in FP32: S_hh [d_T, d_T], S_hu [d_T, 512]
        self._s_hh = torch.zeros((self.dim_in, self.dim_in), dtype=torch.float32, device=self.device)
        self._s_hu = torch.zeros((self.dim_in, self.dim_out), dtype=torch.float32, device=self.device)
        self._eye = torch.eye(self.dim_in, dtype=torch.float32, device=self.device)
        self.tokens_observed: int = 0
        self._pending_tokens: int = 0
        self.num_refreshes: int = 0

        # Track unbiased pre-update R^2_live AND strict unseen-sequence held-out R^2
        self.r2_prior: float = max(0.0, min(1.0, float(r2_prior)))
        self.r2_live: float = self.r2_prior
        self.r2_heldout: float = self.r2_prior
        self._seen_seq_hashes: set[int] = set()
        self.r2_history: list[float] = []
        self._scale_rms: float = 1.0  # normalizes H scale for well-conditioned ridge prior
        # Empirical Bayesian utility `CE(zero_h) - CE(real_h)` on verified target bytes:
        # `real_h` is weighted by `posterior_r2()` iff it actually reduces next-byte cross-entropy!
        self.ce_utility: float = 0.0

    def posterior_r2(self) -> float:
        """Natural Bayesian posterior SNR attenuation gated by empirical byte cross-entropy utility.

        Returns `0.0` at cold start (`N = 0`) or whenever projected `real_h` does not reduce
        verified next-byte cross-entropy (`ce_utility <= 0.0`, e.g. static-PMI checkpoints),
        eliminating all manual `gamma*` switches and arbitrary `r2_out` thresholds.
        """
        if self.tokens_observed <= 0 or self.ce_utility <= 0.0:
            return 0.0
        dof_weight = float(self.tokens_observed) / float(self.tokens_observed + 4 * self.dim_in)
        return max(0.0, min(1.0, float(self.r2_heldout) * dof_weight))

    def project(self, h: torch.Tensor, *, use_wiener: bool = True) -> torch.Tensor:
        """Project raw target hidden states `[..., d_T]` -> `[..., 512]` with Bayesian posterior SNR scaling."""
        r2_arg = self.posterior_r2() if use_wiener else None
        h_n = F.rms_norm(h.to(device=self.device, dtype=torch.float32), (self.dim_in,), eps=1e-6)
        return project_hidden_whitened_direct(h_n, pi_in=self.pi_in, r2_out=r2_arg)

    @torch.inference_mode()
    def observe_verified_sequence(
        self,
        hidden_states: torch.Tensor,   # [L, d_T]
        next_token_ids: torch.Tensor,  # [L] verified token predicted at each h_t
        *,
        next2_token_ids: torch.Tensor | None = None,
        auto_refresh: bool = True,
    ) -> float | None:
        """Fold verified `(h_t, next_tok_t)` pairs into `(S_hh, S_hu)` and return pre-update R^2."""
        if hidden_states.ndim != 2 or hidden_states.shape[0] < 2:
            return None
        L = min(int(hidden_states.shape[0]), int(next_token_ids.shape[0]))
        H = hidden_states[:L].detach().to(device=self.device, dtype=torch.float32)
        v_lim = int(self.tok_to_anchor.shape[0]) - 1
        t1 = next_token_ids[:L].detach().to(device=self.device, dtype=torch.long).clamp(0, v_lim)
        a1 = self.tok_to_anchor[t1]
        valid = a1 >= 0
        if int(valid.sum().item()) < 2:
            return None

        H_v = H[valid]
        u1 = self.u_anchors[a1[valid]]
        if next2_token_ids is not None and int(next2_token_ids.shape[0]) >= L:
            t2 = next2_token_ids[:L].detach().to(device=self.device, dtype=torch.long).clamp(0, v_lim)[valid]
            a2 = self.tok_to_anchor[t2]
            has2 = (a2 >= 0).unsqueeze(-1)
            u2 = self.u_anchors[a2.clamp(min=0)]
            U_v = torch.where(has2, F.rms_norm(0.75 * u1 + 0.25 * u2, (self.dim_out,), eps=1e-6), u1)
        else:
            U_v = u1

        # Normalize each hidden vector to unit RMS (outlier-safe across Qwen/Gemma/Llama/LFM3!)
        H_n = F.rms_norm(H_v, (self.dim_in,), eps=1e-6)
        if not torch.isfinite(H_n).all():
            return None

        # Measure unbiased pre-update R^2 on this fresh batch BEFORE updating S_hh/S_hu!
        pred = F.rms_norm(F.linear(H_n, self.pi_in), (self.dim_out,), eps=1e-6)
        cos = (pred * U_v).mean(dim=-1)  # both unit-RMS -> dot/512 = cosine similarity!
        batch_r2 = float(cos.clamp(min=0.0).pow(2).mean().item())
        seq_sig = hash(tuple(int(x) for x in t1[:16].detach().cpu().tolist()))
        is_unseen = seq_sig not in self._seen_seq_hashes
        if is_unseen:
            if len(self._seen_seq_hashes) >= 65_536:
                self._seen_seq_hashes.clear()
            self._seen_seq_hashes.add(seq_sig)
        if self.tokens_observed == 0:
            self.r2_live = batch_r2
            self.r2_heldout = batch_r2
        else:
            self.r2_live = 0.85 * self.r2_live + 0.15 * batch_r2
            if is_unseen:
                self.r2_heldout = 0.85 * self.r2_heldout + 0.15 * batch_r2
        self.r2_history.append(batch_r2)

        # Accumulate sufficient statistics in unit-RMS coordinates
        self._s_hh.addmm_(H_n.T, H_n)
        self._s_hu.addmm_(H_n.T, U_v)
        n_v = int(H_n.shape[0])
        self.tokens_observed += n_v
        self._pending_tokens += n_v

        if auto_refresh and self._pending_tokens >= self.refresh_every_tokens:
            self.refresh()
        return batch_r2

    @torch.inference_mode()
    def refresh(self) -> None:
        """Closed-form Bayesian residual ridge update on top of scale-matched `W_0 = pi_in_prior`:

            W_post = W_0 + [(S_hh + lam * I)^{-1} (S_hu - S_hh @ W_0^T)]^T

        Fits strictly the residual `Y - H W_0^T` (falling back to `W_0 = 0` on black-box mounts),
        keeping cold start anchored at `W_0` without unscaled `lm_head` norm distortion (~1-2 ms on GPU).
        """
        if self.tokens_observed <= 0:
            return
        lam = float(self.prior_strength)
        w0_t = self.pi_in_prior.T  # [d_T, 512]
        A = self._s_hh + lam * self._eye
        # Residual sufficient statistic: H^T (Y - H W_0^T) = S_hu - S_hh @ W_0^T
        B_res = self._s_hu - (self._s_hh @ w0_t)
        try:
            L_chol = torch.linalg.cholesky(A)
            dW_t = torch.cholesky_solve(B_res, L_chol)  # [d_T, 512]
        except RuntimeError:
            dW_t = torch.linalg.solve(A + 1e-3 * self._eye, B_res)
        self.pi_in = (w0_t + dW_t).T.contiguous()
        self._s_hh.mul_(self.forget_factor)
        self._s_hu.mul_(self.forget_factor)
        self._pending_tokens = 0
        self.num_refreshes += 1


class OnlineByteHeadAdapter(nn.Module):
    """Lightweight dual zero-latency-foldable residual adapter on `ByteHorizonHeader`'s decoder:
      1. `byte_head` (`[dec_dim -> rank -> vocab_size]` + `bias_delta`)
      2. `z_to_dec` (`[slot_dim -> z_rank -> dec_dim]`, steers the 20-byte GRU trajectory!)

    Zero-initialized (`up = 0, z_up = 0, bias_delta = 0`) so cold-start output is bit-exact with
    Stage-0/Stage-1 pre-feed. Because BOTH residuals are purely linear, their learned deltas fold
    directly into `header.z_to_dec.weight` and `header.byte_head.weight/.bias` with **0.00 us
    inference latency overhead** inside the fused Triton `beam=1` and `beam=4` kernels!
    """

    def __init__(
        self,
        dec_dim: int = 256,
        vocab_size: int = 272,
        slot_dim: int = 512,
        rank: int = 32,
        z_rank: int = 16,
        lr: float = 2.5e-3,
        max_rel_norm: float = 0.30,
        max_bias_delta: float = 1.0,
        kl_anchor_weight: float = 0.12,
    ) -> None:
        super().__init__()
        self.down = nn.Linear(dec_dim, rank, bias=False)
        self.up = nn.Linear(rank, vocab_size, bias=False)
        self.bias_delta = nn.Parameter(torch.zeros(vocab_size))
        self.z_down = nn.Linear(slot_dim, z_rank, bias=False)
        self.z_up = nn.Linear(z_rank, dec_dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)
        nn.init.normal_(self.z_down.weight, std=0.02)
        nn.init.zeros_(self.z_up.weight)
        self.scale = 1.0 / math.sqrt(float(rank))
        self.z_scale = 1.0 / math.sqrt(float(z_rank))
        self.max_rel_norm = float(max_rel_norm)
        self.max_bias_delta = float(max_bias_delta)
        self.kl_anchor_weight = float(kl_anchor_weight)
        self._opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=0.05)
        self.steps: int = 0
        self.ce_history: list[float] = []

    def forward(self, dec_h: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(dec_h)) * self.scale + self.bias_delta

    def forward_z(self, slot_h: torch.Tensor) -> torch.Tensor:
        return self.z_up(self.z_down(slot_h)) * self.z_scale

    @torch.inference_mode()
    def delta_weight(self) -> torch.Tensor:
        return (self.up.weight.detach().float() @ self.down.weight.detach().float()) * self.scale

    @torch.inference_mode()
    def delta_z_weight(self) -> torch.Tensor:
        return (self.z_up.weight.detach().float() @ self.z_down.weight.detach().float()) * self.z_scale

    @torch.inference_mode()
    def fold_into_linear(
        self,
        byte_head: nn.Linear,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
    ) -> None:
        """Fold rank-32 weight + bias residual directly into `byte_head` under a Frobenius trust region."""
        dw = self.delta_weight().to(device=base_weight.device, dtype=torch.float32)
        bw = base_weight.float()
        bw_norm = float(bw.norm().item())
        dw_norm = float(dw.norm().item())
        if bw_norm > 0.0 and dw_norm > self.max_rel_norm * bw_norm:
            dw = dw * (self.max_rel_norm * bw_norm / max(dw_norm, 1e-8))
        byte_head.weight.copy_((bw + dw).to(dtype=byte_head.weight.dtype))
        if byte_head.bias is not None and base_bias is not None:
            db = self.bias_delta.detach().to(device=base_bias.device, dtype=torch.float32).clamp(
                -self.max_bias_delta, self.max_bias_delta
            )
            byte_head.bias.copy_((base_bias.float() + db).to(dtype=byte_head.bias.dtype))

    @torch.inference_mode()
    def fold_into_z_to_dec(
        self,
        z_to_dec: nn.Linear,
        base_z_weight: torch.Tensor,
        base_z_bias: torch.Tensor | None,
    ) -> None:
        """Fold rank-16 `z_to_dec` residual directly into `header.z_to_dec` under a Frobenius trust region."""
        dz = self.delta_z_weight().to(device=base_z_weight.device, dtype=torch.float32)
        bz = base_z_weight.float()
        bz_norm = float(bz.norm().item())
        dz_norm = float(dz.norm().item())
        if bz_norm > 0.0 and dz_norm > self.max_rel_norm * bz_norm:
            dz = dz * (self.max_rel_norm * bz_norm / max(dz_norm, 1e-8))
        z_to_dec.weight.copy_((bz + dz).to(dtype=z_to_dec.weight.dtype))
        if z_to_dec.bias is not None and base_z_bias is not None:
            z_to_dec.bias.copy_(base_z_bias)

    def update_from_slot_context(
        self,
        header: ByteHorizonHeader,
        slot_h: torch.Tensor,
        h0_base: torch.Tensor,
        ring_bytes: torch.Tensor,
        target_bytes: torch.Tensor,
        *,
        base_z_weight: torch.Tensor,
        base_z_bias: torch.Tensor | None,
        base_head_weight: torch.Tensor,
        base_head_bias: torch.Tensor | None,
    ) -> float:
        """One KL-anchored gradient step updating BOTH `z_to_dec` and `byte_head` residuals through the
        tiny frozen 256-dim GRU (zero backbone autograd, <2 ms on GPU, 0 us inference overhead after fold!)."""
        with torch.inference_mode(False), torch.enable_grad():
            sh = slot_h.detach().clone().float()
            h0 = h0_base.detach().clone().float()
            rb = ring_bytes.detach().clone().long()
            tb = target_bytes.detach().clone().long()
            bz_w = base_z_weight.detach().clone().float()
            bz_b = base_z_bias.detach().clone().float() if base_z_bias is not None else None
            bh_w = base_head_weight.detach().clone().float()
            bh_b = base_head_bias.detach().clone().float() if base_head_bias is not None else None

            prev_tb = torch.where(tb[:, :-1] == CTRL_PAD, torch.zeros_like(tb[:, :-1]), tb[:, :-1])
            prev_bytes = torch.cat([rb[:, -1:], prev_tb], dim=1).clamp(0, header.cfg.vocab_size - 1)
            with torch.no_grad():
                prev_emb = header.dec_byte_emb(prev_bytes).detach().float()
                w_ih = header.dec_gru.weight_ih_l0.detach().float()
                w_hh = header.dec_gru.weight_hh_l0.detach().float()
                b_ih = header.dec_gru.bias_ih_l0.detach().float()
                b_hh = header.dec_gru.bias_hh_l0.detach().float()
                norm_w = header.dec_norm.weight.detach().float()
                eps = float(header.cfg.rms_norm_eps)

                def _run_gru_norm(z_seq: torch.Tensor) -> torch.Tensor:
                    B_g, H_g, _ = z_seq.shape
                    hc = h0
                    outs = []
                    for t in range(H_g):
                        gi = F.linear(torch.cat([z_seq[:, t, :], prev_emb[:, t, :]], dim=-1), w_ih, b_ih)
                        gh = F.linear(hc, w_hh, b_hh)
                        ir, iz, in_ = gi.chunk(3, dim=-1)
                        hr, hz, hn = gh.chunk(3, dim=-1)
                        r = torch.sigmoid(ir + hr)
                        z = torch.sigmoid(iz + hz)
                        n = torch.tanh(in_ + r * hn)
                        hc = (1.0 - z) * n + z * hc
                        outs.append(hc)
                    dec_o = torch.stack(outs, dim=1)
                    inv = torch.rsqrt((dec_o * dec_o).mean(dim=-1, keepdim=True) + eps)
                    return dec_o * inv * norm_w

                z_base = F.linear(sh, bz_w, bz_b)
                base_dec_h = _run_gru_norm(z_base)
                base_logits = F.linear(base_dec_h, bh_w, bh_b)

            self.train()
            self._opt.zero_grad(set_to_none=True)
            z_ad = z_base + self.forward_z(sh)
            # Differentiable GRU rollout over frozen GRU weights (only 16 steps x 256-d!)
            B_g, H_g, _ = z_ad.shape
            hc = h0
            outs = []
            for t in range(H_g):
                gi = F.linear(torch.cat([z_ad[:, t, :], prev_emb[:, t, :]], dim=-1), w_ih, b_ih)
                gh = F.linear(hc, w_hh, b_hh)
                ir, iz, in_ = gi.chunk(3, dim=-1)
                hr, hz, hn = gh.chunk(3, dim=-1)
                r = torch.sigmoid(ir + hr)
                z = torch.sigmoid(iz + hz)
                n = torch.tanh(in_ + r * hn)
                hc = (1.0 - z) * n + z * hc
                outs.append(hc)
            dec_o = torch.stack(outs, dim=1)
            inv = torch.rsqrt((dec_o * dec_o).mean(dim=-1, keepdim=True) + eps)
            dec_h = dec_o * inv * norm_w
            logits = F.linear(dec_h, bh_w, bh_b) + self.forward(dec_h)

            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tb.reshape(-1),
                ignore_index=CTRL_PAD,
            )
            if self.kl_anchor_weight > 0.0:
                valid = tb.reshape(-1) != CTRL_PAD
                if bool(valid.any()):
                    b_flat = base_logits.reshape(-1, base_logits.shape[-1])[valid]
                    l_flat = logits.reshape(-1, logits.shape[-1])[valid]
                    p0 = F.softmax(b_flat, dim=-1)
                    kl_loss = (p0 * (F.log_softmax(b_flat, dim=-1) - F.log_softmax(l_flat, dim=-1))).sum(dim=-1).mean()
                    loss = ce_loss + self.kl_anchor_weight * kl_loss
                else:
                    loss = ce_loss
            else:
                loss = ce_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self._opt.step()
            self.eval()
        self.steps += 1
        lv = float(ce_loss.item())
        self.ce_history.append(lv)
        return lv

    def update_from_dec_hidden(self, dec_h: torch.Tensor, target_bytes: torch.Tensor, base_logits: torch.Tensor) -> float:
        """One KL-anchored residual gradient step on `[N, H, dec_dim]` without touching the frozen backbone.

        Safe to invoke even from inside an outer `@torch.inference_mode()` context (e.g. `UniSpecHFRunner`).
        """
        with torch.inference_mode(False), torch.enable_grad():
            h_in = dec_h.detach().clone().float()
            b_lg = base_logits.detach().clone().float()
            t_in = target_bytes.detach().clone().long()
            self.train()
            self._opt.zero_grad(set_to_none=True)
            delta = self.forward(h_in)
            logits = b_lg + delta
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                t_in.reshape(-1),
                ignore_index=CTRL_PAD,
            )
            if self.kl_anchor_weight > 0.0:
                valid = (t_in.reshape(-1) != CTRL_PAD)
                if bool(valid.any()):
                    p0 = F.softmax(b_lg.reshape(-1, b_lg.shape[-1])[valid], dim=-1)
                    log_p = F.log_softmax(logits.reshape(-1, logits.shape[-1])[valid], dim=-1)
                    log_p0 = F.log_softmax(b_lg.reshape(-1, b_lg.shape[-1])[valid], dim=-1)
                    kl_loss = (p0 * (log_p0 - log_p)).sum(dim=-1).mean()
                    loss = ce_loss + self.kl_anchor_weight * kl_loss
                else:
                    loss = ce_loss
            else:
                loss = ce_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 0.5)
            self._opt.step()
            self.eval()
        self.steps += 1
        lv = float(ce_loss.item())
        self.ce_history.append(lv)
        return lv


# Zero-LLM Pre-Fed Diverse UTF-8 Manifold Anchor Bank (~3 KB raw UTF-8, 0 external files, 0 LLMs).
# Used strictly as a functional KL regularizer inside `OnlineDecoderAdapter` so adapting to a single
# live stream (e.g. 500 Python files) never causes catastrophic forgetting on prose, CJK, or tool calls!
_PREFEED_UTF8_REPLAY_SNIPPETS: tuple[bytes, ...] = (
    # English engineering & general prose
    b"In modern GPU inference servers, single-request autoregressive decoding is strictly memory-bandwidth bound because reading model weights dominates arithmetic latency.",
    b"Paged attention eliminates internal KV-cache fragmentation by mapping logical sequence blocks onto non-contiguous physical pages allocated dynamically during serving.",
    b"The primary advantage of byte-level speculative drafting is vocabulary independence across BPE, SentencePiece, and custom multilingual tokenizers without retraining.",
    b"When batch size grows past the hardware arithmetic ridge point, verifying extra speculative tokens competes directly with matrix multiplication throughput.",
    b"Effective distributed systems separate control-plane coordination from data-plane execution so background updates never stall latency-sensitive request pipelines.",
    b"Careful benchmarking requires measuring both cold-start latency and warm steady-state throughput under identical greedy decoding parity constraints.",
    # CJK multilingual UTF-8 prose & technical text
    "大模型推理中的投机解码通过轻量级草稿模型预测多个候选词元，再由目标模型单次前向验证来提升吞吐量。".encode("utf-8"),
    "在单请求生成场景下，显存带宽通常是主要瓶颈，因此并行验证多个候选词元的额外计算开销几乎可以忽略。".encode("utf-8"),
    "前缀缓存能够复用多轮对话中相同的系统提示词与历史上下文，显著降低首字延迟并减少重复计算。".encode("utf-8"),
    "在线自适应方法应当在保持通用领域预测能力的同时，快速学习当前工作负载的局部语法与词汇分布特征。".encode("utf-8"),
    "多租户推理服务必须严格隔离不同租户的缓存与适配器状态，以防止跨租户信息泄露或性能退化。".encode("utf-8"),
    "日本語と中国語のマルチバイトUTF-8文字でも、バイト単位のモデルなら語彙に依存せず統一的に処理できます。".encode("utf-8"),
    # Structured tool calling, JSON, XML, chat templates, CoT tags
    b"<|im_start|>assistant\n<think>\nThe user wants p99 latency metrics for payments-api over the last 15 minutes. I should call get_metrics.\n</think>\n",
    b"<tool_call>\n{\"name\": \"get_metrics\", \"arguments\": {\"service\": \"payments-api\", \"window_m\": 15}}\n</tool_call>\n",
    b"<|im_start|>assistant\n<think>\nLet's query the billing database to count failed jobs created today using query_sql.\n</think>\n",
    b"{\"tool\": \"query_sql\", \"args\": {\"database\": \"billing\", \"sql\": \"SELECT COUNT(*) FROM jobs WHERE status = 'failed' AND created_at >= CURRENT_DATE;\"}}\n",
    b"<|im_start|>assistant\n<think>\nTo restart the crashlooping pod safely, I will invoke restart_pod with namespace production and pod worker-7.\n</think>\n",
    b"{\"status\": \"ok\", \"items\": [{\"id\": 42, \"latency_ms\": 18.4, \"region\": \"us-east-1\"}, {\"id\": 43, \"latency_ms\": 21.7, \"region\": \"eu-west-1\"}]}\n",
    # Math, markdown, SQL, shell, non-Python syntax
    b"For any sequence of calibrated probabilities p_1, ..., p_K, the expected accepted token length is E[tau(K)] = 1 + sum_{i=1}^K prod_{j=1}^i p_j.\n",
    b"SELECT service_name, percentile_cont(0.99) WITHIN GROUP (ORDER BY duration_ms) AS p99_ms FROM request_logs GROUP BY service_name ORDER BY p99_ms DESC;\n",
    b"curl -sS -H 'Authorization: Bearer token' -H 'Content-Type: application/json' https://api.example.com/v2/status | jq '.healthy'\n",
    b"fn compute_checksum(data: &[u8]) -> u32 { let mut acc: u32 = 2166136261; for &b in data { acc = (acc ^ (b as u32)).wrapping_mul(16777619); } acc }\n",
    b"## Summary\n\n- Zero external dependencies required at runtime.\n- Strictly lossless greedy verification against the target language model.\n",
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nX-RateLimit-Remaining: 119\r\n\r\n",
)


class OnlineDecoderAdapter(nn.Module):
    """Zero-latency online self-learner for `ByteHorizonHeader`'s lightweight 20-byte GRU decoder
    (`z_to_dec` + `dec_init_proj` + `dec_gru` + `byte_head`, ~775K params = 3.9% of header).

    - Frozen 19.7M ByteEncoder + SwiGLU backbone runs once under `torch.inference_mode()` (zero
      backbone autograd).
    - Adapts the FP32 decoder via fused cuDNN GRU (`<1.5 ms/step`) under Dual Functional KL Anchoring
      (on-batch KL + pre-fed diverse UTF-8 manifold replay KL covering prose, CJK, JSON/tool calls,
      SQL, and math — 0 LLMs!) + L2 trust region so it learns target-specific idioms without forgetting.
    - Syncs adapted weights directly into `header` + `header.sync_fused_decoder_head_inplace()` for
      **0.00 us inference latency overhead** and zero CUDA-graph re-capture!
    """

    def __init__(
        self,
        header: ByteHorizonHeader,
        *,
        lr: float = 4.5e-4,
        kl_anchor_weight: float = 0.15,
        global_kl_weight: float = 5.0,
        l2_anchor_weight: float = 0.04,
        max_rel_delta: float = 0.08,
        ema_decay: float = 0.88,
        warmup_steps: int = 12,
    ) -> None:
        super().__init__()
        import copy

        dev = header.byte_head.weight.device
        with torch.inference_mode(False):
            def _clone_normal_mod(mod: nn.Module) -> nn.Module:
                m = copy.deepcopy(mod)
                for name, p in list(m.named_parameters(recurse=False)):
                    setattr(m, name, nn.Parameter(p.detach().clone().to(device=dev, dtype=torch.float32), requires_grad=True))
                for child in m.children():
                    for name, p in list(child.named_parameters(recurse=False)):
                        setattr(child, name, nn.Parameter(p.detach().clone().to(device=dev, dtype=torch.float32), requires_grad=True))
                return m.to(device=dev, dtype=torch.float32)

            self.z_to_dec = _clone_normal_mod(header.z_to_dec)
            self.dec_init_proj = _clone_normal_mod(header.dec_init_proj)
            self.dec_gru = _clone_normal_mod(header.dec_gru)
            self.byte_head = _clone_normal_mod(header.byte_head)
            self.dec_gru.flatten_parameters()
            # Freeze context-blind `byte_head.bias` while letting `z_to_dec`, `dec_init_proj`, `dec_gru`,
            # and `byte_head.weight` adapt under the diverse UTF-8 manifold replay KL anchor!
            if self.byte_head.bias is not None:
                self.byte_head.bias.requires_grad_(False)

            # Frozen cold-start snapshots + Polyak EMA inference shadow weights (zero step-1 shock!)
            self._base_params: list[torch.Tensor] = [p.detach().clone() for p in self.parameters()]
            self._ema_params: list[torch.Tensor] = [p.detach().clone() for p in self.parameters()]
            self._base_z_to_dec = copy.deepcopy(self.z_to_dec).eval()
            self._base_dec_init_proj = copy.deepcopy(self.dec_init_proj).eval()
            self._base_dec_gru = copy.deepcopy(self.dec_gru).eval()
            self._base_byte_head = copy.deepcopy(self.byte_head).eval()
            for mod in (self._base_z_to_dec, self._base_dec_init_proj, self._base_dec_gru, self._base_byte_head):
                for p in mod.parameters():
                    p.requires_grad_(False)
            self._base_dec_gru.flatten_parameters()

        self.base_lr = float(lr)
        self.kl_anchor_weight = float(kl_anchor_weight)
        self.global_kl_weight = float(global_kl_weight)
        self.l2_anchor_weight = float(l2_anchor_weight)
        self.max_rel_delta = float(max_rel_delta)
        self.ema_decay = float(ema_decay)
        self.warmup_steps = max(1, int(warmup_steps))
        self._opt = torch.optim.AdamW([p for p in self.parameters() if p.requires_grad], lr=self.base_lr, weight_decay=0.0)
        self.steps: int = 0
        self.ce_history: list[float] = []

        # Pre-encode the diverse zero-LLM UTF-8 replay manifold ONCE (~10 ms on GPU) for exact
        # functional KL anchoring across prose, CJK, tool calls, JSON, SQL, and math!
        self._anc_sh: torch.Tensor | None = None
        self._anc_hi: torch.Tensor | None = None
        self._anc_prev_emb: torch.Tensor | None = None
        self._anc_p0: torch.Tensor | None = None
        self._anc_log_p0: torch.Tensor | None = None
        if self.global_kl_weight > 0.0:
            self._init_prefeed_replay_anchors(header)

    def _init_prefeed_replay_anchors(self, header: ByteHorizonHeader) -> None:
        with torch.inference_mode(False), torch.no_grad():
            self._init_prefeed_replay_anchors_impl(header)

    def _init_prefeed_replay_anchors_impl(self, header: ByteHorizonHeader) -> None:
        dev = header.byte_head.weight.device
        R = int(header.cfg.ring_bytes)
        H_anc = min(12, int(header.cfg.horizon_bytes))
        if H_anc < 2:
            return
        rows_rb: list[list[int]] = []
        rows_bl: list[int] = []
        rows_prev: list[list[int]] = []
        for raw in _PREFEED_UTF8_REPLAY_SNIPPETS:
            bs = list(raw)
            if len(bs) < 24:
                continue
            for frac in (0.30, 0.55, 0.78):
                split = max(12, min(len(bs) - H_anc - 1, int(len(bs) * frac)))
                # Align split to a UTF-8 character boundary (never mid-continuation byte 0x80..0xBF!)
                while split > 12 and (bs[split] & 0xC0) == 0x80:
                    split -= 1
                if split < 8 or split + H_anc > len(bs):
                    continue
                rows_rb.append(bs[max(0, split - R) : split])
                rows_bl.append(4)
                rows_prev.append(bs[split - 1 : split - 1 + H_anc])
        if not rows_rb:
            return
        B_a = len(rows_rb)
        rb = torch.zeros((B_a, R), dtype=torch.long, device=dev)
        for i, seq in enumerate(rows_rb):
            rb[i, R - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=dev)
        bl_t = torch.tensor(rows_bl, dtype=torch.long, device=dev)
        prev_b = torch.tensor(rows_prev, dtype=torch.long, device=dev).clamp(0, header.cfg.vocab_size - 1)
        sh_a, hi_a = header.encode_frozen_slot_context(rb, None, None, None, bl_t, horizon_bytes=H_anc)
        sh_f = sh_a.detach().float()
        hi_f = hi_a.detach().float()
        prev_emb = header.dec_byte_emb(prev_b).detach().float()
        norm_w = header.dec_norm.weight.detach().float()
        eps = float(header.cfg.rms_norm_eps)
        zb = self._base_z_to_dec(sh_f)
        hb = torch.tanh(self._base_dec_init_proj(hi_f))
        bo, _ = self._base_dec_gru(torch.cat([zb, prev_emb], dim=-1).contiguous(), hb.unsqueeze(0).contiguous())
        bo_n = bo * torch.rsqrt((bo * bo).mean(dim=-1, keepdim=True) + eps) * norm_w
        lg0 = self._base_byte_head(bo_n)
        self._anc_sh = sh_f.clone()
        self._anc_hi = hi_f.clone()
        self._anc_prev_emb = prev_emb.clone()
        self._anc_p0 = F.softmax(lg0, dim=-1).clone()
        self._anc_log_p0 = F.log_softmax(lg0, dim=-1).clone()

    @torch.inference_mode()
    def apply_to_header(
        self,
        header: ByteHorizonHeader,
        *,
        active: bool = True,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Copy Polyak-EMA adapted (or cold-start base) decoder weights into `header` + fused Triton cache
        explicitly on the same CUDA stream as graph replay (zero cross-stream race conditions!)."""
        header_params = (
            list(header.z_to_dec.parameters())
            + list(header.dec_init_proj.parameters())
            + list(header.dec_gru.parameters())
            + list(header.byte_head.parameters())
        )
        src_params = self._ema_params if (active and self.steps > 0) else self._base_params
        dev = header.byte_head.weight.device
        if dev.type == "cuda":
            target_stream = stream if stream is not None else torch.cuda.current_stream(dev)
            with torch.cuda.stream(target_stream):
                for dp, sp in zip(header_params, src_params):
                    dp.copy_(sp.to(device=dp.device, dtype=dp.dtype))
                header.sync_fused_decoder_head_inplace(stream=target_stream)
        else:
            for dp, sp in zip(header_params, src_params):
                dp.copy_(sp.to(device=dp.device, dtype=dp.dtype))
            header.sync_fused_decoder_head_inplace()

    def update_from_slot_context(
        self,
        header: ByteHorizonHeader,
        slot_h: torch.Tensor,
        h0_in: torch.Tensor,
        ring_bytes: torch.Tensor,
        target_bytes: torch.Tensor,
    ) -> float:
        """One fused-cuDNN KL+L2-anchored step on the 775K-param decoder (zero backbone autograd)."""
        with torch.inference_mode(False), torch.enable_grad():
            sh = slot_h.detach().clone().float()
            hi = h0_in.detach().clone().float()
            rb = ring_bytes.detach().clone().long()
            tb = target_bytes.detach().clone().long()

            prev_tb = torch.where(tb[:, :-1] == CTRL_PAD, torch.zeros_like(tb[:, :-1]), tb[:, :-1])
            prev_bytes = torch.cat([rb[:, -1:], prev_tb], dim=1).clamp(0, header.cfg.vocab_size - 1)
            with torch.no_grad():
                prev_emb = header.dec_byte_emb(prev_bytes).detach().float()
                norm_w = header.dec_norm.weight.detach().float()
                eps = float(header.cfg.rms_norm_eps)

                def _rms_norm(x: torch.Tensor) -> torch.Tensor:
                    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * norm_w

                zb = self._base_z_to_dec(sh)
                hb0 = torch.tanh(self._base_dec_init_proj(hi))
                b_out, _ = self._base_dec_gru(torch.cat([zb, prev_emb], dim=-1).contiguous(), hb0.unsqueeze(0).contiguous())
                base_logits = self._base_byte_head(_rms_norm(b_out))

            warm = min(1.0, float(self.steps + 1) / float(self.warmup_steps))
            cur_lr = self.base_lr * warm / math.sqrt(1.0 + max(0.0, float(self.steps - self.warmup_steps)) / 60.0)
            for pg in self._opt.param_groups:
                pg["lr"] = cur_lr

            self.train()
            self._opt.zero_grad(set_to_none=True)
            z_ad = self.z_to_dec(sh)
            h_ad0 = torch.tanh(self.dec_init_proj(hi))
            dec_out, _ = self.dec_gru(torch.cat([z_ad, prev_emb], dim=-1).contiguous(), h_ad0.unsqueeze(0).contiguous())
            logits = self.byte_head(_rms_norm(dec_out))

            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tb.reshape(-1),
                ignore_index=CTRL_PAD,
            )
            loss = ce_loss
            if self.kl_anchor_weight > 0.0:
                valid = tb.reshape(-1) != CTRL_PAD
                if bool(valid.any()):
                    b_flat = base_logits.reshape(-1, base_logits.shape[-1])[valid]
                    l_flat = logits.reshape(-1, logits.shape[-1])[valid]
                    p0 = F.softmax(b_flat, dim=-1)
                    kl_loss = (p0 * (F.log_softmax(b_flat, dim=-1) - F.log_softmax(l_flat, dim=-1))).sum(dim=-1).mean()
                    loss = loss + self.kl_anchor_weight * kl_loss
            if self.global_kl_weight > 0.0 and self._anc_sh is not None:
                # Functional continual-learning KL anchor on the real pre-fed diverse UTF-8 manifold
                # (English prose, CJK, JSON/XML tool calls, SQL, math — prevents cross-domain forgetting!).
                za_anc = self.z_to_dec(self._anc_sh)
                ha_anc = torch.tanh(self.dec_init_proj(self._anc_hi))
                ao_anc, _ = self.dec_gru(
                    torch.cat([za_anc, self._anc_prev_emb], dim=-1).contiguous(),
                    ha_anc.unsqueeze(0).contiguous(),
                )
                lg_anc = self.byte_head(_rms_norm(ao_anc))
                g_kl = (self._anc_p0 * (self._anc_log_p0 - F.log_softmax(lg_anc, dim=-1))).sum(dim=-1).mean()
                loss = loss + self.global_kl_weight * g_kl
            if self.l2_anchor_weight > 0.0:
                l2 = sum((p - p0).pow(2).mean() for p, p0 in zip(self.parameters(), self._base_params))
                loss = loss + self.l2_anchor_weight * l2

            loss.backward()
            # Protect unvisited control-token rows (256..271) and non-ASCII UTF-8 rows (128..255)
            # from negative softmax drift when an ASCII/code stream contains zero such targets!
            has_ctrl_targets = bool(((tb >= 256) & (tb != CTRL_PAD)).any().item())
            has_non_ascii_targets = bool(((tb >= 128) & (tb < 256)).any().item())
            if self.byte_head.weight.grad is not None:
                if not has_ctrl_targets and self.byte_head.weight.shape[0] > 256:
                    self.byte_head.weight.grad[256:].zero_()
                if not has_non_ascii_targets and self.byte_head.weight.shape[0] >= 256:
                    self.byte_head.weight.grad[128:256].zero_()
            trainable_p = [p for p in self.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable_p, 1.0)
            self._opt.step()
            with torch.no_grad():
                if not has_ctrl_targets and self.byte_head.weight.shape[0] > 256:
                    self.byte_head.weight[256:].copy_(self._base_byte_head.weight[256:])
                if not has_non_ascii_targets and self.byte_head.weight.shape[0] >= 256:
                    self.byte_head.weight[128:256].copy_(self._base_byte_head.weight[128:256:])
                # Uniform L2 trust-region ball on adapted context-conditioned weights
                if self.max_rel_delta > 0.0:
                    for p, p0 in zip(self.parameters(), self._base_params):
                        if not p.requires_grad:
                            continue
                        diff = p - p0
                        d_norm = float(diff.norm().item())
                        p0_norm = float(p0.norm().item())
                        cap = self.max_rel_delta * max(p0_norm, 1.0)
                        if d_norm > cap:
                            p.copy_(p0 + diff * (cap / max(d_norm, 1e-8)))
                d_ema = self.ema_decay
                for ep, p in zip(self._ema_params, self.parameters()):
                    ep.mul_(d_ema).add_(p.detach(), alpha=1.0 - d_ema)
            self.eval()
        self.steps += 1
        lv = float(ce_loss.item())
        self.ce_history.append(lv)
        return lv


@dataclass
class _ReqTrackState:
    req_id: str
    tenant_lora_key: int
    tokens: list[int] = field(default_factory=list)
    h_proj_history: list[torch.Tensor] = field(default_factory=list)  # trailing projected 512-d vectors
    raw_h_history: list[torch.Tensor] = field(default_factory=list)   # trailing raw target post-norm hiddens (for OnlineRoPECausalDraftHead)
    t1_ingested_len: int = 0
    ridge_ingested_len: int = 0


class UniSpecSession:
    """Standalone, engine-agnostic UniSpec runtime session (Zero vLLM / SGLang dependencies).

    Encapsulates all four UniSpec pillars:
      1. Model-agnostic zero-shot mounting (`mount`)
      2. Online self-learning (`observe_verified` + `finish_request`)
      3. Zero-LLM pre-fed `ByteHorizon` checkpoint + frozen PMI basis
      4. Engine-free API consumable by HuggingFace, vLLM V1, SGLang, or custom runners.
    """

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        enable_tier1: bool = True,
        enable_tier2: bool = True,
        enable_online_ridge: bool = True,
        enable_online_byte_adapter: bool = True,
        ridge_prior_strength: float = 64.0,
        ridge_refresh_every: int = 256,
        adapter_update_every: int = 32,
        adapter_lr: float = 3.5e-4,
        max_suffix_depth: int = 6,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "cuda" else torch.float32
        self.enable_tier1 = bool(enable_tier1)
        self.enable_tier2 = bool(enable_tier2)
        self.enable_online_ridge = bool(enable_online_ridge)
        self.enable_online_byte_adapter = bool(enable_online_byte_adapter)
        self.ridge_prior_strength = float(ridge_prior_strength)
        self.ridge_refresh_every = int(ridge_refresh_every)
        self.adapter_update_every = max(8, int(adapter_update_every))
        self.adapter_lr = float(adapter_lr)

        self.suffix_memory = ProbabilisticSuffixMemory(max_depth=max_suffix_depth)
        self.roofline = RooflineKSelector(device=self.device)
        self.header: ByteHorizonHeader | None = None
        self.frame: AnchorFrame | None = None
        self.segmenter: UniversalGpuSegmenter | None = None
        self.ridge: OnlineRidgeProjector | None = None
        self.byte_adapter: OnlineDecoderAdapter | None = None
        self._base_byte_head_weight: torch.Tensor | None = None
        self._base_byte_head_bias: torch.Tensor | None = None
        self._base_z_to_dec_weight: torch.Tensor | None = None
        self._base_z_to_dec_bias: torch.Tensor | None = None
        self._adapter_buf: list[tuple[list[int], int, list[int]]] = []
        self._adapter_seen_counts: dict[int, int] = {}
        self._adapter_pending: int = 0
        self._observed_tenant_lora_keys: set[int] = set()
        self._multi_tenant_adapter_frozen: bool = False
        self.vocab_size: int = 0
        self.hidden_size: int = 0
        self.model_id: str = ""
        self.r2_out_cold: float = 0.0
        self._blen_np: Any = None
        self._btbl_np: Any = None
        self._reqs: dict[str, _ReqTrackState] = {}
        self._mounted: bool = False
        # Tier-2B: Zero-teacher online self-learning RoPE causal draft head (auto-promotes over Day-0 ByteHorizon)
        self._lm_head_weight: torch.Tensor | None = None
        self._embed_weight: torch.Tensor | None = None
        self.online_causal_head: OnlineRoPECausalDraftHead | None = None
        self.online_causal_trainer: OnlineCausalDraftTrainer | None = None
        self.online_causal_active: bool = False
        self._online_shortlist_ids: torch.Tensor | None = None
        self._online_shortlist_w: torch.Tensor | None = None
        self._online_observed_tokens: list[int] = []
        self._online_max_shortlist: int = 8192
        self._online_prefill_cache: dict[str, tuple[list[int], torch.Tensor]] = {}
        self._online_adapted_req_id: str | None = None

    def mount(
        self,
        tokenizer: Any,
        lm_head_weight: torch.Tensor | None = None,
        *,
        embed_weight: torch.Tensor | None = None,
        lm_anchor_rows: torch.Tensor | None = None,
        vocab_size: int | None = None,
        hidden_size: int | None = None,
        model_id: str = "target",
        ckpt_path: str | Path | None = None,
        anchor_dir: str | Path | None = None,
        segmenter: UniversalGpuSegmenter | None = None,
    ) -> dict[str, Any]:
        """Zero-shot mount onto ANY target tokenizer & `lm_head` (0 target training steps!)."""
        self.model_id = str(model_id)
        if lm_head_weight is not None:
            self._lm_head_weight = lm_head_weight.detach()
        if embed_weight is not None:
            self._embed_weight = embed_weight.detach()
        elif lm_head_weight is not None:
            self._embed_weight = lm_head_weight.detach()
        if vocab_size is None:
            vocab_size = int(lm_head_weight.shape[0]) if lm_head_weight is not None else int(len(tokenizer))
        self.vocab_size = int(vocab_size)
        if hidden_size is None and lm_head_weight is not None:
            hidden_size = int(lm_head_weight.shape[1])
        self.hidden_size = int(hidden_size or 0)

        # 1. Load pre-fed ByteHorizon checkpoint & frozen Corpus-PMI AnchorFrame (local or Hub auto-fetch)
        if self.enable_tier2:
            if ckpt_path is None:
                fetched = fetch_verified_hub_artifact("byte_horizon_v2.safetensors")
                if fetched is None:
                    raise FileNotFoundError("ByteHorizon checkpoint not found locally or via Hub auto-fetch.")
                ckpt_path = fetched
            self.header, _meta = ByteHorizonHeader.from_checkpoint(ckpt_path, device=self.device, dtype=self.dtype)
            self.header.eval()

            if anchor_dir is None:
                pmi_f = fetch_verified_hub_artifact("prefix_cone_pmi.safetensors")
                anc_f = fetch_verified_hub_artifact("anchors.json")
                if pmi_f is None or anc_f is None:
                    raise FileNotFoundError("Corpus-PMI AnchorFrame not found locally or via Hub auto-fetch.")
                anchor_dir = pmi_f.parent
            self.frame = AnchorFrame.load(anchor_dir)

            self.segmenter = (
                segmenter
                if segmenter is not None
                else UniversalGpuSegmenter.compile_from_hf_tokenizer(
                    tokenizer, vocab_size=self.vocab_size, device=self.device
                )
            )
            self._blen_np = self.segmenter.tok_to_bytes_len.detach().cpu().numpy()
            self._btbl_np = self.segmenter.tok_to_bytes_table.detach().cpu().numpy()

            # Map prefix-cone anchors to target vocab + solve analytical cold-start Pi_in^(0)
            p_bytes = [s.encode("latin-1") for s in self.frame.anchors]
            dec_mask = get_decodable_text_token_mask(tokenizer, self.vocab_size)
            t_ids = map_prefix_cone_to_tokenizer(p_bytes, tokenizer, self.vocab_size, decodable_mask=dec_mask)
            if lm_head_weight is not None or lm_anchor_rows is not None:
                br = solve_prefix_cone_mount_bridge(
                    self.frame,
                    tokenizer=tokenizer,
                    lm_head_weight=lm_head_weight,
                    lm_anchor_rows=lm_anchor_rows,
                    target_token_ids=t_ids,
                    vocab_size=self.vocab_size,
                    model_id=self.model_id,
                    device=self.device,
                )
                self.r2_out_cold = float(br["r2_out"])
                # Build reverse vocab_tok -> anchor_idx lookup table for online Bayesian ridge self-learning!
                tok_to_anc = torch.full((self.vocab_size,), -1, dtype=torch.long)
                for anc_i, tid in enumerate(t_ids):
                    if 0 <= int(tid) < self.vocab_size and tok_to_anc[int(tid)] < 0:
                        tok_to_anc[int(tid)] = anc_i
                self.ridge = OnlineRidgeProjector(
                    br["pi_in"],
                    self.frame.U_A,
                    tok_to_anc,
                    r2_prior=self.r2_out_cold,
                    prior_strength=self.ridge_prior_strength,
                    refresh_every_tokens=self.ridge_refresh_every,
                    device=self.device,
                )
            elif self.hidden_size > 0:
                # Black-box hidden-only mount (no lm_head): fall back cleanly to W_0 = 0 residual ridge!
                tok_to_anc = torch.full((self.vocab_size,), -1, dtype=torch.long)
                for anc_i, tid in enumerate(t_ids):
                    if 0 <= int(tid) < self.vocab_size and tok_to_anc[int(tid)] < 0:
                        tok_to_anc[int(tid)] = anc_i
                self.ridge = OnlineRidgeProjector(
                    None,
                    self.frame.U_A,
                    tok_to_anc,
                    hidden_size=self.hidden_size,
                    r2_prior=0.0,
                    prior_strength=self.ridge_prior_strength,
                    refresh_every_tokens=self.ridge_refresh_every,
                    device=self.device,
                )

            self._base_byte_head_weight = self.header.byte_head.weight.detach().clone()
            self._base_byte_head_bias = (
                self.header.byte_head.bias.detach().clone() if self.header.byte_head.bias is not None else None
            )
            self._base_z_to_dec_weight = self.header.z_to_dec.weight.detach().clone()
            self._base_z_to_dec_bias = (
                self.header.z_to_dec.bias.detach().clone() if self.header.z_to_dec.bias is not None else None
            )
            self._adapter_buf.clear()
            self._adapter_seen_counts.clear()
            self._adapter_pending = 0
            self._observed_tenant_lora_keys.clear()
            self._multi_tenant_adapter_frozen = False
            if self.enable_online_byte_adapter:
                self.byte_adapter = OnlineDecoderAdapter(
                    self.header,
                    lr=self.adapter_lr,
                ).to(self.device)
                self.byte_adapter.eval()

        self._mounted = True
        return {
            "model_id": self.model_id,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "r2_out_cold": round(self.r2_out_cold, 4),
            "tier1_enabled": self.enable_tier1,
            "tier2_enabled": self.enable_tier2,
            "online_ridge_enabled": self.ridge is not None and self.enable_online_ridge,
        }

    def observe_verified(
        self,
        req_id: str,
        token_ids: Sequence[int],
        hidden_states: torch.Tensor | None = None,
        *,
        tenant_id: int = 1,
        lora_id: int = 0,
        is_full_sequence: bool = False,
        prompt_len: int | None = None,
    ) -> None:
        """Ingest newly verified tokens (and optional corresponding target hidden states `h_t`).

        - If `is_full_sequence=False` (default): `token_ids` are the newly verified delta tokens
          appended to `req_id` (and `hidden_states`, if provided, has shape `[len(delta), d_T]`
          or `[1, d_T]` representing the hidden states immediately preceding those verified tokens).
        - If `is_full_sequence=True`: `token_ids` is the full prefix-so-far and `hidden_states`
          (if provided) has shape `[len(token_ids), d_T]` aligned 1-to-1 (`h[t]` predicts `tok[t+1]`).
        """
        key = make_tenant_lora_key(tenant_id, lora_id)
        # Multi-tenant / multi-LoRA safety guard: freeze global OnlineDecoderAdapter mutations whenever
        # multiple `(tenant_id, lora_id)` keys share the engine so no tenant mutates shared weights!
        if key not in self._observed_tenant_lora_keys:
            self._observed_tenant_lora_keys.add(key)
            if len(self._observed_tenant_lora_keys) > 1 and not self._multi_tenant_adapter_frozen:
                self._multi_tenant_adapter_frozen = True
                self.set_online_adapter_active(False)
        st = self._reqs.get(req_id)
        if st is None:
            st = _ReqTrackState(req_id=str(req_id), tenant_lora_key=key)
            self._reqs[req_id] = st

        new_toks = [int(t) for t in token_ids]
        if is_full_sequence:
            prev_len = len(st.tokens)
            st.tokens = new_toks
        else:
            prev_len = len(st.tokens)
            st.tokens.extend(new_toks)

        # 1. Incremental Tier-1 empirical count learning (strictly isolated per (tenant_id, lora_id))
        if self.enable_tier1 and len(st.tokens) > st.t1_ingested_len:
            self.suffix_memory.observe_tokens(key, st.tokens, start_pos=max(1, st.t1_ingested_len))
            st.t1_ingested_len = len(st.tokens)

        # 2. Online Tier-2 Bayesian Ridge `W_proj` self-learning + projected hidden cache
        if hidden_states is not None and self.ridge is not None and hidden_states.numel() > 0:
            h_in = hidden_states.detach()
            if h_in.ndim == 1:
                h_in = h_in.unsqueeze(0)
            if self.enable_online_ridge:
                if is_full_sequence and h_in.shape[0] >= 3 and len(st.tokens) >= 3:
                    L_use = min(int(h_in.shape[0]) - 1, len(st.tokens) - 1)
                    start_r = min(st.ridge_ingested_len, L_use)
                    if L_use - start_r >= 2:
                        nxt1 = torch.tensor(st.tokens[start_r + 1 : L_use + 1], dtype=torch.long)
                        nxt2_list = st.tokens[start_r + 2 : L_use + 2]
                        nxt2 = (
                            torch.tensor(nxt2_list + [st.tokens[-1]] * max(0, len(nxt1) - len(nxt2_list)), dtype=torch.long)[: len(nxt1)]
                        )
                        self.ridge.observe_verified_sequence(h_in[start_r:L_use], nxt1, next2_token_ids=nxt2)
                        st.ridge_ingested_len = L_use
                elif (not is_full_sequence) and len(new_toks) >= 2 and h_in.shape[0] >= len(new_toks):
                    nxt1 = torch.tensor(new_toks[1:], dtype=torch.long)
                    self.ridge.observe_verified_sequence(h_in[: len(nxt1)], nxt1)

            # Always keep trailing 9 projected 512-d hidden states (for ring_h[last 8] + latest_h)!
            use_w = bool(self.header is not None and getattr(self.header.cfg, "wiener_r2_scaling", True))
            tail_h = h_in[-9:]
            proj_tail = self.ridge.project(tail_h, use_wiener=use_w).to(self.dtype)
            if is_full_sequence:
                st.h_proj_history = [proj_tail[i] for i in range(proj_tail.shape[0])]
            else:
                for i in range(proj_tail.shape[0]):
                    st.h_proj_history.append(proj_tail[i])
                if len(st.h_proj_history) > 12:
                    st.h_proj_history = st.h_proj_history[-12:]

        # 2b. Track trailing raw target post-norm hiddens for Tier-2B OnlineRoPECausalDraftHead
        if hidden_states is not None and self.online_causal_head is not None and hidden_states.numel() > 0:
            h_raw = hidden_states.detach()
            if h_raw.ndim == 1:
                h_raw = h_raw.unsqueeze(0)
            w_cap = int(self.online_causal_head.cfg.window_size)
            tail_raw = h_raw[-w_cap:].to(device=self.device, dtype=self.dtype)
            if is_full_sequence:
                st.raw_h_history = [tail_raw[i] for i in range(tail_raw.shape[0])]
            else:
                for i in range(tail_raw.shape[0]):
                    st.raw_h_history.append(tail_raw[i])
                if len(st.raw_h_history) > w_cap:
                    st.raw_h_history = st.raw_h_history[-w_cap:]
            if is_full_sequence and self.online_causal_trainer is not None and self._lm_head_weight is not None:
                self._online_observed_tokens.extend(st.tokens)
                if len(self._online_observed_tokens) > 200_000:
                    self._online_observed_tokens = self._online_observed_tokens[-200_000:]
                self.online_causal_trainer.ingest_sequence(st.tokens, h_raw, self._lm_head_weight)
                # Cache up to trailing 2048 prefill hidden states on CPU for optional adapt_session_prefill()
                p_keep = min(len(st.tokens), int(h_raw.shape[0]), 2048)
                self._online_prefill_cache[str(req_id)] = (
                    list(st.tokens[-p_keep:]),
                    h_raw[-p_keep:].to(device="cpu", dtype=self.dtype).clone(),
                )

        # 3. Online Tier-2 Dual Foldable Decoder Residual Adaptation (`z_to_dec` + `byte_head`, 0 us decode cost!)
        # Automatically frozen when multiple tenants or LoRA adapters share the engine!
        if (
            self.enable_tier2
            and self.enable_online_byte_adapter
            and (not self._multi_tenant_adapter_frozen)
            and self.byte_adapter is not None
            and self.header is not None
            and self._blen_np is not None
            and self._btbl_np is not None
            and is_full_sequence
            and len(st.tokens) >= 12
        ):
            self._ingest_adapter_boundaries(st.tokens, prompt_len=prompt_len)

    @torch.inference_mode()
    def propose(
        self,
        req_id: str,
        *,
        k_max: int = 4,
        tenant_id: int = 1,
        lora_id: int = 0,
        allow_tier1: bool = True,
        allow_tier2: bool = True,
        use_real_h: bool = True,
        beam_width: int = 1,
        batch_size: int = 1,
        mean_kv_len: int = 512,
        apply_roofline: bool = False,
    ) -> ProposalResult:
        """Propose up to `k_max` draft token IDs via pure expected-acceptance maximization + closed-form
        GPU roofline `K*` selection (zero heuristic state machines or survival cutoffs!)."""
        st = self._reqs.get(req_id)
        if st is None or not st.tokens:
            return ProposalResult([], [], source="none")

        key = make_tenant_lora_key(tenant_id, lora_id)
        t1_ids: list[int] = []
        t1_survs: list[float] = []
        t1_mlen: int = 0
        if self.enable_tier1 and allow_tier1:
            t1_ids, t1_survs, t1_mlen = self.suffix_memory.propose(key, st.tokens, k_max=k_max)
        e_t1 = float(sum(t1_survs))

        t2_ids: list[int] = []
        t2_survs: list[float] = []
        tree_branches: list[list[int]] = []
        if (
            self.enable_tier2
            and allow_tier2
            and self.online_causal_active
            and self.online_causal_head is not None
            and self._embed_weight is not None
            and self._lm_head_weight is not None
            and len(st.raw_h_history) >= 2
            and len(st.tokens) >= 2
        ):
            w_use = min(len(st.raw_h_history), len(st.tokens) - 1, int(self.online_causal_head.cfg.window_size))
            if w_use >= 1:
                hw = torch.stack(st.raw_h_history[-w_use:], dim=0).unsqueeze(0).to(device=self.device, dtype=self.dtype)
                tok_win = torch.tensor(st.tokens[-w_use:], dtype=torch.long, device=self._embed_weight.device)
                ew = self._embed_weight.index_select(0, tok_win).unsqueeze(0).to(device=self.device, dtype=self.dtype)
                lm_w_use = self._online_shortlist_w if self._online_shortlist_w is not None else self._lm_head_weight
                s_ids_use = self._online_shortlist_ids if self._online_shortlist_w is not None else None
                depths = (max(1, int(k_max)), min(3, max(1, int(k_max))), min(2, max(1, int(k_max))), 1)
                branches, b_probs = self.online_causal_head.propose_speculative_tree(
                    hw, ew, self._embed_weight, lm_w_use, branch_depths=depths, shortlist_ids=s_ids_use
                )
                tree_branches = branches
                t2_ids = list(branches[0][:k_max])
                cum_s = 1.0
                for p_step in b_probs[0][:k_max]:
                    cum_s *= float(p_step)
                    t2_survs.append(cum_s)
        elif (
            self.enable_tier2
            and allow_tier2
            and self.header is not None
            and self.segmenter is not None
            and self._blen_np is not None
        ):
            t2_ids, t2_survs = self._propose_tier2_for_state(
                st, k_max=k_max, use_real_h=use_real_h, beam_width=beam_width
            )
        e_t2 = float(sum(t2_survs))

        if not t1_ids and not t2_ids:
            return ProposalResult([], [], source="none")

        if not t2_ids:
            chosen_ids, chosen_survs, source = t1_ids, t1_survs, "tier1"
        elif not t1_ids:
            chosen_ids, chosen_survs, source = t2_ids, t2_survs, "tier2"
        elif e_t1 > e_t2:
            if len(t1_ids) < k_max and len(t2_ids) > len(t1_ids) and t2_ids[: len(t1_ids)] == t1_ids:
                chosen_ids = list(t1_ids) + list(t2_ids[len(t1_ids) : k_max])
                tail_scale = t1_survs[-1] if t1_survs else 1.0
                base_s = max(1e-6, t2_survs[len(t1_ids) - 1]) if len(t1_ids) > 0 else 1.0
                chosen_survs = list(t1_survs) + [
                    min(1.0, tail_scale * (s / base_s)) for s in t2_survs[len(t1_ids) : k_max]
                ]
                source = "hybrid"
            else:
                chosen_ids, chosen_survs, source = t1_ids, t1_survs, "tier1"
        else:
            chosen_ids, chosen_survs, source = t2_ids, t2_survs, "tier2"

        dec = self.roofline.select_optimal_k(
            survival_probs=chosen_survs,
            batch_size=batch_size,
            mean_kv_len=mean_kv_len,
            k_max=k_max,
        )
        if apply_roofline:
            chosen_ids = chosen_ids[: dec.k_star]
            chosen_survs = chosen_survs[: dec.k_star]
            if dec.k_star == 0:
                source = "none"

        return ProposalResult(
            draft_token_ids=chosen_ids,
            survival_probs=chosen_survs,
            source=source,
            t1_expected_gain=e_t1,
            t2_expected_gain=e_t2,
            t1_match_len=t1_mlen,
            t1_draft_ids=t1_ids,
            t2_draft_ids=t2_ids,
            k_star=dec.k_star,
            expected_speedup=dec.expected_speedup,
            tree_branches=tree_branches if source == "tier2" else [],
        )

    def _propose_tier2_for_state(
        self,
        st: _ReqTrackState,
        *,
        k_max: int,
        use_real_h: bool,
        beam_width: int,
    ) -> tuple[list[int], list[float]]:
        assert self.header is not None and self.segmenter is not None
        toks = st.tokens
        n = len(toks)
        blen_tbl = self._blen_np
        btbl = self._btbl_np
        v_lim = int(blen_tbl.shape[0]) - 1
        R = int(self.header.cfg.ring_bytes)

        pre_b: list[int] = []
        pre_h_pos: list[tuple[int, int]] = []
        start_k = max(0, n - 96)
        for k in range(start_k, n - 1):
            tid = max(0, min(v_lim, int(toks[k])))
            bl = int(blen_tbl[tid])
            for j in range(bl):
                pre_b.append(int(btbl[tid, j]))
            if (n - 1) - k <= 8 and bl > 0:
                pre_h_pos.append((len(pre_b) - 1, (n - 1) - k))
        btid = max(0, min(v_lim, int(toks[-1])))
        b_bl = max(1, int(blen_tbl[btid]))
        b_syms = [int(btbl[btid, j]) for j in range(b_bl)]
        full_r = (pre_b + b_syms)[-R:]

        rb = torch.zeros((1, R), dtype=torch.long, device=self.device)
        if full_r:
            rb[0, R - len(full_r) :] = torch.tensor(full_r, dtype=torch.long, device=self.device)

        # Natural Bayesian posterior SNR attenuation via OnlineRidgeProjector.project() —
        # zero manual gamma* switches or arbitrary r2_out clamps!
        can_use_h = (
            use_real_h
            and self.ridge is not None
            and self.ridge.posterior_r2() > 0.0
            and len(st.h_proj_history) >= 2
        )
        if can_use_h:
            rh = torch.zeros((1, R, ANCHOR_FRAME_DIM), dtype=self.dtype, device=self.device)
            rm = torch.zeros((1, R), dtype=torch.bool, device=self.device)
            # 1-token pre-bonus lag: latest_h = h_{n-2} (already naturally attenuated by sqrt(posterior_r2)!)
            lh = st.h_proj_history[-2].unsqueeze(0)
            tot_pre = len(pre_b) + len(b_syms)
            n_hist = len(st.h_proj_history)
            for abs_idx, back_dist in pre_h_pos[-8:]:
                h_i = n_hist - 1 - back_dist
                r_idx = abs_idx - (tot_pre - R)
                if 0 <= h_i < n_hist and 0 <= r_idx < R:
                    rm[0, r_idx] = True
                    rh[0, r_idx] = st.h_proj_history[h_i]
        else:
            rh = None
            rm = None
            lh = None

        bl_t = torch.tensor([min(31, b_bl)], dtype=torch.long, device=self.device)
        fb = torch.tensor([btid], dtype=torch.long, device=self.device)
        pref_b = self.segmenter.tok_to_bytes_table[fb]
        pref_l = self.segmenter.tok_to_bytes_len[fb]
        eff_h = 32 if (full_r and any(b >= 128 for b in full_r[-16:])) else int(self.header.cfg.horizon_bytes)
        draft_toks, _glens, tok_surv, _rb = self.header.draft_target_tokens(
            self.segmenter,
            ring_bytes=rb,
            ring_h=rh,
            ring_h_mask=rm,
            latest_h=lh,
            bonus_byte_len=bl_t,
            k_max=k_max,
            fallback_tok_ids=fb,
            beam_width=beam_width,
            horizon_bytes=eff_h,
            prefix_bytes=pref_b,
            prefix_lens=pref_l,
        )
        return (
            [int(x) for x in draft_toks[0, :k_max].tolist()],
            [float(x) for x in tok_surv[0, :k_max].tolist()],
        )

    @torch.inference_mode()
    def set_online_adapter_active(self, active: bool, *, stream: torch.cuda.Stream | None = None) -> None:
        """Toggle between frozen cold-start decoder and online-adapted decoder weights (0 us decode cost)."""
        if self.header is None or self.byte_adapter is None:
            return
        eff_active = bool(active) and (not self._multi_tenant_adapter_frozen)
        self.byte_adapter.apply_to_header(self.header, active=eff_active, stream=stream)

    def _ingest_adapter_boundaries(self, tokens: Sequence[int], *, prompt_len: int | None = None) -> None:
        """Extract up to 10 strictly ON-POLICY verified generated boundaries per sequence into a rolling
        replay buffer and run a `<1 ms` Polyak-EMA decoder step every `adapter_update_every` boundaries."""
        if (
            self.header is None
            or self.byte_adapter is None
            or self._blen_np is None
            or self._btbl_np is None
            or self._base_byte_head_weight is None
        ):
            return
        n = len(tokens)
        if n < 12:
            return
        blen_tbl = self._blen_np
        btbl = self._btbl_np
        v_lim = int(blen_tbl.shape[0]) - 1
        R = int(self.header.cfg.ring_bytes)
        H_ad = 16

        # Train strictly ON-POLICY on the target model's generated continuation (prompt_len..n-4),
        # never diluting adaptation with raw human prompt text!
        lo = max(4, int(prompt_len)) if prompt_len is not None else max(4, n - 32)
        hi = n - 4
        if hi <= lo:
            return
        stride = max(1, (hi - lo) // 10)
        positions = list(range(lo, hi, stride))[:10]
        for pos in positions:
            ring_b: list[int] = []
            for k in range(max(0, pos - 96), pos + 1):
                tid = max(0, min(v_lim, int(tokens[k])))
                bl = int(blen_tbl[tid])
                for j in range(bl):
                    ring_b.append(int(btbl[tid, j]))
            btid = max(0, min(v_lim, int(tokens[pos])))
            b_bl = max(1, min(31, int(blen_tbl[btid])))
            tgt_b: list[int] = []
            for k in range(pos + 1, min(n, pos + 8)):
                tid = max(0, min(v_lim, int(tokens[k])))
                bl = int(blen_tbl[tid])
                for j in range(bl):
                    tgt_b.append(int(btbl[tid, j]))
                    if len(tgt_b) >= H_ad:
                        break
                if len(tgt_b) >= H_ad:
                    break
            if len(tgt_b) < 2:
                continue
            sig = hash((tuple(ring_b[-32:]), tuple(tgt_b[:8])))
            seen_c = self._adapter_seen_counts.get(sig, 0)
            if seen_c >= 2:
                continue
            if len(self._adapter_seen_counts) >= 65_536:
                self._adapter_seen_counts.clear()
            self._adapter_seen_counts[sig] = seen_c + 1
            while len(tgt_b) < H_ad:
                tgt_b.append(CTRL_PAD)
            self._adapter_buf.append((ring_b[-R:], b_bl, tgt_b[:H_ad]))
            self._adapter_pending += 1

        if len(self._adapter_buf) > 4096:
            self._adapter_buf = self._adapter_buf[-4096:]

        if self._adapter_pending >= self.adapter_update_every:
            self._step_byte_adapter()

    def _step_byte_adapter(self) -> float | None:
        """Run one Polyak-EMA KL+L2-anchored step on a uniform `B=64` mini-batch from the rolling buffer."""
        if (
            self.header is None
            or self.byte_adapter is None
            or self._base_byte_head_weight is None
            or len(self._adapter_buf) < 16
        ):
            return None
        R = int(self.header.cfg.ring_bytes)
        H_ad = 16
        # Uniform sampling across the full rolling buffer prevents 2-request recency variance!
        n_buf = len(self._adapter_buf)
        b_size = min(64, n_buf)
        idx_t = torch.randperm(n_buf)[:b_size].tolist()
        batch = [self._adapter_buf[i] for i in idx_t]

        B = len(batch)
        rb = torch.zeros((B, R), dtype=torch.long, device=self.device)
        bl_t = torch.empty((B,), dtype=torch.long, device=self.device)
        tb = torch.full((B, H_ad), CTRL_PAD, dtype=torch.long, device=self.device)
        for i, (r_seq, b_bl, t_seq) in enumerate(batch):
            if r_seq:
                rb[i, R - len(r_seq) :] = torch.tensor(r_seq, dtype=torch.long, device=self.device)
            bl_t[i] = b_bl
            tb[i] = torch.tensor(t_seq, dtype=torch.long, device=self.device)

        slot_h, h0_in = self.header.encode_frozen_slot_context(
            rb, None, None, None, bl_t, horizon_bytes=H_ad
        )
        loss = self.byte_adapter.update_from_slot_context(
            self.header,
            slot_h,
            h0_in,
            rb,
            tb,
        )
        self.byte_adapter.apply_to_header(self.header, active=True)
        self._adapter_pending = 0
        return loss

    def adapt_session_prefill(
        self,
        req_id: str,
        *,
        steps: int = 3,
        lr: float = 8.0e-4,
        batch_size: int = 4,
    ) -> int:
        """Fast single-tenant per-session prefill specialization for Tier-2B `OnlineRoPECausalDraftHead`.

        Safely skips adaptation when multiple `(tenant_id, lora_id)` keys share the engine.
        Restores global base weights automatically in `finish_request()`.
        """
        if (
            self._multi_tenant_adapter_frozen
            or not self.online_causal_active
            or self.online_causal_trainer is None
            or self._embed_weight is None
            or self._lm_head_weight is None
        ):
            return 0
        cached = self._online_prefill_cache.get(str(req_id))
        if cached is None:
            return 0
        toks, h_cpu = cached
        n_steps = self.online_causal_trainer.adapt_on_session_prefill(
            toks,
            h_cpu.to(device=self.device, dtype=self.dtype),
            self._embed_weight,
            self._lm_head_weight,
            steps=int(steps),
            lr=float(lr),
            batch_size=int(batch_size),
        )
        if n_steps > 0:
            self._online_adapted_req_id = str(req_id)
        return n_steps

    def finish_request(
        self,
        req_id: str,
        *,
        tenant_id: int = 1,
        lora_id: int = 0,
        force_ridge_refresh: bool = False,
    ) -> None:
        """Finalize request state and optionally force a closed-form Bayesian ridge refresh."""
        st = self._reqs.pop(req_id, None)
        self._online_prefill_cache.pop(str(req_id), None)
        if self._online_adapted_req_id == str(req_id):
            if self.online_causal_trainer is not None:
                self.online_causal_trainer.restore_base_weights()
            self._online_adapted_req_id = None
        if st is not None and self.enable_tier1 and len(st.tokens) > st.t1_ingested_len:
            self.suffix_memory.observe_tokens(st.tenant_lora_key, st.tokens, start_pos=max(1, st.t1_ingested_len))
        if force_ridge_refresh and self.ridge is not None and self.enable_online_ridge:
            self.ridge.refresh()

    def enable_online_causal_head(
        self,
        *,
        d_model: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        window_size: int = 64,
        max_shortlist: int = 8192,
        lr: float = 2.0e-3,
        rollout_steps: int = 3,
    ) -> OnlineRoPECausalDraftHead:
        """Initialize the zero-teacher Tier-2B `OnlineRoPECausalDraftHead` for this mounted target."""
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be known before enabling OnlineRoPECausalDraftHead (call mount() first).")
        cfg = OnlineCausalHeadConfig(
            target_hidden_size=self.hidden_size,
            d_model=int(d_model),
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            window_size=int(window_size),
        )
        self.online_causal_head = OnlineRoPECausalDraftHead(cfg).to(device=self.device, dtype=self.dtype)
        self.online_causal_trainer = OnlineCausalDraftTrainer(
            self.online_causal_head, lr=float(lr), rollout_steps=int(rollout_steps)
        )
        self._online_max_shortlist = int(max_shortlist)
        self.online_causal_active = False
        return self.online_causal_head

    def step_online_causal_head(
        self,
        *,
        epochs: int = 6,
        batch_size: int = 8,
        min_val_top1: float = 0.35,
        holdout_val_chunks: int = 8,
        seed: int = 1337,
    ) -> dict[str, Any]:
        """Train Tier-2B online on accumulated free target hidden states and auto-promote if `val_top1 >= min_val_top1`."""
        if (
            self.online_causal_head is None
            or self.online_causal_trainer is None
            or self._embed_weight is None
            or self._lm_head_weight is None
        ):
            return {"trained": False, "active": False, "val_top1": 0.0}
        loss = self.online_causal_trainer.train_epochs(
            self._embed_weight,
            self._lm_head_weight,
            epochs=int(epochs),
            batch_size=int(batch_size),
            seed=int(seed),
            holdout_val_chunks=int(holdout_val_chunks),
        )
        val_t1 = float(self.online_causal_trainer.last_val_top1)
        val_t4 = float(self.online_causal_trainer.last_val_top4)
        if self._online_observed_tokens:
            self._online_shortlist_ids, self._online_shortlist_w = OnlineRoPECausalDraftHead.build_vocab_shortlist(
                self._online_observed_tokens, self._lm_head_weight, max_shortlist=self._online_max_shortlist
            )
        if val_t1 >= float(min_val_top1):
            self.online_causal_active = True
            self.online_causal_trainer.snapshot_base_weights()
        return {
            "trained": True,
            "active": self.online_causal_active,
            "loss": round(loss, 4),
            "val_top1": round(val_t1, 4),
            "val_top4": round(val_t4, 4),
            "chunks": len(self.online_causal_trainer.chunks),
            "steps": self.online_causal_trainer.steps,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "r2_out_cold": round(self.r2_out_cold, 4),
            "r2_live": round(self.ridge.r2_live, 4) if self.ridge is not None else 0.0,
            "r2_heldout": round(self.ridge.r2_heldout, 4) if self.ridge is not None else 0.0,
            "posterior_r2": round(self.ridge.posterior_r2(), 4) if self.ridge is not None else 0.0,
            "ridge_tokens_observed": self.ridge.tokens_observed if self.ridge is not None else 0,
            "ridge_refreshes": self.ridge.num_refreshes if self.ridge is not None else 0,
            "byte_adapter_steps": self.byte_adapter.steps if self.byte_adapter is not None else 0,
            "multi_tenant_adapter_frozen": self._multi_tenant_adapter_frozen,
            "observed_tenant_lora_keys": len(self._observed_tenant_lora_keys),
            "tier1_tenants": len(self.suffix_memory._tables),
            "tier1_tokens_total": sum(self.suffix_memory._total_ingested.values()),
            "online_causal_active": self.online_causal_active,
            "online_causal_val_top1": round(self.online_causal_trainer.last_val_top1, 4)
            if self.online_causal_trainer is not None
            else 0.0,
        }
