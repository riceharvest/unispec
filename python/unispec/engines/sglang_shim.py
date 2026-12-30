"""Thin (<135-line) SGLang Spec-V2 / RadixAttention engine shim over zero-weight `UniSpecRuntime`.

Invariants:
  - Zero hard dependency on `sglang` at import time; zero target-weight access.
  - Cold-slot bounded warmup from `req.origin_input_ids` (4096 Tier-1 / 128 S2) even on 95% RadixCache hits.
  - Ignores mid-chunked-prefill extend chunks until a request reaches its generation frontier.
  - Slices `CaptureHiddenMode` hidden states strictly at verified/frontier token positions.
  - Hooks both normal finish AND RadixAttention retraction/eviction into `on_finish(slot_ids)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Hashable, Sequence

import torch

from unispec.runtime import RuntimeConfig, SlotTable, UniSpecRuntime, extract_vocab_bytes


_DUMMY_REQ_PREFIXES = ("dummy", "__dummy", "warmup", "cmpl-warmup", "cuda_graph")


def _is_dummy_req(req: Any) -> bool:
    if bool(getattr(req, "is_dummy", False)):
        return True
    rid = getattr(req, "rid", req)
    return str(rid).startswith(_DUMMY_REQ_PREFIXES)


class SglangUniSpecShim:
    """Thin SGLang speculative worker shim delegating 100% of drafting & learning to `UniSpecRuntime`."""

    def __init__(self, runtime: UniSpecRuntime | None = None, cfg: RuntimeConfig | None = None) -> None:
        self.runtime = runtime or UniSpecRuntime(cfg)
        self.slots = SlotTable(self.runtime.cfg.max_slots, device=self.runtime.device)
        self._last_proposed_k = torch.zeros(self.runtime.cfg.max_slots, dtype=torch.int32, device=self.runtime.device)
        self._needs_last_k: bool = True
        self._cached_rids: tuple[Hashable, ...] | None = None
        self._cached_slot_t: torch.Tensor | None = None

    def init_worker(
        self,
        tokenizer: Any,
        *,
        hidden_dim: int | None = None,
        num_taps: int | None = None,
        ctx_window: int | None = None,
        tp_group: Any | None = None,
        pretrained_ckpt: str | Path | None = None,
        adapter_path: str | Path | None = None,
        model_id: str | None = None,
    ) -> None:
        vocab_bytes, eos_ids = extract_vocab_bytes(tokenizer)
        self.runtime.mount(
            vocab_bytes,
            eos_ids,
            hidden_dim=hidden_dim,
            num_taps=num_taps,
            ctx_window=ctx_window,
            tp_group=tp_group,
            pretrained_ckpt=pretrained_ckpt,
            adapter_path=adapter_path,
            model_id=model_id,
        )

    @torch.no_grad()
    def verify_feedback(
        self,
        reqs: Sequence[Any],
        verified_tokens: torch.Tensor,             # [B] or [B, T] int32
        *,
        is_chunked_prefill: Sequence[bool] | None = None,
        accepted_mask: torch.Tensor | None = None,
        captured_hidden: torch.Tensor | None = None,  # [B, D] verified frontier hidden (CaptureHiddenMode)
        topk_ids: torch.Tensor | None = None,
        topk_logprobs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Ingest verified tokens + frontier hidden states from SGLang extend/verify step."""
        active_indices: list[int] = []
        sids: list[int] = []
        rids_all: list[Hashable] = []
        cold_sids: list[int] = []
        cold_prompts: list[torch.Tensor] = []
        for idx, req in enumerate(reqs):
            if _is_dummy_req(req):
                continue  # Guard SGLang server-init / CUDA-graph dummy warmup batches
            if is_chunked_prefill is not None and bool(is_chunked_prefill[idx]):
                continue  # Ignore mid-chunked-prefill extend chunks
            rid: Hashable = getattr(req, "rid", req)
            sid, is_new = self.slots.get_or_alloc(rid)
            if sid >= 0 and (is_new or not self.slots.is_warmed(sid)):
                origin_ids = getattr(req, "origin_input_ids", None)
                if origin_ids is not None and len(origin_ids) > 0:
                    p_t = (
                        origin_ids
                        if isinstance(origin_ids, torch.Tensor)
                        else torch.tensor(origin_ids, dtype=torch.int32, device=self.runtime.device)
                    )
                    cold_sids.append(sid)
                    cold_prompts.append(p_t)
                self.slots.mark_warmed(sid)
            active_indices.append(idx)
            sids.append(sid)
            rids_all.append(rid)
        if cold_sids:
            self.runtime.warmup_prompts_batch(cold_sids, cold_prompts)

        if not active_indices:
            return self.slots.stage_slots([])

        slot_t = self.slots.stage_slots(sids)
        if len(active_indices) == len(reqs):
            toks_act = verified_tokens
            acc_act = accepted_mask
            h_act = captured_hidden
            ti_act = topk_ids
            tlp_act = topk_logprobs
        else:
            idx_t = torch.tensor(active_indices, dtype=torch.long, device=verified_tokens.device)
            toks_act = verified_tokens.index_select(0, idx_t)
            acc_act = accepted_mask.index_select(0, idx_t) if accepted_mask is not None else None
            h_act = captured_hidden.index_select(0, idx_t) if captured_hidden is not None else None
            ti_act = topk_ids.index_select(0, idx_t) if topk_ids is not None else None
            tlp_act = topk_logprobs.index_select(0, idx_t) if topk_logprobs is not None else None

        if len(active_indices) == len(reqs):
            self._cached_rids = tuple(rids_all)
            self._cached_slot_t = slot_t
        else:
            self._cached_rids = None
            self._cached_slot_t = None

        if acc_act is not None and toks_act.ndim == 2 and toks_act.shape[1] > 1:
            self._needs_last_k = False
        elif acc_act is None and toks_act.ndim == 2:
            self._needs_last_k = True
            s_clamped = slot_t.to(device=self.runtime.device, dtype=torch.long).clamp(0, self.runtime.cfg.max_slots - 1)
            valid_s = (slot_t >= 0) & (slot_t < self.runtime.cfg.max_slots)
            k_prev = self._last_proposed_k[s_clamped].to(torch.float32)
            n_acc = ((toks_act >= 0).sum(dim=1).to(torch.float32) - 1.0).clamp(min=0.0)
            has_prop = valid_s & (k_prev > 0.0)
            acc_act = torch.where(has_prop, (n_acc / k_prev.clamp(min=1.0)).clamp(0.0, 1.0), torch.full_like(k_prev, -1.0))

        self.runtime.observe(
            slot_t,
            toks_act,
            accepted_mask=acc_act,
            hidden=h_act,
            target_topk_ids=ti_act,
            target_topk_logprobs=tlp_act,
        )
        return slot_t

    @torch.no_grad()
    def draft_batch(self, reqs: Sequence[Any], K: int = 5) -> torch.Tensor:
        """Return zero-sync `[B, K]` int32 draft tokens for SGLang batch (`-1` on overflow or dummy)."""
        rid_key = tuple(getattr(r, "rid", r) for r in reqs)
        if self._cached_rids == rid_key and self._cached_slot_t is not None:
            slot_t = self._cached_slot_t
        else:
            if any(_is_dummy_req(r) for r in reqs):
                return torch.full((len(reqs), int(K)), -1, dtype=torch.int32, device=self.runtime.device)
            sids = [self.slots.get_or_alloc(rid)[0] for rid in rid_key]
            slot_t = self.slots.stage_slots(sids)
        drafts = self.runtime.propose(slot_t, K=K)
        if self._needs_last_k and self.runtime.is_tp_master and slot_t.numel() > 0:
            s_c = slot_t.to(device=self.runtime.device, dtype=torch.long).clamp(0, self.runtime.cfg.max_slots - 1)
            valid_s = (slot_t >= 0) & (slot_t < self.runtime.cfg.max_slots)
            k_eff = (drafts >= 0).sum(dim=1).to(torch.int32)
            self._last_proposed_k[s_c] = torch.where(valid_s, k_eff, self._last_proposed_k[s_c])
        return drafts

    @torch.no_grad()
    def draft_tree_batch(
        self,
        reqs: Sequence[Any],
        *,
        chain_len: int = 4,
        fork_len: int = 2,
        fork_ratio: float = 0.45,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[4-chain + 2-fork]` 1-Fork Micro-Tree draft for SGLang FlashInfer tree verification."""
        rid_key = tuple(getattr(r, "rid", r) for r in reqs)
        if self._cached_rids == rid_key and self._cached_slot_t is not None:
            slot_t = self._cached_slot_t
        else:
            if any(_is_dummy_req(r) for r in reqs):
                total_n = int(chain_len) + int(fork_len)
                dummy = torch.full((len(reqs), total_n), -1, dtype=torch.int32, device=self.runtime.device)
                return dummy, torch.arange(-1, total_n - 1, dtype=torch.int32, device=self.runtime.device), torch.eye(total_n, dtype=torch.bool, device=self.runtime.device)
            sids = [self.slots.get_or_alloc(rid)[0] for rid in rid_key]
            slot_t = self.slots.stage_slots(sids)
        return self.runtime.propose_micro_tree(
            slot_t, chain_len=chain_len, fork_len=fork_len, fork_ratio=fork_ratio
        )

    @torch.no_grad()
    def draft_best_first_tree_batch(
        self,
        reqs: Sequence[Any],
        *,
        budget: int = 15,
        beam_width: int = 2,
        max_depth: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loopy-style `budget`-node best-first draft tree for SGLang FlashInfer tree verification."""
        rid_key = tuple(getattr(r, "rid", r) for r in reqs)
        if self._cached_rids == rid_key and self._cached_slot_t is not None:
            slot_t = self._cached_slot_t
        else:
            if any(_is_dummy_req(r) for r in reqs):
                M = max(1, int(budget))
                B = len(reqs)
                return (
                    torch.full((B, M), -1, dtype=torch.int32, device=self.runtime.device),
                    torch.full((B, M), -1, dtype=torch.int32, device=self.runtime.device),
                    torch.zeros((B, M, M), dtype=torch.bool, device=self.runtime.device),
                    torch.full((B, M), -1.0e9, dtype=torch.float32, device=self.runtime.device),
                    torch.zeros((B,), dtype=torch.bool, device=self.runtime.device),
                )
            sids = [self.slots.get_or_alloc(rid)[0] for rid in rid_key]
            slot_t = self.slots.stage_slots(sids)
        return self.runtime.propose_best_first_tree(
            slot_t, budget=budget, beam_width=beam_width, max_depth=max_depth
        )

    @torch.no_grad()
    def draft_dynamic_burst_batch(
        self,
        reqs: Sequence[Any],
        *,
        k_neural: int = 5,
        max_burst: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loopy-style dynamic copy-lookup burst (`[neural] + [0..112 copy]`) for SGLang."""
        rid_key = tuple(getattr(r, "rid", r) for r in reqs)
        if self._cached_rids == rid_key and self._cached_slot_t is not None:
            slot_t = self._cached_slot_t
        else:
            if any(_is_dummy_req(r) for r in reqs):
                B = len(reqs)
                z = torch.zeros((B,), dtype=torch.int32, device=self.runtime.device)
                return torch.full((B, int(max_burst)), -1, dtype=torch.int32, device=self.runtime.device), z, z
            sids = [self.slots.get_or_alloc(rid)[0] for rid in rid_key]
            slot_t = self.slots.stage_slots(sids)
        return self.runtime.propose_dynamic_burst(slot_t, k_neural=k_neural, max_burst=max_burst)

    @torch.no_grad()
    def finish_or_retract(self, reqs: Sequence[Any]) -> None:
        """Reset slots on both normal completion and RadixAttention retraction."""
        self._cached_rids = None
        self._cached_slot_t = None
        rids = [getattr(r, "rid", r) for r in reqs if not _is_dummy_req(r)]
        freed = self.slots.release(rids)
        if freed.numel() > 0:
            self._last_proposed_k[freed.to(torch.long)] = 0
            self.runtime.on_finish(freed)

    @torch.no_grad()
    def reset_after_warmup(self) -> None:
        """Call right after SGLang warmup / graph capture so Request #1 starts pristine."""
        self._cached_rids = None
        self._cached_slot_t = None
        self.slots.reset_all()
        self._last_proposed_k.zero_()
        self.runtime.reset_all_state()
