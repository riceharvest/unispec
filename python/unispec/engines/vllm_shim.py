"""Thin (<140-line) vLLM V1 engine shim over zero-weight `UniSpecRuntime`.

Invariants:
  - Zero access to target `embed_tokens`, `lm_head`, or model config geometry.
  - Cold-slot bounded warmup from `all_token_ids_gpu` / `prompt_token_ids` (4096 Tier-1 / 128 S2).
  - Ignores mid-chunked-prefill requests (`has_frontier=False`) until they emit their first frontier token.
  - Slices `hidden_states` strictly at verified/frontier indices (never rejected draft positions).
  - Hooks both normal completion AND preemption/retraction into `on_finish(slot_ids)`.
  - Optional zero-IPC GPU `top16` logprobs tap directly from `rejection_sampler` raw logits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Hashable, Sequence

import torch
import torch.nn.functional as F

from unispec.runtime import RuntimeConfig, SlotTable, UniSpecRuntime, extract_vocab_bytes


_DUMMY_REQ_PREFIXES = ("dummy", "__dummy", "warmup", "cmpl-warmup", "cuda_graph")


def _is_dummy_req_id(rid: Any) -> bool:
    return str(rid).startswith(_DUMMY_REQ_PREFIXES)


class VllmUniSpecShim:
    """Thin vLLM V1 worker shim delegating 100% of drafting & online learning to `UniSpecRuntime`."""

    def __init__(self, runtime: UniSpecRuntime | None = None, cfg: RuntimeConfig | None = None) -> None:
        self.runtime = runtime or UniSpecRuntime(cfg)
        self.slots = SlotTable(self.runtime.cfg.max_slots, device=self.runtime.device)
        self._last_proposed_k = torch.zeros(self.runtime.cfg.max_slots, dtype=torch.int32, device=self.runtime.device)
        self._needs_last_k: bool = True
        self._cached_req_ids: tuple[Hashable, ...] | None = None
        self._cached_slot_t: torch.Tensor | None = None
        self._pending_topk_ids: torch.Tensor | None = None
        self._pending_topk_lp: torch.Tensor | None = None

    def mount_from_vllm(
        self,
        tokenizer: Any,
        *,
        hidden_dim: int | None = None,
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
            tp_group=tp_group,
            pretrained_ckpt=pretrained_ckpt,
            adapter_path=adapter_path,
            model_id=model_id,
        )

    def tap_rejection_sampler_logits(self, raw_verify_logits: torch.Tensor, k_top: int = 16) -> None:
        """Optional zero-IPC GPU `top16` tap called inside `rejection_sampler` before rejected slots drop."""
        if raw_verify_logits.numel() == 0:
            return
        lps = F.log_softmax(raw_verify_logits.detach().float(), dim=-1)
        kk = min(int(k_top), int(lps.shape[-1]))
        top_lp, top_ids = torch.topk(lps, k=kk, dim=-1)
        self._pending_topk_ids = top_ids.to(dtype=torch.int32)
        self._pending_topk_lp = top_lp.to(dtype=torch.bfloat16)

    @torch.no_grad()
    def observe_step(
        self,
        req_ids: Sequence[Hashable],
        committed_tokens: torch.Tensor,            # [B] or [B, T] int32
        *,
        has_frontier: Sequence[bool] | None = None,  # False for mid-chunked-prefill rows
        prompt_tokens_by_req: dict[Hashable, torch.Tensor] | None = None,
        accepted_mask: torch.Tensor | None = None,
        frontier_hidden_states: torch.Tensor | None = None,  # strictly verified frontier rows [B, D]
        topk_ids: torch.Tensor | None = None,
        topk_logprobs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Observe verified tokens + frontier hidden states from a vLLM V1 step (zero host sync in steady state)."""
        active_indices: list[int] = []
        sids: list[int] = []
        cold_sids: list[int] = []
        cold_prompts: list[torch.Tensor] = []
        for idx, rid in enumerate(req_ids):
            if _is_dummy_req_id(rid):
                continue
            if has_frontier is not None and not bool(has_frontier[idx]):
                continue  # Guard: skip mid-chunked-prefill requests until first frontier token
            sid, is_new = self.slots.get_or_alloc(rid)
            if sid >= 0 and (is_new or not self.slots.is_warmed(sid)):
                if prompt_tokens_by_req is not None and rid in prompt_tokens_by_req:
                    cold_sids.append(sid)
                    cold_prompts.append(prompt_tokens_by_req[rid])
                self.slots.mark_warmed(sid)
            active_indices.append(idx)
            sids.append(sid)
        if cold_sids:
            self.runtime.warmup_prompts_batch(cold_sids, cold_prompts)

        if not active_indices:
            return self.slots.stage_slots([])

        slot_t = self.slots.stage_slots(sids)
        if len(active_indices) == len(req_ids):
            toks_act = committed_tokens
            acc_act = accepted_mask
            h_act = frontier_hidden_states
            ti_act = topk_ids if topk_ids is not None else self._pending_topk_ids
            tlp_act = topk_logprobs if topk_logprobs is not None else self._pending_topk_lp
        else:
            idx_t = torch.tensor(active_indices, dtype=torch.long, device=committed_tokens.device)
            toks_act = committed_tokens.index_select(0, idx_t)
            acc_act = accepted_mask.index_select(0, idx_t) if accepted_mask is not None else None
            h_act = frontier_hidden_states.index_select(0, idx_t) if frontier_hidden_states is not None else None
            ti_src = topk_ids if topk_ids is not None else self._pending_topk_ids
            tlp_src = topk_logprobs if topk_logprobs is not None else self._pending_topk_lp
            ti_act = ti_src.index_select(0, idx_t) if ti_src is not None else None
            tlp_act = tlp_src.index_select(0, idx_t) if tlp_src is not None else None

        if len(active_indices) == len(req_ids):
            self._cached_req_ids = tuple(req_ids)
            self._cached_slot_t = slot_t
        else:
            self._cached_req_ids = None
            self._cached_slot_t = None

        if acc_act is not None and toks_act.ndim == 2 and toks_act.shape[1] > 1:
            self._needs_last_k = False
        elif acc_act is None and toks_act.ndim == 2:
            self._needs_last_k = True
            s_c = slot_t.to(device=self.runtime.device, dtype=torch.long).clamp(0, self.runtime.cfg.max_slots - 1)
            valid_s = (slot_t >= 0) & (slot_t < self.runtime.cfg.max_slots)
            k_prev = self._last_proposed_k[s_c].to(torch.float32)
            n_acc = ((toks_act >= 0).sum(dim=1).to(torch.float32) - 1.0).clamp(min=0.0)
            has_prop = valid_s & (k_prev > 0.0)
            acc_act = torch.where(has_prop, (n_acc / k_prev.clamp(min=1.0)).clamp(0.0, 1.0), torch.full_like(k_prev, -1.0))

        self._pending_topk_ids = None
        self._pending_topk_lp = None
        if ti_act is not None and ti_act.shape[0] != toks_act.shape[0]:
            ti_act = None
            tlp_act = None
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
    def propose_step(
        self,
        req_ids: Sequence[Hashable],
        K: int = 5,
        *,
        n_prefill_chunk: int = 0,
    ) -> torch.Tensor:
        """Zero-sync `[B, K]` int32 draft proposals for scheduled decode requests (`-1` on overflow or dummy)."""
        req_key = tuple(req_ids)
        if self._cached_req_ids == req_key and self._cached_slot_t is not None:
            slot_t = self._cached_slot_t
        else:
            if any(_is_dummy_req_id(r) for r in req_ids):
                return torch.full((len(req_ids), int(K)), -1, dtype=torch.int32, device=self.runtime.device)
            sids = [self.slots.get_or_alloc(rid)[0] for rid in req_ids]
            slot_t = self.slots.stage_slots(sids)
        drafts = self.runtime.propose(slot_t, K=K, n_prefill_chunk=n_prefill_chunk)
        if self._needs_last_k and self.runtime.is_tp_master and slot_t.numel() > 0:
            s_c = slot_t.to(device=self.runtime.device, dtype=torch.long).clamp(0, self.runtime.cfg.max_slots - 1)
            valid_s = (slot_t >= 0) & (slot_t < self.runtime.cfg.max_slots)
            k_eff = (drafts >= 0).sum(dim=1).to(torch.int32)
            self._last_proposed_k[s_c] = torch.where(valid_s, k_eff, self._last_proposed_k[s_c])
        return drafts

    @torch.no_grad()
    def on_requests_finished_or_preempted(self, req_ids: Sequence[Hashable]) -> None:
        """Clean up both completed AND preempted/retracted vLLM requests so slots never leak state."""
        self._cached_req_ids = None
        self._cached_slot_t = None
        freed = self.slots.release([r for r in req_ids if not _is_dummy_req_id(r)])
        if freed.numel() > 0:
            self._last_proposed_k[freed.to(torch.long)] = 0
            self.runtime.on_finish(freed)

    @torch.no_grad()
    def reset_after_warmup(self) -> None:
        """Call right after vLLM `profile_run()` / `capture_model()` so Request #1 starts pristine."""
        self._cached_req_ids = None
        self._cached_slot_t = None
        self.slots.reset_all()
        self._last_proposed_k.zero_()
        self.runtime.reset_all_state()
