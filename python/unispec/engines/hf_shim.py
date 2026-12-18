"""Thin (<145-line) HuggingFace `PreTrainedModel` shim over zero-weight `UniSpecRuntime`.

Invariants:
  - NEVER passes `output_hidden_states=True` (zero extra layer activation VRAM).
  - Registers a single forward pre-hook on `model.get_output_embeddings()` (falls back cleanly
    to `hidden=None` if absent) — works on CausalLMs, Gemma-3/4 VLMs, and SSMs/LFM.
  - Lossless $T=0$ greedy AND $T>0$ point-mass rejection sampling (`logits[d_k] = -inf` residual
    bonus + `DynamicCache.crop(valid_len)`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Hashable, Sequence

import torch
import torch.nn.functional as F

from unispec.runtime import RuntimeConfig, SlotTable, UniSpecRuntime, extract_vocab_bytes


class HFUniSpecShim:
    """Thin HuggingFace engine shim delegating 100% of drafting & learning to `UniSpecRuntime`."""

    def __init__(self, runtime: UniSpecRuntime | None = None, cfg: RuntimeConfig | None = None) -> None:
        self.runtime = runtime or UniSpecRuntime(cfg)
        self.slots = SlotTable(self.runtime.cfg.max_slots, device=self.runtime.device)
        self._hook_handle: Any = None
        self._last_h: torch.Tensor | None = None
        self._eos_set: set[int] = set()

    def attach(
        self,
        model: Any,
        tokenizer: Any,
        *,
        pretrained_ckpt: str | Path | None = None,
        adapter_path: str | Path | None = None,
        capture_hidden: bool = True,
    ) -> None:
        self.detach()
        vocab_bytes, eos_ids = extract_vocab_bytes(tokenizer)
        self._eos_set = set(eos_ids)
        hidden_dim: int | None = None

        if capture_hidden and hasattr(model, "get_output_embeddings"):
            out_emb = model.get_output_embeddings()
            if out_emb is not None and hasattr(out_emb, "register_forward_pre_hook"):
                hidden_dim = int(getattr(out_emb, "in_features", 0) or 0) or None
                self._hook_handle = out_emb.register_forward_pre_hook(
                    lambda _m, inp: setattr(self, "_last_h", inp[0].detach())
                )
        self.runtime.mount(
            vocab_bytes,
            eos_ids,
            hidden_dim=hidden_dim,
            pretrained_ckpt=pretrained_ckpt,
            adapter_path=adapter_path,
        )

    def detach(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def step_observe(
        self,
        req_ids: Sequence[Hashable],
        committed_tokens: torch.Tensor,  # [B] or [B, T]
        *,
        prompt_ids_by_req: dict[Hashable, torch.Tensor] | None = None,
        accepted_mask: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_logprobs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sids: list[int] = []
        cold_sids: list[int] = []
        cold_prompts: list[torch.Tensor] = []
        for rid in req_ids:
            sid, is_new = self.slots.get_or_alloc(rid)
            if sid >= 0 and (is_new or not self.slots.is_warmed(sid)):
                if prompt_ids_by_req is not None and rid in prompt_ids_by_req:
                    cold_sids.append(sid)
                    cold_prompts.append(prompt_ids_by_req[rid])
                self.slots.mark_warmed(sid)
            sids.append(sid)
        if cold_sids:
            self.runtime.warmup_prompts_batch(cold_sids, cold_prompts)
        slot_t = self.slots.stage_slots(sids)
        self.runtime.observe(
            slot_t,
            committed_tokens,
            accepted_mask=accepted_mask,
            hidden=hidden,
            target_topk_ids=topk_ids,
            target_topk_logprobs=topk_logprobs,
        )
        return slot_t

    def step_propose(self, req_ids: Sequence[Hashable], K: int = 5) -> torch.Tensor:
        sids = [self.slots.get_or_alloc(rid)[0] for rid in req_ids]
        return self.runtime.propose(self.slots.stage_slots(sids), K=K)

    def finish_requests(self, req_ids: Sequence[Hashable]) -> None:
        freed = self.slots.release(req_ids)
        if freed.numel() > 0:
            self.runtime.on_finish(freed)

    @torch.no_grad()
    def generate_speculative(
        self,
        model: Any,
        input_ids: torch.Tensor,  # [1, P]
        *,
        max_new_tokens: int = 64,
        K: int = 5,
        temperature: float = 0.0,
        req_id: Hashable = "hf_0",
    ) -> torch.Tensor:
        """Exact lossless $T=0$ and $T>0$ speculative decoding on any HF `PreTrainedModel`."""
        dev = input_ids.device
        P = int(input_ids.shape[1])
        self._last_h = None
        import inspect
        _sig_params = inspect.signature(model.forward).parameters
        _use_attn_mask = "attention_mask" in _sig_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()
        )
        _prefill_kw = {"attention_mask": torch.ones_like(input_ids)} if _use_attn_mask else {}
        out = model(input_ids=input_ids, use_cache=True, **_prefill_kw)
        past_kv = out.past_key_values
        logits0 = out.logits[0, -1]
        h0 = self._last_h[:, -1, :] if self._last_h is not None else None

        tok0 = self._sample_tok(logits0, temperature)
        generated = [tok0]
        cur_len = P
        self.step_observe(
            [req_id],
            torch.tensor([[tok0]], dtype=torch.int32, device=dev),
            prompt_ids_by_req={req_id: input_ids[0]},
            hidden=h0,
        )

        while len(generated) < max_new_tokens and generated[-1] not in self._eos_set:
            rem = max_new_tokens - len(generated)
            k_cur = min(int(K), rem)
            draft_t = self.step_propose([req_id], K=k_cur)[0]
            valid_d = [int(x) for x in draft_t.tolist() if int(x) >= 0]

            # Forward frontier token + valid draft tokens in one batch step
            verify_in = torch.tensor([[generated[-1]] + valid_d], dtype=torch.long, device=dev)
            _step_kw = (
                {"attention_mask": torch.ones((1, cur_len + verify_in.shape[1]), dtype=torch.long, device=dev)}
                if _use_attn_mask
                else {}
            )
            self._last_h = None
            v_out = model(input_ids=verify_in, past_key_values=past_kv, use_cache=True, **_step_kw)
            past_kv = v_out.past_key_values
            v_logits = v_out.logits[0]  # [1 + len(valid_d), V]
            v_h = self._last_h[0] if self._last_h is not None else None

            accepted: list[int] = []
            bonus: int | None = None
            if temperature <= 0.0:
                greedy_ids = v_logits.argmax(dim=-1).tolist()
                for j, d_tok in enumerate(valid_d):
                    tgt = int(greedy_ids[j])
                    if tgt == d_tok:
                        accepted.append(d_tok)
                    else:
                        bonus = tgt
                        break
                if bonus is None:
                    bonus = int(greedy_ids[len(valid_d)])
            else:
                for j, d_tok in enumerate(valid_d):
                    lg = v_logits[j]
                    probs = F.softmax(lg.float() / float(temperature), dim=-1)
                    if float(torch.rand((), device=dev).item()) < float(probs[d_tok].item()):
                        accepted.append(d_tok)
                    else:
                        # Exact point-mass residual: zero out rejected token and resample
                        lg_res = lg.float().clone()
                        lg_res[d_tok] = float("-inf")
                        bonus = int(torch.multinomial(F.softmax(lg_res / float(temperature), dim=-1), 1).item())
                        break
                if bonus is None:
                    bonus = self._sample_tok(v_logits[len(valid_d)], temperature)

            emitted = accepted + [bonus]
            hit_eos = False
            for e_idx, e_tok in enumerate(emitted):
                if e_tok in self._eos_set:
                    emitted = emitted[: e_idx + 1]
                    hit_eos = True
                    break
            generated.extend(emitted)
            cur_len += len(emitted)
            if hit_eos:
                break
            if hasattr(past_kv, "crop"):
                cur_cache_len = int(past_kv.get_seq_length()) if hasattr(past_kv, "get_seq_length") else (cur_len + len(valid_d) - len(accepted))
                drop_n = cur_cache_len - cur_len
                if drop_n > 0:
                    try:
                        past_kv.crop(-drop_n)
                    except ValueError:
                        past_kv.crop(cur_len)

            # Frontier hidden strictly at the last verified position (never rejected draft positions!)
            h_front = v_h[len(accepted) : len(accepted) + 1] if v_h is not None else None
            acc_mask = torch.tensor(
                [[1] * len(accepted) + ([0] if len(accepted) < len(valid_d) else [])],
                dtype=torch.bool,
                device=dev,
            ) if valid_d else None
            self.step_observe(
                [req_id],
                torch.tensor([emitted], dtype=torch.int32, device=dev),
                accepted_mask=acc_mask,
                hidden=h_front,
            )

        self.finish_requests([req_id])
        return torch.cat([input_ids, torch.tensor([generated[:max_new_tokens]], dtype=input_ids.dtype, device=dev)], dim=1)

    @staticmethod
    def _sample_tok(logits_1d: torch.Tensor, temperature: float) -> int:
        if temperature <= 0.0:
            return int(logits_1d.argmax(dim=-1).item())
        probs = F.softmax(logits_1d.float() / float(temperature), dim=-1)
        return int(torch.multinomial(probs, 1).item())
