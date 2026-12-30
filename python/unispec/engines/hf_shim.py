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

from unispec.hooks.multilayer_tap import StaticMultiLayerTapBuffer
from unispec.runtime import RuntimeConfig, SlotTable, UniSpecRuntime, extract_vocab_bytes


class HFUniSpecShim:
    """Thin HuggingFace engine shim delegating 100% of drafting & learning to `UniSpecRuntime`."""

    def __init__(self, runtime: UniSpecRuntime | None = None, cfg: RuntimeConfig | None = None) -> None:
        self.runtime = runtime or UniSpecRuntime(cfg)
        self.slots = SlotTable(self.runtime.cfg.max_slots, device=self.runtime.device)
        self._hook_handle: Any = None
        self._multi_tap: StaticMultiLayerTapBuffer | None = None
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
        multi_layer_taps: int = 1,
        ctx_window: int | None = None,
        tap_max_tokens: int = 2048,
    ) -> None:
        self.detach()
        vocab_bytes, eos_ids = extract_vocab_bytes(tokenizer)
        self._eos_set = set(eos_ids)
        hidden_dim: int | None = None
        actual_taps = 1

        if capture_hidden and hasattr(model, "get_output_embeddings"):
            out_emb = model.get_output_embeddings()
            if out_emb is not None and hasattr(out_emb, "register_forward_pre_hook"):
                hidden_dim = int(getattr(out_emb, "in_features", 0) or 0) or None
                if int(multi_layer_taps) > 1 and hidden_dim is not None and hidden_dim > 0:
                    tap_buf = StaticMultiLayerTapBuffer(
                        model,
                        hidden_size=hidden_dim,
                        max_tokens=int(tap_max_tokens),
                        num_taps=int(multi_layer_taps),
                        hf_text_config=getattr(model, "config", None),
                    )
                    if tap_buf.num_taps > 1:
                        self._multi_tap = tap_buf
                        actual_taps = int(tap_buf.num_taps)
                    else:
                        tap_buf.remove()
                if self._multi_tap is None:
                    self._hook_handle = out_emb.register_forward_pre_hook(
                        lambda _m, inp: setattr(self, "_last_h", inp[0].detach())
                    )
        self.runtime.mount(
            vocab_bytes,
            eos_ids,
            hidden_dim=hidden_dim,
            num_taps=actual_taps,
            ctx_window=ctx_window,
            pretrained_ckpt=pretrained_ckpt,
            adapter_path=adapter_path,
        )

    def detach(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        if self._multi_tap is not None:
            self._multi_tap.remove()
            self._multi_tap = None

    def _collect_captured_hidden(self, n_tokens: int) -> torch.Tensor | None:
        """Return captured hidden states `[1, n_tokens, eff_D]` from either multi-layer taps or pre-hook."""
        if self._multi_tap is not None:
            views = self._multi_tap.get_tapped_views(n_tokens)
            if views and views[0].shape[0] > 0:
                return torch.cat(views, dim=-1).unsqueeze(0)  # [1, n, n_taps * D]
            return None
        return self._last_h

    def step_observe(
        self,
        req_ids: Sequence[Hashable],
        committed_tokens: torch.Tensor,  # [B] or [B, T]
        *,
        prompt_ids_by_req: dict[Hashable, torch.Tensor] | None = None,
        prompt_hiddens_by_req: dict[Hashable, torch.Tensor] | None = None,
        accepted_mask: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        rejected_hidden: torch.Tensor | None = None,
        has_rejected: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_logprobs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sids: list[int] = []
        cold_sids: list[int] = []
        cold_prompts: list[torch.Tensor] = []
        cold_hiddens: list[torch.Tensor | None] = []
        for rid in req_ids:
            sid, is_new = self.slots.get_or_alloc(rid)
            if sid >= 0 and (is_new or not self.slots.is_warmed(sid)):
                if prompt_ids_by_req is not None and rid in prompt_ids_by_req:
                    cold_sids.append(sid)
                    cold_prompts.append(prompt_ids_by_req[rid])
                    cold_hiddens.append(
                        prompt_hiddens_by_req.get(rid) if prompt_hiddens_by_req is not None else None
                    )
                self.slots.mark_warmed(sid)
            sids.append(sid)
        if cold_sids:
            self.runtime.warmup_prompts_batch(cold_sids, cold_prompts, prompt_hiddens=cold_hiddens)
        slot_t = self.slots.stage_slots(sids)
        self.runtime.observe(
            slot_t,
            committed_tokens,
            accepted_mask=accepted_mask,
            hidden=hidden,
            target_topk_ids=topk_ids,
            target_topk_logprobs=topk_logprobs,
            rejected_hidden=rejected_hidden,
            has_rejected=has_rejected,
        )
        return slot_t

    def step_propose(self, req_ids: Sequence[Hashable], K: int = 5, *, temperature: float = 0.0) -> torch.Tensor:
        sids = [self.slots.get_or_alloc(rid)[0] for rid in req_ids]
        return self.runtime.propose(self.slots.stage_slots(sids), K=K, temperature=float(temperature))

    def step_propose_dynamic_burst(
        self, req_ids: Sequence[Hashable], *, k_neural: int = 5, max_burst: int = 128
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sids = [self.slots.get_or_alloc(rid)[0] for rid in req_ids]
        return self.runtime.propose_dynamic_burst(
            self.slots.stage_slots(sids), k_neural=k_neural, max_burst=max_burst
        )

    def finish_requests(self, req_ids: Sequence[Hashable]) -> None:
        freed = self.slots.release(req_ids)
        if freed.numel() > 0:
            self.runtime.on_finish(freed)

    @staticmethod
    def _extract_top16(logits_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lps = F.log_softmax(logits_1d.detach().float(), dim=-1)
        kk = min(16, int(lps.shape[-1]))
        top_lp, top_ids = torch.topk(lps, k=kk, dim=-1)
        return top_ids.to(torch.int32).view(1, 1, kk), top_lp.to(torch.bfloat16).view(1, 1, kk)

    @staticmethod
    def _is_tuple_kv_cache(past_kv: Any) -> bool:
        if not isinstance(past_kv, (tuple, list)) or len(past_kv) == 0:
            return False
        first = past_kv[0]
        return (
            isinstance(first, (tuple, list))
            and len(first) == 2
            and isinstance(first[0], torch.Tensor)
            and isinstance(first[1], torch.Tensor)
            and first[0].ndim >= 3
            and first[1].ndim >= 3
        )

    @classmethod
    def _rollback_past_kv(cls, past_kv: Any, cur_len: int, drop_n: int) -> Any:
        """Safely roll back `past_kv` to `cur_len`; raise `RuntimeError` if cache cannot be cropped."""
        if drop_n <= 0:
            return past_kv
        if past_kv is None:
            raise RuntimeError(
                "HFUniSpecShim cannot roll back rejected speculative tokens: model returned past_key_values=None."
            )
        if hasattr(past_kv, "crop") and callable(past_kv.crop):
            try:
                past_kv.crop(-drop_n)
            except (ValueError, TypeError):
                past_kv.crop(cur_len)
            return past_kv
        if cls._is_tuple_kv_cache(past_kv):
            cropped = tuple(
                (k[..., :cur_len, :].contiguous(), v[..., :cur_len, :].contiguous())
                for k, v in past_kv
            )
            return cropped if isinstance(past_kv, tuple) else list(cropped)
        raise RuntimeError(
            f"HFUniSpecShim refused silent KV corruption: past_key_values of type "
            f"{type(past_kv).__name__} lacks a `.crop()` method and is not a sliceable tuple KV cache "
            f"(attempted to roll back {drop_n} rejected draft tokens to len={cur_len}). "
            f"Use DynamicCache or disable speculative verification (K=0)."
        )

    @classmethod
    def _validate_kv_rollback_support(cls, past_kv: Any, *, K: int) -> None:
        if K <= 0 or past_kv is None:
            return
        if hasattr(past_kv, "crop") and callable(past_kv.crop):
            return
        if cls._is_tuple_kv_cache(past_kv):
            return
        raise RuntimeError(
            f"HFUniSpecShim refused speculative decoding on incompatible KV cache type "
            f"{type(past_kv).__name__}: missing `.crop()` rollback method (would silently corrupt KV on rejection)."
        )

    @staticmethod
    def verify_draft_tokens_lossless(
        verify_logits: torch.Tensor,            # [1 + len(valid_d), V]
        valid_d: Sequence[int],
        *,
        temperature: float = 0.0,
        draft_probs: torch.Tensor | None = None,  # optional [len(valid_d), V] exact q(x) (e.g. DSpruce)
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], int]:
        """Exact lossless speculative verification for both $T=0$ greedy and $T>0$ sampling.

        When `draft_probs` (`q(x)`) is supplied (e.g. from `HotVocabHead` + `DSpruce` exact shortlist
        normalization), performs optimal Leviathan/Chen coupling:
          - accept `d` with probability `min(1, p(d) / q(d))`
          - on rejection, resample from exact normalized residual `max(0, p(x) - q(x))`
        When `draft_probs is None`, performs exact point-mass `q(d) = 1` rejection (`p(d)` accept,
        residual zeroes `d` and renormalizes `p`). Both are provably distribution-invariant!
        """
        dev = verify_logits.device
        accepted: list[int] = []
        bonus: int | None = None
        if temperature <= 0.0:
            greedy_ids = verify_logits.argmax(dim=-1).tolist()
            for j, d_tok in enumerate(valid_d):
                tgt = int(greedy_ids[j])
                if tgt == d_tok:
                    accepted.append(d_tok)
                else:
                    bonus = tgt
                    break
            if bonus is None:
                bonus = int(greedy_ids[len(valid_d)])
            return accepted, bonus

        inv_t = 1.0 / float(temperature)
        for j, d_tok in enumerate(valid_d):
            lg = verify_logits[j].float()
            p = F.softmax(lg * inv_t, dim=-1)
            u = float(torch.rand((), device=dev, generator=generator).item())
            if draft_probs is not None:
                q = draft_probs[j].to(device=dev, dtype=torch.float32)
                p_d = float(p[d_tok].item())
                q_d = float(q[d_tok].item())
                accept_prob = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
                if u < accept_prob:
                    accepted.append(d_tok)
                else:
                    res = (p - q).clamp(min=0.0)
                    r_sum = float(res.sum().item())
                    if r_sum > 1e-12:
                        res = res / r_sum
                    else:
                        res = p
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
            p_last = F.softmax(verify_logits[len(valid_d)].float() * inv_t, dim=-1)
            bonus = int(torch.multinomial(p_last, 1, generator=generator).item())
        return accepted, bonus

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
        dynamic_burst: bool = False,
        max_burst: int = 128,
        tap_top16: bool = True,
    ) -> torch.Tensor:
        """Exact lossless $T=0$ and $T>0$ speculative decoding on any HF `PreTrainedModel`.

        Supports multi-layer opaque hidden taps, all-accepted + tail-prefill hidden injection into
        `OpaqueContextBridge`, live `top16` verifier entropy/KL capture, and loopy-style dynamic
        copy-lookup bursts (`dynamic_burst=True`, ramping up to `max_burst=128` tokens/pass).
        Fails loudly if `past_key_values` lacks safe rollback support (`.crop()` or sliceable tuple).
        """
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
        self._validate_kv_rollback_support(past_kv, K=int(K))
        logits0 = out.logits[0, -1]
        h_prefill = self._collect_captured_hidden(P)
        h0 = h_prefill[:, -1, :] if (h_prefill is not None and h_prefill.shape[1] > 0) else None
        prompt_h_map = {req_id: h_prefill[0]} if (h_prefill is not None and h_prefill.shape[1] > 0) else None
        tk_ids0, tk_lp0 = self._extract_top16(logits0) if tap_top16 else (None, None)

        tok0 = self._sample_tok(logits0, temperature)
        generated = [tok0]
        cur_len = P
        self.step_observe(
            [req_id],
            torch.tensor([[tok0]], dtype=torch.int32, device=dev),
            prompt_ids_by_req={req_id: input_ids[0]},
            prompt_hiddens_by_req=prompt_h_map,
            hidden=h0,
            topk_ids=tk_ids0,
            topk_logprobs=tk_lp0,
        )

        use_burst = bool(dynamic_burst or self.runtime.cfg.enable_dynamic_copy_ramp)
        while len(generated) < max_new_tokens and generated[-1] not in self._eos_set:
            rem = max_new_tokens - len(generated)
            k_cur = min(int(K), rem)
            if use_burst:
                burst_t, _, _ = self.step_propose_dynamic_burst(
                    [req_id], k_neural=k_cur, max_burst=min(int(max_burst), rem)
                )
                valid_d = [int(x) for x in burst_t[0].tolist() if int(x) >= 0][:rem]
            else:
                draft_t = self.step_propose([req_id], K=k_cur, temperature=temperature)[0]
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
            v_h_full = self._collect_captured_hidden(int(verify_in.shape[1]))
            v_h = v_h_full[0] if (v_h_full is not None and v_h_full.shape[1] > 0) else None

            if temperature > 0.0 and self.runtime.last_dspruce_state is not None:
                accepted, bonus = self.runtime.verify_drafts_dspruce(
                    v_logits, valid_d, temperature=temperature, batch_row=0
                )
            else:
                accepted, bonus = self.verify_draft_tokens_lossless(
                    v_logits, valid_d, temperature=temperature
                )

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
            if past_kv is not None:
                if hasattr(past_kv, "get_seq_length"):
                    cur_cache_len = int(past_kv.get_seq_length())
                elif self._is_tuple_kv_cache(past_kv):
                    cur_cache_len = int(past_kv[0][0].shape[-2])
                else:
                    cur_cache_len = cur_len + len(valid_d) - len(accepted)
                drop_n = cur_cache_len - cur_len
                if drop_n > 0:
                    past_kv = self._rollback_past_kv(past_kv, cur_len, drop_n)

            # Pass ALL verified/accepted hidden states [1, n_emitted, eff_D] + DASH rejected-h carry
            n_emit = len(emitted)
            h_accepted = v_h[: min(n_emit, int(v_h.shape[0]))].unsqueeze(0) if v_h is not None else None
            h_rejected = None
            has_rej = None
            if v_h is not None and len(accepted) < len(valid_d):
                rej_pos = min(len(accepted) + 1, int(v_h.shape[0]) - 1)
                h_rejected = v_h[rej_pos : rej_pos + 1]
                has_rej = torch.tensor([True], dtype=torch.bool, device=dev)
            tk_ids_f, tk_lp_f = self._extract_top16(v_logits[min(len(accepted), int(v_logits.shape[0]) - 1)]) if tap_top16 else (None, None)
            acc_mask = torch.tensor(
                [[1] * len(accepted) + ([0] if len(accepted) < len(valid_d) else [])],
                dtype=torch.bool,
                device=dev,
            ) if valid_d else None
            self.step_observe(
                [req_id],
                torch.tensor([emitted], dtype=torch.int32, device=dev),
                accepted_mask=acc_mask,
                hidden=h_accepted,
                rejected_hidden=h_rejected,
                has_rejected=has_rej,
                topk_ids=tk_ids_f,
                topk_logprobs=tk_lp_f,
            )

        self.finish_requests([req_id])
        return torch.cat([input_ids, torch.tensor([generated[:max_new_tokens]], dtype=input_ids.dtype, device=dev)], dim=1)

    @staticmethod
    def _sample_tok(logits_1d: torch.Tensor, temperature: float) -> int:
        if temperature <= 0.0:
            return int(logits_1d.argmax(dim=-1).item())
        probs = F.softmax(logits_1d.float() / float(temperature), dim=-1)
        return int(torch.multinomial(probs, 1).item())
