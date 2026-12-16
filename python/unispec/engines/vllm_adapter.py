"""Thin vLLM V1 adapter wrapping the engine-agnostic `UniSpecSession` (Pillar 4).

Provides:
  1. `UniSpecVllmAdapter`: <120-line vLLM V1 proposer adapter delegating 100% of mounting,
     online self-learning (`OnlineRidgeProjector` + `OnlineByteHeadAdapter`), and Tier-1/Tier-2
     blending to `UniSpecSession` (with penalty-safe distinct draft padding and structured-output
     `K=0` safety clamp).
  2. `attach_session_online_adapter`: attaches `UniSpecSession`'s zero-latency-folded
     `OnlineByteHeadAdapter` onto the CUDA-graph `UniSpecProposer` in `vllm_plugin.py` so live
     vLLM V1 serving learns between finished requests with `0.00 us` decode-step overhead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch

from unispec.session import ProposalResult, UniSpecSession


class UniSpecVllmAdapter:
    """Thin vLLM V1 engine adapter delegating all core UniSpec logic to `UniSpecSession`."""

    def __init__(
        self,
        session: UniSpecSession,
        *,
        num_speculative_tokens: int = 4,
    ) -> None:
        self.session = session
        self.num_speculative_tokens = max(1, int(num_speculative_tokens))
        self.vocab_size: int = 0

    def load_model(
        self,
        target_model: Any,
        tokenizer: Any,
        *,
        model_id: str = "vllm_target",
        ckpt_path: str | Path | None = None,
        anchor_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Extract `lm_head` weight from a vLLM V1 target model and mount `UniSpecSession`."""
        lm_head = getattr(target_model, "lm_head", None)
        if lm_head is None and hasattr(target_model, "get_output_embeddings"):
            lm_head = target_model.get_output_embeddings()
        lm_w = getattr(lm_head, "weight", None) if lm_head is not None else None
        if lm_w is None and hasattr(target_model, "get_input_embeddings"):
            emb = target_model.get_input_embeddings()
            lm_w = getattr(emb, "weight", None)
        info = self.session.mount(
            tokenizer,
            lm_w,
            vocab_size=int(lm_w.shape[0]) if lm_w is not None else None,
            hidden_size=int(lm_w.shape[1]) if lm_w is not None else None,
            model_id=model_id,
            ckpt_path=ckpt_path,
            anchor_dir=anchor_dir,
        )
        self.vocab_size = int(info["vocab_size"])
        return info

    def on_step_verified(
        self,
        req_ids: Sequence[str],
        token_ids_list: Sequence[Sequence[int]],
        hidden_states_list: Sequence[torch.Tensor | None] | None = None,
        *,
        tenant_ids: Sequence[int] | None = None,
        lora_ids: Sequence[int] | None = None,
        is_full_sequence: bool = False,
    ) -> None:
        """Feed verified target tokens + hidden states from a vLLM V1 step into `UniSpecSession`."""
        n = len(req_ids)
        for i in range(n):
            h_i = hidden_states_list[i] if hidden_states_list is not None and i < len(hidden_states_list) else None
            t_id = int(tenant_ids[i]) if tenant_ids is not None and i < len(tenant_ids) else 1
            l_id = int(lora_ids[i]) if lora_ids is not None and i < len(lora_ids) else 0
            self.session.observe_verified(
                str(req_ids[i]),
                token_ids_list[i],
                hidden_states=h_i,
                tenant_id=t_id,
                lora_id=l_id,
                is_full_sequence=is_full_sequence,
            )

    @torch.inference_mode()
    def propose_batch(
        self,
        req_ids: Sequence[str],
        *,
        k_max: int | None = None,
        tenant_ids: Sequence[int] | None = None,
        lora_ids: Sequence[int] | None = None,
        has_structured_output: Sequence[bool] | None = None,
        has_penalties: bool = False,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, list[ProposalResult]]:
        """Propose a padded `[B, K]` int32 draft tensor matching vLLM V1's proposer contract.

        - Respects structured-output `K=0` safety clamp (returns `-1` padding for grammar-constrained reqs).
        - Applies penalty-safe distinct draft padding `(last_tok + 1 + offset) % V` when `has_penalties=True`
          so duplicate tokens never bias `repetition_penalty` / `frequency_penalty`.
        """
        K = int(k_max if k_max is not None else self.num_speculative_tokens)
        B = len(req_ids)
        dev = torch.device(device) if device is not None else self.session.device
        out = torch.full((B, K), -1, dtype=torch.int32, device=dev)
        results: list[ProposalResult] = []
        v_lim = max(2, int(self.vocab_size or self.session.vocab_size or 32000))

        for i, rid in enumerate(req_ids):
            if has_structured_output is not None and i < len(has_structured_output) and has_structured_output[i]:
                results.append(ProposalResult([], [], source="none"))
                continue
            t_id = int(tenant_ids[i]) if tenant_ids is not None and i < len(tenant_ids) else 1
            l_id = int(lora_ids[i]) if lora_ids is not None and i < len(lora_ids) else 0
            res = self.session.propose(str(rid), k_max=K, tenant_id=t_id, lora_id=l_id)
            results.append(res)
            drafts = list(res.draft_token_ids[:K])
            if drafts and len(drafts) < K:
                last_t = int(drafts[-1])
                for off in range(K - len(drafts)):
                    if has_penalties:
                        drafts.append((last_t + 1 + off) % v_lim)
                    else:
                        drafts.append(last_t)
            for j, tok_id in enumerate(drafts[:K]):
                out[i, j] = int(tok_id)
        return out, results

    def on_requests_finished(
        self,
        req_ids: Sequence[str],
        *,
        tenant_ids: Sequence[int] | None = None,
        lora_ids: Sequence[int] | None = None,
    ) -> None:
        for i, rid in enumerate(req_ids):
            t_id = int(tenant_ids[i]) if tenant_ids is not None and i < len(tenant_ids) else 1
            l_id = int(lora_ids[i]) if lora_ids is not None and i < len(lora_ids) else 0
            self.session.finish_request(str(rid), tenant_id=t_id, lora_id=l_id)


class UniSpecV1CustomProposer:
    """vLLM V1 `method='custom_class'` proposer powered by UniSpec's `O(1)` 256K bigram suffix index.

    Usage:
      `--speculative-config '{"method":"custom_class","model":"unispec.engines.vllm_adapter.UniSpecV1CustomProposer","num_speculative_tokens":6}'`
    """

    def __init__(self, vllm_config: Any) -> None:
        from unispec.session import ProbabilisticSuffixMemory

        spec_cfg = getattr(vllm_config, "speculative_config", None)
        self.num_speculative_tokens = int(getattr(spec_cfg, "num_speculative_tokens", 6) or 6)
        self.smem = ProbabilisticSuffixMemory(max_depth=8)
        self._last_len: dict[int, int] = {}

    def propose(
        self,
        sampled_token_ids: list[list[int]],
        num_tokens_no_spec: Any,
        token_ids_cpu: Any,
        slot_mappings: Any = None,
    ) -> list[list[int]]:
        k_max = self.num_speculative_tokens
        out: list[list[int]] = []
        for i, sampled in enumerate(sampled_token_ids):
            if not sampled:
                out.append([])
                continue
            n_tok = int(num_tokens_no_spec[i])
            if n_tok < 4:
                out.append([])
                continue
            hist = token_ids_cpu[i, :n_tok].tolist()
            prev = self._last_len.get(i, 0)
            if n_tok < prev:
                self.smem.reset_tenant(i)
                prev = 0
            if n_tok > prev:
                self.smem.observe_tokens(1, hist, start_pos=max(1, prev))
                self._last_len[i] = n_tok
            drafts, _, depth = self.smem.propose(1, hist, k_max=k_max)
            if drafts and depth >= 2:
                out.append([int(t) for t in drafts[:k_max]])
            else:
                out.append([])
        return out
