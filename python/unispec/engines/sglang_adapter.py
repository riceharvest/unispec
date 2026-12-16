"""Thin SGLang Spec-V2 / RadixAttention worker adapter delegating to `SglangUniSpecShim` (`UniSpecRuntime` 1D_S2).

Zero hard dependency on `sglang` at import time: re-exports `SglangUniSpecShim` and exposes
`UniSpecSGLangAdapter` delegating 100% to the zero-weight `UniSpecRuntime` (legacy `UniSpecSession` retired).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from unispec.engines.sglang_shim import SglangUniSpecShim
from unispec.runtime import RuntimeConfig, UniSpecRuntime


@dataclass
class SGLangDraftBatch:
    """Draft batch returned to an SGLang speculative decoding worker."""

    draft_token_ids: torch.Tensor   # [B, K] int32 (-1 where absent)
    draft_lengths: torch.Tensor     # [B] int32 valid draft count per request
    sources: list[str]              # per-request source ("runtime_v2")


class UniSpecSGLangAdapter:
    """Thin SGLang speculative worker adapter delegating 100% to `SglangUniSpecShim`."""

    def __init__(
        self,
        runtime: UniSpecRuntime | None = None,
        *,
        cfg: RuntimeConfig | None = None,
        num_draft_tokens: int = 5,
    ) -> None:
        self.shim = SglangUniSpecShim(runtime=runtime, cfg=cfg)
        self.num_draft_tokens = max(1, int(num_draft_tokens))

    def init_model(
        self,
        target_model: Any,
        tokenizer: Any,
        *,
        hidden_dim: int | None = None,
        tp_group: Any | None = None,
        pretrained_ckpt: str | Path | None = None,
        adapter_path: str | Path | None = None,
        **_legacy_kwargs: Any,
    ) -> dict[str, Any]:
        if hidden_dim is None and target_model is not None:
            cfg = getattr(target_model, "config", None)
            txt = getattr(cfg, "text_config", cfg)
            hidden_dim = int(getattr(txt, "hidden_size", 0) or 0) or None
        self.shim.init_worker(
            tokenizer,
            hidden_dim=hidden_dim,
            tp_group=tp_group,
            pretrained_ckpt=pretrained_ckpt,
            adapter_path=adapter_path,
        )
        return {"runtime_v2": True, "hidden_dim": hidden_dim}

    def verify_feedback(
        self,
        reqs: Sequence[Any],
        verified_tokens: torch.Tensor,
        *,
        is_chunked_prefill: Sequence[bool] | None = None,
        accepted_mask: torch.Tensor | None = None,
        captured_hidden: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_logprobs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.shim.verify_feedback(
            reqs,
            verified_tokens,
            is_chunked_prefill=is_chunked_prefill,
            accepted_mask=accepted_mask,
            captured_hidden=captured_hidden,
            topk_ids=topk_ids,
            topk_logprobs=topk_logprobs,
        )

    def draft_batch(self, reqs: Sequence[Any], num_draft_tokens: int | None = None) -> SGLangDraftBatch:
        K = int(num_draft_tokens or self.num_draft_tokens)
        ids = self.shim.draft_batch(reqs, K=K)
        lens = (ids >= 0).sum(dim=1).to(torch.int32)
        return SGLangDraftBatch(draft_token_ids=ids, draft_lengths=lens, sources=["runtime_v2"] * len(reqs))

    def finish_batch(self, reqs: Sequence[Any]) -> None:
        self.shim.finish_or_retract(reqs)

    def reset_after_warmup(self) -> None:
        self.shim.reset_after_warmup()


__all__ = ["SGLangDraftBatch", "SglangUniSpecShim", "UniSpecSGLangAdapter"]
