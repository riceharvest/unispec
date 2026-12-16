"""Universal Target Contract: fractional residual tap resolver (with full-attention snapping
for hybrid SSM targets), read-only embedding/lm_head mounting, and zero-row-safe dynamic
mask token binding across arbitrary target model architectures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn

DEFAULT_TAP_FRACTIONS: tuple[float, ...] = (0.15, 0.35, 0.55, 0.75, 0.95)
MIN_MASK_EMBED_NORM: float = 1e-3

# Well-known in-vocab unused special token IDs for popular families (non-zero embedding rows)
KNOWN_SAFE_MASK_IDS: tuple[int, ...] = (
    151669,  # Qwen3 / Qwen2.5 official DFlash mask token
    248077,  # Qwen3.5 official DFlash mask token
)


def resolve_tap_indices(
    num_layers: int,
    fractions: Sequence[float] = DEFAULT_TAP_FRACTIONS,
    *,
    full_attention_indices: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Map normalized fractional layer depths into valid, sorted integer layer indices.

    When `full_attention_indices` is provided (e.g., hybrid Gated DeltaNet / Mamba-2 models
    such as `Qwen3.5-4B` where only layers `[3, 7, 11, 15, 19, 23, 27, 31]` are full softmax
    attention), snaps each fractional target depth to the nearest full-attention layer so
    long-context K/V conditioning does not degrade on linear-attention blocks.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if not fractions:
        raise ValueError("fractions must be non-empty")

    raw = []
    for f in fractions:
        if not (0.0 <= f <= 1.0):
            raise ValueError(f"tap fraction must be in [0, 1], got {f}")
        idx = int(round(f * (num_layers - 1)))
        idx = max(0, min(num_layers - 1, idx))
        raw.append(idx)

    if full_attention_indices:
        candidates = sorted(
            {int(i) for i in full_attention_indices if 0 <= int(i) < num_layers}
        )
        if candidates:
            if len(candidates) <= len(fractions):
                return tuple(candidates)
            chosen: list[int] = []
            used: set[int] = set()
            for target in sorted(raw):
                # Pick closest unused full-attention layer
                best = min(
                    (c for c in candidates if c not in used),
                    key=lambda c: (abs(c - target), c),
                )
                used.add(best)
                chosen.append(best)
            return tuple(sorted(chosen))

    if num_layers < len(fractions):
        return tuple(dict.fromkeys(sorted(raw)))

    resolved: list[int] = []
    used = set()
    for idx in sorted(raw):
        cand = idx
        while cand in used and cand + 1 < num_layers:
            cand += 1
        while cand in used and cand - 1 >= 0:
            cand -= 1
        used.add(cand)
        resolved.append(cand)
    return tuple(sorted(resolved))


def _embed_row_norm(embed_weight: torch.Tensor, token_id: int) -> float:
    return float(embed_weight[token_id].detach().float().norm().item())


def bind_mask_token_id(
    vocab_size: int,
    *,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    bos_token_id: int | None = None,
    reserved_unused_ids: Sequence[int] | None = None,
    explicit_mask_token_id: int | None = None,
    embed_weight: torch.Tensor | None = None,
    tokenizer_vocab_size: int | None = None,
    min_embed_norm: float = MIN_MASK_EMBED_NORM,
) -> int:
    """Bind `mask_token_id` dynamically at mount time to a non-zero unused vocab ID.

    Enforces two strict invariants:
      1. `mask_token_id` NEVER collides with `pad_token_id`, `eos_token_id`, or `bos_token_id`.
      2. When `embed_weight` is supplied, `embed_weight[mask_token_id].norm() > min_embed_norm`
         (avoiding zero-initialized tail padding rows like Qwen's `vocab_size - 1`, where
         `RMSNorm(0) = 0` collapses draft representations).
    """
    if vocab_size <= 3:
        raise ValueError(f"vocab_size too small for mask binding: {vocab_size}")

    forbidden = {
        tid for tid in (pad_token_id, eos_token_id, bos_token_id) if tid is not None
    }

    def _is_valid(cid: int) -> bool:
        if not (0 <= cid < vocab_size) or cid in forbidden:
            return False
        if embed_weight is not None:
            if cid >= embed_weight.shape[0]:
                return False
            if _embed_row_norm(embed_weight, cid) <= min_embed_norm:
                return False
        return True

    if explicit_mask_token_id is not None:
        if not (0 <= explicit_mask_token_id < vocab_size):
            raise ValueError(
                f"explicit_mask_token_id={explicit_mask_token_id} out of range [0, {vocab_size})"
            )
        if explicit_mask_token_id in forbidden:
            raise ValueError(
                f"mask_token_id={explicit_mask_token_id} cannot collide with "
                f"pad/eos/bos token IDs ({sorted(forbidden)})"
            )
        if embed_weight is not None:
            row_norm = _embed_row_norm(embed_weight, explicit_mask_token_id)
            if row_norm <= min_embed_norm:
                raise ValueError(
                    f"explicit_mask_token_id={explicit_mask_token_id} points to a zero/near-zero "
                    f"embedding row (norm={row_norm:.6f} <= {min_embed_norm})"
                )
        return explicit_mask_token_id

    if reserved_unused_ids:
        for cid in reserved_unused_ids:
            if _is_valid(int(cid)):
                return int(cid)

    # Check known official non-zero special mask IDs for Qwen3 / Qwen3.5 families first
    for cid in KNOWN_SAFE_MASK_IDS:
        if _is_valid(cid):
            # Only prefer known Qwen special IDs when vocab size is in the matching range
            if (cid == 151669 and 151670 <= vocab_size <= 160000) or (
                cid == 248077 and 248078 <= vocab_size <= 260000
            ):
                return cid

    # Scan downward starting from `tokenizer_vocab_size` (just past real BPE merges where
    # special tokens live) or `vocab_size - 1`, skipping any zero-initialized padding rows.
    scan_start = (
        min(vocab_size - 1, tokenizer_vocab_size + 64)
        if tokenizer_vocab_size is not None
        else vocab_size - 1
    )
    for cid in range(scan_start, -1, -1):
        if _is_valid(cid):
            return cid
    for cid in range(vocab_size - 1, scan_start, -1):
        if _is_valid(cid):
            return cid

    raise RuntimeError(
        "Failed to find a non-zero unused vocab ID for mask_token_id "
        f"(vocab_size={vocab_size}, min_embed_norm={min_embed_norm})"
    )


@dataclass(frozen=True)
class TargetMetadata:
    """Architecture-agnostic metadata exported by the inference runtime on model mount."""

    model_id: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    embed_scale: float = 1.0
    logit_softcap: float | None = None
    pad_token_id: int | None = None
    eos_token_id: int | None = None
    bos_token_id: int | None = None
    mask_token_id: int = -1
    tap_fractions: tuple[float, ...] = DEFAULT_TAP_FRACTIONS
    explicit_tap_indices: tuple[int, ...] | None = None
    include_final_norm_tap: bool = True
    quant_format: str = "bf16"
    has_native_mtp: bool = False
    is_hybrid_ssm: bool = False
    ssm_layer_indices: tuple[int, ...] = ()
    full_attention_indices: tuple[int, ...] = ()
    tokenizer_vocab_size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Infer full_attention_indices for hybrid models if ssm_layer_indices were supplied
        if self.is_hybrid_ssm and not self.full_attention_indices and self.ssm_layer_indices:
            ssm_set = set(self.ssm_layer_indices)
            full_attn = tuple(i for i in range(self.num_layers) if i not in ssm_set)
            object.__setattr__(self, "full_attention_indices", full_attn)

        resolved_mask = bind_mask_token_id(
            self.vocab_size,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
            bos_token_id=self.bos_token_id,
            explicit_mask_token_id=None if self.mask_token_id < 0 else self.mask_token_id,
            tokenizer_vocab_size=self.tokenizer_vocab_size,
        )
        object.__setattr__(self, "mask_token_id", resolved_mask)

    @property
    def tap_layer_indices(self) -> tuple[int, ...]:
        if self.explicit_tap_indices is not None:
            return tuple(int(i) for i in self.explicit_tap_indices)
        return resolve_tap_indices(
            self.num_layers,
            self.tap_fractions,
            full_attention_indices=self.full_attention_indices if self.is_hybrid_ssm else None,
        )

    @property
    def num_taps(self) -> int:
        return len(self.tap_layer_indices) + (1 if self.include_final_norm_tap else 0)


def _locate_target_components(
    model: nn.Module,
) -> tuple[nn.Module, nn.ModuleList, nn.Module | None, nn.Module]:
    """Discover `(embed_tokens, layers, final_norm, lm_head)` across HF/vLLM/VLM/custom models."""
    lm_root = model.get_language_model() if hasattr(model, "get_language_model") else model
    inner = (
        getattr(lm_root, "language_model", None)
        or getattr(getattr(lm_root, "model", None), "language_model", None)
        or getattr(lm_root, "model", None)
        or getattr(lm_root, "transformer", None)
        or lm_root
    )
    if getattr(inner, "layers", None) is None and getattr(inner, "model", None) is not None:
        inner = inner.model

    embed_tokens = (
        getattr(inner, "embed_tokens", None)
        or getattr(inner, "wte", None)
        or getattr(lm_root, "embed_tokens", None)
    )
    layers = (
        getattr(inner, "layers", None)
        or getattr(inner, "h", None)
        or getattr(lm_root, "layers", None)
    )
    final_norm = (
        getattr(inner, "norm", None)
        or getattr(inner, "ln_f", None)
        or getattr(inner, "final_layernorm", None)
        or getattr(lm_root, "norm", None)
    )
    lm_head = (
        getattr(lm_root, "lm_head", None)
        or getattr(model, "lm_head", None)
        or getattr(inner, "lm_head", None)
    )

    if embed_tokens is None or layers is None or lm_head is None:
        raise ValueError(
            "Target model must expose embed_tokens, layers, and lm_head "
            f"(found embed={embed_tokens is not None}, layers={layers is not None}, "
            f"lm_head={lm_head is not None})"
        )
    return embed_tokens, layers, final_norm, lm_head


class TargetContract:
    """Universal read-only hook contract mounted onto any target model.

    Exposes:
      1. Normalized residual taps at fractional layer depths (snapped to full-attention
         layers on hybrid SSM targets) + optional post-norm final state.
      2. Frozen read-only pointers to `embed_tokens`, `final_norm`, and `lm_head`.
      3. Metadata-parameterized embedding scaling, logit softcapping, and verified
         non-zero `mask_token_id` embedding row (`norm > 1e-3`).
    """

    def __init__(
        self,
        target_model: nn.Module,
        metadata: TargetMetadata,
        *,
        auto_rebind_zero_mask: bool = True,
    ) -> None:
        self.target_model = target_model
        self.metadata = metadata
        embed, layers, final_norm, lm_head = _locate_target_components(target_model)

        self.embed_tokens: nn.Module = embed
        self.layers: nn.ModuleList = layers
        self.final_norm: nn.Module | None = final_norm
        self.lm_head: nn.Module = lm_head

        # Guarantee read-only frozen semantics on shared target parameters
        for mod in (self.embed_tokens, self.lm_head):
            for p in mod.parameters():
                p.requires_grad_(False)
        if self.final_norm is not None:
            for p in self.final_norm.parameters():
                p.requires_grad_(False)

        # Verify `embed_tokens.weight[mask_token_id].norm() > 1e-3` (avoid zero-row padding trap!)
        embed_weight = getattr(self.embed_tokens, "weight", None)
        if isinstance(embed_weight, torch.Tensor) and embed_weight.ndim == 2:
            mid = self.metadata.mask_token_id
            norm_val = _embed_row_norm(embed_weight, mid)
            if norm_val <= MIN_MASK_EMBED_NORM:
                if not auto_rebind_zero_mask:
                    raise ValueError(
                        f"embed_tokens.weight[{mid}] has zero/near-zero norm ({norm_val:.6f} <= {MIN_MASK_EMBED_NORM})"
                    )
                safe_mid = bind_mask_token_id(
                    self.metadata.vocab_size,
                    pad_token_id=self.metadata.pad_token_id,
                    eos_token_id=self.metadata.eos_token_id,
                    bos_token_id=self.metadata.bos_token_id,
                    embed_weight=embed_weight,
                    tokenizer_vocab_size=self.metadata.tokenizer_vocab_size,
                )
                object.__setattr__(self.metadata, "mask_token_id", safe_mid)
            assert _embed_row_norm(embed_weight, self.metadata.mask_token_id) > MIN_MASK_EMBED_NORM

        self.tap_indices: tuple[int, ...] = metadata.tap_layer_indices
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._captured: dict[int, torch.Tensor] = {}
        self._captured_final: torch.Tensor | None = None
        self._active: bool = False

    def set_tap_indices(
        self,
        tap_indices: Sequence[int],
        *,
        include_final_norm_tap: bool = True,
    ) -> None:
        """Re-bind tap layer indices (e.g., when mounting a stock DFlash2 checkpoint distilled
        on specific `aux_hidden_state_layer_ids`)."""
        was_attached = bool(self._handles)
        if was_attached:
            self.detach()
        object.__setattr__(self.metadata, "explicit_tap_indices", tuple(int(i) for i in tap_indices))
        object.__setattr__(self.metadata, "include_final_norm_tap", include_final_norm_tap)
        self.tap_indices = self.metadata.tap_layer_indices
        if was_attached:
            self.attach()

    def attach(self) -> "TargetContract":
        """Register lightweight forward hooks on resolved tap layers and optional final norm."""
        if self._handles:
            return self
        for idx in self.tap_indices:
            layer = self.layers[idx]

            def _make_hook(layer_idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    if not self._active:
                        return
                    hidden = out[0] if isinstance(out, tuple) else out
                    self._captured[layer_idx] = hidden.detach()

                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(idx)))

        if self.metadata.include_final_norm_tap and self.final_norm is not None:
            def _final_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                if not self._active:
                    return
                hidden = out[0] if isinstance(out, tuple) else out
                self._captured_final = hidden.detach()

            self._handles.append(self.final_norm.register_forward_hook(_final_hook))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear_taps()

    def clear_taps(self) -> None:
        self._captured.clear()
        self._captured_final = None

    def capture_taps(self, fn, *args, **kwargs) -> tuple[Any, list[torch.Tensor]]:
        """Execute a target forward callable and return `(output, [tap_0, ...])`."""
        if not self._handles:
            self.attach()
        self.clear_taps()
        self._active = True
        try:
            with torch.no_grad():
                out = fn(*args, **kwargs)
        finally:
            self._active = False

        taps: list[torch.Tensor] = [self._captured[i] for i in self.tap_indices]
        if self.metadata.include_final_norm_tap:
            if self._captured_final is not None:
                taps.append(self._captured_final)
            else:
                taps.append(self._captured[self.tap_indices[-1]])
        self.clear_taps()
        return out, taps

    @torch.no_grad()
    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Read-only embedding lookup with target `embed_scale` applied."""
        x = self.embed_tokens(token_ids)
        if self.metadata.embed_scale != 1.0:
            x = x * self.metadata.embed_scale
        return x

    def project_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply frozen target `lm_head` and optional `logit_softcap`.

        Keeps gradients flowing through `hidden_states` for sidecar training while
        `lm_head` parameters remain frozen.
        """
        logits = self.lm_head(hidden_states)
        softcap = self.metadata.logit_softcap
        if softcap is not None and softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        return logits

    def apply_final_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.final_norm is None:
            return hidden_states
        return self.final_norm(hidden_states)

    def mask_embed_norm(self) -> float:
        w = getattr(self.embed_tokens, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return _embed_row_norm(w, self.metadata.mask_token_id)
        return 0.0

    def tap_summary(self) -> dict[str, Any]:
        return {
            "model_id": self.metadata.model_id,
            "num_layers": self.metadata.num_layers,
            "tap_indices": list(self.tap_indices),
            "num_taps": self.metadata.num_taps,
            "include_final_norm_tap": self.metadata.include_final_norm_tap,
            "embed_scale": self.metadata.embed_scale,
            "logit_softcap": self.metadata.logit_softcap,
            "mask_token_id": self.metadata.mask_token_id,
            "mask_embed_norm": round(self.mask_embed_norm(), 4),
        }
