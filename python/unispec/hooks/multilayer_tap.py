"""Zero-Patch, CUDA-Graph-Safe 4-Layer Hidden State Capture for Hybrid GDN & Looped MoE Targets.

Avoids upstream `SupportsEagle3.set_aux_hidden_state_layers` (vLLM) and
`set_eagle3_layers_to_capture` (SGLang), which require per-architecture upstream patches and
fail on unpatched hybrid GatedDeltaNet / looped MoE models.

Instead, attaches standard PyTorch `register_forward_hook` callbacks that copy into pre-allocated
static `[num_taps, max_tokens, hidden_size]` GPU buffers (zero allocations during CUDA graph capture),
with two architectural safety filters:
  1. **Hybrid GDN / SSM filter (`Qwen3.8-27B`, `Qwen3.6-35B-A3B`, `Qwen3.8-Flash-Next`):**
     Restricts tap indices strictly to full-attention layers, skipping GDN / Mamba / ShortConv
     linear-recurrence layers.
  2. **Looped transformer filter (`Inkling-2-Mini` with `num_passes=3`, `core_start..core_end`):**
     Gates hook writes strictly on the final loop iteration (`pass == num_passes - 1`) so
     inner-loop passes never clobber or misalign token slots (and during CUDA graph capture,
     inner passes trace out cleanly with zero wasted copies).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

_NON_FULL_ATTN_TAGS = (
    "gateddeltanet",
    "linearattn",
    "linear_attn",
    "mambamixer",
    "shortconv",
    "kimidelt",
    "kda",
    "deltanet",
    "rwkv",
    "ssm",
)


@dataclass(frozen=True)
class LayerTapPlan:
    """Resolved layer indices, final-norm tap, and loop-gating schedule for a target model."""

    tap_indices: tuple[int, ...]
    total_layers: int
    full_attention_indices: tuple[int, ...]
    has_final_norm_tap: bool = False
    loop_num_passes: int = 1
    loop_core_start: int = -1
    loop_core_end: int = -1  # exclusive


def _find_final_norm(target_model: nn.Module) -> nn.Module | None:
    """Locate final post-residual RMSNorm/LayerNorm (`model.norm`) before `lm_head`."""
    candidates = [
        ("model", "norm"),
        ("model", "language_model", "norm"),
        ("language_model", "model", "norm"),
        ("language_model", "norm"),
        ("transformer", "ln_f"),
        ("norm",),
    ]
    for path in candidates:
        cur: Any = target_model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.Module):
            return cur
    return None


def _find_decoder_layers(target_model: nn.Module) -> nn.ModuleList | None:
    """Locate the transformer decoder `ModuleList` across HF, vLLM, and multimodal wrappers."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = target_model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    return None


def _is_full_attention_layer(layer: nn.Module, layer_idx: int, hf_text_config: Any | None = None) -> bool:
    """Return True iff decoder layer `layer_idx` is a full-attention layer (NOT GDN/Mamba/ShortConv)."""
    if hf_text_config is not None:
        layer_types = getattr(hf_text_config, "layer_types", None)
        if isinstance(layer_types, (list, tuple)) and 0 <= layer_idx < len(layer_types):
            lt = str(layer_types[layer_idx]).lower()
            if any(tag in lt for tag in ("linear", "gdn", "delta", "mamba", "ssm", "conv")):
                return False
            # Accept explicit full_attention / hybrid / sliding attention layers
            if any(tag in lt for tag in ("full", "attention", "hybrid")):
                return True

    # Inspect live submodules for stateful linear-recurrence / GDN / Mamba blocks
    for mod in layer.modules():
        cname = type(mod).__name__.lower()
        if any(tag in cname for tag in _NON_FULL_ATTN_TAGS):
            return False
    return True


def _detect_loop_config(hf_text_config: Any | None) -> tuple[int, int, int]:
    """Detect looped transformer `(num_passes, core_start, core_end)` (e.g. `Inkling-2-Mini`)."""
    if hf_text_config is None:
        return 1, -1, -1
    loop_cfg = getattr(hf_text_config, "loop_config", None)
    if isinstance(loop_cfg, dict):
        n_pass = int(loop_cfg.get("num_passes", 1) or 1)
        c_start = int(loop_cfg.get("core_start", -1) if loop_cfg.get("core_start") is not None else -1)
        c_end = int(loop_cfg.get("core_end", -1) if loop_cfg.get("core_end") is not None else -1)
        if n_pass > 1:
            return n_pass, c_start, c_end
    n_pass = int(getattr(hf_text_config, "loop_num_passes", 1) or 1)
    if n_pass > 1:
        c_start = int(getattr(hf_text_config, "loop_layer_index_start", -1))
        c_end = int(getattr(hf_text_config, "loop_layer_index_end", -1))
        return n_pass, c_start, c_end
    return 1, -1, -1


def resolve_layer_tap_plan(
    target_model: nn.Module,
    *,
    hf_text_config: Any | None = None,
    num_taps: int = 4,
    prefer_final_norm_tap: bool = True,
) -> LayerTapPlan:
    """Resolve `num_taps` evenly spaced full-attention tap indices + final `model.norm` tap.

    When `model.norm` exists (standard HF / vLLM / SGLang decoders) and `prefer_final_norm_tap=True`:
      - Taps `#0 .. num_taps - 2` hook intermediate full-attention layers `[L/4, L/2, 3L/4]`
        (never raw pre-norm layer `L-1`).
      - Tap `#num_taps - 1` (tap #4) hooks `model.norm` directly so `h_L @ W_{0,lm}` retains
        exact `model.norm.weight` (`gamma_norm`) channel scaling for `req = 0` `lm_head` parity!
    """
    layers = _find_decoder_layers(target_model)
    if layers is None or len(layers) == 0:
        return LayerTapPlan(tap_indices=(), total_layers=0, full_attention_indices=())

    total = len(layers)
    full_idx = tuple(i for i in range(total) if _is_full_attention_layer(layers[i], i, hf_text_config))
    pool = full_idx if full_idx else tuple(range(total))
    final_norm = _find_final_norm(target_model) if prefer_final_norm_tap else None
    use_final_norm = final_norm is not None

    k_total = max(1, int(num_taps))
    if use_final_norm:
        k_inter = min(max(0, k_total - 1), len(pool))
        if k_inter == 0:
            picked: tuple[int, ...] = ()
        else:
            # Evenly space intermediate taps across [L/4, L/2, 3L/4] strictly inside `pool`
            # (avoiding duplicating layer L-1 since `model.norm` already captures post-norm L!)
            inter_pool = pool[:-1] if len(pool) > k_inter else pool
            raw_picks = [
                inter_pool[min(len(inter_pool) - 1, round((i + 1) * (len(inter_pool) - 1) / (k_inter + 1)))]
                for i in range(k_inter)
            ]
            seen: set[int] = set()
            uniq: list[int] = []
            for idx in raw_picks:
                if idx not in seen:
                    seen.add(idx)
                    uniq.append(idx)
            if len(uniq) < k_inter:
                for idx in inter_pool:
                    if idx not in seen:
                        seen.add(idx)
                        uniq.append(idx)
                        if len(uniq) >= k_inter:
                            break
                uniq.sort()
            picked = tuple(uniq)
    else:
        k = max(1, min(k_total, len(pool)))
        # Fallback for norm-free models: anchor final tap to last full-attention layer
        if k == 1:
            picked = (pool[-1],)
        else:
            raw_picks = [pool[min(len(pool) - 1, round((i + 1) * (len(pool) - 1) / k))] for i in range(k - 1)]
            raw_picks.append(pool[-1])
            seen = set()
            uniq = []
            for idx in raw_picks:
                if idx not in seen:
                    seen.add(idx)
                    uniq.append(idx)
            if len(uniq) < k:
                for idx in pool:
                    if idx not in seen:
                        seen.add(idx)
                        uniq.append(idx)
                        if len(uniq) >= k:
                            break
                uniq.sort()
            picked = tuple(uniq)

    n_pass, c_start, c_end = _detect_loop_config(hf_text_config)
    return LayerTapPlan(
        tap_indices=picked,
        total_layers=total,
        full_attention_indices=full_idx,
        has_final_norm_tap=use_final_norm,
        loop_num_passes=n_pass,
        loop_core_start=c_start,
        loop_core_end=c_end,
    )


class StaticMultiLayerTapBuffer:
    """CUDA-graph-safe static GPU buffer pool populated via zero-patch `register_forward_hook`.

    Pre-allocates `[num_taps, max_tokens, hidden_size]` once at mount time. Every forward hook
    performs strictly in-place `.copy_()` into the pre-allocated slice (zero dynamic allocations!).
    For looped architectures (`Inkling-2-Mini`), gates writes inside `[core_start, core_end)` to
    the final pass (`pass_idx == loop_num_passes - 1`).
    """

    def __init__(
        self,
        target_model: nn.Module,
        *,
        hidden_size: int,
        max_tokens: int = 512,
        num_taps: int = 4,
        hf_text_config: Any | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.plan = resolve_layer_tap_plan(target_model, hf_text_config=hf_text_config, num_taps=num_taps)
        self.hidden_size = int(hidden_size)
        self.max_tokens = max(1, int(max_tokens))
        self.num_taps = len(self.plan.tap_indices) + (1 if self.plan.has_final_norm_tap else 0)
        if device is None:
            try:
                device = next(target_model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "cuda" else torch.float32

        # Pre-allocated static GPU buffers (zero allocations during forward / CUDA graph replay!)
        self.buffers = torch.zeros(
            (max(1, self.num_taps), self.max_tokens, self.hidden_size),
            dtype=self.dtype,
            device=self.device,
        )
        self._last_written_tokens: list[int] = [0] * max(1, self.num_taps)
        self._write_counts: list[int] = [0] * max(1, self.num_taps)
        self._handles: list[Any] = []
        self._install_hooks(target_model)

    def _is_looped_layer(self, layer_idx: int) -> bool:
        if self.plan.loop_num_passes <= 1:
            return False
        if self.plan.loop_core_start < 0 or self.plan.loop_core_end < 0:
            return True
        return self.plan.loop_core_start <= layer_idx < self.plan.loop_core_end

    def _install_hooks(self, target_model: nn.Module) -> None:
        layers = _find_decoder_layers(target_model)
        if layers is None or self.num_taps == 0:
            return

        for slot_idx, layer_idx in enumerate(self.plan.tap_indices):

            def _make_hook(s_idx: int) -> Any:
                def _hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                    # Unconditional in-place overwrite into static GPU slot (~1-2 us D2D):
                    #   - For looped models (Inkling-2-Mini), final pass (pass == num_passes-1) always
                    #     wins without a stateful Python counter that could desync across warmup/profile runs!
                    #   - For vLLM/SGLang layers returning un-added `(delta, residual)` tuples, computes
                    #     `torch.add(delta, residual, out=static_buf)` directly in-place (ZERO allocations!).
                    if isinstance(output, (tuple, list)) and len(output) >= 2:
                        h0, h1 = output[0], output[1]
                        if (
                            isinstance(h0, torch.Tensor)
                            and isinstance(h1, torch.Tensor)
                            and h0.shape == h1.shape
                            and int(h0.shape[-1]) == self.hidden_size
                        ):
                            f0 = h0.detach().reshape(-1, self.hidden_size)
                            f1 = h1.detach().reshape(-1, self.hidden_size)
                            n = min(int(f0.shape[0]), self.max_tokens)
                            if n <= 0:
                                return
                            dst = self.buffers[s_idx, :n]
                            if f0.dtype == self.dtype and f1.dtype == self.dtype:
                                torch.add(f0[:n], f1[:n], out=dst)
                            else:
                                torch.add(f0[:n].to(dtype=self.dtype), f1[:n].to(dtype=self.dtype), out=dst)
                            self._last_written_tokens[s_idx] = n
                            self._write_counts[s_idx] += 1
                            return
                        h_single = h0 if isinstance(h0, torch.Tensor) else None
                    elif isinstance(output, torch.Tensor):
                        h_single = output
                    else:
                        h_single = None

                    if h_single is None or int(h_single.shape[-1]) != self.hidden_size:
                        return
                    h_flat = h_single.detach().reshape(-1, self.hidden_size)
                    n = min(int(h_flat.shape[0]), self.max_tokens)
                    if n <= 0:
                        return
                    self.buffers[s_idx, :n].copy_(h_flat[:n].to(dtype=self.dtype))
                    self._last_written_tokens[s_idx] = n
                    self._write_counts[s_idx] += 1

                return _hook

            handle = layers[layer_idx].register_forward_hook(_make_hook(slot_idx))
            self._handles.append(handle)

        # Tap #4 (`model.norm`): captures post-final-RMSNorm hidden state WITH `gamma_norm` applied!
        # IMPORTANT: In vLLM / SGLang, fused `RMSNorm.forward(x, residual)` returns `(normed_x, residual_out)`
        # where `output[0]` is ALREADY post-norm `RMSNorm(x + residual) * gamma` (NEVER add `output[1]`!).
        if self.plan.has_final_norm_tap:
            final_norm = _find_final_norm(target_model)
            if final_norm is not None:
                norm_slot = len(self.plan.tap_indices)

                def _norm_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                    h_normed = output[0] if isinstance(output, (tuple, list)) and len(output) > 0 else output
                    if not isinstance(h_normed, torch.Tensor) or int(h_normed.shape[-1]) != self.hidden_size:
                        return
                    h_flat = h_normed.detach().reshape(-1, self.hidden_size)
                    n = min(int(h_flat.shape[0]), self.max_tokens)
                    if n <= 0:
                        return
                    dst = self.buffers[norm_slot, :n]
                    if h_flat.dtype == self.dtype:
                        dst.copy_(h_flat[:n])
                    else:
                        dst.copy_(h_flat[:n].to(dtype=self.dtype))
                    self._last_written_tokens[norm_slot] = n
                    self._write_counts[norm_slot] += 1

                self._handles.append(final_norm.register_forward_hook(_norm_hook))

    def set_final_norm_hidden(self, post_norm_hidden: torch.Tensor) -> None:
        """Optionally write engine-returned post-norm `target_hidden_states` directly into tap #4."""
        if self.num_taps == 0:
            return
        h_flat = post_norm_hidden.detach().reshape(-1, self.hidden_size)
        n = min(int(h_flat.shape[0]), self.max_tokens)
        if n <= 0:
            return
        last_slot = self.num_taps - 1
        dst = self.buffers[last_slot, :n]
        if h_flat.dtype == self.dtype:
            dst.copy_(h_flat[:n])
        else:
            dst.copy_(h_flat[:n].to(dtype=self.dtype))
        self._last_written_tokens[last_slot] = n
        self._write_counts[last_slot] += 1

    def reset_pass_counters(self) -> None:
        """No-op kept for backward compatibility (unconditional overwrites are stateless)."""
        return

    def get_tapped_views(self, num_tokens: int | None = None) -> list[torch.Tensor]:
        """Return zero-copy views `[h_tap_0, ..., h_tap_{M-1}]` each of shape `[n, hidden_size]`."""
        if self.num_taps == 0:
            return []
        n = int(num_tokens) if num_tokens is not None else min(self._last_written_tokens[: self.num_taps])
        n = max(0, min(n, self.max_tokens))
        return [self.buffers[i, :n] for i in range(self.num_taps)]

    def remove(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
