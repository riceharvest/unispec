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

import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn


@torch.library.custom_op("unispec::tap_write_add", mutates_args=("dst_buf",))
def _tap_write_add(dst_buf: torch.Tensor, slot_idx: int, h0: torch.Tensor, h1: torch.Tensor) -> None:
    if h0.device != dst_buf.device or h1.device != dst_buf.device:
        if dst_buf.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        h0 = h0.to(device=dst_buf.device)
        h1 = h1.to(device=dst_buf.device)
    d = int(dst_buf.shape[-1])
    f0 = h0.reshape(-1, d)
    f1 = h1.reshape(-1, d)
    n_tot = int(f0.shape[0])
    n = min(n_tot, int(dst_buf.shape[1]))
    if n <= 0:
        return
    # Always retain the TAIL `n` tokens so long prefills / large batches preserve frontier tokens!
    src0 = f0[n_tot - n : n_tot]
    src1 = f1[n_tot - n : n_tot]
    dst = dst_buf[slot_idx, :n]
    if src0.dtype == dst.dtype and src1.dtype == dst.dtype:
        torch.add(src0, src1, out=dst)
    else:
        torch.add(src0.to(dtype=dst.dtype), src1.to(dtype=dst.dtype), out=dst)


@_tap_write_add.register_fake
def _tap_write_add_fake(dst_buf: torch.Tensor, slot_idx: int, h0: torch.Tensor, h1: torch.Tensor) -> None:
    return None


@torch.library.custom_op("unispec::tap_write_copy", mutates_args=("dst_buf",))
def _tap_write_copy(dst_buf: torch.Tensor, slot_idx: int, h: torch.Tensor) -> None:
    if h.device != dst_buf.device:
        if dst_buf.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        h = h.to(device=dst_buf.device)
    d = int(dst_buf.shape[-1])
    hf = h.reshape(-1, d)
    n_tot = int(hf.shape[0])
    n = min(n_tot, int(dst_buf.shape[1]))
    if n <= 0:
        return
    # Always retain the TAIL `n` tokens so long prefills / large batches preserve frontier tokens!
    src = hf[n_tot - n : n_tot]
    dst = dst_buf[slot_idx, :n]
    if src.dtype == dst.dtype:
        dst.copy_(src)
    else:
        dst.copy_(src.to(dtype=dst.dtype))


@_tap_write_copy.register_fake
def _tap_write_copy_fake(dst_buf: torch.Tensor, slot_idx: int, h: torch.Tensor) -> None:
    return None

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
    """Resolved layer indices, final-norm tap, norm style, and loop-gating schedule for a target model."""

    tap_indices: tuple[int, ...]
    total_layers: int
    full_attention_indices: tuple[int, ...]
    has_final_norm_tap: bool = False
    final_norm_style: str = "standard"  # "standard" | "gemma_plus_one" | "none"
    has_recurrent_layers: bool = False
    loop_num_passes: int = 1
    loop_core_start: int = -1
    loop_core_end: int = -1  # exclusive


_GEMMA_PLUS_ONE_NORM_ARCHS = (
    "gemma",
    "qwen3_5",
    "qwen3.5",
    "qwen3_next",
    "qwen3-next",
    "step3",
    "minimax_m3",
    "minimax-m3",
)


def detect_final_norm_style(
    target_model: nn.Module,
    hf_text_config: Any | None = None,
) -> str:
    """Detect whether the target model uses standard RMSNorm (`w`) or Gemma-style `(1 + w)` final norm.

    Covers Gemma2/3/4, Qwen3.5 MoE, Qwen3-Next, Step3.5, and MiniMax-M3 (Speculators v0.10.0 #1213/#1328/#1360).
    """
    final_norm = _find_final_norm(target_model)
    if final_norm is None:
        return "none"
    cls_name = type(final_norm).__name__.lower()
    if "gemma" in cls_name or bool(getattr(final_norm, "add_unit_offset", False)):
        return "gemma_plus_one"
    if hf_text_config is not None:
        mt = str(getattr(hf_text_config, "model_type", "") or "").lower()
        archs = " ".join(str(a).lower() for a in (getattr(hf_text_config, "architectures", None) or ()))
        hay = f"{mt} {archs} {type(target_model).__name__.lower()}"
        if any(tag in hay for tag in _GEMMA_PLUS_ONE_NORM_ARCHS):
            # Confirm weight mean is near 0 (Gemma 1+w init) rather than near 1 when weights are readable
            w = getattr(final_norm, "weight", None)
            if isinstance(w, torch.Tensor) and w.numel() > 0 and w.is_floating_point():
                try:
                    w_mean = float(w.detach().float().mean().item())
                    if abs(w_mean) < 0.35:
                        return "gemma_plus_one"
                except Exception:
                    return "gemma_plus_one"
            else:
                return "gemma_plus_one"
    return "standard"


def _can_complete_gap_selection(
    eligible: Sequence[int],
    needed: int,
    min_gap: int,
) -> bool:
    """Return True iff `eligible` (sorted ascending) contains at least `needed` items separated by `> min_gap`."""
    if needed <= 0:
        return True
    if not eligible:
        return False
    count = 0
    last = -10**9
    for idx in eligible:
        if idx - last > min_gap:
            count += 1
            last = idx
            if count >= needed:
                return True
    return False


def _bias_weights_for_pool(pool: Sequence[int], bias_type: str) -> list[float]:
    n = len(pool)
    if n == 0:
        return []
    if n == 1 or bias_type == "uniform":
        return [1.0] * n
    xs = [i / float(n - 1) for i in range(n)]
    if bias_type == "deep":
        return [0.25 + 1.75 * x for x in xs]
    if bias_type == "shallow":
        return [0.25 + 1.75 * (1.0 - x) for x in xs]
    if bias_type == "tails":
        return [0.25 + 3.5 * abs(x - 0.5) for x in xs]
    if bias_type == "center":
        return [2.0 - 3.5 * abs(x - 0.5) for x in xs]
    raise ValueError(f"Unknown tap bias_type={bias_type!r}; expected one of uniform|deep|shallow|tails|center")


def sample_tap_layer_candidates(
    num_layers: int,
    num_layer_ids: int,
    *,
    num_candidates_per_bias: int = 4,
    bias_types: Sequence[str] = ("uniform", "deep", "shallow", "tails", "center"),
    minimum_gap: int = 1,
    eligible_indices: Sequence[int] | None = None,
    seed: int = 0,
) -> dict[str, list[tuple[int, ...]]]:
    """Generate spaced non-adjacent hidden-state tap candidates (Speculators v0.10.0 #1246).

    Enforces `abs(a - b) > minimum_gap` and feasibility lookahead so valid requests never dead-end
    with spurious 'no eligible layers' failures.
    """
    pool = sorted(
        {
            int(i)
            for i in (eligible_indices if eligible_indices is not None else range(int(num_layers)))
            if 0 <= int(i) < int(num_layers)
        }
    )
    k = max(1, int(num_layer_ids))
    gap = max(0, int(minimum_gap))
    if not _can_complete_gap_selection(pool, k, gap):
        raise ValueError(
            f"Cannot select {k} layer IDs from {len(pool)} eligible layers with minimum_gap={gap}"
        )

    rng = random.Random(int(seed))
    out: dict[str, list[tuple[int, ...]]] = {}
    for btype in bias_types:
        base_w = dict(zip(pool, _bias_weights_for_pool(pool, btype)))
        cands: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()
        attempts = 0
        max_attempts = max(32, int(num_candidates_per_bias) * 24)
        while len(cands) < int(num_candidates_per_bias) and attempts < max_attempts:
            attempts += 1
            rem = list(pool)
            picked: list[int] = []
            for step in range(k):
                need_after = k - step - 1
                feasible: list[int] = []
                for cand in rem:
                    after = [x for x in rem if abs(x - cand) > gap]
                    if _can_complete_gap_selection(after, need_after, gap):
                        feasible.append(cand)
                if not feasible:
                    break
                ws = [max(1e-6, base_w[x]) for x in feasible]
                choice = rng.choices(feasible, weights=ws, k=1)[0]
                picked.append(choice)
                rem = [x for x in rem if abs(x - choice) > gap]
            if len(picked) == k:
                tup = tuple(sorted(picked))
                if tup not in seen:
                    seen.add(tup)
                    cands.append(tup)
        out[btype] = cands
    return out


def _find_final_norm(target_model: nn.Module) -> nn.Module | None:
    """Locate final post-residual RMSNorm/LayerNorm (`model.norm` / `model.embedding_norm` / `norm_f`) before `lm_head`."""
    candidates = [
        ("model", "norm"),
        ("model", "embedding_norm"),
        ("model", "norm_f"),
        ("model", "final_layernorm"),
        ("model", "language_model", "norm"),
        ("model", "language_model", "embedding_norm"),
        ("language_model", "model", "norm"),
        ("language_model", "model", "embedding_norm"),
        ("language_model", "norm"),
        ("transformer", "ln_f"),
        ("norm",),
        ("norm_f",),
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
    tap_layer_ids: Sequence[int] | None = None,
    minimum_gap: int = 1,
    tap_bias: str = "uniform",
) -> LayerTapPlan:
    """Resolve `num_taps` spaced non-adjacent full-attention tap indices + final `model.norm` tap.

    When `tap_layer_ids` is explicitly supplied, honors those layer IDs (clamped/deduped to valid indices).
    Otherwise enforces `minimum_gap >= 1` whenever feasible so adjacent correlated layers are never picked
    (Speculators v0.10.0 #1246), and detects Gemma-style `(1+w)` final norms (#1213/#1328/#1360).
    """
    layers = _find_decoder_layers(target_model)
    if layers is None or len(layers) == 0:
        return LayerTapPlan(tap_indices=(), total_layers=0, full_attention_indices=())

    total = len(layers)
    full_idx = tuple(i for i in range(total) if _is_full_attention_layer(layers[i], i, hf_text_config))
    has_recurrent = len(full_idx) < total
    pool = full_idx if full_idx else tuple(range(total))
    final_norm = _find_final_norm(target_model) if prefer_final_norm_tap else None
    use_final_norm = final_norm is not None
    norm_style = detect_final_norm_style(target_model, hf_text_config) if use_final_norm else "none"

    k_total = max(1, int(num_taps))
    gap = max(0, int(minimum_gap))

    def _pick_spaced(cand_pool: Sequence[int], count: int) -> tuple[int, ...]:
        if count <= 0 or not cand_pool:
            return ()
        c_list = list(cand_pool)
        # If bias is non-uniform, deterministically pick top-spaced candidate from weighted generator
        if tap_bias != "uniform" and _can_complete_gap_selection(c_list, count, gap):
            sampled = sample_tap_layer_candidates(
                total,
                count,
                num_candidates_per_bias=1,
                bias_types=(tap_bias,),
                minimum_gap=gap,
                eligible_indices=c_list,
                seed=0,
            ).get(tap_bias)
            if sampled:
                return sampled[0]
        raw_picks = [
            c_list[min(len(c_list) - 1, round((i + 1) * (len(c_list) - 1) / (count + 1)))]
            for i in range(count)
        ]
        uniq: list[int] = []
        for idx in raw_picks:
            if idx not in uniq and all(abs(idx - u) > gap for u in uniq):
                uniq.append(idx)
        # Backfill respecting minimum_gap first, then relaxing gap only if pool is too small
        for cur_gap in (gap, 0):
            if len(uniq) >= count:
                break
            for idx in c_list:
                if idx not in uniq and all(abs(idx - u) > cur_gap for u in uniq):
                    uniq.append(idx)
                    if len(uniq) >= count:
                        break
        uniq.sort()
        return tuple(uniq[:count])

    if tap_layer_ids is not None:
        explicit = tuple(sorted({int(i) for i in tap_layer_ids if 0 <= int(i) < total}))
        picked = explicit
    elif use_final_norm:
        k_inter = min(max(0, k_total - 1), len(pool))
        inter_pool = pool[:-1] if len(pool) > k_inter else pool
        picked = _pick_spaced(inter_pool, k_inter)
    else:
        k = max(1, min(k_total, len(pool)))
        if k == 1:
            picked = (pool[-1],)
        else:
            inter = _pick_spaced(pool[:-1], k - 1) if len(pool) > 1 else ()
            picked = tuple(sorted(set(inter) | {pool[-1]}))

    n_pass, c_start, c_end = _detect_loop_config(hf_text_config)
    return LayerTapPlan(
        tap_indices=picked,
        total_layers=total,
        full_attention_indices=full_idx,
        has_final_norm_tap=use_final_norm,
        final_norm_style=norm_style,
        has_recurrent_layers=has_recurrent,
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
        tap_layer_ids: Sequence[int] | None = None,
        minimum_gap: int = 1,
        tap_bias: str = "uniform",
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.plan = resolve_layer_tap_plan(
            target_model,
            hf_text_config=hf_text_config,
            num_taps=num_taps,
            tap_layer_ids=tap_layer_ids,
            minimum_gap=minimum_gap,
            tap_bias=tap_bias,
        )
        self.hidden_size = int(hidden_size)
        self.max_tokens = max(1, int(max_tokens))
        self.num_taps = len(self.plan.tap_indices) + (1 if self.plan.has_final_norm_tap else 0)
        if device is None:
            # Resolve device from tapped decoder layers / final_norm first so a CPU-offloaded
            # `embed_tokens` (often the first parameter of the target model) NEVER tricks the
            # static tap buffer onto CPU (which would cause illegal D2H inside CUDA graph capture!).
            inferred_dev: torch.device | None = None
            layers_dev = _find_decoder_layers(target_model)
            cand_mods: list[nn.Module] = []
            if layers_dev is not None and self.plan.tap_indices:
                for t_idx in self.plan.tap_indices:
                    if 0 <= t_idx < len(layers_dev):
                        cand_mods.append(layers_dev[t_idx])
            fn_dev = _find_final_norm(target_model)
            if fn_dev is not None:
                cand_mods.append(fn_dev)
            for mod_d in cand_mods:
                for p_d in mod_d.parameters():
                    if p_d.device.type != "meta":
                        inferred_dev = p_d.device
                        if inferred_dev.type in ("cuda", "xpu"):
                            break
                if inferred_dev is not None and inferred_dev.type in ("cuda", "xpu"):
                    break
            if inferred_dev is None:
                for p_d in target_model.parameters():
                    if p_d.device.type != "meta":
                        inferred_dev = p_d.device
                        if inferred_dev.type in ("cuda", "xpu"):
                            break
            device = inferred_dev if inferred_dev is not None else torch.device("cpu")
        self.device = torch.device(device)
        if self.device.type in ("cuda", "xpu"):
            self.dtype = dtype
        else:
            self.dtype = dtype if dtype in (torch.bfloat16, torch.float32) else torch.float32

        # Pre-allocated static GPU buffers (zero allocations during forward / CUDA graph replay!)
        self.buffers = torch.zeros(
            (max(1, self.num_taps), self.max_tokens, self.hidden_size),
            dtype=self.dtype,
            device=self.device,
        )
        self._last_written_tokens: list[int] = [0] * max(1, self.num_taps)
        self._last_total_tokens: list[int] = [0] * max(1, self.num_taps)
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
                            _tap_write_add(self.buffers, s_idx, h0.detach(), h1.detach())
                            if not torch.compiler.is_compiling():
                                n_tot = int(h0.numel() // self.hidden_size)
                                n = min(n_tot, self.max_tokens)
                                self._last_written_tokens[s_idx] = n
                                self._last_total_tokens[s_idx] = n_tot
                                self._write_counts[s_idx] += 1
                            return
                        h_single = h0 if isinstance(h0, torch.Tensor) else None
                    elif isinstance(output, torch.Tensor):
                        h_single = output
                    else:
                        h_single = None

                    if h_single is None or int(h_single.shape[-1]) != self.hidden_size:
                        return
                    _tap_write_copy(self.buffers, s_idx, h_single.detach())
                    if not torch.compiler.is_compiling():
                        n_tot = int(h_single.numel() // self.hidden_size)
                        n = min(n_tot, self.max_tokens)
                        self._last_written_tokens[s_idx] = n
                        self._last_total_tokens[s_idx] = n_tot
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
                    _tap_write_copy(self.buffers, norm_slot, h_normed.detach())
                    if not torch.compiler.is_compiling():
                        n_tot = int(h_normed.numel() // self.hidden_size)
                        n = min(n_tot, self.max_tokens)
                        self._last_written_tokens[norm_slot] = n
                        self._last_total_tokens[norm_slot] = n_tot
                        self._write_counts[norm_slot] += 1

                self._handles.append(final_norm.register_forward_hook(_norm_hook))

    def set_final_norm_hidden(self, post_norm_hidden: torch.Tensor) -> None:
        """Optionally write engine-returned post-norm `target_hidden_states` directly into tap #4 (tail-aligned)."""
        if self.num_taps == 0:
            return
        h_flat = post_norm_hidden.detach().reshape(-1, self.hidden_size)
        n_tot = int(h_flat.shape[0])
        n = min(n_tot, self.max_tokens)
        if n <= 0:
            return
        src = h_flat[n_tot - n : n_tot]
        last_slot = self.num_taps - 1
        dst = self.buffers[last_slot, :n]
        if src.dtype == self.dtype:
            dst.copy_(src)
        else:
            dst.copy_(src.to(dtype=self.dtype))
        self._last_written_tokens[last_slot] = n
        self._last_total_tokens[last_slot] = n_tot
        self._write_counts[last_slot] += 1

    def reset_pass_counters(self) -> None:
        """No-op kept for backward compatibility (unconditional overwrites are stateless)."""
        return

    def tail_start_offset(self, total_tokens: int | None = None) -> int:
        """Original sequence index corresponding to buffer position 0 (tail-retained when `total_tokens > max_tokens`)."""
        if self.num_taps == 0:
            return 0
        tot = int(total_tokens) if total_tokens is not None else min(self._last_total_tokens[: self.num_taps])
        return max(0, tot - self.max_tokens)

    def get_tapped_views(self, num_tokens: int | None = None) -> list[torch.Tensor]:
        """Return zero-copy views `[h_tap_0, ..., h_tap_{M-1}]` each of shape `[n, hidden_size]` (tail-aligned)."""
        if self.num_taps == 0:
            return []
        n = int(num_tokens) if num_tokens is not None else min(self._last_written_tokens[: self.num_taps])
        n = max(0, min(n, self.max_tokens))
        return [self.buffers[i, :n] for i in range(self.num_taps)]

    def gather_tapped_hidden(
        self,
        indices: torch.Tensor,
        *,
        total_tokens: int,
        fallback_last_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Gather `[len(indices), num_taps * hidden_size]` safely even when `total_tokens > max_tokens`.

        Positions within the retained tail `[total_tokens - max_tokens, total_tokens)` receive exact
        multi-layer taps; any earlier position falls back cleanly to `fallback_last_hidden` tiled
        across taps (never silently dropping hidden capture to `None`).
        """
        if self.num_taps == 0:
            return None
        n_stored = min(int(total_tokens), self.max_tokens)
        if n_stored <= 0:
            return None
        tail_off = max(0, int(total_tokens) - n_stored)
        views = self.get_tapped_views(n_stored)
        if len(views) != self.num_taps or views[0].shape[0] < n_stored:
            return None
        cat_tail = torch.cat(views, dim=-1)  # [n_stored, num_taps * D]
        idx_l = indices.to(device=cat_tail.device, dtype=torch.long)
        rel = idx_l - tail_off
        in_tail = (rel >= 0) & (rel < n_stored)
        gathered = cat_tail.index_select(0, rel.clamp(0, n_stored - 1))
        if tail_off > 0 and fallback_last_hidden is not None:
            fb_src = fallback_last_hidden.detach().reshape(-1, self.hidden_size)
            fb_rows = fb_src.index_select(0, idx_l.clamp(0, fb_src.shape[0] - 1)).to(dtype=gathered.dtype)
            fb_tiled = fb_rows.repeat(1, self.num_taps)
            gathered = torch.where(in_tail.unsqueeze(-1), gathered, fb_tiled)
        return gathered

    def remove(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
