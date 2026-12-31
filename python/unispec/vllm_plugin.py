"""Out-of-tree `vllm.general_plugins` registration for UniSpec (`AF-Header` + `unispec-core`).

Registered via `[project.entry-points."vllm.general_plugins"]` in `pyproject.toml` so
`vllm serve --speculative-config '{"method": "unispec", ...}'` discovers and loads UniSpec
in every engine & worker process without patching a single line of upstream `vLLM` source:
  1. Registers custom speculative method `"unispec"` via
     `vllm.v1.worker.gpu.spec_decode.speculator_config.register_speculative_method(...)`.
  2. Exposes `UniSpecSpeculatorConfig(SpeculatorConfig)` with `uses_target_hidden_states = True`,
     `parallel_drafting = True`, `adaptive_verification_uses_draft_logits = False`, and
     `supported_options = frozenset({"speculator_options", "enable_adaptive_verification",
     "num_speculative_tokens_per_batch_size"})`.
  3. Installs an idempotent post-hook on `GPUModelRunner.load_model` inside
     `register_unispec_plugin()` that:
       a) Binds live target GPU `model.get_input_embeddings().weight` directly in HBM
          (`0 B` extra VRAM, `0` host sync, exact `Pi_emb` — never feeding output-space
          quantized `W_up` into the input embedding channel).
       b) Optionally wraps `runner.rejection_sampler.__call__` (when `shm_verify_path` is set)
          to extract top-16 target logprobs directly from raw verify `logits` BEFORE
          `RejectionSampler.parse_output` drops rejected positions — capturing BOTH
          `accepted = 1` AND on-policy `accepted = 0` hard examples into `ShmVerifyRing`
          while user traffic runs with `SamplingParams(logprobs=None)` (zero ZeroMQ IPC!).
  4. Implements zero-sync vectorized `UniSpecVllmPluginSpeculator(BaseSpeculator)`:
       - 100% pure-GPU `SlottedAnchorHistoryRing` update (zero `.item()` / `.tolist()` syncs).
       - Native `torch.cuda.CUDAGraph` replay for fixed `B = 1` `AF-Header + S-LoRA + Viterbi`
         (`~0.6-0.9 ms/step` instead of `~7 ms` eager launch overhead).
       - Zero per-step disk flushes (`_flush_stats()` runs only on `on_requests_finished` / `atexit`).
       - Strict `draft_logits = None` for exact lossless `T > 0` rejection sampling.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import time
import weakref
from collections import deque
from pathlib import Path
from typing import Any, ClassVar, Sequence

import torch
import torch.nn.functional as F

from unispec.models.af_header import AFHeader, AFHeaderConfig, SlottedAnchorHistoryRing
from unispec.models.anchor_frame import (
    AnchorFrame,
    MountedAnchorBridge,
    fast_match_tokenizer_anchors,
    solve_analytical_mount_bridge,
)
from unispec.models.byte_horizon import (
    ByteHorizonConfig,
    ByteHorizonHeader,
    SlottedByteHorizonRing,
    read_checkpoint_architecture,
)
from unispec.models.gpu_suffix import GpuTenantSuffixMatcher
from unispec.roofline import RooflineKSelector
from unispec.models.gpu_bpe import (
    GpuBpeAutomaton,
    UniversalGpuSegmenter,
    get_decodable_text_token_mask,
    map_prefix_cone_to_tokenizer,
    project_hidden_whitened_direct,
    project_hidden_whitened_ortho_direct,
    solve_prefix_cone_mount_bridge,
)
from unispec.models.slora_pool import TenantSLoRAPool
from unispec.proposer.cluster_runtime import BatchRooflineScheduler
from unispec.proposer.mount_manager import compute_vllm_mount_key
from unispec.proposer.profiler import HardwareCostTable
from unispec.runtime.runtime import extract_session_tenant_id
from unispec.runtime.supercharge import normalize_lora_id as _normalize_lora_id
from unispec.runtime_guards import (
    configure_cgroup_thread_limits,
    fetch_verified_hub_artifact,
    resolve_safe_shm_path,
)

try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON = True
except Exception:
    _triton = None  # type: ignore[assignment]
    _tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

_IB_LORA_ATTRS: tuple[str, ...] = (
    "lora_ids",
    "lora_int_ids",
    "lora_requests",
    "request_lora_mapping",
    "lora_mapping",
    "req_id_to_lora_id",
)
_RUNNER_LORA_ATTRS: tuple[str, ...] = (
    "_lora_id_by_req_id",
    "req_id_to_lora_id",
    "lora_id_by_req_id",
)
_RS_LORA_ATTRS: tuple[str, ...] = (
    "req_id_to_lora_id",
    "lora_ids",
    "lora_int_ids",
    "lora_requests",
)

if _HAS_TRITON:
    _PRE_OBS_DNS_SCALARS: tuple[str, ...] = (
        "B",
        "k_win",
        "k_h_rows",
        "max_reqs_m1",
        "max_tok_col",
        "max_row_hs",
        "n_stored",
        "tail_off",
        "D",
        "s_tok_r",
        "s_tok_c",
        "s_tap_m",
        "s_tap_r",
        "s_hs_r",
        "s_out_h_r",
    )
    _PRE_OBS_DNS_PTRS: tuple[str, ...] = (
        "im_ptr",
        "ql_ptr",
        "ns_ptr",
        "nr_ptr",
        "all_tok_ptr",
        "tot_len_ptr",
        "tap_ptr",
        "hs_ptr",
        "out_comm_ptr",
        "out_nrej_ptr",
        "out_acc_ptr",
        "out_tot_ptr",
        "out_ns_ptr",
        "out_h_ptr",
    )
    _get_cuda_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

    @_triton.jit(
        do_not_specialize=_PRE_OBS_DNS_SCALARS,
        do_not_specialize_on_alignment=_PRE_OBS_DNS_PTRS,
    )
    def _triton_v2_pre_obs_gather_kernel(
        im_ptr,
        ql_ptr,
        ns_ptr,
        nr_ptr,
        all_tok_ptr,
        tot_len_ptr,
        tap_ptr,
        hs_ptr,
        out_comm_ptr,
        out_nrej_ptr,
        out_acc_ptr,
        out_tot_ptr,
        out_ns_ptr,
        out_h_ptr,
        B,
        k_win,
        k_h_rows,
        max_reqs_m1,
        max_tok_col,
        max_row_hs,
        n_stored,
        tail_off,
        D,
        s_tok_r,
        s_tok_c,
        s_tap_m,
        s_tap_r,
        s_hs_r,
        s_out_h_r,
        NUM_TAPS: _tl.constexpr,
        HAS_REJ: _tl.constexpr,
        ALL_ACC_H: _tl.constexpr,
        K_WIN_POW2: _tl.constexpr,
        BLOCK_D: _tl.constexpr,
    ):
        pid_row = _tl.program_id(0)
        pid_d = _tl.program_id(1)
        z64 = _tl.zeros((), dtype=_tl.int64)
        total_obs_rows = B * k_h_rows
        is_rej_row = pid_row >= total_obs_rows

        if is_rej_row:
            b = pid_row - total_obs_rows
            j_h = 0
        else:
            b = pid_row // k_h_rows
            j_h = pid_row - b * k_h_rows

        b64 = b.to(_tl.int64)
        ql_b = _tl.load(ql_ptr + b64).to(_tl.int64)
        ql_next = _tl.load(ql_ptr + b64 + 1).to(_tl.int64)
        ns_raw = _tl.load(ns_ptr + b64).to(_tl.int64)
        mr = z64 + max_row_hs
        q_end = _tl.minimum(_tl.maximum(ql_next - 1, z64), mr)

        if HAS_REJ:
            nr_raw = _tl.load(nr_ptr + b64).to(_tl.int64)
            nrej_c = _tl.maximum(nr_raw, z64)
            f_idx = _tl.minimum(_tl.maximum(q_end - nrej_c, z64), mr)
            r_idx = _tl.minimum(f_idx + 1, q_end)
        else:
            nrej_c = z64
            f_idx = q_end
            r_idx = q_end

        k_win64 = z64 + k_win
        ns_c = _tl.minimum(_tl.maximum(ns_raw, z64), k_win64)

        if (pid_d == 0) and (not is_rej_row) and (j_h == 0):
            im = _tl.load(im_ptr + b64).to(_tl.int64)
            im_c = _tl.minimum(_tl.maximum(im, z64), z64 + max_reqs_m1)
            tot_g = _tl.load(tot_len_ptr + im_c).to(_tl.int64)
            st_p = _tl.maximum(tot_g - ns_c, z64)
            offs_k = _tl.arange(0, K_WIN_POW2).to(_tl.int64)
            k_mask = offs_k < k_win64
            pos = _tl.minimum(_tl.maximum(st_p + offs_k, z64), z64 + max_tok_col)
            raw_tok = _tl.load(
                all_tok_ptr + im_c * (z64 + s_tok_r) + pos * (z64 + s_tok_c),
                mask=k_mask,
                other=0,
            ).to(_tl.int32)
            neg1 = _tl.full((), -1, _tl.int32)
            comm_v = _tl.where(offs_k < ns_c, raw_tok, neg1)
            _tl.store(out_comm_ptr + b64 * k_win64 + offs_k, comm_v, mask=k_mask)
            _tl.store(out_tot_ptr + b64, tot_g)
            _tl.store(out_ns_ptr + b64, ns_c)

            if HAS_REJ:
                has_dist = (nrej_c > z64) & (r_idx > f_idx)
                _tl.store(out_nrej_ptr + b64, has_dist.to(_tl.int32))
                n_acc_f = _tl.maximum(ns_raw.to(_tl.float32) - 1.0, 0.0)
                n_rej_f = nrej_c.to(_tl.float32)
                n_prop_f = n_acc_f + n_rej_f
                denom = _tl.maximum(n_prop_f, 1.0)
                ratio = _tl.minimum(_tl.maximum(n_acc_f / denom, 0.0), 1.0)
                acc_v = _tl.where(n_prop_f > 0.0, ratio, _tl.full((), -1.0, _tl.float32))
                _tl.store(out_acc_ptr + b64, acc_v)

        if is_rej_row:
            h_idx = r_idx
        elif ALL_ACC_H:
            ns_ge1 = _tl.maximum(ns_c, z64 + 1)
            h_st = _tl.maximum(ql_b, f_idx - ns_ge1 + 1)
            h_idx = _tl.minimum(_tl.maximum(h_st + j_h.to(_tl.int64), z64), mr)
        else:
            h_idx = f_idx

        D64 = z64 + D
        d_offs = (pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)).to(_tl.int64)
        d_mask = d_offs < D64
        out_base = out_h_ptr + pid_row.to(_tl.int64) * (z64 + s_out_h_r)

        v_last = _tl.load(hs_ptr + h_idx * (z64 + s_hs_r) + d_offs, mask=d_mask, other=0.0)
        v_last_out = v_last.to(out_h_ptr.dtype.element_ty)
        if NUM_TAPS == 1:
            _tl.store(out_base + d_offs, v_last_out, mask=d_mask)
        else:
            tail_off64 = z64 + tail_off
            n_stored64 = z64 + n_stored
            rel = h_idx - tail_off64
            in_tail = (rel >= z64) & (rel < n_stored64)
            rel_c = _tl.minimum(_tl.maximum(rel, z64), _tl.maximum(n_stored64 - 1, z64))
            _tl.store(out_base + (NUM_TAPS - 1) * D64 + d_offs, v_last_out, mask=d_mask)
            s_tm64 = z64 + s_tap_m
            s_tr64 = z64 + s_tap_r
            for t in _tl.static_range(NUM_TAPS - 1):
                v_tap = _tl.load(
                    tap_ptr + t * s_tm64 + rel_c * s_tr64 + d_offs,
                    mask=d_mask & in_tail,
                    other=0.0,
                ).to(out_h_ptr.dtype.element_ty)
                v_out = _tl.where(in_tail, v_tap, v_last_out)
                _tl.store(out_base + t * D64 + d_offs, v_out, mask=d_mask)


def _gather_multitap_rows_eager(
    tap: Any,
    last_hidden_states: torch.Tensor,
    indices: torch.Tensor,
    *,
    total_tokens: int,
) -> torch.Tensor | None:
    """Gather `[len(indices), num_taps * D]` directly without concatenating all `total_tokens` rows."""
    m_taps = int(tap.num_taps)
    if m_taps <= 0:
        return None
    n_stored = min(int(total_tokens), int(tap.max_tokens))
    if n_stored <= 0:
        return None
    tail_off = max(0, int(total_tokens) - n_stored)
    d_dim = int(tap.hidden_size)
    idx_l = indices.to(device=tap.buffers.device, dtype=torch.long)
    hs_flat = last_hidden_states.detach().reshape(-1, d_dim)
    hs_rows = hs_flat.index_select(0, idx_l.to(device=hs_flat.device).clamp(0, max(0, hs_flat.shape[0] - 1)))
    hs_rows = hs_rows.to(device=tap.buffers.device, dtype=tap.dtype)
    rel = idx_l - tail_off
    rel_c = rel.clamp(0, n_stored - 1)
    parts = [tap.buffers[t].index_select(0, rel_c) for t in range(m_taps - 1)]
    parts.append(hs_rows)
    gathered = torch.cat(parts, dim=-1)
    if tail_off > 0:
        in_tail = (rel >= 0) & (rel < n_stored)
        fb_tiled = hs_rows.repeat(1, m_taps)
        gathered = torch.where(in_tail.unsqueeze(-1), gathered, fb_tiled)
    return gathered


def _slice_multitap_range_eager(
    tap: Any,
    last_hidden_states: torch.Tensor,
    lo: int,
    hi: int,
    *,
    total_tokens: int,
) -> torch.Tensor | None:
    """Slice `[hi - lo, num_taps * D]` directly from `tap.buffers[:M-1]` + `last_hidden_states` without full-seq cat."""
    if hi <= lo or int(tap.num_taps) <= 0:
        return None
    m_taps = int(tap.num_taps)
    n_stored = min(int(total_tokens), int(tap.max_tokens))
    if int(total_tokens) > int(tap.max_tokens) or n_stored < hi:
        return None
    d_dim = int(tap.hidden_size)
    hs_slice = last_hidden_states.detach().reshape(-1, d_dim)[lo:hi].to(device=tap.buffers.device, dtype=tap.dtype)
    parts = [tap.buffers[t, lo:hi] for t in range(m_taps - 1)]
    parts.append(hs_slice)
    return torch.cat(parts, dim=-1)

_PLUGIN_REGISTERED: bool = False
_RUNNER_HOOK_INSTALLED: bool = False
UNISPEC_ARCHITECTURE_NAME: str = "UniSpecAFHeader"
UNISPEC_METHOD_NAME: str = "unispec"


def recommended_vllm_compilation_config(
    *,
    max_num_seqs: int = 512,
    num_speculative_tokens: int = 7,
    max_prefill_tokens: int = 6144,
) -> dict[str, Any]:
    """Build vLLM `--compilation-config` with extended `cudagraph_capture_sizes` (Speculators v0.10.0 #1292/#1365).

    Prevents mixed prefill+decode steps and high-concurrency verification batches (`B*(K+1)`) from
    overflowing vLLM's default 512/1024 capture cap into CPU-bound eager execution on B200/B300/H200.
    """
    target_cap = max(
        int(max_prefill_tokens),
        int(max_num_seqs) * (max(1, int(num_speculative_tokens)) + 1),
    )
    sizes: list[int] = [1, 2, 4, 8]
    s = 16
    while s <= min(256, target_cap):
        sizes.append(s)
        s += 8
    s = 272
    while s <= min(1024, target_cap):
        sizes.append(s)
        s += 16
    s = 1280
    while s <= min(4096, target_cap):
        sizes.append(s)
        s += 256
    s = 5120
    while s <= target_cap:
        sizes.append(s)
        s += 1024
    if sizes[-1] < target_cap:
        sizes.append(target_cap)
    return {
        "cudagraph_capture_sizes": sorted(set(sizes)),
        "max_cudagraph_capture_size": int(max(sizes)),
    }


def _load_embed_and_lm_weights_from_checkpoint(
    model_path_or_id: str,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read raw `embed_tokens.weight` & `lm_head.weight` directly from safetensors on disk,
    bypassing scaled-embedding modules (e.g. `Gemma3TextScaledWordEmbedding`)."""
    from safetensors import safe_open

    p = Path(model_path_or_id)
    if not p.exists():
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(model_path_or_id, allow_patterns=["*.safetensors", "*.json"]))

    embed_keys = (
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "transformer.wte.weight",
        "gpt_neox.embed_in.weight",
    )
    lm_keys = (
        "lm_head.weight",
        "language_model.lm_head.weight",
    )

    index_path = p / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
    else:
        single = p / "model.safetensors"
        if single.exists():
            with safe_open(str(single), framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = "model.safetensors"

    def _pick(candidates: tuple[str, ...]) -> tuple[str | None, str | None]:
        for k in candidates:
            if k in weight_map:
                return k, weight_map[k]
        for k, fname in weight_map.items():
            for cand in candidates:
                if k.endswith(cand):
                    return k, fname
        return None, None

    emb_k, emb_f = _pick(embed_keys)
    lm_k, lm_f = _pick(lm_keys)
    if emb_k is None or emb_f is None:
        raise RuntimeError(f"Could not locate embed_tokens.weight in {p}")

    with safe_open(str(p / emb_f), framework="pt", device="cpu") as f:
        emb_w = f.get_tensor(emb_k).to(device=device, dtype=torch.bfloat16)

    if lm_k is not None and lm_f is not None:
        with safe_open(str(p / lm_f), framework="pt", device="cpu") as f:
            lm_w = f.get_tensor(lm_k).to(device=device, dtype=torch.bfloat16)
    else:
        # Tied embeddings (e.g. Llama-3.2-3B, Gemma-3-4B, Qwen3.5-4B)
        lm_w = emb_w
    return emb_w, lm_w


def _unwrap_language_model(target_model: Any) -> Any:
    """Unwrap VLM `*ForConditionalGeneration` and MTP wrappers (`Gemma-3`, `Qwen3.5`, `Mistral-Small-3`,
    `DeepSeek-V3/R1` MTP) so `.model.embed_tokens` and `.lm_head` resolve to the main language model."""
    if target_model is None:
        return None
    cur = target_model
    for _ in range(4):
        advanced = False
        for attr_chain in (
            ("main_model",),
            ("language_model",),
            ("model", "language_model"),
            ("llm",),
        ):
            nxt = cur
            for a in attr_chain:
                nxt = getattr(nxt, a, None)
                if nxt is None:
                    break
            if nxt is not None and nxt is not cur:
                cur = nxt
                advanced = True
                break
        if not advanced:
            break
    return cur


def _unwrap_base_layer(mod: Any) -> Any:
    """Unwrap LoRA / adapter wrappers (`base_layer`) installed by `GPUModelRunner.load_model`."""
    seen: set[int] = set()
    cur = mod
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        base = getattr(cur, "base_layer", None)
        if base is not None and base is not cur:
            cur = base
        else:
            break
    return cur


def _extract_vllm_embed_leaf(target_model: Any) -> Any | None:
    """Locate the unwrapped `VocabParallelEmbedding` / `nn.Embedding` leaf inside `target_model`,
    bypassing VLM wrappers, LoRA `base_layer` wrappers, and outer scaled-embedding modules."""
    if target_model is None:
        return None
    lm = _unwrap_language_model(target_model)
    roots = [lm] if lm is target_model else [lm, target_model]
    candidates: list[Any] = []
    for root in roots:
        if hasattr(root, "get_input_embeddings"):
            try:
                emb = root.get_input_embeddings()
                if emb is not None:
                    candidates.append(emb)
            except Exception:
                pass
        for attr_chain in (
            ("model", "embed_tokens"),
            ("model", "decoder", "embed_tokens"),
            ("transformer", "wte"),
            ("gpt_neox", "embed_in"),
            ("embed_tokens",),
        ):
            cur = root
            for a in attr_chain:
                cur = getattr(cur, a, None)
                if cur is None:
                    break
            if cur is not None:
                candidates.append(cur)

    for cand in candidates:
        leaf = _unwrap_base_layer(cand)
        if leaf is not None:
            return leaf
    return None


def _extract_vllm_lm_head_leaf(target_model: Any) -> Any | None:
    """Locate the unwrapped main-model `ParallelLMHead` / `lm_head` leaf, skipping attached MTP
    sub-heads (`mtp*`) and falling back to tied `embed_tokens`."""
    if target_model is None:
        return None
    lm = _unwrap_language_model(target_model)
    roots = [lm] if lm is target_model else [lm, target_model]
    for root in roots:
        for attr in ("lm_head", "embed_out", "output"):
            mod = getattr(root, attr, None)
            if mod is not None:
                # Skip attached MTP wrapper modules exposing `.shared_head` / `.mtp_lm_head`
                if "mtp" in type(mod).__name__.lower():
                    inner = getattr(mod, "lm_head", None) or getattr(mod, "base_lm_head", None)
                    if inner is not None:
                        return _unwrap_base_layer(inner)
                    continue
                return _unwrap_base_layer(mod)
    return _extract_vllm_embed_leaf(target_model)


def inspect_speculative_state_rollback_safety(
    vllm_config: Any,
    target_model: Any,
    runner: Any = None,
    *,
    num_speculative_tokens: int = 1,
) -> tuple[bool, list[str]]:
    """Generic `kv_cache_spec` + stateful-layer speculative rollback safety audit at mount time.

    Inspects non-attention state groups (`MambaSpec.num_speculative_blocks`, `use_replayssm`) and
    live model layers (`ShortConv`, `MambaMixer2`, `KimiDeltaAttention`/`KDA`, `GatedDeltaNet`).
    Returns `(is_safe, unsafe_reasons)`: whenever any stateful layer lacks verified speculative
    state rollback, UniSpec auto-clamps `K = 0` to guarantee 100% greedy parity!"""
    unsafe_reasons: list[str] = []
    cache_cfg = getattr(vllm_config, "cache_config", None) if vllm_config is not None else None
    use_replayssm = bool(getattr(cache_cfg, "use_replayssm", False)) if cache_cfg is not None else False
    prefix_caching = bool(getattr(cache_cfg, "enable_prefix_caching", False)) if cache_cfg is not None else False
    mamba_cache_mode = str(getattr(cache_cfg, "mamba_cache_mode", "none")) if cache_cfg is not None else "none"

    # 1. Inspect stateful non-attention layers inside `target_model`
    layer_classes: set[str] = set()
    if target_model is not None and hasattr(target_model, "modules"):
        try:
            for mod in target_model.modules():
                cname = type(mod).__name__
                low = cname.lower()
                if any(tag in low for tag in ("shortconv", "mambamixer", "gateddeltanet", "kimidelt", "kda", "linearattn")):
                    layer_classes.add(cname)
        except Exception:
            pass

    has_shortconv = any("shortconv" in c.lower() for c in layer_classes)
    has_kda = any(("kimidelt" in c.lower() or "kda" in c.lower()) for c in layer_classes)
    has_mamba2 = any("mambamixer" in c.lower() for c in layer_classes)
    has_gdn = any("gateddeltanet" in c.lower() for c in layer_classes)

    # 2. Inspect `kv_cache_config` / `MambaSpec` groups when runner is available
    kv_cfg = getattr(runner, "kv_cache_config", None) if runner is not None else None
    if kv_cfg is not None:
        groups = getattr(kv_cfg, "kv_cache_groups", None) or []
        for grp in groups:
            spec = getattr(grp, "kv_cache_spec", None)
            if spec is None:
                continue
            if "mamba" in type(spec).__name__.lower():
                n_spec_blk = int(getattr(spec, "num_speculative_blocks", 0) or 0)
                if (not use_replayssm) and num_speculative_tokens > 0 and n_spec_blk < num_speculative_tokens:
                    unsafe_reasons.append(
                        f"MambaSpec.num_speculative_blocks={n_spec_blk} < K={num_speculative_tokens} (ReplaySSM=False)"
                    )

    # 3. Verify layer-level rollback support in upstream vLLM V1
    model_cfg = getattr(vllm_config, "model_config", None) if vllm_config is not None else None
    hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else None
    arch_str = (
        type(target_model).__name__.lower()
        + " "
        + " ".join(str(a).lower() for a in (getattr(hf_cfg, "architectures", None) or ()))
    )
    # Inkling-2 (vLLM 0.35.0+, Inkling2Loop/Inkling2) has verified ShortConv speculative rollback
    # (confirmed bit-exact on cold/warm swe_code & prose with K=2 active drafting on A100).
    if has_shortconv and not use_replayssm and "inkling2" not in arch_str:
        unsafe_reasons.append("ShortConv lacks verified in-place rejection rollback in upstream vLLM V1")
    if has_kda and not use_replayssm:
        unsafe_reasons.append("KDA linear-attention lacks verified speculative rollback in upstream vLLM V1")
    if has_mamba2 and not use_replayssm:
        unsafe_reasons.append("Mamba2 lacks ReplaySSM speculative rollback (use_replayssm=False)")
    if has_gdn and prefix_caching and mamba_cache_mode == "align" and not use_replayssm:
        unsafe_reasons.append("GDN with mamba_cache_mode='align' + prefix_caching risks state misalignment")

    return (len(unsafe_reasons) == 0), unsafe_reasons


def _extract_vllm_embed_outer(target_model: Any) -> Any | None:
    """Locate the outer embedding module on `target_model` BEFORE unwrapping LoRA / offload wrappers."""
    if target_model is None:
        return None
    lm = _unwrap_language_model(target_model)
    roots = [lm] if lm is target_model else [lm, target_model]
    for root in roots:
        if hasattr(root, "get_input_embeddings"):
            try:
                emb = root.get_input_embeddings()
                if emb is not None:
                    return emb
            except Exception:
                pass
        for attr_chain in (
            ("model", "embed_tokens"),
            ("model", "decoder", "embed_tokens"),
            ("transformer", "wte"),
            ("gpt_neox", "embed_in"),
            ("embed_tokens",),
        ):
            cur = root
            for a in attr_chain:
                cur = getattr(cur, a, None)
                if cur is None:
                    break
            if cur is not None:
                return cur
    return None


def _devices_compatible(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


def _is_quantized_dtype(dt: Any) -> bool:
    if not isinstance(dt, torch.dtype):
        return False
    if not dt.is_floating_point:
        return True
    name = str(dt).lower()
    return "float8" in name or "fp8" in name or "float4" in name or "fp4" in name


def inspect_target_embedding_safety(
    target_model: Any,
    *,
    expected_device: torch.device | str | None = None,
    require_direct_gpu_embed: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Runtime diagnostic audit confirming CUDA-graph safety on standard GPU, quantized, and CPU-offloaded `embed_tokens`.

    Pure metadata inspection (NEVER invokes `embed_tokens.forward()`, allocates GPU memory, or syncs!).
    Key architectural invariant:
      - UniSpec `runtime_v2` (`Core1DS2` zero-weight architecture) NEVER accesses, hooks, or invokes the
        target model's `embed_tokens` inside CUDA graph capture or on the hot path (`runtime_v2_cudagraph_safe=True`).
      - Legacy `AF-Header` / `ByteHorizon` paths MUST NOT bind raw `embed_tokens.weight` or invoke
        `target_embed_module` inside CUDA graph capture when `direct_gpu_embed_safe=False` (quantized,
        CPU-offloaded, meta, custom, or TP-sharded embeddings).

    Returns `(is_safe, report)`:
      - By default (`require_direct_gpu_embed=False`), `is_safe` reflects `runtime_v2_cudagraph_safe` (`True`
        for standard GPU, quantized, AND CPU-offloaded embeddings!).
      - When `require_direct_gpu_embed=True`, `is_safe` reflects `direct_gpu_embed_safe`.
    """
    exp_dev = torch.device(expected_device) if expected_device is not None else None
    outer = _extract_vllm_embed_outer(target_model)
    leaf = _extract_vllm_embed_leaf(target_model)
    reasons: list[str] = []

    if leaf is None:
        report: dict[str, Any] = {
            "runtime_v2_cudagraph_safe": True,
            "unispec_touches_target_embed_in_cudagraph": False,
            "direct_gpu_embed_safe": False,
            "legacy_embed_cudagraph_safe": False,
            "embed_found": False,
            "embed_class": None,
            "embed_device": None,
            "embed_dtype": None,
            "is_cpu_offloaded": False,
            "is_quantized": False,
            "is_meta": False,
            "is_custom_module": False,
            "mode": "absent",
            "unsafe_for_direct_gpu_reasons": ["embed_tokens_not_found"],
        }
        return (report["direct_gpu_embed_safe"] if require_direct_gpu_embed else report["runtime_v2_cudagraph_safe"]), report

    w = getattr(leaf, "weight", None)
    if not isinstance(w, torch.Tensor):
        w = getattr(leaf, "qweight", None)
    embed_dev = w.device if isinstance(w, torch.Tensor) else None
    if embed_dev is None and hasattr(leaf, "parameters"):
        try:
            for p_e in leaf.parameters():
                embed_dev = p_e.device
                break
        except Exception:
            pass
    embed_dtype = w.dtype if isinstance(w, torch.Tensor) else None

    # Detect whether any non-embedding parameter of target_model lives on an accelerator (CUDA/XPU)
    model_has_gpu_params = False
    if target_model is not None and hasattr(target_model, "named_parameters"):
        try:
            for pname, p in target_model.named_parameters():
                if "embed" in pname.lower():
                    continue
                if p.device.type in ("cuda", "xpu"):
                    model_has_gpu_params = True
                    break
        except Exception:
            pass

    is_meta = bool(embed_dev is not None and embed_dev.type == "meta")
    if is_meta:
        reasons.append("meta_device_embed_tokens")

    # CPU-offload detection: device mismatch against expected_device/model GPU OR explicit offload hooks/attrs/class
    mods_to_check = [m for m in (outer, leaf) if m is not None]
    has_offload_marker = False
    for m in mods_to_check:
        cname_l = type(m).__name__.lower()
        if any(tag in cname_l for tag in ("offload", "cpuembed", "hostembed")):
            has_offload_marker = True
        if bool(getattr(m, "cpu_offload", False)) or bool(getattr(m, "offload_to_cpu", False)) or bool(getattr(m, "is_cpu_offloaded", False)):
            has_offload_marker = True
        hf_hook = getattr(m, "_hf_hook", None)
        if hf_hook is not None:
            if bool(getattr(hf_hook, "offload", False)) or "offload" in type(hf_hook).__name__.lower():
                has_offload_marker = True
            exec_d = getattr(hf_hook, "execution_device", None)
            if exec_d is not None and embed_dev is not None and str(exec_d) != str(embed_dev):
                has_offload_marker = True

    is_cpu_offloaded = bool(
        has_offload_marker
        or (
            embed_dev is not None
            and embed_dev.type == "cpu"
            and (
                model_has_gpu_params
                or (exp_dev is not None and exp_dev.type in ("cuda", "xpu"))
            )
        )
    )
    if is_cpu_offloaded:
        reasons.append(f"cpu_offloaded_embed_tokens(device={embed_dev}, expected={exp_dev})")

    # Quantization detection: dtype, quant_method, packed weight attrs, parameter/module class tags
    _QUANT_TAGS = (
        "quant", "4bit", "8bit", "bnb", "fp8", "fp4", "nf4", "gguf", "ggml",
        "awq", "gptq", "marlin", "int4", "int8", "compressed", "exl", "hqq",
    )
    is_quantized = False
    if embed_dtype is not None and _is_quantized_dtype(embed_dtype):
        is_quantized = True
        reasons.append(f"quantized_embed_dtype({embed_dtype})")
    if w is not None:
        w_cls = type(w).__name__.lower()
        if any(tag in w_cls for tag in _QUANT_TAGS) or hasattr(w, "quant_state") or hasattr(w, "CB"):
            is_quantized = True
            reasons.append(f"quantized_embed_param_type({type(w).__name__})")
    for m in mods_to_check:
        m_cls = type(m).__name__.lower()
        if any(tag in m_cls for tag in _QUANT_TAGS):
            is_quantized = True
            reasons.append(f"quantized_embed_module_type({type(m).__name__})")
        qm = getattr(m, "quant_method", None)
        if qm is not None and "unquantized" not in type(qm).__name__.lower():
            is_quantized = True
            reasons.append(f"quantized_embed_method({type(qm).__name__})")
        for q_attr in ("qweight", "quant_state", "weight_scale", "weight_scales", "scales", "qzeros", "ggml_type", "quant_type"):
            if getattr(m, q_attr, None) is not None:
                is_quantized = True
                reasons.append(f"quantized_embed_attr({q_attr})")
                break
        bits_attr = getattr(m, "bits", None)
        if isinstance(bits_attr, int) and 0 < bits_attr < 16:
            is_quantized = True
            reasons.append(f"quantized_embed_bits({bits_attr})")

    tp_size = int(getattr(leaf, "tp_size", 1) or 1)
    if tp_size > 1:
        reasons.append(f"tp_sharded_embed_tokens(tp_size={tp_size})")

    is_custom_module = bool(
        (not isinstance(w, torch.Tensor))
        or w.ndim != 2
        or (not isinstance(leaf, torch.nn.Embedding) and getattr(leaf, "weight", None) is None)
    )
    if is_custom_module:
        reasons.append(f"custom_or_weightless_embed_module({type(leaf).__name__})")

    if exp_dev is not None and embed_dev is not None and not _devices_compatible(embed_dev, exp_dev) and not is_cpu_offloaded and not is_meta:
        reasons.append(f"device_mismatch(embed={embed_dev}, expected={exp_dev})")

    if embed_dev is not None and embed_dev.type == "cpu" and not is_cpu_offloaded:
        # Pure CPU-only test host: not GPU-resident, so direct GPU embed is False
        reasons.append("non_gpu_cpu_embed_tokens")

    direct_gpu_safe = bool(
        (not reasons)
        and isinstance(w, torch.Tensor)
        and w.ndim == 2
        and w.device.type in ("cuda", "xpu")
        and w.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )

    if is_meta:
        mode = "meta"
    elif is_quantized and is_cpu_offloaded:
        mode = "quantized_cpu_offloaded"
    elif is_cpu_offloaded:
        mode = "cpu_offloaded"
    elif is_quantized:
        mode = "quantized"
    elif is_custom_module:
        mode = "custom"
    elif direct_gpu_safe:
        mode = "standard_gpu"
    elif embed_dev is not None and embed_dev.type == "cpu":
        mode = "standard_cpu"
    else:
        mode = "guarded"

    report = {
        "runtime_v2_cudagraph_safe": True,
        "unispec_touches_target_embed_in_cudagraph": False,
        "direct_gpu_embed_safe": direct_gpu_safe,
        "legacy_embed_cudagraph_safe": direct_gpu_safe,
        "embed_found": True,
        "embed_class": type(leaf).__name__,
        "embed_device": str(embed_dev) if embed_dev is not None else None,
        "embed_dtype": str(embed_dtype) if embed_dtype is not None else None,
        "is_cpu_offloaded": is_cpu_offloaded,
        "is_quantized": is_quantized,
        "is_meta": is_meta,
        "is_custom_module": is_custom_module,
        "mode": mode,
        "unsafe_for_direct_gpu_reasons": list(dict.fromkeys(reasons)),
    }
    return (direct_gpu_safe if require_direct_gpu_embed else True), report


def _fill_lora_from_source(
    src: Any,
    req_ids: Sequence[Any],
    n: int,
    out: list[str | None] | None,
    *,
    idx_np: Any = None,
) -> tuple[list[str | None] | None, bool]:
    if src is None:
        return out, False
    if isinstance(src, dict):
        if not src:
            return out, False
        hit = False
        for i in range(n):
            if out is not None and out[i] is not None:
                continue
            rid = req_ids[i]
            if rid in src:
                norm = _normalize_lora_id(src[rid])
                if norm is not None:
                    if out is None:
                        out = [None] * n
                    out[i] = norm
                    hit = True
        return out, hit
    if isinstance(src, torch.Tensor):
        if src.device.type != "cpu" or src.ndim != 1:
            return out, False
        src_list = src.tolist()
        slen = len(src_list)
        lim = n if n < slen else slen
        hit = False
        idx_len = len(idx_np) if idx_np is not None else 0
        for i in range(lim):
            if out is not None and out[i] is not None:
                continue
            row_i = int(idx_np[i]) if (idx_np is not None and i < idx_len and int(idx_np[i]) < slen) else i
            raw_v = src_list[row_i]
            if not raw_v:
                continue
            norm = _normalize_lora_id(raw_v)
            if norm is not None:
                if out is None:
                    out = [None] * n
                out[i] = norm
                hit = True
        return out, hit
    if hasattr(src, "index_mapping") or hasattr(src, "prompt_mapping"):
        seq = getattr(src, "prompt_mapping", None) or getattr(src, "index_mapping", None)
        if seq is not None and not isinstance(seq, (str, bytes)):
            return _fill_lora_from_source(seq, req_ids, n, out, idx_np=idx_np)
        return out, False
    if not isinstance(src, (str, bytes)) and hasattr(src, "__len__") and hasattr(src, "__getitem__"):
        try:
            slen = len(src)
        except Exception:
            return out, False
        if slen <= 0:
            return out, False
        lim = n if n < slen else slen
        hit = False
        idx_len = len(idx_np) if idx_np is not None else 0
        for i in range(lim):
            if out is not None and out[i] is not None:
                continue
            row_i = int(idx_np[i]) if (idx_np is not None and i < idx_len and int(idx_np[i]) < slen) else i
            raw_v = src[row_i]
            if raw_v is None or raw_v == 0 or raw_v == "":
                continue
            norm = _normalize_lora_id(raw_v)
            if norm is not None:
                if out is None:
                    out = [None] * n
                out[i] = norm
                hit = True
        return out, hit
    return out, False


def extract_vllm_lora_ids(
    input_batch: Any,
    req_ids: Sequence[Any],
    *,
    runner: Any = None,
    req_states: Any = None,
) -> list[str | None] | None:
    """Zero-sync extraction of active per-request `lora_id` / `lora_int_id` from vLLM `input_batch` / `runner`.

    Gracefully returns `None` (base model) whenever vLLM LoRA is off, absent, or all requests use the base model.
    Never performs a GPU->CPU synchronization!
    """
    n = len(req_ids)
    if n <= 0:
        return None
    out: list[str | None] | None = None
    idx_np_ib = getattr(input_batch, "idx_mapping_np", None) if input_batch is not None else None

    if input_batch is not None:
        for attr in _IB_LORA_ATTRS:
            src = getattr(input_batch, attr, None)
            if src is not None:
                out, hit = _fill_lora_from_source(src, req_ids, n, out)
                if hit and out is not None and all(x is not None for x in out):
                    return out

    if runner is not None:
        # vLLM 0.35+ model runner v2 keeps per-request LoRAs in `runner.lora_state`:
        #   - `lora_state.lora_requests`: dict[req_id -> LoRARequest] (or sequence)
        #   - `lora_state.lora_ids`: int32 array/CpuGpuBuffer indexed by request slot (`idx_mapping_np`)
        lora_state = getattr(runner, "lora_state", None)
        if lora_state is not None:
            ls_reqs = getattr(lora_state, "lora_requests", None)
            if ls_reqs:
                out, hit = _fill_lora_from_source(ls_reqs, req_ids, n, out)
                if hit and out is not None and all(x is not None for x in out):
                    return out
            raw_ls_ids = getattr(lora_state, "lora_ids", None)
            if raw_ls_ids is not None:
                raw_ls_cpu = getattr(raw_ls_ids, "np", raw_ls_ids)
                if isinstance(raw_ls_cpu, torch.Tensor):
                    if raw_ls_cpu.device.type == "cpu" and raw_ls_cpu.ndim == 1:
                        raw_ls_cpu = raw_ls_cpu.tolist()
                    else:
                        raw_ls_cpu = None
                if raw_ls_cpu is not None and not isinstance(raw_ls_cpu, (str, bytes)) and hasattr(raw_ls_cpu, "__len__"):
                    slen = len(raw_ls_cpu)
                    lim = n if n < slen else slen
                    idx_len = len(idx_np_ib) if idx_np_ib is not None else 0
                    # Fast zero-alloc scan: skip building int_to_name unless a non-zero slot is found
                    int_to_name: dict[int, str] | None = None
                    for i in range(lim):
                        if out is not None and out[i] is not None:
                            continue
                        row_i = (
                            int(idx_np_ib[i])
                            if (idx_np_ib is not None and i < idx_len and int(idx_np_ib[i]) < slen)
                            else i
                        )
                        raw_v = raw_ls_cpu[row_i]
                        if raw_v is None or raw_v == 0 or raw_v == "":
                            continue
                        if int_to_name is None:
                            int_to_name = {}
                            if isinstance(ls_reqs, dict):
                                for _lr in ls_reqs.values():
                                    _iid = getattr(_lr, "lora_int_id", None)
                                    _nm = _normalize_lora_id(_lr)
                                    if _iid is not None and int(_iid) > 0 and _nm is not None:
                                        int_to_name[int(_iid)] = _nm
                            elif isinstance(ls_reqs, (list, tuple)):
                                for _lr in ls_reqs:
                                    _iid = getattr(_lr, "lora_int_id", None)
                                    _nm = _normalize_lora_id(_lr)
                                    if _iid is not None and int(_iid) > 0 and _nm is not None:
                                        int_to_name[int(_iid)] = _nm
                        try:
                            iv = int(raw_v)
                        except Exception:
                            iv = 0
                        norm = int_to_name.get(iv) if iv > 0 else None
                        if norm is None:
                            norm = _normalize_lora_id(raw_v)
                        if norm is not None:
                            if out is None:
                                out = [None] * n
                            out[i] = norm
                    if out is not None and all(x is not None for x in out):
                        return out
            req_map_ls = getattr(lora_state, "req_id_to_lora_id", None)
            if req_map_ls:
                out, hit = _fill_lora_from_source(req_map_ls, req_ids, n, out)
                if hit and out is not None and all(x is not None for x in out):
                    return out
        for attr in _RUNNER_LORA_ATTRS:
            src = getattr(runner, attr, None)
            if src:
                out, hit = _fill_lora_from_source(src, req_ids, n, out)
                if hit and out is not None and all(x is not None for x in out):
                    return out

    if req_states is not None:
        for attr in _RS_LORA_ATTRS:
            raw_rs = getattr(req_states, attr, None)
            if raw_rs is not None:
                raw_rs_cpu = getattr(raw_rs, "np", raw_rs)
                out, hit = _fill_lora_from_source(raw_rs_cpu, req_ids, n, out, idx_np=idx_np_ib)
                if hit and out is not None and all(x is not None for x in out):
                    return out
    return out


def _extract_raw_gpu_embed_weight(
    target_model: Any,
    *,
    vocab_size: int,
    hidden_size: int,
    expected_device: torch.device | str | None = None,
) -> torch.Tensor | None:
    """Return a zero-copy GPU view of raw unscaled `embed_tokens.weight[:vocab_size]` ONLY when
    unquantized, GPU-resident on `expected_device`, and unsharded (`TP == 1`).
    Returns `None` cleanly for CPU-offloaded, quantized, meta, custom, or `TP > 1` embeddings."""
    is_direct_safe, _ = inspect_target_embedding_safety(
        target_model,
        expected_device=expected_device,
        require_direct_gpu_embed=True,
    )
    if not is_direct_safe:
        return None
    leaf = _extract_vllm_embed_leaf(target_model)
    if leaf is None:
        return None
    if int(getattr(leaf, "tp_size", 1)) > 1:
        return None
    w = getattr(leaf, "weight", None)
    if (
        isinstance(w, torch.Tensor)
        and w.device.type in ("cuda", "xpu")
        and (expected_device is None or _devices_compatible(w.device, torch.device(expected_device)))
        and w.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and w.ndim == 2
        and w.shape[1] == hidden_size
        and w.shape[0] >= vocab_size
    ):
        return w[:vocab_size]
    return None


def _resolve_tp_process_group(tp_group: Any | None, tp_size: int) -> Any | None:
    """Resolve a PyTorch `ProcessGroup` from a vLLM `GroupCoordinator` or default TP group."""
    if tp_size <= 1:
        return None
    if tp_group is not None:
        return getattr(tp_group, "device_group", tp_group)
    try:
        from vllm.distributed import get_tp_group  # type: ignore[import-not-found]

        g = get_tp_group()
        return getattr(g, "device_group", g)
    except Exception:
        return None


def _get_lm_head_shard_meta(
    lm_leaf: Any,
) -> tuple[int, int, int, int, int, Any | None]:
    """Read exact `ParallelLMHead` shard metadata (`n_org`, `vocab_offset`, `global_vocab_size`,
    `tp_size`, `tp_rank`, `tp_group`) using `shard_indices.org_vocab_start_index` so unequal
    TP partitions (when `V % (64 * TP) != 0`) always map to exact global token IDs."""
    shard_indices = getattr(lm_leaf, "shard_indices", None)
    if shard_indices is not None:
        n_org = int(shard_indices.num_org_elements)
        vocab_offset = int(shard_indices.org_vocab_start_index)
        global_vocab_size = int(getattr(lm_leaf, "org_vocab_size", vocab_offset + n_org))
        tp_size = int(getattr(lm_leaf, "tp_size", 1))
        tp_rank = int(getattr(lm_leaf, "tp_rank", 0))
        tp_group = getattr(lm_leaf, "parallel_group", None)
    else:
        w_ref = getattr(lm_leaf, "weight", None)
        if isinstance(w_ref, torch.Tensor) and w_ref.ndim == 2:
            n_org = int(w_ref.shape[0])
        else:
            n_org = int(getattr(lm_leaf, "org_vocab_size", getattr(lm_leaf, "out_features", 0)))
        vocab_offset = 0
        global_vocab_size = n_org
        tp_size = int(getattr(lm_leaf, "tp_size", 1))
        tp_rank = int(getattr(lm_leaf, "tp_rank", 0))
        tp_group = getattr(lm_leaf, "parallel_group", None)
    return n_org, vocab_offset, global_vocab_size, tp_size, tp_rank, tp_group


@torch.inference_mode()
def probe_vllm_lm_head_anchors_and_projector(
    lm_head: Any,
    *,
    hidden_size: int,
    target_token_ids: Sequence[int],
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    chunk_size: int = 512,
    force_probe: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, Any | None, int, int, int, int, int, Any | None, bool]:
    """Two-pass zero-`W_lm_local` probe for quantized/packed/GGUF `ParallelLMHead` layers.

    Avoids materializing a multi-GB dense `[V_shard, d_T]` BF16 weight matrix (~2.15 GB on
    9B-14B `248k-262k`-vocab models):
      - **Fast path (unquantized float weight):** returns a zero-copy `w[:n_org]` view (`0 B`).
      - **Two-pass probe (packed/AWQ/GPTQ/GGUF/FP8):**
          1. Pass 1 (`chunk_size=512` rows of `I_d`): keeps ONLY `out[:, local_anchor_cols]`
             (`<= 16,384` cols) and frees `out` every iteration (`~250 MB` transient peak).
          2. Pass 2 closure (`w_up_projector(pi_out_unit)`): runs ONE single `512`-row call
             `quant_method.apply(lm_head, pi_out_unit.T, bias=None)[:, :n_org].T` directly into
             `QuantizedWUp`!

    Returns `(lm_anchor_rows, lm_head_weight_or_none, w_up_projector_or_none, n_org, vocab_offset,
    global_vocab_size, tp_size, tp_rank, tp_pg, used_probe)`.
    """
    lm_leaf = _unwrap_base_layer(lm_head)
    n_org, vocab_offset, global_vocab_size, tp_size, tp_rank, raw_tp_group = _get_lm_head_shard_meta(lm_leaf)
    tp_pg = _resolve_tp_process_group(raw_tp_group, tp_size)

    t_ids_gpu = torch.as_tensor(target_token_ids, dtype=torch.long, device=device)
    local_ids = t_ids_gpu - vocab_offset
    owned = (local_ids >= 0) & (local_ids < n_org)
    local_anchor_cols = local_ids[owned]
    has_owned = bool(owned.any())

    w = getattr(lm_leaf, "weight", None)
    is_plain_float = (
        isinstance(w, torch.Tensor)
        and w.is_floating_point()
        and w.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
        and w.ndim == 2
        and w.shape[1] == hidden_size
        and w.shape[0] >= n_org
    )
    if is_plain_float and not force_probe:
        w_view = w[:n_org]
        if tp_size <= 1:
            lm_anchor_rows = w_view[t_ids_gpu].to(device=device, dtype=dtype)
        else:
            lm_anchor_rows = torch.zeros((t_ids_gpu.shape[0], hidden_size), dtype=dtype, device=device)
            if has_owned:
                lm_anchor_rows[owned] = w_view[local_anchor_cols].to(device=device, dtype=dtype)
            lm_anchor_rows = _tp_all_reduce_tensor(lm_anchor_rows, raw_tp_group)
        return (
            lm_anchor_rows,
            w_view,
            None,
            n_org,
            vocab_offset,
            global_vocab_size,
            tp_size,
            tp_rank,
            tp_pg,
            False,
        )

    qm = getattr(lm_leaf, "quant_method", None)
    if qm is None or not hasattr(qm, "apply"):
        raise RuntimeError(
            f"Cannot probe quantized lm_head {type(lm_leaf).__name__}: missing quant_method.apply()"
        )

    # Pass 1: extract ONLY `<= 16,384` matched anchor columns (`~250 MB` transient peak; ZERO dense W_lm_local!)
    lm_anchor_rows = torch.zeros((t_ids_gpu.shape[0], hidden_size), dtype=dtype, device=device)
    eye_blk = torch.eye(min(chunk_size, hidden_size), dtype=dtype, device=device)
    for c0 in range(0, hidden_size, chunk_size):
        c1 = min(hidden_size, c0 + chunk_size)
        cw = c1 - c0
        I_chunk = torch.zeros((cw, hidden_size), dtype=dtype, device=device)
        I_chunk[:, c0:c1] = eye_blk[:cw, :cw]
        out = qm.apply(lm_leaf, I_chunk, bias=None)
        if has_owned:
            lm_anchor_rows[owned, c0:c1] = out[:, local_anchor_cols].to(dtype=dtype, device=device).T
        del out, I_chunk
    if tp_size > 1:
        lm_anchor_rows = _tp_all_reduce_tensor(lm_anchor_rows, raw_tp_group)

    # Pass 2 closure: ONE single 512-row `quant_method.apply(lm_leaf, Pi_out_unit.T)` -> `[n_org, 512]`
    def _w_up_projector(pi_out_unit: torch.Tensor) -> torch.Tensor:
        out = qm.apply(lm_leaf, pi_out_unit.T.to(dtype=dtype, device=device).contiguous(), bias=None)
        return out[:, :n_org].to(dtype=pi_out_unit.dtype, device=device).T.contiguous()

    return (
        lm_anchor_rows,
        None,
        _w_up_projector,
        n_org,
        vocab_offset,
        global_vocab_size,
        tp_size,
        tp_rank,
        tp_pg,
        True,
    )


@torch.inference_mode()
def probe_vllm_lm_head_weight(
    lm_head: Any,
    *,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    chunk_size: int = 512,
    force_probe: bool = False,
) -> tuple[torch.Tensor, int, int, int, int, Any | None, bool]:
    """Convenience full-matrix probe (for diagnostics/unit tests); production mounting uses
    `probe_vllm_lm_head_anchors_and_projector()` to avoid materializing dense `[V_shard, d_T]`."""
    lm_leaf = _unwrap_base_layer(lm_head)
    n_org, vocab_offset, global_vocab_size, tp_size, tp_rank, tp_group = _get_lm_head_shard_meta(lm_leaf)

    w = getattr(lm_leaf, "weight", None)
    is_plain_float = (
        isinstance(w, torch.Tensor)
        and w.is_floating_point()
        and w.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
        and w.ndim == 2
        and w.shape[1] == hidden_size
        and w.shape[0] >= n_org
    )
    if is_plain_float and not force_probe:
        return w[:n_org], vocab_offset, global_vocab_size, tp_size, tp_rank, tp_group, False

    qm = getattr(lm_leaf, "quant_method", None)
    if qm is None or not hasattr(qm, "apply"):
        raise RuntimeError(
            f"Cannot probe quantized lm_head {type(lm_leaf).__name__}: missing quant_method.apply()"
        )

    W_local = torch.empty((n_org, hidden_size), dtype=dtype, device=device)
    eye_blk = torch.eye(min(chunk_size, hidden_size), dtype=dtype, device=device)
    for c0 in range(0, hidden_size, chunk_size):
        c1 = min(hidden_size, c0 + chunk_size)
        cw = c1 - c0
        I_chunk = torch.zeros((cw, hidden_size), dtype=dtype, device=device)
        I_chunk[:, c0:c1] = eye_blk[:cw, :cw]
        out = qm.apply(lm_leaf, I_chunk, bias=None)
        W_local[:, c0:c1] = out[:, :n_org].to(dtype=dtype, device=device).T
    return W_local, vocab_offset, global_vocab_size, tp_size, tp_rank, tp_group, True


def _tp_all_reduce_tensor(tensor: torch.Tensor, tp_group: Any | None = None) -> torch.Tensor:
    """Reduce a tensor across TP ranks via vLLM's parallel group or `torch.distributed`."""
    if tp_group is not None and hasattr(tp_group, "all_reduce"):
        return tp_group.all_reduce(tensor)
    try:
        from vllm.distributed import tensor_model_parallel_all_reduce  # type: ignore[import-not-found]

        return tensor_model_parallel_all_reduce(tensor)
    except Exception:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
        return tensor


@torch.inference_mode()
def extract_verify_logits_to_shm(
    shm_ring: Any,
    logits: torch.Tensor,         # [sum(1 + K_b), V] raw pre-parse_output verify logits
    sampler_output: Any,          # SamplerOutput(sampled_token_ids, num_sampled, num_rejected)
    input_batch: Any,             # InputBatch(num_reqs, idx_mapping_np, cu_num_logits_np, ...)
    *,
    session_hash: int = 0,
    retention_policy: int = 0,
    step_counter: int = 0,
) -> tuple[int, int]:
    """Worker-side pre-`parse_output` `ShmVerifyLogger` hook.

    Extracts top-16 target token IDs & logprobs directly from raw verify `logits` on GPU
    BEFORE `RejectionSampler.parse_output` discards rejected draft positions, pushing BOTH:
      - `accepted = 1`: verified accepted draft tokens & bonus tokens
      - `accepted = 0`: on-policy rejected draft positions (`j == num_sampled[b] - 1` when
        `num_rejected[b] > 0`) carrying the exact target distribution `p_T(. | accepted prefix)`
        for 3x OSD hard-example mining — while user traffic uses `SamplingParams(logprobs=None)`!

    Returns `(n_accepted_written, n_rejected_written)`.
    """
    num_reqs = int(getattr(input_batch, "num_reqs", 0))
    if num_reqs <= 0 or logits is None or logits.numel() == 0:
        return 0, 0

    sampled_ids = getattr(sampler_output, "sampled_token_ids", None)
    num_sampled = getattr(sampler_output, "num_sampled", None)
    num_rejected = getattr(sampler_output, "num_rejected", None)
    if sampled_ids is None or num_sampled is None or num_rejected is None:
        return 0, 0

    cu_np = getattr(input_batch, "cu_num_logits_np", None)
    if cu_np is None:
        cu_t = getattr(input_batch, "cu_num_logits", None)
        if cu_t is None:
            return 0, 0
        cu_list = cu_t[: num_reqs + 1].detach().cpu().tolist()
    else:
        cu_list = [int(x) for x in cu_np[: num_reqs + 1]]

    idx_np = getattr(input_batch, "idx_mapping_np", None)
    if idx_np is not None:
        req_ids = [int(x) for x in idx_np[:num_reqs]]
    else:
        req_ids = list(range(num_reqs))

    ns_list = num_sampled[:num_reqs].detach().cpu().tolist()
    nr_list = num_rejected[:num_reqs].detach().cpu().tolist()
    samp_cpu = sampled_ids[:num_reqs].detach().cpu().tolist()

    # Collect ONLY causally valid draft slots `0 .. min(m, K - 1)` where `m` is the number of
    # accepted drafts on this step (`m` accepted records + at most 1 causally valid rejected record
    # at index `m`; trailing off-branch slots `m + 1 .. K - 1` are strictly discarded!).
    sel_rows: list[int] = []
    meta: list[tuple[int, int, int, int, int]] = []  # (seq_id, tok_id, pos, accepted_flag, slot)
    total_rows = int(logits.shape[0])
    for b in range(num_reqs):
        lo = int(cu_list[b])
        hi = min(int(cu_list[b + 1]), total_rows)
        n_rows = hi - lo
        k_drafts = n_rows - 1  # n_rows == 1 + K_drafts
        if k_drafts <= 0:
            continue
        ns = max(0, min(int(ns_list[b]), n_rows))
        if ns <= 0:
            continue
        nr = max(0, min(int(nr_list[b]), k_drafts))
        # Exact count of accepted draft tokens m in {0 .. k_drafts}
        m = max(0, min(k_drafts - nr, ns - 1))
        # Emit ONLY slots 0 .. min(m, k_drafts - 1):
        #   j in 0 .. m - 1          -> accepted draft (acc_flag = 1)
        #   j == m (if m < k_drafts) -> first causally valid rejected draft (acc_flag = 0)
        #   j > m                    -> off-branch shadow slots, strictly discarded!
        n_emit = min(m + 1, k_drafts)
        row_toks = samp_cpu[b] if isinstance(samp_cpu[b], list) else [int(samp_cpu[b])]
        seq_id = int(req_ids[b]) + 1
        for j in range(n_emit):
            acc_flag = 1 if j < m else 0
            tok_id = int(row_toks[j]) if j < len(row_toks) else 0
            sel_rows.append(lo + j)
            meta.append((seq_id, tok_id, int(step_counter) * 8 + j, acc_flag, j))

    if not sel_rows:
        return 0, 0

    k_top = min(16, int(logits.shape[-1]))
    row_idx = torch.tensor(sel_rows, dtype=torch.long, device=logits.device)
    lps = F.log_softmax(logits[row_idx].float(), dim=-1)
    top_vals, top_ids = torch.topk(lps, k=k_top, dim=-1)
    top_ids_cpu = top_ids.cpu().tolist()
    top_lps_cpu = top_vals.cpu().tolist()

    n_acc = 0
    n_rej = 0
    for (seq_id, tok_id, pos, acc_flag, slot), tids, tlps in zip(meta, top_ids_cpu, top_lps_cpu):
        while len(tids) < 16:
            tids.append(tids[-1] if tids else 0)
            tlps.append(-20.0)
        ok = shm_ring.push(
            seq_id,
            max(0, int(tok_id)),
            pos,
            acc_flag,
            slot,
            0,
            tids,
            tlps,
            int(session_hash),
            int(retention_policy),
        )
        if ok:
            if acc_flag:
                n_acc += 1
            else:
                n_rej += 1
    return n_acc, n_rej


def log_vllm_outputs_to_shm(
    shm_ring: Any,
    vllm_outputs: Sequence[Any],
    *,
    session_hash: int = 0,
    retention_policy: int = 0,
) -> int:
    """Fallback client-side logger extracting top-16 logprobs from `RequestOutput` objects
    (for accepted tokens only; prefer the worker-side `extract_verify_logits_to_shm` hook
    which captures BOTH accepted & rejected draft positions with `SamplingParams(logprobs=None)`)."""
    written = 0
    for req_idx, req_out in enumerate(vllm_outputs):
        if not getattr(req_out, "outputs", None):
            continue
        comp = req_out.outputs[0]
        tok_ids = list(getattr(comp, "token_ids", []))
        lp_steps = getattr(comp, "logprobs", None)
        if not lp_steps:
            continue
        for pos, (tok_id, lp_map) in enumerate(zip(tok_ids, lp_steps)):
            if not lp_map:
                continue
            ranked = sorted(
                ((int(tid), float(getattr(val, "logprob", val))) for tid, val in lp_map.items()),
                key=lambda kv: kv[1],
                reverse=True,
            )[:16]
            if not ranked:
                continue
            top_ids = [kv[0] for kv in ranked]
            top_lps = [kv[1] for kv in ranked]
            while len(top_ids) < 16:
                top_ids.append(top_ids[-1])
                top_lps.append(-20.0)
            ok = shm_ring.push(
                req_idx + 1,
                int(tok_id),
                pos,
                1,
                0,
                0,
                top_ids,
                top_lps,
                int(session_hash),
                int(retention_policy),
            )
            if ok:
                written += 1
    return written


def _make_speculator_config_subclass() -> type:
    """Create a `SpeculatorConfig`-compatible subclass when running inside live vLLM."""
    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (  # type: ignore[import-not-found]
            SpeculatorConfig,
        )
    except Exception:
        SpeculatorConfig = object  # type: ignore[assignment]

    class _UniSpecSpeculatorConfig(SpeculatorConfig):  # type: ignore[misc,valid-type]
        """Upstream vLLM V1 `SpeculatorConfig` for `--speculative-config '{"method": "unispec"}'`. """

        base_method: ClassVar[str | None] = "ngram_gpu"
        speculator_class: ClassVar[str | None] = "unispec.vllm_plugin.UniSpecVllmPluginSpeculator"
        uses_target_hidden_states: ClassVar[bool] = True
        parallel_drafting: ClassVar[bool] = True
        prefer_dense_token_history: ClassVar[bool] = True
        adaptive_verification_uses_draft_logits: ClassVar[bool] = False
        supported_options: ClassVar[frozenset[str]] = frozenset(
            {
                "speculator_options",
                "enable_adaptive_verification",
                "num_speculative_tokens_per_batch_size",
            }
        )

        @classmethod
        def configure(cls, spec: Any) -> None:
            if hasattr(super(), "configure"):
                super().configure(spec)
            opts = dict(getattr(spec, "speculator_options", None) or {})
            oc_enabled = bool(
                opts.get("enable_online_causal_head", os.environ.get("UNISPEC_ONLINE_CAUSAL_HEAD", "0") == "1")
            )
            env_v2 = os.environ.get("UNISPEC_RUNTIME_V2", "").strip().lower()
            v2_default = False if env_v2 in ("0", "false", "no") else True
            v2_enabled = bool(opts.get("runtime_v2", v2_default))
            if v2_enabled and bool(opts.get("auto_ridge_stepdown", True)):
                cur_k_v2 = int(getattr(spec, "num_speculative_tokens", None) or 3)
                _scale_p = str(opts.get("scale_preset", os.environ.get("UNISPEC_V2_SCALE_PRESET", "")) or "").strip().lower()
                _def_ridge = 1024 if _scale_p == "enterprise" else 256
                _def_min_b = 64 if _scale_p == "enterprise" else 32
                ridge_tok = int(opts.get("ridge_token_budget", os.environ.get("UNISPEC_V2_RIDGE_TOKEN_BUDGET", _def_ridge)))
                ridge_min_b = int(opts.get("ridge_min_batch", os.environ.get("UNISPEC_V2_RIDGE_MIN_BATCH", _def_min_b)))
                if getattr(spec, "disable_by_batch_size", None) is None and cur_k_v2 > 0 and ridge_tok > 0:
                    # vLLM checks `num_reqs > disable_by_batch_size`, so subtract 1 to trigger at B*(1+K) >= ridge_tok
                    ridge_b = max(ridge_min_b, ridge_tok // (1 + cur_k_v2) - 1)
                    spec.disable_by_batch_size = ridge_b
                    logger.info(
                        "UniSpec runtime_v2 auto_ridge_stepdown: disable_by_batch_size=%d (K=%d, ridge=%d toks, min_b=%d)",
                        ridge_b,
                        cur_k_v2,
                        ridge_tok,
                        ridge_min_b,
                    )
            default_auto_k = "0" if (oc_enabled or v2_enabled) else "1"
            auto_k_env = os.environ.get("UNISPEC_AUTO_STATIC_K_MAX", default_auto_k) != "0"
            if not bool(opts.get("auto_static_k_max", auto_k_env)):
                return
            if getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None:
                return
            try:
                cur_k = int(getattr(spec, "num_speculative_tokens", None) or 4)
                t_cfg = getattr(spec, "target_model_config", None)
                hf_txt = getattr(t_cfg, "hf_text_config", None) if t_cfg is not None else None
                quant = getattr(t_cfg, "quantization", None) if t_cfg is not None else None
                rf = RooflineKSelector.from_hf_config(hf_txt, quantization=quant)
                rec_k = int(rf.recommend_static_k_max(default_k_max=cur_k))
                if rec_k != cur_k:
                    spec.num_speculative_tokens = rec_k
                    logger.info(
                        "UniSpec RooflineKSelector selected static num_speculative_tokens=%d "
                        "(down from %d; MoE=%d, GDN=%.2f, INT4=%s) preserving FULL_AND_PIECEWISE CUDA graphs",
                        rec_k,
                        cur_k,
                        rf.num_experts,
                        rf.gdn_layer_fraction,
                        rf.is_quantized_int4,
                    )
            except Exception as exc:
                logger.debug("UniSpec static K_max recommendation skipped: %s", exc)

    _UniSpecSpeculatorConfig.__name__ = "UniSpecSpeculatorConfig"
    _UniSpecSpeculatorConfig.__qualname__ = "UniSpecSpeculatorConfig"
    return _UniSpecSpeculatorConfig


class _AFHeaderGraphBucket:
    """Single-capture `torch.cuda.CUDAGraph` runner for a fixed batch bucket `B_cap in {1, 2, 4}`.

    Captures `embed_proj(bonus_ids)` + `AFHeader.forward(...)` (Conv-SwiGLU + S-LoRA +
    Triton `QuantizedWUp` + `topk(16)` + Viterbi + `ConfidenceHead`) into ONE replayable
    CUDA graph (`~0.6-1.1 ms` GPU wall time, `< 0.02 ms` CPU launch, ZERO host sync!).
    """

    def __init__(
        self,
        *,
        batch_cap: int,
        k_steps: int,
        device: torch.device,
        has_slora: bool,
        default_adapter_slot: int,
    ) -> None:
        self.batch_cap = int(batch_cap)
        self.k_steps = int(k_steps)
        self.device = device
        self.ring_h = torch.zeros((self.batch_cap, 8, 512), dtype=torch.bfloat16, device=device)
        self.ring_e = torch.zeros((self.batch_cap, 8, 512), dtype=torch.bfloat16, device=device)
        self.ring_blen = torch.ones((self.batch_cap, 8), dtype=torch.long, device=device)
        self.ring_valid_mask = torch.ones((self.batch_cap, 8), dtype=torch.bool, device=device)
        self.bonus_ids = torch.zeros((self.batch_cap,), dtype=torch.long, device=device)
        self.adapter_ids = (
            torch.full((self.batch_cap,), int(default_adapter_slot), dtype=torch.long, device=device)
            if has_slora
            else None
        )
        self.graph = torch.cuda.CUDAGraph()
        self.out_draft_tokens: torch.Tensor | None = None
        self.out_trunc_lens: torch.Tensor | None = None
        self.out_cond_survival: torch.Tensor | None = None

    @torch.inference_mode()
    def capture(self, run_fn: Any) -> "_AFHeaderGraphBucket":
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = run_fn(
                    self.ring_h,
                    self.ring_e,
                    self.ring_blen,
                    self.ring_valid_mask,
                    self.bonus_ids,
                    self.adapter_ids,
                    self.k_steps,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        with torch.cuda.graph(self.graph):
            af_out = run_fn(
                self.ring_h,
                self.ring_e,
                self.ring_blen,
                self.ring_valid_mask,
                self.bonus_ids,
                self.adapter_ids,
                self.k_steps,
            )
            self.out_draft_tokens = af_out.draft_tokens
            self.out_trunc_lens = af_out.truncated_lengths
            self.out_cond_survival = af_out.cond_survival
        return self

    @torch.inference_mode()
    def replay(
        self,
        ring_h: torch.Tensor,
        ring_e: torch.Tensor,
        ring_blen: torch.Tensor,
        ring_valid_mask: torch.Tensor,
        bonus_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = int(ring_h.shape[0])
        self.ring_h[:n].copy_(ring_h)
        self.ring_e[:n].copy_(ring_e)
        self.ring_blen[:n].copy_(ring_blen)
        self.ring_valid_mask[:n].copy_(ring_valid_mask)
        self.bonus_ids[:n].copy_(bonus_ids)
        if n < self.batch_cap:
            self.ring_valid_mask[n:].zero_()
            self.bonus_ids[n:].zero_()
        self.graph.replay()
        assert self.out_draft_tokens is not None
        assert self.out_trunc_lens is not None
        assert self.out_cond_survival is not None
        return (
            self.out_draft_tokens[:n],
            self.out_trunc_lens[:n],
            self.out_cond_survival[:n],
        )


class _FusedB1RingAFGraph:
    """Single-capture `torch.cuda.CUDAGraph` fusing the ENTIRE `B = 1` Tier-2-Only `propose()` step:
    `project_hidden` + `_project_embed` + `get_byte_lens` + `push_direct_slots_gpu` +
    `gather_direct_slots_gpu` + `AFHeader.forward` + GPU diagnostic stat accumulation!

    Eliminates ~45 eager PyTorch kernel launches per step outside `_AFHeaderGraphBucket`,
    cutting `propose()` latency from `~2.34 ms` down to `~0.85-1.1 ms` on RTX 3060.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        k_steps: int,
        device: torch.device,
        has_slora: bool,
        default_adapter_slot: int,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.k_steps = int(k_steps)
        self.device = device
        self.h_gather = torch.zeros((1, 8, self.hidden_size), dtype=torch.bfloat16, device=device)
        self.tok_gather = torch.zeros((1, 8), dtype=torch.long, device=device)
        self.win_tok_gather = torch.zeros((1, 8), dtype=torch.long, device=device)
        self.num_new = torch.ones((1,), dtype=torch.long, device=device)
        self.slots = torch.zeros((1,), dtype=torch.long, device=device)
        self.bonus_ids = torch.zeros((1,), dtype=torch.long, device=device)
        self.adapter_ids = (
            torch.full((1,), int(default_adapter_slot), dtype=torch.long, device=device)
            if has_slora
            else None
        )
        self.graph = torch.cuda.CUDAGraph()
        self.out_draft_tokens: torch.Tensor | None = None
        self.out_cond_survival: torch.Tensor | None = None

    @torch.inference_mode()
    def capture(self, fused_fn: Any) -> "_FusedB1RingAFGraph":
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = fused_fn(
                    self.h_gather,
                    self.tok_gather,
                    self.win_tok_gather,
                    self.num_new,
                    self.slots,
                    self.bonus_ids,
                    self.adapter_ids,
                    self.k_steps,
                    accumulate_stats=False,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        with torch.cuda.graph(self.graph):
            draft_toks, cond_surv = fused_fn(
                self.h_gather,
                self.tok_gather,
                self.win_tok_gather,
                self.num_new,
                self.slots,
                self.bonus_ids,
                self.adapter_ids,
                self.k_steps,
                accumulate_stats=True,
            )
            self.out_draft_tokens = draft_toks
            self.out_cond_survival = cond_surv
        return self

    @torch.inference_mode()
    def replay(
        self,
        h_gather: torch.Tensor,
        tok_gather: torch.Tensor,
        win_tok_gather: torch.Tensor,
        num_new: torch.Tensor,
        slots: torch.Tensor,
        bonus_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.h_gather.copy_(h_gather)
        self.tok_gather.copy_(tok_gather)
        self.win_tok_gather.copy_(win_tok_gather)
        self.num_new.copy_(num_new)
        self.slots.copy_(slots)
        self.bonus_ids.copy_(bonus_ids)
        self.graph.replay()
        assert self.out_draft_tokens is not None and self.out_cond_survival is not None
        return self.out_draft_tokens, self.out_cond_survival


class _AFHeaderGraphPool:
    """Bucketed `torch.cuda.CUDAGraph` pool covering `B in {1, 2, 4, 8, 16}` (zero eager fallback!)."""

    BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16)

    def __init__(self) -> None:
        self._graphs: dict[tuple[int, int, int], _AFHeaderGraphBucket] = {}

    @classmethod
    def bucket_for(cls, batch_size: int) -> int | None:
        n = int(batch_size)
        for cap in cls.BUCKETS:
            if n <= cap:
                return cap
        return None

    def clear(self) -> None:
        self._graphs.clear()

    def get_or_capture(
        self,
        *,
        batch_size: int,
        k_steps: int,
        embed_key: int,
        device: torch.device,
        has_slora: bool,
        default_adapter_slot: int,
        run_fn: Any,
    ) -> tuple[_AFHeaderGraphBucket | None, int | None]:
        b_cap = self.bucket_for(batch_size)
        if b_cap is None:
            return None, None
        key = (b_cap, int(k_steps), int(embed_key))
        g = self._graphs.get(key)
        if g is not None:
            return g, b_cap
        g = _AFHeaderGraphBucket(
            batch_cap=b_cap,
            k_steps=k_steps,
            device=device,
            has_slora=has_slora,
            default_adapter_slot=default_adapter_slot,
        ).capture(run_fn)
        self._graphs[key] = g
        return g, b_cap


class _FusedB1ByteHorizonGraph:
    """Single-capture `torch.cuda.CUDAGraph` fusing the ENTIRE `B = 1` Byte-Horizon step:
    `whitened_ortho project_hidden` + `SlottedByteHorizonRing.push_and_gather_gpu` +
    `ByteHorizonHeader.draft_target_tokens` (`20B` GRU rollout + `GpuBpeAutomaton`) + GPU stats!"""

    def __init__(
        self,
        *,
        hidden_size: int,
        k_steps: int,
        device: torch.device,
        max_push_toks: int = 32,
        max_push_h: int = 8,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.k_steps = int(k_steps)
        self.device = device
        self.h_gather = torch.zeros((1, max_push_h, self.hidden_size), dtype=torch.bfloat16, device=device)
        self.tok_gather = torch.zeros((1, max_push_toks), dtype=torch.long, device=device)
        self.win_tok_gather = torch.zeros((1, max_push_h), dtype=torch.long, device=device)
        self.num_new_toks = torch.ones((1,), dtype=torch.long, device=device)
        self.num_new_h = torch.ones((1,), dtype=torch.long, device=device)
        self.slots = torch.zeros((1,), dtype=torch.long, device=device)
        self.bonus_ids = torch.zeros((1,), dtype=torch.long, device=device)
        self.graph = torch.cuda.CUDAGraph()
        self.out_draft_tokens: torch.Tensor | None = None
        self.out_cond_survival: torch.Tensor | None = None
        self.out_gate_open: torch.Tensor | None = None

    @torch.inference_mode()
    def capture(self, fused_fn: Any) -> "_FusedB1ByteHorizonGraph":
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = fused_fn(
                    self.h_gather,
                    self.tok_gather,
                    self.win_tok_gather,
                    self.num_new_toks,
                    self.num_new_h,
                    self.slots,
                    self.bonus_ids,
                    self.k_steps,
                    accumulate_stats=False,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        with torch.cuda.graph(self.graph):
            draft_toks, cond_surv, gate_open = fused_fn(
                self.h_gather,
                self.tok_gather,
                self.win_tok_gather,
                self.num_new_toks,
                self.num_new_h,
                self.slots,
                self.bonus_ids,
                self.k_steps,
                accumulate_stats=True,
            )
            self.out_draft_tokens = draft_toks
            self.out_cond_survival = cond_surv
            self.out_gate_open = gate_open
        return self

    @torch.inference_mode()
    def replay(
        self,
        h_gather: torch.Tensor,
        tok_gather: torch.Tensor,
        win_tok_gather: torch.Tensor,
        num_new_toks: torch.Tensor,
        num_new_h: torch.Tensor,
        slots: torch.Tensor,
        bonus_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.h_gather.copy_(h_gather)
        self.tok_gather.copy_(tok_gather)
        self.win_tok_gather.copy_(win_tok_gather)
        self.num_new_toks.copy_(num_new_toks)
        self.num_new_h.copy_(num_new_h)
        self.slots.copy_(slots)
        self.bonus_ids.copy_(bonus_ids)
        self.graph.replay()
        assert (
            self.out_draft_tokens is not None
            and self.out_cond_survival is not None
            and self.out_gate_open is not None
        )
        return self.out_draft_tokens, self.out_cond_survival, self.out_gate_open


class _BHHeaderGraphBucket:
    """Bucketed `torch.cuda.CUDAGraph` runner for `ByteHorizonHeader + GpuBpeAutomaton` (`B in {1, 2, 4}`)."""

    def __init__(
        self,
        *,
        batch_cap: int,
        k_steps: int,
        ring_bytes: int,
        device: torch.device,
    ) -> None:
        self.batch_cap = int(batch_cap)
        self.k_steps = int(k_steps)
        self.device = device
        self.ring_b = torch.zeros((self.batch_cap, ring_bytes), dtype=torch.long, device=device)
        self.ring_h = torch.zeros((self.batch_cap, ring_bytes, 512), dtype=torch.bfloat16, device=device)
        self.ring_m = torch.zeros((self.batch_cap, ring_bytes), dtype=torch.bool, device=device)
        self.latest_h = torch.zeros((self.batch_cap, 512), dtype=torch.bfloat16, device=device)
        self.bonus_blen = torch.ones((self.batch_cap,), dtype=torch.long, device=device)
        self.bonus_ids = torch.zeros((self.batch_cap,), dtype=torch.long, device=device)
        self.graph = torch.cuda.CUDAGraph()
        self.out_draft_tokens: torch.Tensor | None = None
        self.out_emit_lens: torch.Tensor | None = None
        self.out_cond_survival: torch.Tensor | None = None
        self.out_gate_open: torch.Tensor | None = None

    @torch.inference_mode()
    def capture(self, run_fn: Any) -> "_BHHeaderGraphBucket":
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = run_fn(
                    self.ring_b,
                    self.ring_h,
                    self.ring_m,
                    self.latest_h,
                    self.bonus_blen,
                    self.bonus_ids,
                    self.k_steps,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph):
            draft_toks, emit_lens, cond_surv, gate_open = run_fn(
                self.ring_b,
                self.ring_h,
                self.ring_m,
                self.latest_h,
                self.bonus_blen,
                self.bonus_ids,
                self.k_steps,
            )
            self.out_draft_tokens = draft_toks
            self.out_emit_lens = emit_lens
            self.out_cond_survival = cond_surv
            self.out_gate_open = gate_open
        return self

    @torch.inference_mode()
    def replay(
        self,
        ring_b: torch.Tensor,
        ring_h: torch.Tensor,
        ring_m: torch.Tensor,
        latest_h: torch.Tensor,
        bonus_blen: torch.Tensor,
        bonus_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = int(ring_b.shape[0])
        self.ring_b[:n].copy_(ring_b)
        self.ring_h[:n].copy_(ring_h)
        self.ring_m[:n].copy_(ring_m)
        self.latest_h[:n].copy_(latest_h)
        self.bonus_blen[:n].copy_(bonus_blen)
        self.bonus_ids[:n].copy_(bonus_ids)
        if n < self.batch_cap:
            self.ring_m[n:].zero_()
            self.bonus_ids[n:].zero_()
        self.graph.replay()
        assert (
            self.out_draft_tokens is not None
            and self.out_emit_lens is not None
            and self.out_cond_survival is not None
            and self.out_gate_open is not None
        )
        return (
            self.out_draft_tokens[:n],
            self.out_emit_lens[:n],
            self.out_cond_survival[:n],
            self.out_gate_open[:n],
        )


def composite_tenant_lora_key(tenant_id: int, lora_int_id: int = 0) -> int:
    """Composite 64-bit Tier-1 `TenantSuffixEngine` key isolating `(tenant_id, lora_int_id)`.

    Returns `tenant_id` unchanged when `lora_int_id <= 0` (100% backward compatible with
    non-LoRA serving), and packs `(tenant_id, lora_int_id)` into distinct 64-bit buckets
    whenever a LoRA adapter is active so Adapter A never leaks drafts into Adapter B."""
    t_id = max(0, int(tenant_id))
    l_id = max(0, int(lora_int_id))
    if l_id == 0:
        return t_id
    return ((t_id & 0xFFFFFFFF) << 32) | (l_id & 0xFFFFFFFF)


def penalty_safe_pad_token_ids(
    draft_toks: torch.Tensor,
    valid_lens: torch.Tensor,
    *,
    vocab_lim: int,
) -> torch.Tensor:
    """Pad short `1..K-1` draft rows with distinct valid IDs `(last_tok + 1 + offset) % V`
    instead of repeating `last_tok`, preventing intra-step `repetition_penalty` / `frequency_penalty`
    bias across verify slots `1..K-1` while preserving uniform `q = 1 + K` CUDA graphs."""
    B, K = draft_toks.shape
    if K <= 1:
        return draft_toks
    mod_v = max(2, int(vocab_lim))
    k_ar = torch.arange(K, device=draft_toks.device, dtype=torch.long).unsqueeze(0)
    vlen = valid_lens.to(device=draft_toks.device, dtype=torch.long).clamp(0, K)
    last_idx = (vlen - 1).clamp(0, K - 1).unsqueeze(1)
    anchor_tok = draft_toks.gather(1, last_idx).to(torch.long)
    pad_offset = (k_ar - vlen.unsqueeze(1) + 1).clamp(min=1)
    distinct_pad = ((anchor_tok + pad_offset) % mod_v).to(draft_toks.dtype)
    return torch.where(k_ar < vlen.unsqueeze(1), draft_toks, distinct_pad)


class Tier2ProbeCooldownTracker:
    """Zero-sync CPU per-slot EWMA probe cooldown for uncompressible low-tau sequences.

    Handles both synchronous (`lag=1`) and vLLM V1 optimistic `async_scheduling` (`lag=2`,
    PR #40654 where `num_computed_tokens_np` advances optimistically by `+q_t` before
    rejection settles on step `t+2`) using a 2-slot `(C, q, was_t2)` FIFO per `req_idx`:
      - Sync  (`lag=1`): a_t = (C_{t+1} - C_t) - 1
      - Async (`lag=2`): a_t = (C_{t+2} - C_t) - q_{t+1} - 1

    Updates EWMA strictly on steps where Tier-2 actually ran (either verified `K > 0` via
    CPU token delta or post-drafter `binary_gate` closed `K = 0` -> exact 0 acceptances),
    never decaying on `3-of-4` skips or crediting Tier-1 suffix hits, snapping back to
    `1-in-1` on the first accepted token, and resetting completely on `req_id` slot reuse."""

    def __init__(
        self,
        *,
        async_scheduling: bool = False,
        ewma_alpha: float = 0.25,
        ewma_threshold: float = 0.12,
        warmup_steps: int = 8,
        cooldown_skips: int = 3,
    ) -> None:
        self.async_scheduling = bool(async_scheduling)
        self.ewma_alpha = float(ewma_alpha)
        self.ewma_threshold = float(ewma_threshold)
        self.warmup_steps = int(warmup_steps)
        self.cooldown_skips = int(cooldown_skips)
        self._slot_req_id: dict[int, str] = {}
        self._ewma: dict[int, float] = {}
        self._steps: dict[int, int] = {}
        self._skip_rem: dict[int, int] = {}
        self._fifo: dict[int, deque[tuple[int, int, bool]]] = {}
        self.stale_ring_slots: set[int] = set()

    def reset_slot(self, req_idx: int, req_id: str | None = None) -> None:
        idx = int(req_idx)
        self._ewma.pop(idx, None)
        self._steps.pop(idx, None)
        self._skip_rem.pop(idx, None)
        self._fifo.pop(idx, None)
        self.stale_ring_slots.discard(idx)
        if req_id is None:
            self._slot_req_id.pop(idx, None)
        else:
            self._slot_req_id[idx] = str(req_id)

    def reset_all(self) -> None:
        self._slot_req_id.clear()
        self._ewma.clear()
        self._steps.clear()
        self._skip_rem.clear()
        self._fifo.clear()
        self.stale_ring_slots.clear()

    def _apply_tier2_outcome(self, idx: int, accepted: int) -> None:
        ew = self._ewma.get(idx, 0.5)
        st = self._steps.get(idx, 0) + 1
        ew = (1.0 - self.ewma_alpha) * ew + self.ewma_alpha * float(accepted)
        if accepted >= 1:
            # Snap immediately back to 1-in-1 probing on the very first accepted token!
            self._skip_rem[idx] = 0
            ew = max(ew, 0.5)
        elif st >= self.warmup_steps and ew < self.ewma_threshold:
            self._skip_rem[idx] = max(self._skip_rem.get(idx, 0), self.cooldown_skips)
        self._ewma[idx] = ew
        self._steps[idx] = st

    def observe_step(
        self,
        req_idx: int,
        req_id: str | None,
        cur_comp_toks: int,
        *,
        actual_q_verified: int | None = None,
    ) -> int | None:
        """Observe CPU `num_computed_tokens_np[req_idx]` at step entry; returns settled `a_t` if any.

        When `actual_q_verified` (post-trim `num_draft_tokens_per_req[b] + 1` from `InputBatch`)
        is provided, overwrites the most recently submitted FIFO entry's `q_t` so upstream
        `trim_spec_tokens()` (structured outputs / dynamic scheduler trims) never desyncs the
        async `a_t = (C_{t+2} - C_t) - q_{t+1} - 1` accounting."""
        idx = int(req_idx)
        if req_id is not None:
            rid_s = str(req_id)
            if self._slot_req_id.get(idx) != rid_s:
                self.reset_slot(idx, rid_s)
        fifo = self._fifo.get(idx)
        if not fifo:
            return None
        if actual_q_verified is not None and len(fifo) >= 1:
            c_last, _q_last, w_last = fifo[-1]
            fifo[-1] = (c_last, max(1, int(actual_q_verified)), w_last)
        needed = 2 if self.async_scheduling else 1
        if len(fifo) < needed:
            return None
        c_t, q_t, was_t2 = fifo.popleft()
        if not was_t2 or c_t <= 0 or q_t <= 1:
            return None
        if self.async_scheduling:
            _c_next, q_next, _w_next = fifo[0]
            a_t = (int(cur_comp_toks) - c_t) - q_next - 1
        else:
            a_t = (int(cur_comp_toks) - c_t) - 1
        if 0 <= a_t <= (q_t - 1):
            self._apply_tier2_outcome(idx, a_t)
            return a_t
        return None

    def is_in_cooldown(self, req_idx: int) -> bool:
        return self._skip_rem.get(int(req_idx), 0) > 0

    def consume_skip(self, req_idx: int) -> None:
        idx = int(req_idx)
        rem = self._skip_rem.get(idx, 0)
        if rem > 0:
            self._skip_rem[idx] = rem - 1
        self.stale_ring_slots.add(idx)

    def mark_ring_stale(self, req_idx: int) -> None:
        self.stale_ring_slots.add(int(req_idx))

    def record_step_action(
        self,
        req_idx: int,
        cur_comp_toks: int,
        *,
        q_submitted: int,
        tier2_opened: bool,
        tier2_gate_closed: bool = False,
    ) -> None:
        idx = int(req_idx)
        if tier2_gate_closed:
            # Post-drafter binary gate closed (K=0): exact 0 verified gain known immediately.
            self._apply_tier2_outcome(idx, 0)
        fifo = self._fifo.setdefault(idx, deque())
        fifo.append((int(cur_comp_toks), max(1, int(q_submitted)), bool(tier2_opened)))
        max_len = 3 if self.async_scheduling else 2
        while len(fifo) > max_len:
            fifo.popleft()


def _make_base_speculator_subclass() -> type:
    """Create a concrete `BaseSpeculator` subclass implementing all ABC methods & slot hooks."""
    try:
        from vllm.v1.worker.gpu.spec_decode.speculator import (  # type: ignore[import-not-found]
            BaseSpeculator,
        )
    except Exception:
        BaseSpeculator = object  # type: ignore[assignment]

    class _UniSpecVllmPluginSpeculator(BaseSpeculator):  # type: ignore[misc,valid-type]
        """Out-of-tree vLLM V1 BaseSpeculator combining:
          - Tier-1 Rust `TenantSuffixEngine` (tenant-isolated active + global suffix tree)
          - Tier-2 `AF-Header` (`37.5 MB`) + live GPU `target_model.embed_tokens.weight` (`0 B`
            extra VRAM, exact `Pi_emb`) + zero-sync `SlottedAnchorHistoryRing` + `B=1` CUDA Graph
          - Worker-side pre-`parse_output` `ShmVerifyRing` hook capturing BOTH accepted & rejected
            draft positions with user `SamplingParams(logprobs=None)`.
          - Strict `draft_logits = None` for unbiased lossless `T > 0` rejection sampling.
        """

        speculator_name = "UniSpecAFHeader"
        num_query_per_req: int = 1
        supports_mm_inputs: bool = False
        draft_logits: Any = None

        def __init__(
            self,
            vllm_config: Any,
            device: Any,
            req_states: Any = None,
            *,
            max_num_seqs: int | None = None,
        ) -> None:
            self.vllm_config = vllm_config
            self.device = torch.device(device)
            self._cuda_dev_index: int | None = (
                (self.device.index if self.device.index is not None else torch.cuda.current_device())
                if (self.device.type == "cuda" and torch.cuda.is_available())
                else None
            )
            self.req_states = req_states
            self.target_model = None
            self.target_embed_module: Any = None
            self.target_embed_w: torch.Tensor | None = None
            self.target_embed_scale: float = 1.0
            self.mount_key: str = ""
            self._mount_source: str = "pending"
            self._lm_head_probed_via_identity: bool = False
            self.cudagraph_mode = None
            self.draft_logits = None

            spec_cfg = getattr(vllm_config, "speculative_config", None) if vllm_config is not None else None
            sched_cfg = getattr(vllm_config, "scheduler_config", None) if vllm_config is not None else None
            opts: dict[str, Any] = dict(getattr(spec_cfg, "speculator_options", None) or {})

            env_v2 = os.environ.get("UNISPEC_RUNTIME_V2", "").strip().lower()
            v2_default = False if env_v2 in ("0", "false", "no") else True
            self.use_runtime_v2: bool = bool(opts.get("runtime_v2", v2_default))
            self.runtime_v2_ckpt: str | None = (
                opts.get("pretrained_ckpt")
                or os.environ.get("UNISPEC_MODEL_PATH")
                or os.environ.get("UNISPEC_V2_CKPT")
                or None
            )
            self.runtime_v2_adapter: str | None = opts.get("adapter_path") or os.environ.get("UNISPEC_V2_ADAPTER") or None
            self.runtime_v2_adapter_cache_dir: str | None = (
                opts.get("adapter_cache_dir") or os.environ.get("UNISPEC_ADAPTER_CACHE_DIR") or None
            )
            _scale_preset = str(
                opts.get("scale_preset", os.environ.get("UNISPEC_V2_SCALE_PRESET", "")) or ""
            ).strip().lower()
            _is_ent = _scale_preset == "enterprise"
            _raw_prof_opt = opts.get("profile")
            _profile_name = str(
                (_raw_prof_opt if _raw_prof_opt else os.environ.get("UNISPEC_PROFILE", "default")) or "default"
            ).strip().lower()
            _is_agent_par = _profile_name == "agent-parallel"
            self.runtime_v2_profile: str = _profile_name

            def _opt_bool(key: str, env_key: str, default: bool) -> bool:
                if key in opts and opts[key] is not None:
                    return bool(opts[key])
                ev = os.environ.get(env_key, "").strip().lower()
                if ev in ("1", "true", "yes"):
                    return True
                if ev in ("0", "false", "no"):
                    return False
                return bool(default)

            def _opt_int_tuple(key: str, env_key: str) -> tuple[int, ...] | None:
                raw = opts.get(key, os.environ.get(env_key, None))
                if raw is None or raw == "":
                    return None
                if isinstance(raw, str):
                    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
                else:
                    vals = [int(x) for x in raw]
                return tuple(vals) if vals else None

            self.runtime_v2_scale_preset: str = _scale_preset or "local"
            self.runtime_v2_enable_knapsack: bool = _opt_bool("enable_knapsack", "UNISPEC_V2_KNAPSACK", _is_agent_par)
            self.runtime_v2_m_budget: int = int(
                opts.get("m_budget", os.environ.get("UNISPEC_V2_M_BUDGET", 1024 if _is_ent else 256))
            )
            self.runtime_v2_min_marginal_gain: float = float(
                opts.get("knapsack_min_marginal_gain", os.environ.get("UNISPEC_V2_MIN_MARGINAL_GAIN", 0.25))
            )
            self.runtime_v2_moe_spare_ratio: float = float(
                opts.get("moe_spare_ratio", os.environ.get("UNISPEC_V2_MOE_SPARE_RATIO", 0.55))
            )
            self.runtime_v2_max_draft_batch: int = int(
                opts.get("max_draft_batch", os.environ.get("UNISPEC_V2_MAX_DRAFT_BATCH", 512 if _is_ent else 128))
            )
            _raw_max_slots = opts.get("max_slots", os.environ.get("UNISPEC_V2_MAX_SLOTS", None))
            self.runtime_v2_max_slots: int | None = int(_raw_max_slots) if _raw_max_slots not in (None, "") else (1024 if _is_ent else None)
            self.runtime_v2_graph_buckets: tuple[int, ...] | None = _opt_int_tuple("graph_buckets", "UNISPEC_V2_GRAPH_BUCKETS")
            self.runtime_v2_history_window: int = int(
                opts.get("history_window", os.environ.get("UNISPEC_V2_HISTORY_WINDOW", 4096))
            )
            self.runtime_v2_prompt_s2_warmup_tokens: int = int(
                opts.get("prompt_s2_warmup_tokens", os.environ.get("UNISPEC_V2_PROMPT_S2_WARMUP", 512 if _is_agent_par else 128))
            )
            self.runtime_v2_enable_tier1: bool = _opt_bool("enable_tier1", "UNISPEC_V2_ENABLE_TIER1", True)
            self.runtime_v2_tier1_max_ngram: int = int(
                opts.get("tier1_max_ngram", os.environ.get("UNISPEC_V2_TIER1_MAX_NGRAM", 8))
            )
            self.runtime_v2_use_native_cuda_batch: bool = _opt_bool("use_native_cuda_batch", "UNISPEC_V2_NATIVE_CUDA_BATCH", True)
            self.runtime_v2_enable_cuda_graphs: bool = _opt_bool("enable_cuda_graphs", "UNISPEC_V2_ENABLE_CUDA_GRAPHS", True)
            self.runtime_v2_eager_capture_on_mount: bool = _opt_bool("eager_capture_on_mount", "UNISPEC_V2_EAGER_CAPTURE", True)
            self.runtime_v2_enable_online_training: bool = _opt_bool("enable_online_training", "UNISPEC_V2_ONLINE_TRAINING", True)
            self.runtime_v2_alpha_min: float = float(
                opts.get("alpha_min", os.environ.get("UNISPEC_V2_ALPHA_MIN", 0.0))
            )
            self.runtime_v2_probe_interval: int = int(
                opts.get("probe_interval", os.environ.get("UNISPEC_V2_PROBE_INTERVAL", 32))
            )
            self.runtime_v2_probe_k: int = int(
                opts.get("probe_k", os.environ.get("UNISPEC_V2_PROBE_K", 2))
            )
            _all_upg = _opt_bool("all_upgrades", "UNISPEC_V2_ALL_UPGRADES", False)
            # P1 Core1DS2-Next + Zero-Regression Parallel-Agent Guard flags
            self.runtime_v2_enable_prefill_ridge_warmstart: bool = _opt_bool(
                "enable_prefill_ridge_warmstart", "UNISPEC_V2_PREFILL_RIDGE", True
            )
            self.runtime_v2_enable_parallel_readout: bool = _opt_bool(
                "enable_parallel_readout", "UNISPEC_V2_PARALLEL_READOUT", _is_agent_par
            )
            self.runtime_v2_enable_two_scale_ctx: bool = _opt_bool(
                "enable_two_scale_ctx", "UNISPEC_V2_TWO_SCALE_CTX", True
            )
            self.runtime_v2_far_ctx_window: int = int(
                opts.get("far_ctx_window", os.environ.get("UNISPEC_V2_FAR_CTX_WINDOW", 64))
            )
            self.runtime_v2_enable_dash_carry: bool = _opt_bool(
                "enable_dash_carry", "UNISPEC_V2_DASH_CARRY", True
            )
            self.runtime_v2_hot_vocab_size: int = int(
                opts.get("hot_vocab_size", os.environ.get("UNISPEC_V2_HOT_VOCAB_SIZE", 2048 if _is_agent_par else 0))
            )
            self.runtime_v2_enable_dspruce_shortlist: bool = _opt_bool(
                "enable_dspruce_shortlist",
                "UNISPEC_V2_DSPRUCE",
                bool(_is_agent_par or self.runtime_v2_hot_vocab_size > 0),
            )
            self.runtime_v2_enable_draft_bridge_chain: bool = _opt_bool(
                "enable_draft_bridge_chain", "UNISPEC_V2_DRAFT_BRIDGE", _is_agent_par
            )
            self.runtime_v2_enable_speculate_or_learn: bool = _opt_bool(
                "enable_speculate_or_learn", "UNISPEC_V2_SPECULATE_OR_LEARN", True
            )
            self.runtime_v2_enforce_sm_speculate_gate: bool = _opt_bool(
                "enforce_sm_speculate_gate", "UNISPEC_V2_ENFORCE_SM_SPEC_GATE", _is_agent_par
            )
            self.runtime_v2_tenant_isolation_mode: str = str(
                opts.get(
                    "tenant_isolation_mode",
                    os.environ.get("UNISPEC_V2_TENANT_ISOLATION", "per_tenant" if _is_agent_par else "request_local"),
                )
                or "request_local"
            ).strip().lower()
            self.runtime_v2_trusted_team_mode: bool = _opt_bool(
                "trusted_team_mode", "UNISPEC_TRUSTED_TEAM_MODE", False
            )
            self.runtime_v2_max_lora_adapters: int = max(
                1,
                int(opts.get("max_lora_adapters", os.environ.get("UNISPEC_MAX_LORA_ADAPTERS", 16))),
            )
            self._target_embedding_safety: dict[str, Any] = {}
            self._target_embed_cudagraph_safe: bool = False
            self.runtime_v2_enable_parallel_agent_guard: bool = _opt_bool(
                "enable_parallel_agent_guard", "UNISPEC_V2_PARALLEL_GUARD", _is_agent_par
            )
            self.runtime_v2_fast_bypass_min_speedup: float = float(
                opts.get("fast_bypass_min_speedup", os.environ.get("UNISPEC_V2_FAST_BYPASS_MIN_SPEEDUP", 1.02))
            )
            self.runtime_v2_fast_bypass_probe_interval: int = int(
                opts.get("fast_bypass_probe_interval", os.environ.get("UNISPEC_V2_FAST_BYPASS_PROBE_INTERVAL", 32))
            )
            self.runtime_v2_fast_bypass_max_batch: int = int(
                opts.get("fast_bypass_max_batch", os.environ.get("UNISPEC_V2_FAST_BYPASS_MAX_BATCH", 32))
            )
            self.runtime_v2_fast_bypass_long_ctx_threshold: int = int(
                opts.get("fast_bypass_long_ctx_threshold", os.environ.get("UNISPEC_V2_FAST_BYPASS_LONG_CTX", 131072))
            )
            self.runtime_v2_num_taps: int = max(
                1,
                int(opts.get("num_taps", os.environ.get("UNISPEC_V2_NUM_TAPS", 4 if _all_upg else 1))),
            )
            self.runtime_v2_tap_layer_ids: tuple[int, ...] | None = _opt_int_tuple("tap_layer_ids", "UNISPEC_V2_TAP_LAYER_IDS")
            self.runtime_v2_tap_minimum_gap: int = int(
                opts.get("tap_minimum_gap", os.environ.get("UNISPEC_V2_TAP_MIN_GAP", 1))
            )
            self.runtime_v2_tap_bias: str = str(
                opts.get("tap_bias", os.environ.get("UNISPEC_V2_TAP_BIAS", "uniform")) or "uniform"
            ).strip().lower()
            self.runtime_v2_enable_lattice_reranker: bool = _opt_bool(
                "enable_lattice_reranker", "UNISPEC_V2_LATTICE_RERANKER", False
            )
            self.runtime_v2_lattice_candidate_topk: int = int(
                opts.get("lattice_candidate_topk", os.environ.get("UNISPEC_V2_LATTICE_TOPK", 4))
            )
            _raw_tap_max = opts.get("tap_max_tokens", os.environ.get("UNISPEC_V2_TAP_MAX_TOKENS", None))
            self.runtime_v2_tap_max_tokens: int | None = int(_raw_tap_max) if _raw_tap_max not in (None, "") else None
            _raw_ctx_w = opts.get(
                "ctx_window",
                os.environ.get("UNISPEC_V2_CTX_WINDOW", 128 if _all_upg else (64 if _is_agent_par else None)),
            )
            self.runtime_v2_ctx_window: int | None = int(_raw_ctx_w) if _raw_ctx_w not in (None, "", "none") else None
            self.runtime_v2_dynamic_burst: bool = _opt_bool(
                "dynamic_burst",
                "UNISPEC_V2_DYNAMIC_BURST",
                bool(opts.get("enable_dynamic_copy_ramp", _all_upg)),
            )
            self.runtime_v2_k_neural: int | None = (
                int(opts["k_neural"])
                if opts.get("k_neural") is not None
                else (int(os.environ["UNISPEC_V2_K_NEURAL"]) if os.environ.get("UNISPEC_V2_K_NEURAL") else None)
            )
            self.runtime_v2_lookup_steps: tuple[int, ...] | None = _opt_int_tuple("lookup_steps", "UNISPEC_V2_LOOKUP_STEPS")
            self.runtime_v2_copy_lookup_max: int = int(
                opts.get("copy_lookup_max", os.environ.get("UNISPEC_V2_COPY_LOOKUP_MAX", 112))
            )
            self.runtime_v2_copy_lookup_min_match: int = int(
                opts.get("copy_lookup_min_match", os.environ.get("UNISPEC_V2_COPY_LOOKUP_MIN_MATCH", 3))
            )
            self.runtime_v2_copy_lookup_strong_match: int = int(
                opts.get("copy_lookup_strong_match", os.environ.get("UNISPEC_V2_COPY_LOOKUP_STRONG_MATCH", 12))
            )
            self.runtime_v2_copy_lookup_strong_level: int = int(
                opts.get("copy_lookup_strong_level", os.environ.get("UNISPEC_V2_COPY_LOOKUP_STRONG_LEVEL", 3))
            )
            self.runtime_v2_copy_lookup_ramp: int = int(
                opts.get("copy_lookup_ramp", os.environ.get("UNISPEC_V2_COPY_LOOKUP_RAMP", 2))
            )
            self.runtime_v2_copy_lookup_max_match: int = int(
                opts.get("copy_lookup_max_match", os.environ.get("UNISPEC_V2_COPY_LOOKUP_MAX_MATCH", 32))
            )
            _raw_lazy = opts.get("enable_lazy_neural_flush", os.environ.get("UNISPEC_V2_LAZY_FLUSH", None))
            if isinstance(_raw_lazy, str):
                _rl = _raw_lazy.strip().lower()
                self.runtime_v2_lazy_flush: bool | None = True if _rl in ("1", "true", "yes") else (False if _rl in ("0", "false", "no") else None)
            else:
                self.runtime_v2_lazy_flush = bool(_raw_lazy) if _raw_lazy is not None else None
            self.runtime_v2_verify_cost_k: bool = _opt_bool(
                "enable_verify_cost_k", "UNISPEC_V2_VERIFY_COST_K", bool(_all_upg or _is_agent_par)
            )
            _raw_vc_max_t = opts.get("verify_cost_max_t", os.environ.get("UNISPEC_V2_VERIFY_COST_MAX_T", None))
            self.runtime_v2_verify_cost_max_t: int | None = int(_raw_vc_max_t) if _raw_vc_max_t not in (None, "") else None
            self.runtime_v2_draft_cost_ms: float = float(
                opts.get("draft_cost_ms", os.environ.get("UNISPEC_V2_DRAFT_COST_MS", 0.45))
            )
            self.runtime_v2_verify_conf_pow: float = float(
                opts.get("verify_conf_pow", os.environ.get("UNISPEC_V2_VERIFY_CONF_POW", 1.60))
            )
            self.runtime_v2_enable_roofline_guard: bool = _opt_bool(
                "enable_roofline_guard", "UNISPEC_V2_ROOFLINE_GUARD", bool(_all_upg or _is_agent_par)
            )
            self.runtime_v2_roofline_margin: float = float(
                opts.get("roofline_margin", os.environ.get("UNISPEC_V2_ROOFLINE_MARGIN", 1.02 if _is_agent_par else 1.03))
            )
            self.runtime_v2_roofline_min_samples: int = int(
                opts.get("roofline_min_samples", os.environ.get("UNISPEC_V2_ROOFLINE_MIN_SAMPLES", 8))
            )
            self.runtime_v2_roofline_probe_interval: int = int(
                opts.get("roofline_probe_interval", os.environ.get("UNISPEC_V2_ROOFLINE_PROBE_INTERVAL", 32))
            )
            self.runtime_v2_roofline_min_ema_count: int = int(
                opts.get("roofline_min_ema_count", os.environ.get("UNISPEC_V2_ROOFLINE_MIN_EMA", 64))
            )
            self.runtime_v2_roofline_buckets: tuple[int, ...] | None = _opt_int_tuple("roofline_buckets", "UNISPEC_V2_ROOFLINE_BUCKETS")
            self.runtime_v2_shadow_observe_every_n: int = int(
                opts.get("shadow_observe_every_n", os.environ.get("UNISPEC_V2_SHADOW_OBSERVE_EVERY_N", 0 if _is_ent else 8))
            )
            self.runtime_v2_shadow_observe_rows: int = int(
                opts.get("shadow_observe_rows", os.environ.get("UNISPEC_V2_SHADOW_OBSERVE_ROWS", 4))
            )
            self.runtime_v2_all_accepted_hidden: bool = _opt_bool("all_accepted_hidden", "UNISPEC_V2_ALL_ACCEPTED_HIDDEN", True)
            # Replay / AsyncAdapterTrainer options
            self.runtime_v2_replay_opts: dict[str, Any] = {
                "train_only_on_finish": _opt_bool("train_only_on_finish", "UNISPEC_V2_TRAIN_ONLY_ON_FINISH", False),
                "lr": float(opts.get("replay_lr", os.environ.get("UNISPEC_V2_REPLAY_LR", 1e-3))),
                "batch_size": int(opts.get("replay_batch_size", os.environ.get("UNISPEC_V2_REPLAY_BATCH_SIZE", 64))),
                "fifo_cap": int(opts.get("replay_fifo_cap", os.environ.get("UNISPEC_V2_REPLAY_FIFO_CAP", 8192 if _is_ent else 4096))),
                "reservoir_cap": int(opts.get("replay_reservoir_cap", os.environ.get("UNISPEC_V2_REPLAY_RESERVOIR_CAP", 4096 if _is_ent else 2048))),
                "train_every_ingests": int(opts.get("train_every_ingests", os.environ.get("UNISPEC_V2_TRAIN_EVERY_INGESTS", 8))),
                "train_steps_per_job": int(opts.get("train_steps_per_job", os.environ.get("UNISPEC_V2_TRAIN_STEPS_PER_JOB", 16))),
                "enable_gear2_w2_lora": _opt_bool("enable_gear2_w2_lora", "UNISPEC_V2_GEAR2_LORA", True),
                "max_train_batch": int(
                    opts.get(
                        "max_train_batch",
                        os.environ.get("UNISPEC_V2_MAX_TRAIN_BATCH", 64 if _is_ent else (16 if _is_agent_par else 0)),
                    )
                ),
                "buf_h_mode": str(
                    opts.get("buf_h_mode", os.environ.get("UNISPEC_V2_BUF_H_MODE", "bf16")) or "bf16"
                ).strip().lower(),
                "ctx_replay_cap": (
                    int(opts["ctx_replay_cap"])
                    if opts.get("ctx_replay_cap") is not None
                    else (int(os.environ["UNISPEC_V2_CTX_REPLAY_CAP"]) if os.environ.get("UNISPEC_V2_CTX_REPLAY_CAP") else None)
                ),
                "min_decode_steps_between_trains": int(
                    opts.get("min_decode_steps_between_trains", os.environ.get("UNISPEC_V2_MIN_DECODE_STEPS_BETWEEN_TRAINS", 8))
                ),
                "train_every_n_steps": int(
                    opts.get("train_every_n_steps", os.environ.get("UNISPEC_TRAIN_EVERY_N", 0))
                ),
                "high_batch_throttle_threshold": int(
                    opts.get("high_batch_throttle_threshold", os.environ.get("UNISPEC_V2_HIGH_BATCH_THROTTLE", 32))
                ),
                "per_position_loss_weight": str(
                    opts.get("per_position_loss_weight", os.environ.get("UNISPEC_V2_POS_LOSS_WEIGHT", "uniform")) or "uniform"
                ).strip().lower(),
                "dpace_alpha": float(
                    opts.get("dpace_alpha", os.environ.get("UNISPEC_V2_DPACE_ALPHA", 0.5))
                ),
                "loss_gamma": float(
                    opts.get("loss_gamma", os.environ.get("UNISPEC_V2_LOSS_GAMMA", 4.0))
                ),
                "loss_normalization": str(
                    opts.get("loss_normalization", os.environ.get("UNISPEC_V2_LOSS_NORM", "valid_token_count")) or "valid_token_count"
                ).strip().lower(),
                "selector_miss_policy": str(
                    opts.get("selector_miss_policy", os.environ.get("UNISPEC_V2_SELECTOR_MISS_POLICY", "strict")) or "strict"
                ).strip().lower(),
                "optimizer": str(
                    opts.get("optimizer", os.environ.get("UNISPEC_V2_OPTIMIZER", "adamw")) or "adamw"
                ).strip().lower(),
                "quantized_verifier_mode": _opt_bool(
                    "quantized_verifier_mode", "UNISPEC_V2_QUANTIZED_VERIFIER", False
                ),
                "anneal_start_step": int(
                    opts.get("anneal_start_step", os.environ.get("UNISPEC_V2_ANNEAL_START_STEP", 0))
                ),
                "anneal_lr_factor": float(
                    opts.get("anneal_lr_factor", os.environ.get("UNISPEC_V2_ANNEAL_LR_FACTOR", 0.1))
                ),
                "max_lora_adapters": int(self.runtime_v2_max_lora_adapters),
            }
            self._v2_multi_tap: Any = None
            self._v2_last_step_ts: float | None = None
            self._v2_prev_step_b: int = 0
            self._v2_prev_step_k: int = 0
            self._v2_prev_step_prefill: bool = False
            self._v2_prev_step_tokens: int = 0
            self._v2_stats_path: str | None = opts.get("v2_stats_json") or os.environ.get("UNISPEC_V2_STATS_JSON") or None
            self._v2_shim: Any = None

            self.enable_adaptive_verification: bool = bool(
                getattr(spec_cfg, "enable_adaptive_verification", False)
            )
            self.num_speculative_steps: int = int(
                getattr(spec_cfg, "num_speculative_tokens", None) or opts.get("num_speculative_tokens", 4)
            )
            self.max_num_reqs: int = int(
                max_num_seqs
                or getattr(sched_cfg, "max_num_seqs", None)
                or (getattr(req_states, "max_num_reqs", None) if req_states is not None else None)
                or 256
            )

            self.requested_arch: str = str(
                opts.get("arch") or os.environ.get("UNISPEC_ARCH", "byte_horizon_v2")
            ).strip().lower()
            _repo_root = Path(__file__).resolve().parents[2]
            _zero_llm_ckpt = _repo_root / "benchmarks" / "artifacts" / "v2_prod" / "checkpoints" / "byte_horizon_v2_zero_llm.safetensors"
            _legacy_v2_ckpt = _repo_root / "benchmarks" / "artifacts" / "v2_prod" / "stage1_5b_work" / "checkpoints" / "byte_horizon_v2.safetensors"
            default_ckpt = str(
                _repo_root / "benchmarks" / "artifacts" / "lofo_sweep" / "C4_v2_intersection_swe500.safetensors"
                if self.requested_arch == "af_v1"
                else (_zero_llm_ckpt if _zero_llm_ckpt.exists() else _legacy_v2_ckpt)
            )
            self.header_ckpt: str = str(
                opts.get("header_ckpt")
                or os.environ.get("UNISPEC_HEADER_CKPT", default_ckpt)
            )
            self.anchor_frame_dir_explicit: bool = bool(
                opts.get("anchor_frame_dir") or os.environ.get("UNISPEC_ANCHOR_FRAME_DIR")
            )
            default_frame = str(
                _repo_root / "benchmarks" / "artifacts" / "af_header" / "anchor_frame_intersection"
                if self.requested_arch == "af_v1"
                else _repo_root / "benchmarks" / "artifacts" / "v2_prod" / "stage1_5b_work" / "prefix_cone_pmi"
            )
            self.anchor_frame_dir: str = str(
                opts.get("anchor_frame_dir")
                or os.environ.get("UNISPEC_ANCHOR_FRAME_DIR", default_frame)
            )
            self.slora_path: str | None = opts.get("slora_path") or os.environ.get("UNISPEC_SLORA_PATH")
            self.quant_mode: str = str(opts.get("quant_mode") or os.environ.get("UNISPEC_QUANT_MODE", "int8"))
            self.enable_tier1: bool = bool(
                opts.get("enable_tier1", os.environ.get("UNISPEC_ENABLE_TIER1", "1") != "0")
            )
            self.enable_tier2: bool = bool(
                opts.get("enable_tier2", os.environ.get("UNISPEC_ENABLE_TIER2", "1") != "0")
            )
            # Default False: BatchRooflineScheduler already enforces K=4 strictly inside the
            # HBM-bandwidth-bound regime (B<=2 on 12-16 GB, B<=8 on 24-80 GB) where q=5 verify
            # costs <1% above q=1, so closing a post-drafter gate at gain<0.22 throws away
            # +8%..+16% free acceptances and adds a gate_open.cpu() D2H sync. Opt-in via
            # speculator_options["enable_binary_gate"]=True or UNISPEC_BINARY_GATE=1.
            self.enable_binary_gate: bool = bool(
                opts.get("enable_binary_gate", os.environ.get("UNISPEC_BINARY_GATE", "0") == "1")
            )
            self.binary_gate_break_even_gain: float = float(
                opts.get("binary_gate_break_even_gain", os.environ.get("UNISPEC_BINARY_GATE_GAIN", "0.22"))
            )
            raw_bw = opts.get("beam_width", os.environ.get("UNISPEC_BEAM_WIDTH", "auto"))
            self.bh_beam_width_mode: str = str(raw_bw).strip().lower()
            target_ar_hint = opts.get("target_ar_ms") or os.environ.get("UNISPEC_TARGET_AR_MS")
            if self.bh_beam_width_mode == "auto":
                self._resolved_beam_width: int = (
                    HardwareCostTable.recommend_beam_width(float(target_ar_hint))
                    if target_ar_hint is not None
                    else 1
                )
            else:
                self._resolved_beam_width = max(1, int(self.bh_beam_width_mode))
            self._auto_beam_calibrated: bool = (self.bh_beam_width_mode != "auto") or (target_ar_hint is not None)
            self._last_step_ts: float | None = None
            self._step_ms_ema: float | None = None
            self._step_ms_samples: int = 0
            self._ssm_rollback_unsafe_clamped: bool = False
            self._ssm_unsafe_reasons: list[str] = []
            self._q1_throttled_ring_cleared: bool = False
            self._allow_unverified_ssm_spec: bool = bool(
                opts.get("allow_unverified_ssm_spec", os.environ.get("UNISPEC_ALLOW_UNVERIFIED_SSM_SPEC", "0") == "1")
            )
            self._force_reject_audit: bool = bool(
                opts.get("force_reject_audit", os.environ.get("UNISPEC_FORCE_REJECT_AUDIT", "0") == "1")
            )
            self._oracle_draft_tokens: dict[str, list[int]] | None = None
            oracle_path = opts.get("oracle_draft_json") or os.environ.get("UNISPEC_ORACLE_DRAFT_JSON")
            if oracle_path and Path(oracle_path).exists():
                self._oracle_draft_tokens = json.loads(Path(oracle_path).read_text(encoding="utf-8"))
            self._last_binary_gate_k_per_req: list[int] | None = None
            self.force_probe_lm_head: bool = bool(
                opts.get("force_probe_lm_head", os.environ.get("UNISPEC_FORCE_PROBE_LM_HEAD", "0") == "1")
            )
            self.hidden_projection_mode_override: str | None = (
                str(opts["hidden_projection_mode"]) if opts.get("hidden_projection_mode") else None
            )
            self.enable_cudagraph: bool = bool(
                opts.get("enable_cudagraph", os.environ.get("UNISPEC_ENABLE_CUDAGRAPH", "1") != "0")
            )
            self.enable_online_causal_head: bool = bool(
                opts.get("enable_online_causal_head", os.environ.get("UNISPEC_ONLINE_CAUSAL_HEAD", "0") == "1")
            )
            self._oc_driver: Any = None
            self._vllm_capture_done: bool = bool(
                self.vllm_config is None
                or getattr(getattr(self.vllm_config, "model_config", None), "enforce_eager", False)
            )
            if self.enable_online_causal_head:
                from unispec.models.online_causal_head import OnlineCausalVllmDriver

                self._oc_driver = OnlineCausalVllmDriver(
                    d_model=int(opts.get("online_causal_d_model", 512)),
                    num_layers=int(opts.get("online_causal_layers", 2)),
                    num_heads=int(opts.get("online_causal_heads", 8)),
                    window_size=int(opts.get("online_causal_window", 64)),
                    max_shortlist=int(opts.get("online_causal_shortlist", 8192)),
                    min_val_top1=float(opts.get("online_causal_min_val_top1", 0.35)),
                    train_every_reqs=int(opts.get("online_causal_train_every_reqs", 4)),
                    train_epochs=int(opts.get("online_causal_train_epochs", 4)),
                    enable_cudagraph=self.enable_cudagraph,
                    async_train=bool(opts.get("online_causal_async_train", True)),
                    device=self.device,
                    dtype=getattr(self, "dtype", getattr(self.vllm_config.model_config, "dtype", torch.bfloat16)),
                )
            self.tau_suffix: float = float(opts.get("tau_suffix", 0.65))
            self.min_global_match_len: int = int(opts.get("min_global_match_len", 5))
            self.freeze_global_corpus: bool = bool(opts.get("freeze_global_corpus", False))
            self.default_tenant_id: int = int(opts.get("tenant_id", 1))
            self.stats_json_path: str | None = opts.get("stats_json_path") or os.environ.get(
                "UNISPEC_STATS_JSON"
            )
            self.warm_corpus_token_ids_path: str | None = opts.get("warm_corpus_token_ids_path")
            self.shm_verify_path: str | None = opts.get("shm_verify_path") or os.environ.get(
                "UNISPEC_SHM_VERIFY_PATH"
            )
            self.shm_verify_capacity: int = int(opts.get("shm_verify_capacity", 4096))
            self.shm_session_hash: int = int(opts.get("shm_session_hash", 2026))
            self.shm_ring: Any = None
            self._verify_step_counter: int = 0

            self.break_even_thresholds: list[float] = [
                float(x) for x in opts.get("break_even_thresholds", [0.25, 0.20, 0.15, 0.15])
            ]
            self._thr_gpu = torch.tensor(
                self.break_even_thresholds, dtype=torch.float32, device=self.device
            )
            self._k_ar_i32 = torch.arange(max(1, self.num_speculative_steps), device=self.device, dtype=torch.int32).unsqueeze(0)
            self._pad_offs_i64 = torch.arange(1, max(1, self.num_speculative_steps) + 1, device=self.device, dtype=torch.int64).unsqueeze(0)
            # Zero-sync GPU attribution counters for Tier-1 vs Tier-2B slots in OnlineCausal mode
            self._gpu_oc_t1_proposed = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_oc_t1_accepted = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_oc_t2b_proposed = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_oc_t2b_accepted = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_oc_t1_k1_proposed = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_oc_t1_k1_accepted = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_oc_t2b_k1_proposed = torch.zeros((), dtype=torch.int64, device=self.device)
            self._gpu_oc_t2b_k1_accepted = torch.zeros((), dtype=torch.int64, device=self.device)
            _oc_max_slots = max(64, int(getattr(getattr(self.vllm_config, "scheduler_config", None), "max_num_seqs", 256) or 256))
            self._prev_oc_is_t1 = torch.zeros((_oc_max_slots, max(1, self.num_speculative_steps)), dtype=torch.bool, device=self.device)
            self._prev_oc_has_draft = torch.zeros((_oc_max_slots,), dtype=torch.bool, device=self.device)
            self.batch_scheduler = BatchRooflineScheduler.for_gpu_vram(
                kv_throttle_threshold=float(opts.get("kv_throttle_threshold", 0.85))
            )
            # Paired-KL h_tilde gain gamma* in {0.0, 0.5, 1.0} ("auto" runs 1-shot ~15 ms calibration on 1st prefill)
            raw_gamma = str(opts.get("h_gamma", os.environ.get("UNISPEC_H_GAMMA", "auto"))).strip().lower()
            if raw_gamma == "auto":
                self._bh_h_gamma_mode: str = "auto"
                self._bh_h_gamma: float = 1.0
                self._bh_h_gamma_calibrated: bool = False
            else:
                self._bh_h_gamma_mode = "fixed"
                self._bh_h_gamma = max(0.0, min(2.0, float(raw_gamma)))
                self._bh_h_gamma_calibrated = True
            self._bh_h_gamma_losses: dict[float, float] = {}
            self._model_weight_bytes: int | None = None
            self._kv_bytes_per_token: int | None = None
            self._roofline = RooflineKSelector(device=self.device)
            self._live_tau_ema: float = 1.50
            self._prev_comp_by_slot: dict[int, tuple[str, int]] = {}
            self._async_scheduling: bool = bool(getattr(sched_cfg, "async_scheduling", False))
            self._gpu_corpus_tokens: int = 0
            self._runner_ref: Any = None

            self.is_byte_horizon: bool = False
            self.header: AFHeader | None = None
            self.bridge: MountedAnchorBridge | None = None
            self.bh_header: ByteHorizonHeader | None = None
            self.bh_bridge: dict[str, Any] | None = None
            self.bh_automaton: GpuBpeAutomaton | None = None
            self.enable_online_byte_adapter: bool = bool(
                opts.get("enable_online_byte_adapter", os.environ.get("UNISPEC_ONLINE_BYTE_ADAPTER", "1") != "0")
            )
            self._online_session: Any = None
            self._observed_adapter_keys: set[int] = set()
            # runtime_v2 routes concurrent LoRAs through an LRU-bounded per-`lora_id` adapter bank
            # (never freezing online adaptation to one static state even when `max_loras > 1`!).
            self._multi_tenant_adapter_frozen: bool = bool(
                (not self.use_runtime_v2)
                and getattr(vllm_config, "lora_config", None) is not None
                and int(getattr(getattr(vllm_config, "lora_config", None), "max_loras", 1) or 1) > 1
            )
            self.bh_lm_weight_view: torch.Tensor | None = None
            self.bh_u_table: torch.Tensor | None = None
            self.bh_ring: SlottedByteHorizonRing | None = None
            self._bh_max_push_toks: int = 64
            self._bh_tok_pos = torch.arange(self._bh_max_push_toks, dtype=torch.long, device=self.device).unsqueeze(0)
            self._fused_b1_bh_graphs: dict[tuple[int, int], _FusedB1ByteHorizonGraph] = {}
            self._bh_graph_buckets: dict[tuple[int, int], _BHHeaderGraphBucket] = {}
            self.slora_pool: TenantSLoRAPool | None = None
            self.default_adapter_slot: int = -1
            self._graph_pool = _AFHeaderGraphPool()
            self._fused_b1_graphs: dict[tuple[int, int], _FusedB1RingAFGraph] = {}

            self.history_ring = SlottedAnchorHistoryRing(
                ring_len=8,
                max_num_seqs=self.max_num_reqs,
                device=self.device,
                dtype=torch.bfloat16,
            )
            self._ring_pos = torch.arange(8, dtype=torch.long, device=self.device).unsqueeze(0)
            self._req_id_to_index: dict[str, int] = {}
            self._req_ingested_len: dict[int, int] = {}
            self._enable_ewma_cooldown: bool = bool(
                opts.get("enable_ewma_cooldown", os.environ.get("UNISPEC_EWMA_COOLDOWN", "0") == "1")
            )
            self._t2_cooldown = Tier2ProbeCooldownTracker(
                async_scheduling=bool(getattr(sched_cfg, "async_scheduling", False)),
                ewma_threshold=float(opts.get("ewma_cooldown_threshold", 0.05)),
                warmup_steps=int(opts.get("ewma_cooldown_warmup", 8)),
                cooldown_skips=int(opts.get("ewma_cooldown_skips", 3)),
            )

            # Pure-GPU Tier-2 stat accumulators (zero host sync per step; read only in _flush_stats!)
            self._gpu_t2_k_hist = torch.zeros(
                self.num_speculative_steps + 1, dtype=torch.int64, device=self.device
            )
            self._gpu_t2_conf_tokens = torch.zeros(1, dtype=torch.int64, device=self.device)
            self._gpu_t2_trunc_zero = torch.zeros(1, dtype=torch.int64, device=self.device)
            self._gpu_ones_1 = torch.ones(1, dtype=torch.int64, device=self.device)

            # Tier-1 GPU-resident Triton suffix matcher (0 D2H syncs on CUDA!) + Rust CPU fallback
            self.suffix_engine: Any = None
            self.gpu_suffix: GpuTenantSuffixMatcher | None = None
            self.enable_tier1_corpus: bool = bool(
                opts.get("enable_tier1_corpus", os.environ.get("UNISPEC_ENABLE_TIER1_CORPUS", "1") != "0")
            )
            self._tenant_corpus_tokens: list[int] = []
            if self.enable_tier1:
                if self.device.type == "cuda":
                    self.gpu_suffix = GpuTenantSuffixMatcher(
                        device=self.device,
                        max_k=max(4, self.num_speculative_steps),
                        max_batch=max(16, self.max_num_reqs),
                        min_active_match=int(opts.get("min_active_match", 2)),
                        min_corpus_match=int(opts.get("min_corpus_match", 3)),
                    )
                try:
                    from unispec import _core as rust_core

                    self.suffix_engine = rust_core.TenantSuffixEngine(
                        max_depth=32, max_draft_len=max(16, self.num_speculative_steps)
                    )
                except ImportError:
                    self.suffix_engine = None
                    if self.gpu_suffix is None:
                        logger.warning("UniSpec Rust `_core` unavailable and no CUDA GpuTenantSuffixMatcher; Tier-1 disabled.")
                if self.warm_corpus_token_ids_path and Path(self.warm_corpus_token_ids_path).exists():
                    pre_toks = json.loads(Path(self.warm_corpus_token_ids_path).read_text(encoding="utf-8"))
                    self._tenant_corpus_tokens = [int(t) for t in pre_toks if int(t) >= 0]
                    if self._tenant_corpus_tokens:
                        if self.suffix_engine is not None:
                            self.suffix_engine.build_tenant_global(
                                self.default_tenant_id, self._tenant_corpus_tokens
                            )
                        if self.gpu_suffix is not None:
                            self.gpu_suffix.ingest_tokens_gpu(
                                torch.tensor(self._tenant_corpus_tokens, dtype=torch.int32, device=self.device),
                                self.default_tenant_id,
                            )

            if self.shm_verify_path:
                self._init_shm_ring()

            self.drafts = torch.zeros(
                (self.max_num_reqs, self.num_speculative_steps),
                dtype=torch.int64,
                device=self.device,
            )
            self.draft_token_confidence_probs = torch.zeros(
                (self.max_num_reqs, self.num_speculative_steps),
                dtype=torch.float32,
                device=self.device,
            )
            self._init_stats()

            # Load the frozen 37.5 MB universal AFHeader + optional 344 KB S-LoRA immediately;
            # defer target bridge compilation to `on_target_model_loaded()` (zero disk safetensors
            # reads; supports AWQ/GPTQ/GGUF/FP8 & TP>1 natively before KV-cache memory profiling!).
            # Skip legacy checkpoint load when zero-teacher OnlineRoPECausalDraftHead is selected.
            if self.enable_tier2 and not self.enable_online_causal_head:
                self._load_universal_header_weights()

            if self.stats_json_path or self.use_runtime_v2:
                _spec_ref = weakref.ref(self)

                def _atexit_flush() -> None:
                    inst = _spec_ref()
                    if inst is not None:
                        if getattr(inst, "use_runtime_v2", False):
                            try:
                                inst.close()
                            except Exception:
                                pass
                        else:
                            inst._flush_stats()

                self._atexit_flush_cb = _atexit_flush
                atexit.register(_atexit_flush)

        def _init_shm_ring(self) -> None:
            if not self.shm_verify_path or self.shm_ring is not None:
                return
            from unispec import _core as rust_core

            safe_path = resolve_safe_shm_path(self.shm_verify_path)
            self.shm_verify_path = safe_path
            p = Path(safe_path)
            if p.exists():
                self.shm_ring = rust_core.ShmVerifyRing.open(str(p))
            else:
                self.shm_ring = rust_core.ShmVerifyRing.create(
                    str(p),
                    capacity_records=self.shm_verify_capacity,
                    unlink_on_drop=False,
                )

        def _init_stats(self) -> None:
            self._gpu_t2_k_hist.zero_()
            self._gpu_t2_conf_tokens.zero_()
            self._gpu_t2_trunc_zero.zero_()
            self.stats: dict[str, Any] = {
                "total_steps": 0,
                "total_reqs_proposed": 0,
                "tier1_hits": 0,
                "tier1_active_hits": 0,
                "tier1_global_hits": 0,
                "tier1_tokens": 0,
                "tier2_hits": 0,
                "tier2_verified_tokens": 0,
                "tier2_confident_tokens_diag": 0,
                "tier2_truncated_zero_diag": 0,
                "tier2_k_hist_diag": {str(k): 0 for k in range(self.num_speculative_steps + 1)},
                "kv_throttled_steps": 0,
                "ewma_cooldown_skips": 0,
                "cuda_graph_replays": 0,
                "cuda_graph_replays_by_bucket": {"1": 0, "2": 0, "4": 0},
                "enable_adaptive_verification": self.enable_adaptive_verification,
                "mount_source": self._mount_source,
                "mount_key": self.mount_key,
                "architecture": (
                    str(self.bh_header.cfg.architecture)
                    if self.bh_header is not None
                    else ("byte_horizon_v2" if self.is_byte_horizon else "af_header")
                ),
                "hidden_projection_mode": (
                    str(self.bh_header.cfg.hidden_projection_mode)
                    if self.bh_header is not None
                    else (self.bridge.hidden_projection_mode if self.bridge is not None else "pending")
                ),
                "w_up_bytes": 0 if self.is_byte_horizon else None,
                "lm_head_probed_via_identity": self._lm_head_probed_via_identity,
                "embed_source": (
                    "live_target_gpu_embed_tokens"
                    if (self.target_embed_w is not None or self.target_embed_module is not None)
                    else "wup_fallback"
                ),
                "exact_pi_emb_on_gpu": (
                    self.target_embed_w is not None or self.target_embed_module is not None
                ),
                "embed_on_gpu_zero_cpu_sync": True,
                "draft_logits_is_none": True,
                "shm_accepted_records": 0,
                "shm_rejected_records": 0,
                "enable_binary_gate": self.enable_binary_gate,
                "binary_gate_open_steps": 0,
                "binary_gate_closed_steps": 0,
                "resolved_beam_width": self._resolved_beam_width,
                "bh_h_gamma": self._bh_h_gamma,
                "bh_h_gamma_calibrated": self._bh_h_gamma_calibrated,
                "structured_output_clamped_steps": 0,
                "ssm_rollback_unsafe_clamped": self._ssm_rollback_unsafe_clamped,
                "ssm_unsafe_reasons": list(self._ssm_unsafe_reasons),
            }

        def _load_universal_header_weights(self) -> None:
            """Load the frozen universal checkpoint (`byte_horizon_v2` / `v1` auto-detected, or legacy `AFHeader`)."""
            if self.use_runtime_v2:
                return
            if self.header is not None or self.bh_header is not None:
                return
            ckpt_path = Path(self.header_ckpt)
            if not ckpt_path.exists() and self.requested_arch != "af_v1":
                fetched = fetch_verified_hub_artifact(
                    "byte_horizon_v2.safetensors",
                    local_candidates=(ckpt_path,),
                )
                if fetched is not None:
                    ckpt_path = fetched
                    self.header_ckpt = str(fetched)
            if not ckpt_path.exists():
                logger.warning("UniSpec header checkpoint missing (%s); Tier-2 disabled.", ckpt_path)
                return

            arch = read_checkpoint_architecture(ckpt_path)
            if arch in ("byte_horizon_v1", "byte_horizon_v2"):
                self.is_byte_horizon = True
                if not self.anchor_frame_dir_explicit and not Path(self.anchor_frame_dir).exists():
                    fetched_pmi = fetch_verified_hub_artifact("prefix_cone_pmi.safetensors")
                    fetched_anchors = fetch_verified_hub_artifact("anchors.json")
                    if fetched_pmi is not None and fetched_anchors is not None:
                        self.anchor_frame_dir = str(fetched_pmi.parent)
                    else:
                        _repo_root = Path(__file__).resolve().parents[2]
                        pmi_dir = _repo_root / "benchmarks" / "artifacts" / "af_header" / "anchor_frame_prefix_cone_pmi"
                        pc_dir = _repo_root / "benchmarks" / "artifacts" / "af_header" / "anchor_frame_prefix_cone"
                        if pmi_dir.exists():
                            self.anchor_frame_dir = str(pmi_dir)
                        elif pc_dir.exists():
                            self.anchor_frame_dir = str(pc_dir)
                self.bh_header, _bh_meta = ByteHorizonHeader.from_checkpoint(
                    ckpt_path, device=self.device, dtype=torch.bfloat16
                )
                bh_cfg = self.bh_header.cfg
                self.bh_ring = SlottedByteHorizonRing(
                    ring_bytes=bh_cfg.ring_bytes,
                    max_anchors=bh_cfg.max_anchors_in_ring,
                    max_num_seqs=self.max_num_reqs,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                self._bh_max_push_toks = 96 if bh_cfg.ring_bytes >= 256 else 32
                self._bh_tok_pos = torch.arange(
                    self._bh_max_push_toks, dtype=torch.long, device=self.device
                ).unsqueeze(0)
                self.stats["architecture"] = str(bh_cfg.architecture)
                self.stats["hidden_projection_mode"] = str(bh_cfg.hidden_projection_mode)
                self.stats["checkpoint_stage"] = str(_bh_meta.get("stage", "unknown"))
                if _bh_meta.get("stage") == "stage1_zero_llm_pmi_only" and self._bh_h_gamma_mode == "auto":
                    self._bh_h_gamma = 0.0
                    self._bh_h_gamma_calibrated = True
                return

            cfg = AFHeaderConfig(
                dim=512,
                num_blocks=3,
                num_heads=8,
                intermediate_size=3072,
                history_ring_len=8,
                max_draft_len=max(8, self.num_speculative_steps),
                stitch_noise_std=0.0,
                cold_start_init_logit=1.5,
            )
            self.header = AFHeader(cfg).to(device=self.device, dtype=torch.bfloat16).eval()
            self.header.load_universal_checkpoint(ckpt_path, device=self.device)
            self.header.to(dtype=torch.bfloat16).eval()

            if self.slora_path and Path(self.slora_path).exists():
                self.slora_pool = TenantSLoRAPool(
                    num_blocks=cfg.num_blocks,
                    dim=cfg.dim,
                    intermediate_size=cfg.intermediate_size,
                    rank=8,
                    max_adapters=16,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                self.default_adapter_slot = self.slora_pool.hot_pull_tenant_adapter(
                    self.default_tenant_id, self.slora_path
                )

        def _resolve_tokenizer_for_vllm_config(self) -> tuple[Any, str]:
            """Load tokenizer from `model_config.tokenizer` (GGUF-safe!) falling back to `model` and `revision`."""
            from transformers import AutoTokenizer

            model_cfg = getattr(self.vllm_config, "model_config", None)
            model_name = str(getattr(model_cfg, "model", "") or "")
            tok_name = str(getattr(model_cfg, "tokenizer", None) or model_name)
            tok_rev = getattr(model_cfg, "tokenizer_revision", None)
            if tok_rev is None:
                tok_rev = getattr(model_cfg, "revision", None)
            tok_kwargs: dict[str, Any] = {"trust_remote_code": True}
            if tok_rev is not None:
                tok_kwargs["revision"] = tok_rev
            tokenizer = AutoTokenizer.from_pretrained(tok_name, **tok_kwargs)
            return tokenizer, (model_name or tok_name)

        @torch.inference_mode()
        def mount_from_target_model(
            self,
            target_model: Any,
            *,
            tokenizer: Any | None = None,
            force_probe_lm_head: bool = False,
        ) -> bool:
            """Compile the analytical anchor bridge directly from live GPU `target_model` weights
            inside `GPUModelRunner.load_model()` (ZERO disk `*.safetensors` reads!).

            Handles unquantized, `awq_marlin`, `gptq_marlin`, `compressed_tensors`, FP8,
            `vllm-gguf-plugin`, VLM `*ForConditionalGeneration`, LoRA-wrapped `base_layer`,
            and `TP > 1` sharded models uniformly with `0 B` extra `e_up` VRAM.
            """
            if not self.enable_tier2 or target_model is None:
                return False
            self._load_universal_header_weights()
            frame_dir = Path(self.anchor_frame_dir)
            if (self.header is None and self.bh_header is None) or not frame_dir.exists():
                return False

            model_cfg = getattr(self.vllm_config, "model_config", None) if self.vllm_config is not None else None
            if tokenizer is None:
                if model_cfg is None:
                    return False
                tokenizer, model_name = self._resolve_tokenizer_for_vllm_config()
            else:
                model_name = str(getattr(model_cfg, "model", "live_target") if model_cfg is not None else "live_target")

            self.mount_key = compute_vllm_mount_key(self.vllm_config, tokenizer)
            emb_leaf = _extract_vllm_embed_leaf(target_model)
            lm_leaf = _extract_vllm_lm_head_leaf(target_model)
            if lm_leaf is None or emb_leaf is None:
                logger.warning("UniSpec could not locate live embed_tokens / lm_head on %s; falling back.", model_name)
                return False

            # Infer target hidden dimension from lm_leaf / emb_leaf / hf_text_config
            hf_txt = getattr(model_cfg, "hf_text_config", None) if model_cfg is not None else None
            hidden_size = int(
                getattr(lm_leaf, "embedding_dim", 0)
                or getattr(lm_leaf, "in_features", 0)
                or getattr(emb_leaf, "embedding_dim", 0)
                or getattr(hf_txt, "hidden_size", 0)
                or (lm_leaf.weight.shape[1] if isinstance(getattr(lm_leaf, "weight", None), torch.Tensor) and lm_leaf.weight.ndim == 2 else 0)
            )
            if hidden_size <= 0:
                return False

            softcap = getattr(hf_txt, "final_logit_softcapping", None)
            _n_org_meta, _v_off_meta, global_vocab_size, _tp_sz_meta, _tp_rk_meta, _tp_grp_meta = (
                _get_lm_head_shard_meta(lm_leaf)
            )
            frame = AnchorFrame.load(frame_dir)

            # Byte-Horizon (`byte_horizon_v1`) zero-W_up live mount path:
            # Prefix-Cone Bridge (`~5 MB`, `0 B` `W_up`) + `GpuBpeAutomaton` (`~12-21 MB`)!
            if self.is_byte_horizon and self.bh_header is not None:
                prefix_bytes = [s.encode("latin-1") for s in frame.anchors]
                decodable_mask = get_decodable_text_token_mask(tokenizer, global_vocab_size)
                t_ids = map_prefix_cone_to_tokenizer(
                    prefix_bytes, tokenizer, global_vocab_size, decodable_mask=decodable_mask
                )
                (
                    lm_anchor_rows,
                    lm_weight_view,
                    w_up_projector,
                    n_org,
                    _vocab_offset,
                    global_vocab_size,
                    tp_size,
                    _tp_rank,
                    _tp_pg,
                    used_probe,
                ) = probe_vllm_lm_head_anchors_and_projector(
                    lm_leaf,
                    hidden_size=hidden_size,
                    target_token_ids=t_ids,
                    device=self.device,
                    dtype=torch.bfloat16,
                    chunk_size=512,
                    force_probe=force_probe_lm_head,
                )
                emb_w = getattr(emb_leaf, "weight", None)
                lm_w = getattr(lm_leaf, "weight", None)
                is_tied = (emb_leaf is lm_leaf) or (
                    isinstance(emb_w, torch.Tensor)
                    and isinstance(lm_w, torch.Tensor)
                    and emb_w.data_ptr() == lm_w.data_ptr()
                    and emb_w.shape == lm_w.shape
                )
                emb_scale = float(getattr(emb_leaf, "embed_scale", 1.0) or 1.0)
                self.target_embed_scale = emb_scale if emb_scale > 0.0 else 1.0
                br = solve_prefix_cone_mount_bridge(
                    frame,
                    tokenizer=tokenizer,
                    lm_head_weight=lm_weight_view,
                    lm_anchor_rows=lm_anchor_rows,
                    target_token_ids=t_ids,
                    vocab_size=global_vocab_size,
                    model_id=model_name,
                    device=self.device,
                )
                self.bh_bridge = br
                self.bh_lm_weight_view = lm_weight_view if tp_size <= 1 else None
                _, emb_rep_bh = inspect_target_embedding_safety(target_model, expected_device=self.device)
                self._target_embedding_safety = emb_rep_bh
                self._target_embed_cudagraph_safe = bool(emb_rep_bh.get("legacy_embed_cudagraph_safe", False))
                self.stats["target_embedding_safety"] = dict(emb_rep_bh)
                self.target_embed_module = emb_leaf if self._target_embed_cudagraph_safe else None
                self.target_embed_w = _extract_raw_gpu_embed_weight(
                    target_model, vocab_size=global_vocab_size, hidden_size=hidden_size, expected_device=self.device
                )
                if self.bh_lm_weight_view is None and (not is_tied) and w_up_projector is not None:
                    self.bh_u_table = w_up_projector(br["pi_out_unit"].float()).to(
                        device=self.device, dtype=torch.bfloat16
                    )
                else:
                    self.bh_u_table = None
                self.bh_automaton = GpuBpeAutomaton.compile_from_hf_tokenizer(
                    tokenizer, vocab_size=global_vocab_size, device=self.device
                )
                del lm_anchor_rows
                if used_probe and self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self._fused_b1_bh_graphs.clear()
                self._bh_graph_buckets.clear()
                self._mount_source = "live_vllm_prefix_cone_probe"
                self._lm_head_probed_via_identity = bool(used_probe)
                self.stats["architecture"] = str(self.bh_header.cfg.architecture)
                self.stats["mount_source"] = self._mount_source
                self.stats["mount_key"] = self.mount_key
                self.stats["hidden_projection_mode"] = str(self.bh_header.cfg.hidden_projection_mode)
                self.stats["lm_head_probed_via_identity"] = self._lm_head_probed_via_identity
                self.stats["w_up_bytes"] = 0
                self.stats["automaton_mb"] = round(self.bh_automaton.nbytes / 1e6, 2)
                self.stats["r2_out"] = br["r2_out"]
                logger.info(
                    "UniSpec ByteHorizon live-mounted on %s (r2_out=%.3f, r2_in=%.3f, automaton=%.1fMB, 0B W_up, probed_lm=%s, tp=%d, mount=%.1fms)",
                    model_name,
                    br["r2_out"],
                    br["r2_in"],
                    self.bh_automaton.nbytes / 1e6,
                    used_probe,
                    tp_size,
                    br["mount_ms"],
                )
                return True

            a_idx, t_ids, blens = fast_match_tokenizer_anchors(frame, tokenizer, global_vocab_size)
            t_ids_gpu = torch.as_tensor(t_ids, dtype=torch.long, device=self.device)

            # Two-pass zero-W_lm_local probe: Pass 1 extracts ONLY `<= 16,384` anchor columns,
            # Pass 2 computes `(W_LM @ Pi_out_unit)` in ONE 512-row `quant_method.apply` call!
            (
                lm_anchor_rows,
                lm_weight_view,
                w_up_projector,
                n_org,
                vocab_offset,
                global_vocab_size,
                tp_size,
                tp_rank,
                tp_pg,
                used_probe,
            ) = probe_vllm_lm_head_anchors_and_projector(
                lm_leaf,
                hidden_size=hidden_size,
                target_token_ids=t_ids,
                device=self.device,
                dtype=torch.bfloat16,
                chunk_size=512,
                force_probe=force_probe_lm_head,
            )

            # Extract anchor input embeddings `E_S` (`<= 16,384` IDs ONLY, never full V!)
            emb_w = getattr(emb_leaf, "weight", None)
            lm_w = getattr(lm_leaf, "weight", None)
            is_tied = (emb_leaf is lm_leaf) or (
                isinstance(emb_w, torch.Tensor)
                and isinstance(lm_w, torch.Tensor)
                and emb_w.data_ptr() == lm_w.data_ptr()
                and emb_w.shape == lm_w.shape
            )
            emb_scale = float(getattr(emb_leaf, "embed_scale", 1.0) or 1.0)
            self.target_embed_scale = emb_scale if emb_scale > 0.0 else 1.0
            _, emb_rep_af = inspect_target_embedding_safety(target_model, expected_device=self.device)
            self._target_embedding_safety = emb_rep_af
            self._target_embed_cudagraph_safe = bool(emb_rep_af.get("legacy_embed_cudagraph_safe", False))
            self.stats["target_embedding_safety"] = dict(emb_rep_af)
            if is_tied:
                embed_anchor_rows = lm_anchor_rows
            else:
                emb_w_dev = emb_w.device if isinstance(emb_w, torch.Tensor) else self.device
                if emb_w_dev.type == "meta":
                    embed_anchor_rows = lm_anchor_rows
                else:
                    t_ids_for_emb = t_ids_gpu.to(device=emb_w_dev) if emb_w_dev != t_ids_gpu.device else t_ids_gpu
                    raw_emb_s = emb_leaf(t_ids_for_emb)
                    if self.target_embed_scale != 1.0:
                        raw_emb_s = raw_emb_s / self.target_embed_scale
                    embed_anchor_rows = raw_emb_s.to(device=self.device, dtype=torch.bfloat16)

            self.bridge = solve_analytical_mount_bridge(
                frame,
                model_id=model_name,
                embed_weight=None,
                lm_head_weight=lm_weight_view,
                anchor_indices=a_idx,
                target_token_ids=t_ids,
                utf8_byte_lens=blens,
                quant_mode=self.quant_mode,  # type: ignore[arg-type]
                logit_softcap=float(softcap) if softcap else None,
                vocab_offset=vocab_offset,
                global_vocab_size=global_vocab_size,
                local_vocab_size=n_org,
                tp_rank=tp_rank,
                tp_world_size=tp_size,
                tp_group=tp_pg,
                device=self.device,
                build_gpu_embed_proj=(not self._target_embed_cudagraph_safe),
                lm_anchor_rows=lm_anchor_rows,
                embed_anchor_rows=embed_anchor_rows,
                w_up_projector=w_up_projector,
            )
            eff_proj_mode = (
                self.hidden_projection_mode_override
                or (self.header.cfg.hidden_projection_mode if self.header is not None else "linear_pi_in")
            )
            if eff_proj_mode == "whitened_ortho":
                self.bridge.hidden_projection_mode = "whitened_ortho"
            elif eff_proj_mode == "tail_clamped" and self.bridge.tail_clamped is not None:
                self.bridge.hidden_projection_mode = "tail_clamped"
                if self.header is not None:
                    self.bridge.tail_clamped.beta = float(self.header.cfg.tail_clamp_beta)
            else:
                self.bridge.hidden_projection_mode = "linear_pi_in"
            self.stats["hidden_projection_mode"] = self.bridge.hidden_projection_mode

            del lm_anchor_rows, embed_anchor_rows
            if used_probe and self.device.type == "cuda":
                torch.cuda.empty_cache()

            self.target_embed_module = emb_leaf if self._target_embed_cudagraph_safe else None
            self.target_embed_w = _extract_raw_gpu_embed_weight(
                target_model,
                vocab_size=global_vocab_size,
                hidden_size=hidden_size,
                expected_device=self.device,
            )
            self._graph_pool.clear()
            self._fused_b1_graphs.clear()
            self._mount_source = "live_vllm_target_probe"
            self._lm_head_probed_via_identity = bool(used_probe)
            self.stats["mount_source"] = self._mount_source
            self.stats["mount_key"] = self.mount_key
            self.stats["lm_head_probed_via_identity"] = self._lm_head_probed_via_identity
            self.stats["embed_source"] = (
                "live_target_gpu_embed_tokens"
                if self.target_embed_w is not None
                else "live_target_vocab_parallel_embed_module"
            )
            self.stats["exact_pi_emb_on_gpu"] = True
            logger.info(
                "UniSpec AF-Header live-mounted on %s (matched=%d, r2_out=%.3f, probed_lm=%s, tp=%d, mount=%.1fms)",
                model_name,
                self.bridge.num_matched_anchors,
                self.bridge.r2_out,
                used_probe,
                tp_size,
                self.bridge.total_mount_ms,
            )
            return True

        def _try_mount_from_vllm_config(self) -> None:
            """Standalone disk-safetensors fallback (used only if `on_target_model_loaded` is never invoked)."""
            if (self.header is not None and self.bridge is not None) or (
                self.bh_header is not None and self.bh_bridge is not None
            ):
                return
            self._load_universal_header_weights()
            model_cfg = getattr(self.vllm_config, "model_config", None)
            if model_cfg is None or (self.header is None and self.bh_header is None):
                return
            model_name = getattr(model_cfg, "model", None)
            if not model_name:
                return
            frame_dir = Path(self.anchor_frame_dir)
            if not frame_dir.exists():
                return

            tokenizer, _ = self._resolve_tokenizer_for_vllm_config()
            self.mount_key = compute_vllm_mount_key(self.vllm_config, tokenizer)
            emb_w_cpu, lm_w_cpu = _load_embed_and_lm_weights_from_checkpoint(model_name, "cpu")
            vocab_size = int(lm_w_cpu.shape[0])
            softcap = getattr(getattr(model_cfg, "hf_text_config", None), "final_logit_softcapping", None)

            frame = AnchorFrame.load(frame_dir)
            if self.is_byte_horizon and self.bh_header is not None:
                lm_gpu = lm_w_cpu.to(device=self.device, dtype=torch.bfloat16)
                self.bh_bridge = solve_prefix_cone_mount_bridge(
                    frame,
                    tokenizer=tokenizer,
                    lm_head_weight=lm_gpu,
                    model_id=str(model_name),
                    device=self.device,
                )
                self.bh_lm_weight_view = lm_gpu
                self.bh_automaton = GpuBpeAutomaton.compile_from_hf_tokenizer(
                    tokenizer, vocab_size=vocab_size, device=self.device
                )
                del emb_w_cpu, lm_w_cpu
                self._mount_source = "safetensors_disk_prefix_cone_fallback"
                self.stats["architecture"] = "byte_horizon_v1"
                self.stats["mount_source"] = self._mount_source
                self.stats["mount_key"] = self.mount_key
                self.stats["hidden_projection_mode"] = "whitened_ortho"
                self.stats["w_up_bytes"] = 0
                return

            a_idx, t_ids, blens = fast_match_tokenizer_anchors(frame, tokenizer, vocab_size)
            self.bridge = solve_analytical_mount_bridge(
                frame,
                model_id=str(model_name),
                embed_weight=emb_w_cpu,
                lm_head_weight=lm_w_cpu,
                anchor_indices=a_idx,
                target_token_ids=t_ids,
                utf8_byte_lens=blens,
                quant_mode=self.quant_mode,  # type: ignore[arg-type]
                logit_softcap=float(softcap) if softcap else None,
                device=self.device,
                build_gpu_embed_proj=True,
            )
            eff_proj_mode = (
                self.hidden_projection_mode_override
                or (self.header.cfg.hidden_projection_mode if self.header is not None else "linear_pi_in")
            )
            if eff_proj_mode == "whitened_ortho":
                self.bridge.hidden_projection_mode = "whitened_ortho"
            elif eff_proj_mode == "tail_clamped" and self.bridge.tail_clamped is not None:
                self.bridge.hidden_projection_mode = "tail_clamped"
                if self.header is not None:
                    self.bridge.tail_clamped.beta = float(self.header.cfg.tail_clamp_beta)
            else:
                self.bridge.hidden_projection_mode = "linear_pi_in"
            self.stats["hidden_projection_mode"] = self.bridge.hidden_projection_mode
            del emb_w_cpu, lm_w_cpu
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._mount_source = "safetensors_disk_fallback"
            self.stats["mount_source"] = self._mount_source
            self.stats["mount_key"] = self.mount_key

        def attach_target_embed_weight(self, target_model: Any) -> bool:
            """Bind live GPU `target_model.get_input_embeddings().weight` (`0 B` extra VRAM) ONLY when unquantized & GPU-resident."""
            _, emb_rep = inspect_target_embedding_safety(target_model, expected_device=self.device)
            self._target_embedding_safety = emb_rep
            self._target_embed_cudagraph_safe = bool(emb_rep.get("legacy_embed_cudagraph_safe", False))
            self.stats["target_embedding_safety"] = dict(emb_rep)
            if self.bridge is None or not self._target_embed_cudagraph_safe:
                return False
            w = _extract_raw_gpu_embed_weight(
                target_model,
                vocab_size=self.bridge.vocab_size,
                hidden_size=self.bridge.target_hidden_size,
                expected_device=self.device,
            )
            if w is None or not _devices_compatible(w.device, self.device):
                return False
            self.target_embed_w = w
            self._graph_pool.clear()  # Ensure future CUDA graphs capture live GPU embed pointer
            self._fused_b1_graphs.clear()
            self.stats["embed_source"] = "live_target_gpu_embed_tokens"
            self.stats["exact_pi_emb_on_gpu"] = True
            logger.info(
                "UniSpec bound live target GPU embed_tokens.weight %s (0 B extra VRAM, exact Pi_emb).",
                tuple(w.shape),
            )
            return True

        def install_v2_rejection_sampler_hook(self, rejection_sampler: Any) -> bool:
            """Wrap `rejection_sampler.__call__` to capture GPU `top16` verifier logprobs for `runtime_v2`
            directly from raw verify `logits` before rejected rows are discarded (zero IPC, zero host sync)."""
            if rejection_sampler is None or self._v2_shim is None or not self._v2_shim.runtime.is_tp_master:
                return False
            if getattr(rejection_sampler, "_unispec_v2_hooked", False):
                return True
            cls = type(rejection_sampler)
            orig_call = cls.__call__
            spec_ref = self

            self._v2_topk_step_ctr: int = 0

            def _wrapped_v2_call(rs_self: Any, *args: Any, **kwargs: Any) -> Any:
                out = orig_call(rs_self, *args, **kwargs)
                logits = args[0] if len(args) > 0 else kwargs.get("logits")
                input_batch = args[1] if len(args) > 1 else kwargs.get("input_batch")
                if (
                    getattr(rs_self, "_unispec_v2_spec", None) is spec_ref
                    and spec_ref._v2_shim is not None
                    and spec_ref._v2_shim.runtime.cfg.enable_online_training
                    and logits is not None
                    and logits.numel() > 0
                    and (logits.device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
                ):
                    try:
                        # Continuous low-overhead top16 Soft-KL tap:
                        # Cold warmup (swaps < 20): every step at B<=8, every 4th at B>8 (up to 4 rows)
                        # Steady-state (swaps >= 20): every 8th step on up to 4 rows (<0.05 ms amortized)
                        n_r = int(getattr(input_batch, "num_reqs", 0) or 0)
                        spec_ref._v2_topk_step_ctr += 1
                        tr_v2 = spec_ref._v2_shim.runtime.trainer
                        warm_swaps = int(getattr(tr_v2, "_swaps_applied", 0)) if tr_v2 is not None else 0
                        stride = 8 if warm_swaps >= 20 else (4 if n_r > 8 else 1)
                        if stride > 1 and (spec_ref._v2_topk_step_ctr % stride) != 0:
                            return out
                        if n_r > 0 and (
                            getattr(spec_ref, "_v2_first_real_req_ema", None) is not None
                            or not any(
                                str(r).startswith(("dummy", "__dummy", "warmup", "cmpl-warmup"))
                                for r in (getattr(input_batch, "req_ids", None) or ())[:n_r]
                            )
                        ):
                            cu = getattr(input_batch, "cu_num_logits", None)
                            if cu is None:
                                cu = getattr(input_batch, "query_start_loc", None)
                            if cu is not None and cu.numel() > n_r:
                                k_win = spec_ref.num_speculative_steps + 1
                                n_take = min(n_r, 4)
                                starts = cu[:n_take].to(device=logits.device, dtype=torch.long)
                                ends = cu[1 : n_take + 1].to(device=logits.device, dtype=torch.long)
                                offs = torch.arange(k_win, device=logits.device, dtype=torch.long).unsqueeze(0)
                                raw_idx = starts.unsqueeze(1) + offs
                                # Clamp strictly within each request's `[starts[i], ends[i])` to prevent cross-request logit bleed!
                                valid_pos = (raw_idx < ends.unsqueeze(1)) & (ends.unsqueeze(1) > starts.unsqueeze(1))
                                max_row_per_req = (ends - 1).clamp(min=0, max=logits.shape[0] - 1).unsqueeze(1)
                                row_idx = torch.minimum(raw_idx.clamp(min=0, max=logits.shape[0] - 1), max_row_per_req)
                                sel_logits = logits.index_select(0, row_idx.reshape(-1)).view(n_take, k_win, -1)
                                kk = min(16, int(sel_logits.shape[-1]))
                                sel_f32 = sel_logits.detach().float()
                                # Exact full-vocab log-sum-exp normalization (preserves tail mass outside top-16!)
                                full_lse = torch.logsumexp(sel_f32, dim=-1, keepdim=True)
                                top_v, top_ids = torch.topk(sel_f32, k=kk, dim=-1)
                                top_lp = top_v - full_lse
                                # Mask out-of-range positions (`raw_idx >= ends[i]`) cleanly so Soft-KL ignores them
                                top_ids = torch.where(valid_pos.unsqueeze(-1), top_ids.to(dtype=torch.int32), torch.full_like(top_ids, -1, dtype=torch.int32))
                                top_lp = torch.where(valid_pos.unsqueeze(-1), top_lp.to(dtype=torch.bfloat16), torch.full_like(top_lp, -20.0, dtype=torch.bfloat16))
                                if n_take == n_r:
                                    spec_ref._v2_shim._pending_topk_ids = top_ids
                                    spec_ref._v2_shim._pending_topk_lp = top_lp
                                else:
                                    pad_ids = torch.full((n_r, k_win, kk), -1, dtype=torch.int32, device=logits.device)
                                    pad_lp = torch.full((n_r, k_win, kk), -20.0, dtype=torch.bfloat16, device=logits.device)
                                    pad_ids[:n_take].copy_(top_ids)
                                    pad_lp[:n_take].copy_(top_lp)
                                    spec_ref._v2_shim._pending_topk_ids = pad_ids
                                    spec_ref._v2_shim._pending_topk_lp = pad_lp
                    except Exception:
                        pass
                return out

            if not getattr(cls, "_unispec_v2_cls_wrapped", False):
                cls.__call__ = _wrapped_v2_call  # type: ignore[method-assign]
                cls._unispec_v2_cls_wrapped = True
            rejection_sampler._unispec_v2_spec = self
            rejection_sampler._unispec_v2_hooked = True
            logger.info("UniSpec runtime_v2 installed worker-side GPU top16 rejection_sampler tap.")
            return True

        def verify_v2_drafts_dspruce(
            self,
            verify_logits: torch.Tensor,
            drafted_tokens: Sequence[int],
            *,
            temperature: float = 0.7,
            batch_row: int = 0,
            generator: torch.Generator | None = None,
        ) -> tuple[list[int], int]:
            """Lossless `T > 0` verification using live `DSpruce` exact shortlist `q(d)` from `runtime_v2`."""
            if self._v2_shim is None:
                from unispec.engines.hf_shim import HFUniSpecShim

                return HFUniSpecShim.verify_draft_tokens_lossless(
                    verify_logits, drafted_tokens, temperature=float(temperature), generator=generator
                )
            return self._v2_shim.runtime.verify_drafts_dspruce(
                verify_logits,
                drafted_tokens,
                temperature=float(temperature),
                batch_row=batch_row,
                generator=generator,
            )

        def install_rejection_sampler_hook(self, rejection_sampler: Any) -> bool:
            """Wrap `rejection_sampler.__call__` to log BOTH accepted and rejected draft positions
            into `ShmVerifyRing` before `parse_output` drops rejected slots (`logprobs=None`!)."""
            if rejection_sampler is None or self.shm_ring is None:
                return False
            if getattr(rejection_sampler, "_unispec_shm_hooked", False):
                return True
            cls = type(rejection_sampler)
            orig_call = cls.__call__
            spec_ref = self

            def _wrapped_call(rs_self: Any, *args: Any, **kwargs: Any) -> Any:
                out = orig_call(rs_self, *args, **kwargs)
                logits = args[0] if len(args) > 0 else kwargs.get("logits")
                input_batch = args[1] if len(args) > 1 else kwargs.get("input_batch")
                if getattr(rs_self, "_unispec_speculator", None) is spec_ref and spec_ref.shm_ring is not None:
                    try:
                        n_acc, n_rej = extract_verify_logits_to_shm(
                            spec_ref.shm_ring,
                            logits,
                            out,
                            input_batch,
                            session_hash=spec_ref.shm_session_hash,
                            step_counter=spec_ref._verify_step_counter,
                        )
                        spec_ref._verify_step_counter += 1
                        spec_ref.stats["shm_accepted_records"] += n_acc
                        spec_ref.stats["shm_rejected_records"] += n_rej
                    except Exception as exc:
                        logger.warning("UniSpec worker-side ShmVerifyRing hook warning: %s", exc)
                return out

            if not getattr(cls, "_unispec_cls_call_wrapped", False):
                cls.__call__ = _wrapped_call  # type: ignore[method-assign]
                cls._unispec_cls_call_wrapped = True
            rejection_sampler._unispec_speculator = self
            rejection_sampler._unispec_shm_hooked = True
            logger.info("UniSpec installed worker-side pre-parse_output ShmVerifyRing hook.")
            return True

        def install_draft_tokens_handler_hook(self, draft_tokens_handler: Any) -> bool:
            """Non-invasively wrap `DraftTokensHandler.set_draft_tokens` so UniSpec's binary `{0, K}`
            FULL-graph gate and `K = 0` stateful-SSM clamp schedule exact `query_len = 1` vs
            `query_len = 1 + K` without emitting intermediate `PIECEWISE` widths `{1, 2, 3}`!"""
            if draft_tokens_handler is None or not hasattr(draft_tokens_handler, "set_draft_tokens"):
                return False
            if getattr(draft_tokens_handler, "_unispec_gate_hooked", False):
                return True
            orig_set = draft_tokens_handler.set_draft_tokens
            spec_ref = self

            def _wrapped_set_draft_tokens(input_batch: Any, draft_tokens: torch.Tensor) -> None:
                if spec_ref._ssm_rollback_unsafe_clamped:
                    if not getattr(input_batch, "has_structured_output_reqs", False):
                        for req_id in input_batch.req_ids:
                            draft_tokens_handler._draft_tokens_by_req[req_id] = 0
                        return
                    orig_set(input_batch, draft_tokens[:, :0])
                    return

                gate_ks = spec_ref._last_binary_gate_k_per_req
                spec_ref._last_binary_gate_k_per_req = None
                is_capturing = draft_tokens.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
                if getattr(input_batch, "has_structured_output_reqs", False):
                    if gate_ks is not None and all(int(k) == 0 for k in gate_ks):
                        orig_set(input_batch, draft_tokens[:, :0])
                        return
                    orig_set(input_batch, draft_tokens.clamp(min=0))
                    return
                # P0: Never let `-1` abstentions (chunked prefill, slot overflow, alpha breaker, bypass,
                # knapsack, or dynamic burst) silently become bogus token ID `0` on CPU OR CUDA!
                if (
                    draft_tokens.ndim >= 2
                    and draft_tokens.numel() > 0
                    and not is_capturing
                    and (draft_tokens.device.type != "cuda" or int(torch.cuda.get_sync_debug_mode()) == 0)
                ):
                    spec_ref._v2_has_dynamic_k_gpu = False
                    if bool((draft_tokens < 0).any().item()):
                        valid_ks = (draft_tokens >= 0).sum(dim=1).to(dtype=torch.int32).tolist()
                        if gate_ks is not None and len(gate_ks) == len(valid_ks):
                            gate_ks = [min(int(g), int(v)) for g, v in zip(gate_ks, valid_ks)]
                        else:
                            gate_ks = valid_ks
                safe_dt = draft_tokens.clamp(min=0) if draft_tokens.ndim >= 2 else draft_tokens
                # Sanitize `req_states.draft_tokens` in-place so paths that bypass the scheduler
                # (e.g. vLLM `warmup_kernels` feeding `req_states.draft_tokens` directly into `embed_tokens`)
                # NEVER pass `-1` into `embed_tokens` while `dmap` still enforces exact `k_bin` widths!
                rs_ref = getattr(spec_ref, "req_states", None)
                rs_dt = getattr(rs_ref, "draft_tokens", None) if rs_ref is not None else None
                im_ib = getattr(input_batch, "idx_mapping", None)
                if isinstance(rs_dt, torch.Tensor) and isinstance(im_ib, torch.Tensor) and im_ib.numel() > 0:
                    idx_s = im_ib.to(device=rs_dt.device, dtype=torch.long)
                    v_lim = max(0, int(getattr(spec_ref, "_v2_vocab_lim", 0) or getattr(spec_ref, "vocab_size", 0) or 0) - 1)
                    if v_lim > 0:
                        rs_dt[idx_s] = rs_dt[idx_s].clamp(0, v_lim)
                    else:
                        rs_dt[idx_s] = rs_dt[idx_s].clamp(min=0)
                if (
                    gate_ks is not None
                    and len(gate_ks) == len(input_batch.req_ids)
                ):
                    max_w = int(safe_dt.shape[1]) if safe_dt.ndim >= 2 else 0
                    clamped_ks = [max(0, min(int(k), max_w)) for k in gate_ks]
                    if all(k == 0 for k in clamped_ks):
                        orig_set(input_batch, safe_dt[:, :0])
                    else:
                        orig_set(input_batch, safe_dt)
                    if hasattr(draft_tokens_handler, "_draft_tokens_by_req"):
                        dmap = draft_tokens_handler._draft_tokens_by_req
                        for req_id, k_bin in zip(input_batch.req_ids, clamped_ks):
                            cur_v = dmap.get(req_id)
                            if isinstance(cur_v, list) or hasattr(cur_v, "__getitem__"):
                                dmap[req_id] = cur_v[:k_bin]
                            else:
                                dmap[req_id] = k_bin
                    return
                orig_set(input_batch, safe_dt)

            draft_tokens_handler.set_draft_tokens = _wrapped_set_draft_tokens
            draft_tokens_handler._unispec_gate_hooked = True
            logger.info("UniSpec installed binary {0, K} / SSM-clamp DraftTokensHandler hook.")
            return True

        def on_target_model_loaded(
            self,
            target_model: Any,
            rejection_sampler: Any = None,
            runner: Any = None,
        ) -> None:
            """Invoked automatically by `register_unispec_plugin()` post-hook on `GPUModelRunner.load_model`
            BEFORE `determine_available_memory()` profiles KV-cache capacity."""
            self.target_model = target_model
            self._runner_ref = runner
            if self.use_runtime_v2:
                from unispec.engines.vllm_shim import VllmUniSpecShim
                from unispec.runtime import Core1DS2Config, ReplayConfig, RuntimeConfig

                model_cfg = getattr(self.vllm_config, "model_config", None) if self.vllm_config is not None else None
                hf_txt = getattr(model_cfg, "hf_text_config", None) if model_cfg is not None else None
                h_dim = int(getattr(hf_txt, "hidden_size", 0) or 0) or None
                tok = getattr(runner, "tokenizer", None) if runner is not None else None
                if tok is None and model_cfg is not None:
                    tok, _ = self._resolve_tokenizer_for_vllm_config()
                if self.runtime_v2_dynamic_burst:
                    k_n_cap = (
                        min(int(self.runtime_v2_k_neural), int(self.num_speculative_steps))
                        if self.runtime_v2_k_neural is not None
                        else min(4, int(self.num_speculative_steps))
                    )
                    k_cap_vals = (max(1, k_n_cap),)
                else:
                    k_cap_vals = tuple(sorted({1, 2, 3, int(self.num_speculative_steps)}))
                actual_taps = 1
                self._v2_multi_tap = None
                if self.runtime_v2_num_taps > 1 and target_model is not None and h_dim is not None and h_dim > 0:
                    from unispec.hooks.multilayer_tap import StaticMultiLayerTapBuffer

                    sched_cfg = getattr(self.vllm_config, "scheduler_config", None) if self.vllm_config is not None else None
                    max_bt = int(getattr(sched_cfg, "max_num_batched_tokens", 2048) or 2048)
                    tap_max_toks = (
                        int(self.runtime_v2_tap_max_tokens)
                        if self.runtime_v2_tap_max_tokens is not None
                        else max(2048, max_bt)
                    )
                    m_dtype = getattr(model_cfg, "dtype", torch.bfloat16) if model_cfg is not None else torch.bfloat16
                    if not isinstance(m_dtype, torch.dtype):
                        m_dtype = torch.bfloat16
                    tap_buf = StaticMultiLayerTapBuffer(
                        target_model,
                        hidden_size=h_dim,
                        max_tokens=tap_max_toks,
                        num_taps=self.runtime_v2_num_taps,
                        hf_text_config=hf_txt,
                        tap_layer_ids=self.runtime_v2_tap_layer_ids,
                        minimum_gap=self.runtime_v2_tap_minimum_gap,
                        tap_bias=self.runtime_v2_tap_bias,
                        device=self.device,
                        dtype=m_dtype,
                    )
                    if tap_buf.num_taps > 1:
                        self._v2_multi_tap = tap_buf
                        actual_taps = int(tap_buf.num_taps)
                    else:
                        tap_buf.remove()
                # Detect recurrent/hybrid target & vLLM CUDA-graph capture ceiling (#1292/#1326/#1365)
                is_recurrent_tgt = bool(
                    self._v2_multi_tap is not None and getattr(self._v2_multi_tap.plan, "has_recurrent_layers", False)
                )
                if not is_recurrent_tgt and target_model is not None and hasattr(target_model, "modules"):
                    try:
                        for _m in target_model.modules():
                            _cn = type(_m).__name__.lower()
                            if any(_t in _cn for _t in ("gateddeltanet", "shortconv", "mambamixer", "kimidelt", "linearattn")):
                                is_recurrent_tgt = True
                                break
                    except Exception:
                        pass
                comp_cfg = getattr(self.vllm_config, "compilation_config", None) if self.vllm_config is not None else None
                vllm_max_cg_cap: int | None = None
                vllm_cg_sizes: tuple[int, ...] | None = None
                if comp_cfg is not None:
                    cap_sz = getattr(comp_cfg, "max_cudagraph_capture_size", None)
                    cap_list = getattr(comp_cfg, "cudagraph_capture_sizes", None)
                    if cap_list:
                        vllm_cg_sizes = tuple(sorted(int(x) for x in cap_list if int(x) > 0))
                        vllm_max_cg_cap = int(max(vllm_cg_sizes))
                    elif cap_sz:
                        vllm_max_cg_cap = int(cap_sz)
                v2_moe_num_experts = int(
                    getattr(hf_txt, "num_experts", None)
                    or getattr(hf_txt, "num_local_experts", None)
                    or getattr(hf_txt, "n_routed_experts", None)
                    or 0
                ) if hf_txt is not None else 0
                v2_moe_top_k = int(
                    getattr(hf_txt, "num_experts_per_tok", None)
                    or getattr(hf_txt, "top_k", None)
                    or 0
                ) if hf_txt is not None else 0
                need_cg_cap = int(self.max_num_reqs) * (int(self.num_speculative_steps) + 1)
                if vllm_max_cg_cap is not None and vllm_max_cg_cap < need_cg_cap:
                    logger.warning(
                        "UniSpec vLLM CUDA-graph capture cap (%d) < max_num_seqs*(K+1) (%d): high-concurrency "
                        "verify/mixed-prefill steps will fall back to eager (Speculators #1292/#1365). "
                        "Use recommended_vllm_compilation_config(max_num_seqs=%d, num_speculative_tokens=%d).",
                        vllm_max_cg_cap,
                        need_cg_cap,
                        int(self.max_num_reqs),
                        int(self.num_speculative_steps),
                    )
                resolved_max_slots = max(
                    int(self.max_num_reqs),
                    int(self.runtime_v2_max_slots) if self.runtime_v2_max_slots is not None else 256,
                )
                if self.runtime_v2_graph_buckets is not None:
                    resolved_graph_buckets = self.runtime_v2_graph_buckets
                else:
                    # Auto-scale powers-of-2 CUDA graph buckets up to `max_draft_batch` (local 1..128 -> enterprise 1..512+)
                    gb_list: list[int] = []
                    cur_b = 1
                    cap_b = max(1, int(self.runtime_v2_max_draft_batch))
                    while cur_b < cap_b:
                        gb_list.append(cur_b)
                        cur_b *= 2
                    gb_list.append(cap_b)
                    resolved_graph_buckets = tuple(gb_list)
                resolved_vc_max_t = (
                    int(self.runtime_v2_verify_cost_max_t)
                    if self.runtime_v2_verify_cost_max_t is not None
                    else max(16, int(self.num_speculative_steps) + 1)
                )
                core_cfg_v2 = Core1DS2Config(
                    hot_vocab_size=int(self.runtime_v2_hot_vocab_size),
                    enable_parallel_head=bool(self.runtime_v2_enable_parallel_readout),
                    far_ctx_window=int(self.runtime_v2_far_ctx_window),
                )
                rcfg_kwargs: dict[str, Any] = {
                    "core": core_cfg_v2,
                    "profile": self.runtime_v2_profile,
                    "max_slots": resolved_max_slots,
                    "history_window": self.runtime_v2_history_window,
                    "prompt_s2_warmup_tokens": self.runtime_v2_prompt_s2_warmup_tokens,
                    "max_draft_batch": self.runtime_v2_max_draft_batch,
                    "graph_buckets": resolved_graph_buckets,
                    "enable_tier1": self.runtime_v2_enable_tier1,
                    "tier1_max_ngram": self.runtime_v2_tier1_max_ngram,
                    "num_taps": actual_taps,
                    "ctx_window": self.runtime_v2_ctx_window,
                    "tenant_isolation_mode": self.runtime_v2_tenant_isolation_mode,
                    "trusted_team_mode": self.runtime_v2_trusted_team_mode,
                    "max_lora_adapters": self.runtime_v2_max_lora_adapters,
                    "enable_prefill_ridge_warmstart": self.runtime_v2_enable_prefill_ridge_warmstart,
                    "enable_parallel_readout": self.runtime_v2_enable_parallel_readout,
                    "enable_two_scale_ctx": self.runtime_v2_enable_two_scale_ctx,
                    "enable_dash_carry": self.runtime_v2_enable_dash_carry,
                    "enable_dspruce_shortlist": self.runtime_v2_enable_dspruce_shortlist,
                    "enable_draft_bridge_chain": self.runtime_v2_enable_draft_bridge_chain,
                    "enable_speculate_or_learn": self.runtime_v2_enable_speculate_or_learn,
                    "enforce_sm_speculate_gate": self.runtime_v2_enforce_sm_speculate_gate,
                    "enable_parallel_agent_guard": self.runtime_v2_enable_parallel_agent_guard,
                    "fast_bypass_min_speedup": self.runtime_v2_fast_bypass_min_speedup,
                    "fast_bypass_probe_interval": self.runtime_v2_fast_bypass_probe_interval,
                    "fast_bypass_max_batch": self.runtime_v2_fast_bypass_max_batch,
                    "fast_bypass_long_ctx_threshold": self.runtime_v2_fast_bypass_long_ctx_threshold,
                    "enable_dynamic_copy_ramp": self.runtime_v2_dynamic_burst,
                    "copy_lookup_max": self.runtime_v2_copy_lookup_max,
                    "copy_lookup_min_match": self.runtime_v2_copy_lookup_min_match,
                    "copy_lookup_strong_match": self.runtime_v2_copy_lookup_strong_match,
                    "copy_lookup_strong_level": self.runtime_v2_copy_lookup_strong_level,
                    "copy_lookup_ramp": self.runtime_v2_copy_lookup_ramp,
                    "copy_lookup_max_match": self.runtime_v2_copy_lookup_max_match,
                    "enable_lazy_neural_flush": self.runtime_v2_lazy_flush,
                    "enable_verify_cost_k": self.runtime_v2_verify_cost_k,
                    "verify_cost_max_t": resolved_vc_max_t,
                    "draft_cost_ms": self.runtime_v2_draft_cost_ms,
                    "verify_conf_pow": self.runtime_v2_verify_conf_pow,
                    "is_recurrent_target": is_recurrent_tgt,
                    "max_cudagraph_capture_size": vllm_max_cg_cap,
                    "moe_num_experts": v2_moe_num_experts,
                    "moe_top_k": v2_moe_top_k,
                    "cudagraph_capture_sizes": vllm_cg_sizes,
                    "enable_lattice_reranker": self.runtime_v2_enable_lattice_reranker,
                    "lattice_candidate_topk": self.runtime_v2_lattice_candidate_topk,
                    "enable_roofline_guard": self.runtime_v2_enable_roofline_guard,
                    "roofline_margin": self.runtime_v2_roofline_margin,
                    "roofline_min_samples": self.runtime_v2_roofline_min_samples,
                    "roofline_probe_interval": self.runtime_v2_roofline_probe_interval,
                    "roofline_min_ema_count": self.runtime_v2_roofline_min_ema_count,
                    "use_native_cuda_batch": self.runtime_v2_use_native_cuda_batch,
                    "enable_cuda_graphs": self.runtime_v2_enable_cuda_graphs,
                    "eager_capture_on_mount": self.runtime_v2_eager_capture_on_mount,
                    "eager_capture_k": min(4, int(self.num_speculative_steps)) if self.runtime_v2_dynamic_burst else self.num_speculative_steps,
                    "eager_capture_k_values": k_cap_vals,
                    "enable_online_training": self.runtime_v2_enable_online_training,
                    "adapter_cache_dir": self.runtime_v2_adapter_cache_dir,
                    "replay": ReplayConfig(**self.runtime_v2_replay_opts),
                    "alpha_min": self.runtime_v2_alpha_min,
                    "probe_interval": self.runtime_v2_probe_interval,
                    "probe_k": self.runtime_v2_probe_k,
                    "enable_knapsack": self.runtime_v2_enable_knapsack,
                    "m_budget": self.runtime_v2_m_budget,
                    "knapsack_min_marginal_gain": self.runtime_v2_min_marginal_gain,
                    "moe_spare_ratio": self.runtime_v2_moe_spare_ratio,
                    "device": str(self.device),
                }
                if self.runtime_v2_lookup_steps is not None:
                    rcfg_kwargs["lookup_steps"] = self.runtime_v2_lookup_steps
                if self.runtime_v2_roofline_buckets is not None:
                    rcfg_kwargs["roofline_buckets"] = self.runtime_v2_roofline_buckets
                rcfg = RuntimeConfig(**rcfg_kwargs)
                self._v2_shim = VllmUniSpecShim(cfg=rcfg)
                self._v2_bypass_buf: torch.Tensor = torch.zeros(
                    (max(1, resolved_max_slots), max(1, int(self.num_speculative_steps))),
                    dtype=torch.long,
                    device=self.device,
                )
                self._v2_bypass_slices: dict[tuple[int, int], torch.Tensor] = {}
                self._v2_bypass_zero_ks: dict[int, list[int]] = {}
                self._v2_last_bypass_reason: str = "ok"
                self.last_dspruce_state: dict[str, torch.Tensor] | None = None
                self._v2_first_real_req_ema: int | None = None
                self._v2_warmed_rids: set[Any] = set()
                self._v2_prof_calls: int = 0
                self._v2_prof_obs_ms: float = 0.0
                self._v2_prof_prop_ms: float = 0.0
                self._v2_last_was_bypass: bool = False
                self._v2_dbg_n: int = 0
                self._v2_shadow_ctr: int = 0
                self._v2_debug: bool = os.environ.get("UNISPEC_DEBUG_V2") == "1"
                self._v2_pre_obs_cg_pool: dict[tuple[Any, ...], dict[str, Any]] = {}
                self._v2_pre_obs_fast_calls: int = 0
                self._v2_triton_scratch: dict[str, Any] = {}
                self._v2_triton_kernels: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
                par_cfg = getattr(self.vllm_config, "parallel_config", None) if self.vllm_config is not None else None
                tp_size_v2 = int(getattr(par_cfg, "tensor_parallel_size", 1) or 1)
                tp_pg_v2 = _resolve_tp_process_group(None, tp_size_v2)
                model_id_v2 = str(getattr(model_cfg, "model", "") or "") if model_cfg is not None else None
                _is_cuda_dev = self.device.type == "cuda" and torch.cuda.is_available()
                self._v2_mount_vram_before_mb = float(torch.cuda.memory_allocated(self.device)) / 1e6 if _is_cuda_dev else 0.0
                self._v2_shim.mount_from_vllm(
                    tok,
                    hidden_dim=h_dim,
                    num_taps=actual_taps,
                    ctx_window=self.runtime_v2_ctx_window,
                    tp_group=tp_pg_v2,
                    pretrained_ckpt=self.runtime_v2_ckpt,
                    adapter_path=self.runtime_v2_adapter,
                    model_id=model_id_v2,
                )
                self._v2_vocab_lim = (
                    len(self._v2_shim.runtime.vocab.vocab_bytes)
                    if self._v2_shim.runtime.vocab is not None
                    else int(getattr(self, "vocab_size", 0) or 0)
                )
                if runner is not None:
                    rs_v2 = getattr(runner, "rejection_sampler", None)
                    if rs_v2 is not None:
                        self.install_v2_rejection_sampler_hook(rs_v2)
                    dth_v2 = getattr(runner, "draft_tokens_handler", None)
                    if dth_v2 is not None:
                        self.install_draft_tokens_handler_hook(dth_v2)
                    # Pause AsyncAdapterTrainer across capture_model() and reset warmup noise right after
                    if hasattr(runner, "capture_model") and not getattr(runner, "_unispec_v2_cap_hooked", False):
                        orig_cap = runner.capture_model
                        shim_ref = self._v2_shim

                        def _wrapped_capture_model(*c_args: Any, **c_kwargs: Any) -> Any:
                            rt_c = shim_ref.runtime
                            prev_tr = rt_c.cfg.enable_online_training
                            rt_c.cfg.enable_online_training = False
                            rt_c._hud_paused = True
                            if rt_c.trainer is not None:
                                rt_c.trainer.wait_idle()
                            try:
                                return orig_cap(*c_args, **c_kwargs)
                            finally:
                                rt_c._hud_paused = False
                                if not (rt_c._auto_adapter_path is not None and rt_c._auto_adapter_path.exists()):
                                    shim_ref.reset_after_warmup()
                                else:
                                    shim_ref.slots.reset_all()
                                    shim_ref._last_proposed_k.zero_()
                                rt_c.cfg.enable_online_training = prev_tr

                        runner.capture_model = _wrapped_capture_model
                        runner._unispec_v2_cap_hooked = True
                self._v2_mount_vram_delta_mb = (
                    (float(torch.cuda.memory_allocated(self.device)) / 1e6 - self._v2_mount_vram_before_mb)
                    if _is_cuda_dev
                    else 0.0
                )
                if getattr(self, "_v2_stats_path", None):
                    try:
                        rt = self._v2_shim.runtime
                        p_raw = str(self._v2_stats_path)
                        if "{rank}" in p_raw:
                            p_out = Path(p_raw.format(rank=rt.tp_rank))
                        elif rt.tp_rank == 0:
                            p_out = Path(p_raw)
                        else:
                            p_base = Path(p_raw)
                            p_out = p_base.with_name(f"{p_base.stem}_rank{rt.tp_rank}{p_base.suffix}")
                        p_out.write_text(
                            json.dumps(
                                {
                                    "tp_rank": int(rt.tp_rank),
                                    "is_tp_master": bool(rt.is_tp_master),
                                    "mount_vram_delta_mb": round(float(self._v2_mount_vram_delta_mb), 2),
                                    "graph_capture_count": int(rt.graph_capture_count),
                                },
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                # Diagnostic audit of target embed_tokens (confirms runtime_v2 zero-weight CUDA-graph safety
                # even when target embed_tokens is quantized or CPU-offloaded!)
                _, emb_report_v2 = inspect_target_embedding_safety(target_model, expected_device=self.device)
                self._target_embedding_safety = emb_report_v2
                self._target_embed_cudagraph_safe = bool(emb_report_v2.get("legacy_embed_cudagraph_safe", False))
                self.stats["target_embedding_safety"] = dict(emb_report_v2)
                self.stats["multi_tenant_adapter_frozen"] = False
                self.stats["trusted_team_mode"] = bool(self.runtime_v2_trusted_team_mode)
                self.stats["max_lora_adapters"] = int(self.runtime_v2_max_lora_adapters)

                # P0: Run stateful SSM/GDN/ShortConv rollback safety audit on runtime_v2 BEFORE returning!
                is_safe_v2, unsafe_reasons_v2 = inspect_speculative_state_rollback_safety(
                    self.vllm_config,
                    target_model,
                    runner=runner,
                    num_speculative_tokens=self.num_speculative_steps,
                )
                self._ssm_unsafe_reasons = unsafe_reasons_v2
                self._ssm_rollback_unsafe_clamped = (not is_safe_v2) and (not self._allow_unverified_ssm_spec)
                self.stats["ssm_rollback_unsafe_clamped"] = self._ssm_rollback_unsafe_clamped
                self.stats["ssm_unsafe_reasons"] = list(unsafe_reasons_v2)
                if self._ssm_rollback_unsafe_clamped:
                    logger.warning(
                        "UniSpec runtime_v2 auto-clamping speculation to K=0 (`query_len=1`) to guarantee 100%% parity: %s",
                        "; ".join(unsafe_reasons_v2),
                    )
                elif not is_safe_v2:
                    logger.warning(
                        "UniSpec runtime_v2 running with UNISPEC_ALLOW_UNVERIFIED_SSM_SPEC=1 despite unsafe rollback state: %s",
                        "; ".join(unsafe_reasons_v2),
                    )
                logger.info(
                    "UniSpec runtime_v2 (1D_S2 zero-weight) mounted before profile_run (tp_rank=%d, master=%s, hidden_dim=%s, vram_delta=%.1f MB, graphs=%d, ssm_clamped=%s).",
                    self._v2_shim.runtime.tp_rank,
                    self._v2_shim.runtime.is_tp_master,
                    h_dim,
                    self._v2_mount_vram_delta_mb,
                    self._v2_shim.runtime.graph_capture_count,
                    self._ssm_rollback_unsafe_clamped,
                )
                return
            # Estimate target model weight bytes (dense + MoE routed), GDN fraction & hardware-gated
            # KV-cache bytes/token once at mount for (B, K, mean_L_kv) roofline physics.
            try:
                routed_weight_bytes = 0
                if target_model is not None and hasattr(target_model, "named_parameters"):
                    total_b = 0
                    for pname, p in target_model.named_parameters():
                        pb = int(p.numel()) * int(p.element_size())
                        total_b += pb
                        pl = pname.lower()
                        if ("expert" in pl or "moe" in pl) and ("shared_expert" not in pl) and ("gate" not in pl):
                            routed_weight_bytes += pb
                    self._model_weight_bytes = total_b
                elif target_model is not None and hasattr(target_model, "parameters"):
                    self._model_weight_bytes = sum(
                        int(p.numel()) * int(p.element_size()) for p in target_model.parameters()
                    )
                model_cfg = getattr(self.vllm_config, "model_config", None) if self.vllm_config is not None else None
                hf_txt = getattr(model_cfg, "hf_text_config", None) if model_cfg is not None else None
                quant_name = getattr(model_cfg, "quantization", None) if model_cfg is not None else None
                cache_cfg = getattr(self.vllm_config, "cache_config", None) if self.vllm_config is not None else None
                kv_dt = str(getattr(cache_cfg, "cache_dtype", "auto") or "auto").lower()
                cc = RooflineKSelector._detect_compute_capability(self.device)
                self._roofline = RooflineKSelector.from_hf_config(
                    hf_txt,
                    quantization=quant_name,
                    kv_cache_dtype=kv_dt,
                    model_weight_bytes=(int(self._model_weight_bytes) if self._model_weight_bytes else None),
                    routed_weight_bytes=(routed_weight_bytes if routed_weight_bytes > 0 else None),
                    compute_capability=cc,
                    device=self.device,
                    t_draft_ms=1.53,
                    t_draft_per_req_ms=0.203,
                )
                # Refine GDN layer fraction from live modules if hf_text_config omitted layer_types
                if self._roofline.gdn_layer_fraction <= 0.0 and target_model is not None and hasattr(target_model, "modules"):
                    n_gdn_mods = 0
                    for mod in target_model.modules():
                        cname = type(mod).__name__.lower()
                        if any(tag in cname for tag in ("gateddeltanet", "linearattn", "mambamixer", "kimidelt")):
                            n_gdn_mods += 1
                    n_tot_layers = int(getattr(hf_txt, "num_hidden_layers", 0) or 0) if hf_txt is not None else 0
                    if n_gdn_mods > 0 and n_tot_layers > 0:
                        self._roofline.gdn_layer_fraction = min(1.0, float(n_gdn_mods) / float(n_tot_layers))
                self._kv_bytes_per_token = int(self._roofline.kv_bytes_per_token)
                self.stats["roofline_num_experts"] = int(self._roofline.num_experts)
                self.stats["roofline_gdn_fraction"] = round(float(self._roofline.gdn_layer_fraction), 3)
                self.stats["roofline_fp8_kv_native"] = bool(self._roofline.is_fp8_kv and self._roofline.has_native_fp8)
                self.stats["roofline_recommended_k_max"] = int(
                    self._roofline.recommend_static_k_max(default_k_max=self.num_speculative_steps)
                )
            except Exception:
                pass
            needs_mount = (self.bh_bridge is None) if self.is_byte_horizon else (self.bridge is None)
            if self.enable_tier2 and needs_mount:
                mounted = self.mount_from_target_model(
                    target_model, force_probe_lm_head=self.force_probe_lm_head
                )
                if not mounted and self.vllm_config is not None:
                    self._try_mount_from_vllm_config()
                    self.attach_target_embed_weight(target_model)
            else:
                self.attach_target_embed_weight(target_model)
            if rejection_sampler is not None and self.shm_ring is not None:
                self.install_rejection_sampler_hook(rejection_sampler)

            # Generic kv_cache_spec + stateful-layer speculative rollback safety audit!
            is_safe, unsafe_reasons = inspect_speculative_state_rollback_safety(
                self.vllm_config,
                target_model,
                runner=runner,
                num_speculative_tokens=self.num_speculative_steps,
            )
            self._ssm_unsafe_reasons = unsafe_reasons
            self._ssm_rollback_unsafe_clamped = (not is_safe) and (not self._allow_unverified_ssm_spec)
            self.stats["ssm_rollback_unsafe_clamped"] = self._ssm_rollback_unsafe_clamped
            self.stats["ssm_unsafe_reasons"] = list(unsafe_reasons)
            if self._ssm_rollback_unsafe_clamped:
                logger.warning(
                    "UniSpec auto-clamping speculation to K=0 (`query_len=1`) to guarantee 100%% greedy parity: %s",
                    "; ".join(unsafe_reasons),
                )
            elif not is_safe:
                logger.warning(
                    "UniSpec running with UNISPEC_ALLOW_UNVERIFIED_SSM_SPEC=1 despite unsafe rollback state: %s",
                    "; ".join(unsafe_reasons),
                )

            if self.enable_tier2 and self.enable_online_byte_adapter and self.bh_header is not None and self.bh_automaton is not None:
                try:
                    self._ensure_online_byte_adapter()
                except Exception as exc:
                    logger.warning("UniSpec startup OnlineDecoderAdapter init failed: %s", exc)
            if self._oc_driver is not None and target_model is not None:
                try:
                    is_direct_emb_oc, emb_rep_oc = inspect_target_embedding_safety(
                        target_model, expected_device=self.device, require_direct_gpu_embed=True
                    )
                    self._target_embedding_safety = emb_rep_oc
                    self._target_embed_cudagraph_safe = bool(is_direct_emb_oc)
                    self.stats["target_embedding_safety"] = dict(emb_rep_oc)
                    emb_w_oc = self.target_embed_w if is_direct_emb_oc else None
                    if emb_w_oc is None and is_direct_emb_oc:
                        emb_leaf_oc = _extract_vllm_embed_leaf(target_model)
                        emb_w_oc = getattr(emb_leaf_oc, "weight", None) if emb_leaf_oc is not None else None
                    if emb_w_oc is None and is_direct_emb_oc and hasattr(target_model, "get_input_embeddings"):
                        emb_mod = target_model.get_input_embeddings()
                        emb_w_oc = getattr(emb_mod, "weight", None)
                    lm_leaf_oc = _extract_vllm_lm_head_leaf(target_model)
                    lm_w_oc = getattr(lm_leaf_oc, "weight", None) if lm_leaf_oc is not None else None
                    if lm_w_oc is None:
                        lm_w_oc = emb_w_oc
                    if emb_w_oc is not None and lm_w_oc is not None:
                        max_reqs_oc = int(getattr(getattr(self.vllm_config, "scheduler_config", None), "max_num_seqs", 64) or 64)
                        self._oc_driver.bind_target_weights(emb_w_oc, lm_w_oc, max_num_reqs=max_reqs_oc)
                        self.stats["online_causal_head_mounted"] = True
                        logger.info(
                            "UniSpec OnlineCausalVllmDriver mounted: V=%d, D=%d, max_reqs=%d, k_max=%d",
                            int(lm_w_oc.shape[0]),
                            int(lm_w_oc.shape[1]),
                            max_reqs_oc,
                            int(self.num_speculative_steps),
                        )
                    else:
                        logger.warning(
                            "UniSpec OnlineCausalVllmDriver mount skipped: embed_w=%s lm_w=%s on %s",
                            emb_w_oc is not None,
                            lm_w_oc is not None,
                            type(target_model).__name__,
                        )
                except Exception as exc:
                    logger.warning("UniSpec OnlineCausalVllmDriver mount failed: %s", exc)
            if runner is not None:
                dth = getattr(runner, "draft_tokens_handler", None)
                if dth is not None:
                    self.install_draft_tokens_handler_hook(dth)

        def _project_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
            """100% on-GPU canonical 512-d embedding lookup with `0 B` extra `e_up` VRAM at any TP:
              1. Unquantized `TP == 1` GPU: zero-copy `F.embedding` on `self.target_embed_w` -> `@ pi_emb.T`.
              2. Safe GPU `target_embed_module` (guarded against CPU-offloaded / quantized modules during
                 CUDA graph capture so H2D/D2H transfers NEVER occur inside capture!).
              3. Standalone GPU-resident detached fallback: `bridge.project_embed_gpu(token_ids)`."""
            assert self.bridge is not None
            if self.target_embed_w is not None and _devices_compatible(self.target_embed_w.device, self.device):
                return self.bridge.project_embed(self.target_embed_w, token_ids)
            if self.target_embed_module is not None and self._target_embed_cudagraph_safe:
                safe_ids = token_ids.to(device=self.device, dtype=torch.long).clamp(
                    0, max(0, self.bridge.vocab_size - 1)
                )
                raw = self.target_embed_module(safe_ids)
                if self.target_embed_scale != 1.0:
                    raw = raw / self.target_embed_scale
                return self.bridge.project_embed_rows(raw)
            return self.bridge.project_embed_gpu(token_ids)

        def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
            self.cudagraph_mode = cudagraph_mode

        def _project_bh_hidden(self, h_final: torch.Tensor, win_token_ids: torch.Tensor) -> torch.Tensor:
            """Whitened hidden projection (`whitened_pi_in` for v2, `whitened_ortho` for v1) with `0 B` `W_up`!"""
            assert self.bh_bridge is not None and self.bh_header is not None
            pi_in = self.bh_bridge["pi_in"]
            if self.bh_header.cfg.hidden_projection_mode == "whitened_pi_in":
                r2_arg = (
                    self.bh_bridge.get("r2_out")
                    if getattr(self.bh_header.cfg, "wiener_r2_scaling", False)
                    else None
                )
                proj = project_hidden_whitened_direct(h_final, pi_in=pi_in, r2_out=r2_arg)
                if self._bh_h_gamma != 1.0:
                    proj = (proj.float() * float(self._bh_h_gamma)).to(proj.dtype)
                return proj
            pi_out_unit = self.bh_bridge["pi_out_unit"]
            mu_lm = self.bh_bridge["mu_lm"]
            if self.bh_lm_weight_view is not None:
                return project_hidden_whitened_ortho_direct(
                    h_final,
                    win_token_ids,
                    pi_in=pi_in,
                    pi_out_unit=pi_out_unit,
                    mu_lm=mu_lm,
                    lm_head_weight=self.bh_lm_weight_view,
                )
            h_t = F.linear(h_final.to(pi_in.dtype), pi_in).float()
            v_lim = max(0, int(self.bh_bridge["vocab_size"]) - 1)
            safe_ids = win_token_ids.to(device=self.device, dtype=torch.long).clamp(0, v_lim)
            if self.bh_u_table is not None:
                u_win = F.embedding(safe_ids.clamp(0, self.bh_u_table.shape[0] - 1), self.bh_u_table).float()
            elif self.target_embed_module is not None and self._target_embed_cudagraph_safe:
                w_win = self.target_embed_module(safe_ids)
                if self.target_embed_scale != 1.0:
                    w_win = w_win / self.target_embed_scale
                u_win = ((w_win.to(pi_out_unit.dtype) - mu_lm) @ pi_out_unit).float()
            else:
                return F.rms_norm(h_t, (512,)).to(pi_in.dtype)
            dot = (h_t * u_win).sum(dim=-1, keepdim=True)
            n2 = (u_win * u_win).sum(dim=-1, keepdim=True) + 1e-6
            h_perp = h_t - (dot / n2) * u_win
            return F.rms_norm(h_perp, (512,)).to(pi_in.dtype)

        def _run_bh_forward_core(
            self,
            ring_b: torch.Tensor,
            ring_h: torch.Tensor,
            ring_m: torch.Tensor,
            latest_h: torch.Tensor,
            bonus_blen: torch.Tensor,
            bonus_ids: torch.Tensor,
            k_eff_cap: int,
            *,
            beam_width: int | None = None,
            horizon_bytes: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            assert self.bh_header is not None and self.bh_automaton is not None
            eff_bw = int(beam_width if beam_width is not None else self._resolved_beam_width)
            eff_h = int(horizon_bytes if horizon_bytes is not None else self.bh_header.cfg.horizon_bytes)
            # Gather exact `utf8_bytes(bonus_tok)` for boundary-preserving segmentation
            v_lim = max(0, int(self.bh_automaton.tok_to_bytes_len.shape[0]) - 1)
            safe_b = bonus_ids.to(device=self.device, dtype=torch.long).clamp(0, v_lim)
            pref_bytes = self.bh_automaton.tok_to_bytes_table[safe_b]
            pref_lens = self.bh_automaton.tok_to_bytes_len[safe_b]
            r2_val = float(self.bh_bridge.get("r2_out", 1.0)) if self.bh_bridge is not None else 0.0
            use_h = (r2_val >= 0.05) and (float(self._bh_h_gamma) > 0.0)
            draft_toks, gated_lens, tok_surv, _roll_b = self.bh_header.draft_target_tokens(
                self.bh_automaton,
                ring_bytes=ring_b,
                ring_h=ring_h if use_h else None,
                ring_h_mask=ring_m if use_h else None,
                latest_h=latest_h if use_h else None,
                bonus_byte_len=bonus_blen,
                k_max=k_eff_cap,
                fallback_tok_ids=bonus_ids,
                beam_width=eff_bw,
                horizon_bytes=eff_h,
                prefix_bytes=pref_bytes,
                prefix_lens=pref_lens,
                break_even_thresholds=None,
            )
            gate_open = ByteHorizonHeader.compute_binary_gate_open(
                tok_surv, k_max=k_eff_cap, break_even_gain=self.binary_gate_break_even_gain
            )
            prev_surv = torch.cat(
                [torch.ones((tok_surv.shape[0], 1), dtype=torch.float32, device=tok_surv.device), tok_surv[:, :-1]],
                dim=1,
            )
            cond_surv = (tok_surv / prev_surv.clamp(min=1e-6)).clamp(0.0, 1.0)
            k_ar = torch.arange(k_eff_cap, device=tok_surv.device).unsqueeze(0)
            # Penalty-safe distinct padding: pad short 1..K-1 drafts with distinct valid IDs
            # `(last_tok + 1 + offset) % V` instead of repeating `last_tok` so repetition_penalty
            # / frequency_penalty never bias verify slots 1..K-1 while preserving FULL CUDA graphs!
            draft_toks = penalty_safe_pad_token_ids(
                draft_toks, gated_lens, vocab_lim=max(2, int(self.bh_automaton.tok_to_bytes_len.shape[0]) - 1)
            )
            cond_surv = torch.where(k_ar < gated_lens.unsqueeze(1), cond_surv, torch.zeros_like(cond_surv))
            return draft_toks, gated_lens, cond_surv, gate_open

        def _run_fused_b1_bh(
            self,
            h_gather: torch.Tensor,
            tok_gather: torch.Tensor,
            win_tok_gather: torch.Tensor,
            num_new_toks: torch.Tensor,
            num_new_h: torch.Tensor,
            slots: torch.Tensor,
            bonus_ids: torch.Tensor,
            k_eff_cap: int,
            *,
            accumulate_stats: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            assert self.bh_ring is not None and self.bh_automaton is not None
            new_h = self._project_bh_hidden(h_gather, win_tok_gather)
            ring_b, ring_h, ring_m, latest_h, bonus_blen = self.bh_ring.push_and_gather_gpu(
                slots, tok_gather, num_new_toks, new_h, num_new_h, bonus_ids, self.bh_automaton
            )
            draft_toks, emit_lens, cond_surv, gate_open = self._run_bh_forward_core(
                ring_b, ring_h, ring_m, latest_h, bonus_blen, bonus_ids, k_eff_cap
            )
            if accumulate_stats:
                tl = emit_lens[:1].to(torch.int64).clamp(0, self.num_speculative_steps)
                self._gpu_t2_k_hist.scatter_add_(0, tl, self._gpu_ones_1)
                self._gpu_t2_conf_tokens.add_(tl)
                self._gpu_t2_trunc_zero.add_((tl == 0).to(torch.int64))
            return draft_toks, cond_surv, gate_open

        def _get_or_capture_fused_b1_bh_graph(self, k_eff_cap: int) -> _FusedB1ByteHorizonGraph | None:
            if (
                not self.enable_cudagraph
                or self.device.type != "cuda"
                or self.bh_header is None
                or self.bh_bridge is None
                or self.bh_automaton is None
                or self.bh_ring is None
            ):
                return None
            key = (int(k_eff_cap), id(self.bh_automaton))
            g = self._fused_b1_bh_graphs.get(key)
            if g is not None:
                return g
            try:
                saved_head = self.bh_ring.head[0].clone()
                saved_filled = self.bh_ring.filled[0].clone()
                saved_m = self.bh_ring.m_buf[0].clone()
                g = _FusedB1ByteHorizonGraph(
                    hidden_size=int(self.bh_bridge["hidden_size"]),
                    k_steps=k_eff_cap,
                    device=self.device,
                    max_push_toks=self._bh_max_push_toks,
                ).capture(self._run_fused_b1_bh)
                self.bh_ring.head[0].copy_(saved_head)
                self.bh_ring.filled[0].copy_(saved_filled)
                self.bh_ring.m_buf[0].copy_(saved_m)
                self._fused_b1_bh_graphs[key] = g
                return g
            except Exception as exc:
                logger.warning("UniSpec fused B=1 ByteHorizon graph fell back to split: %s", exc)
                return None

        def _get_or_capture_bh_graph(
            self, batch_size: int, k_eff_cap: int
        ) -> tuple[_BHHeaderGraphBucket | None, int | None]:
            if (
                not self.enable_cudagraph
                or self.device.type != "cuda"
                or self.bh_header is None
                or self.bh_automaton is None
            ):
                return None, None
            b_cap = _AFHeaderGraphPool.bucket_for(batch_size)
            if b_cap is None:
                return None, None
            key = (b_cap, int(k_eff_cap))
            g = self._bh_graph_buckets.get(key)
            if g is not None:
                return g, b_cap
            try:
                g = _BHHeaderGraphBucket(
                    batch_cap=b_cap,
                    k_steps=k_eff_cap,
                    ring_bytes=self.bh_header.cfg.ring_bytes,
                    device=self.device,
                ).capture(self._run_bh_forward_core)
                self._bh_graph_buckets[key] = g
                return g, b_cap
            except Exception as exc:
                logger.warning("UniSpec bucketed ByteHorizon graph fell back to eager: %s", exc)
                return None, None

        def capture(self) -> None:
            self._vllm_capture_done = True
            # Pre-capture roofline-active B in {1, 2, 4} CUDA graphs + fused B=1 graph!
            if self.is_byte_horizon:
                if (
                    self.enable_cudagraph
                    and self.enable_tier2
                    and self.device.type == "cuda"
                    and self.bh_header is not None
                    and self.bh_bridge is not None
                    and self.bh_automaton is not None
                ):
                    k_max = self.num_speculative_steps
                    if not self.enable_tier1:
                        self._get_or_capture_fused_b1_bh_graph(k_max)
                    for b_cap in (1, 2, 4):
                        if b_cap <= self.max_num_reqs and k_max > 0:
                            self._get_or_capture_bh_graph(b_cap, k_max)
                    for b_cap in _AFHeaderGraphPool.BUCKETS:
                        b_k = min(k_max, self.batch_scheduler.budget_for_batch(b_cap).k_max)
                        if b_cap <= self.max_num_reqs and b_k > 0:
                            self._get_or_capture_bh_graph(b_cap, b_k)
                return
            if (
                self.enable_cudagraph
                and self.enable_tier2
                and self.device.type == "cuda"
                and self.header is not None
                and self.bridge is not None
                and (self.target_embed_w is not None or self.target_embed_module is not None)
            ):
                k_max = self.num_speculative_steps
                if not self.enable_tier1:
                    self._get_or_capture_fused_b1_graph(k_max)
                for b_cap in _AFHeaderGraphPool.BUCKETS:
                    b_k = min(k_max, self.batch_scheduler.budget_for_batch(b_cap).k_max)
                    if b_cap <= self.max_num_reqs and b_k > 0:
                        self._get_or_capture_graph(b_cap, b_k)

        def _run_fused_b1_ring_and_af(
            self,
            h_gather: torch.Tensor,
            tok_gather: torch.Tensor,
            win_tok_gather: torch.Tensor,
            num_new: torch.Tensor,
            slots: torch.Tensor,
            bonus_ids: torch.Tensor,
            adapter_ids: torch.Tensor | None,
            k_eff_cap: int,
            *,
            accumulate_stats: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            assert self.bridge is not None and self.header is not None
            new_h = self.bridge.project_hidden(h_gather, win_token_ids=win_tok_gather)
            new_e = self._project_embed(tok_gather)
            new_blen = self.bridge.get_byte_lens(tok_gather)
            self.history_ring.push_direct_slots_gpu(slots, new_h, new_e, new_blen, num_new)
            ring_h, ring_e, ring_blen, ring_valid_mask = self.history_ring.gather_direct_slots_gpu(slots)
            af_out = self._run_af_forward_core(
                ring_h, ring_e, ring_blen, ring_valid_mask, bonus_ids, adapter_ids, k_eff_cap
            )
            if accumulate_stats:
                tl = af_out.truncated_lengths[:1].to(torch.int64).clamp(0, self.num_speculative_steps)
                self._gpu_t2_k_hist.scatter_add_(0, tl, self._gpu_ones_1)
                self._gpu_t2_conf_tokens.add_(tl)
                self._gpu_t2_trunc_zero.add_((tl == 0).to(torch.int64))
            return af_out.draft_tokens, af_out.cond_survival

        def _get_or_capture_fused_b1_graph(self, k_eff_cap: int) -> _FusedB1RingAFGraph | None:
            if not self.enable_cudagraph or self.device.type != "cuda" or self.bridge is None:
                return None
            embed_key = id(self.target_embed_w) if self.target_embed_w is not None else id(self.target_embed_module)
            key = (int(k_eff_cap), int(embed_key))
            g = self._fused_b1_graphs.get(key)
            if g is not None:
                return g
            try:
                # Snapshot ring slot 0 before warmup/capture so dummy capture never pollutes live state
                saved_cnt = self.history_ring.step_counts[0].clone()
                g = _FusedB1RingAFGraph(
                    hidden_size=self.bridge.target_hidden_size,
                    k_steps=k_eff_cap,
                    device=self.device,
                    has_slora=(self.slora_pool is not None),
                    default_adapter_slot=self.default_adapter_slot,
                ).capture(self._run_fused_b1_ring_and_af)
                self.history_ring.step_counts[0].copy_(saved_cnt)
                self._fused_b1_graphs[key] = g
                return g
            except Exception as exc:
                logger.warning("UniSpec fused B=1 ring+AF graph fell back to split graph: %s", exc)
                return None

        def load_model(self, target_model: Any) -> None:
            self.on_target_model_loaded(target_model)

        def _run_af_forward_core(
            self,
            ring_h: torch.Tensor,
            ring_e: torch.Tensor,
            ring_blen: torch.Tensor,
            ring_valid_mask: torch.Tensor,
            bonus_ids: torch.Tensor,
            adapter_ids: torch.Tensor | None,
            k_eff_cap: int,
        ) -> Any:
            assert self.header is not None and self.bridge is not None
            bonus_e = self._project_embed(bonus_ids)
            return self.header(
                self.bridge,
                ring_h=ring_h,
                ring_e=ring_e,
                ring_blen=ring_blen,
                bonus_e=bonus_e,
                bonus_token_ids=bonus_ids,
                num_steps=k_eff_cap,
                break_even_thresholds=self._thr_gpu[:k_eff_cap],
                k_max=k_eff_cap,
                adapter_ids=adapter_ids,
                slora_pool=self.slora_pool,
                ring_valid_mask=ring_valid_mask,
                mode="cluster",
            )

        def _get_or_capture_graph(
            self, batch_size: int, k_eff_cap: int
        ) -> tuple[_AFHeaderGraphBucket | None, int | None]:
            if not self.enable_cudagraph or self.device.type != "cuda":
                return None, None
            try:
                return self._graph_pool.get_or_capture(
                    batch_size=batch_size,
                    k_steps=k_eff_cap,
                    embed_key=(
                        id(self.target_embed_w)
                        if self.target_embed_w is not None
                        else id(self.target_embed_module)
                    ),
                    device=self.device,
                    has_slora=(self.slora_pool is not None),
                    default_adapter_slot=self.default_adapter_slot,
                    run_fn=self._run_af_forward_core,
                )
            except Exception as exc:
                logger.warning("UniSpec bucketed CUDA graph capture fell back to eager: %s", exc)
                self.enable_cudagraph = False
                return None, None

        def add_request(self, req_index: int, new_req_data: Any = None) -> None:
            """Bind or reset slot `req_index` in history ring & Rust Suffix tree."""
            idx = int(req_index)
            self.history_ring.clear_direct_slot(idx)
            if self.bh_ring is not None:
                self.bh_ring.clear_direct_slot(idx)
            self._req_ingested_len[idx] = 0
            if self.suffix_engine is not None:
                self.suffix_engine.clear_active(self.default_tenant_id, idx)
            req_id = getattr(new_req_data, "req_id", None) if new_req_data is not None else None
            if req_id is not None:
                self._req_id_to_index[str(req_id)] = idx

        def on_requests_finished(self, finished_req_ids: set[str]) -> None:
            """Promote finished request responses into tenant global suffix store & scrub ring."""
            if self._v2_shim is not None:
                if hasattr(self, "_v2_warmed_rids"):
                    for rid_f in finished_req_ids:
                        self._v2_warmed_rids.discard(rid_f)
                self._v2_shim.on_requests_finished_or_preempted(list(finished_req_ids))
                if getattr(self, "_v2_stats_path", None):
                    try:
                        rt = self._v2_shim.runtime
                        ema_c = int(rt.core.bridge.ema_count.item()) if (rt.core is not None and rt.core.bridge is not None) else 0
                        swaps = int(rt.trainer._swaps_applied) if rt.trainer is not None else 0
                        ingested = int(rt.trainer._total_ingested_cpu) if rt.trainer is not None else 0
                        alpha_e = float(rt.alpha_ema.item()) if rt.alpha_ema is not None else 1.0
                        p_raw = str(self._v2_stats_path)
                        if "{rank}" in p_raw:
                            p_out = Path(p_raw.format(rank=rt.tp_rank))
                        elif rt.tp_rank == 0:
                            p_out = Path(p_raw)
                        else:
                            p_base = Path(p_raw)
                            p_out = p_base.with_name(f"{p_base.stem}_rank{rt.tp_rank}{p_base.suffix}")
                        p_out.write_text(
                            json.dumps(
                                {
                                    "tp_rank": int(rt.tp_rank),
                                    "is_tp_master": bool(rt.is_tp_master),
                                    "first_real_req_ema_count": self._v2_first_real_req_ema,
                                    "ema_count": ema_c,
                                    "swaps_applied": swaps,
                                    "total_ingested": ingested,
                                    "graph_capture_count": int(rt.graph_capture_count),
                                    "mount_vram_delta_mb": round(float(getattr(self, "_v2_mount_vram_delta_mb", 0.0)), 2),
                                    "alpha_ema": round(alpha_e, 4),
                                    "prof_calls": int(getattr(self, "_v2_prof_calls", 0)),
                                    "avg_observe_ms": round(float(getattr(self, "_v2_prof_obs_ms", 0.0)) / max(1, int(getattr(self, "_v2_prof_calls", 0))), 3),
                                    "avg_propose_ms": round(float(getattr(self, "_v2_prof_prop_ms", 0.0)) / max(1, int(getattr(self, "_v2_prof_calls", 0))), 3),
                                },
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                return
            req_map = getattr(self.req_states, "req_id_to_index", None) if self.req_states is not None else None
            corpus_dirty = False
            adapter_feeds_this_cb = 0
            finished_slots_oc: list[int] = []
            for rid in sorted(finished_req_ids):
                req_index = self._req_id_to_index.pop(str(rid), None)
                if req_index is None and isinstance(req_map, dict):
                    req_index = req_map.get(rid)
                if req_index is None:
                    continue
                if not str(rid).startswith(("dummy", "__dummy", "warmup")):
                    finished_slots_oc.append(int(req_index))
                if self.gpu_suffix is not None and self.req_states is not None and not self.freeze_global_corpus and self.enable_tier1_corpus:
                    try:
                        lora_map_f = getattr(self._runner_ref, "_lora_id_by_req_id", None) if self._runner_ref is not None else None
                        lora_id_f = int(lora_map_f.get(rid, 0) or 0) if isinstance(lora_map_f, dict) else 0
                        tkey_f = composite_tenant_lora_key(self.default_tenant_id, lora_id_f)
                        seq_len_f = int(self.req_states.total_len.gpu[req_index].item())
                        if seq_len_f >= 4:
                            self.gpu_suffix.ingest_tokens_gpu(
                                self.req_states.all_token_ids.gpu[req_index, :seq_len_f], tkey_f
                            )
                            self._gpu_corpus_tokens += int(seq_len_f)
                        if (
                            adapter_feeds_this_cb < 2
                            and seq_len_f >= 12
                            and self.enable_online_byte_adapter
                            and self.bh_header is not None
                            and self.bh_automaton is not None
                        ):
                            self._feed_online_byte_adapter(
                                self.req_states.all_token_ids.gpu[req_index, :seq_len_f].detach().cpu().tolist(),
                                tenant_lora_key=tkey_f,
                            )
                            adapter_feeds_this_cb += 1
                    except Exception as exc:
                        logger.warning("UniSpec online adapter feed error: %s", exc)
                if self.gpu_suffix is None and self.suffix_engine is not None and self.req_states is not None:
                    if not self.freeze_global_corpus:
                        try:
                            seq_len = int(self.req_states.total_len.gpu[req_index].item())
                            if seq_len > 0:
                                toks = (
                                    self.req_states.all_token_ids.gpu[req_index, :seq_len]
                                    .detach()
                                    .cpu()
                                    .tolist()
                                )
                                self._tenant_corpus_tokens.extend(int(t) for t in toks if int(t) >= 0)
                                if len(self._tenant_corpus_tokens) > 200_000:
                                    self._tenant_corpus_tokens = self._tenant_corpus_tokens[-200_000:]
                                corpus_dirty = True
                        except Exception:
                            pass
                    self.suffix_engine.clear_active(self.default_tenant_id, req_index)
                self._req_ingested_len.pop(req_index, None)
                self._t2_cooldown.reset_slot(req_index)
                self.history_ring.clear_direct_slot(req_index)
                if self.bh_ring is not None:
                    self.bh_ring.clear_direct_slot(req_index)
            if corpus_dirty and self.suffix_engine is not None:
                self.suffix_engine.build_tenant_global(
                    self.default_tenant_id, self._tenant_corpus_tokens
                )
            if self._oc_driver is not None and finished_slots_oc and self._vllm_capture_done:
                try:
                    for s_f in finished_slots_oc:
                        if 0 <= int(s_f) < int(self._prev_oc_has_draft.shape[0]):
                            self._prev_oc_has_draft[int(s_f)] = False
                    oc_meta = self._oc_driver.on_requests_finished(
                        finished_slots_oc, k_graph_depth=max(1, int(self.num_speculative_steps))
                    )
                    if oc_meta is not None:
                        self.stats["online_causal_active"] = bool(oc_meta["active"])
                        self.stats["online_causal_val_top1"] = float(oc_meta["val_top1"])
                        self.stats["online_causal_chunks"] = int(oc_meta["chunks"])
                except Exception as exc:
                    logger.warning("UniSpec OnlineCausalVllmDriver train step warning: %s", exc)
            self._flush_stats()

        def _ensure_online_byte_adapter(self) -> None:
            """Pre-initialize `OnlineDecoderAdapter` + pre-fed UTF-8 manifold replay anchors ONCE at
            engine startup (eliminating ~450 ms lazy-init latency on the first completed request!)."""
            if self._online_session is not None or self.bh_header is None or self.bh_automaton is None:
                return
            from unispec.session import OnlineDecoderAdapter, UniSpecSession

            with torch.inference_mode(False):
                sess = UniSpecSession(
                    device=self.device,
                    dtype=torch.bfloat16,
                    enable_tier1=False,
                    enable_tier2=True,
                    enable_online_ridge=False,
                    enable_online_byte_adapter=True,
                )
                sess.header = self.bh_header
                sess.segmenter = self.bh_automaton
                sess._blen_np = self.bh_automaton.tok_to_bytes_len.detach().cpu().numpy()
                sess._btbl_np = self.bh_automaton.tok_to_bytes_table.detach().cpu().numpy()
                sess._base_byte_head_weight = self.bh_header.byte_head.weight.detach().clone()
                sess._base_byte_head_bias = (
                    self.bh_header.byte_head.bias.detach().clone()
                    if self.bh_header.byte_head.bias is not None
                    else None
                )
                sess._base_z_to_dec_weight = self.bh_header.z_to_dec.weight.detach().clone()
                sess._base_z_to_dec_bias = (
                    self.bh_header.z_to_dec.bias.detach().clone()
                    if self.bh_header.z_to_dec.bias is not None
                    else None
                )
                sess.byte_adapter = OnlineDecoderAdapter(
                    self.bh_header,
                    lr=sess.adapter_lr,
                ).to(self.device)
                # Pre-warm cuDNN GRU backward kernels ONCE at startup (~950 ms) and immediately reset
                # to exact cold base weights so the first live request batch has ZERO cuDNN backward stall!
                try:
                    R = int(self.bh_header.cfg.ring_bytes)
                    rb_w = torch.randint(32, 122, (16, R), dtype=torch.long, device=self.device)
                    bl_w = torch.full((16,), 4, dtype=torch.long, device=self.device)
                    tb_w = torch.randint(32, 122, (16, 16), dtype=torch.long, device=self.device)
                    sh_w, hi_w = self.bh_header.encode_frozen_slot_context(rb_w, None, None, None, bl_w, horizon_bytes=16)
                    sess.byte_adapter.update_from_slot_context(self.bh_header, sh_w, hi_w, rb_w, tb_w)
                    # Reset adapter back to bit-exact cold base weights & steps=0
                    sess.byte_adapter = OnlineDecoderAdapter(
                        self.bh_header,
                        lr=sess.adapter_lr,
                    ).to(self.device)
                except Exception:
                    pass
                sess.byte_adapter.eval()
                sess._mounted = True
                self._online_session = sess

        def _feed_online_byte_adapter(self, token_ids: list[int], *, tenant_lora_key: int = 1) -> None:
            """Delegate finished-request Tier-2 online adaptation to `UniSpecSession` with 0 us decode overhead.

            Automatically freezes global weight mutation whenever multiple `(tenant_id, lora_id)` keys
            or multi-LoRA configs share this engine (preventing cross-LoRA drift and acceptance-timing
            side-channels), and synchronizes weight `.copy_()` explicitly on the graph-replay CUDA stream.
            """
            if self.bh_header is None or self.bh_automaton is None:
                return
            tkey = int(tenant_lora_key)
            self._observed_adapter_keys.add(tkey)
            if len(self._observed_adapter_keys) > 1 and not self._multi_tenant_adapter_frozen:
                self._multi_tenant_adapter_frozen = True
                if self._online_session is not None:
                    replay_stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
                    self._online_session._multi_tenant_adapter_frozen = True
                    self._online_session.set_online_adapter_active(False, stream=replay_stream)
                self.stats["multi_tenant_adapter_frozen"] = True
            if self._multi_tenant_adapter_frozen:
                self.stats["multi_tenant_adapter_frozen"] = True
                return
            self._ensure_online_byte_adapter()
            assert self._online_session is not None
            clean_toks = [int(t) for t in token_ids if int(t) >= 0]
            if len(clean_toks) >= 12:
                with torch.inference_mode(False):
                    self._online_session._ingest_adapter_boundaries(clean_toks)
                if self._online_session.byte_adapter is not None:
                    self.stats["online_byte_adapter_steps"] = int(self._online_session.byte_adapter.steps)
                    self.stats["multi_tenant_adapter_frozen"] = False

        def reset_state(self) -> None:
            """Reset slotted anchor history, GPU suffix ring, & per-phase stats cleanly."""
            if self._v2_shim is not None:
                self._v2_shim.reset_after_warmup()
                if hasattr(self, "_v2_warmed_rids"):
                    self._v2_warmed_rids.clear()
                if hasattr(self, "_v2_pre_obs_cg_pool"):
                    self._v2_pre_obs_cg_pool.clear()
                self._v2_first_real_req_ema = None
                self._v2_last_was_bypass = False
                self._v2_last_step_ts = None
                self._v2_prev_step_b = 0
                self._v2_prev_step_k = 0
            self.history_ring.reset()

        def close(self) -> None:
            """Idempotently stop background threads and release runtime_v2 GPU/native pools."""
            if hasattr(self, "_v2_pre_obs_cg_pool"):
                self._v2_pre_obs_cg_pool.clear()
            if hasattr(self, "_v2_triton_scratch"):
                self._v2_triton_scratch.clear()
            if hasattr(self, "_v2_triton_kernels"):
                self._v2_triton_kernels.clear()
            if self._v2_shim is not None:
                try:
                    self._v2_shim.runtime.close()
                except Exception:
                    pass
            self._flush_stats()

        def _v2_fast_k0_return(self, num_reqs: int, max_k: int, reason_tag: str) -> torch.Tensor:
            self._v2_last_was_bypass = True
            self._v2_prev_step_b = num_reqs
            self._v2_prev_step_k = 0
            self._v2_last_bypass_reason = reason_tag
            zks = self._v2_bypass_zero_ks.get(num_reqs)
            if zks is None:
                zks = [0] * num_reqs
                if len(self._v2_bypass_zero_ks) < 256:
                    self._v2_bypass_zero_ks[num_reqs] = zks
            self._last_binary_gate_k_per_req = zks
            sl = self._v2_bypass_slices.get((num_reqs, max_k))
            if sl is not None:
                return sl
            buf = getattr(self, "_v2_bypass_buf", None)
            if buf is not None and buf.shape[0] >= num_reqs and buf.shape[1] >= max_k:
                sl = buf[:num_reqs, :max_k]
                if len(self._v2_bypass_slices) < 256:
                    self._v2_bypass_slices[(num_reqs, max_k)] = sl
                return sl
            return torch.zeros((num_reqs, max_k), dtype=torch.long, device=self.device)

        def set_kv_pressure(self, demoting: bool, *, k_cap: int | None = None) -> None:
            """`ManifoldKV` burst-demotion throttle hook: caps UniSpec burst depth `K` under KV demotion."""
            self._v2_kv_demotion_active = bool(demoting)
            if k_cap is not None:
                self._v2_kv_demotion_k_cap = max(0, int(k_cap))
            if self._v2_shim is not None:
                self._v2_shim.runtime.set_kv_pressure(demoting, k_cap=k_cap)
            if self.bh_ring is not None:
                self.bh_ring.reset()
            if self.gpu_suffix is not None:
                self.gpu_suffix.reset_corpus()
            self._gpu_corpus_tokens = 0
            self._live_tau_ema = 1.50
            self._prev_comp_by_slot.clear()
            self._req_id_to_index.clear()
            self._req_ingested_len.clear()
            self._t2_cooldown.reset_all()
            self._init_stats()
            self._flush_stats()

        def _flush_stats(self) -> None:
            if not self.stats_json_path:
                return
            try:
                hist_cpu = self._gpu_t2_k_hist.detach().cpu().tolist()
                conf_toks = int(self._gpu_t2_conf_tokens.detach().cpu().item())
                trunc_zero = int(self._gpu_t2_trunc_zero.detach().cpu().item())
                out = dict(self.stats)
                out["tier2_confident_tokens_diag"] = conf_toks
                out["tier2_truncated_zero_diag"] = trunc_zero
                out["tier2_k_hist_diag"] = {str(k): int(hist_cpu[k]) for k in range(len(hist_cpu))}
                # Legacy key alias for backward-compatible dashboards while explicitly distinguishing diag vs verified
                out["tier2_k_hist"] = out["tier2_k_hist_diag"]
                t2_h = max(1, int(out["tier2_hits"]))
                out["mean_tier2_confident_k_diag"] = (
                    round(float(conf_toks) / t2_h, 4) if out["tier2_hits"] > 0 else 0.0
                )
                out["mean_tier2_verified_k"] = (
                    round(float(out["tier2_verified_tokens"]) / t2_h, 4) if out["tier2_hits"] > 0 else 0.0
                )
                if self._oc_driver is not None:
                    oc_t1_p = int(self._gpu_oc_t1_proposed.detach().cpu().item())
                    oc_t1_a = int(self._gpu_oc_t1_accepted.detach().cpu().item())
                    oc_t2_p = int(self._gpu_oc_t2b_proposed.detach().cpu().item())
                    oc_t2_a = int(self._gpu_oc_t2b_accepted.detach().cpu().item())
                    oc_t1_k1p = int(self._gpu_oc_t1_k1_proposed.detach().cpu().item())
                    oc_t1_k1a = int(self._gpu_oc_t1_k1_accepted.detach().cpu().item())
                    oc_t2_k1p = int(self._gpu_oc_t2b_k1_proposed.detach().cpu().item())
                    oc_t2_k1a = int(self._gpu_oc_t2b_k1_accepted.detach().cpu().item())
                    out["oc_t1_slots_proposed"] = oc_t1_p
                    out["oc_t1_slots_accepted"] = oc_t1_a
                    out["oc_t1_slot_acc_rate"] = round(float(oc_t1_a) / max(1, oc_t1_p), 4) if oc_t1_p > 0 else 0.0
                    out["oc_t1_k1_proposed"] = oc_t1_k1p
                    out["oc_t1_k1_accepted"] = oc_t1_k1a
                    out["oc_t1_k1_acc_rate"] = round(float(oc_t1_k1a) / max(1, oc_t1_k1p), 4) if oc_t1_k1p > 0 else 0.0
                    out["oc_t2b_slots_proposed"] = oc_t2_p
                    out["oc_t2b_slots_accepted"] = oc_t2_a
                    out["oc_t2b_slot_acc_rate"] = round(float(oc_t2_a) / max(1, oc_t2_p), 4) if oc_t2_p > 0 else 0.0
                    out["oc_t2b_k1_proposed"] = oc_t2_k1p
                    out["oc_t2b_k1_accepted"] = oc_t2_k1a
                    out["oc_t2b_k1_acc_rate"] = round(float(oc_t2_k1a) / max(1, oc_t2_k1p), 4) if oc_t2_k1p > 0 else 0.0
                p = Path(self.stats_json_path)
                tmp = p.parent / f"{p.name}.tmp.{os.getpid()}"
                tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
                os.replace(str(tmp), str(p))
            except OSError:
                pass

        @torch.inference_mode()
        def _return_safe_drafts(
            self, num_reqs: int, max_k: int, *, zero_fill: bool = False
        ) -> torch.Tensor:
            """Return an isolated non-negative draft tensor `[num_reqs, max_k]`.

            Upstream vLLM V1 (`model_runner.py:2395`) mutates the returned `draft_tokens`
            in-place with `-1` whenever `num_spec_tokens < self.num_speculative_steps`
            (e.g. `BatchRooflineScheduler` `B >= 3 -> K = 0`). Returning a raw view of
            `self.drafts` would poison `self.drafts` with `-1` and crash `embed_tokens`
            on the next early-return step (`structured_output`, `ewma_cooldown`, etc.)."""
            if zero_fill:
                return torch.zeros((num_reqs, max_k), dtype=self.drafts.dtype, device=self.device)
            return self.drafts[:num_reqs, :max_k].clamp(min=0).clone()

        def _propose_byte_horizon(
            self,
            *,
            input_batch: Any,
            last_hidden_states: torch.Tensor,
            num_sampled: torch.Tensor | None,
            num_rejected: torch.Tensor | None,
            idx_mapping: torch.Tensor,
            last_tok_vec: torch.Tensor,
            vocab_lim: int,
            num_reqs: int,
            k_eff_cap: int,
            max_k: int,
            budget: Any,
        ) -> torch.Tensor:
            """Zero-W_up Byte-Horizon (`byte_horizon_v1`) `propose()` path (Tier-1 Rust + Tier-2 BH-Header)."""
            # Helper to gather right-aligned 64-token byte stream & 8-token hidden states lazily on GPU
            def _gather_bh_inputs(
                idx_m: torch.Tensor,
                bonus_v: torch.Tensor,
                batch_rows: torch.Tensor | None = None,
            ):
                q_loc = input_batch.query_start_loc.to(torch.long)
                if batch_rows is None:
                    n_r = int(idx_m.shape[0])
                    s0, s1 = q_loc[:n_r], q_loc[1 : n_r + 1]
                    n_rej = (
                        num_rejected[:n_r].to(torch.long)
                        if num_rejected is not None
                        else torch.zeros(n_r, dtype=torch.long, device=self.device)
                    )
                    has_s = (num_sampled[:n_r] > 0) if num_sampled is not None else None
                else:
                    s0, s1 = q_loc[batch_rows], q_loc[batch_rows + 1]
                    n_rej = (
                        num_rejected[batch_rows].to(torch.long)
                        if num_rejected is not None
                        else torch.zeros(batch_rows.shape[0], dtype=torch.long, device=self.device)
                    )
                    has_s = (num_sampled[batch_rows] > 0) if num_sampled is not None else None
                span = (s1 - s0 - n_rej).clamp(min=1)
                L_h = span.clamp(max=8)
                max_t = self._bh_max_push_toks
                L_tok = span.clamp(max=max_t)
                if has_s is not None:
                    L_h = torch.where(has_s, L_h, torch.zeros_like(L_h))
                    L_tok = torch.where(has_s, L_tok, torch.zeros_like(L_tok))
                offset_h = (self._ring_pos - (8 - L_h).unsqueeze(1)).clamp(min=0)
                h_idx = ((s0 + span - L_h).unsqueeze(1) + offset_h).clamp(
                    0, max(0, last_hidden_states.shape[0] - 1)
                )
                h_gather = last_hidden_states[h_idx]  # [B_sub, 8, d_T]
                all_tok_gpu = self.req_states.all_token_ids.gpu
                max_col = max(0, all_tok_gpu.shape[1] - 1)
                seq_lens = self.req_states.total_len.gpu[idx_m].to(torch.long)
                # Backfill trailing 256B (up to 64 tokens) on un-throttle / stale probe / fresh slot (`filled == 0`)
                # from vLLM's GPU `all_token_ids` (< 5 us on transition, zero steady-state cost, 0 D2H syncs!)
                if self.bh_ring is not None:
                    empty_ring = self.bh_ring.filled[idx_m] == 0
                    backfill_t = (seq_lens - 1).clamp(min=0, max=max_t)
                    L_tok = torch.where(empty_ring, torch.maximum(L_tok, backfill_t), L_tok)
                tok_end = torch.maximum(L_tok, seq_lens - 1)
                offset_t = (self._bh_tok_pos - (max_t - L_tok).unsqueeze(1)).clamp(min=0)
                tok_col = ((tok_end - L_tok).unsqueeze(1) + offset_t).clamp(0, max_col)
                tok_gather = all_tok_gpu[idx_m.unsqueeze(1), tok_col].to(torch.long).clamp(0, vocab_lim)
                win_col = (tok_col[:, -8:] + 1).clamp(0, max_col)
                win_tok_gather = all_tok_gpu[idx_m.unsqueeze(1), win_col].to(torch.long).clamp(0, vocab_lim)
                win_tok_gather[:, -1] = bonus_v
                return h_gather, tok_gather, win_tok_gather, L_tok, L_h

            def _clear_stale_bh_slots(slots_cpu: Sequence[int]) -> None:
                if self.bh_ring is None:
                    return
                stale = [s for s in slots_cpu if s in self._t2_cooldown.stale_ring_slots]
                if stale:
                    for s in stale:
                        self._t2_cooldown.stale_ring_slots.discard(s)
                    # Zeros head, filled, m_buf (no stale shifted ring_h anchors!) & latest_h
                    # so _gather_bh_inputs immediately backfills exact 256B + fresh latest_h!
                    self.bh_ring.clear_direct_slots_gpu(
                        torch.tensor(stale, dtype=torch.long, device=self.device)
                    )

            bh_ready = (
                self.enable_tier2
                and budget.allow_neural
                and self.bh_header is not None
                and self.bh_bridge is not None
                and self.bh_automaton is not None
                and self.bh_ring is not None
                and self.req_states is not None
            )

            # 0. Zero-sync CPU EWMA cooldown observation (sync & async_scheduling FIFO + post-trim q + slot-reuse reset)
            idx_np = getattr(input_batch, "idx_mapping_np", None)
            if idx_np is not None:
                req_indices = [int(x) for x in idx_np[:num_reqs]]
            else:
                req_indices = idx_mapping.detach().cpu().tolist()
            req_ids_l = list(getattr(input_batch, "req_ids", ()))
            comp_np = getattr(self.req_states, "num_computed_tokens_np", None) if self.req_states is not None else None
            comp_toks_cpu = [
                int(comp_np[r_i]) if (comp_np is not None and 0 <= r_i < len(comp_np)) else 0
                for r_i in req_indices
            ]
            # Zero-sync live tau EMA from CPU `num_computed_tokens_np` deltas (feeds RooflineKSelector!)
            for b_i, r_i in enumerate(req_indices):
                rid = str(req_ids_l[b_i]) if b_i < len(req_ids_l) else str(r_i)
                cur_c = comp_toks_cpu[b_i]
                prev_pair = self._prev_comp_by_slot.get(r_i)
                if prev_pair is not None and prev_pair[0] == rid and cur_c > prev_pair[1]:
                    step_tau = cur_c - prev_pair[1]
                    if 1 <= step_tau <= max_k + 1:
                        self._live_tau_ema = 0.92 * self._live_tau_ema + 0.08 * float(step_tau)
                self._prev_comp_by_slot[r_i] = (rid, cur_c)
            # Post-trim draft token counts actually verified on this step (`num_draft_tokens_per_req` from vLLM V1)
            ndraft_np = getattr(input_batch, "num_draft_tokens_per_req", None)
            if self._enable_ewma_cooldown:
                for b_i, r_i in enumerate(req_indices):
                    rid = str(req_ids_l[b_i]) if b_i < len(req_ids_l) else None
                    q_act = (
                        int(ndraft_np[b_i]) + 1
                        if (ndraft_np is not None and b_i < len(ndraft_np))
                        else None
                    )
                    self._t2_cooldown.observe_step(r_i, rid, comp_toks_cpu[b_i], actual_q_verified=q_act)

            # Skip mid-chunked-prefill steps cleanly: do not fire SlottedByteHorizonRing until final prefill chunk!
            is_pref_np = getattr(input_batch, "is_prefilling_np", None)
            if is_pref_np is not None and num_reqs > 0 and all(bool(is_pref_np[b_i]) for b_i in range(min(num_reqs, len(is_pref_np)))):
                for r_i in req_indices:
                    self._t2_cooldown.mark_ring_stale(r_i)
                self._last_binary_gate_k_per_req = [0] * num_reqs
                return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)

            # One-shot paired-KL gamma* in {0.0, 0.5, 1.0} calibration on the very first prefill (span >= 12)
            # BEFORE locking into CUDA graphs (~10-15 ms once, 0 ms steady-state, guarantees real_h >= zero_h!).
            if (
                not self._bh_h_gamma_calibrated
                and bh_ready
                and self.bh_header is not None
                and self.bh_bridge is not None
                and self.bh_automaton is not None
                and self.req_states is not None
                and float(self.bh_bridge.get("r2_out", 0.0)) >= 0.05
            ):
                q_loc_c = input_batch.query_start_loc[: num_reqs + 1].detach().cpu().tolist()
                for b_c in range(num_reqs):
                    s0_c, s1_c = int(q_loc_c[b_c]), int(q_loc_c[b_c + 1])
                    span_c = s1_c - s0_c
                    if span_c >= 12 and s1_c <= int(last_hidden_states.shape[0]):
                        r_c = req_indices[b_c]
                        L_cal = min(64, span_c)
                        h_cal_raw = last_hidden_states[s1_c - L_cal : s1_c]
                        # Project with unscaled gamma=1.0 Wiener pi_in
                        saved_g = self._bh_h_gamma
                        self._bh_h_gamma = 1.0
                        try:
                            # `all_token_ids[tot_c - 1]` is the newly sampled bonus token produced BY `h_cal_raw[-1]`;
                            # align `tok_cal` 1-to-1 with the prefill input span ending at `tot_c - 1`!
                            tot_c = int(self.req_states.total_len.gpu[r_c].item())
                            prefill_end = max(L_cal, tot_c - 1)
                            tok_cal = self.req_states.all_token_ids.gpu[r_c, prefill_end - L_cal : prefill_end].to(torch.long)
                            h_cal_proj = self._project_bh_hidden(h_cal_raw, tok_cal)
                            tgt_next = None
                            if self.bh_lm_weight_view is not None:
                                # Exact on-policy target greedy next token argmax(h_t @ W_lm^T)
                                tgt_next = F.linear(
                                    h_cal_raw.to(self.bh_lm_weight_view.dtype), self.bh_lm_weight_view
                                ).argmax(dim=-1)
                            best_g, losses_g = self.bh_header.calibrate_h_gamma_paired_kl(
                                self.bh_automaton,
                                token_ids=tok_cal,
                                projected_h=h_cal_proj,
                                target_next_ids=tgt_next,
                            )
                            self._bh_h_gamma = float(best_g)
                            self._bh_h_gamma_losses = losses_g
                            self._bh_h_gamma_calibrated = True
                            self.stats["bh_h_gamma"] = self._bh_h_gamma
                            self.stats["bh_h_gamma_calibrated"] = True
                            self.stats["bh_h_gamma_losses"] = {str(k): round(v, 5) for k, v in losses_g.items()}
                            if self._bh_h_gamma != saved_g:
                                self._fused_b1_bh_graphs.clear()
                                self._bh_graph_buckets.clear()
                            logger.info(
                                "UniSpec paired-KL calibration locked bh_h_gamma=%.2f (losses=%s)",
                                self._bh_h_gamma,
                                self.stats["bh_h_gamma_losses"],
                            )
                        except Exception as exc:
                            self._bh_h_gamma = saved_g
                            self._bh_h_gamma_calibrated = True
                            logger.debug("UniSpec paired-KL calibration skipped: %s", exc)
                        break

            # 0.5 ZERO-SYNC GPU-RESIDENT TRITON TIER-1 + FUSED TIER-2 HYBRID PATH (0 `.cpu()` syncs!)
            if (
                self.enable_tier1
                and budget.allow_suffix
                and self.gpu_suffix is not None
                and self.req_states is not None
            ):
                lora_mapping = getattr(self._runner_ref, "_lora_id_by_req_id", None) if self._runner_ref is not None else None
                if not isinstance(lora_mapping, dict) and self._runner_ref is not None:
                    _ls_t1 = getattr(self._runner_ref, "lora_state", None)
                    _ls_reqs_t1 = getattr(_ls_t1, "lora_requests", None) if _ls_t1 is not None else None
                    if isinstance(_ls_reqs_t1, dict) and _ls_reqs_t1:
                        lora_mapping = {
                            k: int(getattr(v, "lora_int_id", 0) or 0) for k, v in _ls_reqs_t1.items()
                        }
                if isinstance(lora_mapping, dict) and lora_mapping:
                    t1_keys_list = [
                        composite_tenant_lora_key(
                            self.default_tenant_id,
                            int(lora_mapping.get(req_ids_l[b_l], 0) or 0) if b_l < len(req_ids_l) else 0,
                        )
                        for b_l in range(num_reqs)
                    ]
                    t1_keys_arg: torch.Tensor | int = (
                        t1_keys_list[0]
                        if all(k == t1_keys_list[0] for k in t1_keys_list)
                        else torch.tensor(t1_keys_list, dtype=torch.int64, device=self.device)
                    )
                else:
                    t1_keys_arg = self.default_tenant_id

                t1_drafts, t1_valid, t1_match = self.gpu_suffix.propose_gpu(
                    self.req_states.all_token_ids.gpu,
                    self.req_states.total_len.gpu,
                    idx_mapping,
                    k_steps=k_eff_cap,
                    vocab_lim=vocab_lim,
                    tenant_lora_keys=t1_keys_arg,
                    use_corpus=self.enable_tier1_corpus,
                )
                k_ar_gpu = self._k_ar_i32[:, :k_eff_cap]
                t1_has_valid = k_ar_gpu < t1_valid.unsqueeze(1)

                # Case A: Tier-1-Only (`enable_tier2=False` or Roofline `tier1_only`): 100% GPU, ~25 us, 0 D2H syncs!
                if not bh_ready:
                    self.stats["tier1_hits"] += num_reqs
                    self._last_binary_gate_k_per_req = None
                    self.drafts[:num_reqs, :k_eff_cap] = t1_drafts
                    return self._return_safe_drafts(num_reqs, max_k)

                # Case B: Full Hybrid (GPU Tier-1 + Fused B=1 / Bucketed Tier-2 ByteHorizon, ZERO host syncs!)
                # Confidence-aware GPU blend:
                #   - Multi-token suffix match (`t1_match >= 2`): Tier-1 exact suffix always wins.
                #   - Single-token suffix match (`t1_match == 1`): Tier-1 wins when ByteHorizon survival
                #     confidence is uncertain (`cond_surv < 0.45`, e.g. CJK/prose/boilerplate), while
                #     ByteHorizon wins on high-confidence structured syntax (`swe_code`)!
                if num_reqs == 1:
                    r0 = req_indices[0]
                    if self._enable_ewma_cooldown and self._t2_cooldown.is_in_cooldown(r0):
                        self._t2_cooldown.consume_skip(r0)
                        self._t2_cooldown.record_step_action(r0, comp_toks_cpu[0], q_submitted=1, tier2_opened=False)
                        self._last_binary_gate_k_per_req = [0]
                        self.stats["ewma_cooldown_skips"] += 1
                        self.stats["binary_gate_closed_steps"] += 1
                        return self._return_safe_drafts(1, max_k, zero_fill=True)
                    fg = self._get_or_capture_fused_b1_bh_graph(k_eff_cap)
                    if fg is not None:
                        _clear_stale_bh_slots((r0,))
                        h_g, tok_g, win_g, L_tok, L_h = _gather_bh_inputs(idx_mapping, last_tok_vec)
                        t2_drafts, cond_surv, gate_open = fg.replay(
                            h_g, tok_g, win_g, L_tok, L_h, idx_mapping, last_tok_vec
                        )
                        t2_clamped = t2_drafts[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                        cs_k = cond_surv[:, :k_eff_cap].float()
                        # Pure zero-sync GPU probability arbitration: pick Tier-1 iff E[tau_T1] > E[tau_T2]
                        t1_m_f = t1_match.float()
                        p_t1 = torch.where(t1_match >= 2, t1_m_f / (t1_m_f + 1.0), torch.zeros_like(t1_m_f))
                        e_t1 = 1.0 + (torch.pow(p_t1.unsqueeze(1), k_ar_gpu.float() + 1.0) * t1_has_valid.float()).sum(dim=1)
                        e_t2 = 1.0 + torch.cumprod(cs_k, dim=1).sum(dim=1)
                        use_t1_mask = (e_t1 > e_t2).unsqueeze(1) & t1_has_valid
                        self.drafts[:1, :k_eff_cap] = torch.where(use_t1_mask, t1_drafts, t2_clamped)
                        self.draft_token_confidence_probs[idx_mapping, :k_eff_cap] = cs_k
                        self._last_binary_gate_k_per_req = (
                            [k_eff_cap] if (k_eff_cap < max_k or self._enable_ewma_cooldown) else None
                        )
                        if self._enable_ewma_cooldown:
                            self._t2_cooldown.record_step_action(
                                r0, comp_toks_cpu[0], q_submitted=(1 + k_eff_cap), tier2_opened=True
                            )
                        self.stats["tier2_verified_tokens"] += k_eff_cap
                        self.stats["cuda_graph_replays"] += 1
                        self.stats["cuda_graph_replays_by_bucket"]["1"] = (
                            self.stats["cuda_graph_replays_by_bucket"].get("1", 0) + 1
                        )
                        self.stats["tier2_hits"] += 1
                        return self._return_safe_drafts(1, max_k)

                # Multi-request (B >= 2) or eager fallback: bucketed CUDA graph + zero-sync GPU Tier-1 blend!
                assert self.bh_ring is not None and self.bh_automaton is not None
                _clear_stale_bh_slots(req_indices)
                h_g, tok_g, win_g, L_tok, L_h = _gather_bh_inputs(idx_mapping, last_tok_vec)
                new_h = self._project_bh_hidden(h_g, win_g)
                ring_b, ring_h, ring_m, latest_h, bonus_blen = self.bh_ring.push_and_gather_gpu(
                    idx_mapping, tok_g, L_tok, new_h, L_h, last_tok_vec, self.bh_automaton
                )
                g, b_cap = self._get_or_capture_bh_graph(num_reqs, k_eff_cap)
                if g is not None and b_cap is not None:
                    t2_drafts, emit_lens, cond_surv, gate_open = g.replay(
                        ring_b, ring_h, ring_m, latest_h, bonus_blen, last_tok_vec
                    )
                    self.stats["cuda_graph_replays"] += 1
                    bk = str(b_cap)
                    self.stats["cuda_graph_replays_by_bucket"][bk] = (
                        self.stats["cuda_graph_replays_by_bucket"].get(bk, 0) + 1
                    )
                else:
                    eff_h, eff_bw = ByteHorizonHeader.select_adaptive_horizon_and_beam(
                        ring_b,
                        default_beam_width=self._resolved_beam_width,
                        max_horizon_bytes=int(self.bh_header.horizon_queries.shape[1]),
                        ascii_horizon_bytes=int(self.bh_header.cfg.horizon_bytes),
                    )
                    t2_drafts, emit_lens, cond_surv, gate_open = self._run_bh_forward_core(
                        ring_b, ring_h, ring_m, latest_h, bonus_blen, last_tok_vec, k_eff_cap,
                        beam_width=eff_bw, horizon_bytes=eff_h,
                    )
                t2_clamped = t2_drafts[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                cs_k = cond_surv[:, :k_eff_cap].float()
                # Pure zero-sync GPU probability arbitration: pick Tier-1 iff E[tau_T1] > E[tau_T2]
                t1_m_f = t1_match.float()
                p_t1 = torch.where(t1_match >= 2, t1_m_f / (t1_m_f + 1.0), torch.zeros_like(t1_m_f))
                e_t1 = 1.0 + (torch.pow(p_t1.unsqueeze(1), k_ar_gpu.float() + 1.0) * t1_has_valid.float()).sum(dim=1)
                e_t2 = 1.0 + torch.cumprod(cs_k, dim=1).sum(dim=1)
                use_t1_mask = (e_t1 > e_t2).unsqueeze(1) & t1_has_valid
                self.drafts[:num_reqs, :k_eff_cap] = torch.where(use_t1_mask, t1_drafts, t2_clamped)
                self.draft_token_confidence_probs[idx_mapping, :k_eff_cap] = cs_k
                self.stats["tier2_hits"] += num_reqs
                self.stats["tier2_verified_tokens"] += num_reqs * k_eff_cap
                self._last_binary_gate_k_per_req = (
                    [k_eff_cap] * num_reqs if (k_eff_cap < max_k or self._enable_ewma_cooldown) else None
                )
                if self._enable_ewma_cooldown:
                    for b_i, r_i in enumerate(req_indices):
                        self._t2_cooldown.record_step_action(
                            r_i, comp_toks_cpu[b_i], q_submitted=(1 + k_eff_cap), tier2_opened=True
                        )
                return self._return_safe_drafts(num_reqs, max_k)

            # 1. ULTRA-FAST FUSED B=1 TIER-2-ONLY BYTE-HORIZON GRAPH (1 CUDA graph replay!)
            if (
                num_reqs == 1
                and bh_ready
                and (not self.enable_tier1 or self.suffix_engine is None or not budget.allow_suffix)
            ):
                r0 = req_indices[0]
                if self._enable_ewma_cooldown and self._t2_cooldown.is_in_cooldown(r0):
                    self._t2_cooldown.consume_skip(r0)
                    self._t2_cooldown.record_step_action(r0, comp_toks_cpu[0], q_submitted=1, tier2_opened=False)
                    self._last_binary_gate_k_per_req = [0]
                    self.stats["ewma_cooldown_skips"] += 1
                    self.stats["binary_gate_closed_steps"] += 1
                    return self._return_safe_drafts(1, max_k, zero_fill=True)
                fg = self._get_or_capture_fused_b1_bh_graph(k_eff_cap)
                if fg is not None:
                    _clear_stale_bh_slots((r0,))
                    h_g, tok_g, win_g, L_tok, L_h = _gather_bh_inputs(idx_mapping, last_tok_vec)
                    draft_toks, cond_surv, gate_open = fg.replay(
                        h_g, tok_g, win_g, L_tok, L_h, idx_mapping, last_tok_vec
                    )
                    self.drafts[:1, :k_eff_cap] = draft_toks[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                    self.draft_token_confidence_probs[idx_mapping, :k_eff_cap] = cond_surv[:, :k_eff_cap].float()
                    if self.enable_binary_gate:
                        is_open = bool(gate_open[0].item())
                        self._last_binary_gate_k_per_req = [k_eff_cap if is_open else 0]
                        if self._enable_ewma_cooldown:
                            self._t2_cooldown.record_step_action(
                                r0,
                                comp_toks_cpu[0],
                                q_submitted=(1 + k_eff_cap) if is_open else 1,
                                tier2_opened=is_open,
                                tier2_gate_closed=(not is_open),
                            )
                        if is_open:
                            self.stats["binary_gate_open_steps"] += 1
                            self.stats["tier2_verified_tokens"] += k_eff_cap
                        else:
                            self.stats["binary_gate_closed_steps"] += 1
                    else:
                        self._last_binary_gate_k_per_req = (
                            [k_eff_cap] if (k_eff_cap < max_k or self._enable_ewma_cooldown) else None
                        )
                        if self._enable_ewma_cooldown:
                            self._t2_cooldown.record_step_action(
                                r0, comp_toks_cpu[0], q_submitted=(1 + k_eff_cap), tier2_opened=True
                            )
                        self.stats["tier2_verified_tokens"] += k_eff_cap
                    self.stats["cuda_graph_replays"] += 1
                    self.stats["cuda_graph_replays_by_bucket"]["1"] = (
                        self.stats["cuda_graph_replays_by_bucket"].get("1", 0) + 1
                    )
                    self.stats["tier2_hits"] += 1
                    return self._return_safe_drafts(1, max_k)

            # 2. Tier-2-Only fast path (bucketed B={1,2,4} CUDA graph + lazy W_proj + binary {0, K} gate)
            if not self.enable_tier1 or self.suffix_engine is None or not budget.allow_suffix:
                if bh_ready:
                    if self._enable_ewma_cooldown and all(
                        self._t2_cooldown.is_in_cooldown(r_i) for r_i in req_indices
                    ):
                        for b_i, r_i in enumerate(req_indices):
                            self._t2_cooldown.consume_skip(r_i)
                            self._t2_cooldown.record_step_action(
                                r_i, comp_toks_cpu[b_i], q_submitted=1, tier2_opened=False
                            )
                        self._last_binary_gate_k_per_req = [0] * num_reqs
                        self.stats["ewma_cooldown_skips"] += num_reqs
                        self.stats["binary_gate_closed_steps"] += num_reqs
                        return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)
                    assert self.bh_ring is not None and self.bh_automaton is not None
                    _clear_stale_bh_slots(req_indices)
                    h_g, tok_g, win_g, L_tok, L_h = _gather_bh_inputs(idx_mapping, last_tok_vec)
                    new_h = self._project_bh_hidden(h_g, win_g)
                    ring_b, ring_h, ring_m, latest_h, bonus_blen = self.bh_ring.push_and_gather_gpu(
                        idx_mapping, tok_g, L_tok, new_h, L_h, last_tok_vec, self.bh_automaton
                    )
                    g, b_cap = self._get_or_capture_bh_graph(num_reqs, k_eff_cap)
                    if g is not None and b_cap is not None:
                        draft_toks, emit_lens, cond_surv, gate_open = g.replay(
                            ring_b, ring_h, ring_m, latest_h, bonus_blen, last_tok_vec
                        )
                        self.stats["cuda_graph_replays"] += 1
                        bk = str(b_cap)
                        self.stats["cuda_graph_replays_by_bucket"][bk] = (
                            self.stats["cuda_graph_replays_by_bucket"].get(bk, 0) + 1
                        )
                    else:
                        eff_h, eff_bw = ByteHorizonHeader.select_adaptive_horizon_and_beam(
                            ring_b,
                            default_beam_width=self._resolved_beam_width,
                            max_horizon_bytes=int(self.bh_header.horizon_queries.shape[1]),
                            ascii_horizon_bytes=int(self.bh_header.cfg.horizon_bytes),
                        )
                        draft_toks, emit_lens, cond_surv, gate_open = self._run_bh_forward_core(
                            ring_b,
                            ring_h,
                            ring_m,
                            latest_h,
                            bonus_blen,
                            last_tok_vec,
                            k_eff_cap,
                            beam_width=eff_bw,
                            horizon_bytes=eff_h,
                        )
                    self.drafts[:num_reqs, :k_eff_cap] = draft_toks[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                    self.draft_token_confidence_probs[idx_mapping, :k_eff_cap] = cond_surv[:, :k_eff_cap].float()
                    tl = emit_lens.to(torch.int64).clamp(0, self.num_speculative_steps)
                    self._gpu_t2_k_hist.scatter_add_(
                        0, tl, self._gpu_ones_1 if num_reqs == 1 else torch.ones_like(tl)
                    )
                    self._gpu_t2_conf_tokens.add_(tl.sum())
                    self._gpu_t2_trunc_zero.add_((tl == 0).to(torch.int64).sum())
                    self.stats["tier2_hits"] += num_reqs
                    if self.enable_binary_gate:
                        open_list = gate_open.detach().cpu().tolist()
                        n_open = sum(1 for ok in open_list if ok)
                        # Batch-uniform {0, K} gating when B > 1 so vLLM V1 never sees mixed query_lens!
                        batch_open = (n_open * 2 >= num_reqs) if num_reqs > 1 else bool(n_open > 0)
                        k_batch = k_eff_cap if batch_open else 0
                        self._last_binary_gate_k_per_req = [k_batch] * num_reqs
                        if self._enable_ewma_cooldown:
                            for b_i, r_i in enumerate(req_indices):
                                self._t2_cooldown.record_step_action(
                                    r_i,
                                    comp_toks_cpu[b_i],
                                    q_submitted=(1 + k_batch),
                                    tier2_opened=batch_open,
                                    tier2_gate_closed=(not batch_open),
                                )
                        if batch_open:
                            self.stats["binary_gate_open_steps"] += num_reqs
                            self.stats["tier2_verified_tokens"] += num_reqs * k_eff_cap
                        else:
                            self.stats["binary_gate_closed_steps"] += num_reqs
                    else:
                        self._last_binary_gate_k_per_req = (
                    [k_eff_cap] * num_reqs if (k_eff_cap < max_k or self._enable_ewma_cooldown) else None
                )
                        if self._enable_ewma_cooldown:
                            for b_i, r_i in enumerate(req_indices):
                                self._t2_cooldown.record_step_action(
                                    r_i, comp_toks_cpu[b_i], q_submitted=(1 + k_eff_cap), tier2_opened=True
                                )
                        self.stats["tier2_verified_tokens"] += num_reqs * k_eff_cap
                return self._return_safe_drafts(num_reqs, max_k)

            # 3. Tier-1 Rust TenantSuffixEngine + LAZY Tier-2 ByteHorizon fallback (zero W_proj on Tier-1 hits or EWMA skips!)
            seq_lens_cpu = (
                self.req_states.total_len.gpu[idx_mapping].detach().cpu().tolist()
                if self.req_states is not None
                else [0] * num_reqs
            )

            # Resolve per-request composite `(tenant_id, lora_int_id)` keys for strict Tier-1 isolation
            lora_ids_by_row: list[int] = [0] * num_reqs
            lora_mapping = getattr(self._runner_ref, "_lora_id_by_req_id", None) if self._runner_ref is not None else None
            if not isinstance(lora_mapping, dict) and self._runner_ref is not None:
                _ls_t2 = getattr(self._runner_ref, "lora_state", None)
                _ls_reqs_t2 = getattr(_ls_t2, "lora_requests", None) if _ls_t2 is not None else None
                if isinstance(_ls_reqs_t2, dict) and _ls_reqs_t2:
                    lora_mapping = {
                        k: int(getattr(v, "lora_int_id", 0) or 0) for k, v in _ls_reqs_t2.items()
                    }
            if isinstance(lora_mapping, dict):
                for b_l in range(num_reqs):
                    rid_l = req_ids_l[b_l] if b_l < len(req_ids_l) else None
                    if rid_l is not None and rid_l in lora_mapping:
                        lora_ids_by_row[b_l] = int(lora_mapping[rid_l] or 0)

            tier1_batch_rows: list[int] = []
            tier2_batch_rows: list[int] = []
            tier2_req_indices: list[int] = []
            for b, req_idx in enumerate(req_indices):
                hit_tier1 = False
                t1_key = composite_tenant_lora_key(self.default_tenant_id, lora_ids_by_row[b])
                if self.req_states is not None:
                    seq_len = int(seq_lens_cpu[b])
                    prev_len = self._req_ingested_len.get(req_idx, 0)
                    if seq_len >= 2 or seq_len > prev_len:
                        tail_start = max(0, seq_len - 64)
                        fetch_start = min(prev_len, tail_start) if seq_len > prev_len else tail_start
                        span_toks = (
                            self.req_states.all_token_ids.gpu[req_idx, fetch_start:seq_len]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        if seq_len > prev_len:
                            delta_off = prev_len - fetch_start
                            delta = span_toks[delta_off:]
                            if prev_len == 0:
                                self.suffix_engine.update_active(t1_key, req_idx, delta)
                            else:
                                self.suffix_engine.append_active(t1_key, req_idx, delta)
                            self._req_ingested_len[req_idx] = seq_len
                        if seq_len >= 2:
                            tail = span_toks[tail_start - fetch_start :]
                            prop = self.suffix_engine.propose(
                                t1_key, req_idx, tail, k_eff_cap, self.tau_suffix
                            )
                            is_shallow_global = (
                                int(prop.source) == 2 and int(prop.match_len) < self.min_global_match_len
                            )
                            if (
                                not is_shallow_global
                                and prop.confidence >= self.tau_suffix
                                and len(prop.draft_tokens) > 0
                            ):
                                k_eff = min(len(prop.draft_tokens), k_eff_cap)
                                t1_toks = [max(0, min(vocab_lim, int(t))) for t in prop.draft_tokens[:k_eff]]
                                # Penalty-safe distinct padding on short 1..K-1 Tier-1 suffix drafts -> uniform q=1+K!
                                if k_eff < k_eff_cap:
                                    anchor_t1 = t1_toks[-1]
                                    mod_v = max(2, vocab_lim)
                                    for pad_i in range(1, k_eff_cap - k_eff + 1):
                                        t1_toks.append((anchor_t1 + pad_i) % mod_v)
                                self.drafts[b, :k_eff_cap] = torch.tensor(
                                    t1_toks,
                                    dtype=torch.int64,
                                    device=self.device,
                                )
                                self.draft_token_confidence_probs[req_idx, :k_eff] = float(prop.confidence)
                                self.stats["tier1_hits"] += 1
                                if int(prop.source) == 2:
                                    self.stats["tier1_global_hits"] += 1
                                else:
                                    self.stats["tier1_active_hits"] += 1
                                self.stats["tier1_tokens"] += k_eff
                                hit_tier1 = True
                if hit_tier1:
                    tier1_batch_rows.append(b)
                    # Skip W_proj + bh_ring push on Tier-1 hits; backfill lazily on next Tier-2 miss!
                    self._t2_cooldown.mark_ring_stale(req_idx)
                else:
                    tier2_batch_rows.append(b)
                    tier2_req_indices.append(req_idx)

            n_t1_hits = len(tier1_batch_rows)
            gate_ks = [k_eff_cap] * num_reqs
            if tier2_batch_rows and bh_ready:
                # Batch-uniform pre-drafter EWMA probe cooldown:
                # Skip W_proj + ByteHorizon ONLY when n_t1_hits == 0 AND all Tier-2 requests are in cooldown
                # (preserves B=2 uniform_decode when a Tier-1 hit coexists with a cooled-down peer!).
                if (
                    self._enable_ewma_cooldown
                    and n_t1_hits == 0
                    and all(self._t2_cooldown.is_in_cooldown(r_i) for r_i in tier2_req_indices)
                ):
                    for b_i, r_i in zip(tier2_batch_rows, tier2_req_indices):
                        self._t2_cooldown.consume_skip(r_i)
                        self._t2_cooldown.record_step_action(
                            r_i, comp_toks_cpu[b_i], q_submitted=1, tier2_opened=False
                        )
                    self._last_binary_gate_k_per_req = [0] * num_reqs
                    self.stats["ewma_cooldown_skips"] += len(tier2_req_indices)
                    self.stats["binary_gate_closed_steps"] += len(tier2_req_indices)
                    return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)

                assert self.bh_ring is not None and self.bh_automaton is not None
                _clear_stale_bh_slots(tier2_req_indices)
                t2_rows = torch.tensor(tier2_batch_rows, dtype=torch.long, device=self.device)
                t2_slots = torch.tensor(tier2_req_indices, dtype=torch.long, device=self.device)
                t2_bonus = last_tok_vec[t2_rows]
                n_t2 = len(tier2_batch_rows)
                # LAZY @ W_proj + bh_ring push strictly on active Tier-2 rows!
                h_g, tok_g, win_g, L_tok, L_h = _gather_bh_inputs(
                    t2_slots, t2_bonus, batch_rows=None if n_t2 == num_reqs else t2_rows
                )
                new_h = self._project_bh_hidden(h_g, win_g)
                ring_b, ring_h, ring_m, latest_h, bonus_blen = self.bh_ring.push_and_gather_gpu(
                    t2_slots, tok_g, L_tok, new_h, L_h, t2_bonus, self.bh_automaton
                )
                g, b_cap = self._get_or_capture_bh_graph(n_t2, k_eff_cap)
                if g is not None and b_cap is not None:
                    draft_toks, emit_lens, cond_surv, gate_open = g.replay(
                        ring_b, ring_h, ring_m, latest_h, bonus_blen, t2_bonus
                    )
                    self.stats["cuda_graph_replays"] += 1
                    bk = str(b_cap)
                    self.stats["cuda_graph_replays_by_bucket"][bk] = (
                        self.stats["cuda_graph_replays_by_bucket"].get(bk, 0) + 1
                    )
                else:
                    eff_h, eff_bw = ByteHorizonHeader.select_adaptive_horizon_and_beam(
                        ring_b,
                        default_beam_width=self._resolved_beam_width,
                        max_horizon_bytes=int(self.bh_header.horizon_queries.shape[1]),
                        ascii_horizon_bytes=int(self.bh_header.cfg.horizon_bytes),
                    )
                    draft_toks, emit_lens, cond_surv, gate_open = self._run_bh_forward_core(
                        ring_b,
                        ring_h,
                        ring_m,
                        latest_h,
                        bonus_blen,
                        t2_bonus,
                        k_eff_cap,
                        beam_width=eff_bw,
                        horizon_bytes=eff_h,
                    )
                self.drafts[t2_rows, :k_eff_cap] = draft_toks[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                self.draft_token_confidence_probs[t2_slots, :k_eff_cap] = cond_surv[:, :k_eff_cap].float()
                tl = emit_lens.to(torch.int64).clamp(0, self.num_speculative_steps)
                self._gpu_t2_k_hist.scatter_add_(0, tl, torch.ones_like(tl))
                self._gpu_t2_conf_tokens.add_(tl.sum())
                self._gpu_t2_trunc_zero.add_((tl == 0).to(torch.int64).sum())
                self.stats["tier2_hits"] += n_t2
                if self.enable_binary_gate:
                    open_list = gate_open.detach().cpu().tolist()
                    n_open_total = n_t1_hits + sum(1 for ok in open_list if ok)
                    # Batch-uniform {0, K} gating when B > 1 so vLLM V1 never sees mixed query_lens!
                    batch_open = (n_open_total * 2 >= num_reqs) if num_reqs > 1 else bool(n_open_total > 0)
                    k_batch = k_eff_cap if batch_open else 0
                    gate_ks = [k_batch] * num_reqs
                    if self._enable_ewma_cooldown:
                        for b_i, r_i in zip(tier2_batch_rows, tier2_req_indices):
                            self._t2_cooldown.record_step_action(
                                r_i,
                                comp_toks_cpu[b_i],
                                q_submitted=(1 + k_batch),
                                tier2_opened=batch_open,
                                tier2_gate_closed=(not batch_open),
                            )
                        for b_i in tier1_batch_rows:
                            # Tier-1 hit: keep FIFO q_t exact for async settlement, NEVER credit Tier-2 EWMA!
                            self._t2_cooldown.record_step_action(
                                req_indices[b_i], comp_toks_cpu[b_i], q_submitted=(1 + k_batch), tier2_opened=False
                            )
                    if batch_open:
                        self.stats["binary_gate_open_steps"] += n_t2
                        self.stats["tier2_verified_tokens"] += n_t2 * k_eff_cap
                    else:
                        self.stats["binary_gate_closed_steps"] += n_t2
                else:
                    if self._enable_ewma_cooldown:
                        for b_i, r_i in zip(tier2_batch_rows, tier2_req_indices):
                            self._t2_cooldown.record_step_action(
                                r_i, comp_toks_cpu[b_i], q_submitted=(1 + k_eff_cap), tier2_opened=True
                            )
                        for b_i in tier1_batch_rows:
                            self._t2_cooldown.record_step_action(
                                req_indices[b_i], comp_toks_cpu[b_i], q_submitted=(1 + k_eff_cap), tier2_opened=False
                            )
                    self.stats["tier2_verified_tokens"] += n_t2 * k_eff_cap
            elif tier2_batch_rows and not bh_ready:
                gate_ks = [0] * num_reqs
            elif self._enable_ewma_cooldown:
                # 100% Tier-1 suffix hits across batch: record q_t for async FIFO, never credit Tier-2 EWMA!
                for b_i in tier1_batch_rows:
                    self._t2_cooldown.record_step_action(
                        req_indices[b_i], comp_toks_cpu[b_i], q_submitted=(1 + k_eff_cap), tier2_opened=False
                    )

            self._last_binary_gate_k_per_req = gate_ks if (self.enable_binary_gate or self._enable_ewma_cooldown) else None
            return self._return_safe_drafts(num_reqs, max_k)

        @torch.inference_mode()
        def propose(
            self,
            input_batch: Any,
            attn_metadata: Any = None,
            slot_mappings: Any = None,
            last_hidden_states: torch.Tensor | None = None,
            aux_hidden_states: list[torch.Tensor] | None = None,
            num_sampled: torch.Tensor | None = None,
            num_rejected: torch.Tensor | None = None,
            last_sampled: torch.Tensor | None = None,
            next_prefill_tokens: torch.Tensor | None = None,
            temperature: torch.Tensor | None = None,
            seeds: torch.Tensor | None = None,
            dp_sync_state: Any = None,
            dummy_run: bool = False,
            skip_attn_for_dummy_run: bool = False,
            mm_inputs: Any = None,
            is_profile: bool = False,
            num_speculative_tokens: int | None = None,
        ) -> torch.Tensor:
            num_reqs = int(getattr(input_batch, "num_reqs", 1))
            max_k = self.num_speculative_steps
            k_steps = int(num_speculative_tokens if num_speculative_tokens is not None else max_k)
            k_steps = max(0, min(k_steps, max_k))
            # vLLM always assigns the returned tensor into `req_states.draft_tokens[idx_mapping]`
            # which has static width `self.num_speculative_steps` (and slices `[:, :num_spec_tokens]`
            # itself). Always return shape `[num_reqs, self.num_speculative_steps]`!
            if dummy_run or is_profile or num_reqs <= 0 or last_hidden_states is None:
                if self._v2_shim is not None and self._v2_shim.runtime.trainer is not None:
                    self._v2_shim.runtime.trainer.wait_idle()
                return self._return_safe_drafts(max(0, num_reqs), max_k, zero_fill=True)

            if self._v2_shim is not None:
                # P0: Enforce stateful SSM rollback safety AND structured-output guards inside runtime_v2!
                if self._ssm_rollback_unsafe_clamped:
                    self._last_binary_gate_k_per_req = [0] * num_reqs
                    return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)
                if bool(getattr(input_batch, "has_structured_output_reqs", False)):
                    self.stats["structured_output_clamped_steps"] = (
                        int(self.stats.get("structured_output_clamped_steps", 0)) + 1
                    )
                    self._last_binary_gate_k_per_req = [0] * num_reqs
                    return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)

                rt_now = self._v2_shim.runtime
                now_ts = time.perf_counter()
                n_tok_no_spec_cur = int(getattr(input_batch, "num_tokens_no_spec", 0) or 0)
                n_pf_fast = n_tok_no_spec_cur - num_reqs if n_tok_no_spec_cur > num_reqs else 0
                cur_is_prefill = n_pf_fast > 0

                # O(1) live step-cost telemetry update (skipped on repeated consecutive bypasses for <15 us p95!)
                prev_ts = self._v2_last_step_ts
                prev_b = self._v2_prev_step_b
                prev_k = self._v2_prev_step_k
                if prev_ts is not None and prev_b > 0 and (prev_k > 0 or not self._v2_last_was_bypass):
                    dt_ms = (now_ts - prev_ts) * 1000.0
                    if 0.05 <= dt_ms <= 2000.0:
                        prev_pf = bool(getattr(self, "_v2_prev_step_prefill", False))
                        prev_tot = int(getattr(self, "_v2_prev_step_tokens", prev_b * (prev_k + 1)))
                        ns_cpu_rf = getattr(input_batch, "num_sampled_tokens_cpu", None)
                        if prev_k > 0 and ns_cpu_rf is not None and len(ns_cpu_rf) >= prev_b:
                            tot_comm = int(sum(int(ns_cpu_rf[i]) for i in range(prev_b)))
                        elif prev_k > 0 and num_sampled is not None and num_sampled.device.type == "cpu" and num_sampled.numel() >= prev_b:
                            tot_comm = int(num_sampled[:prev_b].sum().item())
                        else:
                            tot_comm = prev_b
                        if self.runtime_v2_enable_parallel_agent_guard:
                            rt_now.parallel_guard.record_step(
                                dt_ms,
                                is_spec=(prev_k > 0),
                                committed_tokens=tot_comm,
                                batch_size=prev_b,
                                is_prefill=prev_pf,
                            )
                        if self.runtime_v2_verify_cost_k and (prev_b == 1 or prev_k == 0):
                            rt_now.verify_cost.record(
                                verify_tokens=(prev_k + 1 if prev_b == 1 else 1),
                                elapsed_ms=dt_ms,
                                is_prefill=prev_pf,
                                total_tokens=prev_tot,
                            )
                        if self.runtime_v2_enable_roofline_guard and prev_b == num_reqs:
                            rt_now.roofline.record_step(
                                dt_ms,
                                is_spec=(prev_k > 0),
                                committed_tokens=tot_comm,
                                batch_size=prev_b,
                                is_prefill=prev_pf,
                            )
                self._v2_last_step_ts = now_ts
                self._v2_prev_step_prefill = cur_is_prefill

                # Hard Zero-Regression `<50 us` O(1) Fast-Path `K=0` Guard (`profile="agent-parallel"`)
                # Runs BEFORE req_states scans, hidden tensor slicing, or any GPU kernel dispatch!
                ib_kv_dem = getattr(input_batch, "kv_demotion_active", None)
                if ib_kv_dem is not None:
                    rt_now.parallel_guard.set_kv_pressure(bool(ib_kv_dem))
                if rt_now.parallel_guard.kv_demotion_active:
                    k_steps = rt_now.parallel_guard.effective_k_cap(k_steps)
                    if k_steps <= 0:
                        return self._v2_fast_k0_return(num_reqs, max_k, "kv_demotion_k0")
                guard_force_allow = False
                if self.runtime_v2_enable_parallel_agent_guard:
                    kv_u_fast = getattr(input_batch, "kv_cache_usage", None)
                    max_ctx_fast = int(getattr(input_batch, "max_seq_len", 0) or 0)
                    if max_ctx_fast <= 0:
                        seq_ub_fast = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
                        if seq_ub_fast is not None and len(seq_ub_fast) > 0:
                            max_ctx_fast = int(max(seq_ub_fast[:num_reqs]))
                    pad_slack_fast = 0
                    cg_sizes_fast = rt_now.cfg.cudagraph_capture_sizes
                    if cg_sizes_fast:
                        tot_no_sp = num_reqs + n_pf_fast
                        for _cs in cg_sizes_fast:
                            if _cs >= tot_no_sp:
                                pad_slack_fast = _cs - tot_no_sp
                                break
                    has_burst_fast = bool(getattr(input_batch, "has_suffix_burst", False))
                    sess_ids_fast = None
                    if not has_burst_fast:
                        if rt_now.parallel_guard._session_suffix_burst:
                            raw_s = getattr(input_batch, "session_ids", None) or getattr(input_batch, "tenant_ids", None)
                            if raw_s is not None:
                                sess_ids_fast = raw_s[:num_reqs]
                            else:
                                r_fast = getattr(input_batch, "req_ids", None)
                                if r_fast is not None:
                                    sess_ids_fast = [extract_session_tenant_id(r) for r in r_fast[:num_reqs]]
                        elif (
                            num_reqs < int(rt_now.parallel_guard.max_spec_batch)
                            and rt_now.parallel_guard.in_bypass
                            and rt_now.tenant_suffix_cache is not None
                            and rt_now.tenant_suffix_cache._table
                        ):
                            # Bounded O(1) organic suffix-burst peek (<= 4 active slots, 0 GPU syncs)
                            raw_s_pk = getattr(input_batch, "session_ids", None) or getattr(input_batch, "tenant_ids", None)
                            r_fast_pk = getattr(input_batch, "req_ids", None)
                            slot_map_pk = self._v2_shim.slots._req_to_slot
                            if r_fast_pk is not None and slot_map_pk:
                                n_chk = min(num_reqs, 4)
                                for i_pk in range(n_chk):
                                    sid_pk = slot_map_pk.get(r_fast_pk[i_pk])
                                    if sid_pk is None:
                                        continue
                                    tail_pk = rt_now._slot_tail_cpu.get(int(sid_pk))
                                    if tail_pk and len(tail_pk) >= 3:
                                        tid_pk = rt_now.resolve_slot_suffix_key(int(sid_pk)) or (
                                            str(raw_s_pk[i_pk])
                                            if (raw_s_pk is not None and i_pk < len(raw_s_pk))
                                            else extract_session_tenant_id(r_fast_pk[i_pk])
                                        )
                                        if rt_now.tenant_suffix_cache.has_strong_match(tid_pk, tail_pk, min_ngram=3):
                                            has_burst_fast = True
                                            break
                    bypass_k0, is_probe_fg, bypass_reason = rt_now.parallel_guard.should_bypass_fast(
                        num_reqs,
                        k_steps,
                        n_prefill_chunk=n_pf_fast,
                        kv_cache_usage=(float(kv_u_fast) if kv_u_fast is not None else None),
                        max_ctx_len=max_ctx_fast,
                        pad_slack=pad_slack_fast,
                        m_budget=int(rt_now.cfg.m_budget),
                        session_ids=sess_ids_fast,
                        has_suffix_burst=has_burst_fast,
                    )
                    if bypass_k0:
                        # One-time Turn-0 prefill Ridge warm-start + Two-Scale far-anchor capture even when
                        # prefill_saturation rightly clamps K=0 (never fires on steady-state <50 us decode bypass!)
                        if (
                            bypass_reason == "prefill_saturation"
                            and rt_now._ridge_fits == 0
                            and rt_now.cfg.enable_prefill_ridge_warmstart
                            and rt_now.core is not None
                            and rt_now.core.bridge is not None
                            and not rt_now._adapter_loaded
                            and last_hidden_states is not None
                        ):
                            pt_t0 = getattr(input_batch, "prompt_tokens_by_req", None)
                            ql_t0 = getattr(input_batch, "query_start_loc", None)
                            rids_t0 = getattr(input_batch, "req_ids", None)
                            if pt_t0 and ql_t0 is not None and rids_t0 and len(ql_t0) >= 2 and (
                                ql_t0.device.type == "cpu" or int(torch.cuda.get_sync_debug_mode()) == 0
                            ):
                                rid0 = rids_t0[0]
                                if rid0 in pt_t0:
                                    q0_0, q1_0 = int(ql_t0[0].item()), int(ql_t0[1].item())
                                    if q1_0 - q0_0 > 6 and q1_0 <= int(last_hidden_states.shape[0]):
                                        h0_slice = last_hidden_states[q0_0 : q1_0 - 1]
                                        sid0, _ = self._v2_shim.slots.get_or_alloc(rid0)
                                        if sid0 >= 0:
                                            rt_now.bind_slot_tenant(sid0, extract_session_tenant_id(rid0))
                                            rt_now.warmup_prompt(sid0, pt_t0[rid0], prompt_hidden=h0_slice)
                                            self._v2_shim.slots.mark_warmed(sid0)
                        return self._v2_fast_k0_return(num_reqs, max_k, bypass_reason)
                    if is_probe_fg:
                        # Low-cost probe re-entry: use K=1 at high batch (B>=32) to guarantee near-zero probe tax
                        k_probe_cap = 1 if num_reqs >= 32 else max(1, int(rt_now.cfg.probe_k))
                        k_steps = min(k_steps, k_probe_cap)
                        guard_force_allow = True
                    elif bypass_reason.startswith("suffix_burst_override"):
                        if num_reqs >= 32:
                            k_steps = min(k_steps, 1)
                        guard_force_allow = True
                self._v2_prev_step_tokens = int(getattr(input_batch, "num_tokens", 0) or n_tok_no_spec_cur or num_reqs)

                # Live SpeculateOrLearnController + VerifyCostCalibrator O(1) gate in vllm_plugin.propose()
                if rt_now.cfg.enable_speculate_or_learn:
                    rt_now._sm_controller_calls += 1
                    allow_spec_p, allow_train_p = rt_now.sm_controller.decide(
                        batch_size=num_reqs,
                        k_spec=(1 if rt_now.cfg.enable_knapsack else k_steps),
                        alpha_ema=rt_now._hud_alpha_ema_cpu,
                        t_ar_ms=max(
                            1.0,
                            rt_now.roofline.t_ar_ms
                            if rt_now.roofline.ar_samples > 0
                            else rt_now.verify_cost.costs_ms[1],
                        ),
                        draft_cost_ms=float(rt_now.cfg.draft_cost_ms),
                        n_prefill_chunk=n_pf_fast,
                        m_budget=int(rt_now.cfg.m_budget),
                    )
                    if rt_now.trainer is not None:
                        rt_now.trainer.set_sm_pause(not allow_train_p)
                    if rt_now.cfg.enforce_sm_speculate_gate and (not allow_spec_p) and (not guard_force_allow):
                        return self._v2_fast_k0_return(num_reqs, max_k, "sm_controller_abstain")
                if self.runtime_v2_verify_cost_k and k_steps > 0 and (not guard_force_allow):
                    rt_now._verify_cost_k_calls += 1
                    a_vc = max(0.05, min(0.98, float(rt_now._hud_alpha_ema_cpu)))
                    k_vc = rt_now.verify_cost.select_optimal_k(
                        [a_vc ** (j + 1) for j in range(k_steps)],
                        max_k=k_steps,
                        draft_cost_ms=float(rt_now.cfg.draft_cost_ms),
                        conf_pow=float(rt_now.cfg.verify_conf_pow),
                        batch_size=num_reqs,
                        m_budget=int(rt_now.cfg.m_budget),
                    )
                    if k_vc <= 0:
                        return self._v2_fast_k0_return(num_reqs, max_k, "verify_cost_k0")
                    k_steps = min(k_steps, int(k_vc))
                rt_now._hud_last_k = int(k_steps)

                raw_rids = getattr(input_batch, "req_ids", None)
                req_ids_v2 = raw_rids[:num_reqs] if raw_rids is not None else [f"r{i}" for i in range(num_reqs)]
                raw_sess_v2 = getattr(input_batch, "session_ids", None) or getattr(input_batch, "tenant_ids", None)
                session_ids_v2 = raw_sess_v2[:num_reqs] if raw_sess_v2 is not None else None
                lora_ids_v2 = extract_vllm_lora_ids(
                    input_batch,
                    req_ids_v2,
                    runner=self._runner_ref,
                    req_states=self.req_states,
                )
                # Reap any aborted/preempted/max_tokens=1 req_ids no longer tracked by vLLM req_states
                slots_map = self._v2_shim.slots._req_to_slot
                if self.req_states is not None and slots_map:
                    n_slots_live = len(slots_map)
                    # O(1) zero-alloc steady-state check: since live_set = set(rs_rids) | set(req_ids_v2),
                    # whenever every key in slots_map is present in req_ids_v2, stale_rids is guaranteed empty.
                    need_reap_scan = True
                    if n_slots_live == 1 and req_ids_v2[0] in slots_map:
                        need_reap_scan = False
                    elif n_slots_live <= num_reqs:
                        if n_slots_live <= 8:
                            need_reap_scan = not all(r in req_ids_v2 for r in slots_map)
                        else:
                            req_set_cur = set(req_ids_v2)
                            need_reap_scan = not all(r in req_set_cur for r in slots_map)
                    if need_reap_scan:
                        rs_rids = getattr(self.req_states, "req_ids", None)
                        if rs_rids is not None:
                            live_set = set(rs_rids)
                            live_set.update(req_ids_v2)
                            stale_rids = [r for r in slots_map if r not in live_set]
                            if stale_rids:
                                warmed_r_reap = getattr(self, "_v2_warmed_rids", None)
                                if warmed_r_reap is not None:
                                    for sr in stale_rids:
                                        warmed_r_reap.discard(sr)
                                self._v2_shim.on_requests_finished_or_preempted(stale_rids)
                # Only scan dummy prefixes until real Request #1 arrives (saves O(B) string ops every step!)
                if self._v2_first_real_req_ema is None:
                    if any(str(r).startswith(("dummy", "__dummy", "warmup", "cmpl-warmup")) for r in req_ids_v2):
                        if self._v2_shim.runtime.trainer is not None:
                            self._v2_shim.runtime.trainer.wait_idle()
                        return torch.zeros((num_reqs, max_k), dtype=torch.long, device=self.device)
                    rt_v2 = self._v2_shim.runtime
                    if (
                        rt_v2.core is not None
                        and rt_v2.core.bridge is not None
                        and (rt_v2.device.type != "cuda" or int(torch.cuda.get_sync_debug_mode()) == 0)
                    ):
                        self._v2_first_real_req_ema = int(rt_v2.core.bridge.ema_count.item())
                    else:
                        self._v2_first_real_req_ema = int(rt_v2._observe_hidden_rows_cpu)
                    logger.info("UniSpec runtime_v2 real Request #1 ema_count=%d", self._v2_first_real_req_ema)

                tot_sched_v2 = int(getattr(input_batch, "num_tokens", 0) or 0)
                n_hs_v2 = int(last_hidden_states.shape[0])
                multi_tap = self._v2_multi_tap
                has_multi_tap = multi_tap is not None and multi_tap.num_taps > 1
                has_hidden_v2 = (
                    n_hs_v2 >= num_reqs
                    and (tot_sched_v2 <= 0 or n_hs_v2 >= tot_sched_v2)
                    and (has_multi_tap or multi_tap is None)
                )
                q_lens = getattr(input_batch, "query_start_loc", None)
                idx_m_v2 = getattr(input_batch, "idx_mapping", None)
                idx_np_v2 = getattr(input_batch, "idx_mapping_np", None)
                was_bypass = self._v2_last_was_bypass
                k_win = min(max_k, max(1, k_steps)) + 1

                # P0: Compute chunked-prefill `has_frontier` from CPU metadata (zero GPU sync!) so mid-chunked-prefill
                # requests never corrupt GRU state, EMA, or warmed_rids. Normalize all-True to None so
                # VllmUniSpecShim.propose_step hits its cached slot tensor without re-staging H2D!
                has_frontier_v2: list[bool] | None = None
                hf_attr = getattr(input_batch, "has_frontier", None)
                if hf_attr is not None and len(hf_attr) >= num_reqs:
                    if not all(hf_attr[i] for i in range(num_reqs)):
                        has_frontier_v2 = [bool(hf_attr[i]) for i in range(num_reqs)]
                else:
                    ns_cpu = getattr(input_batch, "num_sampled_tokens_cpu", None)
                    if ns_cpu is not None and len(ns_cpu) >= num_reqs:
                        if not all(int(ns_cpu[i]) > 0 for i in range(num_reqs)):
                            has_frontier_v2 = [int(ns_cpu[i]) > 0 for i in range(num_reqs)]
                    elif num_sampled is not None and num_sampled.device.type == "cpu" and num_sampled.numel() >= num_reqs:
                        ns_l = num_sampled[:num_reqs].tolist()
                        if not all(int(v) > 0 for v in ns_l):
                            has_frontier_v2 = [int(v) > 0 for v in ns_l]
                    else:
                        icp = getattr(input_batch, "is_chunked_prefill", None)
                        if icp is not None and len(icp) >= num_reqs:
                            if any(icp[i] for i in range(num_reqs)):
                                has_frontier_v2 = [not bool(icp[i]) for i in range(num_reqs)]

                front_idx: torch.Tensor | None = None
                h_front: torch.Tensor | None = None
                h_rej_v2: torch.Tensor | None = None
                num_rej_eff: torch.Tensor | None = None
                acc_mask_v2: torch.Tensor | None = None
                committed_v2: torch.Tensor | None = None
                h_obs: torch.Tensor | None = None
                n_samp_v2: torch.Tensor | None = None
                tot_g_v2: torch.Tensor | None = None
                toks_front: torch.Tensor | None = None
                prompt_by_req: dict[Any, torch.Tensor] | None = None
                prompt_hiddens_by_req: dict[Any, torch.Tensor] | None = None
                im_v2: torch.Tensor | None = None
                used_pre_obs_fast = False

                all_tok_gpu = (
                    getattr(getattr(self.req_states, "all_token_ids", None), "gpu", None)
                    if self.req_states is not None
                    else None
                )
                tot_gpu_buf = (
                    getattr(getattr(self.req_states, "total_len", None), "gpu", None)
                    if self.req_states is not None
                    else None
                )
                cuda_idx = self._cuda_dev_index
                debug_v2 = self._v2_debug

                # Ultra-fast 1-launch fused Triton pre-obs + multi-tap gather path:
                # Directly reads raw vLLM GPU tensors + StaticMultiLayerTapBuffer + last_hidden_states
                # (0 staging copies, 0 set_final_norm_hidden, 0 full-seq torch.cat, 0 CG pool memory,
                # handles n_hs <= max_tokens AND n_hs > max_tokens tail-gather fallback in ONE kernel!).
                if (
                    _HAS_TRITON
                    and cuda_idx is not None
                    and rt_now.cfg.enable_cuda_graphs
                    and has_hidden_v2
                    and all_tok_gpu is not None
                    and tot_gpu_buf is not None
                    and idx_m_v2 is not None
                    and q_lens is not None
                    and isinstance(q_lens, torch.Tensor)
                    and num_sampled is not None
                    and idx_m_v2.get_device() == cuda_idx
                    and idx_m_v2.ndim == 1
                    and idx_m_v2.stride(0) == 1
                    and idx_m_v2.numel() >= num_reqs
                    and q_lens.get_device() == cuda_idx
                    and q_lens.ndim == 1
                    and q_lens.stride(0) == 1
                    and q_lens.numel() > num_reqs
                    and num_sampled.get_device() == cuda_idx
                    and num_sampled.ndim == 1
                    and num_sampled.stride(0) == 1
                    and num_sampled.numel() >= num_reqs
                    and (
                        num_rejected is None
                        or (
                            num_rejected.get_device() == cuda_idx
                            and num_rejected.ndim == 1
                            and num_rejected.stride(0) == 1
                            and num_rejected.numel() >= num_reqs
                        )
                    )
                    and all_tok_gpu.get_device() == cuda_idx
                    and all_tok_gpu.ndim == 2
                    and all_tok_gpu.shape[0] > 0
                    and all_tok_gpu.shape[1] > 0
                    and tot_gpu_buf.get_device() == cuda_idx
                    and tot_gpu_buf.ndim == 1
                    and tot_gpu_buf.stride(0) == 1
                    and tot_gpu_buf.shape[0] > 0
                    and last_hidden_states.get_device() == cuda_idx
                ):
                    hs_d = int(multi_tap.hidden_size) if has_multi_tap else int(last_hidden_states.shape[-1])
                    if last_hidden_states.ndim == 2 and last_hidden_states.shape[1] == hs_d:
                        hs_2d = last_hidden_states
                    else:
                        hs_2d = last_hidden_states.detach().reshape(-1, hs_d)
                    tap_ok = (
                        not has_multi_tap
                        or (
                            multi_tap.buffers.get_device() == cuda_idx
                            and multi_tap.buffers.stride(2) == 1
                            and multi_tap.buffers.shape[0] >= multi_tap.num_taps
                            and multi_tap.buffers.shape[2] == hs_d
                            and multi_tap.max_tokens > 0
                        )
                    )
                    if hs_d > 0 and hs_2d.stride(1) == 1 and tap_ok:
                        num_taps_k = int(multi_tap.num_taps) if has_multi_tap else 1
                        has_rej_k = num_rejected is not None and num_rejected.numel() >= num_reqs
                        all_acc_h_k = bool(self.runtime_v2_all_accepted_hidden)
                        k_h_rows = k_win if all_acc_h_k else 1
                        n_obs_rows = num_reqs * k_h_rows
                        n_h_rows = n_obs_rows + (num_reqs if has_rej_k else 0)
                        eff_d = num_taps_k * hs_d
                        out_h_dtype = multi_tap.dtype if has_multi_tap else hs_2d.dtype

                        scr = self._v2_triton_scratch
                        need_comm = num_reqs * k_win
                        reallocated = False
                        s_comm = scr.get("comm")
                        if s_comm is None or s_comm.shape[0] < need_comm or s_comm.get_device() != cuda_idx:
                            cap_c = max(need_comm, 64)
                            s_comm = torch.empty((cap_c,), dtype=torch.int32, device=last_hidden_states.device)
                            scr["comm"] = s_comm
                            reallocated = True
                        s_nrej = scr.get("nrej")
                        if s_nrej is None or s_nrej.shape[0] < num_reqs or s_nrej.get_device() != cuda_idx:
                            cap_b = max(num_reqs, 32)
                            dev_cur = last_hidden_states.device
                            s_nrej = torch.empty((cap_b,), dtype=torch.int32, device=dev_cur)
                            s_acc = torch.empty((cap_b,), dtype=torch.float32, device=dev_cur)
                            s_tot = torch.empty((cap_b,), dtype=torch.int64, device=dev_cur)
                            s_ns = torch.empty((cap_b,), dtype=torch.int64, device=dev_cur)
                            scr["nrej"] = s_nrej
                            scr["acc"] = s_acc
                            scr["tot"] = s_tot
                            scr["ns"] = s_ns
                            reallocated = True
                        else:
                            s_acc = scr["acc"]
                            s_tot = scr["tot"]
                            s_ns = scr["ns"]
                        s_h = scr.get("h_all")
                        if (
                            s_h is None
                            or s_h.shape[0] < n_h_rows
                            or s_h.shape[1] != eff_d
                            or s_h.dtype != out_h_dtype
                            or s_h.get_device() != cuda_idx
                        ):
                            cap_hr = max(n_h_rows, 8)
                            s_h = torch.empty((cap_hr, eff_d), dtype=out_h_dtype, device=last_hidden_states.device)
                            scr["h_all"] = s_h
                            reallocated = True
                        if reallocated:
                            scr.pop("views", None)

                        n_stored_k = min(n_hs_v2, int(multi_tap.max_tokens)) if has_multi_tap else n_hs_v2
                        tail_off_k = max(0, n_hs_v2 - n_stored_k) if has_multi_tap else 0
                        k_win_pow2 = 1
                        while k_win_pow2 < k_win:
                            k_win_pow2 <<= 1
                        block_d = 512 if hs_d >= 512 else (256 if hs_d >= 256 else (128 if hs_d >= 128 else 64))
                        n_d_blks = (hs_d + block_d - 1) // block_d
                        tap_buf_arg = multi_tap.buffers if has_multi_tap else hs_2d
                        s_tap_m = int(multi_tap.buffers.stride(0)) if has_multi_tap else 0
                        s_tap_r = int(multi_tap.buffers.stride(1)) if has_multi_tap else 0
                        max_reqs_m1 = min(int(all_tok_gpu.shape[0]), int(tot_gpu_buf.shape[0])) - 1
                        nr_arg = num_rejected if has_rej_k else q_lens

                        tk_cache = self._v2_triton_kernels
                        tk_key = (
                            cuda_idx,
                            idx_m_v2.dtype,
                            q_lens.dtype,
                            num_sampled.dtype,
                            nr_arg.dtype,
                            all_tok_gpu.dtype,
                            tot_gpu_buf.dtype,
                            tap_buf_arg.dtype,
                            hs_2d.dtype,
                            out_h_dtype,
                            num_taps_k,
                            has_rej_k,
                            all_acc_h_k,
                            k_win_pow2,
                            block_d,
                        )
                        ck_entry = tk_cache.get(tk_key)
                        if ck_entry is not None and _get_cuda_raw_stream is not None:
                            ck_run, ck_fn, ck_meta = ck_entry
                            ck_run(
                                n_h_rows,
                                n_d_blks,
                                1,
                                _get_cuda_raw_stream(cuda_idx),
                                ck_fn,
                                ck_meta,
                                None,
                                None,
                                None,
                                idx_m_v2,
                                q_lens,
                                num_sampled,
                                nr_arg,
                                all_tok_gpu,
                                tot_gpu_buf,
                                tap_buf_arg,
                                hs_2d,
                                s_comm,
                                s_nrej,
                                s_acc,
                                s_tot,
                                s_ns,
                                s_h,
                                num_reqs,
                                k_win,
                                k_h_rows,
                                max_reqs_m1,
                                int(all_tok_gpu.shape[1]) - 1,
                                max(0, n_hs_v2 - 1),
                                n_stored_k,
                                tail_off_k,
                                hs_d,
                                int(all_tok_gpu.stride(0)),
                                int(all_tok_gpu.stride(1)),
                                s_tap_m,
                                s_tap_r,
                                int(hs_2d.stride(0)),
                                eff_d,
                            )
                        else:
                            ck = _triton_v2_pre_obs_gather_kernel[(n_h_rows, n_d_blks)](
                                idx_m_v2,
                                q_lens,
                                num_sampled,
                                nr_arg,
                                all_tok_gpu,
                                tot_gpu_buf,
                                tap_buf_arg,
                                hs_2d,
                                s_comm,
                                s_nrej,
                                s_acc,
                                s_tot,
                                s_ns,
                                s_h,
                                num_reqs,
                                k_win,
                                k_h_rows,
                                max_reqs_m1,
                                int(all_tok_gpu.shape[1]) - 1,
                                max(0, n_hs_v2 - 1),
                                n_stored_k,
                                tail_off_k,
                                hs_d,
                                int(all_tok_gpu.stride(0)),
                                int(all_tok_gpu.stride(1)),
                                s_tap_m,
                                s_tap_r,
                                int(hs_2d.stride(0)),
                                eff_d,
                                NUM_TAPS=num_taps_k,
                                HAS_REJ=has_rej_k,
                                ALL_ACC_H=all_acc_h_k,
                                K_WIN_POW2=k_win_pow2,
                                BLOCK_D=block_d,
                            )
                            if (
                                _get_cuda_raw_stream is not None
                                and hasattr(ck, "run")
                                and hasattr(ck, "function")
                                and hasattr(ck, "packed_metadata")
                            ):
                                if len(tk_cache) >= 64:
                                    tk_cache.clear()
                                tk_cache[tk_key] = (ck.run, ck.function, ck.packed_metadata)

                        views_cache = scr.get("views")
                        if views_cache is None:
                            views_cache = {}
                            scr["views"] = views_cache
                        v_key = (num_reqs, k_win, all_acc_h_k, has_rej_k)
                        v_entry = views_cache.get(v_key)
                        if v_entry is None:
                            if len(views_cache) >= 32:
                                views_cache.clear()
                            v_comm = s_comm[:need_comm].view(num_reqs, k_win)
                            v_tot = s_tot[:num_reqs]
                            v_ns = s_ns[:num_reqs]
                            v_h_obs = (
                                s_h[:n_obs_rows].view(num_reqs, k_win, eff_d) if all_acc_h_k else s_h[:num_reqs]
                            )
                            if has_rej_k:
                                v_nrej = s_nrej[:num_reqs]
                                v_h_rej = s_h[n_obs_rows : n_obs_rows + num_reqs]
                                v_acc = s_acc[:num_reqs]
                            else:
                                v_nrej = None
                                v_h_rej = None
                                v_acc = None
                            v_entry = (v_comm, v_tot, v_ns, v_h_obs, v_nrej, v_h_rej, v_acc)
                            views_cache[v_key] = v_entry
                        committed_v2, tot_g_v2, n_samp_v2, h_obs, v_nrej_e, v_h_rej_e, v_acc_e = v_entry
                        if not all_acc_h_k:
                            h_front = h_obs
                        if has_rej_k:
                            num_rej_eff = v_nrej_e
                            h_rej_v2 = v_h_rej_e
                            if not was_bypass:
                                acc_mask_v2 = v_acc_e
                        if debug_v2:
                            toks_front = committed_v2[:, 0]
                            if h_front is None:
                                h_front = h_obs[:, -1, :] if (h_obs is not None and h_obs.ndim == 3) else h_obs
                        self._v2_pre_obs_fast_calls += 1
                        used_pre_obs_fast = True

                # Non-Triton CUDA-graph fallback (preserves full keying + device index + tail-gather parity)
                if (
                    not used_pre_obs_fast
                    and not _HAS_TRITON
                    and cuda_idx is not None
                    and rt_now.cfg.enable_cuda_graphs
                    and not torch.cuda.is_current_stream_capturing()
                    and num_reqs <= int(rt_now.cfg.max_draft_batch)
                    and all_tok_gpu is not None
                    and tot_gpu_buf is not None
                    and idx_m_v2 is not None
                    and idx_m_v2.numel() >= num_reqs
                    and q_lens is not None
                    and isinstance(q_lens, torch.Tensor)
                    and q_lens.is_cuda
                    and q_lens.device.index == cuda_idx
                    and len(q_lens) > num_reqs
                    and num_sampled is not None
                    and num_sampled.is_cuda
                    and num_sampled.device.index == cuda_idx
                    and num_sampled.numel() >= num_reqs
                    and (
                        num_rejected is None
                        or (num_rejected.is_cuda and num_rejected.device.index == cuda_idx and num_rejected.numel() >= num_reqs)
                    )
                    and all_tok_gpu.is_cuda
                    and all_tok_gpu.device.index == cuda_idx
                    and tot_gpu_buf.is_cuda
                    and tot_gpu_buf.device.index == cuda_idx
                    and (not has_hidden_v2 or (last_hidden_states.is_cuda and last_hidden_states.device.index == cuda_idx))
                ):
                    im_v2 = idx_m_v2[:num_reqs].to(device=self.device, dtype=torch.long)
                    has_rej_cg = num_rejected is not None and num_rejected.numel() >= num_reqs
                    B_pre = rt_now._select_bucket(num_reqs)
                    cg_pool_pre = self._v2_pre_obs_cg_pool
                    pre_key = (
                        int(B_pre),
                        int(k_win),
                        bool(has_rej_cg),
                        int(all_tok_gpu.data_ptr()),
                        tuple(all_tok_gpu.shape),
                        tuple(all_tok_gpu.stride()),
                        all_tok_gpu.dtype,
                        int(tot_gpu_buf.data_ptr()),
                        tuple(tot_gpu_buf.shape),
                        tuple(tot_gpu_buf.stride()),
                        tot_gpu_buf.dtype,
                    )
                    pre_entry = cg_pool_pre.get(pre_key)
                    if pre_entry is not None and (
                        pre_entry["tok_ref"]() is not all_tok_gpu or pre_entry["tot_ref"]() is not tot_gpu_buf
                    ):
                        cg_pool_pre.pop(pre_key, None)
                        pre_entry = None
                    if pre_entry is None:
                        if len(cg_pool_pre) >= 32:
                            cg_pool_pre.clear()
                        if rt_now.trainer is not None:
                            rt_now.trainer.wait_idle()
                        dev = last_hidden_states.device
                        max_tok_col = int(all_tok_gpu.shape[1]) - 1
                        with torch.inference_mode(False):
                            with torch.no_grad():
                                cg_im = torch.zeros((B_pre,), device=dev, dtype=torch.long)
                                cg_ql = torch.zeros((B_pre + 1,), device=dev, dtype=torch.long)
                                cg_ns = torch.zeros((B_pre,), device=dev, dtype=torch.long)
                                cg_nr = torch.zeros((B_pre,), device=dev, dtype=torch.long) if has_rej_cg else None
                                cg_max_row = torch.zeros((1,), device=dev, dtype=torch.long)
                                cg_offs = torch.arange(k_win, device=dev, dtype=torch.long).unsqueeze(0)

                                def _pre_obs_body():
                                    mr = cg_max_row[0].clamp(min=0)
                                    q_ends = (cg_ql[1:] - 1).clamp(min=0).minimum(mr)
                                    if cg_nr is not None:
                                        nrej_c = cg_nr.clamp(min=0)
                                        f_idx = (q_ends - nrej_c).clamp(min=0).minimum(mr)
                                        r_idx = torch.minimum(f_idx + 1, q_ends)
                                        nrej_e = ((nrej_c > 0) & (r_idx > f_idx)).to(dtype=torch.int32)
                                        n_acc_f = (cg_ns.to(dtype=torch.float32) - 1.0).clamp(min=0.0)
                                        n_rej_f = nrej_c.to(dtype=torch.float32)
                                        n_prop_f = n_acc_f + n_rej_f
                                        a_mask = torch.where(
                                            n_prop_f > 0.0,
                                            (n_acc_f / n_prop_f.clamp(min=1.0)).clamp(0.0, 1.0),
                                            torch.full_like(n_prop_f, -1.0),
                                        )
                                    else:
                                        f_idx = q_ends
                                        r_idx = None
                                        nrej_e = None
                                        a_mask = None
                                    tot_g = tot_gpu_buf[cg_im].to(dtype=torch.long)
                                    ns_c = cg_ns.clamp(0, k_win)
                                    st_p = (tot_g - ns_c).clamp(min=0)
                                    pos_t = (st_p.unsqueeze(1) + cg_offs).clamp(0, max_tok_col)
                                    raw_b = all_tok_gpu[cg_im.unsqueeze(1), pos_t].to(torch.int32)
                                    comm = torch.where(cg_offs < ns_c.unsqueeze(1), raw_b, -1)
                                    h_st = torch.maximum(cg_ql[:B_pre], f_idx - ns_c.clamp(min=1) + 1)
                                    h_p = (h_st.unsqueeze(1) + cg_offs).clamp(min=0).minimum(mr).reshape(-1)
                                    return f_idx, r_idx, nrej_e, a_mask, tot_g, ns_c, comm, h_p

                                _ = _pre_obs_body()
                                g_pre = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(g_pre, pool=rt_now._cg_mem_pool):
                                    out_f, out_r, out_ne, out_am, out_tg, out_ns, out_comm, out_hp = _pre_obs_body()
                        pre_entry = {
                            "graph": g_pre,
                            "tok_ref": weakref.ref(all_tok_gpu),
                            "tot_ref": weakref.ref(tot_gpu_buf),
                            "im": cg_im,
                            "ql": cg_ql,
                            "ns": cg_ns,
                            "nr": cg_nr,
                            "max_row": cg_max_row,
                            "offs": cg_offs,
                            "front_idx": out_f,
                            "rej_idx": out_r,
                            "num_rej_eff": out_ne,
                            "acc_mask": out_am,
                            "tot_g": out_tg,
                            "n_samp": out_ns,
                            "committed": out_comm,
                            "h_pos": out_hp,
                        }
                        cg_pool_pre[pre_key] = pre_entry

                    max_row_hs = max(0, n_hs_v2 - 1)
                    pre_entry["im"][:num_reqs].copy_(im_v2)
                    pre_entry["ql"][: num_reqs + 1].copy_(q_lens[: num_reqs + 1])
                    pre_entry["ns"][:num_reqs].copy_(num_sampled[:num_reqs])
                    if has_rej_cg and pre_entry["nr"] is not None:
                        pre_entry["nr"][:num_reqs].copy_(num_rejected[:num_reqs])
                    if num_reqs < B_pre:
                        pre_entry["im"][num_reqs:].zero_()
                        pre_entry["ql"][num_reqs + 1 :].zero_()
                        pre_entry["ns"][num_reqs:].zero_()
                        if has_rej_cg and pre_entry["nr"] is not None:
                            pre_entry["nr"][num_reqs:].zero_()
                    pre_entry["max_row"].fill_(max_row_hs)
                    pre_entry["graph"].replay()

                    front_idx = pre_entry["front_idx"][:num_reqs]
                    tot_g_v2 = pre_entry["tot_g"][:num_reqs]
                    n_samp_v2 = pre_entry["n_samp"][:num_reqs]
                    committed_v2 = pre_entry["committed"][:num_reqs]
                    if has_rej_cg:
                        rej_idx_cg = pre_entry["rej_idx"][:num_reqs]
                        if not was_bypass:
                            acc_mask_v2 = pre_entry["acc_mask"][:num_reqs]
                        if has_hidden_v2:
                            num_rej_eff = pre_entry["num_rej_eff"][:num_reqs]
                            if has_multi_tap:
                                h_rej_v2 = _gather_multitap_rows_eager(
                                    multi_tap, last_hidden_states, rej_idx_cg, total_tokens=n_hs_v2
                                )
                            else:
                                h_rej_v2 = last_hidden_states.index_select(0, rej_idx_cg)
                    if has_hidden_v2:
                        if self.runtime_v2_all_accepted_hidden:
                            h_pos_flat = pre_entry["h_pos"][: num_reqs * k_win]
                            if has_multi_tap:
                                g_h = _gather_multitap_rows_eager(
                                    multi_tap, last_hidden_states, h_pos_flat, total_tokens=n_hs_v2
                                )
                                if g_h is not None:
                                    h_obs = g_h.view(num_reqs, k_win, g_h.shape[-1])
                                else:
                                    h_front = _gather_multitap_rows_eager(
                                        multi_tap, last_hidden_states, front_idx, total_tokens=n_hs_v2
                                    )
                                    h_obs = h_front
                            else:
                                h_obs = last_hidden_states.index_select(0, h_pos_flat).view(
                                    num_reqs, k_win, last_hidden_states.shape[-1]
                                )
                        else:
                            if has_multi_tap:
                                h_front = _gather_multitap_rows_eager(
                                    multi_tap, last_hidden_states, front_idx, total_tokens=n_hs_v2
                                )
                            else:
                                h_front = last_hidden_states.index_select(0, front_idx)
                            h_obs = h_front
                    if debug_v2:
                        toks_front = committed_v2[:, 0]
                        if h_front is None and has_hidden_v2:
                            h_front = (
                                _gather_multitap_rows_eager(
                                    multi_tap, last_hidden_states, front_idx, total_tokens=n_hs_v2
                                )
                                if has_multi_tap
                                else last_hidden_states.index_select(0, front_idx)
                            )
                    self._v2_pre_obs_fast_calls += 1
                    used_pre_obs_fast = True

                # Eager PyTorch fallback (CPU, enable_cuda_graphs=False, mixed CPU/CUDA tensors, or req_states=None)
                if not used_pre_obs_fast:
                    im_v2 = (
                        idx_m_v2[:num_reqs].to(device=self.device, dtype=torch.long)
                        if (idx_m_v2 is not None and idx_m_v2.numel() >= num_reqs)
                        else None
                    )
                    if has_hidden_v2:
                        ref_dev = multi_tap.buffers.device if has_multi_tap else last_hidden_states.device
                        max_row_hs = n_hs_v2 - 1
                        if q_lens is not None and len(q_lens) > num_reqs:
                            q_ends_hs = (q_lens[1 : num_reqs + 1].to(device=ref_dev, dtype=torch.long) - 1).clamp(
                                0, max(0, max_row_hs)
                            )
                            front_idx = q_ends_hs
                            if num_rejected is not None and num_rejected.numel() >= num_reqs:
                                nrej_t = num_rejected[:num_reqs].to(device=ref_dev, dtype=torch.long).clamp(min=0)
                                front_idx = (q_ends_hs - nrej_t).clamp(0, max(0, max_row_hs))
                                # DASH rejected-position hidden carry: first rejected draft sits at front_idx + 1 <= q_ends_hs
                                rej_idx = torch.minimum(front_idx + 1, q_ends_hs)
                                has_distinct_rej = (nrej_t > 0) & (rej_idx > front_idx)
                                num_rej_eff = has_distinct_rej.to(dtype=torch.int32)
                                if has_multi_tap:
                                    h_rej_v2 = _gather_multitap_rows_eager(
                                        multi_tap, last_hidden_states, rej_idx, total_tokens=n_hs_v2
                                    )
                                else:
                                    h_rej_v2 = last_hidden_states.index_select(0, rej_idx)
                            if has_multi_tap:
                                h_front = _gather_multitap_rows_eager(
                                    multi_tap, last_hidden_states, front_idx, total_tokens=n_hs_v2
                                )
                            else:
                                h_front = last_hidden_states.index_select(0, front_idx)
                        else:
                            if has_multi_tap:
                                idx_0 = torch.arange(num_reqs, device=ref_dev, dtype=torch.long)
                                h_front = _gather_multitap_rows_eager(
                                    multi_tap, last_hidden_states, idx_0, total_tokens=n_hs_v2
                                )
                            else:
                                h_front = last_hidden_states[:num_reqs]

                    if last_sampled is not None and im_v2 is not None:
                        toks_front = (
                            last_sampled[im_v2, -1] if last_sampled.ndim > 1 else last_sampled[im_v2]
                        ).to(torch.int32)
                    elif last_sampled is not None:
                        toks_front = (
                            last_sampled[:num_reqs, -1] if last_sampled.ndim > 1 else last_sampled[:num_reqs]
                        ).to(torch.int32)
                    else:
                        toks_front = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)

                    committed_v2 = toks_front.unsqueeze(1)  # default [B, 1]
                    h_obs = h_front

                if self.req_states is not None:
                    warmed_rids = self._v2_warmed_rids
                    # Pure-GPU zero-sync gather of exact [B, 1 + k_eff] newly sampled burst (right-padded with -1)
                    # P0: Do NOT clamp `0 -> 1`: mid-chunked-prefill rows (`num_sampled == 0`) produce ALL `-1`!
                    if (
                        (not used_pre_obs_fast)
                        and im_v2 is not None
                        and all_tok_gpu is not None
                        and tot_gpu_buf is not None
                        and num_sampled is not None
                        and num_sampled.numel() >= num_reqs
                    ):
                        tot_g_v2 = tot_gpu_buf[im_v2].to(device=self.device, dtype=torch.long)
                        n_samp_v2 = num_sampled[:num_reqs].to(device=self.device, dtype=torch.long).clamp(0, k_win)
                        starts = (tot_g_v2 - n_samp_v2).clamp(min=0)
                        offs_cache = getattr(self, "_v2_offs_cache", None)
                        if offs_cache is None or offs_cache.shape[1] < k_win or not _devices_compatible(offs_cache.device, self.device):
                            offs_cache = torch.arange(max(k_win, max_k + 1), device=self.device, dtype=torch.long).unsqueeze(0)
                            self._v2_offs_cache = offs_cache
                        offs = offs_cache[:, :k_win]
                        pos = (starts.unsqueeze(1) + offs).clamp(0, all_tok_gpu.shape[1] - 1)
                        raw_burst = all_tok_gpu[im_v2.unsqueeze(1), pos].to(torch.int32)
                        committed_v2 = torch.where(offs < n_samp_v2.unsqueeze(1), raw_burst, -1)
                        # Pure-GPU all-accepted hidden gather `[B, k_win, eff_D]` aligned 1-to-1 with `committed_v2`
                        if (
                            self.runtime_v2_all_accepted_hidden
                            and has_hidden_v2
                            and front_idx is not None
                            and q_lens is not None
                            and len(q_lens) > num_reqs
                        ):
                            ref_dev = multi_tap.buffers.device if has_multi_tap else last_hidden_states.device
                            q_starts = q_lens[:num_reqs].to(device=ref_dev, dtype=torch.long)
                            h_starts = torch.maximum(q_starts, front_idx - n_samp_v2.clamp(min=1).to(device=ref_dev) + 1)
                            h_pos = (h_starts.unsqueeze(1) + offs.to(device=ref_dev)).clamp(0, max(0, n_hs_v2 - 1))
                            if has_multi_tap:
                                g_h = _gather_multitap_rows_eager(
                                    multi_tap, last_hidden_states, h_pos.reshape(-1), total_tokens=n_hs_v2
                                )
                                if g_h is not None:
                                    h_obs = g_h.view(num_reqs, k_win, g_h.shape[-1])
                            else:
                                h_obs = last_hidden_states.index_select(0, h_pos.reshape(-1)).view(
                                    num_reqs, k_win, last_hidden_states.shape[-1]
                                )
                    # Cold-slot prompt warmup (fires ONCE per new req_id ONLY once `has_frontier[b_i]` is True!)
                    if num_reqs == 1 and req_ids_v2[0] in warmed_rids:
                        new_b_indices: list[int] | None = None
                    else:
                        new_b_indices = [
                            b_i
                            for b_i, rid in enumerate(req_ids_v2)
                            if rid not in warmed_rids and (has_frontier_v2 is None or has_frontier_v2[b_i])
                        ] or None
                    if new_b_indices:
                        tot_np = getattr(self.req_states.total_len, "np", None)
                        pref_buf = getattr(getattr(self.req_states, "prefill_len", None), "np", None)
                        need_gpu_ridx = idx_np_v2 is None or len(idx_np_v2) < num_reqs
                        if need_gpu_ridx and im_v2 is None and idx_m_v2 is not None and idx_m_v2.numel() >= num_reqs:
                            im_v2 = idx_m_v2[:num_reqs].to(device=self.device, dtype=torch.long)
                        im_list = im_v2.tolist() if (need_gpu_ridx and im_v2 is not None) else None
                        need_gpu_pre = (tot_np is None) and (pref_buf is None)
                        tot_g_list = tot_g_v2.tolist() if (need_gpu_pre and tot_g_v2 is not None) else None
                        ns_list = n_samp_v2.tolist() if (need_gpu_pre and n_samp_v2 is not None) else None
                        can_slice_prompt_h = has_hidden_v2 and (
                            not has_multi_tap or n_hs_v2 <= int(multi_tap.max_tokens)
                        )
                        q_lens_list = (
                            q_lens[: num_reqs + 1].tolist()
                            if (can_slice_prompt_h and q_lens is not None and len(q_lens) > num_reqs)
                            else None
                        )
                        ctx_cap_w = (
                            int(rt_now.slot_ctx_ring.shape[1]) if rt_now.slot_ctx_ring is not None else 64
                        )
                        far_cap_w = (
                            int(rt_now.slot_far_ring.shape[1]) if rt_now.slot_far_ring is not None else 64
                        )
                        prefill_h_cap = max(
                            int(rt_now.cfg.prompt_s2_warmup_tokens),
                            ctx_cap_w + far_cap_w,
                        )
                        for b_i in new_b_indices:
                            rid = req_ids_v2[b_i]
                            warmed_rids.add(rid)
                            if not need_gpu_ridx:
                                r_idx = int(idx_np_v2[b_i])
                            elif im_list is not None:
                                r_idx = int(im_list[b_i])
                            else:
                                continue
                            pre_len = 0
                            if tot_np is not None and r_idx < len(tot_np):
                                pre_len = int(tot_np[r_idx])
                            if pre_len <= 0 and pref_buf is not None and r_idx < len(pref_buf):
                                pre_len = int(pref_buf[r_idx])
                            if pre_len <= 0 and tot_g_list is not None and ns_list is not None:
                                pre_len = max(0, int(tot_g_list[b_i]) - int(ns_list[b_i]))
                            elif pre_len <= 0 and tot_g_v2 is not None and n_samp_v2 is not None:
                                pre_len = max(0, int(tot_g_v2[b_i].item()) - int(n_samp_v2[b_i].item()))
                            if pre_len > 0 and all_tok_gpu is not None:
                                if prompt_by_req is None:
                                    prompt_by_req = {}
                                prompt_by_req[rid] = all_tok_gpu[r_idx, :pre_len]
                                if can_slice_prompt_h and q_lens_list is not None:
                                    q0, q1 = int(q_lens_list[b_i]), int(q_lens_list[b_i + 1])
                                    if q1 - q0 > 1 and q1 <= n_hs_v2:
                                        h_lo = max(q0, q1 - 1 - prefill_h_cap)
                                        h_hi = q1 - 1
                                        if h_hi > h_lo:
                                            h_tail = (
                                                _slice_multitap_range_eager(
                                                    multi_tap, last_hidden_states, h_lo, h_hi, total_tokens=n_hs_v2
                                                )
                                                if has_multi_tap
                                                else last_hidden_states[h_lo:h_hi]
                                            )
                                            if h_tail is not None and h_tail.shape[0] > 0:
                                                if prompt_hiddens_by_req is None:
                                                    prompt_hiddens_by_req = {}
                                                prompt_hiddens_by_req[rid] = h_tail
                else:
                    # Lightweight turn-0 prompt warmup when `req_states` is absent but `input_batch` supplies prompt tokens
                    pt_map = getattr(input_batch, "prompt_tokens_by_req", None)
                    in_ids_fb = getattr(input_batch, "input_ids", None)
                    warmed_rids = self._v2_warmed_rids
                    new_fb = [
                        b_i
                        for b_i, rid in enumerate(req_ids_v2)
                        if rid not in warmed_rids and (has_frontier_v2 is None or has_frontier_v2[b_i])
                    ]
                    if new_fb and (pt_map is not None or (in_ids_fb is not None and q_lens is not None and len(q_lens) > num_reqs)):
                        q_lens_list = (
                            q_lens[: num_reqs + 1].tolist()
                            if (q_lens is not None and len(q_lens) > num_reqs)
                            else None
                        )
                        can_slice_prompt_h = has_hidden_v2 and (
                            not has_multi_tap or n_hs_v2 <= int(multi_tap.max_tokens)
                        )
                        prefill_h_cap = max(int(rt_now.cfg.prompt_s2_warmup_tokens), 128)
                        for b_i in new_fb:
                            rid = req_ids_v2[b_i]
                            warmed_rids.add(rid)
                            if pt_map is not None and rid in pt_map:
                                if prompt_by_req is None:
                                    prompt_by_req = {}
                                prompt_by_req[rid] = pt_map[rid]
                            elif in_ids_fb is not None and q_lens_list is not None:
                                q0, q1 = int(q_lens_list[b_i]), int(q_lens_list[b_i + 1])
                                if q1 - q0 > 1 and q1 <= int(in_ids_fb.shape[0]):
                                    if prompt_by_req is None:
                                        prompt_by_req = {}
                                    prompt_by_req[rid] = in_ids_fb[q0:q1]
                            if can_slice_prompt_h and q_lens_list is not None:
                                q0, q1 = int(q_lens_list[b_i]), int(q_lens_list[b_i + 1])
                                if q1 - q0 > 1 and q1 <= n_hs_v2:
                                    h_lo = max(q0, q1 - 1 - prefill_h_cap)
                                    h_hi = q1 - 1
                                    if h_hi > h_lo:
                                        h_tail = (
                                            _slice_multitap_range_eager(
                                                multi_tap, last_hidden_states, h_lo, h_hi, total_tokens=n_hs_v2
                                            )
                                            if has_multi_tap
                                            else last_hidden_states[h_lo:h_hi]
                                        )
                                        if h_tail is not None and h_tail.shape[0] > 0:
                                            if prompt_hiddens_by_req is None:
                                                prompt_hiddens_by_req = {}
                                            prompt_hiddens_by_req[rid] = h_tail

                if (
                    not used_pre_obs_fast
                    and not was_bypass
                    and num_sampled is not None
                    and num_rejected is not None
                    and num_sampled.numel() >= num_reqs
                    and num_rejected.numel() >= num_reqs
                ):
                    n_acc = (num_sampled[:num_reqs].to(device=self.device, dtype=torch.float32) - 1.0).clamp(min=0.0)
                    n_rej = num_rejected[:num_reqs].to(device=self.device, dtype=torch.float32).clamp(min=0.0)
                    n_prop = n_acc + n_rej
                    acc_mask_v2 = torch.where(
                        n_prop > 0.0,
                        (n_acc / n_prop.clamp(min=1.0)).clamp(0.0, 1.0),
                        torch.full_like(n_prop, -1.0),
                    )

                # Zero-overhead ridge bypass when vLLM native scheduler sets `k_steps == 0`
                if k_steps == 0:
                    self._v2_last_was_bypass = True
                    self._v2_prev_step_b = num_reqs
                    self._v2_prev_step_k = 0
                    self._last_binary_gate_k_per_req = [0] * num_reqs
                    sh_every = int(self.runtime_v2_shadow_observe_every_n)
                    if sh_every > 0 and num_reqs > 0:
                        sh_ctr = self._v2_shadow_ctr + 1
                        self._v2_shadow_ctr = sh_ctr
                        if (sh_ctr % sh_every) == 0:
                            n_sh = min(max(1, int(self.runtime_v2_shadow_observe_rows)), num_reqs)
                            self._v2_shim.observe_step(
                                req_ids_v2[:n_sh],
                                committed_v2[:n_sh],
                                session_ids=(session_ids_v2[:n_sh] if session_ids_v2 is not None else None),
                                lora_ids=(lora_ids_v2[:n_sh] if lora_ids_v2 is not None else None),
                                prompt_tokens_by_req=prompt_by_req,
                                prompt_hiddens_by_req=prompt_hiddens_by_req,
                                accepted_mask=None,
                                frontier_hidden_states=h_obs[:n_sh] if h_obs is not None else None,
                                rejected_hidden_states=h_rej_v2[:n_sh] if h_rej_v2 is not None else None,
                                num_rejected=num_rej_eff[:n_sh] if num_rej_eff is not None else None,
                            )
                    return self._v2_fast_k0_return(num_reqs, max_k, "k_steps_zero")

                _t_obs0 = time.perf_counter()
                if debug_v2 and self._v2_dbg_n < 5:
                    self._v2_dbg_n += 1
                    print(
                        f"[V2DBG step={self._v2_dbg_n}] B={num_reqs} k_steps={k_steps} taps={multi_tap.num_taps if multi_tap is not None else 1} "
                        f"h_shape={tuple(h_obs.shape) if h_obs is not None else None} h_front_norm={float(h_front[0].float().norm().item()) if h_front is not None else -1:.2f} "
                        f"toks_front={toks_front[:2].tolist() if toks_front is not None else None} committed_v2={committed_v2[:2].tolist()} "
                        f"num_samp={num_sampled[:2].tolist() if num_sampled is not None else None} "
                        f"num_rej={num_rejected[:2].tolist() if num_rejected is not None else None} "
                        f"pre_lens={[len(v) for v in (prompt_by_req or {}).values()][:2]} "
                        f"pre_h_lens={[int(v.shape[0]) for v in (prompt_hiddens_by_req or {}).values()][:2]} "
                        f"topk0={self._v2_shim._pending_topk_ids[0, 0, :4].tolist() if self._v2_shim._pending_topk_ids is not None else None}",
                        flush=True,
                    )
                roofline_shadow = bool(
                    rt_now.is_bypass_active()
                    or ((not guard_force_allow) and rt_now.should_roofline_shadow(batch_size=num_reqs))
                )
                hard_batch_bypass = bool(
                    (not guard_force_allow)
                    and (not self.runtime_v2_enable_knapsack)
                    and (num_reqs > int(rt_now.cfg.max_draft_batch))
                )
                if roofline_shadow or hard_batch_bypass:
                    self._v2_last_was_bypass = True
                    self._v2_prev_step_b = num_reqs
                    self._v2_prev_step_k = 0
                    self._last_binary_gate_k_per_req = [0] * num_reqs
                    sh_every = int(self.runtime_v2_shadow_observe_every_n)
                    if sh_every > 0 and num_reqs > 0:
                        sh_ctr = self._v2_shadow_ctr + 1
                        self._v2_shadow_ctr = sh_ctr
                        if (sh_ctr % sh_every) == 0:
                            n_sh = min(max(1, int(self.runtime_v2_shadow_observe_rows)), num_reqs)
                            try:
                                self._v2_shim.observe_step(
                                    req_ids_v2[:n_sh],
                                    committed_v2[:n_sh],
                                    session_ids=(session_ids_v2[:n_sh] if session_ids_v2 is not None else None),
                                    lora_ids=(lora_ids_v2[:n_sh] if lora_ids_v2 is not None else None),
                                    prompt_tokens_by_req=prompt_by_req,
                                    prompt_hiddens_by_req=prompt_hiddens_by_req,
                                    accepted_mask=None,
                                    frontier_hidden_states=h_obs[:n_sh] if h_obs is not None else None,
                                    rejected_hidden_states=h_rej_v2[:n_sh] if h_rej_v2 is not None else None,
                                    num_rejected=num_rej_eff[:n_sh] if num_rej_eff is not None else None,
                                )
                            except Exception:
                                pass
                    return self._v2_fast_k0_return(num_reqs, max_k, "roofline_or_batch_bypass")

                # Resolve scalar temperature for DSpruce T>0 exact shortlist sampling (100% zero-sync via host UvaBackedTensor.np!)
                temp_v2 = 0.0
                runner_ref = self._runner_ref
                temp_np = None
                if runner_ref is not None:
                    sampler_r = getattr(runner_ref, "sampler", None)
                    if sampler_r is not None:
                        ss_r = getattr(sampler_r, "sampling_states", None)
                        if ss_r is not None:
                            runner_temp_np = getattr(ss_r, "temperature", None)
                            if runner_temp_np is not None:
                                temp_np = getattr(runner_temp_np, "np", None)
                if temp_np is not None and idx_np_v2 is not None and len(idx_np_v2) >= num_reqs:
                    try:
                        if num_reqs == 1:
                            tv = float(temp_np[int(idx_np_v2[0])])
                        else:
                            tv = float(temp_np[idx_np_v2[:num_reqs]].max())
                        temp_v2 = tv if tv > 0.0 else 0.0
                    except Exception:
                        temp_v2 = 0.0
                elif temperature is not None:
                    if isinstance(temperature, (int, float)):
                        temp_v2 = float(temperature) if temperature > 0.0 else 0.0
                    elif isinstance(temperature, torch.Tensor) and temperature.numel() > 0:
                        if temperature.device.type == "cpu":
                            if idx_np_v2 is not None and len(idx_np_v2) >= num_reqs and temperature.shape[0] > num_reqs:
                                tv = float(temperature[int(idx_np_v2[0])]) if num_reqs == 1 else float(temperature[idx_np_v2[:num_reqs]].float().max().item())
                            else:
                                tv = float(temperature[0]) if num_reqs == 1 else float(temperature[:num_reqs].float().max().item())
                            temp_v2 = tv if tv > 0.0 else 0.0
                        elif (
                            rt_now.core is not None
                            and rt_now.core.hot_vocab is not None
                            and not torch.cuda.is_current_stream_capturing()
                            and int(torch.cuda.get_sync_debug_mode()) == 0
                        ):
                            if im_v2 is None and idx_m_v2 is not None and idx_m_v2.numel() >= num_reqs:
                                im_v2 = idx_m_v2[:num_reqs].to(device=self.device, dtype=torch.long)
                            if im_v2 is not None and temperature.shape[0] > num_reqs:
                                temp_v2 = max(0.0, float(temperature[im_v2].float().max().item()))
                            else:
                                temp_v2 = max(0.0, float(temperature[:num_reqs].float().max().item()))

                try:
                    self._v2_shim.observe_step(
                        req_ids_v2,
                        committed_v2,
                        has_frontier=has_frontier_v2,
                        session_ids=session_ids_v2,
                        lora_ids=lora_ids_v2,
                        prompt_tokens_by_req=prompt_by_req,
                        prompt_hiddens_by_req=prompt_hiddens_by_req,
                        accepted_mask=acc_mask_v2,
                        frontier_hidden_states=h_obs,
                        rejected_hidden_states=h_rej_v2,
                        num_rejected=num_rej_eff,
                        committed_tokens_cpu=getattr(input_batch, "committed_tokens_cpu", None),
                    )
                    _t_prop0 = time.perf_counter()
                    n_pf_chunk = n_pf_fast if self.runtime_v2_enable_knapsack else 0

                    k_eff_burst: torch.Tensor | None = None
                    if self.runtime_v2_dynamic_burst:
                        k_n = (
                            min(int(self.runtime_v2_k_neural), int(k_steps))
                            if self.runtime_v2_k_neural is not None
                            else min(4, int(k_steps))
                        )
                        drafts_v2, k_eff_burst, _ = self._v2_shim.propose_dynamic_burst_step(
                            req_ids_v2,
                            k_neural=max(1, k_n),
                            max_burst=int(k_steps),
                            n_prefill_chunk=n_pf_chunk,
                            has_frontier=has_frontier_v2,
                        )
                    else:
                        drafts_v2 = self._v2_shim.propose_step(
                            req_ids_v2,
                            K=k_steps,
                            n_prefill_chunk=n_pf_chunk,
                            has_frontier=has_frontier_v2,
                            lora_ids=lora_ids_v2,
                            temperature=temp_v2,
                            bypass_controllers=guard_force_allow,
                        )
                    self.last_dspruce_state = rt_now.last_dspruce_state
                except Exception as exc_v2:
                    logger.warning("UniSpec runtime_v2 step degraded gracefully to Vanilla AR (%s)", exc_v2)
                    self._v2_prev_step_b = num_reqs
                    self._v2_prev_step_k = 0
                    self._last_binary_gate_k_per_req = [0] * num_reqs
                    return torch.full((num_reqs, max_k), -1, dtype=torch.long, device=self.device)
                _t_prop1 = time.perf_counter()
                self._v2_prof_calls += 1
                self._v2_prof_obs_ms += (_t_prop0 - _t_obs0) * 1000.0
                self._v2_prof_prop_ms += (_t_prop1 - _t_prop0) * 1000.0
                self._v2_last_was_bypass = False
                # P0: Eliminate per-step GPU `.tolist()` stalls AND stop clamping `-1` abstentions to token `0`!
                if k_eff_burst is not None:
                    self._v2_last_k_eff_gpu = k_eff_burst.clamp(0, max_k).to(dtype=torch.int32)
                    if k_eff_burst.device.type == "cpu":
                        k_list = self._v2_last_k_eff_gpu.tolist()
                        self._last_binary_gate_k_per_req = k_list
                        self._v2_prev_step_k = max(k_list) if k_list else 0
                    else:
                        self._last_binary_gate_k_per_req = None
                        self._v2_has_dynamic_k_gpu = True
                        self._v2_prev_step_k = int(k_steps)
                elif self.runtime_v2_enable_knapsack and num_reqs > 1:
                    self._v2_last_k_eff_gpu = (drafts_v2 >= 0).sum(dim=1).to(dtype=torch.int32)
                    if drafts_v2.device.type == "cpu":
                        k_list = self._v2_last_k_eff_gpu.tolist()
                        self._last_binary_gate_k_per_req = k_list
                        self._v2_prev_step_k = max(k_list) if k_list else 0
                    else:
                        self._last_binary_gate_k_per_req = None
                        self._v2_has_dynamic_k_gpu = True
                        self._v2_prev_step_k = int(k_steps)
                else:
                    # Zero-sync CPU gate list whenever any request is mid-chunked-prefill or unallocated
                    if has_frontier_v2 is not None:
                        self._last_binary_gate_k_per_req = [
                            (int(k_steps) if bool(hf) else 0) for hf in has_frontier_v2
                        ]
                        self._v2_has_dynamic_k_gpu = False
                    else:
                        self._last_binary_gate_k_per_req = None
                        self._v2_has_dynamic_k_gpu = False
                    self._v2_prev_step_k = int(k_steps)
                self._v2_prev_step_b = num_reqs
                # Preserve `-1` abstention sentinels (NEVER turn `-1` into bogus token ID `0`!)
                k_out = int(drafts_v2.shape[1])
                if k_out == max_k:
                    return drafts_v2.to(dtype=torch.long)
                if k_out < max_k:
                    out_d = torch.full((num_reqs, max_k), -1, dtype=torch.long, device=self.device)
                    if k_out > 0:
                        out_d[:, :k_out].copy_(drafts_v2)
                    return out_d
                return drafts_v2[:, :max_k].to(dtype=torch.long)

            # Auto-clamp to K = 0 whenever stateful SSM/ShortConv/KDA layers lack verified rollback!
            if self._ssm_rollback_unsafe_clamped:
                self._last_binary_gate_k_per_req = [0] * num_reqs
                return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)

            # Structured-output guard: vLLM V1 calls `trim_spec_tokens()` on grammar-constrained drafts,
            # which schedules arbitrary query_len in {2,3,4} -> PIECEWISE graph fallback for the entire
            # batch. Clamp K = 0 cleanly whenever `has_structured_output_reqs=True` and mark slots stale.
            if bool(getattr(input_batch, "has_structured_output_reqs", False)):
                idx_np_so = getattr(input_batch, "idx_mapping_np", None)
                if idx_np_so is not None:
                    for r_so in idx_np_so[:num_reqs]:
                        self._t2_cooldown.mark_ring_stale(int(r_so))
                self.stats["structured_output_clamped_steps"] = (
                    int(self.stats.get("structured_output_clamped_steps", 0)) + 1
                )
                self._last_binary_gate_k_per_req = [0] * num_reqs
                return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)

            # Zero-tax q=1 (K=0) fast-path: short-circuit BEFORE wall-clock EMA, hidden projection,
            # or per-step ring scatter whenever vLLM dynamic schedule (k_steps==0) or BatchRooflineScheduler
            # (explicit `(B, mean_L_kv)` weight+KV bandwidth roofline) selects K=0!
            kv_usage = getattr(input_batch, "kv_cache_usage", None)
            mean_seq_len: float | None = None
            seq_ub = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
            if seq_ub is not None and len(seq_ub) > 0:
                try:
                    mean_seq_len = float(sum(int(x) for x in seq_ub[:num_reqs])) / float(max(1, num_reqs))
                except Exception:
                    mean_seq_len = None
            # Closed-form GPU Roofline Physics: K* = argmax E[tau(K)] / (c_verify(B, K, L_kv) + c_draft(K))
            # Keeps OOM KV-pressure clamp (`kv_usage >= 0.92`) from BatchRooflineScheduler for safety.
            budget = self.batch_scheduler.budget_for_batch(
                num_reqs,
                kv_cache_usage=kv_usage,
                mean_seq_len=mean_seq_len,
                model_weight_bytes=self._model_weight_bytes,
                kv_bytes_per_token=self._kv_bytes_per_token,
            )
            if kv_usage is not None and float(kv_usage) >= 0.92:
                k_eff_cap = 0
            else:
                # 3-Action Closed-Form GPU Roofline Physics (keeps FULL_AND_PIECEWISE CUDA graphs!):
                # Under static-K AsyncScheduler (q=5 pre-allocated), both `full` and `tier1_only` pay
                # identical `t_verify(B, K)`, so `full` beats `tier1_only` iff:
                #   E[tau_full] / E[tau_T1] > 1 + (t_draft_T2(B) - t_draft_T1(B)) / (t_verify + t_draft_T1).
                # Active-window GpuTenantSuffixMatcher yields ~1.28 cold (rising to ~0.85 * live_tau warm),
                # routing small-model B >= 8 (e.g. Qwen-1.5B, req=1.203x) to 0.023 ms `tier1_only` while
                # keeping B=1/4 and 3B+ models on `full` with FULL CUDA graphs everywhere!
                eff_full_tau = max(1.50, float(self._live_tau_ema))
                warm_frac = min(1.0, float(self._gpu_corpus_tokens) / 512.0)
                eff_t1_tau = 1.28 + max(0.0, 0.85 * eff_full_tau - 1.28) * warm_frac
                dec = self._roofline.select_optimal_action(
                    tau_t1_k4=eff_t1_tau,
                    tau_full_k4=eff_full_tau,
                    batch_size=num_reqs,
                    mean_kv_len=int(mean_seq_len or 512),
                    k_max=k_steps,
                    allow_k0=(not self._async_scheduling),
                    allow_tier1=bool(self.enable_tier1 and self.gpu_suffix is not None),
                    allow_full=bool(self.enable_tier2),
                    fixed_k_verify=(k_steps if self._async_scheduling else None),
                )
                k_eff_cap = min(k_steps, int(dec.k_star))
                if dec.mode == "tier1_only" and k_eff_cap > 0:
                    self.stats["roofline_tier1_only_steps"] = (
                        int(self.stats.get("roofline_tier1_only_steps", 0)) + 1
                    )
                    budget = type(budget)(
                        batch_size=num_reqs,
                        k_max=k_eff_cap,
                        tier_mode="suffix_only",
                        allow_neural=False,
                        allow_suffix=True,
                    )
                elif dec.mode == "full" and k_eff_cap > 0:
                    budget = type(budget)(
                        batch_size=num_reqs,
                        k_max=k_eff_cap,
                        tier_mode="hybrid",
                        allow_neural=True,
                        allow_suffix=True,
                    )
            if k_eff_cap <= 0:
                if not self._q1_throttled_ring_cleared:
                    self.history_ring.step_counts.zero_()
                    if self.bh_ring is not None:
                        self.bh_ring.reset()
                    self._q1_throttled_ring_cleared = True
                self.stats["kv_throttled_steps"] += 1
                self._last_binary_gate_k_per_req = [0] * num_reqs
                return self._return_safe_drafts(num_reqs, max_k, zero_fill=True)
            self._q1_throttled_ring_cleared = False

            # Lightweight wall-clock step-latency EMA for auto-beam selection (`t_AR < 25ms -> beam=1`)
            now_ts = time.perf_counter()
            if not self._auto_beam_calibrated and num_reqs == 1:
                if self._last_step_ts is not None:
                    dt_ms = (now_ts - self._last_step_ts) * 1000.0
                    if 0.5 <= dt_ms <= 500.0:
                        self._step_ms_ema = dt_ms if self._step_ms_ema is None else (0.8 * self._step_ms_ema + 0.2 * dt_ms)
                        self._step_ms_samples += 1
                        if self._step_ms_samples >= 8:
                            rec_bw = HardwareCostTable.recommend_beam_width(self._step_ms_ema)
                            if rec_bw != self._resolved_beam_width:
                                self._resolved_beam_width = rec_bw
                                self._fused_b1_bh_graphs.clear()
                                self._bh_graph_buckets.clear()
                            self.stats["resolved_beam_width"] = self._resolved_beam_width
                            self._auto_beam_calibrated = True
            self._last_step_ts = now_ts

            # Gate-2 audit override: 100% forced-rejection or 0% oracle AR draft replay!
            if self._force_reject_audit or self._oracle_draft_tokens is not None:
                idx_m = input_batch.idx_mapping[:num_reqs].to(torch.long)
                vocab_lim_a = int(self.bh_bridge["vocab_size"]) - 1 if self.bh_bridge else 32000
                if self._force_reject_audit:
                    base_tok = (last_sampled[idx_m, -1] if (last_sampled is not None and last_sampled.ndim > 1) else (last_sampled[idx_m] if last_sampled is not None else torch.zeros(num_reqs, dtype=torch.long, device=self.device)))
                    bad_tok = ((base_tok.to(torch.long) + 17) % max(2, vocab_lim_a)).unsqueeze(1).expand(num_reqs, max_k)
                    self.drafts[:num_reqs, :max_k] = bad_tok
                elif self._oracle_draft_tokens is not None:
                    req_ids_l = list(getattr(input_batch, "req_ids", ()))
                    seq_lens_c = (
                        self.req_states.total_len.gpu[idx_m].detach().cpu().tolist()
                        if self.req_states is not None
                        else [0] * num_reqs
                    )
                    prompt_lens_c = (
                        self.req_states.prompt_len.np[idx_m.detach().cpu().numpy()].tolist()
                        if (self.req_states is not None and hasattr(self.req_states, "prompt_len"))
                        else [0] * num_reqs
                    )
                    for b_i in range(num_reqs):
                        rid = str(req_ids_l[b_i]) if b_i < len(req_ids_l) else str(b_i)
                        oracle_seq = self._oracle_draft_tokens.get(rid) or self._oracle_draft_tokens.get(str(b_i)) or []
                        gen_pos = max(0, int(seq_lens_c[b_i]) - int(prompt_lens_c[b_i]))
                        for k_i in range(max_k):
                            tok_v = int(oracle_seq[gen_pos + k_i]) if (gen_pos + k_i) < len(oracle_seq) else 0
                            self.drafts[b_i, k_i] = max(0, min(vocab_lim_a, tok_v))
                self._last_binary_gate_k_per_req = [k_steps] * num_reqs
                return self._return_safe_drafts(num_reqs, max_k)

            self.stats["total_steps"] += 1
            self.stats["total_reqs_proposed"] += num_reqs

            idx_mapping = input_batch.idx_mapping[:num_reqs].to(torch.long)
            if self.is_byte_horizon and self.bh_bridge is not None:
                vocab_lim = max(0, int(self.bh_bridge["vocab_size"]) - 1)
            elif self.bridge is not None:
                vocab_lim = max(0, int(self.bridge.vocab_size) - 1)
            else:
                model_cfg_v = getattr(self.vllm_config, "model_config", None) if self.vllm_config is not None else None
                v_sz = 0
                if model_cfg_v is not None:
                    if hasattr(model_cfg_v, "get_vocab_size"):
                        try:
                            v_sz = int(model_cfg_v.get_vocab_size())
                        except Exception:
                            v_sz = 0
                    if v_sz <= 0:
                        hf_v = getattr(model_cfg_v, "hf_text_config", None)
                        v_sz = int(getattr(hf_v, "vocab_size", 0) or 0)
                vocab_lim = max(0, v_sz - 1) if v_sz > 0 else 32000
            if last_sampled is not None:
                ls = last_sampled[idx_mapping]
                if ls.ndim > 1:
                    ls = ls[:, -1]
                last_tok_vec = ls.to(torch.long).clamp(0, vocab_lim)
            else:
                last_tok_vec = torch.zeros(num_reqs, dtype=torch.long, device=self.device)

            # Reset fallback slots with penalty-safe distinct IDs & confidence probs (100% pure GPU, 0 allocs)
            self.drafts[:num_reqs, :k_steps] = (
                (last_tok_vec[:, None].to(torch.int64) + self._pad_offs_i64[:, :k_steps]) % max(2, vocab_lim)
            )
            self.draft_token_confidence_probs[idx_mapping, :k_steps] = 0.0

            # TIER-2B: Zero-teacher OnlineRoPECausalDraftHead + Native CUDA-Graph Replay (auto-promoted)
            _is_capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            req_ids_oc = list(getattr(input_batch, "req_ids", ()))
            _is_real_req = bool(req_ids_oc) and not any(
                str(r).startswith(("dummy", "__dummy", "warmup")) for r in req_ids_oc
            )
            if (
                self._oc_driver is not None
                and self._oc_driver.head is not None
                and self._vllm_capture_done
                and (not _is_capturing)
                and _is_real_req
            ):
                q_loc_t = getattr(input_batch, "query_start_loc", None)
                if q_loc_t is not None:
                    q_loc_oc: Any = q_loc_t[: num_reqs + 1]
                else:
                    q_loc_oc = getattr(input_batch, "query_start_loc_np", None)
                    if q_loc_oc is None:
                        q_loc_oc = list(range(num_reqs + 1))
                total_h_oc = int(last_hidden_states.shape[0])
                # Resolve real flat token IDs aligned 1:1 with `last_hidden_states` (NO silent zeros fallback!):
                #   1. `input_batch.input_ids` (unit tests / mocks)
                #   2. MRV2 `runner.input_buffers.input_ids[:num_tokens]` (1:1 flat with positions & hidden states)
                #   3. Gather from `req_states.all_token_ids.gpu[slot, positions]` indexed via persistent `idx_mapping`
                in_ids_oc = getattr(input_batch, "input_ids", None)
                tok_src_oc = "input_batch"
                if in_ids_oc is None and self._runner_ref is not None:
                    ibufs = getattr(self._runner_ref, "input_buffers", None)
                    buf_ids = getattr(ibufs, "input_ids", None) if ibufs is not None else None
                    if buf_ids is not None and hasattr(buf_ids, "gpu"):
                        buf_ids = buf_ids.gpu
                    if isinstance(buf_ids, torch.Tensor) and int(buf_ids.shape[0]) >= total_h_oc:
                        in_ids_oc = buf_ids[:total_h_oc]
                        tok_src_oc = "runner_input_buffers"
                if in_ids_oc is None and self.req_states is not None:
                    pos_oc = getattr(input_batch, "positions", None)
                    if pos_oc is not None and hasattr(pos_oc, "gpu"):
                        pos_oc = pos_oc.gpu
                    if isinstance(pos_oc, torch.Tensor):
                        if pos_oc.ndim == 2:
                            pos_oc = pos_oc[0]
                        q_loc_g_oc = (
                            q_loc_oc.to(device=self.device, dtype=torch.long)
                            if isinstance(q_loc_oc, torch.Tensor)
                            else torch.tensor([int(x) for x in q_loc_oc[: num_reqs + 1]], device=self.device, dtype=torch.long)
                        )
                        q_lens_g_oc = (q_loc_g_oc[1:] - q_loc_g_oc[:-1]).clamp(min=0)
                        n_tok_oc = int(getattr(input_batch, "num_tokens", total_h_oc) or total_h_oc)
                        req_row_for_tok = torch.repeat_interleave(
                            idx_mapping, q_lens_g_oc, output_size=n_tok_oc
                        )
                        n_flat_oc = int(req_row_for_tok.shape[0])
                        all_tok_oc = self.req_states.all_token_ids.gpu
                        max_col_oc = max(0, int(all_tok_oc.shape[1]) - 1)
                        pos_slice_oc = pos_oc[:n_flat_oc].to(device=self.device, dtype=torch.long).clamp(0, max_col_oc)
                        in_ids_oc = all_tok_oc[req_row_for_tok, pos_slice_oc].to(torch.long)
                        tok_src_oc = "req_states_positions"
                if in_ids_oc is None:
                    raise RuntimeError(
                        "OnlineCausalVllmDriver: cannot resolve live token IDs from input_batch.input_ids, "
                        "runner.input_buffers.input_ids, or req_states.all_token_ids.gpu + positions."
                    )
                if self.stats.get("online_causal_token_source") != tok_src_oc:
                    self.stats["online_causal_token_source"] = tok_src_oc
                    logger.info("UniSpec OnlineCausalVllmDriver token source active: %s", tok_src_oc)
                idx_np_oc = getattr(input_batch, "idx_mapping_np", None)
                if idx_np_oc is not None:
                    slots_oc = [int(x) for x in idx_np_oc[:num_reqs]]
                else:
                    slots_oc = idx_mapping.detach().cpu().tolist()
                # Safety net: detect slot req_id transitions in case engine skips on_requests_finished
                if not hasattr(self, "_oc_slot_req_id"):
                    self._oc_slot_req_id: dict[int, str] = {}
                switched_slots: list[int] = []
                for b_oc, s_oc in enumerate(slots_oc):
                    rid_oc = str(req_ids_oc[b_oc]) if b_oc < len(req_ids_oc) else ""
                    if rid_oc:
                        prev_rid = self._oc_slot_req_id.get(s_oc)
                        if prev_rid is not None and prev_rid != rid_oc:
                            switched_slots.append(s_oc)
                        self._oc_slot_req_id[s_oc] = rid_oc
                if switched_slots:
                    for s_sw in switched_slots:
                        if 0 <= int(s_sw) < int(self._prev_oc_has_draft.shape[0]):
                            self._prev_oc_has_draft[int(s_sw)] = False
                    try:
                        oc_meta = self._oc_driver.on_requests_finished(
                            switched_slots, k_graph_depth=max(1, int(self.num_speculative_steps))
                        )
                        if oc_meta is not None:
                            self.stats["online_causal_active"] = bool(oc_meta["active"])
                            self.stats["online_causal_val_top1"] = float(oc_meta["val_top1"])
                            self.stats["online_causal_chunks"] = int(oc_meta["chunks"])
                            logger.info(
                                "UniSpec OnlineCausalVllmDriver step: active=%s val_top1=%.3f chunks=%d",
                                oc_meta["active"],
                                float(oc_meta["val_top1"]),
                                int(oc_meta["chunks"]),
                            )
                        self._flush_stats()
                    except Exception as exc:
                        logger.warning("UniSpec OnlineCausalVllmDriver slot-transition train warning: %s", exc)
                # Zero-sync GPU attribution of previous step's Tier-1 vs Tier-2B slot acceptances
                if num_rejected is not None and isinstance(q_loc_oc, torch.Tensor):
                    prev_cap = int(self._prev_oc_has_draft.shape[0])
                    in_prev = (idx_mapping >= 0) & (idx_mapping < prev_cap)
                    safe_prev = idx_mapping.clamp(0, prev_cap - 1)
                    had_prev = in_prev & self._prev_oc_has_draft.index_select(0, safe_prev)
                    q_loc_attr = q_loc_oc.to(device=self.device, dtype=torch.long)
                    q_len_attr = (q_loc_attr[1:] - q_loc_attr[:-1]).clamp(min=0)
                    k_ver_attr = (q_len_attr - 1).clamp(min=0, max=max_k)
                    n_rej_attr = num_rejected[:num_reqs].to(device=self.device, dtype=torch.long).clamp(min=0)
                    n_acc_attr = (k_ver_attr - n_rej_attr).clamp(min=0, max=max_k)
                    has_s_attr = (
                        (num_sampled[:num_reqs].to(device=self.device) > 0)
                        if num_sampled is not None
                        else torch.ones(num_reqs, dtype=torch.bool, device=self.device)
                    )
                    valid_req = had_prev & has_s_attr & (k_ver_attr > 0)
                    k_grid = self._k_ar_i32[:, :max_k].to(torch.long)
                    was_prop = valid_req.unsqueeze(1) & (k_grid < k_ver_attr.unsqueeze(1))
                    was_acc = was_prop & (k_grid < n_acc_attr.unsqueeze(1))
                    prev_t1 = self._prev_oc_is_t1.index_select(0, safe_prev)[:, :max_k]
                    self._gpu_oc_t1_proposed += (was_prop & prev_t1).sum()
                    self._gpu_oc_t1_accepted += (was_acc & prev_t1).sum()
                    self._gpu_oc_t2b_proposed += (was_prop & (~prev_t1)).sum()
                    self._gpu_oc_t2b_accepted += (was_acc & (~prev_t1)).sum()
                    self._gpu_oc_t1_k1_proposed += (was_prop[:, 0] & prev_t1[:, 0]).sum()
                    self._gpu_oc_t1_k1_accepted += (was_acc[:, 0] & prev_t1[:, 0]).sum()
                    self._gpu_oc_t2b_k1_proposed += (was_prop[:, 0] & (~prev_t1[:, 0])).sum()
                    self._gpu_oc_t2b_k1_accepted += (was_acc[:, 0] & (~prev_t1[:, 0])).sum()
                ndraft_oc = getattr(input_batch, "num_draft_tokens_per_req", None)
                if ndraft_oc is not None:
                    max_dec_toks = sum(
                        1 + max(0, int(ndraft_oc[b_oc])) for b_oc in range(min(num_reqs, len(ndraft_oc)))
                    )
                else:
                    max_dec_toks = num_reqs * (max_k + 1)
                w_oc = int(self._oc_driver.window_size)
                allow_ingest_oc = (total_h_oc >= w_oc + 5) and (
                    total_h_oc > max_dec_toks or (max_k + 1) >= w_oc + 5
                )
                self._oc_driver.observe_batch_step(
                    slots_oc,
                    q_loc_oc,
                    in_ids_oc,
                    last_hidden_states,
                    last_tok_vec,
                    num_rejected=num_rejected,
                    num_sampled=num_sampled,
                    slot_indices_gpu=idx_mapping,
                    allow_ingest=allow_ingest_oc,
                )
                self._oc_driver._apply_pending_weights(k_graph_depth=max(1, int(self.num_speculative_steps)))
                self.stats["online_causal_active"] = bool(self._oc_driver.active)
                self.stats["online_causal_val_top1"] = float(self._oc_driver._last_val_top1)
                if self.stats["total_steps"] % 100 == 0:
                    self._flush_stats()
                if self._oc_driver.active and budget.allow_neural:
                    # Phase 1A + 1B: run Tier-1 consensus matcher BEFORE Tier-2B, gate Tier-1 strictly
                    # on analytical continuation consensus (no hardcoded tau_margin), and stitch winning
                    # Tier-1 tokens inline inside the static Tier-2B rollout graph!
                    t1_d_oc: torch.Tensor | None = None
                    use_t1_oc: torch.Tensor | None = None
                    if (
                        self.enable_tier1
                        and budget.allow_suffix
                        and self.gpu_suffix is not None
                        and self.req_states is not None
                    ):
                        t1_d_oc, t1_v, t1_m, t1_mc, t1_ac, t1_src = self.gpu_suffix.propose_gpu_with_consensus(
                            self.req_states.all_token_ids.gpu,
                            self.req_states.total_len.gpu,
                            idx_mapping,
                            k_steps=k_eff_cap,
                            vocab_lim=vocab_lim,
                            tenant_lora_keys=self.default_tenant_id,
                            use_corpus=self.enable_tier1_corpus,
                        )
                        agree_ratio = t1_ac.float() / t1_mc.clamp(min=1).float()
                        t1_allowed = (
                            (t1_m >= 4)
                            | ((t1_m == 3) & (agree_ratio >= 0.67))
                            | ((t1_m == 2) & (t1_src == 1) & (agree_ratio >= 0.999))
                        )
                        k_ar_oc = self._k_ar_i32[:, :k_eff_cap]
                        use_t1_oc = t1_allowed.unsqueeze(1) & (k_ar_oc < t1_v.unsqueeze(1))
                        self.stats["tier1_overlay_steps"] = int(self.stats.get("tier1_overlay_steps", 0)) + 1
                    filled = self._oc_driver.propose_batch(
                        slots_oc,
                        k_steps=k_eff_cap,
                        drafts_out=self.drafts[:num_reqs, :k_eff_cap],
                        conf_out=self.draft_token_confidence_probs,
                        t1_drafts=t1_d_oc,
                        t1_mask=use_t1_oc,
                    )
                    prev_cap = int(self._prev_oc_has_draft.shape[0])
                    safe_prev = idx_mapping.clamp(0, prev_cap - 1)
                    if filled:
                        if use_t1_oc is not None:
                            self._prev_oc_is_t1[safe_prev, :k_eff_cap] = use_t1_oc
                        else:
                            self._prev_oc_is_t1[safe_prev, :k_eff_cap] = False
                        self._prev_oc_has_draft[safe_prev] = True
                        self.stats["online_causal_draft_steps"] = int(self.stats.get("online_causal_draft_steps", 0)) + 1
                        self._last_binary_gate_k_per_req = [k_eff_cap] * num_reqs
                        return self._return_safe_drafts(num_reqs, max_k)
                    self._prev_oc_has_draft[safe_prev] = False

            # BYTE-HORIZON (`byte_horizon_v2`) / GPU-RESIDENT TIER-1 ZERO-SYNC PATH
            if self.is_byte_horizon or (
                self.enable_tier1
                and self.gpu_suffix is not None
                and (not self.enable_tier2 or (self.header is None and self.bh_header is None))
            ):
                return self._propose_byte_horizon(
                    input_batch=input_batch,
                    last_hidden_states=last_hidden_states,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                    idx_mapping=idx_mapping,
                    last_tok_vec=last_tok_vec,
                    vocab_lim=vocab_lim,
                    num_reqs=num_reqs,
                    k_eff_cap=k_eff_cap,
                    max_k=max_k,
                    budget=budget,
                )

            # ULTRA-FAST FUSED B=1 TIER-2-ONLY PATH: ONE single CUDA graph replay covers
            # project_hidden + _project_embed + ring push + ring gather + AFHeader + GPU stats!
            if (
                num_reqs == 1
                and (not self.enable_tier1 or self.suffix_engine is None or not budget.allow_suffix)
                and self.enable_tier2
                and budget.allow_neural
                and self.header is not None
                and self.bridge is not None
                and self.req_states is not None
            ):
                fg = self._get_or_capture_fused_b1_graph(k_eff_cap)
                if fg is not None:
                    q_loc = input_batch.query_start_loc[:2].to(torch.long)
                    s0, s1 = q_loc[:1], q_loc[1:2]
                    n_rej = num_rejected[:1].to(torch.long) if num_rejected is not None else self._gpu_ones_1 * 0
                    span = (s1 - s0 - n_rej).clamp(min=1)
                    L = span.clamp(max=8)
                    if num_sampled is not None:
                        L = torch.where(num_sampled[:1] > 0, L, torch.zeros_like(L))
                    offset = (self._ring_pos - (8 - L).unsqueeze(1)).clamp(min=0)
                    h_idx = (s0 + span - L).unsqueeze(1) + offset
                    h_gather = last_hidden_states[h_idx.clamp(0, max(0, last_hidden_states.shape[0] - 1))]
                    all_tok_gpu = self.req_states.all_token_ids.gpu
                    seq_lens = self.req_states.total_len.gpu[idx_mapping].to(torch.long)
                    tok_end = torch.maximum(L, seq_lens - 1)
                    tok_col = ((tok_end - L).unsqueeze(1) + offset).clamp(0, max(0, all_tok_gpu.shape[1] - 1))
                    tok_gather = all_tok_gpu[idx_mapping.unsqueeze(1), tok_col].to(torch.long).clamp(0, vocab_lim)
                    win_col = (tok_col + 1).clamp(0, max(0, all_tok_gpu.shape[1] - 1))
                    win_tok_gather = all_tok_gpu[idx_mapping.unsqueeze(1), win_col].to(torch.long).clamp(0, vocab_lim)
                    win_tok_gather[:, -1] = last_tok_vec

                    draft_toks, cond_surv = fg.replay(
                        h_gather, tok_gather, win_tok_gather, L, idx_mapping, last_tok_vec
                    )
                    self.drafts[:1, :k_eff_cap] = draft_toks[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                    self.draft_token_confidence_probs[idx_mapping, :k_eff_cap] = cond_surv[:, :k_eff_cap].float()
                    self.stats["cuda_graph_replays"] += 1
                    self.stats["cuda_graph_replays_by_bucket"]["1"] = (
                        self.stats["cuda_graph_replays_by_bucket"].get("1", 0) + 1
                    )
                    self.stats["tier2_hits"] += 1
                    self.stats["tier2_verified_tokens"] += k_eff_cap
                    return self.drafts[:1, :max_k]

            # 1. 100% PURE-GPU ZERO-SYNC SlottedAnchorHistoryRing update (ZERO .item() / .tolist()!)
            if self.bridge is not None and self.req_states is not None:
                q_loc = input_batch.query_start_loc[: num_reqs + 1].to(torch.long)
                s0 = q_loc[:-1]
                s1 = q_loc[1:]
                if num_rejected is not None:
                    n_rej = num_rejected[:num_reqs].to(torch.long)
                else:
                    n_rej = torch.zeros(num_reqs, dtype=torch.long, device=self.device)
                span = (s1 - s0 - n_rej).clamp(min=1)
                L = span.clamp(max=8)
                if num_sampled is not None:
                    has_s = num_sampled[:num_reqs] > 0
                    L = torch.where(has_s, L, torch.zeros_like(L))
                h_end = s0 + span
                keep = 8 - L
                offset = (self._ring_pos - keep.unsqueeze(1)).clamp(min=0)
                h_idx = (h_end.unsqueeze(1) - L.unsqueeze(1) + offset).clamp(
                    0, max(0, last_hidden_states.shape[0] - 1)
                )
                h_gather = last_hidden_states[h_idx]  # [B, 8, d_T]
                all_tok_gpu = self.req_states.all_token_ids.gpu
                seq_lens = self.req_states.total_len.gpu[idx_mapping].to(torch.long)
                tok_end = torch.maximum(L, seq_lens - 1)
                tok_col = (tok_end.unsqueeze(1) - L.unsqueeze(1) + offset).clamp(
                    0, max(0, all_tok_gpu.shape[1] - 1)
                )
                tok_gather = all_tok_gpu[idx_mapping.unsqueeze(1), tok_col].to(torch.long).clamp(0, vocab_lim)
                win_col = (tok_col + 1).clamp(0, max(0, all_tok_gpu.shape[1] - 1))
                win_tok_gather = all_tok_gpu[idx_mapping.unsqueeze(1), win_col].to(torch.long).clamp(0, vocab_lim)
                win_tok_gather[:, -1] = last_tok_vec
                new_h = self.bridge.project_hidden(h_gather, win_token_ids=win_tok_gather)  # [B, 8, 512]
                new_e = self._project_embed(tok_gather)  # Exact GPU Pi_emb!
                new_blen = self.bridge.get_byte_lens(tok_gather)
                self.history_ring.push_direct_slots_gpu(idx_mapping, new_h, new_e, new_blen, L)

            # FAST PATH: Tier-2-Only (enable_tier1=False) -> ZERO GPU->CPU SYNCS, BUCKETED CUDA GRAPH REPLAY!
            if not self.enable_tier1 or self.suffix_engine is None or not budget.allow_suffix:
                if self.enable_tier2 and budget.allow_neural and self.header is not None and self.bridge is not None:
                    ring_h, ring_e, ring_blen, ring_valid_mask = self.history_ring.gather_direct_slots_gpu(idx_mapping)
                    g, b_cap = self._get_or_capture_graph(num_reqs, k_eff_cap)
                    if g is not None and b_cap is not None:
                        draft_toks, trunc_lens, cond_surv = g.replay(
                            ring_h, ring_e, ring_blen, ring_valid_mask, last_tok_vec
                        )
                        self.stats["cuda_graph_replays"] += 1
                        bk = str(b_cap)
                        self.stats["cuda_graph_replays_by_bucket"][bk] = (
                            self.stats["cuda_graph_replays_by_bucket"].get(bk, 0) + 1
                        )
                    else:
                        adapter_ids = (
                            torch.full((num_reqs,), self.default_adapter_slot, dtype=torch.long, device=self.device)
                            if self.slora_pool is not None
                            else None
                        )
                        af_out = self._run_af_forward_core(
                            ring_h, ring_e, ring_blen, ring_valid_mask, last_tok_vec, adapter_ids, k_eff_cap
                        )
                        draft_toks, trunc_lens, cond_surv = (
                            af_out.draft_tokens,
                            af_out.truncated_lengths,
                            af_out.cond_survival,
                        )
                    self.drafts[:num_reqs, :k_eff_cap] = draft_toks[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                    # vLLM's AdaptiveVerificationManager multiplies conditional step probs `c_k`
                    # across steps to compute running survival `a_k = prod_{j<=k} c_j`.
                    self.draft_token_confidence_probs[idx_mapping, :k_eff_cap] = cond_surv[:, :k_eff_cap].float()
                    tl = trunc_lens.to(torch.int64).clamp(0, self.num_speculative_steps)
                    self._gpu_t2_k_hist.scatter_add_(
                        0, tl, self._gpu_ones_1 if num_reqs == 1 else torch.ones_like(tl)
                    )
                    self._gpu_t2_conf_tokens.add_(tl.sum())
                    self._gpu_t2_trunc_zero.add_((tl == 0).to(torch.int64).sum())
                    self.stats["tier2_hits"] += num_reqs
                    self.stats["tier2_verified_tokens"] += num_reqs * k_eff_cap
                    return self.drafts[:num_reqs, :max_k]
                return self.drafts[:num_reqs, :max_k]

            # 2. Tier-1: Rust TenantSuffixEngine (minimized single-slice CPU copy, CPU idx_mapping_np!)
            idx_np = getattr(input_batch, "idx_mapping_np", None)
            if idx_np is not None:
                req_indices = [int(x) for x in idx_np[:num_reqs]]
            else:
                req_indices = idx_mapping.detach().cpu().tolist()

            seq_lens_cpu = (
                self.req_states.total_len.gpu[idx_mapping].detach().cpu().tolist()
                if self.req_states is not None
                else [0] * num_reqs
            )

            tier2_batch_rows: list[int] = []
            tier2_req_indices: list[int] = []
            for b, req_idx in enumerate(req_indices):
                hit_tier1 = False
                if self.req_states is not None:
                    seq_len = int(seq_lens_cpu[b])
                    prev_len = self._req_ingested_len.get(req_idx, 0)
                    # Single combined GPU->CPU slice covering both new delta and 64-token tail!
                    if seq_len >= 2 or seq_len > prev_len:
                        tail_start = max(0, seq_len - 64)
                        fetch_start = min(prev_len, tail_start) if seq_len > prev_len else tail_start
                        span_toks = (
                            self.req_states.all_token_ids.gpu[req_idx, fetch_start:seq_len]
                            .detach()
                            .cpu()
                            .tolist()
                        )
                        if seq_len > prev_len:
                            delta_off = prev_len - fetch_start
                            delta = span_toks[delta_off:]
                            if prev_len == 0:
                                self.suffix_engine.update_active(self.default_tenant_id, req_idx, delta)
                            else:
                                self.suffix_engine.append_active(self.default_tenant_id, req_idx, delta)
                            self._req_ingested_len[req_idx] = seq_len
                        if seq_len >= 2:
                            tail_off = tail_start - fetch_start
                            tail = span_toks[tail_off:]
                            prop = self.suffix_engine.propose(
                                self.default_tenant_id, req_idx, tail, k_eff_cap, self.tau_suffix
                            )
                            is_shallow_global = (
                                int(prop.source) == 2 and int(prop.match_len) < self.min_global_match_len
                            )
                            if (
                                not is_shallow_global
                                and prop.confidence >= self.tau_suffix
                                and len(prop.draft_tokens) > 0
                            ):
                                k_eff = min(len(prop.draft_tokens), k_eff_cap)
                                t1_toks = [max(0, min(vocab_lim, int(t))) for t in prop.draft_tokens[:k_eff]]
                                # Pad short 1..3-token Tier-1 suffix drafts by repeating last draft token -> uniform q=1+K!
                                if k_eff < k_eff_cap:
                                    t1_toks.extend([t1_toks[-1]] * (k_eff_cap - k_eff))
                                self.drafts[b, :k_eff_cap] = torch.tensor(
                                    t1_toks,
                                    dtype=torch.int64,
                                    device=self.device,
                                )
                                self.draft_token_confidence_probs[req_idx, :k_eff] = float(prop.confidence)
                                self.stats["tier1_hits"] += 1
                                if int(prop.source) == 2:
                                    self.stats["tier1_global_hits"] += 1
                                else:
                                    self.stats["tier1_active_hits"] += 1
                                self.stats["tier1_tokens"] += k_eff
                                hit_tier1 = True
                if not hit_tier1:
                    tier2_batch_rows.append(b)
                    tier2_req_indices.append(req_idx)

            # 3. Tier-2 Fallback: B=1 CUDA Graph (or single batched forward for B>1)
            if (
                tier2_req_indices
                and self.enable_tier2
                and budget.allow_neural
                and self.header is not None
                and self.bridge is not None
            ):
                t2_slots = torch.tensor(tier2_req_indices, dtype=torch.long, device=self.device)
                t2_rows = torch.tensor(tier2_batch_rows, dtype=torch.long, device=self.device)
                ring_h, ring_e, ring_blen, ring_valid_mask = self.history_ring.gather_direct_slots_gpu(t2_slots)
                bonus_ids = last_tok_vec[t2_rows]
                n_t2 = len(tier2_req_indices)
                g, b_cap = self._get_or_capture_graph(n_t2, k_eff_cap)
                if g is not None and b_cap is not None:
                    draft_toks, trunc_lens, cond_surv = g.replay(
                        ring_h, ring_e, ring_blen, ring_valid_mask, bonus_ids
                    )
                    self.stats["cuda_graph_replays"] += 1
                    bk = str(b_cap)
                    self.stats["cuda_graph_replays_by_bucket"][bk] = (
                        self.stats["cuda_graph_replays_by_bucket"].get(bk, 0) + 1
                    )
                else:
                    adapter_ids = (
                        torch.full((n_t2,), self.default_adapter_slot, dtype=torch.long, device=self.device)
                        if self.slora_pool is not None
                        else None
                    )
                    af_out = self._run_af_forward_core(
                        ring_h, ring_e, ring_blen, ring_valid_mask, bonus_ids, adapter_ids, k_eff_cap
                    )
                    draft_toks, trunc_lens, cond_surv = (
                        af_out.draft_tokens,
                        af_out.truncated_lengths,
                        af_out.cond_survival,
                    )

                self.drafts[t2_rows, :k_eff_cap] = draft_toks[:, :k_eff_cap].to(torch.int64).clamp(0, vocab_lim)
                self.draft_token_confidence_probs[t2_slots, :k_eff_cap] = cond_surv[:, :k_eff_cap].float()
                tl = trunc_lens.to(torch.int64).clamp(0, self.num_speculative_steps)
                self._gpu_t2_k_hist.scatter_add_(0, tl, torch.ones_like(tl))
                self._gpu_t2_conf_tokens.add_(tl.sum())
                self._gpu_t2_trunc_zero.add_((tl == 0).to(torch.int64).sum())
                self.stats["tier2_hits"] += n_t2
                self.stats["tier2_verified_tokens"] += n_t2 * k_eff_cap

            return self.drafts[:num_reqs, :max_k]

    _UniSpecVllmPluginSpeculator.__name__ = "UniSpecVllmPluginSpeculator"
    _UniSpecVllmPluginSpeculator.__qualname__ = "UniSpecVllmPluginSpeculator"
    return _UniSpecVllmPluginSpeculator


UniSpecSpeculatorConfig = _make_speculator_config_subclass()
UniSpecVllmPluginSpeculator = _make_base_speculator_subclass()


def _install_gpu_model_runner_hook() -> bool:
    """Idempotently attach a non-invasive post-hook to `GPUModelRunner.load_model` so
    `UniSpecVllmPluginSpeculator` receives live GPU `self.model` (`0 B` extra VRAM embed binding)
    and `self.rejection_sampler` (pre-`parse_output` `ShmVerifyRing` hook) without patching vLLM."""
    global _RUNNER_HOOK_INSTALLED
    if _RUNNER_HOOK_INSTALLED:
        return True
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner  # type: ignore[import-not-found]
    except Exception:
        return False

    if getattr(GPUModelRunner.load_model, "_unispec_hooked", False):
        _RUNNER_HOOK_INSTALLED = True
        return True

    orig_load_model = GPUModelRunner.load_model

    def _unispec_post_load_model(runner_self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_load_model(runner_self, *args, **kwargs)
        spec = getattr(runner_self, "speculator", None)
        if spec is not None and hasattr(spec, "on_target_model_loaded"):
            try:
                spec.on_target_model_loaded(
                    getattr(runner_self, "model", None),
                    getattr(runner_self, "rejection_sampler", None),
                    runner=runner_self,
                )
            except TypeError:
                spec.on_target_model_loaded(
                    getattr(runner_self, "model", None),
                    getattr(runner_self, "rejection_sampler", None),
                )
            except Exception as exc:
                logger.warning("UniSpec post-load_model hook warning: %s", exc)
        return result

    _unispec_post_load_model._unispec_hooked = True  # type: ignore[attr-defined]
    GPUModelRunner.load_model = _unispec_post_load_model  # type: ignore[method-assign]
    _RUNNER_HOOK_INSTALLED = True
    return True


def register_unispec_plugin() -> dict[str, Any]:
    """Idempotent `vllm.general_plugins` entrypoint invoked by `vllm.plugins.load_general_plugins()`."""
    global _PLUGIN_REGISTERED
    configure_cgroup_thread_limits()
    status: dict[str, Any] = {
        "plugin": "unispec",
        "method": UNISPEC_METHOD_NAME,
        "architecture": UNISPEC_ARCHITECTURE_NAME,
        "speculator_config_class": "unispec.vllm_plugin.UniSpecSpeculatorConfig",
        "speculator_class": "unispec.vllm_plugin.UniSpecVllmPluginSpeculator",
        "registered_speculative_method": False,
        "registered_model_registry": False,
        "base_speculator_subclass": False,
        "installed_runner_hook": False,
    }

    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (  # type: ignore[import-not-found]
            register_speculative_method,
            registered_speculative_methods,
        )

        if UNISPEC_METHOD_NAME not in registered_speculative_methods():
            register_speculative_method(
                UNISPEC_METHOD_NAME,
                "unispec.vllm_plugin.UniSpecSpeculatorConfig",
            )
        status["registered_speculative_method"] = True
    except Exception as exc:
        logger.debug("vLLM register_speculative_method unavailable in standalone mode: %s", exc)

    try:
        from vllm.v1.worker.gpu.spec_decode.speculator import (  # type: ignore[import-not-found]
            BaseSpeculator,
        )

        status["base_speculator_subclass"] = issubclass(
            UniSpecVllmPluginSpeculator, BaseSpeculator
        )
    except Exception:
        pass

    try:
        from vllm.model_executor.models.registry import ModelRegistry  # type: ignore[import-not-found]

        if UNISPEC_ARCHITECTURE_NAME not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(
                UNISPEC_ARCHITECTURE_NAME,
                "unispec.models.af_header:UniSpecAFHeader",
            )
        status["registered_model_registry"] = True
    except Exception as exc:
        logger.debug("vLLM ModelRegistry unavailable in standalone mode: %s", exc)

    status["installed_runner_hook"] = _install_gpu_model_runner_hook()

    # One-time vLLM V1 ABI contract probe (relies on native vLLM SpecDecodingStats / vllm:spec_decode_*
    # metrics across the EngineCore ZMQ boundary rather than worker-side prometheus_client gauges).
    abi_warnings: list[str] = []
    vllm_ver = "standalone"
    try:
        import vllm  # type: ignore[import-not-found]

        vllm_ver = str(getattr(vllm, "__version__", "unknown"))
        from vllm.v1.worker.gpu.input_batch import InputBatch  # type: ignore[import-not-found]

        ib_fields = set(getattr(InputBatch, "__dataclass_fields__", {}).keys())
        for req_f in ("idx_mapping", "num_draft_tokens_per_req", "has_structured_output_reqs", "seq_lens_cpu_upper_bound"):
            if req_f not in ib_fields:
                abi_warnings.append(f"InputBatch missing expected field '{req_f}'")
        try:
            from vllm.v1.spec_decode.metrics import SpecDecodingStats  # type: ignore[import-not-found]

            status["native_spec_decode_metrics"] = SpecDecodingStats is not None
        except Exception:
            status["native_spec_decode_metrics"] = False
            abi_warnings.append("vllm.v1.spec_decode.metrics.SpecDecodingStats unavailable")
    except Exception:
        status["native_spec_decode_metrics"] = False

    status["vllm_version"] = vllm_ver
    status["abi_warnings"] = abi_warnings
    status["abi_ok"] = len(abi_warnings) == 0
    if abi_warnings:
        logger.warning("UniSpec vLLM V1 ABI probe warnings (vllm=%s): %s", vllm_ver, "; ".join(abi_warnings))

    _PLUGIN_REGISTERED = True
    return status


def is_plugin_registered() -> bool:
    return _PLUGIN_REGISTERED
