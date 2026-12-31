"""Zero-copy `ctypes` bridge to native C++/CUDA batched `libunispec_batch.so` (`B = 1..128`).

Passes PyTorch GPU `.data_ptr()` and `torch.cuda.current_stream().cuda_stream` directly into
`unispec_cuda_batch.cu` (`cublasGemmEx` + parallel `blockIdx.y` kernels + 2D `cudaGraphExec_t`),
achieving 0 host copies and 0 CPU-GPU synchronizations on the hot path.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import os
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False
_DEFERRED_DESTROY: list[tuple[ctypes.CDLL, int]] = []


def _drain_deferred_destroy() -> None:
    if not _DEFERRED_DESTROY:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
    except Exception:
        return
    pending = _DEFERRED_DESTROY[:]
    _DEFERRED_DESTROY.clear()
    for lib, ctx_ptr in pending:
        try:
            lib.unispec_batch_destroy(ctx_ptr)
        except Exception:
            pass


def _ensure_cuda_libs_global() -> None:
    """Ensure PyTorch's bundled `libcublas` & `libcudart` symbols are globally visible to dlopen."""
    # Trigger PyTorch CUDA + cuBLAS initialization first
    if torch.cuda.is_available():
        _ = torch.zeros((1, 1), device="cuda", dtype=torch.float16) @ torch.zeros((1, 1), device="cuda", dtype=torch.float16)
    search_dirs: list[str] = []
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    search_dirs.append(str(torch_lib))
    site_pkgs = Path(torch.__file__).resolve().parent.parent
    for pat in ("nvidia/cublas/lib", "nvidia/cuda_runtime/lib", "nvidia/cu13/lib", "nvidia/cu12/lib"):
        p = site_pkgs / pat
        if p.is_dir():
            search_dirs.append(str(p))
    for sys_dir in ("/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"):
        if os.path.isdir(sys_dir):
            search_dirs.append(sys_dir)
    for d in search_dirs:
        for prefix in ("libcudart.so*", "libcublasLt.so*", "libcublas.so*"):
            for cand in sorted(glob.glob(os.path.join(d, prefix))):
                try:
                    ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def load_native_batch_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB_CACHE
    _LIB_TRIED = True

    here = Path(__file__).resolve().parent
    cands = [
        here / "libunispec_batch.so",
        here.parent.parent.parent / "target" / "release" / "libunispec_core.so",
    ]
    env_p = os.environ.get("UNISPEC_BATCH_LIB")
    if env_p:
        cands.insert(0, Path(env_p))

    _ensure_cuda_libs_global()
    for p in cands:
        if not p.exists():
            continue
        try:
            lib = ctypes.CDLL(str(p))
            if not hasattr(lib, "unispec_batch_create"):
                continue
            lib.unispec_batch_create.restype = ctypes.c_void_p
            if hasattr(lib, "unispec_batch_create_ex"):
                lib.unispec_batch_create_ex.restype = ctypes.c_void_p
            if hasattr(lib, "unispec_batch_get_limits"):
                lib.unispec_batch_get_limits.restype = None
            lib.unispec_batch_sync_adapter_dev.argtypes = [ctypes.c_void_p] * 10
            lib.unispec_batch_sync_adapter_dev.restype = None
            if hasattr(lib, "unispec_batch_sync_ctx_bridge_dev"):
                lib.unispec_batch_sync_ctx_bridge_dev.argtypes = [ctypes.c_void_p] * 5
                lib.unispec_batch_sync_ctx_bridge_dev.restype = None
            if hasattr(lib, "unispec_batch_set_ctx_ring_dev"):
                lib.unispec_batch_set_ctx_ring_dev.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.unispec_batch_set_ctx_ring_dev.restype = None
            lib.unispec_batch_sync_backbone_w2_dev.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.unispec_batch_sync_backbone_w2_dev.restype = None
            lib.unispec_batch_observe_dev.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.unispec_batch_observe_dev.restype = None
            lib.unispec_batch_propose_dev.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.unispec_batch_propose_dev.restype = None
            if hasattr(lib, "unispec_batch_propose_bf16_dev"):
                lib.unispec_batch_propose_bf16_dev.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.unispec_batch_propose_bf16_dev.restype = None
            if hasattr(lib, "unispec_batch_propose_full_dev"):
                lib.unispec_batch_propose_full_dev.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.unispec_batch_propose_full_dev.restype = None
            if hasattr(lib, "unispec_batch_propose_tree_dev"):
                lib.unispec_batch_propose_tree_dev.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_float,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.unispec_batch_propose_tree_dev.restype = None
            if hasattr(lib, "unispec_batch_fused_trie_walk_dev"):
                lib.unispec_batch_fused_trie_walk_dev.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.unispec_batch_fused_trie_walk_dev.restype = None
            lib.unispec_batch_moe_knapsack_dev.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.unispec_batch_moe_knapsack_dev.restype = None
            if hasattr(lib, "unispec_batch_moe_knapsack_ex_dev"):
                lib.unispec_batch_moe_knapsack_ex_dev.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.unispec_batch_moe_knapsack_ex_dev.restype = None
            lib.unispec_batch_reset_slots_dev.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.unispec_batch_reset_slots_dev.restype = None
            lib.unispec_batch_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.unispec_batch_reset_all.restype = None
            lib.unispec_batch_destroy.argtypes = [ctypes.c_void_p]
            lib.unispec_batch_destroy.restype = None
            _LIB_CACHE = lib
            return lib
        except OSError as exc:
            logger.warning("UniSpec failed to load native CUDA batch library %s: %s", p, exc)
            continue
    return None


class NativeCudaBatchEngine:
    """Zero-copy GPU wrapper around `UniSpecBatchCtx*` in `libunispec_batch.so`."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        ctx: int,
        *,
        d_u: int,
        hidden_dim: int,
        max_slots: int,
        max_b: int = 128,
        max_t: int = 9,
        max_k: int = 8,
        ctx_win: int = 32,
    ) -> None:
        self.lib = lib
        self._ctx_ptr: int = int(ctx)
        self.ctx = ctypes.c_void_p(self._ctx_ptr)
        self.d_u = int(d_u)
        self.hidden_dim = int(hidden_dim)
        self.max_slots = int(max_slots)
        self.max_b = int(max_b)
        self.max_t = int(max_t)
        self.max_k = int(max_k)
        self.ctx_win = int(ctx_win)

        # Pre-allocated FP16 staging buffers for 2 us D2D adapter sync (zero allocations on hot path!)
        self._w_res_f16: torch.Tensor | None = None
        self._la_f16: torch.Tensor | None = None
        self._lb_f16: torch.Tensor | None = None
        self._fc1_f16: torch.Tensor | None = None
        self._fc2_f16: torch.Tensor | None = None
        self._ema_mu_f32: torch.Tensor | None = None
        self._ema_var_f32: torch.Tensor | None = None
        self._ctx_q_f16: torch.Tensor | None = None
        self._ctx_v_f16: torch.Tensor | None = None
        self._ctx_o_f16: torch.Tensor | None = None
        self._has_ctx_bridge_abi: bool = hasattr(lib, "unispec_batch_sync_ctx_bridge_dev") and hasattr(
            lib, "unispec_batch_set_ctx_ring_dev"
        )
        self._has_bf16_h_abi: bool = hasattr(lib, "unispec_batch_propose_bf16_dev")
        self._has_propose_full_abi: bool = hasattr(lib, "unispec_batch_propose_full_dev")
        self._has_knapsack_ex_abi: bool = hasattr(lib, "unispec_batch_moe_knapsack_ex_dev")
        self._has_tree_abi: bool = hasattr(lib, "unispec_batch_propose_tree_dev")
        self._has_fused_trie_abi: bool = hasattr(lib, "unispec_batch_fused_trie_walk_dev")
        self._w2_f16_stage: torch.Tensor | None = None

        # Cached C-ABI function bindings & stream helper (avoid per-call attr lookup & ctypes boxing)
        self._current_stream = torch.cuda.current_stream
        self._fn_observe = lib.unispec_batch_observe_dev
        self._fn_propose = lib.unispec_batch_propose_dev
        self._fn_propose_bf16 = lib.unispec_batch_propose_bf16_dev if self._has_bf16_h_abi else None
        self._fn_propose_full = lib.unispec_batch_propose_full_dev if self._has_propose_full_abi else None
        self._fn_set_ctx_ring = lib.unispec_batch_set_ctx_ring_dev if self._has_ctx_bridge_abi else None
        self._fn_sync_adapter = lib.unispec_batch_sync_adapter_dev
        self._fn_sync_ctx_bridge = lib.unispec_batch_sync_ctx_bridge_dev if self._has_ctx_bridge_abi else None
        self._fn_sync_backbone_w2 = lib.unispec_batch_sync_backbone_w2_dev
        self._fn_propose_tree = lib.unispec_batch_propose_tree_dev if self._has_tree_abi else None
        self._fn_fused_trie = lib.unispec_batch_fused_trie_walk_dev if self._has_fused_trie_abi else None
        self._fn_knapsack = lib.unispec_batch_moe_knapsack_dev
        self._fn_knapsack_ex = lib.unispec_batch_moe_knapsack_ex_dev if self._has_knapsack_ex_abi else None
        self._fn_reset_slots = lib.unispec_batch_reset_slots_dev
        self._fn_reset_all = lib.unispec_batch_reset_all

    @classmethod
    def from_core(
        cls,
        core: Any,
        *,
        max_slots: int = 256,
        max_walk_steps: int = 20,
        max_b: int = 128,
        max_t: int = 9,
        max_k: int = 8,
        ctx_win: int | None = None,
    ) -> NativeCudaBatchEngine | None:
        lib = load_native_batch_lib()
        if lib is None or core.trie is None:
            return None

        cfg = core.cfg
        # Guard fixed C-ABI dimensions in unispec_cuda_batch.cu (BATCH_LORA_RANK=32, BATCH_BRIDGE_MID=256)
        if int(core.byte_lora_a.weight.shape[0]) != 32:
            return None
        if core.bridge is not None and int(core.bridge.fc1.weight.shape[0]) != 256:
            return None
        ctx_bridge = getattr(core, "ctx_bridge", None)
        if ctx_bridge is not None and int(ctx_bridge.q_proj.weight.shape[0]) != 256:
            return None
        d_u = int(cfg.d_u)
        n_layers = int(cfg.n_layers)
        mlp_inter = int(core.backbone.blocks[0].w2.in_features)
        hd = int(cfg.byte_head_dim)
        every_step_z = 1 if bool(cfg.every_step_z) else 0
        hidden_dim = int(core.bridge.target_dim) if core.bridge is not None else 0
        ema_warmup = int(core.bridge.ema_warmup) if core.bridge is not None else 256
        eff_ctx_win = (
            int(ctx_win)
            if ctx_win is not None
            else (int(core.ctx_bridge.window) if getattr(core, "ctx_bridge", None) is not None else 0)
        )

        # Keep CPU float32 numpy/torch buffers alive for the duration of unispec_batch_create
        keep: list[torch.Tensor] = []

        def _f32_ptr(t: torch.Tensor) -> ctypes.c_void_p:
            c = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
            keep.append(c)
            return ctypes.c_void_p(c.data_ptr())

        def _ptr_array(tensors: list[torch.Tensor]) -> Any:
            arr_t = ctypes.c_void_p * len(tensors)
            return arr_t(*[_f32_ptr(t) for t in tensors])

        blks = list(core.backbone.blocks)
        p_n1 = _ptr_array([b.n1.weight for b in blks])
        p_wih = _ptr_array([b.gru.weight_ih_l0 for b in blks])
        p_bih = _ptr_array([b.gru.bias_ih_l0 for b in blks])
        p_whh = _ptr_array([b.gru.weight_hh_l0 for b in blks])
        p_bhh = _ptr_array([b.gru.bias_hh_l0 for b in blks])
        p_n2 = _ptr_array([b.n2.weight for b in blks])
        p_w13 = _ptr_array([b.w13.weight for b in blks])
        p_w2 = _ptr_array([b.w2.weight for b in blks])

        # Materialize symmetric per-row Q8 embeddings [V, d_u] + fp32 scale [V]
        V = int(core.e_full_q.shape[0])
        if core._has_fp8_embed:
            e_f32 = (
                core.e_full_q.view(torch.uint8).view(core.e_full_q.dtype).float()
                * core.e_full_scale.float().unsqueeze(-1)
            )
        else:
            e_f32 = core.e_full_q.float()
        amax = e_f32.abs().amax(dim=-1).clamp(min=1e-6)
        e_scale = (amax / 127.0).to(device="cpu", dtype=torch.float32).contiguous()
        e_q8 = (e_f32 / (amax / 127.0).unsqueeze(-1)).round().clamp(-127.0, 127.0).to(device="cpu", dtype=torch.int8).contiguous()
        keep.extend([e_scale, e_q8])

        trie = core.trie
        t_tok = trie.trie_tok.detach().to(device="cpu", dtype=torch.int32).contiguous()
        t_bits = trie.trie_child_bits.detach().to(device="cpu", dtype=torch.int64).contiguous()
        t_ek = trie.edge_keys.detach().to(device="cpu", dtype=torch.int64).contiguous()
        t_ev = trie.edge_vals.detach().to(device="cpu", dtype=torch.int32).contiguous()
        keep.extend([t_tok, t_bits, t_ek, t_ev])

        base_args = (
            ctypes.c_int(d_u),
            ctypes.c_int(n_layers),
            ctypes.c_int(mlp_inter),
            ctypes.c_int(hd),
            ctypes.c_int(every_step_z),
            ctypes.c_int(int(max_slots)),
            ctypes.c_int(int(max_walk_steps)),
            p_n1, p_wih, p_bih, p_whh, p_bhh, p_n2, p_w13, p_w2,
            _f32_ptr(core.backbone.out_norm.weight),
            _f32_ptr(core.z_to_gru.weight),
            _f32_ptr(core.sub_byte_emb.weight),
            _f32_ptr(core.byte_gru.weight_ih),
            _f32_ptr(core.byte_gru.bias_ih),
            _f32_ptr(core.byte_gru.weight_hh),
            _f32_ptr(core.byte_gru.bias_hh),
            _f32_ptr(core.byte_norm.weight),
            _f32_ptr(core.byte_head.weight),
            _f32_ptr(core.byte_head.bias),
            ctypes.c_void_p(e_q8.data_ptr()),
            ctypes.c_void_p(e_scale.data_ptr()),
            ctypes.c_int(V),
            ctypes.c_void_p(t_tok.data_ptr()),
            ctypes.c_size_t(int(t_tok.numel())),
            ctypes.c_void_p(t_bits.data_ptr()),
            ctypes.c_void_p(t_ek.data_ptr()),
            ctypes.c_void_p(t_ev.data_ptr()),
            ctypes.c_size_t(int(t_ek.numel())),
            ctypes.c_int(int(trie.max_probe)),
            ctypes.c_int(int(trie.primary_eos_id)),
            ctypes.c_int(hidden_dim),
        )
        # Release unused blocks held by PyTorch's caching allocator before native raw
        # `cudaMalloc` inside `unispec_batch_create_ex` (prevents spurious OOM on tight cards).
        _drain_deferred_destroy()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(lib, "unispec_batch_create_ex"):
            ctx = lib.unispec_batch_create_ex(
                *base_args,
                ctypes.c_int(int(max_b)),
                ctypes.c_int(int(max_t)),
                ctypes.c_int(int(max_k)),
                ctypes.c_int(int(eff_ctx_win)),
                ctypes.c_int64(int(ema_warmup)),
            )
        else:
            if eff_ctx_win > 32:
                return None
            ctx = lib.unispec_batch_create(*base_args)
        if not ctx:
            return None

        c_mb, c_mt, c_mk, c_cw = ctypes.c_int(128), ctypes.c_int(9), ctypes.c_int(8), ctypes.c_int(32)
        if hasattr(lib, "unispec_batch_get_limits"):
            lib.unispec_batch_get_limits(
                ctypes.c_void_p(int(ctx)),
                ctypes.byref(c_mb),
                ctypes.byref(c_mt),
                ctypes.byref(c_mk),
                ctypes.byref(c_cw),
            )

        eng = cls(
            lib,
            int(ctx),
            d_u=d_u,
            hidden_dim=hidden_dim,
            max_slots=max_slots,
            max_b=int(c_mb.value),
            max_t=int(c_mt.value),
            max_k=int(c_mk.value),
            ctx_win=int(c_cw.value),
        )
        if core.backbone.blocks:
            w2_0 = core.backbone.blocks[0].w2.weight.detach()
            if not (w2_0.dtype == torch.float16 and w2_0.is_contiguous()):
                with torch.inference_mode():
                    eng._w2_f16_stage = torch.empty(w2_0.shape, device=w2_0.device, dtype=torch.float16)
        eng.sync_adapter_from_core(core)
        return eng

    @torch.inference_mode()
    def sync_adapter_from_core(self, core: Any, stream: torch.cuda.Stream | None = None) -> None:
        ctx_ptr = self._ctx_ptr
        if not ctx_ptr:
            return
        st = stream if stream is not None else self._current_stream()
        s_ptr = int(st.cuda_stream)

        # Zero-copy fast path: pass source .data_ptr() directly whenever dtype & contiguity already match!
        def _stage_f16(src: torch.Tensor, attr: str) -> int:
            if src.dtype == torch.float16 and src.is_contiguous():
                return src.data_ptr()
            buf = getattr(self, attr)
            if buf is None or buf.shape != src.shape or buf.device != src.device:
                buf = torch.empty(src.shape, device=src.device, dtype=torch.float16)
                setattr(self, attr, buf)
            buf.copy_(src)
            return buf.data_ptr()

        def _stage_f32(src: torch.Tensor, attr: str) -> int:
            if src.dtype == torch.float32 and src.is_contiguous():
                return src.data_ptr()
            buf = getattr(self, attr)
            if buf is None or buf.shape != src.shape or buf.device != src.device:
                buf = torch.empty(src.shape, device=src.device, dtype=torch.float32)
                setattr(self, attr, buf)
            buf.copy_(src)
            return buf.data_ptr()

        w_res_p = _stage_f16(core.w_res, "_w_res_f16")
        la_p = _stage_f16(core.byte_lora_a.weight, "_la_f16")
        lb_p = _stage_f16(core.byte_lora_b.weight, "_lb_f16")

        fc1_p = fc2_p = mu_p = var_p = cnt_p = 0
        bridge = core.bridge
        if bridge is not None:
            fc1_p = _stage_f16(bridge.fc1.weight, "_fc1_f16")
            fc2_p = _stage_f16(bridge.fc2.weight, "_fc2_f16")
            mu_p = _stage_f32(bridge.ema_mu, "_ema_mu_f32")
            var_p = _stage_f32(bridge.ema_var, "_ema_var_f32")
            cnt_p = bridge.ema_count.data_ptr()

        self._fn_sync_adapter(ctx_ptr, w_res_p, la_p, lb_p, fc1_p, fc2_p, mu_p, var_p, cnt_p, s_ptr)

        ctx_bridge = getattr(core, "ctx_bridge", None)
        if ctx_bridge is not None and self._fn_sync_ctx_bridge is not None:
            q_p = _stage_f16(ctx_bridge.q_proj.weight, "_ctx_q_f16")
            v_p = _stage_f16(ctx_bridge.v_proj.weight, "_ctx_v_f16")
            o_p = _stage_f16(ctx_bridge.o_proj.weight, "_ctx_o_f16")
            self._fn_sync_ctx_bridge(ctx_ptr, q_p, v_p, o_p, s_ptr)

        if getattr(core, "_gear2_w2_dirty", False):
            for l_i, blk in enumerate(core.backbone.blocks):
                w2_src = blk.w2.weight.detach()
                if w2_src.dtype == torch.float16 and w2_src.is_contiguous():
                    w2_p = w2_src.data_ptr()
                else:
                    if self._w2_f16_stage is None or self._w2_f16_stage.shape != w2_src.shape:
                        self._w2_f16_stage = torch.empty(w2_src.shape, device=w2_src.device, dtype=torch.float16)
                    self._w2_f16_stage.copy_(w2_src)
                    if stream is not None:
                        self._w2_f16_stage.record_stream(st)
                    w2_p = self._w2_f16_stage.data_ptr()
                self._fn_sync_backbone_w2(ctx_ptr, l_i, w2_p, s_ptr)
            core._gear2_w2_dirty = False

    @torch.no_grad()
    def observe_dev(
        self,
        slot_ids_i32: torch.Tensor,          # [B] int32 contiguous on CUDA
        tokens_i32: torch.Tensor,            # [B, T] int32 contiguous on CUDA
        out_z_steps_f16: torch.Tensor | None = None,  # [B, T, d_u] fp16 contiguous on CUDA
    ) -> None:
        ctx_ptr = self._ctx_ptr
        if not ctx_ptr or tokens_i32.ndim != 2:
            return
        B = tokens_i32.shape[0]
        T = tokens_i32.shape[1]
        if B <= 0 or B > self.max_b or T <= 0 or T > self.max_t:
            return
        if not slot_ids_i32.is_cuda or not tokens_i32.is_cuda or slot_ids_i32.numel() < B:
            return
        s_c = slot_ids_i32 if (slot_ids_i32.dtype == torch.int32 and slot_ids_i32.is_contiguous()) else slot_ids_i32.to(dtype=torch.int32).contiguous()
        t_c = tokens_i32 if (tokens_i32.dtype == torch.int32 and tokens_i32.is_contiguous()) else tokens_i32.to(dtype=torch.int32).contiguous()
        z_ptr = 0
        if (
            out_z_steps_f16 is not None
            and out_z_steps_f16.is_cuda
            and out_z_steps_f16.dtype == torch.float16
            and out_z_steps_f16.is_contiguous()
            and out_z_steps_f16.numel() >= B * T * self.d_u
        ):
            z_ptr = out_z_steps_f16.data_ptr()
        s_ptr = int(self._current_stream().cuda_stream)
        self._fn_observe(ctx_ptr, B, T, s_c.data_ptr(), t_c.data_ptr(), z_ptr, s_ptr)

    @torch.no_grad()
    def propose_dev(
        self,
        slot_ids_i32: torch.Tensor,          # [B] int32 contiguous
        K: int,
        h_raw_f32: torch.Tensor | None,      # [B, D] fp32 OR bf16 contiguous or None
        t1_drafts_i32: torch.Tensor | None,  # [B, K] int32 contiguous or None
        t1_mask_u8: torch.Tensor | None,     # [B, K] uint8/bool contiguous or None
        out_drafts_i32: torch.Tensor,        # [B, K] int32 contiguous
        ctx_ring_f16: torch.Tensor | None = None,  # [B, ctx_win, 256] fp16/bf16 or None
        ctx_len_i32: torch.Tensor | None = None,   # [B] int32 or None
    ) -> None:
        ctx_ptr = self._ctx_ptr
        B = slot_ids_i32.shape[0]
        K_i = int(K)
        if not ctx_ptr or B <= 0 or B > self.max_b or K_i <= 0 or K_i > self.max_k:
            return
        if (
            not slot_ids_i32.is_cuda
            or not out_drafts_i32.is_cuda
            or out_drafts_i32.dtype != torch.int32
            or not out_drafts_i32.is_contiguous()
            or out_drafts_i32.ndim != 2
            or out_drafts_i32.shape[0] != B
            or out_drafts_i32.shape[1] != K_i
        ):
            raise ValueError(
                f"propose_dev invalid out_drafts_i32: device={out_drafts_i32.device}, "
                f"dtype={out_drafts_i32.dtype}, shape={tuple(out_drafts_i32.shape)}, expected=({B}, {K_i})"
            )
        s_c = slot_ids_i32 if (slot_ids_i32.dtype == torch.int32 and slot_ids_i32.is_contiguous()) else slot_ids_i32.to(dtype=torch.int32).contiguous()
        s_ptr = int(self._current_stream().cuda_stream)

        cr: torch.Tensor | None = None
        cl: torch.Tensor | None = None
        cr_p = 0
        cl_p = 0
        if (
            self.ctx_win > 0
            and ctx_ring_f16 is not None
            and ctx_len_i32 is not None
            and ctx_ring_f16.is_cuda
            and ctx_len_i32.is_cuda
            and ctx_ring_f16.ndim == 3
            and ctx_ring_f16.shape[0] == B
            and ctx_ring_f16.shape[1] == self.ctx_win
            and ctx_ring_f16.shape[2] == 256
            and ctx_len_i32.numel() >= B
        ):
            cr = ctx_ring_f16 if (ctx_ring_f16.dtype == torch.float16 and ctx_ring_f16.is_contiguous()) else ctx_ring_f16.to(dtype=torch.float16).contiguous()
            cl = ctx_len_i32 if (ctx_len_i32.dtype == torch.int32 and ctx_len_i32.is_contiguous()) else ctx_len_i32.to(dtype=torch.int32).contiguous()
            cr_p = cr.data_ptr()
            cl_p = cl.data_ptr()

        t1_d_c: torch.Tensor | None = None
        t1_m_c: torch.Tensor | None = None
        t1_d_p = 0
        t1_m_p = 0
        if (
            t1_drafts_i32 is not None
            and t1_mask_u8 is not None
            and t1_drafts_i32.is_cuda
            and t1_mask_u8.is_cuda
            and t1_drafts_i32.ndim == 2
            and t1_mask_u8.ndim == 2
            and t1_drafts_i32.shape[0] == B
            and t1_drafts_i32.shape[1] == K_i
            and t1_mask_u8.shape[0] == B
            and t1_mask_u8.shape[1] == K_i
        ):
            t1_d_c = t1_drafts_i32 if (t1_drafts_i32.dtype == torch.int32 and t1_drafts_i32.is_contiguous()) else t1_drafts_i32.to(dtype=torch.int32).contiguous()
            if t1_mask_u8.is_contiguous() and t1_mask_u8.dtype == torch.uint8:
                t1_m_c = t1_mask_u8
            elif t1_mask_u8.is_contiguous() and t1_mask_u8.dtype == torch.bool:
                t1_m_c = t1_mask_u8.view(torch.uint8)
            else:
                t1_m_c = t1_mask_u8.to(dtype=torch.uint8).contiguous()
            t1_d_p = t1_d_c.data_ptr()
            t1_m_p = t1_m_c.data_ptr()

        h_buf: torch.Tensor | None = None
        h_p = 0
        h_is_bf16 = 0
        if (
            self.hidden_dim > 0
            and h_raw_f32 is not None
            and h_raw_f32.is_cuda
            and h_raw_f32.ndim == 2
            and h_raw_f32.shape[0] == B
            and h_raw_f32.shape[1] == self.hidden_dim
        ):
            if h_raw_f32.dtype == torch.bfloat16 and self._has_bf16_h_abi:
                h_buf = h_raw_f32 if h_raw_f32.is_contiguous() else h_raw_f32.contiguous()
                h_is_bf16 = 1
            else:
                h_buf = h_raw_f32 if (h_raw_f32.dtype == torch.float32 and h_raw_f32.is_contiguous()) else h_raw_f32.float().contiguous()
            h_p = h_buf.data_ptr()

        # Single-call C-ABI fast path (stages ctx_ring + ctx_len + h_raw + t1 in 1 kernel launch!)
        fn_full = self._fn_propose_full
        if fn_full is not None:
            fn_full(ctx_ptr, B, K_i, s_c.data_ptr(), h_p, h_is_bf16, t1_d_p, t1_m_p, cr_p, cl_p, out_drafts_i32.data_ptr(), s_ptr)
            return

        # Backward-compatible 2-call fallback for older libunispec_batch.so
        if self._fn_set_ctx_ring is not None:
            self._fn_set_ctx_ring(ctx_ptr, B, cr_p, cl_p, s_ptr)
        if h_is_bf16 and self._fn_propose_bf16 is not None:
            self._fn_propose_bf16(ctx_ptr, B, K_i, s_c.data_ptr(), h_p, t1_d_p, t1_m_p, out_drafts_i32.data_ptr(), s_ptr)
            return
        self._fn_propose(ctx_ptr, B, K_i, s_c.data_ptr(), h_p, t1_d_p, t1_m_p, out_drafts_i32.data_ptr(), s_ptr)

    @torch.no_grad()
    def propose_tree_dev(
        self,
        slot_ids_i32: torch.Tensor,          # [B] int32 contiguous
        K: int,
        h_raw: torch.Tensor | None,          # [B, D] fp32 or bf16 contiguous or None
        t1_drafts_i32: torch.Tensor | None,  # [B, K] int32 or None
        t1_mask_u8: torch.Tensor | None,     # [B, K] uint8 or None
        out_primary_i32: torch.Tensor,       # [B, K] int32 contiguous
        out_alt_tok0_i32: torch.Tensor,      # [B] int32 contiguous
        out_alt_ratio_f32: torch.Tensor,     # [B] fp32 contiguous
        out_has_fork_u8: torch.Tensor,       # [B] uint8 contiguous
        *,
        alt_ratio_thresh: float = 0.50,
        ctx_ring_f16: torch.Tensor | None = None,
        ctx_len_i32: torch.Tensor | None = None,
    ) -> bool:
        """Zero-sync GPU batched 1-fork micro-tree draft (primary [B, K] + runner-up alt_tok0 [B])."""
        B = int(slot_ids_i32.shape[0])
        if (
            not self._has_tree_abi
            or not self.ctx
            or B <= 0
            or B > self.max_b
            or int(K) <= 0
            or int(K) > self.max_k
        ):
            return False
        s_c = slot_ids_i32 if (slot_ids_i32.dtype == torch.int32 and slot_ids_i32.is_contiguous()) else slot_ids_i32.to(dtype=torch.int32).contiguous()
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        cr: torch.Tensor | None = None
        cl: torch.Tensor | None = None
        if self._has_ctx_bridge_abi:
            if ctx_ring_f16 is not None and ctx_len_i32 is not None:
                cr = ctx_ring_f16 if (ctx_ring_f16.dtype == torch.float16 and ctx_ring_f16.is_contiguous()) else ctx_ring_f16.to(dtype=torch.float16).contiguous()
                cl = ctx_len_i32 if (ctx_len_i32.dtype == torch.int32 and ctx_len_i32.is_contiguous()) else ctx_len_i32.to(dtype=torch.int32).contiguous()
                self.lib.unispec_batch_set_ctx_ring_dev(
                    self.ctx, ctypes.c_int(B), ctypes.c_void_p(cr.data_ptr()), ctypes.c_void_p(cl.data_ptr()), s_ptr
                )
            else:
                self.lib.unispec_batch_set_ctx_ring_dev(
                    self.ctx, ctypes.c_int(B), ctypes.c_void_p(0), ctypes.c_void_p(0), s_ptr
                )
        t1_d_c: torch.Tensor | None = None
        t1_m_c: torch.Tensor | None = None
        if t1_drafts_i32 is not None and t1_mask_u8 is not None:
            t1_d_c = t1_drafts_i32 if (t1_drafts_i32.dtype == torch.int32 and t1_drafts_i32.is_contiguous()) else t1_drafts_i32.to(dtype=torch.int32).contiguous()
            if t1_mask_u8.is_contiguous() and t1_mask_u8.dtype == torch.uint8:
                t1_m_c = t1_mask_u8
            elif t1_mask_u8.is_contiguous() and t1_mask_u8.dtype == torch.bool:
                t1_m_c = t1_mask_u8.view(torch.uint8)
            else:
                t1_m_c = t1_mask_u8.to(dtype=torch.uint8).contiguous()
        h_is_bf16 = 0
        h_buf = None
        if h_raw is not None:
            if h_raw.dtype == torch.bfloat16:
                h_is_bf16 = 1
                h_buf = h_raw.contiguous()
            else:
                h_buf = h_raw if (h_raw.dtype == torch.float32 and h_raw.is_contiguous()) else h_raw.float().contiguous()
        self.lib.unispec_batch_propose_tree_dev(
            self.ctx,
            ctypes.c_int(B),
            ctypes.c_int(int(K)),
            ctypes.c_void_p(s_c.data_ptr()),
            ctypes.c_void_p(h_buf.data_ptr()) if h_buf is not None else ctypes.c_void_p(0),
            ctypes.c_int(h_is_bf16),
            ctypes.c_void_p(t1_d_c.data_ptr()) if t1_d_c is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(t1_m_c.data_ptr()) if t1_m_c is not None else ctypes.c_void_p(0),
            ctypes.c_float(float(alt_ratio_thresh)),
            ctypes.c_void_p(out_primary_i32.data_ptr()),
            ctypes.c_void_p(out_alt_tok0_i32.data_ptr()),
            ctypes.c_void_p(out_alt_ratio_f32.data_ptr()),
            ctypes.c_void_p(out_has_fork_u8.data_ptr()),
            s_ptr,
        )
        return True

    @torch.no_grad()
    def fused_trie_walk_dev(
        self,
        z_eff_f16: torch.Tensor,             # [B, d_u] fp16 contiguous
        out_tok_i32: torch.Tensor,           # [B] int32 contiguous
        out_logp_f32: torch.Tensor | None = None,
        out_steps_i32: torch.Tensor | None = None,
    ) -> bool:
        """Standalone persistent early-exit Byte-Trie fallback kernel on arbitrary z_eff [B, d_u]."""
        B = int(z_eff_f16.shape[0])
        if not self._has_fused_trie_abi or not self.ctx or B <= 0 or B > self.max_b:
            return False
        z_c = z_eff_f16 if (z_eff_f16.dtype == torch.float16 and z_eff_f16.is_contiguous()) else z_eff_f16.half().contiguous()
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        self.lib.unispec_batch_fused_trie_walk_dev(
            self.ctx,
            ctypes.c_int(B),
            ctypes.c_void_p(z_c.data_ptr()),
            ctypes.c_void_p(out_tok_i32.data_ptr()),
            ctypes.c_void_p(out_logp_f32.data_ptr()) if out_logp_f32 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_steps_i32.data_ptr()) if out_steps_i32 is not None else ctypes.c_void_p(0),
            s_ptr,
        )
        return True

    @torch.no_grad()
    def moe_knapsack_dev(
        self,
        drafts_i32_inout: torch.Tensor,  # [B, K] int32 contiguous
        m_moe_spare: int,
        min_cum_surv: float = 0.25,
        *,
        graph_bucket_tokens: int = 0,
        moe_active_experts: int = 0,
        moe_total_experts: int = 0,
        moe_footprint_weight: float = 0.0,
        surv_override_f32: torch.Tensor | None = None,
        out_k_per_req_i32: torch.Tensor | None = None,
    ) -> bool:
        """Apply parallel GPU MoE knapsack masking in-place.

        Returns ``True`` when dispatched to the native CUDA kernel, or ``False`` without
        mutating inputs when ``(B, K)`` exceeds engine capacity or required extended ABI
        is unavailable so callers can cleanly fall back.
        """
        if (
            not self.ctx
            or drafts_i32_inout.ndim != 2
            or not drafts_i32_inout.is_cuda
            or drafts_i32_inout.dtype != torch.int32
            or not drafts_i32_inout.is_contiguous()
        ):
            return False
        B, K = int(drafts_i32_inout.shape[0]), int(drafts_i32_inout.shape[1])
        if B <= 0 or B > self.max_b or K <= 0 or K > self.max_k:
            return False
        eff_spare = max(0, int(m_moe_spare))
        eff_gb = max(0, int(graph_bucket_tokens))
        eff_moe_act = max(0, int(moe_active_experts))
        eff_moe_tot = max(0, int(moe_total_experts))
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        needs_ex = (
            eff_gb > 0
            or eff_moe_tot > 0
            or surv_override_f32 is not None
            or out_k_per_req_i32 is not None
        )
        if needs_ex:
            if not self._has_knapsack_ex_abi:
                return False
            surv_c = None
            if surv_override_f32 is not None:
                if not surv_override_f32.is_cuda or tuple(surv_override_f32.shape) != (B, K):
                    return False
                surv_c = (
                    surv_override_f32
                    if (surv_override_f32.dtype == torch.float32 and surv_override_f32.is_contiguous())
                    else surv_override_f32.float().contiguous()
                )
            if out_k_per_req_i32 is not None:
                if (
                    not out_k_per_req_i32.is_cuda
                    or out_k_per_req_i32.dtype != torch.int32
                    or not out_k_per_req_i32.is_contiguous()
                    or out_k_per_req_i32.numel() < B
                ):
                    return False
            self.lib.unispec_batch_moe_knapsack_ex_dev(
                self.ctx,
                ctypes.c_int(B),
                ctypes.c_int(K),
                ctypes.c_int(eff_spare),
                ctypes.c_float(float(min_cum_surv)),
                ctypes.c_int(eff_gb),
                ctypes.c_int(eff_moe_act),
                ctypes.c_int(eff_moe_tot),
                ctypes.c_float(float(moe_footprint_weight)),
                ctypes.c_void_p(surv_c.data_ptr()) if surv_c is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(drafts_i32_inout.data_ptr()),
                ctypes.c_void_p(out_k_per_req_i32.data_ptr()) if out_k_per_req_i32 is not None else ctypes.c_void_p(0),
                s_ptr,
            )
            return True
        self.lib.unispec_batch_moe_knapsack_dev(
            self.ctx,
            ctypes.c_int(B),
            ctypes.c_int(K),
            ctypes.c_int(eff_spare),
            ctypes.c_float(float(min_cum_surv)),
            ctypes.c_void_p(drafts_i32_inout.data_ptr()),
            s_ptr,
        )
        return True

    @torch.no_grad()
    def reset_slots_dev(self, slot_ids_i32: torch.Tensor) -> None:
        B = int(slot_ids_i32.shape[0])
        if B == 0:
            return
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        self.lib.unispec_batch_reset_slots_dev(
            self.ctx, ctypes.c_int(B), ctypes.c_void_p(slot_ids_i32.data_ptr()), s_ptr
        )

    @torch.no_grad()
    def reset_all(self) -> None:
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        self.lib.unispec_batch_reset_all(self.ctx, s_ptr)

    def __del__(self) -> None:
        ctx_ptr = getattr(self, "_ctx_ptr", 0)
        if ctx_ptr:
            self._ctx_ptr = 0
            self.ctx = None
            try:
                if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                    _DEFERRED_DESTROY.append((self.lib, ctx_ptr))
                    return
            except Exception:
                pass
            try:
                self.lib.unispec_batch_destroy(ctx_ptr)
            except Exception:
                pass
