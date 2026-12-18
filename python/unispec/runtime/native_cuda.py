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
            lib.unispec_batch_sync_adapter_dev.restype = None
            lib.unispec_batch_sync_backbone_w2_dev.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.unispec_batch_sync_backbone_w2_dev.restype = None
            lib.unispec_batch_observe_dev.restype = None
            lib.unispec_batch_propose_dev.restype = None
            lib.unispec_batch_moe_knapsack_dev.restype = None
            lib.unispec_batch_reset_slots_dev.restype = None
            lib.unispec_batch_reset_all.restype = None
            lib.unispec_batch_destroy.restype = None
            _LIB_CACHE = lib
            return lib
        except OSError as exc:
            logger.warning("UniSpec failed to load native CUDA batch library %s: %s", p, exc)
            continue
    return None


class NativeCudaBatchEngine:
    """Zero-copy GPU wrapper around `UniSpecBatchCtx*` in `libunispec_batch.so`."""

    def __init__(self, lib: ctypes.CDLL, ctx: int, *, d_u: int, hidden_dim: int, max_slots: int) -> None:
        self.lib = lib
        self.ctx = ctypes.c_void_p(ctx)
        self.d_u = int(d_u)
        self.hidden_dim = int(hidden_dim)
        self.max_slots = int(max_slots)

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

    @classmethod
    def from_core(cls, core: Any, *, max_slots: int = 256, max_walk_steps: int = 20) -> NativeCudaBatchEngine | None:
        lib = load_native_batch_lib()
        if lib is None or core.trie is None:
            return None

        cfg = core.cfg
        d_u = int(cfg.d_u)
        n_layers = int(cfg.n_layers)
        mlp_inter = int(core.backbone.blocks[0].w2.in_features)
        hd = int(cfg.byte_head_dim)
        every_step_z = 1 if bool(cfg.every_step_z) else 0
        hidden_dim = int(core.bridge.target_dim) if core.bridge is not None else 0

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

        ctx = lib.unispec_batch_create(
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
        if not ctx:
            return None

        eng = cls(lib, int(ctx), d_u=d_u, hidden_dim=hidden_dim, max_slots=max_slots)
        eng.sync_adapter_from_core(core)
        return eng

    @torch.no_grad()
    def sync_adapter_from_core(self, core: Any, stream: torch.cuda.Stream | None = None) -> None:
        if not self.ctx:
            return
        st = stream if stream is not None else torch.cuda.current_stream()
        s_ptr = ctypes.c_void_p(int(st.cuda_stream))

        if self._w_res_f16 is None:
            self._w_res_f16 = torch.empty_like(core.w_res, dtype=torch.float16)
            self._la_f16 = torch.empty_like(core.byte_lora_a.weight, dtype=torch.float16)
            self._lb_f16 = torch.empty_like(core.byte_lora_b.weight, dtype=torch.float16)
            if core.bridge is not None:
                self._fc1_f16 = torch.empty_like(core.bridge.fc1.weight, dtype=torch.float16)
                self._fc2_f16 = torch.empty_like(core.bridge.fc2.weight, dtype=torch.float16)
                self._ema_mu_f32 = torch.empty_like(core.bridge.ema_mu, dtype=torch.float32)
                self._ema_var_f32 = torch.empty_like(core.bridge.ema_var, dtype=torch.float32)

        self._w_res_f16.copy_(core.w_res)
        self._la_f16.copy_(core.byte_lora_a.weight)
        self._lb_f16.copy_(core.byte_lora_b.weight)

        fc1_p = fc2_p = mu_p = var_p = cnt_p = ctypes.c_void_p(0)
        if core.bridge is not None and self._fc1_f16 is not None and self._fc2_f16 is not None:
            self._fc1_f16.copy_(core.bridge.fc1.weight)
            self._fc2_f16.copy_(core.bridge.fc2.weight)
            self._ema_mu_f32.copy_(core.bridge.ema_mu)
            self._ema_var_f32.copy_(core.bridge.ema_var)
            fc1_p = ctypes.c_void_p(self._fc1_f16.data_ptr())
            fc2_p = ctypes.c_void_p(self._fc2_f16.data_ptr())
            mu_p = ctypes.c_void_p(self._ema_mu_f32.data_ptr())
            var_p = ctypes.c_void_p(self._ema_var_f32.data_ptr())
            cnt_p = ctypes.c_void_p(core.bridge.ema_count.data_ptr())

        self.lib.unispec_batch_sync_adapter_dev(
            self.ctx,
            ctypes.c_void_p(self._w_res_f16.data_ptr()),
            ctypes.c_void_p(self._la_f16.data_ptr()),
            ctypes.c_void_p(self._lb_f16.data_ptr()),
            fc1_p, fc2_p, mu_p, var_p, cnt_p,
            s_ptr,
        )
        if getattr(core, "ctx_bridge", None) is not None and self._has_ctx_bridge_abi:
            if self._ctx_q_f16 is None:
                self._ctx_q_f16 = torch.empty_like(core.ctx_bridge.q_proj.weight, dtype=torch.float16)
                self._ctx_v_f16 = torch.empty_like(core.ctx_bridge.v_proj.weight, dtype=torch.float16)
                self._ctx_o_f16 = torch.empty_like(core.ctx_bridge.o_proj.weight, dtype=torch.float16)
            self._ctx_q_f16.copy_(core.ctx_bridge.q_proj.weight)
            self._ctx_v_f16.copy_(core.ctx_bridge.v_proj.weight)
            self._ctx_o_f16.copy_(core.ctx_bridge.o_proj.weight)
            self.lib.unispec_batch_sync_ctx_bridge_dev(
                self.ctx,
                ctypes.c_void_p(self._ctx_q_f16.data_ptr()),
                ctypes.c_void_p(self._ctx_v_f16.data_ptr()),
                ctypes.c_void_p(self._ctx_o_f16.data_ptr()),
                s_ptr,
            )
        if getattr(core, "_gear2_w2_dirty", False):
            for l_i, blk in enumerate(core.backbone.blocks):
                w2_f16 = blk.w2.weight.detach().to(dtype=torch.float16).contiguous()
                self.lib.unispec_batch_sync_backbone_w2_dev(
                    self.ctx,
                    ctypes.c_int(l_i),
                    ctypes.c_void_p(w2_f16.data_ptr()),
                    s_ptr,
                )
            core._gear2_w2_dirty = False

    @torch.no_grad()
    def observe_dev(
        self,
        slot_ids_i32: torch.Tensor,          # [B] int32 contiguous on CUDA
        tokens_i32: torch.Tensor,            # [B, T] int32 contiguous on CUDA
        out_z_steps_f16: torch.Tensor | None = None,  # [B, T, d_u] fp16 contiguous on CUDA
    ) -> None:
        B, T = int(tokens_i32.shape[0]), int(tokens_i32.shape[1])
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        z_ptr = ctypes.c_void_p(out_z_steps_f16.data_ptr()) if out_z_steps_f16 is not None else ctypes.c_void_p(0)
        self.lib.unispec_batch_observe_dev(
            self.ctx,
            ctypes.c_int(B),
            ctypes.c_int(T),
            ctypes.c_void_p(slot_ids_i32.data_ptr()),
            ctypes.c_void_p(tokens_i32.data_ptr()),
            z_ptr,
            s_ptr,
        )

    @torch.no_grad()
    def propose_dev(
        self,
        slot_ids_i32: torch.Tensor,          # [B] int32 contiguous
        K: int,
        h_raw_f32: torch.Tensor | None,      # [B, D] fp32 contiguous or None
        t1_drafts_i32: torch.Tensor | None,  # [B, K] int32 contiguous or None
        t1_mask_u8: torch.Tensor | None,     # [B, K] uint8/bool contiguous or None
        out_drafts_i32: torch.Tensor,        # [B, K] int32 contiguous
        ctx_ring_f16: torch.Tensor | None = None,  # [B, 32, 256] fp16/bf16 or None
        ctx_len_i32: torch.Tensor | None = None,   # [B] int32 or None
    ) -> None:
        B = int(slot_ids_i32.shape[0])
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        if self._has_ctx_bridge_abi:
            if ctx_ring_f16 is not None and ctx_len_i32 is not None:
                cr = ctx_ring_f16.to(dtype=torch.float16).contiguous()
                cl = ctx_len_i32.to(dtype=torch.int32).contiguous()
                self.lib.unispec_batch_set_ctx_ring_dev(
                    self.ctx, ctypes.c_int(B), ctypes.c_void_p(cr.data_ptr()), ctypes.c_void_p(cl.data_ptr()), s_ptr
                )
            else:
                self.lib.unispec_batch_set_ctx_ring_dev(
                    self.ctx, ctypes.c_int(B), ctypes.c_void_p(0), ctypes.c_void_p(0), s_ptr
                )
        self.lib.unispec_batch_propose_dev(
            self.ctx,
            ctypes.c_int(B),
            ctypes.c_int(int(K)),
            ctypes.c_void_p(slot_ids_i32.data_ptr()),
            ctypes.c_void_p(h_raw_f32.data_ptr()) if h_raw_f32 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(t1_drafts_i32.data_ptr()) if t1_drafts_i32 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(t1_mask_u8.data_ptr()) if t1_mask_u8 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_drafts_i32.data_ptr()),
            s_ptr,
        )

    @torch.no_grad()
    def moe_knapsack_dev(
        self,
        drafts_i32_inout: torch.Tensor,  # [B, K] int32 contiguous
        m_moe_spare: int,
        min_cum_surv: float = 0.25,
    ) -> None:
        B, K = int(drafts_i32_inout.shape[0]), int(drafts_i32_inout.shape[1])
        s_ptr = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        self.lib.unispec_batch_moe_knapsack_dev(
            self.ctx,
            ctypes.c_int(B),
            ctypes.c_int(K),
            ctypes.c_int(int(m_moe_spare)),
            ctypes.c_float(float(min_cum_surv)),
            ctypes.c_void_p(drafts_i32_inout.data_ptr()),
            s_ptr,
        )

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
        if getattr(self, "ctx", None):
            try:
                self.lib.unispec_batch_destroy(self.ctx)
            except Exception:
                pass
            self.ctx = None
