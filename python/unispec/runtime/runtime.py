"""Zero-Weight, Model- & Engine-Agnostic `UniSpecRuntime` (4-Hook Contract).

Contract:
    runtime.mount(vocab_bytes, eos_token_ids, hidden_dim=None, tp_group=None, ...)
    runtime.observe(slot_ids, token_ids, accepted_mask=None, hidden=None,
                    target_topk_ids=None, target_topk_logprobs=None)
    runtime.propose(slot_ids, K=5) -> Tensor[B, K]  # int32 (-1 for abstained tail)
    runtime.on_finish(slot_ids) -> None

Key Invariants:
  - Zero access to target `embed_tokens` or `lm_head` weights.
  - `committed_state[max_slots, n_layers, d_u]` is strictly pure-token and ONLY mutated inside
    `observe()` (never in `propose()`), guaranteeing bit-exact state across Tier-1 early-exits,
    neural drafts, `B > 32` bypasses, and rejections.
  - Zero CPU-GPU synchronizations inside `observe()` and `propose()` (`sync_debug_mode="error"`).
  - Bucketed CUDA graphs (`B in {1, 2, 4, 8, 16, 32}`) with 0 recaptures across async weight swaps.
  - Rank-0 TP master (`0 MB` on ranks `1..TP-1`, `<1 KB` `int32[B, K]` broadcast).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Sequence

logger = logging.getLogger(__name__)

import torch
import torch.distributed as dist

from .async_trainer import AsyncAdapterTrainer, ReplayConfig
from .core_1d_s2 import Core1DS2, Core1DS2Config
from .native_cuda import NativeCudaBatchEngine
from .supercharge import allocate_knapsack_k
from .vocab_bytes import VocabTable, build_vocab_table


@dataclass
class RuntimeConfig:
    core: Core1DS2Config = field(default_factory=Core1DS2Config)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    max_slots: int = 256
    history_window: int = 4096
    prompt_s2_warmup_tokens: int = 128
    max_draft_batch: int = 128
    graph_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    enable_tier1: bool = True
    tier1_max_ngram: int = 8
    # None = auto (enabled on CPU/MPS/XPU or eager CUDA; disabled on CUDA-graph steady-state to preserve 0 host syncs)
    enable_lazy_neural_flush: bool | None = None
    enable_cuda_graphs: bool = True
    eager_capture_on_mount: bool = False
    eager_capture_k: int = 5
    eager_capture_k_values: tuple[int, ...] | None = None
    enable_online_training: bool = True
    adapter_cache_dir: str | None = None
    adapter_save_every_swaps: int = 20
    alpha_min: float = 0.05
    probe_interval: int = 32
    probe_k: int = 2
    enable_knapsack: bool = False
    m_budget: int = 256
    knapsack_min_marginal_gain: float = 0.15
    moe_spare_ratio: float = 0.55
    use_native_cuda_batch: bool = True
    enable_roofline_guard: bool = False
    roofline_margin: float = 1.03
    dtype: torch.dtype = torch.bfloat16
    device: str = "cuda"


class _RooflineBucket:
    __slots__ = ("t_ar_ms", "t_spec_ms", "ar_samples", "spec_samples", "rolling_tau", "auto_shadow", "shadow_steps")

    def __init__(self) -> None:
        self.t_ar_ms: float = 0.0
        self.t_spec_ms: float = 0.0
        self.ar_samples: int = 0
        self.spec_samples: int = 0
        self.rolling_tau: float = 1.5
        self.auto_shadow: bool = False
        self.shadow_steps: int = 0


class LiveStepCostRoofline:
    """Enforces a `>= 1.00x` Vanilla AR floor per batch bucket via live `t_spec / t_ar` vs. rolling `tau` auto-shadowing."""

    _BUCKETS = (1, 4, 8, 16, 32, 64, 128)

    def __init__(self, *, margin: float = 1.03, min_samples: int = 8, probe_interval: int = 32) -> None:
        self.margin = float(margin)
        self.min_samples = int(min_samples)
        self.probe_interval = max(1, int(probe_interval))
        self._buckets: dict[int, _RooflineBucket] = {}
        self._last_bucket: int = 1
        self._cal_ar_target: int = max(3, min(4, self.min_samples))
        self._global_t_ar_ms: float = 0.0
        self._global_ar_samples: int = 0

    @classmethod
    def _bucket_for(cls, batch_size: int) -> int:
        b = max(1, int(batch_size))
        for cap in cls._BUCKETS:
            if b <= cap:
                return cap
        return cls._BUCKETS[-1]

    def _get(self, batch_size: int = 1) -> _RooflineBucket:
        bk = self._bucket_for(batch_size)
        st = self._buckets.get(bk)
        if st is None:
            st = _RooflineBucket()
            self._buckets[bk] = st
        return st

    def record_step(
        self,
        step_ms: float,
        *,
        is_spec: bool,
        committed_tokens: int = 1,
        batch_size: int = 1,
    ) -> None:
        if step_ms <= 0.0:
            return
        bk = self._bucket_for(batch_size)
        self._last_bucket = bk
        st = self._get(bk)
        ema = 0.15
        if is_spec:
            st.t_spec_ms = step_ms if st.spec_samples == 0 else (1.0 - ema) * st.t_spec_ms + ema * step_ms
            st.spec_samples += 1
            tau_obs = float(max(1, committed_tokens)) / float(max(1, batch_size))
            st.rolling_tau = tau_obs if st.spec_samples == 1 else (1.0 - ema) * st.rolling_tau + ema * tau_obs
        else:
            st.t_ar_ms = step_ms if st.ar_samples == 0 else (1.0 - ema) * st.t_ar_ms + ema * step_ms
            st.ar_samples += 1
            self._global_t_ar_ms = (
                step_ms if self._global_ar_samples == 0 else (1.0 - ema) * self._global_t_ar_ms + ema * step_ms
            )
            self._global_ar_samples += 1

        eff_ar_samples = st.ar_samples if st.ar_samples >= self._cal_ar_target else self._global_ar_samples
        eff_t_ar = st.t_ar_ms if st.ar_samples >= self._cal_ar_target else self._global_t_ar_ms
        if eff_ar_samples >= self._cal_ar_target and st.spec_samples >= self.min_samples and eff_t_ar > 0.0:
            ratio = st.t_spec_ms / max(1e-3, eff_t_ar)
            st.auto_shadow = st.rolling_tau < (self.margin * ratio)

    def should_shadow(self, batch_size: int | None = None) -> bool:
        bk = self._last_bucket if batch_size is None else self._bucket_for(batch_size)
        st = self._buckets.get(bk)
        if st is None:
            return False
        # One-time 4-step AR baseline calibration per batch bucket once min_samples spec steps exist
        eff_ar = st.ar_samples if batch_size is not None else max(st.ar_samples, self._global_ar_samples)
        if st.spec_samples >= self.min_samples and eff_ar < self._cal_ar_target and not st.auto_shadow:
            return True
        if not st.auto_shadow:
            return False
        st.shadow_steps += 1
        if (st.shadow_steps % self.probe_interval) == 0:
            return False
        return True

    @property
    def t_ar_ms(self) -> float:
        st = self._get(self._last_bucket)
        return st.t_ar_ms if st.ar_samples > 0 else self._global_t_ar_ms

    @property
    def t_spec_ms(self) -> float:
        return self._get(self._last_bucket).t_spec_ms

    @property
    def ar_samples(self) -> int:
        st = self._get(self._last_bucket)
        return st.ar_samples if st.ar_samples > 0 else self._global_ar_samples

    @property
    def spec_samples(self) -> int:
        return self._get(self._last_bucket).spec_samples

    @property
    def rolling_tau(self) -> float:
        return self._get(self._last_bucket).rolling_tau

    @property
    def auto_shadow(self) -> bool:
        return self._get(self._last_bucket).auto_shadow

    @auto_shadow.setter
    def auto_shadow(self, val: bool) -> None:
        b = bool(val)
        self._get(self._last_bucket).auto_shadow = b
        for st in self._buckets.values():
            st.auto_shadow = b

    @property
    def step_ratio(self) -> float:
        st = self._get(self._last_bucket)
        eff_ar = st.t_ar_ms if st.ar_samples > 0 else self._global_t_ar_ms
        if eff_ar <= 0.0 or st.spec_samples == 0:
            return 1.0
        return st.t_spec_ms / max(1e-3, eff_ar)

    def reset(self) -> None:
        self._buckets.clear()
        self._last_bucket = 1
        self._global_t_ar_ms = 0.0
        self._global_ar_samples = 0
        self._shadow_steps = 0


class _GpuTier1SuffixRing:
    """Zero-sync pure-GPU local suffix matcher over `slot_history[max_slots, W]` (CUDA-graph safe).

    Scans the trailing window of each active slot in parallel on GPU without any `.item()` or
    host-device syncs, returning `(t1_drafts: int32[B, K], t1_mask: bool[B, K])`.
    """

    def __init__(self, max_slots: int, window: int, device: torch.device) -> None:
        self.max_slots = int(max_slots)
        self.window = int(window)
        self.device = device
        self.hist = torch.full((self.max_slots, self.window), -1, dtype=torch.int32, device=device)
        self.lens = torch.zeros((self.max_slots,), dtype=torch.int32, device=device)
        self._w_arange = torch.arange(self.window, dtype=torch.long, device=device).unsqueeze(0)

    @torch.no_grad()
    def reset_slots(self, slot_ids: torch.Tensor) -> None:
        s = slot_ids.to(device=self.device, dtype=torch.long)
        self.hist[s] = -1
        self.lens[s] = 0

    @torch.no_grad()
    def append_tokens(
        self,
        slot_ids: torch.Tensor,
        token_ids: torch.Tensor,
        valid_slot: torch.Tensor | None = None,
    ) -> None:
        """Append `[B, T]` tokens into `hist[slot_ids]` with zero host sync (shifts left if full)."""
        s = slot_ids.to(device=self.device, dtype=torch.long)
        toks = token_ids.to(device=self.device, dtype=torch.int32)
        if toks.ndim == 1:
            toks = toks.unsqueeze(1)
        B, T = toks.shape
        if T == 0:
            return
        vs = valid_slot.to(device=self.device, dtype=torch.bool) if valid_slot is not None else None
        if T >= self.window:
            new_h = toks[:, -self.window :]
            new_l = torch.full((B,), self.window, dtype=torch.int32, device=self.device)
            if vs is not None:
                self.hist[s] = torch.where(vs.unsqueeze(1), new_h, self.hist[s])
                self.lens[s] = torch.where(vs, new_l, self.lens[s])
            else:
                self.hist[s] = new_h
                self.lens[s] = new_l
            return
        if T <= 16:
            # Single-pass shift-and-scatter over [B, W] (zero torch.cat loop, 6x less bandwidth, CUDA-graphable)
            cur = self.hist[s]
            n_valid = (toks >= 0).sum(dim=1).to(torch.long)  # [B]
            if vs is not None:
                n_valid = torch.where(vs, n_valid, torch.zeros_like(n_valid))
            base_idx = self._w_arange + n_valid.unsqueeze(1)  # [B, W]
            in_old = base_idx < self.window
            old_vals = cur.gather(1, base_idx.clamp(max=self.window - 1))
            new_pos = (base_idx - self.window).clamp(0, T - 1)
            new_vals = toks.gather(1, new_pos)
            self.hist[s] = torch.where(in_old, old_vals, new_vals)
            self.lens[s] = (self.lens[s] + n_valid.to(torch.int32)).clamp(max=self.window)
            return
        # Always maintain right-aligned trailing window in hist[s] (zero branching, zero sync!)
        cur = self.hist[s]  # [B, W]
        shifted = torch.cat([cur[:, T:], toks], dim=1)
        new_l = (self.lens[s] + T).clamp(max=self.window)
        if vs is not None:
            self.hist[s] = torch.where(vs.unsqueeze(1), shifted, cur)
            self.lens[s] = torch.where(vs, new_l, self.lens[s])
        else:
            self.hist[s] = shifted
            self.lens[s] = new_l
        self.lens[s] = (self.lens[s] + T).clamp(max=self.window)

    @torch.no_grad()
    def propose_batch_with_mlen(
        self, slot_ids: torch.Tensor, K: int, *, max_ngram: int = 8
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-GPU 2..8-gram exact suffix match with confidence-scaled horizon caps (zero sync).

        Longest match wins (`score = pos + m * 100_000`), most-recent wins ties:
          - `mlen >= 4`: full `K` (supports `K <= 15` Tier-1 fast-exit!)
          - `mlen == 3`: `min(K, 9)`
          - `mlen == 2`: `min(K, 2)` (lets neural Core1DS2 finish remaining steps instead of
            overwriting with low-confidence 2-gram continuations)
        """
        s = slot_ids.to(device=self.device, dtype=torch.long)
        B = s.shape[0]
        W = self.window
        K = int(K)
        h = self.hist[s]  # [B, W], most recent token is at W - 1

        max_m = max(2, min(int(max_ngram), 8, W - 2 - K))
        start_pos = max_m - 1
        search_end = W - 1 - K
        if K <= 0 or search_end <= start_pos:
            return (
                torch.full((B, max(0, K)), -1, dtype=torch.int32, device=self.device),
                torch.zeros((B, max(0, K)), dtype=torch.bool, device=self.device),
                torch.zeros((B,), dtype=torch.int32, device=self.device),
            )

        # Match trailing m-grams (m = 2..max_m) across positions [start_pos .. search_end - 1]
        pos_idx = torch.arange(start_pos, search_end, device=self.device, dtype=torch.int32).unsqueeze(0)
        score = torch.full((B, search_end - start_pos), -1, dtype=torch.int32, device=self.device)

        t1 = h[:, -1].unsqueeze(1)
        t2 = h[:, -2].unsqueeze(1)
        cur_match = (t1 >= 0) & (t2 >= 0) & (h[:, start_pos:search_end] == t1) & (h[:, start_pos - 1 : search_end - 1] == t2)
        score = torch.where(cur_match, pos_idx + 200_000, score)

        for m in range(3, max_m + 1):
            tm = h[:, -m].unsqueeze(1)
            pm = h[:, start_pos - (m - 1) : search_end - (m - 1)]
            cur_match = cur_match & (tm >= 0) & (pm == tm)
            score = torch.where(cur_match, pos_idx + (m * 100_000), score)

        best_score, rel_idx = score.max(dim=1)  # [B]
        has_hit = best_score >= 0
        best_mlen = torch.where(has_hit, best_score // 100_000, torch.zeros_like(best_score))
        best_pos = rel_idx.to(torch.long) + start_pos  # index in [0..W-1]

        # Confidence-scaled horizon cap: mlen>=4 -> K, mlen==3 -> min(K, 9), mlen==2 -> min(K, 2)
        cap_k = torch.where(
            best_mlen >= 4,
            torch.full_like(best_mlen, K),
            torch.where(
                best_mlen == 3,
                torch.full_like(best_mlen, min(K, 9)),
                torch.where(best_mlen == 2, torch.full_like(best_mlen, min(K, 2)), torch.zeros_like(best_mlen)),
            ),
        )

        k_offs = torch.arange(1, K + 1, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, K]
        gather_idx = (best_pos.unsqueeze(1) + k_offs).clamp(0, W - 1)  # [B, K]
        drafts = h.gather(1, gather_idx)  # [B, K]
        mask = has_hit.unsqueeze(1) & (k_offs <= cap_k.unsqueeze(1)) & (drafts >= 0)
        drafts = torch.where(mask, drafts, torch.full_like(drafts, -1))
        return drafts, mask, best_mlen

    @torch.no_grad()
    def propose_batch(self, slot_ids: torch.Tensor, K: int, *, max_ngram: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-GPU 2..8-gram exact suffix match over right-aligned trailing window (zero sync)."""
        drafts, mask, _ = self.propose_batch_with_mlen(slot_ids, K, max_ngram=max_ngram)
        return drafts, mask


def compute_adapter_cache_path(
    cache_dir: str | Path,
    vocab_bytes: Sequence[bytes],
    hidden_dim: int | None,
    model_id: str | None = None,
) -> Path:
    """Deterministic adapter cache filename keyed by `(model_id, sha256(vocab_bytes)[:8], hidden_dim)`."""
    h = hashlib.sha256()
    for b in vocab_bytes:
        h.update(b)
        h.update(b"\x00")
    vhash = h.hexdigest()[:8]
    raw_id = str(model_id or "model")
    mhash = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:8]
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("_")[:32] or "model"
    d_tag = int(hidden_dim) if (hidden_dim is not None and int(hidden_dim) > 0) else 0
    return Path(cache_dir) / f"{safe_id}_{mhash}_{vhash}_d{d_tag}.safetensors"


class UniSpecRuntime:
    """Unified Zero-Weight, Zero-Sync Speculative Runtime (`1D_S2` + Tier-1 + Async Replay + TP Broadcast)."""

    def __init__(self, cfg: RuntimeConfig | None = None) -> None:
        self.cfg = cfg or RuntimeConfig()
        req_dev = str(self.cfg.device)
        if req_dev.startswith("cuda") and not torch.cuda.is_available():
            req_dev = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
        elif req_dev.startswith("xpu") and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            req_dev = "cpu"
        self.device = torch.device(req_dev)
        self.dtype = self.cfg.dtype if self.device.type in ("cuda", "xpu") else torch.float32

        self.mounted: bool = False
        self.tp_group: Any = None
        self.tp_rank: int = 0
        self.tp_src_rank: int = 0
        self.is_tp_master: bool = True

        self.vocab: VocabTable | None = None
        self.core: Core1DS2 | None = None
        self.trainer: AsyncAdapterTrainer | None = None
        self.tier1: _GpuTier1SuffixRing | None = None

        # Pure-token committed state (ONLY mutated inside observe(), NEVER inside propose()!)
        self.committed_state: torch.Tensor | None = None  # [max_slots, n_layers, d_u]
        self.committed_z: torch.Tensor | None = None      # [max_slots, d_u]
        self.slot_last_h: torch.Tensor | None = None      # [max_slots, D]
        self.slot_has_h: torch.Tensor | None = None       # [max_slots] bool
        self.pending_neural_toks: torch.Tensor | None = None  # [max_slots, 32] int32 (lazy Tier-1 deferral)
        self.pending_neural_len: torch.Tensor | None = None   # [max_slots] int32

        # Pure-GPU rolling acceptance & circuit-breaker counters (zero host sync!)
        self.alpha_ema: torch.Tensor | None = None        # fp32[1]
        self.slot_alpha_ema: torch.Tensor | None = None   # fp32[max_slots]
        self.observe_steps: torch.Tensor | None = None    # int64[1]
        self.propose_steps: torch.Tensor | None = None    # int64[1]

        # Bucketed CUDA-graph pools keyed by (B_bucket, K) / (B_bucket, T) sharing one memory pool
        self._cg_pool: dict[tuple[int, int], dict[str, Any]] = {}
        self._obs_cg_pool: dict[tuple[int, int], dict[str, Any]] = {}
        self._cg_mem_pool: Any = None
        self.graph_capture_count: int = 0
        self.obs_graph_capture_count: int = 0
        self._auto_adapter_path: Path | None = None
        self._last_saved_swaps: int = 0
        self._native: NativeCudaBatchEngine | None = None
        self._native_z_scratch: torch.Tensor | None = None
        self._native_out_scratch: torch.Tensor | None = None
        self._native_ema_dirty: bool = False
        self._adapter_loaded: bool = False
        self._init_ema_snapshot: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._bypass_override: bool | None = None
        self._hud_stop_event: threading.Event | None = None
        self._hud_thread: threading.Thread | None = None
        self._hud_paused: bool = False
        self._hud_last_k: int = 5
        self._hud_committed_tokens: int = 0
        self._hud_requests_finished: int = 0
        self._slot_tenants: dict[int, str] = {}
        self.roofline = LiveStepCostRoofline(
            margin=self.cfg.roofline_margin,
            probe_interval=self.cfg.probe_interval,
        )

    def mount(
        self,
        vocab_bytes: Sequence[bytes],
        eos_token_ids: Sequence[int],
        *,
        hidden_dim: int | None = None,
        tp_group: Any | None = None,
        pretrained_ckpt: str | Path | None = None,
        adapter_path: str | Path | None = None,
        model_id: str | None = None,
    ) -> None:
        """Mount zero-weight `1D_S2` universal runtime onto any model's `vocab_bytes`."""
        # Unwrap vLLM / SGLang GroupCoordinator -> raw PyTorch NCCL CUDA ProcessGroup
        if tp_group is not None and hasattr(tp_group, "device_group") and tp_group.device_group is not None:
            tp_group = tp_group.device_group
        self.tp_group = tp_group
        if tp_group is not None and dist.is_initialized():
            self.tp_rank = int(dist.get_rank(tp_group))
            # Source global rank for rank 0 of tp_group
            self.tp_src_rank = int(dist.get_global_rank(tp_group, 0)) if hasattr(dist, "get_global_rank") else 0
            self.is_tp_master = self.tp_rank == 0
        else:
            self.tp_rank = 0
            self.tp_src_rank = 0
            self.is_tp_master = True

        self._cg_pool.clear()
        self._obs_cg_pool.clear()
        self._cg_mem_pool = torch.cuda.graphs.graph_pool_handle() if self.device.type == "cuda" else None
        self.graph_capture_count = 0
        self.obs_graph_capture_count = 0

        if not self.is_tp_master:
            # Non-master TP ranks allocate 0 MB of UniSpec model/trie/replay state!
            self.mounted = True
            return

        self.vocab = build_vocab_table(vocab_bytes, eos_token_ids, device=self.device)
        # Gate 8: Air-gapped VPC boot via UNISPEC_MODEL_PATH, or auto-download `unispec-v1` from HuggingFace
        if pretrained_ckpt is None:
            env_ckpt = os.environ.get("UNISPEC_MODEL_PATH", "").strip()
            if env_ckpt:
                pretrained_ckpt = env_ckpt
            elif os.environ.get("UNISPEC_AUTO_DOWNLOAD", "0").strip().lower() in ("1", "true", "yes"):
                hf_repo = os.environ.get("UNISPEC_HF_REPO", "darioooooo0o/unispec-v1").strip()
                from huggingface_hub import snapshot_download

                pretrained_ckpt = snapshot_download(
                    repo_id=hf_repo,
                    allow_patterns=["model.safetensors", "config.json"],
                )
        if pretrained_ckpt is not None:
            import json
            from dataclasses import fields

            p_ck = Path(pretrained_ckpt)
            expected_sha = os.environ.get("UNISPEC_MODEL_SHA256", "").strip().lower()
            if expected_sha:
                w_file = (p_ck / "model.safetensors") if p_ck.is_dir() else p_ck
                h_sha = hashlib.sha256()
                with open(w_file, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h_sha.update(chunk)
                actual_sha = h_sha.hexdigest().lower()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"UniSpec checkpoint SHA256 mismatch for {w_file}: expected {expected_sha}, got {actual_sha}"
                    )
            cfg_p = (p_ck / "config.json") if p_ck.is_dir() else (p_ck.parent / "config.json")
            if cfg_p.exists():
                raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                valid_keys = {f.name for f in fields(Core1DS2Config)}
                for k_c, v_c in raw_cfg.items():
                    if k_c in valid_keys:
                        setattr(self.cfg.core, k_c, v_c)
        self.core = Core1DS2(self.cfg.core).to(device=self.device, dtype=self.dtype)
        if pretrained_ckpt is not None:
            self.core.load_pretrained_universal(pretrained_ckpt)
            self.core = self.core.to(device=self.device, dtype=self.dtype)
        self.core.mount_vocab_and_bridge(
            self.vocab.vocab_bytes,
            self.vocab.eos_token_ids,
            hidden_dim=hidden_dim,
            device=self.device,
        )
        self.core.eval()

        self.trainer = AsyncAdapterTrainer(self.core, self.cfg.replay)
        self._auto_adapter_path = None
        self._last_saved_swaps = 0
        self._adapter_loaded = False
        self._init_ema_snapshot = None
        if adapter_path is not None:
            p_ad = Path(adapter_path)
            if p_ad.exists():
                self._adapter_loaded = bool(self.trainer.load_adapter(p_ad))
            self._auto_adapter_path = p_ad if self.cfg.adapter_cache_dir is not None else None
        elif self.cfg.adapter_cache_dir is not None:
            self._auto_adapter_path = compute_adapter_cache_path(
                self.cfg.adapter_cache_dir,
                self.vocab.vocab_bytes,
                hidden_dim,
                model_id=model_id,
            )
            if self._auto_adapter_path.exists():
                self._adapter_loaded = bool(self.trainer.load_adapter(self._auto_adapter_path))
        if self._adapter_loaded and self.core.bridge is not None:
            self._init_ema_snapshot = (
                self.core.bridge.ema_mu.detach().clone(),
                self.core.bridge.ema_var.detach().clone(),
                self.core.bridge.ema_count.detach().clone(),
            )

        self.tier1 = _GpuTier1SuffixRing(self.cfg.max_slots, self.cfg.history_window, self.device)
        self.committed_state = torch.zeros(
            (self.cfg.max_slots, self.cfg.core.n_layers, self.cfg.core.d_u),
            device=self.device,
            dtype=self.dtype,
        )
        self.committed_z = torch.zeros(
            (self.cfg.max_slots, self.cfg.core.d_u),
            device=self.device,
            dtype=self.dtype,
        )
        if hidden_dim is not None and int(hidden_dim) > 0:
            self.slot_last_h = torch.zeros((self.cfg.max_slots, int(hidden_dim)), device=self.device, dtype=torch.float32)
            ctx_w = int(self.core.ctx_bridge.window) if self.core.ctx_bridge is not None else 32
            ctx_d = int(self.core.ctx_bridge.ctx_dim) if self.core.ctx_bridge is not None else 256
            self.slot_ctx_ring: torch.Tensor | None = torch.zeros(
                (self.cfg.max_slots, ctx_w, ctx_d), device=self.device, dtype=self.dtype
            )
            self.slot_ctx_ptr: torch.Tensor | None = torch.zeros((self.cfg.max_slots,), device=self.device, dtype=torch.int32)
            self.slot_ctx_len: torch.Tensor | None = torch.zeros((self.cfg.max_slots,), device=self.device, dtype=torch.int32)
        else:
            self.slot_last_h = None
            self.slot_ctx_ring = None
            self.slot_ctx_ptr = None
            self.slot_ctx_len = None
        self.slot_has_h = torch.zeros((self.cfg.max_slots,), device=self.device, dtype=torch.bool)
        self.pending_neural_toks = torch.full((self.cfg.max_slots, 32), -1, device=self.device, dtype=torch.int32)
        self.pending_neural_len = torch.zeros((self.cfg.max_slots,), device=self.device, dtype=torch.int32)
        self._pending_arange = torch.arange(32, device=self.device, dtype=torch.long).unsqueeze(0)

        self.alpha_ema = torch.ones(1, device=self.device, dtype=torch.float32)
        self.slot_alpha_ema = torch.full((self.cfg.max_slots,), 0.65, device=self.device, dtype=torch.float32)
        self.observe_steps = torch.zeros(1, device=self.device, dtype=torch.long)
        self.propose_steps = torch.zeros(1, device=self.device, dtype=torch.long)
        self.mounted = True
        self._native = None
        self._native_z_scratch = None
        self._native_out_scratch = None
        self._native_ema_dirty = False

        if self.cfg.use_native_cuda_batch and self.device.type == "cuda":
            self._native = NativeCudaBatchEngine.from_core(
                self.core, max_slots=self.cfg.max_slots, max_walk_steps=max(20, int(self.cfg.core.max_walk_steps))
            )
            if self._native is not None:
                self._native_z_scratch = torch.empty((128, 9, self.cfg.core.d_u), device=self.device, dtype=torch.float16)
                self._native_out_scratch = torch.empty((128, 8), device=self.device, dtype=torch.int32)

        # Trap 1 & 2 guard: eagerly pre-capture bucketed CUDA graphs on a private non-default
        # stream during mount (skipped when native C++/CUDA batch engine already captured 2D graphs!).
        if self._native is None and self.cfg.eager_capture_on_mount and self.cfg.enable_cuda_graphs and self.device.type == "cuda":
            ks = self.cfg.eager_capture_k_values or (self.cfg.eager_capture_k,)
            self.eager_capture_graphs(k_values=ks)
        self._start_hud_publisher_if_configured()

    @torch.no_grad()
    def eager_capture_graphs(self, k_values: Sequence[int] = (5,)) -> None:
        """Pre-capture all `(B_bucket, K)` propose and `(B_bucket, T)` observe CUDA graphs on a private stream."""
        if not self.mounted or not self.is_tp_master or self.device.type != "cuda":
            return
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        obs_t_vals = sorted({1, *(int(k) + 1 for k in k_values)})
        with torch.cuda.stream(cap_stream):
            for k in k_values:
                for b in self.cfg.graph_buckets:
                    self._get_or_capture_graph(int(b), int(k))
            for t in obs_t_vals:
                for b in self.cfg.graph_buckets:
                    self._get_or_capture_observe_graph(int(b), int(t))
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)

    @torch.no_grad()
    def reset_all_state(self) -> None:
        """Trap 3 guard: wipe all dummy `profile_run` / `capture_model` warmup artifacts so Request #1 starts pristine."""
        if not self.mounted or not self.is_tp_master:
            return
        assert self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.slot_has_h is not None
        assert self.alpha_ema is not None and self.observe_steps is not None and self.propose_steps is not None

        if self.trainer is not None:
            self.trainer.wait_idle()
            self.trainer._fifo_ptr.zero_()
            self.trainer._res_ptr.zero_()
            self.trainer._total_ingested_cpu = 0
            self.trainer._ingests_since_train = 0
            self.trainer._any_topk_cpu = False
            self.trainer.buf_toks.fill_(-1)
            self.trainer.buf_has_h.zero_()
            self.trainer.buf_has_topk.zero_()

        self.committed_state.zero_()
        self.committed_z.zero_()
        if self.slot_last_h is not None:
            self.slot_last_h.zero_()
        if self.slot_ctx_ring is not None:
            self.slot_ctx_ring.zero_()
        if self.slot_ctx_ptr is not None:
            self.slot_ctx_ptr.zero_()
        if self.slot_ctx_len is not None:
            self.slot_ctx_len.zero_()
        self.slot_has_h.zero_()
        if self.pending_neural_toks is not None:
            self.pending_neural_toks.fill_(-1)
        if self.pending_neural_len is not None:
            self.pending_neural_len.zero_()
        self.tier1.hist.fill_(-1)
        self.tier1.lens.zero_()
        self.alpha_ema.fill_(1.0)
        if self.slot_alpha_ema is not None:
            self.slot_alpha_ema.fill_(0.65)
        self.observe_steps.zero_()
        self.propose_steps.zero_()

        if self.core is not None and self.core.bridge is not None:
            if self._adapter_loaded and self._init_ema_snapshot is not None:
                # Preserve warm-loaded adapter EMA stats across vLLM profile_run/capture_model!
                mu0, var0, cnt0 = self._init_ema_snapshot
                self.core.bridge.ema_mu.copy_(mu0)
                self.core.bridge.ema_var.copy_(var0)
                self.core.bridge.ema_count.copy_(cnt0)
                if self.trainer is not None and self.trainer.shadow_bridge is not None:
                    self.trainer.shadow_bridge.ema_mu.copy_(mu0)
                    self.trainer.shadow_bridge.ema_var.copy_(var0)
                    self.trainer.shadow_bridge.ema_count.copy_(cnt0)
            else:
                self.core.bridge.ema_mu.zero_()
                self.core.bridge.ema_var.fill_(1.0)
                self.core.bridge.ema_count.zero_()
        if self._native is not None:
            self._native.reset_all()
            if self.core is not None:
                self._native.sync_adapter_from_core(self.core)

    @torch.no_grad()
    def warmup_prompt(
        self,
        slot_id: int,
        prompt_ids: torch.Tensor,  # [P] int32/int64
    ) -> None:
        """Bounded cold-slot prompt warmup protecting 128k prefix-cache TTFT:
          - Feeds `prompt_ids[-history_window:]` (4096) into Tier-1 suffix ring (<5 µs)
          - Feeds `prompt_ids[-prompt_s2_warmup_tokens:]` (128) into S2 `committed_state` (<0.25 ms)
        Never ingests into online training or EMA (avoids BOS/prompt attention-sink outliers).
        """
        if not self.mounted or not self.is_tp_master or slot_id < 0 or slot_id >= self.cfg.max_slots:
            return
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None
        p = prompt_ids.to(device=self.device, dtype=torch.int32).reshape(-1)
        if p.numel() == 0:
            return
        # Collapse long consecutive runs (>=8 identical tokens, e.g. 256-1024 VLM <image_soft_token>/<|image_pad|>)
        # only on long prompts (>256 tokens) so normal text prompts incur ZERO host-device syncs!
        if p.numel() > 256:
            vals, counts = torch.unique_consecutive(p, return_counts=True)
            if int(counts.max().item()) >= 8:
                capped = torch.where(counts >= 8, torch.ones_like(counts), counts)
                p = torch.repeat_interleave(vals, capped)
        s = torch.tensor([slot_id], device=self.device, dtype=torch.long)
        self.tier1.reset_slots(s)
        self.tier1.append_tokens(s, p[-self.cfg.history_window :].unsqueeze(0))
        self.committed_state[slot_id].zero_()
        self.committed_z[slot_id].zero_()
        if self.pending_neural_toks is not None and self.pending_neural_len is not None:
            self.pending_neural_toks[slot_id].fill_(-1)
            self.pending_neural_len[slot_id] = 0
        s2_cap = min(int(self.cfg.prompt_s2_warmup_tokens), 36)
        tail = p[-s2_cap:].unsqueeze(0)
        if self._native is not None:
            s_i32 = torch.tensor([slot_id], device=self.device, dtype=torch.int32)
            self._native.reset_slots_dev(s_i32)
            t_len = int(tail.shape[1])
            for pos in range(0, t_len, 6):
                chunk = tail[:, pos : pos + 6].contiguous()
                self._native.observe_dev(s_i32, chunk, None)
            return
        z_seq, st_out = self.core.advance_state_tokens(self.committed_state[s], tail)
        self.committed_state[slot_id] = st_out[0]
        self.committed_z[slot_id] = z_seq[0, -1, :]

    @torch.no_grad()
    def warmup_prompts_batch(
        self,
        slot_ids: list[int],
        prompts: list[torch.Tensor],
    ) -> None:
        """Batched cold-slot prompt warmup: warms all B_cold requests in <=6 batched GPU calls (~2.5 ms for B=64)."""
        if not self.mounted or not self.is_tp_master or not slot_ids:
            return
        if len(slot_ids) == 1:
            self.warmup_prompt(slot_ids[0], prompts[0])
            return
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None

        valid_sids: list[int] = []
        tails: list[torch.Tensor] = []
        s2_cap = min(int(self.cfg.prompt_s2_warmup_tokens), 36)
        hist_win = int(self.cfg.history_window)

        for sid, p_raw in zip(slot_ids, prompts):
            if sid < 0 or sid >= self.cfg.max_slots:
                continue
            p = p_raw.to(device=self.device, dtype=torch.int32).reshape(-1)
            if p.numel() == 0:
                continue
            if p.numel() > 256:
                vals, counts = torch.unique_consecutive(p, return_counts=True)
                if int(counts.max().item()) >= 8:
                    capped = torch.where(counts >= 8, torch.ones_like(counts), counts)
                    p = torch.repeat_interleave(vals, capped)
            s_one = torch.tensor([sid], device=self.device, dtype=torch.long)
            self.tier1.reset_slots(s_one)
            self.tier1.append_tokens(s_one, p[-hist_win:].unsqueeze(0))
            valid_sids.append(sid)
            tails.append(p[-s2_cap:])

        if not valid_sids:
            return

        B_c = len(valid_sids)
        max_t = max(int(t.numel()) for t in tails)
        s_long = torch.tensor(valid_sids, device=self.device, dtype=torch.long)
        self.committed_state[s_long] = 0
        self.committed_z[s_long] = 0
        if self.pending_neural_toks is not None and self.pending_neural_len is not None:
            self.pending_neural_toks[s_long] = -1
            self.pending_neural_len[s_long] = 0

        padded = torch.full((B_c, max_t), -1, device=self.device, dtype=torch.int32)
        for i, t in enumerate(tails):
            padded[i, : int(t.numel())] = t

        if self._native is not None:
            s_i32 = s_long.to(dtype=torch.int32)
            self._native.reset_slots_dev(s_i32)
            for pos in range(0, max_t, 6):
                chunk = padded[:, pos : pos + 6].contiguous()
                self._native.observe_dev(s_i32, chunk, None)
            return

        z_seq, st_out = self.core.advance_state_tokens(self.committed_state[s_long], padded)
        self.committed_state[s_long] = st_out
        self.committed_z[s_long] = z_seq[:, -1, :]

    @torch.no_grad()
    def _observe_core_body(
        self,
        slot_ids: torch.Tensor,          # [B] int64/int32 (-1 padded)
        toks: torch.Tensor,              # [B, T] int32 (-1 padded)
        acc_mask: torch.Tensor,          # [B] fp32 (-1.0 for ignored)
        h_in: torch.Tensor | None,       # [B, D] fp32 (or None)
        has_h_flag: torch.Tensor | None, # [1] bool (or None -> True when h_in is not None)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Pure-GPU, zero-sync, CUDA-graphable body of `observe()`."""
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.slot_has_h is not None
        assert self.alpha_ema is not None and self.observe_steps is not None

        B, T = toks.shape
        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)  # [B] bool
        s = s_raw.clamp(0, self.cfg.max_slots - 1)

        prev_z0 = self.committed_z[s]  # [B, d_u]
        prev_h = self.slot_last_h[s].clone() if (self.slot_last_h is not None) else None

        st_in = self.committed_state[s]  # [B, n_layers, d_u]
        z_seq, st_out = self.core.advance_state_tokens(st_in, toks)  # z_seq: [B, T, d_u]
        has_any_tok = (toks >= 0).any(dim=1)
        upd_slot = valid_slot & has_any_tok
        self.committed_state[s] = torch.where(upd_slot.view(B, 1, 1), st_out, st_in)
        self.committed_z[s] = torch.where(upd_slot.view(B, 1), z_seq[:, -1, :], prev_z0)

        am = acc_mask.to(device=self.device, dtype=torch.float32)
        valid_am = am >= 0.0
        denom = valid_am.sum()
        has_any = denom > 0
        acc_rate = torch.where(valid_am, am, torch.zeros_like(am)).sum() / denom.clamp(min=1.0)
        new_ema = self.alpha_ema * 0.95 + acc_rate * 0.05
        self.alpha_ema.copy_(torch.where(has_any, new_ema, self.alpha_ema))
        if self.slot_alpha_ema is not None:
            upd_sa = valid_slot & valid_am
            cur_sa = self.slot_alpha_ema[s]
            nxt_sa = cur_sa * 0.75 + am.clamp(0.0, 1.0) * 0.25
            self.slot_alpha_ema[s] = torch.where(upd_sa, nxt_sa, cur_sa)
        self.observe_steps.add_(1)

        if T == 1:
            z_steps = prev_z0.unsqueeze(1)
        else:
            z_steps = torch.cat([prev_z0.unsqueeze(1), z_seq[:, :-1, :]], dim=1)
        toks_for_train = torch.where(valid_slot.view(B, 1), toks, torch.full_like(toks, -1))

        if h_in is not None and self.slot_last_h is not None:
            h_f = h_in.to(device=self.device, dtype=torch.float32)
            if has_h_flag is not None:
                upd_h = valid_slot & has_h_flag.expand(B)
            else:
                upd_h = valid_slot
            self.slot_last_h[s] = torch.where(upd_h.view(B, 1), h_f, self.slot_last_h[s])
            self.slot_has_h[s] = torch.where(upd_h, torch.ones_like(upd_h), self.slot_has_h[s])
            if self.core.bridge is not None:
                self.core.bridge.update_ema(h_f, valid_mask=upd_h)

        return z_steps, toks_for_train, prev_h

    def _get_or_capture_observe_graph(self, B_bucket: int, T: int) -> dict[str, Any]:
        key = (int(B_bucket), int(T))
        entry = self._obs_cg_pool.get(key)
        if entry is not None:
            return entry

        assert self.core is not None and self.observe_steps is not None
        dev = self.device
        D = int(self.slot_last_h.shape[1]) if self.slot_last_h is not None else 0

        cg_slots = torch.full((B_bucket,), -1, device=dev, dtype=torch.int32)
        cg_toks = torch.full((B_bucket, T), -1, device=dev, dtype=torch.int32)
        cg_acc = torch.full((B_bucket,), -1.0, device=dev, dtype=torch.float32)
        cg_h = torch.zeros((B_bucket, D), device=dev, dtype=torch.float32) if D > 0 else None
        cg_has_h = torch.zeros((1,), device=dev, dtype=torch.bool) if D > 0 else None

        saved_obs_steps = self.observe_steps.clone()
        with torch.no_grad():
            _ = self._observe_core_body(cg_slots, cg_toks, cg_acc, cg_h, cg_has_h)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._cg_mem_pool):
            with torch.no_grad():
                cg_z_steps, cg_toks_train, cg_prev_h = self._observe_core_body(
                    cg_slots, cg_toks, cg_acc, cg_h, cg_has_h
                )
        self.observe_steps.copy_(saved_obs_steps)

        self.obs_graph_capture_count += 1
        entry = {
            "graph": g,
            "slots": cg_slots,
            "toks": cg_toks,
            "acc": cg_acc,
            "h": cg_h,
            "has_h": cg_has_h,
            "z_steps": cg_z_steps,
            "toks_train": cg_toks_train,
            "prev_h": cg_prev_h,
        }
        self._obs_cg_pool[key] = entry
        return entry

    def _lazy_flush_enabled(self) -> bool:
        if self.cfg.enable_lazy_neural_flush is not None:
            return bool(self.cfg.enable_lazy_neural_flush)
        # Preserve strict 0-host-sync CUDA-graph contract on CUDA when graphs are enabled
        return not (self.device.type == "cuda" and self.cfg.enable_cuda_graphs)

    @torch.no_grad()
    def _queue_pending_neural(self, s_idx: torch.Tensor, toks: torch.Tensor, valid_slot: torch.Tensor) -> None:
        """Append `[B, T]` committed tokens into the pre-allocated `[max_slots, 32]` lazy queue (0 cudaMalloc)."""
        if self.pending_neural_toks is None or self.pending_neural_len is None:
            return
        B, T = toks.shape
        if B == 0 or T == 0:
            return
        if T >= 32:
            tail = toks[:, -32:]
            new_l = (tail >= 0).sum(dim=1).to(torch.int32)
            self.pending_neural_toks[s_idx] = torch.where(valid_slot.view(B, 1), tail, self.pending_neural_toks[s_idx])
            self.pending_neural_len[s_idx] = torch.where(valid_slot, new_l, self.pending_neural_len[s_idx])
            return
        cur = self.pending_neural_toks[s_idx]  # [B, 32]
        n_valid = (toks >= 0).sum(dim=1).to(torch.long)
        n_valid = torch.where(valid_slot, n_valid, torch.zeros_like(n_valid))
        base_idx = self._pending_arange + n_valid.unsqueeze(1)  # [B, 32]
        in_old = base_idx < 32
        old_vals = cur.gather(1, base_idx.clamp(max=31))
        new_pos = (base_idx - 32).clamp(0, T - 1)
        new_vals = toks.gather(1, new_pos)
        self.pending_neural_toks[s_idx] = torch.where(in_old, old_vals, new_vals)
        self.pending_neural_len[s_idx] = (self.pending_neural_len[s_idx] + n_valid.to(torch.int32)).clamp(max=32)

    @torch.no_grad()
    def _flush_pending_neural(self, sel_s: torch.Tensor) -> None:
        """Catch up neural GRU state on any slots that skipped observe() during Tier-1 bursts."""
        if (
            self.pending_neural_toks is None
            or self.pending_neural_len is None
            or self.core is None
            or self.committed_state is None
            or self.committed_z is None
            or sel_s.numel() == 0
        ):
            return
        if self.device.type == "cuda" and (self.cfg.enable_cuda_graphs and self.cfg.enable_lazy_neural_flush is not True):
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        lens = self.pending_neural_len[sel_s]
        if not bool((lens > 0).any().item()):
            return
        need_mask = lens > 0
        s_flush = sel_s[need_mask]
        max_len = int(lens[need_mask].max().item())
        if max_len <= 0:
            return
        toks_flush = self.pending_neural_toks[s_flush, 32 - max_len :]  # [B_f, max_len] right-aligned
        if self._native is not None and int(s_flush.shape[0]) <= 128:
            s_i32 = s_flush.to(device=self.device, dtype=torch.int32).contiguous()
            for pos in range(0, max_len, 6):
                chunk = toks_flush[:, pos : pos + 6].contiguous()
                self._native.observe_dev(s_i32, chunk, None)
        else:
            st = self.committed_state[s_flush]
            z_seq, st_out = self.core.advance_state_tokens(st, toks_flush)
            self.committed_state[s_flush] = st_out
            self.committed_z[s_flush] = z_seq[:, -1, :]
        self.pending_neural_toks[s_flush] = -1
        self.pending_neural_len[s_flush] = 0

    @torch.no_grad()
    def observe(
        self,
        slot_ids: torch.Tensor,
        token_ids: torch.Tensor,
        accepted_mask: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
        target_topk_ids: torch.Tensor | None = None,
        target_topk_logprobs: torch.Tensor | None = None,
    ) -> None:
        """100% zero-sync state advance over committed tokens + EMA update + async replay ingest.

        Supports both single-token `[B]` and multi-token burst / prefix-warmup `[B, T]` `token_ids`.
        Rows with `slot_id == -1` (graceful overflow) are masked off without corrupting any slot.
        `committed_state` is strictly pure-token and ONLY updated here.
        """
        if not self.mounted or not self.is_tp_master:
            return
        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.trainer is not None and self.slot_has_h is not None
        assert self.alpha_ema is not None and self.observe_steps is not None

        toks = token_ids.to(device=self.device, dtype=torch.int32)
        if toks.ndim == 1:
            toks = toks.unsqueeze(1)  # [B, 1]
        if self.vocab is not None:
            # Gate #5: mask out phantom padded vocab IDs (>= len(tokenizer)) before state/Tier-1/replay
            toks = torch.where(toks < len(self.vocab.vocab_bytes), toks, torch.full_like(toks, -1))
        B, T = toks.shape
        if B == 0 or T == 0:
            return

        h_f: torch.Tensor | None = None
        if hidden is not None and self.slot_last_h is not None:
            h_f = hidden.to(device=self.device, dtype=torch.float32)
            if h_f.ndim == 3:
                h_f = h_f[:, -1, :]

        is_capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        s_raw_all = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot_all = (s_raw_all >= 0) & (s_raw_all < self.cfg.max_slots)
        s_idx_all = s_raw_all.clamp(0, self.cfg.max_slots - 1)

        # Snapshot pre-append Gear-2 context before updating Tier-1 history once for all paths
        ctx_toks_snap_pre = (
            self.tier1.hist[s_idx_all, -self.cfg.replay.gear2_ctx_len :].clone()
            if (self.cfg.enable_online_training and self.cfg.replay.enable_gear2_w2_lora)
            else None
        )
        self.tier1.append_tokens(s_idx_all, toks, valid_slot=valid_slot_all)

        # Lazy Neural Flush: if Tier-1 is enabled and EVERY valid slot already has a full >=3-gram
        # exact match (>=5 tokens) after appending `toks`, skip the neural GRU observe (~0.3 ms -> ~0.01 ms)
        # and queue `toks` into the pre-allocated 32-token ring for lazy catchup when Tier-1 misses.
        if self.cfg.enable_tier1 and self._lazy_flush_enabled() and not is_capturing:
            _, t1_m_after, t1_mlen_after = self.tier1.propose_batch_with_mlen(
                s_idx_all, 5, max_ngram=self.cfg.tier1_max_ngram
            )
            tier1_ready = ((t1_mlen_after >= 3) & t1_m_after.all(dim=1)) | (~valid_slot_all)
            if bool(tier1_ready.all().item()) and bool(valid_slot_all.any().item()):
                self._queue_pending_neural(s_idx_all, toks, valid_slot_all)
                if accepted_mask is not None and accepted_mask.numel() > 0:
                    am = accepted_mask.to(device=self.device, dtype=torch.float32)
                    if am.ndim > 1:
                        am = am.mean(dim=-1)
                    valid_am = am >= 0.0
                    denom = valid_am.sum()
                    has_any = denom > 0
                    acc_rate = torch.where(valid_am, am, torch.zeros_like(am)).sum() / denom.clamp(min=1.0)
                    new_ema = self.alpha_ema * 0.95 + acc_rate * 0.05
                    self.alpha_ema.copy_(torch.where(has_any, new_ema, self.alpha_ema))
                    if self.slot_alpha_ema is not None:
                        upd_sa = valid_slot_all & valid_am
                        cur_sa = self.slot_alpha_ema[s_idx_all]
                        self.slot_alpha_ema[s_idx_all] = torch.where(
                            upd_sa, cur_sa * 0.75 + am.clamp(0.0, 1.0) * 0.25, cur_sa
                        )
                self.observe_steps.add_(1)
                if h_f is not None and self.slot_last_h is not None:
                    self.slot_last_h[s_idx_all] = torch.where(valid_slot_all.view(B, 1), h_f, self.slot_last_h[s_idx_all])
                    self.slot_has_h[s_idx_all] = torch.where(valid_slot_all, torch.ones_like(valid_slot_all), self.slot_has_h[s_idx_all])
                    if self.core.bridge is not None:
                        self.core.bridge.update_ema(h_f, valid_mask=valid_slot_all)
                        if self.slot_ctx_ring is not None and self.slot_ctx_ptr is not None and self.slot_ctx_len is not None:
                            u_ctx = self.core.bridge.project_ctx(h_f).to(dtype=self.dtype)
                            ptrs = self.slot_ctx_ptr[s_idx_all].long()
                            cur_ring = self.slot_ctx_ring[s_idx_all, ptrs]
                            self.slot_ctx_ring[s_idx_all, ptrs] = torch.where(valid_slot_all.view(B, 1), u_ctx, cur_ring)
                            w_mask = int(self.slot_ctx_ring.shape[1]) - 1
                            self.slot_ctx_ptr[s_idx_all] = torch.where(valid_slot_all, (self.slot_ctx_ptr[s_idx_all] + 1) & w_mask, self.slot_ctx_ptr[s_idx_all])
                            self.slot_ctx_len[s_idx_all] = torch.where(
                                valid_slot_all,
                                (self.slot_ctx_len[s_idx_all] + 1).clamp(max=int(self.slot_ctx_ring.shape[1])),
                                self.slot_ctx_len[s_idx_all],
                            )
                return
            self._flush_pending_neural(s_idx_all)
        elif not is_capturing:
            self._flush_pending_neural(s_idx_all)

        if (
            self._native is not None
            and B <= 128
            and T <= 9
            and (self.device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
        ):
            s_i32 = slot_ids.to(device=self.device, dtype=torch.int32).contiguous()
            toks_c = toks.contiguous()
            need_z = self.cfg.enable_online_training
            z_buf = (
                self._native_z_scratch.view(-1)[: B * T * self.cfg.core.d_u].view(B, T, self.cfg.core.d_u)
                if (need_z and self._native_z_scratch is not None)
                else None
            )
            self._native.observe_dev(s_i32, toks_c, z_buf)

            s_raw = s_i32.to(torch.long)
            valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
            s_idx = s_raw.clamp(0, self.cfg.max_slots - 1)
            ctx_toks_snap = ctx_toks_snap_pre

            if accepted_mask is not None and accepted_mask.numel() > 0:
                am = accepted_mask.to(device=self.device, dtype=torch.float32)
                if am.ndim > 1:
                    am = am.mean(dim=-1)
                valid_am = am >= 0.0
                denom = valid_am.sum()
                has_any = denom > 0
                acc_rate = torch.where(valid_am, am, torch.zeros_like(am)).sum() / denom.clamp(min=1.0)
                new_ema = self.alpha_ema * 0.95 + acc_rate * 0.05
                self.alpha_ema.copy_(torch.where(has_any, new_ema, self.alpha_ema))
                if self.slot_alpha_ema is not None:
                    upd_sa = valid_slot & valid_am
                    cur_sa = self.slot_alpha_ema[s_idx]
                    self.slot_alpha_ema[s_idx] = torch.where(upd_sa, cur_sa * 0.75 + am.clamp(0.0, 1.0) * 0.25, cur_sa)
            self.observe_steps.add_(1)

            prev_h = self.slot_last_h[s_idx].clone() if (need_z and self.slot_last_h is not None) else None
            prev_ctx_ring = self.slot_ctx_ring[s_idx].clone() if (need_z and self.slot_ctx_ring is not None) else None
            prev_ctx_len = self.slot_ctx_len[s_idx].clone() if (need_z and self.slot_ctx_len is not None) else None
            if h_f is not None and self.slot_last_h is not None:
                self.slot_last_h[s_idx] = torch.where(valid_slot.view(B, 1), h_f, self.slot_last_h[s_idx])
                self.slot_has_h[s_idx] = torch.where(valid_slot, torch.ones_like(valid_slot), self.slot_has_h[s_idx])
                if self.core.bridge is not None:
                    self.core.bridge.update_ema(h_f, valid_mask=valid_slot)
                    self._native_ema_sync_ctr = int(getattr(self, "_native_ema_sync_ctr", 0)) + 1
                    if (self._native_ema_sync_ctr & 15) == 0:
                        self._native_ema_dirty = True
                    if self.slot_ctx_ring is not None and self.slot_ctx_ptr is not None and self.slot_ctx_len is not None:
                        u_ctx = self.core.bridge.project_ctx(h_f).to(dtype=self.dtype)
                        ptrs = self.slot_ctx_ptr[s_idx].long()
                        cur_ring = self.slot_ctx_ring[s_idx, ptrs]
                        self.slot_ctx_ring[s_idx, ptrs] = torch.where(valid_slot.view(B, 1), u_ctx, cur_ring)
                        w_mask = int(self.slot_ctx_ring.shape[1]) - 1
                        nxt_ptr = (self.slot_ctx_ptr[s_idx] + 1) & w_mask
                        nxt_len = (self.slot_ctx_len[s_idx] + 1).clamp(max=int(self.slot_ctx_ring.shape[1]))
                        self.slot_ctx_ptr[s_idx] = torch.where(valid_slot, nxt_ptr, self.slot_ctx_ptr[s_idx])
                        self.slot_ctx_len[s_idx] = torch.where(valid_slot, nxt_len, self.slot_ctx_len[s_idx])

            if need_z and z_buf is not None:
                toks_for_train = torch.where(valid_slot.view(B, 1), toks_c, torch.full_like(toks_c, -1))
                self.trainer.ingest_gpu(
                    z_steps=z_buf.to(dtype=self.dtype),
                    target_toks=toks_for_train,
                    h_raw=prev_h,
                    topk_ids=target_topk_ids,
                    topk_lp=target_topk_logprobs,
                    ctx_toks=ctx_toks_snap,
                    ctx_ring=prev_ctx_ring,
                    ctx_len=prev_ctx_len,
                )
                if not self.cfg.replay.train_only_on_finish:
                    self.trainer.maybe_trigger_train(batch_size=B)
            return

        use_cg = (
            self.cfg.enable_cuda_graphs
            and self.device.type == "cuda"
            and B <= self.cfg.max_draft_batch
            and T <= 16
            and (self.device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
        )
        ctx_toks_snap_cg = ctx_toks_snap_pre
        if use_cg:
            B_bucket = self._select_bucket(B)
            entry = self._get_or_capture_observe_graph(B_bucket, T)
            entry["slots"].fill_(-1)
            entry["slots"][:B].copy_(slot_ids.to(device=self.device, dtype=torch.int32))
            entry["toks"].fill_(-1)
            entry["toks"][:B].copy_(toks)
            entry["acc"].fill_(-1.0)
            if accepted_mask is not None and accepted_mask.numel() > 0:
                am_in = accepted_mask.to(device=self.device, dtype=torch.float32)
                if am_in.ndim > 1:
                    am_in = am_in.mean(dim=-1)
                n_am = min(B, int(am_in.numel()))
                entry["acc"][:n_am].copy_(am_in.reshape(-1)[:n_am])
            if entry["h"] is not None:
                if h_f is not None:
                    entry["h"][:B].copy_(h_f)
                    entry["has_h"].fill_(True)
                else:
                    entry["has_h"].fill_(False)
            entry["graph"].replay()
            z_steps = entry["z_steps"][:B]
            toks_for_train = entry["toks_train"][:B]
            prev_h = entry["prev_h"][:B] if entry["prev_h"] is not None else None
        else:
            if accepted_mask is not None and accepted_mask.numel() > 0:
                acc_in = accepted_mask.to(device=self.device, dtype=torch.float32)
                if acc_in.ndim > 1:
                    acc_in = acc_in.mean(dim=-1)
            else:
                acc_in = torch.full((B,), -1.0, device=self.device, dtype=torch.float32)
            z_steps, toks_for_train, prev_h = self._observe_core_body(
                slot_ids, toks, acc_in, h_f, None
            )

        s_idx_cg = slot_ids.to(device=self.device, dtype=torch.long).clamp(0, self.cfg.max_slots - 1)
        valid_slot_cg = (slot_ids.to(device=self.device, dtype=torch.long) >= 0) & (slot_ids.to(device=self.device, dtype=torch.long) < self.cfg.max_slots)
        prev_ctx_ring_cg = self.slot_ctx_ring[s_idx_cg].clone() if (self.cfg.enable_online_training and self.slot_ctx_ring is not None) else None
        prev_ctx_len_cg = self.slot_ctx_len[s_idx_cg].clone() if (self.cfg.enable_online_training and self.slot_ctx_len is not None) else None
        if h_f is not None and self.core.bridge is not None and self.slot_ctx_ring is not None and self.slot_ctx_ptr is not None and self.slot_ctx_len is not None:
            u_ctx_cg = self.core.bridge.project_ctx(h_f).to(dtype=self.dtype)
            ptrs_cg = self.slot_ctx_ptr[s_idx_cg].long()
            cur_ring_cg = self.slot_ctx_ring[s_idx_cg, ptrs_cg]
            self.slot_ctx_ring[s_idx_cg, ptrs_cg] = torch.where(valid_slot_cg.view(B, 1), u_ctx_cg, cur_ring_cg)
            w_mask_cg = int(self.slot_ctx_ring.shape[1]) - 1
            nxt_ptr_cg = (self.slot_ctx_ptr[s_idx_cg] + 1) & w_mask_cg
            nxt_len_cg = (self.slot_ctx_len[s_idx_cg] + 1).clamp(max=int(self.slot_ctx_ring.shape[1]))
            self.slot_ctx_ptr[s_idx_cg] = torch.where(valid_slot_cg, nxt_ptr_cg, self.slot_ctx_ptr[s_idx_cg])
            self.slot_ctx_len[s_idx_cg] = torch.where(valid_slot_cg, nxt_len_cg, self.slot_ctx_len[s_idx_cg])

        if self.cfg.enable_online_training:
            self.trainer.ingest_gpu(
                z_steps=z_steps,
                target_toks=toks_for_train,
                h_raw=prev_h,
                topk_ids=target_topk_ids,
                topk_lp=target_topk_logprobs,
                ctx_toks=ctx_toks_snap_cg,
                ctx_ring=prev_ctx_ring_cg,
                ctx_len=prev_ctx_len_cg,
            )
            if not self.cfg.replay.train_only_on_finish:
                self.trainer.maybe_trigger_train(batch_size=B)

    def _select_bucket(self, B: int) -> int:
        for b in self.cfg.graph_buckets:
            if B <= b:
                return int(b)
        return int(self.cfg.max_draft_batch)

    def _get_or_capture_graph(self, B_bucket: int, K: int) -> dict[str, Any]:
        key = (int(B_bucket), int(K))
        entry = self._cg_pool.get(key)
        if entry is not None:
            return entry

        assert self.core is not None
        dev = self.device
        D = int(self.core.bridge.target_dim) if self.core.bridge is not None else 0

        cg_state = torch.zeros((B_bucket, self.cfg.core.n_layers, self.cfg.core.d_u), device=dev, dtype=self.dtype)
        cg_z = torch.zeros((B_bucket, self.cfg.core.d_u), device=dev, dtype=self.dtype)
        cg_h = torch.zeros((B_bucket, D), device=dev, dtype=torch.float32) if D > 0 else None
        cg_ctx_ring = (
            torch.zeros((B_bucket, self.core.ctx_bridge.window, self.core.ctx_bridge.ctx_dim), device=dev, dtype=self.dtype)
            if self.core.ctx_bridge is not None
            else None
        )
        cg_ctx_len = (
            torch.zeros((B_bucket,), device=dev, dtype=torch.int32)
            if self.core.ctx_bridge is not None
            else None
        )
        cg_t1_d = torch.full((B_bucket, K), -1, device=dev, dtype=torch.int32)
        cg_t1_m = torch.zeros((B_bucket, K), device=dev, dtype=torch.bool)

        # Warmup eager run before capture
        with torch.no_grad():
            _ = self.core.rollout_k_steps_gpu(
                cg_state, cg_z, cg_h, K=K, t1_drafts=cg_t1_d, t1_mask=cg_t1_m, ctx_ring=cg_ctx_ring, ctx_len=cg_ctx_len
            )

        # Capture CUDA graph on a side stream sharing the unified graph memory pool
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._cg_mem_pool):
            with torch.no_grad():
                cg_out = self.core.rollout_k_steps_gpu(
                    cg_state, cg_z, cg_h, K=K, t1_drafts=cg_t1_d, t1_mask=cg_t1_m, ctx_ring=cg_ctx_ring, ctx_len=cg_ctx_len
                )

        self.graph_capture_count += 1
        entry = {
            "graph": g,
            "state": cg_state,
            "z": cg_z,
            "h": cg_h,
            "ctx_ring": cg_ctx_ring,
            "ctx_len": cg_ctx_len,
            "t1_d": cg_t1_d,
            "t1_m": cg_t1_m,
            "out": cg_out,
        }
        self._cg_pool[key] = entry
        return entry

    @torch.no_grad()
    def propose(self, slot_ids: torch.Tensor, K: int = 5, *, n_prefill_chunk: int = 0) -> torch.Tensor:
        """100% zero-sync `[B, K]` int32 draft proposal (Rank-0 TP master broadcasts to all ranks).

        When `cfg.enable_knapsack=True`, replaces the blunt `B > max_draft_batch` cutoff with
        enterprise batch-wide Knapsack token budgeting (`N_prefill + B + sum(K_b) <= M_budget`),
        selecting the top-`max_draft_batch` high-yield slots for neural CUDA-graph drafting while
        keeping Tier-1 suffix hits active across all `B <= max_slots` requests.
        """
        B = int(slot_ids.shape[0])
        K = int(K)

        if not self.mounted:
            return torch.full((B, K), -1, dtype=torch.int32, device=self.device)

        if not self.is_tp_master:
            out = torch.empty((B, K), dtype=torch.int32, device=self.device)
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        # Gate 8 + LiveStepCostRoofline auto-shadow guard (SPMD-safe: still broadcasts -1s to TP ranks!)
        if self.is_bypass_active() or (self.cfg.enable_roofline_guard and self.roofline.should_shadow(batch_size=B)):
            out = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.trainer is not None
        assert self.alpha_ema is not None and self.propose_steps is not None

        # Non-blocking 2 µs in-place adapter swap (0 CUDA-graph recaptures!)
        swapped = False
        if self.cfg.enable_online_training:
            swapped = self.trainer.maybe_swap_live_weights()
        if self._native is not None and (swapped or self._native_ema_dirty):
            self._native.sync_adapter_from_core(self.core)
            self._native_ema_dirty = False

        self.propose_steps.add_(1)

        if B == 0:
            out = torch.full((0, K), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        # Enterprise Knapsack fast-exit when chunked prefill or B >= m_budget saturates compute ridge
        if self.cfg.enable_knapsack:
            spare_budget = max(0, int(self.cfg.m_budget) - int(n_prefill_chunk) - B)
            if spare_budget == 0:
                out = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
                if self.tp_group is not None and dist.is_initialized():
                    dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
                return out
        elif B > self.cfg.max_draft_batch:
            # Legacy high-batch circuit breaker (B > max_draft_batch -> bypass drafting)
            out = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out

        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = s_raw.clamp(0, self.cfg.max_slots - 1)

        # Tier-1 GPU 2..8-gram suffix consensus lookup across all B requests (0.02 ms, zero sync)
        if self.cfg.enable_tier1:
            t1_drafts, t1_mask, t1_mlen = self.tier1.propose_batch_with_mlen(
                s, K, max_ngram=self.cfg.tier1_max_ngram
            )
        else:
            t1_drafts = torch.full((B, K), -1, dtype=torch.int32, device=self.device)
            t1_mask = torch.zeros((B, K), dtype=torch.bool, device=self.device)
            t1_mlen = torch.zeros((B,), dtype=torch.int32, device=self.device)

        is_capturing = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        use_cg = self.cfg.enable_cuda_graphs and self.device.type == "cuda" and not is_capturing

        # Fast Tier-1 Early-Exit: when every valid slot has a >=3-gram exact match covering at least
        # min(K, 5) tokens, skip the neural GPU backbone completely (<0.02 ms) and return up to K<=15 tokens!
        k_req_t1 = min(K, 5)
        t1_fast_exit = (
            self.cfg.enable_tier1
            and self._lazy_flush_enabled()
            and not is_capturing
            and k_req_t1 > 0
            and bool((((t1_mlen >= 3) & t1_mask[:, :k_req_t1].all(dim=1)) | (~valid_slot)).all().item())
        )

        def _run_neural(sel_s: torch.Tensor, sel_t1_d: torch.Tensor, sel_t1_m: torch.Tensor) -> torch.Tensor:
            self._flush_pending_neural(sel_s)
            n_sel = int(sel_s.shape[0])
            k_neural = min(K, 5) if K > 8 else K
            sub_t1_d = sel_t1_d[:, :k_neural]
            sub_t1_m = sel_t1_m[:, :k_neural]
            if (
                self._native is not None
                and self._native_out_scratch is not None
                and n_sel <= 128
                and k_neural <= 8
                and not is_capturing
            ):
                s_i32 = sel_s.to(device=self.device, dtype=torch.int32).contiguous()
                h_in = self.slot_last_h[sel_s].contiguous() if self.slot_last_h is not None else None
                ctx_r_in = self.slot_ctx_ring[sel_s] if self.slot_ctx_ring is not None else None
                ctx_l_in = self.slot_ctx_len[sel_s] if self.slot_ctx_len is not None else None
                out_buf = self._native_out_scratch.view(-1)[: n_sel * k_neural].view(n_sel, k_neural)
                self._native.propose_dev(
                    s_i32,
                    k_neural,
                    h_in,
                    sub_t1_d.contiguous(),
                    sub_t1_m.to(torch.uint8).contiguous(),
                    out_buf,
                    ctx_ring_f16=ctx_r_in,
                    ctx_len_i32=ctx_l_in,
                )
                neural_out = out_buf.clone()
            elif use_cg:
                B_bucket = self._select_bucket(n_sel)
                entry = self._get_or_capture_graph(B_bucket, k_neural)
                entry["state"][:n_sel].copy_(self.committed_state[sel_s])
                entry["z"][:n_sel].copy_(self.committed_z[sel_s])
                if entry["h"] is not None and self.slot_last_h is not None:
                    entry["h"][:n_sel].copy_(self.slot_last_h[sel_s])
                if entry["ctx_ring"] is not None and self.slot_ctx_ring is not None and self.slot_ctx_len is not None:
                    entry["ctx_ring"][:n_sel].copy_(self.slot_ctx_ring[sel_s])
                    entry["ctx_len"][:n_sel].copy_(self.slot_ctx_len[sel_s])
                    if n_sel < B_bucket:
                        entry["ctx_len"][n_sel:].zero_()
                entry["t1_d"][:n_sel].copy_(sub_t1_d)
                entry["t1_m"][:n_sel].copy_(sub_t1_m)
                if n_sel < B_bucket:
                    entry["t1_m"][n_sel:].zero_()
                entry["graph"].replay()
                neural_out = entry["out"][:n_sel].clone()
            else:
                st_scratch = self.committed_state[sel_s].clone()
                z_scratch = self.committed_z[sel_s].clone()
                h_scratch = self.slot_last_h[sel_s].clone() if self.slot_last_h is not None else None
                ctx_r_scratch = self.slot_ctx_ring[sel_s].clone() if self.slot_ctx_ring is not None else None
                ctx_l_scratch = self.slot_ctx_len[sel_s].clone() if self.slot_ctx_len is not None else None
                neural_out = self.core.rollout_k_steps_gpu(
                    st_scratch,
                    z_scratch,
                    h_scratch,
                    K=k_neural,
                    t1_drafts=sub_t1_d,
                    t1_mask=sub_t1_m,
                    ctx_ring=ctx_r_scratch,
                    ctx_len=ctx_l_scratch,
                )
            if k_neural == K:
                return neural_out
            # Hybrid K > 8 stitch: preserve exact Tier-1 tokens across all 0..K, fill non-Tier-1 prefix with neural
            full_out = torch.where(sel_t1_m, sel_t1_d, torch.full_like(sel_t1_d, -1))
            full_out[:, :k_neural] = torch.where(sub_t1_m, sub_t1_d, neural_out)
            return full_out

        if t1_fast_exit:
            out = torch.where(t1_mask, t1_drafts, torch.full_like(t1_drafts, -1))
        elif self.cfg.enable_knapsack and B > self.cfg.max_draft_batch:
            # Top-M high-yield slot pre-selection (0 extra CUDA-graph buckets, ~0.8 ms flat at B=128!)
            slot_a = (
                self.slot_alpha_ema[s]
                if self.slot_alpha_ema is not None
                else torch.full((B,), 0.50, device=self.device, dtype=torch.float32)
            )
            has_t1 = t1_mask.any(dim=1).float()
            req_score = torch.where(valid_slot, slot_a + 0.35 * has_t1, torch.full_like(slot_a, -1.0))
            top_m = int(self.cfg.max_draft_batch)
            _, top_idx = torch.topk(req_score, k=top_m, sorted=False)
            neural_sub = _run_neural(s[top_idx], t1_drafts[top_idx], t1_mask[top_idx])
            # Non-selected rows still keep exact Tier-1 suffix hits; top-M rows get full neural+Tier-1
            out = torch.where(t1_mask, t1_drafts, torch.full_like(t1_drafts, -1))
            out.index_copy_(0, top_idx, neural_sub)
        else:
            out = _run_neural(s, t1_drafts, t1_mask)

        # Pure-GPU rolling-acceptance circuit breaker with 32-step K=2 probe un-latching (zero sync!)
        low_alpha = self.alpha_ema < self.cfg.alpha_min
        is_probe = (self.propose_steps % max(1, self.cfg.probe_interval)) == 0
        k_cols = torch.arange(K, device=self.device, dtype=torch.long).unsqueeze(0)  # [1, K]
        allow_col = ((~low_alpha) | (is_probe & (k_cols < self.cfg.probe_k))) & valid_slot.unsqueeze(1)
        out = torch.where(allow_col, out, torch.full_like(out, -1))

        # Enterprise Batch-Wide / MoE Knapsack Token Budgeting (zero sync, <10 us on GPU!)
        if self.cfg.enable_knapsack and B >= 2:
            if self._native is not None and B <= 128 and K <= 8:
                m_moe_spare = min(spare_budget, max(4, int(round(B * float(self.cfg.moe_spare_ratio)))))
                if B * K > m_moe_spare:
                    out = out.contiguous()
                    self._native.moe_knapsack_dev(
                        out,
                        m_moe_spare=m_moe_spare,
                        min_cum_surv=float(self.cfg.knapsack_min_marginal_gain),
                    )
            elif B * K > spare_budget:
                slot_a = (
                    self.slot_alpha_ema[s].clamp(0.05, 0.95)
                    if self.slot_alpha_ema is not None
                    else torch.full((B,), 0.65, device=self.device, dtype=torch.float32)
                )
                surv = torch.where(
                    t1_mask,
                    torch.full((B, K), 0.92, device=self.device, dtype=torch.float32),
                    slot_a.unsqueeze(1).expand(B, K),
                )
                surv = torch.where(out >= 0, surv, torch.zeros_like(surv))
                k_per_req = allocate_knapsack_k(
                    surv,
                    m_budget=self.cfg.m_budget,
                    n_prefill_chunk=n_prefill_chunk,
                    min_marginal_gain=self.cfg.knapsack_min_marginal_gain,
                )
                out = torch.where(k_cols < k_per_req.unsqueeze(1), out, torch.full_like(out, -1))

        if self.tp_group is not None and dist.is_initialized():
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
        return out

    @torch.no_grad()
    def propose_micro_tree(
        self,
        slot_ids: torch.Tensor,
        *,
        chain_len: int = 4,
        fork_len: int = 2,
        fork_ratio: float = 0.45,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[4-chain + 2-fork]` 1-Fork Micro-Tree proposal for SGLang / FlashInfer tree verification."""
        B = int(slot_ids.shape[0])
        total_n = int(chain_len) + int(fork_len)
        parents = [-1] + list(range(int(chain_len) - 1)) + ([-1] + [int(chain_len) + j - 1 for j in range(1, int(fork_len))] if fork_len > 0 else [])
        parent_idx = torch.tensor(parents, dtype=torch.int32, device=self.device)
        tree_mask = torch.zeros((total_n, total_n), dtype=torch.bool, device=self.device)
        for i in range(int(chain_len)):
            tree_mask[i, : i + 1] = True
        for j in range(int(fork_len)):
            tree_mask[int(chain_len) + j, int(chain_len) : int(chain_len) + j + 1] = True

        if not self.mounted or B == 0:
            return torch.full((B, total_n), -1, dtype=torch.int32, device=self.device), parent_idx, tree_mask

        if not self.is_tp_master:
            out = torch.empty((B, total_n), dtype=torch.int32, device=self.device)
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out, parent_idx, tree_mask

        if self.is_bypass_active():
            out = torch.full((B, total_n), -1, dtype=torch.int32, device=self.device)
            if self.tp_group is not None and dist.is_initialized():
                dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
            return out, parent_idx, tree_mask

        assert self.core is not None and self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.trainer is not None
        if self.cfg.enable_online_training:
            self.trainer.maybe_swap_live_weights()

        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid_slot = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = s_raw.clamp(0, self.cfg.max_slots - 1)
        if self.cfg.enable_tier1:
            t1_d, t1_m = self.tier1.propose_batch(s, int(chain_len))
        else:
            t1_d = torch.full((B, int(chain_len)), -1, dtype=torch.int32, device=self.device)
            t1_m = torch.zeros((B, int(chain_len)), dtype=torch.bool, device=self.device)

        st_scratch = self.committed_state[s].clone()
        z_scratch = self.committed_z[s].clone()
        h_scratch = self.slot_last_h[s].clone() if self.slot_last_h is not None else None
        ctx_r = self.slot_ctx_ring[s].clone() if self.slot_ctx_ring is not None else None
        ctx_l = self.slot_ctx_len[s].clone() if self.slot_ctx_len is not None else None
        out, parent_idx, tree_mask = self.core.rollout_micro_tree_gpu(
            st_scratch,
            z_scratch,
            h_scratch,
            chain_len=int(chain_len),
            fork_len=int(fork_len),
            fork_ratio=float(fork_ratio),
            t1_drafts=t1_d,
            t1_mask=t1_m,
            ctx_ring=ctx_r,
            ctx_len=ctx_l,
        )
        out = torch.where(valid_slot.unsqueeze(1), out, torch.full_like(out, -1))
        if self.tp_group is not None and dist.is_initialized():
            dist.broadcast(out, src=self.tp_src_rank, group=self.tp_group)
        return out, parent_idx, tree_mask

    @torch.no_grad()
    def on_finish(self, slot_ids: torch.Tensor) -> None:
        """Reset finished slots' committed state & Tier-1 history (zero sync, safe on -1)."""
        if not self.mounted or not self.is_tp_master or slot_ids.numel() == 0:
            return
        assert self.committed_state is not None and self.committed_z is not None
        assert self.tier1 is not None and self.slot_has_h is not None
        s_raw = slot_ids.to(device=self.device, dtype=torch.long)
        valid = (s_raw >= 0) & (s_raw < self.cfg.max_slots)
        s = s_raw.clamp(0, self.cfg.max_slots - 1)
        B = s.shape[0]
        if self._native is not None:
            self._native.reset_slots_dev(slot_ids.to(device=self.device, dtype=torch.int32).contiguous())
        self.committed_state[s] = torch.where(valid.view(B, 1, 1), torch.zeros_like(self.committed_state[s]), self.committed_state[s])
        self.committed_z[s] = torch.where(valid.view(B, 1), torch.zeros_like(self.committed_z[s]), self.committed_z[s])
        if self.slot_last_h is not None:
            self.slot_last_h[s] = torch.where(valid.view(B, 1), torch.zeros_like(self.slot_last_h[s]), self.slot_last_h[s])
        if self.slot_ctx_ring is not None and self.slot_ctx_ptr is not None and self.slot_ctx_len is not None:
            self.slot_ctx_ptr[s] = torch.where(valid, torch.zeros_like(self.slot_ctx_ptr[s]), self.slot_ctx_ptr[s])
            self.slot_ctx_len[s] = torch.where(valid, torch.zeros_like(self.slot_ctx_len[s]), self.slot_ctx_len[s])
            self.slot_ctx_ring[s] = torch.where(valid.view(B, 1, 1), torch.zeros_like(self.slot_ctx_ring[s]), self.slot_ctx_ring[s])
        self.slot_has_h[s] = torch.where(valid, torch.zeros_like(valid), self.slot_has_h[s])
        if self.pending_neural_toks is not None and self.pending_neural_len is not None:
            self.pending_neural_toks[s] = torch.where(
                valid.view(B, 1), torch.full_like(self.pending_neural_toks[s], -1), self.pending_neural_toks[s]
            )
            self.pending_neural_len[s] = torch.where(
                valid, torch.zeros_like(self.pending_neural_len[s]), self.pending_neural_len[s]
            )
        self.tier1.hist[s] = torch.where(valid.view(B, 1), torch.full_like(self.tier1.hist[s], -1), self.tier1.hist[s])
        self.tier1.lens[s] = torch.where(valid, torch.zeros_like(self.tier1.lens[s]), self.tier1.lens[s])
        if self.slot_alpha_ema is not None:
            self.slot_alpha_ema[s] = torch.where(valid, torch.full_like(self.slot_alpha_ema[s], 0.65), self.slot_alpha_ema[s])

        self._hud_requests_finished += int(B)
        if self.cfg.enable_online_training and self.cfg.replay.train_only_on_finish and self.trainer is not None:
            self.trainer.maybe_trigger_train()

        # Periodic non-hot-path off-thread async adapter persistence (never blocks on_finish!)
        if (
            self._auto_adapter_path is not None
            and self.trainer is not None
            and self.cfg.adapter_save_every_swaps > 0
            and (self.trainer._swaps_applied - self._last_saved_swaps) >= self.cfg.adapter_save_every_swaps
        ):
            self._last_saved_swaps = int(self.trainer._swaps_applied)
            import threading

            threading.Thread(
                target=self.save_adapter,
                args=(self._auto_adapter_path,),
                daemon=True,
            ).start()

    def _start_hud_publisher_if_configured(self) -> None:
        hud_path = os.environ.get("UNISPEC_HUD_STATS_PATH", "").strip()
        if not hud_path or not self.is_tp_master or self._hud_thread is not None:
            return
        stop_ev = threading.Event()
        self._hud_stop_event = stop_ev
        t0 = time.monotonic()

        def _loop() -> None:
            prev_t = t0
            prev_obs = 0
            prev_toks = 0
            while not stop_ev.wait(0.5):
                if self._hud_paused:
                    continue
                try:
                    m = self.get_metrics()
                    now = time.monotonic()
                    dt = max(1e-3, now - prev_t)
                    obs = int(m.get("observe_steps", 0))
                    toks = int(self._hud_committed_tokens)
                    alpha = float(m.get("alpha_ema", 0.0))
                    k_active = int(self._hud_last_k)
                    tau_est = 1.0 + sum((alpha ** j) for j in range(1, max(1, k_active) + 1)) if obs > 0 else 1.0
                    tok_s = float(max(0, toks - prev_toks)) / dt
                    if tok_s <= 0.0 and obs > prev_obs:
                        tok_s = float(obs - prev_obs) * tau_est / dt
                    prev_t, prev_obs, prev_toks = now, obs, toks
                    m.update(
                        {
                            "ts": now,
                            "uptime_s": round(now - t0, 1),
                            "k_active": k_active,
                            "tau_est": round(tau_est, 3),
                            "tok_s": round(tok_s, 1),
                            "requests_finished": int(self._hud_requests_finished),
                            "phase": (
                                "GEAR-2 ACTIVE"
                                if m.get("gear2_trained")
                                else ("WARMING" if m.get("swaps_applied", 0) > 0 else "COLD")
                            ),
                        }
                    )
                    tmp = f"{hud_path}.{os.getpid()}.tmp"
                    with open(tmp, "w", encoding="utf-8") as fh:
                        json.dump(m, fh)
                    os.replace(tmp, hud_path)
                except Exception:
                    pass

        th = threading.Thread(target=_loop, name="unispec-hud-pub", daemon=True)
        th.start()
        self._hud_thread = th

    def set_bypass(self, enabled: bool | None) -> None:
        """Zero-restart runtime kill-switch (`True` = bypass to Vanilla AR, `False` = force on, `None` = follow env)."""
        self._bypass_override = enabled

    def is_bypass_active(self) -> bool:
        if self._bypass_override is not None:
            return bool(self._bypass_override)
        return os.environ.get("UNISPEC_BYPASS", "0").strip().lower() in ("1", "true", "yes", "on")

    def get_metrics(self) -> dict[str, Any]:
        """Export structured live telemetry for Prometheus / SRE observability."""
        if not self.mounted or not self.is_tp_master:
            return {"mounted": self.mounted, "tp_rank": self.tp_rank, "bypass_active": self.is_bypass_active()}
        return {
            "mounted": True,
            "tp_rank": self.tp_rank,
            "bypass_active": self.is_bypass_active(),
            "alpha_ema": round(float(self.alpha_ema.item()), 4) if self.alpha_ema is not None else 0.0,
            "propose_steps": int(self.propose_steps.item()) if self.propose_steps is not None else 0,
            "observe_steps": int(self.observe_steps.item()) if self.observe_steps is not None else 0,
            "train_steps": int(self.trainer._train_steps_done) if self.trainer is not None else 0,
            "gear2_trained": bool(self.trainer._g2_trained) if self.trainer is not None else False,
            "swaps_applied": int(self.trainer._swaps_applied) if self.trainer is not None else 0,
            "watchdog_resets": int(self.trainer.watchdog_resets) if self.trainer is not None else 0,
            "ema_count": (
                int(self.core.bridge.ema_count.item())
                if (self.core is not None and self.core.bridge is not None)
                else 0
            ),
        }

    def save_adapter(self, path: str | Path) -> Path | None:
        if not self.is_tp_master or self.trainer is None:
            return None
        return self.trainer.save_adapter(path)

    def load_adapter(self, path: str | Path) -> bool:
        if not self.is_tp_master or self.trainer is None:
            return False
        return bool(self.trainer.load_adapter(path))
