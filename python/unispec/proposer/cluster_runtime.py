"""Enterprise & Local Dual-Mode Cluster Runtime Infrastructure for UniSpec.

Implements the four infrastructure axes allowing the exact same 37.5 MB `AF-Header` +
`unispec-core` engine to scale from a single 12 GB workstation (`B=1`, `mode="local"`) to
multi-node `vLLM`/`SGLang` clusters (`B=1..256`, `TP/PP/EP`, Disaggregated `1P1D`):
  1. `BatchRooflineScheduler`: dynamic `K(B)` LUT (`num_speculative_tokens_per_batch_size`)
     + per-request ragged confidence truncation (`enable_adaptive_verification`).
  2. `sync_dp_step_k`: scalar `all_reduce(MIN)` collective guard across DP/EP ranks so MoE
     `all-to-all` collectives never deadlock under dynamic `K(B)` throttling.
  3. `ClusterRuntimeConfig`: PP last-stage placement + Disaggregated Prefill/Decode (`1P1D`)
     handoff passing `prompt_token_ids` in `kv_transfer_params` while keeping Prefill nodes
     100% UniSpec-free.
  4. `ClusterTraceForwarder`: non-blocking `ShmVerifyRing` consumer forwarding opt-in
     (`RetentionPolicy::Persist`) 128-byte records to offline trainer storage with zero
     serving-GPU autograd overhead.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import torch


DEFAULT_ROOFLINE_LUT: tuple[tuple[int, int, str], ...] = (
    # (max_batch_size_inclusive, k_max, tier_mode) — Datacenter >=49 GB HBM (A100/H100/B200)
    (16, 6, "hybrid"),       # B = 1..16  -> K = 6 (Suffix + AF-Header)
    (48, 3, "hybrid"),       # B = 17..48 -> K = 3 (Suffix + AF-Header)
    (96, 1, "suffix_only"),  # B = 49..96 -> K = 1 (Zero-GPU Suffix only)
)

MIDRANGE_48GB_ROOFLINE_LUT: tuple[tuple[int, int, str], ...] = (
    # (max_batch_size_inclusive, k_max, tier_mode) — 17..48 GB GPUs (L4/A10/3090/4090/L40S)
    (4, 4, "hybrid"),        # B = 1..4   -> K = 4
    (12, 2, "hybrid"),       # B = 5..12  -> K = 2
    (24, 1, "suffix_only"),  # B = 13..24 -> K = 1
)

WORKSTATION_16GB_ROOFLINE_LUT: tuple[tuple[int, int, str], ...] = (
    # (max_batch_size_inclusive, k_max, tier_mode) — <=16 GB GPUs (RTX 3060 12GB / 4060 Ti 16GB)
    # Pure binary {K=4, K=0} tightened to B<=2 so fast targets (t_AR < 15ms) never pay q=5 compute
    # tax at B=3..4 and vLLM V1 ONLY hits FULL CUDA graphs (q=5 for B<=2, q=1 for B>=3).
    (2, 4, "hybrid"),        # B = 1..2   -> K = 4 (q=5 FULL CG, memory-bandwidth bound)
)


def detect_gpu_vram_gb(device: torch.device | str | None = None) -> float:
    """Return total GPU VRAM in GiB (defaults to 80.0 when CUDA is unavailable)."""
    if not torch.cuda.is_available():
        return 80.0
    dev = torch.device(device) if device is not None else torch.device("cuda")
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return float(torch.cuda.get_device_properties(idx).total_memory) / float(1024**3)


def estimate_gdn_state_bytes_per_slot(
    *,
    num_gdn_layers: int = 24,
    num_heads: int = 32,
    head_dim: int = 128,
    d_state: int = 128,
    conv_kernel: int = 4,
    ssm_dtype_bytes: int = 2,
) -> int:
    """Estimate bytes required for ONE hybrid recurrent (GDN / Mamba) state slot across all layers.

    For `Qwen3.5-4B` (24 GDN layers, 32 heads, d_head=128, d_state=128, BF16):
      `ssm_state = 32 * 128 * 128 * 2 = 1.0 MiB/layer` + `conv_state ~= 32 KiB/layer`
      => `~24.8 MiB` per recurrent state slot (multiplied by `1 + K` under vLLM `MambaSpec`!).
    """
    ssm_bytes = int(num_heads) * int(head_dim) * int(d_state) * int(ssm_dtype_bytes)
    conv_bytes = int(num_heads) * int(head_dim) * int(conv_kernel) * int(ssm_dtype_bytes)
    return max(1, int(num_gdn_layers)) * (ssm_bytes + conv_bytes)


def cap_hybrid_spec_k_for_vram(
    *,
    free_state_vram_gb: float,
    bytes_per_gdn_state_slot: int,
    target_concurrency: int,
    requested_k: int,
    safety_multiplier: float = 2.0,
) -> int:
    """Up-front `MambaSpec` concurrency guard before `vLLM` engine initialization.

    Because `vLLM`'s `MambaSpec` pre-allocates `1 + K` recurrent state clones per active slot
    at engine startup, choosing `K = 4` on a tight-VRAM GPU multiplies GDN state consumption
    by `5x`, forcing `B = 8` workloads to serialize at `~3` concurrent requests.

    Returns the largest `k in [0, requested_k]` whose `1 + k` state clones fit at least
    `safety_multiplier * target_concurrency` concurrent slots in `free_state_vram_gb`,
    returning `0` (disable speculative cloning at startup) if even `K = 1` would starve concurrency.
    """
    req_k = max(0, int(requested_k))
    conc = max(1, int(target_concurrency))
    if req_k == 0:
        return 0
    free_bytes = max(0.0, float(free_state_vram_gb)) * float(1024**3)
    slot_bytes = max(1, int(bytes_per_gdn_state_slot))
    total_slots = int(free_bytes // slot_bytes)
    required_base = max(1, int(round(float(safety_multiplier) * conc)))
    for k in range(req_k, 0, -1):
        if total_slots >= required_base * (1 + k):
            return k
    return 0


@dataclass
class BatchStepBudget:
    batch_size: int
    k_max: int
    tier_mode: Literal["hybrid", "suffix_only", "disabled"]
    allow_neural: bool
    allow_suffix: bool


class BatchRooflineScheduler:
    """Roofline-aware dynamic `K(B)` batch-size scheduler (`vLLM` `num_speculative_tokens_per_batch_size`)."""

    def __init__(
        self,
        lut: Sequence[tuple[int, int, str]] = DEFAULT_ROOFLINE_LUT,
        *,
        hard_batch_cutoff: int = 96,
        kv_throttle_threshold: float = 0.85,
    ) -> None:
        self.lut = sorted(
            [(int(b), int(k), str(m)) for b, k, m in lut], key=lambda item: item[0]
        )
        self.hard_batch_cutoff = int(hard_batch_cutoff)
        self.kv_throttle_threshold = float(kv_throttle_threshold)

    @classmethod
    def for_gpu_vram(
        cls,
        vram_gb: float | None = None,
        *,
        kv_throttle_threshold: float = 0.85,
    ) -> "BatchRooflineScheduler":
        """Build a GPU-tier-calibrated `K(B)` scheduler (`12-16 GB` workstation vs `24-48 GB`
        midrange vs `80+ GB` datacenter) so small GPUs throttle `K -> 0` at `B >= 5`."""
        gb = detect_gpu_vram_gb() if vram_gb is None else float(vram_gb)
        if gb <= 16.5:
            return cls(
                lut=WORKSTATION_16GB_ROOFLINE_LUT,
                hard_batch_cutoff=2,
                kv_throttle_threshold=kv_throttle_threshold,
            )
        if gb <= 49.0:
            return cls(
                lut=MIDRANGE_48GB_ROOFLINE_LUT,
                hard_batch_cutoff=24,
                kv_throttle_threshold=kv_throttle_threshold,
            )
        return cls(
            lut=DEFAULT_ROOFLINE_LUT,
            hard_batch_cutoff=96,
            kv_throttle_threshold=kv_throttle_threshold,
        )

    def budget_for_batch(
        self,
        batch_size: int,
        *,
        kv_cache_usage: float | None = None,
        free_kv_blocks: int | None = None,
        blocks_needed_for_spec: int | None = None,
        mean_seq_len: float | None = None,
        model_weight_bytes: int | None = None,
        kv_bytes_per_token: int | None = None,
        kv_to_weight_cutoff: float = 1.25,
    ) -> BatchStepBudget:
        b = max(1, int(batch_size))
        # Guard: throttle K -> 0 whenever KV/GDN block pressure exceeds 85% or
        # speculative block reservation would preempt/serialize queued requests!
        if kv_cache_usage is not None and float(kv_cache_usage) >= self.kv_throttle_threshold:
            return BatchStepBudget(
                batch_size=b, k_max=0, tier_mode="disabled", allow_neural=False, allow_suffix=False
            )
        if (
            free_kv_blocks is not None
            and blocks_needed_for_spec is not None
            and int(free_kv_blocks) < int(blocks_needed_for_spec)
        ):
            return BatchStepBudget(
                batch_size=b, k_max=0, tier_mode="disabled", allow_neural=False, allow_suffix=False
            )
        if b > self.hard_batch_cutoff:
            return BatchStepBudget(
                batch_size=b, k_max=0, tier_mode="disabled", allow_neural=False, allow_suffix=False
            )
        # Explicit (B, mean_L_kv) weight+KV bandwidth roofline:
        # Once per-step KV cache reads (B * mean_L_kv * kv_bytes_per_token) surpass the model
        # weight footprint by `kv_to_weight_cutoff`, target verification shifts from weight-bound
        # to KV-bandwidth-bound and extra verify slots K lose their free arithmetic headroom.
        if (
            mean_seq_len is not None
            and model_weight_bytes is not None
            and kv_bytes_per_token is not None
            and float(mean_seq_len) > 0.0
            and int(model_weight_bytes) > 0
            and int(kv_bytes_per_token) > 0
        ):
            kv_step_bytes = float(b) * float(mean_seq_len) * float(kv_bytes_per_token)
            if (kv_step_bytes / float(model_weight_bytes)) >= float(kv_to_weight_cutoff):
                return BatchStepBudget(
                    batch_size=b, k_max=0, tier_mode="disabled", allow_neural=False, allow_suffix=False
                )
        for max_b, k_max, mode in self.lut:
            if b <= max_b:
                m: Literal["hybrid", "suffix_only", "disabled"] = (
                    "hybrid" if mode == "hybrid" else ("suffix_only" if mode == "suffix_only" else "disabled")
                )
                return BatchStepBudget(
                    batch_size=b,
                    k_max=k_max,
                    tier_mode=m,
                    allow_neural=(m == "hybrid" and k_max > 0),
                    allow_suffix=(m in ("hybrid", "suffix_only") and k_max > 0),
                )
        return BatchStepBudget(
            batch_size=b, k_max=0, tier_mode="disabled", allow_neural=False, allow_suffix=False
        )

    def compute_ragged_verify_lengths(
        self,
        prefix_survival: torch.Tensor,         # [B, K] a_{b,j}
        break_even_thresholds: Sequence[float] | torch.Tensor,
        *,
        dp_synced_k_max: int | None = None,
    ) -> torch.Tensor:
        """Combine global `K_max(B)` ceiling (optionally DP-synced) with per-request confidence
        survival `a_{b,j}` to produce ragged per-sequence verification lengths `[B]`."""
        B, K = prefix_survival.shape
        budget = self.budget_for_batch(B)
        k_cap = budget.k_max if dp_synced_k_max is None else min(budget.k_max, int(dp_synced_k_max))
        if k_cap <= 0 or not budget.allow_neural:
            return torch.zeros(B, dtype=torch.long, device=prefix_survival.device)
        lim = min(K, k_cap)
        thr = (
            break_even_thresholds[:lim].to(device=prefix_survival.device, dtype=prefix_survival.dtype)
            if isinstance(break_even_thresholds, torch.Tensor)
            else torch.tensor(list(break_even_thresholds)[:lim], dtype=prefix_survival.dtype, device=prefix_survival.device)
        )
        ok = prefix_survival[:, :lim] >= thr.unsqueeze(0)
        cum_ok = torch.cumprod(ok.to(torch.int64), dim=-1)
        return cum_ok.sum(dim=-1)

    def to_vllm_batch_size_map(self, max_batch: int = 128) -> dict[int, int]:
        """Export dense `batch_size -> k_max` map."""
        return {b: self.budget_for_batch(b).k_max for b in range(1, max_batch + 1)}

    def to_vllm_batch_size_ranges(self, max_batch: int = 256) -> list[tuple[int, int, int]]:
        """Export upstream vLLM `list[tuple[min_b, max_b, k]]` schema for
        `SpeculativeConfig.num_speculative_tokens_per_batch_size`, including the explicit
        trailing `(hard_batch_cutoff + 1, max_batch, 0)` range so vLLM's scheduler disables
        speculative verification (`K = 0`) past the GPU roofline cutoff instead of carrying
        forward the last non-zero `K`."""
        ranges: list[tuple[int, int, int]] = []
        lo = 1
        for hi, k_max, _mode in self.lut:
            eff_hi = min(int(hi), self.hard_batch_cutoff, int(max_batch))
            if eff_hi >= lo and k_max > 0:
                ranges.append((lo, eff_hi, int(k_max)))
                lo = eff_hi + 1
        if lo <= int(max_batch):
            ranges.append((lo, int(max_batch), 0))
        return ranges


def sync_dp_step_k(
    local_k: int,
    *,
    dp_group: Any | None = None,
    peer_ks: Sequence[int] | None = None,
) -> int:
    """Data/Expert Parallelism (`DP/EP`) collective guard: synchronize scalar `K_step` via
    `all_reduce(MIN)` so MoE `all-to-all` collectives never deadlock across DP ranks."""
    k = max(0, int(local_k))
    if peer_ks is not None:
        return min([k] + [max(0, int(x)) for x in peer_ks])
    if dp_group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        t = torch.tensor([k], dtype=torch.int64, device=dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=dp_group)
        return int(t.item())
    return k


@dataclass
class ClusterRuntimeConfig:
    """Unified `--mode=local` vs `--mode=cluster` topology descriptor."""

    mode: Literal["local", "cluster"] = "local"
    tp_rank: int = 0
    tp_world_size: int = 1
    pp_rank: int = 0
    pp_world_size: int = 1
    dp_rank: int = 0
    dp_world_size: int = 1
    disagg_role: Literal["colocated", "prefill", "decode"] = "colocated"

    def should_mount_af_header(self) -> bool:
        """Co-locate `AF-Header` ONLY on the final pipeline stage of Decode/Colocated workers.
        Prefill nodes in `1P1D` disaggregated deployments stay 100% UniSpec-free."""
        if self.disagg_role == "prefill":
            return False
        return self.pp_rank == (self.pp_world_size - 1)

    def should_run_local_sidecar_autograd(self) -> bool:
        """Never run PyTorch autograd on enterprise serving GPUs during live traffic."""
        return self.mode == "local"

    @staticmethod
    def build_kv_transfer_params(
        prompt_token_ids: Sequence[int],
        *,
        tenant_id: int,
        retention_policy: int = 0,
        req_id: int = 0,
    ) -> dict[str, Any]:
        """Attach `prompt_token_ids` + tenant metadata to RDMA/Mooncake `kv_transfer_params`
        so Decode's CPU threads build the active-context suffix tree while KV blocks transfer."""
        return {
            "unispec_prompt_token_ids": [int(t) for t in prompt_token_ids],
            "unispec_tenant_id": int(tenant_id),
            "unispec_retention_policy": int(retention_policy),
            "unispec_req_id": int(req_id),
        }

    @staticmethod
    def ingest_kv_transfer_on_decode(
        tenant_suffix_engine: Any,
        kv_transfer_params: dict[str, Any],
    ) -> bool:
        """Populate Decode worker's tenant-isolated active suffix tree from RDMA handoff params."""
        toks = kv_transfer_params.get("unispec_prompt_token_ids")
        if not toks:
            return False
        tid = int(kv_transfer_params.get("unispec_tenant_id", 0))
        req_id = int(kv_transfer_params.get("unispec_req_id", 0))
        policy = int(kv_transfer_params.get("unispec_retention_policy", 0))
        tenant_suffix_engine.set_tenant_policy(tid, policy)
        tenant_suffix_engine.update_active(tid, req_id, toks)
        return True


class ClusterTraceForwarder:
    """Enterprise consumer for the 128-byte `ShmVerifyRing`: drains opt-in (`Persist`) records
    off the serving host to JSONL / Kafka / S3 without touching serving GPUs."""

    def __init__(
        self,
        shm_ring: Any,
        *,
        sink_fn: Callable[[list[dict[str, Any]]], None] | None = None,
        spool_path: str | Path | None = None,
    ) -> None:
        self.shm_ring = shm_ring
        self.sink_fn = sink_fn
        self.spool_path = Path(spool_path) if spool_path is not None else None
        if self.spool_path is not None:
            self.spool_path.parent.mkdir(parents=True, exist_ok=True)
        self.forwarded_count: int = 0
        self.filtered_non_persist: int = 0

    def drain_once(self, max_items: int = 1024) -> int:
        raw = self.shm_ring.pop_batch(max_items)
        if not raw:
            return 0
        records: list[dict[str, Any]] = []
        for seq_id, tok_id, pos, acc_mask, slot, flags, top16_ids, top16_lps, session_hash in raw:
            # Bits 0..2 encode RetentionPolicy (0 = Persist)
            if (int(flags) & 0x03) != 0:
                self.filtered_non_persist += 1
                continue
            records.append(
                {
                    "ts": time.time(),
                    "seq_id": int(seq_id),
                    "tenant_session_hash": int(session_hash),
                    "token_id": int(tok_id),
                    "position": int(pos),
                    "accepted_bitmask": int(acc_mask),
                    "draft_slot": int(slot),
                    "top16_ids": list(top16_ids),
                    "top16_logprobs": [round(float(v), 4) for v in top16_lps],
                }
            )
        if not records:
            return 0
        if self.sink_fn is not None:
            self.sink_fn(records)
        if self.spool_path is not None:
            with self.spool_path.open("a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
        self.forwarded_count += len(records)
        return len(records)


class AdapterLocalityScheduler:
    """`llm-d`-style adapter-locality replica router preventing cold S-LoRA HBM thrashing.

    Routes requests for `tenant_id` to the replica currently holding its warm ~344 KB LoRA
    adapter whenever that replica's queue depth stays below `max_imbalance` over the lightest
    replica, falling back to consistent-hash / least-loaded placement otherwise.
    """

    def __init__(self, num_replicas: int, *, max_imbalance: int = 8) -> None:
        self.num_replicas = max(1, int(num_replicas))
        self.max_imbalance = max(1, int(max_imbalance))
        self.replica_loads: list[int] = [0] * self.num_replicas
        self.replica_warm_tenants: list[set[int]] = [set() for _ in range(self.num_replicas)]

    def route_request(self, tenant_id: int) -> int:
        min_load = min(self.replica_loads)
        # 1. Prefer a replica that already holds this tenant's warm S-LoRA adapter
        warm_candidates = [
            r for r in range(self.num_replicas)
            if tenant_id in self.replica_warm_tenants[r]
            and self.replica_loads[r] <= min_load + self.max_imbalance
        ]
        if warm_candidates:
            chosen = min(warm_candidates, key=lambda r: self.replica_loads[r])
        else:
            # 2. Consistent-hash primary if within load bound, else least-loaded replica
            primary = int(tenant_id) % self.num_replicas
            if self.replica_loads[primary] <= min_load + self.max_imbalance:
                chosen = primary
            else:
                chosen = min(range(self.num_replicas), key=lambda r: self.replica_loads[r])
        self.replica_loads[chosen] += 1
        self.replica_warm_tenants[chosen].add(tenant_id)
        return chosen

    def release_request(self, replica_id: int) -> None:
        if 0 <= replica_id < self.num_replicas:
            self.replica_loads[replica_id] = max(0, self.replica_loads[replica_id] - 1)
