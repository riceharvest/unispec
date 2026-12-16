"""Startup hardware break-even profiler for `(gpu_arch, model_id, quant_format)`.

Sweeps dummy verify steps over K in {1, 2, 4, 8, 12, 16} on mount to build a marginal
verification cost LUT and automatically cap `k_max` on quantized matmul kernels (e.g.
W4A16 / INT4) that hit a GEMV-to-tile latency cliff past K = 5.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch

DEFAULT_SWEEP_KS: tuple[int, ...] = (1, 2, 4, 8, 12, 16)


@dataclass
class HardwareCostTable:
    gpu_arch: str
    model_id: str
    quant_format: str
    batch_size: int
    base_step_ms: float
    latency_ms_by_k: dict[int, float]
    break_even_thresholds: list[float]  # marginal break-even threshold per slot 1..k_max
    k_max: int
    quant_cliff_detected: bool = False
    draft_step_ms: float = 0.0
    recommended_beam_width: int = 1

    @staticmethod
    def recommend_beam_width(base_step_ms: float, *, threshold_ms: float = 25.0) -> int:
        """Auto-select `beam = 1` when target AR step latency `< 25 ms` (saving +0.37 ms/step),
        and `beam = 4` on heavier `7B+` targets where `t_AR >= 25 ms`."""
        return 1 if float(base_step_ms) < float(threshold_ms) else 4

    def threshold_for_slot(self, slot_idx: int) -> float:
        if not self.break_even_thresholds:
            return 0.25
        idx = min(slot_idx, len(self.break_even_thresholds) - 1)
        return self.break_even_thresholds[idx]

    def step_cost_ratios(self, num_steps: int, *, safety_margin: float = 1.02) -> list[float]:
        """Return relative wall-clock step cost `[T(0)/T(0), T(1)/T(0), ..., T(K)/T(0)]`
        where `T(0) = t_AR` and `T(k) = (t_draft + t_verify(k)) * safety_margin` for `k >= 1`."""
        base = max(float(self.base_step_ms), 1e-4)
        ratios = [1.0]
        for k in range(1, num_steps + 1):
            t_ver = _interpolate_latency(self.latency_ms_by_k, k)
            ratios.append(max(1.0, ((self.draft_step_ms + t_ver) / base) * safety_margin))
        return ratios

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, data: str) -> "HardwareCostTable":
        d = json.loads(data)
        d["latency_ms_by_k"] = {int(k): float(v) for k, v in d["latency_ms_by_k"].items()}
        return cls(**d)


def detect_gpu_arch() -> str:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return f"{props.name}_sm{props.major}{props.minor}"
    return "cpu"


def _interpolate_latency(measured: dict[int, float], k: int) -> float:
    if k in measured:
        return measured[k]
    keys = sorted(measured.keys())
    if k <= keys[0]:
        return measured[keys[0]]
    if k >= keys[-1]:
        return measured[keys[-1]]
    lo = max(x for x in keys if x < k)
    hi = min(x for x in keys if x > k)
    alpha = (k - lo) / (hi - lo)
    return measured[lo] * (1.0 - alpha) + measured[hi] * alpha


class StartupHardwareProfiler:
    """Benchmarks dummy verify steps across K in {1,2,4,8,12,16} and computes `k_max` + break-even LUT."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        sweep_ks: Sequence[int] = DEFAULT_SWEEP_KS,
        warmup_iters: int = 3,
        measure_iters: int = 8,
        cliff_marginal_ratio: float = 0.22,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.sweep_ks = tuple(sorted(set(sweep_ks)))
        self.warmup_iters = warmup_iters
        self.measure_iters = measure_iters
        self.cliff_marginal_ratio = cliff_marginal_ratio

    def _cache_path(self, gpu_arch: str, model_id: str, quant_format: str, batch_size: int) -> Path | None:
        if self.cache_dir is None:
            return None
        safe = f"{gpu_arch}__{model_id}__{quant_format}__b{batch_size}".replace("/", "_").replace(" ", "_")
        return self.cache_dir / f"hw_lut_{safe}.json"

    def profile(
        self,
        model_id: str,
        quant_format: str,
        *,
        batch_size: int = 1,
        verify_step_fn: Callable[[int], None] | None = None,
        draft_step_ms: float = 0.0,
        gpu_arch: str | None = None,
        use_cache: bool = True,
    ) -> HardwareCostTable:
        arch = gpu_arch or detect_gpu_arch()
        cpath = self._cache_path(arch, model_id, quant_format, batch_size)
        if use_cache and cpath is not None and cpath.exists():
            return HardwareCostTable.from_json(cpath.read_text())

        is_cuda = torch.cuda.is_available() and verify_step_fn is not None
        measured: dict[int, float] = {}

        if verify_step_fn is not None:
            # Measure K=0 (standard 1-token autoregressive decode step) plus all sweep Ks
            all_ks = (0,) + self.sweep_ks
            for k in all_ks:
                for _ in range(self.warmup_iters):
                    verify_step_fn(k)
                if is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(self.measure_iters):
                    verify_step_fn(k)
                if is_cuda:
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / self.measure_iters
                measured[k] = max(dt_ms, 1e-4)
        else:
            # Analytical hardware model calibrated to quant_format when no live verify_step_fn is given
            q = quant_format.lower()
            is_4bit = any(tag in q for tag in ("w4", "int4", "nf4", "awq", "gptq", "q4"))
            base_ms = 8.0
            measured[0] = base_ms
            for k in self.sweep_ks:
                if is_4bit:
                    # W4A16 / 4-bit matmuls stay GEMV-bound up to K=5, then jump to tiled GEMM
                    if k <= 4:
                        measured[k] = base_ms * (1.0 + 0.03 * k)
                    else:
                        measured[k] = base_ms * (1.12 + 0.28 * (k - 4))
                else:
                    # FP8 / BF16 kernels remain memory-bandwidth-bound across K=1..16
                    measured[k] = base_ms * (1.0 + 0.025 * k)

        base_ms = measured[0]
        max_sweep = max(self.sweep_ks)
        quant_lower = quant_format.lower()
        is_quant_4bit = any(tag in quant_lower for tag in ("w4", "int4", "nf4", "awq", "gptq", "q4"))

        # Build dense per-slot latency curve for k = 0..max_sweep and detect verify cliffs
        dense_lat = {k: _interpolate_latency(measured, k) for k in range(0, max_sweep + 1)}

        thresholds: list[float] = []
        k_max = max_sweep
        cliff_detected = False

        for k in range(1, max_sweep + 1):
            # Marginal latency cost of verifying token k relative to base AR decode step.
            # Slot 1 includes fixed draft + speculate-activation overhead: (t_draft + t_verify(1) - t_AR) / t_AR
            if k == 1:
                marginal_ratio = max(0.0, (draft_step_ms + dense_lat[1] - dense_lat[0]) / base_ms)
            else:
                marginal_ratio = max(0.0, (dense_lat[k] - dense_lat[k - 1]) / base_ms)
            # Detect quantized verify cliff (GEMV -> tile jump)
            if k >= 2 and marginal_ratio >= self.cliff_marginal_ratio:
                cliff_detected = True
                k_max = min(k_max, k - 1)
                break
            # Exact break-even threshold: survival a_k must beat relative step overhead + small safety margin
            # When live verify_step_fn is measured, use exact marginal_ratio + 0.05; otherwise keep conservative floor
            if verify_step_fn is not None:
                thr = max(0.08, min(0.92, marginal_ratio + 0.05))
            else:
                thr = max(0.15, min(0.85, marginal_ratio * 2.5 + 0.12))
            thresholds.append(round(thr, 4))

        # Additional hard guard for 4-bit W4A16 when benchmark noise hides a cliff right at K=5
        if is_quant_4bit and cliff_detected:
            k_max = min(k_max, 5)
            thresholds = thresholds[:k_max]
        elif is_quant_4bit and verify_step_fn is None:
            k_max = min(k_max, 5)
            thresholds = thresholds[:k_max]

        k_max = max(1, k_max)
        if not thresholds:
            thresholds = [0.25] * k_max

        lut = HardwareCostTable(
            gpu_arch=arch,
            model_id=model_id,
            quant_format=quant_format,
            batch_size=batch_size,
            base_step_ms=round(base_ms, 4),
            latency_ms_by_k={k: round(v, 4) for k, v in measured.items()},
            break_even_thresholds=thresholds,
            k_max=k_max,
            quant_cliff_detected=cliff_detected,
            draft_step_ms=round(float(draft_step_ms), 4),
            recommended_beam_width=HardwareCostTable.recommend_beam_width(base_ms),
        )

        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(lut.to_json())

        return lut

    def build_batch_roofline_scheduler(
        self,
        *,
        model_id: str,
        quant_format: str = "bf16",
        batch_breakpoints: Sequence[int] = (16, 48, 96),
        verify_step_fn_by_batch: dict[int, Callable[[int], None]] | None = None,
    ) -> Any:
        """Auto-populate `BatchRooflineScheduler` (`vLLM` `num_speculative_tokens_per_batch_size`)
        by profiling verify break-even points across batch-size tiers."""
        from unispec.proposer.cluster_runtime import BatchRooflineScheduler

        b1, b2, b3 = tuple(int(b) for b in batch_breakpoints[:3])
        is_4bit = any(t in quant_format.lower() for t in ("w4", "int4", "nf4", "awq", "gptq", "q4"))

        # Profile low-batch memory-bound regime to cap K_max automatically on 4-bit cliffs
        fn_low = verify_step_fn_by_batch.get(1) if verify_step_fn_by_batch else None
        low_table = self.profile(
            model_id=model_id,
            quant_format=quant_format,
            batch_size=1,
            verify_step_fn=fn_low,
        )
        k_low = min(6, low_table.k_max) if not is_4bit else min(4, low_table.k_max)
        k_mid = max(1, min(3, k_low // 2 + 1))

        lut = [
            (b1, k_low, "hybrid"),
            (b2, k_mid, "hybrid"),
            (b3, 1, "suffix_only"),
        ]
        return BatchRooflineScheduler(lut=lut, hard_batch_cutoff=b3)
