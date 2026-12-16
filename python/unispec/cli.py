"""UniSpec dual-mode CLI (`unispec --mode=local` vs `unispec --mode=cluster`).

Exposes topology validation, roofline `K(B)` LUT inspection, PP/1P1D placement checks,
and the non-blocking `ClusterTraceForwarder` consumer for `ShmVerifyRing`.
"""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from unispec import _core as rust_core
from unispec.proposer.cluster_runtime import (
    ClusterRuntimeConfig,
    ClusterTraceForwarder,
)
from unispec.proposer.profiler import StartupHardwareProfiler


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="unispec",
        description="UniSpec Universal Speculative Decoding Runtime (Local & Enterprise Cluster)",
    )
    parser.add_argument("--mode", choices=("local", "cluster"), default="local")
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--tp-world-size", type=int, default=1)
    parser.add_argument("--pp-rank", type=int, default=0)
    parser.add_argument("--pp-world-size", type=int, default=1)
    parser.add_argument("--dp-rank", type=int, default=0)
    parser.add_argument("--dp-world-size", type=int, default=1)
    parser.add_argument(
        "--disagg-role",
        choices=("colocated", "prefill", "decode"),
        default="colocated",
    )
    parser.add_argument("--model-id", type=str, default="qwen3.5-4b")
    parser.add_argument("--quant-format", type=str, default="bf16")
    parser.add_argument(
        "--forward-shm",
        type=str,
        default=None,
        help="Optional POSIX shm verify ring path to drain once into --spool-jsonl.",
    )
    parser.add_argument("--spool-jsonl", type=str, default=None)
    args = parser.parse_args(argv)

    rt = ClusterRuntimeConfig(
        mode=args.mode,
        tp_rank=args.tp_rank,
        tp_world_size=args.tp_world_size,
        pp_rank=args.pp_rank,
        pp_world_size=args.pp_world_size,
        dp_rank=args.dp_rank,
        dp_world_size=args.dp_world_size,
        disagg_role=args.disagg_role,
    )
    sched = StartupHardwareProfiler().build_batch_roofline_scheduler(
        model_id=args.model_id,
        quant_format=args.quant_format,
    )

    forwarded = 0
    if args.forward_shm:
        ring = rust_core.ShmVerifyRing.open(args.forward_shm)
        fwd = ClusterTraceForwarder(ring, spool_path=args.spool_jsonl)
        forwarded = fwd.drain_once(4096)

    summary = {
        "mode": rt.mode,
        "record_size_bytes": rust_core.record_size_bytes(),
        "mount_af_header_on_this_worker": rt.should_mount_af_header(),
        "local_sidecar_autograd_allowed": rt.should_run_local_sidecar_autograd(),
        "sharding": {
            "tp": f"{rt.tp_rank}/{rt.tp_world_size}",
            "pp": f"{rt.pp_rank}/{rt.pp_world_size}",
            "dp": f"{rt.dp_rank}/{rt.dp_world_size}",
            "disagg_role": rt.disagg_role,
        },
        "roofline_k_by_batch_sample": {
            b: sched.budget_for_batch(b).k_max for b in (1, 16, 32, 48, 64, 96, 128)
        },
        "forwarded_records": forwarded,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
