#!/usr/bin/env python3
"""Qwen4-35B-A3B-NVFP4 Online Gear-2 Maturity Curve (0 -> 60 -> 300 -> 1,000 prompts)
+ B>=64 Auto-Ridge-Stepdown Verification (`B*(1+K) >= 256 -> K=0 FULL graph`).

Note: Requires `VLLM_ENABLE_V1_MULTIPROCESSING=0` (enforced automatically below before
importing `vllm`) so the worker can access the in-process UniSpec runtime handle.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Required for in-process UniSpec runtime handle access (must be set before importing vllm).
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np
import torch

from eval_multimodel_batch_sweep import _bench_batch
from eval_qwen4_35b_4way_showdown import build_mixed_prompts


def _stream_online(llm: Any, prompts: list[str], batch_size: int = 8, max_tokens: int = 64) -> float:
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    eng = llm.llm_engine
    t0 = time.perf_counter()
    for s_i in range(0, len(prompts), batch_size):
        chunk = prompts[s_i : s_i + batch_size]
        for j, p in enumerate(chunk):
            eng.add_request(f"mat_{s_i}_{j}", p, sp)
        while eng.has_unfinished_requests():
            _ = eng.step()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def run_worker(args: argparse.Namespace) -> None:
    from unispec.vllm_plugin import register_unispec_plugin

    register_unispec_plugin()
    from vllm import LLM, SamplingParams

    batches = [1, 8, 16, 32, 64]
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "max_model_len": 1024,
        "max_num_seqs": 64,
        "gpu_memory_utilization": 0.85,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "trust_remote_code": True,
    }
    if args.mode == "unispec_maturity":
        llm_kwargs["speculative_config"] = {
            "method": "unispec",
            "num_speculative_tokens": 3,
            "speculator_options": {
                "runtime_v2": True,
                "pretrained_ckpt": args.ckpt,
                "num_speculative_tokens": 3,
                "auto_ridge_stepdown": True,
                "ridge_token_budget": 256,
            },
        }

    print(f"\n=== [{args.model} | {args.mode}] Launching vLLM V1 ===", flush=True)
    llm = LLM(**llm_kwargs)
    alloc_mb = float(torch.cuda.memory_allocated()) / 1e6
    eval_prompts = build_mixed_prompts(64, seed_offset=5000)
    _ = llm.generate(eval_prompts[:2], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    if args.mode == "vanilla_ar":
        res_b = {}
        for b in batches:
            r = _bench_batch(llm, eval_prompts, b, 64)
            res_b[str(b)] = r
            print(f"  [vanilla_ar | B={b:2d}] tok/s={r['tok_s']:7.1f} | step={r['mean_step_ms']:5.2f}ms | p99={r['p99_tpot_ms']:5.2f}ms", flush=True)
        Path(args.out).write_text(json.dumps({"alloc_mb": round(alloc_mb, 1), "batches": res_b}, indent=2))
        return

    # Locate runtime
    rt = None
    try:
        ec = llm.llm_engine.engine_core
        inner = getattr(ec, "engine_core", ec)
        w = getattr(inner.model_executor.driver_worker, "worker", inner.model_executor.driver_worker)
        spec = getattr(w.model_runner, "speculator", None)
        if spec is not None and getattr(spec, "_v2_shim", None) is not None:
            rt = spec._v2_shim.runtime
    except Exception:
        rt = None
    if rt is None:
        raise RuntimeError(
            "Failed to locate in-process UniSpec runtime handle (`rt is None`). "
            "Ensure VLLM_ENABLE_V1_MULTIPROCESSING=0 is set before importing vllm "
            f"(current value: {os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')!r})."
        )
    rt.cfg.replay.enable_gear2_w2_lora = True
    rt.cfg.replay.gear2_start_step = 40
    rt.cfg.replay.gear2_every_n_steps = 3

    milestones = [int(x) for x in args.milestones.split(",")]
    max_m = max(milestones)
    stream_prompts = build_mixed_prompts(max_m, seed_offset=100)

    out_milestones: dict[str, Any] = {}
    seen = 0
    cum_train_s = 0.0
    for m in milestones:
        if m > seen:
            rt.cfg.enable_online_training = True
            dt = _stream_online(llm, stream_prompts[seen:m], batch_size=8, max_tokens=64)
            cum_train_s += dt
            seen = m
            if rt.trainer is not None:
                rt.trainer.wait_idle()
                rt.trainer.maybe_swap_live_weights()
                if rt._native is not None and rt.core is not None:
                    with torch.inference_mode():
                        rt._native.sync_adapter_from_core(rt.core)

        rt.cfg.enable_online_training = False
        tr_meta = {
            "prompts_seen": seen,
            "cum_online_s": round(cum_train_s, 1),
            "train_steps_done": int(rt.trainer._train_steps_done) if rt.trainer else 0,
            "gear2_trained": bool(rt.trainer._g2_trained) if rt.trainer else False,
            "swaps_applied": int(rt.trainer._swaps_applied) if rt.trainer else 0,
            "ema_count": int(rt.core.bridge.ema_count.item()) if (rt.core and rt.core.bridge) else 0,
        }
        print(f"\n--- Milestone {m} prompts | {tr_meta} ---", flush=True)
        b_res = {}
        eval_bs = [1] if m == 0 else batches
        for b in eval_bs:
            r = _bench_batch(llm, eval_prompts, b, 64)
            b_res[str(b)] = r
            print(f"  [m={m:4d} | B={b:2d}] tok/s={r['tok_s']:7.1f} | tau={r['tau']:.3f} | step={r['mean_step_ms']:5.2f}ms | p99={r['p99_tpot_ms']:5.2f}ms", flush=True)
        out_milestones[str(m)] = {"meta": tr_meta, "batches": b_res}

    if args.save_adapter and rt.trainer is not None:
        rt.trainer.save_adapter(args.save_adapter)
        print(f"Saved matured online Gear-2 adapter -> {args.save_adapter}", flush=True)

    Path(args.out).write_text(
        json.dumps({"alloc_mb": round(alloc_mb, 1), "milestones": out_milestones}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--mode", default="vanilla_ar")
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--milestones", default="0,60,300,1000")
    ap.add_argument("--save-adapter", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.worker:
        run_worker(args)
        return

    res: dict[str, Any] = {"model": args.model, "milestones": args.milestones}
    sub_env = dict(os.environ)
    sub_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    for mode in ("vanilla_ar", "unispec_maturity"):
        tmp = f"/tmp/q4_mat_{mode}.json"
        cmd = [
            sys.executable, __file__, "--worker",
            "--mode", mode, "--model", args.model, "--ckpt", args.ckpt,
            "--milestones", args.milestones, "--save-adapter", args.save_adapter,
            "--out", tmp,
        ]
        p = subprocess.run(cmd, check=False, env=sub_env)
        if p.returncode == 0 and Path(tmp).exists():
            res[mode] = json.loads(Path(tmp).read_text(encoding="utf-8"))
        else:
            res[mode] = {"error": f"exit_code={p.returncode}"}

    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved maturity + auto-stepdown results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
