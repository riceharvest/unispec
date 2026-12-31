#!/usr/bin/env python3
"""Multi-Model & High-Batch (B = 1, 8, 16, 32, 64) Verification Sweep for UniSpec Gear-2 (90da7fd).

Supports two clean apples-to-apples modes (isolated subprocess per engine config):
  1. `--suite online_multimodel`:
     For each model (e.g. Qwen3-8B, Mistral-Nemo-12B, Gemma-3-12B-IT):
       - Vanilla AR at B = 1, 8, 16, 32, 64
       - UniSpec Gear-2 (100% COLD start -> live online Gear-1 + Gear-2 w2-LoRA self-learning
         over 60 mixed prompts -> steady-state B = 1, 8, 16, 32, 64, lossless T=0 verified!)
  2. `--suite qwen4_batch`:
     On RadixArk/Qwen4-35B-A3B-NVFP4:
       - Vanilla AR vs. Native MTP (K=3) vs. UniSpec Gear-2 (K=3 for B=1..64 + K=5 at B=1)
         on the exact same held-out 50/50 JSON+Chat prompts.

Note: Requires `VLLM_ENABLE_V1_MULTIPROCESSING=0` (enforced automatically below before
importing `vllm`) so the worker can access the in-process UniSpec runtime handle to toggle
online training, configure Gear-2, and sync adapter weights between warmup and evaluation.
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

from eval_qwen4_35b_4way_showdown import build_mixed_prompts


def _bench_batch(
    llm: Any,
    prompts: list[str],
    batch_size: int,
    max_tokens: int,
    *,
    capture_texts: bool = False,
    continuous: bool = False,
) -> dict[str, Any]:
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    eng = llm.llm_engine

    if continuous and batch_size > 1:
        # True continuous batching: maintain exact concurrency `batch_size` across a 3*B queue
        total_reqs = batch_size * 3
        queue = [prompts[i % len(prompts)] for i in range(total_reqs)]
        next_idx = 0
        in_flight = 0
        while next_idx < total_reqs and in_flight < batch_size:
            eng.add_request(f"cb{batch_size}_{next_idx}", queue[next_idx], sp)
            next_idx += 1
            in_flight += 1
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tot_toks = 0
        tot_steps = 0
        active_req_steps = 0
        step_ms_all: list[float] = []
        while eng.has_unfinished_requests():
            active_now = in_flight
            ts0 = time.perf_counter()
            outs = eng.step()
            ts1 = time.perf_counter()
            tot_steps += 1
            active_req_steps += active_now
            if tot_steps > 2 and active_now == batch_size:
                step_ms_all.append((ts1 - ts0) * 1000.0)
            for o in outs:
                if o.finished and o.outputs:
                    tot_toks += len(o.outputs[0].token_ids)
                    in_flight -= 1
                    if next_idx < total_reqs:
                        eng.add_request(f"cb{batch_size}_{next_idx}", queue[next_idx], sp)
                        next_idx += 1
                        in_flight += 1
        torch.cuda.synchronize()
        tot_wall = time.perf_counter() - t0
        avg_tau = tot_toks / max(1, active_req_steps)
        tok_s = tot_toks / max(1e-6, tot_wall)
        p99_tpot = float(np.percentile(step_ms_all, 99)) / max(1.0, avg_tau) if step_ms_all else 0.0
        mean_step = float(np.mean(step_ms_all)) if step_ms_all else 0.0
        return {
            "batch_size": batch_size,
            "continuous": True,
            "total_reqs": total_reqs,
            "tok_s": round(tok_s, 1),
            "tau": round(avg_tau, 3),
            "mean_step_ms": round(mean_step, 2),
            "p99_tpot_ms": round(p99_tpot, 2),
            "tot_toks": tot_toks,
            "tot_steps": tot_steps,
        }

    # For B=1 run 10 prompts (5 JSON + 5 Chat); for B>=8 run 1 full batch of B prompts
    if batch_size == 1:
        rounds = [[p] for p in prompts[:10]]
    else:
        rounds = [prompts[:batch_size]]

    tot_toks = 0
    tot_steps = 0
    tot_wall = 0.0
    step_ms_all: list[float] = []
    texts: list[str] = []

    for r_i, batch in enumerate(rounds):
        for j, p in enumerate(batch):
            eng.add_request(f"b{batch_size}_r{r_i}_{j}", p, sp)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step_i = 0
        fin_toks = 0
        fin_map: dict[str, str] = {}
        while eng.has_unfinished_requests():
            ts0 = time.perf_counter()
            outs = eng.step()
            ts1 = time.perf_counter()
            step_i += 1
            if step_i > 1:
                step_ms_all.append((ts1 - ts0) * 1000.0)
            for o in outs:
                if o.finished and o.outputs:
                    fin_toks += len(o.outputs[0].token_ids)
                    if capture_texts:
                        fin_map[o.request_id] = o.outputs[0].text
        torch.cuda.synchronize()
        tot_wall += time.perf_counter() - t0
        tot_toks += fin_toks
        tot_steps += step_i
        if capture_texts:
            for j in range(len(batch)):
                texts.append(fin_map.get(f"b{batch_size}_r{r_i}_{j}", ""))

    avg_tau = tot_toks / max(1, tot_steps * batch_size)
    tok_s = tot_toks / max(1e-6, tot_wall)
    p99_tpot = float(np.percentile(step_ms_all, 99)) / max(1.0, avg_tau) if step_ms_all else 0.0
    mean_step = float(np.mean(step_ms_all)) if step_ms_all else 0.0
    out: dict[str, Any] = {
        "batch_size": batch_size,
        "tok_s": round(tok_s, 1),
        "tau": round(avg_tau, 3),
        "mean_step_ms": round(mean_step, 2),
        "p99_tpot_ms": round(p99_tpot, 2),
        "tot_toks": tot_toks,
        "tot_steps": tot_steps,
    }
    if capture_texts:
        out["sample_texts"] = texts[:4]
    return out


def run_worker(args: argparse.Namespace) -> None:
    from unispec.vllm_plugin import register_unispec_plugin

    register_unispec_plugin()
    from vllm import LLM, SamplingParams

    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    max_b = max(batches)

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": max(max_b, 8),
        "gpu_memory_utilization": 0.90 if total_gb < 52.0 else 0.85,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "trust_remote_code": True,
    }
    if int(args.k_val) > 0 and max_b * (int(args.k_val) + 1) > 128:
        llm_kwargs["compilation_config"] = {"max_cudagraph_capture_size": max(256, max_b * (int(args.k_val) + 1))}

    if args.mode == "vanilla_ar":
        pass
    elif args.mode == "native_mtp":
        llm_kwargs["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": int(args.k_val),
        }
    elif args.mode in ("unispec_online_gear2", "unispec_warm_gear2"):
        spec_opts: dict[str, Any] = {
            "runtime_v2": True,
            "pretrained_ckpt": args.ckpt,
            "num_speculative_tokens": int(args.k_val),
            "auto_ridge_stepdown": False,
        }
        if args.mode == "unispec_warm_gear2" and args.adapter:
            spec_opts["adapter_path"] = args.adapter
        llm_kwargs["speculative_config"] = {
            "method": "unispec",
            "num_speculative_tokens": int(args.k_val),
            "speculator_options": spec_opts,
        }
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    print(f"\n=== [{args.model} | {args.mode} | K={args.k_val}] Launching vLLM V1 ===", flush=True)
    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    init_s = time.perf_counter() - t0
    alloc_mb = float(torch.cuda.memory_allocated()) / 1e6

    # Locate runtime handle if UniSpec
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

    if args.mode in ("unispec_online_gear2", "unispec_warm_gear2") and rt is None:
        raise RuntimeError(
            "Failed to locate in-process UniSpec runtime handle (`rt is None`) for mode "
            f"{args.mode!r}. Ensure VLLM_ENABLE_V1_MULTIPROCESSING=0 is set before importing vllm "
            "(current value: "
            f"{os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')!r}); otherwise online training and "
            "Gear-2 toggles become silent no-ops and training stays ON during evaluation."
        )

    online_log: dict[str, Any] = {}
    if args.mode == "unispec_online_gear2":
        # Pure LIVE online Gear-1 + Gear-2 w2-LoRA self-learning (works both in-proc and under SyncMPClient!)
        if rt is not None:
            rt.cfg.enable_online_training = True
            rt.cfg.replay.enable_gear2_w2_lora = True
            rt.cfg.replay.gear2_start_step = 40
            rt.cfg.replay.gear2_every_n_steps = 3
        sp_warm = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
        train_prompts = build_mixed_prompts(int(args.online_prompts), seed_offset=1000)
        t_ol0 = time.perf_counter()
        # Stream in micro-batches of 4 for fast online climb (~15-20s)
        eng = llm.llm_engine
        early_toks = early_steps = late_toks = late_steps = 0
        n_p = len(train_prompts)
        for s_i in range(0, n_p, 4):
            chunk = train_prompts[s_i : s_i + 4]
            for j, p in enumerate(chunk):
                eng.add_request(f"ol_{s_i}_{j}", p, sp_warm)
            st_c = 0
            tk_c = 0
            while eng.has_unfinished_requests():
                outs = eng.step()
                st_c += 1
                for o in outs:
                    if o.finished and o.outputs:
                        tk_c += len(o.outputs[0].token_ids)
            if s_i < 12:
                early_toks += tk_c
                early_steps += st_c * len(chunk)
            elif s_i >= n_p - 12:
                late_toks += tk_c
                late_steps += st_c * len(chunk)
        if rt is not None and rt.trainer is not None:
            rt.trainer.wait_idle()
            rt.trainer.maybe_swap_live_weights()
            if rt._native is not None and rt.core is not None:
                with torch.inference_mode():
                    rt._native.sync_adapter_from_core(rt.core)
        ol_s = time.perf_counter() - t_ol0
        online_log = {
            "online_prompts": n_p,
            "online_wall_s": round(ol_s, 1),
            "early_tau": round(early_toks / max(1, early_steps), 3),
            "late_tau": round(late_toks / max(1, late_steps), 3),
            "train_steps_done": int(rt.trainer._train_steps_done) if (rt is not None and rt.trainer is not None) else -1,
            "gear2_trained": bool(rt.trainer._g2_trained) if (rt is not None and rt.trainer is not None) else None,
            "swaps_applied": int(rt.trainer._swaps_applied) if (rt is not None and rt.trainer is not None) else -1,
            "ema_count": int(rt.core.bridge.ema_count.item()) if (rt is not None and rt.core and rt.core.bridge) else -1,
            "native_cuda_batch": bool(rt._native is not None) if rt is not None else None,
        }
        print(f"  [Online Gear-2 Self-Learn] {online_log}", flush=True)
        if rt is not None:
            rt.cfg.enable_online_training = False
    elif args.mode == "unispec_warm_gear2" and rt is not None:
        rt.cfg.enable_online_training = False
        if rt._native is not None and rt.core is not None:
            with torch.inference_mode():
                rt._native.sync_adapter_from_core(rt.core)
        online_log = {
            "ema_count": int(rt.core.bridge.ema_count.item()) if (rt.core and rt.core.bridge) else 0,
            "gear2_loaded": bool(rt.trainer._g2_trained) if rt.trainer is not None else False,
        }
        print(f"  [Warm Gear-2 Loaded] {online_log}", flush=True)

    # Warmup 2 held-out prompts
    eval_prompts = build_mixed_prompts(max(max_b * 3, 20), seed_offset=1160)
    _ = llm.generate(eval_prompts[:2], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    batch_results: dict[str, Any] = {}
    for b in batches:
        r = _bench_batch(
            llm,
            eval_prompts,
            b,
            int(args.max_tokens),
            capture_texts=(b == 1),
            continuous=bool(args.continuous_batching),
        )
        batch_results[str(b)] = r
        print(
            f"  [{args.mode} | B={b:2d}] tok/s={r['tok_s']:7.1f} | tau={r['tau']:.3f} | "
            f"step={r['mean_step_ms']:5.2f}ms | p99_tpot={r['p99_tpot_ms']:5.2f}ms",
            flush=True,
        )

    payload = {
        "model": args.model,
        "mode": args.mode,
        "k_val": int(args.k_val),
        "init_s": round(init_s, 1),
        "alloc_mb": round(alloc_mb, 1),
        "online_log": online_log,
        "batches": batch_results,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--suite", choices=["online_multimodel", "qwen4_batch"], default="online_multimodel")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--models", default="Qwen/Qwen3-8B,mistralai/Mistral-Nemo-Instruct-2407,unsloth/gemma-3-12b-it")
    ap.add_argument("--mtp-models", default="")
    ap.add_argument("--mode", default="vanilla_ar")
    ap.add_argument("--k-val", type=int, default=3)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--batches", default="1,8,16,32,64")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--online-prompts", type=int, default=60)
    ap.add_argument("--continuous-batching", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.worker:
        run_worker(args)
        return

    summary: dict[str, Any] = {"suite": args.suite, "batches": args.batches, "results": {}}
    if args.suite == "online_multimodel":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        mtp_set = {m.strip() for m in args.mtp_models.split(",") if m.strip()}
        for m in models:
            m_res: dict[str, Any] = {}
            run_modes = [("vanilla_ar", 0)]
            if m in mtp_set:
                run_modes.append(("native_mtp", int(args.k_val)))
            run_modes.append(("unispec_online_gear2", int(args.k_val)))
            sub_env = dict(os.environ)
            sub_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
            if "gemma" in m.lower():
                sub_env["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
            for mode, kv in run_modes:
                tmp_out = f"/tmp/sweep_{m.replace('/', '_')}_{mode}.json"
                cmd = [
                    sys.executable, __file__, "--worker",
                    "--model", m, "--mode", mode, "--k-val", str(kv),
                    "--ckpt", args.ckpt, "--batches", args.batches,
                    "--max-tokens", str(args.max_tokens),
                    "--max-model-len", str(args.max_model_len),
                    "--online-prompts", str(args.online_prompts),
                    "--out", tmp_out,
                ]
                if args.continuous_batching:
                    cmd.append("--continuous-batching")
                proc = subprocess.run(cmd, check=False, env=sub_env)
                if proc.returncode == 0 and Path(tmp_out).exists():
                    m_res[mode] = json.loads(Path(tmp_out).read_text(encoding="utf-8"))
                else:
                    m_res[mode] = {"error": f"exit_code={proc.returncode}"}
            # Lossless T=0 check at B=1
            ar_t = m_res.get("vanilla_ar", {}).get("batches", {}).get("1", {}).get("sample_texts", [])
            us_t = m_res.get("unispec_online_gear2", {}).get("batches", {}).get("1", {}).get("sample_texts", [])
            m_res["lossless_t0_exact"] = bool(ar_t and us_t and ar_t == us_t)
            summary["results"][m] = m_res
    else:
        # Qwen4-35B-A3B-NVFP4 apples-to-apples B=1,8,16,32,64
        m = args.model
        m_res = {}
        for label, mode, kv in [
            ("vanilla_ar", "vanilla_ar", 0),
            ("native_mtp", "native_mtp", 3),
            ("unispec_warm_k3", "unispec_warm_gear2", 3),
            ("unispec_warm_k4", "unispec_warm_gear2", 4),
            ("unispec_warm_k5", "unispec_warm_gear2", 5),
        ]:
            tmp_out = f"/tmp/sweep_qwen4_{label}.json"
            cmd = [
                sys.executable, __file__, "--worker",
                "--model", m, "--mode", mode, "--k-val", str(kv),
                "--ckpt", args.ckpt, "--adapter", args.adapter,
                "--batches", args.batches, "--max-tokens", str(args.max_tokens),
                "--max-model-len", str(args.max_model_len), "--out", tmp_out,
            ]
            if args.continuous_batching:
                cmd.append("--continuous-batching")
            sub_env = dict(os.environ)
            sub_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
            proc = subprocess.run(cmd, check=False, env=sub_env)
            if proc.returncode == 0 and Path(tmp_out).exists():
                m_res[label] = json.loads(Path(tmp_out).read_text(encoding="utf-8"))
            else:
                m_res[label] = {"error": f"exit_code={proc.returncode}"}
        summary["results"][m] = m_res

    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full sweep -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
