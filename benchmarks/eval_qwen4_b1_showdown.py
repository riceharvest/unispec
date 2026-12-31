#!/usr/bin/env python3
"""Apples-to-Apples B=1 Showdown on RadixArk/Qwen4-35B-A3B-NVFP4 (vLLM V1):
  1. Vanilla AR
  2. Native Qwen4 MTP (K=3, +2.25 GB extra VRAM)
  3. UniSpec 50M-25B Gear-2 Merged 8L LoRA (K=5 & K=6, +0.50 GB extra VRAM, 0.00 ms LoRA overhead)

Evaluates all modes in isolated subprocesses on the exact same 20 held-out prompts
(10 Structured JSON/Code/MCP + 10 Open-Ended Chat, max_tokens=64, T=0.0).

Note: Requires `VLLM_ENABLE_V1_MULTIPROCESSING=0` (enforced automatically below before
importing `vllm`) so steady-state eval can disable online training and sync adapter weights.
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

import torch

from eval_qwen4_35b_4way_showdown import build_mixed_prompts


def run_single(
    *,
    model_id: str,
    mode: str,
    ckpt_path: str,
    adapter_path: str,
    n_prompts: int,
    max_tokens: int,
    out_file: str,
) -> None:
    from unispec.vllm_plugin import register_unispec_plugin

    register_unispec_plugin()
    from vllm import LLM, SamplingParams

    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_util = 0.93 if total_gb < 40.0 else 0.80
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "max_model_len": 2048,
        "max_num_seqs": 4 if total_gb < 40.0 else 8,
        "gpu_memory_utilization": gpu_util,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "trust_remote_code": True,
    }
    if mode == "vanilla_ar":
        pass
    elif mode == "native_mtp":
        llm_kwargs["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": 3,
        }
    elif mode in ("unispec_gear2_k5", "unispec_gear2_k6", "unispec_gear2_k7"):
        k_val = int(mode[-1])
        llm_kwargs["speculative_config"] = {
            "method": "unispec",
            "num_speculative_tokens": k_val,
            "speculator_options": {
                "runtime_v2": True,
                "pretrained_ckpt": ckpt_path,
                "adapter_path": adapter_path,
                "num_speculative_tokens": k_val,
            },
        }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"\n=== [{model_id} | {mode}] Launching vLLM V1 ===", flush=True)
    t_init0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    t_init = time.perf_counter() - t_init0
    alloc_mb = float(torch.cuda.memory_allocated()) / 1e6

    # Disable live training during pure steady-state B=1 eval so loaded Gear-2 adapter is timed cleanly
    if mode.startswith("unispec_"):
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
                f"Failed to locate in-process UniSpec runtime handle for mode {mode!r}. "
                "Ensure VLLM_ENABLE_V1_MULTIPROCESSING=0 is set before importing vllm "
                f"(current value: {os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')!r})."
            )
        rt.cfg.enable_online_training = False
        if rt._native is not None and rt.core is not None:
            with torch.inference_mode():
                rt._native.sync_adapter_from_core(rt.core)

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    prompts = build_mixed_prompts(n_prompts, seed_offset=1160)
    # Warmup 2 prompts
    _ = llm.generate(prompts[:2], sp, use_tqdm=False)
    torch.cuda.synchronize()

    eng = llm.llm_engine
    stats = {
        "json": {"toks": 0, "steps": 0, "wall_s": 0.0, "dec_s": 0.0, "dec_steps": 0},
        "chat": {"toks": 0, "steps": 0, "wall_s": 0.0, "dec_s": 0.0, "dec_steps": 0},
    }
    generated_sequences: list[list[int]] = []
    for idx, p in enumerate(prompts):
        eng.add_request(f"r{idx}", p, sp)
        t0 = time.perf_counter()
        steps = 0
        dec_s = 0.0
        dec_steps = 0
        nt = 0
        seq_ids: list[int] = []
        while eng.has_unfinished_requests():
            ts0 = time.perf_counter()
            outs = eng.step()
            ts1 = time.perf_counter()
            steps += 1
            if steps > 1:
                dec_s += (ts1 - ts0)
                dec_steps += 1
            for o in outs:
                if o.finished and o.outputs:
                    seq_ids = list(o.outputs[0].token_ids)
                    nt = len(seq_ids)
        generated_sequences.append(seq_ids)
        wall_s = time.perf_counter() - t0
        key = "json" if (idx % 2 == 0) else "chat"
        stats[key]["toks"] += nt
        stats[key]["steps"] += steps
        stats[key]["wall_s"] += wall_s
        stats[key]["dec_s"] += dec_s
        stats[key]["dec_steps"] += dec_steps

    def _summarize(d: dict[str, Any]) -> dict[str, float]:
        toks = d["toks"]
        steps = max(1, d["steps"])
        dec_steps = max(1, d["dec_steps"])
        # First step emits 1 token (prefill), remaining `toks - n_reqs` emitted in decode steps
        dec_toks = max(1, toks - (n_prompts // 2 if d is not all_d else n_prompts))
        return {
            "tau": round(toks / steps, 3),
            "wall_tok_s": round(toks / max(1e-6, d["wall_s"]), 1),
            "decode_tok_s": round(dec_toks / max(1e-6, d["dec_s"]), 1),
            "decode_step_ms": round(d["dec_s"] * 1000.0 / dec_steps, 2),
        }

    all_d = {
        "toks": stats["json"]["toks"] + stats["chat"]["toks"],
        "steps": stats["json"]["steps"] + stats["chat"]["steps"],
        "wall_s": stats["json"]["wall_s"] + stats["chat"]["wall_s"],
        "dec_s": stats["json"]["dec_s"] + stats["chat"]["dec_s"],
        "dec_steps": stats["json"]["dec_steps"] + stats["chat"]["dec_steps"],
    }
    res = {
        "mode": mode,
        "init_s": round(t_init, 1),
        "alloc_mb": round(alloc_mb, 1),
        "json": _summarize(stats["json"]),
        "chat": _summarize(stats["chat"]),
        "all": _summarize(all_d),
        "generated_sequences": generated_sequences,
    }
    print(
        f"[{mode}] alloc={alloc_mb:.0f}MB | "
        f"JSON: {res['json']['decode_tok_s']:5.1f} dec / {res['json']['wall_tok_s']:5.1f} wall (tau={res['json']['tau']:.3f}, step={res['json']['decode_step_ms']:.2f}ms) | "
        f"CHAT: {res['chat']['decode_tok_s']:5.1f} dec / {res['chat']['wall_tok_s']:5.1f} wall (tau={res['chat']['tau']:.3f}) | "
        f"ALL: {res['all']['decode_tok_s']:5.1f} dec / {res['all']['wall_tok_s']:5.1f} wall (tau={res['all']['tau']:.3f})",
        flush=True,
    )
    Path(out_file).write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--modes", default="vanilla_ar,native_mtp,unispec_gear2_k5,unispec_gear2_k6")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default="benchmarks/artifacts/qwen4_b1_showdown.json")
    ap.add_argument("--single-mode", default="")
    args = ap.parse_args()

    if args.single_mode:
        run_single(
            model_id=args.model,
            mode=args.single_mode,
            ckpt_path=args.ckpt,
            adapter_path=args.adapter,
            n_prompts=args.n_prompts,
            max_tokens=args.max_tokens,
            out_file=args.out,
        )
        return

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out: dict[str, Any] = {"model": args.model, "n_prompts": args.n_prompts, "max_tokens": args.max_tokens, "modes": {}}
    sub_env = dict(os.environ)
    sub_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    for m in modes:
        sub = f"/tmp/b1_{m}.json"
        proc = subprocess.run([
            sys.executable, __file__,
            "--model", args.model, "--ckpt", args.ckpt, "--adapter", args.adapter,
            "--n-prompts", str(args.n_prompts), "--max-tokens", str(args.max_tokens),
            "--out", sub, "--single-mode", m,
        ], env=sub_env)
        if proc.returncode == 0 and Path(sub).exists():
            out["modes"][m] = json.loads(Path(sub).read_text(encoding="utf-8"))
        else:
            out["modes"][m] = {"error": f"exit {proc.returncode}"}

    ref_seqs = (out["modes"].get("vanilla_ar") or {}).get("generated_sequences")
    if ref_seqs:
        for m in modes:
            r = out["modes"].get(m, {})
            seqs = r.pop("generated_sequences", None)
            if seqs and len(seqs) == len(ref_seqs):
                exact = sum(1 for a, b in zip(ref_seqs, seqs) if a == b)
                tok_match = sum(sum(1 for x, y in zip(a, b) if x == y) for a, b in zip(ref_seqs, seqs))
                tok_tot = sum(len(a) for a in ref_seqs)
                r["seq_exact_match_rate"] = round(exact / max(1, len(ref_seqs)), 4)
                r["token_match_rate"] = round(tok_match / max(1, tok_tot), 4)

    print("\n=== APPLES-TO-APPLES B=1 SHOWDOWN SUMMARY ===", flush=True)
    for m in modes:
        r = out["modes"].get(m, {})
        if "all" in r:
            print(
                f"{m:18s} | alloc={r['alloc_mb']:6.0f}MB | "
                f"JSON={r['json']['decode_tok_s']:5.1f} ({r['json']['tau']:.2f}t) | "
                f"CHAT={r['chat']['decode_tok_s']:5.1f} ({r['chat']['tau']:.2f}t) | "
                f"ALL={r['all']['decode_tok_s']:5.1f} dec / {r['all']['wall_tok_s']:5.1f} wall ({r['all']['tau']:.2f}t)",
                flush=True,
            )
        else:
            print(f"{m:18s} | ERR: {r}", flush=True)

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {p}", flush=True)


if __name__ == "__main__":
    main()
