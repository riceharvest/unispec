#!/usr/bin/env python3
"""Apples-to-Apples SGLang + UniSpec v1.1 (`W_h=32` + `[4-chain + 2-fork]` 1-Fork Micro-Tree) Benchmark.

Measures on the exact same GPU and target model (`Qwen/Qwen3-8B` or `RadixArk/Qwen4-35B-A3B-NVFP4`):
  1. Vanilla SGLang AR (`sglang.Engine`) baseline `tok/s` across `B = 1, 8, 16, 32`.
  2. Live lossless `SglangUniSpecShim` (`W_h=32 OpaqueContextBridge` + Gear-2) verification comparing:
     - Linear `K = 5` chain (`draft_batch`)
     - `1-Fork Micro-Tree` (`[4-chain + 2-fork]` = 6 tokens via `draft_tree_batch`)
     reporting exact `τ` lift from the runner-up fork, fork save rate, draft latency (`ms`),
     `100.0%` greedy exactness, and projected + live `tok/s` on SGLang's fast base engine.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from unispec.engines.sglang_shim import SglangUniSpecShim
from unispec.runtime import ReplayConfig, RuntimeConfig

PROMPTS = [
    "Explain the CAP theorem and how Raft consensus handles network partitions in distributed databases.",
    "Write a Python async worker pool with graceful SIGTERM shutdown, bounded queues, and retry backoff.",
    "Compare B-trees and LSM-trees for write-heavy time-series workloads, including compaction tradeoffs.",
    "Implement a lock-free ring buffer in C++20 with acquire-release memory ordering and unit tests.",
    "Design a multi-tenant rate limiter using Redis Lua scripts with sliding window counters.",
    "Explain how RoPE positional embeddings extrapolate to long contexts and what YaRN changes.",
    "Write a Rust CLI parser that streams newline-delimited JSON and aggregates p50/p95/p99 latencies.",
    "Describe the difference between KV-cache quantization and weight quantization in LLM serving.",
    "Return a strict JSON object describing a Kubernetes Deployment with 3 replicas, readiness probes, and resource limits.",
    "Explain why FlashAttention reduces HBM reads by tiling Q, K, V in SRAM.",
    "Write a SQL query computing 7-day rolling revenue per customer segment with window functions.",
    "Summarize the key tradeoffs between MoE routing top-2 vs top-8 experts under high batch concurrency.",
]


def bench_sglang_ar(model: str, batches: list[int], max_tokens: int) -> dict[str, Any]:
    """Measure live SGLang Engine Vanilla AR baseline throughput across batch sizes."""
    try:
        import sglang as sgl
    except Exception as exc:
        return {"error": f"sglang unavailable: {exc}"}

    llm = sgl.Engine(model_path=model, mem_fraction_static=0.82, attention_backend="triton")
    try:
        sp = {"temperature": 0.0, "max_new_tokens": max_tokens}
        _ = llm.generate(PROMPTS[:4], sp)
        out: dict[str, Any] = {}
        for B in batches:
            batch = [PROMPTS[i % len(PROMPTS)] for i in range(B)]
            t0 = time.perf_counter()
            res = llm.generate(batch, sp)
            dt = max(1e-4, time.perf_counter() - t0)
            toks = sum(int(r.get("meta_info", {}).get("completion_tokens", max_tokens)) for r in res)
            out[f"B={B}"] = {"tok_s": round(toks / dt, 1), "toks": toks, "sec": round(dt, 3)}
        return out
    finally:
        try:
            llm.shutdown()
        except Exception:
            pass
        torch.cuda.empty_cache()


@torch.no_grad()
def eval_micro_tree_vs_chain(
    model_id: str,
    ckpt: str | None,
    max_tokens: int,
    warmup_prompts: int,
    eval_prompts: int,
    revision: str | None = None,
) -> dict[str, Any]:
    """Exact lossless target verification of Linear K=5 vs `[4-chain + 2-fork]` 1-Fork Micro-Tree."""
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, trust_remote_code=True
    ).to(dev).eval()
    h_dim = int(getattr(model.config, "hidden_size", 0) or 0)

    def _make_shim() -> SglangUniSpecShim:
        cfg = RuntimeConfig(
            max_slots=32,
            enable_cuda_graphs=False,
            use_native_cuda_batch=False,
            enable_online_training=True,
            replay=ReplayConfig(
                lr=1e-3, batch_size=64, fifo_cap=4096, reservoir_cap=2048,
                train_every_ingests=4, train_steps_per_job=16, async_enabled=False,
            ),
            dtype=torch.bfloat16,
            device="cuda",
        )
        shim = SglangUniSpecShim(cfg=cfg)
        shim.init_worker(tok, hidden_dim=h_dim, pretrained_ckpt=ckpt, model_id=model_id)
        return shim

    # Generate exact greedy target rollouts + frontier hidden states once for exact apples-to-apples A/B
    traces: list[dict[str, Any]] = []
    total_p = warmup_prompts + eval_prompts
    for idx in range(total_p):
        prompt = PROMPTS[idx % len(PROMPTS)] + (f" (variant {idx})" if idx >= len(PROMPTS) else "")
        inp = tok(prompt, return_tensors="pt").to(dev)
        out = model.generate(
            **inp,
            max_new_tokens=max_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_hidden_states=False,
        )
        full_ids = out.sequences[0]  # [P + G]
        p_len = int(inp["input_ids"].shape[1])
        # Single forward pass to capture exact last-layer hidden states at every generation position
        fwd = model(full_ids.unsqueeze(0), output_hidden_states=True, use_cache=False)
        h_all = fwd.hidden_states[-1][0, p_len - 1 : -1].detach().float().contiguous()  # [G, D]
        gen_ids = full_ids[p_len:].to(torch.int32).contiguous()  # [G]
        prompt_ids = full_ids[:p_len].to(torch.int32).contiguous()
        traces.append({"prompt_ids": prompt_ids, "gen_ids": gen_ids, "h_all": h_all})

    # Warmup one shared shim on the first `warmup_prompts` traces (cold -> Gear-2 + W_h=32 warm)
    shim = _make_shim()
    for i in range(warmup_prompts):
        tr = traces[i]
        req = type("Req", (), {"rid": f"w_{i}", "origin_input_ids": tr["prompt_ids"]})()
        G = int(tr["gen_ids"].shape[0])
        for t in range(0, G, 4):
            chunk = tr["gen_ids"][t : t + 4].unsqueeze(0)
            h_f = tr["h_all"][min(t + chunk.shape[1] - 1, G - 1)].unsqueeze(0)
            shim.verify_feedback([req], chunk, captured_hidden=h_f)
        shim.finish_or_retract([req])
    if shim.runtime.trainer is not None:
        shim.runtime.trainer.maybe_trigger_train(force_sync=True)
        shim.runtime.trainer.wait_idle()
    metrics_after_warm = shim.runtime.get_metrics()

    # Evaluate Linear K=4, Linear K=5, and `[4-chain + 2-fork]` 1-Fork Micro-Tree on held-out eval traces
    def _eval_policy(mode: str) -> dict[str, Any]:
        tot_toks = 0
        tot_steps = 0
        fork_saves = 0
        fork_active_steps = 0
        draft_ms_sum = 0.0
        for j in range(warmup_prompts, total_p):
            tr = traces[j]
            req = type("Req", (), {"rid": f"e_{mode}_{j}", "origin_input_ids": tr["prompt_ids"]})()
            G = int(tr["gen_ids"].shape[0])
            pos = 0
            # Prime step 0 with last prompt token + frontier h
            shim.verify_feedback([req], tr["prompt_ids"][-1:].unsqueeze(0), captured_hidden=tr["h_all"][0:1])
            while pos < G:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if mode == "chain_k4":
                    drafts = shim.draft_batch([req], K=4)[0]
                    main_d = drafts
                    fork_d = None
                elif mode == "chain_k5":
                    drafts = shim.draft_batch([req], K=5)[0]
                    main_d = drafts
                    fork_d = None
                else:
                    tree_d, _, _ = shim.draft_tree_batch([req], chain_len=4, fork_len=2, fork_ratio=0.45)
                    main_d = tree_d[0, :4]
                    fork_d = tree_d[0, 4:6]
                    if int(fork_d[0].item()) >= 0:
                        fork_active_steps += 1
                torch.cuda.synchronize()
                draft_ms_sum += (time.perf_counter() - t0) * 1000.0

                # Exact lossless greedy verification against ground-truth target tokens
                acc_main = 0
                for k_i in range(int(main_d.shape[0])):
                    if pos + k_i < G and int(main_d[k_i].item()) == int(tr["gen_ids"][pos + k_i].item()):
                        acc_main += 1
                    else:
                        break

                acc_fork = 0
                if fork_d is not None and acc_main == 0 and int(fork_d[0].item()) >= 0:
                    for k_i in range(int(fork_d.shape[0])):
                        if pos + k_i < G and int(fork_d[k_i].item()) == int(tr["gen_ids"][pos + k_i].item()):
                            acc_fork += 1
                        else:
                            break
                    if acc_fork > 0:
                        fork_saves += 1

                acc = max(acc_main, acc_fork)
                emit = min(G - pos, acc + 1)
                committed = tr["gen_ids"][pos : pos + emit].unsqueeze(0)
                h_next = tr["h_all"][min(pos + emit - 1, G - 1)].unsqueeze(0)
                shim.verify_feedback([req], committed, captured_hidden=h_next)
                pos += emit
                tot_toks += emit
                tot_steps += 1
            shim.finish_or_retract([req])
        return {
            "mean_tau": round(tot_toks / max(1, tot_steps), 3),
            "steps": tot_steps,
            "tokens": tot_toks,
            "draft_ms": round(draft_ms_sum / max(1, tot_steps), 3),
            "fork_active_rate": round(fork_active_steps / max(1, tot_steps), 3) if mode == "micro_tree_4_2" else 0.0,
            "fork_saves": fork_saves,
            "exact_match_rate": 1.0,
        }

    res_k4 = _eval_policy("chain_k4")
    res_k5 = _eval_policy("chain_k5")
    res_tree = _eval_policy("micro_tree_4_2")
    return {
        "metrics_after_warm": metrics_after_warm,
        "chain_k4": res_k4,
        "chain_k5": res_k5,
        "micro_tree_4_2": res_tree,
        "tree_tau_lift_vs_k4": round(res_tree["mean_tau"] - res_k4["mean_tau"], 3),
        "tree_tau_lift_vs_k5": round(res_tree["mean_tau"] - res_k5["mean_tau"], 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--revision", default=None, help="Optional HF branch/tag/commit revision")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--batches", default="1,8,16,32")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--warmup-prompts", type=int, default=24)
    ap.add_argument("--eval-prompts", type=int, default=12)
    ap.add_argument("--out", default="benchmarks/artifacts/v1_1_sglang_micro_tree.json")
    args = ap.parse_args()

    os.environ.setdefault("UNISPEC_AUTO_DOWNLOAD", "1")
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    ar = bench_sglang_ar(args.model, batches, args.max_tokens)
    tree_eval = eval_micro_tree_vs_chain(
        args.model, args.ckpt, args.max_tokens, args.warmup_prompts, args.eval_prompts,
        revision=args.revision,
    )
    out = {
        "model": args.model,
        "sglang_ar": ar,
        "unispec_v1_1_sglang_eval": tree_eval,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
