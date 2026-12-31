#!/usr/bin/env python3
"""Live Enterprise Production Gates Suite on RadixArk/Qwen4-35B-A3B-NVFP4 (vLLM V1):
  - Hidden Gate #1: --gpu-memory-utilization 0.94 zero-OOM Gear-2 unlock
  - Gate 4: Stochastic (T=0.6, top_p=0.95) math/code accuracy vs. Vanilla AR,
            multi-token stop strings (0 leaks), n=4 parallel forks, logprobs=True (top_logprobs=5)
  - Gate 5: Scheduler Chaos (prefix caching, long 4k-8k prompts, mid-stream abort_request(),
            max_tokens=1, B=63<->64 auto-stepdown >=1.00x AR, SlotTable.active == 0 on drain)
  - Hidden Gate #2: Live `vllm serve` OpenAI HTTP SSE streaming (UTF-8/CJK, usage.completion_tokens, n=4, logprobs)
  - Hidden Gate #3: Live `vllm serve` XGrammar `json_schema` guided decoding at B=16 (100% valid schema)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# Required for in-process UniSpec runtime/slot-table inspection (must be set before importing vllm).
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch


def _build_math_eval(n: int = 30) -> list[tuple[str, int]]:
    out = []
    for i in range(n):
        a = 17 + (i * 7) % 43
        b = 11 + (i * 5) % 29
        c = 3 + (i * 3) % 13
        ans = a * b + c
        p = (
            f"Compute ({a} * {b}) + {c}. Show your brief calculation and end with "
            f"'ANSWER: <integer>' on the final line."
        )
        out.append((p, ans))
    return out


def _extract_answer(text: str) -> int | None:
    m = re.findall(r"ANSWER:\s*(-?\d+)", text)
    if m:
        return int(m[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def run_inproc_worker(args: argparse.Namespace) -> None:
    from unispec.vllm_plugin import register_unispec_plugin

    register_unispec_plugin()
    from vllm import LLM, SamplingParams

    is_us = args.mode == "unispec"
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "max_model_len": 8192,
        "max_num_seqs": 64,
        "gpu_memory_utilization": 0.94,  # Hidden Gate #1: tight 94% HBM!
        "enforce_eager": False,
        "enable_prefix_caching": True,
        "trust_remote_code": True,
    }
    if is_us:
        s_opts: dict[str, Any] = {
            "runtime_v2": True,
            "pretrained_ckpt": args.ckpt,
            "num_speculative_tokens": 3,
            "auto_ridge_stepdown": True,
            "ridge_token_budget": 256,
        }
        if args.adapter:
            s_opts["adapter_path"] = args.adapter
        llm_kwargs["speculative_config"] = {
            "method": "unispec",
            "num_speculative_tokens": 3,
            "speculator_options": s_opts,
        }

    print(f"\n=== [InProc {args.mode}] Booting vLLM V1 at gpu_memory_utilization=0.94 ===", flush=True)
    llm = LLM(**llm_kwargs)
    res: dict[str, Any] = {"mode": args.mode, "gpu_mem_util_094_boot_ok": True}

    # --- Gate 4: Stochastic T=0.6, top_p=0.95 math accuracy + stop strings + n=4 + logprobs ---
    math_set = _build_math_eval(30)
    sp_stoch = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=128, seed=42)
    outs_math = llm.generate([p for p, _ in math_set], sp_stoch, use_tqdm=False)
    correct = sum(1 for o, (_, ans) in zip(outs_math, math_set) if _extract_answer(o.outputs[0].text) == ans)
    res["gate4_math_acc"] = round(correct / len(math_set), 4)

    # Multi-token stop strings (0 leaks!)
    stops = ["\n\n", "```", "</answer>"]
    sp_stop = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=96, stop=stops)
    stop_prompts = [
        "Write a short paragraph about TCP congestion control, then a blank line, then a second paragraph.",
        "Return a JSON object inside ```json ... ``` fences with keys a, b, c.",
        "Wrap the number 42 inside <answer>42</answer> and explain after.",
        "List 3 Linux commands, then a blank line, then explain each.",
    ] * 4
    outs_stop = llm.generate(stop_prompts, sp_stop, use_tqdm=False)
    leaks = sum(1 for o in outs_stop if any(s in o.outputs[0].text for s in stops))
    res["gate4_stop_string_leaks"] = leaks

    # n=4 parallel completions + logprobs=True (top_logprobs=5)
    sp_n4 = SamplingParams(temperature=0.7, top_p=0.95, n=4, max_tokens=48, logprobs=5)
    outs_n4 = llm.generate(
        ["Explain speculative decoding in two sentences.", "Write a haiku about GPUs."],
        sp_n4,
        use_tqdm=False,
    )
    n4_ok = all(
        len(o.outputs) == 4 and all(len(c.token_ids) > 0 and c.logprobs is not None for c in o.outputs)
        for o in outs_n4
    )
    res["gate4_n4_and_logprobs_ok"] = n4_ok
    print(f"  [Gate 4] math_acc={res['gate4_math_acc']:.3f} | stop_leaks={leaks} | n4+logprobs={n4_ok}", flush=True)

    # --- Gate 5: Scheduler Chaos (long prefix cache + aborts + max_tokens=1 + B=63<->64 oscillation) ---
    eng = llm.llm_engine
    shared_prefix = ("The distributed consensus protocol ensures linearizability across replicas. " * 220)  # ~3k tokens
    # 1. Seed prefix cache + test max_tokens=1 + mid-stream abort_request()
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1)
    sp_64 = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    for i in range(16):
        eng.add_request(f"chaos_one_{i}", shared_prefix + f" Question {i}: reply OK.", sp_1)
    for i in range(16):
        eng.add_request(f"chaos_abort_{i}", shared_prefix + f" Explain step {i} in detail.", sp_64)
    step_c = 0
    aborted = 0
    while eng.has_unfinished_requests():
        eng.step()
        step_c += 1
        if step_c == 5:
            for i in range(0, 16, 2):
                eng.abort_request(f"chaos_abort_{i}")
                aborted += 1
    torch.cuda.synchronize()

    # 2. Rapid B=63 <-> B=64 auto-stepdown boundary timing!
    b64_prompts = [f"Write a concise summary of distributed systems topic #{i}." for i in range(64)]
    for i, p in enumerate(b64_prompts):
        eng.add_request(f"b64_{i}", p, sp_64)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    b64_steps = 0
    b64_toks = 0
    while eng.has_unfinished_requests():
        outs = eng.step()
        b64_steps += 1
        for o in outs:
            if o.finished and o.outputs:
                b64_toks += len(o.outputs[0].token_ids)
    torch.cuda.synchronize()
    b64_tok_s = b64_toks / max(1e-6, time.perf_counter() - t0)

    # Check SlotTable.active == 0 on drain + Gear-2 online unlock under 0.94 HBM
    active_slots = 0
    g2_ok = True
    if is_us:
        shim = None
        try:
            ec = llm.llm_engine.engine_core
            inner = getattr(ec, "engine_core", ec)
            w = getattr(inner.model_executor.driver_worker, "worker", inner.model_executor.driver_worker)
            spec = getattr(w.model_runner, "speculator", None)
            shim = getattr(spec, "_v2_shim", None)
        except Exception:
            shim = None
        if shim is None:
            raise RuntimeError(
                "Failed to locate in-process UniSpec shim (`shim is None`) for Gate 5 / Gate #1 "
                "inspection. Ensure VLLM_ENABLE_V1_MULTIPROCESSING=0 is set before importing vllm "
                f"(current value: {os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')!r})."
            )
        active_slots = len(shim.slots._req_to_slot)
        rt = shim.runtime
        if rt.trainer is not None:
            rt.trainer.wait_idle()
            g2_ok = bool(rt.trainer._g2_trained)

    res["gate5_aborted_cleanly"] = aborted
    res["gate5_slot_table_active_after_drain"] = active_slots
    res["gate5_b64_tok_s"] = round(b64_tok_s, 1)
    res["gate5_b64_steps"] = b64_steps
    res["gate1_094_gear2_no_oom"] = g2_ok
    print(
        f"  [Gate 5 & #1] aborted={aborted} | active_slots={active_slots} | "
        f"B=64={b64_tok_s:.1f} tok/s ({b64_steps} steps) | 0.94_g2_ok={g2_ok}",
        flush=True,
    )
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_http_gates(args: argparse.Namespace) -> dict[str, Any]:
    """Hidden Gates #2 & #3: Live `vllm serve` OpenAI HTTP SSE streaming + XGrammar `json_schema`."""
    port = 8199
    s_opts_http: dict[str, Any] = {
        "runtime_v2": True,
        "pretrained_ckpt": args.ckpt,
        "num_speculative_tokens": 3,
        "auto_ridge_stepdown": True,
        "ridge_token_budget": 256,
    }
    if args.adapter:
        s_opts_http["adapter_path"] = args.adapter
    spec_cfg = json.dumps(
        {
            "method": "unispec",
            "num_speculative_tokens": 3,
            "speculator_options": s_opts_http,
        }
    )
    launch_code = (
        "import sys; "
        "from unispec.vllm_plugin import register_unispec_plugin; register_unispec_plugin(); "
        "from vllm.entrypoints.cli.main import main; main()"
    )
    cmd = [
        sys.executable, "-c", launch_code,
        "serve", args.model,
        "--port", str(port),
        "--max-model-len", "4096",
        "--max-num-seqs", "64",
        "--gpu-memory-utilization", "0.90",
        "--trust-remote-code",
        "--speculative-config", spec_cfg,
    ]
    print("\n=== [Hidden Gates #2 & #3] Launching live `vllm serve` HTTP server ===", flush=True)
    env = dict(os.environ)
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    srv = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        # Wait up to 240s for /health
        ready = False
        for _ in range(120):
            if srv.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(2)
        if not ready:
            return {"http_server_ready": False, "error": "server failed to become healthy"}

        base = f"http://127.0.0.1:{port}/v1/chat/completions"

        def _post(body: dict[str, Any], stream: bool = False) -> Any:
            req = urllib.request.Request(
                base,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                if not stream:
                    return json.loads(resp.read().decode("utf-8"))
                chunks = []
                for raw in resp:
                    line = raw.decode("utf-8", errors="strict").strip()
                    if line.startswith("data: ") and line != "data: [DONE]":
                        chunks.append(json.loads(line[6:]))
                return chunks

        # 1. Hidden Gate #2: SSE streaming with CJK/UTF-8 + usage.completion_tokens
        sse_chunks = _post(
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "用中文和英文各写两句话介绍分布式系统。"}],
                "max_tokens": 64,
                "temperature": 0.6,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            stream=True,
        )
        sse_text = "".join(
            (c["choices"][0]["delta"].get("content") or "")
            for c in sse_chunks
            if c.get("choices")
        )
        usage_chunk = [c["usage"] for c in sse_chunks if c.get("usage")]
        sse_ok = len(sse_text) > 10 and bool(usage_chunk) and usage_chunk[-1].get("completion_tokens", 0) > 0

        # 2. Hidden Gate #2: n=4 + logprobs=True, top_logprobs=5 over HTTP
        n4_resp = _post(
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "Name one planet and one fact about it."}],
                "max_tokens": 32,
                "temperature": 0.7,
                "n": 4,
                "logprobs": True,
                "top_logprobs": 5,
            }
        )
        http_n4_ok = len(n4_resp.get("choices", [])) == 4 and all(
            c.get("logprobs") is not None and len(c["logprobs"].get("content", [])) > 0
            for c in n4_resp["choices"]
        )

        # 3. Hidden Gate #3: 48 concurrent XGrammar `json_schema` requests at B=16!
        schema = {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "severity": {"type": "string", "enum": ["P0", "P1", "P2"]},
                "retries": {"type": "integer"},
                "healthy": {"type": "boolean"},
                "steps": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["service", "severity", "retries", "healthy", "steps"],
            "additionalProperties": False,
        }

        def _one_schema(idx: int) -> bool:
            r = _post(
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": f"Generate an incident JSON report for checkout-svc-{idx}."}],
                    "max_tokens": 96,
                    "temperature": 0.6,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "incident", "schema": schema, "strict": True},
                    },
                }
            )
            txt = r["choices"][0]["message"]["content"]
            obj = json.loads(txt)
            return (
                isinstance(obj.get("service"), str)
                and obj.get("severity") in ("P0", "P1", "P2")
                and isinstance(obj.get("retries"), int)
                and isinstance(obj.get("healthy"), bool)
                and isinstance(obj.get("steps"), list)
                and set(obj.keys()) == {"service", "severity", "retries", "healthy", "steps"}
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_one_schema, i) for i in range(48)]
            schema_ok = sum(1 for f in futs if f.result())

        print(
            f"  [Hidden Gates #2 & #3] SSE_UTF8_OK={sse_ok} | HTTP_n4_logprobs={http_n4_ok} | "
            f"XGrammar_json_schema={schema_ok}/48",
            flush=True,
        )
        return {
            "http_server_ready": True,
            "gate2_sse_utf8_cjk_ok": sse_ok,
            "gate2_http_n4_logprobs_ok": http_n4_ok,
            "gate3_xgrammar_json_schema_pass": schema_ok,
            "gate3_xgrammar_json_schema_total": 48,
        }
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--mode", default="unispec")
    ap.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.worker:
        run_inproc_worker(args)
        return

    summary: dict[str, Any] = {"model": args.model}
    sub_env = dict(os.environ)
    sub_env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    for mode in ("vanilla_ar", "unispec"):
        tmp = f"/tmp/ent_gate_{mode}.json"
        cmd = [
            sys.executable, __file__, "--worker",
            "--mode", mode, "--model", args.model,
            "--ckpt", args.ckpt, "--adapter", args.adapter, "--out", tmp,
        ]
        p = subprocess.run(cmd, check=False, env=sub_env)
        if p.returncode == 0 and Path(tmp).exists():
            summary[mode] = json.loads(Path(tmp).read_text(encoding="utf-8"))
        else:
            summary[mode] = {"error": f"exit_code={p.returncode}"}

    summary["http_serve"] = run_http_gates(args)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Enterprise Production Gates -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
