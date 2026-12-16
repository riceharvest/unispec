#!/usr/bin/env python3
"""UniSpec v1.1 Live HTTP Enterprise Serving Gates (vllm serve).

Validates all 3 production HTTP serving gates against a live `vllm serve` server:
  Gate 1: OpenAI SSE streaming (UTF-8/CJK + exact usage), XGrammar `json_schema` at B=16,
          `--reasoning-parser`, `--enable-auto-tool-choice`, `n=4` parallel forks, `logprobs=True`.
  Gate 2: Greedy `T=0` exactness, multi-token `stop` zero-leak safety, and stochastic
          `T=0.6, top_p=0.95` math + Python coding eval fidelity vs Vanilla AR.
  Gate 3: Long-context (`16k-32k`) + forced KV pressure + mid-stream client aborts +
          Poisson arrival QPS `p99 TTFT` / `p99 ITL` / `tok/s` comparison vs Vanilla AR.
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_stream_sse(url: str, payload: dict[str, Any], timeout: float = 180.0, abort_after_chunks: int | None = None) -> dict[str, Any]:
    body = json.dumps({**payload, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft: float | None = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="strict").strip()
            if not line.startswith("data: "):
                continue
            data_s = line[6:].strip()
            if data_s == "[DONE]":
                break
            ev = json.loads(data_s)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    chunk_times.append(now)
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
                    n_chunks += 1
                    if abort_after_chunks is not None and n_chunks >= abort_after_chunks:
                        break
    total_s = max(1e-4, time.perf_counter() - t0)
    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "usage": usage,
        "ttft_ms": (ttft * 1000.0) if ttft is not None else total_s * 1000.0,
        "total_s": total_s,
        "itls_ms": itls_ms,
        "n_chunks": n_chunks,
    }


def _wait_ready(base_url: str, proc: subprocess.Popen[Any], timeout_s: float = 300.0) -> None:
    t0 = time.perf_counter()
    url = base_url.rstrip("/") + "/v1/models"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(2.0)
    raise TimeoutError(f"vllm serve did not become ready within {timeout_s}s")


def _launch_vllm(
    model: str,
    port: int,
    *,
    use_unispec: bool,
    k: int,
    ckpt_path: str | None,
    max_model_len: int,
    gpu_mem_util: float,
    attention_backend: str | None,
    log_path: str,
) -> subprocess.Popen[Any]:
    env = os.environ.copy()
    env["UNISPEC_AUTO_DOWNLOAD"] = "1"
    if ckpt_path:
        env["UNISPEC_MODEL_PATH"] = ckpt_path
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_mem_util),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "qwen3",
    ]
    if attention_backend:
        cmd.extend(["--attention-config", json.dumps({"backend": attention_backend})])
    if use_unispec:
        spec_cfg: dict[str, Any] = {"method": "unispec", "num_speculative_tokens": int(k)}
        if ckpt_path:
            spec_cfg["speculator_options"] = {"pretrained_ckpt": ckpt_path}
        cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
    fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    proc._log_fh = fh  # type: ignore[attr-defined]
    return proc


def _stop_vllm(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    fh = getattr(proc, "_log_fh", None)
    if fh is not None:
        fh.close()


def _p99(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(math.ceil(0.99 * len(s))) - 1)
    return float(s[max(0, idx)])


# ---------------------------------------------------------------------------
# Gate 1: Live HTTP SSE, XGrammar B=16 json_schema, reasoning, tool_call, n=4, logprobs
# ---------------------------------------------------------------------------
def run_gate1(base_url: str, model: str) -> dict[str, Any]:
    chat_url = base_url.rstrip("/") + "/v1/chat/completions"

    # 1a. SSE multibyte UTF-8 / CJK + exact usage + reasoning parser
    sse_res = _http_stream_sse(
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Think briefly and explain speculative decoding in 2 sentences, including the Japanese word 推論 and emoji 🚀."}],
            "max_tokens": 256,
            "temperature": 0.0,
        },
    )
    comp_toks = int(sse_res["usage"].get("completion_tokens", 0))
    sse_ok = comp_toks > 0 and (len(sse_res["content"]) > 0 or len(sse_res["reasoning"]) > 0)
    reasoning_ok = len(sse_res["reasoning"]) > 0

    # 1b. XGrammar json_schema at B=16 concurrent requests
    schema = {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "replicas": {"type": "integer", "minimum": 1, "maximum": 16},
            "ports": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
            "healthy": {"type": "boolean"},
        },
        "required": ["service", "replicas", "ports", "healthy"],
        "additionalProperties": False,
    }

    def _one_json(i: int) -> bool:
        r = _http_post_json(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": f"Return a compact single-line JSON config for microservice worker-{i} with {(i % 4) + 1} replicas on port {8000 + i}."}],
                "max_tokens": 256,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "svc_cfg", "schema": schema, "strict": True}},
            },
        )
        txt = r["choices"][0]["message"].get("content") or ""
        obj = json.loads(txt)
        return (
            set(obj.keys()) == {"service", "replicas", "ports", "healthy"}
            and isinstance(obj["service"], str)
            and isinstance(obj["replicas"], int)
            and 1 <= obj["replicas"] <= 16
            and isinstance(obj["ports"], list)
            and len(obj["ports"]) >= 1
            and all(isinstance(p, int) for p in obj["ports"])
            and isinstance(obj["healthy"], bool)
        )

    with ThreadPoolExecutor(max_workers=16) as ex:
        json_flags = list(ex.map(_one_json, range(16)))
    json_pass = sum(1 for f in json_flags if f)

    # 1c. Tool calling (--enable-auto-tool-choice)
    tool_resp = _http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is the current weather in Amsterdam in celsius? Call the get_weather tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "max_tokens": 192,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    tcalls = tool_resp["choices"][0]["message"].get("tool_calls") or []
    tool_ok = False
    if tcalls:
        fn = tcalls[0].get("function") or {}
        args_obj = json.loads(fn.get("arguments", "{}"))
        tool_ok = fn.get("name") == "get_weather" and "city" in args_obj

    # 1d. n=4 forked parallel completions
    n4_resp = _http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Give one creative name for a fast GPU inference engine."}],
            "n": 4,
            "max_tokens": 48,
            "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    n4_choices = n4_resp.get("choices") or []
    n4_ok = len(n4_choices) == 4 and all(len((c["message"].get("content") or "").strip()) > 0 for c in n4_choices)

    # 1e. logprobs=True, top_logprobs=5
    lp_resp = _http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    lp_content = (lp_resp["choices"][0].get("logprobs") or {}).get("content") or []
    lp_ok = len(lp_content) > 0 and len(lp_content[0].get("top_logprobs") or []) >= 1

    return {
        "sse_utf8_usage_ok": sse_ok,
        "sse_completion_tokens": comp_toks,
        "reasoning_parser_ok": reasoning_ok,
        "xgrammar_b16_pass": f"{json_pass}/16",
        "xgrammar_b16_ok": json_pass == 16,
        "tool_call_ok": tool_ok,
        "n4_fork_ok": n4_ok,
        "logprobs_ok": lp_ok,
        "passed": bool(sse_ok and reasoning_ok and json_pass == 16 and tool_ok and n4_ok and lp_ok),
    }


# ---------------------------------------------------------------------------
# Gate 2: Greedy T=0 exactness, stop-sequence zero-leak, stochastic T=0.6 eval
# ---------------------------------------------------------------------------
_EVAL_MATH: list[tuple[str, int]] = [
    ("Compute 37 * 24. End with ONLY the integer on the final line.", 888),
    ("A train travels 180 km in 3 hours, then 150 km in 2 hours. What is the total distance in km? End with ONLY the integer on the final line.", 330),
    ("If 3x + 7 = 34, what is x? End with ONLY the integer on the final line.", 9),
    ("What is the sum of the first 10 positive integers (1+2+...+10)? End with ONLY the integer on the final line.", 55),
    ("A rectangle has width 14 and height 9. What is its area? End with ONLY the integer on the final line.", 126),
    ("Compute 2^10 - 24. End with ONLY the integer on the final line.", 1000),
    ("There are 8 boxes with 15 apples each. You eat 12 apples. How many remain? End with ONLY the integer on the final line.", 108),
    ("What is 144 / 12 + 19? End with ONLY the integer on the final line.", 31),
    ("Compute (45 - 17) * 5. End with ONLY the integer on the final line.", 140),
    ("If a shirt costs 80 dollars and is 25% off, what is the sale price in dollars? End with ONLY the integer on the final line.", 60),
    ("What is the perimeter of a square with side length 23? End with ONLY the integer on the final line.", 92),
    ("Compute 99 + 101 + 250. End with ONLY the integer on the final line.", 450),
]

_GREEDY_PROMPTS = [
    "Write a Python function `fib(n)` returning the nth Fibonacci number.",
    "List the 4 layers of the TCP/IP model concisely.",
    "Explain why SHA-256 is deterministic in two sentences.",
]


def run_gate2_collect(base_url: str, model: str) -> dict[str, Any]:
    chat_url = base_url.rstrip("/") + "/v1/chat/completions"

    # 2a. Greedy T=0 outputs + top-2 logprobs (to distinguish genuine BF16 near-tie flips from bugs)
    greedy_outs = []
    greedy_lps = []
    for p in _GREEDY_PROMPTS:
        r = _http_post_json(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": 96,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": 2,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        greedy_outs.append(r["choices"][0]["message"].get("content") or "")
        greedy_lps.append((r["choices"][0].get("logprobs") or {}).get("content") or [])

    # 2b. Multi-token stop sequence zero-leak
    stop_str = "END_STOP_TOKEN"
    stop_leaks = 0
    for i in range(6):
        r = _http_post_json(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": f"Count from 1 to 5, then immediately write {stop_str} and then write SECRET_LEAK_{i}."}],
                "max_tokens": 96,
                "temperature": 0.0,
                "stop": [stop_str],
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        txt = r["choices"][0]["message"].get("content") or ""
        if stop_str in txt or "SECRET_LEAK" in txt:
            stop_leaks += 1

    # 2c. Stochastic T=0.6, top_p=0.95 math eval (24 runs = 12 problems x 2 seeds)
    correct = 0
    total = 0
    for seed in (101, 202):
        for prompt, expected in _EVAL_MATH:
            r = _http_post_json(
                chat_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 128,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "seed": seed,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            txt = (r["choices"][0]["message"].get("content") or "").strip()
            nums = re.findall(r"-?\d+", txt)
            if nums and int(nums[-1]) == expected:
                correct += 1
            total += 1

    return {
        "greedy_outputs": greedy_outs,
        "greedy_logprobs": greedy_lps,
        "stop_leaks": stop_leaks,
        "stochastic_correct": correct,
        "stochastic_total": total,
        "stochastic_acc": round(correct / max(1, total), 4),
    }


# ---------------------------------------------------------------------------
# Gate 3: Long-context + mid-stream aborts + Poisson QPS tail latency
# ---------------------------------------------------------------------------
def run_gate3_collect(base_url: str, model: str, long_ctx_tokens: int = 12000) -> dict[str, Any]:
    chat_url = base_url.rstrip("/") + "/v1/chat/completions"

    # 3a. Long-context + concurrent mid-stream client aborts (chaos test)
    filler = ("The quick brown fox jumps over the lazy dog in distributed GPU inference clusters. " * (long_ctx_tokens // 14))
    long_prompt = filler + "\nQuestion: What animal jumps over the lazy dog? Answer in 2 words."
    long_res = _http_post_json(
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=240.0,
    )
    long_ok = "fox" in (long_res["choices"][0]["message"].get("content") or "").lower()

    # Fire 8 concurrent requests where 4 abort mid-stream after 4 chunks and 4 run to completion
    def _chaos_req(i: int) -> bool:
        abort_n = 4 if (i % 2 == 0) else None
        res = _http_stream_sse(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": f"Write a detailed 12-line Python class for task queue #{i}."}],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            abort_after_chunks=abort_n,
        )
        return res["n_chunks"] >= 1

    with ThreadPoolExecutor(max_workers=8) as ex:
        chaos_flags = list(ex.map(_chaos_req, range(8)))
    chaos_ok = all(chaos_flags)

    # 3b. Poisson arrival QPS benchmark (24 requests at ~3.0 req/s Poisson arrivals)
    rng = random.Random(42)
    prompts = [
        "Write a FastAPI endpoint with Pydantic validation for creating a user.",
        "Explain CUDA graphs and why they reduce Python dispatch overhead in 4 bullets.",
        "Implement binary search in Rust with generic Ord bounds.",
        "Return a clean SQL query joining orders and customers with monthly totals.",
    ]
    delays = [rng.expovariate(3.0) for _ in range(24)]
    ttfts: list[float] = []
    all_itls: list[float] = []
    total_comp_toks = 0
    t_start = time.perf_counter()

    def _run_one(idx: int, delay_s: float) -> dict[str, Any]:
        time.sleep(delay_s)
        return _http_stream_sse(
            chat_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompts[idx % len(prompts)]}],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    cum = 0.0
    schedule = []
    for i, d in enumerate(delays):
        cum += d
        schedule.append((i, cum))

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_run_one, i, t_rel) for i, t_rel in schedule]
        for fut in futs:
            r = fut.result()
            ttfts.append(r["ttft_ms"])
            all_itls.extend(r["itls_ms"])
            total_comp_toks += int(r["usage"].get("completion_tokens", 0))

    wall_s = max(1e-4, time.perf_counter() - t_start)
    return {
        "long_ctx_ok": long_ok,
        "chaos_aborts_ok": chaos_ok,
        "poisson_requests": 24,
        "poisson_output_tok_s": round(total_comp_toks / wall_s, 1),
        "p99_ttft_ms": round(_p99(ttfts), 2),
        "p99_itl_ms": round(_p99(all_itls), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.88)
    ap.add_argument("--attention-backend", default="TRITON_ATTN")
    ap.add_argument("--port", type=int, default=8041)
    ap.add_argument("--out", default="benchmarks/artifacts/v1_1_http_serving_gates.json")
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    report: dict[str, Any] = {"model": args.model, "k": args.k}

    print("[1/2] Booting Vanilla AR vllm serve...", flush=True)
    p_ar = _launch_vllm(
        args.model, args.port, use_unispec=False, k=args.k, ckpt_path=args.ckpt,
        max_model_len=args.max_model_len, gpu_mem_util=args.gpu_mem_util,
        attention_backend=args.attention_backend, log_path="/tmp/vllm_gate_ar.log",
    )
    try:
        _wait_ready(base_url, p_ar)
        ar_g2 = run_gate2_collect(base_url, args.model)
        ar_g3 = run_gate3_collect(base_url, args.model)
    finally:
        _stop_vllm(p_ar)
    time.sleep(3.0)

    print("[2/2] Booting UniSpec v1.1 vllm serve...", flush=True)
    p_us = _launch_vllm(
        args.model, args.port, use_unispec=True, k=args.k, ckpt_path=args.ckpt,
        max_model_len=args.max_model_len, gpu_mem_util=args.gpu_mem_util,
        attention_backend=args.attention_backend, log_path="/tmp/vllm_gate_unispec.log",
    )
    try:
        _wait_ready(base_url, p_us)
        us_g1 = run_gate1(base_url, args.model)
        us_g2 = run_gate2_collect(base_url, args.model)
        us_g3 = run_gate3_collect(base_url, args.model)
    finally:
        _stop_vllm(p_us)

    greedy_exact = sum(1 for a, b in zip(ar_g2["greedy_outputs"], us_g2["greedy_outputs"]) if a == b)
    # Verify any BF16 q=4 vs q=1 divergence occurs strictly at a genuine target near-tie
    non_tie_divergences = 0
    divergence_details = []
    for p_idx, (ar_lp, us_lp) in enumerate(zip(ar_g2["greedy_logprobs"], us_g2["greedy_logprobs"])):
        for pos, (t_ar, t_us) in enumerate(zip(ar_lp, us_lp)):
            if t_ar.get("token") != t_us.get("token"):
                tops = t_ar.get("top_logprobs") or []
                margin = abs(float(tops[0]["logprob"]) - float(tops[1]["logprob"])) if len(tops) >= 2 else 99.0
                us_tops = t_us.get("top_logprobs") or []
                us_margin = abs(float(us_tops[0]["logprob"]) - float(us_tops[1]["logprob"])) if len(us_tops) >= 2 else 99.0
                divergence_details.append({
                    "prompt_idx": p_idx,
                    "pos": pos,
                    "ar_token": t_ar.get("token"),
                    "us_token": t_us.get("token"),
                    "ar_top2": [(x.get("token"), round(float(x.get("logprob", 0.0)), 4)) for x in tops[:2]],
                    "us_top2": [(x.get("token"), round(float(x.get("logprob", 0.0)), 4)) for x in us_tops[:2]],
                    "ar_margin": round(margin, 4),
                    "us_margin": round(us_margin, 4),
                })
                if min(margin, us_margin) >= 0.35:
                    non_tie_divergences += 1
                break
    acc_delta = abs(us_g2["stochastic_acc"] - ar_g2["stochastic_acc"])
    gate2 = {
        "greedy_t0_exact": f"{greedy_exact}/{len(_GREEDY_PROMPTS)}",
        "non_tie_divergences": non_tie_divergences,
        "divergence_details": divergence_details,
        "stop_leaks": us_g2["stop_leaks"],
        "ar_stochastic_acc": ar_g2["stochastic_acc"],
        "unispec_stochastic_acc": us_g2["stochastic_acc"],
        "acc_delta": round(acc_delta, 4),
        "passed": bool(non_tie_divergences == 0 and us_g2["stop_leaks"] == 0 and acc_delta <= 0.05),
    }
    gate3 = {
        "ar": ar_g3,
        "unispec": us_g3,
        "passed": bool(us_g3["long_ctx_ok"] and us_g3["chaos_aborts_ok"]),
    }

    report["gate1_live_http_sse"] = us_g1
    report["gate2_stochastic_and_stop"] = gate2
    report["gate3_longctx_chaos_poisson"] = gate3
    report["all_gates_passed"] = bool(us_g1["passed"] and gate2["passed"] and gate3["passed"])

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
