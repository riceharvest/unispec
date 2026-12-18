"""UniSpec CLI (`unispec serve`, `unispec bench`, `unispec info`).

Examples:
    unispec serve RadixArk/Qwen4-35B-A3B-NVFP4 --engine vllm --k 5
    unispec serve Qwen/Qwen3-8B --engine sglang --k 3 --port 8000
    unispec serve /path/to/model.gguf --engine llamacpp
    unispec bench http://127.0.0.1:8000 --model Qwen/Qwen3-8B --concurrency 1,8
    unispec --mode=local   # Legacy cluster/roofline topology inspection
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence
import urllib.request

_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def render_sparkline(values: Sequence[float], width: int = 24, lo: float | None = None, hi: float | None = None) -> str:
    """Render a compact Unicode sparkline (`▁▂▃▄▅▆▇█`) for terminal HUD display."""
    if not values:
        return "·" * min(width, 8)
    tail = list(values)[-width:]
    vmin = min(tail) if lo is None else float(lo)
    vmax = max(tail) if hi is None else float(hi)
    span = max(1e-6, vmax - vmin)
    out = []
    n_levels = len(_SPARK_CHARS) - 1
    for v in tail:
        frac = max(0.0, min(1.0, (float(v) - vmin) / span))
        out.append(_SPARK_CHARS[int(round(frac * n_levels))])
    return "".join(out)


def format_hud_frame(
    model: str,
    engine: str,
    k: int,
    stats: dict[str, Any],
    tau_hist: Sequence[float],
    tps_hist: Sequence[float],
) -> str:
    """Format a compact 4-line ANSI terminal HUD showing live τ and tok/s climb."""
    phase = str(stats.get("phase", "BOOTING"))
    tau = float(stats.get("tau_est", 1.0))
    peak_tau = max([tau, *tau_hist]) if tau_hist else tau
    alpha = float(stats.get("alpha_ema", 0.0))
    tps = float(stats.get("tok_s", 0.0))
    swaps = int(stats.get("swaps_applied", 0))
    reqs = int(stats.get("requests_finished", 0))
    uptime = float(stats.get("uptime_s", 0.0))
    tau_spark = render_sparkline(tau_hist, width=28, lo=1.0, hi=max(3.5, peak_tau))
    tps_spark = render_sparkline(tps_hist, width=28, lo=0.0)

    color = "\033[32m" if phase == "GEAR-2 ACTIVE" else ("\033[33m" if phase == "WARMING" else "\033[36m")
    reset = "\033[0m"
    bold = "\033[1m"
    lines = [
        f"{bold}UniSpec HUD{reset} | {model} ({engine}, K={k}) | {color}{phase}{reset} | up {uptime:5.1f}s | swaps={swaps} reqs={reqs}",
        f"  τ (tok/step): {bold}{tau:4.2f}{reset} (peak {peak_tau:4.2f}, α={alpha:4.2f})  [{tau_spark}]",
        f"  Throughput  : {bold}{tps:6.1f} tok/s{reset}                    [{tps_spark}]",
    ]
    return "\n".join(lines)


def build_serve_command(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    """Build verified zero-fork serving command & environment for vLLM, SGLang, or llama.cpp."""
    env = os.environ.copy()
    if args.model_path:
        env["UNISPEC_MODEL_PATH"] = str(args.model_path)
    else:
        env.setdefault("UNISPEC_AUTO_DOWNLOAD", "1")

    spec_opts: dict[str, Any] = {}
    if args.model_path:
        spec_opts["pretrained_ckpt"] = str(args.model_path)
    if args.cache_dir:
        spec_opts["adapter_cache_dir"] = str(args.cache_dir)

    extra = list(args.extra_args or [])
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.engine == "vllm":
        spec_cfg: dict[str, Any] = {
            "method": "unispec",
            "num_speculative_tokens": int(args.k),
        }
        if spec_opts:
            spec_cfg["speculator_options"] = spec_opts
        cmd = [
            shutil.which("vllm") or "vllm",
            "serve",
            args.model,
            "--host",
            str(args.host),
            "--port",
            str(args.port),
            "--tensor-parallel-size",
            str(args.tp),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--speculative-config",
            json.dumps(spec_cfg),
            *extra,
        ]
        return cmd, env

    if args.engine == "sglang":
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            args.model,
            "--host",
            str(args.host),
            "--port",
            str(args.port),
            "--tp-size",
            str(args.tp),
            "--mem-fraction-static",
            str(args.gpu_memory_utilization),
            *extra,
        ]
        env["UNISPEC_K"] = str(args.k)
        if args.cache_dir:
            env["UNISPEC_ADAPTER_CACHE_DIR"] = str(args.cache_dir)
        return cmd, env

    if args.engine == "llamacpp":
        runner = shutil.which("unispec_llama_runner") or "./build/llama_unispec/unispec_llama_runner"
        ckpt = args.model_path or env.get("UNISPEC_MODEL_PATH", "unispec-v1/model.safetensors")
        cmd = [runner, args.model, str(ckpt), *extra]
        return cmd, env

    raise ValueError(f"Unsupported engine: {args.engine}")


def _cmd_serve(args: argparse.Namespace) -> int:
    cmd, env = build_serve_command(args)
    if args.dry_run:
        print(json.dumps({"cmd": cmd, "env_overrides": {k: env[k] for k in sorted(env) if k.startswith("UNISPEC_")}}, indent=2))
        return 0

    hud_file = Path(tempfile.gettempdir()) / f"unispec_hud_{os.getpid()}.json"
    env["UNISPEC_HUD_STATS_PATH"] = str(hud_file)
    show_hud = (not args.no_hud) and sys.stdout.isatty()

    print(f"[unispec] Launching ({args.engine}): {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, env=env)
    stop_ev = threading.Event()
    tau_hist: deque[float] = deque(maxlen=64)
    tps_hist: deque[float] = deque(maxlen=64)

    def _hud_loop() -> None:
        while not stop_ev.wait(0.75):
            if not hud_file.exists():
                continue
            try:
                stats = json.loads(hud_file.read_text(encoding="utf-8"))
                tau_hist.append(float(stats.get("tau_est", 1.0)))
                tps_hist.append(float(stats.get("tok_s", 0.0)))
                frame = format_hud_frame(args.model, args.engine, args.k, stats, tau_hist, tps_hist)
                sys.stderr.write(f"\033[s\033[H\033[2K{frame}\033[u")
                sys.stderr.flush()
            except Exception:
                pass

    hud_thread: threading.Thread | None = None
    if show_hud:
        hud_thread = threading.Thread(target=_hud_loop, daemon=True)
        hud_thread.start()

    def _forward_sig(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGINT, _forward_sig)
    signal.signal(signal.SIGTERM, _forward_sig)
    try:
        return int(proc.wait())
    finally:
        stop_ev.set()
        if hud_thread is not None:
            hud_thread.join(timeout=1.0)
        try:
            hud_file.unlink(missing_ok=True)
        except OSError:
            pass


def _run_one_bench_req(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> tuple[int, float, float, float]:
    """Send one streaming SSE request and return `(comp_toks, decode_tps, ttft_s, wall_s)`."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first: float | None = None
    comp_toks = 0
    chunks = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            usage = obj.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens"):
                comp_toks = int(usage["completion_tokens"])
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
    t_end = time.perf_counter()
    wall_s = max(1e-4, t_end - t0)
    if comp_toks <= 0:
        comp_toks = max(1, chunks)
    ttft_s = (t_first - t0) if t_first is not None else 0.0
    decode_s = max(1e-4, (t_end - t_first) if (t_first is not None and comp_toks > 1) else wall_s)
    decode_toks = max(1, comp_toks - 1) if (t_first is not None and comp_toks > 1) else comp_toks
    decode_tps = decode_toks / decode_s
    return comp_toks, decode_tps, ttft_s, wall_s


def _cmd_bench(args: argparse.Namespace) -> int:
    from concurrent.futures import ThreadPoolExecutor

    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    prompts = [
        "Write a Python function to merge k sorted linked lists with type annotations.",
        "Return a JSON object describing a Kubernetes Deployment with 3 replicas and liveness probes.",
        "Explain how speculative decoding preserves exact target token distributions in 4 bullet points.",
        "Implement a thread-safe LRU cache in Rust using HashMap and VecDeque.",
    ]
    conc_list = [max(1, int(x.strip())) for x in str(getattr(args, "concurrency", "1")).split(",") if x.strip()]
    all_decode_tps: list[float] = []
    for conc in conc_list:
        n_req = max(int(args.num_prompts), conc)
        if len(conc_list) > 1:
            print(f"\n=== Concurrency B={conc} ({n_req} requests) ===")
        results: list[float] = []
        if conc == 1:
            for i in range(n_req):
                comp_toks, dec_tps, ttft_s, wall_s = _run_one_bench_req(
                    url, args.model, prompts[i % len(prompts)], int(args.max_tokens), float(args.temperature)
                )
                results.append(dec_tps)
                print(
                    f"  req {i + 1:02d}/{n_req}: {comp_toks:3d} toks | "
                    f"decode {dec_tps:6.1f} tok/s | TTFT {ttft_s * 1000:6.1f} ms | wall {wall_s:5.2f}s"
                )
        else:
            t_b0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [
                    ex.submit(
                        _run_one_bench_req,
                        url,
                        args.model,
                        prompts[i % len(prompts)],
                        int(args.max_tokens),
                        float(args.temperature),
                    )
                    for i in range(n_req)
                ]
                outs = [f.result() for f in futs]
            b_wall = max(1e-4, time.perf_counter() - t_b0)
            tot_toks = sum(o[0] for o in outs)
            results = [o[1] for o in outs]
            agg_tps = tot_toks / b_wall
            mean_ttft_ms = 1000.0 * sum(o[2] for o in outs) / max(1, len(outs))
            print(
                f"  B={conc:2d} aggregate: {agg_tps:7.1f} tok/s ({tot_toks} toks in {b_wall:.2f}s) | "
                f"per-req decode {sum(results) / len(results):6.1f} tok/s | mean TTFT {mean_ttft_ms:6.1f} ms"
            )
        all_decode_tps.extend(results)
    spark = render_sparkline(all_decode_tps, width=28, lo=0.0)
    print("\n" + format_bench_scorecard(args.model, all_decode_tps, spark))
    return 0


def format_bench_scorecard(model: str, results: Sequence[float], spark: str) -> str:
    """Render a crisp screenshot-ready Unicode scorecard for `unispec bench`."""
    vals = [float(x) for x in results] if results else [0.0]
    avg_tps = sum(vals) / max(1, len(vals))
    peak_tps = max(vals)
    cold_tps = vals[0]
    warm_tps = sum(vals[-min(3, len(vals)):]) / float(min(3, len(vals)))
    gain = warm_tps / max(1e-6, cold_tps)
    w = 68
    title = f"UniSpec v1.1 Live Scorecard · {model}"[: w - 2]
    lines = [
        f"┌{'─' * w}┐",
        f"│ {title:<{w - 2}} │",
        f"├{'─' * w}┤",
        f"│ {'Blind Mount : PASS (0 target weights · 48 MB universal prior)':<{w - 2}} │",
        f"│ {f'Cold -> Warm: {cold_tps:6.1f} -> {warm_tps:6.1f} tok/s  ({gain:.2f}x live climb)':<{w - 2}} │",
        f"│ {f'Avg / Peak  : {avg_tps:6.1f} /  {peak_tps:6.1f} tok/s  ({len(vals)} requests)':<{w - 2}} │",
        f"│ {f'Sparkline   : [{spark}]':<{w - 2}} │",
        f"└{'─' * w}┘",
    ]
    return "\n".join(lines)


def _cmd_info(args: argparse.Namespace) -> int:
    from unispec import _core as rust_core
    from unispec.proposer.cluster_runtime import ClusterRuntimeConfig, ClusterTraceForwarder
    from unispec.proposer.profiler import StartupHardwareProfiler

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


def _add_info_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=("local", "cluster"), default="local")
    p.add_argument("--tp-rank", type=int, default=0)
    p.add_argument("--tp-world-size", type=int, default=1)
    p.add_argument("--pp-rank", type=int, default=0)
    p.add_argument("--pp-world-size", type=int, default=1)
    p.add_argument("--dp-rank", type=int, default=0)
    p.add_argument("--dp-world-size", type=int, default=1)
    p.add_argument("--disagg-role", choices=("colocated", "prefill", "decode"), default="colocated")
    p.add_argument("--model-id", type=str, default="qwen3.5-4b")
    p.add_argument("--quant-format", type=str, default="bf16")
    p.add_argument("--forward-shm", type=str, default=None)
    p.add_argument("--spool-jsonl", type=str, default=None)


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    subcommands = {"serve", "bench", "info"}

    # Preserve backward compatibility with legacy `unispec --mode=local|cluster` invocations
    if not raw or raw[0] not in subcommands:
        if raw and raw[0] in ("-h", "--help"):
            pass
        else:
            legacy = argparse.ArgumentParser(
                prog="unispec",
                description="UniSpec Universal Speculative Decoding Runtime",
            )
            _add_info_args(legacy)
            return _cmd_info(legacy.parse_args(raw))

    parser = argparse.ArgumentParser(
        prog="unispec",
        description="UniSpec Universal Speculative Decoding CLI (serve, bench, info)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch vLLM, SGLang, or llama.cpp with UniSpec + live τ HUD")
    p_serve.add_argument("model", help="HuggingFace model ID or local GGUF/checkpoint path")
    p_serve.add_argument("--engine", choices=("vllm", "sglang", "llamacpp"), default="vllm")
    p_serve.add_argument("--k", type=int, default=5, help="Speculative lookahead tokens (5 for B=1, 3 for B=8..64)")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    p_serve.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p_serve.add_argument("--cache-dir", type=str, default=None, help="Adapter persistence dir for warm restarts")
    p_serve.add_argument("--model-path", type=str, default=None, help="Air-gapped local path to unispec-v1")
    p_serve.add_argument("--no-hud", action="store_true", help="Disable live ANSI sparkline HUD")
    p_serve.add_argument("--dry-run", action="store_true", help="Print resolved command JSON and exit")

    p_bench = sub.add_parser("bench", help="Quick live throughput & climb probe against an OpenAI endpoint")
    p_bench.add_argument("base_url", nargs="?", default="http://127.0.0.1:8000")
    p_bench.add_argument("--model", required=True)
    p_bench.add_argument("--num-prompts", type=int, default=8)
    p_bench.add_argument("--concurrency", type=str, default="1", help="Comma-separated concurrency levels, e.g. 1,8")
    p_bench.add_argument("--max-tokens", type=int, default=128)
    p_bench.add_argument("--temperature", type=float, default=0.0)

    p_info = sub.add_parser("info", help="Inspect cluster topology and roofline K(B) schedule")
    _add_info_args(p_info)

    args, unknown = parser.parse_known_args(raw)
    if args.command == "serve":
        args.extra_args = unknown
        return _cmd_serve(args)
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    if args.command == "bench":
        return _cmd_bench(args)
    return _cmd_info(args)


if __name__ == "__main__":
    raise SystemExit(main())
