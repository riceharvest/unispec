#!/usr/bin/env python3
"""60-second zero-friction UniSpec demo on any single CUDA GPU.

Measures Vanilla AR vs. UniSpec (48 MB universal prior, zero target weights)
on a local HuggingFace model and verifies greedy token-for-token equivalence.

Usage:
    # Install current v2 runtime from a local checkout (recommended; the v1.0.0 wheel
    # predates the v2 / Core1DS2-Next runtime):
    pip install -e .
    # Or directly from GitHub main:
    # pip install git+https://github.com/riceharvest/unispec.git

    python examples/quickstart_60s.py --model Qwen/Qwen3-1.7B
"""
from __future__ import annotations

import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from unispec.engines import HFUniSpecShim

PROMPTS = [
    "Write a Python function `fib(n)` returning the nth Fibonacci number with memoization.",
    'Return a compact JSON object describing a microservice with keys "name", "replicas", and "ports".',
    "Explain in two crisp sentences why speculative decoding preserves exact greedy outputs.",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="60-second UniSpec live demo")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default=None, help="Optional HF branch/tag/commit revision")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[UniSpec 60s Demo] Loading {args.model} on {device} ({dtype})...")

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=dtype, trust_remote_code=True
    ).to(device).eval()

    # 1. Vanilla AR baseline
    ar_toks = 0
    ar_seqs = []
    t0 = time.perf_counter()
    for p in PROMPTS:
        inp = tok(p, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
        gen = out[0, inp["input_ids"].shape[1]:].tolist()
        ar_seqs.append(gen)
        ar_toks += len(gen)
    if device == "cuda":
        torch.cuda.synchronize()
    ar_sec = max(1e-4, time.perf_counter() - t0)
    ar_tps = ar_toks / ar_sec

    # 2. UniSpec (auto-downloads 48 MB universal prior on first run; zero target weights read)
    shim = HFUniSpecShim()
    shim.attach(model, tok)
    us_toks = 0
    us_seqs = []
    t0 = time.perf_counter()
    for i, p in enumerate(PROMPTS):
        inp = tok(p, return_tensors="pt").to(device)
        out = shim.generate_speculative(
            model,
            inp["input_ids"],
            max_new_tokens=args.max_new_tokens,
            K=args.k,
            temperature=0.0,
            req_id=f"demo_{i}",
        )
        gen_ids = out[0, inp["input_ids"].shape[1]:].tolist()
        us_seqs.append(gen_ids)
        us_toks += len(gen_ids)
    shim.detach()
    if device == "cuda":
        torch.cuda.synchronize()
    us_sec = max(1e-4, time.perf_counter() - t0)
    us_tps = us_toks / us_sec

    exact_matches = sum(1 for a, b in zip(ar_seqs, us_seqs) if a == b)
    print("\n=== 60-Second Results ===")
    print(f"Vanilla AR : {ar_tps:6.1f} tok/s ({ar_toks} toks in {ar_sec:.2f}s)")
    print(f"UniSpec    : {us_tps:6.1f} tok/s ({us_toks} toks in {us_sec:.2f}s) -> {us_tps / ar_tps:.2f}x speedup")
    print(f"Exact T=0  : {exact_matches}/{len(PROMPTS)} exact sequence matches")


if __name__ == "__main__":
    main()
