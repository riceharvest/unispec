#!/usr/bin/env python3
"""Local Automated Verification for Hidden Production-Killer Gates #1, #4, and #5.

  - Gate #1: Pre-allocated Gear-1 & Gear-2 AdamW states at mount() (0.00 MB persistent growth on Gear-2 unlock)
  - Gate #4: DP=8 concurrent save/load stampede (0 races, 0 leftover .tmp) + clean mount/stop teardown
  - Gate #5: Padded vocab_size > len(tokenizer) phantom token IDs in observe() & top16 + len(prompt)==1 & max_tokens==1
"""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

import pytest
import torch

from unispec.runtime import ReplayConfig, RuntimeConfig, UniSpecRuntime

CKPT_PATH = Path(os.environ.get("UNISPEC_MODEL_PATH", Path(__file__).resolve().parents[1] / "checkpoints" / "unispec-v1"))
_PRETRAINED_CKPT = CKPT_PATH if CKPT_PATH.exists() else None


def _dummy_vocab(V: int = 2048) -> tuple[list[bytes], list[int]]:
    vb = [bytes([i]) if i < 256 else f"tok{i}".encode("ascii") for i in range(V)]
    vb[0] = b"\xff<eos>"
    return vb, [0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_gate1_zero_post_mount_opt_growth() -> None:
    dev = torch.device("cuda")
    vb, eos = _dummy_vocab()
    rc = ReplayConfig(
        enable_gear2_w2_lora=True,
        gear2_start_step=2,
        gear2_every_n_steps=2,
        gear2_min_unique_bursts=1,
        enable_burst_dedup=False,
        min_samples_to_train=8,
        train_every_ingests=4,
        train_steps_per_job=4,
        async_enabled=False,
    )
    rt = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=True, enable_cuda_graphs=False, enable_online_training=True, replay=rc))
    rt.mount(vb, eos, hidden_dim=256, pretrained_ckpt=_PRETRAINED_CKPT)
    torch.cuda.synchronize()
    alloc_after_mount = torch.cuda.memory_allocated() / 1e6

    # Run through Gear-1 AND Gear-2 unlock (steps 1..12)
    s0 = torch.tensor([0], dtype=torch.int32, device=dev)
    toks = torch.tensor([[65, 66, 67]], dtype=torch.int32, device=dev)
    h = torch.randn((1, 256), dtype=torch.float32, device=dev)
    for _ in range(12):
        rt.observe(s0, toks, hidden=h)
        _ = rt.propose(s0, K=3)
    torch.cuda.synchronize()
    alloc_after_gear2 = torch.cuda.memory_allocated() / 1e6
    delta_mb = alloc_after_gear2 - alloc_after_mount
    assert rt.trainer._g2_trained, "Gear-2 did not unlock!"
    assert abs(delta_mb) < 0.5, f"Unexpected persistent VRAM growth on Gear-2 unlock: {delta_mb:+.3f} MB"
    rt.trainer.stop()
    print(f"PASS [Hidden Gate #1]: Gear-1 & Gear-2 AdamW pre-allocated at mount() | dVRAM_after_G2_unlock={delta_mb:+.4f} MB")


def test_gate4_dp8_stampede_and_clean_teardown() -> None:
    vb, eos = _dummy_vocab()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rt = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=(dev == "cuda"), enable_cuda_graphs=False, enable_online_training=False, device=dev, dtype=(torch.bfloat16 if dev == "cuda" else torch.float32)))
    rt.mount(vb, eos, hidden_dim=256, pretrained_ckpt=_PRETRAINED_CKPT)

    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "shared_adapter.safetensors"
        rt.save_adapter(target)
        errors: list[Exception] = []

        def worker(tid: int) -> None:
            try:
                for i in range(40):
                    if (tid + i) % 2 == 0:
                        rt.save_adapter(target)
                    else:
                        ok = rt.load_adapter(target)
                        assert ok is True
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"DP=8 stampede errors: {errors[:3]}"
        leftovers = [f.name for f in Path(td).iterdir() if ".tmp." in f.name]
        assert not leftovers, f"Leftover temp files: {leftovers}"
    rt.trainer.stop()
    print("PASS [Hidden Gate #4]: 8-way concurrent save/load stampede (320 ops, 0 errors, 0 .tmp) + clean teardown OK")


def test_gate5_padded_vocab_and_degenerate_boundaries() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V = 2048
    vb, eos = _dummy_vocab(V)
    rc = ReplayConfig(
        enable_gear2_w2_lora=True,
        gear2_start_step=2,
        gear2_every_n_steps=2,
        min_samples_to_train=4,
        train_every_ingests=2,
        train_steps_per_job=2,
        async_enabled=False,
    )
    rt = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=(dev.type == "cuda"), enable_cuda_graphs=False, enable_online_training=True, replay=rc, device=str(dev), dtype=(torch.bfloat16 if dev.type == "cuda" else torch.float32)))
    rt.mount(vb, eos, hidden_dim=256, pretrained_ckpt=_PRETRAINED_CKPT)
    s0 = torch.tensor([0], dtype=torch.int32, device=dev)

    # 1. len(prompt) == 1 (single BOS) + max_tokens == 1 (immediate on_finish before propose!)
    rt.warmup_prompt(0, torch.tensor([1], dtype=torch.int32, device=dev))
    rt.on_finish(s0)

    # 2. Inject phantom padded vocab IDs (>= V, e.g. DeepSeek 129279 / Qwen 151935) into observe() & top16!
    rt.warmup_prompt(0, torch.tensor([65, 66, 67], dtype=torch.int32, device=dev))
    phantom_toks = torch.tensor([[68, V + 5, V + 250]], dtype=torch.int32, device=dev)
    phantom_topk_ids = torch.full((1, 3, 16), V + 100, dtype=torch.int32, device=dev)
    phantom_topk_ids[0, :, 0] = 69
    phantom_topk_lp = torch.zeros((1, 3, 16), dtype=torch.bfloat16, device=dev)
    h = torch.randn((1, 256), dtype=torch.float32, device=dev)

    for _ in range(8):
        rt.observe(
            s0,
            phantom_toks,
            hidden=h,
            target_topk_ids=phantom_topk_ids,
            target_topk_logprobs=phantom_topk_lp,
        )
        d = rt.propose(s0, K=5)
        assert bool(((d >= -1) & (d < V)).all().item()), f"Proposed out-of-vocab phantom ID: {d.tolist()}"
    assert bool(torch.isfinite(rt.core.w_res).all().item())
    rt.trainer.stop()
    print("PASS [Hidden Gate #5]: Padded phantom vocab IDs (>=V) + len(prompt)==1 + max_tokens==1 OK")


if __name__ == "__main__":
    test_gate1_zero_post_mount_opt_growth()
    test_gate4_dp8_stampede_and_clean_teardown()
    test_gate5_padded_vocab_and_degenerate_boundaries()
    print("\nALL HIDDEN GATES #1, #4, #5 PASSED!")
