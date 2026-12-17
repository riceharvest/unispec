"""Unit tests for v1.1 production guards:
1. 4096-entry burst-hash replay deduplicator + >=512 unique bursts Gear-2 unlock.
2. LiveStepCostRoofline auto-shadow guard (>=1.00x AR floor on high step-cost ratios).
"""
from __future__ import annotations

import torch

from unispec.runtime.async_trainer import ReplayConfig
from unispec.runtime.runtime import LiveStepCostRoofline, RuntimeConfig, UniSpecRuntime


def _tiny_vocab() -> tuple[list[bytes], list[int]]:
    vb = [bytes([i]) for i in range(64)]
    return vb, [0]


def test_burst_dedup_blocks_template_overfit_and_gates_gear2() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    vb, eos = _tiny_vocab()
    cfg = RuntimeConfig(
        max_slots=8,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_online_training=True,
        replay=ReplayConfig(
            async_enabled=False,
            enable_burst_dedup=True,
            burst_dedup_cap=4096,
            gear2_min_unique_bursts=512,
            gear2_start_step=1,
            gear2_every_n_steps=1,
            min_samples_to_train=8,
        ),
        device=dev,
        dtype=dtype,
    )
    rt = UniSpecRuntime(cfg)
    rt.mount(vb, eos, hidden_dim=64)
    assert rt.trainer is not None
    tr = rt.trainer

    z = torch.randn((1, 5, tr.d_u), device=tr.device, dtype=tr.dtype)
    toks = torch.tensor([[10, 11, 12, 13, 14]], device=tr.device, dtype=torch.int32)
    ctx = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=tr.device, dtype=torch.int32)

    # 1. Feed 600 identical template bursts -> only 1 unique burst admitted; Gear-2 stays locked
    for _ in range(600):
        tr.ingest_gpu(z, toks, ctx_toks=ctx)
    assert int(tr._unique_bursts_gpu.item()) == 1
    assert int(tr._fifo_ptr.item()) == 1
    tr._run_shadow_steps(2)
    assert tr._g2_trained is False

    # 2. Feed 550 genuinely distinct bursts -> admitted cleanly and unlocks Gear-2 (>=512 unique)
    for i in range(550):
        t_i = torch.tensor([[(i % 50) + 1, ((i // 50) % 50) + 1, 12, 13, 14]], device=tr.device, dtype=torch.int32)
        c_i = torch.tensor([[1, 2, 3, 4, (i % 60) + 1, ((i * 7) % 60) + 1, 7, 8]], device=tr.device, dtype=torch.int32)
        tr.ingest_gpu(z, t_i, ctx_toks=c_i)
    assert int(tr._unique_bursts_gpu.item()) >= 512
    assert int(tr._fifo_ptr.item()) >= 512


def test_live_step_cost_roofline_auto_shadow_and_unlatch() -> None:
    rf = LiveStepCostRoofline(margin=1.03, min_samples=8, probe_interval=4)

    # Simulate Qwen4 bad-flag scenario: t_ar = 7.4 ms, t_spec = 15.2 ms (2.05x), rolling_tau = 1.45
    for _ in range(8):
        rf.record_step(7.4, is_spec=False)
        rf.record_step(15.2, is_spec=True, committed_tokens=145, batch_size=100)

    assert rf.auto_shadow is True
    # 3 shadow steps followed by 1 probe step (probe_interval=4)
    flags = [rf.should_shadow() for _ in range(4)]
    assert flags == [True, True, True, False]

    # Once online learning lifts rolling_tau above 1.03 * 2.05 = 2.115 -> auto-unlatches!
    for _ in range(25):
        rf.record_step(15.2, is_spec=True, committed_tokens=260, batch_size=100)
    assert rf.auto_shadow is False
    assert rf.should_shadow() is False

    # Verify runtime.propose() respects roofline auto-shadow (returns all -1s when latched)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    vb, eos = _tiny_vocab()
    rt = UniSpecRuntime(
        RuntimeConfig(
            max_slots=4,
            enable_cuda_graphs=False,
            use_native_cuda_batch=False,
            enable_online_training=False,
            enable_roofline_guard=True,
            probe_interval=8,
            device=dev,
            dtype=dtype,
        )
    )
    rt.mount(vb, eos, hidden_dim=None)
    rt.roofline.auto_shadow = True
    s0 = torch.tensor([0], dtype=torch.int32, device=rt.device)
    drafts = rt.propose(s0, K=4)
    assert bool((drafts == -1).all().item())
