"""Tests for W_h=32 OpaqueContextBridge: zero-delta Day-0, online training, adapter persistence & backward compat."""

from __future__ import annotations

from pathlib import Path
import torch

from unispec.runtime.core_1d_s2 import Core1DS2Config, OpaqueContextBridge
from unispec.runtime.runtime import RuntimeConfig, UniSpecRuntime


def test_ctx_bridge_day0_zero_and_no_nan() -> None:
    br = OpaqueContextBridge(d_u=64, ctx_dim=32, n_heads=4, window=32)
    z = torch.randn(4, 64)
    ring = torch.randn(4, 32, 32)
    clen = torch.tensor([0, 1, 16, 32], dtype=torch.int32)
    out = br(z, ring, clen)
    assert out.shape == (4, 64)
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) == 0.0  # zero-init o_proj guarantees Day-0 exact equivalence


def test_ctx_bridge_trains_and_persists_with_v1_compat(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("UNISPEC_MODEL_PATH", raising=False)
    vocab = [f"tok{i}".encode() for i in range(64)]
    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=64, n_layers=2, byte_head_dim=64, bridge_bottleneck=32, ema_warmup=2),
        max_slots=8,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_online_training=True,
        dtype=torch.float32,
        device="cpu",
    )
    cfg.replay.min_samples_to_train = 4
    cfg.replay.batch_size = 4
    cfg.replay.train_steps_per_job = 4
    cfg.replay.async_enabled = False

    rt = UniSpecRuntime(cfg)
    rt.mount(vocab, eos_token_ids=[0], hidden_dim=32)
    assert rt.core is not None and rt.core.ctx_bridge is not None
    assert rt.slot_ctx_ring is not None and rt.slot_ctx_len is not None

    slots = torch.tensor([0, 1], dtype=torch.int32)
    # Push 40 steps (> W_h=32) to verify ring wrap-around + online training of ctx_bridge
    for step in range(40):
        toks = torch.tensor([[step % 64], [(step + 7) % 64]], dtype=torch.int32)
        h = torch.randn(2, 32)
        rt.observe(slots, toks, hidden=h)
    assert int(rt.slot_ctx_len[0].item()) == 32
    assert int(rt.slot_ctx_ptr[0].item()) == 40 % 32

    assert rt.trainer is not None
    rt.trainer.maybe_trigger_train(force_sync=True)
    # Verify ctx_bridge o_proj moved off zero and stays finite
    o_norm = float(rt.core.ctx_bridge.o_proj.weight.abs().sum().item())
    assert o_norm > 0.0
    assert torch.isfinite(rt.core.ctx_bridge.o_proj.weight).all()

    # Propose runs cleanly with populated W_h=32 ring
    drafts = rt.propose(slots, K=3)
    assert drafts.shape == (2, 3)

    # Save and reload adapter (preserves ctx_bridge)
    adp = tmp_path / "v1_1_adapter.safetensors"
    rt.save_adapter(adp)
    saved_o = rt.core.ctx_bridge.o_proj.weight.detach().clone()
    rt.core.ctx_bridge.o_proj.weight.data.zero_()
    assert rt.load_adapter(adp) is True
    assert torch.allclose(rt.core.ctx_bridge.o_proj.weight, saved_o)

    # Backward compatibility: v1.0 adapter without ctx_bridge keys still loads cleanly
    from safetensors.torch import load_file, save_file

    sd = {k: v for k, v in load_file(str(adp)).items() if not k.startswith("ctx_bridge_")}
    v1_adp = tmp_path / "v1_0_adapter.safetensors"
    save_file(sd, str(v1_adp))
    assert rt.load_adapter(v1_adp) is True

    # on_finish cleanly zeroes slot_ctx_len and slot_ctx_ptr
    rt.on_finish(slots)
    assert int(rt.slot_ctx_len[0].item()) == 0
    assert int(rt.slot_ctx_ptr[0].item()) == 0
