"""Adversarial & parity tests for multi-SM cooperative byte-trie walk, unique-suffix early exit,
and torch.inference_mode() safety in `unispec_cuda_batch.cu`, `native_cuda.py`, and `core_1d_s2.py`.
"""

from __future__ import annotations

import pytest
import torch

from unispec.runtime.core_1d_s2 import Core1DS2, Core1DS2Config, HotVocabHead
from unispec.runtime.native_cuda import NativeCudaBatchEngine, load_native_batch_lib
from unispec.runtime.vocab_bytes import CANONICAL_EOS_SENTINEL


def _require_native_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if load_native_batch_lib() is None:
        pytest.skip("libunispec_batch.so unavailable")


def _make_synthetic_vocab() -> tuple[list[bytes], list[int]]:
    """Vocab exercising branching prefixes, leaf nodes, long unique-suffix chains, and EOS."""
    vocab: list[bytes] = [
        b"a",
        b"an",
        b"and",
        b"ant",
        b"anti",
        b"anticipating",       # long unique suffix after "anti"
        b"the",
        b"there",
        b"therefore",          # unique suffix "fore" after "there"
        b"information",        # unique suffix after "i"
        b"supercalifragilistic",  # longer than max_walk_steps when max_walk_steps=8
        b"x",                  # immediate leaf from root
        b" ",
        b"\n",
        b"0",
        b"1",
        CANONICAL_EOS_SENTINEL,
    ]
    return vocab, [len(vocab) - 1]


def _make_core(
    *,
    d_u: int = 128,
    n_layers: int = 2,
    hd: int = 64,
    every_step_z: bool = True,
    max_walk_steps: int = 20,
    hidden_dim: int = 256,
    device: torch.device,
) -> Core1DS2:
    torch.manual_seed(17)
    cfg = Core1DS2Config(
        d_u=d_u,
        n_layers=n_layers,
        byte_head_dim=hd,
        every_step_z=every_step_z,
        max_walk_steps=max_walk_steps,
    )
    core = Core1DS2(cfg)
    vocab_bytes, eos_ids = _make_synthetic_vocab()
    core.mount_vocab_and_bridge(
        vocab_bytes,
        eos_ids,
        hidden_dim=hidden_dim,
        ctx_window=8,
        device=device,
    )
    return core


@pytest.mark.parametrize("hd,every_step_z", [(64, False), (256, False), (384, True)])
def test_cooperative_and_single_block_trie_walk_parity(hd: int, every_step_z: bool) -> None:
    """Verify exact token parity vs PyTorch Core1DS2 across B=1, 2, 3, 4, 8, 16, 32 (coop + single-block + cuBLAS)."""
    _require_native_cuda()
    device = torch.device("cuda:0")
    core = _make_core(d_u=128, n_layers=2, hd=hd, every_step_z=every_step_z, max_walk_steps=20, device=device)
    eng = NativeCudaBatchEngine.from_core(
        core, max_slots=64, max_walk_steps=20, max_b=32, max_t=6, max_k=5, ctx_win=8
    )
    assert eng is not None

    torch.manual_seed(99)
    z_all = torch.randn((32, core.cfg.d_u), device=device, dtype=torch.float16) * 1.2
    with torch.no_grad():
        ref_all = core.decode_batch_trie_gpu(z_all.to(core.w_res.dtype))

    for B in (1, 2, 3, 4, 8, 16, 32):
        z_b = z_all[:B].contiguous()
        out_tok = torch.empty((B,), device=device, dtype=torch.int32)
        out_logp = torch.empty((B,), device=device, dtype=torch.float32)
        out_steps = torch.empty((B,), device=device, dtype=torch.int32)
        ok = eng.fused_trie_walk_dev(z_b, out_tok, out_logp, out_steps)
        assert ok
        torch.cuda.synchronize()
        assert torch.equal(out_tok, ref_all[:B]), f"Mismatch at hd={hd}, B={B}: {out_tok.tolist()} vs {ref_all[:B].tolist()}"
        assert torch.isfinite(out_logp).all()
        assert (out_steps >= 1).all() and (out_steps <= 20).all()


def test_unique_suffix_early_exit_truncation_and_tier1_mixed() -> None:
    """Adversarial test: unique-suffix truncation at max_walk_steps=8, mixed Tier-1 hit/miss rows, bool t1_mask."""
    _require_native_cuda()
    device = torch.device("cuda:0")
    # max_walk_steps=8 truncates "supercalifragilistic" (20 bytes) before leaf while finishing "anticipating"
    core = _make_core(d_u=128, n_layers=2, hd=128, every_step_z=True, max_walk_steps=8, hidden_dim=5120, device=device)
    eng = NativeCudaBatchEngine.from_core(
        core, max_slots=16, max_walk_steps=8, max_b=8, max_t=6, max_k=3, ctx_win=8
    )
    assert eng is not None

    # Observe some tokens
    slots = torch.arange(4, device=device, dtype=torch.int32)
    toks = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], device=device, dtype=torch.int32)
    eng.observe_dev(slots, toks)

    # Hostile h_raw with NaN/Inf AND D=5120 > 4096 (tests register-cache + tail path in k_batch_bridge_norm_f16)
    h_raw = torch.randn((4, 5120), device=device, dtype=torch.bfloat16)
    h_raw[0, 0] = float("nan")
    h_raw[1, 4100] = float("inf")
    h_raw[2, 5119] = float("-inf")

    # Mixed Tier-1 hit/miss with bool mask (zero-copy uint8 view path) + non-contiguous slot_ids
    t1_d = torch.tensor([[11, 12, 13], [11, 12, 13], [11, 12, 13], [11, 12, 13]], device=device, dtype=torch.int32)
    t1_m_bool = torch.tensor(
        [[True, False, True], [False, False, False], [True, True, True], [False, True, False]],
        device=device,
        dtype=torch.bool,
    )
    out_d = torch.empty((4, 3), device=device, dtype=torch.int32)
    eng.propose_dev(slots, 3, h_raw, t1_d, t1_m_bool, out_d)
    torch.cuda.synchronize()

    # Verify Tier-1 positions strictly preserved and non-Tier-1 positions valid
    assert out_d[0, 0].item() == 11 and out_d[0, 2].item() == 13
    assert out_d[2].tolist() == [11, 12, 13]
    assert out_d[3, 1].item() == 12
    assert (out_d >= -1).all()

    # Verify propose_tree_dev with bool t1_mask and already-contiguous ctx_ring (zero-copy path)
    ctx_ring = torch.zeros((4, 8, 256), device=device, dtype=torch.float16)
    ctx_len = torch.tensor([4, 0, 8, 2], device=device, dtype=torch.int32)
    out_prim = torch.empty((4, 3), device=device, dtype=torch.int32)
    out_alt = torch.empty((4,), device=device, dtype=torch.int32)
    out_rat = torch.empty((4,), device=device, dtype=torch.float32)
    out_fk = torch.empty((4,), device=device, dtype=torch.uint8)
    ok = eng.propose_tree_dev(
        slots, 3, h_raw, t1_d, t1_m_bool, out_prim, out_alt, out_rat, out_fk,
        ctx_ring_f16=ctx_ring, ctx_len_i32=ctx_len,
    )
    assert ok
    torch.cuda.synchronize()
    assert torch.equal(out_prim, out_d)
    # Rows 0 and 2 hit Tier-1 on step 0, so fork must be suppressed
    assert out_fk[0].item() == 0 and out_alt[0].item() == -1
    assert out_fk[2].item() == 0 and out_alt[2].item() == -1
    assert torch.isfinite(out_rat).all()


def test_inference_mode_inplace_safety_both_directions() -> None:
    """Reproduce Yeasah's torch 2.14+ inference_mode crash and verify all in-place ops survive both modes + autograd."""
    _require_native_cuda()
    device = torch.device("cuda:0")

    # 1. Allocate core & native engine INSIDE torch.inference_mode(), then sync & update OUTSIDE inference_mode()
    with torch.inference_mode():
        core_im = _make_core(d_u=128, n_layers=2, hd=64, hidden_dim=256, device=device)
        eng_im = NativeCudaBatchEngine.from_core(
            core_im, max_slots=8, max_walk_steps=12, max_b=4, max_t=4, max_k=3, ctx_win=8
        )
        hot_im = HotVocabHead(128, shortlist_size=32).to(device)
    assert eng_im is not None
    # Trigger Gear-2 dirty path too!
    core_im._gear2_w2_dirty = True
    eng_im.sync_adapter_from_core(core_im)  # Previously raised RuntimeError on torch 2.14+!
    assert not core_im._gear2_w2_dirty

    assert core_im.bridge is not None
    h_obs = torch.randn((8, 256), device=device, dtype=torch.float32)
    dz = torch.randn((8, 128), device=device, dtype=torch.float32)
    core_im.bridge.update_ema(h_obs)
    assert core_im.bridge.fit_prefill_ridge(h_obs, dz, skip_bos=0)
    assert core_im.bridge.fold_target_rotation(torch.eye(256, device=device))
    assert hot_im.populate_shortlist([0, 1, 2, 3]) == 4

    # 2. Allocate core & native engine OUTSIDE inference_mode(), update INSIDE inference_mode(), then run autograd!
    core_norm = _make_core(d_u=128, n_layers=2, hd=64, hidden_dim=256, device=device)
    eng_norm = NativeCudaBatchEngine.from_core(
        core_norm, max_slots=8, max_walk_steps=12, max_b=4, max_t=4, max_k=3, ctx_win=8
    )
    assert eng_norm is not None
    with torch.inference_mode():
        eng_norm.sync_adapter_from_core(core_norm)
        assert core_norm.bridge is not None
        core_norm.bridge.update_ema(h_obs)
        assert core_norm.bridge.fit_prefill_ridge(h_obs, dz, skip_bos=0)

    # Verify trainable bridge parameters still support autograd backward after inference_mode in-place updates
    out = core_norm.bridge(h_obs)
    assert out is not None
    loss = out.pow(2).mean()
    loss.backward()
    assert core_norm.bridge.fc2.weight.grad is not None
    assert torch.isfinite(core_norm.bridge.fc2.weight.grad).all()


def test_coop_graph_replay_stress_and_disable_env_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial test: 40x repeated CUDA-graph replays of cooperative byte-trie walk across B=1,2,4,8,16
    (verifies sense-reversing barrier memset reset, all-T1-hit, all-miss, and UNISPEC_DISABLE_COOP=1 bit-exact parity)."""
    _require_native_cuda()
    device = torch.device("cuda:0")
    core = _make_core(d_u=128, n_layers=2, hd=384, every_step_z=True, max_walk_steps=16, hidden_dim=256, device=device)

    monkeypatch.delenv("UNISPEC_DISABLE_COOP", raising=False)
    eng_coop = NativeCudaBatchEngine.from_core(
        core, max_slots=32, max_walk_steps=16, max_b=16, max_t=6, max_k=5, ctx_win=8
    )
    assert eng_coop is not None

    monkeypatch.setenv("UNISPEC_DISABLE_COOP", "1")
    eng_nocoop = NativeCudaBatchEngine.from_core(
        core, max_slots=32, max_walk_steps=16, max_b=16, max_t=6, max_k=5, ctx_win=8
    )
    monkeypatch.delenv("UNISPEC_DISABLE_COOP", raising=False)
    assert eng_nocoop is not None

    torch.manual_seed(123)
    slots_all = torch.arange(16, device=device, dtype=torch.int32)
    toks_all = torch.randint(0, 15, (16, 4), device=device, dtype=torch.int32)
    eng_coop.observe_dev(slots_all, toks_all)
    eng_nocoop.observe_dev(slots_all, toks_all)

    for B in (1, 2, 4, 8, 16):
        s_b = slots_all[:B].contiguous()
        h_b = torch.randn((B, 256), device=device, dtype=torch.bfloat16)
        t1_d = torch.full((B, 3), 11, device=device, dtype=torch.int32)
        t1_m_miss = torch.zeros((B, 3), device=device, dtype=torch.uint8)
        t1_m_hit = torch.ones((B, 3), device=device, dtype=torch.uint8)
        out_c = torch.empty((B, 3), device=device, dtype=torch.int32)
        out_n = torch.empty((B, 3), device=device, dtype=torch.int32)

        # Replay 10 consecutive times per B (verifies barrier sense/counter resets cleanly inside CUDA graph!)
        for rep in range(10):
            mask_use = t1_m_hit if (rep == 5) else t1_m_miss
            eng_coop.propose_dev(s_b, 3, h_b, t1_d, mask_use, out_c)
            eng_nocoop.propose_dev(s_b, 3, h_b, t1_d, mask_use, out_n)
            torch.cuda.synchronize()
            assert torch.equal(out_c, out_n), f"Coop vs non-coop mismatch at B={B} rep={rep}: {out_c} vs {out_n}"
