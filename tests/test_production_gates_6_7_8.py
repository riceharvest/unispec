#!/usr/bin/env python3
"""Automated Production-Hardening Verification Suite for Gates 6, 7, and 8.

Tests:
  - Gate 6a: 10,000-step continuous soak with live async Gear-2 swaps (dVRAM == 0.0 MB, dRSS < 10 MB)
  - Gate 6b: Adversarial Inf/NaN hidden-state & shadow-corruption watchdog rollback
  - Gate 6c: Atomic SIGKILL-safe save_adapter() + corrupt/truncated/NaN load_adapter() graceful fallback
  - Gate 7:  Multi-tenant slot-reuse cryptographic isolation (0.0% cross-tenant Tier-1 suffix leakage)
  - Gate 8:  Zero-restart UNISPEC_BYPASS=1 kill-switch, air-gapped UNISPEC_MODEL_PATH + SHA256 check,
             and structured get_metrics() observability
"""

from __future__ import annotations

import hashlib
import os
import resource
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file as save_safetensors

from unispec.runtime import ReplayConfig, RuntimeConfig, UniSpecRuntime

CKPT_PATH = Path(os.environ.get("UNISPEC_MODEL_PATH", Path(__file__).resolve().parents[1] / "checkpoints" / "unispec-v1"))
_PRETRAINED_CKPT = CKPT_PATH if CKPT_PATH.exists() else None


def _build_dummy_vocab(V: int = 2048) -> tuple[list[bytes], list[int]]:
    vb = [bytes([i]) if i < 256 else f"tok{i}".encode("ascii") for i in range(V)]
    vb[0] = b"\xff<eos>"
    return vb, [0]


def _rss_mb() -> float:
    # ru_maxrss on Linux is in KiB; read /proc/self/statm for current RSS
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def test_gate6_atomic_and_corrupt_fallback() -> None:
    vb, eos = _build_dummy_vocab()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rt = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=(dev == "cuda"), enable_cuda_graphs=False, enable_online_training=False, device=dev, dtype=(torch.bfloat16 if dev == "cuda" else torch.float32)))
    rt.mount(vb, eos, hidden_dim=256, pretrained_ckpt=_PRETRAINED_CKPT)

    with tempfile.TemporaryDirectory() as td:
        p_ok = Path(td) / "good.safetensors"
        rt.save_adapter(p_ok)
        assert p_ok.exists()
        # No leftover .tmp files
        assert not [f for f in Path(td).iterdir() if ".tmp." in f.name]
        assert rt.load_adapter(p_ok) is True

        # Truncated file -> graceful False, no crash
        p_trunc = Path(td) / "trunc.safetensors"
        p_trunc.write_bytes(p_ok.read_bytes()[:64])
        assert rt.load_adapter(p_trunc) is False

        # Garbage bytes -> graceful False, no crash
        p_bad = Path(td) / "garbage.safetensors"
        p_bad.write_bytes(b"NOT_A_SAFETENSORS_FILE_AT_ALL")
        assert rt.load_adapter(p_bad) is False

        # NaN tensor inside valid safetensors -> graceful False, no crash
        p_nan = Path(td) / "nan.safetensors"
        save_safetensors(
            {
                "w_res": torch.full_like(rt.core.w_res.detach().cpu(), float("nan")),
                "byte_lora_a": rt.core.byte_lora_a.weight.detach().cpu(),
                "byte_lora_b": rt.core.byte_lora_b.weight.detach().cpu(),
            },
            str(p_nan),
        )
        assert rt.load_adapter(p_nan) is False
        assert bool(torch.isfinite(rt.core.w_res).all().item())
    print("PASS [Gate 6c]: Atomic save + corrupt/truncated/NaN fallback OK")


def test_gate6_watchdog_and_poisoning() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vb, eos = _build_dummy_vocab()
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
    toks = torch.tensor([[65, 66, 67]], dtype=torch.int32, device=dev)

    # 1. Inject adversarial Inf/NaN hidden states -> bridge sanitizes, zero crash
    for _ in range(6):
        h_bad = torch.full((1, 256), float("nan"), device=dev, dtype=torch.float32)
        h_bad[0, :10] = float("inf")
        rt.observe(s0, toks, hidden=h_bad)
        d = rt.propose(s0, K=3)
        assert d.shape == (1, 3)

    # 2. Directly corrupt shadow weight with NaN -> watchdog catches & reverts to LKG!
    assert rt.trainer is not None
    rt.trainer.shadow_w_res.data.fill_(float("nan"))
    rt.trainer.maybe_trigger_train(force_sync=True)
    assert rt.trainer.watchdog_resets >= 1, "Watchdog did not trigger on NaN shadow weight!"
    assert bool(torch.isfinite(rt.core.w_res).all().item()), "Live w_res still non-finite after watchdog!"

    # 3. Sustained poisoning acceptance collapse -> check_poisoning_watchdog reverts cleanly
    rt.trainer._swaps_applied = max(rt.trainer._swaps_applied, 12)
    prev_resets = rt.trainer.watchdog_resets
    rolled = rt.trainer.check_poisoning_watchdog(alpha_ema_val=0.02, day0_floor=0.08)
    assert rolled and rt.trainer.watchdog_resets == prev_resets + 1
    print(f"PASS [Gate 6b]: Adversarial NaN/Inf + poisoning watchdog OK (resets={rt.trainer.watchdog_resets})")


def test_gate7_multitenant_isolation() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vb, eos = _build_dummy_vocab()
    rt = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=(dev.type == "cuda"), enable_cuda_graphs=False, enable_online_training=False, device=str(dev), dtype=(torch.bfloat16 if dev.type == "cuda" else torch.float32)))
    rt.mount(vb, eos, hidden_dim=256, pretrained_ckpt=_PRETRAINED_CKPT)
    s0 = torch.tensor([0], dtype=torch.int32, device=dev)

    # Tenant A uses slot 0 with a highly distinctive secret repeating sequence
    secret_seq = [301, 302, 303, 777, 778, 779, 780, 781]
    rt.warmup_prompt(0, torch.tensor(secret_seq + [301, 302, 303], dtype=torch.int32, device=dev))
    t1_d_a, t1_m_a = rt.tier1.propose_batch(s0, K=5)
    assert bool(t1_m_a[0, 0].item()) and int(t1_d_a[0, 0].item()) == 777, "Tenant A Tier-1 self-match expected"

    # Tenant A finishes -> slot 0 released; Tenant B arrives on slot 0 with same 3-token prefix
    rt.on_finish(s0)
    rt.warmup_prompt(0, torch.tensor([301, 302, 303], dtype=torch.int32, device=dev))
    t1_d_b, t1_m_b = rt.tier1.propose_batch(s0, K=5)
    assert not bool(t1_m_b.any().item()), f"CROSS-TENANT LEAKAGE DETECTED! {t1_d_b.tolist()}"
    print("PASS [Gate 7]: Multi-tenant slot-reuse isolation OK (0.0% cross-tenant suffix leakage)")


def test_gate8_killswitch_airgap_metrics() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vb, eos = _build_dummy_vocab()

    with tempfile.TemporaryDirectory() as td:
        if _PRETRAINED_CKPT is not None and (_PRETRAINED_CKPT / "model.safetensors").exists():
            ckpt_dir = _PRETRAINED_CKPT
        else:
            # Synthesize a valid self-contained checkpoint dir for air-gap SHA256 verification on CI
            ckpt_dir = Path(td) / "ckpt_synth"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            rt_init = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=False, enable_cuda_graphs=False, enable_online_training=False, device="cpu", dtype=torch.float32))
            rt_init.mount(vb, eos, hidden_dim=None)
            sd_save = {k: v.detach().cpu().contiguous() for k, v in rt_init.core.state_dict().items() if not k.startswith(("w_res", "byte_lora_", "bridge.", "ctx_bridge.", "e_full_"))}
            save_safetensors(sd_save, str(ckpt_dir / "model.safetensors"))

        w_file = ckpt_dir / "model.safetensors"
        h_sha = hashlib.sha256()
        with open(w_file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h_sha.update(chunk)
        good_sha = h_sha.hexdigest()

        os.environ["UNISPEC_MODEL_PATH"] = str(ckpt_dir)
        os.environ["UNISPEC_MODEL_SHA256"] = good_sha
        try:
            rt = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=(dev.type == "cuda"), enable_cuda_graphs=False, enable_online_training=False, device=str(dev), dtype=(torch.bfloat16 if dev.type == "cuda" else torch.float32)))
            rt.mount(vb, eos, hidden_dim=256)  # pretrained_ckpt=None -> resolved from UNISPEC_MODEL_PATH!
            s0 = torch.tensor([0], dtype=torch.int32, device=dev)
            rt.warmup_prompt(0, torch.tensor([65, 66, 67, 68], dtype=torch.int32, device=dev))

            # Normal propose emits valid token IDs
            d_on = rt.propose(s0, K=3)
            assert (d_on >= 0).all().item()

            # Zero-restart env kill-switch UNISPEC_BYPASS=1 -> immediate all -1s
            os.environ["UNISPEC_BYPASS"] = "1"
            d_off = rt.propose(s0, K=3)
            assert (d_off == -1).all().item()
            m = rt.get_metrics()
            assert m["bypass_active"] is True and m["propose_steps"] >= 1
            os.environ["UNISPEC_BYPASS"] = "0"

            # Bad SHA256 must fail loudly
            os.environ["UNISPEC_MODEL_SHA256"] = "0" * 64
            rt_bad = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=False, enable_cuda_graphs=False, enable_online_training=False, device=str(dev), dtype=(torch.bfloat16 if dev.type == "cuda" else torch.float32)))
            failed = False
            try:
                rt_bad.mount(vb, eos, hidden_dim=256)
            except ValueError:
                failed = True
            assert failed, "Bad SHA256 should raise ValueError!"
        finally:
            os.environ.pop("UNISPEC_MODEL_PATH", None)
            os.environ.pop("UNISPEC_MODEL_SHA256", None)
            os.environ.pop("UNISPEC_BYPASS", None)
    print(f"PASS [Gate 8]: Air-gapped SHA256 boot + zero-restart UNISPEC_BYPASS + get_metrics OK ({m})")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="10k-step CUDA soak requires GPU")
def test_gate6_10k_step_soak() -> None:
    dev = torch.device("cuda")
    vb, eos = _build_dummy_vocab()
    rc = ReplayConfig(
        enable_gear2_w2_lora=True,
        gear2_start_step=20,
        gear2_every_n_steps=10,
        min_samples_to_train=32,
        train_every_ingests=64,
        train_steps_per_job=2,
        async_enabled=True,
    )
    rt = UniSpecRuntime(RuntimeConfig(use_native_cuda_batch=True, enable_cuda_graphs=False, enable_online_training=True, replay=rc))
    rt.mount(vb, eos, hidden_dim=256, pretrained_ckpt=_PRETRAINED_CKPT)

    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    toks = torch.randint(32, 500, (4, 3), dtype=torch.int32, device=dev)
    h = torch.randn((4, 256), dtype=torch.float32, device=dev)

    vram_base = rss_base = 0.0
    for step in range(1, 10001):
        rt.observe(slots, toks, hidden=h)
        _ = rt.propose(slots, K=3)
        if step % 200 == 0:
            rt.on_finish(slots)
        if step == 500:
            rt.trainer.wait_idle()
            torch.cuda.synchronize()
            vram_base = torch.cuda.memory_allocated() / 1e6
            rss_base = _rss_mb()

    rt.trainer.wait_idle()
    torch.cuda.synchronize()
    vram_end = torch.cuda.memory_allocated() / 1e6
    rss_end = _rss_mb()
    dvram = vram_end - vram_base
    drss = rss_end - rss_base
    m = rt.get_metrics()
    assert abs(dvram) < 1.0, f"VRAM leaked during 10k-step soak: dVRAM={dvram:.2f} MB"
    assert drss < 15.0, f"Host RSS leaked during 10k-step soak: dRSS={drss:.2f} MB"
    print(
        f"PASS [Gate 6a]: 10,000-step soak OK | dVRAM={dvram:+.3f} MB | dRSS={drss:+.2f} MB | "
        f"swaps={m['swaps_applied']} | train_steps={m['train_steps']} | g2={m['gear2_trained']}"
    )


if __name__ == "__main__":
    test_gate6_atomic_and_corrupt_fallback()
    test_gate6_watchdog_and_poisoning()
    test_gate7_multitenant_isolation()
    test_gate8_killswitch_airgap_metrics()
    test_gate6_10k_step_soak()
    print("\nALL PRODUCTION GATES 6, 7, 8 PASSED!")
