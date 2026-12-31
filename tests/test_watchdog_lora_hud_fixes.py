"""Adversarial regression tests for UniSpec report items #1b, #2/#3, #4, #5, and #8a.

Covers:
  - Items #2/#3: Cold-baseline-relative poisoning watchdog (Yeasah's Qwen3.5/Ornith trace:
    baseline=0.106, alpha_ema=0.079..0.085 over 100 swaps -> 0 spurious reverts, while
    real collapse alpha_ema=0.01, warm regression, and NaN/Inf still trigger rollback).
  - Item #1b: Training cadence (`train_every_n_steps` / `UNISPEC_TRAIN_EVERY_N`) and
    automatic small-SM GPU throttling (e.g. 36-SM 5060 Ti) without slowing unit tests.
  - Item #4: v2 mount tokenizer `revision=` propagation (`tokenizer_revision` + `revision` fallback).
  - Item #5: vLLM 0.35 MRv2 `runner.lora_state` extraction (`lora_requests` + `lora_ids` via
    `idx_mapping_np`), strict-mode non-tenant LoRA keying (`chatcmpl-...` -> `lora=<id>`),
    and per-LoRA adapter persistence/reload in `adapter_cache_dir` (including path-traversal guard).
  - Item #8a: HUD `k_active`, `alpha_ema`, and `tau_est` reflect real configured K and measured acceptance.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unispec.runtime import (
    Core1DS2Config,
    ReplayConfig,
    RuntimeConfig,
    UniSpecRuntime,
    format_adapter_key,
)
from unispec.vllm_plugin import extract_vllm_lora_ids


def _dummy_vocab(n: int = 128) -> tuple[list[bytes], list[int]]:
    vb = [bytes([i]) if i < 64 else f"t{i}".encode("utf-8") for i in range(n)]
    vb[0] = b"\xff<eos>"
    return vb, [0]


def _make_runtime(
    *,
    device: str = "cpu",
    eager_capture_k: int = 3,
    adapter_cache_dir: str | None = None,
    trusted_team_mode: bool = False,
    replay_overrides: dict | None = None,
    enable_online_training: bool = True,
) -> UniSpecRuntime:
    r_kwargs = dict(
        fifo_cap=64,
        reservoir_cap=16,
        batch_size=4,
        min_samples_to_train=4,
        train_every_ingests=4,
        train_steps_per_job=2,
        min_decode_steps_between_trains=1,
        enable_gear2_w2_lora=False,
        async_enabled=(device == "cuda"),
    )
    if replay_overrides:
        r_kwargs.update(replay_overrides)
    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=32, n_layers=1, byte_head_dim=16, bridge_bottleneck=16, use_fp8_embed=False),
        replay=ReplayConfig(**r_kwargs),
        max_slots=16,
        eager_capture_k=eager_capture_k,
        adapter_cache_dir=adapter_cache_dir,
        trusted_team_mode=trusted_team_mode,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_online_training=enable_online_training,
        enable_poisoning_watchdog=True,
        device=device,
        dtype=torch.float32,
    )
    rt = UniSpecRuntime(cfg)
    vb, eos = _dummy_vocab()
    rt.mount(vb, eos, hidden_dim=16)
    return rt


def test_watchdog_yeasah_cold_trace_zero_spurious_reverts_and_real_collapse_rolls_back() -> None:
    """Items #2 & #3: Repro Yeasah's exact cold trace (baseline=0.106, alpha_ema=0.079..0.085)
    over 100 swaps -> 0 spurious reverts + climbing; real collapse (0.01 / NaN / warm drop) still reverts."""
    rt = _make_runtime(device="cpu")
    assert rt.trainer is not None
    tr = rt.trainer

    # Warmup swaps 0..9 around cold baseline ~0.106
    for sw in range(10):
        tr._swaps_applied = sw
        assert tr.check_poisoning_watchdog(0.106) is False
    assert tr.watchdog_resets == 0

    # Simulate 100 swaps with alpha_ema fluctuating in Yeasah's 0.032..0.110 real prose variance band
    # (including sharp transient dips to 0.032) -> 0 spurious reverts!
    trace_vals = [0.095, 0.088, 0.043, 0.066, 0.105, 0.092, 0.032, 0.098, 0.072, 0.104] * 10
    for i, a_val in enumerate(trace_vals):
        tr._swaps_applied = 10 + i
        rolled = tr.check_poisoning_watchdog(a_val)
        assert rolled is False, f"Spurious watchdog revert at swap {10 + i} with alpha_ema={a_val:.3f}"
    assert tr.watchdog_resets == 0

    # Now adapter climbs naturally from 0.085 -> 0.45 and stabilizes -> still 0 reverts
    for i in range(30):
        tr._swaps_applied = 110 + i
        a_val = 0.085 + (0.45 - 0.085) * (i / 29.0)
        assert tr.check_poisoning_watchdog(a_val) is False
    for i in range(60):
        tr._swaps_applied = 140 + i
        assert tr.check_poisoning_watchdog(0.45) is False
    assert tr.watchdog_resets == 0
    assert tr._alpha_baseline_ema is not None and tr._alpha_baseline_ema > 0.40

    # Single transient dip from 0.45 -> 0.12 must NOT immediately trigger false rollback
    tr._swaps_applied = 201
    assert tr.check_poisoning_watchdog(0.12) is False
    assert tr.watchdog_resets == 0

    # Sustained warm poisoning collapse (0.45 -> 0.12 persisted across swaps) -> MUST rollback!
    reverted_warm = False
    for j in range(10):
        tr._swaps_applied = 202 + j
        if tr.check_poisoning_watchdog(0.12):
            reverted_warm = True
            break
    assert reverted_warm is True
    assert tr.watchdog_resets == 1
    assert tr._poison_cooldown_steps > 0

    # Separate fresh cold trainer: catastrophic collapse alpha_ema=0.01 -> MUST rollback immediately!
    rt2 = _make_runtime(device="cpu")
    assert rt2.trainer is not None
    tr2 = rt2.trainer
    for sw in range(10):
        tr2._swaps_applied = sw
        assert tr2.check_poisoning_watchdog(0.106) is False
    tr2._swaps_applied = 12
    assert tr2.check_poisoning_watchdog(0.01) is True
    assert tr2.watchdog_resets == 1

    # Adversarial NaN / Inf alpha_ema -> MUST rollback immediately even at swap 0!
    rt3 = _make_runtime(device="cpu")
    assert rt3.trainer is not None
    rt3.trainer._swaps_applied = 0
    assert rt3.trainer.check_poisoning_watchdog(float("nan")) is True
    assert rt3.trainer.watchdog_resets == 1
    assert rt3.trainer.check_poisoning_watchdog(float("inf")) is True
    assert rt3.trainer.watchdog_resets == 2

    # alpha_ema preserves 0.95 smooth contract (single zero step does not collapse K=0) and resets cleanly
    s0 = torch.tensor([0], dtype=torch.int32)
    rt3.observe(s0, torch.tensor([[10, 11]], dtype=torch.int32), accepted_mask=torch.tensor([0.0]), hidden=torch.randn(1, 16))
    assert float(rt3.alpha_ema.item()) == pytest.approx(0.95, abs=1e-5)
    assert int(rt3.alpha_ema_obs_count.item()) == 1
    rt3.reset_all_state()
    assert int(rt3.alpha_ema_obs_count.item()) == 0
    assert float(rt3.alpha_ema.item()) == pytest.approx(1.0, abs=1e-6)

    rt.close()
    rt2.close()
    rt3.close()


def test_training_cadence_and_small_sm_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Item #1b: Verify `train_every_n_steps`, `UNISPEC_TRAIN_EVERY_N`, and 36-SM auto cadence."""
    # 1. Explicit `train_every_n_steps=20`
    rt = _make_runtime(
        device="cpu",
        replay_overrides={"train_every_n_steps": 20, "train_every_ingests": 1, "min_decode_steps_between_trains": 1},
    )
    assert rt.trainer is not None
    tr = rt.trainer
    tr._total_ingested_cpu = 100
    tr._ingests_since_train = 100
    tr._decode_steps_since_train = 19
    assert tr.maybe_trigger_train(force_sync=False, batch_size=1) is False
    min_d, _ = tr._effective_cadence_and_steps(batch_size=1)
    assert min_d == 20
    rt.close()

    # 2. Env var `UNISPEC_TRAIN_EVERY_N=16`
    monkeypatch.setenv("UNISPEC_TRAIN_EVERY_N", "16")
    rt_env = _make_runtime(
        device="cpu",
        replay_overrides={"train_every_n_steps": 0, "min_decode_steps_between_trains": 4},
    )
    assert rt_env.trainer is not None
    min_d_env, _ = rt_env.trainer._effective_cadence_and_steps(batch_size=1)
    assert min_d_env == 16
    rt_env.close()
    monkeypatch.delenv("UNISPEC_TRAIN_EVERY_N", raising=False)

    # 3. Simulated 36-SM card (RTX 5060 Ti) with default cadence -> auto throttles; test overrides stay fast
    rt_sm = _make_runtime(
        device="cpu",
        replay_overrides={"min_decode_steps_between_trains": 8, "train_steps_per_job": 16, "train_every_n_steps": 0},
    )
    assert rt_sm.trainer is not None
    rt_sm.trainer._gpu_sm_count = 36
    rt_sm.trainer._train_steps_done = 0
    assert rt_sm.trainer._effective_cadence_and_steps(batch_size=1) == (16, 4)
    rt_sm.trainer._train_steps_done = 150
    assert rt_sm.trainer._effective_cadence_and_steps(batch_size=1) == (32, 2)
    # Explicit unit-test override (`min_decode_steps_between_trains=1`) is NOT slowed down
    rt_sm.trainer.cfg.min_decode_steps_between_trains = 1
    assert rt_sm.trainer._effective_cadence_and_steps(batch_size=1) == (1, 16)
    rt_sm.close()


def test_v2_mount_tokenizer_revision_passed_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Item #4: v2 mount loads tokenizer with `tokenizer_revision`, falling back to `model_cfg.revision`."""
    from unispec.vllm_plugin import _make_base_speculator_subclass

    calls: list[tuple[tuple, dict]] = []

    class _FakeTok:
        vocab_size = 64

        def convert_ids_to_tokens(self, ids):
            return [f"t{i}" for i in ids]

        def decode(self, ids, skip_special_tokens=False):
            return "a"

        def get_vocab(self):
            return {f"t{i}": i for i in range(64)}

    def _fake_from_pretrained(*args, **kwargs):
        calls.append((args, dict(kwargs)))
        return _FakeTok()

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(_fake_from_pretrained))

    cls = _make_base_speculator_subclass()
    spec = cls.__new__(cls)
    spec.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="org/Qwen3.5-9B-EXL3",
            tokenizer="org/Qwen3.5-9B-EXL3",
            tokenizer_revision="4.00bpw",
            revision="main",
        )
    )
    tok1, _ = spec._resolve_tokenizer_for_vllm_config()
    assert isinstance(tok1, _FakeTok)
    assert calls[-1][1].get("revision") == "4.00bpw"

    # Fallback to `model_cfg.revision` when `tokenizer_revision` is None
    spec.vllm_config.model_config.tokenizer_revision = None
    spec.vllm_config.model_config.revision = "3.50bpw"
    tok2, _ = spec._resolve_tokenizer_for_vllm_config()
    assert isinstance(tok2, _FakeTok)
    assert calls[-1][1].get("revision") == "3.50bpw"


def test_vllm_mrv2_lora_extraction_keying_and_persistence(tmp_path: Path) -> None:
    """Item #5: vLLM 0.35 MRv2 `runner.lora_state` extraction, strict non-tenant keying, and per-LoRA persistence."""
    rids = ["chatcmpl-aaa", "chatcmpl-bbb", "chatcmpl-ccc", "chatcmpl-ddd"]

    # 1a. `runner.lora_state.lora_requests` (dict req_id -> LoRARequest)
    runner_ls_reqs = SimpleNamespace(
        lora_state=SimpleNamespace(
            lora_requests={
                "chatcmpl-aaa": SimpleNamespace(lora_int_id=1, lora_name="swift"),
                "chatcmpl-ccc": SimpleNamespace(lora_int_id=2, lora_name="cyber"),
            },
            lora_ids=np.array([1, 0, 2, 0], dtype=np.int32),
        )
    )
    assert extract_vllm_lora_ids(SimpleNamespace(), rids, runner=runner_ls_reqs) == [
        "swift",
        None,
        "cyber",
        None,
    ]

    # 1b. `runner.lora_state.lora_ids` indexed via `input_batch.idx_mapping_np` when `lora_requests` lacks entry
    # Slot 5 -> lora 2 ("cyber"), Slot 2 -> lora 7 (unnamed -> "lora:7"), Slot 0 -> base (0), Slot 3 -> lora 1 ("swift")
    lora_ids_slots = np.array([0, 0, 7, 1, 0, 2], dtype=np.int32)
    runner_ls_ids = SimpleNamespace(
        lora_state=SimpleNamespace(
            lora_requests={"other-req": SimpleNamespace(lora_int_id=2, lora_name="cyber")},
            lora_ids=SimpleNamespace(np=lora_ids_slots),
        )
    )
    ib_mapped = SimpleNamespace(idx_mapping_np=np.array([5, 2, 0, 3], dtype=np.int32))
    assert extract_vllm_lora_ids(ib_mapped, rids, runner=runner_ls_ids) == [
        "cyber",
        "lora:7",
        None,
        "lora:1",
    ]

    # 1c. Adversarial: CUDA tensor in `lora_state.lora_ids` must NOT sync or raise
    if torch.cuda.is_available():
        runner_cuda = SimpleNamespace(
            lora_state=SimpleNamespace(
                lora_requests={},
                lora_ids=torch.tensor([1, 2, 3, 4], device="cuda", dtype=torch.int32),
            )
        )
        assert extract_vllm_lora_ids(SimpleNamespace(), rids, runner=runner_cuda) is None

    # 2. Strict-mode non-tenant keying: ephemeral request IDs share `lora=<id>`, real tenants stay isolated!
    assert format_adapter_key("chatcmpl-8f3a1b2c", "swift", tenant_isolation_mode="request_local") == "lora=swift"
    assert format_adapter_key("cmpl-deadbeef", "swift", tenant_isolation_mode="request_local") == "lora=swift"
    assert format_adapter_key("550e8400-e29b-41d4-a716-446655440000", "cyber", tenant_isolation_mode="request_local") == "lora=cyber"
    # Real tenants / sessions remain strictly isolated!
    assert format_adapter_key("alice", "swift", tenant_isolation_mode="request_local") == "tenant=alice::lora=swift"
    assert format_adapter_key("bob", "swift", tenant_isolation_mode="request_local") == "tenant=bob::lora=swift"
    assert format_adapter_key("org-acme", "swift", tenant_isolation_mode="request_local") == "tenant=org-acme::lora=swift"
    # Base model without tenant still returns None
    assert format_adapter_key("chatcmpl-8f3a1b2c", None, tenant_isolation_mode="request_local") is None

    # 3. Per-LoRA adapter persistence across `close()` and fresh startup
    cache_dir = str(tmp_path / "adapters")
    rt1 = _make_runtime(device="cpu", adapter_cache_dir=cache_dir, trusted_team_mode=False)
    assert rt1.trainer is not None
    for slot_i, lid, base_tok in ((0, "swift", 10), (1, "cyber", 50)):
        rt1.bind_slot_tenant(slot_i, f"chatcmpl-req-{slot_i}")
        rt1.bind_slot_lora(slot_i, lid)
        assert rt1.resolve_slot_adapter_key(slot_i) == f"lora={lid}"
        s_t = torch.tensor([slot_i], dtype=torch.int32)
        for st in range(6):
            rt1.observe(
                s_t,
                torch.tensor([[base_tok + st, base_tok + st + 1]], dtype=torch.int32),
                hidden=torch.randn(1, 16),
            )
        rt1.trainer.train_ready_adapters(force_sync=True)

    w_swift_orig = rt1.trainer.get_adapter_weights_snapshot("lora=swift")["w_res"].clone()
    w_cyber_orig = rt1.trainer.get_adapter_weights_snapshot("lora=cyber")["w_res"].clone()
    assert float(w_swift_orig.abs().sum().item()) > 0.0
    assert float(w_cyber_orig.abs().sum().item()) > 0.0
    assert not torch.allclose(w_swift_orig, w_cyber_orig)

    # Clean shutdown persists base + ALL per-LoRA adapters into `adapter_cache_dir`
    rt1.close()
    st_files = list(Path(cache_dir).glob("*.safetensors"))
    man_files = list(Path(cache_dir).glob("*__bank_manifest.json"))
    assert len(st_files) >= 3, f"Expected base + 2 LoRA .safetensors files, got {st_files}"
    assert len(man_files) == 1

    # Adversarial: inject path-traversal entry into manifest -> must be ignored cleanly on load
    man_data = json.loads(man_files[0].read_text(encoding="utf-8"))
    man_data["adapters"]["lora=evil"] = "../escape.safetensors"
    man_files[0].write_text(json.dumps(man_data), encoding="utf-8")

    # Fresh runtime pointing at same `adapter_cache_dir` reloads BOTH per-LoRA adapters!
    rt2 = _make_runtime(device="cpu", adapter_cache_dir=cache_dir, trusted_team_mode=False)
    assert rt2.trainer is not None
    stats2 = rt2.trainer.get_adapter_bank_stats()
    assert "lora=swift" in stats2["cached_adapter_keys"]
    assert "lora=cyber" in stats2["cached_adapter_keys"]
    assert "lora=evil" not in stats2["cached_adapter_keys"]
    assert torch.allclose(rt2.trainer.get_adapter_weights_snapshot("lora=swift")["w_res"], w_swift_orig, atol=1e-6)
    assert torch.allclose(rt2.trainer.get_adapter_weights_snapshot("lora=cyber")["w_res"], w_cyber_orig, atol=1e-6)
    rt2.close()


def test_hud_stats_report_real_k_alpha_and_tau(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item #8a: On K=3 engine with ~0.10 acceptance, HUD reports k_active=3, real alpha_ema, and real tau_est (not 5 / 1.0 / 6.0)."""
    hud_file = tmp_path / "hud.json"
    monkeypatch.setenv("UNISPEC_HUD_STATS_PATH", str(hud_file))
    rt = _make_runtime(device="cpu", eager_capture_k=3, enable_online_training=False)
    s0 = torch.tensor([0], dtype=torch.int32)
    for i in range(100):
        rt.observe(
            s0,
            torch.tensor([[10 + (i % 10), 11 + (i % 10)]], dtype=torch.int32),
            accepted_mask=torch.tensor([[0.10, 0.10]]),
            hidden=torch.randn(1, 16),
        )
        _ = rt.propose(s0, K=3)

    # Zero-sync metrics read must exactly track real alpha_ema (converged near 0.10, NOT stuck at 1.0!)
    real_alpha = round(float(rt.alpha_ema.item()), 4)
    m_nosync = rt.get_metrics(allow_gpu_sync=False)
    assert m_nosync["alpha_ema"] == pytest.approx(real_alpha, abs=1e-4)
    assert m_nosync["alpha_ema"] < 0.25
    assert rt._hud_last_k == 3

    # Wait briefly for 2 Hz HUD publisher to flush JSON
    deadline = time.monotonic() + 2.5
    while not hud_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert hud_file.exists(), "HUD publisher did not write stats file"
    hud = json.loads(hud_file.read_text(encoding="utf-8"))
    assert hud["k_active"] == 3, f"Expected k_active=3, got {hud['k_active']}"
    assert hud["alpha_ema"] < 0.35, f"HUD alpha_ema stuck at {hud['alpha_ema']}"
    assert 1.0 <= hud["tau_est"] < 2.0, f"HUD tau_est bogus: {hud['tau_est']}"
    rt.close()


def test_sequential_single_lora_zero_churn_per_adapter_watchdog_and_bgru_in_persistence(tmp_path: Path) -> None:
    """Repro Yeasah's 3,840-switch LoRA churn on 36-SM cards + verify per-adapter watchdog isolation & b_gru_in persistence."""
    cache_dir = str(tmp_path / "adapters_churn")
    rt = _make_runtime(
        device="cpu",
        adapter_cache_dir=cache_dir,
        replay_overrides={
            "min_decode_steps_between_trains": 8,
            "train_steps_per_job": 16,
            "train_every_ingests": 8,
            "min_samples_to_train": 16,
            "train_every_n_steps": 0,
        },
    )
    assert rt.trainer is not None and rt.core is not None and rt.core.bridge is not None
    # Simulate 36-SM RTX 5060 Ti auto small-SM cadence (16 warmup / 32 steady-state)
    rt.trainer._gpu_sm_count = 36

    # Run 4 sequential single-LoRA sessions: swift -> cyber -> swift -> cyber (60 steps each)
    s0 = torch.tensor([0], dtype=torch.int32)
    for run_idx, (lid, base_tok, acc_v) in enumerate(
        (("swift", 10, 0.45), ("cyber", 40, 0.11), ("swift", 10, 0.45), ("cyber", 40, 0.11))
    ):
        rt.bind_slot_tenant(0, f"chatcmpl-run-{run_idx}")
        rt.bind_slot_lora(0, lid)
        for step in range(60):
            rt.observe(
                s0,
                torch.tensor([[base_tok + (step % 15), base_tok + ((step + 1) % 15)]], dtype=torch.int32),
                accepted_mask=torch.tensor([acc_v]),
                hidden=torch.randn(1, 16),
                active_sids_cpu=[0],
            )
            _ = rt.propose(s0, K=3, active_sids_cpu=[0])

    stats = rt.trainer.get_adapter_bank_stats()
    # Must be EXACTLY 4 switches (None->swift->cyber->swift->cyber), NEVER hundreds/thousands!
    assert stats["adapter_switches"] == 4, f"LoRA churn regression! Expected 4 switches, got {stats}"
    # Switching from 0.45 swift to 0.11 cyber must NOT cross-contaminate watchdog and cause false reverts
    assert rt.trainer.watchdog_resets == 0, f"Per-adapter watchdog leaked across LoRAs: resets={rt.trainer.watchdog_resets}"
    # Fake switch swaps must NOT inflate _train_swaps_applied
    assert rt.trainer._non_train_swaps >= 4

    # Verify `bridge.h_to_gru_in.weight` (`b_gru_in`) round-trips cleanly through adapter bank persistence
    with torch.no_grad():
        rt.trainer.shadow_bridge.h_to_gru_in.weight.fill_(0.375)
        rt.core.bridge.h_to_gru_in.weight.fill_(0.375)
    rt.close()

    rt2 = _make_runtime(device="cpu", adapter_cache_dir=cache_dir)
    assert rt2.trainer is not None
    snap_cyber = rt2.trainer.get_adapter_weights_snapshot("lora=cyber")
    assert snap_cyber is not None and "b_gru_in" in snap_cyber
    assert torch.allclose(snap_cyber["b_gru_in"], torch.full_like(snap_cyber["b_gru_in"], 0.375), atol=1e-6)
    rt2.close()
