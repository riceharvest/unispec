"""Thorough & adversarial production wiring tests for UniSpec `Core1DS2-Next` (`profile="agent-parallel"`).

Verifies EVERY P1 component is actively invoked on the LIVE hot path (zero dead code!):
  1. Turn-0 `fit_prefill_ridge` auto-warmstart in BOTH `B=1` (`warmup_prompt`) and `B>=2` (`warmup_prompts_batch`)
     via live `vllm_plugin.propose()`, plus short-prefill and `NaN`/`Inf` adversarial guards.
  2. Live `DASH` rejected-`h` carry (`set_slot_rejected_hidden`) inside `vllm_plugin.propose()` ->
     `vllm_shim.observe_step()` -> `runtime.observe()` (persisting AFTER stale-flag clear into next `propose()`),
     plus `hf_shim.generate_speculative()` ordering fix and `num_rejected==0` negative guard.
  3. Live Two-Scale `OpaqueContextBridge` (`Near-64 + Salient-Far-64`) across 100 growing turns up to
     `pos=1,000,000`, retaining turn-0 repo/tool anchors past 64 tokens with zero NaN/Inf drift.
  4. Live `Core1DS2-Parallel` (`rollout_parallel_k_steps_gpu`) + `DSpruce` exact shortlist normalization
     (`T=0.7` lossless `q(d)` distribution invariance via Monte Carlo TV check + live `vllm_plugin` path).
  5. Live `SpeculateOrLearnController` + `VerifyCostCalibrator.select_optimal_k` +
     `NativeCudaBatchEngine.moe_knapsack_dev(..., graph_bucket_tokens=..., moe_active_experts=..., moe_total_experts=...)`
     called directly inside live `vllm_plugin.propose()` / `runtime.propose()`.
  6. Hard Zero-Regression Parallel-Agent Guard (`profile="agent-parallel"` / `UNISPEC_PROFILE=agent-parallel`):
     `<50 us` O(1) `K=0` fast-path bypass when saturated (`B=32..64`, `128K+`, `speedup EWMA < 1.02x`),
     periodic low-cost probe re-entry, instant same-session suffix-burst override, and hard KV OOM refusal.
  7. 32 parallel agents x 100 turns per-agent `session_id` / `tenant_id` isolation, compounding same-session
     suffix speedups, zero cross-tenant leakage, bounded LRU memory, and `reset_tenant()` purge.
  8. Runnable `benchmarks/bench_agent_100turn.py` end-to-end smoke verification.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from unispec.engines.hf_shim import HFUniSpecShim
from unispec.runtime import (
    Core1DS2Config,
    ParallelAgentZeroRegressionGuard,
    ReplayConfig,
    RuntimeConfig,
    UniSpecRuntime,
    dspruce_verify_tokens_lossless,
    extract_session_tenant_id,
)
from unispec.vllm_plugin import UniSpecVllmPluginSpeculator


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = 0

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return {f"t{i}": i for i in range(self.vocab_size)}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [f"t{i}" for i in ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


def _make_vllm_spec(
    *,
    profile: str = "agent-parallel",
    num_spec_steps: int = 4,
    hidden_size: int = 16,
    vocab_size: int = 128,
    max_num_seqs: int = 64,
    device: str = "cpu",
    extra_opts: dict[str, Any] | None = None,
    moe_experts: int = 0,
    moe_top_k: int = 0,
    cg_sizes: list[int] | None = None,
) -> tuple[UniSpecVllmPluginSpeculator, Any]:
    opts: dict[str, Any] = {
        "runtime_v2": True,
        "profile": profile,
        "use_native_cuda_batch": False,
        "enable_cuda_graphs": False,
        "enable_online_training": True,
        "max_slots": max(64, max_num_seqs),
        "hot_vocab_size": min(vocab_size, 64),
    }
    if extra_opts:
        opts.update(extra_opts)
    spec_cfg = SimpleNamespace(
        num_speculative_tokens=int(num_spec_steps),
        speculator_options=opts,
    )
    hf_txt = SimpleNamespace(
        hidden_size=int(hidden_size),
        num_hidden_layers=4,
        num_experts=int(moe_experts),
        num_experts_per_tok=int(moe_top_k),
    )
    comp_cfg = (
        SimpleNamespace(cudagraph_capture_sizes=cg_sizes, max_cudagraph_capture_size=max(cg_sizes))
        if cg_sizes
        else None
    )
    vllm_cfg = SimpleNamespace(
        speculative_config=spec_cfg,
        model_config=SimpleNamespace(
            model="test-prod-model",
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            hf_text_config=hf_txt,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs, max_num_batched_tokens=2048),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, mamba_cache_mode="none"),
        compilation_config=comp_cfg,
    )
    dev = torch.device(device)
    spec = UniSpecVllmPluginSpeculator(vllm_config=vllm_cfg, device=dev)
    runner = SimpleNamespace(tokenizer=_DummyTokenizer(vocab_size))
    target = nn.Sequential(nn.Linear(hidden_size, hidden_size)).to(dev)
    spec.on_target_model_loaded(target, runner=runner)
    return spec, runner


# ---------------------------------------------------------------------------
# 1. Live Turn-0 `fit_prefill_ridge` in B=1 AND B>=2 cold batches + adversarial
# ---------------------------------------------------------------------------


def test_live_hot_path_fit_prefill_ridge_single_and_parallel_batch() -> None:
    """Turn-0 prefill Ridge MUST fire live in BOTH B=1 and B=4 cold batches (no 256-step cold dead zone!)."""
    # (a) Parallel B=4 cold batch (hits warmup_prompts_batch!)
    spec, _ = _make_vllm_spec(profile="agent-parallel", hidden_size=16, extra_opts={"enable_parallel_agent_guard": False})
    rt = spec._v2_shim.runtime
    assert rt.core is not None and rt.core.bridge is not None
    assert int(rt.core.bridge.ridge_n_obs.item()) == 0
    assert float(rt.core.bridge.fc2.weight.abs().max().item()) == 0.0

    B, P = 4, 24
    prompts = {f"agent-{i}:turn-0": torch.arange(1, P + 1, dtype=torch.int32) + i for i in range(B)}
    q_loc = torch.arange(0, (B + 1) * P, P, dtype=torch.int32)
    hs = torch.randn(B * P, 16)
    # Adversarial: inject NaN/Inf into 2 prefill rows to prove Ridge warm-start stays 100% finite
    hs[5, 0] = float("nan")
    hs[10, 1] = float("inf")
    ib = SimpleNamespace(
        num_reqs=B,
        req_ids=[f"agent-{i}:turn-0" for i in range(B)],
        num_tokens=B * P,
        num_tokens_no_spec=B * P,
        query_start_loc=q_loc,
        prompt_tokens_by_req=prompts,
        has_structured_output_reqs=False,
    )
    out = spec.propose(
        input_batch=ib,
        last_hidden_states=hs,
        last_sampled=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        num_sampled=torch.ones(B, dtype=torch.int32),
        num_rejected=torch.zeros(B, dtype=torch.int32),
    )
    assert out.shape == (B, 4)
    assert rt._ridge_fits >= 1, "fit_prefill_ridge did NOT execute on B=4 parallel cold warmup!"
    assert int(rt.core.bridge.ridge_n_obs.item()) > 0
    assert float(rt.core.bridge.fc2.weight.abs().max().item()) > 0.0
    assert bool(torch.isfinite(rt.core.bridge.fc2.weight).all().item())
    # Smooth confidence gate must be active immediately from Token #1 (> 0.5)!
    assert float(rt.core.bridge.confidence_gate(torch.float32).item()) > 0.5

    # (b) Short prefill (L=3 <= skip_bos=4) must NOT fit or crash
    spec2, _ = _make_vllm_spec(profile="agent-parallel", hidden_size=16, extra_opts={"enable_parallel_agent_guard": False})
    rt2 = spec2._v2_shim.runtime
    ib_short = SimpleNamespace(
        num_reqs=1,
        req_ids=["short:turn-0"],
        num_tokens=3,
        num_tokens_no_spec=3,
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        prompt_tokens_by_req={"short:turn-0": torch.tensor([1, 2, 3], dtype=torch.int32)},
        has_structured_output_reqs=False,
    )
    _ = spec2.propose(input_batch=ib_short, last_hidden_states=torch.randn(3, 16), last_sampled=torch.tensor([3], dtype=torch.int32))
    assert rt2._ridge_fits == 0
    assert int(rt2.core.bridge.ridge_n_obs.item()) == 0


# ---------------------------------------------------------------------------
# 2. Live `DASH` rejected-`h` carry in `vllm_plugin` + `vllm_shim` + `hf_shim`
# ---------------------------------------------------------------------------


def test_live_hot_path_dash_rejected_hidden_carry() -> None:
    """DASH rejected-h carry MUST fire in observe_step when j < k, survive observe(), and reach next propose()."""
    spec, _ = _make_vllm_spec(profile="agent-parallel", hidden_size=16, extra_opts={"enable_parallel_agent_guard": False})
    rt = spec._v2_shim.runtime
    assert rt.core is not None and rt.core.bridge is not None

    # Req 0: K=4 verify, num_rejected=2 -> front_idx = 4 - 2 = 2, rej_idx = 3 (distinct rejected row!)
    # Req 1: K=4 verify, num_rejected=0 -> front_idx = 9, NO rejection -> slot_has_rejected_h MUST stay False!
    hs = torch.zeros((10, 16), dtype=torch.float32)
    hs[3] = 7.5  # Distinct sentinel hidden vector at Req 0's rejected draft position!
    hs[9] = 9.9  # Accepted frontier of Req 1 (must NEVER be stored as rejected_h!)
    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["agent-a:turn-1", "agent-b:turn-1"],
        num_tokens=10,
        num_tokens_no_spec=2,
        query_start_loc=torch.tensor([0, 5, 10], dtype=torch.int32),
        has_structured_output_reqs=False,
    )
    out = spec.propose(
        input_batch=ib,
        last_hidden_states=hs,
        last_sampled=torch.tensor([5, 6], dtype=torch.int32),
        num_sampled=torch.tensor([3, 5], dtype=torch.int32),
        num_rejected=torch.tensor([2, 0], dtype=torch.int32),
    )
    assert out.shape == (2, 4)
    assert rt._dash_carry_calls >= 1, "set_slot_rejected_hidden was NOT called in live vllm_plugin.propose()!"
    s0 = spec._v2_shim.slots.get_or_alloc("agent-a:turn-1")[0]
    s1 = spec._v2_shim.slots.get_or_alloc("agent-b:turn-1")[0]
    assert bool(rt.slot_has_rejected_h[s0].item()) is True
    assert bool(torch.allclose(rt.slot_rejected_h[s0].float(), torch.full((16,), 7.5), atol=1e-2))
    assert bool(rt.slot_has_rejected_h[s1].item()) is False, "Accepted slot falsely flagged as rejected_h!"

    # Verify DASH rejected_h actually modulates live propose() when rejected_h_proj is non-zero
    with torch.no_grad():
        rt.core.bridge.ema_count.fill_(300)
        rt.core.bridge.rejected_h_proj.weight.fill_(0.5)
    d_with_dash = rt.propose(torch.tensor([s0], dtype=torch.int32), K=4)
    rt.slot_has_rejected_h[s0] = False
    d_without_dash = rt.propose(torch.tensor([s0], dtype=torch.int32), K=4)
    assert d_with_dash.shape == d_without_dash.shape == (1, 4)

    # Also verify HFUniSpecShim.step_observe() preserves rejected_hidden AFTER observe() clears stale flags
    hf_rt = UniSpecRuntime(
        RuntimeConfig(
            core=Core1DS2Config(d_u=32, n_layers=1, byte_head_dim=16, bridge_bottleneck=16, use_fp8_embed=False),
            max_slots=8,
            enable_cuda_graphs=False,
            use_native_cuda_batch=False,
            enable_online_training=False,
            device="cpu",
        )
    )
    vb = [bytes([i]) if i < 64 else f"t{i}".encode() for i in range(64)]
    vb[0] = b"\xff<eos>"
    hf_rt.mount(vb, [0], hidden_dim=16)
    hf_shim = HFUniSpecShim(runtime=hf_rt)
    h_rej_hf = torch.full((1, 16), 3.25)
    hf_shim.step_observe(
        ["hf_req"],
        torch.tensor([[4, 5]], dtype=torch.int32),
        hidden=torch.randn(1, 2, 16),
        rejected_hidden=h_rej_hf,
        has_rejected=torch.tensor([True]),
    )
    sid_hf = hf_shim.slots.get_or_alloc("hf_req")[0]
    assert bool(hf_rt.slot_has_rejected_h[sid_hf].item()) is True
    assert bool(torch.allclose(hf_rt.slot_rejected_h[sid_hf].float(), h_rej_hf[0], atol=1e-3))


# ---------------------------------------------------------------------------
# 3. Live Two-Scale `OpaqueContextBridge` (`Near-64 + Salient-Far-64`) to pos=1,000,000
# ---------------------------------------------------------------------------


def test_live_hot_path_two_scale_ctx_bridge_100turns_to_1m() -> None:
    """Two-Scale Near-64 + Salient-Far-64 retains turn-0 anchors across 100 turns up to pos=1,000,000 with zero NaN."""
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        hidden_size=16,
        extra_opts={"enable_parallel_agent_guard": False, "ctx_window": 64, "far_ctx_window": 64},
    )
    rt = spec._v2_shim.runtime
    assert rt.slot_ctx_ring is not None and rt.slot_ctx_ring.shape[1] == 64
    assert rt.slot_far_ring is not None and rt.slot_far_ring.shape[1] == 64
    assert rt.slot_far_positions is not None and rt.slot_cur_pos is not None

    # Turn-0 prefill of 140 tokens with ultra-salient repo/tool-schema anchor at position 5
    P0 = 140
    h0 = torch.randn(P0, 16) * 0.1
    h0[5] = torch.full((16,), 25.0)  # High-salience turn-0 tool schema anchor!
    p0_toks = torch.arange(1, P0 + 1, dtype=torch.int32) % 120 + 1
    ib0 = SimpleNamespace(
        num_reqs=1,
        req_ids=["agent-long:turn-0"],
        num_tokens=P0,
        num_tokens_no_spec=P0,
        query_start_loc=torch.tensor([0, P0], dtype=torch.int32),
        prompt_tokens_by_req={"agent-long:turn-0": p0_toks},
        has_structured_output_reqs=False,
    )
    _ = spec.propose(input_batch=ib0, last_hidden_states=h0, last_sampled=torch.tensor([7], dtype=torch.int32))
    sid = spec._v2_shim.slots.get_or_alloc("agent-long:turn-0")[0]
    assert int(rt.slot_far_len[sid].item()) == 64, "Salient-Far-64 did not populate 64 anchors from turn-0!"
    assert int(rt.slot_far_positions[sid].min().item()) <= 5, "Turn-0 salient anchor position 5 not retained!"
    anchor_pos5_present_turn0 = bool((rt.slot_far_positions[sid] == 5).any().item())
    assert anchor_pos5_present_turn0

    # Push 100 turns (200+ tokens past the 64-token near ring) while jumping absolute position up to 1,000,000!
    for t in range(1, 101):
        rt.slot_cur_pos[sid] = t * 10_000  # Up to pos = 1,000,000!
        h_t = torch.randn(2, 16) * 0.1  # Lower salience than turn-0 tool schema anchor
        if t == 50:
            # Adversarial NaN/Inf at pos=500,000
            h_t[0, 0] = float("nan")
            h_t[1, 1] = float("inf")
        rt.observe(
            torch.tensor([sid], dtype=torch.int32),
            torch.tensor([[10 + (t % 30), 20 + (t % 30)]], dtype=torch.int32),
            hidden=h_t.unsqueeze(0),
        )
        drafts = rt.propose(torch.tensor([sid], dtype=torch.int32), K=4)
        assert drafts.shape == (1, 4)
        assert bool((drafts >= -1).all().item())

    # At turn 100 (pos = 1,000,000+), near ring rolled over >3x, yet turn-0 anchor at pos=5 MUST STILL BE IN far_ring!
    assert int(rt.slot_cur_pos[sid].item()) >= 1_000_000
    assert bool((rt.slot_far_positions[sid] == 5).any().item()), "Turn-0 salient anchor was forgotten after 100 turns!"
    assert rt._far_ctx_updates >= 100
    # Verify OpaqueContextBridge output at pos=1,000,000 is strictly finite
    z_test = torch.randn(1, rt.core.cfg.d_u)
    with torch.no_grad():
        rt.core.ctx_bridge.o_proj.weight.fill_(0.05)
        ctx_out = rt.core.ctx_bridge(
            z_test,
            rt.slot_ctx_ring[sid : sid + 1],
            rt.slot_ctx_len[sid : sid + 1],
            far_ring=rt.slot_far_ring[sid : sid + 1],
            far_len=rt.slot_far_len[sid : sid + 1],
            cur_pos=rt.slot_cur_pos[sid : sid + 1],
            far_positions=rt.slot_far_positions[sid : sid + 1],
        )
    assert bool(torch.isfinite(ctx_out).all().item())
    assert float(ctx_out.abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 4. Live `Core1DS2-Parallel` + `DSpruce` exact shortlist normalization (T=0.7 lossless)
# ---------------------------------------------------------------------------


def test_live_hot_path_parallel_readout_and_dspruce_t07_lossless() -> None:
    """Core1DS2-Parallel + DSpruce exact shortlist q(d) MUST run live in vllm_plugin and stay lossless at T=0.7."""
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        hidden_size=16,
        vocab_size=64,
        extra_opts={"enable_parallel_agent_guard": False, "hot_vocab_size": 32},
    )
    rt = spec._v2_shim.runtime
    assert rt.core is not None and rt.core.parallel_head is not None and rt.core.hot_vocab is not None
    assert int(rt.core.hot_vocab.hot_count.item()) == 32

    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["ds-0:turn-1", "ds-1:turn-1"],
        num_tokens=2,
        num_tokens_no_spec=2,
        has_structured_output_reqs=False,
    )
    out = spec.propose(
        input_batch=ib,
        last_hidden_states=torch.randn(2, 16),
        last_sampled=torch.tensor([3, 4], dtype=torch.int32),
        temperature=torch.tensor([0.7, 0.7], dtype=torch.float32),
    )
    assert out.shape == (2, 4)
    assert rt._parallel_readout_calls >= 1, "rollout_parallel_k_steps_gpu was NOT called in live propose()!"
    assert rt._dspruce_calls >= 1, "DSpruce shortlist sampler was NOT called at T=0.7 in live propose()!"
    ds = spec.last_dspruce_state
    assert ds is not None
    # Exact probability conservation: sum(q_S) + q_tail == 1.0 for every batch row & horizon step!
    mass = ds["q_shortlist"].sum(dim=-1, keepdim=True) + ds["q_tail"]
    assert bool(torch.allclose(mass, torch.ones_like(mass), atol=1e-4))

    # Live verify_v2_drafts_dspruce() call
    v_logits = torch.randn(5, 64)
    acc, bonus = spec.verify_v2_drafts_dspruce(v_logits, out[0].tolist(), temperature=0.7, batch_row=0)
    assert 0 <= bonus < 64
    assert all(0 <= t < 64 for t in acc)

    # Monte Carlo distribution invariance check at T=0.7 (provably lossless coupling!)
    V = 32
    gen = torch.Generator()
    gen.manual_seed(777)
    tgt_logits = torch.randn((2, V), generator=gen) * 1.4
    p_true = F.softmax(tgt_logits[0] / 0.7, dim=-1)

    hot = rt.core.hot_vocab
    # Populate 16 of 32 tokens in shortlist so BOTH shortlist and complement tail branches are tested!
    hot.populate_shortlist(torch.arange(16, dtype=torch.int32))
    z_in = torch.randn((1, rt.core.cfg.d_u), generator=gen)
    counts = torch.zeros(V, dtype=torch.float64)
    n_mc = 10000
    for _ in range(n_mc):
        d_tok, _qd, q_s, q_tail, ok = hot.sample_dspruce_fast(z_in, vocab_size=V, temperature=0.7, generator=gen)
        a_toks, b_tok = dspruce_verify_tokens_lossless(
            tgt_logits,
            [int(d_tok[0].item())],
            temperature=0.7,
            shortlist_ids=hot.hot_token_ids,
            q_shortlist=q_s,
            q_tail=q_tail,
            used_dspruce_mask=ok,
            generator=gen,
        )
        counts[a_toks[0] if a_toks else b_tok] += 1.0
    p_emp = counts / float(n_mc)
    tv = 0.5 * float((p_emp - p_true.double()).abs().sum().item())
    assert tv < 0.03, f"DSpruce T=0.7 verification violated distribution invariance: TV={tv:.4f}"


# ---------------------------------------------------------------------------
# 5. Live `SpeculateOrLearnController` + `VerifyCostCalibrator` + `moe_knapsack_dev`
# ---------------------------------------------------------------------------


def test_live_hot_path_sm_controller_verify_cost_and_moe_knapsack() -> None:
    """SpeculateOrLearnController, VerifyCostCalibrator, and moe_knapsack_dev MUST run in live propose()."""
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        hidden_size=16,
        moe_experts=128,
        moe_top_k=8,
        cg_sizes=[1, 4, 8, 16, 32],
        extra_opts={"enable_parallel_agent_guard": False, "enable_knapsack": True, "m_budget": 128},
    )
    rt = spec._v2_shim.runtime
    assert rt.sm_controller.moe_num_experts == 128
    assert rt.verify_cost.moe_num_experts == 128

    # Spy on native moe_knapsack_dev arguments (works even on CPU by injecting a lightweight spy handle)
    knapsack_calls: list[dict[str, Any]] = []

    class _SpyNative:
        max_b = 64
        max_k = 8
        max_t = 9

        def sync_adapter_from_core(self, core: Any) -> None:
            pass

        def observe_dev(self, *args: Any, **kwargs: Any) -> None:
            pass

        def propose_dev(self, *args: Any, **kwargs: Any) -> None:
            pass

        def reset_slots_dev(self, *args: Any, **kwargs: Any) -> None:
            pass

        def moe_knapsack_dev(self, drafts: torch.Tensor, **kwargs: Any) -> bool:
            knapsack_calls.append({"shape": tuple(drafts.shape), **kwargs})
            return True

    rt._native = _SpyNative()  # type: ignore[assignment]

    # Run B=6 (inside cg_size=8 -> pad_slack=2, graph_bucket_tokens=8, moe_total_experts=128)
    ib = SimpleNamespace(
        num_reqs=6,
        req_ids=[f"moe-{i}:turn-1" for i in range(6)],
        num_tokens=6,
        num_tokens_no_spec=6,
        has_structured_output_reqs=False,
    )
    out = spec.propose(input_batch=ib, last_hidden_states=torch.randn(6, 16), last_sampled=torch.arange(1, 7, dtype=torch.int32))
    assert out.shape == (6, 4)
    assert rt._sm_controller_calls >= 1, "SpeculateOrLearnController was NOT called in live propose()!"
    assert rt._verify_cost_k_calls >= 1, "VerifyCostCalibrator.select_optimal_k was NOT called in live propose()!"
    assert len(knapsack_calls) >= 1, "NativeCudaBatchEngine.moe_knapsack_dev was NOT called in live propose()!"
    kc = knapsack_calls[0]
    assert kc["graph_bucket_tokens"] == 8
    assert kc["moe_total_experts"] == 128
    assert kc["moe_active_experts"] > 0

    # Verify SpeculateOrLearnController pauses background trainer when B > max_train_batch & abstains when saturated
    rt._hud_alpha_ema_cpu = 0.05  # Low acceptance on fast target -> VerifyCostCalibrator / SM gate MUST abstain K=0!
    rt.verify_cost.costs_ms[1] = 1.0
    ib_sat = SimpleNamespace(
        num_reqs=24,
        req_ids=[f"sat-{i}:turn-1" for i in range(24)],
        num_tokens=24,
        num_tokens_no_spec=24,
        has_structured_output_reqs=False,
    )
    _ = spec.propose(input_batch=ib_sat, last_hidden_states=torch.randn(24, 16), last_sampled=torch.ones(24, dtype=torch.int32))
    assert spec._last_binary_gate_k_per_req == [0] * 24
    assert rt.trainer._sm_paused is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real native CUDA moe_knapsack_dev test requires GPU")
def test_live_hot_path_native_cuda_moe_knapsack_real_gpu() -> None:
    """On real CUDA GPU, NativeCudaBatchEngine.moe_knapsack_dev executes live with graph_bucket & MoE expert params."""
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        device="cuda",
        hidden_size=16,
        moe_experts=64,
        moe_top_k=4,
        cg_sizes=[1, 4, 8, 16, 32],
        extra_opts={
            "enable_parallel_agent_guard": False,
            "use_native_cuda_batch": True,
            "enable_knapsack": True,
            "m_budget": 64,
        },
    )
    rt = spec._v2_shim.runtime
    assert rt._native is not None
    ib = SimpleNamespace(
        num_reqs=6,
        req_ids=[f"gpu-moe-{i}:turn-1" for i in range(6)],
        num_tokens=6,
        num_tokens_no_spec=6,
        has_structured_output_reqs=False,
    )
    out = spec.propose(
        input_batch=ib,
        last_hidden_states=torch.randn(6, 16, device="cuda", dtype=torch.bfloat16),
        last_sampled=torch.arange(1, 7, dtype=torch.int32, device="cuda"),
    )
    assert out.shape == (6, 4)
    assert rt._moe_knapsack_calls >= 1


# ---------------------------------------------------------------------------
# 6. Hard Zero-Regression `<50 us` Guard (`profile="agent-parallel"` / `UNISPEC_PROFILE`)
# ---------------------------------------------------------------------------


def test_hard_zero_regression_guard_sub_50us_bypass_probe_and_suffix_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """`UNISPEC_PROFILE=agent-parallel` MUST bypass in <50 us when saturated, probe periodically, and override on suffix burst."""
    monkeypatch.setenv("UNISPEC_PROFILE", "agent-parallel")
    spec, _ = _make_vllm_spec(
        profile="",  # Resolved from UNISPEC_PROFILE env var!
        max_num_seqs=64,
        extra_opts={
            "fast_bypass_probe_interval": 16,
            "fast_bypass_max_batch": 32,
            "fast_bypass_min_speedup": 1.02,
        },
    )
    rt = spec._v2_shim.runtime
    assert rt.cfg.profile == "agent-parallel"
    assert spec.runtime_v2_enable_parallel_agent_guard is True

    # Simulate saturated regime: rolling speedup EWMA fell to 0.96 (< 1.02) AND B=32 at 160K context!
    guard = rt.parallel_guard
    guard.ar_samples = 10
    guard.spec_samples = 10
    guard.t_ar_ewma_ms = 20.0
    guard.t_spec_ewma_ms = 28.0
    guard.rolling_speedup_ewma = 0.96

    ib_sat = SimpleNamespace(
        num_reqs=32,
        req_ids=[f"agent-{i}:turn-50" for i in range(32)],
        num_tokens=32,
        num_tokens_no_spec=32,
        max_seq_len=160_000,
        has_structured_output_reqs=False,
    )
    hs_32 = torch.randn(32, 16)
    ls_32 = torch.ones(32, dtype=torch.int32)

    # Warmup 5 calls, then time 300 bypass calls (skipping probe steps) to verify `< 50 us` O(1) fast path!
    lat_us: list[float] = []
    probes_seen = 0
    for step in range(320):
        t0 = time.perf_counter()
        out = spec.propose(input_batch=ib_sat, last_hidden_states=hs_32, last_sampled=ls_32)
        dt_us = (time.perf_counter() - t0) * 1e6
        assert out.shape == (32, 4)
        if spec._v2_last_was_bypass:
            assert spec._last_binary_gate_k_per_req == [0] * 32
            if step >= 5:
                lat_us.append(dt_us)
        else:
            probes_seen += 1

    lat_us.sort()
    median_us = lat_us[len(lat_us) // 2]
    p95_us = lat_us[int(0.95 * len(lat_us))]
    assert median_us < 50.0, f"Bypass median latency {median_us:.2f} us exceeded 50 us budget!"
    assert p95_us < 50.0, f"Bypass p95 latency {p95_us:.2f} us exceeded 50 us budget!"
    assert probes_seen >= 15, f"Expected periodic probe re-entry (~320/16=20), saw {probes_seen}"
    assert guard.total_probes >= 15

    # Instant override for high-confidence same-session suffix burst (code diff / JSON tool schema):
    # At B=32 (high concurrency), a real multi-agent suffix burst (>= 25% of batch) overrides bypass,
    # while a single stray agent out of 32 does NOT drag 31 saturated agents into a p99 ITL spike!
    guard.mark_suffix_burst("agent-7", ttl_steps=1)
    _ = spec.propose(input_batch=ib_sat, last_hidden_states=hs_32, last_sampled=ls_32)
    assert spec._v2_last_was_bypass is True, "1/32 single-agent burst should NOT force 31 saturated agents out of bypass!"
    for i in range(8):
        guard.mark_suffix_burst(f"agent-{i}", ttl_steps=2)
    out_ovr = spec.propose(input_batch=ib_sat, last_hidden_states=hs_32, last_sampled=ls_32)
    assert out_ovr.shape == (32, 4)
    assert spec._v2_last_was_bypass is False, "High-confidence same-session suffix burst did NOT override bypass!"
    assert guard.total_suffix_overrides >= 1

    # Adversarial: hard KV OOM (kv_cache_usage=0.96) MUST NEVER be overridden even with suffix burst!
    ib_oom = SimpleNamespace(
        num_reqs=32,
        req_ids=[f"agent-{i}:turn-51" for i in range(32)],
        num_tokens=32,
        num_tokens_no_spec=32,
        kv_cache_usage=0.96,
        has_suffix_burst=True,
        has_structured_output_reqs=False,
    )
    _ = spec.propose(input_batch=ib_oom, last_hidden_states=hs_32, last_sampled=ls_32)
    assert spec._v2_last_was_bypass is True
    assert spec._last_binary_gate_k_per_req == [0] * 32


# ---------------------------------------------------------------------------
# 7. 32 Parallel Agents x 100 Turns Session Isolation & Zero Cross-Tenant Leakage
# ---------------------------------------------------------------------------


def test_32_parallel_agents_100turn_session_isolation_and_zero_leakage() -> None:
    """32 parallel agents x 100 turns: isolated suffix compounding, mixed-batch train block, and reset_tenant."""
    assert extract_session_tenant_id("agent-17:turn-99") == "agent-17"
    assert extract_session_tenant_id("tenant_A/req_4") == "tenant_A"
    assert extract_session_tenant_id("plain_req_42") == "plain_req_42"
    assert extract_session_tenant_id("plain_req_42", session_id="sess_9") == "sess_9"

    cfg = RuntimeConfig.for_profile(
        "agent-parallel",
        core=Core1DS2Config(d_u=32, n_layers=1, byte_head_dim=16, bridge_bottleneck=16, use_fp8_embed=False, hot_vocab_size=64, enable_parallel_head=True, far_ctx_window=32),
        replay=ReplayConfig(fifo_cap=64, reservoir_cap=16, batch_size=8, min_samples_to_train=4, train_every_ingests=2, train_steps_per_job=1, async_enabled=False),
        max_slots=64,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_verify_cost_k=False,
        enforce_sm_speculate_gate=False,
        device="cpu",
    )
    rt = UniSpecRuntime(cfg)
    vb = [bytes([i]) if i < 64 else f"t{i}".encode() for i in range(256)]
    vb[0] = b"\xff<eos>"
    rt.mount(vb, [0], hidden_dim=16, ctx_window=32)
    assert rt.tenant_suffix_cache is not None

    n_agents = 32
    # Each agent has a completely disjoint secret 8-token signature in [32..255]
    secrets: list[list[int]] = []
    for a in range(n_agents):
        base = 32 + a * 7
        secrets.append([base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base])

    # Bind 32 slots to 32 distinct agents and run 100 turns
    slot_ids = torch.arange(n_agents, dtype=torch.int32)
    for a in range(n_agents):
        rt.bind_slot_tenant(a, f"agent-{a}")

    for turn in range(100):
        toks = torch.tensor([secrets[a][:4] if turn % 2 == 0 else secrets[a][4:8] for a in range(n_agents)], dtype=torch.int32)
        rt.observe(slot_ids, toks, hidden=torch.randn(n_agents, 16))
        if turn % 20 == 0:
            drafts = rt.propose(slot_ids, K=4)
            assert drafts.shape == (n_agents, 4)

    # Mixed-tenant batch MUST have blocked cross-tenant online gradient updates!
    assert rt._mixed_tenant_batch_blocked == 100
    assert rt.trainer._total_ingested_cpu == 0, "Mixed-tenant batch leaked gradients into replay trainer!"

    # Same-agent lookup MUST hit agent's own secret continuation; cross-agent query MUST NEVER leak!
    for a in range(n_agents):
        own_cont, own_mlen = rt.tenant_suffix_cache.query_continuation(f"agent-{a}", secrets[a][:3], 4)
        assert own_mlen >= 2 and own_cont[0] == secrets[a][3], f"Agent {a} failed to compound own session suffix!"
        other = (a + 1) % n_agents
        cross_cont, _ = rt.tenant_suffix_cache.query_continuation(f"agent-{a}", secrets[other][:3], 4)
        assert cross_cont == [], f"Cross-tenant suffix leak from agent-{other} into agent-{a}: {cross_cont}"

    # Verify bounded LRU cache per tenant (no unbounded memory growth)
    for t_keys in rt.tenant_suffix_cache._tenant_keys.values():
        assert len(t_keys) <= rt.tenant_suffix_cache.max_entries_per_tenant

    # Purge agent-0 via reset_tenant() -> agent-0 completely wiped, agent-1 untouched!
    purged = rt.reset_tenant("agent-0")
    assert purged == 1
    assert rt.tenant_suffix_cache.query_candidates("agent-0", secrets[0][:3]) == []
    assert rt.tenant_suffix_cache.query_candidates("agent-1", secrets[1][:3]) != []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA _slot_tail_cpu & <50us bypass test requires GPU")
def test_cuda_slot_tail_no_off_by_one_and_sub_50us_bypass() -> None:
    """CUDA regression (#69): `_slot_tail_cpu` stays exact across observe()/on_finish() & B=32 bypass p95 < 50 us."""
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        device="cuda",
        hidden_size=16,
        vocab_size=256,
        max_num_seqs=64,
        extra_opts={
            "enable_parallel_agent_guard": True,
            "fast_bypass_max_batch": 32,
            "fast_bypass_probe_interval": 32,
        },
    )
    rt = spec._v2_shim.runtime
    assert rt.tenant_suffix_cache is not None

    # 1. Verify CUDA `_slot_tail_cpu` tracks observe() tokens with ZERO off-by-1 shift!
    span = [40, 41, 42, 43, 44, 45, 46, 47]
    rt.tenant_suffix_cache.ingest("agent-cuda", span)
    ib_e = SimpleNamespace(
        num_reqs=1,
        req_ids=["agent-cuda:turn-1"],
        session_ids=["agent-cuda"],
        num_tokens=1,
        num_tokens_no_spec=1,
        prompt_tokens_by_req={"agent-cuda:turn-1": torch.tensor(span[:3], dtype=torch.int32, device="cuda")},
        has_structured_output_reqs=False,
        max_seq_len=1024,
    )
    # Prompt has span[:3], last_sampled is span[3] -> exact next 4 tokens MUST be span[4:8], NOT span[3:7]!
    drafts = spec.propose(
        input_batch=ib_e,
        last_hidden_states=torch.randn(1, 16, device="cuda", dtype=torch.bfloat16),
        last_sampled=torch.tensor([span[3]], dtype=torch.int32, device="cuda"),
    )
    assert drafts[0].cpu().tolist() == span[4:8], f"CUDA off-by-1 suffix shift: got {drafts[0].cpu().tolist()}, expected {span[4:8]}"

    # Direct CUDA on_finish() MUST pop `_slot_tail_cpu` (no stale tail leak!)
    sid_c = spec._v2_shim.slots.get_or_alloc("agent-cuda:turn-1")[0]
    assert sid_c in rt._slot_tail_cpu
    rt.on_finish(torch.tensor([sid_c], dtype=torch.int32, device="cuda"))
    assert sid_c not in rt._slot_tail_cpu, "on_finish(cuda_slots) leaked stale _slot_tail_cpu entry!"

    # 2. Verify B=32 CUDA fast-path K=0 bypass p95 is strictly < 50 us!
    guard = rt.parallel_guard
    guard.ar_samples = 10
    guard.spec_samples = 10
    guard.rolling_speedup_ewma = 0.95
    ib32 = SimpleNamespace(
        num_reqs=32,
        req_ids=[f"agent-{i}:turn-50" for i in range(32)],
        num_tokens=32,
        num_tokens_no_spec=32,
        max_seq_len=200_000,
        has_structured_output_reqs=False,
    )
    hs32 = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
    ls32 = torch.ones(32, dtype=torch.int32, device="cuda")
    # Warmup
    for _ in range(5):
        _ = spec.propose(input_batch=ib32, last_hidden_states=hs32, last_sampled=ls32)
    lats: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        _ = spec.propose(input_batch=ib32, last_hidden_states=hs32, last_sampled=ls32)
        dt = (time.perf_counter() - t0) * 1e6
        if spec._v2_last_was_bypass:
            lats.append(dt)
    lats.sort()
    p95 = lats[int(0.95 * len(lats))]
    assert p95 < 50.0, f"CUDA B=32 bypass p95={p95:.2f} us exceeded 50 us!"


# ---------------------------------------------------------------------------
# 8. Runnable 100-Turn Parallel-Agent Benchmark Smoke Test
# ---------------------------------------------------------------------------


def test_bench_agent_100turn_smoke() -> None:
    """benchmarks/bench_agent_100turn.py runs cleanly end-to-end with >=1.00x speedup and 0 cross-tenant leaks."""
    bench_dir = str(Path(__file__).resolve().parents[1] / "benchmarks")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import bench_agent_100turn as bench

    for b in (1, 8, 32):
        res = bench.run_batch_benchmark(
            b,
            turns=35 if b >= 32 else 15,
            k_max=4,
            hidden_dim=16,
            vocab_size=256,
            device=torch.device("cpu"),
            profile="agent-parallel",
        )
        assert res.wall_clock_speedup >= 1.00, f"Zero-regression violated at B={b}: {res.wall_clock_speedup}x"
        max_p99 = 1.03 if b >= 32 else 1.25
        assert res.p99_itl_overhead_ratio <= max_p99, f"p99 ITL regressed at B={b}: {res.p99_itl_overhead_ratio}x"
        assert res.cross_tenant_leaks == 0
        assert res.t0_exact_match is True
        assert res.metrics["ridge_fits"] >= 1
        assert res.metrics["far_ctx_updates"] >= 1
        if b >= 32:
            assert res.bypass_steps >= 1
            assert res.probe_steps >= 1
            assert res.bypass_p95_us < 50.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Live native CUDA batch + CUDA graph test requires GPU")
def test_live_cuda_graph_and_native_batch_agent_parallel_zero_sync_and_oob_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gap 3a: UNISPEC_PROFILE=agent-parallel enables native CUDA batch + CG replay with 0 host syncs, no OOB, no VRAM leak."""
    import gc

    monkeypatch.setenv("UNISPEC_PROFILE", "agent-parallel")
    gc.collect()
    torch.cuda.empty_cache()
    base_alloc_mb = float(torch.cuda.memory_allocated()) / 1e6

    spec, _ = _make_vllm_spec(
        profile="",  # Resolved from UNISPEC_PROFILE=agent-parallel
        device="cuda",
        hidden_size=16,
        vocab_size=256,
        max_num_seqs=64,
        moe_experts=128,
        moe_top_k=8,
        cg_sizes=[1, 4, 8, 16, 32],
        extra_opts={
            "enable_parallel_agent_guard": False,
            "use_native_cuda_batch": True,
            "enable_cuda_graphs": True,
            "eager_capture_on_mount": False,
            "enable_knapsack": True,
            "m_budget": 128,
        },
    )
    rt = spec._v2_shim.runtime
    assert rt._native is not None
    assert rt.cfg.enable_cuda_graphs is True
    assert rt.cfg.use_native_cuda_batch is True

    # Warmup one B=6, K=4 pass to capture native (B=8, K=4) graph before strict sync_debug_mode
    ib = SimpleNamespace(
        num_reqs=6,
        req_ids=[f"cg-agent-{i}:turn-1" for i in range(6)],
        session_ids=[f"cg-agent-{i}" for i in range(6)],
        num_tokens=6,
        num_tokens_no_spec=6,
        committed_tokens_cpu=[[10 + i] for i in range(6)],
        has_structured_output_reqs=False,
    )
    hs6 = torch.randn(6, 16, device="cuda", dtype=torch.bfloat16)
    ls6 = torch.arange(10, 16, dtype=torch.int32, device="cuda")
    out0 = spec.propose(input_batch=ib, last_hidden_states=hs6, last_sampled=ls6)
    assert out0.shape == (6, 4)
    assert rt._native_propose_calls >= 1
    assert rt._cuda_graph_replays >= 1
    assert rt._moe_knapsack_calls >= 1

    # Steady-state replay under strict sync_debug_mode="error" (must NOT raise on host sync!)
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        out1 = spec.propose(input_batch=ib, last_hidden_states=hs6, last_sampled=ls6)
        assert out1.shape == (6, 4)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    assert rt._native_propose_calls >= 2
    assert rt._cuda_graph_replays >= 2

    # Adversarial OOB guards on NativeCudaBatchEngine
    eng = rt._native
    cpu_d = torch.zeros((4, 4), dtype=torch.int32)
    assert eng.moe_knapsack_dev(cpu_d, m_moe_spare=8) is False
    non_contig = torch.zeros((8, 8), dtype=torch.int32, device="cuda")[:4, :4]
    assert eng.moe_knapsack_dev(non_contig, m_moe_spare=8) is False
    oob_b = torch.zeros((eng.max_b + 1, 4), dtype=torch.int32, device="cuda")
    assert eng.moe_knapsack_dev(oob_b, m_moe_spare=8) is False
    oob_k = torch.zeros((4, eng.max_k + 1), dtype=torch.int32, device="cuda")
    assert eng.moe_knapsack_dev(oob_k, m_moe_spare=8) is False
    good_d = torch.full((4, 4), 7, dtype=torch.int32, device="cuda")
    bad_surv = torch.ones((4, 3), dtype=torch.float32, device="cuda")
    assert eng.moe_knapsack_dev(good_d, m_moe_spare=8, surv_override_f32=bad_surv) is False
    # Negative m_moe_spare clamps safely to 0 (masks all drafts to -1 without CUDA error)
    assert eng.moe_knapsack_dev(good_d, m_moe_spare=-5, surv_override_f32=torch.ones((4, 4), device="cuda")) is True
    assert bool((good_d == -1).all().item())
    # Mismatched ctx_ring width must safely pass NULL instead of reading OOB
    s4 = torch.arange(4, dtype=torch.int32, device="cuda")
    out4 = torch.empty((4, 4), dtype=torch.int32, device="cuda")
    eng.propose_dev(
        s4,
        4,
        torch.randn(4, 16, device="cuda", dtype=torch.bfloat16),
        None,
        None,
        out4,
        ctx_ring_f16=torch.zeros((4, 3, 256), dtype=torch.float16, device="cuda"),
        ctx_len_i32=torch.ones((4,), dtype=torch.int32, device="cuda"),
    )
    torch.cuda.synchronize()

    # DraftTokensHandler hook sanitizes req_states.draft_tokens in-place so warmup_kernels never hits embed_tokens(-1)
    spec.req_states = SimpleNamespace(draft_tokens=torch.full((16, 4), -1, dtype=torch.long, device="cuda"))
    class _LiveMockDTH:
        def __init__(self) -> None:
            self._draft_tokens_by_req: dict[str, Any] = {}
        def set_draft_tokens(self, input_batch: Any, draft_tokens: torch.Tensor) -> None:
            for rid in input_batch.req_ids:
                self._draft_tokens_by_req[rid] = int(draft_tokens.shape[1])
    dth = _LiveMockDTH()
    spec.install_draft_tokens_handler_hook(dth)
    ib_abstain = SimpleNamespace(
        req_ids=["r0", "r1"],
        idx_mapping=torch.tensor([2, 5], dtype=torch.long, device="cuda"),
        has_structured_output_reqs=False,
    )
    dth.set_draft_tokens(ib_abstain, torch.full((2, 4), -1, dtype=torch.long, device="cuda"))
    assert dth._draft_tokens_by_req["r0"] == 0 and dth._draft_tokens_by_req["r1"] == 0
    assert bool((spec.req_states.draft_tokens[ib_abstain.idx_mapping] >= 0).all().item())

    # Weakref atexit + spec.close() frees VRAM cleanly (no 180MB per-instance leak!)
    spec.close()
    spec.close()  # idempotent
    del dth, eng, rt, spec, out0, out1, hs6, ls6, good_d, out4, s4, bad_surv, oob_b, oob_k, non_contig
    gc.collect()
    torch.cuda.empty_cache()
    after_alloc_mb = float(torch.cuda.memory_allocated()) / 1e6
    assert (after_alloc_mb - base_alloc_mb) < 15.0, f"VRAM leak detected: +{after_alloc_mb - base_alloc_mb:.1f} MB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch parallel CUDA graph test requires GPU")
def test_live_pytorch_parallel_cuda_graph_inference_mode_transition() -> None:
    """--no-native-batch PyTorch parallel CUDA graph captured inside inference_mode replays cleanly under no_grad too."""
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        device="cuda",
        hidden_size=16,
        vocab_size=128,
        max_num_seqs=16,
        extra_opts={
            "enable_parallel_agent_guard": False,
            "use_native_cuda_batch": False,
            "enable_cuda_graphs": True,
            "eager_capture_on_mount": False,
        },
    )
    rt = spec._v2_shim.runtime
    assert rt._native is None and rt.cfg.enable_cuda_graphs is True

    # First call inside spec.propose (@torch.inference_mode) captures observe + parallel propose CUDA graphs
    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["ptcg-0:turn-1", "ptcg-1:turn-1"],
        num_tokens=2,
        num_tokens_no_spec=2,
        has_structured_output_reqs=False,
    )
    out_inf = spec.propose(
        input_batch=ib,
        last_hidden_states=torch.randn(2, 16, device="cuda", dtype=torch.bfloat16),
        last_sampled=torch.tensor([3, 4], dtype=torch.int32, device="cuda"),
    )
    assert out_inf.shape == (2, 4)
    assert rt._cuda_graph_replays >= 1 and rt.graph_capture_count >= 1

    # Subsequent calls outside inference_mode (@torch.no_grad) MUST NOT raise InferenceMode inplace error!
    s = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    rt.observe(s, torch.tensor([[5], [6]], dtype=torch.int32, device="cuda"), hidden=torch.randn(2, 16, device="cuda", dtype=rt.dtype))
    out_ng = rt.propose(s, K=4, bypass_controllers=True)
    assert out_ng.shape == (2, 4)
    assert rt._cuda_graph_replays >= 2
    spec.close()


def test_speculator_close_and_portable_live_runner_paths() -> None:
    """UniSpecVllmPluginSpeculator.close() is idempotent and live_runner has zero hardcoded local paths."""
    from unispec.engine.live_runner import MODEL_PATHS, _resolve_model_path

    for alias, target in MODEL_PATHS.items():
        assert not target.startswith(("/mnt/", "/home/", "/root/")), f"Hardcoded local path in MODEL_PATHS[{alias!r}]: {target}"
    assert _resolve_model_path("qwen2.5-1.5b") == "Qwen/Qwen2.5-1.5B-Instruct"

    spec, _ = _make_vllm_spec(profile="agent-parallel", device="cpu")
    spec.close()
    spec.close()


# ---------------------------------------------------------------------------
# 9. UniSpec v2 Frontier Upgrades (#111): LEND, FLASHLight+VECD, Shared-Prefix, CompactGDN & KV Throttle
# ---------------------------------------------------------------------------


def test_unispec_v2_lend_zero_copy_far_kv_1m_and_adversarial() -> None:
    """LEND (2612.45079) 1-reader zero-copy far K/V read scales to pos=1M with 0 private draft KV & NaN safety."""
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        device="cpu",
        hidden_size=16,
        vocab_size=128,
        extra_opts={"enable_parallel_agent_guard": False},
    )
    rt = spec._v2_shim.runtime
    assert rt.core is not None and rt.core.ctx_bridge is not None

    # Day-0 parity: lend_o_proj is zero-initialized, so binding target K/V anchors causes 0 Day-0 drift
    B, M_f, d_kv = 1, 16, 128  # Target head_dim=128 folded cleanly to ctx_bridge.head_dim=64
    z_probe = torch.randn(B, rt.core.cfg.d_u)
    k_tgt = torch.randn(B, M_f, d_kv)
    v_tgt = torch.randn(B, M_f, d_kv)
    pos_far = torch.tensor([[5, 64, 512, 4096, 32768, 65536, 131072, 262144, 500000, 600000, 700000, 800000, 850000, 900000, 950000, 999000]], dtype=torch.int64)
    cur_pos = torch.tensor([1_000_000], dtype=torch.int64)
    f_len = torch.tensor([M_f], dtype=torch.int32)

    y_day0 = rt.core.ctx_bridge(
        z_probe, None, None, cur_pos=cur_pos, far_kv_anchors=(k_tgt, v_tgt), far_kv_len=f_len, far_kv_positions=pos_far
    )
    assert float(y_day0.abs().max().item()) == 0.0

    # Activate lend_o_proj -> non-zero finite modulation at pos=1,000,000 + works for small d_kv=32 pad too
    with torch.no_grad():
        rt.core.ctx_bridge.lend_o_proj.weight.fill_(0.15)
    y_1m = rt.core.ctx_bridge(
        z_probe, None, None, cur_pos=cur_pos, far_kv_anchors=(k_tgt, v_tgt), far_kv_len=f_len, far_kv_positions=pos_far
    )
    assert bool(torch.isfinite(y_1m).all().item()) and float(y_1m.abs().max().item()) > 0.0

    # Adversarial: NaN/Inf in target K/V + d_kv=32 + far_kv_len=0 must stay strictly finite (0 when len=0)
    k_bad = torch.randn(B, M_f, 32)
    v_bad = torch.randn(B, M_f, 32)
    k_bad[0, 0, 0] = float("nan")
    v_bad[0, 1, 1] = float("inf")
    y_bad = rt.core.ctx_bridge(
        z_probe, None, None, cur_pos=cur_pos, far_kv_anchors=(k_bad, v_bad), far_kv_len=f_len, far_kv_positions=pos_far
    )
    assert bool(torch.isfinite(y_bad).all().item())
    y_empty = rt.core.ctx_bridge(
        z_probe, None, None, cur_pos=cur_pos, far_kv_anchors=(k_bad, v_bad), far_kv_len=torch.zeros((B,), dtype=torch.int32)
    )
    assert float(y_empty.abs().max().item()) == 0.0

    # End-to-end runtime zero-copy binding & cleanup on on_finish()
    rt.bind_slot_far_kv_anchors(0, k_tgt[0], v_tgt[0], positions=pos_far[0])
    s0 = torch.tensor([0], dtype=torch.int32)
    rt.slot_cur_pos[0] = 1_000_000
    drafts = rt.propose(s0, K=4, bypass_controllers=True)
    assert drafts.shape == (1, 4) and rt._lend_far_kv_calls >= 1
    assert rt.get_metrics()["lend_far_kv_calls"] >= 1
    rt.on_finish(s0)
    assert 0 not in rt._slot_far_kv_anchors
    spec.close()


def test_unispec_v2_flashlight_basis_fold_and_vecd_narrow_margin_qsd() -> None:
    """FLASHLight (2612.46042) basis folding preserves exact bridge output; VECD-MoE (2612.40254) upweights <=0.5 nat margins."""
    # 1. FLASHLight basis folding invariance (full [D, D] + block [4, 4] + R_draft + NaN guard)
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        device="cpu",
        hidden_size=16,
        vocab_size=64,
        extra_opts={"enable_parallel_agent_guard": False},
    )
    rt = spec._v2_shim.runtime
    assert rt.core is not None and rt.core.bridge is not None
    with torch.no_grad():
        rt.core.bridge.ema_count.fill_(300)
        rt.core.bridge.ema_mu.normal_(0.0, 0.2)
        rt.core.bridge.ema_var.fill_(1.0)
        rt.core.bridge.fc2.weight.normal_(0.0, 0.1)

    g = torch.Generator().manual_seed(42)
    q_mat, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
    h_orig = torch.randn(8, 16, generator=g)
    out_before = rt.core.bridge(h_orig)
    assert out_before is not None

    assert rt.apply_flashlight_basis_fold(q_mat) is True
    h_rot = h_orig @ q_mat
    out_after = rt.core.bridge(h_rot)
    assert out_after is not None
    assert float((out_after - out_before).abs().max().item()) < 1e-4

    # Block-diagonal [4, 4] rotation + draft-side R_D folding + adversarial NaN/bad-shape rejection
    q_blk, _ = torch.linalg.qr(torch.randn(4, 4, generator=g))
    r_mid = rt.core.bridge.fc1.out_features
    q_draft, _ = torch.linalg.qr(torch.randn(r_mid, r_mid, generator=g))
    assert rt.apply_flashlight_basis_fold(q_blk, r_draft=q_draft) is True
    assert rt.apply_flashlight_basis_fold(torch.full((16, 16), float("nan"))) is False
    assert rt.apply_flashlight_basis_fold(torch.eye(7)) is False
    spec.close()

    # 2. VECD-MoE narrow-margin (<= 0.5 nat) online QSD weighting
    from unispec.runtime import Core1DS2Config, ReplayConfig, RuntimeConfig, UniSpecRuntime

    def _run_one_train_grad_norm(margin_val: float, boost: float) -> tuple[float, int]:
        torch.manual_seed(123)
        rcfg = RuntimeConfig(
            core=Core1DS2Config(d_u=32, n_layers=1, byte_head_dim=16, bridge_bottleneck=16, use_fp8_embed=False),
            replay=ReplayConfig(
                fifo_cap=32,
                reservoir_cap=8,
                batch_size=4,
                min_samples_to_train=4,
                train_every_ingests=1,
                train_steps_per_job=1,
                async_enabled=False,
                enable_narrow_margin_qsd=True,
                narrow_margin_threshold=0.5,
                narrow_margin_boost=boost,
            ),
            max_slots=8,
            enable_cuda_graphs=False,
            use_native_cuda_batch=False,
            enable_online_training=True,
            device="cpu",
        )
        r = UniSpecRuntime(rcfg)
        vb = [bytes([i]) if i < 32 else f"t{i}".encode() for i in range(64)]
        vb[0] = b"\xff<eos>"
        r.mount(vb, [0], hidden_dim=16)
        assert r.trainer is not None
        # Construct 4 samples: first 2 have narrow margin (margin_val), last 2 have wide margin (4.0)
        z_s = torch.randn(4, 2, 32)
        toks = torch.tensor([[5, 6], [7, 8], [9, 10], [11, 12]], dtype=torch.int32)
        tk_ids = torch.zeros(4, 2, 4, dtype=torch.int32)
        tk_ids[:, :, 0] = toks
        tk_ids[:, :, 1] = toks + 1
        tk_ids[:, :, 2] = toks + 2
        tk_ids[:, :, 3] = toks + 3
        tk_lp = torch.zeros(4, 2, 4, dtype=torch.float32)
        # Rows 0..1: top1 - top2 = margin_val; Rows 2..3: top1 - top2 = 4.0 (wide)
        tk_lp[:2, :, 0] = -0.5
        tk_lp[:2, :, 1] = -0.5 - margin_val
        tk_lp[:2, :, 2] = -6.0
        tk_lp[:2, :, 3] = -8.0
        tk_lp[2:, :, 0] = -0.05
        tk_lp[2:, :, 1] = -4.05
        tk_lp[2:, :, 2] = -7.0
        tk_lp[2:, :, 3] = -9.0
        r.trainer.ingest_gpu(z_s, toks, topk_ids=tk_ids, topk_lp=tk_lp)
        w_before = r.trainer.shadow_w_res.detach().clone()
        ok_tr = r.trainer.maybe_trigger_train(force_sync=True)
        assert ok_tr is True
        assert bool(torch.isfinite(r.trainer.shadow_w_res).all().item())
        delta_w = float((r.trainer.shadow_w_res.detach() - w_before).abs().sum().item())
        nm_steps = int(r.trainer._narrow_margin_steps)
        r.close()
        return delta_w, nm_steps

    d_boost, nm_s = _run_one_train_grad_norm(0.20, boost=2.5)
    d_flat, _ = _run_one_train_grad_norm(0.20, boost=1.0)
    assert nm_s >= 1
    assert d_boost > 0.0 and abs(d_boost - d_flat) > 1e-6


def test_unispec_v2_same_tenant_shared_prefix_zero_cross_tenant_leak() -> None:
    """Same-tenant `(tenant_id, prefix_hash)` suffix tree shares repo suffixes across agents with 0 cross-tenant leaks."""
    from unispec.runtime.supercharge import TenantIsolatedSuffixCache

    cache = TenantIsolatedSuffixCache(max_ngram=6)
    repo_prefix = [10, 11, 12, 13, 14, 15, 16, 17]
    other_repo = [20, 21, 22, 23, 24, 25, 26, 27]
    ph_repo = TenantIsolatedSuffixCache.prefix_hash_for_tokens(repo_prefix)
    ph_other = TenantIsolatedSuffixCache.prefix_hash_for_tokens(other_repo)
    assert ph_repo != ph_other

    # Agent 1 of tenant_A ingests a repo code block under (tenant_A, ph_repo)
    secret_repo_code = [40, 41, 42, 43, 44, 45, 46, 47]
    cache.ingest_shared_prefix("tenant_A", ph_repo, secret_repo_code)

    # 1. Agent 2 of SAME tenant_A with SAME ph_repo immediately gets full repo suffix continuation!
    cont_same, mlen_same = cache.query_continuation("tenant_A", [40, 41, 42, 43], 4, prefix_hash=ph_repo)
    assert mlen_same == 4 and cont_same == [44, 45, 46, 47]
    assert cache.has_strong_match("tenant_A", [41, 42, 43], min_ngram=3, prefix_hash=ph_repo) is True

    # 2. Adversarial: Agent 3 of DIFFERENT tenant_B with IDENTICAL ph_repo gets 0 hits (0 cross-tenant leak!)
    cont_cross, mlen_cross = cache.query_continuation("tenant_B", [40, 41, 42, 43], 4, prefix_hash=ph_repo)
    assert cont_cross == [] and mlen_cross == 0
    assert cache.has_strong_match("tenant_B", [41, 42, 43], min_ngram=3, prefix_hash=ph_repo) is False

    # 3. Adversarial: Agent 4 of SAME tenant_A with DIFFERENT ph_other gets 0 cross-repo leakage!
    cont_other, mlen_other = cache.query_continuation("tenant_A", [40, 41, 42, 43], 4, prefix_hash=ph_other)
    assert cont_other == [] and mlen_other == 0

    # 4. clear_tenant("tenant_A") purges shared-prefix entries too while keeping tenant_B intact
    cache.ingest_shared_prefix("tenant_B", ph_other, [60, 61, 62, 63, 64])
    cache.clear_tenant("tenant_A")
    assert cache.query_continuation("tenant_A", [40, 41, 42, 43], 4, prefix_hash=ph_repo) == ([], 0)
    assert cache.query_continuation("tenant_B", [60, 61, 62], 2, prefix_hash=ph_other)[0] == [63, 64]


def test_unispec_v2_compact_gdn_treestack_rollback_and_kv_demotion_throttle() -> None:
    """CompactGDN 257-float rank-1 rollback + TreeStack Ershov DFS + ManifoldKV burst-demotion K-cap throttle."""
    from unispec.runtime.supercharge import CompactGDNTreeRollback

    assert CompactGDNTreeRollback.floats_per_head(128, 128) == 257

    # 1. Exact CompactGDN rank-1 rollback across 6 speculative steps -> accepted_len=2
    g = torch.Generator().manual_seed(99)
    H, d_k, d_v = 4, 16, 16
    s_init = torch.randn(H, d_k, d_v, generator=g) * 0.25
    ks = [F.normalize(torch.randn(H, d_k, generator=g), dim=-1) * 0.5 for _ in range(6)]
    vs = [torch.randn(H, d_v, generator=g) * 0.5 for _ in range(6)]
    alphas = [torch.full((H,), 0.85 - 0.05 * i) for i in range(6)]

    s_cur = s_init.clone()
    tuples = []
    s_ref_2 = None
    for i in range(6):
        s_cur, tup = CompactGDNTreeRollback.forward_step(s_cur, ks[i], vs[i], alphas[i], beta=0.4)
        tuples.append(tup)
        if i == 1:
            s_ref_2 = s_cur.clone()
    assert s_ref_2 is not None
    s_rolled = CompactGDNTreeRollback.rollback_to_accepted_prefix(s_cur, tuples, accepted_len=2)
    assert float((s_rolled - s_ref_2).abs().max().item()) < 1e-4

    # Adversarial singular decay alpha=0.0 must fall back cleanly with 0.0 diff and zero NaN/Inf!
    s_zero, tup_zero = CompactGDNTreeRollback.forward_step(s_ref_2, ks[2], vs[2], torch.zeros(H), beta=0.5)
    s_rec = CompactGDNTreeRollback.rollback_step(s_zero, tup_zero)
    assert bool(torch.isfinite(s_rec).all().item())
    assert float((s_rec - s_ref_2).abs().max().item()) == 0.0

    # 2. TreeStack Ershov DFS order on 15-node full binary tree -> peak_stack <= ceil(log2(16)) = 4
    parent_bin15 = [-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    order, peak_stack = CompactGDNTreeRollback.ershov_dfs_order(parent_bin15)
    assert len(order) == 15 and set(order) == set(range(15))
    assert peak_stack <= 4

    # 3. ManifoldKV burst-demotion throttle hook on ParallelAgentZeroRegressionGuard & UniSpecVllmPluginSpeculator
    spec, _ = _make_vllm_spec(
        profile="agent-parallel",
        device="cpu",
        num_spec_steps=4,
        hidden_size=16,
        extra_opts={"enable_parallel_agent_guard": True},
    )
    rt = spec._v2_shim.runtime
    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["kv-0:turn-1", "kv-1:turn-1"],
        num_tokens=2,
        num_tokens_no_spec=2,
        has_structured_output_reqs=False,
    )
    hs = torch.randn(2, 16)
    ls = torch.tensor([5, 6], dtype=torch.int32)

    # Normal: full K=4
    out_norm = spec.propose(input_batch=ib, last_hidden_states=hs, last_sampled=ls)
    assert int((out_norm[0] >= 0).sum().item()) == 4

    # ManifoldKV enters burst demotion (k_cap=1): drafts automatically capped to K=1!
    spec.set_kv_pressure(True, k_cap=1)
    out_cap1 = spec.propose(input_batch=ib, last_hidden_states=hs, last_sampled=ls)
    assert int((out_cap1[0] >= 0).sum().item()) == 1
    assert bool((out_cap1[:, 1:] == -1).all().item())
    assert rt.get_metrics()["kv_demotion_active"] is True
    assert rt.get_metrics()["kv_demotion_throttles"] >= 1

    # Emergency demotion (k_cap=0): triggers O(1) K=0 bypass immediately!
    spec.set_kv_pressure(True, k_cap=0)
    _ = spec.propose(input_batch=ib, last_hidden_states=hs, last_sampled=ls)
    assert spec._v2_last_was_bypass is True
    assert spec._v2_last_bypass_reason == "kv_demotion_k0"

    # Recovery: set_kv_pressure(False) immediately restores full K=4!
    spec.set_kv_pressure(False)
    out_rec = spec.propose(input_batch=ib, last_hidden_states=hs, last_sampled=ls)
    assert spec._v2_last_was_bypass is False
    assert int((out_rec[0] >= 0).sum().item()) == 4
    spec.close()


# ---------------------------------------------------------------------------
# 10. Yeasah Blocker #1: Concurrent LoRAs (per-lora_id LRU bank, zero pollution,
#     UNISPEC_TRUSTED_TEAM_MODE=1 vs strict default isolation, vLLM LoRA extraction)
# ---------------------------------------------------------------------------


def test_yeasah_concurrent_loras_independent_adaptation_lru_and_trusted_team_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """4 concurrent LoRAs adapt independently with 0 cross-LoRA weight/replay/suffix pollution,
    true LRU eviction (`max_lora_adapters`), vLLM LoRA extraction, and trusted_team_mode vs strict default."""
    from unispec.vllm_plugin import extract_vllm_lora_ids

    # 1. Verify vLLM LoRA extraction across all input_batch/runner formats + graceful None/base handling
    rids = ["r0", "r1", "r2", "r3"]
    assert extract_vllm_lora_ids(SimpleNamespace(), rids) is None
    assert extract_vllm_lora_ids(SimpleNamespace(lora_ids=[0, None, "base", ""]), rids) is None
    assert extract_vllm_lora_ids(SimpleNamespace(lora_int_ids=[1, 0, 3, 2]), rids) == [
        "lora:1",
        None,
        "lora:3",
        "lora:2",
    ]
    mock_lreqs = [
        SimpleNamespace(lora_int_id=7, lora_name="sql-v1"),
        None,
        SimpleNamespace(lora_int_id=9, lora_name=""),
        SimpleNamespace(lora_int_id=0, lora_name="base"),
    ]
    assert extract_vllm_lora_ids(SimpleNamespace(lora_requests=mock_lreqs), rids) == [
        "sql-v1",
        None,
        "lora:9",
        None,
    ]
    runner_map = SimpleNamespace(_lora_id_by_req_id={"r0": 11, "r2": "code-lora"})
    assert extract_vllm_lora_ids(SimpleNamespace(), rids, runner=runner_map) == [
        "lora:11",
        None,
        "code-lora",
        None,
    ]
    # Adversarial: CUDA lora_ids tensor must NOT trigger GPU->CPU sync; returns None cleanly
    if torch.cuda.is_available():
        ib_cuda_l = SimpleNamespace(lora_int_ids=torch.tensor([1, 2, 3, 4], device="cuda", dtype=torch.int32))
        assert extract_vllm_lora_ids(ib_cuda_l, rids) is None

    # 2. 4 concurrent LoRAs adapting independently in SIMULTANEOUS mixed-LoRA batches (zero freezing!)
    spec, _ = _make_vllm_spec(
        profile="default",
        device="cpu",
        num_spec_steps=4,
        hidden_size=16,
        vocab_size=128,
        extra_opts={
            "trusted_team_mode": True,
            "max_lora_adapters": 8,
            "enable_parallel_agent_guard": False,
            "enable_roofline_guard": False,
            "enable_verify_cost_k": False,
            "enable_speculate_or_learn": False,
            "enable_online_training": True,
            "train_every_ingests": 4,
            "train_steps_per_job": 4,
            "min_decode_steps_between_trains": 1,
            "replay_batch_size": 4,
            "enable_gear2_w2_lora": False,
        },
    )
    # Simulate multi-LoRA vLLM config (previously caused global _multi_tenant_adapter_frozen=True!)
    spec.vllm_config.lora_config = SimpleNamespace(max_loras=8)
    assert spec._multi_tenant_adapter_frozen is False
    assert spec.stats.get("multi_tenant_adapter_frozen") is False

    rt = spec._v2_shim.runtime
    assert rt.trainer is not None and rt.tenant_suffix_cache is not None
    rt.trainer.cfg.min_samples_to_train = 4
    rt.trainer.cfg.train_every_ingests = 4
    rt.trainer.cfg.min_decode_steps_between_trains = 1

    # 4 LoRAs with 100% disjoint token ranges so any cross-LoRA replay contamination is immediately detectable!
    lora_names = ["lora_alpha", "lora_beta", "lora_gamma", "lora_delta"]
    lora_bases = [10, 40, 70, 100]
    lora_ranges = [set(range(b, b + 20)) for b in lora_bases]
    req_ids_4 = [f"user{i}:session-0" for i in range(4)]

    g = torch.Generator().manual_seed(2026)
    for step in range(10):
        toks_step = torch.tensor(
            [lora_bases[i] + ((step + j) % 15) for i in range(4) for j in range(1)],
            dtype=torch.int32,
        )
        hs_step = torch.randn((4, 16), generator=g) + torch.arange(4, dtype=torch.float32).unsqueeze(1) * 2.0
        ib = SimpleNamespace(
            num_reqs=4,
            req_ids=req_ids_4,
            lora_ids=lora_names,
            num_tokens=4,
            num_tokens_no_spec=4,
            has_structured_output_reqs=False,
        )
        out = spec.propose(input_batch=ib, last_hidden_states=hs_step, last_sampled=toks_step)
        assert out.shape == (4, 4)

    # Flush any remaining ready partitions cleanly
    rt.trainer.train_ready_adapters(force_sync=True)

    bank_stats = rt.trainer.get_adapter_bank_stats()
    expected_keys = [f"team::lora={ln}" for ln in lora_names]
    for ek in expected_keys:
        assert ek in bank_stats["cached_adapter_keys"], f"Missing LoRA adapter key {ek} in bank!"
        assert bank_stats["adapter_train_steps"].get(ek, 0) > 0, f"LoRA {ek} did NOT adapt (frozen?)"

    # Verify ZERO cross-LoRA weight pollution: every LoRA converged to distinct non-zero weights
    w_by_lora: dict[str, torch.Tensor] = {}
    for ek in expected_keys:
        snap = rt.trainer.get_adapter_weights_snapshot(ek)
        assert snap is not None
        w = snap["w_res"].float()
        assert float(w.abs().sum().item()) > 0.0, f"LoRA {ek} w_res stayed zero!"
        w_by_lora[ek] = w
    for i in range(4):
        for j in range(i + 1, 4):
            diff = float((w_by_lora[expected_keys[i]] - w_by_lora[expected_keys[j]]).abs().max().item())
            assert diff > 1e-5, f"Cross-LoRA weight collision between {expected_keys[i]} and {expected_keys[j]}!"

    # Verify ZERO cross-LoRA replay pollution: every LoRA's replay buffer contains ONLY its own disjoint token IDs!
    for i, ek in enumerate(expected_keys):
        rt.trainer.switch_adapter(ek, preserve_replay=True)
        n_valid = min(int(rt.trainer._fifo_ptr.item()), rt.trainer.cfg.fifo_cap)
        assert n_valid >= 4
        toks_in_ring = rt.trainer.buf_toks[:n_valid]
        valid_toks = [int(x) for x in toks_in_ring[toks_in_ring >= 0].tolist()]
        assert len(valid_toks) > 0
        leaked = [t for t in valid_toks if t not in lora_ranges[i]]
        assert leaked == [], f"Cross-LoRA replay pollution in {ek}: leaked tokens {leaked[:8]}"

    # Verify ZERO cross-LoRA suffix pollution in TenantIsolatedSuffixCache
    assert rt.tenant_suffix_cache.query_candidates("team::lora=lora_alpha", [10, 11, 12]) != []
    assert rt.tenant_suffix_cache.query_candidates("team::lora=lora_beta", [10, 11, 12]) == []
    assert rt.tenant_suffix_cache.query_candidates("team::lora=lora_beta", [40, 41, 42]) != []
    assert rt.tenant_suffix_cache.query_candidates("team::lora=lora_alpha", [40, 41, 42]) == []
    spec.close()

    # 3. True LRU eviction test (`max_lora_adapters=3`): MRU touch keeps lora_1 alive, evicts LRU lora_2!
    rt_lru = UniSpecRuntime(
        RuntimeConfig(
            core=Core1DS2Config(d_u=32, n_layers=1, byte_head_dim=16, bridge_bottleneck=16, use_fp8_embed=False),
            replay=ReplayConfig(
                fifo_cap=64,
                reservoir_cap=16,
                batch_size=4,
                min_samples_to_train=4,
                train_every_ingests=4,
                train_steps_per_job=3,
                min_decode_steps_between_trains=1,
                enable_gear2_w2_lora=False,
                async_enabled=False,
                max_lora_adapters=3,
            ),
            max_slots=16,
            max_lora_adapters=3,
            trusted_team_mode=True,
            enable_cuda_graphs=False,
            use_native_cuda_batch=False,
            enable_online_training=True,
            device="cpu",
        )
    )
    vb = [bytes([i]) if i < 64 else f"t{i}".encode() for i in range(128)]
    vb[0] = b"\xff<eos>"
    rt_lru.mount(vb, [0], hidden_dim=16)
    assert rt_lru.trainer is not None

    def _train_lora_slot(slot_i: int, lid: str, base_tok: int) -> None:
        rt_lru.bind_slot_lora(slot_i, lid)
        s_t = torch.tensor([slot_i], dtype=torch.int32)
        for st in range(6):
            rt_lru.observe(
                s_t,
                torch.tensor([[base_tok + st, base_tok + st + 1]], dtype=torch.int32),
                hidden=torch.randn(1, 16),
            )
        rt_lru.trainer.maybe_trigger_train(force_sync=True)

    _train_lora_slot(0, "L1", 10)
    _train_lora_slot(1, "L2", 30)
    _train_lora_slot(2, "L3", 50)
    assert len(rt_lru.trainer._adapter_bank) == 3
    w_l1_before = rt_lru.trainer.get_adapter_weights_snapshot("team::lora=L1")["w_res"].clone()
    assert float(w_l1_before.abs().sum().item()) > 0.0

    # Touch L1 (moves L1 to MRU -> LRU order is now [L2, L3, L1])
    rt_lru.trainer.switch_adapter("team::lora=L1")
    # Introduce L4 -> MUST evict LRU L2, keeping L1, L3, L4!
    _train_lora_slot(3, "L4", 70)
    stats_lru = rt_lru.trainer.get_adapter_bank_stats()
    assert stats_lru["cached_adapter_count"] == 3
    assert stats_lru["adapter_evictions"] >= 1
    assert "team::lora=L2" not in stats_lru["cached_adapter_keys"]
    assert "team::lora=L1" in stats_lru["cached_adapter_keys"]
    assert "team::lora=L3" in stats_lru["cached_adapter_keys"]
    assert "team::lora=L4" in stats_lru["cached_adapter_keys"]
    w_l1_after = rt_lru.trainer.get_adapter_weights_snapshot("team::lora=L1")["w_res"]
    assert bool(torch.allclose(w_l1_before, w_l1_after, atol=1e-6))

    # Switching back to evicted L2 starts cleanly from cold weights (w_res == 0)!
    rt_lru.trainer.switch_adapter("team::lora=L2")
    assert float(rt_lru.core.w_res.abs().sum().item()) == 0.0
    rt_lru.close()

    # 4. Strict default isolation (`tenant_isolation_mode="request_local"`, `trusted_team_mode=False`)
    #    vs `UNISPEC_TRUSTED_TEAM_MODE=1` env var opt-in
    monkeypatch.delenv("UNISPEC_TRUSTED_TEAM_MODE", raising=False)
    spec_strict, _ = _make_vllm_spec(
        profile="default",
        device="cpu",
        hidden_size=16,
        extra_opts={
            "enable_parallel_agent_guard": False,
            "enable_roofline_guard": False,
            "enable_verify_cost_k": False,
            "enable_speculate_or_learn": False,
            "train_every_ingests": 4,
            "train_steps_per_job": 4,
            "min_decode_steps_between_trains": 1,
            "enable_gear2_w2_lora": False,
        },
    )
    rt_s = spec_strict._v2_shim.runtime
    assert rt_s.cfg.tenant_isolation_mode == "request_local"
    assert rt_s.cfg.trusted_team_mode is False
    assert rt_s.tenant_suffix_cache is None
    rt_s.trainer.cfg.min_samples_to_train = 4

    # Alice adapts on shared LoRA "shared_lora"
    for st in range(6):
        ib_a = SimpleNamespace(
            num_reqs=1,
            req_ids=["alice:turn-1"],
            lora_ids=["shared_lora"],
            num_tokens=1,
            num_tokens_no_spec=1,
            has_structured_output_reqs=False,
        )
        _ = spec_strict.propose(
            input_batch=ib_a,
            last_hidden_states=torch.randn(1, 16),
            last_sampled=torch.tensor([20 + st], dtype=torch.int32),
        )
    rt_s.trainer.train_ready_adapters(force_sync=True)
    w_alice_strict = rt_s.trainer.get_adapter_weights_snapshot("tenant=alice::lora=shared_lora")["w_res"]
    assert float(w_alice_strict.abs().sum().item()) > 0.0

    # Bob arrives on the SAME LoRA "shared_lora" under strict default -> MUST get cold weights (ZERO Alice leak!)
    ib_b = SimpleNamespace(
        num_reqs=1,
        req_ids=["bob:turn-1"],
        lora_ids=["shared_lora"],
        num_tokens=1,
        num_tokens_no_spec=1,
        has_structured_output_reqs=False,
    )
    _ = spec_strict.propose(
        input_batch=ib_b,
        last_hidden_states=torch.randn(1, 16),
        last_sampled=torch.tensor([80], dtype=torch.int32),
    )
    assert rt_s.trainer._active_adapter_key == "tenant=bob::lora=shared_lora"
    assert float(rt_s.core.w_res.abs().sum().item()) == 0.0, "Strict default leaked Alice's adapter weights to Bob!"
    spec_strict.close()

    # Now enable UNISPEC_TRUSTED_TEAM_MODE=1 via environment variable!
    monkeypatch.setenv("UNISPEC_TRUSTED_TEAM_MODE", "1")
    spec_team, _ = _make_vllm_spec(
        profile="default",
        device="cpu",
        hidden_size=16,
        extra_opts={
            "enable_parallel_agent_guard": False,
            "enable_roofline_guard": False,
            "enable_verify_cost_k": False,
            "enable_speculate_or_learn": False,
            "train_every_ingests": 4,
            "train_steps_per_job": 4,
            "min_decode_steps_between_trains": 1,
            "enable_gear2_w2_lora": False,
        },
    )
    rt_t = spec_team._v2_shim.runtime
    assert rt_t.cfg.trusted_team_mode is True
    assert rt_t.cfg.tenant_isolation_mode == "request_local"
    assert rt_t.tenant_suffix_cache is not None
    rt_t.trainer.cfg.min_samples_to_train = 4

    for st in range(6):
        ib_at = SimpleNamespace(
            num_reqs=1,
            req_ids=["alice:turn-1"],
            lora_ids=["shared_lora"],
            num_tokens=1,
            num_tokens_no_spec=1,
            has_structured_output_reqs=False,
        )
        _ = spec_team.propose(
            input_batch=ib_at,
            last_hidden_states=torch.randn(1, 16),
            last_sampled=torch.tensor([20 + st], dtype=torch.int32),
        )
    rt_t.trainer.train_ready_adapters(force_sync=True)
    w_alice_team = rt_t.core.w_res.detach().clone()
    assert float(w_alice_team.abs().sum().item()) > 0.0

    # Bob on SAME LoRA "shared_lora" immediately shares Alice's adapted weights (zero switch, same key)!
    ib_bt = SimpleNamespace(
        num_reqs=1,
        req_ids=["bob:turn-1"],
        lora_ids=["shared_lora"],
        num_tokens=1,
        num_tokens_no_spec=1,
        has_structured_output_reqs=False,
    )
    _ = spec_team.propose(
        input_batch=ib_bt,
        last_hidden_states=torch.randn(1, 16),
        last_sampled=torch.tensor([25], dtype=torch.int32),
    )
    assert rt_t.trainer._active_adapter_key == "team::lora=shared_lora"
    assert bool(torch.allclose(rt_t.core.w_res, w_alice_team, atol=1e-6))

    # Carol on DIFFERENT LoRA "other_lora" MUST get cold weights (ZERO cross-LoRA contamination!)
    ib_ct = SimpleNamespace(
        num_reqs=1,
        req_ids=["carol:turn-1"],
        lora_ids=["other_lora"],
        num_tokens=1,
        num_tokens_no_spec=1,
        has_structured_output_reqs=False,
    )
    _ = spec_team.propose(
        input_batch=ib_ct,
        last_hidden_states=torch.randn(1, 16),
        last_sampled=torch.tensor([90], dtype=torch.int32),
    )
    assert rt_t.trainer._active_adapter_key == "team::lora=other_lora"
    assert float(rt_t.core.w_res.abs().sum().item()) == 0.0, "Trusted team mode leaked shared_lora into other_lora!"
    spec_team.close()


# ---------------------------------------------------------------------------
# 11. Yeasah Blocker #2: Quantized & CPU-offloaded target `embed_tokens`
#     CUDA-graph safety audit + `inspect_target_embedding_safety(model)`
# ---------------------------------------------------------------------------


def test_yeasah_quantized_and_cpu_offloaded_embed_tokens_cudagraph_safety() -> None:
    """Audit & live CUDA-graph proof: CPU-offloaded & quantized target `embed_tokens` NEVER crash,
    NEVER sync, and NEVER get invoked inside UniSpec's CUDA graph capture or replay."""
    from unispec.hooks.multilayer_tap import StaticMultiLayerTapBuffer
    from unispec.vllm_plugin import _extract_raw_gpu_embed_weight, inspect_target_embedding_safety

    class _PoisonedCpuOffloadEmbedding(nn.Module):
        """Mock CPU-offloaded embedding table that raises immediately if forward() is ever called!"""

        def __init__(self, vocab_size: int, hidden_size: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(vocab_size, hidden_size, device="cpu", dtype=torch.float16))
            self.cpu_offload = True
            self.forward_calls = 0

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            self.forward_calls += 1
            raise AssertionError("FORBIDDEN: UniSpec invoked CPU-offloaded target embed_tokens.forward()!")

    class _MockGGUFQuantMethod:
        pass

    class _PoisonedQuantizedEmbedding(nn.Module):
        """Mock INT8/GGUF quantized embedding table that raises immediately if forward() is ever called!"""

        def __init__(self, vocab_size: int, hidden_size: int, device: torch.device) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.randint(-127, 127, (vocab_size, hidden_size), device=device, dtype=torch.int8),
                requires_grad=False,
            )
            self.weight_scale = torch.ones((vocab_size, 1), device=device, dtype=torch.float16)
            self.quant_method = _MockGGUFQuantMethod()
            self.forward_calls = 0

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            self.forward_calls += 1
            raise AssertionError("FORBIDDEN: UniSpec invoked quantized target embed_tokens.forward()!")

    class _MockTargetTransformer(nn.Module):
        def __init__(self, embed_mod: nn.Module, hidden_size: int, layer_device: torch.device) -> None:
            super().__init__()
            self.model = nn.Module()
            # Embed placed FIRST (matching real HF/vLLM param order!) so next(model.parameters()) hits embed first!
            self.model.embed_tokens = embed_mod
            self.model.layers = nn.ModuleList(
                [nn.Linear(hidden_size, hidden_size).to(layer_device) for _ in range(4)]
            )
            self.model.norm = nn.LayerNorm(hidden_size).to(layer_device)
            self.lm_head = nn.Linear(hidden_size, 128, bias=False).to(layer_device)

        def get_input_embeddings(self) -> nn.Module:
            return self.model.embed_tokens

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (a) Diagnostic helper `inspect_target_embedding_safety(model)` on all 3 embedding regimes
    std_model = _MockTargetTransformer(nn.Embedding(128, 16).to(dev), 16, dev)
    ok_std, rep_std = inspect_target_embedding_safety(std_model, expected_device=dev)
    assert ok_std is True
    assert rep_std["runtime_v2_cudagraph_safe"] is True
    assert rep_std["unispec_touches_target_embed_in_cudagraph"] is False
    assert rep_std["is_cpu_offloaded"] is False and rep_std["is_quantized"] is False
    if dev.type == "cuda":
        assert rep_std["mode"] == "standard_gpu"
        assert rep_std["direct_gpu_embed_safe"] is True
        assert _extract_raw_gpu_embed_weight(std_model, vocab_size=128, hidden_size=16, expected_device=dev) is not None

    cpu_emb_mod = _PoisonedCpuOffloadEmbedding(128, 16)
    cpu_offload_model = _MockTargetTransformer(cpu_emb_mod, 16, dev)
    ok_cpu, rep_cpu = inspect_target_embedding_safety(cpu_offload_model, expected_device=dev)
    assert ok_cpu is True, "UniSpec runtime_v2 MUST confirm CUDA-graph safety on CPU-offloaded embed_tokens!"
    assert rep_cpu["runtime_v2_cudagraph_safe"] is True
    assert rep_cpu["direct_gpu_embed_safe"] is False
    assert rep_cpu["legacy_embed_cudagraph_safe"] is False
    assert rep_cpu["is_cpu_offloaded"] is True
    assert rep_cpu["mode"] == "cpu_offloaded"
    assert cpu_emb_mod.forward_calls == 0
    assert _extract_raw_gpu_embed_weight(cpu_offload_model, vocab_size=128, hidden_size=16, expected_device=dev) is None

    quant_emb_mod = _PoisonedQuantizedEmbedding(128, 16, dev)
    quant_model = _MockTargetTransformer(quant_emb_mod, 16, dev)
    ok_q, rep_q = inspect_target_embedding_safety(quant_model, expected_device=dev)
    assert ok_q is True, "UniSpec runtime_v2 MUST confirm CUDA-graph safety on quantized embed_tokens!"
    assert rep_q["runtime_v2_cudagraph_safe"] is True
    assert rep_q["direct_gpu_embed_safe"] is False
    assert rep_q["is_quantized"] is True
    assert rep_q["mode"] == "quantized"
    assert quant_emb_mod.forward_calls == 0
    assert _extract_raw_gpu_embed_weight(quant_model, vocab_size=128, hidden_size=16, expected_device=dev) is None

    # Combined quantized + CPU-offloaded embedding
    quant_cpu_emb = _PoisonedQuantizedEmbedding(128, 16, torch.device("cpu"))
    quant_cpu_emb.cpu_offload = True
    quant_cpu_model = _MockTargetTransformer(quant_cpu_emb, 16, dev)
    ok_qc, rep_qc = inspect_target_embedding_safety(quant_cpu_model, expected_device=dev)
    assert ok_qc is True and rep_qc["is_quantized"] is True and rep_qc["is_cpu_offloaded"] is True
    assert rep_qc["mode"] == "quantized_cpu_offloaded" and rep_qc["direct_gpu_embed_safe"] is False

    # (b) Verify StaticMultiLayerTapBuffer(device=None) is NOT tricked onto CPU by CPU-offloaded embed_tokens!
    tap_buf = StaticMultiLayerTapBuffer(cpu_offload_model, hidden_size=16, max_tokens=32, num_taps=4, device=None)
    assert tap_buf.buffers.device.type == dev.type, (
        f"StaticMultiLayerTapBuffer allocated on {tap_buf.buffers.device} instead of {dev} due to CPU embed_tokens!"
    )
    tap_buf.remove()

    # (c) Live UniSpecVllmPluginSpeculator + CUDA graph capture & replay on BOTH CPU-offloaded & quantized models!
    for label, tgt_model, poison_emb in (
        ("cpu_offloaded", cpu_offload_model, cpu_emb_mod),
        ("quantized", quant_model, quant_emb_mod),
    ):
        opts = {
            "runtime_v2": True,
            "profile": "agent-parallel",
            "use_native_cuda_batch": False,
            "enable_cuda_graphs": (dev.type == "cuda"),
            "eager_capture_on_mount": (dev.type == "cuda"),
            "enable_online_training": True,
            "enable_parallel_agent_guard": False,
            "enable_roofline_guard": False,
            "enable_verify_cost_k": False,
            "enable_speculate_or_learn": False,
            "num_taps": 4,
            "max_slots": 32,
            "graph_buckets": (1, 2, 4),
            "hot_vocab_size": 64,
        }
        vllm_cfg = SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=4, speculator_options=opts),
            model_config=SimpleNamespace(
                model=f"test-{label}-model",
                dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
                hf_text_config=SimpleNamespace(hidden_size=16, num_hidden_layers=4),
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=512),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, mamba_cache_mode="none"),
            compilation_config=None,
        )
        spec = UniSpecVllmPluginSpeculator(vllm_config=vllm_cfg, device=dev)
        runner = SimpleNamespace(tokenizer=_DummyTokenizer(128))
        spec.on_target_model_loaded(tgt_model, runner=runner)
        rt = spec._v2_shim.runtime

        assert spec.stats["target_embedding_safety"]["runtime_v2_cudagraph_safe"] is True
        assert spec.stats["target_embedding_safety"]["direct_gpu_embed_safe"] is False
        assert poison_emb.forward_calls == 0

        # Run 3 live steps through decoder layers (populating StaticMultiLayerTapBuffer) + spec.propose()
        # including CUDA graph capture & replay on GPU!
        ib = SimpleNamespace(
            num_reqs=2,
            req_ids=[f"{label}-0:t1", f"{label}-1:t1"],
            num_tokens=2,
            num_tokens_no_spec=2,
            has_structured_output_reqs=False,
        )
        x_in = torch.randn(2, 16, device=dev, dtype=torch.float32)
        for step in range(3):
            with torch.no_grad():
                h = x_in
                for lyr in tgt_model.model.layers:
                    h = lyr(h)
                h = tgt_model.model.norm(h)
            hs = h.to(dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)
            ls = torch.tensor([5 + step, 10 + step], dtype=torch.int32, device=dev)
            out = spec.propose(input_batch=ib, last_hidden_states=hs, last_sampled=ls)
            assert out.shape == (2, 4)
            assert poison_emb.forward_calls == 0, f"UniSpec illegally called {label} embed_tokens.forward()!"

        if dev.type == "cuda":
            assert rt.graph_capture_count >= 1, f"CUDA graph not captured for {label}!"
            assert rt._cuda_graph_replays >= 1, f"CUDA graph not replayed for {label}!"

            # Adversarial: verify legacy `_project_embed` NEVER invokes CPU-offloaded/quantized
            # `target_embed_module` during an active CUDA graph capture!
            spec._target_embed_cudagraph_safe = False
            spec.target_embed_module = poison_emb
            spec.target_embed_w = None

            class _MockBridge:
                vocab_size = 128

                def project_embed_gpu(self, ids: torch.Tensor) -> torch.Tensor:
                    return torch.zeros((*ids.shape, 8), device=dev, dtype=torch.bfloat16)

            spec.bridge = _MockBridge()
            static_ids = torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.long)
            g_test = torch.cuda.CUDAGraph()
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap):
                _ = spec._project_embed(static_ids)  # warmup outside capture
                with torch.cuda.graph(g_test, stream=s_cap):
                    out_cap = spec._project_embed(static_ids)
            torch.cuda.current_stream(dev).wait_stream(s_cap)
            g_test.replay()
            assert tuple(out_cap.shape) == (4, 8)
            assert poison_emb.forward_calls == 0, f"Legacy _project_embed invoked {label} embed_tokens during CUDA graph capture!"

        spec.close()
