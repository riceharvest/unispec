"""Comprehensive & adversarial test suite for UniSpec P0 bugfixes/security and P1 (Core1DS2-Next) upgrades.

Covers:
  P0 Correctness, Safety, Sync & Multi-Tenant Security:
    - vllm_plugin.py: SSM rollback safety & has_structured_output_reqs guards on runtime_v2
    - vllm_plugin.py: chunked-prefill has_frontier propagation (mid-prefill never warms or corrupts state)
    - vllm_plugin.py: -1 abstentions preserved (never clamped to bogus token 0) & DraftTokensHandler masking
    - vllm_plugin.py: cross-request logit slice boundary clamp & exact full-row log-sum-exp in top16 hook
    - multilayer_tap.py + vllm_plugin.py: tail-retained StaticMultiLayerTapBuffer when n_hs > max_tokens
    - slot_table.py: ring-buffered pinned DMA race immunity & CUDA event synchronization
    - async_trainer.py: is_new index-0 collision fix & masked topk/ctx/reservoir writes + CUDA ingest event
    - async_trainer.py: Gear-2 FP8 _fp8_w2 cache rebuild on swap (no silent staleness on L2<110MB GPUs)
    - async_trainer.py + runtime.py: live check_poisoning_watchdog rollback + cooldown
    - runtime.py: _GpuTier1SuffixRing.append_tokens double-increment fix (T > 16 & valid_slot=False)
    - runtime.py: zero-sync 2 Hz HUD get_metrics(allow_gpu_sync=False)
    - runtime.py: default request-local & per-tenant isolation + reset_tenant (arXiv:2612.26615)
    - runtime.py: lifted neural prompt warmup (512-1024 tokens, no 36-token clamp)
    - hf_shim.py: fail-loudly on past_kv lacking .crop() (zero silent KV corruption), tuple KV fallback
    - hf_shim.py + core_1d_s2.py: exact T>0 rejection sampling distribution invariance (point-mass & DSpruce)

  P1 Core1DS2-Next Algorithmic & Serving Upgrades:
    - BF16 & projected buf_h VRAM reduction (2x and ~40x vs FP32)
    - OpaqueFeatureBridge closed-form prefill Ridge warm-start (Token #1 active) + GRU-input h_t + DASH carry
    - OpaqueContextBridge Two-Scale (Near-64 + Salient-Far-64) + 900K-1M position overflow/NaN stress test
      + multi-turn growing-context agentic trajectory drift & tenant-isolation test
    - HotVocabHead + DSpruce exact shortlist normalization + Gumbo T>0 Gumbel-score tree selection
    - Core1DS2-Parallel 1-pass multi-horizon readout (causal injection & zero-sync)
    - CalTree-LR 29-param calibrator + FrozenTreePortfolio + DraftBridge prefix-chained copy re-entry
    - MoE-footprint & CUDA-graph-padding-aware VerifyCostCalibrator + SpeculateOrLearnController abstention
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from unispec.engines.hf_shim import HFUniSpecShim
from unispec.hooks.multilayer_tap import StaticMultiLayerTapBuffer
from unispec.runtime import (
    CalTreeLRCalibrator,
    Core1DS2,
    Core1DS2Config,
    FrozenTreePortfolio,
    HotVocabHead,
    OpaqueContextBridge,
    OpaqueFeatureBridge,
    ParallelMultiHorizonHead,
    ReplayConfig,
    RuntimeConfig,
    SlotTable,
    SpeculateOrLearnController,
    UniSpecRuntime,
    VerifyCostCalibrator,
    cudagraph_padding_slack,
    dspruce_exact_from_full_logits,
    dspruce_shortlist_probs,
    gumbo_select_tree_candidates,
    moe_expected_active_experts,
)
from unispec.runtime.core_1d_s2 import _Fp8WeightPack


def _vocab(v: int = 128) -> tuple[list[bytes], list[int]]:
    vb = [bytes([i]) if i < 64 else f"t{i}".encode("ascii") for i in range(v)]
    vb[0] = b"\xff<eos>"
    return vb, [0]


def _make_runtime(
    *,
    device: str = "cpu",
    hidden_dim: int | None = 32,
    num_taps: int = 1,
    d_u: int = 64,
    enable_online_training: bool = True,
    buf_h_mode: str = "bf16",
    tenant_isolation_mode: str = "request_local",
    enable_parallel_readout: bool = False,
    enable_draft_bridge_chain: bool = False,
    hot_vocab_size: int = 0,
    ctx_window: int = 64,
    far_ctx_window: int = 64,
    prompt_s2_warmup_tokens: int = 512,
    async_enabled: bool = False,
) -> UniSpecRuntime:
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    cfg = RuntimeConfig(
        core=Core1DS2Config(
            d_u=d_u,
            n_layers=2,
            byte_head_dim=32,
            bridge_bottleneck=32,
            ema_warmup=256,
            use_fp8_embed=False,
            hot_vocab_size=hot_vocab_size,
            enable_parallel_head=enable_parallel_readout,
            far_ctx_window=far_ctx_window,
        ),
        replay=ReplayConfig(
            fifo_cap=64,
            reservoir_cap=16,
            batch_size=8,
            min_samples_to_train=4,
            train_every_ingests=2,
            train_steps_per_job=2,
            async_enabled=async_enabled,
            buf_h_mode=buf_h_mode,
            enable_gear2_w2_lora=True,
            gear2_min_unique_bursts=4,
            gear2_start_step=1,
            gear2_every_n_steps=1,
        ),
        max_slots=16,
        history_window=2048,
        prompt_s2_warmup_tokens=prompt_s2_warmup_tokens,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_online_training=enable_online_training,
        tenant_isolation_mode=tenant_isolation_mode,
        enable_parallel_readout=enable_parallel_readout,
        enable_draft_bridge_chain=enable_draft_bridge_chain,
        ctx_window=ctx_window,
        dtype=dtype,
        device=device,
    )
    rt = UniSpecRuntime(cfg)
    vb, eos = _vocab(128)
    rt.mount(vb, eos, hidden_dim=hidden_dim, num_taps=num_taps, ctx_window=ctx_window)
    return rt


# ---------------------------------------------------------------------------
# P0 Tests: vllm_plugin.py guards, chunked prefill, -1 abstention, logit slice, multi-tap
# ---------------------------------------------------------------------------


def _make_mock_vllm_speculator(
    *,
    num_spec_steps: int = 4,
    num_taps: int = 1,
    tap_max_tokens: int = 16,
    device: str = "cpu",
):
    from unispec.vllm_plugin import UniSpecVllmPluginSpeculator

    class _DummyTok:
        def __len__(self) -> int:
            return 128

        vocab_size = 128
        eos_token_id = 0

        def get_vocab(self) -> dict[str, int]:
            return {f"t{i}": i for i in range(128)}

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [f"t{i}" for i in ids]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    spec_cfg = SimpleNamespace(
        num_speculative_tokens=num_spec_steps,
        speculator_options={
            "runtime_v2": True,
            "use_native_cuda_batch": False,
            "enable_cuda_graphs": False,
            "enable_online_training": True,
            "num_taps": num_taps,
            "tap_max_tokens": tap_max_tokens,
        },
    )
    vllm_cfg = SimpleNamespace(
        speculative_config=spec_cfg,
        model_config=SimpleNamespace(
            model="dummy-model",
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            hf_text_config=SimpleNamespace(hidden_size=16, num_hidden_layers=4),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=64),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, mamba_cache_mode="none"),
        compilation_config=None,
    )
    spec = UniSpecVllmPluginSpeculator(vllm_config=vllm_cfg, device=torch.device(device))
    runner = SimpleNamespace(tokenizer=_DummyTok())
    return spec, runner


def test_p0_vllm_runtime_v2_ssm_rollback_and_structured_output_guards() -> None:
    """P0: runtime_v2 MUST run inspect_speculative_state_rollback_safety AND enforce structured-output K=0 clamp."""
    spec, runner = _make_mock_vllm_speculator(num_spec_steps=4)

    class _FakeShortConvLayer(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _UnsafeSsmTarget(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shortconv = _FakeShortConvLayer()
            self.p = nn.Parameter(torch.zeros(1))

    target = _UnsafeSsmTarget()
    spec.on_target_model_loaded(target, runner=runner)
    # Must detect unsafe SSM rollback even under default runtime_v2!
    assert spec._ssm_rollback_unsafe_clamped is True
    assert spec.stats["ssm_rollback_unsafe_clamped"] is True
    assert len(spec._ssm_unsafe_reasons) >= 1

    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["req_0", "req_1"],
        num_tokens=2,
        has_structured_output_reqs=False,
    )
    hs = torch.randn(2, 16)
    out = spec.propose(input_batch=ib, last_hidden_states=hs)
    assert out.shape == (2, 4)
    assert spec._last_binary_gate_k_per_req == [0, 0]

    # Now test safe target + structured output clamp
    spec2, runner2 = _make_mock_vllm_speculator(num_spec_steps=4)
    safe_target = nn.Sequential(nn.Linear(16, 16))
    spec2.on_target_model_loaded(safe_target, runner=runner2)
    assert spec2._ssm_rollback_unsafe_clamped is False

    ib_so = SimpleNamespace(
        num_reqs=2,
        req_ids=["req_so_0", "req_so_1"],
        num_tokens=2,
        has_structured_output_reqs=True,
    )
    out_so = spec2.propose(input_batch=ib_so, last_hidden_states=hs)
    assert out_so.shape == (2, 4)
    assert spec2._last_binary_gate_k_per_req == [0, 0]
    assert int(spec2.stats.get("structured_output_clamped_steps", 0)) >= 1


def test_p0_vllm_runtime_v2_chunked_prefill_has_frontier_and_abstention_minus_one() -> None:
    """P0: mid-chunked-prefill reqs must NOT warm/observe; -1 abstentions must NOT clamp to token 0."""
    spec, runner = _make_mock_vllm_speculator(num_spec_steps=4)
    spec.on_target_model_loaded(nn.Linear(16, 16), runner=runner)
    assert spec._v2_shim is not None

    # Mock DraftTokensHandler to verify abstentions map to 0 draft tokens rather than token ID 0
    class _MockDTH:
        def __init__(self) -> None:
            self._draft_tokens_by_req: dict[str, Any] = {}
            self.last_dt: torch.Tensor | None = None

        def set_draft_tokens(self, input_batch: Any, draft_tokens: torch.Tensor) -> None:
            self.last_dt = draft_tokens.clone()
            for i, rid in enumerate(input_batch.req_ids):
                self._draft_tokens_by_req[rid] = draft_tokens[i].tolist() if draft_tokens.shape[1] > 0 else []

    dth = _MockDTH()
    spec.install_draft_tokens_handler_hook(dth)

    # Req 0 is mid-chunked-prefill (`has_frontier=False`, `num_sampled=0`); Req 1 has frontier (`True`, `num_sampled=1`)
    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["chunked_0", "ready_1"],
        num_tokens=2,
        has_frontier=[False, True],
        has_structured_output_reqs=False,
    )
    hs = torch.randn(2, 16)
    num_sampled = torch.tensor([0, 1], dtype=torch.int32)
    last_sampled = torch.tensor([[0], [42]], dtype=torch.int32)

    # Force bypass on runtime so propose returns all -1 abstentions!
    spec._v2_shim.runtime.set_bypass(True)
    # Call propose with bypass active on runtime (but let runtime.propose return -1 by bypassing inside shim)
    spec._v2_shim.runtime.set_bypass(False)
    # Trigger alpha circuit breaker to force -1 abstentions from runtime.propose()
    spec._v2_shim.runtime.alpha_ema.fill_(0.0)
    spec._v2_shim.runtime.cfg.alpha_min = 0.5
    spec._v2_shim.runtime.cfg.probe_interval = 999

    out = spec.propose(
        input_batch=ib,
        last_hidden_states=hs,
        last_sampled=last_sampled,
        num_sampled=num_sampled,
    )
    # Req 0 (mid-chunked-prefill) must NOT be marked warmed or allocated!
    assert "chunked_0" not in spec._v2_warmed_rids
    assert "chunked_0" not in spec._v2_shim.slots._req_to_slot
    assert "ready_1" in spec._v2_shim.slots._req_to_slot
    # Abstained slots MUST remain -1 (NOT clamped to token 0!)
    assert bool((out == -1).all().item()), f"Abstentions were clamped to 0: {out.tolist()}"
    # DraftTokensHandler must map abstained -1 rows to 0 drafts instead of verifying token 0!
    dth.set_draft_tokens(ib, out)
    assert dth._draft_tokens_by_req["chunked_0"] == [] or dth._draft_tokens_by_req["chunked_0"] == 0
    assert dth._draft_tokens_by_req["ready_1"] == [] or dth._draft_tokens_by_req["ready_1"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA abstention handler test requires GPU")
def test_p0_vllm_runtime_v2_cuda_abstentions_never_become_token_zero() -> None:
    """P0 (Verifier #34): On CUDA, BOTH has_frontier=[False, True] AND alpha-breaker -1 MUST map to 0 drafts, never token 0."""
    spec, runner = _make_mock_vllm_speculator(num_spec_steps=4, device="cuda")
    spec.on_target_model_loaded(nn.Linear(16, 16).cuda(), runner=runner)
    assert spec._v2_shim is not None

    class _MockDTH:
        def __init__(self) -> None:
            self._draft_tokens_by_req: dict[str, Any] = {}

        def set_draft_tokens(self, input_batch: Any, draft_tokens: torch.Tensor) -> None:
            for i, rid in enumerate(input_batch.req_ids):
                self._draft_tokens_by_req[rid] = draft_tokens[i].cpu().tolist() if draft_tokens.shape[1] > 0 else []

    dth = _MockDTH()
    spec.install_draft_tokens_handler_hook(dth)

    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["chunked_cuda", "ready_cuda"],
        num_tokens=2,
        has_frontier=[False, True],
        has_structured_output_reqs=False,
    )
    hs = torch.randn(2, 16, device="cuda")
    num_sampled = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    last_sampled = torch.tensor([[0], [42]], dtype=torch.int32, device="cuda")

    # Case 1: Mixed has_frontier=[False, True] with healthy alpha on CUDA
    out1 = spec.propose(input_batch=ib, last_hidden_states=hs, last_sampled=last_sampled, num_sampled=num_sampled)
    assert bool((out1[0] == -1).all().item())
    assert bool((out1[1] >= 0).all().item())
    dth.set_draft_tokens(ib, out1)
    assert dth._draft_tokens_by_req["chunked_cuda"] == [] or dth._draft_tokens_by_req["chunked_cuda"] == 0
    assert len(dth._draft_tokens_by_req["ready_cuda"]) == 4

    # Case 2: Alpha circuit breaker fires on CUDA (all -1) with has_frontier=[True, True]
    spec._v2_shim.runtime.alpha_ema.fill_(0.0)
    spec._v2_shim.runtime.cfg.alpha_min = 0.5
    spec._v2_shim.runtime.cfg.probe_interval = 999
    ib2 = SimpleNamespace(
        num_reqs=2,
        req_ids=["ready_a", "ready_b"],
        num_tokens=2,
        has_frontier=[True, True],
        has_structured_output_reqs=False,
    )
    out2 = spec.propose(input_batch=ib2, last_hidden_states=hs, last_sampled=last_sampled, num_sampled=torch.tensor([1, 1], dtype=torch.int32, device="cuda"))
    assert bool((out2 == -1).all().item())
    dth.set_draft_tokens(ib2, out2)
    assert dth._draft_tokens_by_req["ready_a"] == [] or dth._draft_tokens_by_req["ready_a"] == 0
    assert dth._draft_tokens_by_req["ready_b"] == [] or dth._draft_tokens_by_req["ready_b"] == 0


def test_p0_vllm_rejection_sampler_hook_no_cross_request_logit_bleed_and_exact_lse() -> None:
    """P0: starts+offs must clamp to cu[i+1]-1 (zero cross-request bleed) and normalize against FULL-row logsumexp."""
    spec, runner = _make_mock_vllm_speculator(num_spec_steps=3)
    spec.on_target_model_loaded(nn.Linear(16, 16), runner=runner)
    assert spec._v2_shim is not None

    class _MockRS:
        def __call__(self, logits: torch.Tensor, input_batch: Any) -> str:
            return "ok"

    rs = _MockRS()
    spec.install_v2_rejection_sampler_hook(rs)

    # Req 0 has ONLY 1 logit (row 0, peak at token 5); Req 1 has 4 logits (rows 1..4, peak at token 99!)
    V = 64
    logits = torch.zeros((5, V), dtype=torch.float32)
    logits[0, 5] = 8.0
    logits[1:, 60] = 9.0  # Secret token belonging ONLY to Req 1!
    cu = torch.tensor([0, 1, 5], dtype=torch.int32)
    ib = SimpleNamespace(num_reqs=2, req_ids=["tenant_A", "tenant_B"], cu_num_logits=cu)

    _ = rs(logits, ib)
    tk_ids = spec._v2_shim._pending_topk_ids
    tk_lp = spec._v2_shim._pending_topk_lp
    assert tk_ids is not None and tk_lp is not None
    # Req 0 has k_win=4 slots: pos 0 valid (peak=5), pos 1..3 MUST be masked to -1 (NEVER token 60 from Req 1!)
    assert int(tk_ids[0, 0, 0].item()) == 5
    assert bool((tk_ids[0, 1:, :] == -1).all().item()), f"Cross-request logit bleed: {tk_ids[0].tolist()}"
    assert not bool((tk_ids[0] == 60).any().item())
    # Exact full-row log-sum-exp check: true log_softmax(logits[0])[5] != top-16-only log_softmax!
    true_lp0 = float(F.log_softmax(logits[0], dim=-1)[5].item())
    got_lp0 = float(tk_lp[0, 0, 0].float().item())
    # With V=64, tail of 48 zeros adds substantial mass; full-row LSE must match true_lp0 within bf16 precision
    assert abs(got_lp0 - true_lp0) < 0.03, f"Expected full-row LSE {true_lp0:.4f}, got {got_lp0:.4f}"


def test_p0_multilayer_tap_tail_retention_and_no_drop_when_n_hs_gt_max_tokens() -> None:
    """P0: StaticMultiLayerTapBuffer must retain TAIL max_tokens and vllm_plugin must NOT drop hidden capture."""

    class _Block(nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.lin = nn.Linear(16, 16, bias=False)
            nn.init.eye_(self.lin.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x) + float(self.idx + 1)

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block(i) for i in range(6)])
            self.model.norm = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for lyr in self.model.layers:
                x = lyr(x)
            return self.model.norm(x)

    m = _Model()
    tap = StaticMultiLayerTapBuffer(m, hidden_size=16, max_tokens=8, num_taps=4, device="cpu", dtype=torch.float32)
    assert tap.num_taps == 4
    # Feed 20 tokens (> max_tokens=8) where token t has distinct value t
    x = torch.arange(20, dtype=torch.float32).unsqueeze(1).expand(20, 16).clone()
    out_h = m(x)

    # Tail 8 tokens (original indices 12..19) must be retained — NOT 0..7!
    assert tap.tail_start_offset(20) == 12
    views = tap.get_tapped_views(20)
    assert views[0].shape == (8, 16)
    # Final norm tap (views[-1]) last token must equal out_h[19] (frontier token P-1), NOT out_h[7]!
    assert torch.allclose(views[-1][-1], out_h[19], atol=1e-4)

    # Gather mixed indices: idx 3 (outside tail -> fallback_last_hidden) and idx 19 (inside tail -> exact 4-tap)
    gathered = tap.gather_tapped_hidden(
        torch.tensor([3, 19], dtype=torch.long),
        total_tokens=20,
        fallback_last_hidden=out_h,
    )
    assert gathered is not None and gathered.shape == (2, 4 * 16)
    assert torch.allclose(gathered[1, -16:], out_h[19], atol=1e-4)
    assert torch.allclose(gathered[0, :16], out_h[3], atol=1e-4)
    tap.remove()

    # Verify vllm_plugin.py does NOT drop h_obs to None when n_hs > tap.max_tokens
    spec, runner = _make_mock_vllm_speculator(num_spec_steps=3, num_taps=4, tap_max_tokens=8)
    spec.on_target_model_loaded(m, runner=runner)
    assert spec._v2_multi_tap is not None and spec._v2_multi_tap.max_tokens == 8
    _ = m(x)  # populate 20 tokens > 8
    ib = SimpleNamespace(
        num_reqs=2,
        req_ids=["r0", "r1"],
        num_tokens=20,
        query_start_loc=torch.tensor([0, 4, 20], dtype=torch.int32),
        has_structured_output_reqs=False,
    )
    _ = spec.propose(input_batch=ib, last_hidden_states=out_h)
    assert spec._v2_shim is not None
    # Hidden states must have been ingested (NOT dropped to None!)
    assert int(spec._v2_shim.runtime.core.bridge.ema_count.item()) >= 2


# ---------------------------------------------------------------------------
# P0 Tests: SlotTable DMA ring, AsyncAdapterTrainer dedup/FP8/watchdog, SuffixRing, HUD, Tenant, Warmup, HFShim
# ---------------------------------------------------------------------------


def test_p0_slot_table_ring_no_dma_clobber() -> None:
    """P0: Back-to-back stage_slots() calls must return non-aliasing tensors from distinct ring buffers."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = SlotTable(max_slots=16, device=dev, ring_size=4)
    t1 = st.stage_slots([1, 2, 3])
    t2 = st.stage_slots([9, 8, 7])
    t3 = st.stage_slots([4, 5])
    # Earlier returned device slices must NEVER be clobbered by subsequent stage_slots calls!
    assert t1.cpu().tolist() == [1, 2, 3]
    assert t2.cpu().tolist() == [9, 8, 7]
    assert t3.cpu().tolist() == [4, 5]
    # Rapid wrap-around across > ring_size transfers must stay bit-exact
    for k in range(20):
        vals = [k % 16, (k + 3) % 16, (k + 7) % 16]
        tk = st.stage_slots(vals)
        assert tk.cpu().tolist() == vals


def test_p0_async_trainer_is_new_index0_collision_and_masked_topk_ctx() -> None:
    """P0: Duplicate leading rows (is_new=False) must NOT collide with index 0 or overwrite live topk/ctx/z!"""
    rt = _make_runtime(device="cpu", hidden_dim=32, enable_online_training=True)
    assert rt.trainer is not None
    tr = rt.trainer

    z0 = torch.full((1, 5, tr.d_u), 1.5, dtype=tr.dtype)
    toks0 = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int32)
    h0 = torch.full((1, 32), 2.0, dtype=torch.float32)
    tk_ids0 = torch.full((1, 5, 16), 77, dtype=torch.int32)
    tk_lp0 = torch.full((1, 5, 16), -0.5, dtype=torch.bfloat16)
    ctx0 = torch.full((1, tr.gear2_ctx_len), 55, dtype=torch.int32)
    cring0 = torch.full((1, tr.ctx_window, tr.ctx_dim), 3.0, dtype=tr.dtype)
    clen0 = torch.tensor([5], dtype=torch.int32)

    # Ingest unique burst #0 -> lands at fifo_idx 0
    tr.ingest_gpu(z0, toks0, h_raw=h0, topk_ids=tk_ids0, topk_lp=tk_lp0, ctx_toks=ctx0, ctx_ring=cring0, ctx_len=clen0)
    assert int(tr._fifo_ptr.item()) == 1

    # Now ingest batch of 2 where row 0 is a DUPLICATE of burst #0 (with poisoned sentinel values!)
    # and row 1 is a BRAND NEW burst #1!
    z_mix = torch.cat([torch.full((1, 5, tr.d_u), -99.0, dtype=tr.dtype), torch.full((1, 5, tr.d_u), 4.5, dtype=tr.dtype)], dim=0)
    toks_mix = torch.tensor([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]], dtype=torch.int32)
    h_mix = torch.cat([torch.full((1, 32), -99.0), torch.full((1, 32), 6.0)], dim=0)
    tk_ids_mix = torch.cat([torch.full((1, 5, 16), 99, dtype=torch.int32), torch.full((1, 5, 16), 88, dtype=torch.int32)], dim=0)
    tk_lp_mix = torch.cat([torch.full((1, 5, 16), -19.0, dtype=torch.bfloat16), torch.full((1, 5, 16), -0.25, dtype=torch.bfloat16)], dim=0)
    ctx_mix = torch.cat([torch.full((1, tr.gear2_ctx_len), 55, dtype=torch.int32), torch.full((1, tr.gear2_ctx_len), 66, dtype=torch.int32)], dim=0)
    cring_mix = torch.cat([torch.full((1, tr.ctx_window, tr.ctx_dim), -99.0, dtype=tr.dtype), torch.full((1, tr.ctx_window, tr.ctx_dim), 7.0, dtype=tr.dtype)], dim=0)
    clen_mix = torch.tensor([9, 12], dtype=torch.int32)

    tr.ingest_gpu(z_mix, toks_mix, h_raw=h_mix, topk_ids=tk_ids_mix, topk_lp=tk_lp_mix, ctx_toks=ctx_mix, ctx_ring=cring_mix, ctx_len=clen_mix)
    assert int(tr._fifo_ptr.item()) == 2
    # Slot 0 MUST remain untouched (burst #0) — zero collision!
    assert float(tr.buf_z[0, 0, 0].item()) == pytest.approx(1.5, abs=1e-2)
    assert int(tr.buf_toks[0, 0].item()) == 10
    assert int(tr.buf_topk_ids[0, 0, 0].item()) == 77
    assert int(tr.buf_ctx_toks[0, 0].item()) == 55
    assert int(tr.buf_ctx_len[0].item()) == 5
    # Slot 1 MUST hold burst #1 cleanly — never overwritten by row 0 duplicate!
    assert float(tr.buf_z[1, 0, 0].item()) == pytest.approx(4.5, abs=1e-2)
    assert int(tr.buf_toks[1, 0].item()) == 20
    assert int(tr.buf_topk_ids[1, 0, 0].item()) == 88
    assert int(tr.buf_ctx_toks[1, 0].item()) == 66
    assert int(tr.buf_ctx_len[1].item()) == 12


def test_p0_gear2_fp8_w2_cache_rebuilds_on_swap() -> None:
    """P0: Gear-2 swap MUST rebuild blk._fp8_w2 so L2<110MB FP8-cached GPUs never serve stale weights."""
    rt = _make_runtime(device="cpu", hidden_dim=32, enable_online_training=True)
    assert rt.core is not None and rt.trainer is not None
    # Install a mock FP8 pack on block 0 to verify rebuild is called on Gear-2 swap (works on CPU & GPU!)
    blk0 = rt.core.backbone.blocks[0]
    if hasattr(torch, "float8_e4m3fn"):
        blk0._fp8_w2 = _Fp8WeightPack(blk0.w2.weight, None)
        old_pack = blk0._fp8_w2
        with torch.no_grad():
            rt.trainer.shadow_w2_a[0].weight.fill_(0.5)
            rt.trainer.shadow_w2_b[0].weight.fill_(0.5)
            rt.trainer._g2_swap_dirty = True
            rt.trainer._swap_ready = True
        assert rt.trainer.maybe_swap_live_weights() is True
        assert blk0._fp8_w2 is not old_pack, "blk._fp8_w2 was NOT rebuilt on Gear-2 swap!"
        assert not torch.equal(blk0._fp8_w2.w_t.view(torch.uint8), old_pack.w_t.view(torch.uint8))


def test_p0_suffix_ring_append_tokens_no_double_increment() -> None:
    """P0: _GpuTier1SuffixRing.append_tokens for T > 16 must increment lens[s] ONCE and respect valid_slot."""
    rt = _make_runtime(device="cpu", hidden_dim=None, enable_online_training=False)
    assert rt.tier1 is not None
    slots = torch.tensor([0, 1], dtype=torch.long)
    toks = torch.arange(1, 26, dtype=torch.int32).unsqueeze(0).expand(2, 25).clone()  # T = 25 > 16
    valid = torch.tensor([True, False], dtype=torch.bool)
    rt.tier1.append_tokens(slots, toks, valid_slot=valid)
    assert int(rt.tier1.lens[0].item()) == 25, f"Double increment bug: lens[0]={int(rt.tier1.lens[0].item())}"
    assert int(rt.tier1.lens[1].item()) == 0, f"Invalid slot mutated: lens[1]={int(rt.tier1.lens[1].item())}"


def test_p0_tenant_isolation_and_reset_tenant_zero_leakage() -> None:
    """P0: Default request-local & per-tenant isolation + reset_tenant prevent cross-tenant leakage (2612.26615)."""
    # 1. Default mode is strictly request_local
    rt_def = _make_runtime(device="cpu", hidden_dim=32)
    assert rt_def.cfg.tenant_isolation_mode == "request_local"

    # 2. Per-tenant mode: Tenant A's secret suffix & online adapter weights MUST NOT leak to Tenant B
    rt = _make_runtime(device="cpu", hidden_dim=32, tenant_isolation_mode="per_tenant", enable_online_training=True)
    assert rt.trainer is not None and rt.tier1 is not None and rt.tenant_suffix_cache is not None
    rt.bind_slot_tenant(0, "tenant_A")
    rt.bind_slot_tenant(1, "tenant_B")

    secret = [41, 42, 43, 99, 98, 97, 96, 95]
    rt.warmup_prompt(0, torch.tensor(secret + [41, 42, 43], dtype=torch.int32))
    # Observe Tenant A alone with distinct bursts so dedup admits them and Tenant A's adapter trains
    for step in range(8):
        rt.observe(
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([[41, 42, 43, (90 + step) % 120, (80 + step) % 120]], dtype=torch.int32),
            hidden=torch.randn(1, 32),
        )
    rt.trainer.maybe_trigger_train(force_sync=True)
    w_res_a = rt.core.w_res.detach().clone()
    assert float(w_res_a.abs().sum().item()) > 0.0

    # Tenant B must see ZERO of Tenant A's suffix cache
    assert rt.tenant_suffix_cache.query_candidates("tenant_B", [41, 42, 43]) == []
    assert len(rt.tenant_suffix_cache.query_candidates("tenant_A", [41, 42, 43])) > 0

    # Mixed-tenant batch (slots 0 & 1 together) must block online gradient ingestion!
    prev_ing = rt.trainer._total_ingested_cpu
    rt.observe(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([[41, 42], [51, 52]], dtype=torch.int32),
        hidden=torch.randn(2, 32),
    )
    assert rt._mixed_tenant_batch_blocked >= 1
    assert rt.trainer._total_ingested_cpu == prev_ing

    # reset_tenant("tenant_A") must wipe Tenant A's slot, suffix cache, and adapter weights completely!
    cleared = rt.reset_tenant("tenant_A")
    assert cleared == 1
    assert rt.tenant_suffix_cache.query_candidates("tenant_A", [41, 42, 43]) == []
    assert int(rt.tier1.lens[0].item()) == 0
    assert float(rt.core.w_res.abs().sum().item()) == 0.0


def test_p0_live_poisoning_watchdog_triggers_rollback_and_cooldown() -> None:
    """P0: Live poisoning watchdog wired into observe() rolls back to LKG & pauses training during cooldown."""
    rt = _make_runtime(device="cpu", hidden_dim=32, enable_online_training=True)
    assert rt.trainer is not None and rt.core is not None
    s0 = torch.tensor([0], dtype=torch.int32)
    # Train normally to build swaps >= 10 (first 3 steps accumulate min_samples_to_train=4)
    for i in range(15):
        toks = torch.tensor([[10 + (i % 20), 11 + (i % 20), 12 + (i % 5)]], dtype=torch.int32)
        rt.observe(s0, toks, accepted_mask=torch.tensor([0.8]), hidden=torch.randn(1, 32))
        rt.trainer.maybe_trigger_train(force_sync=True)
    assert rt.trainer._swaps_applied >= 10
    prev_resets = rt.trainer.watchdog_resets
    # Corrupt alpha_ema to simulate sustained poisoning collapse -> live observe() triggers watchdog!
    rt.alpha_ema.fill_(0.01)
    rt.observe(s0, torch.tensor([[5, 6, 7]], dtype=torch.int32), accepted_mask=torch.tensor([0.0]), hidden=torch.randn(1, 32))
    assert rt.trainer.watchdog_resets > prev_resets
    assert rt.trainer._poison_cooldown_steps > 0
    # During cooldown, non-forced training must stay paused
    assert rt.trainer.maybe_trigger_train(force_sync=False) is False


def test_p0_lifted_prompt_warmup_above_36_tokens() -> None:
    """P0: Neural prompt warmup must NOT be clamped to 36 tokens (supports 512-1024)."""
    rt = _make_runtime(device="cpu", hidden_dim=None, prompt_s2_warmup_tokens=512, enable_online_training=False)
    # Bias GRU update gate slightly positive (`z ≈ 0.88`) so long-range prompt memory persists over 512 tokens
    with torch.no_grad():
        for blk in rt.core.backbone.blocks:
            d = rt.core.cfg.d_u
            blk.gru.bias_ih_l0.data[d : 2 * d].fill_(2.5)
    base = torch.arange(1, 513, dtype=torch.int32) % 120 + 1
    p1 = base.clone()
    p2 = base.clone()
    # Differ ONLY at position 400 (112 tokens before the end — well outside old 36-token clamp!)
    p2[400] = (p2[400] % 100) + 20
    rt.warmup_prompt(0, p1)
    rt.warmup_prompt(1, p2)
    diff_512 = (rt.committed_state[0] - rt.committed_state[1]).abs().max().item()
    assert diff_512 > 1e-4, f"Prompt warmup appears clamped to 36 tokens (diff_512={diff_512})!"
    # Control: if explicitly configured to 36 tokens, position 400 must produce exact 0.0 diff!
    rt.cfg.prompt_s2_warmup_tokens = 36
    rt.warmup_prompt(0, p1)
    rt.warmup_prompt(1, p2)
    diff_36 = (rt.committed_state[0] - rt.committed_state[1]).abs().max().item()
    assert diff_36 == 0.0


def test_p0_hf_shim_rejects_past_kv_without_crop_and_supports_tuple_kv() -> None:
    """P0: HFUniSpecShim must fail loudly when past_kv lacks .crop() (zero silent KV corruption)."""

    class _NoCropCache:
        def get_seq_length(self) -> int:
            return 20

    class _BadModel:
        def forward(self, input_ids: torch.Tensor, past_key_values: Any = None, use_cache: bool = True) -> Any:
            B, T = input_ids.shape
            logits = torch.zeros((B, T, 128))
            logits[:, :, 7] = 5.0
            return SimpleNamespace(logits=logits, past_key_values=_NoCropCache())

        __call__ = forward

    rt = _make_runtime(device="cpu", hidden_dim=None, enable_online_training=False)
    shim = HFUniSpecShim(runtime=rt)
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with pytest.raises(RuntimeError, match=r"missing `\.crop\(\)`"):
        shim.generate_speculative(_BadModel(), prompt, max_new_tokens=6, K=3, temperature=0.0)

    # Tuple (k, v) cache MUST be safely sliced on rejection without raising!
    k0 = torch.randn(1, 2, 10, 8)
    v0 = torch.randn(1, 2, 10, 8)
    cropped = HFUniSpecShim._rollback_past_kv(((k0, v0),), cur_len=6, drop_n=4)
    assert cropped[0][0].shape == (1, 2, 6, 8)
    assert cropped[0][1].shape == (1, 2, 6, 8)


def test_p0_t_gt_0_exact_rejection_distribution_invariance() -> None:
    """P0/P1: Both point-mass and DSpruce-calibrated q(d) rejection sampling MUST match exact target p(x) at T>0."""
    torch.manual_seed(1234)
    V = 8
    T = 0.85
    target_logits = torch.tensor([[2.4, 1.8, 1.1, 0.5, -0.2, -0.7, -1.1, -1.8]], dtype=torch.float32)
    p_true = F.softmax(target_logits[0] / T, dim=-1)

    # Build a mismatched draft distribution via DSpruce exact shortlist normalization (shortlist size M=4 < V=8)
    draft_full_logits = torch.tensor([[1.0, 2.5, 0.2, 1.9, -0.4, 0.8, -1.5, 0.1]], dtype=torch.float32)
    shortlist_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    q_s, q_tail, _ = dspruce_exact_from_full_logits(draft_full_logits, shortlist_ids, temperature=T)
    q_ref = F.softmax(draft_full_logits[0] / T, dim=-1)
    assert torch.allclose(q_s[0], q_ref[shortlist_ids], atol=1e-5)
    assert float((q_s[0].sum() + q_tail[0].sum()).item()) == pytest.approx(1.0, abs=1e-5)

    # Monte Carlo distributional invariance check (N=12000 samples) for exact coupled rejection sampling
    gen = torch.Generator().manual_seed(42)
    n_samples = 12000
    counts_q = torch.zeros(V, dtype=torch.float64)
    v_logits = torch.cat([target_logits, target_logits], dim=0)  # [2, V]
    q_mat = q_ref.unsqueeze(0)
    for _ in range(n_samples):
        d_tok = int(torch.multinomial(q_ref, 1, generator=gen).item())
        acc, bonus = HFUniSpecShim.verify_draft_tokens_lossless(
            v_logits, [d_tok], temperature=T, draft_probs=q_mat, generator=gen
        )
        first_emitted = acc[0] if acc else bonus
        counts_q[first_emitted] += 1.0
    emp_p = (counts_q / n_samples).float()
    tv_dist = 0.5 * float((emp_p - p_true).abs().sum().item())
    assert tv_dist < 0.025, f"T>0 exact rejection distribution drifted: TV={tv_dist:.4f}, emp={emp_p.tolist()}, true={p_true.tolist()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Zero-sync HUD CUDA test requires GPU")
def test_p0_hud_get_metrics_zero_sync_cuda() -> None:
    """P0: 2 Hz HUD get_metrics(allow_gpu_sync=False) must execute ZERO GPU syncs."""
    rt = _make_runtime(device="cuda", hidden_dim=32, enable_online_training=False)
    s0 = torch.tensor([0], dtype=torch.int32, device="cuda")
    rt.observe(s0, torch.tensor([[5, 6]], dtype=torch.int32, device="cuda"), hidden=torch.randn(1, 32, device="cuda"))
    _ = rt.propose(s0, K=3)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        m = rt.get_metrics(allow_gpu_sync=False)
        assert m["observe_steps"] >= 1
        assert m["propose_steps"] >= 1
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ---------------------------------------------------------------------------
# P1 Tests: Core1DS2-Next upgrades (VRAM buf_h, Ridge, Two-Scale 900K, Parallel, CalTree-LR, MoE abstention)
# ---------------------------------------------------------------------------


def test_p1_buf_h_bf16_and_projected_vram_reduction() -> None:
    """P1: BF16 buf_h cuts VRAM 2x vs FP32; projected mode cuts 4-tap buf_h VRAM ~16-40x while training cleanly."""
    rt_fp32 = _make_runtime(device="cpu", hidden_dim=64, num_taps=4, buf_h_mode="fp32")
    rt_bf16 = _make_runtime(device="cpu", hidden_dim=64, num_taps=4, buf_h_mode="bf16")
    rt_proj = _make_runtime(device="cpu", hidden_dim=64, num_taps=4, buf_h_mode="projected")
    assert rt_fp32.trainer is not None and rt_bf16.trainer is not None and rt_proj.trainer is not None
    b_fp32 = rt_fp32.trainer.buf_h.numel() * rt_fp32.trainer.buf_h.element_size()
    b_bf16 = rt_bf16.trainer.buf_h.numel() * rt_bf16.trainer.buf_h.element_size()
    b_proj = rt_proj.trainer.buf_h.numel() * rt_proj.trainer.buf_h.element_size()
    assert b_bf16 == b_fp32 // 2
    assert b_proj <= b_fp32 // 16  # 4*64=256d fp32 -> 32d bf16 = 16x smaller (40x+ on D=5120!)
    # Verify projected mode ingests and runs shadow training cleanly with finite weights
    s0 = torch.tensor([0], dtype=torch.int32)
    for i in range(8):
        rt_proj.observe(s0, torch.tensor([[10 + i, 11 + i, 12 + i]], dtype=torch.int32), hidden=torch.randn(1, 4, 64))
    rt_proj.trainer.maybe_trigger_train(force_sync=True)
    assert bool(torch.isfinite(rt_proj.core.bridge.fc2.weight).all().item())


def test_p1_opaque_feature_bridge_ridge_warmstart_gru_input_and_dash_carry() -> None:
    """P1: Prefill Ridge warm-start eliminates 256-step cold dead zone; GRU-input h_t & DASH carry work."""
    torch.manual_seed(0)
    br = OpaqueFeatureBridge(target_dim=32, d_u=64, k_horizons=4, bottleneck=32, ema_warmup=256)
    # Synthetic linear signal: target_delta_z = u @ W_true
    h_pre = torch.randn(48, 32)
    w_true = torch.randn(32, 64) * 0.3
    with torch.no_grad():
        hn = F.rms_norm((h_pre - h_pre.mean(0)) / (h_pre.var(0, unbiased=False).sqrt() + 1e-4), (32,))
        u = F.silu(br.fc1(hn))
        target_dz = u @ w_true

    # Before ridge warm-start: output is 0
    assert float(br(h_pre[:4]).abs().max().item()) == 0.0
    # Edge case (Verifier #34): L <= skip_bos must return False without modifying weights!
    assert br.fit_prefill_ridge(torch.randn(3, 32), torch.randn(3, 64), skip_bos=4) is False
    assert br.fit_prefill_ridge(torch.randn(4, 32), torch.randn(4, 64), skip_bos=4) is False
    assert int(br.ridge_n_obs.item()) == 0
    assert float(br.fc2.weight.abs().max().item()) == 0.0
    # Fit closed-form prefill Ridge -> immediately active on Token #1 (no 256-step dead zone!)
    assert br.fit_prefill_ridge(h_pre, target_dz, ridge_lambda=0.05, skip_bos=4) is True
    assert int(br.ridge_n_obs.item()) == 44
    pred = br(h_pre[4:])[:, 0, :]
    mse_zero = float(target_dz[4:].pow(2).mean().item())
    mse_ridge = float((pred - target_dz[4:]).pow(2).mean().item())
    assert mse_ridge < 0.25 * mse_zero, f"Prefill ridge failed to reduce residual MSE: {mse_ridge:.4f} vs {mse_zero:.4f}"

    # Verify GRU-input h_t modulation & DASH rejected-h carry modulate outputs cleanly once non-zero
    br.h_to_gru_in.weight.data.fill_(0.05)
    br.rejected_h_proj.weight.data.fill_(0.05)
    g_in = br.project_gru_input(h_pre[:2])
    r_carry = br.project_rejected_carry(h_pre[:2])
    assert g_in is not None and float(g_in.abs().sum().item()) > 0.0
    assert r_carry is not None and float(r_carry.abs().sum().item()) > 0.0

    # Verify runtime wires DASH rejected-h carry end-to-end
    rt = _make_runtime(device="cpu", hidden_dim=32, enable_online_training=False)
    rt.set_slot_rejected_hidden(torch.tensor([0], dtype=torch.int32), torch.randn(1, 32))
    assert bool(rt.slot_has_rejected_h[0].item()) is True
    _ = rt.propose(torch.tensor([0], dtype=torch.int32), K=3)
    # Next observe clears stale rejected-h flag
    rt.observe(torch.tensor([0], dtype=torch.int32), torch.tensor([[5]], dtype=torch.int32), hidden=torch.randn(1, 32))
    assert bool(rt.slot_has_rejected_h[0].item()) is False


def test_p1_two_scale_context_bridge_900k_1m_pos_and_multiturn_agentic_drift() -> None:
    """P1 + Board #26: Two-Scale (Near-64 + Salient-Far-64) must stay finite & sharp at pos=900K-1M across multi-turn agentic growth."""
    torch.manual_seed(7)
    br = OpaqueContextBridge(d_u=64, ctx_dim=32, n_heads=4, window=64, far_window=64, use_recency_bias=True)
    # Give o_proj non-zero orthogonal weights so attention outputs are tested directly
    nn.init.orthogonal_(br.o_proj.weight, gain=0.5)

    # 1. Stress test across FP32, BF16, and FP16 at pos = 900_000 and 1_000_000!
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        br_dt = OpaqueContextBridge(d_u=64, ctx_dim=32, n_heads=4, window=64, far_window=64, use_recency_bias=True)
        nn.init.orthogonal_(br_dt.o_proj.weight, gain=0.5)
        br_dt = br_dt.to(dtype=dt)
        z = torch.randn(2, 64, dtype=dt)
        near = torch.randn(2, 64, 32, dtype=dt)
        far = torch.randn(2, 64, 32, dtype=dt)
        # Deliberately pass huge clen (900_000) & huge absolute positions (0..900_000, cur_pos=1_000_000)
        clen = torch.tensor([900_000, 1_000_000], dtype=torch.int64)
        flen = torch.tensor([64, 64], dtype=torch.int64)
        cur_pos = torch.tensor([900_000, 1_000_000], dtype=torch.int64)
        far_pos = torch.linspace(0, 899_000, 64, dtype=torch.int64).unsqueeze(0).expand(2, 64)
        out = br_dt(z, near, clen, far_ring=far, far_len=flen, cur_pos=cur_pos, far_positions=far_pos)
        assert out.shape == (2, 64)
        assert bool(torch.isfinite(out).all().item()), f"Overflow/NaN at 900K-1M pos in {dt}!"
        assert float(out.float().abs().max().item()) > 1e-5, f"Recency bias underflowed output to 0 in {dt}!"

        # Hostile NaN/Inf in near_ring, far_ring, and z MUST be sanitized cleanly (Verifier #34)
        near_bad = near.clone()
        near_bad[0, 0, 0] = float("nan")
        near_bad[1, 3, 2] = float("inf")
        far_bad = far.clone()
        far_bad[0, 1, 1] = float("-inf")
        far_bad[1, 2, 0] = float("nan")
        z_bad = z.clone()
        z_bad[0, 0] = float("nan")
        out_bad = br_dt(z_bad, near_bad, clen, far_ring=far_bad, far_len=flen, cur_pos=cur_pos, far_positions=far_pos)
        assert bool(torch.isfinite(out_bad).all().item()), f"NaN/Inf propagated in OpaqueContextBridge ({dt})!"

    # 2. Verify salient far-anchor needle retrieval at pos = 900_000:
    # Plant a high-salience needle at position 42 in a 512-token prefill; select_salient_far_anchors must retain it!
    h_prefill = torch.randn(512, 32) * 0.1
    needle = torch.ones(32) * 8.0
    h_prefill[42] = needle
    anchors = OpaqueContextBridge.select_salient_far_anchors(h_prefill, k_anchors=64)
    assert anchors.shape == (64, 32)
    dists = (anchors - needle.unsqueeze(0)).norm(dim=-1)
    assert float(dists.min().item()) < 1e-4, "Salient-Far anchor selector missed the high-salience needle!"

    # 3. Multi-turn growing-context agentic trajectory (simulating 60 turns growing up to pos=900_000) + tenant isolation!
    rt = _make_runtime(device="cpu", hidden_dim=32, tenant_isolation_mode="per_tenant", ctx_window=64, far_ctx_window=64)
    rt.bind_slot_tenant(0, "agent_tenant_1")
    rt.bind_slot_tenant(1, "agent_tenant_2")
    p_toks = torch.arange(1, 201, dtype=torch.int32) % 100 + 1
    p_h = torch.randn(200, 32) * 0.2
    p_h[17] = torch.ones(32) * 6.0  # salient tool-schema anchor
    rt.warmup_prompt(0, p_toks, prompt_hidden=p_h)
    assert int(rt.slot_far_len[0].item()) == 64

    # Simulate growing agentic turns pushing absolute positions from 200 -> 900_000
    s0 = torch.tensor([0], dtype=torch.int32)
    for turn in range(30):
        pos_now = 200 + turn * 30_000  # reaches ~900_000
        turn_toks = torch.tensor([[(turn * 3 + j) % 100 + 1 for j in range(4)]], dtype=torch.int32)
        turn_h = torch.randn(1, 4, 32) * 0.25
        rt.observe(s0, turn_toks, hidden=turn_h)
        # Verify Two-Scale bridge remains finite & bounded at simulated pos_now up to 900K
        z0 = rt.committed_z[0:1]
        out_ctx = rt.core.ctx_bridge(
            z0,
            rt.slot_ctx_ring[0:1],
            rt.slot_ctx_len[0:1],
            far_ring=rt.slot_far_ring[0:1],
            far_len=rt.slot_far_len[0:1],
            cur_pos=torch.tensor([pos_now], dtype=torch.int64),
            far_positions=torch.arange(64, dtype=torch.int64).unsqueeze(0),
        )
        assert bool(torch.isfinite(out_ctx).all().item())
        drafts = rt.propose(s0, K=4)
        assert drafts.shape == (1, 4) and bool((drafts >= -1).all().item())
    # Tenant 2's slot far-ring must remain completely empty (zero cross-tenant anchor bleed!)
    assert int(rt.slot_far_len[1].item()) == 0


def test_p1_hot_vocab_dspruce_gumbo_and_parallel_multi_horizon_readout() -> None:
    """P1: HotVocabHead + DSpruce + Gumbo + Core1DS2-Parallel 1-pass multi-horizon causal readout."""
    # 1. HotVocabHead + DSpruce probability conservation + Gumbo candidate selection
    hv = HotVocabHead(d_u=64, shortlist_size=32)
    n_pop = hv.populate_shortlist(list(range(1, 25)))
    assert n_pop == 24
    z = torch.randn(3, 64)
    q_s, q_tail, logits_s = hv.score_shortlist(z, temperature=0.8)
    assert torch.allclose(q_s.sum(dim=-1, keepdim=True) + q_tail, torch.ones(3, 1), atol=1e-5)
    # Gumbo selection must pick valid indices in [0, 32)
    g_idx, g_scores = gumbo_select_tree_candidates(torch.log(q_s.clamp(min=1e-12)), budget=4)
    assert g_idx.shape == (3, 4) and g_scores.shape == (3, 4)
    assert bool((g_scores[:, :-1] >= g_scores[:, 1:]).all().item())

    # 2. Core1DS2-Parallel 1-pass multi-horizon readout: verify strict causality across K horizons
    phead = ParallelMultiHorizonHead(d_u=64, k_horizons=5)
    nn.init.normal_(phead.causal_conv.weight, std=0.2)
    nn.init.normal_(phead.gate_proj.weight, std=0.2)
    z0 = torch.randn(2, 64)
    bd1 = torch.zeros(2, 5, 64)
    bd2 = bd1.clone()
    bd2[:, 3, :] = 5.0  # Perturb ONLY horizon slot 3
    out1 = phead(z0, K=5, b_deltas=bd1)
    out2 = phead(z0, K=5, b_deltas=bd2)
    # Horizons 0, 1, 2 MUST be strictly identical (causal conv never leaks future slots backward!)
    assert torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-6)
    # Horizons 3, 4 MUST reflect the causal injection
    assert float((out1[:, 3:, :] - out2[:, 3:, :]).abs().max().item()) > 1e-4

    # 3. End-to-end parallel propose on UniSpecRuntime (and zero-sync on CUDA if available!)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rt_p = _make_runtime(device=dev, hidden_dim=32, enable_parallel_readout=True, hot_vocab_size=32, enable_online_training=False)
    rt_p.cfg.enable_lazy_neural_flush = False
    rt_p.core.hot_vocab.populate_shortlist(list(range(1, 25)))
    slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    rt_p.observe(slots, torch.tensor([[5, 6], [7, 8]], dtype=torch.int32, device=dev), hidden=torch.randn(2, 32, device=dev))
    if dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        d = rt_p.propose(slots, K=5)
    finally:
        if dev == "cuda":
            torch.cuda.set_sync_debug_mode("default")
    assert d.shape == (2, 5)
    assert bool(((d >= 0) & (d < 128)).all().item())


def test_p1_caltree_lr_frozen_portfolio_draft_bridge_and_high_batch_moe_abstention() -> None:
    """P1: CalTree-LR, FrozenTreePortfolio, DraftBridge copy re-entry, and MoE/fast-model/high-batch abstention."""
    # 1. CalTree-LR 29-param monotonicity & online update
    cal = CalTreeLRCalibrator()
    assert len(cal.weights) == 29
    assert cal.predict_prob(mlen=6, depth=0) > cal.predict_prob(mlen=2, depth=0)
    assert cal.predict_prob(mlen=4, depth=0) > cal.predict_prob(mlen=4, depth=5)
    p_before = cal.predict_prob(mlen=3, depth=1)
    cal.update_online(mlen=3, depth=1, accepted=True, lr=0.2)
    assert cal.predict_prob(mlen=3, depth=1) > p_before

    # 2. FrozenTreePortfolio deterministic topology selection
    port = FrozenTreePortfolio()
    assert port.select(batch_size=32, alpha_ema=0.5).name == "chain_k2"
    assert port.select(batch_size=1, alpha_ema=0.85, frontier_entropy=0.4).name == "chain_k4"
    assert port.select(batch_size=1, alpha_ema=0.5, frontier_entropy=2.4).name == "wide_3_2_1"

    # 3. Prefix-chained DraftBridge: history contains [10, 11, 12, 13, 14, 15]; even if current frontier
    # doesn't match directly, chaining on [hist || neural_prefix] recovers continuation!
    rt_db = _make_runtime(device="cpu", hidden_dim=None, enable_draft_bridge_chain=True, enable_online_training=False)
    s0 = torch.tensor([0], dtype=torch.int32)
    rt_db.warmup_prompt(0, torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 50, 51], dtype=torch.int32))
    out_db = rt_db.propose(s0, K=5)
    assert out_db.shape == (1, 5)

    # 4. MoE-footprint + CUDA-graph-padding-aware VerifyCostCalibrator & SpeculateOrLearnController:
    # (a) MoE expected active experts increases sharply with batch * (1 + K)
    e_b1 = moe_expected_active_experts(1, num_experts=128, top_k=8)
    e_b64 = moe_expected_active_experts(64 * 6, num_experts=128, top_k=8)
    assert e_b1 == pytest.approx(8.0, abs=0.5)
    assert e_b64 > 120.0  # >93% experts saturated!

    # (b) Fast small target (t1 = 1.0 ms, draft_cost = 0.85 ms) with modest conf=0.5 -> MUST abstain (K=0)!
    vc_fast = VerifyCostCalibrator(max_t=8, base_ms=1.0, moe_num_experts=0, moe_top_k=0)
    k_fast = vc_fast.select_optimal_k([0.5, 0.5, 0.5, 0.5], max_k=4, draft_cost_ms=0.85, batch_size=1)
    assert k_fast == 0, f"Fast small target failed to abstain: K={k_fast}"

    # (c) High-batch MoE saturation (B=64, 128 experts, top_k=8, m_budget=256) -> MUST abstain (K=0)!
    vc_moe = VerifyCostCalibrator(max_t=8, base_ms=8.0, moe_num_experts=128, moe_top_k=8)
    k_moe_hi = vc_moe.select_optimal_k([0.65, 0.65, 0.65, 0.65], max_k=4, draft_cost_ms=0.6, batch_size=64, m_budget=256)
    assert k_moe_hi == 0, f"High-batch saturated MoE failed to abstain: K={k_moe_hi}"

    # (d) Free CUDA-graph padding slack (`B=5` inside bucket `16` -> slack=11 >= 5*2=10) unlocks zero-cost speculation!
    assert cudagraph_padding_slack(5, (1, 2, 4, 8, 16, 32)) == 3
    assert cudagraph_padding_slack(5, (1, 2, 4, 16, 32)) == 11
    vc_pad = VerifyCostCalibrator(
        max_t=8, base_ms=8.0, moe_num_experts=128, moe_top_k=8, cudagraph_capture_sizes=(1, 2, 4, 16, 32)
    )
    k_pad = vc_pad.select_optimal_k([0.75, 0.75, 0.75, 0.75], max_k=2, draft_cost_ms=0.3, batch_size=5, m_budget=256)
    assert k_pad >= 1, f"Free CUDA-graph padding slack did not enable speculation: K={k_pad}"

    # (e) SpeculateOrLearnController pauses training under high ITL / high batch AND abstains when saturated
    ctrl = SpeculateOrLearnController(
        itl_budget_ms=20.0, max_train_batch=16, moe_num_experts=128, moe_top_k=8, cudagraph_capture_sizes=(1, 2, 4, 8, 16)
    )
    allow_spec_hi, allow_train_hi = ctrl.decide(
        batch_size=64, k_spec=4, alpha_ema=0.55, t_ar_ms=10.0, step_itl_ms=25.0, m_budget=256
    )
    assert allow_spec_hi is False and allow_train_hi is False
    allow_spec_lo, allow_train_lo = ctrl.decide(
        batch_size=1, k_spec=4, alpha_ema=0.75, t_ar_ms=10.0, step_itl_ms=8.0, m_budget=256
    )
    assert allow_spec_lo is True and allow_train_lo is True
