"""Adversarial parity, zero-sync, and VRAM stability tests for UniSpec v2 CUDA-graphed observe + propose.

Covers:
  1. Bit-exact / tight-tolerance parity between CUDA-graphed observe+propose (`enable_cuda_graphs=True`)
     and eager (`enable_cuda_graphs=False`) across B=1 and unaligned B=3 (inside B_bucket=4) with
     slot 0 active — verifying padded rows NEVER clobber slot 0 or pollute `_fifo_ptr`, `_res_ptr`,
     `_unique_bursts_gpu`, `_dedup_table`, `tier1.hist/lens`, `slot_cur_pos`, `alpha_ema`,
     `slot_alpha_ema`, `ema_count/ema_mu/ema_var`, `slot_ctx_len/ring`, `slot_far_len/ring`, or drafts.
  2. Adversarial NaN/Inf hidden rows (2D and 3D sequences, plus stale padded row check) —
     `ema_mu`, `ema_var`, `slot_far_ring`, `slot_far_salience`, and `buf_has_h` stay finite and match eager.
  3. `slot_id == -1` overflow rows mixed with slot 0 and all-overflow batches — strict no-op, zero
     slot-0 clobber, zero replay/dedup pollution, matching eager.
  4. Phantom token IDs `>= vocab_size` — Gate #5 masking matches eager bit-for-bit across B=1 and B=3.
  5. LoRA switching (`lora=alpha -> lora=beta -> lora=alpha`) and mixed-LoRA batch fallback —
     zero cross-bleed and parity with eager.
  6. `tenant_suffix_cache` (`trusted_team_mode=True` and `per_tenant`) + `propose_dynamic_burst`
     fallback parity with eager.
  7. Full `UniSpecVllmPluginSpeculator.propose()` v2 path with pre-obs CUDA graph vs eager
     (`committed_v2`, `h_obs`, `h_rej_v2`, `num_rej_eff`, `acc_mask_v2`, `drafts`, cold-slot warmup,
     `was_bypass=True`, mid-chunked-prefill `num_sampled=0`, B=1 and unaligned B=3).
  8. Strict zero-CUDA-sync (`torch.cuda.set_sync_debug_mode("error")`) across 12 consecutive steps
     (covering `% 4` reservoir steps!) on both `UniSpecRuntime` and `UniSpecVllmPluginSpeculator`.
  9. VRAM & graph pool stability across repeated steps/buckets + clean teardown on `close()` and re-`mount()`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from unispec.runtime import (
    Core1DS2Config,
    ReplayConfig,
    RuntimeConfig,
    UniSpecRuntime,
)
from unispec.vllm_plugin import UniSpecVllmPluginSpeculator

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA-graph parity tests")


def _make_vocab(n: int = 256) -> tuple[list[bytes], list[int]]:
    vb = [bytes([i]) if i < 64 else f"tok_{i}".encode("utf-8") for i in range(n)]
    vb[0] = b"\xff<eos>"
    return vb, [0]


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = 0
        self._vb, _ = _make_vocab(vocab_size)

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return {f"t{i}": i for i in range(self.vocab_size)}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [f"t{i}" for i in ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def _build_runtime_pair(
    *,
    seed: int = 1234,
    vocab_size: int = 256,
    hidden_dim: int = 32,
    num_taps: int = 1,
    max_slots: int = 32,
    enable_online_training: bool = True,
    enable_gear2_w2_lora: bool = True,
    enable_dash_carry: bool = True,
    enable_two_scale_ctx: bool = True,
    enable_burst_dedup: bool = True,
    trusted_team_mode: bool = False,
    tenant_isolation_mode: str = "shared",
    train_every_ingests: int = 100_000,
    async_enabled: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[UniSpecRuntime, UniSpecRuntime]:
    """Construct two identically initialized CUDA runtimes: `(rt_cg, rt_eager)`."""
    vb, eos = _make_vocab(vocab_size)
    rts: list[UniSpecRuntime] = []
    for use_cg in (True, False):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cfg = RuntimeConfig(
            core=Core1DS2Config(
                d_u=64,
                n_layers=2,
                byte_head_dim=32,
                bridge_bottleneck=256,
                use_fp8_embed=False,
            ),
            replay=ReplayConfig(
                fifo_cap=128,
                reservoir_cap=32,
                batch_size=8,
                min_samples_to_train=train_every_ingests,
                train_every_ingests=train_every_ingests,
                train_steps_per_job=1,
                min_decode_steps_between_trains=1,
                enable_gear2_w2_lora=enable_gear2_w2_lora,
                enable_burst_dedup=enable_burst_dedup,
                async_enabled=async_enabled,
            ),
            max_slots=max_slots,
            max_draft_batch=16,
            history_window=64,
            enable_cuda_graphs=use_cg,
            use_native_cuda_batch=True,
            enable_online_training=enable_online_training,
            enable_dash_carry=enable_dash_carry,
            enable_two_scale_ctx=enable_two_scale_ctx,
            trusted_team_mode=trusted_team_mode,
            tenant_isolation_mode=tenant_isolation_mode,
            enable_roofline_guard=False,
            enable_speculate_or_learn=False,
            enable_verify_cost_k=False,
            enable_knapsack=False,
            enable_dynamic_copy_ramp=False,
            enable_parallel_readout=False,
            enable_dspruce_shortlist=False,
            device="cuda",
            dtype=dtype,
        )
        rt = UniSpecRuntime(cfg)
        rt.mount(vb, eos, hidden_dim=hidden_dim, num_taps=num_taps)
        rts.append(rt)
    return rts[0], rts[1]


def _assert_runtime_state_parity(
    rt_cg: UniSpecRuntime,
    rt_eager: UniSpecRuntime,
    *,
    check_replay: bool = True,
    atol_fp32: float = 1e-4,
    atol_lowp: float = 1e-2,
    tag: str = "",
) -> None:
    """Assert tight parity across ALL GPU state tensors of two runtimes."""
    p = f"[{tag}] " if tag else ""
    ms = rt_cg.cfg.max_slots
    assert rt_cg.tier1 is not None and rt_eager.tier1 is not None
    assert rt_cg.core is not None and rt_eager.core is not None
    assert rt_cg.trainer is not None and rt_eager.trainer is not None

    torch.testing.assert_close(rt_cg.observe_steps, rt_eager.observe_steps, msg=f"{p}observe_steps")
    torch.testing.assert_close(rt_cg.tier1.hist[:ms], rt_eager.tier1.hist[:ms], msg=f"{p}tier1.hist")
    torch.testing.assert_close(rt_cg.tier1.lens[:ms], rt_eager.tier1.lens[:ms], msg=f"{p}tier1.lens")
    torch.testing.assert_close(rt_cg.slot_cur_pos[:ms], rt_eager.slot_cur_pos[:ms], msg=f"{p}slot_cur_pos")
    torch.testing.assert_close(rt_cg.alpha_ema, rt_eager.alpha_ema, atol=atol_fp32, rtol=1e-4, msg=f"{p}alpha_ema")
    torch.testing.assert_close(
        rt_cg.alpha_ema_obs_count, rt_eager.alpha_ema_obs_count, msg=f"{p}alpha_ema_obs_count"
    )
    torch.testing.assert_close(
        rt_cg.slot_alpha_ema[:ms], rt_eager.slot_alpha_ema[:ms], atol=atol_fp32, rtol=1e-4, msg=f"{p}slot_alpha_ema"
    )
    torch.testing.assert_close(
        rt_cg.slot_last_entropy[:ms],
        rt_eager.slot_last_entropy[:ms],
        atol=atol_fp32,
        rtol=1e-4,
        msg=f"{p}slot_last_entropy",
    )
    torch.testing.assert_close(
        rt_cg.slot_last_margin[:ms],
        rt_eager.slot_last_margin[:ms],
        atol=atol_fp32,
        rtol=1e-4,
        msg=f"{p}slot_last_margin",
    )
    torch.testing.assert_close(
        rt_cg.committed_z[:ms].float(),
        rt_eager.committed_z[:ms].float(),
        atol=atol_lowp,
        rtol=1e-2,
        msg=f"{p}committed_z",
    )

    if rt_cg.slot_last_h is not None and rt_eager.slot_last_h is not None:
        torch.testing.assert_close(rt_cg.slot_has_h[:ms], rt_eager.slot_has_h[:ms], msg=f"{p}slot_has_h")
        # Compare finite entries identically (and NaN/Inf positions if any in slot_last_h)
        torch.testing.assert_close(
            rt_cg.slot_last_h[:ms].float(),
            rt_eager.slot_last_h[:ms].float(),
            atol=atol_lowp,
            rtol=1e-2,
            equal_nan=True,
            msg=f"{p}slot_last_h",
        )
    if rt_cg.slot_has_rejected_h is not None and rt_eager.slot_has_rejected_h is not None:
        torch.testing.assert_close(
            rt_cg.slot_has_rejected_h[:ms], rt_eager.slot_has_rejected_h[:ms], msg=f"{p}slot_has_rejected_h"
        )
        torch.testing.assert_close(
            rt_cg.slot_rejected_h[:ms].float(),
            rt_eager.slot_rejected_h[:ms].float(),
            atol=atol_lowp,
            rtol=1e-2,
            equal_nan=True,
            msg=f"{p}slot_rejected_h",
        )
    if rt_cg.core.bridge is not None and rt_eager.core.bridge is not None:
        torch.testing.assert_close(
            rt_cg.core.bridge.ema_count, rt_eager.core.bridge.ema_count, msg=f"{p}ema_count"
        )
        torch.testing.assert_close(
            rt_cg.core.bridge.ema_mu, rt_eager.core.bridge.ema_mu, atol=atol_lowp, rtol=1e-2, msg=f"{p}ema_mu"
        )
        torch.testing.assert_close(
            rt_cg.core.bridge.ema_var, rt_eager.core.bridge.ema_var, atol=atol_lowp, rtol=1e-2, msg=f"{p}ema_var"
        )
    if rt_cg.slot_ctx_len is not None and rt_eager.slot_ctx_len is not None:
        torch.testing.assert_close(rt_cg.slot_ctx_len[:ms], rt_eager.slot_ctx_len[:ms], msg=f"{p}slot_ctx_len")
        torch.testing.assert_close(rt_cg.slot_ctx_ptr[:ms], rt_eager.slot_ctx_ptr[:ms], msg=f"{p}slot_ctx_ptr")
        torch.testing.assert_close(
            rt_cg.slot_ctx_ring[:ms].float(),
            rt_eager.slot_ctx_ring[:ms].float(),
            atol=atol_lowp,
            rtol=1e-2,
            msg=f"{p}slot_ctx_ring",
        )
    if rt_cg.slot_far_len is not None and rt_eager.slot_far_len is not None:
        torch.testing.assert_close(rt_cg.slot_far_len[:ms], rt_eager.slot_far_len[:ms], msg=f"{p}slot_far_len")
        torch.testing.assert_close(
            rt_cg.slot_far_positions[:ms], rt_eager.slot_far_positions[:ms], msg=f"{p}slot_far_positions"
        )
        torch.testing.assert_close(
            rt_cg.slot_far_salience[:ms],
            rt_eager.slot_far_salience[:ms],
            atol=atol_lowp,
            rtol=1e-2,
            msg=f"{p}slot_far_salience",
        )
        torch.testing.assert_close(
            rt_cg.slot_far_ring[:ms].float(),
            rt_eager.slot_far_ring[:ms].float(),
            atol=atol_lowp,
            rtol=1e-2,
            msg=f"{p}slot_far_ring",
        )

    if check_replay:
        tr_c, tr_e = rt_cg.trainer, rt_eager.trainer
        torch.testing.assert_close(tr_c._fifo_ptr, tr_e._fifo_ptr, msg=f"{p}_fifo_ptr")
        torch.testing.assert_close(tr_c._res_ptr, tr_e._res_ptr, msg=f"{p}_res_ptr")
        torch.testing.assert_close(
            tr_c._unique_bursts_gpu, tr_e._unique_bursts_gpu, msg=f"{p}_unique_bursts_gpu"
        )
        assert tr_c._total_ingested_cpu == tr_e._total_ingested_cpu, f"{p}_total_ingested_cpu"
        cap = tr_c._dedup_cap
        torch.testing.assert_close(
            tr_c._dedup_table[:cap], tr_e._dedup_table[:cap], msg=f"{p}_dedup_table"
        )
        n_fifo = min(int(tr_e._fifo_ptr.item()), tr_e.cfg.fifo_cap)
        if n_fifo > 0:
            torch.testing.assert_close(tr_c.buf_toks[:n_fifo], tr_e.buf_toks[:n_fifo], msg=f"{p}buf_toks")
            torch.testing.assert_close(tr_c.buf_has_h[:n_fifo], tr_e.buf_has_h[:n_fifo], msg=f"{p}buf_has_h")
            torch.testing.assert_close(tr_c.buf_has_topk[:n_fifo], tr_e.buf_has_topk[:n_fifo], msg=f"{p}buf_has_topk")
            torch.testing.assert_close(tr_c.buf_ctx_toks[:n_fifo], tr_e.buf_ctx_toks[:n_fifo], msg=f"{p}buf_ctx_toks")
            torch.testing.assert_close(
                tr_c.buf_z[:n_fifo].float(), tr_e.buf_z[:n_fifo].float(), atol=atol_lowp, rtol=1e-2, msg=f"{p}buf_z"
            )
            if tr_c.buf_h is not None and tr_e.buf_h is not None:
                torch.testing.assert_close(
                    tr_c.buf_h[:n_fifo].float(),
                    tr_e.buf_h[:n_fifo].float(),
                    atol=atol_lowp,
                    rtol=1e-2,
                    msg=f"{p}buf_h",
                )
        n_res = min(int(tr_e._res_ptr.item()), tr_e.cfg.reservoir_cap)
        if n_res > 0:
            r0 = tr_e.cfg.fifo_cap
            r1 = r0 + n_res
            torch.testing.assert_close(tr_c.buf_toks[r0:r1], tr_e.buf_toks[r0:r1], msg=f"{p}res_buf_toks")
            torch.testing.assert_close(tr_c.buf_has_h[r0:r1], tr_e.buf_has_h[r0:r1], msg=f"{p}res_buf_has_h")


# ---------------------------------------------------------------------------
# 1. Parity across B=1 and unaligned B=3 (inside B_bucket=4) with slot 0 active
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B", [1, 3])
def test_cudagraph_vs_eager_parity_b1_and_unaligned_b3(B: int) -> None:
    """Bit-exact/tight parity for B=1 and unaligned B=3 (in bucket 4) across 12 steps (hitting % 4 reservoir).

    Crucially includes slot 0 in `slot_ids = [0, ...]` so any padded-row `-1 -> 0` scatter collision
    immediately fails on `slot_cur_pos`, `tier1.hist`, `slot_ctx_len`, `slot_far_len`, `committed_z`, etc.
    """
    rt_cg, rt_eager = _build_runtime_pair(seed=101 + B, hidden_dim=32, num_taps=2)
    try:
        assert rt_cg._native is not None, "Native CUDA batch engine must be active for native observe CG test"
        eff_d = 32 * 2
        T = 4
        k_soft = rt_cg.trainer.k_soft
        # Explicitly include slot 0!
        sids = torch.arange(B, device="cuda", dtype=torch.int32)
        g = torch.Generator(device="cuda").manual_seed(777 + B)

        for step in range(12):
            # Vary valid token lengths per row (right-padded with -1)
            toks = torch.randint(1, 200, (B, T), device="cuda", dtype=torch.int32, generator=g)
            for b_i in range(B):
                n_val = 1 + ((step + b_i) % T)
                if n_val < T:
                    toks[b_i, n_val:] = -1
            acc = torch.rand((B,), device="cuda", dtype=torch.float32, generator=g)
            h_seq = torch.randn((B, T, eff_d), device="cuda", dtype=torch.bfloat16, generator=g)
            h_rej = torch.randn((B, eff_d), device="cuda", dtype=torch.bfloat16, generator=g)
            has_rej = torch.tensor([(step + i) % 2 == 0 for i in range(B)], device="cuda", dtype=torch.bool)
            tk_ids = torch.randint(1, 200, (B, T, k_soft), device="cuda", dtype=torch.int32, generator=g)
            tk_lp = -torch.rand((B, T, k_soft), device="cuda", dtype=torch.bfloat16, generator=g) * 5.0

            for rt in (rt_cg, rt_eager):
                rt.observe(
                    sids,
                    toks,
                    accepted_mask=acc,
                    hidden=h_seq,
                    target_topk_ids=tk_ids,
                    target_topk_logprobs=tk_lp,
                    rejected_hidden=h_rej,
                    has_rejected=has_rej,
                )

            d_cg = rt_cg.propose(sids, K=3)
            d_eg = rt_eager.propose(sids, K=3)
            torch.testing.assert_close(d_cg, d_eg, msg=f"B={B} step={step} drafts mismatch")

        assert rt_cg.obs_graph_capture_count >= 1
        assert len(rt_cg._native_obs_cg_pool) >= 1
        assert len(rt_cg._tier1_cg_pool) >= 1
        assert int(rt_cg.slot_cur_pos[0].item()) > 0, "Slot 0 cur_pos was clobbered to 0 by padded rows!"
        assert int(rt_cg.tier1.lens[0].item()) > 0, "Slot 0 tier1.lens was clobbered to 0 by padded rows!"
        assert int(rt_cg.slot_ctx_len[0].item()) > 0, "Slot 0 ctx_len was clobbered to 0 by padded rows!"
        assert int(rt_cg.slot_far_len[0].item()) > 0, "Slot 0 far_len was clobbered to 0 by padded rows!"
        _assert_runtime_state_parity(rt_cg, rt_eager, tag=f"B={B}")
    finally:
        rt_cg.close()
        rt_eager.close()


# ---------------------------------------------------------------------------
# 2. Adversarial NaN/Inf hidden rows (plus stale padded row check across B=4 -> B=3)
# ---------------------------------------------------------------------------


def test_adversarial_nan_inf_hidden_rows_parity() -> None:
    """NaN/+Inf/-Inf in hidden rows must keep ema_mu, ema_var, slot_far_ring, buf_has_h finite and match eager."""
    rt_cg, rt_eager = _build_runtime_pair(seed=202, hidden_dim=32, num_taps=1)
    try:
        eff_d = 32
        T = 3
        g = torch.Generator(device="cuda").manual_seed(888)

        # Step 1: B=4 full bucket with row 3 poisoned by NaN/Inf
        s4 = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
        t4 = torch.randint(1, 200, (4, T), device="cuda", dtype=torch.int32, generator=g)
        h4 = torch.randn((4, T, eff_d), device="cuda", dtype=torch.bfloat16, generator=g)
        h4[1, 0, 5] = float("nan")
        h4[3, :, :] = float("inf")
        h4[3, 1, 2] = float("-inf")
        for rt in (rt_cg, rt_eager):
            rt.observe(s4, t4, accepted_mask=torch.full((4,), 0.5, device="cuda"), hidden=h4)

        # Step 2: unaligned B=3 (inside same B_bucket=4) where stale row 3 in cg buffer still held Inf!
        s3 = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        t3 = torch.randint(1, 200, (3, T), device="cuda", dtype=torch.int32, generator=g)
        h3 = torch.randn((3, T, eff_d), device="cuda", dtype=torch.bfloat16, generator=g)
        h3[2, 2, 0] = float("nan")
        for rt in (rt_cg, rt_eager):
            rt.observe(s3, t3, accepted_mask=torch.full((3,), 0.75, device="cuda"), hidden=h3)

        # Step 3: 2D [B, eff_d] hidden with all-NaN batch (must NOT poison ema_mu/ema_var or bump ema_count!)
        h3_2d = torch.full((3, eff_d), float("nan"), device="cuda", dtype=torch.bfloat16)
        t3_2 = torch.randint(1, 200, (3, 1), device="cuda", dtype=torch.int32, generator=g)
        for rt in (rt_cg, rt_eager):
            rt.observe(s3, t3_2, hidden=h3_2d)

        # Finite invariants on BOTH CG and eager
        for name, rt in (("cg", rt_cg), ("eager", rt_eager)):
            assert bool(torch.isfinite(rt.core.bridge.ema_mu).all().item()), f"{name}: ema_mu non-finite"
            assert bool(torch.isfinite(rt.core.bridge.ema_var).all().item()), f"{name}: ema_var non-finite"
            assert bool(torch.isfinite(rt.slot_far_ring).all().item()), f"{name}: slot_far_ring non-finite"
            assert bool(torch.isfinite(rt.slot_far_salience).all().item()), f"{name}: slot_far_salience non-finite"
            n_f = int(rt.trainer._fifo_ptr.item())
            assert bool(torch.isfinite(rt.trainer.buf_h[:n_f]).all().item()), f"{name}: buf_h non-finite"

        _assert_runtime_state_parity(rt_cg, rt_eager, tag="nan_inf")
        torch.testing.assert_close(rt_cg.propose(s3, K=3), rt_eager.propose(s3, K=3), msg="nan_inf drafts")
    finally:
        rt_cg.close()
        rt_eager.close()


# ---------------------------------------------------------------------------
# 3. `slot_id == -1` overflow rows (strict no-op + zero slot-0 clobber)
# ---------------------------------------------------------------------------


def test_overflow_slot_minus_one_strict_noop_and_parity() -> None:
    """Overflow `slot_id == -1` rows mixed with slot 0 (and all-overflow batches) must be strict no-ops."""
    rt_cg, rt_eager = _build_runtime_pair(seed=303, hidden_dim=32)
    rt_ref, _ = _build_runtime_pair(seed=303, hidden_dim=32)
    try:
        eff_d = 32
        T = 3
        g = torch.Generator(device="cuda").manual_seed(909)
        t_valid = torch.randint(5, 200, (2, T), device="cuda", dtype=torch.int32, generator=g)
        t_ovf = torch.randint(5, 200, (1, T), device="cuda", dtype=torch.int32, generator=g)
        h_valid = torch.randn((2, T, eff_d), device="cuda", dtype=torch.bfloat16, generator=g)
        h_ovf = torch.randn((1, T, eff_d), device="cuda", dtype=torch.bfloat16, generator=g) * 50.0

        # Mixed batch [0, -1, 2] (B=3 in bucket 4 -> TWO invalid rows: row 1 and padded row 3!)
        s_mix = torch.tensor([0, -1, 2], device="cuda", dtype=torch.int32)
        t_mix = torch.cat([t_valid[0:1], t_ovf, t_valid[1:2]], dim=0)
        h_mix = torch.cat([h_valid[0:1], h_ovf, h_valid[1:2]], dim=0)

        for rt in (rt_cg, rt_eager):
            rt.observe(s_mix, t_mix, hidden=h_mix)

        # Reference: observe ONLY valid [0, 2] on clean runtime!
        rt_ref.observe(torch.tensor([0, 2], device="cuda", dtype=torch.int32), t_valid, hidden=h_valid)

        # Verify slot 0 and slot 2 were NOT clobbered and match [0, 2]-only reference!
        ms = rt_cg.cfg.max_slots
        torch.testing.assert_close(rt_cg.slot_cur_pos[:ms], rt_ref.slot_cur_pos[:ms], msg="ovf vs ref slot_cur_pos")
        torch.testing.assert_close(rt_cg.tier1.hist[:ms], rt_ref.tier1.hist[:ms], msg="ovf vs ref tier1.hist")
        torch.testing.assert_close(rt_cg.tier1.lens[:ms], rt_ref.tier1.lens[:ms], msg="ovf vs ref tier1.lens")
        torch.testing.assert_close(rt_cg.slot_ctx_len[:ms], rt_ref.slot_ctx_len[:ms], msg="ovf vs ref slot_ctx_len")
        torch.testing.assert_close(rt_cg.slot_far_len[:ms], rt_ref.slot_far_len[:ms], msg="ovf vs ref slot_far_len")
        torch.testing.assert_close(
            rt_cg.core.bridge.ema_count, rt_ref.core.bridge.ema_count, msg="ovf vs ref ema_count"
        )
        torch.testing.assert_close(
            rt_cg.trainer._fifo_ptr, rt_ref.trainer._fifo_ptr, msg="ovf polluted _fifo_ptr"
        )
        torch.testing.assert_close(
            rt_cg.trainer._unique_bursts_gpu,
            rt_ref.trainer._unique_bursts_gpu,
            msg="ovf polluted _unique_bursts_gpu",
        )
        cap = rt_cg.trainer._dedup_cap
        torch.testing.assert_close(
            rt_cg.trainer._dedup_table[:cap],
            rt_ref.trainer._dedup_table[:cap],
            msg="ovf polluted _dedup_table",
        )

        # All-overflow batch [-1, -1] must be a total no-op on slot 0 and replay
        fifo_before = rt_cg.trainer._fifo_ptr.clone()
        uniq_before = rt_cg.trainer._unique_bursts_gpu.clone()
        pos0_before = rt_cg.slot_cur_pos[0].clone()
        hist0_before = rt_cg.tier1.hist[0].clone()
        s_all_ovf = torch.tensor([-1, -1], device="cuda", dtype=torch.int32)
        t_all_ovf = torch.randint(1, 200, (2, T), device="cuda", dtype=torch.int32, generator=g)
        h_all_ovf = torch.randn((2, T, eff_d), device="cuda", dtype=torch.bfloat16, generator=g)
        for rt in (rt_cg, rt_eager):
            rt.observe(s_all_ovf, t_all_ovf, hidden=h_all_ovf)
        torch.testing.assert_close(rt_cg.trainer._fifo_ptr, fifo_before, msg="all-ovf changed _fifo_ptr")
        torch.testing.assert_close(rt_cg.trainer._unique_bursts_gpu, uniq_before, msg="all-ovf changed _unique_bursts")
        torch.testing.assert_close(rt_cg.slot_cur_pos[0], pos0_before, msg="all-ovf clobbered slot 0 pos")
        torch.testing.assert_close(rt_cg.tier1.hist[0], hist0_before, msg="all-ovf clobbered slot 0 hist")

        # CG vs eager full parity (catches eager missing valid_mask=valid_slot in ingest_gpu!)
        _assert_runtime_state_parity(rt_cg, rt_eager, tag="overflow_slot_minus_1")

        # Propose on [0, -1, 2] must output -1 strictly on row 1 and match eager on rows 0, 2
        d_cg = rt_cg.propose(s_mix, K=3)
        d_eg = rt_eager.propose(s_mix, K=3)
        assert bool((d_cg[1] == -1).all().item())
        torch.testing.assert_close(d_cg, d_eg, msg="overflow propose mismatch")
    finally:
        rt_cg.close()
        rt_eager.close()
        rt_ref.close()


# ---------------------------------------------------------------------------
# 4. Phantom token IDs >= vocab_size (Gate #5 masking!)
# ---------------------------------------------------------------------------


def test_phantom_token_ids_gate5_masking_parity() -> None:
    """Phantom token IDs >= vocab_size must be masked to -1 before native observe, Tier-1, and replay."""
    V = 256
    rt_cg, rt_eager = _build_runtime_pair(seed=404, vocab_size=V, hidden_dim=32)
    try:
        for B in (1, 3):
            sids = torch.arange(B, device="cuda", dtype=torch.int32)
            toks = torch.full((B, 4), 17, device="cuda", dtype=torch.int32)
            toks[:, 1] = V          # exact boundary >= vocab_size
            toks[:, 2] = V + 1337   # far out-of-range
            toks[0, 3] = 999_999    # huge phantom ID
            h = torch.randn((B, 4, 32), device="cuda", dtype=torch.bfloat16)
            for rt in (rt_cg, rt_eager):
                rt.observe(sids, toks, hidden=h)

            # Verify no token >= V leaked into tier1.hist or trainer.buf_toks!
            ms = rt_cg.cfg.max_slots
            assert int(rt_cg.tier1.hist[:ms].max().item()) < V
            n_f = int(rt_cg.trainer._fifo_ptr.item())
            assert int(rt_cg.trainer.buf_toks[:n_f].max().item()) < V
            _assert_runtime_state_parity(rt_cg, rt_eager, tag=f"gate5_B={B}")
            torch.testing.assert_close(rt_cg.propose(sids, K=3), rt_eager.propose(sids, K=3))
    finally:
        rt_cg.close()
        rt_eager.close()


# ---------------------------------------------------------------------------
# 5. LoRA switching (alpha -> beta -> alpha) & mixed-LoRA batch fallback
# ---------------------------------------------------------------------------


def test_lora_switching_and_mixed_lora_batch_fallback_parity() -> None:
    """LoRA switching (alpha -> beta -> alpha) and mixed-LoRA batches must preserve parity & zero cross-bleed."""
    rt_cg, rt_eager = _build_runtime_pair(seed=505, hidden_dim=32, trusted_team_mode=True)
    try:
        g = torch.Generator(device="cuda").manual_seed(515)
        for rt in (rt_cg, rt_eager):
            rt.bind_slot_lora(0, "alpha")
            rt.bind_slot_lora(1, "alpha")
            rt.bind_slot_lora(2, "alpha")
            rt.bind_slot_lora(3, "beta")
            rt.bind_slot_lora(4, "beta")
            rt.bind_slot_lora(5, "beta")

        s_a = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
        s_b = torch.tensor([3, 4, 5], device="cuda", dtype=torch.int32)
        s_mix = torch.tensor([0, 3, 1], device="cuda", dtype=torch.int32)

        def _step_pair(sids: torch.Tensor, sids_cpu: list[int], tok_base: int) -> None:
            B = int(sids.shape[0])
            toks = torch.arange(tok_base, tok_base + B * 3, device="cuda", dtype=torch.int32).view(B, 3) % 240 + 1
            h = torch.randn((B, 3, 32), device="cuda", dtype=torch.bfloat16, generator=g)
            for rt in (rt_cg, rt_eager):
                rt.observe(sids, toks, hidden=h, active_sids_cpu=sids_cpu)
            d_cg = rt_cg.propose(sids, K=3, active_sids_cpu=sids_cpu)
            d_eg = rt_eager.propose(sids, K=3, active_sids_cpu=sids_cpu)
            torch.testing.assert_close(d_cg, d_eg, msg=f"LoRA propose mismatch sids={sids_cpu}")

        # Phase 1: uniform lora=alpha (hits CUDA graph!)
        _step_pair(s_a, [0, 1, 2], 10)
        _step_pair(s_a, [0, 1, 2], 25)
        assert rt_cg.obs_graph_capture_count >= 1
        fifo_a_after_p1 = int(rt_cg.trainer._fifo_ptr.item())
        assert fifo_a_after_p1 > 0

        # Phase 2: switch to uniform lora=beta (clean replay partition, zero alpha tokens!)
        _step_pair(s_b, [3, 4, 5], 100)
        _assert_runtime_state_parity(rt_cg, rt_eager, tag="lora_beta")
        assert int(rt_cg.trainer._fifo_ptr.item()) == 3, "lora=beta replay partition leaked alpha entries!"

        # Phase 3: switch back to lora=alpha (restores alpha partition cleanly!)
        _step_pair(s_a, [0, 1, 2], 40)
        _assert_runtime_state_parity(rt_cg, rt_eager, tag="lora_alpha_return")

        # Phase 4: mixed-LoRA batch [alpha, beta, alpha] -> falls back cleanly to eager, zero cross-bleed!
        _step_pair(s_mix, [0, 3, 1], 160)
        assert rt_cg._lora_routed_batches >= 1
        assert rt_cg._lora_routed_batches == rt_eager._lora_routed_batches
        _assert_runtime_state_parity(rt_cg, rt_eager, tag="lora_mixed")
    finally:
        rt_cg.close()
        rt_eager.close()


# ---------------------------------------------------------------------------
# 6. `tenant_suffix_cache` + `propose_dynamic_burst` fallback parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trusted_team_mode", [True, False])
def test_tenant_suffix_cache_and_dynamic_burst_fallback_parity(trusted_team_mode: bool) -> None:
    """Tenant suffix cache (trusted_team_mode & per_tenant) + dynamic_burst fallback must match eager."""
    rt_cg, rt_eager = _build_runtime_pair(
        seed=606 + int(trusted_team_mode),
        hidden_dim=32,
        trusted_team_mode=trusted_team_mode,
        tenant_isolation_mode="per_tenant",
    )
    try:
        for rt in (rt_cg, rt_eager):
            rt.bind_slot_tenant(0, "team_a")
            rt.bind_slot_tenant(1, "team_a")
            rt.bind_slot_tenant(2, "team_b")

        # Slot 0 ingests a distinct repeated suffix pattern into tenant_suffix_cache
        pat = [41, 42, 43, 44, 45, 46, 47, 48]
        s0 = torch.tensor([0], device="cuda", dtype=torch.int32)
        t_p1 = torch.tensor([pat[:4]], device="cuda", dtype=torch.int32)
        t_p2 = torch.tensor([pat[4:]], device="cuda", dtype=torch.int32)
        h1 = torch.randn((1, 4, 32), device="cuda", dtype=torch.bfloat16)
        for rt in (rt_cg, rt_eager):
            rt.observe(s0, t_p1, hidden=h1, active_sids_cpu=[0], committed_tokens_cpu=[pat[:4]])
            rt.observe(s0, t_p2, hidden=h1, active_sids_cpu=[0], committed_tokens_cpu=[pat[4:]])

        # Slot 1 (same tenant team_a) observes prefix [41, 42, 43] -> should hit tenant_suffix_cache!
        # Slot 2 (different tenant team_b) observes [41, 42, 43] -> isolated in per_tenant mode!
        s1 = torch.tensor([1], device="cuda", dtype=torch.int32)
        s2 = torch.tensor([2], device="cuda", dtype=torch.int32)
        t_q = torch.tensor([[41, 42, 43]], device="cuda", dtype=torch.int32)
        h_q = torch.randn((1, 3, 32), device="cuda", dtype=torch.bfloat16)
        for rt in (rt_cg, rt_eager):
            rt.observe(s1, t_q, hidden=h_q, active_sids_cpu=[1], committed_tokens_cpu=[[41, 42, 43]])
            rt.observe(s2, t_q, hidden=h_q, active_sids_cpu=[2], committed_tokens_cpu=[[41, 42, 43]])

        d1_cg = rt_cg.propose(s1, K=3, active_sids_cpu=[1])
        d1_eg = rt_eager.propose(s1, K=3, active_sids_cpu=[1])
        torch.testing.assert_close(d1_cg, d1_eg, msg="tenant_suffix_cache slot1 drafts mismatch")
        assert d1_cg[0].tolist() == [44, 45, 46], f"Expected tenant suffix continuation [44,45,46], got {d1_cg[0].tolist()}"
        assert rt_cg._tenant_suffix_hits == rt_eager._tenant_suffix_hits

        d2_cg = rt_cg.propose(s2, K=3, active_sids_cpu=[2])
        d2_eg = rt_eager.propose(s2, K=3, active_sids_cpu=[2])
        torch.testing.assert_close(d2_cg, d2_eg, msg="tenant_suffix_cache slot2 drafts mismatch")

        # Activate dynamic_burst -> flips _any_dynamic_burst_active=True and falls back cleanly on next observe!
        db_cg, ke_cg, nl_cg = rt_cg.propose_dynamic_burst(s0, k_neural=3, max_burst=12)
        db_eg, ke_eg, nl_eg = rt_eager.propose_dynamic_burst(s0, k_neural=3, max_burst=12)
        assert rt_cg._any_dynamic_burst_active is True
        torch.testing.assert_close(db_cg, db_eg, msg="dynamic_burst drafts")
        torch.testing.assert_close(ke_cg, ke_eg, msg="dynamic_burst k_eff")
        torch.testing.assert_close(nl_cg, nl_eg, msg="dynamic_burst n_lookup")

        # Observe after dynamic_burst must update slot_lookup_level identically to eager
        t_after = torch.tensor([[44, 45, 46]], device="cuda", dtype=torch.int32)
        for rt in (rt_cg, rt_eager):
            rt.observe(s0, t_after, hidden=h_q, active_sids_cpu=[0], committed_tokens_cpu=[[44, 45, 46]])
        ms = rt_cg.cfg.max_slots
        torch.testing.assert_close(
            rt_cg.slot_lookup_level[:ms], rt_eager.slot_lookup_level[:ms], msg="dynamic_burst slot_lookup_level"
        )
        _assert_runtime_state_parity(rt_cg, rt_eager, tag=f"tsc_dyn_team={trusted_team_mode}")
    finally:
        rt_cg.close()
        rt_eager.close()


# ---------------------------------------------------------------------------
# 7. Full UniSpecVllmPluginSpeculator.propose() v2 path (pre-obs CG vs eager)
# ---------------------------------------------------------------------------


def _make_v2_speculator(
    *,
    seed: int,
    enable_cuda_graphs: bool,
    vocab_size: int = 256,
    hidden_size: int = 32,
    num_spec_steps: int = 3,
) -> UniSpecVllmPluginSpeculator:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    opts: dict[str, Any] = {
        "runtime_v2": True,
        "profile": "agent-parallel",
        "use_native_cuda_batch": True,
        "enable_cuda_graphs": enable_cuda_graphs,
        "enable_online_training": True,
        "enable_parallel_agent_guard": False,
        "enable_roofline_guard": False,
        "enable_speculate_or_learn": False,
        "enable_verify_cost_k": False,
        "enable_knapsack": False,
        "enable_parallel_readout": False,
        "enable_dspruce_shortlist": False,
        "max_slots": 32,
        "max_draft_batch": 16,
        "num_taps": 1,
        "d_u": 64,
        "n_layers": 2,
    }
    spec_cfg = SimpleNamespace(num_speculative_tokens=num_spec_steps, speculator_options=opts)
    hf_txt = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=4, num_experts=0, num_experts_per_tok=0)
    vllm_cfg = SimpleNamespace(
        speculative_config=spec_cfg,
        model_config=SimpleNamespace(model="test-cg-v2", dtype=torch.bfloat16, hf_text_config=hf_txt),
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=512),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, mamba_cache_mode="none"),
        compilation_config=None,
    )
    dev = torch.device("cuda", torch.cuda.current_device())
    spec = UniSpecVllmPluginSpeculator(vllm_config=vllm_cfg, device=dev)
    runner = SimpleNamespace(tokenizer=_DummyTokenizer(vocab_size))
    target = nn.Sequential(nn.Linear(hidden_size, hidden_size)).to(dev, dtype=torch.bfloat16)
    spec.on_target_model_loaded(target, runner=runner)
    # Disable async background training jitter for deterministic parity check
    rt = spec._v2_shim.runtime
    assert rt.trainer is not None
    rt.trainer.cfg.async_enabled = False
    rt.trainer.cfg.train_every_ingests = 100_000
    rt.trainer.cfg.min_samples_to_train = 100_000
    return spec


def _make_req_states(max_reqs: int = 8, max_len: int = 128) -> SimpleNamespace:
    all_tok_gpu = torch.zeros((max_reqs, max_len), device="cuda", dtype=torch.int32)
    tot_gpu = torch.zeros((max_reqs,), device="cuda", dtype=torch.int32)
    tot_np = np.zeros((max_reqs,), dtype=np.int32)
    return SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=all_tok_gpu),
        total_len=SimpleNamespace(gpu=tot_gpu, np=tot_np),
        req_ids=[],
    )


def test_vllm_plugin_v2_propose_pre_obs_cudagraph_vs_eager() -> None:
    """Full UniSpecVllmPluginSpeculator.propose() v2 parity: pre-obs CG vs eager across B=1, B=3, cold warmup, bypass, rej."""
    spec_cg = _make_v2_speculator(seed=707, enable_cuda_graphs=True)
    spec_eg = _make_v2_speculator(seed=707, enable_cuda_graphs=False)
    try:
        rs_cg = _make_req_states(max_reqs=8, max_len=128)
        rs_eg = _make_req_states(max_reqs=8, max_len=128)
        spec_cg.req_states = rs_cg
        spec_eg.req_states = rs_eg

        g = torch.Generator(device="cuda").manual_seed(717)
        H = 32

        def _sync_rs(r_indices: list[int], prompt_lens: list[int], new_toks: list[list[int]], rids: list[str]) -> None:
            for rs in (rs_cg, rs_eg):
                rs.req_ids = list(rids)
                for r_i, p_l, n_t in zip(r_indices, prompt_lens, new_toks):
                    if int(rs.total_len.np[r_i]) == 0:
                        # Seed prompt tokens
                        p_toks = torch.arange(10 + r_i, 10 + r_i + p_l, device="cuda", dtype=torch.int32) % 240 + 1
                        rs.all_token_ids.gpu[r_i, :p_l] = p_toks
                        rs.total_len.np[r_i] = p_l
                        rs.total_len.gpu[r_i] = p_l
                    cur = int(rs.total_len.np[r_i])
                    if n_t:
                        nt_t = torch.tensor(n_t, device="cuda", dtype=torch.int32)
                        rs.all_token_ids.gpu[r_i, cur : cur + len(n_t)] = nt_t
                        rs.total_len.np[r_i] = cur + len(n_t)
                        rs.total_len.gpu[r_i] = cur + len(n_t)

        # Step 0: B=1 cold-slot prompt warmup + first decode
        _sync_rs([0], [16], [[51]], ["req-0"])
        ql_0 = torch.tensor([0, 17], device="cuda", dtype=torch.int32)
        hs_0 = torch.randn((17, H), device="cuda", dtype=torch.bfloat16, generator=g)
        ib_0 = SimpleNamespace(
            num_reqs=1,
            req_ids=["req-0"],
            num_tokens=17,
            num_tokens_no_spec=17,
            query_start_loc=ql_0,
            idx_mapping=torch.tensor([0], device="cuda", dtype=torch.int32),
            idx_mapping_np=np.array([0], dtype=np.int32),
            has_structured_output_reqs=False,
        )
        out_cg_0 = spec_cg.propose(
            input_batch=ib_0,
            last_hidden_states=hs_0,
            last_sampled=torch.tensor([51], device="cuda", dtype=torch.int32),
            num_sampled=torch.tensor([1], device="cuda", dtype=torch.int32),
            num_rejected=torch.tensor([0], device="cuda", dtype=torch.int32),
        )
        out_eg_0 = spec_eg.propose(
            input_batch=ib_0,
            last_hidden_states=hs_0,
            last_sampled=torch.tensor([51], device="cuda", dtype=torch.int32),
            num_sampled=torch.tensor([1], device="cuda", dtype=torch.int32),
            num_rejected=torch.tensor([0], device="cuda", dtype=torch.int32),
        )
        torch.testing.assert_close(out_cg_0, out_eg_0, msg="v2 step 0 B=1 drafts")
        assert (
            getattr(spec_cg, "_v2_pre_obs_fast_calls", 0) >= 1 or len(spec_cg._v2_pre_obs_cg_pool) >= 1
        ), "Pre-obs fast path (Triton or CUDA graph) was NOT used!"

        # Steps 1..4: unaligned B=3 (inside B_bucket=4) with mixed rejections, DASH carry, and full accepts!
        for step in range(1, 5):
            rids3 = ["req-0", "req-1", "req-2"]
            # req-0: 2 accepted + 1 bonus (num_sampled=3, num_rejected=1)
            # req-1: 0 accepted + 1 bonus (num_sampled=1, num_rejected=3)
            # req-2: 3 accepted + 1 bonus (num_sampled=4, num_rejected=0)
            ns_vals = [3, 1, 4] if step % 2 == 1 else [2, 4, 1]
            nr_vals = [1, 3, 0] if step % 2 == 1 else [2, 0, 3]
            new_toks = [[(20 + step * 7 + b * 11 + j) % 240 + 1 for j in range(ns_vals[b])] for b in range(3)]
            _sync_rs([0, 1, 2], [16, 12, 14], new_toks, rids3)
            # Each verify step has 4 query tokens per req (1 + K=3)
            ql_3 = torch.tensor([0, 4, 8, 12], device="cuda", dtype=torch.int32)
            hs_3 = torch.randn((12, H), device="cuda", dtype=torch.bfloat16, generator=g)
            ib_3 = SimpleNamespace(
                num_reqs=3,
                req_ids=rids3,
                num_tokens=12,
                num_tokens_no_spec=3,
                query_start_loc=ql_3,
                idx_mapping=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
                idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
                has_structured_output_reqs=False,
            )
            ns_t = torch.tensor(ns_vals, device="cuda", dtype=torch.int32)
            nr_t = torch.tensor(nr_vals, device="cuda", dtype=torch.int32)
            ls_t = torch.tensor([nt[-1] for nt in new_toks], device="cuda", dtype=torch.int32)

            # On step 3, test `was_bypass=True` (must suppress acc_mask_v2 identically in CG & eager!)
            if step == 3:
                spec_cg._v2_last_was_bypass = True
                spec_eg._v2_last_was_bypass = True

            out_cg = spec_cg.propose(
                input_batch=ib_3,
                last_hidden_states=hs_3,
                last_sampled=ls_t,
                num_sampled=ns_t,
                num_rejected=nr_t,
            )
            out_eg = spec_eg.propose(
                input_batch=ib_3,
                last_hidden_states=hs_3,
                last_sampled=ls_t,
                num_sampled=ns_t,
                num_rejected=nr_t,
            )
            torch.testing.assert_close(out_cg, out_eg, msg=f"v2 step={step} B=3 drafts mismatch")

        # Verify DASH rejected_h carry fired and runtime states match
        _assert_runtime_state_parity(
            spec_cg._v2_shim.runtime,
            spec_eg._v2_shim.runtime,
            tag="vllm_plugin_v2_B3",
        )
        assert spec_cg._v2_shim.runtime._dash_carry_calls >= 1

        # Step 5: mid-chunked-prefill row (`num_sampled == 0`, `has_frontier=[True, False, True]`)
        _sync_rs([0, 1, 2], [16, 12, 14], [[88], [], [99]], ["req-0", "req-1", "req-2"])
        ql_cp = torch.tensor([0, 4, 8, 12], device="cuda", dtype=torch.int32)
        hs_cp = torch.randn((12, H), device="cuda", dtype=torch.bfloat16, generator=g)
        ib_cp = SimpleNamespace(
            num_reqs=3,
            req_ids=["req-0", "req-1", "req-2"],
            num_tokens=12,
            num_tokens_no_spec=3,
            query_start_loc=ql_cp,
            idx_mapping=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
            has_frontier=[True, False, True],
            has_structured_output_reqs=False,
        )
        ns_cp = torch.tensor([1, 0, 1], device="cuda", dtype=torch.int32)
        nr_cp = torch.tensor([0, 0, 0], device="cuda", dtype=torch.int32)
        ls_cp = torch.tensor([88, 0, 99], device="cuda", dtype=torch.int32)
        out_cg_cp = spec_cg.propose(
            input_batch=ib_cp, last_hidden_states=hs_cp, last_sampled=ls_cp, num_sampled=ns_cp, num_rejected=nr_cp
        )
        out_eg_cp = spec_eg.propose(
            input_batch=ib_cp, last_hidden_states=hs_cp, last_sampled=ls_cp, num_sampled=ns_cp, num_rejected=nr_cp
        )
        torch.testing.assert_close(out_cg_cp, out_eg_cp, msg="mid-chunked-prefill drafts mismatch")
        assert bool((out_cg_cp[1] == -1).all().item())
        _assert_runtime_state_parity(
            spec_cg._v2_shim.runtime,
            spec_eg._v2_shim.runtime,
            tag="vllm_plugin_v2_chunked_prefill",
        )
    finally:
        spec_cg._v2_shim.runtime.close()
        spec_eg._v2_shim.runtime.close()


# ---------------------------------------------------------------------------
# 8. Strict zero-CUDA-sync assertion across 12 consecutive steps (including % 4 reservoir!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B", [1, 3])
def test_strict_zero_cuda_sync_12_steps_runtime_and_plugin(B: int) -> None:
    """Zero CUDA host-device syncs across 12 consecutive steady-state steps (covering % 4 reservoir steps!)."""
    spec = _make_v2_speculator(seed=808 + B, enable_cuda_graphs=True)
    rt = spec._v2_shim.runtime
    try:
        rs = _make_req_states(max_reqs=8, max_len=256)
        spec.req_states = rs
        rids = [f"sync-req-{i}" for i in range(B)]
        rs.req_ids = list(rids)
        for i in range(B):
            # Pre-populate distinct token stream so every advancing step yields unique non-deduped bursts!
            stream = ((torch.arange(256, device="cuda", dtype=torch.int32) * (i + 3) + i * 37) % 240) + 1
            rs.all_token_ids.gpu[i, :256] = stream
            rs.total_len.np[i] = 16
            rs.total_len.gpu[i] = 16

        H = 32
        ql = torch.arange(0, (B + 1) * 4, 4, device="cuda", dtype=torch.int32)
        im = torch.arange(B, device="cuda", dtype=torch.int32)
        im_np = np.arange(B, dtype=np.int32)
        ns = torch.full((B,), 2, device="cuda", dtype=torch.int32)
        nr = torch.full((B,), 2, device="cuda", dtype=torch.int32)
        ls = torch.full((B,), 25, device="cuda", dtype=torch.int32)
        hs = torch.randn((B * 4, H), device="cuda", dtype=torch.bfloat16)

        # Warmup 2 steps so cold-slot warmup + CUDA graph captures complete
        for w in range(2):
            for i in range(B):
                c = int(rs.total_len.np[i])
                rs.all_token_ids.gpu[i, c : c + 2] = torch.tensor([30 + w, 31 + w], device="cuda", dtype=torch.int32)
                rs.total_len.np[i] = c + 2
                rs.total_len.gpu[i] = c + 2
            ib_w = SimpleNamespace(
                num_reqs=B,
                req_ids=rids,
                session_ids=["sync-sess"] * B,
                num_tokens=B * 4,
                num_tokens_no_spec=B,
                query_start_loc=ql,
                idx_mapping=im,
                idx_mapping_np=im_np,
                has_structured_output_reqs=False,
            )
            _ = spec.propose(input_batch=ib_w, last_hidden_states=hs, last_sampled=ls, num_sampled=ns, num_rejected=nr)

        # Pre-stage GPU buffers for 12 strict zero-sync steps (no H2D/D2H during the loop!)
        hs_steps = [torch.randn((B * 4, H), device="cuda", dtype=torch.bfloat16) for _ in range(12)]
        ib_steady = SimpleNamespace(
            num_reqs=B,
            req_ids=rids,
            session_ids=["sync-sess"] * B,
            num_tokens=B * 4,
            num_tokens_no_spec=B,
            query_start_loc=ql,
            idx_mapping=im,
            idx_mapping_np=im_np,
            has_structured_output_reqs=False,
        )
        torch.cuda.synchronize()
        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            for step in range(12):
                # Advance GPU token lengths purely on GPU (zero host sync!)
                rs.total_len.gpu[:B].add_(2)
                out = spec.propose(
                    input_batch=ib_steady,
                    last_hidden_states=hs_steps[step],
                    last_sampled=ls,
                    num_sampled=ns,
                    num_rejected=nr,
                )
                assert out.shape == (B, 3)
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)

        # Verify reservoir actually fired during the 12-step window!
        assert int(rt.trainer._res_ptr.item()) >= 1, "Reservoir never triggered across 12 steps!"
        assert len(rt._native_obs_cg_pool) >= 1
        assert len(rt._tier1_cg_pool) >= 1
        assert getattr(spec, "_v2_pre_obs_fast_calls", 0) >= 1 or len(spec._v2_pre_obs_cg_pool) >= 1
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# 9. VRAM & graph pool growth stability + clean close() and re-mount()
# ---------------------------------------------------------------------------


def test_vram_and_graph_pool_cleanup_stability() -> None:
    """Repeated steps across buckets must not leak VRAM or grow pools; close() and re-mount() must clear all pools."""
    rt_cg, _ = _build_runtime_pair(seed=909, hidden_dim=32)
    try:
        # Warmup across buckets 1, 2, 3, 4, 5, 8
        for B in (1, 2, 3, 4, 5, 8):
            s = torch.arange(B, device="cuda", dtype=torch.int32)
            t = torch.randint(1, 200, (B, 4), device="cuda", dtype=torch.int32)
            h = torch.randn((B, 4, 32), device="cuda", dtype=torch.bfloat16)
            rt_cg.observe(s, t, hidden=h)
            _ = rt_cg.propose(s, K=3)

        torch.cuda.synchronize()
        obs_pool_warm = len(rt_cg._native_obs_cg_pool)
        t1_pool_warm = len(rt_cg._tier1_cg_pool)
        mem_warm = torch.cuda.memory_allocated()

        # Run 32 repeated steps cycling through all buckets -> pool sizes and VRAM must remain flat!
        for step in range(32):
            B = (1, 2, 3, 4, 5, 8)[step % 6]
            s = torch.arange(B, device="cuda", dtype=torch.int32)
            t = torch.randint(1, 200, (B, 4), device="cuda", dtype=torch.int32)
            h = torch.randn((B, 4, 32), device="cuda", dtype=torch.bfloat16)
            rt_cg.observe(s, t, hidden=h)
            _ = rt_cg.propose(s, K=3)

        torch.cuda.synchronize()
        assert len(rt_cg._native_obs_cg_pool) == obs_pool_warm, "Unbounded _native_obs_cg_pool growth!"
        assert len(rt_cg._tier1_cg_pool) == t1_pool_warm, "Unbounded _tier1_cg_pool growth!"
        mem_after = torch.cuda.memory_allocated()
        assert (mem_after - mem_warm) < 2 * 1024 * 1024, (
            f"VRAM grew by {(mem_after - mem_warm) / (1024 * 1024):.2f} MiB across repeated CG steps!"
        )

        # Re-mount must clear ALL graph pools so no stale graphs reference freed tensors!
        vb, eos = _make_vocab(256)
        rt_cg.mount(vb, eos, hidden_dim=32)
        assert len(rt_cg._native_obs_cg_pool) == 0, "mount() leaked stale _native_obs_cg_pool entries!"
        assert len(rt_cg._tier1_cg_pool) == 0, "mount() leaked stale _tier1_cg_pool entries!"

        # Exercise once after re-mount, then close() must clear all pools!
        s1 = torch.tensor([0], device="cuda", dtype=torch.int32)
        t1 = torch.tensor([[10, 11, 12, 13]], device="cuda", dtype=torch.int32)
        h1 = torch.randn((1, 4, 32), device="cuda", dtype=torch.bfloat16)
        rt_cg.observe(s1, t1, hidden=h1)
        _ = rt_cg.propose(s1, K=3)
        assert len(rt_cg._native_obs_cg_pool) >= 1
        assert len(rt_cg._tier1_cg_pool) >= 1

        rt_cg.close()
        assert len(rt_cg._native_obs_cg_pool) == 0, "close() leaked _native_obs_cg_pool!"
        assert len(rt_cg._tier1_cg_pool) == 0, "close() leaked _tier1_cg_pool!"
        assert len(rt_cg._cg_pool) == 0
        assert len(rt_cg._par_cg_pool) == 0
        assert len(rt_cg._obs_cg_pool) == 0
    finally:
        rt_cg.close()


# ---------------------------------------------------------------------------
# 10. Pre-obs CG with `torch.device("cuda")` (no index) + `req_states` swap
# ---------------------------------------------------------------------------


def test_vllm_plugin_pre_obs_cg_device_cuda_no_index_and_req_states_swap() -> None:
    """`device=torch.device('cuda')` (index=None) must still hit pre-obs CG, and swapping `req_states` must not crash or read stale pointers."""
    torch.manual_seed(1001)
    torch.cuda.manual_seed_all(1001)
    opts: dict[str, Any] = {
        "runtime_v2": True,
        "profile": "agent-parallel",
        "use_native_cuda_batch": True,
        "enable_cuda_graphs": True,
        "enable_online_training": False,
        "enable_parallel_agent_guard": False,
        "enable_roofline_guard": False,
        "enable_speculate_or_learn": False,
        "enable_verify_cost_k": False,
        "enable_knapsack": False,
        "enable_parallel_readout": False,
        "enable_dspruce_shortlist": False,
        "max_slots": 16,
        "max_draft_batch": 8,
        "num_taps": 1,
        "d_u": 64,
        "n_layers": 2,
    }
    spec_cfg = SimpleNamespace(num_speculative_tokens=3, speculator_options=opts)
    hf_txt = SimpleNamespace(hidden_size=32, num_hidden_layers=4, num_experts=0, num_experts_per_tok=0)
    vllm_cfg = SimpleNamespace(
        speculative_config=spec_cfg,
        model_config=SimpleNamespace(model="test-cuda-noindex", dtype=torch.bfloat16, hf_text_config=hf_txt),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=256),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, mamba_cache_mode="none"),
        compilation_config=None,
    )
    # Deliberately pass torch.device("cuda") WITHOUT :0 index!
    spec = UniSpecVllmPluginSpeculator(vllm_config=vllm_cfg, device=torch.device("cuda"))
    runner = SimpleNamespace(tokenizer=_DummyTokenizer(256))
    target = nn.Sequential(nn.Linear(32, 32)).to("cuda", dtype=torch.bfloat16)
    spec.on_target_model_loaded(target, runner=runner)
    try:
        rs1 = _make_req_states(max_reqs=4, max_len=64)
        rs1.req_ids = ["r0"]
        rs1.all_token_ids.gpu[0, :12] = torch.arange(1, 13, device="cuda", dtype=torch.int32)
        rs1.total_len.np[0] = 12
        rs1.total_len.gpu[0] = 12
        spec.req_states = rs1

        ib = SimpleNamespace(
            num_reqs=1,
            req_ids=["r0"],
            num_tokens=4,
            num_tokens_no_spec=1,
            query_start_loc=torch.tensor([0, 4], device="cuda", dtype=torch.int32),
            idx_mapping=torch.tensor([0], device="cuda", dtype=torch.int32),
            idx_mapping_np=np.array([0], dtype=np.int32),
            has_structured_output_reqs=False,
        )
        hs = torch.randn((4, 32), device="cuda", dtype=torch.bfloat16)
        out1 = spec.propose(
            input_batch=ib,
            last_hidden_states=hs,
            last_sampled=torch.tensor([12], device="cuda", dtype=torch.int32),
            num_sampled=torch.tensor([2], device="cuda", dtype=torch.int32),
            num_rejected=torch.tensor([1], device="cuda", dtype=torch.int32),
        )
        assert out1.shape == (1, 3)
        assert (
            getattr(spec, "_v2_pre_obs_fast_calls", 0) >= 1 or len(spec._v2_pre_obs_cg_pool) >= 1
        ), "Pre-obs fast path was silently skipped when self.device == torch.device('cuda') (index=None)!"

        # Swap req_states with a brand-new buffer of different shape & dtype (int64) -> must NOT read stale pointers!
        rs2 = SimpleNamespace(
            all_token_ids=SimpleNamespace(gpu=torch.full((6, 96), 42, device="cuda", dtype=torch.int64)),
            total_len=SimpleNamespace(
                gpu=torch.full((6,), 20, device="cuda", dtype=torch.int64),
                np=np.full((6,), 20, dtype=np.int64),
            ),
            req_ids=["r0"],
        )
        spec.req_states = rs2
        out2 = spec.propose(
            input_batch=ib,
            last_hidden_states=hs,
            last_sampled=torch.tensor([42], device="cuda", dtype=torch.int32),
            num_sampled=torch.tensor([2], device="cuda", dtype=torch.int32),
            num_rejected=torch.tensor([1], device="cuda", dtype=torch.int32),
        )
        assert out2.shape == (1, 3)
        torch.cuda.synchronize()
    finally:
        spec._v2_shim.runtime.close()


# ---------------------------------------------------------------------------
# 11. Native CUDA M<=8 / M>8 boundary parity (B=1,3,4,8,9,16) vs PyTorch eager
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B", [1, 3, 4, 8, 9, 16])
def test_native_cuda_boundary_batch_sizes_observe_propose_parity(B: int) -> None:
    """Verify native CUDA observe+propose (CG vs eager AND native vs PyTorch) across M<=8 and M>8 boundaries."""
    vb, eos = _make_vocab(256)
    seed = 1100 + B
    rts: list[UniSpecRuntime] = []
    for use_native, use_cg in ((True, True), (True, False), (False, False)):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cfg = RuntimeConfig(
            core=Core1DS2Config(
                d_u=64,
                n_layers=2,
                byte_head_dim=32,
                bridge_bottleneck=256,
                use_fp8_embed=False,
            ),
            replay=ReplayConfig(
                fifo_cap=128,
                reservoir_cap=32,
                batch_size=8,
                min_samples_to_train=100_000,
                train_every_ingests=100_000,
                enable_gear2_w2_lora=False,
                async_enabled=False,
            ),
            max_slots=32,
            max_draft_batch=16,
            history_window=64,
            enable_cuda_graphs=use_cg,
            use_native_cuda_batch=use_native,
            enable_online_training=True,
            enable_dash_carry=False,
            enable_two_scale_ctx=False,
            enable_roofline_guard=False,
            enable_speculate_or_learn=False,
            enable_verify_cost_k=False,
            enable_knapsack=False,
            enable_dynamic_copy_ramp=False,
            enable_parallel_readout=False,
            enable_dspruce_shortlist=False,
            device="cuda",
            dtype=torch.bfloat16,
        )
        rt = UniSpecRuntime(cfg)
        rt.mount(vb, eos, hidden_dim=32, num_taps=1)
        rts.append(rt)

    rt_nat_cg, rt_nat_eg, rt_pt = rts
    try:
        assert rt_nat_cg._native is not None
        assert rt_nat_eg._native is not None
        assert rt_pt._native is None
        sids = torch.arange(B, device="cuda", dtype=torch.int32)
        g = torch.Generator(device="cuda").manual_seed(2200 + B)
        for step in range(4):
            toks = torch.randint(1, 200, (B, 4), device="cuda", dtype=torch.int32, generator=g)
            for b_i in range(B):
                nv = 1 + ((step + b_i) % 4)
                if nv < 4:
                    toks[b_i, nv:] = -1
            h = torch.randn((B, 4, 32), device="cuda", dtype=torch.bfloat16, generator=g)
            for rt in (rt_nat_cg, rt_nat_eg, rt_pt):
                rt.observe(sids, toks, hidden=h)

        # 1. Native CG vs Native eager must be tight/bit-identical across B=1,3,4,8,9,16!
        _assert_runtime_state_parity(rt_nat_cg, rt_nat_eg, tag=f"nat_cg_vs_eg_B={B}")
        d_nat_cg = rt_nat_cg.propose(sids, K=3)
        d_nat_eg = rt_nat_eg.propose(sids, K=3)
        torch.testing.assert_close(d_nat_cg, d_nat_eg, msg=f"B={B} native CG vs eager drafts")

        # 2. Native CUDA vs PyTorch reference: compare aligned pre-token replay z_steps (`buf_z`) + Tier-1 + drafts!
        n_f = int(rt_nat_cg.trainer._fifo_ptr.item())
        assert n_f == int(rt_pt.trainer._fifo_ptr.item())
        torch.testing.assert_close(
            rt_nat_cg.trainer.buf_z[:n_f, :4].float(),
            rt_pt.trainer.buf_z[:n_f, :4].float(),
            atol=8e-2,
            rtol=5e-2,
            msg=f"B={B} native vs PyTorch buf_z drift",
        )
        torch.testing.assert_close(rt_nat_cg.tier1.hist[:B], rt_pt.tier1.hist[:B], msg=f"B={B} tier1.hist")
        d_pt = rt_pt.propose(sids, K=3)
        assert d_nat_cg.shape == d_pt.shape == (B, 3)
        assert bool((d_nat_cg >= 0).all().item())
        assert bool((d_nat_cg < 256).all().item())
    finally:
        rt_nat_cg.close()
        rt_nat_eg.close()
        rt_pt.close()


# ---------------------------------------------------------------------------
# 12. 4-tap StaticMultiLayerTapBuffer Triton fast path + non-Triton CG fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_no_triton", [False, True])
def test_vllm_plugin_4tap_multitap_normal_and_tail_gather_parity(
    monkeypatch: pytest.MonkeyPatch, force_no_triton: bool
) -> None:
    """Verify 4-tap StaticMultiLayerTapBuffer (n_hs <= max_tokens AND n_hs > max_tokens tail fallback)
    matches eager bit-for-bit on BOTH the Triton fast path AND the non-Triton `_v2_pre_obs_cg_pool` fallback!"""
    import unispec.vllm_plugin as vp

    if force_no_triton:
        monkeypatch.setattr(vp, "_HAS_TRITON", False)

    class _FourLayerTarget(nn.Module):
        def __init__(self, hidden_size: int = 32) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(8)])
            self.model.norm = nn.LayerNorm(hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for lyr in self.model.layers:
                x = lyr(x)
            return self.model.norm(x)

    def _build_4tap_spec(enable_cg: bool) -> UniSpecVllmPluginSpeculator:
        torch.manual_seed(1201)
        torch.cuda.manual_seed_all(1201)
        opts: dict[str, Any] = {
            "runtime_v2": True,
            "profile": "agent-parallel",
            "use_native_cuda_batch": True,
            "enable_cuda_graphs": enable_cg,
            "enable_online_training": True,
            "enable_parallel_agent_guard": False,
            "enable_roofline_guard": False,
            "enable_speculate_or_learn": False,
            "enable_verify_cost_k": False,
            "enable_knapsack": False,
            "enable_parallel_readout": False,
            "enable_dspruce_shortlist": False,
            "max_slots": 16,
            "max_draft_batch": 8,
            "num_taps": 4,
            "d_u": 64,
            "n_layers": 2,
        }
        spec_cfg = SimpleNamespace(num_speculative_tokens=3, speculator_options=opts)
        hf_txt = SimpleNamespace(hidden_size=32, num_hidden_layers=8, num_experts=0, num_experts_per_tok=0)
        vllm_cfg = SimpleNamespace(
            speculative_config=spec_cfg,
            model_config=SimpleNamespace(model="test-4tap", dtype=torch.bfloat16, hf_text_config=hf_txt),
            scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=256),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False, mamba_cache_mode="none"),
            compilation_config=None,
        )
        dev = torch.device("cuda", torch.cuda.current_device())
        spec = UniSpecVllmPluginSpeculator(vllm_config=vllm_cfg, device=dev)
        runner = SimpleNamespace(tokenizer=_DummyTokenizer(256))
        target = _FourLayerTarget(32).to(dev, dtype=torch.bfloat16)
        spec.on_target_model_loaded(target, runner=runner)
        # Shrink tap max_tokens to 12 so we can test BOTH n_hs<=12 AND n_hs=20 (> max_tokens) tail gather!
        assert spec._v2_multi_tap is not None and spec._v2_multi_tap.num_taps == 4
        spec._v2_multi_tap.max_tokens = 12
        spec._v2_multi_tap.buffers = torch.zeros((4, 12, 32), device=dev, dtype=torch.bfloat16)
        rt = spec._v2_shim.runtime
        rt.trainer.cfg.async_enabled = False
        rt.trainer.cfg.train_every_ingests = 100_000
        rt.trainer.cfg.min_samples_to_train = 100_000
        return spec

    spec_cg = _build_4tap_spec(True)
    spec_eg = _build_4tap_spec(False)
    try:
        rs_cg = _make_req_states(max_reqs=8, max_len=128)
        rs_eg = _make_req_states(max_reqs=8, max_len=128)
        spec_cg.req_states = rs_cg
        spec_eg.req_states = rs_eg
        for rs in (rs_cg, rs_eg):
            rs.req_ids = ["t-0", "t-1", "t-2"]
            for i in range(3):
                rs.all_token_ids.gpu[i, :32] = torch.arange(10 + i, 42 + i, device="cuda", dtype=torch.int32)
                rs.total_len.np[i] = 20
                rs.total_len.gpu[i] = 20

        g = torch.Generator(device="cuda").manual_seed(1299)
        # Case A: n_hs=12 <= max_tokens=12 (all rows inside static tap buffer!)
        tap_vals_a = torch.randn((4, 12, 32), device="cuda", dtype=torch.bfloat16, generator=g)
        hs_a = torch.randn((12, 32), device="cuda", dtype=torch.bfloat16, generator=g)
        for sp in (spec_cg, spec_eg):
            sp._v2_multi_tap.buffers.copy_(tap_vals_a)
        ib_a = SimpleNamespace(
            num_reqs=3,
            req_ids=["t-0", "t-1", "t-2"],
            session_ids=["s0", "s0", "s0"],
            num_tokens=12,
            num_tokens_no_spec=3,
            query_start_loc=torch.tensor([0, 4, 8, 12], device="cuda", dtype=torch.int32),
            idx_mapping=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
            has_structured_output_reqs=False,
        )
        ns_a = torch.tensor([3, 1, 4], device="cuda", dtype=torch.int32)
        nr_a = torch.tensor([1, 3, 0], device="cuda", dtype=torch.int32)
        ls_a = torch.tensor([20, 21, 22], device="cuda", dtype=torch.int32)
        out_cg_a = spec_cg.propose(input_batch=ib_a, last_hidden_states=hs_a, last_sampled=ls_a, num_sampled=ns_a, num_rejected=nr_a)
        out_eg_a = spec_eg.propose(input_batch=ib_a, last_hidden_states=hs_a, last_sampled=ls_a, num_sampled=ns_a, num_rejected=nr_a)
        torch.testing.assert_close(out_cg_a, out_eg_a, msg=f"4tap normal (no_triton={force_no_triton})")

        # Case B: n_hs=20 > max_tokens=12 (req 0 at rows 0..3 falls BEFORE tail_off=8 -> fallback; req 1..2 in tail!)
        tap_vals_b = torch.randn((4, 12, 32), device="cuda", dtype=torch.bfloat16, generator=g)
        hs_b = torch.randn((20, 32), device="cuda", dtype=torch.bfloat16, generator=g)
        for sp in (spec_cg, spec_eg):
            sp._v2_multi_tap.buffers.copy_(tap_vals_b)
        ib_b = SimpleNamespace(
            num_reqs=3,
            req_ids=["t-0", "t-1", "t-2"],
            session_ids=["s0", "s0", "s0"],
            num_tokens=20,
            num_tokens_no_spec=3,
            query_start_loc=torch.tensor([0, 4, 12, 20], device="cuda", dtype=torch.int32),
            idx_mapping=torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32),
            idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
            has_structured_output_reqs=False,
        )
        out_cg_b = spec_cg.propose(input_batch=ib_b, last_hidden_states=hs_b, last_sampled=ls_a, num_sampled=ns_a, num_rejected=nr_a)
        out_eg_b = spec_eg.propose(input_batch=ib_b, last_hidden_states=hs_b, last_sampled=ls_a, num_sampled=ns_a, num_rejected=nr_a)
        torch.testing.assert_close(out_cg_b, out_eg_b, msg=f"4tap tail-gather (no_triton={force_no_triton})")
        _assert_runtime_state_parity(
            spec_cg._v2_shim.runtime,
            spec_eg._v2_shim.runtime,
            tag=f"4tap_no_triton={force_no_triton}",
        )
        if force_no_triton:
            assert len(spec_cg._v2_pre_obs_cg_pool) >= 1
        else:
            assert getattr(spec_cg, "_v2_pre_obs_fast_calls", 0) >= 2
    finally:
        spec_cg._v2_shim.runtime.close()
        spec_eg._v2_shim.runtime.close()
