"""Tests for Speculators v0.10.0 upgrades integrated into UniSpec."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from unispec.hooks.multilayer_tap import (
    StaticMultiLayerTapBuffer,
    detect_final_norm_style,
    resolve_layer_tap_plan,
    sample_tap_layer_candidates,
)
from unispec.models.lattice_reranker import (
    LatticeRerankerConfig,
    LatticeScores,
    LiLiCorrHead,
    compute_lilicorr_loss,
)
from unispec.runtime.async_trainer import (
    AsyncAdapterTrainer,
    ReplayConfig,
    WholeMatrixMuon,
    _compute_per_position_weights,
)
from unispec.runtime.core_1d_s2 import chunked_fused_linear_loss
from unispec.runtime.runtime import (
    LiveStepCostRoofline,
    RuntimeConfig,
    UniSpecRuntime,
    VerifyCostCalibrator,
)
from unispec.vllm_plugin import recommended_vllm_compilation_config


class _DummyNorm(nn.Module):
    def __init__(self, dim: int, init_val: float = 1.0, add_unit_offset: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((dim,), init_val))
        self.add_unit_offset = add_unit_offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyGatedDeltaNet(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyLayer(nn.Module):
    def __init__(self, recurrent: bool = False) -> None:
        super().__init__()
        self.block = _DummyGatedDeltaNet() if recurrent else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DummyTargetModel(nn.Module):
    def __init__(self, n_layers: int = 12, recurrent_mask: list[bool] | None = None, gemma_norm: bool = False) -> None:
        super().__init__()
        rm = recurrent_mask or [False] * n_layers
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyLayer(rm[i]) for i in range(n_layers)])
        self.model.norm = _DummyNorm(32, init_val=(0.0 if gemma_norm else 1.0), add_unit_offset=gemma_norm)


def test_sample_tap_layer_candidates_feasible_and_adversarial() -> None:
    # Exact CodeRabbit #1246 dead-end edge case: 3 layers, pick 2, minimum_gap=1 -> ONLY (0, 2) is feasible
    res = sample_tap_layer_candidates(
        num_layers=3,
        num_layer_ids=2,
        num_candidates_per_bias=1,
        bias_types=("uniform",),
        minimum_gap=1,
        seed=42,
    )
    assert res["uniform"] == [(0, 2)]

    # All 5 bias types with minimum_gap=1 enforce abs(a-b) > 1
    all5 = sample_tap_layer_candidates(
        num_layers=32,
        num_layer_ids=4,
        num_candidates_per_bias=3,
        minimum_gap=1,
        seed=7,
    )
    for btype in ("uniform", "deep", "shallow", "tails", "center"):
        assert len(all5[btype]) == 3
        for tup in all5[btype]:
            assert len(tup) == 4
            assert all(tup[i + 1] - tup[i] > 1 for i in range(3))

    # Infeasible gap must fail cleanly with ValueError
    with pytest.raises(ValueError):
        sample_tap_layer_candidates(num_layers=4, num_layer_ids=3, minimum_gap=2)


def test_multilayer_tap_gemma_norm_and_recurrent_detection() -> None:
    # Hybrid GDN + Gemma-style final norm (Qwen3.5 MoE style)
    rec_mask = [i % 2 == 0 for i in range(12)]
    m = _DummyTargetModel(n_layers=12, recurrent_mask=rec_mask, gemma_norm=True)
    hf_cfg = SimpleNamespace(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForConditionalGeneration"])
    assert detect_final_norm_style(m, hf_cfg) == "gemma_plus_one"
    plan = resolve_layer_tap_plan(m, hf_text_config=hf_cfg, num_taps=4, minimum_gap=1)
    assert plan.has_recurrent_layers is True
    assert plan.final_norm_style == "gemma_plus_one"
    assert plan.has_final_norm_tap is True
    # All picked intermediate taps must be full-attention (odd indices) and non-adjacent
    assert all((idx % 2 == 1) for idx in plan.tap_indices)
    assert all(plan.tap_indices[i + 1] - plan.tap_indices[i] > 1 for i in range(len(plan.tap_indices) - 1))

    # Explicit tap_layer_ids override works and filters OOB safely
    plan_exp = resolve_layer_tap_plan(m, hf_text_config=hf_cfg, tap_layer_ids=[-5, 1, 5, 9, 999])
    assert plan_exp.tap_indices == (1, 5, 9)


def test_lilicorr_head_greedy_viterbi_hostile_and_loss() -> None:
    # 1. Greedy vs Viterbi distinction on an explicit 2-slot lattice
    cands = torch.tensor([[[10, 20], [30, 40]]])  # [N=1, S=2, K=2]
    start = torch.tensor([[1.0, 0.9]])            # Greedy picks k=0 (1.0)
    pairs = torch.tensor([[[[0.0, 0.1], [0.0, 5.0]]]])  # k=1 -> k=1 scores 0.9+5.0=5.9 > 1.0+0.1=1.1
    sc = LatticeScores(cands, start, pairs)
    assert sc.greedy_ids().tolist() == [[10, 40]]
    assert sc.viterbi_ids().tolist() == [[20, 40]]

    # 2. LiLiCorrHead forward + hostile NaN/Inf logprobs + anchor_valid=False + single-slot S=1
    cfg = LatticeRerankerConfig(model_hidden_size=32, block_size=5, candidate_topk=4, hidden_size=32, factor_dim=16, num_layers=1, num_heads=4)
    head = LiLiCorrHead(cfg)
    tok_emb = torch.randn(2, 4, 4, 32)
    lp = torch.tensor([[[-0.2, -1.5, -2.0, -3.0]] * 4, [[float("nan"), float("-inf"), float("inf"), -1.0]] * 4])
    ph = torch.randn(2, 4, 32)
    ah = torch.randn(2, 32)
    av = torch.tensor([True, False])
    st, pr = head(tok_emb, lp, ph, ah, av)
    assert st.shape == (2, 4) and pr.shape == (2, 3, 4, 4)
    assert torch.isfinite(st).all() and torch.isfinite(pr).all()

    # Single-slot S=1
    st1, pr1 = head(tok_emb[:, :1], lp[:, :1], ph[:, :1], ah, av)
    assert st1.shape == (2, 4) and pr1.shape == (2, 0, 4, 4)

    # 3. Prefix-validity loss: row 0 hits all 4 slots, row 1 misses slot 0 (even though it hits slot 1!)
    cand_ids = torch.tensor([
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],
    ])
    tgt = torch.tensor([
        [2, 7, 9, 16],     # 4/4 hit
        [999, 6, 10, 14],  # slot 0 miss -> entire row prefix_valid == 0!
    ])
    loss, metrics = compute_lilicorr_loss(LatticeScores(cand_ids, st, pr), tgt)
    assert torch.isfinite(loss)
    assert abs(float(metrics["lilicorr_prefix_hit_rate"]) - 0.5) < 1e-6
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

    # All-miss degenerate case must not NaN
    loss_zero, m_zero = compute_lilicorr_loss(LatticeScores(cand_ids, st.detach(), pr.detach()), torch.full_like(tgt, -1))
    assert torch.isfinite(loss_zero) and float(m_zero["lilicorr_prefix_hit_rate"]) == 0.0


def test_chunked_fused_linear_loss_exact_parity() -> None:
    torch.manual_seed(0)
    N, D, V = 29, 32, 127
    hd = torch.randn(N, D, requires_grad=True)
    hv = torch.randn(N, D)
    W = torch.randn(V, D) * 0.1
    tgt = torch.randint(0, V, (N,))
    tgt[3] = -1  # masked target
    weights = torch.rand(N)

    # Naive full [N, V] reference
    hd_ref = hd.detach().clone().requires_grad_(True)
    lg_d = F.linear(hd_ref, W).float()
    lg_v = F.linear(hv, W).float()
    log_q = F.log_softmax(lg_d, dim=-1)
    log_p = F.log_softmax(lg_v, dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    valid = (tgt >= 0) & (tgt < V)
    ce_ref = (-log_q.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1) * weights * valid.float()).sum() / weights.sum()
    kl_ref = ((p * (log_p - log_q)).sum(-1) * weights).sum() / weights.sum()
    rkl_ref = ((q * (log_q - log_p)).sum(-1) * weights).sum() / weights.sum()
    tv_ref = (0.5 * (p - q).abs().sum(-1) * weights).sum() / weights.sum()
    tot_ref = 0.2 * ce_ref + 0.5 * kl_ref + 0.2 * rkl_ref + 0.1 * tv_ref
    tot_ref.backward()

    for cs in (1, 7, 17, 64):
        hd_c = hd.detach().clone().requires_grad_(True)
        tot_c, parts = chunked_fused_linear_loss(
            hd_c, W, verifier_hidden=hv, target_ids=tgt, weights=weights,
            w_ce=0.2, w_kl=0.5, w_rkl=0.2, w_tv=0.1, chunk_size=cs,
        )
        tot_c.backward()
        assert torch.allclose(tot_c, tot_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(hd_c.grad, hd_ref.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(parts["ce"], ce_ref, atol=1e-5)
        assert torch.allclose(parts["kl"], kl_ref, atol=1e-5)

    # Empty N=0 edge case
    z, _ = chunked_fused_linear_loss(torch.empty(0, D), W)
    assert float(z) == 0.0


def test_dpace_weights_and_whole_matrix_muon() -> None:
    nll = torch.tensor([[0.1, 0.2, 2.0, 3.0], [2.5, 2.5, 2.5, 2.5]])
    valid = torch.ones_like(nll)
    w_dpace = _compute_per_position_weights(nll, valid, mode="dpace", dpace_alpha=0.5)
    assert w_dpace.shape == nll.shape
    # Position 0 always has weight 1.0, later positions decay monotonically
    assert torch.allclose(w_dpace[:, 0], torch.ones(2))
    assert (w_dpace[:, :-1] >= w_dpace[:, 1:] - 1e-6).all()
    # Confident row 0 assigns more relative weight to position 1 than uncertain row 1
    assert float(w_dpace[0, 1]) > float(w_dpace[1, 1])

    # WholeMatrixMuon converges on a learnable 2D + 1D linear target with zero NaNs
    torch.manual_seed(0)
    lin = nn.Linear(16, 8)
    w_true = torch.randn(16, 8) * 0.5
    b_true = torch.randn(8) * 0.2
    opt = WholeMatrixMuon(lin.parameters(), lr=1e-1, momentum=0.9, weight_decay=1e-3, ns_steps=5)
    x = torch.randn(64, 16)
    y = x @ w_true + b_true
    loss0 = F.mse_loss(lin(x), y).item()
    for _ in range(60):
        opt.zero_grad()
        loss = F.mse_loss(lin(x), y)
        loss.backward()
        opt.step()
    loss1 = F.mse_loss(lin(x), y).item()
    assert loss1 < loss0 * 0.02
    assert all(torch.isfinite(p).all() for p in lin.parameters())


def test_prefill_split_roofline_and_verify_cost_calibrator() -> None:
    # 1. Mixed-prefill 80ms steps must NOT distort decode-only roofline EMAs (#1292)
    rf = LiveStepCostRoofline(margin=1.03, min_samples=4, probe_interval=16)
    for _ in range(6):
        rf.record_step(10.0, is_spec=False, committed_tokens=1, batch_size=128)
        rf.record_step(12.0, is_spec=True, committed_tokens=256, batch_size=128)  # tau=2.0 > 1.03*1.2
    assert rf.should_shadow(batch_size=128) is False
    # Inject 20 eager mixed-prefill steps of 95ms each
    for _ in range(20):
        rf.record_step(95.0, is_spec=True, committed_tokens=128, batch_size=128, is_prefill=True)
    assert rf.prefill_steps == 20
    assert rf.prefill_avg_ms > 90.0
    assert rf.should_shadow(batch_size=128) is False  # decode EMA stayed untouched!

    # 2. VerifyCostCalibrator: recurrent slope > attention slope (#1326), prefill & capture-overflow skipped (#1365)
    vc_rec = VerifyCostCalibrator(max_t=16, is_recurrent_target=True, max_cudagraph_capture_size=512)
    vc_att = VerifyCostCalibrator(max_t=16, is_recurrent_target=False, max_cudagraph_capture_size=512)
    assert vc_rec.costs_ms[16] > vc_att.costs_ms[16]
    vc_rec.record(8, 120.0, is_prefill=True)
    vc_rec.record(8, 120.0, is_prefill=False, total_tokens=1024)
    assert vc_rec.counts[8] == 0
    assert vc_rec.skipped_prefill_steps == 1
    assert vc_rec.skipped_eager_overflow_steps == 1
    # At batch_size=128 with capture cap 512, max captured K is (512 // 128) - 1 = 3
    k_sel = vc_att.select_optimal_k([0.99] * 7, max_k=7, batch_size=128)
    assert k_sel <= 3

    # 3. recommended_vllm_compilation_config covers 6144 and B*(K+1)
    cc = recommended_vllm_compilation_config(max_num_seqs=512, num_speculative_tokens=7, max_prefill_tokens=6144)
    assert cc["max_cudagraph_capture_size"] >= 6144
    assert 6144 in cc["cudagraph_capture_sizes"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_muon_strict_miss_nan_hidden_and_lattice_runtime() -> None:
    ckpt = "/home/dario/unispec/dist/unispec-v1/model.safetensors"
    vocab_bytes = [f"tok{i}".encode() for i in range(512)]
    cfg = RuntimeConfig(
        device="cuda",
        dtype=torch.bfloat16,
        max_slots=32,
        max_draft_batch=32,
        num_taps=2,
        ctx_window=32,
        enable_online_training=True,
        enable_cuda_graphs=False,
        enable_lattice_reranker=True,
        lattice_candidate_topk=4,
        replay=ReplayConfig(
            optimizer="muon",
            per_position_loss_weight="dpace",
            selector_miss_policy="strict",
            quantized_verifier_mode=True,
            anneal_start_step=1,
            anneal_lr_factor=0.1,
            min_samples_to_train=4,
            batch_size=4,
            train_steps_per_job=2,
            async_enabled=False,
        ),
    )
    rt = UniSpecRuntime(cfg)
    rt.mount(vocab_bytes, [0], hidden_dim=64, num_taps=2, ctx_window=32, pretrained_ckpt=ckpt)
    assert isinstance(rt.trainer.opt, WholeMatrixMuon)
    assert rt.lattice_reranker is not None

    # Hostile NaN/Inf hidden ingestion must mask buf_has_h to False with ZERO sync!
    sids = torch.arange(4, device="cuda", dtype=torch.long)
    toks = torch.randint(1, 200, (4, 5), device="cuda", dtype=torch.long)
    h = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    h[0, 0] = float("nan")
    h[2, 5] = float("inf")
    tk_ids = torch.randint(1, 200, (4, 5, 8), device="cuda", dtype=torch.int32)
    tk_ids[:, :, 0] = toks.to(torch.int32)
    tk_ids[1, 0, :] = 499  # force gold miss on row 1 pos 0 for strict miss policy
    tk_lp = torch.linspace(-0.2, -3.0, 8, device="cuda", dtype=torch.bfloat16).view(1, 1, 8).expand(4, 5, 8).clone()

    torch.cuda.synchronize()
    rt.observe(sids, toks, hidden=h, target_topk_ids=tk_ids, target_topk_logprobs=tk_lp)
    rt.observe(sids, toks, hidden=h, target_topk_ids=tk_ids, target_topk_logprobs=tk_lp)
    ran = rt.trainer.maybe_trigger_train(force_sync=True, batch_size=4)
    assert ran is True
    assert rt.trainer._check_shadow_finite() is True
    # Quantized-verifier low-LR annealing fired after step 1
    assert abs(rt.trainer.opt.param_groups[0]["lr"] - cfg.replay.lr * 0.1) < 1e-8

    # End-to-end LiLiCorr candidate-lattice reranking via UniSpecRuntime (uses post-mount checkpoint d_u=640!)
    cands = torch.randint(1, 200, (2, 4, 4), device="cuda", dtype=torch.long)
    c_lp = torch.linspace(-0.1, -2.5, 4, device="cuda").view(1, 1, 4).expand(2, 4, 4).clone()
    ph = torch.randn(2, 4, rt.cfg.core.d_u, device="cuda", dtype=torch.bfloat16)
    ah = torch.randn(2, rt.cfg.core.d_u, device="cuda", dtype=torch.bfloat16)
    picked_g = rt.rerank_candidate_lattice(cands, c_lp, ph, ah, mode="greedy")
    picked_v = rt.rerank_candidate_lattice(cands, c_lp, ph, ah, mode="viterbi")
    assert picked_g.shape == (2, 4) and picked_v.shape == (2, 4)
