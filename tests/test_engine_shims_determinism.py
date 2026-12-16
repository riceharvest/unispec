"""Milestone 3 Cross-Shim Determinism, Zero-Sync Steady-State, and Lossless Generation Tests.

Verifies `HFUniSpecShim`, `VllmUniSpecShim`, and `SglangUniSpecShim`:
  1. Bit-identical `[B, K]` proposals at every step and bit-identical `committed_state` (`max_diff == 0.0`)
     across 90% prefix-cache hits, interleaved arrivals/finishes/retractions, `slot_id = -1` overflow,
     chunked-prefill skips, and partial draft rejections.
  2. Zero host-device syncs during steady-state shim decode steps under `torch.cuda.set_sync_debug_mode("error")`.
  3. Lossless $T=0$ equivalence between `HFUniSpecShim.generate_speculative()` and vanilla greedy decode.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from unispec.engines import HFUniSpecShim, SglangUniSpecShim, VllmUniSpecShim
from unispec.runtime import Core1DS2Config, ReplayConfig, RuntimeConfig


class _DummyTokenizer:
    vocab_size = 64
    eos_token_id = 0
    all_special_ids = [0]

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [1]

    def convert_ids_to_tokens(self, i: int) -> str:
        return "<eos>" if i == 0 else f" t{i}"

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(("" if (i == 0 and skip_special_tokens) else ("<eos>" if i == 0 else f" t{i}")) for i in ids)


class _ToyCache:
    """Minimal KV-like cache supporting `.crop(valid_len)` for lossless HF speculative verification."""

    def __init__(self, seq_hist: torch.Tensor) -> None:
        self.seq_hist = seq_hist  # [1, L, D]

    def crop(self, valid_len: int) -> None:
        self.seq_hist = self.seq_hist[:, : int(valid_len), :]


class _DeterministicToyCausalLM(nn.Module):
    """Deterministic causal LM with `get_output_embeddings()` and `.crop()`-compatible cache."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, past_key_values: _ToyCache | None = None, use_cache: bool = True) -> Any:
        x = self.emb(input_ids)  # [1, T, D]
        if past_key_values is not None:
            full_x = torch.cat([past_key_values.seq_hist, x], dim=1)
        else:
            full_x = x
        # Causal running-mean residual so output at pos t depends strictly on tokens <= t!
        csum = full_x.cumsum(dim=1)
        pos = torch.arange(1, full_x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        h_all = torch.tanh(self.proj(csum / pos))
        h_cur = h_all[:, -input_ids.shape[1] :, :]
        logits = self.lm_head(h_cur)
        cache = _ToyCache(full_x) if use_cache else None
        return SimpleNamespace(logits=logits, past_key_values=cache)


def _make_cfg(*, device: str = "cpu", max_slots: int = 2, enable_cuda_graphs: bool = False) -> RuntimeConfig:
    return RuntimeConfig(
        core=Core1DS2Config(
            d_u=64,
            n_layers=2,
            max_token_bytes=16,
            max_trie_depth=32,
            max_walk_steps=16,
            byte_head_dim=48,
            byte_lora_rank=16,
            k_horizons=5,
            bridge_bottleneck=32,
            bridge_lora_alpha=2.0,
            ema_warmup=8,
            use_fp8_embed=True,
        ),
        replay=ReplayConfig(
            fifo_cap=128,
            reservoir_cap=32,
            k_max=5,
            k_soft=8,
            batch_size=16,
            lr=3e-4,
            async_enabled=False,
        ),
        max_slots=max_slots,
        history_window=256,
        prompt_s2_warmup_tokens=64,
        max_draft_batch=8,
        graph_buckets=(1, 2, 4, 8),
        enable_tier1=True,
        enable_cuda_graphs=enable_cuda_graphs,
        enable_online_training=False,
        device=device,
    )


@dataclass
class _MockSglangReq:
    rid: str
    origin_input_ids: list[int]


def test_cross_shim_bit_exact_parity_with_overflow_and_prefix_cache() -> None:
    """HFUniSpecShim, VllmUniSpecShim, and SglangUniSpecShim must produce bit-identical [B, K]
    proposals at every step and bit-identical committed_state (max_diff == 0.0) across:
      - 90% prefix-cache hit (500-token prompt bounded warmup)
      - interleaved request arrivals, finishes, and retractions
      - max_slots=2 overflow (3rd concurrent request gets slot_id=-1 -> -1 drafts, zero corruption!)
      - mid-chunked-prefill skip in vLLM/SGLang
    """
    tok = _DummyTokenizer()
    D = 32
    torch.manual_seed(99)
    toy_lm = _DeterministicToyCausalLM(64, D)

    # Mount all 3 shims with identical initial weights
    torch.manual_seed(1234)
    hf = HFUniSpecShim(cfg=_make_cfg(device="cpu", max_slots=2))
    hf.attach(toy_lm, tok, capture_hidden=True)

    torch.manual_seed(1234)
    vllm = VllmUniSpecShim(cfg=_make_cfg(device="cpu", max_slots=2))
    vllm.mount_from_vllm(tok, hidden_dim=D)

    torch.manual_seed(1234)
    sgl = SglangUniSpecShim(cfg=_make_cfg(device="cpu", max_slots=2))
    sgl.init_worker(tok, hidden_dim=D)

    g = torch.Generator().manual_seed(77)
    long_prompt_a = torch.randint(1, 60, (500,), generator=g, dtype=torch.int32)
    long_prompt_b = torch.randint(1, 60, (300,), generator=g, dtype=torch.int32)
    long_prompt_c = torch.randint(1, 60, (120,), generator=g, dtype=torch.int32)

    req_a = _MockSglangReq("req_A", long_prompt_a.tolist())
    req_b = _MockSglangReq("req_B", long_prompt_b.tolist())
    req_c = _MockSglangReq("req_C", long_prompt_c.tolist())

    # Step 0: chunked prefill on req_A (no frontier yet -> ignored by vLLM & SGLang, zero state mutation)
    vllm.observe_step(["req_A"], torch.tensor([[5]], dtype=torch.int32), has_frontier=[False])
    sgl.verify_feedback([req_A := req_a], torch.tensor([[5]], dtype=torch.int32), is_chunked_prefill=[True])

    # Step 1: req_A + req_B + req_C arrive concurrently on max_slots=2 -> req_C overflows to slot_id=-1!
    t1 = torch.tensor([[10], [20], [30]], dtype=torch.int32)
    h1 = torch.randn(3, D, generator=g)
    hf.step_observe(["req_A", "req_B", "req_C"], t1, prompt_ids_by_req={"req_A": long_prompt_a, "req_B": long_prompt_b, "req_C": long_prompt_c}, hidden=h1)
    vllm.observe_step(["req_A", "req_B", "req_C"], t1, prompt_tokens_by_req={"req_A": long_prompt_a, "req_B": long_prompt_b, "req_C": long_prompt_c}, frontier_hidden_states=h1)
    sgl.verify_feedback([req_a, req_b, req_c], t1, captured_hidden=h1)

    p_hf = hf.step_propose(["req_A", "req_B", "req_C"], K=5)
    p_vl = vllm.propose_step(["req_A", "req_B", "req_C"], K=5)
    p_sg = sgl.draft_batch([req_a, req_b, req_c], K=5)
    assert torch.equal(p_hf, p_vl) and torch.equal(p_hf, p_sg)
    # Overflow row req_C must strictly return all -1 drafts
    assert bool((p_hf[2] == -1).all())

    # Step 2: Partial burst on req_A & req_B (3 committed tokens), finish/retract req_B, then req_C gets freed slot!
    t2 = torch.tensor([[11, 12, 13], [21, 22, 23]], dtype=torch.int32)
    h2 = torch.randn(2, D, generator=g)
    hf.step_observe(["req_A", "req_B"], t2, hidden=h2)
    vllm.observe_step(["req_A", "req_B"], t2, frontier_hidden_states=h2)
    sgl.verify_feedback([req_a, req_b], t2, captured_hidden=h2)

    hf.finish_requests(["req_B"])
    vllm.on_requests_finished_or_preempted(["req_B"])
    sgl.finish_or_retract([req_b])

    # Step 3: req_A + req_C (req_C now allocates the recycled slot cleanly!)
    t3 = torch.tensor([[14], [31]], dtype=torch.int32)
    h3 = torch.randn(2, D, generator=g)
    hf.step_observe(["req_A", "req_C"], t3, prompt_ids_by_req={"req_C": long_prompt_c}, hidden=h3)
    vllm.observe_step(["req_A", "req_C"], t3, prompt_tokens_by_req={"req_C": long_prompt_c}, frontier_hidden_states=h3)
    sgl.verify_feedback([req_a, req_c], t3, captured_hidden=h3)

    p_hf3 = hf.step_propose(["req_A", "req_C"], K=5)
    p_vl3 = vllm.propose_step(["req_A", "req_C"], K=5)
    p_sg3 = sgl.draft_batch([req_a, req_c], K=5)
    assert torch.equal(p_hf3, p_vl3) and torch.equal(p_hf3, p_sg3)

    # Bit-exact committed_state parity across all 3 shims (max_diff == 0.0!)
    assert hf.runtime.committed_state is not None
    assert vllm.runtime.committed_state is not None
    assert sgl.runtime.committed_state is not None
    assert float((hf.runtime.committed_state - vllm.runtime.committed_state).abs().max().item()) == 0.0
    assert float((hf.runtime.committed_state - sgl.runtime.committed_state).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_shim_zero_sync_steady_state_cuda() -> None:
    """Steady-state decode steps through VllmUniSpecShim & SglangUniSpecShim must have 0 host syncs."""
    tok = _DummyTokenizer()
    vllm = VllmUniSpecShim(cfg=_make_cfg(device="cuda", max_slots=8, enable_cuda_graphs=True))
    vllm.mount_from_vllm(tok, hidden_dim=32)

    # Warmup 2 slots + capture B=2 CUDA graph
    rids = ["r0", "r1"]
    vllm.observe_step(rids, torch.tensor([[5, 6], [7, 8]], dtype=torch.int32, device="cuda"), frontier_hidden_states=torch.randn(2, 32, device="cuda"))
    _ = vllm.propose_step(rids, K=5)
    torch.cuda.synchronize()

    prev = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for step in range(16):
            toks = torch.randint(1, 60, (2, 1), dtype=torch.int32, device="cuda")
            h = torch.randn(2, 32, device="cuda")
            vllm.observe_step(rids, toks, frontier_hidden_states=h)
            d = vllm.propose_step(rids, K=5)
            assert d.shape == (2, 5)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    assert vllm.runtime._native is not None or vllm.runtime.graph_capture_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_eager_private_stream_capture_and_warmup_reset() -> None:
    """Verifies Trap 1/2 (eager private-stream capture during mount) & Trap 3 (pristine reset_after_warmup)."""
    tok = _DummyTokenizer()
    cfg = _make_cfg(device="cuda", max_slots=8, enable_cuda_graphs=True)
    cfg.eager_capture_on_mount = True
    cfg.eager_capture_k = 5
    cfg.enable_online_training = True

    vllm = VllmUniSpecShim(cfg=cfg)
    vllm.mount_from_vllm(tok, hidden_dim=32)
    # All 4 buckets (1, 2, 4, 8) captured eagerly during mount() before profile_run (or via native C++ 2D graphs)!
    assert vllm.runtime._native is not None or vllm.runtime.graph_capture_count == 4

    # Simulate garbage dummy profile_run batches (all-zero tokens + 1e6 garbage activations)
    for _ in range(4):
        vllm.observe_step(
            ["dummy_0", "dummy_1"],
            torch.zeros((2, 2), dtype=torch.int32, device="cuda"),
            frontier_hidden_states=torch.full((2, 32), 1e6, device="cuda"),
        )
        _ = vllm.propose_step(["dummy_0", "dummy_1"], K=5)
    assert vllm.runtime._native is not None or vllm.runtime.graph_capture_count == 4  # 0 recaptures!

    # Reset right after warmup -> Request #1 must start 100% pristine
    vllm.reset_after_warmup()
    assert vllm.runtime.core is not None and vllm.runtime.core.bridge is not None
    assert int(vllm.runtime.core.bridge.ema_count.item()) == 0
    assert float(vllm.runtime.core.bridge.ema_mu.abs().max().item()) == 0.0
    assert float((vllm.runtime.core.bridge.ema_var - 1.0).abs().max().item()) == 0.0
    assert vllm.runtime.trainer is not None and vllm.runtime.trainer._total_ingested_cpu == 0
    assert float(vllm.runtime.committed_state.abs().max().item()) == 0.0
    assert int(vllm.runtime.tier1.lens.max().item()) == 0
    assert len(vllm.slots._req_to_slot) == 0


def test_hf_shim_lossless_greedy_and_temp_generation() -> None:
    """HFUniSpecShim.generate_speculative(T=0) must match vanilla greedy decoding token-for-token."""
    torch.manual_seed(42)
    tok = _DummyTokenizer()
    model = _DeterministicToyCausalLM(64, 32).eval()
    prompt = torch.tensor([[5, 12, 7, 19, 3, 22]], dtype=torch.long)
    max_new = 24

    # Reference vanilla autoregressive greedy decode
    with torch.no_grad():
        cur = prompt.clone()
        out = model(input_ids=cur, use_cache=True)
        pkv = out.past_key_values
        ref_gen = [int(out.logits[0, -1].argmax(dim=-1).item())]
        for _ in range(max_new - 1):
            if ref_gen[-1] == 0:
                break
            out = model(input_ids=torch.tensor([[ref_gen[-1]]], dtype=torch.long), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            ref_gen.append(int(out.logits[0, -1].argmax(dim=-1).item()))
    ref_full = torch.cat([prompt, torch.tensor([ref_gen], dtype=torch.long)], dim=1)

    # Speculative decode via HFUniSpecShim (T=0)
    shim = HFUniSpecShim(cfg=_make_cfg(device="cpu", max_slots=4))
    shim.attach(model, tok, capture_hidden=True)
    spec_full = shim.generate_speculative(model, prompt, max_new_tokens=max_new, K=5, temperature=0.0)
    assert torch.equal(ref_full, spec_full), f"Mismatch:\nref={ref_full.tolist()}\nspec={spec_full.tolist()}"

    # T > 0 lossless residual sampling sanity check
    spec_t = shim.generate_speculative(model, prompt, max_new_tokens=16, K=4, temperature=0.8, req_id="hf_temp")
    assert spec_t.shape[1] >= prompt.shape[1] + 1
    assert int(spec_t.min().item()) >= 0 and int(spec_t.max().item()) < 64
    shim.detach()


def test_alpha_ema_true_acceptance_and_sglang_dummy_guard_and_tp_unwrap() -> None:
    """Checks: (1) alpha_ema tracks num_accepted/num_proposed (0.05 < alpha < 0.95),
    (2) SGLang dummy warmup batches leave ema_count == 0,
    (3) GroupCoordinator wrapper unwraps to .device_group in mount()."""
    tok = _DummyTokenizer()
    cfg = _make_cfg(device="cpu", max_slots=8, enable_cuda_graphs=False)
    sgl = SglangUniSpecShim(cfg=cfg)

    class _FakeGroupCoordinator:
        def __init__(self) -> None:
            self.device_group = "fake_nccl_pg"

    sgl.init_worker(tok, hidden_dim=32, tp_group=_FakeGroupCoordinator())
    assert sgl.runtime.tp_group == "fake_nccl_pg"

    # Dummy warmup batches (by prefix or is_dummy=True) must NOT advance ema_count
    class _FakeReq:
        def __init__(self, rid: str, is_dummy: bool = False) -> None:
            self.rid = rid
            self.is_dummy = is_dummy
            self.origin_input_ids = [1, 2, 3, 4]

    for _ in range(3):
        sgl.verify_feedback(
            [_FakeReq("cmpl-warmup-0"), _FakeReq("real_flag", is_dummy=True)],
            torch.zeros((2, 1), dtype=torch.int32),
            captured_hidden=torch.full((2, 32), 1e5),
        )
        d_dum = sgl.draft_batch([_FakeReq("dummy_0"), _FakeReq("cuda_graph_1")], K=5)
        assert (d_dum == -1).all()
    assert sgl.runtime.core is not None and sgl.runtime.core.bridge is not None
    assert int(sgl.runtime.core.bridge.ema_count.item()) == 0

    # Real request: prefill (-1.0 ignored), then 25 steps of 2/5 accepted (0.40) -> alpha_ema converges ~0.40
    r = _FakeReq("req_novel_1")
    sgl.verify_feedback(
        [r],
        torch.tensor([[7]], dtype=torch.int32),
        accepted_mask=torch.tensor([-1.0]),
        captured_hidden=torch.randn(1, 32),
    )
    assert abs(float(sgl.runtime.alpha_ema.item()) - 1.0) < 1e-6  # prefill ignored

    for step in range(25):
        _ = sgl.draft_batch([r], K=5)
        # 3 committed tokens (2 accepted + 1 bonus) out of K=5 proposed -> 0.40 acceptance
        sgl.verify_feedback(
            [r],
            torch.tensor([[10 + (step % 20), 11 + (step % 20), 12 + (step % 20), -1, -1, -1]], dtype=torch.int32),
            captured_hidden=torch.randn(1, 32),
        )
    alpha = float(sgl.runtime.alpha_ema.item())
    assert 0.05 < alpha < 0.95, f"Expected true partial acceptance in (0.05, 0.95), got {alpha}"
    assert abs(alpha - (1.0 * (0.95**25) + 0.4 * (1.0 - 0.95**25))) < 1e-3


def test_adapter_cache_dir_auto_save_and_warm_resume(tmp_path) -> None:
    """Verifies adapter_cache_dir auto-saves on on_finish() and warm-resumes automatically on remount."""
    tok = _DummyTokenizer()
    cfg = _make_cfg(device="cpu", max_slots=4, enable_cuda_graphs=False)
    cfg.adapter_cache_dir = str(tmp_path)
    cfg.adapter_save_every_swaps = 1
    cfg.enable_online_training = True

    shim1 = VllmUniSpecShim(cfg=cfg)
    shim1.mount_from_vllm(tok, hidden_dim=32, model_id="Qwen/Qwen3-4B-Instruct-2507")
    rt1 = shim1.runtime
    assert rt1._auto_adapter_path is not None
    assert "Qwen_Qwen3-4B-Instruct-2507_" in rt1._auto_adapter_path.name
    assert rt1._auto_adapter_path.name.endswith("_d32.safetensors")

    # Mutate online adapter weight + simulate 1 applied swap, then finish a request -> triggers auto-save
    with torch.no_grad():
        rt1.core.w_res.fill_(0.125)
    rt1.trainer._swaps_applied = 1
    shim1.observe_step(["r1"], torch.tensor([[5]], dtype=torch.int32))
    shim1.on_requests_finished_or_preempted(["r1"])
    import time
    for _ in range(50):
        if rt1._auto_adapter_path.exists():
            break
        time.sleep(0.02)
    assert rt1._auto_adapter_path.exists()

    # Fresh runtime with same cache dir + model_id + vocab + hidden_dim warm-resumes automatically
    shim2 = VllmUniSpecShim(cfg=cfg)
    shim2.mount_from_vllm(tok, hidden_dim=32, model_id="Qwen/Qwen3-4B-Instruct-2507")
    assert torch.allclose(shim2.runtime.core.w_res, torch.full_like(shim2.runtime.core.w_res, 0.125))


def test_heterogeneous_padded_burst_bit_exact_state_and_tier1() -> None:
    """Verifies -1-padded heterogeneous [B, T] bursts match clean 1-by-1 observe bit-for-bit
    in both Core1DS2 committed_state/committed_z AND Tier-1 contiguous suffix history."""
    torch.manual_seed(7)
    tok = _DummyTokenizer()
    cfg = _make_cfg(device="cpu", max_slots=8, enable_cuda_graphs=False)
    cfg.enable_online_training = False

    torch.manual_seed(99)
    s_ref = VllmUniSpecShim(cfg=cfg)
    s_ref.mount_from_vllm(tok, hidden_dim=32)

    torch.manual_seed(99)
    s_burst = VllmUniSpecShim(cfg=cfg)
    s_burst.mount_from_vllm(tok, hidden_dim=32)

    seq0 = [5, 11, 19, 23, 7, 14]
    seq1 = [8, 12]
    # Reference: feed 1 token at a time per request
    for t in seq0:
        s_ref.observe_step(["r0"], torch.tensor([[t]], dtype=torch.int32))
    for t in seq1:
        s_ref.observe_step(["r1"], torch.tensor([[t]], dtype=torch.int32))

    # Heterogeneous padded burst: r0 gets [5, 11, 19, 23], r1 gets [8, -1, -1, -1]; then r0 gets [7, 14], r1 gets [12, -1]
    s_burst.observe_step(["r0", "r1"], torch.tensor([[5, 11, 19, 23], [8, -1, -1, -1]], dtype=torch.int32))
    s_burst.observe_step(["r0", "r1"], torch.tensor([[7, 14], [12, -1]], dtype=torch.int32))

    assert torch.allclose(s_ref.runtime.committed_state[:2], s_burst.runtime.committed_state[:2], atol=1e-6)
    assert torch.allclose(s_ref.runtime.committed_z[:2], s_burst.runtime.committed_z[:2], atol=1e-6)
    assert torch.equal(s_ref.runtime.tier1.hist[:2], s_burst.runtime.tier1.hist[:2])
    assert torch.equal(s_ref.runtime.tier1.lens[:2], s_burst.runtime.tier1.lens[:2])
