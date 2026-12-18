"""Adversarial unit tests for 8-gram K<=15 Tier-1 + Lazy Neural Flush across Python engines
(UniSpecRuntime, VllmUniSpecShim, SglangUniSpecShim, HFUniSpecShim).
"""
from __future__ import annotations

import torch

from unispec.engines.hf_shim import HFUniSpecShim
from unispec.engines.sglang_shim import SglangUniSpecShim
from unispec.engines.vllm_shim import VllmUniSpecShim
from unispec.runtime import RuntimeConfig, UniSpecRuntime
from unispec.runtime.core_1d_s2 import Core1DS2Config
from unispec.runtime.runtime import _GpuTier1SuffixRing


def _tiny_vocab(n: int = 256) -> tuple[list[bytes], list[int]]:
    return [f"t{i}".encode("utf-8") for i in range(n)], [0]


def _make_cpu_runtime(**overrides) -> UniSpecRuntime:
    core_cfg = Core1DS2Config(n_layers=2, d_u=64, byte_head_dim=32, max_walk_steps=8)
    kw = dict(
        core=core_cfg,
        max_slots=8,
        history_window=256,
        enable_tier1=True,
        tier1_max_ngram=8,
        enable_lazy_neural_flush=True,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_online_training=False,
        dtype=torch.float32,
        device="cpu",
    )
    kw.update(overrides)
    cfg = RuntimeConfig(**kw)
    rt = UniSpecRuntime(cfg)
    vb, eos = _tiny_vocab(256)
    rt.mount(vb, eos, hidden_dim=None)
    return rt


def test_tier1_8gram_disambiguates_4gram_collision_and_caps_by_mlen():
    ring = _GpuTier1SuffixRing(max_slots=4, window=256, device=torch.device("cpu"))
    s0 = torch.tensor([0], dtype=torch.long)

    # Occurrence A (older, 8-gram prefix [1,2,3,4,10,11,12,13] -> [20..34])
    occ_a = [1, 2, 3, 4, 10, 11, 12, 13] + list(range(20, 36))
    # Occurrence B (newer, 4-gram collision [5,6,7,8,10,11,12,13] -> [40..54])
    occ_b = [5, 6, 7, 8, 10, 11, 12, 13] + list(range(40, 56))
    # Query tail matches Occurrence A's full 8-gram!
    tail_a = [1, 2, 3, 4, 10, 11, 12, 13]
    seq = torch.tensor([occ_a + occ_b + tail_a], dtype=torch.int32)
    ring.append_tokens(s0, seq)

    drafts, mask, mlen = ring.propose_batch_with_mlen(s0, K=15, max_ngram=8)
    assert int(mlen[0].item()) == 8
    assert bool(mask[0].all().item())
    assert drafts[0].tolist() == list(range(20, 35))

    # Now test mlen == 3 cap (<= 9) and mlen == 2 cap (<= 2)
    s1 = torch.tensor([1], dtype=torch.long)
    seq3 = torch.tensor([[60, 61, 62] + list(range(70, 86)) + [99, 60, 61, 62]], dtype=torch.int32)
    ring.append_tokens(s1, seq3)
    d3, m3, ml3 = ring.propose_batch_with_mlen(s1, K=15, max_ngram=8)
    assert int(ml3[0].item()) == 3
    assert int(m3[0].sum().item()) == 9
    assert d3[0, :9].tolist() == list(range(70, 79))
    assert (d3[0, 9:] == -1).all()

    s2 = torch.tensor([2], dtype=torch.long)
    seq2 = torch.tensor([[100, 101] + list(range(110, 126)) + [99, 100, 101]], dtype=torch.int32)
    ring.append_tokens(s2, seq2)
    d2, m2, ml2 = ring.propose_batch_with_mlen(s2, K=15, max_ngram=8)
    assert int(ml2[0].item()) == 2
    assert int(m2[0].sum().item()) == 2
    assert d2[0, :2].tolist() == [110, 111]
    assert (d2[0, 2:] == -1).all()


def test_lazy_neural_flush_skips_gru_on_tier1_and_catches_up_on_miss():
    rt = _make_cpu_runtime()
    assert rt.core is not None and rt.pending_neural_len is not None

    advance_calls = 0
    rollout_calls = 0
    orig_adv = rt.core.advance_state_tokens
    orig_roll = rt.core.rollout_k_steps_gpu

    def spy_adv(*a, **kw):
        nonlocal advance_calls
        advance_calls += 1
        return orig_adv(*a, **kw)

    def spy_roll(*a, **kw):
        nonlocal rollout_calls
        rollout_calls += 1
        return orig_roll(*a, **kw)

    rt.core.advance_state_tokens = spy_adv  # type: ignore[method-assign]
    rt.core.rollout_k_steps_gpu = spy_roll  # type: ignore[method-assign]

    # Warm slot 0 with a 4-gram followed by 20 known tokens
    prompt = torch.tensor([10, 11, 12, 13] + list(range(20, 40)) + [90, 10, 11, 12], dtype=torch.int32)
    rt.warmup_prompt(0, prompt)
    adv_after_warmup = advance_calls

    # Observe token 13 -> now tail is [10, 11, 12, 13] with 20 tokens ready in Tier-1!
    s0 = torch.tensor([0], dtype=torch.int32)
    rt.observe(s0, torch.tensor([[13]], dtype=torch.int32))
    assert advance_calls == adv_after_warmup, "observe() should defer neural GRU on full Tier-1 hit"
    assert int(rt.pending_neural_len[0].item()) == 1

    # Propose K=15 -> should take Tier-1 fast-exit with 0 neural rollout calls!
    drafts = rt.propose(s0, K=15)
    assert rollout_calls == 0, "propose(K=15) should skip neural rollout on full Tier-1 hit"
    assert drafts[0].tolist() == list(range(20, 35))

    # Now observe a novel token [200] that misses Tier-1 -> should flush pending tokens & run neural!
    rt.observe(s0, torch.tensor([[200]], dtype=torch.int32))
    assert int(rt.pending_neural_len[0].item()) == 0
    assert advance_calls > adv_after_warmup

    # Propose K=15 on a Tier-1 miss -> hybrid stitch runs neural K=5 and pads 5..15 with -1
    drafts_miss = rt.propose(s0, K=15)
    assert rollout_calls == 1
    assert drafts_miss.shape == (1, 15)
    assert (drafts_miss[0, :5] >= 0).all()
    assert (drafts_miss[0, 5:] == -1).all()


def test_adversarial_overflow_tenant_isolation_and_tiny_window():
    rt = _make_cpu_runtime(history_window=16)
    assert rt.pending_neural_len is not None

    # Tiny window with K=15 must not crash
    s_mix = torch.tensor([0, -1], dtype=torch.int32)
    rt.observe(s_mix, torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.int32))
    out = rt.propose(s_mix, K=15)
    assert out.shape == (2, 15)
    assert (out[1] == -1).all()

    # Phantom vocab IDs (>= 256) masked safely
    rt.observe(torch.tensor([0], dtype=torch.int32), torch.tensor([[999999]], dtype=torch.int32))

    # Tenant isolation: on_finish clears pending_neural_toks & pending_neural_len
    rt.pending_neural_len[0] = 7
    rt.on_finish(torch.tensor([0], dtype=torch.int32))
    assert int(rt.pending_neural_len[0].item()) == 0
    assert (rt.pending_neural_toks[0] == -1).all()  # type: ignore[index]


def test_vllm_sglang_hf_shims_inherit_k15_tier1_fast_exit():
    class _DummyTok:
        vocab_size = 256
        eos_token_id = 0

        def get_vocab(self):
            return {f"t{i}": i for i in range(256)}

        def convert_tokens_to_string(self, toks):
            return "".join(toks)

    tok = _DummyTok()
    prompt_list = [10, 11, 12, 13] + list(range(20, 40)) + [90, 10, 11, 12]
    prompt_t = torch.tensor(prompt_list, dtype=torch.int32)

    # 1) vLLM shim
    v_shim = VllmUniSpecShim(runtime=_make_cpu_runtime())
    v_shim.observe_step(["r1"], torch.tensor([[13]], dtype=torch.int32), prompt_tokens_by_req={"r1": prompt_t})
    vd = v_shim.propose_step(["r1"], K=15)
    assert vd[0].tolist() == list(range(20, 35))

    # 2) SGLang shim
    class _Req:
        rid = "sg1"
        origin_input_ids = prompt_list

    s_shim = SglangUniSpecShim(runtime=_make_cpu_runtime())
    s_shim.verify_feedback([_Req()], torch.tensor([[13]], dtype=torch.int32))
    sd = s_shim.draft_batch([_Req()], K=15)
    assert sd[0].tolist() == list(range(20, 35))

    # 3) HF shim
    h_shim = HFUniSpecShim(runtime=_make_cpu_runtime())
    h_shim.step_observe(["hf1"], torch.tensor([[13]], dtype=torch.int32), prompt_ids_by_req={"hf1": prompt_t})
    hd = h_shim.step_propose(["hf1"], K=15)
    assert hd[0].tolist() == list(range(20, 35))


def test_hf_shim_truncates_mid_burst_eos_with_zero_leaks():
    """Adversarial test: when EOS lands inside an accepted draft burst before bonus, 0 post-EOS tokens leak."""
    class _Out:
        def __init__(self, logits):
            self.logits = logits
            self.past_key_values = None

    class _MockModel:
        def __init__(self):
            self.calls = 0

        def forward(self, input_ids, past_key_values=None, use_cache=True):
            self.calls += 1
            B, T = input_ids.shape
            logits = torch.full((B, T, 256), -10.0)
            if self.calls == 1:
                # Prefill -> emit token 13 (triggers Tier-1 burst [20, 0 (EOS), 22, 23, 24])
                logits[:, -1, 13] = 10.0
            else:
                # Verify step: accept 20, accept 0 (EOS), and emit bonus 99 after EOS
                seq = [20, 0, 22, 99, 99, 99]
                for i in range(T):
                    logits[:, i, seq[min(i, len(seq) - 1)]] = 10.0
            return _Out(logits)

        __call__ = forward

    h_shim = HFUniSpecShim(runtime=_make_cpu_runtime())
    h_shim._eos_set = {0}
    prompt = torch.tensor([[10, 11, 12, 13, 20, 0, 22, 23, 24, 90, 10, 11, 12]], dtype=torch.long)
    out = h_shim.generate_speculative(_MockModel(), prompt, max_new_tokens=32, K=5, temperature=0.0)
    gen = out[0, prompt.shape[1] :].tolist()
    assert gen == [13, 20, 0], f"Expected exact truncation at mid-burst EOS, got {gen}"
