"""Unit & Adversarial Tests for Loopy-Style Bursts, Best-First Draft Trees, and Extended Engine Info.

Covers:
  1. Dynamic copy-lookup ramp (`LOOKUP_STEPS = (0, 16, 48, 112)`), post-neural suffix chaining,
     strong-match immediate jump, partial-reject stepdown, and hostile/degenerate inputs.
  2. Full N-node best-first draft tree (`budget=15`) via multi-step Byte-Trie Top-K beam search
     (including shared-prefix tokens like `" the"` / `" this"` / `" that"`), DAG topological order,
     exact transitive causal `tree_mask`, sibling deduplication, chain collapse, and invalid-slot masking.
  3. Multi-layer opaque hidden taps (`num_taps=4`), all-accepted hidden sequences (`[B, T, n_taps, D]`),
     tail-prefill hidden warmup into wider `OpaqueContextBridge` (`W_h=256`, non-pow2 rounding),
     and NaN/Inf resilience.
  4. Live frontier `top16` verifier entropy & top-2 margin extraction + `VerifyCostCalibrator`.
  5. End-to-end `HFUniSpecShim` with `StaticMultiLayerTapBuffer` (`multi_layer_taps=4`, `ctx_window=128`,
     `dynamic_burst=True`) verifying 100% T=0 greedy parity and >15-token single-pass copy bursts.
"""

from __future__ import annotations

from types import SimpleNamespace
import math
import torch
import torch.nn as nn

from unispec.engines.hf_shim import HFUniSpecShim
from unispec.engines.sglang_shim import SglangUniSpecShim
from unispec.engines.vllm_shim import VllmUniSpecShim
from unispec.runtime import (
    Core1DS2Config,
    LOOKUP_STEPS,
    ReplayConfig,
    RuntimeConfig,
    UniSpecRuntime,
    VerifyCostCalibrator,
    compute_frontier_entropy_and_margin,
)


def _shared_prefix_vocab() -> tuple[list[bytes], list[int]]:
    """Small vocab containing rich shared-prefix tokens (e.g. ' the', ' this', ' that', ' there')."""
    base = [
        b"<eos>",
        b" the",
        b" this",
        b" that",
        b" there",
        b" then",
        b" def",
        b" return",
        b" if",
        b" else",
        b" for",
        b" in",
        b" range",
        b"(",
        b")",
        b":",
        b"\n",
        b"    ",
        b"x",
        b"y",
        b"z",
        b" +",
        b" =",
        b" 0",
        b" 1",
        b" 2",
        b"a",
        b"b",
        b"c",
        b"d",
        b"e",
        b"f",
    ]
    # Pad up to 64 unique tokens
    for i in range(len(base), 64):
        base.append(f"tok_{i}".encode("utf-8"))
    return base, [0]


def _make_small_runtime(
    *,
    hidden_dim: int | None = 32,
    num_taps: int = 1,
    ctx_window: int | None = 32,
    history_window: int = 512,
    enable_dynamic_copy_ramp: bool = True,
) -> UniSpecRuntime:
    vocab, eos = _shared_prefix_vocab()
    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=64, n_layers=2, byte_head_dim=32, bridge_bottleneck=32, ema_warmup=2),
        replay=ReplayConfig(enable_gear2_w2_lora=False, async_enabled=False, min_samples_to_train=16),
        max_slots=8,
        history_window=history_window,
        num_taps=num_taps,
        ctx_window=ctx_window,
        enable_dynamic_copy_ramp=enable_dynamic_copy_ramp,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_online_training=True,
        dtype=torch.float32,
        device="cpu",
    )
    rt = UniSpecRuntime(cfg)
    rt.mount(vocab, eos, hidden_dim=hidden_dim)
    return rt


def test_lookup_continuation_longest_recent_and_adversarial() -> None:
    rt = _make_small_runtime(hidden_dim=None, history_window=256)
    assert rt.tier1 is not None
    s0 = torch.tensor([0], dtype=torch.long)

    # Hostile: empty history, 1-token history, max_cont=0
    cont, clen, mlen = rt.tier1.lookup_continuation_after(s0, None, min_match=3, max_cont=16)
    assert int(clen[0]) == 0 and int(mlen[0]) == 0 and bool((cont == -1).all())

    rt.tier1.append_tokens(s0, torch.tensor([[7]], dtype=torch.int32))
    cont, clen, mlen = rt.tier1.lookup_continuation_after(s0, torch.tensor([[-1, -1]], dtype=torch.int32), min_match=3, max_cont=16)
    assert int(clen[0]) == 0 and int(mlen[0]) == 0

    # Two occurrences of [10, 11, 12]: earlier -> [40, 41], later -> [20, 21, 22]
    seq = [1, 2, 10, 11, 12, 40, 41, 5, 10, 11, 12, 20, 21, 22, 6, 10, 11]
    rt.tier1.reset_slots(s0)
    rt.tier1.append_tokens(s0, torch.tensor([seq], dtype=torch.int32))
    # Tail [12] completes [10, 11, 12] via post-neural chaining!
    cont, clen, mlen = rt.tier1.lookup_continuation_after(
        s0, torch.tensor([[12]], dtype=torch.int32), min_match=3, max_cont=16
    )
    assert int(mlen[0]) == 3
    got = cont[0, : int(clen[0])].tolist()
    assert got[:3] == [20, 21, 22], f"Most recent tie-breaker failed: {got}"

    # Longer earlier match (length 5) strictly beats shorter recent match (length 3)
    seq2 = [10, 11, 12, 13, 14, 50, 51, 52, 12, 13, 14, 1, 2, 10, 11, 12, 13]
    rt.tier1.reset_slots(s0)
    rt.tier1.append_tokens(s0, torch.tensor([seq2], dtype=torch.int32))
    cont2, clen2, mlen2 = rt.tier1.lookup_continuation_after(
        s0, torch.tensor([[14]], dtype=torch.int32), min_match=3, max_cont=16
    )
    assert int(mlen2[0]) == 5
    assert cont2[0, :3].tolist() == [50, 51, 52]


def test_dynamic_copy_lookup_ramp_and_stepdown() -> None:
    rt = _make_small_runtime(hidden_dim=None, history_window=512)
    assert rt.slot_lookup_level is not None

    # Build a 140-token unique pattern followed by a 14-token repeated suffix (> strong_match=12)
    pattern = [1 + (i % 50) + (i // 50) for i in range(140)]
    prompt = pattern + pattern[:14]
    rt.warmup_prompt(0, torch.tensor(prompt, dtype=torch.int32))

    s0 = torch.tensor([0], dtype=torch.int32)
    drafts, k_eff, n_lkp = rt.propose_dynamic_burst(s0, k_neural=5, max_burst=128)
    # Strong suffix match (>=12) jumps straight to LOOKUP_STEPS[3] = 112 -> 5 + 112 = 117 tokens!
    assert int(n_lkp[0]) == LOOKUP_STEPS[3], f"Expected 112 lookup tokens on strong match, got {int(n_lkp[0])}"
    assert int(k_eff[0]) == 5 + LOOKUP_STEPS[3]
    assert drafts[0, : int(k_eff[0])].tolist() == pattern[14 : 14 + int(k_eff[0])]

    # Simulate full acceptance of the 117-token burst -> lookup_level stays at max (3)
    committed_full = torch.tensor([pattern[14 : 14 + int(k_eff[0]) + 1]], dtype=torch.int32)
    rt.observe(s0, committed_full)
    assert int(rt.slot_lookup_level[0]) == 3

    # Simulate neural block miss (accepted = 0 < n_block=5) -> level steps down (3 -> 2)
    _, _, _ = rt.propose_dynamic_burst(s0, k_neural=5, max_burst=128)
    rt.observe(s0, torch.tensor([[3]], dtype=torch.int32))
    assert int(rt.slot_lookup_level[0]) == 2

    # Heterogeneous batch with invalid slot -1 must not corrupt slot 0 or crash
    s_mix = torch.tensor([0, -1, 1], dtype=torch.int32)
    d_mix, k_mix, l_mix = rt.propose_dynamic_burst(s_mix, k_neural=5, max_burst=64)
    assert int(k_mix[1]) == 0 and int(l_mix[1]) == 0
    assert bool((d_mix[1] == -1).all())


def test_byte_trie_topk_shared_prefix_and_best_first_tree_invariants() -> None:
    rt = _make_small_runtime(hidden_dim=16, num_taps=1, ctx_window=32)
    assert rt.core is not None

    # Force byte head to strongly prefer leading space 0x20 so top-4 beams MUST split inside the trie!
    with torch.no_grad():
        rt.core.byte_head.bias.zero_()
        rt.core.byte_head.bias[ord(" ")] = 8.0
        rt.core.byte_head.bias[ord("t")] = 4.0
        rt.core.byte_head.bias[ord("h")] = 4.0

    z = torch.zeros((2, rt.cfg.core.d_u), dtype=torch.float32)
    toks, lps = rt.core.decode_batch_trie_topk_gpu(z, top_k=4)
    assert toks.shape == (2, 4) and lps.shape == (2, 4)
    # Must produce 4 distinct valid tokens (including shared-prefix ' the'/' this'/' that'/etc.)
    row0 = [int(x) for x in toks[0].tolist() if int(x) >= 0]
    assert len(row0) >= 3, f"Shared-prefix byte beam collapsed: {row0}"
    assert len(set(row0)) == len(row0), f"Duplicate tokens in top-k beam output: {row0}"
    assert all(lps[0, i] >= lps[0, i + 1] - 1e-5 for i in range(len(row0) - 1))

    # Full 15-node best-first draft tree with heterogeneous batch + invalid slot -1
    rt.warmup_prompt(0, torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32))
    rt.warmup_prompt(1, torch.tensor([6, 7, 8, 9, 10, 11], dtype=torch.int32))
    # Inject high verifier entropy on slot 0 to encourage branching
    assert rt.slot_last_entropy is not None
    rt.slot_last_entropy[0] = 3.0

    s_batch = torch.tensor([0, -1, 1], dtype=torch.int32)
    tokens, parents, mask, logps, is_chain = rt.propose_best_first_tree(
        s_batch, budget=15, beam_width=2, max_depth=6
    )
    assert tokens.shape == (3, 15)
    assert parents.shape == (3, 15)
    assert mask.shape == (3, 15, 15)
    assert logps.shape == (3, 15)
    assert is_chain.shape == (3,)

    # Invalid slot 1 (id=-1) must be fully masked out
    assert bool((tokens[1] == -1).all())
    assert bool((~mask[1]).all())
    assert not bool(is_chain[1])

    # Verify exact DAG + transitive causal mask + no duplicate children per parent on valid slots
    for b in (0, 2):
        children_by_parent: dict[int, set[int]] = {}
        for m in range(15):
            tok_m = int(tokens[b, m])
            par_m = int(parents[b, m])
            if tok_m < 0:
                assert not bool(mask[b, m].any())
                continue
            assert -1 <= par_m < m, f"Topological order violated at b={b}, m={m}, par={par_m}"
            seen = children_by_parent.setdefault(par_m, set())
            assert tok_m not in seen, f"Duplicate sibling token {tok_m} under parent {par_m}"
            seen.add(tok_m)
            # Reconstruct exact ancestor set
            expected_anc = {m}
            cur = par_m
            while cur >= 0:
                expected_anc.add(cur)
                cur = int(parents[b, cur])
            actual_anc = {j for j in range(15) if bool(mask[b, m, j])}
            assert actual_anc == expected_anc, f"Mask mismatch at b={b}, m={m}: {actual_anc} != {expected_anc}"


def test_multilayer_taps_all_accepted_ctx_ring_and_nan_safety() -> None:
    # Non-power-of-2 ctx_window=100 must cleanly round up to 128 so bitmask ring indexing never breaks!
    rt = _make_small_runtime(hidden_dim=16, num_taps=4, ctx_window=100)
    assert rt.core is not None and rt.core.bridge is not None and rt.core.ctx_bridge is not None
    assert rt.core.bridge.target_dim == 64  # 4 taps * 16
    assert rt.core.ctx_bridge.window == 128
    assert rt.slot_ctx_ring is not None and rt.slot_ctx_len is not None and rt.slot_last_h is not None

    # Prefill hidden warmup (10 tokens x 4 taps x 16) must seed ctx_ring without bumping bridge.ema_count
    p_toks = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.int32)
    p_h = torch.randn((10, 4, 16), dtype=torch.float32)
    rt.warmup_prompt(0, p_toks, prompt_hidden=p_h)
    assert int(rt.slot_ctx_len[0]) == 10
    assert int(rt.core.bridge.ema_count.item()) == 0

    # Observe a ragged multi-token burst: slot 0 has 3 valid tokens + 1 padded -1; slot 1 has 1 valid + 3 padded -1
    toks = torch.tensor([[11, 12, 13, -1], [14, -1, -1, -1]], dtype=torch.int32)
    h_burst = torch.zeros((2, 4, 4, 16), dtype=torch.float32)
    h_burst[0, 2] = 3.5   # Last VALID position for slot 0
    h_burst[0, 3] = 999.0  # Padded -1 position MUST be ignored!
    h_burst[1, 0] = -2.0  # Last VALID position for slot 1
    h_burst[1, 1:] = float("nan")  # Hostile NaN in padded positions MUST NOT poison slot 1!
    s_ids = torch.tensor([0, 1], dtype=torch.int32)
    rt.observe(s_ids, toks, hidden=h_burst)

    assert int(rt.slot_ctx_len[0]) == 13, f"Expected 10+3=13 ctx vectors for slot 0, got {int(rt.slot_ctx_len[0])}"
    assert int(rt.slot_ctx_len[1]) == 1, f"Expected 1 ctx vector for slot 1, got {int(rt.slot_ctx_len[1])}"
    assert torch.allclose(rt.slot_last_h[0], torch.full((64,), 3.5))
    assert torch.allclose(rt.slot_last_h[1], torch.full((64,), -2.0))
    assert torch.isfinite(rt.slot_ctx_ring[1]).all()

    # Hostile NaN/Inf in active hidden states must stay finite after observe + propose
    h_bad = torch.full((2, 4, 16), float("nan"), dtype=torch.float32)
    h_bad[0, 0, 0] = float("inf")
    h_bad[1, 0, 0] = float("-inf")
    rt.observe(s_ids, torch.tensor([[15], [16]], dtype=torch.int32), hidden=h_bad)
    out = rt.propose(s_ids, K=5)
    assert out.shape == (2, 5)
    assert torch.isfinite(rt.core.bridge.ema_mu).all()
    assert torch.isfinite(rt.core.bridge.ema_var).all()


def test_frontier_entropy_margin_and_verify_cost_calibrator() -> None:
    # Row 0: peaked (H ~ 0, high margin); Row 1: uniform over 16 (H ~ ln(16), margin ~ 0); Row 2: hostile NaN/-inf
    lp = torch.zeros((3, 16), dtype=torch.float32)
    lp[0] = -20.0
    lp[0, 0] = 0.0
    lp[1] = -math.log(16.0)
    lp[2] = float("nan")
    lp[2, 0] = float("-inf")
    ent, margin = compute_frontier_entropy_and_margin(lp)
    assert float(ent[0]) < 1e-3 and float(margin[0]) > 15.0
    assert abs(float(ent[1]) - math.log(16.0)) < 1e-3 and float(margin[1]) < 1e-4
    assert float(ent[2]) == -1.0 and float(margin[2]) == -1.0

    # Calibrator selects higher K when verify cost is flat, lower K when verify cost is steep or entropy is high
    cal_flat = VerifyCostCalibrator(max_t=8, base_ms=5.0, per_tok_slope=0.01)
    cal_steep = VerifyCostCalibrator(max_t=8, base_ms=1.0, per_tok_slope=0.80)
    confs = [0.85, 0.80, 0.75, 0.70, 0.65]
    k_flat = cal_flat.select_optimal_k(confs, max_k=5, draft_cost_ms=0.3, frontier_entropy=0.2)
    k_steep = cal_steep.select_optimal_k(confs, max_k=5, draft_cost_ms=0.3, frontier_entropy=2.5)
    assert k_flat > k_steep, f"Expected flat verify cost ({k_flat}) > steep/high-entropy ({k_steep})"


class _ToyMultiLayerCopyLM(nn.Module):
    """Deterministic multi-layer CausalLM with KV cache + crop that echoes a long prompt span.

    Tests `HFUniSpecShim` with `StaticMultiLayerTapBuffer` (`multi_layer_taps=4`), all-accepted
    hidden ingestion, `top16` tapping, and `dynamic_burst=True` >15-token single-pass verification.
    """

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, n_layers: int = 4, echo_seq: list[int] | None = None) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, vocab_size=vocab_size)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.echo_seq = echo_seq or []
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(n_layers)]),
            norm=nn.LayerNorm(hidden_size),
        )
        # Register submodules properly so PyTorch hooks & `.parameters()` see them
        self._layers_ref = self.model.layers
        self._norm_ref = self.model.norm
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.forward_calls = 0

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True, **_kw):
        self.forward_calls += 1
        B, T = input_ids.shape
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = torch.tanh(layer(x))
        x = self.model.norm(x)
        _ = self.lm_head(x)

        class _SimpleCache:
            def __init__(self, tokens: list[int]) -> None:
                self.tokens = tokens

            def get_seq_length(self) -> int:
                return len(self.tokens)

            def crop(self, n: int) -> None:
                if n < 0:
                    self.tokens = self.tokens[: max(0, len(self.tokens) + n)]
                else:
                    self.tokens = self.tokens[:n]

        prev_toks = list(past_key_values.tokens) if past_key_values is not None else []
        logits = torch.full((B, T, self.vocab_size), -10.0, device=input_ids.device, dtype=torch.float32)
        for t in range(T):
            cur_pos = len(prev_toks) + t
            # Emit echo_seq deterministically by absolute position past prompt start
            step_idx = cur_pos - len(self.echo_seq)
            if 0 <= step_idx < len(self.echo_seq):
                tgt = self.echo_seq[step_idx]
            else:
                tgt = self.echo_seq[cur_pos % len(self.echo_seq)]
            logits[0, t, tgt] = 10.0
        new_cache = _SimpleCache(prev_toks + input_ids[0].tolist())
        return SimpleNamespace(logits=logits, past_key_values=new_cache)


def test_hf_shim_end_to_end_multilayer_taps_and_dynamic_burst_parity() -> None:
    vocab, eos = _shared_prefix_vocab()

    class _ToyTok:
        eos_token_id = 0
        all_special_ids = [0]

        def __len__(self) -> int:
            return len(vocab)

        def get_vocab(self) -> dict[str, int]:
            return {f"t{i}": i for i in range(len(vocab))}

        def decode(self, ids: list[int], **_kw) -> str:
            return b"".join(vocab[i] for i in ids).decode("latin1")

    # Prompt contains 80-token code block followed by its first 14 tokens (triggering strong copy burst)
    code_block = [1 + ((i * 7 + 3) % 55) for i in range(80)]
    prompt_ids = torch.tensor([code_block + code_block[:14]], dtype=torch.long)
    echo_seq = code_block[14:] + [0]  # Ends cleanly at EOS=0 after echoing 66 tokens

    # 1. Ground-truth vanilla greedy AR rollout
    model_ar = _ToyMultiLayerCopyLM(vocab_size=len(vocab), hidden_size=16, n_layers=4, echo_seq=code_block + echo_seq)
    # Build exact expected sequence via plain 1-token AR
    out_ar = model_ar(prompt_ids, use_cache=True)
    kv = out_ar.past_key_values
    gen_ar = [int(out_ar.logits[0, -1].argmax().item())]
    while len(gen_ar) < 60 and gen_ar[-1] != 0:
        step = model_ar(torch.tensor([[gen_ar[-1]]], dtype=torch.long), past_key_values=kv, use_cache=True)
        kv = step.past_key_values
        gen_ar.append(int(step.logits[0, -1].argmax().item()))

    # 2. HFUniSpecShim with multi_layer_taps=4, ctx_window=128, dynamic_burst=True
    model_sp = _ToyMultiLayerCopyLM(vocab_size=len(vocab), hidden_size=16, n_layers=4, echo_seq=code_block + echo_seq)
    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=64, n_layers=2, byte_head_dim=32, bridge_bottleneck=32, ema_warmup=2),
        replay=ReplayConfig(enable_gear2_w2_lora=False, async_enabled=False, min_samples_to_train=16),
        max_slots=8,
        history_window=512,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        dtype=torch.float32,
        device="cpu",
    )
    shim = HFUniSpecShim(cfg=cfg)
    shim.attach(model_sp, _ToyTok(), capture_hidden=True, multi_layer_taps=4, ctx_window=128)
    assert shim.runtime.core is not None and shim.runtime.core.bridge is not None
    assert shim.runtime.core.bridge.num_taps == 4
    assert shim.runtime.core.bridge.target_dim == 64

    seq_sp = shim.generate_speculative(
        model_sp,
        prompt_ids,
        max_new_tokens=60,
        K=5,
        temperature=0.0,
        dynamic_burst=True,
        max_burst=128,
        tap_top16=True,
    )
    gen_sp = seq_sp[0, prompt_ids.shape[1] :].tolist()

    # Exact bit-for-bit greedy parity AND massive verify-pass compression (>15 tokens per pass!)
    assert gen_sp == gen_ar, f"Greedy parity mismatch: {gen_sp[:15]} != {gen_ar[:15]}"
    decode_passes = model_sp.forward_calls - 1  # subtract 1 prefill pass
    assert decode_passes <= 4, f"Expected <=4 decode passes for 60 echoed tokens via dynamic burst, got {decode_passes}"
    shim.detach()


def test_vllm_and_sglang_shims_new_methods() -> None:
    vocab, _ = _shared_prefix_vocab()

    class _ToyTok:
        eos_token_id = 0
        all_special_ids = [0]

        def __len__(self) -> int:
            return len(vocab)

        def decode(self, ids: list[int], **_kw) -> str:
            return b"".join(vocab[i] for i in ids).decode("latin1")

    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=64, n_layers=2, byte_head_dim=32, bridge_bottleneck=32, ema_warmup=2),
        replay=ReplayConfig(enable_gear2_w2_lora=False, async_enabled=False),
        max_slots=8,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        dtype=torch.float32,
        device="cpu",
    )

    v_shim = VllmUniSpecShim(cfg=cfg)
    v_shim.mount_from_vllm(_ToyTok(), hidden_dim=16, num_taps=4, ctx_window=64)
    v_shim.observe_step(["r0"], torch.tensor([[1, 2]], dtype=torch.int32), frontier_hidden_states=torch.randn((1, 2, 4, 16)))
    d_b, k_b, _ = v_shim.propose_dynamic_burst_step(["r0"], k_neural=5, max_burst=32)
    assert d_b.shape == (1, 32) and int(k_b[0]) >= 5

    s_shim = SglangUniSpecShim(cfg=cfg)
    s_shim.init_worker(_ToyTok(), hidden_dim=16, num_taps=4, ctx_window=64)
    req = SimpleNamespace(rid="s0", origin_input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32))
    s_shim.verify_feedback([req], torch.tensor([[5]], dtype=torch.int32), captured_hidden=torch.randn((1, 4, 16)))
    t_tok, t_par, t_mask, _, _ = s_shim.draft_best_first_tree_batch([req], budget=15, beam_width=2, max_depth=6)
    assert t_tok.shape == (1, 15) and t_par.shape == (1, 15) and t_mask.shape == (1, 15, 15)


def test_cuda_zero_sync_new_hot_paths_and_ragged_tail() -> None:
    """Adversarial CUDA zero-sync check (`sync_debug_mode='error'`) across all new paths."""
    if not torch.cuda.is_available():
        return
    vocab, eos = _shared_prefix_vocab()
    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=64, n_layers=2, byte_head_dim=32, bridge_bottleneck=32, ema_warmup=2),
        replay=ReplayConfig(enable_gear2_w2_lora=False, async_enabled=False, min_samples_to_train=16),
        max_slots=8,
        history_window=256,
        num_taps=4,
        ctx_window=128,
        enable_dynamic_copy_ramp=True,
        enable_cuda_graphs=True,
        enable_lazy_neural_flush=False,
        use_native_cuda_batch=False,
        enable_online_training=True,
        dtype=torch.bfloat16,
        device="cuda",
    )
    rt = UniSpecRuntime(cfg)
    rt.mount(vocab, eos, hidden_dim=16)

    # Warmup outside strict sync mode
    pat = [1 + (i % 40) for i in range(60)]
    rt.warmup_prompt(0, torch.tensor(pat + pat[:14], dtype=torch.int32, device="cuda"))
    rt.warmup_prompt(1, torch.tensor([2, 3, 4, 5, 6], dtype=torch.int32, device="cuda"))

    s_ids = torch.tensor([0, -1, 1], dtype=torch.int32, device="cuda")
    toks = torch.tensor([[7, 8, -1], [9, -1, -1], [10, 11, 12]], dtype=torch.int32, device="cuda")
    h_multi = torch.randn((3, 3, 4, 16), dtype=torch.float32, device="cuda")
    tk_ids = torch.arange(16, dtype=torch.int32, device="cuda").view(1, 1, 16).expand(3, 3, 16).contiguous()
    tk_lp = torch.linspace(-0.1, -5.0, 16, device="cuda").view(1, 1, 16).expand(3, 3, 16).contiguous()

    # One warmup call so CUDA allocator/kernels initialize before strict sync_debug_mode="error"
    rt.observe(s_ids, toks, hidden=h_multi, target_topk_ids=tk_ids, target_topk_logprobs=tk_lp)
    _ = rt.propose_dynamic_burst(s_ids, k_neural=5, max_burst=64)
    _ = rt.propose_best_first_tree(s_ids, budget=15, beam_width=2, max_depth=6)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        rt.observe(s_ids, toks, hidden=h_multi, target_topk_ids=tk_ids, target_topk_logprobs=tk_lp)
        d_b, k_b, n_l = rt.propose_dynamic_burst(s_ids, k_neural=5, max_burst=64)
        t_tok, t_par, t_mask, t_lp, is_ch = rt.propose_best_first_tree(s_ids, budget=15, beam_width=2, max_depth=6)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    torch.cuda.synchronize()
    assert d_b.shape == (3, 64) and int(k_b[1]) == 0 and int(n_l[1]) == 0
    assert t_tok.shape == (3, 15) and bool((t_tok[1] == -1).all()) and not bool(is_ch[1])


def test_fp16_online_training_zero_watchdog_resets_cuda() -> None:
    """Regression test for T4/FP16 AdamW eps underflow: FP32 shadow master weights -> 0 NaN resets."""
    if not torch.cuda.is_available():
        return
    vocab, eos = _shared_prefix_vocab()
    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=64, n_layers=2, byte_head_dim=32, bridge_bottleneck=32, ema_warmup=2),
        replay=ReplayConfig(enable_gear2_w2_lora=False, async_enabled=False, min_samples_to_train=8, train_steps_per_job=8),
        max_slots=8,
        history_window=256,
        num_taps=4,
        ctx_window=64,
        enable_cuda_graphs=False,
        enable_lazy_neural_flush=False,
        use_native_cuda_batch=False,
        enable_online_training=True,
        dtype=torch.float16,
        device="cuda",
    )
    rt = UniSpecRuntime(cfg)
    rt.mount(vocab, eos, hidden_dim=16)
    assert rt.trainer is not None and rt.core is not None
    assert rt.trainer._shadow_dtype == torch.float32
    s0 = torch.tensor([0], dtype=torch.int32, device="cuda")
    for step in range(20):
        toks = torch.tensor([[1 + (step % 30), 1 + ((step + 1) % 30)]], dtype=torch.int32, device="cuda")
        h = torch.randn((1, 2, 4, 16), dtype=torch.float16, device="cuda")
        rt.observe(s0, toks, hidden=h)
    rt.trainer.maybe_trigger_train(force_sync=True)
    rt.trainer.wait_idle()
    m = rt.get_metrics()
    assert m["watchdog_resets"] == 0, f"FP16 AdamW produced NaN watchdog resets: {m}"
    assert m["swaps_applied"] >= 1
    assert torch.isfinite(rt.core.w_res).all()


