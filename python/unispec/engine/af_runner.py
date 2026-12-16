"""Live speculative decoding runner for the Anchor-Frame Universal Header (`AF-Header`).

Runs on ANY target model (`Qwen3-4B`, `Qwen3.5-4B` hybrid GDN, `Qwen2.5`, etc.) using:
  - Only the final post-norm hidden state `h_final` (zero unaligned mid-layer taps!)
  - The zero-training analytical `MountedAnchorBridge` (`Pi_in, Pi_emb, QuantizedWUp`)
  - The fixed 8-anchor `AnchorHistoryRing` (`O(1)` shift, zero draft KV growth)
  - Full dual-path rollback (`DynamicCache.crop` + `Qwen3.5` `conv_states` & `recurrent_states`)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, Sequence

import torch
import torch.nn.functional as F

from unispec.engine.live_runner import (
    LoadedRealTarget,
    _crop_cache,
    _prepare_hybrid_recording,
)
from unispec.hooks.vllm_bridge import verify_and_sample_lossless
from unispec.models.af_header import AFHeader
from unispec.models.anchor_frame import MountedAnchorBridge
from unispec.proposer.profiler import HardwareCostTable, StartupHardwareProfiler


def _get_raw_embed_weight(loaded: LoadedRealTarget) -> torch.Tensor:
    """Return raw `embed_tokens.weight` tensor directly, bypassing scaled-embedding
    `.forward()` wrappers (e.g., `Gemma3TextScaledWordEmbedding`'s `sqrt(d)` multiplier)."""
    mod = loaded.contract.embed_tokens
    if mod is None or not hasattr(mod, "weight"):
        raise RuntimeError("Target contract does not expose raw embed_tokens.weight")
    return mod.weight.detach()


@torch.inference_mode()
def profile_live_af_target(
    loaded: LoadedRealTarget,
    header: AFHeader | None = None,
    bridge: MountedAnchorBridge | None = None,
    *,
    prompt_ids: Sequence[int],
    num_spec_steps: int = 4,
    warmup_iters: int = 2,
    measure_iters: int = 5,
) -> HardwareCostTable:
    """Measure live target `(t_AR, t_draft, t_verify(1..K))` via `StartupHardwareProfiler`
    on the exact execution backend (including HF hybrid GDN recording overhead when active)."""
    device = next(loaded.model.parameters()).device
    is_hybrid = loaded.metadata.is_hybrid_ssm
    inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)

    # Measure pure draft latency if header + bridge provided
    draft_ms = 0.0
    if header is not None and bridge is not None:
        ring_h = torch.randn(1, header.cfg.history_ring_len, 512, device=device, dtype=header.step_fuse.weight.dtype)
        ring_e = torch.randn(1, header.cfg.history_ring_len, 512, device=device, dtype=header.step_fuse.weight.dtype)
        ring_b = torch.ones(1, header.cfg.history_ring_len, device=device, dtype=torch.long)
        bonus_e = torch.randn(1, 512, device=device, dtype=header.step_fuse.weight.dtype)
        bonus_id = torch.tensor([int(prompt_ids[-1])], device=device, dtype=torch.long)
        for _ in range(3):
            _ = header(
                bridge, ring_h=ring_h, ring_e=ring_e, ring_blen=ring_b,
                bonus_e=bonus_e, bonus_token_ids=bonus_id, num_steps=num_spec_steps,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        td0 = time.perf_counter()
        for _ in range(10):
            _ = header(
                bridge, ring_h=ring_h, ring_e=ring_e, ring_blen=ring_b,
                bonus_e=bonus_e, bonus_token_ids=bonus_id, num_steps=num_spec_steps,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        draft_ms = ((time.perf_counter() - td0) / 10.0) * 1000.0

    # Prefill once to hold realistic live KV + hybrid SSM state
    prefill_out = loaded.model(input_ids=inp, use_cache=True)
    past_kv = prefill_out.past_key_values
    base_len = len(prompt_ids)
    dummy_tok = int(prefill_out.logits[0, -1, :].argmax(dim=-1).item())

    def _verify_k(k: int) -> None:
        nonlocal past_kv
        seq = torch.full((1, 1 + k), dummy_tok, dtype=torch.long, device=device)
        if is_hybrid and k > 0:
            _prepare_hybrid_recording(past_kv, num_verify_tokens=1 + k)
        out_k = loaded.model(input_ids=seq, past_key_values=past_kv, use_cache=True)
        past_kv = out_k.past_key_values
        # Rewind back to base_len so every K measurement sees identical context length!
        _crop_cache(past_kv, base_len, num_rejected=k + 1 if is_hybrid else None, is_hybrid=is_hybrid)
        if is_hybrid:
            # Hybrid cache crop(-k-1) only works if recording was active for k+1; refresh cleanly if k==0
            if k == 0 and hasattr(past_kv, "crop"):
                past_kv.crop(base_len)

    # For hybrid models, re-prefill cleanly before each K measurement so recurrent_states never drift
    if is_hybrid:
        def _verify_k_hybrid(k: int) -> None:
            seq = torch.full((1, 1 + k), dummy_tok, dtype=torch.long, device=device)
            if k > 0:
                _prepare_hybrid_recording(past_kv, num_verify_tokens=1 + k)
            out_k = loaded.model(input_ids=seq, past_key_values=past_kv, use_cache=True)
            if k > 0:
                _crop_cache(out_k.past_key_values, base_len + 1, num_rejected=k, is_hybrid=True)
        step_fn = _verify_k_hybrid
    else:
        step_fn = _verify_k

    sweep_ks = tuple(range(1, num_spec_steps + 1))
    profiler = StartupHardwareProfiler(
        sweep_ks=sweep_ks,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
    )
    return profiler.profile(
        model_id=loaded.model_id,
        quant_format=loaded.quant_format,
        batch_size=1,
        verify_step_fn=step_fn,
        draft_step_ms=draft_ms,
        use_cache=False,
    )


@dataclass
class AFGenerationStats:
    generated_tokens: list[int]
    num_generated: int
    num_target_steps: int
    total_drafted: int
    total_accepted_drafts: int
    mean_tau: float
    accept_rate: float
    elapsed_seconds: float
    tok_per_sec: float
    mean_draft_ms: float
    peak_vram_bytes: int
    slot_drafted: list[int] = field(default_factory=list)
    slot_accepted: list[int] = field(default_factory=list)
    slot_accept_rates: list[float] = field(default_factory=list)


@torch.inference_mode()
def _capture_final_norm_only(
    loaded: LoadedRealTarget,
    fn,
    *args,
    **kwargs,
) -> tuple[object, torch.Tensor]:
    """Capture ONLY the target's post-final-norm hidden state `[B, L, d_T]` (drops all
    unaligned mid-layer taps so zero-shot transfer works across arbitrary architectures)."""
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach())

    norm_mod = loaded.contract.final_norm
    assert norm_mod is not None, "Target model must expose final_norm for AF-Header"
    handle = norm_mod.register_forward_hook(_hook)
    try:
        out = fn(*args, **kwargs)
    finally:
        handle.remove()
    return out, captured[-1]


@torch.inference_mode()
def generate_af_speculative(
    loaded: LoadedRealTarget,
    header: AFHeader,
    bridge: MountedAnchorBridge,
    prompt_ids: Sequence[int],
    *,
    num_spec_steps: int = 4,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
    stop_on_eos: bool = True,
    break_even_thresholds: Sequence[float] | None = None,
    cost_table: HardwareCostTable | None = None,
    cost_safety_margin: float = 1.02,
    ablation_mode: Literal["full", "bridge_passthrough"] = "full",
) -> AFGenerationStats:
    """Live KV-cached (and Hybrid GDN conv+recurrent rollback) speculative decoding with AF-Header."""
    device = next(loaded.model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    # Read raw embed_tokens.weight directly (bypasses Gemma3TextScaledWordEmbedding's sqrt(d) scale)
    embed_w = _get_raw_embed_weight(loaded)
    is_hybrid = loaded.metadata.is_hybrid_ssm
    eos_id = loaded.metadata.eos_token_id
    thresholds = (
        break_even_thresholds
        or (cost_table.break_even_thresholds if cost_table is not None else None)
        or [0.15] * num_spec_steps
    )
    thr_tensor = torch.tensor(thresholds[:num_spec_steps], dtype=torch.float32, device=device)
    step_cost_ratios = (
        torch.tensor(
            cost_table.step_cost_ratios(num_spec_steps, safety_margin=cost_safety_margin),
            dtype=torch.float32,
            device=device,
        )
        if cost_table is not None
        else None
    )

    ring = header.new_history_ring(device=device, dtype=header.step_fuse.weight.dtype)
    inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Sync bridge hidden-state projector mode with checkpoint metadata
    if header.cfg.hidden_projection_mode == "whitened_ortho":
        bridge.hidden_projection_mode = "whitened_ortho"
    elif header.cfg.hidden_projection_mode == "tail_clamped" and bridge.tail_clamped is not None:
        bridge.hidden_projection_mode = "tail_clamped"
        bridge.tail_clamped.beta = float(header.cfg.tail_clamp_beta)
    else:
        bridge.hidden_projection_mode = "linear_pi_in"

    # Prefill target & populate 8-anchor history ring from prompt's final hidden states
    out, h_final = _capture_final_norm_only(
        loaded, lambda x: loaded.model(input_ids=x, use_cache=True), inp
    )
    past_kv = out.past_key_values

    if temperature <= 0.0:
        first_tok = int(out.logits[0, -1, :].argmax(dim=-1).item())
    else:
        p0 = F.softmax(out.logits[0, -1, :].float() / temperature, dim=-1)
        first_tok = int(torch.multinomial(p0, num_samples=1, generator=gen).item())

    prefill_win_ids = torch.cat(
        [inp[:, 1:], torch.tensor([[first_tok]], dtype=torch.long, device=device)], dim=1
    )
    h_tilde = bridge.project_hidden(h_final, win_token_ids=prefill_win_ids)  # [1, P, 512]
    e_tilde = bridge.project_embed(embed_w, inp)                              # [1, P, 512]
    blens = bridge.get_byte_lens(inp)                                         # [1, P]
    ring.push_sequence(h_tilde, e_tilde, blens)

    generated: list[int] = [first_tok]
    kv_committed_len = len(prompt_ids)
    steps = 1
    total_drafted = 0
    total_accepted = 0
    slot_drafted = [0] * num_spec_steps
    slot_accepted = [0] * num_spec_steps
    draft_time_s = 0.0
    draft_calls = 0
    high_verify_overhead = (
        step_cost_ratios is not None and step_cost_ratios.numel() > 1 and float(step_cost_ratios[1].item()) >= 1.15
    )
    consec_zero = 0
    skip_remaining = 0
    # Zero-backprop online survival calibration (corrects zero-shot confidence over-optimism
    # on unseen targets so StartupHardwareProfiler's break-even gate clamps slow backends >= 0.98x AR!)
    ema_pred_acc = 2.0
    ema_real_acc = 2.0

    while len(generated) < max_new_tokens:
        if stop_on_eos and eos_id is not None and generated[-1] == eos_id:
            break

        rem = max_new_tokens - len(generated)
        last_tok = generated[-1]
        last_tok_t = torch.tensor([last_tok], dtype=torch.long, device=device)

        if skip_remaining > 0:
            skip_remaining -= 1
            k_draft = 0
            draft_list: list[int] = []
        else:
            # --- AF-Header draft pass (fixed num_spec_steps prevents CUDA-graph recompilation on tail!) ---
            if device.type == "cuda":
                torch.cuda.synchronize()
            td0 = time.perf_counter()
            bonus_e = bridge.project_embed(embed_w, last_tok_t)  # [1, 512]
            if ablation_mode == "bridge_passthrough":
                af_out = header.bridge_passthrough_forward(
                    bridge,
                    ring_h=ring.h_ring,
                    num_steps=num_spec_steps,
                    break_even_thresholds=thr_tensor,
                    k_max=num_spec_steps,
                )
            else:
                af_out = header(
                    bridge,
                    ring_h=ring.h_ring,
                    ring_e=ring.e_ring,
                    ring_blen=ring.blen_ring,
                    bonus_e=bonus_e,
                    bonus_token_ids=last_tok_t,
                    num_steps=num_spec_steps,
                    break_even_thresholds=thr_tensor,
                    step_cost_ratios=step_cost_ratios,
                    k_max=num_spec_steps,
                    temperature=temperature,
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            draft_time_s += time.perf_counter() - td0
            draft_calls += 1

            if step_cost_ratios is not None and ablation_mode != "bridge_passthrough":
                cal_scale = max(0.25, min(1.15, ema_real_acc / max(ema_pred_acc, 1e-4)))
                cal_a = (af_out.prefix_survival * cal_scale).clamp(0.0, 1.0)
                k_cal = int(
                    header.confidence_head.compute_truncated_lengths(
                        cal_a, thr_tensor, k_max=num_spec_steps, step_cost_ratios=step_cost_ratios
                    )[0].item()
                )
                k_draft = min(k_cal, rem)
            else:
                k_draft = min(int(af_out.truncated_lengths[0].item()), rem)
            draft_list = af_out.draft_tokens[0, :k_draft].cpu().tolist() if k_draft > 0 else []
            if high_verify_overhead:
                if k_draft == 0:
                    consec_zero += 1
                    if consec_zero >= 2:
                        skip_remaining = 4
                else:
                    consec_zero = 0

        verify_seq = [last_tok] + draft_list
        verify_in = torch.tensor([verify_seq], dtype=torch.long, device=device)

        if is_hybrid and k_draft > 0:
            _prepare_hybrid_recording(past_kv, num_verify_tokens=len(verify_seq))

        v_out, v_h_final = _capture_final_norm_only(
            loaded,
            lambda x: loaded.model(input_ids=x, past_key_values=past_kv, use_cache=True),
            verify_in,
        )
        past_kv = v_out.past_key_values
        v_logits = v_out.logits[0]  # [1 + K, V]
        steps += 1

        if k_draft == 0:
            if temperature <= 0.0:
                nxt = int(v_logits[0].argmax(dim=-1).item())
            else:
                p = F.softmax(v_logits[0].float() / temperature, dim=-1)
                nxt = int(torch.multinomial(p, num_samples=1, generator=gen).item())
            kv_committed_len += 1
            win_t = torch.tensor([[nxt]], dtype=torch.long, device=device)
            ring.push_sequence(
                bridge.project_hidden(v_h_final[:, :1, :], win_token_ids=win_t),
                bridge.project_embed(embed_w, verify_in[:, :1]),
                bridge.get_byte_lens(verify_in[:, :1]),
            )
            generated.append(nxt)
        else:
            total_drafted += k_draft
            res = verify_and_sample_lossless(
                draft_list,
                v_logits,
                temperature=temperature,
                generator=gen,
            )
            total_accepted += res.num_draft_accepted
            if step_cost_ratios is not None:
                pred_expected = float(af_out.prefix_survival[0, :k_draft].sum().item())
                ema_pred_acc = 0.80 * ema_pred_acc + 0.20 * max(pred_expected, 0.05)
                ema_real_acc = 0.80 * ema_real_acc + 0.20 * float(res.num_draft_accepted)
            for s_idx in range(k_draft):
                if s_idx < num_spec_steps:
                    slot_drafted[s_idx] += 1
                    if s_idx < res.num_draft_accepted:
                        slot_accepted[s_idx] += 1
            valid_n = 1 + res.num_draft_accepted
            kv_committed_len += valid_n
            _crop_cache(
                past_kv,
                kv_committed_len,
                num_rejected=res.num_draft_rejected,
                is_hybrid=is_hybrid,
            )
            win_t = torch.tensor([res.accepted_tokens[:valid_n]], dtype=torch.long, device=device)
            ring.push_sequence(
                bridge.project_hidden(v_h_final[:, :valid_n, :], win_token_ids=win_t),
                bridge.project_embed(embed_w, verify_in[:, :valid_n]),
                bridge.get_byte_lens(verify_in[:, :valid_n]),
            )
            emitted = res.accepted_tokens[:rem]
            generated.extend(emitted)
            if stop_on_eos and eos_id is not None and eos_id in emitted:
                generated = generated[: generated.index(eos_id) + 1]
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return AFGenerationStats(
        generated_tokens=generated,
        num_generated=len(generated),
        num_target_steps=steps,
        total_drafted=total_drafted,
        total_accepted_drafts=total_accepted,
        mean_tau=len(generated) / max(1, steps),
        accept_rate=total_accepted / max(1, total_drafted),
        elapsed_seconds=elapsed,
        tok_per_sec=len(generated) / max(elapsed, 1e-6),
        mean_draft_ms=(draft_time_s / max(1, draft_calls)) * 1000.0,
        peak_vram_bytes=peak_vram,
        slot_drafted=slot_drafted,
        slot_accepted=slot_accepted,
        slot_accept_rates=[
            round(slot_accepted[i] / max(1, slot_drafted[i]), 4) for i in range(num_spec_steps)
        ],
    )
