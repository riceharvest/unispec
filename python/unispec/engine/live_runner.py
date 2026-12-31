"""Live real-weight inference engine runner for UniSpec on CUDA GPUs (RTX 3060 12 GB+).

Loads real HuggingFace checkpoints (e.g., Qwen/Qwen3-4B-Instruct-2507 in BF16 or W4A16
4-bit via bitsandbytes, Qwen/Qwen3.5-4B hybrid Gated DeltaNet + Attention, Qwen/Qwen2.5-1.5B)
and executes:
  - True KV-cached baseline autoregressive decoding (`generate_ar`)
  - True KV-cached speculative decoding (`generate_speculative`) wired through
    `UniSpecVllmSpeculator`, `HybridEntropyRouter`, `verify_and_sample_lossless`,
    `DynamicCache.crop()` O(1) rollback, and `ShmVerifyLogger`
  - Exact wall-clock `tok/s`, acceptance length `tau`, and `torch.cuda.max_memory_allocated()`
"""

from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from unispec.hooks.tap_resolver import TargetContract, TargetMetadata
from unispec.hooks.vllm_bridge import (
    UniSpecVllmSpeculator,
    verify_and_sample_lossless,
)


MODEL_PATHS: dict[str, str] = {
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma3-4b": "google/gemma-3-4b-it",
    "phi4-mini": "microsoft/Phi-4-mini-instruct",
}


def _resolve_model_path(model_key_or_path: str) -> str:
    """Resolve model alias to a local `UNISPEC_MODEL_ROOT` snapshot if present, else canonical HF repo ID."""
    target = MODEL_PATHS.get(model_key_or_path, model_key_or_path)
    p = Path(target)
    if p.exists():
        return str(p)
    root = os.environ.get("UNISPEC_MODEL_ROOT", "").strip()
    if root:
        cand = Path(root) / Path(target).name
        if cand.exists():
            return str(cand)
    return target


@dataclass
class LoadedRealTarget:
    model_id: str
    model_path: str
    quant_format: Literal["bf16", "w4a16"]
    model: nn.Module
    tokenizer: Any
    tokenizer_json: str
    metadata: TargetMetadata
    contract: TargetContract


def _extract_text_config(cfg: Any) -> Any:
    return getattr(cfg, "text_config", cfg)


def load_real_target(
    model_key_or_path: str,
    *,
    quant_format: Literal["bf16", "w4a16"] = "bf16",
    device: str = "cuda",
    revision: str | None = None,
) -> LoadedRealTarget:
    """Load a real BF16 or W4A16 (4-bit NF4/FP4) checkpoint onto the GPU and mount TargetContract."""
    path = _resolve_model_path(model_key_or_path)
    p = Path(path)
    is_local = p.exists()
    if not is_local and ("/" not in path or path.startswith("/")):
        raise FileNotFoundError(f"Model snapshot not found: {path}")

    rev_kw: dict[str, Any] = {"revision": revision} if revision else {}
    cfg = AutoConfig.from_pretrained(path, local_files_only=is_local, **rev_kw)
    text_cfg = _extract_text_config(cfg)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=is_local, **rev_kw)
    tok_json_path = p / "tokenizer.json" if is_local else None
    tokenizer_json = tok_json_path.read_text(encoding="utf-8") if (tok_json_path is not None and tok_json_path.exists()) else str(tokenizer.vocab_size)

    model_type = getattr(cfg, "model_type", "")
    layer_types = getattr(text_cfg, "layer_types", None)
    is_hybrid = model_type == "qwen3_5" or (
        bool(layer_types)
        and any(lt in ("linear_attention", "mamba", "ssm", "gated_delta_net") for lt in layer_types)
    )

    load_kwargs: dict[str, Any] = {
        "local_files_only": is_local,
        "low_cpu_mem_usage": True,
        **rev_kw,
    }
    if quant_format == "w4a16":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["dtype"] = torch.bfloat16
        load_kwargs["device_map"] = {"": 0} if device.startswith("cuda") else "cpu"

    if model_type in ("qwen3_5", "gemma3"):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(path, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(path, **load_kwargs)
    model.eval()

    num_layers = int(getattr(text_cfg, "num_hidden_layers"))
    hidden_size = int(getattr(text_cfg, "hidden_size"))
    vocab_size = int(getattr(text_cfg, "vocab_size"))
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = eos_raw[0] if isinstance(eos_raw, (list, tuple)) and eos_raw else eos_raw
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    pad_id = pad_raw[0] if isinstance(pad_raw, (list, tuple)) and pad_raw else pad_raw
    bos_raw = getattr(tokenizer, "bos_token_id", None)
    bos_id = bos_raw[0] if isinstance(bos_raw, (list, tuple)) and bos_raw else bos_raw
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    embed_scale = math.sqrt(hidden_size) if model_type in ("gemma", "gemma2", "gemma3", "gemma3_text") else 1.0

    ssm_indices: tuple[int, ...] = ()
    full_attn_indices: tuple[int, ...] = ()
    if layer_types:
        ssm_indices = tuple(
            i for i, lt in enumerate(layer_types) if lt in ("linear_attention", "mamba", "ssm", "gated_delta_net")
        )
        full_attn_indices = tuple(i for i, lt in enumerate(layer_types) if lt == "full_attention")

    meta = TargetMetadata(
        model_id=model_key_or_path,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        embed_scale=embed_scale,
        logit_softcap=float(softcap) if softcap else None,
        pad_token_id=int(pad_id) if pad_id is not None else None,
        eos_token_id=int(eos_id) if eos_id is not None else None,
        bos_token_id=int(bos_id) if bos_id is not None else None,
        quant_format=quant_format,
        has_native_mtp=False,
        is_hybrid_ssm=is_hybrid,
        ssm_layer_indices=ssm_indices,
        full_attention_indices=full_attn_indices,
        tokenizer_vocab_size=int(getattr(tokenizer, "vocab_size", vocab_size)),
    )
    contract = TargetContract(model, meta).attach()
    return LoadedRealTarget(
        model_id=model_key_or_path,
        model_path=path,
        quant_format=quant_format,
        model=model,
        tokenizer=tokenizer,
        tokenizer_json=tokenizer_json,
        metadata=meta,
        contract=contract,
    )


def unload_real_target(loaded: LoadedRealTarget) -> None:
    loaded.contract.detach()
    del loaded.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _prepare_hybrid_recording(past_key_values: Any, num_verify_tokens: int) -> None:
    """Activate conv_states + intermediate recurrent_states recording on hybrid caches
    (e.g., Qwen3.5-4B's 24 GatedDeltaNet layers) before a multi-token speculative verify pass."""
    if past_key_values is None:
        return
    if hasattr(past_key_values, "activate_past_recording"):
        past_key_values.activate_past_recording(recurrent_states_to_keep=num_verify_tokens)


def _crop_cache(past_key_values: Any, keep_len: int, *, num_rejected: int | None = None, is_hybrid: bool = False) -> None:
    """O(1) dual-path cache rollback on HuggingFace `DynamicCache` (transformers v4 & v5).

    For hybrid SSM + Attention caches (Qwen3.5-4B), `crop(-num_rejected)` rewinds:
      - Full-attention KV caches (`[3, 7, 11, 15, 19, 23, 27, 31]`)
      - Linear-attention `conv_states` (kernel_size=4 across 8,192 channels)
      - Linear-attention `recurrent_states` (`[B, 32, 128, 128]`)
    Must ALSO be called with `0` when `num_rejected == 0` on hybrid caches to trim recorded
    `conv_states` back down to `conv_kernel_size` and clear `recurrent_states_history`.
    """
    if past_key_values is None:
        return
    if hasattr(past_key_values, "crop"):
        if num_rejected is not None and is_hybrid:
            past_key_values.crop(-int(num_rejected))
            return
        if hasattr(past_key_values, "get_seq_length"):
            cur_len = int(past_key_values.get_seq_length())
            to_remove = cur_len - keep_len
            if to_remove <= 0:
                if is_hybrid:
                    past_key_values.crop(0)
                return
            try:
                past_key_values.crop(-to_remove)
            except ValueError:
                past_key_values.crop(keep_len)
            return
    if hasattr(past_key_values, "key_cache"):
        for idx in range(len(past_key_values.key_cache)):
            past_key_values.key_cache[idx] = past_key_values.key_cache[idx][:, :, :keep_len, :]
            past_key_values.value_cache[idx] = past_key_values.value_cache[idx][:, :, :keep_len, :]


@dataclass
class GenerationStats:
    generated_tokens: list[int]
    num_generated: int
    num_target_steps: int
    total_drafted: int
    total_accepted_drafts: int
    tier1_hits: int
    tier2_hits: int
    tier2_clamped: int
    elapsed_seconds: float
    tok_per_sec: float
    mean_accepted_len: float
    peak_vram_bytes: int


@torch.inference_mode()
def generate_ar(
    loaded: LoadedRealTarget,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
    stop_on_eos: bool = True,
) -> GenerationStats:
    """True KV-cached autoregressive generation on real weights."""
    device = next(loaded.model.parameters()).device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    inp = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    out = loaded.model(input_ids=inp, use_cache=True)
    past_kv = out.past_key_values
    logits = out.logits[0, -1, :]  # [V]

    def _sample(l: torch.Tensor) -> int:
        if temperature <= 0.0:
            return int(l.argmax(dim=-1).item())
        probs = F.softmax(l.float() / temperature, dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=gen).item())

    generated: list[int] = []
    eos_id = loaded.metadata.eos_token_id
    next_tok = _sample(logits)
    generated.append(next_tok)
    steps = 1

    while len(generated) < max_new_tokens:
        if stop_on_eos and eos_id is not None and next_tok == eos_id:
            break
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = loaded.model(input_ids=tok_t, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_tok = _sample(out.logits[0, -1, :])
        generated.append(next_tok)
        steps += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return GenerationStats(
        generated_tokens=generated,
        num_generated=len(generated),
        num_target_steps=steps,
        total_drafted=0,
        total_accepted_drafts=0,
        tier1_hits=0,
        tier2_hits=0,
        tier2_clamped=0,
        elapsed_seconds=elapsed,
        tok_per_sec=len(generated) / max(elapsed, 1e-6),
        mean_accepted_len=1.0,
        peak_vram_bytes=peak_vram,
    )


@torch.inference_mode()
def generate_speculative(
    loaded: LoadedRealTarget,
    speculator: UniSpecVllmSpeculator,
    prompt_ids: Sequence[int],
    *,
    req_id: int = 1,
    session_hash: int = 1,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    seed: int = 42,
    stop_on_eos: bool = True,
    capture_taps_for_tier2: bool = True,
) -> GenerationStats:
    """True KV-cached speculative decoding with UniSpecVllmSpeculator + exact lossless verification."""
    device = next(loaded.model.parameters()).device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    ctx: list[int] = [int(x) for x in prompt_ids]
    speculator.router.update_active_context(req_id, ctx)
    inp = torch.tensor([ctx], dtype=torch.long, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    need_taps = (
        capture_taps_for_tier2
        and speculator.router.enable_tier2
        and speculator.router.neural_head is not None
        and not speculator.router.is_neural_clamped()
    )
    # Create incremental sliding-window target-context K/V cache when DFlash2 head is active
    draft_ctx_cache = None
    if need_taps and hasattr(speculator.router.neural_head, "new_context_cache"):
        draft_ctx_cache = speculator.router.neural_head.new_context_cache()

    if need_taps:
        out, taps = loaded.contract.capture_taps(
            lambda x: loaded.model(input_ids=x, use_cache=True), inp
        )
        if draft_ctx_cache is not None:
            speculator.router.neural_head.append_context_kv(draft_ctx_cache, taps)
    else:
        out = loaded.model(input_ids=inp, use_cache=True)
        taps = None

    past_kv = out.past_key_values
    # Prefill emits the first bonus token from prompt's last position
    if temperature <= 0.0:
        first_tok = int(out.logits[0, -1, :].argmax(dim=-1).item())
    else:
        p0 = F.softmax(out.logits[0, -1, :].float() / temperature, dim=-1)
        first_tok = int(torch.multinomial(p0, num_samples=1, generator=gen).item())

    generated: list[int] = [first_tok]
    ctx.append(first_tok)
    speculator.router.append_active_tokens(req_id, [first_tok])
    # KV cache currently contains `len(prompt_ids)` entries; `first_tok` is pending to be fed next.
    kv_committed_len = len(prompt_ids)
    steps = 1
    total_drafted = 0
    total_accepted = 0
    tier1_hits = 0
    tier2_hits = 0
    tier2_clamped = 0
    eos_id = loaded.metadata.eos_token_id

    while len(generated) < max_new_tokens:
        if stop_on_eos and eos_id is not None and generated[-1] == eos_id:
            break

        rem = max_new_tokens - len(generated)
        k_req = min(speculator.num_speculative_steps, rem)
        last_tok = generated[-1]

        draft_t, decisions = speculator.propose(
            req_ids=[req_id],
            context_tokens_by_req=[ctx],
            last_valid_positions=torch.tensor([kv_committed_len - 1], dtype=torch.long, device=device),
            last_sampled=torch.tensor([last_tok], dtype=torch.long, device=device),
            aux_hidden_states=taps if (draft_ctx_cache is None and taps is not None) else None,
            last_hidden_states=None,
            context_kv_caches=[draft_ctx_cache] if draft_ctx_cache is not None else None,
            num_speculative_tokens=k_req,
            temperature=temperature,
        )
        dec = decisions[0]
        if dec.tier == "suffix":
            tier1_hits += 1
        elif dec.tier in ("neural", "native_mtp"):
            tier2_hits += 1
        elif dec.tier == "neural_clamped":
            tier2_clamped += 1

        k_draft = min(dec.k_draft, rem)
        draft_list = dec.draft_tokens[:k_draft]

        # Build verify input: `[last_tok]` if K=0 else `[last_tok, d_0, ..., d_{K-1}]`
        verify_seq = [last_tok] + draft_list
        verify_in = torch.tensor([verify_seq], dtype=torch.long, device=device)

        # On hybrid SSM+Attention targets (e.g. Qwen3.5-4B), activate conv_states +
        # intermediate recurrent_states recording before multi-token verification!
        is_hybrid = loaded.metadata.is_hybrid_ssm
        if is_hybrid and k_draft > 0:
            _prepare_hybrid_recording(past_kv, num_verify_tokens=len(verify_seq))

        # Capture taps only when Tier-2 neural head is active & not clamped
        want_taps = (
            capture_taps_for_tier2
            and speculator.router.enable_tier2
            and speculator.router.neural_head is not None
            and not speculator.router.is_neural_clamped()
        )
        if want_taps:
            v_out, new_taps = loaded.contract.capture_taps(
                lambda x: loaded.model(input_ids=x, past_key_values=past_kv, use_cache=True),
                verify_in,
            )
            taps = new_taps
        else:
            v_out = loaded.model(input_ids=verify_in, past_key_values=past_kv, use_cache=True)
            taps = None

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
            if draft_ctx_cache is not None and taps is not None:
                speculator.router.neural_head.append_context_kv(draft_ctx_cache, taps)
            generated.append(nxt)
            ctx.append(nxt)
            speculator.record_verification(
                req_id=req_id,
                emitted_tokens=[nxt],
                accepted_mask=[1],
                num_drafted=0,
                num_accepted=0,
                target_logits=v_logits[:1],
                start_position=kv_committed_len,
                session_hash=session_hash,
            )
        else:
            total_drafted += k_draft
            # Build draft proposal distribution for exact Leviathan et al. stochastic sampling
            draft_probs = None
            if (
                temperature > 0.0
                and dec.tier == "neural"
                and dec.raw_head_output is not None
                and hasattr(dec.raw_head_output, "candidate_ids")
            ):
                V = v_logits.shape[-1]
                draft_probs = torch.zeros(k_draft, V, dtype=torch.float32, device=device)
                cand_ids = dec.raw_head_output.candidate_ids[0, :k_draft]
                r_scores = dec.raw_head_output.realized_scores[0, :k_draft]
                c_probs = F.softmax(r_scores.float() / temperature, dim=-1)
                draft_probs.scatter_(1, cand_ids.to(device), c_probs.to(device))

            res = verify_and_sample_lossless(
                draft_list,
                v_logits,
                draft_probs_per_slot=draft_probs,
                temperature=temperature,
                generator=gen,
            )
            total_accepted += res.num_draft_accepted

            # Roll back rejected slots across BOTH full-attention KV caches AND
            # hybrid GDN `conv_states` + `recurrent_states`!
            kv_committed_len += 1 + res.num_draft_accepted
            _crop_cache(
                past_kv,
                kv_committed_len,
                num_rejected=res.num_draft_rejected,
                is_hybrid=is_hybrid,
            )
            # Append ONLY committed tokens' taps (`1 + num_draft_accepted`) into incremental context KV cache!
            if taps is not None:
                valid_tap_len = 1 + res.num_draft_accepted
                committed_taps = [t[:, :valid_tap_len, :] for t in taps]
                if draft_ctx_cache is not None:
                    speculator.router.neural_head.append_context_kv(draft_ctx_cache, committed_taps)
                taps = committed_taps

            emitted = res.accepted_tokens[:rem]
            generated.extend(emitted)
            ctx.extend(emitted)
            speculator.record_verification(
                req_id=req_id,
                emitted_tokens=emitted,
                accepted_mask=res.accepted_mask,
                num_drafted=k_draft,
                num_accepted=res.num_draft_accepted,
                target_logits=v_logits[: len(emitted)],
                start_position=kv_committed_len - res.num_draft_accepted,
                session_hash=session_hash,
            )

            if stop_on_eos and eos_id is not None and eos_id in emitted:
                eos_idx = generated.index(eos_id)
                generated = generated[: eos_idx + 1]
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_vram = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    speculator.router.clear_active_context(req_id)

    return GenerationStats(
        generated_tokens=generated,
        num_generated=len(generated),
        num_target_steps=steps,
        total_drafted=total_drafted,
        total_accepted_drafts=total_accepted,
        tier1_hits=tier1_hits,
        tier2_hits=tier2_hits,
        tier2_clamped=tier2_clamped,
        elapsed_seconds=elapsed,
        tok_per_sec=len(generated) / max(elapsed, 1e-6),
        mean_accepted_len=len(generated) / max(1, steps),
        peak_vram_bytes=peak_vram,
    )
