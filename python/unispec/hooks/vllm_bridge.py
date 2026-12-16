"""Live vLLM V1 Speculator Proposer Hook & Exact Lossless Rejection Sampler.

Replaces the previous config-only exporter with an actual vLLM V1 `DFlashSpeculator` /
custom speculator proposer hook (`UniSpecVllmSpeculator`) that:
  1. Handles BOTH vLLM DFlash query layouts explicitly:
     - `fill-in` (`sample_from_anchor=False`, vLLM default): `1 + K` query tokens per request
       (`num_speculative_tokens = block_size - 1`), sampling mask positions `1..K`.
     - `anchor-first` (`sample_from_anchor=True`, DSpark style): `K` query tokens per request,
       sampling every position `0..K-1`.
  2. Wires `HybridEntropyRouter` (Tier-1 Rust DualSuffixEngine -> Tier-2 UniSpecDFlash2Head
     + DecoupledConfidenceHead) directly into the vLLM worker's `propose(...)` path.
  3. Provides exact lossless speculative rejection sampling (Leviathan et al. 2023) for
     both `T = 0` greedy and `T > 0` stochastic verification, plus `ShmVerifyLogger`
     trace recording and dual-path KV/ReplaySSM rollback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from unispec.hooks.replay_ssm import DualPathRollbackManager
from unispec.hooks.tap_resolver import (
    DEFAULT_TAP_FRACTIONS,
    TargetContract,
    TargetMetadata,
    resolve_tap_indices,
)
from unispec.proposer.router import HybridEntropyRouter, ProposerDecision
try:
    from unispec.sidecar.verify_logger import ShmVerifyLogger
except ImportError:
    ShmVerifyLogger = None  # type: ignore[assignment,misc]


@dataclass
class VllmIntegrationStatus:
    vllm_available: bool
    has_dflash2: bool
    has_dspark: bool
    has_replayssm: bool
    has_extract_hidden_states: bool


def probe_vllm_runtime() -> VllmIntegrationStatus:
    """Inspect whether upstream vLLM speculative & ReplaySSM modules are importable."""
    def _has(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except Exception:
            return False

    vllm_ok = _has("vllm")
    return VllmIntegrationStatus(
        vllm_available=vllm_ok,
        has_dflash2=vllm_ok and _has("vllm.v1.worker.gpu.spec_decode.dflash2.speculator"),
        has_dspark=vllm_ok and _has("vllm.v1.worker.gpu.spec_decode.dspark.speculator"),
        has_replayssm=vllm_ok and _has("vllm.model_executor.layers.mamba.ops.replayssm_config"),
        has_extract_hidden_states=vllm_ok
        and _has("vllm.v1.worker.gpu.spec_decode.extract_hidden_states"),
    )


@dataclass
class PreparedDFlashBatch:
    """Mirrors vLLM's `_prepare_dflash_inputs_kernel` output tensors for a batch of requests."""

    query_input_ids: torch.Tensor       # [num_reqs * num_query_per_req]
    query_positions: torch.Tensor       # [num_reqs * num_query_per_req]
    sample_indices: torch.Tensor        # [num_reqs * num_speculative_steps]
    sample_positions: torch.Tensor      # [num_reqs * num_speculative_steps]
    sample_idx_mapping: torch.Tensor    # [num_reqs * num_speculative_steps]
    num_query_per_req: int
    num_speculative_steps: int
    sample_from_anchor: bool


def prepare_unispec_dflash_inputs(
    *,
    bonus_tokens: torch.Tensor,         # [num_reqs]
    last_valid_positions: torch.Tensor, # [num_reqs]
    idx_mapping: torch.Tensor,          # [num_reqs]
    mask_token_id: int,
    num_speculative_steps: int,
    sample_from_anchor: bool = False,
) -> PreparedDFlashBatch:
    """Construct exact vLLM `fill-in` (`1 + K`) or `anchor-first` (`K`) draft query tensors.

    Matches `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py::_prepare_dflash_inputs_kernel`:
      - `sample_from_anchor=False` (fill-in):
          `num_query_per_req = 1 + num_speculative_steps`
          `query_input_ids = [bonus_token, mask, ..., mask]`
          `sample_indices` select offsets `1..K`; `sample_positions = query_pos`.
      - `sample_from_anchor=True` (anchor-first):
          `num_query_per_req = num_speculative_steps`
          `query_input_ids = [bonus_token, mask, ..., mask]`
          `sample_indices` select offsets `0..K-1`; `sample_positions = query_pos + 1`.
    """
    device = bonus_tokens.device
    num_reqs = bonus_tokens.shape[0]
    K = num_speculative_steps
    num_query_per_req = K if sample_from_anchor else (K + 1)
    sample_off = 0 if sample_from_anchor else 1

    # [num_reqs, num_query_per_req]
    q_ids = torch.full(
        (num_reqs, num_query_per_req),
        fill_value=mask_token_id,
        dtype=torch.long,
        device=device,
    )
    q_ids[:, 0] = bonus_tokens.long()

    q_offs = torch.arange(num_query_per_req, dtype=torch.long, device=device)
    q_pos = last_valid_positions.long().unsqueeze(1) + 1 + q_offs.unsqueeze(0)

    # Sample indices point into flattened query rows
    req_bases = torch.arange(num_reqs, dtype=torch.long, device=device) * num_query_per_req
    step_offs = torch.arange(K, dtype=torch.long, device=device) + sample_off
    sample_indices = (req_bases.unsqueeze(1) + step_offs.unsqueeze(0)).reshape(-1)
    sample_pos_grid = q_pos[:, sample_off : sample_off + K] + (1 if sample_from_anchor else 0)
    sample_positions = sample_pos_grid.reshape(-1)
    sample_idx_mapping = idx_mapping.long().unsqueeze(1).expand(num_reqs, K).reshape(-1)

    return PreparedDFlashBatch(
        query_input_ids=q_ids.reshape(-1),
        query_positions=q_pos.reshape(-1),
        sample_indices=sample_indices,
        sample_positions=sample_positions,
        sample_idx_mapping=sample_idx_mapping,
        num_query_per_req=num_query_per_req,
        num_speculative_steps=K,
        sample_from_anchor=sample_from_anchor,
    )


@dataclass
class RejectionSampleResult:
    """Result of exact lossless speculative verification on one request."""

    accepted_tokens: list[int]          # Accepted draft tokens + 1 bonus/corrected token
    num_draft_accepted: int             # Count of draft tokens accepted (in [0, K])
    num_draft_rejected: int             # K - num_draft_accepted
    accepted_mask: list[int]            # Per-draft-token binary mask (length K)


@torch.no_grad()
def verify_and_sample_lossless(
    draft_tokens: Sequence[int],
    target_logits: torch.Tensor,        # [K + 1, V] logits for positions [pos, pos+1, ..., pos+K]
    *,
    draft_probs_per_slot: torch.Tensor | None = None,  # [K, V] or None (deterministic Dirac proposal)
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> RejectionSampleResult:
    """Exact Leviathan et al. (2023) speculative rejection sampler.

    - At `temperature == 0.0`: exact greedy verification (`argmax(target_logits[i]) == draft_tokens[i]`),
      followed by the exact bonus/correction token `argmax(target_logits[num_accepted])`.
    - At `temperature > 0.0`: exact stochastic rejection sampling:
        For each draft token `x_i` proposed with distribution `q_i`:
          Accept `x_i` with probability `min(1, p_i(x_i) / q_i(x_i))`.
          On first rejection at slot `i`, sample residual token from
          `norm(max(0, p_i - q_i))`!
          If all `K` draft tokens are accepted, sample bonus token from `p_K`!
      Mathematically guarantees the output distribution equals the exact target model
      distribution `p` with zero bias.
    """
    K = len(draft_tokens)
    logits = target_logits.float()
    assert logits.shape[0] >= K + 1, f"Expected at least {K + 1} verify logits, got {logits.shape[0]}"

    if temperature <= 0.0:
        accepted_mask = []
        emitted: list[int] = []
        num_acc = 0
        for i in range(K):
            t_tok = int(logits[i].argmax(dim=-1).item())
            if t_tok == int(draft_tokens[i]):
                emitted.append(t_tok)
                accepted_mask.append(1)
                num_acc += 1
            else:
                emitted.append(t_tok)
                accepted_mask.extend([0] * (K - i))
                return RejectionSampleResult(
                    accepted_tokens=emitted,
                    num_draft_accepted=num_acc,
                    num_draft_rejected=K - num_acc,
                    accepted_mask=accepted_mask,
                )
        # All K accepted -> emit bonus token from position K
        bonus = int(logits[K].argmax(dim=-1).item())
        emitted.append(bonus)
        return RejectionSampleResult(
            accepted_tokens=emitted,
            num_draft_accepted=K,
            num_draft_rejected=0,
            accepted_mask=accepted_mask,
        )

    # Stochastic T > 0 Leviathan et al. rejection sampling
    inv_t = 1.0 / float(temperature)
    probs = F.softmax(logits * inv_t, dim=-1)  # [K + 1, V]
    device = probs.device

    accepted_mask = []
    emitted = []
    num_acc = 0

    for i in range(K):
        d_tok = int(draft_tokens[i])
        p_i = probs[i]  # [V]
        if draft_probs_per_slot is not None:
            q_i = draft_probs_per_slot[i].float().to(device)
            q_val = q_i[d_tok].clamp(min=1e-12)
            accept_prob = (p_i[d_tok] / q_val).clamp(max=1.0)
        else:
            # Deterministic/Dirac Tier-1 suffix proposal: q_i(d_tok) = 1.0, q_i(v!=d_tok) = 0.0
            # Exact Leviathan acceptance probability is p_i(d_tok), residual is norm(max(0, p_i - e_{d_tok}))
            accept_prob = p_i[d_tok].clamp(max=1.0)

        u = torch.rand((), device=device, generator=generator)
        if u < accept_prob:
            emitted.append(d_tok)
            accepted_mask.append(1)
            num_acc += 1
        else:
            # Residual distribution: norm(max(0, p_i - q_i))
            if draft_probs_per_slot is not None:
                resid = (p_i - q_i).clamp(min=0.0)
            else:
                resid = p_i.clone()
                resid[d_tok] = 0.0
            resid_sum = resid.sum()
            if resid_sum > 1e-12:
                resid = resid / resid_sum
            else:
                resid = p_i
            corr_tok = int(torch.multinomial(resid, num_samples=1, generator=generator).item())
            emitted.append(corr_tok)
            accepted_mask.extend([0] * (K - i))
            return RejectionSampleResult(
                accepted_tokens=emitted,
                num_draft_accepted=num_acc,
                num_draft_rejected=K - num_acc,
                accepted_mask=accepted_mask,
            )

    # All K accepted -> sample bonus token from p_K
    bonus = int(torch.multinomial(probs[K], num_samples=1, generator=generator).item())
    emitted.append(bonus)
    return RejectionSampleResult(
        accepted_tokens=emitted,
        num_draft_accepted=K,
        num_draft_rejected=0,
        accepted_mask=accepted_mask,
    )


class UniSpecVllmSpeculator:
    """Live vLLM V1 Speculator Proposer Hook wiring UniSpec into vLLM's GPU worker loop.

    Matches the `DFlashSpeculator` / `DraftModelSpeculator` contract in `vllm-upstream`:
      - `load_model(target_model)` attaches `TargetContract` and freezes shared weights.
      - `propose(...)` handles `fill-in` (`1 + K`, `sample_from_anchor=False`) and
        `anchor-first` (`K`, `sample_from_anchor=True`) layouts, running Tier-1 Rust
        SuffixDecoding first and falling back to Tier-2 `UniSpecDFlash2Head` + confidence gate.
      - `record_verification(...)` updates active suffix trees, rolls back KV/ReplaySSM,
        and writes 128-byte trace records into POSIX `shm` with zero autograd.
    """

    _speculator_name = "UniSpecDFlash2"

    def __init__(
        self,
        router: HybridEntropyRouter,
        *,
        sample_from_anchor: bool = False,
        allow_anchor_first: bool = False,
        verify_logger: ShmVerifyLogger | None = None,
        rollback_manager: DualPathRollbackManager | None = None,
    ) -> None:
        if sample_from_anchor and not allow_anchor_first:
            raise ValueError(
                "Upstream vLLM DFlashSpeculator requires fill-in layout (`sample_from_anchor=False`, "
                "`1 + K` queries). Pass `allow_anchor_first=True` only for non-vLLM/DSpark runtimes."
            )
        self.router = router
        self.sample_from_anchor = sample_from_anchor
        self.verify_logger = verify_logger
        self.rollback_manager = rollback_manager
        self.target_contract: TargetContract | None = None
        self.last_prepared_batch: PreparedDFlashBatch | None = None
        self.last_decisions: list[ProposerDecision] = []

    @property
    def num_speculative_steps(self) -> int:
        if self.router.cost_table is not None:
            return self.router.cost_table.k_max
        if self.router.neural_head is not None and hasattr(self.router.neural_head, "cfg"):
            return self.router.neural_head.cfg.num_speculative_tokens
        return 8

    @property
    def num_query_per_req(self) -> int:
        return self.num_speculative_steps + (0 if self.sample_from_anchor else 1)

    def load_model(self, target_model: nn.Module, metadata: TargetMetadata) -> TargetContract:
        """Mount read-only `TargetContract` onto the live vLLM/HF target model."""
        contract = TargetContract(target_model, metadata).attach()
        self.target_contract = contract
        return contract

    @torch.inference_mode()
    def propose(
        self,
        *,
        req_ids: Sequence[int],
        context_tokens_by_req: Sequence[Sequence[int]],
        last_valid_positions: torch.Tensor,
        last_sampled: torch.Tensor,
        aux_hidden_states: Sequence[torch.Tensor] | None,
        last_hidden_states: torch.Tensor | None = None,
        context_kv_caches: Sequence[Any | None] | None = None,
        num_speculative_tokens: int | None = None,
        temperature: float = 0.0,
        dp_group: Any | None = None,
        dp_peer_ks: Sequence[int] | None = None,
        use_roofline_batch_budget: bool = False,
    ) -> tuple[torch.Tensor, list[ProposerDecision]]:
        """vLLM V1 worker `propose()` hook supporting `fill-in` (`1+K`) and `anchor-first` (`K`),
        plus internal `BatchRooflineScheduler` + DP `sync_dp_step_k` collective guard (survives
        upstream `VllmConfig` stripping `num_speculative_tokens_per_batch_size` under DP > 1)."""
        num_reqs = len(req_ids)
        base_k = num_speculative_tokens if num_speculative_tokens is not None else self.num_speculative_steps
        device = last_sampled.device

        # Drive dynamic K(B) + DP all_reduce(MIN) directly inside UniSpec proposer
        allow_tier2_override: bool | None = None
        if use_roofline_batch_budget or dp_group is not None or dp_peer_ks is not None:
            budget = self.router.resolve_batch_step_budget(
                num_reqs, dp_group=dp_group, peer_ks=dp_peer_ks
            )
            k_steps = min(base_k, budget.k_max)
            if not budget.allow_neural:
                allow_tier2_override = False
            if k_steps <= 0:
                empty_tokens = torch.full((num_reqs, max(1, base_k)), -1, dtype=torch.long, device=device)
                empty_decs = [
                    ProposerDecision(tier="none", draft_tokens=[], k_draft=0)
                    for _ in range(num_reqs)
                ]
                self.last_decisions = empty_decs
                return empty_tokens, empty_decs
        else:
            k_steps = base_k

        mask_id = (
            self.router.contract.metadata.mask_token_id
            if self.router.contract is not None
            else 0
        )

        # Prepare exact vLLM DFlash query metadata for the batch (fill-in vs anchor-first)
        idx_map = torch.arange(num_reqs, dtype=torch.long, device=device)
        self.last_prepared_batch = prepare_unispec_dflash_inputs(
            bonus_tokens=last_sampled[:num_reqs],
            last_valid_positions=last_valid_positions[:num_reqs],
            idx_mapping=idx_map,
            mask_token_id=mask_id,
            num_speculative_steps=k_steps,
            sample_from_anchor=self.sample_from_anchor,
        )

        # Assemble taps `[tap_0, ..., tap_n, last_hidden_states]` if provided by vLLM worker
        taps: list[torch.Tensor] | None = None
        if aux_hidden_states is not None:
            taps = list(aux_hidden_states)
            if last_hidden_states is not None:
                expected = (
                    self.router.contract.metadata.num_taps
                    if self.router.contract is not None
                    else len(taps) + 1
                )
                if len(taps) < expected:
                    taps.append(last_hidden_states)

        out_tokens = torch.full((num_reqs, k_steps), -1, dtype=torch.long, device=device)
        decisions: list[ProposerDecision] = []
        prev_tier2 = self.router.enable_tier2
        if allow_tier2_override is not None:
            self.router.enable_tier2 = allow_tier2_override
        try:
            for r_idx in range(num_reqs):
                rid = int(req_ids[r_idx])
                ctx = context_tokens_by_req[r_idx]
                req_taps = [t[r_idx : r_idx + 1] for t in taps] if taps is not None else None
                req_kv_cache = context_kv_caches[r_idx] if context_kv_caches is not None else None
                anchor_id = int(last_sampled[r_idx].item())

                # Configure neural head layout mode to match vLLM config (`fill-in` vs `anchor-first`)
                if self.router.neural_head is not None and hasattr(self.router.neural_head, "cfg"):
                    self.router.neural_head.cfg.sample_from_anchor = self.sample_from_anchor

                dec = self.router.propose(
                    req_id=rid,
                    context_tokens=ctx,
                    target_taps=req_taps,
                    context_kv_cache=req_kv_cache,
                    anchor_token_id=anchor_id,
                    temperature=temperature,
                    max_draft_len=k_steps,
                )
                decisions.append(dec)
                if dec.k_draft > 0:
                    k_eff = min(dec.k_draft, k_steps)
                    out_tokens[r_idx, :k_eff] = torch.tensor(
                        dec.draft_tokens[:k_eff], dtype=torch.long, device=device
                    )
        finally:
            self.router.enable_tier2 = prev_tier2

        self.last_decisions = decisions
        return out_tokens, decisions

    def record_verification(
        self,
        *,
        req_id: int,
        emitted_tokens: Sequence[int],
        accepted_mask: Sequence[int],
        num_drafted: int,
        num_accepted: int,
        target_logits: torch.Tensor,
        start_position: int = 0,
        session_hash: int = 0,
    ) -> None:
        """Post-verify hook: rollback KV/ReplaySSM, update active suffix tree, and log to shm."""
        if self.rollback_manager is not None:
            self.rollback_manager.commit_and_rollback(
                req_id=req_id, num_drafted=num_drafted, num_accepted=num_accepted
            )
        self.router.append_active_tokens(req_id, emitted_tokens)
        if self.verify_logger is not None and len(emitted_tokens) > 0:
            # Pad/align accepted_mask to emitted_tokens length (bonus token is always accepted)
            acc_for_log = list(accepted_mask[: len(emitted_tokens)])
            while len(acc_for_log) < len(emitted_tokens):
                acc_for_log.append(1)
            self.verify_logger.log_verify_step(
                seq_id=req_id,
                token_ids=emitted_tokens,
                accepted_mask=acc_for_log,
                target_logits=target_logits[: len(emitted_tokens)],
                start_position=start_position,
                session_hash=session_hash,
            )


def build_vllm_speculator_config_dict(
    metadata: TargetMetadata,
    *,
    block_size: int = 8,
    sample_from_anchor: bool = False,
    selector_top_k: int = 16,
    selector_rank: int = 256,
    conv_kernel_size: int = 2,
    conv_group_size: int = 16,
    enable_confidence_head: bool = True,
    enable_adaptive_verification: bool = True,
    enable_binary_gate: bool = False,
    is_sliding_window: bool = False,
    enable_lora: bool = False,
    pp_world_size: int = 1,
    dp_world_size: int = 1,
    enable_verify_logging: bool = True,
    sm_version: int | None = None,
    attention_backend: str | None = None,
    batch_scheduler: Any | None = None,
    mode: str = "local",
) -> dict[str, Any]:
    """Generate an upstream vLLM V1 compatible UniSpec config dict (local or cluster mode).

    Guards against all upstream vLLM V1 startup collisions (including SM90/SM100 cloud pods):
      1. Hard-disables `enable_adaptive_verification` when binary `{0, K}` gating (`enable_binary_gate`),
         sliding-window / composite backends (`TRITON_FLASHINFER` on Gemma-3/Gemma-4 even on SM100+!),
         LoRA, Pipeline Parallelism (`PP > 1`), output logprobs / `ShmVerifyLogger` (`enable_verify_logging`),
         hybrid SSM/GDN layers, or non-SM100 GPUs without `TRITON_ATTN` are active.
      2. Sets `num_speculative_tokens_per_batch_size = None` when `DP > 1` (since upstream
         `VllmConfig` strips it under DP), delegating `BatchRooflineScheduler` + `sync_dp_step_k`
         to `UniSpecVllmSpeculator.propose()`.
      3. Locks fill-in layout (`sample_from_anchor=False`, `1 + K` queries).
    """
    from unispec.proposer.cluster_runtime import BatchRooflineScheduler
    from unispec.runtime_guards import is_swa_or_composite_attention_backend

    if sample_from_anchor:
        raise ValueError(
            "Upstream vLLM DFlashSpeculator raises ValueError when `sample_from_anchor=True`. "
            "Exported vLLM configs must stay locked to fill-in (`sample_from_anchor=False`, `1 + K`)."
        )

    if sm_version is None:
        if torch.cuda.is_available():
            maj, min_ = torch.cuda.get_device_capability()
            sm_version = maj * 10 + min_
        else:
            sm_version = 80

    # Guard 1: Hard-disable adaptive_verification for binary {0, K} gating, SWA composite backends
    # (Gemma-3/4 on SM100/SM90), LoRA, PP>1, logprobs, hybrid SSM/GDN, or non-SM100 without TRITON_ATTN.
    attn_upper = (attention_backend or "").strip().upper()
    disable_reasons: list[str] = []
    if enable_binary_gate:
        disable_reasons.append("binary_0_k_full_graph_gating_active")
    if is_swa_or_composite_attention_backend(attention_backend, is_sliding_window=is_sliding_window):
        disable_reasons.append(f"swa_or_composite_backend({attn_upper or 'sliding_window'})")
    if enable_lora:
        disable_reasons.append("lora_enabled")
    if pp_world_size > 1:
        disable_reasons.append(f"pp_world_size={pp_world_size}")
    if enable_verify_logging:
        disable_reasons.append("verify_logprobs_capture_enabled")
    if metadata.is_hybrid_ssm:
        disable_reasons.append("hybrid_ssm_gdn_lacks_varlen_cg")
    if sm_version < 100 and attn_upper != "TRITON_ATTN":
        disable_reasons.append(f"sm_{sm_version}_lacks_sm100_cg_always")

    eff_adaptive_verif = bool(enable_adaptive_verification and not disable_reasons)

    # Guard 2: Upstream VllmConfig strips num_speculative_tokens_per_batch_size under DP > 1
    sched = batch_scheduler or BatchRooflineScheduler()
    vllm_batch_ranges = None if dp_world_size > 1 else sched.to_vllm_batch_size_ranges()

    tap_ids = list(metadata.tap_layer_indices)
    num_spec = max(1, block_size - 1)
    return {
        "model_type": "unispec_dflash2",
        "runtime_mode": mode,
        "speculator_class": "unispec.vllm_plugin.UniSpecVllmPluginSpeculator",
        "vllm_plugin_entrypoint": "unispec.vllm_plugin:register_unispec_plugin",
        "num_hidden_layers": 5,
        "hidden_size": metadata.hidden_size,
        "vocab_size": metadata.vocab_size,
        "eagle_aux_hidden_state_layer_ids": tap_ids,
        "sample_from_anchor": sample_from_anchor,
        "enable_adaptive_verification": eff_adaptive_verif,
        "adaptive_verification_disabled_reasons": disable_reasons,
        "unispec_internal_ragged_truncation": True,
        "num_speculative_tokens_per_batch_size": vllm_batch_ranges,
        "unispec_internal_dp_roofline_k": dp_world_size > 1,
        "dp_collective_guard": "all_reduce_min",
        "dflash_config": {
            "target_layer_ids": tap_ids,
            "mask_token_id": metadata.mask_token_id,
            "block_size": block_size,
            "num_speculative_tokens": num_spec,
            "num_query_tokens": num_spec + (0 if sample_from_anchor else 1),
            "sample_from_anchor": sample_from_anchor,
            "conv_kernel_size": conv_kernel_size,
            "conv_group_size": conv_group_size,
            "selector_top_k": selector_top_k,
            "selector_rank": selector_rank,
            "input_embedding_scale": metadata.embed_scale,
            "final_logit_softcapping": metadata.logit_softcap,
            "confidence_head_enabled": enable_confidence_head,
            "confidence_head_with_markov": False,
        },
        "replay_ssm": {
            "enabled": metadata.is_hybrid_ssm,
            "window_len": 16,
            "ckpt_dtype": "float32",
            "verify_dtype": metadata.quant_format,
        },
    }
