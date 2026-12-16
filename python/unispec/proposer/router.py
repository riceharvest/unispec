"""Two-Tier Hybrid Proposer behind an Empirical Branching Entropy Router.

Tier 1 (Zero GPU cost):
  Rust Dual Suffix Engine (compressed global suffix index over the persistent UTF-8
  workload store + live per-request active-context suffix tree). Emits drafts immediately
  whenever empirical suffix confidence >= `tau_suffix`.

Tier 2 (Single-pass GPU neural head):
  Disposable `UniSpecDFlash2Head` or `NativeMTPAdapter` mounted onto the target's frozen
  `embed_tokens` and `lm_head`, gated by the decoupled confidence scheduler `a_j = prod c_i`
  against the hardware break-even LUT (clamping `K = 0` on cold start).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch

from unispec.hooks.tap_resolver import TargetContract
from unispec.models.dflash2_head import DraftHeadOutput, UniSpecDFlash2Head
from unispec.models.mtp_wrapper import NativeMTPAdapter, NativeMTPOutput
from unispec.proposer.cluster_runtime import BatchRooflineScheduler, BatchStepBudget, sync_dp_step_k
from unispec.proposer.profiler import HardwareCostTable

try:
    from unispec import _core as rust_core
except ImportError:  # pragma: no cover
    rust_core = None


@dataclass
class ProposerDecision:
    tier: Literal["suffix", "neural", "neural_clamped", "native_mtp", "none"]
    draft_tokens: list[int]
    k_draft: int
    suffix_confidence: float = 0.0
    suffix_entropy: float = float("inf")
    suffix_source: int = 0
    prefix_survival: list[float] = field(default_factory=list)
    cond_survival: list[float] = field(default_factory=list)
    raw_head_output: DraftHeadOutput | NativeMTPOutput | None = None


class HybridEntropyRouter:
    """Permanent entropy router pairing Tier-1 Rust SuffixDecoding with Tier-2 neural plugins."""

    def __init__(
        self,
        suffix_engine: Any,
        *,
        utf8_store: Any | None = None,
        tau_suffix: float = 0.65,
        enable_tier2: bool = True,
    ) -> None:
        self.suffix_engine = suffix_engine
        self.utf8_store = utf8_store
        self.tau_suffix = tau_suffix
        self.enable_tier2 = enable_tier2
        self.batch_scheduler = BatchRooflineScheduler()

        # Swappable per-model state (disposable plugin + target contract + hardware LUT)
        self.contract: TargetContract | None = None
        self.neural_head: UniSpecDFlash2Head | NativeMTPAdapter | None = None
        self.cost_table: HardwareCostTable | None = None
        self.adapter_version: int = 0
        self._cold_clamped_version: int | None = None
        self._cold_skip_counter: int = 0
        self.cold_probe_interval: int = 64

        # Telemetry counters
        self.stats = {
            "total_calls": 0,
            "tier1_hits": 0,
            "tier2_hits": 0,
            "tier2_clamped_zero": 0,
            "tier2_cold_bypassed": 0,
            "none_hits": 0,
        }

    def resolve_batch_step_budget(
        self,
        batch_size: int,
        *,
        dp_group: Any | None = None,
        peer_ks: Sequence[int] | None = None,
    ) -> BatchStepBudget:
        """Roofline-aware `K(B)` budget with optional DP/EP `all_reduce(MIN)` synchronization."""
        budget = self.batch_scheduler.budget_for_batch(batch_size)
        if dp_group is not None or peer_ks is not None:
            synced = sync_dp_step_k(budget.k_max, dp_group=dp_group, peer_ks=peer_ks)
            return BatchStepBudget(
                batch_size=budget.batch_size,
                k_max=synced,
                tier_mode="disabled" if synced == 0 else budget.tier_mode,
                allow_neural=(budget.allow_neural and synced > 0),
                allow_suffix=(budget.allow_suffix and synced > 0),
            )
        return budget

    def attach_plugin(
        self,
        contract: TargetContract,
        neural_head: UniSpecDFlash2Head | NativeMTPAdapter | None,
        cost_table: HardwareCostTable,
    ) -> None:
        """Mount a disposable neural head plugin + hardware LUT onto the permanent router."""
        self.contract = contract
        self.neural_head = neural_head
        self.cost_table = cost_table
        self.adapter_version += 1
        self._cold_clamped_version = None
        self._cold_skip_counter = 0

    def notify_adapter_updated(self) -> None:
        """Wake up Tier-2 immediately after an atomic sidecar safetensors hot-swap."""
        self.adapter_version += 1
        self._cold_clamped_version = None
        self._cold_skip_counter = 0

    def is_neural_clamped(self) -> bool:
        """True when the current adapter version is cold-start clamped at K = 0."""
        return (
            self._cold_clamped_version is not None
            and self._cold_clamped_version == self.adapter_version
            and (self._cold_skip_counter + 1) % self.cold_probe_interval != 0
        )

    def update_active_context(self, req_id: int, tokens: Sequence[int]) -> None:
        self.suffix_engine.update_active(req_id, [int(t) for t in tokens])

    def append_active_tokens(self, req_id: int, delta_tokens: Sequence[int]) -> None:
        if delta_tokens:
            self.suffix_engine.append_active(req_id, [int(t) for t in delta_tokens])

    def clear_active_context(self, req_id: int) -> None:
        self.suffix_engine.clear_active(req_id)

    def persist_utf8_workload(
        self, text: str, *, kind: int = 0, session_hash: int = 0
    ) -> int:
        """Persist accepted UTF-8 text (prompt, code diff, tool JSON) into the rolling mmap store."""
        if self.utf8_store is None:
            return 0
        return int(self.utf8_store.append(text, kind, session_hash))

    @torch.no_grad()
    def propose(
        self,
        req_id: int,
        context_tokens: Sequence[int],
        *,
        target_taps: Sequence[torch.Tensor] | None = None,
        context_kv_cache: Any | None = None,
        anchor_token_id: int | None = None,
        temperature: float = 0.0,
        max_draft_len: int | None = None,
    ) -> ProposerDecision:
        """Route between Tier-1 CPU SuffixDecoding and Tier-2 GPU Neural Drafting."""
        self.stats["total_calls"] += 1
        k_cap = (
            max_draft_len
            if max_draft_len is not None
            else (self.cost_table.k_max if self.cost_table is not None else 16)
        )
        if self.cost_table is not None:
            k_cap = min(k_cap, self.cost_table.k_max)

        # --- Tier 1: Dual Suffix Tree (zero GPU cost) ---
        tail = [int(t) for t in context_tokens[-64:]]
        if len(tail) >= 2:
            s_prop = self.suffix_engine.propose(req_id, tail, k_cap, self.tau_suffix)
            if s_prop.confidence >= self.tau_suffix and len(s_prop.draft_tokens) > 0:
                self.stats["tier1_hits"] += 1
                toks = list(s_prop.draft_tokens[:k_cap])
                return ProposerDecision(
                    tier="suffix",
                    draft_tokens=toks,
                    k_draft=len(toks),
                    suffix_confidence=float(s_prop.confidence),
                    suffix_entropy=float(s_prop.entropy),
                    suffix_source=int(s_prop.source),
                )
            suffix_conf = float(s_prop.confidence)
            suffix_ent = float(s_prop.entropy)
            suffix_src = int(s_prop.source)
        else:
            suffix_conf = 0.0
            suffix_ent = float("inf")
            suffix_src = 0

        # --- Tier 2: Disposable Neural Head + Confidence Scheduler ---
        if not self.enable_tier2 or self.neural_head is None or self.contract is None or len(context_tokens) == 0:
            self.stats["none_hits"] += 1
            return ProposerDecision(
                tier="none",
                draft_tokens=[],
                k_draft=0,
                suffix_confidence=suffix_conf,
                suffix_entropy=suffix_ent,
                suffix_source=suffix_src,
            )

        # Fast-path zero-GPU-overhead cold-start bypass when current adapter version is clamped at K=0
        if self.is_neural_clamped():
            self._cold_skip_counter += 1
            self.stats["tier2_clamped_zero"] += 1
            self.stats["tier2_cold_bypassed"] += 1
            return ProposerDecision(
                tier="neural_clamped",
                draft_tokens=[],
                k_draft=0,
                suffix_confidence=suffix_conf,
                suffix_entropy=suffix_ent,
                suffix_source=suffix_src,
            )

        if target_taps is None and (context_kv_cache is None or context_kv_cache.cached_len == 0):
            self.stats["none_hits"] += 1
            return ProposerDecision(
                tier="none",
                draft_tokens=[],
                k_draft=0,
                suffix_confidence=suffix_conf,
                suffix_entropy=suffix_ent,
                suffix_source=suffix_src,
            )

        if target_taps is not None:
            device = target_taps[0].device
        else:
            device = context_kv_cache.k_caches[0].device
        anchor = anchor_token_id if anchor_token_id is not None else int(context_tokens[-1])
        anchor_t = torch.tensor([anchor], dtype=torch.long, device=device)
        thresholds = (
            self.cost_table.break_even_thresholds
            if self.cost_table is not None
            else [0.25] * k_cap
        )

        if isinstance(self.neural_head, NativeMTPAdapter):
            last_h = target_taps[-1][:, -1, :]  # [1, H]
            out = self.neural_head(
                self.contract,
                last_h,
                anchor_t,
                break_even_thresholds=thresholds,
                k_max=k_cap,
            )
            k_star = int(out.truncated_lengths[0].item())
            if k_star == 0:
                self.stats["tier2_clamped_zero"] += 1
                tier_name: Literal["neural_clamped", "native_mtp"] = "neural_clamped"
            else:
                self.stats["tier2_hits"] += 1
                tier_name = "native_mtp"
            return ProposerDecision(
                tier=tier_name,
                draft_tokens=[int(t) for t in out.draft_tokens[0, :k_star].tolist()],
                k_draft=k_star,
                suffix_confidence=suffix_conf,
                suffix_entropy=suffix_ent,
                suffix_source=suffix_src,
                prefix_survival=[float(x) for x in out.prefix_survival[0].tolist()],
                cond_survival=[float(x) for x in out.cond_survival[0].tolist()],
                raw_head_output=out,
            )

        # UniSpecDFlash2Head
        block_sz = min(k_cap, self.neural_head.cfg.num_speculative_tokens)
        out = self.neural_head(
            self.contract,
            anchor_t,
            target_taps,
            block_size=block_sz,
            context_kv_cache=context_kv_cache,
            break_even_thresholds=thresholds,
            k_max=block_sz,
            temperature=temperature,
        )
        k_star = int(out.truncated_lengths[0].item())
        if k_star == 0:
            self.stats["tier2_clamped_zero"] += 1
            self._cold_clamped_version = self.adapter_version
            self._cold_skip_counter += 1
            return ProposerDecision(
                tier="neural_clamped",
                draft_tokens=[],
                k_draft=0,
                suffix_confidence=suffix_conf,
                suffix_entropy=suffix_ent,
                suffix_source=suffix_src,
                prefix_survival=[float(x) for x in out.prefix_survival[0].tolist()],
                cond_survival=[float(x) for x in out.cond_survival[0].tolist()],
                raw_head_output=out,
            )

        self._cold_clamped_version = None
        self._cold_skip_counter = 0
        self.stats["tier2_hits"] += 1
        return ProposerDecision(
            tier="neural",
            draft_tokens=[int(t) for t in out.draft_tokens[0, :k_star].tolist()],
            k_draft=k_star,
            suffix_confidence=suffix_conf,
            suffix_entropy=suffix_ent,
            suffix_source=suffix_src,
            prefix_survival=[float(x) for x in out.prefix_survival[0].tolist()],
            cond_survival=[float(x) for x in out.cond_survival[0].tolist()],
            raw_head_output=out,
        )
