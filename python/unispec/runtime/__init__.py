"""Zero-Weight, Model-Agnostic, Engine-Agnostic `UniSpecRuntime` (1D_S2 Architecture).

Core design (empirically locked by the 25M Championship Finals):
  - Zero target-weight access (`embed_tokens` / `lm_head` never touched).
  - `S2` Flat O(1) Recurrent Backbone (`[max_slots, n_layers, d_u]`, zero circular KV cache).
  - `1D` GPU-resident `GpuVocabByteTrie` (depth=32, walk<=16) + `<1M` L1 GRU byte readout (zero `U_full` shortlist).
  - `OpaqueFeatureBridge` with LoRA `alpha/r = 0.0625` scaling & `ema_count >= 256` latch.
  - Async `B=32` mini-batch replay trainer (`1536 FIFO + 512 Reservoir`) with non-blocking `cudaEvent` swap.
"""

from .async_trainer import AsyncAdapterTrainer, ReplayConfig
from .core_1d_s2 import (
    BYTE_VOCAB,
    EOS_BYTE,
    EOT_BYTE,
    Core1DS2,
    Core1DS2Config,
    GpuVocabByteTrie,
    HotVocabHead,
    OpaqueContextBridge,
    OpaqueFeatureBridge,
    ParallelMultiHorizonHead,
    dspruce_exact_from_full_logits,
    dspruce_sample_and_probs,
    dspruce_shortlist_probs,
    dspruce_verify_tokens_lossless,
    gumbo_select_tree_candidates,
)
from .runtime import (
    LOOKUP_STEPS,
    CalTreeLRCalibrator,
    FrozenTreePortfolio,
    FrozenTreeTopology,
    ParallelAgentZeroRegressionGuard,
    RuntimeConfig,
    SpeculateOrLearnController,
    UniSpecRuntime,
    VerifyCostCalibrator,
    compute_adapter_cache_path,
    compute_frontier_entropy_and_margin,
    cudagraph_padding_slack,
    extract_session_tenant_id,
    format_adapter_key,
    moe_expected_active_experts,
)
from .slot_table import SlotTable
from .supercharge import CompactGDNStepTuple, CompactGDNTreeRollback, TenantIsolatedSuffixCache, normalize_lora_id
from .vocab_bytes import CANONICAL_EOS_SENTINEL, VocabTable, extract_vocab_bytes

__all__ = [
    "AsyncAdapterTrainer",
    "BYTE_VOCAB",
    "CANONICAL_EOS_SENTINEL",
    "CalTreeLRCalibrator",
    "CompactGDNStepTuple",
    "CompactGDNTreeRollback",
    "Core1DS2",
    "Core1DS2Config",
    "EOS_BYTE",
    "EOT_BYTE",
    "FrozenTreePortfolio",
    "FrozenTreeTopology",
    "GpuVocabByteTrie",
    "HotVocabHead",
    "LOOKUP_STEPS",
    "OpaqueContextBridge",
    "OpaqueFeatureBridge",
    "ParallelAgentZeroRegressionGuard",
    "ParallelMultiHorizonHead",
    "ReplayConfig",
    "RuntimeConfig",
    "SlotTable",
    "SpeculateOrLearnController",
    "TenantIsolatedSuffixCache",
    "UniSpecRuntime",
    "VerifyCostCalibrator",
    "VocabTable",
    "compute_adapter_cache_path",
    "compute_frontier_entropy_and_margin",
    "cudagraph_padding_slack",
    "dspruce_exact_from_full_logits",
    "dspruce_sample_and_probs",
    "dspruce_shortlist_probs",
    "dspruce_verify_tokens_lossless",
    "extract_session_tenant_id",
    "extract_vocab_bytes",
    "format_adapter_key",
    "gumbo_select_tree_candidates",
    "moe_expected_active_experts",
    "normalize_lora_id",
]
