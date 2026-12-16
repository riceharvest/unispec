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
    OpaqueFeatureBridge,
)
from .runtime import RuntimeConfig, UniSpecRuntime, compute_adapter_cache_path
from .slot_table import SlotTable
from .vocab_bytes import CANONICAL_EOS_SENTINEL, VocabTable, extract_vocab_bytes

__all__ = [
    "AsyncAdapterTrainer",
    "BYTE_VOCAB",
    "CANONICAL_EOS_SENTINEL",
    "Core1DS2",
    "Core1DS2Config",
    "EOS_BYTE",
    "EOT_BYTE",
    "GpuVocabByteTrie",
    "OpaqueFeatureBridge",
    "ReplayConfig",
    "RuntimeConfig",
    "SlotTable",
    "UniSpecRuntime",
    "VocabTable",
    "compute_adapter_cache_path",
    "extract_vocab_bytes",
]
