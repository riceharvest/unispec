"""Configuration for the disposable UniSpec DFlash 2 + Confidence hybrid draft head."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from unispec.hooks.tap_resolver import TargetMetadata


@dataclass
class UniSpecDFlash2Config:
    """Subclasses/mirrors `vllm-project/speculators` DFlash2 config with 2-tap dynamic
    convolutions, top-16 pairwise selector, incremental sliding-window context KV, RoPE,
    and DSpark decoupled confidence head."""

    hidden_size: int
    vocab_size: int
    num_layers: int = 5
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int | None = None
    intermediate_size: int | None = None
    num_target_taps: int = 6
    block_size: int = 16
    sample_from_anchor: bool = False  # False = vLLM fill-in (1+K queries, K=block_size-1); True = anchor-first
    conv_kernel_size: int = 2
    conv_group_size: int = 64
    conv_start_layer: int = 1  # Default 1 (Layers 2..5); set 0 when loading checkpoints with conv on all 5 layers
    selector_top_k: int = 16
    selector_rank: int = 32
    lora_rank: int = 16
    lora_alpha: float = 16.0
    confidence_head_with_markov: bool = False  # --no-confidence-head-with-markov
    cold_start_init_logit: float = -2.2  # a_1 = sigmoid(-2.2) ~= 0.099 < 0.15 break-even => K=0 on Turn 1
    mask_token_id: int = 0
    embed_scale: float = 1.0
    logit_softcap: float | None = None
    rms_norm_eps: float = 1e-6
    use_rope: bool = True
    rope_theta: float = 1_000_000.0
    sliding_context_window: int = 512  # DFlash2 anchor-based sliding context window (512-1024)
    use_slot_pos_embed: bool = False  # Disabled when RoPE supplies exact positions

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = int(self.hidden_size * 2.5)
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                for h in range(min(self.num_attention_heads, self.hidden_size), 0, -1):
                    if self.hidden_size % h == 0:
                        self.num_attention_heads = h
                        break
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_attention_heads % self.num_key_value_heads != 0:
            self.num_key_value_heads = self.num_attention_heads
        if self.hidden_size % self.conv_group_size != 0:
            for g in range(min(self.conv_group_size, self.hidden_size), 0, -1):
                if self.hidden_size % g == 0:
                    self.conv_group_size = g
                    break

    @property
    def num_speculative_tokens(self) -> int:
        return self.block_size if self.sample_from_anchor else max(1, self.block_size - 1)

    @property
    def num_query_tokens(self) -> int:
        return self.num_speculative_tokens + (0 if self.sample_from_anchor else 1)

    @classmethod
    def from_target_metadata(
        cls,
        meta: TargetMetadata,
        *,
        block_size: int = 16,
        selector_top_k: int = 16,
        selector_rank: int = 32,
        lora_rank: int = 16,
        cold_start: bool = True,
    ) -> "UniSpecDFlash2Config":
        num_heads = max(1, min(16, meta.hidden_size // 64))
        if meta.hidden_size % num_heads != 0:
            num_heads = 4 if meta.hidden_size % 4 == 0 else 1
        num_kv = max(1, num_heads // 2) if num_heads % 2 == 0 else num_heads
        return cls(
            hidden_size=meta.hidden_size,
            vocab_size=meta.vocab_size,
            num_layers=5,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv,
            head_dim=meta.hidden_size // num_heads,
            num_target_taps=meta.num_taps,
            block_size=block_size,
            conv_kernel_size=2,
            conv_group_size=min(64, meta.hidden_size),
            conv_start_layer=1,
            selector_top_k=selector_top_k,
            selector_rank=selector_rank,
            lora_rank=lora_rank,
            confidence_head_with_markov=False,
            cold_start_init_logit=-2.2 if cold_start else 2.0,
            mask_token_id=meta.mask_token_id,
            embed_scale=meta.embed_scale,
            logit_softcap=meta.logit_softcap,
            use_rope=True,
            use_slot_pos_embed=cold_start,
        )

    def to_speculators_dict(self) -> dict[str, Any]:
        return {
            "speculator_type": "unispec_dflash2",
            "sample_from_anchor": self.sample_from_anchor,
            "num_query_tokens": self.num_query_tokens,
            "num_speculative_tokens": self.num_speculative_tokens,
            "dflash_config": asdict(self),
        }
