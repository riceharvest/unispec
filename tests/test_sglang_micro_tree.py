"""Tests for SGLang `[4-chain + 2-fork]` 1-Fork Micro-Tree drafting & tree attention mask."""

from __future__ import annotations

import torch

from unispec.engines.sglang_shim import SglangUniSpecShim
from unispec.runtime.core_1d_s2 import Core1DS2Config
from unispec.runtime.runtime import RuntimeConfig


class _TinyTok:
    def __init__(self) -> None:
        self._v = {f"w{i}": i for i in range(64)}
        self.vocab_size = 64
        self.eos_token_id = 0

    def __len__(self) -> int:
        return 64

    def get_vocab(self) -> dict[str, int]:
        return self._v

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return f"w{ids[0]}"


def test_sglang_micro_tree_mask_parents_and_fork_gating() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = RuntimeConfig(
        core=Core1DS2Config(d_u=64, n_layers=2, byte_head_dim=64, bridge_bottleneck=32, ema_warmup=1),
        max_slots=8,
        enable_cuda_graphs=False,
        use_native_cuda_batch=False,
        enable_online_training=False,
        dtype=torch.float32,
        device=dev,
    )
    shim = SglangUniSpecShim(cfg=cfg)
    shim.init_worker(_TinyTok(), hidden_dim=32)

    reqs = ["r0", "r1"]
    toks = torch.tensor([[5, 6], [7, 8]], dtype=torch.int32, device=dev)
    h = torch.randn(2, 32, device=dev)
    shim.verify_feedback(reqs, toks, captured_hidden=h)

    # 1. With fork_ratio=0.0, runner-up branch activates with distinct tok2 != tok1
    drafts, parents, mask = shim.draft_tree_batch(reqs, chain_len=4, fork_len=2, fork_ratio=0.0)
    assert drafts.shape == (2, 6)
    assert parents.tolist() == [-1, 0, 1, 2, -1, 4]
    assert mask.shape == (6, 6)
    # Main chain [0..3] never attends to fork [4..5], and fork [4..5] never attends to main [0..3]
    assert not bool(mask[:4, 4:].any().item())
    assert not bool(mask[4:, :4].any().item())
    assert bool(mask[3, :4].all().item())
    assert bool(mask[5, 4:6].all().item())
    # Runner-up root (col 4) is distinct from main root (col 0) whenever active
    for b in range(2):
        if drafts[b, 4].item() >= 0:
            assert drafts[b, 4].item() != drafts[b, 0].item()

    # 2. With fork_ratio=1.01, fork branch cleanly abstains (-1)
    drafts_no_fork, _, _ = shim.draft_tree_batch(reqs, chain_len=4, fork_len=2, fork_ratio=1.01)
    assert (drafts_no_fork[:, 4:] == -1).all()
