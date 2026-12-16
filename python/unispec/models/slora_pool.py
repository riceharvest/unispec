"""Paged S-LoRA / Punica Batched Tenant Adapter Pool (~344 KB BF16 per tenant) for `AF-Header`.

In `mode="cluster"`, thousands of tenant-isolated rank-8 LoRAs sit simultaneously in paged HBM
over the three 512-d Conv-SwiGLU blocks (`gate_proj` + `down_proj`, `172,032` params = `344 KB`
BF16 per tenant) while the shared `37.5 MB` universal `AFHeader` remains frozen read-only.
Heterogeneous mixed-tenant decode batches execute in ONE forward pass via Punica/S-LoRA
batched GEMM (`adapter_ids: Tensor[B]`, with `-1` selecting the shared base core).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from unispec.models.anchor_frame import ANCHOR_FRAME_DIM

try:  # Optional upstream vLLM Punica BGMV kernel when running inside a vLLM worker
    import vllm.lora.ops.triton_ops as _vllm_punica_ops  # type: ignore[import-not-found]

    HAS_VLLM_PUNICA = hasattr(_vllm_punica_ops, "bgmv_shrink") and hasattr(
        _vllm_punica_ops, "bgmv_expand"
    )
except Exception:
    _vllm_punica_ops = None
    HAS_VLLM_PUNICA = False


class TenantSLoRAPool:
    """Paged HBM pool holding `max_adapters` rank-`r` tenant LoRAs for `AFHeader` SwiGLU blocks."""

    def __init__(
        self,
        *,
        num_blocks: int = 3,
        dim: int = ANCHOR_FRAME_DIM,
        intermediate_size: int = 3072,
        rank: int = 8,
        alpha: float = 16.0,
        max_adapters: int = 256,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_blocks = num_blocks
        self.dim = dim
        self.intermediate_size = intermediate_size
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.max_adapters = max_adapters
        self.device = torch.device(device)
        self.dtype = dtype

        # Paged contiguous HBM adapter buffers:
        #   gate_proj (512 -> 3072): A [N, L, r, 512],  B [N, L, 3072, r]
        #   down_proj (3072 -> 512): A [N, L, r, 3072], B [N, L, 512, r]
        self.gate_A = torch.zeros(max_adapters, num_blocks, rank, dim, device=self.device, dtype=dtype)
        self.gate_B = torch.zeros(max_adapters, num_blocks, intermediate_size, rank, device=self.device, dtype=dtype)
        self.down_A = torch.zeros(max_adapters, num_blocks, rank, intermediate_size, device=self.device, dtype=dtype)
        self.down_B = torch.zeros(max_adapters, num_blocks, dim, rank, device=self.device, dtype=dtype)

        self._tenant_to_slot: dict[int, int] = {}
        self._free_slots: list[int] = list(range(max_adapters - 1, -1, -1))

    @property
    def params_per_tenant(self) -> int:
        per_block = (
            self.rank * self.dim
            + self.intermediate_size * self.rank
            + self.rank * self.intermediate_size
            + self.dim * self.rank
        )
        return self.num_blocks * per_block

    @property
    def bytes_per_tenant(self) -> int:
        elem = torch.empty((), dtype=self.dtype).element_size()
        return self.params_per_tenant * elem

    def allocate_tenant(self, tenant_id: int, *, init_std: float = 0.02) -> int:
        """Allocate a paged HBM slot for `tenant_id` (`A ~ N(0, init_std)`, `B = 0`)."""
        if tenant_id in self._tenant_to_slot:
            return self._tenant_to_slot[tenant_id]
        if not self._free_slots:
            raise RuntimeError(f"TenantSLoRAPool full (max_adapters={self.max_adapters})")
        slot = self._free_slots.pop()
        with torch.no_grad():
            self.gate_A[slot].normal_(0.0, init_std)
            self.gate_B[slot].zero_()
            self.down_A[slot].normal_(0.0, init_std)
            self.down_B[slot].zero_()
        self._tenant_to_slot[tenant_id] = slot
        return slot

    def evict_tenant(self, tenant_id: int) -> bool:
        slot = self._tenant_to_slot.pop(tenant_id, None)
        if slot is None:
            return False
        self._free_slots.append(slot)
        return True

    def get_slot(self, tenant_id: int) -> int:
        return self._tenant_to_slot.get(tenant_id, -1)

    def resolve_adapter_ids(self, tenant_ids: list[int]) -> torch.Tensor:
        return torch.tensor(
            [self.get_slot(tid) for tid in tenant_ids],
            dtype=torch.long,
            device=self.device,
        )

    def set_tenant_weights(
        self,
        tenant_id: int,
        *,
        gate_A: torch.Tensor,
        gate_B: torch.Tensor,
        down_A: torch.Tensor,
        down_B: torch.Tensor,
    ) -> int:
        slot = self.allocate_tenant(tenant_id)
        with torch.no_grad():
            self.gate_A[slot].copy_(gate_A.to(device=self.device, dtype=self.dtype))
            self.gate_B[slot].copy_(gate_B.to(device=self.device, dtype=self.dtype))
            self.down_A[slot].copy_(down_A.to(device=self.device, dtype=self.dtype))
            self.down_B[slot].copy_(down_B.to(device=self.device, dtype=self.dtype))
        return slot

    def save_tenant_adapter(self, tenant_id: int, path: str | Path) -> Path:
        slot = self._tenant_to_slot[tenant_id]
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".safetensors.tmp")
        save_safetensors(
            {
                "gate_A": self.gate_A[slot].detach().cpu().contiguous(),
                "gate_B": self.gate_B[slot].detach().cpu().contiguous(),
                "down_A": self.down_A[slot].detach().cpu().contiguous(),
                "down_B": self.down_B[slot].detach().cpu().contiguous(),
            },
            str(tmp),
        )
        tmp.replace(p)
        return p

    def hot_pull_tenant_adapter(self, tenant_id: int, path: str | Path) -> int:
        """Zero-downtime hot-pull of a ~344 KB tenant LoRA safetensors from local/object cache."""
        state = load_safetensors(str(path), device=str(self.device))
        return self.set_tenant_weights(
            tenant_id,
            gate_A=state["gate_A"],
            gate_B=state["gate_B"],
            down_A=state["down_A"],
            down_B=state["down_B"],
        )

    def apply_delta(
        self,
        x: torch.Tensor,            # [B, K, in_dim]
        *,
        block_idx: int,
        proj: str,                  # "gate" or "down"
        adapter_ids: torch.Tensor,  # [B] slot indices (-1 = base header, zero delta)
    ) -> torch.Tensor:
        """Batched Punica/S-LoRA BGMV delta for heterogeneous mixed-tenant decode batches.

        Returns `[B, K, out_dim]` delta to add to the base linear output.
        """
        B, K, _in_d = x.shape
        valid_mask = adapter_ids >= 0

        A_all = self.gate_A[:, block_idx] if proj == "gate" else self.down_A[:, block_idx]
        B_all = self.gate_B[:, block_idx] if proj == "gate" else self.down_B[:, block_idx]

        # Clamp -1 -> 0 for safe gather then zero out inactive batch rows via valid_mask.
        # 100% pure-GPU, zero `.item()` host sync, zero Python exception paths -> CUDA-graph safe!
        safe_ids = adapter_ids.clamp(min=0)
        A_sel = A_all[safe_ids]  # [B, r, in_dim]
        B_sel = B_all[safe_ids]  # [B, out_dim, r]

        x_dt = x.to(self.dtype)
        # Fused batched cuBLAS shrink + expand in a single GPU pass (zero host sync!)
        mid = torch.bmm(x_dt, A_sel.transpose(1, 2))  # [B, K, r]
        delta = torch.bmm(mid, B_sel.transpose(1, 2)) * self.scale  # [B, K, out_dim]
        delta = delta * valid_mask.to(delta.dtype).view(B, 1, 1)
        return delta.to(x.dtype)


def train_tenant_slora_adapter(
    frozen_header: nn.Module,
    bridge: Any,
    *,
    ring_h: torch.Tensor,          # [N, 8, 512]
    ring_e: torch.Tensor,          # [N, 8, 512]
    ring_blen: torch.Tensor,       # [N, 8]
    bonus_e: torch.Tensor,         # [N, 512]
    bonus_token_ids: torch.Tensor, # [N]
    future_toks: torch.Tensor,     # [N, K]
    top16_ids: torch.Tensor,       # [N, K, 16]
    top16_lps: torch.Tensor,       # [N, K, 16]
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 20,
    batch_size: int = 16,
    lr: float = 2e-3,
    save_path: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Offline spot-GPU tenant LoRA trainer: keeps the 37.5 MB `AFHeader` 100% frozen and
    trains ONLY a ~344 KB rank-8 tenant adapter (`gate_A/B`, `down_A/B`) for zero-downtime hot-pull."""
    from unispec.sidecar.losses import compute_composite_distillation_loss

    device = next(frozen_header.parameters()).device
    num_blocks = len(frozen_header.blocks)
    dim = frozen_header.cfg.dim
    inter = frozen_header.cfg.intermediate_size
    K = int(future_toks.shape[1])

    # Freeze base 37.5 MB universal header strictly read-only
    for p in frozen_header.parameters():
        p.requires_grad_(False)
    frozen_header.eval()

    pool = TenantSLoRAPool(
        num_blocks=num_blocks,
        dim=dim,
        intermediate_size=inter,
        rank=rank,
        alpha=alpha,
        max_adapters=1,
        device=device,
        dtype=torch.float32,
    )
    slot = pool.allocate_tenant(0)
    gate_A = nn.Parameter(pool.gate_A[slot].clone())
    gate_B = nn.Parameter(pool.gate_B[slot].clone())
    down_A = nn.Parameter(pool.down_A[slot].clone())
    down_B = nn.Parameter(pool.down_B[slot].clone())
    opt = torch.optim.AdamW([gate_A, gate_B, down_A, down_B], lr=lr, weight_decay=0.01)

    N = int(bonus_token_ids.shape[0])
    losses: list[float] = []
    for _ in range(steps):
        idx = torch.randint(0, N, (min(batch_size, N),), device=device)
        opt.zero_grad(set_to_none=True)
        # Bind live differentiable parameters into slot 0 for this training step
        pool.gate_A = gate_A.unsqueeze(0)
        pool.gate_B = gate_B.unsqueeze(0)
        pool.down_A = down_A.unsqueeze(0)
        pool.down_B = down_B.unsqueeze(0)
        a_ids = torch.zeros(idx.shape[0], dtype=torch.long, device=device)

        out = frozen_header(
            bridge,
            ring_h=ring_h[idx],
            ring_e=ring_e[idx],
            ring_blen=ring_blen[idx],
            bonus_e=bonus_e[idx],
            bonus_token_ids=bonus_token_ids[idx],
            num_steps=K,
            return_full_logits=True,
            adapter_ids=a_ids,
            slora_pool=pool,
            mode="cluster",
        )
        bd = compute_composite_distillation_loss(
            draft_unary_logits=out.unary_logits,
            edge_scores=out.edge_scores,
            candidate_ids=out.candidate_ids,
            confidence_logits=out.confidence_logits,
            sts_temperature=frozen_header.confidence_head.sts_temperature,
            target_token_ids=future_toks[idx],
            target_top16_ids=top16_ids[idx],
            target_top16_logprobs=top16_lps[idx],
            draft_tokens=out.draft_tokens,
        )
        bd.total.backward()
        torch.nn.utils.clip_grad_norm_([gate_A, gate_B, down_A, down_B], 1.0)
        opt.step()
        losses.append(float(bd.total.detach().item()))

    state = {
        "gate_A": gate_A.detach().to(torch.bfloat16).cpu().contiguous(),
        "gate_B": gate_B.detach().to(torch.bfloat16).cpu().contiguous(),
        "down_A": down_A.detach().to(torch.bfloat16).cpu().contiguous(),
        "down_B": down_B.detach().to(torch.bfloat16).cpu().contiguous(),
    }
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".safetensors.tmp")
        save_safetensors(state, str(tmp))
        tmp.replace(p)
    return state, losses
