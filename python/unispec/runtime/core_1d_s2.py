"""Zero-Weight, Zero-Sync `Core1DS2` (`6L x 512d` Flat Recurrent + GPU Byte Trie + LoRA Bridge).

All hot-path operations (`advance_state_tokens`, `rollout_k_steps`, `GpuVocabByteTrie.decode_batch_gpu`,
`OpaqueFeatureBridge.forward` & `update_ema`) are 100% pure-GPU tensor ops with ZERO `.item()` /
host-device synchronizations and 100% CUDA-graph compatibility (`torch.cuda.set_sync_debug_mode("error")`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

from .vocab_bytes import CANONICAL_EOS_SENTINEL

BYTE_VOCAB: int = 258  # 0..255 raw UTF-8 bytes, 256 = EOT_BYTE, 257 = EOS_BYTE
EOT_BYTE: int = 256
EOS_BYTE: int = 257


if _HAS_TRITON:
    @triton.jit
    def _trie_lookup_kernel(
        nodes_ptr,
        bytes_ptr,
        keys_ptr,
        vals_ptr,
        out_nxt_ptr,
        out_found_ptr,
        hash_mask: tl.constexpr,
        MAX_PROBE: tl.constexpr,
        B,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        m = idx < B
        u = tl.load(nodes_ptr + idx, mask=m, other=0).to(tl.int64)
        b = tl.load(bytes_ptr + idx, mask=m, other=0).to(tl.int64)
        b = tl.maximum(tl.minimum(b, 255), 0)
        key = (u << 8) | b
        slot = ((key * 2654435761) >> 4) & hash_mask
        found = tl.zeros([BLOCK], dtype=tl.int1)
        nxt = tl.zeros([BLOCK], dtype=tl.int32)
        done = ~m
        # Open-addressed linear probe in registers (average 1.2 probes, 1 single kernel launch!)
        for _ in range(MAX_PROBE):
            k_at = tl.load(keys_ptr + slot, mask=~done, other=-1)
            hit = (~done) & (k_at == key)
            empty = (~done) & (k_at == -1)
            v_at = tl.load(vals_ptr + slot, mask=hit, other=0)
            nxt = tl.where(hit, v_at, nxt)
            found = found | hit
            done = done | hit | empty
            slot = (slot + 1) & hash_mask
        tl.store(out_nxt_ptr + idx, nxt, mask=m)
        tl.store(out_found_ptr + idx, found, mask=m)

    @triton.jit
    def _trie_mask_logits_kernel(
        logits_ptr,
        nodes_ptr,
        child_bits_ptr,
        trie_tok_ptr,
        out_bnext_ptr,
        has_eos: tl.constexpr,
        stride_l: tl.constexpr,
        B,
    ):
        """1-kernel fused bitmask-unpack + EOT/EOS mask + argmax over 258 byte logits (replaces 11 kernels!)."""
        row = tl.program_id(0)
        if row >= B:
            return
        u = tl.load(nodes_ptr + row).to(tl.int64)
        offs = tl.arange(0, 512)
        in_256 = offs < 256
        in_258 = offs < 258
        val = tl.load(logits_ptr + row * stride_l + offs, mask=in_258, other=-1.0e9).to(tl.float32)

        # Unpack 4 x int64 child bitmask for byte 0..255
        word_idx = (offs >> 6) & 3
        bit_idx = offs & 63
        w = tl.load(child_bits_ptr + u * 4 + word_idx, mask=in_256, other=0)
        valid_b = ((w >> bit_idx) & 1) != 0

        tok_u = tl.load(trie_tok_ptr + u)
        valid_eot = (offs == 256) & (tok_u >= 0)
        valid_eos = (offs == 257) & (u == 0) & (has_eos != 0)
        legal = (in_256 & valid_b) | valid_eot | valid_eos
        masked_val = tl.where(legal, val, -1.0e9)
        best_b = tl.argmax(masked_val, axis=0)
        tl.store(out_bnext_ptr + row, best_b.to(tl.int64))

    @triton.jit
    def _trie_step_fused_kernel(
        logits_ptr,
        nodes_ptr,
        done_ptr,
        best_tok_ptr,
        b_in_ptr,
        child_bits_ptr,
        trie_tok_ptr,
        keys_ptr,
        vals_ptr,
        primary_eos_id: tl.constexpr,
        hash_mask: tl.constexpr,
        MAX_PROBE: tl.constexpr,
        stride_l: tl.constexpr,
        B,
    ):
        """1-kernel fused trie walk step: bitmask + argmax + EOT/EOS + Knuth hash probe + in-place state update.

        Replaces 22 separate PyTorch/Triton kernels per byte step with 1 single warp-level kernel!
        """
        row = tl.program_id(0)
        if row >= B:
            return
        is_done = tl.load(done_ptr + row)
        if is_done != 0:
            return
        u = tl.load(nodes_ptr + row).to(tl.int64)
        offs = tl.arange(0, 512)
        in_256 = offs < 256
        in_258 = offs < 258
        val = tl.load(logits_ptr + row * stride_l + offs, mask=in_258, other=-1.0e9).to(tl.float32)

        word_idx = (offs >> 6) & 3
        bit_idx = offs & 63
        w = tl.load(child_bits_ptr + u * 4 + word_idx, mask=in_256, other=0)
        valid_b = ((w >> bit_idx) & 1) != 0

        tok_u = tl.load(trie_tok_ptr + u)
        valid_eot = (offs == 256) & (tok_u >= 0)
        valid_eos = (offs == 257) & (u == 0) & (primary_eos_id >= 0)
        legal = (in_256 & valid_b) | valid_eot | valid_eos
        masked_val = tl.where(legal, val, -1.0e9)
        best_b = tl.argmax(masked_val, axis=0).to(tl.int64)

        if best_b == 257:
            if (u == 0) & (primary_eos_id >= 0):
                tl.store(best_tok_ptr + row, tl.full([], primary_eos_id, dtype=tl.int32))
            tl.store(done_ptr + row, tl.full([], 1, dtype=tl.int8))
            return
        if best_b == 256:
            if tok_u >= 0:
                tl.store(best_tok_ptr + row, tok_u)
            tl.store(done_ptr + row, tl.full([], 1, dtype=tl.int8))
            return

        # Open-addressed Knuth hash table probe in registers
        key = (u << 8) | best_b
        slot = ((key * 2654435761) >> 4) & hash_mask
        found = tl.full([], 0, dtype=tl.int1)
        nxt = tl.full([], 0, dtype=tl.int32)
        stop = tl.full([], 0, dtype=tl.int1)
        for _ in range(MAX_PROBE):
            k_at = tl.load(keys_ptr + slot, mask=~stop, other=-1)
            hit = (~stop) & (k_at == key)
            empty = (~stop) & (k_at == -1)
            v_at = tl.load(vals_ptr + slot, mask=hit, other=0)
            nxt = tl.where(hit, v_at, nxt)
            found = found | hit
            stop = stop | hit | empty
            slot = (slot + 1) & hash_mask

        if found:
            tl.store(nodes_ptr + row, nxt)
            nxt_tok = tl.load(trie_tok_ptr + nxt)
            if nxt_tok >= 0:
                tl.store(best_tok_ptr + row, nxt_tok)
            tl.store(b_in_ptr + row, best_b)
        else:
            tl.store(done_ptr + row, tl.full([], 1, dtype=tl.int8))

    @triton.jit
    def _gru_gates_fused_kernel(
        gi_ptr,
        gh_ptr,
        h_ptr,
        out_h_ptr,
        mask_ptr,
        out_masked_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_MASK: tl.constexpr,
        B,
    ):
        """1-kernel fused GRU gate arithmetic (+ optional valid-row mask) replacing 10 PyTorch ops!"""
        row = tl.program_id(0)
        if row >= B:
            return
        offs = tl.arange(0, BLOCK_D)
        m = offs < D
        base3 = row * (3 * D)
        base1 = row * D

        ir = tl.load(gi_ptr + base3 + offs, mask=m, other=0.0).to(tl.float32)
        iz = tl.load(gi_ptr + base3 + D + offs, mask=m, other=0.0).to(tl.float32)
        in_ = tl.load(gi_ptr + base3 + 2 * D + offs, mask=m, other=0.0).to(tl.float32)

        hr = tl.load(gh_ptr + base3 + offs, mask=m, other=0.0).to(tl.float32)
        hz = tl.load(gh_ptr + base3 + D + offs, mask=m, other=0.0).to(tl.float32)
        hn = tl.load(gh_ptr + base3 + 2 * D + offs, mask=m, other=0.0).to(tl.float32)

        h0 = tl.load(h_ptr + base1 + offs, mask=m, other=0.0).to(tl.float32)

        r = tl.sigmoid(ir + hr)
        z = tl.sigmoid(iz + hz)
        # tanh(x) = 2 * sigmoid(2x) - 1
        u_n = in_ + r * hn
        n = 2.0 * tl.sigmoid(2.0 * u_n) - 1.0
        h_new = n + z * (h0 - n)
        tl.store(out_h_ptr + base1 + offs, h_new.to(out_h_ptr.dtype.element_ty), mask=m)
        if HAS_MASK != 0:
            v = tl.load(mask_ptr + row) != 0
            h_m = tl.where(v, h_new, h0)
            tl.store(out_masked_ptr + base1 + offs, h_m.to(out_masked_ptr.dtype.element_ty), mask=m)


def _fused_gru_step(
    gi: torch.Tensor,
    gh: torch.Tensor,
    h0: torch.Tensor,
    v_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused Triton GRU gates (returns `(h_new, h_masked)`), falling back cleanly on CPU."""
    if _HAS_TRITON and gi.is_cuda:
        B, D = h0.shape
        BLOCK_D = 1 << (D - 1).bit_length()
        h_new = torch.empty_like(h0)
        if v_mask is not None:
            h_m = torch.empty_like(h0)
            vm_i8 = v_mask.to(torch.int8).contiguous()
            _gru_gates_fused_kernel[(B,)](
                gi.contiguous(),
                gh.contiguous(),
                h0.contiguous(),
                h_new,
                vm_i8,
                h_m,
                D=D,
                BLOCK_D=BLOCK_D,
                HAS_MASK=1,
                B=B,
            )
            return h_new, h_m
        _gru_gates_fused_kernel[(B,)](
            gi.contiguous(),
            gh.contiguous(),
            h0.contiguous(),
            h_new,
            h_new,
            h_new,
            D=D,
            BLOCK_D=BLOCK_D,
            HAS_MASK=0,
            B=B,
        )
        return h_new, h_new
    i_r, i_z, i_n = gi.chunk(3, dim=-1)
    h_r, h_z, h_n = gh.chunk(3, dim=-1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    h_new = n + z * (h0 - n)
    if v_mask is not None:
        return h_new, torch.where(v_mask.unsqueeze(-1), h_new, h0)
    return h_new, h_new


class _Fp8WeightPack:
    """L2-resident `float8_e4m3fn` frozen linear weight cache for Ada/Hopper/Blackwell (`cc >= 8.9`)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        # weight: [out, in] -> store col-major [in, out] for torch._scaled_mm
        wf = weight.detach().float()
        amax = wf.abs().amax().clamp(min=1e-6)
        scale = (amax / 448.0).to(device=weight.device, dtype=torch.float32).reshape(1)
        wq = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # torch._scaled_mm requires mat2 to be column-major (stride(0) == 1)
        self.w_t = wq.t()  # [in, out], col-major because wq is row-major [out, in]!
        self.scale_w = scale
        self.bias = bias.detach() if bias is not None else None

    def linear(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        M, K = x2.shape
        # Pad M to multiple of 16 for universal Tensor-Core FP8 _scaled_mm compatibility
        pad_m = (16 - (M % 16)) % 16
        if pad_m > 0:
            x_in = F.pad(x2, (0, 0, 0, pad_m))
        else:
            x_in = x2
        amax = x_in.abs().amax().float().clamp(min=1e-6)
        scale_x = (amax / 448.0).reshape(1)
        xq = (x_in.float() / scale_x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            xq,
            self.w_t,
            scale_a=scale_x,
            scale_b=self.scale_w,
            out_dtype=x.dtype,
            bias=self.bias.to(x.dtype) if self.bias is not None else None,
        )
        if pad_m > 0:
            out = out[:M]
        return out.reshape(*orig_shape[:-1], out.shape[-1])


# ---------------------------------------------------------------------------
# GPU-Resident Flat VocabByteTrie (depth=32, walk<=16, ZERO host sync)
# ---------------------------------------------------------------------------


class GpuVocabByteTrie:
    """Zero-sync GPU byte trie built purely from `vocab_bytes` (`max_trie_depth = 32`).

    Uses:
      - `trie_tok: int32[N_nodes]` (`-1` if intermediate, else `token_id`)
      - `trie_child_bits: int64[N_nodes, 4]` (exact 256-bit valid child mask per node)
      - Open-addressed GPU hash table `edge_keys: int64[M]`, `edge_vals: int32[M]`
        where `key = (node_id << 8) | byte_val` (load factor <= 0.33, bounded probe depth)
      - `vocab_byte_ids: int16[V, max_walk_steps]` & `vocab_byte_lens: int16[V]` for
        vectorized `top16` `byte_sequence_nll` in `AsyncAdapterTrainer`.
    """

    def __init__(
        self,
        vocab_bytes: Sequence[bytes],
        eos_token_ids: Sequence[int] = (),
        *,
        max_trie_depth: int = 32,
        max_walk_steps: int = 16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.vocab_size = len(vocab_bytes)
        self.max_trie_depth = int(max_trie_depth)
        self.max_walk_steps = int(max_walk_steps)
        self.device = torch.device(device)
        self.primary_eos_id = int(eos_token_ids[0]) if eos_token_ids else -1

        # Build trie on CPU once at mount (~15-30ms)
        children: list[dict[int, int]] = [{}]
        tok_ids: list[int] = [-1]
        num_edges = 0

        v_b_ids = torch.full((self.vocab_size, self.max_walk_steps), BYTE_VOCAB, dtype=torch.int16)
        v_b_lens = torch.zeros(self.vocab_size, dtype=torch.int16)

        for tid, raw in enumerate(vocab_bytes):
            if raw == CANONICAL_EOS_SENTINEL:
                v_b_ids[tid, 0] = EOS_BYTE
                v_b_lens[tid] = 1
                continue
            if not raw or raw.startswith(b"\xff<"):
                # Special/non-text token: 0 bytes so byte_sequence_nll cleanly skips/EOTs
                continue
            trunc_w = raw[: self.max_walk_steps]
            v_b_ids[tid, : len(trunc_w)] = torch.tensor(list(trunc_w), dtype=torch.int16)
            v_b_lens[tid] = len(trunc_w)

            # Insert up to max_trie_depth = 32 bytes (eliminates long SentencePiece prefix collisions)
            node = 0
            for b in raw[: self.max_trie_depth]:
                nxt = children[node].get(b)
                if nxt is None:
                    nxt = len(children)
                    children[node][b] = nxt
                    children.append({})
                    tok_ids.append(-1)
                    num_edges += 1
                node = nxt
            if tok_ids[node] < 0:
                tok_ids[node] = int(tid)

        n_nodes = len(children)
        self.num_nodes = n_nodes
        self.num_edges = num_edges

        # Pack 256-bit child masks as 4 x uint64 (stored in int64 tensor for universal PyTorch bitwise ops)
        # Note: use bit shifts 0..63 via unsigned python int -> signed int64 conversion
        child_bits = torch.zeros((n_nodes, 4), dtype=torch.int64)
        for u, ch_map in enumerate(children):
            w0 = w1 = w2 = w3 = 0
            for b in ch_map.keys():
                q = b >> 6
                bit = 1 << (b & 63)
                if q == 0:
                    w0 |= bit
                elif q == 1:
                    w1 |= bit
                elif q == 2:
                    w2 |= bit
                else:
                    w3 |= bit
            for qi, w in enumerate((w0, w1, w2, w3)):
                if w >= (1 << 63):
                    w -= 1 << 64
                child_bits[u, qi] = w

        # Build open-addressed GPU hash table with load factor <= 0.33
        cap = 256
        while cap < max(256, num_edges * 3):
            cap <<= 1
        mask = cap - 1
        edge_keys = torch.full((cap,), -1, dtype=torch.int64)
        edge_vals = torch.zeros((cap,), dtype=torch.int32)
        max_probe = 1
        for u, ch_map in enumerate(children):
            for b, v in ch_map.items():
                key = (u << 8) | b
                # Fast Knuth multiplicative hash
                slot = ((key * 2654435761) >> 4) & mask
                probe = 1
                while edge_keys[slot].item() != -1:
                    slot = (slot + 1) & mask
                    probe += 1
                edge_keys[slot] = key
                edge_vals[slot] = v
                if probe > max_probe:
                    max_probe = probe

        self.hash_mask = int(mask)
        self.max_probe = int(max_probe)
        self.trie_tok = torch.tensor(tok_ids, dtype=torch.int32, device=self.device)
        self.trie_child_bits = child_bits.to(self.device)
        self.edge_keys = edge_keys.to(self.device)
        self.edge_vals = edge_vals.to(self.device)
        self.vocab_byte_ids = v_b_ids.to(self.device)
        self.vocab_byte_lens = v_b_lens.to(self.device)

        # Precomputed bit-unpack shifts [64] for zero-sync GPU mask unpacking
        self._bit_shifts = torch.arange(64, dtype=torch.int64, device=self.device)
        self._has_eos_flag = torch.tensor(self.primary_eos_id >= 0, dtype=torch.bool, device=self.device)

    def valid_next_mask_batch(self, nodes: torch.Tensor) -> torch.Tensor:
        """Zero-sync GPU computation of `[B, BYTE_VOCAB]` legal next-byte mask for `[B]` node IDs."""
        B = nodes.shape[0]
        bits = self.trie_child_bits[nodes]  # [B, 4] int64
        # Unpack 4 x 64 bits -> [B, 4, 64] -> [B, 256] bool
        unpacked = ((bits.unsqueeze(-1) >> self._bit_shifts.view(1, 1, 64)) & 1) != 0
        mask = torch.zeros((B, BYTE_VOCAB), dtype=torch.bool, device=nodes.device)
        mask[:, :256] = unpacked.view(B, 256)
        # EOT competes directly against valid child bytes iff trie_tok[node] >= 0
        mask[:, EOT_BYTE] = self.trie_tok[nodes] >= 0
        mask[:, EOS_BYTE] = (nodes == 0) & self._has_eos_flag
        return mask

    def lookup_edge_batch(self, nodes: torch.Tensor, byte_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-sync O(1) GPU trie transition `(nodes[B], byte_ids[B]) -> (next_nodes[B], found[B])`."""
        if _HAS_TRITON and nodes.is_cuda:
            B = int(nodes.shape[0])
            nxt = torch.empty_like(nodes, dtype=torch.int32)
            found = torch.empty_like(nodes, dtype=torch.bool)
            BLOCK = 64
            grid = ((B + BLOCK - 1) // BLOCK,)
            _trie_lookup_kernel[grid](
                nodes,
                byte_ids,
                self.edge_keys,
                self.edge_vals,
                nxt,
                found,
                hash_mask=self.hash_mask,
                MAX_PROBE=max(1, self.max_probe),
                B=B,
                BLOCK=BLOCK,
            )
            return nxt, found
        keys = (nodes.to(torch.int64) << 8) | byte_ids.to(torch.int64).clamp(0, 255)
        slot = ((keys * 2654435761) >> 4) & self.hash_mask
        found = torch.zeros_like(nodes, dtype=torch.bool)
        nxt = torch.zeros_like(nodes, dtype=torch.int32)
        for p in range(self.max_probe):
            s = (slot + p) & self.hash_mask
            hit = (~found) & (self.edge_keys[s] == keys)
            nxt = torch.where(hit, self.edge_vals[s], nxt)
            found = found | hit
        return nxt, found


# ---------------------------------------------------------------------------
# OpaqueFeatureBridge (Zero-Sync, LoRA alpha/r = 0.0625, ema_count >= 256 latch)
# ---------------------------------------------------------------------------


class OpaqueFeatureBridge(nn.Module):
    """Zero-assumption, zero-sync bridge from any opaque target activation `h` into `R^{K x d_u}`.

    - `nan_to_num` + `clamp(-1e4, 1e4)`
    - Running per-channel EMA standardization updated strictly on verified generation-frontier states
    - Parameterless `RMSNorm` -> `fc1` (orthogonal `1/sqrt(D)`) -> `SiLU` -> `fc2` (zeros init)
    - Scaled by LoRA `alpha / r = 16 / 256 = 0.0625` so Adam step 1 cannot overpower `E_phi(tok)`
    - Non-trainable GPU tensor mask `(ema_count >= ema_warmup)` (zero `.item()` host sync!)
    """

    def __init__(
        self,
        target_dim: int,
        d_u: int,
        *,
        k_horizons: int = 5,
        bottleneck: int = 256,
        lora_alpha: float = 16.0,
        ema_warmup: int = 256,
        ema_momentum: float = 0.02,
    ) -> None:
        super().__init__()
        self.target_dim = int(target_dim)
        self.d_u = int(d_u)
        self.k_horizons = max(1, int(k_horizons))
        self.bottleneck = int(bottleneck)
        self.scale = float(lora_alpha) / float(max(1, self.bottleneck))  # 16 / 256 = 0.0625
        self.ema_warmup = max(0, int(ema_warmup))
        self.ema_momentum = float(ema_momentum)

        self.register_buffer("ema_mu", torch.zeros(self.target_dim, dtype=torch.float32))
        self.register_buffer("ema_var", torch.ones(self.target_dim, dtype=torch.float32))
        self.register_buffer("ema_count", torch.zeros(1, dtype=torch.long))

        self.fc1 = nn.Linear(self.target_dim, self.bottleneck, bias=False)
        self.fc2 = nn.Linear(self.bottleneck, self.k_horizons * self.d_u, bias=False)
        nn.init.orthogonal_(self.fc1.weight, gain=1.0 / math.sqrt(max(1, self.target_dim)))
        nn.init.zeros_(self.fc2.weight)

    @torch.no_grad()
    def update_ema(self, h_raw: torch.Tensor, valid_mask: torch.Tensor | None = None) -> None:
        """100% zero-sync GPU in-place EMA update (supports masked padded rows inside CUDA graphs)."""
        hf = torch.nan_to_num(h_raw.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        if hf.ndim == 1:
            hf = hf.unsqueeze(0)
        n_rows = hf.shape[0]
        if n_rows == 0:
            return
        if valid_mask is None:
            batch_mean = hf.mean(dim=0)
            batch_var = (hf - batch_mean).pow(2).mean(dim=0)
            n_f = torch.tensor(float(n_rows), device=hf.device, dtype=torch.float32)
            n_l = torch.tensor(int(n_rows), device=hf.device, dtype=torch.long)
            has_any = torch.tensor(True, device=hf.device, dtype=torch.bool)
        else:
            vm = valid_mask.to(device=hf.device, dtype=torch.float32).reshape(n_rows, 1)
            n_f = vm.sum()
            has_any = n_f > 0.0
            denom = n_f.clamp(min=1.0)
            batch_mean = (hf * vm).sum(dim=0) / denom
            batch_var = ((hf - batch_mean).pow(2) * vm).sum(dim=0) / denom
            n_l = n_f.to(torch.long)
        c_f = self.ema_count.to(torch.float32)
        m_warm = (n_f / (c_f + n_f).clamp(min=1.0)).clamp(max=1.0)
        m_steady = torch.full_like(m_warm, self.ema_momentum)
        m = torch.where(self.ema_count >= 50, m_steady, m_warm).squeeze(0)
        m = torch.where(has_any, m, torch.zeros_like(m))
        self.ema_mu.mul_(1.0 - m).add_(batch_mean * m)
        diff = batch_mean - self.ema_mu
        self.ema_var.mul_(1.0 - m).add_((batch_var + diff * diff) * m)
        self.ema_count.add_(n_l)

    def normalize(self, h_raw: torch.Tensor) -> torch.Tensor:
        hf = torch.nan_to_num(h_raw.float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        std = self.ema_var.clamp(min=1e-6).sqrt() + 1e-4
        h_std = (hf - self.ema_mu) / std
        return F.rms_norm(h_std, (h_std.shape[-1],))

    def project_ctx(self, h_raw: torch.Tensor) -> torch.Tensor:
        """Project opaque target hidden state `h` -> `[..., bottleneck]` for the `W_h = 32` context ring."""
        hn = self.normalize(h_raw).to(dtype=self.fc1.weight.dtype)
        return F.silu(self.fc1(hn))

    def forward(self, h_raw: torch.Tensor | None) -> torch.Tensor | None:
        if h_raw is None:
            return None
        hn = self.normalize(h_raw).to(dtype=self.fc1.weight.dtype)
        y = self.fc2(F.silu(self.fc1(hn))) * self.scale
        gate = (self.ema_count >= self.ema_warmup).to(dtype=y.dtype)
        y = y * gate
        return y.view(*y.shape[:-1], self.k_horizons, self.d_u)


class OpaqueContextBridge(nn.Module):
    """`W_h = 32` Opaque Target-Hidden Cross-Attention Bridge (`~12 µs`, `4 MB` L2 ring, zero target weights).

    Reads the last `W_h = 32` projected target activations `u_{t-32..t-1}` (including tail-32 prompt
    prefill hidden states) via a single 4-head cross-attention step per draft horizon.
    Zero-initialized `o_proj` guarantees bit-exact v1.0 Day-0 equivalence before online adaptation.
    """

    def __init__(
        self,
        d_u: int,
        ctx_dim: int = 256,
        *,
        n_heads: int = 4,
        window: int = 32,
        scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.ctx_dim = int(ctx_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.ctx_dim // self.n_heads
        assert self.head_dim * self.n_heads == self.ctx_dim
        self.window = int(window)
        self.scale = float(scale)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.d_u, self.ctx_dim, bias=False)
        self.v_proj = nn.Linear(self.ctx_dim, self.ctx_dim, bias=False)
        self.o_proj = nn.Linear(self.ctx_dim, self.d_u, bias=False)
        nn.init.orthogonal_(self.q_proj.weight, gain=1.0 / math.sqrt(max(1, self.d_u)))
        nn.init.orthogonal_(self.v_proj.weight, gain=1.0 / math.sqrt(max(1, self.ctx_dim)))
        nn.init.zeros_(self.o_proj.weight)
        self.register_buffer("_w_idx", torch.arange(self.window, dtype=torch.int32).view(1, 1, 1, self.window), persistent=False)

    def forward(
        self,
        z_step: torch.Tensor,          # [..., d_u]
        ctx_ring: torch.Tensor | None, # [..., W, ctx_dim]
        ctx_len: torch.Tensor | None,  # [...] int32
        *,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ctx_ring is None or ctx_len is None:
            return torch.zeros_like(z_step)
        orig_shape = z_step.shape
        z2 = z_step.reshape(-1, self.d_u)
        B = z2.shape[0]
        W = ctx_ring.shape[-2]
        ring = ctx_ring.reshape(B, W, self.ctx_dim).to(dtype=self.q_proj.weight.dtype)
        clen = ctx_len.reshape(B).to(device=z2.device, dtype=torch.int32)

        q = self.q_proj(z2.to(dtype=self.q_proj.weight.dtype)).view(B, self.n_heads, 1, self.head_dim)
        k = ring.view(B, W, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(ring).view(B, W, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)).float() * self.inv_sqrt_d  # [B, H, 1, W]
        w_idx = self._w_idx[..., :W].to(device=z2.device)
        valid_pos = w_idx < clen.view(B, 1, 1, 1)
        # Keep index 0 unmasked when clen == 0 so softmax never produces NaN, then zero out via has_ctx
        safe_mask = valid_pos | (w_idx == 0)
        scores = scores.masked_fill(~safe_mask, -1.0e4)
        attn = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, self.ctx_dim)
        out = self.o_proj(ctx) * self.scale
        has_ctx = (clen > 0).view(B, 1).to(dtype=out.dtype)
        out = out * has_ctx
        if gate is not None:
            out = out * gate.to(dtype=out.dtype)
        return out.view(orig_shape).to(dtype=z_step.dtype)


# ---------------------------------------------------------------------------
# Byte-Compositional Token Encoder E_phi (materialized to FP8/BF16 at mount)
# ---------------------------------------------------------------------------


class ByteCompositionalEncoder(nn.Module):
    def __init__(self, d_u: int = 512, max_bytes: int = 16) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.max_bytes = int(max_bytes)
        self.byte_emb = nn.Embedding(BYTE_VOCAB + 1, self.d_u, padding_idx=BYTE_VOCAB)
        self.pos_emb = nn.Embedding(self.max_bytes, self.d_u)
        self.conv = nn.Conv1d(self.d_u, self.d_u, kernel_size=3, padding=1, groups=4, bias=False)
        self.norm = nn.RMSNorm(self.d_u)
        self.proj = nn.Linear(self.d_u, self.d_u, bias=False)

    def encode_padded(self, byte_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        N, L = byte_ids.shape
        pos = torch.arange(L, device=byte_ids.device).unsqueeze(0)
        x = self.byte_emb(byte_ids) + self.pos_emb(pos)
        mask = (pos < lengths.unsqueeze(1)).unsqueeze(-1).to(dtype=x.dtype)
        x = x * mask
        x = x + F.silu(self.conv(x.transpose(1, 2)).transpose(1, 2)) * mask
        pooled = x.sum(dim=1) / lengths.clamp(min=1).unsqueeze(1).to(dtype=x.dtype)
        return self.proj(self.norm(pooled))

    @torch.no_grad()
    def materialize_vocab_fp8(
        self,
        vocab_bytes: Sequence[bytes],
        *,
        device: torch.device,
        use_fp8: bool = True,
        batch_size: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize `[V, d_u]` once at `mount()` (~18ms GPU). Returns `(E_q, E_scale | None)`."""
        V = len(vocab_bytes)
        L = self.max_bytes
        ids = torch.full((V, L), BYTE_VOCAB, dtype=torch.long)
        lens = torch.ones(V, dtype=torch.long)
        for v, raw in enumerate(vocab_bytes):
            if raw == CANONICAL_EOS_SENTINEL:
                ids[v, 0] = EOS_BYTE
                lens[v] = 1
            elif raw:
                trunc = raw[:L]
                ids[v, : len(trunc)] = torch.tensor(list(trunc), dtype=torch.long)
                lens[v] = len(trunc)
        out = torch.empty((V, self.d_u), device=device, dtype=self.proj.weight.dtype)
        for s in range(0, V, batch_size):
            e = min(V, s + batch_size)
            out[s:e] = self.encode_padded(ids[s:e].to(device), lens[s:e].to(device))
        if use_fp8 and hasattr(torch, "float8_e4m3fn"):
            of = out.float()
            scale = (of.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0)
            q = (of / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            return q, scale.squeeze(-1).to(dtype=out.dtype).contiguous()
        return out.contiguous(), None


# ---------------------------------------------------------------------------
# S2 Flat O(1) Recurrent Backbone (6L x 512d, zero KV cache)
# ---------------------------------------------------------------------------


class _FlatGatedRecurrentBlock(nn.Module):
    def __init__(self, d_u: int, mlp_ratio: int = 3) -> None:
        super().__init__()
        self.n1 = nn.RMSNorm(d_u)
        self.gru = nn.GRU(d_u, d_u, batch_first=True)
        self.n2 = nn.RMSNorm(d_u)
        inter = d_u * mlp_ratio
        self.w13 = nn.Linear(d_u, 2 * inter, bias=False)
        self.w2 = nn.Linear(inter, d_u, bias=False)
        self._fp8_ih: _Fp8WeightPack | None = None
        self._fp8_hh: _Fp8WeightPack | None = None
        self._fp8_w13: _Fp8WeightPack | None = None
        self._fp8_w2: _Fp8WeightPack | None = None

    def build_fp8_cache(self) -> None:
        self._fp8_ih = _Fp8WeightPack(self.gru.weight_ih_l0, self.gru.bias_ih_l0)
        self._fp8_hh = _Fp8WeightPack(self.gru.weight_hh_l0, self.gru.bias_hh_l0)
        self._fp8_w13 = _Fp8WeightPack(self.w13.weight, None)
        self._fp8_w2 = _Fp8WeightPack(self.w2.weight, None)

    def _lin_ih(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_ih is not None:
            return self._fp8_ih.linear(x)
        return F.linear(x, self.gru.weight_ih_l0, self.gru.bias_ih_l0)

    def _lin_hh(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_hh is not None:
            return self._fp8_hh.linear(x)
        return F.linear(x, self.gru.weight_hh_l0, self.gru.bias_hh_l0)

    def _lin_w13(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_w13 is not None:
            return self._fp8_w13.linear(x)
        return self.w13(x)

    def _lin_w2(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_w2 is not None:
            return self._fp8_w2.linear(x)
        return self.w2(x)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nx = self.n1(x)
        if nx.shape[1] == 1:
            # Fast single-step GRU via FP8/BF16 linear + 1-kernel fused Triton gates
            x1 = nx[:, 0, :]
            h0 = h_prev[0]
            gi = self._lin_ih(x1)
            gh = self._lin_hh(h0)
            h_new, _ = _fused_gru_step(gi, gh, h0)
            x = x + h_new.unsqueeze(1)
            h_next = h_new.unsqueeze(0)
        else:
            y, h_next = self.gru(nx, h_prev)
            x = x + y
        g, u = self._lin_w13(self.n2(x)).chunk(2, dim=-1)
        x = x + self._lin_w2(F.silu(g) * u)
        return x, h_next


class FlatRecurrentBackbone(nn.Module):
    def __init__(self, d_u: int = 512, n_layers: int = 6) -> None:
        super().__init__()
        self.d_u = int(d_u)
        self.n_layers = int(n_layers)
        self.blocks = nn.ModuleList([_FlatGatedRecurrentBlock(self.d_u) for _ in range(self.n_layers)])
        self.out_norm = nn.RMSNorm(self.d_u)

    def forward(
        self,
        x: torch.Tensor,      # [B, T, d_u]
        state: torch.Tensor,  # [B, n_layers, d_u]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_out = []
        for idx, blk in enumerate(self.blocks):
            h_in = state[:, idx, :].unsqueeze(0).contiguous()  # [1, B, d_u]
            x, h_next = blk(x, h_in)
            h_out.append(h_next.squeeze(0))
        return self.out_norm(x), torch.stack(h_out, dim=1)


# ---------------------------------------------------------------------------
# Core1DS2: Locked Production 1D_S2 Architecture
# ---------------------------------------------------------------------------


@dataclass
class Core1DS2Config:
    d_u: int = 512
    n_layers: int = 6
    max_token_bytes: int = 16
    max_trie_depth: int = 32
    max_walk_steps: int = 12
    byte_head_dim: int = 256
    byte_lora_rank: int = 32
    k_horizons: int = 5
    bridge_bottleneck: int = 256
    bridge_lora_alpha: float = 16.0
    ema_warmup: int = 256
    use_fp8_embed: bool = True
    every_step_z: bool = False


class Core1DS2(nn.Module):
    """Frozen teacherless `1D_S2` universal core + live online-adapted readout/bridge buffers."""

    def __init__(self, cfg: Core1DS2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.e_phi = ByteCompositionalEncoder(cfg.d_u, max_bytes=cfg.max_token_bytes)
        self.backbone = FlatRecurrentBackbone(cfg.d_u, cfg.n_layers)

        hd = int(cfg.byte_head_dim)
        self.z_to_gru = nn.Linear(cfg.d_u, hd, bias=False)
        self.sub_byte_emb = nn.Embedding(BYTE_VOCAB + 1, hd)
        self.byte_gru = nn.GRUCell(hd, hd)
        self.byte_norm = nn.RMSNorm(hd)
        self.byte_head = nn.Linear(hd, BYTE_VOCAB, bias=True)

        # Live online adapter parameters (updated in-place from AsyncAdapterTrainer via copy_)
        self.w_res = nn.Parameter(torch.zeros(cfg.d_u, cfg.d_u))
        self.register_buffer("_eye_d_u", torch.eye(cfg.d_u), persistent=False)
        self.byte_lora_a = nn.Linear(hd, cfg.byte_lora_rank, bias=False)
        self.byte_lora_b = nn.Linear(cfg.byte_lora_rank, BYTE_VOCAB, bias=False)
        nn.init.orthogonal_(self.byte_lora_a.weight, gain=1.0 / math.sqrt(max(1, hd)))
        nn.init.zeros_(self.byte_lora_b.weight)

        # Mounted at runtime once target hidden_dim & vocab_bytes are known
        self.bridge: OpaqueFeatureBridge | None = None
        self.ctx_bridge: OpaqueContextBridge | None = None
        self.trie: GpuVocabByteTrie | None = None
        self.register_buffer("e_full_q", torch.empty(0), persistent=False)
        self.register_buffer("e_full_scale", torch.empty(0), persistent=False)
        self._has_fp8_embed: bool = False

    def load_pretrained_universal(self, ckpt_path: str | Path) -> None:
        """Load frozen universal backbone weights (`1D_S2` checkpoint), leaving online adapters at 0."""
        p = Path(ckpt_path)
        sf = p / "model.safetensors" if p.is_dir() else p
        sd = load_safetensors(str(sf), device="cpu")
        missing, unexpected = self.load_state_dict(sd, strict=False)
        # Only online adapter keys should be missing from a raw pre-trained universal checkpoint
        bad_missing = [k for k in missing if not k.startswith(("w_res", "byte_lora_", "bridge.", "ctx_bridge."))]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing universal keys: {bad_missing}")

    def freeze_universal_backbone(self) -> None:
        for name, p in self.named_parameters():
            if name.startswith(("w_res", "byte_lora_", "bridge.", "ctx_bridge.")):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)

    def mount_vocab_and_bridge(
        self,
        vocab_bytes: Sequence[bytes],
        eos_token_ids: Sequence[int],
        *,
        hidden_dim: int | None,
        device: torch.device,
    ) -> None:
        self.to(device)
        if device.type == "cuda":
            for blk in self.backbone.blocks:
                blk.gru.flatten_parameters()
        self.trie = GpuVocabByteTrie(
            vocab_bytes,
            eos_token_ids,
            max_trie_depth=self.cfg.max_trie_depth,
            max_walk_steps=self.cfg.max_walk_steps,
            device=device,
        )
        eq, es = self.e_phi.materialize_vocab_fp8(
            vocab_bytes,
            device=device,
            use_fp8=self.cfg.use_fp8_embed,
        )
        self.e_full_q = eq
        self._has_fp8_embed = es is not None
        self.e_full_scale = es if es is not None else torch.empty(0, device=device)

        if hidden_dim is not None and int(hidden_dim) > 0:
            self.bridge = OpaqueFeatureBridge(
                target_dim=int(hidden_dim),
                d_u=self.cfg.d_u,
                k_horizons=self.cfg.k_horizons,
                bottleneck=self.cfg.bridge_bottleneck,
                lora_alpha=self.cfg.bridge_lora_alpha,
                ema_warmup=self.cfg.ema_warmup,
            ).to(device=device, dtype=self.w_res.dtype)
            import os
            ctx_w = int(os.environ.get("UNISPEC_CTX_WINDOW", "32"))
            if ctx_w > 1:
                self.ctx_bridge = OpaqueContextBridge(
                    d_u=self.cfg.d_u,
                    ctx_dim=self.cfg.bridge_bottleneck,
                    n_heads=4,
                    window=ctx_w,
                ).to(device=device, dtype=self.w_res.dtype)
            else:
                self.ctx_bridge = None
        else:
            self.bridge = None
            self.ctx_bridge = None
        self.freeze_universal_backbone()
        # Build L2-resident FP8 weight cache (51 MB) ONLY when GPU L2 < 110 MB (e.g. 5090/L40S 96MB,
        # 4090 72MB, H100 50MB); on GPUs with L2 >= 110 MB (e.g. RTX PRO 6000 128MB), 102 MB BF16
        # already fits 100% in L2 with 1 cuBLAS kernel per linear instead of dynamic FP8 quant overhead!
        self._fp8_active = False
        if device.type == "cuda" and self.cfg.use_fp8_embed:
            try:
                props = torch.cuda.get_device_properties(device)
                l2_mb = float(getattr(props, "L2_cache_size", 0)) / (1024.0 * 1024.0)
                cc = (props.major, props.minor)
                if cc >= (8, 9) and l2_mb < 110.0 and hasattr(torch, "_scaled_mm"):
                    for blk in self.backbone.blocks:
                        blk.build_fp8_cache()
                    _probe = torch.zeros((16, self.cfg.d_u), device=device, dtype=self.w_res.dtype)
                    _ = self.backbone.blocks[0]._lin_ih(_probe)
                    _ = self.backbone.blocks[0]._lin_w13(_probe)
                    self._fp8_active = True
            except Exception:
                for blk in self.backbone.blocks:
                    blk._fp8_ih = None
                    blk._fp8_hh = None
                    blk._fp8_w13 = None
                    blk._fp8_w2 = None
                self._fp8_active = False

    def lookup_token_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Zero-sync GPU lookup of `[...]` token IDs -> `[..., d_u]` (dequantizes FP8 on the fly)."""
        V = self.e_full_q.shape[0]
        idx = token_ids.to(torch.long).clamp(0, max(0, V - 1))
        if self._has_fp8_embed:
            # View via uint8 for universal PyTorch 2.4-2.15+ CUDA indexing compatibility
            q = self.e_full_q.view(torch.uint8)[idx].view(self.e_full_q.dtype).to(dtype=self.w_res.dtype)
            s = self.e_full_scale[idx].unsqueeze(-1).to(dtype=self.w_res.dtype)
            return q * s
        return self.e_full_q[idx].to(dtype=self.w_res.dtype)

    @torch.no_grad()
    def advance_state_tokens(
        self,
        state: torch.Tensor,      # [B, n_layers, d_u]
        token_ids: torch.Tensor,  # [B, T] int32/int64 (-1 padded tails ignored cleanly)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-token S2 state advance for `observe()` (skips `GpuVocabByteTrie` completely!).

        When `T <= 16` (decode bursts), steps with a pure-GPU `token_ids[:, t] >= 0` mask so
        right-padded `-1` entries in heterogeneous batches never mutate `state` or `z`.
        """
        T = int(token_ids.shape[1])
        if T == 1:
            tok_0 = token_ids[:, 0]
            v_0 = tok_0 >= 0
            x_0 = self.lookup_token_embed(tok_0.clamp(min=0)).unsqueeze(1)
            z_0_seq, st_new = self.backbone(x_0, state)
            st = torch.where(v_0.view(-1, 1, 1), st_new, state)
            return z_0_seq, st
        if T <= 16:
            # Layer-outer batched FP8/BF16 GEMM + 1-kernel fused Triton GRU recurrence (CUDA-graphable)
            B = int(token_ids.shape[0])
            v_mask = token_ids >= 0  # [B, T] bool
            x = self.lookup_token_embed(token_ids.clamp(min=0))  # [B, T, d_u]
            h_out: list[torch.Tensor] = []
            for idx, blk in enumerate(self.backbone.blocks):
                nx = blk.n1(x)  # [B, T, d_u]
                gi_all = blk._lin_ih(nx)  # [B, T, 3*d_u]
                h = state[:, idx, :]
                y_steps: list[torch.Tensor] = []
                for t in range(T):
                    gh = blk._lin_hh(h)
                    h_new, h = _fused_gru_step(gi_all[:, t, :], gh, h, v_mask=v_mask[:, t])
                    y_steps.append(h_new)
                x = x + torch.stack(y_steps, dim=1)
                g, u = blk._lin_w13(blk.n2(x)).chunk(2, dim=-1)
                x = x + blk._lin_w2(F.silu(g) * u)
                h_out.append(h)
            z_all = self.backbone.out_norm(x)  # [B, T, d_u]
            # Carry forward last valid z across right-padded `-1` slots
            z_list: list[torch.Tensor] = []
            prev_z = torch.zeros((B, state.shape[2]), device=state.device, dtype=state.dtype)
            for t in range(T):
                z_out_t = torch.where(v_mask[:, t : t + 1], z_all[:, t, :], prev_z)
                prev_z = z_out_t
                z_list.append(z_out_t)
            return torch.stack(z_list, dim=1), torch.stack(h_out, dim=1)
        x = self.lookup_token_embed(token_ids.clamp(min=0))
        return self.backbone(x, state)

    def decode_batch_trie_gpu(
        self,
        z_eff: torch.Tensor,  # [B, d_u]
        *,
        byte_lora_a: nn.Linear | None = None,
        byte_lora_b: nn.Linear | None = None,
    ) -> torch.Tensor:
        """100% zero-sync GPU-resident `VocabByteTrie` walk (`<= max_walk_steps`) -> `int32[B]` token IDs."""
        assert self.trie is not None
        B = z_eff.shape[0]
        dev = z_eff.device
        la = self.byte_lora_a if byte_lora_a is None else byte_lora_a
        lb = self.byte_lora_b if byte_lora_b is None else byte_lora_b

        z_proj = self.z_to_gru(z_eff)
        h = torch.tanh(z_proj)
        b_in = torch.full((B,), BYTE_VOCAB, dtype=torch.long, device=dev)
        nodes = torch.zeros(B, dtype=torch.int32, device=dev)
        best_tok = torch.full((B,), -1, dtype=torch.int32, device=dev)

        if _HAS_TRITON and z_eff.is_cuda:
            done_i8 = torch.zeros(B, dtype=torch.int8, device=dev)
            bg_w_ih = self.byte_gru.weight_ih
            bg_b_ih = self.byte_gru.bias_ih
            bg_w_hh = self.byte_gru.weight_hh
            bg_b_hh = self.byte_gru.bias_hh
            walk_steps = int(self.cfg.max_walk_steps)
            for _ in range(walk_steps):
                inp = self.sub_byte_emb(b_in) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_in)
                gi = F.linear(inp, bg_w_ih, bg_b_ih)
                gh = F.linear(h, bg_w_hh, bg_b_hh)
                h, _ = _fused_gru_step(gi, gh, h)
                hn = self.byte_norm(h)
                logits = self.byte_head(hn) + lb(la(hn))
                _trie_step_fused_kernel[(B,)](
                    logits,
                    nodes,
                    done_i8,
                    best_tok,
                    b_in,
                    self.trie.trie_child_bits,
                    self.trie.trie_tok,
                    self.trie.edge_keys,
                    self.trie.edge_vals,
                    primary_eos_id=self.trie.primary_eos_id,
                    hash_mask=self.trie.hash_mask,
                    MAX_PROBE=max(1, self.trie.max_probe),
                    stride_l=logits.stride(0),
                    B=B,
                )
            return best_tok

        done = torch.zeros(B, dtype=torch.bool, device=dev)
        eos_t = torch.full((B,), self.trie.primary_eos_id, dtype=torch.int32, device=dev)
        for _ in range(self.cfg.max_walk_steps):
            inp = self.sub_byte_emb(b_in) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_in)
            h = self.byte_gru(inp, h)
            hn = self.byte_norm(h)
            logits = self.byte_head(hn) + lb(la(hn))
            mask = self.trie.valid_next_mask_batch(nodes)
            masked = logits.masked_fill(~mask, -1e9)
            b_next = masked.argmax(dim=-1)  # [B] int64

            is_eos = (b_next == EOS_BYTE) & (nodes == 0) & (self.trie.primary_eos_id >= 0)
            is_eot = b_next == EOT_BYTE
            cur_tok = self.trie.trie_tok[nodes]

            best_tok = torch.where((~done) & is_eos, eos_t, best_tok)
            best_tok = torch.where((~done) & is_eot & (cur_tok >= 0), cur_tok, best_tok)
            done = done | is_eos | is_eot

            nxt_nodes, found = self.trie.lookup_edge_batch(nodes, b_next)
            step_ok = (~done) & (b_next < 256) & found
            nodes = torch.where(step_ok, nxt_nodes, nodes)
            nxt_tok = self.trie.trie_tok[nodes]
            best_tok = torch.where(step_ok & (nxt_tok >= 0), nxt_tok, best_tok)
            done = done | ((~done) & (b_next < 256) & (~found))
            b_in = torch.where(step_ok, b_next, b_in)

        return best_tok

    def rollout_k_steps_gpu(
        self,
        state_in: torch.Tensor,              # [B, n_layers, d_u] (scratch buffer, never committed_state!)
        z_init: torch.Tensor,                # [B, d_u] (last output from committed_state)
        h_frontier: torch.Tensor | None,     # [B, D] opaque hidden (or None)
        *,
        K: int,
        t1_drafts: torch.Tensor | None = None,  # [B, K] int32
        t1_mask: torch.Tensor | None = None,    # [B, K] bool
        ctx_ring: torch.Tensor | None = None,   # [B, W_h, 256] opaque target-hidden ring
        ctx_len: torch.Tensor | None = None,    # [B] int32
    ) -> torch.Tensor:
        """100% zero-sync CUDA-graphable K-step linear rollout with inline Tier-1 `torch.where` stitch."""
        B = state_in.shape[0]
        dev = state_in.device
        b_deltas = self.bridge(h_frontier) if (self.bridge is not None and h_frontier is not None) else None
        ctx_gate = (
            (self.bridge.ema_count >= self.bridge.ema_warmup).to(dtype=self.w_res.dtype)
            if self.bridge is not None
            else None
        )
        use_ctx = self.ctx_bridge is not None and ctx_ring is not None and ctx_len is not None
        readout_m = self._eye_d_u.to(dtype=self.w_res.dtype) + self.w_res

        state = state_in
        z = z_init
        out_cols: list[torch.Tensor] = []
        use_stitch = t1_drafts is not None and t1_mask is not None

        for step in range(int(K)):
            z_step = z
            if b_deltas is not None:
                h_idx = min(step, b_deltas.shape[1] - 1)
                z_step = z_step + b_deltas[:, h_idx, :]
            if use_ctx and self.ctx_bridge is not None:
                z_step = z_step + self.ctx_bridge(z_step, ctx_ring, ctx_len, gate=ctx_gate)
            z_eff = z_step @ readout_m
            pred_tok = self.decode_batch_trie_gpu(z_eff)
            if use_stitch and t1_drafts is not None and t1_mask is not None:
                tok = torch.where(t1_mask[:, step], t1_drafts[:, step], pred_tok)
            else:
                tok = pred_tok
            out_cols.append(tok)
            if step + 1 < int(K):
                e_tok = self.lookup_token_embed(tok).unsqueeze(1)
                z_seq, state = self.backbone(e_tok, state)
                z = z_seq[:, 0, :]

        return torch.stack(out_cols, dim=1).to(torch.int32)

    @torch.no_grad()
    def decode_batch_trie_top2_gpu(
        self,
        z_eff: torch.Tensor,  # [B, d_u]
        *,
        fork_ratio: float = 0.45,
        byte_lora_a: nn.Linear | None = None,
        byte_lora_b: nn.Linear | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-1 + runner-up Top-2 GPU trie walk for `[4-chain + 2-fork]` 1-Fork Micro-Tree.

        Splits at the first byte of the token when `p2 / p1 >= fork_ratio`, walking the runner-up
        branch in parallel on GPU with zero host syncs.
        Returns `(tok1: int32[B], tok2: int32[B], fork_active: bool[B])`.
        """
        assert self.trie is not None
        B = z_eff.shape[0]
        dev = z_eff.device
        la = self.byte_lora_a if byte_lora_a is None else byte_lora_a
        lb = self.byte_lora_b if byte_lora_b is None else byte_lora_b

        z_proj = self.z_to_gru(z_eff)
        h0 = torch.tanh(z_proj)
        b_start = torch.full((B,), BYTE_VOCAB, dtype=torch.long, device=dev)
        inp0 = self.sub_byte_emb(b_start) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_start)
        h1 = self.byte_gru(inp0, h0)
        hn1 = self.byte_norm(h1)
        logits0 = self.byte_head(hn1) + lb(la(hn1))
        root_nodes = torch.zeros(B, dtype=torch.int32, device=dev)
        mask0 = self.trie.valid_next_mask_batch(root_nodes)
        masked0 = logits0.float().masked_fill(~mask0, -1e9)
        top2_vals, top2_idx = torch.topk(masked0, k=2, dim=-1)  # [B, 2]
        ratio = torch.exp((top2_vals[:, 1] - top2_vals[:, 0]).clamp(min=-20.0, max=0.0))
        fork_active = (ratio >= float(fork_ratio)) & (top2_vals[:, 1] > -1e8)

        # Walk both branches (main = 0..B-1, runner-up = B..2B-1) in one batched 2B loop
        z_proj2 = torch.cat([z_proj, z_proj], dim=0)
        h = torch.cat([h1, h1], dim=0)
        b_next = torch.cat([top2_idx[:, 0], top2_idx[:, 1]], dim=0)
        nodes = torch.zeros(2 * B, dtype=torch.int32, device=dev)
        best_tok = torch.full((2 * B,), -1, dtype=torch.int32, device=dev)
        eos_t = torch.full((2 * B,), self.trie.primary_eos_id, dtype=torch.int32, device=dev)

        # Apply step-0 forced byte choice (top-1 for main, top-2 for fork)
        is_eos0 = (b_next == EOS_BYTE) & (self.trie.primary_eos_id >= 0)
        is_eot0 = b_next == EOT_BYTE
        done = is_eos0 | is_eot0
        best_tok = torch.where(is_eos0, eos_t, best_tok)
        nxt0, found0 = self.trie.lookup_edge_batch(nodes, b_next)
        step_ok0 = (~done) & (b_next < 256) & found0
        nodes = torch.where(step_ok0, nxt0, nodes)
        nxt_tok0 = self.trie.trie_tok[nodes]
        best_tok = torch.where(step_ok0 & (nxt_tok0 >= 0), nxt_tok0, best_tok)
        done = done | ((~done) & (b_next < 256) & (~found0))
        b_in = torch.where(step_ok0, b_next, torch.full_like(b_next, BYTE_VOCAB))

        if _HAS_TRITON and z_eff.is_cuda:
            done_i8 = done.to(torch.int8)
            bg_w_ih, bg_b_ih = self.byte_gru.weight_ih, self.byte_gru.bias_ih
            bg_w_hh, bg_b_hh = self.byte_gru.weight_hh, self.byte_gru.bias_hh
            for _ in range(1, self.cfg.max_walk_steps):
                inp = self.sub_byte_emb(b_in) + z_proj2 if self.cfg.every_step_z else self.sub_byte_emb(b_in)
                gi = F.linear(inp, bg_w_ih, bg_b_ih)
                gh = F.linear(h, bg_w_hh, bg_b_hh)
                h, _ = _fused_gru_step(gi, gh, h)
                hn = self.byte_norm(h)
                logits = self.byte_head(hn) + lb(la(hn))
                _trie_step_fused_kernel[(2 * B,)](
                    logits,
                    nodes,
                    done_i8,
                    best_tok,
                    b_in,
                    self.trie.trie_child_bits,
                    self.trie.trie_tok,
                    self.trie.edge_keys,
                    self.trie.edge_vals,
                    primary_eos_id=self.trie.primary_eos_id,
                    hash_mask=self.trie.hash_mask,
                    MAX_PROBE=max(1, self.trie.max_probe),
                    stride_l=logits.stride(0),
                    B=2 * B,
                )
        else:
            for _ in range(1, self.cfg.max_walk_steps):
                inp = self.sub_byte_emb(b_in) + z_proj2 if self.cfg.every_step_z else self.sub_byte_emb(b_in)
                h = self.byte_gru(inp, h)
                hn = self.byte_norm(h)
                logits = self.byte_head(hn) + lb(la(hn))
                mask = self.trie.valid_next_mask_batch(nodes)
                masked = logits.masked_fill(~mask, -1e9)
                b_next = masked.argmax(dim=-1)

                is_eos = (b_next == EOS_BYTE) & (nodes == 0) & (self.trie.primary_eos_id >= 0)
                is_eot = b_next == EOT_BYTE
                cur_tok = self.trie.trie_tok[nodes]
                best_tok = torch.where((~done) & is_eos, eos_t, best_tok)
                best_tok = torch.where((~done) & is_eot & (cur_tok >= 0), cur_tok, best_tok)
                done = done | is_eos | is_eot

                nxt_nodes, found = self.trie.lookup_edge_batch(nodes, b_next)
                step_ok = (~done) & (b_next < 256) & found
                nodes = torch.where(step_ok, nxt_nodes, nodes)
                nxt_tok = self.trie.trie_tok[nodes]
                best_tok = torch.where(step_ok & (nxt_tok >= 0), nxt_tok, best_tok)
                done = done | ((~done) & (b_next < 256) & (~found))
                b_in = torch.where(step_ok, b_next, b_in)

        tok1 = best_tok[:B]
        tok2 = torch.where(fork_active & (best_tok[B:] != tok1), best_tok[B:], torch.full_like(tok1, -1))
        fork_active = tok2 >= 0
        return tok1, tok2, fork_active

    @torch.no_grad()
    def rollout_micro_tree_gpu(
        self,
        state_in: torch.Tensor,              # [B, n_layers, d_u]
        z_init: torch.Tensor,                # [B, d_u]
        h_frontier: torch.Tensor | None,     # [B, D]
        *,
        chain_len: int = 4,
        fork_len: int = 2,
        fork_ratio: float = 0.45,
        t1_drafts: torch.Tensor | None = None,
        t1_mask: torch.Tensor | None = None,
        ctx_ring: torch.Tensor | None = None,
        ctx_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`[4-chain + 2-fork]` 1-Fork Micro-Tree rollout for FlashInfer / SGLang tree verification.

        Returns:
          - `draft_ids`: `int32[B, chain_len + fork_len]` (positions `0..chain_len-1` main chain,
            `chain_len..chain_len+fork_len-1` runner-up fork or `-1` when inactive)
          - `parent_idx`: `int32[chain_len + fork_len]` (`[-1, 0, 1, 2, -1, 4]` for `4+2`)
          - `tree_mask`: `bool[chain_len + fork_len, chain_len + fork_len]` causal tree attention mask
        """
        B = state_in.shape[0]
        dev = state_in.device
        total_n = int(chain_len) + int(fork_len)
        b_deltas = self.bridge(h_frontier) if (self.bridge is not None and h_frontier is not None) else None
        ctx_gate = (
            (self.bridge.ema_count >= self.bridge.ema_warmup).to(dtype=self.w_res.dtype)
            if self.bridge is not None
            else None
        )
        use_ctx = self.ctx_bridge is not None and ctx_ring is not None and ctx_len is not None
        readout_m = self._eye_d_u.to(dtype=self.w_res.dtype) + self.w_res
        use_stitch = t1_drafts is not None and t1_mask is not None

        # Step 0: get top-1 (main chain) AND runner-up top-2 (fork root)
        z0 = z_init
        if b_deltas is not None:
            z0 = z0 + b_deltas[:, 0, :]
        if use_ctx and self.ctx_bridge is not None:
            z0 = z0 + self.ctx_bridge(z0, ctx_ring, ctx_len, gate=ctx_gate)
        z0_eff = z0 @ readout_m
        tok1_0, tok2_0, fork_active = self.decode_batch_trie_top2_gpu(z0_eff, fork_ratio=fork_ratio)
        if use_stitch and t1_drafts is not None and t1_mask is not None:
            tok1_0 = torch.where(t1_mask[:, 0], t1_drafts[:, 0], tok1_0)

        out_cols: list[torch.Tensor] = [tok1_0]
        state_main = state_in
        state_fork = state_in.clone() if fork_len > 0 else state_in

        # Advance main chain steps 1..chain_len-1
        tok_prev = tok1_0
        for step in range(1, int(chain_len)):
            e_tok = self.lookup_token_embed(tok_prev.clamp(min=0)).unsqueeze(1)
            z_seq, state_main = self.backbone(e_tok, state_main)
            z_step = z_seq[:, 0, :]
            if b_deltas is not None:
                z_step = z_step + b_deltas[:, min(step, b_deltas.shape[1] - 1), :]
            if use_ctx and self.ctx_bridge is not None:
                z_step = z_step + self.ctx_bridge(z_step, ctx_ring, ctx_len, gate=ctx_gate)
            pred = self.decode_batch_trie_gpu(z_step @ readout_m)
            if use_stitch and t1_drafts is not None and t1_mask is not None and step < t1_drafts.shape[1]:
                tok = torch.where(t1_mask[:, step], t1_drafts[:, step], pred)
            else:
                tok = pred
            out_cols.append(tok)
            tok_prev = tok

        # Advance runner-up fork branch (fork_len tokens starting with tok2_0)
        if int(fork_len) > 0:
            out_cols.append(tok2_0)
            tok_f = tok2_0
            for step in range(1, int(fork_len)):
                e_tok = self.lookup_token_embed(tok_f.clamp(min=0)).unsqueeze(1)
                z_seq, state_fork = self.backbone(e_tok, state_fork)
                z_step = z_seq[:, 0, :]
                if b_deltas is not None:
                    z_step = z_step + b_deltas[:, min(step, b_deltas.shape[1] - 1), :]
                if use_ctx and self.ctx_bridge is not None:
                    z_step = z_step + self.ctx_bridge(z_step, ctx_ring, ctx_len, gate=ctx_gate)
                pred_f = self.decode_batch_trie_gpu(z_step @ readout_m)
                tok_f = torch.where(fork_active, pred_f, torch.full_like(pred_f, -1))
                out_cols.append(tok_f)

        parents = [-1] + list(range(int(chain_len) - 1))
        if int(fork_len) > 0:
            parents.append(-1)
            for j in range(1, int(fork_len)):
                parents.append(int(chain_len) + j - 1)
        parent_idx = torch.tensor(parents, dtype=torch.int32, device=dev)

        tree_mask = torch.zeros((total_n, total_n), dtype=torch.bool, device=dev)
        for i in range(int(chain_len)):
            tree_mask[i, : i + 1] = True
        for j in range(int(fork_len)):
            idx_j = int(chain_len) + j
            tree_mask[idx_j, int(chain_len) : idx_j + 1] = True

        return torch.stack(out_cols, dim=1).to(torch.int32), parent_idx, tree_mask

    def byte_sequence_nll(
        self,
        z_eff: torch.Tensor,          # [N, d_u]
        tgt_byte_ids: torch.Tensor,   # [N, L] int64
        tgt_byte_lens: torch.Tensor,  # [N] int64
        weights: torch.Tensor,        # [N] fp32
        *,
        byte_lora_a: nn.Linear | None = None,
        byte_lora_b: nn.Linear | None = None,
    ) -> torch.Tensor:
        """Vectorized token-prob-weighted byte + EOT cross-entropy for exact full-vocab top-16 Soft-KL."""
        N, L = tgt_byte_ids.shape
        dev = z_eff.device
        la = self.byte_lora_a if byte_lora_a is None else byte_lora_a
        lb = self.byte_lora_b if byte_lora_b is None else byte_lora_b
        z_proj = self.z_to_gru(z_eff)
        h = torch.tanh(z_proj)
        b_in = torch.full((N,), BYTE_VOCAB, dtype=torch.long, device=dev)
        per_tok_nll = torch.zeros(N, device=dev, dtype=torch.float32)
        for pos in range(L):
            inp = self.sub_byte_emb(b_in) + z_proj if self.cfg.every_step_z else self.sub_byte_emb(b_in)
            h = self.byte_gru(inp, h)
            hn = self.byte_norm(h)
            lg = self.byte_head(hn) + lb(la(hn))
            y = torch.where(
                pos < tgt_byte_lens,
                tgt_byte_ids[:, pos],
                torch.where(pos == tgt_byte_lens, torch.full_like(tgt_byte_lens, EOT_BYTE), torch.full_like(tgt_byte_lens, -100)),
            )
            valid = (y >= 0) & (y < BYTE_VOCAB)
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            ce = F.cross_entropy(lg.float(), y_safe, reduction="none")
            per_tok_nll = per_tok_nll + torch.where(valid, ce, torch.zeros_like(ce))
            b_in = torch.where(valid & (pos < tgt_byte_lens), tgt_byte_ids[:, pos], torch.full_like(tgt_byte_lens, EOT_BYTE))
        return (per_tok_nll * weights.float()).sum() / weights.float().sum().clamp(min=1e-6)
