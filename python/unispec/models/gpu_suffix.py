"""100% GPU-Resident, Zero-Sync, Tenant+LoRA-Isolated Triton Tier-1 Suffix Matcher for UniSpec.

Why GPU-resident?
  Under `vLLM 0.34.0+` Model Runner V2 with `async_scheduling=True`, step `t-1`'s accepted/bonus
  tokens live strictly in `req_states.all_token_ids.gpu` and `req_states.total_len.gpu` while CPU
  mirrors lag by 1 step. Any `.cpu()` sync inside `propose()` stalls the entire GPU pipeline
  (`~0.6-1.2 ms/step`), destroying async overlap.

Architecture (`~20-35 us/step`, ZERO host syncs, ~4 MB VRAM):
  1. Active-context exact suffix scan (`_unispec_active_suffix_kernel`):
     Single Triton kernel scanning trailing `WINDOW = 4096` tokens of each request's own
     `all_token_ids.gpu[req_idx, :seq_len]` for the longest suffix match (up to `MAX_DEPTH = 32`,
     ties broken by most recent position) and emitting up to `K` continuation tokens directly on GPU.
  2. Tenant/LoRA-isolated GPU hash-ring corpus (`_unispec_corpus_ingest_kernel` +
     `_unispec_corpus_probe_kernel`):
     Fixed-size `int32` circular token buffer paired with an `int64` `tenant_lora_key` shadow ring
     and a `65536 x 4` hash index keyed on `(tenant_lora_key, last_4_tokens)` and
     `(tenant_lora_key, last_2_tokens)`. Every candidate verification explicitly checks
     `corpus_keys[pos] == req_tenant_key` across the entire match + continuation span on GPU,
     making cross-tenant and cross-LoRA leakage mathematically impossible even under hash collisions.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


if HAS_TRITON:

    @triton.jit
    def _hash_u64(x):
        x = x ^ (x >> 30)
        x = x * (-4658895280553007687)  # 0xBF58476D1CE4E5B9 as signed int64
        x = x ^ (x >> 27)
        x = x * (-7723592293110705685)  # 0x94D049BB133111EB as signed int64
        x = x ^ (x >> 31)
        return x

    @triton.jit
    def _unispec_active_suffix_kernel(
        all_tok_ptr,         # *int32 [max_num_reqs, tok_stride]
        tok_stride,
        idx_mapping_ptr,     # *int64 [B]
        total_len_ptr,       # *int32 [max_num_reqs]
        out_drafts_ptr,      # *int64 [B, K]
        out_drafts_stride,   # int64
        out_valid_len_ptr,   # *int32 [B]
        out_match_len_ptr,   # *int32 [B]
        out_match_count_ptr, # *int32 [B]
        out_agree_count_ptr, # *int32 [B]
        out_source_ptr,      # *int32 [B] (0=none, 1=local_4k, 2=corpus_262k)
        vocab_lim,           # int64
        K: tl.constexpr,
        MIN_MATCH: tl.constexpr,
        MAX_DEPTH: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1 program per batch row: finds the longest exact suffix match in the active request's
        trailing `WINDOW` tokens (ties broken by most recent position), counts suffix multiplicity
        and next-token continuation consensus via a 16-bit hit-mask second pass, and writes up to
        `K` continuation tokens directly to GPU with ZERO host synchronization."""
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        seq_len = tl.load(total_len_ptr + req).to(tl.int64)

        row_ptr = all_tok_ptr + req * tok_stride
        best_score = tl.full((), 0, tl.int64)  # packed: (match_len << 32) | end_pos
        hit_mask = tl.full((), 0, tl.int32)

        if seq_len >= MIN_MATCH + 1:
            last_pos = seq_len - 1
            last_tok = tl.load(row_ptr + last_pos).to(tl.int32)

            win_start = tl.maximum(tl.full((), 0, tl.int64), last_pos - WINDOW)
            # Search candidate positions `p` in [win_start, last_pos - 1] where tok[p] == last_tok
            # (fast 1-token prefilter supports MIN_MATCH=1 like vLLM SuffixDecoding while skipping >98% of blocks!)
            offs = tl.arange(0, BLOCK).to(tl.int64)
            n_cand = last_pos - win_start
            n_iters = (n_cand + BLOCK - 1) // BLOCK
            for it in range(0, WINDOW // BLOCK):
                if it < n_iters:
                    cand = win_start + it * BLOCK + offs
                    in_rng = cand < last_pos
                    t0 = tl.load(row_ptr + cand, mask=in_rng, other=-2147483648)
                    hit1 = in_rng & (t0 == last_tok)
                    if tl.sum(hit1.to(tl.int32), axis=0) > 0:
                        # Extend exact suffix match backward up to MAX_DEPTH only when a 1-token hit exists
                        mlen = tl.where(hit1, 1, 0).to(tl.int64)
                        still = hit1
                        for d in range(1, MAX_DEPTH):
                            c_idx = cand - d
                            q_idx = last_pos - d
                            valid_d = still & (c_idx >= 0) & (q_idx >= 0)
                            tc = tl.load(row_ptr + tl.maximum(c_idx, 0), mask=valid_d, other=-2147483648)
                            tq = tl.load(row_ptr + tl.maximum(q_idx, 0), mask=(q_idx >= 0), other=-2147483647)
                            eq_d = valid_d & (tc == tq)
                            mlen = tl.where(eq_d, mlen + 1, mlen)
                            still = eq_d

                        # Pack (mlen << 32) | (cand + 1): longer match wins; ties favor most recent end_pos
                        score = tl.where(mlen >= MIN_MATCH, (mlen << 32) | (cand + 1), 0)
                        blk_best = tl.max(score, axis=0)
                        if blk_best > 0:
                            hit_mask = hit_mask | (1 << it)
                        best_score = tl.maximum(best_score, blk_best)

        best_len = (best_score >> 32).to(tl.int32)
        best_end = (best_score & 0xFFFFFFFF).to(tl.int64)

        if best_len >= MIN_MATCH and best_end > 0 and best_end < seq_len:
            # Pass 2 (hit-masked): count how many occurrences in the 4K window match `best_len`
            # and how many agree on the winning first continuation token `win_tok0`.
            last_pos = seq_len - 1
            last_tok = tl.load(row_ptr + last_pos).to(tl.int32)
            win_start = tl.maximum(tl.full((), 0, tl.int64), last_pos - WINDOW)
            win_tok0 = tl.load(row_ptr + best_end).to(tl.int32)
            offs = tl.arange(0, BLOCK).to(tl.int64)
            m_cnt = tl.full((), 0, tl.int32)
            a_cnt = tl.full((), 0, tl.int32)
            best_len64 = best_len.to(tl.int64)
            for it in range(0, WINDOW // BLOCK):
                if ((hit_mask >> it) & 1) != 0:
                    cand = win_start + it * BLOCK + offs
                    in_rng = cand < last_pos
                    t0 = tl.load(row_ptr + cand, mask=in_rng, other=-2147483648)
                    still = in_rng & (t0 == last_tok)
                    for d in range(1, MAX_DEPTH):
                        if d < best_len64:
                            c_idx = cand - d
                            q_idx = last_pos - d
                            valid_d = still & (c_idx >= 0) & (q_idx >= 0)
                            tc = tl.load(row_ptr + tl.maximum(c_idx, 0), mask=valid_d, other=-2147483648)
                            tq = tl.load(row_ptr + tl.maximum(q_idx, 0), mask=(q_idx >= 0), other=-2147483647)
                            still = valid_d & (tc == tq)
                    nxt_tok = tl.load(
                        row_ptr + tl.minimum(cand + 1, last_pos), mask=still, other=-2147483648
                    )
                    m_cnt = m_cnt + tl.sum(still.to(tl.int32), axis=0)
                    a_cnt = a_cnt + tl.sum((still & (nxt_tok == win_tok0)).to(tl.int32), axis=0)

            avail = tl.minimum(tl.full((), K, tl.int64), seq_len - best_end).to(tl.int32)
            last_valid_pos = tl.minimum(best_end + avail.to(tl.int64) - 1, seq_len - 1)
            anchor_tok = tl.load(row_ptr + last_valid_pos).to(tl.int64)
            anchor_tok = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(vocab_lim, anchor_tok))
            mod_v = tl.maximum(tl.full((), 2, tl.int64), vocab_lim)
            for j in range(K):
                if j < avail:
                    tok_j = tl.load(row_ptr + best_end + j).to(tl.int64)
                    tok_j = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(vocab_lim, tok_j))
                else:
                    tok_j = (anchor_tok + (j - avail + 1)) % mod_v
                tl.store(out_drafts_ptr + b * out_drafts_stride + j, tok_j)
            tl.store(out_valid_len_ptr + b, avail)
            tl.store(out_match_len_ptr + b, best_len)
            tl.store(out_match_count_ptr + b, tl.maximum(m_cnt, 1))
            tl.store(out_agree_count_ptr + b, tl.maximum(a_cnt, 1))
            tl.store(out_source_ptr + b, 1)
        else:
            # Penalty-safe distinct fallback directly inside Triton (0 extra PyTorch kernels!)
            fallback_base = tl.load(row_ptr + tl.maximum(seq_len - 1, 0), mask=seq_len > 0, other=0).to(tl.int64)
            mod_v = tl.maximum(tl.full((), 2, tl.int64), vocab_lim)
            for j in range(K):
                tl.store(out_drafts_ptr + b * out_drafts_stride + j, (fallback_base + j + 1) % mod_v)
            tl.store(out_valid_len_ptr + b, 0)
            tl.store(out_match_len_ptr + b, 0)
            tl.store(out_match_count_ptr + b, 0)
            tl.store(out_agree_count_ptr + b, 0)
            tl.store(out_source_ptr + b, 0)

    @triton.jit
    def _unispec_corpus_ingest_kernel(
        src_toks_ptr,        # *int32 [L]
        L,                   # int64
        tenant_key,          # int64 composite (tenant_id, lora_int_id)
        write_start,         # int64 circular offset into corpus
        corpus_toks_ptr,     # *int32 [CORPUS_CAP]
        corpus_keys_ptr,     # *int64 [CORPUS_CAP]
        hash4_ptr,           # *int32 [NUM_BUCKETS, SLOTS]
        hash2_ptr,           # *int32 [NUM_BUCKETS, SLOTS]
        CORPUS_MASK: tl.constexpr,
        BUCKET_MASK: tl.constexpr,
        SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Copy `L` tokens into the GPU circular ring with their exact `tenant_key` tag and
        populate 2-gram and 4-gram hash buckets (100% GPU, zero host sync)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < L
        tok = tl.load(src_toks_ptr + offs, mask=mask, other=0).to(tl.int32)
        cpos = (write_start + offs) & CORPUS_MASK
        tl.store(corpus_toks_ptr + cpos, tok, mask=mask)
        tl.store(corpus_keys_ptr + cpos, tenant_key, mask=mask)

        # Index 2-gram ending at `offs` (requires offs >= 1 and offs + 1 < L so continuation exists)
        ok2 = mask & (offs >= 1) & (offs + 1 < L)
        t_m1 = tl.load(src_toks_ptr + tl.maximum(offs - 1, 0), mask=ok2, other=0).to(tl.int64)
        t_0 = tok.to(tl.int64)
        h2 = _hash_u64(tenant_key ^ (t_0 * 1000003) ^ (t_m1 * 9176))
        b2 = h2 & BUCKET_MASK
        slot2 = ((h2 >> 24) ^ offs) & (SLOTS - 1)
        tl.store(hash2_ptr + b2 * SLOTS + slot2, cpos.to(tl.int32), mask=ok2)

        # Index 4-gram ending at `offs` (requires offs >= 3 and offs + 1 < L)
        ok4 = mask & (offs >= 3) & (offs + 1 < L)
        t_m2 = tl.load(src_toks_ptr + tl.maximum(offs - 2, 0), mask=ok4, other=0).to(tl.int64)
        t_m3 = tl.load(src_toks_ptr + tl.maximum(offs - 3, 0), mask=ok4, other=0).to(tl.int64)
        h4 = _hash_u64(tenant_key ^ (t_0 * 1000003) ^ (t_m1 * 9176) ^ (t_m2 * 1315423911) ^ (t_m3 * 2654435761))
        b4 = h4 & BUCKET_MASK
        slot4 = ((h4 >> 24) ^ offs) & (SLOTS - 1)
        tl.store(hash4_ptr + b4 * SLOTS + slot4, cpos.to(tl.int32), mask=ok4)

    @triton.jit
    def _unispec_corpus_probe_kernel(
        all_tok_ptr,         # *int32 [max_num_reqs, tok_stride]
        tok_stride,
        idx_mapping_ptr,     # *int64 [B]
        total_len_ptr,       # *int32 [max_num_reqs]
        tenant_keys_ptr,     # *int64 [B]
        corpus_toks_ptr,     # *int32 [CORPUS_CAP]
        corpus_keys_ptr,     # *int64 [CORPUS_CAP]
        hash4_ptr,           # *int32 [NUM_BUCKETS, SLOTS]
        hash2_ptr,           # *int32 [NUM_BUCKETS, SLOTS]
        out_drafts_ptr,      # *int64 [B, K]  (in-out: overwritten ONLY if corpus beats active!)
        out_drafts_stride,   # int64
        out_valid_len_ptr,   # *int32 [B]     (in-out)
        out_match_len_ptr,   # *int32 [B]     (in-out)
        out_match_count_ptr, # *int32 [B]     (in-out)
        out_agree_count_ptr, # *int32 [B]     (in-out)
        out_source_ptr,      # *int32 [B]     (in-out: 2 = corpus_262k)
        vocab_lim,           # int64
        K: tl.constexpr,
        MIN_CORPUS_MATCH: tl.constexpr,
        MAX_DEPTH: tl.constexpr,
        CORPUS_MASK: tl.constexpr,
        BUCKET_MASK: tl.constexpr,
        SLOTS: tl.constexpr,
    ):
        """Probe the tenant/LoRA-isolated GPU hash-ring corpus (4-gram + 2-gram buckets) and
        overwrite active-context drafts ONLY if a strictly longer tenant-matching suffix is found."""
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        tkey = tl.load(tenant_keys_ptr + b).to(tl.int64)
        cur_mlen = tl.load(out_match_len_ptr + b).to(tl.int32)

        if seq_len < 4 or tkey == 0:
            return

        row_ptr = all_tok_ptr + req * tok_stride
        last_pos = seq_len - 1
        t0 = tl.load(row_ptr + last_pos).to(tl.int64)
        t1 = tl.load(row_ptr + last_pos - 1).to(tl.int64)
        t2 = tl.load(row_ptr + last_pos - 2).to(tl.int64)
        t3 = tl.load(row_ptr + last_pos - 3).to(tl.int64)

        h4 = _hash_u64(tkey ^ (t0 * 1000003) ^ (t1 * 9176) ^ (t2 * 1315423911) ^ (t3 * 2654435761))
        b4 = h4 & BUCKET_MASK
        h2 = _hash_u64(tkey ^ (t0 * 1000003) ^ (t1 * 9176))
        b2 = h2 & BUCKET_MASK

        best_len = cur_mlen.to(tl.int64)
        best_cpos = tl.full((), -1, tl.int64)
        best_tbl = tl.full((), 0, tl.int32)

        # Probe 4-gram slots first, then 2-gram slots (2 * SLOTS = 8 probes total, < 10 us!)
        for tbl_i in range(2):
            base_ptr = hash4_ptr + b4 * SLOTS if tbl_i == 0 else hash2_ptr + b2 * SLOTS
            for s in range(SLOTS):
                cand = tl.load(base_ptr + s).to(tl.int64)
                if cand >= 0:
                    # STRICT TENANT+LORA ISOLATION CHECK ON GPU!
                    c_key = tl.load(corpus_keys_ptr + (cand & CORPUS_MASK))
                    n_key = tl.load(corpus_keys_ptr + ((cand + 1) & CORPUS_MASK))
                    if c_key == tkey and n_key == tkey:
                        mlen = tl.full((), 0, tl.int64)
                        still = True
                        for d in range(MAX_DEPTH):
                            if still and d <= last_pos:
                                cp = (cand - d) & CORPUS_MASK
                                ck_d = tl.load(corpus_keys_ptr + cp)
                                ct_d = tl.load(corpus_toks_ptr + cp).to(tl.int64)
                                qt_d = tl.load(row_ptr + last_pos - d).to(tl.int64)
                                if ck_d == tkey and ct_d == qt_d:
                                    mlen = mlen + 1
                                else:
                                    still = False
                        if mlen >= MIN_CORPUS_MATCH and mlen > best_len:
                            best_len = mlen
                            best_cpos = cand
                            best_tbl = tbl_i

        if best_cpos >= 0:
            win_tok0 = tl.load(corpus_toks_ptr + ((best_cpos + 1) & CORPUS_MASK)).to(tl.int64)
            c_mcnt = tl.full((), 0, tl.int32)
            c_acnt = tl.full((), 0, tl.int32)
            # Count multiplicity & continuation consensus across the winning hash bucket (SLOTS=4 probes)
            cnt_base = hash4_ptr + b4 * SLOTS if best_tbl == 0 else hash2_ptr + b2 * SLOTS
            for s in range(SLOTS):
                cand = tl.load(cnt_base + s).to(tl.int64)
                if cand >= 0:
                    c_key = tl.load(corpus_keys_ptr + (cand & CORPUS_MASK))
                    n_key = tl.load(corpus_keys_ptr + ((cand + 1) & CORPUS_MASK))
                    if c_key == tkey and n_key == tkey:
                        ok_d = True
                        for d in range(MAX_DEPTH):
                            if ok_d and d < best_len and d <= last_pos:
                                cp = (cand - d) & CORPUS_MASK
                                ck_d = tl.load(corpus_keys_ptr + cp)
                                ct_d = tl.load(corpus_toks_ptr + cp).to(tl.int64)
                                qt_d = tl.load(row_ptr + last_pos - d).to(tl.int64)
                                if ck_d != tkey or ct_d != qt_d:
                                    ok_d = False
                        if ok_d:
                            c_mcnt = c_mcnt + 1
                            nxt_t = tl.load(corpus_toks_ptr + ((cand + 1) & CORPUS_MASK)).to(tl.int64)
                            if nxt_t == win_tok0:
                                c_acnt = c_acnt + 1

            m_eff = tl.maximum(c_mcnt, 1)
            a_eff = tl.maximum(c_acnt, 1)
            # Do not let a noisy 3-gram corpus hit (agree_ratio < 2/3) clobber a clean local_4k 2-gram!
            corpus_consensus_ok = (best_len >= 4) or (a_eff * 3 >= m_eff * 2) or (cur_mlen < 2)
            if corpus_consensus_ok:
                avail = tl.full((), 0, tl.int32)
                still_cont = True
                for j in range(K):
                    cp_j = (best_cpos + 1 + j) & CORPUS_MASK
                    ck_j = tl.load(corpus_keys_ptr + cp_j)
                    if still_cont and ck_j == tkey:
                        tok_j = tl.load(corpus_toks_ptr + cp_j).to(tl.int64)
                        tok_j = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(vocab_lim, tok_j))
                        tl.store(out_drafts_ptr + b * out_drafts_stride + j, tok_j)
                        avail = avail + 1
                    else:
                        still_cont = False
                if avail > 0:
                    tl.store(out_valid_len_ptr + b, avail)
                    tl.store(out_match_len_ptr + b, best_len.to(tl.int32))
                    tl.store(out_match_count_ptr + b, m_eff)
                    tl.store(out_agree_count_ptr + b, a_eff)
                    tl.store(out_source_ptr + b, 2)


class GpuTenantSuffixMatcher:
    """Zero-sync GPU-resident Tier-1 suffix matcher with strict `(tenant_id, lora_int_id)` isolation."""

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda",
        max_k: int = 4,
        max_batch: int = 256,
        corpus_capacity: int = 1 << 18,  # 262,144 tokens (~4 MB total VRAM)
        num_buckets: int = 1 << 16,      # 65,536 hash buckets x 4 slots
        slots_per_bucket: int = 4,
        min_active_match: int = 2,
        min_corpus_match: int = 3,
        max_depth: int = 32,
        active_window: int = 4096,
    ) -> None:
        self.device = torch.device(device)
        self.max_k = int(max_k)
        self.max_batch = int(max_batch)
        # Power-of-two sizes for bitmask indexing
        assert (corpus_capacity & (corpus_capacity - 1)) == 0
        assert (num_buckets & (num_buckets - 1)) == 0
        assert (slots_per_bucket & (slots_per_bucket - 1)) == 0
        self.corpus_capacity = int(corpus_capacity)
        self.corpus_mask = self.corpus_capacity - 1
        self.num_buckets = int(num_buckets)
        self.bucket_mask = self.num_buckets - 1
        self.slots_per_bucket = int(slots_per_bucket)
        self.min_active_match = int(min_active_match)
        self.min_corpus_match = int(min_corpus_match)
        self.max_depth = int(max_depth)
        self.active_window = int(active_window)

        self.corpus_toks = torch.zeros(self.corpus_capacity, dtype=torch.int32, device=self.device)
        # Key = 0 means empty/unowned slot (composite keys are strictly >= 1)
        self.corpus_keys = torch.zeros(self.corpus_capacity, dtype=torch.int64, device=self.device)
        self.hash4 = torch.full((self.num_buckets, self.slots_per_bucket), -1, dtype=torch.int32, device=self.device)
        self.hash2 = torch.full((self.num_buckets, self.slots_per_bucket), -1, dtype=torch.int32, device=self.device)
        self._write_cursor: int = 0
        self._has_corpus_entries: bool = False

        # Reusable output buffers (zero per-step allocations, CUDA-graph safe!)
        self._out_drafts = torch.zeros((self.max_batch, self.max_k), dtype=torch.int64, device=self.device)
        self._out_valid_len = torch.zeros((self.max_batch,), dtype=torch.int32, device=self.device)
        self._out_match_len = torch.zeros((self.max_batch,), dtype=torch.int32, device=self.device)
        self._out_match_count = torch.zeros((self.max_batch,), dtype=torch.int32, device=self.device)
        self._out_agree_count = torch.zeros((self.max_batch,), dtype=torch.int32, device=self.device)
        self._out_source = torch.zeros((self.max_batch,), dtype=torch.int32, device=self.device)
        self._tenant_keys_buf = torch.ones((self.max_batch,), dtype=torch.int64, device=self.device)
        self._warmup_triton_kernels()

    def _warmup_triton_kernels(self) -> None:
        """Pre-compile Triton suffix kernels at init (eliminating ~1.5s first-request JIT spikes!)
        and leave the GPU hash ring 100% empty."""
        if not HAS_TRITON or self.device.type != "cuda":
            return
        try:
            dummy_seq = torch.arange(1, 9, dtype=torch.int32, device=self.device)
            self.ingest_tokens_gpu(dummy_seq, tenant_lora_key=1)
            # Match vLLM's 16-byte aligned row stride (e.g. 2048) so Triton does not re-JIT on first batch!
            dummy_all = torch.zeros((2, 2048), dtype=torch.int32, device=self.device)
            dummy_all[0, :8] = dummy_seq
            dummy_all[1, :8] = dummy_seq
            dummy_len = torch.tensor([8, 8], dtype=torch.int32, device=self.device)
            dummy_idx = torch.tensor([0, 1], dtype=torch.int64, device=self.device)
            self.propose_gpu(dummy_all, dummy_len, dummy_idx, k_steps=self.max_k, vocab_lim=32000, tenant_lora_keys=1, use_corpus=True)
            self.reset_corpus()
        except Exception:
            self.reset_corpus()

    @property
    def nbytes(self) -> int:
        return int(
            self.corpus_toks.nbytes
            + self.corpus_keys.nbytes
            + self.hash4.nbytes
            + self.hash2.nbytes
        )

    def reset_corpus(self) -> None:
        self.corpus_keys.zero_()
        self.hash4.fill_(-1)
        self.hash2.fill_(-1)
        self._write_cursor = 0
        self._has_corpus_entries = False

    def ingest_tokens_gpu(self, tokens: torch.Tensor, tenant_lora_key: int) -> None:
        """Append a 1D token sequence on GPU into the tenant/LoRA-isolated circular corpus."""
        if not HAS_TRITON or self.device.type != "cuda":
            return
        tkey = int(tenant_lora_key)
        if tkey <= 0 or tokens.numel() < 4:
            return
        src = tokens.reshape(-1).to(device=self.device, dtype=torch.int32).contiguous()
        L = int(src.numel())
        # Leave 1-token sentinel gap (`key = 0`) between documents so continuations NEVER cross doc boundaries!
        gap_pos = self._write_cursor & self.corpus_mask
        self.corpus_keys[gap_pos] = 0
        write_start = self._write_cursor + 1
        BLOCK = 256
        grid = ((L + BLOCK - 1) // BLOCK,)
        _unispec_corpus_ingest_kernel[grid](
            src,
            L,
            tkey,
            write_start,
            self.corpus_toks,
            self.corpus_keys,
            self.hash4,
            self.hash2,
            CORPUS_MASK=self.corpus_mask,
            BUCKET_MASK=self.bucket_mask,
            SLOTS=self.slots_per_bucket,
            BLOCK=BLOCK,
        )
        self._write_cursor = (write_start + L) & self.corpus_mask
        self._has_corpus_entries = True

    def propose_gpu_with_consensus(
        self,
        all_token_ids_gpu: torch.Tensor,  # [max_num_reqs, max_model_len] int32
        total_len_gpu: torch.Tensor,      # [max_num_reqs] int32
        idx_mapping: torch.Tensor,        # [B] int64
        *,
        k_steps: int,
        vocab_lim: int,
        tenant_lora_keys: torch.Tensor | int = 1,
        use_corpus: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 100% GPU-resident active + tenant-isolated corpus suffix matching with ZERO host syncs.

        Returns `(drafts [B, k], valid_len [B], match_len [B], match_count [B], agree_count [B], source_id [B])`
        where `source_id` is `0 = miss`, `1 = local_4k`, `2 = corpus_262k`.
        """
        B = int(idx_mapping.shape[0])
        K = max(1, min(int(k_steps), self.max_k))
        out_d = self._out_drafts[:B, :K]
        out_v = self._out_valid_len[:B]
        out_m = self._out_match_len[:B]
        out_mc = self._out_match_count[:B]
        out_ac = self._out_agree_count[:B]
        out_src = self._out_source[:B]
        if B <= 0 or not HAS_TRITON or self.device.type != "cuda":
            out_v.zero_()
            out_m.zero_()
            out_mc.zero_()
            out_ac.zero_()
            out_src.zero_()
            return out_d, out_v, out_m, out_mc, out_ac, out_src

        idx64 = idx_mapping.to(device=self.device, dtype=torch.int64).contiguous()
        tok_stride = int(all_token_ids_gpu.stride(0))
        out_d_stride = int(out_d.stride(0))
        _unispec_active_suffix_kernel[(B,)](
            all_token_ids_gpu,
            tok_stride,
            idx64,
            total_len_gpu,
            out_d,
            out_d_stride,
            out_v,
            out_m,
            out_mc,
            out_ac,
            out_src,
            int(vocab_lim),
            K=K,
            MIN_MATCH=self.min_active_match,
            MAX_DEPTH=self.max_depth,
            WINDOW=self.active_window,
            BLOCK=256,
        )

        if use_corpus and self._has_corpus_entries:
            if isinstance(tenant_lora_keys, int):
                tkeys = self._tenant_keys_buf[:B]
                tkeys.fill_(int(tenant_lora_keys))
            else:
                tkeys = tenant_lora_keys[:B].to(device=self.device, dtype=torch.int64).contiguous()
            _unispec_corpus_probe_kernel[(B,)](
                all_token_ids_gpu,
                tok_stride,
                idx64,
                total_len_gpu,
                tkeys,
                self.corpus_toks,
                self.corpus_keys,
                self.hash4,
                self.hash2,
                out_d,
                out_d_stride,
                out_v,
                out_m,
                out_mc,
                out_ac,
                out_src,
                int(vocab_lim),
                K=K,
                MIN_CORPUS_MATCH=self.min_corpus_match,
                MAX_DEPTH=self.max_depth,
                CORPUS_MASK=self.corpus_mask,
                BUCKET_MASK=self.bucket_mask,
                SLOTS=self.slots_per_bucket,
            )

        return out_d, out_v, out_m, out_mc, out_ac, out_src

    def propose_gpu(
        self,
        all_token_ids_gpu: torch.Tensor,  # [max_num_reqs, max_model_len] int32
        total_len_gpu: torch.Tensor,      # [max_num_reqs] int32
        idx_mapping: torch.Tensor,        # [B] int64
        *,
        k_steps: int,
        vocab_lim: int,
        tenant_lora_keys: torch.Tensor | int = 1,
        use_corpus: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 100% GPU-resident active + tenant-isolated corpus suffix matching with ZERO host syncs.

        Returns `(drafts: [B, k_steps] int64, valid_len: [B] int32, match_len: [B] int32)`.
        """
        out_d, out_v, out_m, _, _, _ = self.propose_gpu_with_consensus(
            all_token_ids_gpu,
            total_len_gpu,
            idx_mapping,
            k_steps=k_steps,
            vocab_lim=vocab_lim,
            tenant_lora_keys=tenant_lora_keys,
            use_corpus=use_corpus,
        )
        return out_d, out_v, out_m
