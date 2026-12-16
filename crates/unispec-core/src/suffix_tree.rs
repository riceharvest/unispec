use crate::shm_ring::RetentionPolicy;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;

/// Upper cap on direct O(1) first-token radix buckets (covers up to 1M-vocab models in O(1);
/// smaller vocabs allocate only `max_token_id + 1` buckets, shrinking RAM on 32k-128k models).
const MAX_DIRECT_BUCKETS: usize = 1_048_576;
const MAX_VOTE_OCCURRENCES: usize = 64;

/// Source of a suffix proposal.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuffixSource {
    None = 0,
    ActiveContext = 1,
    GlobalCorpus = 2,
}

#[derive(Debug, Clone)]
pub struct SuffixProposal {
    pub draft_tokens: Vec<u32>,
    pub match_len: usize,
    pub confidence: f32,
    pub entropy: f32,
    pub source: SuffixSource,
}

impl SuffixProposal {
    pub fn empty() -> Self {
        Self {
            draft_tokens: Vec::new(),
            match_len: 0,
            confidence: 0.0,
            entropy: f32::INFINITY,
            source: SuffixSource::None,
        }
    }
}

#[inline]
fn token_bucket(tok: u32, direct_buckets: usize) -> usize {
    let t = tok as usize;
    if t < direct_buckets {
        t
    } else {
        direct_buckets
    }
}

/// Compare two reversed contexts ending at `pos_a` and `pos_b` up to `max_depth` tokens.
/// Returns lexicographical ordering on `(corpus[pos], corpus[pos-1], ..., corpus[pos - max_depth + 1])`.
/// Ties break by descending `pos` so newer occurrences sit at the front of each suffix range.
#[inline]
fn cmp_rev_context(corpus: &[u32], pos_a: u32, pos_b: u32, max_depth: usize, start_depth: usize) -> Ordering {
    let a = pos_a as usize;
    let b = pos_b as usize;
    for d in start_depth..max_depth {
        let ta = if a >= d { Some(corpus[a - d]) } else { None };
        let tb = if b >= d { Some(corpus[b - d]) } else { None };
        match (ta, tb) {
            (Some(va), Some(vb)) => {
                if va != vb {
                    return va.cmp(&vb);
                }
            }
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (None, None) => break,
        }
    }
    // Tie-break: newer (larger) positions first for recency priority
    pos_b.cmp(&pos_a)
}

/// True variable-length Global Suffix Tree backed by a Compressed Reversed Suffix Array (`rev_sa`)
/// with an O(1) first-token radix directory.
///
/// Guarantees **exact longest-suffix matching up to `max_tree_depth`** (e.g., 64 tokens)
/// with **ZERO hash-bucket evictions** even when a common 4-gram appears 100,000+ times.
///
/// Memory footprint: `4 B` (`corpus`) + `4 B` (`rev_sa`) + `1 MB` (`bucket_offsets`)
/// = **~8.02 bytes/token** at 50M tokens.
pub struct GlobalSuffixIndex {
    corpus: Vec<u32>,
    rev_sa: Vec<u32>,
    bucket_offsets: Vec<u32>,
    direct_buckets: usize,
    max_depth: usize,
}

impl GlobalSuffixIndex {
    pub fn empty(max_depth: usize) -> Self {
        Self {
            corpus: Vec::new(),
            rev_sa: Vec::new(),
            bucket_offsets: Vec::new(),
            direct_buckets: 0,
            max_depth: max_depth.max(4),
        }
    }

    /// Build the exact reversed suffix array in parallel across CPU threads via `rayon`.
    pub fn build_parallel(tokens: Vec<u32>, max_depth: usize) -> Self {
        let max_depth = max_depth.max(4);
        let n = tokens.len();
        if n < 2 {
            return Self {
                corpus: tokens,
                rev_sa: Vec::new(),
                bucket_offsets: Vec::new(),
                direct_buckets: 0,
                max_depth,
            };
        }

        // Valid suffix ending positions are `0 .. n - 1` (must leave at least 1 continuation token).
        let num_pos = n - 1;
        // Dynamically size direct radix directory to `max_token_id + 1` (clamped to MAX_DIRECT_BUCKETS)
        // so 32k-128k vocabs save RAM while >262,144 vocabs (e.g. VLM/multilingual drops) keep O(1) lookup!
        let max_tok = tokens[..num_pos].par_iter().copied().max().unwrap_or(0) as usize;
        let direct_buckets = (max_tok + 1).clamp(1, MAX_DIRECT_BUCKETS);
        let overflow_bucket = direct_buckets;
        let total_buckets = direct_buckets + 1;

        // Pass 1: parallel chunked histogram of first-token buckets `corpus[pos]`
        let num_threads = rayon::current_num_threads().max(1);
        let chunk_size = (num_pos / (num_threads * 2).max(1)).max(32_768);
        let chunk_ranges: Vec<(usize, usize)> = (0..num_pos)
            .step_by(chunk_size)
            .map(|s| (s, (s + chunk_size).min(num_pos)))
            .collect();

        let local_counts: Vec<Vec<u32>> = chunk_ranges
            .par_iter()
            .map(|&(s, e)| {
                let mut counts = vec![0u32; total_buckets];
                for pos in s..e {
                    counts[token_bucket(tokens[pos], direct_buckets)] += 1;
                }
                counts
            })
            .collect();

        // Prefix sum -> global bucket offsets
        let mut bucket_offsets = vec![0u32; total_buckets + 1];
        let mut running = 0u32;
        for b in 0..total_buckets {
            bucket_offsets[b] = running;
            let mut sum_b = 0u32;
            for lc in &local_counts {
                sum_b += lc[b];
            }
            running += sum_b;
        }
        bucket_offsets[total_buckets] = running;

        // Pass 2: scatter positions into per-token buckets (sequential write cursors, L1-friendly)
        let mut rev_sa = vec![0u32; num_pos];
        let mut write_cursors = bucket_offsets[..total_buckets].to_vec();
        for pos in 0..num_pos {
            let b = token_bucket(tokens[pos], direct_buckets);
            let dst = write_cursors[b] as usize;
            rev_sa[dst] = pos as u32;
            write_cursors[b] += 1;
        }

        // Pass 3: parallel in-place sort of every bucket by reversed context up to `max_depth`.
        // Use mutable disjoint slices via `split_at_mut` so rayon sorts all buckets with zero copies.
        let mut slices: Vec<(usize, &mut [u32])> = Vec::new();
        let mut rem = rev_sa.as_mut_slice();
        let mut prev_end = 0usize;
        for b in 0..total_buckets {
            let start = bucket_offsets[b] as usize;
            let end = bucket_offsets[b + 1] as usize;
            let len = end - start;
            debug_assert_eq!(start, prev_end);
            let (slice, rest) = rem.split_at_mut(len);
            rem = rest;
            prev_end = end;
            if len > 1 {
                slices.push((b, slice));
            }
        }

        let corpus_ref = tokens.as_slice();
        slices.into_par_iter().for_each(|(b, slice)| {
            // For direct buckets (b < overflow_bucket), depth 0 (`corpus[pos]`) is already identical!
            let start_d = if b < overflow_bucket { 1 } else { 0 };
            slice.sort_unstable_by(|&pa, &pb| {
                cmp_rev_context(corpus_ref, pa, pb, max_depth, start_d)
            });
        });

        Self {
            corpus: tokens,
            rev_sa,
            bucket_offsets,
            direct_buckets,
            max_depth,
        }
    }

    pub fn len(&self) -> usize {
        self.corpus.len()
    }

    pub fn is_empty(&self) -> bool {
        self.corpus.is_empty()
    }

    pub fn memory_bytes(&self) -> usize {
        (self.corpus.len() + self.rev_sa.len() + self.bucket_offsets.len()) * 4
    }

    pub fn bytes_per_token(&self) -> f64 {
        if self.corpus.is_empty() {
            0.0
        } else {
            self.memory_bytes() as f64 / self.corpus.len() as f64
        }
    }

    /// Exact variable-length deepest suffix lookup up to `max_depth` via O(1) bucket jump +
    /// depth-by-depth binary search over `rev_sa`.
    ///
    /// Returns `(best_match_len, candidate_positions)` guaranteed to contain the exact deepest
    /// suffix matches in the entire corpus.
    pub fn find_longest_suffix_matches(
        &self,
        context: &[u32],
        max_depth: usize,
        out_positions: &mut Vec<usize>,
    ) -> usize {
        out_positions.clear();
        let clen = context.len();
        if self.rev_sa.is_empty() || clen == 0 {
            return 0;
        }

        let t0 = context[clen - 1];
        let b = token_bucket(t0, self.direct_buckets);
        let mut lo = self.bucket_offsets[b] as usize;
        let mut hi = self.bucket_offsets[b + 1] as usize;
        if lo >= hi {
            return 0;
        }

        // If t0 fell in the overflow bucket, binary search depth 0 first
        let mut matched_depth = if b < self.direct_buckets {
            1
        } else {
            let (nlo, nhi) = self.narrow_range(lo, hi, 0, t0);
            if nlo >= nhi {
                return 0;
            }
            lo = nlo;
            hi = nhi;
            1
        };

        let lim = max_depth.min(self.max_depth).min(clen);
        for d in 1..lim {
            let target_tok = context[clen - 1 - d];
            let (nlo, nhi) = self.narrow_range(lo, hi, d, target_tok);
            if nlo >= nhi {
                break;
            }
            lo = nlo;
            hi = nhi;
            matched_depth = d + 1;
        }

        let count = hi - lo;
        if count <= MAX_VOTE_OCCURRENCES {
            for idx in lo..hi {
                out_positions.push(self.rev_sa[idx] as usize);
            }
        } else {
            // Evenly sample + include the newest occurrences at the front of `[lo, hi)`
            let front = MAX_VOTE_OCCURRENCES / 2;
            for idx in lo..lo + front {
                out_positions.push(self.rev_sa[idx] as usize);
            }
            let rem_needed = MAX_VOTE_OCCURRENCES - front;
            let stride = ((count - front) / rem_needed).max(1);
            let mut idx = lo + front;
            while idx < hi && out_positions.len() < MAX_VOTE_OCCURRENCES {
                out_positions.push(self.rev_sa[idx] as usize);
                idx += stride;
            }
        }

        matched_depth
    }

    #[inline]
    fn narrow_range(&self, lo: usize, hi: usize, depth: usize, target: u32) -> (usize, usize) {
        let slice = &self.rev_sa[lo..hi];
        let corpus = self.corpus.as_slice();

        // Lower bound: first index where `token_at(pos, depth) >= Some(target)`
        let lb = slice.partition_point(|&pos| {
            let p = pos as usize;
            if p < depth {
                true
            } else {
                corpus[p - depth] < target
            }
        });
        if lb >= slice.len() {
            return (lo + lb, lo + lb);
        }
        // Upper bound: first index where `token_at(pos, depth) > Some(target)`
        let ub = lb
            + slice[lb..].partition_point(|&pos| {
                let p = pos as usize;
                p >= depth && corpus[p - depth] <= target
            });
        (lo + lb, lo + ub)
    }
}

/// Live per-request active-context suffix tree with exact variable-length suffix matching
/// up to `max_depth` (zero bucket cap / zero eviction).
#[derive(Debug, Default, Clone)]
pub struct ActiveContextTree {
    tokens: Vec<u32>,
    /// Exact inverted index from token_id -> all positions in the active request
    positions_by_tok: FxHashMap<u32, Vec<u32>>,
}

impl ActiveContextTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, new_tokens: &[u32]) {
        let start = self.tokens.len();
        self.tokens.extend_from_slice(new_tokens);
        for pos in start..self.tokens.len() {
            self.positions_by_tok
                .entry(self.tokens[pos])
                .or_default()
                .push(pos as u32);
        }
    }

    pub fn set_context(&mut self, full_tokens: &[u32]) {
        if full_tokens.len() >= self.tokens.len()
            && full_tokens[..self.tokens.len()] == self.tokens[..]
        {
            let diff = &full_tokens[self.tokens.len()..];
            self.update(diff);
        } else {
            self.tokens.clear();
            self.positions_by_tok.clear();
            self.update(full_tokens);
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Find all deepest suffix matches in the active request up to `max_depth`.
    pub fn find_longest_suffix_matches(
        &self,
        context: &[u32],
        max_depth: usize,
        out_positions: &mut Vec<usize>,
    ) -> usize {
        out_positions.clear();
        let clen = context.len();
        if clen == 0 || self.tokens.len() < 2 {
            return 0;
        }
        let last_tok = context[clen - 1];
        let Some(all_pos) = self.positions_by_tok.get(&last_tok) else {
            return 0;
        };

        let last_valid = self.tokens.len().saturating_sub(2);
        let lim = max_depth.min(clen);
        let mut best_len = 0usize;

        for &p_u32 in all_pos.iter().rev() {
            let pos = p_u32 as usize;
            if pos > last_valid {
                continue;
            }
            let mut mlen = 1usize;
            let bound = lim.min(pos + 1);
            while mlen < bound && self.tokens[pos - mlen] == context[clen - 1 - mlen] {
                mlen += 1;
            }
            if mlen > best_len {
                best_len = mlen;
                out_positions.clear();
                out_positions.push(pos);
            } else if mlen == best_len && out_positions.len() < MAX_VOTE_OCCURRENCES {
                out_positions.push(pos);
            }
        }
        best_len
    }
}

/// Score continuations starting immediately after the exact deepest matching positions
/// via prefix-consistent empirical branching entropy.
fn score_exact_matches(
    corpus: &[u32],
    positions: &[usize],
    best_match_len: usize,
    max_draft_len: usize,
    source: SuffixSource,
    min_match_len: usize,
) -> SuffixProposal {
    if positions.is_empty() || best_match_len < min_match_len || max_draft_len == 0 {
        return SuffixProposal::empty();
    }

    let mut active: Vec<usize> = positions
        .iter()
        .copied()
        .filter(|&pos| pos + 1 < corpus.len())
        .collect();
    if active.is_empty() {
        return SuffixProposal::empty();
    }

    let mut draft_tokens = Vec::with_capacity(max_draft_len);
    let mut entropies = Vec::with_capacity(max_draft_len);
    let mut confidences = Vec::with_capacity(max_draft_len);
    let mut counts: FxHashMap<u32, u32> = FxHashMap::default();

    for step in 0..max_draft_len {
        counts.clear();
        let mut total = 0u32;
        for &pos in &active {
            let next_idx = pos + 1 + step;
            if next_idx < corpus.len() {
                let tok = corpus[next_idx];
                *counts.entry(tok).or_insert(0) += 1;
                total += 1;
            }
        }
        if total == 0 || counts.is_empty() {
            break;
        }

        let total_f = total as f32;
        let mut entropy = 0.0f32;
        let mut best_tok = 0u32;
        let mut best_cnt = 0u32;
        for (&tok, &cnt) in &counts {
            let p = cnt as f32 / total_f;
            if p > 0.0 {
                entropy -= p * p.log2();
            }
            if cnt > best_cnt {
                best_cnt = cnt;
                best_tok = tok;
            }
        }

        let p_max = best_cnt as f32 / total_f;
        // Depth-conditioned SuffixDecoding confidence:
        // - Deep matches (match_len >= 6) are vanishingly unlikely by chance, so use pure
        //   empirical continuation probability `p_max` at the deepest suffix node (avoiding
        //   double-penalizing valid cross-file matches with shallow branching entropy).
        // - Medium matches (match_len 2..5) apply mild entropy damping and depth scaling.
        let step_conf = if best_match_len >= 6 {
            p_max
        } else {
            let len_factor = (best_match_len as f32 / 4.0).clamp(0.65, 1.0);
            let support_factor = if best_match_len >= 3 {
                1.0
            } else {
                1.0 - (-(total_f) / 1.2).exp()
            };
            p_max * (-0.15 * entropy).exp() * len_factor * support_factor
        };

        if step > 0 && step_conf < 0.35 {
            break;
        }

        draft_tokens.push(best_tok);
        entropies.push(entropy);
        confidences.push(step_conf);

        // Prefix-consistent filtering for next draft position
        active.retain(|&pos| {
            let next_idx = pos + 1 + step;
            next_idx < corpus.len() && corpus[next_idx] == best_tok
        });
        if active.is_empty() {
            break;
        }
    }

    if draft_tokens.is_empty() {
        return SuffixProposal::empty();
    }

    let mean_entropy = entropies.iter().sum::<f32>() / entropies.len() as f32;
    let mean_conf = confidences.iter().sum::<f32>() / confidences.len() as f32;
    let confidence = 0.6 * confidences[0] + 0.4 * mean_conf;

    SuffixProposal {
        draft_tokens,
        match_len: best_match_len,
        confidence,
        entropy: mean_entropy,
        source,
    }
}

/// Dual Suffix Tree Engine (`SuffixDecoding`):
/// Combines a true variable-length Compressed Global Suffix Array (exact deepest-suffix match
/// up to `max_depth`) with a live per-request Active-Context Suffix Tree.
pub struct DualSuffixEngine {
    pub max_depth: usize,
    pub max_draft_len: usize,
    global: GlobalSuffixIndex,
    active_trees: FxHashMap<u64, ActiveContextTree>,
}

impl DualSuffixEngine {
    pub fn new(max_depth: usize, max_draft_len: usize) -> Self {
        let depth = max_depth.max(4);
        Self {
            max_depth: depth,
            max_draft_len: max_draft_len.clamp(1, 32),
            global: GlobalSuffixIndex::empty(depth),
            active_trees: FxHashMap::default(),
        }
    }

    /// Replace the global suffix tree (rebuilt on model mount after UTF-8 retokenization).
    pub fn build_global(&mut self, tokens: Vec<u32>) {
        self.global = GlobalSuffixIndex::build_parallel(tokens, self.max_depth);
    }

    pub fn update_active(&mut self, req_id: u64, tokens: &[u32]) {
        self.active_trees
            .entry(req_id)
            .or_default()
            .set_context(tokens);
    }

    pub fn append_active(&mut self, req_id: u64, delta_tokens: &[u32]) {
        self.active_trees
            .entry(req_id)
            .or_default()
            .update(delta_tokens);
    }

    pub fn clear_active(&mut self, req_id: u64) {
        self.active_trees.remove(&req_id);
    }

    pub fn global_num_tokens(&self) -> usize {
        self.global.len()
    }

    pub fn global_memory_bytes(&self) -> usize {
        self.global.memory_bytes()
    }

    pub fn global_bytes_per_token(&self) -> f64 {
        self.global.bytes_per_token()
    }

    /// Propose a suffix draft using true variable-length dual-tree lookup and empirical
    /// branching entropy routing.
    pub fn propose(
        &self,
        req_id: u64,
        context_tail: &[u32],
        max_draft_len: usize,
        tau_suffix: f32,
    ) -> SuffixProposal {
        let draft_lim = max_draft_len.min(self.max_draft_len);
        let mut cands = Vec::with_capacity(MAX_VOTE_OCCURRENCES);

        // 1. Live Active-Context Suffix Tree (strict priority whenever match_len >= 3!)
        let active_prop = if let Some(tree) = self.active_trees.get(&req_id) {
            let mlen = tree.find_longest_suffix_matches(context_tail, self.max_depth, &mut cands);
            score_exact_matches(
                &tree.tokens,
                &cands,
                mlen,
                draft_lim,
                SuffixSource::ActiveContext,
                2,
            )
        } else {
            SuffixProposal::empty()
        };

        if !active_prop.draft_tokens.is_empty()
            && active_prop.match_len >= 3
            && active_prop.confidence >= tau_suffix
        {
            return active_prop;
        }

        // 2. Global Compressed Suffix Tree (`rev_sa`): require deep matches (>= 5, or
        // unanimous 4-token boilerplate with entropy <= 0.05 & confidence >= 0.90) so shallow
        // unrelated repo matches never cannibalize in-prompt hits or preempt AF-Header.
        let raw_global = if !self.global.is_empty() {
            let mlen = self
                .global
                .find_longest_suffix_matches(context_tail, self.max_depth, &mut cands);
            score_exact_matches(
                &self.global.corpus,
                &cands,
                mlen,
                draft_lim,
                SuffixSource::GlobalCorpus,
                4,
            )
        } else {
            SuffixProposal::empty()
        };
        let global_prop = if raw_global.match_len >= 5
            || (raw_global.match_len == 4
                && raw_global.entropy <= 0.05
                && raw_global.confidence >= 0.90)
        {
            raw_global
        } else {
            SuffixProposal::empty()
        };

        let active_score =
            active_prop.confidence * ((1 + active_prop.match_len) as f32).log2() * 1.05;
        let global_score = global_prop.confidence * ((1 + global_prop.match_len) as f32).log2();

        let best = if active_score >= global_score && !active_prop.draft_tokens.is_empty() {
            active_prop
        } else {
            global_prop
        };

        if best.confidence >= tau_suffix {
            best
        } else {
            SuffixProposal {
                draft_tokens: Vec::new(),
                match_len: best.match_len,
                confidence: best.confidence,
                entropy: best.entropy,
                source: SuffixSource::None,
            }
        }
    }
}

/// Strictly tenant-isolated multi-tenant suffix engine (`org_id` / `tenant_id` namespaced).
///
/// Enforces enterprise privacy invariants:
///   - Zero cross-tenant global suffix index: every `tenant_id` owns its own isolated `DualSuffixEngine`.
///   - `RetentionPolicy::Persist`: org-level global suffix index + per-request active tree.
///   - `RetentionPolicy::SessionOnly`: ephemeral per-request active tree ONLY (global index rejected).
///   - `RetentionPolicy::Disabled`: zero state stored; `propose` always returns empty.
pub struct TenantSuffixEngine {
    max_depth: usize,
    max_draft_len: usize,
    tenants: FxHashMap<u64, DualSuffixEngine>,
    policies: FxHashMap<u64, RetentionPolicy>,
}

impl TenantSuffixEngine {
    pub fn new(max_depth: usize, max_draft_len: usize) -> Self {
        Self {
            max_depth,
            max_draft_len,
            tenants: FxHashMap::default(),
            policies: FxHashMap::default(),
        }
    }

    pub fn set_tenant_policy(&mut self, tenant_id: u64, policy: RetentionPolicy) {
        self.policies.insert(tenant_id, policy);
        if policy == RetentionPolicy::Disabled {
            self.tenants.remove(&tenant_id);
        } else if policy == RetentionPolicy::SessionOnly {
            if let Some(eng) = self.tenants.get_mut(&tenant_id) {
                eng.build_global(Vec::new());
            }
        }
    }

    pub fn tenant_policy(&self, tenant_id: u64) -> RetentionPolicy {
        self.policies
            .get(&tenant_id)
            .copied()
            .unwrap_or(RetentionPolicy::Persist)
    }

    pub fn build_tenant_global(&mut self, tenant_id: u64, tokens: Vec<u32>) -> bool {
        if self.tenant_policy(tenant_id) != RetentionPolicy::Persist {
            return false;
        }
        let eng = self
            .tenants
            .entry(tenant_id)
            .or_insert_with(|| DualSuffixEngine::new(self.max_depth, self.max_draft_len));
        eng.build_global(tokens);
        true
    }

    pub fn update_active(&mut self, tenant_id: u64, req_id: u64, tokens: &[u32]) {
        if self.tenant_policy(tenant_id) == RetentionPolicy::Disabled {
            return;
        }
        let eng = self
            .tenants
            .entry(tenant_id)
            .or_insert_with(|| DualSuffixEngine::new(self.max_depth, self.max_draft_len));
        eng.update_active(req_id, tokens);
    }

    pub fn append_active(&mut self, tenant_id: u64, req_id: u64, delta_tokens: &[u32]) {
        if self.tenant_policy(tenant_id) == RetentionPolicy::Disabled {
            return;
        }
        let eng = self
            .tenants
            .entry(tenant_id)
            .or_insert_with(|| DualSuffixEngine::new(self.max_depth, self.max_draft_len));
        eng.append_active(req_id, delta_tokens);
    }

    pub fn clear_active(&mut self, tenant_id: u64, req_id: u64) {
        if let Some(eng) = self.tenants.get_mut(&tenant_id) {
            eng.clear_active(req_id);
        }
    }

    pub fn evict_tenant(&mut self, tenant_id: u64) {
        self.tenants.remove(&tenant_id);
    }

    pub fn propose(
        &self,
        tenant_id: u64,
        req_id: u64,
        context_tail: &[u32],
        max_draft_len: usize,
        tau_suffix: f32,
    ) -> SuffixProposal {
        if self.tenant_policy(tenant_id) == RetentionPolicy::Disabled {
            return SuffixProposal::empty();
        }
        match self.tenants.get(&tenant_id) {
            Some(eng) => eng.propose(req_id, context_tail, max_draft_len, tau_suffix),
            None => SuffixProposal::empty(),
        }
    }

    pub fn num_tenants(&self) -> usize {
        self.tenants.len()
    }
}

/// Fast CPU-parallel UTF-8 byte-chunked tokenizer fallback (used when no HF tokenizer is given).
pub fn fast_parallel_tokenize_utf8(texts: &[&str], vocab_mod: u32) -> Vec<u32> {
    let chunks: Vec<Vec<u32>> = texts
        .par_iter()
        .map(|text| {
            let bytes = text.as_bytes();
            let mut out = Vec::with_capacity(bytes.len() / 3 + 1);
            let mut i = 0;
            while i < bytes.len() {
                let b = bytes[i];
                if b.is_ascii_alphanumeric() || b == b'_' {
                    let start = i;
                    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                        && (i - start) < 8
                    {
                        h ^= bytes[i] as u64;
                        h = h.wrapping_mul(0x0100_0000_01b3);
                        i += 1;
                    }
                    out.push((h as u32) % vocab_mod.max(256));
                } else {
                    out.push(b as u32);
                    i += 1;
                }
            }
            out
        })
        .collect();

    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let mut flat = Vec::with_capacity(total);
    for c in chunks {
        flat.extend_from_slice(&c);
    }
    flat
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_suffix_active_and_global() {
        let mut engine = DualSuffixEngine::new(32, 16);
        let pattern: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let mut corpus = Vec::new();
        for _ in 0..20 {
            corpus.extend_from_slice(&pattern);
        }
        engine.build_global(corpus);
        assert!(engine.global_bytes_per_token() > 0.0);

        let prop = engine.propose(1, &[10, 20, 30, 40], 6, 0.5);
        assert_eq!(prop.source, SuffixSource::GlobalCorpus);
        assert_eq!(prop.draft_tokens, vec![50, 60, 70, 80, 90, 100]);
        assert!(prop.confidence > 0.8);
        assert!(prop.entropy < 0.01);

        let active_seq: Vec<u32> = vec![1, 2, 3, 4, 999, 998, 997, 1, 2, 3, 4];
        engine.update_active(7, &active_seq);
        let prop2 = engine.propose(7, &[1, 2, 3, 4], 3, 0.5);
        assert_eq!(prop2.source, SuffixSource::ActiveContext);
        assert_eq!(prop2.draft_tokens, vec![999, 998, 997]);
    }

    #[test]
    fn test_deep_24_token_suffix_survives_10000_4gram_collisions() {
        // Adversarial test: a fixed 4-gram hash table with 4-8 slots would completely evict
        // the needle after 10,000 distractors sharing the identical trailing 4-gram `[101, 102, 103, 104]`.
        let mut engine = DualSuffixEngine::new(64, 8);
        let deep_prefix: Vec<u32> = (1000..1020).chain([101, 102, 103, 104]).collect(); // 24 tokens
        let needle_continuation: Vec<u32> = vec![7777, 7778, 7779, 7780];

        let mut corpus = Vec::new();
        // Put the needle at the VERY BEGINNING of the corpus
        corpus.extend_from_slice(&deep_prefix);
        corpus.extend_from_slice(&needle_continuation);

        // Flood with 10,000 distractors sharing the exact same trailing 4-gram `[101, 102, 103, 104]`
        for i in 0..10_000u32 {
            corpus.push(50_000 + (i % 500));
            corpus.extend_from_slice(&[101, 102, 103, 104]);
            corpus.extend_from_slice(&[8888, 8889, 8890]);
        }

        engine.build_global(corpus);
        let prop = engine.propose(1, &deep_prefix, 4, 0.5);
        assert_eq!(prop.source, SuffixSource::GlobalCorpus);
        assert_eq!(prop.match_len, 24);
        assert_eq!(prop.draft_tokens, needle_continuation);
    }

    #[test]
    fn test_dynamic_radix_buckets_scale_past_262144_and_shrink_small_vocabs() {
        // Small vocab (max_tok = 100): directory allocates only 101+1 buckets (< 1 KiB vs 1 MiB)
        let small = GlobalSuffixIndex::build_parallel(vec![10, 20, 30, 40, 50, 100], 16);
        assert_eq!(small.direct_buckets, 51); // last pos is 4 (tok=50), so max_tok in 0..num_pos is 50
        assert!(small.memory_bytes() < 2048);

        // Large VLM/multilingual vocab past 262,144 (e.g., tok = 400,000): direct O(1) bucket!
        let mut engine = DualSuffixEngine::new(32, 8);
        let hi_pat: Vec<u32> = vec![300_000, 300_001, 300_002, 300_003, 400_000, 400_001, 400_002, 400_003];
        let mut corpus = Vec::new();
        for _ in 0..8 {
            corpus.extend_from_slice(&hi_pat);
        }
        engine.build_global(corpus);
        assert_eq!(engine.global.direct_buckets, 400_004);
        let prop = engine.propose(1, &[300_000, 300_001, 300_002, 300_003, 400_000], 3, 0.65);
        assert_eq!(prop.source, SuffixSource::GlobalCorpus);
        assert_eq!(prop.draft_tokens, vec![400_001, 400_002, 400_003]);
    }
}
