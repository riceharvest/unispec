//! Flat open-addressed `VocabByteTrie` and deterministic adapter cache path hashing.
//!
//! Matches `python/unispec/runtime/core_1d_s2.py::GpuVocabByteTrie` and
//! `python/unispec/runtime/runtime.py::compute_adapter_cache_path` bit-for-bit.

use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const EOT_BYTE: usize = 256;
pub const EOS_BYTE: usize = 257;
pub const BYTE_VOCAB: usize = 258;
pub const CANONICAL_EOS_SENTINEL: &[u8] = b"\xff<eos>";

pub struct VocabByteTrie {
    pub vocab_size: usize,
    pub max_trie_depth: usize,
    pub max_walk_steps: usize,
    pub primary_eos_id: i32,
    pub eos_ids: Vec<i32>,
    /// Terminal token_id at each trie node (-1 if not a valid token).
    pub trie_tok: Vec<i32>,
    /// 256-bit child-existence bitmask per node (`[node * 4 + (b >> 6)]`).
    pub trie_child_bits: Vec<u64>,
    /// Open-addressed hash table `(node << 8) | byte -> child_node`.
    pub edge_keys: Vec<i64>,
    pub edge_vals: Vec<i32>,
    pub hash_mask: usize,
    pub max_probe: usize,
    /// Flat padded byte table `[V * max_trie_depth]` for fast training/lookup.
    pub vocab_byte_ids: Vec<u16>,
    pub vocab_byte_lens: Vec<u8>,
}

impl VocabByteTrie {
    pub fn build(
        vocab_bytes: &[Vec<u8>],
        eos_token_ids: &[i32],
        max_trie_depth: usize,
        max_walk_steps: usize,
    ) -> Self {
        let vocab_size = vocab_bytes.len();
        let primary_eos_id = eos_token_ids.first().copied().unwrap_or(-1);

        let mut children: Vec<FxHashMap<u8, i32>> = vec![FxHashMap::default()];
        let mut tok_ids: Vec<i32> = vec![-1];
        let mut vocab_byte_ids = vec![BYTE_VOCAB as u16; vocab_size * max_trie_depth];
        let mut vocab_byte_lens = vec![0u8; vocab_size];

        for (vid, raw) in vocab_bytes.iter().enumerate() {
            let base = vid * max_trie_depth;
            if raw.as_slice() == CANONICAL_EOS_SENTINEL {
                vocab_byte_ids[base] = EOS_BYTE as u16;
                vocab_byte_lens[vid] = 1;
                continue;
            }
            if raw.is_empty() {
                continue;
            }
            let trunc_len = raw.len().min(max_trie_depth);
            vocab_byte_lens[vid] = trunc_len as u8;
            for (j, &b) in raw[..trunc_len].iter().enumerate() {
                vocab_byte_ids[base + j] = b as u16;
            }
            let mut node: usize = 0;
            for &b in &raw[..trunc_len] {
                if let Some(&nxt) = children[node].get(&b) {
                    node = nxt as usize;
                } else {
                    let nxt = children.len() as i32;
                    children[node].insert(b, nxt);
                    children.push(FxHashMap::default());
                    tok_ids.push(-1);
                    node = nxt as usize;
                }
            }
            if tok_ids[node] < 0 {
                tok_ids[node] = vid as i32;
            }
        }

        let num_nodes = children.len();
        let mut trie_child_bits = vec![0u64; num_nodes * 4];
        let mut num_edges = 0usize;
        for (u, ch_map) in children.iter().enumerate() {
            num_edges += ch_map.len();
            for &b in ch_map.keys() {
                let word = (b >> 6) as usize;
                let bit = (b & 63) as u32;
                trie_child_bits[u * 4 + word] |= 1u64 << bit;
            }
        }

        let mut cap = 256usize;
        while cap < (num_edges * 3).max(256) {
            cap <<= 1;
        }
        let hash_mask = cap - 1;
        let mut edge_keys = vec![-1i64; cap];
        let mut edge_vals = vec![0i32; cap];
        let mut max_probe = 1usize;

        for (u, ch_map) in children.iter().enumerate() {
            for (&b, &v) in ch_map.iter() {
                let key = ((u as i64) << 8) | (b as i64);
                let mut slot = (((key as u64).wrapping_mul(2654435761u64) >> 4) as usize) & hash_mask;
                let mut probe = 1usize;
                while edge_keys[slot] != -1 {
                    slot = (slot + 1) & hash_mask;
                    probe += 1;
                }
                edge_keys[slot] = key;
                edge_vals[slot] = v;
                if probe > max_probe {
                    max_probe = probe;
                }
            }
        }

        Self {
            vocab_size,
            max_trie_depth,
            max_walk_steps,
            primary_eos_id,
            eos_ids: eos_token_ids.to_vec(),
            trie_tok: tok_ids,
            trie_child_bits,
            edge_keys,
            edge_vals,
            hash_mask,
            max_probe,
            vocab_byte_ids,
            vocab_byte_lens,
        }
    }

    #[inline]
    pub fn lookup_edge(&self, node: usize, byte_id: u8) -> Option<usize> {
        let key = ((node as i64) << 8) | (byte_id as i64);
        let mut slot = (((key as u64).wrapping_mul(2654435761u64) >> 4) as usize) & self.hash_mask;
        for _ in 0..self.max_probe {
            let k = self.edge_keys[slot];
            if k == key {
                return Some(self.edge_vals[slot] as usize);
            }
            if k == -1 {
                return None;
            }
            slot = (slot + 1) & self.hash_mask;
        }
        None
    }

    /// Mask invalid next-byte logits in-place (`-inf`) and return `(best_byte_id, best_logit)`.
    #[inline]
    pub fn mask_and_argmax(&self, node: usize, logits: &[f32; BYTE_VOCAB]) -> usize {
        let mut best_idx = EOT_BYTE;
        let mut best_val = f32::NEG_INFINITY;
        let base = node * 4;
        for w in 0..4 {
            let mut bits = self.trie_child_bits[base + w];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let b = (w << 6) + tz;
                let v = logits[b];
                if v > best_val {
                    best_val = v;
                    best_idx = b;
                }
                bits &= bits - 1;
            }
        }
        if self.trie_tok[node] >= 0 && logits[EOT_BYTE] > best_val {
            best_val = logits[EOT_BYTE];
            best_idx = EOT_BYTE;
        }
        if node == 0 && self.primary_eos_id >= 0 && logits[EOS_BYTE] > best_val {
            best_idx = EOS_BYTE;
        }
        best_idx
    }

    #[inline]
    pub fn token_bytes_slice(&self, tid: usize) -> (&[u16], usize) {
        let tid_c = tid.min(self.vocab_size.saturating_sub(1));
        let base = tid_c * self.max_trie_depth;
        let len = self.vocab_byte_lens[tid_c] as usize;
        (&self.vocab_byte_ids[base..base + self.max_trie_depth], len)
    }

    /// Greedily encode a deterministic byte continuation into up to `max_toks` valid vocab token IDs (<0.5 us).
    pub fn encode_greedy_prefix(&self, bytes: &[u8], max_toks: usize, out: &mut [i32]) -> usize {
        let mut pos = 0usize;
        let mut n_out = 0usize;
        let limit = max_toks.min(out.len());
        while pos < bytes.len() && n_out < limit {
            let mut node = 0usize;
            let mut best_tok = -1i32;
            let mut best_end = pos;
            for i in pos..bytes.len().min(pos + self.max_trie_depth) {
                if let Some(nxt) = self.lookup_edge(node, bytes[i]) {
                    node = nxt;
                    let t = self.trie_tok[node];
                    if t >= 0 {
                        best_tok = t;
                        best_end = i + 1;
                    }
                } else {
                    break;
                }
            }
            if best_tok < 0 || best_end == pos {
                break;
            }
            out[n_out] = best_tok;
            n_out += 1;
            pos = best_end;
        }
        n_out
    }

    /// Greedily encode an arbitrary UTF-8 workspace file buffer into token IDs (up to `max_toks`).
    pub fn encode_greedy_vec(&self, bytes: &[u8], max_toks: usize) -> Vec<i32> {
        let mut out = Vec::with_capacity((bytes.len() / 3).min(max_toks));
        let mut pos = 0usize;
        while pos < bytes.len() && out.len() < max_toks {
            let mut node = 0usize;
            let mut best_tok = -1i32;
            let mut best_end = pos;
            for i in pos..bytes.len().min(pos + self.max_trie_depth) {
                if let Some(nxt) = self.lookup_edge(node, bytes[i]) {
                    node = nxt;
                    let t = self.trie_tok[node];
                    if t >= 0 {
                        best_tok = t;
                        best_end = i + 1;
                    }
                } else {
                    break;
                }
            }
            if best_tok >= 0 && best_end > pos {
                out.push(best_tok);
                pos = best_end;
            } else {
                pos += 1;
            }
        }
        out
    }
}

/// Native JSON / Tool-Call Schema Byte Mask for `VocabByteTrie` (Rung 3 winner).
/// Auto-extracts quoted JSON keys from prompt schemas or accepts explicit schema keys via C-ABI,
/// and emits exact deterministic forced byte continuations when inside a JSON object key.
#[derive(Clone, Default)]
pub struct JsonSchemaByteMask {
    pub keys: Vec<Vec<u8>>,
}

impl JsonSchemaByteMask {
    pub fn new() -> Self {
        Self { keys: Vec::new() }
    }

    pub fn set_keys_from_csv(&mut self, csv: &str) {
        self.keys.clear();
        for part in csv.split(',') {
            let k = part.trim();
            if !k.is_empty() && k.len() <= 64 {
                let kb = k.as_bytes().to_vec();
                if !self.keys.contains(&kb) {
                    self.keys.push(kb);
                }
            }
        }
    }

    /// Auto-extract JSON object keys (`"some_key":`) from prompt bytes (e.g. tool definitions / JSON schemas).
    pub fn ingest_prompt_bytes(&mut self, text: &[u8]) {
        let n = text.len();
        let mut i = 0usize;
        while i + 3 < n && self.keys.len() < 128 {
            if text[i] == b'"' {
                let start = i + 1;
                let mut j = start;
                while j < n && j - start < 48 && text[j] != b'"' && text[j] != b'\n' && text[j] != b'\\' {
                    j += 1;
                }
                if j > start && j < n && text[j] == b'"' {
                    // Check if followed by optional spaces and ':'
                    let mut k = j + 1;
                    while k < n && (text[k] == b' ' || text[k] == b'\t') {
                        k += 1;
                    }
                    if k < n && text[k] == b':' {
                        let cand = &text[start..j];
                        if cand.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
                            let kv = cand.to_vec();
                            if !self.keys.contains(&kv) {
                                self.keys.push(kv);
                            }
                        }
                    }
                    i = j + 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    /// If `tail_bytes` is currently mid-key inside `{"...` or `, "...`, return the forced deterministic suffix bytes.
    pub fn forced_continuation_bytes(&self, tail_bytes: &[u8]) -> Option<Vec<u8>> {
        if self.keys.is_empty() || tail_bytes.is_empty() {
            return None;
        }
        // Find most recent unescaped quote '"' within last 48 bytes
        let start_scan = tail_bytes.len().saturating_sub(48);
        let mut q_pos: Option<usize> = None;
        for idx in (start_scan..tail_bytes.len()).rev() {
            if tail_bytes[idx] == b'"' {
                q_pos = Some(idx);
                break;
            }
            if tail_bytes[idx] == b':' || tail_bytes[idx] == b'}' || tail_bytes[idx] == b']' {
                return None; // Not inside an open key quote
            }
        }
        let qp = q_pos?;
        // Verify opening quote is preceded by '{' or ',' (ignoring whitespace)
        let mut prev = qp;
        let mut is_key_pos = false;
        while prev > 0 {
            prev -= 1;
            let b = tail_bytes[prev];
            if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
                continue;
            }
            if b == b'{' || b == b',' {
                is_key_pos = true;
            }
            break;
        }
        if !is_key_pos {
            return None;
        }
        let pfx = &tail_bytes[qp + 1..];
        if pfx.is_empty() {
            return None; // Wait for at least 1 key char so we only fire on unambiguous completions
        }
        let matches: Vec<&[u8]> = self
            .keys
            .iter()
            .map(|k| k.as_slice())
            .filter(|k| k.starts_with(pfx) && k.len() >= pfx.len())
            .collect();
        if matches.is_empty() {
            return None;
        }
        if matches.len() == 1 {
            let rem = &matches[0][pfx.len()..];
            let mut out = Vec::with_capacity(rem.len() + 3);
            out.extend_from_slice(rem);
            out.extend_from_slice(b"\": ");
            return Some(out);
        }
        // Multiple keys share a longer common prefix
        let mut lcp_len = matches[0].len();
        for m in &matches[1..] {
            lcp_len = lcp_len.min(m.len());
            for idx in 0..lcp_len {
                if matches[0][idx] != m[idx] {
                    lcp_len = idx;
                    break;
                }
            }
        }
        if lcp_len > pfx.len() {
            Some(matches[0][pfx.len()..lcp_len].to_vec())
        } else {
            None
        }
    }
}

/// Deterministic adapter cache path matching Python's `compute_adapter_cache_path`.
pub fn compute_adapter_cache_path(
    cache_dir: &Path,
    vocab_bytes: &[Vec<u8>],
    hidden_dim: usize,
    model_id: Option<&str>,
) -> PathBuf {
    let mut h = Sha256::new();
    for b in vocab_bytes {
        h.update(b);
        h.update([0u8]);
    }
    let digest = h.finalize();
    let vhash = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let raw_id = model_id.unwrap_or("model");
    let mut mh = Sha256::new();
    mh.update(raw_id.as_bytes());
    let m_digest = mh.finalize();
    let mhash = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        m_digest[0], m_digest[1], m_digest[2], m_digest[3]
    );
    let mut safe = String::with_capacity(raw_id.len());
    let mut prev_us = false;
    for ch in raw_id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || ch == '-' {
            safe.push(ch);
            prev_us = false;
        } else if !prev_us {
            safe.push('_');
            prev_us = true;
        }
    }
    let safe_trimmed = safe.trim_matches('_');
    let safe_id = if safe_trimmed.is_empty() {
        "model"
    } else {
        &safe_trimmed[..safe_trimmed.len().min(32)]
    };
    cache_dir.join(format!("{}_{}_{}_d{}.safetensors", safe_id, mhash, vhash, hidden_dim))
}
