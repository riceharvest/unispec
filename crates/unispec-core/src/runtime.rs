//! Native Rust `NativeUniSpecRuntime` implementing the exact 4-hook zero-weight contract:
//! `mount` -> `observe` -> `propose` -> `on_finish` (+ Tier-1 4K suffix early-exit & prefix stitch,
//! background `std::thread` self-learning, and cross-engine `.safetensors` adapter persistence).
//! Dynamically supports `25M` (`6L × 512d`) and `50M` (`8L × 640d + 384d ByteHead + every_step_z`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex, OnceLock,
};
use std::time::Instant;

use half::bf16;

/// Deterministic non-zero 64-bit FNV-1a tag for tenant isolation keys.
#[inline]
pub fn tenant_hash(tenant_id: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in tenant_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    if h == 0 { 1 } else { h }
}

use crate::core_1d_s2::{
    vecmat_add_eye, Core1DS2Weights, ModelDims, OnlineAdapter, BRIDGE_BOTTLENECK,
    BRIDGE_EMA_WARMUP, CTX_BRIDGE_WINDOW, K_HORIZONS, MAX_D_U,
};
#[cfg(feature = "cuda")]
use crate::cuda_backend::{CudaCore1DS2, CudaOnlineTrainer, MAX_CUDA_SLOTS};
#[cfg(feature = "metal")]
use crate::metal_backend::MetalCore1DS2;
use crate::online_trainer::{AsyncRustTrainer, ReplaySample};
use crate::vocab_trie::{compute_adapter_cache_path, JsonSchemaByteMask, VocabByteTrie};
#[cfg(feature = "levelzero")]
use crate::l0_backend::{L0Core1DS2, MAX_L0_SLOTS};
#[cfg(feature = "vulkan")]
use crate::vulkan_backend::{VulkanCore1DS2, MAX_VULKAN_SLOTS};

pub const DEFAULT_MAX_SLOTS: usize = 64;
pub const TIER1_WINDOW: usize = 65536;
/// Loopy-style dynamic copy-lookup extension steps (`16 / 32 / 64 / 128` total verify window).
pub const LOOKUP_STEPS: [usize; 4] = [0, 16, 48, 112];
pub const LOOKUP_MAX_MATCH: usize = 32;
pub const LOOKUP_MIN_MATCH: usize = 3;
pub const LOOKUP_HI_MIN_MATCH: usize = 8;
pub const LOOKUP_STRONG_MATCH: usize = 12;
pub const LOOKUP_STRONG_LEVEL: usize = 3;
pub const LOOKUP_RAMP: usize = 2;

/// Up to `n` tokens following the most recent earlier occurrence of the longest ending of `text`
/// (in `[min_match, LOOKUP_MAX_MATCH]`), plus that ending's length. Mirrors `loopy` `glimmer.rs`.
pub fn lookup_continuation(text: &[i32], min_match: usize, n: usize) -> (Vec<i32>, usize) {
    let len = text.len();
    if len < 2 || n == 0 {
        return (Vec::new(), 0);
    }
    let last = text[len - 1];
    if last < 0 {
        return (Vec::new(), 0);
    }
    let (mut best_len, mut best_end) = (0usize, 0usize);
    for end in (1..len).rev() {
        if text[end - 1] != last {
            continue;
        }
        let mut l = 1usize;
        while l < LOOKUP_MAX_MATCH && l < end && text[end - 1 - l] >= 0 && text[end - 1 - l] == text[len - 1 - l] {
            l += 1;
        }
        if l > best_len {
            best_len = l;
            best_end = end;
            if l == LOOKUP_MAX_MATCH {
                break;
            }
        }
    }
    if best_len < min_match.max(1) {
        return (Vec::new(), best_len);
    }
    let end_hi = len.min(best_end + n);
    let mut out = Vec::with_capacity(end_hi - best_end);
    for &tok in &text[best_end..end_hi] {
        if tok < 0 {
            break;
        }
        out.push(tok);
    }
    (out, best_len)
}

/// Compute frontier Shannon entropy `H_t` (nats) and top-2 probability margin `m_t = p_1 - p_2`
/// from up to 16 verifier log-probabilities. Safe against `NaN`/`Inf` and arbitrary logprob offsets.
pub fn compute_top16_entropy_margin(lps: &[f32]) -> (f32, f32) {
    let n = lps.len().min(16);
    if n == 0 {
        return (0.0, 1.0);
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in &lps[..n] {
        if v.is_finite() && v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return (0.0, 1.0);
    }
    let mut ps = [0.0f32; 16];
    let mut sum_e = 0.0f32;
    for i in 0..n {
        let v = lps[i];
        if v.is_finite() {
            let e = (v - mx).clamp(-80.0, 0.0).exp();
            ps[i] = e;
            sum_e += e;
        }
    }
    if sum_e <= 1e-12 || !sum_e.is_finite() {
        return (0.0, 1.0);
    }
    let inv = 1.0 / sum_e;
    let mut ent = 0.0f32;
    let mut p1 = 0.0f32;
    let mut p2 = 0.0f32;
    for &raw_p in &ps[..n] {
        let p = raw_p * inv;
        if p > 1e-9 {
            ent -= p * p.ln();
        }
        if p >= p1 {
            p2 = p1;
            p1 = p;
        } else if p > p2 {
            p2 = p;
        }
    }
    (ent.clamp(0.0, (n as f32).ln().max(0.0)), (p1 - p2).clamp(0.0, 1.0))
}

static ACTIVE_ADAPTER_PATHS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
static HANDLE_SEQ: AtomicUsize = AtomicUsize::new(1);

fn claim_adapter_cache_path(base: PathBuf) -> PathBuf {
    let reg = ACTIVE_ADAPTER_PATHS.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
    if guard.insert(base.clone()) {
        return base;
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("adapter");
    let ext = base
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("safetensors");
    let parent = base.parent().unwrap_or_else(|| Path::new("."));
    let unique = loop {
        let seq = HANDLE_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!("{}_h{}.{}", stem, seq, ext));
        if guard.insert(cand.clone()) {
            break cand;
        }
    };
    eprintln!(
        "[unispec] WARNING: adapter cache path '{}' is already claimed by another active handle in this process; \
         using isolated save path '{}' to prevent silent overwrite. \
         Tip: share one UniSpecRuntime handle with slot_id=0..{} instead of creating one handle per slot.",
        base.display(),
        unique.display(),
        DEFAULT_MAX_SLOTS - 1
    );
    unique
}

fn release_adapter_cache_path(path: &Path) {
    if let Some(reg) = ACTIVE_ADAPTER_PATHS.get() {
        let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(path);
    }
}

/// Compute cosine-distance velocity `1 - cos(h_cur, h_prev)` in `[0.0, 2.0]` (strided when large for <5 us).
pub fn compute_hidden_velocity(h_cur: &[f32], h_prev: &[f32]) -> f32 {
    let n = h_cur.len().min(h_prev.len());
    if n == 0 {
        return 0.0;
    }
    let stride = (n / 1024).max(1);
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut i = 0;
    while i < n {
        let a = h_cur[i];
        let b = h_prev[i];
        if a.is_finite() && b.is_finite() {
            let af = a.clamp(-1e4, 1e4) as f64;
            let bf = b.clamp(-1e4, 1e4) as f64;
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
        }
        i += stride;
    }
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    let cos = (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0);
    (1.0 - cos) as f32
}

struct SlotState {
    committed_state: Vec<f32>, // [n_layers * d_u]
    committed_z: Vec<f32>,     // [d_u]
    prev_x_base: Vec<f32>,     // [d_u] causal pre-out_norm residual for Gear-2 w2 LoRA
    prev_mlp_act: Vec<f32>,    // [mlp_inter] causal top-layer SwiGLU activation
    has_prev_gear2: bool,
    last_h: Vec<f32>,
    has_h: bool,
    h_dirty_ctx: bool,         // true when last_h has not yet been pushed into GPU d_slot_ctx
    ctx_ring: Vec<f32>,        // [CTX_BRIDGE_WINDOW * BRIDGE_BOTTLENECK]
    ctx_ptr: usize,
    ctx_len: usize,
    hist: Vec<i32>,
    hist_base: u64,
    bigram_pos: rustc_hash::FxHashMap<u64, Vec<u32>>,
    byte_tail: Vec<u8>,
    json_mask: JsonSchemaByteMask,
    last_draft_logit_p: [f32; K_HORIZONS],
    last_draft_z_eff: Vec<f32>, // [K_HORIZONS * d_u]
    last_draft_ent_feat: f32,
    last_draft_mgn_feat: f32,
    last_draft_vel_feat: f32,
    last_drafts: [i32; K_HORIZONS],
    last_draft_k: usize,
    last_draft_from_tier1: bool,
    last_draft_t1_mlen: usize,
    last_entropy: f32,
    last_margin: f32,
    entropy_ema: f32,
    margin_ema: f32,
    has_stream_telemetry: bool,
    last_h_vel: f32,
    h_vel_ema: f32,
    has_h_vel: bool,
    lookup_level: usize,
    last_n_block: usize,
    last_n_more: usize,
    pending_neural_toks: Vec<i32>,
    last_hv_top: [(i32, f32); 8],
    last_hv_count: usize,
    prev_hv_feat: Vec<f32>,
    has_prev_hv_feat: bool,
    last_root_bytes: [i32; 3],
    last_root_probs: [f32; 3],
    last_step1_root_bytes: [i32; 3],
    last_step1_root_probs: [f32; 3],
    last_bg_tok0: i32,
    hv_overrode_d0: bool,
    tenant_id: Option<String>,
    tenant_tag: u64,
}

impl SlotState {
    fn new(dims: ModelDims, hidden_dim: usize) -> Self {
        Self {
            committed_state: vec![0.0f32; dims.n_layers * dims.d_u],
            committed_z: vec![0.0f32; dims.d_u],
            prev_x_base: vec![0.0f32; dims.d_u],
            prev_mlp_act: vec![0.0f32; dims.mlp_inter],
            has_prev_gear2: false,
            last_h: vec![0.0f32; hidden_dim],
            has_h: false,
            h_dirty_ctx: false,
            ctx_ring: if hidden_dim > 0 { vec![0.0f32; CTX_BRIDGE_WINDOW * BRIDGE_BOTTLENECK] } else { Vec::new() },
            ctx_ptr: 0,
            ctx_len: 0,
            hist: Vec::with_capacity(TIER1_WINDOW),
            hist_base: 0,
            bigram_pos: rustc_hash::FxHashMap::default(),
            byte_tail: Vec::with_capacity(128),
            json_mask: JsonSchemaByteMask::new(),
            last_draft_logit_p: [0.0f32; K_HORIZONS],
            last_draft_z_eff: vec![0.0f32; K_HORIZONS * dims.d_u],
            last_draft_ent_feat: 0.0,
            last_draft_mgn_feat: 0.0,
            last_draft_vel_feat: 0.0,
            last_drafts: [-1i32; K_HORIZONS],
            last_draft_k: 0,
            last_draft_from_tier1: false,
            last_draft_t1_mlen: 0,
            last_entropy: 0.0,
            last_margin: 1.0,
            entropy_ema: 1.0,
            margin_ema: 0.5,
            has_stream_telemetry: false,
            last_h_vel: 0.0,
            h_vel_ema: 0.25,
            has_h_vel: false,
            lookup_level: 0,
            last_n_block: 0,
            last_n_more: 0,
            pending_neural_toks: Vec::with_capacity(64),
            last_hv_top: [(-1, 0.0); 8],
            last_hv_count: 0,
            prev_hv_feat: vec![0.0f32; dims.d_u + if hidden_dim > 0 { BRIDGE_BOTTLENECK } else { 0 }],
            has_prev_hv_feat: false,
            last_root_bytes: [-1i32; 3],
            last_root_probs: [0.0f32; 3],
            last_step1_root_bytes: [-1i32; 3],
            last_step1_root_probs: [0.0f32; 3],
            last_bg_tok0: -1,
            hv_overrode_d0: false,
            tenant_id: None,
            tenant_tag: 0,
        }
    }

    fn reset(&mut self) {
        self.committed_state.fill(0.0);
        self.committed_z.fill(0.0);
        self.prev_x_base.fill(0.0);
        self.prev_mlp_act.fill(0.0);
        self.has_prev_gear2 = false;
        self.last_h.fill(0.0);
        self.has_h = false;
        self.h_dirty_ctx = false;
        self.ctx_ring.fill(0.0);
        self.ctx_ptr = 0;
        self.ctx_len = 0;
        self.hist.clear();
        self.hist_base = 0;
        self.bigram_pos.clear();
        self.byte_tail.clear();
        self.json_mask.keys.clear();
        self.last_draft_logit_p = [0.0f32; K_HORIZONS];
        self.last_draft_z_eff.fill(0.0);
        self.last_draft_ent_feat = 0.0;
        self.last_draft_mgn_feat = 0.0;
        self.last_draft_vel_feat = 0.0;
        self.last_drafts = [-1i32; K_HORIZONS];
        self.last_draft_k = 0;
        self.last_draft_from_tier1 = false;
        self.last_draft_t1_mlen = 0;
        self.last_entropy = 0.0;
        self.last_margin = 1.0;
        self.entropy_ema = 1.0;
        self.margin_ema = 0.5;
        self.has_stream_telemetry = false;
        self.last_h_vel = 0.0;
        self.h_vel_ema = 0.25;
        self.has_h_vel = false;
        self.lookup_level = 0;
        self.last_n_block = 0;
        self.last_n_more = 0;
        self.pending_neural_toks.clear();
        self.last_hv_top = [(-1, 0.0); 8];
        self.last_hv_count = 0;
        self.prev_hv_feat.fill(0.0);
        self.has_prev_hv_feat = false;
        self.last_root_bytes = [-1i32; 3];
        self.last_root_probs = [0.0f32; 3];
        self.last_step1_root_bytes = [-1i32; 3];
        self.last_step1_root_probs = [0.0f32; 3];
        self.last_bg_tok0 = -1;
        self.hv_overrode_d0 = false;
    }

    #[inline]
    fn push_ctx_u(&mut self, u_slice: &[f32]) {
        if self.ctx_ring.is_empty() || u_slice.len() < BRIDGE_BOTTLENECK {
            return;
        }
        let ptr = self.ctx_ptr;
        let dst = &mut self.ctx_ring[ptr * BRIDGE_BOTTLENECK..(ptr + 1) * BRIDGE_BOTTLENECK];
        dst.copy_from_slice(&u_slice[..BRIDGE_BOTTLENECK]);
        self.ctx_ptr = (ptr + 1) % CTX_BRIDGE_WINDOW;
        self.ctx_len = (self.ctx_len + 1).min(CTX_BRIDGE_WINDOW);
    }

    fn snapshot_ctx_window(&self) -> Option<Arc<[f32]>> {
        if self.ctx_len == 0 || self.ctx_ring.is_empty() {
            return None;
        }
        let len = self.ctx_len.min(CTX_BRIDGE_WINDOW);
        Some(Arc::from(&self.ctx_ring[..len * BRIDGE_BOTTLENECK]))
    }

    #[inline]
    fn record_stream_telemetry(&mut self, ent: f32, mgn: f32) {
        if !ent.is_finite() || !mgn.is_finite() {
            return;
        }
        let e = ent.clamp(0.0, 2.8);
        let m = mgn.clamp(0.0, 1.0);
        self.last_entropy = e;
        self.last_margin = m;
        if !self.has_stream_telemetry {
            self.entropy_ema = e;
            self.margin_ema = m;
            self.has_stream_telemetry = true;
        } else {
            self.entropy_ema = self.entropy_ema * 0.70 + e * 0.30;
            self.margin_ema = self.margin_ema * 0.70 + m * 0.30;
        }
    }

    #[inline]
    fn record_h_velocity(&mut self, vel: f32) {
        if !vel.is_finite() {
            return;
        }
        let v = vel.clamp(0.0, 2.0);
        self.last_h_vel = v;
        if !self.has_h_vel {
            self.h_vel_ema = v;
            self.has_h_vel = true;
        } else {
            self.h_vel_ema = self.h_vel_ema * 0.70 + v * 0.30;
        }
    }

    #[inline]
    fn stream_conf_features(&self) -> (f32, f32, f32) {
        let (ef, mf) = if !self.has_stream_telemetry {
            (0.0, 0.0)
        } else {
            ((self.entropy_ema - 1.0).clamp(-2.0, 2.0), (self.margin_ema - 0.5).clamp(-0.5, 0.5))
        };
        let vf = if !self.has_h_vel {
            0.0
        } else {
            (self.last_h_vel - self.h_vel_ema).clamp(-1.0, 1.0)
        };
        (ef, mf, vf)
    }

    #[inline]
    fn modulate_tail_thresh(&self, base_thresh: f32) -> f32 {
        if !self.has_stream_telemetry {
            return base_thresh;
        }
        // Low target entropy / high top-2 margin -> relax tail gate to draft deeper.
        // High target entropy -> tighten tail gate to prune hopeless tail drafts.
        let mut scale = 1.0f32;
        if self.entropy_ema < 0.70 && self.margin_ema > 0.60 {
            let t = ((0.70 - self.entropy_ema) / 0.70).clamp(0.0, 1.0);
            scale = 1.0 - 0.28 * t;
        } else if self.entropy_ema > 1.60 {
            let t = ((self.entropy_ema - 1.60) / 1.0).clamp(0.0, 1.0);
            scale = 1.0 + 0.28 * t;
        }
        (base_thresh * scale).clamp(0.10, 0.38)
    }

    fn queue_pending_neural(&mut self, toks: &[i32]) {
        const MAX_PENDING: usize = 32;
        self.pending_neural_toks.extend_from_slice(toks);
        if self.pending_neural_toks.len() > MAX_PENDING {
            let excess = self.pending_neural_toks.len() - MAX_PENDING;
            self.pending_neural_toks.drain(0..excess);
        }
    }

    fn append_bytes_from_tokens(&mut self, trie: &VocabByteTrie, toks: &[i32]) {
        for &t in toks {
            if t >= 0 {
                let (bs, bl) = trie.token_bytes_slice(t as usize);
                for &u in &bs[..bl] {
                    if u < 256 {
                        self.byte_tail.push(u as u8);
                    }
                }
            }
        }
        if self.byte_tail.len() > 64 {
            let drop_n = self.byte_tail.len() - 64;
            self.byte_tail.drain(0..drop_n);
        }
    }

    fn append_hist(&mut self, toks: &[i32]) {
        const BUCKET_MAX: usize = 256;
        const BUCKET_KEEP: usize = 192;
        for &t in toks {
            if t >= 0 {
                if self.hist.len() >= TIER1_WINDOW {
                    let drop_n = self.hist.len() - TIER1_WINDOW + 1;
                    self.hist.drain(0..drop_n);
                    self.hist_base = self.hist_base.wrapping_add(drop_n as u64);
                }
                let prev_opt = self.hist.last().copied();
                let idx = self.hist.len();
                self.hist.push(t);
                if let Some(prev) = prev_opt {
                    let key = ((prev as u32 as u64) << 32) | (t as u32 as u64);
                    let gpos = (self.hist_base + idx as u64) as u32;
                    let v = self.bigram_pos.entry(key).or_default();
                    v.push(gpos);
                    if v.len() > BUCKET_MAX {
                        let cut = v.len() - BUCKET_KEEP;
                        v.drain(0..cut);
                    }
                }
            }
        }
    }

    /// O(1) bigram-indexed longest-suffix continuation over `hist` (or `[hist || extra]`), matching
    /// `lookup_continuation` semantics without O(N) scanning 64K token histories.
    fn lookup_continuation_indexed(&self, extra: &[i32], min_match: usize, n_want: usize) -> (Vec<i32>, usize) {
        let hlen = self.hist.len();
        let elen = extra.len();
        let total = hlen + elen;
        if total < 3 || n_want == 0 {
            return (Vec::new(), 0);
        }
        let get = |idx: usize| -> i32 {
            if idx < hlen { self.hist[idx] } else { extra[idx - hlen] }
        };
        let t_prev = get(total - 2);
        let t_last = get(total - 1);
        if t_prev < 0 || t_last < 0 {
            return (Vec::new(), 0);
        }
        let key = ((t_prev as u32 as u64) << 32) | (t_last as u32 as u64);
        let base = self.hist_base;
        let mut best_len = 0usize;
        let mut best_end = 0usize; // index right AFTER matched suffix in virtual `[hist || extra]`

        // Check extra-overlapping positions (at most `elen` positions, typically <= 15)
        for end in (hlen.saturating_add(1)..total).rev() {
            if get(end - 1) != t_last || get(end - 2) != t_prev {
                continue;
            }
            let mut l = 2usize;
            let max_l = LOOKUP_MAX_MATCH.min(end);
            while l < max_l && get(end - 1 - l) >= 0 && get(end - 1 - l) == get(total - 1 - l) {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_end = end;
                if l == LOOKUP_MAX_MATCH {
                    break;
                }
            }
        }
        // O(1) bigram lookup into the 64K `hist` ring
        if best_len < LOOKUP_MAX_MATCH {
            if let Some(cands) = self.bigram_pos.get(&key) {
                for &gpos_u32 in cands.iter().rev() {
                    let gpos = gpos_u32 as u64;
                    if gpos <= base {
                        break;
                    }
                    let end_idx = (gpos - base) as usize; // hist[end_idx] == t_last, hist[end_idx-1] == t_prev
                    let end = end_idx + 1;
                    if end >= total {
                        continue;
                    }
                    let mut l = 2usize;
                    let max_l = LOOKUP_MAX_MATCH.min(end);
                    while l < max_l && get(end - 1 - l) >= 0 && get(end - 1 - l) == get(total - 1 - l) {
                        l += 1;
                    }
                    if l > best_len {
                        best_len = l;
                        best_end = end;
                        if l == LOOKUP_MAX_MATCH {
                            break;
                        }
                    }
                }
            }
        }
        if best_len < min_match.max(2) {
            return (Vec::new(), best_len);
        }
        let end_hi = total.min(best_end + n_want);
        let mut out = Vec::with_capacity(end_hi - best_end);
        for idx in best_end..end_hi {
            let tok = get(idx);
            if tok < 0 {
                break;
            }
            out.push(tok);
        }
        (out, best_len)
    }

    /// Exact Tier-1 local suffix matcher over the trailing 64K window (`n_gram` 8 -> 2) via O(1) bigram index.
    /// Returns `(n_drafts, best_match_len)`.
    fn propose_tier1_with_mlen(&self, k_max: usize, out: &mut [i32]) -> (usize, usize) {
        let n = self.hist.len();
        if n < 4 || k_max == 0 {
            return (0, 0);
        }
        let key = ((self.hist[n - 2] as u32 as u64) << 32) | (self.hist[n - 1] as u32 as u64);
        let Some(cands) = self.bigram_pos.get(&key) else {
            return (0, 0);
        };
        let base = self.hist_base;
        let mut best_mlen = 0usize;
        let mut best_end = 0usize;
        for &gpos_u32 in cands.iter().rev() {
            let gpos = gpos_u32 as u64;
            if gpos <= base {
                break;
            }
            let end_idx = (gpos - base) as usize;
            if end_idx + 1 >= n {
                continue;
            }
            // hist[end_idx - 1] == hist[n - 2] and hist[end_idx] == hist[n - 1] already hold.
            let mut mlen = 2usize;
            let max_ext = 8usize.min(end_idx + 1).min(n);
            while mlen < max_ext && self.hist[end_idx - mlen] == self.hist[n - 1 - mlen] {
                mlen += 1;
            }
            if mlen > best_mlen {
                best_mlen = mlen;
                best_end = end_idx;
                if best_mlen == 8 {
                    break;
                }
            }
        }
        if best_mlen < 2 {
            return (0, 0);
        }
        let mlen_cap = match best_mlen {
            4.. => k_max,
            3 => k_max.min(9),
            _ => k_max.min(2),
        };
        let avail = (n - (best_end + 1)).min(mlen_cap);
        for j in 0..avail {
            out[j] = self.hist[best_end + 1 + j];
        }
        (avail, best_mlen)
    }

    fn propose_tier1(&self, k_max: usize, out: &mut [i32]) -> usize {
        self.propose_tier1_with_mlen(k_max, out).0
    }

    /// Collect up to 4 competing next-token candidates for Soft Tier-1 Semantic Pointer fusion (O(1) bigram index).
    fn propose_tier1_candidates(&self, out_cands: &mut [i32; 4]) -> usize {
        let n = self.hist.len();
        if n < 4 {
            return 0;
        }
        let key = ((self.hist[n - 2] as u32 as u64) << 32) | (self.hist[n - 1] as u32 as u64);
        let Some(cands) = self.bigram_pos.get(&key) else {
            return 0;
        };
        let base = self.hist_base;
        for target_mlen in (2..=4usize).rev() {
            if n <= target_mlen {
                continue;
            }
            let mut count = 0usize;
            for &gpos_u32 in cands.iter().rev() {
                let gpos = gpos_u32 as u64;
                if gpos <= base {
                    break;
                }
                let end_idx = (gpos - base) as usize;
                if end_idx + 1 >= n || end_idx + 1 < target_mlen {
                    continue;
                }
                let mut ok = true;
                for d in 2..target_mlen {
                    if self.hist[end_idx - d] != self.hist[n - 1 - d] {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let cand = self.hist[end_idx + 1];
                if cand >= 0 && !out_cands[..count].contains(&cand) {
                    out_cands[count] = cand;
                    count += 1;
                    if count == 4 {
                        break;
                    }
                }
            }
            if count > 0 {
                return count;
            }
        }
        0
    }
}

/// 64 KB direct-mapped Episodic Mistake-Proofing Cache (4,096 slots x 16 B),
/// partitioned by `tenant_tag` so cross-tenant corrections never bleed across tenants.
pub struct EpisodicMistakeCache {
    keys: Vec<u64>,
    tenant_tags: Vec<u64>,
    corrections: Vec<i32>,
    pub hits: usize,
    pub stores: usize,
}

impl EpisodicMistakeCache {
    pub const CAP: usize = 4096;

    pub fn new() -> Self {
        Self {
            keys: vec![0u64; Self::CAP],
            tenant_tags: vec![0u64; Self::CAP],
            corrections: vec![-1i32; Self::CAP],
            hits: 0,
            stores: 0,
        }
    }

    #[inline]
    fn hash_key(tenant_tag: u64, ctx3: [i32; 3], rejected_draft: i32) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ tenant_tag;
        h = h.wrapping_mul(0x100000001b3);
        for v in [ctx3[0], ctx3[1], ctx3[2], rejected_draft] {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        if h == 0 { 1 } else { h }
    }

    #[inline]
    pub fn record(&mut self, ctx3: [i32; 3], rejected_draft: i32, bonus_tok: i32) {
        self.record_for_tenant(0, ctx3, rejected_draft, bonus_tok);
    }

    #[inline]
    pub fn record_for_tenant(&mut self, tenant_tag: u64, ctx3: [i32; 3], rejected_draft: i32, bonus_tok: i32) {
        if rejected_draft < 0 || bonus_tok < 0 || rejected_draft == bonus_tok {
            return;
        }
        let k = Self::hash_key(tenant_tag, ctx3, rejected_draft);
        let slot = (k as usize) & (Self::CAP - 1);
        self.keys[slot] = k;
        self.tenant_tags[slot] = tenant_tag;
        self.corrections[slot] = bonus_tok;
        self.stores += 1;
    }

    #[inline]
    pub fn lookup(&mut self, ctx3: [i32; 3], proposed_draft: i32) -> Option<i32> {
        self.lookup_for_tenant(0, ctx3, proposed_draft)
    }

    #[inline]
    pub fn lookup_for_tenant(&mut self, tenant_tag: u64, ctx3: [i32; 3], proposed_draft: i32) -> Option<i32> {
        if proposed_draft < 0 {
            return None;
        }
        let k = Self::hash_key(tenant_tag, ctx3, proposed_draft);
        let slot = (k as usize) & (Self::CAP - 1);
        if self.keys[slot] == k && self.tenant_tags[slot] == tenant_tag && self.corrections[slot] >= 0 {
            self.hits += 1;
            Some(self.corrections[slot])
        } else {
            None
        }
    }

    pub fn purge_tenant(&mut self, tenant_tag: u64) -> usize {
        if tenant_tag == 0 {
            return 0;
        }
        let mut cleared = 0usize;
        for i in 0..Self::CAP {
            if self.tenant_tags[i] == tenant_tag && self.keys[i] != 0 {
                self.keys[i] = 0;
                self.tenant_tags[i] = 0;
                self.corrections[i] = -1;
                cleared += 1;
            }
        }
        cleared
    }
}

/// Tiny ~12 KB online log-odds residual confidence head (`K_HORIZONS x (d_u + 1)` floats).
/// Trained via exact BCE against the verifier's `accepted_mask` in <2 us on CPU.
pub struct OnlineConfidenceHead {
    pub d_u: usize,
    pub w: Vec<f32>, // [K_HORIZONS * d_u]
    pub b: [f32; K_HORIZONS],
    pub w_ent: [f32; K_HORIZONS],
    pub w_mgn: [f32; K_HORIZONS],
    pub w_vel: [f32; K_HORIZONS],
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: [f32; K_HORIZONS],
    vb: [f32; K_HORIZONS],
    mw_ent: [f32; K_HORIZONS],
    vw_ent: [f32; K_HORIZONS],
    mw_mgn: [f32; K_HORIZONS],
    vw_mgn: [f32; K_HORIZONS],
    mw_vel: [f32; K_HORIZONS],
    vw_vel: [f32; K_HORIZONS],
    steps: [usize; K_HORIZONS],
}

impl OnlineConfidenceHead {
    pub fn from_adapter(ad: &OnlineAdapter) -> Self {
        let d_u = ad.d_u;
        let mut w = vec![0.0f32; K_HORIZONS * d_u];
        let mut b = [0.0f32; K_HORIZONS];
        let mut w_ent = [0.0f32; K_HORIZONS];
        let mut w_mgn = [0.0f32; K_HORIZONS];
        let mut w_vel = [0.0f32; K_HORIZONS];
        if ad.conf_w.len() == K_HORIZONS * d_u && ad.conf_b.len() == K_HORIZONS {
            w.copy_from_slice(&ad.conf_w);
            b.copy_from_slice(&ad.conf_b);
        }
        if ad.conf_w_ent.len() == K_HORIZONS && ad.conf_w_mgn.len() == K_HORIZONS {
            w_ent.copy_from_slice(&ad.conf_w_ent);
            w_mgn.copy_from_slice(&ad.conf_w_mgn);
        }
        if ad.conf_w_vel.len() == K_HORIZONS {
            w_vel.copy_from_slice(&ad.conf_w_vel);
        }
        Self {
            d_u,
            w,
            b,
            w_ent,
            w_mgn,
            w_vel,
            mw: vec![0.0f32; K_HORIZONS * d_u],
            vw: vec![0.0f32; K_HORIZONS * d_u],
            mb: [0.0f32; K_HORIZONS],
            vb: [0.0f32; K_HORIZONS],
            mw_ent: [0.0f32; K_HORIZONS],
            vw_ent: [0.0f32; K_HORIZONS],
            mw_mgn: [0.0f32; K_HORIZONS],
            vw_mgn: [0.0f32; K_HORIZONS],
            mw_vel: [0.0f32; K_HORIZONS],
            vw_vel: [0.0f32; K_HORIZONS],
            steps: [0; K_HORIZONS],
        }
    }

    pub fn write_to_adapter(&self, ad: &mut OnlineAdapter) {
        ad.conf_w = self.w.clone();
        ad.conf_b = self.b.to_vec();
        ad.conf_w_ent = self.w_ent.to_vec();
        ad.conf_w_mgn = self.w_mgn.to_vec();
        ad.conf_w_vel = self.w_vel.to_vec();
    }

    #[inline]
    pub fn log_p_to_logit(log_p: f32) -> f32 {
        let p = log_p.exp().clamp(1e-4, 1.0 - 1e-4);
        (p / (1.0 - p)).ln().clamp(-8.0, 8.0)
    }

    #[inline]
    pub fn score(&self, k: usize, log_p: f32, z_eff: &[f32]) -> (f32, f32) {
        self.score_with_telemetry(k, log_p, z_eff, 0.0, 0.0, 0.0)
    }

    #[inline]
    pub fn score_with_telemetry(
        &self,
        k: usize,
        log_p: f32,
        z_eff: &[f32],
        ent_feat: f32,
        mgn_feat: f32,
        vel_feat: f32,
    ) -> (f32, f32) {
        let d_u = self.d_u;
        let logit_p = Self::log_p_to_logit(log_p);
        let ef = if ent_feat.is_finite() { ent_feat.clamp(-2.0, 2.0) } else { 0.0 };
        let mf = if mgn_feat.is_finite() { mgn_feat.clamp(-0.5, 0.5) } else { 0.0 };
        let vf = if vel_feat.is_finite() { vel_feat.clamp(-1.0, 1.0) } else { 0.0 };
        let mut dot = self.b[k] + self.w_ent[k] * ef + self.w_mgn[k] * mf + self.w_vel[k] * vf;
        let wk = &self.w[k * d_u..(k + 1) * d_u];
        for i in 0..d_u {
            dot += wk[i] * z_eff[i];
        }
        let s = 1.0 / (1.0 + (-(logit_p + dot)).exp());
        (s, logit_p)
    }

    pub fn update_bce(&mut self, k: usize, logit_p: f32, z_eff: &[f32], y: f32) {
        self.update_bce_with_telemetry(k, logit_p, z_eff, 0.0, 0.0, 0.0, y);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_bce_with_telemetry(
        &mut self,
        k: usize,
        logit_p: f32,
        z_eff: &[f32],
        ent_feat: f32,
        mgn_feat: f32,
        vel_feat: f32,
        y: f32,
    ) {
        if k >= K_HORIZONS {
            return;
        }
        let d_u = self.d_u;
        let base = k * d_u;
        let ef = if ent_feat.is_finite() { ent_feat.clamp(-2.0, 2.0) } else { 0.0 };
        let mf = if mgn_feat.is_finite() { mgn_feat.clamp(-0.5, 0.5) } else { 0.0 };
        let vf = if vel_feat.is_finite() { vel_feat.clamp(-1.0, 1.0) } else { 0.0 };
        let mut dot = self.b[k] + self.w_ent[k] * ef + self.w_mgn[k] * mf + self.w_vel[k] * vf;
        for i in 0..d_u {
            dot += self.w[base + i] * z_eff[i];
        }
        let s = 1.0 / (1.0 + (-(logit_p + dot)).exp());
        let g = (s - y).clamp(-1.0, 1.0);

        self.steps[k] += 1;
        let t = self.steps[k] as i32;
        let lr = 3e-3f32;
        let wd = 1e-2f32;
        let bc1 = 1.0 - 0.9f32.powi(t);
        let bc2 = 1.0 - 0.999f32.powi(t);

        self.mb[k] = 0.9 * self.mb[k] + 0.1 * g;
        self.vb[k] = 0.999 * self.vb[k] + 0.001 * g * g;
        let mb_hat = self.mb[k] / bc1;
        let vb_hat = self.vb[k] / bc2;
        self.b[k] = (self.b[k] - lr * mb_hat / (vb_hat.sqrt() + 1e-8)).clamp(-6.0, 6.0);

        if ef != 0.0 || mf != 0.0 {
            let ge = g * ef;
            self.mw_ent[k] = 0.9 * self.mw_ent[k] + 0.1 * ge;
            self.vw_ent[k] = 0.999 * self.vw_ent[k] + 0.001 * ge * ge;
            let me_hat = self.mw_ent[k] / bc1;
            let ve_hat = self.vw_ent[k] / bc2;
            self.w_ent[k] = (self.w_ent[k] * (1.0 - lr * wd) - lr * me_hat / (ve_hat.sqrt() + 1e-8)).clamp(-3.0, 3.0);

            let gm = g * mf;
            self.mw_mgn[k] = 0.9 * self.mw_mgn[k] + 0.1 * gm;
            self.vw_mgn[k] = 0.999 * self.vw_mgn[k] + 0.001 * gm * gm;
            let mm_hat = self.mw_mgn[k] / bc1;
            let vm_hat = self.vw_mgn[k] / bc2;
            self.w_mgn[k] = (self.w_mgn[k] * (1.0 - lr * wd) - lr * mm_hat / (vm_hat.sqrt() + 1e-8)).clamp(-3.0, 3.0);
        }
        if vf != 0.0 {
            let gv = g * vf;
            self.mw_vel[k] = 0.9 * self.mw_vel[k] + 0.1 * gv;
            self.vw_vel[k] = 0.999 * self.vw_vel[k] + 0.001 * gv * gv;
            let mv_hat = self.mw_vel[k] / bc1;
            let vv_hat = self.vw_vel[k] / bc2;
            self.w_vel[k] = (self.w_vel[k] * (1.0 - lr * wd) - lr * mv_hat / (vv_hat.sqrt() + 1e-8)).clamp(-3.0, 3.0);
        }

        for i in 0..d_u {
            let idx = base + i;
            let gi = g * z_eff[i];
            self.mw[idx] = 0.9 * self.mw[idx] + 0.1 * gi;
            self.vw[idx] = 0.999 * self.vw[idx] + 0.001 * gi * gi;
            let mh = self.mw[idx] / bc1;
            let vh = self.vw[idx] / bc2;
            self.w[idx] = self.w[idx] * (1.0 - lr * wd) - lr * mh / (vh.sqrt() + 1e-8);
        }
    }
}

/// Multi-branch best-first draft tree (up to 16 nodes including root node 0) with 16-bit ancestor masks.
/// Row 0 is root (pending anchor token); rows `1..=k_primary` are the primary chain (zero KV compaction when taken!).
#[derive(Clone, Copy, Debug)]
pub struct BestFirstTreeDraft {
    pub tokens: [i32; 16],
    pub parents: [i32; 16],
    pub depths: [i32; 16],
    pub masks: [u32; 16],
    pub n_nodes: usize,   // total nodes including root (1..=16; n_drafts = n_nodes - 1)
    pub k_primary: usize, // length of contiguous primary chain at rows 1..=k_primary
    pub is_chain: bool,
}

impl Default for BestFirstTreeDraft {
    fn default() -> Self {
        let mut parents = [-1i32; 16];
        parents[0] = -1;
        let mut masks = [0u32; 16];
        masks[0] = 1u32;
        Self {
            tokens: [-1i32; 16],
            parents,
            depths: [0i32; 16],
            masks,
            n_nodes: 1,
            k_primary: 0,
            is_chain: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TreeDraft {
    pub primary_ids: [i32; 8],
    pub k_primary: usize,
    pub alt_tok0: i32,
    pub alt_ratio: f32,
    pub has_fork: bool,
}

impl Default for TreeDraft {
    fn default() -> Self {
        Self {
            primary_ids: [-1; 8],
            k_primary: 0,
            alt_tok0: -1,
            alt_ratio: 0.0,
            has_fork: false,
        }
    }
}

pub const HV_VOCAB_CAP: usize = 4096;
const HV_REPLAY_CAP: usize = 512;

struct HvReplaySample {
    feat: Vec<f32>,
    t_slots: [i32; 16],
    t_probs: [f32; 16],
    nt: usize,
}

#[derive(Default)]
struct AccDiag {
    enabled: bool,
    t1_2g_steps: u64,
    t1_2g_acc: u64,
    t1_3g_steps: u64,
    t1_3g_acc: u64,
    neural_steps: u64,
    neural_acc: u64,
    bg_d0_hits: u64,
    hv_evals: u64,
    hv_top1_hits: u64,
    hv_top4_hits: u64,
    hv_top8_hits: u64,
}

/// Dynamically populated Top-4096 Hot-Vocab table for the B70 GPU-trained direct token shortlist head.
pub struct HotVocabTable {
    pub tok_to_slot: rustc_hash::FxHashMap<i32, u16>,
    pub slot_to_tok: Vec<i32>,
    pub steps: u64,
}

impl HotVocabTable {
    pub fn new() -> Self {
        Self {
            tok_to_slot: rustc_hash::FxHashMap::default(),
            slot_to_tok: Vec::with_capacity(HV_VOCAB_CAP),
            steps: 0,
        }
    }

    pub fn from_saved(slot_to_tok: &[i32], steps: u64) -> Self {
        let mut t = Self::new();
        for &tok in slot_to_tok.iter().take(HV_VOCAB_CAP) {
            if tok >= 0 && !t.tok_to_slot.contains_key(&tok) {
                let s = t.slot_to_tok.len() as u16;
                t.tok_to_slot.insert(tok, s);
                t.slot_to_tok.push(tok);
            }
        }
        t.steps = steps;
        t
    }

    #[inline]
    pub fn ensure_slot(&mut self, tok: i32, vocab_size: usize) -> Option<i32> {
        if tok < 0 || (tok as usize) >= vocab_size {
            return None;
        }
        if let Some(&s) = self.tok_to_slot.get(&tok) {
            return Some(s as i32);
        }
        if self.slot_to_tok.len() >= HV_VOCAB_CAP {
            return None;
        }
        let s = self.slot_to_tok.len() as u16;
        self.tok_to_slot.insert(tok, s);
        self.slot_to_tok.push(tok);
        Some(s as i32)
    }

    pub fn seed_tokens(&mut self, toks: &[i32], vocab_size: usize) {
        if self.slot_to_tok.len() >= HV_VOCAB_CAP {
            return;
        }
        for &t in toks {
            let _ = self.ensure_slot(t, vocab_size);
            if self.slot_to_tok.len() >= HV_VOCAB_CAP {
                break;
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slot_to_tok.len()
    }
}

pub struct NativeUniSpecRuntime {
    pub core: Arc<Core1DS2Weights>,
    pub trie: Arc<VocabByteTrie>,
    pub e_full_q8: Vec<i8>,
    pub e_full_scale: Vec<f32>,
    pub hidden_dim: usize,
    pub enable_tier1: bool,
    pub enable_episodic_cache: bool,
    pub enable_soft_tier1: bool,
    pub enable_json_mask: bool,
    pub enable_shadow_cold: bool,
    pub enable_push_early_ctx: bool,
    pub enable_hot_vocab: bool,
    pub hv_primary_override: bool,
    pub hv_table: HotVocabTable,
    hv_replay: Vec<HvReplaySample>,
    hv_replay_ptr: usize,
    hv_replay_rng: u64,
    hv_replay_steps: usize,
    t1_early_min_match: usize,
    acc_diag: AccDiag,
    pub neural_k_cap: usize,
    pub tail_thresh_override: Option<f32>,
    pub has_warm_adapter: bool,
    pub episodic_cache: EpisodicMistakeCache,
    pub workspace_tokens: Vec<i32>,
    workspace_raw_bytes: Vec<u8>,
    tenant_workspace_tokens: rustc_hash::FxHashMap<String, Vec<i32>>,
    distinct_tenants_seen: HashSet<String>,
    mixed_tenant_isolated: bool,
    pub trainer: AsyncRustTrainer,
    slots: Vec<SlotState>,
    pub alpha_ema: f32,
    pub alpha_baseline_ema: f32,
    pub watchdog_delta: f32,
    pub watchdog_min_steps: usize,
    watchdog_bad_steps: usize,
    watchdog_cooldown_steps: usize,
    pub watchdog_rollbacks: usize,
    pub conf_head: OnlineConfidenceHead,
    last_observe_time: Option<Instant>,
    round_ms_ema: f32,
    tok_per_round_ema: f32,
    plateau_alpha: f32,
    stable_ingests: usize,
    eff_train_every: usize,
    pub auto_adapter_path: Option<PathBuf>,
    last_saved_swaps: usize,
    last_save_time: Instant,
    save_in_flight: Arc<AtomicBool>,
    #[allow(dead_code)]
    conf_probe_counter: usize,
    #[cfg(feature = "cuda")]
    pub cuda: Option<CudaCore1DS2>,
    #[cfg(feature = "levelzero")]
    pub l0: Option<L0Core1DS2>,
    #[cfg(feature = "vulkan")]
    pub vulkan: Option<VulkanCore1DS2>,
    #[cfg(feature = "metal")]
    pub metal: Option<MetalCore1DS2>,
    #[cfg(feature = "cuda")]
    pub cuda_trainer: Option<CudaOnlineTrainer>,
    #[cfg(feature = "cuda")]
    cuda_rng: u64,
    #[cfg(feature = "cuda")]
    pub cuda_train_enabled: bool,
    #[cfg(feature = "cuda")]
    dev_h_stage: Vec<f32>,
    #[cfg(feature = "cuda")]
    dev_tk_ids_stage: Vec<i32>,
    #[cfg(feature = "cuda")]
    dev_tk_lps_stage: Vec<f32>,
}

impl NativeUniSpecRuntime {
    pub fn mount(
        ckpt_path: &Path,
        vocab_bytes: &[Vec<u8>],
        eos_ids: &[i32],
        hidden_dim: usize,
        adapter_cache_dir: Option<&Path>,
        model_id: Option<&str>,
        max_slots: usize,
        enable_async_train: bool,
    ) -> Result<Self, String> {
        let mut core_raw = Core1DS2Weights::load_safetensors(ckpt_path)?;
        let dims = core_raw.dims;
        let trie = Arc::new(VocabByteTrie::build(vocab_bytes, eos_ids, 32, 16));
        let (e_full_q8, e_full_scale) = core_raw.e_phi.materialize_vocab_q8(vocab_bytes);

        let mut adapter = OnlineAdapter::new_zero_for(dims, hidden_dim);
        let base_adapter_path = adapter_cache_dir
            .map(|d| compute_adapter_cache_path(d, vocab_bytes, hidden_dim, model_id));
        let mut has_warm_adapter = false;
        if let Some(ref p) = base_adapter_path {
            if p.exists() && adapter.load_safetensors(p).is_ok() {
                has_warm_adapter = adapter.bridge_ema_count >= 256;
                if adapter.has_gear2_w2_lora() {
                    core_raw.apply_gear2_w2_lora(&adapter);
                }
            }
        }
        let auto_adapter_path = base_adapter_path.map(claim_adapter_cache_path);
        let core = Arc::new(core_raw);

        #[cfg(feature = "cuda")]
        let mut cuda = CudaCore1DS2::try_new(&core, &trie, &e_full_q8, &e_full_scale, hidden_dim);
        #[cfg(feature = "cuda")]
        if let Some(ref mut c) = cuda {
            c.sync_adapter_if_needed(&adapter, 0);
        }
        #[cfg(feature = "levelzero")]
        let mut l0 = L0Core1DS2::try_new(&core, &trie, &e_full_q8, &e_full_scale, hidden_dim);
        #[cfg(feature = "levelzero")]
        if let Some(ref mut l) = l0 {
            l.sync_adapter_if_needed(&adapter, 0);
            let hv_feat_dim = dims.d_u + if hidden_dim > 0 { BRIDGE_BOTTLENECK } else { 0 };
            if !adapter.hv_slot_to_tok.is_empty() && adapter.hv_w_f16.len() == 4096 * hv_feat_dim {
                let _ = l.hv_load_weights(&adapter.hv_w_f16, &adapter.hv_b_f32, hv_feat_dim);
            }
        }
        let hv_table = if !adapter.hv_slot_to_tok.is_empty() {
            HotVocabTable::from_saved(&adapter.hv_slot_to_tok, adapter.hv_steps)
        } else {
            HotVocabTable::new()
        };
        #[cfg(feature = "vulkan")]
        let mut vulkan = VulkanCore1DS2::try_new(&core, &trie, &e_full_q8, &e_full_scale, hidden_dim);
        #[cfg(feature = "vulkan")]
        if let Some(ref mut v) = vulkan {
            v.sync_adapter_if_needed(&adapter, 0);
        }
        #[cfg(feature = "metal")]
        let mut metal = MetalCore1DS2::try_new(&core, &trie, &e_full_q8, &e_full_scale, hidden_dim);
        #[cfg(feature = "metal")]
        if let Some(ref mut m) = metal {
            m.sync_adapter_if_needed(&adapter, 0);
        }
        #[cfg(feature = "cuda")]
        let cuda_trainer = if enable_async_train && cuda.is_some() {
            CudaOnlineTrainer::try_new(&core, &trie, &adapter, 3e-4, 1e-2)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let cpu_async = enable_async_train && cuda_trainer.is_none();
        #[cfg(not(feature = "cuda"))]
        let cpu_async = enable_async_train;

        let conf_head = OnlineConfidenceHead::from_adapter(&adapter);
        let trainer = AsyncRustTrainer::new(
            Arc::clone(&core),
            Arc::clone(&trie),
            adapter,
            cpu_async,
        );
        let n_slots = max_slots.max(1);
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            slots.push(SlotState::new(dims, hidden_dim));
        }

        let mut rt = Self {
            core,
            trie,
            e_full_q8,
            e_full_scale,
            hidden_dim,
            enable_tier1: true,
            enable_episodic_cache: std::env::var("UNISPEC_EPISODIC_CACHE").map(|v| v != "0").unwrap_or(true),
            enable_soft_tier1: std::env::var("UNISPEC_SOFT_TIER1").map(|v| v != "0").unwrap_or(true),
            enable_json_mask: std::env::var("UNISPEC_JSON_MASK").map(|v| v != "0").unwrap_or(true),
            enable_shadow_cold: std::env::var("UNISPEC_SHADOW_COLD").map(|v| v != "0").unwrap_or(true),
            enable_push_early_ctx: std::env::var("UNISPEC_PUSH_EARLY_CTX").map(|v| v != "0").unwrap_or(true),
            enable_hot_vocab: std::env::var("UNISPEC_HOT_VOCAB").map(|v| v != "0").unwrap_or(true),
            hv_primary_override: std::env::var("UNISPEC_HV_PRIMARY").map(|v| v != "0").unwrap_or(true),
            hv_table,
            hv_replay: Vec::with_capacity(HV_REPLAY_CAP),
            hv_replay_ptr: 0,
            hv_replay_rng: 0x9E37_79B9_7F4A_7C15,
            hv_replay_steps: std::env::var("UNISPEC_HV_REPLAY_STEPS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.min(8))
                .unwrap_or(3),
            t1_early_min_match: std::env::var("UNISPEC_T1_EARLY_MIN_MATCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(2, 6))
                .unwrap_or(3),
            acc_diag: AccDiag {
                enabled: std::env::var_os("UNISPEC_ACC_DIAG").is_some(),
                ..AccDiag::default()
            },
            neural_k_cap: std::env::var("UNISPEC_NEURAL_K")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(1, K_HORIZONS))
                .unwrap_or(K_HORIZONS),
            tail_thresh_override: std::env::var("UNISPEC_TAIL_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
            has_warm_adapter,
            episodic_cache: EpisodicMistakeCache::new(),
            workspace_tokens: Vec::new(),
            workspace_raw_bytes: Vec::new(),
            tenant_workspace_tokens: rustc_hash::FxHashMap::default(),
            distinct_tenants_seen: HashSet::new(),
            mixed_tenant_isolated: false,
            trainer,
            slots,
            alpha_ema: 0.5,
            alpha_baseline_ema: 0.5,
            watchdog_delta: std::env::var("UNISPEC_WATCHDOG_DELTA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.01 && *v < 0.9)
                .unwrap_or(0.15),
            watchdog_min_steps: std::env::var("UNISPEC_WATCHDOG_MIN_STEPS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(4, 512))
                .unwrap_or(32),
            watchdog_bad_steps: 0,
            watchdog_cooldown_steps: 0,
            watchdog_rollbacks: 0,
            conf_head,
            last_observe_time: None,
            round_ms_ema: 5.0,
            tok_per_round_ema: 1.5,
            plateau_alpha: 0.5,
            stable_ingests: 0,
            eff_train_every: 16,
            auto_adapter_path,
            last_saved_swaps: 0,
            last_save_time: Instant::now(),
            save_in_flight: Arc::new(AtomicBool::new(false)),
            conf_probe_counter: 0,
            #[cfg(feature = "cuda")]
            cuda,
            #[cfg(feature = "levelzero")]
            l0,
            #[cfg(feature = "vulkan")]
            vulkan,
            #[cfg(feature = "metal")]
            metal,
            #[cfg(feature = "cuda")]
            cuda_trainer,
            #[cfg(feature = "cuda")]
            cuda_rng: 0x517CC1B727220A95,
            #[cfg(feature = "cuda")]
            cuda_train_enabled: enable_async_train,
            #[cfg(feature = "cuda")]
            dev_h_stage: vec![0.0f32; hidden_dim],
            #[cfg(feature = "cuda")]
            dev_tk_ids_stage: vec![0i32; (K_HORIZONS + 1) * 16],
            #[cfg(feature = "cuda")]
            dev_tk_lps_stage: vec![0.0f32; (K_HORIZONS + 1) * 16],
        };
        if let Ok(ws_dir) = std::env::var("UNISPEC_WORKSPACE_DIR") {
            if !ws_dir.is_empty() {
                let _ = rt.ingest_workspace_dir(Path::new(&ws_dir), 131_072);
            }
        }
        Ok(rt)
    }

    #[inline]
    pub fn lookup_embed(&self, tid: i32, out: &mut [f32]) {
        let d_u = self.core.dims.d_u;
        let v = self.trie.vocab_size;
        let idx = (tid.max(0) as usize).min(v.saturating_sub(1));
        let s = self.e_full_scale[idx];
        let row = &self.e_full_q8[idx * d_u..(idx + 1) * d_u];
        for i in 0..d_u {
            out[i] = (row[i] as f32) * s;
        }
    }

    /// Idle-time workspace/repo pre-ingestion: warms Tier-1 suffix history and auto-extracts JSON schema keys
    /// without mutating `committed_state` or `ema_count`.
    pub fn ingest_context(&mut self, slot_id: i32, token_ids: &[i32]) {
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() || token_ids.is_empty() {
            return;
        }
        let sid = slot_id as usize;
        let t1_start = token_ids.len().saturating_sub(TIER1_WINDOW);
        self.slots[sid].append_hist(&token_ids[t1_start..]);
        if self.enable_json_mask {
            let mut raw_buf = Vec::with_capacity(token_ids[t1_start..].len() * 4);
            for &tid in &token_ids[t1_start..] {
                if tid >= 0 {
                    let (bs, bl) = self.trie.token_bytes_slice(tid as usize);
                    for &u in &bs[..bl] {
                        if u < 256 {
                            raw_buf.push(u as u8);
                        }
                    }
                }
            }
            self.slots[sid].json_mask.ingest_prompt_bytes(&raw_buf);
            if !self.workspace_raw_bytes.is_empty() {
                self.slots[sid].json_mask.ingest_prompt_bytes(&self.workspace_raw_bytes);
            }
        }
    }

    pub fn set_json_schema_keys(&mut self, slot_id: i32, keys_csv: &str) {
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() {
            return;
        }
        self.slots[slot_id as usize].json_mask.set_keys_from_csv(keys_csv);
    }

    /// Recursively ingest recently modified source files from a local coding workspace (`--unispec-workspace`)
    /// into persistent Tier-1 + JSON schema memory so Prompt #1 drafts private repo identifiers immediately.
    pub fn ingest_workspace_dir(&mut self, dir: &Path, max_bytes: usize) -> usize {
        let budget = if max_bytes == 0 { 131_072 } else { max_bytes };
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
        fn walk(p: &Path, depth: usize, out: &mut Vec<(std::time::SystemTime, PathBuf)>) {
            if depth > 6 || out.len() >= 512 {
                return;
            }
            let Ok(rd) = std::fs::read_dir(p) else { return; };
            for entry in rd.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let ns = name.to_string_lossy();
                if path.is_dir() {
                    if matches!(
                        ns.as_ref(),
                        ".git" | "target" | "build" | "node_modules" | "__pycache__" | ".venv" | ".cache"
                    ) || ns.starts_with('.')
                    {
                        continue;
                    }
                    walk(&path, depth + 1, out);
                } else if path.is_file() {
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    if matches!(
                        ext,
                        "rs" | "py" | "ts" | "tsx" | "js" | "go" | "cpp" | "hpp" | "c" | "h" | "cu" | "json" | "toml" | "yaml" | "md"
                    ) {
                        if let Ok(md) = entry.metadata() {
                            if md.len() > 0 && md.len() <= 256 * 1024 {
                                let mt = md.modified().unwrap_or(std::time::UNIX_EPOCH);
                                out.push((mt, path));
                            }
                        }
                    }
                }
            }
        }
        walk(dir, 0, &mut files);
        files.sort_by(|a, b| b.0.cmp(&a.0));

        let mut raw = Vec::with_capacity(budget.min(262_144));
        for (_, fp) in files {
            if raw.len() >= budget {
                break;
            }
            if let Ok(data) = std::fs::read(&fp) {
                let take = data.len().min(budget - raw.len());
                raw.extend_from_slice(&data[..take]);
                raw.push(b'\n');
            }
        }
        let toks = self.trie.encode_greedy_vec(&raw, 32_768);
        let n_toks = toks.len();
        if self.enable_hot_vocab {
            self.hv_table.seed_tokens(&toks, self.trie.vocab_size);
        }
        self.workspace_tokens = toks;
        self.workspace_raw_bytes = raw;
        if self.enable_json_mask && !self.workspace_raw_bytes.is_empty() {
            for slot in &mut self.slots {
                slot.json_mask.ingest_prompt_bytes(&self.workspace_raw_bytes);
            }
        }
        n_toks
    }

    fn propose_workspace_tier1_with_mlen(hist: &[i32], ws: &[i32], k_max: usize, out: &mut [i32]) -> (usize, usize) {
        let n = hist.len();
        let wn = ws.len();
        if n < 3 || wn < 4 || k_max == 0 {
            return (0, 0);
        }
        for mlen in (3..=12usize).rev() {
            if n < mlen || wn <= mlen {
                continue;
            }
            let pat = &hist[n - mlen..n];
            for pos in (0..wn - mlen).rev() {
                if &ws[pos..pos + mlen] == pat {
                    let avail = (wn - (pos + mlen)).min(k_max);
                    if avail > 0 {
                        for j in 0..avail {
                            out[j] = ws[pos + mlen + j];
                        }
                        return (avail, mlen);
                    }
                }
            }
        }
        (0, 0)
    }

    fn propose_workspace_tier1(hist: &[i32], ws: &[i32], k_max: usize, out: &mut [i32]) -> usize {
        Self::propose_workspace_tier1_with_mlen(hist, ws, k_max, out).0
    }

    pub fn warmup_prompt(&mut self, slot_id: i32, prompt_ids: &[i32]) {
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() || prompt_ids.is_empty() {
            return;
        }
        self.last_observe_time = None;
        let sid = slot_id as usize;
        self.slots[sid].reset();
        let t1_start = prompt_ids.len().saturating_sub(TIER1_WINDOW);
        self.slots[sid].append_hist(&prompt_ids[t1_start..]);
        self.slots[sid].append_bytes_from_tokens(&self.trie, &prompt_ids[t1_start..]);
        if self.enable_hot_vocab {
            // Seed hot-vocab table from recent prompt tail first (most task-relevant tokens!)
            let seed_start = prompt_ids.len().saturating_sub(4096);
            self.hv_table.seed_tokens(&prompt_ids[seed_start..], self.trie.vocab_size);
        }
        if self.enable_json_mask {
            let mut raw_buf = Vec::with_capacity(prompt_ids[t1_start..].len() * 4);
            for &tid in &prompt_ids[t1_start..] {
                if tid >= 0 {
                    let (bs, bl) = self.trie.token_bytes_slice(tid as usize);
                    for &u in &bs[..bl] {
                        if u < 256 {
                            raw_buf.push(u as u8);
                        }
                    }
                }
            }
            self.slots[sid].json_mask.ingest_prompt_bytes(&raw_buf);
            if !self.workspace_raw_bytes.is_empty() {
                self.slots[sid].json_mask.ingest_prompt_bytes(&self.workspace_raw_bytes);
            }
        }
        let s2_start = prompt_ids.len().saturating_sub(32);
        self.slots[sid].pending_neural_toks.clear();
        self.slots[sid].queue_pending_neural(&prompt_ids[s2_start..]);
        #[cfg(feature = "cuda")]
        if let Some(ref mut c) = self.cuda {
            if sid < MAX_CUDA_SLOTS {
                c.select_slot(sid);
                c.reset_slot(sid);
                return;
            }
        }
        #[cfg(feature = "levelzero")]
        if let Some(ref mut l) = self.l0 {
            if sid < MAX_L0_SLOTS {
                l.select_slot(sid);
                l.reset_slot(sid);
                return;
            }
        }
        #[cfg(feature = "vulkan")]
        if let Some(ref mut v) = self.vulkan {
            if sid < MAX_VULKAN_SLOTS {
                v.select_slot(sid);
                v.reset_slot(sid);
                return;
            }
        }
        #[cfg(feature = "metal")]
        if let Some(ref mut m) = self.metal {
            if sid == 0 {
                m.reset_state();
                return;
            }
        }
        let d_u = self.core.dims.d_u;
        let mut x = [0.0f32; MAX_D_U];
        let mut z_out = [0.0f32; MAX_D_U];
        for &tid in &prompt_ids[s2_start..] {
            if tid >= 0 {
                self.lookup_embed(tid, &mut x[..d_u]);
                self.core.backbone_step(
                    &x[..d_u],
                    &mut self.slots[sid].committed_state,
                    &mut z_out[..d_u],
                );
                self.slots[sid].committed_z.copy_from_slice(&z_out[..d_u]);
            }
        }
    }

    /// Bind a slot to a tenant_id (or `None` to clear). When >1 distinct tenants share this runtime,
    /// shared online gradient ingestion & HotVocabHead training automatically pause (read-only prior +
    /// per-slot Tier-1 & tenant-partitioned episodic cache) to close `arXiv:2612.26615` cross-tenant leakage.
    pub fn set_slot_tenant(&mut self, slot_id: i32, tenant_id: Option<&str>) {
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() {
            return;
        }
        let sid = slot_id as usize;
        match tenant_id.filter(|s| !s.is_empty()) {
            Some(tid) => {
                let tag = tenant_hash(tid);
                self.slots[sid].tenant_id = Some(tid.to_string());
                self.slots[sid].tenant_tag = tag;
                self.distinct_tenants_seen.insert(tid.to_string());
                if self.distinct_tenants_seen.len() > 1 {
                    self.mixed_tenant_isolated = true;
                }
            }
            None => {
                self.slots[sid].tenant_id = None;
                self.slots[sid].tenant_tag = 0;
            }
        }
    }

    /// Purge all slot states, GPU recurrent states, episodic cache entries, tenant workspace tokens,
    /// and replay samples belonging to `tenant_id`. Returns the number of slots reset.
    pub fn reset_tenant(&mut self, tenant_id: &str) -> usize {
        if tenant_id.is_empty() {
            return 0;
        }
        let tag = tenant_hash(tenant_id);
        let mut reset_count = 0usize;
        for sid in 0..self.slots.len() {
            if self.slots[sid].tenant_tag == tag {
                self.slots[sid].reset();
                self.slots[sid].tenant_id = None;
                self.slots[sid].tenant_tag = 0;
                #[cfg(feature = "cuda")]
                if sid < MAX_CUDA_SLOTS {
                    if let Some(ref mut c) = self.cuda {
                        c.reset_slot(sid);
                    }
                }
                #[cfg(feature = "levelzero")]
                if sid < MAX_L0_SLOTS {
                    if let Some(ref mut l) = self.l0 {
                        l.reset_slot(sid);
                    }
                }
                #[cfg(feature = "vulkan")]
                if sid < MAX_VULKAN_SLOTS {
                    if let Some(ref mut v) = self.vulkan {
                        v.reset_slot(sid);
                    }
                }
                #[cfg(feature = "metal")]
                if sid == 0 {
                    if let Some(ref mut m) = self.metal {
                        m.reset_state();
                    }
                }
                reset_count += 1;
            }
        }
        let _ = self.episodic_cache.purge_tenant(tag);
        let _ = self.trainer.purge_tenant(tag);
        self.tenant_workspace_tokens.remove(tenant_id);
        reset_count
    }

    #[inline]
    pub fn is_shared_training_isolated(&self) -> bool {
        self.mixed_tenant_isolated
    }

    /// Live acceptance-drop poisoning watchdog: triggers atomic LKG adapter rollback + cooldown
    /// whenever rolling `alpha_ema` stays below `alpha_baseline_ema - watchdog_delta` for
    /// `watchdog_min_steps` consecutive verified steps after online adaptation has swapped weights.
    pub fn check_poisoning_watchdog(&mut self) -> bool {
        if self.watchdog_cooldown_steps > 0 {
            self.watchdog_cooldown_steps -= 1;
            self.watchdog_bad_steps = 0;
            return false;
        }
        let (swaps, _, _, _) = self.trainer.stats();
        if swaps == 0 {
            self.alpha_baseline_ema = self.alpha_baseline_ema * 0.95 + self.alpha_ema * 0.05;
            self.watchdog_bad_steps = 0;
            return false;
        }
        let floor = (self.alpha_baseline_ema - self.watchdog_delta).max(0.05);
        if self.alpha_ema < floor {
            self.watchdog_bad_steps += 1;
            if self.watchdog_bad_steps >= self.watchdog_min_steps {
                self.trainer.rollback_to_lkg();
                self.alpha_ema = self.alpha_baseline_ema.max(0.35);
                self.watchdog_bad_steps = 0;
                self.watchdog_cooldown_steps = 64;
                self.watchdog_rollbacks += 1;
                return true;
            }
        } else {
            self.watchdog_bad_steps = 0;
            if self.alpha_ema >= self.alpha_baseline_ema - 0.02 {
                self.alpha_baseline_ema = self.alpha_baseline_ema * 0.99 + self.alpha_ema * 0.01;
                self.trainer.update_lkg();
            }
        }
        false
    }

    /// Compact BF16 prefill-tail hidden warmup (accepts raw IEEE/bf16 `u16` bits).
    pub fn warmup_prompt_hidden_bf16(&mut self, slot_id: i32, hidden_rows_bf16: &[u16], n_rows: usize) {
        if slot_id < 0
            || (slot_id as usize) >= self.slots.len()
            || self.hidden_dim == 0
            || n_rows == 0
            || hidden_rows_bf16.len() < self.hidden_dim
        {
            return;
        }
        let avail = (hidden_rows_bf16.len() / self.hidden_dim).min(n_rows);
        if avail == 0 {
            return;
        }
        let take = avail.min(CTX_BRIDGE_WINDOW);
        let start_row = avail - take;
        let mut f32_rows = Vec::with_capacity(take * self.hidden_dim);
        for &bits in &hidden_rows_bf16[start_row * self.hidden_dim..avail * self.hidden_dim] {
            let v = bf16::from_bits(bits).to_f32();
            f32_rows.push(if v.is_finite() { v.clamp(-1e4, 1e4) } else { 0.0 });
        }
        self.warmup_prompt_hidden(slot_id, &f32_rows, take);
    }

    /// Compact BF16 observe (accepts optional frontier hidden as raw IEEE/bf16 `u16` bits).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_bf16(
        &mut self,
        slot_id: i32,
        token_ids: &[i32],
        num_accepted: i32,
        num_proposed: i32,
        frontier_hidden_bf16: Option<&[u16]>,
        top16_ids: Option<&[i32]>,
        top16_logprobs: Option<&[f32]>,
    ) {
        let h_f32_owned: Option<Vec<f32>> = frontier_hidden_bf16
            .filter(|h| self.hidden_dim > 0 && h.len() >= self.hidden_dim)
            .map(|h| {
                h[..self.hidden_dim]
                    .iter()
                    .map(|&bits| {
                        let v = bf16::from_bits(bits).to_f32();
                        if v.is_finite() { v.clamp(-1e4, 1e4) } else { 0.0 }
                    })
                    .collect()
            });
        self.observe(
            slot_id,
            token_ids,
            num_accepted,
            num_proposed,
            h_f32_owned.as_deref(),
            top16_ids,
            top16_logprobs,
        );
    }

    /// Prefill-tail hidden warmup: ingests up to `32` trailing prompt hidden rows (`[n_rows, hidden_dim]`)
    /// to immediately warm EMA statistics, GPU/CPU `ctx_ring`, and `last_h` for Request #1!
    pub fn warmup_prompt_hidden(&mut self, slot_id: i32, hidden_rows: &[f32], n_rows: usize) {
        if slot_id < 0
            || (slot_id as usize) >= self.slots.len()
            || self.hidden_dim == 0
            || n_rows == 0
            || hidden_rows.len() < self.hidden_dim
        {
            return;
        }
        let sid = slot_id as usize;
        let avail = (hidden_rows.len() / self.hidden_dim).min(n_rows);
        if avail == 0 {
            return;
        }
        let take = avail.min(CTX_BRIDGE_WINDOW);
        let start_row = avail - take;
        let slice = &hidden_rows[start_row * self.hidden_dim..avail * self.hidden_dim];

        for r in 0..take {
            let row = &slice[r * self.hidden_dim..(r + 1) * self.hidden_dim];
            self.trainer.update_ema_only(row);
        }

        let last_row = &slice[(take - 1) * self.hidden_dim..take * self.hidden_dim];
        if take >= 2 {
            let prev_row = &slice[(take - 2) * self.hidden_dim..(take - 1) * self.hidden_dim];
            let vel = compute_hidden_velocity(last_row, prev_row);
            self.slots[sid].record_h_velocity(vel);
        }
        self.slots[sid].last_h[..self.hidden_dim].copy_from_slice(last_row);
        self.slots[sid].has_h = true;

        #[allow(unused_mut)]
        let mut pushed_gpu = false;
        #[cfg(feature = "levelzero")]
        if sid < MAX_L0_SLOTS {
            let adapter = self.trainer.snapshot_live();
            let (swaps, _, _, _) = self.trainer.stats();
            if let Some(ref mut l) = self.l0 {
                l.sync_adapter_if_needed(&adapter, swaps);
                let u_all = l.push_ctx_rows(sid, slice, take);
                for r in 0..take {
                    self.slots[sid].push_ctx_u(&u_all[r * BRIDGE_BOTTLENECK..(r + 1) * BRIDGE_BOTTLENECK]);
                }
                self.slots[sid].h_dirty_ctx = false;
                pushed_gpu = true;
            }
        }
        if !pushed_gpu && !self.slots[sid].ctx_ring.is_empty() {
            let adp = self.trainer.snapshot_live();
            let mut u_ctx = [0.0f32; BRIDGE_BOTTLENECK];
            for r in 0..take {
                let row = &slice[r * self.hidden_dim..(r + 1) * self.hidden_dim];
                if adp.project_ctx(row, &mut u_ctx) {
                    self.slots[sid].push_ctx_u(&u_ctx);
                }
            }
            self.slots[sid].h_dirty_ctx = false;
        }
    }

    /// Flush any deferred neural tokens into the active backend right before a neural observe/propose.
    fn flush_pending_neural(&mut self, sid: usize) {
        if self.slots[sid].pending_neural_toks.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.slots[sid].pending_neural_toks);
        #[allow(unused_mut)]
        let mut used_gpu = false;
        #[cfg(feature = "cuda")]
        if let Some(ref mut c) = self.cuda {
            if sid < MAX_CUDA_SLOTS {
                c.select_slot(sid);
                c.observe_tokens(&pending, false);
                used_gpu = true;
            }
        }
        #[cfg(feature = "levelzero")]
        if !used_gpu {
            if let Some(ref mut l) = self.l0 {
                if sid < MAX_L0_SLOTS {
                    l.select_slot(sid);
                    l.observe_tokens(&pending, false);
                    used_gpu = true;
                }
            }
        }
        #[cfg(feature = "vulkan")]
        if !used_gpu {
            if let Some(ref mut v) = self.vulkan {
                if sid < MAX_VULKAN_SLOTS {
                    v.select_slot(sid);
                    v.observe_tokens(&pending, false);
                    used_gpu = true;
                }
            }
        }
        #[cfg(feature = "metal")]
        if !used_gpu {
            if let Some(ref mut m) = self.metal {
                if sid == 0 {
                    m.observe_tokens(&pending, false);
                    used_gpu = true;
                }
            }
        }
        if !used_gpu {
            let d_u = self.core.dims.d_u;
            let mut x = [0.0f32; MAX_D_U];
            let mut z_out = [0.0f32; MAX_D_U];
            for &tid in &pending {
                if tid < 0 || (tid as usize) >= self.trie.vocab_size {
                    continue;
                }
                self.lookup_embed(tid, &mut x[..d_u]);
                self.core.backbone_step(
                    &x[..d_u],
                    &mut self.slots[sid].committed_state,
                    &mut z_out[..d_u],
                );
                self.slots[sid].committed_z.copy_from_slice(&z_out[..d_u]);
            }
        }
    }

    pub fn observe(
        &mut self,
        slot_id: i32,
        token_ids: &[i32],
        num_accepted: i32,
        num_proposed: i32,
        frontier_hidden: Option<&[f32]>,
        top16_ids: Option<&[i32]>,
        top16_logprobs: Option<&[f32]>,
    ) {
        self.observe_inner(
            slot_id,
            token_ids,
            num_accepted,
            num_proposed,
            frontier_hidden.map(|h| (h, 1usize)),
            top16_ids,
            top16_logprobs,
            None,
        );
    }

    /// Rich stream observation: accepts `n_h_rows` verified target hidden states (flat `[n_h_rows * hidden_dim]`)
    /// from the accepted rows of a speculative verify pass (1..=num_tokens), multiplying bridge supervision
    /// and EMA warmup without any extra target forward passes.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_stream(
        &mut self,
        slot_id: i32,
        token_ids: &[i32],
        num_accepted: i32,
        num_proposed: i32,
        h_rows_flat: Option<&[f32]>,
        n_h_rows: usize,
        top16_ids: Option<&[i32]>,
        top16_logprobs: Option<&[f32]>,
    ) {
        let h_pack = h_rows_flat.filter(|_| n_h_rows > 0).map(|h| (h, n_h_rows));
        self.observe_inner(
            slot_id,
            token_ids,
            num_accepted,
            num_proposed,
            h_pack,
            top16_ids,
            top16_logprobs,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_batch(
        &mut self,
        slot_ids: &[i32],
        token_slices: &[&[i32]],
        num_accepted: &[i32],
        num_proposed: &[i32],
        frontier_hiddens: &[Option<&[f32]>],
        top16_ids: &[Option<&[i32]>],
        top16_logprobs: &[Option<&[f32]>],
    ) {
        let h_rows: Vec<Option<(&[f32], usize)>> = frontier_hiddens
            .iter()
            .map(|opt| opt.map(|h| (h, 1usize)))
            .collect();
        self.observe_stream_batch(
            slot_ids,
            token_slices,
            num_accepted,
            num_proposed,
            &h_rows,
            top16_ids,
            top16_logprobs,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_stream_batch(
        &mut self,
        slot_ids: &[i32],
        token_slices: &[&[i32]],
        num_accepted: &[i32],
        num_proposed: &[i32],
        frontier_hidden_rows: &[Option<(&[f32], usize)>],
        top16_ids: &[Option<&[i32]>],
        top16_logprobs: &[Option<&[f32]>],
    ) {
        let batch_size = slot_ids.len();
        if batch_size == 0 {
            return;
        }
        let mut pre_z: Vec<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>)>> = (0..batch_size).map(|_| None).collect();
        let t_obs_start = std::time::Instant::now();

        #[cfg(feature = "levelzero")]
        if batch_size >= 2 && self.l0.is_some() {
            // Identify valid Level-Zero slots (we keep all batched slots in sync in one command list,
            // so pending_neural_toks never needs serial per-slot flushes).
            let mut active_indices: Vec<usize> = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                let sid = slot_ids[b];
                if sid < 0 || (sid as usize) >= self.slots.len() || (sid as usize) >= MAX_L0_SLOTS || token_slices[b].is_empty() {
                    continue;
                }
                active_indices.push(b);
            }

            // 1. Batched flush of any pending_neural_toks across active slots grouped by exact chunk length.
            let mut pending_taken: Vec<(usize, Vec<i32>)> = Vec::new();
            for &b in &active_indices {
                let usid = slot_ids[b] as usize;
                if !self.slots[usid].pending_neural_toks.is_empty() {
                    pending_taken.push((usid, std::mem::take(&mut self.slots[usid].pending_neural_toks)));
                }
            }
            if !pending_taken.is_empty() {
                if let Some(ref mut l) = self.l0 {
                    let mut p_by_len: Vec<Vec<(i32, &[i32])>> = (0..=6).map(|_| Vec::new()).collect();
                    for (usid, toks) in &pending_taken {
                        if toks.len() <= 6 {
                            p_by_len[toks.len()].push((*usid as i32, toks.as_slice()));
                        } else {
                            l.select_slot(*usid);
                            l.observe_tokens(toks, false);
                        }
                    }
                    for t_len in 1..=6 {
                        if p_by_len[t_len].is_empty() {
                            continue;
                        }
                        if p_by_len[t_len].len() == 1 {
                            let (sid, toks) = p_by_len[t_len][0];
                            l.select_slot(sid as usize);
                            l.observe_tokens(toks, false);
                        } else {
                            let sids: Vec<i32> = p_by_len[t_len].iter().map(|x| x.0).collect();
                            let ts: Vec<&[i32]> = p_by_len[t_len].iter().map(|x| x.1).collect();
                            let _ = l.observe_tokens_batch_with_gear2(&sids, &ts, t_len, false);
                        }
                    }
                }
            }

            // 2. Batched Level-Zero observe of current committed tokens grouped by exact token length (1..=6).
            if let Some(ref mut l) = self.l0 {
                let mut groups: Vec<Vec<(usize, i32, &[i32])>> = (0..=6).map(|_| Vec::new()).collect();
                for &b in &active_indices {
                    let tlen = token_slices[b].len();
                    if tlen <= 6 {
                        groups[tlen].push((b, slot_ids[b], token_slices[b]));
                    }
                }
                for t_len in 1..=6 {
                    let grp = &groups[t_len];
                    if grp.len() < 2 {
                        continue;
                    }
                    let sids: Vec<i32> = grp.iter().map(|x| x.1).collect();
                    let ts: Vec<&[i32]> = grp.iter().map(|x| x.2).collect();
                    let outs = l.observe_tokens_batch_with_gear2(&sids, &ts, t_len, true);
                    for ((b, _, _), ob) in grp.iter().zip(outs.into_iter()) {
                        pre_z[*b] = Some((ob.z_steps, ob.x_steps, ob.mlp_steps));
                    }
                }
            }
        }

        let t_gpu_done = std::time::Instant::now();
        for b in 0..batch_size {
            self.observe_inner(
                slot_ids[b],
                token_slices[b],
                num_accepted[b],
                num_proposed[b],
                frontier_hidden_rows[b],
                top16_ids[b],
                top16_logprobs[b],
                pre_z[b].take(),
            );
        }
        if std::env::var_os("XE_US_PROF").is_some() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static GU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static CU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let gu = t_gpu_done.duration_since(t_obs_start).as_micros() as u64;
            let cu = t_gpu_done.elapsed().as_micros() as u64;
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let gtot = GU.fetch_add(gu, std::sync::atomic::Ordering::Relaxed) + gu;
            let ctot = CU.fetch_add(cu, std::sync::atomic::Ordering::Relaxed) + cu;
            if n % 50 == 0 {
                eprintln!("[us_obs] gpu={:.2}ms cpu={:.2}ms", (gtot as f64 / n as f64)/1000.0, (ctot as f64 / n as f64)/1000.0);
                N.store(0, std::sync::atomic::Ordering::Relaxed);
                GU.store(0, std::sync::atomic::Ordering::Relaxed);
                CU.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_inner(
        &mut self,
        slot_id: i32,
        token_ids: &[i32],
        num_accepted: i32,
        num_proposed: i32,
        frontier_hidden_rows: Option<(&[f32], usize)>,
        top16_ids: Option<&[i32]>,
        top16_logprobs: Option<&[f32]>,
        precomputed_z: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>)>,
    ) {
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() || token_ids.is_empty() {
            return;
        }
        let sid = slot_id as usize;
        let d_u = self.core.dims.d_u;

        // Track live decode speed (tokens/ms) for dynamic marginal roofline tail gating
        let now = Instant::now();
        if let Some(t0) = self.last_observe_time {
            let dt_ms = now.duration_since(t0).as_secs_f32() * 1000.0;
            if dt_ms >= 0.5 && dt_ms < 250.0 {
                self.round_ms_ema = self.round_ms_ema * 0.92 + dt_ms * 0.08;
                self.tok_per_round_ema =
                    self.tok_per_round_ema * 0.92 + (token_ids.len().max(1) as f32) * 0.08;
            }
        }
        self.last_observe_time = Some(now);

        let saved_last_draft_k = self.slots[sid].last_draft_k;
        if num_proposed > 0 {
            let rate = ((num_accepted.max(0) as f32) / (num_proposed as f32)).clamp(0.0, 1.0);
            self.alpha_ema = self.alpha_ema * 0.95 + rate * 0.05;
            let _ = self.check_poisoning_watchdog();

            let k_eval = (num_proposed as usize).min(self.slots[sid].last_draft_k).min(K_HORIZONS);
            let acc = num_accepted.max(0) as usize;
            if self.acc_diag.enabled {
                if self.slots[sid].last_draft_from_tier1 {
                    if self.slots[sid].last_draft_t1_mlen >= 3 {
                        self.acc_diag.t1_3g_steps += 1;
                        self.acc_diag.t1_3g_acc += acc as u64;
                    } else {
                        self.acc_diag.t1_2g_steps += 1;
                        self.acc_diag.t1_2g_acc += acc as u64;
                    }
                } else {
                    self.acc_diag.neural_steps += 1;
                    self.acc_diag.neural_acc += acc as u64;
                    if acc > 0 {
                        self.acc_diag.bg_d0_hits += 1;
                    }
                    if self.slots[sid].last_hv_count > 0 && !token_ids.is_empty() {
                        let t0 = token_ids[0];
                        let hvc = self.slots[sid].last_hv_count.min(8);
                        self.acc_diag.hv_evals += 1;
                        if self.slots[sid].last_hv_top[0].0 == t0 {
                            self.acc_diag.hv_top1_hits += 1;
                        }
                        if self.slots[sid].last_hv_top[..hvc.min(4)].iter().any(|&(tk, _)| tk == t0) {
                            self.acc_diag.hv_top4_hits += 1;
                        }
                        if self.slots[sid].last_hv_top[..hvc].iter().any(|&(tk, _)| tk == t0) {
                            self.acc_diag.hv_top8_hits += 1;
                        }
                    }
                }
            }
            if self.enable_episodic_cache && acc < k_eval && acc < token_ids.len() {
                let rej = self.slots[sid].last_drafts[acc];
                let bonus = token_ids[acc];
                let t_tag = self.slots[sid].tenant_tag;
                if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &token_ids[..acc]) {
                    self.episodic_cache.record_for_tenant(t_tag, ctx3, rej, bonus);
                }
            }
            let prev_ef = self.slots[sid].last_draft_ent_feat;
            let prev_mf = self.slots[sid].last_draft_mgn_feat;
            let prev_vf = self.slots[sid].last_draft_vel_feat;
            for k in 0..k_eval {
                let z_slice = &self.slots[sid].last_draft_z_eff[k * d_u..(k + 1) * d_u];
                let lp = self.slots[sid].last_draft_logit_p[k];
                if k < acc {
                    self.conf_head.update_bce_with_telemetry(k, lp, z_slice, prev_ef, prev_mf, prev_vf, 1.0);
                } else if k == acc {
                    self.conf_head.update_bce_with_telemetry(k, lp, z_slice, prev_ef, prev_mf, prev_vf, 0.0);
                    break;
                }
            }
            self.slots[sid].last_draft_k = 0;

            // Update loopy-style dynamic copy-lookup ramp level when previous step used dynamic burst
            if self.slots[sid].last_n_block > 0 {
                let n_block = self.slots[sid].last_n_block;
                let n_more = self.slots[sid].last_n_more;
                let more_hits = acc.saturating_sub(n_block);
                let lvl = &mut self.slots[sid].lookup_level;
                if acc < n_block {
                    *lvl = lvl.saturating_sub(1);
                } else if n_more == 0 {
                    *lvl = (*lvl).max(1);
                } else if more_hits >= n_more {
                    let used = LOOKUP_STEPS
                        .iter()
                        .position(|&s| s >= n_more)
                        .unwrap_or(LOOKUP_STEPS.len() - 1);
                    *lvl = (used.max(*lvl) + LOOKUP_RAMP).min(LOOKUP_STEPS.len() - 1);
                } else if more_hits * 2 < n_more {
                    *lvl = lvl.saturating_sub(1).max(1);
                }
                self.slots[sid].last_n_block = 0;
                self.slots[sid].last_n_more = 0;
            }

            // Adaptive plateau pacing (16 -> 128 ingests once warm & stable; snap to 16 on domain shift)
            let (_, _, ema_c, _) = self.trainer.stats();
            let diff = (self.alpha_ema - self.plateau_alpha).abs();
            if ema_c >= 4000 && diff < 0.015 {
                self.stable_ingests += 1;
                if self.stable_ingests >= 400 {
                    self.eff_train_every = 128;
                }
            } else if diff > 0.03 {
                self.plateau_alpha = self.alpha_ema;
                self.stable_ingests = 0;
                self.eff_train_every = 16;
            } else {
                self.plateau_alpha = self.plateau_alpha * 0.98 + self.alpha_ema * 0.02;
            }
        }

        let prev_h: Option<Arc<[f32]>> = if self.slots[sid].has_h && self.hidden_dim > 0 {
            Some(Arc::from(self.slots[sid].last_h.as_slice()))
        } else {
            None
        };
        let prev_ctx_window = self.slots[sid].snapshot_ctx_window();

        let mut z_steps: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len().min(K_HORIZONS));
        let mut x_base_steps: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len().min(K_HORIZONS));
        let mut mlp_act_steps: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len().min(K_HORIZONS));
        let mut valid_toks: Vec<i32> = Vec::with_capacity(token_ids.len().min(K_HORIZONS));
        let adp_snap_obs = self.trainer.snapshot_live();
        let mlp_inter = self.core.dims.mlp_inter;
        let mut g2_dx = [0.0f32; MAX_D_U];

        // Update Tier-1 history & byte tail FIRST so we can lazily defer neural GPU observe
        // whenever Tier-1 already has an unambiguous full-K match for the upcoming propose() (<5 us!).
        self.slots[sid].append_hist(token_ids);
        self.slots[sid].append_bytes_from_tokens(&self.trie, token_ids);

        let t1_defer_k = self.neural_k_cap;
        let mut probe_t1 = [-1i32; K_HORIZONS];
        let (pt1_len, pt1_mlen) = if self.enable_tier1 {
            self.slots[sid].propose_tier1_with_mlen(t1_defer_k, &mut probe_t1)
        } else {
            (0, 0)
        };
        let obs_ws_slice: &[i32] = if let Some(ref tid) = self.slots[sid].tenant_id {
            self.tenant_workspace_tokens.get(tid).map(|v| v.as_slice()).unwrap_or(&[])
        } else if self.mixed_tenant_isolated {
            &[]
        } else {
            &self.workspace_tokens
        };
        let (ws_len, ws_mlen) = if self.enable_tier1 && !obs_ws_slice.is_empty() && pt1_mlen < self.t1_early_min_match {
            Self::propose_workspace_tier1_with_mlen(&self.slots[sid].hist, obs_ws_slice, t1_defer_k, &mut probe_t1)
        } else {
            (0, 0)
        };
        let defer_neural = self.enable_tier1
            && ((pt1_len >= t1_defer_k && pt1_mlen >= self.t1_early_min_match)
                || (ws_len >= t1_defer_k && ws_mlen >= self.t1_early_min_match));

        if let Some((zs, xs, ms)) = precomputed_z {
            let mut cur_has_prev = self.slots[sid].has_prev_gear2;
            let mut cur_xb = self.slots[sid].prev_x_base.clone();
            let mut cur_ma = self.slots[sid].prev_mlp_act.clone();
            for (idx, &tid) in token_ids.iter().enumerate() {
                if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                    z_steps.push(zs[idx].clone());
                    valid_toks.push(tid);
                    if cur_has_prev {
                        x_base_steps.push(cur_xb.clone());
                        mlp_act_steps.push(cur_ma.clone());
                    }
                }
                if idx < xs.len() && idx < ms.len() && xs[idx].len() >= d_u && ms[idx].len() >= mlp_inter {
                    cur_xb.copy_from_slice(&xs[idx][..d_u]);
                    cur_ma.copy_from_slice(&ms[idx][..mlp_inter]);
                    if adp_snap_obs.has_gear2_w2_lora() {
                        adp_snap_obs.last_layer_w2_delta(&cur_ma, &mut g2_dx[..d_u]);
                        for j in 0..d_u {
                            cur_xb[j] -= g2_dx[j];
                        }
                    }
                    cur_has_prev = true;
                }
            }
            if cur_has_prev {
                self.slots[sid].prev_x_base.copy_from_slice(&cur_xb);
                self.slots[sid].prev_mlp_act.copy_from_slice(&cur_ma);
                self.slots[sid].has_prev_gear2 = true;
            }
        } else if defer_neural {
            self.slots[sid].queue_pending_neural(token_ids);
            self.slots[sid].has_prev_gear2 = false;
        } else {
            self.flush_pending_neural(sid);
            // After a huge (>32-token) dynamic copy-lookup burst, only advance the recurrent GPU state
            // over the trailing 32 tokens (skipping replay ingestion so verbatim copies don't overfit adapters).
            let obs_slice = if token_ids.len() > 32 {
                &token_ids[token_ids.len() - 32..]
            } else {
                token_ids
            };
            let want_z_obs = token_ids.len() <= 32;
            #[allow(unused_mut)]
            let mut used_cuda = false;
            #[cfg(feature = "cuda")]
            if let Some(ref mut c) = self.cuda {
                if sid < MAX_CUDA_SLOTS {
                    c.select_slot(sid);
                    let zs = c.observe_tokens(obs_slice, want_z_obs);
                    if want_z_obs {
                        for (idx, &tid) in obs_slice.iter().enumerate() {
                            if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                                z_steps.push(zs[idx].clone());
                                valid_toks.push(tid);
                            }
                        }
                    }
                    used_cuda = true;
                }
            }
            #[cfg(feature = "levelzero")]
            if !used_cuda {
                if let Some(ref mut l) = self.l0 {
                    if sid < MAX_L0_SLOTS {
                        l.select_slot(sid);
                        let ob = l.observe_tokens_with_gear2(obs_slice, want_z_obs);
                        if want_z_obs {
                            let mut cur_has_prev = self.slots[sid].has_prev_gear2;
                            let mut cur_xb = self.slots[sid].prev_x_base.clone();
                            let mut cur_ma = self.slots[sid].prev_mlp_act.clone();
                            for (idx, &tid) in obs_slice.iter().enumerate() {
                                if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < ob.z_steps.len() {
                                    z_steps.push(ob.z_steps[idx].clone());
                                    valid_toks.push(tid);
                                    if cur_has_prev {
                                        x_base_steps.push(cur_xb.clone());
                                        mlp_act_steps.push(cur_ma.clone());
                                    }
                                }
                                if idx < ob.x_steps.len() && idx < ob.mlp_steps.len() {
                                    cur_xb.copy_from_slice(&ob.x_steps[idx][..d_u]);
                                    cur_ma.copy_from_slice(&ob.mlp_steps[idx][..mlp_inter]);
                                    if adp_snap_obs.has_gear2_w2_lora() {
                                        adp_snap_obs.last_layer_w2_delta(&cur_ma, &mut g2_dx[..d_u]);
                                        for j in 0..d_u {
                                            cur_xb[j] -= g2_dx[j];
                                        }
                                    }
                                    cur_has_prev = true;
                                }
                            }
                            if cur_has_prev {
                                self.slots[sid].prev_x_base.copy_from_slice(&cur_xb);
                                self.slots[sid].prev_mlp_act.copy_from_slice(&cur_ma);
                                self.slots[sid].has_prev_gear2 = true;
                            }
                        } else {
                            self.slots[sid].has_prev_gear2 = false;
                        }
                        used_cuda = true;
                    }
                }
            }
            #[cfg(feature = "vulkan")]
            if !used_cuda {
                if let Some(ref mut v) = self.vulkan {
                    if sid < MAX_VULKAN_SLOTS {
                        v.select_slot(sid);
                        let zs = v.observe_tokens(obs_slice, want_z_obs);
                        if want_z_obs {
                            for (idx, &tid) in obs_slice.iter().enumerate() {
                                if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                                    z_steps.push(zs[idx].clone());
                                    valid_toks.push(tid);
                                }
                            }
                        }
                        used_cuda = true;
                    }
                }
            }
            #[cfg(feature = "metal")]
            if !used_cuda {
                if let Some(ref mut m) = self.metal {
                    if sid == 0 {
                        let zs = m.observe_tokens(obs_slice, want_z_obs);
                        if want_z_obs {
                            for (idx, &tid) in obs_slice.iter().enumerate() {
                                if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                                    z_steps.push(zs[idx].clone());
                                    valid_toks.push(tid);
                                }
                            }
                        }
                        used_cuda = true;
                    }
                }
            }

            if !used_cuda {
                let mut x = [0.0f32; MAX_D_U];
                let mut z_out = [0.0f32; MAX_D_U];
                let mut xb_out = [0.0f32; MAX_D_U];
                let mut ma_out = vec![0.0f32; mlp_inter];
                for &tid in obs_slice {
                    // Guard against phantom padded vocab IDs >= vocab_size (e.g. Qwen/DeepSeek padded lm_head)
                    if tid < 0 || (tid as usize) >= self.trie.vocab_size {
                        continue;
                    }
                    if want_z_obs && z_steps.len() < K_HORIZONS {
                        z_steps.push(self.slots[sid].committed_z.clone());
                        valid_toks.push(tid);
                        if self.slots[sid].has_prev_gear2 {
                            x_base_steps.push(self.slots[sid].prev_x_base.clone());
                            mlp_act_steps.push(self.slots[sid].prev_mlp_act.clone());
                        }
                    }
                    self.lookup_embed(tid, &mut x[..d_u]);
                    self.core.backbone_step_with_gear2(
                        &x[..d_u],
                        &mut self.slots[sid].committed_state,
                        &adp_snap_obs,
                        &mut z_out[..d_u],
                        &mut xb_out[..d_u],
                        &mut ma_out,
                    );
                    self.slots[sid].committed_z.copy_from_slice(&z_out[..d_u]);
                    self.slots[sid].prev_x_base.copy_from_slice(&xb_out[..d_u]);
                    self.slots[sid].prev_mlp_act.copy_from_slice(&ma_out);
                    self.slots[sid].has_prev_gear2 = true;
                }
            }
        }

        // Extract live target-stream frontier telemetry (entropy H_t and top-2 margin m_t)
        // unconditionally from the last 16-entry slice so adaptive gating stays fresh even during Tier-1 stretches.
        if let Some(lps) = top16_logprobs {
            let n_lps_steps = lps.len() / 16;
            if n_lps_steps > 0 {
                let last_base = (n_lps_steps - 1) * 16;
                let (ent, mgn) = compute_top16_entropy_margin(&lps[last_base..last_base + 16]);
                self.slots[sid].record_stream_telemetry(ent, mgn);
            }
        }

        // Unpack verified target hidden rows (`[n_h_rows, hidden_dim]`):
        // - Last row becomes `slots[sid].last_h` (frontier for the upcoming `propose()`).
        // - Earlier accepted rows immediately update EMA stats and supply extra causal bridge supervision!
        let mut h_rows_valid: Option<(&[f32], usize)> = None;
        let mut h_last_row: Option<&[f32]> = None;
        if let Some((h_flat, req_rows)) = frontier_hidden_rows {
            if self.hidden_dim > 0 && req_rows > 0 && h_flat.len() >= self.hidden_dim {
                let avail_rows = (h_flat.len() / self.hidden_dim).min(req_rows);
                if avail_rows > 0 {
                    let last_off = (avail_rows - 1) * self.hidden_dim;
                    let hf = &h_flat[last_off..last_off + self.hidden_dim];
                    // Compute hidden-state velocity `1 - cos(h_t, h_{t-1})` for OnlineConfidenceHead
                    if avail_rows >= 2 {
                        let prev_row = &h_flat[(avail_rows - 2) * self.hidden_dim..last_off];
                        self.slots[sid].record_h_velocity(compute_hidden_velocity(hf, prev_row));
                    } else if let Some(ref ph) = prev_h {
                        self.slots[sid].record_h_velocity(compute_hidden_velocity(hf, ph));
                    }
                    self.slots[sid].last_h[..self.hidden_dim].copy_from_slice(hf);
                    self.slots[sid].has_h = true;
                    self.slots[sid].h_dirty_ctx = true;
                    h_rows_valid = Some((h_flat, avail_rows));
                    h_last_row = Some(hf);

                    #[allow(unused_mut)]
                    let mut has_gpu_slot = false;
                    #[cfg(feature = "cuda")]
                    { has_gpu_slot |= self.cuda.is_some() && sid < MAX_CUDA_SLOTS; }
                    #[cfg(feature = "levelzero")]
                    { has_gpu_slot |= self.l0.is_some() && sid < MAX_L0_SLOTS; }
                    #[cfg(feature = "vulkan")]
                    { has_gpu_slot |= self.vulkan.is_some() && sid < MAX_VULKAN_SLOTS; }
                    #[cfg(feature = "metal")]
                    { has_gpu_slot |= self.metal.is_some() && sid == 0; }

                    // Push earlier accepted hidden rows into GPU d_slot_ctx (the final row `hf` is pushed
                    // for FREE inside the upcoming `propose` command list via `h_dirty_ctx = true`!)
                    #[cfg(feature = "levelzero")]
                    if self.enable_push_early_ctx && avail_rows >= 2 && avail_rows <= 6 && sid < MAX_L0_SLOTS {
                        if let Some(ref mut l) = self.l0 {
                            let n_early = avail_rows - 1;
                            let u_early = l.push_ctx_rows(sid, &h_flat[..n_early * self.hidden_dim], n_early);
                            for r_idx in 0..n_early {
                                self.slots[sid].push_ctx_u(&u_early[r_idx * BRIDGE_BOTTLENECK..(r_idx + 1) * BRIDGE_BOTTLENECK]);
                            }
                        }
                    }

                    if !has_gpu_slot && !self.slots[sid].ctx_ring.is_empty() {
                        let mut u_ctx = [0.0f32; BRIDGE_BOTTLENECK];
                        for r_idx in 0..avail_rows {
                            let row = &h_flat[r_idx * self.hidden_dim..(r_idx + 1) * self.hidden_dim];
                            if adp_snap_obs.project_ctx(row, &mut u_ctx) {
                                self.slots[sid].push_ctx_u(&u_ctx);
                            }
                        }
                        self.slots[sid].h_dirty_ctx = false;
                    }

                    // Update EMA with all earlier accepted rows (`h_last_row` updates inside `trainer.ingest` below)
                    for r_idx in 0..(avail_rows - 1) {
                        let row = &h_flat[r_idx * self.hidden_dim..(r_idx + 1) * self.hidden_dim];
                        self.trainer.update_ema_only(row);
                    }
                    if valid_toks.is_empty() {
                        self.trainer.update_ema_only(hf);
                    }
                }
            }
        }

        if !valid_toks.is_empty() {
            let (tk_ids_opt, tk_probs_opt) = match (top16_ids, top16_logprobs) {
                (Some(ids), Some(lps)) if ids.len() >= 16 && lps.len() >= 16 => {
                    let n_steps = (ids.len() / 16).min(valid_toks.len());
                    let mut all_ids = Vec::with_capacity(n_steps);
                    let mut all_probs = Vec::with_capacity(n_steps);
                    for st in 0..n_steps {
                        let base = st * 16;
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..16 {
                            let v = lps[base + j];
                            if v.is_finite() && v > mx {
                                mx = v;
                            }
                        }
                        if !mx.is_finite() {
                            mx = 0.0;
                        }
                        let mut sum_e = 0.0f32;
                        let mut ps = Vec::with_capacity(16);
                        for j in 0..16 {
                            let v = lps[base + j];
                            let e = if v.is_finite() { (v - mx).clamp(-80.0, 0.0).exp() } else { 0.0 };
                            ps.push(e);
                            sum_e += e;
                        }
                        let inv = 1.0 / sum_e.max(1e-12);
                        for p in &mut ps {
                            *p *= inv;
                        }
                        all_ids.push(ids[base..base + 16].to_vec());
                        all_probs.push(ps);
                    }
                    (Some(all_ids), Some(all_probs))
                }
                _ => (None, None),
            };

            let have_full_g2 = x_base_steps.len() == valid_toks.len() && mlp_act_steps.len() == valid_toks.len();
            let post_ctx_window = self.slots[sid].snapshot_ctx_window();

            // Strictly-convex GPU online Top-16 KL distillation + mini-batch replay ring on [z_eff || b_hid]
            #[cfg(feature = "levelzero")]
            if self.enable_hot_vocab
                && !self.mixed_tenant_isolated
                && self.watchdog_cooldown_steps == 0
                && sid < MAX_L0_SLOTS
                && self.slots[sid].has_prev_hv_feat
                && std::env::var("UNISPEC_HV_FREEZE").map(|v| v != "1").unwrap_or(true)
            {
                let (_, _, cur_ema_c, _) = self.trainer.stats();
                if cur_ema_c >= BRIDGE_EMA_WARMUP || self.hidden_dim == 0 {
                    let v_sz = self.trie.vocab_size;
                    let hv_lr = std::env::var("UNISPEC_HV_LR")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 0.1)
                        .unwrap_or(1.5e-3);
                    // Multi-step HotVocabHead supervision: train on step 0 AND any accepted steps j=1..n_hv_steps
                    // using their causal last_draft_z_eff[j] + prev_hv_feat[d_u..] + target top-16!
                    let n_hv_steps = if let Some(ref ids) = tk_ids_opt {
                        ids.len().min(valid_toks.len()).min(K_HORIZONS)
                    } else {
                        1usize
                    };
                    let base_feat = self.slots[sid].prev_hv_feat.clone();
                    let last_z_copy = self.slots[sid].last_draft_z_eff.clone();
                    let last_k_saved = saved_last_draft_k;
                    for hv_st in 0..n_hv_steps {
                        if hv_st > 0 && (hv_st >= last_k_saved || last_z_copy.len() < (hv_st + 1) * d_u) {
                            break;
                        }
                        let tk_cur = match (&tk_ids_opt, &tk_probs_opt) {
                            (Some(ids), Some(ps)) if hv_st < ids.len() && hv_st < ps.len() => {
                                Some((ids[hv_st].as_slice(), ps[hv_st].as_slice()))
                            }
                            _ => None,
                        };
                        let mut t_slots = [0i32; 16];
                        let mut t_probs = [0.0f32; 16];
                        let mut nt = 0usize;
                        let mut psum = 0.0f32;
                        if let Some((tids, tps)) = tk_cur {
                            for (&tid, &pr) in tids.iter().zip(tps.iter()).take(16) {
                                if pr > 1e-4 {
                                    if let Some(sl) = self.hv_table.ensure_slot(tid, v_sz) {
                                        t_slots[nt] = sl;
                                        t_probs[nt] = pr;
                                        psum += pr;
                                        nt += 1;
                                    }
                                }
                            }
                        }
                        if nt == 0 {
                            if let Some(sl) = self.hv_table.ensure_slot(valid_toks[hv_st], v_sz) {
                                t_slots[0] = sl;
                                t_probs[0] = 1.0;
                                psum = 1.0;
                                nt = 1;
                            }
                        }
                        if nt > 0 && psum > 1e-6 {
                            let inv = 1.0 / psum;
                            for p in &mut t_probs[..nt] {
                                *p *= inv;
                            }
                            let active_n = self.hv_table.len();
                            self.hv_table.steps += 1;
                            let step_n = self.hv_table.steps;
                            let mut feat_owned = base_feat.clone();
                            if hv_st > 0 {
                                feat_owned[..d_u].copy_from_slice(&last_z_copy[hv_st * d_u..(hv_st + 1) * d_u]);
                            }
                            if let Some(ref mut l) = self.l0 {
                                l.hv_train_step(
                                    &feat_owned,
                                    active_n,
                                    &t_slots[..nt],
                                    &t_probs[..nt],
                                    hv_lr,
                                    1e-2,
                                    step_n,
                                );
                            }
                            let rep_sample = HvReplaySample {
                                feat: feat_owned,
                                t_slots,
                                t_probs,
                                nt,
                            };
                            if self.hv_replay.len() < HV_REPLAY_CAP {
                                self.hv_replay.push(rep_sample);
                            } else {
                                let wp = self.hv_replay_ptr % HV_REPLAY_CAP;
                                self.hv_replay[wp] = rep_sample;
                                self.hv_replay_ptr = (wp + 1) % HV_REPLAY_CAP;
                            }
                        }
                    }
                    // Run mini-batch replay steps from 512-slot ring once per observe (~0.04ms each on B70!)
                    let active_n = self.hv_table.len();
                    let rlen = self.hv_replay.len();
                    let n_rep = self.hv_replay_steps.min(rlen.saturating_sub(1));
                    if n_rep > 0 && active_n > 0 {
                        if let Some(ref mut l) = self.l0 {
                            for _ in 0..n_rep {
                                let mut x = self.hv_replay_rng;
                                x ^= x >> 12;
                                x ^= x << 25;
                                x ^= x >> 27;
                                self.hv_replay_rng = x;
                                let ridx = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) as usize) % rlen;
                                let rs = &self.hv_replay[ridx];
                                self.hv_table.steps += 1;
                                let sn = self.hv_table.steps;
                                l.hv_train_step(
                                    &rs.feat,
                                    active_n,
                                    &rs.t_slots[..rs.nt],
                                    &rs.t_probs[..rs.nt],
                                    hv_lr,
                                    1e-2,
                                    sn,
                                );
                            }
                        }
                    }
                }
                self.slots[sid].has_prev_hv_feat = false;
            }

            let allow_shared_ingest = !self.mixed_tenant_isolated && self.watchdog_cooldown_steps == 0;
            let slot_tenant_tag = self.slots[sid].tenant_tag;
            #[cfg(feature = "cuda")]
            let need_f32_h = self.cuda_trainer.is_some();
            #[cfg(not(feature = "cuda"))]
            let need_f32_h = false;

            // Extra causal bridge supervision from intermediate accepted target hidden rows `h_rows[0..avail_rows-1]`:
            // `h_rows[p]` (hidden state after token `p-1`) causally aligns with `z_steps[p+1..]` -> `valid_toks[p+1..]`
            // at the exact same 1-step offset as `propose()`.
            if allow_shared_ingest {
                if let Some((h_flat, avail_rows)) = h_rows_valid {
                    if avail_rows >= 2 && valid_toks.len() >= 2 && z_steps.len() >= 2 {
                        let max_extra = (avail_rows - 1)
                            .min(valid_toks.len() - 1)
                            .min(z_steps.len() - 1)
                            .min(K_HORIZONS - 1);
                        for p in 0..max_extra {
                            let row = &h_flat[p * self.hidden_dim..(p + 1) * self.hidden_dim];
                            let sub_ids = tk_ids_opt.as_ref().and_then(|v| {
                                if p + 1 < v.len() { Some(v[p + 1..].to_vec()) } else { None }
                            });
                            let sub_probs = tk_probs_opt.as_ref().and_then(|v| {
                                if p + 1 < v.len() { Some(v[p + 1..].to_vec()) } else { None }
                            });
                            let (hr_f32, hr_bf16) = if need_f32_h {
                                (Some(Arc::from(row)), None)
                            } else {
                                (None, Some(OnlineAdapter::pack_f32_to_bf16_arc(row)))
                            };
                            let extra_sample = ReplaySample {
                                z_steps: z_steps[p + 1..].to_vec(),
                                target_toks: valid_toks[p + 1..].to_vec(),
                                h_raw: hr_f32,
                                h_raw_bf16: hr_bf16,
                                ctx_window: post_ctx_window.clone(),
                                last_x_base: if have_full_g2 { Some(x_base_steps[p + 1..].to_vec()) } else { None },
                                last_mlp_act: if have_full_g2 { Some(mlp_act_steps[p + 1..].to_vec()) } else { None },
                                topk_ids: sub_ids,
                                topk_probs: sub_probs,
                                tenant_tag: slot_tenant_tag,
                            };
                            self.trainer.ingest(extra_sample, None);
                        }
                    }
                }

                let (main_h_f32, main_h_bf16) = match prev_h {
                    Some(ref h_arc) if !need_f32_h => (None, Some(OnlineAdapter::pack_f32_to_bf16_arc(h_arc))),
                    other => (other, None),
                };
                let sample = ReplaySample {
                    z_steps,
                    target_toks: valid_toks,
                    h_raw: main_h_f32,
                    h_raw_bf16: main_h_bf16,
                    ctx_window: prev_ctx_window,
                    last_x_base: if have_full_g2 { Some(x_base_steps) } else { None },
                    last_mlp_act: if have_full_g2 { Some(mlp_act_steps) } else { None },
                    topk_ids: tk_ids_opt,
                    topk_probs: tk_probs_opt,
                    tenant_tag: slot_tenant_tag,
                };
                self.trainer.ingest(sample, h_last_row);
            }

            #[cfg(feature = "cuda")]
            if allow_shared_ingest && self.cuda_train_enabled {
                if let Some(ref mut ct) = self.cuda_trainer {
                    if let Some((batch, mu, var, ema_c)) =
                        self.trainer.try_pop_cuda_batch_paced(&mut self.cuda_rng, self.eff_train_every)
                    {
                        let refs: Vec<&ReplaySample> = batch.iter().collect();
                        for _ in 0..2 {
                            ct.step_batch(&refs, &mu, &var, ema_c, true, false);
                        }
                        self.trainer.record_external_cuda_stats(ct.swaps_applied, ct.steps_done);
                    }
                }
            }
        }

        let (swaps, _, _, _) = self.trainer.stats();
        if swaps >= self.last_saved_swaps + 50 && self.last_save_time.elapsed().as_secs() >= 30 {
            self.save_adapter_async_if_configured();
            self.last_saved_swaps = swaps;
        }
    }

    pub fn observe_cuda(
        &mut self,
        slot_id: i32,
        token_ids: &[i32],
        num_accepted: i32,
        num_proposed: i32,
        d_hidden: *const f32,
        d_logits_base: *const f32,
        logits_stride: i64,
    ) {
        #[cfg(feature = "cuda")]
        {
            let n_comm = token_ids.len().min(K_HORIZONS + 1);
            let want_h = !d_hidden.is_null() && self.hidden_dim > 0;
            let want_tk = !d_logits_base.is_null() && n_comm > 0 && self.trie.vocab_size >= 16;
            if let Some(ref mut c) = self.cuda {
                let h_slice = if want_h { Some(self.dev_h_stage.as_mut_slice()) } else { None };
                let tk_i_slice = if want_tk { Some(&mut self.dev_tk_ids_stage[..n_comm * 16]) } else { None };
                let tk_l_slice = if want_tk { Some(&mut self.dev_tk_lps_stage[..n_comm * 16]) } else { None };
                c.extract_dev_obs(d_hidden, d_logits_base, logits_stride, n_comm, h_slice, tk_i_slice, tk_l_slice);
                let h_owned = if want_h { Some(self.dev_h_stage.clone()) } else { None };
                let tk_i_owned = if want_tk { Some(self.dev_tk_ids_stage[..n_comm * 16].to_vec()) } else { None };
                let tk_l_owned = if want_tk { Some(self.dev_tk_lps_stage[..n_comm * 16].to_vec()) } else { None };
                self.observe(
                    slot_id,
                    token_ids,
                    num_accepted,
                    num_proposed,
                    h_owned.as_deref(),
                    tk_i_owned.as_deref(),
                    tk_l_owned.as_deref(),
                );
                return;
            }
        }
        let _ = (d_hidden, d_logits_base, logits_stride);
        self.observe(slot_id, token_ids, num_accepted, num_proposed, None, None, None);
    }

    #[inline]
    fn trailing_3gram(hist: &[i32], extra: &[i32]) -> Option<[i32; 3]> {
        let total = hist.len() + extra.len();
        if total < 3 {
            return None;
        }
        let get = |idx: usize| -> i32 {
            if idx < hist.len() {
                hist[idx]
            } else {
                extra[idx - hist.len()]
            }
        };
        Some([get(total - 3), get(total - 2), get(total - 1)])
    }

    #[allow(dead_code)]
    #[inline]
    fn cosine_with_vocab_tok(&self, z_eff: &[f32], tid: i32) -> f32 {
        let d_u = self.core.dims.d_u;
        let v = self.trie.vocab_size;
        if tid < 0 || (tid as usize) >= v {
            return -1.0;
        }
        let idx = tid as usize;
        let row = &self.e_full_q8[idx * d_u..(idx + 1) * d_u];
        let mut dot = 0.0f32;
        let mut nz = 0.0f32;
        let mut ne = 0.0f32;
        for i in 0..d_u {
            let zv = z_eff[i];
            let ev = row[i] as f32;
            dot += zv * ev;
            nz += zv * zv;
            ne += ev * ev;
        }
        dot / ((nz.sqrt() * ne.sqrt()) + 1e-6)
    }

    /// Propose up to `k_max` draft token IDs into `out_drafts`. Never mutates `committed_state`!
    pub fn propose(&mut self, slot_id: i32, k_max: usize, out_drafts: &mut [i32]) -> usize {
        let k_t1 = k_max.min(out_drafts.len()).min(15);
        let k = k_t1.min(self.neural_k_cap);
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() || k == 0 {
            return 0;
        }
        let sid = slot_id as usize;
        let d_u = self.core.dims.d_u;

        // 1. Tier-1 suffix match + competing candidate check for Soft Tier-1 Semantic Pointer.
        // Tier-1 exact matches cost <5 us (0 GPU launch) and are NOT bounded by neural K_HORIZONS=5,
        // so when k_max > 5 (e.g. K=7..15 on coding/RAG/workspace tasks) we return up to k_t1 tokens!
        let mut t1_full = [-1i32; 15];
        let mut t1_cands = [-1i32; 4];
        let (mut t1_len, mut t1_mlen) = if self.enable_tier1 {
            self.slots[sid].propose_tier1_with_mlen(k_t1, &mut t1_full)
        } else {
            (0, 0)
        };
        let ws_slice: &[i32] = if let Some(ref tid) = self.slots[sid].tenant_id {
            self.tenant_workspace_tokens.get(tid).map(|v| v.as_slice()).unwrap_or(&[])
        } else if self.mixed_tenant_isolated {
            &[]
        } else {
            &self.workspace_tokens
        };
        if self.enable_tier1 && !ws_slice.is_empty() && t1_mlen < 4 {
            let mut ws_full = [-1i32; 15];
            let (ws_len, ws_mlen) =
                Self::propose_workspace_tier1_with_mlen(&self.slots[sid].hist, ws_slice, k_t1, &mut ws_full);
            if ws_len > 0 && (ws_mlen > t1_mlen || t1_len == 0) {
                t1_full[..ws_len].copy_from_slice(&ws_full[..ws_len]);
                t1_len = ws_len;
                t1_mlen = ws_mlen;
            }
        }
        // Fast early-exit ONLY when Tier-1 has a high-precision match (>= t1_early_min_match, default 3-gram!).
        // Noisy 2-gram collisions in 22K+ prompts should NOT bypass the 4-tap neural bridge + HotVocab + Tree!
        if t1_len >= k && t1_mlen >= self.t1_early_min_match {
            let take = t1_len.min(k_t1);
            out_drafts[..take].copy_from_slice(&t1_full[..take]);
            let mut k_eff = take;
            if self.enable_episodic_cache {
                let t_tag = self.slots[sid].tenant_tag;
                for j in 0..k_eff {
                    if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                        if let Some(corr) = self.episodic_cache.lookup_for_tenant(t_tag, ctx3, out_drafts[j]) {
                            out_drafts[j] = corr;
                            k_eff = j + 1;
                            break;
                        }
                    }
                }
            }
            let rec_k = k_eff.min(K_HORIZONS);
            self.slots[sid].last_drafts[..rec_k].copy_from_slice(&out_drafts[..rec_k]);
            self.slots[sid].last_draft_k = rec_k;
            self.slots[sid].last_draft_from_tier1 = true;
            self.slots[sid].last_draft_t1_mlen = t1_mlen;
            return k_eff;
        }
        // If match was only a weak 2-gram (< t1_early_min_match), do NOT force-override neural step 0;
        // let neural + HotVocab + Soft Tier-1 / Tree decide!
        if t1_mlen < self.t1_early_min_match {
            t1_len = 0;
        }
        #[allow(unused_variables)]
        let n_cands = if self.enable_tier1 && self.enable_soft_tier1 {
            self.slots[sid].propose_tier1_candidates(&mut t1_cands)
        } else {
            0
        };
        let mut t1_buf = [-1i32; K_HORIZONS];
        let t1_copy = t1_len.min(K_HORIZONS);
        t1_buf[..t1_copy].copy_from_slice(&t1_full[..t1_copy]);
        let t1_len = t1_copy;

        // 1b. Native JSON / Tool-Call Schema Byte Mask fallback when Tier-1 didn't hit full K (<1 us)
        if self.enable_json_mask {
            if let Some(forced_bytes) = self.slots[sid]
                .json_mask
                .forced_continuation_bytes(&self.slots[sid].byte_tail)
            {
                let n_forced = self.trie.encode_greedy_prefix(&forced_bytes, k, out_drafts);
                if n_forced > t1_len {
                    self.slots[sid].last_drafts[..n_forced].copy_from_slice(&out_drafts[..n_forced]);
                    self.slots[sid].last_draft_k = n_forced;
                    return n_forced;
                }
            }
        }

        let adapter = self.trainer.snapshot_live();
        let (cur_swaps, _, cur_ema_c, _) = self.trainer.stats();
        // Only trigger cold-start shadow gating before the adapter is warm; long K=15 Tier-1 bursts
        // that reject early pull alpha_ema below 0.25 even when the neural bridge is fully trained.
        let is_cold = self.enable_shadow_cold
            && !self.has_warm_adapter
            && (cur_ema_c < BRIDGE_EMA_WARMUP || cur_swaps < 15);

        // Shadow-Learn Cold-Start fast bypass: before OpaqueFeatureBridge unlocks (ema < BRIDGE_EMA_WARMUP) and
        // with no Tier-1 match, return K_eff = 0 immediately (0.00 ms propose, T=1 pure AR speed)
        // while observe() keeps running in shadow mode so AsyncRustTrainer learns at full speed.
        // Skip cold bypass once the slot has >= 256 history tokens (e.g. after Tier-1 deferred stretches).
        if is_cold && t1_len == 0 && cur_ema_c < BRIDGE_EMA_WARMUP && self.slots[sid].hist.len() < 256 {
            self.slots[sid].last_draft_k = 0;
            return 0;
        }
        self.flush_pending_neural(sid);

        // Dynamic marginal break-even threshold: scales smoothly with live stream speed
        // AND per-slot verifier entropy/margin telemetry when available.
        #[allow(unused_variables)]
        let live_tok_per_ms = (self.tok_per_round_ema / self.round_ms_ema.max(0.5)).clamp(0.01, 1.0);
        #[allow(unused_variables)]
        let base_tail_thresh = (live_tok_per_ms * 0.85).clamp(0.15, 0.28);
        #[allow(unused_variables)]
        let tail_thresh = self.tail_thresh_override
            .unwrap_or_else(|| self.slots[sid].modulate_tail_thresh(base_tail_thresh));
        #[allow(unused_variables)]
        let (ent_feat, mgn_feat, vel_feat) = self.slots[sid].stream_conf_features();

        // 2a. Fast L2-resident W8A16 CUDA-Graph path (~0.42 ms on GPU!) with dynamic marginal roofline gate
        #[cfg(feature = "cuda")]
        if let Some(ref mut c) = self.cuda {
            if sid < MAX_CUDA_SLOTS {
                c.select_slot(sid);
                if let Some(ref mut ct) = self.cuda_trainer {
                    if ct.maybe_swap_d2d(c) {
                        self.trainer.record_external_cuda_stats(ct.swaps_applied, ct.steps_done);
                    }
                } else {
                    let (swaps, _, _, _) = self.trainer.stats();
                    c.sync_adapter_if_needed(&adapter, swaps);
                }
                let h_opt = if self.slots[sid].has_h && self.hidden_dim > 0 {
                    Some(self.slots[sid].last_h.as_slice())
                } else {
                    None
                };
                let mut logps = [0.0f32; K_HORIZONS];
                let mut z_effs = vec![0.0f32; K_HORIZONS * d_u];
                let t1_pass_len = if n_cands >= 2 { 0 } else { t1_len };
                c.propose_with_conf(k, h_opt, &t1_buf, t1_pass_len, out_drafts, &mut logps, &mut z_effs);

                // Soft Tier-1 Semantic Pointer tie-breaker when 2..4 competing suffix continuations exist
                // Only override when semantic cosine beats neural argmax by > 0.12 so we don't clamp k_limit=1 on weak matches
                let mut soft_t1_overrode_0 = false;
                if self.enable_soft_tier1 && n_cands >= 2 {
                    let z0 = &z_effs[..d_u];
                    let base_cos = self.cosine_with_vocab_tok(z0, out_drafts[0]);
                    let mut best_c = out_drafts[0];
                    let mut best_cos = base_cos + 0.12;
                    for ci in 0..n_cands {
                        let cand = t1_cands[ci];
                        if cand == out_drafts[0] {
                            continue;
                        }
                        let cs = self.cosine_with_vocab_tok(z0, cand);
                        if cs > best_cos {
                            best_cos = cs;
                            best_c = cand;
                        }
                    }
                    if best_c != out_drafts[0] {
                        out_drafts[0] = best_c;
                        soft_t1_overrode_0 = true;
                    }
                }

                // Dynamic marginal roofline gating:
                // - When cold (swaps < 15 or alpha_ema < 0.25) and no Tier-1 match, gate d_0 at s_0 >= 0.60
                //   so unadapted drafts never slow down Day-0 while shadow learning warms up.
                // - Once warm, min_k_eff = 1, and tail stops when cum_s * s_j < tail_thresh.
                // - Plus 10% +1 exploration probe so truncated tail slots never starve of BCE labels.
                let mut k_eff = 0usize;
                let mut cum_s = 1.0f32;
                let k_limit = if soft_t1_overrode_0 { 1 } else { k };
                let mut truncated = false;
                self.slots[sid].last_draft_ent_feat = ent_feat;
                self.slots[sid].last_draft_mgn_feat = mgn_feat;
                self.slots[sid].last_draft_vel_feat = vel_feat;
                for j in 0..k_limit {
                    let z_j = &z_effs[j * d_u..(j + 1) * d_u];
                    let (s_j, logit_p) = self.conf_head.score_with_telemetry(j, logps[j], z_j, ent_feat, mgn_feat, vel_feat);
                    self.slots[sid].last_draft_logit_p[j] = logit_p;
                    self.slots[sid].last_draft_z_eff[j * d_u..(j + 1) * d_u].copy_from_slice(z_j);
                    let is_t1 = j < t1_pass_len && t1_buf[j] >= 0;
                    if j == 0 && is_cold && !is_t1 && !soft_t1_overrode_0 && s_j < 0.60 {
                        // Shadow-learn K_eff = 0 (skip low-confidence cold draft)
                        self.slots[sid].last_draft_k = 0;
                        return 0;
                    }
                    if j >= 1 && !is_t1 && (cum_s * s_j < tail_thresh) {
                        truncated = true;
                        break;
                    }
                    cum_s *= s_j;
                    k_eff += 1;
                }
                if truncated && k_eff < k_limit {
                    self.conf_probe_counter = self.conf_probe_counter.wrapping_add(1);
                    if self.conf_probe_counter % 10 == 0 {
                        k_eff += 1;
                    }
                }
                if self.enable_episodic_cache {
                    let t_tag = self.slots[sid].tenant_tag;
                    for j in 0..k_eff {
                        if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                            if let Some(corr) = self.episodic_cache.lookup_for_tenant(t_tag, ctx3, out_drafts[j]) {
                                out_drafts[j] = corr;
                                k_eff = j + 1;
                                break;
                            }
                        }
                    }
                }
                self.slots[sid].last_drafts[..k_eff].copy_from_slice(&out_drafts[..k_eff]);
                self.slots[sid].last_draft_k = k_eff;
                return k_eff;
            }
        }

        // 2b. Level-Zero / Vulkan / Metal single-submit W8A32 GPU path (mirrors CUDA path)
        #[cfg(any(feature = "levelzero", feature = "vulkan", feature = "metal"))]
        {
            let mut ran_gpu = false;
            let mut logps = [0.0f32; K_HORIZONS];
            let mut z_effs = vec![0.0f32; K_HORIZONS * d_u];
            let t1_pass_len = if n_cands >= 2 { 0 } else { t1_len };
            let h_opt = if self.slots[sid].has_h && self.hidden_dim > 0 {
                Some(self.slots[sid].last_h.as_slice())
            } else {
                None
            };
            let (swaps, _, _, _) = self.trainer.stats();

            #[cfg(feature = "levelzero")]
            if sid < MAX_L0_SLOTS {
                if let Some(ref mut l) = self.l0 {
                    l.select_slot(sid);
                    l.sync_adapter_if_needed(&adapter, swaps);
                    let push_ctx = self.slots[sid].h_dirty_ctx && h_opt.is_some();
                    let mut u_ctx_out = [0.0f32; BRIDGE_BOTTLENECK];
                    l.propose_with_conf(
                        k,
                        h_opt,
                        push_ctx,
                        &t1_buf,
                        t1_pass_len,
                        out_drafts,
                        &mut logps,
                        &mut z_effs,
                        if self.hidden_dim > 0 { Some(&mut u_ctx_out) } else { None },
                    );
                    let (rb_bytes, rb_probs) = l.last_root_bytes();
                    let (rb1_bytes, rb1_probs) = if k >= 2 {
                        l.last_step1_root_bytes()
                    } else {
                        ([-1i32; 3], [0.0f32; 3])
                    };
                    // Assemble 896-d [z_eff[0] || b_hid] feature and run 0.06ms strictly-convex GPU HotVocabHead!
                    let hv_feat_dim = d_u + if self.hidden_dim > 0 { BRIDGE_BOTTLENECK } else { 0 };
                    let mut cur_feat = vec![0.0f32; hv_feat_dim];
                    cur_feat[..d_u].copy_from_slice(&z_effs[..d_u]);
                    if self.hidden_dim > 0 && h_opt.is_some() {
                        cur_feat[d_u..d_u + BRIDGE_BOTTLENECK].copy_from_slice(&u_ctx_out);
                    }
                    let mut hv_slots = [-1i32; 8];
                    let mut hv_probs = [0.0f32; 8];
                    let mut hv_got = 0usize;
                    if self.enable_hot_vocab
                        && (cur_ema_c >= BRIDGE_EMA_WARMUP || self.hidden_dim == 0)
                        && self.hv_table.len() >= 16
                    {
                        hv_got = l.hv_predict(
                            &cur_feat,
                            self.hv_table.len(),
                            &mut hv_slots,
                            &mut hv_probs,
                        );
                    }
                    if push_ctx {
                        self.slots[sid].push_ctx_u(&u_ctx_out);
                        self.slots[sid].h_dirty_ctx = false;
                    }
                    self.slots[sid].prev_hv_feat.copy_from_slice(&cur_feat);
                    self.slots[sid].has_prev_hv_feat = true;
                    self.slots[sid].last_root_bytes = rb_bytes;
                    self.slots[sid].last_root_probs = rb_probs;
                    self.slots[sid].last_step1_root_bytes = rb1_bytes;
                    self.slots[sid].last_step1_root_probs = rb1_probs;
                    let mut cnt = 0usize;
                    for idx in 0..hv_got.min(8) {
                        let sl = hv_slots[idx];
                        let pr = hv_probs[idx];
                        if sl >= 0 && (sl as usize) < self.hv_table.slot_to_tok.len() && pr.is_finite() {
                            let tok = self.hv_table.slot_to_tok[sl as usize];
                            if tok >= 0 && (tok as usize) < self.trie.vocab_size {
                                self.slots[sid].last_hv_top[cnt] = (tok, pr);
                                cnt += 1;
                            }
                        }
                    }
                    self.slots[sid].last_hv_count = cnt;
                    ran_gpu = true;
                }
            }
            #[cfg(feature = "vulkan")]
            if !ran_gpu && sid < MAX_VULKAN_SLOTS {
                if let Some(ref mut v) = self.vulkan {
                    v.select_slot(sid);
                    v.sync_adapter_if_needed(&adapter, swaps);
                    v.propose_with_conf(k, h_opt, &t1_buf, t1_pass_len, out_drafts, &mut logps, &mut z_effs);
                    ran_gpu = true;
                }
            }
            #[cfg(feature = "metal")]
            if !ran_gpu && sid == 0 {
                if let Some(ref mut m) = self.metal {
                    m.sync_adapter_if_needed(&adapter, swaps);
                    m.propose_with_conf(k, h_opt, &t1_buf, t1_pass_len, out_drafts, &mut logps, &mut z_effs);
                    ran_gpu = true;
                }
            }

                if ran_gpu {
                self.slots[sid].last_bg_tok0 = out_drafts[0];
                self.slots[sid].hv_overrode_d0 = false;
                let mut soft_t1_overrode_0 = false;
                if self.enable_soft_tier1 && n_cands >= 2 {
                    let z0 = &z_effs[..d_u];
                    let base_cos = self.cosine_with_vocab_tok(z0, out_drafts[0]);
                    let mut best_c = out_drafts[0];
                    let mut best_cos = base_cos + 0.12;
                    for ci in 0..n_cands {
                        let cand = t1_cands[ci];
                        if cand == out_drafts[0] {
                            continue;
                        }
                        let cs = self.cosine_with_vocab_tok(z0, cand);
                        if cs > best_cos {
                            best_cos = cs;
                            best_c = cand;
                        }
                    }
                    if best_c != out_drafts[0] {
                        out_drafts[0] = best_c;
                        soft_t1_overrode_0 = true;
                    }
                }
                // Optional confident HotVocabHead primary override when Tier-1 missed and HV head is warm
                if !soft_t1_overrode_0
                    && t1_pass_len == 0
                    && self.enable_hot_vocab
                    && self.hv_primary_override
                    && self.hv_table.steps >= 128
                    && self.slots[sid].last_hv_count > 0
                {
                    let (hv_tok0, hv_p0) = self.slots[sid].last_hv_top[0];
                    let bg_p0 = logps[0].clamp(-20.0, 0.0).exp();
                    let hv_min = std::env::var("UNISPEC_HV_PRIMARY_MIN")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
                        .unwrap_or(0.45);
                    let hv_mgn = std::env::var("UNISPEC_HV_PRIMARY_MARGIN")
                        .ok()
                        .and_then(|v| v.parse::<f32>().ok())
                        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
                        .unwrap_or(0.15);
                    if hv_tok0 >= 0 && hv_tok0 != out_drafts[0] && hv_p0 >= hv_min && hv_p0 > bg_p0 + hv_mgn {
                        out_drafts[0] = hv_tok0;
                        soft_t1_overrode_0 = true;
                        self.slots[sid].hv_overrode_d0 = true;
                    }
                }
                let mut k_eff = 0usize;
                let mut cum_s = 1.0f32;
                let k_limit = if soft_t1_overrode_0 { 1 } else { k };
                let mut truncated = false;
                self.slots[sid].last_draft_ent_feat = ent_feat;
                self.slots[sid].last_draft_mgn_feat = mgn_feat;
                self.slots[sid].last_draft_vel_feat = vel_feat;
                for j in 0..k_limit {
                    let z_j = &z_effs[j * d_u..(j + 1) * d_u];
                    let (s_j, logit_p) = self.conf_head.score_with_telemetry(j, logps[j], z_j, ent_feat, mgn_feat, vel_feat);
                    self.slots[sid].last_draft_logit_p[j] = logit_p;
                    self.slots[sid].last_draft_z_eff[j * d_u..(j + 1) * d_u].copy_from_slice(z_j);
                    let is_t1 = j < t1_pass_len && t1_buf[j] >= 0;
                    if j == 0 && is_cold && !is_t1 && !soft_t1_overrode_0 && s_j < 0.60 {
                        self.slots[sid].last_draft_k = 0;
                        return 0;
                    }
                    if j >= 1 && !is_t1 && (cum_s * s_j < tail_thresh) {
                        truncated = true;
                        break;
                    }
                    cum_s *= s_j;
                    k_eff += 1;
                }
                if truncated && k_eff < k_limit {
                    self.conf_probe_counter = self.conf_probe_counter.wrapping_add(1);
                    if self.conf_probe_counter % 10 == 0 {
                        k_eff += 1;
                    }
                }
                if self.enable_episodic_cache {
                    let t_tag = self.slots[sid].tenant_tag;
                    for j in 0..k_eff {
                        if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                            if let Some(corr) = self.episodic_cache.lookup_for_tenant(t_tag, ctx3, out_drafts[j]) {
                                out_drafts[j] = corr;
                                k_eff = j + 1;
                                break;
                            }
                        }
                    }
                }
                self.slots[sid].last_drafts[..k_eff].copy_from_slice(&out_drafts[..k_eff]);
                self.slots[sid].last_draft_k = k_eff;
                self.slots[sid].last_draft_from_tier1 = false;
                return k_eff;
            }
        }

        // 2c. CPU fallback path
        let slot = &self.slots[sid];
        let mut deltas = vec![0.0f32; K_HORIZONS * d_u];
        let has_deltas = if slot.has_h && self.hidden_dim > 0 {
            adapter.bridge_forward(&slot.last_h, &mut deltas)
        } else {
            false
        };

        let mut state = slot.committed_state.clone();
        let mut z = slot.committed_z.clone();
        let mut z_step = [0.0f32; MAX_D_U];
        let mut z_eff = [0.0f32; MAX_D_U];
        let mut x = [0.0f32; MAX_D_U];
        let mut z_next = [0.0f32; MAX_D_U];
        let mut cpu_z_effs = vec![0.0f32; k * d_u];

        for step in 0..k {
            let tok = if step < t1_len && t1_buf[step] >= 0 {
                t1_buf[step]
            } else {
                z_step[..d_u].copy_from_slice(&z[..d_u]);
                if has_deltas {
                    let h_idx = step.min(K_HORIZONS - 1);
                    let d_off = h_idx * d_u;
                    for j in 0..d_u {
                        z_step[j] += deltas[d_off + j];
                    }
                }
                if slot.ctx_len > 0 && !slot.ctx_ring.is_empty() {
                    let mut ctx_d = [0.0f32; MAX_D_U];
                    if adapter.ctx_bridge_forward(&z_step[..d_u], &slot.ctx_ring, slot.ctx_len, &mut ctx_d[..d_u]) {
                        for j in 0..d_u {
                            z_step[j] += ctx_d[j];
                        }
                    }
                }
                vecmat_add_eye(&z_step[..d_u], &adapter.w_res, d_u, &mut z_eff[..d_u]);
                cpu_z_effs[step * d_u..(step + 1) * d_u].copy_from_slice(&z_eff[..d_u]);
                self.core.decode_trie_greedy(&z_eff[..d_u], &self.trie, &adapter)
            };
            out_drafts[step] = tok;
            if step + 1 < k {
                self.lookup_embed(tok, &mut x[..d_u]);
                let mut xb_tmp = [0.0f32; MAX_D_U];
                let mut ma_tmp = vec![0.0f32; self.core.dims.mlp_inter];
                self.core.backbone_step_with_gear2(&x[..d_u], &mut state, &adapter, &mut z_next[..d_u], &mut xb_tmp[..d_u], &mut ma_tmp);
                z.copy_from_slice(&z_next[..d_u]);
            }
        }
        self.slots[sid].last_draft_z_eff[..k * d_u].copy_from_slice(&cpu_z_effs);
        let mut k_eff = k;
        if self.enable_episodic_cache {
            let t_tag = self.slots[sid].tenant_tag;
            for j in 0..k_eff {
                if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                    if let Some(corr) = self.episodic_cache.lookup_for_tenant(t_tag, ctx3, out_drafts[j]) {
                        out_drafts[j] = corr;
                        k_eff = j + 1;
                        break;
                    }
                }
            }
        }
        self.slots[sid].last_drafts[..k_eff].copy_from_slice(&out_drafts[..k_eff]);
        self.slots[sid].last_draft_k = k_eff;
        self.slots[sid].last_draft_from_tier1 = false;
        k_eff
    }

    /// Expand an already-proposed neural chain in `slots[sid]` into a full 16-node (`root + 15 draft nodes`)
    /// GPU B-parallel multi-branch draft tree combining Byte-GRU primary + Direct HotVocabHead top-K roots,
    /// rolling out all branches in parallel on B70 GPU (~1.0 ms) + O(1) 64K Tier-1 continuation!
    pub fn expand_best_first_tree(&mut self, slot_id: i32, budget: usize) -> BestFirstTreeDraft {
        let mut tree = BestFirstTreeDraft::default();
        let cap_drafts = budget.min(15);
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() || cap_drafts == 0 {
            return tree;
        }
        let sid = slot_id as usize;
        let k_prim = self.slots[sid].last_draft_k.min(K_HORIZONS).min(cap_drafts);
        if k_prim == 0 {
            return tree;
        }
        for i in 0..k_prim {
            let row = i + 1;
            let par = i;
            tree.tokens[row] = self.slots[sid].last_drafts[i];
            tree.parents[row] = par as i32;
            tree.depths[row] = (i + 1) as i32;
            tree.masks[row] = tree.masks[par] | (1u32 << row);
        }
        tree.n_nodes = 1 + k_prim;
        tree.k_primary = k_prim;
        tree.is_chain = true;

        if self.slots[sid].last_draft_from_tier1 || tree.n_nodes >= 1 + cap_drafts {
            return tree;
        }

        // Optional high-confidence skip: skip ONLY if BOTH depth-0 AND depth-1 are confident!
        let conf_skip = std::env::var("UNISPEC_TREE_CONF_SKIP")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
            .unwrap_or(0.90);
        let default_kc = if cap_drafts <= 7 { 0usize } else { 2usize };
        let k_cont_cfg = std::env::var("UNISPEC_TREE_CONT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.min(4))
            .unwrap_or(default_kc);
        let default_max_roots = if cap_drafts <= 7 {
            if k_cont_cfg == 0 { 5usize } else { 3usize }
        } else {
            if k_cont_cfg == 0 { 8usize } else { 5usize }
        };
        let max_roots = std::env::var("UNISPEC_TREE_MAX_ROOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(2, 8))
            .unwrap_or(default_max_roots);
        let prim_tok0 = self.slots[sid].last_drafts[0];
        let prim_tok1 = if k_prim >= 2 { self.slots[sid].last_drafts[1] } else { -1 };
        let rb_p0 = self.slots[sid].last_root_probs[0];
        let rb1_p0 = self.slots[sid].last_step1_root_probs[0];
        let hv_disagrees = self.enable_hot_vocab
            && self.hv_table.steps >= 32
            && self.slots[sid].last_hv_count > 0
            && self.slots[sid].last_hv_top[0].0 != prim_tok0
            && self.slots[sid].last_hv_top[0].1 >= 0.20;
        let d0_confident = rb_p0 >= conf_skip && !hv_disagrees && !self.slots[sid].hv_overrode_d0;
        let d1_uncertain = k_prim >= 2 && rb1_p0 > 0.0 && rb1_p0 < conf_skip;
        if d0_confident && !d1_uncertain {
            return tree;
        }
        let mut roots: Vec<i32> = Vec::with_capacity(max_roots);
        roots.push(prim_tok0);
        let bg_tok0 = self.slots[sid].last_bg_tok0;
        if bg_tok0 >= 0 && bg_tok0 != prim_tok0 && roots.len() < max_roots {
            roots.push(bg_tok0);
        }
        let mut d1_alts: Vec<i32> = Vec::with_capacity(4);

        // Source A: GPU Byte-GRU step-0 (#2/#3) AND step-1 (#2/#3) forced-root-byte decode in ONE 0.12ms call!
        #[cfg(feature = "levelzero")]
        if sid < MAX_L0_SLOTS && self.l0.is_some() {
            let alt_ratio_min = std::env::var("UNISPEC_TREE_ALT_RATIO")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
                .unwrap_or(0.08);
            let d_u = self.core.dims.d_u;
            let mut walk_zs: Vec<f32> = Vec::with_capacity(4 * d_u);
            let mut walk_bs = [0i32; 4];
            let mut walk_is_d1 = [false; 4];
            let mut n_walk = 0usize;

            if !d0_confident {
                let rb = self.slots[sid].last_root_bytes;
                let rp = self.slots[sid].last_root_probs;
                let p0 = rp[0].max(1e-6);
                for j in 1..3 {
                    if rb[j] >= 0 && rb[j] <= 257 && (rp[j] / p0) >= alt_ratio_min && n_walk < 2 && n_walk + 1 < max_roots {
                        walk_zs.extend_from_slice(&self.slots[sid].last_draft_z_eff[..d_u]);
                        walk_bs[n_walk] = rb[j];
                        walk_is_d1[n_walk] = false;
                        n_walk += 1;
                    }
                }
            }
            if d1_uncertain && self.slots[sid].last_draft_z_eff.len() >= 2 * d_u {
                let rb1 = self.slots[sid].last_step1_root_bytes;
                let rp1 = self.slots[sid].last_step1_root_probs;
                let p1 = rp1[0].max(1e-6);
                let max_d1 = if d0_confident || cap_drafts > 7 { 2usize } else { 1usize };
                let mut d1_added = 0usize;
                for j in 1..3 {
                    if rb1[j] >= 0 && rb1[j] <= 257 && (rp1[j] / p1) >= alt_ratio_min && d1_added < max_d1 && n_walk < 4 {
                        walk_zs.extend_from_slice(&self.slots[sid].last_draft_z_eff[d_u..2 * d_u]);
                        walk_bs[n_walk] = rb1[j];
                        walk_is_d1[n_walk] = true;
                        n_walk += 1;
                        d1_added += 1;
                    }
                }
            }
            if n_walk > 0 {
                let mut alt_toks = [-1i32; 4];
                let mut alt_lps = [-10.0f32; 4];
                if let Some(ref mut l) = self.l0 {
                    l.walk_forced_root_bytes_multi(&walk_zs, &walk_bs[..n_walk], &mut alt_toks[..n_walk], &mut alt_lps[..n_walk]);
                }
                for j in 0..n_walk {
                    let tok = alt_toks[j];
                    if tok < 0 {
                        continue;
                    }
                    if walk_is_d1[j] {
                        if tok != prim_tok1 && !d1_alts.contains(&tok) {
                            d1_alts.push(tok);
                        }
                    } else if !roots.contains(&tok) && roots.len() < max_roots {
                        roots.push(tok);
                    }
                }
            }
        }

        // Source B: Strictly-convex GPU HotVocabHead top-K direct token candidates (depth-0)
        if !d0_confident && self.enable_hot_vocab && self.hv_table.steps >= 32 {
            let hv_prob_min = std::env::var("UNISPEC_TREE_HV_PROB")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
                .unwrap_or(0.04);
            let hv_cnt = self.slots[sid].last_hv_count.min(8);
            for i in 0..hv_cnt {
                if roots.len() >= max_roots {
                    break;
                }
                let (tok, prob) = self.slots[sid].last_hv_top[i];
                if tok >= 0 && prob >= hv_prob_min && !roots.contains(&tok) {
                    roots.push(tok);
                }
            }
        }
        // Source B2: Depth-1 GPU HotVocabHead top-K direct token candidates (0.05 ms on B70!)
        #[cfg(feature = "levelzero")]
        if k_prim >= 2
            && sid < MAX_L0_SLOTS
            && self.enable_hot_vocab
            && self.hv_table.steps >= 64
            && self.hv_table.len() >= 16
            && self.slots[sid].has_prev_hv_feat
            && self.slots[sid].last_draft_z_eff.len() >= 2 * self.core.dims.d_u
        {
            let d_u = self.core.dims.d_u;
            let hv_prob_min = std::env::var("UNISPEC_TREE_HV_PROB")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
                .unwrap_or(0.04);
            let mut feat1 = self.slots[sid].prev_hv_feat.clone();
            feat1[..d_u].copy_from_slice(&self.slots[sid].last_draft_z_eff[d_u..2 * d_u]);
            let mut hv1_slots = [-1i32; 8];
            let mut hv1_probs = [0.0f32; 8];
            let active_n = self.hv_table.len();
            let got1 = if let Some(ref mut l) = self.l0 {
                l.hv_predict(&feat1, active_n, &mut hv1_slots, &mut hv1_probs)
            } else {
                0
            };
            let max_d1_total = if cap_drafts <= 7 { 3usize } else { 5usize };
            for i in 0..got1.min(8) {
                if d1_alts.len() >= max_d1_total {
                    break;
                }
                let sl = hv1_slots[i];
                let pr = hv1_probs[i];
                if sl >= 0 && (sl as usize) < self.hv_table.slot_to_tok.len() && pr >= hv_prob_min {
                    let tok = self.hv_table.slot_to_tok[sl as usize];
                    if tok >= 0 && tok != prim_tok1 && !d1_alts.contains(&tok) {
                        d1_alts.push(tok);
                    }
                }
            }
        }
        // Also seed up to 1 Tier-1 competing candidate if we still have room for more roots (<1 us)
        if !d0_confident && roots.len() < max_roots && self.enable_tier1 {
            let mut t1_cands = [-1i32; 4];
            let nc = self.slots[sid].propose_tier1_candidates(&mut t1_cands);
            for ci in 0..nc {
                if roots.len() >= max_roots {
                    break;
                }
                let tok = t1_cands[ci];
                if tok >= 0 && !roots.contains(&tok) {
                    roots.push(tok);
                }
            }
        }

        // GPU B-parallel multi-branch rollout on Level-Zero (1-XMX-tile M<=8 when budget<=7, or full M<=16!)
        #[cfg(feature = "levelzero")]
        if sid < MAX_L0_SLOTS && self.l0.is_some() {
            if roots.len() < 2 && d1_alts.is_empty() {
                return tree;
            }
            // Fast depth-1-only micro-tree when d0 is confident: attach d1_alts off parent=1 + 0 tree_rollout cost!
            if roots.len() < 2 {
                for &d1_tok in &d1_alts {
                    if tree.n_nodes >= 1 + cap_drafts {
                        break;
                    }
                    let row = tree.n_nodes;
                    tree.tokens[row] = d1_tok;
                    tree.parents[row] = 1;
                    tree.depths[row] = 2;
                    tree.masks[row] = tree.masks[1] | (1u32 << row);
                    tree.n_nodes += 1;
                    tree.is_chain = false;
                }
                return tree;
            }

            // Fast zero-rollout wide micro-tree (`UNISPEC_TREE_CONT=0`), with selective GPU continuation
            // rollout ONLY on the ~20% of steps where HotVocabHead overrode d0 (so hv_tok0 gets full d1->d2
            // primary continuations instead of clamping k=1, while all other steps pay 0.00ms tree_rollout!).
            if k_cont_cfg == 0 {
                let hv_roll = std::env::var("UNISPEC_HV_ROLLOUT").map(|v| v == "1").unwrap_or(false);
                if hv_roll && self.slots[sid].hv_overrode_d0 && tree.k_primary == 1 && tree.n_nodes + 2 <= 1 + cap_drafts {
                    let h_opt = if self.slots[sid].has_h && self.hidden_dim > 0 {
                        Some(self.slots[sid].last_h.as_slice())
                    } else {
                        None
                    };
                    let roll_roots: Vec<i32> = roots.iter().copied().take(2).collect();
                    let rb_n = roll_roots.len();
                    let mut rt_toks = vec![-1i32; rb_n * 2];
                    let mut rt_lps = vec![-10.0f32; rb_n * 2];
                    if let Some(ref mut l) = self.l0 {
                        l.tree_rollout(sid, &roll_roots, 2, h_opt, &mut rt_toks, &mut rt_lps);
                    }
                    // Extend hv_tok0 primary chain to 3 tokens (rows 1->2->3, contiguous!)
                    for s in 0..2 {
                        let nt = rt_toks[s];
                        if nt < 0 || tree.n_nodes >= 1 + cap_drafts {
                            break;
                        }
                        let row = tree.n_nodes;
                        let par = row - 1;
                        tree.tokens[row] = nt;
                        tree.parents[row] = par as i32;
                        tree.depths[row] = tree.depths[par] + 1;
                        tree.masks[row] = tree.masks[par] | (1u32 << row);
                        tree.n_nodes += 1;
                        tree.k_primary += 1;
                    }
                    // Attach alt1 (bg_tok0) + its rolled-out continuation
                    if rb_n >= 2 && roots[1] >= 0 && tree.n_nodes < 1 + cap_drafts {
                        let arow = tree.n_nodes;
                        tree.tokens[arow] = roots[1];
                        tree.parents[arow] = 0;
                        tree.depths[arow] = 1;
                        tree.masks[arow] = tree.masks[0] | (1u32 << arow);
                        tree.n_nodes += 1;
                        tree.is_chain = false;
                        if rt_toks[2] >= 0 && tree.n_nodes < 1 + cap_drafts {
                            let crow = tree.n_nodes;
                            tree.tokens[crow] = rt_toks[2];
                            tree.parents[crow] = arow as i32;
                            tree.depths[crow] = 2;
                            tree.masks[crow] = tree.masks[arow] | (1u32 << crow);
                            tree.n_nodes += 1;
                        }
                    }
                }
                // Free O(1) 64K Tier-1 extension on primary chain first (keeps rows 1..=k_primary contiguous!)
                if self.enable_tier1 && tree.n_nodes < 1 + cap_drafts {
                    let prim_seq: Vec<i32> = (1..=tree.k_primary).map(|r| tree.tokens[r]).collect();
                    let room = 2usize.min((1 + cap_drafts).saturating_sub(tree.n_nodes));
                    let (more, mlen) = self.slots[sid].lookup_continuation_indexed(&prim_seq, LOOKUP_MIN_MATCH, room);
                    if mlen >= LOOKUP_MIN_MATCH {
                        for &tok in &more {
                            if tree.n_nodes >= 1 + cap_drafts {
                                break;
                            }
                            let row = tree.n_nodes;
                            let par = row - 1;
                            tree.tokens[row] = tok;
                            tree.parents[row] = par as i32;
                            tree.depths[row] = tree.depths[par] + 1;
                            tree.masks[row] = tree.masks[par] | (1u32 << row);
                            tree.n_nodes += 1;
                            tree.k_primary += 1;
                        }
                    }
                }
                let d1_cap = if cap_drafts <= 7 { 2usize } else { 4usize };
                let d1_res = d1_alts.len().min(d1_cap);
                let cap_d0 = (1 + cap_drafts).saturating_sub(d1_res);
                // Attach depth-1 forks off node 1 (parent=1, depth=2)
                for &d1_tok in d1_alts.iter().take(d1_res) {
                    if tree.n_nodes >= 1 + cap_drafts {
                        break;
                    }
                    let row = tree.n_nodes;
                    tree.tokens[row] = d1_tok;
                    tree.parents[row] = 1;
                    tree.depths[row] = 2;
                    tree.masks[row] = tree.masks[1] | (1u32 << row);
                    tree.n_nodes += 1;
                    tree.is_chain = false;
                }
                // Attach all depth-0 alt roots (+ O(1) 64K Tier-1 continuations when matched!)
                for &alt_root in roots.iter().skip(1) {
                    if tree.n_nodes >= 1 + cap_drafts {
                        break;
                    }
                    if alt_root < 0 {
                        continue;
                    }
                    if (1..tree.n_nodes).any(|r| tree.parents[r] == 0 && tree.tokens[r] == alt_root) {
                        continue;
                    }
                    let root_row = tree.n_nodes;
                    tree.tokens[root_row] = alt_root;
                    tree.parents[root_row] = 0;
                    tree.depths[root_row] = 1;
                    tree.masks[root_row] = tree.masks[0] | (1u32 << root_row);
                    tree.n_nodes += 1;
                    tree.is_chain = false;
                    if self.enable_tier1 && tree.n_nodes < cap_d0 {
                        let (more, mlen) = self.slots[sid].lookup_continuation_indexed(&[alt_root], LOOKUP_MIN_MATCH, 2);
                        if mlen >= LOOKUP_MIN_MATCH {
                            let mut prev_r = root_row;
                            for &tok in &more {
                                if tree.n_nodes >= 1 + cap_drafts {
                                    break;
                                }
                                let row = tree.n_nodes;
                                tree.tokens[row] = tok;
                                tree.parents[row] = prev_r as i32;
                                tree.depths[row] = tree.depths[prev_r] + 1;
                                tree.masks[row] = tree.masks[prev_r] | (1u32 << row);
                                tree.n_nodes += 1;
                                prev_r = row;
                            }
                        }
                    }
                }
                return tree;
            }

            let n_branches = roots.len().min(max_roots);
            let k_cont = k_cont_cfg.clamp(1, 4);
            let mut roll_toks = vec![-1i32; n_branches * k_cont];
            let mut roll_lps = vec![-10.0f32; n_branches * k_cont];
            let h_opt = if self.slots[sid].has_h && self.hidden_dim > 0 {
                Some(self.slots[sid].last_h.as_slice())
            } else {
                None
            };
            if let Some(ref mut l) = self.l0 {
                l.tree_rollout(sid, &roots[..n_branches], k_cont, h_opt, &mut roll_toks, &mut roll_lps);
            }

            // Reserve slots for depth-1 forks off node 1 (1 slot for M<=8, up to 2 for M<=16)
            let d1_reserve = d1_alts.len().min(if cap_drafts <= 7 { 1 } else { 2 });
            let cap_before_d1 = (1 + cap_drafts).saturating_sub(d1_reserve);

            // 1. Extend primary branch (rows 1..=k_primary, contiguous for ZERO KV compaction when primary wins!)
            let prim_target_len = (if cap_drafts <= 7 { 3 } else if n_branches >= 4 { 4 } else { 5 }).min(cap_drafts);
            while tree.k_primary < prim_target_len && tree.n_nodes < cap_before_d1 {
                let step_idx = tree.k_primary - 1;
                if step_idx >= k_cont {
                    break;
                }
                let next_tok = roll_toks[step_idx];
                if next_tok < 0 {
                    break;
                }
                let row = tree.n_nodes;
                let par = row - 1;
                tree.tokens[row] = next_tok;
                tree.parents[row] = par as i32;
                tree.depths[row] = tree.depths[par] + 1;
                tree.masks[row] = tree.masks[par] | (1u32 << row);
                tree.n_nodes += 1;
                tree.k_primary += 1;
            }
            // Optional O(1) 64K Tier-1 continuation on primary chain if it landed on a verbatim suffix
            if self.enable_tier1 && tree.n_nodes < cap_before_d1 && tree.k_primary < prim_target_len + 2 {
                let prim_seq: Vec<i32> = (1..=tree.k_primary).map(|r| tree.tokens[r]).collect();
                let room = (prim_target_len + 2 - tree.k_primary).min(cap_before_d1 - tree.n_nodes);
                let (more, mlen) = self.slots[sid].lookup_continuation_indexed(&prim_seq, LOOKUP_MIN_MATCH, room);
                if mlen >= LOOKUP_MIN_MATCH {
                    for &tok in &more {
                        if tree.n_nodes >= cap_before_d1 {
                            break;
                        }
                        let row = tree.n_nodes;
                        let par = row - 1;
                        tree.tokens[row] = tok;
                        tree.parents[row] = par as i32;
                        tree.depths[row] = tree.depths[par] + 1;
                        tree.masks[row] = tree.masks[par] | (1u32 << row);
                        tree.n_nodes += 1;
                        tree.k_primary += 1;
                    }
                }
            }

            // 2. Attach depth-1 forks off node 1 (parent=1, depth=2) -> wins whenever d0 hits and d1 misses!
            for &d1_tok in d1_alts.iter().take(d1_reserve) {
                if tree.n_nodes >= 1 + cap_drafts {
                    break;
                }
                let row = tree.n_nodes;
                tree.tokens[row] = d1_tok;
                tree.parents[row] = 1;
                tree.depths[row] = 2;
                tree.masks[row] = tree.masks[1] | (1u32 << row);
                tree.n_nodes += 1;
                tree.is_chain = false;
            }

            // 3. Add rolled-out depth-0 alt branches 1..n_branches into all remaining slots up to 1 + cap_drafts!
            let n_alts = n_branches - 1;
            for ai in 0..n_alts {
                let b = ai + 1;
                let rem_slots = (1 + cap_drafts).saturating_sub(tree.n_nodes);
                if rem_slots == 0 {
                    break;
                }
                let rem_alts = n_alts - ai;
                let branch_budget = ((rem_slots + rem_alts - 1) / rem_alts).min(1 + k_cont);
                let alt_root = roots[b];
                if alt_root < 0 {
                    continue;
                }
                let dup_root = (1..tree.n_nodes).any(|r| tree.parents[r] == 0 && tree.tokens[r] == alt_root);
                if dup_root {
                    continue;
                }
                let root_row = tree.n_nodes;
                tree.tokens[root_row] = alt_root;
                tree.parents[root_row] = 0;
                tree.depths[root_row] = 1;
                tree.masks[root_row] = tree.masks[0] | (1u32 << root_row);
                tree.n_nodes += 1;
                tree.is_chain = false;

                let mut prev_row = root_row;
                let mut branch_toks = Vec::with_capacity(branch_budget);
                branch_toks.push(alt_root);
                for s in 0..(branch_budget - 1).min(k_cont) {
                    if tree.n_nodes >= 1 + cap_drafts {
                        break;
                    }
                    let ctok = roll_toks[b * k_cont + s];
                    if ctok < 0 {
                        break;
                    }
                    let row = tree.n_nodes;
                    tree.tokens[row] = ctok;
                    tree.parents[row] = prev_row as i32;
                    tree.depths[row] = tree.depths[prev_row] + 1;
                    tree.masks[row] = tree.masks[prev_row] | (1u32 << row);
                    tree.n_nodes += 1;
                    prev_row = row;
                    branch_toks.push(ctok);
                }
                // Free O(1) 64K Tier-1 continuation on alt branch if budget remains on final alt
                if ai + 1 == n_alts && self.enable_tier1 && tree.n_nodes < 1 + cap_drafts {
                    let extra_room = (1 + cap_drafts) - tree.n_nodes;
                    let (more, mlen) = self.slots[sid].lookup_continuation_indexed(&branch_toks, LOOKUP_MIN_MATCH, extra_room);
                    if mlen >= LOOKUP_MIN_MATCH {
                        for &tok in &more {
                            if tree.n_nodes >= 1 + cap_drafts {
                                break;
                            }
                            let row = tree.n_nodes;
                            tree.tokens[row] = tok;
                            tree.parents[row] = prev_row as i32;
                            tree.depths[row] = tree.depths[prev_row] + 1;
                            tree.masks[row] = tree.masks[prev_row] | (1u32 << row);
                            tree.n_nodes += 1;
                            prev_row = row;
                        }
                    }
                }
            }
            return tree;
        }

        // Fast CPU fallback (depth=0 only, max 1 alt, skipped when z0 is zero) for cold-start / non-L0
        let d_u = self.core.dims.d_u;
        let z_slice = &self.slots[sid].last_draft_z_eff[..d_u];
        if z_slice.iter().all(|&v| v == 0.0) {
            return tree;
        }
        let adapter = self.trainer.snapshot_live();
        let cands = self.core.decode_trie_topk_candidates(z_slice, &self.trie, &adapter, 2);
        if cands.len() >= 2 {
            let best_lp = cands[0].1;
            for &(cand_tok, cand_lp) in &cands {
                if tree.n_nodes >= 1 + cap_drafts {
                    break;
                }
                if cand_tok < 0 || cand_tok == prim_tok0 {
                    continue;
                }
                let ratio = (cand_lp - best_lp).clamp(-20.0, 0.0).exp();
                if ratio < 0.25 {
                    continue;
                }
                let dup = (1..tree.n_nodes).any(|r| tree.parents[r] == 0 && tree.tokens[r] == cand_tok);
                if dup {
                    continue;
                }
                let row = tree.n_nodes;
                tree.tokens[row] = cand_tok;
                tree.parents[row] = 0;
                tree.depths[row] = 1;
                tree.masks[row] = tree.masks[0] | (1u32 << row);
                tree.n_nodes += 1;
                tree.is_chain = false;
                break;
            }
        }
        tree
    }

    /// Multi-branch best-first draft tree (`budget` <= 15 draft nodes, total nodes <= 16 including root 0).
    pub fn propose_best_first_tree(&mut self, slot_id: i32, budget: usize) -> BestFirstTreeDraft {
        let cap_drafts = budget.min(15);
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() || cap_drafts == 0 {
            return BestFirstTreeDraft::default();
        }
        let k_chain_req = cap_drafts.min(K_HORIZONS);
        let mut chain = [-1i32; K_HORIZONS];
        let k_prim = self.propose(slot_id, k_chain_req, &mut chain).min(cap_drafts);
        if k_prim == 0 {
            return BestFirstTreeDraft::default();
        }
        self.expand_best_first_tree(slot_id, cap_drafts)
    }

    /// Entropy-Triggered 1-Fork Micro-Tree proposal:
    /// Runs standard `propose()` for the primary chain, and when `k_eff >= 2` checks top-2 step-0 beam ratio.
    /// ONLY when `p(alt) / p(primary) > 0.50` splits the exact same K budget into `[k_eff - 1]` primary + `alt_tok0`.
    pub fn propose_tree(&mut self, slot_id: i32, k_max: usize) -> TreeDraft {
        let mut td = TreeDraft::default();
        let k = k_max.min(K_HORIZONS);
        let mut buf = [-1i32; K_HORIZONS];
        let k_eff = self.propose(slot_id, k, &mut buf);
        if k_eff == 0 {
            return td;
        }
        for i in 0..k_eff {
            td.primary_ids[i] = buf[i];
        }
        td.k_primary = k_eff;
        if k_eff >= 2 && slot_id >= 0 && (slot_id as usize) < self.slots.len() {
            let sid = slot_id as usize;
            let d_u = self.core.dims.d_u;
            let adapter = self.trainer.snapshot_live();
            let z0 = &self.slots[sid].last_draft_z_eff[..d_u];
            let (tok1, tok2, ratio) = self.core.decode_trie_top2(z0, &self.trie, &adapter);
            td.alt_ratio = ratio;
            if tok2 >= 0 && tok2 != buf[0] && ratio > 0.50 && (tok1 == buf[0] || ratio > 0.65) {
                td.alt_tok0 = tok2;
                td.has_fork = true;
                td.k_primary = k_eff - 1;
            }
        }
        td
    }

    /// True B-parallel batched proposal across concurrent slots (single GPU launch on Level-Zero).
    pub fn propose_batch(
        &mut self,
        slot_ids: &[i32],
        k_max: usize,
        out_drafts: &mut [i32],
        out_k_eff: &mut [usize],
    ) {
        let batch_size = slot_ids.len().min(out_k_eff.len());
        let k = k_max.min(K_HORIZONS);
        if batch_size == 0 || k == 0 || out_drafts.len() < batch_size * k_max {
            for ke in out_k_eff.iter_mut().take(batch_size) {
                *ke = 0;
            }
            return;
        }

        #[cfg(feature = "levelzero")]
        if batch_size >= 2 && self.l0.is_some() {
            let d_u = self.core.dims.d_u;
            let adapter = self.trainer.snapshot_live();
            let (cur_swaps, _, cur_ema_c, _) = self.trainer.stats();
            let is_cold = self.enable_shadow_cold
                && !self.has_warm_adapter
                && (cur_ema_c < BRIDGE_EMA_WARMUP || cur_swaps < 15);
            let live_tok_per_ms = (self.tok_per_round_ema / self.round_ms_ema.max(0.5)).clamp(0.01, 1.0);
            let base_tail_thresh = (live_tok_per_ms * 0.85).clamp(0.15, 0.28);

            let mut gpu_b_idx: Vec<usize> = Vec::with_capacity(batch_size);
            let mut gpu_sids: Vec<i32> = Vec::with_capacity(batch_size);
            let mut gpu_h_ptrs: Vec<*const f32> = Vec::with_capacity(batch_size);
            let mut gpu_push_ctx: Vec<i32> = Vec::with_capacity(batch_size);
            let mut gpu_t1_bufs: Vec<i32> = Vec::with_capacity(batch_size * K_HORIZONS);
            let mut gpu_t1_lens: Vec<i32> = Vec::with_capacity(batch_size);

            for b in 0..batch_size {
                let slot_id = slot_ids[b];
                out_k_eff[b] = 0;
                if slot_id < 0 || (slot_id as usize) >= self.slots.len() || (slot_id as usize) >= MAX_L0_SLOTS {
                    continue;
                }
                let sid = slot_id as usize;
                let k_t1 = k_max.min(15);
                let mut t1_full = [-1i32; 15];
                let mut t1_len = if self.enable_tier1 {
                    self.slots[sid].propose_tier1(k_t1, &mut t1_full)
                } else {
                    0
                };
                let b_ws_slice: &[i32] = if let Some(ref tid) = self.slots[sid].tenant_id {
                    self.tenant_workspace_tokens.get(tid).map(|v| v.as_slice()).unwrap_or(&[])
                } else if self.mixed_tenant_isolated {
                    &[]
                } else {
                    &self.workspace_tokens
                };
                if self.enable_tier1 && t1_len == 0 && !b_ws_slice.is_empty() {
                    t1_len = Self::propose_workspace_tier1(&self.slots[sid].hist, b_ws_slice, k_t1, &mut t1_full);
                }
                if t1_len >= k {
                    let take = t1_len.min(k_t1);
                    let dst = &mut out_drafts[b * k_max..b * k_max + take];
                    dst.copy_from_slice(&t1_full[..take]);
                    let mut k_eff = take;
                    if self.enable_episodic_cache {
                        let t_tag = self.slots[sid].tenant_tag;
                        for j in 0..k_eff {
                            if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &dst[..j]) {
                                if let Some(corr) = self.episodic_cache.lookup_for_tenant(t_tag, ctx3, dst[j]) {
                                    dst[j] = corr;
                                    k_eff = j + 1;
                                    break;
                                }
                            }
                        }
                    }
                    let rec_k = k_eff.min(K_HORIZONS);
                    self.slots[sid].last_drafts[..rec_k].copy_from_slice(&dst[..rec_k]);
                    self.slots[sid].last_draft_k = rec_k;
                    out_k_eff[b] = k_eff;
                    continue;
                }
                let mut t1_buf = [-1i32; K_HORIZONS];
                let t1_copy = t1_len.min(K_HORIZONS);
                t1_buf[..t1_copy].copy_from_slice(&t1_full[..t1_copy]);
                let t1_len = t1_copy;
                if is_cold && t1_len == 0 && cur_ema_c < BRIDGE_EMA_WARMUP && self.slots[sid].hist.len() < 256 {
                    self.slots[sid].last_draft_k = 0;
                    out_k_eff[b] = 0;
                    continue;
                }
                self.flush_pending_neural(sid);
                gpu_b_idx.push(b);
                gpu_sids.push(slot_id);
                let h_ptr = if self.slots[sid].has_h && self.hidden_dim > 0 {
                    self.slots[sid].last_h.as_ptr()
                } else {
                    std::ptr::null()
                };
                gpu_h_ptrs.push(h_ptr);
                gpu_push_ctx.push(if !h_ptr.is_null() && self.slots[sid].h_dirty_ctx { 1 } else { 0 });
                gpu_t1_bufs.extend_from_slice(&t1_buf);
                gpu_t1_lens.push(t1_len as i32);
            }

            let nb = gpu_b_idx.len();
            if nb > 0 {
                let mut raw_drafts = vec![0i32; nb * k];
                let mut raw_logps = vec![0.0f32; nb * k];
                let mut raw_z_effs = vec![0.0f32; nb * k * d_u];
                let mut raw_u_ctxs = vec![0.0f32; nb * BRIDGE_BOTTLENECK];
                if let Some(ref mut l) = self.l0 {
                    l.sync_adapter_if_needed(&adapter, cur_swaps);
                    l.propose_batch_with_conf(
                        &gpu_sids,
                        k,
                        &gpu_h_ptrs,
                        &gpu_push_ctx,
                        &gpu_t1_bufs,
                        &gpu_t1_lens,
                        &mut raw_drafts,
                        &mut raw_logps,
                        &mut raw_z_effs,
                        Some(&mut raw_u_ctxs),
                    );
                }

                for gi in 0..nb {
                    let b = gpu_b_idx[gi];
                    let sid = gpu_sids[gi] as usize;
                    if gpu_push_ctx[gi] != 0 {
                        self.slots[sid].push_ctx_u(&raw_u_ctxs[gi * BRIDGE_BOTTLENECK..(gi + 1) * BRIDGE_BOTTLENECK]);
                        self.slots[sid].h_dirty_ctx = false;
                    }
                    let t1_len = gpu_t1_lens[gi] as usize;
                    let t1_slice = &gpu_t1_bufs[gi * K_HORIZONS..(gi + 1) * K_HORIZONS];
                    let dst = &mut out_drafts[b * k_max..b * k_max + k];
                    dst.copy_from_slice(&raw_drafts[gi * k..(gi + 1) * k]);

                    let mut k_eff = 0usize;
                    let mut cum_s = 1.0f32;
                    let mut truncated = false;
                    let mut skipped_cold = false;
                    let slot_tail_thresh = self.tail_thresh_override
                        .unwrap_or_else(|| self.slots[sid].modulate_tail_thresh(base_tail_thresh));
                    let (ent_feat, mgn_feat, vel_feat) = self.slots[sid].stream_conf_features();
                    self.slots[sid].last_draft_ent_feat = ent_feat;
                    self.slots[sid].last_draft_mgn_feat = mgn_feat;
                    self.slots[sid].last_draft_vel_feat = vel_feat;
                    for j in 0..k {
                        let z_off = (gi * k + j) * d_u;
                        let z_j = &raw_z_effs[z_off..z_off + d_u];
                        let (s_j, logit_p) = self.conf_head.score_with_telemetry(j, raw_logps[gi * k + j], z_j, ent_feat, mgn_feat, vel_feat);
                        self.slots[sid].last_draft_logit_p[j] = logit_p;
                        self.slots[sid].last_draft_z_eff[j * d_u..(j + 1) * d_u].copy_from_slice(z_j);
                        let is_t1 = j < t1_len && t1_slice[j] >= 0;
                        if j == 0 && is_cold && !is_t1 && s_j < 0.60 {
                            self.slots[sid].last_draft_k = 0;
                            out_k_eff[b] = 0;
                            skipped_cold = true;
                            break;
                        }
                        if j >= 1 && !is_t1 && (cum_s * s_j < slot_tail_thresh) {
                            truncated = true;
                            break;
                        }
                        cum_s *= s_j;
                        k_eff += 1;
                    }
                    if skipped_cold {
                        continue;
                    }
                    if truncated && k_eff < k {
                        self.conf_probe_counter = self.conf_probe_counter.wrapping_add(1);
                        if self.conf_probe_counter % 10 == 0 {
                            k_eff += 1;
                        }
                    }
                    if self.enable_episodic_cache {
                        let t_tag = self.slots[sid].tenant_tag;
                        for j in 0..k_eff {
                            if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &dst[..j]) {
                                if let Some(corr) = self.episodic_cache.lookup_for_tenant(t_tag, ctx3, dst[j]) {
                                    dst[j] = corr;
                                    k_eff = j + 1;
                                    break;
                                }
                            }
                        }
                    }
                    self.slots[sid].last_drafts[..k_eff].copy_from_slice(&dst[..k_eff]);
                    self.slots[sid].last_draft_k = k_eff;
                    out_k_eff[b] = k_eff;
                }
            }
            return;
        }

        for b in 0..batch_size {
            out_k_eff[b] = self.propose(slot_ids[b], k_max, &mut out_drafts[b * k_max..(b + 1) * k_max]);
        }
    }

    /// Append loopy-style copy-lookup continuation after an already-proposed base block `out_drafts[..n_block]`.
    /// Prevents 3-gram Tier-1 flukes from self-confirming a strong match: when `hist` already matched via Tier-1,
    /// `strong_match` is measured strictly against verified `hist` alone; when `base_block` came from independent
    /// neural drafting, `strong_match` is measured against `[hist || base_block]`.
    fn append_dynamic_lookup_for_slot(
        &mut self,
        sid: usize,
        k_block_min_full: usize,
        n_block: usize,
        cap: usize,
        out_drafts: &mut [i32],
    ) -> usize {
        let room = cap.saturating_sub(n_block).min(LOOKUP_STEPS[LOOKUP_STEPS.len() - 1]);
        let mut n_more = 0usize;
        if self.enable_tier1 && room > 0 && n_block >= k_block_min_full && k_block_min_full > 0 {
            let lvl = self.slots[sid].lookup_level;
            if lvl > 0 || LOOKUP_STRONG_MATCH > 0 {
                // O(1) bigram-indexed lookup over 64K history (zero O(N) full-history copy/scan!)
                let (_, hist_match_len) = self.slots[sid].lookup_continuation_indexed(&[], LOOKUP_MIN_MATCH, 1);
                let upper = LOOKUP_STEPS[lvl.max(LOOKUP_STRONG_LEVEL)].min(room);
                let (mut more, post_match_len) =
                    self.slots[sid].lookup_continuation_indexed(&out_drafts[..n_block], LOOKUP_MIN_MATCH, upper);
                let verified_match = if hist_match_len >= LOOKUP_MIN_MATCH {
                    hist_match_len
                } else {
                    post_match_len
                };
                let eff_lvl = if verified_match >= LOOKUP_STRONG_MATCH {
                    lvl.max(LOOKUP_STRONG_LEVEL)
                } else {
                    lvl
                };
                // High-precision >16 burst gate: free <=15 drafts (M<=16 XMX window) allow 3-gram matches,
                // whereas crossing M>16 requires a high-precision >= hi_min_match verbatim suffix!
                let hi_min_match = std::env::var("UNISPEC_BURST_HI_MIN_MATCH")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(LOOKUP_HI_MIN_MATCH);
                let safe_cap = if cap > 15 && verified_match < hi_min_match {
                    15usize.min(cap)
                } else {
                    cap
                };
                let eff_room = safe_cap.saturating_sub(n_block);
                let limit = LOOKUP_STEPS[eff_lvl].min(eff_room);
                more.truncate(limit);
                n_more = more.len();
                if n_more > 0 {
                    out_drafts[n_block..n_block + n_more].copy_from_slice(&more);
                }
            }
        }
        self.slots[sid].last_n_block = n_block;
        self.slots[sid].last_n_more = n_more;
        n_more
    }

    /// Loopy-style dynamic copy-lookup burst: `[base_block (k_neural)] + [copy_continuation (0..112)]`.
    /// Ramps up through `LOOKUP_STEPS = [0, 16, 48, 112]` when blocks are accepted whole or on a
    /// verified strong suffix match (`>= LOOKUP_STRONG_MATCH`), returning `(total_k_eff, n_lookup_appended)`.
    pub fn propose_dynamic_burst(
        &mut self,
        slot_id: i32,
        k_neural: usize,
        max_burst: usize,
        out_drafts: &mut [i32],
    ) -> (usize, usize) {
        let cap = max_burst.min(out_drafts.len());
        if slot_id < 0 || (slot_id as usize) >= self.slots.len() || cap == 0 {
            return (0, 0);
        }
        let k_n = k_neural.clamp(1, 15).min(cap);
        let n_block = self.propose(slot_id, k_n, &mut out_drafts[..k_n]);
        let sid = slot_id as usize;
        let n_more = self.append_dynamic_lookup_for_slot(sid, k_n.min(self.neural_k_cap), n_block, cap, out_drafts);
        (n_block + n_more, n_more)
    }

    /// Batched loopy-style dynamic copy-lookup burst across `batch_size` concurrent slots.
    /// Runs true B-parallel `propose_batch` for the `k_neural` base block, then appends per-slot
    /// dynamic copy-lookup continuations up to `max_burst` (`out_drafts` stride = `max_burst`).
    pub fn propose_dynamic_burst_batch(
        &mut self,
        slot_ids: &[i32],
        k_neural: usize,
        max_burst: usize,
        out_drafts: &mut [i32],
        out_k_eff: &mut [usize],
        out_n_lookup: &mut [usize],
    ) {
        let batch_size = slot_ids.len().min(out_k_eff.len()).min(out_n_lookup.len());
        if batch_size == 0 || max_burst == 0 || out_drafts.len() < batch_size * max_burst {
            return;
        }
        let k_n = k_neural.clamp(1, 15).min(max_burst);
        let mut base_drafts = vec![0i32; batch_size * k_n];
        let mut base_k = vec![0usize; batch_size];
        self.propose_batch(&slot_ids[..batch_size], k_n, &mut base_drafts, &mut base_k);

        let k_min_full = k_n.min(K_HORIZONS);
        for b in 0..batch_size {
            let sid_i = slot_ids[b];
            let n_block = base_k[b].min(k_n);
            let dst = &mut out_drafts[b * max_burst..(b + 1) * max_burst];
            if n_block > 0 {
                dst[..n_block].copy_from_slice(&base_drafts[b * k_n..b * k_n + n_block]);
            }
            if sid_i >= 0 && (sid_i as usize) < self.slots.len() {
                let n_more = self.append_dynamic_lookup_for_slot(sid_i as usize, k_min_full, n_block, max_burst, dst);
                out_k_eff[b] = n_block + n_more;
                out_n_lookup[b] = n_more;
            } else {
                out_k_eff[b] = 0;
                out_n_lookup[b] = 0;
            }
        }
    }

    fn snapshot_adapter_for_save(&mut self) -> OnlineAdapter {
        #[cfg(feature = "cuda")]
        if let Some(ref ct) = self.cuda_trainer {
            let mut ad = OnlineAdapter::new_zero_for(self.core.dims, self.hidden_dim);
            let (mu, var, ema_c) = self.trainer.ema_snapshot();
            ct.download_adapter(&mut ad, &mu, &var, ema_c);
            self.conf_head.write_to_adapter(&mut ad);
            return ad;
        }
        let mut live = (*self.trainer.snapshot_live()).clone();
        self.conf_head.write_to_adapter(&mut live);
        #[cfg(feature = "levelzero")]
        if self.enable_hot_vocab && !self.hv_table.slot_to_tok.is_empty() {
            let hv_feat_dim = self.core.dims.d_u + if self.hidden_dim > 0 { BRIDGE_BOTTLENECK } else { 0 };
            if let Some(ref mut l) = self.l0 {
                if let Some((w, b)) = l.hv_save_weights(hv_feat_dim) {
                    live.hv_slot_to_tok = self.hv_table.slot_to_tok.clone();
                    live.hv_steps = self.hv_table.steps;
                    live.hv_w_f16 = w;
                    live.hv_b_f32 = b;
                }
            }
        }
        live
    }

    fn save_adapter_if_configured(&mut self) {
        if let Some(ref p) = self.auto_adapter_path.clone() {
            let ad = self.snapshot_adapter_for_save();
            let _ = ad.save_safetensors(p);
        }
    }

    /// Non-blocking background-thread `.safetensors` flush (zero filesystem I/O on hot thread).
    fn save_adapter_async_if_configured(&mut self) {
        let Some(p) = self.auto_adapter_path.clone() else {
            return;
        };
        if self.save_in_flight.swap(true, Ordering::AcqRel) {
            return;
        }
        self.last_save_time = Instant::now();
        let ad = self.snapshot_adapter_for_save();
        let flag = Arc::clone(&self.save_in_flight);
        std::thread::spawn(move || {
            let _ = ad.save_safetensors(&p);
            flag.store(false, Ordering::Release);
        });
    }

    pub fn on_finish(&mut self, slot_id: i32) {
        self.last_observe_time = None;
        if slot_id >= 0 && (slot_id as usize) < self.slots.len() {
            let sid = slot_id as usize;
            self.slots[sid].reset();
            self.slots[sid].tenant_id = None;
            self.slots[sid].tenant_tag = 0;
            #[cfg(feature = "cuda")]
            if sid < MAX_CUDA_SLOTS {
                if let Some(ref mut c) = self.cuda {
                    c.reset_slot(sid);
                }
            }
            #[cfg(feature = "levelzero")]
            if sid < MAX_L0_SLOTS {
                if let Some(ref mut l) = self.l0 {
                    l.reset_slot(sid);
                }
            }
            #[cfg(feature = "vulkan")]
            if sid < MAX_VULKAN_SLOTS {
                if let Some(ref mut v) = self.vulkan {
                    v.reset_slot(sid);
                }
            }
            #[cfg(feature = "metal")]
            if sid == 0 {
                if let Some(ref mut m) = self.metal {
                    m.reset_state();
                }
            }
        }
        // Debounced background-thread flush (never blocks hot thread; Drop flushes synchronously on exit).
        let (swaps, _, _, _) = self.trainer.stats();
        if swaps >= self.last_saved_swaps + 50 && self.last_save_time.elapsed().as_secs() >= 30 {
            self.save_adapter_async_if_configured();
            self.last_saved_swaps = swaps;
        }
    }
}

impl Drop for NativeUniSpecRuntime {
    fn drop(&mut self) {
        if self.acc_diag.enabled {
            let d = &self.acc_diag;
            let avg = |a: u64, n: u64| if n > 0 { (a as f64) / (n as f64) } else { 0.0 };
            let pct = |a: u64, n: u64| if n > 0 { 100.0 * (a as f64) / (n as f64) } else { 0.0 };
            eprintln!(
                "[us_diag] t1_2g={}(acc={:.2}) t1_3g+={}(acc={:.2}) neural={}(acc={:.2}, d0={:.1}%) | hv_eval={} top1={:.1}% top4={:.1}% top8={:.1}% (steps={}, vocab={})",
                d.t1_2g_steps, avg(d.t1_2g_acc, d.t1_2g_steps),
                d.t1_3g_steps, avg(d.t1_3g_acc, d.t1_3g_steps),
                d.neural_steps, avg(d.neural_acc, d.neural_steps), pct(d.bg_d0_hits, d.neural_steps),
                d.hv_evals, pct(d.hv_top1_hits, d.hv_evals), pct(d.hv_top4_hits, d.hv_evals), pct(d.hv_top8_hits, d.hv_evals),
                self.hv_table.steps, self.hv_table.len()
            );
        }
        let (swaps, _, _, _) = self.trainer.stats();
        if swaps > self.last_saved_swaps || self.hv_table.steps > 0 {
            self.save_adapter_if_configured();
        }
        if let Some(ref p) = self.auto_adapter_path {
            release_adapter_cache_path(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adapter_cache_path_hashes_full_long_model_id() {
        let dir = Path::new("/tmp/unispec_test_cache");
        let vocab = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()];
        let id_a = "/mnt/models/huggingface/very-long-shared-organization-prefix/Qwen3.5-35B-A3B-Q4_K_M.gguf";
        let id_b = "/mnt/models/huggingface/very-long-shared-organization-prefix/Qwen3.5-35B-A3B-Q8_0.gguf";
        let pa = compute_adapter_cache_path(dir, &vocab, 2048, Some(id_a));
        let pb = compute_adapter_cache_path(dir, &vocab, 2048, Some(id_b));
        assert_ne!(pa, pb, "Long shared-prefix model IDs must not collide");
        assert!(pa.to_string_lossy().ends_with("_d2048.safetensors"));
        assert!(pb.to_string_lossy().ends_with("_d2048.safetensors"));
    }

    #[test]
    fn test_multi_handle_cache_collision_guard() {
        let base = PathBuf::from("/tmp/unispec_collision_guard_test_unique.safetensors");
        let p1 = claim_adapter_cache_path(base.clone());
        assert_eq!(p1, base);
        let p2 = claim_adapter_cache_path(base.clone());
        assert_ne!(p2, base, "Second concurrent handle must get an isolated save path");
        assert!(p2.to_string_lossy().contains("_h"));
        release_adapter_cache_path(&p1);
        release_adapter_cache_path(&p2);
        let p3 = claim_adapter_cache_path(base.clone());
        assert_eq!(p3, base, "Base path must be reclaimable after release");
        release_adapter_cache_path(&p3);
    }

    #[test]
    fn test_lookup_continuation_longest_and_most_recent() {
        // Two occurrences of [10, 20, 30]: earlier followed by [99, 98], later by [40, 50, 60]
        let seq = vec![1, 2, 10, 20, 30, 99, 98, 5, 10, 20, 30, 40, 50, 60, 7, 10, 20, 30];
        let (cont, matched) = lookup_continuation(&seq, 3, 16);
        assert_eq!(matched, 3);
        assert_eq!(cont, vec![40, 50, 60, 7, 10, 20, 30]);

        // Longer earlier match (length 5) beats shorter recent match (length 3)
        let seq2 = vec![10, 20, 30, 40, 50, 77, 88, 99, 30, 40, 50, 1, 2, 10, 20, 30, 40, 50];
        let (cont2, matched2) = lookup_continuation(&seq2, 3, 16);
        assert_eq!(matched2, 5);
        assert_eq!(&cont2[..3], &[77, 88, 99]);

        // Adversarial: too short / negative tokens / zero requested
        assert_eq!(lookup_continuation(&[], 3, 16), (vec![], 0));
        assert_eq!(lookup_continuation(&[1, 2, -1], 1, 16), (vec![], 0));
        assert_eq!(lookup_continuation(&[1, 2, 3, 1, 2, 3], 3, 0), (vec![], 0));
    }

    #[test]
    fn test_top16_entropy_margin_and_adversarial_inputs() {
        // Peaked deterministic distribution -> H ~ 0, margin ~ 1
        let mut peaked = [-50.0f32; 16];
        peaked[0] = 0.0;
        let (h0, m0) = compute_top16_entropy_margin(&peaked);
        assert!(h0 < 1e-4 && m0 > 0.999, "peaked: h={} m={}", h0, m0);

        // Uniform 16-way -> H ~ ln(16), margin ~ 0
        let uniform = [0.0f32; 16];
        let (hu, mu) = compute_top16_entropy_margin(&uniform);
        assert!((hu - 16.0f32.ln()).abs() < 1e-3 && mu < 1e-5, "uniform: h={} m={}", hu, mu);

        // Adversarial: NaN, +Inf, -Inf, empty
        let hostile = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -2.0, -2.0, f32::NAN];
        let (hh, mh) = compute_top16_entropy_margin(&hostile);
        assert!(hh.is_finite() && mh.is_finite());
        assert!((hh - 2.0f32.ln()).abs() < 1e-3 && mh < 1e-5);
        assert_eq!(compute_top16_entropy_margin(&[]), (0.0, 1.0));
        assert_eq!(compute_top16_entropy_margin(&[f32::NAN; 16]), (0.0, 1.0));
    }

    #[test]
    fn test_stream_telemetry_modulates_tail_thresh_and_conf_head_roundtrip() {
        let dims = ModelDims::default_25m();
        let mut slot = SlotState::new(dims, 4096);
        assert_eq!(slot.modulate_tail_thresh(0.22), 0.22);

        // Low-entropy predictable stream relaxes threshold below base
        for _ in 0..8 {
            slot.record_stream_telemetry(0.10, 0.95);
        }
        let relaxed = slot.modulate_tail_thresh(0.22);
        assert!(relaxed < 0.18, "expected relaxed threshold < 0.18, got {}", relaxed);

        // High-entropy uncertain stream tightens threshold above base
        for _ in 0..16 {
            slot.record_stream_telemetry(2.50, 0.05);
        }
        let tight = slot.modulate_tail_thresh(0.22);
        assert!(tight > 0.25, "expected tightened threshold > 0.25, got {}", tight);

        // OnlineConfidenceHead telemetry updates + safetensors roundtrip on multi-tap adapter
        let mut ad = OnlineAdapter::new_zero_for(dims, 4 * 1024);
        let mut ch = OnlineConfidenceHead::from_adapter(&ad);
        let z = vec![0.1f32; dims.d_u];
        for _ in 0..10 {
            ch.update_bce_with_telemetry(0, 0.5, &z, -0.8, 0.4, -0.3, 1.0);
            ch.update_bce_with_telemetry(0, 0.5, &z, 1.4, -0.4, 0.6, 0.0);
        }
        assert!(ch.w_ent[0].is_finite() && ch.w_mgn[0].is_finite() && ch.w_vel[0].is_finite());
        assert!(ch.w_ent[0] < 0.0, "higher entropy should reduce acceptance logit, got {}", ch.w_ent[0]);
        assert!(ch.w_mgn[0] > 0.0, "higher margin should increase acceptance logit, got {}", ch.w_mgn[0]);
        assert!(ch.w_vel[0] < 0.0, "higher hidden velocity should reduce acceptance logit, got {}", ch.w_vel[0]);

        ch.write_to_adapter(&mut ad);
        let tmp = std::env::temp_dir().join(format!("unispec_multitap_test_{}.safetensors", std::process::id()));
        ad.save_safetensors(&tmp).expect("save multi-tap adapter");
        let mut ad2 = OnlineAdapter::new_zero_for(dims, 4 * 1024);
        ad2.load_safetensors(&tmp).expect("load multi-tap adapter");
        let _ = std::fs::remove_file(&tmp);
        assert!((ad2.conf_w_ent[0] - ch.w_ent[0]).abs() < 1e-6);
        assert!((ad2.conf_w_mgn[0] - ch.w_mgn[0]).abs() < 1e-6);
        assert!((ad2.conf_w_vel[0] - ch.w_vel[0]).abs() < 1e-6);
        assert_eq!(ad2.bridge_fc1.len(), BRIDGE_BOTTLENECK * 4 * 1024);
    }

    #[test]
    fn test_bigram_indexed_tier1_exact_parity_with_bruteforce_and_wrap() {
        fn brute_tier1(hist: &[i32], k_max: usize, out: &mut [i32]) -> usize {
            let n = hist.len();
            if n < 4 || k_max == 0 { return 0; }
            for mlen in (2..=8usize).rev() {
                if n <= mlen { continue; }
                let pat = &hist[n - mlen..n];
                let mlen_cap = match mlen { 4.. => k_max, 3 => k_max.min(9), _ => k_max.min(2) };
                for pos in (0..n - mlen).rev() {
                    if pos + mlen >= n { continue; }
                    if &hist[pos..pos + mlen] == pat {
                        let avail = (n - (pos + mlen)).min(mlen_cap);
                        if avail > 0 {
                            for j in 0..avail { out[j] = hist[pos + mlen + j]; }
                            return avail;
                        }
                    }
                }
            }
            0
        }
        fn brute_cands(hist: &[i32], out: &mut [i32; 4]) -> usize {
            let n = hist.len();
            if n < 4 { return 0; }
            for mlen in (2..=4usize).rev() {
                if n <= mlen { continue; }
                let pat = &hist[n - mlen..n];
                let mut count = 0usize;
                for pos in (0..n - mlen).rev() {
                    if pos + mlen >= n { continue; }
                    if &hist[pos..pos + mlen] == pat {
                        let cand = hist[pos + mlen];
                        if cand >= 0 && !out[..count].contains(&cand) {
                            out[count] = cand;
                            count += 1;
                            if count == 4 { break; }
                        }
                    }
                }
                if count > 0 { return count; }
            }
            0
        }

        let dims = ModelDims { d_u: 16, n_layers: 1, mlp_inter: 24, byte_head_dim: 16, every_step_z: true };
        let mut slot = SlotState::new(dims, 0);
        // Degenerate empty / negative / short histories
        slot.append_hist(&[-1, -5, 7]);
        let mut o_idx = [0i32; 15];
        let mut o_bf = [0i32; 15];
        assert_eq!(slot.propose_tier1(15, &mut o_idx), 0);

        // Push > TIER1_WINDOW tokens with repeating motifs to force window drain wraparound
        let mut st = 0x123456789abcdef0u64;
        let mut seq = Vec::with_capacity(TIER1_WINDOW + 2048);
        for i in 0..(TIER1_WINDOW + 1500) {
            if i % 97 == 0 {
                seq.extend_from_slice(&[10, 20, 30, 40, 50, (i % 7) as i32]);
            } else {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                seq.push((st % 64) as i32);
            }
        }
        slot.append_hist(&seq);
        assert_eq!(slot.hist.len(), TIER1_WINDOW);
        assert!(slot.hist_base > 0);

        // Test 60 suffix probes across mlen 2..8
        for probe_idx in 0..60 {
            let extra = match probe_idx % 4 {
                0 => vec![10, 20, 30, 40, 50],
                1 => vec![10, 20, 30],
                2 => vec![(probe_idx % 64) as i32, ((probe_idx * 7) % 64) as i32],
                _ => vec![99999, 88888],
            };
            slot.append_hist(&extra);
            o_idx.fill(-1);
            o_bf.fill(-1);
            let li = slot.propose_tier1(15, &mut o_idx);
            let lb = brute_tier1(&slot.hist, 15, &mut o_bf);
            assert_eq!(li, lb, "propose_tier1 len mismatch on probe {}", probe_idx);
            assert_eq!(&o_idx[..li], &o_bf[..lb], "propose_tier1 tokens mismatch on probe {}", probe_idx);

            let mut ci = [-1i32; 4];
            let mut cb = [-1i32; 4];
            let nci = slot.propose_tier1_candidates(&mut ci);
            let ncb = brute_cands(&slot.hist, &mut cb);
            assert_eq!(nci, ncb, "cands count mismatch on probe {}", probe_idx);
            assert_eq!(&ci[..nci], &cb[..ncb], "cands tokens mismatch on probe {}", probe_idx);
        }

        // Verify reset clears hist_base and bigram_pos cleanly
        slot.reset();
        assert_eq!(slot.hist.len(), 0);
        assert_eq!(slot.hist_base, 0);
        assert!(slot.bigram_pos.is_empty());
        assert_eq!(slot.propose_tier1(15, &mut o_idx), 0);
    }

    #[test]
    fn test_hidden_velocity_and_ctx_gear2_grad_finite_diff() {
        use crate::core_1d_s2::{ByteEncoderWeights, GruBlockWeights};
        use crate::online_trainer::{compute_batch_loss_and_grads, AdapterGrads};

        // Hidden velocity checks (identical -> 0, opposite -> 2, hostile NaN/Inf safe)
        let a = vec![1.0f32; 256];
        let b = vec![-1.0f32; 256];
        assert!(compute_hidden_velocity(&a, &a) < 1e-5);
        assert!((compute_hidden_velocity(&a, &b) - 2.0).abs() < 1e-5);
        assert!(compute_hidden_velocity(&[f32::NAN, 1.0], &[1.0, f32::INFINITY]).is_finite());

        // Tiny synthetic Core1DS2 + VocabByteTrie to verify exact reverse-mode grads for ctx_bridge & Gear-2 w2 LoRA!
        let dims = ModelDims { d_u: 16, n_layers: 1, mlp_inter: 24, byte_head_dim: 16, every_step_z: true };
        let vocab = vec![b"a".to_vec(), b"ab".to_vec(), b"c".to_vec(), b"cd".to_vec()];
        let trie = VocabByteTrie::build(&vocab, &[], 16, 16);
        let mk = |n: usize, seed: u64| -> Vec<f32> {
            let mut st = seed;
            (0..n).map(|_| {
                st ^= st << 13; st ^= st >> 7; st ^= st << 17;
                (((st >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 0.25
            }).collect()
        };
        let core = Core1DS2Weights {
            dims,
            e_phi: ByteEncoderWeights {
                d_u: dims.d_u,
                byte_emb: mk(259 * dims.d_u, 1),
                pos_emb: mk(16 * dims.d_u, 2),
                conv_w: mk(dims.d_u * (dims.d_u / 4) * 3, 3),
                norm_w: vec![1.0; dims.d_u],
                proj_w: mk(dims.d_u * dims.d_u, 4),
            },
            blocks: vec![GruBlockWeights {
                d_u: dims.d_u,
                mlp_inter: dims.mlp_inter,
                n1_w: vec![1.0; dims.d_u],
                w_ih: mk(3 * dims.d_u * dims.d_u, 5),
                b_ih: vec![0.0; 3 * dims.d_u],
                w_hh: mk(3 * dims.d_u * dims.d_u, 6),
                b_hh: vec![0.0; 3 * dims.d_u],
                n2_w: vec![1.0; dims.d_u],
                w13: mk(2 * dims.mlp_inter * dims.d_u, 7),
                w2: mk(dims.d_u * dims.mlp_inter, 8),
            }],
            out_norm_w: vec![1.0; dims.d_u],
            z_to_gru_w: mk(dims.byte_head_dim * dims.d_u, 9),
            sub_byte_emb: mk(259 * dims.byte_head_dim, 10),
            byte_gru_w_ih: mk(3 * dims.byte_head_dim * dims.byte_head_dim, 11),
            byte_gru_b_ih: vec![0.0; 3 * dims.byte_head_dim],
            byte_gru_w_hh: mk(3 * dims.byte_head_dim * dims.byte_head_dim, 12),
            byte_gru_b_hh: vec![0.0; 3 * dims.byte_head_dim],
            byte_norm_w: vec![1.0; dims.byte_head_dim],
            byte_head_w: mk(258 * dims.byte_head_dim, 13),
            byte_head_b: vec![0.0; 258],
        };
        let mut ad = OnlineAdapter::new_zero_for(dims, 32);
        ad.bridge_ema_count = BRIDGE_EMA_WARMUP + 10;
        // Give ctx_bridge_o and lora_w2_b small non-zero weights so Q, V, and A all receive non-zero gradient!
        ad.ctx_bridge_o = mk(ad.ctx_bridge_o.len(), 21);
        ad.lora_w2_b[0] = mk(ad.lora_w2_b[0].len(), 22);

        let sample = ReplaySample {
            z_steps: vec![mk(dims.d_u, 30)],
            target_toks: vec![1],
            h_raw: Some(Arc::from(mk(32, 31).as_slice())),
            h_raw_bf16: None,
            ctx_window: Some(Arc::from(mk(4 * BRIDGE_BOTTLENECK, 32).as_slice())),
            last_x_base: Some(vec![mk(dims.d_u, 33)]),
            last_mlp_act: Some(vec![mk(dims.mlp_inter, 34)]),
            topk_ids: None,
            topk_probs: None,
            tenant_tag: 0,
        };
        let mut grads = AdapterGrads::zeros_for(dims, 32);
        let _l0 = compute_batch_loss_and_grads(&core, &trie, &ad, &[&sample], &mut grads);

        let eps = 1e-2f32;
        let mut g_tmp = AdapterGrads::zeros_for(dims, 32);
        let mut check_param = |name: &str, analytic: f32, mutate: &dyn Fn(&mut OnlineAdapter, f32)| {
            let mut ap = ad.clone();
            mutate(&mut ap, eps);
            let lp = compute_batch_loss_and_grads(&core, &trie, &ap, &[&sample], &mut g_tmp);
            let mut am = ad.clone();
            mutate(&mut am, -eps);
            let lm = compute_batch_loss_and_grads(&core, &trie, &am, &[&sample], &mut g_tmp);
            let num = (lp - lm) / (2.0 * eps);
            let diff = (analytic - num).abs();
            let tol = 5e-2 * analytic.abs().max(num.abs()).max(1e-2);
            assert!(diff <= tol, "{} grad mismatch: analytic={} numeric={} diff={}", name, analytic, num, diff);
        };

        // Verify ctx_bridge_o, ctx_bridge_q, ctx_bridge_v, last_w2_lora_b, last_w2_lora_a
        check_param("ctx_bridge_o", grads.ctx_bridge_o[5], &|a, d| a.ctx_bridge_o[5] += d);
        check_param("ctx_bridge_q", grads.ctx_bridge_q[7], &|a, d| a.ctx_bridge_q[7] += d);
        check_param("ctx_bridge_v", grads.ctx_bridge_v[11], &|a, d| a.ctx_bridge_v[11] += d);
        check_param("last_w2_lora_b", grads.last_w2_lora_b[3], &|a, d| a.lora_w2_b[0][3] += d);
        check_param("last_w2_lora_a", grads.last_w2_lora_a[9], &|a, d| a.lora_w2_a[0][9] += d);
    }

    #[test]
    fn test_indexed_lookup_continuation_64k_wrap_parity() {
        let dims = ModelDims::default_25m();
        let mut s = SlotState::new(dims, 0);
        // Push > TIER1_WINDOW (65536) tokens to exercise ring eviction + hist_base wraparound
        let mut seq = Vec::with_capacity(TIER1_WINDOW + 1024);
        for i in 0..(TIER1_WINDOW + 512) {
            seq.push(((i * 37 + 11) % 997) as i32 + 10);
        }
        // Inject a known 6-gram inside the retained window + repeat at end
        let anchor = [5001, 5002, 5003, 5004, 5005, 5006];
        let payload = [6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008];
        let pos_inject = seq.len() - 4000;
        seq[pos_inject..pos_inject + 6].copy_from_slice(&anchor);
        seq[pos_inject + 6..pos_inject + 14].copy_from_slice(&payload);
        seq.extend_from_slice(&anchor[..4]);
        s.append_hist(&seq);

        // Compare indexed lookup with extra=[5005, 5006] against brute-force lookup_continuation
        let extra = [5005, 5006];
        let mut full = s.hist.clone();
        full.extend_from_slice(&extra);
        let (bf_cont, bf_len) = lookup_continuation(&full, 3, 12);
        let (ix_cont, ix_len) = s.lookup_continuation_indexed(&extra, 3, 12);
        assert_eq!(ix_len, bf_len);
        assert_eq!(ix_len, 6);
        assert_eq!(ix_cont, bf_cont);
        assert_eq!(&ix_cont[..8], &payload);

        // Adversarial: negative/empty/zero-want inputs
        assert_eq!(s.lookup_continuation_indexed(&[-1, -2], 3, 8), (vec![], 0));
        assert_eq!(s.lookup_continuation_indexed(&extra, 3, 0), (vec![], 0));
    }

    #[test]
    fn test_hot_vocab_table_bounds_and_dedup() {
        let mut hv = HotVocabTable::new();
        assert_eq!(hv.ensure_slot(-1, 10000), None);
        assert_eq!(hv.ensure_slot(10000, 10000), None);
        assert_eq!(hv.ensure_slot(42, 10000), Some(0));
        assert_eq!(hv.ensure_slot(42, 10000), Some(0)); // dedup
        for t in 0..(HV_VOCAB_CAP as i32 + 50) {
            let _ = hv.ensure_slot(t, 10000);
        }
        assert_eq!(hv.len(), HV_VOCAB_CAP);
        assert_eq!(hv.ensure_slot(9999, 10000), None); // hard cap enforced
        let hv2 = HotVocabTable::from_saved(&hv.slot_to_tok, 777);
        assert_eq!(hv2.len(), HV_VOCAB_CAP);
        assert_eq!(hv2.steps, 777);
        assert_eq!(hv2.tok_to_slot.get(&42), Some(&0));
    }

    #[test]
    fn test_p0_episodic_cache_tenant_isolation_and_purge() {
        let mut cache = EpisodicMistakeCache::new();
        let tag_a = tenant_hash("tenant-alpha");
        let tag_b = tenant_hash("tenant-beta");
        assert_ne!(tag_a, 0);
        assert_ne!(tag_b, 0);
        assert_ne!(tag_a, tag_b);

        let ctx = [10, 20, 30];
        cache.record_for_tenant(tag_a, ctx, 40, 999);

        // Tenant A gets its own correction; Tenant B and untagged MUST NOT see Tenant A's secret!
        assert_eq!(cache.lookup_for_tenant(tag_a, ctx, 40), Some(999));
        assert_eq!(cache.lookup_for_tenant(tag_b, ctx, 40), None);
        assert_eq!(cache.lookup_for_tenant(0, ctx, 40), None);

        // Purge Tenant A removes all its entries
        assert_eq!(cache.purge_tenant(tag_a), 1);
        assert_eq!(cache.lookup_for_tenant(tag_a, ctx, 40), None);
    }

    #[test]
    fn test_p0_bf16_hidden_bridge_parity_and_hostile_nan_inf() {
        let dims = ModelDims { d_u: 16, n_layers: 1, mlp_inter: 24, byte_head_dim: 16, every_step_z: true };
        let mut ad = OnlineAdapter::new_zero_for(dims, 32);
        let mut st = 0xCAFEBABE_u64;
        let mut next_f = || -> f32 {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            (((st >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0
        };
        for v in &mut ad.bridge_fc2 { *v = next_f() * 0.2; }
        let h_f32: Vec<f32> = (0..32).map(|_| next_f() * 3.0).collect();
        let h_bf16 = OnlineAdapter::pack_f32_to_bf16_arc(&h_f32);

        // Update EMA on both paths identically with varied hidden vectors (realistic non-zero variance)
        let mut ad_bf16 = ad.clone();
        for _ in 0..(BRIDGE_EMA_WARMUP + 4) {
            let row_f32: Vec<f32> = (0..32).map(|_| next_f() * 3.0).collect();
            let row_bf16 = OnlineAdapter::pack_f32_to_bf16_arc(&row_f32);
            ad.update_ema(&row_f32);
            ad_bf16.update_ema_bf16(&row_bf16);
        }
        assert_eq!(ad.bridge_ema_count, ad_bf16.bridge_ema_count);

        let mut d_f32 = vec![0.0f32; K_HORIZONS * dims.d_u];
        let mut d_bf16 = vec![0.0f32; K_HORIZONS * dims.d_u];
        assert!(ad.bridge_forward(&h_f32, &mut d_f32));
        assert!(ad_bf16.bridge_forward_bf16(&h_bf16, &mut d_bf16));
        let max_diff = d_f32.iter().zip(d_bf16.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 5e-3, "BF16 bridge parity diff too large: {}", max_diff);

        // Exact bit-for-bit parity when FP32 input is already BF16-quantized
        let h_q_f32: Vec<f32> = h_bf16.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        let mut d_qf32 = vec![0.0f32; K_HORIZONS * dims.d_u];
        assert!(ad_bf16.bridge_forward(&h_q_f32, &mut d_qf32));
        let exact_diff = d_qf32.iter().zip(d_bf16.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(exact_diff < 1e-6, "BF16 vs quantized-FP32 must be exact, got {}", exact_diff);

        // Hostile NaN / +Inf / -Inf BF16 bit patterns must stay 100% finite
        let hostile_bf16: Vec<u16> = vec![
            bf16::NAN.to_bits(),
            bf16::INFINITY.to_bits(),
            bf16::NEG_INFINITY.to_bits(),
            bf16::from_f32(1e30).to_bits(),
            bf16::from_f32(-1e30).to_bits(),
        ]
        .into_iter()
        .cycle()
        .take(32)
        .collect();
        let mut d_hostile = vec![0.0f32; K_HORIZONS * dims.d_u];
        assert!(ad_bf16.bridge_forward_bf16(&hostile_bf16, &mut d_hostile));
        assert!(d_hostile.iter().all(|x| x.is_finite()), "BF16 bridge leaked NaN/Inf");
    }

    #[test]
    fn test_p0_poisoning_watchdog_rollback_and_trainer_purge() {
        use crate::core_1d_s2::{ByteEncoderWeights, GruBlockWeights};
        let dims = ModelDims { d_u: 16, n_layers: 1, mlp_inter: 24, byte_head_dim: 16, every_step_z: true };
        let vocab = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()];
        let trie = Arc::new(VocabByteTrie::build(&vocab, &[], 16, 16));
        let core = Arc::new(Core1DS2Weights {
            dims,
            e_phi: ByteEncoderWeights {
                d_u: 16, byte_emb: vec![0.1; 259 * 16], pos_emb: vec![0.0; 16 * 16],
                conv_w: vec![0.01; 16 * 4 * 3], norm_w: vec![1.0; 16], proj_w: vec![0.01; 256],
            },
            blocks: vec![GruBlockWeights {
                d_u: 16, mlp_inter: 24, n1_w: vec![1.0; 16], w_ih: vec![0.01; 48 * 16],
                b_ih: vec![0.0; 48], w_hh: vec![0.01; 48 * 16], b_hh: vec![0.0; 48],
                n2_w: vec![1.0; 16], w13: vec![0.01; 48 * 16], w2: vec![0.01; 16 * 24],
            }],
            out_norm_w: vec![1.0; 16], z_to_gru_w: vec![0.01; 256], sub_byte_emb: vec![0.01; 259 * 16],
            byte_gru_w_ih: vec![0.01; 48 * 16], byte_gru_b_ih: vec![0.0; 48],
            byte_gru_w_hh: vec![0.01; 48 * 16], byte_gru_b_hh: vec![0.0; 48],
            byte_norm_w: vec![1.0; 16], byte_head_w: vec![0.01; 258 * 16], byte_head_b: vec![0.0; 258],
        });

        let init_ad = OnlineAdapter::new_zero_for(dims, 16);
        let trainer = AsyncRustTrainer::new(core, trie, init_ad, false);

        // Ingest tenant-tagged BF16 samples & verify purge_tenant removes ONLY that tenant
        let tag_a = tenant_hash("tenant-a");
        let tag_b = tenant_hash("tenant-b");
        for i in 0..8 {
            let tag = if i % 2 == 0 { tag_a } else { tag_b };
            let sample = ReplaySample {
                z_steps: vec![vec![0.1; 16]],
                target_toks: vec![1],
                h_raw: None,
                h_raw_bf16: Some(OnlineAdapter::pack_f32_to_bf16_arc(&vec![0.5; 16])),
                ctx_window: None,
                last_x_base: None,
                last_mlp_act: None,
                topk_ids: None,
                topk_probs: None,
                tenant_tag: tag,
            };
            trainer.ingest(sample, None);
        }
        let purged_a = trainer.purge_tenant(tag_a);
        assert!(purged_a >= 4, "expected >=4 purged samples for tenant-a, got {}", purged_a);
        assert_eq!(trainer.purge_tenant(tag_a), 0, "second purge of tenant-a must find 0");

        // Promote clean LKG, verify rollback_to_lkg restores exact LKG & increments rollback counter
        let mut good_ad = OnlineAdapter::new_zero_for(dims, 16);
        good_ad.w_res[0] = 0.25;
        trainer.replace_live_adapter(good_ad);
        trainer.update_lkg();

        assert!(trainer.rollback_to_lkg());
        assert_eq!(trainer.watchdog_rollbacks(), 1);
        assert!((trainer.snapshot_live().w_res[0] - 0.25).abs() < 1e-6);

        // Verify live NativeUniSpecRuntime::check_poisoning_watchdog triggers after watchdog_min_steps
        // of sustained alpha_ema drop below (alpha_baseline_ema - watchdog_delta)
        let vocab2 = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()];
        let trie2 = Arc::new(VocabByteTrie::build(&vocab2, &[], 16, 16));
        let core2 = Arc::new(Core1DS2Weights {
            dims,
            e_phi: ByteEncoderWeights {
                d_u: 16, byte_emb: vec![0.1; 259 * 16], pos_emb: vec![0.0; 16 * 16],
                conv_w: vec![0.01; 16 * 4 * 3], norm_w: vec![1.0; 16], proj_w: vec![0.01; 256],
            },
            blocks: vec![GruBlockWeights {
                d_u: 16, mlp_inter: 24, n1_w: vec![1.0; 16], w_ih: vec![0.01; 48 * 16],
                b_ih: vec![0.0; 48], w_hh: vec![0.01; 48 * 16], b_hh: vec![0.0; 48],
                n2_w: vec![1.0; 16], w13: vec![0.01; 48 * 16], w2: vec![0.01; 16 * 24],
            }],
            out_norm_w: vec![1.0; 16], z_to_gru_w: vec![0.01; 256], sub_byte_emb: vec![0.01; 259 * 16],
            byte_gru_w_ih: vec![0.01; 48 * 16], byte_gru_b_ih: vec![0.0; 48],
            byte_gru_w_hh: vec![0.01; 48 * 16], byte_gru_b_hh: vec![0.0; 48],
            byte_norm_w: vec![1.0; 16], byte_head_w: vec![0.01; 258 * 16], byte_head_b: vec![0.0; 258],
        });
        let (eq8, esc) = core2.e_phi.materialize_vocab_q8(&vocab2);
        let ad2 = OnlineAdapter::new_zero_for(dims, 16);
        let ch2 = OnlineConfidenceHead::from_adapter(&ad2);
        let tr2 = AsyncRustTrainer::new(Arc::clone(&core2), Arc::clone(&trie2), ad2, false);
        tr2.record_external_cuda_stats(5, 10); // simulate post-swap online adaptation
        let mut rt = NativeUniSpecRuntime {
            core: core2, trie: trie2, e_full_q8: eq8, e_full_scale: esc, hidden_dim: 16,
            enable_tier1: true, enable_episodic_cache: true, enable_soft_tier1: true,
            enable_json_mask: false, enable_shadow_cold: false, enable_push_early_ctx: false,
            enable_hot_vocab: false, hv_primary_override: false, hv_table: HotVocabTable::new(),
            hv_replay: Vec::new(), hv_replay_ptr: 0, hv_replay_rng: 1, hv_replay_steps: 0,
            t1_early_min_match: 3, acc_diag: AccDiag::default(), neural_k_cap: K_HORIZONS,
            tail_thresh_override: None, has_warm_adapter: false,
            episodic_cache: EpisodicMistakeCache::new(), workspace_tokens: Vec::new(),
            workspace_raw_bytes: Vec::new(), tenant_workspace_tokens: rustc_hash::FxHashMap::default(),
            distinct_tenants_seen: HashSet::new(), mixed_tenant_isolated: false,
            trainer: tr2, slots: (0..2).map(|_| SlotState::new(dims, 16)).collect(),
            alpha_ema: 0.70, alpha_baseline_ema: 0.70, watchdog_delta: 0.15, watchdog_min_steps: 4,
            watchdog_bad_steps: 0, watchdog_cooldown_steps: 0, watchdog_rollbacks: 0,
            conf_head: ch2, last_observe_time: None, round_ms_ema: 5.0, tok_per_round_ema: 1.5,
            plateau_alpha: 0.70, stable_ingests: 0, eff_train_every: 16, auto_adapter_path: None,
            last_saved_swaps: 0, last_save_time: Instant::now(),
            save_in_flight: Arc::new(AtomicBool::new(false)), conf_probe_counter: 0,
            #[cfg(feature = "cuda")] cuda: None, #[cfg(feature = "levelzero")] l0: None,
            #[cfg(feature = "vulkan")] vulkan: None, #[cfg(feature = "metal")] metal: None,
            #[cfg(feature = "cuda")] cuda_trainer: None, #[cfg(feature = "cuda")] cuda_rng: 1,
            #[cfg(feature = "cuda")] cuda_train_enabled: false,
            #[cfg(feature = "cuda")] dev_h_stage: vec![0.0; 16],
            #[cfg(feature = "cuda")] dev_tk_ids_stage: vec![0; (K_HORIZONS + 1) * 16],
            #[cfg(feature = "cuda")] dev_tk_lps_stage: vec![0.0; (K_HORIZONS + 1) * 16],
        };
        // Healthy steps must NOT trigger rollback
        assert!(!rt.check_poisoning_watchdog());
        assert_eq!(rt.watchdog_rollbacks, 0);
        // Sustained poisoned acceptance drop triggers rollback on step 4 and enters cooldown
        rt.alpha_ema = 0.20;
        assert!(!rt.check_poisoning_watchdog());
        assert!(!rt.check_poisoning_watchdog());
        assert!(!rt.check_poisoning_watchdog());
        assert!(rt.check_poisoning_watchdog());
        assert_eq!(rt.watchdog_rollbacks, 1);
        assert!(rt.watchdog_cooldown_steps > 0);
    }

    #[test]
    fn test_p0_c_api_null_and_overflow_guards_and_mutex_concurrency() {
        use crate::c_api::*;
        use std::ffi::CString;

        unsafe {
            // Null handle & overflow checks must be total no-ops without UB/panic
            unispec_set_tier1(std::ptr::null_mut(), 1);
            unispec_set_slot_tenant(std::ptr::null_mut(), 0, std::ptr::null());
            assert_eq!(unispec_reset_tenant(std::ptr::null_mut(), std::ptr::null()), 0);
            assert_eq!(unispec_get_watchdog_rollbacks(std::ptr::null_mut()), 0);
            let mut stats = UniSpecStats {
                swaps_applied: 9, train_steps_done: 9, ema_count: 9, total_ingested: 9, alpha_ema: 9.0,
            };
            unispec_get_stats(std::ptr::null_mut(), &mut stats);
            assert_eq!(stats.swaps_applied, 9);
            unispec_free(std::ptr::null_mut());

            // Construct a real UniSpecHandle backed by a synthetic runtime and hammer it concurrently from 4 threads
            let dims = ModelDims { d_u: 16, n_layers: 1, mlp_inter: 24, byte_head_dim: 16, every_step_z: true };
            let vocab = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec()];
            let trie = Arc::new(VocabByteTrie::build(&vocab, &[], 16, 16));
            let core = Arc::new(Core1DS2Weights {
                dims,
                e_phi: crate::core_1d_s2::ByteEncoderWeights {
                    d_u: 16, byte_emb: vec![0.1; 259 * 16], pos_emb: vec![0.0; 16 * 16],
                    conv_w: vec![0.01; 16 * 4 * 3], norm_w: vec![1.0; 16], proj_w: vec![0.01; 256],
                },
                blocks: vec![crate::core_1d_s2::GruBlockWeights {
                    d_u: 16, mlp_inter: 24, n1_w: vec![1.0; 16], w_ih: vec![0.01; 48 * 16],
                    b_ih: vec![0.0; 48], w_hh: vec![0.01; 48 * 16], b_hh: vec![0.0; 48],
                    n2_w: vec![1.0; 16], w13: vec![0.01; 48 * 16], w2: vec![0.01; 16 * 24],
                }],
                out_norm_w: vec![1.0; 16], z_to_gru_w: vec![0.01; 256], sub_byte_emb: vec![0.01; 259 * 16],
                byte_gru_w_ih: vec![0.01; 48 * 16], byte_gru_b_ih: vec![0.0; 48],
                byte_gru_w_hh: vec![0.01; 48 * 16], byte_gru_b_hh: vec![0.0; 48],
                byte_norm_w: vec![1.0; 16], byte_head_w: vec![0.01; 258 * 16], byte_head_b: vec![0.0; 258],
            });
            let (e_q8, e_sc) = core.e_phi.materialize_vocab_q8(&vocab);
            let ad = OnlineAdapter::new_zero_for(dims, 16);
            let conf_head = OnlineConfidenceHead::from_adapter(&ad);
            let trainer = AsyncRustTrainer::new(Arc::clone(&core), Arc::clone(&trie), ad, false);
            let slots: Vec<SlotState> = (0..8).map(|_| SlotState::new(dims, 16)).collect();
            let rt = NativeUniSpecRuntime {
                core,
                trie,
                e_full_q8: e_q8,
                e_full_scale: e_sc,
                hidden_dim: 16,
                enable_tier1: true,
                enable_episodic_cache: true,
                enable_soft_tier1: true,
                enable_json_mask: false,
                enable_shadow_cold: false,
                enable_push_early_ctx: false,
                enable_hot_vocab: false,
                hv_primary_override: false,
                hv_table: HotVocabTable::new(),
                hv_replay: Vec::new(),
                hv_replay_ptr: 0,
                hv_replay_rng: 1,
                hv_replay_steps: 0,
                t1_early_min_match: 3,
                acc_diag: AccDiag::default(),
                neural_k_cap: K_HORIZONS,
                tail_thresh_override: None,
                has_warm_adapter: false,
                episodic_cache: EpisodicMistakeCache::new(),
                workspace_tokens: Vec::new(),
                workspace_raw_bytes: Vec::new(),
                tenant_workspace_tokens: rustc_hash::FxHashMap::default(),
                distinct_tenants_seen: HashSet::new(),
                mixed_tenant_isolated: false,
                trainer,
                slots,
                alpha_ema: 0.5,
                alpha_baseline_ema: 0.5,
                watchdog_delta: 0.15,
                watchdog_min_steps: 4,
                watchdog_bad_steps: 0,
                watchdog_cooldown_steps: 0,
                watchdog_rollbacks: 0,
                conf_head,
                last_observe_time: None,
                round_ms_ema: 5.0,
                tok_per_round_ema: 1.5,
                plateau_alpha: 0.5,
                stable_ingests: 0,
                eff_train_every: 16,
                auto_adapter_path: None,
                last_saved_swaps: 0,
                last_save_time: Instant::now(),
                save_in_flight: Arc::new(AtomicBool::new(false)),
                conf_probe_counter: 0,
                #[cfg(feature = "cuda")]
                cuda: None,
                #[cfg(feature = "levelzero")]
                l0: None,
                #[cfg(feature = "vulkan")]
                vulkan: None,
                #[cfg(feature = "metal")]
                metal: None,
                #[cfg(feature = "cuda")]
                cuda_trainer: None,
                #[cfg(feature = "cuda")]
                cuda_rng: 1,
                #[cfg(feature = "cuda")]
                cuda_train_enabled: false,
                #[cfg(feature = "cuda")]
                dev_h_stage: vec![0.0; 16],
                #[cfg(feature = "cuda")]
                dev_tk_ids_stage: vec![0; (K_HORIZONS + 1) * 16],
                #[cfg(feature = "cuda")]
                dev_tk_lps_stage: vec![0.0; (K_HORIZONS + 1) * 16],
            };
            let handle_ptr = Box::into_raw(Box::new(UniSpecHandle::new(rt))) as usize;
            let mut joins = Vec::new();
            for t in 0..4i32 {
                joins.push(std::thread::spawn(move || {
                    let h = handle_ptr as *mut UniSpecHandle;
                    let tid = CString::new(format!("tenant-{}", t)).unwrap();
                    let prompt = [0i32, 1, 2, 3, 0, 1, 2];
                    let h_bf16 = [bf16::from_f32(0.5).to_bits(); 16];
                    let mut drafts = [-1i32; 4];
                    let mut st = UniSpecStats {
                        swaps_applied: 0, train_steps_done: 0, ema_count: 0, total_ingested: 0, alpha_ema: 0.0,
                    };
                    for _ in 0..25 {
                        unispec_set_slot_tenant(h, t, tid.as_ptr());
                        unispec_warmup_prompt(h, t, prompt.as_ptr(), prompt.len());
                        unispec_warmup_prompt_hidden_bf16(h, t, h_bf16.as_ptr(), 1);
                        let _ = unispec_propose(h, t, 4, drafts.as_mut_ptr());
                        unispec_observe_bf16(h, t, prompt.as_ptr(), 2, 1, 4, h_bf16.as_ptr(), std::ptr::null(), std::ptr::null());
                        unispec_get_stats(h, &mut st);
                        // Overflow check: huge num_rows must safely no-op!
                        unispec_warmup_prompt_hidden_bf16(h, t, h_bf16.as_ptr(), usize::MAX);
                    }
                    let _ = unispec_reset_tenant(h, tid.as_ptr());
                    unispec_on_finish(h, t);
                }));
            }
            for j in joins {
                j.join().expect("concurrent C-ABI thread must not panic");
            }
            let h = handle_ptr as *mut UniSpecHandle;
            assert!(
                (*h).lock_rt().is_shared_training_isolated(),
                "4 distinct tenants sharing handle must automatically isolate shared training!"
            );
            unispec_free(h);
        }
    }
}
