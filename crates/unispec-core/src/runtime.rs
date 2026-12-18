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

use crate::core_1d_s2::{
    vecmat_add_eye, Core1DS2Weights, ModelDims, OnlineAdapter, BRIDGE_BOTTLENECK,
    CTX_BRIDGE_WINDOW, K_HORIZONS, MAX_D_U,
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
pub const TIER1_WINDOW: usize = 4096;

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

struct SlotState {
    committed_state: Vec<f32>, // [n_layers * d_u]
    committed_z: Vec<f32>,     // [d_u]
    last_h: Vec<f32>,
    has_h: bool,
    ctx_ring: Vec<f32>,        // [CTX_BRIDGE_WINDOW * BRIDGE_BOTTLENECK]
    ctx_ptr: usize,
    ctx_len: usize,
    hist: Vec<i32>,
    byte_tail: Vec<u8>,
    json_mask: JsonSchemaByteMask,
    last_draft_logit_p: [f32; K_HORIZONS],
    last_draft_z_eff: Vec<f32>, // [K_HORIZONS * d_u]
    last_drafts: [i32; K_HORIZONS],
    last_draft_k: usize,
    pending_neural_toks: Vec<i32>,
}

impl SlotState {
    fn new(dims: ModelDims, hidden_dim: usize) -> Self {
        Self {
            committed_state: vec![0.0f32; dims.n_layers * dims.d_u],
            committed_z: vec![0.0f32; dims.d_u],
            last_h: vec![0.0f32; hidden_dim],
            has_h: false,
            ctx_ring: if hidden_dim > 0 { vec![0.0f32; CTX_BRIDGE_WINDOW * BRIDGE_BOTTLENECK] } else { Vec::new() },
            ctx_ptr: 0,
            ctx_len: 0,
            hist: Vec::with_capacity(TIER1_WINDOW),
            byte_tail: Vec::with_capacity(128),
            json_mask: JsonSchemaByteMask::new(),
            last_draft_logit_p: [0.0f32; K_HORIZONS],
            last_draft_z_eff: vec![0.0f32; K_HORIZONS * dims.d_u],
            last_drafts: [-1i32; K_HORIZONS],
            last_draft_k: 0,
            pending_neural_toks: Vec::with_capacity(64),
        }
    }

    fn reset(&mut self) {
        self.committed_state.fill(0.0);
        self.committed_z.fill(0.0);
        self.last_h.fill(0.0);
        self.has_h = false;
        self.ctx_ring.fill(0.0);
        self.ctx_ptr = 0;
        self.ctx_len = 0;
        self.hist.clear();
        self.byte_tail.clear();
        self.json_mask.keys.clear();
        self.last_draft_logit_p = [0.0f32; K_HORIZONS];
        self.last_draft_z_eff.fill(0.0);
        self.last_drafts = [-1i32; K_HORIZONS];
        self.last_draft_k = 0;
        self.pending_neural_toks.clear();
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
        for &t in toks {
            if t >= 0 {
                if self.hist.len() >= TIER1_WINDOW {
                    let drop_n = self.hist.len() - TIER1_WINDOW + 1;
                    self.hist.drain(0..drop_n);
                }
                self.hist.push(t);
            }
        }
    }

    /// Exact Tier-1 local suffix matcher over the trailing 4K window (`n_gram` 4 -> 2).
    fn propose_tier1(&self, k_max: usize, out: &mut [i32]) -> usize {
        let n = self.hist.len();
        if n < 4 || k_max == 0 {
            return 0;
        }
        for mlen in (2..=8usize).rev() {
            if n <= mlen {
                continue;
            }
            let pat = &self.hist[n - mlen..n];
            let search_end = n - mlen;
            let mlen_cap = match mlen {
                4.. => k_max,
                3 => k_max.min(9),
                _ => k_max.min(2),
            };
            for pos in (0..search_end).rev() {
                if pos + mlen >= n {
                    continue;
                }
                if &self.hist[pos..pos + mlen] == pat {
                    let avail = (n - (pos + mlen)).min(mlen_cap);
                    if avail > 0 {
                        for j in 0..avail {
                            out[j] = self.hist[pos + mlen + j];
                        }
                        return avail;
                    }
                }
            }
        }
        0
    }

    /// Collect up to 4 competing next-token candidates for Soft Tier-1 Semantic Pointer fusion.
    fn propose_tier1_candidates(&self, out_cands: &mut [i32; 4]) -> usize {
        let n = self.hist.len();
        if n < 4 {
            return 0;
        }
        for mlen in (2..=4usize).rev() {
            if n <= mlen {
                continue;
            }
            let pat = &self.hist[n - mlen..n];
            let search_end = n - mlen;
            let mut count = 0usize;
            for pos in (0..search_end).rev() {
                if pos + mlen >= n {
                    continue;
                }
                if &self.hist[pos..pos + mlen] == pat {
                    let cand = self.hist[pos + mlen];
                    if cand >= 0 && !out_cands[..count].contains(&cand) {
                        out_cands[count] = cand;
                        count += 1;
                        if count == 4 {
                            break;
                        }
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

/// 64 KB direct-mapped Episodic Mistake-Proofing Cache (4,096 slots x 16 B).
/// Fires ONLY when the exact same 3-gram context is about to emit a previously rejected draft,
/// immediately substituting the verifier's exact bonus token in <1 us.
pub struct EpisodicMistakeCache {
    keys: Vec<u64>,
    corrections: Vec<i32>,
    pub hits: usize,
    pub stores: usize,
}

impl EpisodicMistakeCache {
    pub const CAP: usize = 4096;

    pub fn new() -> Self {
        Self {
            keys: vec![0u64; Self::CAP],
            corrections: vec![-1i32; Self::CAP],
            hits: 0,
            stores: 0,
        }
    }

    #[inline]
    fn hash_key(ctx3: [i32; 3], rejected_draft: i32) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for v in [ctx3[0], ctx3[1], ctx3[2], rejected_draft] {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        if h == 0 { 1 } else { h }
    }

    #[inline]
    pub fn record(&mut self, ctx3: [i32; 3], rejected_draft: i32, bonus_tok: i32) {
        if rejected_draft < 0 || bonus_tok < 0 || rejected_draft == bonus_tok {
            return;
        }
        let k = Self::hash_key(ctx3, rejected_draft);
        let slot = (k as usize) & (Self::CAP - 1);
        self.keys[slot] = k;
        self.corrections[slot] = bonus_tok;
        self.stores += 1;
    }

    #[inline]
    pub fn lookup(&mut self, ctx3: [i32; 3], proposed_draft: i32) -> Option<i32> {
        if proposed_draft < 0 {
            return None;
        }
        let k = Self::hash_key(ctx3, proposed_draft);
        let slot = (k as usize) & (Self::CAP - 1);
        if self.keys[slot] == k && self.corrections[slot] >= 0 {
            self.hits += 1;
            Some(self.corrections[slot])
        } else {
            None
        }
    }
}

/// Tiny ~12 KB online log-odds residual confidence head (`K_HORIZONS x (d_u + 1)` floats).
/// Trained via exact BCE against the verifier's `accepted_mask` in <2 us on CPU.
pub struct OnlineConfidenceHead {
    pub d_u: usize,
    pub w: Vec<f32>, // [K_HORIZONS * d_u]
    pub b: [f32; K_HORIZONS],
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: [f32; K_HORIZONS],
    vb: [f32; K_HORIZONS],
    steps: [usize; K_HORIZONS],
}

impl OnlineConfidenceHead {
    pub fn from_adapter(ad: &OnlineAdapter) -> Self {
        let d_u = ad.d_u;
        let mut w = vec![0.0f32; K_HORIZONS * d_u];
        let mut b = [0.0f32; K_HORIZONS];
        if ad.conf_w.len() == K_HORIZONS * d_u && ad.conf_b.len() == K_HORIZONS {
            w.copy_from_slice(&ad.conf_w);
            b.copy_from_slice(&ad.conf_b);
        }
        Self {
            d_u,
            w,
            b,
            mw: vec![0.0f32; K_HORIZONS * d_u],
            vw: vec![0.0f32; K_HORIZONS * d_u],
            mb: [0.0f32; K_HORIZONS],
            vb: [0.0f32; K_HORIZONS],
            steps: [0; K_HORIZONS],
        }
    }

    pub fn write_to_adapter(&self, ad: &mut OnlineAdapter) {
        ad.conf_w = self.w.clone();
        ad.conf_b = self.b.to_vec();
    }

    #[inline]
    pub fn log_p_to_logit(log_p: f32) -> f32 {
        let p = log_p.exp().clamp(1e-4, 1.0 - 1e-4);
        (p / (1.0 - p)).ln().clamp(-8.0, 8.0)
    }

    #[inline]
    pub fn score(&self, k: usize, log_p: f32, z_eff: &[f32]) -> (f32, f32) {
        let d_u = self.d_u;
        let logit_p = Self::log_p_to_logit(log_p);
        let mut dot = self.b[k];
        let wk = &self.w[k * d_u..(k + 1) * d_u];
        for i in 0..d_u {
            dot += wk[i] * z_eff[i];
        }
        let s = 1.0 / (1.0 + (-(logit_p + dot)).exp());
        (s, logit_p)
    }

    pub fn update_bce(&mut self, k: usize, logit_p: f32, z_eff: &[f32], y: f32) {
        if k >= K_HORIZONS {
            return;
        }
        let d_u = self.d_u;
        let base = k * d_u;
        let mut dot = self.b[k];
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
    pub has_warm_adapter: bool,
    pub episodic_cache: EpisodicMistakeCache,
    pub workspace_tokens: Vec<i32>,
    workspace_raw_bytes: Vec<u8>,
    pub trainer: AsyncRustTrainer,
    slots: Vec<SlotState>,
    pub alpha_ema: f32,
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
        }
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
            has_warm_adapter,
            episodic_cache: EpisodicMistakeCache::new(),
            workspace_tokens: Vec::new(),
            workspace_raw_bytes: Vec::new(),
            trainer,
            slots,
            alpha_ema: 0.5,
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
        self.workspace_tokens = toks;
        self.workspace_raw_bytes = raw;
        if self.enable_json_mask && !self.workspace_raw_bytes.is_empty() {
            for slot in &mut self.slots {
                slot.json_mask.ingest_prompt_bytes(&self.workspace_raw_bytes);
            }
        }
        n_toks
    }

    fn propose_workspace_tier1(hist: &[i32], ws: &[i32], k_max: usize, out: &mut [i32]) -> usize {
        let n = hist.len();
        let wn = ws.len();
        if n < 3 || wn < 4 || k_max == 0 {
            return 0;
        }
        for mlen in (3..=4usize).rev() {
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
                        return avail;
                    }
                }
            }
        }
        0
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

        if num_proposed > 0 {
            let rate = ((num_accepted.max(0) as f32) / (num_proposed as f32)).clamp(0.0, 1.0);
            self.alpha_ema = self.alpha_ema * 0.95 + rate * 0.05;

            let k_eval = (num_proposed as usize).min(self.slots[sid].last_draft_k).min(K_HORIZONS);
            let acc = num_accepted.max(0) as usize;
            if self.enable_episodic_cache && acc < k_eval && acc < token_ids.len() {
                let rej = self.slots[sid].last_drafts[acc];
                let bonus = token_ids[acc];
                if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &token_ids[..acc]) {
                    self.episodic_cache.record(ctx3, rej, bonus);
                }
            }
            for k in 0..k_eval {
                let z_slice = &self.slots[sid].last_draft_z_eff[k * d_u..(k + 1) * d_u];
                let lp = self.slots[sid].last_draft_logit_p[k];
                if k < acc {
                    self.conf_head.update_bce(k, lp, z_slice, 1.0);
                } else if k == acc {
                    self.conf_head.update_bce(k, lp, z_slice, 0.0);
                    break;
                }
            }
            self.slots[sid].last_draft_k = 0;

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

        let prev_h = if self.slots[sid].has_h && self.hidden_dim > 0 {
            Some(self.slots[sid].last_h.clone())
        } else {
            None
        };

        let mut z_steps: Vec<Vec<f32>> = Vec::with_capacity(token_ids.len().min(K_HORIZONS));
        let mut valid_toks: Vec<i32> = Vec::with_capacity(token_ids.len().min(K_HORIZONS));

        // Update Tier-1 history & byte tail FIRST so we can lazily defer neural GPU observe
        // whenever Tier-1 already has an unambiguous full-K match for the upcoming propose() (<5 us!).
        self.slots[sid].append_hist(token_ids);
        self.slots[sid].append_bytes_from_tokens(&self.trie, token_ids);

        let mut probe_t1 = [-1i32; K_HORIZONS];
        let defer_neural = self.enable_tier1
            && (self.slots[sid].propose_tier1(K_HORIZONS, &mut probe_t1) >= K_HORIZONS
                || (!self.workspace_tokens.is_empty()
                    && Self::propose_workspace_tier1(&self.slots[sid].hist, &self.workspace_tokens, K_HORIZONS, &mut probe_t1) >= K_HORIZONS));

        if defer_neural {
            self.slots[sid].queue_pending_neural(token_ids);
        } else {
            self.flush_pending_neural(sid);
            #[allow(unused_mut)]
            let mut used_cuda = false;
            #[cfg(feature = "cuda")]
            if let Some(ref mut c) = self.cuda {
                if sid < MAX_CUDA_SLOTS {
                    c.select_slot(sid);
                    let zs = c.observe_tokens(token_ids, true);
                    for (idx, &tid) in token_ids.iter().enumerate() {
                        if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                            z_steps.push(zs[idx].clone());
                            valid_toks.push(tid);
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
                        let zs = l.observe_tokens(token_ids, true);
                        for (idx, &tid) in token_ids.iter().enumerate() {
                            if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                                z_steps.push(zs[idx].clone());
                                valid_toks.push(tid);
                            }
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
                        let zs = v.observe_tokens(token_ids, true);
                        for (idx, &tid) in token_ids.iter().enumerate() {
                            if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                                z_steps.push(zs[idx].clone());
                                valid_toks.push(tid);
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
                        let zs = m.observe_tokens(token_ids, true);
                        for (idx, &tid) in token_ids.iter().enumerate() {
                            if tid >= 0 && valid_toks.len() < K_HORIZONS && idx < zs.len() {
                                z_steps.push(zs[idx].clone());
                                valid_toks.push(tid);
                            }
                        }
                        used_cuda = true;
                    }
                }
            }

            if !used_cuda {
                let mut x = [0.0f32; MAX_D_U];
                let mut z_out = [0.0f32; MAX_D_U];
                for &tid in token_ids {
                    // Guard against phantom padded vocab IDs >= vocab_size (e.g. Qwen/DeepSeek padded lm_head)
                    if tid < 0 || (tid as usize) >= self.trie.vocab_size {
                        continue;
                    }
                    if z_steps.len() < K_HORIZONS {
                        z_steps.push(self.slots[sid].committed_z.clone());
                        valid_toks.push(tid);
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

        if let Some(hf) = frontier_hidden {
            if self.hidden_dim > 0 && hf.len() >= self.hidden_dim {
                self.slots[sid].last_h[..self.hidden_dim].copy_from_slice(&hf[..self.hidden_dim]);
                self.slots[sid].has_h = true;
                if !self.slots[sid].ctx_ring.is_empty() {
                    let adp_snap = self.trainer.snapshot_live();
                    let mut u_ctx = [0.0f32; BRIDGE_BOTTLENECK];
                    if adp_snap.project_ctx(&hf[..self.hidden_dim], &mut u_ctx) {
                        let ptr = self.slots[sid].ctx_ptr;
                        let dst = &mut self.slots[sid].ctx_ring[ptr * BRIDGE_BOTTLENECK..(ptr + 1) * BRIDGE_BOTTLENECK];
                        dst.copy_from_slice(&u_ctx);
                        self.slots[sid].ctx_ptr = (ptr + 1) % CTX_BRIDGE_WINDOW;
                        self.slots[sid].ctx_len = (self.slots[sid].ctx_len + 1).min(CTX_BRIDGE_WINDOW);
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
                            if lps[base + j] > mx {
                                mx = lps[base + j];
                            }
                        }
                        let mut sum_e = 0.0f32;
                        let mut ps = Vec::with_capacity(16);
                        for j in 0..16 {
                            let e = (lps[base + j] - mx).exp();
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

            let sample = ReplaySample {
                z_steps,
                target_toks: valid_toks,
                h_raw: prev_h,
                topk_ids: tk_ids_opt,
                topk_probs: tk_probs_opt,
            };
            self.trainer.ingest(sample, frontier_hidden);

            #[cfg(feature = "cuda")]
            if self.cuda_train_enabled {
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
        let k = k_t1.min(K_HORIZONS);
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
        let mut t1_len = if self.enable_tier1 {
            self.slots[sid].propose_tier1(k_t1, &mut t1_full)
        } else {
            0
        };
        if self.enable_tier1 && t1_len == 0 && !self.workspace_tokens.is_empty() {
            t1_len = Self::propose_workspace_tier1(&self.slots[sid].hist, &self.workspace_tokens, k_t1, &mut t1_full);
        }
        // Fast early-exit when Tier-1 has a full-horizon match (>= k tokens, up to k_t1).
        // Longest-suffix most-recent match is already prioritized by propose_tier1(); only use
        // Soft Tier-1 neural disambiguation on short (< k) ambiguous matches.
        if t1_len >= k {
            let take = t1_len.min(k_t1);
            out_drafts[..take].copy_from_slice(&t1_full[..take]);
            let mut k_eff = take;
            if self.enable_episodic_cache {
                for j in 0..k_eff {
                    if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                        if let Some(corr) = self.episodic_cache.lookup(ctx3, out_drafts[j]) {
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
            return k_eff;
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
        let is_cold = self.enable_shadow_cold
            && ((!self.has_warm_adapter && (cur_ema_c < 256 || cur_swaps < 15))
                || self.alpha_ema < 0.25);

        // Shadow-Learn Cold-Start fast bypass: before OpaqueFeatureBridge unlocks (ema < 256) and
        // with no Tier-1 match, return K_eff = 0 immediately (0.00 ms propose, T=1 pure AR speed)
        // while observe() keeps running in shadow mode so AsyncRustTrainer learns at full speed.
        // Skip cold bypass once the slot has >= 256 history tokens (e.g. after Tier-1 deferred stretches).
        if is_cold && t1_len == 0 && cur_ema_c < 256 && self.slots[sid].hist.len() < 256 {
            self.slots[sid].last_draft_k = 0;
            return 0;
        }
        self.flush_pending_neural(sid);

        // Dynamic marginal break-even threshold: scales smoothly with live stream speed
        // (e.g. ~0.24-0.26 at 285 tok/s resident VRAM, 0.15 at 30-50 tok/s RAM-offload).
        #[allow(unused_variables)]
        let live_tok_per_ms = (self.tok_per_round_ema / self.round_ms_ema.max(0.5)).clamp(0.01, 1.0);
        #[allow(unused_variables)]
        let tail_thresh = (live_tok_per_ms * 0.85).clamp(0.15, 0.28);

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
                for j in 0..k_limit {
                    let z_j = &z_effs[j * d_u..(j + 1) * d_u];
                    let (s_j, logit_p) = self.conf_head.score(j, logps[j], z_j);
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
                    for j in 0..k_eff {
                        if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                            if let Some(corr) = self.episodic_cache.lookup(ctx3, out_drafts[j]) {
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
                    l.propose_with_conf(k, h_opt, &t1_buf, t1_pass_len, out_drafts, &mut logps, &mut z_effs);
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
                let mut k_eff = 0usize;
                let mut cum_s = 1.0f32;
                let k_limit = if soft_t1_overrode_0 { 1 } else { k };
                let mut truncated = false;
                for j in 0..k_limit {
                    let z_j = &z_effs[j * d_u..(j + 1) * d_u];
                    let (s_j, logit_p) = self.conf_head.score(j, logps[j], z_j);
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
                    for j in 0..k_eff {
                        if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                            if let Some(corr) = self.episodic_cache.lookup(ctx3, out_drafts[j]) {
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
                self.core.decode_trie_greedy(&z_eff[..d_u], &self.trie, &adapter)
            };
            out_drafts[step] = tok;
            if step + 1 < k {
                self.lookup_embed(tok, &mut x[..d_u]);
                self.core.backbone_step(&x[..d_u], &mut state, &mut z_next[..d_u]);
                z.copy_from_slice(&z_next[..d_u]);
            }
        }
        let mut k_eff = k;
        if self.enable_episodic_cache {
            for j in 0..k_eff {
                if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &out_drafts[..j]) {
                    if let Some(corr) = self.episodic_cache.lookup(ctx3, out_drafts[j]) {
                        out_drafts[j] = corr;
                        k_eff = j + 1;
                        break;
                    }
                }
            }
        }
        self.slots[sid].last_drafts[..k_eff].copy_from_slice(&out_drafts[..k_eff]);
        self.slots[sid].last_draft_k = k_eff;
        k_eff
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
                && ((!self.has_warm_adapter && (cur_ema_c < 256 || cur_swaps < 15))
                    || self.alpha_ema < 0.25);
            let live_tok_per_ms = (self.tok_per_round_ema / self.round_ms_ema.max(0.5)).clamp(0.01, 1.0);
            let tail_thresh = (live_tok_per_ms * 0.85).clamp(0.15, 0.28);

            let mut gpu_b_idx: Vec<usize> = Vec::with_capacity(batch_size);
            let mut gpu_sids: Vec<i32> = Vec::with_capacity(batch_size);
            let mut gpu_h_ptrs: Vec<*const f32> = Vec::with_capacity(batch_size);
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
                if self.enable_tier1 && t1_len == 0 && !self.workspace_tokens.is_empty() {
                    t1_len = Self::propose_workspace_tier1(&self.slots[sid].hist, &self.workspace_tokens, k_t1, &mut t1_full);
                }
                if t1_len >= k {
                    let take = t1_len.min(k_t1);
                    let dst = &mut out_drafts[b * k_max..b * k_max + take];
                    dst.copy_from_slice(&t1_full[..take]);
                    let mut k_eff = take;
                    if self.enable_episodic_cache {
                        for j in 0..k_eff {
                            if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &dst[..j]) {
                                if let Some(corr) = self.episodic_cache.lookup(ctx3, dst[j]) {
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
                if is_cold && t1_len == 0 && cur_ema_c < 256 {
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
                gpu_t1_bufs.extend_from_slice(&t1_buf);
                gpu_t1_lens.push(t1_len as i32);
            }

            let nb = gpu_b_idx.len();
            if nb > 0 {
                let mut raw_drafts = vec![0i32; nb * k];
                let mut raw_logps = vec![0.0f32; nb * k];
                let mut raw_z_effs = vec![0.0f32; nb * k * d_u];
                if let Some(ref mut l) = self.l0 {
                    l.sync_adapter_if_needed(&adapter, cur_swaps);
                    l.propose_batch_with_conf(
                        &gpu_sids,
                        k,
                        &gpu_h_ptrs,
                        &gpu_t1_bufs,
                        &gpu_t1_lens,
                        &mut raw_drafts,
                        &mut raw_logps,
                        &mut raw_z_effs,
                    );
                }

                for gi in 0..nb {
                    let b = gpu_b_idx[gi];
                    let sid = gpu_sids[gi] as usize;
                    let t1_len = gpu_t1_lens[gi] as usize;
                    let t1_slice = &gpu_t1_bufs[gi * K_HORIZONS..(gi + 1) * K_HORIZONS];
                    let dst = &mut out_drafts[b * k_max..b * k_max + k];
                    dst.copy_from_slice(&raw_drafts[gi * k..(gi + 1) * k]);

                    let mut k_eff = 0usize;
                    let mut cum_s = 1.0f32;
                    let mut truncated = false;
                    let mut skipped_cold = false;
                    for j in 0..k {
                        let z_off = (gi * k + j) * d_u;
                        let z_j = &raw_z_effs[z_off..z_off + d_u];
                        let (s_j, logit_p) = self.conf_head.score(j, raw_logps[gi * k + j], z_j);
                        self.slots[sid].last_draft_logit_p[j] = logit_p;
                        self.slots[sid].last_draft_z_eff[j * d_u..(j + 1) * d_u].copy_from_slice(z_j);
                        let is_t1 = j < t1_len && t1_slice[j] >= 0;
                        if j == 0 && is_cold && !is_t1 && s_j < 0.60 {
                            self.slots[sid].last_draft_k = 0;
                            out_k_eff[b] = 0;
                            skipped_cold = true;
                            break;
                        }
                        if j >= 1 && !is_t1 && (cum_s * s_j < tail_thresh) {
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
                        for j in 0..k_eff {
                            if let Some(ctx3) = Self::trailing_3gram(&self.slots[sid].hist, &dst[..j]) {
                                if let Some(corr) = self.episodic_cache.lookup(ctx3, dst[j]) {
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

    fn snapshot_adapter_for_save(&self) -> OnlineAdapter {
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
        live
    }

    fn save_adapter_if_configured(&self) {
        if let Some(ref p) = self.auto_adapter_path {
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
        let (swaps, _, _, _) = self.trainer.stats();
        if swaps > self.last_saved_swaps {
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
}
