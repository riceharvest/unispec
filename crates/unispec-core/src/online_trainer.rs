//! Pure-Rust deterministic manual backward pass + `AdamW` online trainer (`1536 FIFO + 512 Reservoir`)
//! on a dedicated background `std::thread` with double-buffered `Arc` weight swaps.
//! Supports dynamic `ModelDims` (`25M` 6L×512d and `50M` 8L×640d + 384d ByteHead + `every_step_z`).

use half::bf16;
use rayon::prelude::*;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Condvar, Mutex, RwLock,
};
use std::thread::{self, JoinHandle};

use crate::core_1d_s2::{
    matvec, rms_norm, sigmoid, silu, vecmat_add_eye, Core1DS2Weights, ModelDims, OnlineAdapter,
    BRIDGE_BOTTLENECK, BRIDGE_EMA_WARMUP, BRIDGE_LORA_ALPHA, BYTE_LORA_RANK, CTX_BRIDGE_HEADS,
    CTX_BRIDGE_SCALE, CTX_BRIDGE_WINDOW, GEAR2_W2_RANK, K_HORIZONS, MAX_BYTE_HEAD_DIM, MAX_D_U,
};
use crate::vocab_trie::{VocabByteTrie, BYTE_VOCAB, EOT_BYTE};

pub const FIFO_CAP: usize = 1536;
pub const RESERVOIR_CAP: usize = 512;
pub const TOTAL_CAP: usize = FIFO_CAP + RESERVOIR_CAP;
pub const L_TRAIN_MAX: usize = 12;

#[derive(Clone)]
pub struct ReplaySample {
    pub z_steps: Vec<Vec<f32>>,              // len <= K_HORIZONS, each len == d_u
    pub target_toks: Vec<i32>,               // len == z_steps.len(), -1 for invalid
    pub h_raw: Option<Arc<[f32]>>,           // len == hidden_dim (shared zero-copy across FIFO/Reservoir)
    pub h_raw_bf16: Option<Arc<[u16]>>,      // compact BF16 hidden bits (2x RAM cut vs FP32 h_raw)
    pub ctx_window: Option<Arc<[f32]>>,      // flat [clen * BRIDGE_BOTTLENECK], clen <= CTX_BRIDGE_WINDOW
    pub last_x_base: Option<Vec<Vec<f32>>>,  // per-step [d_u] pre-out_norm residual (without w2 LoRA)
    pub last_mlp_act: Option<Vec<Vec<f32>>>, // per-step [mlp_inter] top-layer SwiGLU activation
    pub topk_ids: Option<Vec<Vec<i32>>>,     // [step][k]
    pub topk_probs: Option<Vec<Vec<f32>>>,   // [step][k] (already softmaxed)
    pub tenant_tag: u64,                     // 0 = untagged/single-tenant; non-zero = hashed tenant_id
}

pub struct AdapterGrads {
    pub w_res: Vec<f32>,
    pub byte_lora_a: Vec<f32>,
    pub byte_lora_b: Vec<f32>,
    pub bridge_fc1: Vec<f32>,
    pub bridge_fc2: Vec<f32>,
    pub ctx_bridge_q: Vec<f32>,
    pub ctx_bridge_v: Vec<f32>,
    pub ctx_bridge_o: Vec<f32>,
    pub last_w2_lora_a: Vec<f32>,
    pub last_w2_lora_b: Vec<f32>,
}

impl AdapterGrads {
    pub fn zeros(hidden_dim: usize) -> Self {
        Self::zeros_for(ModelDims::default_25m(), hidden_dim)
    }

    pub fn zeros_for(dims: ModelDims, hidden_dim: usize) -> Self {
        Self {
            w_res: vec![0.0f32; dims.d_u * dims.d_u],
            byte_lora_a: vec![0.0f32; BYTE_LORA_RANK * dims.byte_head_dim],
            byte_lora_b: vec![0.0f32; BYTE_VOCAB * BYTE_LORA_RANK],
            bridge_fc1: vec![0.0f32; BRIDGE_BOTTLENECK * hidden_dim],
            bridge_fc2: vec![0.0f32; K_HORIZONS * dims.d_u * BRIDGE_BOTTLENECK],
            ctx_bridge_q: if hidden_dim > 0 { vec![0.0f32; BRIDGE_BOTTLENECK * dims.d_u] } else { Vec::new() },
            ctx_bridge_v: if hidden_dim > 0 { vec![0.0f32; BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK] } else { Vec::new() },
            ctx_bridge_o: if hidden_dim > 0 { vec![0.0f32; dims.d_u * BRIDGE_BOTTLENECK] } else { Vec::new() },
            last_w2_lora_a: vec![0.0f32; GEAR2_W2_RANK * dims.mlp_inter],
            last_w2_lora_b: vec![0.0f32; dims.d_u * GEAR2_W2_RANK],
        }
    }

    pub fn zero_out(&mut self) {
        self.w_res.fill(0.0);
        self.byte_lora_a.fill(0.0);
        self.byte_lora_b.fill(0.0);
        self.bridge_fc1.fill(0.0);
        self.bridge_fc2.fill(0.0);
        self.ctx_bridge_q.fill(0.0);
        self.ctx_bridge_v.fill(0.0);
        self.ctx_bridge_o.fill(0.0);
        self.last_w2_lora_a.fill(0.0);
        self.last_w2_lora_b.fill(0.0);
    }

    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f32 {
        let mut sq = 0.0f64;
        for v in self
            .w_res
            .iter()
            .chain(self.byte_lora_a.iter())
            .chain(self.byte_lora_b.iter())
            .chain(self.bridge_fc1.iter())
            .chain(self.bridge_fc2.iter())
            .chain(self.ctx_bridge_q.iter())
            .chain(self.ctx_bridge_v.iter())
            .chain(self.ctx_bridge_o.iter())
            .chain(self.last_w2_lora_a.iter())
            .chain(self.last_w2_lora_b.iter())
        {
            let x = *v as f64;
            sq += x * x;
        }
        let norm = sq.sqrt() as f32;
        if norm > max_norm && norm > 1e-12 {
            let s = max_norm / norm;
            for v in &mut self.w_res { *v *= s; }
            for v in &mut self.byte_lora_a { *v *= s; }
            for v in &mut self.byte_lora_b { *v *= s; }
            for v in &mut self.bridge_fc1 { *v *= s; }
            for v in &mut self.bridge_fc2 { *v *= s; }
            for v in &mut self.ctx_bridge_q { *v *= s; }
            for v in &mut self.ctx_bridge_v { *v *= s; }
            for v in &mut self.ctx_bridge_o { *v *= s; }
            for v in &mut self.last_w2_lora_a { *v *= s; }
            for v in &mut self.last_w2_lora_b { *v *= s; }
        }
        norm
    }
}

pub struct AdamWState {
    pub step: u64,
    pub lr: f32,
    pub wd: f32,
    pub m_w_res: Vec<f32>,
    pub v_w_res: Vec<f32>,
    pub m_la: Vec<f32>,
    pub v_la: Vec<f32>,
    pub m_lb: Vec<f32>,
    pub v_lb: Vec<f32>,
    pub m_fc1: Vec<f32>,
    pub v_fc1: Vec<f32>,
    pub m_fc2: Vec<f32>,
    pub v_fc2: Vec<f32>,
    pub m_ctx_q: Vec<f32>,
    pub v_ctx_q: Vec<f32>,
    pub m_ctx_v: Vec<f32>,
    pub v_ctx_v: Vec<f32>,
    pub m_ctx_o: Vec<f32>,
    pub v_ctx_o: Vec<f32>,
    pub m_w2_a: Vec<f32>,
    pub v_w2_a: Vec<f32>,
    pub m_w2_b: Vec<f32>,
    pub v_w2_b: Vec<f32>,
}

impl AdamWState {
    pub fn new(hidden_dim: usize, lr: f32, wd: f32) -> Self {
        Self::new_for(ModelDims::default_25m(), hidden_dim, lr, wd)
    }

    pub fn new_for(dims: ModelDims, hidden_dim: usize, lr: f32, wd: f32) -> Self {
        Self {
            step: 0,
            lr,
            wd,
            m_w_res: vec![0.0; dims.d_u * dims.d_u],
            v_w_res: vec![0.0; dims.d_u * dims.d_u],
            m_la: vec![0.0; BYTE_LORA_RANK * dims.byte_head_dim],
            v_la: vec![0.0; BYTE_LORA_RANK * dims.byte_head_dim],
            m_lb: vec![0.0; BYTE_VOCAB * BYTE_LORA_RANK],
            v_lb: vec![0.0; BYTE_VOCAB * BYTE_LORA_RANK],
            m_fc1: vec![0.0; BRIDGE_BOTTLENECK * hidden_dim],
            v_fc1: vec![0.0; BRIDGE_BOTTLENECK * hidden_dim],
            m_fc2: vec![0.0; K_HORIZONS * dims.d_u * BRIDGE_BOTTLENECK],
            v_fc2: vec![0.0; K_HORIZONS * dims.d_u * BRIDGE_BOTTLENECK],
            m_ctx_q: if hidden_dim > 0 { vec![0.0; BRIDGE_BOTTLENECK * dims.d_u] } else { Vec::new() },
            v_ctx_q: if hidden_dim > 0 { vec![0.0; BRIDGE_BOTTLENECK * dims.d_u] } else { Vec::new() },
            m_ctx_v: if hidden_dim > 0 { vec![0.0; BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK] } else { Vec::new() },
            v_ctx_v: if hidden_dim > 0 { vec![0.0; BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK] } else { Vec::new() },
            m_ctx_o: if hidden_dim > 0 { vec![0.0; dims.d_u * BRIDGE_BOTTLENECK] } else { Vec::new() },
            v_ctx_o: if hidden_dim > 0 { vec![0.0; dims.d_u * BRIDGE_BOTTLENECK] } else { Vec::new() },
            m_w2_a: vec![0.0; GEAR2_W2_RANK * dims.mlp_inter],
            v_w2_a: vec![0.0; GEAR2_W2_RANK * dims.mlp_inter],
            m_w2_b: vec![0.0; dims.d_u * GEAR2_W2_RANK],
            v_w2_b: vec![0.0; dims.d_u * GEAR2_W2_RANK],
        }
    }

    pub fn step_update(&mut self, adapter: &mut OnlineAdapter, grads: &AdapterGrads) {
        self.step += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let lr = self.lr;
        let wd = self.wd;

        let apply = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
            for i in 0..p.len() {
                let gi = g[i];
                let mi = b1 * m[i] + (1.0 - b1) * gi;
                let vi = b2 * v[i] + (1.0 - b2) * gi * gi;
                m[i] = mi;
                v[i] = vi;
                let m_hat = mi / bc1;
                let v_hat = vi / bc2;
                p[i] = p[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
            }
        };

        apply(&mut adapter.w_res, &grads.w_res, &mut self.m_w_res, &mut self.v_w_res);
        apply(&mut adapter.byte_lora_a, &grads.byte_lora_a, &mut self.m_la, &mut self.v_la);
        apply(&mut adapter.byte_lora_b, &grads.byte_lora_b, &mut self.m_lb, &mut self.v_lb);
        if adapter.hidden_dim > 0 {
            if adapter.hidden_dim >= 4096 {
                let hd_in = adapter.hidden_dim;
                adapter
                    .bridge_fc1
                    .par_chunks_exact_mut(hd_in)
                    .zip(grads.bridge_fc1.par_chunks_exact(hd_in))
                    .zip(self.m_fc1.par_chunks_exact_mut(hd_in))
                    .zip(self.v_fc1.par_chunks_exact_mut(hd_in))
                    .for_each(|(((p, g), m), v)| {
                        for i in 0..hd_in {
                            let gi = g[i];
                            let mi = b1 * m[i] + (1.0 - b1) * gi;
                            let vi = b2 * v[i] + (1.0 - b2) * gi * gi;
                            m[i] = mi;
                            v[i] = vi;
                            let m_hat = mi / bc1;
                            let v_hat = vi / bc2;
                            p[i] = p[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
                        }
                    });
            } else {
                apply(&mut adapter.bridge_fc1, &grads.bridge_fc1, &mut self.m_fc1, &mut self.v_fc1);
            }
            apply(&mut adapter.bridge_fc2, &grads.bridge_fc2, &mut self.m_fc2, &mut self.v_fc2);
            if adapter.ctx_bridge_q.len() == self.m_ctx_q.len()
                && adapter.ctx_bridge_v.len() == self.m_ctx_v.len()
                && adapter.ctx_bridge_o.len() == self.m_ctx_o.len()
            {
                apply(&mut adapter.ctx_bridge_q, &grads.ctx_bridge_q, &mut self.m_ctx_q, &mut self.v_ctx_q);
                apply(&mut adapter.ctx_bridge_v, &grads.ctx_bridge_v, &mut self.m_ctx_v, &mut self.v_ctx_v);
                apply(&mut adapter.ctx_bridge_o, &grads.ctx_bridge_o, &mut self.m_ctx_o, &mut self.v_ctx_o);
            }
        }
        if adapter.has_gear2_w2_lora() && adapter.lora_w2_rank == GEAR2_W2_RANK {
            if let (Some(last_a), Some(last_b)) = (adapter.lora_w2_a.last_mut(), adapter.lora_w2_b.last_mut()) {
                if last_a.len() == self.m_w2_a.len() && last_b.len() == self.m_w2_b.len() {
                    apply(last_a, &grads.last_w2_lora_a, &mut self.m_w2_a, &mut self.v_w2_a);
                    apply(last_b, &grads.last_w2_lora_b, &mut self.m_w2_b, &mut self.v_w2_b);
                }
            }
        }
    }
}

/// Exact forward + backward pass for a batch of `ReplaySample`s, returning mean loss and populating `grads`.
pub fn compute_batch_loss_and_grads(
    core: &Core1DS2Weights,
    trie: &VocabByteTrie,
    adapter: &OnlineAdapter,
    batch: &[&ReplaySample],
    grads: &mut AdapterGrads,
) -> f32 {
    grads.zero_out();
    let d_u = core.dims.d_u;
    let hd = core.dims.byte_head_dim;
    let every_step_z = core.dims.every_step_z;

    let mut total_weight = 0.0f32;
    for s in batch {
        for (k, &tid) in s.target_toks.iter().enumerate() {
            if tid >= 0 && k < s.z_steps.len() {
                if let Some(ref tp) = s.topk_probs {
                    if k < tp.len() {
                        for &p in &tp[k] {
                            total_weight += p;
                        }
                        continue;
                    }
                }
                total_weight += 1.0;
            }
        }
    }
    if total_weight <= 1e-9 {
        return 0.0;
    }
    let inv_w = 1.0 / total_weight;
    let b_scale = BRIDGE_LORA_ALPHA / (BRIDGE_BOTTLENECK as f32);
    let can_ctx = adapter.hidden_dim > 0
        && adapter.bridge_ema_count >= BRIDGE_EMA_WARMUP
        && adapter.ctx_bridge_q.len() == BRIDGE_BOTTLENECK * d_u
        && adapter.ctx_bridge_v.len() == BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK
        && adapter.ctx_bridge_o.len() == d_u * BRIDGE_BOTTLENECK;
    let can_gear2 = adapter.has_gear2_w2_lora() && adapter.lora_w2_rank == GEAR2_W2_RANK;
    let inter = core.dims.mlp_inter;
    let ctx_hd = BRIDGE_BOTTLENECK / CTX_BRIDGE_HEADS;
    let inv_sqrt_ctx_hd = 1.0f32 / (ctx_hd as f32).sqrt();

    struct SmallGradAcc {
        loss: f32,
        w_res: Vec<f32>,
        byte_lora_a: Vec<f32>,
        byte_lora_b: Vec<f32>,
        bridge_fc2: Vec<f32>,
        ctx_bridge_q: Vec<f32>,
        ctx_bridge_v: Vec<f32>,
        ctx_bridge_o: Vec<f32>,
        last_w2_lora_a: Vec<f32>,
        last_w2_lora_b: Vec<f32>,
        fc1_outer: Vec<([f32; BRIDGE_BOTTLENECK], Vec<f32>)>,
    }
    let make_acc = || SmallGradAcc {
        loss: 0.0,
        w_res: vec![0.0; d_u * d_u],
        byte_lora_a: vec![0.0; BYTE_LORA_RANK * hd],
        byte_lora_b: vec![0.0; BYTE_VOCAB * BYTE_LORA_RANK],
        bridge_fc2: vec![0.0; K_HORIZONS * d_u * BRIDGE_BOTTLENECK],
        ctx_bridge_q: if adapter.hidden_dim > 0 { vec![0.0; BRIDGE_BOTTLENECK * d_u] } else { Vec::new() },
        ctx_bridge_v: if adapter.hidden_dim > 0 { vec![0.0; BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK] } else { Vec::new() },
        ctx_bridge_o: if adapter.hidden_dim > 0 { vec![0.0; d_u * BRIDGE_BOTTLENECK] } else { Vec::new() },
        last_w2_lora_a: vec![0.0; GEAR2_W2_RANK * inter],
        last_w2_lora_b: vec![0.0; d_u * GEAR2_W2_RANK],
        fc1_outer: Vec::new(),
    };

    let chunk_sz = (batch.len() + 3) / 4;
    let acc_total = batch
        .par_chunks(chunk_sz.max(1))
        .map(|chunk| {
            let mut acc = make_acc();
            let mut hn_buf = vec![0.0f32; adapter.hidden_dim];
            let mut mid_pre = [0.0f32; BRIDGE_BOTTLENECK];
            let mut mid_silu = [0.0f32; BRIDGE_BOTTLENECK];
            let mut d_mid_silu = [0.0f32; BRIDGE_BOTTLENECK];
            let mut deltas = vec![0.0f32; K_HORIZONS * d_u];
            let mut v_all = vec![0.0f32; CTX_BRIDGE_WINDOW * BRIDGE_BOTTLENECK];
            let mut d_v_all = vec![0.0f32; CTX_BRIDGE_WINDOW * BRIDGE_BOTTLENECK];
            for s in chunk {

            let mut has_bridge = false;
            if adapter.hidden_dim > 0 && adapter.bridge_ema_count >= BRIDGE_EMA_WARMUP {
                let norm_ok = if let Some(ref h_raw) = s.h_raw {
                    if h_raw.len() >= adapter.hidden_dim {
                        adapter.normalize_h(h_raw, &mut hn_buf);
                        true
                    } else {
                        false
                    }
                } else if let Some(ref h_bf16) = s.h_raw_bf16 {
                    if h_bf16.len() >= adapter.hidden_dim {
                        adapter.normalize_h_bf16(h_bf16, &mut hn_buf);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if norm_ok {
                    matvec(&adapter.bridge_fc1, &hn_buf, None, BRIDGE_BOTTLENECK, adapter.hidden_dim, &mut mid_pre);
                    for r in 0..BRIDGE_BOTTLENECK {
                        mid_silu[r] = silu(mid_pre[r]);
                    }
                    matvec(&adapter.bridge_fc2, &mid_silu, None, K_HORIZONS * d_u, BRIDGE_BOTTLENECK, &mut deltas);
                    for v in &mut deltas {
                        *v *= b_scale;
                    }
                    d_mid_silu.fill(0.0);
                    has_bridge = true;
                }
            }

            let ctx_slice: Option<&[f32]> = if can_ctx {
                s.ctx_window
                    .as_deref()
                    .filter(|cw| cw.len() >= BRIDGE_BOTTLENECK)
            } else {
                None
            };
            let clen = ctx_slice
                .map(|cw| (cw.len() / BRIDGE_BOTTLENECK).min(CTX_BRIDGE_WINDOW))
                .unwrap_or(0);
            if let Some(cw) = ctx_slice {
                for pos in 0..clen {
                    let k_sl = &cw[pos * BRIDGE_BOTTLENECK..(pos + 1) * BRIDGE_BOTTLENECK];
                    let v_sl = &mut v_all[pos * BRIDGE_BOTTLENECK..(pos + 1) * BRIDGE_BOTTLENECK];
                    matvec(&adapter.ctx_bridge_v, k_sl, None, BRIDGE_BOTTLENECK, BRIDGE_BOTTLENECK, v_sl);
                }
                d_v_all[..clen * BRIDGE_BOTTLENECK].fill(0.0);
            }

            for (k, &tid) in s.target_toks.iter().enumerate() {
                if tid < 0 || k >= s.z_steps.len() {
                    continue;
                }
                let h_idx = k.min(K_HORIZONS - 1);

                let mut has_g2_step = false;
                let mut x_eff_g2 = [0.0f32; MAX_D_U];
                let mut inv_rms_g2 = 1.0f32;
                let mut g2_mid = [0.0f32; GEAR2_W2_RANK];
                let mut z_pre_ctx = [0.0f32; MAX_D_U];
                if can_gear2 {
                    if let (Some(ref xb_all), Some(ref ma_all)) = (&s.last_x_base, &s.last_mlp_act) {
                        if k < xb_all.len() && k < ma_all.len() && xb_all[k].len() >= d_u && ma_all[k].len() >= inter {
                            if let (Some(last_a), Some(last_b)) = (adapter.lora_w2_a.last(), adapter.lora_w2_b.last()) {
                                if last_a.len() == GEAR2_W2_RANK * inter && last_b.len() == d_u * GEAR2_W2_RANK {
                                    let ma = &ma_all[k][..inter];
                                    let xb = &xb_all[k][..d_u];
                                    for r in 0..GEAR2_W2_RANK {
                                        let row = &last_a[r * inter..(r + 1) * inter];
                                        let mut sdot = 0.0f32;
                                        for c in 0..inter {
                                            sdot += row[c] * ma[c];
                                        }
                                        g2_mid[r] = sdot;
                                    }
                                    let g2_sc = adapter.lora_w2_scale;
                                    let mut ss = 0.0f32;
                                    for j in 0..d_u {
                                        let brow = &last_b[j * GEAR2_W2_RANK..(j + 1) * GEAR2_W2_RANK];
                                        let mut dx = 0.0f32;
                                        for r in 0..GEAR2_W2_RANK {
                                            dx += brow[r] * g2_mid[r];
                                        }
                                        let xv = xb[j] + g2_sc * dx;
                                        x_eff_g2[j] = xv;
                                        ss += xv * xv;
                                    }
                                    inv_rms_g2 = 1.0 / (ss / (d_u as f32) + 1e-6).sqrt();
                                    rms_norm(&x_eff_g2[..d_u], Some(&core.out_norm_w), &mut z_pre_ctx[..d_u]);
                                    has_g2_step = true;
                                }
                            }
                        }
                    }
                }
                if !has_g2_step {
                    z_pre_ctx[..d_u].copy_from_slice(&s.z_steps[k][..d_u]);
                }
                if has_bridge {
                    let d_off = h_idx * d_u;
                    for j in 0..d_u {
                        z_pre_ctx[j] += deltas[d_off + j];
                    }
                }

                let mut z_in = [0.0f32; MAX_D_U];
                z_in[..d_u].copy_from_slice(&z_pre_ctx[..d_u]);
                let mut ctx_q = [0.0f32; BRIDGE_BOTTLENECK];
                let mut ctx_attn_w = [[0.0f32; CTX_BRIDGE_WINDOW]; CTX_BRIDGE_HEADS];
                let mut ctx_out = [0.0f32; BRIDGE_BOTTLENECK];
                if let Some(cw) = ctx_slice {
                    matvec(&adapter.ctx_bridge_q, &z_pre_ctx[..d_u], None, BRIDGE_BOTTLENECK, d_u, &mut ctx_q);
                    for h in 0..CTX_BRIDGE_HEADS {
                        let off = h * ctx_hd;
                        let mut mx = f32::NEG_INFINITY;
                        for pos in 0..clen {
                            let k_sl = &cw[pos * BRIDGE_BOTTLENECK + off..pos * BRIDGE_BOTTLENECK + off + ctx_hd];
                            let mut dot = 0.0f32;
                            for j in 0..ctx_hd {
                                dot += ctx_q[off + j] * k_sl[j];
                            }
                            let sc = dot * inv_sqrt_ctx_hd;
                            ctx_attn_w[h][pos] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for pos in 0..clen {
                            let e = (ctx_attn_w[h][pos] - mx).clamp(-80.0, 0.0).exp();
                            ctx_attn_w[h][pos] = e;
                            sum_e += e;
                        }
                        let inv_se = 1.0 / (sum_e + 1e-8);
                        for pos in 0..clen {
                            let w = ctx_attn_w[h][pos] * inv_se;
                            ctx_attn_w[h][pos] = w;
                            let v_sl = &v_all[pos * BRIDGE_BOTTLENECK + off..pos * BRIDGE_BOTTLENECK + off + ctx_hd];
                            for j in 0..ctx_hd {
                                ctx_out[off + j] += w * v_sl[j];
                            }
                        }
                    }
                    let mut ctx_delta = [0.0f32; MAX_D_U];
                    matvec(&adapter.ctx_bridge_o, &ctx_out, None, d_u, BRIDGE_BOTTLENECK, &mut ctx_delta[..d_u]);
                    for j in 0..d_u {
                        z_in[j] += CTX_BRIDGE_SCALE * ctx_delta[j];
                    }
                }
                let mut z_eff = [0.0f32; MAX_D_U];
                vecmat_add_eye(&z_in[..d_u], &adapter.w_res, d_u, &mut z_eff[..d_u]);

                let mut z_proj = [0.0f32; MAX_BYTE_HEAD_DIM];
                matvec(&core.z_to_gru_w, &z_eff[..d_u], None, hd, d_u, &mut z_proj[..hd]);
                let mut h0 = [0.0f32; MAX_BYTE_HEAD_DIM];
                for j in 0..hd {
                    h0[j] = z_proj[j].tanh();
                }

                let mut d_h0 = [0.0f32; MAX_BYTE_HEAD_DIM];
                let mut d_z_proj_extra = [0.0f32; MAX_BYTE_HEAD_DIM];

                let mut targets_buf: Vec<(i32, f32)> = Vec::with_capacity(16);
                if let (Some(ref tids), Some(ref tps)) = (&s.topk_ids, &s.topk_probs) {
                    if k < tids.len() && k < tps.len() {
                        for (&t_m, &p_m) in tids[k].iter().zip(tps[k].iter()) {
                            if t_m >= 0 && p_m > 1e-7 {
                                targets_buf.push((t_m, p_m));
                            }
                        }
                    }
                }
                if targets_buf.is_empty() {
                    targets_buf.push((tid, 1.0));
                }

                for &(t_m, w_m) in &targets_buf {
                    let w_scaled = w_m * inv_w;
                    let (b_slice, b_len_raw) = trie.token_bytes_slice(t_m as usize);
                    let b_len = b_len_raw.min(L_TRAIN_MAX - 1);
                    let seq_len = b_len + 1;

                    let mut h_prevs = [[0.0f32; MAX_BYTE_HEAD_DIM]; L_TRAIN_MAX];
                    let mut h_outs = [[0.0f32; MAX_BYTE_HEAD_DIM]; L_TRAIN_MAX];
                    let mut r_vals = [[0.0f32; MAX_BYTE_HEAD_DIM]; L_TRAIN_MAX];
                    let mut z_vals = [[0.0f32; MAX_BYTE_HEAD_DIM]; L_TRAIN_MAX];
                    let mut n_vals = [[0.0f32; MAX_BYTE_HEAD_DIM]; L_TRAIN_MAX];
                    let mut gh_n_vals = [[0.0f32; MAX_BYTE_HEAD_DIM]; L_TRAIN_MAX];
                    let mut hn_vals = [[0.0f32; MAX_BYTE_HEAD_DIM]; L_TRAIN_MAX];
                    let mut inv_rms_vals = [0.0f32; L_TRAIN_MAX];
                    let mut lora_mids = [[0.0f32; BYTE_LORA_RANK]; L_TRAIN_MAX];
                    let mut probs_all = [[0.0f32; BYTE_VOCAB]; L_TRAIN_MAX];
                    let mut y_targets = [EOT_BYTE; L_TRAIN_MAX];

                    let mut h_cur = [0.0f32; MAX_BYTE_HEAD_DIM];
                    h_cur[..hd].copy_from_slice(&h0[..hd]);
                    let mut b_in = BYTE_VOCAB;
                    for pos in 0..seq_len {
                        h_prevs[pos][..hd].copy_from_slice(&h_cur[..hd]);
                        let emb = &core.sub_byte_emb[b_in * hd..(b_in + 1) * hd];
                        let mut inp = [0.0f32; MAX_BYTE_HEAD_DIM];
                        if every_step_z {
                            for i in 0..hd {
                                inp[i] = emb[i] + z_proj[i];
                            }
                        } else {
                            inp[..hd].copy_from_slice(emb);
                        }
                        let mut gi = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
                        let mut gh = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
                        matvec(&core.byte_gru_w_ih, &inp[..hd], Some(&core.byte_gru_b_ih), 3 * hd, hd, &mut gi[..3 * hd]);
                        matvec(&core.byte_gru_w_hh, &h_cur[..hd], Some(&core.byte_gru_b_hh), 3 * hd, hd, &mut gh[..3 * hd]);
                        for i in 0..hd {
                            let r = sigmoid(gi[i] + gh[i]);
                            let z = sigmoid(gi[hd + i] + gh[hd + i]);
                            let gh_n = gh[2 * hd + i];
                            let n = (gi[2 * hd + i] + r * gh_n).tanh();
                            let h_new = n + z * (h_cur[i] - n);
                            r_vals[pos][i] = r;
                            z_vals[pos][i] = z;
                            n_vals[pos][i] = n;
                            gh_n_vals[pos][i] = gh_n;
                            h_cur[i] = h_new;
                        }
                        h_outs[pos][..hd].copy_from_slice(&h_cur[..hd]);

                        let mut ss = 0.0f32;
                        for &v in &h_cur[..hd] {
                            ss += v * v;
                        }
                        let inv = 1.0 / (ss / (hd as f32) + 1e-6).sqrt();
                        inv_rms_vals[pos] = inv;
                        for i in 0..hd {
                            hn_vals[pos][i] = h_cur[i] * inv * core.byte_norm_w[i];
                        }

                        let mut logits = [0.0f32; BYTE_VOCAB];
                        matvec(&core.byte_head_w, &hn_vals[pos][..hd], Some(&core.byte_head_b), BYTE_VOCAB, hd, &mut logits);
                        matvec(&adapter.byte_lora_a, &hn_vals[pos][..hd], None, BYTE_LORA_RANK, hd, &mut lora_mids[pos]);
                        let mut lora_out = [0.0f32; BYTE_VOCAB];
                        matvec(&adapter.byte_lora_b, &lora_mids[pos], None, BYTE_VOCAB, BYTE_LORA_RANK, &mut lora_out);
                        let mut max_lg = f32::NEG_INFINITY;
                        for i in 0..BYTE_VOCAB {
                            logits[i] += lora_out[i];
                            if logits[i] > max_lg {
                                max_lg = logits[i];
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for i in 0..BYTE_VOCAB {
                            let e = (logits[i] - max_lg).exp();
                            probs_all[pos][i] = e;
                            sum_exp += e;
                        }
                        let inv_se = 1.0 / sum_exp;
                        for i in 0..BYTE_VOCAB {
                            probs_all[pos][i] *= inv_se;
                        }

                        let y_t = if pos < b_len {
                            (b_slice[pos] as usize).min(BYTE_VOCAB - 1)
                        } else {
                            EOT_BYTE
                        };
                        y_targets[pos] = y_t;
                        acc.loss += -probs_all[pos][y_t].max(1e-12).ln() * w_scaled;
                        b_in = if pos < b_len { y_t } else { EOT_BYTE };
                    }

                    let mut d_h_next = [0.0f32; MAX_BYTE_HEAD_DIM];
                    for pos in (0..seq_len).rev() {
                        let y_t = y_targets[pos];
                        let mut d_lg = [0.0f32; BYTE_VOCAB];
                        for i in 0..BYTE_VOCAB {
                            let p = probs_all[pos][i];
                            d_lg[i] = (if i == y_t { p - 1.0 } else { p }) * w_scaled;
                        }

                        let mut d_mid_l = [0.0f32; BYTE_LORA_RANK];
                        for v in 0..BYTE_VOCAB {
                            let dv = d_lg[v];
                            let row_off = v * BYTE_LORA_RANK;
                            for r in 0..BYTE_LORA_RANK {
                                acc.byte_lora_b[row_off + r] += dv * lora_mids[pos][r];
                                d_mid_l[r] += dv * adapter.byte_lora_b[row_off + r];
                            }
                        }

                        let mut d_hn = [0.0f32; MAX_BYTE_HEAD_DIM];
                        for r in 0..BYTE_LORA_RANK {
                            let dr = d_mid_l[r];
                            let row_off = r * hd;
                            for j in 0..hd {
                                acc.byte_lora_a[row_off + j] += dr * hn_vals[pos][j];
                                d_hn[j] += dr * adapter.byte_lora_a[row_off + j];
                            }
                        }
                        for v in 0..BYTE_VOCAB {
                            let dv = d_lg[v];
                            let row_off = v * hd;
                            for j in 0..hd {
                                d_hn[j] += dv * core.byte_head_w[row_off + j];
                            }
                        }

                        let inv = inv_rms_vals[pos];
                        let inv2 = inv * inv;
                        let mut dot_gw_h = 0.0f32;
                        let mut g_w = [0.0f32; MAX_BYTE_HEAD_DIM];
                        for j in 0..hd {
                            g_w[j] = d_hn[j] * core.byte_norm_w[j];
                            dot_gw_h += g_w[j] * h_outs[pos][j];
                        }
                        let mean_term = dot_gw_h * inv2 / (hd as f32);
                        let mut d_h = [0.0f32; MAX_BYTE_HEAD_DIM];
                        for j in 0..hd {
                            d_h[j] = d_h_next[j] + inv * (g_w[j] - h_outs[pos][j] * mean_term);
                        }

                        let mut d_gh = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
                        let mut d_gi = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
                        let mut d_h_prev = [0.0f32; MAX_BYTE_HEAD_DIM];
                        for i in 0..hd {
                            let dh = d_h[i];
                            let r = r_vals[pos][i];
                            let z = z_vals[pos][i];
                            let n = n_vals[pos][i];
                            let hp = h_prevs[pos][i];
                            let ghn = gh_n_vals[pos][i];

                            d_h_prev[i] = dh * z;
                            let d_z = dh * (hp - n);
                            let d_n = dh * (1.0 - z);
                            let d_n_pre = d_n * (1.0 - n * n);
                            let d_r = d_n_pre * ghn;
                            let d_r_pre = d_r * r * (1.0 - r);
                            let d_z_pre = d_z * z * (1.0 - z);

                            d_gh[i] = d_r_pre;
                            d_gh[hd + i] = d_z_pre;
                            d_gh[2 * hd + i] = d_n_pre * r;
                            if every_step_z {
                                d_gi[i] = d_r_pre;
                                d_gi[hd + i] = d_z_pre;
                                d_gi[2 * hd + i] = d_n_pre;
                            }
                        }
                        for o in 0..(3 * hd) {
                            let do_v = d_gh[o];
                            let row_off = o * hd;
                            for j in 0..hd {
                                d_h_prev[j] += do_v * core.byte_gru_w_hh[row_off + j];
                            }
                            if every_step_z {
                                let di_v = d_gi[o];
                                for j in 0..hd {
                                    d_z_proj_extra[j] += di_v * core.byte_gru_w_ih[row_off + j];
                                }
                            }
                        }
                        d_h_next[..hd].copy_from_slice(&d_h_prev[..hd]);
                    }
                    for j in 0..hd {
                        d_h0[j] += d_h_next[j];
                    }
                }

                let mut d_z_proj = [0.0f32; MAX_BYTE_HEAD_DIM];
                for j in 0..hd {
                    d_z_proj[j] = d_h0[j] * (1.0 - h0[j] * h0[j]) + d_z_proj_extra[j];
                }
                let mut d_z_eff = [0.0f32; MAX_D_U];
                for o in 0..hd {
                    let dv = d_z_proj[o];
                    let row_off = o * d_u;
                    for j in 0..d_u {
                        d_z_eff[j] += dv * core.z_to_gru_w[row_off + j];
                    }
                }

                let mut d_z_in = [0.0f32; MAX_D_U];
                d_z_in[..d_u].copy_from_slice(&d_z_eff[..d_u]);
                for i in 0..d_u {
                    let zi = z_in[i];
                    let row_off = i * d_u;
                    let mut ad = 0.0f32;
                    for j in 0..d_u {
                        acc.w_res[row_off + j] += zi * d_z_eff[j];
                        ad += adapter.w_res[row_off + j] * d_z_eff[j];
                    }
                    d_z_in[i] += ad;
                }

                let mut d_z_pre_ctx = [0.0f32; MAX_D_U];
                d_z_pre_ctx[..d_u].copy_from_slice(&d_z_in[..d_u]);
                if let Some(cw) = ctx_slice {
                    let mut d_ctx_out = [0.0f32; BRIDGE_BOTTLENECK];
                    for o in 0..d_u {
                        let do_v = d_z_in[o] * CTX_BRIDGE_SCALE;
                        let row_off = o * BRIDGE_BOTTLENECK;
                        for r in 0..BRIDGE_BOTTLENECK {
                            acc.ctx_bridge_o[row_off + r] += do_v * ctx_out[r];
                            d_ctx_out[r] += do_v * adapter.ctx_bridge_o[row_off + r];
                        }
                    }
                    let mut d_q = [0.0f32; BRIDGE_BOTTLENECK];
                    for h in 0..CTX_BRIDGE_HEADS {
                        let off = h * ctx_hd;
                        let mut d_w = [0.0f32; CTX_BRIDGE_WINDOW];
                        let mut dot_dw_w = 0.0f32;
                        for pos in 0..clen {
                            let w = ctx_attn_w[h][pos];
                            let v_sl = &v_all[pos * BRIDGE_BOTTLENECK + off..pos * BRIDGE_BOTTLENECK + off + ctx_hd];
                            let dv_sl = &mut d_v_all[pos * BRIDGE_BOTTLENECK + off..pos * BRIDGE_BOTTLENECK + off + ctx_hd];
                            let mut sdot = 0.0f32;
                            for j in 0..ctx_hd {
                                sdot += d_ctx_out[off + j] * v_sl[j];
                                dv_sl[j] += d_ctx_out[off + j] * w;
                            }
                            d_w[pos] = sdot;
                            dot_dw_w += sdot * w;
                        }
                        for pos in 0..clen {
                            let d_sc = ctx_attn_w[h][pos] * (d_w[pos] - dot_dw_w) * inv_sqrt_ctx_hd;
                            let k_sl = &cw[pos * BRIDGE_BOTTLENECK + off..pos * BRIDGE_BOTTLENECK + off + ctx_hd];
                            for j in 0..ctx_hd {
                                d_q[off + j] += d_sc * k_sl[j];
                            }
                        }
                    }
                    for r in 0..BRIDGE_BOTTLENECK {
                        let dq_r = d_q[r];
                        let row_off = r * d_u;
                        for j in 0..d_u {
                            acc.ctx_bridge_q[row_off + j] += dq_r * z_pre_ctx[j];
                            d_z_pre_ctx[j] += dq_r * adapter.ctx_bridge_q[row_off + j];
                        }
                    }
                }

                if has_bridge {
                    let h_base = h_idx * d_u;
                    for j in 0..d_u {
                        let dj = d_z_pre_ctx[j] * b_scale;
                        let row_off = (h_base + j) * BRIDGE_BOTTLENECK;
                        for r in 0..BRIDGE_BOTTLENECK {
                            acc.bridge_fc2[row_off + r] += dj * mid_silu[r];
                            d_mid_silu[r] += dj * adapter.bridge_fc2[row_off + r];
                        }
                    }
                }

                if has_g2_step {
                    let inv2 = inv_rms_g2 * inv_rms_g2;
                    let mut dot_gw_x = 0.0f32;
                    let mut g_w = [0.0f32; MAX_D_U];
                    for j in 0..d_u {
                        g_w[j] = d_z_pre_ctx[j] * core.out_norm_w[j];
                        dot_gw_x += g_w[j] * x_eff_g2[j];
                    }
                    let mean_term = dot_gw_x * inv2 / (d_u as f32);
                    let g2_sc = adapter.lora_w2_scale;
                    let mut d_g2_mid = [0.0f32; GEAR2_W2_RANK];
                    if let Some(last_b) = adapter.lora_w2_b.last() {
                        for j in 0..d_u {
                            let d_xj = inv_rms_g2 * (g_w[j] - x_eff_g2[j] * mean_term) * g2_sc;
                            let row_off = j * GEAR2_W2_RANK;
                            for r in 0..GEAR2_W2_RANK {
                                acc.last_w2_lora_b[row_off + r] += d_xj * g2_mid[r];
                                d_g2_mid[r] += d_xj * last_b[row_off + r];
                            }
                        }
                    }
                    if let Some(ref ma_all) = s.last_mlp_act {
                        let ma = &ma_all[k][..inter];
                        for r in 0..GEAR2_W2_RANK {
                            let dr = d_g2_mid[r];
                            if dr != 0.0 {
                                let row_off = r * inter;
                                for c in 0..inter {
                                    acc.last_w2_lora_a[row_off + c] += dr * ma[c];
                                }
                            }
                        }
                    }
                }
            }

            if let Some(cw) = ctx_slice {
                for pos in 0..clen {
                    let k_sl = &cw[pos * BRIDGE_BOTTLENECK..(pos + 1) * BRIDGE_BOTTLENECK];
                    let dv_sl = &d_v_all[pos * BRIDGE_BOTTLENECK..(pos + 1) * BRIDGE_BOTTLENECK];
                    for r in 0..BRIDGE_BOTTLENECK {
                        let dv_r = dv_sl[r];
                        if dv_r != 0.0 {
                            let row_off = r * BRIDGE_BOTTLENECK;
                            for c in 0..BRIDGE_BOTTLENECK {
                                acc.ctx_bridge_v[row_off + c] += dv_r * k_sl[c];
                            }
                        }
                    }
                }
            }

            if has_bridge {
                let mut d_pre_arr = [0.0f32; BRIDGE_BOTTLENECK];
                for r in 0..BRIDGE_BOTTLENECK {
                    let u = mid_pre[r];
                    let sg = sigmoid(u);
                    d_pre_arr[r] = d_mid_silu[r] * (sg * (1.0 + u * (1.0 - sg)));
                }
                acc.fc1_outer.push((d_pre_arr, hn_buf.clone()));
            }
            }
            acc
        })
        .reduce(make_acc, |mut a, b| {
            a.loss += b.loss;
            for (x, y) in a.w_res.iter_mut().zip(b.w_res.iter()) { *x += *y; }
            for (x, y) in a.byte_lora_a.iter_mut().zip(b.byte_lora_a.iter()) { *x += *y; }
            for (x, y) in a.byte_lora_b.iter_mut().zip(b.byte_lora_b.iter()) { *x += *y; }
            for (x, y) in a.bridge_fc2.iter_mut().zip(b.bridge_fc2.iter()) { *x += *y; }
            for (x, y) in a.ctx_bridge_q.iter_mut().zip(b.ctx_bridge_q.iter()) { *x += *y; }
            for (x, y) in a.ctx_bridge_v.iter_mut().zip(b.ctx_bridge_v.iter()) { *x += *y; }
            for (x, y) in a.ctx_bridge_o.iter_mut().zip(b.ctx_bridge_o.iter()) { *x += *y; }
            for (x, y) in a.last_w2_lora_a.iter_mut().zip(b.last_w2_lora_a.iter()) { *x += *y; }
            for (x, y) in a.last_w2_lora_b.iter_mut().zip(b.last_w2_lora_b.iter()) { *x += *y; }
            a.fc1_outer.extend(b.fc1_outer);
            a
        });

    grads.w_res.copy_from_slice(&acc_total.w_res);
    grads.byte_lora_a.copy_from_slice(&acc_total.byte_lora_a);
    grads.byte_lora_b.copy_from_slice(&acc_total.byte_lora_b);
    grads.bridge_fc2.copy_from_slice(&acc_total.bridge_fc2);
    if !grads.ctx_bridge_q.is_empty() {
        grads.ctx_bridge_q.copy_from_slice(&acc_total.ctx_bridge_q);
        grads.ctx_bridge_v.copy_from_slice(&acc_total.ctx_bridge_v);
        grads.ctx_bridge_o.copy_from_slice(&acc_total.ctx_bridge_o);
    }
    grads.last_w2_lora_a.copy_from_slice(&acc_total.last_w2_lora_a);
    grads.last_w2_lora_b.copy_from_slice(&acc_total.last_w2_lora_b);

    // Single cache-optimal parallel pass over rows of bridge_fc1 accumulating all batch outer products
    if !acc_total.fc1_outer.is_empty() && adapter.hidden_dim > 0 {
        let hd_in = adapter.hidden_dim;
        let outers = &acc_total.fc1_outer;
        grads
            .bridge_fc1
            .par_chunks_exact_mut(hd_in)
            .enumerate()
            .for_each(|(r, row)| {
                for (d_pre_arr, hn_buf) in outers {
                    let d_pre = d_pre_arr[r];
                    if d_pre != 0.0 {
                        for d in 0..hd_in {
                            row[d] += d_pre * hn_buf[d];
                        }
                    }
                }
            });
    }

    acc_total.loss
}

struct ReplayRing {
    fifo: Vec<Option<ReplaySample>>,
    reservoir: Vec<Option<ReplaySample>>,
    fifo_ptr: usize,
    res_ptr: usize,
    total_ingested: usize,
    ingests_since_train: usize,
    ema_mu: Vec<f32>,
    ema_var: Vec<f32>,
    ema_count: i64,
}

/// Dedicated background `std::thread` online trainer publishing via atomic `Arc` double-buffer swap,
/// with Last-Known-Good (LKG) poisoning watchdog rollback and per-tenant replay purge support.
pub struct AsyncRustTrainer {
    live_adapter: Arc<RwLock<Arc<OnlineAdapter>>>,
    lkg_adapter: Arc<Mutex<Arc<OnlineAdapter>>>,
    reset_shadow: Arc<AtomicBool>,
    watchdog_rollbacks: Arc<AtomicUsize>,
    ring: Arc<Mutex<ReplayRing>>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    stop: Arc<AtomicBool>,
    swaps_applied: Arc<AtomicUsize>,
    train_steps_done: Arc<AtomicUsize>,
    worker: Option<JoinHandle<()>>,
    train_every: usize,
    min_samples: usize,
}

impl AsyncRustTrainer {
    pub fn new(
        core: Arc<Core1DS2Weights>,
        trie: Arc<VocabByteTrie>,
        initial_adapter: OnlineAdapter,
        async_enabled: bool,
    ) -> Self {
        let dims = core.dims;
        let hidden_dim = initial_adapter.hidden_dim;
        let ema_mu = initial_adapter.bridge_ema_mu.clone();
        let ema_var = initial_adapter.bridge_ema_var.clone();
        let ema_count = initial_adapter.bridge_ema_count;

        let init_arc = Arc::new(initial_adapter.clone());
        let live_adapter = Arc::new(RwLock::new(Arc::clone(&init_arc)));
        let lkg_adapter = Arc::new(Mutex::new(init_arc));
        let reset_shadow = Arc::new(AtomicBool::new(false));
        let watchdog_rollbacks = Arc::new(AtomicUsize::new(0));
        let ring = Arc::new(Mutex::new(ReplayRing {
            fifo: vec![None; FIFO_CAP],
            reservoir: vec![None; RESERVOIR_CAP],
            fifo_ptr: 0,
            res_ptr: 0,
            total_ingested: 0,
            ingests_since_train: 0,
            ema_mu,
            ema_var,
            ema_count,
        }));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let swaps_applied = Arc::new(AtomicUsize::new(0));
        let train_steps_done = Arc::new(AtomicUsize::new(0));

        let worker = if async_enabled {
            let live_c = Arc::clone(&live_adapter);
            let lkg_c = Arc::clone(&lkg_adapter);
            let reset_c = Arc::clone(&reset_shadow);
            let ring_c = Arc::clone(&ring);
            let wake_c = Arc::clone(&wake);
            let stop_c = Arc::clone(&stop);
            let swaps_c = Arc::clone(&swaps_applied);
            let steps_c = Arc::clone(&train_steps_done);
            Some(thread::spawn(move || {
                let n_threads = std::env::var("UNISPEC_TRAIN_THREADS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map(|v| v.clamp(1, 8))
                    .unwrap_or(4);
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .stack_size(16 * 1024 * 1024)
                    .thread_name(|i| format!("unispec-tr-{}", i))
                    .build()
                    .ok();
                let mut shadow = initial_adapter;
                let mut opt = AdamWState::new_for(dims, hidden_dim, 3e-4, 1e-2);
                let mut grads = AdapterGrads::zeros_for(dims, hidden_dim);
                let mut rng: u64 = 0x517CC1B727220A95;
                while !stop_c.load(Ordering::Relaxed) {
                    {
                        let (lock, cv) = &*wake_c;
                        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while !*pending && !stop_c.load(Ordering::Relaxed) {
                            pending = cv.wait(pending).unwrap_or_else(|e| e.into_inner());
                        }
                        *pending = false;
                    }
                    if stop_c.load(Ordering::Relaxed) {
                        break;
                    }
                    if reset_c.swap(false, Ordering::AcqRel) {
                        let lkg_snap = Arc::clone(&lkg_c.lock().unwrap_or_else(|e| e.into_inner()));
                        shadow = (*lkg_snap).clone();
                        opt = AdamWState::new_for(dims, hidden_dim, 3e-4, 1e-2);
                    }
                    let (samples, ema_snap) = {
                        let r = ring_c.lock().unwrap_or_else(|e| e.into_inner());
                        let fv = r.total_ingested.min(FIFO_CAP);
                        let rv = (r.total_ingested / 4).min(RESERVOIR_CAP);
                        if fv < 16 {
                            continue;
                        }
                        let b = 32usize.min(fv);
                        let n_res = (b / 4).min(rv);
                        let n_fifo = b - n_res;
                        let mut out = Vec::with_capacity(b);
                        for _ in 0..n_fifo {
                            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                            let idx = (rng as usize) % fv;
                            if let Some(ref s) = r.fifo[idx] {
                                out.push(s.clone());
                            }
                        }
                        for _ in 0..n_res {
                            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                            let idx = (rng as usize) % rv;
                            if let Some(ref s) = r.reservoir[idx] {
                                out.push(s.clone());
                            }
                        }
                        (out, (r.ema_mu.clone(), r.ema_var.clone(), r.ema_count))
                    };
                    if samples.is_empty() {
                        continue;
                    }
                    shadow.bridge_ema_mu = ema_snap.0;
                    shadow.bridge_ema_var = ema_snap.1;
                    shadow.bridge_ema_count = ema_snap.2;
                    let refs: Vec<&ReplaySample> = samples.iter().collect();
                    let n_steps = std::env::var("UNISPEC_TRAIN_STEPS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .map(|v| v.clamp(1, 8))
                        .unwrap_or(2);
                    let mut run_steps = || {
                        for _ in 0..n_steps {
                            let _ = compute_batch_loss_and_grads(&core, &trie, &shadow, &refs, &mut grads);
                            grads.clip_grad_norm(1.0);
                            opt.step_update(&mut shadow, &grads);
                            steps_c.fetch_add(1, Ordering::Relaxed);
                        }
                    };
                    if let Some(ref p) = pool {
                        p.install(run_steps);
                    } else {
                        run_steps();
                    }
                    if reset_c.load(Ordering::Acquire) {
                        // A poisoning watchdog rollback occurred mid-step: discard this update!
                        continue;
                    }
                    if shadow.is_finite() {
                        let published = Arc::new(shadow.clone());
                        let mut guard = live_c.write().unwrap_or_else(|e| e.into_inner());
                        *guard = published;
                        swaps_c.fetch_add(1, Ordering::Relaxed);
                    } else {
                        // Watchdog rollback: revert non-finite shadow weights to last-known-good live adapter
                        let guard = live_c.read().unwrap_or_else(|e| e.into_inner());
                        shadow = (**guard).clone();
                        opt = AdamWState::new_for(dims, hidden_dim, 3e-4, 1e-2);
                    }
                }
            }))
        } else {
            None
        };

        Self {
            live_adapter,
            lkg_adapter,
            reset_shadow,
            watchdog_rollbacks,
            ring,
            wake,
            stop,
            swaps_applied,
            train_steps_done,
            worker,
            train_every: std::env::var("UNISPEC_TRAIN_EVERY")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(4, 64))
                .unwrap_or(16),
            min_samples: 16,
        }
    }

    pub fn snapshot_live(&self) -> Arc<OnlineAdapter> {
        Arc::clone(&self.live_adapter.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn replace_live_adapter(&self, adapter: OnlineAdapter) {
        {
            let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            r.ema_mu = adapter.bridge_ema_mu.clone();
            r.ema_var = adapter.bridge_ema_var.clone();
            r.ema_count = adapter.bridge_ema_count;
        }
        let arc = Arc::new(adapter);
        {
            let mut guard = self.live_adapter.write().unwrap_or_else(|e| e.into_inner());
            *guard = Arc::clone(&arc);
        }
        if arc.is_finite() {
            let mut lkg = self.lkg_adapter.lock().unwrap_or_else(|e| e.into_inner());
            *lkg = arc;
        }
    }

    /// Promote the current finite live adapter as Last-Known-Good (LKG) when acceptance is healthy.
    pub fn update_lkg(&self) {
        let cur = self.snapshot_live();
        if cur.is_finite() {
            let mut lkg = self.lkg_adapter.lock().unwrap_or_else(|e| e.into_inner());
            *lkg = cur;
        }
    }

    /// Live poisoning watchdog rollback: atomically restore `live_adapter` to `lkg_adapter`,
    /// flush recent poisoned FIFO entries, and signal background worker to reset shadow + AdamW moments.
    pub fn rollback_to_lkg(&self) -> bool {
        let lkg_snap = Arc::clone(&self.lkg_adapter.lock().unwrap_or_else(|e| e.into_inner()));
        self.reset_shadow.store(true, Ordering::Release);
        {
            let mut guard = self.live_adapter.write().unwrap_or_else(|e| e.into_inner());
            *guard = lkg_snap;
        }
        {
            let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            for slot in &mut r.fifo {
                *slot = None;
            }
            r.ingests_since_train = 0;
        }
        self.swaps_applied.fetch_add(1, Ordering::Relaxed);
        self.watchdog_rollbacks.fetch_add(1, Ordering::Relaxed);
        true
    }

    pub fn watchdog_rollbacks(&self) -> usize {
        self.watchdog_rollbacks.load(Ordering::Relaxed)
    }

    /// Purge all replay samples tagged with `tenant_tag` (non-zero) from both FIFO and Reservoir.
    pub fn purge_tenant(&self, tenant_tag: u64) -> usize {
        if tenant_tag == 0 {
            return 0;
        }
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0usize;
        for slot in &mut r.fifo {
            if slot.as_ref().map(|s| s.tenant_tag == tenant_tag).unwrap_or(false) {
                *slot = None;
                removed += 1;
            }
        }
        for slot in &mut r.reservoir {
            if slot.as_ref().map(|s| s.tenant_tag == tenant_tag).unwrap_or(false) {
                *slot = None;
                removed += 1;
            }
        }
        removed
    }

    pub fn update_ema_only(&self, h_row: &[f32]) {
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let d = r.ema_mu.len();
        if d > 0 && h_row.len() >= d {
            let m = if r.ema_count >= 50 {
                0.02f32
            } else {
                (1.0 / ((r.ema_count + 1) as f32)).min(1.0)
            };
            for i in 0..d {
                let v = if h_row[i].is_finite() { h_row[i].clamp(-1e4, 1e4) } else { 0.0 };
                let mu_new = r.ema_mu[i] * (1.0 - m) + v * m;
                let diff = v - mu_new;
                r.ema_mu[i] = mu_new;
                r.ema_var[i] = r.ema_var[i] * (1.0 - m) + (diff * diff) * m;
            }
            r.ema_count += 1;
        }
    }

    /// Compact BF16 variant of `update_ema_only` (zero intermediate FP32 allocation).
    pub fn update_ema_only_bf16(&self, h_row_bf16: &[u16]) {
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let d = r.ema_mu.len();
        if d > 0 && h_row_bf16.len() >= d {
            let m = if r.ema_count >= 50 {
                0.02f32
            } else {
                (1.0 / ((r.ema_count + 1) as f32)).min(1.0)
            };
            for i in 0..d {
                let raw = bf16::from_bits(h_row_bf16[i]).to_f32();
                let v = if raw.is_finite() { raw.clamp(-1e4, 1e4) } else { 0.0 };
                let mu_new = r.ema_mu[i] * (1.0 - m) + v * m;
                let diff = v - mu_new;
                r.ema_mu[i] = mu_new;
                r.ema_var[i] = r.ema_var[i] * (1.0 - m) + (diff * diff) * m;
            }
            r.ema_count += 1;
        }
    }

    pub fn ingest(&self, sample: ReplaySample, h_frontier: Option<&[f32]>) {
        let should_wake = {
            let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            let fp = r.fifo_ptr % FIFO_CAP;
            r.fifo[fp] = Some(sample.clone());
            r.fifo_ptr += 1;
            if r.total_ingested % 4 == 0 {
                let rp = r.res_ptr % RESERVOIR_CAP;
                r.reservoir[rp] = Some(sample);
                r.res_ptr += 1;
            }
            r.total_ingested += 1;
            r.ingests_since_train += 1;

            if let Some(hf) = h_frontier {
                let d = r.ema_mu.len();
                if d > 0 && hf.len() >= d {
                    let m = if r.ema_count >= 50 {
                        0.02f32
                    } else {
                        (1.0 / ((r.ema_count + 1) as f32)).min(1.0)
                    };
                    for i in 0..d {
                        let v = if hf[i].is_finite() { hf[i].clamp(-1e4, 1e4) } else { 0.0 };
                        let mu_new = r.ema_mu[i] * (1.0 - m) + v * m;
                        let diff = v - mu_new;
                        r.ema_mu[i] = mu_new;
                        r.ema_var[i] = r.ema_var[i] * (1.0 - m) + (diff * diff) * m;
                    }
                    r.ema_count += 1;
                }
            }

            if self.worker.is_some()
                && r.total_ingested >= self.min_samples
                && r.ingests_since_train >= self.train_every
            {
                r.ingests_since_train = 0;
                true
            } else {
                false
            }
        };
        if should_wake {
            let (lock, cv) = &*self.wake;
            if let Ok(mut pending) = lock.lock() {
                *pending = true;
                cv.notify_one();
            }
        }
    }

    pub fn stats(&self) -> (usize, usize, i64, usize) {
        let r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        (
            self.swaps_applied.load(Ordering::Relaxed),
            self.train_steps_done.load(Ordering::Relaxed),
            r.ema_count,
            r.total_ingested,
        )
    }

    pub fn record_external_cuda_stats(&self, swaps: usize, steps: usize) {
        self.swaps_applied.store(swaps, Ordering::Relaxed);
        self.train_steps_done.store(steps, Ordering::Relaxed);
    }

    pub fn ema_snapshot(&self) -> (Vec<f32>, Vec<f32>, i64) {
        let r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        (r.ema_mu.clone(), r.ema_var.clone(), r.ema_count)
    }

    /// Sample a `B=32` (75% FIFO + 25% Reservoir) mini-batch with adaptive plateau pacing (`16 -> 128`).
    pub fn try_pop_cuda_batch_paced(
        &self,
        rng: &mut u64,
        train_every_override: usize,
    ) -> Option<(Vec<ReplaySample>, Vec<f32>, Vec<f32>, i64)> {
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let fv = r.total_ingested.min(FIFO_CAP);
        let eff_every = train_every_override.max(self.train_every);
        if fv < self.min_samples || r.ingests_since_train < eff_every {
            return None;
        }
        r.ingests_since_train = 0;
        let rv = (r.total_ingested / 4).min(RESERVOIR_CAP);
        let b = 32usize.min(fv);
        let n_res = (b / 4).min(rv);
        let n_fifo = b - n_res;
        let mut out = Vec::with_capacity(b);
        for _ in 0..n_fifo {
            *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
            let idx = (*rng as usize) % fv;
            if let Some(ref s) = r.fifo[idx] {
                out.push(s.clone());
            }
        }
        for _ in 0..n_res {
            *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
            let idx = (*rng as usize) % rv;
            if let Some(ref s) = r.reservoir[idx] {
                out.push(s.clone());
            }
        }
        Some((out, r.ema_mu.clone(), r.ema_var.clone(), r.ema_count))
    }
}

impl Drop for AsyncRustTrainer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let (lock, cv) = &*self.wake;
        if let Ok(mut pending) = lock.lock() {
            *pending = true;
            cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
