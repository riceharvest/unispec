//! Pure-Rust deterministic manual backward pass + `AdamW` online trainer (`1536 FIFO + 512 Reservoir`)
//! on a dedicated background `std::thread` with double-buffered `Arc` weight swaps.
//! Supports dynamic `ModelDims` (`25M` 6L×512d and `50M` 8L×640d + 384d ByteHead + `every_step_z`).

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Condvar, Mutex, RwLock,
};
use std::thread::{self, JoinHandle};

use crate::core_1d_s2::{
    matvec, sigmoid, silu, vecmat_add_eye, Core1DS2Weights, ModelDims, OnlineAdapter,
    BRIDGE_BOTTLENECK, BRIDGE_EMA_WARMUP, BRIDGE_LORA_ALPHA, BYTE_LORA_RANK, K_HORIZONS,
    MAX_BYTE_HEAD_DIM, MAX_D_U,
};
use crate::vocab_trie::{VocabByteTrie, BYTE_VOCAB, EOT_BYTE};

pub const FIFO_CAP: usize = 1536;
pub const RESERVOIR_CAP: usize = 512;
pub const TOTAL_CAP: usize = FIFO_CAP + RESERVOIR_CAP;
pub const L_TRAIN_MAX: usize = 12;

#[derive(Clone)]
pub struct ReplaySample {
    pub z_steps: Vec<Vec<f32>>,           // len <= K_HORIZONS, each len == d_u
    pub target_toks: Vec<i32>,            // len == z_steps.len(), -1 for invalid
    pub h_raw: Option<Vec<f32>>,          // len == hidden_dim
    pub topk_ids: Option<Vec<Vec<i32>>>,  // [step][k]
    pub topk_probs: Option<Vec<Vec<f32>>>,// [step][k] (already softmaxed)
}

pub struct AdapterGrads {
    pub w_res: Vec<f32>,
    pub byte_lora_a: Vec<f32>,
    pub byte_lora_b: Vec<f32>,
    pub bridge_fc1: Vec<f32>,
    pub bridge_fc2: Vec<f32>,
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
        }
    }

    pub fn zero_out(&mut self) {
        self.w_res.fill(0.0);
        self.byte_lora_a.fill(0.0);
        self.byte_lora_b.fill(0.0);
        self.bridge_fc1.fill(0.0);
        self.bridge_fc2.fill(0.0);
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
            apply(&mut adapter.bridge_fc1, &grads.bridge_fc1, &mut self.m_fc1, &mut self.v_fc1);
            apply(&mut adapter.bridge_fc2, &grads.bridge_fc2, &mut self.m_fc2, &mut self.v_fc2);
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
    let mut total_loss = 0.0f32;
    let b_scale = BRIDGE_LORA_ALPHA / (BRIDGE_BOTTLENECK as f32);

    // Scratch buffers reused across samples
    let mut hn_buf = vec![0.0f32; adapter.hidden_dim];
    let mut mid_pre = [0.0f32; BRIDGE_BOTTLENECK];
    let mut mid_silu = [0.0f32; BRIDGE_BOTTLENECK];
    let mut d_mid_silu = [0.0f32; BRIDGE_BOTTLENECK];
    let mut deltas = vec![0.0f32; K_HORIZONS * d_u];

    for s in batch {
        let mut has_bridge = false;
        if adapter.hidden_dim > 0 && adapter.bridge_ema_count >= BRIDGE_EMA_WARMUP {
            if let Some(ref h_raw) = s.h_raw {
                if h_raw.len() >= adapter.hidden_dim {
                    adapter.normalize_h(h_raw, &mut hn_buf);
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
        }

        for (k, &tid) in s.target_toks.iter().enumerate() {
            if tid < 0 || k >= s.z_steps.len() {
                continue;
            }
            let h_idx = k.min(K_HORIZONS - 1);
            let mut z_in = [0.0f32; MAX_D_U];
            z_in[..d_u].copy_from_slice(&s.z_steps[k][..d_u]);
            if has_bridge {
                let d_off = h_idx * d_u;
                for j in 0..d_u {
                    z_in[j] += deltas[d_off + j];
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

            // Build target list: either top-k Soft-KL or single hard token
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
                let seq_len = b_len + 1; // bytes + EOT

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

                    // RMSNorm
                    let mut ss = 0.0f32;
                    for &v in &h_cur[..hd] {
                        ss += v * v;
                    }
                    let inv = 1.0 / (ss / (hd as f32) + 1e-6).sqrt();
                    inv_rms_vals[pos] = inv;
                    for i in 0..hd {
                        hn_vals[pos][i] = h_cur[i] * inv * core.byte_norm_w[i];
                    }

                    // Head + LoRA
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
                    total_loss += -probs_all[pos][y_t].max(1e-12).ln() * w_scaled;
                    b_in = if pos < b_len { y_t } else { EOT_BYTE };
                }

                // Exact reverse-mode BPTT through byte_head + byte_lora + byte_norm + byte_gru
                let mut d_h_next = [0.0f32; MAX_BYTE_HEAD_DIM];
                for pos in (0..seq_len).rev() {
                    let y_t = y_targets[pos];
                    let mut d_lg = [0.0f32; BYTE_VOCAB];
                    for i in 0..BYTE_VOCAB {
                        let p = probs_all[pos][i];
                        d_lg[i] = (if i == y_t { p - 1.0 } else { p }) * w_scaled;
                    }

                    // byte_lora_b grad & d_lora_mid
                    let mut d_mid_l = [0.0f32; BYTE_LORA_RANK];
                    for v in 0..BYTE_VOCAB {
                        let dv = d_lg[v];
                        let row_off = v * BYTE_LORA_RANK;
                        for r in 0..BYTE_LORA_RANK {
                            grads.byte_lora_b[row_off + r] += dv * lora_mids[pos][r];
                            d_mid_l[r] += dv * adapter.byte_lora_b[row_off + r];
                        }
                    }

                    // byte_lora_a grad & d_hn
                    let mut d_hn = [0.0f32; MAX_BYTE_HEAD_DIM];
                    for r in 0..BYTE_LORA_RANK {
                        let dr = d_mid_l[r];
                        let row_off = r * hd;
                        for j in 0..hd {
                            grads.byte_lora_a[row_off + j] += dr * hn_vals[pos][j];
                            d_hn[j] += dr * adapter.byte_lora_a[row_off + j];
                        }
                    }
                    // Frozen byte_head_w^T @ d_lg -> d_hn
                    for v in 0..BYTE_VOCAB {
                        let dv = d_lg[v];
                        let row_off = v * hd;
                        for j in 0..hd {
                            d_hn[j] += dv * core.byte_head_w[row_off + j];
                        }
                    }

                    // RMSNorm backward -> d_h_cur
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

                    // GRUCell backward -> d_h_prev (+ d_z_proj_extra if every_step_z)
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

            // Backprop h0 = tanh(z_proj) + optional every_step_z residual into z_proj = z_to_gru_w @ z_eff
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

            // Backprop z_eff = z_in @ (I + w_res)
            let mut d_z_in = [0.0f32; MAX_D_U];
            d_z_in[..d_u].copy_from_slice(&d_z_eff[..d_u]);
            for i in 0..d_u {
                let zi = z_in[i];
                let row_off = i * d_u;
                let mut acc = 0.0f32;
                for j in 0..d_u {
                    grads.w_res[row_off + j] += zi * d_z_eff[j];
                    acc += adapter.w_res[row_off + j] * d_z_eff[j];
                }
                d_z_in[i] += acc;
            }

            // Backprop into bridge_fc2 for horizon h_idx
            if has_bridge {
                let h_base = h_idx * d_u;
                for j in 0..d_u {
                    let dj = d_z_in[j] * b_scale;
                    let row_off = (h_base + j) * BRIDGE_BOTTLENECK;
                    for r in 0..BRIDGE_BOTTLENECK {
                        grads.bridge_fc2[row_off + r] += dj * mid_silu[r];
                        d_mid_silu[r] += dj * adapter.bridge_fc2[row_off + r];
                    }
                }
            }
        }

        // Backprop into bridge_fc1 once per sample
        if has_bridge {
            for r in 0..BRIDGE_BOTTLENECK {
                let u = mid_pre[r];
                let sg = sigmoid(u);
                let d_pre = d_mid_silu[r] * (sg * (1.0 + u * (1.0 - sg)));
                let row_off = r * adapter.hidden_dim;
                for d in 0..adapter.hidden_dim {
                    grads.bridge_fc1[row_off + d] += d_pre * hn_buf[d];
                }
            }
        }
    }

    total_loss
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

/// Dedicated background `std::thread` online trainer publishing via atomic `Arc` double-buffer swap.
pub struct AsyncRustTrainer {
    live_adapter: Arc<RwLock<Arc<OnlineAdapter>>>,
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

        let live_adapter = Arc::new(RwLock::new(Arc::new(initial_adapter.clone())));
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
            let ring_c = Arc::clone(&ring);
            let wake_c = Arc::clone(&wake);
            let stop_c = Arc::clone(&stop);
            let swaps_c = Arc::clone(&swaps_applied);
            let steps_c = Arc::clone(&train_steps_done);
            Some(thread::spawn(move || {
                let mut shadow = initial_adapter;
                let mut opt = AdamWState::new_for(dims, hidden_dim, 3e-4, 1e-2);
                let mut grads = AdapterGrads::zeros_for(dims, hidden_dim);
                let mut rng: u64 = 0x517CC1B727220A95;
                while !stop_c.load(Ordering::Relaxed) {
                    {
                        let (lock, cv) = &*wake_c;
                        let mut pending = lock.lock().unwrap();
                        while !*pending && !stop_c.load(Ordering::Relaxed) {
                            pending = cv.wait(pending).unwrap();
                        }
                        *pending = false;
                    }
                    if stop_c.load(Ordering::Relaxed) {
                        break;
                    }
                    let (samples, ema_snap) = {
                        let r = ring_c.lock().unwrap();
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
                    for _ in 0..2 {
                        let _ = compute_batch_loss_and_grads(&core, &trie, &shadow, &refs, &mut grads);
                        grads.clip_grad_norm(1.0);
                        opt.step_update(&mut shadow, &grads);
                        steps_c.fetch_add(1, Ordering::Relaxed);
                    }
                    if shadow.is_finite() {
                        let published = Arc::new(shadow.clone());
                        if let Ok(mut guard) = live_c.write() {
                            *guard = published;
                        }
                        swaps_c.fetch_add(1, Ordering::Relaxed);
                    } else if let Ok(guard) = live_c.read() {
                        // Watchdog rollback: revert non-finite shadow weights to last-known-good live adapter
                        shadow = (**guard).clone();
                    }
                }
            }))
        } else {
            None
        };

        Self {
            live_adapter,
            ring,
            wake,
            stop,
            swaps_applied,
            train_steps_done,
            worker,
            train_every: 16,
            min_samples: 16,
        }
    }

    pub fn snapshot_live(&self) -> Arc<OnlineAdapter> {
        Arc::clone(&self.live_adapter.read().unwrap())
    }

    pub fn replace_live_adapter(&self, adapter: OnlineAdapter) {
        {
            let mut r = self.ring.lock().unwrap();
            r.ema_mu = adapter.bridge_ema_mu.clone();
            r.ema_var = adapter.bridge_ema_var.clone();
            r.ema_count = adapter.bridge_ema_count;
        }
        if let Ok(mut guard) = self.live_adapter.write() {
            *guard = Arc::new(adapter);
        }
    }

    pub fn ingest(&self, sample: ReplaySample, h_frontier: Option<&[f32]>) {
        let should_wake = {
            let mut r = self.ring.lock().unwrap();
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
        let r = self.ring.lock().unwrap();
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
        let r = self.ring.lock().unwrap();
        (r.ema_mu.clone(), r.ema_var.clone(), r.ema_count)
    }

    /// Sample a `B=32` (75% FIFO + 25% Reservoir) mini-batch with adaptive plateau pacing (`16 -> 128`).
    pub fn try_pop_cuda_batch_paced(
        &self,
        rng: &mut u64,
        train_every_override: usize,
    ) -> Option<(Vec<ReplaySample>, Vec<f32>, Vec<f32>, i64)> {
        let mut r = self.ring.lock().unwrap();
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
