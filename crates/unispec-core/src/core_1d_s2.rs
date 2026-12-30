//! Native Rust `Core1DS2` (dynamic `n_layers × d_u` flat recurrent backbone, supporting both
//! `25M` `6L × 512d` and `50M` `8L × 640d + 384d ByteHead + every_step_z` checkpoints directly).
//!
//! Zero Python / PyTorch runtime dependency, bit-aligned with `python/unispec/runtime/core_1d_s2.py`.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};

use crate::vocab_trie::{
    VocabByteTrie, BYTE_VOCAB, CANONICAL_EOS_SENTINEL, EOS_BYTE, EOT_BYTE,
};

// Default 25M constants (kept for legacy tests/defaults)
pub const D_U: usize = 512;
pub const N_LAYERS: usize = 6;
pub const MLP_INTER: usize = D_U * 3; // 1536
pub const BYTE_HEAD_DIM: usize = 256;

// Stack-buffer upper bounds for zero-allocation hot CPU loops (supports up to 1024d / 512d byte head)
pub const MAX_D_U: usize = 1024;
pub const MAX_MLP_INTER: usize = 3072;
pub const MAX_BYTE_HEAD_DIM: usize = 512;

pub const BYTE_LORA_RANK: usize = 32;
pub const GEAR2_W2_RANK: usize = 8;
pub const GEAR2_W2_SCALE: f32 = 0.5;
pub const K_HORIZONS: usize = 5;
pub const BRIDGE_BOTTLENECK: usize = 256;
pub const BRIDGE_LORA_ALPHA: f32 = 16.0;
pub const BRIDGE_EMA_WARMUP: i64 = 64;
pub const BRIDGE_EMA_MOMENTUM: f32 = 0.02;
pub const MAX_TOKEN_BYTES: usize = 16;

/// Runtime model geometry inferred directly from `model.safetensors` (+ optional `config.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDims {
    pub d_u: usize,
    pub n_layers: usize,
    pub mlp_inter: usize,
    pub byte_head_dim: usize,
    pub every_step_z: bool,
}

impl ModelDims {
    pub const fn default_25m() -> Self {
        Self {
            d_u: D_U,
            n_layers: N_LAYERS,
            mlp_inter: MLP_INTER,
            byte_head_dim: BYTE_HEAD_DIM,
            every_step_z: false,
        }
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn rms_norm(x: &[f32], weight: Option<&[f32]>, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f32) + 1e-6).sqrt();
    if let Some(w) = weight {
        for i in 0..n {
            out[i] = x[i] * inv * w[i];
        }
    } else {
        for i in 0..n {
            out[i] = x[i] * inv;
        }
    }
}

/// Fast row-major matrix-vector multiply `out[o] = dot(w[o, :], x) + bias[o]`.
#[inline]
pub fn matvec(
    w: &[f32],
    x: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) {
    if out_dim >= 64 && out_dim.saturating_mul(in_dim) >= 1_048_576 {
        out[..out_dim].par_iter_mut().enumerate().for_each(|(o, dst)| {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut i = 0;
            let n4 = in_dim & !3;
            while i < n4 {
                acc0 += row[i] * x[i];
                acc1 += row[i + 1] * x[i + 1];
                acc2 += row[i + 2] * x[i + 2];
                acc3 += row[i + 3] * x[i + 3];
                i += 4;
            }
            let mut sum = (acc0 + acc1) + (acc2 + acc3);
            while i < in_dim {
                sum += row[i] * x[i];
                i += 1;
            }
            if let Some(b) = bias {
                sum += b[o];
            }
            *dst = sum;
        });
    } else {
        for o in 0..out_dim {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut i = 0;
            let n4 = in_dim & !3;
            while i < n4 {
                acc0 += row[i] * x[i];
                acc1 += row[i + 1] * x[i + 1];
                acc2 += row[i + 2] * x[i + 2];
                acc3 += row[i + 3] * x[i + 3];
                i += 4;
            }
            let mut sum = (acc0 + acc1) + (acc2 + acc3);
            while i < in_dim {
                sum += row[i] * x[i];
                i += 1;
            }
            if let Some(b) = bias {
                sum += b[o];
            }
            out[o] = sum;
        }
    }
}

/// `out[j] = sum_i x[i] * m[i * d + j]` (for `z_eff = z @ (I + w_res)`).
#[inline]
pub fn vecmat_add_eye(x: &[f32], w_res: &[f32], d: usize, out: &mut [f32]) {
    for j in 0..d {
        out[j] = x[j];
    }
    for i in 0..d {
        let xi = x[i];
        if xi == 0.0 {
            continue;
        }
        let row = &w_res[i * d..(i + 1) * d];
        for j in 0..d {
            out[j] += xi * row[j];
        }
    }
}

fn read_tensor_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, String> {
    let view = st
        .tensor(name)
        .map_err(|e| format!("missing tensor '{}': {}", name, e))?;
    let data = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        Dtype::F16 => Ok(data
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        other => Err(format!("unsupported dtype {:?} for tensor '{}'", other, name)),
    }
}

fn read_tensor_i64(st: &SafeTensors<'_>, name: &str) -> Result<Vec<i64>, String> {
    let view = st
        .tensor(name)
        .map_err(|e| format!("missing tensor '{}': {}", name, e))?;
    let data = view.data();
    match view.dtype() {
        Dtype::I64 => Ok(data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect()),
        Dtype::I32 => Ok(data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .collect()),
        other => Err(format!("unsupported int dtype {:?} for tensor '{}'", other, name)),
    }
}

fn read_every_step_z_from_sibling_config(safetensors_path: &Path) -> Option<bool> {
    let cfg_path = safetensors_path.parent()?.join("config.json");
    let text = std::fs::read_to_string(cfg_path).ok()?;
    let idx = text.find("\"every_step_z\"")?;
    let rest = &text[idx + "\"every_step_z\"".len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    if val.starts_with("true") {
        Some(true)
    } else if val.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub struct ByteEncoderWeights {
    pub d_u: usize,
    pub byte_emb: Vec<f32>, // [259, d_u]
    pub pos_emb: Vec<f32>,  // [16, d_u]
    pub conv_w: Vec<f32>,   // [d_u, d_u/4, 3] (groups=4)
    pub norm_w: Vec<f32>,   // [d_u]
    pub proj_w: Vec<f32>,   // [d_u, d_u]
}

impl ByteEncoderWeights {
    pub fn encode_single(&self, raw: &[u8], out: &mut [f32]) {
        let d_u = self.d_u;
        let mut ids = [BYTE_VOCAB; MAX_TOKEN_BYTES];
        let len: usize;
        if raw == CANONICAL_EOS_SENTINEL {
            ids[0] = EOS_BYTE;
            len = 1;
        } else if raw.is_empty() {
            len = 1;
        } else {
            len = raw.len().min(MAX_TOKEN_BYTES);
            for j in 0..len {
                ids[j] = raw[j] as usize;
            }
        }

        // x[t, c] = byte_emb[ids[t], c] + pos_emb[t, c] for t < len
        let mut x = vec![0.0f32; len * d_u];
        for t in 0..len {
            let b_off = ids[t] * d_u;
            let p_off = t * d_u;
            let dst = &mut x[t * d_u..(t + 1) * d_u];
            for c in 0..d_u {
                dst[c] = self.byte_emb[b_off + c] + self.pos_emb[p_off + c];
            }
        }

        // Conv1d(d_u, d_u, k=3, pad=1, groups=4) + SiLU + residual + mean pool
        let mut pooled = [0.0f32; MAX_D_U];
        let inv_len = 1.0 / (len.max(1) as f32);
        let c_per_g = d_u / 4;
        for t in 0..len {
            for oc in 0..d_u {
                let g = oc / c_per_g;
                let ic_base = g * c_per_g;
                let w_oc_base = oc * c_per_g * 3;
                let mut acc = 0.0f32;
                for k in 0..3usize {
                    let ti = (t as isize) + (k as isize) - 1;
                    if ti >= 0 && (ti as usize) < len {
                        let x_t = &x[(ti as usize) * d_u + ic_base..(ti as usize) * d_u + ic_base + c_per_g];
                        for ic in 0..c_per_g {
                            acc += x_t[ic] * self.conv_w[w_oc_base + ic * 3 + k];
                        }
                    }
                }
                pooled[oc] += (x[t * d_u + oc] + silu(acc)) * inv_len;
            }
        }

        let mut normed = [0.0f32; MAX_D_U];
        rms_norm(&pooled[..d_u], Some(&self.norm_w), &mut normed[..d_u]);
        matvec(&self.proj_w, &normed[..d_u], None, d_u, d_u, &mut out[..d_u]);
    }

    /// Materialize `[V, d_u]` into symmetric per-row `int8` + `f32` scale.
    pub fn materialize_vocab_q8(&self, vocab_bytes: &[Vec<u8>]) -> (Vec<i8>, Vec<f32>) {
        let d_u = self.d_u;
        let v = vocab_bytes.len();
        let rows: Vec<(Vec<i8>, f32)> = vocab_bytes
            .par_iter()
            .map(|raw| {
                let mut f = [0.0f32; MAX_D_U];
                self.encode_single(raw, &mut f[..d_u]);
                let mut amax = 1e-6f32;
                for &val in &f[..d_u] {
                    let a = val.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let scale = amax / 127.0;
                let inv_s = 127.0 / amax;
                let mut q = vec![0i8; d_u];
                for i in 0..d_u {
                    q[i] = (f[i] * inv_s).round().clamp(-127.0, 127.0) as i8;
                }
                (q, scale)
            })
            .collect();

        let mut e_q = Vec::with_capacity(v * d_u);
        let mut e_s = Vec::with_capacity(v);
        for (q, s) in rows {
            e_q.extend_from_slice(&q);
            e_s.push(s);
        }
        (e_q, e_s)
    }
}

pub struct GruBlockWeights {
    pub d_u: usize,
    pub mlp_inter: usize,
    pub n1_w: Vec<f32>, // [d_u]
    pub w_ih: Vec<f32>, // [3*d_u, d_u]
    pub b_ih: Vec<f32>, // [3*d_u]
    pub w_hh: Vec<f32>, // [3*d_u, d_u]
    pub b_hh: Vec<f32>, // [3*d_u]
    pub n2_w: Vec<f32>, // [d_u]
    pub w13: Vec<f32>,  // [2*mlp_inter, d_u]
    pub w2: Vec<f32>,   // [d_u, mlp_inter]
}

impl GruBlockWeights {
    pub fn step(&self, x: &mut [f32], h: &mut [f32]) {
        self.step_with_mlp(x, h, None);
    }

    pub fn step_with_mlp(&self, x: &mut [f32], h: &mut [f32], mut out_mlp_act: Option<&mut [f32]>) {
        let d_u = self.d_u;
        let mlp_inter = self.mlp_inter;
        let mut nx = [0.0f32; MAX_D_U];
        rms_norm(&x[..d_u], Some(&self.n1_w), &mut nx[..d_u]);

        let mut gi = [0.0f32; 3 * MAX_D_U];
        let mut gh = [0.0f32; 3 * MAX_D_U];
        matvec(&self.w_ih, &nx[..d_u], Some(&self.b_ih), 3 * d_u, d_u, &mut gi[..3 * d_u]);
        matvec(&self.w_hh, &h[..d_u], Some(&self.b_hh), 3 * d_u, d_u, &mut gh[..3 * d_u]);

        for i in 0..d_u {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[d_u + i] + gh[d_u + i]);
            let n = (gi[2 * d_u + i] + r * gh[2 * d_u + i]).tanh();
            let h_new = n + z * (h[i] - n);
            h[i] = h_new;
            x[i] += h_new;
        }

        let mut nx2 = [0.0f32; MAX_D_U];
        rms_norm(&x[..d_u], Some(&self.n2_w), &mut nx2[..d_u]);
        let mut gu = [0.0f32; 2 * MAX_MLP_INTER];
        matvec(&self.w13, &nx2[..d_u], None, 2 * mlp_inter, d_u, &mut gu[..2 * mlp_inter]);
        let mut act = [0.0f32; MAX_MLP_INTER];
        for i in 0..mlp_inter {
            act[i] = silu(gu[i]) * gu[mlp_inter + i];
        }
        if let Some(ref mut dst) = out_mlp_act {
            if dst.len() >= mlp_inter {
                dst[..mlp_inter].copy_from_slice(&act[..mlp_inter]);
            }
        }
        let mut mlp_out = [0.0f32; MAX_D_U];
        matvec(&self.w2, &act[..mlp_inter], None, d_u, mlp_inter, &mut mlp_out[..d_u]);
        for i in 0..d_u {
            x[i] += mlp_out[i];
        }
    }
}

pub struct Core1DS2Weights {
    pub dims: ModelDims,
    pub e_phi: ByteEncoderWeights,
    pub blocks: Vec<GruBlockWeights>, // len = dims.n_layers
    pub out_norm_w: Vec<f32>,         // [d_u]
    pub z_to_gru_w: Vec<f32>,         // [byte_head_dim, d_u]
    pub sub_byte_emb: Vec<f32>,       // [259, byte_head_dim]
    pub byte_gru_w_ih: Vec<f32>,      // [3*byte_head_dim, byte_head_dim]
    pub byte_gru_b_ih: Vec<f32>,      // [3*byte_head_dim]
    pub byte_gru_w_hh: Vec<f32>,      // [3*byte_head_dim, byte_head_dim]
    pub byte_gru_b_hh: Vec<f32>,      // [3*byte_head_dim]
    pub byte_norm_w: Vec<f32>,        // [byte_head_dim]
    pub byte_head_w: Vec<f32>,        // [258, byte_head_dim]
    pub byte_head_b: Vec<f32>,        // [258]
}

impl Core1DS2Weights {
    pub fn load_safetensors(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open '{}': {}", path.display(), e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap: {}", e))? };
        let st = SafeTensors::deserialize(&mmap).map_err(|e| format!("safetensors: {}", e))?;

        let d_u = st
            .tensor("backbone.out_norm.weight")
            .map_err(|e| format!("missing backbone.out_norm.weight: {}", e))?
            .shape()[0];
        let byte_head_dim = st
            .tensor("byte_norm.weight")
            .map_err(|e| format!("missing byte_norm.weight: {}", e))?
            .shape()[0];
        let mlp_inter = st
            .tensor("backbone.blocks.0.w2.weight")
            .map_err(|e| format!("missing backbone.blocks.0.w2.weight: {}", e))?
            .shape()[1];
        let mut n_layers = 0usize;
        while st.tensor(&format!("backbone.blocks.{}.n1.weight", n_layers)).is_ok() {
            n_layers += 1;
        }
        if n_layers == 0 || d_u > MAX_D_U || mlp_inter > MAX_MLP_INTER || byte_head_dim > MAX_BYTE_HEAD_DIM {
            return Err(format!(
                "unsupported Core1DS2 geometry: n_layers={}, d_u={}, mlp_inter={}, byte_head_dim={}",
                n_layers, d_u, mlp_inter, byte_head_dim
            ));
        }
        let every_step_z = read_every_step_z_from_sibling_config(path).unwrap_or(d_u >= 640);
        let dims = ModelDims {
            d_u,
            n_layers,
            mlp_inter,
            byte_head_dim,
            every_step_z,
        };

        let e_phi = ByteEncoderWeights {
            d_u,
            byte_emb: read_tensor_f32(&st, "e_phi.byte_emb.weight")?,
            pos_emb: read_tensor_f32(&st, "e_phi.pos_emb.weight")?,
            conv_w: read_tensor_f32(&st, "e_phi.conv.weight")?,
            norm_w: read_tensor_f32(&st, "e_phi.norm.weight")?,
            proj_w: read_tensor_f32(&st, "e_phi.proj.weight")?,
        };

        let mut blocks = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = format!("backbone.blocks.{}", l);
            blocks.push(GruBlockWeights {
                d_u,
                mlp_inter,
                n1_w: read_tensor_f32(&st, &format!("{}.n1.weight", p))?,
                w_ih: read_tensor_f32(&st, &format!("{}.gru.weight_ih_l0", p))?,
                b_ih: read_tensor_f32(&st, &format!("{}.gru.bias_ih_l0", p))?,
                w_hh: read_tensor_f32(&st, &format!("{}.gru.weight_hh_l0", p))?,
                b_hh: read_tensor_f32(&st, &format!("{}.gru.bias_hh_l0", p))?,
                n2_w: read_tensor_f32(&st, &format!("{}.n2.weight", p))?,
                w13: read_tensor_f32(&st, &format!("{}.w13.weight", p))?,
                w2: read_tensor_f32(&st, &format!("{}.w2.weight", p))?,
            });
        }

        Ok(Self {
            dims,
            e_phi,
            blocks,
            out_norm_w: read_tensor_f32(&st, "backbone.out_norm.weight")?,
            z_to_gru_w: read_tensor_f32(&st, "z_to_gru.weight")?,
            sub_byte_emb: read_tensor_f32(&st, "sub_byte_emb.weight")?,
            byte_gru_w_ih: read_tensor_f32(&st, "byte_gru.weight_ih")?,
            byte_gru_b_ih: read_tensor_f32(&st, "byte_gru.bias_ih")?,
            byte_gru_w_hh: read_tensor_f32(&st, "byte_gru.weight_hh")?,
            byte_gru_b_hh: read_tensor_f32(&st, "byte_gru.bias_hh")?,
            byte_norm_w: read_tensor_f32(&st, "byte_norm.weight")?,
            byte_head_w: read_tensor_f32(&st, "byte_head.weight")?,
            byte_head_b: read_tensor_f32(&st, "byte_head.bias")?,
        })
    }

    /// `state` is flat `[n_layers * d_u]`.
    pub fn backbone_step(&self, x_in: &[f32], state: &mut [f32], z_out: &mut [f32]) {
        let d_u = self.dims.d_u;
        let mut x = [0.0f32; MAX_D_U];
        x[..d_u].copy_from_slice(&x_in[..d_u]);
        for l in 0..self.dims.n_layers {
            self.blocks[l].step(&mut x[..d_u], &mut state[l * d_u..(l + 1) * d_u]);
        }
        rms_norm(&x[..d_u], Some(&self.out_norm_w), &mut z_out[..d_u]);
    }

    /// `backbone_step` variant that also applies `adapter`'s top-layer Gear-2 `w2` LoRA (if any) and returns
    /// `(out_x_base, out_mlp_act)` for exact Gear-2 online training.
    pub fn backbone_step_with_gear2(
        &self,
        x_in: &[f32],
        state: &mut [f32],
        adapter: &OnlineAdapter,
        z_out: &mut [f32],
        out_x_base: &mut [f32],
        out_mlp_act: &mut [f32],
    ) {
        let d_u = self.dims.d_u;
        let mlp_inter = self.dims.mlp_inter;
        let last_l = self.dims.n_layers - 1;
        let mut x = [0.0f32; MAX_D_U];
        x[..d_u].copy_from_slice(&x_in[..d_u]);
        for l in 0..self.dims.n_layers {
            if l == last_l {
                self.blocks[l].step_with_mlp(
                    &mut x[..d_u],
                    &mut state[l * d_u..(l + 1) * d_u],
                    Some(&mut out_mlp_act[..mlp_inter]),
                );
            } else {
                self.blocks[l].step(&mut x[..d_u], &mut state[l * d_u..(l + 1) * d_u]);
            }
        }
        out_x_base[..d_u].copy_from_slice(&x[..d_u]);
        if adapter.has_gear2_w2_lora() {
            let mut dx = [0.0f32; MAX_D_U];
            adapter.last_layer_w2_delta(&out_mlp_act[..mlp_inter], &mut dx[..d_u]);
            for i in 0..d_u {
                x[i] += dx[i];
            }
        }
        rms_norm(&x[..d_u], Some(&self.out_norm_w), &mut z_out[..d_u]);
    }

    #[inline]
    pub fn byte_gru_step(&self, byte_in: usize, z_proj: Option<&[f32]>, h: &mut [f32]) {
        let hd = self.dims.byte_head_dim;
        let emb = &self.sub_byte_emb[byte_in * hd..(byte_in + 1) * hd];
        let mut inp = [0.0f32; MAX_BYTE_HEAD_DIM];
        if let Some(zp) = z_proj {
            for i in 0..hd {
                inp[i] = emb[i] + zp[i];
            }
        } else {
            inp[..hd].copy_from_slice(emb);
        }
        let mut gi = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
        let mut gh = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
        matvec(&self.byte_gru_w_ih, &inp[..hd], Some(&self.byte_gru_b_ih), 3 * hd, hd, &mut gi[..3 * hd]);
        matvec(&self.byte_gru_w_hh, &h[..hd], Some(&self.byte_gru_b_hh), 3 * hd, hd, &mut gh[..3 * hd]);
        for i in 0..hd {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[hd + i] + gh[hd + i]);
            let n = (gi[2 * hd + i] + r * gh[2 * hd + i]).tanh();
            h[i] = n + z * (h[i] - n);
        }
    }

    /// Greedy byte-trie decode from `z_eff` -> token ID (`i32`).
    pub fn decode_trie_greedy(
        &self,
        z_eff: &[f32],
        trie: &VocabByteTrie,
        adapter: &OnlineAdapter,
    ) -> i32 {
        let d_u = self.dims.d_u;
        let hd = self.dims.byte_head_dim;
        let mut z_proj = [0.0f32; MAX_BYTE_HEAD_DIM];
        matvec(&self.z_to_gru_w, &z_eff[..d_u], None, hd, d_u, &mut z_proj[..hd]);
        let mut h = [0.0f32; MAX_BYTE_HEAD_DIM];
        for i in 0..hd {
            h[i] = z_proj[i].tanh();
        }
        let zp_opt = if self.dims.every_step_z {
            Some(&z_proj[..hd])
        } else {
            None
        };
        let mut node: usize = 0;
        let mut b_in: usize = BYTE_VOCAB;
        let mut deepest_tok: i32 = -1;
        let mut hn = [0.0f32; MAX_BYTE_HEAD_DIM];
        let mut lora_mid = [0.0f32; BYTE_LORA_RANK];
        let mut logits = [0.0f32; BYTE_VOCAB];
        let mut lora_out = [0.0f32; BYTE_VOCAB];

        for _step in 0..trie.max_walk_steps {
            self.byte_gru_step(b_in, zp_opt, &mut h[..hd]);
            rms_norm(&h[..hd], Some(&self.byte_norm_w), &mut hn[..hd]);
            matvec(&self.byte_head_w, &hn[..hd], Some(&self.byte_head_b), BYTE_VOCAB, hd, &mut logits);
            matvec(&adapter.byte_lora_a, &hn[..hd], None, BYTE_LORA_RANK, hd, &mut lora_mid);
            matvec(&adapter.byte_lora_b, &lora_mid, None, BYTE_VOCAB, BYTE_LORA_RANK, &mut lora_out);
            for i in 0..BYTE_VOCAB {
                logits[i] += lora_out[i];
            }

            let pick = trie.mask_and_argmax(node, &logits);
            if pick == EOS_BYTE && node == 0 && trie.primary_eos_id >= 0 {
                return trie.primary_eos_id;
            }
            if pick == EOT_BYTE {
                let t = trie.trie_tok[node];
                return if t >= 0 { t } else { deepest_tok.max(0) };
            }
            if pick < 256 {
                if let Some(nxt) = trie.lookup_edge(node, pick as u8) {
                    node = nxt;
                    let t = trie.trie_tok[node];
                    if t >= 0 {
                        deepest_tok = t;
                    }
                    b_in = pick;
                } else {
                    return deepest_tok.max(0);
                }
            } else {
                return deepest_tok.max(0);
            }
        }
        let t = trie.trie_tok[node];
        if t >= 0 { t } else { deepest_tok.max(0) }
    }

    /// Top-2 step-0 beam decode for Entropy-Triggered 1-Fork Micro-Tree:
    /// returns `(primary_tok, runner_up_tok, p_runner_up / p_primary)`.
    pub fn decode_trie_top2(
        &self,
        z_eff: &[f32],
        trie: &VocabByteTrie,
        adapter: &OnlineAdapter,
    ) -> (i32, i32, f32) {
        let d_u = self.dims.d_u;
        let hd = self.dims.byte_head_dim;
        let mut z_proj = [0.0f32; MAX_BYTE_HEAD_DIM];
        let mut h = [0.0f32; MAX_BYTE_HEAD_DIM];
        matvec(&self.z_to_gru_w, z_eff, None, hd, d_u, &mut z_proj[..hd]);
        for j in 0..hd {
            h[j] = z_proj[j].tanh();
        }
        let mut inp = [0.0f32; MAX_BYTE_HEAD_DIM];
        let mut gi = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
        let mut gh = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
        let mut hn = [0.0f32; MAX_BYTE_HEAD_DIM];
        let mut logits = [0.0f32; BYTE_VOCAB];
        let mut lora_mid = [0.0f32; BYTE_LORA_RANK];

        // First byte step at root: find top-2 valid first bytes (or EOS)
        let b_off = BYTE_VOCAB * hd;
        if self.dims.every_step_z {
            for j in 0..hd { inp[j] = self.sub_byte_emb[b_off + j] + z_proj[j]; }
        } else {
            inp[..hd].copy_from_slice(&self.sub_byte_emb[b_off..b_off + hd]);
        }
        matvec(&self.byte_gru_w_ih, &inp[..hd], Some(&self.byte_gru_b_ih), 3 * hd, hd, &mut gi[..3 * hd]);
        matvec(&self.byte_gru_w_hh, &h[..hd], Some(&self.byte_gru_b_hh), 3 * hd, hd, &mut gh[..3 * hd]);
        let mut h1 = [0.0f32; MAX_BYTE_HEAD_DIM];
        for j in 0..hd {
            let r = sigmoid(gi[j] + gh[j]);
            let z = sigmoid(gi[hd + j] + gh[hd + j]);
            let n = (gi[2 * hd + j] + r * gh[2 * hd + j]).tanh();
            h1[j] = n + z * (h[j] - n);
        }
        rms_norm(&h1[..hd], Some(&self.byte_norm_w), &mut hn[..hd]);
        matvec(&self.byte_head_w, &hn[..hd], Some(&self.byte_head_b), BYTE_VOCAB, hd, &mut logits);
        matvec(&adapter.byte_lora_a, &hn[..hd], None, BYTE_LORA_RANK, hd, &mut lora_mid);
        for o in 0..BYTE_VOCAB {
            let mut acc = 0.0f32;
            let row = &adapter.byte_lora_b[o * BYTE_LORA_RANK..(o + 1) * BYTE_LORA_RANK];
            for r in 0..BYTE_LORA_RANK { acc += row[r] * lora_mid[r]; }
            logits[o] += acc;
        }

        // Find top-2 valid root transitions
        let mut b1 = EOT_BYTE;
        let mut v1 = f32::NEG_INFINITY;
        let mut b2 = EOT_BYTE;
        let mut v2 = f32::NEG_INFINITY;
        for w in 0..4 {
            let mut bits = trie.trie_child_bits[w];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let b = (w << 6) + tz;
                let v = logits[b];
                if v > v1 { v2 = v1; b2 = b1; v1 = v; b1 = b; }
                else if v > v2 { v2 = v; b2 = b; }
                bits &= bits - 1;
            }
        }
        let ratio = if v2.is_finite() && v1.is_finite() { (v2 - v1).exp().clamp(0.0, 1.0) } else { 0.0 };

        let finish_from = |first_b: usize| -> i32 {
            if first_b >= 256 { return trie.primary_eos_id.max(0); }
            let Some(mut node) = trie.lookup_edge(0, first_b as u8) else { return 0; };
            let mut deepest = trie.trie_tok[node];
            let mut hh = h1;
            let mut b_in = first_b;
            let mut inp2 = [0.0f32; MAX_BYTE_HEAD_DIM];
            let mut gi2 = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
            let mut gh2 = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
            let mut hn2 = [0.0f32; MAX_BYTE_HEAD_DIM];
            let mut lg2 = [0.0f32; BYTE_VOCAB];
            let mut lm2 = [0.0f32; BYTE_LORA_RANK];
            for _ in 1..trie.max_walk_steps {
                let bo = b_in * hd;
                if self.dims.every_step_z {
                    for j in 0..hd { inp2[j] = self.sub_byte_emb[bo + j] + z_proj[j]; }
                } else {
                    inp2[..hd].copy_from_slice(&self.sub_byte_emb[bo..bo + hd]);
                }
                matvec(&self.byte_gru_w_ih, &inp2[..hd], Some(&self.byte_gru_b_ih), 3 * hd, hd, &mut gi2[..3 * hd]);
                matvec(&self.byte_gru_w_hh, &hh[..hd], Some(&self.byte_gru_b_hh), 3 * hd, hd, &mut gh2[..3 * hd]);
                for j in 0..hd {
                    let r = sigmoid(gi2[j] + gh2[j]);
                    let z = sigmoid(gi2[hd + j] + gh2[hd + j]);
                    let n = (gi2[2 * hd + j] + r * gh2[2 * hd + j]).tanh();
                    hh[j] = n + z * (hh[j] - n);
                }
                rms_norm(&hh[..hd], Some(&self.byte_norm_w), &mut hn2[..hd]);
                matvec(&self.byte_head_w, &hn2[..hd], Some(&self.byte_head_b), BYTE_VOCAB, hd, &mut lg2);
                matvec(&adapter.byte_lora_a, &hn2[..hd], None, BYTE_LORA_RANK, hd, &mut lm2);
                for o in 0..BYTE_VOCAB {
                    let mut acc = 0.0f32;
                    let row = &adapter.byte_lora_b[o * BYTE_LORA_RANK..(o + 1) * BYTE_LORA_RANK];
                    for r in 0..BYTE_LORA_RANK { acc += row[r] * lm2[r]; }
                    lg2[o] += acc;
                }
                let pick = trie.mask_and_argmax(node, &lg2);
                if pick < 256 {
                    if let Some(nxt) = trie.lookup_edge(node, pick as u8) {
                        node = nxt;
                        let t = trie.trie_tok[node];
                        if t >= 0 { deepest = t; }
                        b_in = pick;
                    } else {
                        return deepest.max(0);
                    }
                } else {
                    return deepest.max(0);
                }
            }
            let t = trie.trie_tok[node];
            if t >= 0 { t } else { deepest.max(0) }
        };

        let tok1 = finish_from(b1);
        let tok2 = if ratio > 0.25 && b2 < 256 { finish_from(b2) } else { -1 };
        (tok1, if tok2 != tok1 { tok2 } else { -1 }, ratio)
    }

    /// Top-K (up to 4) byte-trie candidates from `z_eff` with approximate token log-probabilities,
    /// used by `propose_best_first_tree` to expand multi-branch draft trees up to budget 15.
    pub fn decode_trie_topk_candidates(
        &self,
        z_eff: &[f32],
        trie: &VocabByteTrie,
        adapter: &OnlineAdapter,
        max_cands: usize,
    ) -> Vec<(i32, f32)> {
        let cap = max_cands.clamp(1, 4);
        let d_u = self.dims.d_u;
        let hd = self.dims.byte_head_dim;
        let mut z_proj = [0.0f32; MAX_BYTE_HEAD_DIM];
        let mut h = [0.0f32; MAX_BYTE_HEAD_DIM];
        matvec(&self.z_to_gru_w, &z_eff[..d_u], None, hd, d_u, &mut z_proj[..hd]);
        for j in 0..hd {
            h[j] = z_proj[j].tanh();
        }
        let mut inp = [0.0f32; MAX_BYTE_HEAD_DIM];
        let mut gi = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
        let mut gh = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
        let mut hn = [0.0f32; MAX_BYTE_HEAD_DIM];
        let mut logits = [0.0f32; BYTE_VOCAB];
        let mut lora_mid = [0.0f32; BYTE_LORA_RANK];

        let b_off = BYTE_VOCAB * hd;
        if self.dims.every_step_z {
            for j in 0..hd { inp[j] = self.sub_byte_emb[b_off + j] + z_proj[j]; }
        } else {
            inp[..hd].copy_from_slice(&self.sub_byte_emb[b_off..b_off + hd]);
        }
        matvec(&self.byte_gru_w_ih, &inp[..hd], Some(&self.byte_gru_b_ih), 3 * hd, hd, &mut gi[..3 * hd]);
        matvec(&self.byte_gru_w_hh, &h[..hd], Some(&self.byte_gru_b_hh), 3 * hd, hd, &mut gh[..3 * hd]);
        let mut h1 = [0.0f32; MAX_BYTE_HEAD_DIM];
        for j in 0..hd {
            let r = sigmoid(gi[j] + gh[j]);
            let z = sigmoid(gi[hd + j] + gh[hd + j]);
            let n = (gi[2 * hd + j] + r * gh[2 * hd + j]).tanh();
            h1[j] = n + z * (h[j] - n);
        }
        rms_norm(&h1[..hd], Some(&self.byte_norm_w), &mut hn[..hd]);
        matvec(&self.byte_head_w, &hn[..hd], Some(&self.byte_head_b), BYTE_VOCAB, hd, &mut logits);
        matvec(&adapter.byte_lora_a, &hn[..hd], None, BYTE_LORA_RANK, hd, &mut lora_mid);
        for o in 0..BYTE_VOCAB {
            let mut acc = 0.0f32;
            let row = &adapter.byte_lora_b[o * BYTE_LORA_RANK..(o + 1) * BYTE_LORA_RANK];
            for r in 0..BYTE_LORA_RANK { acc += row[r] * lora_mid[r]; }
            logits[o] += acc;
        }

        // Collect all valid root transitions and compute root log-softmax
        let mut root_mx = f32::NEG_INFINITY;
        let mut root_valid: Vec<(usize, f32)> = Vec::with_capacity(64);
        for w in 0..4 {
            let mut bits = trie.trie_child_bits[w];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let b = (w << 6) + tz;
                let v = logits[b];
                if v > root_mx { root_mx = v; }
                root_valid.push((b, v));
                bits &= bits - 1;
            }
        }
        if trie.primary_eos_id >= 0 {
            let v = logits[EOS_BYTE];
            if v > root_mx { root_mx = v; }
            root_valid.push((EOS_BYTE, v));
        }
        if root_valid.is_empty() || !root_mx.is_finite() {
            return Vec::new();
        }
        let mut sum_e = 0.0f32;
        for &(_, v) in &root_valid {
            sum_e += (v - root_mx).clamp(-80.0, 0.0).exp();
        }
        let log_z0 = root_mx + sum_e.max(1e-12).ln();
        root_valid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        root_valid.truncate(cap);

        let finish_from = |first_b: usize, first_lp: f32| -> (i32, f32) {
            if first_b == EOS_BYTE && trie.primary_eos_id >= 0 {
                return (trie.primary_eos_id, first_lp);
            }
            if first_b >= 256 {
                return (trie.primary_eos_id.max(0), first_lp);
            }
            let Some(mut node) = trie.lookup_edge(0, first_b as u8) else { return (0, first_lp); };
            let mut deepest = trie.trie_tok[node];
            let mut hh = h1;
            let mut b_in = first_b;
            let mut total_lp = first_lp;
            let mut n_steps = 1usize;
            let mut inp2 = [0.0f32; MAX_BYTE_HEAD_DIM];
            let mut gi2 = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
            let mut gh2 = [0.0f32; 3 * MAX_BYTE_HEAD_DIM];
            let mut hn2 = [0.0f32; MAX_BYTE_HEAD_DIM];
            let mut lg2 = [0.0f32; BYTE_VOCAB];
            let mut lm2 = [0.0f32; BYTE_LORA_RANK];
            for _ in 1..trie.max_walk_steps.min(12) {
                let bo = b_in * hd;
                if self.dims.every_step_z {
                    for j in 0..hd { inp2[j] = self.sub_byte_emb[bo + j] + z_proj[j]; }
                } else {
                    inp2[..hd].copy_from_slice(&self.sub_byte_emb[bo..bo + hd]);
                }
                matvec(&self.byte_gru_w_ih, &inp2[..hd], Some(&self.byte_gru_b_ih), 3 * hd, hd, &mut gi2[..3 * hd]);
                matvec(&self.byte_gru_w_hh, &hh[..hd], Some(&self.byte_gru_b_hh), 3 * hd, hd, &mut gh2[..3 * hd]);
                for j in 0..hd {
                    let r = sigmoid(gi2[j] + gh2[j]);
                    let z = sigmoid(gi2[hd + j] + gh2[hd + j]);
                    let n = (gi2[2 * hd + j] + r * gh2[2 * hd + j]).tanh();
                    hh[j] = n + z * (hh[j] - n);
                }
                rms_norm(&hh[..hd], Some(&self.byte_norm_w), &mut hn2[..hd]);
                matvec(&self.byte_head_w, &hn2[..hd], Some(&self.byte_head_b), BYTE_VOCAB, hd, &mut lg2);
                matvec(&adapter.byte_lora_a, &hn2[..hd], None, BYTE_LORA_RANK, hd, &mut lm2);
                for o in 0..BYTE_VOCAB {
                    let mut acc = 0.0f32;
                    let row = &adapter.byte_lora_b[o * BYTE_LORA_RANK..(o + 1) * BYTE_LORA_RANK];
                    for r in 0..BYTE_LORA_RANK { acc += row[r] * lm2[r]; }
                    lg2[o] += acc;
                }
                let pick = trie.mask_and_argmax(node, &lg2);
                // Compute step logp over valid children + EOT
                let base_w = node * 4;
                let best_v = lg2[pick];
                let mut se = 0.0f32;
                for w in 0..4 {
                    let mut bits = trie.trie_child_bits[base_w + w];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        let ch = (w << 6) + tz;
                        se += (lg2[ch] - best_v).clamp(-80.0, 0.0).exp();
                        bits &= bits - 1;
                    }
                }
                if trie.trie_tok[node] >= 0 {
                    se += (lg2[EOT_BYTE] - best_v).clamp(-80.0, 0.0).exp();
                }
                total_lp -= se.max(1.0).ln();
                n_steps += 1;
                if pick < 256 {
                    if let Some(nxt) = trie.lookup_edge(node, pick as u8) {
                        node = nxt;
                        let t = trie.trie_tok[node];
                        if t >= 0 { deepest = t; }
                        b_in = pick;
                    } else {
                        return (deepest.max(0), total_lp / (n_steps as f32).powf(0.7));
                    }
                } else {
                    let t = trie.trie_tok[node];
                    return (if t >= 0 { t } else { deepest.max(0) }, total_lp / (n_steps as f32).powf(0.7));
                }
            }
            let t = trie.trie_tok[node];
            (if t >= 0 { t } else { deepest.max(0) }, total_lp / (n_steps as f32).powf(0.7))
        };

        let mut out: Vec<(i32, f32)> = Vec::with_capacity(cap);
        for (fb, fv) in root_valid {
            let (tok, lp) = finish_from(fb, fv - log_z0);
            if tok >= 0 && !out.iter().any(|&(t, _)| t == tok) {
                out.push((tok, lp));
            }
        }
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }
}

/// Cross-engine compatible online adapter (`w_res`, `byte_lora_a/b`, optional `OpaqueFeatureBridge`).
#[derive(Clone)]
pub struct OnlineAdapter {
    pub d_u: usize,
    pub byte_head_dim: usize,
    pub w_res: Vec<f32>,       // [d_u * d_u]
    pub byte_lora_a: Vec<f32>, // [BYTE_LORA_RANK * byte_head_dim]
    pub byte_lora_b: Vec<f32>, // [BYTE_VOCAB * BYTE_LORA_RANK]
    pub hidden_dim: usize,
    pub bridge_fc1: Vec<f32>,      // [BRIDGE_BOTTLENECK * hidden_dim]
    pub bridge_fc2: Vec<f32>,      // [K_HORIZONS * d_u * BRIDGE_BOTTLENECK]
    pub bridge_ema_mu: Vec<f32>,   // [hidden_dim]
    pub bridge_ema_var: Vec<f32>,  // [hidden_dim]
    pub bridge_ema_count: i64,
    pub conf_w: Vec<f32>,          // [K_HORIZONS * d_u]
    pub conf_b: Vec<f32>,          // [K_HORIZONS]
    pub conf_w_ent: Vec<f32>,      // [K_HORIZONS] live target top-k entropy weight
    pub conf_w_mgn: Vec<f32>,      // [K_HORIZONS] live target top-2 margin weight
    pub conf_w_vel: Vec<f32>,      // [K_HORIZONS] live target hidden velocity weight
    // Gear-2: 8-layer SwiGLU w2-LoRA (cross-compatible with Python AsyncAdapterTrainer!)
    pub lora_w2_scale: f32,
    pub lora_w2_rank: usize,
    pub lora_w2_a: Vec<Vec<f32>>,  // [n_layers][r * mlp_inter]
    pub lora_w2_b: Vec<Vec<f32>>,  // [n_layers][d_u * r]
    // W_h=32 OpaqueContextBridge (cross-compatible with Python v1.1!)
    pub ctx_bridge_q: Vec<f32>,    // [BRIDGE_BOTTLENECK * d_u]
    pub ctx_bridge_v: Vec<f32>,    // [BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK]
    pub ctx_bridge_o: Vec<f32>,    // [d_u * BRIDGE_BOTTLENECK] (zero-init for Day-0 parity)
    // Optional strictly-convex GPU HotVocabHead ([z_eff (d_u) || b_hid (256)] -> 4096, FP16 persisted)
    pub hv_slot_to_tok: Vec<i32>,  // [active_n <= 4096]
    pub hv_steps: u64,
    pub hv_w_f16: Vec<u16>,        // [4096 * hv_feat_dim]
    pub hv_b_f32: Vec<f32>,        // [4096]
}

pub const CTX_BRIDGE_WINDOW: usize = 32;
pub const CTX_BRIDGE_HEADS: usize = 4;
pub const CTX_BRIDGE_SCALE: f32 = 0.25;

impl OnlineAdapter {
    pub fn new_zero(hidden_dim: usize) -> Self {
        Self::new_zero_for(ModelDims::default_25m(), hidden_dim)
    }

    pub fn new_zero_for(dims: ModelDims, hidden_dim: usize) -> Self {
        let d_u = dims.d_u;
        let hd = dims.byte_head_dim;
        let mut fc1 = vec![0.0f32; BRIDGE_BOTTLENECK * hidden_dim];
        if hidden_dim > 0 {
            let scale = 1.0 / (hidden_dim as f32).sqrt();
            let mut state: u64 = 0x9E3779B97F4A7C15;
            for v in &mut fc1 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                *v = u * scale;
            }
        }
        let mut la = vec![0.0f32; BYTE_LORA_RANK * hd];
        {
            let scale = 1.0 / (hd as f32).sqrt();
            let mut state: u64 = 0xD1B54A32D192ED03;
            for v in &mut la {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let u = ((state >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                *v = u * scale;
            }
        }
        let mut ctx_q = if hidden_dim > 0 { vec![0.0f32; BRIDGE_BOTTLENECK * d_u] } else { Vec::new() };
        let mut ctx_v = if hidden_dim > 0 { vec![0.0f32; BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK] } else { Vec::new() };
        if hidden_dim > 0 {
            let sq = 0.5 / (d_u as f32).sqrt();
            let mut st_q: u64 = 0xA24BAED4963EE407;
            for v in &mut ctx_q {
                st_q ^= st_q << 13; st_q ^= st_q >> 7; st_q ^= st_q << 17;
                let u = ((st_q >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                *v = u * sq;
            }
            let sv = 0.5 / (BRIDGE_BOTTLENECK as f32).sqrt();
            let mut st_v: u64 = 0x9FB21C651E98DF25;
            for v in &mut ctx_v {
                st_v ^= st_v << 13; st_v ^= st_v >> 7; st_v ^= st_v << 17;
                let u = ((st_v >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                *v = u * sv;
            }
        }
        // Gear-2 SwiGLU w2 LoRA (top block L-1 initialized for online training; B=0 preserves exact Day-0 parity)
        let n_layers = dims.n_layers;
        let inter = dims.mlp_inter;
        let mut lora_w2_a: Vec<Vec<f32>> = (0..n_layers).map(|_| vec![0.0f32; GEAR2_W2_RANK * inter]).collect();
        let lora_w2_b: Vec<Vec<f32>> = (0..n_layers).map(|_| vec![0.0f32; d_u * GEAR2_W2_RANK]).collect();
        if let Some(last_a) = lora_w2_a.last_mut() {
            let sa = 1.0 / (inter as f32).sqrt();
            let mut st_a: u64 = 0xBF58476D1CE4E5B9;
            for v in last_a.iter_mut() {
                st_a ^= st_a << 13; st_a ^= st_a >> 7; st_a ^= st_a << 17;
                let u = ((st_a >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                *v = u * sa;
            }
        }
        Self {
            d_u,
            byte_head_dim: hd,
            w_res: vec![0.0f32; d_u * d_u],
            byte_lora_a: la,
            byte_lora_b: vec![0.0f32; BYTE_VOCAB * BYTE_LORA_RANK],
            hidden_dim,
            bridge_fc1: fc1,
            bridge_fc2: vec![0.0f32; K_HORIZONS * d_u * BRIDGE_BOTTLENECK],
            bridge_ema_mu: vec![0.0f32; hidden_dim],
            bridge_ema_var: vec![1.0f32; hidden_dim],
            bridge_ema_count: 0,
            conf_w: vec![0.0f32; K_HORIZONS * d_u],
            conf_b: vec![0.0f32; K_HORIZONS],
            conf_w_ent: vec![0.0f32; K_HORIZONS],
            conf_w_mgn: vec![0.0f32; K_HORIZONS],
            conf_w_vel: vec![0.0f32; K_HORIZONS],
            lora_w2_scale: GEAR2_W2_SCALE,
            lora_w2_rank: GEAR2_W2_RANK,
            lora_w2_a,
            lora_w2_b,
            ctx_bridge_q: ctx_q,
            ctx_bridge_v: ctx_v,
            ctx_bridge_o: if hidden_dim > 0 { vec![0.0f32; d_u * BRIDGE_BOTTLENECK] } else { Vec::new() },
            hv_slot_to_tok: Vec::new(),
            hv_steps: 0,
            hv_w_f16: Vec::new(),
            hv_b_f32: Vec::new(),
        }
    }

    pub fn is_finite(&self) -> bool {
        self.w_res.iter().all(|x| x.is_finite())
            && self.byte_lora_a.iter().all(|x| x.is_finite())
            && self.byte_lora_b.iter().all(|x| x.is_finite())
            && self.bridge_fc1.iter().all(|x| x.is_finite())
            && self.bridge_fc2.iter().all(|x| x.is_finite())
            && self.ctx_bridge_q.iter().all(|x| x.is_finite())
            && self.ctx_bridge_v.iter().all(|x| x.is_finite())
            && self.ctx_bridge_o.iter().all(|x| x.is_finite())
            && self.lora_w2_a.iter().all(|v| v.iter().all(|x| x.is_finite()))
            && self.lora_w2_b.iter().all(|v| v.iter().all(|x| x.is_finite()))
    }

    /// Compute top-layer Gear-2 `w2` LoRA residual `scale * B @ (A @ mlp_act)` into `out_dx[..d_u]`.
    pub fn last_layer_w2_delta(&self, mlp_act: &[f32], out_dx: &mut [f32]) {
        let d_u = self.d_u;
        out_dx[..d_u].fill(0.0);
        if !self.has_gear2_w2_lora() {
            return;
        }
        let rank = self.lora_w2_rank;
        let Some(a) = self.lora_w2_a.last() else { return; };
        let Some(b) = self.lora_w2_b.last() else { return; };
        let inter = mlp_act.len();
        if a.len() != rank * inter || b.len() != d_u * rank {
            return;
        }
        let mut mid = vec![0.0f32; rank];
        for r in 0..rank {
            let row = &a[r * inter..(r + 1) * inter];
            let mut acc = 0.0f32;
            for c in 0..inter {
                acc += row[c] * mlp_act[c];
            }
            mid[r] = acc * self.lora_w2_scale;
        }
        for o in 0..d_u {
            let row = &b[o * rank..(o + 1) * rank];
            let mut acc = 0.0f32;
            for r in 0..rank {
                acc += row[r] * mid[r];
            }
            out_dx[o] = acc;
        }
    }

    /// Project opaque target hidden state `h` -> `u_t` (`[BRIDGE_BOTTLENECK]`) for the `W_h=32` context ring.
    pub fn project_ctx(&self, h_raw: &[f32], out_u: &mut [f32]) -> bool {
        if self.hidden_dim == 0 || h_raw.len() < self.hidden_dim || out_u.len() < BRIDGE_BOTTLENECK {
            return false;
        }
        let mut hn = vec![0.0f32; self.hidden_dim];
        self.normalize_h(h_raw, &mut hn);
        matvec(&self.bridge_fc1, &hn, None, BRIDGE_BOTTLENECK, self.hidden_dim, &mut out_u[..BRIDGE_BOTTLENECK]);
        for v in out_u.iter_mut().take(BRIDGE_BOTTLENECK) {
            *v = silu(*v);
        }
        true
    }

    /// Compact BF16 variant of `project_ctx` (takes raw IEEE/bf16 `u16` bits directly).
    pub fn project_ctx_bf16(&self, h_raw_bf16: &[u16], out_u: &mut [f32]) -> bool {
        if self.hidden_dim == 0 || h_raw_bf16.len() < self.hidden_dim || out_u.len() < BRIDGE_BOTTLENECK {
            return false;
        }
        let mut hn = vec![0.0f32; self.hidden_dim];
        self.normalize_h_bf16(h_raw_bf16, &mut hn);
        matvec(&self.bridge_fc1, &hn, None, BRIDGE_BOTTLENECK, self.hidden_dim, &mut out_u[..BRIDGE_BOTTLENECK]);
        for v in out_u.iter_mut().take(BRIDGE_BOTTLENECK) {
            *v = silu(*v);
        }
        true
    }

    /// Single 4-head cross-attention read over `W_h=32` recent projected target activations `ctx_ring`.
    pub fn ctx_bridge_forward(&self, z_step: &[f32], ctx_ring: &[f32], ctx_len: usize, out_delta: &mut [f32]) -> bool {
        if self.hidden_dim == 0
            || ctx_len == 0
            || self.bridge_ema_count < BRIDGE_EMA_WARMUP
            || self.ctx_bridge_q.len() != BRIDGE_BOTTLENECK * self.d_u
            || self.ctx_bridge_v.len() != BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK
            || self.ctx_bridge_o.len() != self.d_u * BRIDGE_BOTTLENECK
        {
            return false;
        }
        let clen = ctx_len.min(CTX_BRIDGE_WINDOW);
        let hd = BRIDGE_BOTTLENECK / CTX_BRIDGE_HEADS;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
        let mut q = [0.0f32; BRIDGE_BOTTLENECK];
        matvec(&self.ctx_bridge_q, z_step, None, BRIDGE_BOTTLENECK, self.d_u, &mut q);

        let mut v_all = vec![0.0f32; clen * BRIDGE_BOTTLENECK];
        for pos in 0..clen {
            let k_slice = &ctx_ring[pos * BRIDGE_BOTTLENECK..(pos + 1) * BRIDGE_BOTTLENECK];
            let v_slice = &mut v_all[pos * BRIDGE_BOTTLENECK..(pos + 1) * BRIDGE_BOTTLENECK];
            matvec(&self.ctx_bridge_v, k_slice, None, BRIDGE_BOTTLENECK, BRIDGE_BOTTLENECK, v_slice);
        }

        let mut ctx_out = [0.0f32; BRIDGE_BOTTLENECK];
        for h in 0..CTX_BRIDGE_HEADS {
            let off = h * hd;
            let mut scores = [0.0f32; CTX_BRIDGE_WINDOW];
            let mut mx = f32::NEG_INFINITY;
            for pos in 0..clen {
                let k_slice = &ctx_ring[pos * BRIDGE_BOTTLENECK + off..pos * BRIDGE_BOTTLENECK + off + hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += q[off + j] * k_slice[j];
                }
                let s = dot * inv_sqrt_d;
                scores[pos] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum_e = 0.0f32;
            for pos in 0..clen {
                let e = (scores[pos] - mx).exp();
                scores[pos] = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / (sum_e + 1e-8);
            for pos in 0..clen {
                let w = scores[pos] * inv_sum;
                let v_slice = &v_all[pos * BRIDGE_BOTTLENECK + off..pos * BRIDGE_BOTTLENECK + off + hd];
                for j in 0..hd {
                    ctx_out[off + j] += w * v_slice[j];
                }
            }
        }
        matvec(&self.ctx_bridge_o, &ctx_out, None, self.d_u, BRIDGE_BOTTLENECK, &mut out_delta[..self.d_u]);
        for v in out_delta.iter_mut().take(self.d_u) {
            *v *= CTX_BRIDGE_SCALE;
        }
        true
    }

    pub fn has_gear2_w2_lora(&self) -> bool {
        self.lora_w2_rank > 0 && !self.lora_w2_a.is_empty() && self.lora_w2_a.len() == self.lora_w2_b.len()
    }

    pub fn update_ema(&mut self, h_raw: &[f32]) {
        if self.hidden_dim == 0 || h_raw.len() < self.hidden_dim {
            return;
        }
        let d = self.hidden_dim;
        let m = if self.bridge_ema_count >= 50 {
            BRIDGE_EMA_MOMENTUM
        } else {
            (1.0 / ((self.bridge_ema_count + 1) as f32)).min(1.0)
        };
        for i in 0..d {
            let v = if h_raw[i].is_finite() {
                h_raw[i].clamp(-1e4, 1e4)
            } else {
                0.0
            };
            let mu_new = self.bridge_ema_mu[i] * (1.0 - m) + v * m;
            let diff = v - mu_new;
            self.bridge_ema_mu[i] = mu_new;
            self.bridge_ema_var[i] = self.bridge_ema_var[i] * (1.0 - m) + (diff * diff) * m;
        }
        self.bridge_ema_count += 1;
    }

    /// Compact BF16 variant of `update_ema` (avoids intermediate FP32 allocation).
    pub fn update_ema_bf16(&mut self, h_raw_bf16: &[u16]) {
        if self.hidden_dim == 0 || h_raw_bf16.len() < self.hidden_dim {
            return;
        }
        let d = self.hidden_dim;
        let m = if self.bridge_ema_count >= 50 {
            BRIDGE_EMA_MOMENTUM
        } else {
            (1.0 / ((self.bridge_ema_count + 1) as f32)).min(1.0)
        };
        for i in 0..d {
            let raw = bf16::from_bits(h_raw_bf16[i]).to_f32();
            let v = if raw.is_finite() { raw.clamp(-1e4, 1e4) } else { 0.0 };
            let mu_new = self.bridge_ema_mu[i] * (1.0 - m) + v * m;
            let diff = v - mu_new;
            self.bridge_ema_mu[i] = mu_new;
            self.bridge_ema_var[i] = self.bridge_ema_var[i] * (1.0 - m) + (diff * diff) * m;
        }
        self.bridge_ema_count += 1;
    }

    pub fn normalize_h(&self, h_raw: &[f32], out: &mut [f32]) {
        let d = self.hidden_dim;
        let mut ss = 0.0f32;
        for i in 0..d {
            let v = if h_raw[i].is_finite() {
                h_raw[i].clamp(-1e4, 1e4)
            } else {
                0.0
            };
            let std = self.bridge_ema_var[i].max(1e-6).sqrt() + 1e-4;
            let hs = (v - self.bridge_ema_mu[i]) / std;
            out[i] = hs;
            ss += hs * hs;
        }
        let inv = 1.0 / (ss / (d as f32) + 1e-6).sqrt();
        for v in out.iter_mut().take(d) {
            *v *= inv;
        }
    }

    /// Compact BF16 variant of `normalize_h` (NaN/Inf/outlier safe).
    pub fn normalize_h_bf16(&self, h_raw_bf16: &[u16], out: &mut [f32]) {
        let d = self.hidden_dim;
        let mut ss = 0.0f32;
        for i in 0..d {
            let raw = bf16::from_bits(h_raw_bf16[i]).to_f32();
            let v = if raw.is_finite() { raw.clamp(-1e4, 1e4) } else { 0.0 };
            let std = self.bridge_ema_var[i].max(1e-6).sqrt() + 1e-4;
            let hs = (v - self.bridge_ema_mu[i]) / std;
            out[i] = hs;
            ss += hs * hs;
        }
        let inv = 1.0 / (ss / (d as f32) + 1e-6).sqrt();
        for v in out.iter_mut().take(d) {
            *v *= inv;
        }
    }

    /// Compute flat `K_HORIZONS * d_u` bridge deltas from compact BF16 hidden bits.
    pub fn bridge_forward_bf16(&self, h_raw_bf16: &[u16], out_deltas: &mut [f32]) -> bool {
        if self.hidden_dim == 0
            || h_raw_bf16.len() < self.hidden_dim
            || self.bridge_ema_count < BRIDGE_EMA_WARMUP
        {
            return false;
        }
        let d = self.hidden_dim;
        let d_u = self.d_u;
        let mut hn = vec![0.0f32; d];
        self.normalize_h_bf16(h_raw_bf16, &mut hn);
        let mut mid = [0.0f32; BRIDGE_BOTTLENECK];
        matvec(&self.bridge_fc1, &hn, None, BRIDGE_BOTTLENECK, d, &mut mid);
        for v in &mut mid {
            *v = silu(*v);
        }
        let scale = BRIDGE_LORA_ALPHA / (BRIDGE_BOTTLENECK as f32);
        let total = K_HORIZONS * d_u;
        matvec(&self.bridge_fc2, &mid, None, total, BRIDGE_BOTTLENECK, &mut out_deltas[..total]);
        for v in &mut out_deltas[..total] {
            *v *= scale;
        }
        true
    }

    /// Pack an FP32 hidden slice into compact BF16 `Arc<[u16]>` (2x RAM cut for replay buffers).
    #[inline]
    pub fn pack_f32_to_bf16_arc(h_raw: &[f32]) -> std::sync::Arc<[u16]> {
        let v: Vec<u16> = h_raw
            .iter()
            .map(|&x| {
                let c = if x.is_finite() { x.clamp(-1e4, 1e4) } else { 0.0 };
                bf16::from_f32(c).to_bits()
            })
            .collect();
        std::sync::Arc::from(v)
    }

    /// Compute flat `K_HORIZONS * d_u` bridge deltas (returns `false` if gated off / `ema_count < 256`).
    pub fn bridge_forward(&self, h_raw: &[f32], out_deltas: &mut [f32]) -> bool {
        if self.hidden_dim == 0
            || h_raw.len() < self.hidden_dim
            || self.bridge_ema_count < BRIDGE_EMA_WARMUP
        {
            return false;
        }
        let d = self.hidden_dim;
        let d_u = self.d_u;
        let mut hn = vec![0.0f32; d];
        self.normalize_h(h_raw, &mut hn);
        let mut mid = [0.0f32; BRIDGE_BOTTLENECK];
        matvec(&self.bridge_fc1, &hn, None, BRIDGE_BOTTLENECK, d, &mut mid);
        for v in &mut mid {
            *v = silu(*v);
        }
        let scale = BRIDGE_LORA_ALPHA / (BRIDGE_BOTTLENECK as f32);
        let total = K_HORIZONS * d_u;
        matvec(&self.bridge_fc2, &mid, None, total, BRIDGE_BOTTLENECK, &mut out_deltas[..total]);
        for v in &mut out_deltas[..total] {
            *v *= scale;
        }
        true
    }

    /// Save in exact Python-compatible `.safetensors` adapter schema.
    pub fn save_safetensors(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {}", e))?;
        }
        let to_bytes_f32 = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let d_u = self.d_u;
        let hd = self.byte_head_dim;
        let b_wres = to_bytes_f32(&self.w_res);
        let b_la = to_bytes_f32(&self.byte_lora_a);
        let b_lb = to_bytes_f32(&self.byte_lora_b);
        let b_fc1 = to_bytes_f32(&self.bridge_fc1);
        let b_fc2 = to_bytes_f32(&self.bridge_fc2);
        let b_mu = to_bytes_f32(&self.bridge_ema_mu);
        let b_var = to_bytes_f32(&self.bridge_ema_var);
        let b_cnt = self.bridge_ema_count.to_le_bytes().to_vec();
        let b_cw = to_bytes_f32(&self.conf_w);
        let b_cb = to_bytes_f32(&self.conf_b);
        let b_cwe = to_bytes_f32(&self.conf_w_ent);
        let b_cwm = to_bytes_f32(&self.conf_w_mgn);
        let b_cwv = to_bytes_f32(&self.conf_w_vel);
        let b_ctx_q = to_bytes_f32(&self.ctx_bridge_q);
        let b_ctx_v = to_bytes_f32(&self.ctx_bridge_v);
        let b_ctx_o = to_bytes_f32(&self.ctx_bridge_o);

        let mut map: HashMap<String, TensorView<'_>> = HashMap::new();
        map.insert(
            "w_res".into(),
            TensorView::new(Dtype::F32, vec![d_u, d_u], &b_wres).map_err(|e| e.to_string())?,
        );
        map.insert(
            "byte_lora_a".into(),
            TensorView::new(Dtype::F32, vec![BYTE_LORA_RANK, hd], &b_la).map_err(|e| e.to_string())?,
        );
        map.insert(
            "byte_lora_b".into(),
            TensorView::new(Dtype::F32, vec![BYTE_VOCAB, BYTE_LORA_RANK], &b_lb)
                .map_err(|e| e.to_string())?,
        );
        if self.conf_w.len() == K_HORIZONS * d_u && self.conf_b.len() == K_HORIZONS {
            map.insert(
                "conf_w".into(),
                TensorView::new(Dtype::F32, vec![K_HORIZONS, d_u], &b_cw)
                    .map_err(|e| e.to_string())?,
            );
            map.insert(
                "conf_b".into(),
                TensorView::new(Dtype::F32, vec![K_HORIZONS], &b_cb).map_err(|e| e.to_string())?,
            );
            if self.conf_w_ent.len() == K_HORIZONS && self.conf_w_mgn.len() == K_HORIZONS {
                map.insert(
                    "conf_w_ent".into(),
                    TensorView::new(Dtype::F32, vec![K_HORIZONS], &b_cwe).map_err(|e| e.to_string())?,
                );
                map.insert(
                    "conf_w_mgn".into(),
                    TensorView::new(Dtype::F32, vec![K_HORIZONS], &b_cwm).map_err(|e| e.to_string())?,
                );
            }
            if self.conf_w_vel.len() == K_HORIZONS {
                map.insert(
                    "conf_w_vel".into(),
                    TensorView::new(Dtype::F32, vec![K_HORIZONS], &b_cwv).map_err(|e| e.to_string())?,
                );
            }
        }
        if self.hidden_dim > 0 {
            map.insert(
                "bridge_fc1".into(),
                TensorView::new(Dtype::F32, vec![BRIDGE_BOTTLENECK, self.hidden_dim], &b_fc1)
                    .map_err(|e| e.to_string())?,
            );
            map.insert(
                "bridge_fc2".into(),
                TensorView::new(Dtype::F32, vec![K_HORIZONS * d_u, BRIDGE_BOTTLENECK], &b_fc2)
                    .map_err(|e| e.to_string())?,
            );
            map.insert(
                "bridge_ema_mu".into(),
                TensorView::new(Dtype::F32, vec![self.hidden_dim], &b_mu)
                    .map_err(|e| e.to_string())?,
            );
            map.insert(
                "bridge_ema_var".into(),
                TensorView::new(Dtype::F32, vec![self.hidden_dim], &b_var)
                    .map_err(|e| e.to_string())?,
            );
            map.insert(
                "bridge_ema_count".into(),
                TensorView::new(Dtype::I64, vec![1], &b_cnt).map_err(|e| e.to_string())?,
            );
            if self.ctx_bridge_q.len() == BRIDGE_BOTTLENECK * d_u
                && self.ctx_bridge_v.len() == BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK
                && self.ctx_bridge_o.len() == d_u * BRIDGE_BOTTLENECK
            {
                map.insert(
                    "ctx_bridge_q".into(),
                    TensorView::new(Dtype::F32, vec![BRIDGE_BOTTLENECK, d_u], &b_ctx_q)
                        .map_err(|e| e.to_string())?,
                );
                map.insert(
                    "ctx_bridge_v".into(),
                    TensorView::new(Dtype::F32, vec![BRIDGE_BOTTLENECK, BRIDGE_BOTTLENECK], &b_ctx_v)
                        .map_err(|e| e.to_string())?,
                );
                map.insert(
                    "ctx_bridge_o".into(),
                    TensorView::new(Dtype::F32, vec![d_u, BRIDGE_BOTTLENECK], &b_ctx_o)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        let b_g2_scale = to_bytes_f32(&[self.lora_w2_scale]);
        let mut b_g2_a: Vec<Vec<u8>> = Vec::new();
        let mut b_g2_b: Vec<Vec<u8>> = Vec::new();
        let has_g2 = self.has_gear2_w2_lora();
        if has_g2 {
            for l in 0..self.lora_w2_a.len() {
                b_g2_a.push(to_bytes_f32(&self.lora_w2_a[l]));
                b_g2_b.push(to_bytes_f32(&self.lora_w2_b[l]));
            }
            map.insert(
                "lora_w2_scale".into(),
                TensorView::new(Dtype::F32, vec![1], &b_g2_scale).map_err(|e| e.to_string())?,
            );
            for l in 0..b_g2_a.len() {
                let inter = self.lora_w2_a[l].len() / self.lora_w2_rank;
                map.insert(
                    format!("lora_w2_a_{}", l),
                    TensorView::new(Dtype::F32, vec![self.lora_w2_rank, inter], &b_g2_a[l])
                        .map_err(|e| e.to_string())?,
                );
                map.insert(
                    format!("lora_w2_b_{}", l),
                    TensorView::new(Dtype::F32, vec![d_u, self.lora_w2_rank], &b_g2_b[l])
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        let hv_feat_dim = d_u + if self.hidden_dim > 0 { BRIDGE_BOTTLENECK } else { 0 };
        let has_hv = !self.hv_slot_to_tok.is_empty()
            && self.hv_w_f16.len() == 4096 * hv_feat_dim
            && self.hv_b_f32.len() == 4096;
        let b_hv_tok: Vec<u8> = if has_hv {
            let mut b = Vec::with_capacity(self.hv_slot_to_tok.len() * 4);
            for &x in &self.hv_slot_to_tok { b.extend_from_slice(&x.to_le_bytes()); }
            b
        } else { Vec::new() };
        let b_hv_steps: Vec<u8> = (self.hv_steps as i64).to_le_bytes().to_vec();
        let b_hv_w: Vec<u8> = if has_hv {
            let mut b = Vec::with_capacity(self.hv_w_f16.len() * 2);
            for &x in &self.hv_w_f16 { b.extend_from_slice(&x.to_le_bytes()); }
            b
        } else { Vec::new() };
        let b_hv_b: Vec<u8> = if has_hv { to_bytes_f32(&self.hv_b_f32) } else { Vec::new() };
        if has_hv {
            map.insert(
                "hv_slot_to_tok".into(),
                TensorView::new(Dtype::I32, vec![self.hv_slot_to_tok.len()], &b_hv_tok).map_err(|e| e.to_string())?,
            );
            map.insert(
                "hv_steps".into(),
                TensorView::new(Dtype::I64, vec![1], &b_hv_steps).map_err(|e| e.to_string())?,
            );
            map.insert(
                "hv_w_f16".into(),
                TensorView::new(Dtype::F16, vec![4096, hv_feat_dim], &b_hv_w).map_err(|e| e.to_string())?,
            );
            map.insert(
                "hv_b_f32".into(),
                TensorView::new(Dtype::F32, vec![4096], &b_hv_b).map_err(|e| e.to_string())?,
            );
        }
        // Atomic SIGKILL-safe write: .tmp.<pid> -> rename
        let tmp_name = format!(
            ".{}.tmp.{}",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("adapter"),
            std::process::id()
        );
        let tmp_path = path.with_file_name(tmp_name);
        safetensors::serialize_to_file(&map, &None, &tmp_path)
            .map_err(|e| format!("save_safetensors: {}", e))?;
        std::fs::rename(&tmp_path, path).map_err(|e| format!("atomic rename: {}", e))
    }

    pub fn load_safetensors(&mut self, path: &Path) -> Result<(), String> {
        let file = File::open(path).map_err(|e| format!("open '{}': {}", path.display(), e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap: {}", e))? };
        let st = SafeTensors::deserialize(&mmap).map_err(|e| format!("safetensors: {}", e))?;
        let d_u = self.d_u;
        let hd = self.byte_head_dim;
        let w_res = read_tensor_f32(&st, "w_res")?;
        if w_res.len() != d_u * d_u {
            return Err(format!("adapter w_res mismatch: got {}, expected {}", w_res.len(), d_u * d_u));
        }
        let la = read_tensor_f32(&st, "byte_lora_a")?;
        if la.len() != BYTE_LORA_RANK * hd {
            return Err(format!("adapter byte_lora_a mismatch: got {}, expected {}", la.len(), BYTE_LORA_RANK * hd));
        }
        self.w_res = w_res;
        self.byte_lora_a = la;
        self.byte_lora_b = read_tensor_f32(&st, "byte_lora_b")?;
        if self.hidden_dim > 0 && st.tensor("bridge_fc1").is_ok() {
            let fc1 = read_tensor_f32(&st, "bridge_fc1")?;
            let fc2 = read_tensor_f32(&st, "bridge_fc2")?;
            if fc1.len() == BRIDGE_BOTTLENECK * self.hidden_dim
                && fc2.len() == K_HORIZONS * d_u * BRIDGE_BOTTLENECK
            {
                self.bridge_fc1 = fc1;
                self.bridge_fc2 = fc2;
                self.bridge_ema_mu = read_tensor_f32(&st, "bridge_ema_mu")?;
                self.bridge_ema_var = read_tensor_f32(&st, "bridge_ema_var")?;
                let cnt = read_tensor_i64(&st, "bridge_ema_count")?;
                self.bridge_ema_count = cnt.first().copied().unwrap_or(0);
            }
        }
        if self.hidden_dim > 0 && st.tensor("ctx_bridge_q").is_ok() {
            if let (Ok(cq), Ok(cv), Ok(co)) = (
                read_tensor_f32(&st, "ctx_bridge_q"),
                read_tensor_f32(&st, "ctx_bridge_v"),
                read_tensor_f32(&st, "ctx_bridge_o"),
            ) {
                if cq.len() == BRIDGE_BOTTLENECK * d_u
                    && cv.len() == BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK
                    && co.len() == d_u * BRIDGE_BOTTLENECK
                    && cq.iter().all(|x| x.is_finite())
                    && cv.iter().all(|x| x.is_finite())
                    && co.iter().all(|x| x.is_finite())
                {
                    let all_zero_qv = cq.iter().all(|&x| x == 0.0) && cv.iter().all(|&x| x == 0.0) && co.iter().all(|&x| x == 0.0);
                    if !all_zero_qv {
                        self.ctx_bridge_q = cq;
                        self.ctx_bridge_v = cv;
                        self.ctx_bridge_o = co;
                    }
                }
            }
        }
        if st.tensor("conf_w").is_ok() && st.tensor("conf_b").is_ok() {
            if let (Ok(cw), Ok(cb)) = (read_tensor_f32(&st, "conf_w"), read_tensor_f32(&st, "conf_b")) {
                if cw.len() == K_HORIZONS * d_u && cb.len() == K_HORIZONS {
                    self.conf_w = cw;
                    self.conf_b = cb;
                }
            }
        }
        if st.tensor("conf_w_ent").is_ok() && st.tensor("conf_w_mgn").is_ok() {
            if let (Ok(cwe), Ok(cwm)) = (read_tensor_f32(&st, "conf_w_ent"), read_tensor_f32(&st, "conf_w_mgn")) {
                if cwe.len() == K_HORIZONS && cwm.len() == K_HORIZONS
                    && cwe.iter().all(|x| x.is_finite()) && cwm.iter().all(|x| x.is_finite())
                {
                    self.conf_w_ent = cwe;
                    self.conf_w_mgn = cwm;
                }
            }
        }
        if st.tensor("conf_w_vel").is_ok() {
            if let Ok(cwv) = read_tensor_f32(&st, "conf_w_vel") {
                if cwv.len() == K_HORIZONS && cwv.iter().all(|x| x.is_finite()) {
                    self.conf_w_vel = cwv;
                }
            }
        }
        if st.tensor("lora_w2_a_0").is_ok() && st.tensor("lora_w2_b_0").is_ok() {
            let scale = st
                .tensor("lora_w2_scale")
                .ok()
                .and_then(|_| read_tensor_f32(&st, "lora_w2_scale").ok())
                .and_then(|v| v.first().copied())
                .unwrap_or(0.5);
            let mut a_all = Vec::new();
            let mut b_all = Vec::new();
            let mut rank = 0usize;
            for l in 0..32 {
                let ka = format!("lora_w2_a_{}", l);
                let kb = format!("lora_w2_b_{}", l);
                if let (Ok(ta), Ok(tb)) = (st.tensor(&ka), st.tensor(&kb)) {
                    let sh_a = ta.shape();
                    let sh_b = tb.shape();
                    if sh_a.len() == 2 && sh_b.len() == 2 && sh_b[0] == d_u && sh_a[0] == sh_b[1] {
                        let va = read_tensor_f32(&st, &ka)?;
                        let vb = read_tensor_f32(&st, &kb)?;
                        if va.iter().all(|x| x.is_finite()) && vb.iter().all(|x| x.is_finite()) {
                            rank = sh_a[0];
                            a_all.push(va);
                            b_all.push(vb);
                            continue;
                        }
                    }
                }
                break;
            }
            if rank > 0 && !a_all.is_empty() {
                self.lora_w2_scale = scale;
                self.lora_w2_rank = rank;
                self.lora_w2_a = a_all;
                self.lora_w2_b = b_all;
            }
        }
        let hv_feat_dim = d_u + if self.hidden_dim > 0 { BRIDGE_BOTTLENECK } else { 0 };
        if st.tensor("hv_slot_to_tok").is_ok()
            && st.tensor("hv_w_f16").is_ok()
            && st.tensor("hv_b_f32").is_ok()
        {
            if let (Ok(t_tok), Ok(t_w), Ok(hb)) = (
                st.tensor("hv_slot_to_tok"),
                st.tensor("hv_w_f16"),
                read_tensor_f32(&st, "hv_b_f32"),
            ) {
                let toks: Vec<i32> = t_tok
                    .data()
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let wf: Vec<u16> = t_w
                    .data()
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                if !toks.is_empty()
                    && toks.len() <= 4096
                    && wf.len() == 4096 * hv_feat_dim
                    && hb.len() == 4096
                    && hb.iter().all(|x| x.is_finite())
                {
                    self.hv_slot_to_tok = toks;
                    self.hv_w_f16 = wf;
                    self.hv_b_f32 = hb;
                    self.hv_steps = st
                        .tensor("hv_steps")
                        .ok()
                        .and_then(|_| read_tensor_i64(&st, "hv_steps").ok())
                        .and_then(|v| v.first().copied())
                        .unwrap_or(0)
                        .max(0) as u64;
                }
            }
        }
        Ok(())
    }
}

impl Core1DS2Weights {
    /// Merge Gear-2 8-layer SwiGLU w2-LoRA into backbone w2 in-place (0.00 ms inference overhead across CUDA/Vulkan/Metal/CPU).
    pub fn apply_gear2_w2_lora(&mut self, ad: &OnlineAdapter) {
        if !ad.has_gear2_w2_lora() {
            return;
        }
        let d_u = self.dims.d_u;
        let inter = self.dims.mlp_inter;
        let rank = ad.lora_w2_rank;
        let scale = ad.lora_w2_scale;
        let n_l = self.blocks.len().min(ad.lora_w2_a.len());
        for l in 0..n_l {
            let a = &ad.lora_w2_a[l]; // [rank, inter]
            let b = &ad.lora_w2_b[l]; // [d_u, rank]
            if a.len() != rank * inter || b.len() != d_u * rank {
                continue;
            }
            let w2 = &mut self.blocks[l].w2; // [d_u, inter]
            for r in 0..d_u {
                let b_row = &b[r * rank..(r + 1) * rank];
                let w_row = &mut w2[r * inter..(r + 1) * inter];
                for k in 0..rank {
                    let s_bk = scale * b_row[k];
                    if s_bk == 0.0 {
                        continue;
                    }
                    let a_row = &a[k * inter..(k + 1) * inter];
                    for c in 0..inter {
                        w_row[c] += s_bk * a_row[c];
                    }
                }
            }
        }
    }
}
