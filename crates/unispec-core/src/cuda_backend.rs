//! Safe Rust wrapper around `cuda/unispec_cuda.cu` & `cuda/unispec_cuda_train.cu` (`--features cuda`).
//! Dynamically supports `25M` (`6L × 512d`, `hd=256`) and `50M` (`8L × 640d`, `hd=384`, `every_step_z`, W8A16).

use std::ffi::c_void;

use crate::core_1d_s2::{
    Core1DS2Weights, OnlineAdapter, BRIDGE_BOTTLENECK, BYTE_LORA_RANK, K_HORIZONS,
};
use crate::online_trainer::{AdapterGrads, ReplaySample};
use crate::vocab_trie::{VocabByteTrie, BYTE_VOCAB};

pub const MAX_CUDA_SLOTS: usize = 64;

#[repr(C)]
struct UniSpecCudaCtx {
    _private: [u8; 0],
}

#[repr(C)]
struct UniSpecCudaTrainerCtx {
    _private: [u8; 0],
}

extern "C" {
    fn unispec_cuda_create(
        d_u: i32,
        n_layers: i32,
        mlp_inter: i32,
        byte_head_dim: i32,
        every_step_z: i32,
        block_n1: *const *const f32,
        block_w_ih: *const *const f32,
        block_b_ih: *const *const f32,
        block_w_hh: *const *const f32,
        block_b_hh: *const *const f32,
        block_n2: *const *const f32,
        block_w13: *const *const f32,
        block_w2: *const *const f32,
        out_norm_w: *const f32,
        z_to_gru_w: *const f32,
        sub_byte_emb: *const f32,
        byte_gru_w_ih: *const f32,
        byte_gru_b_ih: *const f32,
        byte_gru_w_hh: *const f32,
        byte_gru_b_hh: *const f32,
        byte_norm_w: *const f32,
        byte_head_w: *const f32,
        byte_head_b: *const f32,
        e_q8: *const i8,
        e_scale: *const f32,
        vocab_size: i32,
        trie_tok: *const i32,
        num_trie_nodes: usize,
        trie_child_bits: *const u64,
        edge_keys: *const i64,
        edge_vals: *const i32,
        hash_cap: usize,
        max_probe: i32,
        primary_eos_id: i32,
        max_walk_steps: i32,
        hidden_dim: i32,
    ) -> *mut UniSpecCudaCtx;

    fn unispec_cuda_sync_adapter(
        c: *mut UniSpecCudaCtx,
        w_res: *const f32,
        byte_lora_a: *const f32,
        byte_lora_b: *const f32,
        bridge_fc1: *const f32,
        bridge_fc2: *const f32,
        bridge_ema_mu: *const f32,
        bridge_ema_var: *const f32,
        bridge_ema_count: i64,
    );

    fn unispec_cuda_select_slot(c: *mut UniSpecCudaCtx, slot_id: i32);
    fn unispec_cuda_reset_slot(c: *mut UniSpecCudaCtx, slot_id: i32);
    fn unispec_cuda_reset_state(c: *mut UniSpecCudaCtx);

    fn unispec_cuda_observe_tokens(
        c: *mut UniSpecCudaCtx,
        token_ids: *const i32,
        num_tokens: usize,
        out_z_steps_or_null: *mut f32,
    );

    fn unispec_cuda_propose(
        c: *mut UniSpecCudaCtx,
        k: i32,
        h_raw_or_null: *const f32,
        t1_buf: *const i32,
        t1_len: i32,
        out_drafts: *mut i32,
        out_logps_or_null: *mut f32,
        out_z_eff_or_null: *mut f32,
    );

    fn unispec_cuda_extract_dev_obs(
        c: *mut UniSpecCudaCtx,
        d_hidden_or_null: *const f32,
        d_logits_base_or_null: *const f32,
        logits_stride: i64,
        n_comm: i32,
        out_h_host_or_null: *mut f32,
        out_tk_ids_host_or_null: *mut i32,
        out_tk_lps_host_or_null: *mut f32,
    );

    fn unispec_cuda_destroy(c: *mut UniSpecCudaCtx);

    fn unispec_cuda_trainer_create(
        d_u: i32,
        byte_head_dim: i32,
        every_step_z: i32,
        z_to_gru_w: *const f32,
        sub_byte_emb: *const f32,
        bg_w_ih: *const f32,
        bg_b_ih: *const f32,
        bg_w_hh: *const f32,
        bg_b_hh: *const f32,
        b_norm_w: *const f32,
        b_head_w: *const f32,
        b_head_b: *const f32,
        v_b_ids: *const u16,
        v_b_lens: *const u8,
        vocab_size: i32,
        max_trie_depth: i32,
        hidden_dim: i32,
        init_w_res: *const f32,
        init_la: *const f32,
        init_lb: *const f32,
        init_fc1: *const f32,
        init_fc2: *const f32,
        init_ema_mu: *const f32,
        init_ema_var: *const f32,
        init_ema_count: i64,
        lr: f32,
        wd: f32,
    ) -> *mut UniSpecCudaTrainerCtx;

    fn unispec_cuda_trainer_step(
        t: *mut UniSpecCudaTrainerCtx,
        z_raw: *const f32,
        step_to_h: *const i32,
        step_hor: *const i32,
        n_steps: i32,
        item_step: *const i32,
        item_tok: *const i32,
        item_w: *const f32,
        m_items: i32,
        h_raw: *const f32,
        b_h: i32,
        ema_mu: *const f32,
        ema_var: *const f32,
        ema_count: i64,
        apply_adamw: i32,
        sync_for_test: i32,
    ) -> f32;

    fn unispec_cuda_trainer_maybe_swap_d2d(
        t: *mut UniSpecCudaTrainerCtx,
        infer_ctx: *mut UniSpecCudaCtx,
    ) -> i32;

    fn unispec_cuda_trainer_download(
        t: *mut UniSpecCudaTrainerCtx,
        out_w_res: *mut f32,
        out_la: *mut f32,
        out_lb: *mut f32,
        out_fc1: *mut f32,
        out_fc2: *mut f32,
        out_g_w_res: *mut f32,
        out_g_la: *mut f32,
        out_g_lb: *mut f32,
        out_g_fc1: *mut f32,
        out_g_fc2: *mut f32,
    );

    fn unispec_cuda_trainer_destroy(t: *mut UniSpecCudaTrainerCtx);
}

pub struct CudaCore1DS2 {
    ptr: *mut UniSpecCudaCtx,
    d_u: usize,
    last_synced_swaps: usize,
    last_synced_ema: i64,
}

unsafe impl Send for CudaCore1DS2 {}

impl CudaCore1DS2 {
    pub fn try_new(
        core: &Core1DS2Weights,
        trie: &VocabByteTrie,
        e_q8: &[i8],
        e_scale: &[f32],
        hidden_dim: usize,
    ) -> Option<Self> {
        let dims = core.dims;
        let nl = dims.n_layers;
        let mut bn1 = Vec::with_capacity(nl);
        let mut bwih = Vec::with_capacity(nl);
        let mut bbih = Vec::with_capacity(nl);
        let mut bwhh = Vec::with_capacity(nl);
        let mut bbhh = Vec::with_capacity(nl);
        let mut bn2 = Vec::with_capacity(nl);
        let mut bw13 = Vec::with_capacity(nl);
        let mut bw2 = Vec::with_capacity(nl);
        for l in 0..nl {
            bn1.push(core.blocks[l].n1_w.as_ptr());
            bwih.push(core.blocks[l].w_ih.as_ptr());
            bbih.push(core.blocks[l].b_ih.as_ptr());
            bwhh.push(core.blocks[l].w_hh.as_ptr());
            bbhh.push(core.blocks[l].b_hh.as_ptr());
            bn2.push(core.blocks[l].n2_w.as_ptr());
            bw13.push(core.blocks[l].w13.as_ptr());
            bw2.push(core.blocks[l].w2.as_ptr());
        }
        let ptr = unsafe {
            unispec_cuda_create(
                dims.d_u as i32,
                dims.n_layers as i32,
                dims.mlp_inter as i32,
                dims.byte_head_dim as i32,
                if dims.every_step_z { 1 } else { 0 },
                bn1.as_ptr(),
                bwih.as_ptr(),
                bbih.as_ptr(),
                bwhh.as_ptr(),
                bbhh.as_ptr(),
                bn2.as_ptr(),
                bw13.as_ptr(),
                bw2.as_ptr(),
                core.out_norm_w.as_ptr(),
                core.z_to_gru_w.as_ptr(),
                core.sub_byte_emb.as_ptr(),
                core.byte_gru_w_ih.as_ptr(),
                core.byte_gru_b_ih.as_ptr(),
                core.byte_gru_w_hh.as_ptr(),
                core.byte_gru_b_hh.as_ptr(),
                core.byte_norm_w.as_ptr(),
                core.byte_head_w.as_ptr(),
                core.byte_head_b.as_ptr(),
                e_q8.as_ptr(),
                e_scale.as_ptr(),
                trie.vocab_size as i32,
                trie.trie_tok.as_ptr(),
                trie.trie_tok.len(),
                trie.trie_child_bits.as_ptr(),
                trie.edge_keys.as_ptr(),
                trie.edge_vals.as_ptr(),
                trie.edge_keys.len(),
                trie.max_probe as i32,
                trie.primary_eos_id,
                trie.max_walk_steps as i32,
                hidden_dim as i32,
            )
        };
        if ptr.is_null() {
            None
        } else {
            let _ = std::ptr::null::<c_void>();
            Some(Self {
                ptr,
                d_u: dims.d_u,
                last_synced_swaps: usize::MAX,
                last_synced_ema: -1,
            })
        }
    }

    pub fn sync_adapter_if_needed(&mut self, adapter: &OnlineAdapter, swaps: usize) {
        if swaps == self.last_synced_swaps && adapter.bridge_ema_count == self.last_synced_ema {
            return;
        }
        let has_b = adapter.hidden_dim > 0;
        unsafe {
            unispec_cuda_sync_adapter(
                self.ptr,
                adapter.w_res.as_ptr(),
                adapter.byte_lora_a.as_ptr(),
                adapter.byte_lora_b.as_ptr(),
                if has_b { adapter.bridge_fc1.as_ptr() } else { std::ptr::null() },
                if has_b { adapter.bridge_fc2.as_ptr() } else { std::ptr::null() },
                if has_b { adapter.bridge_ema_mu.as_ptr() } else { std::ptr::null() },
                if has_b { adapter.bridge_ema_var.as_ptr() } else { std::ptr::null() },
                adapter.bridge_ema_count,
            );
        }
        self.last_synced_swaps = swaps;
        self.last_synced_ema = adapter.bridge_ema_count;
    }

    pub fn select_slot(&mut self, slot_id: usize) {
        if slot_id < MAX_CUDA_SLOTS {
            unsafe { unispec_cuda_select_slot(self.ptr, slot_id as i32) };
        }
    }

    pub fn reset_slot(&mut self, slot_id: usize) {
        if slot_id < MAX_CUDA_SLOTS {
            unsafe { unispec_cuda_reset_slot(self.ptr, slot_id as i32) };
        }
    }

    pub fn reset_state(&mut self) {
        unsafe { unispec_cuda_reset_state(self.ptr) };
    }

    pub fn observe_tokens(&mut self, toks: &[i32], capture_z: bool) -> Vec<Vec<f32>> {
        if toks.is_empty() {
            return Vec::new();
        }
        if !capture_z {
            unsafe {
                unispec_cuda_observe_tokens(self.ptr, toks.as_ptr(), toks.len(), std::ptr::null_mut());
            }
            return Vec::new();
        }
        let d_u = self.d_u;
        let mut flat = vec![0.0f32; toks.len() * d_u];
        unsafe {
            unispec_cuda_observe_tokens(self.ptr, toks.as_ptr(), toks.len(), flat.as_mut_ptr());
        }
        let mut out = Vec::with_capacity(toks.len().min(K_HORIZONS));
        for i in 0..toks.len().min(K_HORIZONS) {
            if toks[i] >= 0 {
                out.push(flat[i * d_u..(i + 1) * d_u].to_vec());
            }
        }
        out
    }

    pub fn propose_with_conf(
        &mut self,
        k: usize,
        h_raw: Option<&[f32]>,
        t1_buf: &[i32; K_HORIZONS],
        t1_len: usize,
        out_drafts: &mut [i32],
        out_logps: &mut [f32; K_HORIZONS],
        out_z_eff: &mut [f32],
    ) {
        let k_c = k.clamp(1, K_HORIZONS);
        unsafe {
            unispec_cuda_propose(
                self.ptr,
                k_c as i32,
                h_raw.map_or(std::ptr::null(), |s| s.as_ptr()),
                t1_buf.as_ptr(),
                t1_len as i32,
                out_drafts.as_mut_ptr(),
                out_logps.as_mut_ptr(),
                out_z_eff.as_mut_ptr(),
            );
        }
    }

    pub fn extract_dev_obs(
        &mut self,
        d_hidden: *const f32,
        d_logits_base: *const f32,
        logits_stride: i64,
        n_comm: usize,
        out_h: Option<&mut [f32]>,
        out_tk_ids: Option<&mut [i32]>,
        out_tk_lps: Option<&mut [f32]>,
    ) {
        unsafe {
            unispec_cuda_extract_dev_obs(
                self.ptr,
                d_hidden,
                d_logits_base,
                logits_stride,
                n_comm as i32,
                out_h.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
                out_tk_ids.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
                out_tk_lps.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
            );
        }
    }
}

impl Drop for CudaCore1DS2 {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { unispec_cuda_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct CudaOnlineTrainer {
    ptr: *mut UniSpecCudaTrainerCtx,
    pub d_u: usize,
    pub hidden_dim: usize,
    pub swaps_applied: usize,
    pub steps_done: usize,
}

unsafe impl Send for CudaOnlineTrainer {}

impl CudaOnlineTrainer {
    pub fn try_new(
        core: &Core1DS2Weights,
        trie: &VocabByteTrie,
        init_adapter: &OnlineAdapter,
        lr: f32,
        wd: f32,
    ) -> Option<Self> {
        let dims = core.dims;
        let hd = init_adapter.hidden_dim;
        let has_b = hd > 0;
        let ptr = unsafe {
            unispec_cuda_trainer_create(
                dims.d_u as i32,
                dims.byte_head_dim as i32,
                if dims.every_step_z { 1 } else { 0 },
                core.z_to_gru_w.as_ptr(),
                core.sub_byte_emb.as_ptr(),
                core.byte_gru_w_ih.as_ptr(),
                core.byte_gru_b_ih.as_ptr(),
                core.byte_gru_w_hh.as_ptr(),
                core.byte_gru_b_hh.as_ptr(),
                core.byte_norm_w.as_ptr(),
                core.byte_head_w.as_ptr(),
                core.byte_head_b.as_ptr(),
                trie.vocab_byte_ids.as_ptr(),
                trie.vocab_byte_lens.as_ptr(),
                trie.vocab_size as i32,
                trie.max_trie_depth as i32,
                hd as i32,
                init_adapter.w_res.as_ptr(),
                init_adapter.byte_lora_a.as_ptr(),
                init_adapter.byte_lora_b.as_ptr(),
                if has_b { init_adapter.bridge_fc1.as_ptr() } else { std::ptr::null() },
                if has_b { init_adapter.bridge_fc2.as_ptr() } else { std::ptr::null() },
                if has_b { init_adapter.bridge_ema_mu.as_ptr() } else { std::ptr::null() },
                if has_b { init_adapter.bridge_ema_var.as_ptr() } else { std::ptr::null() },
                init_adapter.bridge_ema_count,
                lr,
                wd,
            )
        };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                d_u: dims.d_u,
                hidden_dim: hd,
                swaps_applied: 0,
                steps_done: 0,
            })
        }
    }

    pub fn step_batch(
        &mut self,
        batch: &[&ReplaySample],
        ema_mu: &[f32],
        ema_var: &[f32],
        ema_count: i64,
        apply_adamw: bool,
        sync_for_test: bool,
    ) -> f32 {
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

        let mut z_raw: Vec<f32> = Vec::with_capacity(batch.len() * K_HORIZONS * self.d_u);
        let mut step_to_h: Vec<i32> = Vec::with_capacity(batch.len() * K_HORIZONS);
        let mut step_hor: Vec<i32> = Vec::with_capacity(batch.len() * K_HORIZONS);
        let mut item_step: Vec<i32> = Vec::with_capacity(batch.len() * K_HORIZONS * 16);
        let mut item_tok: Vec<i32> = Vec::with_capacity(batch.len() * K_HORIZONS * 16);
        let mut item_w: Vec<f32> = Vec::with_capacity(batch.len() * K_HORIZONS * 16);
        let mut h_raw: Vec<f32> = Vec::with_capacity(batch.len() * self.hidden_dim);
        let mut b_h: i32 = 0;

        for s in batch {
            let h_idx_sample = if self.hidden_dim > 0 {
                if let Some(ref hr) = s.h_raw {
                    if hr.len() >= self.hidden_dim {
                        h_raw.extend_from_slice(&hr[..self.hidden_dim]);
                        let id = b_h;
                        b_h += 1;
                        id
                    } else {
                        -1
                    }
                } else {
                    -1
                }
            } else {
                -1
            };

            for (k, &tid) in s.target_toks.iter().enumerate() {
                if tid < 0 || k >= s.z_steps.len() {
                    continue;
                }
                let st_id = step_to_h.len() as i32;
                z_raw.extend_from_slice(&s.z_steps[k][..self.d_u]);
                step_to_h.push(h_idx_sample);
                step_hor.push(k.min(K_HORIZONS - 1) as i32);

                let mut pushed = false;
                if let (Some(ref tids), Some(ref tps)) = (&s.topk_ids, &s.topk_probs) {
                    if k < tids.len() && k < tps.len() {
                        for (&tm, &pm) in tids[k].iter().zip(tps[k].iter()) {
                            if tm >= 0 && pm > 1e-7 {
                                item_step.push(st_id);
                                item_tok.push(tm);
                                item_w.push(pm * inv_w);
                                pushed = true;
                            }
                        }
                    }
                }
                if !pushed {
                    item_step.push(st_id);
                    item_tok.push(tid);
                    item_w.push(inv_w);
                }
            }
        }
        if step_to_h.is_empty() || item_step.is_empty() {
            return 0.0;
        }
        let loss = unsafe {
            unispec_cuda_trainer_step(
                self.ptr,
                z_raw.as_ptr(),
                step_to_h.as_ptr(),
                step_hor.as_ptr(),
                step_to_h.len() as i32,
                item_step.as_ptr(),
                item_tok.as_ptr(),
                item_w.as_ptr(),
                item_step.len() as i32,
                if b_h > 0 { h_raw.as_ptr() } else { std::ptr::null() },
                b_h,
                if self.hidden_dim > 0 { ema_mu.as_ptr() } else { std::ptr::null() },
                if self.hidden_dim > 0 { ema_var.as_ptr() } else { std::ptr::null() },
                ema_count,
                if apply_adamw { 1 } else { 0 },
                if sync_for_test { 1 } else { 0 },
            )
        };
        if apply_adamw {
            self.steps_done += 1;
        }
        loss
    }

    pub fn maybe_swap_d2d(&mut self, infer: &mut CudaCore1DS2) -> bool {
        let swapped = unsafe { unispec_cuda_trainer_maybe_swap_d2d(self.ptr, infer.ptr) };
        if swapped != 0 {
            self.swaps_applied += 1;
            true
        } else {
            false
        }
    }

    pub fn download_adapter(&self, dst: &mut OnlineAdapter, ema_mu: &[f32], ema_var: &[f32], ema_count: i64) {
        let has_b = self.hidden_dim > 0;
        unsafe {
            unispec_cuda_trainer_download(
                self.ptr,
                dst.w_res.as_mut_ptr(),
                dst.byte_lora_a.as_mut_ptr(),
                dst.byte_lora_b.as_mut_ptr(),
                if has_b { dst.bridge_fc1.as_mut_ptr() } else { std::ptr::null_mut() },
                if has_b { dst.bridge_fc2.as_mut_ptr() } else { std::ptr::null_mut() },
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
        }
        if has_b {
            dst.bridge_ema_mu = ema_mu.to_vec();
            dst.bridge_ema_var = ema_var.to_vec();
            dst.bridge_ema_count = ema_count;
        }
    }

    pub fn download_grads_and_params(&self, dst_adapter: &mut OnlineAdapter, dst_grads: &mut AdapterGrads) {
        let has_b = self.hidden_dim > 0;
        let _ = (BRIDGE_BOTTLENECK, BYTE_LORA_RANK, BYTE_VOCAB);
        unsafe {
            unispec_cuda_trainer_download(
                self.ptr,
                dst_adapter.w_res.as_mut_ptr(),
                dst_adapter.byte_lora_a.as_mut_ptr(),
                dst_adapter.byte_lora_b.as_mut_ptr(),
                if has_b { dst_adapter.bridge_fc1.as_mut_ptr() } else { std::ptr::null_mut() },
                if has_b { dst_adapter.bridge_fc2.as_mut_ptr() } else { std::ptr::null_mut() },
                dst_grads.w_res.as_mut_ptr(),
                dst_grads.byte_lora_a.as_mut_ptr(),
                dst_grads.byte_lora_b.as_mut_ptr(),
                if has_b { dst_grads.bridge_fc1.as_mut_ptr() } else { std::ptr::null_mut() },
                if has_b { dst_grads.bridge_fc2.as_mut_ptr() } else { std::ptr::null_mut() },
            );
        }
    }
}

impl Drop for CudaOnlineTrainer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { unispec_cuda_trainer_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
