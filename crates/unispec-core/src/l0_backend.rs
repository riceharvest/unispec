//! Safe Rust wrapper around `l0/unispec_l0.cpp` (`--features levelzero`).
//! Native Intel Level-Zero (Xe2 / Arc / Battlemage) pre-recorded in-order command-list backend.

use crate::core_1d_s2::{Core1DS2Weights, OnlineAdapter, BRIDGE_BOTTLENECK, BRIDGE_EMA_WARMUP};
use crate::vocab_trie::VocabByteTrie;

pub const MAX_L0_SLOTS: usize = 64;

#[repr(C)]
struct UniSpecL0Ctx {
    _private: [u8; 0],
}

extern "C" {
    fn unispec_l0_create(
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
    ) -> *mut UniSpecL0Ctx;

    fn unispec_l0_sync_adapter(
        c: *mut UniSpecL0Ctx,
        w_res: *const f32,
        byte_lora_a: *const f32,
        byte_lora_b: *const f32,
        bridge_fc1: *const f32,
        bridge_fc2: *const f32,
        bridge_ema_mu: *const f32,
        bridge_ema_var: *const f32,
        bridge_ema_count: i64,
        ctx_bridge_q: *const f32,
        ctx_bridge_v: *const f32,
        ctx_bridge_o: *const f32,
    );

    fn unispec_l0_update_last_w2(c: *mut UniSpecL0Ctx, w2_merged: *const f32);

    fn unispec_l0_push_ctx_rows(
        c: *mut UniSpecL0Ctx,
        slot_id: i32,
        h_rows: *const f32,
        n_rows: usize,
        out_u_rows_or_null: *mut f32,
    );

    fn unispec_l0_select_slot(c: *mut UniSpecL0Ctx, slot_id: i32);
    fn unispec_l0_reset_slot(c: *mut UniSpecL0Ctx, slot_id: i32);
    fn unispec_l0_reset_state(c: *mut UniSpecL0Ctx);

    fn unispec_l0_observe_tokens(
        c: *mut UniSpecL0Ctx,
        token_ids: *const i32,
        num_tokens: usize,
        out_z_steps_or_null: *mut f32,
        out_x_steps_or_null: *mut f32,
        out_mlp_steps_or_null: *mut f32,
    );

    fn unispec_l0_observe_tokens_batch(
        c: *mut UniSpecL0Ctx,
        batch_size: i32,
        slot_ids: *const i32,
        token_ids_ptrs: *const *const i32,
        t_len: i32,
        out_z_ptrs: *const *mut f32,
        out_x_ptrs: *const *mut f32,
        out_mlp_ptrs: *const *mut f32,
    );

    fn unispec_l0_propose(
        c: *mut UniSpecL0Ctx,
        k: i32,
        h_raw_or_null: *const f32,
        push_ctx: i32,
        t1_buf: *const i32,
        t1_len: i32,
        out_drafts: *mut i32,
        out_logps_or_null: *mut f32,
        out_z_eff_or_null: *mut f32,
        out_u_ctx_or_null: *mut f32,
    );

    fn unispec_l0_propose_batch(
        c: *mut UniSpecL0Ctx,
        batch_size: i32,
        slot_ids: *const i32,
        k: i32,
        h_raws_or_null: *const *const f32,
        push_ctx_flags: *const i32,
        t1_bufs: *const i32,
        t1_lens: *const i32,
        out_drafts: *mut i32,
        out_logps_or_null: *mut f32,
        out_z_eff_or_null: *mut f32,
        out_u_ctx_or_null: *mut f32,
    );

    fn unispec_l0_last_root_bytes(
        c: *mut UniSpecL0Ctx,
        out_bytes3: *mut i32,
        out_probs3: *mut f32,
    );

    fn unispec_l0_last_step1_root_bytes(
        c: *mut UniSpecL0Ctx,
        out_bytes3: *mut i32,
        out_probs3: *mut f32,
    );

    fn unispec_l0_walk_forced_root_bytes(
        c: *mut UniSpecL0Ctx,
        b: i32,
        z_eff: *const f32,
        forced_bytes: *const i32,
        out_tokens: *mut i32,
        out_logps: *mut f32,
    );

    fn unispec_l0_walk_forced_root_bytes_multi(
        c: *mut UniSpecL0Ctx,
        b: i32,
        z_effs_flat: *const f32,
        forced_bytes: *const i32,
        out_tokens: *mut i32,
        out_logps: *mut f32,
    );

    fn unispec_l0_tree_rollout(
        c: *mut UniSpecL0Ctx,
        slot_id: i32,
        b: i32,
        root_toks: *const i32,
        k_cont: i32,
        h_raw_or_null: *const f32,
        out_tokens: *mut i32,
        out_logps: *mut f32,
    );

    fn unispec_l0_hv_predict(
        c: *mut UniSpecL0Ctx,
        feat_in: *const f32,
        feat_dim: i32,
        active_n: i32,
        out_top_slots: *mut i32,
        out_top_probs: *mut f32,
    ) -> i32;

    fn unispec_l0_hv_train_step(
        c: *mut UniSpecL0Ctx,
        feat_in: *const f32,
        feat_dim: i32,
        active_n: i32,
        target_slots: *const i32,
        target_probs: *const f32,
        n_targets: i32,
        lr: f32,
        wd: f32,
        step_num: u64,
    );

    fn unispec_l0_hv_save_weights(
        c: *mut UniSpecL0Ctx,
        out_w_f16: *mut u16,
        out_b_f32: *mut f32,
    ) -> i32;

    fn unispec_l0_hv_load_weights(
        c: *mut UniSpecL0Ctx,
        in_w_f16: *const u16,
        in_b_f32: *const f32,
        feat_dim: i32,
    ) -> i32;

    fn unispec_l0_destroy(c: *mut UniSpecL0Ctx);
}

pub struct L0ObserveOut {
    pub z_steps: Vec<Vec<f32>>,
    pub x_steps: Vec<Vec<f32>>,
    pub mlp_steps: Vec<Vec<f32>>,
}

pub struct L0Core1DS2 {
    ptr: *mut UniSpecL0Ctx,
    d_u: usize,
    mlp_inter: usize,
    base_last_w2: Vec<f32>,
    last_synced_swaps: usize,
    last_w2_repack_swaps: usize,
    last_synced_ema: i64,
    ever_synced: bool,
}

unsafe impl Send for L0Core1DS2 {}

impl L0Core1DS2 {
    pub fn try_new(
        core: &Core1DS2Weights,
        trie: &VocabByteTrie,
        e_q8: &[i8],
        e_scale: &[f32],
        hidden_dim: usize,
    ) -> Option<Self> {
        let dims = core.dims;
        let mut n1_ptrs = Vec::with_capacity(dims.n_layers);
        let mut w_ih_ptrs = Vec::with_capacity(dims.n_layers);
        let mut b_ih_ptrs = Vec::with_capacity(dims.n_layers);
        let mut w_hh_ptrs = Vec::with_capacity(dims.n_layers);
        let mut b_hh_ptrs = Vec::with_capacity(dims.n_layers);
        let mut n2_ptrs = Vec::with_capacity(dims.n_layers);
        let mut w13_ptrs = Vec::with_capacity(dims.n_layers);
        let mut w2_ptrs = Vec::with_capacity(dims.n_layers);
        for blk in &core.blocks {
            n1_ptrs.push(blk.n1_w.as_ptr());
            w_ih_ptrs.push(blk.w_ih.as_ptr());
            b_ih_ptrs.push(blk.b_ih.as_ptr());
            w_hh_ptrs.push(blk.w_hh.as_ptr());
            b_hh_ptrs.push(blk.b_hh.as_ptr());
            n2_ptrs.push(blk.n2_w.as_ptr());
            w13_ptrs.push(blk.w13.as_ptr());
            w2_ptrs.push(blk.w2.as_ptr());
        }
        let ptr = unsafe {
            unispec_l0_create(
                dims.d_u as i32,
                dims.n_layers as i32,
                dims.mlp_inter as i32,
                dims.byte_head_dim as i32,
                if dims.every_step_z { 1 } else { 0 },
                n1_ptrs.as_ptr(),
                w_ih_ptrs.as_ptr(),
                b_ih_ptrs.as_ptr(),
                w_hh_ptrs.as_ptr(),
                b_hh_ptrs.as_ptr(),
                n2_ptrs.as_ptr(),
                w13_ptrs.as_ptr(),
                w2_ptrs.as_ptr(),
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
            Some(Self {
                ptr,
                d_u: dims.d_u,
                mlp_inter: dims.mlp_inter,
                base_last_w2: core.blocks.last().map(|b| b.w2.clone()).unwrap_or_default(),
                last_synced_swaps: 0,
                last_w2_repack_swaps: 0,
                last_synced_ema: 0,
                ever_synced: false,
            })
        }
    }

    pub fn sync_adapter_if_needed(&mut self, adapter: &OnlineAdapter, swaps: usize) {
        let unlocked_now = adapter.bridge_ema_count >= BRIDGE_EMA_WARMUP && self.last_synced_ema < BRIDGE_EMA_WARMUP;
        if self.ever_synced && swaps == self.last_synced_swaps && !unlocked_now {
            return;
        }
        let has_ctx = adapter.hidden_dim > 0
            && adapter.ctx_bridge_q.len() == BRIDGE_BOTTLENECK * self.d_u
            && adapter.ctx_bridge_v.len() == BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK
            && adapter.ctx_bridge_o.len() == self.d_u * BRIDGE_BOTTLENECK;
        unsafe {
            unispec_l0_sync_adapter(
                self.ptr,
                adapter.w_res.as_ptr(),
                adapter.byte_lora_a.as_ptr(),
                adapter.byte_lora_b.as_ptr(),
                adapter.bridge_fc1.as_ptr(),
                adapter.bridge_fc2.as_ptr(),
                adapter.bridge_ema_mu.as_ptr(),
                adapter.bridge_ema_var.as_ptr(),
                adapter.bridge_ema_count,
                if has_ctx { adapter.ctx_bridge_q.as_ptr() } else { std::ptr::null() },
                if has_ctx { adapter.ctx_bridge_v.as_ptr() } else { std::ptr::null() },
                if has_ctx { adapter.ctx_bridge_o.as_ptr() } else { std::ptr::null() },
            );
        }
        // Periodically fuse top-layer Gear-2 w2 LoRA directly into W8 device weights (0.00ms inference overhead!)
        if adapter.has_gear2_w2_lora()
            && !self.base_last_w2.is_empty()
            && (!self.ever_synced || swaps >= self.last_w2_repack_swaps + 8)
        {
            if let (Some(last_a), Some(last_b)) = (adapter.lora_w2_a.last(), adapter.lora_w2_b.last()) {
                let rank = adapter.lora_w2_rank;
                let inter = self.mlp_inter;
                let d_u = self.d_u;
                if last_a.len() == rank * inter && last_b.len() == d_u * rank {
                    let has_nonzero_b = last_b.iter().any(|&v| v != 0.0);
                    if has_nonzero_b {
                        let mut merged = self.base_last_w2.clone();
                        let scale = adapter.lora_w2_scale;
                        for r in 0..d_u {
                            let b_row = &last_b[r * rank..(r + 1) * rank];
                            let w_row = &mut merged[r * inter..(r + 1) * inter];
                            for k in 0..rank {
                                let sb = scale * b_row[k];
                                if sb != 0.0 {
                                    let a_row = &last_a[k * inter..(k + 1) * inter];
                                    for c in 0..inter {
                                        w_row[c] += sb * a_row[c];
                                    }
                                }
                            }
                        }
                        unsafe { unispec_l0_update_last_w2(self.ptr, merged.as_ptr()) };
                        self.last_w2_repack_swaps = swaps;
                    }
                }
            }
        }
        self.last_synced_swaps = swaps;
        self.last_synced_ema = adapter.bridge_ema_count;
        self.ever_synced = true;
    }

    pub fn push_ctx_rows(&mut self, slot_id: usize, h_rows: &[f32], n_rows: usize) -> Vec<f32> {
        if slot_id >= MAX_L0_SLOTS || n_rows == 0 || h_rows.is_empty() {
            return Vec::new();
        }
        let mut out_u = vec![0.0f32; n_rows * BRIDGE_BOTTLENECK];
        unsafe {
            unispec_l0_push_ctx_rows(
                self.ptr,
                slot_id as i32,
                h_rows.as_ptr(),
                n_rows,
                out_u.as_mut_ptr(),
            );
        }
        out_u
    }

    pub fn select_slot(&mut self, slot_id: usize) {
        if slot_id < MAX_L0_SLOTS {
            unsafe { unispec_l0_select_slot(self.ptr, slot_id as i32) };
        }
    }

    pub fn reset_slot(&mut self, slot_id: usize) {
        if slot_id < MAX_L0_SLOTS {
            unsafe { unispec_l0_reset_slot(self.ptr, slot_id as i32) };
        }
    }

    pub fn reset_state(&mut self) {
        unsafe { unispec_l0_reset_state(self.ptr) };
    }

    pub fn observe_tokens(&mut self, token_ids: &[i32], want_z: bool) -> Vec<Vec<f32>> {
        self.observe_tokens_with_gear2(token_ids, want_z).z_steps
    }

    pub fn observe_tokens_with_gear2(&mut self, token_ids: &[i32], want_outputs: bool) -> L0ObserveOut {
        if token_ids.is_empty() {
            return L0ObserveOut { z_steps: Vec::new(), x_steps: Vec::new(), mlp_steps: Vec::new() };
        }
        if !want_outputs {
            unsafe {
                unispec_l0_observe_tokens(
                    self.ptr,
                    token_ids.as_ptr(),
                    token_ids.len(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
            }
            return L0ObserveOut { z_steps: Vec::new(), x_steps: Vec::new(), mlp_steps: Vec::new() };
        }
        let n = token_ids.len();
        let mut flat_z = vec![0.0f32; n * self.d_u];
        let mut flat_x = vec![0.0f32; n * self.d_u];
        let mut flat_m = vec![0.0f32; n * self.mlp_inter];
        unsafe {
            unispec_l0_observe_tokens(
                self.ptr,
                token_ids.as_ptr(),
                n,
                flat_z.as_mut_ptr(),
                flat_x.as_mut_ptr(),
                flat_m.as_mut_ptr(),
            );
        }
        let mut z_steps = Vec::with_capacity(n);
        let mut x_steps = Vec::with_capacity(n);
        let mut mlp_steps = Vec::with_capacity(n);
        for i in 0..n {
            z_steps.push(flat_z[i * self.d_u..(i + 1) * self.d_u].to_vec());
            x_steps.push(flat_x[i * self.d_u..(i + 1) * self.d_u].to_vec());
            mlp_steps.push(flat_m[i * self.mlp_inter..(i + 1) * self.mlp_inter].to_vec());
        }
        L0ObserveOut { z_steps, x_steps, mlp_steps }
    }

    pub fn observe_tokens_batch_with_gear2(
        &mut self,
        slot_ids: &[i32],
        token_slices: &[&[i32]],
        t_len: usize,
        want_outputs: bool,
    ) -> Vec<L0ObserveOut> {
        let b = slot_ids.len().min(token_slices.len());
        if b == 0 || t_len == 0 || t_len > 6 {
            return Vec::new();
        }
        let ptrs: Vec<*const i32> = token_slices.iter().take(b).map(|s| s.as_ptr()).collect();
        if !want_outputs {
            unsafe {
                unispec_l0_observe_tokens_batch(
                    self.ptr,
                    b as i32,
                    slot_ids.as_ptr(),
                    ptrs.as_ptr(),
                    t_len as i32,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                );
            }
            return Vec::new();
        }
        let mut flats_z: Vec<Vec<f32>> = (0..b).map(|_| vec![0.0f32; t_len * self.d_u]).collect();
        let mut flats_x: Vec<Vec<f32>> = (0..b).map(|_| vec![0.0f32; t_len * self.d_u]).collect();
        let mut flats_m: Vec<Vec<f32>> = (0..b).map(|_| vec![0.0f32; t_len * self.mlp_inter]).collect();
        let z_ptrs: Vec<*mut f32> = flats_z.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let x_ptrs: Vec<*mut f32> = flats_x.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let m_ptrs: Vec<*mut f32> = flats_m.iter_mut().map(|v| v.as_mut_ptr()).collect();
        unsafe {
            unispec_l0_observe_tokens_batch(
                self.ptr,
                b as i32,
                slot_ids.as_ptr(),
                ptrs.as_ptr(),
                t_len as i32,
                z_ptrs.as_ptr(),
                x_ptrs.as_ptr(),
                m_ptrs.as_ptr(),
            );
        }
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let z_steps = (0..t_len).map(|i| flats_z[bi][i * self.d_u..(i + 1) * self.d_u].to_vec()).collect();
            let x_steps = (0..t_len).map(|i| flats_x[bi][i * self.d_u..(i + 1) * self.d_u].to_vec()).collect();
            let mlp_steps = (0..t_len).map(|i| flats_m[bi][i * self.mlp_inter..(i + 1) * self.mlp_inter].to_vec()).collect();
            out.push(L0ObserveOut { z_steps, x_steps, mlp_steps });
        }
        out
    }

    pub fn propose_with_conf(
        &mut self,
        k: usize,
        h_raw: Option<&[f32]>,
        push_ctx: bool,
        t1_buf: &[i32],
        t1_len: usize,
        out_drafts: &mut [i32],
        out_logps: &mut [f32],
        out_z_eff: &mut [f32],
        out_u_ctx: Option<&mut [f32]>,
    ) {
        let h_ptr = h_raw.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let u_ptr = out_u_ctx.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        unsafe {
            unispec_l0_propose(
                self.ptr,
                k as i32,
                h_ptr,
                if push_ctx { 1 } else { 0 },
                t1_buf.as_ptr(),
                t1_len as i32,
                out_drafts.as_mut_ptr(),
                out_logps.as_mut_ptr(),
                out_z_eff.as_mut_ptr(),
                u_ptr,
            );
        }
    }

    pub fn propose_batch_with_conf(
        &mut self,
        slot_ids: &[i32],
        k: usize,
        h_ptrs: &[*const f32],
        push_ctx_flags: &[i32],
        t1_bufs: &[i32],
        t1_lens: &[i32],
        out_drafts: &mut [i32],
        out_logps: &mut [f32],
        out_z_eff: &mut [f32],
        out_u_ctx: Option<&mut [f32]>,
    ) {
        if slot_ids.is_empty() || k == 0 {
            return;
        }
        let u_ptr = out_u_ctx.map(|s| s.as_mut_ptr()).unwrap_or(std::ptr::null_mut());
        unsafe {
            unispec_l0_propose_batch(
                self.ptr,
                slot_ids.len() as i32,
                slot_ids.as_ptr(),
                k as i32,
                h_ptrs.as_ptr(),
                push_ctx_flags.as_ptr(),
                t1_bufs.as_ptr(),
                t1_lens.as_ptr(),
                out_drafts.as_mut_ptr(),
                out_logps.as_mut_ptr(),
                out_z_eff.as_mut_ptr(),
                u_ptr,
            );
        }
    }

    pub fn last_root_bytes(&self) -> ([i32; 3], [f32; 3]) {
        let mut bs = [-1i32; 3];
        let mut ps = [0.0f32; 3];
        unsafe { unispec_l0_last_root_bytes(self.ptr, bs.as_mut_ptr(), ps.as_mut_ptr()) };
        (bs, ps)
    }

    pub fn last_step1_root_bytes(&self) -> ([i32; 3], [f32; 3]) {
        let mut bs = [-1i32; 3];
        let mut ps = [0.0f32; 3];
        unsafe { unispec_l0_last_step1_root_bytes(self.ptr, bs.as_mut_ptr(), ps.as_mut_ptr()) };
        (bs, ps)
    }

    pub fn walk_forced_root_bytes(
        &mut self,
        z_eff: &[f32],
        forced_bytes: &[i32],
        out_tokens: &mut [i32],
        out_logps: &mut [f32],
    ) {
        let b = forced_bytes.len().min(4).min(out_tokens.len()).min(out_logps.len());
        if b == 0 || z_eff.len() < self.d_u {
            return;
        }
        unsafe {
            unispec_l0_walk_forced_root_bytes(
                self.ptr,
                b as i32,
                z_eff.as_ptr(),
                forced_bytes.as_ptr(),
                out_tokens.as_mut_ptr(),
                out_logps.as_mut_ptr(),
            );
        }
    }

    pub fn walk_forced_root_bytes_multi(
        &mut self,
        z_effs_flat: &[f32],
        forced_bytes: &[i32],
        out_tokens: &mut [i32],
        out_logps: &mut [f32],
    ) {
        let b = forced_bytes.len().min(4).min(out_tokens.len()).min(out_logps.len());
        if b == 0 || z_effs_flat.len() < b * self.d_u {
            return;
        }
        unsafe {
            unispec_l0_walk_forced_root_bytes_multi(
                self.ptr,
                b as i32,
                z_effs_flat.as_ptr(),
                forced_bytes.as_ptr(),
                out_tokens.as_mut_ptr(),
                out_logps.as_mut_ptr(),
            );
        }
    }

    pub fn tree_rollout(
        &mut self,
        slot_id: usize,
        root_toks: &[i32],
        k_cont: usize,
        h_raw: Option<&[f32]>,
        out_tokens: &mut [i32],
        out_logps: &mut [f32],
    ) {
        if slot_id >= MAX_L0_SLOTS || root_toks.is_empty() || k_cont == 0 {
            return;
        }
        let b = root_toks.len().min(8);
        let kc = k_cont.clamp(1, 4);
        if out_tokens.len() < b * kc || out_logps.len() < b * kc {
            return;
        }
        let h_ptr = h_raw.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        unsafe {
            unispec_l0_tree_rollout(
                self.ptr,
                slot_id as i32,
                b as i32,
                root_toks.as_ptr(),
                kc as i32,
                h_ptr,
                out_tokens.as_mut_ptr(),
                out_logps.as_mut_ptr(),
            );
        }
    }

    pub fn hv_predict(
        &mut self,
        feat: &[f32],
        active_n: usize,
        out_top_slots: &mut [i32; 8],
        out_top_probs: &mut [f32; 8],
    ) -> usize {
        if active_n == 0 || feat.is_empty() {
            return 0;
        }
        let n = unsafe {
            unispec_l0_hv_predict(
                self.ptr,
                feat.as_ptr(),
                feat.len() as i32,
                active_n as i32,
                out_top_slots.as_mut_ptr(),
                out_top_probs.as_mut_ptr(),
            )
        };
        n.max(0) as usize
    }

    pub fn hv_train_step(
        &mut self,
        feat: &[f32],
        active_n: usize,
        target_slots: &[i32],
        target_probs: &[f32],
        lr: f32,
        wd: f32,
        step_num: u64,
    ) {
        let nt = target_slots.len().min(target_probs.len()).min(16);
        if active_n == 0 || nt == 0 || feat.is_empty() {
            return;
        }
        unsafe {
            unispec_l0_hv_train_step(
                self.ptr,
                feat.as_ptr(),
                feat.len() as i32,
                active_n as i32,
                target_slots.as_ptr(),
                target_probs.as_ptr(),
                nt as i32,
                lr,
                wd,
                step_num,
            );
        }
    }

    pub fn hv_save_weights(&mut self, feat_dim: usize) -> Option<(Vec<u16>, Vec<f32>)> {
        if feat_dim == 0 {
            return None;
        }
        let mut w = vec![0u16; 4096 * feat_dim];
        let mut b = vec![0.0f32; 4096];
        let ok = unsafe { unispec_l0_hv_save_weights(self.ptr, w.as_mut_ptr(), b.as_mut_ptr()) };
        if ok != 0 { Some((w, b)) } else { None }
    }

    pub fn hv_load_weights(&mut self, w_f16: &[u16], b_f32: &[f32], feat_dim: usize) -> bool {
        if feat_dim == 0 || w_f16.len() != 4096 * feat_dim || b_f32.len() != 4096 {
            return false;
        }
        let ok = unsafe { unispec_l0_hv_load_weights(self.ptr, w_f16.as_ptr(), b_f32.as_ptr(), feat_dim as i32) };
        ok != 0
    }
}

impl Drop for L0Core1DS2 {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { unispec_l0_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_1d_s2::{ByteEncoderWeights, GruBlockWeights, ModelDims};

    #[test]
    fn test_l0_hv_in_order_convergence_and_same_stride_topk() {
        let dims = ModelDims {
            d_u: 64,
            n_layers: 1,
            mlp_inter: 128,
            byte_head_dim: 64,
            every_step_z: true,
        };
        let core = Core1DS2Weights {
            dims,
            e_phi: ByteEncoderWeights {
                d_u: dims.d_u,
                byte_emb: vec![0.01; 259 * dims.d_u],
                pos_emb: vec![0.01; 16 * dims.d_u],
                conv_w: vec![0.01; dims.d_u * (dims.d_u / 4) * 3],
                norm_w: vec![1.0; dims.d_u],
                proj_w: vec![0.01; dims.d_u * dims.d_u],
            },
            blocks: vec![GruBlockWeights {
                d_u: dims.d_u,
                mlp_inter: dims.mlp_inter,
                n1_w: vec![1.0; dims.d_u],
                w_ih: vec![0.01; 3 * dims.d_u * dims.d_u],
                b_ih: vec![0.0; 3 * dims.d_u],
                w_hh: vec![0.01; 3 * dims.d_u * dims.d_u],
                b_hh: vec![0.0; 3 * dims.d_u],
                n2_w: vec![1.0; dims.d_u],
                w13: vec![0.01; 2 * dims.mlp_inter * dims.d_u],
                w2: vec![0.01; dims.d_u * dims.mlp_inter],
            }],
            out_norm_w: vec![1.0; dims.d_u],
            z_to_gru_w: vec![0.01; dims.byte_head_dim * dims.d_u],
            sub_byte_emb: vec![0.01; 259 * dims.byte_head_dim],
            byte_gru_w_ih: vec![0.01; 3 * dims.byte_head_dim * dims.byte_head_dim],
            byte_gru_b_ih: vec![0.0; 3 * dims.byte_head_dim],
            byte_gru_w_hh: vec![0.01; 3 * dims.byte_head_dim * dims.byte_head_dim],
            byte_gru_b_hh: vec![0.0; 3 * dims.byte_head_dim],
            byte_norm_w: vec![1.0; dims.byte_head_dim],
            byte_head_w: vec![0.01; 258 * dims.byte_head_dim],
            byte_head_b: vec![0.0; 258],
        };
        let vocab_bytes: Vec<Vec<u8>> = (0..32u8).map(|i| vec![b'a' + (i % 26), b'0' + (i / 26)]).collect();
        let trie = VocabByteTrie::build(&vocab_bytes, &[0], 8, 8);
        let (e_q8, e_scale) = core.e_phi.materialize_vocab_q8(&vocab_bytes);
        let Some(mut l0) = L0Core1DS2::try_new(&core, &trie, &e_q8, &e_scale, 0) else {
            eprintln!("skipping L0 GPU test: no Level-Zero GPU available");
            return;
        };

        // 1. Adversarial same-stride Top-8: put 8 distinct classes at slots 0, 256, 512, 768, 1024, 1280, 1536, 1792
        // (all hash to tid == 0 mod 256 in hv_topk_softmax!)
        let active_n = 2048usize;
        let feat_dim = dims.d_u;
        let stride_slots = [0i32, 256, 512, 768, 1024, 1280, 1536, 1792];
        let mut feat = vec![0.0f32; feat_dim];
        for i in 0..feat_dim {
            feat[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let target_probs = [0.30f32, 0.22, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02];
        for step in 1..=80u64 {
            l0.hv_train_step(&feat, active_n, &stride_slots, &target_probs, 2e-2, 1e-3, step);
        }
        let mut out_s = [-1i32; 8];
        let mut out_p = [0.0f32; 8];
        let got = l0.hv_predict(&feat, active_n, &mut out_s, &mut out_p);
        assert_eq!(got, 8, "expected 8 top slots");
        assert_eq!(
            out_s, stride_slots,
            "same-stride Top-8 ordering mismatch: got {:?} probs {:?}",
            out_s, out_p
        );
        for i in 0..7 {
            assert!(out_p[i] >= out_p[i + 1], "non-monotonic probs: {:?}", out_p);
        }

        // 2. Multi-class orthogonal feature discrimination (verifies IN_ORDER execution + AdamW convergence)
        let mut feats = vec![vec![0.0f32; feat_dim]; 8];
        for c in 0..8 {
            for j in 0..8 {
                feats[c][c * 8 + j] = 2.0;
            }
        }
        let mut step = 80u64;
        for _epoch in 0..40 {
            for c in 0..8 {
                step += 1;
                let sl = [(100 + c) as i32];
                let pr = [1.0f32];
                l0.hv_train_step(&feats[c], active_n, &sl, &pr, 5e-3, 1e-3, step);
            }
        }
        let mut hits = 0usize;
        for c in 0..8 {
            let mut ts = [-1i32; 8];
            let mut tp = [0.0f32; 8];
            l0.hv_predict(&feats[c], active_n, &mut ts, &mut tp);
            if ts[0] == (100 + c) as i32 && tp[0] > 0.5 {
                hits += 1;
            }
        }
        assert_eq!(hits, 8, "expected 8/8 GPU HotVocab convergence, got {}/8", hits);
    }
}
