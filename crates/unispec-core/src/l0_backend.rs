//! Safe Rust wrapper around `l0/unispec_l0.cpp` (`--features levelzero`).
//! Native Intel Level-Zero (Xe2 / Arc / Battlemage) pre-recorded in-order command-list backend.

use crate::core_1d_s2::{Core1DS2Weights, OnlineAdapter};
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
    );

    fn unispec_l0_select_slot(c: *mut UniSpecL0Ctx, slot_id: i32);
    fn unispec_l0_reset_slot(c: *mut UniSpecL0Ctx, slot_id: i32);
    fn unispec_l0_reset_state(c: *mut UniSpecL0Ctx);

    fn unispec_l0_observe_tokens(
        c: *mut UniSpecL0Ctx,
        token_ids: *const i32,
        num_tokens: usize,
        out_z_steps_or_null: *mut f32,
    );

    fn unispec_l0_propose(
        c: *mut UniSpecL0Ctx,
        k: i32,
        h_raw_or_null: *const f32,
        t1_buf: *const i32,
        t1_len: i32,
        out_drafts: *mut i32,
        out_logps_or_null: *mut f32,
        out_z_eff_or_null: *mut f32,
    );

    fn unispec_l0_propose_batch(
        c: *mut UniSpecL0Ctx,
        batch_size: i32,
        slot_ids: *const i32,
        k: i32,
        h_raws_or_null: *const *const f32,
        t1_bufs: *const i32,
        t1_lens: *const i32,
        out_drafts: *mut i32,
        out_logps_or_null: *mut f32,
        out_z_eff_or_null: *mut f32,
    );

    fn unispec_l0_destroy(c: *mut UniSpecL0Ctx);
}

pub struct L0Core1DS2 {
    ptr: *mut UniSpecL0Ctx,
    d_u: usize,
    last_synced_swaps: usize,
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
                last_synced_swaps: 0,
                ever_synced: false,
            })
        }
    }

    pub fn sync_adapter_if_needed(&mut self, adapter: &OnlineAdapter, swaps: usize) {
        if self.ever_synced && swaps == self.last_synced_swaps {
            return;
        }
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
            );
        }
        self.last_synced_swaps = swaps;
        self.ever_synced = true;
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
        if token_ids.is_empty() {
            return Vec::new();
        }
        if !want_z {
            unsafe {
                unispec_l0_observe_tokens(self.ptr, token_ids.as_ptr(), token_ids.len(), std::ptr::null_mut());
            }
            return Vec::new();
        }
        let mut flat = vec![0.0f32; token_ids.len() * self.d_u];
        unsafe {
            unispec_l0_observe_tokens(self.ptr, token_ids.as_ptr(), token_ids.len(), flat.as_mut_ptr());
        }
        let mut out = Vec::with_capacity(token_ids.len());
        for i in 0..token_ids.len() {
            out.push(flat[i * self.d_u..(i + 1) * self.d_u].to_vec());
        }
        out
    }

    pub fn propose_with_conf(
        &mut self,
        k: usize,
        h_raw: Option<&[f32]>,
        t1_buf: &[i32],
        t1_len: usize,
        out_drafts: &mut [i32],
        out_logps: &mut [f32],
        out_z_eff: &mut [f32],
    ) {
        let h_ptr = h_raw.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        unsafe {
            unispec_l0_propose(
                self.ptr,
                k as i32,
                h_ptr,
                t1_buf.as_ptr(),
                t1_len as i32,
                out_drafts.as_mut_ptr(),
                out_logps.as_mut_ptr(),
                out_z_eff.as_mut_ptr(),
            );
        }
    }

    pub fn propose_batch_with_conf(
        &mut self,
        slot_ids: &[i32],
        k: usize,
        h_ptrs: &[*const f32],
        t1_bufs: &[i32],
        t1_lens: &[i32],
        out_drafts: &mut [i32],
        out_logps: &mut [f32],
        out_z_eff: &mut [f32],
    ) {
        if slot_ids.is_empty() || k == 0 {
            return;
        }
        unsafe {
            unispec_l0_propose_batch(
                self.ptr,
                slot_ids.len() as i32,
                slot_ids.as_ptr(),
                k as i32,
                h_ptrs.as_ptr(),
                t1_bufs.as_ptr(),
                t1_lens.as_ptr(),
                out_drafts.as_mut_ptr(),
                out_logps.as_mut_ptr(),
                out_z_eff.as_mut_ptr(),
            );
        }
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
