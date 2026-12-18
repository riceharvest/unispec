//! Zero-Weight 4-Hook C-ABI for `llama.cpp`, `TRT-LLM`, and native C/C++ inference engines.
//! Header: `crates/unispec-core/include/unispec.h`.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::path::Path;
use std::slice;

use crate::runtime::{NativeUniSpecRuntime, DEFAULT_MAX_SLOTS};

#[repr(C)]
pub struct UniSpecStats {
    pub swaps_applied: usize,
    pub train_steps_done: usize,
    pub ema_count: i64,
    pub total_ingested: usize,
    pub alpha_ema: f32,
}

pub struct UniSpecHandle {
    pub rt: NativeUniSpecRuntime,
}

unsafe fn cstr_opt<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok().filter(|s| !s.is_empty())
}

#[no_mangle]
pub unsafe extern "C" fn unispec_mount(
    ckpt_path: *const c_char,
    flat_vocab_bytes: *const u8,
    vocab_offsets: *const u32,
    vocab_size: usize,
    eos_ids: *const i32,
    num_eos: usize,
    hidden_dim: usize,
    adapter_cache_dir: *const c_char,
    model_id: *const c_char,
) -> *mut UniSpecHandle {
    let Some(ckpt_s) = cstr_opt(ckpt_path) else {
        return std::ptr::null_mut();
    };
    if flat_vocab_bytes.is_null() || vocab_offsets.is_null() || vocab_size == 0 {
        return std::ptr::null_mut();
    }
    let offsets = slice::from_raw_parts(vocab_offsets, vocab_size + 1);
    let total_bytes = offsets[vocab_size] as usize;
    let flat = slice::from_raw_parts(flat_vocab_bytes, total_bytes);
    let mut vocab_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        let a = offsets[i] as usize;
        let b = offsets[i + 1] as usize;
        if b >= a && b <= total_bytes {
            vocab_bytes.push(flat[a..b].to_vec());
        } else {
            vocab_bytes.push(Vec::new());
        }
    }
    let eos_slice = if !eos_ids.is_null() && num_eos > 0 {
        slice::from_raw_parts(eos_ids, num_eos)
    } else {
        &[]
    };
    let cache_dir = cstr_opt(adapter_cache_dir).map(Path::new);
    let mid = cstr_opt(model_id);

    match NativeUniSpecRuntime::mount(
        Path::new(ckpt_s),
        &vocab_bytes,
        eos_slice,
        hidden_dim,
        cache_dir,
        mid,
        DEFAULT_MAX_SLOTS,
        true,
    ) {
        Ok(rt) => Box::into_raw(Box::new(UniSpecHandle { rt })),
        Err(e) => {
            eprintln!("[unispec_mount] error: {}", e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_set_tier1(h: *mut UniSpecHandle, enabled: i32) {
    if !h.is_null() {
        (*h).rt.enable_tier1 = enabled != 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_warmup_prompt(
    h: *mut UniSpecHandle,
    slot_id: i32,
    prompt_ids: *const i32,
    num_tokens: usize,
) {
    if h.is_null() || prompt_ids.is_null() || num_tokens == 0 {
        return;
    }
    let toks = slice::from_raw_parts(prompt_ids, num_tokens);
    (*h).rt.warmup_prompt(slot_id, toks);
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ingest_context(
    h: *mut UniSpecHandle,
    slot_id: i32,
    token_ids: *const i32,
    num_tokens: usize,
) {
    if h.is_null() || token_ids.is_null() || num_tokens == 0 {
        return;
    }
    let toks = slice::from_raw_parts(token_ids, num_tokens);
    (*h).rt.ingest_context(slot_id, toks);
}

#[no_mangle]
pub unsafe extern "C" fn unispec_set_json_schema_keys(
    h: *mut UniSpecHandle,
    slot_id: i32,
    keys_csv_utf8: *const c_char,
) {
    if h.is_null() {
        return;
    }
    if let Some(csv) = cstr_opt(keys_csv_utf8) {
        (*h).rt.set_json_schema_keys(slot_id, csv);
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_observe(
    h: *mut UniSpecHandle,
    slot_id: i32,
    token_ids: *const i32,
    num_tokens: usize,
    num_accepted: i32,
    num_proposed: i32,
    frontier_hidden_or_null: *const f32,
    top16_ids_or_null: *const i32,
    top16_logprobs_or_null: *const f32,
) {
    if h.is_null() || token_ids.is_null() || num_tokens == 0 {
        return;
    }
    let rt = &mut (*h).rt;
    let toks = slice::from_raw_parts(token_ids, num_tokens);
    let h_opt = if !frontier_hidden_or_null.is_null() && rt.hidden_dim > 0 {
        Some(slice::from_raw_parts(frontier_hidden_or_null, rt.hidden_dim))
    } else {
        None
    };
    let (ti_opt, tlp_opt) = if !top16_ids_or_null.is_null() && !top16_logprobs_or_null.is_null() {
        let len = num_tokens * 16;
        (
            Some(slice::from_raw_parts(top16_ids_or_null, len)),
            Some(slice::from_raw_parts(top16_logprobs_or_null, len)),
        )
    } else {
        (None, None)
    };
    rt.observe(
        slot_id,
        toks,
        num_accepted,
        num_proposed,
        h_opt,
        ti_opt,
        tlp_opt,
    );
}

#[no_mangle]
pub unsafe extern "C" fn unispec_observe_cuda(
    h: *mut UniSpecHandle,
    slot_id: i32,
    token_ids: *const i32,
    num_tokens: usize,
    num_accepted: i32,
    num_proposed: i32,
    d_hidden_or_null: *const f32,
    d_logits_base_or_null: *const f32,
    logits_stride: i64,
) {
    if h.is_null() || token_ids.is_null() || num_tokens == 0 {
        return;
    }
    let rt = &mut (*h).rt;
    let toks = slice::from_raw_parts(token_ids, num_tokens);
    rt.observe_cuda(
        slot_id,
        toks,
        num_accepted,
        num_proposed,
        d_hidden_or_null,
        d_logits_base_or_null,
        logits_stride,
    );
}

#[repr(C)]
pub struct UniSpecTreeDraft {
    pub primary_ids: [i32; 8],
    pub k_primary: usize,
    pub alt_tok0: i32,
    pub alt_ratio: f32,
    pub has_fork: i32,
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ingest_workspace_dir(
    h: *mut UniSpecHandle,
    dir_path_utf8: *const c_char,
    max_bytes: usize,
) -> usize {
    if h.is_null() || dir_path_utf8.is_null() {
        return 0;
    }
    let Ok(s) = CStr::from_ptr(dir_path_utf8).to_str() else {
        return 0;
    };
    (*h).rt.ingest_workspace_dir(Path::new(s), max_bytes)
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose_tree(
    h: *mut UniSpecHandle,
    slot_id: i32,
    k_max: usize,
    out_tree: *mut UniSpecTreeDraft,
) -> usize {
    if h.is_null() || out_tree.is_null() || k_max == 0 {
        return 0;
    }
    let td = (*h).rt.propose_tree(slot_id, k_max);
    *out_tree = UniSpecTreeDraft {
        primary_ids: td.primary_ids,
        k_primary: td.k_primary,
        alt_tok0: td.alt_tok0,
        alt_ratio: td.alt_ratio,
        has_fork: if td.has_fork { 1 } else { 0 },
    };
    td.k_primary + if td.has_fork { 1 } else { 0 }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose(
    h: *mut UniSpecHandle,
    slot_id: i32,
    k_max: usize,
    out_draft_ids: *mut i32,
) -> usize {
    if h.is_null() || out_draft_ids.is_null() || k_max == 0 {
        return 0;
    }
    let out = slice::from_raw_parts_mut(out_draft_ids, k_max);
    (*h).rt.propose(slot_id, k_max, out)
}

#[no_mangle]
pub unsafe extern "C" fn unispec_observe_batch(
    h: *mut UniSpecHandle,
    batch_size: usize,
    slot_ids: *const i32,
    token_ids_ptrs: *const *const i32,
    token_lens: *const usize,
    num_accepted: *const i32,
    num_proposed: *const i32,
    frontier_hidden_ptrs: *const *const f32,
    top16_ids_ptrs: *const *const i32,
    top16_logprobs_ptrs: *const *const f32,
) {
    if h.is_null()
        || batch_size == 0
        || slot_ids.is_null()
        || token_ids_ptrs.is_null()
        || token_lens.is_null()
        || num_accepted.is_null()
        || num_proposed.is_null()
    {
        return;
    }
    let rt = &mut (*h).rt;
    let sids = slice::from_raw_parts(slot_ids, batch_size);
    let tptrs = slice::from_raw_parts(token_ids_ptrs, batch_size);
    let tlens = slice::from_raw_parts(token_lens, batch_size);
    let nacc = slice::from_raw_parts(num_accepted, batch_size);
    let nprop = slice::from_raw_parts(num_proposed, batch_size);
    for b in 0..batch_size {
        if tptrs[b].is_null() || tlens[b] == 0 {
            continue;
        }
        let toks = slice::from_raw_parts(tptrs[b], tlens[b]);
        let h_opt = if !frontier_hidden_ptrs.is_null() && rt.hidden_dim > 0 {
            let hp = *frontier_hidden_ptrs.add(b);
            if !hp.is_null() {
                Some(slice::from_raw_parts(hp, rt.hidden_dim))
            } else {
                None
            }
        } else {
            None
        };
        let (ti_opt, tlp_opt) = if !top16_ids_ptrs.is_null() && !top16_logprobs_ptrs.is_null() {
            let tip = *top16_ids_ptrs.add(b);
            let tlpp = *top16_logprobs_ptrs.add(b);
            if !tip.is_null() && !tlpp.is_null() {
                let len = tlens[b] * 16;
                (
                    Some(slice::from_raw_parts(tip, len)),
                    Some(slice::from_raw_parts(tlpp, len)),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        rt.observe(sids[b], toks, nacc[b], nprop[b], h_opt, ti_opt, tlp_opt);
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose_batch(
    h: *mut UniSpecHandle,
    batch_size: usize,
    slot_ids: *const i32,
    k_max: usize,
    out_drafts: *mut i32,
    out_k_eff: *mut usize,
) {
    if h.is_null()
        || batch_size == 0
        || slot_ids.is_null()
        || out_drafts.is_null()
        || out_k_eff.is_null()
        || k_max == 0
    {
        return;
    }
    let rt = &mut (*h).rt;
    let sids = slice::from_raw_parts(slot_ids, batch_size);
    let drafts_all = slice::from_raw_parts_mut(out_drafts, batch_size * k_max);
    let keffs = slice::from_raw_parts_mut(out_k_eff, batch_size);
    for b in 0..batch_size {
        keffs[b] = rt.propose(sids[b], k_max, &mut drafts_all[b * k_max..(b + 1) * k_max]);
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_on_finish(h: *mut UniSpecHandle, slot_id: i32) {
    if !h.is_null() {
        (*h).rt.on_finish(slot_id);
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_get_stats(h: *mut UniSpecHandle, out: *mut UniSpecStats) {
    if h.is_null() || out.is_null() {
        return;
    }
    let rt = &(*h).rt;
    let (swaps, steps, ema_c, ing) = rt.trainer.stats();
    *out = UniSpecStats {
        swaps_applied: swaps,
        train_steps_done: steps,
        ema_count: ema_c,
        total_ingested: ing,
        alpha_ema: rt.alpha_ema,
    };
}

#[no_mangle]
pub unsafe extern "C" fn unispec_free(h: *mut UniSpecHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}
