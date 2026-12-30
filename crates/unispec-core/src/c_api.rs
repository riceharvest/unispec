//! Zero-Weight 4-Hook C-ABI for `llama.cpp`, `TRT-LLM`, and native C/C++ inference engines.
//! Header: `crates/unispec-core/include/unispec.h`.
//!
//! Thread-safety: `UniSpecHandle` wraps `NativeUniSpecRuntime` in a `std::sync::Mutex` with
//! poison recovery and `catch_unwind` FFI guards so concurrent multi-threaded C/C++ worker pools
//! never trigger Rust UB, data races, or cross-FFI stack unwinding.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;
use std::sync::{Mutex, MutexGuard};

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
    rt: Mutex<NativeUniSpecRuntime>,
}

impl UniSpecHandle {
    #[inline]
    pub(crate) fn new(rt: NativeUniSpecRuntime) -> Self {
        Self { rt: Mutex::new(rt) }
    }

    #[inline]
    pub(crate) fn lock_rt(&self) -> MutexGuard<'_, NativeUniSpecRuntime> {
        match self.rt.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

#[inline]
unsafe fn lock_handle<'a>(h: *mut UniSpecHandle) -> Option<MutexGuard<'a, NativeUniSpecRuntime>> {
    if h.is_null() {
        return None;
    }
    Some((*h).lock_rt())
}

#[inline]
fn ffi_guard<T, F: FnOnce() -> T>(default: T, f: F) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(default)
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
    ffi_guard(std::ptr::null_mut(), || {
        let Some(ckpt_s) = cstr_opt(ckpt_path) else {
            return std::ptr::null_mut();
        };
        if flat_vocab_bytes.is_null() || vocab_offsets.is_null() || vocab_size == 0 {
            return std::ptr::null_mut();
        }
        let Some(offsets_len) = vocab_size.checked_add(1) else {
            return std::ptr::null_mut();
        };
        let offsets = slice::from_raw_parts(vocab_offsets, offsets_len);
        let total_bytes = offsets[vocab_size] as usize;
        let flat = if total_bytes > 0 {
            slice::from_raw_parts(flat_vocab_bytes, total_bytes)
        } else {
            &[]
        };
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
            Ok(rt) => Box::into_raw(Box::new(UniSpecHandle::new(rt))),
            Err(e) => {
                eprintln!("[unispec_mount] error: {}", e);
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn unispec_set_tier1(h: *mut UniSpecHandle, enabled: i32) {
    ffi_guard((), || {
        if let Some(mut rt) = lock_handle(h) {
            rt.enable_tier1 = enabled != 0;
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_warmup_prompt(
    h: *mut UniSpecHandle,
    slot_id: i32,
    prompt_ids: *const i32,
    num_tokens: usize,
) {
    ffi_guard((), || {
        if prompt_ids.is_null() || num_tokens == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let toks = slice::from_raw_parts(prompt_ids, num_tokens);
        rt.warmup_prompt(slot_id, toks);
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_warmup_prompt_hidden(
    h: *mut UniSpecHandle,
    slot_id: i32,
    hidden_rows: *const f32,
    num_rows: usize,
) {
    ffi_guard((), || {
        if hidden_rows.is_null() || num_rows == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        if rt.hidden_dim == 0 {
            return;
        }
        let Some(total) = num_rows.checked_mul(rt.hidden_dim) else {
            return;
        };
        let rows = slice::from_raw_parts(hidden_rows, total);
        rt.warmup_prompt_hidden(slot_id, rows, num_rows);
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_warmup_prompt_hidden_bf16(
    h: *mut UniSpecHandle,
    slot_id: i32,
    hidden_rows_bf16: *const u16,
    num_rows: usize,
) {
    ffi_guard((), || {
        if hidden_rows_bf16.is_null() || num_rows == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        if rt.hidden_dim == 0 {
            return;
        }
        let Some(total) = num_rows.checked_mul(rt.hidden_dim) else {
            return;
        };
        let rows = slice::from_raw_parts(hidden_rows_bf16, total);
        rt.warmup_prompt_hidden_bf16(slot_id, rows, num_rows);
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ingest_context(
    h: *mut UniSpecHandle,
    slot_id: i32,
    token_ids: *const i32,
    num_tokens: usize,
) {
    ffi_guard((), || {
        if token_ids.is_null() || num_tokens == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let toks = slice::from_raw_parts(token_ids, num_tokens);
        rt.ingest_context(slot_id, toks);
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_set_json_schema_keys(
    h: *mut UniSpecHandle,
    slot_id: i32,
    keys_csv_utf8: *const c_char,
) {
    ffi_guard((), || {
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        if let Some(csv) = cstr_opt(keys_csv_utf8) {
            rt.set_json_schema_keys(slot_id, csv);
        }
    });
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
    ffi_guard((), || {
        if token_ids.is_null() || num_tokens == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let toks = slice::from_raw_parts(token_ids, num_tokens);
        let h_opt = if !frontier_hidden_or_null.is_null() && rt.hidden_dim > 0 {
            Some(slice::from_raw_parts(frontier_hidden_or_null, rt.hidden_dim))
        } else {
            None
        };
        let (ti_opt, tlp_opt) = if !top16_ids_or_null.is_null() && !top16_logprobs_or_null.is_null() {
            if let Some(len) = num_tokens.checked_mul(16) {
                (
                    Some(slice::from_raw_parts(top16_ids_or_null, len)),
                    Some(slice::from_raw_parts(top16_logprobs_or_null, len)),
                )
            } else {
                (None, None)
            }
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
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_observe_bf16(
    h: *mut UniSpecHandle,
    slot_id: i32,
    token_ids: *const i32,
    num_tokens: usize,
    num_accepted: i32,
    num_proposed: i32,
    frontier_hidden_bf16_or_null: *const u16,
    top16_ids_or_null: *const i32,
    top16_logprobs_or_null: *const f32,
) {
    ffi_guard((), || {
        if token_ids.is_null() || num_tokens == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let toks = slice::from_raw_parts(token_ids, num_tokens);
        let h_opt = if !frontier_hidden_bf16_or_null.is_null() && rt.hidden_dim > 0 {
            Some(slice::from_raw_parts(frontier_hidden_bf16_or_null, rt.hidden_dim))
        } else {
            None
        };
        let (ti_opt, tlp_opt) = if !top16_ids_or_null.is_null() && !top16_logprobs_or_null.is_null() {
            if let Some(len) = num_tokens.checked_mul(16) {
                (
                    Some(slice::from_raw_parts(top16_ids_or_null, len)),
                    Some(slice::from_raw_parts(top16_logprobs_or_null, len)),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        rt.observe_bf16(
            slot_id,
            toks,
            num_accepted,
            num_proposed,
            h_opt,
            ti_opt,
            tlp_opt,
        );
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_observe_stream(
    h: *mut UniSpecHandle,
    slot_id: i32,
    token_ids: *const i32,
    num_tokens: usize,
    num_accepted: i32,
    num_proposed: i32,
    hidden_rows_or_null: *const f32,
    num_hidden_rows: usize,
    top16_ids_or_null: *const i32,
    top16_logprobs_or_null: *const f32,
) {
    ffi_guard((), || {
        if token_ids.is_null() || num_tokens == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let toks = slice::from_raw_parts(token_ids, num_tokens);
        let (h_opt, n_rows) = if !hidden_rows_or_null.is_null() && num_hidden_rows > 0 && rt.hidden_dim > 0 {
            if let Some(total) = num_hidden_rows.checked_mul(rt.hidden_dim) {
                (
                    Some(slice::from_raw_parts(hidden_rows_or_null, total)),
                    num_hidden_rows,
                )
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        };
        let (ti_opt, tlp_opt) = if !top16_ids_or_null.is_null() && !top16_logprobs_or_null.is_null() {
            if let Some(len) = num_tokens.checked_mul(16) {
                (
                    Some(slice::from_raw_parts(top16_ids_or_null, len)),
                    Some(slice::from_raw_parts(top16_logprobs_or_null, len)),
                )
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        rt.observe_stream(
            slot_id,
            toks,
            num_accepted,
            num_proposed,
            h_opt,
            n_rows,
            ti_opt,
            tlp_opt,
        );
    });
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
    ffi_guard((), || {
        if token_ids.is_null() || num_tokens == 0 {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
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
    });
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
    ffi_guard(0, || {
        if dir_path_utf8.is_null() {
            return 0;
        }
        let Some(mut rt) = lock_handle(h) else {
            return 0;
        };
        let Ok(s) = CStr::from_ptr(dir_path_utf8).to_str() else {
            return 0;
        };
        rt.ingest_workspace_dir(Path::new(s), max_bytes)
    })
}

#[repr(C)]
pub struct UniSpecBestFirstTree {
    pub tokens: [i32; 16],
    pub parents: [i32; 16],
    pub depths: [i32; 16],
    pub masks: [u32; 16],
    pub n_nodes: usize,
    pub k_primary: usize,
    pub is_chain: i32,
}

#[no_mangle]
pub unsafe extern "C" fn unispec_expand_best_first_tree(
    h: *mut UniSpecHandle,
    slot_id: i32,
    budget: usize,
    out_tree: *mut UniSpecBestFirstTree,
) -> usize {
    ffi_guard(0, || {
        if out_tree.is_null() || budget == 0 {
            return 0;
        }
        let Some(mut rt) = lock_handle(h) else {
            return 0;
        };
        let td = rt.expand_best_first_tree(slot_id, budget);
        *out_tree = UniSpecBestFirstTree {
            tokens: td.tokens,
            parents: td.parents,
            depths: td.depths,
            masks: td.masks,
            n_nodes: td.n_nodes,
            k_primary: td.k_primary,
            is_chain: if td.is_chain { 1 } else { 0 },
        };
        td.n_nodes.saturating_sub(1)
    })
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose_best_first_tree(
    h: *mut UniSpecHandle,
    slot_id: i32,
    budget: usize,
    out_tree: *mut UniSpecBestFirstTree,
) -> usize {
    ffi_guard(0, || {
        if out_tree.is_null() || budget == 0 {
            return 0;
        }
        let Some(mut rt) = lock_handle(h) else {
            return 0;
        };
        let td = rt.propose_best_first_tree(slot_id, budget);
        *out_tree = UniSpecBestFirstTree {
            tokens: td.tokens,
            parents: td.parents,
            depths: td.depths,
            masks: td.masks,
            n_nodes: td.n_nodes,
            k_primary: td.k_primary,
            is_chain: if td.is_chain { 1 } else { 0 },
        };
        td.n_nodes.saturating_sub(1)
    })
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose_tree(
    h: *mut UniSpecHandle,
    slot_id: i32,
    k_max: usize,
    out_tree: *mut UniSpecTreeDraft,
) -> usize {
    ffi_guard(0, || {
        if out_tree.is_null() || k_max == 0 {
            return 0;
        }
        let Some(mut rt) = lock_handle(h) else {
            return 0;
        };
        let td = rt.propose_tree(slot_id, k_max);
        *out_tree = UniSpecTreeDraft {
            primary_ids: td.primary_ids,
            k_primary: td.k_primary,
            alt_tok0: td.alt_tok0,
            alt_ratio: td.alt_ratio,
            has_fork: if td.has_fork { 1 } else { 0 },
        };
        td.k_primary + if td.has_fork { 1 } else { 0 }
    })
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose(
    h: *mut UniSpecHandle,
    slot_id: i32,
    k_max: usize,
    out_draft_ids: *mut i32,
) -> usize {
    ffi_guard(0, || {
        if out_draft_ids.is_null() || k_max == 0 {
            return 0;
        }
        let Some(mut rt) = lock_handle(h) else {
            return 0;
        };
        let out = slice::from_raw_parts_mut(out_draft_ids, k_max);
        rt.propose(slot_id, k_max, out)
    })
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
    ffi_guard((), || {
        if batch_size == 0
            || slot_ids.is_null()
            || token_ids_ptrs.is_null()
            || token_lens.is_null()
            || num_accepted.is_null()
            || num_proposed.is_null()
        {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let sids = slice::from_raw_parts(slot_ids, batch_size);
        let tptrs = slice::from_raw_parts(token_ids_ptrs, batch_size);
        let tlens = slice::from_raw_parts(token_lens, batch_size);
        let nacc = slice::from_raw_parts(num_accepted, batch_size);
        let nprop = slice::from_raw_parts(num_proposed, batch_size);
        let mut tok_slices: Vec<&[i32]> = Vec::with_capacity(batch_size);
        let mut b_sids: Vec<i32> = Vec::with_capacity(batch_size);
        let mut b_nacc: Vec<i32> = Vec::with_capacity(batch_size);
        let mut b_nprop: Vec<i32> = Vec::with_capacity(batch_size);
        let mut b_hs: Vec<Option<&[f32]>> = Vec::with_capacity(batch_size);
        let mut b_tis: Vec<Option<&[i32]>> = Vec::with_capacity(batch_size);
        let mut b_tlps: Vec<Option<&[f32]>> = Vec::with_capacity(batch_size);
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
                    if let Some(len) = tlens[b].checked_mul(16) {
                        (
                            Some(slice::from_raw_parts(tip, len)),
                            Some(slice::from_raw_parts(tlpp, len)),
                        )
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            b_sids.push(sids[b]);
            tok_slices.push(toks);
            b_nacc.push(nacc[b]);
            b_nprop.push(nprop[b]);
            b_hs.push(h_opt);
            b_tis.push(ti_opt);
            b_tlps.push(tlp_opt);
        }
        let t0 = std::time::Instant::now();
        rt.observe_batch(&b_sids, &tok_slices, &b_nacc, &b_nprop, &b_hs, &b_tis, &b_tlps);
        if std::env::var_os("XE_US_PROF").is_some() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let us = t0.elapsed().as_micros() as u64;
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let tot = US.fetch_add(us, std::sync::atomic::Ordering::Relaxed) + us;
            if n % 50 == 0 {
                eprintln!("[us_core] observe_batch B={} avg={:.2}ms", b_sids.len(), (tot as f64 / n as f64) / 1000.0);
                N.store(0, std::sync::atomic::Ordering::Relaxed);
                US.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_observe_stream_batch(
    h: *mut UniSpecHandle,
    batch_size: usize,
    slot_ids: *const i32,
    token_ids_ptrs: *const *const i32,
    token_lens: *const usize,
    num_accepted: *const i32,
    num_proposed: *const i32,
    hidden_rows_ptrs: *const *const f32,
    hidden_row_counts: *const usize,
    top16_ids_ptrs: *const *const i32,
    top16_logprobs_ptrs: *const *const f32,
) {
    ffi_guard((), || {
        if batch_size == 0
            || slot_ids.is_null()
            || token_ids_ptrs.is_null()
            || token_lens.is_null()
            || num_accepted.is_null()
            || num_proposed.is_null()
        {
            return;
        }
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let sids = slice::from_raw_parts(slot_ids, batch_size);
        let tptrs = slice::from_raw_parts(token_ids_ptrs, batch_size);
        let tlens = slice::from_raw_parts(token_lens, batch_size);
        let nacc = slice::from_raw_parts(num_accepted, batch_size);
        let nprop = slice::from_raw_parts(num_proposed, batch_size);
        let mut tok_slices: Vec<&[i32]> = Vec::with_capacity(batch_size);
        let mut b_sids: Vec<i32> = Vec::with_capacity(batch_size);
        let mut b_nacc: Vec<i32> = Vec::with_capacity(batch_size);
        let mut b_nprop: Vec<i32> = Vec::with_capacity(batch_size);
        let mut b_hs: Vec<Option<(&[f32], usize)>> = Vec::with_capacity(batch_size);
        let mut b_tis: Vec<Option<&[i32]>> = Vec::with_capacity(batch_size);
        let mut b_tlps: Vec<Option<&[f32]>> = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            if tptrs[b].is_null() || tlens[b] == 0 {
                continue;
            }
            let toks = slice::from_raw_parts(tptrs[b], tlens[b]);
            let h_opt = if !hidden_rows_ptrs.is_null() && !hidden_row_counts.is_null() && rt.hidden_dim > 0 {
                let hp = *hidden_rows_ptrs.add(b);
                let nr = *hidden_row_counts.add(b);
                if !hp.is_null() && nr > 0 {
                    nr.checked_mul(rt.hidden_dim)
                        .map(|total| (slice::from_raw_parts(hp, total), nr))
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
                    if let Some(len) = tlens[b].checked_mul(16) {
                        (
                            Some(slice::from_raw_parts(tip, len)),
                            Some(slice::from_raw_parts(tlpp, len)),
                        )
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            b_sids.push(sids[b]);
            tok_slices.push(toks);
            b_nacc.push(nacc[b]);
            b_nprop.push(nprop[b]);
            b_hs.push(h_opt);
            b_tis.push(ti_opt);
            b_tlps.push(tlp_opt);
        }
        rt.observe_stream_batch(&b_sids, &tok_slices, &b_nacc, &b_nprop, &b_hs, &b_tis, &b_tlps);
    });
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
    ffi_guard((), || {
        if batch_size == 0
            || slot_ids.is_null()
            || out_drafts.is_null()
            || out_k_eff.is_null()
            || k_max == 0
        {
            return;
        }
        let Some(total_drafts) = batch_size.checked_mul(k_max) else {
            return;
        };
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let sids = slice::from_raw_parts(slot_ids, batch_size);
        let drafts_all = slice::from_raw_parts_mut(out_drafts, total_drafts);
        let keffs = slice::from_raw_parts_mut(out_k_eff, batch_size);
        let t0 = std::time::Instant::now();
        rt.propose_batch(sids, k_max, drafts_all, keffs);
        if std::env::var_os("XE_US_PROF").is_some() {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let us = t0.elapsed().as_micros() as u64;
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let tot = US.fetch_add(us, std::sync::atomic::Ordering::Relaxed) + us;
            if n % 50 == 0 {
                eprintln!("[us_core] propose_batch B={} k={} avg={:.2}ms", batch_size, k_max, (tot as f64 / n as f64) / 1000.0);
                N.store(0, std::sync::atomic::Ordering::Relaxed);
                US.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose_dynamic_burst(
    h: *mut UniSpecHandle,
    slot_id: i32,
    k_neural: usize,
    max_burst: usize,
    out_draft_ids: *mut i32,
    out_n_lookup: *mut usize,
) -> usize {
    ffi_guard(0, || {
        if out_draft_ids.is_null() || max_burst == 0 {
            if !out_n_lookup.is_null() {
                *out_n_lookup = 0;
            }
            return 0;
        }
        let Some(mut rt) = lock_handle(h) else {
            if !out_n_lookup.is_null() {
                *out_n_lookup = 0;
            }
            return 0;
        };
        let out = slice::from_raw_parts_mut(out_draft_ids, max_burst);
        let (k_eff, n_lkp) = rt.propose_dynamic_burst(slot_id, k_neural, max_burst, out);
        if !out_n_lookup.is_null() {
            *out_n_lookup = n_lkp;
        }
        k_eff
    })
}

#[no_mangle]
pub unsafe extern "C" fn unispec_propose_dynamic_burst_batch(
    h: *mut UniSpecHandle,
    batch_size: usize,
    slot_ids: *const i32,
    k_neural: usize,
    max_burst: usize,
    out_drafts: *mut i32,
    out_k_eff: *mut usize,
    out_n_lookup: *mut usize,
) {
    ffi_guard((), || {
        if batch_size == 0
            || slot_ids.is_null()
            || out_drafts.is_null()
            || out_k_eff.is_null()
            || max_burst == 0
        {
            return;
        }
        let Some(total_drafts) = batch_size.checked_mul(max_burst) else {
            return;
        };
        let Some(mut rt) = lock_handle(h) else {
            return;
        };
        let sids = slice::from_raw_parts(slot_ids, batch_size);
        let drafts_all = slice::from_raw_parts_mut(out_drafts, total_drafts);
        let keffs = slice::from_raw_parts_mut(out_k_eff, batch_size);
        let mut dummy_lkp = vec![0usize; batch_size];
        let nlkps = if out_n_lookup.is_null() {
            dummy_lkp.as_mut_slice()
        } else {
            slice::from_raw_parts_mut(out_n_lookup, batch_size)
        };
        rt.propose_dynamic_burst_batch(sids, k_neural, max_burst, drafts_all, keffs, nlkps);
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_on_finish(h: *mut UniSpecHandle, slot_id: i32) {
    ffi_guard((), || {
        if let Some(mut rt) = lock_handle(h) {
            rt.on_finish(slot_id);
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_set_slot_tenant(
    h: *mut UniSpecHandle,
    slot_id: i32,
    tenant_id_or_null: *const c_char,
) {
    ffi_guard((), || {
        if let Some(mut rt) = lock_handle(h) {
            let tid = cstr_opt(tenant_id_or_null);
            rt.set_slot_tenant(slot_id, tid);
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_reset_tenant(
    h: *mut UniSpecHandle,
    tenant_id: *const c_char,
) -> usize {
    ffi_guard(0, || {
        let Some(tid) = cstr_opt(tenant_id) else {
            return 0;
        };
        let Some(mut rt) = lock_handle(h) else {
            return 0;
        };
        rt.reset_tenant(tid)
    })
}

#[no_mangle]
pub unsafe extern "C" fn unispec_get_watchdog_rollbacks(h: *mut UniSpecHandle) -> usize {
    ffi_guard(0, || {
        let Some(rt) = lock_handle(h) else {
            return 0;
        };
        rt.watchdog_rollbacks
    })
}

#[no_mangle]
pub unsafe extern "C" fn unispec_get_stats(h: *mut UniSpecHandle, out: *mut UniSpecStats) {
    ffi_guard((), || {
        if out.is_null() {
            return;
        }
        let Some(rt) = lock_handle(h) else {
            return;
        };
        let (swaps, steps, ema_c, ing) = rt.trainer.stats();
        *out = UniSpecStats {
            swaps_applied: swaps,
            train_steps_done: steps,
            ema_count: ema_c,
            total_ingested: ing,
            alpha_ema: rt.alpha_ema,
        };
    });
}

#[no_mangle]
pub unsafe extern "C" fn unispec_free(h: *mut UniSpecHandle) {
    ffi_guard((), || {
        if !h.is_null() {
            drop(Box::from_raw(h));
        }
    });
}
