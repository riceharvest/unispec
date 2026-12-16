use crate::ring_store::{RecordKind, Utf8RingStore};
use crate::shm_ring::{ShmVerifyRing, VerifyTraceRecord};
use crate::suffix_tree::DualSuffixEngine;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::ptr;

#[repr(C)]
pub struct UniSpecSuffixProposalC {
    pub draft_tokens: [u32; 32],
    pub num_tokens: u32,
    pub match_len: u32,
    pub confidence: f32,
    pub entropy: f32,
    pub source: u8,
    pub _pad: [u8; 3],
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ring_open(
    path: *const c_char,
    capacity_bytes: u64,
) -> *mut Utf8RingStore {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Ok(cstr) = CStr::from_ptr(path).to_str() else {
        return ptr::null_mut();
    };
    match Utf8RingStore::open(cstr, capacity_bytes) {
        Ok(store) => Box::into_raw(Box::new(store)),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ring_append(
    store: *mut Utf8RingStore,
    utf8_data: *const u8,
    utf8_len: usize,
    kind: u8,
    session_hash: u64,
) -> i32 {
    if store.is_null() || utf8_data.is_null() {
        return -1;
    }
    let slice = std::slice::from_raw_parts(utf8_data, utf8_len);
    let Ok(text) = std::str::from_utf8(slice) else {
        return -2;
    };
    match (*store).append(text, RecordKind::from(kind), session_hash) {
        Ok(n) => n as i32,
        Err(_) => -3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ring_total_written(store: *const Utf8RingStore) -> u64 {
    if store.is_null() {
        return 0;
    }
    (*store).total_written()
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ring_record_count(store: *const Utf8RingStore) -> u64 {
    if store.is_null() {
        return 0;
    }
    (*store).record_count()
}

#[no_mangle]
pub unsafe extern "C" fn unispec_ring_close(store: *mut Utf8RingStore) {
    if !store.is_null() {
        drop(Box::from_raw(store));
    }
}

#[no_mangle]
pub extern "C" fn unispec_suffix_new(
    max_depth: u32,
    max_draft_len: u32,
) -> *mut DualSuffixEngine {
    Box::into_raw(Box::new(DualSuffixEngine::new(
        max_depth as usize,
        max_draft_len as usize,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn unispec_suffix_build_global(
    engine: *mut DualSuffixEngine,
    tokens: *const u32,
    num_tokens: usize,
) -> i32 {
    if engine.is_null() || (tokens.is_null() && num_tokens > 0) {
        return -1;
    }
    let slice = if num_tokens == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(tokens, num_tokens)
    };
    (*engine).build_global(slice.to_vec());
    0
}

#[no_mangle]
pub unsafe extern "C" fn unispec_suffix_update_active(
    engine: *mut DualSuffixEngine,
    req_id: u64,
    tokens: *const u32,
    num_tokens: usize,
) -> i32 {
    if engine.is_null() || (tokens.is_null() && num_tokens > 0) {
        return -1;
    }
    let slice = if num_tokens == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(tokens, num_tokens)
    };
    (*engine).update_active(req_id, slice);
    0
}

#[no_mangle]
pub unsafe extern "C" fn unispec_suffix_clear_active(engine: *mut DualSuffixEngine, req_id: u64) {
    if !engine.is_null() {
        (*engine).clear_active(req_id);
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_suffix_propose(
    engine: *const DualSuffixEngine,
    req_id: u64,
    context_tail: *const u32,
    context_len: usize,
    max_draft_len: u32,
    tau_suffix: f32,
) -> UniSpecSuffixProposalC {
    let mut out = UniSpecSuffixProposalC {
        draft_tokens: [0; 32],
        num_tokens: 0,
        match_len: 0,
        confidence: 0.0,
        entropy: f32::INFINITY,
        source: 0,
        _pad: [0; 3],
    };
    if engine.is_null() || (context_tail.is_null() && context_len > 0) {
        return out;
    }
    let tail = if context_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(context_tail, context_len)
    };
    let prop = (*engine).propose(req_id, tail, max_draft_len as usize, tau_suffix);
    let n = prop.draft_tokens.len().min(32);
    out.draft_tokens[..n].copy_from_slice(&prop.draft_tokens[..n]);
    out.num_tokens = n as u32;
    out.match_len = prop.match_len as u32;
    out.confidence = prop.confidence;
    out.entropy = prop.entropy;
    out.source = prop.source as u8;
    out
}

#[no_mangle]
pub unsafe extern "C" fn unispec_suffix_global_bytes(engine: *const DualSuffixEngine) -> u64 {
    if engine.is_null() {
        return 0;
    }
    (*engine).global_memory_bytes() as u64
}

#[no_mangle]
pub unsafe extern "C" fn unispec_suffix_free(engine: *mut DualSuffixEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_shm_create(
    name_or_path: *const c_char,
    capacity_records: u32,
) -> *mut ShmVerifyRing {
    if name_or_path.is_null() {
        return ptr::null_mut();
    }
    let Ok(name) = CStr::from_ptr(name_or_path).to_str() else {
        return ptr::null_mut();
    };
    match ShmVerifyRing::create(name, capacity_records as usize) {
        Ok(r) => Box::into_raw(Box::new(r)),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_shm_open(name_or_path: *const c_char) -> *mut ShmVerifyRing {
    if name_or_path.is_null() {
        return ptr::null_mut();
    }
    let Ok(name) = CStr::from_ptr(name_or_path).to_str() else {
        return ptr::null_mut();
    };
    match ShmVerifyRing::open(name) {
        Ok(r) => Box::into_raw(Box::new(r)),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_shm_push(
    ring: *mut ShmVerifyRing,
    record: *const VerifyTraceRecord,
) -> i32 {
    if ring.is_null() || record.is_null() {
        return -1;
    }
    if (*ring).try_push(&*record) {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_shm_pop(
    ring: *mut ShmVerifyRing,
    out_record: *mut VerifyTraceRecord,
) -> i32 {
    if ring.is_null() || out_record.is_null() {
        return -1;
    }
    match (*ring).try_pop() {
        Some(r) => {
            *out_record = r;
            1
        }
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn unispec_shm_dropped(ring: *const ShmVerifyRing) -> u64 {
    if ring.is_null() {
        return 0;
    }
    (*ring).dropped()
}

#[no_mangle]
pub unsafe extern "C" fn unispec_shm_close(ring: *mut ShmVerifyRing) {
    if !ring.is_null() {
        drop(Box::from_raw(ring));
    }
}
