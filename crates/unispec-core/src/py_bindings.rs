use crate::ring_store::{
    scrub_secrets, RecordKind, TenantRingStoreManager, Utf8RingStore, DEFAULT_RING_CAPACITY,
};
use crate::shm_ring::{RetentionPolicy, ShmVerifyRing, VerifyTraceRecord};
use crate::suffix_tree::{fast_parallel_tokenize_utf8, DualSuffixEngine, TenantSuffixEngine};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

#[pyclass(name = "Utf8RingStore")]
pub struct PyUtf8RingStore {
    inner: Utf8RingStore,
}

#[pymethods]
impl PyUtf8RingStore {
    #[new]
    #[pyo3(signature = (path, capacity_bytes=DEFAULT_RING_CAPACITY))]
    fn new(path: &str, capacity_bytes: u64) -> PyResult<Self> {
        let inner = Utf8RingStore::open(path, capacity_bytes)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (text, kind=0, session_hash=0))]
    fn append(&mut self, text: &str, kind: u8, session_hash: u64) -> PyResult<usize> {
        self.inner
            .append(text, RecordKind::from(kind), session_hash)
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn flush(&self) -> PyResult<()> {
        self.inner
            .flush()
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn read_all_texts(&self) -> Vec<String> {
        self.inner.read_all_texts()
    }

    fn read_all_records(&self) -> Vec<(u8, u64, u64, String)> {
        self.inner
            .read_all_records()
            .into_iter()
            .map(|r| (r.kind as u8, r.session_hash, r.timestamp_ms, r.text))
            .collect()
    }

    #[getter]
    fn capacity(&self) -> u64 {
        self.inner.capacity()
    }

    #[getter]
    fn total_written(&self) -> u64 {
        self.inner.total_written()
    }

    #[getter]
    fn record_count(&self) -> u64 {
        self.inner.record_count()
    }

    #[getter]
    fn wrapped_count(&self) -> u64 {
        self.inner.wrapped_count()
    }
}

#[pyclass(name = "TenantRingStoreManager")]
pub struct PyTenantRingStoreManager {
    inner: TenantRingStoreManager,
}

#[pymethods]
impl PyTenantRingStoreManager {
    #[new]
    #[pyo3(signature = (root_dir, per_tenant_capacity=DEFAULT_RING_CAPACITY))]
    fn new(root_dir: &str, per_tenant_capacity: u64) -> PyResult<Self> {
        let inner = TenantRingStoreManager::open(root_dir, per_tenant_capacity)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn set_tenant_policy(&mut self, tenant_id: u64, policy: u8) -> PyResult<()> {
        self.inner
            .set_tenant_policy(tenant_id, RetentionPolicy::from(policy))
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn tenant_policy(&self, tenant_id: u64) -> u8 {
        self.inner.tenant_policy(tenant_id) as u8
    }

    #[pyo3(signature = (tenant_id, text, kind=0, session_hash=0))]
    fn append(&mut self, tenant_id: u64, text: &str, kind: u8, session_hash: u64) -> PyResult<usize> {
        self.inner
            .append(tenant_id, text, RecordKind::from(kind), session_hash)
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn read_tenant_texts(&mut self, tenant_id: u64) -> PyResult<Vec<String>> {
        self.inner
            .read_tenant_texts(tenant_id)
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    fn tenant_ring_path(&self, tenant_id: u64) -> String {
        self.inner.tenant_ring_path(tenant_id).to_string_lossy().to_string()
    }

    #[getter]
    fn active_tenant_count(&self) -> usize {
        self.inner.active_tenant_count()
    }
}

#[pyclass(name = "SuffixProposal")]
#[derive(Clone)]
pub struct PySuffixProposal {
    #[pyo3(get)]
    pub draft_tokens: Vec<u32>,
    #[pyo3(get)]
    pub match_len: usize,
    #[pyo3(get)]
    pub confidence: f32,
    #[pyo3(get)]
    pub entropy: f32,
    #[pyo3(get)]
    pub source: u8,
}

#[pyclass(name = "DualSuffixEngine")]
pub struct PyDualSuffixEngine {
    inner: DualSuffixEngine,
}

#[pymethods]
impl PyDualSuffixEngine {
    #[new]
    #[pyo3(signature = (max_depth=32, max_draft_len=16))]
    fn new(max_depth: usize, max_draft_len: usize) -> Self {
        Self {
            inner: DualSuffixEngine::new(max_depth, max_draft_len),
        }
    }

    fn build_global(&mut self, py: Python<'_>, tokens: Vec<u32>) {
        py.allow_threads(|| {
            self.inner.build_global(tokens);
        });
    }

    /// Parallel Rust UTF-8 fast tokenization + global index build (for benchmarking or tokenizer-free fallback).
    #[pyo3(signature = (texts, vocab_mod=65536))]
    fn build_global_from_utf8(&mut self, py: Python<'_>, texts: Vec<String>, vocab_mod: u32) -> usize {
        py.allow_threads(|| {
            let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
            let toks = fast_parallel_tokenize_utf8(&refs, vocab_mod);
            let n = toks.len();
            self.inner.build_global(toks);
            n
        })
    }

    fn update_active(&mut self, req_id: u64, tokens: Vec<u32>) {
        self.inner.update_active(req_id, &tokens);
    }

    fn append_active(&mut self, req_id: u64, delta_tokens: Vec<u32>) {
        self.inner.append_active(req_id, &delta_tokens);
    }

    fn clear_active(&mut self, req_id: u64) {
        self.inner.clear_active(req_id);
    }

    #[pyo3(signature = (req_id, context_tail, max_draft_len=16, tau_suffix=0.65))]
    fn propose(
        &self,
        req_id: u64,
        context_tail: Vec<u32>,
        max_draft_len: usize,
        tau_suffix: f32,
    ) -> PySuffixProposal {
        let p = self
            .inner
            .propose(req_id, &context_tail, max_draft_len, tau_suffix);
        PySuffixProposal {
            draft_tokens: p.draft_tokens,
            match_len: p.match_len,
            confidence: p.confidence,
            entropy: p.entropy,
            source: p.source as u8,
        }
    }

    #[getter]
    fn global_num_tokens(&self) -> usize {
        self.inner.global_num_tokens()
    }

    #[getter]
    fn global_memory_bytes(&self) -> usize {
        self.inner.global_memory_bytes()
    }

    #[getter]
    fn global_bytes_per_token(&self) -> f64 {
        self.inner.global_bytes_per_token()
    }
}

#[pyclass(name = "TenantSuffixEngine")]
pub struct PyTenantSuffixEngine {
    inner: TenantSuffixEngine,
}

#[pymethods]
impl PyTenantSuffixEngine {
    #[new]
    #[pyo3(signature = (max_depth=32, max_draft_len=16))]
    fn new(max_depth: usize, max_draft_len: usize) -> Self {
        Self {
            inner: TenantSuffixEngine::new(max_depth, max_draft_len),
        }
    }

    fn set_tenant_policy(&mut self, tenant_id: u64, policy: u8) {
        self.inner
            .set_tenant_policy(tenant_id, RetentionPolicy::from(policy));
    }

    fn tenant_policy(&self, tenant_id: u64) -> u8 {
        self.inner.tenant_policy(tenant_id) as u8
    }

    fn build_tenant_global(&mut self, py: Python<'_>, tenant_id: u64, tokens: Vec<u32>) -> bool {
        py.allow_threads(|| self.inner.build_tenant_global(tenant_id, tokens))
    }

    fn update_active(&mut self, tenant_id: u64, req_id: u64, tokens: Vec<u32>) {
        self.inner.update_active(tenant_id, req_id, &tokens);
    }

    fn append_active(&mut self, tenant_id: u64, req_id: u64, delta_tokens: Vec<u32>) {
        self.inner.append_active(tenant_id, req_id, &delta_tokens);
    }

    fn clear_active(&mut self, tenant_id: u64, req_id: u64) {
        self.inner.clear_active(tenant_id, req_id);
    }

    fn evict_tenant(&mut self, tenant_id: u64) {
        self.inner.evict_tenant(tenant_id);
    }

    #[pyo3(signature = (tenant_id, req_id, context_tail, max_draft_len=16, tau_suffix=0.65))]
    fn propose(
        &self,
        tenant_id: u64,
        req_id: u64,
        context_tail: Vec<u32>,
        max_draft_len: usize,
        tau_suffix: f32,
    ) -> PySuffixProposal {
        let p = self
            .inner
            .propose(tenant_id, req_id, &context_tail, max_draft_len, tau_suffix);
        PySuffixProposal {
            draft_tokens: p.draft_tokens,
            match_len: p.match_len,
            confidence: p.confidence,
            entropy: p.entropy,
            source: p.source as u8,
        }
    }

    #[getter]
    fn num_tenants(&self) -> usize {
        self.inner.num_tenants()
    }
}

#[pyclass(name = "ShmVerifyRing")]
pub struct PyShmVerifyRing {
    inner: ShmVerifyRing,
}

#[pymethods]
impl PyShmVerifyRing {
    #[staticmethod]
    #[pyo3(signature = (name_or_path, capacity_records=65536, unlink_on_drop=false))]
    fn create(name_or_path: &str, capacity_records: usize, unlink_on_drop: bool) -> PyResult<Self> {
        let mut inner = ShmVerifyRing::create(name_or_path, capacity_records)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        inner.set_unlink_on_drop(unlink_on_drop);
        Ok(Self { inner })
    }

    #[staticmethod]
    fn open(name_or_path: &str) -> PyResult<Self> {
        let inner = ShmVerifyRing::open(name_or_path)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (seq_id, token_id, position, accepted_bitmask, draft_slot, flags, top16_ids, top16_logprobs, session_hash=0, retention_policy=0))]
    fn push(
        &self,
        seq_id: u64,
        token_id: u32,
        position: u32,
        accepted_bitmask: u16,
        draft_slot: u8,
        flags: u8,
        top16_ids: Vec<u32>,
        top16_logprobs: Vec<f32>,
        session_hash: u64,
        retention_policy: u8,
    ) -> PyResult<bool> {
        if top16_ids.len() != 16 || top16_logprobs.len() != 16 {
            return Err(PyValueError::new_err(
                "top16_ids and top16_logprobs must each have length 16",
            ));
        }
        let policy = RetentionPolicy::from(retention_policy);
        if policy != RetentionPolicy::Persist {
            return Ok(false);
        }
        let mut ids = [0u32; 16];
        let mut lps = [0.0f32; 16];
        ids.copy_from_slice(&top16_ids);
        lps.copy_from_slice(&top16_logprobs);
        let mut rec = VerifyTraceRecord::new(
            seq_id,
            token_id,
            position,
            accepted_bitmask,
            draft_slot,
            flags,
            ids,
            lps,
            session_hash,
        );
        rec.set_retention_policy(policy);
        Ok(self.inner.try_push(&rec))
    }

    fn pop_batch(
        &self,
        max_items: usize,
    ) -> Vec<(u64, u32, u32, u16, u8, u8, Vec<u32>, Vec<f32>, u64)> {
        self.inner
            .pop_batch(max_items)
            .into_iter()
            .map(|r| {
                (
                    r.seq_id,
                    r.token_id,
                    r.position,
                    r.accepted_bitmask,
                    r.draft_slot,
                    r.flags,
                    r.top16_ids.to_vec(),
                    r.top16_logprobs_f32().to_vec(),
                    r.session_hash,
                )
            })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[getter]
    fn dropped(&self) -> u64 {
        self.inner.dropped()
    }

    #[getter]
    fn path(&self) -> &str {
        self.inner.path()
    }
}

#[pyfunction]
fn py_scrub_secrets(text: &str) -> String {
    scrub_secrets(text)
}

#[pyfunction]
fn record_size_bytes() -> usize {
    std::mem::size_of::<VerifyTraceRecord>()
}

pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyUtf8RingStore>()?;
    m.add_class::<PyTenantRingStoreManager>()?;
    m.add_class::<PySuffixProposal>()?;
    m.add_class::<PyDualSuffixEngine>()?;
    m.add_class::<PyTenantSuffixEngine>()?;
    m.add_class::<PyShmVerifyRing>()?;
    m.add("RETENTION_PERSIST", RetentionPolicy::Persist as u8)?;
    m.add("RETENTION_SESSION_ONLY", RetentionPolicy::SessionOnly as u8)?;
    m.add("RETENTION_DISABLED", RetentionPolicy::Disabled as u8)?;
    m.add_function(wrap_pyfunction!(py_scrub_secrets, m)?)?;
    m.add_function(wrap_pyfunction!(record_size_bytes, m)?)?;
    Ok(())
}
