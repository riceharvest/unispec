use crate::shm_ring::RetentionPolicy;
use memmap2::{MmapMut, MmapOptions};
use once_cell::sync::Lazy;
use regex::Regex;
use rustc_hash::FxHashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const RING_MAGIC: &[u8; 8] = b"USPCRING";
pub const RING_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const RECORD_MAGIC: u32 = 0x5553_5243; // "USRC"
pub const WRAP_SENTINEL: u32 = 0xFFFF_FFFF;
pub const RECORD_HEADER_SIZE: usize = 24;
pub const DEFAULT_RING_CAPACITY: u64 = 256 * 1024 * 1024; // 256 MB
const CROSS_BOUNDARY_LOOKBACK: usize = 128;

/// Record kind tags persisted in the UTF-8 workload store.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordKind {
    Prompt = 0,
    Completion = 1,
    CodeDiff = 2,
    ToolJson = 3,
}

impl From<u8> for RecordKind {
    fn from(v: u8) -> Self {
        match v {
            0 => RecordKind::Prompt,
            1 => RecordKind::Completion,
            2 => RecordKind::CodeDiff,
            3 => RecordKind::ToolJson,
            _ => RecordKind::Prompt,
        }
    }
}

/// Fast compiled secret scrubber that redacts API keys, bearer tokens, and private keys
/// before text is persisted into the mmap UTF-8 workload ring.
static SECRET_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    vec![
        // OpenAI / Anthropic / Stripe style keys
        Regex::new(r"\b(?:sk|pk|rk)-(?:proj-|ant-api\d+-|live-|test-)?[A-Za-z0-9_\-]{16,}\b")
            .unwrap(),
        // GitHub tokens
        Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b").unwrap(),
        Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b").unwrap(),
        // AWS access key IDs
        Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b").unwrap(),
        // HuggingFace tokens
        Regex::new(r"\bhf_[A-Za-z0-9]{20,}\b").unwrap(),
        // Slack tokens
        Regex::new(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b").unwrap(),
        // Google API keys
        Regex::new(r"\bAIza[0-9A-Za-z\-_]{30,}\b").unwrap(),
        // Bearer tokens
        Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9\-\._~\+/]{16,}=*\b").unwrap(),
        // PEM private key blocks
        Regex::new(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")
            .unwrap(),
    ]
});

fn maybe_contains_secret_marker(input: &str) -> bool {
    input.contains("sk-")
        || input.contains("pk-")
        || input.contains("rk-")
        || input.contains("ghp_")
        || input.contains("gho_")
        || input.contains("ghu_")
        || input.contains("ghs_")
        || input.contains("ghr_")
        || input.contains("github_pat_")
        || input.contains("AKIA")
        || input.contains("ASIA")
        || input.contains("hf_")
        || input.contains("xox")
        || input.contains("AIza")
        || input.contains("Bearer ")
        || input.contains("bearer ")
        || input.contains("PRIVATE KEY")
}

/// Redacts sensitive API keys and credentials from UTF-8 text.
pub fn scrub_secrets(input: &str) -> String {
    if !maybe_contains_secret_marker(input) {
        return input.to_string();
    }
    let mut out = input.to_string();
    for re in SECRET_PATTERNS.iter() {
        if re.is_match(&out) {
            out = re.replace_all(&out, "[REDACTED]").into_owned();
        }
    }
    out
}

/// Find the largest byte index `<= max_len` that lies on a valid UTF-8 codepoint boundary.
#[inline]
pub fn floor_utf8_char_boundary(s: &str, max_len: usize) -> usize {
    if max_len >= s.len() {
        return s.len();
    }
    let mut idx = max_len;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[derive(Debug, Clone)]
pub struct RingRecord {
    pub kind: RecordKind,
    pub session_hash: u64,
    pub timestamp_ms: u64,
    pub text: String,
}

#[derive(Debug, Clone)]
struct PrevAppendState {
    session_hash: u64,
    payload_offset: usize,
    payload_len: usize,
    tail_utf8: String,
}

/// Append-only memory-mapped UTF-8 ring file (256 MB default cap).
///
/// Header layout (64 bytes):
/// - [0..8]   magic ("USPCRING")
/// - [8..12]  version (u32 LE)
/// - [12..16] flags (u32 LE)
/// - [16..24] capacity (u64 LE, bytes in data region)
/// - [24..32] write_pos (u64 LE, offset within data region)
/// - [32..40] tail_pos (u64 LE, oldest intact record offset within data region)
/// - [40..48] total_written (u64 LE, cumulative payload bytes ever written)
/// - [48..56] record_count (u64 LE, cumulative records appended)
/// - [56..64] wrapped_count (u64 LE, number of ring wraps)
pub struct Utf8RingStore {
    _file: File,
    mmap: MmapMut,
    capacity: u64,
    prev_append: Option<PrevAppendState>,
}

impl Utf8RingStore {
    pub fn open<P: AsRef<Path>>(path: P, capacity_bytes: u64) -> io::Result<Self> {
        let cap = capacity_bytes.max(4096);
        let total_size = HEADER_SIZE as u64 + cap;
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path_ref)?;

        let existing_len = file.metadata()?.len();
        let needs_init = existing_len < HEADER_SIZE as u64;
        if existing_len < total_size {
            file.set_len(total_size)?;
        }

        let mut mmap = unsafe { MmapOptions::new().map_mut(&file)? };

        let valid_magic = !needs_init && &mmap[0..8] == RING_MAGIC;
        if !valid_magic {
            mmap[0..8].copy_from_slice(RING_MAGIC);
            write_u32(&mut mmap, 8, RING_VERSION);
            write_u32(&mut mmap, 12, 0);
            write_u64(&mut mmap, 16, cap);
            write_u64(&mut mmap, 24, 0);
            write_u64(&mut mmap, 32, 0);
            write_u64(&mut mmap, 40, 0);
            write_u64(&mut mmap, 48, 0);
            write_u64(&mut mmap, 56, 0);
            mmap.flush()?;
            Ok(Self {
                _file: file,
                mmap,
                capacity: cap,
                prev_append: None,
            })
        } else {
            let stored_cap = read_u64(&mmap, 16);
            Ok(Self {
                _file: file,
                mmap,
                capacity: stored_cap,
                prev_append: None,
            })
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn write_pos(&self) -> u64 {
        read_u64(&self.mmap, 24)
    }

    pub fn tail_pos(&self) -> u64 {
        read_u64(&self.mmap, 32)
    }

    pub fn total_written(&self) -> u64 {
        read_u64(&self.mmap, 40)
    }

    pub fn record_count(&self) -> u64 {
        read_u64(&self.mmap, 48)
    }

    pub fn wrapped_count(&self) -> u64 {
        read_u64(&self.mmap, 56)
    }

    /// Scrub secrets (including secrets split across consecutive appends or ring wrap
    /// boundaries) and append valid UTF-8 text into the mmap ring buffer.
    pub fn append(&mut self, text: &str, kind: RecordKind, session_hash: u64) -> io::Result<usize> {
        let mut scrubbed = scrub_secrets(text);

        // Cross-append boundary secret scrub: detect secrets straddling the previous
        // record's tail and this new record's head (even across a ring wrap!).
        if let Some(prev) = self.prev_append.clone() {
            if prev.session_hash == session_hash && !prev.tail_utf8.is_empty() {
                let prefix_len = floor_utf8_char_boundary(&scrubbed, CROSS_BOUNDARY_LOOKBACK);
                let head_slice = &scrubbed[..prefix_len];
                let mut combined = String::with_capacity(prev.tail_utf8.len() + head_slice.len());
                combined.push_str(&prev.tail_utf8);
                combined.push_str(head_slice);

                if maybe_contains_secret_marker(&combined) {
                    let prev_len = prev.tail_utf8.len();
                    let mut mask_prev = vec![false; prev_len];
                    let mut mask_head = vec![false; head_slice.len()];
                    let mut straddled = false;

                    for re in SECRET_PATTERNS.iter() {
                        for m in re.find_iter(&combined) {
                            if m.start() < prev_len && m.end() > prev_len {
                                straddled = true;
                                for idx in m.start()..prev_len {
                                    mask_prev[idx] = true;
                                }
                                for idx in 0..(m.end() - prev_len).min(head_slice.len()) {
                                    mask_head[idx] = true;
                                }
                            }
                        }
                    }

                    if straddled {
                        // In-place ASCII '*' redaction on the previous mmap record's tail bytes
                        // (same byte length so record framing and UTF-8 validity stay 100% intact).
                        let tail_start_in_rec = prev.payload_len.saturating_sub(prev_len);
                        let abs_base = prev.payload_offset + tail_start_in_rec;
                        if abs_base + prev_len <= self.mmap.len() {
                            for (i, &redact) in mask_prev.iter().enumerate() {
                                if redact {
                                    self.mmap[abs_base + i] = b'*';
                                }
                            }
                        }
                        // Replace straddled secret suffix in the new record
                        let mut new_head_bytes = head_slice.as_bytes().to_vec();
                        for (i, &redact) in mask_head.iter().enumerate() {
                            if redact {
                                new_head_bytes[i] = b'*';
                            }
                        }
                        if let Ok(clean_head) = String::from_utf8(new_head_bytes) {
                            let mut rebuilt =
                                String::with_capacity(clean_head.len() + scrubbed.len() - prefix_len);
                            rebuilt.push_str(&clean_head);
                            rebuilt.push_str(&scrubbed[prefix_len..]);
                            scrubbed = rebuilt;
                        }
                    }
                }
            }
        }

        self.append_raw_str(&scrubbed, kind, session_hash)
    }

    /// Append an already-scrubbed UTF-8 `&str`, guaranteeing UTF-8 char boundaries on truncation
    /// and clean wrap-around with zero torn records or stale tail pointers.
    pub fn append_raw_str(
        &mut self,
        text: &str,
        kind: RecordKind,
        session_hash: u64,
    ) -> io::Result<usize> {
        if text.is_empty() {
            return Ok(0);
        }
        let max_payload = (self.capacity as usize).saturating_sub(RECORD_HEADER_SIZE + 8);
        let safe_end = floor_utf8_char_boundary(text, max_payload);
        let slice = &text.as_bytes()[..safe_end];
        if slice.is_empty() {
            return Ok(0);
        }

        let needed = (RECORD_HEADER_SIZE + slice.len()) as u64;
        let mut write_pos = self.write_pos();
        let mut tail_pos = self.tail_pos();
        let mut wrapped = self.wrapped_count();

        // Wrap to offset 0 if this record would cross the ring capacity boundary
        if write_pos + needed > self.capacity {
            if write_pos + 4 <= self.capacity {
                write_u32(&mut self.mmap, HEADER_SIZE + write_pos as usize, WRAP_SENTINEL);
            }
            // Zero any tiny (< 4 byte) trailing gap so no stale bytes remain
            let gap_start = HEADER_SIZE + write_pos as usize + if write_pos + 4 <= self.capacity { 4 } else { 0 };
            let gap_end = HEADER_SIZE + self.capacity as usize;
            if gap_start < gap_end {
                self.mmap[gap_start..gap_end].fill(0);
            }
            if tail_pos >= write_pos && wrapped > 0 {
                tail_pos = 0;
            }
            write_pos = 0;
            wrapped += 1;
        }

        // Advance tail_pos past any records we are about to overwrite
        if wrapped > 0 {
            let write_end = write_pos + needed;
            let mut guard = 0usize;
            while tail_pos >= write_pos && tail_pos < write_end && guard < 1_000_000 {
                guard += 1;
                if tail_pos + (RECORD_HEADER_SIZE as u64) > self.capacity {
                    tail_pos = 0;
                    if write_pos == 0 {
                        // Entire ring was overwritten; oldest live record will be this new record at 0
                        tail_pos = 0;
                        break;
                    }
                    continue;
                }
                let off = HEADER_SIZE + tail_pos as usize;
                let magic = read_u32(&self.mmap, off);
                if magic == WRAP_SENTINEL || magic != RECORD_MAGIC {
                    if write_pos == 0 {
                        // No older live records remain after offset 0
                        tail_pos = 0;
                        break;
                    }
                    tail_pos = 0;
                    continue;
                }
                let rec_len = read_u32(&self.mmap, off + 4) as u64;
                let next_tail = tail_pos + RECORD_HEADER_SIZE as u64 + rec_len;
                if next_tail > self.capacity {
                    if write_pos == 0 {
                        tail_pos = 0;
                        break;
                    }
                    tail_pos = 0;
                } else {
                    tail_pos = next_tail;
                }
            }
        }

        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let off = HEADER_SIZE + write_pos as usize;
        write_u32(&mut self.mmap, off, RECORD_MAGIC);
        write_u32(&mut self.mmap, off + 4, slice.len() as u32);
        self.mmap[off + 8] = kind as u8;
        let ts_bytes = ts_ms.to_le_bytes();
        self.mmap[off + 9..off + 16].copy_from_slice(&ts_bytes[0..7]);
        write_u64(&mut self.mmap, off + 16, session_hash);
        let payload_offset = off + RECORD_HEADER_SIZE;
        self.mmap[payload_offset..payload_offset + slice.len()].copy_from_slice(slice);

        // Remember tail of this record for cross-append secret boundary detection
        let written_str = &text[..safe_end];
        let tail_start = written_str.len().saturating_sub(CROSS_BOUNDARY_LOOKBACK);
        let mut adj_start = tail_start;
        while adj_start < written_str.len() && !written_str.is_char_boundary(adj_start) {
            adj_start += 1;
        }
        self.prev_append = Some(PrevAppendState {
            session_hash,
            payload_offset,
            payload_len: slice.len(),
            tail_utf8: written_str[adj_start..].to_string(),
        });

        let new_write_pos = write_pos + needed;
        let new_total = self.total_written() + slice.len() as u64;
        let new_count = self.record_count() + 1;

        write_u64(&mut self.mmap, 24, new_write_pos);
        write_u64(&mut self.mmap, 32, tail_pos);
        write_u64(&mut self.mmap, 40, new_total);
        write_u64(&mut self.mmap, 48, new_count);
        write_u64(&mut self.mmap, 56, wrapped);

        Ok(slice.len())
    }

    /// Flush mmap pages asynchronously.
    pub fn flush(&self) -> io::Result<()> {
        self.mmap.flush_async()
    }

    /// Read all intact UTF-8 records currently live in the ring in chronological order.
    pub fn read_all_records(&self) -> Vec<RingRecord> {
        let mut records = Vec::new();
        let write_pos = self.write_pos();
        let tail_pos = self.tail_pos();
        let wrapped = self.wrapped_count();

        if self.record_count() == 0 {
            return records;
        }

        let mut scan_region = |start: u64, end: u64| {
            let mut pos = start;
            while pos + (RECORD_HEADER_SIZE as u64) <= end {
                let off = HEADER_SIZE + pos as usize;
                let magic = read_u32(&self.mmap, off);
                if magic == WRAP_SENTINEL || magic != RECORD_MAGIC {
                    break;
                }
                let payload_len = read_u32(&self.mmap, off + 4) as usize;
                let next_pos = pos + RECORD_HEADER_SIZE as u64 + payload_len as u64;
                if next_pos > end {
                    break;
                }
                let kind = RecordKind::from(self.mmap[off + 8]);
                let mut ts_bytes = [0u8; 8];
                ts_bytes[0..7].copy_from_slice(&self.mmap[off + 9..off + 16]);
                let timestamp_ms = u64::from_le_bytes(ts_bytes);
                let session_hash = read_u64(&self.mmap, off + 16);
                let payload =
                    &self.mmap[off + RECORD_HEADER_SIZE..off + RECORD_HEADER_SIZE + payload_len];
                if let Ok(text) = std::str::from_utf8(payload) {
                    records.push(RingRecord {
                        kind,
                        session_hash,
                        timestamp_ms,
                        text: text.to_string(),
                    });
                }
                pos = next_pos;
            }
        };

        if wrapped == 0 {
            scan_region(0, write_pos);
        } else {
            if tail_pos >= write_pos && tail_pos < self.capacity {
                scan_region(tail_pos, self.capacity);
            }
            scan_region(0, write_pos);
        }

        records
    }

    /// Read all live UTF-8 text payloads as a Vec<String> (for background retokenization).
    pub fn read_all_texts(&self) -> Vec<String> {
        self.read_all_records().into_iter().map(|r| r.text).collect()
    }
}

/// Enterprise tenant-isolated UTF-8 mmap ring manager (`org_id` / `tenant_id` namespaced).
///
/// Guarantees:
///   - Each `Persist` tenant owns its own isolated NVMe mmap ring `<root>/tenant_<id>.ring`.
///   - `SessionOnly` and `Disabled` tenants NEVER create or write disk ring files.
///   - Downgrading a tenant to `SessionOnly`/`Disabled` closes and removes its ring file.
pub struct TenantRingStoreManager {
    root_dir: PathBuf,
    per_tenant_capacity: u64,
    rings: FxHashMap<u64, Utf8RingStore>,
    policies: FxHashMap<u64, RetentionPolicy>,
}

impl TenantRingStoreManager {
    pub fn open(root_dir: impl AsRef<Path>, per_tenant_capacity: u64) -> io::Result<Self> {
        let root = root_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)?;
        Ok(Self {
            root_dir: root,
            per_tenant_capacity,
            rings: FxHashMap::default(),
            policies: FxHashMap::default(),
        })
    }

    pub fn tenant_ring_path(&self, tenant_id: u64) -> PathBuf {
        self.root_dir.join(format!("tenant_{:016x}.ring", tenant_id))
    }

    pub fn tenant_policy(&self, tenant_id: u64) -> RetentionPolicy {
        self.policies
            .get(&tenant_id)
            .copied()
            .unwrap_or(RetentionPolicy::Persist)
    }

    pub fn set_tenant_policy(&mut self, tenant_id: u64, policy: RetentionPolicy) -> io::Result<()> {
        self.policies.insert(tenant_id, policy);
        if policy != RetentionPolicy::Persist {
            self.rings.remove(&tenant_id);
            let p = self.tenant_ring_path(tenant_id);
            if p.exists() {
                std::fs::remove_file(p)?;
            }
        }
        Ok(())
    }

    pub fn append(
        &mut self,
        tenant_id: u64,
        text: &str,
        kind: RecordKind,
        session_hash: u64,
    ) -> io::Result<usize> {
        if self.tenant_policy(tenant_id) != RetentionPolicy::Persist {
            return Ok(0);
        }
        let path = self.tenant_ring_path(tenant_id);
        let cap = self.per_tenant_capacity;
        let ring = match self.rings.entry(tenant_id) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(Utf8RingStore::open(&path, cap)?)
            }
        };
        ring.append(text, kind, session_hash)
    }

    pub fn read_tenant_texts(&mut self, tenant_id: u64) -> io::Result<Vec<String>> {
        if self.tenant_policy(tenant_id) != RetentionPolicy::Persist {
            return Ok(Vec::new());
        }
        if let Some(ring) = self.rings.get(&tenant_id) {
            return Ok(ring.read_all_texts());
        }
        let path = self.tenant_ring_path(tenant_id);
        if !path.exists() {
            return Ok(Vec::new());
        }
        let ring = Utf8RingStore::open(&path, self.per_tenant_capacity)?;
        let texts = ring.read_all_texts();
        self.rings.insert(tenant_id, ring);
        Ok(texts)
    }

    pub fn active_tenant_count(&self) -> usize {
        self.rings.len()
    }
}

#[inline]
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline]
fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn test_secret_scrubber() {
        let raw = "key=sk-proj-abc1234567890abcdef123456 and ghp_0123456789abcdefghij123456 and AKIAIOSFODNN7EXAMPLE and hf_abcdef1234567890abcdef";
        let clean = scrub_secrets(raw);
        assert!(!clean.contains("sk-proj-"));
        assert!(!clean.contains("ghp_"));
        assert!(!clean.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!clean.contains("hf_abcdef"));
        assert!(clean.contains("[REDACTED]"));
    }

    #[test]
    fn test_ring_store_append_and_wrap() {
        let tmp = env::temp_dir().join(format!("unispec_ring_test_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        {
            let mut store = Utf8RingStore::open(&tmp, 4096).unwrap();
            for i in 0..100 {
                let s = format!(
                    "record-{:04}: def foo_{}(x): return x + {} # sk-live-secret1234567890abcdef\n",
                    i, i, i
                );
                store.append(&s, RecordKind::CodeDiff, 42).unwrap();
            }
            assert!(store.wrapped_count() > 0);
            let recs = store.read_all_records();
            assert!(!recs.is_empty());
            assert!(recs.last().unwrap().text.contains("record-0099"));
            assert!(!recs.last().unwrap().text.contains("sk-live-secret"));
        }
        {
            let store = Utf8RingStore::open(&tmp, 4096).unwrap();
            let recs = store.read_all_records();
            assert!(!recs.is_empty());
            assert!(recs.last().unwrap().text.contains("record-0099"));
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_utf8_multibyte_and_secret_straddling_wrap_boundary() {
        let tmp = env::temp_dir().join(format!(
            "unispec_ring_wrap_audit_{}.bin",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);
        {
            let mut store = Utf8RingStore::open(&tmp, 4096).unwrap();
            // Fill close to the 4096-byte boundary with 4-byte emoji + 3-byte CJK + 2-byte accented UTF-8
            let chunk = "héllo 世界 🚀 ".repeat(12); // multi-byte UTF-8
            while store.write_pos() + (RECORD_HEADER_SIZE + chunk.len()) as u64 + 60 < 4096 {
                store.append(&chunk, RecordKind::Prompt, 77).unwrap();
            }
            // Write first half of a secret right before the wrap boundary
            store
                .append("token=sk-proj-FIRSTHALF", RecordKind::Prompt, 77)
                .unwrap();
            // Force a wrap with the second half of the secret + multi-byte UTF-8
            let pad = "🚀中é".repeat(40);
            store
                .append(
                    &format!("SECONDHALF9876543210 {}", pad),
                    RecordKind::Prompt,
                    77,
                )
                .unwrap();
            assert!(store.wrapped_count() >= 1);

            // Also test oversized multi-byte UTF-8 truncation (larger than ring capacity!)
            let huge = "🚀".repeat(1200); // 4800 bytes > 4096 cap
            let written = store.append(&huge, RecordKind::Completion, 88).unwrap();
            assert!(written > 0 && written % 4 == 0);

            let recs = store.read_all_records();
            assert!(!recs.is_empty());
            let joined = recs
                .iter()
                .map(|r| r.text.as_str())
                .collect::<Vec<_>>()
                .join("");
            // Zero leaked secret across the entire live ring
            assert!(!joined.contains("sk-proj-FIRSTHALFSECONDHALF"));
            assert!(!joined.contains("FIRSTHALFSECONDHALF"));
            // All records decoded as valid UTF-8 with intact 4-byte emoji
            assert!(recs.last().unwrap().text.chars().all(|c| c == '🚀'));
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_tenant_ring_store_isolation_and_zero_retention() {
        let root = env::temp_dir().join(format!("unispec_tenant_rings_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut mgr = TenantRingStoreManager::open(&root, 4096).unwrap();

        mgr.set_tenant_policy(1, RetentionPolicy::Persist).unwrap();
        mgr.set_tenant_policy(2, RetentionPolicy::Persist).unwrap();
        mgr.set_tenant_policy(3, RetentionPolicy::SessionOnly).unwrap();
        mgr.set_tenant_policy(4, RetentionPolicy::Disabled).unwrap();

        assert!(mgr.append(1, "tenant1 private schema", RecordKind::ToolJson, 10).unwrap() > 0);
        assert!(mgr.append(2, "tenant2 separate repo", RecordKind::CodeDiff, 20).unwrap() > 0);
        assert_eq!(mgr.append(3, "hipaa ephemeral", RecordKind::Prompt, 30).unwrap(), 0);
        assert_eq!(mgr.append(4, "disabled opt-out", RecordKind::Prompt, 40).unwrap(), 0);

        let t1 = mgr.read_tenant_texts(1).unwrap();
        let t2 = mgr.read_tenant_texts(2).unwrap();
        assert!(t1.iter().any(|s| s.contains("tenant1")) && !t1.iter().any(|s| s.contains("tenant2")));
        assert!(t2.iter().any(|s| s.contains("tenant2")) && !t2.iter().any(|s| s.contains("tenant1")));
        assert!(!mgr.tenant_ring_path(3).exists());
        assert!(!mgr.tenant_ring_path(4).exists());

        // Downgrading tenant 1 to SessionOnly purges its on-disk ring
        mgr.set_tenant_policy(1, RetentionPolicy::SessionOnly).unwrap();
        assert!(!mgr.tenant_ring_path(1).exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
