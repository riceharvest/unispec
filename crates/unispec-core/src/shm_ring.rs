use half::f16;
use memmap2::{MmapMut, MmapOptions};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SHM_MAGIC: u64 = 0x5553_5043_5348_4D31; // "USPCSHM1"
pub const SHM_HEADER_SIZE: usize = 64;

/// Enterprise compliance retention policy encoded in bits 0..2 of `VerifyTraceRecord.flags`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetentionPolicy {
    /// Persist tenant ring + export verify traces for offline LoRA personalization.
    Persist = 0,
    /// Ephemeral active-context suffix tree only; zero disk/trace persistence (HIPAA/SOC2).
    SessionOnly = 1,
    /// Zero suffix indexing and zero verify trace emission.
    Disabled = 2,
}

impl From<u8> for RetentionPolicy {
    fn from(v: u8) -> Self {
        match v & 0x03 {
            1 => RetentionPolicy::SessionOnly,
            2 => RetentionPolicy::Disabled,
            _ => RetentionPolicy::Persist,
        }
    }
}

/// 128-byte cache-line-aligned verification trace record (~130 B/token, zero hidden states).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VerifyTraceRecord {
    pub seq_id: u64,
    pub session_hash: u64,
    pub token_id: u32,
    pub position: u32,
    pub accepted_bitmask: u16,
    pub draft_slot: u8,
    pub flags: u8,
    pub reserved: [u8; 4],
    pub top16_ids: [u32; 16],
    pub top16_logprobs_f16: [u16; 16],
}

impl Default for VerifyTraceRecord {
    fn default() -> Self {
        Self {
            seq_id: 0,
            token_id: 0,
            position: 0,
            accepted_bitmask: 0,
            draft_slot: 0,
            flags: 0,
            top16_ids: [0; 16],
            top16_logprobs_f16: [0; 16],
            session_hash: 0,
            reserved: [0; 4],
        }
    }
}

impl VerifyTraceRecord {
    pub fn new(
        seq_id: u64,
        token_id: u32,
        position: u32,
        accepted_bitmask: u16,
        draft_slot: u8,
        flags: u8,
        top16_ids: [u32; 16],
        top16_logprobs: [f32; 16],
        session_hash: u64,
    ) -> Self {
        let mut lp16 = [0u16; 16];
        for i in 0..16 {
            lp16[i] = f16::from_f32(top16_logprobs[i]).to_bits();
        }
        Self {
            seq_id,
            token_id,
            position,
            accepted_bitmask,
            draft_slot,
            flags,
            top16_ids,
            top16_logprobs_f16: lp16,
            session_hash,
            reserved: [0; 4],
        }
    }

    pub fn top16_logprobs_f32(&self) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for i in 0..16 {
            out[i] = f16::from_bits(self.top16_logprobs_f16[i]).to_f32();
        }
        out
    }

    pub fn is_accepted(&self) -> bool {
        (self.accepted_bitmask & 1) != 0
    }

    pub fn retention_policy(&self) -> RetentionPolicy {
        RetentionPolicy::from(self.flags)
    }

    pub fn set_retention_policy(&mut self, policy: RetentionPolicy) {
        self.flags = (self.flags & !0x03) | ((policy as u8) & 0x03);
    }
}

const _: () = assert!(std::mem::size_of::<VerifyTraceRecord>() == 128);

#[repr(C, align(64))]
struct ShmHeader {
    magic: u64,
    capacity: u64, // always a power of 2
    mask: u64,
    head: AtomicU64,    // producer write sequence (monotonic)
    tail: AtomicU64,    // consumer read sequence (monotonic)
    dropped: AtomicU64, // records dropped when ring was full
    _pad: [u64; 2],
}

const _: () = assert!(std::mem::size_of::<ShmHeader>() == SHM_HEADER_SIZE);

/// Lock-free POSIX shared-memory (or `/dev/shm` backed mmap) SPSC ring buffer for verify traces.
pub struct ShmVerifyRing {
    _file: File,
    mmap: MmapMut,
    capacity: usize,
    mask: usize,
    path: String,
    unlink_on_drop: bool,
}

impl ShmVerifyRing {
    fn resolve_shm_path(name_or_path: &str) -> String {
        if name_or_path.contains('/') {
            name_or_path.to_string()
        } else {
            let clean = name_or_path.trim_start_matches('/');
            format!("/dev/shm/{}", clean)
        }
    }

    /// Create (or reset) a shared-memory ring buffer holding `capacity_records` (rounded up to pow2).
    pub fn create(name_or_path: &str, capacity_records: usize) -> io::Result<Self> {
        let path = Self::resolve_shm_path(name_or_path);
        let cap = capacity_records.max(64).next_power_of_two();
        let total_bytes = SHM_HEADER_SIZE + cap * std::mem::size_of::<VerifyTraceRecord>();

        if let Some(parent) = Path::new(&path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;
        file.set_len(total_bytes as u64)?;

        let mut mmap = unsafe { MmapOptions::new().map_mut(&file)? };
        unsafe {
            let hdr = &mut *(mmap.as_mut_ptr() as *mut ShmHeader);
            hdr.magic = SHM_MAGIC;
            hdr.capacity = cap as u64;
            hdr.mask = (cap - 1) as u64;
            hdr.head.store(0, Ordering::Release);
            hdr.tail.store(0, Ordering::Release);
            hdr.dropped.store(0, Ordering::Release);
        }

        Ok(Self {
            _file: file,
            mmap,
            capacity: cap,
            mask: cap - 1,
            path,
            unlink_on_drop: false,
        })
    }

    /// Attach to an existing shared-memory ring buffer created by the serving process.
    pub fn open(name_or_path: &str) -> io::Result<Self> {
        let path = Self::resolve_shm_path(name_or_path);
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        let mmap = unsafe { MmapOptions::new().map_mut(&file)? };
        if mmap.len() < SHM_HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shm ring file too small",
            ));
        }
        let (cap, mask) = unsafe {
            let hdr = &*(mmap.as_ptr() as *const ShmHeader);
            if hdr.magic != SHM_MAGIC {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid shm ring magic",
                ));
            }
            (hdr.capacity as usize, hdr.mask as usize)
        };
        Ok(Self {
            _file: file,
            mmap,
            capacity: cap,
            mask,
            path,
            unlink_on_drop: false,
        })
    }

    pub fn set_unlink_on_drop(&mut self, unlink: bool) {
        self.unlink_on_drop = unlink;
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    fn header(&self) -> &ShmHeader {
        unsafe { &*(self.mmap.as_ptr() as *const ShmHeader) }
    }

    #[inline]
    fn slot_ptr(&self, idx: usize) -> *mut VerifyTraceRecord {
        unsafe {
            self.mmap
                .as_ptr()
                .add(SHM_HEADER_SIZE + idx * std::mem::size_of::<VerifyTraceRecord>())
                as *mut VerifyTraceRecord
        }
    }

    /// Lock-free push respecting enterprise `RetentionPolicy`.
    /// Records tagged `SessionOnly` or `Disabled` are NEVER written to shared memory.
    pub fn try_push_policy(&self, rec: &VerifyTraceRecord, policy: RetentionPolicy) -> bool {
        if policy != RetentionPolicy::Persist {
            return false;
        }
        let mut tagged = *rec;
        tagged.set_retention_policy(policy);
        self.try_push(&tagged)
    }

    /// Lock-free non-blocking push on the serving hot path.
    /// Returns `true` if written, `false` if ring is full (increments `dropped`).
    pub fn try_push(&self, rec: &VerifyTraceRecord) -> bool {
        let hdr = self.header();
        let head = hdr.head.load(Ordering::Relaxed);
        let tail = hdr.tail.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.capacity as u64 {
            hdr.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let slot = (head as usize) & self.mask;
        unsafe {
            std::ptr::write_volatile(self.slot_ptr(slot), *rec);
        }
        hdr.head.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Lock-free non-blocking pop in the sidecar trainer process.
    pub fn try_pop(&self) -> Option<VerifyTraceRecord> {
        let hdr = self.header();
        let tail = hdr.tail.load(Ordering::Relaxed);
        let head = hdr.head.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let slot = (tail as usize) & self.mask;
        let rec = unsafe { std::ptr::read_volatile(self.slot_ptr(slot)) };
        hdr.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(rec)
    }

    /// Pop up to `max_items` records in one batch.
    pub fn pop_batch(&self, max_items: usize) -> Vec<VerifyTraceRecord> {
        let mut out = Vec::with_capacity(max_items.min(self.len()));
        for _ in 0..max_items {
            match self.try_pop() {
                Some(r) => out.push(r),
                None => break,
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        let hdr = self.header();
        let head = hdr.head.load(Ordering::Acquire);
        let tail = hdr.tail.load(Ordering::Acquire);
        head.wrapping_sub(tail) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dropped(&self) -> u64 {
        self.header().dropped.load(Ordering::Relaxed)
    }
}

impl Drop for ShmVerifyRing {
    fn drop(&mut self) {
        if self.unlink_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shm_ring_roundtrip() {
        let name = format!("unispec_shm_test_{}", std::process::id());
        let mut prod = ShmVerifyRing::create(&name, 256).unwrap();
        prod.set_unlink_on_drop(true);
        let cons = ShmVerifyRing::open(&name).unwrap();

        let rec = VerifyTraceRecord::new(
            42,
            1337,
            7,
            1,
            2,
            0,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            [-0.1, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0, -4.5, -5.0, -5.5, -6.0, -6.5, -7.0, -7.5],
            9999,
        );
        assert!(prod.try_push(&rec));
        assert_eq!(cons.len(), 1);
        let got = cons.try_pop().unwrap();
        assert_eq!(got.seq_id, 42);
        assert_eq!(got.token_id, 1337);
        assert!(got.is_accepted());
        assert!((got.top16_logprobs_f32()[0] - (-0.1)).abs() < 1e-3);
        assert_eq!(cons.len(), 0);
    }
}
