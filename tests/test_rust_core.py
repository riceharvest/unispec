"""Tests for the Rust `unispec._core` extension (UTF-8 mmap ring, dual suffix trees, POSIX shm)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from unispec import _core as core


def test_secret_scrubber_redacts_keys() -> None:
    sample = (
        "export OPENAI_API_KEY=sk-proj-abcdef1234567890abcdef123456\n"
        "export GH=ghp_0123456789abcdef0123456789abcd\n"
        "aws=AKIAIOSFODNN7EXAMPLE hf=hf_1234567890abcdefghij1234\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9abc\n"
    )
    cleaned = core.py_scrub_secrets(sample)
    assert "sk-proj-" not in cleaned
    assert "ghp_" not in cleaned
    assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
    assert "hf_123456" not in cleaned
    assert "eyJhbGci" not in cleaned
    assert cleaned.count("[REDACTED]") >= 5


def test_utf8_ring_store_persistence_and_wrap(tmp_path: Path) -> None:
    ring_path = tmp_path / "workload.ring"
    store = core.Utf8RingStore(str(ring_path), capacity_bytes=8192)
    for i in range(120):
        store.append(
            f'{{"tool":"edit_file","id":{i},"secret":"sk-live-0123456789abcdef0123"}}\n',
            kind=3,
            session_hash=99,
        )
    store.flush()
    assert store.wrapped_count > 0
    texts = store.read_all_texts()
    assert len(texts) > 0
    assert any('"id":119' in t for t in texts)
    assert all("sk-live-" not in t for t in texts)

    # Reopen and verify persistence
    store2 = core.Utf8RingStore(str(ring_path), capacity_bytes=8192)
    texts2 = store2.read_all_texts()
    assert len(texts2) == len(texts)


def test_dual_suffix_engine_active_and_global_routing() -> None:
    engine = core.DualSuffixEngine(max_depth=32, max_draft_len=12)
    json_schema = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    engine.build_global(json_schema * 25)
    assert engine.global_num_tokens == 250
    assert engine.global_bytes_per_token > 0

    prop = engine.propose(req_id=1, context_tail=[101, 102, 103, 104], max_draft_len=6, tau_suffix=0.6)
    assert prop.source == 2  # GlobalCorpus
    assert prop.draft_tokens == [105, 106, 107, 108, 109, 110]
    assert prop.confidence >= 0.8
    assert prop.entropy < 0.05

    # Active context overrides / handles novel local repetition
    local_ctx = [500, 501, 502, 503, 777, 778, 779, 500, 501, 502, 503]
    engine.update_active(req_id=42, tokens=local_ctx)
    prop_local = engine.propose(req_id=42, context_tail=[500, 501, 502, 503], max_draft_len=4, tau_suffix=0.6)
    assert prop_local.source == 1  # ActiveContext
    assert prop_local.draft_tokens[:3] == [777, 778, 779]

    # High-entropy / unseen tail falls below tau_suffix
    prop_miss = engine.propose(req_id=42, context_tail=[9001, 9002, 9003, 9004], max_draft_len=4, tau_suffix=0.6)
    assert prop_miss.draft_tokens == []
    assert prop_miss.source == 0


def test_shm_verify_ring_record_size_and_ipc() -> None:
    assert core.record_size_bytes() == 128
    shm_name = f"unispec_pytest_shm_{os.getpid()}"
    prod = core.ShmVerifyRing.create(shm_name, capacity_records=512, unlink_on_drop=True)
    cons = core.ShmVerifyRing.open(shm_name)

    ids = list(range(10, 26))
    lps = [-0.05 * (i + 1) for i in range(16)]
    assert prod.push(7, 10, 0, 1, 0, 0, ids, lps, 12345)
    assert prod.push(7, 11, 1, 0, 1, 0, ids, lps, 12345)
    assert len(cons) == 2

    recs = cons.pop_batch(10)
    assert len(recs) == 2
    assert recs[0][0] == 7 and recs[0][1] == 10 and recs[0][3] == 1
    assert recs[1][0] == 7 and recs[1][1] == 11 and recs[1][3] == 0
    assert abs(recs[0][7][0] - (-0.05)) < 1e-3
    assert len(cons) == 0
