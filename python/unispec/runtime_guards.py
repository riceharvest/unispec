"""Cloud-container runtime guards & SHA256-verified Hub artifact fetcher for UniSpec v2.0.0.

Handles all production cloud-pod traps automatically:
  1. Cgroup CPU quota detection (`/sys/fs/cgroup/cpu.max` v2 / `cfs_quota_us` v1) -> caps
     `RAYON_NUM_THREADS` and `OMP_NUM_THREADS` so Rust `GlobalSuffixIndex::build_parallel`
     never bursts CFS quotas and stalls vLLM's scheduler.
  2. `/dev/shm` 64 MiB Docker ceiling check -> warns or routes `ShmVerifyRing` to `/tmp`.
  3. Network-volume `mmap` / shard I/O protection -> defaults `TenantRingStoreManager` rings
     to local container NVMe (`/tmp/unispec_rings`) instead of `/workspace` network mounts.
  4. SHA256-pinned Hugging Face Hub artifact auto-fetch for `byte_horizon_v2.safetensors`
     and `prefix_cone_pmi.safetensors`.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default Hub coordinates & SHA256 pins for UniSpec v2.0.0 release artifacts
DEFAULT_HUB_REPO_ID: str = os.environ.get("UNISPEC_HUB_REPO", "darioooooo0o/unispec-byte-horizon-v2")
PINNED_ARTIFACT_SHA256: dict[str, str] = {
    "byte_horizon_v2.safetensors": "5f1258713e5ea5cb9541224904b1f16ff19b2cf559facce0ce38d12ca1e21a6c",
    "prefix_cone_pmi.safetensors": "a073b8bb50a6801c6719e61fdaab9869e84526b71219297e00045f08dbc30dd8",
    "anchors.json": "795d3c308d9da023dd9e120501b0348d4a8df1c06d201eb2b29ff3a63a602540",
}


def detect_cgroup_cpu_quota() -> int | None:
    """Return effective integer CPU count from cgroup v2 (`cpu.max`) or v1 (`cfs_quota_us`),
    or `None` if unlimited / not running in a cgroup-throttled container."""
    # cgroup v2: `/sys/fs/cgroup/cpu.max` -> "<quota> <period>" or "max 100000"
    v2_path = Path("/sys/fs/cgroup/cpu.max")
    if v2_path.exists():
        try:
            parts = v2_path.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota = int(parts[0])
                period = max(1, int(parts[1]))
                if quota > 0:
                    return max(1, int(math.floor(quota / period)))
        except Exception:
            pass

    # cgroup v1 fallback
    v1_q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    v1_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if v1_q.exists() and v1_p.exists():
        try:
            quota = int(v1_q.read_text(encoding="utf-8").strip())
            period = max(1, int(v1_p.read_text(encoding="utf-8").strip()))
            if quota > 0:
                return max(1, int(math.floor(quota / period)))
        except Exception:
            pass
    return None


def configure_cgroup_thread_limits(*, force: bool = False) -> dict[str, int | None]:
    """Set `RAYON_NUM_THREADS` and `OMP_NUM_THREADS` from cgroup CPU quota when throttled.

    Prevents `rayon` from spawning 128+ host-core threads inside a CFS-quota container and
    starving vLLM's Python scheduler for 80+ ms windows."""
    quota_cpus = detect_cgroup_cpu_quota()
    applied: dict[str, int | None] = {"cgroup_quota_cpus": quota_cpus, "rayon": None, "omp": None}
    if quota_cpus is None:
        return applied

    for env_key, out_key in (("RAYON_NUM_THREADS", "rayon"), ("OMP_NUM_THREADS", "omp")):
        if force or env_key not in os.environ:
            os.environ[env_key] = str(quota_cpus)
            applied[out_key] = quota_cpus
        else:
            try:
                applied[out_key] = int(os.environ[env_key])
            except ValueError:
                applied[out_key] = quota_cpus
    return applied


def check_dev_shm_free_bytes(path: str = "/dev/shm") -> int | None:
    """Return available bytes on `/dev/shm` (or `None` if unavailable)."""
    try:
        st = os.statvfs(path)
        return int(st.f_bavail * st.f_frsize)
    except OSError:
        return None


def resolve_safe_shm_path(requested_path: str, *, min_free_mb: int = 128) -> str:
    """Guard against Docker's 64 MiB `/dev/shm` ceiling (`SIGBUS`/`ENOSPC` on `ShmVerifyRing`).

    If `requested_path` targets `/dev/shm` and available space is `< min_free_mb`, redirects
    the ring file safely to `/tmp/unispec_shm/<basename>` and logs an actionable warning."""
    p = Path(requested_path)
    if str(p).startswith("/dev/shm"):
        free_b = check_dev_shm_free_bytes("/dev/shm")
        if free_b is not None and free_b < min_free_mb * 1024 * 1024:
            fallback_dir = Path("/tmp/unispec_shm")
            fallback_dir.mkdir(parents=True, exist_ok=True)
            fb = fallback_dir / p.name
            logger.warning(
                "UniSpec detected small /dev/shm (%.1f MiB free < %d MiB; Docker default 64 MiB). "
                "Rerouting ShmVerifyRing from %s -> %s. Launch containers with `--shm-size=16g` or `--ipc=host` "
                "for POSIX /dev/shm + multi-GPU NCCL.",
                free_b / (1024 * 1024),
                min_free_mb,
                p,
                fb,
            )
            return str(fb)
    return requested_path


def resolve_local_nvme_ring_dir(requested_dir: str | Path | None = None) -> Path:
    """Resolve `TenantRingStoreManager` storage to local container NVMe (`/tmp/unispec_rings`)
    when running on network-mounted volumes (e.g. RunPod `/workspace`), preventing `MAP_SHARED`
    mmap stalls."""
    if requested_dir is not None:
        p = Path(requested_dir)
    else:
        env_dir = os.environ.get("UNISPEC_RING_DIR")
        p = Path(env_dir) if env_dir else Path("/tmp/unispec_rings")
    # Warn if pointing directly at a typical cloud network volume
    if str(p).startswith("/workspace"):
        logger.warning(
            "UniSpec ring directory %s sits on a cloud /workspace mount; set UNISPEC_RING_DIR=/tmp/unispec_rings "
            "to keep MAP_SHARED mmap writes on local container NVMe.",
            p,
        )
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def fetch_verified_hub_artifact(
    filename: str,
    *,
    repo_id: str | None = None,
    expected_sha256: str | None = None,
    local_candidates: tuple[str | Path, ...] = (),
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Resolve a UniSpec weight artifact locally or auto-fetch from Hugging Face Hub with SHA256 verification."""
    pin = expected_sha256 if expected_sha256 is not None else PINNED_ARTIFACT_SHA256.get(filename, "")

    for cand in local_candidates:
        p = Path(cand)
        if p.exists():
            if pin:
                got = sha256_file(p)
                if got != pin:
                    raise RuntimeError(
                        f"SHA256 mismatch for local UniSpec artifact {p}: expected {pin}, got {got}"
                    )
            return p

    if os.environ.get("UNISPEC_DISABLE_HUB_FETCH", "0") == "1":
        return None

    try:
        from huggingface_hub import hf_hub_download

        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id or DEFAULT_HUB_REPO_ID,
                filename=filename,
                cache_dir=str(cache_dir) if cache_dir else None,
            )
        )
        if pin:
            got = sha256_file(downloaded)
            if got != pin:
                raise RuntimeError(
                    f"SHA256 verification failed for Hub artifact {filename} ({downloaded}): "
                    f"expected {pin}, got {got}"
                )
        return downloaded
    except Exception as exc:
        logger.debug("UniSpec Hub auto-fetch skipped for %s: %s", filename, exc)
        return None


def is_swa_or_composite_attention_backend(
    attention_backend: str | None,
    *,
    is_sliding_window: bool = False,
) -> bool:
    """Detect SWA / composite attention backends (`TRITON_FLASHINFER`, `FLASHINFER_MLA`, etc.)
    that reject `enable_adaptive_verification` at startup on SM90/SM100."""
    if is_sliding_window:
        return True
    b = (attention_backend or "").strip().upper()
    return any(tag in b for tag in ("TRITON_FLASHINFER", "COMPOSITE", "SWA", "SLIDING"))
