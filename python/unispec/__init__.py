"""UniSpec: Universal 48 MB Zero-Weight Self-Learning Speculative Decoding.

Provides a single universal draft head (`unispec-v1`) that mounts blind onto any
target LLM/VLM/MoE/SSM architecture across vLLM, SGLang, HuggingFace, llama.cpp,
and Strata, and adapts online in real time with zero target weights.
"""

from unispec.runtime_guards import (
    configure_cgroup_thread_limits,
    detect_cgroup_cpu_quota,
    resolve_local_nvme_ring_dir,
    resolve_safe_shm_path,
)

# Cap RAYON_NUM_THREADS / OMP_NUM_THREADS early on cgroup-throttled cloud pods
configure_cgroup_thread_limits()

from unispec.hooks import (
    DEFAULT_TAP_FRACTIONS,
    DualPathRollbackManager,
    ReplaySSMBuffer,
    TargetContract,
    TargetMetadata,
    bind_mask_token_id,
    resolve_tap_indices,
)
from unispec.models import (
    DecoupledConfidenceHead,
    NativeMTPAdapter,
    UniSpecDFlash2Config,
    UniSpecDFlash2Head,
)
from unispec.proposer import (
    HardwareCostTable,
    HybridEntropyRouter,
    ModelMountManager,
    StartupHardwareProfiler,
    compute_adapter_key,
)

__all__ = [
    "DEFAULT_TAP_FRACTIONS",
    "DecoupledConfidenceHead",
    "DualPathRollbackManager",
    "HardwareCostTable",
    "HybridEntropyRouter",
    "ModelMountManager",
    "NativeMTPAdapter",
    "ReplaySSMBuffer",
    "StartupHardwareProfiler",
    "TargetContract",
    "TargetMetadata",
    "UniSpecDFlash2Config",
    "UniSpecDFlash2Head",
    "bind_mask_token_id",
    "compute_adapter_key",
    "resolve_tap_indices",
]

try:
    from unispec.sidecar import (
        IdleDistillationSidecar,
        IdleWindowDetector,
        ShmVerifyLogger,
        ShmVerifyReader,
        SidecarConfig,
    )
    __all__.extend([
        "IdleDistillationSidecar",
        "IdleWindowDetector",
        "ShmVerifyLogger",
        "ShmVerifyReader",
        "SidecarConfig",
    ])
except ImportError:
    pass
