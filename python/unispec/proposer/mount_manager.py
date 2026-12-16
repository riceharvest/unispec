"""3-Path Model-Swap Mount Router keyed by `sha256(model_id + tokenizer_json)`.

Handles Day-0 behavior across any future model release:
  - Path A (Native MTP): auto-attaches rank-16 personal LoRA + confidence gate (`K = 1..3`).
  - Path B (Stock/Saved DFlash / DFlash2 / Speculators checkpoint): freezes base head and
    mounts personal LoRA + selector/confidence weights active immediately.
  - Path C (Brand-new model + new tokenizer, NO head exists): retokenizes the permanent
    UTF-8 workload store in background CPU threads (~1-2s), serves Turn 1 with Suffix active
    and a fresh DFlash 2 head clamped at `K = 0`, and flags the sidecar for idle distillation.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from unispec.hooks.tap_resolver import TargetContract
from unispec.models.af_header import AFHeader
from unispec.models.anchor_frame import (
    AnchorFrame,
    MountedAnchorBridge,
    fast_match_tokenizer_anchors,
    solve_analytical_mount_bridge,
)
from unispec.models.config import UniSpecDFlash2Config
from unispec.models.dflash2_head import UniSpecDFlash2Head
from unispec.models.mtp_wrapper import NativeMTPAdapter
from unispec.proposer.profiler import HardwareCostTable, StartupHardwareProfiler
from unispec.proposer.router import HybridEntropyRouter


def compute_adapter_key(model_id: str, tokenizer_json: str) -> str:
    """Compute stable adapter registry key `sha256(model_id + tokenizer_json)`."""
    h = hashlib.sha256()
    h.update(model_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(tokenizer_json.encode("utf-8"))
    return h.hexdigest()[:32]


def compute_vllm_mount_key(vllm_config: Any, tokenizer: Any | None = None) -> str:
    """Compute GGUF-safe mount cache key from `vllm_config.model_config.tokenizer`.

    `vLLM` GGUF serving (`vllm-gguf-plugin`) loads weights from a single `.gguf` file while
    pulling the tokenizer from a separate `--tokenizer` repo; hashing `model_config.tokenizer`
    (plus serialized `backend_tokenizer` when available) avoids probing for `tokenizer.json`
    next to the `.gguf` weight path.
    """
    model_cfg = getattr(vllm_config, "model_config", None)
    model_id = str(getattr(model_cfg, "model", "") or "")
    tok_ref = str(getattr(model_cfg, "tokenizer", None) or model_id)
    tok_payload = tok_ref
    if tokenizer is not None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and hasattr(backend, "to_str"):
            try:
                tok_payload = f"{tok_ref}\x00{backend.to_str()}"
            except Exception:
                tok_payload = tok_ref
    return compute_adapter_key(model_id, tok_payload)


@dataclass
class MountReport:
    adapter_key: str
    mount_path: Literal["native_mtp", "stock_head", "cold_start"]
    sidecar_mode: Literal["native_mtp_lora", "stock_head_lora", "cold_start_distill"]
    adapter_dir: Path
    cost_table: HardwareCostTable
    retokenize_seconds: float
    global_suffix_tokens: int
    total_mount_seconds: float


class ModelMountManager:
    """Coordinates hot-swapping across incompatible model families and tokenizers."""

    def __init__(
        self,
        router: HybridEntropyRouter,
        adapters_root: str | Path,
        *,
        profiler: StartupHardwareProfiler | None = None,
        num_tokenizer_threads: int = 8,
    ) -> None:
        self.router = router
        self.adapters_root = Path(adapters_root)
        self.adapters_root.mkdir(parents=True, exist_ok=True)
        self.profiler = profiler or StartupHardwareProfiler(
            cache_dir=self.adapters_root / "hw_profiles"
        )
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, num_tokenizer_threads), thread_name_prefix="unispec-retok"
        )
        self._reload_lock = threading.Lock()
        self.current_adapter_key: str | None = None
        self.current_adapter_dir: Path | None = None
        self.retokenize_future: Future | None = None

    def _retokenize_utf8_store(
        self,
        tokenizer_encode_batch: Callable[[list[str]], list[list[int]]] | None,
        vocab_size: int,
    ) -> tuple[int, float]:
        t0 = time.perf_counter()
        if self.router.utf8_store is None:
            return 0, 0.0
        texts: list[str] = self.router.utf8_store.read_all_texts()
        if not texts:
            self.router.suffix_engine.build_global([])
            return 0, time.perf_counter() - t0

        if tokenizer_encode_batch is not None:
            encoded = tokenizer_encode_batch(texts)
            flat: list[int] = []
            for seq in encoded:
                flat.extend(seq)
            self.router.suffix_engine.build_global(flat)
            n_toks = len(flat)
        else:
            # Fast Rust parallel UTF-8 fallback when caller doesn't pass an external tokenizer
            n_toks = int(
                self.router.suffix_engine.build_global_from_utf8(texts, vocab_size)
            )
        return n_toks, time.perf_counter() - t0

    def mount_target(
        self,
        contract: TargetContract,
        tokenizer_json: str,
        *,
        tokenizer_encode_batch: Callable[[list[str]], list[list[int]]] | None = None,
        native_mtp_module: nn.Module | None = None,
        stock_checkpoint_path: str | Path | None = None,
        verify_step_fn: Callable[[int], None] | None = None,
        device: torch.device | str = "cpu",
        wait_for_retokenize: bool = True,
        batch_size: int = 1,
    ) -> MountReport:
        """Hot-swap the disposable neural plugin & suffix index onto a new target model."""
        t_start = time.perf_counter()
        dev = torch.device(device)
        meta = contract.metadata
        adapter_key = compute_adapter_key(meta.model_id, tokenizer_json)
        adapter_dir = self.adapters_root / adapter_key
        adapter_dir.mkdir(parents=True, exist_ok=True)

        # 1. Start CPU retokenization of permanent UTF-8 workload store immediately
        fut = self._executor.submit(
            self._retokenize_utf8_store, tokenizer_encode_batch, meta.vocab_size
        )
        self.retokenize_future = fut

        # 2. Startup hardware break-even sweep -> LUT + automatic quantized cliff K_max cap
        cost_table = self.profiler.profile(
            model_id=meta.model_id,
            quant_format=meta.quant_format,
            batch_size=batch_size,
            verify_step_fn=verify_step_fn,
        )

        # 3. 3-path mount selection
        saved_ckpt = adapter_dir / "head.safetensors"
        mount_path: Literal["native_mtp", "stock_head", "cold_start"]
        sidecar_mode: Literal["native_mtp_lora", "stock_head_lora", "cold_start_distill"]

        if meta.has_native_mtp and native_mtp_module is not None:
            mount_path = "native_mtp"
            sidecar_mode = "native_mtp_lora"
            head: UniSpecDFlash2Head | NativeMTPAdapter = NativeMTPAdapter(
                native_mtp_module=native_mtp_module,
                hidden_size=meta.hidden_size,
                num_mtp_steps=min(3, cost_table.k_max),
                lora_rank=16,
                init_confidence_logit=1.0,
            ).to(dev)
            if saved_ckpt.exists():
                head.load_state_dict(load_safetensors(str(saved_ckpt), device=str(dev)), strict=False)
        elif stock_checkpoint_path is not None or saved_ckpt.exists():
            mount_path = "stock_head"
            sidecar_mode = "stock_head_lora"
            ckpt_src = stock_checkpoint_path if stock_checkpoint_path is not None else saved_ckpt
            ckpt_p = Path(ckpt_src)
            is_hf_dflash2_repo = (
                (ckpt_p.is_dir() and (ckpt_p / "config.json").exists())
                or (not ckpt_p.exists() and "/" in str(ckpt_src))
            )
            if is_hf_dflash2_repo:
                head = UniSpecDFlash2Head.from_pretrained_dflash2(
                    ckpt_src,
                    contract,
                    device=dev,
                    dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
                )
            else:
                cfg = UniSpecDFlash2Config.from_target_metadata(
                    meta, block_size=max(cost_table.k_max, 8), cold_start=False
                )
                head = UniSpecDFlash2Head(cfg).to(dev)
                if ckpt_p.exists():
                    state = load_safetensors(str(ckpt_p), device=str(dev))
                    head.load_adapter_state_dict(state)
                head.freeze_base_for_lora()
        else:
            mount_path = "cold_start"
            sidecar_mode = "cold_start_distill"
            cfg = UniSpecDFlash2Config.from_target_metadata(
                meta, block_size=max(cost_table.k_max, 8), cold_start=True
            )
            head = UniSpecDFlash2Head(cfg).to(dev)
            head.unfreeze_all_head_params()

        # Attach disposable plugin to permanent router
        with self._reload_lock:
            self.router.attach_plugin(contract, head, cost_table)
            self.current_adapter_key = adapter_key
            self.current_adapter_dir = adapter_dir

        # Write mount metadata for the out-of-process sidecar worker
        meta_path = adapter_dir / "mount_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "adapter_key": adapter_key,
                    "model_id": meta.model_id,
                    "mount_path": mount_path,
                    "sidecar_mode": sidecar_mode,
                    "vocab_size": meta.vocab_size,
                    "hidden_size": meta.hidden_size,
                    "mask_token_id": meta.mask_token_id,
                    "k_max": cost_table.k_max,
                    "break_even_thresholds": cost_table.break_even_thresholds,
                },
                indent=2,
            )
        )

        n_toks, retok_sec = (fut.result() if wait_for_retokenize else (0, 0.0))
        total_sec = time.perf_counter() - t_start

        return MountReport(
            adapter_key=adapter_key,
            mount_path=mount_path,
            sidecar_mode=sidecar_mode,
            adapter_dir=adapter_dir,
            cost_table=cost_table,
            retokenize_seconds=retok_sec,
            global_suffix_tokens=n_toks,
            total_mount_seconds=total_sec,
        )

    def save_current_adapter_atomic(self, target_path: Path | None = None) -> Path:
        """Atomically persist current head/adapter weights to safetensors (write tmp -> rename)."""
        if self.router.neural_head is None or self.current_adapter_dir is None:
            raise RuntimeError("No neural head currently mounted")
        dest = target_path or (self.current_adapter_dir / "head.safetensors")
        tmp = dest.with_suffix(".safetensors.tmp")
        if isinstance(self.router.neural_head, NativeMTPAdapter):
            state = self.router.neural_head.trainable_adapter_state_dict()
        else:
            state = self.router.neural_head.adapter_state_dict()
        save_safetensors(state, str(tmp))
        tmp.replace(dest)
        return dest

    def hot_reload_adapter(self, safetensors_path: str | Path, device: torch.device | str = "cpu") -> bool:
        """Atomically hot-reload updated adapter/head safetensors from the idle sidecar."""
        p = Path(safetensors_path)
        if not p.exists() or self.router.neural_head is None:
            return False
        state = load_safetensors(str(p), device=str(device))
        with self._reload_lock:
            if isinstance(self.router.neural_head, NativeMTPAdapter):
                self.router.neural_head.load_state_dict(state, strict=False)
            else:
                self.router.neural_head.load_adapter_state_dict(state)
            self.router.notify_adapter_updated()
        return True

    def mount_universal_af_header(
        self,
        contract: TargetContract,
        tokenizer: Any,
        anchor_frame: AnchorFrame,
        universal_header: AFHeader,
        *,
        quant_mode: Literal["w4a16", "int8", "bf16"] = "w4a16",
        device: torch.device | str = "cuda",
    ) -> MountedAnchorBridge:
        """Mount one persistent `AFHeader` zero-shot onto any target in < 50 ms via
        closed-form ridge bridges `(Pi_in, Pi_emb, W_up)` without touching header weights."""
        meta = contract.metadata
        assert contract.embed_tokens is not None and contract.lm_head is not None
        a_idx, t_ids, byte_lens = fast_match_tokenizer_anchors(
            anchor_frame, tokenizer, vocab_size=meta.vocab_size
        )
        bridge = solve_analytical_mount_bridge(
            anchor_frame,
            model_id=meta.model_id,
            embed_weight=contract.embed_tokens.weight,
            lm_head_weight=contract.lm_head.weight,
            anchor_indices=a_idx,
            target_token_ids=t_ids,
            utf8_byte_lens=byte_lens,
            quant_mode=quant_mode,
            device=device,
        )
        self.current_af_bridge = bridge
        self.current_af_header = universal_header
        return bridge

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
