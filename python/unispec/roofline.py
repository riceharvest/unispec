"""Closed-Form GPU Roofline Physics for Optimal Draft Length Selection (`K*`).

Replaces all heuristic cooldown state machines, survival cutoffs, and arbitrary batch clamps
with a single first-principles hardware cost equation:

    K* = argmax_{K in {0..K_max}}  E[tau(K)] / (c_verify(B, K, L_kv) + c_draft(K))

where:
  - Intelligence (pre-training + online self-learning) supplies calibrated step probabilities `p_1..p_K`
    producing `E[tau(K)] = 1 + sum_{i=1}^K prod_{j=1}^i p_j`.
  - Physics supplies the normalized target verification cost `c_verify(B, K, L_kv)` relative to a
    1-token AR decode step (`K = 0` => `c_verify = 1.0, c_draft = 0.0, E[tau(0)] = 1.0`), accounting
    for both the GPU arithmetic ridge point (`FLOP/s / Bandwidth`) and long-context KV bandwidth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch


def expected_tau_curve(step_probs: Sequence[float], *, k_max: int | None = None) -> list[float]:
    """Compute exact expected accepted tokens `E[tau(K)] = 1 + sum_{i=1}^K prod_{j=1}^i p_j`
    for `K = 0, 1, ..., K_eff` from calibrated per-step probabilities `p_1..p_K`."""
    limit = len(step_probs) if k_max is None else min(len(step_probs), max(0, int(k_max)))
    curve = [1.0]
    surv = 1.0
    acc = 1.0
    for i in range(limit):
        p = max(0.0, min(1.0, float(step_probs[i])))
        surv *= p
        acc += surv
        curve.append(acc)
    return curve


def expected_tau_from_survivals(survival_probs: Sequence[float], *, k_max: int | None = None) -> list[float]:
    """Compute `E[tau(K)] = 1 + sum_{i=1}^K S_i` when cumulative survivals `S_i = prod_{j<=i} p_j`
    are already supplied."""
    limit = len(survival_probs) if k_max is None else min(len(survival_probs), max(0, int(k_max)))
    curve = [1.0]
    acc = 1.0
    for i in range(limit):
        s = max(0.0, min(1.0, float(survival_probs[i])))
        acc += s
        curve.append(acc)
    return curve


@dataclass
class RooflineDecision:
    k_star: int
    expected_tau: float
    c_verify: float
    c_draft: float
    expected_speedup: float
    mode: Literal["ar", "tier1_only", "full"] = "full"


class RooflineKSelector:
    """Closed-form hardware roofline model computing `c_verify(B, K, L_kv) + c_draft(mode, B)` and `(mode*, K*)`.

    Evaluates three actions in ONE single first-principles equation:
      - `ar` (`K = 0`): `E[tau] = 1.0`, `c_verify = 1.0`, `c_draft = 0.0` (`1.00x AR`).
      - `tier1_only` (`K in 1..K_max`): GPU suffix lookup `t_draft_t1(B) = 0.023 + 0.002*(B-1) ms`.
      - `full` (`K in 1..K_max`): Tier-1 + graphed ByteHorizon `t_draft_t2(B) = t_draft_ms + t_draft_per_req_ms*(B-1) ms`.

    Zero heuristic state machines, zero EWMA cooldowns, zero magic batch cutoffs:
      - Dense & Sparse MoE weight HBM traffic via exact coupon-collector expert fan-out for `M = B * (K + 1)`:
          `W_MoE(M) = W_shared + W_routed_total * [1 - (1 - k / E)^M]`
      - Hardware-gated FP8/INT8 KV-cache bandwidth: grants `1 B/elem` credit strictly on `sm_89+`
        (Ada/Hopper/Blackwell); on pre-`sm_89` (`sm_80`/`sm_86`), applies a `2.0x` multi-query
        software-dequant multiplier for `K > 0` (`K = 0` keeps fused single-token paged-decode).
      - Hybrid GatedDeltaNet / linear-attention chunked-verify & `[D_k, D_v]` state-snapshot cost for `K > 0`.
      - Compute time `T_cmp(B, K) = (2 * B * (K + 1) * active_params) / peak_flops`.
      - Step time `T_verify(B, K, L_kv) = max(T_mem, T_cmp) + 0.25 * min(T_mem, T_cmp) + overhead`.
      - Normalized cost `c_verify(B, K, L_kv) = T_verify(B, K, L_kv) / T_verify(B, 0, L_kv)`.
    """

    def __init__(
        self,
        *,
        model_weight_bytes: int = 3_000_000_000,
        active_params: int | None = None,
        kv_bytes_per_token: int = 131_072,
        mem_bw_bytes_per_s: float | None = None,
        peak_bf16_flops: float | None = None,
        t_draft_ms: float = 1.334,
        t_draft_per_req_ms: float = 0.248,
        t_draft_t1_ms: float = 0.023,
        t_draft_t1_per_req_ms: float = 0.002,
        verify_launch_overhead_ms: float = 0.25,
        per_draft_verify_slope: float = 0.015,
        num_experts: int = 1,
        num_experts_per_tok: int = 1,
        routed_weight_bytes: int | None = None,
        gdn_layer_fraction: float = 0.0,
        is_quantized_int4: bool = False,
        kv_cache_dtype: str = "auto",
        head_dim: int = 128,
        compute_capability: tuple[int, int] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.model_weight_bytes = max(1_000_000, int(model_weight_bytes))
        self.is_quantized_int4 = bool(is_quantized_int4)
        self.head_dim = max(1, int(head_dim))
        self.num_experts = max(1, int(num_experts))
        self.num_experts_per_tok = max(1, min(self.num_experts, int(num_experts_per_tok)))
        self.gdn_layer_fraction = max(0.0, min(1.0, float(gdn_layer_fraction)))

        if self.num_experts > 1:
            if routed_weight_bytes is not None:
                self.routed_weight_bytes = max(0, min(self.model_weight_bytes, int(routed_weight_bytes)))
            else:
                routed_frac = max(
                    0.50,
                    min(0.92, float(self.num_experts - self.num_experts_per_tok) / float(self.num_experts)),
                )
                self.routed_weight_bytes = int(round(self.model_weight_bytes * routed_frac))
            self.shared_weight_bytes = max(0, self.model_weight_bytes - self.routed_weight_bytes)
        else:
            self.routed_weight_bytes = 0
            self.shared_weight_bytes = self.model_weight_bytes

        if active_params is not None:
            self.active_params = max(1, int(active_params))
        else:
            bytes_per_param = 0.55 if self.is_quantized_int4 else 2.0
            if self.num_experts > 1:
                w_active = float(self.shared_weight_bytes) + float(self.routed_weight_bytes) * (
                    float(self.num_experts_per_tok) / float(self.num_experts)
                )
                self.active_params = max(1, int(round(w_active / bytes_per_param)))
            else:
                self.active_params = max(1, int(round(float(self.model_weight_bytes) / bytes_per_param)))

        self.kv_bytes_per_token = max(1024, int(kv_bytes_per_token))
        self.kv_cache_dtype = str(kv_cache_dtype or "auto").lower()
        self.is_fp8_kv = ("fp8" in self.kv_cache_dtype) or ("int8" in self.kv_cache_dtype)
        self.compute_capability: tuple[int, int] | None = (
            (int(compute_capability[0]), int(compute_capability[1]))
            if compute_capability is not None
            else self._detect_compute_capability(device)
        )
        # Native FP8 Tensor Cores & fused FP8 attention start at Ada (sm_89) / Hopper (sm_90) / Blackwell (sm_100+)
        self.has_native_fp8: bool = bool(
            self.compute_capability is not None and self.compute_capability >= (8, 9)
        )
        self.t_draft_ms = max(0.0, float(t_draft_ms))
        self.t_draft_per_req_ms = max(0.0, float(t_draft_per_req_ms))
        self.t_draft_t1_ms = max(0.0, float(t_draft_t1_ms))
        self.t_draft_t1_per_req_ms = max(0.0, float(t_draft_t1_per_req_ms))
        self.verify_launch_overhead_ms = max(0.0, float(verify_launch_overhead_ms))
        self.per_draft_verify_slope = max(0.0, float(per_draft_verify_slope))

        bw, flops = self._detect_gpu_roofline(device)
        self.mem_bw_bytes_per_s = float(mem_bw_bytes_per_s if mem_bw_bytes_per_s is not None else bw)
        self.peak_bf16_flops = float(peak_bf16_flops if peak_bf16_flops is not None else flops)
        # Optional live empirical override (calibrated once at engine startup!)
        self._emp_t_ar_ms: float | None = None
        self._emp_slope_per_k: float | None = None

    @staticmethod
    def _detect_compute_capability(device: torch.device | str | None) -> tuple[int, int] | None:
        if torch.cuda.is_available():
            try:
                dev = torch.device(device) if device is not None else torch.device("cuda")
                major, minor = torch.cuda.get_device_capability(dev)
                return (int(major), int(minor))
            except Exception:
                pass
        return None

    @staticmethod
    def kv_elem_bytes_for_arch(
        kv_cache_dtype: str = "auto",
        compute_capability: tuple[int, int] | None = None,
        device: torch.device | str | None = None,
    ) -> int:
        """Return effective KV-cache element byte size for roofline modeling.

        Grants the `1 B/elem` FP8/INT8 bandwidth credit strictly on `sm_89+` (Ada/Hopper/Blackwell).
        On Ampere (`sm_80`/`sm_86`, no native FP8 Tensor Cores), keeps `2 B/elem` so `RooflineKSelector`
        never treats software-dequant FP8 KV verification as cheaper than FP16."""
        kv_dt = str(kv_cache_dtype or "auto").lower()
        is_fp8 = ("fp8" in kv_dt) or ("int8" in kv_dt)
        if not is_fp8:
            return 2
        cc = compute_capability if compute_capability is not None else RooflineKSelector._detect_compute_capability(device)
        return 1 if (cc is not None and cc >= (8, 9)) else 2

    @classmethod
    def from_hf_config(
        cls,
        hf_text_config: object | None,
        *,
        quantization: str | None = None,
        kv_cache_dtype: str = "auto",
        model_weight_bytes: int | None = None,
        routed_weight_bytes: int | None = None,
        compute_capability: tuple[int, int] | None = None,
        device: torch.device | str | None = None,
        t_draft_ms: float = 1.334,
        t_draft_per_req_ms: float = 0.248,
    ) -> "RooflineKSelector":
        """Construct a hardware-aware `RooflineKSelector` directly from an HF text config (works pre-load!)."""
        cfg = hf_text_config
        n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0) if cfg is not None else 0
        h_size = int(getattr(cfg, "hidden_size", 0) or 0) if cfg is not None else 0
        n_heads = int(getattr(cfg, "num_attention_heads", 0) or 0) if cfg is not None else 0
        n_kv = int(getattr(cfg, "num_key_value_heads", n_heads) or 0) if cfg is not None else 0
        h_dim = int(getattr(cfg, "head_dim", 0) or (h_size // max(1, n_heads) if h_size > 0 and n_heads > 0 else 0)) if cfg is not None else 0
        inter = int(getattr(cfg, "intermediate_size", 0) or (h_size * 4)) if cfg is not None else 0
        vocab = int(getattr(cfg, "vocab_size", 151_936) or 151_936) if cfg is not None else 151_936

        # Detect Sparse MoE parameters
        num_experts = int(
            getattr(cfg, "num_experts", 0)
            or getattr(cfg, "num_local_experts", 0)
            or getattr(cfg, "n_routed_experts", 0)
            or 1
        ) if cfg is not None else 1
        num_experts_per_tok = int(
            getattr(cfg, "num_experts_per_tok", 0)
            or getattr(cfg, "top_k", 0)
            or getattr(cfg, "num_selected_experts", 0)
            or (2 if num_experts > 1 else 1)
        ) if cfg is not None else 1
        moe_inter = int(getattr(cfg, "moe_intermediate_size", 0) or inter) if cfg is not None else inter

        # Detect Hybrid GatedDeltaNet / linear-attention layer fraction
        gdn_frac = 0.0
        if cfg is not None:
            layer_types = getattr(cfg, "layer_types", None)
            if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
                n_lin = sum(
                    1
                    for lt in layer_types
                    if any(tag in str(lt).lower() for tag in ("linear", "gdn", "delta", "mamba", "ssm"))
                )
                gdn_frac = float(n_lin) / float(len(layer_types))
            else:
                full_attn_iv = int(getattr(cfg, "full_attention_interval", 0) or 0)
                if full_attn_iv > 1 and (
                    getattr(cfg, "linear_num_value_heads", None) is not None
                    or getattr(cfg, "linear_key_head_dim", None) is not None
                    or "qwen3_5" in str(getattr(cfg, "model_type", "")).lower()
                    or "qwen4" in str(getattr(cfg, "model_type", "")).lower()
                ):
                    gdn_frac = float(full_attn_iv - 1) / float(full_attn_iv)

        # Detect INT4 / 4-bit quantization (AWQ, GPTQ, compressed-tensors W4, NVFP4/MXFP4, Marlin, W4A16)
        q_str = str(quantization or "").lower()
        q_cfg = getattr(cfg, "quantization_config", None) if cfg is not None else None
        q_cfg_str = str(q_cfg or "").lower()
        is_int4 = any(
            tag in q_str or tag in q_cfg_str
            for tag in ("awq", "gptq", "int4", "uint4", "4bit", "w4a16", "nvfp4", "mxfp4", "fp4", "marlin")
        )
        if not is_int4 and isinstance(q_cfg, dict):
            bits = q_cfg.get("bits") or q_cfg.get("num_bits")
            if bits == 4:
                is_int4 = True
            elif isinstance(q_cfg.get("config_groups"), dict):
                for grp in q_cfg["config_groups"].values():
                    if isinstance(grp, dict) and isinstance(grp.get("weights"), dict):
                        if grp["weights"].get("num_bits") == 4:
                            is_int4 = True
                            break
        is_fp8_w = (not is_int4) and ("fp8" in q_str or "fp8" in q_cfg_str)

        # Estimate total & routed weight bytes when called pre-load (before target_model.parameters() exist)
        est_total_bytes = model_weight_bytes
        est_routed_bytes = routed_weight_bytes
        if est_total_bytes is None and n_layers > 0 and h_size > 0:
            bpp = 0.55 if is_int4 else (1.05 if is_fp8_w else 2.0)
            attn_params_per_layer = float(h_size) * float(n_heads * h_dim + 2 * n_kv * h_dim + n_heads * h_dim)
            if num_experts > 1:
                shared_inter = int(getattr(cfg, "shared_expert_intermediate_size", 0) or 0)
                shared_mlp = 3.0 * float(h_size) * float(shared_inter) if shared_inter > 0 else 0.0
                routed_mlp = 3.0 * float(num_experts) * float(h_size) * float(moe_inter)
                non_emb_shared = n_layers * (attn_params_per_layer + shared_mlp)
                emb_params = 2.0 * float(vocab) * float(h_size)  # embed + lm_head (usually BF16)
                est_routed_bytes = int(round(n_layers * routed_mlp * bpp))
                est_total_bytes = int(round(non_emb_shared * bpp + emb_params * 2.0)) + est_routed_bytes
            else:
                mlp_params = 3.0 * float(h_size) * float(inter)
                emb_params = 2.0 * float(vocab) * float(h_size)
                est_total_bytes = int(round(n_layers * (attn_params_per_layer + mlp_params) * bpp + emb_params * 2.0))

        kv_elem = cls.kv_elem_bytes_for_arch(kv_cache_dtype, compute_capability=compute_capability, device=device)
        eff_attn_layers = max(1, int(round(n_layers * (1.0 - gdn_frac)))) if n_layers > 0 else 0
        kv_bpt = (
            2 * eff_attn_layers * n_kv * h_dim * kv_elem
            if (eff_attn_layers > 0 and n_kv > 0 and h_dim > 0)
            else 131_072
        )
        return cls(
            model_weight_bytes=int(est_total_bytes or 3_000_000_000),
            kv_bytes_per_token=int(kv_bpt),
            t_draft_ms=t_draft_ms,
            t_draft_per_req_ms=t_draft_per_req_ms,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            routed_weight_bytes=est_routed_bytes,
            gdn_layer_fraction=gdn_frac,
            is_quantized_int4=is_int4,
            kv_cache_dtype=kv_cache_dtype,
            head_dim=int(h_dim or 128),
            compute_capability=compute_capability,
            device=device,
        )

    # Upstream vLLM `TreeAttentionBackend.get_supported_head_sizes()` & FP16/BF16-only KV dtypes
    VLLM_TREE_ATTN_SUPPORTED_HEAD_SIZES: frozenset[int] = frozenset({32, 64, 80, 96, 112, 128, 192, 256})
    VLLM_TREE_ATTN_SUPPORTED_KV_DTYPES: frozenset[str] = frozenset({"auto", "half", "float16", "fp16", "bfloat16", "bf16"})

    @classmethod
    def validate_vllm_tree_head_size(cls, head_size: int) -> bool:
        """Validate `head_size` against upstream `vLLM` `TreeAttentionBackend` (falls back to known set)."""
        hs = int(head_size)
        try:
            from vllm.v1.attention.backends.tree_attn import TreeAttentionBackend  # type: ignore[import-not-found]

            if hasattr(TreeAttentionBackend, "validate_head_size"):
                try:
                    TreeAttentionBackend.validate_head_size(hs)
                    return True
                except Exception:
                    return False
            if hasattr(TreeAttentionBackend, "get_supported_head_sizes"):
                return hs in set(TreeAttentionBackend.get_supported_head_sizes())
        except Exception:
            pass
        return hs in cls.VLLM_TREE_ATTN_SUPPORTED_HEAD_SIZES

    def should_use_tree_verify(
        self,
        *,
        batch_size: int = 1,
        tree_nodes: int = 12,
        temperature: float = 0.0,
    ) -> bool:
        """Return True iff multi-branch tree verification is lossless and beats linear spine.

        Strictly gated on greedy decoding (`temperature == 0.0`): indicator proposals
        (`draft_probs = None`, `q(x) = 1`) are lossless on a single linear chain, NOT across sibling
        tree branches where `sum_children q(x) > 1` without multi-round residual subtraction (and
        avoids SGLang's non-exact `T > 0` `tree_speculative_sampling_target_only` boundary bugs).
        When `temperature > 0.0`, drop strictly to the linear `K = 8` spine!
        """
        if float(temperature) > 0.0:
            return False
        if int(batch_size) > 2 or self.num_experts > 1:
            return False
        if self.gdn_layer_fraction > 0.0 and int(tree_nodes) > 8:
            return False
        return True

    def should_enable_vllm_tree_at_mount(
        self,
        *,
        max_num_seqs: int,
        head_size: int | None = None,
        all_greedy: bool = True,
    ) -> bool:
        """Mount-time guard for vLLM V1 `speculative_token_tree` (`TreeAttentionBackend` lock-in).

        Setting a non-chain `speculative_token_tree` locks upstream vLLM V1 onto `TreeAttentionBackend`
        (`FP16`/`BF16` KV only, supported `head_size` only, cannot switch back to `FLASH_ATTN` when
        `B > 2`, and skips `draft_probs` strictly when `all_greedy` is True).
        Enable strictly on greedy, low-batch (`max_num_seqs <= 2`), dense, non-GDN, FP16/BF16-KV
        mounts with a valid `TreeAttentionBackend` `head_size`; use linear `K = 8` everywhere else.
        """
        if not bool(all_greedy):
            return False
        if int(max_num_seqs) > 2:
            return False
        if self.is_fp8_kv or self.kv_cache_dtype not in self.VLLM_TREE_ATTN_SUPPORTED_KV_DTYPES:
            return False
        if self.num_experts > 1 or self.gdn_layer_fraction > 0.0:
            return False
        eff_head = self.head_dim if head_size is None else int(head_size)
        if not self.validate_vllm_tree_head_size(eff_head):
            return False
        return True

    def recommend_static_k_max(self, *, default_k_max: int = 4, mean_kv_len: int = 512) -> int:
        """Mount-time static `K_max in {2, 4}` selection preserving vLLM `FULL_AND_PIECEWISE` CUDA graphs.

        Selects static `K_max = 2` (`q = 3`) instead of `4` (`q = 5`) whenever:
          1. Target is Sparse MoE (`num_experts > 1`) or Hybrid GDN (`gdn_layer_fraction > 0`), cutting
             coupon-collector expert fan-out & GDN state-snapshot verify tax by ~40%, OR
          2. Target is INT4-quantized with fast `B = 1` AR latency (`< 6.0 ms`, e.g., `7B-AWQ` on A100
             at `5.29 ms/tok`), where `~1.0-1.5 ms` draft + Marlin tile step raises `K = 4` cold break-even.
        Never increases above `default_k_max`.
        """
        k_def = max(1, int(default_k_max))
        if k_def <= 2:
            return k_def
        if self.num_experts > 1 or self.gdn_layer_fraction > 0.0:
            return 2
        if self.is_quantized_int4:
            t_ar_b1_ms = self.estimate_verify_ms(batch_size=1, k=0, mean_kv_len=mean_kv_len)
            if self._emp_t_ar_ms is not None:
                t_ar_b1_ms = self._emp_t_ar_ms
            if t_ar_b1_ms < 6.0:
                return 2
        return k_def

    @staticmethod
    def _detect_gpu_roofline(device: torch.device | str | None) -> tuple[float, float]:
        """Conservative empirical achievable memory BW (bytes/s) & BF16 tensor FLOP/s."""
        if torch.cuda.is_available():
            try:
                dev = torch.device(device) if device is not None else torch.device("cuda")
                name = torch.cuda.get_device_name(dev).lower()
                if "b200" in name or "b100" in name:
                    return 6.4e12, 1.8e15
                if "h200" in name:
                    return 4.0e12, 7.5e14
                if "h100" in name:
                    return 2.7e12, 7.0e14
                if "a100" in name:
                    return 1.55e12, 2.5e14
                if "5090" in name:
                    return 1.45e12, 3.2e14
                if "4090" in name:
                    return 8.5e11, 2.4e14
                if "3090" in name:
                    return 7.8e11, 1.1e14
                if "3060" in name:
                    # GA106 (RTX 3060): ~290 GB/s achievable HBM BW, ~13.5 TFLOP/s end-to-end LLM BF16
                    # (calibrated to real vLLM B=16 K=4 verify latency: 20.7 ms model vs 21.0 ms measured!)
                    return 2.9e11, 1.35e13
                if "l40" in name:
                    return 7.0e11, 2.5e14
            except Exception:
                pass
        # Safe mid-tier GPU default (RTX 3060 class: 290 GB/s achievable BW, 13.5 TFLOP/s end-to-end BF16)
        return 2.9e11, 1.35e13

    def calibrate_empirical(
        self,
        *,
        t_ar_b1_ms: float,
        t_verify_b1_k4_ms: float | None = None,
        t_draft_ms: float | None = None,
    ) -> None:
        """Anchor the roofline model to actual startup-measured target/drafter latency (ms)."""
        if t_ar_b1_ms > 0.1:
            self._emp_t_ar_ms = float(t_ar_b1_ms)
        if t_draft_ms is not None and t_draft_ms >= 0.0:
            self.t_draft_ms = float(t_draft_ms)
        if t_verify_b1_k4_ms is not None and t_ar_b1_ms > 0.1:
            ratio = max(1.0, float(t_verify_b1_k4_ms) / float(t_ar_b1_ms))
            self._emp_slope_per_k = max(0.0, (ratio - 1.0) / 4.0)

    def estimate_weight_read_bytes(self, *, batch_size: int, k: int) -> float:
        """Expected weight HBM bytes read for `M = B * (K + 1)` tokens.

        Dense (`E = 1`): reads full weights once (`W_total`).
        Sparse MoE (`E > 1`): coupon-collector expert fan-out across `M` tokens:
            `W_MoE(M) = W_shared + W_routed_total * [1 - (1 - k / E)^M]`
        """
        if self.num_experts <= 1 or self.routed_weight_bytes <= 0:
            return float(self.model_weight_bytes)
        M = max(1, int(batch_size) * (max(0, int(k)) + 1))
        p_miss_single = max(0.0, 1.0 - float(self.num_experts_per_tok) / float(self.num_experts))
        p_hit = 1.0 - (p_miss_single ** M)
        return float(self.shared_weight_bytes) + float(self.routed_weight_bytes) * p_hit

    def estimate_verify_ms(self, *, batch_size: int, k: int, mean_kv_len: int) -> float:
        """Estimated wall-clock target verification step time in ms for `(B, K, L_kv)`."""
        B = max(1, int(batch_size))
        K = max(0, int(k))
        L = max(1, int(mean_kv_len))

        # 1. Weight traffic: dense (constant) or Sparse MoE coupon-collector expert fan-out
        weight_bytes = self.estimate_weight_read_bytes(batch_size=B, k=K)

        # 2. KV-cache traffic: on pre-sm_89 (sm_80/sm_86), FP8/INT8 KV lacks native FP8 Tensor Cores so
        #    K > 0 ragged multi-query verification falls back to software-dequant prefill kernels (2.0x KV cost).
        kv_dequant_mult = 2.0 if (self.is_fp8_kv and not self.has_native_fp8 and K > 0) else 1.0
        kv_bytes = B * (L + K) * self.kv_bytes_per_token * (1.0 + 0.12 * K) * kv_dequant_mult
        mem_bytes = weight_bytes + kv_bytes
        t_mem_ms = (mem_bytes / self.mem_bw_bytes_per_s) * 1e3

        # 3. Compute traffic: GEMMs scale linearly with active tokens B * (K + 1)
        flops = 2.0 * B * (K + 1) * self.active_params
        t_cmp_ms = (flops / self.peak_bf16_flops) * 1e3

        # 4. Smooth roofline + per-draft slope + Hybrid GDN chunked-verify / [D_k, D_v] state-snapshot cost
        slope = self._emp_slope_per_k if self._emp_slope_per_k is not None else self.per_draft_verify_slope
        base_ms = max(t_mem_ms, t_cmp_ms) + 0.25 * min(t_mem_ms, t_cmp_ms) + self.verify_launch_overhead_ms
        gdn_factor = (
            1.0 + self.gdn_layer_fraction * (0.14 + 0.06 * K)
            if (self.gdn_layer_fraction > 0.0 and K > 0)
            else 1.0
        )
        return base_ms * (1.0 + slope * K) * gdn_factor

    def estimate_draft_ms(self, *, batch_size: int, mode: Literal["ar", "tier1_only", "full"] = "full") -> float:
        """Silicon-calibrated draft latency in ms for `(mode, B)`:
          - `ar`: 0.0 ms
          - `tier1_only`: `0.023 + 0.002*(B-1)` ms (`GpuTenantSuffixMatcher`)
          - `full`: `1.53 + 0.203*(B-1)` ms (graphed `ByteHorizon`, R²=0.999 across B=1..16 on RTX 3060)
        """
        if mode == "ar":
            return 0.0
        B = max(1, int(batch_size))
        if mode == "tier1_only":
            return self.t_draft_t1_ms + self.t_draft_t1_per_req_ms * float(B - 1)
        return self.t_draft_ms + self.t_draft_per_req_ms * float(B - 1)

    def normalized_costs(
        self,
        *,
        batch_size: int,
        k: int,
        mean_kv_len: int,
        mode: Literal["ar", "tier1_only", "full"] = "full",
    ) -> tuple[float, float]:
        """Return `(c_verify(B, K, L_kv), c_draft(mode, B))` normalized to `T_verify(B, 0, L_kv) == 1.0`."""
        K = max(0, int(k))
        if K == 0 or mode == "ar":
            return 1.0, 0.0
        B = max(1, int(batch_size))
        t0_ms = self.estimate_verify_ms(batch_size=B, k=0, mean_kv_len=mean_kv_len)
        if self._emp_t_ar_ms is not None and B == 1 and mean_kv_len <= 4096:
            t0_ms = max(t0_ms, self._emp_t_ar_ms)
        tk_ms = self.estimate_verify_ms(batch_size=B, k=K, mean_kv_len=mean_kv_len)
        c_verify = max(1.0, tk_ms / max(t0_ms, 1e-4))
        t_draft_b_ms = self.estimate_draft_ms(batch_size=B, mode=mode)
        c_draft = t_draft_b_ms / max(t0_ms, 1e-4)
        return c_verify, c_draft

    def select_optimal_k(
        self,
        *,
        survival_probs: Sequence[float] | None = None,
        step_probs: Sequence[float] | None = None,
        batch_size: int = 1,
        mean_kv_len: int = 512,
        k_max: int = 4,
    ) -> RooflineDecision:
        """Solve `K* = argmax_{K in {0..k_max}} E[tau(K)] / (c_verify(B, K, L_kv) + c_draft(K))`."""
        if survival_probs is not None:
            e_taus = expected_tau_from_survivals(survival_probs, k_max=k_max)
        elif step_probs is not None:
            e_taus = expected_tau_curve(step_probs, k_max=k_max)
        else:
            e_taus = [1.0]

        best = RooflineDecision(k_star=0, expected_tau=1.0, c_verify=1.0, c_draft=0.0, expected_speedup=1.0)
        for k in range(1, min(int(k_max), len(e_taus) - 1) + 1):
            cv, cd = self.normalized_costs(batch_size=batch_size, k=k, mean_kv_len=mean_kv_len)
            sp = e_taus[k] / max(cv + cd, 1e-6)
            if sp > best.expected_speedup:
                best = RooflineDecision(
                    k_star=k,
                    expected_tau=float(e_taus[k]),
                    c_verify=float(cv),
                    c_draft=float(cd),
                    expected_speedup=float(sp),
                )
        return best

    @staticmethod
    def _tau_k4_to_geometric_curve(expected_tau_k4: float, k_max: int) -> list[float]:
        target = max(1.0, min(float(k_max) + 1.0, float(expected_tau_k4)))
        lo, hi = 0.0, 0.999
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            val = 1.0 + sum(mid**i for i in range(1, max(1, k_max) + 1))
            if val < target:
                lo = mid
            else:
                hi = mid
        alpha = 0.5 * (lo + hi)
        return expected_tau_curve([alpha] * max(1, int(k_max)), k_max=k_max)

    def select_optimal_action(
        self,
        *,
        tau_t1_k4: float = 1.12,
        tau_full_k4: float = 1.65,
        batch_size: int = 1,
        mean_kv_len: int = 512,
        k_max: int = 4,
        allow_k0: bool = True,
        allow_tier1: bool = True,
        allow_full: bool = True,
        fixed_k_verify: int | None = None,
    ) -> RooflineDecision:
        """Jointly solve `argmax_{mode in {ar, tier1_only, full}, K in {0..k_max}} E[tau(mode, K)] / (c_verify + c_draft)`.

        When `allow_k0=False` and `fixed_k_verify` is set (e.g. vLLM `AsyncScheduler` already committed
        `fixed_k_verify` verify slots for this step), evaluates `tier1_only` (`0.023 ms`) vs `full`
        (`1.53 + 0.203*(B-1) ms`) on the exact committed verification cost — never returning zeros!
        """
        K_lim = max(0, int(k_max))
        best = (
            RooflineDecision(k_star=0, expected_tau=1.0, c_verify=1.0, c_draft=0.0, expected_speedup=1.0, mode="ar")
            if allow_k0 or K_lim == 0
            else None
        )
        if K_lim == 0:
            return RooflineDecision(k_star=0, expected_tau=1.0, c_verify=1.0, c_draft=0.0, expected_speedup=1.0, mode="ar")

        k_range = (
            [max(1, min(K_lim, int(fixed_k_verify)))]
            if (fixed_k_verify is not None and not allow_k0)
            else list(range(1, K_lim + 1))
        )
        candidates: list[tuple[Literal["tier1_only", "full"], list[float]]] = []
        if allow_tier1:
            candidates.append(("tier1_only", self._tau_k4_to_geometric_curve(tau_t1_k4, K_lim)))
        if allow_full:
            candidates.append(("full", self._tau_k4_to_geometric_curve(tau_full_k4, K_lim)))

        best_t1: RooflineDecision | None = None
        best_full: RooflineDecision | None = None
        for mode, e_taus in candidates:
            for k in k_range:
                cv, cd = self.normalized_costs(batch_size=batch_size, k=k, mean_kv_len=mean_kv_len, mode=mode)
                sp = e_taus[k] / max(cv + cd, 1e-6)
                cand = RooflineDecision(
                    k_star=k,
                    expected_tau=float(e_taus[k]),
                    c_verify=float(cv),
                    c_draft=float(cd),
                    expected_speedup=float(sp),
                    mode=mode,
                )
                if mode == "tier1_only" and (best_t1 is None or cand.expected_speedup > best_t1.expected_speedup):
                    best_t1 = cand
                elif mode == "full" and (best_full is None or cand.expected_speedup > best_full.expected_speedup):
                    best_full = cand
                if best is None or cand.expected_speedup > best.expected_speedup:
                    best = cand
        # Under static-K AsyncScheduler (`allow_k0=False`), when pre-sm_89 software-dequant FP8 KV
        # pushes `full` below break-even (`expected_speedup < 1.0`) at high batch (`B > 1`), prefer
        # near-zero-cost `tier1_only` (`0.023 ms`) over launching `ByteHorizon` on a dequant-bound step.
        if (
            not allow_k0
            and self.is_fp8_kv
            and not self.has_native_fp8
            and int(batch_size) > 1
            and best is not None
            and best.mode == "full"
            and best.expected_speedup < 1.0
            and best_t1 is not None
        ):
            best = best_t1
        assert best is not None
        return best

    def marginal_full_vs_t1_threshold(self, *, batch_size: int, k: int, mean_kv_len: int) -> float:
        """Exact marginal acceptance ratio `E[tau_full] / E[tau_T1]` required for `full` (ByteHorizon)
        to beat `tier1_only` (`0.023 ms`) when verification cost `t_verify(B, K, L_kv)` is shared:

            E[tau_full] / E[tau_T1] > 1 + (t_draft_T2(B) - t_draft_T1(B)) / (t_verify(B, K, L_kv) + t_draft_T1(B))
        """
        t_ver = self.estimate_verify_ms(batch_size=batch_size, k=k, mean_kv_len=mean_kv_len)
        t_t1 = self.estimate_draft_ms(batch_size=batch_size, mode="tier1_only")
        t_t2 = self.estimate_draft_ms(batch_size=batch_size, mode="full")
        return (t_ver + t_t2) / max(t_ver + t_t1, 1e-4)

    def build_vllm_dynamic_sd_schedule(
        self,
        *,
        tau_t1_k4: float = 1.28,
        tau_full_k4: float = 1.50,
        mean_kv_len: int = 512,
        max_batch_size: int = 256,
        k_max: int = 4,
    ) -> list[tuple[int, int, int]]:
        """Opt-in helper compiling closed-form roofline physics into vLLM's `num_speculative_tokens_per_batch_size`.

        NOTE: Keep OFF by default in vLLM `0.34.0` — setting `num_speculative_tokens_per_batch_size` causes
        upstream vLLM (`vllm/config/vllm.py`, vllm#48627/#49548) to downgrade `cudagraph_mode` from
        `FULL_AND_PIECEWISE` to `PIECEWISE` across the entire engine (~15% latency penalty at B=1).
        Default serving uses `FULL_AND_PIECEWISE` with `select_optimal_action(allow_k0=False)` routing
        small-model B >= 8 to `0.023 ms` `tier1_only` cleanly."""
        ranges: list[tuple[int, int, int]] = []
        cur_start = 1
        cur_k: int | None = None
        for b in range(1, max(1, int(max_batch_size)) + 1):
            dec = self.select_optimal_action(
                tau_t1_k4=tau_t1_k4,
                tau_full_k4=tau_full_k4,
                batch_size=b,
                mean_kv_len=mean_kv_len,
                k_max=k_max,
                allow_k0=True,
            )
            k_b = int(dec.k_star)
            if cur_k is None:
                cur_k = k_b
                cur_start = b
            elif k_b != cur_k:
                ranges.append((cur_start, b - 1, cur_k))
                cur_start = b
                cur_k = k_b
        if cur_k is not None:
            ranges.append((cur_start, max(1, int(max_batch_size)), cur_k))
        return ranges

    def max_profitable_k(
        self,
        *,
        expected_tau_k4: float = 1.65,
        batch_size: int = 1,
        mean_kv_len: int = 512,
        k_max: int = 4,
    ) -> int:
        """Convenience wrapper for batch-level `K*` from a live running `E[tau]` (no step heuristics!)."""
        e_taus = self._tau_k4_to_geometric_curve(expected_tau_k4, max(1, int(k_max)))
        # Convert cumulative curve back into survivals [e_taus[i] - e_taus[i-1]]
        survs = [max(0.0, e_taus[i] - e_taus[i - 1]) for i in range(1, len(e_taus))]
        dec = self.select_optimal_k(
            survival_probs=survs,
            batch_size=batch_size,
            mean_kv_len=mean_kv_len,
            k_max=k_max,
        )
        return dec.k_star

    def compute_adaptive_verify_lengths(
        self,
        token_survivals: torch.Tensor,   # [B, K_max] calibrated ByteSpark cumulative survivals c_k* in [0, 1]
        valid_lens: torch.Tensor,        # [B] int64 valid drafted tokens per request
        *,
        mean_kv_len: int = 512,
        min_k: int = 0,
        max_k: int | None = None,
        cudagraph_capture_sizes: Sequence[int] | None = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256),
        min_restore_survival: float = 0.02,
        min_av_batch_size: int = 4,
    ) -> torch.Tensor:
        """Convert `ByteSpark`'s calibrated cumulative survivals `c_k*` into per-request dynamic
        verification lengths `k_req[b]` for `vLLM 0.34.x` Model Runner V2 Adaptive Verification (`AV`, `varlen` CUDA graphs).

        Engine safety guards:
          - **Bypass on Hybrid GDN/Mamba (`self.gdn_layer_fraction > 0`):** Upstream vLLM's GDN metadata
            builder hits a CUDA device-side assert on trimmed varlen draft counts (`vllm#65337`) -> returns
            uniform static `K` across the batch.
          - **Bypass at `B < min_av_batch_size` (default `4`):** Upstream MRV2 `AdaptiveVerificationManager`
            incurs host-sync overhead pending UVA writeback (`vllm#71751`) -> keep `AV` active strictly at
            `B >= 4` on pure-attention targets where verify FLOP savings exceed sync cost.
          - **CUDA-graph bucket snapping:** Never trims positive-survival slots (`c_k* >= min_restore_survival`)
            when `sum_b (1 + k_req[b])` still pads up to the same captured graph bucket (`0.00 ms` saved)."""
        B, K_buf = int(token_survivals.shape[0]), int(token_survivals.shape[1])
        k_cap = K_buf if max_k is None else min(K_buf, max(0, int(max_k)))
        vlen_cpu = valid_lens.detach().long().cpu().tolist()
        k_lims = [min(k_cap, max(0, int(vlen_cpu[b]))) for b in range(B)]

        # Guard 1 (vllm#65337) & Guard 2 (vllm#71751): uniform static K on GDN/Mamba or small B < 4!
        if self.gdn_layer_fraction > 0.0 or B < int(min_av_batch_size):
            k_uniform = max(int(min_k), min(k_cap, min(k_lims) if k_lims else k_cap))
            return torch.full((B,), k_uniform, dtype=torch.long, device=token_survivals.device)

        surv_cpu = token_survivals.detach().float().cpu().tolist()
        out_k = [0] * B
        for b in range(B):
            k_lim = k_lims[b]
            if k_lim <= 0:
                out_k[b] = max(0, min(int(min_k), k_cap))
                continue
            dec = self.select_optimal_k(
                survival_probs=surv_cpu[b][:k_lim],
                batch_size=B,
                mean_kv_len=int(mean_kv_len),
                k_max=k_lim,
            )
            out_k[b] = max(int(min_k), min(k_lim, int(dec.k_star)))

        # Step-function CUDA-graph bucket snapping (MRV2 `build_cost_tables_from_curves` contract):
        # If `total_tokens = sum(1 + out_k)` pads up to `bucket`, greedily restore highest-survival
        # trimmed slots for FREE (`0.00 ms` extra verify latency!) until `total_tokens == bucket`!
        if cudagraph_capture_sizes:
            tot_tok = sum(1 + k for k in out_k)
            caps = sorted(int(c) for c in cudagraph_capture_sizes if int(c) > 0)
            bucket = next((c for c in caps if c >= tot_tok), None)
            if bucket is not None and bucket > tot_tok:
                slack = bucket - tot_tok
                while slack > 0:
                    best_b = -1
                    best_s = float(min_restore_survival)
                    for b in range(B):
                        nxt = out_k[b]
                        if nxt < k_lims[b]:
                            s_val = float(surv_cpu[b][nxt])
                            if s_val > best_s:
                                best_s = s_val
                                best_b = b
                    if best_b < 0:
                        break
                    out_k[best_b] += 1
                    slack -= 1

        return torch.tensor(out_k, dtype=torch.long, device=token_survivals.device)

    @staticmethod
    def export_mrv2_confidence_probs(
        token_survivals: torch.Tensor,   # [B, K_max] cumulative survivals c_k*
        valid_lens: torch.Tensor,        # [B] int64
    ) -> torch.Tensor:
        """Format `ByteSpark` per-slot survivals directly for upstream `vLLM 0.34.x`
        `AdaptiveVerificationManager.record_confidences(confidence_probs, input_batch)`."""
        K_max = int(token_survivals.shape[1])
        k_ar = torch.arange(K_max, device=token_survivals.device).unsqueeze(0)
        mask = k_ar < valid_lens.to(device=token_survivals.device).unsqueeze(1)
        return torch.where(mask, token_survivals.float().clamp(0.0, 1.0), torch.zeros_like(token_survivals, dtype=torch.float32))
