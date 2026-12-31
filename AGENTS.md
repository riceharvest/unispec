# AGENTS.md — UniSpec Integration & Workload Tuning Guide

This file is the authoritative reference for AI coding agents and ML systems engineers integrating, serving, or tuning **UniSpec** (`https://github.com/riceharvest/unispec`, weights: `https://huggingface.co/darioooooo0o/unispec-v1`).

---

## 1. Core Architectural Invariants (Never Violate)

1. **Zero target weights:** Never read or couple to target `embed_tokens`, `lm_head`, or internal transformer/MoE/SSM layers. UniSpec operates strictly on committed token IDs + optional final-layer frontier hidden states (`h_t`) + optional `top16` verifier logprobs.
2. **Zero draft KV cache:** Per-request state is flat (`~10 KB/slot`), `O(1)` in context length.
3. **TP Rank-0 ownership:** On `TP >= 2`, UniSpec mounts **only on Rank 0** (`~510–550 MB` total VRAM) and broadcasts `[B, K]` draft IDs over the raw NCCL CUDA `ProcessGroup` (`0.0 MB` extra VRAM on Ranks `1..TP-1`). Never branch on Rank-0-only floats (`alpha_ema`, `swaps_applied`) before `dist.broadcast` — keep all TP ranks in SPMD lockstep.
4. **Zero-sync steady state:** Never insert `.item()`, `.cpu()`, or `torch.cuda.synchronize()` inside `observe()` or `propose()`.
5. **`runtime_v2` is default:** `vllm_plugin.py` defaults to `runtime_v2=True` and honors `UNISPEC_MODEL_PATH` / `UNISPEC_AUTO_DOWNLOAD=1` (`UNISPEC_HF_REPO=darioooooo0o/unispec-v1`).

---

## 2. Workload Tuning Matrix

Pick settings directly from this table based on the target workload:

| Workload | Recommended `K` | Online Learning | Key Flags / Settings | Why |
|---|---:|---|---|---|
| **Local AI / Single-User Coding (`B = 1`, `pi`, CLI, RTX 3060/4090/5090, Mac, AMD/Intel)** | **`5`** (`3` for `<3B` models) | **ON** (`True`) | `adapter_cache_dir`, `cargo build --release -p unispec-core --features vulkan\|cuda\|metal` | Maximizes per-request `tok/s` (`1.7×–2.4×` AR); `K = 3` avoids verify-step overhead on `<3B` models (`LFM3-1.7B`). |
| **Enterprise High-Concurrency (`B = 8..64+`, Dense 8B–12B & MoE 26B–35B+)** | **`3`** | **ON** (`True`) | `auto_ridge_stepdown: True`, `adapter_cache_dir`, `--gpu-memory-utilization 0.92–0.94`, `--compilation-config` with `max_cudagraph_capture_size >= max_num_seqs * (K + 1)` | At `B >= 16` on fine-grained MoEs (`Qwen4-35B`, `Gemma-4-26B`), `K > 3` activates too many routed experts; `K = 3` matches Native MTP step latency while cutting `B=64` p99 by `33%–46%`. Extending the CUDA-graph cap prevents `B > 1` verify batches from falling back to eager. |
| **Structured JSON / MCP Tool-Calls** | **`5`** (`B=1..8`) / **`3`** (`B=16+`) | **ON** (`True`) | `--enable-auto-tool-choice`, `XGrammar` / `json_schema` | Byte-level trie + suffix matching hits `3.5–4.2 τ` (`402 tok/s` on Qwen4-35B). |
| **Active LoRA / Fine-Tune Serving** | **`3`–`5`** | **ON** (`True`, never freeze) | Separate `model_id` per LoRA (or shared `adapter_cache_dir`) | Static base drafters collapse to `~1.08 τ` under LoRA shift; UniSpec adapts live to `4.23 τ` in ~25–60 requests. |
| **Multimodal VLMs (`Gemma-3/4`, `Qwen-VL`)** | **`3`** | **ON** (`True`) | No vision encoder changes needed; `VLLM_ATTENTION_BACKEND=TRITON_ATTN` if FlashInfer XQA fails on Gemma | UniSpec automatically collapses long `<image_pad>` runs during prompt warmup without host syncs. |
| **Non-Transformer SSM / Hybrid (`LFM2`, `LFM3`, Mamba)** | **`3`** | **ON** (`True`) | `auto_ridge_stepdown: True`; use `llama.cpp`, `HFUniSpecShim`, `xe-serve`, or vLLM with verified ShortConv rollback | Upstream `vLLM V1` currently clamps ShortConv (`LFM3-1.7B`) to `K = 0` due to missing in-place rejection rollback. On engines with verified rollback, keeps `B = 1..16` net-positive (`1.34×` at `B=1`, `1.06×` at `B=8..16`) and cleanly steps down at `B >= 32`. |
| **Multi-Tenant / Strict Privacy** | **`3`** | **ON** (`True`) | Call `reset_tenant` / isolate `tenant_id` | Guarantees `0.0%` cross-tenant suffix leakage (`tests/test_production_gates_6_7_8.py`). |
| **Air-Gapped / Regulated Prod** | **`3`** | **ON** or **OFF** | `UNISPEC_AUTO_DOWNLOAD=0`, `UNISPEC_MODEL_PATH`, `UNISPEC_MODEL_SHA256` | Zero outbound network calls; refuses tampered checkpoints on `mount()`. |
| **Intel XPU (`Arc` / `Battlemage` / `Max`)** | **`3`** | **ON** (`True`) | Python: auto-uses `torch.xpu` BF16 + `torch.xpu.Stream`; C++: `--features vulkan` | Zero CUDA dependency; Vulkan 1.1 requires zero vendor extensions. |

---

## 3. Online Self-Learning Lifecycle & Persistence

- **Cold start → Warm:** Starts at `>= 1.0×` immediately (zero offline pre-bake needed), warms in **~9–10 s** (`60` prompts on 8B–26B) to **~90 s** (`1,000` prompts on 35B MoE), and converges cleanly by `~1,000–2,000` prompts with zero catastrophic forgetting.
- **Persistent warm restarts:** Always set `adapter_cache_dir` in production. Adapters are saved atomically (`tmp.{pid}.{tid}` + `os.replace`) keyed by `(safe_prefix(model_id), sha256(model_id)[:8], sha256(vocab_bytes)[:8], hidden_dim)` (full `model_id` is always hashed so long shared-prefix paths never collide) and warm-load on Request #0 after restart.
- **Cross-engine transfer:** The `.safetensors` adapter schema is identical across `vLLM`, `SGLang`, `HuggingFace`, `llama.cpp`, and `Strata` — an adapter learned in `vLLM` loads directly into `llama.cpp` `Q4_K_M` and vice versa.
- **NaN / Poisoning protection:** `AsyncAdapterTrainer` snapshots last-known-good weights and automatically rolls back on any non-finite gradient or weight update.
- **Zero-restart emergency bypass:** Set `UNISPEC_BYPASS=1` (or `runtime.set_bypass(True)`) to fall back to Vanilla AR immediately without restarting the server.

---

## 4. Engine Integration Traps (Avoid These When Wiring New Engines)

1. **Dummy warmup / CUDA-graph pollution:** `vLLM` (`profile_run` + `capture_model`) and `SGLang` run dummy batches during startup. Always call `shim.reset_after_warmup()` **after** graph capture so Request #1 starts with `ema_count == 0` (preserving loaded adapter EMA if warm-resumed).
2. **Mid-chunked-prefill rows & `warmup_prompt` reset contract:** Never call `observe()` on a request still in mid-chunked-prefill (`has_frontier=False`). Wait until its first generation frontier token, then warm its cold slot **once**: in Python (`UniSpecRuntime`), call `warmup_prompts_batch()` (Python-only; batched across new slots in `<= 6` GPU calls); in the C/Rust ABI (`unispec.h`), call `unispec_warmup_prompt(h, slot_id, prompt_ids, len)` **once** per request before the first `propose()` / `observe()` — **`unispec_warmup_prompt()` resets the slot**, so never call it inside the decode loop!
3. **Share one `UniSpecHandle` across concurrent slots (C/Rust ABI):** Mount one `UniSpecHandle*` per model and pass `slot_id = 0..63` for concurrent requests. All 64 slots execute on GPU (CUDA & Vulkan) and share one `AsyncRustTrainer` + adapter cache file; mounting multiple handles on the same cache path in one process triggers a collision warning and isolates secondary save paths (`_h<id>`).
3. **Rejected draft hidden states:** Slice `hidden_states` strictly at the **last verified/accepted frontier position** of each request — never pass rejected draft hidden states into `observe()`.
4. **Stale slot leaks on abort/preemption:** Hook **both** normal completion AND preemption/retraction/client-abort into `on_requests_finished_or_preempted()` / `finish_or_retract()` / `unispec_on_finish()`.
5. **Padded vocabulary IDs:** Some models pad `lm_head` beyond `len(tokenizer)`. Always mask any token ID `>= len(vocab_bytes)` to `-1` (handled automatically in `UniSpecRuntime.observe()`).
6. **Tight HBM (`--gpu-memory-utilization 0.94`):** All online trainer optimizer buffers (`.grad`, `exp_avg`, `exp_avg_sq`) are pre-allocated inside `mount()` (`ΔVRAM < 0.01 MB` on unlock). Never lazily allocate GPU tensors after `mount()`.
7. **vLLM CUDA-graph capture cap (`max_cudagraph_capture_size < max_num_seqs * (K + 1)`):** vLLM's default capture cap (`512`) is smaller than `max_num_seqs * (K + 1)` when serving `K >= 3` at `max_num_seqs >= 128`, triggering a startup warning and eager fallback at `B > 1`. Pass `--compilation-config '{"max_cudagraph_capture_size": ...}'` (or build it via `unispec.vllm_plugin.recommended_vllm_compilation_config(max_num_seqs, num_speculative_tokens)`) or lower `--max-num-seqs` so `max_cudagraph_capture_size >= max_num_seqs * (K + 1)`.

---

## 5. Observability & Verification Commands

### Live Metrics (`Prometheus` / Grafana)
Call `runtime.get_metrics()` to export:
- `alpha_ema` (true accepted/proposed draft ratio, `0.05..0.95`)
- `swaps_applied`, `train_steps_done`, `nan_rollbacks`
- `active_slots`, `bypass_active`

### Local Verification Suite
```bash
# Production hardening gates (10k soak, NaN rollback, multi-tenant isolation, air-gap, kill-switch)
UNISPEC_MODEL_PATH=/path/to/unispec-v1 pytest -q tests/test_production_gates_6_7_8.py

# Hidden production gates (0.94 HBM zero-OOM, multi-GPU device discipline, 8-way save/load race, phantom vocab)
UNISPEC_MODEL_PATH=/path/to/unispec-v1 pytest -q tests/test_hidden_gates_1_4_5.py

# Cross-engine shim determinism (vLLM / SGLang / HF)
pytest -q tests/test_engine_shims_determinism.py

# Native Rust core unit tests
cargo test -p unispec-core --lib
```
