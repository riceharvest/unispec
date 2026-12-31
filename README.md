<div align="center">

# UniSpec

**One `48 MB` universal speculative draft head. Zero target weights. Zero teacher model. Self-learns live.**

[![Project Page](https://img.shields.io/badge/Project%20Page-Live%20Demo-38bdf8?style=flat-square)](https://riceharvest.github.io/unispec/)
[![Weights](https://img.shields.io/badge/HuggingFace-unispec--v1-ffd21e?style=flat-square)](https://huggingface.co/darioooooo0o/unispec-v1)
[![Universal Prior](https://img.shields.io/badge/Universal%20Prior-48%20MB-3fb950?style=flat-square)](#architecture)
[![Target Weights](https://img.shields.io/badge/Target%20Weights-Zero-58a6ff?style=flat-square)](#architecture)
[![Engines](https://img.shields.io/badge/Engines-vLLM%20%C2%B7%20SGLang%20%C2%B7%20HF%20%C2%B7%20llama.cpp%20%C2%B7%20Strata-bc8cff?style=flat-square)](#serving)
[![Backends](https://img.shields.io/badge/Backends-CUDA%20%C2%B7%20Vulkan%20%C2%B7%20Metal%20%C2%B7%20CPU-f0883e?style=flat-square)](#serving)
[![License](https://img.shields.io/badge/License-Apache--2.0%20%2B%20Weights-gray?style=flat-square)](#license)

</div>

---

UniSpec replaces per-model, multi-gigabyte, teacher-distilled draft heads (`Native MTP`, `DFlash2`, `DSpark`, `EAGLE`) with a single L2-resident **`unispec-v1` (`48 MB` weights; `~203 MB` active CUDA runtime VRAM in `v2` / `Core1DS2-Next` vs. `~530 MB` in `v1.1` and `~2.2 GB` for Native MTP)** universal prior that mounts blind onto any model architecture and adapts online at **`0.00 ms` extra draft latency**.

> **Interactive Project Page:** [riceharvest.github.io/unispec](https://riceharvest.github.io/unispec/) · **60-Second Single-GPU Demo:** [`examples/quickstart_60s.py`](examples/quickstart_60s.py)

<p align="center">
  <img src="docs/assets/unispec_live_hud_demo.gif" alt="UniSpec Live Self-Learning HUD vs Vanilla AR" width="96%" />
</p>

### What's New in `v2` (`Core1DS2-Next` — Parallel Long-Context Agents & Multi-LoRA Serving)

- **`Core1DS2-Next` (`UNISPEC_PROFILE=agent-parallel`):** `~203 MB` active CUDA runtime VRAM (`0 MB` leaked on `close()`), `LEND` 1-reader far anchor, `FLASHLight` basis folding, narrow-margin `VECD-MoE` QSD weighting, `CompactGDN` tree rollback, and `<50 µs` zero-oracle high-batch (`B >= 32`) / KV-pressure bypass (`B=1: 2.25×, B=8: 2.57×, B=16: 1.29×, B=32: 1.026×`).
- **Concurrent Multi-LoRA Online Adaptation:** LRU-bounded per-`lora_id` / `(tenant_id, lora_id)` adapter bank (`UNISPEC_MAX_LORA_ADAPTERS`, default `16`) with strict per-request tenant isolation by default and opt-in `UNISPEC_TRUSTED_TEAM_MODE=1` for local/small-team servers sharing same-LoRA adaptation without cross-LoRA bleed.
- **Quantized & CPU-Offloaded `embed_tokens` CUDA-Graph Safety:** `runtime_v2` never calls target `embed_tokens` inside CUDA graphs; `StaticMultiLayerTapBuffer` resolves devices from tapped decoder layers, plus `inspect_target_embedding_safety(model)` diagnostics.
- **`LICENSE-WEIGHTS` v1.1:** raised organization threshold to **`$50M+`** revenue/funding and carved out self-hosted local/small-team internal routers and open-source plugins.

### `v1.1` (`60B` Multi-Horizon CPC Prior — Same `48 MB` Footprint)

- **+0.23 to +0.74 τ Day-0 cold-start leap** across chat, code, and JSON (resumed `21B → 60B` unique tokens with `CPC t+2..t+4` lookahead + `5B` W8A16 STE cooldown; **beats `2.6 GB` Native MTP on `Qwen4-35B` JSON `τ` (`3.17` vs `3.05`) on Request #0 before online learning even starts**).
- **64-slot native GPU state (`CUDA` & `Vulkan 1.1`):** flat `1.65 ms` (Blackwell CUDA) / `3.4 ms` (RTX 3060 Vulkan) across `slot 0..63` with bit-exact state isolation.
- **Zero-sync steady-state hot path (`vLLM 0.36+` ready):** eliminated per-step CUDA syncs (`-2.04 ms/step` on `Qwen4-35B`, `all_gates_passed: true` on live `vllm serve` HTTP gates with `3/3` greedy exact, `16/16` XGrammar, `0` stop leaks).

<p align="center">
  <img src="docs/assets/v1_1_60b_upgrade.png" alt="UniSpec v1.1 (60B CPC) Day-0 Upgrade & 64-Slot Native GPU Scaling" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/v1_1_qwen4_day0_vs_mtp.png" alt="Qwen4-35B-A3B-NVFP4 UniSpec v1.1 Cold Day-0 vs Native MTP" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/unispec_knockouts.png" alt="Where 48 MB UniSpec Decisively Beats Static Drafters" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/qwen4_b1_showdown.png" alt="Qwen4-35B-A3B B=1 Showdown vs Native MTP" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/vs_mtp_dflash2_scaling.png" alt="High-Batch Production Scaling (B = 8..64) — Throughput & p99 Tail Latency" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/online_maturity_and_multimodel.png" alt="Live Online Self-Learning Maturity & Multi-Model Speedup" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/pi_live_learning_rtx3060.png" alt="Real Pi Coding-Agent Live Self-Learning on Consumer RTX 3060" width="96%" />
</p>

---

## Architecture

```mermaid
flowchart LR
    T["Target Engine<br/>(vLLM · SGLang · llama.cpp · Strata)"] -->|"verified tokens + optional h_t"| O["observe()<br/>0-sync GPU state"]
    O -->|"low-priority CUDA stream"| A["Async Online Trainer<br/>(0.00 ms merged weights)"]
    A -.->|"2 µs swap"| C["unispec-v1 (48 MB)<br/>(0 draft KV cache)"]
    O --> C
    C -->|"propose(K) ~0.45 ms"| T
```

| Pillar | Design |
|---|---|
| **Model Agnostic** | Zero access to `embed_tokens`, `lm_head`, or internal layers. Works blind across Dense, MoE, GDN, VLM, SSM/Liquid, LoRAs, and `BF16 / FP8 / AWQ / NVFP4 / GGUF`. |
| **Engine Agnostic** | Shared native Rust/C++/CUDA/Vulkan/Metal core (`crates/unispec-core`). `0 MB` extra VRAM on TP ranks `1..TP-1`. |
| **Teacherless Universal Prior** | Single `48 MB` checkpoint (`unispec-v1`) covering any vocabulary up to 262k+ with zero teacher distillation. |
| **Live Self-Learning** | Warms from 100% cold start in **~9 seconds** (60 prompts) and climbs monotonically over live traffic with automatic NaN/poisoning rollback. |

---

## Serving

### `vLLM V1` (Zero-Fork Plugin · `TP = 1..8`)

```bash
# Install from `main` for the current `v2` / `Core1DS2-Next` runtime (recommended):
pip install -e .
# Or directly from GitHub:
# pip install git+https://github.com/riceharvest/unispec.git

# Legacy prebuilt v1.0.0 wheel (multi-arch sm_80..120 CUDA 12/13, zero compiler;
# predates the v2 / Core1DS2-Next runtime):
# pip install https://github.com/riceharvest/unispec/releases/download/v1.0.0/unispec-1.0.0-cp311-abi3-manylinux_2_34_x86_64.whl

# Option A: One-command CLI with live τ & tok/s sparkline HUD (auto-enables in TTY; pass `--no-hud` for logs, `--dry-run` to inspect)
unispec serve RadixArk/Qwen4-35B-A3B-NVFP4 --engine vllm --k 5

# Watch live climb from another terminal (SSE decode tok/s + concurrency sweep):
unispec bench http://127.0.0.1:8000 --model RadixArk/Qwen4-35B-A3B-NVFP4 --num-prompts 16 --concurrency 1,8

# Option B: Direct vllm serve (ensure max_cudagraph_capture_size >= max_num_seqs * (K + 1) to avoid eager fallback at B > 1)
UNISPEC_AUTO_DOWNLOAD=1 vllm serve RadixArk/Qwen4-35B-A3B-NVFP4 \
  --max-num-seqs 64 \
  --compilation-config '{"max_cudagraph_capture_size": 512}' \
  --speculative-config '{"method": "unispec", "num_speculative_tokens": 5}'
```

*(Install from `main` for `runtime_v2` / `Core1DS2-Next`; the legacy `v1.0.0` wheel predates `v2`. Set `--compilation-config '{"max_cudagraph_capture_size": ...}'` — or generate it with `recommended_vllm_compilation_config(max_num_seqs, num_speculative_tokens)` — so `max_cudagraph_capture_size >= max_num_seqs * (K + 1)` and vLLM does not warn or fall back to eager at `B > 1`. Use `num_speculative_tokens: 3` for `B = 8..64`, `UNISPEC_MODEL_PATH=/path/to/unispec-v1` for air-gapped deploys, and `"adapter_cache_dir"` for warm restarts. See [`AGENTS.md`](AGENTS.md) for workload tuning.)*

### Parallel Long-Context Agent Serving (`UNISPEC_PROFILE=agent-parallel`)

For many parallel coding/tool-use agents over 100+ growing turns (`64K–900K` context), set `UNISPEC_PROFILE=agent-parallel` to activate `Core1DS2-Next`:
- **Native CUDA batch + CUDA graph replay:** `libunispec_batch.so` (`propose_dev` + `moe_knapsack_dev`) with `48 MB` universal prior weights and `~203 MB` active CUDA runtime VRAM (including online replay buffers and native batch pools; `0 MB` leaked after `spec.close()`).
- **Strict per-session isolation & concurrent LoRAs (`TenantIsolatedSuffixCache` + LRU adapter bank):** supports **per-`lora_id` / `(tenant_id, lora_id)` online adaptation** (`max_lora_adapters=16` via `UNISPEC_MAX_LORA_ADAPTERS`) instead of freezing multi-LoRA serving to one static state, while keeping strict cross-tenant isolation ON by default (`tenant_isolation_mode="request_local"`). For individuals or small trusted teams sharing a private server, set **`UNISPEC_TRUSTED_TEAM_MODE=1`** to share same-LoRA online adaptation and suffix hits across team sessions with zero cross-LoRA contamination.
- **Quantized / CPU-offloaded target `embed_tokens` CUDA-graph safety:** `Core1DS2-Next` (`runtime_v2=True`) is 100% zero-weight and **never invokes target `embed_tokens` inside CUDA graphs**; `StaticMultiLayerTapBuffer` resolves its CUDA device from tapped decoder layers (never CPU-offloaded `embed_tokens`), and `inspect_target_embedding_safety(model)` reports full safety diagnostics across standard GPU, quantized, and CPU-offloaded embeddings.
- **Exact lossless `T > 0` verification (`DSpruce`):** shortlist + tail-mass normalization preserves exact target distribution invariance at `T > 0` alongside `T = 0` greedy bit-exactness.
- **Hard zero-regression guard (`ParallelAgentZeroRegressionGuard`):** O(1) `<50 µs` `K = 0` fast-path bypass under high-batch (`B >= 32`) / `128K+` / KV pressure saturation with periodic probe re-entry (plus `set_kv_pressure()` coordination with `ManifoldKV v5` burst demotion).

```bash
# Standalone UniSpec agent-parallel profile on stock vLLM V1
UNISPEC_PROFILE=agent-parallel vllm serve Qwen/Qwen3-8B \
  --speculative-config '{"method": "unispec", "num_speculative_tokens": 4}'

# Full 3-plugin stack: Frank weights + ManifoldKV v5 KV cache + UniSpec drafting
UNISPEC_PROFILE=agent-parallel MANIFOLD_KV_PROFILE=agent-parallel-longctx \
  vllm serve /path/to/frank-model \
  --quantization frank --load-format frank \
  --kv-cache-dtype manifold_4b_s4d2b \
  --speculative-config '{"method": "unispec", "num_speculative_tokens": 4}'

# Small trusted team / local server with concurrent LoRAs sharing per-LoRA online adaptation
UNISPEC_PROFILE=agent-parallel UNISPEC_TRUSTED_TEAM_MODE=1 \
  vllm serve Qwen/Qwen3-8B --enable-lora --max-loras 8 \
  --speculative-config '{"method": "unispec", "num_speculative_tokens": 4}'
```

### `llama.cpp` (Local AI · CUDA / Vulkan 1.1 / Metal)

```bash
# Prebuilt Linux C-ABI (CUDA / Vulkan): https://github.com/riceharvest/unispec/releases/tag/v1.0.0
cargo build --release -p unispec-core --features vulkan   # or: cuda | metal
cmake -S examples/llama_cpp_unispec -B build/llama_unispec \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp -DLLAMA_BUILD_DIR=/path/to/llama.cpp/build -DUNISPEC_ROOT=$PWD
cmake --build build/llama_unispec -j
./build/llama_unispec/unispec_llama_runner /path/to/model.gguf /path/to/unispec-v1/model.safetensors
```

<details>
<summary><b>SGLang, HuggingFace Transformers &amp; Strata / Custom C++ C-ABI</b></summary>

#### `SGLang` (`SglangUniSpecShim`)
```python
from unispec.engines.sglang_shim import SglangUniSpecShim

shim = SglangUniSpecShim()
shim.init_worker(tokenizer=tok, hidden_dim=cfg.hidden_size, tp_group=tp_group, pretrained_ckpt="/path/to/unispec-v1")
shim.reset_after_warmup()
# Per step:
shim.verify_feedback(batch.reqs, committed_toks, captured_hidden=frontier_h)
draft_ids = shim.draft_batch(batch.reqs, K=3)
shim.finish_or_retract(done_reqs)
```

#### `HuggingFace transformers` (`HFUniSpecShim`)
```python
from unispec.engines.hf_shim import HFUniSpecShim

shim = HFUniSpecShim()
shim.attach(model, tok, pretrained_ckpt="/path/to/unispec-v1")
out_ids = shim.generate_speculative(model, input_ids, max_new_tokens=128, K=5, temperature=0.0)
```

#### `Strata` &amp; Custom C / C++ / Rust Engines (`crates/unispec-core/include/unispec.h`)
```c
UniSpecHandle* h = unispec_mount(ckpt_path, vocab_bytes, vocab_offsets, vocab_size, eos_ids, n_eos, hidden_dim, cache_dir, model_id);
// Call ONCE per request after prompt prefill (resets slot_id — never call in decode loop!)
unispec_warmup_prompt(h, slot_id, prompt_ids, prompt_len);
unispec_observe(h, slot_id, committed_ids, n_committed, n_acc, n_prop, frontier_h_fp32_or_null, top16_ids_or_null, top16_lp_or_null);
size_t k_eff = unispec_propose(h, slot_id, 5, drafts);  // all slots 0..63 run on GPU (CUDA & Vulkan)
unispec_on_finish(h, slot_id);
```

See **[`docs/SERVING.md`](docs/SERVING.md)** for full Dockerfiles, `TP = 2..8`, `UNISPEC_BYPASS=1` kill-switch, and Prometheus metrics.

</details>

---

## Production Hardening

| Check | Result | Verification |
|---|---|---|
| **10,000-step continuous soak** (`379` live swaps) | `ΔVRAM = +0.000 MB`, `ΔRSS = +0.04 MB` | [`test_production_gates_6_7_8.py`](tests/test_production_gates_6_7_8.py) |
| **Tight HBM (`--gpu-memory-utilization 0.94`)** | `0` OOMs on live online adaptation (`+0.0026 MB` post-`mount()`) | [`test_hidden_gates_1_4_5.py`](tests/test_hidden_gates_1_4_5.py) |
| **Live HTTP SSE, correctness & chaos (`vllm serve`)** | `all_gates_passed: true` — `16/16` XGrammar `json_schema`, `--reasoning-parser`, `--enable-auto-tool-choice`, `n=4`, `logprobs=5`, `3/3` greedy exact (`0` divergences), `0` stop leaks, `24/24` `T=0.6` eval (`0.0%` delta), `12k+` ctx + aborts + Poisson QPS | [`run_v1_1_http_serving_gates.py`](benchmarks/run_v1_1_http_serving_gates.py) · [`v1_1_60b_http_serving_gates.json`](benchmarks/artifacts/v1_1_60b_http_serving_gates.json) |
| **Crash-safe, DP=8 & multi-tenant** | Atomic saves (`320` concurrent ops, `0` races), `0.0%` cross-tenant leakage, `UNISPEC_BYPASS=1` kill-switch | [`test_production_gates_6_7_8.py`](tests/test_production_gates_6_7_8.py) · [`test_hidden_gates_1_4_5.py`](tests/test_hidden_gates_1_4_5.py) |

<details>
<summary><b>Verified Benchmark Tables & Raw JSON Artifacts</b></summary>

#### `RadixArk/Qwen4-35B-A3B-NVFP4` · `B = 1` Showdown (RTX 5090, `vLLM V1`)
| Mode | Extra VRAM | ALL `τ` | ALL Decode | ALL Wall | JSON Decode | Chat Decode |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla AR | `0 MB` | `0.985` | `154.8` | `136.8` | `154.8` | `154.8` |
| Native MTP (`K=3`) | `+2,200 MB` | `2.735` | `299.9` | `230.7` | `400.1` | `239.9` |
| **UniSpec (`K=5`)** | **`+533 MB`** | **`3.241`** | **`311.8`** | **`271.1`** | **`402.4`** | **`254.4`** |

#### Pure Live Online Self-Learning Across Models & Batch Sizes — Workload-Adapted Completions (`RTX PRO 6000`, `K = 3`, 100% Cold Start)
| Model (Vocab) | Live Warmup | `B = 1` | `B = 8` | `B = 16` | `B = 32` | `B = 64` `p99 TPOT` |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-8B`** (152k BPE) | `8.9 s` | `2.39×` | `1.72×` | `1.44×` | `1.27×` | `15.3` vs `80.4 ms` |
| **`Mistral-Nemo-12B`** (held-out 131k Tekken) | `10.4 s` | `2.16×` | `1.21×` | `1.14×` | `1.04×` | `23.5` vs `135.4 ms` |
| **`Gemma-4-26B-A4B-it`** (262k Unigram SP MoE VLM) | `10.0 s` | `1.42×` | `1.21×` | `1.11×` | `1.08×` | `21.7` vs `32.1 ms` (`B=32`) |
| **`Qwen4-35B-A3B-NVFP4`** (248k MoE/GDN) | `88.5–131 s` | `1.71×` | `1.27×` | `1.13×` | `1.10×` | `27.0` vs `44.7 ms` (`1.00×` @ `B=64`) |
| **`LiquidAI/LFM3-1.7B`** (65k Liquid/Conv/SSM)\* | `21.6 s` | `1.34×` (`450` tok/s) | `1.06×` (`2.58 τ`) | `1.05×` (`2.46 τ`) | `0.79×` *(auto-stepdown)* | `2.21` vs `2.96 ms` (`B=1`) |

*Notes:*
- *Methodology (`eval_multimodel_batch_sweep.py`): numbers above (including `2.39×` on `Qwen3-8B`) measure **workload-adapted completions** — held-out prompts drawn from the same 50/50 structured JSON/code/MCP + technical-prose domain templates after live online warmup, evaluated as raw completions (`ignore_eos=True`, `64` tokens, `T=0.0`). This tests online adaptation to a recurring workload, not cold-start open-ended chat.*
- *\*`LiquidAI/LFM3-1.7B` engine path: upstream `vLLM V1` currently clamps ShortConv/hybrid models to `K = 0` because it lacks verified in-place ShortConv rejection rollback. The `LFM3-1.7B` results above used a vLLM path with verified ShortConv rollback; for `LFM3-1.7B` today, use `llama.cpp`, `HF` (`HFUniSpecShim`), `xe-serve`, or a vLLM build with verified ShortConv rollback.*
- *In the high-batch scaling chart, UniSpec and Native MTP run on `vLLM V1` (`K=3`, `RTX PRO 6000`), while Official DFlash2 runs on its custom `SGLang` fork (upstream `vLLM` does not support DFlash2 on Qwen4; SGLang DFlash2's exact-match rate was `0.33–0.42`).*

- [`qwen4_b1_showdown.json`](benchmarks/artifacts/qwen4_b1_showdown.json)
- [`qwen4_maturity_and_stepdown.json`](benchmarks/artifacts/qwen4_maturity_and_stepdown.json)
- [`qwen4_online_3000p_climb.json`](benchmarks/artifacts/qwen4_online_3000p_climb.json)
- [`qwen4_batch_gear2_sweep.json`](benchmarks/artifacts/qwen4_batch_gear2_sweep.json)
- [`multimodel_online_gear2_sweep.json`](benchmarks/artifacts/multimodel_online_gear2_sweep.json)
- [`universal_4family_gear2_matrix.json`](benchmarks/artifacts/universal_4family_gear2_matrix.json)
- [`lfm3_continuous_k3_sweep.json`](benchmarks/artifacts/lfm3_continuous_k3_sweep.json)
- [`pi_rtx3060_lfm3_ar_12unique.json`](benchmarks/artifacts/pi_rtx3060_lfm3_ar_12unique.json) · [`pi_rtx3060_lfm3_unispec_12unique.json`](benchmarks/artifacts/pi_rtx3060_lfm3_unispec_12unique.json)
- [`qwen4_35b_sglang_dflash2.json`](benchmarks/artifacts/qwen4_35b_sglang_dflash2.json)
- [`v1_1_60b_day0_ab.json`](benchmarks/artifacts/v1_1_60b_day0_ab.json) · [`v1_1_60b_qwen4_b1_showdown.json`](benchmarks/artifacts/v1_1_60b_qwen4_b1_showdown.json) · [`v1_1_60b_http_serving_gates.json`](benchmarks/artifacts/v1_1_60b_http_serving_gates.json)
- [`v1_1_60b_lfm3_1p7b_fixed_batch_sweep.json`](benchmarks/artifacts/v1_1_60b_lfm3_1p7b_fixed_batch_sweep.json) · [`cuda_multislot_verify.json`](benchmarks/artifacts/cuda_multislot_verify.json)
- [`v1_1_http_serving_gates.json`](benchmarks/artifacts/v1_1_http_serving_gates.json)
- [`v1_1_wh32_qwen3_8b.json`](benchmarks/artifacts/v1_1_wh32_qwen3_8b.json)
- [`v1_1_sglang_micro_tree.json`](benchmarks/artifacts/v1_1_sglang_micro_tree.json)

</details>

<details>
<summary><b>Repository Layout</b></summary>

- `crates/unispec-core/` — Native Rust + CUDA + Vulkan 1.1 + Metal core & C-ABI (`include/unispec.h`)
- `python/unispec/runtime/` — Universal runtime, online trainer, and native CUDA bridge
- `python/unispec/engines/` — Thin `<150`-line shims for `vLLM`, `SGLang`, `HuggingFace`
- `examples/llama_cpp_unispec/` — C++ `llama.cpp` CUDA/Vulkan runner
- `docker/` — Production `Dockerfile.vllm` and `Dockerfile.sglang`
- `tests/` & `benchmarks/` — Hardening gates, multi-model harnesses, and chart generator

</details>

---

## Acknowledgments

Compute and multi-architecture GPU benchmarking powered by **[CloudRift](https://www.cloudrift.ai/)**.

## License

- **Code** ([`LICENSE`](LICENSE)): **Apache-2.0** — free to use, modify, and integrate into upstream engines (`vLLM`, `SGLang`, `llama.cpp`, `Strata`).
- **`unispec-v1` Weights** ([`LICENSE-WEIGHTS`](LICENSE-WEIGHTS), **v1.1**):
  - **Free, no permission needed** for personal/local AI, hobbyists, academics, open-source projects/plugins, self-hosted private/local small-team servers (including internal request routers, API-key management, and automatic draft-model selection), and internal business use under **`$50M`** annual revenue and **`$50M`** external funding.
  - **30-day non-production Enterprise Evaluation / PoC** permitted for `$50M+` organizations without a commercial license.
  - **Commercial / Enterprise license required** only for production use by organizations with `>=$50M` annual revenue/funding, or commercial cloud GPU serving platforms / external third-party SaaS/inference APIs — contact `dev@darioa.nl` or [@imdariotoo](https://x.com/imdariotoo) on X.
