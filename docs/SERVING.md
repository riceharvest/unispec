# Serving UniSpec Across Every Inference Engine

UniSpec uses one shared **`48 MB` universal prior (`unispec-v1`)** and one native core (`crates/unispec-core` + `UniSpecRuntime`) across **vLLM V1**, **SGLang**, **HuggingFace Transformers**, **llama.cpp**, and **Strata / custom C++ & Rust engines** — with zero target weights and zero engine forks.

---

## 0. Installation & Weights (`unispec-v1`)

### Python (`vLLM` / `SGLang` / `HuggingFace`)

**From `main` (recommended for the current `v2` / `Core1DS2-Next` runtime):**

```bash
git clone https://github.com/riceharvest/unispec.git
cd unispec
pip install -e . --no-build-isolation --no-deps
# Or directly from GitHub:
# pip install git+https://github.com/riceharvest/unispec.git
```

**Legacy prebuilt `v1.0.0` wheel (no Rust or `nvcc` required, Python 3.11+, CUDA 12/13, `sm_80/86/89/90/100/120` — predates the `v2` / `Core1DS2-Next` runtime):**

```bash
pip install https://github.com/riceharvest/unispec/releases/download/v1.0.0/unispec-1.0.0-cp311-abi3-manylinux_2_34_x86_64.whl
```

**Prebuilt standalone C-ABI tarballs (`libunispec_core.so` + `unispec.h` for `llama.cpp` / `Strata` / C++):**
- CUDA: `https://github.com/riceharvest/unispec/releases/download/v1.0.0/unispec-core-v1.0.0-linux-x86_64-cuda.tar.gz`
- Vulkan 1.1 (AMD / Intel XPU / NVIDIA): `https://github.com/riceharvest/unispec/releases/download/v1.0.0/unispec-core-v1.0.0-linux-x86_64-vulkan.tar.gz`

### Universal Weights (`48 MB`)

- **Auto-download (online):** set `UNISPEC_AUTO_DOWNLOAD=1` (defaults to `UNISPEC_HF_REPO=darioooooo0o/unispec-v1`).
- **Air-gapped / local path:** point `UNISPEC_MODEL_PATH=/path/to/unispec-v1` (directory containing `model.safetensors` + `config.json`) and optionally enforce integrity with `UNISPEC_MODEL_SHA256=<sha256>`.

### Live Self-Learning HUD (`unispec serve` & `unispec bench`)

Running `unispec serve` in an interactive terminal automatically enables a live 2 Hz ANSI HUD pinned to the top of your terminal (zero GPU hot-path overhead — it tails a non-blocking JSON snapshot via `UNISPEC_HUD_STATS_PATH`):

```text
UniSpec HUD | RadixArk/Qwen4-35B-A3B-NVFP4 (vllm, K=5) | GEAR-2 ACTIVE | up  18.5s | swaps=24 reqs=60
  τ (tok/step): 2.68 (peak 2.84, α=0.67)  [▁▂▃▃▄▅▆▆▇███]
  Throughput  :  271.4 tok/s              [▂▃▄▅▆▇▇█████]
```

**Common flags:**
```bash
# Latency-focused B=1..8 (K=5) with persistent adapter cache
unispec serve RadixArk/Qwen4-35B-A3B-NVFP4 --engine vllm --k 5 --cache-dir /var/lib/unispec/adapters

# High-concurrency B=8..64 (K=3), TP=2, passing extra vLLM flags through directly
unispec serve Qwen/Qwen3-8B --engine vllm --k 3 --tp 2 --port 8000 --max-model-len 32768

# SGLang or llama.cpp
unispec serve Qwen/Qwen3-8B --engine sglang --k 3
unispec serve /path/to/model.gguf --engine llamacpp --model-path /path/to/unispec-v1/model.safetensors

# Disable HUD (e.g. systemd / Docker logs) or preview the exact resolved command
unispec serve Qwen/Qwen3-8B --engine vllm --no-hud
unispec serve Qwen/Qwen3-8B --engine vllm --dry-run

# Watch live throughput climb against a running server (supports SSE decode tok/s + concurrency sweep)
unispec bench http://127.0.0.1:8000 --model Qwen/Qwen3-8B --num-prompts 16 --concurrency 1,8
```

*(The HUD auto-disables when stdout is not a TTY, e.g. in CI or piped logs. Pass `--model-path /path/to/unispec-v1` for air-gapped deploys.)*

---

## 1. vLLM V1 (Production Serving)

UniSpec registers automatically via `pyproject.toml`'s `vllm.general_plugins` entry point — no wrapper script or vLLM fork required.

### OpenAI-Compatible Server (`unispec serve` or `vllm serve`)

```bash
# One-command launcher with live τ & tok/s sparkline HUD
unispec serve RadixArk/Qwen4-35B-A3B-NVFP4 --engine vllm --k 3 --cache-dir /var/lib/unispec/adapters

# Or invoke vllm serve directly:
UNISPEC_AUTO_DOWNLOAD=1 vllm serve RadixArk/Qwen4-35B-A3B-NVFP4 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.92 \
  --compilation-config '{"max_cudagraph_capture_size": 512}' \
  --speculative-config '{
    "method": "unispec",
    "num_speculative_tokens": 3,
    "speculator_options": {
      "adapter_cache_dir": "/var/lib/unispec/adapters"
    }
  }'
```

> **Tip (`K` choice & CUDA-graph capture cap):** Use `"num_speculative_tokens": 5` for latency-sensitive `B = 1` serving (`1.98×–2.39×` on workload-adapted completions), or `3` for high-concurrency `B = 8..64` clusters. Always ensure `max_cudagraph_capture_size >= max_num_seqs * (K + 1)` (either via `--compilation-config '{"max_cudagraph_capture_size": ...}'` / `recommended_vllm_compilation_config(max_num_seqs, num_speculative_tokens)` or by lowering `--max-num-seqs`) so verify batches at `B > 1` stay inside CUDA graphs instead of warning and falling back to eager.
>
> **Note (`LFM3-1.7B` / ShortConv models):** Upstream `vLLM V1` currently clamps ShortConv/hybrid models to `K = 0` because it lacks verified in-place ShortConv rejection rollback. To run `LiquidAI/LFM3-1.7B` with UniSpec speculative decoding, use **`llama.cpp`**, **`HFUniSpecShim`**, **`xe-serve`**, or a vLLM build with verified ShortConv rollback.

### Offline / Batch Python API (`vllm.LLM`)

```python
from vllm import LLM, SamplingParams
from unispec.vllm_plugin import recommended_vllm_compilation_config

llm = LLM(
    model="Qwen/Qwen3-8B",
    tensor_parallel_size=1,  # TP=2, 4, 8 supported (0 MB extra VRAM on ranks 1..TP-1)
    max_num_seqs=64,
    compilation_config=recommended_vllm_compilation_config(max_num_seqs=64, num_speculative_tokens=3),
    speculative_config={
        "method": "unispec",
        "num_speculative_tokens": 3,
        "speculator_options": {
            "pretrained_ckpt": "/path/to/unispec-v1",       # or UNISPEC_MODEL_PATH
            "adapter_cache_dir": "/var/lib/unispec/adapters", # auto-saves & warm-resumes
        },
    },
)
outputs = llm.generate(["Write a FastAPI healthcheck endpoint."], SamplingParams(temperature=0.0, max_tokens=128))
```

### Docker (`vLLM`)

```bash
docker build -f docker/Dockerfile.vllm -t unispec-vllm:latest .
docker run --gpus all -p 8000:8000 \
  -v /var/lib/unispec/adapters:/adapters \
  unispec-vllm:latest Qwen/Qwen3-8B \
  --speculative-config '{"method":"unispec","num_speculative_tokens":3,"speculator_options":{"adapter_cache_dir":"/adapters"}}'
```

### Multi-GPU Tensor Parallelism (`TP = 2..8`)

Pass `--tensor-parallel-size 2` (or `4`, `8`) as usual. UniSpec automatically mounts only on **Rank 0** (`~510–550 MB` total VRAM) and broadcasts `[B, K]` draft IDs over vLLM's NCCL `device_group` so **Ranks `1..TP-1` use `0.0 MB` extra VRAM**.

---

## 2. SGLang (via `SglangUniSpecShim`)

Use [`SglangUniSpecShim`](../python/unispec/engines/sglang_shim.py) to plug UniSpec into SGLang's speculative worker loop (zero hard dependency on SGLang internals, full `RadixCache` and chunked-prefill safety):

```python
from unispec.engines.sglang_shim import SglangUniSpecShim

shim = SglangUniSpecShim()

# 1. Once at worker startup (after model & tokenizer load)
shim.init_worker(
    tokenizer=tokenizer,
    hidden_dim=model_config.hidden_size,     # or None for token-only mode
    tp_group=tp_group,                       # auto-unwraps GroupCoordinator.device_group
    pretrained_ckpt="/path/to/unispec-v1",
    model_id=model_path,
)

# 2. Right after SGLang warmup / CUDA-graph capture (clears dummy warmup noise)
shim.reset_after_warmup()

# 3. On every verify / extend step
shim.verify_feedback(
    reqs=batch.reqs,
    verified_tokens=committed_toks,          # [B, T] int32 (-1 padded)
    is_chunked_prefill=chunked_flags,        # skips mid-prefill chunks automatically
    captured_hidden=frontier_hidden_states,  # [B, D] strictly verified frontier rows
)

# 4. Draft next K tokens for active decode requests
draft_ids = shim.draft_batch(batch.reqs, K=3)  # [B, K] int32 (-1 on bypass)

# 5. On request completion or RadixAttention retraction
shim.finish_or_retract(finished_or_retracted_reqs)
```

### Docker (`SGLang`)

```bash
docker build -f docker/Dockerfile.sglang -t unispec-sglang:latest .
```

---

## 3. HuggingFace `transformers` (via `HFUniSpecShim`)

Works out of the box on any `PreTrainedModel` (CausalLMs, VLMs like Gemma-3/4 & Qwen-VL, and non-Transformer SSMs like LFM2/LFM3) without ever setting `output_hidden_states=True`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from unispec.engines.hf_shim import HFUniSpecShim

model_id = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")

shim = HFUniSpecShim()
shim.attach(model, tok, pretrained_ckpt="/path/to/unispec-v1")

input_ids = tok("Explain speculative decoding in 3 bullet points:", return_tensors="pt").input_ids.to("cuda")
out_ids = shim.generate_speculative(model, input_ids, max_new_tokens=128, K=5, temperature=0.0)
print(tok.decode(out_ids[0], skip_special_tokens=True))

shim.finish_requests(["hf_0"])
shim.detach()
```

---

## 4. `llama.cpp` (Local AI — CUDA, Vulkan 1.1, Metal, CPU)

Zero Python and zero PyTorch required. Pick the GPU backend matching your hardware:

```bash
# 1. Build libunispec_core for your backend:
cargo build --release -p unispec-core --features vulkan   # AMD Radeon / Intel Arc / NVIDIA (Vulkan 1.1)
# cargo build --release -p unispec-core --features cuda   # NVIDIA CUDA
# cargo build --release -p unispec-core --features metal  # Apple Silicon (Metal)
# cargo build --release -p unispec-core                   # Pure CPU fallback

# 2. Build the llama.cpp runner against your local llama.cpp build:
cmake -S examples/llama_cpp_unispec -B build/llama_unispec \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp \
  -DLLAMA_BUILD_DIR=/path/to/llama.cpp/build \
  -DUNISPEC_ROOT=$PWD
cmake --build build/llama_unispec -j

# 3. Run any GGUF model with live online self-learning:
./build/llama_unispec/unispec_llama_runner \
  /path/to/model.gguf \
  /path/to/unispec-v1/model.safetensors
```

> **Cross-engine adapters:** Adapters saved in `.safetensors` format by `vLLM` or `SGLang` warm-load directly into `llama.cpp` and `Strata` (and vice versa), keyed automatically by `(safe_prefix(model_id), sha256(model_id)[:8], sha256(vocab_bytes)[:8], hidden_dim)` — full `model_id` strings are always hashed so long shared-prefix model paths never collide.

---

## 5. `Strata` & Custom C / C++ / Rust Engines (`unispec.h`)

Link `libunispec_core` and include [`crates/unispec-core/include/unispec.h`](../crates/unispec-core/include/unispec.h). Share **one `UniSpecHandle*`** across all concurrent requests using `slot_id = 0..63` (all 64 slots run on GPU on CUDA and Vulkan and share one `AsyncRustTrainer` + adapter cache file). The entire integration is 5 C-ABI calls:

```c
#include "unispec.h"

// 1. Mount ONCE at model load (CSR flat UTF-8 vocab bytes + optional hidden_dim)
UniSpecHandle* h = unispec_mount(
    "/path/to/unispec-v1/model.safetensors",
    flat_vocab_bytes, vocab_offsets, vocab_size,
    eos_ids, n_eos,
    hidden_dim,                  // 0 for token-only mode
    "/var/lib/unispec/adapters", // NULL to disable disk persistence
    "my-model-id"
);

// 2. Call ONCE per request after prompt prefill (RESETS slot_id before ingesting prompt;
//    NEVER call inside the decode loop!)
unispec_warmup_prompt(h, slot_id, prompt_ids, prompt_len);

// 3. On every verify step: feed newly committed tokens + optional frontier hidden & top-16 logprobs
unispec_observe(
    h, slot_id, committed_ids, n_committed,
    num_accepted, num_proposed,
    frontier_h_fp32_or_null,
    top16_ids_or_null, top16_logprobs_or_null
);

// 4. Draft next K tokens (~0.42 ms on CUDA / Vulkan across slots 0..63)
int32_t drafts[5];
size_t k_eff = unispec_propose(h, slot_id, 5, drafts);

// 5. On request finish / eviction, and shutdown
unispec_on_finish(h, slot_id);
unispec_free(h);
```

---

## 6. Production Operations & Safety Knobs

| Knob / Env Var | Default | Purpose |
|---|---|---|
| `UNISPEC_AUTO_DOWNLOAD=1` | `0` | Auto-fetch `unispec-v1` from `UNISPEC_HF_REPO` (`darioooooo0o/unispec-v1`). |
| `UNISPEC_MODEL_PATH` | — | Explicit local checkpoint directory/file for air-gapped deployments. |
| `UNISPEC_MODEL_SHA256` | — | Verify checkpoint SHA-256 on `mount()` (refuses tampered files). |
| `UNISPEC_BYPASS=1` | `0` | Instant zero-restart kill-switch (SPMD-safe across TP ranks) falling back to Vanilla AR. |
| `adapter_cache_dir` | `None` | Enables crash-safe atomic `.safetensors` auto-save and Request-#0 warm-resume across restarts. |
| `auto_ridge_stepdown` | `True` | Automatically sets `disable_by_batch_size` at the GPU compute ridge (`256 / (1 + K) - 1`) to protect p99 latency at extreme concurrency. |
| `--compilation-config` | vLLM default (`512`) | Set `max_cudagraph_capture_size >= max_num_seqs * (K + 1)` (or use `recommended_vllm_compilation_config(...)`) so `B > 1` verify batches do not overflow CUDA graph capture into eager mode. |
| `runtime.get_metrics()` | — | Returns live `alpha_ema`, `swaps_applied`, `train_steps_done`, `active_slots`, `bypass_active`, and NaN rollback count for Prometheus/Grafana scraping. |
