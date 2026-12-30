# UniSpec v2 — Engine- & Model-Agnostic 2-Tier Neural Refiner Notes

Date: 2026-12-21  
Hardware Reference: Intel Arc Pro B70 (`bmg_g31`), `Muse-Glimmer-1.5-30B-INT4`, BF16 KV (`--max-seq 65536`), single-stream `pi` agentic workflows.

---

## 1. Current Verified B70 Baselines (Uncontested)

| Config | Tasks | Wall (s) | Pure Decode (tok/s) | vs AR | E2E (tok/s) | $\tau$ | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| AR baseline (`--greedy`) | `fix_and_test,feature_refactor` | 99.16 | 32.15 | 1.00x | 25.51 | 1.00 | `~31.1 ms/step` |
| UniSpec v8 optimal (`--greedy`, warm) | `fix_and_test,feature_refactor` | 53.32 | **74.97** | **2.33x** | 46.90 | **2.81** | `BUD=7` (`M<=8`), `KC=0`, `NK=3`, `BURST=15`, `T1>=3g`, `HV top1=44.3% / top8=72.7%` |
| DFlash-2 `K=15` (`--greedy`) | `fix_and_test,feature_refactor` | 34.41 | 191.89 | 5.97x | 73.52 | 9.43 | Model-specific 1.2B bidirectional drafter |
| AR baseline (`--greedy`) | `explore,fix_and_test,feature_refactor` | 119.65 | 34.25 | 1.00x | 25.89 | 1.00 | 3-task baseline |
| UniSpec v8 optimal (`--greedy`, out-of-box) | `explore,fix_and_test,feature_refactor` | 86.16 | **67.26** | **1.96x** | 43.47 | 2.52 | `avg_tree=0.13ms`, `avg_fwd=34.12ms`, `avg_d2h=0.07ms` |
| UniSpec v8 optimal (default Muse sampling) | `explore,fix_and_test,feature_refactor` | 86.60 | **56.80** | **1.66x** | 37.57 | 2.06 | `avg_fwd=33.27ms`, lossless rejection sampling |

Persisted warm adapter: `/home/dario/.cache/unispec/muse-glimmer-b70-optimal`  
Installed profilers: `/home/dario/.local/bin/unitrace` (Intel PTI 2.4.1, L0 device/API/stall profiling), `/usr/bin/bpftrace`, `/usr/bin/ocloc`.

### Key Hardware Measurements (`unitrace -d`, 10K–22K context on B70)
- `mg_q4_embed_bf16` (`M <= 16`): **`26 us`**
- `mg_q4_xmx_m16_i8_f32` (`lm_head`, full 200K vocab, `M = 1..16` simultaneously): **`1.27 ms`** (`+ 0.21 ms` `mg_top64_s1/s2` = **`1.48 ms` total**)
- Verify attention + linear delta vs `M=3` (`~33.8 ms`):
  - `M <= 8` (1 XMX tile): `~34.2–35.1 ms` (`+0.5–1.3 ms`)
  - `M <= 16` (2 XMX tiles): `~36.2–37.9 ms` (`+2.4–4.1 ms`)
  - `M > 16`: falls into `mg_dp_gemm_i8` prefill (`-11 tok/s` net loss at current $\tau$)
- Root cause of gap to DFlash-2 (`75` vs `192 tok/s`): **100% long-horizon neural accuracy** ($\tau = 2.81$ vs $9.43$), not verify or draft compute cost.

---

## 2. Core Constraints for v2
- **100% Engine-Agnostic:** Lives cleanly inside `unispec-core` for `xe-serve`, vLLM, SGLang, llama.cpp, TensorRT-LLM. Must **not** execute internal target Transformer layers or read engine-internal KV caches.
- **100% Model-Agnostic:** Works on any loaded target model without offline per-model drafter distillation.

### Minimal Engine Contract (~10 lines in any serving engine)
- **Existing hooks:** `committed_tokens`, `top16_logits`, `tapped_h` (`1–4` layer taps, standard EAGLE/UniSpec hook).
- **New optional callbacks:**
  1. `embed_tokens(ids[M]) -> [M, D_target]`
  2. `score_lm_head(h_hat[K, D_target]) -> topK(ids, logits)` (and sparse row gather `lm_head_rows(ids[16]) -> [16, D_target]` for training)
- Clean fallback: if an engine does not expose `lm_head`, fall back to GPU `HotVocabHead` + Byte-Trie.

---

## 3. 2-Tier Neural Architecture ("UniSpec + UniFlash")

### Tier 1 — Fast Universal Proposer (`0.4–0.8 ms`, already implemented)
- 64K O(1) bigram-indexed suffix matcher + JSON schema byte mask + 50M Byte-GRU + Split-RMSNorm GPU `HotVocabHead`.
- **Fast-path bypass:** Strong `>= 4`-gram verbatim matches skip Tier 2 completely (`< 5 us`) and burst straight to target verify (`M <= 16`).
- **Warm-start role:** On open-ended neural steps, Tier 1 seeds positions `1..K` with initial token guesses instead of blank `<mask>` tokens (**Draft-Guided Block Refinement**).

### Tier 2 — Model- & Engine-Agnostic Bidirectional Latent-Space Refiner (`~2.0 ms` + `~1.3 ms` `lm_head`)
Lives 100% inside `unispec-core` with its own GPU kernels and compact KV cache:

1. **Online Input/Output Subspace Adapters (`P_in`, `P_out`):**
   - `P_in: [4 * D_target] -> d_uni (1024)` fuses target tapped hidden states (`h_tap_0..3`) and target `embed_tokens(anchor_tok)` into UniSpec's fixed latent space.
   - `P_out: d_uni (1024) -> D_target` maps refined latent states back via residual skip:
     `h_hat_{t+k} = RMSNorm(h_last + P_out(u_hat_{t+k}))`.
2. **UniSpec-Owned Target-Context KV Ring (`4096 x 1024` FP16 = `8 MiB` VRAM):**
   - Populated from projected `tapped_h` during `warmup_prompt_hidden` (prefill) + verified decode steps.
   - Gives Tier 2 **4K-token cross-attention over the prompt's actual target hidden states** (identifiers, types, API signatures, JSON schemas) without coupling to the engine's KV cache.
3. **4–6 Layer Bidirectional Cross-Attention Block (`~150–300M` W4/W8 = `~100–200 MiB` VRAM):**
   - Input sequence: `[anchor_state, tier1_draft_1, ..., tier1_draft_K]`.
   - Cross-attends to the 4K projected target-hidden KV ring and refines all `K` positions jointly in **one parallel GPU pass** (`~2.0 ms` for `K = 15` on B70).
4. **Target `lm_head` Scoring + Calibrated Dynamic `M <= 16` Tree:**
   - One batched `score_lm_head(h_hat[K, D_target])` call (`~1.3 ms` for up to 16 rows on B70) produces exact 200K-vocab probabilities with zero cold-vocab / OOV penalty.
   - Build an EAGLE-2 style calibrated probability tree (`M = 8` or `M = 16`): deep chain when entropy is low, wide branches when uncertain.
5. **GPU Online Distillation — Prefill, Verify & Tool-Execution Idle Gaps:**
   - Trains **only the thin adapters** (`P_in`, `P_out`, and optional LoRA on Tier-2 attention/MLP — `~8M` params) on GPU using two fast losses (zero 200K softmax backprop):
     - **Dense Hidden-State Distillation:** `L_hidden = SmoothL1/Cosine(h_hat_{t+k}, h*_norm[t+k])` directly against the target's already-computed final-normed hidden rows (`6,656` floats/token of dense supervision).
     - **Sparse Top-16 Logit KL:** gather only the `16` target `lm_head` rows matching `tk_rows` (`16 x D_target` -> `~0.01 ms`), compute exact KL loss, backprop into `h_hat`.
   - **Prefill self-distillation:** retain the trailing `2,048–4,096` prompt `(tapped_h, tok, h*_norm)` rows during prefill and run `30–60` GPU mini-batch AdamW steps (`~60 ms`, invisible inside an 18s prefill) so adapters converge to the current repo/task **before Token #1**.
   - **Tool-gap idle training:** during `pi` tool execution (`pytest`, git, file edits = `0.5–5s` of 0% GPU load), run background GPU replay epochs at `0 ms` decode overhead.
   - **Repo-scoped persistence:** save `(P_in, P_out, LoRA)` per `(model_id, repo_hash)` (~15–30 MB FP16) for instant peak $\tau$ on repeat sessions.

---

## 4. Phased Implementation Roadmap & Expected Ceilings

| Phase / Variant | Offline Pretraining | Engine & Model Agnostic? | Expected B70 `pi` Decode | Expected $\tau$ |
|---|---|---|---:|---:|
| **Current UniSpec v8** (50M GRU + linear `HotVocabHead` + `M<=8` tree) | Done (50M GRU) | Yes | **75 tok/s** (`2.3x` AR) | 2.81 |
| **Stage A (Build next, zero offline pretraining):** Target `embed`/`lm_head` callback + `L_hidden` + sparse Top-16 KL + prefill/tool-gap GPU distillation + online 1-layer cross-attn over 2K projected `h` ring | None | Yes | **~105–135 tok/s** (`3.3–4.2x` AR) | 4.0–5.0 |
| **Stage B (One-time universal pretrain of Tier-2 Refiner):** Swap random-init Tier-2 block for a **150–300M W4/W8 bidirectional block pre-trained ONCE** across mixed open models (Qwen, Llama, Gemma, DeepSeek) via `L_hidden` + latent/byte distillation | One-time universal (never per-target) | Yes | **~145–175+ tok/s** (`4.5–5.5x` AR) | 6.0–8.0+ |
| **DFlash-2 reference** (1.2B Muse-specific drafter) | Per-model offline | No | 192 tok/s (`6.0x` AR) | 9.43 |

### Recommended Next-Session Execution Order
1. **Stage A.1:** Add optional `embed_tokens` + `score_lm_head` + `lm_head_rows` callbacks to `unispec-core` C API and `xe-serve` (`muse_glimmer_model.cpp`), keeping existing `HotVocabHead` + Byte-Trie as automatic fallback.
2. **Stage A.2:** Implement on-GPU `L_hidden + L_top16_kl` residual adapter (`P_in`, `P_out`, `K = 4..8` parallel heads) + 128-GRF 0-spill Level Zero forward/backward/AdamW kernels.
3. **Stage A.3:** Add prefill-tail (`2K–4K` tokens) + tool-gap idle GPU self-distillation + 2K–4K projected target-hidden KV ring with 1-layer GPU cross-attention, and benchmark end-to-end on `pi`.
4. **Stage B:** Design and run the one-time universal offline distillation of the 150–300M bidirectional Tier-2 Refiner checkpoint (`unispec-v2-refiner.safetensors`) to plug directly into the Stage A runtime with zero engine changes.
