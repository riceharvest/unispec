#ifndef UNISPEC_H
#define UNISPEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct UniSpecHandle UniSpecHandle;

typedef struct UniSpecStats {
    size_t swaps_applied;
    size_t train_steps_done;
    int64_t ema_count;
    size_t total_ingested;
    float alpha_ema;
} UniSpecStats;

/* Mount zero-weight universal `unispec-v1` (`model.safetensors`) onto any model's vocab_bytes.
 * `vocab_offsets` has length `vocab_size + 1` (CSR offsets into `flat_vocab_bytes`).
 * Pass `adapter_cache_dir = NULL` to disable adapter persistence; `hidden_dim = 0` for token-only mode.
 * `model_id` is hashed in full (`sha256(model_id)[:8]`) alongside `vocab_bytes` and `hidden_dim` to form
 * the adapter cache filename, so long shared-prefix paths never collide.
 * Share ONE `UniSpecHandle*` across concurrent requests using `slot_id = 0..63` (all 64 slots run on GPU
 * via device-local slot state tables on CUDA & Vulkan and share one `AsyncRustTrainer` + adapter cache).
 */
UniSpecHandle* unispec_mount(
    const char* ckpt_path,
    const uint8_t* flat_vocab_bytes,
    const uint32_t* vocab_offsets,
    size_t vocab_size,
    const int32_t* eos_ids,
    size_t num_eos,
    size_t hidden_dim,
    const char* adapter_cache_dir,
    const char* model_id
);

void unispec_set_tier1(UniSpecHandle* h, int32_t enabled);

/* Warm up a newly started request slot from its prompt tokens (up to 4096 tokens for Tier-1 suffix
 * memory and the trailing 128 tokens for the Core1DS2 recurrent state).
 *
 * IMPORTANT: `unispec_warmup_prompt()` RESETS `slot_id` (clearing recurrent state, Tier-1 history,
 * and cached frontier hidden state) before ingesting `prompt_ids`. Call it ONCE per request before
 * the first `unispec_propose()` / `unispec_observe()` — NEVER inside the decode loop!
 */
void unispec_warmup_prompt(
    UniSpecHandle* h,
    int32_t slot_id,
    const int32_t* prompt_ids,
    size_t num_tokens
);

/* Idle-time workspace/repo pre-ingestion: warms Tier-1 suffix history + JSON schema keys
 * without mutating recurrent committed_state or bridge EMA stats.
 */
void unispec_ingest_context(
    UniSpecHandle* h,
    int32_t slot_id,
    const int32_t* token_ids,
    size_t num_tokens
);

/* Explicitly register comma-separated JSON/tool-call schema keys for deterministic VocabByteTrie drafting. */
void unispec_set_json_schema_keys(
    UniSpecHandle* h,
    int32_t slot_id,
    const char* keys_csv_utf8
);

/* Pre-ingest a local coding workspace directory (`--unispec-workspace <dir>`):
 * scans recently modified source files up to `max_bytes` (0 => default 128 KB), greedily encodes via
 * VocabByteTrie (zero external tokenizer needed), and seeds persistent Tier-1 + JSON schema memory
 * so Prompt #1 immediately drafts private repo identifiers. Returns number of tokens ingested.
 */
size_t unispec_ingest_workspace_dir(
    UniSpecHandle* h,
    const char* dir_path_utf8,
    size_t max_bytes
);

/* Entropy-Triggered 1-Fork Micro-Tree draft proposal (zero extra verify cost: splits K budget into
 * `[k_primary]` primary chain + 1 runner-up branch `alt_tok0` ONLY when `p(alt)/p(primary) > 0.50`).
 */
typedef struct UniSpecTreeDraft {
    int32_t primary_ids[8];
    size_t  k_primary;
    int32_t alt_tok0;
    float   alt_ratio;
    int32_t has_fork;
} UniSpecTreeDraft;

size_t unispec_propose_tree(
    UniSpecHandle* h,
    int32_t slot_id,
    size_t k_max,
    UniSpecTreeDraft* out_tree
);

/* Observe committed tokens `[accepted_1..m, bonus]` + optional opaque frontier hidden (`hidden_dim` floats)
 * + optional per-token top-16 verifier IDs/logprobs (`num_tokens * 16`).
 */
void unispec_observe(
    UniSpecHandle* h,
    int32_t slot_id,
    const int32_t* token_ids,
    size_t num_tokens,
    int32_t num_accepted,
    int32_t num_proposed,
    const float* frontier_hidden_or_null,
    const int32_t* top16_ids_or_null,
    const float* top16_logprobs_or_null
);

/* Zero-copy GPU observation: runs 1-CTA GPU top-16 reduction (~15 us) over device logits
 * `d_logits_base_or_null` (`[num_tokens, logits_stride]`) and reads device `d_hidden_or_null`.
 */
void unispec_observe_cuda(
    UniSpecHandle* h,
    int32_t slot_id,
    const int32_t* token_ids,
    size_t num_tokens,
    int32_t num_accepted,
    int32_t num_proposed,
    const float* d_hidden_or_null,
    const float* d_logits_base_or_null,
    int64_t logits_stride
);

size_t unispec_propose(
    UniSpecHandle* h,
    int32_t slot_id,
    size_t k_max,
    int32_t* out_draft_ids
);

/* Batched observe across `batch_size` concurrent slots on one shared `UniSpecHandle*`. */
void unispec_observe_batch(
    UniSpecHandle* h,
    size_t batch_size,
    const int32_t* slot_ids,
    const int32_t* const* token_ids_ptrs,
    const size_t* token_lens,
    const int32_t* num_accepted,
    const int32_t* num_proposed,
    const float* const* frontier_hidden_ptrs,
    const int32_t* const* top16_ids_ptrs,
    const float* const* top16_logprobs_ptrs
);

/* Batched propose across `batch_size` concurrent slots on one shared `UniSpecHandle*`.
 * Writes up to `k_max` draft token IDs into `out_drafts[b * k_max ..]` and actual count into `out_k_eff[b]`.
 */
void unispec_propose_batch(
    UniSpecHandle* h,
    size_t batch_size,
    const int32_t* slot_ids,
    size_t k_max,
    int32_t* out_drafts,
    size_t* out_k_eff
);

void unispec_on_finish(UniSpecHandle* h, int32_t slot_id);

void unispec_get_stats(UniSpecHandle* h, UniSpecStats* out);

void unispec_free(UniSpecHandle* h);

#ifdef __cplusplus
}
#endif

#endif /* UNISPEC_H */
