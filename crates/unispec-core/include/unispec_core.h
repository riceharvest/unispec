#ifndef UNISPEC_CORE_H
#define UNISPEC_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles */
typedef struct UniSpecRingStore UniSpecRingStore;
typedef struct UniSpecSuffixEngine UniSpecSuffixEngine;
typedef struct UniSpecShmRing UniSpecShmRing;

/* 128-byte cache-line-aligned verification trace record (~130 B/token; zero hidden states) */
typedef struct {
    uint64_t seq_id;
    uint64_t session_hash;
    uint32_t token_id;
    uint32_t position;
    uint16_t accepted_bitmask;
    uint8_t  draft_slot;
    uint8_t  flags;
    uint8_t  reserved[4];
    uint32_t top16_ids[16];
    uint16_t top16_logprobs_f16[16];
} UniSpecVerifyRecord;

/* Suffix proposal result */
typedef struct {
    uint32_t draft_tokens[32];
    uint32_t num_tokens;
    uint32_t match_len;
    float    confidence;
    float    entropy;
    uint8_t  source; /* 0 = none, 1 = active_context, 2 = global_corpus */
    uint8_t  _pad[3];
} UniSpecSuffixProposal;

/* --- UTF-8 Ring Store --- */
UniSpecRingStore *unispec_ring_open(const char *path, uint64_t capacity_bytes);
int32_t unispec_ring_append(
    UniSpecRingStore *store,
    const uint8_t *utf8_data,
    size_t utf8_len,
    uint8_t kind,
    uint64_t session_hash
);
uint64_t unispec_ring_total_written(const UniSpecRingStore *store);
uint64_t unispec_ring_record_count(const UniSpecRingStore *store);
void unispec_ring_close(UniSpecRingStore *store);

/* --- Dual Suffix Engine --- */
UniSpecSuffixEngine *unispec_suffix_new(uint32_t max_depth, uint32_t max_draft_len);
int32_t unispec_suffix_build_global(
    UniSpecSuffixEngine *engine,
    const uint32_t *tokens,
    size_t num_tokens
);
int32_t unispec_suffix_update_active(
    UniSpecSuffixEngine *engine,
    uint64_t req_id,
    const uint32_t *tokens,
    size_t num_tokens
);
void unispec_suffix_clear_active(UniSpecSuffixEngine *engine, uint64_t req_id);
UniSpecSuffixProposal unispec_suffix_propose(
    const UniSpecSuffixEngine *engine,
    uint64_t req_id,
    const uint32_t *context_tail,
    size_t context_len,
    uint32_t max_draft_len,
    float tau_suffix
);
uint64_t unispec_suffix_global_bytes(const UniSpecSuffixEngine *engine);
void unispec_suffix_free(UniSpecSuffixEngine *engine);

/* --- POSIX SHM Verify Trace Ring --- */
UniSpecShmRing *unispec_shm_create(const char *name_or_path, uint32_t capacity_records);
UniSpecShmRing *unispec_shm_open(const char *name_or_path);
int32_t unispec_shm_push(UniSpecShmRing *ring, const UniSpecVerifyRecord *record);
int32_t unispec_shm_pop(UniSpecShmRing *ring, UniSpecVerifyRecord *out_record);
uint64_t unispec_shm_dropped(const UniSpecShmRing *ring);
void unispec_shm_close(UniSpecShmRing *ring);

#ifdef __cplusplus
}
#endif

#endif /* UNISPEC_CORE_H */
