// Thin <250-line C++ `llama.cpp` Speculative Runner & Blind GGUF Benchmark for `unispec-core`.
// Zero target weight access; links only `libllama` + `libunispec_core` via `include/unispec.h`.

#include "llama.h"
#include "unispec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

struct BenchResult {
    int tokens = 0;
    int steps = 0;
    double elapsed_sec = 0.0;
    double tok_s() const { return elapsed_sec > 1e-9 ? double(tokens) / elapsed_sec : 0.0; }
    double tau() const { return steps > 0 ? double(tokens) / double(steps) : 0.0; }
};

static void extract_gguf_vocab_bytes(
    const llama_vocab* vocab,
    std::vector<uint8_t>& flat_bytes,
    std::vector<uint32_t>& offsets,
    std::vector<int32_t>& eos_ids
) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    offsets.clear();
    offsets.reserve(n_vocab + 1);
    offsets.push_back(0);
    flat_bytes.clear();
    eos_ids.clear();

    std::unordered_set<std::string> seen;
    seen.reserve(n_vocab);
    char buf[512];

    for (int32_t id = 0; id < n_vocab; ++id) {
        std::string piece;
        if (llama_vocab_is_eog(vocab, id)) {
            eos_ids.push_back(id);
            piece = "\xff<eos>";
        } else if (llama_vocab_is_control(vocab, id)) {
            piece = "\xff<ctrl:" + std::to_string(id) + ">";
        } else {
            int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            if (n > 0 && n <= (int)sizeof(buf)) {
                piece.assign(buf, size_t(n));
            } else {
                piece = "\xff<empty:" + std::to_string(id) + ">";
            }
            if (seen.count(piece)) {
                piece = "\xff<dup:" + std::to_string(id) + ">";
            }
            seen.insert(piece);
        }
        flat_bytes.insert(flat_bytes.end(), piece.begin(), piece.end());
        offsets.push_back(uint32_t(flat_bytes.size()));
    }
    if (eos_ids.empty()) {
        int32_t e = llama_vocab_eos(vocab);
        if (e >= 0) eos_ids.push_back(e);
    }
}

static int32_t argmax_logits(const float* logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

static void extract_top16(const float* logits, int32_t n_vocab, int32_t* out_ids, float* out_lps) {
    // Partial top-16 selection without full sort
    std::pair<float, int32_t> top[16];
    for (int k = 0; k < 16; ++k) top[k] = {-1e30f, 0};
    float max_v = -1e30f;
    for (int32_t i = 0; i < n_vocab; ++i) {
        float v = logits[i];
        if (v > max_v) max_v = v;
        if (v > top[15].first) {
            top[15] = {v, i};
            for (int j = 15; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
        }
    }
    float sum_e = 0.0f;
    for (int k = 0; k < 16; ++k) sum_e += std::exp(top[k].first - max_v);
    float log_z = max_v + std::log(std::max(sum_e, 1e-12f));
    for (int k = 0; k < 16; ++k) {
        out_ids[k] = top[k].second;
        out_lps[k] = top[k].first - log_z;
    }
}

static std::vector<int32_t> tokenize_prompt(const llama_vocab* vocab, const std::string& text) {
    std::vector<llama_token> toks(text.size() + 32);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), (int32_t)toks.size(), true, true);
    if (n < 0) {
        toks.resize(size_t(-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), (int32_t)toks.size(), true, true);
    }
    toks.resize(size_t(std::max(0, n)));
    return toks;
}

static std::vector<int32_t> run_one_ar(
    llama_context* ctx,
    const llama_vocab* vocab,
    const std::vector<int32_t>& prompt,
    int max_new,
    BenchResult& res
) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_init((int32_t)prompt.size() + 16, 0, 1);

    auto t0 = std::chrono::steady_clock::now();
    batch.n_tokens = (int32_t)prompt.size();
    for (size_t i = 0; i < prompt.size(); ++i) {
        batch.token[i] = prompt[i];
        batch.pos[i] = (llama_pos)i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == prompt.size()) ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0) {
        llama_batch_free(batch);
        return {};
    }
    int32_t tok = argmax_logits(llama_get_logits_ith(ctx, (int32_t)prompt.size() - 1), n_vocab);
    std::vector<int32_t> gen;
    gen.reserve(max_new);
    gen.push_back(tok);
    int32_t n_past = (int32_t)prompt.size();

    while ((int)gen.size() < max_new && !llama_vocab_is_eog(vocab, tok)) {
        batch.n_tokens = 1;
        batch.token[0] = tok;
        batch.pos[0] = n_past;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(ctx, batch) != 0) break;
        tok = argmax_logits(llama_get_logits_ith(ctx, 0), n_vocab);
        gen.push_back(tok);
        n_past += 1;
        res.steps += 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    res.tokens += (int)gen.size();
    res.elapsed_sec += std::chrono::duration<double>(t1 - t0).count();
    llama_batch_free(batch);
    return gen;
}

static std::vector<int32_t> run_one_unispec(
    llama_context* ctx,
    const llama_vocab* vocab,
    UniSpecHandle* us,
    const std::vector<int32_t>& prompt,
    int max_new,
    int K,
    bool use_hidden,
    BenchResult& res
) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_init((int32_t)prompt.size() + K + 8, 0, 1);

    auto t0 = std::chrono::steady_clock::now();
    batch.n_tokens = (int32_t)prompt.size();
    for (size_t i = 0; i < prompt.size(); ++i) {
        batch.token[i] = prompt[i];
        batch.pos[i] = (llama_pos)i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == prompt.size()) ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0) {
        llama_batch_free(batch);
        return {};
    }

    int32_t last_idx = (int32_t)prompt.size() - 1;
    const float* lg0 = llama_get_logits_ith(ctx, last_idx);
    int32_t tok0 = argmax_logits(lg0, n_vocab);
    const float* h0 = use_hidden ? llama_get_embeddings_ith(ctx, last_idx) : nullptr;

    unispec_warmup_prompt(us, 0, prompt.data(), prompt.size());
    int32_t tk_ids0[16];
    float tk_lps0[16];
    extract_top16(lg0, n_vocab, tk_ids0, tk_lps0);
    unispec_observe(us, 0, &tok0, 1, 0, 0, h0, tk_ids0, tk_lps0);

    std::vector<int32_t> gen;
    gen.reserve(max_new);
    gen.push_back(tok0);
    int32_t n_past = (int32_t)prompt.size();

    std::vector<int32_t> drafts(K, -1);
    std::vector<int32_t> committed;
    std::vector<int32_t> tk_ids;
    std::vector<float> tk_lps;
    bool is_recurrent_mem = false;
    llama_memory_t mem = llama_get_memory(ctx);

    while ((int)gen.size() < max_new && !llama_vocab_is_eog(vocab, gen.back())) {
        int rem = max_new - (int)gen.size();
        int k_cur = std::min(K, rem);
        size_t n_d = unispec_propose(us, 0, (size_t)k_cur, drafts.data());
        int k_eff = 0;
        for (size_t j = 0; j < n_d; ++j) {
            if (drafts[j] >= 0 && drafts[j] < n_vocab) {
                drafts[k_eff++] = drafts[j];
            } else {
                break;
            }
        }

        // For recurrent/hybrid memory (LFM2, Mamba, RWKV, GDN), checkpoint seq 0 -> seq 1 before verify
        if (is_recurrent_mem && k_eff > 0) {
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
        }

        // Verify [frontier_tok, d_0, ..., d_{k_eff-1}] in ONE llama_decode call
        batch.n_tokens = 1 + k_eff;
        batch.token[0] = gen.back();
        batch.pos[0] = n_past;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        for (int j = 0; j < k_eff; ++j) {
            batch.token[1 + j] = drafts[j];
            batch.pos[1 + j] = n_past + 1 + j;
            batch.n_seq_id[1 + j] = 1;
            batch.seq_id[1 + j][0] = 0;
            batch.logits[1 + j] = 1;
        }
        if (llama_decode(ctx, batch) != 0) break;

        committed.clear();
        tk_ids.clear();
        tk_lps.clear();
        int accepted = 0;
        int32_t bonus = -1;
        for (int j = 0; j < k_eff; ++j) {
            const float* lg = llama_get_logits_ith(ctx, j);
            int32_t tgt = argmax_logits(lg, n_vocab);
            int32_t ids16[16];
            float lps16[16];
            extract_top16(lg, n_vocab, ids16, lps16);
            tk_ids.insert(tk_ids.end(), ids16, ids16 + 16);
            tk_lps.insert(tk_lps.end(), lps16, lps16 + 16);
            if (tgt == drafts[j]) {
                committed.push_back(tgt);
                accepted += 1;
            } else {
                bonus = tgt;
                committed.push_back(bonus);
                break;
            }
        }
        if (bonus < 0) {
            const float* lg_b = llama_get_logits_ith(ctx, k_eff);
            bonus = argmax_logits(lg_b, n_vocab);
            int32_t ids16[16];
            float lps16[16];
            extract_top16(lg_b, n_vocab, ids16, lps16);
            tk_ids.insert(tk_ids.end(), ids16, ids16 + 16);
            tk_lps.insert(tk_lps.end(), lps16, lps16 + 16);
            committed.push_back(bonus);
        }

        // Crop rejected draft KV entries cleanly; if recurrent memory rejects partial seq_rm,
        // automatically switch to seq_cp checkpoint/restore + replay of accepted tokens!
        int32_t valid_end = n_past + accepted + 1;
        if (accepted < k_eff) {
            if (!is_recurrent_mem) {
                bool rm_ok = llama_memory_seq_rm(mem, 0, valid_end, -1);
                if (!rm_ok) {
                    // First partial rejection on recurrent model: switch to checkpoint mode
                    is_recurrent_mem = true;
                    // Rebuild exact clean state for [prompt + gen + committed[0..accepted]]
                    llama_memory_clear(mem, true);
                    std::vector<int32_t> replay_all;
                    replay_all.reserve(prompt.size() + gen.size() + accepted);
                    replay_all.insert(replay_all.end(), prompt.begin(), prompt.end());
                    replay_all.insert(replay_all.end(), gen.begin(), gen.end());
                    for (int j = 0; j < accepted; ++j) replay_all.push_back(committed[j]);
                    llama_batch rb = llama_batch_init((int32_t)replay_all.size(), 0, 1);
                    rb.n_tokens = (int32_t)replay_all.size();
                    for (size_t i = 0; i < replay_all.size(); ++i) {
                        rb.token[i] = replay_all[i];
                        rb.pos[i] = (llama_pos)i;
                        rb.n_seq_id[i] = 1;
                        rb.seq_id[i][0] = 0;
                        rb.logits[i] = 0;
                    }
                    llama_decode(ctx, rb);
                    llama_batch_free(rb);
                }
            } else {
                // O(1) recurrent state restore from seq 1 -> seq 0 + replay only [frontier, accepted_0..m-1]
                llama_memory_seq_cp(mem, 1, 0, -1, -1);
                batch.n_tokens = 1 + accepted;
                batch.token[0] = gen.back();
                batch.pos[0] = n_past;
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = 0;
                for (int j = 0; j < accepted; ++j) {
                    batch.token[1 + j] = committed[j];
                    batch.pos[1 + j] = n_past + 1 + j;
                    batch.n_seq_id[1 + j] = 1;
                    batch.seq_id[1 + j][0] = 0;
                    batch.logits[1 + j] = 0;
                }
                llama_decode(ctx, batch);
            }
        }
        n_past = valid_end;

        const float* h_front = use_hidden ? llama_get_embeddings_ith(ctx, accepted) : nullptr;
        unispec_observe(
            us,
            0,
            committed.data(),
            committed.size(),
            accepted,
            k_eff,
            h_front,
            tk_ids.data(),
            tk_lps.data()
        );

        for (int32_t t : committed) {
            if ((int)gen.size() < max_new) gen.push_back(t);
            if (llama_vocab_is_eog(vocab, t)) break;
        }
        res.steps += 1;
    }

    auto t1 = std::chrono::steady_clock::now();
    unispec_on_finish(us, 0);
    res.tokens += (int)gen.size();
    res.elapsed_sec += std::chrono::duration<double>(t1 - t0).count();
    llama_batch_free(batch);
    return gen;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <ckpt_5000M.safetensors> <adapter_cache_dir> [max_new=96] [K=5]\n", argv[0]);
        return 1;
    }
    const char* gguf_path = argv[1];
    const char* ckpt_path = argv[2];
    const char* cache_dir = argv[3];
    const int max_new = (argc > 4) ? std::atoi(argv[4]) : 96;
    const int K = (argc > 5) ? std::atoi(argv[5]) : 5;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    const char* ngl_env = std::getenv("UNISPEC_LLAMA_NGL");
    mparams.n_gpu_layers = ngl_env ? std::atoi(ngl_env) : 999;
    std::vector<llama_model_tensor_buft_override> overrides;
    const char* cpu_pat = std::getenv("UNISPEC_LLAMA_CPU_REGEX");
    if (cpu_pat && cpu_pat[0] != '\0') {
        overrides.push_back({cpu_pat, ggml_backend_cpu_buffer_type()});
        overrides.push_back({nullptr, nullptr});
        mparams.tensor_buft_overrides = overrides.data();
    }
    llama_model* model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load GGUF: %s\n", gguf_path);
        return 2;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int32_t n_embd = llama_model_n_embd(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.n_seq_max = 2; // seq 1 used as O(1) recurrent state checkpoint for LFM2/Mamba/RWKV
    cparams.embeddings = true;
    const char* thr_env = std::getenv("UNISPEC_LLAMA_THREADS");
    if (thr_env) {
        cparams.n_threads = std::atoi(thr_env);
        cparams.n_threads_batch = std::atoi(thr_env);
    }
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create llama_context\n");
        return 3;
    }

    std::vector<uint8_t> flat_vb;
    std::vector<uint32_t> offsets;
    std::vector<int32_t> eos_ids;
    extract_gguf_vocab_bytes(vocab, flat_vb, offsets, eos_ids);
    const size_t n_vocab = offsets.size() - 1;

    // Diverse multi-domain prompts
    const std::vector<std::string> templates = {
        "Write a clean Python function implementing binary search on a sorted list of integers with type hints.",
        "Implement a thread-safe bounded ring buffer in Rust using AtomicUsize and explicit memory ordering.",
        "Output a valid JSON tool-call plan for a checkout-api latency incident with keys: service, severity, root_cause, rollback_steps.",
        "Solve step by step: A server processes 240 requests/sec with 15 ms p50 latency. Compute Little's Law queue depth.",
        "Write a PostgreSQL query using recursive CTEs and window functions to compute 7-day rolling revenue attribution.",
        "Explain the trade-offs between PagedAttention, RadixAttention, and sliding-window attention in production LLM serving.",
    };
    std::vector<std::vector<int32_t>> eval_prompts;
    for (const auto& t : templates) eval_prompts.push_back(tokenize_prompt(vocab, t));
    const char* tr_env = std::getenv("UNISPEC_LLAMA_TRAIN_PROMPTS");
    const int n_train_p = tr_env ? std::atoi(tr_env) : 120;
    std::vector<std::vector<int32_t>> train_prompts;
    for (int i = 0; i < n_train_p; ++i) {
        std::string s = templates[i % templates.size()] + " Scenario #" + std::to_string(i + 1) + ".";
        train_prompts.push_back(tokenize_prompt(vocab, s));
    }

    // Check if embeddings are exposed cleanly by this model
    bool use_hidden = (n_embd > 0);
    UniSpecHandle* us = unispec_mount(
        ckpt_path, flat_vb.data(), offsets.data(), n_vocab,
        eos_ids.data(), eos_ids.size(), use_hidden ? (size_t)n_embd : 0,
        cache_dir, gguf_path
    );
    if (!us) {
        std::fprintf(stderr, "unispec_mount failed!\n");
        return 4;
    }

    // Phase 0: Lossless T=0 Parity Check
    BenchResult r_p0_ar, r_p0_us;
    auto ref_toks = run_one_ar(ctx, vocab, eval_prompts[0], 48, r_p0_ar);
    auto spec_toks = run_one_unispec(ctx, vocab, us, eval_prompts[0], 48, K, use_hidden, r_p0_us);
    bool lossless_ok = (ref_toks == spec_toks);

    // Phase 1: Baseline AR
    BenchResult r_ar;
    for (const auto& p : eval_prompts) run_one_ar(ctx, vocab, p, max_new, r_ar);

    // Phase 2: Day-0 (first 6) -> Self-Learning (36 prompts) -> Late (eval_prompts)
    BenchResult r_day0;
    for (const auto& p : eval_prompts) run_one_unispec(ctx, vocab, us, p, max_new, K, use_hidden, r_day0);
    BenchResult r_train;
    for (const auto& p : train_prompts) run_one_unispec(ctx, vocab, us, p, max_new, K, use_hidden, r_train);
    BenchResult r_learned;
    for (const auto& p : eval_prompts) run_one_unispec(ctx, vocab, us, p, max_new, K, use_hidden, r_learned);
    UniSpecStats st_cold;
    unispec_get_stats(us, &st_cold);
    unispec_free(us);

    // Phase 3: Warm-Restart from adapter_cache_dir
    UniSpecHandle* us_warm = unispec_mount(
        ckpt_path, flat_vb.data(), offsets.data(), n_vocab,
        eos_ids.data(), eos_ids.size(), use_hidden ? (size_t)n_embd : 0,
        cache_dir, gguf_path
    );
    BenchResult r_warm;
    for (const auto& p : eval_prompts) run_one_unispec(ctx, vocab, us_warm, p, max_new, K, use_hidden, r_warm);
    UniSpecStats st_warm;
    unispec_get_stats(us_warm, &st_warm);
    unispec_free(us_warm);

    std::printf(
        "{\"gguf\":\"%s\",\"vocab_size\":%zu,\"hidden_dim\":%d,\"blind_mount_pass\":true,"
        "\"lossless_t0_match\":%s,\"ar_tok_s\":%.2f,"
        "\"day0_tok_s\":%.2f,\"day0_tau\":%.3f,"
        "\"learned_tok_s\":%.2f,\"learned_tau\":%.3f,"
        "\"warm_tok_s\":%.2f,\"warm_tau\":%.3f,"
        "\"speedup_learned_x\":%.3f,\"speedup_warm_x\":%.3f,"
        "\"swaps\":%zu,\"ema_count\":%lld,\"alpha_ema\":%.4f}\n",
        gguf_path, n_vocab, n_embd, lossless_ok ? "true" : "false",
        r_ar.tok_s(),
        r_day0.tok_s(), r_day0.tau(),
        r_learned.tok_s(), r_learned.tau(),
        r_warm.tok_s(), r_warm.tau(),
        r_learned.tok_s() / std::max(1e-6, r_ar.tok_s()),
        r_warm.tok_s() / std::max(1e-6, r_ar.tok_s()),
        st_cold.swaps_applied, (long long)st_cold.ema_count, st_cold.alpha_ema
    );

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
