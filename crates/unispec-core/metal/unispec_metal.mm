// Single-encoder Metal compute backend for Apple Silicon (M1-M5, macOS).
// Encodes the entire propose(K) or observe(T) burst in ONE MTLComputeCommandEncoder
// with MTLBarrierScopeBuffers and unified-memory zero-copy adapter swaps.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "unispec_metal_src.h"

static constexpr int BYTE_LORA_RANK = 32;
static constexpr int BYTE_VOCAB = 258;
static constexpr int K_HORIZONS = 5;
static constexpr int OBS_MAX_T = 6;
static constexpr int BRIDGE_BOTTLENECK = 256;
static constexpr int64_t BRIDGE_EMA_WARMUP = 256;

struct PCGemvW8 { uint32_t out_dim, in_dim, w_off, s_off, x_off, b_off, out_off, flags; };
struct PCGemvF32 { uint32_t out_dim, in_dim, w_off, x_off, b_off, out_off, flags; };
struct PCRms { uint32_t n, x_off, w_off, out_off, mode, flags; };
struct PCElem { uint32_t mode, n, off_a, off_b, off_c, off_d, p0, p1; };
struct PCTrie { uint32_t mode, step_idx, hash_mask, max_probe; int32_t primary_eos_id; };

struct LayerOffs {
    uint32_t w_ih_q, s_ih, b_ih;
    uint32_t w_hh_q, s_hh, b_hh;
    uint32_t n1, n2;
    uint32_t w13_q, s13;
    uint32_t w2_q, s2;
};

struct UniSpecMetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> p_w8 = nil, p_f32 = nil, p_rms = nil, p_elem = nil, p_trie = nil;

    id<MTLBuffer> buf_w_q8 = nil, buf_w_scale = nil, buf_w_f32 = nil, buf_adapter = nil;
    id<MTLBuffer> buf_e_q8 = nil, buf_e_scale = nil;
    id<MTLBuffer> buf_trie_tok = nil, buf_trie_bits = nil, buf_edge_keys = nil, buf_edge_vals = nil;
    id<MTLBuffer> buf_act = nil, buf_state_i = nil, buf_state_f = nil;

    int d_u = 0, n_layers = 0, mlp_inter = 0, hd = 0, every_step_z = 0;
    int vocab_size = 0, hidden_dim = 0, max_walk_steps = 16;
    uint32_t hash_mask = 0, max_probe = 1;
    int primary_eos_id = -1;
    int64_t cached_ema_count = 0;

    std::vector<LayerOffs> layers;
    uint32_t off_out_norm = 0, off_z_to_gru = 0, off_sub_byte = 0;
    uint32_t off_bg_w_ih = 0, off_bg_b_ih = 0, off_bg_w_hh = 0, off_bg_b_hh = 0;
    uint32_t off_b_norm = 0, off_b_head_w = 0, off_b_head_b = 0;

    uint32_t ad_w_res_T = 0, ad_lora_a = 0, ad_lora_b = 0;
    uint32_t ad_fc1 = 0, ad_fc2 = 0, ad_ema_mu = 0, ad_ema_var = 0;
    size_t ad_total_floats = 0;

    uint32_t act_comm_state = 0, act_comm_z = 0, act_work_state = 0, act_work_z = 0;
    uint32_t act_x = 0, act_norm = 0, act_gi = 0, act_gh = 0, act_gu = 0, act_mlp = 0;
    uint32_t act_h_raw = 0, act_hn = 0, act_b_hid = 0, act_deltas = 0;
    uint32_t act_z_step = 0, act_z_eff = 0, act_z_proj = 0, act_bh = 0;
    uint32_t act_b_emb = 0, act_b_gi = 0, act_b_gh = 0, act_b_norm = 0, act_b_logits = 0, act_b_lora = 0;
    uint32_t act_z_eff_out = 0, act_obs_z_out = 0;
};

static void quantize_rows_w8(const float* src, int rows, int cols,
                             std::vector<int8_t>& dst_q, std::vector<float>& dst_s) {
    size_t qb = dst_q.size(), sb = dst_s.size();
    dst_q.resize(qb + (size_t)rows * cols);
    dst_s.resize(sb + rows);
    for (int r = 0; r < rows; ++r) {
        const float* row = src + (size_t)r * cols;
        float amax = 1e-6f;
        for (int j = 0; j < cols; ++j) amax = std::max(amax, std::fabs(row[j]));
        dst_s[sb + r] = amax / 127.0f;
        float inv_s = 127.0f / amax;
        for (int j = 0; j < cols; ++j) {
            int qi = std::max(-127, std::min(127, (int)std::lrintf(row[j] * inv_s)));
            dst_q[qb + (size_t)r * cols + j] = (int8_t)qi;
        }
    }
}

static inline void enc_barrier(id<MTLComputeCommandEncoder> enc) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline void enc_gemv_w8(UniSpecMetalCtx* c, id<MTLComputeCommandEncoder> enc, PCGemvW8 pc) {
    [enc setComputePipelineState:c->p_w8];
    [enc setBuffer:c->buf_w_q8 offset:0 atIndex:0];
    [enc setBuffer:c->buf_w_scale offset:0 atIndex:1];
    [enc setBuffer:c->buf_act offset:0 atIndex:2];
    [enc setBuffer:c->buf_w_f32 offset:0 atIndex:3];
    [enc setBuffer:c->buf_act offset:0 atIndex:4];
    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((pc.out_dim + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void enc_gemv_f32(UniSpecMetalCtx* c, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> w_buf, PCGemvF32 pc) {
    [enc setComputePipelineState:c->p_f32];
    [enc setBuffer:w_buf offset:0 atIndex:0];
    [enc setBuffer:c->buf_act offset:0 atIndex:1];
    [enc setBuffer:c->buf_w_f32 offset:0 atIndex:2];
    [enc setBuffer:c->buf_act offset:0 atIndex:3];
    [enc setBuffer:c->buf_state_i offset:0 atIndex:4];
    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((pc.out_dim + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void enc_rms(UniSpecMetalCtx* c, id<MTLComputeCommandEncoder> enc, PCRms pc) {
    [enc setComputePipelineState:c->p_rms];
    [enc setBuffer:c->buf_act offset:0 atIndex:0];
    [enc setBuffer:c->buf_w_f32 offset:0 atIndex:1];
    [enc setBuffer:c->buf_adapter offset:c->ad_ema_mu * sizeof(float) atIndex:2];
    [enc setBuffer:c->buf_adapter offset:c->ad_ema_var * sizeof(float) atIndex:3];
    [enc setBuffer:c->buf_act offset:0 atIndex:4];
    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void enc_elem(UniSpecMetalCtx* c, id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> buf_a, PCElem pc) {
    [enc setComputePipelineState:c->p_elem];
    [enc setBuffer:buf_a offset:0 atIndex:0];
    [enc setBuffer:c->buf_act offset:0 atIndex:1];
    [enc setBuffer:c->buf_act offset:0 atIndex:2];
    [enc setBuffer:c->buf_act offset:0 atIndex:3];
    [enc setBuffer:c->buf_e_q8 offset:0 atIndex:4];
    [enc setBuffer:c->buf_e_scale offset:0 atIndex:5];
    [enc setBuffer:c->buf_state_i offset:0 atIndex:6];
    [enc setBytes:&pc length:sizeof(pc) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((pc.n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void enc_trie(UniSpecMetalCtx* c, id<MTLComputeCommandEncoder> enc, PCTrie pc) {
    [enc setComputePipelineState:c->p_trie];
    [enc setBuffer:c->buf_act offset:c->act_b_logits * sizeof(float) atIndex:0];
    [enc setBuffer:c->buf_trie_tok offset:0 atIndex:1];
    [enc setBuffer:c->buf_trie_bits offset:0 atIndex:2];
    [enc setBuffer:c->buf_edge_keys offset:0 atIndex:3];
    [enc setBuffer:c->buf_edge_vals offset:0 atIndex:4];
    [enc setBuffer:c->buf_state_i offset:0 atIndex:5];
    [enc setBuffer:c->buf_state_f offset:0 atIndex:6];
    [enc setBytes:&pc length:sizeof(pc) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

static void enc_backbone_step(UniSpecMetalCtx* c, id<MTLComputeCommandEncoder> enc,
                              uint32_t state_off, uint32_t z_out_off) {
    uint32_t d = (uint32_t)c->d_u, m = (uint32_t)c->mlp_inter;
    for (int l = 0; l < c->n_layers; ++l) {
        const auto& L = c->layers[l];
        uint32_t h_off = state_off + (uint32_t)l * d;
        enc_rms(c, enc, {d, c->act_x, L.n1, c->act_norm, 0, 1});
        enc_barrier(enc);
        enc_gemv_w8(c, enc, {3 * d, d, L.w_ih_q, L.s_ih, c->act_norm, L.b_ih, c->act_gi, 1});
        enc_gemv_w8(c, enc, {3 * d, d, L.w_hh_q, L.s_hh, h_off, L.b_hh, c->act_gh, 1});
        enc_barrier(enc);
        enc_elem(c, enc, c->buf_act, {0, d, c->act_gi, c->act_gh, h_off, c->act_x, 1, 0});
        enc_barrier(enc);
        enc_rms(c, enc, {d, c->act_x, L.n2, c->act_norm, 0, 1});
        enc_barrier(enc);
        enc_gemv_w8(c, enc, {2 * m, d, L.w13_q, L.s13, c->act_norm, 0, c->act_gu, 0});
        enc_barrier(enc);
        enc_elem(c, enc, c->buf_act, {1, m, c->act_gu, c->act_mlp, 0, 0, 0, 0});
        enc_barrier(enc);
        enc_gemv_w8(c, enc, {d, m, L.w2_q, L.s2, c->act_mlp, 0, c->act_x, 2});
        enc_barrier(enc);
    }
    enc_rms(c, enc, {d, c->act_x, c->off_out_norm, z_out_off, 0, 1});
    enc_barrier(enc);
}

extern "C" {

UniSpecMetalCtx* unispec_metal_create(
    int d_u, int n_layers, int mlp_inter, int byte_head_dim, int every_step_z,
    const float* const* block_n1, const float* const* block_w_ih, const float* const* block_b_ih,
    const float* const* block_w_hh, const float* const* block_b_hh, const float* const* block_n2,
    const float* const* block_w13, const float* const* block_w2,
    const float* out_norm_w, const float* z_to_gru_w, const float* sub_byte_emb,
    const float* byte_gru_w_ih, const float* byte_gru_b_ih,
    const float* byte_gru_w_hh, const float* byte_gru_b_hh,
    const float* byte_norm_w, const float* byte_head_w, const float* byte_head_b,
    const int8_t* e_q8, const float* e_scale, int vocab_size,
    const int32_t* trie_tok, size_t num_trie_nodes, const uint64_t* trie_child_bits,
    const int64_t* edge_keys, const int32_t* edge_vals, size_t hash_cap,
    int max_probe, int primary_eos_id, int max_walk_steps, int hidden_dim
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:UNISPEC_METAL_SHADER_SRC];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            std::fprintf(stderr, "[unispec_metal] shader compile err: %s\n", [[err localizedDescription] UTF8String]);
            return nullptr;
        }
        auto* c = new UniSpecMetalCtx();
        c->dev = dev;
        c->queue = [dev newCommandQueue];
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            NSError* pe = nil;
            return [dev newComputePipelineStateWithFunction:fn error:&pe];
        };
        c->p_w8 = mk("k_gemv_w8");
        c->p_f32 = mk("k_gemv_f32");
        c->p_rms = mk("k_rmsnorm");
        c->p_elem = mk("k_elem_ops");
        c->p_trie = mk("k_trie_walk");
        c->d_u = d_u; c->n_layers = n_layers; c->mlp_inter = mlp_inter;
        c->hd = byte_head_dim; c->every_step_z = every_step_z;
        c->vocab_size = vocab_size; c->hidden_dim = hidden_dim;
        c->max_walk_steps = max_walk_steps;
        c->hash_mask = (uint32_t)(hash_cap - 1);
        c->max_probe = (uint32_t)max_probe;
        c->primary_eos_id = primary_eos_id;

        std::vector<int8_t> w_q;
        std::vector<float> w_s, w_f32;
        auto push_f32 = [&](const float* p, size_t n) -> uint32_t {
            uint32_t o = (uint32_t)w_f32.size();
            w_f32.insert(w_f32.end(), p, p + n);
            return o;
        };
        c->layers.resize(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            auto& L = c->layers[l];
            L.n1 = push_f32(block_n1[l], d_u);
            L.n2 = push_f32(block_n2[l], d_u);
            L.b_ih = push_f32(block_b_ih[l], 3 * d_u);
            L.b_hh = push_f32(block_b_hh[l], 3 * d_u);
            L.w_ih_q = (uint32_t)(w_q.size() >> 2); L.s_ih = (uint32_t)w_s.size();
            quantize_rows_w8(block_w_ih[l], 3 * d_u, d_u, w_q, w_s);
            L.w_hh_q = (uint32_t)(w_q.size() >> 2); L.s_hh = (uint32_t)w_s.size();
            quantize_rows_w8(block_w_hh[l], 3 * d_u, d_u, w_q, w_s);
            L.w13_q = (uint32_t)(w_q.size() >> 2); L.s13 = (uint32_t)w_s.size();
            quantize_rows_w8(block_w13[l], 2 * mlp_inter, d_u, w_q, w_s);
            L.w2_q = (uint32_t)(w_q.size() >> 2); L.s2 = (uint32_t)w_s.size();
            quantize_rows_w8(block_w2[l], d_u, mlp_inter, w_q, w_s);
        }
        c->off_out_norm = push_f32(out_norm_w, d_u);
        c->off_z_to_gru = push_f32(z_to_gru_w, (size_t)byte_head_dim * d_u);
        c->off_sub_byte = push_f32(sub_byte_emb, (size_t)(BYTE_VOCAB + 1) * byte_head_dim);
        c->off_bg_w_ih = push_f32(byte_gru_w_ih, (size_t)3 * byte_head_dim * byte_head_dim);
        c->off_bg_b_ih = push_f32(byte_gru_b_ih, 3 * byte_head_dim);
        c->off_bg_w_hh = push_f32(byte_gru_w_hh, (size_t)3 * byte_head_dim * byte_head_dim);
        c->off_bg_b_hh = push_f32(byte_gru_b_hh, 3 * byte_head_dim);
        c->off_b_norm = push_f32(byte_norm_w, byte_head_dim);
        c->off_b_head_w = push_f32(byte_head_w, (size_t)BYTE_VOCAB * byte_head_dim);
        c->off_b_head_b = push_f32(byte_head_b, BYTE_VOCAB);

        uint32_t a_cur = 0;
        auto alloc_ad = [&](size_t n) { uint32_t o = a_cur; a_cur += (uint32_t)n; return o; };
        c->ad_w_res_T = alloc_ad((size_t)d_u * d_u);
        c->ad_lora_a = alloc_ad((size_t)BYTE_LORA_RANK * byte_head_dim);
        c->ad_lora_b = alloc_ad((size_t)BYTE_VOCAB * BYTE_LORA_RANK);
        c->ad_fc1 = alloc_ad((size_t)BRIDGE_BOTTLENECK * std::max(hidden_dim, 1));
        c->ad_fc2 = alloc_ad((size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK);
        c->ad_ema_mu = alloc_ad((size_t)std::max(hidden_dim, 1));
        c->ad_ema_var = alloc_ad((size_t)std::max(hidden_dim, 1));
        c->ad_total_floats = a_cur;

        uint32_t ac = 0;
        auto alloc_act = [&](size_t n) { uint32_t o = ac; ac += (uint32_t)n; return o; };
        c->act_comm_state = alloc_act((size_t)n_layers * d_u);
        c->act_comm_z = alloc_act(d_u);
        c->act_work_state = alloc_act((size_t)n_layers * d_u);
        c->act_work_z = alloc_act(d_u);
        c->act_x = alloc_act(d_u); c->act_norm = alloc_act(d_u);
        c->act_gi = alloc_act(3 * d_u); c->act_gh = alloc_act(3 * d_u);
        c->act_gu = alloc_act(2 * mlp_inter); c->act_mlp = alloc_act(mlp_inter);
        c->act_h_raw = alloc_act(std::max(hidden_dim, 1));
        c->act_hn = alloc_act(std::max(hidden_dim, 1));
        c->act_b_hid = alloc_act(BRIDGE_BOTTLENECK);
        c->act_deltas = alloc_act((size_t)K_HORIZONS * d_u);
        c->act_z_step = alloc_act(d_u); c->act_z_eff = alloc_act(d_u);
        c->act_z_proj = alloc_act(byte_head_dim); c->act_bh = alloc_act(byte_head_dim);
        c->act_b_emb = alloc_act(byte_head_dim);
        c->act_b_gi = alloc_act(3 * byte_head_dim); c->act_b_gh = alloc_act(3 * byte_head_dim);
        c->act_b_norm = alloc_act(byte_head_dim); c->act_b_logits = alloc_act(BYTE_VOCAB);
        c->act_b_lora = alloc_act(BYTE_LORA_RANK);
        c->act_z_eff_out = alloc_act((size_t)K_HORIZONS * d_u);
        c->act_obs_z_out = alloc_act((size_t)OBS_MAX_T * d_u);

        MTLResourceOptions shared = MTLResourceStorageModeShared;
        c->buf_w_q8 = [dev newBufferWithBytes:w_q.data() length:w_q.size() options:shared];
        c->buf_w_scale = [dev newBufferWithBytes:w_s.data() length:w_s.size() * sizeof(float) options:shared];
        c->buf_w_f32 = [dev newBufferWithBytes:w_f32.data() length:w_f32.size() * sizeof(float) options:shared];
        c->buf_adapter = [dev newBufferWithLength:c->ad_total_floats * sizeof(float) options:shared];
        std::memset([c->buf_adapter contents], 0, c->ad_total_floats * sizeof(float));
        float* adp = reinterpret_cast<float*>([c->buf_adapter contents]);
        for (int i = 0; i < std::max(hidden_dim, 1); ++i) adp[c->ad_ema_var + i] = 1.0f;

        c->buf_e_q8 = [dev newBufferWithBytes:e_q8 length:(size_t)vocab_size * d_u options:shared];
        c->buf_e_scale = [dev newBufferWithBytes:e_scale length:(size_t)vocab_size * sizeof(float) options:shared];
        c->buf_trie_tok = [dev newBufferWithBytes:trie_tok length:num_trie_nodes * sizeof(int32_t) options:shared];
        c->buf_trie_bits = [dev newBufferWithBytes:trie_child_bits length:num_trie_nodes * 4 * sizeof(uint64_t) options:shared];
        c->buf_edge_keys = [dev newBufferWithBytes:edge_keys length:hash_cap * sizeof(int64_t) options:shared];
        c->buf_edge_vals = [dev newBufferWithBytes:edge_vals length:hash_cap * sizeof(int32_t) options:shared];
        c->buf_act = [dev newBufferWithLength:(size_t)ac * sizeof(float) options:shared];
        std::memset([c->buf_act contents], 0, (size_t)ac * sizeof(float));
        c->buf_state_i = [dev newBufferWithLength:32 * sizeof(int32_t) options:shared];
        c->buf_state_f = [dev newBufferWithLength:16 * sizeof(float) options:shared];
        return c;
    }
}

void unispec_metal_sync_adapter(
    UniSpecMetalCtx* c,
    const float* w_res, const float* byte_lora_a, const float* byte_lora_b,
    const float* bridge_fc1, const float* bridge_fc2,
    const float* bridge_ema_mu, const float* bridge_ema_var, int64_t bridge_ema_count
) {
    if (!c) return;
    float* adp = reinterpret_cast<float*>([c->buf_adapter contents]);
    for (int i = 0; i < c->d_u; ++i)
        for (int j = 0; j < c->d_u; ++j)
            adp[c->ad_w_res_T + j * c->d_u + i] = w_res[i * c->d_u + j];
    std::memcpy(adp + c->ad_lora_a, byte_lora_a, (size_t)BYTE_LORA_RANK * c->hd * sizeof(float));
    std::memcpy(adp + c->ad_lora_b, byte_lora_b, (size_t)BYTE_VOCAB * BYTE_LORA_RANK * sizeof(float));
    if (c->hidden_dim > 0) {
        std::memcpy(adp + c->ad_fc1, bridge_fc1, (size_t)BRIDGE_BOTTLENECK * c->hidden_dim * sizeof(float));
        std::memcpy(adp + c->ad_fc2, bridge_fc2, (size_t)K_HORIZONS * c->d_u * BRIDGE_BOTTLENECK * sizeof(float));
        std::memcpy(adp + c->ad_ema_mu, bridge_ema_mu, (size_t)c->hidden_dim * sizeof(float));
        std::memcpy(adp + c->ad_ema_var, bridge_ema_var, (size_t)c->hidden_dim * sizeof(float));
    }
    c->cached_ema_count = bridge_ema_count;
}

void unispec_metal_reset_state(UniSpecMetalCtx* c) {
    if (!c) return;
    float* act = reinterpret_cast<float*>([c->buf_act contents]);
    std::memset(act + c->act_comm_state, 0, (size_t)(c->n_layers + 1) * c->d_u * sizeof(float));
}

void unispec_metal_observe_tokens(UniSpecMetalCtx* c, const int32_t* token_ids, size_t num_tokens, float* out_z_steps) {
    if (!c || num_tokens == 0) return;
    @autoreleasepool {
        size_t pos = 0;
        uint32_t d = (uint32_t)c->d_u;
        while (pos < num_tokens) {
            int chunk = (int)std::min<size_t>(OBS_MAX_T, num_tokens - pos);
            int32_t* si = reinterpret_cast<int32_t*>([c->buf_state_i contents]);
            for (int i = 0; i < chunk; ++i) si[i] = token_ids[pos + i];

            id<MTLCommandBuffer> cb = [c->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int t = 0; t < chunk; ++t) {
                enc_elem(c, enc, c->buf_act, {5, d, c->act_comm_z, c->act_obs_z_out + (uint32_t)t * d, 0, 0, 0, 0});
                enc_elem(c, enc, c->buf_act, {2, d, c->act_x, 0, 0, 0, (uint32_t)t, (uint32_t)c->vocab_size});
                enc_barrier(enc);
                enc_backbone_step(c, enc, c->act_comm_state, c->act_comm_z);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (out_z_steps) {
                const float* act = reinterpret_cast<const float*>([c->buf_act contents]);
                std::memcpy(out_z_steps + pos * c->d_u, act + c->act_obs_z_out, (size_t)chunk * c->d_u * sizeof(float));
            }
            pos += (size_t)chunk;
        }
    }
}

void unispec_metal_propose(
    UniSpecMetalCtx* c, int k, const float* h_raw_or_null,
    const int32_t* t1_buf, int t1_len,
    int32_t* out_drafts, float* out_logps_or_null, float* out_z_eff_or_null
) {
    if (!c || k <= 0) return;
    if (k > K_HORIZONS) k = K_HORIZONS;
    @autoreleasepool {
        int32_t* si = reinterpret_cast<int32_t*>([c->buf_state_i contents]);
        si[6] = t1_len;
        for (int i = 0; i < K_HORIZONS; ++i) si[7 + i] = (t1_buf && i < t1_len) ? t1_buf[i] : -1;
        int has_h = (h_raw_or_null != nullptr && c->hidden_dim > 0) ? 1 : 0;
        int ema_ok = (c->cached_ema_count >= BRIDGE_EMA_WARMUP) ? 1 : 0;
        if (has_h) {
            float* act = reinterpret_cast<float*>([c->buf_act contents]);
            std::memcpy(act + c->act_h_raw, h_raw_or_null, (size_t)c->hidden_dim * sizeof(float));
        }

        uint32_t d = (uint32_t)c->d_u, hd = (uint32_t)c->hd;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (c->hidden_dim > 0 && has_h && ema_ok) {
            enc_rms(c, enc, {(uint32_t)c->hidden_dim, c->act_h_raw, 0, c->act_hn, 1, 0});
            enc_barrier(enc);
            enc_gemv_f32(c, enc, c->buf_adapter, {BRIDGE_BOTTLENECK, (uint32_t)c->hidden_dim, c->ad_fc1, c->act_hn, 0, c->act_b_hid, 4});
            enc_barrier(enc);
            enc_gemv_f32(c, enc, c->buf_adapter, {(uint32_t)(K_HORIZONS * c->d_u), BRIDGE_BOTTLENECK, c->ad_fc2, c->act_b_hid, 0, c->act_deltas, 0});
            enc_barrier(enc);
        }
        enc_elem(c, enc, c->buf_act, {5, (uint32_t)(c->n_layers * c->d_u), c->act_comm_state, c->act_work_state, 0, 0, 0, 0});
        enc_elem(c, enc, c->buf_act, {5, d, c->act_comm_z, c->act_work_z, 0, 0, 0, 0});
        enc_barrier(enc);

        for (int step = 0; step < k; ++step) {
            // Note: on Apple Silicon unified memory, set [0..1] only via copy if needed; we check has_h/ema_ok on CPU
            // and dispatch mode 3 only when active, else mode 5 copy!
            if (has_h && ema_ok) {
                si[0] = 1; si[1] = 1;
                enc_elem(c, enc, c->buf_act, {3, d, c->act_work_z, c->act_deltas, c->act_z_step, 0, (uint32_t)step, 0});
            } else {
                enc_elem(c, enc, c->buf_act, {5, d, c->act_work_z, c->act_z_step, 0, 0, 0, 0});
            }
            enc_barrier(enc);
            enc_gemv_f32(c, enc, c->buf_adapter, {d, d, c->ad_w_res_T, c->act_z_step, 0, c->act_z_eff, 16});
            enc_barrier(enc);
            enc_elem(c, enc, c->buf_act, {5, d, c->act_z_eff, c->act_z_eff_out + (uint32_t)step * d, 0, 0, 0, 0});
            enc_gemv_f32(c, enc, c->buf_w_f32, {hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_z_proj, 0});
            enc_gemv_f32(c, enc, c->buf_w_f32, {hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_bh, 8});
            enc_trie(c, enc, {0, (uint32_t)step, c->hash_mask, c->max_probe, c->primary_eos_id});
            enc_barrier(enc);

            for (int ws = 0; ws < c->max_walk_steps; ++ws) {
                enc_elem(c, enc, c->buf_w_f32, {4, hd, c->off_sub_byte, c->act_z_proj, c->act_b_emb, 0, 1, (uint32_t)c->every_step_z});
                enc_barrier(enc);
                enc_gemv_f32(c, enc, c->buf_w_f32, {3 * hd, hd, c->off_bg_w_ih, c->act_b_emb, c->off_bg_b_ih, c->act_b_gi, 1 | 32});
                enc_gemv_f32(c, enc, c->buf_w_f32, {3 * hd, hd, c->off_bg_w_hh, c->act_bh, c->off_bg_b_hh, c->act_b_gh, 1 | 32});
                enc_barrier(enc);
                enc_elem(c, enc, c->buf_act, {0, hd, c->act_b_gi, c->act_b_gh, c->act_bh, c->act_bh, 0, 0});
                enc_barrier(enc);
                enc_rms(c, enc, {hd, c->act_bh, c->off_b_norm, c->act_b_norm, 0, 1});
                enc_barrier(enc);
                enc_gemv_f32(c, enc, c->buf_w_f32, {BYTE_VOCAB, hd, c->off_b_head_w, c->act_b_norm, c->off_b_head_b, c->act_b_logits, 1 | 32});
                enc_gemv_f32(c, enc, c->buf_adapter, {BYTE_LORA_RANK, hd, c->ad_lora_a, c->act_b_norm, 0, c->act_b_lora, 32});
                enc_barrier(enc);
                enc_gemv_f32(c, enc, c->buf_adapter, {BYTE_VOCAB, BYTE_LORA_RANK, c->ad_lora_b, c->act_b_lora, 0, c->act_b_logits, 2 | 32});
                enc_barrier(enc);
                enc_trie(c, enc, {1, (uint32_t)step, c->hash_mask, c->max_probe, c->primary_eos_id});
                enc_barrier(enc);
            }
            enc_trie(c, enc, {2, (uint32_t)step, c->hash_mask, c->max_probe, c->primary_eos_id});
            enc_barrier(enc);
            if (step + 1 < k) {
                enc_elem(c, enc, c->buf_act, {2, d, c->act_x, 0, 0, 0, 4, (uint32_t)c->vocab_size});
                enc_barrier(enc);
                enc_backbone_step(c, enc, c->act_work_state, c->act_work_z);
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        for (int i = 0; i < k; ++i) out_drafts[i] = si[12 + i];
        if (out_logps_or_null) {
            const float* sf = reinterpret_cast<const float*>([c->buf_state_f contents]);
            for (int i = 0; i < k; ++i) out_logps_or_null[i] = sf[1 + i];
        }
        if (out_z_eff_or_null) {
            const float* act = reinterpret_cast<const float*>([c->buf_act contents]);
            std::memcpy(out_z_eff_or_null, act + c->act_z_eff_out, (size_t)k * c->d_u * sizeof(float));
        }
    }
}

void unispec_metal_destroy(UniSpecMetalCtx* c) {
    if (!c) return;
    delete c;
}

} // extern "C"
