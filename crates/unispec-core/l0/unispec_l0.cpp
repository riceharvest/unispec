// Native Intel Level-Zero (Xe2 / Arc / Battlemage) backend for `crates/unispec-core` (`--features levelzero`).
// Pre-records reusable in-order Level-Zero command lists for propose(K=1..5) and observe(T=1..6):
//   - Zero Vulkan <-> Level-Zero context switching when paired with xe-serve / Intel XPU engines.
//   - Hardware-pipelined ZE_COMMAND_LIST_FLAG_IN_ORDER dispatches (no manual Vulkan barriers).
//   - Vectorized int4 W8A32 & float4 FP32 SIMD16 subgroup GEMV kernels compiled via ocloc SPIR-V.
//   - 64-slot device-local state table + non-blocking adapter sync.

#include <level_zero/ze_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "unispec_l0_spv.h"

static constexpr int BYTE_LORA_RANK = 32;
static constexpr int BYTE_VOCAB = 258;
static constexpr int K_HORIZONS = 5;
static constexpr int OBS_MAX_T = 6;
static constexpr int BRIDGE_BOTTLENECK = 256;
static constexpr int64_t BRIDGE_EMA_WARMUP = 256;
static constexpr int MAX_L0_SLOTS = 64;

#define ZE_CHECK(call)                                                          \
    do {                                                                        \
        ze_result_t _r = (call);                                                \
        if (_r != ZE_RESULT_SUCCESS) {                                          \
            std::fprintf(stderr, "[unispec-l0] error 0x%x at %s:%d\n",          \
                         (unsigned)_r, __FILE__, __LINE__);                     \
            return nullptr;                                                     \
        }                                                                       \
    } while (0)

#define ZE_CHECK_VOID(call)                                                     \
    do {                                                                        \
        ze_result_t _r = (call);                                                \
        if (_r != ZE_RESULT_SUCCESS) {                                          \
            std::fprintf(stderr, "[unispec-l0] error 0x%x at %s:%d\n",          \
                         (unsigned)_r, __FILE__, __LINE__);                     \
            return;                                                             \
        }                                                                       \
    } while (0)

struct LayerOffs {
    uint32_t n1, n2, b_ih, b_hh;
    uint32_t w_ih_q, s_ih;
    uint32_t w_hh_q, s_hh;
    uint32_t w13_q, s13;
    uint32_t w2_q, s2;
};

struct UniSpecL0Ctx {
    ze_driver_handle_t driver = nullptr;
    ze_device_handle_t device = nullptr;
    ze_context_handle_t context = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    ze_command_list_handle_t imm_cmd = nullptr;
    ze_module_handle_t module = nullptr;

    ze_kernel_handle_t k_w8 = nullptr;
    ze_kernel_handle_t k_f32 = nullptr;
    ze_kernel_handle_t k_rms = nullptr;
    ze_kernel_handle_t k_elem = nullptr;
    ze_kernel_handle_t k_trie = nullptr;

    ze_command_list_handle_t cmd_propose[K_HORIZONS + 1]{};
    ze_command_list_handle_t cmd_observe[OBS_MAX_T + 1]{};

    // Device USM buffers
    int32_t* d_w_q8 = nullptr;
    float* d_w_scale = nullptr;
    float* d_w_f32 = nullptr;
    float* d_adapter = nullptr;
    int32_t* d_e_q8 = nullptr;
    float* d_e_scale = nullptr;
    int32_t* d_trie_tok = nullptr;
    uint32_t* d_trie_bits = nullptr;
    uint64_t* d_edge_keys = nullptr;
    int32_t* d_edge_vals = nullptr;
    float* d_act = nullptr;
    float* d_slot_states = nullptr;
    int32_t* d_state_i = nullptr;
    float* d_state_f = nullptr;

    // Pinned host USM buffers
    int32_t* h_io_in = nullptr;
    float* h_io_out = nullptr;
    float* h_stage_adapter = nullptr;

    int active_slot = 0;

    // Dynamic ModelDims
    int d_u = 0, n_layers = 0, mlp_inter = 0, hd = 0, every_step_z = 0;
    int vocab_size = 0, hidden_dim = 0, max_walk_steps = 16;
    uint32_t hash_mask = 0, max_probe = 1;
    int primary_eos_id = -1;

    std::vector<LayerOffs> layers;
    uint32_t off_out_norm = 0, off_z_to_gru = 0, off_sub_byte = 0;
    uint32_t off_bg_w_ih = 0, off_bg_b_ih = 0, off_bg_w_hh = 0, off_bg_b_hh = 0;
    uint32_t off_b_norm = 0, off_b_head_w = 0, off_b_head_b = 0;

    uint32_t ad_w_res_T = 0, ad_lora_a = 0, ad_lora_b = 0;
    uint32_t ad_fc1 = 0, ad_fc2 = 0, ad_ema_mu = 0, ad_ema_var = 0;
    uint32_t ad_total_floats = 0;

    uint32_t act_comm_state = 0, act_comm_z = 0;
    uint32_t act_work_state = 0, act_work_z = 0;
    uint32_t act_x = 0, act_norm = 0, act_gi = 0, act_gh = 0, act_gu = 0, act_mlp = 0;
    uint32_t act_h_raw = 0, act_hn = 0, act_b_hid = 0, act_deltas = 0;
    uint32_t act_z_step = 0, act_z_eff = 0, act_z_proj = 0, act_bh = 0;
    uint32_t act_b_emb = 0, act_b_gi = 0, act_b_gh = 0, act_b_norm = 0;
    uint32_t act_b_logits = 0, act_b_lora = 0;
    uint32_t act_z_eff_out = 0, act_obs_z_out = 0;
    uint32_t act_total_floats = 0;

    int64_t cached_ema_count = 0;
};

static void quantize_rows_w8_packed(
    const float* w, int rows, int cols,
    std::vector<int32_t>& q_out, std::vector<float>& s_out
) {
    int cols4 = cols / 4;
    size_t q_base = q_out.size();
    size_t s_base = s_out.size();
    q_out.resize(q_base + (size_t)rows * cols4);
    s_out.resize(s_base + (size_t)rows);
    for (int r = 0; r < rows; ++r) {
        const float* row = w + (size_t)r * cols;
        float mx = 0.0f;
        for (int c = 0; c < cols; ++c) mx = std::max(mx, std::fabs(row[c]));
        float sc = mx > 1e-8f ? (mx / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        s_out[s_base + r] = sc;
        int32_t* qrow = q_out.data() + q_base + (size_t)r * cols4;
        for (int j = 0; j < cols4; ++j) {
            auto qf = [&](float v) -> uint32_t {
                int iv = (int)std::lrintf(std::clamp(v * inv, -127.0f, 127.0f));
                return (uint32_t)(int8_t)iv & 0xFFu;
            };
            qrow[j] = (int32_t)(qf(row[4 * j]) | (qf(row[4 * j + 1]) << 8) |
                                (qf(row[4 * j + 2]) << 16) | (qf(row[4 * j + 3]) << 24));
        }
    }
}

template <typename T>
static T* alloc_dev(UniSpecL0Ctx* c, size_t count) {
    ze_device_mem_alloc_desc_t desc{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    void* ptr = nullptr;
    size_t bytes = std::max<size_t>(count * sizeof(T), 64);
    if (zeMemAllocDevice(c->context, &desc, bytes, 64, c->device, &ptr) != ZE_RESULT_SUCCESS) return nullptr;
    return reinterpret_cast<T*>(ptr);
}

template <typename T>
static T* alloc_host(UniSpecL0Ctx* c, size_t count) {
    ze_host_mem_alloc_desc_t desc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void* ptr = nullptr;
    size_t bytes = std::max<size_t>(count * sizeof(T), 64);
    if (zeMemAllocHost(c->context, &desc, bytes, 64, &ptr) != ZE_RESULT_SUCCESS) return nullptr;
    return reinterpret_cast<T*>(ptr);
}

static void upload_dev(UniSpecL0Ctx* c, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    zeCommandListAppendMemoryCopy(c->imm_cmd, dst, src, bytes, nullptr, 0, nullptr);
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
}

// Launch helpers into a command list (in-order list -> no manual barriers needed!)
static void rec_gemv_w8(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd,
    uint32_t out_dim, uint32_t in_dim, uint32_t w_off, uint32_t s_off,
    uint32_t x_off, uint32_t b_off, uint32_t out_off, uint32_t flags
) {
    zeKernelSetArgumentValue(c->k_w8, 0, sizeof(void*), &c->d_w_q8);
    zeKernelSetArgumentValue(c->k_w8, 1, sizeof(void*), &c->d_w_scale);
    zeKernelSetArgumentValue(c->k_w8, 2, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_w8, 3, sizeof(void*), &c->d_w_f32);
    zeKernelSetArgumentValue(c->k_w8, 4, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_w8, 5, sizeof(uint32_t), &out_dim);
    zeKernelSetArgumentValue(c->k_w8, 6, sizeof(uint32_t), &in_dim);
    zeKernelSetArgumentValue(c->k_w8, 7, sizeof(uint32_t), &w_off);
    zeKernelSetArgumentValue(c->k_w8, 8, sizeof(uint32_t), &s_off);
    zeKernelSetArgumentValue(c->k_w8, 9, sizeof(uint32_t), &x_off);
    zeKernelSetArgumentValue(c->k_w8, 10, sizeof(uint32_t), &b_off);
    zeKernelSetArgumentValue(c->k_w8, 11, sizeof(uint32_t), &out_off);
    zeKernelSetArgumentValue(c->k_w8, 12, sizeof(uint32_t), &flags);
    zeKernelSetGroupSize(c->k_w8, 128, 1, 1);
    // SIMD16 -> 8 subgroups per 128-thread WG
    ze_group_count_t gc{(out_dim + 7u) / 8u, 1, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_w8, &gc, nullptr, 0, nullptr);
}

static void rec_gemv_f32(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd,
    float* w_buf, uint32_t out_dim, uint32_t in_dim, uint32_t w_off,
    uint32_t x_off, uint32_t b_off, uint32_t out_off, uint32_t flags
) {
    zeKernelSetArgumentValue(c->k_f32, 0, sizeof(void*), &w_buf);
    zeKernelSetArgumentValue(c->k_f32, 1, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_f32, 2, sizeof(void*), &c->d_w_f32);
    zeKernelSetArgumentValue(c->k_f32, 3, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_f32, 4, sizeof(void*), &c->d_state_i);
    zeKernelSetArgumentValue(c->k_f32, 5, sizeof(uint32_t), &out_dim);
    zeKernelSetArgumentValue(c->k_f32, 6, sizeof(uint32_t), &in_dim);
    zeKernelSetArgumentValue(c->k_f32, 7, sizeof(uint32_t), &w_off);
    zeKernelSetArgumentValue(c->k_f32, 8, sizeof(uint32_t), &x_off);
    zeKernelSetArgumentValue(c->k_f32, 9, sizeof(uint32_t), &b_off);
    zeKernelSetArgumentValue(c->k_f32, 10, sizeof(uint32_t), &out_off);
    zeKernelSetArgumentValue(c->k_f32, 11, sizeof(uint32_t), &flags);
    zeKernelSetGroupSize(c->k_f32, 128, 1, 1);
    ze_group_count_t gc{(out_dim + 7u) / 8u, 1, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_f32, &gc, nullptr, 0, nullptr);
}

static void rec_rms(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd,
    uint32_t n, uint32_t x_off, uint32_t w_off, uint32_t out_off, uint32_t mode, uint32_t flags
) {
    float* mu_ptr = c->d_adapter + c->ad_ema_mu;
    float* var_ptr = c->d_adapter + c->ad_ema_var;
    zeKernelSetArgumentValue(c->k_rms, 0, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_rms, 1, sizeof(void*), &c->d_w_f32);
    zeKernelSetArgumentValue(c->k_rms, 2, sizeof(void*), &mu_ptr);
    zeKernelSetArgumentValue(c->k_rms, 3, sizeof(void*), &var_ptr);
    zeKernelSetArgumentValue(c->k_rms, 4, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_rms, 5, sizeof(uint32_t), &n);
    zeKernelSetArgumentValue(c->k_rms, 6, sizeof(uint32_t), &x_off);
    zeKernelSetArgumentValue(c->k_rms, 7, sizeof(uint32_t), &w_off);
    zeKernelSetArgumentValue(c->k_rms, 8, sizeof(uint32_t), &out_off);
    zeKernelSetArgumentValue(c->k_rms, 9, sizeof(uint32_t), &mode);
    zeKernelSetArgumentValue(c->k_rms, 10, sizeof(uint32_t), &flags);
    zeKernelSetGroupSize(c->k_rms, 256, 1, 1);
    ze_group_count_t gc{1, 1, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_rms, &gc, nullptr, 0, nullptr);
}

static void rec_elem(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd,
    float* buf_a, uint32_t mode, uint32_t n,
    uint32_t off_a, uint32_t off_b, uint32_t off_c, uint32_t off_d, uint32_t p0, uint32_t p1
) {
    zeKernelSetArgumentValue(c->k_elem, 0, sizeof(void*), &buf_a);
    zeKernelSetArgumentValue(c->k_elem, 1, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_elem, 2, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_elem, 3, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_elem, 4, sizeof(void*), &c->d_e_q8);
    zeKernelSetArgumentValue(c->k_elem, 5, sizeof(void*), &c->d_e_scale);
    zeKernelSetArgumentValue(c->k_elem, 6, sizeof(void*), &c->d_state_i);
    zeKernelSetArgumentValue(c->k_elem, 7, sizeof(uint32_t), &mode);
    zeKernelSetArgumentValue(c->k_elem, 8, sizeof(uint32_t), &n);
    zeKernelSetArgumentValue(c->k_elem, 9, sizeof(uint32_t), &off_a);
    zeKernelSetArgumentValue(c->k_elem, 10, sizeof(uint32_t), &off_b);
    zeKernelSetArgumentValue(c->k_elem, 11, sizeof(uint32_t), &off_c);
    zeKernelSetArgumentValue(c->k_elem, 12, sizeof(uint32_t), &off_d);
    zeKernelSetArgumentValue(c->k_elem, 13, sizeof(uint32_t), &p0);
    zeKernelSetArgumentValue(c->k_elem, 14, sizeof(uint32_t), &p1);
    zeKernelSetGroupSize(c->k_elem, 256, 1, 1);
    ze_group_count_t gc{(n + 255u) / 256u, 1, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_elem, &gc, nullptr, 0, nullptr);
}

static void rec_trie(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd,
    uint32_t mode, uint32_t step_idx
) {
    float* logits_ptr = c->d_act + c->act_b_logits;
    zeKernelSetArgumentValue(c->k_trie, 0, sizeof(void*), &logits_ptr);
    zeKernelSetArgumentValue(c->k_trie, 1, sizeof(void*), &c->d_trie_tok);
    zeKernelSetArgumentValue(c->k_trie, 2, sizeof(void*), &c->d_trie_bits);
    zeKernelSetArgumentValue(c->k_trie, 3, sizeof(void*), &c->d_edge_keys);
    zeKernelSetArgumentValue(c->k_trie, 4, sizeof(void*), &c->d_edge_vals);
    zeKernelSetArgumentValue(c->k_trie, 5, sizeof(void*), &c->d_state_i);
    zeKernelSetArgumentValue(c->k_trie, 6, sizeof(void*), &c->d_state_f);
    zeKernelSetArgumentValue(c->k_trie, 7, sizeof(uint32_t), &mode);
    zeKernelSetArgumentValue(c->k_trie, 8, sizeof(uint32_t), &step_idx);
    zeKernelSetArgumentValue(c->k_trie, 9, sizeof(uint32_t), &c->hash_mask);
    zeKernelSetArgumentValue(c->k_trie, 10, sizeof(uint32_t), &c->max_probe);
    zeKernelSetArgumentValue(c->k_trie, 11, sizeof(int32_t), &c->primary_eos_id);
    zeKernelSetGroupSize(c->k_trie, 1, 1, 1);
    ze_group_count_t gc{1, 1, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_trie, &gc, nullptr, 0, nullptr);
}

static void rec_backbone_step(UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t state_off, uint32_t z_out_off) {
    uint32_t d = (uint32_t)c->d_u;
    uint32_t m = (uint32_t)c->mlp_inter;
    for (int l = 0; l < c->n_layers; ++l) {
        const auto& L = c->layers[l];
        uint32_t h_off = state_off + (uint32_t)l * d;
        rec_rms(c, cmd, d, c->act_x, L.n1, c->act_norm, 0, 1);
        rec_gemv_w8(c, cmd, 3 * d, d, L.w_ih_q, L.s_ih, c->act_norm, L.b_ih, c->act_gi, 1);
        rec_gemv_w8(c, cmd, 3 * d, d, L.w_hh_q, L.s_hh, h_off, L.b_hh, c->act_gh, 1);
        rec_elem(c, cmd, c->d_act, 0, d, c->act_gi, c->act_gh, h_off, c->act_x, 1, 0);
        rec_rms(c, cmd, d, c->act_x, L.n2, c->act_norm, 0, 1);
        rec_gemv_w8(c, cmd, 2 * m, d, L.w13_q, L.s13, c->act_norm, 0, c->act_gu, 0);
        rec_elem(c, cmd, c->d_act, 1, m, c->act_gu, c->act_mlp, 0, 0, 0, 0);
        rec_gemv_w8(c, cmd, d, m, L.w2_q, L.s2, c->act_mlp, 0, c->act_x, 2);
    }
    rec_rms(c, cmd, d, c->act_x, c->off_out_norm, z_out_off, 0, 1);
}

static void record_propose_cmd(UniSpecL0Ctx* c, int K) {
    ze_command_list_handle_t cmd = c->cmd_propose[K];
    // Copy control block: h_io_in[0..6] -> d_state_i[6..12] (t1_len + t1_buf[0..4]),
    // and h_io_in[6..8] -> d_state_i[17..19] ([has_h, ema_ge_256], never clobbered by trie_walk!)
    zeCommandListAppendMemoryCopy(cmd, c->d_state_i + 6, c->h_io_in, 6 * sizeof(int32_t), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(cmd, c->d_state_i + 17, c->h_io_in + 6, 2 * sizeof(int32_t), nullptr, 0, nullptr);
    if (c->hidden_dim > 0) {
        zeCommandListAppendMemoryCopy(cmd, c->d_act + c->act_h_raw, c->h_io_in + 32,
                                      (size_t)c->hidden_dim * sizeof(float), nullptr, 0, nullptr);
    }

    uint32_t d = (uint32_t)c->d_u;
    uint32_t hd = (uint32_t)c->hd;

    if (c->hidden_dim > 0) {
        rec_rms(c, cmd, (uint32_t)c->hidden_dim, c->act_h_raw, 0, c->act_hn, 1, 0);
        rec_gemv_f32(c, cmd, c->d_adapter, BRIDGE_BOTTLENECK, (uint32_t)c->hidden_dim, c->ad_fc1, c->act_hn, 0, c->act_b_hid, 4);
        rec_gemv_f32(c, cmd, c->d_adapter, (uint32_t)(K_HORIZONS * c->d_u), BRIDGE_BOTTLENECK, c->ad_fc2, c->act_b_hid, 0, c->act_deltas, 0);
    }

    rec_elem(c, cmd, c->d_act, 5, (uint32_t)(c->n_layers * c->d_u), c->act_comm_state, c->act_work_state, 0, 0, 0, 0);
    rec_elem(c, cmd, c->d_act, 5, d, c->act_comm_z, c->act_work_z, 0, 0, 0, 0);

    int walk_steps = std::min(c->max_walk_steps, 12);
    if (const char* env_w = std::getenv("UNISPEC_L0_MAX_WALK")) {
        int v = std::atoi(env_w);
        if (v >= 4 && v <= c->max_walk_steps) walk_steps = v;
    }

    for (int step = 0; step < K; ++step) {
        rec_elem(c, cmd, c->d_act, 3, d, c->act_work_z, c->act_deltas, c->act_z_step, 0, (uint32_t)step, 0);
        rec_gemv_f32(c, cmd, c->d_adapter, d, d, c->ad_w_res_T, c->act_z_step, 0, c->act_z_eff, 16);
        rec_elem(c, cmd, c->d_act, 5, d, c->act_z_eff, c->act_z_eff_out + (uint32_t)step * d, 0, 0, 0, 0);

        rec_gemv_f32(c, cmd, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_z_proj, 0);
        rec_gemv_f32(c, cmd, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_bh, 8);
        rec_trie(c, cmd, 0, (uint32_t)step);

        for (int ws = 0; ws < walk_steps; ++ws) {
            rec_elem(c, cmd, c->d_w_f32, 4, hd, c->off_sub_byte, c->act_z_proj, c->act_b_emb, 0, 1, (uint32_t)c->every_step_z);
            rec_gemv_f32(c, cmd, c->d_w_f32, 3 * hd, hd, c->off_bg_w_ih, c->act_b_emb, c->off_bg_b_ih, c->act_b_gi, 1 | 32);
            rec_gemv_f32(c, cmd, c->d_w_f32, 3 * hd, hd, c->off_bg_w_hh, c->act_bh, c->off_bg_b_hh, c->act_b_gh, 1 | 32);
            rec_elem(c, cmd, c->d_act, 0, hd, c->act_b_gi, c->act_b_gh, c->act_bh, c->act_bh, 0, 0);
            rec_rms(c, cmd, hd, c->act_bh, c->off_b_norm, c->act_b_norm, 0, 1);
            rec_gemv_f32(c, cmd, c->d_w_f32, BYTE_VOCAB, hd, c->off_b_head_w, c->act_b_norm, c->off_b_head_b, c->act_b_logits, 1 | 32);
            rec_gemv_f32(c, cmd, c->d_adapter, BYTE_LORA_RANK, hd, c->ad_lora_a, c->act_b_norm, 0, c->act_b_lora, 32);
            rec_gemv_f32(c, cmd, c->d_adapter, BYTE_VOCAB, BYTE_LORA_RANK, c->ad_lora_b, c->act_b_lora, 0, c->act_b_logits, 2 | 32);
            rec_trie(c, cmd, 1, (uint32_t)step);
        }

        rec_trie(c, cmd, 2, (uint32_t)step);

        if (step + 1 < K) {
            rec_elem(c, cmd, c->d_act, 2, d, c->act_x, 0, 0, 0, 4, (uint32_t)c->vocab_size);
            rec_backbone_step(c, cmd, c->act_work_state, c->act_work_z);
        }
    }

    // Copy outputs back to pinned host h_io_out: [0..5]=drafts(i32), [5..10]=logps(f32), [16..]=z_effs(f32)
    zeCommandListAppendMemoryCopy(cmd, c->h_io_out, c->d_state_i + 12, (size_t)K * sizeof(int32_t), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(cmd, c->h_io_out + 5, c->d_state_f + 1, (size_t)K * sizeof(float), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(cmd, c->h_io_out + 16, c->d_act + c->act_z_eff_out, (size_t)K * d * sizeof(float), nullptr, 0, nullptr);
    zeCommandListClose(cmd);
}

static void record_observe_cmd(UniSpecL0Ctx* c, int T) {
    ze_command_list_handle_t cmd = c->cmd_observe[T];
    zeCommandListAppendMemoryCopy(cmd, c->d_state_i, c->h_io_in, (size_t)T * sizeof(int32_t), nullptr, 0, nullptr);
    uint32_t d = (uint32_t)c->d_u;
    for (int t = 0; t < T; ++t) {
        rec_elem(c, cmd, c->d_act, 5, d, c->act_comm_z, c->act_obs_z_out + (uint32_t)t * d, 0, 0, 0, 0);
        rec_elem(c, cmd, c->d_act, 2, d, c->act_x, 0, 0, 0, (uint32_t)t, (uint32_t)c->vocab_size);
        rec_backbone_step(c, cmd, c->act_comm_state, c->act_comm_z);
    }
    zeCommandListAppendMemoryCopy(cmd, c->h_io_out, c->d_act + c->act_obs_z_out, (size_t)T * d * sizeof(float), nullptr, 0, nullptr);
    zeCommandListClose(cmd);
}

extern "C" {

UniSpecL0Ctx* unispec_l0_create(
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
    if (zeInit(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) return nullptr;

    uint32_t ndrv = 0;
    if (zeDriverGet(&ndrv, nullptr) != ZE_RESULT_SUCCESS || ndrv == 0) return nullptr;
    std::vector<ze_driver_handle_t> drvs(ndrv);
    zeDriverGet(&ndrv, drvs.data());

    ze_driver_handle_t picked_drv = nullptr;
    ze_device_handle_t picked_dev = nullptr;
    int target_idx = 0;
    if (const char* env_d = std::getenv("UNISPEC_L0_DEVICE")) target_idx = std::atoi(env_d);
    int seen = 0;
    for (auto drv : drvs) {
        uint32_t ndev = 0;
        zeDeviceGet(drv, &ndev, nullptr);
        if (ndev == 0) continue;
        std::vector<ze_device_handle_t> devs(ndev);
        zeDeviceGet(drv, &ndev, devs.data());
        for (auto dev : devs) {
            ze_device_properties_t props{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
            zeDeviceGetProperties(dev, &props);
            if (props.type == ZE_DEVICE_TYPE_GPU) {
                if (!picked_dev || seen == target_idx) {
                    picked_drv = drv;
                    picked_dev = dev;
                }
                ++seen;
            }
        }
    }
    if (!picked_dev) return nullptr;

    auto* c = new UniSpecL0Ctx();
    c->driver = picked_drv;
    c->device = picked_dev;
    c->d_u = d_u;
    c->n_layers = n_layers;
    c->mlp_inter = mlp_inter;
    c->hd = byte_head_dim;
    c->every_step_z = every_step_z;
    c->vocab_size = vocab_size;
    c->hidden_dim = hidden_dim;
    c->max_walk_steps = max_walk_steps;
    c->hash_mask = (uint32_t)(hash_cap - 1);
    c->max_probe = (uint32_t)max_probe;
    c->primary_eos_id = primary_eos_id;

    ze_context_desc_t cdesc{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE_CHECK(zeContextCreate(c->driver, &cdesc, &c->context));

    // Find compute queue group ordinal
    uint32_t nqg = 0;
    zeDeviceGetCommandQueueGroupProperties(c->device, &nqg, nullptr);
    std::vector<ze_command_queue_group_properties_t> qgs(nqg);
    for (auto& q : qgs) q.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    zeDeviceGetCommandQueueGroupProperties(c->device, &nqg, qgs.data());
    uint32_t comp_ord = 0;
    for (uint32_t i = 0; i < nqg; ++i) {
        if (qgs[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { comp_ord = i; break; }
    }

    ze_command_queue_desc_t qdesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    qdesc.ordinal = comp_ord;
    qdesc.index = 0;
    qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ZE_CHECK(zeCommandQueueCreate(c->context, c->device, &qdesc, &c->queue));

    ze_command_queue_desc_t imm_qdesc = qdesc;
    imm_qdesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ZE_CHECK(zeCommandListCreateImmediate(c->context, c->device, &imm_qdesc, &c->imm_cmd));

    // Load SPIR-V module
    ze_module_desc_t mdesc{ZE_STRUCTURE_TYPE_MODULE_DESC};
    mdesc.format = ZE_MODULE_FORMAT_IL_SPIRV;
    mdesc.inputSize = sizeof(SPV_UNISPEC_L0);
    mdesc.pInputModule = reinterpret_cast<const uint8_t*>(SPV_UNISPEC_L0);
    mdesc.pBuildFlags = "-cl-mad-enable -cl-fast-relaxed-math";
    ze_module_build_log_handle_t blog = nullptr;
    ze_result_t mr = zeModuleCreate(c->context, c->device, &mdesc, &c->module, &blog);
    if (mr != ZE_RESULT_SUCCESS) {
        if (blog) {
            size_t lsz = 0;
            zeModuleBuildLogGetString(blog, &lsz, nullptr);
            std::vector<char> lbuf(lsz + 1, 0);
            zeModuleBuildLogGetString(blog, &lsz, lbuf.data());
            std::fprintf(stderr, "[unispec-l0] module build failed (0x%x): %s\n", (unsigned)mr, lbuf.data());
            zeModuleBuildLogDestroy(blog);
        }
        delete c;
        return nullptr;
    }
    if (blog) zeModuleBuildLogDestroy(blog);

    auto make_k = [&](const char* name, ze_kernel_handle_t& out) -> bool {
        ze_kernel_desc_t kdesc{ZE_STRUCTURE_TYPE_KERNEL_DESC};
        kdesc.pKernelName = name;
        return zeKernelCreate(c->module, &kdesc, &out) == ZE_RESULT_SUCCESS;
    };
    if (!make_k("gemv_w8", c->k_w8) || !make_k("gemv_f32", c->k_f32) ||
        !make_k("rmsnorm", c->k_rms) || !make_k("elem_ops", c->k_elem) || !make_k("trie_walk", c->k_trie)) {
        delete c;
        return nullptr;
    }

    // Pack W8 backbone + FP32 static weights (4-float aligned for float4 loads)
    std::vector<int32_t> w_q4;
    std::vector<float> w_s, w_f32;
    auto push_f32 = [&](const float* p, size_t n) -> uint32_t {
        uint32_t off = (uint32_t)w_f32.size();
        w_f32.insert(w_f32.end(), p, p + n);
        while (w_f32.size() & 3u) w_f32.push_back(0.0f);
        return off;
    };
    c->layers.resize(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        auto& L = c->layers[l];
        L.n1 = push_f32(block_n1[l], d_u);
        L.n2 = push_f32(block_n2[l], d_u);
        L.b_ih = push_f32(block_b_ih[l], 3 * d_u);
        L.b_hh = push_f32(block_b_hh[l], 3 * d_u);
        L.w_ih_q = (uint32_t)w_q4.size(); L.s_ih = (uint32_t)w_s.size();
        quantize_rows_w8_packed(block_w_ih[l], 3 * d_u, d_u, w_q4, w_s);
        L.w_hh_q = (uint32_t)w_q4.size(); L.s_hh = (uint32_t)w_s.size();
        quantize_rows_w8_packed(block_w_hh[l], 3 * d_u, d_u, w_q4, w_s);
        L.w13_q = (uint32_t)w_q4.size(); L.s13 = (uint32_t)w_s.size();
        quantize_rows_w8_packed(block_w13[l], 2 * mlp_inter, d_u, w_q4, w_s);
        L.w2_q = (uint32_t)w_q4.size(); L.s2 = (uint32_t)w_s.size();
        quantize_rows_w8_packed(block_w2[l], d_u, mlp_inter, w_q4, w_s);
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

    // Adapter layout (4-float aligned)
    uint32_t a_cur = 0;
    auto alloc_ad = [&](size_t n) { uint32_t o = a_cur; a_cur += (uint32_t)((n + 3) & ~size_t(3)); return o; };
    c->ad_w_res_T = alloc_ad((size_t)d_u * d_u);
    c->ad_lora_a = alloc_ad((size_t)BYTE_LORA_RANK * byte_head_dim);
    c->ad_lora_b = alloc_ad((size_t)BYTE_VOCAB * BYTE_LORA_RANK);
    c->ad_fc1 = alloc_ad((size_t)BRIDGE_BOTTLENECK * std::max(hidden_dim, 1));
    c->ad_fc2 = alloc_ad((size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK);
    c->ad_ema_mu = alloc_ad((size_t)std::max(hidden_dim, 1));
    c->ad_ema_var = alloc_ad((size_t)std::max(hidden_dim, 1));
    c->ad_total_floats = a_cur;

    // Activation layout (4-float aligned)
    uint32_t ac = 0;
    auto alloc_act = [&](size_t n) { uint32_t o = ac; ac += (uint32_t)((n + 3) & ~size_t(3)); return o; };
    c->act_comm_state = alloc_act((size_t)n_layers * d_u);
    c->act_comm_z = alloc_act(d_u);
    c->act_work_state = alloc_act((size_t)n_layers * d_u);
    c->act_work_z = alloc_act(d_u);
    c->act_x = alloc_act(d_u);
    c->act_norm = alloc_act(d_u);
    c->act_gi = alloc_act(3 * d_u);
    c->act_gh = alloc_act(3 * d_u);
    c->act_gu = alloc_act(2 * mlp_inter);
    c->act_mlp = alloc_act(mlp_inter);
    c->act_h_raw = alloc_act(std::max(hidden_dim, 1));
    c->act_hn = alloc_act(std::max(hidden_dim, 1));
    c->act_b_hid = alloc_act(BRIDGE_BOTTLENECK);
    c->act_deltas = alloc_act((size_t)K_HORIZONS * d_u);
    c->act_z_step = alloc_act(d_u);
    c->act_z_eff = alloc_act(d_u);
    c->act_z_proj = alloc_act(byte_head_dim);
    c->act_bh = alloc_act(byte_head_dim);
    c->act_b_emb = alloc_act(byte_head_dim);
    c->act_b_gi = alloc_act(3 * byte_head_dim);
    c->act_b_gh = alloc_act(3 * byte_head_dim);
    c->act_b_norm = alloc_act(byte_head_dim);
    c->act_b_logits = alloc_act(BYTE_VOCAB);
    c->act_b_lora = alloc_act(BYTE_LORA_RANK);
    c->act_z_eff_out = alloc_act((size_t)K_HORIZONS * d_u);
    c->act_obs_z_out = alloc_act((size_t)OBS_MAX_T * d_u);
    c->act_total_floats = ac;

    // Allocate device USM buffers
    c->d_w_q8 = alloc_dev<int32_t>(c, w_q4.size());
    c->d_w_scale = alloc_dev<float>(c, w_s.size());
    c->d_w_f32 = alloc_dev<float>(c, w_f32.size());
    c->d_adapter = alloc_dev<float>(c, c->ad_total_floats);
    c->d_e_q8 = alloc_dev<int32_t>(c, (size_t)vocab_size * (d_u / 4));
    c->d_e_scale = alloc_dev<float>(c, vocab_size);
    c->d_trie_tok = alloc_dev<int32_t>(c, num_trie_nodes);
    c->d_trie_bits = alloc_dev<uint32_t>(c, num_trie_nodes * 8);
    c->d_edge_keys = alloc_dev<uint64_t>(c, hash_cap);
    c->d_edge_vals = alloc_dev<int32_t>(c, hash_cap);
    c->d_act = alloc_dev<float>(c, c->act_total_floats);
    c->d_slot_states = alloc_dev<float>(c, (size_t)MAX_L0_SLOTS * (size_t)(n_layers + 1) * d_u);
    c->d_state_i = alloc_dev<int32_t>(c, 32);
    c->d_state_f = alloc_dev<float>(c, 16);

    c->h_io_in = alloc_host<int32_t>(c, 64 + std::max(hidden_dim, 1));
    c->h_io_out = alloc_host<float>(c, 64 + std::max(K_HORIZONS, OBS_MAX_T) * d_u);
    c->h_stage_adapter = alloc_host<float>(c, c->ad_total_floats);

    upload_dev(c, c->d_w_q8, w_q4.data(), w_q4.size() * sizeof(int32_t));
    upload_dev(c, c->d_w_scale, w_s.data(), w_s.size() * sizeof(float));
    upload_dev(c, c->d_w_f32, w_f32.data(), w_f32.size() * sizeof(float));
    upload_dev(c, c->d_e_q8, e_q8, (size_t)vocab_size * d_u * sizeof(int8_t));
    upload_dev(c, c->d_e_scale, e_scale, (size_t)vocab_size * sizeof(float));
    upload_dev(c, c->d_trie_tok, trie_tok, num_trie_nodes * sizeof(int32_t));
    upload_dev(c, c->d_trie_bits, trie_child_bits, num_trie_nodes * 4 * sizeof(uint64_t));
    upload_dev(c, c->d_edge_keys, edge_keys, hash_cap * sizeof(uint64_t));
    upload_dev(c, c->d_edge_vals, edge_vals, hash_cap * sizeof(int32_t));

    std::vector<float> zeros_ad(c->ad_total_floats, 0.0f);
    for (int i = 0; i < std::max(hidden_dim, 1); ++i) zeros_ad[c->ad_ema_var + i] = 1.0f;
    upload_dev(c, c->d_adapter, zeros_ad.data(), zeros_ad.size() * sizeof(float));
    std::vector<float> zeros_act(c->act_total_floats, 0.0f);
    upload_dev(c, c->d_act, zeros_act.data(), zeros_act.size() * sizeof(float));
    uint32_t zero_pat = 0;
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_slot_states, &zero_pat, sizeof(zero_pat),
                                  (size_t)MAX_L0_SLOTS * (size_t)(n_layers + 1) * d_u * sizeof(float), nullptr, 0, nullptr);
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);

    // Pre-record reusable in-order command lists for propose(K=1..5) and observe(T=1..6)
    ze_command_list_desc_t cldesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cldesc.commandQueueGroupOrdinal = comp_ord;
    cldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    for (int k = 1; k <= K_HORIZONS; ++k) {
        ZE_CHECK(zeCommandListCreate(c->context, c->device, &cldesc, &c->cmd_propose[k]));
        record_propose_cmd(c, k);
    }
    for (int t = 1; t <= OBS_MAX_T; ++t) {
        ZE_CHECK(zeCommandListCreate(c->context, c->device, &cldesc, &c->cmd_observe[t]));
        record_observe_cmd(c, t);
    }

    return c;
}

void unispec_l0_sync_adapter(
    UniSpecL0Ctx* c,
    const float* w_res, const float* byte_lora_a, const float* byte_lora_b,
    const float* bridge_fc1, const float* bridge_fc2,
    const float* bridge_ema_mu, const float* bridge_ema_var, int64_t bridge_ema_count
) {
    if (!c) return;
    c->cached_ema_count = bridge_ema_count;
    float* dst = c->h_stage_adapter;
    int d = c->d_u;
    for (int col = 0; col < d; ++col) {
        for (int row = 0; row < d; ++row) {
            dst[c->ad_w_res_T + (size_t)col * d + row] = w_res[(size_t)row * d + col];
        }
    }
    std::memcpy(dst + c->ad_lora_a, byte_lora_a, (size_t)BYTE_LORA_RANK * c->hd * sizeof(float));
    std::memcpy(dst + c->ad_lora_b, byte_lora_b, (size_t)BYTE_VOCAB * BYTE_LORA_RANK * sizeof(float));
    if (c->hidden_dim > 0) {
        std::memcpy(dst + c->ad_fc1, bridge_fc1, (size_t)BRIDGE_BOTTLENECK * c->hidden_dim * sizeof(float));
        std::memcpy(dst + c->ad_fc2, bridge_fc2, (size_t)K_HORIZONS * d * BRIDGE_BOTTLENECK * sizeof(float));
        std::memcpy(dst + c->ad_ema_mu, bridge_ema_mu, (size_t)c->hidden_dim * sizeof(float));
        std::memcpy(dst + c->ad_ema_var, bridge_ema_var, (size_t)c->hidden_dim * sizeof(float));
    }
    upload_dev(c, c->d_adapter, c->h_stage_adapter, (size_t)c->ad_total_floats * sizeof(float));
}

void unispec_l0_select_slot(UniSpecL0Ctx* c, int slot_id) {
    if (!c || slot_id < 0 || slot_id >= MAX_L0_SLOTS || slot_id == c->active_slot) return;
    size_t slot_floats = (size_t)(c->n_layers + 1) * c->d_u;
    size_t slot_bytes = slot_floats * sizeof(float);
    zeCommandListAppendMemoryCopy(c->imm_cmd, c->d_slot_states + (size_t)c->active_slot * slot_floats,
                                  c->d_act + c->act_comm_state, slot_bytes, nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(c->imm_cmd, c->d_act + c->act_comm_state,
                                  c->d_slot_states + (size_t)slot_id * slot_floats, slot_bytes, nullptr, 0, nullptr);
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
    c->active_slot = slot_id;
}

void unispec_l0_reset_slot(UniSpecL0Ctx* c, int slot_id) {
    if (!c || slot_id < 0 || slot_id >= MAX_L0_SLOTS) return;
    size_t slot_floats = (size_t)(c->n_layers + 1) * c->d_u;
    size_t slot_bytes = slot_floats * sizeof(float);
    uint32_t zero_pat = 0;
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_slot_states + (size_t)slot_id * slot_floats,
                                  &zero_pat, sizeof(zero_pat), slot_bytes, nullptr, 0, nullptr);
    if (slot_id == c->active_slot) {
        zeCommandListAppendMemoryFill(c->imm_cmd, c->d_act + c->act_comm_state,
                                      &zero_pat, sizeof(zero_pat), slot_bytes, nullptr, 0, nullptr);
    }
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
}

void unispec_l0_reset_state(UniSpecL0Ctx* c) {
    if (!c) return;
    unispec_l0_reset_slot(c, c->active_slot);
}

void unispec_l0_observe_tokens(UniSpecL0Ctx* c, const int32_t* token_ids, size_t num_tokens, float* out_z_steps) {
    if (!c || num_tokens == 0) return;
    size_t pos = 0;
    while (pos < num_tokens) {
        int chunk = (int)std::min<size_t>(OBS_MAX_T, num_tokens - pos);
        for (int i = 0; i < chunk; ++i) c->h_io_in[i] = token_ids[pos + i];
        ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &c->cmd_observe[chunk], nullptr));
        ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));
        if (out_z_steps != nullptr) {
            std::memcpy(out_z_steps + pos * c->d_u, c->h_io_out, (size_t)chunk * c->d_u * sizeof(float));
        }
        pos += (size_t)chunk;
    }
}

void unispec_l0_propose(
    UniSpecL0Ctx* c, int k, const float* h_raw_or_null,
    const int32_t* t1_buf, int t1_len,
    int32_t* out_drafts, float* out_logps_or_null, float* out_z_eff_or_null
) {
    if (!c || k <= 0) return;
    if (k > K_HORIZONS) k = K_HORIZONS;
    c->h_io_in[0] = t1_len;
    for (int i = 0; i < K_HORIZONS; ++i) c->h_io_in[1 + i] = (t1_buf && i < t1_len) ? t1_buf[i] : -1;
    c->h_io_in[6] = (h_raw_or_null != nullptr && c->hidden_dim > 0) ? 1 : 0;
    c->h_io_in[7] = (c->cached_ema_count >= BRIDGE_EMA_WARMUP) ? 1 : 0;
    if (h_raw_or_null != nullptr && c->hidden_dim > 0) {
        std::memcpy(c->h_io_in + 32, h_raw_or_null, (size_t)c->hidden_dim * sizeof(float));
    }

    ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &c->cmd_propose[k], nullptr));
    ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));

    const int32_t* out_i = reinterpret_cast<const int32_t*>(c->h_io_out);
    for (int i = 0; i < k; ++i) out_drafts[i] = out_i[i];
    if (out_logps_or_null) {
        for (int i = 0; i < k; ++i) out_logps_or_null[i] = c->h_io_out[5 + i];
    }
    if (out_z_eff_or_null) {
        std::memcpy(out_z_eff_or_null, c->h_io_out + 16, (size_t)k * c->d_u * sizeof(float));
    }
}

void unispec_l0_destroy(UniSpecL0Ctx* c) {
    if (!c) return;
    if (c->queue) zeCommandQueueSynchronize(c->queue, UINT64_MAX);
    for (int k = 1; k <= K_HORIZONS; ++k) if (c->cmd_propose[k]) zeCommandListDestroy(c->cmd_propose[k]);
    for (int t = 1; t <= OBS_MAX_T; ++t) if (c->cmd_observe[t]) zeCommandListDestroy(c->cmd_observe[t]);
    if (c->imm_cmd) zeCommandListDestroy(c->imm_cmd);
    if (c->k_w8) zeKernelDestroy(c->k_w8);
    if (c->k_f32) zeKernelDestroy(c->k_f32);
    if (c->k_rms) zeKernelDestroy(c->k_rms);
    if (c->k_elem) zeKernelDestroy(c->k_elem);
    if (c->k_trie) zeKernelDestroy(c->k_trie);
    if (c->module) zeModuleDestroy(c->module);
    auto free_m = [&](void* p) { if (p) zeMemFree(c->context, p); };
    free_m(c->d_w_q8); free_m(c->d_w_scale); free_m(c->d_w_f32); free_m(c->d_adapter);
    free_m(c->d_e_q8); free_m(c->d_e_scale);
    free_m(c->d_trie_tok); free_m(c->d_trie_bits); free_m(c->d_edge_keys); free_m(c->d_edge_vals);
    free_m(c->d_act); free_m(c->d_slot_states); free_m(c->d_state_i); free_m(c->d_state_f);
    free_m(c->h_io_in); free_m(c->h_io_out); free_m(c->h_stage_adapter);
    if (c->queue) zeCommandQueueDestroy(c->queue);
    if (c->context) zeContextDestroy(c->context);
    delete c;
}

} // extern "C"
