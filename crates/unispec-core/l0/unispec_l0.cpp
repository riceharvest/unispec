// Native Intel Level-Zero (Xe2 / Arc / Battlemage) B-parallel backend for `crates/unispec-core` (`--features levelzero`).
// Pre-records reusable in-order Level-Zero command lists for propose_batch(B=1..8, K=1..5) and observe(T=1..6):
//   - All B concurrent slots run in PARALLEL via 2D grid {wg_x, B, 1} sharing ONE 48 MB L2-resident weight set.
//   - Slot state load/save runs inside the same in-order command list (zero per-slot select_slot syncs).
//   - Lazy command-list recording on first (B, K) use keeps mount() instant (<10 ms).

#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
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
static constexpr int64_t BRIDGE_EMA_WARMUP = 64;
static constexpr int MAX_L0_SLOTS = 64;
static constexpr int MAX_L0_BATCH = 8;
static constexpr int HV_BOTTLENECK = 512;
static constexpr int HV_VOCAB_CAP = 4096;
static constexpr int TREE_MAX_CONT = 4;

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
    uint32_t comp_ord = 0;

    ze_kernel_handle_t k_slot = nullptr;
    ze_kernel_handle_t k_w8 = nullptr;
    ze_kernel_handle_t k_f32 = nullptr;
    ze_kernel_handle_t k_f16 = nullptr;
    ze_kernel_handle_t k_ctx_push = nullptr;
    ze_kernel_handle_t k_ctx_attn = nullptr;
    ze_kernel_handle_t k_rms = nullptr;
    ze_kernel_handle_t k_elem = nullptr;
    ze_kernel_handle_t k_trie = nullptr;
    ze_kernel_handle_t k_byte_walk = nullptr;
    ze_kernel_handle_t k_hv_norm = nullptr;
    ze_kernel_handle_t k_hv_logits = nullptr;
    ze_kernel_handle_t k_hv_topk = nullptr;
    ze_kernel_handle_t k_hv_adam2 = nullptr;

    // Async adapter upload event pool & pre-recorded upload/push command lists
    ze_event_pool_handle_t ev_pool = nullptr;
    ze_event_handle_t ev_adapter_done = nullptr;
    bool adapter_upload_inflight = false;
    ze_command_list_handle_t cmd_upload_adapter = nullptr;
    ze_command_list_handle_t cmd_push_ctx = nullptr;

    // Lazy pre-recorded in-order command lists:
    ze_command_list_handle_t cmd_propose[MAX_L0_BATCH + 1][K_HORIZONS + 1]{};
    ze_command_list_handle_t cmd_observe[OBS_MAX_T + 1]{};
    ze_command_list_handle_t cmd_observe_batch[MAX_L0_BATCH + 1][OBS_MAX_T + 1]{};
    ze_command_list_handle_t cmd_tree_rollout[MAX_L0_BATCH + 1][TREE_MAX_CONT + 1]{};
    ze_command_list_handle_t cmd_tree_rollout_fast[MAX_L0_BATCH + 1][TREE_MAX_CONT + 1]{};
    ze_command_list_handle_t cmd_walk_alt[5]{};
    int deltas_valid_slot = -1;
    int last_propose_k = 0;

    // Strictly-convex RMSNorm-stabilized GPU HotVocabHead ([z_eff (d_u) || b_hid (256)] -> 4096)
    bool hv_ready = false;
    int hv_feat_dim = 0;             // d_u + BRIDGE_BOTTLENECK (896 for 50M)
    float* d_hv_w_f32 = nullptr;     // [HV_VOCAB_CAP * hv_feat_dim]
    float* d_hv_w_m = nullptr;
    float* d_hv_w_v = nullptr;
    uint16_t* d_hv_w_f16 = nullptr;
    float* d_hv_b_f32 = nullptr;     // [HV_VOCAB_CAP]
    float* d_hv_b_m = nullptr;
    float* d_hv_b_v = nullptr;
    float* d_hv_feat_raw = nullptr;  // [hv_feat_dim]
    float* d_hv_feat_norm = nullptr; // [hv_feat_dim]
    float* d_hv_logits = nullptr;    // [HV_VOCAB_CAP]
    float* d_hv_dlogits = nullptr;   // [HV_VOCAB_CAP]
    int32_t* d_hv_tslot = nullptr;   // [16]
    float* d_hv_tprob = nullptr;     // [16]
    int32_t* d_hv_top_i = nullptr;   // [8]
    float* d_hv_top_p = nullptr;     // [8]
    float* h_hv_feat = nullptr;      // [hv_feat_dim]
    int32_t* h_hv_tslot = nullptr;   // [16]
    float* h_hv_tprob = nullptr;     // [16]
    int32_t* h_hv_top_i = nullptr;   // [8]
    float* h_hv_top_p = nullptr;     // [8]

    // Built-in fine-grained Level-Zero op profiler (UNISPEC_L0_PROF=1)
    bool l0_prof = false;
    double prof_obs_ms = 0, prof_prop_ms = 0, prof_hv_pred_ms = 0, prof_hv_tr_ms = 0, prof_walk_ms = 0, prof_tree_ms = 0;
    uint64_t prof_obs_n = 0, prof_prop_n = 0, prof_hv_pred_n = 0, prof_hv_tr_n = 0, prof_walk_n = 0, prof_tree_n = 0;

    // Device USM buffers
    int32_t* d_w_q8 = nullptr;
    float* d_w_scale = nullptr;
    float* d_w_f32 = nullptr;
    uint16_t* d_byte_w_f16 = nullptr;  // [6*hd*hd + 258*hd] FP16 packed Byte-GRU + Byte-Head weights (2x faster!)
    float* d_adapter = nullptr;
    uint16_t* d_fc1_f16 = nullptr;     // [BRIDGE_BOTTLENECK * hidden_dim_pad] FP16 (2x smaller!)
    float* d_slot_ctx = nullptr;       // [MAX_L0_SLOTS * 32 * BRIDGE_BOTTLENECK]
    int32_t* d_slot_ctx_meta = nullptr;// [MAX_L0_SLOTS * 2] (ptr, len)
    int32_t* d_e_q8 = nullptr;
    float* d_e_scale = nullptr;
    int32_t* d_trie_tok = nullptr;
    uint32_t* d_trie_bits = nullptr;
    uint64_t* d_edge_keys = nullptr;
    int32_t* d_edge_vals = nullptr;
    float* d_act = nullptr;          // [MAX_L0_BATCH * act_stride]
    float* d_slot_states = nullptr;  // [MAX_L0_SLOTS * (n_layers + 1) * d_u]
    int32_t* d_slot_ids = nullptr;   // [MAX_L0_BATCH]
    int32_t* d_state_i = nullptr;    // [MAX_L0_BATCH * 32]
    float* d_state_f = nullptr;      // [MAX_L0_BATCH * 16]

    // Pinned host USM buffers (per-batch strided)
    int32_t* h_slot_ids = nullptr;   // [MAX_L0_BATCH]
    int32_t* h_io_in = nullptr;      // [MAX_L0_BATCH * io_in_stride]
    float* h_io_out = nullptr;       // [MAX_L0_BATCH * io_out_stride]
    float* h_stage_adapter = nullptr;
    uint16_t* h_stage_fc1_f16 = nullptr;
    uint32_t io_in_stride = 0;
    uint32_t io_out_stride = 0;

    int active_slot = 0;

    // Dynamic ModelDims
    int d_u = 0, n_layers = 0, mlp_inter = 0, hd = 0, every_step_z = 0;
    int vocab_size = 0, hidden_dim = 0, hidden_dim_pad = 0, max_walk_steps = 16;
    uint32_t hash_mask = 0, max_probe = 1;
    int primary_eos_id = -1;

    std::vector<LayerOffs> layers;
    uint32_t off_out_norm = 0, off_z_to_gru = 0, off_sub_byte = 0;
    uint32_t off_bg_w_ih = 0, off_bg_b_ih = 0, off_bg_w_hh = 0, off_bg_b_hh = 0;
    uint32_t off_b_norm = 0, off_b_head_w = 0, off_b_head_b = 0;

    uint32_t ad_w_res_T = 0, ad_lora_a = 0, ad_lora_b = 0;
    uint32_t ad_fc2 = 0, ad_ema_mu = 0, ad_ema_var = 0;
    uint32_t ad_ctx_q = 0, ad_ctx_v = 0, ad_ctx_o = 0;
    uint32_t ad_total_floats = 0;
    size_t fc1_f16_elems = 0;

    uint32_t act_comm_state = 0, act_comm_z = 0;
    uint32_t act_work_state = 0, act_work_z = 0;
    uint32_t act_x = 0, act_norm = 0, act_gi = 0, act_gh = 0, act_gu = 0, act_mlp = 0;
    uint32_t act_h_raw = 0, act_hn = 0, act_b_hid = 0, act_deltas = 0;
    uint32_t act_ctx_q = 0, act_ctx_out = 0;
    uint32_t act_z_step = 0, act_z_eff = 0, act_z_proj = 0, act_bh = 0;
    uint32_t act_b_emb = 0, act_b_gi = 0, act_b_gh = 0, act_b_norm = 0;
    uint32_t act_b_logits = 0, act_b_lora = 0;
    uint32_t act_z_eff_out = 0, act_obs_z_out = 0, act_obs_x_out = 0, act_obs_mlp_out = 0;
    uint32_t act_stride = 0;

    int64_t cached_ema_count = 0;
};

static inline uint16_t f32_to_f16(float f) {
    if (!std::isfinite(f)) f = 0.0f;
    f = std::clamp(f, -65504.0f, 65504.0f);
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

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

// Launch helpers with batch dimension B (2D grid: {wg_x, B, 1})
static void rec_slot_copy(UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B, uint32_t dir) {
    uint32_t slot_floats = (uint32_t)((c->n_layers + 1) * c->d_u);
    zeKernelSetArgumentValue(c->k_slot, 0, sizeof(void*), &c->d_slot_states);
    zeKernelSetArgumentValue(c->k_slot, 1, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_slot, 2, sizeof(void*), &c->d_slot_ids);
    zeKernelSetArgumentValue(c->k_slot, 3, sizeof(uint32_t), &slot_floats);
    zeKernelSetArgumentValue(c->k_slot, 4, sizeof(uint32_t), &c->act_stride);
    zeKernelSetArgumentValue(c->k_slot, 5, sizeof(uint32_t), &c->act_comm_state);
    zeKernelSetArgumentValue(c->k_slot, 6, sizeof(uint32_t), &dir);
    zeKernelSetGroupSize(c->k_slot, 256, 1, 1);
    ze_group_count_t gc{(slot_floats + 255u) / 256u, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_slot, &gc, nullptr, 0, nullptr);
}

static void rec_gemv_w8(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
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
    zeKernelSetArgumentValue(c->k_w8, 13, sizeof(uint32_t), &c->act_stride);
    zeKernelSetGroupSize(c->k_w8, 128, 1, 1);
    ze_group_count_t gc{(out_dim + 7u) / 8u, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_w8, &gc, nullptr, 0, nullptr);
}

static void rec_gemv_f32(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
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
    zeKernelSetArgumentValue(c->k_f32, 12, sizeof(uint32_t), &c->act_stride);
    zeKernelSetGroupSize(c->k_f32, 128, 1, 1);
    ze_group_count_t gc{(out_dim + 7u) / 8u, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_f32, &gc, nullptr, 0, nullptr);
}

static void rec_gemv_f16(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
    uint16_t* w_h, uint32_t out_dim, uint32_t in_dim,
    uint32_t x_off, uint32_t out_off, uint32_t flags
) {
    zeKernelSetArgumentValue(c->k_f16, 0, sizeof(void*), &w_h);
    zeKernelSetArgumentValue(c->k_f16, 1, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_f16, 2, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_f16, 3, sizeof(uint32_t), &out_dim);
    zeKernelSetArgumentValue(c->k_f16, 4, sizeof(uint32_t), &in_dim);
    zeKernelSetArgumentValue(c->k_f16, 5, sizeof(uint32_t), &x_off);
    zeKernelSetArgumentValue(c->k_f16, 6, sizeof(uint32_t), &out_off);
    zeKernelSetArgumentValue(c->k_f16, 7, sizeof(uint32_t), &flags);
    zeKernelSetArgumentValue(c->k_f16, 8, sizeof(uint32_t), &c->act_stride);
    zeKernelSetGroupSize(c->k_f16, 128, 1, 1);
    ze_group_count_t gc{(out_dim + 7u) / 8u, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_f16, &gc, nullptr, 0, nullptr);
}

static void rec_ctx_push(UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B) {
    zeKernelSetArgumentValue(c->k_ctx_push, 0, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_ctx_push, 1, sizeof(void*), &c->d_slot_ctx);
    zeKernelSetArgumentValue(c->k_ctx_push, 2, sizeof(void*), &c->d_slot_ctx_meta);
    zeKernelSetArgumentValue(c->k_ctx_push, 3, sizeof(void*), &c->d_slot_ids);
    zeKernelSetArgumentValue(c->k_ctx_push, 4, sizeof(void*), &c->d_state_i);
    zeKernelSetArgumentValue(c->k_ctx_push, 5, sizeof(uint32_t), &c->act_b_hid);
    zeKernelSetArgumentValue(c->k_ctx_push, 6, sizeof(uint32_t), &c->act_stride);
    zeKernelSetGroupSize(c->k_ctx_push, 256, 1, 1);
    ze_group_count_t gc{1, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_ctx_push, &gc, nullptr, 0, nullptr);
}

static void rec_ctx_attn(UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B) {
    zeKernelSetArgumentValue(c->k_ctx_attn, 0, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_ctx_attn, 1, sizeof(void*), &c->d_slot_ctx);
    zeKernelSetArgumentValue(c->k_ctx_attn, 2, sizeof(void*), &c->d_slot_ctx_meta);
    zeKernelSetArgumentValue(c->k_ctx_attn, 3, sizeof(void*), &c->d_adapter);
    zeKernelSetArgumentValue(c->k_ctx_attn, 4, sizeof(void*), &c->d_slot_ids);
    zeKernelSetArgumentValue(c->k_ctx_attn, 5, sizeof(void*), &c->d_state_i);
    zeKernelSetArgumentValue(c->k_ctx_attn, 6, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_ctx_attn, 7, sizeof(uint32_t), &c->act_ctx_q);
    zeKernelSetArgumentValue(c->k_ctx_attn, 8, sizeof(uint32_t), &c->ad_ctx_v);
    zeKernelSetArgumentValue(c->k_ctx_attn, 9, sizeof(uint32_t), &c->act_ctx_out);
    zeKernelSetArgumentValue(c->k_ctx_attn, 10, sizeof(uint32_t), &c->act_stride);
    zeKernelSetGroupSize(c->k_ctx_attn, 256, 1, 1);
    ze_group_count_t gc{1, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_ctx_attn, &gc, nullptr, 0, nullptr);
}

static void rec_rms(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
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
    zeKernelSetArgumentValue(c->k_rms, 11, sizeof(uint32_t), &c->act_stride);
    zeKernelSetGroupSize(c->k_rms, 256, 1, 1);
    ze_group_count_t gc{1, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_rms, &gc, nullptr, 0, nullptr);
}

static void rec_elem(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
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
    zeKernelSetArgumentValue(c->k_elem, 15, sizeof(uint32_t), &c->act_stride);
    zeKernelSetGroupSize(c->k_elem, 256, 1, 1);
    ze_group_count_t gc{(n + 255u) / 256u, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_elem, &gc, nullptr, 0, nullptr);
}

static void rec_trie(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
    uint32_t mode, uint32_t step_idx
) {
    zeKernelSetArgumentValue(c->k_trie, 0, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_trie, 1, sizeof(void*), &c->d_trie_tok);
    zeKernelSetArgumentValue(c->k_trie, 2, sizeof(void*), &c->d_trie_bits);
    zeKernelSetArgumentValue(c->k_trie, 3, sizeof(void*), &c->d_edge_keys);
    zeKernelSetArgumentValue(c->k_trie, 4, sizeof(void*), &c->d_edge_vals);
    zeKernelSetArgumentValue(c->k_trie, 5, sizeof(void*), &c->d_state_i);
    zeKernelSetArgumentValue(c->k_trie, 6, sizeof(void*), &c->d_state_f);
    zeKernelSetArgumentValue(c->k_trie, 7, sizeof(uint32_t), &c->act_b_logits);
    zeKernelSetArgumentValue(c->k_trie, 8, sizeof(uint32_t), &c->act_stride);
    zeKernelSetArgumentValue(c->k_trie, 9, sizeof(uint32_t), &mode);
    zeKernelSetArgumentValue(c->k_trie, 10, sizeof(uint32_t), &step_idx);
    zeKernelSetArgumentValue(c->k_trie, 11, sizeof(uint32_t), &c->hash_mask);
    zeKernelSetArgumentValue(c->k_trie, 12, sizeof(uint32_t), &c->max_probe);
    zeKernelSetArgumentValue(c->k_trie, 13, sizeof(int32_t), &c->primary_eos_id);
    zeKernelSetGroupSize(c->k_trie, 1, 1, 1);
    ze_group_count_t gc{1, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_trie, &gc, nullptr, 0, nullptr);
}

static void rec_byte_walk_fused(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
    uint32_t walk_steps, uint32_t step_idx
) {
    uint32_t hd = (uint32_t)c->hd;
    uint32_t esz = (uint32_t)c->every_step_z;
    zeKernelSetArgumentValue(c->k_byte_walk, 0, sizeof(void*), &c->d_w_f32);
    zeKernelSetArgumentValue(c->k_byte_walk, 1, sizeof(void*), &c->d_byte_w_f16);
    zeKernelSetArgumentValue(c->k_byte_walk, 2, sizeof(void*), &c->d_adapter);
    zeKernelSetArgumentValue(c->k_byte_walk, 3, sizeof(void*), &c->d_act);
    zeKernelSetArgumentValue(c->k_byte_walk, 4, sizeof(void*), &c->d_trie_tok);
    zeKernelSetArgumentValue(c->k_byte_walk, 5, sizeof(void*), &c->d_trie_bits);
    zeKernelSetArgumentValue(c->k_byte_walk, 6, sizeof(void*), &c->d_edge_keys);
    zeKernelSetArgumentValue(c->k_byte_walk, 7, sizeof(void*), &c->d_edge_vals);
    zeKernelSetArgumentValue(c->k_byte_walk, 8, sizeof(void*), &c->d_state_i);
    zeKernelSetArgumentValue(c->k_byte_walk, 9, sizeof(void*), &c->d_state_f);
    zeKernelSetArgumentValue(c->k_byte_walk, 10, sizeof(uint32_t), &hd);
    zeKernelSetArgumentValue(c->k_byte_walk, 11, sizeof(uint32_t), &walk_steps);
    zeKernelSetArgumentValue(c->k_byte_walk, 12, sizeof(uint32_t), &esz);
    zeKernelSetArgumentValue(c->k_byte_walk, 13, sizeof(uint32_t), &step_idx);
    zeKernelSetArgumentValue(c->k_byte_walk, 14, sizeof(uint32_t), &c->act_stride);
    zeKernelSetArgumentValue(c->k_byte_walk, 15, sizeof(uint32_t), &c->act_z_proj);
    zeKernelSetArgumentValue(c->k_byte_walk, 16, sizeof(uint32_t), &c->act_bh);
    zeKernelSetArgumentValue(c->k_byte_walk, 17, sizeof(uint32_t), &c->off_sub_byte);
    zeKernelSetArgumentValue(c->k_byte_walk, 18, sizeof(uint32_t), &c->off_bg_w_ih);
    zeKernelSetArgumentValue(c->k_byte_walk, 19, sizeof(uint32_t), &c->off_bg_b_ih);
    zeKernelSetArgumentValue(c->k_byte_walk, 20, sizeof(uint32_t), &c->off_bg_w_hh);
    zeKernelSetArgumentValue(c->k_byte_walk, 21, sizeof(uint32_t), &c->off_bg_b_hh);
    zeKernelSetArgumentValue(c->k_byte_walk, 22, sizeof(uint32_t), &c->off_b_norm);
    zeKernelSetArgumentValue(c->k_byte_walk, 23, sizeof(uint32_t), &c->off_b_head_w);
    zeKernelSetArgumentValue(c->k_byte_walk, 24, sizeof(uint32_t), &c->off_b_head_b);
    zeKernelSetArgumentValue(c->k_byte_walk, 25, sizeof(uint32_t), &c->ad_lora_a);
    zeKernelSetArgumentValue(c->k_byte_walk, 26, sizeof(uint32_t), &c->ad_lora_b);
    zeKernelSetArgumentValue(c->k_byte_walk, 27, sizeof(uint32_t), &c->hash_mask);
    zeKernelSetArgumentValue(c->k_byte_walk, 28, sizeof(uint32_t), &c->max_probe);
    zeKernelSetArgumentValue(c->k_byte_walk, 29, sizeof(int32_t), &c->primary_eos_id);
    zeKernelSetGroupSize(c->k_byte_walk, 256, 1, 1);
    ze_group_count_t gc{1, B, 1};
    zeCommandListAppendLaunchKernel(cmd, c->k_byte_walk, &gc, nullptr, 0, nullptr);
}

static void rec_backbone_step(
    UniSpecL0Ctx* c, ze_command_list_handle_t cmd, uint32_t B,
    uint32_t state_off, uint32_t z_out_off
) {
    uint32_t d = (uint32_t)c->d_u;
    uint32_t m = (uint32_t)c->mlp_inter;
    for (int l = 0; l < c->n_layers; ++l) {
        const auto& L = c->layers[l];
        uint32_t h_off = state_off + (uint32_t)l * d;
        rec_rms(c, cmd, B, d, c->act_x, L.n1, c->act_norm, 0, 1);
        rec_gemv_w8(c, cmd, B, 3 * d, d, L.w_ih_q, L.s_ih, c->act_norm, L.b_ih, c->act_gi, 1);
        rec_gemv_w8(c, cmd, B, 3 * d, d, L.w_hh_q, L.s_hh, h_off, L.b_hh, c->act_gh, 1);
        rec_elem(c, cmd, B, c->d_act, 0, d, c->act_gi, c->act_gh, h_off, c->act_x, 1, 0);
        rec_rms(c, cmd, B, d, c->act_x, L.n2, c->act_norm, 0, 1);
        rec_gemv_w8(c, cmd, B, 2 * m, d, L.w13_q, L.s13, c->act_norm, 0, c->act_gu, 0);
        rec_elem(c, cmd, B, c->d_act, 1, m, c->act_gu, c->act_mlp, 0, 0, 0, 0);
        rec_gemv_w8(c, cmd, B, d, m, L.w2_q, L.s2, c->act_mlp, 0, c->act_x, 2);
    }
    rec_rms(c, cmd, B, d, c->act_x, c->off_out_norm, z_out_off, 0, 1);
}

static ze_command_list_handle_t get_or_record_propose_cmd(UniSpecL0Ctx* c, int B, int K) {
    if (c->cmd_propose[B][K] != nullptr) return c->cmd_propose[B][K];

    ze_command_list_desc_t cldesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cldesc.commandQueueGroupOrdinal = c->comp_ord;
    cldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cmd = nullptr;
    if (zeCommandListCreate(c->context, c->device, &cldesc, &cmd) != ZE_RESULT_SUCCESS) return nullptr;

    // 1. Copy slot IDs + load committed slot states in parallel (zero host sync!)
    zeCommandListAppendMemoryCopy(cmd, c->d_slot_ids, c->h_slot_ids, (size_t)B * sizeof(int32_t), nullptr, 0, nullptr);
    rec_slot_copy(c, cmd, (uint32_t)B, 0u);

    // 2. Copy per-batch control blocks & optional frontier h_raw
    for (int b = 0; b < B; ++b) {
        const int32_t* h_in = c->h_io_in + (size_t)b * c->io_in_stride;
        int32_t* d_si = c->d_state_i + (size_t)b * 32;
        zeCommandListAppendMemoryCopy(cmd, d_si + 6, h_in, 6 * sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, d_si + 17, h_in + 6, 3 * sizeof(int32_t), nullptr, 0, nullptr);
        if (c->hidden_dim > 0) {
            zeCommandListAppendMemoryCopy(cmd, c->d_act + (size_t)b * c->act_stride + c->act_h_raw,
                                          h_in + 32, (size_t)c->hidden_dim * sizeof(float), nullptr, 0, nullptr);
        }
    }

    uint32_t uB = (uint32_t)B;
    uint32_t d = (uint32_t)c->d_u;
    uint32_t hd = (uint32_t)c->hd;

    if (c->hidden_dim > 0) {
        rec_rms(c, cmd, uB, (uint32_t)c->hidden_dim, c->act_h_raw, 0, c->act_hn, 1, 0);
        rec_gemv_f16(c, cmd, uB, c->d_fc1_f16, BRIDGE_BOTTLENECK, (uint32_t)c->hidden_dim_pad, c->act_hn, c->act_b_hid, 4);
        rec_ctx_push(c, cmd, uB);
        rec_gemv_f32(c, cmd, uB, c->d_adapter, (uint32_t)(K_HORIZONS * c->d_u), BRIDGE_BOTTLENECK, c->ad_fc2, c->act_b_hid, 0, c->act_deltas, 0);
    }

    rec_elem(c, cmd, uB, c->d_act, 5, (uint32_t)(c->n_layers * c->d_u), c->act_comm_state, c->act_work_state, 0, 0, 0, 0);
    rec_elem(c, cmd, uB, c->d_act, 5, d, c->act_comm_z, c->act_work_z, 0, 0, 0, 0);

    int walk_steps = std::min(c->max_walk_steps, 7);
    if (const char* env_w = std::getenv("UNISPEC_L0_MAX_WALK")) {
        int v = std::atoi(env_w);
        if (v >= 4 && v <= c->max_walk_steps) walk_steps = v;
    }

    for (int step = 0; step < K; ++step) {
        rec_elem(c, cmd, uB, c->d_act, 3, d, c->act_work_z, c->act_deltas, c->act_z_step, 0, (uint32_t)step, 0);
        if (c->hidden_dim > 0) {
            rec_gemv_f32(c, cmd, uB, c->d_adapter, BRIDGE_BOTTLENECK, d, c->ad_ctx_q, c->act_z_step, 0, c->act_ctx_q, 0);
            rec_ctx_attn(c, cmd, uB);
            rec_gemv_f32(c, cmd, uB, c->d_adapter, d, BRIDGE_BOTTLENECK, c->ad_ctx_o, c->act_ctx_out, 0, c->act_z_step, 2);
        }
        rec_gemv_f32(c, cmd, uB, c->d_adapter, d, d, c->ad_w_res_T, c->act_z_step, 0, c->act_z_eff, 16);
        rec_elem(c, cmd, uB, c->d_act, 5, d, c->act_z_eff, c->act_z_eff_out + (uint32_t)step * d, 0, 0, 0, 0);

        rec_gemv_f32(c, cmd, uB, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_z_proj, 0);
        rec_gemv_f32(c, cmd, uB, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_bh, 8);
        const char* fw_env = std::getenv("UNISPEC_L0_FUSED_WALK");
        bool use_fused_walk = (c->k_byte_walk != nullptr && c->hd <= 512 && (c->hd & 3) == 0 &&
                               (fw_env && fw_env[0] == '1' && fw_env[1] == '\0'));
        if (use_fused_walk) {
            rec_byte_walk_fused(c, cmd, uB, (uint32_t)walk_steps, (uint32_t)step);
        } else {
            rec_trie(c, cmd, uB, 0, (uint32_t)step);

            for (int ws = 0; ws < walk_steps; ++ws) {
                rec_elem(c, cmd, uB, c->d_w_f32, 4, hd, c->off_sub_byte, c->act_z_proj, c->act_b_emb, 0, 1, (uint32_t)c->every_step_z);
                rec_gemv_f32(c, cmd, uB, c->d_w_f32, 3 * hd, hd, c->off_bg_w_ih, c->act_b_emb, c->off_bg_b_ih, c->act_b_gi, 1 | 32);
                rec_gemv_f32(c, cmd, uB, c->d_w_f32, 3 * hd, hd, c->off_bg_w_hh, c->act_bh, c->off_bg_b_hh, c->act_b_gh, 1 | 32);
                rec_elem(c, cmd, uB, c->d_act, 0, hd, c->act_b_gi, c->act_b_gh, c->act_bh, c->act_bh, 0, 0);
                rec_rms(c, cmd, uB, hd, c->act_bh, c->off_b_norm, c->act_b_norm, 0, 1);
                rec_gemv_f32(c, cmd, uB, c->d_w_f32, BYTE_VOCAB, hd, c->off_b_head_w, c->act_b_norm, c->off_b_head_b, c->act_b_logits, 1 | 32);
                rec_gemv_f32(c, cmd, uB, c->d_adapter, BYTE_LORA_RANK, hd, c->ad_lora_a, c->act_b_norm, 0, c->act_b_lora, 32);
                rec_gemv_f32(c, cmd, uB, c->d_adapter, BYTE_VOCAB, BYTE_LORA_RANK, c->ad_lora_b, c->act_b_lora, 0, c->act_b_logits, 2 | 32);
                rec_trie(c, cmd, uB, 1, (uint32_t)step);
            }

            rec_trie(c, cmd, uB, 2, (uint32_t)step);
        }

        if (step + 1 < K) {
            rec_elem(c, cmd, uB, c->d_act, 2, d, c->act_x, 0, 0, 0, 4, (uint32_t)c->vocab_size);
            rec_backbone_step(c, cmd, uB, c->act_work_state, c->act_work_z);
        }
    }

    // Copy per-batch outputs back to pinned h_io_out (+ top-3 root bytes in [10..15] + 256-float projected u_ctx!)
    for (int b = 0; b < B; ++b) {
        float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
        zeCommandListAppendMemoryCopy(cmd, h_out, c->d_state_i + (size_t)b * 32 + 12, (size_t)K * sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + 5, c->d_state_f + (size_t)b * 16 + 1, (size_t)K * sizeof(float), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + 10, c->d_state_i + (size_t)b * 32 + 20, 3 * sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + 13, c->d_state_f + (size_t)b * 16 + 10, 3 * sizeof(float), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + 16, c->d_act + (size_t)b * c->act_stride + c->act_z_eff_out,
                                      (size_t)K * d * sizeof(float), nullptr, 0, nullptr);
        if (c->hidden_dim > 0) {
            zeCommandListAppendMemoryCopy(cmd, h_out + 16 + (size_t)K * d,
                                          c->d_act + (size_t)b * c->act_stride + c->act_b_hid,
                                          (size_t)BRIDGE_BOTTLENECK * sizeof(float), nullptr, 0, nullptr);
        }
        if (K >= 2) {
            size_t s1_off = 16 + (size_t)K * d + BRIDGE_BOTTLENECK;
            zeCommandListAppendMemoryCopy(cmd, h_out + s1_off, c->d_state_i + (size_t)b * 32 + 25, 3 * sizeof(int32_t), nullptr, 0, nullptr);
            zeCommandListAppendMemoryCopy(cmd, h_out + s1_off + 3, c->d_state_f + (size_t)b * 16 + 13, 3 * sizeof(float), nullptr, 0, nullptr);
        }
    }
    zeCommandListClose(cmd);
    c->cmd_propose[B][K] = cmd;
    return cmd;
}

static void record_observe_cmd(UniSpecL0Ctx* c, int T) {
    ze_command_list_handle_t cmd = c->cmd_observe[T];
    // Load active slot state, observe T tokens, save updated slot state back!
    zeCommandListAppendMemoryCopy(cmd, c->d_slot_ids, c->h_slot_ids, sizeof(int32_t), nullptr, 0, nullptr);
    rec_slot_copy(c, cmd, 1u, 0u);
    zeCommandListAppendMemoryCopy(cmd, c->d_state_i, c->h_io_in, (size_t)T * sizeof(int32_t), nullptr, 0, nullptr);
    uint32_t d = (uint32_t)c->d_u;
    uint32_t m = (uint32_t)c->mlp_inter;
    for (int t = 0; t < T; ++t) {
        rec_elem(c, cmd, 1u, c->d_act, 5, d, c->act_comm_z, c->act_obs_z_out + (uint32_t)t * d, 0, 0, 0, 0);
        rec_elem(c, cmd, 1u, c->d_act, 2, d, c->act_x, 0, 0, 0, (uint32_t)t, (uint32_t)c->vocab_size);
        rec_backbone_step(c, cmd, 1u, c->act_comm_state, c->act_comm_z);
        rec_elem(c, cmd, 1u, c->d_act, 5, d, c->act_x, c->act_obs_x_out + (uint32_t)t * d, 0, 0, 0, 0);
        rec_elem(c, cmd, 1u, c->d_act, 5, m, c->act_mlp, c->act_obs_mlp_out + (uint32_t)t * m, 0, 0, 0, 0);
    }
    rec_slot_copy(c, cmd, 1u, 1u);
    zeCommandListAppendMemoryCopy(cmd, c->h_io_out, c->d_act + c->act_obs_z_out, (size_t)T * d * sizeof(float), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(cmd, c->h_io_out + (size_t)T * d, c->d_act + c->act_obs_x_out, (size_t)T * d * sizeof(float), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(cmd, c->h_io_out + (size_t)2 * (size_t)T * d, c->d_act + c->act_obs_mlp_out, (size_t)T * m * sizeof(float), nullptr, 0, nullptr);
    zeCommandListClose(cmd);
}

static ze_command_list_handle_t get_or_record_observe_batch_cmd(UniSpecL0Ctx* c, int B, int T) {
    if (c->cmd_observe_batch[B][T] != nullptr) return c->cmd_observe_batch[B][T];
    ze_command_list_desc_t cldesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cldesc.commandQueueGroupOrdinal = c->comp_ord;
    cldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cmd = nullptr;
    if (zeCommandListCreate(c->context, c->device, &cldesc, &cmd) != ZE_RESULT_SUCCESS) return nullptr;

    uint32_t uB = (uint32_t)B;
    uint32_t d = (uint32_t)c->d_u;
    uint32_t m = (uint32_t)c->mlp_inter;
    zeCommandListAppendMemoryCopy(cmd, c->d_slot_ids, c->h_slot_ids, (size_t)B * sizeof(int32_t), nullptr, 0, nullptr);
    rec_slot_copy(c, cmd, uB, 0u);
    for (int b = 0; b < B; ++b) {
        zeCommandListAppendMemoryCopy(cmd,
                                      c->d_state_i + (size_t)b * 32,
                                      c->h_io_in + (size_t)b * c->io_in_stride,
                                      (size_t)T * sizeof(int32_t),
                                      nullptr, 0, nullptr);
    }
    for (int t = 0; t < T; ++t) {
        rec_elem(c, cmd, uB, c->d_act, 5, d, c->act_comm_z, c->act_obs_z_out + (uint32_t)t * d, 0, 0, 0, 0);
        rec_elem(c, cmd, uB, c->d_act, 2, d, c->act_x, 0, 0, 0, (uint32_t)t, (uint32_t)c->vocab_size);
        rec_backbone_step(c, cmd, uB, c->act_comm_state, c->act_comm_z);
        rec_elem(c, cmd, uB, c->d_act, 5, d, c->act_x, c->act_obs_x_out + (uint32_t)t * d, 0, 0, 0, 0);
        rec_elem(c, cmd, uB, c->d_act, 5, m, c->act_mlp, c->act_obs_mlp_out + (uint32_t)t * m, 0, 0, 0, 0);
    }
    rec_slot_copy(c, cmd, uB, 1u);
    for (int b = 0; b < B; ++b) {
        float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
        float* d_base = c->d_act + (size_t)b * c->act_stride;
        zeCommandListAppendMemoryCopy(cmd, h_out, d_base + c->act_obs_z_out, (size_t)T * d * sizeof(float), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + (size_t)T * d, d_base + c->act_obs_x_out, (size_t)T * d * sizeof(float), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + (size_t)2 * (size_t)T * d, d_base + c->act_obs_mlp_out, (size_t)T * m * sizeof(float), nullptr, 0, nullptr);
    }
    zeCommandListClose(cmd);
    c->cmd_observe_batch[B][T] = cmd;
    return cmd;
}

static ze_command_list_handle_t get_or_record_tree_rollout_cmd(UniSpecL0Ctx* c, int B, int k_cont, bool reuse_deltas) {
    auto& slot_cmd = reuse_deltas ? c->cmd_tree_rollout_fast[B][k_cont] : c->cmd_tree_rollout[B][k_cont];
    if (slot_cmd != nullptr) return slot_cmd;
    ze_command_list_desc_t cldesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cldesc.commandQueueGroupOrdinal = c->comp_ord;
    cldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cmd = nullptr;
    if (zeCommandListCreate(c->context, c->device, &cldesc, &cmd) != ZE_RESULT_SUCCESS) return nullptr;

    uint32_t uB = (uint32_t)B;
    uint32_t d = (uint32_t)c->d_u;
    uint32_t hd = (uint32_t)c->hd;

    // 1. Broadcast-load committed state of active_slot into all B lanes (never writes back!)
    zeCommandListAppendMemoryCopy(cmd, c->d_slot_ids, c->h_slot_ids, (size_t)B * sizeof(int32_t), nullptr, 0, nullptr);
    rec_slot_copy(c, cmd, uB, 0u);

    // 2. Copy per-branch root_tok (si[0]), t1_len=0 (si[6..11]), bridge flags (si[17..19]), and optional h_raw
    for (int b = 0; b < B; ++b) {
        const int32_t* h_in = c->h_io_in + (size_t)b * c->io_in_stride;
        int32_t* d_si = c->d_state_i + (size_t)b * 32;
        zeCommandListAppendMemoryCopy(cmd, d_si, h_in, sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, d_si + 6, h_in + 1, 6 * sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, d_si + 17, h_in + 7, 3 * sizeof(int32_t), nullptr, 0, nullptr);
        if (c->hidden_dim > 0 && !reuse_deltas) {
            zeCommandListAppendMemoryCopy(cmd, c->d_act + (size_t)b * c->act_stride + c->act_h_raw,
                                          h_in + 32, (size_t)c->hidden_dim * sizeof(float), nullptr, 0, nullptr);
        }
    }

    if (c->hidden_dim > 0) {
        if (reuse_deltas) {
            // Broadcast lane 0's act_deltas already computed by cmd_propose (~0.001 ms vs 0.35 ms recompute!)
            rec_elem(c, cmd, uB, c->d_act, 6, (uint32_t)(K_HORIZONS * c->d_u), c->act_deltas, c->act_deltas, 0, 0, 0, 0);
        } else {
            rec_rms(c, cmd, uB, (uint32_t)c->hidden_dim, c->act_h_raw, 0, c->act_hn, 1, 0);
            rec_gemv_f16(c, cmd, uB, c->d_fc1_f16, BRIDGE_BOTTLENECK, (uint32_t)c->hidden_dim_pad, c->act_hn, c->act_b_hid, 4);
            rec_gemv_f32(c, cmd, uB, c->d_adapter, (uint32_t)(K_HORIZONS * c->d_u), BRIDGE_BOTTLENECK, c->ad_fc2, c->act_b_hid, 0, c->act_deltas, 0);
        }
    }

    rec_elem(c, cmd, uB, c->d_act, 5, (uint32_t)(c->n_layers * c->d_u), c->act_comm_state, c->act_work_state, 0, 0, 0, 0);
    rec_elem(c, cmd, uB, c->d_act, 5, d, c->act_comm_z, c->act_work_z, 0, 0, 0, 0);

    // 3. Advance all B branches by their distinct root token (si[0]) in parallel!
    rec_elem(c, cmd, uB, c->d_act, 2, d, c->act_x, 0, 0, 0, 0u, (uint32_t)c->vocab_size);
    rec_backbone_step(c, cmd, uB, c->act_work_state, c->act_work_z);

    int walk_steps = std::min(c->max_walk_steps, 7);
    if (const char* env_w = std::getenv("UNISPEC_L0_MAX_WALK")) {
        int v = std::atoi(env_w);
        if (v >= 4 && v <= c->max_walk_steps) walk_steps = v;
    }
    const char* ft_env = std::getenv("UNISPEC_L0_FUSED_TREE");
    bool use_fused_tree = (c->k_byte_walk != nullptr && c->hd <= 512 && (c->hd & 3) == 0 &&
                           !(ft_env && ft_env[0] == '0' && ft_env[1] == '\0'));

    // 4. Decode k_cont continuation tokens per branch in parallel (horizon 1..k_cont)
    for (int s = 0; s < k_cont; ++s) {
        uint32_t h_idx = (uint32_t)std::min(s + 1, K_HORIZONS - 1);
        rec_elem(c, cmd, uB, c->d_act, 3, d, c->act_work_z, c->act_deltas, c->act_z_step, 0, h_idx, 0);
        if (c->hidden_dim > 0) {
            rec_gemv_f32(c, cmd, uB, c->d_adapter, BRIDGE_BOTTLENECK, d, c->ad_ctx_q, c->act_z_step, 0, c->act_ctx_q, 0);
            rec_ctx_attn(c, cmd, uB);
            rec_gemv_f32(c, cmd, uB, c->d_adapter, d, BRIDGE_BOTTLENECK, c->ad_ctx_o, c->act_ctx_out, 0, c->act_z_step, 2);
        }
        rec_gemv_f32(c, cmd, uB, c->d_adapter, d, d, c->ad_w_res_T, c->act_z_step, 0, c->act_z_eff, 16);
        rec_gemv_f32(c, cmd, uB, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_z_proj, 0);
        rec_gemv_f32(c, cmd, uB, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_bh, 8);

        if (use_fused_tree) {
            rec_byte_walk_fused(c, cmd, uB, (uint32_t)walk_steps, (uint32_t)s);
        } else {
            rec_trie(c, cmd, uB, 0, (uint32_t)s);
            for (int ws = 0; ws < walk_steps; ++ws) {
                rec_elem(c, cmd, uB, c->d_w_f32, 4, hd, c->off_sub_byte, c->act_z_proj, c->act_b_emb, 0, 1, (uint32_t)c->every_step_z);
                rec_gemv_f32(c, cmd, uB, c->d_w_f32, 3 * hd, hd, c->off_bg_w_ih, c->act_b_emb, c->off_bg_b_ih, c->act_b_gi, 1 | 32);
                rec_gemv_f32(c, cmd, uB, c->d_w_f32, 3 * hd, hd, c->off_bg_w_hh, c->act_bh, c->off_bg_b_hh, c->act_b_gh, 1 | 32);
                rec_elem(c, cmd, uB, c->d_act, 0, hd, c->act_b_gi, c->act_b_gh, c->act_bh, c->act_bh, 0, 0);
                rec_rms(c, cmd, uB, hd, c->act_bh, c->off_b_norm, c->act_b_norm, 0, 1);
                rec_gemv_f32(c, cmd, uB, c->d_w_f32, BYTE_VOCAB, hd, c->off_b_head_w, c->act_b_norm, c->off_b_head_b, c->act_b_logits, 1 | 32);
                rec_gemv_f32(c, cmd, uB, c->d_adapter, BYTE_LORA_RANK, hd, c->ad_lora_a, c->act_b_norm, 0, c->act_b_lora, 32);
                rec_gemv_f32(c, cmd, uB, c->d_adapter, BYTE_VOCAB, BYTE_LORA_RANK, c->ad_lora_b, c->act_b_lora, 0, c->act_b_logits, 2 | 32);
                rec_trie(c, cmd, uB, 1, (uint32_t)s);
            }
            rec_trie(c, cmd, uB, 2, (uint32_t)s);
        }

        if (s + 1 < k_cont) {
            rec_elem(c, cmd, uB, c->d_act, 2, d, c->act_x, 0, 0, 0, 4u, (uint32_t)c->vocab_size);
            rec_backbone_step(c, cmd, uB, c->act_work_state, c->act_work_z);
        }
    }

    for (int b = 0; b < B; ++b) {
        float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
        zeCommandListAppendMemoryCopy(cmd, h_out, c->d_state_i + (size_t)b * 32 + 12, (size_t)k_cont * sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + 8, c->d_state_f + (size_t)b * 16 + 1, (size_t)k_cont * sizeof(float), nullptr, 0, nullptr);
    }
    zeCommandListClose(cmd);
    slot_cmd = cmd;
    return cmd;
}

// Pre-recorded GPU B-parallel forced-root-byte decoder: finishes walking B (1..4) alt root bytes
// (from per-lane z_eff[d_u]) in ONE fused byte_walk_fused launch (~0.12 ms vs 1.21 ms unfused!).
static ze_command_list_handle_t get_or_record_walk_alt_cmd(UniSpecL0Ctx* c, int B) {
    if (c->cmd_walk_alt[B] != nullptr) return c->cmd_walk_alt[B];
    ze_command_list_desc_t cldesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cldesc.commandQueueGroupOrdinal = c->comp_ord;
    cldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t cmd = nullptr;
    if (zeCommandListCreate(c->context, c->device, &cldesc, &cmd) != ZE_RESULT_SUCCESS) return nullptr;

    uint32_t uB = (uint32_t)B;
    uint32_t d = (uint32_t)c->d_u;
    uint32_t hd = (uint32_t)c->hd;

    for (int b = 0; b < B; ++b) {
        const int32_t* h_in = c->h_io_in + (size_t)b * c->io_in_stride;
        int32_t* d_si = c->d_state_i + (size_t)b * 32;
        zeCommandListAppendMemoryCopy(cmd, d_si + 6, h_in, 6 * sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, d_si + 24, h_in + 6, sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, c->d_act + (size_t)b * c->act_stride + c->act_z_eff,
                                      h_in + 32, (size_t)d * sizeof(float), nullptr, 0, nullptr);
    }

    int walk_steps = std::min(c->max_walk_steps, 7);
    if (const char* env_w = std::getenv("UNISPEC_L0_MAX_WALK")) {
        int v = std::atoi(env_w);
        if (v >= 4 && v <= c->max_walk_steps) walk_steps = v;
    }
    const char* ft_env = std::getenv("UNISPEC_L0_FUSED_TREE");
    bool use_fused_tree = (c->k_byte_walk != nullptr && c->hd <= 512 && (c->hd & 3) == 0 &&
                           !(ft_env && ft_env[0] == '0' && ft_env[1] == '\0'));

    rec_gemv_f32(c, cmd, uB, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_z_proj, 0);
    rec_gemv_f32(c, cmd, uB, c->d_w_f32, hd, d, c->off_z_to_gru, c->act_z_eff, 0, c->act_bh, 8);
    if (use_fused_tree) {
        rec_byte_walk_fused(c, cmd, uB, (uint32_t)walk_steps, 100u);
    } else {
        rec_trie(c, cmd, uB, 0, 0u);
        for (int ws = 0; ws < walk_steps; ++ws) {
            rec_elem(c, cmd, uB, c->d_w_f32, 4, hd, c->off_sub_byte, c->act_z_proj, c->act_b_emb, 0, 1, (uint32_t)c->every_step_z);
            rec_gemv_f32(c, cmd, uB, c->d_w_f32, 3 * hd, hd, c->off_bg_w_ih, c->act_b_emb, c->off_bg_b_ih, c->act_b_gi, 1 | 32);
            rec_gemv_f32(c, cmd, uB, c->d_w_f32, 3 * hd, hd, c->off_bg_w_hh, c->act_bh, c->off_bg_b_hh, c->act_b_gh, 1 | 32);
            rec_elem(c, cmd, uB, c->d_act, 0, hd, c->act_b_gi, c->act_b_gh, c->act_bh, c->act_bh, 0, 0);
            rec_rms(c, cmd, uB, hd, c->act_bh, c->off_b_norm, c->act_b_norm, 0, 1);
            rec_gemv_f32(c, cmd, uB, c->d_w_f32, BYTE_VOCAB, hd, c->off_b_head_w, c->act_b_norm, c->off_b_head_b, c->act_b_logits, 1 | 32);
            rec_gemv_f32(c, cmd, uB, c->d_adapter, BYTE_LORA_RANK, hd, c->ad_lora_a, c->act_b_norm, 0, c->act_b_lora, 32);
            rec_gemv_f32(c, cmd, uB, c->d_adapter, BYTE_VOCAB, BYTE_LORA_RANK, c->ad_lora_b, c->act_b_lora, 0, c->act_b_logits, 2 | 32);
            rec_trie(c, cmd, uB, (ws == 0) ? 3u : 1u, 0u);
        }
        rec_trie(c, cmd, uB, 2, 0u);
    }

    for (int b = 0; b < B; ++b) {
        float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
        zeCommandListAppendMemoryCopy(cmd, h_out, c->d_state_i + (size_t)b * 32 + 12, sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(cmd, h_out + 1, c->d_state_f + (size_t)b * 16 + 1, sizeof(float), nullptr, 0, nullptr);
    }
    zeCommandListClose(cmd);
    c->cmd_walk_alt[B] = cmd;
    return cmd;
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
    c->hidden_dim_pad = (hidden_dim > 0) ? ((hidden_dim + 3) & ~3) : 0;
    c->max_walk_steps = max_walk_steps;
    c->hash_mask = (uint32_t)(hash_cap - 1);
    c->max_probe = (uint32_t)max_probe;
    c->primary_eos_id = primary_eos_id;

    ze_context_desc_t cdesc{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ZE_CHECK(zeContextCreate(c->driver, &cdesc, &c->context));

    uint32_t nqg = 0;
    zeDeviceGetCommandQueueGroupProperties(c->device, &nqg, nullptr);
    std::vector<ze_command_queue_group_properties_t> qgs(nqg);
    for (auto& q : qgs) q.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    zeDeviceGetCommandQueueGroupProperties(c->device, &nqg, qgs.data());
    c->comp_ord = 0;
    for (uint32_t i = 0; i < nqg; ++i) {
        if (qgs[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { c->comp_ord = i; break; }
    }

    ze_command_queue_desc_t qdesc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
    qdesc.ordinal = c->comp_ord;
    qdesc.index = 0;
    qdesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    qdesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ZE_CHECK(zeCommandQueueCreate(c->context, c->device, &qdesc, &c->queue));

    ze_command_queue_desc_t imm_qdesc = qdesc;
    imm_qdesc.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    ZE_CHECK(zeCommandListCreateImmediate(c->context, c->device, &imm_qdesc, &c->imm_cmd));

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
    if (!make_k("slot_copy", c->k_slot) || !make_k("gemv_w8", c->k_w8) || !make_k("gemv_f32", c->k_f32) ||
        !make_k("gemv_f16", c->k_f16) || !make_k("ctx_push", c->k_ctx_push) || !make_k("ctx_attn_v", c->k_ctx_attn) ||
        !make_k("rmsnorm", c->k_rms) || !make_k("elem_ops", c->k_elem) || !make_k("trie_walk", c->k_trie) ||
        !make_k("byte_walk_fused", c->k_byte_walk)) {
        delete c;
        return nullptr;
    }
    bool hv_k_ok = make_k("hv_feat_norm", c->k_hv_norm) && make_k("hv_logits_fwd", c->k_hv_logits) &&
                   make_k("hv_topk_softmax", c->k_hv_topk) && make_k("hv_adamw_fc2_b", c->k_hv_adam2);
    c->l0_prof = (std::getenv("UNISPEC_L0_PROF") != nullptr);

    // Event pool for non-blocking async adapter uploads on c->queue
    ze_event_pool_desc_t epdesc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC};
    epdesc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    epdesc.count = 1;
    ZE_CHECK(zeEventPoolCreate(c->context, &epdesc, 1, &c->device, &c->ev_pool));
    ze_event_desc_t evdesc{ZE_STRUCTURE_TYPE_EVENT_DESC};
    evdesc.index = 0;
    evdesc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
    evdesc.wait = ZE_EVENT_SCOPE_FLAG_HOST;
    ZE_CHECK(zeEventCreate(c->ev_pool, &evdesc, &c->ev_adapter_done));

    // Pack W8 backbone + FP32 static weights (4-float aligned)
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

    // Adapter layout (4-float aligned; bridge_fc1 stored separately in FP16 d_fc1_f16 for 2x bandwidth!)
    uint32_t a_cur = 0;
    auto alloc_ad = [&](size_t n) { uint32_t o = a_cur; a_cur += (uint32_t)((n + 3) & ~size_t(3)); return o; };
    c->ad_w_res_T = alloc_ad((size_t)d_u * d_u);
    c->ad_lora_a = alloc_ad((size_t)BYTE_LORA_RANK * byte_head_dim);
    c->ad_lora_b = alloc_ad((size_t)BYTE_VOCAB * BYTE_LORA_RANK);
    c->ad_fc2 = alloc_ad((size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK);
    c->ad_ema_mu = alloc_ad((size_t)std::max(c->hidden_dim_pad, 1));
    c->ad_ema_var = alloc_ad((size_t)std::max(c->hidden_dim_pad, 1));
    c->ad_ctx_q = alloc_ad((size_t)BRIDGE_BOTTLENECK * d_u);
    c->ad_ctx_v = alloc_ad((size_t)BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK);
    c->ad_ctx_o = alloc_ad((size_t)d_u * BRIDGE_BOTTLENECK);
    c->ad_total_floats = a_cur;
    c->fc1_f16_elems = (size_t)BRIDGE_BOTTLENECK * (size_t)std::max(c->hidden_dim_pad, 4);

    // Per-batch activation layout (4-float aligned)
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
    c->act_h_raw = alloc_act(std::max(c->hidden_dim_pad, 4));
    c->act_hn = alloc_act(std::max(c->hidden_dim_pad, 4));
    c->act_b_hid = alloc_act(BRIDGE_BOTTLENECK);
    c->act_deltas = alloc_act((size_t)K_HORIZONS * d_u);
    c->act_ctx_q = alloc_act(BRIDGE_BOTTLENECK);
    c->act_ctx_out = alloc_act(BRIDGE_BOTTLENECK);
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
    c->act_obs_x_out = alloc_act((size_t)OBS_MAX_T * d_u);
    c->act_obs_mlp_out = alloc_act((size_t)OBS_MAX_T * mlp_inter);
    c->act_stride = (ac + 15u) & ~15u;

    c->io_in_stride = (uint32_t)(64 + std::max(c->hidden_dim_pad, 4));
    size_t propose_out_need = 80 + (size_t)K_HORIZONS * d_u + BRIDGE_BOTTLENECK;
    size_t obs_out_need = (size_t)OBS_MAX_T * (size_t)(2 * d_u + mlp_inter);
    c->io_out_stride = (uint32_t)std::max(propose_out_need, obs_out_need);

    c->d_w_q8 = alloc_dev<int32_t>(c, w_q4.size());
    c->d_w_scale = alloc_dev<float>(c, w_s.size());
    c->d_w_f32 = alloc_dev<float>(c, w_f32.size());
    size_t byte_f16_n = (size_t)(6 * byte_head_dim + BYTE_VOCAB) * (size_t)byte_head_dim;
    c->d_byte_w_f16 = alloc_dev<uint16_t>(c, byte_f16_n);
    c->d_adapter = alloc_dev<float>(c, c->ad_total_floats);
    c->d_fc1_f16 = alloc_dev<uint16_t>(c, c->fc1_f16_elems);
    c->d_slot_ctx = alloc_dev<float>(c, (size_t)MAX_L0_SLOTS * 32u * BRIDGE_BOTTLENECK);
    c->d_slot_ctx_meta = alloc_dev<int32_t>(c, (size_t)MAX_L0_SLOTS * 2u);
    c->d_e_q8 = alloc_dev<int32_t>(c, (size_t)vocab_size * (d_u / 4));
    c->d_e_scale = alloc_dev<float>(c, vocab_size);
    c->d_trie_tok = alloc_dev<int32_t>(c, num_trie_nodes);
    c->d_trie_bits = alloc_dev<uint32_t>(c, num_trie_nodes * 8);
    c->d_edge_keys = alloc_dev<uint64_t>(c, hash_cap);
    c->d_edge_vals = alloc_dev<int32_t>(c, hash_cap);
    c->d_act = alloc_dev<float>(c, (size_t)MAX_L0_BATCH * c->act_stride);
    c->d_slot_states = alloc_dev<float>(c, (size_t)MAX_L0_SLOTS * (size_t)(n_layers + 1) * d_u);
    c->d_slot_ids = alloc_dev<int32_t>(c, MAX_L0_BATCH);
    c->d_state_i = alloc_dev<int32_t>(c, (size_t)MAX_L0_BATCH * 32);
    c->d_state_f = alloc_dev<float>(c, (size_t)MAX_L0_BATCH * 16);

    c->h_slot_ids = alloc_host<int32_t>(c, MAX_L0_BATCH);
    c->h_io_in = alloc_host<int32_t>(c, (size_t)MAX_L0_BATCH * c->io_in_stride);
    c->h_io_out = alloc_host<float>(c, (size_t)MAX_L0_BATCH * c->io_out_stride);
    c->h_stage_adapter = alloc_host<float>(c, c->ad_total_floats);
    c->h_stage_fc1_f16 = alloc_host<uint16_t>(c, c->fc1_f16_elems);

    upload_dev(c, c->d_w_q8, w_q4.data(), w_q4.size() * sizeof(int32_t));
    upload_dev(c, c->d_w_scale, w_s.data(), w_s.size() * sizeof(float));
    upload_dev(c, c->d_w_f32, w_f32.data(), w_f32.size() * sizeof(float));
    {
        std::vector<uint16_t> bw16(byte_f16_n);
        size_t n_gru = (size_t)3 * byte_head_dim * byte_head_dim;
        size_t n_hd = (size_t)BYTE_VOCAB * byte_head_dim;
        for (size_t i = 0; i < n_gru; ++i) bw16[i] = f32_to_f16(byte_gru_w_ih[i]);
        for (size_t i = 0; i < n_gru; ++i) bw16[n_gru + i] = f32_to_f16(byte_gru_w_hh[i]);
        for (size_t i = 0; i < n_hd; ++i)  bw16[2 * n_gru + i] = f32_to_f16(byte_head_w[i]);
        upload_dev(c, c->d_byte_w_f16, bw16.data(), bw16.size() * sizeof(uint16_t));
    }
    upload_dev(c, c->d_e_q8, e_q8, (size_t)vocab_size * d_u * sizeof(int8_t));
    upload_dev(c, c->d_e_scale, e_scale, (size_t)vocab_size * sizeof(float));
    upload_dev(c, c->d_trie_tok, trie_tok, num_trie_nodes * sizeof(int32_t));
    upload_dev(c, c->d_trie_bits, trie_child_bits, num_trie_nodes * 4 * sizeof(uint64_t));
    upload_dev(c, c->d_edge_keys, edge_keys, hash_cap * sizeof(uint64_t));
    upload_dev(c, c->d_edge_vals, edge_vals, hash_cap * sizeof(int32_t));

    std::vector<float> zeros_ad(c->ad_total_floats, 0.0f);
    for (int i = 0; i < std::max(c->hidden_dim_pad, 1); ++i) zeros_ad[c->ad_ema_var + i] = 1.0f;
    upload_dev(c, c->d_adapter, zeros_ad.data(), zeros_ad.size() * sizeof(float));

    uint32_t zero_pat = 0;
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_fc1_f16, &zero_pat, sizeof(zero_pat),
                                  c->fc1_f16_elems * sizeof(uint16_t), nullptr, 0, nullptr);
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_slot_ctx, &zero_pat, sizeof(zero_pat),
                                  (size_t)MAX_L0_SLOTS * 32u * BRIDGE_BOTTLENECK * sizeof(float), nullptr, 0, nullptr);
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_slot_ctx_meta, &zero_pat, sizeof(zero_pat),
                                  (size_t)MAX_L0_SLOTS * 2u * sizeof(int32_t), nullptr, 0, nullptr);
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_act, &zero_pat, sizeof(zero_pat),
                                  (size_t)MAX_L0_BATCH * c->act_stride * sizeof(float), nullptr, 0, nullptr);
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_slot_states, &zero_pat, sizeof(zero_pat),
                                  (size_t)MAX_L0_SLOTS * (size_t)(n_layers + 1) * d_u * sizeof(float), nullptr, 0, nullptr);
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);

    // Pre-record non-blocking adapter upload command list (runs on c->queue ordered ahead of next propose!)
    ze_command_list_desc_t cldesc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
    cldesc.commandQueueGroupOrdinal = c->comp_ord;
    cldesc.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ZE_CHECK(zeCommandListCreate(c->context, c->device, &cldesc, &c->cmd_upload_adapter));
    zeCommandListAppendMemoryCopy(c->cmd_upload_adapter, c->d_adapter, c->h_stage_adapter,
                                  (size_t)c->ad_total_floats * sizeof(float), nullptr, 0, nullptr);
    if (c->hidden_dim > 0) {
        zeCommandListAppendMemoryCopy(c->cmd_upload_adapter, c->d_fc1_f16, c->h_stage_fc1_f16,
                                      c->fc1_f16_elems * sizeof(uint16_t), c->ev_adapter_done, 0, nullptr);
    } else {
        zeCommandListAppendSignalEvent(c->cmd_upload_adapter, c->ev_adapter_done);
    }
    zeCommandListClose(c->cmd_upload_adapter);

    // Pre-record 1-row ctx_push command list for prefill-tail / multi-row hidden warmup
    if (c->hidden_dim > 0) {
        ZE_CHECK(zeCommandListCreate(c->context, c->device, &cldesc, &c->cmd_push_ctx));
        zeCommandListAppendMemoryCopy(c->cmd_push_ctx, c->d_slot_ids, c->h_slot_ids, sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(c->cmd_push_ctx, c->d_state_i + 17, c->h_io_in + 6, 3 * sizeof(int32_t), nullptr, 0, nullptr);
        zeCommandListAppendMemoryCopy(c->cmd_push_ctx, c->d_act + c->act_h_raw, c->h_io_in + 32,
                                      (size_t)c->hidden_dim * sizeof(float), nullptr, 0, nullptr);
        rec_rms(c, c->cmd_push_ctx, 1u, (uint32_t)c->hidden_dim, c->act_h_raw, 0, c->act_hn, 1, 0);
        rec_gemv_f16(c, c->cmd_push_ctx, 1u, c->d_fc1_f16, BRIDGE_BOTTLENECK, (uint32_t)c->hidden_dim_pad, c->act_hn, c->act_b_hid, 4);
        rec_ctx_push(c, c->cmd_push_ctx, 1u);
        zeCommandListAppendMemoryCopy(c->cmd_push_ctx, c->h_io_out, c->d_act + c->act_b_hid,
                                      (size_t)BRIDGE_BOTTLENECK * sizeof(float), nullptr, 0, nullptr);
        zeCommandListClose(c->cmd_push_ctx);
    }

    // Pre-record observe(T=1..6) and propose(B=1, K=1..5); B>1 recorded lazily on first use.
    for (int t = 1; t <= OBS_MAX_T; ++t) {
        ZE_CHECK(zeCommandListCreate(c->context, c->device, &cldesc, &c->cmd_observe[t]));
        record_observe_cmd(c, t);
    }
    for (int k = 1; k <= K_HORIZONS; ++k) {
        if (!get_or_record_propose_cmd(c, 1, k)) { delete c; return nullptr; }
    }

    // Initialize strictly-convex RMSNorm-stabilized GPU HotVocabHead ([z_eff (d_u) || b_hid (256)] -> 4096)
    if (hv_k_ok) {
        c->hv_feat_dim = c->d_u + ((c->hidden_dim > 0) ? BRIDGE_BOTTLENECK : 0);
        size_t w_n = (size_t)HV_VOCAB_CAP * (size_t)c->hv_feat_dim;
        c->d_hv_w_f32     = alloc_dev<float>(c, w_n);
        c->d_hv_w_m       = alloc_dev<float>(c, w_n);
        c->d_hv_w_v       = alloc_dev<float>(c, w_n);
        c->d_hv_w_f16     = alloc_dev<uint16_t>(c, w_n);
        c->d_hv_b_f32     = alloc_dev<float>(c, HV_VOCAB_CAP);
        c->d_hv_b_m       = alloc_dev<float>(c, HV_VOCAB_CAP);
        c->d_hv_b_v       = alloc_dev<float>(c, HV_VOCAB_CAP);
        c->d_hv_feat_raw  = alloc_dev<float>(c, c->hv_feat_dim);
        c->d_hv_feat_norm = alloc_dev<float>(c, c->hv_feat_dim);
        c->d_hv_logits    = alloc_dev<float>(c, HV_VOCAB_CAP);
        c->d_hv_dlogits   = alloc_dev<float>(c, HV_VOCAB_CAP);
        c->d_hv_tslot     = alloc_dev<int32_t>(c, 16);
        c->d_hv_tprob     = alloc_dev<float>(c, 16);
        c->d_hv_top_i     = alloc_dev<int32_t>(c, 8);
        c->d_hv_top_p     = alloc_dev<float>(c, 8);

        c->h_hv_feat      = alloc_host<float>(c, c->hv_feat_dim);
        c->h_hv_tslot     = alloc_host<int32_t>(c, 16);
        c->h_hv_tprob     = alloc_host<float>(c, 16);
        c->h_hv_top_i     = alloc_host<int32_t>(c, 8);
        c->h_hv_top_p     = alloc_host<float>(c, 8);

        if (c->d_hv_w_f32 && c->d_hv_w_f16 && c->d_hv_b_f32 && c->h_hv_feat) {
            uint32_t zp = 0;
            zeCommandListAppendMemoryFill(c->imm_cmd, c->d_hv_w_f32, &zp, 4, w_n * sizeof(float), nullptr, 0, nullptr);
            zeCommandListAppendMemoryFill(c->imm_cmd, c->d_hv_w_m,   &zp, 4, w_n * sizeof(float), nullptr, 0, nullptr);
            zeCommandListAppendMemoryFill(c->imm_cmd, c->d_hv_w_v,   &zp, 4, w_n * sizeof(float), nullptr, 0, nullptr);
            zeCommandListAppendMemoryFill(c->imm_cmd, c->d_hv_w_f16, &zp, 4, w_n * sizeof(uint16_t), nullptr, 0, nullptr);
            zeCommandListAppendMemoryFill(c->imm_cmd, c->d_hv_b_f32, &zp, 4, HV_VOCAB_CAP * sizeof(float), nullptr, 0, nullptr);
            zeCommandListAppendMemoryFill(c->imm_cmd, c->d_hv_b_m,   &zp, 4, HV_VOCAB_CAP * sizeof(float), nullptr, 0, nullptr);
            zeCommandListAppendMemoryFill(c->imm_cmd, c->d_hv_b_v,   &zp, 4, HV_VOCAB_CAP * sizeof(float), nullptr, 0, nullptr);
            zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
            c->hv_ready = true;
        }
    }

    return c;
}

void unispec_l0_sync_adapter(
    UniSpecL0Ctx* c,
    const float* w_res, const float* byte_lora_a, const float* byte_lora_b,
    const float* bridge_fc1, const float* bridge_fc2,
    const float* bridge_ema_mu, const float* bridge_ema_var, int64_t bridge_ema_count,
    const float* ctx_bridge_q, const float* ctx_bridge_v, const float* ctx_bridge_o
) {
    if (!c) return;
    // Wait only for PREVIOUS async swap (already finished many steps ago -> ~0.00ms!) before refilling staging
    if (c->adapter_upload_inflight) {
        zeEventHostSynchronize(c->ev_adapter_done, UINT64_MAX);
        zeEventHostReset(c->ev_adapter_done);
        c->adapter_upload_inflight = false;
    }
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
        // Pack bridge_fc1 into FP16 staging (2x smaller PCIe transfer & 2x faster GPU GEMV)
        uint16_t* fc1_h = c->h_stage_fc1_f16;
        for (int r = 0; r < BRIDGE_BOTTLENECK; ++r) {
            const float* row_src = bridge_fc1 + (size_t)r * c->hidden_dim;
            uint16_t* row_dst = fc1_h + (size_t)r * c->hidden_dim_pad;
            for (int j = 0; j < c->hidden_dim; ++j) row_dst[j] = f32_to_f16(row_src[j]);
            for (int j = c->hidden_dim; j < c->hidden_dim_pad; ++j) row_dst[j] = 0;
        }
        std::memcpy(dst + c->ad_fc2, bridge_fc2, (size_t)K_HORIZONS * d * BRIDGE_BOTTLENECK * sizeof(float));
        std::memcpy(dst + c->ad_ema_mu, bridge_ema_mu, (size_t)c->hidden_dim * sizeof(float));
        std::memcpy(dst + c->ad_ema_var, bridge_ema_var, (size_t)c->hidden_dim * sizeof(float));
        for (int j = c->hidden_dim; j < c->hidden_dim_pad; ++j) {
            dst[c->ad_ema_mu + j] = 0.0f;
            dst[c->ad_ema_var + j] = 1.0f;
        }
        if (ctx_bridge_q && ctx_bridge_v && ctx_bridge_o) {
            std::memcpy(dst + c->ad_ctx_q, ctx_bridge_q, (size_t)BRIDGE_BOTTLENECK * d * sizeof(float));
            std::memcpy(dst + c->ad_ctx_v, ctx_bridge_v, (size_t)BRIDGE_BOTTLENECK * BRIDGE_BOTTLENECK * sizeof(float));
            std::memcpy(dst + c->ad_ctx_o, ctx_bridge_o, (size_t)d * BRIDGE_BOTTLENECK * sizeof(float));
        }
    }
    // Non-blocking submit onto c->queue (hardware-ordered ahead of subsequent cmd_propose, zero host sync!)
    c->deltas_valid_slot = -1;
    if (zeCommandQueueExecuteCommandLists(c->queue, 1, &c->cmd_upload_adapter, nullptr) == ZE_RESULT_SUCCESS) {
        c->adapter_upload_inflight = true;
    }
}

// Re-pack top-layer Gear-2 merged w2 ([d_u, mlp_inter]) into W8 device weights (0.00 ms inference overhead!)
void unispec_l0_update_last_w2(UniSpecL0Ctx* c, const float* w2_merged) {
    if (!c || !w2_merged || c->layers.empty()) return;
    const auto& L = c->layers.back();
    std::vector<int32_t> q4;
    std::vector<float> sc;
    quantize_rows_w8_packed(w2_merged, c->d_u, c->mlp_inter, q4, sc);
    zeCommandQueueSynchronize(c->queue, UINT64_MAX);
    upload_dev(c, c->d_w_q8 + L.w2_q, q4.data(), q4.size() * sizeof(int32_t));
    upload_dev(c, c->d_w_scale + L.s2, sc.data(), sc.size() * sizeof(float));
}

// Push `n_rows` target hidden rows into GPU slot `d_slot_ctx[slot_id]` (and return projected [n_rows, 256] u_t).
void unispec_l0_push_ctx_rows(
    UniSpecL0Ctx* c, int slot_id, const float* h_rows, size_t n_rows, float* out_u_rows_or_null
) {
    if (!c || !c->cmd_push_ctx || c->hidden_dim <= 0 || !h_rows || n_rows == 0 ||
        slot_id < 0 || slot_id >= MAX_L0_SLOTS) return;
    c->h_slot_ids[0] = slot_id;
    c->h_io_in[6] = 1;
    c->h_io_in[7] = (c->cached_ema_count >= BRIDGE_EMA_WARMUP) ? 1 : 0;
    c->h_io_in[8] = 1;
    for (size_t r = 0; r < n_rows; ++r) {
        std::memcpy(c->h_io_in + 32, h_rows + r * (size_t)c->hidden_dim, (size_t)c->hidden_dim * sizeof(float));
        ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &c->cmd_push_ctx, nullptr));
        ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));
        if (out_u_rows_or_null != nullptr) {
            std::memcpy(out_u_rows_or_null + r * BRIDGE_BOTTLENECK, c->h_io_out,
                        (size_t)BRIDGE_BOTTLENECK * sizeof(float));
        }
    }
}

void unispec_l0_select_slot(UniSpecL0Ctx* c, int slot_id) {
    if (!c || slot_id < 0 || slot_id >= MAX_L0_SLOTS) return;
    // Zero-sync: slot_copy inside cmd_observe / cmd_propose loads/saves d_slot_states[slot_id] directly!
    c->active_slot = slot_id;
}

void unispec_l0_reset_slot(UniSpecL0Ctx* c, int slot_id) {
    if (!c || slot_id < 0 || slot_id >= MAX_L0_SLOTS) return;
    if (c->deltas_valid_slot == slot_id) c->deltas_valid_slot = -1;
    size_t slot_floats = (size_t)(c->n_layers + 1) * c->d_u;
    size_t slot_bytes = slot_floats * sizeof(float);
    uint32_t zero_pat = 0;
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_slot_states + (size_t)slot_id * slot_floats,
                                  &zero_pat, sizeof(zero_pat), slot_bytes, nullptr, 0, nullptr);
    zeCommandListAppendMemoryFill(c->imm_cmd, c->d_slot_ctx_meta + (size_t)slot_id * 2u,
                                  &zero_pat, sizeof(zero_pat), 2u * sizeof(int32_t), nullptr, 0, nullptr);
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
}

void unispec_l0_reset_state(UniSpecL0Ctx* c) {
    if (!c) return;
    unispec_l0_reset_slot(c, c->active_slot);
}

void unispec_l0_observe_tokens(
    UniSpecL0Ctx* c, const int32_t* token_ids, size_t num_tokens,
    float* out_z_steps, float* out_x_steps, float* out_mlp_steps
) {
    if (!c || num_tokens == 0) return;
    c->deltas_valid_slot = -1;
    auto t0 = c->l0_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    c->h_slot_ids[0] = c->active_slot;
    size_t pos = 0;
    while (pos < num_tokens) {
        int chunk = (int)std::min<size_t>(OBS_MAX_T, num_tokens - pos);
        for (int i = 0; i < chunk; ++i) c->h_io_in[i] = token_ids[pos + i];
        ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &c->cmd_observe[chunk], nullptr));
        ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));
        if (out_z_steps != nullptr) {
            std::memcpy(out_z_steps + pos * c->d_u, c->h_io_out, (size_t)chunk * c->d_u * sizeof(float));
        }
        if (out_x_steps != nullptr) {
            std::memcpy(out_x_steps + pos * c->d_u, c->h_io_out + (size_t)chunk * c->d_u,
                        (size_t)chunk * c->d_u * sizeof(float));
        }
        if (out_mlp_steps != nullptr) {
            std::memcpy(out_mlp_steps + pos * c->mlp_inter, c->h_io_out + (size_t)2 * (size_t)chunk * c->d_u,
                        (size_t)chunk * c->mlp_inter * sizeof(float));
        }
        pos += (size_t)chunk;
    }
    if (c->l0_prof) {
        c->prof_obs_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->prof_obs_n += 1;
    }
}

void unispec_l0_observe_tokens_batch(
    UniSpecL0Ctx* c, int batch_size, const int32_t* slot_ids,
    const int32_t* const* token_ids_ptrs, int T,
    float* const* out_z_ptrs, float* const* out_x_ptrs, float* const* out_mlp_ptrs
) {
    if (!c || batch_size <= 0 || T <= 0 || T > OBS_MAX_T || !slot_ids || !token_ids_ptrs) return;
    int offset = 0;
    while (offset < batch_size) {
        int B = std::min(MAX_L0_BATCH, batch_size - offset);
        for (int b = 0; b < B; ++b) {
            int bi = offset + b;
            c->h_slot_ids[b] = slot_ids[bi];
            int32_t* h_in = c->h_io_in + (size_t)b * c->io_in_stride;
            for (int t = 0; t < T; ++t) h_in[t] = token_ids_ptrs[bi][t];
        }
        ze_command_list_handle_t cmd = get_or_record_observe_batch_cmd(c, B, T);
        if (!cmd) return;
        ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &cmd, nullptr));
        ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));
        for (int b = 0; b < B; ++b) {
            int bi = offset + b;
            const float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
            if (out_z_ptrs != nullptr && out_z_ptrs[bi] != nullptr) {
                std::memcpy(out_z_ptrs[bi], h_out, (size_t)T * c->d_u * sizeof(float));
            }
            if (out_x_ptrs != nullptr && out_x_ptrs[bi] != nullptr) {
                std::memcpy(out_x_ptrs[bi], h_out + (size_t)T * c->d_u, (size_t)T * c->d_u * sizeof(float));
            }
            if (out_mlp_ptrs != nullptr && out_mlp_ptrs[bi] != nullptr) {
                std::memcpy(out_mlp_ptrs[bi], h_out + (size_t)2 * (size_t)T * c->d_u,
                            (size_t)T * c->mlp_inter * sizeof(float));
            }
        }
        offset += B;
    }
}

void unispec_l0_propose_batch(
    UniSpecL0Ctx* c, int batch_size, const int32_t* slot_ids, int k,
    const float* const* h_raws_or_null, const int32_t* push_ctx_flags,
    const int32_t* t1_bufs, const int32_t* t1_lens,
    int32_t* out_drafts, float* out_logps_or_null, float* out_z_eff_or_null,
    float* out_u_ctx_or_null
) {
    if (!c || batch_size <= 0 || k <= 0) return;
    if (k > K_HORIZONS) k = K_HORIZONS;

    int offset = 0;
    while (offset < batch_size) {
        int B = std::min(MAX_L0_BATCH, batch_size - offset);
        for (int b = 0; b < B; ++b) {
            int bi = offset + b;
            c->h_slot_ids[b] = slot_ids[bi];
            int32_t* h_in = c->h_io_in + (size_t)b * c->io_in_stride;
            int t1l = t1_lens ? t1_lens[bi] : 0;
            h_in[0] = t1l;
            for (int i = 0; i < K_HORIZONS; ++i) {
                h_in[1 + i] = (t1_bufs && i < t1l) ? t1_bufs[(size_t)bi * K_HORIZONS + i] : -1;
            }
            const float* hp = (h_raws_or_null != nullptr) ? h_raws_or_null[bi] : nullptr;
            h_in[6] = (hp != nullptr && c->hidden_dim > 0) ? 1 : 0;
            h_in[7] = (c->cached_ema_count >= BRIDGE_EMA_WARMUP) ? 1 : 0;
            h_in[8] = (push_ctx_flags != nullptr && push_ctx_flags[bi] != 0) ? 1 : 0;
            if (hp != nullptr && c->hidden_dim > 0) {
                std::memcpy(h_in + 32, hp, (size_t)c->hidden_dim * sizeof(float));
            }
        }

        ze_command_list_handle_t cmd = get_or_record_propose_cmd(c, B, k);
        if (!cmd) return;
        ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &cmd, nullptr));
        ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));

        for (int b = 0; b < B; ++b) {
            int bi = offset + b;
            const float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
            const int32_t* out_i = reinterpret_cast<const int32_t*>(h_out);
            for (int i = 0; i < k; ++i) out_drafts[(size_t)bi * k + i] = out_i[i];
            if (out_logps_or_null) {
                for (int i = 0; i < k; ++i) out_logps_or_null[(size_t)bi * k + i] = h_out[5 + i];
            }
            if (out_z_eff_or_null) {
                std::memcpy(out_z_eff_or_null + (size_t)bi * k * c->d_u, h_out + 16, (size_t)k * c->d_u * sizeof(float));
            }
            if (out_u_ctx_or_null && c->hidden_dim > 0) {
                std::memcpy(out_u_ctx_or_null + (size_t)bi * BRIDGE_BOTTLENECK,
                            h_out + 16 + (size_t)k * c->d_u,
                            (size_t)BRIDGE_BOTTLENECK * sizeof(float));
            }
        }
        offset += B;
    }
}

void unispec_l0_propose(
    UniSpecL0Ctx* c, int k, const float* h_raw_or_null, int push_ctx,
    const int32_t* t1_buf, int t1_len,
    int32_t* out_drafts, float* out_logps_or_null, float* out_z_eff_or_null,
    float* out_u_ctx_or_null
) {
    if (!c || k <= 0) return;
    auto t0 = c->l0_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int32_t sid = c->active_slot;
    const float* hp = h_raw_or_null;
    int32_t pctx = push_ctx;
    int32_t t1l = t1_len;
    unispec_l0_propose_batch(c, 1, &sid, k, &hp, &pctx, t1_buf, &t1l,
                             out_drafts, out_logps_or_null, out_z_eff_or_null, out_u_ctx_or_null);
    c->deltas_valid_slot = (hp != nullptr && c->hidden_dim > 0) ? sid : -1;
    c->last_propose_k = k;
    if (c->l0_prof) {
        c->prof_prop_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->prof_prop_n += 1;
    }
}

// Read top-3 Byte-GRU step-0 root bytes (si[20..22]) and probs (sf[10..12]) from last propose() (0.00 ms!)
void unispec_l0_last_root_bytes(UniSpecL0Ctx* c, int32_t* out_bytes3, float* out_probs3) {
    if (!c || !out_bytes3 || !out_probs3) return;
    const int32_t* oi = reinterpret_cast<const int32_t*>(c->h_io_out + 10);
    for (int i = 0; i < 3; ++i) {
        out_bytes3[i] = oi[i];
        out_probs3[i] = c->h_io_out[13 + i];
    }
}

// Read top-3 Byte-GRU step-1 root bytes (si[25..27]) and probs (sf[13..15]) from last propose(k>=2) (0.00 ms!)
void unispec_l0_last_step1_root_bytes(UniSpecL0Ctx* c, int32_t* out_bytes3, float* out_probs3) {
    if (!c || !out_bytes3 || !out_probs3) return;
    if (c->last_propose_k < 2) {
        for (int i = 0; i < 3; ++i) { out_bytes3[i] = -1; out_probs3[i] = 0.0f; }
        return;
    }
    size_t s1_off = 16 + (size_t)c->last_propose_k * (size_t)c->d_u + BRIDGE_BOTTLENECK;
    const int32_t* oi = reinterpret_cast<const int32_t*>(c->h_io_out + s1_off);
    for (int i = 0; i < 3; ++i) {
        out_bytes3[i] = oi[i];
        out_probs3[i] = c->h_io_out[s1_off + 3 + i];
    }
}

// GPU B-parallel forced-root-byte walk: finishes B (1..4) alt root bytes from per-lane z_eff[b * d_u] (~0.12 ms!)
void unispec_l0_walk_forced_root_bytes_multi(
    UniSpecL0Ctx* c, int B, const float* z_effs_flat, const int32_t* forced_bytes,
    int32_t* out_tokens, float* out_logps
) {
    if (!c || B <= 0 || !z_effs_flat || !forced_bytes || !out_tokens || !out_logps) return;
    B = std::min(B, 4);
    auto t0 = c->l0_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (int b = 0; b < B; ++b) {
        int32_t* h_in = c->h_io_in + (size_t)b * c->io_in_stride;
        h_in[0] = 0; // t1_len = 0
        for (int i = 0; i < K_HORIZONS; ++i) h_in[1 + i] = -1;
        h_in[6] = forced_bytes[b];
        std::memcpy(h_in + 32, z_effs_flat + (size_t)b * c->d_u, (size_t)c->d_u * sizeof(float));
    }
    ze_command_list_handle_t cmd = get_or_record_walk_alt_cmd(c, B);
    if (!cmd) return;
    ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &cmd, nullptr));
    ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));
    for (int b = 0; b < B; ++b) {
        const float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
        out_tokens[b] = *reinterpret_cast<const int32_t*>(h_out);
        out_logps[b] = h_out[1];
    }
    if (c->l0_prof) {
        c->prof_walk_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->prof_walk_n += 1;
    }
}

void unispec_l0_walk_forced_root_bytes(
    UniSpecL0Ctx* c, int B, const float* z_eff, const int32_t* forced_bytes,
    int32_t* out_tokens, float* out_logps
) {
    if (!c || B <= 0 || !z_eff || !forced_bytes || !out_tokens || !out_logps) return;
    B = std::min(B, 4);
    std::vector<float> flat((size_t)B * (size_t)c->d_u);
    for (int b = 0; b < B; ++b) {
        std::memcpy(flat.data() + (size_t)b * c->d_u, z_eff, (size_t)c->d_u * sizeof(float));
    }
    unispec_l0_walk_forced_root_bytes_multi(c, B, flat.data(), forced_bytes, out_tokens, out_logps);
}

// GPU B-parallel Multi-Branch Tree Rollout: advances B distinct depth-0 root tokens in parallel
// and decodes k_cont continuation tokens per branch in ONE pre-recorded Level-Zero command list!
void unispec_l0_tree_rollout(
    UniSpecL0Ctx* c, int slot_id, int B, const int32_t* root_toks, int k_cont,
    const float* h_raw_or_null, int32_t* out_tokens, float* out_logps
) {
    if (!c || slot_id < 0 || slot_id >= MAX_L0_SLOTS || B <= 0 || !root_toks || !out_tokens || !out_logps) return;
    auto t0 = c->l0_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    B = std::min(B, MAX_L0_BATCH);
    k_cont = std::clamp(k_cont, 1, TREE_MAX_CONT);
    bool reuse_deltas = (c->hidden_dim > 0 && h_raw_or_null != nullptr && c->deltas_valid_slot == slot_id);

    for (int b = 0; b < B; ++b) {
        c->h_slot_ids[b] = slot_id;
        int32_t* h_in = c->h_io_in + (size_t)b * c->io_in_stride;
        h_in[0] = root_toks[b];
        h_in[1] = 0; // t1_len = 0 (pure neural continuation rollout)
        for (int i = 0; i < K_HORIZONS; ++i) h_in[2 + i] = -1;
        h_in[7] = (h_raw_or_null != nullptr && c->hidden_dim > 0) ? 1 : 0;
        h_in[8] = (c->cached_ema_count >= BRIDGE_EMA_WARMUP) ? 1 : 0;
        h_in[9] = 0; // never push ctx during speculative tree rollout
        if (h_raw_or_null != nullptr && c->hidden_dim > 0 && !reuse_deltas) {
            std::memcpy(h_in + 32, h_raw_or_null, (size_t)c->hidden_dim * sizeof(float));
        }
    }

    ze_command_list_handle_t cmd = get_or_record_tree_rollout_cmd(c, B, k_cont, reuse_deltas);
    if (!cmd) return;
    ZE_CHECK_VOID(zeCommandQueueExecuteCommandLists(c->queue, 1, &cmd, nullptr));
    ZE_CHECK_VOID(zeCommandQueueSynchronize(c->queue, UINT64_MAX));

    for (int b = 0; b < B; ++b) {
        const float* h_out = c->h_io_out + (size_t)b * c->io_out_stride;
        const int32_t* out_i = reinterpret_cast<const int32_t*>(h_out);
        for (int s = 0; s < k_cont; ++s) {
            out_tokens[(size_t)b * k_cont + s] = out_i[s];
            out_logps[(size_t)b * k_cont + s] = h_out[8 + s];
        }
    }
    if (c->l0_prof) {
        c->prof_tree_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->prof_tree_n += 1;
    }
}

// Strictly-convex RMSNorm-stabilized HotVocabHead forward on imm_cmd ([z_eff (d_u) || b_hid (256)] -> active_n)
static void hv_launch_fwd(UniSpecL0Ctx* c, const float* feat_in, uint32_t active_n,
                          uint32_t n_targets, uint32_t is_train) {
    uint32_t fd = (uint32_t)c->hv_feat_dim;
    std::memcpy(c->h_hv_feat, feat_in, (size_t)fd * sizeof(float));
    zeCommandListAppendMemoryCopy(c->imm_cmd, c->d_hv_feat_raw, c->h_hv_feat,
                                  (size_t)fd * sizeof(float), nullptr, 0, nullptr);

    // 1. hv_feat_norm: unit-RMS normalized feature vector (mathematically prevents explosion!)
    zeKernelSetArgumentValue(c->k_hv_norm, 0, sizeof(void*), &c->d_hv_feat_raw);
    zeKernelSetArgumentValue(c->k_hv_norm, 1, sizeof(void*), &c->d_hv_feat_norm);
    zeKernelSetArgumentValue(c->k_hv_norm, 2, sizeof(uint32_t), &fd);
    zeKernelSetGroupSize(c->k_hv_norm, 256, 1, 1);
    ze_group_count_t gc_n{1, 1, 1};
    zeCommandListAppendLaunchKernel(c->imm_cmd, c->k_hv_norm, &gc_n, nullptr, 0, nullptr);

    // 2. hv_logits_fwd: logits[v] = dot(w_f16[v], norm_feat) + b[v]
    zeKernelSetArgumentValue(c->k_hv_logits, 0, sizeof(void*), &c->d_hv_w_f16);
    zeKernelSetArgumentValue(c->k_hv_logits, 1, sizeof(void*), &c->d_hv_b_f32);
    zeKernelSetArgumentValue(c->k_hv_logits, 2, sizeof(void*), &c->d_hv_feat_norm);
    zeKernelSetArgumentValue(c->k_hv_logits, 3, sizeof(void*), &c->d_hv_logits);
    zeKernelSetArgumentValue(c->k_hv_logits, 4, sizeof(uint32_t), &active_n);
    zeKernelSetArgumentValue(c->k_hv_logits, 5, sizeof(uint32_t), &fd);
    zeKernelSetGroupSize(c->k_hv_logits, 128, 1, 1);
    ze_group_count_t gc_lg{(active_n + 7u) / 8u, 1, 1};
    zeCommandListAppendLaunchKernel(c->imm_cmd, c->k_hv_logits, &gc_lg, nullptr, 0, nullptr);

    // 3. hv_topk_softmax
    zeKernelSetArgumentValue(c->k_hv_topk, 0, sizeof(void*), &c->d_hv_logits);
    zeKernelSetArgumentValue(c->k_hv_topk, 1, sizeof(void*), &c->d_hv_dlogits);
    zeKernelSetArgumentValue(c->k_hv_topk, 2, sizeof(void*), &c->d_hv_tslot);
    zeKernelSetArgumentValue(c->k_hv_topk, 3, sizeof(void*), &c->d_hv_tprob);
    zeKernelSetArgumentValue(c->k_hv_topk, 4, sizeof(void*), &c->d_hv_top_i);
    zeKernelSetArgumentValue(c->k_hv_topk, 5, sizeof(void*), &c->d_hv_top_p);
    zeKernelSetArgumentValue(c->k_hv_topk, 6, sizeof(uint32_t), &active_n);
    zeKernelSetArgumentValue(c->k_hv_topk, 7, sizeof(uint32_t), &n_targets);
    zeKernelSetArgumentValue(c->k_hv_topk, 8, sizeof(uint32_t), &is_train);
    zeKernelSetGroupSize(c->k_hv_topk, 256, 1, 1);
    ze_group_count_t gc_tk{1, 1, 1};
    zeCommandListAppendLaunchKernel(c->imm_cmd, c->k_hv_topk, &gc_tk, nullptr, 0, nullptr);
}

int unispec_l0_hv_predict(
    UniSpecL0Ctx* c, const float* feat_in, int feat_dim, int active_n,
    int32_t* out_top_slots, float* out_top_probs
) {
    if (!c || !c->hv_ready || !feat_in || feat_dim != c->hv_feat_dim || active_n <= 0 ||
        !out_top_slots || !out_top_probs) return 0;
    auto t0 = c->l0_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // Ensure any prior async hv_train_step has finished reading h_hv_feat before refilling it!
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
    uint32_t an = (uint32_t)std::min(active_n, HV_VOCAB_CAP);
    hv_launch_fwd(c, feat_in, an, 0u, 0u);
    zeCommandListAppendMemoryCopy(c->imm_cmd, c->h_hv_top_i, c->d_hv_top_i, 8 * sizeof(int32_t), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(c->imm_cmd, c->h_hv_top_p, c->d_hv_top_p, 8 * sizeof(float), nullptr, 0, nullptr);
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
    int n_out = 0;
    for (int i = 0; i < 8; ++i) {
        out_top_slots[i] = c->h_hv_top_i[i];
        out_top_probs[i] = c->h_hv_top_p[i];
        if (c->h_hv_top_i[i] >= 0) ++n_out;
    }
    if (c->l0_prof) {
        c->prof_hv_pred_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->prof_hv_pred_n += 1;
    }
    return n_out;
}

void unispec_l0_hv_train_step(
    UniSpecL0Ctx* c, const float* feat_in, int feat_dim, int active_n,
    const int32_t* target_slots, const float* target_probs, int n_targets,
    float lr, float wd, uint64_t step_num
) {
    if (!c || !c->hv_ready || !feat_in || feat_dim != c->hv_feat_dim || active_n <= 0 ||
        !target_slots || !target_probs || n_targets <= 0) return;
    auto t0 = c->l0_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
    uint32_t an = (uint32_t)std::min(active_n, HV_VOCAB_CAP);
    uint32_t nt = (uint32_t)std::min(n_targets, 16);
    uint32_t fd = (uint32_t)c->hv_feat_dim;
    for (uint32_t i = 0; i < nt; ++i) {
        c->h_hv_tslot[i] = target_slots[i];
        c->h_hv_tprob[i] = target_probs[i];
    }
    zeCommandListAppendMemoryCopy(c->imm_cmd, c->d_hv_tslot, c->h_hv_tslot, nt * sizeof(int32_t), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(c->imm_cmd, c->d_hv_tprob, c->h_hv_tprob, nt * sizeof(float), nullptr, 0, nullptr);
    hv_launch_fwd(c, feat_in, an, nt, 1u);

    double sn = (double)std::max<uint64_t>(step_num, 1ULL);
    float inv_bc1 = (float)(1.0 / std::max(1.0 - std::pow(0.9, sn), 1e-6));
    float inv_bc2 = (float)(1.0 / std::max(1.0 - std::pow(0.999, sn), 1e-6));

    // Strictly-convex AdamW update on W[active_n, feat_dim] + b[active_n] (~0.08 ms on B70!)
    zeKernelSetArgumentValue(c->k_hv_adam2, 0, sizeof(void*), &c->d_hv_w_f32);
    zeKernelSetArgumentValue(c->k_hv_adam2, 1, sizeof(void*), &c->d_hv_w_m);
    zeKernelSetArgumentValue(c->k_hv_adam2, 2, sizeof(void*), &c->d_hv_w_v);
    zeKernelSetArgumentValue(c->k_hv_adam2, 3, sizeof(void*), &c->d_hv_w_f16);
    zeKernelSetArgumentValue(c->k_hv_adam2, 4, sizeof(void*), &c->d_hv_b_f32);
    zeKernelSetArgumentValue(c->k_hv_adam2, 5, sizeof(void*), &c->d_hv_b_m);
    zeKernelSetArgumentValue(c->k_hv_adam2, 6, sizeof(void*), &c->d_hv_b_v);
    zeKernelSetArgumentValue(c->k_hv_adam2, 7, sizeof(void*), &c->d_hv_dlogits);
    zeKernelSetArgumentValue(c->k_hv_adam2, 8, sizeof(void*), &c->d_hv_feat_norm);
    zeKernelSetArgumentValue(c->k_hv_adam2, 9, sizeof(uint32_t), &an);
    zeKernelSetArgumentValue(c->k_hv_adam2, 10, sizeof(uint32_t), &fd);
    zeKernelSetArgumentValue(c->k_hv_adam2, 11, sizeof(float), &lr);
    zeKernelSetArgumentValue(c->k_hv_adam2, 12, sizeof(float), &wd);
    zeKernelSetArgumentValue(c->k_hv_adam2, 13, sizeof(float), &inv_bc1);
    zeKernelSetArgumentValue(c->k_hv_adam2, 14, sizeof(float), &inv_bc2);
    zeKernelSetGroupSize(c->k_hv_adam2, 256, 1, 1);
    ze_group_count_t gc_a2{an, 1, 1};
    zeCommandListAppendLaunchKernel(c->imm_cmd, c->k_hv_adam2, &gc_a2, nullptr, 0, nullptr);
    if (c->l0_prof) {
        zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
        c->prof_hv_tr_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->prof_hv_tr_n += 1;
    }
}

int unispec_l0_hv_save_weights(UniSpecL0Ctx* c, uint16_t* out_w_f16, float* out_b_f32) {
    if (!c || !c->hv_ready || !out_w_f16 || !out_b_f32) return 0;
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
    size_t w_n = (size_t)HV_VOCAB_CAP * (size_t)c->hv_feat_dim;
    zeCommandListAppendMemoryCopy(c->imm_cmd, out_w_f16, c->d_hv_w_f16, w_n * sizeof(uint16_t), nullptr, 0, nullptr);
    zeCommandListAppendMemoryCopy(c->imm_cmd, out_b_f32, c->d_hv_b_f32, (size_t)HV_VOCAB_CAP * sizeof(float), nullptr, 0, nullptr);
    zeCommandListHostSynchronize(c->imm_cmd, UINT64_MAX);
    return 1;
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

int unispec_l0_hv_load_weights(UniSpecL0Ctx* c, const uint16_t* in_w_f16, const float* in_b_f32, int feat_dim) {
    if (!c || !c->hv_ready || !in_w_f16 || !in_b_f32 || feat_dim != c->hv_feat_dim) return 0;
    size_t w_n = (size_t)HV_VOCAB_CAP * (size_t)c->hv_feat_dim;
    std::vector<float> wf(w_n, 0.0f);
    for (size_t i = 0; i < w_n; ++i) wf[i] = f16_to_f32(in_w_f16[i]);
    upload_dev(c, c->d_hv_w_f16, in_w_f16, w_n * sizeof(uint16_t));
    upload_dev(c, c->d_hv_w_f32, wf.data(), w_n * sizeof(float));
    upload_dev(c, c->d_hv_b_f32, in_b_f32, (size_t)HV_VOCAB_CAP * sizeof(float));
    return 1;
}

void unispec_l0_destroy(UniSpecL0Ctx* c) {
    if (!c) return;
    if (c->l0_prof) {
        auto avg = [](double ms, uint64_t n) { return n ? (ms / (double)n) : 0.0; };
        std::fprintf(stderr,
            "[unispec-l0-prof] obs=%llu(%.2fms) prop=%llu(%.2fms) hv_pred=%llu(%.2fms) hv_tr=%llu(%.2fms) walk_alt=%llu(%.2fms) tree=%llu(%.2fms)\n",
            (unsigned long long)c->prof_obs_n, avg(c->prof_obs_ms, c->prof_obs_n),
            (unsigned long long)c->prof_prop_n, avg(c->prof_prop_ms, c->prof_prop_n),
            (unsigned long long)c->prof_hv_pred_n, avg(c->prof_hv_pred_ms, c->prof_hv_pred_n),
            (unsigned long long)c->prof_hv_tr_n, avg(c->prof_hv_tr_ms, c->prof_hv_tr_n),
            (unsigned long long)c->prof_walk_n, avg(c->prof_walk_ms, c->prof_walk_n),
            (unsigned long long)c->prof_tree_n, avg(c->prof_tree_ms, c->prof_tree_n));
    }
    if (c->queue) zeCommandQueueSynchronize(c->queue, UINT64_MAX);
    if (c->cmd_upload_adapter) zeCommandListDestroy(c->cmd_upload_adapter);
    if (c->cmd_push_ctx) zeCommandListDestroy(c->cmd_push_ctx);
    if (c->ev_adapter_done) zeEventDestroy(c->ev_adapter_done);
    if (c->ev_pool) zeEventPoolDestroy(c->ev_pool);
    for (int b = 1; b <= MAX_L0_BATCH; ++b) {
        for (int k = 1; k <= K_HORIZONS; ++k) {
            if (c->cmd_propose[b][k]) zeCommandListDestroy(c->cmd_propose[b][k]);
        }
    }
    for (int t = 1; t <= OBS_MAX_T; ++t) if (c->cmd_observe[t]) zeCommandListDestroy(c->cmd_observe[t]);
    for (int b = 1; b <= MAX_L0_BATCH; ++b) {
        for (int t = 1; t <= OBS_MAX_T; ++t) {
            if (c->cmd_observe_batch[b][t]) zeCommandListDestroy(c->cmd_observe_batch[b][t]);
        }
        for (int kc = 1; kc <= TREE_MAX_CONT; ++kc) {
            if (c->cmd_tree_rollout[b][kc]) zeCommandListDestroy(c->cmd_tree_rollout[b][kc]);
            if (c->cmd_tree_rollout_fast[b][kc]) zeCommandListDestroy(c->cmd_tree_rollout_fast[b][kc]);
        }
    }
    for (int b = 1; b <= 4; ++b) if (c->cmd_walk_alt[b]) zeCommandListDestroy(c->cmd_walk_alt[b]);
    if (c->imm_cmd) zeCommandListDestroy(c->imm_cmd);
    if (c->k_slot) zeKernelDestroy(c->k_slot);
    if (c->k_w8) zeKernelDestroy(c->k_w8);
    if (c->k_f32) zeKernelDestroy(c->k_f32);
    if (c->k_f16) zeKernelDestroy(c->k_f16);
    if (c->k_ctx_push) zeKernelDestroy(c->k_ctx_push);
    if (c->k_ctx_attn) zeKernelDestroy(c->k_ctx_attn);
    if (c->k_rms) zeKernelDestroy(c->k_rms);
    if (c->k_elem) zeKernelDestroy(c->k_elem);
    if (c->k_trie) zeKernelDestroy(c->k_trie);
    if (c->k_byte_walk) zeKernelDestroy(c->k_byte_walk);
    if (c->k_hv_norm) zeKernelDestroy(c->k_hv_norm);
    if (c->k_hv_logits) zeKernelDestroy(c->k_hv_logits);
    if (c->k_hv_topk) zeKernelDestroy(c->k_hv_topk);
    if (c->k_hv_adam2) zeKernelDestroy(c->k_hv_adam2);
    if (c->module) zeModuleDestroy(c->module);
    auto free_m = [&](void* p) { if (p) zeMemFree(c->context, p); };
    free_m(c->d_w_q8); free_m(c->d_w_scale); free_m(c->d_w_f32); free_m(c->d_byte_w_f16); free_m(c->d_adapter);
    free_m(c->d_fc1_f16); free_m(c->d_slot_ctx); free_m(c->d_slot_ctx_meta);
    free_m(c->d_e_q8); free_m(c->d_e_scale);
    free_m(c->d_trie_tok); free_m(c->d_trie_bits); free_m(c->d_edge_keys); free_m(c->d_edge_vals);
    free_m(c->d_act); free_m(c->d_slot_states); free_m(c->d_slot_ids); free_m(c->d_state_i); free_m(c->d_state_f);
    free_m(c->h_slot_ids); free_m(c->h_io_in); free_m(c->h_io_out);
    free_m(c->h_stage_adapter); free_m(c->h_stage_fc1_f16);
    free_m(c->d_hv_w_f32); free_m(c->d_hv_w_m); free_m(c->d_hv_w_v); free_m(c->d_hv_w_f16);
    free_m(c->d_hv_b_f32); free_m(c->d_hv_b_m); free_m(c->d_hv_b_v);
    free_m(c->d_hv_feat_raw); free_m(c->d_hv_feat_norm);
    free_m(c->d_hv_logits); free_m(c->d_hv_dlogits);
    free_m(c->d_hv_tslot); free_m(c->d_hv_tprob); free_m(c->d_hv_top_i); free_m(c->d_hv_top_p);
    free_m(c->h_hv_feat); free_m(c->h_hv_tslot); free_m(c->h_hv_tprob);
    free_m(c->h_hv_top_i); free_m(c->h_hv_top_p);
    if (c->queue) zeCommandQueueDestroy(c->queue);
    if (c->context) zeContextDestroy(c->context);
    delete c;
}

} // extern "C"
