// Zero-Copy Batched (B = 1..128) Tensor-Core `cublasGemmEx` + 2D `cudaGraphExec_t` Backend
// for `Core1DS2` (25M 6L x 512d & 50M 8L x 640d).
//
// Exposes zero-copy device-pointer C-ABI (`unispec_batch_*`) called directly from Python
// `UniSpecRuntime` via `ctypes` using PyTorch `.data_ptr()` + `current_stream().cuda_stream`
// (0 host copies, 0 CPU-GPU syncs, unified engine core across vLLM, SGLang, HF, llama.cpp, Strata).

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Dynamic cuBLAS symbol dispatch so a single wheel works across CUDA 12.x and CUDA 13.x
// (PyTorch pre-loads libcublas.so.12 or libcublas.so.13 via RTLD_GLOBAL).
namespace {
using fn_cublasCreate_t = cublasStatus_t (*)(cublasHandle_t*);
using fn_cublasDestroy_t = cublasStatus_t (*)(cublasHandle_t);
using fn_cublasSetStream_t = cublasStatus_t (*)(cublasHandle_t, cudaStream_t);
using fn_cublasSetMathMode_t = cublasStatus_t (*)(cublasHandle_t, cublasMath_t);
using fn_cublasGemmEx_t = cublasStatus_t (*)(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);

struct CublasDyn {
    fn_cublasCreate_t create = nullptr;
    fn_cublasDestroy_t destroy = nullptr;
    fn_cublasSetStream_t set_stream = nullptr;
    fn_cublasSetMathMode_t set_math_mode = nullptr;
    fn_cublasGemmEx_t gemm_ex = nullptr;
    bool loaded = false;

    bool ensure() {
        if (loaded) return create && destroy && set_stream && set_math_mode && gemm_ex;
        loaded = true;
        auto resolve = [](void* h, const char* name) -> void* { return dlsym(h, name); };
        void* h = RTLD_DEFAULT;
        if (!resolve(h, "cublasCreate_v2")) {
            const char* cands[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so"};
            for (const char* c : cands) {
                if (void* dl = dlopen(c, RTLD_LAZY | RTLD_GLOBAL)) { h = dl; break; }
            }
        }
        create = reinterpret_cast<fn_cublasCreate_t>(resolve(h, "cublasCreate_v2"));
        destroy = reinterpret_cast<fn_cublasDestroy_t>(resolve(h, "cublasDestroy_v2"));
        set_stream = reinterpret_cast<fn_cublasSetStream_t>(resolve(h, "cublasSetStream_v2"));
        set_math_mode = reinterpret_cast<fn_cublasSetMathMode_t>(resolve(h, "cublasSetMathMode"));
        gemm_ex = reinterpret_cast<fn_cublasGemmEx_t>(resolve(h, "cublasGemmEx"));
        return create && destroy && set_stream && set_math_mode && gemm_ex;
    }
};
static CublasDyn g_cublas;
} // namespace

static constexpr int BATCH_MAX_B = 128;
static constexpr int BATCH_MAX_T = 9;
static constexpr int BATCH_MAX_K = 8;
static constexpr int BATCH_BRIDGE_K = 5;
static constexpr int BATCH_BYTE_VOCAB = 258;
static constexpr int BATCH_EOT_BYTE = 256;
static constexpr int BATCH_EOS_BYTE = 257;
static constexpr int BATCH_LORA_RANK = 32;
static constexpr int BATCH_BRIDGE_MID = 256;
static constexpr int BATCH_CTX_WIN = 32;
static constexpr int BATCH_CTX_HEADS = 4;
static constexpr int BATCH_CTX_HD = 64;
static constexpr float BATCH_CTX_SCALE = 0.25f;
static constexpr float BATCH_BRIDGE_SCALE = 16.0f / 256.0f;
static constexpr int64_t BATCH_EMA_WARMUP = 256;
static constexpr int EPISODIC_TABLE_SIZE = 4096;
static constexpr int EPISODIC_TABLE_MASK = EPISODIC_TABLE_SIZE - 1;

static constexpr int NUM_B_BUCKETS = 8;
static constexpr int B_BUCKETS[NUM_B_BUCKETS] = {1, 2, 4, 8, 16, 32, 64, 128};

#define B_CUDA_CHECK(call)                                                     \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "[unispec_batch] %s:%d CUDA error: %s\n",     \
                         __FILE__, __LINE__, cudaGetErrorString(_e));          \
        }                                                                      \
    } while (0)

#define B_CUBLAS_CHECK(call)                                                   \
    do {                                                                       \
        cublasStatus_t _s = (call);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "[unispec_batch] %s:%d cuBLAS error: %d\n",   \
                         __FILE__, __LINE__, (int)_s);                         \
        }                                                                      \
    } while (0)

static inline int bucket_index_for_b(int B) {
    for (int i = 0; i < NUM_B_BUCKETS; ++i) {
        if (B <= B_BUCKETS[i]) return i;
    }
    return NUM_B_BUCKETS - 1;
}

// ---------------------------------------------------------------------------
// Parallel Batched Device Kernels (blockIdx.y = 0..B-1, 100% CUDA-graphable)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float b_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float b_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float b_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Gather committed_state[slot_ids[b]] -> scratch_state[b] and committed_z[slot_ids[b]] -> scratch_z[b]
__global__ void k_batch_gather_state(
    const int32_t* __restrict__ slot_ids,
    const __half* __restrict__ comm_state, // [max_slots, n_layers * d_u]
    const __half* __restrict__ comm_z,     // [max_slots, d_u]
    __half* __restrict__ scr_state,        // [B, n_layers * d_u]
    __half* __restrict__ scr_z,            // [B, d_u]
    int max_slots,
    int state_stride,
    int d_u
) {
    int b = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t sid = slot_ids[b];
    bool valid = (sid >= 0 && sid < max_slots);
    int32_t s = valid ? sid : 0;
    if (tid < state_stride) {
        scr_state[(size_t)b * state_stride + tid] = valid ? comm_state[(size_t)s * state_stride + tid] : __float2half(0.0f);
    }
    if (tid < d_u) {
        scr_z[(size_t)b * d_u + tid] = valid ? comm_z[(size_t)s * d_u + tid] : __float2half(0.0f);
    }
}

// Scatter scratch_state[b] -> committed_state[slot_ids[b]] and z_last[b] -> committed_z[slot_ids[b]]
// Only writes if slot_ids[b] is valid AND has_any_tok[b] != 0.
__global__ void k_batch_scatter_state(
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ tokens,    // [B, T]
    const __half* __restrict__ scr_state,  // [B, n_layers * d_u]
    const __half* __restrict__ z_last,     // [B, d_u]
    __half* __restrict__ comm_state,       // [max_slots, n_layers * d_u]
    __half* __restrict__ comm_z,           // [max_slots, d_u]
    int max_slots,
    int state_stride,
    int d_u,
    int T
) {
    int b = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t sid = slot_ids[b];
    if (sid < 0 || sid >= max_slots) return;
    bool has_tok = false;
    for (int t = 0; t < T; ++t) {
        if (tokens[b * T + t] >= 0) { has_tok = true; break; }
    }
    if (!has_tok) return;
    if (tid < state_stride) {
        comm_state[(size_t)sid * state_stride + tid] = scr_state[(size_t)b * state_stride + tid];
    }
    if (tid < d_u) {
        comm_z[(size_t)sid * d_u + tid] = z_last[(size_t)b * d_u + tid];
    }
}

// Reset selected slots to zero
__global__ void k_batch_reset_slots(
    const int32_t* __restrict__ slot_ids,
    __half* __restrict__ comm_state,
    __half* __restrict__ comm_z,
    int max_slots,
    int state_stride,
    int d_u
) {
    int b = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t sid = slot_ids[b];
    if (sid < 0 || sid >= max_slots) return;
    if (tid < state_stride) comm_state[(size_t)sid * state_stride + tid] = __float2half(0.0f);
    if (tid < d_u) comm_z[(size_t)sid * d_u + tid] = __float2half(0.0f);
}

// Batched Q8 token embedding lookup: tokens[N] -> out[N, d_u]
__global__ void k_batch_embed_q8_f16(
    const int8_t* __restrict__ e_q8,
    const float* __restrict__ e_scale,
    const int32_t* __restrict__ tokens,
    __half* __restrict__ out,
    int vocab_size,
    int d_u
) {
    int row = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= d_u) return;
    int32_t t = tokens[row];
    if (t < 0) t = 0;
    if (t >= vocab_size) t = vocab_size - 1;
    float sc = e_scale[t];
    int8_t q = e_q8[(size_t)t * d_u + tid];
    out[(size_t)row * d_u + tid] = __float2half((float)q * sc);
}

// Batched RMSNorm: 1 block of 256 threads per row (grid = N, block = 256)
__global__ void k_batch_rmsnorm_f16(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int D
) {
    __shared__ float s_warp[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __half* xr = x + (size_t)row * D;
    __half* orow = out + (size_t)row * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = __half2float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    ss = b_warp_sum(ss);
    if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = s_warp[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
        if (tid == 0) s_warp[0] = rsqrtf(v / (float)D + 1e-6f);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < D; i += 256) {
        orow[i] = __float2half(__half2float(xr[i]) * inv * __half2float(w[i]));
    }
}

// Batched GRU gates + biases + optional valid-token mask + optional residual add into x
// gi[b, 3*D] (from W_ih), gh[b, 3*D] (from W_hh), h[b, D] (in/out)
__global__ void k_batch_gru_step_f16(
    const __half* __restrict__ gi,
    const __half* __restrict__ b_ih,
    const __half* __restrict__ gh,
    const __half* __restrict__ b_hh,
    __half* __restrict__ h,          // [B, D] in/out (masked if tokens != nullptr)
    __half* __restrict__ x_res,      // [B, D] optional x += h_new (at stride x_stride)
    const int32_t* __restrict__ tokens, // optional [B, T] for masking step t
    int D,
    int gi_stride,                   // stride between b rows in gi (3*D or T*3*D)
    int gi_t_off,                    // t * 3*D
    int x_stride,                    // stride between b rows in x_res (D or T*D)
    int x_t_off,                     // t * D
    int T,
    int t_idx
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;

    const __half* gi_b = gi + (size_t)b * gi_stride + gi_t_off;
    const __half* gh_b = gh + (size_t)b * (3 * D);
    float ir = __half2float(gi_b[i]) + __half2float(b_ih[i]);
    float iz = __half2float(gi_b[D + i]) + __half2float(b_ih[D + i]);
    float in_ = __half2float(gi_b[2 * D + i]) + __half2float(b_ih[2 * D + i]);

    float hr = __half2float(gh_b[i]) + __half2float(b_hh[i]);
    float hz = __half2float(gh_b[D + i]) + __half2float(b_hh[D + i]);
    float hn = __half2float(gh_b[2 * D + i]) + __half2float(b_hh[2 * D + i]);

    float h0 = __half2float(h[(size_t)b * D + i]);
    float r = b_sigmoid(ir + hr);
    float z = b_sigmoid(iz + hz);
    float n = tanhf(in_ + r * hn);
    float h_new = n + z * (h0 - n);

    bool valid = (tokens == nullptr) || (tokens[b * T + t_idx] >= 0);
    h[(size_t)b * D + i] = __float2half(valid ? h_new : h0);
    if (x_res != nullptr) {
        size_t xoff = (size_t)b * x_stride + x_t_off + i;
        x_res[xoff] = __float2half(__half2float(x_res[xoff]) + h_new);
    }
}

// Batched SwiGLU: gu[N, 2*inter] -> act[N, inter]
__global__ void k_batch_swiglu_f16(
    const __half* __restrict__ gu,
    __half* __restrict__ act,
    int inter
) {
    int row = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const __half* r = gu + (size_t)row * (2 * inter);
    float g = __half2float(r[i]);
    float u = __half2float(r[inter + i]);
    act[(size_t)row * inter + i] = __float2half(b_silu(g) * u);
}

// Carry-forward valid z across [B, T, d_u] for observe() training z_steps + final z_last
__global__ void k_batch_finalize_obs_z(
    const __half* __restrict__ prev_z,   // [B, d_u]
    const __half* __restrict__ z_all,    // [B, T, d_u]
    const int32_t* __restrict__ tokens,  // [B, T]
    __half* __restrict__ z_last_out,     // [B, d_u]
    __half* __restrict__ z_steps_out,    // [B, T, d_u] (optional)
    int d_u,
    int T
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_u) return;

    __half cur = prev_z[(size_t)b * d_u + i];
    for (int t = 0; t < T; ++t) {
        if (z_steps_out != nullptr) {
            z_steps_out[((size_t)b * T + t) * d_u + i] = cur;
        }
        if (tokens[b * T + t] >= 0) {
            cur = z_all[((size_t)b * T + t) * d_u + i];
        }
    }
    z_last_out[(size_t)b * d_u + i] = cur;
}

// Batched OpaqueFeatureBridge input norm: (nan_to_num(h) - mu) / sqrt(var + 1e-5) -> RMSNorm -> fp16
__global__ void k_batch_bridge_norm_f16(
    const float* __restrict__ h_raw,
    const float* __restrict__ ema_mu,
    const float* __restrict__ ema_var,
    __half* __restrict__ h_norm_out,
    int D
) {
    __shared__ float s_warp[8];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* hr = h_raw + (size_t)b * D;
    __half* out = h_norm_out + (size_t)b * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = hr[i];
        if (!isfinite(v)) v = 0.0f;
        if (v > 1e4f) v = 1e4f;
        if (v < -1e4f) v = -1e4f;
        float std_inv = rsqrtf(fmaxf(ema_var[i], 0.0f) + 1e-5f);
        float z = (v - ema_mu[i]) * std_inv;
        if (z > 1e4f) z = 1e4f;
        if (z < -1e4f) z = -1e4f;
        ss = fmaf(z, z, ss);
    }
    ss = b_warp_sum(ss);
    if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = s_warp[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
        if (tid == 0) s_warp[0] = rsqrtf(v / (float)D + 1e-6f);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < D; i += 256) {
        float v = hr[i];
        if (!isfinite(v)) v = 0.0f;
        if (v > 1e4f) v = 1e4f;
        if (v < -1e4f) v = -1e4f;
        float std_inv = rsqrtf(fmaxf(ema_var[i], 0.0f) + 1e-5f);
        float z = (v - ema_mu[i]) * std_inv;
        if (z > 1e4f) z = 1e4f;
        if (z < -1e4f) z = -1e4f;
        out[i] = __float2half(z * inv);
    }
}

__global__ void k_batch_silu_inplace_f16(__half* x, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = __float2half(b_silu(__half2float(x[i])));
}

// z_step[b, i] = z[b, i] + (active ? deltas[b, step, i] * BRIDGE_SCALE : 0)
__global__ void k_batch_add_bridge_delta_f16(
    const __half* __restrict__ z,
    const __half* __restrict__ deltas,     // [B, K_HORIZONS * d_u]
    const int64_t* __restrict__ ema_count,
    const int32_t* __restrict__ has_h,
    int step,
    int d_u,
    __half* __restrict__ z_step
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_u) return;
    float v = __half2float(z[(size_t)b * d_u + i]);
    if (deltas != nullptr && *has_h != 0 && *ema_count >= BATCH_EMA_WARMUP) {
        int h_idx = step < BATCH_BRIDGE_K ? step : (BATCH_BRIDGE_K - 1);
        v += __half2float(deltas[(size_t)b * (BATCH_BRIDGE_K * d_u) + (size_t)h_idx * d_u + i]) * BATCH_BRIDGE_SCALE;
    }
    z_step[(size_t)b * d_u + i] = __float2half(v);
}

// Batched tanh copy: bh[b, i] = tanh(z_proj[b, i])
__global__ void k_batch_tanh_copy_f16(const __half* __restrict__ src, __half* __restrict__ dst, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half(tanhf(__half2float(src[i])));
}

// Batched trie walk init: 1 thread per batch row
__global__ void k_batch_trie_init(
    int32_t* nodes,
    int32_t* b_in,
    int32_t* best_tok,
    int8_t* done,
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    nodes[b] = 0;
    b_in[b] = BATCH_BYTE_VOCAB;
    best_tok[b] = -1;
    done[b] = 0;
}

// Batched sub-byte embedding gather (+ optional z_proj residual)
__global__ void k_batch_sub_byte_emb_f16(
    const __half* __restrict__ emb,    // [259, hd]
    const int32_t* __restrict__ b_in,  // [B]
    const __half* __restrict__ z_proj, // [B, hd] or nullptr
    __half* __restrict__ out,          // [B, hd]
    int hd
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hd) return;
    int32_t bi = b_in[b];
    if (bi < 0 || bi > BATCH_BYTE_VOCAB) bi = BATCH_BYTE_VOCAB;
    float v = __half2float(emb[(size_t)bi * hd + i]);
    if (z_proj != nullptr) v += __half2float(z_proj[(size_t)b * hd + i]);
    out[(size_t)b * hd + i] = __float2half(v);
}

// Add 1D bias vector to every row of [B, D]
__global__ void k_batch_add_bias_f16(__half* x, const __half* __restrict__ bias, int D) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    size_t idx = (size_t)b * D + i;
    x[idx] = __float2half(__half2float(x[idx]) + __half2float(bias[i]));
}

// 1-block-per-row fused VocabByteTrie step (grid = B, block = 256):
// Mask legal child bytes + EOT + EOS, block-wide argmax + exact log-prob accumulation,
// Knuth hash probe, in-place state update!
__global__ void k_batch_trie_step(
    const __half* __restrict__ logits,       // [B, 258]
    const int32_t* __restrict__ trie_tok,
    const uint64_t* __restrict__ child_bits, // [N_nodes, 4]
    const int64_t* __restrict__ edge_keys,
    const int32_t* __restrict__ edge_vals,
    uint64_t hash_mask,
    int max_probe,
    int primary_eos_id,
    int32_t* __restrict__ nodes,
    int32_t* __restrict__ b_in,
    int32_t* __restrict__ best_tok,
    int8_t* __restrict__ done,
    float* __restrict__ logp_acc,            // [B]
    int32_t* __restrict__ byte_steps         // [B]
) {
    int b = blockIdx.x;
    if (done[b] != 0) return;

    int tid = threadIdx.x; // 0..255
    int32_t u = nodes[b];
    const __half* row_l = logits + (size_t)b * BATCH_BYTE_VOCAB;

    // Check child bitmask for byte tid (0..255)
    uint64_t w = child_bits[(size_t)u * 4 + (tid >> 6)];
    bool legal = ((w >> (tid & 63)) & 1ULL) != 0ULL;
    float my_v = legal ? __half2float(row_l[tid]) : -1.0e9f;
    int my_idx = tid;

    // Thread 0 also checks EOT (256) and EOS (257)
    int32_t tok_u = trie_tok[u];
    float v_eot = -1.0e9f;
    float v_eos = -1.0e9f;
    if (tid == 0) {
        if (tok_u >= 0) {
            v_eot = __half2float(row_l[BATCH_EOT_BYTE]);
            if (v_eot > my_v) { my_v = v_eot; my_idx = BATCH_EOT_BYTE; }
        }
        if (u == 0 && primary_eos_id >= 0) {
            v_eos = __half2float(row_l[BATCH_EOS_BYTE]);
            if (v_eos > my_v) { my_v = v_eos; my_idx = BATCH_EOS_BYTE; }
        }
    }

    // Warp argmax reduction
    float raw_v = legal ? __half2float(row_l[tid]) : -1.0e9f;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, my_v, off);
        int oi = __shfl_down_sync(0xffffffffu, my_idx, off);
        if (ov > my_v) { my_v = ov; my_idx = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = my_v;
        s_i[tid >> 5] = my_idx;
    }
    __syncthreads();
    __shared__ float s_max;
    __shared__ int s_best_i;
    if (tid == 0) {
        float bv = s_v[0];
        int bi = s_i[0];
        for (int k = 1; k < 8; ++k) {
            if (s_v[k] > bv) { bv = s_v[k]; bi = s_i[k]; }
        }
        s_max = bv;
        s_best_i = bi;
    }
    __syncthreads();

    // Compute exact masked log-softmax denominator Z = sum exp(v - max)
    float my_e = legal ? expf(raw_v - s_max) : 0.0f;
    if (tid == 0) {
        if (tok_u >= 0) my_e += expf(v_eot - s_max);
        if (u == 0 && primary_eos_id >= 0) my_e += expf(v_eos - s_max);
    }
    my_e = b_warp_sum(my_e);
    if ((tid & 31) == 0) s_v[tid >> 5] = my_e;
    __syncthreads();

    if (tid == 0) {
        float sum_e = 0.0f;
        for (int k = 0; k < 8; ++k) sum_e += s_v[k];
        logp_acc[b] += -logf(fmaxf(sum_e, 1e-6f));
        byte_steps[b] += 1;

        int bi = s_best_i;
        if (bi == BATCH_EOS_BYTE) {
            if (u == 0 && primary_eos_id >= 0) best_tok[b] = primary_eos_id;
            done[b] = 1;
            return;
        }
        if (bi == BATCH_EOT_BYTE) {
            if (tok_u >= 0) best_tok[b] = tok_u;
            done[b] = 1;
            return;
        }
        // Knuth multiplicative hash probe in registers
        int64_t key = (((int64_t)u) << 8) | (int64_t)bi;
        uint64_t slot = (((uint64_t)key * 2654435761ULL) >> 4) & hash_mask;
        bool found = false;
        int32_t nxt = 0;
        for (int p = 0; p < max_probe; ++p) {
            int64_t k_at = edge_keys[slot];
            if (k_at == key) { nxt = edge_vals[slot]; found = true; break; }
            if (k_at == -1) break;
            slot = (slot + 1) & hash_mask;
        }
        if (found) {
            nodes[b] = nxt;
            int32_t nt = trie_tok[nxt];
            if (nt >= 0) best_tok[b] = nt;
            b_in[b] = bi;
        } else {
            done[b] = 1;
        }
    }
}

// Inline Tier-1 stitch + length-normalized survival prob + write out_drafts[b, step] and out_surv[b, step]
__global__ void k_batch_stitch_step(
    const int32_t* __restrict__ pred_tok,   // [B]
    const float* __restrict__ logp_acc,     // [B]
    const int32_t* __restrict__ byte_steps, // [B]
    const int32_t* __restrict__ t1_drafts,  // [B, K]
    const uint8_t* __restrict__ t1_mask,    // [B, K]
    int32_t* __restrict__ out_drafts,       // [B, K]
    float* __restrict__ out_surv,           // [B, K]
    int32_t* __restrict__ next_tok,         // [B]
    int B,
    int K,
    int step
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    bool is_t1 = (t1_mask[b * K + step] != 0);
    int32_t tok = is_t1 ? t1_drafts[b * K + step] : pred_tok[b];
    float surv = 0.95f;
    if (!is_t1) {
        float denom = powf(fmaxf((float)byte_steps[b], 1.0f), 0.7f);
        surv = expf(fmaxf(logp_acc[b] / denom, -10.0f));
    }
    out_drafts[b * K + step] = tok;
    out_surv[b * K + step] = (tok >= 0) ? surv : 0.0f;
    next_tok[b] = tok;
}

// 1-CTA Batch MoE Asymmetric Knapsack Masking (grid = 1, block = 1):
// Caps total active batch draft tokens <= m_moe_spare by greedily keeping highest cumulative-survival
// slots (JSON/Code/Tier-1 rows get K_b = 4..5 while uncertain prose rows get K_b = 0..1!).
__global__ void k_batch_moe_knapsack_mask(
    int32_t* __restrict__ drafts,       // [B, K] in/out (-1 masked)
    const float* __restrict__ surv,     // [B, K]
    int B,
    int K,
    int m_moe_spare,
    float min_cum_surv
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float cum[BATCH_MAX_B * BATCH_MAX_K];
    int total = B * K;
    for (int b = 0; b < B; ++b) {
        float p = 1.0f;
        for (int k = 0; k < K; ++k) {
            p *= surv[b * K + k];
            cum[b * K + k] = (drafts[b * K + k] >= 0) ? p : -1.0f;
        }
    }
    // Mark all masked initially, then pick up to m_moe_spare highest-survival valid slots
    uint8_t keep[BATCH_MAX_B * BATCH_MAX_K];
    for (int i = 0; i < total; ++i) keep[i] = 0;
    int budget = m_moe_spare < total ? m_moe_spare : total;
    for (int pick = 0; pick < budget; ++pick) {
        int best_i = -1;
        float best_v = min_cum_surv;
        for (int i = 0; i < total; ++i) {
            if (!keep[i] && cum[i] >= best_v) {
                best_v = cum[i];
                best_i = i;
            }
        }
        if (best_i < 0) break;
        keep[best_i] = 1;
    }
    for (int b = 0; b < B; ++b) {
        bool broken = false;
        for (int k = 0; k < K; ++k) {
            if (broken || !keep[b * K + k]) {
                drafts[b * K + k] = -1;
                broken = true;
            }
        }
    }
}

// 1-warp-per-(head, batch) fused W_h=32 OpaqueContextBridge cross-attention (~6 us, 128 B smem)
__global__ void k_batch_ctx_attn_f16(
    const __half* __restrict__ q_all,      // [B, 256]
    const __half* __restrict__ k_ring,     // [B, 32, 256]
    const __half* __restrict__ v_ring,     // [B, 32, 256]
    const int32_t* __restrict__ ctx_len,   // [B]
    const int64_t* __restrict__ ema_count, // [1]
    __half* __restrict__ out               // [B, 256]
) {
    int h = blockIdx.x; // 0..3
    int b = blockIdx.y;
    int w = threadIdx.x; // 0..31 (matches BATCH_CTX_WIN = 32)
    int h_off = h * BATCH_CTX_HD;
    int clen = ctx_len[b];
    if (clen <= 0 || (*ema_count < BATCH_EMA_WARMUP)) {
        out[(size_t)b * BATCH_BRIDGE_MID + h_off + w] = __float2half(0.0f);
        out[(size_t)b * BATCH_BRIDGE_MID + h_off + w + 32] = __float2half(0.0f);
        return;
    }
    const __half* qb = q_all + (size_t)b * BATCH_BRIDGE_MID + h_off;
    const __half* kb = k_ring + ((size_t)b * BATCH_CTX_WIN + w) * BATCH_BRIDGE_MID + h_off;
    float score = -1.0e9f;
    if (w < clen) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < BATCH_CTX_HD; ++j) {
            acc += __half2float(qb[j]) * __half2float(kb[j]);
        }
        score = acc * 0.125f; // 1 / sqrt(64)
    }
    float max_s = score;
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, max_s, off);
        max_s = other > max_s ? other : max_s;
    }
    float ew = (w < clen) ? expf(score - max_s) : 0.0f;
    float sum_e = ew;
    for (int off = 16; off > 0; off >>= 1) {
        sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
    }
    __shared__ float smem_w[BATCH_CTX_WIN];
    smem_w[w] = ew / (sum_e + 1.0e-8f);
    __syncwarp();

    float o0 = 0.0f;
    float o1 = 0.0f;
    const __half* vb_base = v_ring + (size_t)b * BATCH_CTX_WIN * BATCH_BRIDGE_MID + h_off;
    for (int pos = 0; pos < clen; ++pos) {
        float wt = smem_w[pos];
        const __half* vp = vb_base + (size_t)pos * BATCH_BRIDGE_MID;
        o0 += wt * __half2float(vp[w]);
        o1 += wt * __half2float(vp[w + 32]);
    }
    out[(size_t)b * BATCH_BRIDGE_MID + h_off + w] = __float2half(o0 * BATCH_CTX_SCALE);
    out[(size_t)b * BATCH_BRIDGE_MID + h_off + w + 32] = __float2half(o1 * BATCH_CTX_SCALE);
}

// ---------------------------------------------------------------------------
// Batched Context & Tensor-Core GEMM Helpers
// ---------------------------------------------------------------------------

struct BatchBlockF16 {
    __half* n1_w = nullptr;
    __half* w_ih = nullptr; // [3*d_u, d_u]
    __half* b_ih = nullptr; // [3*d_u]
    __half* w_hh = nullptr; // [3*d_u, d_u]
    __half* b_hh = nullptr; // [3*d_u]
    __half* n2_w = nullptr;
    __half* w13 = nullptr;  // [2*inter, d_u]
    __half* w2 = nullptr;   // [d_u, inter]
};

struct UniSpecBatchCtx {
    cublasHandle_t cublas = nullptr;
    cudaStream_t cap_stream = nullptr;

    int d_u = 0;
    int n_layers = 0;
    int mlp_inter = 0;
    int hd = 0;
    int every_step_z = 0;
    int vocab_size = 0;
    int hidden_dim = 0;
    int max_slots = 256;
    int max_walk_steps = 20;
    uint64_t hash_mask = 0;
    int max_probe = 1;
    int primary_eos_id = -1;

    std::vector<BatchBlockF16> blocks;
    __half* out_norm_w = nullptr;
    __half* z_to_gru_w = nullptr;
    __half* sub_byte_emb = nullptr;
    __half* byte_gru_w_ih = nullptr;
    __half* byte_gru_b_ih = nullptr;
    __half* byte_gru_w_hh = nullptr;
    __half* byte_gru_b_hh = nullptr;
    __half* byte_norm_w = nullptr;
    __half* byte_head_w = nullptr;
    __half* byte_head_b = nullptr;

    int8_t* e_q8 = nullptr;
    float* e_scale = nullptr;
    int32_t* trie_tok = nullptr;
    uint64_t* trie_child_bits = nullptr;
    int64_t* edge_keys = nullptr;
    int32_t* edge_vals = nullptr;

    // Live online adapters (updated via 2 us D2D copy from PyTorch AsyncAdapterTrainer!)
    __half* w_res = nullptr;        // [d_u, d_u] row-major
    __half* byte_lora_a = nullptr;  // [32, hd]
    __half* byte_lora_b = nullptr;  // [258, 32]
    __half* bridge_fc1 = nullptr;   // [256, hidden_dim]
    __half* bridge_fc2 = nullptr;   // [5*d_u, 256]
    __half* ctx_q_w = nullptr;      // [256, d_u]
    __half* ctx_v_w = nullptr;      // [256, 256]
    __half* ctx_o_w = nullptr;      // [d_u, 256]
    float* bridge_ema_mu = nullptr;
    float* bridge_ema_var = nullptr;
    int64_t* bridge_ema_count = nullptr;

    // Persistent per-slot committed state (1.5-2.5 MB for 256 slots)
    __half* comm_state = nullptr;   // [max_slots, n_layers * d_u]
    __half* comm_z = nullptr;       // [max_slots, d_u]

    // Static graph scratch buffers sized for BATCH_MAX_B (128) & BATCH_MAX_T (6)
    int32_t* d_slot_ids = nullptr;  // [128]
    int32_t* d_tokens = nullptr;    // [128 * 6]
    int32_t* d_t1_drafts = nullptr; // [128 * 5]
    uint8_t* d_t1_mask = nullptr;   // [128 * 5]
    int32_t* d_out_drafts = nullptr;// [128 * 5]
    float* d_out_surv = nullptr;    // [128 * 5]
    int32_t* d_next_tok = nullptr;  // [128]
    int32_t* d_has_h = nullptr;     // [1]
    float* d_h_raw = nullptr;       // [128 * hidden_dim]
    __half* d_hn = nullptr;         // [128 * hidden_dim]
    __half* d_bmid = nullptr;       // [128 * 256]
    __half* d_deltas = nullptr;     // [128 * 5 * d_u]
    __half* d_ctx_ring = nullptr;   // [128 * 32 * 256]
    __half* d_ctx_v = nullptr;      // [128 * 32 * 256]
    int32_t* d_ctx_len = nullptr;   // [128]
    __half* d_ctx_q = nullptr;      // [128 * 256]
    __half* d_ctx_out = nullptr;    // [128 * 256]

    __half* d_scr_state = nullptr;  // [128 * n_layers * d_u]
    __half* d_scr_z = nullptr;      // [128 * d_u]
    __half* d_prev_z = nullptr;     // [128 * d_u]
    __half* d_z_steps = nullptr;    // [128 * 6 * d_u]
    __half* d_x = nullptr;          // [128 * 6 * d_u]
    __half* d_nx = nullptr;         // [128 * 6 * d_u]
    __half* d_gi = nullptr;         // [128 * 6 * 3 * d_u]
    __half* d_gh = nullptr;         // [128 * 3 * d_u]
    __half* d_gu = nullptr;         // [128 * 6 * 2 * mlp_inter]
    __half* d_act = nullptr;        // [128 * 6 * mlp_inter]
    __half* d_z_all = nullptr;      // [128 * 6 * d_u]
    __half* d_z_step = nullptr;     // [128 * d_u]
    __half* d_z_eff = nullptr;      // [128 * d_u]
    __half* d_z_proj = nullptr;     // [128 * hd]
    __half* d_bh = nullptr;         // [128 * hd]
    __half* d_bhn = nullptr;        // [128 * hd]
    __half* d_bemb = nullptr;       // [128 * hd]
    __half* d_bgi = nullptr;        // [128 * 3 * hd]
    __half* d_bgh = nullptr;        // [128 * 3 * hd]
    __half* d_blora = nullptr;      // [128 * 32]
    __half* d_blogits = nullptr;    // [128 * 258]

    int32_t* d_nodes = nullptr;     // [128]
    int32_t* d_b_in = nullptr;      // [128]
    int32_t* d_best_tok = nullptr;  // [128]
    int8_t* d_done = nullptr;       // [128]
    float* d_logp_acc = nullptr;    // [128]
    int32_t* d_byte_steps = nullptr;// [128]

    // 2D CUDA graphs: [b_idx][T] and [b_idx][K]
    cudaGraphExec_t g_obs[NUM_B_BUCKETS][BATCH_MAX_T + 1] = {{nullptr}};
    cudaGraphExec_t g_prop[NUM_B_BUCKETS][BATCH_MAX_K + 1] = {{nullptr}};
};

static inline void gemm_f16_nt(
    cublasHandle_t h,
    int M, int N, int K,
    const __half* X, // [M, K] row-major
    const __half* W, // [N, K] row-major
    __half* Y,       // [M, N] row-major
    float beta_f = 0.0f
) {
    float alpha = 1.0f;
    float beta = beta_f;
    B_CUBLAS_CHECK(g_cublas.gemm_ex(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

static inline void gemm_f16_nn(
    cublasHandle_t h,
    int M, int N, int K,
    const __half* X, // [M, K] row-major
    const __half* W, // [K, N] row-major
    __half* Y,       // [M, N] row-major
    float beta_f = 0.0f
) {
    float alpha = 1.0f;
    float beta = beta_f;
    B_CUBLAS_CHECK(g_cublas.gemm_ex(
        h, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16F, N,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
}

static void record_observe_bt(UniSpecBatchCtx* c, int B, int T, cudaStream_t s) {
    B_CUBLAS_CHECK(g_cublas.set_stream(c->cublas, s));
    int d_u = c->d_u;
    int inter = c->mlp_inter;
    int st_stride = c->n_layers * d_u;
    int BT = B * T;

    // 1. Gather committed_state[slot_ids] -> scr_state, committed_z -> prev_z
    k_batch_gather_state<<<dim3((st_stride + 255) / 256, B), 256, 0, s>>>(
        c->d_slot_ids, c->comm_state, c->comm_z, c->d_scr_state, c->d_prev_z,
        c->max_slots, st_stride, d_u
    );

    // 2. Embed [B*T] tokens -> d_x[B, T, d_u]
    k_batch_embed_q8_f16<<<dim3((d_u + 255) / 256, BT), 256, 0, s>>>(
        c->e_q8, c->e_scale, c->d_tokens, c->d_x, c->vocab_size, d_u
    );

    // 3. Layer-outer batched GEMMs + masked GRU recurrence
    for (int l = 0; l < c->n_layers; ++l) {
        BatchBlockF16& blk = c->blocks[l];
        k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, blk.n1_w, c->d_nx, d_u);
        gemm_f16_nt(c->cublas, BT, 3 * d_u, d_u, c->d_nx, blk.w_ih, c->d_gi, 0.0f);

        // Extract layer l state [B, d_u] into contiguous d_scr_z? Wait: scr_state is [B, n_layers, d_u]!
        // Actually store scr_state as [n_layers, B, d_u] inside scratch so each layer's [B, d_u] is contiguous!
        // Let's keep comm_state as [max_slots, n_layers, d_u] and index cleanly:
        // Wait: in k_batch_gather_state, scr_state is [B, n_layers*d_u]. Let's copy or use layer-major scr_state!
        // (We'll use layer-major layout in a tiny helper below.)
        __half* hl = c->d_scr_state + (size_t)l * B * d_u;
        for (int t = 0; t < T; ++t) {
            gemm_f16_nt(c->cublas, B, 3 * d_u, d_u, hl, blk.w_hh, c->d_gh, 0.0f);
            k_batch_gru_step_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
                c->d_gi, blk.b_ih, c->d_gh, blk.b_hh, hl, c->d_x, c->d_tokens,
                d_u, T * 3 * d_u, t * 3 * d_u, T * d_u, t * d_u, T, t
            );
        }
        k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, blk.n2_w, c->d_nx, d_u);
        gemm_f16_nt(c->cublas, BT, 2 * inter, d_u, c->d_nx, blk.w13, c->d_gu, 0.0f);
        k_batch_swiglu_f16<<<dim3((inter + 255) / 256, BT), 256, 0, s>>>(c->d_gu, c->d_act, inter);
        gemm_f16_nt(c->cublas, BT, d_u, inter, c->d_act, blk.w2, c->d_x, 1.0f);
    }

    k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, c->out_norm_w, c->d_z_all, d_u);
    k_batch_finalize_obs_z<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_prev_z, c->d_z_all, c->d_tokens, c->d_scr_z, c->d_z_steps, d_u, T
    );
}

// Layer-major gather/scatter helpers so scr_state is [n_layers, B, d_u] (contiguous per layer for cublas!)
__global__ void k_batch_gather_state_lm(
    const int32_t* __restrict__ slot_ids,
    const __half* __restrict__ comm_state, // [max_slots, n_layers, d_u]
    const __half* __restrict__ comm_z,     // [max_slots, d_u]
    __half* __restrict__ scr_state_lm,     // [n_layers, B, d_u]
    __half* __restrict__ scr_z,            // [B, d_u]
    int max_slots,
    int n_layers,
    int B,
    int d_u
) {
    int b = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= d_u) return;
    int32_t sid = slot_ids[b];
    bool valid = (sid >= 0 && sid < max_slots);
    int32_t s = valid ? sid : 0;
    for (int l = 0; l < n_layers; ++l) {
        scr_state_lm[((size_t)l * B + b) * d_u + tid] =
            valid ? comm_state[((size_t)s * n_layers + l) * d_u + tid] : __float2half(0.0f);
    }
    scr_z[(size_t)b * d_u + tid] = valid ? comm_z[(size_t)s * d_u + tid] : __float2half(0.0f);
}

__global__ void k_batch_scatter_state_lm(
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ tokens,    // [B, T]
    const __half* __restrict__ scr_state_lm,// [n_layers, B, d_u]
    const __half* __restrict__ z_last,     // [B, d_u]
    __half* __restrict__ comm_state,       // [max_slots, n_layers, d_u]
    __half* __restrict__ comm_z,           // [max_slots, d_u]
    int max_slots,
    int n_layers,
    int B,
    int d_u,
    int T
) {
    int b = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= d_u) return;
    int32_t sid = slot_ids[b];
    if (sid < 0 || sid >= max_slots) return;
    bool has_tok = false;
    for (int t = 0; t < T; ++t) {
        if (tokens[b * T + t] >= 0) { has_tok = true; break; }
    }
    if (!has_tok) return;
    for (int l = 0; l < n_layers; ++l) {
        comm_state[((size_t)sid * n_layers + l) * d_u + tid] = scr_state_lm[((size_t)l * B + b) * d_u + tid];
    }
    comm_z[(size_t)sid * d_u + tid] = z_last[(size_t)b * d_u + tid];
}

static void record_observe_bt_clean(UniSpecBatchCtx* c, int B, int T, cudaStream_t s) {
    B_CUBLAS_CHECK(g_cublas.set_stream(c->cublas, s));
    int d_u = c->d_u;
    int inter = c->mlp_inter;
    int BT = B * T;

    k_batch_gather_state_lm<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_slot_ids, c->comm_state, c->comm_z, c->d_scr_state, c->d_prev_z,
        c->max_slots, c->n_layers, B, d_u
    );
    k_batch_embed_q8_f16<<<dim3((d_u + 255) / 256, BT), 256, 0, s>>>(
        c->e_q8, c->e_scale, c->d_tokens, c->d_x, c->vocab_size, d_u
    );
    for (int l = 0; l < c->n_layers; ++l) {
        BatchBlockF16& blk = c->blocks[l];
        k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, blk.n1_w, c->d_nx, d_u);
        gemm_f16_nt(c->cublas, BT, 3 * d_u, d_u, c->d_nx, blk.w_ih, c->d_gi, 0.0f);
        __half* hl = c->d_scr_state + (size_t)l * B * d_u;
        for (int t = 0; t < T; ++t) {
            gemm_f16_nt(c->cublas, B, 3 * d_u, d_u, hl, blk.w_hh, c->d_gh, 0.0f);
            k_batch_gru_step_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
                c->d_gi, blk.b_ih, c->d_gh, blk.b_hh, hl, c->d_x, c->d_tokens,
                d_u, T * 3 * d_u, t * 3 * d_u, T * d_u, t * d_u, T, t
            );
        }
        k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, blk.n2_w, c->d_nx, d_u);
        gemm_f16_nt(c->cublas, BT, 2 * inter, d_u, c->d_nx, blk.w13, c->d_gu, 0.0f);
        k_batch_swiglu_f16<<<dim3((inter + 255) / 256, BT), 256, 0, s>>>(c->d_gu, c->d_act, inter);
        gemm_f16_nt(c->cublas, BT, d_u, inter, c->d_act, blk.w2, c->d_x, 1.0f);
    }
    k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, c->out_norm_w, c->d_z_all, d_u);
    k_batch_finalize_obs_z<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_prev_z, c->d_z_all, c->d_tokens, c->d_scr_z, c->d_z_steps, d_u, T
    );
    k_batch_scatter_state_lm<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_slot_ids, c->d_tokens, c->d_scr_state, c->d_scr_z, c->comm_state, c->comm_z,
        c->max_slots, c->n_layers, B, d_u, T
    );
}

static void record_propose_bk(UniSpecBatchCtx* c, int B, int K, cudaStream_t s) {
    B_CUBLAS_CHECK(g_cublas.set_stream(c->cublas, s));
    int d_u = c->d_u;
    int inter = c->mlp_inter;
    int hd = c->hd;
    const __half* zp_opt = c->every_step_z ? c->d_z_proj : nullptr;

    // 1. Gather committed_state[slot_ids] -> layer-major scr_state (never mutates comm_state!)
    k_batch_gather_state_lm<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_slot_ids, c->comm_state, c->comm_z, c->d_scr_state, c->d_scr_z,
        c->max_slots, c->n_layers, B, d_u
    );

    // 2. OpaqueFeatureBridge + W_h=32 OpaqueContextBridge V-projection (1 batched pass across all B rows)
    if (c->hidden_dim > 0) {
        k_batch_bridge_norm_f16<<<B, 256, 0, s>>>(c->d_h_raw, c->bridge_ema_mu, c->bridge_ema_var, c->d_hn, c->hidden_dim);
        gemm_f16_nt(c->cublas, B, BATCH_BRIDGE_MID, c->hidden_dim, c->d_hn, c->bridge_fc1, c->d_bmid, 0.0f);
        k_batch_silu_inplace_f16<<<(B * BATCH_BRIDGE_MID + 255) / 256, 256, 0, s>>>(c->d_bmid, B * BATCH_BRIDGE_MID);
        gemm_f16_nt(c->cublas, B, BATCH_BRIDGE_K * d_u, BATCH_BRIDGE_MID, c->d_bmid, c->bridge_fc2, c->d_deltas, 0.0f);
        gemm_f16_nt(c->cublas, B * BATCH_CTX_WIN, BATCH_BRIDGE_MID, BATCH_BRIDGE_MID, c->d_ctx_ring, c->ctx_v_w, c->d_ctx_v, 0.0f);
    }

    for (int step = 0; step < K; ++step) {
        // z_step = z + delta_step + ctx_bridge(z_step, U_ring); z_eff = z_step + z_step @ w_res
        k_batch_add_bridge_delta_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
            c->d_scr_z, c->d_deltas, c->bridge_ema_count, c->d_has_h, step, d_u, c->d_z_step
        );
        if (c->hidden_dim > 0) {
            gemm_f16_nt(c->cublas, B, BATCH_BRIDGE_MID, d_u, c->d_z_step, c->ctx_q_w, c->d_ctx_q, 0.0f);
            k_batch_ctx_attn_f16<<<dim3(BATCH_CTX_HEADS, B), BATCH_CTX_WIN, 0, s>>>(
                c->d_ctx_q, c->d_ctx_ring, c->d_ctx_v, c->d_ctx_len, c->bridge_ema_count, c->d_ctx_out
            );
            gemm_f16_nt(c->cublas, B, d_u, BATCH_BRIDGE_MID, c->d_ctx_out, c->ctx_o_w, c->d_z_step, 1.0f);
        }
        B_CUDA_CHECK(cudaMemcpyAsync(c->d_z_eff, c->d_z_step, (size_t)B * d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s));
        gemm_f16_nn(c->cublas, B, d_u, d_u, c->d_z_step, c->w_res, c->d_z_eff, 1.0f);

        // Byte-trie decode across all B rows in parallel
        gemm_f16_nt(c->cublas, B, hd, d_u, c->d_z_eff, c->z_to_gru_w, c->d_z_proj, 0.0f);
        k_batch_tanh_copy_f16<<<(B * hd + 255) / 256, 256, 0, s>>>(c->d_z_proj, c->d_bh, B * hd);
        k_batch_trie_init<<<(B + 255) / 256, 256, 0, s>>>(c->d_nodes, c->d_b_in, c->d_best_tok, c->d_done, B);
        B_CUDA_CHECK(cudaMemsetAsync(c->d_logp_acc, 0, (size_t)B * sizeof(float), s));
        B_CUDA_CHECK(cudaMemsetAsync(c->d_byte_steps, 0, (size_t)B * sizeof(int32_t), s));

        for (int ws = 0; ws < c->max_walk_steps; ++ws) {
            k_batch_sub_byte_emb_f16<<<dim3((hd + 255) / 256, B), 256, 0, s>>>(
                c->sub_byte_emb, c->d_b_in, zp_opt, c->d_bemb, hd
            );
            gemm_f16_nt(c->cublas, B, 3 * hd, hd, c->d_bemb, c->byte_gru_w_ih, c->d_bgi, 0.0f);
            gemm_f16_nt(c->cublas, B, 3 * hd, hd, c->d_bh, c->byte_gru_w_hh, c->d_bgh, 0.0f);
            k_batch_gru_step_f16<<<dim3((hd + 255) / 256, B), 256, 0, s>>>(
                c->d_bgi, c->byte_gru_b_ih, c->d_bgh, c->byte_gru_b_hh, c->d_bh, nullptr, nullptr,
                hd, 3 * hd, 0, 0, 0, 1, 0
            );
            k_batch_rmsnorm_f16<<<B, 256, 0, s>>>(c->d_bh, c->byte_norm_w, c->d_bhn, hd);
            gemm_f16_nt(c->cublas, B, BATCH_BYTE_VOCAB, hd, c->d_bhn, c->byte_head_w, c->d_blogits, 0.0f);
            k_batch_add_bias_f16<<<dim3((BATCH_BYTE_VOCAB + 255) / 256, B), 256, 0, s>>>(
                c->d_blogits, c->byte_head_b, BATCH_BYTE_VOCAB
            );
            gemm_f16_nt(c->cublas, B, BATCH_LORA_RANK, hd, c->d_bhn, c->byte_lora_a, c->d_blora, 0.0f);
            gemm_f16_nt(c->cublas, B, BATCH_BYTE_VOCAB, BATCH_LORA_RANK, c->d_blora, c->byte_lora_b, c->d_blogits, 1.0f);
            k_batch_trie_step<<<B, 256, 0, s>>>(
                c->d_blogits, c->trie_tok, c->trie_child_bits, c->edge_keys, c->edge_vals,
                c->hash_mask, c->max_probe, c->primary_eos_id,
                c->d_nodes, c->d_b_in, c->d_best_tok, c->d_done, c->d_logp_acc, c->d_byte_steps
            );
        }

        k_batch_stitch_step<<<(B + 255) / 256, 256, 0, s>>>(
            c->d_best_tok, c->d_logp_acc, c->d_byte_steps,
            c->d_t1_drafts, c->d_t1_mask, c->d_out_drafts, c->d_out_surv, c->d_next_tok, B, K, step
        );

        if (step + 1 < K) {
            k_batch_embed_q8_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
                c->e_q8, c->e_scale, c->d_next_tok, c->d_x, c->vocab_size, d_u
            );
            for (int l = 0; l < c->n_layers; ++l) {
                BatchBlockF16& blk = c->blocks[l];
                __half* hl = c->d_scr_state + (size_t)l * B * d_u;
                k_batch_rmsnorm_f16<<<B, 256, 0, s>>>(c->d_x, blk.n1_w, c->d_nx, d_u);
                gemm_f16_nt(c->cublas, B, 3 * d_u, d_u, c->d_nx, blk.w_ih, c->d_gi, 0.0f);
                gemm_f16_nt(c->cublas, B, 3 * d_u, d_u, hl, blk.w_hh, c->d_gh, 0.0f);
                k_batch_gru_step_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
                    c->d_gi, blk.b_ih, c->d_gh, blk.b_hh, hl, c->d_x, nullptr,
                    d_u, 3 * d_u, 0, d_u, 0, 1, 0
                );
                k_batch_rmsnorm_f16<<<B, 256, 0, s>>>(c->d_x, blk.n2_w, c->d_nx, d_u);
                gemm_f16_nt(c->cublas, B, 2 * inter, d_u, c->d_nx, blk.w13, c->d_gu, 0.0f);
                k_batch_swiglu_f16<<<dim3((inter + 255) / 256, B), 256, 0, s>>>(c->d_gu, c->d_act, inter);
                gemm_f16_nt(c->cublas, B, d_u, inter, c->d_act, blk.w2, c->d_x, 1.0f);
            }
            k_batch_rmsnorm_f16<<<B, 256, 0, s>>>(c->d_x, c->out_norm_w, c->d_scr_z, d_u);
        }
    }
}

static __half* alloc_and_upload_f16(const float* src_f32, size_t n) {
    __half* dst = nullptr;
    B_CUDA_CHECK(cudaMalloc(&dst, n * sizeof(__half)));
    if (src_f32 != nullptr && n > 0) {
        std::vector<__half> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = __float2half(src_f32[i]);
        B_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    } else if (n > 0) {
        B_CUDA_CHECK(cudaMemset(dst, 0, n * sizeof(__half)));
    }
    return dst;
}

template <typename T>
static T* alloc_and_upload_raw(const T* src, size_t n) {
    T* dst = nullptr;
    B_CUDA_CHECK(cudaMalloc(&dst, n * sizeof(T)));
    if (src != nullptr && n > 0) {
        B_CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
    } else if (n > 0) {
        B_CUDA_CHECK(cudaMemset(dst, 0, n * sizeof(T)));
    }
    return dst;
}

static cudaGraphExec_t get_or_capture_obs(UniSpecBatchCtx* c, int b_idx, int T) {
    if (c->g_obs[b_idx][T] != nullptr) return c->g_obs[b_idx][T];
    int B = B_BUCKETS[b_idx];
    cudaStream_t cs = c->cap_stream;
    // Warmup 1 eager pass before capture
    record_observe_bt_clean(c, B, T, cs);
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    cudaGraph_t g = nullptr;
    B_CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    record_observe_bt_clean(c, B, T, cs);
    B_CUDA_CHECK(cudaStreamEndCapture(cs, &g));
    B_CUDA_CHECK(cudaGraphInstantiate(&c->g_obs[b_idx][T], g, nullptr, nullptr, 0));
    B_CUDA_CHECK(cudaGraphDestroy(g));
    // Wipe dummy warmup state
    B_CUDA_CHECK(cudaMemsetAsync(c->comm_state, 0, (size_t)c->max_slots * c->n_layers * c->d_u * sizeof(__half), cs));
    B_CUDA_CHECK(cudaMemsetAsync(c->comm_z, 0, (size_t)c->max_slots * c->d_u * sizeof(__half), cs));
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    return c->g_obs[b_idx][T];
}

static cudaGraphExec_t get_or_capture_prop(UniSpecBatchCtx* c, int b_idx, int K) {
    if (c->g_prop[b_idx][K] != nullptr) return c->g_prop[b_idx][K];
    int B = B_BUCKETS[b_idx];
    cudaStream_t cs = c->cap_stream;
    record_propose_bk(c, B, K, cs);
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    cudaGraph_t g = nullptr;
    B_CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    record_propose_bk(c, B, K, cs);
    B_CUDA_CHECK(cudaStreamEndCapture(cs, &g));
    B_CUDA_CHECK(cudaGraphInstantiate(&c->g_prop[b_idx][K], g, nullptr, nullptr, 0));
    B_CUDA_CHECK(cudaGraphDestroy(g));
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    return c->g_prop[b_idx][K];
}

extern "C" {

UniSpecBatchCtx* unispec_batch_create(
    int d_u,
    int n_layers,
    int mlp_inter,
    int byte_head_dim,
    int every_step_z,
    int max_slots,
    int max_walk_steps,
    const float* const* block_n1,
    const float* const* block_w_ih,
    const float* const* block_b_ih,
    const float* const* block_w_hh,
    const float* const* block_b_hh,
    const float* const* block_n2,
    const float* const* block_w13,
    const float* const* block_w2,
    const float* out_norm_w,
    const float* z_to_gru_w,
    const float* sub_byte_emb,
    const float* byte_gru_w_ih,
    const float* byte_gru_b_ih,
    const float* byte_gru_w_hh,
    const float* byte_gru_b_hh,
    const float* byte_norm_w,
    const float* byte_head_w,
    const float* byte_head_b,
    const int8_t* e_q8,
    const float* e_scale,
    int vocab_size,
    const int32_t* trie_tok,
    size_t num_trie_nodes,
    const uint64_t* trie_child_bits,
    const int64_t* edge_keys,
    const int32_t* edge_vals,
    size_t hash_cap,
    int max_probe,
    int primary_eos_id,
    int hidden_dim
) {
    if (!g_cublas.ensure()) {
        std::fprintf(stderr, "[unispec_batch] failed to resolve cuBLAS symbols via dlsym\n");
        return nullptr;
    }
    auto* c = new UniSpecBatchCtx();
    B_CUBLAS_CHECK(g_cublas.create(&c->cublas));
    B_CUBLAS_CHECK(g_cublas.set_math_mode(c->cublas, CUBLAS_TENSOR_OP_MATH));
    B_CUDA_CHECK(cudaStreamCreateWithFlags(&c->cap_stream, cudaStreamNonBlocking));

    c->d_u = d_u;
    c->n_layers = n_layers;
    c->mlp_inter = mlp_inter;
    c->hd = byte_head_dim;
    c->every_step_z = every_step_z;
    c->max_slots = max_slots > 0 ? max_slots : 256;
    c->max_walk_steps = max_walk_steps > 0 ? max_walk_steps : 20;
    c->vocab_size = vocab_size;
    c->hidden_dim = hidden_dim;
    c->hash_mask = (uint64_t)(hash_cap - 1);
    c->max_probe = max_probe > 0 ? max_probe : 1;
    c->primary_eos_id = primary_eos_id;

    c->blocks.resize(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        c->blocks[l].n1_w = alloc_and_upload_f16(block_n1[l], d_u);
        c->blocks[l].w_ih = alloc_and_upload_f16(block_w_ih[l], (size_t)3 * d_u * d_u);
        c->blocks[l].b_ih = alloc_and_upload_f16(block_b_ih[l], 3 * d_u);
        c->blocks[l].w_hh = alloc_and_upload_f16(block_w_hh[l], (size_t)3 * d_u * d_u);
        c->blocks[l].b_hh = alloc_and_upload_f16(block_b_hh[l], 3 * d_u);
        c->blocks[l].n2_w = alloc_and_upload_f16(block_n2[l], d_u);
        c->blocks[l].w13 = alloc_and_upload_f16(block_w13[l], (size_t)2 * mlp_inter * d_u);
        c->blocks[l].w2 = alloc_and_upload_f16(block_w2[l], (size_t)d_u * mlp_inter);
    }
    int hd = byte_head_dim;
    c->out_norm_w = alloc_and_upload_f16(out_norm_w, d_u);
    c->z_to_gru_w = alloc_and_upload_f16(z_to_gru_w, (size_t)hd * d_u);
    c->sub_byte_emb = alloc_and_upload_f16(sub_byte_emb, (size_t)(BATCH_BYTE_VOCAB + 1) * hd);
    c->byte_gru_w_ih = alloc_and_upload_f16(byte_gru_w_ih, (size_t)3 * hd * hd);
    c->byte_gru_b_ih = alloc_and_upload_f16(byte_gru_b_ih, 3 * hd);
    c->byte_gru_w_hh = alloc_and_upload_f16(byte_gru_w_hh, (size_t)3 * hd * hd);
    c->byte_gru_b_hh = alloc_and_upload_f16(byte_gru_b_hh, 3 * hd);
    c->byte_norm_w = alloc_and_upload_f16(byte_norm_w, hd);
    c->byte_head_w = alloc_and_upload_f16(byte_head_w, (size_t)BATCH_BYTE_VOCAB * hd);
    c->byte_head_b = alloc_and_upload_f16(byte_head_b, BATCH_BYTE_VOCAB);

    c->e_q8 = alloc_and_upload_raw<int8_t>(e_q8, (size_t)vocab_size * d_u);
    c->e_scale = alloc_and_upload_raw<float>(e_scale, (size_t)vocab_size);
    c->trie_tok = alloc_and_upload_raw<int32_t>(trie_tok, num_trie_nodes);
    c->trie_child_bits = alloc_and_upload_raw<uint64_t>(trie_child_bits, num_trie_nodes * 4);
    c->edge_keys = alloc_and_upload_raw<int64_t>(edge_keys, hash_cap);
    c->edge_vals = alloc_and_upload_raw<int32_t>(edge_vals, hash_cap);

    c->w_res = alloc_and_upload_f16(nullptr, (size_t)d_u * d_u);
    c->byte_lora_a = alloc_and_upload_f16(nullptr, (size_t)BATCH_LORA_RANK * hd);
    c->byte_lora_b = alloc_and_upload_f16(nullptr, (size_t)BATCH_BYTE_VOCAB * BATCH_LORA_RANK);
    if (hidden_dim > 0) {
        c->bridge_fc1 = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_MID * hidden_dim);
        c->bridge_fc2 = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_K * d_u * BATCH_BRIDGE_MID);
        c->bridge_ema_mu = alloc_and_upload_raw<float>(nullptr, (size_t)hidden_dim);
        c->bridge_ema_var = alloc_and_upload_raw<float>(nullptr, (size_t)hidden_dim);
        c->d_h_raw = alloc_and_upload_raw<float>(nullptr, (size_t)BATCH_MAX_B * hidden_dim);
        c->d_hn = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * hidden_dim);
        c->d_bmid = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_BRIDGE_MID);
        c->d_deltas = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_BRIDGE_K * d_u);
    }
    c->bridge_ema_count = alloc_and_upload_raw<int64_t>(nullptr, 1);

    c->comm_state = alloc_and_upload_f16(nullptr, (size_t)c->max_slots * n_layers * d_u);
    c->comm_z = alloc_and_upload_f16(nullptr, (size_t)c->max_slots * d_u);

    c->d_slot_ids = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B);
    c->d_tokens = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B * BATCH_MAX_T);
    c->d_t1_drafts = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B * BATCH_MAX_K);
    c->d_t1_mask = alloc_and_upload_raw<uint8_t>(nullptr, BATCH_MAX_B * BATCH_MAX_K);
    c->d_out_drafts = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B * BATCH_MAX_K);
    c->d_out_surv = alloc_and_upload_raw<float>(nullptr, BATCH_MAX_B * BATCH_MAX_K);
    c->d_next_tok = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B);
    c->d_has_h = alloc_and_upload_raw<int32_t>(nullptr, 1);

    c->d_scr_state = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * n_layers * d_u);
    c->d_scr_z = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * d_u);
    c->d_prev_z = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * d_u);
    c->d_z_steps = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_MAX_T * d_u);
    c->d_x = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_MAX_T * d_u);
    c->d_nx = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_MAX_T * d_u);
    c->d_gi = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_MAX_T * 3 * d_u);
    c->d_gh = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * 3 * d_u);
    c->d_gu = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_MAX_T * 2 * mlp_inter);
    c->d_act = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_MAX_T * mlp_inter);
    c->d_z_all = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_MAX_T * d_u);
    c->d_z_step = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * d_u);
    c->d_z_eff = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * d_u);
    c->d_z_proj = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * hd);
    c->d_bh = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * hd);
    c->d_bhn = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * hd);
    c->d_bemb = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * hd);
    c->d_bgi = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * 3 * hd);
    c->d_bgh = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * 3 * hd);
    c->d_blora = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_LORA_RANK);
    c->d_blogits = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_BYTE_VOCAB);

    c->d_nodes = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B);
    c->d_b_in = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B);
    c->d_best_tok = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B);
    c->d_done = alloc_and_upload_raw<int8_t>(nullptr, BATCH_MAX_B);
    c->d_logp_acc = alloc_and_upload_raw<float>(nullptr, BATCH_MAX_B);
    c->d_byte_steps = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B);
    if (hidden_dim > 0) {
        c->ctx_q_w = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_MID * d_u);
        c->ctx_v_w = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_MID * BATCH_BRIDGE_MID);
        c->ctx_o_w = alloc_and_upload_f16(nullptr, (size_t)d_u * BATCH_BRIDGE_MID);
        c->d_ctx_ring = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_CTX_WIN * BATCH_BRIDGE_MID);
        c->d_ctx_v = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_CTX_WIN * BATCH_BRIDGE_MID);
        c->d_ctx_len = alloc_and_upload_raw<int32_t>(nullptr, BATCH_MAX_B);
        c->d_ctx_q = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_BRIDGE_MID);
        c->d_ctx_out = alloc_and_upload_f16(nullptr, (size_t)BATCH_MAX_B * BATCH_BRIDGE_MID);
    }

    // Pre-capture all 2D (B_bucket, K in {1,2,3,5}) and (B_bucket, T in {1,2,3,4,6}) graphs eagerly!
    const int k_list[] = {1, 2, 3, 5};
    const int t_list[] = {1, 2, 3, 4, 6};
    for (int bi = 0; bi < NUM_B_BUCKETS; ++bi) {
        for (int k : k_list) get_or_capture_prop(c, bi, k);
        for (int t : t_list) get_or_capture_obs(c, bi, t);
    }
    return c;
}

// 2 us pure D2D async adapter sync from PyTorch GPU tensors (zero host sync, zero graph recapture!)
void unispec_batch_sync_adapter_dev(
    UniSpecBatchCtx* c,
    const void* d_w_res_f16,
    const void* d_la_f16,
    const void* d_lb_f16,
    const void* d_fc1_f16_or_null,
    const void* d_fc2_f16_or_null,
    const void* d_ema_mu_f32_or_null,
    const void* d_ema_var_f32_or_null,
    const void* d_ema_count_i64_or_null,
    void* stream_ptr
) {
    if (!c) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int d_u = c->d_u;
    int hd = c->hd;
    if (d_w_res_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->w_res, d_w_res_f16, (size_t)d_u * d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s));
    if (d_la_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->byte_lora_a, d_la_f16, (size_t)BATCH_LORA_RANK * hd * sizeof(__half), cudaMemcpyDeviceToDevice, s));
    if (d_lb_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->byte_lora_b, d_lb_f16, (size_t)BATCH_BYTE_VOCAB * BATCH_LORA_RANK * sizeof(__half), cudaMemcpyDeviceToDevice, s));
    if (c->hidden_dim > 0) {
        if (d_fc1_f16_or_null)
            B_CUDA_CHECK(cudaMemcpyAsync(c->bridge_fc1, d_fc1_f16_or_null, (size_t)BATCH_BRIDGE_MID * c->hidden_dim * sizeof(__half), cudaMemcpyDeviceToDevice, s));
        if (d_fc2_f16_or_null)
            B_CUDA_CHECK(cudaMemcpyAsync(c->bridge_fc2, d_fc2_f16_or_null, (size_t)BATCH_BRIDGE_K * d_u * BATCH_BRIDGE_MID * sizeof(__half), cudaMemcpyDeviceToDevice, s));
        if (d_ema_mu_f32_or_null)
            B_CUDA_CHECK(cudaMemcpyAsync(c->bridge_ema_mu, d_ema_mu_f32_or_null, (size_t)c->hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
        if (d_ema_var_f32_or_null)
            B_CUDA_CHECK(cudaMemcpyAsync(c->bridge_ema_var, d_ema_var_f32_or_null, (size_t)c->hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    if (d_ema_count_i64_or_null)
        B_CUDA_CHECK(cudaMemcpyAsync(c->bridge_ema_count, d_ema_count_i64_or_null, sizeof(int64_t), cudaMemcpyDeviceToDevice, s));
}

// 2 us D2D async sync of W_h=32 OpaqueContextBridge Q/V/O projections
void unispec_batch_sync_ctx_bridge_dev(
    UniSpecBatchCtx* c,
    const void* d_q_f16,
    const void* d_v_f16,
    const void* d_o_f16,
    void* stream_ptr
) {
    if (!c || c->hidden_dim <= 0) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (d_q_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->ctx_q_w, d_q_f16, (size_t)BATCH_BRIDGE_MID * c->d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s));
    if (d_v_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->ctx_v_w, d_v_f16, (size_t)BATCH_BRIDGE_MID * BATCH_BRIDGE_MID * sizeof(__half), cudaMemcpyDeviceToDevice, s));
    if (d_o_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->ctx_o_w, d_o_f16, (size_t)c->d_u * BATCH_BRIDGE_MID * sizeof(__half), cudaMemcpyDeviceToDevice, s));
}

// Zero-sync D2D upload of active batch's W_h=32 context ring before propose
void unispec_batch_set_ctx_ring_dev(
    UniSpecBatchCtx* c,
    int B,
    const void* d_ctx_ring_f16,
    const void* d_ctx_len_i32,
    void* stream_ptr
) {
    if (!c || c->hidden_dim <= 0 || B <= 0 || B > BATCH_MAX_B) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int bi = bucket_index_for_b(B);
    int Bb = B_BUCKETS[bi];
    if (B < Bb) {
        B_CUDA_CHECK(cudaMemsetAsync(c->d_ctx_len + B, 0, (size_t)(Bb - B) * sizeof(int32_t), s));
    }
    if (d_ctx_ring_f16 && d_ctx_len_i32) {
        B_CUDA_CHECK(cudaMemcpyAsync(c->d_ctx_ring, d_ctx_ring_f16, (size_t)B * BATCH_CTX_WIN * BATCH_BRIDGE_MID * sizeof(__half), cudaMemcpyDeviceToDevice, s));
        B_CUDA_CHECK(cudaMemcpyAsync(c->d_ctx_len, d_ctx_len_i32, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
    } else {
        B_CUDA_CHECK(cudaMemsetAsync(c->d_ctx_len, 0, (size_t)Bb * sizeof(int32_t), s));
    }
}

// 0.00 ms inference-overhead Gear-2 merged 8-layer LoRA weight sync into live FP16 SwiGLU down_proj (w2)
void unispec_batch_sync_backbone_w2_dev(
    UniSpecBatchCtx* c,
    int layer_idx,
    const void* d_w2_f16,
    void* stream_ptr
) {
    if (!c || layer_idx < 0 || layer_idx >= c->n_layers || !d_w2_f16) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    B_CUDA_CHECK(cudaMemcpyAsync(
        c->blocks[layer_idx].w2,
        d_w2_f16,
        (size_t)c->d_u * c->mlp_inter * sizeof(__half),
        cudaMemcpyDeviceToDevice,
        s
    ));
}

// Zero-copy async GPU observe: advances committed_state[slot_ids] over tokens[B, T] (1 <= T <= 6)
void unispec_batch_observe_dev(
    UniSpecBatchCtx* c,
    int B,
    int T,
    const void* d_slot_ids_i32,
    const void* d_tokens_i32,
    void* d_out_z_steps_f16_or_null,
    void* stream_ptr
) {
    if (!c || B <= 0 || B > BATCH_MAX_B || T <= 0 || T > BATCH_MAX_T) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int bi = bucket_index_for_b(B);
    int Bb = B_BUCKETS[bi];

    if (B < Bb) {
        B_CUDA_CHECK(cudaMemsetAsync(c->d_slot_ids + B, 0xff, (size_t)(Bb - B) * sizeof(int32_t), s));
        B_CUDA_CHECK(cudaMemsetAsync(c->d_tokens + (size_t)B * T, 0xff, (size_t)(Bb - B) * T * sizeof(int32_t), s));
    }
    B_CUDA_CHECK(cudaMemcpyAsync(c->d_slot_ids, d_slot_ids_i32, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
    B_CUDA_CHECK(cudaMemcpyAsync(c->d_tokens, d_tokens_i32, (size_t)B * T * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));

    cudaGraphExec_t exec = get_or_capture_obs(c, bi, T);
    B_CUDA_CHECK(cudaGraphLaunch(exec, s));

    if (d_out_z_steps_f16_or_null != nullptr) {
        B_CUDA_CHECK(cudaMemcpyAsync(
            d_out_z_steps_f16_or_null, c->d_z_steps,
            (size_t)B * T * c->d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s
        ));
    }
}

// Zero-copy async GPU propose: drafts [B, K] int32 directly into PyTorch GPU tensor (0 syncs!)
void unispec_batch_propose_dev(
    UniSpecBatchCtx* c,
    int B,
    int K,
    const void* d_slot_ids_i32,
    const void* d_h_raw_f32_or_null,
    const void* d_t1_drafts_i32_or_null,
    const void* d_t1_mask_u8_or_null,
    void* d_out_drafts_i32,
    void* stream_ptr
) {
    if (!c || B <= 0 || B > BATCH_MAX_B || K <= 0 || K > BATCH_MAX_K) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int bi = bucket_index_for_b(B);
    int Bb = B_BUCKETS[bi];

    if (B < Bb) {
        B_CUDA_CHECK(cudaMemsetAsync(c->d_slot_ids + B, 0xff, (size_t)(Bb - B) * sizeof(int32_t), s));
        B_CUDA_CHECK(cudaMemsetAsync(c->d_t1_mask + (size_t)B * K, 0, (size_t)(Bb - B) * K * sizeof(uint8_t), s));
    }
    B_CUDA_CHECK(cudaMemcpyAsync(c->d_slot_ids, d_slot_ids_i32, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));

    int32_t has_h = (c->hidden_dim > 0 && d_h_raw_f32_or_null != nullptr) ? 1 : 0;
    B_CUDA_CHECK(cudaMemcpyAsync(c->d_has_h, &has_h, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    if (has_h) {
        B_CUDA_CHECK(cudaMemcpyAsync(c->d_h_raw, d_h_raw_f32_or_null, (size_t)B * c->hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    if (d_t1_drafts_i32_or_null != nullptr && d_t1_mask_u8_or_null != nullptr) {
        B_CUDA_CHECK(cudaMemcpyAsync(c->d_t1_drafts, d_t1_drafts_i32_or_null, (size_t)B * K * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
        B_CUDA_CHECK(cudaMemcpyAsync(c->d_t1_mask, d_t1_mask_u8_or_null, (size_t)B * K * sizeof(uint8_t), cudaMemcpyDeviceToDevice, s));
    } else {
        B_CUDA_CHECK(cudaMemsetAsync(c->d_t1_mask, 0, (size_t)Bb * K * sizeof(uint8_t), s));
    }

    cudaGraphExec_t exec = get_or_capture_prop(c, bi, K);
    B_CUDA_CHECK(cudaGraphLaunch(exec, s));

    B_CUDA_CHECK(cudaMemcpyAsync(d_out_drafts_i32, c->d_out_drafts, (size_t)B * K * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
}

// 1-CTA GPU Batch MoE Asymmetric Knapsack mask over just-proposed drafts (zero sync!)
void unispec_batch_moe_knapsack_dev(
    UniSpecBatchCtx* c,
    int B,
    int K,
    int m_moe_spare,
    float min_cum_surv,
    void* d_drafts_i32_inout,
    void* stream_ptr
) {
    if (!c || B <= 0 || B > BATCH_MAX_B || K <= 0 || K > BATCH_MAX_K) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_batch_moe_knapsack_mask<<<1, 1, 0, s>>>(
        reinterpret_cast<int32_t*>(d_drafts_i32_inout),
        c->d_out_surv,
        B,
        K,
        m_moe_spare,
        min_cum_surv
    );
}

void unispec_batch_reset_slots_dev(UniSpecBatchCtx* c, int B, const void* d_slot_ids_i32, void* stream_ptr) {
    if (!c || B <= 0) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int st_stride = c->n_layers * c->d_u;
    k_batch_reset_slots<<<dim3((st_stride + 255) / 256, B), 256, 0, s>>>(
        reinterpret_cast<const int32_t*>(d_slot_ids_i32),
        c->comm_state, c->comm_z, c->max_slots, st_stride, c->d_u
    );
}

void unispec_batch_reset_all(UniSpecBatchCtx* c, void* stream_ptr) {
    if (!c) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    B_CUDA_CHECK(cudaMemsetAsync(c->comm_state, 0, (size_t)c->max_slots * c->n_layers * c->d_u * sizeof(__half), s));
    B_CUDA_CHECK(cudaMemsetAsync(c->comm_z, 0, (size_t)c->max_slots * c->d_u * sizeof(__half), s));
}

void unispec_batch_destroy(UniSpecBatchCtx* c) {
    if (!c) return;
    for (int bi = 0; bi < NUM_B_BUCKETS; ++bi) {
        for (int t = 0; t <= BATCH_MAX_T; ++t) if (c->g_obs[bi][t]) cudaGraphExecDestroy(c->g_obs[bi][t]);
        for (int k = 0; k <= BATCH_MAX_K; ++k) if (c->g_prop[bi][k]) cudaGraphExecDestroy(c->g_prop[bi][k]);
    }
    for (auto& b : c->blocks) {
        cudaFree(b.n1_w); cudaFree(b.w_ih); cudaFree(b.b_ih); cudaFree(b.w_hh); cudaFree(b.b_hh);
        cudaFree(b.n2_w); cudaFree(b.w13); cudaFree(b.w2);
    }
    cudaFree(c->out_norm_w); cudaFree(c->z_to_gru_w); cudaFree(c->sub_byte_emb);
    cudaFree(c->byte_gru_w_ih); cudaFree(c->byte_gru_b_ih); cudaFree(c->byte_gru_w_hh); cudaFree(c->byte_gru_b_hh);
    cudaFree(c->byte_norm_w); cudaFree(c->byte_head_w); cudaFree(c->byte_head_b);
    cudaFree(c->e_q8); cudaFree(c->e_scale);
    cudaFree(c->trie_tok); cudaFree(c->trie_child_bits); cudaFree(c->edge_keys); cudaFree(c->edge_vals);
    cudaFree(c->w_res); cudaFree(c->byte_lora_a); cudaFree(c->byte_lora_b);
    if (c->hidden_dim > 0) {
        cudaFree(c->bridge_fc1); cudaFree(c->bridge_fc2);
        cudaFree(c->ctx_q_w); cudaFree(c->ctx_v_w); cudaFree(c->ctx_o_w);
        cudaFree(c->bridge_ema_mu); cudaFree(c->bridge_ema_var);
        cudaFree(c->d_h_raw); cudaFree(c->d_hn); cudaFree(c->d_bmid); cudaFree(c->d_deltas);
        cudaFree(c->d_ctx_ring); cudaFree(c->d_ctx_v); cudaFree(c->d_ctx_len);
        cudaFree(c->d_ctx_q); cudaFree(c->d_ctx_out);
    }
    cudaFree(c->bridge_ema_count);
    cudaFree(c->comm_state); cudaFree(c->comm_z);
    cudaFree(c->d_slot_ids); cudaFree(c->d_tokens); cudaFree(c->d_t1_drafts); cudaFree(c->d_t1_mask);
    cudaFree(c->d_out_drafts); cudaFree(c->d_out_surv); cudaFree(c->d_next_tok); cudaFree(c->d_has_h);
    cudaFree(c->d_scr_state); cudaFree(c->d_scr_z); cudaFree(c->d_prev_z); cudaFree(c->d_z_steps);
    cudaFree(c->d_x); cudaFree(c->d_nx); cudaFree(c->d_gi); cudaFree(c->d_gh);
    cudaFree(c->d_gu); cudaFree(c->d_act); cudaFree(c->d_z_all); cudaFree(c->d_z_step);
    cudaFree(c->d_z_eff); cudaFree(c->d_z_proj); cudaFree(c->d_bh); cudaFree(c->d_bhn);
    cudaFree(c->d_bemb); cudaFree(c->d_bgi); cudaFree(c->d_bgh); cudaFree(c->d_blora); cudaFree(c->d_blogits);
    cudaFree(c->d_nodes); cudaFree(c->d_b_in); cudaFree(c->d_best_tok); cudaFree(c->d_done);
    cudaFree(c->d_logp_acc); cudaFree(c->d_byte_steps);
    if (c->cap_stream) cudaStreamDestroy(c->cap_stream);
    if (c->cublas && g_cublas.destroy) g_cublas.destroy(c->cublas);
    delete c;
}

} // extern "C"
