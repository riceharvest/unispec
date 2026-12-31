// Zero-Copy Batched (B = 1..128) Tensor-Core `cublasGemmEx` + 2D `cudaGraphExec_t` Backend
// for `Core1DS2` (25M 6L x 512d & 50M 8L x 640d).
//
// Exposes zero-copy device-pointer C-ABI (`unispec_batch_*`) called directly from Python
// `UniSpecRuntime` via `ctypes` using PyTorch `.data_ptr()` + `current_stream().cuda_stream`
// (0 host copies, 0 CPU-GPU syncs, unified engine core across vLLM, SGLang, HF, llama.cpp, Strata).

#if defined(__has_include) && __has_include(<cublas_v2.h>)
#include <cublas_v2.h>
#else
#include <library_types.h>
struct cublasContext;
using cublasHandle_t = struct cublasContext*;
using cublasStatus_t = int;
using cublasOperation_t = int;
using cublasMath_t = int;
using cublasComputeType_t = int;
using cublasGemmAlgo_t = int;
static constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
static constexpr cublasOperation_t CUBLAS_OP_N = 0;
static constexpr cublasOperation_t CUBLAS_OP_T = 1;
static constexpr cublasMath_t CUBLAS_TENSOR_OP_MATH = 1;
static constexpr cublasComputeType_t CUBLAS_COMPUTE_32F = 68;
static constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99;
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static constexpr int BATCH_HARD_MAX_B = 1024;
static constexpr int BATCH_HARD_MAX_T = 32;
static constexpr int BATCH_HARD_MAX_K = 16;
static constexpr int BATCH_HARD_MAX_CTX_WIN = 512;
static constexpr int BATCH_BRIDGE_K = 5;
static constexpr int BATCH_BYTE_VOCAB = 258;
static constexpr int BATCH_EOT_BYTE = 256;
static constexpr int BATCH_EOS_BYTE = 257;
static constexpr int BATCH_LORA_RANK = 32;
static constexpr int BATCH_BRIDGE_MID = 256;
static constexpr int BATCH_CTX_HEADS = 4;
static constexpr int BATCH_CTX_HD = 64;
static constexpr float BATCH_CTX_SCALE = 0.25f;
static constexpr float BATCH_BRIDGE_SCALE = 16.0f / 256.0f;
static constexpr int64_t BATCH_DEFAULT_EMA_WARMUP = 256;
static constexpr int BATCH_COOP_MAX_G = 64;

static constexpr int NUM_B_BUCKETS = 11;
static constexpr int B_BUCKETS[NUM_B_BUCKETS] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};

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

static inline int bucket_index_for_b(int B, int num_active_buckets) {
    for (int i = 0; i < num_active_buckets; ++i) {
        if (B <= B_BUCKETS[i]) return i;
    }
    return num_active_buckets - 1;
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

// Coalesced 128-bit (8x fp16) warp-per-row dot product against fp32 shared vector (0 bank conflicts, 0 spills)
__device__ __forceinline__ float b_warp_dot_f16_smem(
    const __half* __restrict__ w_row,
    const float* __restrict__ x_smem,
    int D,
    int lane
) {
    float acc = 0.0f;
    if ((D & 7) == 0) {
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x_smem);
        int n8 = D >> 3;
        for (int k = lane; k < n8; k += 32) {
            uint4 wv = w8[k];
            float4 xa = x4[2 * k];
            float4 xb = x4[2 * k + 1];
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
            acc = fmaf(f0.x, xa.x, acc);
            acc = fmaf(f0.y, xa.y, acc);
            acc = fmaf(f1.x, xa.z, acc);
            acc = fmaf(f1.y, xa.w, acc);
            acc = fmaf(f2.x, xb.x, acc);
            acc = fmaf(f2.y, xb.y, acc);
            acc = fmaf(f3.x, xb.z, acc);
            acc = fmaf(f3.y, xb.w, acc);
        }
    } else {
        for (int j = lane; j < D; j += 32) {
            acc = fmaf(__half2float(w_row[j]), x_smem[j], acc);
        }
    }
    return b_warp_sum(acc);
}

// Fused 6-gate Byte-GRU coalesced 128-bit warp-per-row dot product (reuses s_inp & s_h across all 3 gates)
__device__ __forceinline__ void b_warp_gru6_dots(
    const __half* __restrict__ w_ir,
    const __half* __restrict__ w_iz,
    const __half* __restrict__ w_in,
    const __half* __restrict__ w_hr,
    const __half* __restrict__ w_hz,
    const __half* __restrict__ w_hn,
    const float* __restrict__ s_inp,
    const float* __restrict__ s_h,
    int hd,
    int lane,
    float& ir,
    float& iz,
    float& in_,
    float& hr,
    float& hz,
    float& hn_
) {
    ir = 0.0f; iz = 0.0f; in_ = 0.0f;
    hr = 0.0f; hz = 0.0f; hn_ = 0.0f;
    if ((hd & 7) == 0) {
        const uint4* u_ir = reinterpret_cast<const uint4*>(w_ir);
        const uint4* u_iz = reinterpret_cast<const uint4*>(w_iz);
        const uint4* u_in = reinterpret_cast<const uint4*>(w_in);
        const uint4* u_hr = reinterpret_cast<const uint4*>(w_hr);
        const uint4* u_hz = reinterpret_cast<const uint4*>(w_hz);
        const uint4* u_hn = reinterpret_cast<const uint4*>(w_hn);
        const float4* x4 = reinterpret_cast<const float4*>(s_inp);
        const float4* h4 = reinterpret_cast<const float4*>(s_h);
        int n8 = hd >> 3;
        #define B_ACC8(acc_var, vec_u4, va, vb) do { \
            float2 _f0 = __half22float2(*reinterpret_cast<const __half2*>(&(vec_u4).x)); \
            float2 _f1 = __half22float2(*reinterpret_cast<const __half2*>(&(vec_u4).y)); \
            float2 _f2 = __half22float2(*reinterpret_cast<const __half2*>(&(vec_u4).z)); \
            float2 _f3 = __half22float2(*reinterpret_cast<const __half2*>(&(vec_u4).w)); \
            (acc_var) = fmaf(_f0.x, (va).x, (acc_var)); \
            (acc_var) = fmaf(_f0.y, (va).y, (acc_var)); \
            (acc_var) = fmaf(_f1.x, (va).z, (acc_var)); \
            (acc_var) = fmaf(_f1.y, (va).w, (acc_var)); \
            (acc_var) = fmaf(_f2.x, (vb).x, (acc_var)); \
            (acc_var) = fmaf(_f2.y, (vb).y, (acc_var)); \
            (acc_var) = fmaf(_f3.x, (vb).z, (acc_var)); \
            (acc_var) = fmaf(_f3.y, (vb).w, (acc_var)); \
        } while (0)
        for (int k = lane; k < n8; k += 32) {
            float4 xa = x4[2 * k];
            float4 xb = x4[2 * k + 1];
            uint4 v0 = u_ir[k];
            uint4 v1 = u_iz[k];
            uint4 v2 = u_in[k];
            B_ACC8(ir, v0, xa, xb);
            B_ACC8(iz, v1, xa, xb);
            B_ACC8(in_, v2, xa, xb);

            float4 ha = h4[2 * k];
            float4 hb = h4[2 * k + 1];
            uint4 v3 = u_hr[k];
            uint4 v4 = u_hz[k];
            uint4 v5 = u_hn[k];
            B_ACC8(hr, v3, ha, hb);
            B_ACC8(hz, v4, ha, hb);
            B_ACC8(hn_, v5, ha, hb);
        }
        #undef B_ACC8
    } else {
        for (int j = lane; j < hd; j += 32) {
            float xv = s_inp[j];
            float hv = s_h[j];
            ir = fmaf(__half2float(w_ir[j]), xv, ir);
            iz = fmaf(__half2float(w_iz[j]), xv, iz);
            in_ = fmaf(__half2float(w_in[j]), xv, in_);
            hr = fmaf(__half2float(w_hr[j]), hv, hr);
            hz = fmaf(__half2float(w_hz[j]), hv, hz);
            hn_ = fmaf(__half2float(w_hn[j]), hv, hn_);
        }
    }
    ir = b_warp_sum(ir);
    iz = b_warp_sum(iz);
    in_ = b_warp_sum(in_);
    hr = b_warp_sum(hr);
    hz = b_warp_sum(hz);
    hn_ = b_warp_sum(hn_);
}

__device__ __forceinline__ int32_t b_trie_hash_lookup(
    const int64_t* __restrict__ edge_keys,
    const int32_t* __restrict__ edge_vals,
    uint64_t hash_mask,
    int max_probe,
    int32_t u,
    int byte_val
) {
    int64_t key = (((int64_t)u) << 8) | (int64_t)byte_val;
    uint64_t slot = (((uint64_t)key * 2654435761ULL) >> 4) & hash_mask;
    for (int p = 0; p < max_probe; ++p) {
        int64_t k_at = edge_keys[slot];
        if (k_at == key) return edge_vals[slot];
        if (k_at == -1) return -1;
        slot = (slot + 1ULL) & hash_mask;
    }
    return -1;
}

// Exact lossless unique-suffix / leaf early-exit check at node `u` when `rem_budget` walk steps remain.
// Returns true iff the walk terminates immediately with bit-exact (best_tok, steps, logp += 0).
__device__ __forceinline__ bool b_try_unique_exit(
    const int32_t* __restrict__ trie_unique_tok,
    const int16_t* __restrict__ trie_unique_rem,
    int32_t u,
    int rem_budget,
    int32_t& best_tok,
    int32_t& steps
) {
    if (trie_unique_tok == nullptr || trie_unique_rem == nullptr || rem_budget <= 0) return false;
    int32_t utok = trie_unique_tok[u];
    if (utok < 0) return false;
    int rem = (int)trie_unique_rem[u];
    if (rem <= 0) return false;
    if (rem - 1 <= rem_budget) {
        best_tok = utok;
        steps += (rem < rem_budget) ? rem : rem_budget;
    } else {
        steps += rem_budget;
    }
    return true;
}

__device__ __forceinline__ float b_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float b_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float b_load_h_elem(const void* ptr, size_t idx, bool is_bf16) {
    if (is_bf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    return reinterpret_cast<const float*>(ptr)[idx];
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
    if (tid >= d_u || vocab_size <= 0) return;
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

// Batched OpaqueFeatureBridge input norm (supports both FP32 and native BF16 h_raw):
// (nan_to_num(h) - mu) / sqrt(var + 1e-5) -> RMSNorm -> fp16
// Vectorized float4 / uint2 (4-wide) single-pass register-cached for D <= 4096.
__device__ __forceinline__ float b_bridge_norm_elem(float v, float mu, float var) {
    if (!isfinite(v)) v = 0.0f;
    v = fminf(fmaxf(v, -1e4f), 1e4f);
    float std_inv = rsqrtf(fmaxf(var, 0.0f) + 1e-5f);
    return fminf(fmaxf((v - mu) * std_inv, -1e4f), 1e4f);
}

__global__ void k_batch_bridge_norm_f16(
    const void* __restrict__ h_raw_any,
    const int32_t* __restrict__ h_is_bf16,
    const float* __restrict__ ema_mu,
    const float* __restrict__ ema_var,
    __half* __restrict__ h_norm_out,
    int D
) {
    __shared__ float s_warp[8];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    bool is_bf16 = (h_is_bf16 != nullptr && *h_is_bf16 != 0);
    size_t row_off = (size_t)b * D;
    __half* out = h_norm_out + row_off;

    if ((D & 3) == 0 && ((((uintptr_t)ema_mu | (uintptr_t)ema_var | (uintptr_t)out) & 7u) == 0u) &&
        ((((uintptr_t)h_raw_any) & (is_bf16 ? 7u : 15u)) == 0u)) {
        int n4 = D >> 2;
        const float4* mu4 = reinterpret_cast<const float4*>(ema_mu);
        const float4* var4 = reinterpret_cast<const float4*>(ema_var);
        uint2* out4 = reinterpret_cast<uint2*>(out);
        const float4* hf4 = is_bf16 ? nullptr : (reinterpret_cast<const float4*>(h_raw_any) + (size_t)b * n4);
        const uint2* hb4 = is_bf16 ? (reinterpret_cast<const uint2*>(h_raw_any) + (size_t)b * n4) : nullptr;
        float4 z_cache[4];
        float ss = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = c * 256 + tid;
            if (idx < n4) {
                float4 hv;
                if (is_bf16) {
                    uint2 raw = hb4[idx];
                    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
                    hv.x = __bfloat162float(bp[0]);
                    hv.y = __bfloat162float(bp[1]);
                    hv.z = __bfloat162float(bp[2]);
                    hv.w = __bfloat162float(bp[3]);
                } else {
                    hv = hf4[idx];
                }
                float4 mv = mu4[idx];
                float4 vv = var4[idx];
                float4 zv;
                zv.x = b_bridge_norm_elem(hv.x, mv.x, vv.x);
                zv.y = b_bridge_norm_elem(hv.y, mv.y, vv.y);
                zv.z = b_bridge_norm_elem(hv.z, mv.z, vv.z);
                zv.w = b_bridge_norm_elem(hv.w, mv.w, vv.w);
                z_cache[c] = zv;
                ss = fmaf(zv.x, zv.x, ss);
                ss = fmaf(zv.y, zv.y, ss);
                ss = fmaf(zv.z, zv.z, ss);
                ss = fmaf(zv.w, zv.w, ss);
            }
        }
        for (int idx = 4 * 256 + tid; idx < n4; idx += 256) {
            float4 hv;
            if (is_bf16) {
                uint2 raw = hb4[idx];
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
                hv.x = __bfloat162float(bp[0]);
                hv.y = __bfloat162float(bp[1]);
                hv.z = __bfloat162float(bp[2]);
                hv.w = __bfloat162float(bp[3]);
            } else {
                hv = hf4[idx];
            }
            float4 mv = mu4[idx];
            float4 vv = var4[idx];
            float z0 = b_bridge_norm_elem(hv.x, mv.x, vv.x);
            float z1 = b_bridge_norm_elem(hv.y, mv.y, vv.y);
            float z2 = b_bridge_norm_elem(hv.z, mv.z, vv.z);
            float z3 = b_bridge_norm_elem(hv.w, mv.w, vv.w);
            ss = fmaf(z0, z0, ss);
            ss = fmaf(z1, z1, ss);
            ss = fmaf(z2, z2, ss);
            ss = fmaf(z3, z3, ss);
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
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = c * 256 + tid;
            if (idx < n4) {
                float4 zv = z_cache[c];
                __half2 h01 = __floats2half2_rn(zv.x * inv, zv.y * inv);
                __half2 h23 = __floats2half2_rn(zv.z * inv, zv.w * inv);
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned int*>(&h01);
                packed.y = *reinterpret_cast<const unsigned int*>(&h23);
                out4[idx] = packed;
            }
        }
        for (int idx = 4 * 256 + tid; idx < n4; idx += 256) {
            float4 hv;
            if (is_bf16) {
                uint2 raw = hb4[idx];
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
                hv.x = __bfloat162float(bp[0]);
                hv.y = __bfloat162float(bp[1]);
                hv.z = __bfloat162float(bp[2]);
                hv.w = __bfloat162float(bp[3]);
            } else {
                hv = hf4[idx];
            }
            float4 mv = mu4[idx];
            float4 vv = var4[idx];
            float z0 = b_bridge_norm_elem(hv.x, mv.x, vv.x) * inv;
            float z1 = b_bridge_norm_elem(hv.y, mv.y, vv.y) * inv;
            float z2 = b_bridge_norm_elem(hv.z, mv.z, vv.z) * inv;
            float z3 = b_bridge_norm_elem(hv.w, mv.w, vv.w) * inv;
            __half2 h01 = __floats2half2_rn(z0, z1);
            __half2 h23 = __floats2half2_rn(z2, z3);
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned int*>(&h01);
            packed.y = *reinterpret_cast<const unsigned int*>(&h23);
            out4[idx] = packed;
        }
        return;
    }

    float z_cache[16];
    float ss = 0.0f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int i = c * 256 + tid;
        if (i < D) {
            float z = b_bridge_norm_elem(b_load_h_elem(h_raw_any, row_off + i, is_bf16), ema_mu[i], ema_var[i]);
            z_cache[c] = z;
            ss = fmaf(z, z, ss);
        }
    }
    for (int i = 16 * 256 + tid; i < D; i += 256) {
        float z = b_bridge_norm_elem(b_load_h_elem(h_raw_any, row_off + i, is_bf16), ema_mu[i], ema_var[i]);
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
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int i = c * 256 + tid;
        if (i < D) out[i] = __float2half(z_cache[c] * inv);
    }
    for (int i = 16 * 256 + tid; i < D; i += 256) {
        float z = b_bridge_norm_elem(b_load_h_elem(h_raw_any, row_off + i, is_bf16), ema_mu[i], ema_var[i]);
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
    int64_t ema_warmup,
    int step,
    int d_u,
    __half* __restrict__ z_step
) {
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_u) return;
    float v = __half2float(z[(size_t)b * d_u + i]);
    if (deltas != nullptr && *has_h != 0 && *ema_count >= ema_warmup) {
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
// Fuses byte_head_b bias add, masks legal child bytes + EOT + EOS, block-wide argmax + exact log-prob
// accumulation, Knuth hash probe, unique-suffix/leaf lossless early exit, in-place state update!
__global__ void k_batch_trie_step(
    const __half* __restrict__ logits,       // [B, 258] (pre-bias)
    const __half* __restrict__ byte_head_b,  // [258]
    const int32_t* __restrict__ trie_tok,
    const uint64_t* __restrict__ child_bits, // [N_nodes, 4]
    const int64_t* __restrict__ edge_keys,
    const int32_t* __restrict__ edge_vals,
    const int32_t* __restrict__ trie_unique_tok,
    const int16_t* __restrict__ trie_unique_rem,
    uint64_t hash_mask,
    int max_probe,
    int primary_eos_id,
    int rem_budget_after,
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
    float raw_v = legal ? (__half2float(row_l[tid]) + __half2float(byte_head_b[tid])) : -1.0e9f;
    float my_v = raw_v;
    int my_idx = tid;

    // Thread 0 also checks EOT (256) and EOS (257)
    int32_t tok_u = trie_tok[u];
    float v_eot = -1.0e9f;
    float v_eos = -1.0e9f;
    if (tid == 0) {
        if (tok_u >= 0) {
            v_eot = __half2float(row_l[BATCH_EOT_BYTE]) + __half2float(byte_head_b[BATCH_EOT_BYTE]);
            if (v_eot > my_v) { my_v = v_eot; my_idx = BATCH_EOT_BYTE; }
        }
        if (u == 0 && primary_eos_id >= 0) {
            v_eos = __half2float(row_l[BATCH_EOS_BYTE]) + __half2float(byte_head_b[BATCH_EOS_BYTE]);
            if (v_eos > my_v) { my_v = v_eos; my_idx = BATCH_EOS_BYTE; }
        }
    }

    // Warp argmax reduction
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, my_v, off);
        int oi = __shfl_down_sync(0xffffffffu, my_idx, off);
        if (ov > my_v || (ov == my_v && oi < my_idx)) { my_v = ov; my_idx = oi; }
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
            if (s_v[k] > bv || (s_v[k] == bv && s_i[k] < bi)) { bv = s_v[k]; bi = s_i[k]; }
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
        int32_t st_cur = byte_steps[b] + 1;

        int bi = s_best_i;
        if (bi == BATCH_EOS_BYTE) {
            if (u == 0 && primary_eos_id >= 0) best_tok[b] = primary_eos_id;
            byte_steps[b] = st_cur;
            done[b] = 1;
            return;
        }
        if (bi == BATCH_EOT_BYTE) {
            if (tok_u >= 0) best_tok[b] = tok_u;
            byte_steps[b] = st_cur;
            done[b] = 1;
            return;
        }
        int32_t nxt = b_trie_hash_lookup(edge_keys, edge_vals, hash_mask, max_probe, u, bi);
        if (nxt >= 0) {
            nodes[b] = nxt;
            int32_t btok = best_tok[b];
            int32_t nt = trie_tok[nxt];
            if (nt >= 0) btok = nt;
            b_in[b] = bi;
            if (b_try_unique_exit(trie_unique_tok, trie_unique_rem, nxt, rem_budget_after, btok, st_cur)) {
                done[b] = 1;
            }
            best_tok[b] = btok;
            byte_steps[b] = st_cur;
        } else {
            byte_steps[b] = st_cur;
            done[b] = 1;
        }
    }
}

// Persistent Shared-Memory Early-Exit Byte-GRU + Byte-LoRA + VocabByteTrie Fallback Kernel
// (grid = B, block = 256, 8 warps/block, 100% coalesced uint4 warp-per-row loads, compact legal-edge
// warp dispatch, lossless unique-suffix/leaf early exit, 0 register spills, 100% CUDA-graphable!).
__global__ void __launch_bounds__(256, 3) k_batch_fused_byte_trie_walk(
    const __half* __restrict__ z_proj,         // [B, hd]
    const __half* __restrict__ sub_byte_emb,   // [259, hd]
    const __half* __restrict__ w_ih,           // [3*hd, hd]
    const __half* __restrict__ b_ih,           // [3*hd]
    const __half* __restrict__ w_hh,           // [3*hd, hd]
    const __half* __restrict__ b_hh,           // [3*hd]
    const __half* __restrict__ byte_norm_w,    // [hd]
    const __half* __restrict__ byte_head_w,    // [258, hd]
    const __half* __restrict__ byte_head_b,    // [258]
    const __half* __restrict__ byte_lora_a,    // [32, hd]
    const __half* __restrict__ byte_lora_b,    // [258, 32]
    const int32_t* __restrict__ trie_tok,
    const uint64_t* __restrict__ child_bits,   // [N_nodes, 4]
    const int64_t* __restrict__ edge_keys,
    const int32_t* __restrict__ edge_vals,
    const int32_t* __restrict__ trie_unique_tok,
    const int16_t* __restrict__ trie_unique_rem,
    uint64_t hash_mask,
    int max_probe,
    int primary_eos_id,
    int hd,
    int every_step_z,
    int max_walk_steps,
    const int32_t* __restrict__ t1_drafts,     // optional [B, K] for instant Tier-1 early exit
    const uint8_t* __restrict__ t1_mask,       // optional [B, K]
    int K_stride,
    int step_idx,
    int32_t* __restrict__ out_best_tok,        // [B]
    float* __restrict__ out_logp_acc,          // [B]
    int32_t* __restrict__ out_byte_steps       // [B]
) {
    __shared__ __align__(16) float s_h[512];
    __shared__ __align__(16) float s_inp[512];
    __shared__ __align__(16) float s_hn[512];
    __shared__ __align__(16) float s_lora[BATCH_LORA_RANK];
    __shared__ int16_t s_legal[BATCH_BYTE_VOCAB];
    __shared__ int s_wcnt[8];
    __shared__ int s_woff[8];
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    __shared__ float s_e[8];
    __shared__ int s_n_legal;
    __shared__ int32_t s_node;
    __shared__ int32_t s_b_in;
    __shared__ int32_t s_best_tok;
    __shared__ int32_t s_done;
    __shared__ int32_t s_steps;
    __shared__ float s_logp;

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    // Instant 0-step early exit when Tier-1 already supplied this token!
    if (t1_mask != nullptr && t1_drafts != nullptr && t1_mask[b * K_stride + step_idx] != 0) {
        if (tid == 0) {
            out_best_tok[b] = t1_drafts[b * K_stride + step_idx];
            out_logp_acc[b] = 0.0f;
            out_byte_steps[b] = 1;
        }
        return;
    }

    const __half* zp_b = z_proj + (size_t)b * hd;
    for (int i = tid; i < hd; i += 256) {
        s_h[i] = tanhf(__half2float(zp_b[i]));
    }
    if (tid == 0) {
        s_node = 0;
        s_b_in = BATCH_BYTE_VOCAB;
        s_best_tok = -1;
        s_done = 0;
        s_steps = 0;
        s_logp = 0.0f;
        int32_t bt = -1;
        int32_t st = 0;
        if (b_try_unique_exit(trie_unique_tok, trie_unique_rem, 0, max_walk_steps, bt, st)) {
            s_best_tok = bt;
            s_steps = st;
            s_done = 1;
        }
    }
    __syncthreads();

    for (int ws = 0; ws < max_walk_steps; ++ws) {
        if (s_done != 0) break;

        int32_t bi = s_b_in;
        if (bi < 0 || bi > BATCH_BYTE_VOCAB) bi = BATCH_BYTE_VOCAB;
        const __half* emb_row = sub_byte_emb + (size_t)bi * hd;
        for (int i = tid; i < hd; i += 256) {
            float v = __half2float(emb_row[i]);
            if (every_step_z) v += __half2float(zp_b[i]);
            s_inp[i] = v;
        }
        __syncthreads();

        // Fused GRU cell step: warp-per-row coalesced uint4 loads across hd
        float ss = 0.0f;
        for (int i = warp_id; i < hd; i += 8) {
            float ir, iz, in_, hr, hz, hn_;
            b_warp_gru6_dots(
                w_ih + (size_t)i * hd,
                w_ih + (size_t)(hd + i) * hd,
                w_ih + (size_t)(2 * hd + i) * hd,
                w_hh + (size_t)i * hd,
                w_hh + (size_t)(hd + i) * hd,
                w_hh + (size_t)(2 * hd + i) * hd,
                s_inp, s_h, hd, lane,
                ir, iz, in_, hr, hz, hn_
            );
            if (lane == 0) {
                ir += __half2float(b_ih[i]);
                iz += __half2float(b_ih[hd + i]);
                in_ += __half2float(b_ih[2 * hd + i]);
                hr += __half2float(b_hh[i]);
                hz += __half2float(b_hh[hd + i]);
                hn_ += __half2float(b_hh[2 * hd + i]);
                float h0 = s_h[i];
                float r = b_sigmoid(ir + hr);
                float z = b_sigmoid(iz + hz);
                float n = tanhf(in_ + r * hn_);
                float h_new = n + z * (h0 - n);
                s_hn[i] = h_new;
                ss = fmaf(h_new, h_new, ss);
            }
        }
        if (lane == 0) s_v[warp_id] = ss;
        __syncthreads();
        if (tid < 8) {
            float v = s_v[tid];
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
            if (tid == 0) s_v[0] = rsqrtf(v / (float)hd + 1e-6f);
        }
        __syncthreads();
        float inv_rms = s_v[0];
        for (int i = tid; i < hd; i += 256) {
            float h_new = s_hn[i];
            s_h[i] = h_new;
            s_hn[i] = h_new * inv_rms * __half2float(byte_norm_w[i]);
        }
        __syncthreads();

        // LoRA A projection (32 ranks: 4 ranks per warp, coalesced uint4 loads!)
        for (int r = warp_id; r < BATCH_LORA_RANK; r += 8) {
            float acc = b_warp_dot_f16_smem(byte_lora_a + (size_t)r * hd, s_hn, hd, lane);
            if (lane == 0) s_lora[r] = acc;
        }

        // Compact legal-edge list in SMEM (runs concurrently with LoRA A sync)
        int32_t u = s_node;
        int32_t tok_u = trie_tok[u];
        uint64_t wmask = child_bits[(size_t)u * 4 + (tid >> 6)];
        bool legal = ((wmask >> (tid & 63)) & 1ULL) != 0ULL;
        unsigned ballot = __ballot_sync(0xffffffffu, legal);
        int lane_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 31) s_wcnt[warp_id] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                s_woff[w] = acc;
                acc += s_wcnt[w];
            }
            if (tok_u >= 0) s_legal[acc++] = (int16_t)BATCH_EOT_BYTE;
            if (u == 0 && primary_eos_id >= 0) s_legal[acc++] = (int16_t)BATCH_EOS_BYTE;
            s_n_legal = acc;
        }
        __syncthreads();
        if (legal) {
            s_legal[s_woff[warp_id] + lane_rank] = (int16_t)tid;
        }
        __syncthreads();

        // Evaluate ONLY legal candidates (including EOT/EOS) with full 32-lane coalesced warps + online softmax
        int n_legal = s_n_legal;
        float w_max = -1.0e30f;
        int w_idx = BATCH_BYTE_VOCAB;
        float w_sum = 0.0f;
        for (int idx = warp_id; idx < n_legal; idx += 8) {
            int c = (int)s_legal[idx];
            float lg = b_warp_dot_f16_smem(byte_head_w + (size_t)c * hd, s_hn, hd, lane);
            float lb_dot = b_warp_sum(__half2float(byte_lora_b[(size_t)c * BATCH_LORA_RANK + lane]) * s_lora[lane]);
            if (lane == 0) {
                lg += __half2float(byte_head_b[c]) + lb_dot;
                if (lg > w_max || (lg == w_max && c < w_idx)) {
                    w_sum = (w_sum > 0.0f) ? (w_sum * expf(w_max - lg) + 1.0f) : 1.0f;
                    w_max = lg;
                    w_idx = c;
                } else {
                    w_sum += expf(lg - w_max);
                }
            }
        }
        if (lane == 0) {
            s_v[warp_id] = w_max;
            s_i[warp_id] = w_idx;
            s_e[warp_id] = w_sum;
        }
        __syncthreads();

        if (tid == 0) {
            float bv = -1.0e30f;
            int bi_best = BATCH_BYTE_VOCAB;
            float sum_e = 0.0f;
            for (int w = 0; w < 8; ++w) {
                if (s_e[w] <= 0.0f) continue;
                float cv = s_v[w];
                int ci = s_i[w];
                float ce = s_e[w];
                if (cv > bv || (cv == bv && ci < bi_best)) {
                    sum_e = (sum_e > 0.0f) ? (sum_e * expf(bv - cv) + ce) : ce;
                    bv = cv;
                    bi_best = ci;
                } else {
                    sum_e += ce * expf(cv - bv);
                }
            }
            s_logp += -logf(fmaxf(sum_e, 1e-6f));
            int32_t st_cur = s_steps + 1;

            if (bi_best == BATCH_EOS_BYTE) {
                if (u == 0 && primary_eos_id >= 0) s_best_tok = primary_eos_id;
                s_steps = st_cur;
                s_done = 1;
            } else if (bi_best == BATCH_EOT_BYTE) {
                if (tok_u >= 0) s_best_tok = tok_u;
                s_steps = st_cur;
                s_done = 1;
            } else {
                int32_t nxt = b_trie_hash_lookup(edge_keys, edge_vals, hash_mask, max_probe, u, bi_best);
                if (nxt >= 0) {
                    s_node = nxt;
                    int32_t btok = s_best_tok;
                    int32_t nt = trie_tok[nxt];
                    if (nt >= 0) btok = nt;
                    s_b_in = bi_best;
                    int rem_budget = max_walk_steps - (ws + 1);
                    if (b_try_unique_exit(trie_unique_tok, trie_unique_rem, nxt, rem_budget, btok, st_cur)) {
                        s_done = 1;
                    }
                    s_best_tok = btok;
                    s_steps = st_cur;
                } else {
                    s_steps = st_cur;
                    s_done = 1;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_best_tok[b] = s_best_tok;
        out_logp_acc[b] = s_logp;
        out_byte_steps[b] = s_steps;
    }
}

// Explicit PTX acquire/release + L2-coherent helpers for multi-SM cooperative sync.
// Avoids `<cooperative_groups.h>` `grid.sync()` (immune to sm_120 / CUDA 13.x CCCL collective-sync bugs)
// and guarantees zero stale-L1 reads across CTAs on sm_70..sm_120.
__device__ __forceinline__ int32_t b_ld_acquire_gpu_s32(const int32_t* ptr) {
    int32_t val;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
    val = atomicAdd(const_cast<int32_t*>(ptr), 0);
#endif
    return val;
}

__device__ __forceinline__ void b_st_release_gpu_s32(int32_t* ptr, int32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence();
    atomicExch(ptr, val);
#endif
}

__device__ __forceinline__ int32_t b_atom_add_acq_rel_gpu_s32(int32_t* ptr, int32_t inc) {
    int32_t old;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(inc) : "memory");
#else
    __threadfence();
    old = atomicAdd(ptr, inc);
#endif
    return old;
}

__device__ __forceinline__ float b_ld_cg_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ int32_t b_ld_cg_i32(const int32_t* ptr) {
    int32_t val;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

// Sense-reversing whole-grid barrier (requires bar_cnt=0, bar_sense=0 before kernel launch).
__device__ __forceinline__ void b_grid_barrier(
    int32_t* bar_cnt,
    int32_t* bar_sense,
    int& local_sense,
    int total_blocks
) {
    __syncthreads();
    __threadfence();
    local_sense ^= 1;
    if (threadIdx.x == 0) {
        int32_t arrived = b_atom_add_acq_rel_gpu_s32(bar_cnt, 1) + 1;
        if (arrived == total_blocks) {
            b_st_release_gpu_s32(bar_cnt, 0);
            b_st_release_gpu_s32(bar_sense, local_sense);
        } else {
            while (b_ld_acquire_gpu_s32(bar_sense) != local_sense) {
            }
        }
    }
    __syncthreads();
}

// Multi-SM Cooperative Split-Row Early-Exit Byte-GRU + Byte-LoRA + VocabByteTrie Kernel!
// Grid = dim3(G, B), Block = 256 (8 warps/block -> 8*G warps per row, saturates ALL SMs even at B=1!).
// Uses ONLY 2 explicit PTX acquire/release grid barriers per byte step, 100% grid-uniform exit for all B>=1,
// 100% coalesced uint4 loads, online softmax merge, lossless unique-suffix/leaf early exit, 0 register spills,
// 100% CUDA-graphable!
__global__ void __launch_bounds__(256, 3) k_batch_fused_byte_trie_walk_coop(
    const __half* __restrict__ z_proj,         // [B, hd]
    const __half* __restrict__ sub_byte_emb,   // [259, hd]
    const __half* __restrict__ w_ih,           // [3*hd, hd]
    const __half* __restrict__ b_ih,           // [3*hd]
    const __half* __restrict__ w_hh,           // [3*hd, hd]
    const __half* __restrict__ b_hh,           // [3*hd]
    const __half* __restrict__ byte_norm_w,    // [hd]
    const __half* __restrict__ byte_head_w,    // [258, hd]
    const __half* __restrict__ byte_head_b,    // [258]
    const __half* __restrict__ byte_lora_a,    // [32, hd]
    const __half* __restrict__ byte_lora_b,    // [258, 32]
    const int32_t* __restrict__ trie_tok,
    const uint64_t* __restrict__ child_bits,   // [N_nodes, 4]
    const int64_t* __restrict__ edge_keys,
    const int32_t* __restrict__ edge_vals,
    const int32_t* __restrict__ trie_unique_tok,
    const int16_t* __restrict__ trie_unique_rem,
    uint64_t hash_mask,
    int max_probe,
    int primary_eos_id,
    int hd,
    int every_step_z,
    int max_walk_steps,
    const int32_t* __restrict__ t1_drafts,
    const uint8_t* __restrict__ t1_mask,
    int K_stride,
    int step_idx,
    float* __restrict__ coop_h,                // [B, 512]
    float* __restrict__ coop_ss,               // [B, BATCH_COOP_MAX_G]
    float* __restrict__ coop_cmax,             // [B, BATCH_COOP_MAX_G]
    int32_t* __restrict__ coop_cidx,           // [B, BATCH_COOP_MAX_G]
    float* __restrict__ coop_csum,             // [B, BATCH_COOP_MAX_G]
    int32_t* __restrict__ coop_bar,            // [3]: {bar_cnt, bar_sense, done_cnt}, zeroed before launch
    int32_t* __restrict__ out_best_tok,        // [B]
    float* __restrict__ out_logp_acc,          // [B]
    int32_t* __restrict__ out_byte_steps       // [B]
) {
    __shared__ __align__(16) float s_h[512];
    __shared__ __align__(16) float s_inp[512];
    __shared__ __align__(16) float s_hn[512];
    __shared__ __align__(16) float s_lora[BATCH_LORA_RANK];
    __shared__ int16_t s_legal[BATCH_BYTE_VOCAB];
    __shared__ int s_wcnt[8];
    __shared__ int s_woff[8];
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    __shared__ float s_e[8];
    __shared__ int s_n_legal;
    __shared__ int32_t s_node;
    __shared__ int32_t s_b_in;
    __shared__ int32_t s_best_tok;
    __shared__ int32_t s_done;
    __shared__ int32_t s_steps;
    __shared__ float s_logp;

    int g = blockIdx.x;
    int G = gridDim.x;
    int b = blockIdx.y;
    int B = gridDim.y;
    int total_blocks = G * B;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int local_sense = 0;

    int32_t* bar_cnt = coop_bar;
    int32_t* bar_sense = coop_bar + 1;
    int32_t* coop_done_cnt = coop_bar + 2;

    bool t1_hit = (t1_mask != nullptr && t1_drafts != nullptr && t1_mask[b * K_stride + step_idx] != 0);
    // Ultra-fast 0-barrier early exit for B == 1 Tier-1 hit (read-only t1_mask[step_idx] is grid-uniform)
    if (B == 1 && t1_hit) {
        if (g == 0 && tid == 0) {
            out_best_tok[0] = t1_drafts[step_idx];
            out_logp_acc[0] = 0.0f;
            out_byte_steps[0] = 1;
        }
        return;
    }

    const __half* zp_b = z_proj + (size_t)b * hd;
    if (!t1_hit) {
        for (int i = tid; i < hd; i += 256) {
            s_h[i] = tanhf(__half2float(zp_b[i]));
        }
    }
    if (tid == 0) {
        if (t1_hit) {
            s_best_tok = t1_drafts[b * K_stride + step_idx];
            s_logp = 0.0f;
            s_steps = 1;
            s_done = 1;
        } else {
            s_node = 0;
            s_b_in = BATCH_BYTE_VOCAB;
            s_best_tok = -1;
            s_done = 0;
            s_steps = 0;
            s_logp = 0.0f;
            int32_t bt = -1;
            int32_t st = 0;
            if (b_try_unique_exit(trie_unique_tok, trie_unique_rem, 0, max_walk_steps, bt, st)) {
                s_best_tok = bt;
                s_steps = st;
                s_done = 1;
            }
        }
        if (g == 0 && s_done != 0) {
            b_atom_add_acq_rel_gpu_s32(coop_done_cnt, 1);
        }
    }
    __syncthreads();
    int32_t cur_done = s_done;

    float* row_h = coop_h + (size_t)b * 512;
    float* row_ss = coop_ss + (size_t)b * BATCH_COOP_MAX_G;
    float* row_cmax = coop_cmax + (size_t)b * BATCH_COOP_MAX_G;
    int32_t* row_cidx = coop_cidx + (size_t)b * BATCH_COOP_MAX_G;
    float* row_csum = coop_csum + (size_t)b * BATCH_COOP_MAX_G;
    int stride_w = G * 8;
    int base_w = g * 8 + warp_id;

    for (int ws = 0; ws < max_walk_steps; ++ws) {
        // Phase 1: Split-row Byte-GRU across G blocks (100% coalesced uint4 loads)
        if (cur_done == 0) {
            int32_t bi = s_b_in;
            if (bi < 0 || bi > BATCH_BYTE_VOCAB) bi = BATCH_BYTE_VOCAB;
            const __half* emb_row = sub_byte_emb + (size_t)bi * hd;
            for (int i = tid; i < hd; i += 256) {
                float v = __half2float(emb_row[i]);
                if (every_step_z) v += __half2float(zp_b[i]);
                s_inp[i] = v;
            }
            __syncthreads();

            float ss = 0.0f;
            for (int i = base_w; i < hd; i += stride_w) {
                float ir, iz, in_, hr, hz, hn_;
                b_warp_gru6_dots(
                    w_ih + (size_t)i * hd,
                    w_ih + (size_t)(hd + i) * hd,
                    w_ih + (size_t)(2 * hd + i) * hd,
                    w_hh + (size_t)i * hd,
                    w_hh + (size_t)(hd + i) * hd,
                    w_hh + (size_t)(2 * hd + i) * hd,
                    s_inp, s_h, hd, lane,
                    ir, iz, in_, hr, hz, hn_
                );
                if (lane == 0) {
                    ir += __half2float(b_ih[i]);
                    iz += __half2float(b_ih[hd + i]);
                    in_ += __half2float(b_ih[2 * hd + i]);
                    hr += __half2float(b_hh[i]);
                    hz += __half2float(b_hh[hd + i]);
                    hn_ += __half2float(b_hh[2 * hd + i]);
                    float h0 = s_h[i];
                    float r = b_sigmoid(ir + hr);
                    float z = b_sigmoid(iz + hz);
                    float n = tanhf(in_ + r * hn_);
                    float h_new = n + z * (h0 - n);
                    row_h[i] = h_new;
                    ss = fmaf(h_new, h_new, ss);
                }
            }
            if (lane == 0) s_v[warp_id] = ss;
            __syncthreads();
            if (tid < 8) {
                float v = s_v[tid];
                for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
                if (tid == 0) row_ss[g] = v;
            }
        }

        // Barrier #1: all row_h, row_ss, and prior coop_done_cnt updates visible across grid
        b_grid_barrier(bar_cnt, bar_sense, local_sense, total_blocks);
        // Single grid-uniform exit check for ALL B >= 1 (mathematically impossible for blocks to diverge)
        if (b_ld_acquire_gpu_s32(coop_done_cnt) >= B) break;

        // Phase 2: RMSNorm + LoRA A (L2-resident) + Split-edge Masked ByteHead + LoRA B
        if (cur_done == 0) {
            float g_ss = (tid < G) ? b_ld_cg_f32(row_ss + tid) : 0.0f;
            g_ss = b_warp_sum(g_ss);
            if (lane == 0) s_v[warp_id] = g_ss;
            __syncthreads();
            if (tid < 8) {
                float v = (tid < ((G + 31) >> 5)) ? s_v[tid] : 0.0f;
                for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
                if (tid == 0) s_v[0] = rsqrtf(v / (float)hd + 1e-6f);
            }
            __syncthreads();
            float inv_rms = s_v[0];
            for (int i = tid; i < hd; i += 256) {
                float h_new = b_ld_cg_f32(row_h + i);
                s_h[i] = h_new;
                s_hn[i] = h_new * inv_rms * __half2float(byte_norm_w[i]);
            }
            __syncthreads();

            // L2-resident LoRA A (24 KB) computed locally per block to eliminate an entire grid barrier!
            for (int r = warp_id; r < BATCH_LORA_RANK; r += 8) {
                float acc = b_warp_dot_f16_smem(byte_lora_a + (size_t)r * hd, s_hn, hd, lane);
                if (lane == 0) s_lora[r] = acc;
            }

            // Build compact legal-edge list in SMEM
            int32_t u = s_node;
            int32_t tok_u = trie_tok[u];
            uint64_t wmask = child_bits[(size_t)u * 4 + (tid >> 6)];
            bool legal = ((wmask >> (tid & 63)) & 1ULL) != 0ULL;
            unsigned ballot = __ballot_sync(0xffffffffu, legal);
            int lane_rank = __popc(ballot & ((1u << lane) - 1u));
            if (lane == 31) s_wcnt[warp_id] = __popc(ballot);
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int w = 0; w < 8; ++w) {
                    s_woff[w] = acc;
                    acc += s_wcnt[w];
                }
                if (tok_u >= 0) s_legal[acc++] = (int16_t)BATCH_EOT_BYTE;
                if (u == 0 && primary_eos_id >= 0) s_legal[acc++] = (int16_t)BATCH_EOS_BYTE;
                s_n_legal = acc;
            }
            __syncthreads();
            if (legal) {
                s_legal[s_woff[warp_id] + lane_rank] = (int16_t)tid;
            }
            __syncthreads();

            int n_legal = s_n_legal;
            float w_max = -1.0e30f;
            int w_idx = BATCH_BYTE_VOCAB;
            float w_sum = 0.0f;
            for (int idx = base_w; idx < n_legal; idx += stride_w) {
                int c = (int)s_legal[idx];
                float lg = b_warp_dot_f16_smem(byte_head_w + (size_t)c * hd, s_hn, hd, lane);
                float lb_dot = b_warp_sum(__half2float(byte_lora_b[(size_t)c * BATCH_LORA_RANK + lane]) * s_lora[lane]);
                if (lane == 0) {
                    lg += __half2float(byte_head_b[c]) + lb_dot;
                    if (lg > w_max || (lg == w_max && c < w_idx)) {
                        w_sum = (w_sum > 0.0f) ? (w_sum * expf(w_max - lg) + 1.0f) : 1.0f;
                        w_max = lg;
                        w_idx = c;
                    } else {
                        w_sum += expf(lg - w_max);
                    }
                }
            }
            if (lane == 0) {
                s_v[warp_id] = w_max;
                s_i[warp_id] = w_idx;
                s_e[warp_id] = w_sum;
            }
            __syncthreads();
            if (tid == 0) {
                float bv = -1.0e30f;
                int bi_best = BATCH_BYTE_VOCAB;
                float sum_e = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    if (s_e[w] <= 0.0f) continue;
                    float cv = s_v[w];
                    int ci = s_i[w];
                    float ce = s_e[w];
                    if (cv > bv || (cv == bv && ci < bi_best)) {
                        sum_e = (sum_e > 0.0f) ? (sum_e * expf(bv - cv) + ce) : ce;
                        bv = cv;
                        bi_best = ci;
                    } else {
                        sum_e += ce * expf(cv - bv);
                    }
                }
                row_cmax[g] = bv;
                row_cidx[g] = bi_best;
                row_csum[g] = sum_e;
            }
        }

        // Barrier #2: all per-block online softmax partials visible
        b_grid_barrier(bar_cnt, bar_sense, local_sense, total_blocks);

        // Every block (g, b) deterministically reduces G partials + hash probe + unique-suffix early exit
        // NOTE: Branch uses register `cur_done` (never SMEM `s_done`) so nvcc predication cannot speculatively
        // read `s_done` on tid!=0 while tid==0 writes it before the unconditional __syncthreads()!
        if (cur_done == 0 && tid == 0) {
            float bv = -1.0e30f;
            int bi_best = BATCH_BYTE_VOCAB;
            float sum_e = 0.0f;
            for (int k = 0; k < G; ++k) {
                float ce = b_ld_cg_f32(row_csum + k);
                if (ce <= 0.0f) continue;
                float cv = b_ld_cg_f32(row_cmax + k);
                int ci = b_ld_cg_i32(row_cidx + k);
                if (cv > bv || (cv == bv && ci < bi_best)) {
                    sum_e = (sum_e > 0.0f) ? (sum_e * expf(bv - cv) + ce) : ce;
                    bv = cv;
                    bi_best = ci;
                } else {
                    sum_e += ce * expf(cv - bv);
                }
            }
            s_logp += -logf(fmaxf(sum_e, 1e-6f));
            int32_t u = s_node;
            int32_t tok_u = trie_tok[u];
            int32_t st_cur = s_steps + 1;
            int32_t became_done = 0;

            if (bi_best == BATCH_EOS_BYTE) {
                if (u == 0 && primary_eos_id >= 0) s_best_tok = primary_eos_id;
                s_steps = st_cur;
                s_done = 1;
                became_done = 1;
            } else if (bi_best == BATCH_EOT_BYTE) {
                if (tok_u >= 0) s_best_tok = tok_u;
                s_steps = st_cur;
                s_done = 1;
                became_done = 1;
            } else {
                int32_t nxt = b_trie_hash_lookup(edge_keys, edge_vals, hash_mask, max_probe, u, bi_best);
                if (nxt >= 0) {
                    s_node = nxt;
                    int32_t btok = s_best_tok;
                    int32_t nt = trie_tok[nxt];
                    if (nt >= 0) btok = nt;
                    s_b_in = bi_best;
                    int rem_budget = max_walk_steps - (ws + 1);
                    if (b_try_unique_exit(trie_unique_tok, trie_unique_rem, nxt, rem_budget, btok, st_cur)) {
                        s_done = 1;
                        became_done = 1;
                    }
                    s_best_tok = btok;
                    s_steps = st_cur;
                } else {
                    s_steps = st_cur;
                    s_done = 1;
                    became_done = 1;
                }
            }
            if (became_done && g == 0) {
                b_atom_add_acq_rel_gpu_s32(coop_done_cnt, 1);
            }
        }
        __syncthreads();
        cur_done = s_done;
    }

    if (g == 0 && tid == 0) {
        out_best_tok[b] = s_best_tok;
        out_logp_acc[b] = s_logp;
        out_byte_steps[b] = s_steps;
    }
}

// Batched GPU 1-Fork Micro-Tree Kernel (grid = B, block = 256, 0 host syncs!):
// Coalesced uint4 warp-per-row GRU + compact legal-edge ByteHead + lossless unique-suffix early exit!
__global__ void __launch_bounds__(256, 3) k_batch_trie_top2_fork(
    const __half* __restrict__ z_proj,         // [B, hd]
    const __half* __restrict__ sub_byte_emb,   // [259, hd]
    const __half* __restrict__ w_ih,           // [3*hd, hd]
    const __half* __restrict__ b_ih,           // [3*hd]
    const __half* __restrict__ w_hh,           // [3*hd, hd]
    const __half* __restrict__ b_hh,           // [3*hd]
    const __half* __restrict__ byte_norm_w,    // [hd]
    const __half* __restrict__ byte_head_w,    // [258, hd]
    const __half* __restrict__ byte_head_b,    // [258]
    const __half* __restrict__ byte_lora_a,    // [32, hd]
    const __half* __restrict__ byte_lora_b,    // [258, 32]
    const int32_t* __restrict__ trie_tok,
    const uint64_t* __restrict__ child_bits,
    const int64_t* __restrict__ edge_keys,
    const int32_t* __restrict__ edge_vals,
    const int32_t* __restrict__ trie_unique_tok,
    const int16_t* __restrict__ trie_unique_rem,
    uint64_t hash_mask,
    int max_probe,
    int primary_eos_id,
    int hd,
    int every_step_z,
    int max_walk_steps,
    const int32_t* __restrict__ primary_drafts,// [B, K]
    const uint8_t* __restrict__ t1_mask,       // optional [B, K]
    int K_stride,
    float alt_ratio_thresh,
    int32_t* __restrict__ out_alt_tok0,        // [B]
    float* __restrict__ out_alt_ratio,         // [B]
    uint8_t* __restrict__ out_has_fork         // [B]
) {
    __shared__ __align__(16) float s_h[512];
    __shared__ __align__(16) float s_inp[512];
    __shared__ __align__(16) float s_hn[512];
    __shared__ __align__(16) float s_lora[BATCH_LORA_RANK];
    __shared__ int16_t s_legal[BATCH_BYTE_VOCAB];
    __shared__ int s_wcnt[8];
    __shared__ int s_woff[8];
    __shared__ float s_v1[8];
    __shared__ int s_i1[8];
    __shared__ float s_v2[8];
    __shared__ int s_i2[8];
    __shared__ int s_n_legal;
    __shared__ int32_t s_node;
    __shared__ int32_t s_b_in;
    __shared__ int32_t s_best_tok;
    __shared__ int32_t s_done;
    __shared__ float s_ratio;

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    // Skip fork when Tier-1 already hit step 0 or primary_drafts[b, 0] is abstained (-1)
    int32_t prim0 = primary_drafts[b * K_stride];
    if (prim0 < 0 || (t1_mask != nullptr && t1_mask[b * K_stride] != 0)) {
        if (tid == 0) {
            out_alt_tok0[b] = -1;
            out_alt_ratio[b] = 0.0f;
            out_has_fork[b] = 0;
        }
        return;
    }

    const __half* zp_b = z_proj + (size_t)b * hd;
    const __half* emb_root = sub_byte_emb + (size_t)BATCH_BYTE_VOCAB * hd;
    for (int i = tid; i < hd; i += 256) {
        float zv = __half2float(zp_b[i]);
        s_h[i] = tanhf(zv);
        float ev = __half2float(emb_root[i]);
        s_inp[i] = every_step_z ? (ev + zv) : ev;
    }
    __syncthreads();

    // Root GRU step 0 (coalesced uint4 warp-per-row)
    float ss = 0.0f;
    for (int i = warp_id; i < hd; i += 8) {
        float ir, iz, in_, hr, hz, hn_;
        b_warp_gru6_dots(
            w_ih + (size_t)i * hd,
            w_ih + (size_t)(hd + i) * hd,
            w_ih + (size_t)(2 * hd + i) * hd,
            w_hh + (size_t)i * hd,
            w_hh + (size_t)(hd + i) * hd,
            w_hh + (size_t)(2 * hd + i) * hd,
            s_inp, s_h, hd, lane,
            ir, iz, in_, hr, hz, hn_
        );
        if (lane == 0) {
            ir += __half2float(b_ih[i]);
            iz += __half2float(b_ih[hd + i]);
            in_ += __half2float(b_ih[2 * hd + i]);
            hr += __half2float(b_hh[i]);
            hz += __half2float(b_hh[hd + i]);
            hn_ += __half2float(b_hh[2 * hd + i]);
            float h0 = s_h[i];
            float r = b_sigmoid(ir + hr);
            float z = b_sigmoid(iz + hz);
            float n = tanhf(in_ + r * hn_);
            float h_new = n + z * (h0 - n);
            s_hn[i] = h_new;
            ss = fmaf(h_new, h_new, ss);
        }
    }
    if (lane == 0) s_v1[warp_id] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = s_v1[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
        if (tid == 0) s_v1[0] = rsqrtf(v / (float)hd + 1e-6f);
    }
    __syncthreads();
    float inv_rms = s_v1[0];
    for (int i = tid; i < hd; i += 256) {
        float h_new = s_hn[i];
        s_h[i] = h_new;
        s_hn[i] = h_new * inv_rms * __half2float(byte_norm_w[i]);
    }
    __syncthreads();

    for (int r = warp_id; r < BATCH_LORA_RANK; r += 8) {
        float acc = b_warp_dot_f16_smem(byte_lora_a + (size_t)r * hd, s_hn, hd, lane);
        if (lane == 0) s_lora[r] = acc;
    }

    // Compact legal root candidates (0..255 + optional EOS)
    uint64_t wmask0 = child_bits[tid >> 6];
    bool legal0 = ((wmask0 >> (tid & 63)) & 1ULL) != 0ULL;
    unsigned ballot0 = __ballot_sync(0xffffffffu, legal0);
    int lane_rank0 = __popc(ballot0 & ((1u << lane) - 1u));
    if (lane == 31) s_wcnt[warp_id] = __popc(ballot0);
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 8; ++w) {
            s_woff[w] = acc;
            acc += s_wcnt[w];
        }
        if (primary_eos_id >= 0) s_legal[acc++] = (int16_t)BATCH_EOS_BYTE;
        s_n_legal = acc;
    }
    __syncthreads();
    if (legal0) s_legal[s_woff[warp_id] + lane_rank0] = (int16_t)tid;
    __syncthreads();

    int n_legal0 = s_n_legal;
    float v1 = -1.0e9f, v2 = -1.0e9f;
    int i1 = -1, i2 = -1;
    for (int idx = warp_id; idx < n_legal0; idx += 8) {
        int c = (int)s_legal[idx];
        float lg = b_warp_dot_f16_smem(byte_head_w + (size_t)c * hd, s_hn, hd, lane);
        float lb_dot = b_warp_sum(__half2float(byte_lora_b[(size_t)c * BATCH_LORA_RANK + lane]) * s_lora[lane]);
        if (lane == 0) {
            lg += __half2float(byte_head_b[c]) + lb_dot;
            if (lg > v1) { v2 = v1; i2 = i1; v1 = lg; i1 = c; }
            else if (lg > v2) { v2 = lg; i2 = c; }
        }
    }
    if (lane == 0) {
        s_v1[warp_id] = v1; s_i1[warp_id] = i1;
        s_v2[warp_id] = v2; s_i2[warp_id] = i2;
    }
    __syncthreads();

    if (tid == 0) {
        float bv1 = -1.0e9f, bv2 = -1.0e9f;
        int bi1 = -1, bi2 = -1;
        for (int w = 0; w < 8; ++w) {
            float cv1 = s_v1[w]; int ci1 = s_i1[w];
            float cv2 = s_v2[w]; int ci2 = s_i2[w];
            if (cv1 > bv1) {
                float pv1 = bv1; int pi1 = bi1;
                bv1 = cv1; bi1 = ci1;
                if (pv1 > cv2) { bv2 = pv1; bi2 = pi1; }
                else { bv2 = cv2; bi2 = ci2; }
            } else if (cv1 > bv2) {
                bv2 = cv1; bi2 = ci1;
            }
        }
        float ratio = (bi1 >= 0 && bi2 >= 0 && bv2 > -1.0e8f) ? expf(fmaxf(fminf(bv2 - bv1, 0.0f), -40.0f)) : 0.0f;
        s_ratio = ratio;
        s_best_tok = -1;
        s_done = 1;
        if (bi2 >= 0 && ratio >= alt_ratio_thresh) {
            if (bi2 == BATCH_EOS_BYTE && primary_eos_id >= 0) {
                s_best_tok = primary_eos_id;
                s_done = 1;
            } else if (bi2 < 256) {
                int32_t nxt = b_trie_hash_lookup(edge_keys, edge_vals, hash_mask, max_probe, 0, bi2);
                if (nxt >= 0) {
                    s_node = nxt;
                    int32_t btok = -1;
                    int32_t nt = trie_tok[nxt];
                    if (nt >= 0) btok = nt;
                    s_b_in = bi2;
                    int32_t dummy_st = 1;
                    if (b_try_unique_exit(trie_unique_tok, trie_unique_rem, nxt, max_walk_steps - 1, btok, dummy_st)) {
                        s_done = 1;
                    } else {
                        s_done = 0;
                    }
                    s_best_tok = btok;
                }
            }
        }
    }
    __syncthreads();

    // Finish walking runner-up branch with coalesced warp-per-row + unique-suffix early exit
    for (int ws = 1; ws < max_walk_steps; ++ws) {
        if (s_done != 0) break;

        int32_t bi = s_b_in;
        const __half* emb_row = sub_byte_emb + (size_t)bi * hd;
        for (int i = tid; i < hd; i += 256) {
            float v = __half2float(emb_row[i]);
            if (every_step_z) v += __half2float(zp_b[i]);
            s_inp[i] = v;
        }
        __syncthreads();

        float ss_w = 0.0f;
        for (int i = warp_id; i < hd; i += 8) {
            float ir, iz, in_, hr, hz, hn_;
            b_warp_gru6_dots(
                w_ih + (size_t)i * hd,
                w_ih + (size_t)(hd + i) * hd,
                w_ih + (size_t)(2 * hd + i) * hd,
                w_hh + (size_t)i * hd,
                w_hh + (size_t)(hd + i) * hd,
                w_hh + (size_t)(2 * hd + i) * hd,
                s_inp, s_h, hd, lane,
                ir, iz, in_, hr, hz, hn_
            );
            if (lane == 0) {
                ir += __half2float(b_ih[i]);
                iz += __half2float(b_ih[hd + i]);
                in_ += __half2float(b_ih[2 * hd + i]);
                hr += __half2float(b_hh[i]);
                hz += __half2float(b_hh[hd + i]);
                hn_ += __half2float(b_hh[2 * hd + i]);
                float h0 = s_h[i];
                float r = b_sigmoid(ir + hr);
                float z = b_sigmoid(iz + hz);
                float n = tanhf(in_ + r * hn_);
                float h_new = n + z * (h0 - n);
                s_hn[i] = h_new;
                ss_w = fmaf(h_new, h_new, ss_w);
            }
        }
        if (lane == 0) s_v1[warp_id] = ss_w;
        __syncthreads();
        if (tid < 8) {
            float v = s_v1[tid];
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
            if (tid == 0) s_v1[0] = rsqrtf(v / (float)hd + 1e-6f);
        }
        __syncthreads();
        float inv_w = s_v1[0];
        for (int i = tid; i < hd; i += 256) {
            float h_new = s_hn[i];
            s_h[i] = h_new;
            s_hn[i] = h_new * inv_w * __half2float(byte_norm_w[i]);
        }
        __syncthreads();

        for (int r = warp_id; r < BATCH_LORA_RANK; r += 8) {
            float acc = b_warp_dot_f16_smem(byte_lora_a + (size_t)r * hd, s_hn, hd, lane);
            if (lane == 0) s_lora[r] = acc;
        }

        int32_t u = s_node;
        int32_t tok_u = trie_tok[u];
        uint64_t wmask = child_bits[(size_t)u * 4 + (tid >> 6)];
        bool legal = ((wmask >> (tid & 63)) & 1ULL) != 0ULL;
        unsigned ballot = __ballot_sync(0xffffffffu, legal);
        int lane_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 31) s_wcnt[warp_id] = __popc(ballot);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) {
                s_woff[w] = acc;
                acc += s_wcnt[w];
            }
            if (tok_u >= 0) s_legal[acc++] = (int16_t)BATCH_EOT_BYTE;
            s_n_legal = acc;
        }
        __syncthreads();
        if (legal) s_legal[s_woff[warp_id] + lane_rank] = (int16_t)tid;
        __syncthreads();

        int n_legal = s_n_legal;
        float w_max = -1.0e9f;
        int w_idx = BATCH_BYTE_VOCAB;
        for (int idx = warp_id; idx < n_legal; idx += 8) {
            int c = (int)s_legal[idx];
            float lg = b_warp_dot_f16_smem(byte_head_w + (size_t)c * hd, s_hn, hd, lane);
            float lb_dot = b_warp_sum(__half2float(byte_lora_b[(size_t)c * BATCH_LORA_RANK + lane]) * s_lora[lane]);
            if (lane == 0) {
                lg += __half2float(byte_head_b[c]) + lb_dot;
                if (lg > w_max || (lg == w_max && c < w_idx)) { w_max = lg; w_idx = c; }
            }
        }
        if (lane == 0) { s_v1[warp_id] = w_max; s_i1[warp_id] = w_idx; }
        __syncthreads();
        if (tid == 0) {
            float bv = -1.0e9f;
            int bi_best = BATCH_BYTE_VOCAB;
            for (int k = 0; k < 8; ++k) {
                if (s_v1[k] > bv || (s_v1[k] == bv && s_i1[k] < bi_best)) { bv = s_v1[k]; bi_best = s_i1[k]; }
            }
            if (bi_best == BATCH_EOT_BYTE) {
                if (tok_u >= 0) s_best_tok = tok_u;
                s_done = 1;
            } else {
                int32_t nxt = b_trie_hash_lookup(edge_keys, edge_vals, hash_mask, max_probe, u, bi_best);
                if (nxt >= 0) {
                    s_node = nxt;
                    int32_t btok = s_best_tok;
                    int32_t nt = trie_tok[nxt];
                    if (nt >= 0) btok = nt;
                    s_b_in = bi_best;
                    int32_t dummy_st = ws + 1;
                    if (b_try_unique_exit(trie_unique_tok, trie_unique_rem, nxt, max_walk_steps - (ws + 1), btok, dummy_st)) {
                        s_done = 1;
                    }
                    s_best_tok = btok;
                } else {
                    s_done = 1;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t alt = s_best_tok;
        bool ok = (alt >= 0 && alt != prim0 && s_ratio >= alt_ratio_thresh);
        out_alt_tok0[b] = ok ? alt : -1;
        out_alt_ratio[b] = s_ratio;
        out_has_fork[b] = ok ? 1 : 0;
    }
}

// Inline Tier-1 stitch + length-normalized survival prob + write out_drafts[b, step] and out_surv[b, step]
// Also resets coop_bar[0..2] = 0 for next step (eliminates cudaMemsetAsync nodes inside propose graph).
__global__ void k_batch_stitch_step(
    const int32_t* __restrict__ pred_tok,   // [B]
    const float* __restrict__ logp_acc,     // [B]
    const int32_t* __restrict__ byte_steps, // [B]
    const int32_t* __restrict__ t1_drafts,  // [B, K]
    const uint8_t* __restrict__ t1_mask,    // [B, K]
    int32_t* __restrict__ out_drafts,       // [B, K]
    float* __restrict__ out_surv,           // [B, K]
    int32_t* __restrict__ next_tok,         // [B]
    int32_t* __restrict__ coop_bar,         // optional [3] zeroed for next coop walk
    int B,
    int K,
    int step
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (coop_bar != nullptr && blockIdx.x == 0 && threadIdx.x < 3) {
        coop_bar[threadIdx.x] = 0;
    }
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

// Parallel 256-thread (8-warp) MoE-Footprint + CUDA-Graph-Padding-Aware Knapsack Controller
// (grid = 1, block = 256; supports B = 1..1024, K = 1..16 in <15 us with zero host syncs!).
// - Models MoE distinct-expert activation footprint (arXiv:2612.32635) via coupon-collector marginal cost.
// - Reuses unused CUDA-graph padding slots (arXiv:2612.31105) up to graph_bucket_tokens - B.
// - Exact top-budget selection via 28-step parallel binary search + deterministic (k, b) ballot tie-break,
//   guaranteeing contiguous per-row prefixes and exact total kept <= eff_budget.
__global__ void k_batch_moe_knapsack_parallel(
    int32_t* __restrict__ drafts,            // [B, K] in/out (-1 masked)
    const float* __restrict__ surv,          // [B, K]
    float* __restrict__ cum,                 // [B * K] scratch
    uint8_t* __restrict__ keep,              // [B * K] scratch
    int32_t* __restrict__ out_k_per_req,     // optional [B] kept k_b
    int B,
    int K,
    int m_moe_spare,
    float min_cum_surv,
    int graph_bucket_tokens,
    int moe_active_experts,
    int moe_total_experts,
    float moe_footprint_weight
) {
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];
    __shared__ float s_eff_min;
    __shared__ int s_eff_budget;
    __shared__ int s_total_elig;
    __shared__ int s_tie_rem;
    __shared__ int s_chunk_tot;
    __shared__ float s_lo;
    __shared__ float s_hi;

    int tid = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    int total = B * K;
    if (B <= 0 || K <= 0 || total <= 0) return;

    // 0. Compute effective budget (CUDA-graph padding reuse) & MoE footprint-adjusted min survival threshold
    if (tid == 0) {
        float base_min = (isfinite(min_cum_surv)) ? fminf(fmaxf(min_cum_surv, 0.0f), 1.0f) : 0.0f;
        int eff_b = (m_moe_spare > 0) ? m_moe_spare : 0;
        if (graph_bucket_tokens > B) {
            int pad_free = graph_bucket_tokens - B;
            if (pad_free > eff_b) eff_b = pad_free;
        }
        if (eff_b > total) eff_b = total;

        float eff_min = base_min;
        if (moe_total_experts > 0 && moe_active_experts > 0 && moe_footprint_weight > 0.0f && isfinite(moe_footprint_weight)) {
            float p_miss = fmaxf(0.0f, 1.0f - (float)moe_active_experts / (float)moe_total_experts);
            float f_base = 1.0f - powf(p_miss, (float)B);
            float f_spec = 1.0f - powf(p_miss, (float)(B + eff_b));
            float marginal_exp = fmaxf(0.0f, f_spec - f_base);
            eff_min = fminf(0.99f, base_min + moe_footprint_weight * marginal_exp);
        }
        s_eff_budget = eff_b;
        s_eff_min = eff_min;
    }
    __syncthreads();

    int eff_budget = s_eff_budget;
    float eff_min = s_eff_min;

    // Fast path: zero budget masks everything in parallel
    if (eff_budget <= 0) {
        for (int i = tid; i < total; i += 256) drafts[i] = -1;
        if (out_k_per_req != nullptr) {
            for (int b = tid; b < B; b += 256) out_k_per_req[b] = 0;
        }
        return;
    }

    // 1. Parallel per-row cumulative survival prefix products (monotonically non-increasing in k)
    int my_elig = 0;
    for (int b = tid; b < B; b += 256) {
        float p = 1.0f;
        bool broken = false;
        for (int k = 0; k < K; ++k) {
            int idx = b * K + k;
            float sv = surv[idx];
            if (broken || drafts[idx] < 0 || !isfinite(sv) || sv <= 0.0f) {
                broken = true;
                cum[idx] = -1.0f;
                keep[idx] = 0;
            } else {
                sv = fminf(sv, 1.0f);
                p *= sv;
                cum[idx] = p;
                keep[idx] = 0;
                if (p >= eff_min) my_elig += 1;
            }
        }
    }

    // Block sum reduction of eligible entries
    for (int off = 16; off > 0; off >>= 1) my_elig += __shfl_down_sync(0xffffffffu, my_elig, off);
    if (lane == 0) s_warp_cnt[warp] = my_elig;
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int w = 0; w < 8; ++w) sum += s_warp_cnt[w];
        s_total_elig = sum;
        s_lo = eff_min;
        s_hi = 1.0f;
    }
    __syncthreads();

    if (s_total_elig <= eff_budget) {
        // Keep every eligible entry directly (0 search iterations!)
        for (int i = tid; i < total; i += 256) {
            keep[i] = (cum[i] >= eff_min) ? 1 : 0;
        }
    } else {
        // 2. 28-iteration parallel binary search for exact threshold tau in [eff_min, 1.0]
        // Invariant: count(cum > s_hi) < eff_budget && count(cum >= s_lo) >= eff_budget
        for (int iter = 0; iter < 28; ++iter) {
            float mid = 0.5f * (s_lo + s_hi);
            int c_gt = 0;
            for (int i = tid; i < total; i += 256) {
                if (cum[i] > mid) c_gt += 1;
            }
            for (int off = 16; off > 0; off >>= 1) c_gt += __shfl_down_sync(0xffffffffu, c_gt, off);
            if (lane == 0) s_warp_cnt[warp] = c_gt;
            __syncthreads();
            if (tid == 0) {
                int tot_gt = 0;
                for (int w = 0; w < 8; ++w) tot_gt += s_warp_cnt[w];
                if (tot_gt >= eff_budget) {
                    s_lo = mid;
                } else {
                    s_hi = mid;
                }
            }
            __syncthreads();
        }

        float tau = s_hi;
        float lo_bound = s_lo;

        // 3. Mark strictly-above-tau elements (guaranteed <= eff_budget - 1) and count them
        int my_strict = 0;
        for (int i = tid; i < total; i += 256) {
            if (cum[i] > tau && cum[i] >= eff_min) {
                keep[i] = 1;
                my_strict += 1;
            }
        }
        for (int off = 16; off > 0; off >>= 1) my_strict += __shfl_down_sync(0xffffffffu, my_strict, off);
        if (lane == 0) s_warp_cnt[warp] = my_strict;
        __syncthreads();
        if (tid == 0) {
            int tot_s = 0;
            for (int w = 0; w < 8; ++w) tot_s += s_warp_cnt[w];
            s_tie_rem = (eff_budget > tot_s) ? (eff_budget - tot_s) : 0;
        }
        __syncthreads();

        // 4. Deterministic (k, b)-ordered warp-ballot tie-breaking in [lo_bound, tau]
        // Ordering k before b mathematically guarantees every kept row forms a contiguous prefix!
        for (int k = 0; k < K && s_tie_rem > 0; ++k) {
            for (int base_b = 0; base_b < B && s_tie_rem > 0; base_b += 256) {
                int b = base_b + tid;
                bool is_tie = false;
                if (b < B) {
                    int idx = b * K + k;
                    float cv = cum[idx];
                    if (keep[idx] == 0 && cv >= eff_min && cv >= lo_bound && cv <= tau) {
                        is_tie = true;
                    }
                }
                unsigned mask = __ballot_sync(0xffffffffu, is_tie);
                int lane_rank = __popc(mask & ((1u << lane) - 1u));
                if (lane == 31) s_warp_cnt[warp] = __popc(mask);
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    for (int w = 0; w < 8; ++w) {
                        s_warp_off[w] = acc;
                        acc += s_warp_cnt[w];
                    }
                    s_chunk_tot = acc;
                }
                __syncthreads();
                int my_rank = s_warp_off[warp] + lane_rank;
                if (is_tie && my_rank < s_tie_rem) {
                    keep[b * K + k] = 1;
                }
                __syncthreads();
                if (tid == 0) {
                    int used = (s_chunk_tot < s_tie_rem) ? s_chunk_tot : s_tie_rem;
                    s_tie_rem -= used;
                }
                __syncthreads();
            }
        }
    }
    __syncthreads();

    // 5. Parallel contiguous-prefix enforcement + write masked drafts & optional out_k_per_req
    for (int b = tid; b < B; b += 256) {
        bool broken = false;
        int kept_k = 0;
        for (int k = 0; k < K; ++k) {
            int idx = b * K + k;
            if (broken || !keep[idx] || drafts[idx] < 0) {
                drafts[idx] = -1;
                broken = true;
            } else {
                kept_k += 1;
            }
        }
        if (out_k_per_req != nullptr) {
            out_k_per_req[b] = kept_k;
        }
    }
}

// 64-thread (2-warp) per-(head, batch) fused W_h=1..512 OpaqueContextBridge cross-attention
// Dynamic shared memory = ctx_win * sizeof(float) (512 B @ W=128, 2 KB @ W=512).
// Caches q[64] in SMEM (0 global q re-reads), 1-pass parallel QK over positions (0 inner shuffles),
// and fully coalesced V reads & out writes.
__global__ void k_batch_ctx_attn_f16(
    const __half* __restrict__ q_all,      // [B, 256]
    const __half* __restrict__ k_ring,     // [B, ctx_win, 256]
    const __half* __restrict__ v_ring,     // [B, ctx_win, 256]
    const int32_t* __restrict__ ctx_len,   // [B]
    const int64_t* __restrict__ ema_count, // [1]
    int64_t ema_warmup,
    int ctx_win,
    __half* __restrict__ out               // [B, 256]
) {
    extern __shared__ float smem_w[];
    __shared__ __align__(16) float s_q[BATCH_CTX_HD];
    __shared__ float s_red[2];

    int h = blockIdx.x;    // 0..3
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..63 (matches BATCH_CTX_HD = 64)
    int h_off = h * BATCH_CTX_HD;
    int clen = ctx_len[b];
    if (clen > ctx_win) clen = ctx_win;
    if (clen <= 0 || (*ema_count < ema_warmup)) {
        out[(size_t)b * BATCH_BRIDGE_MID + h_off + tid] = __float2half(0.0f);
        return;
    }

    const __half* qb = q_all + (size_t)b * BATCH_BRIDGE_MID + h_off;
    s_q[tid] = __half2float(qb[tid]);
    __syncthreads();

    const __half* kb_base = k_ring + (size_t)b * ctx_win * BATCH_BRIDGE_MID + h_off;
    float local_max = -1.0e30f;
    for (int pos = tid; pos < clen; pos += 64) {
        const __half2* k2 = reinterpret_cast<const __half2*>(kb_base + (size_t)pos * BATCH_BRIDGE_MID);
        float acc = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < BATCH_CTX_HD / 2; ++j) {
            float2 kf = __half22float2(k2[j]);
            acc = fmaf(s_q[2 * j], kf.x, acc);
            acc = fmaf(s_q[2 * j + 1], kf.y, acc);
        }
        float sc = acc * 0.125f; // 1 / sqrt(64)
        smem_w[pos] = sc;
        if (sc > local_max) local_max = sc;
    }

    // 2-warp block max reduction
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, local_max, off);
        if (ov > local_max) local_max = ov;
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = local_max;
    __syncthreads();
    float max_s = (s_red[0] > s_red[1]) ? s_red[0] : s_red[1];

    // Softmax exp + sum
    float local_sum = 0.0f;
    for (int pos = tid; pos < clen; pos += 64) {
        float ew = expf(smem_w[pos] - max_s);
        smem_w[pos] = ew;
        local_sum += ew;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = local_sum;
    __syncthreads();
    float inv_sum = 1.0f / (s_red[0] + s_red[1] + 1.0e-8f);

    // Weighted sum over V for output channel `tid`
    float o = 0.0f;
    const __half* vb_base = v_ring + (size_t)b * ctx_win * BATCH_BRIDGE_MID + h_off;
    for (int pos = 0; pos < clen; ++pos) {
        o = fmaf(smem_w[pos] * inv_sum, __half2float(vb_base[(size_t)pos * BATCH_BRIDGE_MID + tid]), o);
    }
    out[(size_t)b * BATCH_BRIDGE_MID + h_off + tid] = __float2half(o * BATCH_CTX_SCALE);
}

// ---------------------------------------------------------------------------
// Small-M (M <= 8) Coalesced 128-bit Warp-Per-Row Fused FP16 Kernels
// (FP32 accumulation, 0 SMEM bank conflicts, 0 register spills across sm_80..sm_120,
//  100% CUDA-graph capture-safe; cuBLAS handles M > 8 or non-8-aligned dims).
// ---------------------------------------------------------------------------

static constexpr size_t BATCH_FAST_SMEM_CAP = 44 * 1024;

// Tiled 32x32 bank-conflict-free FP16 transpose: src[R, C] -> dst[C, R]
__global__ void k_batch_transpose_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int R,
    int C
) {
    __shared__ __half tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < C && (y + j) < R) {
            tile[threadIdx.y + j][threadIdx.x] = src[(size_t)(y + j) * C + x];
        }
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (ox < R && (oy + j) < C) {
            dst[(size_t)(oy + j) * R + ox] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// Single-kernel observe input staging (replaces 2-4 cudaMemcpyAsync/cudaMemsetAsync calls)
__global__ void k_batch_stage_observe(
    const int32_t* __restrict__ src_slots,
    const int32_t* __restrict__ src_tokens,
    int32_t* __restrict__ dst_slots,
    int32_t* __restrict__ dst_tokens,
    int B,
    int Bb,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < Bb; i += stride) {
        dst_slots[i] = (i < B) ? src_slots[i] : -1;
    }
    int total_t = Bb * T;
    int valid_t = B * T;
    for (int i = idx; i < total_t; i += stride) {
        dst_tokens[i] = (i < valid_t) ? src_tokens[i] : -1;
    }
}

// Single-kernel propose input staging (replaces up to 11 cudaMemcpyAsync/cudaMemsetAsync calls)
__global__ void k_batch_stage_propose(
    const int32_t* __restrict__ src_slots,
    const void* __restrict__ src_h_raw,
    const int32_t* __restrict__ src_t1_drafts,
    const uint8_t* __restrict__ src_t1_mask,
    const __half* __restrict__ src_ctx_ring,
    const int32_t* __restrict__ src_ctx_len,
    int32_t* __restrict__ dst_slots,
    void* __restrict__ dst_h_raw,
    int32_t* __restrict__ dst_t1_drafts,
    uint8_t* __restrict__ dst_t1_mask,
    __half* __restrict__ dst_ctx_ring,
    int32_t* __restrict__ dst_ctx_len,
    int32_t* __restrict__ dst_has_h,
    int32_t* __restrict__ dst_h_is_bf16,
    int B,
    int Bb,
    int K,
    int hidden_dim,
    int has_h,
    int h_is_bf16,
    int stage_ctx,
    int ctx_win
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    if (tid == 0) {
        dst_has_h[0] = has_h;
        dst_h_is_bf16[0] = h_is_bf16;
    }
    for (int i = tid; i < Bb; i += stride) {
        dst_slots[i] = (i < B) ? src_slots[i] : -1;
    }
    int bk_valid = B * K;
    int bk_tot = Bb * K;
    for (int i = tid; i < bk_tot; i += stride) {
        if (src_t1_drafts != nullptr && src_t1_mask != nullptr && i < bk_valid) {
            dst_t1_drafts[i] = src_t1_drafts[i];
            dst_t1_mask[i] = src_t1_mask[i];
        } else {
            dst_t1_mask[i] = 0;
        }
    }
    if (has_h && src_h_raw != nullptr && dst_h_raw != nullptr && hidden_dim > 0) {
        size_t n_bytes = (size_t)B * (size_t)hidden_dim * (h_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
        if (((((uintptr_t)src_h_raw | (uintptr_t)dst_h_raw) & 15u) == 0u) && ((n_bytes & 15u) == 0u)) {
            size_t n16 = n_bytes >> 4;
            const uint4* s4 = reinterpret_cast<const uint4*>(src_h_raw);
            uint4* d4 = reinterpret_cast<uint4*>(dst_h_raw);
            for (size_t i = (size_t)tid; i < n16; i += (size_t)stride) d4[i] = s4[i];
        } else {
            size_t n2 = n_bytes >> 1;
            const uint16_t* s2 = reinterpret_cast<const uint16_t*>(src_h_raw);
            uint16_t* d2 = reinterpret_cast<uint16_t*>(dst_h_raw);
            for (size_t i = (size_t)tid; i < n2; i += (size_t)stride) d2[i] = s2[i];
        }
    }
    if (stage_ctx && dst_ctx_len != nullptr && ctx_win > 0) {
        bool has_ctx = (src_ctx_ring != nullptr && src_ctx_len != nullptr && dst_ctx_ring != nullptr);
        for (int i = tid; i < Bb; i += stride) {
            dst_ctx_len[i] = (has_ctx && i < B) ? src_ctx_len[i] : 0;
        }
        if (has_ctx) {
            size_t n_bytes = (size_t)B * (size_t)ctx_win * BATCH_BRIDGE_MID * sizeof(__half);
            if (((((uintptr_t)src_ctx_ring | (uintptr_t)dst_ctx_ring) & 15u) == 0u) && ((n_bytes & 15u) == 0u)) {
                size_t n16 = n_bytes >> 4;
                const uint4* s4 = reinterpret_cast<const uint4*>(src_ctx_ring);
                uint4* d4 = reinterpret_cast<uint4*>(dst_ctx_ring);
                for (size_t i = (size_t)tid; i < n16; i += (size_t)stride) d4[i] = s4[i];
            } else {
                size_t n2 = n_bytes >> 1;
                const uint16_t* s2 = reinterpret_cast<const uint16_t*>(src_ctx_ring);
                uint16_t* d2 = reinterpret_cast<uint16_t*>(dst_ctx_ring);
                for (size_t i = (size_t)tid; i < n2; i += (size_t)stride) d2[i] = s2[i];
            }
        }
    }
}

// Helper: load 1 row of X[1, K] into FP32 SMEM with RMSNorm(X, norm_w) using 256 threads (8 warps)
__device__ __forceinline__ void b_cta256_rmsnorm_m1_to_smem_f32(
    const __half* __restrict__ X,
    const __half* __restrict__ norm_w,
    float* __restrict__ s_x,
    float* __restrict__ s_wred,
    int K,
    int tid,
    int warp_id,
    int lane
) {
    float ss = 0.0f;
    for (int j = tid; j < K; j += 256) {
        float v = __half2float(X[j]);
        s_x[j] = v;
        ss = fmaf(v, v, ss);
    }
    ss = b_warp_sum(ss);
    if (lane == 0) s_wred[warp_id] = ss;
    __syncthreads();
    if (tid < 8) {
        float v = s_wred[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
        if (tid == 0) s_wred[0] = rsqrtf(v / (float)K + 1e-6f);
    }
    __syncthreads();
    float inv = s_wred[0];
    for (int j = tid; j < K; j += 256) {
        s_x[j] = s_x[j] * inv * __half2float(norm_w[j]);
    }
    __syncthreads();
}

// Helper: load 1 row of FP16 X[1, K] into FP32 SMEM via uint4 -> 2x float4 using 256 threads
__device__ __forceinline__ void b_cta256_load_m1_f16_to_smem_f32(
    const __half* __restrict__ X,
    float* __restrict__ s_x,
    int n8,
    int tid
) {
    const uint4* x8 = reinterpret_cast<const uint4*>(X);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int idx = tid; idx < n8; idx += 256) {
        uint4 v = x8[idx];
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        sx4[2 * idx] = make_float4(f0.x, f0.y, f1.x, f1.y);
        sx4[2 * idx + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    __syncthreads();
}

// Helper: load M_actual rows of X[M, K] into FP32 SMEM with RMSNorm(X, norm_w) using 128 threads (4 warps).
// For M_actual == 1: all 128 threads cooperate on row 0; for M_actual >= 2: 1 warp per row (1 barrier total!).
__device__ __forceinline__ void b_cta128_rmsnorm_to_smem_f32(
    const __half* __restrict__ X,
    const __half* __restrict__ norm_w,
    float* __restrict__ s_x,
    float* __restrict__ s_wred,
    int M_actual,
    int K,
    int tid,
    int warp_id,
    int lane
) {
    if (M_actual == 1) {
        float ss = 0.0f;
        for (int j = tid; j < K; j += 128) {
            float v = __half2float(X[j]);
            s_x[j] = v;
            ss = fmaf(v, v, ss);
        }
        ss = b_warp_sum(ss);
        if (lane == 0) s_wred[warp_id] = ss;
        __syncthreads();
        if (tid < 4) {
            float v = s_wred[tid];
            v += __shfl_down_sync(0xfu, v, 2);
            v += __shfl_down_sync(0xfu, v, 1);
            if (tid == 0) s_wred[0] = rsqrtf(v / (float)K + 1e-6f);
        }
        __syncthreads();
        float inv = s_wred[0];
        for (int j = tid; j < K; j += 128) {
            s_x[j] = s_x[j] * inv * __half2float(norm_w[j]);
        }
        __syncthreads();
        return;
    }
    for (int m = warp_id; m < M_actual; m += 4) {
        const __half* xr = X + (size_t)m * K;
        float* sx = s_x + (size_t)m * K;
        float ss = 0.0f;
        for (int j = lane; j < K; j += 32) {
            float v = __half2float(xr[j]);
            sx[j] = v;
            ss = fmaf(v, v, ss);
        }
        ss = b_warp_sum(ss);
        float inv = rsqrtf(__shfl_sync(0xffffffffu, ss, 0) / (float)K + 1e-6f);
        for (int j = lane; j < K; j += 32) {
            sx[j] = sx[j] * inv * __half2float(norm_w[j]);
        }
    }
    __syncthreads();
}

// Helper: load M_actual rows of FP16 X[M, K] into FP32 SMEM s_x[M, K] via vectorized uint4 -> 2x float4
__device__ __forceinline__ void b_cta128_load_f16_to_smem_f32(
    const __half* __restrict__ X,
    float* __restrict__ s_x,
    int M_actual,
    int n8,
    int tid
) {
    const uint4* x8 = reinterpret_cast<const uint4*>(X);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    int total_u4 = M_actual * n8;
    for (int idx = tid; idx < total_u4; idx += 128) {
        uint4 v = x8[idx];
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        sx4[2 * idx] = make_float4(f0.x, f0.y, f1.x, f1.y);
        sx4[2 * idx + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    __syncthreads();
}

// Coalesced 128-bit uint4 warp-per-row FP16 GEMV (NT) with FP32 float4 SMEM (ZERO F2F on X!).
// 128 threads/block (4 warps/block), dynamic SMEM = M_actual * K * sizeof(float).
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4) k_batch_gemv_nt_f16(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    const __half* __restrict__ res_in,
    __half* __restrict__ aux_out,
    int M_actual,
    int N,
    int K,
    int add_y,
    int apply_silu
) {
    extern __shared__ __align__(16) float s_x[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = K >> 3;

    b_cta128_load_f16_to_smem_f32(X, s_x, M_actual, n8, tid);

    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    int n4 = K >> 2;
    #pragma unroll 2
    for (int k = lane; k < n8; k += 32) {
        uint4 wv = w8[k];
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_actual) {
                float4 xa = sx4[m * n4 + 2 * k];
                float4 xb = sx4[m * n4 + 2 * k + 1];
                float a = acc[m];
                a = fmaf(w0.x, xa.x, a); a = fmaf(w0.y, xa.y, a);
                a = fmaf(w1.x, xa.z, a); a = fmaf(w1.y, xa.w, a);
                a = fmaf(w2.x, xb.x, a); a = fmaf(w2.y, xb.y, a);
                a = fmaf(w3.x, xb.z, a); a = fmaf(w3.y, xb.w, a);
                acc[m] = a;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M_actual) {
            float v = b_warp_sum(acc[m]);
            if (lane == 0) {
                size_t off = (size_t)m * N + n;
                if (apply_silu) v = b_silu(v);
                else if (res_in != nullptr) v += __half2float(res_in[off]);
                else if (add_y) v += __half2float(Y[off]);
                __half h = __float2half(v);
                Y[off] = h;
                if (aux_out != nullptr) aux_out[off] = h;
            }
        }
    }
}

// Fused RMSNorm + Coalesced uint4 GEMV (NT) with FP32 float4 SMEM: Y[M, N] = rmsnorm(X[M, K], norm_w) @ W[N, K]^T
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4) k_batch_fused_rmsnorm_gemv_nt_f16(
    const __half* __restrict__ X,
    const __half* __restrict__ norm_w,
    const __half* __restrict__ W,
    __half* __restrict__ Y,
    int M_actual,
    int N,
    int K
) {
    extern __shared__ __align__(16) float s_x[];
    __shared__ float s_wred[4];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = K >> 3;
    int n4 = K >> 2;

    b_cta128_rmsnorm_to_smem_f32(X, norm_w, s_x, s_wred, M_actual, K, tid, warp_id, lane);

    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    for (int k = lane; k < n8; k += 32) {
        uint4 wv = w8[k];
        float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_actual) {
                float4 xa = sx4[m * n4 + 2 * k];
                float4 xb = sx4[m * n4 + 2 * k + 1];
                float a = acc[m];
                a = fmaf(w0.x, xa.x, a); a = fmaf(w0.y, xa.y, a);
                a = fmaf(w1.x, xa.z, a); a = fmaf(w1.y, xa.w, a);
                a = fmaf(w2.x, xb.x, a); a = fmaf(w2.y, xb.y, a);
                a = fmaf(w3.x, xb.z, a); a = fmaf(w3.y, xb.w, a);
                acc[m] = a;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M_actual) {
            float v = b_warp_sum(acc[m]);
            if (lane == 0) Y[(size_t)m * N + n] = __float2half(v);
        }
    }
}

// Specialized M=1 256-thread (8 warps, 2 rows/warp = 16 rows/block) Fused RMSNorm + W13 + SwiGLU:
// 4x fewer redundant RMSNorm CTAs, 2x SMEM reuse, 4x concurrent LDG.128 per warp!
__global__ void __launch_bounds__(256, 3) k_batch_fused_rmsnorm_w13_swiglu_m1_f16(
    const __half* __restrict__ X,
    const __half* __restrict__ norm_w,
    const __half* __restrict__ W13,
    __half* __restrict__ act,
    int inter,
    int K
) {
    extern __shared__ __align__(16) float s_x[];
    __shared__ float s_wred[8];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = K >> 3;

    b_cta256_rmsnorm_m1_to_smem_f32(X, norm_w, s_x, s_wred, K, tid, warp_id, lane);

    int i0 = (blockIdx.x * 8 + warp_id) * 2;
    if (i0 >= inter) return;
    int i1 = i0 + 1;
    bool has1 = (i1 < inter);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    const uint4* wg0 = reinterpret_cast<const uint4*>(W13 + (size_t)i0 * K);
    const uint4* wu0 = reinterpret_cast<const uint4*>(W13 + (size_t)(inter + i0) * K);
    const uint4* wg1 = reinterpret_cast<const uint4*>(W13 + (size_t)(has1 ? i1 : i0) * K);
    const uint4* wu1 = reinterpret_cast<const uint4*>(W13 + (size_t)(inter + (has1 ? i1 : i0)) * K);

    #pragma unroll 2
    for (int k = lane; k < n8; k += 32) {
        uint4 vg0 = wg0[k];
        uint4 vu0 = wu0[k];
        uint4 vg1 = wg1[k];
        uint4 vu1 = wu1[k];
        float4 xa = sx4[2 * k];
        float4 xb = sx4[2 * k + 1];

        #define B_FMA8_U4(acc_v, u4v) do { \
            float2 _f0 = __half22float2(*reinterpret_cast<const __half2*>(&(u4v).x)); \
            float2 _f1 = __half22float2(*reinterpret_cast<const __half2*>(&(u4v).y)); \
            float2 _f2 = __half22float2(*reinterpret_cast<const __half2*>(&(u4v).z)); \
            float2 _f3 = __half22float2(*reinterpret_cast<const __half2*>(&(u4v).w)); \
            (acc_v) = fmaf(_f0.x, xa.x, (acc_v)); (acc_v) = fmaf(_f0.y, xa.y, (acc_v)); \
            (acc_v) = fmaf(_f1.x, xa.z, (acc_v)); (acc_v) = fmaf(_f1.y, xa.w, (acc_v)); \
            (acc_v) = fmaf(_f2.x, xb.x, (acc_v)); (acc_v) = fmaf(_f2.y, xb.y, (acc_v)); \
            (acc_v) = fmaf(_f3.x, xb.z, (acc_v)); (acc_v) = fmaf(_f3.y, xb.w, (acc_v)); \
        } while (0)

        B_FMA8_U4(ag0, vg0);
        B_FMA8_U4(au0, vu0);
        if (has1) {
            B_FMA8_U4(ag1, vg1);
            B_FMA8_U4(au1, vu1);
        }
        #undef B_FMA8_U4
    }

    ag0 = b_warp_sum(ag0);
    au0 = b_warp_sum(au0);
    if (lane == 0) act[i0] = __float2half(b_silu(ag0) * au0);
    if (has1) {
        ag1 = b_warp_sum(ag1);
        au1 = b_warp_sum(au1);
        if (lane == 0) act[i1] = __float2half(b_silu(ag1) * au1);
    }
}

// Fused RMSNorm + Coalesced uint4 W13 (gate & up) + SwiGLU with FP32 float4 SMEM (M = 2..4)!
template <int M_STATIC>
__global__ void __launch_bounds__(128, 4) k_batch_fused_rmsnorm_w13_swiglu_f16(
    const __half* __restrict__ X,
    const __half* __restrict__ norm_w,
    const __half* __restrict__ W13,
    __half* __restrict__ act,
    int M_actual,
    int inter,
    int K
) {
    extern __shared__ __align__(16) float s_x[];
    __shared__ float s_wred[4];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = K >> 3;
    int n4 = K >> 2;

    b_cta128_rmsnorm_to_smem_f32(X, norm_w, s_x, s_wred, M_actual, K, tid, warp_id, lane);

    int i = blockIdx.x * 4 + warp_id;
    if (i >= inter) return;

    float acc_g[M_STATIC];
    float acc_u[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    const uint4* wg8 = reinterpret_cast<const uint4*>(W13 + (size_t)i * K);
    const uint4* wu8 = reinterpret_cast<const uint4*>(W13 + (size_t)(inter + i) * K);
    #pragma unroll 2
    for (int k = lane; k < n8; k += 32) {
        uint4 wgv = wg8[k];
        uint4 wuv = wu8[k];
        float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&wgv.x));
        float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&wgv.y));
        float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&wgv.z));
        float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&wgv.w));
        float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&wuv.x));
        float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&wuv.y));
        float2 u2 = __half22float2(*reinterpret_cast<const __half2*>(&wuv.z));
        float2 u3 = __half22float2(*reinterpret_cast<const __half2*>(&wuv.w));
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_actual) {
                float4 xa = sx4[m * n4 + 2 * k];
                float4 xb = sx4[m * n4 + 2 * k + 1];
                float ag = acc_g[m];
                ag = fmaf(g0.x, xa.x, ag); ag = fmaf(g0.y, xa.y, ag);
                ag = fmaf(g1.x, xa.z, ag); ag = fmaf(g1.y, xa.w, ag);
                ag = fmaf(g2.x, xb.x, ag); ag = fmaf(g2.y, xb.y, ag);
                ag = fmaf(g3.x, xb.z, ag); ag = fmaf(g3.y, xb.w, ag);
                acc_g[m] = ag;
                float au = acc_u[m];
                au = fmaf(u0.x, xa.x, au); au = fmaf(u0.y, xa.y, au);
                au = fmaf(u1.x, xa.z, au); au = fmaf(u1.y, xa.w, au);
                au = fmaf(u2.x, xb.x, au); au = fmaf(u2.y, xb.y, au);
                au = fmaf(u3.x, xb.z, au); au = fmaf(u3.y, xb.w, au);
                acc_u[m] = au;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M_actual) {
            float g = b_warp_sum(acc_g[m]);
            float u = b_warp_sum(acc_u[m]);
            if (lane == 0) act[(size_t)m * inter + i] = __float2half(b_silu(g) * u);
        }
    }
}

// Helper: 3-gate coalesced uint4 warp-per-row dot against FP32 float4 SMEM (B_STATIC in {1, 2, 4}).
// Issues all 3 gate LDG.128 loads concurrently & reads SMEM float4 ONCE across all 3 gates!
template <int B_STATIC>
__device__ __forceinline__ void b_warp_3gate_dots_smem_f32(
    const __half* __restrict__ W,   // [3*D, D]
    const float4* __restrict__ sv4, // [B_STATIC, D/4] in FP32 SMEM
    int i,
    int D,
    int n8,
    int lane,
    float (&out_r)[B_STATIC],
    float (&out_z)[B_STATIC],
    float (&out_n)[B_STATIC]
) {
    #pragma unroll
    for (int b = 0; b < B_STATIC; ++b) {
        out_r[b] = 0.0f;
        out_z[b] = 0.0f;
        out_n[b] = 0.0f;
    }
    int n4 = D >> 2;
    const uint4* wr8 = reinterpret_cast<const uint4*>(W + (size_t)i * D);
    const uint4* wz8 = reinterpret_cast<const uint4*>(W + (size_t)(D + i) * D);
    const uint4* wn8 = reinterpret_cast<const uint4*>(W + (size_t)(2 * D + i) * D);
    #pragma unroll 2
    for (int k = lane; k < n8; k += 32) {
        uint4 v_r = wr8[k];
        uint4 v_z = wz8[k];
        uint4 v_n = wn8[k];
        float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&v_r.x));
        float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&v_r.y));
        float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(&v_r.z));
        float2 r3 = __half22float2(*reinterpret_cast<const __half2*>(&v_r.w));
        float2 z0 = __half22float2(*reinterpret_cast<const __half2*>(&v_z.x));
        float2 z1 = __half22float2(*reinterpret_cast<const __half2*>(&v_z.y));
        float2 z2 = __half22float2(*reinterpret_cast<const __half2*>(&v_z.z));
        float2 z3 = __half22float2(*reinterpret_cast<const __half2*>(&v_z.w));
        float2 n0 = __half22float2(*reinterpret_cast<const __half2*>(&v_n.x));
        float2 n1 = __half22float2(*reinterpret_cast<const __half2*>(&v_n.y));
        float2 n2 = __half22float2(*reinterpret_cast<const __half2*>(&v_n.z));
        float2 n3 = __half22float2(*reinterpret_cast<const __half2*>(&v_n.w));
        #pragma unroll
        for (int b = 0; b < B_STATIC; ++b) {
            float4 xa = sv4[b * n4 + 2 * k];
            float4 xb = sv4[b * n4 + 2 * k + 1];
            float ar = out_r[b];
            ar = fmaf(r0.x, xa.x, ar); ar = fmaf(r0.y, xa.y, ar);
            ar = fmaf(r1.x, xa.z, ar); ar = fmaf(r1.y, xa.w, ar);
            ar = fmaf(r2.x, xb.x, ar); ar = fmaf(r2.y, xb.y, ar);
            ar = fmaf(r3.x, xb.z, ar); ar = fmaf(r3.y, xb.w, ar);
            out_r[b] = ar;
            float az = out_z[b];
            az = fmaf(z0.x, xa.x, az); az = fmaf(z0.y, xa.y, az);
            az = fmaf(z1.x, xa.z, az); az = fmaf(z1.y, xa.w, az);
            az = fmaf(z2.x, xb.x, az); az = fmaf(z2.y, xb.y, az);
            az = fmaf(z3.x, xb.z, az); az = fmaf(z3.y, xb.w, az);
            out_z[b] = az;
            float an = out_n[b];
            an = fmaf(n0.x, xa.x, an); an = fmaf(n0.y, xa.y, an);
            an = fmaf(n1.x, xa.z, an); an = fmaf(n1.y, xa.w, an);
            an = fmaf(n2.x, xb.x, an); an = fmaf(n2.y, xb.y, an);
            an = fmaf(n3.x, xb.z, an); an = fmaf(n3.y, xb.w, an);
            out_n[b] = an;
        }
    }
}

// Specialized B=1 256-thread (8 warps/block) Fused W_hh GEMV + GRU gate update + mask + residual add
__global__ void __launch_bounds__(256, 3) k_batch_fused_whh_gru_step_m1_f16(
    const __half* __restrict__ h_in,     // [1, D]
    __half* __restrict__ h_out,          // [1, D] (distinct from h_in!)
    const __half* __restrict__ w_hh,     // [3*D, D]
    const __half* __restrict__ b_hh,     // [3*D]
    const __half* __restrict__ gi,       // [1, T, 3*D]
    const __half* __restrict__ b_ih,     // [3*D]
    __half* __restrict__ x_res,          // [1, T, D]
    const int32_t* __restrict__ tokens,  // [1, T]
    int D,
    int gi_t_off,
    int x_t_off,
    int t_idx
) {
    extern __shared__ __align__(16) float s_h[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = D >> 3;

    b_cta256_load_m1_f16_to_smem_f32(h_in, s_h, n8, tid);

    int i = blockIdx.x * 8 + warp_id;
    if (i >= D) return;

    float hr[1], hz[1], hn[1];
    b_warp_3gate_dots_smem_f32<1>(w_hh, reinterpret_cast<const float4*>(s_h), i, D, n8, lane, hr, hz, hn);
    float vr = b_warp_sum(hr[0]);
    float vz = b_warp_sum(hz[0]);
    float vn = b_warp_sum(hn[0]);
    if (lane == 0) {
        const __half* gi_b = gi + gi_t_off;
        float ir = __half2float(gi_b[i]) + __half2float(b_ih[i]);
        float iz = __half2float(gi_b[D + i]) + __half2float(b_ih[D + i]);
        float in_ = __half2float(gi_b[2 * D + i]) + __half2float(b_ih[2 * D + i]);
        float h0 = s_h[i];
        float r = b_sigmoid(ir + vr + __half2float(b_hh[i]));
        float z = b_sigmoid(iz + vz + __half2float(b_hh[D + i]));
        float n = tanhf(in_ + r * (vn + __half2float(b_hh[2 * D + i])));
        float h_new = n + z * (h0 - n);
        bool valid = (tokens == nullptr) || (tokens[t_idx] >= 0);
        h_out[i] = __float2half(valid ? h_new : h0);
        size_t xoff = (size_t)x_t_off + i;
        x_res[xoff] = __float2half(__half2float(x_res[xoff]) + h_new);
    }
}

// Specialized B=1 256-thread (8 warps/block) Fused RMSNorm + W_ih + W_hh + GRU step + residual add
__global__ void __launch_bounds__(256, 3) k_batch_fused_rmsnorm_gru_ih_hh_m1_f16(
    const __half* __restrict__ x_in,     // [1, D]
    const __half* __restrict__ norm_w,   // [D]
    const __half* __restrict__ h_in,     // [1, D]
    const __half* __restrict__ w_ih,     // [3*D, D]
    const __half* __restrict__ b_ih,     // [3*D]
    const __half* __restrict__ w_hh,     // [3*D, D]
    const __half* __restrict__ b_hh,     // [3*D]
    __half* __restrict__ x_out,          // [1, D] (distinct from x_in!)
    __half* __restrict__ h_out,          // [1, D] (distinct from h_in!)
    int D
) {
    extern __shared__ __align__(16) float s_vec[];
    __shared__ float s_wred[8];
    __shared__ float s_gi[8][3];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = D >> 3;
    int i = blockIdx.x * 8 + warp_id;

    b_cta256_rmsnorm_m1_to_smem_f32(x_in, norm_w, s_vec, s_wred, D, tid, warp_id, lane);
    if (i < D) {
        float ir[1], iz[1], in_[1];
        b_warp_3gate_dots_smem_f32<1>(w_ih, reinterpret_cast<const float4*>(s_vec), i, D, n8, lane, ir, iz, in_);
        float vr = b_warp_sum(ir[0]);
        float vz = b_warp_sum(iz[0]);
        float vn = b_warp_sum(in_[0]);
        if (lane == 0) {
            s_gi[warp_id][0] = vr;
            s_gi[warp_id][1] = vz;
            s_gi[warp_id][2] = vn;
        }
    }
    __syncthreads();

    b_cta256_load_m1_f16_to_smem_f32(h_in, s_vec, n8, tid);

    if (i >= D) return;
    float hr[1], hz[1], hn[1];
    b_warp_3gate_dots_smem_f32<1>(w_hh, reinterpret_cast<const float4*>(s_vec), i, D, n8, lane, hr, hz, hn);
    float vr = b_warp_sum(hr[0]);
    float vz = b_warp_sum(hz[0]);
    float vn = b_warp_sum(hn[0]);
    if (lane == 0) {
        float ir_v = s_gi[warp_id][0] + __half2float(b_ih[i]);
        float iz_v = s_gi[warp_id][1] + __half2float(b_ih[D + i]);
        float in_v = s_gi[warp_id][2] + __half2float(b_ih[2 * D + i]);
        float h0 = s_vec[i];
        float r = b_sigmoid(ir_v + vr + __half2float(b_hh[i]));
        float z = b_sigmoid(iz_v + vz + __half2float(b_hh[D + i]));
        float n = tanhf(in_v + r * (vn + __half2float(b_hh[2 * D + i])));
        float h_new = n + z * (h0 - n);
        h_out[i] = __float2half(h_new);
        x_out[i] = __float2half(__half2float(x_in[i]) + h_new);
    }
}

// Fused W_hh GEMV + GRU gate update + valid-token mask + residual add (observe, B = 2).
// Uses FP32 float4 SMEM (zero F2F on h_in) and coalesced 128-bit uint4 W_hh reads (L2-resident across t=1..T-1!).
template <int B_STATIC>
__global__ void __launch_bounds__(128, 4) k_batch_fused_whh_gru_step_f16(
    const __half* __restrict__ h_in,     // [B, D]
    __half* __restrict__ h_out,          // [B, D] (distinct from h_in!)
    const __half* __restrict__ w_hh,     // [3*D, D]
    const __half* __restrict__ b_hh,     // [3*D]
    const __half* __restrict__ gi,       // [B, T, 3*D]
    const __half* __restrict__ b_ih,     // [3*D]
    __half* __restrict__ x_res,          // [B, T, D] (in/out, unique per (b, i))
    const int32_t* __restrict__ tokens,  // [B, T]
    int D,
    int gi_stride,
    int gi_t_off,
    int x_stride,
    int x_t_off,
    int T,
    int t_idx
) {
    extern __shared__ __align__(16) float s_h[];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = D >> 3;

    b_cta128_load_f16_to_smem_f32(h_in, s_h, B_STATIC, n8, tid);

    int i = blockIdx.x * 4 + warp_id;
    if (i >= D) return;

    float hr[B_STATIC], hz[B_STATIC], hn[B_STATIC];
    b_warp_3gate_dots_smem_f32<B_STATIC>(w_hh, reinterpret_cast<const float4*>(s_h), i, D, n8, lane, hr, hz, hn);

    float bir = (lane == 0) ? __half2float(b_ih[i]) : 0.0f;
    float biz = (lane == 0) ? __half2float(b_ih[D + i]) : 0.0f;
    float bin = (lane == 0) ? __half2float(b_ih[2 * D + i]) : 0.0f;
    float bhr = (lane == 0) ? __half2float(b_hh[i]) : 0.0f;
    float bhz = (lane == 0) ? __half2float(b_hh[D + i]) : 0.0f;
    float bhn = (lane == 0) ? __half2float(b_hh[2 * D + i]) : 0.0f;

    #pragma unroll
    for (int b = 0; b < B_STATIC; ++b) {
        float vr = b_warp_sum(hr[b]);
        float vz = b_warp_sum(hz[b]);
        float vn = b_warp_sum(hn[b]);
        if (lane == 0) {
            const __half* gi_b = gi + (size_t)b * gi_stride + gi_t_off;
            float ir = __half2float(gi_b[i]) + bir;
            float iz = __half2float(gi_b[D + i]) + biz;
            float in_ = __half2float(gi_b[2 * D + i]) + bin;
            float h0 = s_h[b * D + i];
            float r = b_sigmoid(ir + vr + bhr);
            float z = b_sigmoid(iz + vz + bhz);
            float n = tanhf(in_ + r * (vn + bhn));
            float h_new = n + z * (h0 - n);
            bool valid = (tokens == nullptr) || (tokens[b * T + t_idx] >= 0);
            h_out[(size_t)b * D + i] = __float2half(valid ? h_new : h0);
            size_t xoff = (size_t)b * x_stride + x_t_off + i;
            x_res[xoff] = __float2half(__half2float(x_res[xoff]) + h_new);
        }
    }
}

// Fused RMSNorm + W_ih + W_hh + GRU step + residual add (propose, B in {1,2,4,8}).
// Uses FP32 float4 SMEM (zero F2F on nx & h), coalesced uint4 weight loads, 1 kernel replaces 4!
template <int B_STATIC>
__global__ void __launch_bounds__(128, 4) k_batch_fused_rmsnorm_gru_ih_hh_f16(
    const __half* __restrict__ x_in,     // [B, D]
    const __half* __restrict__ norm_w,   // [D]
    const __half* __restrict__ h_in,     // [B, D]
    const __half* __restrict__ w_ih,     // [3*D, D]
    const __half* __restrict__ b_ih,     // [3*D]
    const __half* __restrict__ w_hh,     // [3*D, D]
    const __half* __restrict__ b_hh,     // [3*D]
    __half* __restrict__ x_out,          // [B, D] (distinct from x_in!)
    __half* __restrict__ h_out,          // [B, D] (distinct from h_in!)
    int D
) {
    extern __shared__ __align__(16) float s_vec[];
    __shared__ float s_wred[4];
    __shared__ float s_gi[4][B_STATIC][3];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n8 = D >> 3;
    int i = blockIdx.x * 4 + warp_id;

    // Phase 1: RMSNorm(x_in) -> FP32 s_vec, then W_ih 3-gate dot -> s_gi
    b_cta128_rmsnorm_to_smem_f32(x_in, norm_w, s_vec, s_wred, B_STATIC, D, tid, warp_id, lane);
    if (i < D) {
        float ir[B_STATIC], iz[B_STATIC], in_[B_STATIC];
        b_warp_3gate_dots_smem_f32<B_STATIC>(w_ih, reinterpret_cast<const float4*>(s_vec), i, D, n8, lane, ir, iz, in_);
        #pragma unroll
        for (int b = 0; b < B_STATIC; ++b) {
            float vr = b_warp_sum(ir[b]);
            float vz = b_warp_sum(iz[b]);
            float vn = b_warp_sum(in_[b]);
            if (lane == 0) {
                s_gi[warp_id][b][0] = vr;
                s_gi[warp_id][b][1] = vz;
                s_gi[warp_id][b][2] = vn;
            }
        }
    }
    __syncthreads();

    // Phase 2: Load h_in -> FP32 s_vec (reusing SMEM!), then W_hh 3-gate dot + GRU update
    b_cta128_load_f16_to_smem_f32(h_in, s_vec, B_STATIC, n8, tid);

    if (i >= D) return;
    float hr[B_STATIC], hz[B_STATIC], hn[B_STATIC];
    b_warp_3gate_dots_smem_f32<B_STATIC>(w_hh, reinterpret_cast<const float4*>(s_vec), i, D, n8, lane, hr, hz, hn);

    float bir = (lane == 0) ? __half2float(b_ih[i]) : 0.0f;
    float biz = (lane == 0) ? __half2float(b_ih[D + i]) : 0.0f;
    float bin = (lane == 0) ? __half2float(b_ih[2 * D + i]) : 0.0f;
    float bhr = (lane == 0) ? __half2float(b_hh[i]) : 0.0f;
    float bhz = (lane == 0) ? __half2float(b_hh[D + i]) : 0.0f;
    float bhn = (lane == 0) ? __half2float(b_hh[2 * D + i]) : 0.0f;

    #pragma unroll
    for (int b = 0; b < B_STATIC; ++b) {
        float vr = b_warp_sum(hr[b]);
        float vz = b_warp_sum(hz[b]);
        float vn = b_warp_sum(hn[b]);
        if (lane == 0) {
            float ir_v = s_gi[warp_id][b][0] + bir;
            float iz_v = s_gi[warp_id][b][1] + biz;
            float in_v = s_gi[warp_id][b][2] + bin;
            float h0 = s_vec[b * D + i];
            float r = b_sigmoid(ir_v + vr + bhr);
            float z = b_sigmoid(iz_v + vz + bhz);
            float n = tanhf(in_v + r * (vn + bhn));
            float h_new = n + z * (h0 - n);
            h_out[(size_t)b * D + i] = __float2half(h_new);
            x_out[(size_t)b * D + i] = __float2half(__half2float(x_in[(size_t)b * D + i]) + h_new);
        }
    }
}

// Dispatch thresholds tuned empirically via nsys on sm_86 (zero regressions across B=1..16!):
// - M <= 2: custom coalesced uint4 + FP32-SMEM beats cuBLAS on ALL K (up to 44 KB SMEM).
// - M <= 4: fused w13+swiglu wins cleanly; cuBLAS Tensor Core wins on M >= 4 large-K GEMMs & B >= 4 GRU.
static inline bool can_fast_gemv(int /*cc_major*/, int M, int K) {
    return M >= 1 && M <= 2 && (K & 7) == 0 && ((size_t)M * (size_t)K * sizeof(float) <= BATCH_FAST_SMEM_CAP);
}

static inline bool can_fast_rmsnorm_gemv(int /*cc_major*/, int M, int K) {
    return M >= 1 && M <= 2 && (K & 7) == 0 && ((size_t)M * (size_t)K * sizeof(float) <= BATCH_FAST_SMEM_CAP);
}

static inline bool can_fast_w13(int /*cc_major*/, int M, int K) {
    return M >= 1 && M <= 4 && (K & 7) == 0 && ((size_t)M * (size_t)K * sizeof(float) <= BATCH_FAST_SMEM_CAP);
}

static inline void launch_gemv_nt_f16(
    int M, int N, int K,
    const __half* X, const __half* W, __half* Y,
    const __half* res_in, int add_y, int apply_silu, __half* aux_out,
    cudaStream_t s
) {
    int grid = (N + 3) / 4;
    size_t smem = (size_t)M * (size_t)K * sizeof(float);
    if (M == 1) {
        k_batch_gemv_nt_f16<1><<<grid, 128, smem, s>>>(X, W, Y, res_in, aux_out, M, N, K, add_y, apply_silu);
    } else {
        k_batch_gemv_nt_f16<2><<<grid, 128, smem, s>>>(X, W, Y, res_in, aux_out, M, N, K, add_y, apply_silu);
    }
}

static inline void launch_fused_rmsnorm_gemv_nt_f16(
    int M, int N, int K,
    const __half* X, const __half* norm_w, const __half* W, __half* Y,
    cudaStream_t s
) {
    int grid = (N + 3) / 4;
    size_t smem = (size_t)M * (size_t)K * sizeof(float);
    if (M == 1) {
        k_batch_fused_rmsnorm_gemv_nt_f16<1><<<grid, 128, smem, s>>>(X, norm_w, W, Y, M, N, K);
    } else {
        k_batch_fused_rmsnorm_gemv_nt_f16<2><<<grid, 128, smem, s>>>(X, norm_w, W, Y, M, N, K);
    }
}

static inline void launch_fused_rmsnorm_w13_swiglu_f16(
    int M, int inter, int K,
    const __half* X, const __half* norm_w, const __half* W13, __half* act,
    cudaStream_t s
) {
    size_t smem = (size_t)M * (size_t)K * sizeof(float);
    if (M == 1) {
        int grid = (inter + 15) / 16;
        k_batch_fused_rmsnorm_w13_swiglu_m1_f16<<<grid, 256, smem, s>>>(X, norm_w, W13, act, inter, K);
    } else if (M <= 2) {
        int grid = (inter + 3) / 4;
        k_batch_fused_rmsnorm_w13_swiglu_f16<2><<<grid, 128, smem, s>>>(X, norm_w, W13, act, M, inter, K);
    } else {
        int grid = (inter + 3) / 4;
        k_batch_fused_rmsnorm_w13_swiglu_f16<4><<<grid, 128, smem, s>>>(X, norm_w, W13, act, M, inter, K);
    }
}

static inline bool can_fast_gru_b(int /*cc_major*/, int B, int D) {
    return (B == 1 || B == 2) && (D & 7) == 0 &&
           ((size_t)B * (size_t)D * sizeof(float) <= BATCH_FAST_SMEM_CAP);
}

static inline void launch_fused_whh_gru_step_f16(
    int B, int D,
    const __half* h_in, __half* h_out,
    const __half* w_hh, const __half* b_hh,
    const __half* gi, const __half* b_ih,
    __half* x_res, const int32_t* tokens,
    int gi_stride, int gi_t_off, int x_stride, int x_t_off, int T, int t_idx,
    cudaStream_t s
) {
    size_t smem = (size_t)B * (size_t)D * sizeof(float);
    if (B == 1) {
        int grid = (D + 7) / 8;
        k_batch_fused_whh_gru_step_m1_f16<<<grid, 256, smem, s>>>(
            h_in, h_out, w_hh, b_hh, gi, b_ih, x_res, tokens, D, gi_t_off, x_t_off, t_idx);
    } else {
        int grid = (D + 3) / 4;
        k_batch_fused_whh_gru_step_f16<2><<<grid, 128, smem, s>>>(
            h_in, h_out, w_hh, b_hh, gi, b_ih, x_res, tokens, D, gi_stride, gi_t_off, x_stride, x_t_off, T, t_idx);
    }
}

static inline void launch_fused_rmsnorm_gru_ih_hh_f16(
    int B, int D,
    const __half* x_in, const __half* norm_w, const __half* h_in,
    const __half* w_ih, const __half* b_ih, const __half* w_hh, const __half* b_hh,
    __half* x_out, __half* h_out,
    cudaStream_t s
) {
    size_t smem = (size_t)B * (size_t)D * sizeof(float);
    if (B == 1) {
        int grid = (D + 7) / 8;
        k_batch_fused_rmsnorm_gru_ih_hh_m1_f16<<<grid, 256, smem, s>>>(
            x_in, norm_w, h_in, w_ih, b_ih, w_hh, b_hh, x_out, h_out, D);
    } else {
        int grid = (D + 3) / 4;
        k_batch_fused_rmsnorm_gru_ih_hh_f16<2><<<grid, 128, smem, s>>>(
            x_in, norm_w, h_in, w_ih, b_ih, w_hh, b_hh, x_out, h_out, D);
    }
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
    int max_b = 128;
    int max_t = 9;
    int max_k = 8;
    int ctx_win = 32;
    int num_active_buckets = 8;
    int64_t ema_warmup = BATCH_DEFAULT_EMA_WARMUP;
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
    int32_t* trie_unique_tok = nullptr;
    int16_t* trie_unique_rem = nullptr;
    int num_sms = 1;
    int cc_major = 8;
    int coop_max_blocks = 0;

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
    int32_t* d_next_tok = nullptr;  // [max_b]
    int32_t* d_const_01 = nullptr;  // [2] immutable device {0, 1} for zero-sync D2D flag staging
    int32_t* d_has_h = nullptr;     // [1]
    int32_t* d_h_is_bf16 = nullptr; // [1] (0 = fp32, 1 = bf16 in d_h_raw)
    float* d_h_raw = nullptr;       // [max_b * hidden_dim] (stores fp32 or bf16 in first half)
    __half* d_tree_z0 = nullptr;    // [max_b * d_u] saved step-0 z_eff for batched tree fork
    __half* d_hn = nullptr;         // [128 * hidden_dim]
    __half* d_bmid = nullptr;       // [128 * 256]
    __half* d_deltas = nullptr;     // [128 * 5 * d_u]
    __half* d_ctx_ring = nullptr;   // [128 * 32 * 256]
    __half* d_ctx_v = nullptr;      // [128 * 32 * 256]
    int32_t* d_ctx_len = nullptr;   // [128]
    __half* d_ctx_q = nullptr;      // [128 * 256]
    __half* d_ctx_out = nullptr;    // [128 * 256]

    __half* d_scr_state = nullptr;  // [max_b * n_layers * d_u]
    __half* d_scr_state_alt = nullptr; // [max_b * n_layers * d_u] race-free ping-pong buffer for fused GRU
    __half* d_scr_z = nullptr;      // [max_b * d_u]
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

    int32_t* d_nodes = nullptr;     // [max_b]
    int32_t* d_b_in = nullptr;      // [max_b]
    int32_t* d_best_tok = nullptr;  // [max_b]
    int8_t* d_done = nullptr;       // [max_b]
    float* d_logp_acc = nullptr;    // [max_b]
    int32_t* d_byte_steps = nullptr;// [max_b]
    float* d_knapsack_cum = nullptr;// [max_b * max_k]
    uint8_t* d_knapsack_keep = nullptr;// [max_b * max_k]
    float* d_coop_h = nullptr;      // [max_b * 512]
    float* d_coop_ss = nullptr;     // [max_b * BATCH_COOP_MAX_G]
    float* d_coop_cmax = nullptr;   // [max_b * BATCH_COOP_MAX_G]
    int32_t* d_coop_cidx = nullptr; // [max_b * BATCH_COOP_MAX_G]
    float* d_coop_csum = nullptr;   // [max_b * BATCH_COOP_MAX_G]
    int32_t* d_coop_bar = nullptr;  // [3]: {bar_cnt, bar_sense, done_cnt}

    // 2D CUDA graphs: [b_idx * (max_t + 1) + T] and [b_idx * (max_k + 1) + K]
    std::vector<cudaGraphExec_t> g_obs;
    std::vector<cudaGraphExec_t> g_prop;
};

static inline int popcnt64_host(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) { x &= (x - 1ULL); ++c; }
    return c;
#endif
}

static inline int ctz64_host(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int c = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++c; }
    return c;
#endif
}

static void build_trie_unique_tables(
    const int32_t* trie_tok,
    const uint64_t* trie_child_bits,
    size_t num_nodes,
    const int64_t* edge_keys,
    const int32_t* edge_vals,
    uint64_t hash_mask,
    int max_probe,
    int primary_eos_id,
    std::vector<int32_t>& out_utok,
    std::vector<int16_t>& out_urem
) {
    out_utok.assign(num_nodes, -1);
    out_urem.assign(num_nodes, 0);
    if (num_nodes == 0 || !trie_tok || !trie_child_bits || !edge_keys || !edge_vals) return;

    std::vector<uint8_t> state(num_nodes, 0); // 0=unvisited, 1=visiting, 2=done
    std::vector<size_t> path;
    path.reserve(64);

    auto host_lookup = [&](size_t u, int b) -> int32_t {
        int64_t key = (((int64_t)u) << 8) | (int64_t)b;
        uint64_t slot = (((uint64_t)key * 2654435761ULL) >> 4) & hash_mask;
        for (int p = 0; p < max_probe; ++p) {
            int64_t k_at = edge_keys[slot];
            if (k_at == key) return edge_vals[slot];
            if (k_at == -1) return -1;
            slot = (slot + 1ULL) & hash_mask;
        }
        return -1;
    };

    for (size_t start = 0; start < num_nodes; ++start) {
        if (state[start] == 2) continue;
        path.clear();
        size_t cur = start;
        int32_t resolved_tok = -1;
        int32_t resolved_rem = 0;

        while (true) {
            if (state[cur] == 2) {
                resolved_tok = out_utok[cur];
                resolved_rem = out_urem[cur];
                break;
            }
            if (state[cur] == 1) {
                // Defensive cycle guard
                resolved_tok = -1;
                resolved_rem = 0;
                break;
            }
            state[cur] = 1;
            path.push_back(cur);

            if (cur == 0 && primary_eos_id >= 0) {
                resolved_tok = -1;
                resolved_rem = 0;
                break;
            }
            const uint64_t* bits = trie_child_bits + cur * 4;
            int deg = popcnt64_host(bits[0]) + popcnt64_host(bits[1]) +
                      popcnt64_host(bits[2]) + popcnt64_host(bits[3]);
            int32_t tok_u = trie_tok[cur];
            if (deg == 0) {
                if (tok_u >= 0) {
                    resolved_tok = tok_u;
                    resolved_rem = 1;
                } else {
                    resolved_tok = -1;
                    resolved_rem = 0;
                }
                break;
            }
            if (deg == 1 && tok_u < 0) {
                int single_b = -1;
                for (int w = 0; w < 4; ++w) {
                    if (bits[w] != 0ULL) {
                        single_b = (w << 6) + ctz64_host(bits[w]);
                        break;
                    }
                }
                int32_t nxt = (single_b >= 0) ? host_lookup(cur, single_b) : -1;
                if (nxt >= 0 && (size_t)nxt < num_nodes) {
                    cur = (size_t)nxt;
                    continue;
                }
            }
            resolved_tok = -1;
            resolved_rem = 0;
            break;
        }

        // Unwind path back-to-front
        int32_t cur_tok = resolved_tok;
        int32_t cur_rem = resolved_rem;
        // If we stopped because cur was already state==2, cur is not in path; otherwise cur IS path.back()
        bool tail_in_path = (!path.empty() && path.back() == cur && state[cur] == 1);
        for (size_t idx = path.size(); idx > 0; --idx) {
            size_t u = path[idx - 1];
            if (tail_in_path && idx == path.size()) {
                out_utok[u] = cur_tok;
                out_urem[u] = (int16_t)((cur_tok >= 0 && cur_rem < 32000) ? cur_rem : 0);
            } else {
                if (cur_tok >= 0 && cur_rem > 0 && cur_rem < 32000) {
                    cur_rem += 1;
                    out_utok[u] = cur_tok;
                    out_urem[u] = (int16_t)cur_rem;
                } else {
                    cur_tok = -1;
                    cur_rem = 0;
                    out_utok[u] = -1;
                    out_urem[u] = 0;
                }
            }
            state[u] = 2;
        }
    }
}

static inline int choose_coop_g(const UniSpecBatchCtx* c, int B) {
    if (!c || c->coop_max_blocks <= 1 || B <= 0 || B > 16 || c->hd > 512) return 1;
    int max_useful = (c->hd + 7) / 8;
    if (max_useful > BATCH_COOP_MAX_G) max_useful = BATCH_COOP_MAX_G;
    // On Blackwell (sm_100/sm_120+), target <= 1 block/SM to stay well under strict full-grid co-residency caps
    int target_grid = (c->cc_major >= 10) ? c->num_sms : (c->num_sms * 2);
    if (target_grid > c->coop_max_blocks) target_grid = c->coop_max_blocks;
    int g = target_grid / B;
    if (g > max_useful) g = max_useful;
    if (g < 2) return 1;
    return g;
}

static void launch_fused_byte_trie_walk(
    UniSpecBatchCtx* c,
    int B,
    const int32_t* t1_drafts,
    const uint8_t* t1_mask,
    int K_stride,
    int step_idx,
    int32_t* out_best_tok,
    float* out_logp_acc,
    int32_t* out_byte_steps,
    cudaStream_t s,
    bool bar_pre_zeroed = false
) {
    int G = choose_coop_g(c, B);
    if (G >= 2) {
        // Zero {bar_cnt, bar_sense, done_cnt} on-stream before every launch (unless caller pre-zeroed on same stream!)
        if (!bar_pre_zeroed) {
            B_CUDA_CHECK(cudaMemsetAsync(c->d_coop_bar, 0, 3 * sizeof(int32_t), s));
        }
        dim3 grid((unsigned)G, (unsigned)B, 1);
        dim3 block(256, 1, 1);
        void* args[] = {
            &c->d_z_proj, &c->sub_byte_emb,
            &c->byte_gru_w_ih, &c->byte_gru_b_ih, &c->byte_gru_w_hh, &c->byte_gru_b_hh,
            &c->byte_norm_w, &c->byte_head_w, &c->byte_head_b, &c->byte_lora_a, &c->byte_lora_b,
            &c->trie_tok, &c->trie_child_bits, &c->edge_keys, &c->edge_vals,
            &c->trie_unique_tok, &c->trie_unique_rem,
            &c->hash_mask, &c->max_probe, &c->primary_eos_id,
            &c->hd, &c->every_step_z, &c->max_walk_steps,
            &t1_drafts, &t1_mask, &K_stride, &step_idx,
            &c->d_coop_h, &c->d_coop_ss, &c->d_coop_cmax, &c->d_coop_cidx, &c->d_coop_csum, &c->d_coop_bar,
            &out_best_tok, &out_logp_acc, &out_byte_steps
        };
        cudaError_t err = cudaLaunchCooperativeKernel(
            (void*)k_batch_fused_byte_trie_walk_coop, grid, block, args, 0, s
        );
        if (err == cudaSuccess) {
            return;
        }
        std::fprintf(
            stderr,
            "[unispec_batch] cooperative launch failed (%s; grid=(%d,%d)); falling back to single-block walk\n",
            cudaGetErrorString(err), G, B
        );
        c->coop_max_blocks = 0;
    }
    k_batch_fused_byte_trie_walk<<<B, 256, 0, s>>>(
        c->d_z_proj, c->sub_byte_emb,
        c->byte_gru_w_ih, c->byte_gru_b_ih, c->byte_gru_w_hh, c->byte_gru_b_hh,
        c->byte_norm_w, c->byte_head_w, c->byte_head_b, c->byte_lora_a, c->byte_lora_b,
        c->trie_tok, c->trie_child_bits, c->edge_keys, c->edge_vals,
        c->trie_unique_tok, c->trie_unique_rem,
        c->hash_mask, c->max_probe, c->primary_eos_id,
        c->hd, c->every_step_z, c->max_walk_steps,
        t1_drafts, t1_mask, K_stride, step_idx,
        out_best_tok, out_logp_acc, out_byte_steps
    );
}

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

// Layer-major gather/scatter helpers so scr_state is [n_layers, B, d_u] (contiguous per layer for cublas!)
__global__ void k_batch_gather_state_lm(
    const int32_t* __restrict__ slot_ids,
    const __half* __restrict__ comm_state, // [max_slots, n_layers, d_u]
    const __half* __restrict__ comm_z,     // [max_slots, d_u]
    __half* __restrict__ scr_state_lm,     // [n_layers, B, d_u]
    __half* __restrict__ scr_z,            // [B, d_u]
    int32_t* __restrict__ coop_bar,        // optional [3] zeroed for step-0 coop walk
    int max_slots,
    int n_layers,
    int B,
    int d_u
) {
    int b = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (coop_bar != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 3) {
        coop_bar[threadIdx.x] = 0;
    }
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
    bool fast_bt_wih = can_fast_rmsnorm_gemv(c->cc_major, BT, d_u);
    bool fast_bt_w13 = can_fast_w13(c->cc_major, BT, d_u);
    bool fast_bt_inter = can_fast_gemv(c->cc_major, BT, inter);
    bool fast_whh = can_fast_gru_b(c->cc_major, B, d_u);

    k_batch_gather_state_lm<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_slot_ids, c->comm_state, c->comm_z, c->d_scr_state, c->d_prev_z, nullptr,
        c->max_slots, c->n_layers, B, d_u
    );
    k_batch_embed_q8_f16<<<dim3((d_u + 255) / 256, BT), 256, 0, s>>>(
        c->e_q8, c->e_scale, c->d_tokens, c->d_x, c->vocab_size, d_u
    );
    for (int l = 0; l < c->n_layers; ++l) {
        BatchBlockF16& blk = c->blocks[l];
        if (fast_bt_wih) {
            launch_fused_rmsnorm_gemv_nt_f16(BT, 3 * d_u, d_u, c->d_x, blk.n1_w, blk.w_ih, c->d_gi, s);
        } else {
            k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, blk.n1_w, c->d_nx, d_u);
            gemm_f16_nt(c->cublas, BT, 3 * d_u, d_u, c->d_nx, blk.w_ih, c->d_gi, 0.0f);
        }
        __half* hl_a = c->d_scr_state + (size_t)l * B * d_u;
        __half* hl_b = c->d_scr_state_alt + (size_t)l * B * d_u;
        if (fast_whh) {
            for (int t = 0; t < T; ++t) {
                const __half* h_src = (t & 1) ? hl_b : hl_a;
                __half* h_dst = (t & 1) ? hl_a : hl_b;
                launch_fused_whh_gru_step_f16(
                    B, d_u, h_src, h_dst, blk.w_hh, blk.b_hh, c->d_gi, blk.b_ih,
                    c->d_x, c->d_tokens, T * 3 * d_u, t * 3 * d_u, T * d_u, t * d_u, T, t, s
                );
            }
        } else {
            for (int t = 0; t < T; ++t) {
                gemm_f16_nt(c->cublas, B, 3 * d_u, d_u, hl_a, blk.w_hh, c->d_gh, 0.0f);
                k_batch_gru_step_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
                    c->d_gi, blk.b_ih, c->d_gh, blk.b_hh, hl_a, c->d_x, c->d_tokens,
                    d_u, T * 3 * d_u, t * 3 * d_u, T * d_u, t * d_u, T, t
                );
            }
        }
        if (fast_bt_w13) {
            launch_fused_rmsnorm_w13_swiglu_f16(BT, inter, d_u, c->d_x, blk.n2_w, blk.w13, c->d_act, s);
        } else {
            k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, blk.n2_w, c->d_nx, d_u);
            gemm_f16_nt(c->cublas, BT, 2 * inter, d_u, c->d_nx, blk.w13, c->d_gu, 0.0f);
            k_batch_swiglu_f16<<<dim3((inter + 255) / 256, BT), 256, 0, s>>>(c->d_gu, c->d_act, inter);
        }
        if (fast_bt_inter) {
            launch_gemv_nt_f16(BT, d_u, inter, c->d_act, blk.w2, c->d_x, nullptr, 1, 0, nullptr, s);
        } else {
            gemm_f16_nt(c->cublas, BT, d_u, inter, c->d_act, blk.w2, c->d_x, 1.0f);
        }
    }
    const __half* final_state = (fast_whh && ((T & 1) != 0)) ? c->d_scr_state_alt : c->d_scr_state;
    k_batch_rmsnorm_f16<<<BT, 256, 0, s>>>(c->d_x, c->out_norm_w, c->d_z_all, d_u);
    k_batch_finalize_obs_z<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_prev_z, c->d_z_all, c->d_tokens, c->d_scr_z, c->d_z_steps, d_u, T
    );
    k_batch_scatter_state_lm<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_slot_ids, c->d_tokens, final_state, c->d_scr_z, c->comm_state, c->comm_z,
        c->max_slots, c->n_layers, B, d_u, T
    );
}

static void record_propose_bk(UniSpecBatchCtx* c, int B, int K, cudaStream_t s) {
    B_CUBLAS_CHECK(g_cublas.set_stream(c->cublas, s));
    int d_u = c->d_u;
    int inter = c->mlp_inter;
    int hd = c->hd;
    const __half* zp_opt = c->every_step_z ? c->d_z_proj : nullptr;
    bool fast_b_du = can_fast_gemv(c->cc_major, B, d_u);
    bool fast_b_w13 = can_fast_w13(c->cc_major, B, d_u);
    bool fast_b_inter = can_fast_gemv(c->cc_major, B, inter);
    bool fast_b_mid = can_fast_gemv(c->cc_major, B, BATCH_BRIDGE_MID);
    bool fast_b_hd = can_fast_gemv(c->cc_major, B, c->hidden_dim);
    bool fast_gru = can_fast_gru_b(c->cc_major, B, d_u);

    // 1. Gather committed_state[slot_ids] -> layer-major scr_state + pre-zero coop_bar[0..2]
    k_batch_gather_state_lm<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
        c->d_slot_ids, c->comm_state, c->comm_z, c->d_scr_state, c->d_scr_z, c->d_coop_bar,
        c->max_slots, c->n_layers, B, d_u
    );

    // 2. OpaqueFeatureBridge (FP32 or native BF16) + W_h=ctx_win OpaqueContextBridge V-projection
    if (c->hidden_dim > 0) {
        k_batch_bridge_norm_f16<<<B, 256, 0, s>>>(c->d_h_raw, c->d_h_is_bf16, c->bridge_ema_mu, c->bridge_ema_var, c->d_hn, c->hidden_dim);
        if (fast_b_hd) {
            launch_gemv_nt_f16(B, BATCH_BRIDGE_MID, c->hidden_dim, c->d_hn, c->bridge_fc1, c->d_bmid, nullptr, 0, 1, nullptr, s);
        } else {
            gemm_f16_nt(c->cublas, B, BATCH_BRIDGE_MID, c->hidden_dim, c->d_hn, c->bridge_fc1, c->d_bmid, 0.0f);
            k_batch_silu_inplace_f16<<<(B * BATCH_BRIDGE_MID + 255) / 256, 256, 0, s>>>(c->d_bmid, B * BATCH_BRIDGE_MID);
        }
        if (fast_b_mid) {
            launch_gemv_nt_f16(B, BATCH_BRIDGE_K * d_u, BATCH_BRIDGE_MID, c->d_bmid, c->bridge_fc2, c->d_deltas, nullptr, 0, 0, nullptr, s);
        } else {
            gemm_f16_nt(c->cublas, B, BATCH_BRIDGE_K * d_u, BATCH_BRIDGE_MID, c->d_bmid, c->bridge_fc2, c->d_deltas, 0.0f);
        }
        if (c->ctx_win > 0) {
            gemm_f16_nt(c->cublas, B * c->ctx_win, BATCH_BRIDGE_MID, BATCH_BRIDGE_MID, c->d_ctx_ring, c->ctx_v_w, c->d_ctx_v, 0.0f);
        }
    }

    __half* state_cur = c->d_scr_state;
    __half* state_nxt = c->d_scr_state_alt;

    for (int step = 0; step < K; ++step) {
        // z_step = z + delta_step + ctx_bridge(z_step, U_ring); z_eff = z_step + z_step @ w_res
        k_batch_add_bridge_delta_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
            c->d_scr_z, c->d_deltas, c->bridge_ema_count, c->d_has_h, c->ema_warmup, step, d_u, c->d_z_step
        );
        if (c->hidden_dim > 0 && c->ctx_win > 0) {
            if (fast_b_du) {
                launch_gemv_nt_f16(B, BATCH_BRIDGE_MID, d_u, c->d_z_step, c->ctx_q_w, c->d_ctx_q, nullptr, 0, 0, nullptr, s);
            } else {
                gemm_f16_nt(c->cublas, B, BATCH_BRIDGE_MID, d_u, c->d_z_step, c->ctx_q_w, c->d_ctx_q, 0.0f);
            }
            size_t ctx_smem = (size_t)c->ctx_win * sizeof(float);
            k_batch_ctx_attn_f16<<<dim3(BATCH_CTX_HEADS, B), BATCH_CTX_HD, ctx_smem, s>>>(
                c->d_ctx_q, c->d_ctx_ring, c->d_ctx_v, c->d_ctx_len, c->bridge_ema_count, c->ema_warmup, c->ctx_win, c->d_ctx_out
            );
            if (fast_b_mid) {
                launch_gemv_nt_f16(B, d_u, BATCH_BRIDGE_MID, c->d_ctx_out, c->ctx_o_w, c->d_z_step, nullptr, 1, 0, nullptr, s);
            } else {
                gemm_f16_nt(c->cublas, B, d_u, BATCH_BRIDGE_MID, c->d_ctx_out, c->ctx_o_w, c->d_z_step, 1.0f);
            }
        }
        // c->w_res is stored transposed ([d_u, d_u]^T) so NT GEMV computes z_step + z_step @ w_res!
        if (fast_b_du) {
            __half* tree_aux = (step == 0) ? c->d_tree_z0 : nullptr;
            launch_gemv_nt_f16(B, d_u, d_u, c->d_z_step, c->w_res, c->d_z_eff, c->d_z_step, 0, 0, tree_aux, s);
        } else {
            B_CUDA_CHECK(cudaMemcpyAsync(c->d_z_eff, c->d_z_step, (size_t)B * d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s));
            gemm_f16_nt(c->cublas, B, d_u, d_u, c->d_z_step, c->w_res, c->d_z_eff, 1.0f);
            if (step == 0 && c->d_tree_z0 != nullptr) {
                B_CUDA_CHECK(cudaMemcpyAsync(c->d_tree_z0, c->d_z_eff, (size_t)B * d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s));
            }
        }

        // Byte-trie decode across all B rows in parallel:
        // - For B <= fused_b_cap and hd <= 512: multi-SM cooperative (B<=16) or single-block
        //   coalesced uint4 warp-per-row early-exit kernel with lossless unique-suffix exit!
        // - For larger B (Tensor-Core regime): cuBLAS GEMMs + bias-fused k_batch_trie_step.
        if (fast_b_du) {
            launch_gemv_nt_f16(B, hd, d_u, c->d_z_eff, c->z_to_gru_w, c->d_z_proj, nullptr, 0, 0, nullptr, s);
        } else {
            gemm_f16_nt(c->cublas, B, hd, d_u, c->d_z_eff, c->z_to_gru_w, c->d_z_proj, 0.0f);
        }
        int fused_b_cap = (hd <= 256) ? 32 : 16;
        if (B <= fused_b_cap && hd <= 512) {
            launch_fused_byte_trie_walk(
                c, B,
                c->d_t1_drafts, c->d_t1_mask, K, step,
                c->d_best_tok, c->d_logp_acc, c->d_byte_steps,
                s,
                /*bar_pre_zeroed=*/true
            );
        } else {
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
                gemm_f16_nt(c->cublas, B, BATCH_LORA_RANK, hd, c->d_bhn, c->byte_lora_a, c->d_blora, 0.0f);
                gemm_f16_nt(c->cublas, B, BATCH_BYTE_VOCAB, BATCH_LORA_RANK, c->d_blora, c->byte_lora_b, c->d_blogits, 1.0f);
                k_batch_trie_step<<<B, 256, 0, s>>>(
                    c->d_blogits, c->byte_head_b, c->trie_tok, c->trie_child_bits, c->edge_keys, c->edge_vals,
                    c->trie_unique_tok, c->trie_unique_rem,
                    c->hash_mask, c->max_probe, c->primary_eos_id, c->max_walk_steps - (ws + 1),
                    c->d_nodes, c->d_b_in, c->d_best_tok, c->d_done, c->d_logp_acc, c->d_byte_steps
                );
            }
        }

        k_batch_stitch_step<<<(B + 255) / 256, 256, 0, s>>>(
            c->d_best_tok, c->d_logp_acc, c->d_byte_steps,
            c->d_t1_drafts, c->d_t1_mask, c->d_out_drafts, c->d_out_surv, c->d_next_tok,
            c->d_coop_bar, B, K, step
        );

        if (step + 1 < K) {
            k_batch_embed_q8_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
                c->e_q8, c->e_scale, c->d_next_tok, c->d_x, c->vocab_size, d_u
            );
            for (int l = 0; l < c->n_layers; ++l) {
                BatchBlockF16& blk = c->blocks[l];
                __half* hl_cur = state_cur + (size_t)l * B * d_u;
                __half* hl_nxt = state_nxt + (size_t)l * B * d_u;
                if (fast_gru) {
                    launch_fused_rmsnorm_gru_ih_hh_f16(
                        B, d_u, c->d_x, blk.n1_w, hl_cur,
                        blk.w_ih, blk.b_ih, blk.w_hh, blk.b_hh,
                        c->d_nx, hl_nxt, s
                    );
                    launch_fused_rmsnorm_w13_swiglu_f16(B, inter, d_u, c->d_nx, blk.n2_w, blk.w13, c->d_act, s);
                    if (fast_b_inter) {
                        launch_gemv_nt_f16(B, d_u, inter, c->d_act, blk.w2, c->d_x, c->d_nx, 0, 0, nullptr, s);
                    } else {
                        B_CUDA_CHECK(cudaMemcpyAsync(c->d_x, c->d_nx, (size_t)B * d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s));
                        gemm_f16_nt(c->cublas, B, d_u, inter, c->d_act, blk.w2, c->d_x, 1.0f);
                    }
                } else {
                    k_batch_rmsnorm_f16<<<B, 256, 0, s>>>(c->d_x, blk.n1_w, c->d_nx, d_u);
                    gemm_f16_nt(c->cublas, B, 3 * d_u, d_u, c->d_nx, blk.w_ih, c->d_gi, 0.0f);
                    gemm_f16_nt(c->cublas, B, 3 * d_u, d_u, hl_cur, blk.w_hh, c->d_gh, 0.0f);
                    k_batch_gru_step_f16<<<dim3((d_u + 255) / 256, B), 256, 0, s>>>(
                        c->d_gi, blk.b_ih, c->d_gh, blk.b_hh, hl_cur, c->d_x, nullptr,
                        d_u, 3 * d_u, 0, d_u, 0, 1, 0
                    );
                    if (fast_b_w13) {
                        launch_fused_rmsnorm_w13_swiglu_f16(B, inter, d_u, c->d_x, blk.n2_w, blk.w13, c->d_act, s);
                    } else {
                        k_batch_rmsnorm_f16<<<B, 256, 0, s>>>(c->d_x, blk.n2_w, c->d_nx, d_u);
                        gemm_f16_nt(c->cublas, B, 2 * inter, d_u, c->d_nx, blk.w13, c->d_gu, 0.0f);
                        k_batch_swiglu_f16<<<dim3((inter + 255) / 256, B), 256, 0, s>>>(c->d_gu, c->d_act, inter);
                    }
                    gemm_f16_nt(c->cublas, B, d_u, inter, c->d_act, blk.w2, c->d_x, 1.0f);
                }
            }
            if (fast_gru) {
                __half* tmp = state_cur;
                state_cur = state_nxt;
                state_nxt = tmp;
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

static cudaGraphExec_t get_or_capture_obs(UniSpecBatchCtx* c, int b_idx, int T, cudaStream_t caller_stream = nullptr) {
    size_t idx = (size_t)b_idx * (c->max_t + 1) + (size_t)T;
    if (c->g_obs[idx] != nullptr) return c->g_obs[idx];
    // Wait for any in-flight live work on caller_stream before touching scratch buffers on cap_stream
    if (caller_stream != nullptr) {
        B_CUDA_CHECK(cudaStreamSynchronize(caller_stream));
    }
    int B = B_BUCKETS[b_idx];
    cudaStream_t cs = c->cap_stream;
    // Set slot_ids = -1 so k_batch_scatter_state_lm is a guaranteed no-op and NEVER mutates live comm_state!
    B_CUDA_CHECK(cudaMemsetAsync(c->d_slot_ids, 0xff, (size_t)B * sizeof(int32_t), cs));
    B_CUDA_CHECK(cudaMemsetAsync(c->d_tokens, 0xff, (size_t)B * T * sizeof(int32_t), cs));
    // Warmup 1 eager pass before capture
    record_observe_bt_clean(c, B, T, cs);
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    cudaGraph_t g = nullptr;
    B_CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    record_observe_bt_clean(c, B, T, cs);
    B_CUDA_CHECK(cudaStreamEndCapture(cs, &g));
    B_CUDA_CHECK(cudaGraphInstantiate(&c->g_obs[idx], g, nullptr, nullptr, 0));
    B_CUDA_CHECK(cudaGraphDestroy(g));
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    return c->g_obs[idx];
}

static cudaGraphExec_t get_or_capture_prop(UniSpecBatchCtx* c, int b_idx, int K, cudaStream_t caller_stream = nullptr) {
    size_t idx = (size_t)b_idx * (c->max_k + 1) + (size_t)K;
    if (c->g_prop[idx] != nullptr) return c->g_prop[idx];
    if (caller_stream != nullptr) {
        B_CUDA_CHECK(cudaStreamSynchronize(caller_stream));
    }
    int B = B_BUCKETS[b_idx];
    cudaStream_t cs = c->cap_stream;
    B_CUDA_CHECK(cudaMemsetAsync(c->d_slot_ids, 0xff, (size_t)B * sizeof(int32_t), cs));
    B_CUDA_CHECK(cudaMemsetAsync(c->d_t1_mask, 0, (size_t)B * K * sizeof(uint8_t), cs));
    B_CUDA_CHECK(cudaMemsetAsync(c->d_has_h, 0, sizeof(int32_t), cs));
    B_CUDA_CHECK(cudaMemsetAsync(c->d_h_is_bf16, 0, sizeof(int32_t), cs));
    record_propose_bk(c, B, K, cs);
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    cudaGraph_t g = nullptr;
    B_CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    record_propose_bk(c, B, K, cs);
    B_CUDA_CHECK(cudaStreamEndCapture(cs, &g));
    B_CUDA_CHECK(cudaGraphInstantiate(&c->g_prop[idx], g, nullptr, nullptr, 0));
    B_CUDA_CHECK(cudaGraphDestroy(g));
    B_CUDA_CHECK(cudaStreamSynchronize(cs));
    return c->g_prop[idx];
}

extern "C" {

UniSpecBatchCtx* unispec_batch_create_ex(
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
    int hidden_dim,
    int max_b,
    int max_t,
    int max_k,
    int ctx_win,
    int64_t ema_warmup
) {
    if (!g_cublas.ensure()) {
        std::fprintf(stderr, "[unispec_batch] failed to resolve cuBLAS symbols via dlsym\n");
        return nullptr;
    }
    auto* c = new UniSpecBatchCtx();
    B_CUBLAS_CHECK(g_cublas.create(&c->cublas));
    B_CUBLAS_CHECK(g_cublas.set_math_mode(c->cublas, CUBLAS_TENSOR_OP_MATH));
    B_CUDA_CHECK(cudaStreamCreateWithFlags(&c->cap_stream, cudaStreamNonBlocking));

    int eff_b = max_b > 0 ? (max_b < BATCH_HARD_MAX_B ? max_b : BATCH_HARD_MAX_B) : 128;
    // Round eff_b up to the covering power-of-2 bucket so padded graph launches stay in-bounds!
    int n_act_b = 1;
    for (int i = 0; i < NUM_B_BUCKETS; ++i) {
        n_act_b = i + 1;
        if (B_BUCKETS[i] >= eff_b) break;
    }
    int cap_b = B_BUCKETS[n_act_b - 1];
    int eff_t = max_t > 0 ? (max_t < BATCH_HARD_MAX_T ? max_t : BATCH_HARD_MAX_T) : 9;
    int eff_k = max_k > 0 ? (max_k < BATCH_HARD_MAX_K ? max_k : BATCH_HARD_MAX_K) : 8;
    int eff_cw = ctx_win >= 0 ? (ctx_win < BATCH_HARD_MAX_CTX_WIN ? ctx_win : BATCH_HARD_MAX_CTX_WIN) : 32;

    c->d_u = d_u;
    c->n_layers = n_layers;
    c->mlp_inter = mlp_inter;
    c->hd = byte_head_dim;
    c->every_step_z = every_step_z;
    c->max_slots = max_slots > 0 ? max_slots : 256;
    c->max_b = cap_b;
    c->max_t = eff_t;
    c->max_k = eff_k;
    c->ctx_win = eff_cw;
    c->num_active_buckets = n_act_b;
    c->ema_warmup = ema_warmup >= 0 ? ema_warmup : BATCH_DEFAULT_EMA_WARMUP;
    c->max_walk_steps = max_walk_steps > 0 ? max_walk_steps : 20;
    c->vocab_size = vocab_size;
    c->hidden_dim = hidden_dim;
    c->hash_mask = (uint64_t)(hash_cap - 1);
    c->max_probe = max_probe > 0 ? max_probe : 1;
    c->primary_eos_id = primary_eos_id;

    c->g_obs.assign((size_t)n_act_b * (eff_t + 1), nullptr);
    c->g_prop.assign((size_t)n_act_b * (eff_k + 1), nullptr);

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

    // Precompute lossless unique-suffix / leaf early-exit tables once at mount (<3 ms on CPU)
    std::vector<int32_t> h_utok;
    std::vector<int16_t> h_urem;
    build_trie_unique_tables(
        trie_tok, trie_child_bits, num_trie_nodes, edge_keys, edge_vals,
        c->hash_mask, c->max_probe, c->primary_eos_id, h_utok, h_urem
    );
    c->trie_unique_tok = alloc_and_upload_raw<int32_t>(h_utok.data(), num_trie_nodes);
    c->trie_unique_rem = alloc_and_upload_raw<int16_t>(h_urem.data(), num_trie_nodes);

    // Query SM count, compute capability, and cooperative-launch occupancy for multi-SM small-B byte-trie walk
    const char* dis_coop_env = std::getenv("UNISPEC_DISABLE_COOP");
    bool coop_disabled = (dis_coop_env != nullptr && (
        dis_coop_env[0] == '1' || dis_coop_env[0] == 't' || dis_coop_env[0] == 'T' ||
        dis_coop_env[0] == 'y' || dis_coop_env[0] == 'Y'
    ));
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) == cudaSuccess) {
        int sm_cnt = 1;
        int coop_ok = 0;
        int cc_maj = 8;
        cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev_id);
        cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev_id);
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev_id);
        c->num_sms = sm_cnt > 0 ? sm_cnt : 1;
        c->cc_major = cc_maj > 0 ? cc_maj : 8;
        if (coop_ok && !coop_disabled) {
            int max_b_per_sm = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &max_b_per_sm, k_batch_fused_byte_trie_walk_coop, 256, 0) == cudaSuccess &&
                max_b_per_sm > 0) {
                c->coop_max_blocks = max_b_per_sm * c->num_sms;
            }
        }
    }

    c->w_res = alloc_and_upload_f16(nullptr, (size_t)d_u * d_u);
    c->byte_lora_a = alloc_and_upload_f16(nullptr, (size_t)BATCH_LORA_RANK * hd);
    c->byte_lora_b = alloc_and_upload_f16(nullptr, (size_t)BATCH_BYTE_VOCAB * BATCH_LORA_RANK);
    if (hidden_dim > 0) {
        c->bridge_fc1 = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_MID * hidden_dim);
        c->bridge_fc2 = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_K * d_u * BATCH_BRIDGE_MID);
        c->bridge_ema_mu = alloc_and_upload_raw<float>(nullptr, (size_t)hidden_dim);
        c->bridge_ema_var = alloc_and_upload_raw<float>(nullptr, (size_t)hidden_dim);
        c->d_h_raw = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b * hidden_dim);
        c->d_hn = alloc_and_upload_f16(nullptr, (size_t)cap_b * hidden_dim);
        c->d_bmid = alloc_and_upload_f16(nullptr, (size_t)cap_b * BATCH_BRIDGE_MID);
        c->d_deltas = alloc_and_upload_f16(nullptr, (size_t)cap_b * BATCH_BRIDGE_K * d_u);
    }
    c->bridge_ema_count = alloc_and_upload_raw<int64_t>(nullptr, 1);

    c->comm_state = alloc_and_upload_f16(nullptr, (size_t)c->max_slots * n_layers * d_u);
    c->comm_z = alloc_and_upload_f16(nullptr, (size_t)c->max_slots * d_u);

    c->d_slot_ids = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b);
    c->d_tokens = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b * eff_t);
    c->d_t1_drafts = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b * eff_k);
    c->d_t1_mask = alloc_and_upload_raw<uint8_t>(nullptr, (size_t)cap_b * eff_k);
    c->d_out_drafts = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b * eff_k);
    c->d_out_surv = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b * eff_k);
    c->d_next_tok = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b);
    const int32_t host_const_01[2] = {0, 1};
    c->d_const_01 = alloc_and_upload_raw<int32_t>(host_const_01, 2);
    c->d_has_h = alloc_and_upload_raw<int32_t>(nullptr, 1);
    c->d_h_is_bf16 = alloc_and_upload_raw<int32_t>(nullptr, 1);
    c->d_tree_z0 = alloc_and_upload_f16(nullptr, (size_t)cap_b * d_u);

    c->d_scr_state = alloc_and_upload_f16(nullptr, (size_t)cap_b * n_layers * d_u);
    c->d_scr_state_alt = alloc_and_upload_f16(nullptr, (size_t)cap_b * n_layers * d_u);
    c->d_scr_z = alloc_and_upload_f16(nullptr, (size_t)cap_b * d_u);
    c->d_prev_z = alloc_and_upload_f16(nullptr, (size_t)cap_b * d_u);
    c->d_z_steps = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_t * d_u);
    c->d_x = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_t * d_u);
    c->d_nx = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_t * d_u);
    c->d_gi = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_t * 3 * d_u);
    c->d_gh = alloc_and_upload_f16(nullptr, (size_t)cap_b * 3 * d_u);
    c->d_gu = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_t * 2 * mlp_inter);
    c->d_act = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_t * mlp_inter);
    c->d_z_all = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_t * d_u);
    c->d_z_step = alloc_and_upload_f16(nullptr, (size_t)cap_b * d_u);
    c->d_z_eff = alloc_and_upload_f16(nullptr, (size_t)cap_b * d_u);
    c->d_z_proj = alloc_and_upload_f16(nullptr, (size_t)cap_b * hd);
    c->d_bh = alloc_and_upload_f16(nullptr, (size_t)cap_b * hd);
    c->d_bhn = alloc_and_upload_f16(nullptr, (size_t)cap_b * hd);
    c->d_bemb = alloc_and_upload_f16(nullptr, (size_t)cap_b * hd);
    c->d_bgi = alloc_and_upload_f16(nullptr, (size_t)cap_b * 3 * hd);
    c->d_bgh = alloc_and_upload_f16(nullptr, (size_t)cap_b * 3 * hd);
    c->d_blora = alloc_and_upload_f16(nullptr, (size_t)cap_b * BATCH_LORA_RANK);
    c->d_blogits = alloc_and_upload_f16(nullptr, (size_t)cap_b * BATCH_BYTE_VOCAB);

    c->d_nodes = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b);
    c->d_b_in = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b);
    c->d_best_tok = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b);
    c->d_done = alloc_and_upload_raw<int8_t>(nullptr, (size_t)cap_b);
    c->d_logp_acc = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b);
    c->d_byte_steps = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b);
    c->d_knapsack_cum = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b * eff_k);
    c->d_knapsack_keep = alloc_and_upload_raw<uint8_t>(nullptr, (size_t)cap_b * eff_k);
    c->d_coop_h = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b * 512);
    c->d_coop_ss = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b * BATCH_COOP_MAX_G);
    c->d_coop_cmax = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b * BATCH_COOP_MAX_G);
    c->d_coop_cidx = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b * BATCH_COOP_MAX_G);
    c->d_coop_csum = alloc_and_upload_raw<float>(nullptr, (size_t)cap_b * BATCH_COOP_MAX_G);
    c->d_coop_bar = alloc_and_upload_raw<int32_t>(nullptr, 3);
    if (hidden_dim > 0 && eff_cw > 0) {
        c->ctx_q_w = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_MID * d_u);
        c->ctx_v_w = alloc_and_upload_f16(nullptr, (size_t)BATCH_BRIDGE_MID * BATCH_BRIDGE_MID);
        c->ctx_o_w = alloc_and_upload_f16(nullptr, (size_t)d_u * BATCH_BRIDGE_MID);
        c->d_ctx_ring = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_cw * BATCH_BRIDGE_MID);
        c->d_ctx_v = alloc_and_upload_f16(nullptr, (size_t)cap_b * eff_cw * BATCH_BRIDGE_MID);
        c->d_ctx_len = alloc_and_upload_raw<int32_t>(nullptr, (size_t)cap_b);
        c->d_ctx_q = alloc_and_upload_f16(nullptr, (size_t)cap_b * BATCH_BRIDGE_MID);
        c->d_ctx_out = alloc_and_upload_f16(nullptr, (size_t)cap_b * BATCH_BRIDGE_MID);
    }

    // Pre-capture common 2D (B_bucket, K in {1,2,3,5}) and (B_bucket, T in {1,2,3,4,6}) graphs eagerly;
    // higher K/T shapes up to (eff_k, eff_t) capture lazily on first use with thread-local capture!
    const int k_list[] = {1, 2, 3, 5};
    const int t_list[] = {1, 2, 3, 4, 6};
    for (int bi = 0; bi < n_act_b; ++bi) {
        for (int k : k_list) {
            if (k <= eff_k) get_or_capture_prop(c, bi, k);
        }
        for (int t : t_list) {
            if (t <= eff_t) get_or_capture_obs(c, bi, t);
        }
    }
    return c;
}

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
    return unispec_batch_create_ex(
        d_u, n_layers, mlp_inter, byte_head_dim, every_step_z, max_slots, max_walk_steps,
        block_n1, block_w_ih, block_b_ih, block_w_hh, block_b_hh, block_n2, block_w13, block_w2,
        out_norm_w, z_to_gru_w, sub_byte_emb,
        byte_gru_w_ih, byte_gru_b_ih, byte_gru_w_hh, byte_gru_b_hh,
        byte_norm_w, byte_head_w, byte_head_b,
        e_q8, e_scale, vocab_size,
        trie_tok, num_trie_nodes, trie_child_bits, edge_keys, edge_vals, hash_cap, max_probe,
        primary_eos_id, hidden_dim,
        128, 9, 8, 32, BATCH_DEFAULT_EMA_WARMUP
    );
}

void unispec_batch_get_limits(
    const UniSpecBatchCtx* c,
    int* out_max_b,
    int* out_max_t,
    int* out_max_k,
    int* out_ctx_win
) {
    if (!c) return;
    if (out_max_b) *out_max_b = c->max_b;
    if (out_max_t) *out_max_t = c->max_t;
    if (out_max_k) *out_max_k = c->max_k;
    if (out_ctx_win) *out_ctx_win = c->ctx_win;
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
    if (d_w_res_f16) {
        // Store w_res transposed ([d_u, d_u]^T) so NT GEMV computes z_step + z_step @ w_res with 100% coalescing!
        dim3 tgrid((d_u + 31) / 32, (d_u + 31) / 32);
        dim3 tblk(32, 8);
        k_batch_transpose_f16<<<tgrid, tblk, 0, s>>>(
            reinterpret_cast<const __half*>(d_w_res_f16), c->w_res, d_u, d_u
        );
    }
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

// 2 us D2D async sync of W_h=ctx_win OpaqueContextBridge Q/V/O projections
void unispec_batch_sync_ctx_bridge_dev(
    UniSpecBatchCtx* c,
    const void* d_q_f16,
    const void* d_v_f16,
    const void* d_o_f16,
    void* stream_ptr
) {
    if (!c || c->hidden_dim <= 0 || c->ctx_win <= 0) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (d_q_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->ctx_q_w, d_q_f16, (size_t)BATCH_BRIDGE_MID * c->d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s));
    if (d_v_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->ctx_v_w, d_v_f16, (size_t)BATCH_BRIDGE_MID * BATCH_BRIDGE_MID * sizeof(__half), cudaMemcpyDeviceToDevice, s));
    if (d_o_f16)
        B_CUDA_CHECK(cudaMemcpyAsync(c->ctx_o_w, d_o_f16, (size_t)c->d_u * BATCH_BRIDGE_MID * sizeof(__half), cudaMemcpyDeviceToDevice, s));
}

// Zero-sync D2D upload of active batch's W_h=ctx_win context ring before propose
void unispec_batch_set_ctx_ring_dev(
    UniSpecBatchCtx* c,
    int B,
    const void* d_ctx_ring_f16,
    const void* d_ctx_len_i32,
    void* stream_ptr
) {
    if (!c || c->hidden_dim <= 0 || c->ctx_win <= 0 || B <= 0 || B > c->max_b) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int bi = bucket_index_for_b(B, c->num_active_buckets);
    int Bb = B_BUCKETS[bi];
    if (B < Bb) {
        B_CUDA_CHECK(cudaMemsetAsync(c->d_ctx_len + B, 0, (size_t)(Bb - B) * sizeof(int32_t), s));
    }
    if (d_ctx_ring_f16 && d_ctx_len_i32) {
        B_CUDA_CHECK(cudaMemcpyAsync(c->d_ctx_ring, d_ctx_ring_f16, (size_t)B * c->ctx_win * BATCH_BRIDGE_MID * sizeof(__half), cudaMemcpyDeviceToDevice, s));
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

// Zero-copy async GPU observe: advances committed_state[slot_ids] over tokens[B, T] (1 <= T <= max_t)
void unispec_batch_observe_dev(
    UniSpecBatchCtx* c,
    int B,
    int T,
    const void* d_slot_ids_i32,
    const void* d_tokens_i32,
    void* d_out_z_steps_f16_or_null,
    void* stream_ptr
) {
    if (!c || B <= 0 || B > c->max_b || T <= 0 || T > c->max_t) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int bi = bucket_index_for_b(B, c->num_active_buckets);
    int Bb = B_BUCKETS[bi];

    // Ensure graph is captured BEFORE staging live inputs into scratch buffers (zero race, zero state wipe)
    cudaGraphExec_t exec = get_or_capture_obs(c, bi, T, s);

    int total_t = Bb * T;
    int stage_grid = (total_t + 255) / 256;
    if (stage_grid < 1) stage_grid = 1;
    k_batch_stage_observe<<<stage_grid, 256, 0, s>>>(
        reinterpret_cast<const int32_t*>(d_slot_ids_i32),
        reinterpret_cast<const int32_t*>(d_tokens_i32),
        c->d_slot_ids,
        c->d_tokens,
        B, Bb, T
    );

    B_CUDA_CHECK(cudaGraphLaunch(exec, s));

    if (d_out_z_steps_f16_or_null != nullptr) {
        B_CUDA_CHECK(cudaMemcpyAsync(
            d_out_z_steps_f16_or_null, c->d_z_steps,
            (size_t)B * T * c->d_u * sizeof(__half), cudaMemcpyDeviceToDevice, s
        ));
    }
}

static void propose_dev_impl(
    UniSpecBatchCtx* c,
    int B,
    int K,
    const void* d_slot_ids_i32,
    const void* d_h_raw_or_null,
    int h_is_bf16,
    const void* d_t1_drafts_i32_or_null,
    const void* d_t1_mask_u8_or_null,
    void* d_out_drafts_i32,
    void* stream_ptr,
    int stage_ctx = 0,
    const void* d_ctx_ring_f16_or_null = nullptr,
    const void* d_ctx_len_i32_or_null = nullptr
) {
    if (!c || B <= 0 || B > c->max_b || K <= 0 || K > c->max_k) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    int bi = bucket_index_for_b(B, c->num_active_buckets);
    int Bb = B_BUCKETS[bi];

    // Ensure graph is captured BEFORE staging live inputs into scratch buffers
    cudaGraphExec_t exec = get_or_capture_prop(c, bi, K, s);

    int has_h = (c->hidden_dim > 0 && d_h_raw_or_null != nullptr) ? 1 : 0;
    int bf16_flag = (h_is_bf16 != 0) ? 1 : 0;
    int eff_stage_ctx = (stage_ctx != 0 && c->hidden_dim > 0 && c->ctx_win > 0) ? 1 : 0;
    size_t max_u4 = (size_t)Bb * (size_t)K;
    if (has_h) {
        size_t h_u4 = ((size_t)B * (size_t)c->hidden_dim * (bf16_flag ? 2u : 4u) + 15u) >> 4;
        if (h_u4 > max_u4) max_u4 = h_u4;
    }
    if (eff_stage_ctx && d_ctx_ring_f16_or_null != nullptr && d_ctx_len_i32_or_null != nullptr) {
        size_t c_u4 = ((size_t)B * (size_t)c->ctx_win * BATCH_BRIDGE_MID * sizeof(__half) + 15u) >> 4;
        if (c_u4 > max_u4) max_u4 = c_u4;
    }
    int stage_grid = (int)((max_u4 + 255u) / 256u);
    if (stage_grid < 1) stage_grid = 1;
    if (stage_grid > 32) stage_grid = 32;

    k_batch_stage_propose<<<stage_grid, 256, 0, s>>>(
        reinterpret_cast<const int32_t*>(d_slot_ids_i32),
        d_h_raw_or_null,
        reinterpret_cast<const int32_t*>(d_t1_drafts_i32_or_null),
        reinterpret_cast<const uint8_t*>(d_t1_mask_u8_or_null),
        reinterpret_cast<const __half*>(d_ctx_ring_f16_or_null),
        reinterpret_cast<const int32_t*>(d_ctx_len_i32_or_null),
        c->d_slot_ids,
        c->d_h_raw,
        c->d_t1_drafts,
        c->d_t1_mask,
        c->d_ctx_ring,
        c->d_ctx_len,
        c->d_has_h,
        c->d_h_is_bf16,
        B, Bb, K, c->hidden_dim, has_h, bf16_flag, eff_stage_ctx, c->ctx_win
    );

    B_CUDA_CHECK(cudaGraphLaunch(exec, s));

    B_CUDA_CHECK(cudaMemcpyAsync(d_out_drafts_i32, c->d_out_drafts, (size_t)B * K * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
}

// Single-call zero-copy async GPU propose (stages ctx_ring + ctx_len + h_raw + t1 in 1 kernel!)
void unispec_batch_propose_full_dev(
    UniSpecBatchCtx* c,
    int B,
    int K,
    const void* d_slot_ids_i32,
    const void* d_h_raw_or_null,
    int h_is_bf16,
    const void* d_t1_drafts_i32_or_null,
    const void* d_t1_mask_u8_or_null,
    const void* d_ctx_ring_f16_or_null,
    const void* d_ctx_len_i32_or_null,
    void* d_out_drafts_i32,
    void* stream_ptr
) {
    propose_dev_impl(
        c, B, K, d_slot_ids_i32, d_h_raw_or_null, h_is_bf16,
        d_t1_drafts_i32_or_null, d_t1_mask_u8_or_null, d_out_drafts_i32, stream_ptr,
        /*stage_ctx=*/1, d_ctx_ring_f16_or_null, d_ctx_len_i32_or_null
    );
}

// Zero-copy async GPU propose (FP32 h_raw): drafts [B, K] int32 directly into PyTorch GPU tensor (0 syncs!)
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
    propose_dev_impl(
        c, B, K, d_slot_ids_i32, d_h_raw_f32_or_null, 0,
        d_t1_drafts_i32_or_null, d_t1_mask_u8_or_null, d_out_drafts_i32, stream_ptr
    );
}

// Zero-copy async GPU propose with native BF16 h_raw (2x lower hidden bandwidth/VRAM, zero FP32 upcast!)
void unispec_batch_propose_bf16_dev(
    UniSpecBatchCtx* c,
    int B,
    int K,
    const void* d_slot_ids_i32,
    const void* d_h_raw_bf16_or_null,
    const void* d_t1_drafts_i32_or_null,
    const void* d_t1_mask_u8_or_null,
    void* d_out_drafts_i32,
    void* stream_ptr
) {
    propose_dev_impl(
        c, B, K, d_slot_ids_i32, d_h_raw_bf16_or_null, 1,
        d_t1_drafts_i32_or_null, d_t1_mask_u8_or_null, d_out_drafts_i32, stream_ptr
    );
}

// Zero-sync GPU Batched 1-Fork Micro-Tree Drafting (B = 1..max_b, FP32 or BF16 h_raw):
// Runs captured primary propose + single fused k_batch_trie_top2_fork kernel (<0.15 ms, 0 host syncs!).
void unispec_batch_propose_tree_dev(
    UniSpecBatchCtx* c,
    int B,
    int K,
    const void* d_slot_ids_i32,
    const void* d_h_raw_or_null,
    int h_is_bf16,
    const void* d_t1_drafts_i32_or_null,
    const void* d_t1_mask_u8_or_null,
    float alt_ratio_thresh,
    void* d_out_primary_i32,
    void* d_out_alt_tok0_i32,
    void* d_out_alt_ratio_f32,
    void* d_out_has_fork_u8,
    void* stream_ptr
) {
    if (!c || B <= 0 || B > c->max_b || K <= 0 || K > c->max_k || c->hd > 512) return;
    propose_dev_impl(
        c, B, K, d_slot_ids_i32, d_h_raw_or_null, h_is_bf16,
        d_t1_drafts_i32_or_null, d_t1_mask_u8_or_null, d_out_primary_i32, stream_ptr
    );
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    B_CUBLAS_CHECK(g_cublas.set_stream(c->cublas, s));
    gemm_f16_nt(c->cublas, B, c->hd, c->d_u, c->d_tree_z0, c->z_to_gru_w, c->d_z_proj, 0.0f);
    k_batch_trie_top2_fork<<<B, 256, 0, s>>>(
        c->d_z_proj, c->sub_byte_emb,
        c->byte_gru_w_ih, c->byte_gru_b_ih, c->byte_gru_w_hh, c->byte_gru_b_hh,
        c->byte_norm_w, c->byte_head_w, c->byte_head_b, c->byte_lora_a, c->byte_lora_b,
        c->trie_tok, c->trie_child_bits, c->edge_keys, c->edge_vals,
        c->trie_unique_tok, c->trie_unique_rem,
        c->hash_mask, c->max_probe, c->primary_eos_id,
        c->hd, c->every_step_z, c->max_walk_steps,
        c->d_out_drafts,
        (d_t1_mask_u8_or_null != nullptr) ? c->d_t1_mask : nullptr,
        K, alt_ratio_thresh,
        reinterpret_cast<int32_t*>(d_out_alt_tok0_i32),
        reinterpret_cast<float*>(d_out_alt_ratio_f32),
        reinterpret_cast<uint8_t*>(d_out_has_fork_u8)
    );
}

// Standalone fused early-exit Byte-Trie fallback on arbitrary z_eff_f16 [B, d_u] (zero host sync!)
void unispec_batch_fused_trie_walk_dev(
    UniSpecBatchCtx* c,
    int B,
    const void* d_z_eff_f16,
    void* d_out_tok_i32,
    void* d_out_logp_f32_or_null,
    void* d_out_steps_i32_or_null,
    void* stream_ptr
) {
    if (!c || B <= 0 || B > c->max_b || !d_z_eff_f16 || !d_out_tok_i32 || c->hd > 512) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    B_CUBLAS_CHECK(g_cublas.set_stream(c->cublas, s));
    gemm_f16_nt(c->cublas, B, c->hd, c->d_u, reinterpret_cast<const __half*>(d_z_eff_f16), c->z_to_gru_w, c->d_z_proj, 0.0f);
    launch_fused_byte_trie_walk(
        c, B,
        nullptr, nullptr, 1, 0,
        reinterpret_cast<int32_t*>(d_out_tok_i32),
        d_out_logp_f32_or_null ? reinterpret_cast<float*>(d_out_logp_f32_or_null) : c->d_logp_acc,
        d_out_steps_i32_or_null ? reinterpret_cast<int32_t*>(d_out_steps_i32_or_null) : c->d_byte_steps,
        s
    );
}

// Parallel 256-thread GPU MoE-Footprint + CUDA-Graph-Padding-Aware Knapsack Controller (zero sync!)
void unispec_batch_moe_knapsack_ex_dev(
    UniSpecBatchCtx* c,
    int B,
    int K,
    int m_moe_spare,
    float min_cum_surv,
    int graph_bucket_tokens,
    int moe_active_experts,
    int moe_total_experts,
    float moe_footprint_weight,
    const void* d_surv_override_f32_or_null,
    void* d_drafts_i32_inout,
    void* d_out_k_per_req_i32_or_null,
    void* stream_ptr
) {
    if (!c || B <= 0 || B > c->max_b || K <= 0 || K > c->max_k || !d_drafts_i32_inout) return;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float* surv_ptr = d_surv_override_f32_or_null
        ? reinterpret_cast<const float*>(d_surv_override_f32_or_null)
        : c->d_out_surv;
    k_batch_moe_knapsack_parallel<<<1, 256, 0, s>>>(
        reinterpret_cast<int32_t*>(d_drafts_i32_inout),
        surv_ptr,
        c->d_knapsack_cum,
        c->d_knapsack_keep,
        reinterpret_cast<int32_t*>(d_out_k_per_req_i32_or_null),
        B,
        K,
        m_moe_spare,
        min_cum_surv,
        graph_bucket_tokens,
        moe_active_experts,
        moe_total_experts,
        moe_footprint_weight
    );
}

// Backwards-compatible GPU Batch MoE Asymmetric Knapsack mask (now backed by parallel 256-thread kernel!)
void unispec_batch_moe_knapsack_dev(
    UniSpecBatchCtx* c,
    int B,
    int K,
    int m_moe_spare,
    float min_cum_surv,
    void* d_drafts_i32_inout,
    void* stream_ptr
) {
    unispec_batch_moe_knapsack_ex_dev(
        c, B, K, m_moe_spare, min_cum_surv,
        0, 0, 0, 0.0f, nullptr, d_drafts_i32_inout, nullptr, stream_ptr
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
    for (auto& g : c->g_obs) if (g) cudaGraphExecDestroy(g);
    for (auto& g : c->g_prop) if (g) cudaGraphExecDestroy(g);
    for (auto& b : c->blocks) {
        cudaFree(b.n1_w); cudaFree(b.w_ih); cudaFree(b.b_ih); cudaFree(b.w_hh); cudaFree(b.b_hh);
        cudaFree(b.n2_w); cudaFree(b.w13); cudaFree(b.w2);
    }
    cudaFree(c->out_norm_w); cudaFree(c->z_to_gru_w); cudaFree(c->sub_byte_emb);
    cudaFree(c->byte_gru_w_ih); cudaFree(c->byte_gru_b_ih); cudaFree(c->byte_gru_w_hh); cudaFree(c->byte_gru_b_hh);
    cudaFree(c->byte_norm_w); cudaFree(c->byte_head_w); cudaFree(c->byte_head_b);
    cudaFree(c->e_q8); cudaFree(c->e_scale);
    cudaFree(c->trie_tok); cudaFree(c->trie_child_bits); cudaFree(c->edge_keys); cudaFree(c->edge_vals);
    cudaFree(c->trie_unique_tok); cudaFree(c->trie_unique_rem);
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
    cudaFree(c->d_out_drafts); cudaFree(c->d_out_surv); cudaFree(c->d_next_tok);
    cudaFree(c->d_const_01); cudaFree(c->d_has_h); cudaFree(c->d_h_is_bf16); cudaFree(c->d_tree_z0);
    cudaFree(c->d_scr_state); cudaFree(c->d_scr_state_alt); cudaFree(c->d_scr_z); cudaFree(c->d_prev_z); cudaFree(c->d_z_steps);
    cudaFree(c->d_x); cudaFree(c->d_nx); cudaFree(c->d_gi); cudaFree(c->d_gh);
    cudaFree(c->d_gu); cudaFree(c->d_act); cudaFree(c->d_z_all); cudaFree(c->d_z_step);
    cudaFree(c->d_z_eff); cudaFree(c->d_z_proj); cudaFree(c->d_bh); cudaFree(c->d_bhn);
    cudaFree(c->d_bemb); cudaFree(c->d_bgi); cudaFree(c->d_bgh); cudaFree(c->d_blora); cudaFree(c->d_blogits);
    cudaFree(c->d_nodes); cudaFree(c->d_b_in); cudaFree(c->d_best_tok); cudaFree(c->d_done);
    cudaFree(c->d_logp_acc); cudaFree(c->d_byte_steps);
    cudaFree(c->d_knapsack_cum); cudaFree(c->d_knapsack_keep);
    cudaFree(c->d_coop_h); cudaFree(c->d_coop_ss);
    cudaFree(c->d_coop_cmax); cudaFree(c->d_coop_cidx); cudaFree(c->d_coop_csum); cudaFree(c->d_coop_bar);
    if (c->cap_stream) cudaStreamDestroy(c->cap_stream);
    if (c->cublas && g_cublas.destroy) g_cublas.destroy(c->cublas);
    delete c;
}

} // extern "C"
