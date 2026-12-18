// Thin W8A16 L2-resident CUDA + CUDA-Graph backend for `crates/unispec-core` (`--features cuda`).
// Supports dynamic (d_u, n_layers, mlp_inter, byte_head_dim, every_step_z):
//   - 25M: 6L x 512d, hd=256 (~24.6 MB W8A16 backbone)
//   - 50M: 8L x 640d, hd=384, every_step_z=1 (~49.2 MB W8A16 backbone, 100% L2-resident on 4090/L40S/5090/H100)
// Exposes C-linkage functions called from `src/cuda_backend.rs`.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cmath>
#include <vector>

static constexpr int BYTE_LORA_RANK = 32;
static constexpr int BYTE_VOCAB = 258;
static constexpr int EOT_BYTE = 256;
static constexpr int EOS_BYTE = 257;
static constexpr int K_HORIZONS = 5;
static constexpr int BRIDGE_BOTTLENECK = 256;
static constexpr float BRIDGE_SCALE = 16.0f / 256.0f;
static constexpr int64_t BRIDGE_EMA_WARMUP = 256;
static constexpr int MAX_CUDA_SLOTS = 64;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "[unispec_cuda] %s:%d error: %s\n",           \
                         __FILE__, __LINE__, cudaGetErrorString(_e));          \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Device helper kernels (100% CUDA-graphable, zero dynamic alloc)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Warp-per-row W8A16 GEMV (symmetric per-row int8 + fp16 scale):
// out[o] = scale[o] * dot(W_q[o, :], x) + (bias ? bias[o] : 0)
__global__ void k_gemv_w8a16(
    const int8_t* __restrict__ w_q,
    const __half* __restrict__ w_s,
    const __half* __restrict__ x,
    const __half* __restrict__ bias,
    __half* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_dim) return;

    const char4* w4 = reinterpret_cast<const char4*>(w_q + (size_t)warp_id * in_dim);
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    int n4 = in_dim >> 2;
    float sum = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        char4 q = w4[i];
        float2 xf0 = __half22float2(x2[2 * i]);
        float2 xf1 = __half22float2(x2[2 * i + 1]);
        sum = fmaf((float)q.x, xf0.x, sum);
        sum = fmaf((float)q.y, xf0.y, sum);
        sum = fmaf((float)q.z, xf1.x, sum);
        sum = fmaf((float)q.w, xf1.y, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        float v = sum * __half2float(w_s[warp_id]);
        if (bias != nullptr) v += __half2float(bias[warp_id]);
        out[warp_id] = __float2half(v);
    }
}

// Residual W8A16 GEMV: out[o] += scale[o] * dot(W_q[o, :], x)
__global__ void k_gemv_add_w8a16(
    const int8_t* __restrict__ w_q,
    const __half* __restrict__ w_s,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_dim) return;

    const char4* w4 = reinterpret_cast<const char4*>(w_q + (size_t)warp_id * in_dim);
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    int n4 = in_dim >> 2;
    float sum = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        char4 q = w4[i];
        float2 xf0 = __half22float2(x2[2 * i]);
        float2 xf1 = __half22float2(x2[2 * i + 1]);
        sum = fmaf((float)q.x, xf0.x, sum);
        sum = fmaf((float)q.y, xf0.y, sum);
        sum = fmaf((float)q.z, xf1.x, sum);
        sum = fmaf((float)q.w, xf1.y, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        float v = sum * __half2float(w_s[warp_id]);
        out[warp_id] = __float2half(__half2float(out[warp_id]) + v);
    }
}

// Warp-per-row FP16 GEMV: out[o] = dot(W[o, :], x) + (bias ? bias[o] : 0)
__global__ void k_gemv_f16(
    const __half* __restrict__ w,
    const __half* __restrict__ x,
    const __half* __restrict__ bias,
    __half* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_dim) return;

    const __half2* w2 = reinterpret_cast<const __half2*>(w + (size_t)warp_id * in_dim);
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    int n2 = in_dim >> 1;
    float sum = 0.0f;
    for (int i = lane; i < n2; i += 32) {
        float2 wf = __half22float2(w2[i]);
        float2 xf = __half22float2(x2[i]);
        sum = fmaf(wf.x, xf.x, sum);
        sum = fmaf(wf.y, xf.y, sum);
    }
    if ((in_dim & 1) && lane == 0) {
        sum = fmaf(__half2float(w[(size_t)warp_id * in_dim + in_dim - 1]),
                   __half2float(x[in_dim - 1]), sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += __half2float(bias[warp_id]);
        out[warp_id] = __float2half(sum);
    }
}

// Residual FP16 GEMV: out[o] += dot(W[o, :], x)
__global__ void k_gemv_add_f16(
    const __half* __restrict__ w,
    const __half* __restrict__ x,
    __half* __restrict__ out,
    int out_dim,
    int in_dim
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= out_dim) return;

    const __half2* w2 = reinterpret_cast<const __half2*>(w + (size_t)warp_id * in_dim);
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    int n2 = in_dim >> 1;
    float sum = 0.0f;
    for (int i = lane; i < n2; i += 32) {
        float2 wf = __half22float2(w2[i]);
        float2 xf = __half22float2(x2[i]);
        sum = fmaf(wf.x, xf.x, sum);
        sum = fmaf(wf.y, xf.y, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        out[warp_id] = __float2half(__half2float(out[warp_id]) + sum);
    }
}

// z_eff[j] = z_in[j] + sum_i z_in[i] * w_res[i * d + j]
__global__ void k_vecmat_add_eye_f16(
    const __half* __restrict__ z_in,
    const __half* __restrict__ w_res_T,
    __half* __restrict__ z_eff,
    int d
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= d) return;

    const __half2* w2 = reinterpret_cast<const __half2*>(w_res_T + (size_t)warp_id * d);
    const __half2* x2 = reinterpret_cast<const __half2*>(z_in);
    int n2 = d >> 1;
    float sum = 0.0f;
    for (int i = lane; i < n2; i += 32) {
        float2 wf = __half22float2(w2[i]);
        float2 xf = __half22float2(x2[i]);
        sum = fmaf(wf.x, xf.x, sum);
        sum = fmaf(wf.y, xf.y, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        z_eff[warp_id] = __float2half(__half2float(z_in[warp_id]) + sum);
    }
}

// Single-block RMSNorm (1 block of 256 threads)
__global__ void k_rmsnorm_f16(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int n
) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = __half2float(x[i]);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_warp[0] = rsqrtf(v / float(n) + 1e-6f);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < n; i += blockDim.x) {
        float v = __half2float(x[i]) * inv;
        if (w != nullptr) v *= __half2float(w[i]);
        out[i] = __float2half(v);
    }
}

// Fused GRU gate update + residual add: h_new = n + z*(h - n); x += h_new
__global__ void k_gru_gates_res_f16(
    const __half* __restrict__ gi,
    const __half* __restrict__ gh,
    __half* __restrict__ h,
    __half* __restrict__ x,
    int d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float r = d_sigmoid(__half2float(gi[i]) + __half2float(gh[i]));
    float z = d_sigmoid(__half2float(gi[d + i]) + __half2float(gh[d + i]));
    float n = tanhf(__half2float(gi[2 * d + i]) + r * __half2float(gh[2 * d + i]));
    float h_old = __half2float(h[i]);
    float h_new = n + z * (h_old - n);
    h[i] = __float2half(h_new);
    if (x != nullptr) {
        x[i] = __float2half(__half2float(x[i]) + h_new);
    }
}

// Fused SwiGLU elementwise: act[i] = silu(gu[i]) * gu[inter + i]
__global__ void k_swiglu_f16(
    const __half* __restrict__ gu,
    __half* __restrict__ act,
    int inter
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    float g = __half2float(gu[i]);
    float u = __half2float(gu[inter + i]);
    act[i] = __float2half(d_silu(g) * u);
}

// Quantized int8 + scale embedding lookup -> fp16[d_u]
__global__ void k_embed_q8_lookup_f16(
    const int8_t* __restrict__ e_q8,
    const float* __restrict__ e_scale,
    const int32_t* __restrict__ tok_ptr,
    int vocab_size,
    int d_u,
    __half* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_u) return;
    int tid = *tok_ptr;
    if (tid < 0) tid = 0;
    if (tid >= vocab_size) tid = vocab_size - 1;
    float s = e_scale[tid];
    out[i] = __float2half(float(e_q8[(size_t)tid * d_u + i]) * s);
}

// OpaqueFeatureBridge EMA-normalize + RMSNorm: h_raw(f32[D]) -> hn(f16[D])
__global__ void k_bridge_norm_f16(
    const float* __restrict__ h_raw,
    const float* __restrict__ ema_mu,
    const float* __restrict__ ema_var,
    __half* __restrict__ hn_out,
    int d
) {
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float v = h_raw[i];
        if (!isfinite(v)) v = 0.0f;
        v = fminf(fmaxf(v, -1e4f), 1e4f);
        float std = sqrtf(fmaxf(ema_var[i], 1e-6f)) + 1e-4f;
        float hs = (v - ema_mu[i]) / std;
        ss = fmaf(hs, hs, ss);
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) s_warp[0] = rsqrtf(v / float(d) + 1e-6f);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < d; i += blockDim.x) {
        float v = h_raw[i];
        if (!isfinite(v)) v = 0.0f;
        v = fminf(fmaxf(v, -1e4f), 1e4f);
        float std = sqrtf(fmaxf(ema_var[i], 1e-6f)) + 1e-4f;
        float hs = (v - ema_mu[i]) / std;
        hn_out[i] = __float2half(hs * inv);
    }
}

__global__ void k_silu_inplace_f16(__half* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2half(d_silu(__half2float(x[i])));
}

__global__ void k_tanh_copy_f16(const __half* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(tanhf(__half2float(src[i])));
}

// Add bridge delta (if ema_count >= 256 and has_h != 0) to z -> z_step
__global__ void k_add_bridge_delta_f16(
    const __half* __restrict__ z,
    const __half* __restrict__ deltas,
    const int64_t* __restrict__ ema_count,
    const int32_t* __restrict__ has_h,
    int horizon_idx,
    int d_u,
    __half* __restrict__ z_step
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_u) return;
    float v = __half2float(z[i]);
    if (deltas != nullptr && *has_h != 0 && *ema_count >= BRIDGE_EMA_WARMUP) {
        v += __half2float(deltas[(size_t)horizon_idx * d_u + i]) * BRIDGE_SCALE;
    }
    z_step[i] = __float2half(v);
}

// Single-block byte_trie state init before 16-step walk
__global__ void k_trie_walk_init(
    int32_t* __restrict__ cur_node,
    int32_t* __restrict__ cur_b_in,
    int32_t* __restrict__ deepest_tok,
    int32_t* __restrict__ done_flag,
    int32_t* __restrict__ out_tok,
    float* __restrict__ log_p_tok,
    int32_t* __restrict__ byte_steps
) {
    *cur_node = 0;
    *cur_b_in = BYTE_VOCAB;
    *deepest_tok = -1;
    *done_flag = 0;
    *out_tok = 0;
    *log_p_tok = 0.0f;
    *byte_steps = 0;
}

__global__ void k_save_z_eff_f32(const __half* __restrict__ z_eff, float* __restrict__ out_f32, int d_u) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d_u) out_f32[i] = __half2float(z_eff[i]);
}

// Gather sub_byte_emb[*cur_b_in] (+ optional z_proj if every_step_z) -> byte_emb_buf[hd]
__global__ void k_gather_sub_byte_emb_f16(
    const __half* __restrict__ sub_byte_emb,
    const int32_t* __restrict__ cur_b_in,
    const __half* __restrict__ z_proj_or_null,
    int hd,
    __half* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hd) return;
    int b = *cur_b_in;
    if (b < 0 || b > BYTE_VOCAB) b = BYTE_VOCAB;
    float v = __half2float(sub_byte_emb[(size_t)b * hd + i]);
    if (z_proj_or_null != nullptr) {
        v += __half2float(z_proj_or_null[i]);
    }
    out[i] = __float2half(v);
}

// Single-CTA VocabByteTrie mask + argmax + exact path log-prob + Knuth hash edge transition
__global__ void k_trie_mask_and_step(
    const __half* __restrict__ logits,
    const int32_t* __restrict__ trie_tok,
    const uint64_t* __restrict__ trie_child_bits,
    const int64_t* __restrict__ edge_keys,
    const int32_t* __restrict__ edge_vals,
    uint64_t hash_mask,
    int max_probe,
    int primary_eos_id,
    int32_t* __restrict__ cur_node,
    int32_t* __restrict__ cur_b_in,
    int32_t* __restrict__ deepest_tok,
    int32_t* __restrict__ done_flag,
    int32_t* __restrict__ out_tok,
    float* __restrict__ log_p_tok,
    int32_t* __restrict__ byte_steps
) {
    if (*done_flag != 0) return;
    int node = *cur_node;
    *byte_steps += 1;

    float best_val = -1e30f;
    int best_idx = EOT_BYTE;
    uint64_t base = (uint64_t)node * 4ULL;
    for (int w = 0; w < 4; ++w) {
        uint64_t bits = trie_child_bits[base + w];
        while (bits != 0ULL) {
            int tz = __ffsll((long long)bits) - 1;
            int b = (w << 6) + tz;
            float v = __half2float(logits[b]);
            if (v > best_val) {
                best_val = v;
                best_idx = b;
            }
            bits &= (bits - 1ULL);
        }
    }
    int node_tok = trie_tok[node];
    if (node_tok >= 0) {
        float ve = __half2float(logits[EOT_BYTE]);
        if (ve > best_val) {
            best_val = ve;
            best_idx = EOT_BYTE;
        }
    }
    if (node == 0 && primary_eos_id >= 0) {
        float vs = __half2float(logits[EOS_BYTE]);
        if (vs > best_val) {
            best_val = vs;
            best_idx = EOS_BYTE;
        }
    }

    float sum_exp = 0.0f;
    for (int w = 0; w < 4; ++w) {
        uint64_t bits = trie_child_bits[base + w];
        while (bits != 0ULL) {
            int tz = __ffsll((long long)bits) - 1;
            int b = (w << 6) + tz;
            sum_exp += expf(__half2float(logits[b]) - best_val);
            bits &= (bits - 1ULL);
        }
    }
    if (node_tok >= 0) sum_exp += expf(__half2float(logits[EOT_BYTE]) - best_val);
    if (node == 0 && primary_eos_id >= 0) sum_exp += expf(__half2float(logits[EOS_BYTE]) - best_val);
    *log_p_tok -= logf(fmaxf(sum_exp, 1.0f));

    if (best_idx == EOS_BYTE && node == 0 && primary_eos_id >= 0) {
        *out_tok = primary_eos_id;
        *done_flag = 1;
        return;
    }
    if (best_idx == EOT_BYTE) {
        int t = node_tok >= 0 ? node_tok : (*deepest_tok >= 0 ? *deepest_tok : 0);
        *out_tok = t;
        *done_flag = 1;
        return;
    }
    if (best_idx < 256) {
        int64_t key = ((int64_t)node << 8) | (int64_t)best_idx;
        uint64_t slot = (((uint64_t)key * 2654435761ULL) >> 4) & hash_mask;
        int found_nxt = -1;
        for (int p = 0; p < max_probe; ++p) {
            int64_t k = edge_keys[slot];
            if (k == key) {
                found_nxt = edge_vals[slot];
                break;
            }
            if (k == -1) break;
            slot = (slot + 1ULL) & hash_mask;
        }
        if (found_nxt >= 0) {
            *cur_node = found_nxt;
            int nt = trie_tok[found_nxt];
            if (nt >= 0) *deepest_tok = nt;
            *cur_b_in = best_idx;
            return;
        }
    }
    int t = *deepest_tok >= 0 ? *deepest_tok : 0;
    *out_tok = t;
    *done_flag = 1;
}

__global__ void k_trie_walk_finalize(
    const int32_t* __restrict__ trie_tok,
    const int32_t* __restrict__ cur_node,
    const int32_t* __restrict__ deepest_tok,
    const int32_t* __restrict__ done_flag,
    const float* __restrict__ log_p_tok,
    const int32_t* __restrict__ byte_steps,
    const int32_t* __restrict__ t1_buf,
    const int32_t* __restrict__ t1_len,
    int step_idx,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_drafts,
    float* __restrict__ out_logps,
    int32_t* __restrict__ next_in_tok
) {
    int tok = *out_tok;
    if (*done_flag == 0) {
        int nt = trie_tok[*cur_node];
        tok = (nt >= 0) ? nt : (*deepest_tok >= 0 ? *deepest_tok : 0);
    }
    int nb = *byte_steps > 0 ? *byte_steps : 1;
    float lp = *log_p_tok / powf((float)nb, 0.7f);
    if (step_idx < *t1_len && t1_buf[step_idx] >= 0) {
        tok = t1_buf[step_idx];
        lp = 0.0f;
    }
    out_drafts[step_idx] = tok;
    out_logps[step_idx] = lp;
    *next_in_tok = tok;
}

// 1-CTA per committed row exact top-16 reduction over n_vocab FP32 logits (~15 us on RTX 5090).
__global__ void k_top16_logits_f32(
    const float* __restrict__ logits_base,
    int64_t logits_stride,
    int n_vocab,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_lps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* logits = logits_base + (size_t)row * (size_t)logits_stride;

    float lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t li[4] = {0, 0, 0, 0};
    for (int i = tid; i < n_vocab; i += 256) {
        float v = logits[i];
        if (v > lv[3]) {
            lv[3] = v;
            li[3] = i;
            if (lv[3] > lv[2]) { float tv = lv[2]; int32_t ti = li[2]; lv[2] = lv[3]; li[2] = li[3]; lv[3] = tv; li[3] = ti; }
            if (lv[2] > lv[1]) { float tv = lv[1]; int32_t ti = li[1]; lv[1] = lv[2]; li[1] = li[2]; lv[2] = tv; li[2] = ti; }
            if (lv[1] > lv[0]) { float tv = lv[0]; int32_t ti = li[0]; lv[0] = lv[1]; li[0] = li[1]; lv[1] = tv; li[1] = ti; }
        }
    }

    __shared__ float s_v[1024];
    __shared__ int32_t s_id[1024];
    for (int k = 0; k < 4; ++k) {
        s_v[tid * 4 + k] = lv[k];
        s_id[tid * 4 + k] = li[k];
    }
    __syncthreads();

    __shared__ float top_v[16];
    __shared__ int32_t top_i[16];
    __shared__ float b_v[256];
    __shared__ int32_t b_p[256];

    for (int k = 0; k < 16; ++k) {
        float mv = -1e30f;
        int32_t mp = tid * 4;
        for (int j = 0; j < 4; ++j) {
            int p = tid * 4 + j;
            if (s_v[p] > mv) { mv = s_v[p]; mp = p; }
        }
        b_v[tid] = mv;
        b_p[tid] = mp;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off && b_v[tid + off] > b_v[tid]) {
                b_v[tid] = b_v[tid + off];
                b_p[tid] = b_p[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0) {
            int best_p = b_p[0];
            top_v[k] = s_v[best_p];
            top_i[k] = s_id[best_p];
            s_v[best_p] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float max_v = top_v[0];
        float sum_e = 0.0f;
        for (int k = 0; k < 16; ++k) sum_e += expf(top_v[k] - max_v);
        float log_z = max_v + logf(fmaxf(sum_e, 1e-12f));
        for (int k = 0; k < 16; ++k) {
            out_ids[row * 16 + k] = top_i[k];
            out_lps[row * 16 + k] = top_v[k] - log_z;
        }
    }
}

// ---------------------------------------------------------------------------
// Handle holding W8A16 backbone, FP16 byte head/adapters, trie, & CUDA graphs
// ---------------------------------------------------------------------------

struct BlockDevW8 {
    __half *n1_w = nullptr;
    int8_t *w_ih_q = nullptr; __half *w_ih_s = nullptr; __half *b_ih = nullptr;
    int8_t *w_hh_q = nullptr; __half *w_hh_s = nullptr; __half *b_hh = nullptr;
    __half *n2_w = nullptr;
    int8_t *w13_q = nullptr;  __half *w13_s = nullptr;
    int8_t *w2_q = nullptr;   __half *w2_s = nullptr;
};

struct UniSpecCudaCtx {
    cudaStream_t stream = nullptr;
    int d_u = 512;
    int n_layers = 6;
    int mlp_inter = 1536;
    int byte_head_dim = 256;
    int every_step_z = 0;

    int vocab_size = 0;
    int hidden_dim = 0;
    int max_walk_steps = 16;
    uint64_t hash_mask = 0;
    int max_probe = 1;
    int primary_eos_id = -1;

    // Frozen backbone weights (W8A16: 49.15 MB for 8L x 640d -> 100% L2-resident!)
    std::vector<BlockDevW8> blocks;
    __half *out_norm_w = nullptr;
    __half *z_to_gru_w = nullptr;
    __half *sub_byte_emb = nullptr;
    __half *byte_gru_w_ih = nullptr, *byte_gru_b_ih = nullptr;
    __half *byte_gru_w_hh = nullptr, *byte_gru_b_hh = nullptr;
    __half *byte_norm_w = nullptr;
    __half *byte_head_w = nullptr, *byte_head_b = nullptr;

    // Vocabulary embeddings (q8_0: int8 + scale) & Trie on GPU
    int8_t *e_q8 = nullptr;
    float *e_scale = nullptr;
    int32_t *trie_tok = nullptr;
    uint64_t *trie_child_bits = nullptr;
    int64_t *edge_keys = nullptr;
    int32_t *edge_vals = nullptr;

    // Live online adapter buffers (updated in-place via 2 us D2D copy, 0 graph recaptures!)
    __half *w_res_T = nullptr;
    __half *byte_lora_a = nullptr;
    __half *byte_lora_b = nullptr;
    __half *bridge_fc1 = nullptr;
    __half *bridge_fc2 = nullptr;
    float *bridge_ema_mu = nullptr;
    float *bridge_ema_var = nullptr;
    int64_t *bridge_ema_count = nullptr;

    // Static scratch buffers for CUDA-graphed observe & propose
    __half *d_state = nullptr;
    __half *d_obs_state = nullptr;
    __half *d_obs_z = nullptr;
    __half *d_slot_states = nullptr; // [MAX_CUDA_SLOTS * n_layers * d_u]
    __half *d_slot_z = nullptr;      // [MAX_CUDA_SLOTS * d_u]
    int active_slot = 0;
    __half *d_z = nullptr;
    __half *d_x = nullptr;
    __half *d_nx = nullptr;
    __half *d_gi = nullptr;
    __half *d_gh = nullptr;
    __half *d_gu = nullptr;
    __half *d_act = nullptr;
    __half *d_z_step = nullptr;
    __half *d_z_eff = nullptr;
    __half *d_z_proj = nullptr;
    __half *d_bh = nullptr;
    __half *d_bhn = nullptr;
    __half *d_bemb = nullptr;
    __half *d_bgi = nullptr;
    __half *d_bgh = nullptr;
    __half *d_blora = nullptr;
    __half *d_blogits = nullptr;

    float *d_h_raw = nullptr;
    __half *d_hn = nullptr;
    __half *d_bmid = nullptr;
    __half *d_deltas = nullptr;
    int32_t *d_has_h = nullptr;
    int32_t *d_in_tok = nullptr;
    int32_t *d_t1_buf = nullptr;
    int32_t *d_t1_len = nullptr;
    int32_t *d_out_drafts = nullptr;
    float *d_out_logps = nullptr;
    float *d_out_z_eff = nullptr;
    float *d_log_p_tok = nullptr;
    int32_t *d_byte_steps = nullptr;
    int32_t *d_top16_ids = nullptr;
    float *d_top16_lps = nullptr;

    int32_t *d_cur_node = nullptr;
    int32_t *d_cur_b_in = nullptr;
    int32_t *d_deepest_tok = nullptr;
    int32_t *d_done_flag = nullptr;
    int32_t *d_out_tok = nullptr;

    cudaGraphExec_t g_observe_exec = nullptr;
    cudaGraphExec_t g_propose_exec[K_HORIZONS + 1] = {nullptr};
};

static __half* upload_f32_as_f16(const float* src, size_t n) {
    std::vector<__half> tmp(n);
    for (size_t i = 0; i < n; ++i) tmp[i] = __float2half(src[i]);
    __half* dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, n * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(dst, tmp.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    return dst;
}

// Quantize row-major [out_dim, in_dim] FP32 -> symmetric per-row int8 + fp16 scale
static void upload_f32_as_w8a16(
    const float* src,
    int out_dim,
    int in_dim,
    int8_t** dst_q,
    __half** dst_s
) {
    size_t n = (size_t)out_dim * (size_t)in_dim;
    std::vector<int8_t> q(n);
    std::vector<__half> s(out_dim);
    for (int o = 0; o < out_dim; ++o) {
        const float* row = src + (size_t)o * in_dim;
        float amax = 1e-6f;
        for (int i = 0; i < in_dim; ++i) {
            float a = fabsf(row[i]);
            if (a > amax) amax = a;
        }
        float scale = amax / 127.0f;
        float inv_s = 127.0f / amax;
        s[o] = __float2half(scale);
        int8_t* qrow = q.data() + (size_t)o * in_dim;
        for (int i = 0; i < in_dim; ++i) {
            float v = roundf(row[i] * inv_s);
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            qrow[i] = (int8_t)v;
        }
    }
    CUDA_CHECK(cudaMalloc(dst_q, n * sizeof(int8_t)));
    CUDA_CHECK(cudaMemcpy(*dst_q, q.data(), n * sizeof(int8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(dst_s, (size_t)out_dim * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(*dst_s, s.data(), (size_t)out_dim * sizeof(__half), cudaMemcpyHostToDevice));
}

template <typename T>
static T* upload_raw(const T* src, size_t n) {
    T* dst = nullptr;
    CUDA_CHECK(cudaMalloc(&dst, n * sizeof(T)));
    if (src != nullptr && n > 0) {
        CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
    } else if (n > 0) {
        CUDA_CHECK(cudaMemset(dst, 0, n * sizeof(T)));
    }
    return dst;
}

static void launch_backbone_step(UniSpecCudaCtx* c, __half* state_ptr, __half* z_out_ptr) {
    cudaStream_t s = c->stream;
    int d_u = c->d_u;
    int inter = c->mlp_inter;
    for (int l = 0; l < c->n_layers; ++l) {
        BlockDevW8& b = c->blocks[l];
        __half* hl = state_ptr + (size_t)l * d_u;
        k_rmsnorm_f16<<<1, 256, 0, s>>>(c->d_x, b.n1_w, c->d_nx, d_u);
        k_gemv_w8a16<<<(3 * d_u + 3) / 4, 128, 0, s>>>(b.w_ih_q, b.w_ih_s, c->d_nx, b.b_ih, c->d_gi, 3 * d_u, d_u);
        k_gemv_w8a16<<<(3 * d_u + 3) / 4, 128, 0, s>>>(b.w_hh_q, b.w_hh_s, hl, b.b_hh, c->d_gh, 3 * d_u, d_u);
        k_gru_gates_res_f16<<<(d_u + 255) / 256, 256, 0, s>>>(c->d_gi, c->d_gh, hl, c->d_x, d_u);

        k_rmsnorm_f16<<<1, 256, 0, s>>>(c->d_x, b.n2_w, c->d_nx, d_u);
        k_gemv_w8a16<<<(2 * inter + 3) / 4, 128, 0, s>>>(b.w13_q, b.w13_s, c->d_nx, nullptr, c->d_gu, 2 * inter, d_u);
        k_swiglu_f16<<<(inter + 255) / 256, 256, 0, s>>>(c->d_gu, c->d_act, inter);
        k_gemv_add_w8a16<<<(d_u + 3) / 4, 128, 0, s>>>(b.w2_q, b.w2_s, c->d_act, c->d_x, d_u, inter);
    }
    k_rmsnorm_f16<<<1, 256, 0, s>>>(c->d_x, c->out_norm_w, z_out_ptr, d_u);
}

static void launch_propose_k(UniSpecCudaCtx* c, int K) {
    cudaStream_t s = c->stream;
    int d_u = c->d_u;
    int hd = c->byte_head_dim;
    const __half* zp_opt = c->every_step_z ? c->d_z_proj : nullptr;

    if (c->hidden_dim > 0) {
        k_bridge_norm_f16<<<1, 256, 0, s>>>(c->d_h_raw, c->bridge_ema_mu, c->bridge_ema_var, c->d_hn, c->hidden_dim);
        k_gemv_f16<<<(BRIDGE_BOTTLENECK + 3) / 4, 128, 0, s>>>(c->bridge_fc1, c->d_hn, nullptr, c->d_bmid, BRIDGE_BOTTLENECK, c->hidden_dim);
        k_silu_inplace_f16<<<(BRIDGE_BOTTLENECK + 255) / 256, 256, 0, s>>>(c->d_bmid, BRIDGE_BOTTLENECK);
        k_gemv_f16<<<(K_HORIZONS * d_u + 3) / 4, 128, 0, s>>>(c->bridge_fc2, c->d_bmid, nullptr, c->d_deltas, K_HORIZONS * d_u, BRIDGE_BOTTLENECK);
    }

    for (int step = 0; step < K; ++step) {
        k_add_bridge_delta_f16<<<(d_u + 255) / 256, 256, 0, s>>>(
            c->d_z, c->d_deltas, c->bridge_ema_count, c->d_has_h, step, d_u, c->d_z_step
        );
        k_vecmat_add_eye_f16<<<(d_u + 3) / 4, 128, 0, s>>>(c->d_z_step, c->w_res_T, c->d_z_eff, d_u);
        k_save_z_eff_f32<<<(d_u + 255) / 256, 256, 0, s>>>(c->d_z_eff, c->d_out_z_eff + (size_t)step * d_u, d_u);

        // Byte-trie decode
        k_gemv_f16<<<(hd + 3) / 4, 128, 0, s>>>(c->z_to_gru_w, c->d_z_eff, nullptr, c->d_z_proj, hd, d_u);
        k_tanh_copy_f16<<<(hd + 255) / 256, 256, 0, s>>>(c->d_z_proj, c->d_bh, hd);
        k_trie_walk_init<<<1, 1, 0, s>>>(c->d_cur_node, c->d_cur_b_in, c->d_deepest_tok, c->d_done_flag, c->d_out_tok, c->d_log_p_tok, c->d_byte_steps);

        for (int bstep = 0; bstep < c->max_walk_steps; ++bstep) {
            k_gather_sub_byte_emb_f16<<<(hd + 255) / 256, 256, 0, s>>>(c->sub_byte_emb, c->d_cur_b_in, zp_opt, hd, c->d_bemb);
            k_gemv_f16<<<(3 * hd + 3) / 4, 128, 0, s>>>(c->byte_gru_w_ih, c->d_bemb, c->byte_gru_b_ih, c->d_bgi, 3 * hd, hd);
            k_gemv_f16<<<(3 * hd + 3) / 4, 128, 0, s>>>(c->byte_gru_w_hh, c->d_bh, c->byte_gru_b_hh, c->d_bgh, 3 * hd, hd);
            k_gru_gates_res_f16<<<(hd + 255) / 256, 256, 0, s>>>(c->d_bgi, c->d_bgh, c->d_bh, nullptr, hd);
            k_rmsnorm_f16<<<1, 256, 0, s>>>(c->d_bh, c->byte_norm_w, c->d_bhn, hd);
            k_gemv_f16<<<(BYTE_VOCAB + 3) / 4, 128, 0, s>>>(c->byte_head_w, c->d_bhn, c->byte_head_b, c->d_blogits, BYTE_VOCAB, hd);
            k_gemv_f16<<<(BYTE_LORA_RANK + 3) / 4, 128, 0, s>>>(c->byte_lora_a, c->d_bhn, nullptr, c->d_blora, BYTE_LORA_RANK, hd);
            k_gemv_add_f16<<<(BYTE_VOCAB + 3) / 4, 128, 0, s>>>(c->byte_lora_b, c->d_blora, c->d_blogits, BYTE_VOCAB, BYTE_LORA_RANK);
            k_trie_mask_and_step<<<1, 1, 0, s>>>(
                c->d_blogits, c->trie_tok, c->trie_child_bits, c->edge_keys, c->edge_vals,
                c->hash_mask, c->max_probe, c->primary_eos_id,
                c->d_cur_node, c->d_cur_b_in, c->d_deepest_tok, c->d_done_flag, c->d_out_tok, c->d_log_p_tok, c->d_byte_steps
            );
        }
        k_trie_walk_finalize<<<1, 1, 0, s>>>(
            c->trie_tok, c->d_cur_node, c->d_deepest_tok, c->d_done_flag, c->d_log_p_tok, c->d_byte_steps,
            c->d_t1_buf, c->d_t1_len, step, c->d_out_tok, c->d_out_drafts, c->d_out_logps, c->d_in_tok
        );

        if (step + 1 < K) {
            k_embed_q8_lookup_f16<<<(d_u + 255) / 256, 256, 0, s>>>(c->e_q8, c->e_scale, c->d_in_tok, c->vocab_size, d_u, c->d_x);
            launch_backbone_step(c, c->d_state, c->d_z);
        }
    }
}

extern "C" {

UniSpecCudaCtx* unispec_cuda_create(
    int d_u,
    int n_layers,
    int mlp_inter,
    int byte_head_dim,
    int every_step_z,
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
    int max_walk_steps,
    int hidden_dim
) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return nullptr;
    }
    auto* c = new UniSpecCudaCtx();
    CUDA_CHECK(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking));
    c->d_u = d_u;
    c->n_layers = n_layers;
    c->mlp_inter = mlp_inter;
    c->byte_head_dim = byte_head_dim;
    c->every_step_z = every_step_z;
    c->vocab_size = vocab_size;
    c->hidden_dim = hidden_dim;
    c->max_walk_steps = max_walk_steps;
    c->hash_mask = (uint64_t)(hash_cap - 1);
    c->max_probe = max_probe;
    c->primary_eos_id = primary_eos_id;

    c->blocks.resize(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        c->blocks[l].n1_w = upload_f32_as_f16(block_n1[l], d_u);
        upload_f32_as_w8a16(block_w_ih[l], 3 * d_u, d_u, &c->blocks[l].w_ih_q, &c->blocks[l].w_ih_s);
        c->blocks[l].b_ih = upload_f32_as_f16(block_b_ih[l], 3 * d_u);
        upload_f32_as_w8a16(block_w_hh[l], 3 * d_u, d_u, &c->blocks[l].w_hh_q, &c->blocks[l].w_hh_s);
        c->blocks[l].b_hh = upload_f32_as_f16(block_b_hh[l], 3 * d_u);
        c->blocks[l].n2_w = upload_f32_as_f16(block_n2[l], d_u);
        upload_f32_as_w8a16(block_w13[l], 2 * mlp_inter, d_u, &c->blocks[l].w13_q, &c->blocks[l].w13_s);
        upload_f32_as_w8a16(block_w2[l], d_u, mlp_inter, &c->blocks[l].w2_q, &c->blocks[l].w2_s);
    }
    int hd = byte_head_dim;
    c->out_norm_w = upload_f32_as_f16(out_norm_w, d_u);
    c->z_to_gru_w = upload_f32_as_f16(z_to_gru_w, (size_t)hd * d_u);
    c->sub_byte_emb = upload_f32_as_f16(sub_byte_emb, (size_t)(BYTE_VOCAB + 1) * hd);
    c->byte_gru_w_ih = upload_f32_as_f16(byte_gru_w_ih, (size_t)3 * hd * hd);
    c->byte_gru_b_ih = upload_f32_as_f16(byte_gru_b_ih, 3 * hd);
    c->byte_gru_w_hh = upload_f32_as_f16(byte_gru_w_hh, (size_t)3 * hd * hd);
    c->byte_gru_b_hh = upload_f32_as_f16(byte_gru_b_hh, 3 * hd);
    c->byte_norm_w = upload_f32_as_f16(byte_norm_w, hd);
    c->byte_head_w = upload_f32_as_f16(byte_head_w, (size_t)BYTE_VOCAB * hd);
    c->byte_head_b = upload_f32_as_f16(byte_head_b, BYTE_VOCAB);

    c->e_q8 = upload_raw<int8_t>(e_q8, (size_t)vocab_size * d_u);
    c->e_scale = upload_raw<float>(e_scale, (size_t)vocab_size);
    c->trie_tok = upload_raw<int32_t>(trie_tok, num_trie_nodes);
    c->trie_child_bits = upload_raw<uint64_t>(trie_child_bits, num_trie_nodes * 4);
    c->edge_keys = upload_raw<int64_t>(edge_keys, hash_cap);
    c->edge_vals = upload_raw<int32_t>(edge_vals, hash_cap);

    // Adapter buffers
    c->w_res_T = upload_raw<__half>(nullptr, (size_t)d_u * d_u);
    c->byte_lora_a = upload_raw<__half>(nullptr, (size_t)BYTE_LORA_RANK * hd);
    c->byte_lora_b = upload_raw<__half>(nullptr, (size_t)BYTE_VOCAB * BYTE_LORA_RANK);
    if (hidden_dim > 0) {
        c->bridge_fc1 = upload_raw<__half>(nullptr, (size_t)BRIDGE_BOTTLENECK * hidden_dim);
        c->bridge_fc2 = upload_raw<__half>(nullptr, (size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK);
        c->bridge_ema_mu = upload_raw<float>(nullptr, (size_t)hidden_dim);
        c->bridge_ema_var = upload_raw<float>(nullptr, (size_t)hidden_dim);
        c->d_h_raw = upload_raw<float>(nullptr, (size_t)hidden_dim);
        c->d_hn = upload_raw<__half>(nullptr, (size_t)hidden_dim);
        c->d_bmid = upload_raw<__half>(nullptr, BRIDGE_BOTTLENECK);
        c->d_deltas = upload_raw<__half>(nullptr, (size_t)K_HORIZONS * d_u);
    }
    c->bridge_ema_count = upload_raw<int64_t>(nullptr, 1);

    // Static scratch buffers
    c->d_state = upload_raw<__half>(nullptr, (size_t)n_layers * d_u);
    c->d_obs_state = upload_raw<__half>(nullptr, (size_t)n_layers * d_u);
    c->d_obs_z = upload_raw<__half>(nullptr, d_u);
    c->d_slot_states = upload_raw<__half>(nullptr, (size_t)MAX_CUDA_SLOTS * n_layers * d_u);
    c->d_slot_z = upload_raw<__half>(nullptr, (size_t)MAX_CUDA_SLOTS * d_u);
    c->active_slot = 0;
    c->d_z = upload_raw<__half>(nullptr, d_u);
    c->d_x = upload_raw<__half>(nullptr, d_u);
    c->d_nx = upload_raw<__half>(nullptr, d_u);
    c->d_gi = upload_raw<__half>(nullptr, 3 * d_u);
    c->d_gh = upload_raw<__half>(nullptr, 3 * d_u);
    c->d_gu = upload_raw<__half>(nullptr, 2 * mlp_inter);
    c->d_act = upload_raw<__half>(nullptr, mlp_inter);
    c->d_z_step = upload_raw<__half>(nullptr, d_u);
    c->d_z_eff = upload_raw<__half>(nullptr, d_u);
    c->d_z_proj = upload_raw<__half>(nullptr, hd);
    c->d_bh = upload_raw<__half>(nullptr, hd);
    c->d_bhn = upload_raw<__half>(nullptr, hd);
    c->d_bemb = upload_raw<__half>(nullptr, hd);
    c->d_bgi = upload_raw<__half>(nullptr, 3 * hd);
    c->d_bgh = upload_raw<__half>(nullptr, 3 * hd);
    c->d_blora = upload_raw<__half>(nullptr, BYTE_LORA_RANK);
    c->d_blogits = upload_raw<__half>(nullptr, BYTE_VOCAB);
    c->d_has_h = upload_raw<int32_t>(nullptr, 1);
    c->d_in_tok = upload_raw<int32_t>(nullptr, 1);
    c->d_t1_buf = upload_raw<int32_t>(nullptr, K_HORIZONS);
    c->d_t1_len = upload_raw<int32_t>(nullptr, 1);
    c->d_out_drafts = upload_raw<int32_t>(nullptr, K_HORIZONS);
    c->d_out_logps = upload_raw<float>(nullptr, K_HORIZONS);
    c->d_out_z_eff = upload_raw<float>(nullptr, (size_t)K_HORIZONS * d_u);
    c->d_log_p_tok = upload_raw<float>(nullptr, 1);
    c->d_byte_steps = upload_raw<int32_t>(nullptr, 1);
    c->d_top16_ids = upload_raw<int32_t>(nullptr, (K_HORIZONS + 1) * 16);
    c->d_top16_lps = upload_raw<float>(nullptr, (K_HORIZONS + 1) * 16);
    c->d_cur_node = upload_raw<int32_t>(nullptr, 1);
    c->d_cur_b_in = upload_raw<int32_t>(nullptr, 1);
    c->d_deepest_tok = upload_raw<int32_t>(nullptr, 1);
    c->d_done_flag = upload_raw<int32_t>(nullptr, 1);
    c->d_out_tok = upload_raw<int32_t>(nullptr, 1);

    // Capture observe-step graph
    {
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal));
        k_embed_q8_lookup_f16<<<(d_u + 255) / 256, 256, 0, c->stream>>>(c->e_q8, c->e_scale, c->d_in_tok, c->vocab_size, d_u, c->d_x);
        launch_backbone_step(c, c->d_obs_state, c->d_obs_z);
        CUDA_CHECK(cudaStreamEndCapture(c->stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&c->g_observe_exec, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }

    // Capture propose(K) graphs for K = 1..5
    for (int K = 1; K <= K_HORIZONS; ++K) {
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal));
        launch_propose_k(c, K);
        CUDA_CHECK(cudaStreamEndCapture(c->stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&c->g_propose_exec[K], g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaStreamSynchronize(c->stream));
    return c;
}

void unispec_cuda_sync_adapter(
    UniSpecCudaCtx* c,
    const float* w_res,
    const float* byte_lora_a,
    const float* byte_lora_b,
    const float* bridge_fc1,
    const float* bridge_fc2,
    const float* bridge_ema_mu,
    const float* bridge_ema_var,
    int64_t bridge_ema_count
) {
    if (!c) return;
    int d_u = c->d_u;
    int hd = c->byte_head_dim;
    std::vector<__half> tmp_w((size_t)d_u * d_u);
    for (int i = 0; i < d_u; ++i)
        for (int j = 0; j < d_u; ++j)
            tmp_w[(size_t)j * d_u + i] = __float2half(w_res[(size_t)i * d_u + j]);
    CUDA_CHECK(cudaMemcpyAsync(c->w_res_T, tmp_w.data(), tmp_w.size() * sizeof(__half), cudaMemcpyHostToDevice, c->stream));

    std::vector<__half> tmp_la((size_t)BYTE_LORA_RANK * hd);
    for (size_t i = 0; i < tmp_la.size(); ++i) tmp_la[i] = __float2half(byte_lora_a[i]);
    CUDA_CHECK(cudaMemcpyAsync(c->byte_lora_a, tmp_la.data(), tmp_la.size() * sizeof(__half), cudaMemcpyHostToDevice, c->stream));

    std::vector<__half> tmp_lb((size_t)BYTE_VOCAB * BYTE_LORA_RANK);
    for (size_t i = 0; i < tmp_lb.size(); ++i) tmp_lb[i] = __float2half(byte_lora_b[i]);
    CUDA_CHECK(cudaMemcpyAsync(c->byte_lora_b, tmp_lb.data(), tmp_lb.size() * sizeof(__half), cudaMemcpyHostToDevice, c->stream));

    if (c->hidden_dim > 0 && bridge_fc1 && bridge_fc2 && bridge_ema_mu && bridge_ema_var) {
        size_t n1 = (size_t)BRIDGE_BOTTLENECK * c->hidden_dim;
        std::vector<__half> t1(n1);
        for (size_t i = 0; i < n1; ++i) t1[i] = __float2half(bridge_fc1[i]);
        CUDA_CHECK(cudaMemcpyAsync(c->bridge_fc1, t1.data(), n1 * sizeof(__half), cudaMemcpyHostToDevice, c->stream));

        size_t n2 = (size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK;
        std::vector<__half> t2(n2);
        for (size_t i = 0; i < n2; ++i) t2[i] = __float2half(bridge_fc2[i]);
        CUDA_CHECK(cudaMemcpyAsync(c->bridge_fc2, t2.data(), n2 * sizeof(__half), cudaMemcpyHostToDevice, c->stream));

        CUDA_CHECK(cudaMemcpyAsync(c->bridge_ema_mu, bridge_ema_mu, (size_t)c->hidden_dim * sizeof(float), cudaMemcpyHostToDevice, c->stream));
        CUDA_CHECK(cudaMemcpyAsync(c->bridge_ema_var, bridge_ema_var, (size_t)c->hidden_dim * sizeof(float), cudaMemcpyHostToDevice, c->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(c->bridge_ema_count, &bridge_ema_count, sizeof(int64_t), cudaMemcpyHostToDevice, c->stream));
    CUDA_CHECK(cudaStreamSynchronize(c->stream));
}

void unispec_cuda_select_slot(UniSpecCudaCtx* c, int slot_id) {
    if (!c || slot_id < 0 || slot_id >= MAX_CUDA_SLOTS || slot_id == c->active_slot) return;
    size_t st_elems = (size_t)c->n_layers * c->d_u;
    size_t z_elems = (size_t)c->d_u;
    size_t st_bytes = st_elems * sizeof(__half);
    size_t z_bytes = z_elems * sizeof(__half);
    CUDA_CHECK(cudaMemcpyAsync(c->d_slot_states + (size_t)c->active_slot * st_elems, c->d_obs_state, st_bytes, cudaMemcpyDeviceToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_slot_z + (size_t)c->active_slot * z_elems, c->d_obs_z, z_bytes, cudaMemcpyDeviceToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_obs_state, c->d_slot_states + (size_t)slot_id * st_elems, st_bytes, cudaMemcpyDeviceToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_obs_z, c->d_slot_z + (size_t)slot_id * z_elems, z_bytes, cudaMemcpyDeviceToDevice, c->stream));
    c->active_slot = slot_id;
}

void unispec_cuda_reset_slot(UniSpecCudaCtx* c, int slot_id) {
    if (!c || slot_id < 0 || slot_id >= MAX_CUDA_SLOTS) return;
    size_t st_elems = (size_t)c->n_layers * c->d_u;
    size_t z_elems = (size_t)c->d_u;
    size_t st_bytes = st_elems * sizeof(__half);
    size_t z_bytes = z_elems * sizeof(__half);
    CUDA_CHECK(cudaMemsetAsync(c->d_slot_states + (size_t)slot_id * st_elems, 0, st_bytes, c->stream));
    CUDA_CHECK(cudaMemsetAsync(c->d_slot_z + (size_t)slot_id * z_elems, 0, z_bytes, c->stream));
    if (slot_id == c->active_slot) {
        CUDA_CHECK(cudaMemsetAsync(c->d_obs_state, 0, st_bytes, c->stream));
        CUDA_CHECK(cudaMemsetAsync(c->d_obs_z, 0, z_bytes, c->stream));
    }
}

void unispec_cuda_reset_state(UniSpecCudaCtx* c) {
    if (!c) return;
    unispec_cuda_reset_slot(c, c->active_slot);
}

void unispec_cuda_observe_tokens(
    UniSpecCudaCtx* c,
    const int32_t* token_ids,
    size_t num_tokens,
    float* out_z_steps_or_null
) {
    if (!c || num_tokens == 0) return;
    int d_u = c->d_u;
    std::vector<__half> h_z(d_u);
    for (size_t i = 0; i < num_tokens; ++i) {
        int32_t tid = token_ids[i];
        if (tid < 0) continue;
        if (out_z_steps_or_null != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(h_z.data(), c->d_obs_z, (size_t)d_u * sizeof(__half), cudaMemcpyDeviceToHost, c->stream));
            CUDA_CHECK(cudaStreamSynchronize(c->stream));
            float* dst = out_z_steps_or_null + i * d_u;
            for (int j = 0; j < d_u; ++j) dst[j] = __half2float(h_z[j]);
        }
        CUDA_CHECK(cudaMemcpyAsync(c->d_in_tok, &tid, sizeof(int32_t), cudaMemcpyHostToDevice, c->stream));
        CUDA_CHECK(cudaGraphLaunch(c->g_observe_exec, c->stream));
    }
}

void unispec_cuda_propose(
    UniSpecCudaCtx* c,
    int K,
    const float* h_raw_or_null,
    const int32_t* t1_buf,
    int t1_len,
    int32_t* out_drafts,
    float* out_logps_or_null,
    float* out_z_eff_or_null
) {
    if (!c || K < 1 || K > K_HORIZONS) return;
    int d_u = c->d_u;
    CUDA_CHECK(cudaMemcpyAsync(c->d_state, c->d_obs_state, (size_t)c->n_layers * d_u * sizeof(__half), cudaMemcpyDeviceToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_z, c->d_obs_z, (size_t)d_u * sizeof(__half), cudaMemcpyDeviceToDevice, c->stream));

    int32_t has_h = (c->hidden_dim > 0 && h_raw_or_null != nullptr) ? 1 : 0;
    CUDA_CHECK(cudaMemcpyAsync(c->d_has_h, &has_h, sizeof(int32_t), cudaMemcpyHostToDevice, c->stream));
    if (has_h) {
        CUDA_CHECK(cudaMemcpyAsync(c->d_h_raw, h_raw_or_null, (size_t)c->hidden_dim * sizeof(float), cudaMemcpyHostToDevice, c->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(c->d_t1_buf, t1_buf, K_HORIZONS * sizeof(int32_t), cudaMemcpyHostToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_t1_len, &t1_len, sizeof(int32_t), cudaMemcpyHostToDevice, c->stream));

    CUDA_CHECK(cudaGraphLaunch(c->g_propose_exec[K], c->stream));
    CUDA_CHECK(cudaMemcpyAsync(out_drafts, c->d_out_drafts, K * sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream));
    if (out_logps_or_null != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(out_logps_or_null, c->d_out_logps, K * sizeof(float), cudaMemcpyDeviceToHost, c->stream));
    }
    if (out_z_eff_or_null != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(out_z_eff_or_null, c->d_out_z_eff, (size_t)K * d_u * sizeof(float), cudaMemcpyDeviceToHost, c->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(c->stream));
}

void unispec_cuda_extract_dev_obs(
    UniSpecCudaCtx* c,
    const float* d_hidden_or_null,
    const float* d_logits_base_or_null,
    int64_t logits_stride,
    int n_comm,
    float* out_h_host_or_null,
    int32_t* out_tk_ids_host_or_null,
    float* out_tk_lps_host_or_null
) {
    if (!c) return;
    int rows = n_comm;
    if (rows > K_HORIZONS + 1) rows = K_HORIZONS + 1;
    bool did_work = false;
    if (d_logits_base_or_null != nullptr && rows > 0 && c->vocab_size >= 16 &&
        out_tk_ids_host_or_null != nullptr && out_tk_lps_host_or_null != nullptr) {
        int64_t stride = logits_stride > 0 ? logits_stride : (int64_t)c->vocab_size;
        k_top16_logits_f32<<<rows, 256, 0, c->stream>>>(
            d_logits_base_or_null, stride, c->vocab_size, c->d_top16_ids, c->d_top16_lps
        );
        CUDA_CHECK(cudaMemcpyAsync(out_tk_ids_host_or_null, c->d_top16_ids, (size_t)rows * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream));
        CUDA_CHECK(cudaMemcpyAsync(out_tk_lps_host_or_null, c->d_top16_lps, (size_t)rows * 16 * sizeof(float), cudaMemcpyDeviceToHost, c->stream));
        did_work = true;
    }
    if (d_hidden_or_null != nullptr && out_h_host_or_null != nullptr && c->hidden_dim > 0) {
        CUDA_CHECK(cudaMemcpyAsync(out_h_host_or_null, d_hidden_or_null, (size_t)c->hidden_dim * sizeof(float), cudaMemcpyDeviceToHost, c->stream));
        did_work = true;
    }
    if (did_work) {
        CUDA_CHECK(cudaStreamSynchronize(c->stream));
    }
}

void unispec_cuda_get_live_adapter_ptrs(
    UniSpecCudaCtx* c,
    __half** w_res_T,
    __half** byte_lora_a,
    __half** byte_lora_b,
    __half** bridge_fc1,
    __half** bridge_fc2,
    float** bridge_ema_mu,
    float** bridge_ema_var,
    int64_t** bridge_ema_count,
    cudaStream_t* infer_stream
) {
    if (!c) return;
    *w_res_T = c->w_res_T;
    *byte_lora_a = c->byte_lora_a;
    *byte_lora_b = c->byte_lora_b;
    *bridge_fc1 = c->bridge_fc1;
    *bridge_fc2 = c->bridge_fc2;
    *bridge_ema_mu = c->bridge_ema_mu;
    *bridge_ema_var = c->bridge_ema_var;
    *bridge_ema_count = c->bridge_ema_count;
    *infer_stream = c->stream;
}

void unispec_cuda_destroy(UniSpecCudaCtx* c) {
    if (!c) return;
    if (c->g_observe_exec) cudaGraphExecDestroy(c->g_observe_exec);
    for (int k = 1; k <= K_HORIZONS; ++k) {
        if (c->g_propose_exec[k]) cudaGraphExecDestroy(c->g_propose_exec[k]);
    }
    for (int l = 0; l < c->n_layers; ++l) {
        cudaFree(c->blocks[l].n1_w);
        cudaFree(c->blocks[l].w_ih_q); cudaFree(c->blocks[l].w_ih_s); cudaFree(c->blocks[l].b_ih);
        cudaFree(c->blocks[l].w_hh_q); cudaFree(c->blocks[l].w_hh_s); cudaFree(c->blocks[l].b_hh);
        cudaFree(c->blocks[l].n2_w);
        cudaFree(c->blocks[l].w13_q); cudaFree(c->blocks[l].w13_s);
        cudaFree(c->blocks[l].w2_q); cudaFree(c->blocks[l].w2_s);
    }
    cudaFree(c->out_norm_w); cudaFree(c->z_to_gru_w); cudaFree(c->sub_byte_emb);
    cudaFree(c->byte_gru_w_ih); cudaFree(c->byte_gru_b_ih); cudaFree(c->byte_gru_w_hh); cudaFree(c->byte_gru_b_hh);
    cudaFree(c->byte_norm_w); cudaFree(c->byte_head_w); cudaFree(c->byte_head_b);
    cudaFree(c->e_q8); cudaFree(c->e_scale);
    cudaFree(c->trie_tok); cudaFree(c->trie_child_bits); cudaFree(c->edge_keys); cudaFree(c->edge_vals);
    cudaFree(c->w_res_T); cudaFree(c->byte_lora_a); cudaFree(c->byte_lora_b);
    if (c->hidden_dim > 0) {
        cudaFree(c->bridge_fc1); cudaFree(c->bridge_fc2);
        cudaFree(c->bridge_ema_mu); cudaFree(c->bridge_ema_var);
        cudaFree(c->d_h_raw); cudaFree(c->d_hn); cudaFree(c->d_bmid); cudaFree(c->d_deltas);
    }
    cudaFree(c->bridge_ema_count);
    cudaFree(c->d_state); cudaFree(c->d_obs_state); cudaFree(c->d_obs_z);
    cudaFree(c->d_slot_states); cudaFree(c->d_slot_z);
    cudaFree(c->d_z); cudaFree(c->d_x); cudaFree(c->d_nx);
    cudaFree(c->d_gi); cudaFree(c->d_gh); cudaFree(c->d_gu); cudaFree(c->d_act);
    cudaFree(c->d_z_step); cudaFree(c->d_z_eff); cudaFree(c->d_z_proj);
    cudaFree(c->d_bh); cudaFree(c->d_bhn); cudaFree(c->d_bemb);
    cudaFree(c->d_bgi); cudaFree(c->d_bgh); cudaFree(c->d_blora); cudaFree(c->d_blogits);
    cudaFree(c->d_has_h); cudaFree(c->d_in_tok); cudaFree(c->d_t1_buf); cudaFree(c->d_t1_len);
    cudaFree(c->d_out_drafts); cudaFree(c->d_out_logps); cudaFree(c->d_out_z_eff);
    cudaFree(c->d_log_p_tok); cudaFree(c->d_byte_steps); cudaFree(c->d_top16_ids); cudaFree(c->d_top16_lps);
    cudaFree(c->d_cur_node); cudaFree(c->d_cur_b_in);
    cudaFree(c->d_deepest_tok); cudaFree(c->d_done_flag); cudaFree(c->d_out_tok);
    if (c->stream) cudaStreamDestroy(c->stream);
    delete c;
}

} // extern "C"
