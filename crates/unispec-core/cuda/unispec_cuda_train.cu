// Least-priority GPU AsyncAdapterTrainer (`cublasSgemm` + parallel 1-CTA-per-item byte BPTT +
// fused AdamW + non-blocking cudaEventQuery -> 2 us D2D FP32->FP16 swap into live CUDA-graph buffers).
// Dynamically supports 25M (d_u=512, hd=256) and 50M (d_u=640, hd=384, every_step_z=1).
// Matches `src/online_trainer.rs` CPU gradients & AdamW updates to < 1e-3.

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static constexpr int MAX_BYTE_HEAD_DIM = 384;
static constexpr int BYTE_LORA_RANK = 32;
static constexpr int BYTE_VOCAB = 258;
static constexpr int EOT_BYTE = 256;
static constexpr int K_HORIZONS = 5;
static constexpr int BRIDGE_BOTTLENECK = 256;
static constexpr float BRIDGE_SCALE = 16.0f / 256.0f;
static constexpr int64_t BRIDGE_EMA_WARMUP = 256;
static constexpr int L_TRAIN_MAX = 12;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "[unispec_cuda_train] %s:%d: %s\n",           \
                         __FILE__, __LINE__, cudaGetErrorString(_e));          \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t _s = (call);                                            \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "[unispec_cuda_train] %s:%d cublas=%d\n",     \
                         __FILE__, __LINE__, (int)_s);                         \
        }                                                                      \
    } while (0)

struct UniSpecCudaCtx;

extern "C" void unispec_cuda_get_live_adapter_ptrs(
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
);

__device__ __forceinline__ float t_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float t_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float t_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// ---------------------------------------------------------------------------
// Bridge normalization + SiLU + horizon scatter/gather kernels
// ---------------------------------------------------------------------------

__global__ void k_train_bridge_norm(
    const float* __restrict__ h_raw,
    const float* __restrict__ ema_mu,
    const float* __restrict__ ema_var,
    float* __restrict__ hn_out,
    int B_h,
    int D
) {
    int b = blockIdx.x;
    if (b >= B_h) return;
    __shared__ float s_warp[8];
    int tid = threadIdx.x;
    const float* hr = h_raw + (size_t)b * D;
    float* ho = hn_out + (size_t)b * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = hr[i];
        if (!isfinite(v)) v = 0.0f;
        v = fminf(fmaxf(v, -1e4f), 1e4f);
        float std = sqrtf(fmaxf(ema_var[i], 1e-6f)) + 1e-4f;
        float hs = (v - ema_mu[i]) / std;
        ss = fmaf(hs, hs, ss);
    }
    ss = t_warp_sum(ss);
    if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
        v = t_warp_sum(v);
        if (tid == 0) s_warp[0] = rsqrtf(v / float(D) + 1e-6f);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < D; i += blockDim.x) {
        float v = hr[i];
        if (!isfinite(v)) v = 0.0f;
        v = fminf(fmaxf(v, -1e4f), 1e4f);
        float std = sqrtf(fmaxf(ema_var[i], 1e-6f)) + 1e-4f;
        ho[i] = ((v - ema_mu[i]) / std) * inv;
    }
}

__global__ void k_train_silu_fwd(const float* __restrict__ pre, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = t_silu(pre[i]);
}

__global__ void k_train_silu_bwd(
    const float* __restrict__ pre,
    const float* __restrict__ d_out,
    float* __restrict__ d_pre,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float u = pre[i];
        float sg = t_sigmoid(u);
        d_pre[i] = d_out[i] * (sg * (1.0f + u * (1.0f - sg)));
    }
}

__global__ void k_train_add_bridge(
    const float* __restrict__ z_raw,
    const float* __restrict__ deltas,
    const int32_t* __restrict__ step_to_h,
    const int32_t* __restrict__ step_hor,
    float* __restrict__ z_in,
    int N_steps,
    int d_u
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int s = idx / d_u;
    int j = idx % d_u;
    if (s >= N_steps) return;
    float v = z_raw[idx];
    int hi = step_to_h[s];
    if (deltas != nullptr && hi >= 0) {
        int h = step_hor[s];
        v += deltas[(size_t)hi * (K_HORIZONS * d_u) + (size_t)h * d_u + j] * BRIDGE_SCALE;
    }
    z_in[idx] = v;
}

__global__ void k_train_scatter_d_deltas(
    const float* __restrict__ d_z_in,
    const int32_t* __restrict__ step_to_h,
    const int32_t* __restrict__ step_hor,
    float* __restrict__ d_deltas,
    int N_steps,
    int d_u
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int s = idx / d_u;
    int j = idx % d_u;
    if (s >= N_steps) return;
    int hi = step_to_h[s];
    if (hi >= 0) {
        int h = step_hor[s];
        atomicAdd(&d_deltas[(size_t)hi * (K_HORIZONS * d_u) + (size_t)h * d_u + j], d_z_in[idx] * BRIDGE_SCALE);
    }
}

__global__ void k_train_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_train_tanh_fwd(const float* __restrict__ pre, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tanhf(pre[i]);
}

__global__ void k_train_tanh_bwd_add(
    const float* __restrict__ h0,
    const float* __restrict__ d_h0,
    const float* __restrict__ d_extra_or_null,
    float* __restrict__ d_pre,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float y = h0[i];
        float v = d_h0[i] * (1.0f - y * y);
        if (d_extra_or_null != nullptr) v += d_extra_or_null[i];
        d_pre[i] = v;
    }
}

// ---------------------------------------------------------------------------
// 1-CTA-per-target-item parallel Byte-GRU + RMSNorm + Head/LoRA Fwd & BPTT Bwd
// Grid: M_items blocks, Block: hd threads (256 for 25M, 384 for 50M; <= 512)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(384, 1) k_byte_nll_fwd_bwd(
    const float* __restrict__ h0_all,           // [N_steps, hd]
    const float* __restrict__ z_proj_all,       // [N_steps, hd] (used if every_step_z != 0)
    int hd,
    int every_step_z,
    const int32_t* __restrict__ item_step,
    const int32_t* __restrict__ item_tok,
    const float* __restrict__ item_w,
    const uint16_t* __restrict__ v_b_ids,
    const uint8_t* __restrict__ v_b_lens,
    int max_trie_depth,
    int vocab_size,
    const float* __restrict__ sub_byte_emb,
    const float* __restrict__ bg_w_ih,
    const float* __restrict__ bg_b_ih,
    const float* __restrict__ bg_w_hh,
    const float* __restrict__ bg_b_hh,
    const float* __restrict__ b_norm_w,
    const float* __restrict__ b_head_w,
    const float* __restrict__ b_head_b,
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    float* __restrict__ grad_lora_a,
    float* __restrict__ grad_lora_b,
    float* __restrict__ d_h0_all,
    float* __restrict__ d_z_proj_extra_or_null,
    float* __restrict__ loss_accum,
    int M_items
) {
    int item = blockIdx.x;
    if (item >= M_items) return;
    int tid = threadIdx.x; // 0..hd-1
    if (tid >= hd) return;
    int n_warps = hd >> 5;

    int step_idx = item_step[item];
    int tok_id = item_tok[item];
    if (tok_id < 0) tok_id = 0;
    if (tok_id >= vocab_size) tok_id = vocab_size - 1;
    float w_scaled = item_w[item];
    if (w_scaled <= 0.0f) return;

    int b_len = (int)v_b_lens[tok_id];
    if (b_len > L_TRAIN_MAX - 1) b_len = L_TRAIN_MAX - 1;
    int seq_len = b_len + 1;
    const uint16_t* b_slice = v_b_ids + (size_t)tok_id * max_trie_depth;

    float h_prevs[L_TRAIN_MAX];
    float h_outs[L_TRAIN_MAX];
    float r_vals[L_TRAIN_MAX];
    float z_vals[L_TRAIN_MAX];
    float n_vals[L_TRAIN_MAX];
    float ghn_vals[L_TRAIN_MAX];
    float hn_vals[L_TRAIN_MAX];
    float inv_rms_vals[L_TRAIN_MAX];

    __shared__ float s_h[MAX_BYTE_HEAD_DIM];
    __shared__ float s_emb[MAX_BYTE_HEAD_DIM];
    __shared__ float s_hn[MAX_BYTE_HEAD_DIM];
    __shared__ float s_lora_mids[L_TRAIN_MAX][BYTE_LORA_RANK];
    __shared__ float s_probs[L_TRAIN_MAX][BYTE_VOCAB];
    __shared__ int s_ytgt[L_TRAIN_MAX];
    __shared__ float s_d_lg[BYTE_VOCAB];
    __shared__ float s_d_mid[BYTE_LORA_RANK];
    __shared__ float s_d_gh[3 * MAX_BYTE_HEAD_DIM];
    __shared__ float s_d_gi[3 * MAX_BYTE_HEAD_DIM];
    __shared__ float s_warp[16];

    float h_cur = h0_all[(size_t)step_idx * hd + tid];
    float z_proj_t = every_step_z ? z_proj_all[(size_t)step_idx * hd + tid] : 0.0f;
    int b_in = BYTE_VOCAB;

    for (int pos = 0; pos < seq_len; ++pos) {
        h_prevs[pos] = h_cur;
        s_h[tid] = h_cur;
        s_emb[tid] = sub_byte_emb[(size_t)b_in * hd + tid] + z_proj_t;
        __syncthreads();

        float gi_r = bg_b_ih[tid];
        float gi_z = bg_b_ih[hd + tid];
        float gi_n = bg_b_ih[2 * hd + tid];
        float gh_r = bg_b_hh[tid];
        float gh_z = bg_b_hh[hd + tid];
        float gh_n = bg_b_hh[2 * hd + tid];
        const float* wir = bg_w_ih + (size_t)tid * hd;
        const float* wiz = bg_w_ih + (size_t)(hd + tid) * hd;
        const float* win = bg_w_ih + (size_t)(2 * hd + tid) * hd;
        const float* whr = bg_w_hh + (size_t)tid * hd;
        const float* whz = bg_w_hh + (size_t)(hd + tid) * hd;
        const float* whn = bg_w_hh + (size_t)(2 * hd + tid) * hd;
        for (int j = 0; j < hd; ++j) {
            float ej = s_emb[j];
            float hj = s_h[j];
            gi_r = fmaf(wir[j], ej, gi_r);
            gi_z = fmaf(wiz[j], ej, gi_z);
            gi_n = fmaf(win[j], ej, gi_n);
            gh_r = fmaf(whr[j], hj, gh_r);
            gh_z = fmaf(whz[j], hj, gh_z);
            gh_n = fmaf(whn[j], hj, gh_n);
        }
        float r = t_sigmoid(gi_r + gh_r);
        float z = t_sigmoid(gi_z + gh_z);
        float n = tanhf(gi_n + r * gh_n);
        h_cur = n + z * (h_cur - n);

        r_vals[pos] = r;
        z_vals[pos] = z;
        n_vals[pos] = n;
        ghn_vals[pos] = gh_n;
        h_outs[pos] = h_cur;

        // RMSNorm across hd threads
        float ss = t_warp_sum(h_cur * h_cur);
        if ((tid & 31) == 0) s_warp[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < n_warps) ? s_warp[tid] : 0.0f;
            v = t_warp_sum(v);
            if (tid == 0) s_warp[0] = rsqrtf(v / float(hd) + 1e-6f);
        }
        __syncthreads();
        float inv = s_warp[0];
        inv_rms_vals[pos] = inv;
        float hn = h_cur * inv * b_norm_w[tid];
        hn_vals[pos] = hn;
        s_hn[tid] = hn;
        __syncthreads();

        // lora_mid[0..31] = lora_a @ hn
        if (tid < BYTE_LORA_RANK) {
            float acc = 0.0f;
            const float* row = lora_a + (size_t)tid * hd;
            for (int j = 0; j < hd; ++j) acc = fmaf(row[j], s_hn[j], acc);
            s_lora_mids[pos][tid] = acc;
        }
        __syncthreads();

        // logits[0..257] = byte_head(hn) + lora_b(lora_mid)
        for (int v = tid; v < BYTE_VOCAB; v += hd) {
            float acc = b_head_b[v];
            const float* hw = b_head_w + (size_t)v * hd;
            for (int j = 0; j < hd; ++j) acc = fmaf(hw[j], s_hn[j], acc);
            const float* lb = lora_b + (size_t)v * BYTE_LORA_RANK;
            for (int r_i = 0; r_i < BYTE_LORA_RANK; ++r_i) acc = fmaf(lb[r_i], s_lora_mids[pos][r_i], acc);
            s_probs[pos][v] = acc;
        }
        __syncthreads();

        if (tid == 0) {
            float mx = -1e30f;
            for (int v = 0; v < BYTE_VOCAB; ++v) {
                if (s_probs[pos][v] > mx) mx = s_probs[pos][v];
            }
            float se = 0.0f;
            for (int v = 0; v < BYTE_VOCAB; ++v) {
                float e = expf(s_probs[pos][v] - mx);
                s_probs[pos][v] = e;
                se += e;
            }
            float inv_se = 1.0f / se;
            for (int v = 0; v < BYTE_VOCAB; ++v) s_probs[pos][v] *= inv_se;

            int y_t = (pos < b_len) ? (int)b_slice[pos] : EOT_BYTE;
            if (y_t >= BYTE_VOCAB) y_t = BYTE_VOCAB - 1;
            s_ytgt[pos] = y_t;
            float p_y = fmaxf(s_probs[pos][y_t], 1e-12f);
            atomicAdd(loss_accum, -logf(p_y) * w_scaled);
        }
        __syncthreads();
        b_in = (pos < b_len) ? s_ytgt[pos] : EOT_BYTE;
    }

    // Reverse BPTT through pos = seq_len - 1 .. 0
    float d_h_next = 0.0f;
    float d_zp_acc = 0.0f;
    for (int pos = seq_len - 1; pos >= 0; --pos) {
        int y_t = s_ytgt[pos];
        for (int v = tid; v < BYTE_VOCAB; v += hd) {
            float p = s_probs[pos][v];
            s_d_lg[v] = ((v == y_t) ? (p - 1.0f) : p) * w_scaled;
        }
        s_hn[tid] = hn_vals[pos];
        __syncthreads();

        for (int v = tid; v < BYTE_VOCAB; v += hd) {
            float dv = s_d_lg[v];
            float* gb = grad_lora_b + (size_t)v * BYTE_LORA_RANK;
            for (int r_i = 0; r_i < BYTE_LORA_RANK; ++r_i) {
                atomicAdd(&gb[r_i], dv * s_lora_mids[pos][r_i]);
            }
        }
        if (tid < BYTE_LORA_RANK) {
            float acc = 0.0f;
            for (int v = 0; v < BYTE_VOCAB; ++v) {
                acc = fmaf(s_d_lg[v], lora_b[(size_t)v * BYTE_LORA_RANK + tid], acc);
            }
            s_d_mid[tid] = acc;
        }
        __syncthreads();

        float d_hn = 0.0f;
        for (int r_i = 0; r_i < BYTE_LORA_RANK; ++r_i) {
            float dr = s_d_mid[r_i];
            atomicAdd(&grad_lora_a[(size_t)r_i * hd + tid], dr * s_hn[tid]);
            d_hn = fmaf(dr, lora_a[(size_t)r_i * hd + tid], d_hn);
        }
        for (int v = 0; v < BYTE_VOCAB; ++v) {
            d_hn = fmaf(s_d_lg[v], b_head_w[(size_t)v * hd + tid], d_hn);
        }

        // RMSNorm backward
        float inv = inv_rms_vals[pos];
        float g_w = d_hn * b_norm_w[tid];
        float dot_gw_h = t_warp_sum(g_w * h_outs[pos]);
        if ((tid & 31) == 0) s_warp[tid >> 5] = dot_gw_h;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < n_warps) ? s_warp[tid] : 0.0f;
            v = t_warp_sum(v);
            if (tid == 0) s_warp[0] = v * (inv * inv) / float(hd);
        }
        __syncthreads();
        float mean_term = s_warp[0];
        float d_h = d_h_next + inv * (g_w - h_outs[pos] * mean_term);

        // GRUCell backward
        float r = r_vals[pos];
        float z = z_vals[pos];
        float n = n_vals[pos];
        float hp = h_prevs[pos];
        float ghn = ghn_vals[pos];

        float d_hp = d_h * z;
        float d_z = d_h * (hp - n);
        float d_n = d_h * (1.0f - z);
        float d_n_pre = d_n * (1.0f - n * n);
        float d_r = d_n_pre * ghn;
        float d_r_pre = d_r * r * (1.0f - r);
        float d_z_pre = d_z * z * (1.0f - z);

        s_d_gh[tid] = d_r_pre;
        s_d_gh[hd + tid] = d_z_pre;
        s_d_gh[2 * hd + tid] = d_n_pre * r;
        if (every_step_z) {
            s_d_gi[tid] = d_r_pre;
            s_d_gi[hd + tid] = d_z_pre;
            s_d_gi[2 * hd + tid] = d_n_pre;
        }
        __syncthreads();

        for (int o = 0; o < 3 * hd; ++o) {
            d_hp = fmaf(s_d_gh[o], bg_w_hh[(size_t)o * hd + tid], d_hp);
            if (every_step_z) {
                d_zp_acc = fmaf(s_d_gi[o], bg_w_ih[(size_t)o * hd + tid], d_zp_acc);
            }
        }
        d_h_next = d_hp;
        __syncthreads();
    }

    atomicAdd(&d_h0_all[(size_t)step_idx * hd + tid], d_h_next);
    if (every_step_z && d_z_proj_extra_or_null != nullptr) {
        atomicAdd(&d_z_proj_extra_or_null[(size_t)step_idx * hd + tid], d_zp_acc);
    }
}

// ---------------------------------------------------------------------------
// Global L2 Norm Clip + Fused AdamW + D2D FP32 -> FP16 Live Swap Kernels
// ---------------------------------------------------------------------------

__global__ void k_sum_sq_norm(const float* __restrict__ g, float* __restrict__ out_sq, int n) {
    __shared__ float s_warp[8];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (idx < n) ? g[idx] : 0.0f;
    float s = t_warp_sum(v * v);
    int tid = threadIdx.x;
    if ((tid & 31) == 0) s_warp[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float w = (tid < (blockDim.x >> 5)) ? s_warp[tid] : 0.0f;
        w = t_warp_sum(w);
        if (tid == 0) atomicAdd(out_sq, w);
    }
}

__global__ void k_adamw_update(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ sq_norm_ptr,
    float max_norm,
    float lr,
    float wd,
    float bc1,
    float bc2,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float norm = sqrtf(*sq_norm_ptr);
    float scale = (norm > max_norm && norm > 1e-12f) ? (max_norm / norm) : 1.0f;
    float gi = g[i] * scale;
    float mi = 0.9f * m[i] + 0.1f * gi;
    float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    p[i] = p[i] * (1.0f - lr * wd) - lr * m_hat / (sqrtf(v_hat) + 1e-8f);
}

__global__ void k_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_cast_transpose_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst_T, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    int r = idx / cols;
    int c = idx % cols;
    dst_T[c * rows + r] = __float2half(src[idx]);
}

// ---------------------------------------------------------------------------
// Trainer GPU Context
// ---------------------------------------------------------------------------

struct UniSpecCudaTrainerCtx {
    cudaStream_t train_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t ready_event = nullptr;
    bool swap_pending = false;

    int d_u = 512;
    int byte_head_dim = 256;
    int every_step_z = 0;

    int hidden_dim = 0;
    int vocab_size = 0;
    int max_trie_depth = 32;
    uint64_t adam_step = 0;
    float lr = 3e-4f;
    float wd = 1e-2f;

    float *z_to_gru_w = nullptr;
    float *sub_byte_emb = nullptr;
    float *bg_w_ih = nullptr, *bg_b_ih = nullptr;
    float *bg_w_hh = nullptr, *bg_b_hh = nullptr;
    float *b_norm_w = nullptr;
    float *b_head_w = nullptr, *b_head_b = nullptr;
    uint16_t *v_b_ids = nullptr;
    uint8_t *v_b_lens = nullptr;

    float *p_w_res = nullptr, *g_w_res = nullptr, *m_w_res = nullptr, *v_w_res = nullptr;
    float *p_la = nullptr, *g_la = nullptr, *m_la = nullptr, *v_la = nullptr;
    float *p_lb = nullptr, *g_lb = nullptr, *m_lb = nullptr, *v_lb = nullptr;
    float *p_fc1 = nullptr, *g_fc1 = nullptr, *m_fc1 = nullptr, *v_fc1 = nullptr;
    float *p_fc2 = nullptr, *g_fc2 = nullptr, *m_fc2 = nullptr, *v_fc2 = nullptr;
    float *d_ema_mu = nullptr, *d_ema_var = nullptr;
    int64_t host_ema_count = 0;

    int cap_steps = 0;
    int cap_items = 0;
    int cap_h = 0;
    float *d_z_raw = nullptr, *d_z_in = nullptr, *d_z_eff = nullptr;
    float *d_d_z_eff = nullptr, *d_d_z_in = nullptr;
    float *d_h0_pre = nullptr, *d_h0 = nullptr, *d_d_h0 = nullptr, *d_d_h0_pre = nullptr;
    float *d_d_zp_extra = nullptr;
    int32_t *d_step_to_h = nullptr, *d_step_hor = nullptr;
    int32_t *d_item_step = nullptr, *d_item_tok = nullptr;
    float *d_item_w = nullptr;

    float *d_h_raw = nullptr, *d_hn = nullptr;
    float *d_mid_pre = nullptr, *d_mid_silu = nullptr, *d_d_mid_silu = nullptr, *d_d_mid_pre = nullptr;
    float *d_deltas = nullptr, *d_d_deltas = nullptr;
    float *d_loss = nullptr, *d_sq_norm = nullptr;
};

template <typename T>
static T* dev_alloc_copy(const T* src, size_t n) {
    T* p = nullptr;
    if (n == 0) return nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    if (src != nullptr) {
        CUDA_CHECK(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    }
    return p;
}

static void ensure_scratch(UniSpecCudaTrainerCtx* t, int N_steps, int M_items, int B_h) {
    int d_u = t->d_u;
    int hd = t->byte_head_dim;
    if (N_steps > t->cap_steps) {
        int c = (N_steps < 256) ? 256 : N_steps * 2;
        cudaFree(t->d_z_raw); cudaFree(t->d_z_in); cudaFree(t->d_z_eff);
        cudaFree(t->d_d_z_eff); cudaFree(t->d_d_z_in);
        cudaFree(t->d_h0_pre); cudaFree(t->d_h0); cudaFree(t->d_d_h0); cudaFree(t->d_d_h0_pre);
        cudaFree(t->d_d_zp_extra);
        cudaFree(t->d_step_to_h); cudaFree(t->d_step_hor);
        t->d_z_raw = dev_alloc_copy<float>(nullptr, (size_t)c * d_u);
        t->d_z_in = dev_alloc_copy<float>(nullptr, (size_t)c * d_u);
        t->d_z_eff = dev_alloc_copy<float>(nullptr, (size_t)c * d_u);
        t->d_d_z_eff = dev_alloc_copy<float>(nullptr, (size_t)c * d_u);
        t->d_d_z_in = dev_alloc_copy<float>(nullptr, (size_t)c * d_u);
        t->d_h0_pre = dev_alloc_copy<float>(nullptr, (size_t)c * hd);
        t->d_h0 = dev_alloc_copy<float>(nullptr, (size_t)c * hd);
        t->d_d_h0 = dev_alloc_copy<float>(nullptr, (size_t)c * hd);
        t->d_d_h0_pre = dev_alloc_copy<float>(nullptr, (size_t)c * hd);
        t->d_d_zp_extra = dev_alloc_copy<float>(nullptr, (size_t)c * hd);
        t->d_step_to_h = dev_alloc_copy<int32_t>(nullptr, (size_t)c);
        t->d_step_hor = dev_alloc_copy<int32_t>(nullptr, (size_t)c);
        t->cap_steps = c;
    }
    if (M_items > t->cap_items) {
        int c = (M_items < 512) ? 512 : M_items * 2;
        cudaFree(t->d_item_step); cudaFree(t->d_item_tok); cudaFree(t->d_item_w);
        t->d_item_step = dev_alloc_copy<int32_t>(nullptr, (size_t)c);
        t->d_item_tok = dev_alloc_copy<int32_t>(nullptr, (size_t)c);
        t->d_item_w = dev_alloc_copy<float>(nullptr, (size_t)c);
        t->cap_items = c;
    }
    if (B_h > t->cap_h && t->hidden_dim > 0) {
        int c = (B_h < 64) ? 64 : B_h * 2;
        cudaFree(t->d_h_raw); cudaFree(t->d_hn);
        cudaFree(t->d_mid_pre); cudaFree(t->d_mid_silu);
        cudaFree(t->d_d_mid_silu); cudaFree(t->d_d_mid_pre);
        cudaFree(t->d_deltas); cudaFree(t->d_d_deltas);
        t->d_h_raw = dev_alloc_copy<float>(nullptr, (size_t)c * t->hidden_dim);
        t->d_hn = dev_alloc_copy<float>(nullptr, (size_t)c * t->hidden_dim);
        t->d_mid_pre = dev_alloc_copy<float>(nullptr, (size_t)c * BRIDGE_BOTTLENECK);
        t->d_mid_silu = dev_alloc_copy<float>(nullptr, (size_t)c * BRIDGE_BOTTLENECK);
        t->d_d_mid_silu = dev_alloc_copy<float>(nullptr, (size_t)c * BRIDGE_BOTTLENECK);
        t->d_d_mid_pre = dev_alloc_copy<float>(nullptr, (size_t)c * BRIDGE_BOTTLENECK);
        t->d_deltas = dev_alloc_copy<float>(nullptr, (size_t)c * K_HORIZONS * d_u);
        t->d_d_deltas = dev_alloc_copy<float>(nullptr, (size_t)c * K_HORIZONS * d_u);
        t->cap_h = c;
    }
}

extern "C" {

UniSpecCudaTrainerCtx* unispec_cuda_trainer_create(
    int d_u,
    int byte_head_dim,
    int every_step_z,
    const float* z_to_gru_w,
    const float* sub_byte_emb,
    const float* bg_w_ih,
    const float* bg_b_ih,
    const float* bg_w_hh,
    const float* bg_b_hh,
    const float* b_norm_w,
    const float* b_head_w,
    const float* b_head_b,
    const uint16_t* v_b_ids,
    const uint8_t* v_b_lens,
    int vocab_size,
    int max_trie_depth,
    int hidden_dim,
    const float* init_w_res,
    const float* init_la,
    const float* init_lb,
    const float* init_fc1,
    const float* init_fc2,
    const float* init_ema_mu,
    const float* init_ema_var,
    int64_t init_ema_count,
    float lr,
    float wd
) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return nullptr;

    auto* t = new UniSpecCudaTrainerCtx();
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&t->train_stream, cudaStreamNonBlocking, least_prio));
    CUBLAS_CHECK(cublasCreate(&t->cublas));
    CUBLAS_CHECK(cublasSetStream(t->cublas, t->train_stream));
    CUDA_CHECK(cudaEventCreateWithFlags(&t->ready_event, cudaEventDisableTiming));

    t->d_u = d_u;
    t->byte_head_dim = byte_head_dim;
    t->every_step_z = every_step_z;
    t->hidden_dim = hidden_dim;
    t->vocab_size = vocab_size;
    t->max_trie_depth = max_trie_depth;
    t->lr = lr;
    t->wd = wd;
    t->host_ema_count = init_ema_count;

    int hd = byte_head_dim;
    t->z_to_gru_w = dev_alloc_copy(z_to_gru_w, (size_t)hd * d_u);
    t->sub_byte_emb = dev_alloc_copy(sub_byte_emb, (size_t)(BYTE_VOCAB + 1) * hd);
    t->bg_w_ih = dev_alloc_copy(bg_w_ih, (size_t)3 * hd * hd);
    t->bg_b_ih = dev_alloc_copy(bg_b_ih, (size_t)3 * hd);
    t->bg_w_hh = dev_alloc_copy(bg_w_hh, (size_t)3 * hd * hd);
    t->bg_b_hh = dev_alloc_copy(bg_b_hh, (size_t)3 * hd);
    t->b_norm_w = dev_alloc_copy(b_norm_w, (size_t)hd);
    t->b_head_w = dev_alloc_copy(b_head_w, (size_t)BYTE_VOCAB * hd);
    t->b_head_b = dev_alloc_copy(b_head_b, (size_t)BYTE_VOCAB);
    t->v_b_ids = dev_alloc_copy(v_b_ids, (size_t)vocab_size * max_trie_depth);
    t->v_b_lens = dev_alloc_copy(v_b_lens, (size_t)vocab_size);

    size_t n_wres = (size_t)d_u * d_u;
    t->p_w_res = dev_alloc_copy(init_w_res, n_wres);
    t->g_w_res = dev_alloc_copy<float>(nullptr, n_wres);
    t->m_w_res = dev_alloc_copy<float>(nullptr, n_wres);
    t->v_w_res = dev_alloc_copy<float>(nullptr, n_wres);

    size_t n_la = (size_t)BYTE_LORA_RANK * hd;
    t->p_la = dev_alloc_copy(init_la, n_la);
    t->g_la = dev_alloc_copy<float>(nullptr, n_la);
    t->m_la = dev_alloc_copy<float>(nullptr, n_la);
    t->v_la = dev_alloc_copy<float>(nullptr, n_la);

    size_t n_lb = (size_t)BYTE_VOCAB * BYTE_LORA_RANK;
    t->p_lb = dev_alloc_copy(init_lb, n_lb);
    t->g_lb = dev_alloc_copy<float>(nullptr, n_lb);
    t->m_lb = dev_alloc_copy<float>(nullptr, n_lb);
    t->v_lb = dev_alloc_copy<float>(nullptr, n_lb);

    if (hidden_dim > 0) {
        size_t n1 = (size_t)BRIDGE_BOTTLENECK * hidden_dim;
        size_t n2 = (size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK;
        t->p_fc1 = dev_alloc_copy(init_fc1, n1);
        t->g_fc1 = dev_alloc_copy<float>(nullptr, n1);
        t->m_fc1 = dev_alloc_copy<float>(nullptr, n1);
        t->v_fc1 = dev_alloc_copy<float>(nullptr, n1);
        t->p_fc2 = dev_alloc_copy(init_fc2, n2);
        t->g_fc2 = dev_alloc_copy<float>(nullptr, n2);
        t->m_fc2 = dev_alloc_copy<float>(nullptr, n2);
        t->v_fc2 = dev_alloc_copy<float>(nullptr, n2);
        t->d_ema_mu = dev_alloc_copy(init_ema_mu, (size_t)hidden_dim);
        t->d_ema_var = dev_alloc_copy(init_ema_var, (size_t)hidden_dim);
    }
    t->d_loss = dev_alloc_copy<float>(nullptr, 1);
    t->d_sq_norm = dev_alloc_copy<float>(nullptr, 1);
    return t;
}

float unispec_cuda_trainer_step(
    UniSpecCudaTrainerCtx* t,
    const float* z_raw,
    const int32_t* step_to_h,
    const int32_t* step_hor,
    int N_steps,
    const int32_t* item_step,
    const int32_t* item_tok,
    const float* item_w,
    int M_items,
    const float* h_raw,
    int B_h,
    const float* ema_mu,
    const float* ema_var,
    int64_t ema_count,
    int apply_adamw,
    int sync_for_test
) {
    if (!t || N_steps <= 0 || M_items <= 0) return 0.0f;
    cudaStream_t s = t->train_stream;
    int d_u = t->d_u;
    int hd = t->byte_head_dim;
    ensure_scratch(t, N_steps, M_items, B_h);
    t->host_ema_count = ema_count;

    CUDA_CHECK(cudaMemcpyAsync(t->d_z_raw, z_raw, (size_t)N_steps * d_u * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(t->d_step_to_h, step_to_h, (size_t)N_steps * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(t->d_step_hor, step_hor, (size_t)N_steps * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(t->d_item_step, item_step, (size_t)M_items * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(t->d_item_tok, item_tok, (size_t)M_items * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(t->d_item_w, item_w, (size_t)M_items * sizeof(float), cudaMemcpyHostToDevice, s));

    bool use_bridge = (t->hidden_dim > 0 && B_h > 0 && h_raw != nullptr && ema_count >= BRIDGE_EMA_WARMUP);
    if (t->hidden_dim > 0 && ema_mu && ema_var) {
        CUDA_CHECK(cudaMemcpyAsync(t->d_ema_mu, ema_mu, (size_t)t->hidden_dim * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(t->d_ema_var, ema_var, (size_t)t->hidden_dim * sizeof(float), cudaMemcpyHostToDevice, s));
    }
    if (use_bridge) {
        CUDA_CHECK(cudaMemcpyAsync(t->d_h_raw, h_raw, (size_t)B_h * t->hidden_dim * sizeof(float), cudaMemcpyHostToDevice, s));
    }

    CUDA_CHECK(cudaMemsetAsync(t->g_w_res, 0, (size_t)d_u * d_u * sizeof(float), s));
    CUDA_CHECK(cudaMemsetAsync(t->g_la, 0, (size_t)BYTE_LORA_RANK * hd * sizeof(float), s));
    CUDA_CHECK(cudaMemsetAsync(t->g_lb, 0, (size_t)BYTE_VOCAB * BYTE_LORA_RANK * sizeof(float), s));
    if (t->hidden_dim > 0) {
        CUDA_CHECK(cudaMemsetAsync(t->g_fc1, 0, (size_t)BRIDGE_BOTTLENECK * t->hidden_dim * sizeof(float), s));
        CUDA_CHECK(cudaMemsetAsync(t->g_fc2, 0, (size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK * sizeof(float), s));
    }
    CUDA_CHECK(cudaMemsetAsync(t->d_d_h0, 0, (size_t)N_steps * hd * sizeof(float), s));
    if (t->every_step_z) {
        CUDA_CHECK(cudaMemsetAsync(t->d_d_zp_extra, 0, (size_t)N_steps * hd * sizeof(float), s));
    }
    CUDA_CHECK(cudaMemsetAsync(t->d_loss, 0, sizeof(float), s));

    const float one = 1.0f, zero = 0.0f;

    // 1. Bridge forward
    if (use_bridge) {
        k_train_bridge_norm<<<B_h, 256, 0, s>>>(t->d_h_raw, t->d_ema_mu, t->d_ema_var, t->d_hn, B_h, t->hidden_dim);
        CUBLAS_CHECK(cublasSgemm(
            t->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            BRIDGE_BOTTLENECK, B_h, t->hidden_dim,
            &one, t->p_fc1, t->hidden_dim, t->d_hn, t->hidden_dim, &zero, t->d_mid_pre, BRIDGE_BOTTLENECK
        ));
        int n_mid = B_h * BRIDGE_BOTTLENECK;
        k_train_silu_fwd<<<(n_mid + 255) / 256, 256, 0, s>>>(t->d_mid_pre, t->d_mid_silu, n_mid);
        CUBLAS_CHECK(cublasSgemm(
            t->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            K_HORIZONS * d_u, B_h, BRIDGE_BOTTLENECK,
            &one, t->p_fc2, BRIDGE_BOTTLENECK, t->d_mid_silu, BRIDGE_BOTTLENECK, &zero, t->d_deltas, K_HORIZONS * d_u
        ));
    }

    // 2. z_in = z_raw + bridge_deltas; z_eff = z_in + z_in @ w_res
    int n_z = N_steps * d_u;
    k_train_add_bridge<<<(n_z + 255) / 256, 256, 0, s>>>(
        t->d_z_raw, use_bridge ? t->d_deltas : nullptr, t->d_step_to_h, t->d_step_hor, t->d_z_in, N_steps, d_u
    );
    CUBLAS_CHECK(cublasSgemm(
        t->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        d_u, N_steps, d_u,
        &one, t->p_w_res, d_u, t->d_z_in, d_u, &zero, t->d_z_eff, d_u
    ));
    k_train_add_inplace<<<(n_z + 255) / 256, 256, 0, s>>>(t->d_z_eff, t->d_z_in, n_z);

    // 3. h0_pre (= z_proj) = z_eff @ z_to_gru_w^T; h0 = tanh(h0_pre)
    CUBLAS_CHECK(cublasSgemm(
        t->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        hd, N_steps, d_u,
        &one, t->z_to_gru_w, d_u, t->d_z_eff, d_u, &zero, t->d_h0_pre, hd
    ));
    int n_h0 = N_steps * hd;
    k_train_tanh_fwd<<<(n_h0 + 255) / 256, 256, 0, s>>>(t->d_h0_pre, t->d_h0, n_h0);

    // 4. Parallel 1-CTA-per-item Byte-GRU + RMSNorm + Head/LoRA Forward & BPTT Backward
    k_byte_nll_fwd_bwd<<<M_items, hd, 0, s>>>(
        t->d_h0, t->d_h0_pre, hd, t->every_step_z,
        t->d_item_step, t->d_item_tok, t->d_item_w,
        t->v_b_ids, t->v_b_lens, t->max_trie_depth, t->vocab_size,
        t->sub_byte_emb, t->bg_w_ih, t->bg_b_ih, t->bg_w_hh, t->bg_b_hh,
        t->b_norm_w, t->b_head_w, t->b_head_b,
        t->p_la, t->p_lb, t->g_la, t->g_lb,
        t->d_d_h0, t->every_step_z ? t->d_d_zp_extra : nullptr,
        t->d_loss, M_items
    );
    CUDA_CHECK(cudaGetLastError());

    // 5. Backprop tanh + optional every_step_z + z_to_gru_w
    k_train_tanh_bwd_add<<<(n_h0 + 255) / 256, 256, 0, s>>>(
        t->d_h0, t->d_d_h0, t->every_step_z ? t->d_d_zp_extra : nullptr, t->d_d_h0_pre, n_h0
    );
    CUBLAS_CHECK(cublasSgemm(
        t->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        d_u, N_steps, hd,
        &one, t->z_to_gru_w, d_u, t->d_d_h0_pre, hd, &zero, t->d_d_z_eff, d_u
    ));

    // 6. Backprop z_eff = z_in @ (I + w_res)
    CUBLAS_CHECK(cublasSgemm(
        t->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        d_u, d_u, N_steps,
        &one, t->d_d_z_eff, d_u, t->d_z_in, d_u, &zero, t->g_w_res, d_u
    ));
    CUBLAS_CHECK(cublasSgemm(
        t->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        d_u, N_steps, d_u,
        &one, t->p_w_res, d_u, t->d_d_z_eff, d_u, &zero, t->d_d_z_in, d_u
    ));
    k_train_add_inplace<<<(n_z + 255) / 256, 256, 0, s>>>(t->d_d_z_in, t->d_d_z_eff, n_z);

    // 7. Backprop Bridge fc2 & fc1
    if (use_bridge) {
        CUDA_CHECK(cudaMemsetAsync(t->d_d_deltas, 0, (size_t)B_h * K_HORIZONS * d_u * sizeof(float), s));
        k_train_scatter_d_deltas<<<(n_z + 255) / 256, 256, 0, s>>>(
            t->d_d_z_in, t->d_step_to_h, t->d_step_hor, t->d_d_deltas, N_steps, d_u
        );
        CUBLAS_CHECK(cublasSgemm(
            t->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            BRIDGE_BOTTLENECK, K_HORIZONS * d_u, B_h,
            &one, t->d_mid_silu, BRIDGE_BOTTLENECK, t->d_d_deltas, K_HORIZONS * d_u, &zero, t->g_fc2, BRIDGE_BOTTLENECK
        ));
        CUBLAS_CHECK(cublasSgemm(
            t->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            BRIDGE_BOTTLENECK, B_h, K_HORIZONS * d_u,
            &one, t->p_fc2, BRIDGE_BOTTLENECK, t->d_d_deltas, K_HORIZONS * d_u, &zero, t->d_d_mid_silu, BRIDGE_BOTTLENECK
        ));
        int n_mid = B_h * BRIDGE_BOTTLENECK;
        k_train_silu_bwd<<<(n_mid + 255) / 256, 256, 0, s>>>(t->d_mid_pre, t->d_d_mid_silu, t->d_d_mid_pre, n_mid);
        CUBLAS_CHECK(cublasSgemm(
            t->cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            t->hidden_dim, BRIDGE_BOTTLENECK, B_h,
            &one, t->d_hn, t->hidden_dim, t->d_d_mid_pre, BRIDGE_BOTTLENECK, &zero, t->g_fc1, t->hidden_dim
        ));
    }

    // 8. Global L2 norm clip (1.0) + fused AdamW update
    if (apply_adamw) {
        t->adam_step += 1;
        float bc1 = 1.0f - powf(0.9f, (float)t->adam_step);
        float bc2 = 1.0f - powf(0.999f, (float)t->adam_step);
        CUDA_CHECK(cudaMemsetAsync(t->d_sq_norm, 0, sizeof(float), s));
        auto add_norm = [&](const float* g, int n) {
            if (n > 0) k_sum_sq_norm<<<(n + 255) / 256, 256, 0, s>>>(g, t->d_sq_norm, n);
        };
        add_norm(t->g_w_res, d_u * d_u);
        add_norm(t->g_la, BYTE_LORA_RANK * hd);
        add_norm(t->g_lb, BYTE_VOCAB * BYTE_LORA_RANK);
        if (t->hidden_dim > 0) {
            add_norm(t->g_fc1, BRIDGE_BOTTLENECK * t->hidden_dim);
            add_norm(t->g_fc2, K_HORIZONS * d_u * BRIDGE_BOTTLENECK);
        }
        auto upd = [&](float* p, const float* g, float* m, float* v, int n) {
            if (n > 0) {
                k_adamw_update<<<(n + 255) / 256, 256, 0, s>>>(
                    p, g, m, v, t->d_sq_norm, 1.0f, t->lr, t->wd, bc1, bc2, n
                );
            }
        };
        upd(t->p_w_res, t->g_w_res, t->m_w_res, t->v_w_res, d_u * d_u);
        upd(t->p_la, t->g_la, t->m_la, t->v_la, BYTE_LORA_RANK * hd);
        upd(t->p_lb, t->g_lb, t->m_lb, t->v_lb, BYTE_VOCAB * BYTE_LORA_RANK);
        if (t->hidden_dim > 0) {
            upd(t->p_fc1, t->g_fc1, t->m_fc1, t->v_fc1, BRIDGE_BOTTLENECK * t->hidden_dim);
            upd(t->p_fc2, t->g_fc2, t->m_fc2, t->v_fc2, K_HORIZONS * d_u * BRIDGE_BOTTLENECK);
        }
        CUDA_CHECK(cudaEventRecord(t->ready_event, s));
        t->swap_pending = true;
    }

    if (sync_for_test) {
        float h_loss = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&h_loss, t->d_loss, sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        return h_loss;
    }
    return 0.0f;
}

int unispec_cuda_trainer_maybe_swap_d2d(UniSpecCudaTrainerCtx* t, UniSpecCudaCtx* infer_ctx) {
    if (!t || !infer_ctx || !t->swap_pending) return 0;
    if (cudaEventQuery(t->ready_event) != cudaSuccess) return 0;
    t->swap_pending = false;

    __half *w_res_T = nullptr, *la = nullptr, *lb = nullptr, *fc1 = nullptr, *fc2 = nullptr;
    float *ema_mu = nullptr, *ema_var = nullptr;
    int64_t *ema_cnt = nullptr;
    cudaStream_t is = nullptr;
    unispec_cuda_get_live_adapter_ptrs(
        infer_ctx, &w_res_T, &la, &lb, &fc1, &fc2, &ema_mu, &ema_var, &ema_cnt, &is
    );
    if (!is) return 0;

    int d_u = t->d_u;
    int hd = t->byte_head_dim;
    k_cast_transpose_f32_to_f16<<<(d_u * d_u + 255) / 256, 256, 0, is>>>(t->p_w_res, w_res_T, d_u, d_u);
    k_cast_f32_to_f16<<<(BYTE_LORA_RANK * hd + 255) / 256, 256, 0, is>>>(t->p_la, la, BYTE_LORA_RANK * hd);
    k_cast_f32_to_f16<<<(BYTE_VOCAB * BYTE_LORA_RANK + 255) / 256, 256, 0, is>>>(t->p_lb, lb, BYTE_VOCAB * BYTE_LORA_RANK);
    if (t->hidden_dim > 0 && fc1 && fc2 && ema_mu && ema_var) {
        int n1 = BRIDGE_BOTTLENECK * t->hidden_dim;
        int n2 = K_HORIZONS * d_u * BRIDGE_BOTTLENECK;
        k_cast_f32_to_f16<<<(n1 + 255) / 256, 256, 0, is>>>(t->p_fc1, fc1, n1);
        k_cast_f32_to_f16<<<(n2 + 255) / 256, 256, 0, is>>>(t->p_fc2, fc2, n2);
        CUDA_CHECK(cudaMemcpyAsync(ema_mu, t->d_ema_mu, (size_t)t->hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice, is));
        CUDA_CHECK(cudaMemcpyAsync(ema_var, t->d_ema_var, (size_t)t->hidden_dim * sizeof(float), cudaMemcpyDeviceToDevice, is));
    }
    CUDA_CHECK(cudaMemcpyAsync(ema_cnt, &t->host_ema_count, sizeof(int64_t), cudaMemcpyHostToDevice, is));
    return 1;
}

void unispec_cuda_trainer_download(
    UniSpecCudaTrainerCtx* t,
    float* out_w_res,
    float* out_la,
    float* out_lb,
    float* out_fc1,
    float* out_fc2,
    float* out_g_w_res,
    float* out_g_la,
    float* out_g_lb,
    float* out_g_fc1,
    float* out_g_fc2
) {
    if (!t) return;
    int d_u = t->d_u;
    int hd = t->byte_head_dim;
    CUDA_CHECK(cudaStreamSynchronize(t->train_stream));
    if (out_w_res) CUDA_CHECK(cudaMemcpy(out_w_res, t->p_w_res, (size_t)d_u * d_u * sizeof(float), cudaMemcpyDeviceToHost));
    if (out_la) CUDA_CHECK(cudaMemcpy(out_la, t->p_la, (size_t)BYTE_LORA_RANK * hd * sizeof(float), cudaMemcpyDeviceToHost));
    if (out_lb) CUDA_CHECK(cudaMemcpy(out_lb, t->p_lb, (size_t)BYTE_VOCAB * BYTE_LORA_RANK * sizeof(float), cudaMemcpyDeviceToHost));
    if (t->hidden_dim > 0) {
        if (out_fc1) CUDA_CHECK(cudaMemcpy(out_fc1, t->p_fc1, (size_t)BRIDGE_BOTTLENECK * t->hidden_dim * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_fc2) CUDA_CHECK(cudaMemcpy(out_fc2, t->p_fc2, (size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (out_g_w_res) CUDA_CHECK(cudaMemcpy(out_g_w_res, t->g_w_res, (size_t)d_u * d_u * sizeof(float), cudaMemcpyDeviceToHost));
    if (out_g_la) CUDA_CHECK(cudaMemcpy(out_g_la, t->g_la, (size_t)BYTE_LORA_RANK * hd * sizeof(float), cudaMemcpyDeviceToHost));
    if (out_g_lb) CUDA_CHECK(cudaMemcpy(out_g_lb, t->g_lb, (size_t)BYTE_VOCAB * BYTE_LORA_RANK * sizeof(float), cudaMemcpyDeviceToHost));
    if (t->hidden_dim > 0) {
        if (out_g_fc1) CUDA_CHECK(cudaMemcpy(out_g_fc1, t->g_fc1, (size_t)BRIDGE_BOTTLENECK * t->hidden_dim * sizeof(float), cudaMemcpyDeviceToHost));
        if (out_g_fc2) CUDA_CHECK(cudaMemcpy(out_g_fc2, t->g_fc2, (size_t)K_HORIZONS * d_u * BRIDGE_BOTTLENECK * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

void unispec_cuda_trainer_destroy(UniSpecCudaTrainerCtx* t) {
    if (!t) return;
    CUDA_CHECK(cudaStreamSynchronize(t->train_stream));
    cudaFree(t->z_to_gru_w); cudaFree(t->sub_byte_emb);
    cudaFree(t->bg_w_ih); cudaFree(t->bg_b_ih); cudaFree(t->bg_w_hh); cudaFree(t->bg_b_hh);
    cudaFree(t->b_norm_w); cudaFree(t->b_head_w); cudaFree(t->b_head_b);
    cudaFree(t->v_b_ids); cudaFree(t->v_b_lens);
    cudaFree(t->p_w_res); cudaFree(t->g_w_res); cudaFree(t->m_w_res); cudaFree(t->v_w_res);
    cudaFree(t->p_la); cudaFree(t->g_la); cudaFree(t->m_la); cudaFree(t->v_la);
    cudaFree(t->p_lb); cudaFree(t->g_lb); cudaFree(t->m_lb); cudaFree(t->v_lb);
    if (t->hidden_dim > 0) {
        cudaFree(t->p_fc1); cudaFree(t->g_fc1); cudaFree(t->m_fc1); cudaFree(t->v_fc1);
        cudaFree(t->p_fc2); cudaFree(t->g_fc2); cudaFree(t->m_fc2); cudaFree(t->v_fc2);
        cudaFree(t->d_ema_mu); cudaFree(t->d_ema_var);
    }
    cudaFree(t->d_z_raw); cudaFree(t->d_z_in); cudaFree(t->d_z_eff);
    cudaFree(t->d_d_z_eff); cudaFree(t->d_d_z_in);
    cudaFree(t->d_h0_pre); cudaFree(t->d_h0); cudaFree(t->d_d_h0); cudaFree(t->d_d_h0_pre);
    cudaFree(t->d_d_zp_extra);
    cudaFree(t->d_step_to_h); cudaFree(t->d_step_hor);
    cudaFree(t->d_item_step); cudaFree(t->d_item_tok); cudaFree(t->d_item_w);
    cudaFree(t->d_h_raw); cudaFree(t->d_hn);
    cudaFree(t->d_mid_pre); cudaFree(t->d_mid_silu); cudaFree(t->d_d_mid_silu); cudaFree(t->d_d_mid_pre);
    cudaFree(t->d_deltas); cudaFree(t->d_d_deltas);
    cudaFree(t->d_loss); cudaFree(t->d_sq_norm);
    if (t->ready_event) cudaEventDestroy(t->ready_event);
    if (t->cublas) cublasDestroy(t->cublas);
    if (t->train_stream) cudaStreamDestroy(t->train_stream);
    delete t;
}

} // extern "C"
