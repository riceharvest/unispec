// Metal Shading Language (MSL) W8A32 SLC-resident compute kernels for Apple Silicon (M1-M5).
// Exact mathematical mirror of `vulkan/*.comp` and `cuda/unispec_cuda.cu` with dynamic ModelDims.

#include <metal_stdlib>
using namespace metal;

struct PCGemvW8 {
    uint out_dim, in_dim, w_off, s_off, x_off, b_off, out_off, flags;
};
struct PCGemvF32 {
    uint out_dim, in_dim, w_off, x_off, b_off, out_off, flags;
};
struct PCRms {
    uint n, x_off, w_off, out_off, mode, flags;
};
struct PCElem {
    uint mode, n, off_a, off_b, off_c, off_d, p0, p1;
};
struct PCTrie {
    uint mode, step_idx, hash_mask, max_probe;
    int primary_eos_id;
};

kernel void k_gemv_w8(
    device const char4* w_q4 [[buffer(0)]],
    device const float* w_scale [[buffer(1)]],
    device const float* x_in [[buffer(2)]],
    device const float* bias_in [[buffer(3)]],
    device float* out_buf [[buffer(4)]],
    constant PCGemvW8& pc [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= pc.out_dim) return;

    uint n4 = pc.in_dim >> 2;
    uint row_w = pc.w_off + row * n4;
    float sum = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        char4 q = w_q4[row_w + i];
        uint xi = pc.x_off + (i << 2);
        sum = fma((float)q.x, x_in[xi + 0], sum);
        sum = fma((float)q.y, x_in[xi + 1], sum);
        sum = fma((float)q.z, x_in[xi + 2], sum);
        sum = fma((float)q.w, x_in[xi + 3], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        float v = sum * w_scale[pc.s_off + row];
        if ((pc.flags & 1u) != 0u) v += bias_in[pc.b_off + row];
        if ((pc.flags & 2u) != 0u) v += out_buf[pc.out_off + row];
        out_buf[pc.out_off + row] = v;
    }
}

kernel void k_gemv_f32(
    device const float* w_in [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    device const float* bias_in [[buffer(2)]],
    device float* out_buf [[buffer(3)]],
    device const int* state_i [[buffer(4)]],
    constant PCGemvF32& pc [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    if ((pc.flags & 32u) != 0u && state_i[3] != 0) return;
    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= pc.out_dim) return;

    uint row_w = pc.w_off + row * pc.in_dim;
    float sum = 0.0f;
    for (uint i = lane; i < pc.in_dim; i += 32u) {
        sum = fma(w_in[row_w + i], x_in[pc.x_off + i], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        float v = sum;
        if ((pc.flags & 1u) != 0u) v += bias_in[pc.b_off + row];
        if ((pc.flags & 2u) != 0u) v += out_buf[pc.out_off + row];
        if ((pc.flags & 16u) != 0u) v += x_in[pc.x_off + row];
        if ((pc.flags & 4u) != 0u) v = v / (1.0f + exp(-v));
        if ((pc.flags & 8u) != 0u) v = tanh(v);
        out_buf[pc.out_off + row] = v;
    }
}

kernel void k_rmsnorm(
    device const float* x_in [[buffer(0)]],
    device const float* w_in [[buffer(1)]],
    device const float* ema_mu [[buffer(2)]],
    device const float* ema_var [[buffer(3)]],
    device float* out_buf [[buffer(4)]],
    constant PCRms& pc [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sub[8];
    float ss = 0.0f;
    if (pc.mode == 0u) {
        for (uint i = tid; i < pc.n; i += 256u) {
            float v = x_in[pc.x_off + i];
            ss = fma(v, v, ss);
        }
    } else {
        for (uint i = tid; i < pc.n; i += 256u) {
            float v = x_in[pc.x_off + i];
            if (!isfinite(v)) v = 0.0f;
            v = clamp(v, -1e4f, 1e4f);
            float std_v = sqrt(max(ema_var[i], 1e-6f)) + 1e-4f;
            float hs = (v - ema_mu[i]) / std_v;
            ss = fma(hs, hs, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) s_sub[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) tot += s_sub[j];
        s_sub[0] = rsqrt(tot / (float)pc.n + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sub[0];
    if (pc.mode == 0u) {
        for (uint i = tid; i < pc.n; i += 256u) {
            float v = x_in[pc.x_off + i] * inv;
            if ((pc.flags & 1u) != 0u) v *= w_in[pc.w_off + i];
            out_buf[pc.out_off + i] = v;
        }
    } else {
        for (uint i = tid; i < pc.n; i += 256u) {
            float v = x_in[pc.x_off + i];
            if (!isfinite(v)) v = 0.0f;
            v = clamp(v, -1e4f, 1e4f);
            float std_v = sqrt(max(ema_var[i], 1e-6f)) + 1e-4f;
            float hs = (v - ema_mu[i]) / std_v;
            out_buf[pc.out_off + i] = hs * inv;
        }
    }
}

kernel void k_elem_ops(
    device float* buf_a [[buffer(0)]],
    device float* buf_b [[buffer(1)]],
    device float* buf_c [[buffer(2)]],
    device float* buf_d [[buffer(3)]],
    device const char* e_q8 [[buffer(4)]],
    device const float* e_scale [[buffer(5)]],
    device int* int_buf [[buffer(6)]],
    constant PCElem& pc [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= pc.n) return;
    if (pc.mode == 0u) {
        uint d = pc.n;
        float r = 1.0f / (1.0f + exp(-(buf_a[pc.off_a + i] + buf_b[pc.off_b + i])));
        float z = 1.0f / (1.0f + exp(-(buf_a[pc.off_a + d + i] + buf_b[pc.off_b + d + i])));
        float nn = tanh(buf_a[pc.off_a + 2u * d + i] + r * buf_b[pc.off_b + 2u * d + i]);
        float h_old = buf_c[pc.off_c + i];
        float h_new = nn + z * (h_old - nn);
        buf_c[pc.off_c + i] = h_new;
        if (pc.p0 != 0u) buf_d[pc.off_d + i] += h_new;
    } else if (pc.mode == 1u) {
        float g = buf_a[pc.off_a + i];
        float u = buf_a[pc.off_a + pc.n + i];
        buf_b[pc.off_b + i] = (g / (1.0f + exp(-g))) * u;
    } else if (pc.mode == 2u) {
        int tid = clamp(int_buf[pc.p0], 0, (int)pc.p1 - 1);
        buf_a[pc.off_a + i] = (float)e_q8[(ulong)tid * pc.n + i] * e_scale[tid];
    } else if (pc.mode == 3u) {
        float v = buf_a[pc.off_a + i];
        if (int_buf[0] != 0 && int_buf[1] != 0) {
            v += buf_b[pc.off_b + pc.p0 * pc.n + i] * 0.0625f;
        }
        buf_c[pc.off_c + i] = v;
    } else if (pc.mode == 4u) {
        int b = clamp(int_buf[pc.p0], 0, 258);
        float v = buf_a[pc.off_a + (uint)b * pc.n + i];
        if (pc.p1 != 0u) v += buf_b[pc.off_b + i];
        buf_c[pc.off_c + i] = v;
    } else if (pc.mode == 5u) {
        buf_b[pc.off_b + i] = buf_a[pc.off_a + i];
    }
}

kernel void k_trie_walk(
    device const float* logits [[buffer(0)]],
    device const int* trie_tok [[buffer(1)]],
    device const ulong* trie_child_bits [[buffer(2)]],
    device const long* edge_keys [[buffer(3)]],
    device const int* edge_vals [[buffer(4)]],
    device int* state_i [[buffer(5)]],
    device float* state_f [[buffer(6)]],
    constant PCTrie& pc [[buffer(7)]]
) {
    if (pc.mode == 0u) {
        state_i[0] = 0; state_i[1] = 258; state_i[2] = -1;
        state_i[3] = 0; state_i[4] = 0; state_i[5] = 0;
        state_f[0] = 0.0f;
        return;
    }
    if (pc.mode == 2u) {
        int t = state_i[4];
        float lp = state_f[0];
        if (state_i[3] == 0) {
            int nt = trie_tok[state_i[0]];
            t = (nt >= 0) ? nt : ((state_i[2] >= 0) ? state_i[2] : 0);
        }
        int steps = max(state_i[5], 1);
        float norm_lp = lp / pow((float)steps, 0.7f);
        int t1_len = state_i[6];
        if ((int)pc.step_idx < t1_len && state_i[7 + pc.step_idx] >= 0) {
            t = state_i[7 + pc.step_idx];
            norm_lp = 0.0f;
        }
        state_i[4] = t;
        state_i[12 + pc.step_idx] = t;
        state_f[1 + pc.step_idx] = norm_lp;
        return;
    }

    if (state_i[3] != 0) return;
    int node = state_i[0];
    state_i[5] += 1;

    float best_val = -1e30f;
    int best_idx = 256;
    ulong base = (ulong)node * 4ul;
    for (uint w = 0u; w < 4u; ++w) {
        ulong bits = trie_child_bits[base + w];
        while (bits != 0ul) {
            int tz = (int)ctz(bits);
            int b = (int)(w << 6) + tz;
            float v = logits[b];
            if (v > best_val) { best_val = v; best_idx = b; }
            bits &= (bits - 1ul);
        }
    }
    int node_tok = trie_tok[node];
    if (node_tok >= 0 && logits[256] > best_val) { best_val = logits[256]; best_idx = 256; }
    if (node == 0 && pc.primary_eos_id >= 0 && logits[257] > best_val) { best_val = logits[257]; best_idx = 257; }

    float sum_exp = 0.0f;
    for (uint w = 0u; w < 4u; ++w) {
        ulong bits = trie_child_bits[base + w];
        while (bits != 0ul) {
            int tz = (int)ctz(bits);
            int b = (int)(w << 6) + tz;
            sum_exp += exp(logits[b] - best_val);
            bits &= (bits - 1ul);
        }
    }
    if (node_tok >= 0) sum_exp += exp(logits[256] - best_val);
    if (node == 0 && pc.primary_eos_id >= 0) sum_exp += exp(logits[257] - best_val);
    state_f[0] -= log(max(sum_exp, 1.0f));

    if (best_idx == 257 && node == 0 && pc.primary_eos_id >= 0) {
        state_i[4] = pc.primary_eos_id; state_i[3] = 1; return;
    }
    if (best_idx == 256) {
        state_i[4] = (node_tok >= 0) ? node_tok : ((state_i[2] >= 0) ? state_i[2] : 0);
        state_i[3] = 1; return;
    }

    long key = ((long)node << 8) | (long)best_idx;
    uint slot = (uint)(((ulong)key * 2654435761ul) >> 4) & pc.hash_mask;
    int nxt = -1;
    for (uint p = 0u; p < pc.max_probe; ++p) {
        long ek = edge_keys[slot];
        if (ek == key) { nxt = edge_vals[slot]; break; }
        if (ek == -1l) break;
        slot = (slot + 1u) & pc.hash_mask;
    }
    if (nxt >= 0) {
        state_i[0] = nxt;
        int nt = trie_tok[nxt];
        if (nt >= 0) state_i[2] = nt;
        state_i[1] = best_idx;
    } else {
        state_i[4] = (node_tok >= 0) ? node_tok : ((state_i[2] >= 0) ? state_i[2] : 0);
        state_i[3] = 1;
    }
}
