// Native Intel Level-Zero (Xe2 / Arc / Battlemage) kernels for Core1DS2-50M (`--features levelzero`).
// Compiled via `ocloc compile -spv_only` to portable SPIR-V and loaded with `zeModuleCreate`.

#pragma OPENCL EXTENSION cl_khr_subgroups : enable

inline float d_sigmoid(float x) { return 1.0f / (1.0f + native_exp(-x)); }
inline float d_silu(float x) { return x / (1.0f + native_exp(-x)); }

inline float dot4_i8(int pk, float4 xv) {
    float q0 = (float)((char)(pk & 0xFF));
    float q1 = (float)((char)((pk >> 8) & 0xFF));
    float q2 = (float)((char)((pk >> 16) & 0xFF));
    float q3 = (float)((char)((pk >> 24) & 0xFF));
    return fma(q0, xv.x, fma(q1, xv.y, fma(q2, xv.z, q3 * xv.w)));
}

// 1. Vectorized W8A32 GEMV: 16 int8 weights (int4) + 4x float4 activations per iteration.
// 1 subgroup (16 lanes on Xe2) per output row; 8 rows per 128-thread workgroup.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_w8(
    __global const int4* w_q16,
    __global const float* w_scale,
    __global const float4* x_v4,
    __global const float* bias_in,
    __global float* out_buf,
    uint out_dim,
    uint in_dim,
    uint w_off,    // in int32 elements (multiple of 4)
    uint s_off,
    uint x_off,    // in float elements (multiple of 4)
    uint b_off,
    uint out_off,
    uint flags     // bit 0: has_bias, bit 1: add_residual
) {
    uint sub_per_wg = get_local_size(0) / get_sub_group_size();
    uint row = get_group_id(0) * sub_per_wg + get_sub_group_id();
    if (row >= out_dim) return;

    uint n16 = in_dim >> 4;
    uint row_w16 = (w_off >> 2) + row * n16;
    uint x_base4 = x_off >> 2;
    float sum = 0.0f;
    for (uint i = get_sub_group_local_id(); i < n16; i += get_sub_group_size()) {
        int4 pk4 = w_q16[row_w16 + i];
        uint xi = x_base4 + (i << 2);
        sum += dot4_i8(pk4.x, x_v4[xi + 0u]);
        sum += dot4_i8(pk4.y, x_v4[xi + 1u]);
        sum += dot4_i8(pk4.z, x_v4[xi + 2u]);
        sum += dot4_i8(pk4.w, x_v4[xi + 3u]);
    }
    sum = sub_group_reduce_add(sum);
    if (get_sub_group_local_id() == 0u) {
        float v = sum * w_scale[s_off + row];
        if ((flags & 1u) != 0u) v += bias_in[b_off + row];
        if ((flags & 2u) != 0u) v += out_buf[out_off + row];
        out_buf[out_off + row] = v;
    }
}

// 2. Vectorized FP32 GEMV for ByteHead & OnlineAdapter matrices.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f32(
    __global const float4* w_v4,
    __global const float4* x_v4,
    __global const float* bias_in,
    __global float* out_buf,
    __global const int* state_i,
    uint out_dim,
    uint in_dim,
    uint w_off,
    uint x_off,
    uint b_off,
    uint out_off,
    uint flags // bit 0: has_bias, bit 1: add_residual, bit 2: silu, bit 3: tanh, bit 4: add_x_eye, bit 5: skip_if_done
) {
    if ((flags & 32u) != 0u && state_i[3] != 0) return;
    uint sub_per_wg = get_local_size(0) / get_sub_group_size();
    uint row = get_group_id(0) * sub_per_wg + get_sub_group_id();
    if (row >= out_dim) return;

    uint n4 = in_dim >> 2;
    uint row_w4 = (w_off >> 2) + row * n4;
    uint x_base4 = x_off >> 2;
    float sum = 0.0f;
    for (uint i = get_sub_group_local_id(); i < n4; i += get_sub_group_size()) {
        float4 wv = w_v4[row_w4 + i];
        float4 xv = x_v4[x_base4 + i];
        sum = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, sum))));
    }
    sum = sub_group_reduce_add(sum);
    if (get_sub_group_local_id() == 0u) {
        float v = sum;
        if ((flags & 1u) != 0u) v += bias_in[b_off + row];
        if ((flags & 2u) != 0u) v += out_buf[out_off + row];
        if ((flags & 16u) != 0u) {
            uint xi = x_off + row;
            float4 xv = x_v4[xi >> 2];
            uint lane = xi & 3u;
            v += (lane == 0u) ? xv.x : ((lane == 1u) ? xv.y : ((lane == 2u) ? xv.z : xv.w));
        }
        if ((flags & 4u) != 0u) v = d_silu(v);
        if ((flags & 8u) != 0u) v = tanh(v);
        out_buf[out_off + row] = v;
    }
}

// 3. Single-WG RMSNorm (mode 0) & Bridge EMA-norm + RMSNorm (mode 1).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void rmsnorm(
    __global const float* x_in,
    __global const float* w_in,
    __global const float* ema_mu,
    __global const float* ema_var,
    __global float* out_buf,
    uint n,
    uint x_off,
    uint w_off,
    uint out_off,
    uint mode,
    uint flags
) {
    __local float s_sub[16];
    uint tid = get_local_id(0);
    float ss = 0.0f;
    if (mode == 0u) {
        for (uint i = tid; i < n; i += 256u) {
            float v = x_in[x_off + i];
            ss = fma(v, v, ss);
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            float v = x_in[x_off + i];
            if (isnan(v) || isinf(v)) v = 0.0f;
            v = clamp(v, -1e4f, 1e4f);
            float std_v = sqrt(fmax(ema_var[i], 1e-6f)) + 1e-4f;
            float hs = (v - ema_mu[i]) / std_v;
            ss = fma(hs, hs, ss);
        }
    }
    ss = sub_group_reduce_add(ss);
    if (get_sub_group_local_id() == 0u) {
        s_sub[get_sub_group_id()] = ss;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 16u; ++j) tot += s_sub[j];
        s_sub[0] = rsqrt(tot / (float)n + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv = s_sub[0];
    if (mode == 0u) {
        for (uint i = tid; i < n; i += 256u) {
            float v = x_in[x_off + i] * inv;
            if ((flags & 1u) != 0u) v *= w_in[w_off + i];
            out_buf[out_off + i] = v;
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            float v = x_in[x_off + i];
            if (isnan(v) || isinf(v)) v = 0.0f;
            v = clamp(v, -1e4f, 1e4f);
            float std_v = sqrt(fmax(ema_var[i], 1e-6f)) + 1e-4f;
            float hs = (v - ema_mu[i]) / std_v;
            out_buf[out_off + i] = hs * inv;
        }
    }
}

// 4. Fused elementwise ops (GRU gates, SwiGLU, int8 embed, bridge delta, sub-byte gather, copy).
__kernel void elem_ops(
    __global float* buf_a,
    __global float* buf_b,
    __global float* buf_c,
    __global float* buf_d,
    __global const int* e_q8,
    __global const float* e_scale,
    __global const int* int_buf,
    uint mode,
    uint n,
    uint off_a,
    uint off_b,
    uint off_c,
    uint off_d,
    uint p0,
    uint p1
) {
    uint i = get_global_id(0);
    if (i >= n) return;

    if (mode == 0u) {
        // GRU gates: buf_a=gi, buf_b=gh, buf_c=h, buf_d=x (add residual if p0!=0)
        float r = d_sigmoid(buf_a[off_a + i] + buf_b[off_b + i]);
        float z = d_sigmoid(buf_a[off_a + n + i] + buf_b[off_b + n + i]);
        float nn = tanh(buf_a[off_a + 2u * n + i] + r * buf_b[off_b + 2u * n + i]);
        float h_old = buf_c[off_c + i];
        float h_new = nn + z * (h_old - nn);
        buf_c[off_c + i] = h_new;
        if (p0 != 0u) {
            buf_d[off_d + i] += h_new;
        }
    } else if (mode == 1u) {
        // SwiGLU: buf_a=gu[2*n], buf_b=act[n]
        float g = buf_a[off_a + i];
        float u = buf_a[off_a + n + i];
        buf_b[off_b + i] = d_silu(g) * u;
    } else if (mode == 2u) {
        // Embed Q8 lookup: tok = int_buf[p0], vocab_size = p1, out = buf_a[off_a + i]
        int tid = int_buf[p0];
        if (tid < 0) tid = 0;
        if (tid >= (int)p1) tid = (int)p1 - 1;
        uint n4 = n >> 2;
        uint word_idx = (uint)tid * n4 + (i >> 2);
        int pk = e_q8[word_idx];
        int shift = (int)((i & 3u) << 3);
        float q = (float)((char)((pk >> shift) & 0xFF));
        buf_a[off_a + i] = q * e_scale[tid];
    } else if (mode == 3u) {
        // Add bridge delta: buf_a=z, buf_b=deltas, buf_c=z_step, int_buf[17]=has_h, int_buf[18]=ema_ge_256
        float v = buf_a[off_a + i];
        if (int_buf[17] != 0 && int_buf[18] != 0) {
            v += buf_b[off_b + p0 * n + i] * 0.0625f;
        }
        buf_c[off_c + i] = v;
    } else if (mode == 4u) {
        // Gather sub_byte_emb: buf_a=sub_byte_emb, buf_b=z_proj, buf_c=out, int_buf[p0]=cur_b_in, p1=every_step_z
        int b = int_buf[p0];
        if (b < 0 || b > 258) b = 258;
        float v = buf_a[off_a + (uint)b * n + i];
        if (p1 != 0u) {
            v += buf_b[off_b + i];
        }
        buf_c[off_c + i] = v;
    } else if (mode == 5u) {
        buf_b[off_b + i] = buf_a[off_a + i];
    }
}

// 5. Single-thread VocabByteTrie init (mode 0), step (mode 1), finalize (mode 2) with native 64-bit Knuth hash.
__kernel void trie_walk(
    __global const float* logits,
    __global const int* trie_tok,
    __global const uint* trie_child_bits,
    __global const ulong* edge_keys,
    __global const int* edge_vals,
    __global int* state_i,
    __global float* state_f,
    uint mode,
    uint step_idx,
    uint hash_mask,
    uint max_probe,
    int primary_eos_id
) {
    if (mode == 0u) {
        state_i[0] = 0;    // cur_node
        state_i[1] = 258;  // cur_b_in
        state_i[2] = -1;   // deepest_tok
        state_i[3] = 0;    // done_flag
        state_i[4] = 0;    // out_tok
        state_i[5] = 0;    // byte_steps
        state_f[0] = 0.0f; // log_p_tok
        // Instant Tier-1 bypass: set done_flag=1 so ByteHead walk GEMVs skip immediately!
        int t1_len = state_i[6];
        if ((int)step_idx < t1_len && state_i[7 + step_idx] >= 0) {
            state_i[3] = 1;
        }
        return;
    }

    if (mode == 2u) {
        int t = state_i[4];
        float lp = state_f[0];
        if (state_i[3] == 0) {
            int nt = trie_tok[state_i[0]];
            t = (nt >= 0) ? nt : ((state_i[2] >= 0) ? state_i[2] : 0);
        }
        int steps = max(state_i[5], 1);
        float norm_lp = lp / pow((float)steps, 0.7f);
        int t1_len = state_i[6];
        if ((int)step_idx < t1_len) {
            int t1_tok = state_i[7 + step_idx];
            if (t1_tok >= 0) {
                t = t1_tok;
                norm_lp = 0.0f;
            }
        }
        state_i[4] = t;
        state_i[12 + step_idx] = t;
        state_f[1 + step_idx] = norm_lp;
        return;
    }

    // mode == 1: single trie walk step
    if (state_i[3] != 0) return;
    int node = state_i[0];
    state_i[5] += 1;

    float best_val = -1e30f;
    int best_idx = 256;
    uint base = (uint)node * 8u;
    for (uint w = 0u; w < 8u; ++w) {
        uint bits = trie_child_bits[base + w];
        while (bits != 0u) {
            int tz = ctz(bits);
            int b = (int)(w << 5) + tz;
            float v = logits[b];
            if (v > best_val) {
                best_val = v;
                best_idx = b;
            }
            bits &= (bits - 1u);
        }
    }
    int node_tok = trie_tok[node];
    if (node_tok >= 0) {
        float ve = logits[256];
        if (ve > best_val) {
            best_val = ve;
            best_idx = 256;
        }
    }
    if (node == 0 && primary_eos_id >= 0) {
        float vs = logits[257];
        if (vs > best_val) {
            best_val = vs;
            best_idx = 257;
        }
    }

    float sum_exp = 0.0f;
    for (uint w = 0u; w < 8u; ++w) {
        uint bits = trie_child_bits[base + w];
        while (bits != 0u) {
            int tz = ctz(bits);
            int b = (int)(w << 5) + tz;
            sum_exp += native_exp(logits[b] - best_val);
            bits &= (bits - 1u);
        }
    }
    if (node_tok >= 0) sum_exp += native_exp(logits[256] - best_val);
    if (node == 0 && primary_eos_id >= 0) sum_exp += native_exp(logits[257] - best_val);
    state_f[0] -= log(fmax(sum_exp, 1.0f));

    if (best_idx == 257 && node == 0 && primary_eos_id >= 0) {
        state_i[4] = primary_eos_id;
        state_i[3] = 1;
        return;
    }
    if (best_idx == 256) {
        int t = (node_tok >= 0) ? node_tok : ((state_i[2] >= 0) ? state_i[2] : 0);
        state_i[4] = t;
        state_i[3] = 1;
        return;
    }

    ulong key = (((ulong)(uint)node) << 8) | (ulong)(uint)best_idx;
    uint slot = (uint)(((key * 2654435761UL) >> 4) & (ulong)hash_mask);
    int nxt = -1;
    for (uint p = 0u; p < max_probe; ++p) {
        ulong ek = edge_keys[slot];
        if (ek == key) {
            nxt = edge_vals[slot];
            break;
        }
        if (ek == 0xFFFFFFFFFFFFFFFFUL) break;
        slot = (slot + 1u) & hash_mask;
    }
    if (nxt >= 0) {
        state_i[0] = nxt;
        int nt = trie_tok[nxt];
        if (nt >= 0) state_i[2] = nt;
        state_i[1] = best_idx;
    } else {
        int t = (node_tok >= 0) ? node_tok : ((state_i[2] >= 0) ? state_i[2] : 0);
        state_i[4] = t;
        state_i[3] = 1;
    }
}
