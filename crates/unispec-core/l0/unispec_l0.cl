#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Native Intel Level-Zero (Xe2 / Arc / Battlemage) B-parallel kernels for Core1DS2-50M (`--features levelzero`).
// Every kernel uses `get_group_id(1)` as batch index `b` so B=1..8 concurrent slots share the
// exact same 48 MB L2-resident weights in ONE single pre-recorded Level-Zero command list!

inline float d_sigmoid(float x) { return 1.0f / (1.0f + native_exp(-x)); }
inline float d_silu(float x) { return x / (1.0f + native_exp(-x)); }

inline float dot4_i8(int pk, float4 xv) {
    float q0 = (float)((char)(pk & 0xFF));
    float q1 = (float)((char)((pk >> 8) & 0xFF));
    float q2 = (float)((char)((pk >> 16) & 0xFF));
    float q3 = (float)((char)((pk >> 24) & 0xFF));
    return fma(q0, xv.x, fma(q1, xv.y, fma(q2, xv.z, q3 * xv.w)));
}

// 0. Batched slot state load (dir=0: d_slot_states[slot_ids[b]] -> d_act[b]) or save (dir=1: d_act[b] -> d_slot_states[slot_ids[b]]).
__kernel void slot_copy(
    __global float* slot_states,
    __global float* act_buf,
    __global const int* slot_ids,
    uint slot_floats,
    uint act_stride,
    uint comm_off,
    uint dir
) {
    uint b = get_group_id(1);
    uint i = get_global_id(0);
    if (i >= slot_floats) return;
    int sid = slot_ids[b];
    if (sid < 0 || sid >= 64) return;
    uint s_idx = (uint)sid * slot_floats + i;
    uint a_idx = b * act_stride + comm_off + i;
    if (dir == 0u) {
        act_buf[a_idx] = slot_states[s_idx];
    } else {
        slot_states[s_idx] = act_buf[a_idx];
    }
}

// 1. Batched vectorized W8A32 GEMV: 16 int8 weights (int4) + 4x float4 activations.
// Grid: { (out_dim + 7) / 8, B, 1 }, Local: { 128, 1, 1 } (SIMD16 -> 8 rows/WG).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_w8(
    __global const int4* w_q16,
    __global const float* w_scale,
    __global const float4* x_v4,
    __global const float* bias_in,
    __global float* out_buf,
    uint out_dim,
    uint in_dim,
    uint w_off,
    uint s_off,
    uint x_off,
    uint b_off,
    uint out_off,
    uint flags,
    uint act_stride
) {
    uint b = get_group_id(1);
    uint sub_per_wg = get_local_size(0) / get_sub_group_size();
    uint row = get_group_id(0) * sub_per_wg + get_sub_group_id();
    if (row >= out_dim) return;

    uint a_base = b * act_stride;
    uint n16 = in_dim >> 4;
    uint row_w16 = (w_off >> 2) + row * n16;
    uint x_base4 = (a_base + x_off) >> 2;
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
        if ((flags & 2u) != 0u) v += out_buf[a_base + out_off + row];
        out_buf[a_base + out_off + row] = v;
    }
}

// 2. Batched vectorized FP32 GEMV for ByteHead & OnlineAdapter matrices.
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
    uint flags,
    uint act_stride
) {
    uint b = get_group_id(1);
    if ((flags & 32u) != 0u && state_i[b * 32u + 3u] != 0) return;
    uint sub_per_wg = get_local_size(0) / get_sub_group_size();
    uint row = get_group_id(0) * sub_per_wg + get_sub_group_id();
    if (row >= out_dim) return;

    uint a_base = b * act_stride;
    uint n4 = in_dim >> 2;
    uint row_w4 = (w_off >> 2) + row * n4;
    uint x_base4 = (a_base + x_off) >> 2;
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
        if ((flags & 2u) != 0u) v += out_buf[a_base + out_off + row];
        if ((flags & 16u) != 0u) {
            uint xi = a_base + x_off + row;
            float4 xv = x_v4[xi >> 2];
            uint lane = xi & 3u;
            v += (lane == 0u) ? xv.x : ((lane == 1u) ? xv.y : ((lane == 2u) ? xv.z : xv.w));
        }
        if ((flags & 4u) != 0u) v = d_silu(v);
        if ((flags & 8u) != 0u) v = tanh(v);
        out_buf[a_base + out_off + row] = v;
    }
}

// 2b. Batched vectorized FP16-weight / FP32-activation GEMV for large multi-tap `bridge_fc1` (2x smaller bandwidth!).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16(
    __global const half* w_h,
    __global const float4* x_v4,
    __global float* out_buf,
    uint out_dim,
    uint in_dim,
    uint x_off,
    uint out_off,
    uint flags,
    uint act_stride
) {
    uint b = get_group_id(1);
    uint sub_per_wg = get_local_size(0) / get_sub_group_size();
    uint row = get_group_id(0) * sub_per_wg + get_sub_group_id();
    if (row >= out_dim) return;

    uint a_base = b * act_stride;
    uint n4 = in_dim >> 2;
    uint row_h = row * in_dim;
    uint x_base4 = (a_base + x_off) >> 2;
    float sum = 0.0f;
    for (uint i = get_sub_group_local_id(); i < n4; i += get_sub_group_size()) {
        float4 wv = vload_half4(0, w_h + row_h + (i << 2));
        float4 xv = x_v4[x_base4 + i];
        sum = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, sum))));
    }
    sum = sub_group_reduce_add(sum);
    if (get_sub_group_local_id() == 0u) {
        float v = sum;
        if ((flags & 4u) != 0u) v = d_silu(v);
        out_buf[a_base + out_off + row] = v;
    }
}

// 2c. Append projected `act_b_hid` ([256]) into per-slot GPU `d_slot_ctx[slot_id, ptr, 256]`.
// Grid: { 1, B, 1 }, Local: { 256, 1, 1 }.
__kernel void ctx_push(
    __global const float* act_buf,
    __global float* slot_ctx,
    __global int* slot_ctx_meta,
    __global const int* slot_ids,
    __global const int* state_i,
    uint b_hid_off,
    uint act_stride
) {
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    if (tid >= 256u) return;
    if (state_i[b * 32u + 17u] == 0 || state_i[b * 32u + 19u] == 0) return;
    int sid = slot_ids[b];
    if (sid < 0 || sid >= 64) return;
    int ptr = slot_ctx_meta[sid * 2 + 0];
    int len = slot_ctx_meta[sid * 2 + 1];
    uint dst_idx = ((uint)sid * 32u + (uint)(ptr & 31)) * 256u + tid;
    slot_ctx[dst_idx] = act_buf[b * act_stride + b_hid_off + tid];
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (tid == 0u) {
        slot_ctx_meta[sid * 2 + 0] = (ptr + 1) & 31;
        slot_ctx_meta[sid * 2 + 1] = (len < 32) ? (len + 1) : 32;
    }
}

// 2d. 4-head OpaqueContextBridge cross-attention over W_h=32 GPU slot ring + V projection (scaled by 0.25).
// Uses exact algebraic identity: ctx_out[h*64+r] = 0.25 * dot(V[h*64+r, :], sum_pos w[h,pos] * u[pos, :]).
// Grid: { 1, B, 1 }, Local: { 256, 1, 1 } (16 sub-groups of 16 lanes; 4 heads x 4 sub-groups).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ctx_attn_v(
    __global const float* act_buf,
    __global const float* slot_ctx,
    __global const int* slot_ctx_meta,
    __global const float* ad_buf,
    __global const int* slot_ids,
    __global const int* state_i,
    __global float* out_buf,
    uint q_off,
    uint v_w_off,
    uint out_off,
    uint act_stride
) {
    __local float s_w[4][32];
    __local float s_ubar[4][256];
    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint a_base = b * act_stride;
    int sid = slot_ids[b];
    int clen = (sid >= 0 && sid < 64 && state_i[b * 32u + 18u] != 0) ? slot_ctx_meta[sid * 2 + 1] : 0;
    if (clen <= 0) {
        if (tid < 256u) out_buf[a_base + out_off + tid] = 0.0f;
        return;
    }
    if (clen > 32) clen = 32;
    __global const float* q_ptr = act_buf + a_base + q_off;
    __global const float* ring = slot_ctx + (uint)sid * 32u * 256u;

    // Step 1: 4 sub-groups (sg 0..3) compute 4 heads' softmax weights over pos=0..clen-1
    uint sg = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    if (sg < 4u) {
        uint h_off = sg * 64u;
        float q0 = q_ptr[h_off + lane];
        float q1 = q_ptr[h_off + 16u + lane];
        float q2 = q_ptr[h_off + 32u + lane];
        float q3 = q_ptr[h_off + 48u + lane];
        float mx = -1e30f;
        float sc_local[32];
        for (int pos = 0; pos < clen; ++pos) {
            __global const float* kp = ring + (uint)pos * 256u + h_off;
            float dot = fma(q0, kp[lane], fma(q1, kp[16u + lane], fma(q2, kp[32u + lane], q3 * kp[48u + lane])));
            float sc = sub_group_reduce_add(dot) * 0.125f; // 1 / sqrt(64)
            sc_local[pos] = sc;
            mx = fmax(mx, sc);
        }
        float sum_e = 0.0f;
        for (int pos = 0; pos < clen; ++pos) {
            float e = native_exp(clamp(sc_local[pos] - mx, -80.0f, 0.0f));
            sc_local[pos] = e;
            sum_e += e;
        }
        if (lane == 0u) {
            float inv = 1.0f / (sum_e + 1e-8f);
            for (int pos = 0; pos < clen; ++pos) s_w[sg][pos] = sc_local[pos] * inv;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 2: compute u_bar[h][tid] = sum_pos s_w[h][pos] * ring[pos][tid] across all 256 threads
    for (uint h = 0u; h < 4u; ++h) {
        float acc = 0.0f;
        for (int pos = 0; pos < clen; ++pos) {
            acc = fma(s_w[h][pos], ring[(uint)pos * 256u + tid], acc);
        }
        s_ubar[h][tid] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 3: each thread tid computes row `tid` of ctx_out = 0.25 * dot(V[tid, :], s_ubar[tid / 64, :])
    uint my_h = tid >> 6;
    __global const float* v_row = ad_buf + v_w_off + tid * 256u;
    float out_v = 0.0f;
    for (uint c = 0u; c < 256u; ++c) {
        out_v = fma(v_row[c], s_ubar[my_h][c], out_v);
    }
    out_buf[a_base + out_off + tid] = out_v * 0.25f;
}

// 3. Batched single-WG RMSNorm (mode 0) & Bridge EMA-norm + RMSNorm (mode 1).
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
    uint flags,
    uint act_stride
) {
    __local float s_sub[16];
    uint b = get_group_id(1);
    uint a_base = b * act_stride;
    uint tid = get_local_id(0);
    float ss = 0.0f;
    if (mode == 0u) {
        for (uint i = tid; i < n; i += 256u) {
            float v = x_in[a_base + x_off + i];
            ss = fma(v, v, ss);
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            float v = x_in[a_base + x_off + i];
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
            float v = x_in[a_base + x_off + i] * inv;
            if ((flags & 1u) != 0u) v *= w_in[w_off + i];
            out_buf[a_base + out_off + i] = v;
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            float v = x_in[a_base + x_off + i];
            if (isnan(v) || isinf(v)) v = 0.0f;
            v = clamp(v, -1e4f, 1e4f);
            float std_v = sqrt(fmax(ema_var[i], 1e-6f)) + 1e-4f;
            float hs = (v - ema_mu[i]) / std_v;
            out_buf[a_base + out_off + i] = hs * inv;
        }
    }
}

// 4. Batched elementwise ops.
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
    uint p1,
    uint act_stride
) {
    uint b = get_group_id(1);
    uint i = get_global_id(0);
    if (i >= n) return;
    uint a_base = b * act_stride;
    uint si_base = b * 32u;

    if (mode == 0u) {
        float r = d_sigmoid(buf_a[a_base + off_a + i] + buf_b[a_base + off_b + i]);
        float z = d_sigmoid(buf_a[a_base + off_a + n + i] + buf_b[a_base + off_b + n + i]);
        float nn = tanh(buf_a[a_base + off_a + 2u * n + i] + r * buf_b[a_base + off_b + 2u * n + i]);
        float h_old = buf_c[a_base + off_c + i];
        float h_new = nn + z * (h_old - nn);
        buf_c[a_base + off_c + i] = h_new;
        if (p0 != 0u) {
            buf_d[a_base + off_d + i] += h_new;
        }
    } else if (mode == 1u) {
        float g = buf_a[a_base + off_a + i];
        float u = buf_a[a_base + off_a + n + i];
        buf_b[a_base + off_b + i] = d_silu(g) * u;
    } else if (mode == 2u) {
        int tid = int_buf[si_base + p0];
        if (tid < 0) tid = 0;
        if (tid >= (int)p1) tid = (int)p1 - 1;
        uint n4 = n >> 2;
        uint word_idx = (uint)tid * n4 + (i >> 2);
        int pk = e_q8[word_idx];
        int shift = (int)((i & 3u) << 3);
        float q = (float)((char)((pk >> shift) & 0xFF));
        buf_a[a_base + off_a + i] = q * e_scale[tid];
    } else if (mode == 3u) {
        float v = buf_a[a_base + off_a + i];
        if (int_buf[si_base + 17u] != 0 && int_buf[si_base + 18u] != 0) {
            v += buf_b[a_base + off_b + p0 * n + i] * 0.0625f;
        }
        buf_c[a_base + off_c + i] = v;
    } else if (mode == 4u) {
        // buf_a is static d_w_f32 (NOT offset by a_base!), buf_b/buf_c are d_act
        int bi = int_buf[si_base + p0];
        if (bi < 0 || bi > 258) bi = 258;
        float v = buf_a[off_a + (uint)bi * n + i];
        if (p1 != 0u) {
            v += buf_b[a_base + off_b + i];
        }
        buf_c[a_base + off_c + i] = v;
    } else if (mode == 5u) {
        buf_b[a_base + off_b + i] = buf_a[a_base + off_a + i];
    } else if (mode == 6u) {
        // Broadcast from lane 0 (`off_a`) into lane `b` (`a_base + off_b`)
        buf_b[a_base + off_b + i] = buf_a[off_a + i];
    }
}

// 5. Batched VocabByteTrie init (mode 0), step (mode 1), finalize (mode 2).
// Grid: { 1, B, 1 }, Local: { 1, 1, 1 }.
__kernel void trie_walk(
    __global const float* act_buf,
    __global const int* trie_tok,
    __global const uint* trie_child_bits,
    __global const ulong* edge_keys,
    __global const int* edge_vals,
    __global int* state_i,
    __global float* state_f,
    uint logits_off,
    uint act_stride,
    uint mode,
    uint step_idx,
    uint hash_mask,
    uint max_probe,
    int primary_eos_id
) {
    uint b = get_group_id(1);
    __global const float* logits = act_buf + b * act_stride + logits_off;
    __global int* si = state_i + b * 32u;
    __global float* sf = state_f + b * 16u;

    if (mode == 0u) {
        si[0] = 0;
        si[1] = 258;
        si[2] = -1;
        si[3] = 0;
        si[4] = 0;
        si[5] = 0;
        sf[0] = 0.0f;
        int t1_len = si[6];
        if ((int)step_idx < t1_len && si[7 + step_idx] >= 0) {
            si[3] = 1;
        }
        return;
    }

    if (mode == 2u) {
        int t = si[4];
        float lp = sf[0];
        if (si[3] == 0) {
            int nt = trie_tok[si[0]];
            t = (nt >= 0) ? nt : ((si[2] >= 0) ? si[2] : 0);
        }
        int steps = max(si[5], 1);
        float norm_lp = lp / pow((float)steps, 0.7f);
        int t1_len = si[6];
        if ((int)step_idx < t1_len) {
            int t1_tok = si[7 + step_idx];
            if (t1_tok >= 0) {
                t = t1_tok;
                norm_lp = 0.0f;
            }
        }
        si[4] = t;
        si[12 + step_idx] = t;
        sf[1 + step_idx] = norm_lp;
        return;
    }

    if (si[3] != 0) return;
    int node = si[0];
    si[5] += 1;

    float best_val = -1e30f;
    int best_idx = 256;
    float second_val = -1e30f;
    int second_idx = -1;
    float third_val = -1e30f;
    int third_idx = -1;
    uint base = (uint)node * 8u;
    for (uint w = 0u; w < 8u; ++w) {
        uint bits = trie_child_bits[base + w];
        while (bits != 0u) {
            int tz = ctz(bits);
            int ch = (int)(w << 5) + tz;
            float v = logits[ch];
            if (v > best_val) {
                third_val = second_val; third_idx = second_idx;
                second_val = best_val; second_idx = best_idx;
                best_val = v; best_idx = ch;
            } else if (v > second_val) {
                third_val = second_val; third_idx = second_idx;
                second_val = v; second_idx = ch;
            } else if (v > third_val) {
                third_val = v; third_idx = ch;
            }
            bits &= (bits - 1u);
        }
    }
    int node_tok = trie_tok[node];
    if (node_tok >= 0) {
        float ve = logits[256];
        if (ve > best_val) {
            third_val = second_val; third_idx = second_idx;
            second_val = best_val; second_idx = best_idx;
            best_val = ve; best_idx = 256;
        } else if (ve > second_val) {
            third_val = second_val; third_idx = second_idx;
            second_val = ve; second_idx = 256;
        } else if (ve > third_val) {
            third_val = ve; third_idx = 256;
        }
    }
    if (node == 0 && primary_eos_id >= 0) {
        float vs = logits[257];
        if (vs > best_val) {
            third_val = second_val; third_idx = second_idx;
            second_val = best_val; second_idx = best_idx;
            best_val = vs; best_idx = 257;
        } else if (vs > second_val) {
            third_val = second_val; third_idx = second_idx;
            second_val = vs; second_idx = 257;
        } else if (vs > third_val) {
            third_val = vs; third_idx = 257;
        }
    }

    float sum_exp = 0.0f;
    for (uint w = 0u; w < 8u; ++w) {
        uint bits = trie_child_bits[base + w];
        while (bits != 0u) {
            int tz = ctz(bits);
            int ch = (int)(w << 5) + tz;
            sum_exp += native_exp(logits[ch] - best_val);
            bits &= (bits - 1u);
        }
    }
    if (node_tok >= 0) sum_exp += native_exp(logits[256] - best_val);
    if (node == 0 && primary_eos_id >= 0) sum_exp += native_exp(logits[257] - best_val);
    float inv_se = 1.0f / fmax(sum_exp, 1.0f);
    if (node == 0 && step_idx == 0u) {
        si[20] = best_idx;
        si[21] = second_idx;
        si[22] = third_idx;
        sf[10] = inv_se;
        sf[11] = (second_idx >= 0) ? (native_exp(clamp(second_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
        sf[12] = (third_idx >= 0) ? (native_exp(clamp(third_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
    } else if (node == 0 && step_idx == 1u) {
        si[25] = best_idx;
        si[26] = second_idx;
        si[27] = third_idx;
        sf[13] = inv_se;
        sf[14] = (second_idx >= 0) ? (native_exp(clamp(second_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
        sf[15] = (third_idx >= 0) ? (native_exp(clamp(third_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
    }
    // mode == 3 forces si[24] as the root byte at node == 0 (for GPU multi-root Byte-GRU alt decoding!)
    if (mode == 3u && node == 0 && si[24] >= 0 && si[24] <= 257) {
        int fb = si[24];
        float fv = logits[fb];
        sf[0] += (fv - best_val) - log(fmax(sum_exp, 1.0f));
        best_idx = fb;
    } else {
        sf[0] -= log(fmax(sum_exp, 1.0f));
    }

    if (best_idx == 257 && node == 0 && primary_eos_id >= 0) {
        si[4] = primary_eos_id;
        si[3] = 1;
        return;
    }
    if (best_idx == 256) {
        int t = (node_tok >= 0) ? node_tok : ((si[2] >= 0) ? si[2] : 0);
        si[4] = t;
        si[3] = 1;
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
        si[0] = nxt;
        int nt = trie_tok[nxt];
        if (nt >= 0) si[2] = nt;
        si[1] = best_idx;
    } else {
        int t = (node_tok >= 0) ? node_tok : ((si[2] >= 0) ? si[2] : 0);
        si[4] = t;
        si[3] = 1;
    }
}

// 6. Fused single-WG ByteHead GRU + RMSNorm + Head/LoRA + VocabByteTrie walk with on-chip early exit!
// Replaces 9*walk_steps + 2 serialized kernel launches (~110 barriers/token) with ONE 128-GRF kernel launch.
// Grid: { 1, B, 1 }, Local: { 256, 1, 1 } (16 SIMD16 subgroups; requires hd <= 512 and (hd & 3) == 0).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void byte_walk_fused(
    __global const float* w_f32,
    __global const half* byte_w_f16,
    __global const float* ad_buf,
    __global const float* act_buf,
    __global const int* trie_tok,
    __global const uint* trie_child_bits,
    __global const ulong* edge_keys,
    __global const int* edge_vals,
    __global int* state_i,
    __global float* state_f,
    uint hd,
    uint walk_steps,
    uint every_step_z,
    uint step_idx,
    uint act_stride,
    uint z_proj_off,
    uint bh_off,
    uint off_sub_byte,
    uint off_bg_w_ih,
    uint off_bg_b_ih,
    uint off_bg_w_hh,
    uint off_bg_b_hh,
    uint off_b_norm,
    uint off_b_head_w,
    uint off_b_head_b,
    uint ad_lora_a,
    uint ad_lora_b,
    uint hash_mask,
    uint max_probe,
    int primary_eos_id
) {
    __local float s_zproj[512];
    __local float s_bh[512];
    __local float s_bemb[512];
    __local float s_bnorm[512];
    __local float s_lora[32];
    __local float s_logits[260];
    __local float s_red[16];
    __local int   s_ctrl[6]; // 0=node, 1=byte_idx, 2=last_tok, 3=done, 4=out_tok, 5=steps
    __local float s_lp[1];

    uint b = get_group_id(1);
    uint tid = get_local_id(0);
    uint sg = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint a_base = b * act_stride;
    __global int* si = state_i + b * 32u;
    __global float* sf = state_f + b * 16u;

    const uint forced_root = (step_idx >= 100u) ? 1u : 0u;
    const uint real_step = (forced_root != 0u) ? (step_idx - 100u) : step_idx;

    if (tid == 0u) {
        s_ctrl[0] = 0;
        s_ctrl[1] = 258;
        s_ctrl[2] = -1;
        s_ctrl[3] = 0;
        s_ctrl[4] = 0;
        s_ctrl[5] = 0;
        s_lp[0] = 0.0f;
        int t1_len = si[6];
        if (forced_root == 0u && (int)real_step < t1_len && si[7 + real_step] >= 0) {
            s_ctrl[3] = 1;
        }
    }
    for (uint i = tid; i < hd; i += 256u) {
        s_zproj[i] = act_buf[a_base + z_proj_off + i];
        s_bh[i] = act_buf[a_base + bh_off + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint hd4 = hd >> 2;
    const uint off16_hh = 3u * hd * hd;
    const uint off16_head = 6u * hd * hd;
    __global const float4* ad_v4 = (__global const float4*)ad_buf;

    for (uint ws = 0u; ws < walk_steps; ++ws) {
        if (s_ctrl[3] != 0) break;

        // 1. Sub-byte embedding + optional every_step_z
        int bi = s_ctrl[1];
        if (bi < 0 || bi > 258) bi = 258;
        uint emb_base = off_sub_byte + (uint)bi * hd;
        for (uint i = tid; i < hd; i += 256u) {
            float v = w_f32[emb_base + i];
            if (every_step_z != 0u) v += s_zproj[i];
            s_bemb[i] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. Fused FP16-weight Byte-GRU (2x less L2/VRAM bandwidth -> ~2x faster byte walk!)
        for (uint r = sg; r < hd; r += 16u) {
            uint row_ih_r = r * hd;
            uint row_ih_z = (hd + r) * hd;
            uint row_ih_n = (2u * hd + r) * hd;
            uint row_hh_r = off16_hh + r * hd;
            uint row_hh_z = off16_hh + (hd + r) * hd;
            uint row_hh_n = off16_hh + (2u * hd + r) * hd;

            float ir = 0.0f, iz = 0.0f, in_v = 0.0f;
            float hr = 0.0f, hz = 0.0f, hn = 0.0f;
            for (uint k4 = lane; k4 < hd4; k4 += 16u) {
                uint k = k4 << 2;
                float4 xe = (float4)(s_bemb[k], s_bemb[k + 1u], s_bemb[k + 2u], s_bemb[k + 3u]);
                float4 xh = (float4)(s_bh[k],   s_bh[k + 1u],   s_bh[k + 2u],   s_bh[k + 3u]);
                float4 wir = vload_half4(0, byte_w_f16 + row_ih_r + k);
                float4 wiz = vload_half4(0, byte_w_f16 + row_ih_z + k);
                float4 win = vload_half4(0, byte_w_f16 + row_ih_n + k);
                float4 whr = vload_half4(0, byte_w_f16 + row_hh_r + k);
                float4 whz = vload_half4(0, byte_w_f16 + row_hh_z + k);
                float4 whn = vload_half4(0, byte_w_f16 + row_hh_n + k);
                ir   = fma(wir.x, xe.x, fma(wir.y, xe.y, fma(wir.z, xe.z, fma(wir.w, xe.w, ir))));
                iz   = fma(wiz.x, xe.x, fma(wiz.y, xe.y, fma(wiz.z, xe.z, fma(wiz.w, xe.w, iz))));
                in_v = fma(win.x, xe.x, fma(win.y, xe.y, fma(win.z, xe.z, fma(win.w, xe.w, in_v))));
                hr   = fma(whr.x, xh.x, fma(whr.y, xh.y, fma(whr.z, xh.z, fma(whr.w, xh.w, hr))));
                hz   = fma(whz.x, xh.x, fma(whz.y, xh.y, fma(whz.z, xh.z, fma(whz.w, xh.w, hz))));
                hn   = fma(whn.x, xh.x, fma(whn.y, xh.y, fma(whn.z, xh.z, fma(whn.w, xh.w, hn))));
            }
            ir   = sub_group_reduce_add(ir);
            iz   = sub_group_reduce_add(iz);
            in_v = sub_group_reduce_add(in_v);
            hr   = sub_group_reduce_add(hr);
            hz   = sub_group_reduce_add(hz);
            hn   = sub_group_reduce_add(hn);
            if (lane == 0u) {
                float gi_r = ir + w_f32[off_bg_b_ih + r];
                float gi_z = iz + w_f32[off_bg_b_ih + hd + r];
                float gi_n = in_v + w_f32[off_bg_b_ih + 2u * hd + r];
                float gh_r = hr + w_f32[off_bg_b_hh + r];
                float gh_z = hz + w_f32[off_bg_b_hh + hd + r];
                float gh_n = hn + w_f32[off_bg_b_hh + 2u * hd + r];
                float rg = d_sigmoid(gi_r + gh_r);
                float zg = d_sigmoid(gi_z + gh_z);
                float ng = tanh(gi_n + rg * gh_n);
                float h_old = s_bh[r];
                s_bnorm[r] = ng + zg * (h_old - ng);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Commit s_bh = s_bnorm and compute RMSNorm(s_bh) -> s_bnorm
        float ss = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            float v = s_bnorm[i];
            s_bh[i] = v;
            ss = fma(v, v, ss);
        }
        ss = sub_group_reduce_add(ss);
        if (lane == 0u) s_red[sg] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint j = 0u; j < 16u; ++j) tot += s_red[j];
            s_red[0] = rsqrt(tot / (float)hd + 1e-6f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv_rms = s_red[0];
        for (uint i = tid; i < hd; i += 256u) {
            s_bnorm[i] = s_bh[i] * inv_rms * w_f32[off_b_norm + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 4. Byte LoRA A: s_lora[32] = lora_a[32, hd] * s_bnorm
        for (uint r = sg; r < 32u; r += 16u) {
            uint row_a = (ad_lora_a >> 2) + r * hd4;
            float sum = 0.0f;
            for (uint k4 = lane; k4 < hd4; k4 += 16u) {
                uint k = k4 << 2;
                float4 xv = (float4)(s_bnorm[k], s_bnorm[k + 1u], s_bnorm[k + 2u], s_bnorm[k + 3u]);
                float4 wv = ad_v4[row_a + k4];
                sum = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, sum))));
            }
            sum = sub_group_reduce_add(sum);
            if (lane == 0u) s_lora[r] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 5. Byte Head (FP16 weights) + LoRA B: s_logits[0..257]
        for (uint v = sg; v < 258u; v += 16u) {
            uint row_h = off16_head + v * hd;
            float sum = 0.0f;
            for (uint k4 = lane; k4 < hd4; k4 += 16u) {
                uint k = k4 << 2;
                float4 xv = (float4)(s_bnorm[k], s_bnorm[k + 1u], s_bnorm[k + 2u], s_bnorm[k + 3u]);
                float4 wv = vload_half4(0, byte_w_f16 + row_h + k);
                sum = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, sum))));
            }
            // Add LoRA B dot over rank 32 (2 elements per lane in SIMD16)
            uint lb_base = ad_lora_b + v * 32u;
            sum = fma(ad_buf[lb_base + lane], s_lora[lane],
                      fma(ad_buf[lb_base + 16u + lane], s_lora[16u + lane], sum));
            sum = sub_group_reduce_add(sum);
            if (lane == 0u) s_logits[v] = sum + w_f32[off_b_head_b + v];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 6. Masked VocabByteTrie step (identical to trie_walk mode 1/3 + exports top-3 root bytes!)
        if (tid == 0u) {
            int node = s_ctrl[0];
            s_ctrl[5] += 1;
            float best_val = -1e30f;
            int best_idx = 256;
            float second_val = -1e30f;
            int second_idx = -1;
            float third_val = -1e30f;
            int third_idx = -1;
            uint base = (uint)node * 8u;
            for (uint w = 0u; w < 8u; ++w) {
                uint bits = trie_child_bits[base + w];
                while (bits != 0u) {
                    int tz = ctz(bits);
                    int ch = (int)(w << 5) + tz;
                    float lv = s_logits[ch];
                    if (lv > best_val) {
                        third_val = second_val; third_idx = second_idx;
                        second_val = best_val; second_idx = best_idx;
                        best_val = lv; best_idx = ch;
                    } else if (lv > second_val) {
                        third_val = second_val; third_idx = second_idx;
                        second_val = lv; second_idx = ch;
                    } else if (lv > third_val) {
                        third_val = lv; third_idx = ch;
                    }
                    bits &= (bits - 1u);
                }
            }
            int node_tok = trie_tok[node];
            if (node_tok >= 0) {
                float ve = s_logits[256];
                if (ve > best_val) {
                    third_val = second_val; third_idx = second_idx;
                    second_val = best_val; second_idx = best_idx;
                    best_val = ve; best_idx = 256;
                } else if (ve > second_val) {
                    third_val = second_val; third_idx = second_idx;
                    second_val = ve; second_idx = 256;
                } else if (ve > third_val) {
                    third_val = ve; third_idx = 256;
                }
            }
            if (node == 0 && primary_eos_id >= 0) {
                float vs = s_logits[257];
                if (vs > best_val) {
                    third_val = second_val; third_idx = second_idx;
                    second_val = best_val; second_idx = best_idx;
                    best_val = vs; best_idx = 257;
                } else if (vs > second_val) {
                    third_val = second_val; third_idx = second_idx;
                    second_val = vs; second_idx = 257;
                } else if (vs > third_val) {
                    third_val = vs; third_idx = 257;
                }
            }
            float sum_exp = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                uint bits = trie_child_bits[base + w];
                while (bits != 0u) {
                    int tz = ctz(bits);
                    int ch = (int)(w << 5) + tz;
                    sum_exp += native_exp(s_logits[ch] - best_val);
                    bits &= (bits - 1u);
                }
            }
            if (node_tok >= 0) sum_exp += native_exp(s_logits[256] - best_val);
            if (node == 0 && primary_eos_id >= 0) sum_exp += native_exp(s_logits[257] - best_val);
            float inv_se = 1.0f / fmax(sum_exp, 1.0f);
            if (node == 0 && forced_root == 0u && real_step == 0u) {
                si[20] = best_idx;
                si[21] = second_idx;
                si[22] = third_idx;
                sf[10] = inv_se;
                sf[11] = (second_idx >= 0) ? (native_exp(clamp(second_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
                sf[12] = (third_idx >= 0) ? (native_exp(clamp(third_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
            } else if (node == 0 && forced_root == 0u && real_step == 1u) {
                si[25] = best_idx;
                si[26] = second_idx;
                si[27] = third_idx;
                sf[13] = inv_se;
                sf[14] = (second_idx >= 0) ? (native_exp(clamp(second_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
                sf[15] = (third_idx >= 0) ? (native_exp(clamp(third_val - best_val, -40.0f, 0.0f)) * inv_se) : 0.0f;
            }
            if (forced_root != 0u && ws == 0u && node == 0 && si[24] >= 0 && si[24] <= 257) {
                int fb = si[24];
                float fv = s_logits[fb];
                s_lp[0] += (fv - best_val) - log(fmax(sum_exp, 1.0f));
                best_idx = fb;
            } else {
                s_lp[0] -= log(fmax(sum_exp, 1.0f));
            }

            if (best_idx == 257 && node == 0 && primary_eos_id >= 0) {
                s_ctrl[4] = primary_eos_id;
                s_ctrl[3] = 1;
            } else if (best_idx == 256) {
                s_ctrl[4] = (node_tok >= 0) ? node_tok : ((s_ctrl[2] >= 0) ? s_ctrl[2] : 0);
                s_ctrl[3] = 1;
            } else {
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
                    s_ctrl[0] = nxt;
                    int nt = trie_tok[nxt];
                    if (nt >= 0) s_ctrl[2] = nt;
                    s_ctrl[1] = best_idx;
                } else {
                    s_ctrl[4] = (node_tok >= 0) ? node_tok : ((s_ctrl[2] >= 0) ? s_ctrl[2] : 0);
                    s_ctrl[3] = 1;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 7. Finalize (identical to trie_walk mode 2)
    if (tid == 0u) {
        int t = s_ctrl[4];
        float lp = s_lp[0];
        if (s_ctrl[3] == 0) {
            int nt = trie_tok[s_ctrl[0]];
            t = (nt >= 0) ? nt : ((s_ctrl[2] >= 0) ? s_ctrl[2] : 0);
        }
        int steps = max(s_ctrl[5], 1);
        float norm_lp = lp / pow((float)steps, 0.7f);
        int t1_len = si[6];
        if (forced_root == 0u && (int)real_step < t1_len) {
            int t1_tok = si[7 + real_step];
            if (t1_tok >= 0) {
                t = t1_tok;
                norm_lp = 0.0f;
            }
        }
        si[4] = t;
        si[12 + real_step] = t;
        sf[1 + real_step] = norm_lp;
    }
}

// =================================================================================================
// 7. GPU-Trained 512-d Direct Hot-Vocab Shortlist Head (HOT_VOCAB_CAP = 4096, HV_BOTTLENECK = 512)
//    Maps normalized 4-tap hidden state `hn` ([hidden_dim_pad]) + recurrent `z_comm` ([d_u])
//    directly to Top-4096 token logits with on-GPU Top-16 KL distillation AdamW!
// =================================================================================================

// 7a. hv_feat_norm: Split-RMSNorm on [z_eff (d_u) || b_hid (256)] -> unit RMS on BOTH halves independently!
//     Prevents the 256-d bridge bottleneck from being drowned out by the 640-d GRU state!
// Grid: { 1, 1, 1 }, Local: { 256, 1, 1 }.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hv_feat_norm(
    __global const float* raw_feat,
    __global float* norm_feat,
    uint feat_dim
) {
    __local float s_red[16];
    __local float s_inv[2];
    uint tid = get_local_id(0);
    uint sg = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint split = (feat_dim > 256u) ? (feat_dim - 256u) : feat_dim;

    // Part 0: [0..split)
    float ss0 = 0.0f;
    for (uint i = tid; i < split; i += 256u) {
        float v = raw_feat[i];
        if (isnan(v) || isinf(v)) v = 0.0f;
        v = clamp(v, -1e3f, 1e3f);
        ss0 = fma(v, v, ss0);
    }
    ss0 = sub_group_reduce_add(ss0);
    if (lane == 0u) s_red[sg] = ss0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 16u; ++j) tot += s_red[j];
        s_inv[0] = rsqrt(tot / (float)max(split, 1u) + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Part 1: [split..feat_dim) when bridge is active
    if (split < feat_dim) {
        uint n1 = feat_dim - split;
        float ss1 = 0.0f;
        for (uint i = split + tid; i < feat_dim; i += 256u) {
            float v = raw_feat[i];
            if (isnan(v) || isinf(v)) v = 0.0f;
            v = clamp(v, -1e3f, 1e3f);
            ss1 = fma(v, v, ss1);
        }
        ss1 = sub_group_reduce_add(ss1);
        if (lane == 0u) s_red[sg] = ss1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint j = 0u; j < 16u; ++j) tot += s_red[j];
            s_inv[1] = (tot > 1e-8f) ? rsqrt(tot / (float)n1 + 1e-6f) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    } else if (tid == 0u) {
        s_inv[1] = s_inv[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv0 = s_inv[0];
    float inv1 = s_inv[1];
    for (uint i = tid; i < feat_dim; i += 256u) {
        float v = raw_feat[i];
        if (isnan(v) || isinf(v)) v = 0.0f;
        norm_feat[i] = clamp(v, -1e3f, 1e3f) * ((i < split) ? inv0 : inv1);
    }
}

// 7b. hv_logits_fwd: logits[v] = dot(w_f16[v], norm_feat) + b[v] for v < active_n.
// Grid: { (active_n + 7) / 8, 1, 1 }, Local: { 128, 1, 1 } (SIMD16 -> 8 rows/WG).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hv_logits_fwd(
    __global const half* w_f16,
    __global const float* bias,
    __global const float4* feat_v4,
    __global float* logits_out,
    uint active_n,
    uint feat_dim
) {
    uint sub_per_wg = get_local_size(0) / get_sub_group_size();
    uint v = get_group_id(0) * sub_per_wg + get_sub_group_id();
    if (v >= active_n) return;
    uint lane = get_sub_group_local_id();

    uint n4 = feat_dim >> 2;
    uint row_h = v * feat_dim;
    float sum = 0.0f;
    for (uint i = lane; i < n4; i += 16u) {
        float4 wv = vload_half4(0, w_f16 + row_h + (i << 2));
        float4 xv = feat_v4[i];
        sum = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, sum))));
    }
    sum = sub_group_reduce_add(sum);
    if (lane == 0u) {
        logits_out[v] = sum + bias[v];
    }
}

// 7c. hv_topk_softmax: single-WG exact softmax over active_n <= 4096 logits.
//     - Always writes Top-8 (slot_idx, prob) into top_idx[0..8], top_prob[0..8].
//     - When is_train != 0, writes exact d_logits[v] = prob[v] - target_prob[v] into dlogits_out[0..active_n].
// Grid: { 1, 1, 1 }, Local: { 256, 1, 1 }.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hv_topk_softmax(
    __global const float* logits,
    __global float* dlogits_out,
    __global const int* target_slots,
    __global const float* target_probs,
    __global int* top_idx_out,
    __global float* top_prob_out,
    uint active_n,
    uint n_targets,
    uint is_train
) {
    __local float s_red[16];
    __local float s_cand_v[256];
    __local int   s_cand_i[256];
    __local int   s_tslot[16];
    __local float s_tprob[16];
    __local int   picked_i[8];
    __local int   s_sg_i[16];

    uint tid = get_local_id(0);
    uint sg = get_sub_group_id();
    uint lane = get_sub_group_local_id();

    if (tid < 16u) {
        s_tslot[tid] = (tid < n_targets) ? target_slots[tid] : -1;
        s_tprob[tid] = (tid < n_targets) ? target_probs[tid] : 0.0f;
    }

    float lmax = -1e30f;
    int lbest_i = -1;
    for (uint v = tid; v < active_n; v += 256u) {
        float lv = logits[v];
        if (lv > lmax) {
            lmax = lv;
            lbest_i = (int)v;
        }
    }
    float sg_mx = sub_group_reduce_max(lmax);
    if (lane == 0u) s_red[sg] = sg_mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0u) {
        float mx = -1e30f;
        for (uint j = 0u; j < 16u; ++j) mx = fmax(mx, s_red[j]);
        s_red[0] = mx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float gmax = s_red[0];

    float lsum = 0.0f;
    for (uint v = tid; v < active_n; v += 256u) {
        lsum += native_exp(clamp(logits[v] - gmax, -80.0f, 0.0f));
    }
    float sg_sum = sub_group_reduce_add(lsum);
    if (lane == 0u) s_red[sg] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint j = 0u; j < 16u; ++j) tot += s_red[j];
        s_red[0] = 1.0f / fmax(tot, 1e-12f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_sum = s_red[0];

    if (is_train != 0u) {
        for (uint v = tid; v < active_n; v += 256u) {
            float p = native_exp(clamp(logits[v] - gmax, -80.0f, 0.0f)) * inv_sum;
            float tp = 0.0f;
            for (uint t = 0u; t < n_targets; ++t) {
                if (s_tslot[t] == (int)v) tp += s_tprob[t];
            }
            dlogits_out[v] = p - tp;
        }
    } else {
        // Fast exact parallel Top-8 extraction (~6 us vs 60 us!):
        // Pass 0 already computed each thread's local max (lmax, lbest_i) in registers!
        if (tid < 8u) {
            picked_i[tid] = -1;
            top_idx_out[tid] = -1;
            top_prob_out[tid] = 0.0f;
        }
        s_cand_v[tid] = lmax;
        s_cand_i[tid] = lbest_i;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < 8u; ++k) {
            float cv = s_cand_v[tid];
            int ci = s_cand_i[tid];
            float sgm = sub_group_reduce_max(cv);
            int win_lane = sub_group_reduce_min((cv == sgm && ci >= 0) ? (int)lane : 32);
            int sgi = (win_lane < 16) ? sub_group_broadcast(ci, (uint)win_lane) : -1;
            if (lane == 0u) {
                s_red[sg] = sgm;
                s_sg_i[sg] = sgi;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (tid == 0u) {
                float gv = -1e30f;
                int gi = -1;
                for (uint j = 0u; j < 16u; ++j) {
                    if (s_red[j] > gv && s_sg_i[j] >= 0) { gv = s_red[j]; gi = s_sg_i[j]; }
                }
                picked_i[k] = gi;
                top_idx_out[k] = gi;
                top_prob_out[k] = (gi >= 0) ? (native_exp(clamp(gv - gmax, -80.0f, 0.0f)) * inv_sum) : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            int win_i = picked_i[k];
            if (win_i < 0) break;
            // Only the 1 winning thread rescans its <=16 L1-hot strided elements for its next-best candidate!
            if (tid == ((uint)win_i & 255u) && k + 1u < 8u) {
                float bv = -1e30f;
                int bi = -1;
                for (uint v = tid; v < active_n; v += 256u) {
                    bool skip = false;
                    for (uint j = 0u; j <= k; ++j) {
                        if (picked_i[j] == (int)v) { skip = true; break; }
                    }
                    if (skip) continue;
                    float lv = logits[v];
                    if (lv > bv) { bv = lv; bi = (int)v; }
                }
                s_cand_v[tid] = bv;
                s_cand_i[tid] = bi;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

// 7d. hv_bwd_dpre: d_pre[r] = (sum_{v < active_n} fc2_f16[v, r] * d_logits[v]) * silu'(pre[r]).
// Grid: { (hv_dim + 7) / 8, 1, 1 }, Local: { 128, 1, 1 } (1 subgroup per r).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hv_bwd_dpre(
    __global const half* fc2_f16,
    __global const float* dlogits,
    __global const float* pre_in,
    __global float* dpre_out,
    uint active_n,
    uint hv_dim
) {
    uint sub_per_wg = get_local_size(0) / get_sub_group_size();
    uint r = get_group_id(0) * sub_per_wg + get_sub_group_id();
    if (r >= hv_dim) return;
    uint lane = get_sub_group_local_id();

    float acc = 0.0f;
    for (uint v = lane; v < active_n; v += 16u) {
        float w = vload_half(0, fc2_f16 + v * hv_dim + r);
        acc = fma(w, dlogits[v], acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0u) {
        float u = pre_in[r];
        float sg = d_sigmoid(u);
        float dsilu = sg * (1.0f + u * (1.0f - sg));
        dpre_out[r] = clamp(acc * dsilu, -5.0f, 5.0f);
    }
}

// 7e. hv_adamw_fc2_b: in-place AdamW update on fc2[active_n, hv_dim] + bias[active_n] + sync FP16 copy!
// Grid: { active_n, 1, 1 }, Local: { 256, 1, 1 }.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void hv_adamw_fc2_b(
    __global float* fc2_f32,
    __global float* fc2_m,
    __global float* fc2_v,
    __global half*  fc2_f16,
    __global float* b_f32,
    __global float* b_m,
    __global float* b_v,
    __global const float* dlogits,
    __global const float* hid,
    uint active_n,
    uint hv_dim,
    float lr,
    float wd,
    float inv_bc1,
    float inv_bc2
) {
    uint v = get_group_id(0);
    if (v >= active_n) return;
    uint tid = get_local_id(0);
    float dl = dlogits[v];
    if (tid == 0u) {
        float g = clamp(dl, -2.0f, 2.0f);
        float m = 0.9f * b_m[v] + 0.1f * g;
        float vv = 0.999f * b_v[v] + 0.001f * g * g;
        b_m[v] = m;
        b_v[v] = vv;
        float mh = m * inv_bc1;
        float vh = vv * inv_bc2;
        float nb = clamp(b_f32[v] - lr * mh / (sqrt(vh) + 1e-8f), -12.0f, 12.0f);
        b_f32[v] = nb;
    }
    uint row = v * hv_dim;
    for (uint r = tid; r < hv_dim; r += 256u) {
        uint idx = row + r;
        float g = clamp(dl * hid[r], -2.0f, 2.0f);
        float m = 0.9f * fc2_m[idx] + 0.1f * g;
        float vv = 0.999f * fc2_v[idx] + 0.001f * g * g;
        fc2_m[idx] = m;
        fc2_v[idx] = vv;
        float mh = m * inv_bc1;
        float vh = vv * inv_bc2;
        float w = fc2_f32[idx] * (1.0f - lr * wd) - lr * mh / (sqrt(vh) + 1e-8f);
        w = clamp(w, -8.0f, 8.0f);
        fc2_f32[idx] = w;
        vstore_half(w, 0, fc2_f16 + idx);
    }
}

// 7f. hv_adamw_fc1_z: in-place AdamW update on fc1[hv_dim, h_dim_pad] + hz[hv_dim, d_u] + sync FP16 fc1!
// Grid: { hv_dim, 1, 1 }, Local: { 256, 1, 1 }.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void hv_adamw_fc1_z(
    __global float* fc1_f32,
    __global float* fc1_m,
    __global float* fc1_v,
    __global half*  fc1_f16,
    __global float* hz_f32,
    __global float* hz_m,
    __global float* hz_v,
    __global const float* dpre,
    __global const float* act_buf,
    uint hv_dim,
    uint h_dim_pad,
    uint d_u,
    uint hn_off,
    uint z_off,
    float lr,
    float wd,
    float inv_bc1,
    float inv_bc2
) {
    uint r = get_group_id(0);
    if (r >= hv_dim) return;
    uint tid = get_local_id(0);
    float dp = dpre[r];
    if (dp == 0.0f) return;

    uint row_h = r * h_dim_pad;
    for (uint d = tid; d < h_dim_pad; d += 256u) {
        uint idx = row_h + d;
        float g = clamp(dp * act_buf[hn_off + d], -2.0f, 2.0f);
        float m = 0.9f * fc1_m[idx] + 0.1f * g;
        float vv = 0.999f * fc1_v[idx] + 0.001f * g * g;
        fc1_m[idx] = m;
        fc1_v[idx] = vv;
        float mh = m * inv_bc1;
        float vh = vv * inv_bc2;
        float w = fc1_f32[idx] * (1.0f - lr * wd) - lr * mh / (sqrt(vh) + 1e-8f);
        w = clamp(w, -8.0f, 8.0f);
        fc1_f32[idx] = w;
        vstore_half(w, 0, fc1_f16 + idx);
    }

    uint row_z = r * d_u;
    for (uint j = tid; j < d_u; j += 256u) {
        uint idx = row_z + j;
        float g = clamp(dp * act_buf[z_off + j], -2.0f, 2.0f);
        float m = 0.9f * hz_m[idx] + 0.1f * g;
        float vv = 0.999f * hz_v[idx] + 0.001f * g * g;
        hz_m[idx] = m;
        hz_v[idx] = vv;
        float mh = m * inv_bc1;
        float vh = vv * inv_bc2;
        float w = hz_f32[idx] * (1.0f - lr * wd) - lr * mh / (sqrt(vh) + 1e-8f);
        w = clamp(w, -8.0f, 8.0f);
        hz_f32[idx] = w;
    }
}
