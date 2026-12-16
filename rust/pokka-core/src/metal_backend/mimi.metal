#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint FLAG_IN_ELU = 1u;
constant uint FLAG_BIAS = 2u;
constant uint FLAG_RES_ADD = 4u;
constant uint FLAG_OUT_ELU = 8u;
constant uint FLAG_OUT_GELU = 16u;
constant uint FLAG_LAYERSCALE_RES = 32u;
constant uint FLAG_EDGE_PAD = 64u;
constant uint FLAG_OUT_F32 = 128u;

inline half mimi_elu(half x) {
    if (x >= half(0.0h))
        return x;
    return half(float(half(exp(float(x)))) - 1.0f);
}

inline half4 mimi_elu4(half4 v) {
    return half4(mimi_elu(v.x), mimi_elu(v.y), mimi_elu(v.z), mimi_elu(v.w));
}

inline half mimi_gelu(half x_h) {
    float v = float(x_h);
    float z = abs(v) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float p =
        ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
         0.254829592f) *
        t;
    float erf_v = (v < 0.0f ? -1.0f : 1.0f) * (1.0f - p * exp(-z * z));
    return half(0.5f * v * (1.0f + erf_v));
}

// Initial causal Conv1d (1 -> 64, K = 7, S = 1, left zero-pad = 6).
// Reads raw f32 mono PCM (length p.x), implicitly right-padded with zeros to p.y.
kernel void mimi_init_conv(device const float *samples [[buffer(0)]],
                           device const half *w [[buffer(1)]],
                           device const float *bias [[buffer(2)]],
                           device half *y [[buffer(3)]],
                           constant uint2 &p [[buffer(10)]],
                           uint g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half xs[22];
    uint t0 = g * 16u;
    if (tid < 22u) {
        int idx = int(t0) + int(tid) - 6;
        xs[tid] = (idx >= 0 && idx < int(p.x)) ? half(samples[idx]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint o = tid;
    uint w_base = o * 7u;
    float w0 = float(w[w_base + 0u]);
    float w1 = float(w[w_base + 1u]);
    float w2 = float(w[w_base + 2u]);
    float w3 = float(w[w_base + 3u]);
    float w4 = float(w[w_base + 4u]);
    float w5 = float(w[w_base + 5u]);
    float w6 = float(w[w_base + 6u]);
    float b = bias[o];

    for (uint i = 0u; i < 16u; ++i) {
        uint t = t0 + i;
        if (t >= p.y)
            break;
        float acc = float(xs[i + 0u]) * w0 + float(xs[i + 1u]) * w1 + float(xs[i + 2u]) * w2 +
                    float(xs[i + 3u]) * w3 + float(xs[i + 4u]) * w4 + float(xs[i + 5u]) * w5 +
                    float(xs[i + 6u]) * w6;
        y[t * 64u + o] = half(float(half(acc)) + b);
    }
}

struct ConvParams {
    uint c_in;
    uint c_out;
    uint kernel_size;
    uint stride;
    uint left_pad;
    uint t_out;
    uint flags;
};

// 32x32 tiled FP16 SIMD-group MMA causal Conv1d / Linear (4 SIMD groups = 128 threads).
// Handles all Mimi encoder conv layers (C_in, C_out multiples of 32), fused ELU/GELU/bias/residual/LayerScale,
// causal zero or edge padding, and optional f32 output write for final latents.
kernel void mimi_conv_32x32(device const half *x [[buffer(0)]],
                            device const half *w [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device const half *res [[buffer(3)]],
                            device half *y_half [[buffer(4)]],
                            device float *y_f32 [[buffer(5)]],
                            constant ConvParams &p [[buffer(10)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint KS = 40u;
    threadgroup union {
        half tiles[64u * KS];
        float result[32u * 32u];
    } smem;
    threadgroup half *x_tile = smem.tiles;
    threadgroup half *w_tile = smem.tiles + 32u * KS;

    uint m0 = group.y * 32u;
    uint n0 = group.x * 32u;
    uint r = (tid / 64u) * 16u;
    uint c = ((tid / 32u) % 2u) * 16u;
    uint tr = tid / 4u;
    uint tc = (tid % 4u) * 8u;

    bool row_valid = (m0 + tr) < p.t_out;
    bool in_elu = (p.flags & FLAG_IN_ELU) != 0u;
    bool edge_pad = (p.flags & FLAG_EDGE_PAD) != 0u;

    simdgroup_float8x8 a00(0.f), a01(0.f), a10(0.f), a11(0.f);

    for (uint kt = 0u; kt < p.kernel_size; ++kt) {
        int in_t = int((m0 + tr) * p.stride) + int(kt) - int(p.left_pad);
        bool src_valid = row_valid && (in_t >= 0 || edge_pad);
        uint src_t = (in_t < 0) ? 0u : uint(in_t);
        uint w_row_base = ((n0 + tr) * p.kernel_size + kt) * p.c_in;

        for (uint c0 = 0u; c0 < p.c_in; c0 += 32u) {
            threadgroup half4 *xd = (threadgroup half4 *)(x_tile + tr * KS + tc);
            if (src_valid) {
                device const half4 *xs = (device const half4 *)(x + src_t * p.c_in + c0 + tc);
                half4 v0 = xs[0];
                half4 v1 = xs[1];
                if (in_elu) {
                    v0 = mimi_elu4(v0);
                    v1 = mimi_elu4(v1);
                }
                xd[0] = v0;
                xd[1] = v1;
            } else {
                xd[0] = half4(0.0h);
                xd[1] = half4(0.0h);
            }

            threadgroup half4 *wd = (threadgroup half4 *)(w_tile + tr * KS + tc);
            device const half4 *ws = (device const half4 *)(w + w_row_base + c0 + tc);
            wd[0] = ws[0];
            wd[1] = ws[1];

            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint j = 0u; j < 32u; j += 8u) {
                simdgroup_half8x8 x0, x1, w0, w1;
                simdgroup_load(x0, x_tile + (r + 0u) * KS + j, KS);
                simdgroup_load(x1, x_tile + (r + 8u) * KS + j, KS);
                simdgroup_load(w0, w_tile + (c + 0u) * KS + j, KS, ulong2(0), true);
                simdgroup_load(w1, w_tile + (c + 8u) * KS + j, KS, ulong2(0), true);
                simdgroup_multiply_accumulate(a00, x0, w0, a00);
                simdgroup_multiply_accumulate(a01, x0, w1, a01);
                simdgroup_multiply_accumulate(a10, x1, w0, a10);
                simdgroup_multiply_accumulate(a11, x1, w1, a11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(a00, smem.result + (r + 0u) * 32u + (c + 0u), 32u);
    simdgroup_store(a01, smem.result + (r + 0u) * 32u + (c + 8u), 32u);
    simdgroup_store(a10, smem.result + (r + 8u) * 32u + (c + 0u), 32u);
    simdgroup_store(a11, smem.result + (r + 8u) * 32u + (c + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint flags = p.flags;
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lr = idx >> 5u;
        uint lc = idx & 31u;
        uint out_r = m0 + lr;
        if (out_r >= p.t_out)
            continue;
        uint out_c = n0 + lc;
        uint out_idx = out_r * p.c_out + out_c;
        float v = smem.result[idx];
        half h;
        if ((flags & FLAG_LAYERSCALE_RES) != 0u) {
            half scaled = half(float(half(v)) * bias[out_c]);
            h = half(float(res[out_idx]) + float(scaled));
        } else {
            if ((flags & FLAG_BIAS) != 0u) {
                h = half(float(half(v)) + bias[out_c]);
            } else {
                h = half(v);
            }
            if ((flags & FLAG_RES_ADD) != 0u) {
                h = half(float(res[out_idx]) + float(h));
            }
            if ((flags & FLAG_OUT_ELU) != 0u) {
                h = mimi_elu(h);
            }
            if ((flags & FLAG_OUT_GELU) != 0u) {
                h = mimi_gelu(h);
            }
        }
        if ((flags & FLAG_OUT_F32) != 0u) {
            y_f32[out_idx] = float(h);
        } else {
            y_half[out_idx] = h;
        }
    }
}

// LayerNorm (D = 512, eps = 1e-5) for Mimi encoder transformer blocks.
// 128 threads = 4 SIMD groups; each thread owns one float4.
kernel void mimi_layernorm(device const half4 *x [[buffer(0)]],
                           device const float4 *w [[buffer(1)]],
                           device const float4 *b [[buffer(2)]],
                           device half4 *y [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial1[4], partial2[4];
    uint lane = tid % 32u, sg = tid / 32u;
    float4 a = float4(x[row * 128u + tid]);
    float s = simd_sum(a.x + a.y + a.z + a.w);
    if (lane == 0u)
        partial1[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3]) / 512.0f;
    float4 centered = a - mean;
    float ss = simd_sum(dot(centered, centered));
    if (lane == 0u)
        partial2[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((partial2[0] + partial2[1] + partial2[2] + partial2[3]) / 512.0f + 1e-5f);
    y[row * 128u + tid] = half4(centered * inv * w[tid] + b[tid]);
}

// Interleaved RoPE in-place on Q (heads 0..8) and K (heads 8..16) in QKV [T, 1536].
kernel void mimi_rope(device half2 *qkv [[buffer(0)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    uint idx = g.y * 768u + g.x * 32u + lane;
    float2 v = float2(qkv[idx]);
    float angle = float(g.y) * pow(10000.0f, -float(lane) / 32.0f);
    float c = cos(angle);
    float s = sin(angle);
    qkv[idx] = half2(v.x * c - v.y * s, v.x * s + v.y * c);
}

// Causal sliding-window attention (8 heads x 64 dim, window = 250, scale = 0.125).
// Tiles 4 query rows per threadgroup across 8 SIMD groups (256 threads).
kernel void mimi_attention(device const half2 *qkv [[buffer(0)]],
                           device half2 *out [[buffer(1)]],
                           constant uint &rows [[buffer(10)]],
                           uint2 g [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32u;
    uint part = tid / 32u;
    uint h = g.x;
    uint row0 = g.y * 4u;
    float s_log2 = 0.125f * 1.4426950408889634f;

    float2 q[4];
    float peak[4], sum[4];
    float2 result[4];
#pragma unroll
    for (uint q_i = 0u; q_i < 4u; ++q_i) {
        uint r = min(row0 + q_i, rows - 1u);
        q[q_i] = float2(qkv[r * 768u + h * 32u + lane]) * s_log2;
        peak[q_i] = -1e30f;
        sum[q_i] = 0.0f;
        result[q_i] = float2(0.0f);
    }

    uint w_start = (row0 + 1u > 250u) ? (row0 + 1u - 250u) : 0u;
    uint w_end = min(row0 + 3u, rows - 1u);

    for (uint i = w_start + part; i <= w_end; i += 8u) {
        uint kv_base = i * 768u + h * 32u + lane;
        float2 k = float2(qkv[kv_base + 256u]);
        float2 v = float2(qkv[kv_base + 512u]);
#pragma unroll
        for (uint q_i = 0u; q_i < 4u; ++q_i) {
            uint r = row0 + q_i;
            if (r < rows) {
                uint q_start = (r + 1u > 250u) ? (r + 1u - 250u) : 0u;
                if (i >= q_start && i <= r) {
                    float score = simd_sum(dot(q[q_i], k));
                    float next = max(peak[q_i], score);
                    float a = exp2(peak[q_i] - next);
                    float b = exp2(score - next);
                    result[q_i] = result[q_i] * a + b * v;
                    sum[q_i] = sum[q_i] * a + b;
                    peak[q_i] = next;
                }
            }
        }
    }

    threadgroup float2 terms[256];
    threadgroup float2 stats[8];
#pragma unroll
    for (uint q_i = 0u; q_i < 4u; ++q_i) {
        uint r = row0 + q_i;
        if (r >= rows)
            break;
        terms[tid] = result[q_i];
        if (lane == 0u)
            stats[part] = float2(peak[q_i], sum[q_i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0u) {
            float top = simd_max(stats[lane % 8u].x);
            float2 value = float2(0.0f);
            float total = 0.0f;
            for (uint i = 0u; i < 8u; ++i) {
                float w = exp2(stats[i].x - top);
                value += terms[i * 32u + lane] * w;
                total += stats[i].y * w;
            }
            out[r * 256u + h * 32u + lane] = half2(value / total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
