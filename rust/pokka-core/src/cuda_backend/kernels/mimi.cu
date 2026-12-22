#include "common.cuh"

static constexpr uint32_t FLAG_IN_ELU = 1u;
static constexpr uint32_t FLAG_BIAS = 2u;
static constexpr uint32_t FLAG_RES_ADD = 4u;
static constexpr uint32_t FLAG_OUT_ELU = 8u;
static constexpr uint32_t FLAG_OUT_GELU = 16u;
static constexpr uint32_t FLAG_LAYERSCALE_RES = 32u;
static constexpr uint32_t FLAG_EDGE_PAD = 64u;
static constexpr uint32_t FLAG_OUT_F32 = 128u;

static __device__ __forceinline__ __half mimi_elu(__half x) {
    float xf = __half2float(x);
    if (xf >= 0.0f) return x;
    return __float2half_rn(__half2float(__float2half_rn(expf(xf))) - 1.0f);
}

static __device__ __forceinline__ half4 mimi_elu4(half4 v) {
    __half x0 = mimi_elu(__low2half(v.a));
    __half x1 = mimi_elu(__high2half(v.a));
    __half x2 = mimi_elu(__low2half(v.b));
    __half x3 = mimi_elu(__high2half(v.b));
    return half4{__halves2half2(x0, x1), __halves2half2(x2, x3)};
}

static __device__ __forceinline__ __half mimi_gelu(__half x_h) {
    float v = __half2float(x_h);
    float z = fabsf(v) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float p =
        ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
         0.254829592f) *
        t;
    float erf_v = (v < 0.0f ? -1.0f : 1.0f) * (1.0f - p * expf(-z * z));
    return __float2half_rn(0.5f * v * (1.0f + erf_v));
}

// Initial causal Conv1d (1 -> 64, K = 7, S = 1, left zero-pad = 6).
extern "C" __global__ void mimi_init_conv(
    const float *__restrict__ samples,
    const __half *__restrict__ w,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t n_samples,
    uint32_t t0_total) {
    __shared__ __half xs[22];
    uint32_t tid = threadIdx.x;
    uint32_t t0 = blockIdx.x * 16u;
    if (tid < 22u) {
        int idx = (int)t0 + (int)tid - 6;
        xs[tid] = (idx >= 0 && idx < (int)n_samples) ? __float2half_rn(samples[idx]) : __float2half_rn(0.0f);
    }
    __syncthreads();

    uint32_t o = tid;
    uint32_t w_base = o * 7u;
    float w0 = __half2float(w[w_base + 0u]);
    float w1 = __half2float(w[w_base + 1u]);
    float w2 = __half2float(w[w_base + 2u]);
    float w3 = __half2float(w[w_base + 3u]);
    float w4 = __half2float(w[w_base + 4u]);
    float w5 = __half2float(w[w_base + 5u]);
    float w6 = __half2float(w[w_base + 6u]);
    float b = bias[o];

    for (uint32_t i = 0u; i < 16u; ++i) {
        uint32_t t = t0 + i;
        if (t >= t0_total) break;
        float acc = __half2float(xs[i + 0u]) * w0 + __half2float(xs[i + 1u]) * w1 +
                    __half2float(xs[i + 2u]) * w2 + __half2float(xs[i + 3u]) * w3 +
                    __half2float(xs[i + 4u]) * w4 + __half2float(xs[i + 5u]) * w5 +
                    __half2float(xs[i + 6u]) * w6;
        y[(size_t)t * 64u + o] = __float2half_rn(__half2float(__float2half_rn(acc)) + b);
    }
}

// 32x32 tiled FP16 WMMA causal Conv1d / Linear (4 warps = 128 threads, 1x1 WMMA per warp).
extern "C" __global__ void mimi_conv_32x32(
    const __half *__restrict__ x,
    const __half *__restrict__ w,
    const float *__restrict__ bias,
    const __half *__restrict__ res,
    __half *__restrict__ y_half,
    float *__restrict__ y_f32,
    uint32_t c_in,
    uint32_t c_out,
    uint32_t kernel_size,
    uint32_t stride,
    uint32_t left_pad,
    uint32_t t_out,
    uint32_t flags) {
    constexpr uint32_t KS = 40u;
    __shared__ union {
        __half tiles[64u * KS];
        float result[32u * 32u];
    } smem;
    __half *x_tile = smem.tiles;
    __half *w_tile = smem.tiles + 32u * KS;

    uint32_t tid = threadIdx.x;
    uint32_t m0 = blockIdx.y * 32u;
    uint32_t n0 = blockIdx.x * 32u;
    uint32_t warp = tid >> 5u;
    uint32_t r = (warp >> 1u) * 16u;
    uint32_t c = (warp & 1u) * 16u;
    uint32_t tr = tid >> 2u;
    uint32_t tc = (tid & 3u) * 8u;

    bool row_valid = (m0 + tr) < t_out;
    bool in_elu = (flags & FLAG_IN_ELU) != 0u;
    bool edge_pad = (flags & FLAG_EDGE_PAD) != 0u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (uint32_t kt = 0u; kt < kernel_size; ++kt) {
        int in_t = (int)((m0 + tr) * stride) + (int)kt - (int)left_pad;
        bool src_valid = row_valid && (in_t >= 0 || edge_pad);
        uint32_t src_t = (in_t < 0) ? 0u : (uint32_t)in_t;
        size_t w_row_base = ((size_t)(n0 + tr) * kernel_size + kt) * c_in;

        for (uint32_t c0 = 0u; c0 < c_in; c0 += 32u) {
            half4 *xd = reinterpret_cast<half4 *>(x_tile + tr * KS + tc);
            if (src_valid) {
                const half4 *xs = reinterpret_cast<const half4 *>(x + (size_t)src_t * c_in + c0 + tc);
                half4 v0 = xs[0];
                half4 v1 = xs[1];
                if (in_elu) {
                    v0 = mimi_elu4(v0);
                    v1 = mimi_elu4(v1);
                }
                xd[0] = v0;
                xd[1] = v1;
            } else {
                xd[0] = make_half4_zero();
                xd[1] = make_half4_zero();
            }

            half4 *wd = reinterpret_cast<half4 *>(w_tile + tr * KS + tc);
            const uint4 *ws = reinterpret_cast<const uint4 *>(w + w_row_base + c0 + tc);
            *reinterpret_cast<uint4 *>(wd) = __ldg(ws);

            __syncthreads();
#pragma unroll
            for (uint32_t j = 0u; j < 32u; j += 16u) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> xf;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> wf;
                wmma::load_matrix_sync(xf, x_tile + r * KS + j, KS);
                wmma::load_matrix_sync(wf, w_tile + c * KS + j, KS);
                wmma::mma_sync(acc, xf, wf, acc);
            }
            __syncthreads();
        }
    }

    wmma::store_matrix_sync(smem.result + r * 32u + c, acc, 32u, wmma::mem_row_major);
    __syncthreads();

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t lr = idx >> 5u;
        uint32_t lc = idx & 31u;
        uint32_t out_r = m0 + lr;
        if (out_r >= t_out) continue;
        uint32_t out_c = n0 + lc;
        size_t out_idx = (size_t)out_r * c_out + out_c;
        float v = smem.result[idx];
        __half h;
        if ((flags & FLAG_LAYERSCALE_RES) != 0u) {
            __half scaled = __float2half_rn(__half2float(__float2half_rn(v)) * __ldg(bias + out_c));
            h = __float2half_rn(__half2float(res[out_idx]) + __half2float(scaled));
        } else {
            if ((flags & FLAG_BIAS) != 0u) {
                h = __float2half_rn(__half2float(__float2half_rn(v)) + __ldg(bias + out_c));
            } else {
                h = __float2half_rn(v);
            }
            if ((flags & FLAG_RES_ADD) != 0u) {
                h = __float2half_rn(__half2float(res[out_idx]) + __half2float(h));
            }
            if ((flags & FLAG_OUT_ELU) != 0u) {
                h = mimi_elu(h);
            }
            if ((flags & FLAG_OUT_GELU) != 0u) {
                h = mimi_gelu(h);
            }
        }
        if ((flags & FLAG_OUT_F32) != 0u) {
            y_f32[out_idx] = __half2float(h);
        } else {
            y_half[out_idx] = h;
        }
    }
}

// LayerNorm (D = 512, eps = 1e-5) for Mimi encoder transformer blocks (128 threads = 4 warps).
extern "C" __global__ void mimi_layernorm(
    const half4 *__restrict__ x,
    const float4 *__restrict__ w,
    const float4 *__restrict__ b,
    half4 *__restrict__ y) {
    __shared__ float partial1[4], partial2[4];
    uint32_t tid = threadIdx.x;
    uint32_t row = blockIdx.x;
    uint32_t lane = tid & 31u, warp = tid >> 5u;
    float4 a = half4_to_float4(x[(size_t)row * 128u + tid]);
    float s = warp_sum(sum4(a));
    if (lane == 0u) partial1[warp] = s;
    __syncthreads();
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3]) / 512.0f;
    float4 centered = make_float4(a.x - mean, a.y - mean, a.z - mean, a.w - mean);
    float ss = warp_sum(dot4(centered, centered));
    if (lane == 0u) partial2[warp] = ss;
    __syncthreads();
    float inv = rsqrtf((partial2[0] + partial2[1] + partial2[2] + partial2[3]) / 512.0f + 1e-5f);
    y[(size_t)row * 128u + tid] = float4_to_half4(add4(mul4(scale4(centered, inv), __ldg(w + tid)), __ldg(b + tid)));
}

// Interleaved RoPE in-place on Q (heads 0..8) and K (heads 8..16) in QKV [T, 1536].
extern "C" __global__ void mimi_rope(__half2 *__restrict__ qkv) {
    uint32_t lane = threadIdx.x;
    size_t idx = (size_t)blockIdx.y * 768u + blockIdx.x * 32u + lane;
    float2 v = __half22float2(qkv[idx]);
    float angle = (float)blockIdx.y * powf(10000.0f, -(float)lane / 32.0f);
    float s, c;
    sincosf(angle, &s, &c);
    qkv[idx] = __floats2half2_rn(v.x * c - v.y * s, v.x * s + v.y * c);
}

// Causal sliding-window attention (8 heads x 64 dim, window = 250, scale = 0.125).
extern "C" __global__ void mimi_attention(
    const __half2 *__restrict__ qkv,
    __half2 *__restrict__ out,
    uint32_t rows) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, part = tid >> 5u;
    uint32_t h = blockIdx.x;
    uint32_t row0 = blockIdx.y * 4u;
    float s_log2 = 0.125f * 1.4426950408889634f;

    float2 q[4];
    float peak[4], sum[4];
    float2 result[4];
#pragma unroll
    for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
        uint32_t r = min(row0 + q_i, rows - 1u);
        float2 qv = __half22float2(qkv[(size_t)r * 768u + h * 32u + lane]);
        q[q_i] = make_float2(qv.x * s_log2, qv.y * s_log2);
        peak[q_i] = -1e30f;
        sum[q_i] = 0.0f;
        result[q_i] = make_float2(0.0f, 0.0f);
    }

    uint32_t w_start = (row0 + 1u > 250u) ? (row0 + 1u - 250u) : 0u;
    uint32_t w_end = min(row0 + 3u, rows - 1u);

    for (uint32_t i = w_start + part; i <= w_end; i += 8u) {
        size_t kv_base = (size_t)i * 768u + h * 32u + lane;
        float2 k = __half22float2(qkv[kv_base + 256u]);
        float2 v = __half22float2(qkv[kv_base + 512u]);
#pragma unroll
        for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
            uint32_t r = row0 + q_i;
            if (r < rows) {
                uint32_t q_start = (r + 1u > 250u) ? (r + 1u - 250u) : 0u;
                if (i >= q_start && i <= r) {
                    float score = warp_sum(dot2(q[q_i], k));
                    float next = fmaxf(peak[q_i], score);
                    float a = exp2f(peak[q_i] - next);
                    float b = exp2f(score - next);
                    result[q_i].x = fmaf(result[q_i].x, a, b * v.x);
                    result[q_i].y = fmaf(result[q_i].y, a, b * v.y);
                    sum[q_i] = fmaf(sum[q_i], a, b);
                    peak[q_i] = next;
                }
            }
        }
    }

    __shared__ float2 terms[256];
    __shared__ float2 stats[8];
#pragma unroll
    for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
        uint32_t r = row0 + q_i;
        if (r >= rows) break;
        terms[tid] = result[q_i];
        if (lane == 0u) stats[part] = make_float2(peak[q_i], sum[q_i]);
        __syncthreads();
        if (part == 0u) {
            float top = warp_max(stats[lane & 7u].x);
            float2 value = make_float2(0.0f, 0.0f);
            float total = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                float w = exp2f(stats[j].x - top);
                float2 tj = terms[j * 32u + lane];
                value.x = fmaf(tj.x, w, value.x);
                value.y = fmaf(tj.y, w, value.y);
                total = fmaf(stats[j].y, w, total);
            }
            out[(size_t)r * 256u + h * 32u + lane] = __floats2half2_rn(value.x / total, value.y / total);
        }
        __syncthreads();
    }
}
