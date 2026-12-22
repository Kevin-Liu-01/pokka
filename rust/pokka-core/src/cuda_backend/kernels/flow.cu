#include "common.cuh"

// Small-K (k == 32) dense FP32 FlowNet input projection: 8 lanes/row, 16 rows/block (128 threads).
// Reads step index from step_state[1] so it works directly inside a captured CUDA Graph.
extern "C" __global__ void flow_input_f32(
    const float4 *__restrict__ x,
    const float4 *__restrict__ w,
    const float *__restrict__ bias,
    float *__restrict__ y,
    const uint32_t *__restrict__ step_state,
    uint32_t n) {
    uint32_t sub = threadIdx.x >> 3u;
    uint32_t lane = threadIdx.x & 7u;
    uint32_t row = blockIdx.x * 16u + sub;
    if (row >= n) return;
    uint32_t step = step_state[1];
    float v = dot4(x[step * 8u + lane], __ldg(w + row * 8u + lane));
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    if (lane == 0u) y[row] = v + __ldg(bias + row);
}

// Fused cond_embed + time_add + silu + out_eos reading half z directly.
// Blocks 0..(n/8 - 1) compute 8 rows of cond_embed; block (n/8) computes out_eos -> eos[step].
extern "C" __global__ void flow_cond_eos_act(
    const half4 *__restrict__ z,
    const uint8_t *__restrict__ cw,
    const __half2 *__restrict__ cab,
    const float *__restrict__ cbias,
    const float *__restrict__ time_c,
    float *__restrict__ y,
    const float4 *__restrict__ ew,
    const float *__restrict__ ebias,
    float *__restrict__ eos,
    const uint32_t *__restrict__ step_state,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t bits) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t k4 = k_dim >> 2u;
    if (blockIdx.x == (n_dim >> 3u)) {
        if (tid >= 32u) return;
        float sum = 0.0f;
        for (uint32_t k = lane; k < k4; k += 32u) {
            sum += dot4(half4_to_float4(z[k]), __ldg(ew + k));
        }
        sum = warp_sum(sum);
        if (lane == 0u) {
            uint32_t step = step_state[1];
            eos[step] = sum + __ldg(ebias);
        }
        return;
    }

    uint32_t row = blockIdx.x * 8u + (tid >> 5u) * 4u;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (bits == 16u) {
        const half4 *hw = reinterpret_cast<const half4 *>(cw);
        for (uint32_t k = lane; k < k4; k += 32u) {
            float4 zv = half4_to_float4(z[k]);
            sums[0] += dot4(zv, half4_to_float4(hw[(size_t)(row + 0u) * k4 + k]));
            sums[1] += dot4(zv, half4_to_float4(hw[(size_t)(row + 1u) * k4 + k]));
            sums[2] += dot4(zv, half4_to_float4(hw[(size_t)(row + 2u) * k4 + k]));
            sums[3] += dot4(zv, half4_to_float4(hw[(size_t)(row + 3u) * k4 + k]));
        }
    } else {
        const uint4 *qw = reinterpret_cast<const uint4 *>(cw);
        uint32_t k16 = k_dim >> 4u;
        uint32_t ng = k_dim >> 6u;
        for (uint32_t i = lane; i < k16; i += 32u) {
            uint32_t xidx = i << 2u;
            float4 z0 = half4_to_float4(z[xidx + 0u]);
            float4 z1 = half4_to_float4(z[xidx + 1u]);
            float4 z2 = half4_to_float4(z[xidx + 2u]);
            float4 z3 = half4_to_float4(z[xidx + 3u]);
            float total = sum4(z0) + sum4(z1) + sum4(z2) + sum4(z3);
            uint32_t g = i >> 2u;
#pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                uint32_t rr = row + r;
                uint4 q = __ldg(qw + (size_t)rr * k16 + i);
                float2 aff = __half22float2(__ldg(cab + (size_t)rr * ng + g));
                float v = dot_f4_u8x4(z0, q.x) + dot_f4_u8x4(z1, q.y)
                        + dot_f4_u8x4(z2, q.z) + dot_f4_u8x4(z3, q.w);
                sums[r] = fmaf(v, aff.x, fmaf(total, aff.y, sums[r]));
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) sums[r] = warp_sum(sums[r]);
    if (lane == 0u) {
        float4 cb = __ldg(reinterpret_cast<const float4 *>(cbias + row));
        float4 tc = __ldg(reinterpret_cast<const float4 *>(time_c + row));
        float4 v = make_float4(
            sums[0] + cb.x + tc.x,
            sums[1] + cb.y + tc.y,
            sums[2] + cb.z + tc.z,
            sums[3] + cb.w + tc.w);
        *reinterpret_cast<float4 *>(y + row) = make_float4(
            silu_f32(v.x), silu_f32(v.y), silu_f32(v.z), silu_f32(v.w));
    }
}

// Standalone AdaLN (192 threads = 6 warps, 1 float4/thread).
extern "C" __global__ void flow_norm(
    float4 *__restrict__ x,
    const float4 *__restrict__ mods,
    const float4 *__restrict__ w,
    const float4 *__restrict__ b,
    float4 *__restrict__ out,
    const float4 *__restrict__ prev,
    uint32_t block_idx,
    uint32_t has_affine) {
    __shared__ float partial1[6], partial2[6];
    constexpr uint32_t width = 192u;
    uint32_t tid = threadIdx.x;
    uint32_t off = block_idx * 3u * width;
    uint32_t lane = tid & 31u, warp = tid >> 5u;
    float4 a = x[tid];
    if (block_idx > 0u) {
        a = add4(a, mul4(prev[tid], mods[off - width + tid]));
        x[tid] = a;
    }
    float s = warp_sum(sum4(a));
    if (lane == 0u) partial1[warp] = s;
    __syncthreads();
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3] + partial1[4] + partial1[5]) / 768.0f;
    float4 centered = make_float4(a.x - mean, a.y - mean, a.z - mean, a.w - mean);
    float ss = warp_sum(dot4(centered, centered));
    if (lane == 0u) partial2[warp] = ss;
    __syncthreads();
    float inv = rsqrtf(
        (partial2[0] + partial2[1] + partial2[2] + partial2[3] + partial2[4] + partial2[5]) / 768.0f + 1e-6f);
    float4 res = scale4(centered, inv);
    if (has_affine) res = add4(mul4(res, __ldg(w + tid)), __ldg(b + tid));
    float4 sc = mods[off + width + tid];
    float4 sh = mods[off + tid];
    out[tid] = make_float4(
        fmaf(res.x, 1.0f + sc.x, sh.x),
        fmaf(res.y, 1.0f + sc.y, sh.y),
        fmaf(res.z, 1.0f + sc.z, sh.z),
        fmaf(res.w, 1.0f + sc.w, sh.w));
}

// Helper: AdaLN + optional residual update into shared float4 u_shared[192] (128 threads = 4 warps).
static __device__ __forceinline__ void load_flow_norm_128(
    const float4 *__restrict__ h_in,
    const float4 *__restrict__ prev,
    const float4 *__restrict__ mods,
    const float4 *__restrict__ ln_w,
    const float4 *__restrict__ ln_b,
    float4 *__restrict__ h_out,
    float4 *u_shared,
    float *partial1,
    float *partial2,
    uint32_t block_idx,
    bool has_affine,
    bool write_h,
    uint32_t tid) {
    constexpr uint32_t width = 192u;
    uint32_t off = block_idx * 3u * width;
    uint32_t lane = tid & 31u, warp = tid >> 5u;
    bool has1 = (tid + 128u) < width;
    float4 a0 = h_in[tid];
    float4 a1 = has1 ? h_in[tid + 128u] : make_float4(0.f, 0.f, 0.f, 0.f);
    if (block_idx > 0u) {
        a0 = add4(a0, mul4(prev[tid], mods[off - width + tid]));
        if (write_h) h_out[tid] = a0;
        if (has1) {
            a1 = add4(a1, mul4(prev[tid + 128u], mods[off - width + tid + 128u]));
            if (write_h) h_out[tid + 128u] = a1;
        }
    }
    float s = warp_sum(sum4(a0) + (has1 ? sum4(a1) : 0.0f));
    if (lane == 0u) partial1[warp] = s;
    __syncthreads();
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3]) / 768.0f;
    float4 c0 = make_float4(a0.x - mean, a0.y - mean, a0.z - mean, a0.w - mean);
    float4 c1 = has1 ? make_float4(a1.x - mean, a1.y - mean, a1.z - mean, a1.w - mean)
                     : make_float4(0.f, 0.f, 0.f, 0.f);
    float ss = warp_sum(dot4(c0, c0) + dot4(c1, c1));
    if (lane == 0u) partial2[warp] = ss;
    __syncthreads();
    float inv = rsqrtf((partial2[0] + partial2[1] + partial2[2] + partial2[3]) / 768.0f + 1e-6f);
    float4 r0 = scale4(c0, inv);
    if (has_affine) r0 = add4(mul4(r0, __ldg(ln_w + tid)), __ldg(ln_b + tid));
    float4 sc0 = mods[off + width + tid];
    float4 sh0 = mods[off + tid];
    u_shared[tid] = make_float4(
        fmaf(r0.x, 1.0f + sc0.x, sh0.x),
        fmaf(r0.y, 1.0f + sc0.y, sh0.y),
        fmaf(r0.z, 1.0f + sc0.z, sh0.z),
        fmaf(r0.w, 1.0f + sc0.w, sh0.w));
    if (has1) {
        float4 r1 = scale4(c1, inv);
        if (has_affine) r1 = add4(mul4(r1, __ldg(ln_w + tid + 128u)), __ldg(ln_b + tid + 128u));
        float4 sc1 = mods[off + width + tid + 128u];
        float4 sh1 = mods[off + tid + 128u];
        u_shared[tid + 128u] = make_float4(
            fmaf(r1.x, 1.0f + sc1.x, sh1.x),
            fmaf(r1.y, 1.0f + sc1.y, sh1.y),
            fmaf(r1.z, 1.0f + sc1.z, sh1.z),
            fmaf(r1.w, 1.0f + sc1.w, sh1.w));
    }
    __syncthreads();
}

// High-occupancy 8B/lane Q8 FlowNet matvec: 1 row/warp, 2 warps/block = 64 threads (2 rows/block).
// 384 blocks for n=768 -> full SM saturation on A100/H100/L40S!
extern "C" __global__ void flow_mv_q8_1r(
    const float4 *__restrict__ x,
    const uint2 *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    float *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t flags) {
    uint32_t row = blockIdx.x * 2u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= n_dim) return;
    uint32_t k8 = k_dim >> 3u;
    bool gs16 = (flags & 2u) != 0u;
    uint32_t ng = gs16 ? (k_dim >> 4u) : (k_dim >> 6u);
    const uint2 *wr = w + (size_t)row * k8;
    const __half2 *abr = ab + (size_t)row * ng;
    float sum = 0.0f;
    for (uint32_t i = lane; i < k8; i += 32u) {
        uint32_t xidx = i << 1u;
        float4 x0 = x[xidx + 0u];
        float4 x1 = x[xidx + 1u];
        float total = sum4(x0) + sum4(x1);
        uint32_t g = gs16 ? (i >> 1u) : (i >> 3u);
        uint2 qw = __ldg(wr + i);
        float2 aff = __half22float2(__ldg(abr + g));
        sum = fmaf(dot_f4_u8x4(x0, qw.x) + dot_f4_u8x4(x1, qw.y), aff.x, fmaf(total, aff.y, sum));
    }
    sum = warp_sum(sum);
    if (lane == 0u) {
        sum += __ldg(bias + row);
        if (flags & 1u) sum = silu_f32(sum);
        y[row] = sum;
    }
}

// Vectorized 8B/lane Q8 FlowNet matvec: 2 rows/warp, 4 warps/block = 128 threads (8 rows/block).
extern "C" __global__ void flow_mv_q8_2r(
    const float4 *__restrict__ x,
    const uint2 *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    float *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t flags) {
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u) * 2u;
    uint32_t lane = threadIdx.x & 31u;
    if (row >= n_dim) return;
    uint32_t k8 = k_dim >> 3u;
    bool gs16 = (flags & 2u) != 0u;
    uint32_t ng = gs16 ? (k_dim >> 4u) : (k_dim >> 6u);
    float s0 = 0.0f, s1 = 0.0f;
    for (uint32_t i = lane; i < k8; i += 32u) {
        uint32_t xidx = i << 1u;
        float4 x0 = x[xidx + 0u];
        float4 x1 = x[xidx + 1u];
        float total = sum4(x0) + sum4(x1);
        uint32_t g = gs16 ? (i >> 1u) : (i >> 3u);
        uint2 qw0 = __ldg(w + (size_t)(row + 0u) * k8 + i);
        uint2 qw1 = __ldg(w + (size_t)(row + 1u) * k8 + i);
        float2 a0 = __half22float2(__ldg(ab + (size_t)(row + 0u) * ng + g));
        float2 a1 = __half22float2(__ldg(ab + (size_t)(row + 1u) * ng + g));
        s0 = fmaf(dot_f4_u8x4(x0, qw0.x) + dot_f4_u8x4(x1, qw0.y), a0.x, fmaf(total, a0.y, s0));
        s1 = fmaf(dot_f4_u8x4(x0, qw1.x) + dot_f4_u8x4(x1, qw1.y), a1.x, fmaf(total, a1.y, s1));
    }
    s0 = warp_sum(s0); s1 = warp_sum(s1);
    if (lane == 0u) {
        s0 += __ldg(bias + row);
        s1 += __ldg(bias + row + 1u);
        if (flags & 1u) {
            s0 = silu_f32(s0);
            s1 = silu_f32(s1);
        }
        *reinterpret_cast<float2 *>(y + row) = make_float2(s0, s1);
    }
}

// Fused flow_norm + Q8 block up projection + SiLU (128 threads, 4 rows/block = 192 blocks for n=768!).
extern "C" __global__ void flow_norm_mv_q8_silu(
    const float4 *__restrict__ h_in,
    const float4 *__restrict__ prev,
    const float4 *__restrict__ mods,
    const float4 *__restrict__ ln_w,
    const float4 *__restrict__ ln_b,
    float4 *__restrict__ h_out,
    const uint2 *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    float *__restrict__ y,
    uint32_t k_dim,
    uint32_t block_idx,
    uint32_t flags) {
    __shared__ float4 u_shared[192];
    __shared__ float partial1[4], partial2[4];
    uint32_t tid = threadIdx.x;
    load_flow_norm_128(
        h_in, prev, mods, ln_w, ln_b, h_out, u_shared, partial1, partial2,
        block_idx, true, blockIdx.x == 0u, tid);
    uint32_t row = blockIdx.x * 4u + (tid >> 5u);
    uint32_t lane = tid & 31u;
    uint32_t k8 = k_dim >> 3u;
    bool gs16 = (flags & 2u) != 0u;
    uint32_t ng = gs16 ? (k_dim >> 4u) : (k_dim >> 6u);
    const uint2 *wr = w + (size_t)row * k8;
    const __half2 *abr = ab + (size_t)row * ng;
    float sum = 0.0f;
    for (uint32_t i = lane; i < k8; i += 32u) {
        uint32_t xidx = i << 1u;
        float4 x0 = u_shared[xidx + 0u];
        float4 x1 = u_shared[xidx + 1u];
        float total = sum4(x0) + sum4(x1);
        uint32_t g = gs16 ? (i >> 1u) : (i >> 3u);
        uint2 qw = __ldg(wr + i);
        float2 aff = __half22float2(__ldg(abr + g));
        sum = fmaf(dot_f4_u8x4(x0, qw.x) + dot_f4_u8x4(x1, qw.y), aff.x, fmaf(total, aff.y, sum));
    }
    sum = warp_sum(sum);
    if (lane == 0u) {
        y[row] = silu_f32(sum + __ldg(bias + row));
    }
}

// Fused flow_norm + FP16 block up projection + SiLU (128 threads, 8 rows/block).
extern "C" __global__ void flow_norm_mv_f16_silu(
    const float4 *__restrict__ h_in,
    const float4 *__restrict__ prev,
    const float4 *__restrict__ mods,
    const float4 *__restrict__ ln_w,
    const float4 *__restrict__ ln_b,
    float4 *__restrict__ h_out,
    const half4 *__restrict__ w,
    const float *__restrict__ bias,
    float *__restrict__ y,
    uint32_t k_dim,
    uint32_t block_idx) {
    __shared__ float4 u_shared[192];
    __shared__ float partial1[4], partial2[4];
    uint32_t tid = threadIdx.x;
    load_flow_norm_128(
        h_in, prev, mods, ln_w, ln_b, h_out, u_shared, partial1, partial2,
        block_idx, true, blockIdx.x == 0u, tid);
    uint32_t row = blockIdx.x * 8u + (tid >> 5u) * 2u;
    uint32_t lane = tid & 31u;
    uint32_t k4 = k_dim >> 2u;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint32_t k = lane; k < k4; k += 32u) {
        float4 xv = u_shared[k];
        s0 += dot4(xv, half4_to_float4(w[(size_t)(row + 0u) * k4 + k]));
        s1 += dot4(xv, half4_to_float4(w[(size_t)(row + 1u) * k4 + k]));
    }
    s0 = warp_sum(s0); s1 = warp_sum(s1);
    if (lane == 0u) {
        s0 = silu_f32(s0 + __ldg(bias + row));
        s1 = silu_f32(s1 + __ldg(bias + row + 1u));
        *reinterpret_cast<float2 *>(y + row) = make_float2(s0, s1);
    }
}

// Fused final flow_norm + final_linear (768->32) + velocity integration + prev_lat + denorm frame.
// 8 blocks of 128 threads = 32 warps (1 warp per latent channel). Reads step from step_state[1].
extern "C" __global__ void flow_norm_output_finish(
    const float4 *__restrict__ h_in,
    const float4 *__restrict__ prev_delta,
    const float4 *__restrict__ mods,
    const float4 *__restrict__ w,
    const float *__restrict__ bias,
    const float *__restrict__ noise,
    __half *__restrict__ prev_lat,
    float *__restrict__ frames,
    const float *__restrict__ mean,
    const float *__restrict__ stddev,
    const uint32_t *__restrict__ step_state,
    uint32_t n_blocks) {
    __shared__ float4 u_shared[192];
    __shared__ float partial1[4], partial2[4];
    uint32_t tid = threadIdx.x;
    load_flow_norm_128(
        h_in, prev_delta, mods, h_in, h_in, reinterpret_cast<float4 *>(frames),
        u_shared, partial1, partial2, n_blocks, false, false, tid);
    uint32_t row = blockIdx.x * 4u + (tid >> 5u);
    uint32_t lane = tid & 31u;
    float sum = 0.0f;
    for (uint32_t k = lane; k < 192u; k += 32u) {
        sum += dot4(u_shared[k], __ldg(w + (size_t)row * 192u + k));
    }
    sum = warp_sum(sum);
    if (lane == 0u) {
        uint32_t step = step_state[1];
        float v = noise[step * 32u + row] + sum + __ldg(bias + row);
        prev_lat[row] = __float2half_rn(v);
        frames[step * 32u + row] = fmaf(v, __ldg(stddev + row), __ldg(mean + row));
    }
}

// Non-fused final_linear + velocity integration (fallback if flow blocks aren't fused).
extern "C" __global__ void flow_output_finish(
    const float4 *__restrict__ u,
    const float4 *__restrict__ w,
    const float *__restrict__ bias,
    const float *__restrict__ noise,
    __half *__restrict__ prev_lat,
    float *__restrict__ frames,
    const float *__restrict__ mean,
    const float *__restrict__ stddev,
    const uint32_t *__restrict__ step_state) {
    uint32_t tid = threadIdx.x;
    uint32_t row = blockIdx.x * 4u + (tid >> 5u);
    uint32_t lane = tid & 31u;
    float sum = 0.0f;
    for (uint32_t k = lane; k < 192u; k += 32u) {
        sum += dot4(u[k], __ldg(w + (size_t)row * 192u + k));
    }
    sum = warp_sum(sum);
    if (lane == 0u) {
        uint32_t step = step_state[1];
        float v = noise[step * 32u + row] + sum + __ldg(bias + row);
        prev_lat[row] = __float2half_rn(v);
        frames[step * 32u + row] = fmaf(v, __ldg(stddev + row), __ldg(mean + row));
    }
}

// Dense FP16-weight / FP32-compute FlowNet matvec (2 rows/warp, 128 threads = 8 rows/block).
extern "C" __global__ void flow_mv_f16_2r(
    const float4 *__restrict__ x,
    const half4 *__restrict__ w,
    const float *__restrict__ bias,
    float *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t silu) {
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u) * 2u;
    uint32_t lane = threadIdx.x & 31u;
    if (row >= n_dim) return;
    uint32_t k4 = k_dim >> 2u;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint32_t k = lane; k < k4; k += 32u) {
        float4 xv = x[k];
        s0 += dot4(xv, half4_to_float4(w[(size_t)(row + 0u) * k4 + k]));
        s1 += dot4(xv, half4_to_float4(w[(size_t)(row + 1u) * k4 + k]));
    }
    s0 = warp_sum(s0); s1 = warp_sum(s1);
    if (lane == 0u) {
        s0 += __ldg(bias + row);
        s1 += __ldg(bias + row + 1u);
        if (silu) {
            s0 = silu_f32(s0);
            s1 = silu_f32(s1);
        }
        *reinterpret_cast<float2 *>(y + row) = make_float2(s0, s1);
    }
}

// Generic FlowNet matvec fallback (F32 / Q8 / Q4 / F16).
extern "C" __global__ void flow_mv(
    const float4 *__restrict__ x,
    const uint8_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    float *__restrict__ y,
    const uint32_t *__restrict__ step_state,
    uint32_t use_step_offset,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t packed_bits) {
    uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (row >= n_dim) return;
    uint32_t bits = packed_bits & 255u;
    uint32_t xoff = use_step_offset ? (step_state[1] * 8u) : 0u;
    float sum = 0.0f;
    for (uint32_t k = lane * 4u; k < k_dim; k += 128u) {
        uint32_t i = row * k_dim + k;
        float4 weight = (bits == 32u)
            ? __ldg(reinterpret_cast<const float4 *>(w + (size_t)i * 4u))
            : half4_to_float4(unpack4_half4(w, ab, i, bits));
        sum += dot4(weight, x[xoff + (k >> 2u)]);
    }
    sum = warp_sum(sum);
    if (lane == 0u) {
        float v = sum + __ldg(bias + row);
        if (packed_bits & 256u) v = silu_f32(v);
        y[row] = v;
    }
}
