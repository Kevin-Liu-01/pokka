// The flow network stays in FP32, including the modulation and residuals.
// Fused cond_embed + time_add + silu + out_eos reading directly from half z.
// Groups 0..95 (768/8) compute 8 rows of cond_embed; group 96 computes out_eos -> eos[step].
struct CondEosShape {
    uint k, n, step, bits;
};
kernel void flow_cond_eos_act(device const half4 *z [[buffer(0)]],
                              device const uchar *cw [[buffer(1)]],
                              device const half2 *cab [[buffer(2)]],
                              device const float *cbias [[buffer(3)]],
                              device const float *time_c [[buffer(4)]],
                              device float *y [[buffer(5)]],
                              device const float4 *ew [[buffer(6)]],
                              device const float *ebias [[buffer(7)]],
                              device float *eos [[buffer(8)]],
                              constant CondEosShape &s [[buffer(10)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint k4 = s.k / 4;
    uint lane = tid % 32;
    if (group == s.n / 8) {
        if (tid >= 32)
            return;
        float sum = 0;
        for (uint k = lane; k < k4; k += 32) {
            sum += dot(float4(z[k]), ew[k]);
        }
        sum = simd_sum(sum);
        if (lane == 0)
            eos[s.step] = sum + ebias[0];
        return;
    }
    uint row = group * 8 + (tid / 32) * 4;
    float4 sums = 0;
    if (s.bits == 16) {
        device const half4 *hw = (device const half4 *)cw;
        for (uint k = lane; k < k4; k += 32) {
            float4 zv = float4(z[k]);
            sums.x += dot(zv, float4(hw[(row + 0) * k4 + k]));
            sums.y += dot(zv, float4(hw[(row + 1) * k4 + k]));
            sums.z += dot(zv, float4(hw[(row + 2) * k4 + k]));
            sums.w += dot(zv, float4(hw[(row + 3) * k4 + k]));
        }
    } else {
        device const uint4 *qw = (device const uint4 *)cw;
        uint k16 = s.k >> 4u;
        uint ng = s.k >> 6u;
        for (uint i = lane; i < k16; i += 32) {
            uint xidx = i << 2u;
            float4 z0 = float4(z[xidx + 0]);
            float4 z1 = float4(z[xidx + 1]);
            float4 z2 = float4(z[xidx + 2]);
            float4 z3 = float4(z[xidx + 3]);
            float total = dot(z0 + z1 + z2 + z3, float4(1));
            uint g = i >> 2u;
#pragma unroll
            for (uint r = 0; r < 4; ++r) {
                uint rr = row + r;
                uint4 q = qw[rr * k16 + i];
                float2 aff = float2(cab[rr * ng + g]);
                float v = dot(z0, float4(as_type<uchar4>(q.x)))
                        + dot(z1, float4(as_type<uchar4>(q.y)))
                        + dot(z2, float4(as_type<uchar4>(q.z)))
                        + dot(z3, float4(as_type<uchar4>(q.w)));
                sums[r] += v * aff.x + total * aff.y;
            }
        }
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        float4 v = sums + *(device const float4 *)(cbias + row) + *(device const float4 *)(time_c + row);
        *(device float4 *)(y + row) = v / (1.f + exp(-v));
    }
}

// 192 threads (6 SIMD groups): each thread owns one float4 of the 768-wide flow state.
kernel void flow_norm(device float4 *x [[buffer(0)]], device const float4 *mods [[buffer(1)]],
                      device const float4 *w [[buffer(2)]], device const float4 *b [[buffer(3)]],
                      device float4 *out [[buffer(4)]], device const float4 *prev [[buffer(5)]],
                      constant uint2 &p [[buffer(10)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial1[6], partial2[6];
    constexpr uint width = 768 / 4;
    uint off = p.x * 3 * width;
    uint lane = tid % 32, sg = tid / 32;
    float4 a = x[tid];
    if (p.x) {
        a += prev[tid] * mods[off - width + tid];
        x[tid] = a;
    }
    float s = simd_sum(dot(a, float4(1)));
    if (lane == 0)
        partial1[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3] + partial1[4] + partial1[5]) / 768.f;
    float4 centered = a - mean;
    float ss = simd_sum(dot(centered, centered));
    if (lane == 0)
        partial2[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((partial2[0] + partial2[1] + partial2[2] + partial2[3] + partial2[4] + partial2[5]) / 768.f + 1e-6f);
    float4 res = centered * inv;
    if (p.y)
        res = res * w[tid] + b[tid];
    out[tid] = res * (1.f + mods[off + width + tid]) + mods[off + tid];
}

// Helper: compute AdaLN + optional residual update into threadgroup float4 u_shared[192] (3 KB).
// Called by 128 threads (4 SIMD groups): threads 0..63 handle 2 float4s, 64..127 handle 1 float4.
// Only group == 0 writes updated residual to h_out (double-buffered from h_in, 100% race-free).
inline void load_flow_norm_128(device const float4 *h_in, device const float4 *prev,
                               device const float4 *mods, device const float4 *ln_w,
                               device const float4 *ln_b, device float4 *h_out,
                               threadgroup float4 *u_shared,
                               threadgroup float *partial1, threadgroup float *partial2,
                               uint block_idx, bool has_affine, bool write_h, uint tid) {
    constexpr uint width = 192u; // 768 / 4
    uint off = block_idx * 3u * width;
    uint lane = tid & 31u, sg = tid >> 5u;
    bool has1 = (tid + 128u) < width;
    float4 a0 = h_in[tid];
    float4 a1 = has1 ? h_in[tid + 128u] : float4(0.f);
    if (block_idx > 0u) {
        a0 += prev[tid] * mods[off - width + tid];
        if (write_h)
            h_out[tid] = a0;
        if (has1) {
            a1 += prev[tid + 128u] * mods[off - width + tid + 128u];
            if (write_h)
                h_out[tid + 128u] = a1;
        }
    }
    float s = simd_sum(dot(a0, float4(1)) + (has1 ? dot(a1, float4(1)) : 0.f));
    if (lane == 0)
        partial1[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3]) / 768.f;
    float4 c0 = a0 - mean;
    float4 c1 = has1 ? (a1 - mean) : float4(0.f);
    float ss = simd_sum(dot(c0, c0) + dot(c1, c1));
    if (lane == 0)
        partial2[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((partial2[0] + partial2[1] + partial2[2] + partial2[3]) / 768.f + 1e-6f);
    float4 r0 = c0 * inv;
    if (has_affine)
        r0 = r0 * ln_w[tid] + ln_b[tid];
    u_shared[tid] = r0 * (1.f + mods[off + width + tid]) + mods[off + tid];
    if (has1) {
        float4 r1 = c1 * inv;
        if (has_affine)
            r1 = r1 * ln_w[tid + 128u] + ln_b[tid + 128u];
        u_shared[tid + 128u] = r1 * (1.f + mods[off + width + tid + 128u]) + mods[off + tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Vectorized 8B/lane (uint2) Q8 FlowNet matvec: 2 rows/SG, 4 SGs/TG = 128 threads (8 rows/TG).
// 100% lane utilization for K=768 (96 = 3x32 exact iterations!). FP32 activations, bias, accumulation.
kernel void flow_mv_q8_2r(device const float4 *x [[buffer(0)]], device const uint2 *w [[buffer(1)]],
                          device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                          device float *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                          uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 8 + (tid >> 5u) * 2, lane = tid & 31u;
    if (row >= s.n)
        return;
    uint k8 = s.k >> 3u;
    bool gs16 = (s.bits & 2u) != 0u;
    uint ng = gs16 ? (s.k >> 4u) : (s.k >> 6u);
    float2 sums = 0;
    for (uint i = lane; i < k8; i += 32) {
        uint xidx = i << 1u;
        float4 x0 = x[xidx + 0];
        float4 x1 = x[xidx + 1];
        float total = dot(x0 + x1, float4(1));
        uint g = gs16 ? (i >> 1u) : (i >> 3u);
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            uint rr = row + r;
            uint2 qw = w[rr * k8 + i];
            float2 aff = float2(ab[rr * ng + g]);
            float v = dot(x0, float4(as_type<uchar4>(qw.x)))
                    + dot(x1, float4(as_type<uchar4>(qw.y)));
            sums[r] += v * aff.x + total * aff.y;
        }
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        sums += *(device const float2 *)(bias + row);
        if (s.bits & 1u)
            sums = sums / (1.f + exp(-sums));
        *(device float2 *)(y + row) = sums;
    }
}

// Fused flow_norm + Q8 block up projection + SiLU (8B/lane, 2 rows/SG, 4 SGs/TG = 128 threads, 8 rows/TG).
// Eliminates all 6 inter-block serial flow_norm dispatches!
kernel void flow_norm_mv_q8_silu(device const float4 *h_in [[buffer(0)]], device const float4 *prev [[buffer(1)]],
                                 device const float4 *mods [[buffer(2)]], device const float4 *ln_w [[buffer(3)]],
                                 device const float4 *ln_b [[buffer(4)]], device float4 *h_out [[buffer(5)]],
                                 device const uint2 *w [[buffer(6)]], device const half2 *ab [[buffer(7)]],
                                 device const float *bias [[buffer(8)]], device float *y [[buffer(9)]],
                                 constant Shape &s [[buffer(10)]],
                                 uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 u_shared[192];
    threadgroup float partial1[4], partial2[4];
    // s.rows holds block_idx (0..5)
    load_flow_norm_128(h_in, prev, mods, ln_w, ln_b, h_out, u_shared, partial1, partial2,
                       s.rows, true, group == 0, tid);
    uint row = group * 8 + (tid >> 5u) * 2, lane = tid & 31u;
    uint k8 = s.k >> 3u;
    bool gs16 = (s.bits & 2u) != 0u;
    uint ng = gs16 ? (s.k >> 4u) : (s.k >> 6u);
    float2 sums = 0;
    for (uint i = lane; i < k8; i += 32) {
        uint xidx = i << 1u;
        float4 x0 = u_shared[xidx + 0];
        float4 x1 = u_shared[xidx + 1];
        float total = dot(x0 + x1, float4(1));
        uint g = gs16 ? (i >> 1u) : (i >> 3u);
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            uint rr = row + r;
            uint2 qw = w[rr * k8 + i];
            float2 aff = float2(ab[rr * ng + g]);
            float v = dot(x0, float4(as_type<uchar4>(qw.x)))
                    + dot(x1, float4(as_type<uchar4>(qw.y)));
            sums[r] += v * aff.x + total * aff.y;
        }
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        sums += *(device const float2 *)(bias + row);
        sums = sums / (1.f + exp(-sums));
        *(device float2 *)(y + row) = sums;
    }
}

// Fused flow_norm + FP16 block up projection + SiLU (2 rows/SG, 4 SGs/TG = 128 threads, 8 rows/TG).
kernel void flow_norm_mv_f16_silu(device const float4 *h_in [[buffer(0)]], device const float4 *prev [[buffer(1)]],
                                  device const float4 *mods [[buffer(2)]], device const float4 *ln_w [[buffer(3)]],
                                  device const float4 *ln_b [[buffer(4)]], device float4 *h_out [[buffer(5)]],
                                  device const half4 *w [[buffer(6)]], device const float *bias [[buffer(7)]],
                                  device float *y [[buffer(8)]], constant Shape &s [[buffer(10)]],
                                  uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 u_shared[192];
    threadgroup float partial1[4], partial2[4];
    load_flow_norm_128(h_in, prev, mods, ln_w, ln_b, h_out, u_shared, partial1, partial2,
                       s.rows, true, group == 0, tid);
    uint row = group * 8 + (tid >> 5u) * 2, lane = tid & 31u;
    uint k4 = s.k >> 2u;
    float2 sums = 0;
    for (uint k = lane; k < k4; k += 32) {
        float4 xv = u_shared[k];
        sums.x += dot(xv, float4(w[(row + 0) * k4 + k]));
        sums.y += dot(xv, float4(w[(row + 1) * k4 + k]));
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        sums += *(device const float2 *)(bias + row);
        sums = sums / (1.f + exp(-sums));
        *(device float2 *)(y + row) = sums;
    }
}

// Fused final flow_norm + final_linear (768 -> 32) + velocity integration + prev half write + denorm frame write.
// 8 threadgroups of 128 threads = 32 SIMD groups (one SIMD group per latent channel).
// Eliminates the final serial flow_norm dispatch!
kernel void flow_norm_output_finish(device const float4 *h_in [[buffer(0)]],
                                    device const float4 *prev_delta [[buffer(1)]],
                                    device const float4 *mods [[buffer(2)]],
                                    device const float4 *w [[buffer(3)]],
                                    device const float *bias [[buffer(4)]],
                                    device const float *noise [[buffer(5)]],
                                    device half *prev_lat [[buffer(6)]],
                                    device float *frames [[buffer(7)]],
                                    device const float *mean [[buffer(8)]],
                                    device const float *stddev [[buffer(9)]],
                                    constant uint2 &p [[buffer(10)]], // (step, n_blocks)
                                    uint group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 u_shared[192];
    threadgroup float partial1[4], partial2[4];
    load_flow_norm_128(h_in, prev_delta, mods, h_in, h_in, (device float4 *)frames, u_shared, partial1, partial2,
                       p.y, false, false, tid);
    uint row = group * 4 + (tid >> 5u), lane = tid & 31u;
    float sum = 0;
    for (uint k = lane; k < 192; k += 32) {
        sum += dot(u_shared[k], w[row * 192 + k]);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        float v = noise[p.x * 32 + row] + sum + bias[row];
        prev_lat[row] = half(v);
        frames[p.x * 32 + row] = v * stddev[row] + mean[row];
    }
}

// Fused final_linear (768 -> 32) + velocity integration + prev half write + denorm frame write.
// 8 threadgroups of 128 threads = 32 SIMD groups (one SIMD group per latent channel).
kernel void flow_output_finish(device const float4 *u [[buffer(0)]],
                               device const float4 *w [[buffer(1)]],
                               device const float *bias [[buffer(2)]],
                               device const float *noise [[buffer(3)]],
                               device half *prev [[buffer(4)]],
                               device float *frames [[buffer(5)]],
                               device const float *mean [[buffer(6)]],
                               device const float *stddev [[buffer(7)]],
                               constant uint &step [[buffer(10)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 4 + tid / 32, lane = tid % 32;
    float sum = 0;
    for (uint k = lane; k < 192; k += 32) {
        sum += dot(u[k], w[row * 192 + k]);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        float v = noise[step * 32 + row] + sum + bias[row];
        prev[row] = half(v);
        frames[step * 32 + row] = v * stddev[row] + mean[row];
    }
}
