#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Q4/Q8 affine groups of 64. Scales and offsets are interleaved at upload.
// Dense transformer matrices use half, the flow network uses float.
struct Shape {
    uint k, n, rows, bits;
};
inline half4 unpack4(device const uchar *w, device const half2 *affine, uint i, uint bits) {
    if (bits == 16)
        return *(device const half4 *)(w + i * 2);
    half2 ab = affine[i / 64];
    if (bits == 8) {
        return half4(float4(*(device const uchar4 *)(w + i)) * float(ab.x) + float(ab.y));
    }
    ushort q = *(device const ushort *)(w + i / 2);
    return half4(float4((ushort4(q) >> ushort4(0, 4, 8, 12)) & 15) * float(ab.x) + float(ab.y));
}

inline void load_w8(device const uchar *w, device const half2 *ab, uint i, uint bits,
                    threadgroup half4 *dest) {
    if (bits == 4) {
        uchar4 q = *(device const uchar4 *)(w + i / 2);
        half2 aff = ab[i / 64];
        half4 even = half4(q & 15) * aff.x + aff.y;
        half4 odd = half4(q >> 4) * aff.x + aff.y;
        dest[0] = half4(even.x, odd.x, even.y, odd.y);
        dest[1] = half4(even.z, odd.z, even.w, odd.w);
    } else if (bits == 8) {
        half2 aff = ab[i >> 6u];
        uint2 raw = *(device const uint2 *)(w + i);
        dest[0] = half4(as_type<uchar4>(raw.x)) * aff.x + aff.y;
        dest[1] = half4(as_type<uchar4>(raw.y)) * aff.x + aff.y;
    } else {
        dest[0] = *(device const half4 *)(w + i * 2);
        dest[1] = *(device const half4 *)(w + (i + 4) * 2);
    }
}

inline void load_w16(device const uchar *w, device const half2 *ab, uint i, uint bits,
                     threadgroup half4 *dest) {
    if (bits == 4) {
        uchar4 q0 = *(device const uchar4 *)(w + i / 2);
        uchar4 q1 = *(device const uchar4 *)(w + i / 2 + 4);
        half2 aff = ab[i / 64];
        half4 e0 = half4(q0 & 15) * aff.x + aff.y;
        half4 o0 = half4(q0 >> 4) * aff.x + aff.y;
        half4 e1 = half4(q1 & 15) * aff.x + aff.y;
        half4 o1 = half4(q1 >> 4) * aff.x + aff.y;
        dest[0] = half4(e0.x, o0.x, e0.y, o0.y);
        dest[1] = half4(e0.z, o0.z, e0.w, o0.w);
        dest[2] = half4(e1.x, o1.x, e1.y, o1.y);
        dest[3] = half4(e1.z, o1.z, e1.w, o1.w);
    } else if (bits == 8) {
        half2 aff = ab[i >> 6u];
        uint4 raw = *(device const uint4 *)(w + i);
        dest[0] = half4(as_type<uchar4>(raw.x)) * aff.x + aff.y;
        dest[1] = half4(as_type<uchar4>(raw.y)) * aff.x + aff.y;
        dest[2] = half4(as_type<uchar4>(raw.z)) * aff.x + aff.y;
        dest[3] = half4(as_type<uchar4>(raw.w)) * aff.x + aff.y;
    } else {
        device const half4 *ph = (device const half4 *)(w + i * 2);
        dest[0] = ph[0];
        dest[1] = ph[1];
        dest[2] = ph[2];
        dest[3] = ph[3];
    }
}

inline float gelu_approx(float v) {
    float z = abs(v) * 0.70710678118f;
    float t = 1.f / (1.f + 0.3275911f * z);
    float p =
        ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return 0.5f * v * (1.f + sign(v) * (1.f - p * exp(-z * z)));
}

// One SIMD group per output, vectorized packed loads and FP32 reduction.
kernel void project(device const half4 *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                    device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.x * 4 + tid / 32;
    if (row >= s.n)
        return;
    uint lane = tid % 32;
    uint bits = s.bits & 255u;
    float sum = 0;
    for (uint k = lane * 8; k < s.k; k += 256) {
        uint i = row * s.k + k;
        sum += dot(float4(x[group.y * s.k / 4 + k / 4]), float4(unpack4(w, ab, i, bits)));
        sum += dot(float4(x[group.y * s.k / 4 + k / 4 + 1]), float4(unpack4(w, ab, i + 4, bits)));
    }
    sum = simd_sum(sum);
    if (lane == 0)
        y[group.y * s.n + row] = half(sum + ((s.bits & 256u) ? bias[row] : 0.f));
}

struct VocResShape {
    uint k, n, rows, bits, start_hop;
};

// 8x16 tiled Q8 GEMM with fused Vocos ring residual (1 SIMD group = 32 threads, 1x2 MMA).
// Eliminates 50% padded M waste for c=1 (M=8 hops) and short EOS flushes.
kernel void matmul_8x16_q8_res(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                               device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                               device half *y [[buffer(4)]], device const half *res_x [[buffer(5)]],
                               device const float *gamma [[buffer(6)]], constant VocResShape &vs [[buffer(10)]],
                               uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint KS = 40;
    threadgroup union {
        half tiles[24 * KS];
        float result[8 * 16];
    } smem;
    threadgroup half *x_tile = smem.tiles;
    threadgroup half *w_tile = smem.tiles + 8 * KS;
    uint m = group.y * 8, n = group.x * 16;
    simdgroup_float8x8 a00(0.f), a01(0.f);
    uint xr = tid / 4, xc = (tid % 4) * 8;
    uint wr = tid / 2, wc = (tid % 2) * 16;
    bool x_valid = (m + xr) < vs.rows;
    bool w_valid = (n + wr) < vs.n;
    for (uint k = 0; k < vs.k; k += 32) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + xr * KS + xc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + xr) * vs.k + k + xc);
            xd[0] = xs[0]; xd[1] = xs[1];
        } else {
            xd[0] = 0; xd[1] = 0;
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + wr * KS + wc);
        if (w_valid) {
            load_w16(w, ab, (n + wr) * vs.k + k + wc, 8, wd);
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 x0, w0, w1;
            simdgroup_load(x0, x_tile + j, KS);
            simdgroup_load(w0, w_tile + 0 * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + 8 * KS + j, KS, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, x0, w0, a00);
            simdgroup_multiply_accumulate(a01, x0, w1, a01);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(a00, smem.result + 0, 16);
    simdgroup_store(a01, smem.result + 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 128; j += 32) {
        uint col = n + (j & 15u);
        uint out_row = m + (j >> 4u);
        if (col < vs.n && out_row < vs.rows) {
            float v = smem.result[j] + bias[col];
            uint ring_idx = ((vs.start_hop + out_row) & 255u) * 640u + col;
            y[ring_idx] = half(float(res_x[ring_idx]) + gamma[col] * v);
        }
    }
}

// 8x32 tiled Q8 GEMM with fused GELU (2 SIMD groups = 64 threads, each 8x16).
// Eliminates 75% padded M waste for c=1 (M=8 hops) and short EOS flushes.
kernel void matmul_8x32_q8_gelu(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                                device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                                device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                                uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint KS = 40;
    threadgroup union {
        half tiles[40 * KS];
        float result[8 * 32];
    } smem;
    threadgroup half *x_tile = smem.tiles;
    threadgroup half *w_tile = smem.tiles + 8 * KS;
    uint m = group.y * 8, n = group.x * 32;
    uint c = (tid / 32) * 16;
    simdgroup_float8x8 a00(0.f), a01(0.f);
    uint xr = tid / 4, xc = (tid % 4) * 8;
    uint wr = tid / 2, wc = (tid % 2) * 16;
    bool x_valid = (tid < 32) && ((m + xr) < s.rows);
    bool w_valid = (n + wr) < s.n;
    for (uint k = 0; k < s.k; k += 32) {
        if (tid < 32) {
            threadgroup half4 *xd = (threadgroup half4 *)(x_tile + xr * KS + xc);
            if (x_valid) {
                device const half4 *xs = (device const half4 *)(x + (m + xr) * s.k + k + xc);
                xd[0] = xs[0]; xd[1] = xs[1];
            } else {
                xd[0] = 0; xd[1] = 0;
            }
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + wr * KS + wc);
        if (w_valid) {
            load_w16(w, ab, (n + wr) * s.k + k + wc, 8, wd);
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 x0, w0, w1;
            simdgroup_load(x0, x_tile + j, KS);
            simdgroup_load(w0, w_tile + c * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + (c + 8) * KS + j, KS, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, x0, w0, a00);
            simdgroup_multiply_accumulate(a01, x0, w1, a01);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(a00, smem.result + c, 32);
    simdgroup_store(a01, smem.result + c + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 256; j += 64) {
        uint col = n + (j & 31u);
        uint out_row = m + (j >> 5u);
        if (col < s.n && out_row < s.rows) {
            y[out_row * s.n + col] = half(gelu_approx(smem.result[j] + bias[col]));
        }
    }
}

// 16x16 tiled Q8 GEMM with fused Vocos ring residual (1 SIMD group = 32 threads, 2x2 FP32 MMA, BK=32).
// For M=9..16 and c=4 (M=32), N=640 (Vocos block down): 40/80 TGs with simdgroup_barrier only, zero reg spills.
kernel void matmul_16x16_q8_res(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                                device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                                device half *y [[buffer(4)]], device const half *res_x [[buffer(5)]],
                                device const float *gamma [[buffer(6)]], constant VocResShape &vs [[buffer(10)]],
                                uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint KS = 40;
    threadgroup union {
        half tiles[32 * KS];
        float result[16 * 16];
    } smem;
    threadgroup half *x_tile = smem.tiles;
    threadgroup half *w_tile = smem.tiles + 16 * KS;
    uint m = group.y * 16, n = group.x * 16;
    simdgroup_float8x8 a00(0.f), a01(0.f), a10(0.f), a11(0.f);
    uint tr = tid >> 1u, tc = (tid & 1u) * 16u;
    bool x_valid = (m + tr) < vs.rows;
    bool w_valid = (n + tr) < vs.n;
    for (uint k = 0; k < vs.k; k += 32) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + tr * KS + tc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + tr) * vs.k + k + tc);
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
        } else {
            xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + tr * KS + tc);
        if (w_valid) {
            load_w16(w, ab, (n + tr) * vs.k + k + tc, 8, wd);
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 x0, x1, w0, w1;
            simdgroup_load(x0, x_tile + 0 * KS + j, KS);
            simdgroup_load(x1, x_tile + 8 * KS + j, KS);
            simdgroup_load(w0, w_tile + 0 * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + 8 * KS + j, KS, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, x0, w0, a00);
            simdgroup_multiply_accumulate(a01, x0, w1, a01);
            simdgroup_multiply_accumulate(a10, x1, w0, a10);
            simdgroup_multiply_accumulate(a11, x1, w1, a11);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(a00, smem.result + 0 * 16 + 0, 16);
    simdgroup_store(a01, smem.result + 0 * 16 + 8, 16);
    simdgroup_store(a10, smem.result + 8 * 16 + 0, 16);
    simdgroup_store(a11, smem.result + 8 * 16 + 8, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 256; j += 32) {
        uint col = n + (j & 15u);
        uint out_row = m + (j >> 4u);
        if (col < vs.n && out_row < vs.rows) {
            float v = smem.result[j] + bias[col];
            uint ring_idx = ((vs.start_hop + out_row) & 255u) * 640u + col;
            y[ring_idx] = half(float(res_x[ring_idx]) + gamma[col] * v);
        }
    }
}

// 32x32 tiled Q8 GEMM with fused GELU (4 SIMD groups = 128 threads, each 16x16 via 2x2 FP32 MMA, BK=64!).
// Halves K-loop iterations (10 vs 20 for K=640), halves barriers, and uses 16B uint4 weight loads!
kernel void matmul_32x32_q8_gelu(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                                 device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                                 device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint KS = 72; // BK=64 + 8 pad (9.2 KB total smem!)
    threadgroup union {
        half tiles[64 * KS];
        float result[32 * 32];
    } smem;
    threadgroup half *x_tile = smem.tiles;
    threadgroup half *w_tile = smem.tiles + 32 * KS;
    uint m = group.y * 32, n = group.x * 32;
    uint r = (tid / 64) * 16, c = ((tid / 32) % 2) * 16;
    simdgroup_float8x8 a00(0.f), a01(0.f), a10(0.f), a11(0.f);
    uint tr = tid >> 2u, tc = (tid & 3u) * 16u;
    bool x_valid = (m + tr) < s.rows;
    bool w_valid = (n + tr) < s.n;
    uint ng = s.k >> 6u;
    for (uint k = 0; k < s.k; k += 64) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + tr * KS + tc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + tr) * s.k + k + tc);
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
        } else {
            xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + tr * KS + tc);
        if (w_valid) {
            half2 aff = ab[(n + tr) * ng + (k >> 6u)];
            uint4 raw = *(device const uint4 *)(w + (n + tr) * s.k + k + tc);
            wd[0] = half4(as_type<uchar4>(raw.x)) * aff.x + aff.y;
            wd[1] = half4(as_type<uchar4>(raw.y)) * aff.x + aff.y;
            wd[2] = half4(as_type<uchar4>(raw.z)) * aff.x + aff.y;
            wd[3] = half4(as_type<uchar4>(raw.w)) * aff.x + aff.y;
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 64; j += 8) {
            simdgroup_half8x8 x0, x1, w0, w1;
            simdgroup_load(x0, x_tile + r * KS + j, KS);
            simdgroup_load(x1, x_tile + (r + 8) * KS + j, KS);
            simdgroup_load(w0, w_tile + c * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + (c + 8) * KS + j, KS, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, x0, w0, a00);
            simdgroup_multiply_accumulate(a01, x0, w1, a01);
            simdgroup_multiply_accumulate(a10, x1, w0, a10);
            simdgroup_multiply_accumulate(a11, x1, w1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(a00, smem.result + r * 32 + c, 32);
    simdgroup_store(a01, smem.result + r * 32 + c + 8, 32);
    simdgroup_store(a10, smem.result + (r + 8) * 32 + c, 32);
    simdgroup_store(a11, smem.result + (r + 8) * 32 + c + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 1024; j += 128) {
        uint col = n + (j & 31u);
        uint out_row = m + (j >> 5u);
        if (col < s.n && out_row < s.rows) {
            y[out_row * s.n + col] = half(gelu_approx(smem.result[j] + bias[col]));
        }
    }
}

// 32x64 tiled GEMM (4 SIMD groups = 128 threads, each computing 16x32 via 2x4 MMA).
// Uses simdgroup_half8x8 accumulators for 2x M4 Pro tensor throughput (for K <= 1024)
// or simdgroup_float8x8 for large K / strict FP32 accumulation.
template <uint BITS, typename ACC, typename OUT>
inline void matmul_32x64_impl(device const half *x, device const uchar *w,
                              device const half2 *ab, device const float *bias,
                              device half *y, Shape s,
                              threadgroup half *x_tile, threadgroup half *w_tile,
                              threadgroup OUT *result,
                              uint2 group, uint tid) {
    constexpr uint KS = 40;
    uint m = group.y * 32, n = group.x * 64;
    uint sg = tid / 32;
    uint r = (sg / 2) * 16, c = (sg % 2) * 32;
    ACC a00(0), a01(0), a02(0), a03(0);
    ACC a10(0), a11(0), a12(0), a13(0);
    uint xr = tid / 4, xc = (tid % 4) * 8;
    uint wr = tid / 2, wc = (tid % 2) * 16;
    bool x_valid = (m + xr) < s.rows;
    bool w_valid = (n + wr) < s.n;
    for (uint k = 0; k < s.k; k += 32) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + xr * KS + xc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + xr) * s.k + k + xc);
            xd[0] = xs[0];
            xd[1] = xs[1];
        } else {
            xd[0] = 0;
            xd[1] = 0;
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + wr * KS + wc);
        if (w_valid) {
            load_w16(w, ab, (n + wr) * s.k + k + wc, BITS, wd);
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 x0, x1, w0, w1, w2, w3;
            simdgroup_load(x0, x_tile + r * KS + j, KS);
            simdgroup_load(x1, x_tile + (r + 8) * KS + j, KS);
            simdgroup_load(w0, w_tile + c * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + (c + 8) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w2, w_tile + (c + 16) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w3, w_tile + (c + 24) * KS + j, KS, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, x0, w0, a00);
            simdgroup_multiply_accumulate(a01, x0, w1, a01);
            simdgroup_multiply_accumulate(a02, x0, w2, a02);
            simdgroup_multiply_accumulate(a03, x0, w3, a03);
            simdgroup_multiply_accumulate(a10, x1, w0, a10);
            simdgroup_multiply_accumulate(a11, x1, w1, a11);
            simdgroup_multiply_accumulate(a12, x1, w2, a12);
            simdgroup_multiply_accumulate(a13, x1, w3, a13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(a00, result + r * 64 + c, 64);
    simdgroup_store(a01, result + r * 64 + c + 8, 64);
    simdgroup_store(a02, result + r * 64 + c + 16, 64);
    simdgroup_store(a03, result + r * 64 + c + 24, 64);
    simdgroup_store(a10, result + (r + 8) * 64 + c, 64);
    simdgroup_store(a11, result + (r + 8) * 64 + c + 8, 64);
    simdgroup_store(a12, result + (r + 8) * 64 + c + 16, 64);
    simdgroup_store(a13, result + (r + 8) * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool has_bias = (s.bits & 256u) != 0u;
    for (uint j = tid; j < 2048; j += 128) {
        uint col = n + (j & 63u);
        uint out_row = m + (j >> 6u);
        if (col < s.n && out_row < s.rows) {
            float v = float(result[j]) + (has_bias ? bias[col] : 0.f);
            y[out_row * s.n + col] = half(v);
        }
    }
}

kernel void matmul_32x64_q4(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                            device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                            device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup union { half tiles[96 * 40]; float result[32 * 64]; } smem;
    matmul_32x64_impl<4, simdgroup_float8x8, float>(x, w, ab, bias, y, s, smem.tiles, smem.tiles + 32 * 40, smem.result, group, tid);
}
kernel void matmul_32x64_q8(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                            device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                            device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup union { half tiles[96 * 40]; float result[32 * 64]; } smem;
    matmul_32x64_impl<8, simdgroup_float8x8, float>(x, w, ab, bias, y, s, smem.tiles, smem.tiles + 32 * 40, smem.result, group, tid);
}
kernel void matmul_32x64_f16(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                             device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                             device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup union { half tiles[96 * 40]; float result[32 * 64]; } smem;
    matmul_32x64_impl<16, simdgroup_float8x8, float>(x, w, ab, bias, y, s, smem.tiles, smem.tiles + 32 * 40, smem.result, group, tid);
}

// 64x64 tiled GEMM (8 SIMD groups = 256 threads, each 16x32 via 2x4 MMA, bank-conflict-free KS=40).
template <uint BITS, typename ACC, typename OUT>
inline void matmul_64x64_impl(device const half *x, device const uchar *w,
                              device const half2 *ab, device const float *bias,
                              device half *y, Shape s,
                              threadgroup half *x_tile, threadgroup half *w_tile,
                              threadgroup OUT *result,
                              uint2 group, uint tid) {
    constexpr uint KS = 40;
    uint m = group.y * 64, n = group.x * 64;
    uint sg = tid / 32;
    uint r = (sg / 2) * 16, c = (sg % 2) * 32;
    ACC a00(0), a01(0), a02(0), a03(0);
    ACC a10(0), a11(0), a12(0), a13(0);
    uint tr = tid / 4, tc = (tid % 4) * 8;
    bool x_valid = (m + tr) < s.rows;
    bool w_valid = (n + tr) < s.n;
    for (uint k = 0; k < s.k; k += 32) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + tr * KS + tc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + tr) * s.k + k + tc);
            xd[0] = xs[0];
            xd[1] = xs[1];
        } else {
            xd[0] = 0;
            xd[1] = 0;
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + tr * KS + tc);
        if (w_valid) {
            load_w8(w, ab, (n + tr) * s.k + k + tc, BITS, wd);
        } else {
            wd[0] = 0;
            wd[1] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 x0, x1, w0, w1, w2, w3;
            simdgroup_load(x0, x_tile + r * KS + j, KS);
            simdgroup_load(x1, x_tile + (r + 8) * KS + j, KS);
            simdgroup_load(w0, w_tile + c * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + (c + 8) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w2, w_tile + (c + 16) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w3, w_tile + (c + 24) * KS + j, KS, ulong2(0), true);
            simdgroup_multiply_accumulate(a00, x0, w0, a00);
            simdgroup_multiply_accumulate(a01, x0, w1, a01);
            simdgroup_multiply_accumulate(a02, x0, w2, a02);
            simdgroup_multiply_accumulate(a03, x0, w3, a03);
            simdgroup_multiply_accumulate(a10, x1, w0, a10);
            simdgroup_multiply_accumulate(a11, x1, w1, a11);
            simdgroup_multiply_accumulate(a12, x1, w2, a12);
            simdgroup_multiply_accumulate(a13, x1, w3, a13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(a00, result + r * 64 + c, 64);
    simdgroup_store(a01, result + r * 64 + c + 8, 64);
    simdgroup_store(a02, result + r * 64 + c + 16, 64);
    simdgroup_store(a03, result + r * 64 + c + 24, 64);
    simdgroup_store(a10, result + (r + 8) * 64 + c, 64);
    simdgroup_store(a11, result + (r + 8) * 64 + c + 8, 64);
    simdgroup_store(a12, result + (r + 8) * 64 + c + 16, 64);
    simdgroup_store(a13, result + (r + 8) * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool has_bias = (s.bits & 256u) != 0u;
    for (uint j = tid; j < 4096; j += 256) {
        uint col = n + (j & 63u);
        uint out_row = m + (j >> 6u);
        if (col < s.n && out_row < s.rows) {
            float v = float(result[j]) + (has_bias ? bias[col] : 0.f);
            y[out_row * s.n + col] = half(v);
        }
    }
}

kernel void matmul_64x64_q4(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                            device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                            device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup union { half tiles[128 * 40]; float result[64 * 64]; } smem;
    matmul_64x64_impl<4, simdgroup_float8x8, float>(x, w, ab, bias, y, s, smem.tiles, smem.tiles + 64 * 40, smem.result, group, tid);
}

// High-throughput 64x64 Q8 GEMM: 4 SIMD groups (128 threads), each computing 32x32 via 4x4 MMA!
// 2x MMA-to-smem-load ratio (16 MMAs per 8 loads vs 8 per 6), 16B uint4 weight loads, 10 KB smem via 2-pass epilogue.
template <uint BITS, uint BK, typename ACC>
inline void matmul_64x64_4sg_impl(device const half *x, device const uchar *w,
                                  device const half2 *ab, device const float *bias,
                                  device half *y, Shape s,
                                  threadgroup half *x_tile, threadgroup half *w_tile,
                                  threadgroup float *result, // 32 * 64 floats = 8 KB (2-pass epilogue!)
                                  uint2 group, uint tid) {
    constexpr uint KS = BK + 8;
    uint m = group.y * 64, n = group.x * 64;
    uint sg = tid >> 5u;
    uint r = (sg >> 1u) * 32, c = (sg & 1u) * 32;
    ACC a00(0), a01(0), a02(0), a03(0);
    ACC a10(0), a11(0), a12(0), a13(0);
    ACC a20(0), a21(0), a22(0), a23(0);
    ACC a30(0), a31(0), a32(0), a33(0);
    uint tr = tid >> 1u;
    uint tc = (tid & 1u) * (BK / 2);
    bool x_valid = (m + tr) < s.rows;
    bool w_valid = (n + tr) < s.n;
    for (uint k = 0; k < s.k; k += BK) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + tr * KS + tc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + tr) * s.k + k + tc);
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
            if (BK == 64) {
                xd[4] = xs[4]; xd[5] = xs[5]; xd[6] = xs[6]; xd[7] = xs[7];
            }
        } else {
            xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
            if (BK == 64) {
                xd[4] = 0; xd[5] = 0; xd[6] = 0; xd[7] = 0;
            }
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + tr * KS + tc);
        if (w_valid) {
            load_w16(w, ab, (n + tr) * s.k + k + tc, BITS, wd);
            if (BK == 64) {
                load_w16(w, ab, (n + tr) * s.k + k + tc + 16, BITS, wd + 4);
            }
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
            if (BK == 64) {
                wd[4] = 0; wd[5] = 0; wd[6] = 0; wd[7] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < BK; j += 8) {
            simdgroup_half8x8 w0, w1, w2, w3, xi;
            simdgroup_load(w0, w_tile + (c + 0) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + (c + 8) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w2, w_tile + (c + 16) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w3, w_tile + (c + 24) * KS + j, KS, ulong2(0), true);
            simdgroup_load(xi, x_tile + (r + 0) * KS + j, KS);
            simdgroup_multiply_accumulate(a00, xi, w0, a00);
            simdgroup_multiply_accumulate(a01, xi, w1, a01);
            simdgroup_multiply_accumulate(a02, xi, w2, a02);
            simdgroup_multiply_accumulate(a03, xi, w3, a03);
            simdgroup_load(xi, x_tile + (r + 8) * KS + j, KS);
            simdgroup_multiply_accumulate(a10, xi, w0, a10);
            simdgroup_multiply_accumulate(a11, xi, w1, a11);
            simdgroup_multiply_accumulate(a12, xi, w2, a12);
            simdgroup_multiply_accumulate(a13, xi, w3, a13);
            simdgroup_load(xi, x_tile + (r + 16) * KS + j, KS);
            simdgroup_multiply_accumulate(a20, xi, w0, a20);
            simdgroup_multiply_accumulate(a21, xi, w1, a21);
            simdgroup_multiply_accumulate(a22, xi, w2, a22);
            simdgroup_multiply_accumulate(a23, xi, w3, a23);
            simdgroup_load(xi, x_tile + (r + 24) * KS + j, KS);
            simdgroup_multiply_accumulate(a30, xi, w0, a30);
            simdgroup_multiply_accumulate(a31, xi, w1, a31);
            simdgroup_multiply_accumulate(a32, xi, w2, a32);
            simdgroup_multiply_accumulate(a33, xi, w3, a33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool has_bias = (s.bits & 256u) != 0u;
    // Pass 1: upper 16 rows of each SG -> result[0..32, 0..64]
    uint rh = (sg >> 1u) * 16;
    simdgroup_store(a00, result + (rh + 0) * 64 + c + 0, 64);
    simdgroup_store(a01, result + (rh + 0) * 64 + c + 8, 64);
    simdgroup_store(a02, result + (rh + 0) * 64 + c + 16, 64);
    simdgroup_store(a03, result + (rh + 0) * 64 + c + 24, 64);
    simdgroup_store(a10, result + (rh + 8) * 64 + c + 0, 64);
    simdgroup_store(a11, result + (rh + 8) * 64 + c + 8, 64);
    simdgroup_store(a12, result + (rh + 8) * 64 + c + 16, 64);
    simdgroup_store(a13, result + (rh + 8) * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 2048; j += 128) {
        uint col = n + (j & 63u);
        uint rloc = j >> 6u; // 0..15 -> m+0..15, 16..31 -> m+32..47
        uint out_row = m + ((rloc < 16) ? rloc : (rloc + 16));
        if (col < s.n && out_row < s.rows) {
            float v = result[j] + (has_bias ? bias[col] : 0.f);
            y[out_row * s.n + col] = half(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Pass 2: lower 16 rows of each SG -> result[0..32, 0..64]
    simdgroup_store(a20, result + (rh + 0) * 64 + c + 0, 64);
    simdgroup_store(a21, result + (rh + 0) * 64 + c + 8, 64);
    simdgroup_store(a22, result + (rh + 0) * 64 + c + 16, 64);
    simdgroup_store(a23, result + (rh + 0) * 64 + c + 24, 64);
    simdgroup_store(a30, result + (rh + 8) * 64 + c + 0, 64);
    simdgroup_store(a31, result + (rh + 8) * 64 + c + 8, 64);
    simdgroup_store(a32, result + (rh + 8) * 64 + c + 16, 64);
    simdgroup_store(a33, result + (rh + 8) * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 2048; j += 128) {
        uint col = n + (j & 63u);
        uint rloc = j >> 6u; // 0..15 -> m+16..31, 16..31 -> m+48..63
        uint out_row = m + ((rloc < 16) ? (rloc + 16) : (rloc + 32));
        if (col < s.n && out_row < s.rows) {
            float v = result[j] + (has_bias ? bias[col] : 0.f);
            y[out_row * s.n + col] = half(v);
        }
    }
}


kernel void matmul_64x64_q8(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                            device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                            device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                            uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup union { half tiles[128 * 40]; float result[64 * 64]; } smem;
    matmul_64x64_impl<8, simdgroup_float8x8, float>(x, w, ab, bias, y, s, smem.tiles, smem.tiles + 64 * 40, smem.result, group, tid);
}
kernel void matmul_64x64_q8_4sg(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                                device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                                device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                                uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup union { half tiles[128 * 40]; float result[32 * 64]; } smem;
    matmul_64x64_4sg_impl<8, 32, simdgroup_float8x8>(x, w, ab, bias, y, s, smem.tiles, smem.tiles + 64 * 40, smem.result, group, tid);
}

// Fused 64x32 Q8 prefill gate+up + SwiGLU (4 SIMD groups = 128 threads, 4x4 FP32 MMA, 10 KB smem via 2-pass epilogue).
// Loads x_tile (64x32) ONCE, multiplies by BOTH gate[n..n+32] and up[n+ff..n+ff+32], writes act directly!
kernel void matmul_64x32_q8_swiglu(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                                   device const half2 *ab [[buffer(2)]], device half *y [[buffer(3)]],
                                   constant Shape &s [[buffer(10)]], // s.n = ff (half of 2*ff)
                                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint KS = 40;
    threadgroup union {
        half tiles[128 * KS]; // x[64*KS] + w_gate[32*KS] + w_up[32*KS] = 10.24 KB
        float result[32 * 64]; // 2-pass epilogue: [0..32]=gate, [32..64]=up (8 KB)
    } smem;
    threadgroup half *x_tile = smem.tiles;
    threadgroup half *w_tile = smem.tiles + 64 * KS;
    uint m = group.y * 64, n = group.x * 32;
    uint ff = s.n;
    uint sg = tid >> 5u;
    uint r = (sg >> 1u) * 32, c = (sg & 1u) * 32; // sg 0,2 -> gate (c=0), sg 1,3 -> up (c=32)
    simdgroup_float8x8 a00(0.f), a01(0.f), a02(0.f), a03(0.f);
    simdgroup_float8x8 a10(0.f), a11(0.f), a12(0.f), a13(0.f);
    simdgroup_float8x8 a20(0.f), a21(0.f), a22(0.f), a23(0.f);
    simdgroup_float8x8 a30(0.f), a31(0.f), a32(0.f), a33(0.f);
    uint tr = tid >> 1u, tc = (tid & 1u) * 16u;
    uint w_row = (tr < 32) ? (n + tr) : (n + ff + (tr - 32));
    bool x_valid = (m + tr) < s.rows;
    bool w_valid = ((tr < 32) ? (n + tr) : (n + tr - 32)) < ff;
    for (uint k = 0; k < s.k; k += 32) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + tr * KS + tc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + tr) * s.k + k + tc);
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
        } else {
            xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + tr * KS + tc);
        if (w_valid) {
            load_w16(w, ab, w_row * s.k + k + tc, 8, wd);
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 w0, w1, w2, w3, xi;
            simdgroup_load(w0, w_tile + (c + 0) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + (c + 8) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w2, w_tile + (c + 16) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w3, w_tile + (c + 24) * KS + j, KS, ulong2(0), true);
            simdgroup_load(xi, x_tile + (r + 0) * KS + j, KS);
            simdgroup_multiply_accumulate(a00, xi, w0, a00);
            simdgroup_multiply_accumulate(a01, xi, w1, a01);
            simdgroup_multiply_accumulate(a02, xi, w2, a02);
            simdgroup_multiply_accumulate(a03, xi, w3, a03);
            simdgroup_load(xi, x_tile + (r + 8) * KS + j, KS);
            simdgroup_multiply_accumulate(a10, xi, w0, a10);
            simdgroup_multiply_accumulate(a11, xi, w1, a11);
            simdgroup_multiply_accumulate(a12, xi, w2, a12);
            simdgroup_multiply_accumulate(a13, xi, w3, a13);
            simdgroup_load(xi, x_tile + (r + 16) * KS + j, KS);
            simdgroup_multiply_accumulate(a20, xi, w0, a20);
            simdgroup_multiply_accumulate(a21, xi, w1, a21);
            simdgroup_multiply_accumulate(a22, xi, w2, a22);
            simdgroup_multiply_accumulate(a23, xi, w3, a23);
            simdgroup_load(xi, x_tile + (r + 24) * KS + j, KS);
            simdgroup_multiply_accumulate(a30, xi, w0, a30);
            simdgroup_multiply_accumulate(a31, xi, w1, a31);
            simdgroup_multiply_accumulate(a32, xi, w2, a32);
            simdgroup_multiply_accumulate(a33, xi, w3, a33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint rh = (sg >> 1u) * 16;
    simdgroup_store(a00, smem.result + (rh + 0) * 64 + c + 0, 64);
    simdgroup_store(a01, smem.result + (rh + 0) * 64 + c + 8, 64);
    simdgroup_store(a02, smem.result + (rh + 0) * 64 + c + 16, 64);
    simdgroup_store(a03, smem.result + (rh + 0) * 64 + c + 24, 64);
    simdgroup_store(a10, smem.result + (rh + 8) * 64 + c + 0, 64);
    simdgroup_store(a11, smem.result + (rh + 8) * 64 + c + 8, 64);
    simdgroup_store(a12, smem.result + (rh + 8) * 64 + c + 16, 64);
    simdgroup_store(a13, smem.result + (rh + 8) * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 1024; j += 128) {
        uint col = j & 31u;
        uint rloc = j >> 5u;
        uint out_row = m + ((rloc < 16) ? rloc : (rloc + 16));
        if (n + col < ff && out_row < s.rows) {
            float g = smem.result[rloc * 64 + col];
            float u = smem.result[rloc * 64 + col + 32];
            y[out_row * ff + n + col] = half((g / (1.f + exp(-g))) * u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(a20, smem.result + (rh + 0) * 64 + c + 0, 64);
    simdgroup_store(a21, smem.result + (rh + 0) * 64 + c + 8, 64);
    simdgroup_store(a22, smem.result + (rh + 0) * 64 + c + 16, 64);
    simdgroup_store(a23, smem.result + (rh + 0) * 64 + c + 24, 64);
    simdgroup_store(a30, smem.result + (rh + 8) * 64 + c + 0, 64);
    simdgroup_store(a31, smem.result + (rh + 8) * 64 + c + 8, 64);
    simdgroup_store(a32, smem.result + (rh + 8) * 64 + c + 16, 64);
    simdgroup_store(a33, smem.result + (rh + 8) * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 1024; j += 128) {
        uint col = j & 31u;
        uint rloc = j >> 5u;
        uint out_row = m + ((rloc < 16) ? (rloc + 16) : (rloc + 32));
        if (n + col < ff && out_row < s.rows) {
            float g = smem.result[rloc * 64 + col];
            float u = smem.result[rloc * 64 + col + 32];
            y[out_row * ff + n + col] = half((g / (1.f + exp(-g))) * u);
        }
    }
}

// Fused 32x32 Q8 prefill gate+up + SwiGLU (2 SIMD groups = 64 threads, 4x4 FP32 MMA, 7.5 KB smem via 2-pass epilogue).
kernel void matmul_32x32_q8_swiglu(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                                   device const half2 *ab [[buffer(2)]], device half *y [[buffer(3)]],
                                   constant Shape &s [[buffer(10)]],
                                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint KS = 40;
    threadgroup union {
        half tiles[96 * KS]; // x[32*KS] + w_gate[32*KS] + w_up[32*KS] = 7.68 KB
        float result[16 * 64]; // 2-pass epilogue (4 KB)
    } smem;
    threadgroup half *x_tile = smem.tiles;
    threadgroup half *w_tile = smem.tiles + 32 * KS;
    uint m = group.y * 32, n = group.x * 32;
    uint ff = s.n;
    uint sg = tid >> 5u;
    uint c = sg * 32; // sg 0 -> gate (c=0), sg 1 -> up (c=32)
    simdgroup_float8x8 a00(0.f), a01(0.f), a02(0.f), a03(0.f);
    simdgroup_float8x8 a10(0.f), a11(0.f), a12(0.f), a13(0.f);
    simdgroup_float8x8 a20(0.f), a21(0.f), a22(0.f), a23(0.f);
    simdgroup_float8x8 a30(0.f), a31(0.f), a32(0.f), a33(0.f);
    uint xr = tid >> 1u, xc = (tid & 1u) * 16u;
    uint w_row = (tid < 32) ? (n + tid) : (n + ff + (tid - 32));
    bool x_valid = (m + xr) < s.rows;
    bool w_valid = ((tid < 32) ? (n + tid) : (n + tid - 32)) < ff;
    for (uint k = 0; k < s.k; k += 32) {
        threadgroup half4 *xd = (threadgroup half4 *)(x_tile + xr * KS + xc);
        if (x_valid) {
            device const half4 *xs = (device const half4 *)(x + (m + xr) * s.k + k + xc);
            xd[0] = xs[0]; xd[1] = xs[1]; xd[2] = xs[2]; xd[3] = xs[3];
        } else {
            xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
        }
        threadgroup half4 *wd = (threadgroup half4 *)(w_tile + tid * KS);
        if (w_valid) {
            load_w16(w, ab, w_row * s.k + k, 8, wd);
            load_w16(w, ab, w_row * s.k + k + 16, 8, wd + 4);
        } else {
            wd[0] = 0; wd[1] = 0; wd[2] = 0; wd[3] = 0;
            wd[4] = 0; wd[5] = 0; wd[6] = 0; wd[7] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 32; j += 8) {
            simdgroup_half8x8 w0, w1, w2, w3, xi;
            simdgroup_load(w0, w_tile + (c + 0) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w1, w_tile + (c + 8) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w2, w_tile + (c + 16) * KS + j, KS, ulong2(0), true);
            simdgroup_load(w3, w_tile + (c + 24) * KS + j, KS, ulong2(0), true);
            simdgroup_load(xi, x_tile + 0 * KS + j, KS);
            simdgroup_multiply_accumulate(a00, xi, w0, a00);
            simdgroup_multiply_accumulate(a01, xi, w1, a01);
            simdgroup_multiply_accumulate(a02, xi, w2, a02);
            simdgroup_multiply_accumulate(a03, xi, w3, a03);
            simdgroup_load(xi, x_tile + 8 * KS + j, KS);
            simdgroup_multiply_accumulate(a10, xi, w0, a10);
            simdgroup_multiply_accumulate(a11, xi, w1, a11);
            simdgroup_multiply_accumulate(a12, xi, w2, a12);
            simdgroup_multiply_accumulate(a13, xi, w3, a13);
            simdgroup_load(xi, x_tile + 16 * KS + j, KS);
            simdgroup_multiply_accumulate(a20, xi, w0, a20);
            simdgroup_multiply_accumulate(a21, xi, w1, a21);
            simdgroup_multiply_accumulate(a22, xi, w2, a22);
            simdgroup_multiply_accumulate(a23, xi, w3, a23);
            simdgroup_load(xi, x_tile + 24 * KS + j, KS);
            simdgroup_multiply_accumulate(a30, xi, w0, a30);
            simdgroup_multiply_accumulate(a31, xi, w1, a31);
            simdgroup_multiply_accumulate(a32, xi, w2, a32);
            simdgroup_multiply_accumulate(a33, xi, w3, a33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(a00, smem.result + 0 * 64 + c + 0, 64);
    simdgroup_store(a01, smem.result + 0 * 64 + c + 8, 64);
    simdgroup_store(a02, smem.result + 0 * 64 + c + 16, 64);
    simdgroup_store(a03, smem.result + 0 * 64 + c + 24, 64);
    simdgroup_store(a10, smem.result + 8 * 64 + c + 0, 64);
    simdgroup_store(a11, smem.result + 8 * 64 + c + 8, 64);
    simdgroup_store(a12, smem.result + 8 * 64 + c + 16, 64);
    simdgroup_store(a13, smem.result + 8 * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 512; j += 64) {
        uint col = j & 31u;
        uint rloc = j >> 5u;
        uint out_row = m + rloc;
        if (n + col < ff && out_row < s.rows) {
            float g = smem.result[rloc * 64 + col];
            float u = smem.result[rloc * 64 + col + 32];
            y[out_row * ff + n + col] = half((g / (1.f + exp(-g))) * u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(a20, smem.result + 0 * 64 + c + 0, 64);
    simdgroup_store(a21, smem.result + 0 * 64 + c + 8, 64);
    simdgroup_store(a22, smem.result + 0 * 64 + c + 16, 64);
    simdgroup_store(a23, smem.result + 0 * 64 + c + 24, 64);
    simdgroup_store(a30, smem.result + 8 * 64 + c + 0, 64);
    simdgroup_store(a31, smem.result + 8 * 64 + c + 8, 64);
    simdgroup_store(a32, smem.result + 8 * 64 + c + 16, 64);
    simdgroup_store(a33, smem.result + 8 * 64 + c + 24, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < 512; j += 64) {
        uint col = j & 31u;
        uint rloc = j >> 5u;
        uint out_row = m + 16 + rloc;
        if (n + col < ff && out_row < s.rows) {
            float g = smem.result[rloc * 64 + col];
            float u = smem.result[rloc * 64 + col + 32];
            y[out_row * ff + n + col] = half((g / (1.f + exp(-g))) * u);
        }
    }
}

kernel void matmul_64x64_f16(device const half *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                             device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                             device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup union { half tiles[128 * 40]; float result[64 * 64]; } smem;
    matmul_64x64_impl<16, simdgroup_float8x8, float>(x, w, ab, bias, y, s, smem.tiles, smem.tiles + 64 * 40, smem.result, group, tid);
}

// 32-lane coalesced Q4 matvec (2 uchar4 / iter = 16 elements/lane = 256B coalesced burst,
// 1 affine load per 16 elements). 2 rows per SIMD group, 4 rows per 64-thread TG.
kernel void q4_mv_2r(device const half4 *x [[buffer(0)]], device const uchar4 *w [[buffer(1)]],
                     device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                     device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                     uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.x * 4 + (tid / 32) * 2, lane = tid % 32;
    uint stride = s.k / 8;
    float2 sums = 0;
    uint xbase = group.y * (s.k / 4);
    for (uint i = lane * 2; i < stride; i += 64) {
        uint j = xbase + i * 2;
        half4 a0 = x[j], b0 = x[j + 1], a1 = x[j + 2], b1 = x[j + 3];
        float4 lo0 = float4(half4(a0.xz, b0.xz));
        float4 hi0 = float4(half4(a0.yw, b0.yw));
        float4 lo1 = float4(half4(a1.xz, b1.xz));
        float4 hi1 = float4(half4(a1.yw, b1.yw));
        float total = dot(lo0 + hi0 + lo1 + hi1, float4(1));
        hi0 *= 0.0625f;
        hi1 *= 0.0625f;
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
            uint index = (row + r) * stride + i;
            float2 affine = float2(ab[index >> 3u]);
            uchar4 q0 = w[index];
            uchar4 q1 = w[index + 1];
            float v = dot(lo0, float4(q0 & 15)) + dot(hi0, float4(q0 & 240))
                    + dot(lo1, float4(q1 & 15)) + dot(hi1, float4(q1 & 240));
            sums[r] += v * affine.x + total * affine.y;
        }
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        if (s.bits & 256u)
            sums += *(device const float2 *)(bias + row);
        *(device half2 *)(y + group.y * s.n + row) = half2(sums);
    }
}

// 32-lane coalesced Q4 matvec (2 uchar4 / iter): 4 rows per SIMD group, 8 rows per 64-thread TG.
kernel void q4_mv(device const half4 *x [[buffer(0)]], device const uchar4 *w [[buffer(1)]],
                  device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                  device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                  uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.x * 8 + (tid / 32) * 4, lane = tid % 32;
    uint stride = s.k / 8;
    float4 sums = 0;
    uint xbase = group.y * (s.k / 4);
    for (uint i = lane * 2; i < stride; i += 64) {
        uint j = xbase + i * 2;
        half4 a0 = x[j], b0 = x[j + 1], a1 = x[j + 2], b1 = x[j + 3];
        float4 lo0 = float4(half4(a0.xz, b0.xz));
        float4 hi0 = float4(half4(a0.yw, b0.yw));
        float4 lo1 = float4(half4(a1.xz, b1.xz));
        float4 hi1 = float4(half4(a1.yw, b1.yw));
        float total = dot(lo0 + hi0 + lo1 + hi1, float4(1));
        hi0 *= 0.0625f;
        hi1 *= 0.0625f;
#pragma unroll
        for (uint r = 0; r < 4; ++r) {
            uint index = (row + r) * stride + i;
            float2 affine = float2(ab[index >> 3u]);
            uchar4 q0 = w[index];
            uchar4 q1 = w[index + 1];
            float v = dot(lo0, float4(q0 & 15)) + dot(hi0, float4(q0 & 240))
                    + dot(lo1, float4(q1 & 15)) + dot(hi1, float4(q1 & 240));
            sums[r] += v * affine.x + total * affine.y;
        }
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        if (s.bits & 256u)
            sums += *(device const float4 *)(bias + row);
        *(device half4 *)(y + group.y * s.n + row) = half4(sums);
    }
}

// Fused 32-lane coalesced Q4 gate+up projection + SwiGLU for single-token decode (rows == 1).
// Each SIMD group computes 2 (gate, up) pairs = 4 rows -> 4 outputs per 64-thread TG.
kernel void q4_mv_swiglu(device const half4 *x [[buffer(0)]], device const uchar4 *w [[buffer(1)]],
                         device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                         device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 4 + (tid / 32) * 2, lane = tid % 32;
    uint ff = s.n;
    uint stride = s.k / 8;
    float4 sums = 0; // (g0, g1, u0, u1)
    uint rows[4] = {row, row + 1, row + ff, row + ff + 1};
    for (uint i = lane * 2; i < stride; i += 64) {
        uint j = i * 2;
        half4 a0 = x[j], b0 = x[j + 1], a1 = x[j + 2], b1 = x[j + 3];
        float4 lo0 = float4(half4(a0.xz, b0.xz));
        float4 hi0 = float4(half4(a0.yw, b0.yw));
        float4 lo1 = float4(half4(a1.xz, b1.xz));
        float4 hi1 = float4(half4(a1.yw, b1.yw));
        float total = dot(lo0 + hi0 + lo1 + hi1, float4(1));
        hi0 *= 0.0625f;
        hi1 *= 0.0625f;
#pragma unroll
        for (uint r = 0; r < 4; ++r) {
            uint index = rows[r] * stride + i;
            float2 affine = float2(ab[index >> 3u]);
            uchar4 q0 = w[index];
            uchar4 q1 = w[index + 1];
            float v = dot(lo0, float4(q0 & 15)) + dot(hi0, float4(q0 & 240))
                    + dot(lo1, float4(q1 & 15)) + dot(hi1, float4(q1 & 240));
            sums[r] += v * affine.x + total * affine.y;
        }
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        float2 g = sums.xy;
        float2 u = sums.zw;
        *(device half2 *)(y + row) = half2((g / (1.f + exp(-g))) * u);
    }
}

// Small-M batched Q8 GEMV (2 <= rows <= 4): reads weights ONCE and reuses across all rows.
// Ideal for Vocos up_proj (2-4 frames x 640 -> 5120) without 32x64 MMA padding waste.
kernel void q8_mv_small_m(device const half4 *x [[buffer(0)]], device const uchar4 *w [[buffer(1)]],
                          device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                          device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                          uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 4 + (tid / 32) * 2, lane = tid % 32;
    uint stride = s.k / 4;
    uint m = s.rows;
    float4 acc0 = 0, acc1 = 0; // up to 4 input rows for outputs (row, row + 1)
    for (uint i = lane; i < stride; i += 32) {
        uint idx0 = row * stride + i;
        uint idx1 = (row + 1) * stride + i;
        float2 aff0 = float2(ab[idx0 / 16]);
        float2 aff1 = float2(ab[idx1 / 16]);
        float4 w0 = float4(w[idx0]) * aff0.x + aff0.y;
        float4 w1 = float4(w[idx1]) * aff1.x + aff1.y;
        float4 x0 = float4(x[i]);
        acc0.x += dot(x0, w0); acc1.x += dot(x0, w1);
        float4 x1 = float4(x[stride + i]);
        acc0.y += dot(x1, w0); acc1.y += dot(x1, w1);
        if (m > 2) {
            float4 x2 = float4(x[2 * stride + i]);
            acc0.z += dot(x2, w0); acc1.z += dot(x2, w1);
        }
        if (m > 3) {
            float4 x3 = float4(x[3 * stride + i]);
            acc0.w += dot(x3, w0); acc1.w += dot(x3, w1);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        float b0 = (s.bits & 256u) ? bias[row] : 0.f;
        float b1 = (s.bits & 256u) ? bias[row + 1] : 0.f;
        *(device half2 *)(y + 0 * s.n + row) = half2(acc0.x + b0, acc1.x + b1);
        *(device half2 *)(y + 1 * s.n + row) = half2(acc0.y + b0, acc1.y + b1);
        if (m > 2)
            *(device half2 *)(y + 2 * s.n + row) = half2(acc0.z + b0, acc1.z + b1);
        if (m > 3)
            *(device half2 *)(y + 3 * s.n + row) = half2(acc0.w + b0, acc1.w + b1);
    }
}

// Vectorized 8B/lane (uint2) Q8 matvec with dual-row prefetch: 2 rows/SG, 4 SGs/TG = 128 threads (8 rows/TG).
// 100% lane utilization across k in {640, 1024, 1920, 3072}, low register pressure, back-to-back row loads!
kernel void q8_mv_2r(device const half4 *x [[buffer(0)]], device const uint2 *w [[buffer(1)]],
                     device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                     device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                     uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.x * 8 + (tid >> 5u) * 2, lane = tid & 31u;
    uint k8 = s.k >> 3u;
    uint ng = s.k >> 6u;
    float2 sums = 0;
    uint xbase = group.y * (s.k >> 2u);
    for (uint i = lane; i < k8; i += 32) {
        uint xidx = xbase + (i << 1u);
        float4 x0 = float4(x[xidx + 0]);
        float4 x1 = float4(x[xidx + 1]);
        float total = dot(x0 + x1, float4(1));
        uint g = i >> 3u;
        uint2 qw0 = w[(row + 0) * k8 + i];
        uint2 qw1 = w[(row + 1) * k8 + i];
        float2 a0 = float2(ab[(row + 0) * ng + g]);
        float2 a1 = float2(ab[(row + 1) * ng + g]);
        float v0 = dot(x0, float4(as_type<uchar4>(qw0.x))) + dot(x1, float4(as_type<uchar4>(qw0.y)));
        float v1 = dot(x0, float4(as_type<uchar4>(qw1.x))) + dot(x1, float4(as_type<uchar4>(qw1.y)));
        sums.x += v0 * a0.x + total * a0.y;
        sums.y += v1 * a1.x + total * a1.y;
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        if (s.bits & 256u)
            sums += *(device const float2 *)(bias + row);
        *(device half2 *)(y + group.y * s.n + row) = half2(sums);
    }
}

// Vectorized 16B/lane (uint4) Q8 matvec with dual-row prefetch for large K (K >= 1920, e.g. down K=3072):
// Halves K-loop iterations and affine loads vs 8B/lane! 2 rows/SG, 4 SGs/TG = 128 threads (8 rows/TG).
kernel void q8_mv_2r_16b(device const half4 *x [[buffer(0)]], device const uint4 *w [[buffer(1)]],
                         device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                         device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                         uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.x * 8 + (tid >> 5u) * 2, lane = tid & 31u;
    uint k16 = s.k >> 4u;
    uint ng = s.k >> 6u;
    float2 sums = 0;
    uint xbase = group.y * (s.k >> 2u);
    for (uint i = lane; i < k16; i += 32) {
        uint xidx = xbase + (i << 2u);
        float4 x0 = float4(x[xidx + 0]);
        float4 x1 = float4(x[xidx + 1]);
        float4 x2 = float4(x[xidx + 2]);
        float4 x3 = float4(x[xidx + 3]);
        float total = dot(x0 + x1 + x2 + x3, float4(1));
        uint g = i >> 2u;
        uint4 qw0 = w[(row + 0) * k16 + i];
        uint4 qw1 = w[(row + 1) * k16 + i];
        float2 a0 = float2(ab[(row + 0) * ng + g]);
        float2 a1 = float2(ab[(row + 1) * ng + g]);
        float v0 = dot(x0, float4(as_type<uchar4>(qw0.x))) + dot(x1, float4(as_type<uchar4>(qw0.y)))
                 + dot(x2, float4(as_type<uchar4>(qw0.z))) + dot(x3, float4(as_type<uchar4>(qw0.w)));
        float v1 = dot(x0, float4(as_type<uchar4>(qw1.x))) + dot(x1, float4(as_type<uchar4>(qw1.y)))
                 + dot(x2, float4(as_type<uchar4>(qw1.z))) + dot(x3, float4(as_type<uchar4>(qw1.w)));
        sums.x += v0 * a0.x + total * a0.y;
        sums.y += v1 * a1.x + total * a1.y;
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        if (s.bits & 256u)
            sums += *(device const float2 *)(bias + row);
        *(device half2 *)(y + group.y * s.n + row) = half2(sums);
    }
}

// Vectorized 8B/lane (uint2) Q8 matvec: 1 row/SG, 4 SGs/TG = 128 threads (4 rows/TG).
kernel void q8_mv_1r(device const half4 *x [[buffer(0)]], device const uint2 *w [[buffer(1)]],
                     device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                     device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                     uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.x * 4 + (tid >> 5u), lane = tid & 31u;
    uint k8 = s.k >> 3u;
    uint ng = s.k >> 6u;
    float sum = 0;
    uint xbase = group.y * (s.k >> 2u);
    device const uint2 *wr = w + row * k8;
    device const half2 *abr = ab + row * ng;
    for (uint i = lane; i < k8; i += 32) {
        uint xidx = xbase + (i << 1u);
        float4 x0 = float4(x[xidx + 0]);
        float4 x1 = float4(x[xidx + 1]);
        float total = dot(x0 + x1, float4(1));
        uint2 qw = wr[i];
        float2 aff = float2(abr[i >> 3u]);
        float v = dot(x0, float4(as_type<uchar4>(qw.x))) + dot(x1, float4(as_type<uchar4>(qw.y)));
        sum += v * aff.x + total * aff.y;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        if (s.bits & 256u)
            sum += bias[row];
        y[group.y * s.n + row] = half(sum);
    }
}

// Vectorized 8B/lane (uint2) Q8 gate+up + SwiGLU for single-token decode (rows == 1).
kernel void q8_mv_swiglu(device const half4 *x [[buffer(0)]], device const uint2 *w [[buffer(1)]],
                         device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                         device half *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 8 + (tid >> 5u) * 2, lane = tid & 31u;
    uint ff = s.n;
    uint k8 = s.k >> 3u;
    uint ng = s.k >> 6u;
    float4 sums = 0;
    for (uint i = lane; i < k8; i += 32) {
        uint xidx = i << 1u;
        float4 x0 = float4(x[xidx + 0]);
        float4 x1 = float4(x[xidx + 1]);
        float total = dot(x0 + x1, float4(1));
        uint g = i >> 3u;
        uint2 q0 = w[(row + 0) * k8 + i];
        uint2 q1 = w[(row + 1) * k8 + i];
        uint2 q2 = w[(row + ff + 0) * k8 + i];
        uint2 q3 = w[(row + ff + 1) * k8 + i];
        float2 a0 = float2(ab[(row + 0) * ng + g]);
        float2 a1 = float2(ab[(row + 1) * ng + g]);
        float2 a2 = float2(ab[(row + ff + 0) * ng + g]);
        float2 a3 = float2(ab[(row + ff + 1) * ng + g]);
        sums.x += (dot(x0, float4(as_type<uchar4>(q0.x))) + dot(x1, float4(as_type<uchar4>(q0.y)))) * a0.x + total * a0.y;
        sums.y += (dot(x0, float4(as_type<uchar4>(q1.x))) + dot(x1, float4(as_type<uchar4>(q1.y)))) * a1.x + total * a1.y;
        sums.z += (dot(x0, float4(as_type<uchar4>(q2.x))) + dot(x1, float4(as_type<uchar4>(q2.y)))) * a2.x + total * a2.y;
        sums.w += (dot(x0, float4(as_type<uchar4>(q3.x))) + dot(x1, float4(as_type<uchar4>(q3.y)))) * a3.x + total * a3.y;
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        float2 g = sums.xy;
        float2 u = sums.zw;
        *(device half2 *)(y + row) = half2((g / (1.f + exp(-g))) * u);
    }
}

// Helper: fused post-norm residual update + RMSNorm into threadgroup half4 x_norm[256] (2 KB).
// Called by 256 threads (8 SGs) -> 1 half4/thread for d=1024 and d=640 (halves redundant TGs on both models!).
inline void load_rms_norm(device const half4 *x_in, device const half4 *delta,
                          device const float4 *post, device const float4 *weight,
                          device half4 *x_out, threadgroup half4 *x_norm,
                          threadgroup float *partial1, threadgroup float *partial2,
                          uint d, uint nthreads, bool has_res, bool write_x, uint tid) {
    uint d4 = d >> 2u;
    uint lane = tid & 31u, sg = tid >> 5u, nsg = nthreads >> 5u;
    bool active = tid < d4;
    bool has1 = (nthreads == 128u) && ((tid + 128u) < d4);
    float4 u0 = active ? float4((has_res ? delta : x_in)[tid]) : float4(0.f);
    float4 u1 = has1 ? float4((has_res ? delta : x_in)[tid + 128u]) : float4(0.f);
    float ss = simd_sum(dot(u0, u0) + (has1 ? dot(u1, u1) : 0.f));
    if (lane == 0)
        partial1[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    for (uint i = 0; i < nsg; ++i)
        total += partial1[i];
    float inv = rsqrt(total / float(d) + 1e-6f);
    if (has_res) {
        if (active) {
            half4 a0 = x_in[tid] + half4(u0 * inv * post[tid]);
            if (write_x)
                x_out[tid] = a0;
            u0 = float4(a0);
        }
        if (has1) {
            half4 a1 = x_in[tid + 128u] + half4(u1 * inv * post[tid + 128u]);
            if (write_x)
                x_out[tid + 128u] = a1;
            u1 = float4(a1);
        }
        ss = simd_sum(dot(u0, u0) + (has1 ? dot(u1, u1) : 0.f));
        if (lane == 0)
            partial2[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = 0.f;
        for (uint i = 0; i < nsg; ++i)
            total += partial2[i];
        inv = rsqrt(total / float(d) + 1e-6f);
    }
    if (active)
        x_norm[tid] = half4(u0 * inv * weight[tid]);
    if (has1)
        x_norm[tid + 128u] = half4(u1 * inv * weight[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fused RMSNorm (+ optional residual update) + 8B/lane quad-prefetch Q8 matvec (4 rows/SG).
// Dispatched with 256 threads (32 rows/TG: exact 80 TGs = 5/core for Flagship qkv, 48 TGs = 3/core for Mini!)
// or 128 threads (16 rows/TG) when n is only a multiple of 16. Halves redundant RMSNorm TGs & x_norm loads!
kernel void q8_mv_rms_2r(device const half4 *x_in [[buffer(0)]], device const half4 *delta [[buffer(1)]],
                         device const float4 *post [[buffer(2)]], device const float4 *norm_w [[buffer(3)]],
                         device half4 *x_out [[buffer(4)]], device const uint2 *w [[buffer(5)]],
                         device const half2 *ab [[buffer(6)]], device half *y [[buffer(7)]],
                         constant Shape &s [[buffer(10)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint nthreads [[threads_per_threadgroup]]) {
    threadgroup half4 x_norm[256];
    threadgroup float partial1[8], partial2[8];
    load_rms_norm(x_in, delta, post, norm_w, x_out, x_norm, partial1, partial2,
                  s.k, nthreads, (s.bits & 1u) != 0u, group == 0, tid);
    uint rows_per_tg = (nthreads >> 5u) * 4u;
    uint row = group * rows_per_tg + (tid >> 5u) * 4u, lane = tid & 31u;
    uint k8 = s.k >> 3u;
    uint ng = s.k >> 6u;
    float4 sums = 0;
    for (uint i = lane; i < k8; i += 32) {
        uint xidx = i << 1u;
        float4 x0 = float4(x_norm[xidx + 0]);
        float4 x1 = float4(x_norm[xidx + 1]);
        float total = dot(x0 + x1, float4(1));
        uint g = i >> 3u;
        uint2 q0 = w[(row + 0) * k8 + i];
        uint2 q1 = w[(row + 1) * k8 + i];
        uint2 q2 = w[(row + 2) * k8 + i];
        uint2 q3 = w[(row + 3) * k8 + i];
        float2 a0 = float2(ab[(row + 0) * ng + g]);
        float2 a1 = float2(ab[(row + 1) * ng + g]);
        float2 a2 = float2(ab[(row + 2) * ng + g]);
        float2 a3 = float2(ab[(row + 3) * ng + g]);
        sums.x += (dot(x0, float4(as_type<uchar4>(q0.x))) + dot(x1, float4(as_type<uchar4>(q0.y)))) * a0.x + total * a0.y;
        sums.y += (dot(x0, float4(as_type<uchar4>(q1.x))) + dot(x1, float4(as_type<uchar4>(q1.y)))) * a1.x + total * a1.y;
        sums.z += (dot(x0, float4(as_type<uchar4>(q2.x))) + dot(x1, float4(as_type<uchar4>(q2.y)))) * a2.x + total * a2.y;
        sums.w += (dot(x0, float4(as_type<uchar4>(q3.x))) + dot(x1, float4(as_type<uchar4>(q3.y)))) * a3.x + total * a3.y;
    }
    sums = simd_sum(sums);
    if (lane == 0)
        *(device half4 *)(y + row) = half4(sums);
}

// Fused RMSNorm (+ residual update) + 8B/lane quad-prefetch Q8 gate+up + SwiGLU (2 pairs/SG).
// Dispatched with 256 threads (16 outputs/TG, exact 192 TGs = 12/core for Flagship!) or 128 threads (8 outputs/TG for Mini).
kernel void q8_mv_swiglu_rms(device const half4 *x_in [[buffer(0)]], device const half4 *delta [[buffer(1)]],
                             device const float4 *post [[buffer(2)]], device const float4 *norm_w [[buffer(3)]],
                             device half4 *x_out [[buffer(4)]], device const uint2 *w [[buffer(5)]],
                             device const half2 *ab [[buffer(6)]], device half *y [[buffer(7)]],
                             constant Shape &s [[buffer(10)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint nthreads [[threads_per_threadgroup]]) {
    threadgroup half4 x_norm[256];
    threadgroup float partial1[8], partial2[8];
    load_rms_norm(x_in, delta, post, norm_w, x_out, x_norm, partial1, partial2,
                  s.k, nthreads, true, group == 0, tid);
    uint outs_per_tg = (nthreads >> 5u) * 2u;
    uint row = group * outs_per_tg + (tid >> 5u) * 2u, lane = tid & 31u;
    uint ff = s.n;
    uint k8 = s.k >> 3u;
    uint ng = s.k >> 6u;
    float4 sums = 0; // (g0, g1, u0, u1)
    for (uint i = lane; i < k8; i += 32) {
        uint xidx = i << 1u;
        float4 x0 = float4(x_norm[xidx + 0]);
        float4 x1 = float4(x_norm[xidx + 1]);
        float total = dot(x0 + x1, float4(1));
        uint g = i >> 3u;
        uint2 q0 = w[(row + 0) * k8 + i];
        uint2 q1 = w[(row + 1) * k8 + i];
        uint2 q2 = w[(row + ff + 0) * k8 + i];
        uint2 q3 = w[(row + ff + 1) * k8 + i];
        float2 a0 = float2(ab[(row + 0) * ng + g]);
        float2 a1 = float2(ab[(row + 1) * ng + g]);
        float2 a2 = float2(ab[(row + ff + 0) * ng + g]);
        float2 a3 = float2(ab[(row + ff + 1) * ng + g]);
        sums.x += (dot(x0, float4(as_type<uchar4>(q0.x))) + dot(x1, float4(as_type<uchar4>(q0.y)))) * a0.x + total * a0.y;
        sums.y += (dot(x0, float4(as_type<uchar4>(q1.x))) + dot(x1, float4(as_type<uchar4>(q1.y)))) * a1.x + total * a1.y;
        sums.z += (dot(x0, float4(as_type<uchar4>(q2.x))) + dot(x1, float4(as_type<uchar4>(q2.y)))) * a2.x + total * a2.y;
        sums.w += (dot(x0, float4(as_type<uchar4>(q3.x))) + dot(x1, float4(as_type<uchar4>(q3.y)))) * a3.x + total * a3.y;
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        float2 g = sums.xy;
        float2 u = sums.zw;
        *(device half2 *)(y + row) = half2((g / (1.f + exp(-g))) * u);
    }
}

// Dense FP16-weight / FP32-compute FlowNet matvec: 4 rows per SIMD group, optional fused SiLU.
kernel void flow_mv_f16(device const float4 *x [[buffer(0)]], device const half4 *w [[buffer(1)]],
                        device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
                        constant Shape &s [[buffer(10)]],
                        uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 8 + (tid / 32) * 4, lane = tid % 32;
    if (row >= s.n)
        return;
    uint k4 = s.k / 4;
    uint xoff = s.rows * 8;
    float4 sums = 0;
    for (uint k = lane; k < k4; k += 32) {
        float4 xv = x[xoff + k];
        sums.x += dot(xv, float4(w[(row + 0) * k4 + k]));
        sums.y += dot(xv, float4(w[(row + 1) * k4 + k]));
        sums.z += dot(xv, float4(w[(row + 2) * k4 + k]));
        sums.w += dot(xv, float4(w[(row + 3) * k4 + k]));
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        sums += *(device const float4 *)(bias + row);
        if (s.bits & 1u)
            sums = sums / (1.f + exp(-sums));
        *(device float4 *)(y + row) = sums;
    }
}

// Dense FP16-weight / FP32-compute FlowNet matvec: 2 rows per SIMD group, 4 SIMD groups per TG (ada 15360x768).
kernel void flow_mv_f16_2r(device const float4 *x [[buffer(0)]], device const half4 *w [[buffer(1)]],
                           device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
                           constant Shape &s [[buffer(10)]],
                           uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 8 + (tid / 32) * 2, lane = tid % 32;
    if (row >= s.n)
        return;
    uint k4 = s.k / 4;
    uint xoff = s.rows * 8;
    float2 sums = 0;
    for (uint k = lane; k < k4; k += 32) {
        float4 xv = x[xoff + k];
        sums.x += dot(xv, float4(w[(row + 0) * k4 + k]));
        sums.y += dot(xv, float4(w[(row + 1) * k4 + k]));
    }
    sums = simd_sum(sums);
    if (lane == 0) {
        sums += *(device const float2 *)(bias + row);
        if (s.bits & 1u)
            sums = sums / (1.f + exp(-sums));
        *(device float2 *)(y + row) = sums;
    }
}

// Small-K (k == 32) dense FP32 FlowNet input projection: 8 lanes per row, 16 rows per TG.
kernel void flow_input_f32(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                           device const float *bias [[buffer(2)]], device float *y [[buffer(3)]],
                           constant Shape &s [[buffer(10)]],
                           uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint sub = tid / 8, lane = tid % 8;
    uint row = group * 16 + sub;
    if (row >= s.n)
        return;
    float v = dot(x[s.rows * 8 + lane], w[row * 8 + lane]);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if (lane == 0)
        y[row] = v + bias[row];
}

// Q8/generic FlowNet matvec (used when --q8-flow is enabled or for fallback shapes).
kernel void flow_mv(device const float4 *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                    device const half2 *ab [[buffer(2)]], device const float *bias [[buffer(3)]],
                    device float *y [[buffer(4)]], constant Shape &s [[buffer(10)]],
                    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint row = group * 4 + tid / 32, lane = tid % 32;
    if (row >= s.n)
        return;
    uint bits = s.bits & 255u;
    float sum = 0;
    for (uint k = lane * 4; k < s.k; k += 128) {
        uint i = row * s.k + k;
        float4 weight =
            bits == 32 ? *(device const float4 *)(w + i * 4) : float4(unpack4(w, ab, i, bits));
        sum += dot(weight, x[s.rows * 8 + k / 4]);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        float v = sum + bias[row];
        if (s.bits & 256u)
            v = v / (1.f + exp(-v));
        y[row] = v;
    }
}
