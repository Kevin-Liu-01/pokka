#include "common.cuh"

// Generic 1-warp-per-output fallback matvec (any bits: 4, 8, 16; optional bias bit 256).
extern "C" __global__ void project(
    const half4 *__restrict__ x,
    const uint8_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k,
    uint32_t n,
    uint32_t rows,
    uint32_t packed_bits) {
    uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5u);
    if (row >= n) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t bits = packed_bits & 255u;
    uint32_t xbase = blockIdx.y * (k >> 2u);
    float sum = 0.0f;
    for (uint32_t kk = lane * 8u; kk < k; kk += 256u) {
        uint32_t i = row * k + kk;
        sum += dot4(half4_to_float4(x[xbase + (kk >> 2u)]), half4_to_float4(unpack4_half4(w, ab, i, bits)));
        sum += dot4(half4_to_float4(x[xbase + (kk >> 2u) + 1u]), half4_to_float4(unpack4_half4(w, ab, i + 4u, bits)));
    }
    sum = warp_sum(sum);
    if (lane == 0u) {
        if (packed_bits & 256u) sum += __ldg(bias + row);
        y[blockIdx.y * n + row] = __float2half_rn(sum);
    }
}

// ============================================================================
// Tensor Core (WMMA 16x16x16 FP16->FP32) Tiled GEMMs for Prefill & Vocos
// ============================================================================

template <uint32_t BITS>
static __device__ __forceinline__ void matmul_32x64_impl(
    const __half *__restrict__ x,
    const uint8_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t rows,
    uint32_t packed_bits) {
    constexpr uint32_t KS = 40u; // BK=32 + 8 pad (80 bytes, 16-byte aligned)
    __shared__ union {
        __half tiles[96u * KS]; // x[32*KS] + w[64*KS] = 7.68 KB
        float result[32u * 64u]; // 8 KB
    } smem;
    __half *x_tile = smem.tiles;
    __half *w_tile = smem.tiles + 32u * KS;

    uint32_t tid = threadIdx.x;
    uint32_t m = blockIdx.y * 32u;
    uint32_t n = blockIdx.x * 64u;
    uint32_t warp = tid >> 5u;
    uint32_t r = (warp >> 1u) * 16u;
    uint32_t c = (warp & 1u) * 32u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> a0, a1;
    wmma::fill_fragment(a0, 0.0f);
    wmma::fill_fragment(a1, 0.0f);

    uint32_t xr = tid >> 2u, xc = (tid & 3u) * 8u;
    uint32_t wr = tid >> 1u, wc = (tid & 1u) * 16u;
    bool x_valid = (m + xr) < rows;
    bool w_valid = (n + wr) < n_dim;

    for (uint32_t k = 0u; k < k_dim; k += 32u) {
        half4 *xd = reinterpret_cast<half4 *>(x_tile + xr * KS + xc);
        if (x_valid) {
            const uint4 *xs = reinterpret_cast<const uint4 *>(x + (size_t)(m + xr) * k_dim + k + xc);
            *reinterpret_cast<uint4 *>(xd) = __ldg(xs);
        } else {
            xd[0] = make_half4_zero();
            xd[1] = make_half4_zero();
        }
        half4 *wd = reinterpret_cast<half4 *>(w_tile + wr * KS + wc);
        if (w_valid) {
            load_w16_smem(w, ab, (size_t)(n + wr) * k_dim + k + wc, BITS, wd);
        } else {
            wd[0] = make_half4_zero();
            wd[1] = make_half4_zero();
            wd[2] = make_half4_zero();
            wd[3] = make_half4_zero();
        }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> xf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> w0, w1;
            wmma::load_matrix_sync(xf, x_tile + r * KS + j, KS);
            wmma::load_matrix_sync(w0, w_tile + (c + 0u) * KS + j, KS);
            wmma::load_matrix_sync(w1, w_tile + (c + 16u) * KS + j, KS);
            wmma::mma_sync(a0, xf, w0, a0);
            wmma::mma_sync(a1, xf, w1, a1);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(smem.result + r * 64u + c + 0u, a0, 64u, wmma::mem_row_major);
    wmma::store_matrix_sync(smem.result + r * 64u + c + 16u, a1, 64u, wmma::mem_row_major);
    __syncthreads();

    bool has_bias = (packed_bits & 256u) != 0u;
    for (uint32_t j = tid; j < 2048u; j += 128u) {
        uint32_t col = n + (j & 63u);
        uint32_t out_row = m + (j >> 6u);
        if (col < n_dim && out_row < rows) {
            float v = smem.result[j] + (has_bias ? __ldg(bias + col) : 0.0f);
            y[(size_t)out_row * n_dim + col] = __float2half_rn(v);
        }
    }
}

extern "C" __global__ void matmul_32x64_q4(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t rows, uint32_t bits) {
    matmul_32x64_impl<4u>(x, w, ab, bias, y, k, n, rows, bits);
}

extern "C" __global__ void matmul_32x64_q8(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t rows, uint32_t bits) {
    matmul_32x64_impl<8u>(x, w, ab, bias, y, k, n, rows, bits);
}

extern "C" __global__ void matmul_32x64_f16(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t rows, uint32_t bits) {
    matmul_32x64_impl<16u>(x, w, ab, bias, y, k, n, rows, bits);
}

// High-throughput 64x64 WMMA GEMM: 4 warps (128 threads), each computing 32x32 via 2x2 WMMA.
template <uint32_t BITS>
static __device__ __forceinline__ void matmul_64x64_impl(
    const __half *__restrict__ x,
    const uint8_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t rows,
    uint32_t packed_bits) {
    constexpr uint32_t KS = 40u;
    __shared__ union {
        __half tiles[128u * KS]; // x[64*KS] + w[64*KS] = 10.24 KB
        float result[32u * 64u]; // 8 KB (2-pass epilogue)
    } smem;
    __half *x_tile = smem.tiles;
    __half *w_tile = smem.tiles + 64u * KS;

    uint32_t tid = threadIdx.x;
    uint32_t m = blockIdx.y * 64u;
    uint32_t n = blockIdx.x * 64u;
    uint32_t warp = tid >> 5u;
    uint32_t r = (warp >> 1u) * 32u;
    uint32_t c = (warp & 1u) * 32u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> a00, a01, a10, a11;
    wmma::fill_fragment(a00, 0.0f);
    wmma::fill_fragment(a01, 0.0f);
    wmma::fill_fragment(a10, 0.0f);
    wmma::fill_fragment(a11, 0.0f);

    uint32_t tr = tid >> 1u, tc = (tid & 1u) * 16u;
    bool x_valid = (m + tr) < rows;
    bool w_valid = (n + tr) < n_dim;

    for (uint32_t k = 0u; k < k_dim; k += 32u) {
        half4 *xd = reinterpret_cast<half4 *>(x_tile + tr * KS + tc);
        if (x_valid) {
            const uint4 *xs = reinterpret_cast<const uint4 *>(x + (size_t)(m + tr) * k_dim + k + tc);
            uint4 *xd4 = reinterpret_cast<uint4 *>(xd);
            xd4[0] = __ldg(xs + 0);
            xd4[1] = __ldg(xs + 1);
        } else {
            xd[0] = make_half4_zero();
            xd[1] = make_half4_zero();
            xd[2] = make_half4_zero();
            xd[3] = make_half4_zero();
        }
        half4 *wd = reinterpret_cast<half4 *>(w_tile + tr * KS + tc);
        if (w_valid) {
            load_w16_smem(w, ab, (size_t)(n + tr) * k_dim + k + tc, BITS, wd);
        } else {
            wd[0] = make_half4_zero();
            wd[1] = make_half4_zero();
            wd[2] = make_half4_zero();
            wd[3] = make_half4_zero();
        }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> x0, x1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> w0, w1;
            wmma::load_matrix_sync(x0, x_tile + (r + 0u) * KS + j, KS);
            wmma::load_matrix_sync(x1, x_tile + (r + 16u) * KS + j, KS);
            wmma::load_matrix_sync(w0, w_tile + (c + 0u) * KS + j, KS);
            wmma::load_matrix_sync(w1, w_tile + (c + 16u) * KS + j, KS);
            wmma::mma_sync(a00, x0, w0, a00);
            wmma::mma_sync(a01, x0, w1, a01);
            wmma::mma_sync(a10, x1, w0, a10);
            wmma::mma_sync(a11, x1, w1, a11);
        }
        __syncthreads();
    }

    bool has_bias = (packed_bits & 256u) != 0u;
    uint32_t rh = (warp >> 1u) * 16u;
    // Pass 1: upper 16 rows of each warp (rows 0..15 and 32..47)
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 0u, a00, 64u, wmma::mem_row_major);
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 16u, a01, 64u, wmma::mem_row_major);
    __syncthreads();
    for (uint32_t j = tid; j < 2048u; j += 128u) {
        uint32_t col = n + (j & 63u);
        uint32_t rloc = j >> 6u;
        uint32_t out_row = m + ((rloc < 16u) ? rloc : (rloc + 16u));
        if (col < n_dim && out_row < rows) {
            float v = smem.result[j] + (has_bias ? __ldg(bias + col) : 0.0f);
            y[(size_t)out_row * n_dim + col] = __float2half_rn(v);
        }
    }
    __syncthreads();
    // Pass 2: lower 16 rows of each warp (rows 16..31 and 48..63)
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 0u, a10, 64u, wmma::mem_row_major);
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 16u, a11, 64u, wmma::mem_row_major);
    __syncthreads();
    for (uint32_t j = tid; j < 2048u; j += 128u) {
        uint32_t col = n + (j & 63u);
        uint32_t rloc = j >> 6u;
        uint32_t out_row = m + ((rloc < 16u) ? (rloc + 16u) : (rloc + 32u));
        if (col < n_dim && out_row < rows) {
            float v = smem.result[j] + (has_bias ? __ldg(bias + col) : 0.0f);
            y[(size_t)out_row * n_dim + col] = __float2half_rn(v);
        }
    }
}

extern "C" __global__ void matmul_64x64_q4(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t rows, uint32_t bits) {
    matmul_64x64_impl<4u>(x, w, ab, bias, y, k, n, rows, bits);
}

extern "C" __global__ void matmul_64x64_q8(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t rows, uint32_t bits) {
    matmul_64x64_impl<8u>(x, w, ab, bias, y, k, n, rows, bits);
}

extern "C" __global__ void matmul_64x64_f16(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t rows, uint32_t bits) {
    matmul_64x64_impl<16u>(x, w, ab, bias, y, k, n, rows, bits);
}

// Fused 64x32 Q8 prefill gate+up + SwiGLU (4 warps = 128 threads, 2x2 WMMA).
extern "C" __global__ void matmul_64x32_q8_swiglu(
    const __half *__restrict__ x,
    const uint8_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t ff,
    uint32_t rows) {
    constexpr uint32_t KS = 40u;
    __shared__ union {
        __half tiles[128u * KS]; // x[64*KS] + w_gate[32*KS] + w_up[32*KS]
        float result[32u * 64u]; // [0..32]=gate, [32..64]=up
    } smem;
    __half *x_tile = smem.tiles;
    __half *w_tile = smem.tiles + 64u * KS;

    uint32_t tid = threadIdx.x;
    uint32_t m = blockIdx.y * 64u;
    uint32_t n = blockIdx.x * 32u;
    uint32_t warp = tid >> 5u;
    uint32_t r = (warp >> 1u) * 32u;
    uint32_t c = (warp & 1u) * 32u; // warps 0,2 -> gate (c=0), warps 1,3 -> up (c=32)

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> a00, a01, a10, a11;
    wmma::fill_fragment(a00, 0.0f);
    wmma::fill_fragment(a01, 0.0f);
    wmma::fill_fragment(a10, 0.0f);
    wmma::fill_fragment(a11, 0.0f);

    uint32_t tr = tid >> 1u, tc = (tid & 1u) * 16u;
    uint32_t w_row = (tr < 32u) ? (n + tr) : (n + ff + (tr - 32u));
    bool x_valid = (m + tr) < rows;
    bool w_valid = ((tr < 32u) ? (n + tr) : (n + tr - 32u)) < ff;

    for (uint32_t k = 0u; k < k_dim; k += 32u) {
        half4 *xd = reinterpret_cast<half4 *>(x_tile + tr * KS + tc);
        if (x_valid) {
            const uint4 *xs = reinterpret_cast<const uint4 *>(x + (size_t)(m + tr) * k_dim + k + tc);
            uint4 *xd4 = reinterpret_cast<uint4 *>(xd);
            xd4[0] = __ldg(xs + 0);
            xd4[1] = __ldg(xs + 1);
        } else {
            xd[0] = make_half4_zero();
            xd[1] = make_half4_zero();
            xd[2] = make_half4_zero();
            xd[3] = make_half4_zero();
        }
        half4 *wd = reinterpret_cast<half4 *>(w_tile + tr * KS + tc);
        if (w_valid) {
            load_w16_smem(w, ab, (size_t)w_row * k_dim + k + tc, 8u, wd);
        } else {
            wd[0] = make_half4_zero();
            wd[1] = make_half4_zero();
            wd[2] = make_half4_zero();
            wd[3] = make_half4_zero();
        }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> x0, x1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> w0, w1;
            wmma::load_matrix_sync(x0, x_tile + (r + 0u) * KS + j, KS);
            wmma::load_matrix_sync(x1, x_tile + (r + 16u) * KS + j, KS);
            wmma::load_matrix_sync(w0, w_tile + (c + 0u) * KS + j, KS);
            wmma::load_matrix_sync(w1, w_tile + (c + 16u) * KS + j, KS);
            wmma::mma_sync(a00, x0, w0, a00);
            wmma::mma_sync(a01, x0, w1, a01);
            wmma::mma_sync(a10, x1, w0, a10);
            wmma::mma_sync(a11, x1, w1, a11);
        }
        __syncthreads();
    }

    uint32_t rh = (warp >> 1u) * 16u;
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 0u, a00, 64u, wmma::mem_row_major);
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 16u, a01, 64u, wmma::mem_row_major);
    __syncthreads();
    for (uint32_t j = tid; j < 1024u; j += 128u) {
        uint32_t col = j & 31u;
        uint32_t rloc = j >> 5u;
        uint32_t out_row = m + ((rloc < 16u) ? rloc : (rloc + 16u));
        if (n + col < ff && out_row < rows) {
            float g = smem.result[rloc * 64u + col];
            float u = smem.result[rloc * 64u + col + 32u];
            y[(size_t)out_row * ff + n + col] = __float2half_rn(silu_f32(g) * u);
        }
    }
    __syncthreads();
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 0u, a10, 64u, wmma::mem_row_major);
    wmma::store_matrix_sync(smem.result + rh * 64u + c + 16u, a11, 64u, wmma::mem_row_major);
    __syncthreads();
    for (uint32_t j = tid; j < 1024u; j += 128u) {
        uint32_t col = j & 31u;
        uint32_t rloc = j >> 5u;
        uint32_t out_row = m + ((rloc < 16u) ? (rloc + 16u) : (rloc + 32u));
        if (n + col < ff && out_row < rows) {
            float g = smem.result[rloc * 64u + col];
            float u = smem.result[rloc * 64u + col + 32u];
            y[(size_t)out_row * ff + n + col] = __float2half_rn(silu_f32(g) * u);
        }
    }
}

// 32x32 tiled Q8 GEMM (4 warps = 128 threads, BK=64, 1x1 WMMA per warp) with fused GELU or Vocos ring residual.
template <bool IS_RES>
static __device__ __forceinline__ void matmul_32x32_q8_impl(
    const __half *__restrict__ x,
    const uint8_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    const __half *__restrict__ res_x,
    const float *__restrict__ gamma,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t rows,
    uint32_t start_hop) {
    constexpr uint32_t KS = 72u; // BK=64 + 8 pad (144 bytes, 16-byte aligned)
    __shared__ union {
        __half tiles[64u * KS]; // 9.2 KB
        float result[32u * 32u]; // 4 KB
    } smem;
    __half *x_tile = smem.tiles;
    __half *w_tile = smem.tiles + 32u * KS;

    uint32_t tid = threadIdx.x;
    uint32_t m = blockIdx.y * 32u;
    uint32_t n = blockIdx.x * 32u;
    uint32_t warp = tid >> 5u;
    uint32_t r = (warp >> 1u) * 16u;
    uint32_t c = (warp & 1u) * 16u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    uint32_t tr = tid >> 2u, tc = (tid & 3u) * 16u;
    bool x_valid = (m + tr) < rows;
    bool w_valid = (n + tr) < n_dim;
    uint32_t ng = k_dim >> 6u;

    for (uint32_t k = 0u; k < k_dim; k += 64u) {
        half4 *xd = reinterpret_cast<half4 *>(x_tile + tr * KS + tc);
        if (x_valid) {
            const uint4 *xs = reinterpret_cast<const uint4 *>(x + (size_t)(m + tr) * k_dim + k + tc);
            uint4 *xd4 = reinterpret_cast<uint4 *>(xd);
            xd4[0] = __ldg(xs + 0);
            xd4[1] = __ldg(xs + 1);
        } else {
            xd[0] = make_half4_zero();
            xd[1] = make_half4_zero();
            xd[2] = make_half4_zero();
            xd[3] = make_half4_zero();
        }
        half4 *wd = reinterpret_cast<half4 *>(w_tile + tr * KS + tc);
        if (w_valid) {
            __half2 aff = __ldg(ab + (size_t)(n + tr) * ng + (k >> 6u));
            __half2 sc = __low2half2(aff);
            __half2 bi = __high2half2(aff);
            uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w + (size_t)(n + tr) * k_dim + k + tc));
            wd[0] = u8x4_to_half4_aff(raw.x, sc, bi);
            wd[1] = u8x4_to_half4_aff(raw.y, sc, bi);
            wd[2] = u8x4_to_half4_aff(raw.z, sc, bi);
            wd[3] = u8x4_to_half4_aff(raw.w, sc, bi);
        } else {
            wd[0] = make_half4_zero();
            wd[1] = make_half4_zero();
            wd[2] = make_half4_zero();
            wd[3] = make_half4_zero();
        }
        __syncthreads();
#pragma unroll
        for (uint32_t j = 0u; j < 64u; j += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> xf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> wf;
            wmma::load_matrix_sync(xf, x_tile + r * KS + j, KS);
            wmma::load_matrix_sync(wf, w_tile + c * KS + j, KS);
            wmma::mma_sync(acc, xf, wf, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(smem.result + r * 32u + c, acc, 32u, wmma::mem_row_major);
    __syncthreads();

    for (uint32_t j = tid; j < 1024u; j += 128u) {
        uint32_t col = n + (j & 31u);
        uint32_t out_row = m + (j >> 5u);
        if (col < n_dim && out_row < rows) {
            float v = smem.result[j] + __ldg(bias + col);
            if (IS_RES) {
                uint32_t ring_idx = ((start_hop + out_row) & 255u) * 640u + col;
                y[ring_idx] = __float2half_rn(fmaf(__ldg(gamma + col), v, __half2float(res_x[ring_idx])));
            } else {
                y[(size_t)out_row * n_dim + col] = __float2half_rn(gelu_approx(v));
            }
        }
    }
}

extern "C" __global__ void matmul_32x32_q8_gelu(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t rows) {
    matmul_32x32_q8_impl<false>(x, w, ab, bias, y, nullptr, nullptr, k, n, rows, 0u);
}

extern "C" __global__ void matmul_32x32_q8_res(
    const __half *x, const uint8_t *w, const __half2 *ab, const float *bias, __half *y,
    const __half *res_x, const float *gamma,
    uint32_t k, uint32_t n, uint32_t rows, uint32_t start_hop) {
    matmul_32x32_q8_impl<true>(x, w, ab, bias, y, res_x, gamma, k, n, rows, start_hop);
}

// 16x16 tiled Q8 GEMM with fused Vocos ring residual (1 warp = 32 threads, 1x1 WMMA, BK=32).
extern "C" __global__ void matmul_16x16_q8_res(
    const __half *__restrict__ x,
    const uint8_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    const __half *__restrict__ res_x,
    const float *__restrict__ gamma,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t rows,
    uint32_t start_hop) {
    constexpr uint32_t KS = 40u;
    __shared__ union {
        __half tiles[32u * KS];
        float result[16u * 16u];
    } smem;
    __half *x_tile = smem.tiles;
    __half *w_tile = smem.tiles + 16u * KS;

    uint32_t tid = threadIdx.x;
    uint32_t m = blockIdx.y * 16u;
    uint32_t n = blockIdx.x * 16u;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    uint32_t tr = tid >> 1u, tc = (tid & 1u) * 16u;
    bool x_valid = (m + tr) < rows;
    bool w_valid = (n + tr) < n_dim;

    for (uint32_t k = 0u; k < k_dim; k += 32u) {
        half4 *xd = reinterpret_cast<half4 *>(x_tile + tr * KS + tc);
        if (x_valid) {
            const uint4 *xs = reinterpret_cast<const uint4 *>(x + (size_t)(m + tr) * k_dim + k + tc);
            uint4 *xd4 = reinterpret_cast<uint4 *>(xd);
            xd4[0] = __ldg(xs + 0);
            xd4[1] = __ldg(xs + 1);
        } else {
            xd[0] = make_half4_zero();
            xd[1] = make_half4_zero();
            xd[2] = make_half4_zero();
            xd[3] = make_half4_zero();
        }
        half4 *wd = reinterpret_cast<half4 *>(w_tile + tr * KS + tc);
        if (w_valid) {
            load_w16_smem(w, ab, (size_t)(n + tr) * k_dim + k + tc, 8u, wd);
        } else {
            wd[0] = make_half4_zero();
            wd[1] = make_half4_zero();
            wd[2] = make_half4_zero();
            wd[3] = make_half4_zero();
        }
        __syncwarp();
#pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> xf;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> wf;
            wmma::load_matrix_sync(xf, x_tile + j, KS);
            wmma::load_matrix_sync(wf, w_tile + j, KS);
            wmma::mma_sync(acc, xf, wf, acc);
        }
        __syncwarp();
    }
    wmma::store_matrix_sync(smem.result, acc, 16u, wmma::mem_row_major);
    __syncwarp();

    for (uint32_t j = tid; j < 256u; j += 32u) {
        uint32_t col = n + (j & 15u);
        uint32_t out_row = m + (j >> 4u);
        if (col < n_dim && out_row < rows) {
            float v = smem.result[j] + __ldg(bias + col);
            uint32_t ring_idx = ((start_hop + out_row) & 255u) * 640u + col;
            y[ring_idx] = __float2half_rn(fmaf(__ldg(gamma + col), v, __half2float(res_x[ring_idx])));
        }
    }
}

// ============================================================================
// Warp-Cooperative Decode GEMV Kernels (Q8_64, Q4_64, Small-M, Fused RMS/SwiGLU)
// ============================================================================

// Small-M batched Q8 GEMV (2 <= rows <= 4): reads weights ONCE across all rows.
extern "C" __global__ void q8_mv_small_m(
    const half4 *__restrict__ x,
    const uint32_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t m,
    uint32_t packed_bits) {
    uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5u) * 2u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = k_dim >> 2u;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint32_t i = lane; i < stride; i += 32u) {
        uint32_t idx0 = row * stride + i;
        uint32_t idx1 = (row + 1u) * stride + i;
        float2 aff0 = __half22float2(__ldg(ab + (idx0 >> 4u)));
        float2 aff1 = __half22float2(__ldg(ab + (idx1 >> 4u)));
        uint32_t q0 = __ldg(w + idx0);
        uint32_t q1 = __ldg(w + idx1);
        float4 w0 = add4(scale4(u8x4_to_float4(q0), aff0.x), make_float4(aff0.y, aff0.y, aff0.y, aff0.y));
        float4 w1 = add4(scale4(u8x4_to_float4(q1), aff1.x), make_float4(aff1.y, aff1.y, aff1.y, aff1.y));
        float4 x0 = half4_to_float4(x[i]);
        a00 += dot4(x0, w0); a10 += dot4(x0, w1);
        float4 x1 = half4_to_float4(x[stride + i]);
        a01 += dot4(x1, w0); a11 += dot4(x1, w1);
        if (m > 2u) {
            float4 x2 = half4_to_float4(x[2u * stride + i]);
            a02 += dot4(x2, w0); a12 += dot4(x2, w1);
        }
        if (m > 3u) {
            float4 x3 = half4_to_float4(x[3u * stride + i]);
            a03 += dot4(x3, w0); a13 += dot4(x3, w1);
        }
    }
    a00 = warp_sum(a00); a01 = warp_sum(a01); a02 = warp_sum(a02); a03 = warp_sum(a03);
    a10 = warp_sum(a10); a11 = warp_sum(a11); a12 = warp_sum(a12); a13 = warp_sum(a13);
    if (lane == 0u) {
        float b0 = (packed_bits & 256u) ? __ldg(bias + row) : 0.0f;
        float b1 = (packed_bits & 256u) ? __ldg(bias + row + 1u) : 0.0f;
        *reinterpret_cast<__half2 *>(y + 0u * n_dim + row) = __floats2half2_rn(a00 + b0, a10 + b1);
        *reinterpret_cast<__half2 *>(y + 1u * n_dim + row) = __floats2half2_rn(a01 + b0, a11 + b1);
        if (m > 2u) *reinterpret_cast<__half2 *>(y + 2u * n_dim + row) = __floats2half2_rn(a02 + b0, a12 + b1);
        if (m > 3u) *reinterpret_cast<__half2 *>(y + 3u * n_dim + row) = __floats2half2_rn(a03 + b0, a13 + b1);
    }
}

// 8B/lane Q8 matvec: 2 rows/warp, 4 warps/block = 128 threads (8 rows/block).
extern "C" __global__ void q8_mv_2r(
    const half4 *__restrict__ x,
    const uint2 *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t packed_bits) {
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u) * 2u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t k8 = k_dim >> 3u;
    uint32_t ng = k_dim >> 6u;
    uint32_t xbase = blockIdx.y * (k_dim >> 2u);
    float s0 = 0.0f, s1 = 0.0f;
    for (uint32_t i = lane; i < k8; i += 32u) {
        uint32_t xidx = xbase + (i << 1u);
        float4 x0 = half4_to_float4(x[xidx + 0u]);
        float4 x1 = half4_to_float4(x[xidx + 1u]);
        float total = sum4(x0) + sum4(x1);
        uint32_t g = i >> 3u;
        uint2 qw0 = __ldg(w + (size_t)(row + 0u) * k8 + i);
        uint2 qw1 = __ldg(w + (size_t)(row + 1u) * k8 + i);
        float2 a0 = __half22float2(__ldg(ab + (size_t)(row + 0u) * ng + g));
        float2 a1 = __half22float2(__ldg(ab + (size_t)(row + 1u) * ng + g));
        float v0 = dot_f4_u8x4(x0, qw0.x) + dot_f4_u8x4(x1, qw0.y);
        float v1 = dot_f4_u8x4(x0, qw1.x) + dot_f4_u8x4(x1, qw1.y);
        s0 = fmaf(v0, a0.x, fmaf(total, a0.y, s0));
        s1 = fmaf(v1, a1.x, fmaf(total, a1.y, s1));
    }
    s0 = warp_sum(s0);
    s1 = warp_sum(s1);
    if (lane == 0u) {
        if (packed_bits & 256u) {
            s0 += __ldg(bias + row);
            s1 += __ldg(bias + row + 1u);
        }
        *reinterpret_cast<__half2 *>(y + blockIdx.y * n_dim + row) = __floats2half2_rn(s0, s1);
    }
}

// Split-K multi-warp Q8 matvec (1 row/block, W warps cooperating across K with uint4 16B/lane loads).
// Eliminates SM under-occupancy for n=640/1024 on high-SM NVIDIA GPUs (A100/H100/L40S/RTX 4090).
extern "C" __global__ void q8_mv_splitk_16b(
    const half4 *__restrict__ x,
    const uint4 *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t packed_bits) {
    __shared__ float partial[8];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t nwarps = blockDim.x >> 5u;
    uint32_t k16 = k_dim >> 4u;
    uint32_t ng = k_dim >> 6u;
    uint32_t xbase = blockIdx.y * (k_dim >> 2u);
    const uint4 *wr = w + (size_t)row * k16;
    const __half2 *abr = ab + (size_t)row * ng;
    float sum = 0.0f;
    for (uint32_t i = tid; i < k16; i += blockDim.x) {
        uint32_t xidx = xbase + (i << 2u);
        float4 x0 = half4_to_float4(x[xidx + 0u]);
        float4 x1 = half4_to_float4(x[xidx + 1u]);
        float4 x2 = half4_to_float4(x[xidx + 2u]);
        float4 x3 = half4_to_float4(x[xidx + 3u]);
        float total = sum4(x0) + sum4(x1) + sum4(x2) + sum4(x3);
        uint4 qw = __ldg(wr + i);
        float2 aff = __half22float2(__ldg(abr + (i >> 2u)));
        float v = dot_f4_u8x4(x0, qw.x) + dot_f4_u8x4(x1, qw.y)
                + dot_f4_u8x4(x2, qw.z) + dot_f4_u8x4(x3, qw.w);
        sum = fmaf(v, aff.x, fmaf(total, aff.y, sum));
    }
    sum = warp_sum(sum);
    if (lane == 0u) partial[warp] = sum;
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < nwarps; ++j) acc += partial[j];
        if (packed_bits & 256u) acc += __ldg(bias + row);
        y[blockIdx.y * n_dim + row] = __float2half_rn(acc);
    }
}

// Split-K multi-warp Q8 matvec (1 row/block, W warps cooperating across K with uint2 8B/lane loads).
extern "C" __global__ void q8_mv_splitk_8b(
    const half4 *__restrict__ x,
    const uint2 *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t packed_bits) {
    __shared__ float partial[8];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp = tid >> 5u;
    uint32_t nwarps = blockDim.x >> 5u;
    uint32_t k8 = k_dim >> 3u;
    uint32_t ng = k_dim >> 6u;
    uint32_t xbase = blockIdx.y * (k_dim >> 2u);
    const uint2 *wr = w + (size_t)row * k8;
    const __half2 *abr = ab + (size_t)row * ng;
    float sum = 0.0f;
    for (uint32_t i = tid; i < k8; i += blockDim.x) {
        uint32_t xidx = xbase + (i << 1u);
        float4 x0 = half4_to_float4(x[xidx + 0u]);
        float4 x1 = half4_to_float4(x[xidx + 1u]);
        float total = sum4(x0) + sum4(x1);
        uint2 qw = __ldg(wr + i);
        float2 aff = __half22float2(__ldg(abr + (i >> 3u)));
        float v = dot_f4_u8x4(x0, qw.x) + dot_f4_u8x4(x1, qw.y);
        sum = fmaf(v, aff.x, fmaf(total, aff.y, sum));
    }
    sum = warp_sum(sum);
    if (lane == 0u) partial[warp] = sum;
    __syncthreads();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < nwarps; ++j) acc += partial[j];
        if (packed_bits & 256u) acc += __ldg(bias + row);
        y[blockIdx.y * n_dim + row] = __float2half_rn(acc);
    }
}

// 8B/lane Q8 gate+up + SwiGLU (rows == 1): 2 pairs/warp, 4 warps/block = 128 threads.
extern "C" __global__ void q8_mv_swiglu(
    const half4 *__restrict__ x,
    const uint2 *__restrict__ w,
    const __half2 *__restrict__ ab,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t ff) {
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u) * 2u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t k8 = k_dim >> 3u;
    uint32_t ng = k_dim >> 6u;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint32_t i = lane; i < k8; i += 32u) {
        uint32_t xidx = i << 1u;
        float4 x0 = half4_to_float4(x[xidx + 0u]);
        float4 x1 = half4_to_float4(x[xidx + 1u]);
        float total = sum4(x0) + sum4(x1);
        uint32_t g = i >> 3u;
        uint2 q0 = __ldg(w + (size_t)(row + 0u) * k8 + i);
        uint2 q1 = __ldg(w + (size_t)(row + 1u) * k8 + i);
        uint2 q2 = __ldg(w + (size_t)(row + ff + 0u) * k8 + i);
        uint2 q3 = __ldg(w + (size_t)(row + ff + 1u) * k8 + i);
        float2 a0 = __half22float2(__ldg(ab + (size_t)(row + 0u) * ng + g));
        float2 a1 = __half22float2(__ldg(ab + (size_t)(row + 1u) * ng + g));
        float2 a2 = __half22float2(__ldg(ab + (size_t)(row + ff + 0u) * ng + g));
        float2 a3 = __half22float2(__ldg(ab + (size_t)(row + ff + 1u) * ng + g));
        g0 = fmaf(dot_f4_u8x4(x0, q0.x) + dot_f4_u8x4(x1, q0.y), a0.x, fmaf(total, a0.y, g0));
        g1 = fmaf(dot_f4_u8x4(x0, q1.x) + dot_f4_u8x4(x1, q1.y), a1.x, fmaf(total, a1.y, g1));
        u0 = fmaf(dot_f4_u8x4(x0, q2.x) + dot_f4_u8x4(x1, q2.y), a2.x, fmaf(total, a2.y, u0));
        u1 = fmaf(dot_f4_u8x4(x0, q3.x) + dot_f4_u8x4(x1, q3.y), a3.x, fmaf(total, a3.y, u1));
    }
    g0 = warp_sum(g0); g1 = warp_sum(g1); u0 = warp_sum(u0); u1 = warp_sum(u1);
    if (lane == 0u) {
        *reinterpret_cast<__half2 *>(y + row) = __floats2half2_rn(silu_f32(g0) * u0, silu_f32(g1) * u1);
    }
}

// Q4_64 matvec helper: dot product with 2 packed uint32 (16 nibbles)
static __device__ __forceinline__ float q4_dot16(
    float4 lo0, float4 hi0, float4 lo1, float4 hi1, uint32_t q0, uint32_t q1) {
    float4 q0_lo = make_float4((float)(q0 & 15u), (float)((q0 >> 8u) & 15u), (float)((q0 >> 16u) & 15u), (float)((q0 >> 24u) & 15u));
    float4 q0_hi = make_float4((float)((q0 >> 4u) & 15u), (float)((q0 >> 12u) & 15u), (float)((q0 >> 20u) & 15u), (float)(q0 >> 28u));
    float4 q1_lo = make_float4((float)(q1 & 15u), (float)((q1 >> 8u) & 15u), (float)((q1 >> 16u) & 15u), (float)((q1 >> 24u) & 15u));
    float4 q1_hi = make_float4((float)((q1 >> 4u) & 15u), (float)((q1 >> 12u) & 15u), (float)((q1 >> 20u) & 15u), (float)(q1 >> 28u));
    return dot4(lo0, q0_lo) + dot4(hi0, q0_hi) + dot4(lo1, q1_lo) + dot4(hi1, q1_hi);
}

// 32-lane coalesced Q4 matvec: R rows/warp, 2 warps/block = 64 threads (2*R rows/block).
template <uint32_t R>
static __device__ __forceinline__ void q4_mv_impl(
    const half4 *__restrict__ x,
    const uint32_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t packed_bits) {
    uint32_t row = blockIdx.x * (2u * R) + (threadIdx.x >> 5u) * R;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = k_dim >> 3u; // uint32s per row (8 nibbles each)
    uint32_t xbase = blockIdx.y * (k_dim >> 2u);
    float sums[R];
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) sums[r] = 0.0f;
    for (uint32_t i = lane * 2u; i < stride; i += 64u) {
        uint32_t j = xbase + i * 2u;
        float4 a0 = half4_to_float4(x[j + 0u]);
        float4 b0 = half4_to_float4(x[j + 1u]);
        float4 a1 = half4_to_float4(x[j + 2u]);
        float4 b1 = half4_to_float4(x[j + 3u]);
        float4 lo0 = make_float4(a0.x, a0.z, b0.x, b0.z);
        float4 hi0 = make_float4(a0.y, a0.w, b0.y, b0.w);
        float4 lo1 = make_float4(a1.x, a1.z, b1.x, b1.z);
        float4 hi1 = make_float4(a1.y, a1.w, b1.y, b1.w);
        float total = sum4(a0) + sum4(b0) + sum4(a1) + sum4(b1);
#pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            uint32_t idx = (row + r) * stride + i;
            float2 aff = __half22float2(__ldg(ab + (idx >> 3u)));
            uint32_t qa = __ldg(w + idx), qb = __ldg(w + idx + 1u);
            sums[r] = fmaf(q4_dot16(lo0, hi0, lo1, hi1, qa, qb), aff.x, fmaf(total, aff.y, sums[r]));
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < R; ++r) sums[r] = warp_sum(sums[r]);
    if (lane == 0u) {
        if (packed_bits & 256u) {
#pragma unroll
            for (uint32_t r = 0u; r < R; ++r) sums[r] += __ldg(bias + row + r);
        }
        if (R == 2u) {
            *reinterpret_cast<__half2 *>(y + blockIdx.y * n_dim + row) = __floats2half2_rn(sums[0], sums[1]);
        } else {
            *reinterpret_cast<half4 *>(y + blockIdx.y * n_dim + row) =
                float4_to_half4(make_float4(sums[0], sums[1], sums[2], sums[3]));
        }
    }
}

extern "C" __global__ void q4_mv_2r(
    const half4 *x, const uint32_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t bits) {
    q4_mv_impl<2u>(x, w, ab, bias, y, k, n, bits);
}

extern "C" __global__ void q4_mv(
    const half4 *x, const uint32_t *w, const __half2 *ab, const float *bias, __half *y,
    uint32_t k, uint32_t n, uint32_t bits) {
    q4_mv_impl<4u>(x, w, ab, bias, y, k, n, bits);
}

// Fused Q4 gate+up + SwiGLU (rows == 1): 2 pairs/warp, 2 warps/block = 64 threads.
extern "C" __global__ void q4_mv_swiglu(
    const half4 *__restrict__ x,
    const uint32_t *__restrict__ w,
    const __half2 *__restrict__ ab,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t ff) {
    uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5u) * 2u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = k_dim >> 3u;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t r_idx[4] = {row, row + 1u, row + ff, row + ff + 1u};
    for (uint32_t i = lane * 2u; i < stride; i += 64u) {
        uint32_t j = i * 2u;
        float4 a0 = half4_to_float4(x[j + 0u]);
        float4 b0 = half4_to_float4(x[j + 1u]);
        float4 a1 = half4_to_float4(x[j + 2u]);
        float4 b1 = half4_to_float4(x[j + 3u]);
        float4 lo0 = make_float4(a0.x, a0.z, b0.x, b0.z);
        float4 hi0 = make_float4(a0.y, a0.w, b0.y, b0.w);
        float4 lo1 = make_float4(a1.x, a1.z, b1.x, b1.z);
        float4 hi1 = make_float4(a1.y, a1.w, b1.y, b1.w);
        float total = sum4(a0) + sum4(b0) + sum4(a1) + sum4(b1);
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint32_t idx = r_idx[r] * stride + i;
            float2 aff = __half22float2(__ldg(ab + (idx >> 3u)));
            uint32_t qa = __ldg(w + idx), qb = __ldg(w + idx + 1u);
            sums[r] = fmaf(q4_dot16(lo0, hi0, lo1, hi1, qa, qb), aff.x, fmaf(total, aff.y, sums[r]));
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) sums[r] = warp_sum(sums[r]);
    if (lane == 0u) {
        *reinterpret_cast<__half2 *>(y + row) =
            __floats2half2_rn(silu_f32(sums[0]) * sums[2], silu_f32(sums[1]) * sums[3]);
    }
}

// ============================================================================
// Fused RMSNorm (+ residual update) + Q8 Decode Matvec / SwiGLU
// ============================================================================

static __device__ __forceinline__ void load_rms_norm(
    const half4 *__restrict__ x_in,
    const half4 *__restrict__ delta,
    const float4 *__restrict__ post,
    const float4 *__restrict__ weight,
    half4 *__restrict__ x_out,
    half4 *x_norm,
    float *partial1,
    float *partial2,
    uint32_t d,
    uint32_t nthreads,
    bool has_res,
    bool write_x,
    uint32_t tid) {
    uint32_t d4 = d >> 2u;
    uint32_t lane = tid & 31u, warp = tid >> 5u, nwarps = nthreads >> 5u;
    bool active = tid < d4;
    bool has1 = (nthreads == 128u) && ((tid + 128u) < d4);
    float4 u0 = active ? half4_to_float4((has_res ? delta : x_in)[tid]) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 u1 = has1 ? half4_to_float4((has_res ? delta : x_in)[tid + 128u]) : make_float4(0.f, 0.f, 0.f, 0.f);
    float ss = warp_sum(dot4(u0, u0) + (has1 ? dot4(u1, u1) : 0.0f));
    if (lane == 0u) partial1[warp] = ss;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t i = 0u; i < nwarps; ++i) total += partial1[i];
    float inv = rsqrtf(total / (float)d + 1e-6f);
    if (has_res) {
        if (active) {
            float4 res = add4(half4_to_float4(x_in[tid]), mul4(scale4(u0, inv), __ldg(post + tid)));
            half4 a0 = float4_to_half4(res);
            if (write_x) x_out[tid] = a0;
            u0 = half4_to_float4(a0);
        }
        if (has1) {
            float4 res = add4(half4_to_float4(x_in[tid + 128u]), mul4(scale4(u1, inv), __ldg(post + tid + 128u)));
            half4 a1 = float4_to_half4(res);
            if (write_x) x_out[tid + 128u] = a1;
            u1 = half4_to_float4(a1);
        }
        ss = warp_sum(dot4(u0, u0) + (has1 ? dot4(u1, u1) : 0.0f));
        if (lane == 0u) partial2[warp] = ss;
        __syncthreads();
        total = 0.0f;
        for (uint32_t i = 0u; i < nwarps; ++i) total += partial2[i];
        inv = rsqrtf(total / (float)d + 1e-6f);
    }
    if (active) x_norm[tid] = float4_to_half4(mul4(scale4(u0, inv), __ldg(weight + tid)));
    if (has1) x_norm[tid + 128u] = float4_to_half4(mul4(scale4(u1, inv), __ldg(weight + tid + 128u)));
    __syncthreads();
}

// Fused RMSNorm (+ optional residual update) + high-occupancy Q8 matvec (1 row/warp, 8 warps = 8 rows/block, 256 threads).
// 192 blocks x 8 warps = 1,536 warps (Mini qkv) / 320 blocks x 8 warps = 2,560 warps (Flagship qkv)!
extern "C" __global__ void q8_mv_rms_2r(
    const half4 *__restrict__ x_in,
    const half4 *__restrict__ delta,
    const float4 *__restrict__ post,
    const float4 *__restrict__ norm_w,
    half4 *__restrict__ x_out,
    const uint8_t *__restrict__ w_bytes,
    const __half2 *__restrict__ ab,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t has_res) {
    __shared__ half4 x_norm[256];
    __shared__ float partial1[8], partial2[8];
    uint32_t tid = threadIdx.x;
    uint32_t nthreads = blockDim.x;
    load_rms_norm(
        x_in, delta, post, norm_w, x_out, x_norm, partial1, partial2,
        k_dim, nthreads, has_res != 0u, blockIdx.x == 0u, tid);

    uint32_t rows_per_block = nthreads >> 5u;
    uint32_t row = blockIdx.x * rows_per_block + (tid >> 5u);
    uint32_t lane = tid & 31u;
    uint32_t ng = k_dim >> 6u;
    float sum = 0.0f;
    if ((k_dim & 511u) == 0u) {
        const uint4 *w = reinterpret_cast<const uint4 *>(w_bytes);
        uint32_t k16 = k_dim >> 4u;
        const uint4 *wr = w + (size_t)row * k16;
        const __half2 *abr = ab + (size_t)row * ng;
        for (uint32_t i = lane; i < k16; i += 32u) {
            uint32_t xidx = i << 2u;
            float4 x0 = half4_to_float4(x_norm[xidx + 0u]);
            float4 x1 = half4_to_float4(x_norm[xidx + 1u]);
            float4 x2 = half4_to_float4(x_norm[xidx + 2u]);
            float4 x3 = half4_to_float4(x_norm[xidx + 3u]);
            float total = sum4(x0) + sum4(x1) + sum4(x2) + sum4(x3);
            uint4 q = __ldg(wr + i);
            float2 a = __half22float2(__ldg(abr + (i >> 2u)));
            float v = dot_f4_u8x4(x0, q.x) + dot_f4_u8x4(x1, q.y)
                    + dot_f4_u8x4(x2, q.z) + dot_f4_u8x4(x3, q.w);
            sum = fmaf(v, a.x, fmaf(total, a.y, sum));
        }
    } else {
        const uint2 *w = reinterpret_cast<const uint2 *>(w_bytes);
        uint32_t k8 = k_dim >> 3u;
        const uint2 *wr = w + (size_t)row * k8;
        const __half2 *abr = ab + (size_t)row * ng;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint32_t xidx = i << 1u;
            float4 x0 = half4_to_float4(x_norm[xidx + 0u]);
            float4 x1 = half4_to_float4(x_norm[xidx + 1u]);
            float total = sum4(x0) + sum4(x1);
            uint2 q = __ldg(wr + i);
            float2 a = __half22float2(__ldg(abr + (i >> 3u)));
            sum = fmaf(dot_f4_u8x4(x0, q.x) + dot_f4_u8x4(x1, q.y), a.x, fmaf(total, a.y, sum));
        }
    }
    sum = warp_sum(sum);
    if (lane == 0u) {
        y[row] = __float2half_rn(sum);
    }
}

// Fused RMSNorm (+ residual update) + high-occupancy Q8 gate+up + SwiGLU (1 pair/warp, 4 warps = 4 outputs/block).
// 480 blocks (Mini up) / 768 blocks (Flagship up) -> full SM saturation on A100/H100/L40S!
extern "C" __global__ void q8_mv_swiglu_rms(
    const half4 *__restrict__ x_in,
    const half4 *__restrict__ delta,
    const float4 *__restrict__ post,
    const float4 *__restrict__ norm_w,
    half4 *__restrict__ x_out,
    const uint8_t *__restrict__ w_bytes,
    const __half2 *__restrict__ ab,
    __half *__restrict__ y,
    uint32_t k_dim,
    uint32_t ff) {
    __shared__ half4 x_norm[256];
    __shared__ float partial1[8], partial2[8];
    uint32_t tid = threadIdx.x;
    uint32_t nthreads = blockDim.x;
    load_rms_norm(
        x_in, delta, post, norm_w, x_out, x_norm, partial1, partial2,
        k_dim, nthreads, true, blockIdx.x == 0u, tid);

    uint32_t outs_per_block = nthreads >> 5u;
    uint32_t row = blockIdx.x * outs_per_block + (tid >> 5u);
    uint32_t lane = tid & 31u;
    uint32_t ng = k_dim >> 6u;
    float g_sum = 0.0f, u_sum = 0.0f;
    if ((k_dim & 511u) == 0u) {
        const uint4 *w = reinterpret_cast<const uint4 *>(w_bytes);
        uint32_t k16 = k_dim >> 4u;
        for (uint32_t i = lane; i < k16; i += 32u) {
            uint32_t xidx = i << 2u;
            float4 x0 = half4_to_float4(x_norm[xidx + 0u]);
            float4 x1 = half4_to_float4(x_norm[xidx + 1u]);
            float4 x2 = half4_to_float4(x_norm[xidx + 2u]);
            float4 x3 = half4_to_float4(x_norm[xidx + 3u]);
            float total = sum4(x0) + sum4(x1) + sum4(x2) + sum4(x3);
            uint32_t g = i >> 2u;
            uint4 qg = __ldg(w + (size_t)row * k16 + i);
            uint4 qu = __ldg(w + (size_t)(row + ff) * k16 + i);
            float2 ag = __half22float2(__ldg(ab + (size_t)row * ng + g));
            float2 au = __half22float2(__ldg(ab + (size_t)(row + ff) * ng + g));
            float vg = dot_f4_u8x4(x0, qg.x) + dot_f4_u8x4(x1, qg.y)
                     + dot_f4_u8x4(x2, qg.z) + dot_f4_u8x4(x3, qg.w);
            float vu = dot_f4_u8x4(x0, qu.x) + dot_f4_u8x4(x1, qu.y)
                     + dot_f4_u8x4(x2, qu.z) + dot_f4_u8x4(x3, qu.w);
            g_sum = fmaf(vg, ag.x, fmaf(total, ag.y, g_sum));
            u_sum = fmaf(vu, au.x, fmaf(total, au.y, u_sum));
        }
    } else {
        const uint2 *w = reinterpret_cast<const uint2 *>(w_bytes);
        uint32_t k8 = k_dim >> 3u;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint32_t xidx = i << 1u;
            float4 x0 = half4_to_float4(x_norm[xidx + 0u]);
            float4 x1 = half4_to_float4(x_norm[xidx + 1u]);
            float total = sum4(x0) + sum4(x1);
            uint32_t g = i >> 3u;
            uint2 qg = __ldg(w + (size_t)row * k8 + i);
            uint2 qu = __ldg(w + (size_t)(row + ff) * k8 + i);
            float2 ag = __half22float2(__ldg(ab + (size_t)row * ng + g));
            float2 au = __half22float2(__ldg(ab + (size_t)(row + ff) * ng + g));
            g_sum = fmaf(dot_f4_u8x4(x0, qg.x) + dot_f4_u8x4(x1, qg.y), ag.x, fmaf(total, ag.y, g_sum));
            u_sum = fmaf(dot_f4_u8x4(x0, qu.x) + dot_f4_u8x4(x1, qu.y), au.x, fmaf(total, au.y, u_sum));
        }
    }
    g_sum = warp_sum(g_sum); u_sum = warp_sum(u_sum);
    if (lane == 0u) {
        y[row] = __float2half_rn(silu_f32(g_sum) * u_sum);
    }
}
