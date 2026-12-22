#include "common.cuh"

// Vocos pre_conv: [start..stop, 32] -> [rows, 640], kernel=3, causal pad=1.
extern "C" __global__ void pre_conv(
    const float *__restrict__ x,
    const float *__restrict__ w,
    const float *__restrict__ bias,
    __half *__restrict__ y,
    uint32_t start,
    uint32_t end) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    float a = __ldg(bias + c);
    for (int j = 0; j < 3; ++j) {
        int t = (int)(start + row) + j - 1;
        if (t < 0 || t >= (int)end) continue;
        for (uint32_t i = 0u; i < 32u; i += 4u) {
            a += dot4(
                *reinterpret_cast<const float4 *>(x + t * 32 + i),
                __ldg(reinterpret_cast<const float4 *>(w + (c * 3u + j) * 32u + i)));
        }
    }
    y[row * 640u + c] = __float2half_rn(a);
}

// 160 threads (5 warps): each thread owns one float4 of the 640-wide hop.
// mode: 0 = linear->linear, 1 = ring dwconv -> linear, 2 = ring -> linear, 3 = linear -> ring.
extern "C" __global__ void voc_norm(
    const half4 *__restrict__ x,
    const float4 *__restrict__ w,
    const float4 *__restrict__ b,
    half4 *__restrict__ y,
    const float4 *__restrict__ dw,
    const float4 *__restrict__ bias,
    uint32_t start,
    uint32_t available,
    uint32_t mode,
    uint32_t left_pad) {
    __shared__ float partial1[5], partial2[5];
    uint32_t tid = threadIdx.x;
    uint32_t row = blockIdx.x;
    uint32_t t = start + row;
    uint32_t lane = tid & 31u, warp = tid >> 5u;
    float4 a;
    if (mode == 1u) {
        a = __ldg(bias + tid);
#pragma unroll
        for (uint32_t j = 0u; j < 7u; ++j) {
            int time = (int)(t + j) - (int)left_pad;
            if (time >= 0 && time < (int)available) {
                a = add4(a, mul4(half4_to_float4(x[(time & 255) * 160u + tid]), __ldg(dw + j * 160u + tid)));
            }
        }
    } else {
        uint32_t idx = (mode == 2u) ? (t & 255u) : row;
        a = half4_to_float4(x[idx * 160u + tid]);
    }
    float s = warp_sum(sum4(a));
    if (lane == 0u) partial1[warp] = s;
    __syncthreads();
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3] + partial1[4]) / 640.0f;
    float4 centered = make_float4(a.x - mean, a.y - mean, a.z - mean, a.w - mean);
    float ss = warp_sum(dot4(centered, centered));
    if (lane == 0u) partial2[warp] = ss;
    __syncthreads();
    float inv = rsqrtf((partial2[0] + partial2[1] + partial2[2] + partial2[3] + partial2[4]) / 640.0f + 1e-6f);
    float4 out = add4(mul4(scale4(centered, inv), __ldg(w + tid)), __ldg(b + tid));
    uint32_t dst_idx = (mode == 3u) ? (t & 255u) : row;
    y[dst_idx * 160u + tid] = float4_to_half4(out);
}

extern "C" __global__ void gelu(__half *__restrict__ x) {
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    x[id] = __float2half_rn(gelu_approx(__half2float(x[id])));
}

extern "C" __global__ void residual(
    const __half *__restrict__ x,
    const __half *__restrict__ proj,
    const float *__restrict__ gamma,
    __half *__restrict__ y,
    uint32_t start) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t i = ((start + row) & 255u) * 640u + c;
    y[i] = __float2half_rn(fmaf(__ldg(gamma + c), __half2float(proj[row * 640u + c]), __half2float(x[i])));
}

static __device__ __forceinline__ float2 cmul(float2 a, float2 z) {
    return make_float2(a.x * z.x - a.y * z.y, a.x * z.y + a.y * z.x);
}

// 960-point real inverse FFT as 15 interleaved 64-point transforms (128 threads/block).
extern "C" __global__ void inverse_fft(
    const __half *__restrict__ spec,
    const float2 *__restrict__ twiddle,
    const float *__restrict__ window,
    float *__restrict__ frames,
    uint32_t start) {
    __shared__ float2 fft[960];
    uint32_t lane = threadIdx.x;
    uint32_t row = blockIdx.x;
    for (uint32_t i = lane; i < 960u; i += 128u) {
        uint32_t k = (i >> 6u) + 15u * (__brev(i & 63u) >> 26u);
        uint32_t off = row * 962u + min(k, 960u - k);
        float ph = __half2float(spec[off + 481u]);
        float s, c;
        __sincosf(ph, &s, &c);
        float imag = (k == 0u || k == 480u) ? 0.0f : s;
        float mag = __expf(fminf(fmaxf(__half2float(spec[off]), -12.0f), 6.0f));
        fft[i] = make_float2(mag * c, mag * (k > 480u ? -imag : imag));
    }
    __syncthreads();
    for (uint32_t len = 1u; len < 64u; len <<= 1u) {
        for (uint32_t i = lane; i < 480u; i += 128u) {
            uint32_t j = i & (len - 1u);
            uint32_t a = i * 2u - j;
            float2 u = fft[a];
            float2 v = cmul(fft[a + len], __ldg(twiddle + j * (480u / len)));
            fft[a] = make_float2(u.x + v.x, u.y + v.y);
            fft[a + len] = make_float2(u.x - v.x, u.y - v.y);
        }
        __syncthreads();
    }
    uint32_t dst_base = ((start + row) & 255u) * 960u;
    for (uint32_t i = lane; i < 960u; i += 128u) {
        float a = 0.0f;
        uint32_t i64 = i & 63u;
#pragma unroll
        for (uint32_t j = 0u; j < 15u; ++j) {
            float2 tw = __ldg(twiddle + (j * i) % 960u);
            float2 fv = fft[j * 64u + i64];
            a = fmaf(fv.x, tw.x, fmaf(-fv.y, tw.y, a));
        }
        frames[dst_base + i] = a * __ldg(window + i);
    }
}

extern "C" __global__ void overlap(
    const float *__restrict__ frames,
    float *__restrict__ pcm,
    uint32_t first,
    uint32_t stop) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y;
    if (x >= 240u) return;
    float a = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int t = (int)(first + y) - i;
        if (t >= 0 && t < (int)stop) {
            a += frames[(t & 255) * 960u + i * 240u + x];
        }
    }
    pcm[y * 240u + x] = a;
}
