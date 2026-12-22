#pragma once
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

struct alignas(8) half4 {
    __half2 a;
    __half2 b;
};

static __device__ __forceinline__ half4 make_half4_zero() {
    __half2 z = __float2half2_rn(0.0f);
    return half4{z, z};
}

static __device__ __forceinline__ float4 half4_to_float4(half4 h) {
    float2 f0 = __half22float2(h.a);
    float2 f1 = __half22float2(h.b);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

static __device__ __forceinline__ half4 float4_to_half4(float4 f) {
    return half4{__floats2half2_rn(f.x, f.y), __floats2half2_rn(f.z, f.w)};
}

static __device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

static __device__ __forceinline__ float dot2(float2 a, float2 b) {
    return fmaf(a.x, b.x, a.y * b.y);
}

static __device__ __forceinline__ float sum4(float4 a) {
    return (a.x + a.y) + (a.z + a.w);
}

static __device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

static __device__ __forceinline__ float4 sub4(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

static __device__ __forceinline__ float4 mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

static __device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

static __device__ __forceinline__ float4 u8x4_to_float4(uint32_t q) {
    return make_float4(
        (float)(q & 0xFFu),
        (float)((q >> 8u) & 0xFFu),
        (float)((q >> 16u) & 0xFFu),
        (float)(q >> 24u));
}

static __device__ __forceinline__ float dot_f4_u8x4(float4 x, uint32_t q) {
    return fmaf(
        x.x, (float)(q & 0xFFu),
        fmaf(
            x.y, (float)((q >> 8u) & 0xFFu),
            fmaf(x.z, (float)((q >> 16u) & 0xFFu), x.w * (float)(q >> 24u))));
}

static __device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float silu_f32(float v) {
    return __fdividef(v, 1.0f + __expf(-v));
}

static __device__ __forceinline__ float gelu_approx(float v) {
    float z = fabsf(v) * 0.70710678118f;
    float t = __fdividef(1.0f, 1.0f + 0.3275911f * z);
    float p =
        ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float sgn = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
    return 0.5f * v * (1.0f + sgn * (1.0f - p * __expf(-z * z)));
}

static __device__ __forceinline__ half4 unpack4_half4(
    const uint8_t *w, const __half2 *affine, uint32_t i, uint32_t bits) {
    if (bits == 16u) {
        return *reinterpret_cast<const half4 *>(w + (size_t)i * 2u);
    }
    float2 ab = __half22float2(__ldg(affine + (i >> 6u)));
    if (bits == 8u) {
        uint32_t raw = *reinterpret_cast<const uint32_t *>(w + i);
        float4 f = add4(scale4(u8x4_to_float4(raw), ab.x), make_float4(ab.y, ab.y, ab.y, ab.y));
        return float4_to_half4(f);
    }
    uint16_t q = *reinterpret_cast<const uint16_t *>(w + (i >> 1u));
    float4 f = make_float4(
        fmaf((float)(q & 15u), ab.x, ab.y),
        fmaf((float)((q >> 4u) & 15u), ab.x, ab.y),
        fmaf((float)((q >> 8u) & 15u), ab.x, ab.y),
        fmaf((float)((q >> 12u) & 15u), ab.x, ab.y));
    return float4_to_half4(f);
}

static __device__ __forceinline__ half4 u8x4_to_half4_aff(uint32_t raw, __half2 sc, __half2 bi) {
    __half2 lo = __floats2half2_rn((float)(raw & 0xFFu), (float)((raw >> 8u) & 0xFFu));
    __half2 hi = __floats2half2_rn((float)((raw >> 16u) & 0xFFu), (float)(raw >> 24u));
    return half4{__hfma2(lo, sc, bi), __hfma2(hi, sc, bi)};
}

static __device__ __forceinline__ void load_w16_smem(
    const uint8_t *w, const __half2 *ab, size_t i, uint32_t bits, half4 *dest) {
    if (bits == 8u) {
        __half2 aff = __ldg(ab + (i >> 6u));
        __half2 sc = __low2half2(aff);
        __half2 bi = __high2half2(aff);
        uint4 raw = __ldg(reinterpret_cast<const uint4 *>(w + i));
        dest[0] = u8x4_to_half4_aff(raw.x, sc, bi);
        dest[1] = u8x4_to_half4_aff(raw.y, sc, bi);
        dest[2] = u8x4_to_half4_aff(raw.z, sc, bi);
        dest[3] = u8x4_to_half4_aff(raw.w, sc, bi);
    } else if (bits == 4u) {
        __half2 aff = __ldg(ab + (i >> 6u));
        __half2 sc = __low2half2(aff);
        __half2 bi = __high2half2(aff);
        uint2 raw = __ldg(reinterpret_cast<const uint2 *>(w + (i >> 1u)));
        uint32_t q0 = raw.x, q1 = raw.y;
        dest[0] = half4{
            __hfma2(__floats2half2_rn((float)(q0 & 15u), (float)((q0 >> 4u) & 15u)), sc, bi),
            __hfma2(__floats2half2_rn((float)((q0 >> 8u) & 15u), (float)((q0 >> 12u) & 15u)), sc, bi)};
        dest[1] = half4{
            __hfma2(__floats2half2_rn((float)((q0 >> 16u) & 15u), (float)((q0 >> 20u) & 15u)), sc, bi),
            __hfma2(__floats2half2_rn((float)((q0 >> 24u) & 15u), (float)((q0 >> 28u) & 15u)), sc, bi)};
        dest[2] = half4{
            __hfma2(__floats2half2_rn((float)(q1 & 15u), (float)((q1 >> 4u) & 15u)), sc, bi),
            __hfma2(__floats2half2_rn((float)((q1 >> 8u) & 15u), (float)((q1 >> 12u) & 15u)), sc, bi)};
        dest[3] = half4{
            __hfma2(__floats2half2_rn((float)((q1 >> 16u) & 15u), (float)((q1 >> 20u) & 15u)), sc, bi),
            __hfma2(__floats2half2_rn((float)((q1 >> 24u) & 15u), (float)((q1 >> 28u) & 15u)), sc, bi)};
    } else {
        const uint4 *src = reinterpret_cast<const uint4 *>(w + i * 2u);
        uint4 *dst = reinterpret_cast<uint4 *>(dest);
        dst[0] = __ldg(src + 0);
        dst[1] = __ldg(src + 1);
    }
}
