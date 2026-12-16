// Absolute hop indices address 256-slot history rings. Two outstanding
// eight-frame batches plus the complete receptive field fit in each ring.
kernel void pre_conv(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device const float *bias [[buffer(2)]], device half *y [[buffer(3)]],
                     constant uint2 &p [[buffer(10)]], uint2 id [[thread_position_in_grid]]) {
    float a = bias[id.x];
    for (int j = 0; j < 3; j++) {
        int t = int(p.x + id.y) + j - 1;
        if (t < 0 || t >= int(p.y))
            continue;
        for (uint i = 0; i < 32; i += 4) {
            a += dot(*(device const float4 *)(x + t * 32 + i),
                     *(device const float4 *)(w + (id.x * 3 + j) * 32 + i));
        }
    }
    y[id.y * 640 + id.x] = half(a);
}

// 160 threads (5 SIMD groups): each thread owns one float4 of the 640-wide hop.
// Depthwise conv kernel is stored transposed [7, 640] for 100% coalesced float4 loads.
kernel void voc_norm(device const half4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                     device const float4 *b [[buffer(2)]], device half4 *y [[buffer(3)]],
                     device const float4 *dw [[buffer(4)]], device const float4 *bias [[buffer(5)]],
                     constant uint4 &p [[buffer(10)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial1[5], partial2[5];
    uint t = p.x + row;
    uint lane = tid % 32, sg = tid / 32;
    float4 a;
    if (p.z == 1) {
        a = bias[tid];
#pragma unroll
        for (uint j = 0; j < 7; j++) {
            int time = int(t + j) - int(p.w);
            if (time >= 0 && time < int(p.y))
                a += float4(x[(time & 255) * 160 + tid]) * dw[j * 160 + tid];
        }
    } else {
        a = float4(x[(p.z == 2 ? (t & 255u) : row) * 160 + tid]);
    }
    float s = simd_sum(dot(a, float4(1)));
    if (lane == 0)
        partial1[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (partial1[0] + partial1[1] + partial1[2] + partial1[3] + partial1[4]) / 640.f;
    float4 centered = a - mean;
    float ss = simd_sum(dot(centered, centered));
    if (lane == 0)
        partial2[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((partial2[0] + partial2[1] + partial2[2] + partial2[3] + partial2[4]) / 640.f + 1.e-6f);
    y[(p.z == 3 ? (t & 255u) : row) * 160 + tid] = half4(centered * inv * w[tid] + b[tid]);
}

kernel void gelu(device half *x [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    float v = float(x[id]), z = abs(v) * 0.70710678118f;
    float t = 1.f / (1.f + 0.3275911f * z);
    float p =
        ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    x[id] = half(0.5f * v * (1.f + sign(v) * (1.f - p * exp(-z * z))));
}
kernel void residual(device const half *x [[buffer(0)]], device const half *proj [[buffer(1)]],
                     device const float *gamma [[buffer(2)]], device half *y [[buffer(3)]],
                     constant uint &start [[buffer(10)]], uint2 id [[thread_position_in_grid]]) {
    uint i = ((start + id.y) % 256) * 640 + id.x;
    y[i] = half(float(x[i]) + gamma[id.x] * float(proj[id.y * 640 + id.x]));
}

inline float2 cmul(float2 a, float2 z) { return float2(a.x * z.x - a.y * z.y, a.x * z.y + a.y * z.x); }
// 960-point real inverse FFT as 15 interleaved 64-point transforms.
kernel void inverse_fft(device const half *spec [[buffer(0)]], device const float2 *twiddle [[buffer(1)]],
                        device const float *window [[buffer(2)]], device float *frames [[buffer(3)]],
                        constant uint &start [[buffer(10)]], uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float2 fft[960];
    for (uint i = lane; i < 960; i += 128) {
        uint k = i / 64 + 15 * (reverse_bits(i % 64) >> 26);
        uint off = row * 962 + min(k, 960u - k);
        float ph = float(spec[off + 481]);
        float imag = (k == 0 || k == 480) ? 0 : sin(ph);
        fft[i] = exp(clamp(float(spec[off]), -12.f, 6.f)) * float2(cos(ph), k > 480 ? -imag : imag);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 1; len < 64; len *= 2) {
        for (uint i = lane; i < 480; i += 128) {
            uint j = i % len, a = i * 2 - j;
            float2 u = fft[a], v = cmul(fft[a + len], twiddle[j * (480 / len)]);
            fft[a] = u + v;
            fft[a + len] = u - v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = lane; i < 960; i += 128) {
        float a = 0;
        for (uint j = 0; j < 15; j++)
            a += cmul(fft[j * 64 + i % 64], twiddle[(j * i) % 960]).x;
        frames[((start + row) % 256) * 960 + i] = a * window[i];
    }
}
kernel void overlap(device const float *frames [[buffer(0)]], device float *pcm [[buffer(1)]],
                    constant uint2 &p [[buffer(10)]], uint2 id [[thread_position_in_grid]]) {
    if (id.x >= 240)
        return;
    float a = 0;
    for (int i = 0; i < 4; i++) {
        int t = int(p.x + id.y) - i;
        if (t >= 0 && t < int(p.y))
            a += frames[(t % 256) * 960 + i * 240 + id.x];
    }
    pcm[id.y * 240 + id.x] = a;
}
