//! Universal GPU compute backend (`wgpu` / WGSL) for Pokka v5 B=1 decode.
//! Runs the ENTIRE 12L/28L transformer + KV cache + 50% Partial RoPE + Value Residual +
//! GQA SDPA + SwiGLU + fused 1-step FlowNet inside ONE `wgpu::CommandEncoder` per audio frame!
//!
//! Works identically on:
//! - macOS Metal, Linux/Windows/Android Vulkan, Windows DX12 (`feature = "wgpu-gpu"`)
//! - Browser WebGPU in Chrome / Safari / Edge (`feature = "wgpu-web"`)

use crate::model::{GenParams, GenStats, PokkaModel, SimpleRng};
use crate::ops::{LinearWeights, QLinear};
use crate::transformer::KvCache;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const WGSL_SHADERS: &str = r#"
struct GemvParams {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

@group(0) @binding(0) var<uniform> gp: GemvParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_packed: array<u32>;
@group(0) @binding(3) var<storage, read> w_scales: array<f32>;
@group(0) @binding(4) var<storage, read> w_qbiases: array<f32>;
@group(0) @binding(5) var<storage, read> w_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_out: array<f32>;

var<workgroup> smem: array<f32, 64>;

// 4 rows per workgroup, 16 threads per row (each thread processes 4 elements per 64-element group).
@compute @workgroup_size(16, 4)
fn q4_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x * 4u + lid.y;
    let tx = lid.x; // 0..16 -> 4 elements [4*tx .. 4*tx+3] within each 64-element group
    let sm_idx = lid.y * 16u + tx;
    var acc: f32 = 0.0;
    if (row < gp.out_dim) {
        let ng = gp.n_groups;
        let row_words = ng * 8u;
        let word_in_grp = tx >> 1u;      // 0..8
        let half_shift = (tx & 1u) * 16u; // 0 or 16
        let w_row_base = row * row_words;
        let s_row_base = row * ng;
        for (var g: u32 = 0u; g < ng; g = g + 1u) {
            let word = w_packed[w_row_base + g * 8u + word_in_grp] >> half_shift;
            let sc = w_scales[s_row_base + g];
            let qb = w_qbiases[s_row_base + g];
            let xb = g * 64u + tx * 4u;
            let q0 = f32(word & 0xFu);
            let q1 = f32((word >> 4u) & 0xFu);
            let q2 = f32((word >> 8u) & 0xFu);
            let q3 = f32((word >> 12u) & 0xFu);
            acc = fma(fma(q0, sc, qb), x_in[xb], acc);
            acc = fma(fma(q1, sc, qb), x_in[xb + 1u], acc);
            acc = fma(fma(q2, sc, qb), x_in[xb + 2u], acc);
            acc = fma(fma(q3, sc, qb), x_in[xb + 3u], acc);
        }
    }
    smem[sm_idx] = acc;
    workgroupBarrier();
    if (tx < 8u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 8u]; }
    workgroupBarrier();
    if (tx < 4u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 4u]; }
    workgroupBarrier();
    if (tx < 2u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 2u]; }
    workgroupBarrier();
    if (tx == 0u && row < gp.out_dim) {
        var res = smem[sm_idx] + smem[sm_idx + 1u];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}

// 4 rows per workgroup, 16 threads per row (each thread reads ONE coalesced u32 = 4 u8s per group).
@compute @workgroup_size(16, 4)
fn q8_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x * 4u + lid.y;
    let tx = lid.x; // 0..16 -> 1 u32 = 4 bytes = 4 elements per 64-element group
    let sm_idx = lid.y * 16u + tx;
    var acc: f32 = 0.0;
    if (row < gp.out_dim) {
        let ng = gp.n_groups;
        let row_words = ng * 16u;
        let w_row_base = row * row_words;
        let s_row_base = row * ng;
        for (var g: u32 = 0u; g < ng; g = g + 1u) {
            let word = w_packed[w_row_base + g * 16u + tx];
            let sc = w_scales[s_row_base + g];
            let qb = w_qbiases[s_row_base + g];
            let xb = g * 64u + tx * 4u;
            let q0 = f32(word & 0xFFu);
            let q1 = f32((word >> 8u) & 0xFFu);
            let q2 = f32((word >> 16u) & 0xFFu);
            let q3 = f32((word >> 24u) & 0xFFu);
            acc = fma(fma(q0, sc, qb), x_in[xb], acc);
            acc = fma(fma(q1, sc, qb), x_in[xb + 1u], acc);
            acc = fma(fma(q2, sc, qb), x_in[xb + 2u], acc);
            acc = fma(fma(q3, sc, qb), x_in[xb + 3u], acc);
        }
    }
    smem[sm_idx] = acc;
    workgroupBarrier();
    if (tx < 8u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 8u]; }
    workgroupBarrier();
    if (tx < 4u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 4u]; }
    workgroupBarrier();
    if (tx < 2u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 2u]; }
    workgroupBarrier();
    if (tx == 0u && row < gp.out_dim) {
        var res = smem[sm_idx] + smem[sm_idx + 1u];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}

@compute @workgroup_size(64)
fn f32_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    if (row >= gp.out_dim) { return; }
    let tid = lid.x;
    let in_dim = gp.in_dim;
    var acc: f32 = 0.0;
    let row_base = row * in_dim;
    var i: u32 = tid;
    while (i < in_dim) {
        // w_scales holds dense f32 weights for f32_gemv
        acc = fma(w_scales[row_base + i], x_in[i], acc);
        i = i + 64u;
    }
    smem[tid] = acc;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] = smem[tid] + smem[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem[tid] = smem[tid] + smem[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem[tid] = smem[tid] + smem[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem[tid] = smem[tid] + smem[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem[tid] = smem[tid] + smem[tid + 2u]; }
    workgroupBarrier();
    if (tid == 0u) {
        var res = smem[0] + smem[1];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}
"#;

const WGSL_ELEM_SHADERS: &str = r#"
struct NormParams {
    dim: u32,
    eps: f32,
    add_residual: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

var<workgroup> nsmem: array<f32, 64>;

@compute @workgroup_size(64)
fn rms_norm_op(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = np.dim;
    var ss: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) {
        let v = src[i];
        ss = fma(v, v, ss);
        i = i + 64u;
    }
    nsmem[tid] = ss;
    workgroupBarrier();
    if (tid < 32u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 2u]; }
    workgroupBarrier();
    let inv = inverseSqrt((nsmem[0] + nsmem[1]) / f32(dim) + np.eps);
    i = tid;
    while (i < dim) {
        let v = src[i] * inv * weight[i];
        if (np.add_residual != 0u) {
            dst[i] = dst[i] + v;
        } else {
            dst[i] = v;
        }
        i = i + 64u;
    }
}

@compute @workgroup_size(64)
fn swiglu_op(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let i = gid.x;
    let ff = np.dim;
    if (i >= ff) { return; }
    let g = src[i];
    let u = src[ff + i];
    dst[i] = (g / (1.0 + exp(-g))) * u;
}

@compute @workgroup_size(64)
fn add_silu_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= np.dim) { return; }
    let v = src[i] + weight[i];
    dst[i] = v / (1.0 + exp(-v));
}

@compute @workgroup_size(64)
fn add_vec_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= np.dim) { return; }
    dst[i] = src[i] + weight[i];
}
"#;

const WGSL_ATTN_SHADERS: &str = r#"
struct AttnParams {
    d_model: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    capacity: u32,
    slot: u32,
    flags: u32, // bit0=gated, bit1=has_qk_norm, bit2=has_v_res, bit3=return_v0
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> ap: AttnParams;
@group(0) @binding(1) var<storage, read> proj_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read> v_res_lam: array<f32>;
@group(0) @binding(5) var<storage, read_write> v0_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(7) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(8) var<storage, read_write> attn_out: array<f32>;

var<workgroup> asmem: array<f32, 64>;
var<workgroup> kv_tmp: array<f32, 64>;

@compute @workgroup_size(64)
fn kv_update(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let kh = wg.x;
    if (kh >= ap.num_kv_heads) { return; }
    let d = lid.x; // assumes head_dim == 64
    let kv_dim = ap.num_kv_heads * ap.head_dim;
    let gated = (ap.flags & 1u) != 0u;
    let has_qk = (ap.flags & 2u) != 0u;
    let has_vres = (ap.flags & 4u) != 0u;
    let ret_v0 = (ap.flags & 8u) != 0u;
    let kv_off = select(ap.d_model, 2u * ap.d_model, gated);

    // 1. K: load, RMSNorm, partial RoPE, store into k_cache[kh, slot, d]
    let k_raw = proj_buf[kv_off + kh * 64u + d];
    var k_val = k_raw;
    if (has_qk) {
        asmem[d] = k_raw * k_raw;
        workgroupBarrier();
        if (d < 32u) { asmem[d] = asmem[d] + asmem[d + 32u]; }
        workgroupBarrier();
        if (d < 16u) { asmem[d] = asmem[d] + asmem[d + 16u]; }
        workgroupBarrier();
        if (d < 8u) { asmem[d] = asmem[d] + asmem[d + 8u]; }
        workgroupBarrier();
        if (d < 4u) { asmem[d] = asmem[d] + asmem[d + 4u]; }
        workgroupBarrier();
        if (d < 2u) { asmem[d] = asmem[d] + asmem[d + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((asmem[0] + asmem[1]) / 64.0 + 1e-6);
        k_val = k_raw * inv * k_norm_w[d];
    }
    kv_tmp[d] = k_val;
    workgroupBarrier();
    var k_rot = k_val;
    if (d < ap.rope_dims) {
        let pair = d >> 1u;
        let is_odd = (d & 1u) == 1u;
        let freq = 1.0 / pow(10000.0, f32(2u * pair) / f32(ap.rope_dims));
        let ang = f32(ap.slot) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let x0 = kv_tmp[2u * pair];
        let x1 = kv_tmp[2u * pair + 1u];
        k_rot = select(x0 * c - x1 * s, x0 * s + x1 * c, is_odd);
    }
    let cache_idx = (kh * ap.capacity + ap.slot) * 64u + d;
    k_cache[cache_idx] = k_rot;

    // 2. V: raw v0 capture + optional value residual + store into v_cache[kh, slot, d]
    let v_raw = proj_buf[kv_off + kv_dim + kh * 64u + d];
    if (ret_v0) {
        v0_buf[kh * 64u + d] = v_raw;
    }
    var v_val = v_raw;
    if (has_vres) {
        let lam = v_res_lam[kh];
        v_val = (1.0 - lam) * v_raw + lam * v0_buf[kh * 64u + d];
    }
    v_cache[cache_idx] = v_val;
}

@compute @workgroup_size(64)
fn sdpa_step(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    if (h >= ap.num_heads) { return; }
    let d = lid.x; // 0..64 (head_dim == 64)
    let heads_per_kv = ap.num_heads / ap.num_kv_heads;
    let kh = h / heads_per_kv;
    let gated = (ap.flags & 1u) != 0u;
    let has_qk = (ap.flags & 2u) != 0u;

    // 1. Q: load, RMSNorm, partial RoPE
    let q_raw = proj_buf[h * 64u + d];
    var q_val = q_raw;
    if (has_qk) {
        asmem[d] = q_raw * q_raw;
        workgroupBarrier();
        if (d < 32u) { asmem[d] = asmem[d] + asmem[d + 32u]; }
        workgroupBarrier();
        if (d < 16u) { asmem[d] = asmem[d] + asmem[d + 16u]; }
        workgroupBarrier();
        if (d < 8u) { asmem[d] = asmem[d] + asmem[d + 8u]; }
        workgroupBarrier();
        if (d < 4u) { asmem[d] = asmem[d] + asmem[d + 4u]; }
        workgroupBarrier();
        if (d < 2u) { asmem[d] = asmem[d] + asmem[d + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((asmem[0] + asmem[1]) / 64.0 + 1e-6);
        q_val = q_raw * inv * q_norm_w[d];
    }
    kv_tmp[d] = q_val;
    workgroupBarrier();
    var q_rot = q_val;
    if (d < ap.rope_dims) {
        let pair = d >> 1u;
        let is_odd = (d & 1u) == 1u;
        let freq = 1.0 / pow(10000.0, f32(2u * pair) / f32(ap.rope_dims));
        let ang = f32(ap.slot) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let x0 = kv_tmp[2u * pair];
        let x1 = kv_tmp[2u * pair + 1u];
        q_rot = select(x0 * c - x1 * s, x0 * s + x1 * c, is_odd);
    }

    // 2. Online-softmax SDPA across s = 0..=slot
    let attend_len = ap.slot + 1u;
    let kv_base = kh * ap.capacity * 64u;
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;
    var o_acc: f32 = 0.0;

    for (var s: u32 = 0u; s < attend_len; s = s + 1u) {
        let idx = kv_base + s * 64u + d;
        asmem[d] = q_rot * k_cache[idx];
        workgroupBarrier();
        if (d < 32u) { asmem[d] = asmem[d] + asmem[d + 32u]; }
        workgroupBarrier();
        if (d < 16u) { asmem[d] = asmem[d] + asmem[d + 16u]; }
        workgroupBarrier();
        if (d < 8u) { asmem[d] = asmem[d] + asmem[d + 8u]; }
        workgroupBarrier();
        if (d < 4u) { asmem[d] = asmem[d] + asmem[d + 4u]; }
        workgroupBarrier();
        if (d < 2u) { asmem[d] = asmem[d] + asmem[d + 2u]; }
        workgroupBarrier();
        let score = (asmem[0] + asmem[1]) * ap.scale;
        let new_m = max(m_max, score);
        let alpha = exp(m_max - new_m);
        let p = exp(score - new_m);
        l_sum = l_sum * alpha + p;
        o_acc = o_acc * alpha + p * v_cache[idx];
        m_max = new_m;
    }

    var out_v = o_acc / l_sum;
    if (gated) {
        let g = proj_buf[ap.d_model + h * 64u + d];
        out_v = out_v * (1.0 / (1.0 + exp(-g)));
    }
    attn_out[h * 64u + d] = out_v;
}
"#;

const WGSL_FLOW_SHADERS: &str = r#"
struct FlowOpParams {
    dim: u32,
    mod_offset: u32,
    has_affine: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> fp: FlowOpParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> ln_w: array<f32>;
@group(0) @binding(3) var<storage, read> ln_b: array<f32>;
@group(0) @binding(4) var<storage, read> mods: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;

var<workgroup> fmean: array<f32, 64>;
var<workgroup> fvar: array<f32, 64>;

@compute @workgroup_size(64)
fn layernorm_mod(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = fp.dim;
    var s: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) {
        s = s + x_buf[i];
        i = i + 64u;
    }
    fmean[tid] = s;
    workgroupBarrier();
    if (tid < 32u) { fmean[tid] = fmean[tid] + fmean[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { fmean[tid] = fmean[tid] + fmean[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { fmean[tid] = fmean[tid] + fmean[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { fmean[tid] = fmean[tid] + fmean[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { fmean[tid] = fmean[tid] + fmean[tid + 2u]; }
    workgroupBarrier();
    let mean = (fmean[0] + fmean[1]) / f32(dim);

    var v: f32 = 0.0;
    i = tid;
    while (i < dim) {
        let df = x_buf[i] - mean;
        v = fma(df, df, v);
        i = i + 64u;
    }
    fvar[tid] = v;
    workgroupBarrier();
    if (tid < 32u) { fvar[tid] = fvar[tid] + fvar[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { fvar[tid] = fvar[tid] + fvar[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { fvar[tid] = fvar[tid] + fvar[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { fvar[tid] = fvar[tid] + fvar[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { fvar[tid] = fvar[tid] + fvar[tid + 2u]; }
    workgroupBarrier();
    let inv = inverseSqrt((fvar[0] + fvar[1]) / f32(dim) + fp.eps);

    let sh_off = fp.mod_offset;
    let sc_off = fp.mod_offset + dim;
    i = tid;
    while (i < dim) {
        var h = (x_buf[i] - mean) * inv;
        if (fp.has_affine != 0u) {
            h = h * ln_w[i] + ln_b[i];
        }
        out_buf[i] = h * (1.0 + mods[sc_off + i]) + mods[sh_off + i];
        i = i + 64u;
    }
}

@compute @workgroup_size(64)
fn silu_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= fp.dim) { return; }
    let v = out_buf[i];
    out_buf[i] = v / (1.0 + exp(-v));
}

@compute @workgroup_size(64)
fn gated_res_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= fp.dim) { return; }
    let gt = mods[fp.mod_offset + 2u * fp.dim + i];
    out_buf[i] = out_buf[i] + gt * x_buf[i];
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GemvParams {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct NormParams {
    dim: u32,
    eps: f32,
    add_residual: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AttnParams {
    d_model: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    capacity: u32,
    slot: u32,
    flags: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FlowOpParams {
    dim: u32,
    mod_offset: u32,
    has_affine: u32,
    eps: f32,
}

#[derive(Clone, Copy)]
enum GpuLinearKind {
    Q4,
    Q8,
    F32,
}

struct GpuLinear {
    kind: GpuLinearKind,
    out_dim: u32,
    params_buf: wgpu::Buffer,
    packed_buf: wgpu::Buffer,
    scales_buf: wgpu::Buffer,
    qbiases_buf: wgpu::Buffer,
    bias_buf: wgpu::Buffer,
}

impl GpuLinear {
    fn upload(device: &wgpu::Device, lin: &QLinear) -> Self {
        let dummy_u32 = [0u32; 1];
        let dummy_f32 = [0.0f32; 1];
        let (kind, n_groups, packed_bytes, scales_slice, qbiases_slice): (
            GpuLinearKind,
            u32,
            &[u8],
            &[f32],
            &[f32],
        ) = match &lin.weights {
            LinearWeights::Q4 {
                packed,
                scales,
                qbiases,
                group_size,
            } => (
                GpuLinearKind::Q4,
                (lin.in_dim / *group_size) as u32,
                packed.as_slice(),
                scales.as_slice(),
                qbiases.as_slice(),
            ),
            LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size,
            } => (
                GpuLinearKind::Q8,
                (lin.in_dim / *group_size) as u32,
                packed.as_slice(),
                scales.as_slice(),
                qbiases.as_slice(),
            ),
            LinearWeights::F32 { weight } => (
                GpuLinearKind::F32,
                0,
                bytemuck::cast_slice(&dummy_u32),
                weight.as_slice(),
                &dummy_f32,
            ),
        };

        let has_bias = lin.bias.is_some();
        let params = GemvParams {
            in_dim: lin.in_dim as u32,
            out_dim: lin.out_dim as u32,
            n_groups,
            has_bias: u32::from(has_bias),
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gemv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let packed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_packed"),
            contents: packed_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let scales_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_scales"),
            contents: bytemuck::cast_slice(scales_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let qbiases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_qbiases"),
            contents: bytemuck::cast_slice(qbiases_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bias_slice = lin.bias.as_deref().unwrap_or(&dummy_f32);
        let bias_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_bias"),
            contents: bytemuck::cast_slice(bias_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            kind,
            out_dim: lin.out_dim as u32,
            params_buf,
            packed_buf,
            scales_buf,
            qbiases_buf,
            bias_buf,
        }
    }
}

struct GpuLayer {
    norm1_w: wgpu::Buffer,
    norm1_post_w: Option<wgpu::Buffer>,
    in_proj: GpuLinear,
    q_norm_w: wgpu::Buffer,
    k_norm_w: wgpu::Buffer,
    v_res_lam: wgpu::Buffer,
    out_proj: GpuLinear,
    norm2_w: wgpu::Buffer,
    norm2_post_w: Option<wgpu::Buffer>,
    linear1: GpuLinear,
    linear2: GpuLinear,
}

struct GpuFlowBlock {
    in_ln_w: wgpu::Buffer,
    in_ln_b: wgpu::Buffer,
    mlp0: GpuLinear,
    mlp2: GpuLinear,
}

struct PrebuiltDispatch {
    pipeline_idx: usize,
    bind_group: wgpu::BindGroup,
    wg_x: u32,
}

pub struct WgpuEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,

    pipelines: Vec<wgpu::ComputePipeline>,
    step_ops: Vec<PrebuiltDispatch>,

    // Per-step dynamic upload/readback buffers
    prev_buf: wgpu::Buffer,
    noise_buf: wgpu::Buffer,
    next_lat_buf: wgpu::Buffer,
    eos_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    u_attn_params: Vec<wgpu::Buffer>,

    // KV cache buffers
    kv_capacity: usize,
    k_caches: Vec<wgpu::Buffer>,
    v_caches: Vec<wgpu::Buffer>,

    // Keep owned weight & scratch buffers alive for all prebuilt bind groups
    _owned_buffers: Vec<wgpu::Buffer>,
}

fn upload_f32(device: &wgpu::Device, data: &[f32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("f32_storage"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn alloc_rw(device: &wgpu::Device, len_f32: usize, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rw_f32"),
        size: (len_f32.max(1) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

impl WgpuEngine {
    /// Async constructor (works on both native and browser WebGPU!).
    pub async fn new_async(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No WebGPU/GPU adapter found".to_string())?;
        let adapter_name = format!("{} ({:?})", adapter.get_info().name, adapter.get_info().backend);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("pokka_wgpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        Self::from_device(device, queue, adapter_name, model, kv_capacity)
    }

    #[cfg(feature = "wgpu-gpu")]
    pub fn new_blocking(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        pollster::block_on(Self::new_async(model, kv_capacity))
    }

    fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        model: &PokkaModel,
        kv_capacity: usize,
    ) -> Result<Self, String> {
        let arch = &model.config.arch;
        if arch.head_dim() != 64 {
            return Err(format!("wgpu backend currently expects head_dim=64, got {}", arch.head_dim()));
        }

        let mod_gemv = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_gemv"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SHADERS.into()),
        });
        let mod_elem = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_elem"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ELEM_SHADERS.into()),
        });
        let mod_attn = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_attn"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ATTN_SHADERS.into()),
        });
        let mod_flow = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_flow"),
            source: wgpu::ShaderSource::Wgsl(WGSL_FLOW_SHADERS.into()),
        });

        let mk_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let u_ty = wgpu::BufferBindingType::Uniform;
        let ro_ty = wgpu::BufferBindingType::Storage { read_only: true };
        let rw_ty = wgpu::BufferBindingType::Storage { read_only: false };

        let bgl_gemv = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_gemv"),
            entries: &[
                mk_entry(0, u_ty),
                mk_entry(1, ro_ty),
                mk_entry(2, ro_ty),
                mk_entry(3, ro_ty),
                mk_entry(4, ro_ty),
                mk_entry(5, ro_ty),
                mk_entry(6, rw_ty),
            ],
        });
        let bgl_elem = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_elem"),
            entries: &[
                mk_entry(0, u_ty),
                mk_entry(1, ro_ty),
                mk_entry(2, ro_ty),
                mk_entry(3, rw_ty),
            ],
        });
        let bgl_attn = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_attn"),
            entries: &[
                mk_entry(0, u_ty),
                mk_entry(1, ro_ty),
                mk_entry(2, ro_ty),
                mk_entry(3, ro_ty),
                mk_entry(4, ro_ty),
                mk_entry(5, rw_ty),
                mk_entry(6, rw_ty),
                mk_entry(7, rw_ty),
                mk_entry(8, rw_ty),
            ],
        });
        let bgl_flow = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_flow"),
            entries: &[
                mk_entry(0, u_ty),
                mk_entry(1, ro_ty),
                mk_entry(2, ro_ty),
                mk_entry(3, ro_ty),
                mk_entry(4, ro_ty),
                mk_entry(5, rw_ty),
            ],
        });

        let pl_gemv = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_gemv"),
            bind_group_layouts: &[&bgl_gemv],
            push_constant_ranges: &[],
        });
        let pl_elem = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_elem"),
            bind_group_layouts: &[&bgl_elem],
            push_constant_ranges: &[],
        });
        let pl_attn = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_attn"),
            bind_group_layouts: &[&bgl_attn],
            push_constant_ranges: &[],
        });
        let pl_flow = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_flow"),
            bind_group_layouts: &[&bgl_flow],
            push_constant_ranges: &[],
        });

        let mk_pipe = |module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let p_q4_gemv = mk_pipe(&mod_gemv, &pl_gemv, "q4_gemv");
        let p_q8_gemv = mk_pipe(&mod_gemv, &pl_gemv, "q8_gemv");
        let p_f32_gemv = mk_pipe(&mod_gemv, &pl_gemv, "f32_gemv");
        let p_rms_norm = mk_pipe(&mod_elem, &pl_elem, "rms_norm_op");
        let p_swiglu = mk_pipe(&mod_elem, &pl_elem, "swiglu_op");
        let p_add_silu = mk_pipe(&mod_elem, &pl_elem, "add_silu_op");
        let p_add_vec = mk_pipe(&mod_elem, &pl_elem, "add_vec_op");
        let p_kv_update = mk_pipe(&mod_attn, &pl_attn, "kv_update");
        let p_sdpa = mk_pipe(&mod_attn, &pl_attn, "sdpa_step");
        let p_ln_mod = mk_pipe(&mod_flow, &pl_flow, "layernorm_mod");
        let p_silu_inplace = mk_pipe(&mod_flow, &pl_flow, "silu_inplace");
        let p_gated_res_add = mk_pipe(&mod_flow, &pl_flow, "gated_res_add");

        let dummy_f32_buf = upload_f32(&device, &[0.0f32; 64]);

        let input_linear = GpuLinear::upload(&device, &model.input_linear);
        let mut layers = Vec::with_capacity(arch.num_layers);
        let mut u_attn_params = Vec::with_capacity(arch.num_layers);
        for layer in &model.transformer.layers {
            let attn = &layer.self_attn;
            let mut flags = 0u32;
            if attn.gated_attn { flags |= 1; }
            if attn.q_norm.is_some() { flags |= 2; }
            if attn.v_res_lam.is_some() { flags |= 4; }
            if attn.return_v { flags |= 8; }

            let q_norm_w = attn
                .q_norm
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[1.0; 64]));
            let k_norm_w = attn
                .k_norm
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[1.0; 64]));
            let v_res_lam = attn
                .v_res_lam
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[0.0; 16]));

            let ap = AttnParams {
                d_model: arch.d_model as u32,
                num_heads: arch.num_heads as u32,
                num_kv_heads: arch.num_kv_heads as u32,
                head_dim: arch.head_dim() as u32,
                rope_dims: arch.rope_dims() as u32,
                capacity: kv_capacity as u32,
                slot: 0,
                flags,
                scale: attn.scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let ap_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("attn_params"),
                contents: bytemuck::bytes_of(&ap),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            u_attn_params.push(ap_buf);

            layers.push(GpuLayer {
                norm1_w: upload_f32(&device, &layer.norm1),
                norm1_post_w: layer.norm1_post.as_deref().map(|w| upload_f32(&device, w)),
                in_proj: GpuLinear::upload(&device, &attn.in_proj),
                q_norm_w,
                k_norm_w,
                v_res_lam,
                out_proj: GpuLinear::upload(&device, &attn.out_proj),
                norm2_w: upload_f32(&device, &layer.norm2),
                norm2_post_w: layer.norm2_post.as_deref().map(|w| upload_f32(&device, w)),
                linear1: GpuLinear::upload(&device, &layer.linear1),
                linear2: GpuLinear::upload(&device, &layer.linear2),
            });
        }

        let out_norm_w = upload_f32(&device, &model.out_norm);
        let z_proj = model.z_proj.as_ref().map(|z| GpuLinear::upload(&device, z));
        let out_eos = GpuLinear::upload(&device, &model.out_eos);

        let fn_net = &model.flow_net;
        let flow_input_proj = GpuLinear::upload(&device, &fn_net.input_proj);
        let flow_cond_embed = GpuLinear::upload(&device, &fn_net.cond_embed);
        let flow_t_const = upload_f32(&device, &fn_net.t_const);
        let flow_fused_adaln = GpuLinear::upload(&device, &fn_net.fused_adaln);
        let flow_final_linear = GpuLinear::upload(&device, &fn_net.final_linear);

        let mut flow_blocks = Vec::with_capacity(fn_net.res_blocks.len());
        let mut u_flow_blk_params = Vec::with_capacity(fn_net.res_blocks.len());
        let c = fn_net.model_channels as u32;
        for (bi, blk) in fn_net.res_blocks.iter().enumerate() {
            flow_blocks.push(GpuFlowBlock {
                in_ln_w: upload_f32(&device, &blk.in_ln_w),
                in_ln_b: upload_f32(&device, &blk.in_ln_b),
                mlp0: GpuLinear::upload(&device, &blk.mlp0),
                mlp2: GpuLinear::upload(&device, &blk.mlp2),
            });
            let fp = FlowOpParams {
                dim: c,
                mod_offset: (bi as u32) * 3 * c,
                has_affine: 1,
                eps: 1e-6,
            };
            u_flow_blk_params.push(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flow_blk_params"),
                contents: bytemuck::bytes_of(&fp),
                usage: wgpu::BufferUsages::UNIFORM,
            }));
        }
        let u_flow_final_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flow_final_params"),
            contents: bytemuck::bytes_of(&FlowOpParams {
                dim: c,
                mod_offset: (fn_net.res_blocks.len() as u32) * 3 * c,
                has_affine: 0,
                eps: 1e-6,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let d = arch.d_model;
        let kv_dim = arch.num_kv_heads * arch.head_dim();
        let proj_dim = 2 * d + 2 * kv_dim;
        let ff = arch.dim_feedforward;
        let cond_dim = arch.cond_dim();
        let ldim = arch.ldim();
        let fc = fn_net.model_channels;

        let prev_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_DST);
        let x_buf = alloc_rw(&device, d, wgpu::BufferUsages::empty());
        let norm_buf = alloc_rw(&device, d, wgpu::BufferUsages::empty());
        let proj_buf = alloc_rw(&device, proj_dim, wgpu::BufferUsages::empty());
        let v0_buf = alloc_rw(&device, kv_dim, wgpu::BufferUsages::empty());
        let attn_out_buf = alloc_rw(&device, d, wgpu::BufferUsages::empty());
        let proj_out_buf = alloc_rw(&device, d, wgpu::BufferUsages::empty());
        let ffn_buf = alloc_rw(&device, 2 * ff, wgpu::BufferUsages::empty());
        let ffn_act_buf = alloc_rw(&device, ff, wgpu::BufferUsages::empty());
        let z_buf = alloc_rw(&device, cond_dim, wgpu::BufferUsages::empty());
        let eos_buf = alloc_rw(&device, 1, wgpu::BufferUsages::COPY_SRC);
        let noise_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_DST);
        let hf_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let yf_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let yf_act_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let mods_buf = alloc_rw(&device, fn_net.fused_adaln.out_dim, wgpu::BufferUsages::empty());
        let u_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let m1_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let m2_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let vel_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::empty());
        let next_lat_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_SRC);
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_33f"),
            size: ((ldim + 1) * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let kv_elems = arch.num_kv_heads * kv_capacity * arch.head_dim();
        let k_caches: Vec<wgpu::Buffer> = (0..arch.num_layers)
            .map(|_| alloc_rw(&device, kv_elems, wgpu::BufferUsages::COPY_DST))
            .collect();
        let v_caches: Vec<wgpu::Buffer> = (0..arch.num_layers)
            .map(|_| alloc_rw(&device, kv_elems, wgpu::BufferUsages::COPY_DST))
            .collect();

        let mk_norm_u = |dim: usize, add_res: u32| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("norm_u"),
                contents: bytemuck::bytes_of(&NormParams {
                    dim: dim as u32,
                    eps: 1e-6,
                    add_residual: add_res,
                    pad: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let u_norm_d = mk_norm_u(d, 0);
        let u_norm_d_res = mk_norm_u(d, 1);
        let u_swiglu = mk_norm_u(ff, 0);
        let u_add_silu = mk_norm_u(fc, 0);
        let u_add_lat = mk_norm_u(ldim, 0);
        let u_add_d = mk_norm_u(d, 0);

        // Pipeline indices:
        // 0=q4, 1=q8, 2=f32, 3=rms_norm, 4=swiglu, 5=add_silu, 6=add_vec,
        // 7=kv_update, 8=sdpa, 9=ln_mod, 10=silu_inplace, 11=gated_res_add
        let pipelines = vec![
            p_q4_gemv, p_q8_gemv, p_f32_gemv, p_rms_norm, p_swiglu, p_add_silu, p_add_vec,
            p_kv_update, p_sdpa, p_ln_mod, p_silu_inplace, p_gated_res_add,
        ];

        // Pre-build ALL BindGroups ONCE for zero-allocation single-encoder execution!
        let mut step_ops: Vec<PrebuiltDispatch> = Vec::with_capacity(256);
        let push_gemv = |ops: &mut Vec<PrebuiltDispatch>, lin: &GpuLinear, x: &wgpu::Buffer, y: &wgpu::Buffer| {
            let (pid, wg_x) = match lin.kind {
                GpuLinearKind::Q4 => (0, (lin.out_dim + 3) / 4),
                GpuLinearKind::Q8 => (1, (lin.out_dim + 3) / 4),
                GpuLinearKind::F32 => (2, lin.out_dim),
            };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl_gemv,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: lin.params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: x.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lin.packed_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: lin.scales_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: lin.qbiases_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: lin.bias_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: y.as_entire_binding() },
                ],
            });
            ops.push(PrebuiltDispatch { pipeline_idx: pid, bind_group: bg, wg_x });
        };
        let push_elem = |ops: &mut Vec<PrebuiltDispatch>, pid: usize, u: &wgpu::Buffer, src: &wgpu::Buffer, w: &wgpu::Buffer, dst: &wgpu::Buffer, wg_x: u32| {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl_elem,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: w.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: dst.as_entire_binding() },
                ],
            });
            ops.push(PrebuiltDispatch { pipeline_idx: pid, bind_group: bg, wg_x });
        };
        let push_flow = |ops: &mut Vec<PrebuiltDispatch>, pid: usize, u: &wgpu::Buffer, x: &wgpu::Buffer, ln_w: &wgpu::Buffer, ln_b: &wgpu::Buffer, mods: &wgpu::Buffer, out: &wgpu::Buffer, wg_x: u32| {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl_flow,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: x.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: ln_w.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: ln_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: mods.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: out.as_entire_binding() },
                ],
            });
            ops.push(PrebuiltDispatch { pipeline_idx: pid, bind_group: bg, wg_x });
        };

        let d_u = d as u32;
        let ff_u = ff as u32;
        let fc_u = fc as u32;
        let ldim_u = ldim as u32;

        // 1. x = input_linear(prev)
        push_gemv(&mut step_ops, &input_linear, &prev_buf, &x_buf);

        // 2. Transformer layers
        for (l_idx, layer) in layers.iter().enumerate() {
            push_elem(&mut step_ops, 3, &u_norm_d, &x_buf, &layer.norm1_w, &norm_buf, 1);
            push_gemv(&mut step_ops, &layer.in_proj, &norm_buf, &proj_buf);

            let mk_attn_bg = || device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl_attn,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_attn_params[l_idx].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: proj_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: layer.q_norm_w.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: layer.k_norm_w.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: layer.v_res_lam.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: v0_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: k_caches[l_idx].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: v_caches[l_idx].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: attn_out_buf.as_entire_binding() },
                ],
            });
            step_ops.push(PrebuiltDispatch { pipeline_idx: 7, bind_group: mk_attn_bg(), wg_x: arch.num_kv_heads as u32 });
            step_ops.push(PrebuiltDispatch { pipeline_idx: 8, bind_group: mk_attn_bg(), wg_x: arch.num_heads as u32 });

            push_gemv(&mut step_ops, &layer.out_proj, &attn_out_buf, &proj_out_buf);
            if let Some(np) = &layer.norm1_post_w {
                push_elem(&mut step_ops, 3, &u_norm_d_res, &proj_out_buf, np, &x_buf, 1);
            } else {
                push_elem(&mut step_ops, 6, &u_add_d, &x_buf, &proj_out_buf, &x_buf, (d_u + 63) / 64);
            }

            push_elem(&mut step_ops, 3, &u_norm_d, &x_buf, &layer.norm2_w, &norm_buf, 1);
            push_gemv(&mut step_ops, &layer.linear1, &norm_buf, &ffn_buf);
            push_elem(&mut step_ops, 4, &u_swiglu, &ffn_buf, &dummy_f32_buf, &ffn_act_buf, (ff_u + 63) / 64);
            push_gemv(&mut step_ops, &layer.linear2, &ffn_act_buf, &proj_out_buf);
            if let Some(np) = &layer.norm2_post_w {
                push_elem(&mut step_ops, 3, &u_norm_d_res, &proj_out_buf, np, &x_buf, 1);
            } else {
                push_elem(&mut step_ops, 6, &u_add_d, &x_buf, &proj_out_buf, &x_buf, (d_u + 63) / 64);
            }
        }

        // 3. out_norm -> optional z_proj -> out_eos
        push_elem(&mut step_ops, 3, &u_norm_d, &x_buf, &out_norm_w, &norm_buf, 1);
        let z_src = if let Some(zp) = &z_proj {
            push_gemv(&mut step_ops, zp, &norm_buf, &z_buf);
            &z_buf
        } else {
            &norm_buf
        };
        push_gemv(&mut step_ops, &out_eos, z_src, &eos_buf);

        // 4. Fused 1-step FlowNet
        push_gemv(&mut step_ops, &flow_input_proj, &noise_buf, &hf_buf);
        push_gemv(&mut step_ops, &flow_cond_embed, z_src, &yf_buf);
        push_elem(&mut step_ops, 5, &u_add_silu, &yf_buf, &flow_t_const, &yf_act_buf, (fc_u + 63) / 64);
        push_gemv(&mut step_ops, &flow_fused_adaln, &yf_act_buf, &mods_buf);

        for (bi, blk) in flow_blocks.iter().enumerate() {
            let u_p = &u_flow_blk_params[bi];
            push_flow(&mut step_ops, 9, u_p, &hf_buf, &blk.in_ln_w, &blk.in_ln_b, &mods_buf, &u_buf, 1);
            push_gemv(&mut step_ops, &blk.mlp0, &u_buf, &m1_buf);
            push_flow(&mut step_ops, 10, u_p, &hf_buf, &blk.in_ln_w, &blk.in_ln_b, &mods_buf, &m1_buf, (fc_u + 63) / 64);
            push_gemv(&mut step_ops, &blk.mlp2, &m1_buf, &m2_buf);
            push_flow(&mut step_ops, 11, u_p, &m2_buf, &blk.in_ln_w, &blk.in_ln_b, &mods_buf, &hf_buf, (fc_u + 63) / 64);
        }
        push_flow(&mut step_ops, 9, &u_flow_final_params, &hf_buf, &dummy_f32_buf, &dummy_f32_buf, &mods_buf, &u_buf, 1);
        push_gemv(&mut step_ops, &flow_final_linear, &u_buf, &vel_buf);
        push_elem(&mut step_ops, 6, &u_add_lat, &noise_buf, &vel_buf, &next_lat_buf, (ldim_u + 63) / 64);

        // Collect all owned buffers so GPU allocations stay alive
        let mut owned = Vec::new();
        let keep_lin = |owned: &mut Vec<wgpu::Buffer>, l: GpuLinear| {
            owned.push(l.params_buf);
            owned.push(l.packed_buf);
            owned.push(l.scales_buf);
            owned.push(l.qbiases_buf);
            owned.push(l.bias_buf);
        };
        keep_lin(&mut owned, input_linear);
        for l in layers {
            owned.push(l.norm1_w);
            if let Some(b) = l.norm1_post_w { owned.push(b); }
            keep_lin(&mut owned, l.in_proj);
            owned.push(l.q_norm_w);
            owned.push(l.k_norm_w);
            owned.push(l.v_res_lam);
            keep_lin(&mut owned, l.out_proj);
            owned.push(l.norm2_w);
            if let Some(b) = l.norm2_post_w { owned.push(b); }
            keep_lin(&mut owned, l.linear1);
            keep_lin(&mut owned, l.linear2);
        }
        owned.push(out_norm_w);
        if let Some(zp) = z_proj { keep_lin(&mut owned, zp); }
        keep_lin(&mut owned, out_eos);
        keep_lin(&mut owned, flow_input_proj);
        keep_lin(&mut owned, flow_cond_embed);
        owned.push(flow_t_const);
        keep_lin(&mut owned, flow_fused_adaln);
        for b in flow_blocks {
            owned.push(b.in_ln_w);
            owned.push(b.in_ln_b);
            keep_lin(&mut owned, b.mlp0);
            keep_lin(&mut owned, b.mlp2);
        }
        keep_lin(&mut owned, flow_final_linear);
        owned.extend([
            x_buf, norm_buf, proj_buf, v0_buf, attn_out_buf, proj_out_buf, ffn_buf, ffn_act_buf,
            z_buf, hf_buf, yf_buf, yf_act_buf, mods_buf, u_buf, m1_buf, m2_buf, vel_buf,
            u_norm_d, u_norm_d_res, u_swiglu, u_add_silu, u_add_lat, u_add_d, u_flow_final_params,
            dummy_f32_buf,
        ]);
        owned.extend(u_flow_blk_params);

        Ok(Self {
            device,
            queue,
            adapter_name,
            pipelines,
            step_ops,
            prev_buf,
            noise_buf,
            next_lat_buf,
            eos_buf,
            readback_buf,
            u_attn_params,
            kv_capacity,
            k_caches,
            v_caches,
            _owned_buffers: owned,
        })
    }

    /// Upload CPU-prefilled KV cache slices (`[num_kv, len, head_dim]`) into GPU KV cache buffers.
    pub fn upload_prefill_kv(&self, cache: &KvCache) -> Result<(), String> {
        if cache.len > self.kv_capacity {
            return Err(format!(
                "Prefill len {} exceeds GPU kv_capacity {}",
                cache.len, self.kv_capacity
            ));
        }
        let d = cache.head_dim;
        let cpu_cap = cache.capacity;
        let gpu_cap = self.kv_capacity;
        for l in 0..cache.num_layers {
            for kh in 0..cache.num_kv_heads {
                let src_off = kh * cpu_cap * d;
                let dst_byte_off = (kh * gpu_cap * d * 4) as u64;
                let slice_len = cache.len * d;
                self.queue.write_buffer(
                    &self.k_caches[l],
                    dst_byte_off,
                    bytemuck::cast_slice(&cache.k[l][src_off..src_off + slice_len]),
                );
                self.queue.write_buffer(
                    &self.v_caches[l],
                    dst_byte_off,
                    bytemuck::cast_slice(&cache.v[l][src_off..src_off + slice_len]),
                );
            }
        }
        Ok(())
    }

    /// Encode ONE complete B=1 decode step (all transformer layers + flow_net + out_eos) into a single GPU submission
    /// using pre-built BindGroups (ZERO allocations per frame!).
    fn submit_step(&self, model: &PokkaModel, slot: usize, prev: &[f32], noise: &[f32]) {
        let ldim = model.config.arch.ldim();
        self.queue.write_buffer(&self.prev_buf, 0, bytemuck::cast_slice(prev));
        self.queue.write_buffer(&self.noise_buf, 0, bytemuck::cast_slice(noise));
        let slot_u32 = slot as u32;
        for u_ap in &self.u_attn_params {
            self.queue.write_buffer(u_ap, 24, bytemuck::bytes_of(&slot_u32));
        }

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pokka_step") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pokka_step_pass"),
                timestamp_writes: None,
            });
            for op in &self.step_ops {
                pass.set_pipeline(&self.pipelines[op.pipeline_idx]);
                pass.set_bind_group(0, &op.bind_group, &[]);
                pass.dispatch_workgroups(op.wg_x, 1, 1);
            }
        }
        let lat_bytes = (ldim * 4) as u64;
        enc.copy_buffer_to_buffer(&self.next_lat_buf, 0, &self.readback_buf, 0, lat_bytes);
        enc.copy_buffer_to_buffer(&self.eos_buf, 0, &self.readback_buf, lat_bytes, 4);
        self.queue.submit(Some(enc.finish()));
    }

    #[cfg(feature = "wgpu-gpu")]
    pub fn step_blocking(
        &self,
        model: &PokkaModel,
        slot: usize,
        prev: &[f32],
        noise: &[f32],
        out_lat: &mut [f32],
    ) -> Result<f32, String> {
        self.submit_step(model, slot, prev, noise);
        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("GPU map recv error: {e}"))?
            .map_err(|e| format!("GPU map error: {e}"))?;
        let data = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&data);
        out_lat.copy_from_slice(&floats[..out_lat.len()]);
        let eos = floats[out_lat.len()];
        drop(data);
        self.readback_buf.unmap();
        Ok(eos)
    }

    /// Async step for browser WebGPU (`wasm32`) without blocking the event loop!
    pub async fn step_async(
        &self,
        model: &PokkaModel,
        slot: usize,
        prev: &[f32],
        noise: &[f32],
        out_lat: &mut [f32],
    ) -> Result<f32, String> {
        use std::future::Future;
        use std::pin::Pin;
        use std::sync::{Arc, Mutex};
        use std::task::{Context, Poll, Waker};

        struct MapState {
            done: Option<Result<(), wgpu::BufferAsyncError>>,
            waker: Option<Waker>,
        }
        struct MapFuture(Arc<Mutex<MapState>>);
        impl Future for MapFuture {
            type Output = Result<(), wgpu::BufferAsyncError>;
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                let mut g = self.0.lock().unwrap();
                if let Some(res) = g.done.take() {
                    Poll::Ready(res)
                } else {
                    g.waker = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        }

        self.submit_step(model, slot, prev, noise);
        let slice = self.readback_buf.slice(..);
        let state = Arc::new(Mutex::new(MapState {
            done: None,
            waker: None,
        }));
        let state_cb = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut g = state_cb.lock().unwrap();
            g.done = Some(res);
            if let Some(w) = g.waker.take() {
                w.wake();
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Poll);

        MapFuture(state)
            .await
            .map_err(|e| format!("GPU map error: {e}"))?;
        let data = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&data);
        out_lat.copy_from_slice(&floats[..out_lat.len()]);
        let eos = floats[out_lat.len()];
        drop(data);
        self.readback_buf.unmap();
        Ok(eos)
    }

    /// Full streaming synthesis using CPU prefill + single-encoder wgpu GPU decode + streaming Vocos v2!
    #[cfg(feature = "wgpu-gpu")]
    pub fn stream_tokens_blocking<F>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut on_chunk: F,
    ) -> Result<GenStats, String>
    where
        F: FnMut(&[f32]),
    {
        let d_model = model.config.arch.d_model;
        let ldim = model.config.arch.ldim();
        let p_c = 1 + voice_frames + token_ids.len();

        let t_start = std::time::Instant::now();
        let mut prefix = vec![0.0f32; p_c * d_model];
        prefix[0..d_model].copy_from_slice(&model.bos_before_voice[..d_model]);
        model.speaker_proj.matmul_rows(
            voice_latents,
            voice_frames,
            &mut prefix[d_model..(1 + voice_frames) * d_model],
        );
        for (i, &tid) in token_ids.iter().enumerate() {
            let idx = (tid as usize).min(model.embed_rows - 1);
            let dst = &mut prefix[(1 + voice_frames + i) * d_model..(2 + voice_frames + i) * d_model];
            dst.copy_from_slice(&model.embed_weight[idx * d_model..(idx + 1) * d_model]);
        }

        let mut cache = KvCache::new(
            model.config.arch.num_layers,
            model.config.arch.num_kv_heads,
            model.config.arch.head_dim(),
            p_c + 16,
        );
        model
            .transformer
            .prefill(&mut prefix, p_c, &mut cache, model.config.arch.prefix_lm);
        self.upload_prefill_kv(&cache)?;
        let prefill_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut vocos_state = model.vocos.new_state();
        let mut rng = SimpleRng::new(params.seed);
        let mut prev = model.bos_emb.clone();
        let mut noise = vec![0.0f32; ldim];
        let mut next_lat = vec![0.0f32; ldim];
        let mut denorm_buf = Vec::new();
        let mut buffered_frames = 0usize;
        let std_dev = params.temp.max(0.0).sqrt();
        let chunk_sz = params.chunk_frames.max(1);
        let prime_frames = if model.vocos.has_lookahead {
            model.vocos.cfg.lookahead_frames + 1
        } else {
            1
        };

        let mut eos_trigger: Option<usize> = None;
        let mut steps_done = 0usize;
        let mut total_samples = 0usize;
        let mut first_emitted = false;
        let mut ttfa_ms = 0.0f64;
        let mut decode_ms = 0.0f64;
        let mut vocos_ms = 0.0f64;

        for step in 0..params.max_steps {
            if let Some(et) = eos_trigger {
                if step >= et + params.steps_after_eos {
                    break;
                }
            }
            if p_c + step >= self.kv_capacity {
                break;
            }
            if let Some(ov) = noise_override {
                let off = step * ldim;
                if off + ldim <= ov.len() {
                    noise.copy_from_slice(&ov[off..off + ldim]);
                } else {
                    rng.fill_normal(&mut noise, std_dev);
                }
            } else {
                rng.fill_normal(&mut noise, std_dev);
            }

            let t_d = std::time::Instant::now();
            let eos_logit = self.step_blocking(model, p_c + step, &prev, &noise, &mut next_lat)?;
            decode_ms += t_d.elapsed().as_secs_f64() * 1000.0;

            steps_done += 1;
            prev.copy_from_slice(&next_lat);
            if eos_trigger.is_none()
                && step >= params.min_steps_before_eos
                && eos_logit > params.eos_threshold
            {
                eos_trigger = Some(step);
            }

            for i in 0..ldim {
                denorm_buf.push(next_lat[i] * model.emb_std[i] + model.emb_mean[i]);
            }
            buffered_frames += 1;
            let want_flush = (!first_emitted && buffered_frames >= prime_frames)
                || (first_emitted && buffered_frames >= chunk_sz);
            if want_flush {
                let t_v = std::time::Instant::now();
                let pcm = model.vocos.decode_step(&denorm_buf, buffered_frames, &mut vocos_state);
                denorm_buf.clear();
                buffered_frames = 0;
                vocos_ms += t_v.elapsed().as_secs_f64() * 1000.0;
                if !pcm.is_empty() {
                    if !first_emitted {
                        first_emitted = true;
                        ttfa_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                    }
                    total_samples += pcm.len();
                    on_chunk(&pcm);
                }
            }
        }

        if buffered_frames > 0 {
            let t_v = std::time::Instant::now();
            let pcm = model.vocos.decode_step(&denorm_buf, buffered_frames, &mut vocos_state);
            vocos_ms += t_v.elapsed().as_secs_f64() * 1000.0;
            if !pcm.is_empty() {
                if !first_emitted {
                    ttfa_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                }
                total_samples += pcm.len();
                on_chunk(&pcm);
            }
        }
        {
            let t_v = std::time::Instant::now();
            let tail = model.vocos.flush(&mut vocos_state);
            vocos_ms += t_v.elapsed().as_secs_f64() * 1000.0;
            if !tail.is_empty() {
                total_samples += tail.len();
                on_chunk(&tail);
            }
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        Ok(GenStats {
            steps: steps_done,
            samples: total_samples,
            prefill_ms,
            ttfa_ms,
            total_ms,
            decode_ms_per_step: if steps_done > 0 { decode_ms / steps_done as f64 } else { 0.0 },
            vocos_ms_per_step: if steps_done > 0 { vocos_ms / steps_done as f64 } else { 0.0 },
        })
    }
}
