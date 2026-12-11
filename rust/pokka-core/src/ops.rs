use crate::safetensors::SafeTensors;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Quantized or dense linear layer (`y = x @ W^T + bias`), loading directly from MLX safetensors.
#[derive(Clone)]
pub enum LinearWeights {
    /// MLX 4-bit affine quantization (`group_size=64`, 8 nibbles packed per u32 little-endian).
    /// Dequant: `w = q * scale + bias`.
    Q4 {
        /// Packed nibbles as bytes (`out_dim * in_dim / 2` bytes; 2 nibbles/byte, low nibble first).
        packed: Vec<u8>,
        /// Pre-converted f32 scales (`out_dim * n_groups`).
        scales: Vec<f32>,
        /// Pre-converted f32 biases (`out_dim * n_groups`).
        qbiases: Vec<f32>,
        group_size: usize,
    },
    /// MLX 8-bit affine quantization (`group_size=64`, 4 bytes packed per u32 little-endian).
    Q8 {
        /// Packed u8 codes (`out_dim * in_dim` bytes).
        packed: Vec<u8>,
        scales: Vec<f32>,
        qbiases: Vec<f32>,
        group_size: usize,
    },
    /// Dense F32 row-major `[out_dim, in_dim]`.
    F32 {
        weight: Vec<f32>,
    },
}

#[derive(Clone)]
pub struct QLinear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: LinearWeights,
    pub bias: Option<Vec<f32>>,
}

impl QLinear {
    /// Load a linear layer from safetensors at `prefix` (detects Q4, Q8, or dense F32/F16 automatically).
    pub fn load(st: &SafeTensors, prefix: &str, expect_bias: bool) -> Result<Self, String> {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.scales");
        let qb_key = format!("{prefix}.biases");
        let b_key = format!("{prefix}.bias");

        let bias = if st.contains(&b_key) {
            let (_, b) = st.load_f32(&b_key)?;
            Some(b)
        } else if expect_bias {
            return Err(format!("Missing expected bias '{b_key}'"));
        } else {
            None
        };

        if st.contains(&s_key) && st.contains(&qb_key) {
            let (w_shape, packed) = st.load_u8_packed(&w_key)?;
            let (s_shape, scales) = st.load_f32(&s_key)?;
            let (_, qbiases) = st.load_f32(&qb_key)?;
            if w_shape.len() != 2 || s_shape.len() != 2 {
                return Err(format!("Unexpected shapes for '{prefix}': {w_shape:?} / {s_shape:?}"));
            }
            let out_dim = w_shape[0];
            let words_per_row = w_shape[1];
            let n_groups = s_shape[1];
            // MLX packs U32 words: 8 nibbles/u32 for Q4, 4 bytes/u32 for Q8.
            // Detect bits from ratio words_per_row / n_groups (for gs=64: Q4 -> 8 words/group, Q8 -> 16 words/group).
            // Wait: group_size might also be 32 or 128; infer bits by checking exact divisibility.
            let ratio_x4 = words_per_row * 4; // bytes per row
            let bytes_per_group = ratio_x4 / n_groups;
            // For group_size=64: Q4 -> 32 bytes/group, Q8 -> 64 bytes/group.
            // For group_size=32: Q4 -> 16 bytes/group, Q8 -> 32 bytes/group.
            // Determine unambiguously from bias/standard or heuristic: in Pokka MLX bundles group_size is always 64.
            // Let's check exact group_size=64 first (bytes_per_group == 32 -> Q4, 64 -> Q8).
            let (weights, in_dim) = if bytes_per_group == 32 {
                let gs = 64;
                let in_dim = n_groups * gs;
                (
                    LinearWeights::Q4 {
                        packed,
                        scales,
                        qbiases,
                        group_size: gs,
                    },
                    in_dim,
                )
            } else if bytes_per_group == 64 {
                let gs = 64;
                let in_dim = n_groups * gs;
                (
                    LinearWeights::Q8 {
                        packed,
                        scales,
                        qbiases,
                        group_size: gs,
                    },
                    in_dim,
                )
            } else if bytes_per_group == 16 {
                let gs = 32;
                let in_dim = n_groups * gs;
                (
                    LinearWeights::Q4 {
                        packed,
                        scales,
                        qbiases,
                        group_size: gs,
                    },
                    in_dim,
                )
            } else {
                return Err(format!(
                    "Unsupported quantized layout for '{prefix}': w_shape={w_shape:?}, s_shape={s_shape:?}"
                ));
            };
            Ok(Self {
                in_dim,
                out_dim,
                weights,
                bias,
            })
        } else {
            let (w_shape, weight) = st.load_f32(&w_key)?;
            if w_shape.len() != 2 {
                return Err(format!("Expected 2D weight for '{w_key}', got {w_shape:?}"));
            }
            Ok(Self {
                in_dim: w_shape[1],
                out_dim: w_shape[0],
                weights: LinearWeights::F32 { weight },
                bias,
            })
        }
    }

    /// Construct a dense F32 linear directly (e.g. for fused 7-in-1 adaLN).
    pub fn from_dense(in_dim: usize, out_dim: usize, weight: Vec<f32>, bias: Option<Vec<f32>>) -> Self {
        debug_assert_eq!(weight.len(), in_dim * out_dim);
        Self {
            in_dim,
            out_dim,
            weights: LinearWeights::F32 { weight },
            bias,
        }
    }

    /// Quantize dense F32 weights into Q8 (group_size=64) in-memory (optional speedup / web export).
    pub fn from_dense_as_q8(in_dim: usize, out_dim: usize, weight: &[f32], bias: Option<Vec<f32>>) -> Self {
        assert_eq!(in_dim % 64, 0);
        let gs = 64;
        let ng = in_dim / gs;
        let mut packed = vec![0u8; out_dim * in_dim];
        let mut scales = vec![0.0f32; out_dim * ng];
        let mut qbiases = vec![0.0f32; out_dim * ng];
        for r in 0..out_dim {
            let row = &weight[r * in_dim..(r + 1) * in_dim];
            for g in 0..ng {
                let grp = &row[g * gs..(g + 1) * gs];
                let mut vmin = f32::INFINITY;
                let mut vmax = f32::NEG_INFINITY;
                for &v in grp {
                    if v < vmin { vmin = v; }
                    if v > vmax { vmax = v; }
                }
                let scale = if (vmax - vmin) > 1e-12 { (vmax - vmin) / 255.0 } else { 1.0 };
                let inv = 1.0 / scale;
                scales[r * ng + g] = scale;
                qbiases[r * ng + g] = vmin;
                let dst = &mut packed[r * in_dim + g * gs..r * in_dim + (g + 1) * gs];
                for k in 0..gs {
                    let q = ((grp[k] - vmin) * inv).round().clamp(0.0, 255.0) as u8;
                    dst[k] = q;
                }
            }
        }
        Self {
            in_dim,
            out_dim,
            weights: LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size: gs,
            },
            bias,
        }
    }

    /// Single-vector matrix-vector multiply: `out[out_dim] = x[in_dim] @ W^T + bias`.
    #[inline]
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        match &self.weights {
            LinearWeights::Q4 {
                packed,
                scales,
                qbiases,
                group_size,
            } => {
                let gs = *group_size;
                let ng = self.in_dim / gs;
                let mut x_gsums = [0.0f32; 128];
                debug_assert!(ng <= 128);
                for g in 0..ng {
                    let base = g * gs;
                    let mut s = 0.0f32;
                    for k in 0..gs {
                        s += x[base + k];
                    }
                    x_gsums[g] = s;
                }
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim / 2;
                let bias_slice = self.bias.as_deref();

                #[cfg(feature = "parallel")]
                if self.out_dim >= 256 {
                    let chunk_rows = ((self.out_dim + 7) / 8).max(64);
                    out.par_chunks_mut(chunk_rows).enumerate().for_each(|(ci, chunk)| {
                        let r0 = ci * chunk_rows;
                        for (j, y) in chunk.iter_mut().enumerate() {
                            let r = r0 + j;
                            let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                            let sr = &scales[r * ng..(r + 1) * ng];
                            let br = &qbiases[r * ng..(r + 1) * ng];
                            let mut acc = dot_q4_row(x, x_gsums, pr, sr, br, gs);
                            if let Some(b) = bias_slice {
                                acc += b[r];
                            }
                            *y = acc;
                        }
                    });
                    return;
                }

                for r in 0..self.out_dim {
                    let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                    let sr = &scales[r * ng..(r + 1) * ng];
                    let br = &qbiases[r * ng..(r + 1) * ng];
                    let mut acc = dot_q4_row(x, x_gsums, pr, sr, br, gs);
                    if let Some(b) = bias_slice {
                        acc += b[r];
                    }
                    out[r] = acc;
                }
            }
            LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size,
            } => {
                let gs = *group_size;
                let ng = self.in_dim / gs;
                let mut x_gsums = [0.0f32; 128];
                debug_assert!(ng <= 128);
                for g in 0..ng {
                    let base = g * gs;
                    let mut s = 0.0f32;
                    for k in 0..gs {
                        s += x[base + k];
                    }
                    x_gsums[g] = s;
                }
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim;
                let bias_slice = self.bias.as_deref();

                #[cfg(feature = "parallel")]
                if self.out_dim >= 256 {
                    let chunk_rows = ((self.out_dim + 7) / 8).max(64);
                    out.par_chunks_mut(chunk_rows).enumerate().for_each(|(ci, chunk)| {
                        let r0 = ci * chunk_rows;
                        for (j, y) in chunk.iter_mut().enumerate() {
                            let r = r0 + j;
                            let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                            let sr = &scales[r * ng..(r + 1) * ng];
                            let br = &qbiases[r * ng..(r + 1) * ng];
                            let mut acc = dot_q8_row(x, x_gsums, pr, sr, br, gs);
                            if let Some(b) = bias_slice {
                                acc += b[r];
                            }
                            *y = acc;
                        }
                    });
                    return;
                }

                for r in 0..self.out_dim {
                    let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                    let sr = &scales[r * ng..(r + 1) * ng];
                    let br = &qbiases[r * ng..(r + 1) * ng];
                    let mut acc = dot_q8_row(x, x_gsums, pr, sr, br, gs);
                    if let Some(b) = bias_slice {
                        acc += b[r];
                    }
                    out[r] = acc;
                }
            }
            LinearWeights::F32 { weight } => {
                let in_dim = self.in_dim;
                let bias_slice = self.bias.as_deref();

                #[cfg(feature = "parallel")]
                if self.out_dim >= 512 && in_dim >= 256 {
                    let chunk_rows = ((self.out_dim + 7) / 8).max(64);
                    out.par_chunks_mut(chunk_rows).enumerate().for_each(|(ci, chunk)| {
                        let r0 = ci * chunk_rows;
                        for (j, y) in chunk.iter_mut().enumerate() {
                            let r = r0 + j;
                            let wr = &weight[r * in_dim..(r + 1) * in_dim];
                            let mut acc = dot_f32(x, wr);
                            if let Some(b) = bias_slice {
                                acc += b[r];
                            }
                            *y = acc;
                        }
                    });
                    return;
                }

                for r in 0..self.out_dim {
                    let wr = &weight[r * in_dim..(r + 1) * in_dim];
                    let mut acc = dot_f32(x, wr);
                    if let Some(b) = bias_slice {
                        acc += b[r];
                    }
                    out[r] = acc;
                }
            }
        }
    }

    /// Batched matrix-matrix multiply over `T` rows: `x [T, in_dim]` -> `out [T, out_dim]`.
    /// For `T >= 4` with Q4/Q8 weights, dequantizes each weight row ONCE into L1 and computes
    /// all `T` output dots in-place, cutting dequant/memory bandwidth by `T×` (4-10× faster prefill & Vocos!).
    pub fn matmul_rows(&self, x: &[f32], t: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), t * self.in_dim);
        debug_assert_eq!(out.len(), t * self.out_dim);
        if t == 1 {
            self.matvec(x, out);
            return;
        }
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let bias_slice = self.bias.as_deref();

        // When T >= 4 and weights are Q4/Q8, dequantize 4 output weight rows at a time and
        // tile 4 input rows against them (4x4 outer-product register blocking) for 3-4x faster GEMM!
        if t >= 4 && in_dim <= 4096 {
            let is_q4_64 = matches!(&self.weights, LinearWeights::Q4 { group_size: 64, .. });
            let is_q8_64 = matches!(&self.weights, LinearWeights::Q8 { group_size: 64, .. });
            if is_q4_64 || is_q8_64 {
                let ng = in_dim / 64;
                let mut out_t = vec![0.0f32; out_dim * t];
                let compute_block = |r_start: usize, n_rows: usize, dst_blk: &mut [f32]| {
                    let mut wbuf = vec![0.0f32; 4 * in_dim];
                    let mut r = 0;
                    while r < n_rows {
                        let rb = (n_rows - r).min(4);
                        for j in 0..rb {
                            let row_idx = r_start + r + j;
                            let wslice = &mut wbuf[j * in_dim..(j + 1) * in_dim];
                            match &self.weights {
                                LinearWeights::Q4 { packed, scales, qbiases, .. } => {
                                    let row_bytes = in_dim / 2;
                                    dequant_q4_64_row(
                                        &packed[row_idx * row_bytes..(row_idx + 1) * row_bytes],
                                        &scales[row_idx * ng..(row_idx + 1) * ng],
                                        &qbiases[row_idx * ng..(row_idx + 1) * ng],
                                        wslice,
                                    );
                                }
                                LinearWeights::Q8 { packed, scales, qbiases, .. } => {
                                    dequant_q8_64_row(
                                        &packed[row_idx * in_dim..(row_idx + 1) * in_dim],
                                        &scales[row_idx * ng..(row_idx + 1) * ng],
                                        &qbiases[row_idx * ng..(row_idx + 1) * ng],
                                        wslice,
                                    );
                                }
                                _ => unreachable!(),
                            }
                        }
                        if rb == 4 {
                            let w0 = &wbuf[0..in_dim];
                            let w1 = &wbuf[in_dim..2 * in_dim];
                            let w2 = &wbuf[2 * in_dim..3 * in_dim];
                            let w3 = &wbuf[3 * in_dim..4 * in_dim];
                            let b0 = bias_slice.map_or(0.0, |bs| bs[r_start + r]);
                            let b1 = bias_slice.map_or(0.0, |bs| bs[r_start + r + 1]);
                            let b2 = bias_slice.map_or(0.0, |bs| bs[r_start + r + 2]);
                            let b3 = bias_slice.map_or(0.0, |bs| bs[r_start + r + 3]);
                            for ti in 0..t {
                                let xr = &x[ti * in_dim..(ti + 1) * in_dim];
                                let [d0, d1, d2, d3] = dot4_f32(xr, w0, w1, w2, w3);
                                dst_blk[r * t + ti] = d0 + b0;
                                dst_blk[(r + 1) * t + ti] = d1 + b1;
                                dst_blk[(r + 2) * t + ti] = d2 + b2;
                                dst_blk[(r + 3) * t + ti] = d3 + b3;
                            }
                        } else {
                            for j in 0..rb {
                                let wj = &wbuf[j * in_dim..(j + 1) * in_dim];
                                let bj = bias_slice.map_or(0.0, |bs| bs[r_start + r + j]);
                                for ti in 0..t {
                                    let xr = &x[ti * in_dim..(ti + 1) * in_dim];
                                    dst_blk[(r + j) * t + ti] = dot_f32(xr, wj) + bj;
                                }
                            }
                        }
                        r += rb;
                    }
                };

                #[cfg(feature = "parallel")]
                {
                    let chunk_rows = ((((out_dim + 7) / 8).max(32) + 3) / 4) * 4;
                    out_t
                        .par_chunks_mut(chunk_rows * t)
                        .enumerate()
                        .for_each(|(ci, chunk)| {
                            let r0 = ci * chunk_rows;
                            let nr = chunk.len() / t;
                            compute_block(r0, nr, chunk);
                        });
                }
                #[cfg(not(feature = "parallel"))]
                {
                    compute_block(0, out_dim, &mut out_t);
                }

                for ti in 0..t {
                    let o_row = &mut out[ti * out_dim..(ti + 1) * out_dim];
                    for r in 0..out_dim {
                        o_row[r] = out_t[r * t + ti];
                    }
                }
                return;
            }
        }

        #[cfg(feature = "parallel")]
        if t >= 4 {
            out.par_chunks_exact_mut(out_dim)
                .enumerate()
                .for_each(|(ti, row_out)| {
                    let row_x = &x[ti * in_dim..(ti + 1) * in_dim];
                    self.matvec_seq(row_x, row_out);
                });
            return;
        }
        for ti in 0..t {
            let row_x = &x[ti * in_dim..(ti + 1) * in_dim];
            let row_out = &mut out[ti * out_dim..(ti + 1) * out_dim];
            self.matvec(row_x, row_out);
        }
    }

    /// Single-threaded matvec (used inside outer parallel loops over tokens/frames).
    #[inline]
    pub fn matvec_seq(&self, x: &[f32], out: &mut [f32]) {
        match &self.weights {
            LinearWeights::Q4 {
                packed,
                scales,
                qbiases,
                group_size,
            } => {
                let gs = *group_size;
                let ng = self.in_dim / gs;
                let mut x_gsums = [0.0f32; 128];
                for g in 0..ng {
                    let base = g * gs;
                    let mut s = 0.0f32;
                    for k in 0..gs {
                        s += x[base + k];
                    }
                    x_gsums[g] = s;
                }
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim / 2;
                let bias_slice = self.bias.as_deref();
                for r in 0..self.out_dim {
                    let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                    let sr = &scales[r * ng..(r + 1) * ng];
                    let br = &qbiases[r * ng..(r + 1) * ng];
                    let mut acc = dot_q4_row(x, x_gsums, pr, sr, br, gs);
                    if let Some(b) = bias_slice {
                        acc += b[r];
                    }
                    out[r] = acc;
                }
            }
            LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size,
            } => {
                let gs = *group_size;
                let ng = self.in_dim / gs;
                let mut x_gsums = [0.0f32; 128];
                for g in 0..ng {
                    let base = g * gs;
                    let mut s = 0.0f32;
                    for k in 0..gs {
                        s += x[base + k];
                    }
                    x_gsums[g] = s;
                }
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim;
                let bias_slice = self.bias.as_deref();
                for r in 0..self.out_dim {
                    let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                    let sr = &scales[r * ng..(r + 1) * ng];
                    let br = &qbiases[r * ng..(r + 1) * ng];
                    let mut acc = dot_q8_row(x, x_gsums, pr, sr, br, gs);
                    if let Some(b) = bias_slice {
                        acc += b[r];
                    }
                    out[r] = acc;
                }
            }
            LinearWeights::F32 { weight } => {
                let in_dim = self.in_dim;
                let bias_slice = self.bias.as_deref();
                for r in 0..self.out_dim {
                    let wr = &weight[r * in_dim..(r + 1) * in_dim];
                    let mut acc = dot_f32(x, wr);
                    if let Some(b) = bias_slice {
                        acc += b[r];
                    }
                    out[r] = acc;
                }
            }
        }
    }
}

// ============================================================================
// Architecture-specific SIMD dot kernels: ARM64 NEON, x86_64 AVX2, WASM SIMD128, scalar
// ============================================================================

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { return dot_f32_neon(a, b); }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return dot_f32_wasm(a, b);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { return dot_f32_avx2(a, b); }
        }
    }
    #[allow(unreachable_code)]
    dot_f32_scalar(a, b)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let chunks = n / 4;
    for i in 0..chunks {
        let j = i * 4;
        s0 += a[j] * b[j];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for j in (chunks * 4)..n {
        s += a[j] * b[j];
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), acc1);
        i += 16;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_f32_wasm(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::wasm32::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = f32x4_splat(0.0);
    let mut acc1 = f32x4_splat(0.0);
    let mut i = 0;
    unsafe {
        while i + 8 <= n {
            let va0 = v128_load(pa.add(i) as *const v128);
            let vb0 = v128_load(pb.add(i) as *const v128);
            let va1 = v128_load(pa.add(i + 4) as *const v128);
            let vb1 = v128_load(pb.add(i + 4) as *const v128);
            acc0 = f32x4_add(acc0, f32x4_mul(va0, vb0));
            acc1 = f32x4_add(acc1, f32x4_mul(va1, vb1));
            i += 8;
        }
        let acc = f32x4_add(acc0, acc1);
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

// ============================================================================
// Fused Q4_64 row dot product: sum_g ( scale[g] * sum_k(q_k * x_k) + bias[g] * x_gsum[g] )
// ============================================================================

#[inline]
fn dot_q4_row(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    group_size: usize,
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if group_size == 64 {
            unsafe { return dot_q4_64_neon(x, x_gsums, packed, scales, qbiases); }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if group_size == 64 {
            return dot_q4_64_wasm(x, x_gsums, packed, scales, qbiases);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if group_size == 64 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { return dot_q4_64_avx2(x, x_gsums, packed, scales, qbiases); }
        }
    }
    #[allow(unreachable_code)]
    dot_q4_scalar(x, x_gsums, packed, scales, qbiases, group_size)
}

#[inline]
fn dot_q4_scalar(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    group_size: usize,
) -> f32 {
    let ng = scales.len();
    let half_gs = group_size / 2;
    let mut total = 0.0f32;
    for g in 0..ng {
        let xp = &x[g * group_size..(g + 1) * group_size];
        let pp = &packed[g * half_gs..(g + 1) * half_gs];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for j in 0..half_gs {
            let byte = pp[j];
            let q0 = (byte & 0x0F) as f32;
            let q1 = (byte >> 4) as f32;
            s0 += q0 * xp[2 * j];
            s1 += q1 * xp[2 * j + 1];
        }
        total += scales[g] * (s0 + s1) + qbiases[g] * x_gsums[g];
    }
    total
}

/// ARM64 NEON fused Q4 (group_size=64) dot product.
/// Note: byte j holds q_{2j} in low nibble (bits 0..3) and q_{2j+1} in high nibble (bits 4..7).
/// Using `vld2q_f32` de-interleaves x into `(x_even, x_odd)` in ONE load instruction!
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_q4_64_neon(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
) -> f32 {
    use std::arch::aarch64::*;
    let ng = scales.len();
    let mask_lo = vdupq_n_u8(0x0F);
    let px = x.as_ptr();
    let pp = packed.as_ptr();
    let mut total = 0.0f32;

    for g in 0..ng {
        let mut acc_lo = vdupq_n_f32(0.0);
        let mut acc_hi = vdupq_n_f32(0.0);
        let gpx = px.add(g * 64);
        let gpp = pp.add(g * 32);

        // Process 32 bytes = 64 nibbles in two 16-byte chunks
        for c in 0..2 {
            let bytes = vld1q_u8(gpp.add(c * 16));
            let lo_u8 = vandq_u8(bytes, mask_lo);
            let hi_u8 = vshrq_n_u8::<4>(bytes);

            let lo_u16_0 = vmovl_u8(vget_low_u8(lo_u8));
            let lo_u16_1 = vmovl_u8(vget_high_u8(lo_u8));
            let hi_u16_0 = vmovl_u8(vget_low_u8(hi_u8));
            let hi_u16_1 = vmovl_u8(vget_high_u8(hi_u8));

            let xbase = gpx.add(c * 32);
            // 4 × 8 floats deinterleaved into (even, odd) pairs
            let x0 = vld2q_f32(xbase);
            let qlo0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_0)));
            let qhi0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_0)));
            acc_lo = vfmaq_f32(acc_lo, qlo0, x0.0);
            acc_hi = vfmaq_f32(acc_hi, qhi0, x0.1);

            let x1 = vld2q_f32(xbase.add(8));
            let qlo1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_0)));
            let qhi1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_0)));
            acc_lo = vfmaq_f32(acc_lo, qlo1, x1.0);
            acc_hi = vfmaq_f32(acc_hi, qhi1, x1.1);

            let x2 = vld2q_f32(xbase.add(16));
            let qlo2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_1)));
            let qhi2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_1)));
            acc_lo = vfmaq_f32(acc_lo, qlo2, x2.0);
            acc_hi = vfmaq_f32(acc_hi, qhi2, x2.1);

            let x3 = vld2q_f32(xbase.add(24));
            let qlo3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_1)));
            let qhi3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_1)));
            acc_lo = vfmaq_f32(acc_lo, qlo3, x3.0);
            acc_hi = vfmaq_f32(acc_hi, qhi3, x3.1);
        }

        let gdot = vaddvq_f32(vaddq_f32(acc_lo, acc_hi));
        total += *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_64_avx2(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let ng = scales.len();
    let px = x.as_ptr();
    let pp = packed.as_ptr();
    let mask_lo = _mm_set1_epi8(0x0F);
    let mut total = 0.0f32;

    for g in 0..ng {
        let mut acc = _mm256_setzero_ps();
        let gpx = px.add(g * 64);
        let gpp = pp.add(g * 32);
        // 8 iterations of 4 bytes = 8 nibbles -> 8 floats
        for c in 0..8 {
            let raw = std::ptr::read_unaligned(gpp.add(c * 4) as *const u32);
            let v = _mm_cvtsi32_si128(raw as i32);
            let lo = _mm_and_si128(v, mask_lo);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_lo);
            let interleaved = _mm_unpacklo_epi8(lo, hi); // 8 bytes in exact [q0..q7] order
            let q32 = _mm256_cvtepu8_epi32(interleaved);
            let qf = _mm256_cvtepi32_ps(q32);
            let xf = _mm256_loadu_ps(gpx.add(c * 8));
            acc = _mm256_fmadd_ps(qf, xf, acc);
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let gdot = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        total += *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
    }
    total
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_q4_64_wasm(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
) -> f32 {
    use std::arch::wasm32::*;
    let ng = scales.len();
    let px = x.as_ptr();
    let pp = packed.as_ptr();
    let mask_lo = u8x16_splat(0x0F);
    let mut total = 0.0f32;
    unsafe {
        for g in 0..ng {
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let gpx = px.add(g * 64);
            let gpp = pp.add(g * 32);
            for c in 0..2 {
                let bytes = v128_load(gpp.add(c * 16) as *const v128);
                let lo = v128_and(bytes, mask_lo);
                let hi = u8x16_shr(bytes, 4);
                // Interleave lo/hi into exact original order [q0..q15] and [q16..q31]
                let q_0_15 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
                let q_16_31 = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(lo, hi);

                let xbase = gpx.add(c * 32);
                // First 16
                let u16_a = u16x8_extend_low_u8x16(q_0_15);
                let u16_b = u16x8_extend_high_u8x16(q_0_15);
                let f0 = f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_a));
                let f1 = f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_a));
                let f2 = f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_b));
                let f3 = f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_b));
                acc0 = f32x4_add(acc0, f32x4_mul(f0, v128_load(xbase as *const v128)));
                acc1 = f32x4_add(acc1, f32x4_mul(f1, v128_load(xbase.add(4) as *const v128)));
                acc0 = f32x4_add(acc0, f32x4_mul(f2, v128_load(xbase.add(8) as *const v128)));
                acc1 = f32x4_add(acc1, f32x4_mul(f3, v128_load(xbase.add(12) as *const v128)));

                // Next 16
                let u16_c = u16x8_extend_low_u8x16(q_16_31);
                let u16_d = u16x8_extend_high_u8x16(q_16_31);
                let f4 = f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_c));
                let f5 = f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_c));
                let f6 = f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_d));
                let f7 = f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_d));
                acc0 = f32x4_add(acc0, f32x4_mul(f4, v128_load(xbase.add(16) as *const v128)));
                acc1 = f32x4_add(acc1, f32x4_mul(f5, v128_load(xbase.add(20) as *const v128)));
                acc0 = f32x4_add(acc0, f32x4_mul(f6, v128_load(xbase.add(24) as *const v128)));
                acc1 = f32x4_add(acc1, f32x4_mul(f7, v128_load(xbase.add(28) as *const v128)));
            }
            let acc = f32x4_add(acc0, acc1);
            let gdot = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            total += *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
        }
    }
    total
}

// ============================================================================
// Fused Q8_64 row dot product
// ============================================================================

#[inline]
fn dot_q8_row(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    group_size: usize,
) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if group_size == 64 {
            unsafe { return dot_q8_64_neon(x, x_gsums, packed, scales, qbiases); }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if group_size == 64 {
            return dot_q8_64_wasm(x, x_gsums, packed, scales, qbiases);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if group_size == 64 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { return dot_q8_64_avx2(x, x_gsums, packed, scales, qbiases); }
        }
    }
    #[allow(unreachable_code)]
    dot_q8_scalar(x, x_gsums, packed, scales, qbiases, group_size)
}

#[inline]
fn dot_q8_scalar(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    group_size: usize,
) -> f32 {
    let ng = scales.len();
    let mut total = 0.0f32;
    for g in 0..ng {
        let xp = &x[g * group_size..(g + 1) * group_size];
        let pp = &packed[g * group_size..(g + 1) * group_size];
        let mut s = 0.0f32;
        for k in 0..group_size {
            s += (pp[k] as f32) * xp[k];
        }
        total += scales[g] * s + qbiases[g] * x_gsums[g];
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_q8_64_neon(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
) -> f32 {
    use std::arch::aarch64::*;
    let ng = scales.len();
    let px = x.as_ptr();
    let pp = packed.as_ptr();
    let mut total = 0.0f32;

    for g in 0..ng {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let gpx = px.add(g * 64);
        let gpp = pp.add(g * 64);
        for c in 0..4 {
            let b = vld1q_u8(gpp.add(c * 16));
            let u16_lo = vmovl_u8(vget_low_u8(b));
            let u16_hi = vmovl_u8(vget_high_u8(b));
            let xb = gpx.add(c * 16);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo))), vld1q_f32(xb));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo))), vld1q_f32(xb.add(4)));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi))), vld1q_f32(xb.add(8)));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi))), vld1q_f32(xb.add(12)));
        }
        let gdot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        total += *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_64_avx2(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let ng = scales.len();
    let px = x.as_ptr();
    let pp = packed.as_ptr();
    let mut total = 0.0f32;
    for g in 0..ng {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let gpx = px.add(g * 64);
        let gpp = pp.add(g * 64);
        for c in 0..4 {
            let b0 = _mm_loadl_epi64(gpp.add(c * 16) as *const __m128i);
            let b1 = _mm_loadl_epi64(gpp.add(c * 16 + 8) as *const __m128i);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(gpx.add(c * 16)), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(gpx.add(c * 16 + 8)), acc1);
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let gdot = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        total += *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
    }
    total
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot_q8_64_wasm(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
) -> f32 {
    use std::arch::wasm32::*;
    let ng = scales.len();
    let px = x.as_ptr();
    let pp = packed.as_ptr();
    let mut total = 0.0f32;
    unsafe {
        for g in 0..ng {
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let gpx = px.add(g * 64);
            let gpp = pp.add(g * 64);
            for c in 0..4 {
                let b = v128_load(gpp.add(c * 16) as *const v128);
                let u16_lo = u16x8_extend_low_u8x16(b);
                let u16_hi = u16x8_extend_high_u8x16(b);
                let xb = gpx.add(c * 16);
                acc0 = f32x4_add(acc0, f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_lo)), v128_load(xb as *const v128)));
                acc1 = f32x4_add(acc1, f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_lo)), v128_load(xb.add(4) as *const v128)));
                acc0 = f32x4_add(acc0, f32x4_mul(f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_hi)), v128_load(xb.add(8) as *const v128)));
                acc1 = f32x4_add(acc1, f32x4_mul(f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_hi)), v128_load(xb.add(12) as *const v128)));
            }
            let acc = f32x4_add(acc0, acc1);
            let gdot = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            total += *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
        }
    }
    total
}

/// Compute 4 simultaneous dot products `[x·w0, x·w1, x·w2, x·w3]` reading `x` only ONCE!
#[inline]
pub fn dot4_f32(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { return dot4_f32_neon(x, w0, w1, w2, w3); }
    }
    #[allow(unreachable_code)]
    [dot_f32(x, w0), dot_f32(x, w1), dot_f32(x, w2), dot_f32(x, w3)]
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot4_f32_neon(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::*;
    let n = x.len();
    let px = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut b0 = vdupq_n_f32(0.0);
    let mut b1 = vdupq_n_f32(0.0);
    let mut b2 = vdupq_n_f32(0.0);
    let mut b3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 8 <= n {
        let xv0 = vld1q_f32(px.add(i));
        let xv1 = vld1q_f32(px.add(i + 4));
        a0 = vfmaq_f32(a0, xv0, vld1q_f32(p0.add(i)));
        b0 = vfmaq_f32(b0, xv1, vld1q_f32(p0.add(i + 4)));
        a1 = vfmaq_f32(a1, xv0, vld1q_f32(p1.add(i)));
        b1 = vfmaq_f32(b1, xv1, vld1q_f32(p1.add(i + 4)));
        a2 = vfmaq_f32(a2, xv0, vld1q_f32(p2.add(i)));
        b2 = vfmaq_f32(b2, xv1, vld1q_f32(p2.add(i + 4)));
        a3 = vfmaq_f32(a3, xv0, vld1q_f32(p3.add(i)));
        b3 = vfmaq_f32(b3, xv1, vld1q_f32(p3.add(i + 4)));
        i += 8;
    }
    let mut s0 = vaddvq_f32(vaddq_f32(a0, b0));
    let mut s1 = vaddvq_f32(vaddq_f32(a1, b1));
    let mut s2 = vaddvq_f32(vaddq_f32(a2, b2));
    let mut s3 = vaddvq_f32(vaddq_f32(a3, b3));
    while i < n {
        let xv = *px.add(i);
        s0 += xv * *p0.add(i);
        s1 += xv * *p1.add(i);
        s2 += xv * *p2.add(i);
        s3 += xv * *p3.add(i);
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[inline]
fn dequant_q4_64_row(packed: &[u8], scales: &[f32], qbiases: &[f32], out: &mut [f32]) {
    let ng = scales.len();
    for g in 0..ng {
        let s = scales[g];
        let b = qbiases[g];
        let pp = &packed[g * 32..(g + 1) * 32];
        let dst = &mut out[g * 64..(g + 1) * 64];
        for j in 0..32 {
            let byte = pp[j];
            dst[2 * j] = (byte & 0x0F) as f32 * s + b;
            dst[2 * j + 1] = (byte >> 4) as f32 * s + b;
        }
    }
}

#[inline]
fn dequant_q8_64_row(packed: &[u8], scales: &[f32], qbiases: &[f32], out: &mut [f32]) {
    let ng = scales.len();
    for g in 0..ng {
        let s = scales[g];
        let b = qbiases[g];
        let pp = &packed[g * 64..(g + 1) * 64];
        let dst = &mut out[g * 64..(g + 1) * 64];
        for k in 0..64 {
            dst[k] = (pp[k] as f32) * s + b;
        }
    }
}

// ============================================================================
// Elementwise ops: RMSNorm, LayerNorm, SiLU, GELU, Sigmoid, Softmax, Partial RoPE
// ============================================================================

#[inline]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean /= n as f32;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

#[inline]
pub fn layer_norm_no_affine(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean /= n as f32;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv;
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`), matching PyTorch & MLX `nn.gelu`.
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// High-accuracy Abramowitz & Stegun 7.1.26 erf(x) (max error < 1.5e-7).
#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Apply traditional interleaved partial RoPE in-place on a single head vector `[head_dim]` at position `pos`.
#[inline]
pub fn apply_partial_rope_inplace(vec: &mut [f32], pos: usize, inv_freq: &[f32]) {
    let p = pos as f32;
    for (k, &freq) in inv_freq.iter().enumerate() {
        let angle = p * freq;
        let (s, c) = angle.sin_cos();
        let x0 = vec[2 * k];
        let x1 = vec[2 * k + 1];
        vec[2 * k] = x0 * c - x1 * s;
        vec[2 * k + 1] = x0 * s + x1 * c;
    }
}

/// In-place numerically stable softmax over `scores`.
#[inline]
pub fn softmax_inplace(scores: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &s in scores.iter() {
        if s > max_v {
            max_v = s;
        }
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max_v).exp();
        sum += *s;
    }
    let inv = 1.0 / sum;
    for s in scores.iter_mut() {
        *s *= inv;
    }
}
