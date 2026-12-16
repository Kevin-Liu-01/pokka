use crate::pool;
use crate::safetensors::SafeTensors;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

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
    F32 { weight: Vec<f32> },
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
                return Err(format!(
                    "Unexpected shapes for '{prefix}': {w_shape:?} / {s_shape:?}"
                ));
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
    pub fn from_dense(
        in_dim: usize,
        out_dim: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Self {
        debug_assert_eq!(weight.len(), in_dim * out_dim);
        Self {
            in_dim,
            out_dim,
            weights: LinearWeights::F32 { weight },
            bias,
        }
    }

    /// Quantize dense F32 weights into Q8 (group_size=64) in-memory (optional speedup / web export).
    pub fn from_dense_as_q8(
        in_dim: usize,
        out_dim: usize,
        weight: &[f32],
        bias: Option<Vec<f32>>,
    ) -> Self {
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
                    if v < vmin {
                        vmin = v;
                    }
                    if v > vmax {
                        vmax = v;
                    }
                }
                let scale = if (vmax - vmin) > 1e-12 {
                    (vmax - vmin) / 255.0
                } else {
                    1.0
                };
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

    /// Quantize dense F32 weights to Q8_64 in-place when `in_dim` is a multiple of 64.
    pub fn into_q8_if_dense(self) -> Self {
        match self.weights {
            LinearWeights::F32 { ref weight } if self.in_dim.is_multiple_of(64) => {
                Self::from_dense_as_q8(self.in_dim, self.out_dim, weight, self.bias)
            }
            _ => self,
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
                compute_group_sums(x, gs, &mut x_gsums[..ng]);
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim / 2;
                let bias_slice = self.bias.as_deref();

                #[cfg(target_arch = "aarch64")]
                if gs == 64 && self.in_dim <= 4096 {
                    let half_d = self.in_dim / 2;
                    let mut x_even = [0.0f32; 2048];
                    let mut x_odd = [0.0f32; 2048];
                    unsafe {
                        deinterleave_x_neon(x, &mut x_even[..half_d], &mut x_odd[..half_d]);
                    }
                    let xe = &x_even[..half_d];
                    let xo = &x_odd[..half_d];
                    let min_rows = (32768 / self.in_dim.max(64)).clamp(32, 128);
                    pool::parallel_chunks_mut(out, 4, min_rows, |r0, chunk| {
                        matvec_q4_64_neon_range(
                            xe, xo, x_gsums, packed, scales, qbiases, bias_slice, row_bytes, ng,
                            r0, chunk,
                        );
                    });
                    return;
                }

                let min_rows = (32768 / self.in_dim.max(64)).clamp(32, 128);
                pool::parallel_chunks_mut(out, 4, min_rows, |r0, chunk| {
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
                compute_group_sums(x, gs, &mut x_gsums[..ng]);
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim;
                let bias_slice = self.bias.as_deref();

                #[cfg(target_arch = "aarch64")]
                if gs == 64 {
                    let min_rows = (32768 / self.in_dim.max(64)).clamp(32, 128);
                    pool::parallel_chunks_mut(out, 4, min_rows, |r0, chunk| {
                        matvec_q8_64_neon_range(
                            x, x_gsums, packed, scales, qbiases, bias_slice, row_bytes, ng, r0,
                            chunk,
                        );
                    });
                    return;
                }

                let min_rows = (32768 / self.in_dim.max(64)).clamp(32, 128);
                pool::parallel_chunks_mut(out, 4, min_rows, |r0, chunk| {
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
            }
            LinearWeights::F32 { weight } => {
                let in_dim = self.in_dim;
                let bias_slice = self.bias.as_deref();
                let min_rows = (131072 / in_dim.max(64)).clamp(64, 512);
                pool::parallel_chunks_mut(out, 4, min_rows, |r0, chunk| {
                    let n = chunk.len();
                    let mut j = 0;
                    while j + 4 <= n {
                        let r = r0 + j;
                        let [mut d0, mut d1, mut d2, mut d3] = dot4_f32(
                            x,
                            &weight[r * in_dim..(r + 1) * in_dim],
                            &weight[(r + 1) * in_dim..(r + 2) * in_dim],
                            &weight[(r + 2) * in_dim..(r + 3) * in_dim],
                            &weight[(r + 3) * in_dim..(r + 4) * in_dim],
                        );
                        if let Some(b) = bias_slice {
                            d0 += b[r];
                            d1 += b[r + 1];
                            d2 += b[r + 2];
                            d3 += b[r + 3];
                        }
                        chunk[j] = d0;
                        chunk[j + 1] = d1;
                        chunk[j + 2] = d2;
                        chunk[j + 3] = d3;
                        j += 4;
                    }
                    while j < n {
                        let r = r0 + j;
                        let wr = &weight[r * in_dim..(r + 1) * in_dim];
                        let mut acc = dot_f32(x, wr);
                        if let Some(b) = bias_slice {
                            acc += b[r];
                        }
                        chunk[j] = acc;
                        j += 1;
                    }
                });
            }
        }
    }

    /// Batched matrix-matrix multiply over `T` rows: `x [T, in_dim]` -> `out [T, out_dim]`.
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

        // Small-T (2 <= t <= 7) Q8_64 batched matvec: reads Q8 weights ONCE per 4 output rows
        // across all t input rows (ideal for Vocos up_proj m=2..4 without 13MB FP32 scratch!).
        #[cfg(target_arch = "aarch64")]
        if (2..8).contains(&t) {
            if let LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size: 64,
            } = &self.weights
            {
                let ng = in_dim / 64;
                let out_ptr = out.as_mut_ptr() as usize;
                let min_rows = (32768 / in_dim.max(64)).clamp(32, 128);
                let n_blocks = out_dim / 4;
                pool::parallel_for(n_blocks, (min_rows / 4).max(8), |b0, b1| {
                    let r_start = b0 * 4;
                    let r_end = if b1 == n_blocks { out_dim } else { b1 * 4 };
                    let mut stack_w = [0.0f32; 4 * 1024];
                    let mut heap_w;
                    let wbuf: &mut [f32] = if in_dim <= 1024 {
                        &mut stack_w[..4 * in_dim]
                    } else {
                        heap_w = vec![0.0f32; 4 * in_dim];
                        &mut heap_w[..]
                    };
                    let mut r = r_start;
                    while r + 4 <= r_end {
                        for j in 0..4 {
                            let rr = r + j;
                            dequant_q8_64_row(
                                &packed[rr * in_dim..(rr + 1) * in_dim],
                                &scales[rr * ng..(rr + 1) * ng],
                                &qbiases[rr * ng..(rr + 1) * ng],
                                &mut wbuf[j * in_dim..(j + 1) * in_dim],
                            );
                        }
                        let w0 = &wbuf[0..in_dim];
                        let w1 = &wbuf[in_dim..2 * in_dim];
                        let w2 = &wbuf[2 * in_dim..3 * in_dim];
                        let w3 = &wbuf[3 * in_dim..4 * in_dim];
                        let b0v = bias_slice.map_or(0.0, |bs| bs[r]);
                        let b1v = bias_slice.map_or(0.0, |bs| bs[r + 1]);
                        let b2v = bias_slice.map_or(0.0, |bs| bs[r + 2]);
                        let b3v = bias_slice.map_or(0.0, |bs| bs[r + 3]);
                        for ti in 0..t {
                            let xr = &x[ti * in_dim..(ti + 1) * in_dim];
                            let [d0, d1, d2, d3] = dot4_f32(xr, w0, w1, w2, w3);
                            unsafe {
                                let dst = (out_ptr as *mut f32).add(ti * out_dim + r);
                                *dst = d0 + b0v;
                                *dst.add(1) = d1 + b1v;
                                *dst.add(2) = d2 + b2v;
                                *dst.add(3) = d3 + b3v;
                            }
                        }
                        r += 4;
                    }
                    while r < r_end {
                        dequant_q8_64_row(
                            &packed[r * in_dim..(r + 1) * in_dim],
                            &scales[r * ng..(r + 1) * ng],
                            &qbiases[r * ng..(r + 1) * ng],
                            &mut wbuf[0..in_dim],
                        );
                        let bv = bias_slice.map_or(0.0, |bs| bs[r]);
                        for ti in 0..t {
                            let xr = &x[ti * in_dim..(ti + 1) * in_dim];
                            let d = dot_f32(xr, &wbuf[0..in_dim]) + bv;
                            unsafe {
                                *(out_ptr as *mut f32).add(ti * out_dim + r) = d;
                            }
                        }
                        r += 1;
                    }
                });
                return;
            }
        }

        // macOS Apple Silicon: use Accelerate AMX/SME cblas_sgemm directly into `out`!
        #[cfg(target_os = "macos")]
        if t >= 8 {
            match &self.weights {
                LinearWeights::F32 { weight } => {
                    unsafe {
                        cblas_sgemm(
                            101,
                            111,
                            112,
                            t as i32,
                            out_dim as i32,
                            in_dim as i32,
                            1.0,
                            x.as_ptr(),
                            in_dim as i32,
                            weight.as_ptr(),
                            in_dim as i32,
                            0.0,
                            out.as_mut_ptr(),
                            out_dim as i32,
                        );
                    }
                    if let Some(b) = bias_slice {
                        add_bias_rows(out, t, out_dim, 0, out_dim, b);
                    }
                    return;
                }
                LinearWeights::Q4 {
                    packed,
                    scales,
                    qbiases,
                    group_size: 64,
                }
                | LinearWeights::Q8 {
                    packed,
                    scales,
                    qbiases,
                    group_size: 64,
                } => {
                    let is_q4 = matches!(&self.weights, LinearWeights::Q4 { .. });
                    let ng = in_dim / 64;
                    let row_bytes = if is_q4 { in_dim / 2 } else { in_dim };
                    let out_ptr = out.as_mut_ptr() as usize;
                    // Each SpinPool worker dequantizes 64-row blocks into its L2-hot
                    // thread-local buffer and calls Accelerate cblas_sgemm directly into
                    // its disjoint column stripe of `out`. Zero cross-pool GCD contention
                    // and zero DRAM round-trip for dequantized weights!
                    const BN: usize = 64;
                    let n_tiles = out_dim.div_ceil(BN);
                    pool::parallel_for(n_tiles, 1, |t0, t1| {
                        thread_local! {
                            static TILE_W: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
                        }
                        TILE_W.with(|cell| {
                            let mut wbuf = cell.borrow_mut();
                            let need = BN * in_dim;
                            if wbuf.len() < need {
                                wbuf.resize(need, 0.0);
                            }
                            for tile in t0..t1 {
                                let r0 = tile * BN;
                                let nb = (out_dim - r0).min(BN);
                                let wslice = &mut wbuf[..nb * in_dim];
                                for j in 0..nb {
                                    let r = r0 + j;
                                    let dst = &mut wslice[j * in_dim..(j + 1) * in_dim];
                                    if is_q4 {
                                        dequant_q4_64_row(
                                            &packed[r * row_bytes..(r + 1) * row_bytes],
                                            &scales[r * ng..(r + 1) * ng],
                                            &qbiases[r * ng..(r + 1) * ng],
                                            dst,
                                        );
                                    } else {
                                        dequant_q8_64_row(
                                            &packed[r * row_bytes..(r + 1) * row_bytes],
                                            &scales[r * ng..(r + 1) * ng],
                                            &qbiases[r * ng..(r + 1) * ng],
                                            dst,
                                        );
                                    }
                                }
                                unsafe {
                                    cblas_sgemm(
                                        101,
                                        111,
                                        112,
                                        t as i32,
                                        nb as i32,
                                        in_dim as i32,
                                        1.0,
                                        x.as_ptr(),
                                        in_dim as i32,
                                        wslice.as_ptr(),
                                        in_dim as i32,
                                        0.0,
                                        (out_ptr as *mut f32).add(r0),
                                        out_dim as i32,
                                    );
                                    if let Some(b) = bias_slice {
                                        let out_mut =
                                            std::slice::from_raw_parts_mut(out_ptr as *mut f32, t * out_dim);
                                        add_bias_rows(out_mut, t, out_dim, r0, nb, b);
                                    }
                                }
                            }
                        });
                    });
                    return;
                }
                _ => {}
            }
        }

        // Portable fallback (Linux/Windows/WASM or T < 4): dequantize 4 weight rows at a time.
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
                                LinearWeights::Q4 {
                                    packed,
                                    scales,
                                    qbiases,
                                    ..
                                } => {
                                    let row_bytes = in_dim / 2;
                                    dequant_q4_64_row(
                                        &packed[row_idx * row_bytes..(row_idx + 1) * row_bytes],
                                        &scales[row_idx * ng..(row_idx + 1) * ng],
                                        &qbiases[row_idx * ng..(row_idx + 1) * ng],
                                        wslice,
                                    );
                                }
                                LinearWeights::Q8 {
                                    packed,
                                    scales,
                                    qbiases,
                                    ..
                                } => {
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

                pool::parallel_chunks_mut(&mut out_t, 4 * t, 32 * t, |elem_off, chunk| {
                    let r0 = elem_off / t;
                    let nr = chunk.len() / t;
                    compute_block(r0, nr, chunk);
                });

                for ti in 0..t {
                    let o_row = &mut out[ti * out_dim..(ti + 1) * out_dim];
                    for r in 0..out_dim {
                        o_row[r] = out_t[r * t + ti];
                    }
                }
                return;
            }
        }

        if t >= 4 {
            pool::parallel_chunks_mut(out, out_dim, out_dim, |elem_off, chunk| {
                let t0 = elem_off / out_dim;
                let nt = chunk.len() / out_dim;
                for j in 0..nt {
                    let ti = t0 + j;
                    let row_x = &x[ti * in_dim..(ti + 1) * in_dim];
                    let row_out = &mut chunk[j * out_dim..(j + 1) * out_dim];
                    self.matvec_seq(row_x, row_out);
                }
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
        let bias_slice = self.bias.as_deref();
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
                compute_group_sums(x, gs, &mut x_gsums[..ng]);
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim / 2;
                for (r, y) in out.iter_mut().enumerate().take(self.out_dim) {
                    let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                    let sr = &scales[r * ng..(r + 1) * ng];
                    let br = &qbiases[r * ng..(r + 1) * ng];
                    *y = dot_q4_row(x, x_gsums, pr, sr, br, gs)
                        + bias_slice.map_or(0.0, |b| b[r]);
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
                compute_group_sums(x, gs, &mut x_gsums[..ng]);
                let x_gsums = &x_gsums[..ng];
                let row_bytes = self.in_dim;
                for (r, y) in out.iter_mut().enumerate().take(self.out_dim) {
                    let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
                    let sr = &scales[r * ng..(r + 1) * ng];
                    let br = &qbiases[r * ng..(r + 1) * ng];
                    *y = dot_q8_row(x, x_gsums, pr, sr, br, gs)
                        + bias_slice.map_or(0.0, |b| b[r]);
                }
            }
            LinearWeights::F32 { weight } => {
                let in_dim = self.in_dim;
                for (r, y) in out.iter_mut().enumerate().take(self.out_dim) {
                    let wr = &weight[r * in_dim..(r + 1) * in_dim];
                    *y = dot_f32(x, wr) + bias_slice.map_or(0.0, |b| b[r]);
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
        unsafe {
            return dot_f32_neon(a, b);
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return dot_f32_wasm(a, b);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                return dot_f32_avx2(a, b);
            }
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
unsafe fn hsum256_ps(acc: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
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
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn hsum_f32x4(v: std::arch::wasm32::v128) -> f32 {
    use std::arch::wasm32::*;
    f32x4_extract_lane::<0>(v)
        + f32x4_extract_lane::<1>(v)
        + f32x4_extract_lane::<2>(v)
        + f32x4_extract_lane::<3>(v)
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
        let mut sum = hsum_f32x4(f32x4_add(acc0, acc1));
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
            unsafe {
                return dot_q4_64_neon(x, x_gsums, packed, scales, qbiases);
            }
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
            unsafe {
                return dot_q4_64_avx2(x, x_gsums, packed, scales, qbiases);
            }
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
        total +=
            *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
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
        let gdot = hsum256_ps(acc);
        total +=
            *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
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
                let q_0_15 =
                    u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
                let q_16_31 =
                    u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        lo, hi,
                    );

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
            let gdot = hsum_f32x4(f32x4_add(acc0, acc1));
            total += *scales.get_unchecked(g) * gdot
                + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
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
            unsafe {
                return dot_q8_64_neon(x, x_gsums, packed, scales, qbiases);
            }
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
            unsafe {
                return dot_q8_64_avx2(x, x_gsums, packed, scales, qbiases);
            }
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
            acc0 = vfmaq_f32(
                acc0,
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo))),
                vld1q_f32(xb),
            );
            acc1 = vfmaq_f32(
                acc1,
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo))),
                vld1q_f32(xb.add(4)),
            );
            acc2 = vfmaq_f32(
                acc2,
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi))),
                vld1q_f32(xb.add(8)),
            );
            acc3 = vfmaq_f32(
                acc3,
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi))),
                vld1q_f32(xb.add(12)),
            );
        }
        let gdot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        total +=
            *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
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
        let gdot = hsum256_ps(acc);
        total +=
            *scales.get_unchecked(g) * gdot + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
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
                acc0 = f32x4_add(
                    acc0,
                    f32x4_mul(
                        f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_lo)),
                        v128_load(xb as *const v128),
                    ),
                );
                acc1 = f32x4_add(
                    acc1,
                    f32x4_mul(
                        f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_lo)),
                        v128_load(xb.add(4) as *const v128),
                    ),
                );
                acc0 = f32x4_add(
                    acc0,
                    f32x4_mul(
                        f32x4_convert_u32x4(u32x4_extend_low_u16x8(u16_hi)),
                        v128_load(xb.add(8) as *const v128),
                    ),
                );
                acc1 = f32x4_add(
                    acc1,
                    f32x4_mul(
                        f32x4_convert_u32x4(u32x4_extend_high_u16x8(u16_hi)),
                        v128_load(xb.add(12) as *const v128),
                    ),
                );
            }
            let gdot = hsum_f32x4(f32x4_add(acc0, acc1));
            total += *scales.get_unchecked(g) * gdot
                + *qbiases.get_unchecked(g) * *x_gsums.get_unchecked(g);
        }
    }
    total
}

/// Compute 4 simultaneous dot products `[x·w0, x·w1, x·w2, x·w3]` reading `x` only ONCE!
#[inline]
pub fn dot4_f32(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            return dot4_f32_neon(x, w0, w1, w2, w3);
        }
    }
    #[allow(unreachable_code)]
    [
        dot_f32(x, w0),
        dot_f32(x, w1),
        dot_f32(x, w2),
        dot_f32(x, w3),
    ]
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
fn compute_group_sums(x: &[f32], gs: usize, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if gs == 64 {
        use std::arch::aarch64::*;
        unsafe {
            let px = x.as_ptr();
            for (g, dst) in out.iter_mut().enumerate() {
                let b = px.add(g * 64);
                let mut a0 = vld1q_f32(b);
                let mut a1 = vld1q_f32(b.add(4));
                let mut a2 = vld1q_f32(b.add(8));
                let mut a3 = vld1q_f32(b.add(12));
                for c in 1..4 {
                    let p = b.add(c * 16);
                    a0 = vaddq_f32(a0, vld1q_f32(p));
                    a1 = vaddq_f32(a1, vld1q_f32(p.add(4)));
                    a2 = vaddq_f32(a2, vld1q_f32(p.add(8)));
                    a3 = vaddq_f32(a3, vld1q_f32(p.add(12)));
                }
                *dst = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
            }
        }
        return;
    }
    for (g, dst) in out.iter_mut().enumerate() {
        let base = g * gs;
        let mut s = 0.0f32;
        for k in 0..gs {
            s += x[base + k];
        }
        *dst = s;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn deinterleave_x_neon(x: &[f32], x_even: &mut [f32], x_odd: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let px = x.as_ptr();
    let pe = x_even.as_mut_ptr();
    let po = x_odd.as_mut_ptr();
    let mut i = 0;
    let mut j = 0;
    while i + 8 <= n {
        let pair = vld2q_f32(px.add(i));
        vst1q_f32(pe.add(j), pair.0);
        vst1q_f32(po.add(j), pair.1);
        i += 8;
        j += 4;
    }
}

/// 4-row simultaneous ARM64 NEON Q4_64 matvec over pre-deinterleaved `(x_even, x_odd)`.
/// Reads `x_even` & `x_odd` ONCE per 4 rows instead of 4× `vld2q_f32`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn matvec_q4_64_neon_range(
    x_even: &[f32],
    x_odd: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    bias: Option<&[f32]>,
    row_bytes: usize,
    ng: usize,
    r0: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let n = out.len();
    let mut j = 0;
    unsafe {
        let mask_lo = vdupq_n_u8(0x0F);
        let pe = x_even.as_ptr();
        let po = x_odd.as_ptr();
        let pp_base = packed.as_ptr();
        let ps_base = scales.as_ptr();
        let pb_base = qbiases.as_ptr();

        while j + 4 <= n {
            let r = r0 + j;
            let p0 = pp_base.add(r * row_bytes);
            let p1 = pp_base.add((r + 1) * row_bytes);
            let p2 = pp_base.add((r + 2) * row_bytes);
            let p3 = pp_base.add((r + 3) * row_bytes);
            let s0 = ps_base.add(r * ng);
            let s1 = ps_base.add((r + 1) * ng);
            let s2 = ps_base.add((r + 2) * ng);
            let s3 = ps_base.add((r + 3) * ng);
            let b0 = pb_base.add(r * ng);
            let b1 = pb_base.add((r + 1) * ng);
            let b2 = pb_base.add((r + 2) * ng);
            let b3 = pb_base.add((r + 3) * ng);

            let mut tot0 = 0.0f32;
            let mut tot1 = 0.0f32;
            let mut tot2 = 0.0f32;
            let mut tot3 = 0.0f32;

            for g in 0..ng {
                let mut a0_lo = vdupq_n_f32(0.0);
                let mut a0_hi = vdupq_n_f32(0.0);
                let mut a1_lo = vdupq_n_f32(0.0);
                let mut a1_hi = vdupq_n_f32(0.0);
                let mut a2_lo = vdupq_n_f32(0.0);
                let mut a2_hi = vdupq_n_f32(0.0);
                let mut a3_lo = vdupq_n_f32(0.0);
                let mut a3_hi = vdupq_n_f32(0.0);

                for c in 0..2 {
                    let xoff = g * 32 + c * 16;
                    let xe0 = vld1q_f32(pe.add(xoff));
                    let xe1 = vld1q_f32(pe.add(xoff + 4));
                    let xe2 = vld1q_f32(pe.add(xoff + 8));
                    let xe3 = vld1q_f32(pe.add(xoff + 12));
                    let xo0 = vld1q_f32(po.add(xoff));
                    let xo1 = vld1q_f32(po.add(xoff + 4));
                    let xo2 = vld1q_f32(po.add(xoff + 8));
                    let xo3 = vld1q_f32(po.add(xoff + 12));
                    let boff = g * 32 + c * 16;

                    macro_rules! accum_q4 {
                        ($ptr:expr, $alo:ident, $ahi:ident) => {{
                            let bytes = vld1q_u8($ptr.add(boff));
                            let lo_u8 = vandq_u8(bytes, mask_lo);
                            let hi_u8 = vshrq_n_u8::<4>(bytes);
                            let lo_u16_0 = vmovl_u8(vget_low_u8(lo_u8));
                            let lo_u16_1 = vmovl_u8(vget_high_u8(lo_u8));
                            let hi_u16_0 = vmovl_u8(vget_low_u8(hi_u8));
                            let hi_u16_1 = vmovl_u8(vget_high_u8(hi_u8));
                            $alo = vfmaq_f32($alo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_0))), xe0);
                            $ahi = vfmaq_f32($ahi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_0))), xo0);
                            $alo = vfmaq_f32($alo, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_0))), xe1);
                            $ahi = vfmaq_f32($ahi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_0))), xo1);
                            $alo = vfmaq_f32($alo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_1))), xe2);
                            $ahi = vfmaq_f32($ahi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_1))), xo2);
                            $alo = vfmaq_f32($alo, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_1))), xe3);
                            $ahi = vfmaq_f32($ahi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_1))), xo3);
                        }};
                    }
                    accum_q4!(p0, a0_lo, a0_hi);
                    accum_q4!(p1, a1_lo, a1_hi);
                    accum_q4!(p2, a2_lo, a2_hi);
                    accum_q4!(p3, a3_lo, a3_hi);
                }

                let xs = *x_gsums.get_unchecked(g);
                tot0 += *s0.add(g) * vaddvq_f32(vaddq_f32(a0_lo, a0_hi)) + *b0.add(g) * xs;
                tot1 += *s1.add(g) * vaddvq_f32(vaddq_f32(a1_lo, a1_hi)) + *b1.add(g) * xs;
                tot2 += *s2.add(g) * vaddvq_f32(vaddq_f32(a2_lo, a2_hi)) + *b2.add(g) * xs;
                tot3 += *s3.add(g) * vaddvq_f32(vaddq_f32(a3_lo, a3_hi)) + *b3.add(g) * xs;
            }

            if let Some(b) = bias {
                tot0 += *b.get_unchecked(r);
                tot1 += *b.get_unchecked(r + 1);
                tot2 += *b.get_unchecked(r + 2);
                tot3 += *b.get_unchecked(r + 3);
            }
            out[j] = tot0;
            out[j + 1] = tot1;
            out[j + 2] = tot2;
            out[j + 3] = tot3;
            j += 4;
        }

        while j < n {
            let r = r0 + j;
            let p = pp_base.add(r * row_bytes);
            let s = ps_base.add(r * ng);
            let b = pb_base.add(r * ng);
            let mut tot = 0.0f32;
            for g in 0..ng {
                let mut alo = vdupq_n_f32(0.0);
                let mut ahi = vdupq_n_f32(0.0);
                for c in 0..2 {
                    let xoff = g * 32 + c * 16;
                    let bytes = vld1q_u8(p.add(xoff));
                    let lo_u8 = vandq_u8(bytes, mask_lo);
                    let hi_u8 = vshrq_n_u8::<4>(bytes);
                    let lo_u16_0 = vmovl_u8(vget_low_u8(lo_u8));
                    let lo_u16_1 = vmovl_u8(vget_high_u8(lo_u8));
                    let hi_u16_0 = vmovl_u8(vget_low_u8(hi_u8));
                    let hi_u16_1 = vmovl_u8(vget_high_u8(hi_u8));
                    alo = vfmaq_f32(alo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_0))), vld1q_f32(pe.add(xoff)));
                    ahi = vfmaq_f32(ahi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_0))), vld1q_f32(po.add(xoff)));
                    alo = vfmaq_f32(alo, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_0))), vld1q_f32(pe.add(xoff + 4)));
                    ahi = vfmaq_f32(ahi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_0))), vld1q_f32(po.add(xoff + 4)));
                    alo = vfmaq_f32(alo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_1))), vld1q_f32(pe.add(xoff + 8)));
                    ahi = vfmaq_f32(ahi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_1))), vld1q_f32(po.add(xoff + 8)));
                    alo = vfmaq_f32(alo, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_1))), vld1q_f32(pe.add(xoff + 12)));
                    ahi = vfmaq_f32(ahi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_1))), vld1q_f32(po.add(xoff + 12)));
                }
                tot += *s.add(g) * vaddvq_f32(vaddq_f32(alo, ahi))
                    + *b.add(g) * *x_gsums.get_unchecked(g);
            }
            if let Some(bv) = bias {
                tot += *bv.get_unchecked(r);
            }
            out[j] = tot;
            j += 1;
        }
    }
}

/// 4-row simultaneous ARM64 NEON Q8_64 matvec (reads `x` ONCE per 4 output rows).
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn matvec_q8_64_neon_range(
    x: &[f32],
    x_gsums: &[f32],
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    bias: Option<&[f32]>,
    row_bytes: usize,
    ng: usize,
    r0: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let n = out.len();
    let mut j = 0;
    unsafe {
        let px = x.as_ptr();
        let pp_base = packed.as_ptr();
        let ps_base = scales.as_ptr();
        let pb_base = qbiases.as_ptr();

        while j + 4 <= n {
            let r = r0 + j;
            let p0 = pp_base.add(r * row_bytes);
            let p1 = pp_base.add((r + 1) * row_bytes);
            let p2 = pp_base.add((r + 2) * row_bytes);
            let p3 = pp_base.add((r + 3) * row_bytes);
            let s0 = ps_base.add(r * ng);
            let s1 = ps_base.add((r + 1) * ng);
            let s2 = ps_base.add((r + 2) * ng);
            let s3 = ps_base.add((r + 3) * ng);
            let b0 = pb_base.add(r * ng);
            let b1 = pb_base.add((r + 1) * ng);
            let b2 = pb_base.add((r + 2) * ng);
            let b3 = pb_base.add((r + 3) * ng);

            let mut tot0 = 0.0f32;
            let mut tot1 = 0.0f32;
            let mut tot2 = 0.0f32;
            let mut tot3 = 0.0f32;

            for g in 0..ng {
                let mut a0_0 = vdupq_n_f32(0.0);
                let mut a0_1 = vdupq_n_f32(0.0);
                let mut a1_0 = vdupq_n_f32(0.0);
                let mut a1_1 = vdupq_n_f32(0.0);
                let mut a2_0 = vdupq_n_f32(0.0);
                let mut a2_1 = vdupq_n_f32(0.0);
                let mut a3_0 = vdupq_n_f32(0.0);
                let mut a3_1 = vdupq_n_f32(0.0);

                for c in 0..4 {
                    let off = g * 64 + c * 16;
                    let xv0 = vld1q_f32(px.add(off));
                    let xv1 = vld1q_f32(px.add(off + 4));
                    let xv2 = vld1q_f32(px.add(off + 8));
                    let xv3 = vld1q_f32(px.add(off + 12));

                    macro_rules! accum_q8 {
                        ($ptr:expr, $ac0:ident, $ac1:ident) => {{
                            let b = vld1q_u8($ptr.add(off));
                            let u16_lo = vmovl_u8(vget_low_u8(b));
                            let u16_hi = vmovl_u8(vget_high_u8(b));
                            $ac0 = vfmaq_f32($ac0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo))), xv0);
                            $ac1 = vfmaq_f32($ac1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo))), xv1);
                            $ac0 = vfmaq_f32($ac0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi))), xv2);
                            $ac1 = vfmaq_f32($ac1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi))), xv3);
                        }};
                    }
                    accum_q8!(p0, a0_0, a0_1);
                    accum_q8!(p1, a1_0, a1_1);
                    accum_q8!(p2, a2_0, a2_1);
                    accum_q8!(p3, a3_0, a3_1);
                }

                let xs = *x_gsums.get_unchecked(g);
                tot0 += *s0.add(g) * vaddvq_f32(vaddq_f32(a0_0, a0_1)) + *b0.add(g) * xs;
                tot1 += *s1.add(g) * vaddvq_f32(vaddq_f32(a1_0, a1_1)) + *b1.add(g) * xs;
                tot2 += *s2.add(g) * vaddvq_f32(vaddq_f32(a2_0, a2_1)) + *b2.add(g) * xs;
                tot3 += *s3.add(g) * vaddvq_f32(vaddq_f32(a3_0, a3_1)) + *b3.add(g) * xs;
            }

            if let Some(b) = bias {
                tot0 += *b.get_unchecked(r);
                tot1 += *b.get_unchecked(r + 1);
                tot2 += *b.get_unchecked(r + 2);
                tot3 += *b.get_unchecked(r + 3);
            }
            out[j] = tot0;
            out[j + 1] = tot1;
            out[j + 2] = tot2;
            out[j + 3] = tot3;
            j += 4;
        }

        while j < n {
            let r = r0 + j;
            let pr = &packed[r * row_bytes..(r + 1) * row_bytes];
            let sr = &scales[r * ng..(r + 1) * ng];
            let br = &qbiases[r * ng..(r + 1) * ng];
            let mut acc = dot_q8_64_neon(x, x_gsums, pr, sr, br);
            if let Some(b) = bias {
                acc += *b.get_unchecked(r);
            }
            out[j] = acc;
            j += 1;
        }
    }
}

#[cfg(target_os = "macos")]
#[inline]
fn add_bias_rows(out: &mut [f32], t: usize, out_dim: usize, r0: usize, nb: usize, bias: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let pb = bias.as_ptr().add(r0);
            for ti in 0..t {
                let po = out.as_mut_ptr().add(ti * out_dim + r0);
                let mut c = 0;
                while c + 4 <= nb {
                    let v = vaddq_f32(vld1q_f32(po.add(c)), vld1q_f32(pb.add(c)));
                    vst1q_f32(po.add(c), v);
                    c += 4;
                }
                while c < nb {
                    *po.add(c) += *pb.add(c);
                    c += 1;
                }
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for ti in 0..t {
        let row = &mut out[ti * out_dim + r0..ti * out_dim + r0 + nb];
        for c in 0..nb {
            row[c] += bias[r0 + c];
        }
    }
}

/// Vectorized `dst[i] += alpha * src[i]` (used in SDPA value accumulation & depthwise conv).
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let n = dst.len();
            let pd = dst.as_mut_ptr();
            let ps = src.as_ptr();
            let va = vdupq_n_f32(alpha);
            let mut i = 0;
            while i + 16 <= n {
                vst1q_f32(pd.add(i), vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i)), va));
                vst1q_f32(pd.add(i + 4), vfmaq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(ps.add(i + 4)), va));
                vst1q_f32(pd.add(i + 8), vfmaq_f32(vld1q_f32(pd.add(i + 8)), vld1q_f32(ps.add(i + 8)), va));
                vst1q_f32(pd.add(i + 12), vfmaq_f32(vld1q_f32(pd.add(i + 12)), vld1q_f32(ps.add(i + 12)), va));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(pd.add(i), vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i)), va));
                i += 4;
            }
            while i < n {
                *pd.add(i) += *ps.add(i) * alpha;
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..dst.len() {
        dst[i] += alpha * src[i];
    }
}

/// Vectorized `dst[i] += src[i] * w[i]` (used in Vocos depthwise conv with transposed `[K, C]` weights).
#[inline]
pub fn fma_slice_f32(dst: &mut [f32], src: &[f32], w: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert_eq!(dst.len(), w.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let n = dst.len();
            let pd = dst.as_mut_ptr();
            let ps = src.as_ptr();
            let pw = w.as_ptr();
            let mut i = 0;
            while i + 16 <= n {
                vst1q_f32(pd.add(i), vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i)), vld1q_f32(pw.add(i))));
                vst1q_f32(pd.add(i + 4), vfmaq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(ps.add(i + 4)), vld1q_f32(pw.add(i + 4))));
                vst1q_f32(pd.add(i + 8), vfmaq_f32(vld1q_f32(pd.add(i + 8)), vld1q_f32(ps.add(i + 8)), vld1q_f32(pw.add(i + 8))));
                vst1q_f32(pd.add(i + 12), vfmaq_f32(vld1q_f32(pd.add(i + 12)), vld1q_f32(ps.add(i + 12)), vld1q_f32(pw.add(i + 12))));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(pd.add(i), vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i)), vld1q_f32(pw.add(i))));
                i += 4;
            }
            while i < n {
                *pd.add(i) += *ps.add(i) * *pw.add(i);
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..dst.len() {
        dst[i] += src[i] * w[i];
    }
}

#[inline]
fn dequant_q4_64_row(packed: &[u8], scales: &[f32], qbiases: &[f32], out: &mut [f32]) {
    let ng = scales.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let mask_lo = vdupq_n_u8(0x0F);
            let pp = packed.as_ptr();
            let pd = out.as_mut_ptr();
            for g in 0..ng {
                let vs = vdupq_n_f32(*scales.get_unchecked(g));
                let vb = vdupq_n_f32(*qbiases.get_unchecked(g));
                for c in 0..2 {
                    let bytes = vld1q_u8(pp.add(g * 32 + c * 16));
                    let lo_u8 = vandq_u8(bytes, mask_lo);
                    let hi_u8 = vshrq_n_u8::<4>(bytes);
                    let lo_u16_0 = vmovl_u8(vget_low_u8(lo_u8));
                    let lo_u16_1 = vmovl_u8(vget_high_u8(lo_u8));
                    let hi_u16_0 = vmovl_u8(vget_low_u8(hi_u8));
                    let hi_u16_1 = vmovl_u8(vget_high_u8(hi_u8));
                    let dst = pd.add(g * 64 + c * 32);

                    let e0 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_0))), vs);
                    let o0 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_0))), vs);
                    vst2q_f32(dst, float32x4x2_t(e0, o0));

                    let e1 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_0))), vs);
                    let o1 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_0))), vs);
                    vst2q_f32(dst.add(8), float32x4x2_t(e1, o1));

                    let e2 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16_1))), vs);
                    let o2 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16_1))), vs);
                    vst2q_f32(dst.add(16), float32x4x2_t(e2, o2));

                    let e3 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16_1))), vs);
                    let o3 = vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16_1))), vs);
                    vst2q_f32(dst.add(24), float32x4x2_t(e3, o3));
                }
            }
        }
        return;
    }
    #[allow(unreachable_code)]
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
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let pp = packed.as_ptr();
            let pd = out.as_mut_ptr();
            for g in 0..ng {
                let vs = vdupq_n_f32(*scales.get_unchecked(g));
                let vb = vdupq_n_f32(*qbiases.get_unchecked(g));
                for c in 0..4 {
                    let b = vld1q_u8(pp.add(g * 64 + c * 16));
                    let u16_lo = vmovl_u8(vget_low_u8(b));
                    let u16_hi = vmovl_u8(vget_high_u8(b));
                    let dst = pd.add(g * 64 + c * 16);
                    vst1q_f32(dst, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo))), vs));
                    vst1q_f32(dst.add(4), vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo))), vs));
                    vst1q_f32(dst.add(8), vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi))), vs));
                    vst1q_f32(dst.add(12), vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi))), vs));
                }
            }
        }
        return;
    }
    #[allow(unreachable_code)]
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
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let px = x.as_ptr();
            let pw = weight.as_ptr();
            let po = out.as_mut_ptr();
            let vinv = vdupq_n_f32(inv);
            let mut i = 0;
            while i + 16 <= n {
                vst1q_f32(po.add(i), vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vinv), vld1q_f32(pw.add(i))));
                vst1q_f32(po.add(i + 4), vmulq_f32(vmulq_f32(vld1q_f32(px.add(i + 4)), vinv), vld1q_f32(pw.add(i + 4))));
                vst1q_f32(po.add(i + 8), vmulq_f32(vmulq_f32(vld1q_f32(px.add(i + 8)), vinv), vld1q_f32(pw.add(i + 8))));
                vst1q_f32(po.add(i + 12), vmulq_f32(vmulq_f32(vld1q_f32(px.add(i + 12)), vinv), vld1q_f32(pw.add(i + 12))));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(po.add(i), vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vinv), vld1q_f32(pw.add(i))));
                i += 4;
            }
            while i < n {
                *po.add(i) = *px.add(i) * inv * *pw.add(i);
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let px = x.as_mut_ptr();
            let pw = weight.as_ptr();
            let vinv = vdupq_n_f32(inv);
            let mut i = 0;
            while i + 8 <= n {
                vst1q_f32(px.add(i), vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vinv), vld1q_f32(pw.add(i))));
                vst1q_f32(px.add(i + 4), vmulq_f32(vmulq_f32(vld1q_f32(px.add(i + 4)), vinv), vld1q_f32(pw.add(i + 4))));
                i += 8;
            }
            while i < n {
                *px.add(i) = *px.add(i) * inv * *pw.add(i);
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        x[i] = x[i] * inv * weight[i];
    }
}

#[inline(always)]
fn mean_and_inv_std(x: &[f32], eps: f32) -> (f32, f32) {
    let n = x.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let px = x.as_ptr();
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 8 <= n {
                s0 = vaddq_f32(s0, vld1q_f32(px.add(i)));
                s1 = vaddq_f32(s1, vld1q_f32(px.add(i + 4)));
                i += 8;
            }
            let mut sum = vaddvq_f32(vaddq_f32(s0, s1));
            while i < n {
                sum += *px.add(i);
                i += 1;
            }
            let mean = sum / (n as f32);
            let vmean = vdupq_n_f32(mean);
            let mut v0 = vdupq_n_f32(0.0);
            let mut v1 = vdupq_n_f32(0.0);
            i = 0;
            while i + 8 <= n {
                let d0 = vsubq_f32(vld1q_f32(px.add(i)), vmean);
                let d1 = vsubq_f32(vld1q_f32(px.add(i + 4)), vmean);
                v0 = vfmaq_f32(v0, d0, d0);
                v1 = vfmaq_f32(v1, d1, d1);
                i += 8;
            }
            let mut var = vaddvq_f32(vaddq_f32(v0, v1));
            while i < n {
                let d = *px.add(i) - mean;
                var += d * d;
                i += 1;
            }
            return (mean, 1.0 / (var / (n as f32) + eps).sqrt());
        }
    }
    #[allow(unreachable_code)]
    {
        let mean = x.iter().sum::<f32>() / (n as f32);
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>();
        (mean, 1.0 / (var / (n as f32) + eps).sqrt())
    }
}

#[inline]
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let (mean, inv) = mean_and_inv_std(x, eps);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let px = x.as_ptr();
            let pw = weight.as_ptr();
            let pb = bias.as_ptr();
            let po = out.as_mut_ptr();
            let vmean = vdupq_n_f32(mean);
            let vinv = vdupq_n_f32(inv);
            let mut i = 0;
            while i + 8 <= n {
                let d0 = vmulq_f32(vsubq_f32(vld1q_f32(px.add(i)), vmean), vinv);
                let d1 = vmulq_f32(vsubq_f32(vld1q_f32(px.add(i + 4)), vmean), vinv);
                vst1q_f32(po.add(i), vfmaq_f32(vld1q_f32(pb.add(i)), d0, vld1q_f32(pw.add(i))));
                vst1q_f32(po.add(i + 4), vfmaq_f32(vld1q_f32(pb.add(i + 4)), d1, vld1q_f32(pw.add(i + 4))));
                i += 8;
            }
            while i < n {
                *po.add(i) = (*px.add(i) - mean) * inv * *pw.add(i) + *pb.add(i);
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

#[inline]
pub fn layer_norm_no_affine(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let (mean, inv) = mean_and_inv_std(x, eps);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let px = x.as_ptr();
            let po = out.as_mut_ptr();
            let vmean = vdupq_n_f32(mean);
            let vinv = vdupq_n_f32(inv);
            let mut i = 0;
            while i + 8 <= n {
                vst1q_f32(po.add(i), vmulq_f32(vsubq_f32(vld1q_f32(px.add(i)), vmean), vinv));
                vst1q_f32(po.add(i + 4), vmulq_f32(vsubq_f32(vld1q_f32(px.add(i + 4)), vmean), vinv));
                i += 8;
            }
            while i < n {
                *po.add(i) = (*px.add(i) - mean) * inv;
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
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

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn exp_f32_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.33654)), vdupq_n_f32(88.72284));
    let log2e = vdupq_n_f32(1.4426950408889634);
    let n = vrndnq_f32(vmulq_f32(x, log2e));
    let r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125));
    let r = vfmsq_f32(r, n, vdupq_n_f32(1.428606765330187e-6));
    let mut p = vdupq_n_f32(0.0013888889);
    p = vfmaq_f32(vdupq_n_f32(0.008333334), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.041666668), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    let ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(ni));
    vmulq_f32(p, pow2n)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn gelu_exact_neon_slice(x: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let px = x.as_mut_ptr();
    let inv_sqrt2 = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);
    let c_p = vdupq_n_f32(0.3275911);
    let a1 = vdupq_n_f32(0.254829592);
    let a2 = vdupq_n_f32(-0.284496736);
    let a3 = vdupq_n_f32(1.421413741);
    let a4 = vdupq_n_f32(-1.453152027);
    let a5 = vdupq_n_f32(1.061405429);
    let one = vdupq_n_f32(1.0);
    let half = vdupq_n_f32(0.5);
    let sign_mask = vdupq_n_u32(0x8000_0000);
    let mut i = 0;
    while i + 4 <= n {
        let vx = vld1q_f32(px.add(i));
        let z = vmulq_f32(vx, inv_sqrt2);
        let az = vabsq_f32(z);
        let t = vdivq_f32(one, vfmaq_f32(one, c_p, az));
        let mut poly = vfmaq_f32(a4, a5, t);
        poly = vfmaq_f32(a3, poly, t);
        poly = vfmaq_f32(a2, poly, t);
        poly = vfmaq_f32(a1, poly, t);
        let e = exp_f32_neon(vnegq_f32(vmulq_f32(az, az)));
        let y_abs = vsubq_f32(one, vmulq_f32(vmulq_f32(poly, t), e));
        // Copy sign of z onto y_abs
        let sign_bits = vandq_u32(vreinterpretq_u32_f32(z), sign_mask);
        let erf_z = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(y_abs), sign_bits));
        let res = vmulq_f32(vmulq_f32(half, vx), vaddq_f32(one, erf_z));
        vst1q_f32(px.add(i), res);
        i += 4;
    }
    while i < n {
        *px.add(i) = gelu_exact(*px.add(i));
        i += 1;
    }
}

/// Parallel + SIMD exact GELU in-place over a slice (huge speedup for Vocos `mid`).
#[inline]
pub fn gelu_slice_inplace(x: &mut [f32]) {
    pool::parallel_chunks_mut(x, 64, 4096, |_, sub| {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            gelu_exact_neon_slice(sub);
            return;
        }
        #[allow(unreachable_code)]
        for v in sub.iter_mut() {
            *v = gelu_exact(*v);
        }
    });
}

/// Vectorized `x[i] = silu(x[i])` in-place.
#[inline]
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = x.len();
        unsafe {
            let px = x.as_mut_ptr();
            let one = vdupq_n_f32(1.0);
            let mut i = 0;
            while i + 4 <= n {
                let v = vld1q_f32(px.add(i));
                let s = vdivq_f32(v, vaddq_f32(one, exp_f32_neon(vnegq_f32(v))));
                vst1q_f32(px.add(i), s);
                i += 4;
            }
            while i < n {
                *px.add(i) = silu(*px.add(i));
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

/// Vectorized `out[i] = silu(gate[i]) * up[i]`.
#[inline]
pub fn silu_mul_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let pg = gate.as_ptr();
            let pu = up.as_ptr();
            let po = out.as_mut_ptr();
            let one = vdupq_n_f32(1.0);
            let mut i = 0;
            while i + 4 <= n {
                let g = vld1q_f32(pg.add(i));
                let u = vld1q_f32(pu.add(i));
                let s = vdivq_f32(g, vaddq_f32(one, exp_f32_neon(vnegq_f32(g))));
                vst1q_f32(po.add(i), vmulq_f32(s, u));
                i += 4;
            }
            while i < n {
                *po.add(i) = silu(*pg.add(i)) * *pu.add(i);
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// Vectorized `out[i] *= sigmoid(gate[i])`.
#[inline]
pub fn sigmoid_mul_inplace(out: &mut [f32], gate: &[f32]) {
    let n = out.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let po = out.as_mut_ptr();
            let pg = gate.as_ptr();
            let one = vdupq_n_f32(1.0);
            let mut i = 0;
            while i + 4 <= n {
                let o = vld1q_f32(po.add(i));
                let g = vld1q_f32(pg.add(i));
                let sig = vdivq_f32(one, vaddq_f32(one, exp_f32_neon(vnegq_f32(g))));
                vst1q_f32(po.add(i), vmulq_f32(o, sig));
                i += 4;
            }
            while i < n {
                *po.add(i) *= sigmoid(*pg.add(i));
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] *= sigmoid(gate[i]);
    }
}

/// Vectorized `dst[i] += src[i]`.
#[inline]
pub fn add_slice_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        unsafe {
            let pd = dst.as_mut_ptr();
            let ps = src.as_ptr();
            let mut i = 0;
            while i + 8 <= n {
                vst1q_f32(pd.add(i), vaddq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i))));
                vst1q_f32(pd.add(i + 4), vaddq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(ps.add(i + 4))));
                i += 8;
            }
            while i < n {
                *pd.add(i) += *ps.add(i);
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        dst[i] += src[i];
    }
}

/// Precompute `(cos, sin)` tables for position `pos` once, to reuse across all heads & layers.
#[inline]
pub fn precompute_rope(pos: usize, inv_freq: &[f32], cos_out: &mut [f32], sin_out: &mut [f32]) {
    let p = pos as f32;
    for (k, &freq) in inv_freq.iter().enumerate() {
        let (s, c) = (p * freq).sin_cos();
        cos_out[k] = c;
        sin_out[k] = s;
    }
}

/// Apply interleaved partial RoPE in-place using precomputed `(cos, sin)`.
#[inline]
pub fn apply_partial_rope_precomputed(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    for k in 0..cos.len() {
        let c = cos[k];
        let s = sin[k];
        let x0 = vec[2 * k];
        let x1 = vec[2 * k + 1];
        vec[2 * k] = x0 * c - x1 * s;
        vec[2 * k + 1] = x0 * s + x1 * c;
    }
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
