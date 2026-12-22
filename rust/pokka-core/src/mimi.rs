//! Pokka 1.0 Mimi reference encoder. Activations are time-major throughout.
use crate::{
    ops,
    safetensors::{DType, SafeTensors},
};

use ndarray::{Array2, ArrayView2, ShapeBuilder};
type Matrix = Array2<f32>;

/// MLX uses f32 accumulators but stores each intermediate in the bundle's
/// precision. In particular, bias addition is separate from convolution.
#[derive(Clone, Copy)]
struct Precision {
    fp16: bool,
}
impl Precision {
    #[inline(always)]
    fn round(self, x: f32) -> f32 {
        if self.fp16 {
            half::f16::from_f32(x).to_f32()
        } else {
            x
        }
    }
    fn cast(self, x: &mut Matrix) {
        if self.fp16 {
            x.mapv_inplace(|v| self.round(v));
        }
    }
    fn elu(self, x: f32) -> f32 {
        if x >= 0. {
            x
        } else if self.fp16 {
            self.round(self.round(x.exp()) - 1.)
        } else {
            x.exp_m1()
        }
    }
}

// Each output frame is independent. Split large projections by time so
// workers share the same weights and never reduce across threads.
fn project(x: ArrayView2<f32>, weights: &Matrix) -> Matrix {
    let mut y = Matrix::zeros((x.nrows(), weights.nrows()));
    let width = weights.nrows();
    let min_rows = x
        .nrows()
        .div_ceil(crate::pool::max_workers())
        .max(32)
        .next_multiple_of(8);
    crate::pool::parallel_chunks_mut(
        y.as_slice_mut().unwrap(),
        width,
        min_rows * width,
        |elem_off, chunk| {
            let start = elem_off / width;
            let n = chunk.len() / width;
            let src = x.slice(ndarray::s![start..start + n, ..]);
            let mut dest = ndarray::ArrayViewMut2::from_shape((n, width), chunk).unwrap();
            ndarray::linalg::general_mat_mul(1., &src, &weights.t(), 0., &mut dest);
        },
    );
    y
}

fn load(st: &SafeTensors, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let (actual, data) = st.load_f32(&format!("mimi.{name}"))?;
    if actual != shape {
        return Err(format!("invalid Mimi shape for {name}: {actual:?}"));
    }
    Ok(data)
}

pub(crate) struct Conv {
    pub(crate) weight: Matrix,
    pub(crate) bias: Option<Vec<f32>>,
    pub(crate) stride: usize,
    pub(crate) kernel: usize,
}
impl Conv {
    fn new(
        st: &SafeTensors,
        name: &str,
        input: usize,
        output: usize,
        kernel: usize,
        stride: usize,
        bias: bool,
    ) -> Result<Self, String> {
        let data = load(
            st,
            &format!("{name}.conv.conv.weight"),
            &[output, kernel, input],
        )?;
        Ok(Self {
            weight: Matrix::from_shape_vec((output, kernel * input), data).unwrap(),
            bias: if bias {
                Some(load(st, &format!("{name}.conv.conv.bias"), &[output])?)
            } else {
                None
            },
            stride,
            kernel,
        })
    }
    fn forward(&self, x: &Matrix, precision: Precision) -> Result<Matrix, String> {
        let channels = x.ncols();
        let left = (self.kernel - self.stride) * channels;
        let mut padded = Vec::with_capacity(left + x.len());
        padded.resize(left, 0.);
        // Only the final bias-free latent downsampler uses edge padding.
        if self.bias.is_none() {
            for row in padded.chunks_exact_mut(channels) {
                row.copy_from_slice(x.row(0).as_slice().unwrap());
            }
        }
        padded.extend_from_slice(x.as_slice().unwrap());
        let rows = x.nrows() / self.stride;
        // Overlapping read-only windows avoid materializing an im2col matrix.
        let windows = ArrayView2::from_shape(
            (rows, self.kernel * channels).strides((self.stride * channels, 1)),
            &padded,
        )
        .unwrap();
        let mut y = project(windows, &self.weight);
        if let Some(bias) = &self.bias {
            for row in y.as_slice_mut().unwrap().chunks_exact_mut(bias.len()) {
                for (v, b) in row.iter_mut().zip(bias) {
                    *v = precision.round(precision.round(*v) + b);
                }
            }
        } else {
            precision.cast(&mut y);
        }
        Ok(y)
    }
}

pub(crate) struct Block {
    pub(crate) norm: [(Vec<f32>, Vec<f32>); 2],
    pub(crate) scale: [Vec<f32>; 2],
    pub(crate) qkv: Matrix,
    pub(crate) out: Matrix,
    pub(crate) up: Matrix,
    pub(crate) down: Matrix,
}

impl Block {
    fn new(st: &SafeTensors, index: usize) -> Result<Self, String> {
        let get = |name: &str, shape: &[usize]| {
            load(
                st,
                &format!("encoder_transformer.transformer.layers.{index}.{name}"),
                shape,
            )
        };
        let linear = |name: &str, o, i| -> Result<Matrix, String> {
            Ok(Matrix::from_shape_vec((o, i), get(&format!("{name}.weight"), &[o, i])?).unwrap())
        };
        let norm = |n| -> Result<_, String> {
            Ok((
                get(&format!("norm{n}.weight"), &[512])?,
                get(&format!("norm{n}.bias"), &[512])?,
            ))
        };
        Ok(Self {
            norm: [norm(1)?, norm(2)?],
            scale: [
                get("layer_scale_1.scale", &[512])?,
                get("layer_scale_2.scale", &[512])?,
            ],
            qkv: linear("self_attn.in_proj", 1536, 512)?,
            out: linear("self_attn.out_proj", 512, 512)?,
            up: linear("gating.linear1", 2048, 512)?,
            down: linear("gating.linear2", 512, 2048)?,
        })
    }
    fn attention(&self, x: &Matrix, precision: Precision) -> Matrix {
        let mut projected = project(x.view(), &self.qkv);
        precision.cast(&mut projected);
        let qkv = projected.as_slice_mut().unwrap();
        let freq: [f32; 32] = std::array::from_fn(|i| 10000f32.powf(-(i as f32) / 32.));
        for (pos, row) in qkv.chunks_exact_mut(1536).enumerate() {
            for head in row[..1024].chunks_exact_mut(64) {
                ops::apply_partial_rope_inplace(head, pos, &freq);
            }
        }
        precision.cast(&mut projected);
        let qkv = projected.as_slice().unwrap();
        let mut y = Matrix::zeros(x.dim());
        for (pos, row) in y.as_slice_mut().unwrap().chunks_exact_mut(512).enumerate() {
            let start = (pos + 1).saturating_sub(250);
            for (h, head) in row.chunks_exact_mut(64).enumerate() {
                let offset = pos * 1536 + h * 64;
                let q = &qkv[offset..offset + 64];
                let mut scores = [0.; 250];
                let scores = &mut scores[..pos + 1 - start];
                for (j, score) in scores.iter_mut().enumerate() {
                    let k = (start + j) * 1536 + 512 + h * 64;
                    *score = ops::dot_f32(q, &qkv[k..k + 64]) * 0.125;
                }
                ops::softmax_inplace(scores);
                for (j, &score) in scores.iter().enumerate() {
                    let v = (start + j) * 1536 + 1024 + h * 64;
                    for (a, b) in head.iter_mut().zip(&qkv[v..v + 64]) {
                        *a += score * b;
                    }
                }
            }
        }
        precision.cast(&mut y);
        project(y.view(), &self.out)
    }
    fn forward(&self, x: &mut Matrix, precision: Precision) {
        let mut n = Matrix::zeros(x.dim());
        for (i, (weight, bias)) in self.norm.iter().enumerate() {
            for (src, dst) in x.outer_iter().zip(n.outer_iter_mut()) {
                ops::layer_norm(
                    src.as_slice().unwrap(),
                    weight,
                    bias,
                    1e-5,
                    dst.into_slice().unwrap(),
                );
            }
            precision.cast(&mut n);
            let y = if i == 0 {
                self.attention(&n, precision)
            } else {
                let mut hidden = project(n.view(), &self.up);
                hidden.mapv_inplace(|v| precision.round(ops::gelu_exact(precision.round(v))));
                project(hidden.view(), &self.down)
            };
            for ((a, b), scale) in x.iter_mut().zip(y.iter()).zip(self.scale[i].iter().cycle()) {
                *a = precision.round(*a + precision.round(precision.round(*b) * scale));
            }
        }
    }
}

pub(crate) struct CpuMimiEncoder {
    precision: Precision,
    pub(crate) input: Conv,
    pub(crate) stages: Vec<[Conv; 3]>,
    pub(crate) output: Conv,
    pub(crate) blocks: [Block; 2],
    pub(crate) downsample: Conv,
}

impl CpuMimiEncoder {
    fn encode(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        let p = self.precision;
        let elu = |x| p.elu(x);
        let mut padded = Matrix::zeros((samples.len().next_multiple_of(1920), 1));
        padded.as_slice_mut().unwrap()[..samples.len()].copy_from_slice(samples);
        p.cast(&mut padded);
        let mut x = self.input.forward(&padded, p)?;
        for [a, b, down] in &self.stages {
            let mut residual = a.forward(&x.mapv(elu), p)?;
            residual.mapv_inplace(elu);
            x += &b.forward(&residual, p)?;
            p.cast(&mut x);
            x.mapv_inplace(elu);
            x = down.forward(&x, p)?;
        }
        x.mapv_inplace(elu);
        x = self.output.forward(&x, p)?;
        for block in &self.blocks {
            block.forward(&mut x, p);
        }
        Ok(self.downsample.forward(&x, p)?.into_raw_vec_and_offset().0)
    }
}

enum Backend {
    Cpu(CpuMimiEncoder),
    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    Metal(crate::metal_backend::MimiMetalEncoder),
}

pub struct MimiEncoder {
    backend: Backend,
}
impl MimiEncoder {
    fn from_safetensors(st: &SafeTensors<'_>) -> Result<Self, String> {
        let mut stages = Vec::new();
        for (i, stride) in [4, 5, 6].into_iter().enumerate() {
            let d = 64 << i;
            let name = format!("encoder.layers.{i}");
            stages.push([
                Conv::new(
                    st,
                    &format!("{name}.residuals.0.block.0"),
                    d,
                    d / 2,
                    3,
                    1,
                    true,
                )?,
                Conv::new(
                    st,
                    &format!("{name}.residuals.0.block.1"),
                    d / 2,
                    d,
                    1,
                    1,
                    true,
                )?,
                Conv::new(
                    st,
                    &format!("{name}.downsample"),
                    d,
                    d * 2,
                    2 * stride,
                    stride,
                    true,
                )?,
            ]);
        }
        Ok(Self {
            backend: Backend::Cpu(CpuMimiEncoder {
                precision: Precision {
                    fp16: st.info("mimi.encoder.init_conv1d.conv.conv.weight")?.dtype == DType::F16,
                },
                input: Conv::new(st, "encoder.init_conv1d", 1, 64, 7, 1, true)?,
                stages,
                output: Conv::new(st, "encoder.final_conv1d", 512, 512, 3, 1, true)?,
                blocks: [Block::new(st, 0)?, Block::new(st, 1)?],
                downsample: Conv::new(st, "downsample.conv", 512, 32, 32, 16, false)?,
            }),
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let st = SafeTensors::parse(bytes)?;
        Self::from_safetensors(&st)
    }

    /// Load Mimi encoder weights directly from a safetensors file without reading
    /// the rest of the bundle into RAM.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let st = SafeTensors::open(path)?;
        Self::from_safetensors(&st)
    }
    /// Upload the full Mimi encoder (SEANet convs, encoder transformer, and
    /// latent downsampler) onto Metal for single-command-buffer GPU execution.
    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    pub fn with_metal(self) -> Result<Self, String> {
        match self.backend {
            Backend::Cpu(ref cpu) if cpu.precision.fp16 => Ok(Self {
                backend: Backend::Metal(crate::metal_backend::MimiMetalEncoder::new(cpu)?),
            }),
            _ => Ok(self),
        }
    }
    /// Encode mono 24 kHz samples into one 32-dimensional vector per 80 ms.
    pub fn encode(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        if samples.is_empty() || !samples.iter().all(|s| s.is_finite()) {
            return Err("expected nonempty finite reference audio".into());
        }
        match &self.backend {
            Backend::Cpu(cpu) => cpu.encode(samples),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::Metal(gpu) => gpu.encode(samples),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn precision_follows_encoder_weights() {
        let half = Precision { fp16: true };
        let full = Precision { fp16: false };
        // Both addends are representable in half. Rounding the dot product
        // before adding the bias changes the result by one ULP at 1.0.
        let delta = 1.0 / 2048.0;
        let conv = Conv {
            weight: array![[1., delta]],
            bias: Some(vec![delta]),
            stride: 1,
            kernel: 1,
        };
        let input = array![[1., 1.]];
        assert_eq!(conv.forward(&input, half).unwrap()[[0, 0]], 1.);
        assert_eq!(conv.forward(&input, full).unwrap()[[0, 0]], 1. + 2. * delta);
        assert_eq!(half.elu(-0.0001), 0.);
        assert_eq!(full.elu(-0.0001), (-0.0001_f32).exp_m1());
    }

    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn metal_mimi_encoder_parity() {
        fn rand_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    *seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = (((*seed >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                    half::f16::from_f32(u * scale).to_f32()
                })
                .collect()
        }
        fn make_conv(
            seed: &mut u64,
            c_in: usize,
            c_out: usize,
            kernel: usize,
            stride: usize,
            bias: bool,
        ) -> Conv {
            let scale = 0.35 / ((c_in * kernel) as f32).sqrt();
            Conv {
                weight: Matrix::from_shape_vec(
                    (c_out, kernel * c_in),
                    rand_vec(seed, c_out * kernel * c_in, scale),
                )
                .unwrap(),
                bias: bias.then(|| rand_vec(seed, c_out, 0.02)),
                stride,
                kernel,
            }
        }
        fn make_block(seed: &mut u64) -> Block {
            let lin = |s: &mut u64, o: usize, i: usize| {
                let scale = 0.35 / (i as f32).sqrt();
                Matrix::from_shape_vec((o, i), rand_vec(s, o * i, scale)).unwrap()
            };
            Block {
                norm: [
                    (
                        rand_vec(seed, 512, 0.2)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect(),
                        rand_vec(seed, 512, 0.02),
                    ),
                    (
                        rand_vec(seed, 512, 0.2)
                            .into_iter()
                            .map(|v| 1.0 + v)
                            .collect(),
                        rand_vec(seed, 512, 0.02),
                    ),
                ],
                scale: [rand_vec(seed, 512, 0.1), rand_vec(seed, 512, 0.1)],
                qkv: lin(seed, 1536, 512),
                out: lin(seed, 512, 512),
                up: lin(seed, 2048, 512),
                down: lin(seed, 512, 2048),
            }
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut stages = Vec::new();
        for (i, stride) in [4, 5, 6].into_iter().enumerate() {
            let d = 64 << i;
            stages.push([
                make_conv(&mut seed, d, d / 2, 3, 1, true),
                make_conv(&mut seed, d / 2, d, 1, 1, true),
                make_conv(&mut seed, d, d * 2, 2 * stride, stride, true),
            ]);
        }
        let cpu = CpuMimiEncoder {
            precision: Precision { fp16: true },
            input: make_conv(&mut seed, 1, 64, 7, 1, true),
            stages,
            output: make_conv(&mut seed, 512, 512, 3, 1, true),
            blocks: [make_block(&mut seed), make_block(&mut seed)],
            downsample: make_conv(&mut seed, 512, 32, 32, 16, false),
        };
        let gpu = crate::metal_backend::MimiMetalEncoder::new(&cpu).unwrap();

        // Exercise 1-frame (<1920), 3-frame, and 17-frame (T3 = 272 > window 250) clips.
        for n_samples in [500usize, 4340, 32_000] {
            let audio: Vec<f32> = (0..n_samples)
                .map(|i| ((i as f32) * 0.031).sin() * 0.4 + ((i as f32) * 0.073).cos() * 0.2)
                .collect();
            let ref_out = cpu.encode(&audio).unwrap();
            let got_out = gpu.encode(&audio).unwrap();
            assert_eq!(ref_out.len(), got_out.len());
            assert!(got_out.iter().all(|v| v.is_finite()));
            let mut max_abs = 0.0f32;
            let mut sq_err = 0.0f64;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in ref_out.iter().zip(&got_out) {
                let d = (a - b).abs();
                if d > max_abs {
                    max_abs = d;
                }
                sq_err += (d as f64) * (d as f64);
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
            }
            let rms = (sq_err / ref_out.len() as f64).sqrt();
            let cos = dot / (na.sqrt() * nb.sqrt());
            eprintln!("synthetic Mimi parity (n={n_samples}): max_abs={max_abs:.6}, rms={rms:.6}, cos={cos:.8}");
            assert!(
                max_abs < 2e-2,
                "max_abs={max_abs} too large for n={n_samples}"
            );
            assert!(rms < 2e-3, "rms={rms} too large for n={n_samples}");
            assert!(cos > 0.9999, "cos={cos} too low for n={n_samples}");
        }
    }
}
