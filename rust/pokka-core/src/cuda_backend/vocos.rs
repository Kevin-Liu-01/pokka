use super::driver::{CudaStream, DeviceBuffer};
use super::kernels::{Kernels, Linear};
use crate::cuda_launch;
use crate::{ops::QLinear, PokkaModel};

const DIM: usize = 640;
const HOPS: usize = 8;
const RING: usize = 256;
const TILE: usize = 64;

pub(super) struct Block {
    pub(super) kernel: DeviceBuffer,
    pub(super) bias: DeviceBuffer,
    pub(super) norm: [DeviceBuffer; 2],
    pub(super) up: Linear,
    pub(super) down: Linear,
    pub(super) gamma: DeviceBuffer,
    pub(super) history: DeviceBuffer,
    pub(super) right: usize,
}

pub(super) struct Vocos {
    pub(super) pre: DeviceBuffer,
    pub(super) bias: DeviceBuffer,
    pub(super) pre_norm: [DeviceBuffer; 2],
    pub(super) up: Linear,
    pub(super) up_norm: [DeviceBuffer; 2],
    pub(super) blocks: Vec<Block>,
    pub(super) last: [DeviceBuffer; 2],
    pub(super) head: Linear,
    pub(super) twiddle: DeviceBuffer,
    pub(super) window: DeviceBuffer,
    pub(super) tmp: DeviceBuffer,
    pub(super) norm: DeviceBuffer,
    pub(super) expanded: DeviceBuffer,
    pub(super) h: DeviceBuffer,
    pub(super) mid: DeviceBuffer,
    pub(super) spec: DeviceBuffer,
    pub(super) windows: DeviceBuffer,
}

impl Vocos {
    pub fn new(g: &Kernels, m: &PokkaModel) -> Result<Self, String> {
        let v = &m.vocos;
        let c = &v.cfg;
        if (
            c.dim,
            c.in_dim,
            c.upsample_factor,
            c.n_fft,
            c.hop_length,
            c.pre_right_pad,
            c.istft_lookahead_hops,
        ) != (640, 32, 8, 960, 240, 1, 2)
            || (c.log_mag_min, c.log_mag_max) != (-12., 6.)
            || c.lookahead_frames != 2
            || v.blocks.iter().map(|b| b.dwconv.right_pad).sum::<usize>() != 6
            || v.pre_conv.weight.len() != DIM * 96
            || v.pre_conv.bias.len() != DIM
        {
            return Err("unsupported CUDA vocoder layout".into());
        }
        let norm = |w: &[f32], b: &[f32]| -> Result<[DeviceBuffer; 2], String> {
            if w.len() != DIM || b.len() != DIM {
                return Err("invalid Vocos normalization".into());
            }
            Ok([g.data(w)?, g.data(b)?])
        };
        let matrix = |l: &QLinear, k, n| {
            if (l.in_dim, l.out_dim) != (k, n) {
                return Err("invalid Vocos matrix".into());
            }
            Linear::new(g, l, false)
        };
        let ring = || g.scratch(RING * DIM * 2);
        let mut blocks = Vec::new();
        for (idx, b) in v.blocks.iter().enumerate() {
            if b.dwconv.weight.len() != 7 * DIM
                || b.dwconv.bias.len() != DIM
                || b.gamma.len() != DIM
            {
                return Err("invalid Vocos block".into());
            }
            blocks.push(Block {
                kernel: g.data(&v.dw_weights_t[idx])?,
                bias: g.data(&b.dwconv.bias)?,
                norm: norm(&b.norm_w, &b.norm_b)?,
                up: matrix(&b.pwconv1, DIM, 1920)?,
                down: matrix(&b.pwconv2, 1920, DIM)?,
                gamma: g.data(&b.gamma)?,
                history: ring()?,
                right: b.dwconv.right_pad,
            });
        }
        let twiddle: Vec<_> = (0..960)
            .flat_map(|i| {
                let (s, c) = (std::f64::consts::TAU * i as f64 / 960.).sin_cos();
                [c as f32, s as f32]
            })
            .collect();
        let buf = |width| g.scratch(TILE * width * 2);
        Ok(Self {
            pre: g.data(&v.pre_conv.weight)?,
            bias: g.data(&v.pre_conv.bias)?,
            pre_norm: norm(&v.pre_norm_w, &v.pre_norm_b)?,
            up: matrix(&v.up_proj, DIM, 5120)?,
            up_norm: norm(&v.up_norm_w, &v.up_norm_b)?,
            blocks,
            last: norm(&v.final_norm_w, &v.final_norm_b)?,
            head: matrix(&v.head, DIM, 962)?,
            twiddle: g.data(&twiddle)?,
            window: g.data(&v.window_norm)?,
            tmp: buf(DIM)?,
            norm: buf(DIM)?,
            expanded: buf(DIM)?,
            h: ring()?,
            mid: buf(1920)?,
            spec: buf(962)?,
            windows: g.scratch(RING * 960 * 4)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        g: &Kernels,
        s: &CudaStream,
        frames: &DeviceBuffer,
        from: usize,
        end: usize,
        flush: bool,
        pcm: &DeviceBuffer,
    ) -> Result<usize, String> {
        let p = g.p();
        let mut start = from.saturating_sub(1);
        let mut stop = if flush { end } else { end.saturating_sub(1) };
        let rows = stop - start;
        let norm = |x: &DeviceBuffer,
                    w: &[DeviceBuffer; 2],
                    dst: &DeviceBuffer,
                    mode: u32,
                    st: usize,
                    n: usize|
         -> Result<(), String> {
            cuda_launch!(
                s, p.voc_norm, (n, 1), 160;
                x.ptr, w[0].ptr, w[1].ptr, dst.ptr, w[0].ptr, w[1].ptr,
                st as u32, 0u32, mode, 0u32
            )
        };
        cuda_launch!(
            s, p.pre_conv, (10, rows), 64;
            frames.ptr, self.pre.ptr, self.bias.ptr, self.tmp.ptr,
            start as u32, end as u32
        )?;
        norm(&self.tmp, &self.pre_norm, &self.norm, 0, 0, rows)?;
        self.up.apply(g, s, &self.norm, &self.expanded, rows)?;
        start *= HOPS;
        stop *= HOPS;
        norm(&self.expanded, &self.up_norm, &self.h, 3, start, stop - start)?;
        let mut input = &self.h;
        for b in &self.blocks {
            let available = stop;
            start = start.saturating_sub(b.right);
            if !flush {
                stop = stop.saturating_sub(b.right);
            }
            let n = stop - start;
            cuda_launch!(
                s, p.voc_norm, (n, 1), 160;
                input.ptr, b.norm[0].ptr, b.norm[1].ptr, self.norm.ptr, b.kernel.ptr, b.bias.ptr,
                start as u32, available as u32, 1u32, (6 - b.right) as u32
            )?;
            if !b.up.apply_q8_gelu(g, s, &self.norm, &self.mid, n)? {
                b.up.apply(g, s, &self.norm, &self.mid, n)?;
                cuda_launch!(s, p.gelu, (n * 30, 1), 64; self.mid.ptr)?;
            }
            if !b
                .down
                .apply_q8_vocos_res(g, s, &self.mid, &b.history, input, &b.gamma, n, start)?
            {
                b.down.apply(g, s, &self.mid, &self.tmp, n)?;
                cuda_launch!(
                    s, p.residual, (10, n), 64;
                    input.ptr, self.tmp.ptr, b.gamma.ptr, b.history.ptr, start as u32
                )?;
            }
            input = &b.history;
        }
        norm(input, &self.last, &self.norm, 2, start, stop - start)?;
        self.head.apply(g, s, &self.norm, &self.spec, stop - start)?;
        cuda_launch!(
            s, p.inverse_fft, (stop - start, 1), 128;
            self.spec.ptr, self.twiddle.ptr, self.window.ptr, self.windows.ptr, start as u32
        )?;
        let first = start.max(2);
        let count = (stop + if flush { 2 } else { 0 }).saturating_sub(first);
        cuda_launch!(
            s, p.overlap, (4, count), 64;
            self.windows.ptr, pcm.ptr, first as u32, stop as u32
        )?;
        Ok(count * 240)
    }
}
