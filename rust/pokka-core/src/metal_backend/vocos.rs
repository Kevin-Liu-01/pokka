use super::kernels::{Kernels, Linear, Pass};
use crate::{ops::QLinear, PokkaModel};
use metal::Buffer;

// One latent produces eight 240-sample hops. Each convolution consumes
// exactly the history it needs, including the per-layer right padding.
const DIM: usize = 640;
const HOPS: usize = 8;
const RING: usize = 256;
const TILE: usize = 64; // Eight frames or the shorter EOS flush.
pub(super) struct Block {
    pub(super) kernel: Buffer,
    pub(super) bias: Buffer,
    pub(super) norm: [Buffer; 2],
    pub(super) up: Linear,
    pub(super) down: Linear,
    pub(super) gamma: Buffer,
    pub(super) history: Buffer,
    pub(super) right: usize,
}
pub(super) struct Vocos {
    pub(super) pre: Buffer,
    pub(super) bias: Buffer,
    pub(super) pre_norm: [Buffer; 2],
    pub(super) up: Linear,
    pub(super) up_norm: [Buffer; 2],
    pub(super) blocks: Vec<Block>,
    pub(super) last: [Buffer; 2],
    pub(super) head: Linear,
    pub(super) twiddle: Buffer,
    pub(super) window: Buffer,
    pub(super) tmp: Buffer,
    pub(super) norm: Buffer,
    pub(super) expanded: Buffer,
    pub(super) h: Buffer,
    pub(super) mid: Buffer,
    pub(super) spec: Buffer,
    pub(super) windows: Buffer,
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
            return Err("unsupported Metal vocoder layout".into());
        }
        let norm = |w: &[f32], b: &[f32]| -> Result<_, String> {
            if w.len() != DIM || b.len() != DIM {
                return Err("invalid Vocos normalization".into());
            }
            Ok([g.data(w), g.data(b)])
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
                kernel: g.data(&v.dw_weights_t[idx]),
                bias: g.data(&b.dwconv.bias),
                norm: norm(&b.norm_w, &b.norm_b)?,
                up: matrix(&b.pwconv1, DIM, 1920)?,
                down: matrix(&b.pwconv2, 1920, DIM)?,
                gamma: g.data(&b.gamma),
                history: ring(),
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
            pre: g.data(&v.pre_conv.weight),
            bias: g.data(&v.pre_conv.bias),
            pre_norm: norm(&v.pre_norm_w, &v.pre_norm_b)?,
            up: matrix(&v.up_proj, DIM, 5120)?,
            up_norm: norm(&v.up_norm_w, &v.up_norm_b)?,
            blocks,
            last: norm(&v.final_norm_w, &v.final_norm_b)?,
            head: matrix(&v.head, DIM, 962)?,
            twiddle: g.data(&twiddle),
            window: g.data(&v.window_norm),
            tmp: buf(DIM),
            norm: buf(DIM),
            expanded: buf(DIM),
            h: ring(),
            mid: buf(1920),
            spec: buf(962),
            windows: g.scratch(RING * 960 * 4),
        })
    }

    // Only outputs before the lookahead are committed. For an EOS inside
    // a speculative batch, restart at its first pending row at each layer
    // with a zero right boundary, overwriting speculative history.
    pub fn encode(
        &self,
        p: &Pass,
        frames: &Buffer,
        from: usize,
        end: usize,
        flush: bool,
        pcm: &Buffer,
    ) -> usize {
        let pipes = p.kernels.p();
        let mut start = from.saturating_sub(1);
        let mut stop = if flush { end } else { end.saturating_sub(1) };
        let rows = stop - start;
        let norm =
            |x: &Buffer, w: &[Buffer; 2], dst: &Buffer, mode: u32, start: usize, n: usize| {
                p.dispatch(
                    &pipes.voc_norm,
                    &[x, &w[0], &w[1], dst, &w[0], &w[1]],
                    &[start as u32, 0, mode, 0],
                    n,
                    1,
                    160,
                );
            };
        p.dispatch(
            &pipes.pre_conv,
            &[frames, &self.pre, &self.bias, &self.tmp],
            &[start as u32, end as u32],
            10,
            rows,
            64,
        );
        norm(&self.tmp, &self.pre_norm, &self.norm, 0, 0, rows);
        self.up.apply(p, &self.norm, &self.expanded, rows);
        start *= HOPS;
        stop *= HOPS;
        norm(
            &self.expanded,
            &self.up_norm,
            &self.h,
            3,
            start,
            stop - start,
        );
        let mut input = &self.h;
        for b in &self.blocks {
            let available = stop;
            start = start.saturating_sub(b.right);
            if !flush {
                stop = stop.saturating_sub(b.right);
            }
            let n = stop - start;
            p.dispatch(
                &pipes.voc_norm,
                &[
                    input, &b.norm[0], &b.norm[1], &self.norm, &b.kernel, &b.bias,
                ],
                &[start as u32, available as u32, 1, (6 - b.right) as u32],
                n,
                1,
                160,
            );
            if !b.up.apply_q8_gelu(p, &self.norm, &self.mid, n) {
                b.up.apply(p, &self.norm, &self.mid, n);
                p.dispatch(&pipes.gelu, &[&self.mid], &[], n * 30, 1, 64);
            }
            if !b
                .down
                .apply_q8_vocos_res(p, &self.mid, &b.history, input, &b.gamma, n, start)
            {
                b.down.apply(p, &self.mid, &self.tmp, n);
                p.dispatch(
                    &pipes.residual,
                    &[input, &self.tmp, &b.gamma, &b.history],
                    &[start as u32],
                    10,
                    n,
                    64,
                );
            }
            input = &b.history;
        }
        norm(input, &self.last, &self.norm, 2, start, stop - start);
        self.head.apply(p, &self.norm, &self.spec, stop - start);
        p.dispatch(
            &pipes.inverse_fft,
            &[&self.spec, &self.twiddle, &self.window, &self.windows],
            &[start as u32],
            stop - start,
            1,
            128,
        );
        let first = start.max(2);
        let count = (stop + if flush { 2 } else { 0 }).saturating_sub(first);
        p.dispatch(
            &pipes.overlap,
            &[&self.windows, pcm],
            &[first as u32, stop as u32],
            4,
            count,
            64,
        );
        count * 240
    }
}
