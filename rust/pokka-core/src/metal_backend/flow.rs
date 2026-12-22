use super::kernels::{Kernels, Linear, Pass};
use crate::PokkaModel;
use metal::Buffer;

pub(super) struct Block {
    pub(super) w: Buffer,
    pub(super) b: Buffer,
    pub(super) up: Linear,
    pub(super) down: Linear,
}

pub(super) struct Flow {
    pub(super) eos: Linear,
    pub(super) input: Linear,
    pub(super) cond: Linear,
    pub(super) ada: Linear,
    pub(super) time: Buffer,
    pub(super) blocks: Vec<Block>,
    pub(super) output: Linear,
    pub(super) mean: Buffer,
    pub(super) stddev: Buffer,
    pub(super) h: Buffer,
    pub(super) h2: Buffer,
    pub(super) y: Buffer,
    pub(super) mods: Buffer,
    pub(super) u: Buffer,
    pub(super) mid: Buffer,
    pub(super) delta: Buffer,
}
impl Flow {
    pub fn new(g: &Kernels, m: &PokkaModel) -> Result<Self, String> {
        let f = &m.flow_net;
        let mut blocks = Vec::new();
        let linear = |l: &crate::ops::QLinear, k, n, f32_weights: bool| {
            if (l.in_dim, l.out_dim) != (k, n) {
                return Err("unexpected flow dimensions".into());
            }
            Linear::new(g, l, f32_weights)
        };
        let linear_q8 = |l: &crate::ops::QLinear, k, n| {
            if (l.in_dim, l.out_dim) != (k, n) {
                return Err("unexpected flow dimensions".into());
            }
            Linear::new_q8_16(g, l)
        };
        for b in &f.res_blocks {
            if b.in_ln_w.len() != 768 || b.in_ln_b.len() != 768 {
                return Err("invalid flow normalization".into());
            }
            blocks.push(Block {
                w: g.data(&b.in_ln_w),
                b: g.data(&b.in_ln_b),
                up: linear_q8(&b.mlp0, 768, 768)?,
                down: linear_q8(&b.mlp2, 768, 768)?,
            });
        }
        let cond_dim = m.config.arch.cond_dim();
        let eos = linear(&m.out_eos, cond_dim, 1, true)?;
        let cond = linear(&f.cond_embed, cond_dim, 768, false)?;
        let output = linear(&f.final_linear, 768, 32, true)?;
        if eos.bits != 32 || output.bits != 32 || !matches!(cond.bits, 16 | 8) {
            return Err("unsupported Metal flow weight format".into());
        }
        let width = (3 * blocks.len() + 2) * 768;
        let buf = || g.scratch(768 * 4);
        Ok(Self {
            eos,
            input: linear(&f.input_proj, 32, 768, true)?,
            cond,
            ada: linear_q8(&f.fused_adaln, 768, width)?,
            time: g.data(&f.t_const),
            blocks,
            output,
            mean: g.data(&m.emb_mean),
            stddev: g.data(&m.emb_std),
            h: buf(),
            h2: buf(),
            y: buf(),
            mods: g.scratch(4 * width),
            u: buf(),
            mid: buf(),
            delta: buf(),
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        p: &Pass,
        step: usize,
        z_half: &Buffer,
        noise: &Buffer,
        prev: &Buffer,
        frames: &Buffer,
        eos: &Buffer,
    ) {
        let pipes = p.kernels.p();
        self.input.flow(p, noise, &self.h, step, false);
        // Fused half->float z read + cond_embed + time_add + silu + out_eos -> eos[step].
        p.dispatch(
            &pipes.flow_cond_eos_act,
            &[
                z_half,
                &self.cond.weight,
                &self.cond.affine,
                &self.cond.bias,
                &self.time,
                &self.y,
                &self.eos.weight,
                &self.eos.bias,
                eos,
            ],
            &[
                self.cond.k as u32,
                self.cond.n as u32,
                step as u32,
                self.cond.bits,
            ],
            self.cond.n / 8 + 1,
            1,
            64,
        );
        self.ada.flow(p, &self.y, &self.mods, 0, false);
        let fuse_blocks = self
            .blocks
            .iter()
            .all(|b| matches!(b.up.bits, 8 | 16) && b.up.n == 768);
        if fuse_blocks {
            // Double-buffered residual state (h_cur <-> h_alt): fuses ALL 7 flow_norm dispatches!
            let mut h_cur = &self.h;
            let mut h_alt = &self.h2;
            for (i, l) in self.blocks.iter().enumerate() {
                if l.up.bits == 8 {
                    let flags = 1u32 | if l.up.gs16 { 2 } else { 0 };
                    p.dispatch(
                        &pipes.flow_norm_mv_q8_silu,
                        &[
                            h_cur,
                            &self.delta,
                            &self.mods,
                            &l.w,
                            &l.b,
                            h_alt,
                            &l.up.weight,
                            &l.up.affine,
                            &l.up.bias,
                            &self.mid,
                        ],
                        &[768, 768, i as u32, flags],
                        768 / 8,
                        1,
                        128,
                    );
                } else {
                    p.dispatch(
                        &pipes.flow_norm_mv_f16_silu,
                        &[
                            h_cur,
                            &self.delta,
                            &self.mods,
                            &l.w,
                            &l.b,
                            h_alt,
                            &l.up.weight,
                            &l.up.bias,
                            &self.mid,
                        ],
                        &[768, 768, i as u32, 1],
                        768 / 8,
                        1,
                        128,
                    );
                }
                if i > 0 {
                    std::mem::swap(&mut h_cur, &mut h_alt);
                }
                l.down.flow(p, &self.mid, &self.delta, 0, false);
            }
            p.dispatch(
                &pipes.flow_norm_output_finish,
                &[
                    h_cur,
                    &self.delta,
                    &self.mods,
                    &self.output.weight,
                    &self.output.bias,
                    noise,
                    prev,
                    frames,
                    &self.mean,
                    &self.stddev,
                ],
                &[step as u32, self.blocks.len() as u32],
                8,
                1,
                128,
            );
            return;
        }
        for i in 0..=self.blocks.len() {
            let block = self.blocks.get(i);
            let (w, b) = block.map_or((&self.time, &self.time), |l| (&l.w, &l.b));
            p.dispatch(
                &pipes.flow_norm,
                &[&self.h, &self.mods, w, b, &self.u, &self.delta],
                &[i as u32, block.is_some() as u32],
                1,
                1,
                192,
            );
            if let Some(l) = block {
                l.up.flow(p, &self.u, &self.mid, 0, true);
                l.down.flow(p, &self.mid, &self.delta, 0, false);
            }
        }
        p.dispatch(
            &pipes.flow_output_finish,
            &[
                &self.u,
                &self.output.weight,
                &self.output.bias,
                noise,
                prev,
                frames,
                &self.mean,
                &self.stddev,
            ],
            &[step as u32],
            8,
            1,
            128,
        );
    }
}
