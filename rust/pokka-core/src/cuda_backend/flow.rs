use super::driver::{CudaStream, DeviceBuffer};
use super::kernels::{Kernels, Linear};
use crate::cuda_launch;
use crate::PokkaModel;

pub(super) struct Block {
    pub(super) w: DeviceBuffer,
    pub(super) b: DeviceBuffer,
    pub(super) up: Linear,
    pub(super) down: Linear,
}

pub(super) struct Flow {
    pub(super) eos: Linear,
    pub(super) input: Linear,
    pub(super) cond: Linear,
    pub(super) ada: Linear,
    pub(super) time: DeviceBuffer,
    pub(super) blocks: Vec<Block>,
    pub(super) output: Linear,
    pub(super) mean: DeviceBuffer,
    pub(super) stddev: DeviceBuffer,
    pub(super) h: DeviceBuffer,
    pub(super) h2: DeviceBuffer,
    pub(super) y: DeviceBuffer,
    pub(super) mods: DeviceBuffer,
    pub(super) u: DeviceBuffer,
    pub(super) mid: DeviceBuffer,
    pub(super) delta: DeviceBuffer,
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
                w: g.data(&b.in_ln_w)?,
                b: g.data(&b.in_ln_b)?,
                up: linear_q8(&b.mlp0, 768, 768)?,
                down: linear_q8(&b.mlp2, 768, 768)?,
            });
        }
        let cond_dim = m.config.arch.cond_dim();
        let eos = linear(&m.out_eos, cond_dim, 1, true)?;
        let cond = linear(&f.cond_embed, cond_dim, 768, false)?;
        let output = linear(&f.final_linear, 768, 32, true)?;
        if eos.bits != 32 || output.bits != 32 || !matches!(cond.bits, 16 | 8) {
            return Err("unsupported CUDA flow weight format".into());
        }
        let width = (3 * blocks.len() + 2) * 768;
        let buf = || g.scratch(768 * 4);
        Ok(Self {
            eos,
            input: linear(&f.input_proj, 32, 768, true)?,
            cond,
            ada: linear_q8(&f.fused_adaln, 768, width)?,
            time: g.data(&f.t_const)?,
            blocks,
            output,
            mean: g.data(&m.emb_mean)?,
            stddev: g.data(&m.emb_std)?,
            h: buf()?,
            h2: buf()?,
            y: buf()?,
            mods: g.scratch(4 * width)?,
            u: buf()?,
            mid: buf()?,
            delta: buf()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        g: &Kernels,
        s: &CudaStream,
        step_state: &DeviceBuffer,
        z_half: &DeviceBuffer,
        noise: &DeviceBuffer,
        prev: &DeviceBuffer,
        frames: &DeviceBuffer,
        eos: &DeviceBuffer,
    ) -> Result<(), String> {
        let p = g.p();
        self.input
            .flow(g, s, noise, &self.h, step_state, true, false)?;
        cuda_launch!(
            s, p.flow_cond_eos_act, (self.cond.n / 8 + 1, 1), 64;
            z_half.ptr, self.cond.weight.ptr, self.cond.affine.ptr, self.cond.bias.ptr,
            self.time.ptr, self.y.ptr, self.eos.weight.ptr, self.eos.bias.ptr,
            eos.ptr, step_state.ptr,
            self.cond.k as u32, self.cond.n as u32, self.cond.bits
        )?;
        self.ada
            .flow(g, s, &self.y, &self.mods, step_state, false, false)?;

        let fuse_blocks = self
            .blocks
            .iter()
            .all(|b| matches!(b.up.bits, 8 | 16) && b.up.n == 768);
        if fuse_blocks {
            let mut h_cur = &self.h;
            let mut h_alt = &self.h2;
            for (i, l) in self.blocks.iter().enumerate() {
                if l.up.bits == 8 {
                    let flags = 1u32 | if l.up.gs16 { 2 } else { 0 };
                    cuda_launch!(
                        s, p.flow_norm_mv_q8_silu, (768 / 4, 1), 128;
                        h_cur.ptr, self.delta.ptr, self.mods.ptr, l.w.ptr, l.b.ptr, h_alt.ptr,
                        l.up.weight.ptr, l.up.affine.ptr, l.up.bias.ptr, self.mid.ptr,
                        768u32, i as u32, flags
                    )?;
                } else {
                    cuda_launch!(
                        s, p.flow_norm_mv_f16_silu, (768 / 8, 1), 128;
                        h_cur.ptr, self.delta.ptr, self.mods.ptr, l.w.ptr, l.b.ptr, h_alt.ptr,
                        l.up.weight.ptr, l.up.bias.ptr, self.mid.ptr,
                        768u32, i as u32
                    )?;
                }
                if i > 0 {
                    std::mem::swap(&mut h_cur, &mut h_alt);
                }
                l.down
                    .flow(g, s, &self.mid, &self.delta, step_state, false, false)?;
            }
            cuda_launch!(
                s, p.flow_norm_output_finish, (8, 1), 128;
                h_cur.ptr, self.delta.ptr, self.mods.ptr, self.output.weight.ptr, self.output.bias.ptr,
                noise.ptr, prev.ptr, frames.ptr, self.mean.ptr, self.stddev.ptr,
                step_state.ptr, self.blocks.len() as u32
            )?;
            return Ok(());
        }

        for i in 0..=self.blocks.len() {
            let block = self.blocks.get(i);
            let (w, b) = block.map_or((&self.time, &self.time), |l| (&l.w, &l.b));
            cuda_launch!(
                s, p.flow_norm, (1, 1), 192;
                self.h.ptr, self.mods.ptr, w.ptr, b.ptr, self.u.ptr, self.delta.ptr,
                i as u32, u32::from(block.is_some())
            )?;
            if let Some(l) = block {
                l.up.flow(g, s, &self.u, &self.mid, step_state, false, true)?;
                l.down
                    .flow(g, s, &self.mid, &self.delta, step_state, false, false)?;
            }
        }
        cuda_launch!(
            s, p.flow_output_finish, (8, 1), 128;
            self.u.ptr, self.output.weight.ptr, self.output.bias.ptr, noise.ptr,
            prev.ptr, frames.ptr, self.mean.ptr, self.stddev.ptr, step_state.ptr
        )
    }
}
