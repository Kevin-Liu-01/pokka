use super::driver::{as_bytes, CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer, PinnedBuffer};
use super::kernels::decompress_ptx;
use crate::cuda_launch;
use crate::mimi::CpuMimiEncoder;
use half::f16;
use std::sync::{Arc, Mutex};

const FLAG_IN_ELU: u32 = 1;
const FLAG_BIAS: u32 = 2;
const FLAG_RES_ADD: u32 = 4;
const FLAG_OUT_ELU: u32 = 8;
const FLAG_OUT_GELU: u32 = 16;
const FLAG_LAYERSCALE_RES: u32 = 32;
const FLAG_EDGE_PAD: u32 = 64;
const FLAG_OUT_F32: u32 = 128;

struct MimiPipes {
    init_conv: CudaFunction,
    conv_32x32: CudaFunction,
    layernorm: CudaFunction,
    rope: CudaFunction,
    attention: CudaFunction,
}

struct GpuConv {
    weight: DeviceBuffer,
    bias: DeviceBuffer,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
}

struct GpuBlock {
    norm: [[DeviceBuffer; 2]; 2],
    scale: [DeviceBuffer; 2],
    qkv: DeviceBuffer,
    out: DeviceBuffer,
    up: DeviceBuffer,
    down: DeviceBuffer,
}

struct Scratch {
    cap_frames: usize,
    input_host: PinnedBuffer<f32>,
    input_pcm: DeviceBuffer,
    buf_a: DeviceBuffer,
    buf_b: DeviceBuffer,
    buf_c: DeviceBuffer,
    out_latents: DeviceBuffer,
    out_host: PinnedBuffer<f32>,
}

impl Scratch {
    fn new(ctx: &Arc<CudaContext>, cap_frames: usize) -> Result<Self, String> {
        let cap = cap_frames.max(64);
        Ok(Self {
            cap_frames: cap,
            input_host: PinnedBuffer::alloc(ctx, cap * 1920)?,
            input_pcm: DeviceBuffer::alloc(ctx, cap * 1920 * 4)?,
            buf_a: DeviceBuffer::alloc(ctx, cap * 1920 * 64 * 2)?,
            buf_b: DeviceBuffer::alloc(ctx, cap * 1920 * 64 * 2)?,
            buf_c: DeviceBuffer::alloc(ctx, cap * 1920 * 32 * 2)?,
            out_latents: DeviceBuffer::alloc(ctx, cap * 32 * 4)?,
            out_host: PinnedBuffer::alloc(ctx, cap * 32)?,
        })
    }
}

pub(crate) struct MimiCudaEncoder {
    ctx: Arc<CudaContext>,
    _module: CudaModule,
    stream: CudaStream,
    pipes: MimiPipes,
    dummy_f32: DeviceBuffer,
    input: GpuConv,
    stages: [[GpuConv; 3]; 3],
    output: GpuConv,
    blocks: [GpuBlock; 2],
    downsample: GpuConv,
    scratch: Mutex<Option<Scratch>>,
}

impl MimiCudaEncoder {
    pub fn new(cpu: &CpuMimiEncoder) -> Result<Self, String> {
        let ctx = CudaContext::new(0)?;
        let ptx = decompress_ptx(include_bytes!("mimi.ptx.gz"))?;
        let module = CudaModule::load_ptx(&ctx, &ptx)?;
        let stream = CudaStream::new(&ctx)?;
        let pipes = MimiPipes {
            init_conv: module.function("mimi_init_conv")?,
            conv_32x32: module.function("mimi_conv_32x32")?,
            layernorm: module.function("mimi_layernorm")?,
            rope: module.function("mimi_rope")?,
            attention: module.function("mimi_attention")?,
        };
        let upload_f32 = |x: &[f32]| DeviceBuffer::from_bytes(&ctx, as_bytes(x));
        let upload_f16 = |x: &[f32]| {
            let bits: Vec<u16> = x.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            DeviceBuffer::from_bytes(&ctx, as_bytes(&bits))
        };
        let dummy_f32 = upload_f32(&[0f32; 4])?;
        let upload_conv = |c: &crate::mimi::Conv| -> Result<GpuConv, String> {
            let c_out = c.weight.nrows();
            let c_in = c.weight.ncols() / c.kernel;
            let weight = upload_f16(c.weight.as_slice().unwrap())?;
            let bias = match &c.bias {
                Some(b) => upload_f32(b)?,
                None => upload_f32(&[0f32; 4])?,
            };
            Ok(GpuConv {
                weight,
                bias,
                c_in,
                c_out,
                kernel: c.kernel,
                stride: c.stride,
            })
        };
        let stages = [
            [
                upload_conv(&cpu.stages[0][0])?,
                upload_conv(&cpu.stages[0][1])?,
                upload_conv(&cpu.stages[0][2])?,
            ],
            [
                upload_conv(&cpu.stages[1][0])?,
                upload_conv(&cpu.stages[1][1])?,
                upload_conv(&cpu.stages[1][2])?,
            ],
            [
                upload_conv(&cpu.stages[2][0])?,
                upload_conv(&cpu.stages[2][1])?,
                upload_conv(&cpu.stages[2][2])?,
            ],
        ];
        let upload_block = |b: &crate::mimi::Block| -> Result<GpuBlock, String> {
            Ok(GpuBlock {
                norm: [
                    [upload_f32(&b.norm[0].0)?, upload_f32(&b.norm[0].1)?],
                    [upload_f32(&b.norm[1].0)?, upload_f32(&b.norm[1].1)?],
                ],
                scale: [upload_f32(&b.scale[0])?, upload_f32(&b.scale[1])?],
                qkv: upload_f16(b.qkv.as_slice().unwrap())?,
                out: upload_f16(b.out.as_slice().unwrap())?,
                up: upload_f16(b.up.as_slice().unwrap())?,
                down: upload_f16(b.down.as_slice().unwrap())?,
            })
        };
        Ok(Self {
            input: upload_conv(&cpu.input)?,
            stages,
            output: upload_conv(&cpu.output)?,
            blocks: [upload_block(&cpu.blocks[0])?, upload_block(&cpu.blocks[1])?],
            downsample: upload_conv(&cpu.downsample)?,
            dummy_f32,
            pipes,
            stream,
            _module: module,
            ctx,
            scratch: Mutex::new(None),
        })
    }

    pub fn encode(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        self.ctx.make_current()?;
        let n_samples = samples.len();
        let frames = n_samples.div_ceil(1920);
        let t0 = frames * 1920;
        let t3 = frames * 16;

        let mut guard = self
            .scratch
            .lock()
            .map_err(|_| "CUDA Mimi scratch mutex poisoned".to_string())?;
        if guard.as_ref().is_none_or(|s| s.cap_frames < frames) {
            *guard = Some(Scratch::new(&self.ctx, frames)?);
        }
        let sc = guard.as_mut().unwrap();
        sc.input_host.as_mut_slice()[..n_samples].copy_from_slice(samples);
        sc.input_pcm
            .copy_from_host_async(sc.input_host.as_bytes(n_samples), &self.stream)?;

        let s = &self.stream;
        let run_conv = |c: &GpuConv,
                        x: &DeviceBuffer,
                        res: &DeviceBuffer,
                        y_half: &DeviceBuffer,
                        y_f32: &DeviceBuffer,
                        t_out: usize,
                        flags: u32|
         -> Result<(), String> {
            cuda_launch!(
                s, self.pipes.conv_32x32, (c.c_out / 32, t_out.div_ceil(32)), 128;
                x.ptr, c.weight.ptr, c.bias.ptr, res.ptr, y_half.ptr, y_f32.ptr,
                c.c_in as u32, c.c_out as u32, c.kernel as u32, c.stride as u32,
                (c.kernel - c.stride) as u32, t_out as u32, flags
            )
        };
        let run_linear = |w: &DeviceBuffer,
                          bias_or_scale: &DeviceBuffer,
                          x: &DeviceBuffer,
                          res: &DeviceBuffer,
                          y: &DeviceBuffer,
                          c_in: usize,
                          c_out: usize,
                          rows: usize,
                          flags: u32|
         -> Result<(), String> {
            cuda_launch!(
                s, self.pipes.conv_32x32, (c_out / 32, rows.div_ceil(32)), 128;
                x.ptr, w.ptr, bias_or_scale.ptr, res.ptr, y.ptr, self.dummy_f32.ptr,
                c_in as u32, c_out as u32, 1u32, 1u32, 0u32, rows as u32, flags
            )
        };

        // 1. Initial Conv1d
        cuda_launch!(
            s, self.pipes.init_conv, (t0.div_ceil(16), 1), 64;
            sc.input_pcm.ptr, self.input.weight.ptr, self.input.bias.ptr, sc.buf_a.ptr,
            n_samples as u32, t0 as u32
        )?;

        // 2. Three SEANet residual + downsample stages
        let mut t = t0;
        for [a, b, down] in &self.stages {
            run_conv(
                a,
                &sc.buf_a,
                &sc.buf_a,
                &sc.buf_c,
                &self.dummy_f32,
                t,
                FLAG_IN_ELU | FLAG_BIAS | FLAG_OUT_ELU,
            )?;
            run_conv(
                b,
                &sc.buf_c,
                &sc.buf_a,
                &sc.buf_b,
                &self.dummy_f32,
                t,
                FLAG_BIAS | FLAG_RES_ADD | FLAG_OUT_ELU,
            )?;
            t /= down.stride;
            run_conv(
                down,
                &sc.buf_b,
                &sc.buf_b,
                &sc.buf_a,
                &self.dummy_f32,
                t,
                FLAG_BIAS,
            )?;
        }

        // 3. Final encoder Conv1d
        run_conv(
            &self.output,
            &sc.buf_a,
            &sc.buf_a,
            &sc.buf_b,
            &self.dummy_f32,
            t3,
            FLAG_IN_ELU | FLAG_BIAS,
        )?;

        // 4. Two Encoder Transformer blocks
        let mut cur_x = &sc.buf_b;
        let mut cur_tmp = &sc.buf_a;
        for blk in &self.blocks {
            cuda_launch!(
                s, self.pipes.layernorm, (t3, 1), 128;
                cur_x.ptr, blk.norm[0][0].ptr, blk.norm[0][1].ptr, cur_tmp.ptr
            )?;
            run_linear(
                &blk.qkv,
                &self.dummy_f32,
                cur_tmp,
                cur_tmp,
                &sc.buf_c,
                512,
                1536,
                t3,
                0,
            )?;
            cuda_launch!(s, self.pipes.rope, (16, t3), 32; sc.buf_c.ptr)?;
            cuda_launch!(
                s, self.pipes.attention, (8, t3.div_ceil(4)), 256;
                sc.buf_c.ptr, cur_tmp.ptr, t3 as u32
            )?;
            run_linear(
                &blk.out,
                &blk.scale[0],
                cur_tmp,
                cur_x,
                &sc.buf_c,
                512,
                512,
                t3,
                FLAG_LAYERSCALE_RES,
            )?;
            cuda_launch!(
                s, self.pipes.layernorm, (t3, 1), 128;
                sc.buf_c.ptr, blk.norm[1][0].ptr, blk.norm[1][1].ptr, cur_tmp.ptr
            )?;
            run_linear(
                &blk.up,
                &self.dummy_f32,
                cur_tmp,
                cur_tmp,
                cur_x,
                512,
                2048,
                t3,
                FLAG_OUT_GELU,
            )?;
            run_linear(
                &blk.down,
                &blk.scale[1],
                cur_x,
                &sc.buf_c,
                cur_tmp,
                2048,
                512,
                t3,
                FLAG_LAYERSCALE_RES,
            )?;
            std::mem::swap(&mut cur_x, &mut cur_tmp);
        }

        // 5. Final latent downsampler
        run_conv(
            &self.downsample,
            cur_x,
            cur_x,
            cur_tmp,
            &sc.out_latents,
            frames,
            FLAG_EDGE_PAD | FLAG_OUT_F32,
        )?;
        sc.out_latents
            .copy_to_host_async(0, sc.out_host.as_bytes_mut(frames * 32), s)?;
        s.synchronize()?;
        Ok(sc.out_host.as_slice()[..frames * 32].to_vec())
    }
}
