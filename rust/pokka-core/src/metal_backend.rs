//! Apple Silicon streaming inference for the Pokka 1.0 model layouts.
//! Each stream has exclusive access to its KV cache and audio history.
//! The portable WebGPU engine remains available for other configurations.
mod flow;
mod kernels;
mod mimi;
pub(crate) use mimi::MimiMetalEncoder;
mod transformer;
mod vocos;

use crate::{model::SimpleRng, GenParams, GenStats, PokkaModel};
use kernels::Kernels;
use metal::{Buffer, CommandBuffer, CommandBufferRef, MTLCommandBufferStatus};
use objc::{msg_send, rc::autoreleasepool, sel, sel_impl};
use std::time::Instant;

const MAX_BATCH: usize = 8;
const FRAME: usize = 1920;

struct Output {
    pcm: Buffer,
    eos: Buffer,
}
struct Batch {
    start: usize,
    end: usize,
    index: usize,
    decode: CommandBuffer,
    audio: CommandBuffer,
    samples: usize,
}

/// A reusable, single-stream Metal engine. Weights are uploaded once.
pub struct MetalEngine {
    bos_emb: Vec<f32>,
    g: Kernels,
    capacity: usize,
    transformer: transformer::Transformer,
    flow: flow::Flow,
    vocos: vocos::Vocos,
    latents: Buffer,
    noise_buf: Buffer,
    prev_buf: Buffer,
    outputs: [Output; 2],
}

fn wait(cmd: &CommandBufferRef) -> Result<(), String> {
    cmd.wait_until_completed();
    if cmd.status() != MTLCommandBufferStatus::Completed {
        return Err("Metal command buffer failed".into());
    }
    Ok(())
}

// metal-rs 0.31 lacks the two MTLCommandBuffer timestamp accessors.
#[allow(unexpected_cfgs)]
fn gpu_ms(cmd: &CommandBufferRef) -> f64 {
    // SAFETY: both properties are NSTimeInterval (double), valid after completion.
    unsafe {
        let start: f64 = msg_send![cmd, GPUStartTime];
        let end: f64 = msg_send![cmd, GPUEndTime];
        (end - start) * 1000.
    }
}

impl Batch {
    fn submit(&self) {
        // Serial queue ordering ensures the vocoder sees the new latents.
        self.decode.commit();
        self.audio.commit();
    }
}

impl Output {
    fn read(buffer: &Buffer, start: usize, n: usize) -> &[f32] {
        assert!(start + n <= buffer.length() as usize / 4);
        // SAFETY: the caller has waited for the producer. This shared slot
        // cannot be resubmitted until the synchronous callback has returned.
        unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>().add(start), n) }
    }
}

impl MetalEngine {
    fn validate(model: &PokkaModel, capacity: usize) -> Result<(), String> {
        let a = &model.config.arch;
        let d = a.d_model;
        let cond = a.cond_dim();
        let rotary = a.rope_dims();
        let z_ok = match &model.z_proj {
            Some(l) => l.in_dim == d && l.out_dim == cond,
            None => cond == d,
        };
        if !(32..=4096).contains(&capacity)
            || !matches!(d, 640 | 1024)
            || a.num_heads != d / 64
            || a.dim_feedforward != 3 * d
            || !a.prefix_lm
            || !a.four_norm
            || a.ldim() != 32
            || a.num_kv_heads == 0
            || !a.num_heads.is_multiple_of(a.num_kv_heads)
            || cond == 0
            || !cond.is_multiple_of(64)
            || rotary > 64
            || !rotary.is_multiple_of(2)
            || a.flow_dim != 768
            || model.transformer.layers.is_empty()
            || model.emb_std.len() != 32
            || model.emb_mean.len() != 32
            || model.bos_emb.len() != 32
            || model.flow_net.t_const.len() != 768
            || model.out_norm.len() != d
            || model.bos_before_voice.len() != d
            || model.embed_rows == 0
            || model.embed_weight.len() != model.embed_rows * d
            || (model.input_linear.in_dim, model.input_linear.out_dim) != (32, d)
            || (model.speaker_proj.in_dim, model.speaker_proj.out_dim) != (32, d)
            || !z_ok
        {
            return Err("unsupported Metal model or cache size".into());
        }
        Ok(())
    }

    pub fn new(model: &PokkaModel, capacity: usize) -> Result<Self, String> {
        Self::validate(model, capacity)?;
        autoreleasepool(|| {
            let g = Kernels::new()?;

            Ok(Self {
                capacity,
                transformer: transformer::Transformer::new(
                    &g,
                    model,
                    capacity.next_multiple_of(32),
                )?,
                flow: flow::Flow::new(&g, model)?,
                vocos: vocos::Vocos::new(&g, model)?,
                bos_emb: model.bos_emb.clone(),
                latents: g.scratch(capacity * 32 * 4),
                noise_buf: g.shared_bytes(capacity * 32 * 4),
                prev_buf: g.shared_bytes(32 * 2),
                outputs: std::array::from_fn(|_| Output {
                    pcm: g.readback(MAX_BATCH * FRAME),
                    eos: g.readback(capacity),
                }),
                g,
            })
        })
    }

    /// Consume a CPU `PokkaModel`, freeing CPU transformer layers and embeddings
    /// progressively as they are uploaded to Metal to minimize both peak and
    /// steady-state RAM. Returns the intact model on any validation or upload failure.
    pub fn from_owned(
        mut model: Box<PokkaModel>,
        capacity: usize,
    ) -> Result<Self, (Box<PokkaModel>, String)> {
        if let Err(e) = Self::validate(&model, capacity) {
            return Err((model, e));
        }
        autoreleasepool(|| {
            let g = match Kernels::new() {
                Ok(g) => g,
                Err(e) => return Err((model, e)),
            };
            // Upload smaller components first while `model` is still completely intact,
            // so any error returns an unmutated `PokkaModel` for fallback backends.
            let flow = match flow::Flow::new(&g, &model) {
                Ok(f) => f,
                Err(e) => return Err((model, e)),
            };
            let vocos = match vocos::Vocos::new(&g, &model) {
                Ok(v) => v,
                Err(e) => return Err((model, e)),
            };
            let bos_emb = model.bos_emb.clone();
            let transformer = match transformer::Transformer::from_owned(
                &g,
                &mut model,
                capacity.next_multiple_of(32),
            ) {
                Ok(t) => t,
                Err(e) => return Err((model, e)),
            };
            drop(model);
            Ok(Self {
                capacity,
                transformer,
                flow,
                vocos,
                bos_emb,
                latents: g.scratch(capacity * 32 * 4),
                noise_buf: g.shared_bytes(capacity * 32 * 4),
                prev_buf: g.shared_bytes(32 * 2),
                outputs: std::array::from_fn(|_| Output {
                    pcm: g.readback(MAX_BATCH * FRAME),
                    eos: g.readback(capacity),
                }),
                g,
            })
        })
    }

    pub fn device_name(&self) -> &str {
        self.g.device.name()
    }

    fn audio(&self, from: usize, end: usize, flush: bool, index: usize) -> (CommandBuffer, usize) {
        let cmd = self.g.queue.new_command_buffer();
        let mut samples = 0;
        self.g.encode(cmd, |pass| {
            samples = self.vocos.encode(
                pass,
                &self.latents,
                from,
                end,
                flush,
                &self.outputs[index].pcm,
            );
        });
        (cmd.to_owned(), samples)
    }

    fn prepare(
        &self,
        start: usize,
        end: usize,
        index: usize,
        prefix: usize,
        noise: &Buffer,
        prev: &Buffer,
    ) -> Batch {
        let cmd = self.g.queue.new_command_buffer();
        self.g.encode(cmd, |pass| {
            for step in start..end {
                let z = self.transformer.step(pass, prefix + step, prev);
                self.flow.step(
                    pass,
                    step,
                    z,
                    noise,
                    prev,
                    &self.latents,
                    &self.outputs[index].eos,
                );
            }
        });
        let (audio, samples) = self.audio(start, end, false, index);
        Batch {
            start,
            end,
            index,
            decode: cmd.to_owned(),
            audio,
            samples,
        }
    }

    /// Generate PCM for a tokenized sentence. Callback slices are valid
    /// until return, when their output slot can be reused by Metal.
    pub fn stream_tokens(
        &mut self,
        ids: &[u32],
        voice: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut emit: impl FnMut(&[f32]),
    ) -> Result<GenStats, String> {
        self.stream_until(ids, voice, voice_frames, params, noise_override, |pcm| {
            emit(pcm);
            true
        })
    }
    pub fn stream_until(
        &mut self,
        ids: &[u32],
        voice: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<GenStats, String> {
        if voice_frames >= self.capacity
            || voice.len() != voice_frames * 32
            || ids.len() + 1 >= self.capacity - voice_frames
        {
            return Err("invalid Metal prefix or voice length".into());
        }
        autoreleasepool(|| {
            let start = Instant::now();
            let prefix = 1 + ids.len() + voice_frames;
            let mut limit = params.max_steps.min(self.capacity - prefix);
            let mut stats = GenStats::default();
            if limit == 0 {
                return Ok(stats);
            }
            let prefill = self.transformer.prefill(&self.g, ids, voice, voice_frames);
            let mut rng = SimpleRng::new(params.seed);
            let std_dev = params.temp.max(0.).sqrt();
            let first_end = 3.min(limit);
            // SAFETY: single-stream engine; batch 0 only reads noise_buf[0..first_end*32]
            // and prev_buf. Fill batch 0 first so GPU starts immediately, then fill the
            // remaining noise slots while prefill + batch 0 run on the GPU.
            let noise_dst = unsafe {
                std::slice::from_raw_parts_mut(self.noise_buf.contents().cast::<f32>(), limit * 32)
            };
            let mut fill_noise = |range: std::ops::Range<usize>| {
                for i in range {
                    let row = &mut noise_dst[i * 32..(i + 1) * 32];
                    if let Some(v) = noise_override.and_then(|x| x.get(i * 32..i * 32 + 32)) {
                        row.copy_from_slice(v);
                    } else {
                        rng.fill_normal(row, std_dev);
                    }
                }
            };
            fill_noise(0..first_end);
            let prev_dst = unsafe {
                std::slice::from_raw_parts_mut(self.prev_buf.contents().cast::<u16>(), 32)
            };
            for (o, &v) in prev_dst.iter_mut().zip(&self.bos_emb) {
                *o = half::f16::from_f32(v).to_bits();
            }
            let prepare = |start, end, index| {
                self.prepare(start, end, index, prefix, &self.noise_buf, &self.prev_buf)
            };
            let mut batch = prepare(0, first_end, 0);
            batch.submit();
            fill_noise(first_end..limit);
            let chunk = params.chunk_frames.clamp(1, MAX_BATCH);
            let max_onset_step = first_end + 8;
            let mut speech_started = false;
            let mut decode_ms = 0.;
            let mut vocos_ms = 0.;
            loop {
                // Keep emitting 1 frame at a time until speech onset passes
                // `StreamSilenceTrimmer::THR`, preventing a chunk-frame TTFA cliff
                // when frame 0 starts with quiet silence.
                let cur_chunk = if !speech_started && batch.end < max_onset_step {
                    1
                } else {
                    chunk
                };
                // Encode N+1 on the CPU during N's GPU work. Wait only for
                // EOS before submitting it, while N's vocoder is running.
                let mut next = (batch.end < limit)
                    .then(|| prepare(batch.end, (batch.end + cur_chunk).min(limit), batch.index ^ 1));
                wait(&batch.decode)?;
                if batch.start == 0 {
                    wait(&prefill)?;
                    stats.prefill_ms = gpu_ms(&prefill);
                }
                decode_ms += gpu_ms(&batch.decode);
                let out = &self.outputs[batch.index];
                for (i, &score) in Output::read(&out.eos, batch.start, batch.end - batch.start)
                    .iter()
                    .enumerate()
                {
                    let step = batch.start + i;
                    if step >= params.min_steps_before_eos && score > params.eos_threshold {
                        limit = limit.min(step.saturating_add(params.steps_after_eos.max(1)));
                        break;
                    }
                }
                if batch.end >= limit {
                    next = None;
                } else if next.as_ref().is_some_and(|b| b.end > limit) {
                    next = Some(prepare(batch.end, limit, batch.index ^ 1));
                }
                if let Some(b) = &next {
                    b.submit();
                }
                wait(&batch.audio)?;
                vocos_ms += gpu_ms(&batch.audio);
                stats.steps = batch.end.min(limit);
                // Only samples with two frames of accepted lookahead are valid.
                let n = batch
                    .samples
                    .min((stats.steps.saturating_sub(2) * FRAME).saturating_sub(stats.samples));
                if n > 0 {
                    let pcm = Output::read(&out.pcm, 0, n);
                    if !speech_started && crate::model::has_speech_energy(pcm) {
                        speech_started = true;
                    }
                    if stats.samples == 0 {
                        stats.ttfa_ms = start.elapsed().as_secs_f64() * 1000.;
                    }
                    if !emit(pcm) {
                        if let Some(b) = next {
                            wait(&b.audio)?;
                        }
                        return Ok(stats);
                    }
                    stats.samples += n;
                }
                match next {
                    Some(b) => batch = b,
                    None => break,
                }
            }
            let (tail, n) = self.audio(stats.steps, stats.steps, true, 0);
            tail.commit();
            wait(&tail)?;
            vocos_ms += gpu_ms(&tail);
            if n > 0 {
                if stats.samples == 0 {
                    stats.ttfa_ms = start.elapsed().as_secs_f64() * 1000.;
                }
                emit(Output::read(&self.outputs[0].pcm, 0, n));
                stats.samples += n;
            }
            stats.total_ms = start.elapsed().as_secs_f64() * 1000.;
            stats.decode_ms_per_step = decode_ms / stats.steps as f64;
            stats.vocos_ms_per_step = vocos_ms / stats.steps as f64;
            Ok(stats)
        })
    }
}

#[cfg(test)]
pub(crate) mod tests;
