use super::*;

fn synth(engine: &mut MetalEngine, voice: &[f32], tokens: &[u32], params: &GenParams) -> Vec<f32> {
    let mut pcm = Vec::new();
    let mut sizes = Vec::new();
    let stats = engine
        .stream_tokens(tokens, voice, voice.len() / 32, params, None, |x| {
            sizes.push(x.len());
            pcm.extend_from_slice(x);
        })
        .unwrap();
    assert_eq!(stats.samples, stats.steps * FRAME);
    assert_eq!(pcm.len(), stats.samples);
    assert!(pcm.iter().all(|x| x.is_finite()));
    if stats.steps >= 3 {
        assert_eq!(sizes[0], FRAME);
    }
    pcm
}

fn relative_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let diff = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
    let energy = b.iter().map(|x| x * x).sum::<f32>();
    (diff / energy).sqrt()
}

#[test]
#[ignore = "requires Apple Silicon and POKKA_GPU_BUNDLE"]
fn metal_stream_parity() {
    let model = PokkaModel::from_dir(std::env::var("POKKA_GPU_BUNDLE").unwrap(), false).unwrap();
    let mut engine = MetalEngine::new(&model, 512).unwrap();
    let (len, voice) = model.resolve_voice("en-us-f", None).unwrap();
    let ids = [
        11968, 12089, 2634, 224, 12015, 12044, 12029, 12035, 12016, 12034, 12026, 17,
    ];
    let base = GenParams {
        max_steps: 9,
        eos_threshold: f32::INFINITY,
        ..Default::default()
    };
    let native = synth(&mut engine, voice, &ids, &base);
    // 1. Verify Metal Vocos parity against CPU Vocos on identical latents (< 1%),
    //    plus step-0 latent parity (< 2%) against CPU (avoids multi-step phase drift
    //    between CPU int8 SDOT and Metal FP16 activations).
    let metal_lat: Vec<f32> = autoreleasepool(|| {
        let staging = engine.g.readback(9 * 32);
        let cmd = engine.g.queue.new_command_buffer();
        let blit = cmd.new_blit_command_encoder();
        blit.copy_from_buffer(&engine.latents, 0, &staging, 0, (9 * 32 * 4) as u64);
        blit.end_encoding();
        cmd.commit();
        wait(cmd).unwrap();
        Output::read(&staging, 0, 9 * 32).to_vec()
    });
    let mut vs = model.vocos.new_state();
    let mut voc_cpu = model.vocos.decode_step(&metal_lat, 9, &mut vs);
    voc_cpu.extend_from_slice(&model.vocos.flush(&mut vs));
    let voc_err = relative_error(&native, &voc_cpu);
    eprintln!("Metal Vocos vs CPU Vocos rel_err={voc_err:.6}");
    assert!(voc_err < 0.01, "Metal Vocos error too high: {voc_err}");

    let arch = &model.config.arch;
    let d = arch.d_model;
    let prefix_len = 1 + len + ids.len();
    let mut prefix_buf = vec![0f32; prefix_len * d];
    prefix_buf[..d].copy_from_slice(&model.bos_before_voice);
    if len > 0 {
        model
            .speaker_proj
            .matmul_rows(voice, len, &mut prefix_buf[d..(1 + len) * d]);
    }
    for (i, &id) in ids.iter().enumerate() {
        let row = (id as usize).min(model.embed_rows - 1);
        let dst = &mut prefix_buf[(1 + len + i) * d..(2 + len + i) * d];
        for (o, &b) in dst
            .iter_mut()
            .zip(&model.embed_weight[row * d..(row + 1) * d])
        {
            *o = half::f16::from_bits(b).to_f32();
        }
    }
    let mut cache = crate::transformer::KvCache::new(arch.num_layers, arch.num_kv_heads, 64, 512);
    let mut psc = crate::transformer::PrefillScratch::default();
    model
        .transformer
        .prefill_with_scratch(&mut prefix_buf, prefix_len, &mut cache, true, &mut psc);
    let mut step_sc = crate::transformer::StepScratch::new(arch);
    let mut x_cur = vec![0f32; d];
    model.input_linear.matvec(&model.bos_emb, &mut x_cur);
    model.transformer.step_b1(&mut x_cur, &mut cache, &mut step_sc);
    let mut h_norm = vec![0f32; d];
    crate::ops::rms_norm(&x_cur, &model.out_norm, 1e-6, &mut h_norm);
    let mut z_cpu = vec![0f32; arch.cond_dim()];
    if let Some(zp) = &model.z_proj {
        zp.matvec(&h_norm, &mut z_cpu);
    } else {
        z_cpu.copy_from_slice(&h_norm);
    }
    let mut flow_sc = crate::flow::FlowScratch::new(&model.flow_net);
    let mut rng = SimpleRng::new(base.seed);
    let mut noise0 = vec![0f32; 32];
    rng.fill_normal(&mut noise0, base.temp.max(0.0).sqrt());
    let mut lat_cpu = vec![0f32; 32];
    model
        .flow_net
        .step_1(&z_cpu, &noise0, &mut flow_sc, &mut lat_cpu);
    for j in 0..32 {
        lat_cpu[j] = lat_cpu[j] * model.emb_std[j] + model.emb_mean[j];
    }
    let lat0_err = relative_error(&metal_lat[..32], &lat_cpu);
    eprintln!("Metal step 0 lat vs CPU rel_err={lat0_err:.6}");
    assert!(lat0_err < 0.02, "Metal step 0 lat error too high: {lat0_err}");
    // EOS at step 7 in a speculative batch must produce the same waveform
    // as explicitly stopping at frame 9, including the final two frames.
    for chunk_frames in [1, 3, 4, 8] {
        let params = GenParams {
            chunk_frames,
            eos_threshold: f32::NEG_INFINITY,
            min_steps_before_eos: 7,
            max_steps: 40,
            ..base.clone()
        };
        let audio = synth(&mut engine, voice, &ids, &params);
        assert!(relative_error(&audio, &native) < 0.01);
    }
    // Exercise history wraparound, a different prefix length, and reuse.
    let long = ids.repeat(13);
    let opts = GenParams {
        max_steps: 43,
        chunk_frames: 8,
        ..base.clone()
    };
    let audio = synth(&mut engine, voice, &long, &opts);
    let single = synth(
        &mut engine,
        voice,
        &long,
        &GenParams {
            chunk_frames: 1,
            ..opts
        },
    );
    assert!(relative_error(&audio, &single) < 0.01);
    for n in 1..=2 {
        let params = GenParams {
            max_steps: n,
            ..base.clone()
        };
        let short = synth(&mut engine, voice, &ids, &params);
        assert_eq!(short.len(), n * FRAME);
    }
    assert_eq!(native, synth(&mut engine, voice, &ids, &base));
    assert!(engine
        .stream_tokens(&[0; 512], voice, len, &base, None, |_| {})
        .is_err());
}

/// M-series devices expose timestamp counters at encoder boundaries only.
/// Split the stages for diagnostics, keeping production command packing intact.
#[test]
#[ignore = "requires Apple Silicon and POKKA_GPU_BUNDLE"]
fn metal_stage_profile() {
    use metal::*;
    let model = PokkaModel::from_dir(std::env::var("POKKA_GPU_BUNDLE").unwrap(), false).unwrap();
    let engine = MetalEngine::new(&model, 512).unwrap();
    let g = &engine.g;
    let (len, voice) = model.resolve_voice("en-us-f", None).unwrap();
    let ids = [11968; 128];
    let n = 32;
    autoreleasepool(|| {
        let prefill = engine.transformer.prefill(g, &ids, voice, len);
        wait(&prefill).unwrap();
        let desc = CounterSampleBufferDescriptor::new();
        desc.set_storage_mode(MTLStorageMode::Shared);
        desc.set_sample_count(4 * n);
        let sets = g.device.counter_sets();
        desc.set_counter_set(sets.iter().find(|s| s.name() == "timestamp").unwrap());
        let counters = g
            .device
            .new_counter_sample_buffer_with_descriptor(&desc)
            .unwrap();
        let result = g.readback((8 * n) as usize);
        let prev = g.half(&model.bos_emb);
        let noise = g.data(&vec![0f32; n as usize * 32]);
        let cmd = g.queue.new_command_buffer();
        for i in 0..n * 2 {
            let d = ComputePassDescriptor::new();
            let a = d.sample_buffer_attachments().object_at(0).unwrap();
            a.set_sample_buffer(&counters);
            a.set_start_of_encoder_sample_index(2 * i);
            a.set_end_of_encoder_sample_index(2 * i + 1);
            let enc = cmd.compute_command_encoder_with_descriptor(d);
            let p = kernels::Pass {
                kernels: g,
                enc,
                last_pipe: std::cell::Cell::new(std::ptr::null()),
            };
            let step = (i / 2) as usize;
            if i % 2 == 0 {
                engine
                    .transformer
                    .step(&p, 1 + len + ids.len() + step, &prev);
            } else {
                let z = if model.z_proj.is_some() {
                    &engine.transformer.delta
                } else {
                    &engine.transformer.norm
                };
                engine.flow.step(
                    &p,
                    step,
                    z,
                    &noise,
                    &prev,
                    &engine.latents,
                    &engine.outputs[0].eos,
                );
            }
            enc.end_encoding();
        }
        let blit = cmd.new_blit_command_encoder();
        blit.resolve_counters(&counters, NSRange::new(0, 4 * n), &result, 0);
        blit.end_encoding();
        let (mut c0, mut t0, mut c1, mut t1) = (0, 0, 0, 0);
        g.device.sample_timestamps(&mut c0, &mut t0);
        cmd.commit();
        wait(cmd).unwrap();
        g.device.sample_timestamps(&mut c1, &mut t1);
        // SAFETY: the blit resolved exactly 4*n u64 samples and has completed.
        let ticks =
            unsafe { std::slice::from_raw_parts(result.contents().cast::<u64>(), 4 * n as usize) };
        for (i, name) in ["transformer", "flow"].iter().enumerate() {
            let mut times: Vec<_> = ticks
                .as_chunks::<4>().0.iter()
                .map(|r| r[i * 2 + 1] - r[i * 2])
                .collect();
            times.sort_unstable();
            let us = times[times.len() / 2] as f64 * (c1 - c0) as f64 / (t1 - t0) as f64 / 1000.;
            eprintln!("{name} median {us:.1} us/frame");
        }
    });
}

fn pseudo_vec(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (((*seed >> 32) as u32) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn make_qlinear(
    seed: &mut u64,
    in_dim: usize,
    out_dim: usize,
    bits: usize,
    bias: bool,
) -> crate::ops::QLinear {
    let scale = 0.5 / (in_dim as f32).sqrt();
    let w = pseudo_vec(seed, in_dim * out_dim, scale);
    let b = bias.then(|| pseudo_vec(seed, out_dim, 0.02));
    match bits {
        32 => crate::ops::QLinear::from_dense(in_dim, out_dim, w, b),
        8 => crate::ops::QLinear::from_dense_as_q8(in_dim, out_dim, &w, b),
        4 => {
            let gs = 64;
            let ng = in_dim / gs;
            let mut packed = vec![0u8; out_dim * in_dim / 2];
            let mut scales = vec![0.0f32; out_dim * ng];
            let mut qbiases = vec![0.0f32; out_dim * ng];
            for r in 0..out_dim {
                let row = &w[r * in_dim..(r + 1) * in_dim];
                for g in 0..ng {
                    let grp = &row[g * gs..(g + 1) * gs];
                    let vmin = grp.iter().copied().fold(f32::INFINITY, f32::min);
                    let vmax = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sc = if vmax - vmin > 1e-12 {
                        (vmax - vmin) / 15.0
                    } else {
                        1.0
                    };
                    scales[r * ng + g] = sc;
                    qbiases[r * ng + g] = vmin;
                    for k in (0..gs).step_by(2) {
                        let q0 = ((grp[k] - vmin) / sc).round().clamp(0.0, 15.0) as u8;
                        let q1 = ((grp[k + 1] - vmin) / sc).round().clamp(0.0, 15.0) as u8;
                        packed[r * (in_dim / 2) + g * 32 + k / 2] = q0 | (q1 << 4);
                    }
                }
            }
            crate::ops::QLinear {
                in_dim,
                out_dim,
                weights: crate::ops::LinearWeights::Q4 {
                    packed,
                    scales,
                    qbiases,
                    group_size: gs,
                },
                bias: b,
            }
        }
        _ => unreachable!(),
    }
}

pub(crate) fn synthetic_model(
    d_model: usize,
    num_layers: usize,
    z_dim: Option<usize>,
    rotary_dim_fraction: f32,
    backbone_bits: usize,
) -> PokkaModel {
    use crate::config::*;
    use crate::flow::{FlowNet, FlowResBlock};
    use crate::transformer::{V4Attention, V4Transformer, V4TransformerLayer};
    use crate::vocos::{CausalConv1d, CausalVocos, ConvNeXtBlock};
    use std::collections::HashMap;

    let mut seed = 0x1234_5678_9abc_def0u64 ^ ((d_model as u64) << 16) ^ (backbone_bits as u64);
    let num_heads = d_model / 64;
    let num_kv_heads = if d_model == 640 { 2 } else { 4 };
    let kv_dim = num_kv_heads * 64;
    let ff = 3 * d_model;
    let arch = ArchConfig {
        frames_per_step: 1,
        d_model,
        num_layers,
        num_heads,
        num_kv_heads,
        dim_feedforward: ff,
        flow_dim: 768,
        flow_depth: 2,
        z_dim,
        n_bins: 64,
        rotary_dim_fraction,
        four_norm: true,
        prefix_lm: true,
    };
    let cond_dim = arch.cond_dim();
    let rope_dims = arch.rope_dims();
    let inv_freq: Vec<f32> = (0..rope_dims / 2)
        .map(|k| 1.0f32 / 10000.0f32.powf((2 * k) as f32 / (rope_dims as f32)))
        .collect();

    let mut layers = Vec::new();
    for i in 0..num_layers {
        layers.push(V4TransformerLayer {
            norm1: vec![1.0; d_model],
            norm1_post: Some(vec![0.9; d_model]),
            self_attn: V4Attention {
                embed_dim: d_model,
                num_heads,
                num_kv_heads,
                head_dim: 64,
                scale: 0.125,
                gated_attn: true,
                in_proj: make_qlinear(
                    &mut seed,
                    d_model,
                    2 * (d_model + kv_dim),
                    backbone_bits,
                    false,
                ),
                out_proj: make_qlinear(&mut seed, d_model, d_model, backbone_bits, false),
                q_norm: Some(vec![1.0; 64]),
                k_norm: Some(vec![1.0; 64]),
                v_res_lam: if i == 0 {
                    None
                } else {
                    Some(vec![0.25; num_kv_heads])
                },
                return_v: i == 0,
            },
            norm2: vec![1.0; d_model],
            norm2_post: Some(vec![0.9; d_model]),
            linear1: make_qlinear(&mut seed, d_model, 2 * ff, backbone_bits, false),
            linear2: make_qlinear(&mut seed, ff, d_model, backbone_bits, false),
        });
    }

    let z_proj = z_dim.map(|zd| make_qlinear(&mut seed, d_model, zd, 32, false));
    let mut res_blocks = Vec::new();
    for _ in 0..arch.flow_depth {
        res_blocks.push(FlowResBlock {
            in_ln_w: vec![1.0; 768],
            in_ln_b: vec![0.0; 768],
            mlp0: make_qlinear(&mut seed, 768, 768, 32, true),
            mlp2: make_qlinear(&mut seed, 768, 768, 32, true),
        });
    }
    let flow_net = FlowNet {
        model_channels: 768,
        in_channels: 32,
        input_proj: make_qlinear(&mut seed, 32, 768, 32, true),
        cond_embed: make_qlinear(&mut seed, cond_dim, 768, 32, true),
        t_const: pseudo_vec(&mut seed, 768, 0.1),
        fused_adaln: make_qlinear(&mut seed, 768, (3 * arch.flow_depth + 2) * 768, 32, true),
        res_blocks,
        final_linear: make_qlinear(&mut seed, 768, 32, 32, true),
    };

    let block_right_pads = vec![1, 1, 1, 1, 1, 1];
    let vocos_cfg = VocosConfig {
        in_dim: 32,
        dim: 640,
        num_layers: block_right_pads.len(),
        mult: 3,
        pre_kernel_size: 3,
        kernel_size: 7,
        upsample_factor: 8,
        n_fft: 960,
        hop_length: 240,
        log_mag_min: -12.0,
        log_mag_max: 6.0,
        sample_rate: 24000,
        pre_right_pad: 1,
        block_right_pads: block_right_pads.clone(),
        istft_lookahead_hops: 2,
        lookahead_frames: 2,
    };
    let mut vblocks = Vec::new();
    for &rp in &block_right_pads {
        vblocks.push(ConvNeXtBlock {
            dim: 640,
            intermediate_dim: 1920,
            dwconv: CausalConv1d {
                in_channels: 640,
                out_channels: 640,
                kernel_size: 7,
                groups: 640,
                right_pad: rp,
                left_pad: 6 - rp,
                weight: pseudo_vec(&mut seed, 640 * 7, 0.05),
                bias: pseudo_vec(&mut seed, 640, 0.01),
            },
            norm_w: vec![1.0; 640],
            norm_b: vec![0.0; 640],
            pwconv1: make_qlinear(&mut seed, 640, 1920, 8, true),
            pwconv2: make_qlinear(&mut seed, 1920, 640, 8, true),
            gamma: vec![0.1; 640],
        });
    }
    let mut planner = realfft::RealFftPlanner::<f32>::new();
    let irfft = planner.plan_fft_inverse(960);
    let dw_weights_t = crate::vocos::transpose_dw_weights(&vblocks);
    let vocos = CausalVocos {
        cfg: vocos_cfg.clone(),
        pre_conv: CausalConv1d {
            in_channels: 32,
            out_channels: 640,
            kernel_size: 3,
            groups: 1,
            right_pad: 1,
            left_pad: 1,
            weight: pseudo_vec(&mut seed, 640 * 3 * 32, 0.05),
            bias: pseudo_vec(&mut seed, 640, 0.01),
        },
        pre_norm_w: vec![1.0; 640],
        pre_norm_b: vec![0.0; 640],
        up_proj: make_qlinear(&mut seed, 640, 5120, 8, true),
        up_norm_w: vec![1.0; 640],
        up_norm_b: vec![0.0; 640],
        blocks: vblocks,
        dw_weights_t,
        final_norm_w: vec![1.0; 640],
        final_norm_b: vec![0.0; 640],
        head: make_qlinear(&mut seed, 640, 962, 8, true),
        window_norm: vec![0.001; 960],
        irfft,
        has_lookahead: true,
    };

    PokkaModel {
        config: BundleConfig {
            model_type: Some("pokka".into()),
            version: Some("pokka-1.1-test".into()),
            arch: arch.clone(),
            vocos: Some(VocosSection {
                arch: "vocos".into(),
                config: vocos_cfg,
                mode: Some("q8".into()),
                group_size: 64,
            }),
            quantization: None,
            defaults: DefaultsConfig::default(),
            tokenizer_file: "tokenizer-v5.json".into(),
            voices_dir: "voices".into(),
            frontend_assets_dir: "assets".into(),
        },
        embed_weight: pseudo_vec(&mut seed, 64 * d_model, 0.2)
            .into_iter()
            .map(|v| half::f16::from_f32(v).to_bits())
            .collect(),
        embed_rows: 64,
        bos_before_voice: pseudo_vec(&mut seed, d_model, 0.2),
        speaker_proj: make_qlinear(&mut seed, 32, d_model, 32, false),
        input_linear: make_qlinear(&mut seed, 32, d_model, 32, false),
        transformer: V4Transformer {
            arch,
            layers,
            inv_freq,
        },
        out_norm: vec![1.0; d_model],
        z_proj,
        out_eos: make_qlinear(&mut seed, cond_dim, 1, 32, true),
        flow_net,
        bos_emb: pseudo_vec(&mut seed, 32, 0.1),
        emb_mean: vec![0.0; 32],
        emb_std: vec![1.0; 32],
        vocos,
        voices_registry: None,
        preset_voices: HashMap::new(),
        workspace: Default::default(),
    }
}

#[test]
#[ignore = "requires Apple Silicon GPU"]
fn metal_pokka11_compat() {
    let cases = [
        ("native_mini_q4_rope05", 640, None, 0.5f32, 4usize),
        ("native_mini_q8_rope05", 640, None, 0.5, 8),
        ("native_mini_q4_rope10", 640, None, 1.0, 4),
        ("flagship_q4_rope10", 1024, None, 1.0, 4),
        ("mini10_q8_rope05", 640, Some(1024), 0.5, 8),
    ];
    let mut seed = 0xfeed_face_cafe_beefu64;
    let voice = pseudo_vec(&mut seed, 8 * 32, 0.2);
    let ids = [1u32, 5, 12, 7, 3, 19, 2, 11];
    let params = GenParams {
        max_steps: 7,
        eos_threshold: f32::INFINITY,
        chunk_frames: 4,
        ..Default::default()
    };
    for (name, d_model, z_dim, rotary, bits) in cases {
        let model = synthetic_model(d_model, 2, z_dim, rotary, bits);
        let (cpu, _) = model.synthesize_tokens(&ids, &voice, 8, &params, None);
        let mut engine = MetalEngine::new(&model, 128).unwrap();
        let gpu = synth(&mut engine, &voice, &ids, &params);
        let err = relative_error(&gpu, &cpu);
        eprintln!("metal_pokka11_compat {name}: rel_rms={err:.6}");
        assert!(err < 0.02, "{name} rel_rms={err}");
    }
}

#[test]
#[ignore = "requires Apple Silicon and POKKA_GPU_BUNDLE"]
fn metal_op_profile() {
    let model = PokkaModel::from_dir(std::env::var("POKKA_GPU_BUNDLE").unwrap(), false).unwrap();
    let engine = MetalEngine::new(&model, 512).unwrap();
    let g = &engine.g;
    let (len, voice) = model.resolve_voice("en-us-f", None).unwrap();
    let ids = [11968; 100];
    let prefix = 1 + len + ids.len();
    autoreleasepool(|| {
        // Warmup GPU clocks solidly (30 prefill iterations ~0.9s) so DVFS is locked at boost P-state!
        for _ in 0..30 {
            let prefill = engine.transformer.prefill(g, &ids, voice, len);
            wait(&prefill).unwrap();
        }
        let prefill2 = engine.transformer.prefill(g, &ids, voice, len);
        wait(&prefill2).unwrap();
        eprintln!("prefill(rows={prefix}) gpu_ms={:.3} ms", gpu_ms(&prefill2));

        let prev = g.half(&model.bos_emb);
        let noise = g.data(&vec![0f32; 32 * 32]);
        let measure = |label: &str, f: &dyn Fn(&kernels::Pass)| {
            // 2 warmup + 10 timed
            for _ in 0..2 {
                let cmd = g.queue.new_command_buffer();
                g.encode(cmd, |p| f(p));
                cmd.commit();
                wait(cmd).unwrap();
            }
            let mut times = Vec::new();
            for _ in 0..10 {
                let cmd = g.queue.new_command_buffer();
                g.encode(cmd, |p| f(p));
                cmd.commit();
                wait(cmd).unwrap();
                times.push(gpu_ms(cmd) * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!("  {label:28}: {:7.1} us", times[times.len() / 2]);
        };

        let z_half = if model.z_proj.is_some() {
            &engine.transformer.delta
        } else {
            &engine.transformer.norm
        };
        measure("decode_full_step", &|p| {
            let z = engine.transformer.step(p, prefix, &prev);
            engine.flow.step(
                p,
                0,
                z,
                &noise,
                &prev,
                &engine.latents,
                &engine.outputs[0].eos,
            );
        });
        measure("decode_transformer_only", &|p| {
            engine.transformer.step(p, prefix, &prev);
        });
        measure("decode_flow_only", &|p| {
            engine.flow.step(
                p,
                0,
                z_half,
                &noise,
                &prev,
                &engine.latents,
                &engine.outputs[0].eos,
            );
        });
        measure("vocos_4frame_chunk", &|p| {
            engine
                .vocos
                .encode(p, &engine.latents, 3, 7, false, &engine.outputs[0].pcm);
        });
        // Per-op breakdown inside 1 transformer layer (scaled by num_layers)
        let n_layers = engine.transformer.layers.len() as f64;
        let l = &engine.transformer.layers[0];
        let shape = [
            engine.transformer.d as u32,
            engine.transformer.kv as u32,
            prefix as u32,
            0u32,
            engine.transformer.cap as u32,
            engine.transformer.rotary as u32,
            1u32,
            0.125f32.to_bits(),
        ];
        eprintln!(
            "--- Transformer x{} layers (decode T=1, kv={prefix}) ---",
            n_layers as usize
        );
        let measure_x = |label: &str, mult: f64, f: &dyn Fn(&kernels::Pass)| {
            let cmd = g.queue.new_command_buffer();
            g.encode(cmd, |p| {
                for _ in 0..10 {
                    f(p);
                }
            });
            cmd.commit();
            wait(cmd).unwrap();
            let mut times = Vec::new();
            for _ in 0..9 {
                let cmd = g.queue.new_command_buffer();
                g.encode(cmd, |p| {
                    for _ in 0..16 {
                        f(p);
                    }
                });
                cmd.commit();
                wait(cmd).unwrap();
                times.push(gpu_ms(cmd) * 1000.0 / 16.0 * mult);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "  {label:28}: {:7.1} us (x{mult:.0})",
                times[times.len() / 2]
            );
        };
        let rms_threads = engine.transformer.d / 4;
        measure_x("qkv (apply)", n_layers, &|p| {
            l.qkv
                .apply(p, &engine.transformer.norm, &engine.transformer.proj, 1)
        });
        measure_x("attend_decode (fused kv)", n_layers, &|p| {
            p.run(
                "attend_decode",
                &[
                    &engine.transformer.proj,
                    &l.q,
                    &l.k,
                    &l.lambda,
                    &engine.transformer.first,
                    &l.keys,
                    &l.values,
                    &engine.transformer.attn,
                ],
                &shape,
                engine.transformer.d / 64,
                1,
                256,
            );
        });
        measure_x("output (apply)", n_layers, &|p| {
            l.output
                .apply(p, &engine.transformer.attn, &engine.transformer.delta, 1)
        });
        measure_x("rms (2x/layer)", n_layers * 2.0, &|p| {
            p.run(
                "rms",
                &[
                    &engine.transformer.x,
                    &engine.transformer.delta,
                    &l.post,
                    &l.ff_norm,
                    &engine.transformer.norm,
                ],
                &[engine.transformer.d as u32, 1],
                1,
                1,
                rms_threads,
            );
        });
        measure_x("up+swiglu (fused)", n_layers, &|p| {
            l.up.apply_swiglu(p, &engine.transformer.norm, &engine.transformer.act);
        });
        measure_x("down (apply)", n_layers, &|p| {
            l.down
                .apply(p, &engine.transformer.act, &engine.transformer.delta, 1)
        });

        eprintln!(
            "--- Transformer x{} COLD DRAM per-op breakdown ---",
            n_layers as usize
        );
        let q8_bytes = |lin: &kernels::Linear| -> f64 {
            let elems = (lin.k * lin.n) as f64;
            match lin.bits {
                8 => elems * 1.0625,
                4 => elems * 0.5625,
                16 => elems * 2.0,
                _ => elems * 4.0,
            }
        };
        let measure_cold = |label: &str, total_bytes: f64, f: &dyn Fn(&kernels::Pass)| {
            for _ in 0..2 {
                let cmd = g.queue.new_command_buffer();
                g.encode(cmd, |p| f(p));
                cmd.commit();
                wait(cmd).unwrap();
            }
            let mut times = Vec::new();
            for _ in 0..9 {
                let cmd = g.queue.new_command_buffer();
                g.encode(cmd, |p| f(p));
                cmd.commit();
                wait(cmd).unwrap();
                times.push(gpu_ms(cmd) * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            let gbps = if total_bytes > 0.0 {
                (total_bytes / 1e9) / (med / 1e6)
            } else {
                0.0
            };
            eprintln!("  {label:28}: {:7.1} us ({:5.1} GB/s)", med, gbps);
        };
        let layers = &engine.transformer.layers;
        measure_cold(
            "cold qkv (all layers)",
            layers.iter().map(|l| q8_bytes(&l.qkv)).sum(),
            &|p| {
                for l in layers {
                    l.qkv
                        .apply(p, &engine.transformer.norm, &engine.transformer.proj, 1);
                }
            },
        );
        measure_cold(
            "cold output (all layers)",
            layers.iter().map(|l| q8_bytes(&l.output)).sum(),
            &|p| {
                for l in layers {
                    l.output
                        .apply(p, &engine.transformer.attn, &engine.transformer.delta, 1);
                }
            },
        );
        measure_cold(
            "cold up+swiglu (all layers)",
            layers.iter().map(|l| q8_bytes(&l.up)).sum(),
            &|p| {
                for l in layers {
                    l.up.apply_swiglu(p, &engine.transformer.norm, &engine.transformer.act);
                }
            },
        );
        measure_cold(
            "cold down (all layers)",
            layers.iter().map(|l| q8_bytes(&l.down)).sum(),
            &|p| {
                for l in layers {
                    l.down
                        .apply(p, &engine.transformer.act, &engine.transformer.delta, 1);
                }
            },
        );
        // Diagnostic: test concurrent encoder (zero barriers between layers) on cold qkv to separate barrier vs kernel BW!
        {
            let qkv_bytes: f64 = layers.iter().map(|l| q8_bytes(&l.qkv)).sum();
            let mut times = Vec::new();
            for rep in 0..11 {
                let cmd = g.queue.new_command_buffer();
                let enc = cmd
                    .compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
                let p = kernels::Pass {
                    kernels: g,
                    enc,
                    last_pipe: std::cell::Cell::new(std::ptr::null()),
                };
                for l in layers {
                    l.qkv
                        .apply(&p, &engine.transformer.norm, &engine.transformer.proj, 1);
                }
                enc.end_encoding();
                cmd.commit();
                wait(cmd).unwrap();
                if rep >= 2 {
                    times.push(gpu_ms(cmd) * 1000.0);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = times[times.len() / 2];
            eprintln!(
                "  {:28}: {:7.1} us ({:5.1} GB/s)",
                "cold qkv (concurrent roof)",
                med,
                (qkv_bytes / 1e9) / (med / 1e6)
            );
        }
        let qkv_bytes: f64 = layers.iter().map(|l| q8_bytes(&l.qkv)).sum();
        let up_bytes: f64 = layers.iter().map(|l| q8_bytes(&l.up)).sum();
        measure_cold("cold qkv+rms (all layers)", qkv_bytes, &|p| {
            for l in layers {
                l.qkv.apply_q8_rms(
                    p,
                    &engine.transformer.x,
                    &engine.transformer.delta,
                    &l.ff_post,
                    &l.norm,
                    &engine.transformer.x2,
                    &engine.transformer.proj,
                    true,
                );
            }
        });
        measure_cold("cold up+swiglu+rms (all)", up_bytes, &|p| {
            for l in layers {
                l.up.apply_q8_swiglu_rms(
                    p,
                    &engine.transformer.x,
                    &engine.transformer.delta,
                    &l.post,
                    &l.ff_norm,
                    &engine.transformer.x2,
                    &engine.transformer.act,
                );
            }
        });

        eprintln!("--- FlowNet breakdown ---");
        measure_x("flow input", 1.0, &|p| {
            engine.flow.input.flow(p, &noise, &engine.flow.h, 0, false)
        });
        measure_x("flow cond+eos+act (fused)", 1.0, &|p| {
            p.run(
                "flow_cond_eos_act",
                &[
                    z_half,
                    &engine.flow.cond.weight,
                    &engine.flow.cond.affine,
                    &engine.flow.cond.bias,
                    &engine.flow.time,
                    &engine.flow.y,
                    &engine.flow.eos.weight,
                    &engine.flow.eos.bias,
                    &engine.outputs[0].eos,
                ],
                &[
                    engine.flow.cond.k as u32,
                    engine.flow.cond.n as u32,
                    0,
                    engine.flow.cond.bits,
                ],
                engine.flow.cond.n / 8 + 1,
                1,
                64,
            );
        });
        measure_x("flow ada (15360x768)", 1.0, &|p| {
            engine
                .flow
                .ada
                .flow(p, &engine.flow.y, &engine.flow.mods, 0, false)
        });
        measure_x("flow block up+silu (x6)", 6.0, &|p| {
            engine.flow.blocks[0]
                .up
                .flow(p, &engine.flow.u, &engine.flow.mid, 0, true)
        });
        measure_x("flow block down (x6)", 6.0, &|p| {
            engine.flow.blocks[0]
                .down
                .flow(p, &engine.flow.mid, &engine.flow.delta, 0, false)
        });
        measure_x("flow norm (x7)", 7.0, &|p| {
            p.run(
                "flow_norm",
                &[
                    &engine.flow.h,
                    &engine.flow.mods,
                    &engine.flow.blocks[0].w,
                    &engine.flow.blocks[0].b,
                    &engine.flow.u,
                    &engine.flow.delta,
                ],
                &[1, 1],
                1,
                1,
                192,
            );
        });
        measure_x("flow output+finish (fused)", 1.0, &|p| {
            p.run(
                "flow_output_finish",
                &[
                    &engine.flow.u,
                    &engine.flow.output.weight,
                    &engine.flow.output.bias,
                    &noise,
                    &prev,
                    &engine.latents,
                    &engine.flow.mean,
                    &engine.flow.stddev,
                ],
                &[0],
                8,
                1,
                128,
            );
        });

        eprintln!("--- Prefill breakdown (rows={prefix}) ---");
        let pshape = [
            engine.transformer.d as u32,
            engine.transformer.kv as u32,
            0u32,
            prefix as u32,
            engine.transformer.cap as u32,
            engine.transformer.rotary as u32,
            1u32,
            0.125f32.to_bits(),
        ];
        measure_x("prefill qkv", n_layers, &|p| {
            l.qkv.apply(
                p,
                &engine.transformer.norm,
                &engine.transformer.proj,
                prefix,
            )
        });
        measure_x("prefill attend", n_layers - 1.0, &|p| {
            p.run(
                "attend_prefill",
                &[
                    &engine.transformer.proj,
                    &l.q,
                    &l.keys,
                    &l.values,
                    &engine.transformer.attn,
                ],
                &pshape,
                engine.transformer.d / 64,
                prefix.div_ceil(4),
                256,
            );
        });
        measure_x("prefill output", n_layers - 1.0, &|p| {
            l.output.apply(
                p,
                &engine.transformer.attn,
                &engine.transformer.delta,
                prefix,
            )
        });
        measure_x("prefill up+swiglu", n_layers - 1.0, &|p| {
            l.up.apply_q8_swiglu_prefill(
                p,
                &engine.transformer.norm,
                &engine.transformer.act,
                prefix,
            );
        });
        measure_x("prefill down", n_layers - 1.0, &|p| {
            l.down.apply(
                p,
                &engine.transformer.act,
                &engine.transformer.delta,
                prefix,
            )
        });

        eprintln!("--- Vocos 4-frame chunk breakdown (32 hops) ---");
        let v = &engine.vocos;
        let vb = &v.blocks[0];
        measure_x("vocos pre_conv (4f)", 1.0, &|p| {
            p.run(
                "pre_conv",
                &[&engine.latents, &v.pre, &v.bias, &v.tmp],
                &[2, 6],
                10,
                4,
                64,
            )
        });
        measure_x("vocos up_proj (4x640->5120)", 1.0, &|p| {
            v.up.apply(p, &v.norm, &v.expanded, 4)
        });
        measure_x("vocos voc_norm dw (x10)", 10.0, &|p| {
            p.run(
                "voc_norm",
                &[
                    &v.h,
                    &vb.norm[0],
                    &vb.norm[1],
                    &v.norm,
                    &vb.kernel,
                    &vb.bias,
                ],
                &[10, 48, 1, 5],
                32,
                1,
                160,
            )
        });
        measure_x("vocos block up+gelu (x10)", 10.0, &|p| {
            vb.up.apply_q8_gelu(p, &v.norm, &v.mid, 32);
        });
        measure_x("vocos block down+res (x10)", 10.0, &|p| {
            vb.down
                .apply_q8_vocos_res(p, &v.mid, &vb.history, &v.h, &vb.gamma, 32, 10);
        });
        measure_x("vocos head (32x640->962)", 1.0, &|p| {
            v.head.apply(p, &v.norm, &v.spec, 32)
        });
        measure_x("vocos inverse_fft (32 hops)", 1.0, &|p| {
            p.run(
                "inverse_fft",
                &[&v.spec, &v.twiddle, &v.window, &v.windows],
                &[10],
                32,
                1,
                128,
            )
        });
        measure_x("vocos overlap (32 hops)", 1.0, &|p| {
            p.run(
                "overlap",
                &[&v.windows, &engine.outputs[0].pcm],
                &[10, 42],
                4,
                32,
                64,
            )
        });
    });
}
