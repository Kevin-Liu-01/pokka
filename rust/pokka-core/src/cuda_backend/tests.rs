use super::driver::{as_bytes, as_bytes_mut};
use super::*;

fn synth(engine: &mut CudaEngine, voice: &[f32], tokens: &[u32], params: &GenParams) -> Vec<f32> {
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
#[ignore = "requires NVIDIA CUDA GPU and POKKA_GPU_BUNDLE"]
fn cuda_stream_parity() {
    let model = PokkaModel::from_dir(std::env::var("POKKA_GPU_BUNDLE").unwrap(), false).unwrap();
    let mut engine = CudaEngine::new(&model, 512).unwrap();
    eprintln!(
        "Testing CUDA on '{}' (graph={})",
        engine.device_name(),
        engine.step_graph.is_some()
    );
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

    // 1. Verify CUDA Vocos parity against CPU Vocos on identical latents (< 1%).
    let mut cuda_lat = vec![0f32; 9 * 32];
    engine
        .res
        .latents
        .copy_to_host(as_bytes_mut(&mut cuda_lat))
        .unwrap();
    let mut vs = model.vocos.new_state();
    let mut voc_cpu = model.vocos.decode_step(&cuda_lat, 9, &mut vs);
    voc_cpu.extend_from_slice(&model.vocos.flush(&mut vs));
    let voc_err = relative_error(&native, &voc_cpu);
    eprintln!("  CUDA Vocos vs CPU Vocos rel_err={voc_err:.6}");
    assert!(voc_err < 0.01, "CUDA Vocos error too high: {voc_err}");

    // 2. Verify prefill KV cache & step-0 latent parity against CPU.
    let arch = &model.config.arch;
    let d = arch.d_model;
    let kv = arch.num_kv_heads * 64;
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

    let cap = engine.transformer.cap;
    for li in [0usize, arch.num_layers - 1] {
        let mut k_gpu_bits = vec![0u16; cap * kv];
        engine.transformer.layers[li]
            .keys
            .copy_to_host(as_bytes_mut(&mut k_gpu_bits))
            .unwrap();
        let mut v_gpu_bits = vec![0u16; cap * kv];
        engine.transformer.layers[li]
            .values
            .copy_to_host(as_bytes_mut(&mut v_gpu_bits))
            .unwrap();
        let (mut k_gpu, mut k_cpu) = (
            Vec::with_capacity(prefix_len * kv),
            Vec::with_capacity(prefix_len * kv),
        );
        let (mut v_gpu, mut v_cpu) = (
            Vec::with_capacity(prefix_len * kv),
            Vec::with_capacity(prefix_len * kv),
        );
        for h in 0..arch.num_kv_heads {
            for t in 0..prefix_len {
                for j in 0..64 {
                    k_gpu.push(half::f16::from_bits(k_gpu_bits[(h * cap + t) * 64 + j]).to_f32());
                    k_cpu.push(cache.k[li][(h * cache.capacity + t) * 64 + j]);
                    v_gpu.push(half::f16::from_bits(v_gpu_bits[(h * cap + t) * 64 + j]).to_f32());
                    v_cpu.push(cache.v[li][(h * cache.capacity + t) * 64 + j]);
                }
            }
        }
        let k_err = relative_error(&k_gpu, &k_cpu);
        let v_err = relative_error(&v_gpu, &v_cpu);
        eprintln!("  prefill layer {li}: K rel_err={k_err:.6}, V rel_err={v_err:.6}");
        assert!(k_err < 0.005, "prefill layer {li} K rel_err={k_err}");
        assert!(v_err < 0.005, "prefill layer {li} V rel_err={v_err}");
    }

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
    let mut rng = crate::model::SimpleRng::new(base.seed);
    let mut noise0 = vec![0f32; 32];
    rng.fill_normal(&mut noise0, base.temp.max(0.0).sqrt());
    let mut lat_cpu = vec![0f32; 32];
    model
        .flow_net
        .step_1(&z_cpu, &noise0, &mut flow_sc, &mut lat_cpu);
    for j in 0..32 {
        lat_cpu[j] = lat_cpu[j] * model.emb_std[j] + model.emb_mean[j];
    }
    let lat0_err = relative_error(&cuda_lat[..32], &lat_cpu);
    eprintln!("  step 0 lat rel_err={lat0_err:.6}");
    assert!(lat0_err < 0.02, "step 0 lat rel_err={lat0_err}");

    // 3. EOS at step 7 in a speculative batch must match explicit stop at frame 9.
    for chunk_frames in [1, 3, 4, 8] {
        let params = GenParams {
            chunk_frames,
            eos_threshold: f32::NEG_INFINITY,
            min_steps_before_eos: 7,
            max_steps: 40,
            ..base.clone()
        };
        let audio = synth(&mut engine, voice, &ids, &params);
        let cerr = relative_error(&audio, &native);
        assert!(cerr < 0.01, "chunk_frames={chunk_frames} relative error {cerr}");
    }

    // 4. Exercise history wraparound, different prefix length, and engine reuse.
    let long = ids.repeat(13);
    let opts = GenParams {
        max_steps: 43,
        chunk_frames: 8,
        ..base.clone()
    };
    let audio = synth(&mut engine, voice, &long, &opts);
    let single = synth(&mut engine, voice, &long, &GenParams { chunk_frames: 1, ..opts });
    assert!(relative_error(&audio, &single) < 0.01);

    for n in 1..=2 {
        let short = synth(&mut engine, voice, &ids, &GenParams { max_steps: n, ..base.clone() });
        assert_eq!(short.len(), n * FRAME);
    }

    // 5. Determinism across repeated calls & oversized prefix rejection.
    assert_eq!(native, synth(&mut engine, voice, &ids, &base));
    assert!(engine
        .stream_tokens(&[0; 512], voice, len, &base, None, |_| {})
        .is_err());
}

#[test]
#[ignore = "requires NVIDIA CUDA GPU and POKKA_GPU_BUNDLE"]
fn cuda_stage_profile() {
    let model = PokkaModel::from_dir(std::env::var("POKKA_GPU_BUNDLE").unwrap(), false).unwrap();
    let mut engine = CudaEngine::new(&model, 512).unwrap();
    let (len, voice) = model.resolve_voice("en-us-f", None).unwrap();
    let ids = [11968u32; 64];
    let prefix = 1 + len + ids.len();

    let ev0 = CudaEvent::new(&engine.g.ctx, true).unwrap();
    let ev1 = CudaEvent::new(&engine.g.ctx, true).unwrap();
    let ev2 = CudaEvent::new(&engine.g.ctx, true).unwrap();

    engine
        .transformer
        .prefill(&engine.g, &engine.res.decode_stream, &ids, voice, len)
        .unwrap();
    engine.res.decode_stream.synchronize().unwrap();

    let n = 32usize;
    let prev_bits: Vec<u16> = model
        .bos_emb
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    engine.res.prev_dev.copy_from_host(as_bytes(&prev_bits)).unwrap();
    cuda_launch!(
        &engine.res.decode_stream,
        engine.g.p().set_step_state,
        (1, 1),
        1;
        engine.res.step_state.ptr,
        prefix as u32,
        0u32
    )
    .unwrap();

    let (mut tf_ms, mut fl_ms) = (0.0, 0.0);
    for _ in 0..n {
        ev0.record(&engine.res.decode_stream).unwrap();
        let z = engine
            .transformer
            .step(&engine.g, &engine.res.decode_stream, &engine.res.prev_dev, &engine.res.step_state)
            .unwrap();
        ev1.record(&engine.res.decode_stream).unwrap();
        engine
            .flow
            .step(
                &engine.g,
                &engine.res.decode_stream,
                &engine.res.step_state,
                z,
                &engine.res.noise_dev,
                &engine.res.prev_dev,
                &engine.res.latents,
                &engine.res.eos_dev,
            )
            .unwrap();
        cuda_launch!(
            &engine.res.decode_stream,
            engine.g.p().advance_step_state,
            (1, 1),
            1;
            engine.res.step_state.ptr
        )
        .unwrap();
        ev2.record(&engine.res.decode_stream).unwrap();
        ev2.synchronize().unwrap();
        tf_ms += CudaEvent::elapsed_ms(&ev0, &ev1).unwrap();
        fl_ms += CudaEvent::elapsed_ms(&ev1, &ev2).unwrap();
    }

    cuda_launch!(
        &engine.res.decode_stream,
        engine.g.p().set_step_state,
        (1, 1),
        1;
        engine.res.step_state.ptr,
        prefix as u32,
        0u32
    )
    .unwrap();
    ev0.record(&engine.res.decode_stream).unwrap();
    for _ in 0..n {
        engine.launch_step().unwrap();
    }
    ev1.record(&engine.res.decode_stream).unwrap();
    ev1.synchronize().unwrap();
    let graph_ms = CudaEvent::elapsed_ms(&ev0, &ev1).unwrap();

    eprintln!(
        "Stage profile on '{}' (prefix={prefix}, n={n}): transformer={:.3}ms/f flow={:.3}ms/f sum={:.3}ms/f graph={:.3}ms/f",
        engine.device_name(),
        tf_ms / n as f64,
        fl_ms / n as f64,
        (tf_ms + fl_ms) / n as f64,
        graph_ms / n as f64
    );
}
