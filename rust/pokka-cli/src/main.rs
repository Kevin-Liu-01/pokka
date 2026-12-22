use pokka_core::{GenParams, PokkaModel};
use std::env;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn write_wav_f32_pcm16(path: &PathBuf, samples: &[f32], sr: u32) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    let num_samples = samples.len() as u32;
    let data_bytes = num_samples * 2;
    let riff_size = 36 + data_bytes;
    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sr.to_le_bytes())?;
    f.write_all(&(sr * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let i = (clamped * 32767.0).round() as i16;
        f.write_all(&i.to_le_bytes())?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: pokka-cli <bundle_dir> <tokens_comma_sep> [--voice en-us-f] [--gpu | --wgpu | --metal | --cuda] [--q8-flow] [--out out.wav] [--noise-f32-file path] [--dump-f32 path] [--runs 3]"
        );
        std::process::exit(1);
    }
    let bundle_dir = PathBuf::from(&args[1]);
    let tokens: Vec<u32> = args[2]
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.trim().parse::<u32>().expect("invalid token id"))
        .collect();

    let mut voice_id = "en-us-f".to_string();
    let mut q8_flow = false;
    let mut backend = "cpu";
    let mut out_wav: Option<PathBuf> = None;
    let mut noise_file: Option<PathBuf> = None;
    let mut dump_f32: Option<PathBuf> = None;
    let mut runs = 1usize;
    let mut chunk_frames = 4usize;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--voice" => {
                voice_id = args[i + 1].clone();
                i += 2;
            }
            "--q8-flow" => {
                q8_flow = true;
                i += 1;
            }
            "--gpu" | "--wgpu" | "--metal" | "--cuda" => {
                backend = &args[i][2..];
                i += 1;
            }
            "--out" => {
                out_wav = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--noise-f32-file" => {
                noise_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--dump-f32" => {
                dump_f32 = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--runs" => {
                runs = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--chunk" => {
                chunk_frames = args[i + 1].parse().unwrap();
                i += 2;
            }
            other => {
                eprintln!("Unknown flag: {other}");
                std::process::exit(1);
            }
        }
    }

    let t0 = std::time::Instant::now();
    let model = PokkaModel::from_dir(&bundle_dir, q8_flow).expect("failed to load model");
    eprintln!(
        "Loaded {} (q8_flow={}) in {:.1} ms",
        bundle_dir.display(),
        q8_flow,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let (v_frames, v_lat) = model
        .resolve_voice(&voice_id, None)
        .expect("voice not found");
    let noise_vec: Option<Vec<f32>> = noise_file.map(|p| {
        let bytes = std::fs::read(p).expect("read noise file");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    });

    let params = GenParams {
        chunk_frames,
        ..GenParams::default()
    };

    #[cfg(any(
        feature = "wgpu-gpu",
        all(
            any(target_os = "linux", target_os = "windows"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    ))]
    let tg = std::time::Instant::now();
    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    let mut metal = if matches!(backend, "gpu" | "metal") {
        match pokka_core::MetalEngine::new(&model, 1024) {
            Ok(engine) => {
                eprintln!(
                    "Initialized native Metal '{}' in {:.1} ms",
                    engine.device_name(),
                    tg.elapsed().as_secs_f64() * 1000.
                );
                backend = "metal";
                Some(engine)
            }
            Err(e) if backend == "gpu" => {
                eprintln!("Native Metal unavailable ({e}), falling back to wgpu");
                None
            }
            Err(e) => panic!("Metal initialization failed: {e}"),
        }
    } else {
        None
    };
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    let mut cuda = if matches!(backend, "gpu" | "cuda") {
        match pokka_core::CudaEngine::new(&model, 1024) {
            Ok(engine) => {
                eprintln!(
                    "Initialized native CUDA '{}' in {:.1} ms",
                    engine.device_name(),
                    tg.elapsed().as_secs_f64() * 1000.
                );
                backend = "cuda";
                Some(engine)
            }
            Err(e) if backend == "gpu" => {
                eprintln!("Native CUDA unavailable ({e}), falling back to wgpu");
                None
            }
            Err(e) => panic!("CUDA initialization failed: {e}"),
        }
    } else {
        None
    };
    #[cfg(feature = "wgpu-gpu")]
    let gpu = if matches!(backend, "gpu" | "wgpu") {
        let eng = pokka_core::WgpuEngine::new_blocking(&model, 1024).expect("wgpu init failed");
        eprintln!(
            "Initialized wgpu '{}' in {:.1} ms",
            eng.adapter_name,
            tg.elapsed().as_secs_f64() * 1000.
        );
        Some(eng)
    } else {
        None
    };
    let mut last_wav = Vec::new();
    for r in 0..runs {
        let mut wav = Vec::new();
        let mut emit = |pcm: &[f32]| wav.extend_from_slice(pcm);
        let noise = noise_vec.as_deref();
        let st = match backend {
            "cpu" => model.stream_tokens(&tokens, v_lat, v_frames, &params, noise, &mut emit),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            "metal" => metal
                .as_mut()
                .unwrap()
                .stream_tokens(&tokens, v_lat, v_frames, &params, noise, &mut emit)
                .expect("Metal synthesis failed"),
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            "cuda" => cuda
                .as_mut()
                .unwrap()
                .stream_tokens(&tokens, v_lat, v_frames, &params, noise, &mut emit)
                .expect("CUDA synthesis failed"),
            #[cfg(feature = "wgpu-gpu")]
            "gpu" | "wgpu" => gpu
                .as_ref()
                .unwrap()
                .stream_tokens_blocking(&model, &tokens, v_lat, v_frames, &params, noise, &mut emit)
                .expect("wgpu synthesis failed"),
            _ => {
                eprintln!("The requested backend is unavailable in this build");
                std::process::exit(1);
            }
        };
        let audio_s = wav.len() as f64 / 24000.0;
        let xrt = audio_s / (st.total_ms / 1000.0);
        println!(
            "run={r} steps={} audio={:.2}s prefill={:.1}ms ttfa={:.1}ms total={:.1}ms speed={:.2}xRT decode={:.2}ms/f vocos={:.2}ms/f",
            st.steps, audio_s, st.prefill_ms, st.ttfa_ms, st.total_ms, xrt, st.decode_ms_per_step, st.vocos_ms_per_step
        );
        last_wav = wav;
    }

    if let Some(p) = out_wav {
        write_wav_f32_pcm16(&p, &last_wav, 24000).expect("write wav");
        eprintln!("Wrote {}", p.display());
    }
    if let Some(p) = dump_f32 {
        let mut bytes = Vec::with_capacity(last_wav.len() * 4);
        for &s in &last_wav {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&p, &bytes).expect("write f32 dump");
    }
}
