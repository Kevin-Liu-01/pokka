use crate::config::{BundleConfig, VoicesRegistry};
use crate::flow::{FlowNet, FlowScratch};
use crate::ops::{rms_norm, QLinear};
use crate::safetensors::SafeTensors;
use crate::transformer::{KvCache, StepScratch, V4Transformer};
use crate::vocos::CausalVocos;
use std::collections::HashMap;
use std::path::Path;

pub use crate::sampling::SimpleRng;

/// Resolve a preset voice ID, language code, or accent/variety against loaded voice presets.
pub fn resolve_voice<'a>(
    voices_registry: Option<&VoicesRegistry>,
    preset_voices: &'a HashMap<String, (usize, Vec<f32>)>,
    voice_or_lang: &str,
    variety: Option<&str>,
) -> Result<(usize, &'a [f32]), String> {
    if let Some((n, v)) = preset_voices.get(voice_or_lang) {
        return Ok((*n, v.as_slice()));
    }
    if let Some(reg) = voices_registry {
        if let Some(var) = variety {
            if let Some(vid) = reg.default_by_variety.get(var) {
                if let Some((n, v)) = preset_voices.get(vid) {
                    return Ok((*n, v.as_slice()));
                }
            }
        }
        if let Some(vid) = reg.default_by_lang.get(voice_or_lang) {
            if let Some((n, v)) = preset_voices.get(vid) {
                return Ok((*n, v.as_slice()));
            }
        }
    }
    Err(format!("Voice preset '{voice_or_lang}' not found"))
}

/// Lightweight wall-clock timer (no-op on `wasm32` where `std::time::Instant` panics).
pub(crate) struct Timer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl Timer {
    #[inline]
    pub fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    #[inline]
    pub fn ms(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_secs_f64() * 1000.0
        }
        #[cfg(target_arch = "wasm32")]
        {
            0.0
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenParams {
    pub temp: f32,
    pub eos_threshold: f32,
    pub steps_after_eos: usize,
    pub min_steps_before_eos: usize,
    pub max_steps: usize,
    pub chunk_frames: usize,
    pub seed: u64,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            temp: 0.25,
            eos_threshold: -4.0,
            steps_after_eos: 2,
            min_steps_before_eos: 6,
            max_steps: 300,
            chunk_frames: 4,
            seed: 470,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenStats {
    pub steps: usize,
    pub samples: usize,
    pub prefill_ms: f64,
    pub ttfa_ms: f64,
    pub total_ms: f64,
    pub decode_ms_per_step: f64,
    pub vocos_ms_per_step: f64,
}

pub struct PokkaModel {
    pub config: BundleConfig,
    /// Token embedding table stored as IEEE-754 `f16` bit patterns (`[embed_rows * d_model]`).
    pub embed_weight: Vec<u16>,
    pub embed_rows: usize,
    pub bos_before_voice: Vec<f32>,
    pub speaker_proj: QLinear,
    pub input_linear: QLinear,
    pub transformer: V4Transformer,
    pub out_norm: Vec<f32>,
    pub z_proj: Option<QLinear>,
    pub out_eos: QLinear,
    pub flow_net: FlowNet,
    pub bos_emb: Vec<f32>,
    pub emb_mean: Vec<f32>,
    pub emb_std: Vec<f32>,
    pub vocos: CausalVocos,
    pub voices_registry: Option<VoicesRegistry>,
    pub preset_voices: HashMap<String, (usize, Vec<f32>)>,
}

impl PokkaModel {
    fn from_safetensors(
        config: BundleConfig,
        st: &SafeTensors<'_>,
        quantize_flow_to_q8: bool,
    ) -> Result<Self, String> {
        let arch = &config.arch;

        let (emb_shape, embed_weight) = st.load_f16_bits("flow_lm.conditioner.embed.weight")?;
        let embed_rows = emb_shape[0];
        let (_, bos_before_voice) = st.load_f32("flow_lm.bos_before_voice")?;
        let (sp_shape, sp_w) = st.load_f32("flow_lm.speaker_proj_weight")?;
        let speaker_proj = QLinear::from_dense(sp_shape[1], sp_shape[0], sp_w, None);
        let input_linear = QLinear::load(st, "flow_lm.input_linear", false)?;
        let transformer = V4Transformer::load(st, arch)?;
        let (_, out_norm) = st.load_f32("flow_lm.out_norm.weight")?;
        let z_proj = if arch.z_dim.is_some() && st.contains("flow_lm.z_proj.weight") {
            Some(QLinear::load(st, "flow_lm.z_proj", false)?)
        } else {
            None
        };
        let out_eos = QLinear::load(st, "flow_lm.out_eos", true)?;
        let flow_net = FlowNet::load(st, arch, quantize_flow_to_q8)?;
        let (_, bos_emb) = st.load_f32("flow_lm.bos_emb")?;
        let (_, emb_mean) = st.load_f32("flow_lm.emb_mean")?;
        let (_, emb_std) = st.load_f32("flow_lm.emb_std")?;

        let vocos_sec = config
            .vocos
            .as_ref()
            .ok_or_else(|| "Bundle config missing vocos section".to_string())?;
        let vocos = CausalVocos::load(st, &vocos_sec.config)?;

        Ok(Self {
            config,
            embed_weight,
            embed_rows,
            bos_before_voice,
            speaker_proj,
            input_linear,
            transformer,
            out_norm,
            z_proj,
            out_eos,
            flow_net,
            bos_emb,
            emb_mean,
            emb_std,
            vocos,
            voices_registry: None,
            preset_voices: HashMap::new(),
        })
    }

    /// Load a Pokka v5 model from in-memory bytes (`config.json` + `model.safetensors`).
    /// Works identically on native CPU and in browser WASM!
    pub fn from_bytes(
        config_json: &str,
        weights_bytes: &[u8],
        quantize_flow_to_q8: bool,
    ) -> Result<Self, String> {
        let config: BundleConfig =
            serde_json::from_str(config_json).map_err(|e| format!("Invalid config.json: {e}"))?;
        let st = SafeTensors::parse(weights_bytes)?;
        Self::from_safetensors(config, &st, quantize_flow_to_q8)
    }

    /// Load a Pokka v5 bundle directory (config.json, model.safetensors, voices/).
    pub fn from_dir(dir: impl AsRef<Path>, quantize_flow_to_q8: bool) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config: BundleConfig =
            serde_json::from_str(&cfg_str).map_err(|e| format!("Invalid config.json: {e}"))?;
        #[cfg(not(target_arch = "wasm32"))]
        let mut model = {
            let st = SafeTensors::open(dir.join("model.safetensors"))?;
            Self::from_safetensors(config, &st, quantize_flow_to_q8)?
        };
        #[cfg(target_arch = "wasm32")]
        let mut model = {
            let weights_bytes = std::fs::read(dir.join("model.safetensors"))
                .map_err(|e| format!("Failed to read model.safetensors: {e}"))?;
            let st = SafeTensors::parse(&weights_bytes)?;
            Self::from_safetensors(config, &st, quantize_flow_to_q8)?
        };

        let voices_dir = dir.join(&model.config.voices_dir);
        if voices_dir.is_dir() {
            let reg_path = voices_dir.join("voices.json");
            if reg_path.is_file() {
                if let Ok(reg_str) = std::fs::read_to_string(&reg_path) {
                    if let Ok(reg) = serde_json::from_str::<VoicesRegistry>(&reg_str) {
                        model.voices_registry = Some(reg);
                    }
                }
            }
            let presets_dir = if voices_dir.join("presets").is_dir() {
                voices_dir.join("presets")
            } else {
                voices_dir
            };
            if let Ok(entries) = std::fs::read_dir(&presets_dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                            if let Ok(bytes) = std::fs::read(&p) {
                                let _ = model.add_voice_safetensors(stem, &bytes);
                            }
                        }
                    }
                }
            }
        }
        Ok(model)
    }

    pub fn add_voice_safetensors(&mut self, id: &str, bytes: &[u8]) -> Result<(), String> {
        let st = SafeTensors::parse(bytes)?;
        let (shape, data) = st.load_f32("voice_latents")?;
        if shape.len() != 2 || shape[1] != 32 {
            return Err(format!(
                "Unexpected voice_latents shape for '{id}': {shape:?}"
            ));
        }
        self.preset_voices.insert(id.to_string(), (shape[0], data));
        Ok(())
    }

    pub fn resolve_voice<'a>(
        &'a self,
        voice_or_lang: &str,
        variety: Option<&str>,
    ) -> Result<(usize, &'a [f32]), String> {
        resolve_voice(
            self.voices_registry.as_ref(),
            &self.preset_voices,
            voice_or_lang,
            variety,
        )
    }

    /// Run streaming token-to-PCM synthesis, invoking `on_chunk(&[f32])` for each emitted PCM chunk.
    /// If `noise_override` is provided (`[steps, 32]`), uses those exact noise vectors (for bit-close parity testing).
    pub fn stream_tokens<F>(
        &self,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut on_chunk: F,
    ) -> GenStats
    where
        F: FnMut(&[f32]),
    {
        self.stream_until(
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            |pcm| {
                on_chunk(pcm);
                true
            },
        )
    }

    /// Stop decoding when a downstream consumer drops its stream.
    pub fn stream_until<F>(
        &self,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut on_chunk: F,
    ) -> GenStats
    where
        F: FnMut(&[f32]) -> bool,
    {
        let d_model = self.config.arch.d_model;
        let cond_dim = self.config.arch.cond_dim();
        let ldim = self.config.arch.ldim();
        let p_c = 1 + voice_frames + token_ids.len();

        let t_start = Timer::new();

        // Build cond_prefix = [bos_before_voice, voice @ speaker_proj.T, tok_emb]
        let mut prefix = vec![0.0f32; p_c * d_model];
        prefix[0..d_model].copy_from_slice(&self.bos_before_voice[..d_model]);
        self.speaker_proj.matmul_rows(
            voice_latents,
            voice_frames,
            &mut prefix[d_model..(1 + voice_frames) * d_model],
        );
        for (i, &tid) in token_ids.iter().enumerate() {
            let idx = (tid as usize).min(self.embed_rows - 1);
            let dst =
                &mut prefix[(1 + voice_frames + i) * d_model..(2 + voice_frames + i) * d_model];
            for (d, &bits) in dst
                .iter_mut()
                .zip(&self.embed_weight[idx * d_model..(idx + 1) * d_model])
            {
                *d = half::f16::from_bits(bits).to_f32();
            }
        }

        let init_cap = if p_c + 64 <= 256 {
            256
        } else {
            p_c.next_multiple_of(256)
        };
        let mut cache = KvCache::new(
            self.config.arch.num_layers,
            self.config.arch.num_kv_heads,
            self.config.arch.head_dim(),
            init_cap,
        );
        self.transformer
            .prefill(&mut prefix, p_c, &mut cache, self.config.arch.prefix_lm);

        let prefill_ms = t_start.ms();

        let mut vocos_state = self.vocos.new_state();
        let mut step_sc = StepScratch::new(&self.config.arch);
        let mut flow_sc = FlowScratch::new(&self.flow_net);
        let mut rng = SimpleRng::new(params.seed);

        let mut prev = self.bos_emb.clone();
        let mut x_cur = vec![0.0f32; d_model];
        let mut h_norm = vec![0.0f32; d_model];
        let mut z_vec = vec![0.0f32; cond_dim];
        let mut eos_out = [0.0f32; 1];
        let mut noise = vec![0.0f32; ldim];
        let mut next_lat = vec![0.0f32; ldim];
        let mut denorm_buf: Vec<f32> = Vec::new();
        let mut buffered_frames: usize = 0;

        let std_dev = params.temp.max(0.0).sqrt();
        let chunk_sz = params.chunk_frames.max(1);
        let prime_frames = if self.vocos.has_lookahead {
            self.vocos.cfg.lookahead_frames + 1
        } else {
            1
        };

        let mut eos_trigger: Option<usize> = None;
        let mut steps_done = 0usize;
        let mut total_samples = 0usize;
        let mut first_emitted = false;
        let mut ttfa_ms = 0.0f64;
        let mut decode_ms = 0.0f64;
        let mut vocos_ms = 0.0f64;

        for step in 0..params.max_steps {
            if let Some(et) = eos_trigger {
                if step >= et + params.steps_after_eos {
                    break;
                }
            }

            if let Some(src) = noise_override.and_then(|ov| ov.get(step * ldim..(step + 1) * ldim))
            {
                noise.copy_from_slice(src);
            } else {
                rng.fill_normal(&mut noise, std_dev);
            }

            let t_d = Timer::new();

            self.input_linear.matvec(&prev, &mut x_cur);
            self.transformer
                .step_b1(&mut x_cur, &mut cache, &mut step_sc);
            rms_norm(&x_cur, &self.out_norm, 1e-6, &mut h_norm);
            if let Some(zp) = &self.z_proj {
                zp.matvec(&h_norm, &mut z_vec);
            } else {
                z_vec.copy_from_slice(&h_norm);
            }
            self.out_eos.matvec(&z_vec, &mut eos_out);
            let eos_logit = eos_out[0];
            self.flow_net
                .step_1(&z_vec, &noise, &mut flow_sc, &mut next_lat);

            decode_ms += t_d.ms();

            steps_done += 1;
            prev.copy_from_slice(&next_lat);

            if eos_trigger.is_none()
                && step >= params.min_steps_before_eos
                && eos_logit > params.eos_threshold
            {
                eos_trigger = Some(step);
            }

            // Denormalize and push into Vocos buffer
            denorm_buf.extend(
                next_lat
                    .iter()
                    .zip(&self.emb_std)
                    .zip(&self.emb_mean)
                    .map(|((&v, &s), &m)| v * s + m),
            );
            buffered_frames += 1;

            let want_flush = (!first_emitted && buffered_frames >= prime_frames)
                || (first_emitted && buffered_frames >= chunk_sz);
            if want_flush {
                let t_v = Timer::new();
                let pcm = self
                    .vocos
                    .decode_step(&denorm_buf, buffered_frames, &mut vocos_state);
                denorm_buf.clear();
                buffered_frames = 0;
                vocos_ms += t_v.ms();

                if !pcm.is_empty() {
                    if !first_emitted {
                        first_emitted = true;
                        ttfa_ms = t_start.ms();
                    }
                    total_samples += pcm.len();
                    if !on_chunk(&pcm) {
                        break;
                    }
                }
            }
        }

        // Flush leftover frames + Vocos lookahead tail
        if buffered_frames > 0 {
            let t_v = Timer::new();
            let pcm = self
                .vocos
                .decode_step(&denorm_buf, buffered_frames, &mut vocos_state);
            vocos_ms += t_v.ms();
            if !pcm.is_empty() {
                if !first_emitted {
                    ttfa_ms = t_start.ms();
                }
                total_samples += pcm.len();
                on_chunk(&pcm);
            }
        }
        {
            let t_v = Timer::new();
            let tail = self.vocos.flush(&mut vocos_state);
            vocos_ms += t_v.ms();
            if !tail.is_empty() {
                total_samples += tail.len();
                on_chunk(&tail);
            }
        }

        let total_ms = t_start.ms();

        GenStats {
            steps: steps_done,
            samples: total_samples,
            prefill_ms,
            ttfa_ms,
            total_ms,
            decode_ms_per_step: if steps_done > 0 {
                decode_ms / steps_done as f64
            } else {
                0.0
            },
            vocos_ms_per_step: if steps_done > 0 {
                vocos_ms / steps_done as f64
            } else {
                0.0
            },
        }
    }

    pub fn synthesize_tokens(
        &self,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
    ) -> (Vec<f32>, GenStats) {
        let mut wav = Vec::new();
        let stats = self.stream_tokens(
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            |c| {
                wav.extend_from_slice(c);
            },
        );
        (wav, stats)
    }
}
