use js_sys::{Float32Array, Function};
use pokka_core::transformer::KvCache;
use pokka_core::{apply_edge_fade, trim_chunk_silence, GenParams, PokkaFrontend, PokkaModel, StreamSilenceTrimmer};
#[cfg(feature = "webgpu")]
use pokka_core::WgpuEngine;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn pokka_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[wasm_bindgen]
pub fn has_simd128() -> bool {
    cfg!(target_feature = "simd128")
}

#[wasm_bindgen]
pub struct PokkaWasm {
    model: PokkaModel,
    frontend: PokkaFrontend,
    #[cfg(feature = "webgpu")]
    gpu: Option<WgpuEngine>,
}

#[wasm_bindgen]
impl PokkaWasm {
    /// Load Pokka v5 model + BPE tokenizer from in-memory bytes (fetched from CDN / OPFS).
    #[wasm_bindgen(constructor)]
    pub fn new(
        config_json: &str,
        model_bytes: &[u8],
        tokenizer_json: &str,
    ) -> Result<PokkaWasm, JsValue> {
        let model = PokkaModel::from_bytes(config_json, model_bytes, true)
            .map_err(|e| JsValue::from_str(&e))?;
        let frontend = PokkaFrontend::from_tokenizer_json(tokenizer_json)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Self {
            model,
            frontend,
            #[cfg(feature = "webgpu")]
            gpu: None,
        })
    }

    pub fn load_en_us_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_en_us_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_en_gb_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_en_gb_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_fr_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_fr_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_ru_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_ru_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn add_voice(&mut self, id: &str, safetensors_bytes: &[u8]) -> Result<(), JsValue> {
        self.model
            .add_voice_safetensors(id, safetensors_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn encode(&self, text: &str, lang: &str, variety: Option<String>) -> Vec<u32> {
        self.frontend.encode(lang, text, variety.as_deref())
    }

    pub fn has_webgpu(&self) -> bool {
        #[cfg(feature = "webgpu")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "webgpu"))]
        {
            false
        }
    }

    /// Initialize browser WebGPU acceleration (`wgpu` WGSL compute shaders).
    #[cfg(feature = "webgpu")]
    pub async fn init_webgpu(&mut self) -> Result<String, JsValue> {
        let eng = WgpuEngine::new_async(&self.model, 1024)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        let name = eng.adapter_name.clone();
        self.gpu = Some(eng);
        Ok(name)
    }

    /// Stream synthesized 24 kHz float32 PCM chunks on WASM SIMD128 CPU.
    /// Invokes `on_chunk(Float32Array)` as soon as each chunk is decoded.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_text_cpu(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: &Function,
    ) -> Result<String, JsValue> {
        let eff_var = variety.as_deref().or_else(|| if lang == "en" { Some("en-US") } else { None });
        let (v_frames, v_lat) = self
            .model
            .resolve_voice(voice, eff_var)
            .map_err(|e| JsValue::from_str(&e))?;
        let plan = self.frontend.split_text_for_tts(text, lang, eff_var, 280);
        let n_chunks = plan.len();
        let mut total_samples = 0usize;
        let mut total_steps = 0usize;

        for (ci, (chunk_text, is_para)) in plan.into_iter().enumerate() {
            let toks = self.frontend.encode(lang, &chunk_text, eff_var);
            let params = GenParams {
                temp,
                chunk_frames: chunk_frames.max(1),
                seed: seed as u64 + ci as u64,
                ..GenParams::default()
            };
            let mut trimmer = StreamSilenceTrimmer::new(120);
            let st = self.model.stream_tokens(&toks, v_lat, v_frames, &params, None, |pcm| {
                if let Some(trimmed) = trimmer.push(pcm) {
                    total_samples += trimmed.len();
                    let arr = Float32Array::from(trimmed.as_slice());
                    let _ = on_chunk.call1(&JsValue::NULL, &arr);
                }
            });
            if let Some(tail) = trimmer.finish() {
                total_samples += tail.len();
                let arr = Float32Array::from(tail.as_slice());
                let _ = on_chunk.call1(&JsValue::NULL, &arr);
            }
            total_steps += st.steps;
            if ci + 1 < n_chunks {
                let gap = if is_para { 10800 } else { 5280 };
                let zeros = vec![0.0f32; gap];
                total_samples += gap;
                let arr = Float32Array::from(zeros.as_slice());
                let _ = on_chunk.call1(&JsValue::NULL, &arr);
            }
        }
        Ok(format!(
            "{{\"backend\":\"wasm-simd128\",\"steps\":{total_steps},\"samples\":{total_samples}}}"
        ))
    }

    /// One-shot synthesis on WASM CPU returning a single Float32Array (24 kHz mono).
    pub fn synthesize_text_cpu(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
    ) -> Result<Float32Array, JsValue> {
        let eff_var = variety.as_deref().or_else(|| if lang == "en" { Some("en-US") } else { None });
        let (v_frames, v_lat) = self
            .model
            .resolve_voice(voice, eff_var)
            .map_err(|e| JsValue::from_str(&e))?;
        let plan = self.frontend.split_text_for_tts(text, lang, eff_var, 280);
        let n_chunks = plan.len();
        let mut out = Vec::new();
        for (ci, (chunk_text, is_para)) in plan.into_iter().enumerate() {
            let toks = self.frontend.encode(lang, &chunk_text, eff_var);
            let params = GenParams {
                temp,
                chunk_frames: chunk_frames.max(1),
                seed: seed as u64 + ci as u64,
                ..GenParams::default()
            };
            let (wav_raw, _) = self.model.synthesize_tokens(&toks, v_lat, v_frames, &params, None);
            let mut wav = trim_chunk_silence(&wav_raw);
            apply_edge_fade(&mut wav, 120);
            out.extend_from_slice(&wav);
            if ci + 1 < n_chunks {
                out.resize(out.len() + if is_para { 10800 } else { 5280 }, 0.0);
            }
        }
        Ok(Float32Array::from(out.as_slice()))
    }

    /// Async streaming synthesis using Browser WebGPU (`wgpu` single-encoder WGSL compute)!
    #[cfg(feature = "webgpu")]
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_text_gpu(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: Function,
    ) -> Result<String, JsValue> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Call init_webgpu() first"))?;
        let eff_var = variety.as_deref().or_else(|| if lang == "en" { Some("en-US") } else { None });
        let (v_frames, v_lat) = self
            .model
            .resolve_voice(voice, eff_var)
            .map_err(|e| JsValue::from_str(&e))?;
        let plan = self.frontend.split_text_for_tts(text, lang, eff_var, 280);
        let n_chunks = plan.len();
        let d_model = self.model.config.arch.d_model;
        let ldim = self.model.config.arch.ldim();
        let chunk_sz = chunk_frames.max(1);
        let prime_frames = if self.model.vocos.has_lookahead {
            self.model.vocos.cfg.lookahead_frames + 1
        } else {
            1
        };

        let mut total_samples = 0usize;
        let mut total_steps = 0usize;

        for (ci, (chunk_text, is_para)) in plan.into_iter().enumerate() {
            let toks = self.frontend.encode(lang, &chunk_text, eff_var);
            let p_c = 1 + v_frames + toks.len();
            let mut prefix = vec![0.0f32; p_c * d_model];
            prefix[0..d_model].copy_from_slice(&self.model.bos_before_voice[..d_model]);
            self.model.speaker_proj.matmul_rows(
                v_lat,
                v_frames,
                &mut prefix[d_model..(1 + v_frames) * d_model],
            );
            for (i, &tid) in toks.iter().enumerate() {
                let idx = (tid as usize).min(self.model.embed_rows - 1);
                let dst = &mut prefix[(1 + v_frames + i) * d_model..(2 + v_frames + i) * d_model];
                dst.copy_from_slice(&self.model.embed_weight[idx * d_model..(idx + 1) * d_model]);
            }
            let mut cache = KvCache::new(
                self.model.config.arch.num_layers,
                self.model.config.arch.num_kv_heads,
                self.model.config.arch.head_dim(),
                p_c + 16,
            );
            self.model.transformer.prefill(
                &mut prefix,
                p_c,
                &mut cache,
                self.model.config.arch.prefix_lm,
            );
            gpu.upload_prefill_kv(&cache)
                .map_err(|e| JsValue::from_str(&e))?;

            let mut vocos_state = self.model.vocos.new_state();
            let mut rng = pokka_core::model::SimpleRng::new(seed as u64 + ci as u64);
            let mut prev = self.model.bos_emb.clone();
            let mut noise = vec![0.0f32; ldim];
            let mut next_lat = vec![0.0f32; ldim];
            let mut denorm_buf = Vec::new();
            let mut buffered = 0usize;
            let std_dev = temp.max(0.0).sqrt();
            let mut eos_trigger: Option<usize> = None;
            let mut first_emitted = false;
            let mut trimmer = StreamSilenceTrimmer::new(120);

            for step in 0..300usize {
                if let Some(et) = eos_trigger {
                    if step >= et + 2 {
                        break;
                    }
                }
                rng.fill_normal(&mut noise, std_dev);
                let eos = gpu
                    .step_async(&self.model, p_c + step, &prev, &noise, &mut next_lat)
                    .await
                    .map_err(|e| JsValue::from_str(&e))?;
                total_steps += 1;
                prev.copy_from_slice(&next_lat);
                if eos_trigger.is_none() && step >= 6 && eos > -4.0 {
                    eos_trigger = Some(step);
                }
                for i in 0..ldim {
                    denorm_buf.push(next_lat[i] * self.model.emb_std[i] + self.model.emb_mean[i]);
                }
                buffered += 1;
                if (!first_emitted && buffered >= prime_frames)
                    || (first_emitted && buffered >= chunk_sz)
                {
                    let pcm = self
                        .model
                        .vocos
                        .decode_step(&denorm_buf, buffered, &mut vocos_state);
                    denorm_buf.clear();
                    buffered = 0;
                    if !pcm.is_empty() {
                        first_emitted = true;
                        if let Some(trimmed) = trimmer.push(&pcm) {
                            total_samples += trimmed.len();
                            let arr = Float32Array::from(trimmed.as_slice());
                            let _ = on_chunk.call1(&JsValue::NULL, &arr);
                        }
                    }
                }
            }
            if buffered > 0 {
                let pcm = self
                    .model
                    .vocos
                    .decode_step(&denorm_buf, buffered, &mut vocos_state);
                if !pcm.is_empty() {
                    if let Some(trimmed) = trimmer.push(&pcm) {
                        total_samples += trimmed.len();
                        let arr = Float32Array::from(trimmed.as_slice());
                        let _ = on_chunk.call1(&JsValue::NULL, &arr);
                    }
                }
            }
            let tail = self.model.vocos.flush(&mut vocos_state);
            if !tail.is_empty() {
                if let Some(trimmed) = trimmer.push(&tail) {
                    total_samples += trimmed.len();
                    let arr = Float32Array::from(trimmed.as_slice());
                    let _ = on_chunk.call1(&JsValue::NULL, &arr);
                }
            }
            if let Some(rem) = trimmer.finish() {
                total_samples += rem.len();
                let arr = Float32Array::from(rem.as_slice());
                let _ = on_chunk.call1(&JsValue::NULL, &arr);
            }
            if ci + 1 < n_chunks {
                let gap = if is_para { 10800 } else { 5280 };
                let zeros = vec![0.0f32; gap];
                total_samples += gap;
                let arr = Float32Array::from(zeros.as_slice());
                let _ = on_chunk.call1(&JsValue::NULL, &arr);
            }
        }

        Ok(format!(
            "{{\"backend\":\"webgpu\",\"steps\":{total_steps},\"samples\":{total_samples}}}"
        ))
    }
}
