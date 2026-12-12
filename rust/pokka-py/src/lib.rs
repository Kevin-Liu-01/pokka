use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pokka_core::{apply_edge_fade, trim_chunk_silence, GenParams, GenStats, PokkaFrontend, PokkaModel};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn stats_to_pydict<'py>(py: Python<'py>, st: &GenStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("steps", st.steps)?;
    d.set_item("samples", st.samples)?;
    d.set_item("seconds", st.samples as f64 / 24000.0)?;
    d.set_item("prefill_ms", st.prefill_ms)?;
    d.set_item("ttfa_ms", st.ttfa_ms)?;
    d.set_item("total_ms", st.total_ms)?;
    d.set_item(
        "speed_xrt",
        if st.total_ms > 0.0 {
            (st.samples as f64 / 24000.0) / (st.total_ms / 1000.0)
        } else {
            0.0
        },
    )?;
    d.set_item("decode_ms_per_step", st.decode_ms_per_step)?;
    d.set_item("vocos_ms_per_step", st.vocos_ms_per_step)?;
    Ok(d)
}

#[pyclass(name = "PokkaEngine")]
struct PyPokkaEngine {
    model: PokkaModel,
    frontend: Option<PokkaFrontend>,
}

#[pymethods]
impl PyPokkaEngine {
    #[new]
    #[pyo3(signature = (bundle_dir, q8_flow = true, load_frontend = true))]
    fn new(bundle_dir: &str, q8_flow: bool, load_frontend: bool) -> PyResult<Self> {
        let model = PokkaModel::from_dir(bundle_dir, q8_flow)
            .map_err(PyRuntimeError::new_err)?;
        let frontend = if load_frontend {
            PokkaFrontend::from_bundle_dir(bundle_dir).ok()
        } else {
            None
        };
        Ok(Self { model, frontend })
    }

    #[pyo3(signature = (text, lang = "en", variety = None))]
    fn normalize(&self, text: &str, lang: &str, variety: Option<&str>) -> PyResult<String> {
        let fe = self
            .frontend
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Frontend not loaded"))?;
        Ok(fe.normalize(lang, text, variety))
    }

    #[pyo3(signature = (text, lang = "en", variety = None))]
    fn encode(&self, text: &str, lang: &str, variety: Option<&str>) -> PyResult<Vec<u32>> {
        let fe = self
            .frontend
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Frontend not loaded"))?;
        Ok(fe.encode(lang, text, variety))
    }

    #[pyo3(signature = (
        text,
        lang = "en",
        voice = None,
        variety = None,
        temp = 0.25,
        chunk_frames = 8,
        max_tokens_per_chunk = 280,
        seed = 470
    ))]
    #[allow(clippy::too_many_arguments)]
    fn generate<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        lang: &str,
        voice: Option<&str>,
        variety: Option<&str>,
        temp: f32,
        chunk_frames: usize,
        max_tokens_per_chunk: usize,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let fe = self
            .frontend
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Frontend not loaded"))?;
        let eff_var = variety.or_else(|| if lang == "en" { Some("en-US") } else { None });
        let voice_key = voice.unwrap_or(lang);
        let (v_frames, v_lat) = self
            .model
            .resolve_voice(voice_key, eff_var)
            .map_err(PyRuntimeError::new_err)?;
        let v_copy = v_lat.to_vec();
        let plan = fe.split_text_for_tts(text, lang, eff_var, max_tokens_per_chunk);
        let encoded_chunks: Vec<(Vec<u32>, bool)> = plan
            .into_iter()
            .map(|(ct, is_para)| (fe.encode(lang, &ct, eff_var), is_para))
            .collect();

        let (wav, stats) = py.allow_threads(|| {
            let t0 = std::time::Instant::now();
            let mut all_wav = Vec::new();
            let mut total_steps = 0usize;
            let mut first_ttfa = 0.0f64;
            let mut total_prefill = 0.0f64;
            let mut dec_sum = 0.0f64;
            let mut voc_sum = 0.0f64;
            let n_chunks = encoded_chunks.len();
            for (ci, (toks, is_para)) in encoded_chunks.into_iter().enumerate() {
                let params = GenParams {
                    temp,
                    chunk_frames,
                    seed: seed + ci as u64,
                    ..GenParams::default()
                };
                let (w_raw, st) = self
                    .model
                    .synthesize_tokens(&toks, &v_copy, v_frames, &params, None);
                if ci == 0 {
                    first_ttfa = st.ttfa_ms;
                }
                total_prefill += st.prefill_ms;
                total_steps += st.steps;
                dec_sum += st.decode_ms_per_step * st.steps as f64;
                voc_sum += st.vocos_ms_per_step * st.steps as f64;
                let mut w = trim_chunk_silence(&w_raw);
                apply_edge_fade(&mut w, 120);
                all_wav.extend_from_slice(&w);
                if ci + 1 < n_chunks {
                    let gap = if is_para { 10800 } else { 5280 };
                    all_wav.resize(all_wav.len() + gap, 0.0);
                }
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let stats = GenStats {
                steps: total_steps,
                samples: all_wav.len(),
                prefill_ms: total_prefill,
                ttfa_ms: first_ttfa,
                total_ms,
                decode_ms_per_step: if total_steps > 0 { dec_sum / total_steps as f64 } else { 0.0 },
                vocos_ms_per_step: if total_steps > 0 { voc_sum / total_steps as f64 } else { 0.0 },
            };
            (all_wav, stats)
        });
        let arr = PyArray1::from_vec(py, wav);
        let dict = stats_to_pydict(py, &stats)?;
        Ok((arr, dict))
    }

    fn list_voices(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.model.preset_voices.keys().cloned().collect();
        keys.sort();
        keys
    }

    #[pyo3(signature = (
        token_ids,
        voice = "en-us-f",
        variety = None,
        temp = 0.25,
        eos_threshold = -4.0,
        steps_after_eos = 2,
        min_steps_before_eos = 6,
        max_steps = 300,
        chunk_frames = 8,
        seed = 470
    ))]
    #[allow(clippy::too_many_arguments)]
    fn synthesize_tokens<'py>(
        &self,
        py: Python<'py>,
        token_ids: Vec<u32>,
        voice: &str,
        variety: Option<&str>,
        temp: f32,
        eos_threshold: f32,
        steps_after_eos: usize,
        min_steps_before_eos: usize,
        max_steps: usize,
        chunk_frames: usize,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let (v_frames, v_lat) = self
            .model
            .resolve_voice(voice, variety)
            .map_err(PyRuntimeError::new_err)?;
        let v_copy = v_lat.to_vec();
        let params = GenParams {
            temp,
            eos_threshold,
            steps_after_eos,
            min_steps_before_eos,
            max_steps,
            chunk_frames,
            seed,
        };
        let (wav, stats) = py.allow_threads(|| {
            self.model
                .synthesize_tokens(&token_ids, &v_copy, v_frames, &params, None)
        });
        let arr = PyArray1::from_vec(py, wav);
        let dict = stats_to_pydict(py, &stats)?;
        Ok((arr, dict))
    }

    #[pyo3(signature = (
        token_ids,
        voice_latents,
        temp = 0.25,
        eos_threshold = -4.0,
        steps_after_eos = 2,
        min_steps_before_eos = 6,
        max_steps = 300,
        chunk_frames = 8,
        seed = 470
    ))]
    #[allow(clippy::too_many_arguments)]
    fn synthesize_with_latents<'py>(
        &self,
        py: Python<'py>,
        token_ids: Vec<u32>,
        voice_latents: PyReadonlyArray2<'py, f32>,
        temp: f32,
        eos_threshold: f32,
        steps_after_eos: usize,
        min_steps_before_eos: usize,
        max_steps: usize,
        chunk_frames: usize,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let shape = voice_latents.shape();
        if shape.len() != 2 || shape[1] != 32 {
            return Err(PyRuntimeError::new_err(format!(
                "voice_latents must have shape [T, 32], got {shape:?}"
            )));
        }
        let v_frames = shape[0];
        let v_copy: Vec<f32> = voice_latents.as_array().iter().copied().collect();
        let params = GenParams {
            temp,
            eos_threshold,
            steps_after_eos,
            min_steps_before_eos,
            max_steps,
            chunk_frames,
            seed,
        };
        let (wav, stats) = py.allow_threads(|| {
            self.model
                .synthesize_tokens(&token_ids, &v_copy, v_frames, &params, None)
        });
        let arr = PyArray1::from_vec(py, wav);
        let dict = stats_to_pydict(py, &stats)?;
        Ok((arr, dict))
    }
}

#[pymodule]
fn pokka_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPokkaEngine>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
