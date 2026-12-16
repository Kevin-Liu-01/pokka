use pokka_core::{GenParams, GenStats, PokkaModel};
use std::sync::Arc;
#[cfg(feature = "wgpu-gpu")]
use std::sync::Mutex;

pub struct Runtime {
    pub model: Arc<PokkaModel>,
    backend: Backend,
}
enum Backend {
    Cpu,
    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    Metal(Mutex<Box<pokka_core::MetalEngine<Arc<PokkaModel>>>>),
    #[cfg(feature = "wgpu-gpu")]
    Wgpu(Mutex<Box<pokka_core::WgpuEngine>>),
}

impl Runtime {
    pub fn new(dir: &str, q8: bool, name: &str) -> Result<Self, String> {
        let model = Arc::new(PokkaModel::from_dir(dir, q8)?);
        let make = |requested| match requested {
            "cpu" => Ok(Backend::Cpu),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            "metal" => pokka_core::MetalEngine::new(model.clone(), 1024)
                .map(|e| Backend::Metal(Mutex::new(Box::new(e)))),
            #[cfg(feature = "wgpu-gpu")]
            "wgpu" => (if name == "auto" {
                pokka_core::WgpuEngine::hardware(&model, 1024)
            } else {
                pokka_core::WgpuEngine::new_blocking(&model, 1024)
            })
            .map(|e| Backend::Wgpu(Mutex::new(Box::new(e)))),
            _ => Err(format!("backend {requested} unavailable in this build")),
        };
        let backend = if name == "auto" {
            make("metal")
                .or_else(|_| make("wgpu"))
                .unwrap_or(Backend::Cpu)
        } else {
            make(name)?
        };
        Ok(Self { model, backend })
    }
    pub fn name(&self) -> &'static str {
        match self.backend {
            Backend::Cpu => "cpu",
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::Metal(_) => "metal",
            #[cfg(feature = "wgpu-gpu")]
            Backend::Wgpu(_) => "wgpu",
        }
    }
    pub fn stream(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
        emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<GenStats, String> {
        let frames = voice.len() / 32;
        match &self.backend {
            Backend::Cpu => Ok(self
                .model
                .stream_until(ids, voice, frames, params, None, emit)),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::Metal(gpu) => gpu
                .try_lock()
                .map_err(|_| "Metal stream already active")?
                .stream_until(ids, voice, frames, params, None, emit),
            #[cfg(feature = "wgpu-gpu")]
            Backend::Wgpu(gpu) => gpu
                .try_lock()
                .map_err(|_| "WebGPU stream already active")?
                .stream_until(&self.model, ids, voice, frames, params, None, emit),
        }
    }
    pub fn synthesize(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
    ) -> Result<(Vec<f32>, GenStats), String> {
        let mut wave = Vec::new();
        let stats = self.stream(ids, voice, params, |pcm| {
            wave.extend_from_slice(pcm);
            true
        })?;
        Ok((wave, stats))
    }
}
