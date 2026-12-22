pub mod chunking;
pub mod config;
pub mod flow;
pub mod frontend;
pub mod language;
pub mod mimi;
pub mod model;
pub mod normalizer;
pub mod ops;
mod pool;
pub mod pos_tagger;
mod readings;
pub mod safetensors;
mod sampling;
pub mod transformer;
pub mod vocos;
#[cfg(any(feature = "wgpu-gpu", feature = "wgpu-web"))]
pub mod wgpu_backend;

pub use config::BundleConfig;
pub use frontend::{apply_edge_fade, trim_chunk_silence, PokkaFrontend, StreamSilenceTrimmer};
pub use model::{GenParams, GenStats, PokkaModel};
#[cfg(any(feature = "wgpu-gpu", feature = "wgpu-web"))]
pub use wgpu_backend::WgpuEngine;

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod gpu_common;

#[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
mod metal_backend;
#[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
pub use metal_backend::MetalEngine;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) mod cuda_backend;
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use cuda_backend::CudaEngine;
