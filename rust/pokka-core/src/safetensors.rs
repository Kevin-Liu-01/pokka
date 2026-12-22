use half::{bf16, f16};
use serde::Deserialize;
use std::borrow::Cow;
#[cfg(not(target_arch = "wasm32"))]
use std::cell::RefCell;
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    U32,
    I32,
    U8,
}

impl DType {
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "U32" => Ok(DType::U32),
            "I32" => Ok(DType::I32),
            "U8" => Ok(DType::U8),
            other => Err(format!("Unsupported safetensors dtype: {other}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

#[derive(Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

enum Source<'a> {
    Bytes(&'a [u8]),
    #[cfg(not(target_arch = "wasm32"))]
    File {
        file: RefCell<File>,
        data_start: u64,
    },
}

pub struct SafeTensors<'a> {
    source: Source<'a>,
    tensors: HashMap<String, TensorInfo>,
}

fn parse_header(
    header_bytes: &[u8],
    data_len: usize,
) -> Result<HashMap<String, TensorInfo>, String> {
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|e| format!("Invalid UTF-8 in safetensors header: {e}"))?;
    let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
        .map_err(|e| format!("Invalid JSON in safetensors header: {e}"))?;

    let mut tensors = HashMap::with_capacity(raw_map.len());
    for (k, v) in raw_map {
        if k == "__metadata__" {
            continue;
        }
        let info: RawTensorInfo =
            serde_json::from_value(v).map_err(|e| format!("Invalid tensor entry '{k}': {e}"))?;
        let dtype = DType::from_str(&info.dtype)?;
        let [start, end] = info.data_offsets;
        if end > data_len || start > end {
            return Err(format!(
                "Tensor '{k}' offsets [{start}, {end}] out of bounds ({data_len})"
            ));
        }
        tensors.insert(
            k,
            TensorInfo {
                dtype,
                shape: info.shape,
                start,
                end,
            },
        );
    }
    Ok(tensors)
}

impl<'a> SafeTensors<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("Safetensors file too short".into());
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + header_len > bytes.len() {
            return Err(format!(
                "Invalid safetensors header length: {header_len} > {}",
                bytes.len() - 8
            ));
        }
        let data = &bytes[8 + header_len..];
        let tensors = parse_header(&bytes[8..8 + header_len], data.len())?;
        Ok(Self {
            source: Source::Bytes(data),
            tensors,
        })
    }

    /// Open a safetensors file and parse only its header; tensor payloads are read on demand
    /// one tensor at a time without buffering the entire file in RAM.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: impl AsRef<Path>) -> Result<SafeTensors<'static>, String> {
        let mut file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open {}: {e}", path.as_ref().display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat {}: {e}", path.as_ref().display()))?
            .len();
        if file_len < 8 {
            return Err("Safetensors file too short".into());
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("Failed to read safetensors header length: {e}"))?;
        let header_len_u64 = u64::from_le_bytes(len_buf);
        if 8u64
            .checked_add(header_len_u64)
            .map_or(true, |end| end > file_len)
        {
            return Err(format!(
                "Invalid safetensors header length: {header_len_u64} > {}",
                file_len - 8
            ));
        }
        let header_len = header_len_u64 as usize;
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("Failed to read safetensors header: {e}"))?;
        let data_start = 8 + header_len_u64;
        let data_len = (file_len - data_start) as usize;
        let tensors = parse_header(&header_bytes, data_len)?;
        Ok(SafeTensors {
            source: Source::File {
                file: RefCell::new(file),
                data_start,
            },
            tensors,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{name}'"))
    }

    fn read_raw(&self, name: &str) -> Result<(&TensorInfo, Cow<'a, [u8]>), String> {
        let info = self.info(name)?;
        match &self.source {
            Source::Bytes(data) => Ok((info, Cow::Borrowed(&data[info.start..info.end]))),
            #[cfg(not(target_arch = "wasm32"))]
            Source::File { file, data_start } => {
                let len = info.end - info.start;
                let mut buf = vec![0u8; len];
                let mut f = file.borrow_mut();
                f.seek(SeekFrom::Start(data_start + info.start as u64))
                    .map_err(|e| format!("Failed to seek to tensor '{name}': {e}"))?;
                f.read_exact(&mut buf)
                    .map_err(|e| format!("Failed to read tensor '{name}': {e}"))?;
                Ok((info, Cow::Owned(buf)))
            }
        }
    }

    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (info, raw) = self.read_raw(name)?;
        let out = match info.dtype {
            DType::F32 => {
                let n = raw.len() / 4;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(4) {
                    v.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                v
            }
            DType::F16 => {
                let n = raw.len() / 2;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(2) {
                    v.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
                }
                v
            }
            DType::BF16 => {
                let n = raw.len() / 2;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(2) {
                    v.push(bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
                }
                v
            }
            other => {
                return Err(format!("Cannot load tensor '{name}' ({other:?}) as f32"));
            }
        };
        Ok((info.shape.clone(), out))
    }

    /// Load a floating-point tensor as IEEE-754 `f16` bit patterns (`u16`).
    /// For `F16` tensors this preserves exact bits while halving RAM vs `Vec<f32>`.
    pub fn load_f16_bits(&self, name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
        let (info, raw) = self.read_raw(name)?;
        let out = match info.dtype {
            DType::F16 => {
                let n = raw.len() / 2;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(2) {
                    v.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                v
            }
            DType::F32 => {
                let n = raw.len() / 4;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(4) {
                    let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    v.push(f16::from_f32(f).to_bits());
                }
                v
            }
            DType::BF16 => {
                let n = raw.len() / 2;
                let mut v = Vec::with_capacity(n);
                for chunk in raw.chunks_exact(2) {
                    let f = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                    v.push(f16::from_f32(f).to_bits());
                }
                v
            }
            other => {
                return Err(format!("Cannot load tensor '{name}' ({other:?}) as f16"));
            }
        };
        Ok((info.shape.clone(), out))
    }

    pub fn load_u32(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>), String> {
        let (info, raw) = self.read_raw(name)?;
        if info.dtype != DType::U32 {
            return Err(format!("Expected U32 for '{name}', got {:?}", info.dtype));
        }
        let n = raw.len() / 4;
        let mut v = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            v.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((info.shape.clone(), v))
    }

    pub fn load_u8_packed(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>), String> {
        let (info, raw) = self.read_raw(name)?;
        match info.dtype {
            DType::U32 | DType::U8 => Ok((info.shape.clone(), raw.into_owned())),
            other => Err(format!("Expected U32/U8 for '{name}', got {other:?}")),
        }
    }
}
