use half::{bf16, f16};
use serde::Deserialize;
use std::collections::HashMap;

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

pub struct SafeTensors<'a> {
    data: &'a [u8],
    tensors: HashMap<String, TensorInfo>,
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
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len])
            .map_err(|e| format!("Invalid UTF-8 in safetensors header: {e}"))?;
        let raw_map: HashMap<String, serde_json::Value> = serde_json::from_str(header_str)
            .map_err(|e| format!("Invalid JSON in safetensors header: {e}"))?;

        let data = &bytes[8 + header_len..];
        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let info: RawTensorInfo = serde_json::from_value(v)
                .map_err(|e| format!("Invalid tensor entry '{k}': {e}"))?;
            let dtype = DType::from_str(&info.dtype)?;
            let [start, end] = info.data_offsets;
            if end > data.len() || start > end {
                return Err(format!(
                    "Tensor '{k}' offsets [{start}, {end}] out of bounds ({})",
                    data.len()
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
        Ok(Self { data, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{name}'"))
    }

    pub fn raw_bytes(&self, name: &str) -> Result<(&TensorInfo, &'a [u8]), String> {
        let info = self.info(name)?;
        Ok((info, &self.data[info.start..info.end]))
    }

    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (info, raw) = self.raw_bytes(name)?;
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

    pub fn load_u32(&self, name: &str) -> Result<(Vec<usize>, Vec<u32>), String> {
        let (info, raw) = self.raw_bytes(name)?;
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
        let (info, raw) = self.raw_bytes(name)?;
        match info.dtype {
            DType::U32 | DType::U8 => Ok((info.shape.clone(), raw.to_vec())),
            other => Err(format!("Expected U32/U8 for '{name}', got {other:?}")),
        }
    }
}
