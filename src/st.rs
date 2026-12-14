//! safetensors reader (format: u64 LE header length, JSON header, raw little-endian tensor data).

use std::collections::HashMap;

use crate::json::{self, Json};
use crate::ops::WeightMatrix;

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct SafeTensors<'a> {
    data: &'a [u8],
    entries: HashMap<String, Entry>,
    meta: HashMap<String, String>,
}

impl<'a> SafeTensors<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("safetensors: file too short".into());
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if 8 + n > bytes.len() {
            return Err("safetensors: header length past end of file".into());
        }
        let hdr = std::str::from_utf8(&bytes[8..8 + n]).map_err(|e| format!("safetensors: {e}"))?;
        let root = json::parse(hdr)?;
        let data = &bytes[8 + n..];
        let mut entries = HashMap::new();
        let mut meta = HashMap::new();
        for (k, v) in root.as_obj().ok_or("safetensors: header is not an object")? {
            if k == "__metadata__" {
                for (mk, mv) in v.as_obj().ok_or("safetensors: bad __metadata__")? {
                    meta.insert(mk.clone(), mv.as_str().unwrap_or_default().to_string());
                }
                continue;
            }
            let num = |j: &Json| j.as_f64().map(|x| x as usize);
            let dtype = v.get("dtype").and_then(Json::as_str).ok_or("safetensors: dtype")?;
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(Json::as_arr)
                .ok_or("safetensors: shape")?
                .iter()
                .map(|j| num(j).ok_or("safetensors: shape value"))
                .collect::<Result<_, _>>()?;
            let off = v.get("data_offsets").and_then(Json::as_arr).ok_or("safetensors: offsets")?;
            let (start, end) = (num(&off[0]).unwrap_or(0), num(&off[1]).unwrap_or(0));
            if end > data.len() || start > end {
                return Err(format!("safetensors: tensor {k} out of bounds"));
            }
            entries.insert(k.clone(), Entry { dtype: dtype.to_string(), shape, start, end });
        }
        Ok(Self { data, entries, meta })
    }

    pub fn meta(&self, key: &str) -> Result<&str, String> {
        self.meta
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| format!("safetensors: metadata {key:?} missing"))
    }

    pub fn meta_usize(&self, key: &str) -> Result<usize, String> {
        self.meta(key)?
            .parse()
            .map_err(|_| format!("safetensors: metadata {key:?} is not an integer"))
    }

    pub fn meta_list(&self, key: &str) -> Result<Vec<usize>, String> {
        self.meta(key)?
            .split(',')
            .map(|s| s.trim().parse().map_err(|_| format!("safetensors: bad list {key:?}")))
            .collect()
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    fn raw(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&'a [u8], String> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| format!("safetensors: tensor {name:?} missing"))?;
        if e.dtype != dtype {
            return Err(format!("safetensors: {name} is {} not {dtype}", e.dtype));
        }
        if e.shape != shape {
            return Err(format!("safetensors: {name} shape {:?} != {:?}", e.shape, shape));
        }
        Ok(&self.data[e.start..e.end])
    }

    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        Ok(self
            .raw(name, "F32", shape)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn i32(&self, name: &str, shape: &[usize]) -> Result<Vec<i32>, String> {
        Ok(self
            .raw(name, "I32", shape)?
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// A [rows, cols] matrix stored as F32 `name`, or as `name.q8` (I8) + `name.scale` (F32 [rows]).
    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<WeightMatrix, String> {
        if self.has(name) {
            return Ok(WeightMatrix::F32 { rows, cols, data: self.f32(name, &[rows, cols])? });
        }
        let q = self.raw(&format!("{name}.q8"), "I8", &[rows, cols])?;
        let scales = self.f32(&format!("{name}.scale"), &[rows])?;
        Ok(WeightMatrix::Q8Row {
            rows,
            cols,
            scales,
            data: q.iter().map(|&b| b as i8).collect(),
        })
    }
}
