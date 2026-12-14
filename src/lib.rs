//! Pure safe Rust, zero-dependency inference for `lilnormalizer-uk`, the three-part Ukrainian
//! text normalizer (span detector + form/case head + span verbalizer) of `normalizer/`.
//!
//! Loads one `.safetensors` file written by `normalizer/scripts/export_safetensors.py`; every
//! matrix is either FP32 or per-row INT8 (W8A8 at run time). No input preprocessing.

#![forbid(unsafe_code)]

pub mod json;
pub mod model;
pub mod ops;
pub mod st;
pub mod text;
pub mod vocab;

pub use model::{Normalizer, Prof, Span, Trace};
