//! T82 weights, loaded from the safetensors file written by `reference/m0_reference.py`.

use safetensors::{Dtype, SafeTensors};

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("safetensors: {0}")]
    Format(#[from] safetensors::SafeTensorError),
    #[error("missing tensor `{0}`")]
    Missing(String),
    #[error("tensor `{0}` has dtype {1:?}, expected {2}")]
    Dtype(String, Dtype, &'static str),
    #[error("tensor `{name}` has shape {got:?}, expected {want:?}")]
    Shape { name: String, got: Vec<usize>, want: Vec<usize> },
}

pub const N_LAYERS: usize = 15;
pub const D: usize = 768;
pub const HEADS: usize = 24;
pub const D_HEAD: usize = 32;
pub const D_FFN: usize = 1024;
pub const TOKENS: usize = 64;
pub const PLANES: usize = 112;
pub const POLICY: usize = 1858;
const LN_EPS: f32 = 1e-6;
const SMOLGEN_LN_EPS: f32 = 1e-3;

pub struct Linear {
    pub w: Vec<f32>, // [in × out], row-major
    pub b: Vec<f32>, // [out]
    pub d_in: usize,
}

pub struct Norm {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub eps: f32,
}

pub struct Layer {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub qk_scale: f32,
    pub smol_compress: Vec<f32>, // [768 × 32], no bias
    pub smol_dense1: Linear,     // 2048 → 256
    pub smol_ln1: Norm,
    pub smol_dense2: Linear,     // 256 → 6144
    pub smol_ln2: Norm,
    pub alpha_in: f32,
    pub ln1: Norm,
    pub ffn1: Linear,
    pub ffn2: Linear,
    pub alpha_out: f32,
    pub ln2: Norm,
}

pub struct Weights {
    pub embed: Linear,            // 176 → 768
    pub pos_encoding: Vec<f32>,   // [64 × 64]
    pub gate_mul: Vec<f32>,       // [64 × 768]
    pub gate_add: Vec<f32>,       // [64 × 768]
    pub smolgen_w: Vec<f32>,      // [256 × 4096], shared by all layers
    pub layers: Vec<Layer>,
    pub pol_dense1: Linear,
    pub pol_q: Linear,
    pub pol_k: Linear,
    pub pol_scale: f32,
    pub pol_promotion: Vec<f32>,  // [768 × 4]
    pub mapping: Vec<u32>,        // [1858] indices into the 4288 raw policy
    pub val_embed: Linear,
    pub val_dense1: Linear,
    pub val_dense2: Linear,
    pub mlh_embed: Linear,
    pub mlh_dense1: Linear,
    pub mlh_dense2: Linear,
}

struct Loader<'a>(SafeTensors<'a>);

impl Loader<'_> {
    fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, LoadError> {
        let t = self.0.tensor(name).map_err(|_| LoadError::Missing(name.into()))?;
        if t.dtype() != Dtype::F32 {
            return Err(LoadError::Dtype(name.into(), t.dtype(), "F32"));
        }
        if t.shape() != shape {
            return Err(LoadError::Shape { name: name.into(), got: t.shape().to_vec(), want: shape.to_vec() });
        }
        Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }
    fn scalar(&self, name: &str) -> Result<f32, LoadError> {
        Ok(self.f32(name, &[1])?[0])
    }
    fn linear(&self, base: &str, w: &str, b: &str, d_in: usize, d_out: usize) -> Result<Linear, LoadError> {
        Ok(Linear {
            w: self.f32(&format!("{base}/{w}"), &[d_in, d_out])?,
            b: self.f32(&format!("{base}/{b}"), &[d_out])?,
            d_in,
        })
    }
    /// Lc0 naming: `<base>/w/w` and `<base>/b/w`.
    fn dense(&self, base: &str, d_in: usize, d_out: usize) -> Result<Linear, LoadError> {
        self.linear(base, "w/w", "b/w", d_in, d_out)
    }
    /// Head naming: `<base>/matmul/w` and `<base>/add/w`.
    fn head(&self, base: &str, d_in: usize, d_out: usize) -> Result<Linear, LoadError> {
        self.linear(base, "matmul/w", "add/w", d_in, d_out)
    }
    fn norm(&self, base: &str, d: usize, eps: f32) -> Result<Norm, LoadError> {
        Ok(Norm {
            gamma: self.f32(&format!("{base}/w/scale"), &[d])?,
            beta: self.f32(&format!("{base}/w/bias"), &[d])?,
            eps,
        })
    }
}

impl Weights {
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, LoadError> {
        let l = Loader(SafeTensors::deserialize(bytes)?);
        let mut layers = Vec::with_capacity(N_LAYERS);
        for j in 0..N_LAYERS {
            let e = format!("encoder{j}");
            layers.push(Layer {
                q: l.dense(&format!("{e}/mha/Q"), D, D)?,
                k: l.dense(&format!("{e}/mha/K"), D, D)?,
                v: l.dense(&format!("{e}/mha/V"), D, D)?,
                o: l.dense(&format!("{e}/mha/out/dense"), D, D)?,
                qk_scale: l.scalar(&format!("{e}/mha/QK/scale/w"))?,
                smol_compress: l.f32(&format!("{e}/smolgen/compress/w"), &[D, 32])?,
                smol_dense1: l.dense(&format!("{e}/smolgen/dense1"), 2048, 256)?,
                smol_ln1: l.norm(&format!("{e}/smolgen/ln1"), 256, SMOLGEN_LN_EPS)?,
                smol_dense2: l.dense(&format!("{e}/smolgen/dense2"), 256, HEADS * 256)?,
                smol_ln2: l.norm(&format!("{e}/smolgen/ln2"), HEADS * 256, SMOLGEN_LN_EPS)?,
                alpha_in: l.scalar(&format!("{e}/alpha*input/w"))?,
                ln1: l.norm(&format!("{e}/ln1"), D, LN_EPS)?,
                ffn1: l.dense(&format!("{e}/ffn/dense1"), D, D_FFN)?,
                ffn2: l.dense(&format!("{e}/ffn/dense2"), D_FFN, D)?,
                alpha_out: l.scalar(&format!("{e}/alpha*out1/w"))?,
                ln2: l.norm(&format!("{e}/ln2"), D, LN_EPS)?,
            });
        }
        let map_t = l.0.tensor("const/mapping_table").map_err(|_| LoadError::Missing("const/mapping_table".into()))?;
        if map_t.dtype() != Dtype::I32 {
            return Err(LoadError::Dtype("const/mapping_table".into(), map_t.dtype(), "I32"));
        }
        let mapping = map_t.data().chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32).collect();
        Ok(Weights {
            embed: l.linear("attn_body", "matmul/w", "add/w", PLANES + TOKENS, D)?,
            pos_encoding: l.f32("const/pos_encoding", &[1, TOKENS, TOKENS])?,
            gate_mul: l.f32("ip_mul_gate/w", &[TOKENS, D])?,
            gate_add: l.f32("ip_add_gate/w", &[TOKENS, D])?,
            smolgen_w: l.f32("const/smolgen_w", &[256, TOKENS * TOKENS])?,
            layers,
            pol_dense1: l.head("policy/dense1", D, D)?,
            pol_q: l.head("policy/Q", D, D)?,
            pol_k: l.head("policy/K", D, D)?,
            pol_scale: l.scalar("policy/scale/w")?,
            pol_promotion: l.f32("policy/promotion/matmul/w", &[D, 4])?,
            mapping,
            val_embed: l.head("value/embed", D, 32)?,
            val_dense1: l.head("value/dense1", 2048, 128)?,
            val_dense2: l.head("value/dense2", 128, 3)?,
            mlh_embed: l.head("mlh/embed", D, 8)?,
            mlh_dense1: l.head("mlh/dense1", 512, 128)?,
            mlh_dense2: l.head("mlh/dense2", 128, 1)?,
        })
    }
}
