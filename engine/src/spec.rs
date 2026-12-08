//! JSON experiment spec: interventions written with real square names, resolved against a game.
//!
//! ```json
//! { "interventions": [
//!     { "site": {"kind": "attn_pattern", "layer": 12},
//!       "select": {"heads": [12], "query": ["d1"], "keys": ["f1"]},
//!       "op": {"op": "zero"} },
//!     { "site": {"kind": "attn_z", "layer": 14}, "select": {"heads": [3, 7]}, "op": {"op": "zero"} },
//!     { "site": {"kind": "resid_post", "layer": 13}, "select": {"squares": ["e4"]},
//!       "op": {"op": "add", "vector": [/* 768 */], "alpha": -0.5} }
//! ] }
//! ```
//!
//! Squares are board squares (`a1`..`h8`). The network sees the board from the side to move,
//! so for Black they are mirrored to tokens internally.

use serde::{Deserialize, Serialize};

use crate::hooks::{Interventions, Op, Selection, Site};
use crate::weights::{D_HEAD, HEADS, N_LAYERS, TOKENS};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Spec {
    #[serde(default)]
    pub interventions: Vec<InterventionSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InterventionSpec {
    pub site: SiteSpec,
    #[serde(default)]
    pub select: SelectSpec,
    pub op: OpSpec,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SiteSpec {
    Embed,
    AttnPattern { layer: usize },
    AttnZ { layer: usize },
    AttnOut { layer: usize },
    ResidMid { layer: usize },
    FfnHidden { layer: usize },
    FfnOut { layer: usize },
    ResidPost { layer: usize },
}

/// Every field is optional; omitted = all.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SelectSpec {
    /// Rows by square (all sites except `attn_pattern`, where `query` is used).
    pub squares: Option<Vec<String>>,
    /// `attn_pattern` and `attn_z`: which heads.
    pub heads: Option<Vec<usize>>,
    /// `attn_pattern`: query squares (the square doing the attending).
    pub query: Option<Vec<String>>,
    /// `attn_pattern`: key squares (the square attended to).
    pub keys: Option<Vec<String>>,
    /// `ffn_hidden`: neuron indices (0..1024).
    pub neurons: Option<Vec<usize>>,
    /// Residual sites: raw dimensions (0..768).
    pub dims: Option<Vec<usize>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OpSpec {
    Zero,
    Scale { factor: f32 },
    Add { vector: Vec<f32>, alpha: f32 },
    Set { vector: Vec<f32> },
    Clamp { min: f32, max: f32 },
}

#[derive(Debug, thiserror::Error)]
pub enum SpecError {
    #[error("layer {0} out of range (0..15)")]
    Layer(usize),
    #[error("bad square `{0}`")]
    Square(String),
    #[error("head {0} out of range (0..24)")]
    Head(usize),
    #[error("index {0} out of range for this site")]
    Index(usize),
    #[error("`{0}` is not valid for site {1:?}")]
    Field(&'static str, SiteSpec),
    #[error("vector length {got} does not match site width {cols} or full size {full}")]
    VectorLen { got: usize, cols: usize, full: usize },
}

/// Board square name → token index for the side to move (`black` mirrors ranks).
pub fn square_token(name: &str, black: bool) -> Result<usize, SpecError> {
    let b = name.as_bytes();
    if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
        return Err(SpecError::Square(name.into()));
    }
    let sq = (b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize;
    Ok(if black { sq ^ 56 } else { sq })
}

/// Token index → board square name for the side to move.
pub fn token_square(token: usize, black: bool) -> String {
    let sq = if black { token ^ 56 } else { token };
    format!("{}{}", (b'a' + (sq % 8) as u8) as char, sq / 8 + 1)
}

impl SiteSpec {
    pub fn site(self) -> Result<Site, SpecError> {
        use SiteSpec::*;
        let chk = |l: usize| if l < N_LAYERS { Ok(l) } else { Err(SpecError::Layer(l)) };
        Ok(match self {
            Embed => Site::Embed,
            AttnPattern { layer } => Site::AttnPattern(chk(layer)?),
            AttnZ { layer } => Site::AttnZ(chk(layer)?),
            AttnOut { layer } => Site::AttnOut(chk(layer)?),
            ResidMid { layer } => Site::ResidMid(chk(layer)?),
            FfnHidden { layer } => Site::FfnHidden(chk(layer)?),
            FfnOut { layer } => Site::FfnOut(chk(layer)?),
            ResidPost { layer } => Site::ResidPost(chk(layer)?),
        })
    }
}

fn squares(v: &Option<Vec<String>>, black: bool) -> Result<Option<Vec<usize>>, SpecError> {
    v.as_ref().map(|s| s.iter().map(|n| square_token(n, black)).collect()).transpose()
}

fn bounded(v: &Option<Vec<usize>>, max: usize) -> Result<Option<Vec<usize>>, SpecError> {
    if let Some(v) = v {
        if let Some(&bad) = v.iter().find(|&&i| i >= max) {
            return Err(SpecError::Index(bad));
        }
    }
    Ok(v.clone())
}

impl InterventionSpec {
    pub fn resolve(&self, black: bool) -> Result<(Site, Selection, Op), SpecError> {
        let site = self.site.site()?;
        let s = &self.select;
        let reject = |field: &'static str, present: bool| if present { Err(SpecError::Field(field, self.site)) } else { Ok(()) };
        let sel = match site {
            Site::AttnPattern(_) => {
                reject("squares", s.squares.is_some())?;
                reject("neurons", s.neurons.is_some())?;
                reject("dims", s.dims.is_some())?;
                let heads = bounded(&s.heads, HEADS).map_err(|e| match e { SpecError::Index(h) => SpecError::Head(h), e => e })?
                    .unwrap_or_else(|| (0..HEADS).collect());
                let queries = squares(&s.query, black)?.unwrap_or_else(|| (0..TOKENS).collect());
                let rows = heads.iter().flat_map(|h| queries.iter().map(move |q| h * TOKENS + q)).collect();
                Selection { rows: Some(rows), cols: squares(&s.keys, black)? }
            }
            Site::AttnZ(_) => {
                reject("query/keys", s.query.is_some() || s.keys.is_some())?;
                reject("neurons", s.neurons.is_some())?;
                reject("dims", s.dims.is_some())?;
                let cols = bounded(&s.heads, HEADS).map_err(|e| match e { SpecError::Index(h) => SpecError::Head(h), e => e })?
                    .map(|hs| hs.iter().flat_map(|h| h * D_HEAD..(h + 1) * D_HEAD).collect());
                Selection { rows: squares(&s.squares, black)?, cols }
            }
            Site::FfnHidden(_) => {
                reject("heads/query/keys", s.heads.is_some() || s.query.is_some() || s.keys.is_some())?;
                reject("dims", s.dims.is_some())?;
                Selection { rows: squares(&s.squares, black)?, cols: bounded(&s.neurons, site.cols())? }
            }
            _ => {
                reject("heads/query/keys", s.heads.is_some() || s.query.is_some() || s.keys.is_some())?;
                reject("neurons", s.neurons.is_some())?;
                Selection { rows: squares(&s.squares, black)?, cols: bounded(&s.dims, site.cols())? }
            }
        };
        let full = site_len(site);
        let check = |v: &Vec<f32>| {
            if v.len() == site.cols() || v.len() == full { Ok(()) }
            else { Err(SpecError::VectorLen { got: v.len(), cols: site.cols(), full }) }
        };
        let op = match &self.op {
            OpSpec::Zero => Op::Zero,
            OpSpec::Scale { factor } => Op::Scale(*factor),
            OpSpec::Add { vector, alpha } => { check(vector)?; Op::Add { v: vector.clone(), alpha: *alpha } }
            OpSpec::Set { vector } => { check(vector)?; Op::Set(vector.clone()) }
            OpSpec::Clamp { min, max } => Op::Clamp { min: *min, max: *max },
        };
        Ok((site, sel, op))
    }
}

pub fn site_len(site: Site) -> usize {
    match site {
        Site::AttnPattern(_) => HEADS * TOKENS * TOKENS,
        s => TOKENS * s.cols(),
    }
}

impl Spec {
    /// Resolve against the side to move (`black` = Black to move).
    pub fn interventions(&self, black: bool) -> Result<Interventions, SpecError> {
        let mut iv = Interventions::new();
        for s in &self.interventions {
            let (site, sel, op) = s.resolve(black)?;
            iv = iv.add(site, sel, op);
        }
        Ok(iv)
    }
}
