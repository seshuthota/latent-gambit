//! Hook sites and interventions.
//!
//! Every site's tensor is viewed as a 2-D matrix (rows × cols) so one selection/operation
//! vocabulary works everywhere:
//!
//! | Site            | rows                     | cols                         |
//! |-----------------|--------------------------|------------------------------|
//! | `Embed`         | 64 squares               | 768                          |
//! | `AttnPattern(l)`| 24 heads × 64 queries    | 64 keys                      |
//! | `AttnZ(l)`      | 64 squares               | 768 = 24 heads × 32          |
//! | `AttnOut(l)`    | 64 squares               | 768                          |
//! | `ResidMid(l)`   | 64 squares               | 768 (after ln1)              |
//! | `FfnHidden(l)`  | 64 squares               | 1024 neurons                 |
//! | `FfnOut(l)`     | 64 squares               | 768                          |
//! | `ResidPost(l)`  | 64 squares               | 768 (after ln2)              |

use std::collections::HashMap;

use crate::weights::{D, D_FFN, D_HEAD, TOKENS};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    Embed,
    AttnPattern(usize),
    AttnZ(usize),
    AttnOut(usize),
    ResidMid(usize),
    FfnHidden(usize),
    FfnOut(usize),
    ResidPost(usize),
}

impl Site {
    pub fn cols(self) -> usize {
        match self {
            Site::AttnPattern(_) => TOKENS,
            Site::FfnHidden(_) => D_FFN,
            _ => D,
        }
    }
}

/// Called at every site during a forward pass; may read or modify the tensor in place.
pub trait Hooks {
    fn visit(&mut self, site: Site, x: &mut [f32]);
}

/// No-op hooks: the unmodified model.
pub struct NoHooks;
impl Hooks for NoHooks {
    fn visit(&mut self, _: Site, _: &mut [f32]) {}
}

impl<F: FnMut(Site, &mut [f32])> Hooks for F {
    fn visit(&mut self, site: Site, x: &mut [f32]) {
        self(site, x)
    }
}

/// Which elements of a site's (rows × cols) view an operation touches. `None` = all.
#[derive(Clone, Debug, Default)]
pub struct Selection {
    pub rows: Option<Vec<usize>>,
    pub cols: Option<Vec<usize>>,
}

impl Selection {
    pub fn all() -> Self {
        Self::default()
    }
    pub fn squares(sq: &[usize]) -> Self {
        Selection { rows: Some(sq.to_vec()), cols: None }
    }
    /// Columns of `AttnZ` belonging to the given heads (head ablation).
    pub fn heads(heads: &[usize]) -> Self {
        let cols = heads.iter().flat_map(|h| h * D_HEAD..(h + 1) * D_HEAD).collect();
        Selection { rows: None, cols: Some(cols) }
    }
    /// One attention-pattern entry: `head`, `query` square attending to `key` square.
    pub fn attn_entry(head: usize, query: usize, key: usize) -> Self {
        Selection { rows: Some(vec![head * TOKENS + query]), cols: Some(vec![key]) }
    }
    pub fn neurons(n: &[usize]) -> Self {
        Selection { rows: None, cols: Some(n.to_vec()) }
    }
}

#[derive(Clone, Debug)]
pub enum Op {
    Zero,
    Scale(f32),
    /// Add `alpha · v`; `v` has length `cols` (broadcast over selected rows) or the full tensor.
    Add { v: Vec<f32>, alpha: f32 },
    /// Overwrite with `v`; same broadcasting as `Add` (mean-ablation, activation patching).
    Set(Vec<f32>),
    Clamp { min: f32, max: f32 },
}

#[derive(Clone, Debug)]
pub struct Intervention {
    pub site: Site,
    pub sel: Selection,
    pub op: Op,
}

/// A list of interventions plus sites to record. Recording happens after interventions,
/// so it shows what downstream computation actually sees.
#[derive(Default)]
pub struct Interventions {
    pub list: Vec<Intervention>,
    pub record: Vec<Site>,
    pub recorded: HashMap<Site, Vec<f32>>,
}

impl Interventions {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(mut self, site: Site, sel: Selection, op: Op) -> Self {
        self.list.push(Intervention { site, sel, op });
        self
    }
    pub fn recording(mut self, sites: &[Site]) -> Self {
        self.record.extend_from_slice(sites);
        self
    }
}

impl Hooks for Interventions {
    fn visit(&mut self, site: Site, x: &mut [f32]) {
        for iv in self.list.iter().filter(|iv| iv.site == site) {
            apply(x, site.cols(), &iv.sel, &iv.op);
        }
        if self.record.contains(&site) {
            self.recorded.insert(site, x.to_vec());
        }
    }
}

pub fn apply(x: &mut [f32], cols: usize, sel: &Selection, op: &Op) {
    let rows = x.len() / cols;
    let all_rows: Vec<usize>;
    let rs: &[usize] = match &sel.rows {
        Some(r) => r,
        None => { all_rows = (0..rows).collect(); &all_rows }
    };
    let all_cols: Vec<usize>;
    let cs: &[usize] = match &sel.cols {
        Some(c) => c,
        None => { all_cols = (0..cols).collect(); &all_cols }
    };
    let src = |v: &[f32], r: usize, c: usize| if v.len() == cols { v[c] } else { v[r * cols + c] };
    for &r in rs {
        for &c in cs {
            let e = &mut x[r * cols + c];
            match op {
                Op::Zero => *e = 0.0,
                Op::Scale(s) => *e *= s,
                Op::Add { v, alpha } => *e += alpha * src(v, r, c),
                Op::Set(v) => *e = src(v, r, c),
                Op::Clamp { min, max } => *e = e.clamp(*min, *max),
            }
        }
    }
}
