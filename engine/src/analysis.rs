//! One-call analysis: game + spec → layer-by-layer readouts over the legal moves.

use serde::Serialize;
use shakmaty::{Color, Position};

use crate::chess::{Game, LegalMove};
use crate::model::Model;
use crate::spec::{Spec, SpecError};
use crate::weights::N_LAYERS;

#[derive(Clone, Debug, Serialize)]
pub struct MoveInfo {
    pub uci: String,
    pub san: String,
    pub index: usize,
}

impl From<LegalMove> for MoveInfo {
    fn from(m: LegalMove) -> Self {
        MoveInfo { uci: m.uci, san: m.san, index: m.index }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Readout {
    /// "Input", "L0".."L13", "Full" (paper labels; readout `i + 1` = after encoder layer `i`).
    pub label: String,
    /// Probability of each legal move (same order as `Analysis::moves`), legal-masked softmax.
    pub probs: Vec<f32>,
    pub wdl: [f32; 3],
    pub mlh: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Analysis {
    pub fen: String,
    pub black_to_move: bool,
    pub moves: Vec<MoveInfo>,
    /// 16 readouts: Input, L0..L13, Full.
    pub readouts: Vec<Readout>,
}

pub fn label(i: usize) -> String {
    match i {
        0 => "Input".into(),
        i if i == N_LAYERS => "Full".into(),
        i => format!("L{}", i - 1),
    }
}

pub fn legal_softmax(logits: &[f32], idx: &[usize]) -> Vec<f32> {
    let max = idx.iter().map(|&i| logits[i]).fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = idx.iter().map(|&i| (logits[i] - max).exp()).collect();
    let s: f32 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

pub fn analyze(model: &Model, game: &Game, spec: &Spec) -> Result<Analysis, SpecError> {
    let black = game.position().turn() == Color::Black;
    let mut iv = spec.interventions(black)?;
    let moves: Vec<MoveInfo> = game.legal_moves().into_iter().map(Into::into).collect();
    let idx: Vec<usize> = moves.iter().map(|m| m.index).collect();
    let lens = model.lens_all(&game.planes(), &mut iv);
    let readouts = lens.into_iter().enumerate().map(|(i, o)| Readout {
        label: label(i),
        probs: if idx.is_empty() { vec![] } else { legal_softmax(&o.policy_logits, &idx) },
        wdl: o.wdl,
        mlh: o.mlh,
    }).collect();
    Ok(Analysis { fen: game.fen(), black_to_move: black, moves, readouts })
}
