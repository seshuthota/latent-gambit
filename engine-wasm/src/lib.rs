//! Browser bindings. One `Lab` holds the model and the current game; JSON in, JSON out.

use gambit_engine::{analyze, Game, Model, Spec, Weights};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Lab {
    model: Model,
    game: Game,
}

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

#[wasm_bindgen]
impl Lab {
    /// `weights`: bytes of `t82.safetensors`.
    #[wasm_bindgen(constructor)]
    pub fn new(weights: Vec<u8>) -> Result<Lab, JsError> {
        let w = Weights::from_safetensors(&weights).map_err(err)?;
        drop(weights);
        Ok(Lab { model: Model::new(w), game: Game::startpos() })
    }

    /// Start a new game from `fen` (or the initial position), then play `moves` (UCI, space-separated).
    pub fn reset(&mut self, fen: Option<String>, moves: Option<String>) -> Result<(), JsError> {
        let mut g = match fen.as_deref().map(str::trim).filter(|f| !f.is_empty()) {
            Some(f) => Game::from_fen(f).map_err(err)?,
            None => Game::startpos(),
        };
        for m in moves.unwrap_or_default().split_whitespace() {
            g.play_uci(m).map_err(err)?;
        }
        self.game = g;
        Ok(())
    }

    pub fn play(&mut self, uci: &str) -> Result<(), JsError> {
        self.game.play_uci(uci).map_err(err)
    }

    pub fn undo(&mut self) -> bool {
        self.game.undo()
    }

    pub fn forget_history(&mut self) {
        self.game.forget_history();
    }

    pub fn fen(&self) -> String {
        self.game.fen()
    }

    /// Moves played since the root position, as a JSON array of UCI strings.
    pub fn moves(&self) -> String {
        serde_json::to_string(self.game.moves()).unwrap()
    }

    /// Layer-by-layer readouts for the current position under `spec` (JSON, see `engine/src/spec.rs`).
    pub fn analyze(&self, spec: &str) -> Result<String, JsError> {
        let spec: Spec = if spec.trim().is_empty() { Spec::default() } else { serde_json::from_str(spec).map_err(err)? };
        let a = analyze(&self.model, &self.game, &spec).map_err(err)?;
        serde_json::to_string(&a).map_err(err)
    }
}

/// Board state without the model (works before weights are downloaded).
/// Returns JSON `{fen, turn, check, moves: [{uci, san}], history_san: [..], outcome}`.
#[wasm_bindgen]
pub fn position_info(fen: Option<String>, moves: Option<String>) -> Result<String, JsError> {
    use gambit_engine::shakmaty::{san::SanPlus, uci::UciMove, Position};
    let mut g = match fen.as_deref().map(str::trim).filter(|f| !f.is_empty()) {
        Some(f) => Game::from_fen(f).map_err(err)?,
        None => Game::startpos(),
    };
    let mut history_san = vec![];
    for m in moves.unwrap_or_default().split_whitespace() {
        let pos = g.position().clone();
        let mv = UciMove::from_ascii(m.as_bytes()).map_err(err)?.to_move(&pos).map_err(err)?;
        history_san.push(SanPlus::from_move(pos.clone(), mv).to_string());
        g.play_uci(m).map_err(err)?;
    }
    let pos = g.position();
    let legal: Vec<_> = g.legal_moves().into_iter().map(|m| serde_json::json!({"uci": m.uci, "san": m.san})).collect();
    let outcome = { let o = pos.outcome(); o.is_known().then(|| o.to_string()) };
    Ok(serde_json::json!({
        "fen": g.fen(),
        "turn": if pos.turn().is_white() { "white" } else { "black" },
        "check": pos.is_check(),
        "moves": legal,
        "history_san": history_san,
        "outcome": outcome,
    }).to_string())
}
