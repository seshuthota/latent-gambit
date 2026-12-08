//! Game state → Lc0 input planes, and moves ↔ Lc0 policy indices.
//!
//! Matches `leela_interp.LeelaBoard` exactly (classic 112-plane format):
//! - 8 history slots × 13 planes: 6 "us" pieces, 6 "them" pieces (P N B R Q K), repetition.
//!   All slots use the *current* side to move's perspective (ranks mirrored when Black).
//! - 104..112: us O-O-O, us O-O, them O-O-O, them O-O, side to move (Black = 1),
//!   rule-50 halfmove count (raw), all zeros, all ones.

use std::collections::HashMap;
use std::fmt;

use shakmaty::fen::Fen;
use shakmaty::san::SanPlus;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Piece, Position, Role};

use crate::policy_index::POLICY_MOVES;
use crate::weights::{PLANES, TOKENS};

#[derive(Debug)]
pub struct ChessError(pub String);
impl fmt::Display for ChessError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ChessError {}

const ROLES: [Role; 6] = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];

/// A legal move with its policy index for the current position.
#[derive(Clone, Debug)]
pub struct LegalMove {
    pub uci: String,
    pub san: String,
    pub index: usize,
}

/// A game: a root position plus the moves played from it. History matters to the network.
#[derive(Clone)]
pub struct Game {
    positions: Vec<Chess>,
    keys: Vec<u64>,
    moves: Vec<String>,
}

impl Game {
    pub fn startpos() -> Self {
        Self::from_position(Chess::default())
    }

    pub fn from_fen(fen: &str) -> Result<Self, ChessError> {
        let pos: Chess = Fen::from_ascii(fen.trim().as_bytes())
            .map_err(|e| ChessError(format!("bad FEN: {e}")))?
            .into_position(CastlingMode::Standard)
            .map_err(|e| ChessError(format!("illegal position: {e}")))?;
        Ok(Self::from_position(pos))
    }

    fn from_position(pos: Chess) -> Self {
        let key = key(&pos);
        Game { positions: vec![pos], keys: vec![key], moves: vec![] }
    }

    pub fn position(&self) -> &Chess {
        self.positions.last().unwrap()
    }

    pub fn moves(&self) -> &[String] {
        &self.moves
    }

    pub fn fen(&self) -> String {
        Fen::from_position(self.position(), EnPassantMode::Legal).to_string()
    }

    pub fn play_uci(&mut self, uci: &str) -> Result<(), ChessError> {
        let pos = self.position();
        let m = UciMove::from_ascii(uci.as_bytes())
            .map_err(|e| ChessError(format!("bad UCI `{uci}`: {e}")))?
            .to_move(pos)
            .map_err(|e| ChessError(format!("illegal move `{uci}`: {e}")))?;
        let mut next = pos.clone();
        next.play_unchecked(m);
        self.keys.push(key(&next));
        self.positions.push(next);
        self.moves.push(uci.to_string());
        Ok(())
    }

    pub fn undo(&mut self) -> bool {
        if self.moves.is_empty() {
            return false;
        }
        self.positions.pop();
        self.keys.pop();
        self.moves.pop();
        true
    }

    /// Remove all history before the current position (the network then sees an empty past).
    pub fn forget_history(&mut self) {
        let pos = self.position().clone();
        *self = Self::from_position(pos);
    }

    /// Input planes `[112 × 8 × 8]` (row = rank from the side to move, col = file).
    pub fn planes(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; PLANES * TOKENS];
        let cur = self.position();
        let us = cur.turn();
        let flip = us == Color::Black;

        // Repetition counts per position, as python-chess transposition keys.
        let mut seen: HashMap<u64, u32> = HashMap::new();
        let mut reps = Vec::with_capacity(self.keys.len());
        for k in &self.keys {
            let c = seen.entry(*k).or_insert(0);
            reps.push(*c >= 1);
            *c += 1;
        }

        let n = self.positions.len();
        for h in 0..8.min(n) {
            let pos = &self.positions[n - 1 - h];
            let board = pos.board();
            for (ci, color) in [us, !us].into_iter().enumerate() {
                for (ri, role) in ROLES.into_iter().enumerate() {
                    let plane = h * 13 + ci * 6 + ri;
                    for sq in board.by_piece(Piece { color, role }) {
                        let mut s = usize::from(sq);
                        if flip {
                            s ^= 56; // mirror rank
                        }
                        out[plane * TOKENS + s] = 1.0;
                    }
                }
            }
            if reps[n - 1 - h] {
                fill(&mut out, h * 13 + 12, 1.0);
            }
        }

        let castles = cur.castles();
        fill(&mut out, 104, castles.has(us, CastlingSide::QueenSide) as u8 as f32);
        fill(&mut out, 105, castles.has(us, CastlingSide::KingSide) as u8 as f32);
        fill(&mut out, 106, castles.has(!us, CastlingSide::QueenSide) as u8 as f32);
        fill(&mut out, 107, castles.has(!us, CastlingSide::KingSide) as u8 as f32);
        fill(&mut out, 108, flip as u8 as f32);
        fill(&mut out, 109, cur.halfmoves() as f32);
        fill(&mut out, 111, 1.0);
        out
    }

    /// Legal moves in the current position with their policy indices.
    pub fn legal_moves(&self) -> Vec<LegalMove> {
        let pos = self.position();
        pos.legal_moves()
            .into_iter()
            .map(|m| {
                let uci = m.to_uci(CastlingMode::Standard).to_string();
                let index = policy_index(pos, &uci).expect("every legal move has a policy index");
                let san = SanPlus::from_move(pos.clone(), m).to_string();
                LegalMove { uci, san, index }
            })
            .collect()
    }
}

fn key(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

fn fill(out: &mut [f32], plane: usize, v: f32) {
    out[plane * TOKENS..(plane + 1) * TOKENS].fill(v);
}

fn index_table() -> &'static HashMap<&'static str, usize> {
    static T: std::sync::OnceLock<HashMap<&'static str, usize>> = std::sync::OnceLock::new();
    T.get_or_init(|| POLICY_MOVES.iter().enumerate().map(|(i, m)| (*m, i)).collect())
}

/// Policy index of a UCI move in `pos` (same rules as `LeelaBoard.batch_uci2idx`).
pub fn policy_index(pos: &Chess, uci: &str) -> Option<usize> {
    let us = pos.turn();
    let mut m: Vec<u8> = uci.trim_end_matches('n').bytes().collect();
    if m.len() < 4 {
        return None;
    }
    if us == Color::Black {
        m[1] = b'9' - (m[1] - b'0');
        m[3] = b'9' - (m[3] - b'0');
    }
    let mut s = String::from_utf8(m).ok()?;
    let castling_rights = pos.castles().has(us, CastlingSide::KingSide) || pos.castles().has(us, CastlingSide::QueenSide);
    if castling_rights {
        // With castling rights, Lc0 swaps king-two-squares with king-takes-rook.
        s = match s.as_str() {
            "e1g1" => "e1h1".into(),
            "e1h1" => "e1g1".into(),
            "e1c1" => "e1a1".into(),
            "e1a1" => "e1c1".into(),
            _ => s,
        };
    }
    index_table().get(s.as_str()).copied()
}

/// Move string for a policy index, from the side to move's perspective (inverse of `policy_index`
/// for display; castling is shown as the king's two-square move).
pub fn policy_move(pos: &Chess, index: usize) -> Option<String> {
    pos.legal_moves()
        .into_iter()
        .map(|m| m.to_uci(CastlingMode::Standard).to_string())
        .find(|u| policy_index(pos, u) == Some(index))
}
