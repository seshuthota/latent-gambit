//! gambit-engine: the Leela T82 transformer with interpretability hooks.
//!
//! - [`model::Model`]: forward pass, heads, and the paper's post-LN logit lens.
//! - [`hooks`]: named sites, selections and intervention operations.
//! - [`chess`]: game state → input planes, moves ↔ policy indices.
//! - [`ops`]: CPU reference kernels (the semantics other backends must match).

pub mod analysis;
pub mod chess;
pub mod hooks;
pub mod model;
pub mod ops;
pub mod policy_index;
pub mod spec;
pub mod weights;

pub use hooks::{Hooks, Intervention, Interventions, NoHooks, Op, Selection, Site};
pub use model::{Model, Output};
pub use weights::Weights;
pub use chess::{Game, LegalMove};
pub use analysis::{analyze, Analysis};
pub use spec::Spec;
pub use shakmaty;
