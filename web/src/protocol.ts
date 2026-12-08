// Messages between the UI and the engine worker, and the engine's JSON shapes.

export interface MoveInfo { uci: string; san: string; index: number }
export interface Readout { label: string; probs: number[]; wdl: [number, number, number]; mlh: number }
export interface Analysis { fen: string; black_to_move: boolean; moves: MoveInfo[]; readouts: Readout[] }

export interface PositionInfo {
  fen: string;
  turn: "white" | "black";
  check: boolean;
  moves: { uci: string; san: string }[];
  history_san: string[];
  outcome: string | null;
}

// Mirrors engine/src/spec.rs.
export type SiteSpec =
  | { kind: "embed" }
  | { kind: "attn_pattern" | "attn_z" | "attn_out" | "resid_mid" | "ffn_hidden" | "ffn_out" | "resid_post"; layer: number };
export interface SelectSpec { squares?: string[]; heads?: number[]; query?: string[]; keys?: string[]; neurons?: number[]; dims?: number[] }
export type OpSpec =
  | { op: "zero" }
  | { op: "scale"; factor: number }
  | { op: "add"; vector: number[]; alpha: number }
  | { op: "set"; vector: number[] }
  | { op: "clamp"; min: number; max: number };
export interface InterventionSpec { site: SiteSpec; select?: SelectSpec; op: OpSpec }
export interface Spec { interventions: InterventionSpec[] }

export type ToWorker =
  | { type: "position"; id: number; fen: string | null; moves: string[] }
  | { type: "load" }
  | { type: "analyze"; id: number; fen: string | null; moves: string[]; forgetHistory: boolean; spec: Spec };

export type FromWorker =
  | { type: "position"; id: number; info: PositionInfo }
  | { type: "progress"; loaded: number; total: number; cached: boolean; parsing?: boolean }
  | { type: "ready"; ms: number }
  | { type: "analysis"; id: number; analysis: Analysis; ms: number }
  | { type: "error"; id?: number; message: string };

export interface Puzzle {
  id: string;
  set: "forgotten" | "solved";
  rating: number;
  themes: string;
  start_fen: string;
  history: string[];
  solution: string[];
}
