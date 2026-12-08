/* tslint:disable */
/* eslint-disable */

export class Lab {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Layer-by-layer readouts for the current position under `spec` (JSON, see `engine/src/spec.rs`).
     */
    analyze(spec: string): string;
    fen(): string;
    forget_history(): void;
    /**
     * Moves played since the root position, as a JSON array of UCI strings.
     */
    moves(): string;
    /**
     * `weights`: bytes of `t82.safetensors`.
     */
    constructor(weights: Uint8Array);
    play(uci: string): void;
    /**
     * Start a new game from `fen` (or the initial position), then play `moves` (UCI, space-separated).
     */
    reset(fen?: string | null, moves?: string | null): void;
    undo(): boolean;
}

/**
 * Board state without the model (works before weights are downloaded).
 * Returns JSON `{fen, turn, check, moves: [{uci, san}], history_san: [..], outcome}`.
 */
export function position_info(fen?: string | null, moves?: string | null): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_lab_free: (a: number, b: number) => void;
    readonly lab_analyze: (a: number, b: number, c: number) => [number, number, number, number];
    readonly lab_fen: (a: number) => [number, number];
    readonly lab_forget_history: (a: number) => void;
    readonly lab_moves: (a: number) => [number, number];
    readonly lab_new: (a: number, b: number) => [number, number, number];
    readonly lab_play: (a: number, b: number, c: number) => [number, number];
    readonly lab_reset: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly lab_undo: (a: number) => number;
    readonly position_info: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
