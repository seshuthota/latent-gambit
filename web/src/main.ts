import "chessground/assets/chessground.base.css";
import "chessground/assets/chessground.cburnett.css";
import "./style.css";

import { Chessground } from "chessground";
import type { Api } from "chessground/api";
import type { Key } from "chessground/types";
import type { DrawBrushes, DrawShape } from "chessground/draw";
import type {
  Analysis, FromWorker, InterventionSpec, PositionInfo, Puzzle, Spec, ToWorker,
} from "./protocol";

// ---------------------------------------------------------------- elements
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

// ---------------------------------------------------------------- state
interface Change { spec: InterventionSpec; label: string }

const state = {
  puzzles: [] as Puzzle[],
  lens: {} as Record<string, Analysis>,
  puzzle: null as Puzzle | null,
  startFen: null as string | null,
  moves: [] as string[], // whole line, including moves you have stepped back from
  sans: [] as string[],
  ply: 0, // how many of `moves` are on the board
  info: null as PositionInfo | null,
  analysis: null as Analysis | null, // what the ladder shows (changed network if changes exist)
  baseline: null as Analysis | null, // unchanged network, when changes exist
  selected: 15,
  tracked: null as string | null,
  changes: [] as Change[],
  model: "none" as "none" | "loading" | "ready",
  useHistory: true,
  orientation: "white" as "white" | "black",
};

// ---------------------------------------------------------------- worker
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
let nextId = 1;
const pending = new Map<number, (m: FromWorker) => void>();
const send = (m: ToWorker) => worker.postMessage(m);
function request<T extends FromWorker>(make: (id: number) => ToWorker): Promise<T> {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, (m) => (m.type === "error" ? reject(new Error(m.message)) : resolve(m as T)));
    send(make(id));
  });
}
worker.onmessage = (ev: MessageEvent<FromWorker>) => {
  const m = ev.data;
  if ("id" in m && m.id !== undefined && pending.has(m.id)) {
    pending.get(m.id)!(m);
    pending.delete(m.id);
    return;
  }
  if (m.type === "progress") showProgress(m.loaded, m.total, m.cached, m.parsing);
  if (m.type === "ready") onModelReady(m.ms);
  if (m.type === "error") {
    setModelStatus(m.message, true);
    if (state.model === "loading") {
      // Let the user try again.
      state.model = "none";
      ($("load") as HTMLButtonElement).disabled = false;
      $("model").querySelector(".bar")?.remove();
      renderLadder();
    }
  }
};

// ---------------------------------------------------------------- board
const ground: Api = Chessground($("board"), {
  coordinates: true,
  animation: { duration: 150 },
  movable: { free: false, showDests: true, events: { after: onUserMove } },
  draggable: { showGhost: true },
  drawable: {
    enabled: true,
    brushes: {
      tracked: { key: "tk", color: "#2f6fde", opacity: 0.9, lineWidth: 10 },
      final: { key: "fn", color: "#b4246b", opacity: 0.85, lineWidth: 10 },
      other: { key: "ot", color: "#5b6676", opacity: 0.6, lineWidth: 10 },
      // Chessground's defaults, kept for right-click drawing.
      green: { key: "g", color: "#15781B", opacity: 1, lineWidth: 10 },
      red: { key: "r", color: "#882020", opacity: 1, lineWidth: 10 },
      blue: { key: "b", color: "#003088", opacity: 1, lineWidth: 10 },
      yellow: { key: "y", color: "#e68f00", opacity: 1, lineWidth: 10 },
    } as DrawBrushes,
  },
});

// Chessground caches the board's size; redraw whenever the layout changes it.
new ResizeObserver((entries) => {
  if (entries.some((e) => e.contentRect.width > 0)) ground.redrawAll();
}).observe($("board"));
if (import.meta.env.DEV) (window as unknown as { __lg: unknown }).__lg = { ground, state };

function onUserMove(orig: Key, dest: Key) {
  const piece = ground.state.pieces.get(dest);
  const promo = piece?.role === "pawn" && (dest[1] === "8" || dest[1] === "1") ? "q" : "";
  playUci(`${orig}${dest}${promo}`);
}

function applied() {
  return state.moves.slice(0, state.ply);
}

function playUci(uci: string): Promise<void> | undefined {
  const legal = state.info?.moves.find((m) => m.uci === uci);
  if (!legal || state.info?.outcome) return;
  if (state.moves[state.ply] === uci) {
    state.ply += 1;
  } else {
    state.moves = state.moves.slice(0, state.ply).concat(uci);
    state.sans = state.sans.slice(0, state.ply).concat(legal.san);
    state.ply = state.moves.length;
  }
  state.tracked = null;
  return refresh();
}

function goPly(ply: number) {
  if (ply < 0 || ply > state.moves.length || ply === state.ply) return;
  state.ply = ply;
  state.tracked = null;
  refresh();
}

function destsFrom(info: PositionInfo): Map<Key, Key[]> {
  const d = new Map<Key, Key[]>();
  for (const m of info.moves) {
    const from = m.uci.slice(0, 2) as Key;
    const to = m.uci.slice(2, 4) as Key;
    if (!d.has(from)) d.set(from, []);
    if (!d.get(from)!.includes(to)) d.get(from)!.push(to);
  }
  return d;
}

// ---------------------------------------------------------------- position + analysis
let refreshToken = 0;
let orientToTurn = false; // after choosing a position, show it from the side to move

async function refresh() {
  const token = ++refreshToken;
  const info = (await request<Extract<FromWorker, { type: "position" }>>((id) => ({
    type: "position", id, fen: state.startFen, moves: applied(),
  }))).info;
  if (token !== refreshToken) return;
  state.info = info;
  info.history_san.forEach((san, i) => { state.sans[i] = san; });
  if (orientToTurn) {
    state.orientation = info.turn;
    orientToTurn = false;
  }
  const last = applied().at(-1);
  ground.set({
    fen: info.fen,
    orientation: state.orientation,
    turnColor: info.turn,
    check: info.check,
    lastMove: last ? [last.slice(0, 2) as Key, last.slice(2, 4) as Key] : undefined,
    movable: { color: info.outcome ? undefined : info.turn, dests: destsFrom(info) },
  });
  ($("fen") as HTMLInputElement).value = info.fen;
  renderHistory();
  renderPuzzleNote();
  renderPreset();
  await analyse(token);
}

function atPuzzleStart() {
  const p = state.puzzle;
  const played = applied();
  return !!p && played.length === p.history.length && played.every((m, i) => m === p.history[i]);
}

async function analyse(token: number) {
  state.analysis = null;
  state.baseline = null;
  const status = $("analysis-status");
  const precomputed = state.puzzle && atPuzzleStart() && state.useHistory && state.changes.length === 0
    ? state.lens[state.puzzle.id] : undefined;

  if (state.model !== "ready") {
    if (precomputed) {
      state.analysis = precomputed;
    }
    status.textContent = "";
    renderLadder();
    return;
  }

  status.textContent = "Analysing…";
  renderLadder(true);
  const run = (spec: Spec) => request<Extract<FromWorker, { type: "analysis" }>>((id) => ({
    type: "analyze", id, fen: state.startFen, moves: applied(), forgetHistory: !state.useHistory, spec,
  }));
  try {
    const t0 = performance.now();
    const base = await run({ interventions: [] });
    if (token !== refreshToken) return;
    if (state.changes.length) {
      const changed = await run({ interventions: state.changes.map((c) => c.spec) });
      if (token !== refreshToken) return;
      state.baseline = base.analysis;
      state.analysis = changed.analysis;
    } else {
      state.analysis = base.analysis;
    }
    status.textContent = "";
    console.debug(`Analysed in ${Math.round(performance.now() - t0)} ms`);
  } catch (e) {
    status.textContent = `Analysis failed: ${(e as Error).message}`;
  }
  renderLadder();
}

// ---------------------------------------------------------------- ladder
function topMoves(a: Analysis, layer: number, k: number) {
  const r = a.readouts[layer];
  return r.probs.map((p, i) => ({ p, i })).sort((x, y) => y.p - x.p).slice(0, k);
}

function trackedIndex(a: Analysis): number {
  if (state.tracked) {
    const i = a.moves.findIndex((m) => m.uci === state.tracked);
    if (i >= 0) return i;
  }
  const sol = state.puzzle && atPuzzleStart() ? state.puzzle.solution[0] : null;
  const s = sol ? a.moves.findIndex((m) => m.uci === sol) : -1;
  if (s >= 0) return s;
  return topMoves(a, 15, 1)[0]?.i ?? -1;
}

const pct = (p: number) => (p >= 0.995 ? "100%" : p < 0.005 ? "<1%" : `${Math.round(p * 100)}%`);
const where = (label: string) => (label === "Input" ? "the input" : label === "Full" ? "the final output" : label);

// One sentence that says what the ladder shows.
function renderSummary() {
  const s = $("summary");
  const a = state.analysis;
  if (!a || !a.moves.length) { s.replaceChildren(); return; }
  const ti = trackedIndex(a);
  const probs = a.readouts.map((r) => r.probs[ti]);
  const peak = probs.reduce((best, p, i) => (p > probs[best] ? i : best), 0);
  const fin = topMoves(a, 15, 1)[0];
  const move = el("b", "tracked", a.moves[ti].san);
  if (fin.i === ti) {
    const first = a.readouts.findIndex((_, l) => topMoves(a, l, 1)[0].i === ti);
    s.replaceChildren(move, ` is the network's final choice (${pct(probs[15])}).`,
      first >= 0 && first < 15 ? ` It is already the top choice at ${where(a.readouts[first].label)}.` : "");
  } else {
    s.replaceChildren(move, ` reaches ${pct(probs[peak])} at ${where(a.readouts[peak].label)}, but the final output picks `,
      el("b", "final", a.moves[fin.i].san), ` (${pct(fin.p)}) instead.`);
  }
  const base = state.baseline;
  const bi = base ? base.moves.findIndex((m) => m.uci === a.moves[ti].uci) : -1;
  if (base && bi >= 0) s.append(` Without your changes it ends at ${pct(base.readouts[15].probs[bi])}.`);
}

function backButton(label: string) {
  const b = el("button", "primary", label);
  b.disabled = state.ply === 0;
  b.onclick = () => goPly(state.ply - 1);
  return b;
}

function backToPuzzleButton() {
  const p = state.puzzle;
  if (!p || state.ply <= p.history.length) return null;
  const b = el("button", "", "Back to the puzzle");
  b.onclick = () => goPly(p.history.length);
  return b;
}

function renderPlay() {
  const box = $("play");
  if (!box) return;
  box.replaceChildren();
  const info = state.info;
  const a = state.analysis;
  if (!info) return;
  if (info.outcome) {
    box.append(el("span", "whose", `Game over (${info.outcome}).`));
    box.append(backButton("Back one move"));
    const puzzleBack = backToPuzzleButton();
    if (puzzleBack) box.append(puzzleBack);
    return;
  }
  const side = info.turn === "white" ? "White" : "Black";
  box.append(el("span", "whose", `${side} to move`));
  const puzzleBack = backToPuzzleButton();
  if (puzzleBack) box.append(puzzleBack);
  if (!a?.moves.length) return;
  const ti = trackedIndex(a);
  const fin = topMoves(a, 15, 1)[0];
  // Readout 13 is paper layer 12 (the row labeled L12). Playing its top move
  // treats that layer as the model's output.
  const l12 = topMoves(a, 13, 1)[0];
  const button = (uci: string, label: string, primary = false) => {
    const b = el("button", primary ? "primary" : "", label);
    b.onclick = () => playUci(uci);
    return b;
  };
  const trackedIsLayer12 = !!l12 && l12.i === ti;
  box.append(button(a.moves[ti].uci, trackedIsLayer12 ? `Layer 12 plays ${a.moves[ti].san}` : `Play ${a.moves[ti].san}`, true));
  if (fin && fin.i !== ti) box.append(button(a.moves[fin.i].uci, `Play final output ${a.moves[fin.i].san}`));
  if (l12 && l12.i !== ti && l12.i !== fin?.i) box.append(button(a.moves[l12.i].uci, `Layer 12 plays ${a.moves[l12.i].san}`));
  const layerName = a.readouts[state.selected]?.label ?? "This layer";
  const who = layerName === "Full" ? "the final output" : layerName;
  const once = el("button", "", `Let ${who} play`);
  once.title = "Play this layer's top move, then read the new position.";
  once.onclick = () => { void letLayerPlay(1); };
  const run = el("button", "", "4 moves");
  run.title = `Let ${who} play the next four moves, for both sides.`;
  run.onclick = () => { void letLayerPlay(4); };
  box.append(once, run);
}

let playRun = 0;
async function letLayerPlay(plies: number) {
  const run = ++playRun;
  const layer = state.selected;
  for (let i = 0; i < plies; i++) {
    if (run !== playRun) return;
    const a = state.analysis;
    if (!a?.moves.length || state.info?.outcome) return;
    const top = topMoves(a, Math.min(layer, a.readouts.length - 1), 1)[0];
    if (!top) return;
    const played = playUci(a.moves[top.i].uci);
    if (!played) return;
    await played;
  }
}

function topProbIndex(probs: number[]) {
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  return best;
}

function puzzleSolvedAt(p: Puzzle, layer: number) {
  const a = state.lens[p.id];
  if (!a) return false;
  const idx = a.moves.findIndex((m) => m.uci === p.solution[0]);
  return idx >= 0 && topProbIndex(a.readouts[layer].probs) === idx;
}

let solveCache: { forgotten: number[]; solved: number[] } | null = null;
function solveCounts() {
  if (solveCache) return solveCache;
  const forgotten = Array(16).fill(0);
  const solved = Array(16).fill(0);
  for (const p of state.puzzles) {
    for (let layer = 0; layer < 16; layer++) if (puzzleSolvedAt(p, layer)) (p.set === "forgotten" ? forgotten : solved)[layer]++;
  }
  solveCache = { forgotten, solved };
  return solveCache;
}

function renderSolveRate() {
  const summary = $("solve-summary");
  const chart = $("solve-chart");
  if (!summary || !chart || !state.puzzles.length) return;
  const counts = solveCounts();
  const nFor = state.puzzles.filter((p) => p.set === "forgotten").length;
  const nSol = state.puzzles.filter((p) => p.set === "solved").length;
  summary.textContent = `Solve rate by layer — 100% means that layer's top move is the puzzle answer every time. Final output: forgotten ${counts.forgotten[15]}/${nFor}, solved ${counts.solved[15]}/${nSol}`;
  chart.replaceChildren();
  const note = el("p", "muted small solve-note", "Each bar is a share of that set. A full bar is 100%: the layer names the puzzle answer on every puzzle. Click a column to select that layer.");
  const cols = el("div", "solve-cols");
  const labels = el("div", "solve-labels");
  const labelsOf = state.lens[state.puzzles[0].id]?.readouts.map((r) => r.label) ?? [];
  const here = state.puzzle;
  for (let layer = 0; layer < 16; layer++) {
    const pair = el("button", "solve-pair" + (layer === state.selected ? " sel" : ""));
    const f = el("i", "forgotten");
    const s = el("i", "solved");
    f.style.height = counts.forgotten[layer] ? `${(100 * counts.forgotten[layer]) / nFor}%` : "0";
    s.style.height = counts.solved[layer] ? `${(100 * counts.solved[layer]) / nSol}%` : "0";
    const name = labelsOf[layer] ?? String(layer);
    const thisOne = here && puzzleSolvedAt(here, layer) ? ` This puzzle is solved here.` : here ? ` This puzzle is not solved here.` : "";
    pair.title = `${name}: forgotten ${counts.forgotten[layer]}/${nFor}, solved ${counts.solved[layer]}/${nSol}.${thisOne}`;
    pair.onclick = () => selectLayer(layer);
    pair.append(f, s);
    cols.append(pair);
    labels.append(el("span", "", name === "Input" ? "In" : name === "Full" ? "Out" : name.replace("L", "")));
  }
  const key = el("div", "solve-key");
  const kf = el("span", "", "Forgotten");
  kf.prepend(el("i", "forgotten"));
  const ks = el("span", "", "Solved");
  ks.prepend(el("i", "solved"));
  key.append(kf, ks);
  chart.append(note, cols, labels, key);
}

// Figure 8: how peaked a layer's policy is, and whether its ranking matches the final output.
// Both are averaged over the 122 stored puzzles. FFN norms need activations the lens file does not store.
function normEntropy(probs: number[]): number | null {
  const n = probs.length;
  if (n < 2) return null;
  let sum = 0;
  for (const p of probs) sum += p;
  if (sum <= 0) return null;
  let h = 0;
  for (const p of probs) {
    const q = p / sum;
    if (q > 0) h -= q * Math.log2(q);
  }
  return h / Math.log2(n);
}

function kendallTau(a: number[], b: number[]): number | null {
  const n = a.length;
  if (n < 3 || b.length !== n) return null;
  const pairs = (n * (n - 1)) / 2;
  let concordant = 0;
  let discordant = 0;
  let tieA = 0;
  let tieB = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const da = a[i] - a[j];
      const db = b[i] - b[j];
      if (da === 0) tieA++;
      if (db === 0) tieB++;
      if (da === 0 || db === 0) continue;
      if (da * db > 0) concordant++;
      else discordant++;
    }
  }
  const denom = Math.sqrt((pairs - tieA) * (pairs - tieB));
  return denom === 0 ? null : (concordant - discordant) / denom;
}

let policyCache: { entropy: (number | null)[]; tau: (number | null)[] } | null = null;
function policyMeans() {
  if (policyCache) return policyCache;
  const sumE = Array(16).fill(0);
  const sumT = Array(16).fill(0);
  const nE = Array(16).fill(0);
  const nT = Array(16).fill(0);
  for (const p of state.puzzles) {
    const a = state.lens[p.id];
    if (!a || a.readouts.length < 16) continue;
    const final = a.readouts[15].probs;
    for (let layer = 0; layer < 16; layer++) {
      const probs = a.readouts[layer].probs;
      const entropy = normEntropy(probs);
      if (entropy !== null) { sumE[layer] += entropy; nE[layer]++; }
      const tau = kendallTau(probs, final);
      if (tau !== null && Number.isFinite(tau)) { sumT[layer] += tau; nT[layer]++; }
    }
  }
  policyCache = {
    entropy: sumE.map((s, i) => (nE[i] ? s / nE[i] : null)),
    tau: sumT.map((s, i) => (nT[i] ? s / nT[i] : null)),
  };
  return policyCache;
}

const spreadPct = (v: number) => `${Math.round(v * 100)}%`;

function renderPolicy() {
  const summary = $("policy-summary");
  const chart = $("policy-chart");
  if (!summary || !chart || !state.puzzles.length) return;
  const means = policyMeans();
  const here = state.analysis && state.analysis.readouts.length >= 16 ? state.analysis : null;
  const eFinal = means.entropy[15];
  const eLayer5 = means.entropy[6];
  summary.textContent = eFinal !== null && eLayer5 !== null
    ? `How sharp the policy is — 100% would mean every legal move looks equally likely. Final output is ${spreadPct(eFinal)} of that, layer 5 is ${spreadPct(eLayer5)}`
    : "How sharp the policy is";
  chart.replaceChildren();
  const note = el("p", "muted small solve-note",
    here
      ? "Spread: 100% means the chances are flat across the legal moves, and 0% means the layer is sure of one move. Agreement: 100% means the same order of moves as the final output. The last agreement bar is always full, because that column is the final output compared with itself. Pale bars are the 122 puzzles; dark bars are this position."
      : "Spread: 100% means the chances are flat across the legal moves, and 0% means the layer is sure of one move. Agreement: 100% means the same order of moves as the final output. The last agreement bar is always full, because that column is the final output compared with itself.");
  const labelsOf = state.lens[state.puzzles[0].id]?.readouts.map((r) => r.label) ?? [];
  const finalProbs = here?.readouts[15].probs;
  const row = (kind: "entropy" | "tau", caption: string) => {
    const wrap = el("div", "policy-row");
    wrap.append(el("span", "policy-caption", caption));
    const cols = el("div", "solve-cols policy-cols");
    const labels = el("div", "solve-labels");
    for (let layer = 0; layer < 16; layer++) {
      const mean = kind === "entropy" ? means.entropy[layer] : means.tau[layer];
      const local = here && finalProbs
        ? (kind === "entropy" ? normEntropy(here.readouts[layer].probs) : kendallTau(here.readouts[layer].probs, finalProbs))
        : null;
      const pair = el("button", "solve-pair" + (layer === state.selected ? " sel" : ""));
      const avg = el("i", "avg");
      const cur = el("i", "here");
      avg.style.height = mean !== null && mean > 0 ? `${Math.min(100, mean * 100)}%` : "0";
      cur.style.height = local !== null && local > 0 ? `${Math.min(100, local * 100)}%` : "0";
      if (!here) avg.style.width = "100%";
      const name = labelsOf[layer] ?? String(layer);
      const localText = local === null ? "" : ` This position: ${spreadPct(local)}.`;
      const meanText = mean === null ? "not defined" : spreadPct(mean);
      const self = kind === "tau" && layer === 15 ? " This column is the final output compared with itself, so it is 100% by definition." : "";
      pair.title = `${name}, ${caption}: ${meanText} on the 122 puzzles.${localText}${self}`;
      pair.onclick = () => selectLayer(layer);
      pair.append(avg);
      if (here) pair.append(cur);
      cols.append(pair);
      labels.append(el("span", "", name === "Input" ? "In" : name === "Full" ? "Out" : name.replace("L", "")));
    }
    wrap.append(cols, labels);
    return wrap;
  };
  chart.append(
    note,
    row("entropy", "Spread"),
    row("tau", "Agrees with the final output"),
  );
}

function renderLadder(busy = false) {
  const ladder = $("ladder");
  ladder.replaceChildren();
  renderSummary();
  renderPlay();
  renderSolveRate();
  renderPolicy();
  const a = state.analysis;

  if (!a || a.moves.length === 0) {
    ladder.classList.add("quiet");
    let msg = "";
    if (busy) msg = "Analysing…";
    else if (state.model === "loading") msg = "The network is loading. This position will be analysed when it is ready.";
    else if (state.info?.outcome) msg = `The layer rows are blank because the game is over (${state.info.outcome}). There is no next move to score. Back one move to see what each layer wanted.`;
    else msg = "Load the network (below) to analyse this position. The positions in the list work without it.";
    const box = el("div", "empty");
    box.textContent = msg;
    ladder.append(box);
    drawArrows();
    return;
  }
  ladder.classList.remove("quiet");

  const ti = trackedIndex(a);
  const finalTop = topMoves(a, 15, 1)[0].i;
  const base = state.baseline;
  const bi = base ? base.moves.findIndex((m) => m.uci === a.moves[ti].uci) : -1;

  const head = el("div", "cols");
  const chance = el("span", "", "Chance of ");
  chance.append(el("b", "tracked", a.moves[ti].san));
  head.append(el("span", "", "Layer"), el("span", "", "Top choice"), chance);
  ladder.append(head);

  let shownBand = "";
  a.readouts.forEach((r, layer) => {
    const band = layerBand(layer);
    if (band !== shownBand) {
      shownBand = band;
      const head = el("div", `bandhead ${band}`, BAND_LABEL[band]);
      head.title = BAND_TITLE[band];
      ladder.append(head);
    }
    const row = el("div", `lrow ${band}` + (layer === state.selected ? " sel" : ""));
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", String(layer === state.selected));
    row.title = `Win ${pct(r.wdl[0])}, draw ${pct(r.wdl[1])}, loss ${pct(r.wdl[2])} for the side to move`;
    row.onclick = () => selectLayer(layer);

    const lbl = el("button", "lbl", r.label);
    lbl.title = `${BAND_LABEL[band]}. ${layer === 0 ? "Read from the input, before any layer" : layer === 15 ? "The network's actual output" : `After layer ${layer - 1}`}`;
    lbl.onclick = (e) => { e.stopPropagation(); selectLayer(layer); };
    lbl.onkeydown = (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        selectLayer(Math.max(0, Math.min(15, layer + (e.key === "ArrowDown" ? 1 : -1))), true);
      }
    };

    const top = topMoves(a, layer, 1)[0];
    const cell = el("div", "topc");
    const chip = el("button", "chip" + (top.i === ti ? " tracked" : top.i === finalTop ? " final" : ""));
    chip.append(el("span", "m", a.moves[top.i].san), el("span", "p", pct(top.p)));
    chip.title = `Click to follow ${a.moves[top.i].san}. Double-click to play it and see the next position.`;
    chip.onclick = (e) => { e.stopPropagation(); state.tracked = a.moves[top.i].uci; renderLadder(); };
    chip.ondblclick = (e) => { e.stopPropagation(); playUci(a.moves[top.i].uci); };
    cell.append(chip);

    const barCell = el("div", "barcell");
    const bar = el("div", "bar");
    const fill = el("span", "fill");
    fill.style.width = `${r.probs[ti] * 100}%`;
    bar.append(fill);
    if (base && bi >= 0) {
      const was = el("span", "was");
      was.style.left = `${base.readouts[layer].probs[bi] * 100}%`;
      bar.append(was);
    }
    barCell.append(bar, el("span", "p", pct(r.probs[ti])));

    row.append(lbl, cell, barCell);
    ladder.append(row);
  });

  drawArrows();
}

// Paper Section 3.1: input through layer 5, layers 6–10, then layer 10 to the output.
// The output is split off so the last decision is visible on its own.
type Band = "early" | "mid" | "late" | "final";
const BAND_LABEL: Record<Band, string> = {
  early: "Through layer 5",
  mid: "Layers 6–10",
  late: "Layers 11–13",
  final: "Final output",
};
const BAND_TITLE: Record<Band, string> = {
  early: "First phase in the paper: from the input through layer 5",
  mid: "Middle phase in the paper: layers 6 to 10",
  late: "The remaining layers after layer 10, before the final output",
  final: "The network's actual last layer",
};
function layerBand(layer: number): Band {
  if (layer <= 6) return "early"; // Input and L0–L5
  if (layer <= 11) return "mid"; // L6–L10
  if (layer <= 14) return "late"; // L11–L13
  return "final";
}

function selectLayer(layer: number, focus = false) {
  state.selected = layer;
  renderLadder();
  if (focus) ($("ladder").querySelectorAll<HTMLElement>(".lbl")[layer])?.focus();
}

function drawArrows() {
  const a = state.analysis;
  if (!a || !a.moves.length) return ground.setAutoShapes([]);
  const ti = trackedIndex(a);
  const finalTop = topMoves(a, 15, 1)[0].i;
  const shown = topMoves(a, state.selected, 3);
  if (!shown.some((m) => m.i === ti)) shown[2] = { i: ti, p: a.readouts[state.selected].probs[ti] };
  const shapes: DrawShape[] = shown
    .filter((m) => m.p >= 0.02 || m.i === ti)
    .map(({ i, p }) => ({
      orig: a.moves[i].uci.slice(0, 2) as Key,
      dest: a.moves[i].uci.slice(2, 4) as Key,
      brush: i === ti ? "tracked" : i === finalTop ? "final" : "other",
      modifiers: { lineWidth: Math.round(4 + 12 * p) },
    }));
  shapes.sort((x, y) => Number(x.brush === "tracked") - Number(y.brush === "tracked"));
  ground.setAutoShapes(shapes);
}

// ---------------------------------------------------------------- side panels
function renderHistory() {
  const ol = $("history");
  ol.replaceChildren();
  const from = Math.max(0, state.ply - 8);
  const to = Math.min(state.moves.length, Math.max(state.ply + 4, from + 12));
  for (let i = from; i < to; i++) {
    const future = i >= state.ply;
    const li = el("li", future ? "future" : i === state.ply - 1 ? "now" : "");
    const b = el("button", "", `${i % 2 === 0 ? `${Math.floor(i / 2) + 1}.` : ""}${state.sans[i] ?? state.moves[i]}`);
    b.title = future ? "Step forward to this move" : "Go back to this move";
    b.onclick = () => goPly(i + 1);
    li.append(b);
    ol.append(li);
  }
  ($("back") as HTMLButtonElement).disabled = state.ply === 0;
  ($("forward") as HTMLButtonElement).disabled = state.ply >= state.moves.length;
}

function atPuzzleStartOrAfter() {
  const p = state.puzzle;
  const played = applied();
  return !!p && p.history.every((m, i) => played[i] === m);
}

const THEME_NAME: [string, string][] = [
  ["mateIn4", "mate in 4"],
  ["mateIn3", "mate in 3"],
  ["mateIn2", "mate in 2"],
  ["backRankMate", "back-rank mate"],
  ["anastasiaMate", "Anastasia's mate"],
  ["hookMate", "hook mate"],
  ["sacrifice", "sacrifice"],
  ["attraction", "attraction"],
  ["fork", "fork"],
  ["pin", "pin"],
  ["skewer", "skewer"],
  ["discoveredAttack", "discovered attack"],
  ["deflection", "deflection"],
  ["promotion", "promotion"],
  ["kingsideAttack", "kingside attack"],
  ["queensideAttack", "queenside attack"],
  ["defensiveMove", "defense"],
  ["trappedPiece", "trapped piece"],
  ["crushing", "winning attack"],
  ["endgame", "endgame"],
  ["opening", "opening"],
];

function scenarioName(p: Puzzle): string {
  const fig = p.id === "ANklq" ? "Paper Figure 1" : p.id === "62FeU" ? "Paper Figure 2" : "";
  const themes = new Set(p.themes.split(" "));
  const kind = THEME_NAME.filter(([key]) => themes.has(key)).slice(0, 2).map(([, name]) => name).join(", ");
  if (fig && kind) return `${fig} · ${kind}`;
  return fig || kind || "Puzzle";
}

function puzzlesInSet(set: Puzzle["set"]) {
  return state.puzzles.filter((p) => p.set === set);
}

function showSet(set: "forgotten" | "solved" | null) {
  const sel = $("puzzle") as HTMLSelectElement;
  const key = set ?? "start";
  if (sel.dataset.set === key && sel.options.length) {
    if (!set) sel.options[0].textContent = state.startFen ? "Edited position" : "Starting position";
    return;
  }
  sel.dataset.set = key;
  sel.replaceChildren();
  if (!set) {
    sel.append(new Option(state.startFen ? "Edited position" : "Starting position", "start"));
    return;
  }
  puzzlesInSet(set).forEach((p, i) => sel.append(new Option(`${i + 1}. ${scenarioName(p)}`, p.id)));
}

function renderScenario() {
  const status = $("scenario-status");
  const sel = $("puzzle") as HTMLSelectElement;
  const prev = $("puzzle-prev") as HTMLButtonElement;
  const next = $("puzzle-next") as HTMLButtonElement;
  if (!sel || !status || !prev || !next) return;
  const p = state.puzzle;
  showSet(p?.set ?? null);
  sel.value = p ? p.id : "start";
  prev.disabled = !p || sel.selectedIndex <= 0;
  next.disabled = !p || sel.selectedIndex < 0 || sel.selectedIndex >= sel.options.length - 1;
  ($("set-forgotten") as HTMLButtonElement).setAttribute("aria-pressed", String(p?.set === "forgotten"));
  ($("set-solved") as HTMLButtonElement).setAttribute("aria-pressed", String(p?.set === "solved"));
  ($("set-start") as HTMLButtonElement).setAttribute("aria-pressed", String(!p));
  const name = el("b", "", p ? `Now running: ${scenarioName(p)}` : "Now running: starting position");
  if (!p) {
    if (state.startFen) {
      status.replaceChildren(el("b", "", "Now running: a position you edited"), " — not one of the paper puzzles. The bars are for the side to move.");
    } else {
      status.replaceChildren(name, " — the empty board, not a puzzle. Choose Forgotten or Solved.");
    }
    return;
  }
  const inSet = puzzlesInSet(p.set);
  const n = inSet.findIndex((x) => x.id === p.id) + 1;
  const setName = p.set === "forgotten" ? "Forgotten" : "Solved";
  const sol = state.info && atPuzzleStart() ? state.info.moves.find((m) => m.uci === p.solution[0])?.san : null;
  const move = sol ? ` The move to find is ${sol}.` : "";
  const finding = p.set === "forgotten"
    ? " A middle layer finds that move, and the final output drops it."
    : " The final output keeps that move.";
  const past = state.ply > p.history.length && atPuzzleStartOrAfter();
  const left = !atPuzzleStartOrAfter()
    ? " You have left this puzzle's moves."
    : past ? " Playing on from the puzzle. The bars are the side now to move." : "";
  const changed = state.changes.length ? ` Network change on: ${state.changes.map((c) => c.label).join("; ")}.` : "";
  status.replaceChildren(name, ` — ${setName}, puzzle ${n} of ${inSet.length}.${move}${finding}${left}${changed}`);
}

function stepPuzzle(delta: number) {
  const sel = $("puzzle") as HTMLSelectElement;
  const i = sel.selectedIndex + delta;
  if (i < 0 || i >= sel.options.length) return;
  sel.selectedIndex = i;
  choosePosition(sel.value);
}

function renderPuzzleNote() {
  renderScenario();
  const note = $("puzzle-note");
  const p = state.puzzle;
  if (!p) { note.textContent = ""; return; }
  if (!atPuzzleStartOrAfter()) { note.textContent = "You have left the puzzle line."; return; }
  const sol = state.info && atPuzzleStart() ? state.info.moves.find((m) => m.uci === p.solution[0])?.san : null;
  note.replaceChildren(
    sol ? "Puzzle solution: " : "",
    ...(sol ? [el("b", "", sol), ". "] : []),
    p.set === "forgotten"
      ? "In this puzzle a middle layer finds the solution and the final output loses it."
      : "In this puzzle the final output finds the solution.",
  );
}

// The paper's attention-entry ablation needs the 1st and 3rd solution moves' target squares.
function renderPreset() {
  const box = $("preset");
  box.replaceChildren();
  const p = state.puzzle;
  if (!p || !atPuzzleStart() || p.solution.length < 3) return;
  const q = p.solution[0].slice(2, 4), k = p.solution[2].slice(2, 4);
  if (state.changes.some((c) => c.label.startsWith("Paper experiment:"))) return;
  const b = el("button", "", "");
  b.append(el("b", "", "Try the paper's experiment"), el("span", "muted small", `Stop layer 12, head 12 from looking from ${q} to ${k}`));
  b.onclick = () => addChange({
    spec: { site: { kind: "attn_pattern", layer: 12 }, select: { heads: [12], query: [q], keys: [k] }, op: { op: "zero" } },
    label: `Paper experiment: layer 12, head 12, ${q} no longer looks at ${k}`,
  });
  box.append(b);
}

function renderChanges() {
  const ul = $("active");
  ul.replaceChildren();
  state.changes.forEach((c, i) => {
    const li = el("li", "", c.label);
    const rm = el("button", "", "Remove");
    rm.setAttribute("aria-label", `Remove: ${c.label}`);
    rm.onclick = () => { state.changes.splice(i, 1); renderChanges(); refresh(); };
    li.append(rm);
    ul.append(li);
  });
}

function addChange(c: Change) {
  if (state.model !== "ready") {
    setModelStatus("Load the network first (button above).", true);
    return;
  }
  state.changes.push(c);
  renderChanges();
  refresh();
}

// Builder fields per kind of change.
const field = (name: string, label: string, value: string, wide = false) => {
  const l = el("label", "", label);
  const i = el("input", wide ? "wide" : "") as HTMLInputElement;
  i.name = name; i.value = value; i.spellcheck = false;
  l.append(i);
  return l;
};
function renderFields() {
  const kind = ($("kind") as HTMLSelectElement).value;
  const f = $("fields");
  f.replaceChildren();
  if (kind === "entry") f.append(field("layer", "Layer (0–14)", "12"), field("head", "Head (0–23)", "12"), field("query", "From square", "f1"), field("key", "Attends to", "d1"));
  if (kind === "heads") f.append(field("layer", "Layer (0–14)", "14"), field("heads", "Heads, e.g. 3, 7", "0", true));
  if (kind === "sublayer") {
    const l = el("label", "", "Sublayer");
    const s = el("select") as HTMLSelectElement;
    s.name = "which";
    s.append(new Option("Feed-forward (FFN)", "ffn_out"), new Option("Attention", "attn_out"));
    l.append(s);
    f.append(field("layer", "Layer (0–14)", "14"), l);
  }
  if (kind === "scale") f.append(field("layer", "After layer (0–14)", "13"), field("squares", "Squares, e.g. e4 d5", "f1", true), field("factor", "Factor", "0"));
}

function parseBuilder(): Change {
  const form = $("builder") as HTMLFormElement;
  const v = (n: string) => ((form.elements.namedItem(n) as HTMLInputElement | null)?.value ?? "").trim();
  const int = (n: string, max: number) => {
    const x = Number(v(n));
    if (!Number.isInteger(x) || x < 0 || x > max) throw new Error(`${n} must be a whole number from 0 to ${max}.`);
    return x;
  };
  const sq = (s: string) => {
    if (!/^[a-h][1-8]$/.test(s)) throw new Error(`"${s}" is not a square. Use names like e4.`);
    return s;
  };
  const kind = ($("kind") as HTMLSelectElement).value;
  if (kind === "entry") {
    const layer = int("layer", 14), head = int("head", 23), q = sq(v("query")), k = sq(v("key"));
    return { spec: { site: { kind: "attn_pattern", layer }, select: { heads: [head], query: [q], keys: [k] }, op: { op: "zero" } },
      label: `L${layer} head ${head}: ${q} attends to ${k} removed` };
  }
  if (kind === "heads") {
    const layer = int("layer", 14);
    const heads = v("heads").split(/[\s,]+/).filter(Boolean).map(Number);
    if (!heads.length || heads.some((h) => !Number.isInteger(h) || h < 0 || h > 23)) throw new Error("Heads must be numbers from 0 to 23.");
    return { spec: { site: { kind: "attn_z", layer }, select: { heads }, op: { op: "zero" } },
      label: `L${layer} head${heads.length > 1 ? "s" : ""} ${heads.join(", ")} off` };
  }
  if (kind === "sublayer") {
    const layer = int("layer", 14), which = v("which") as "ffn_out" | "attn_out";
    return { spec: { site: { kind: which, layer }, op: { op: "zero" } },
      label: `L${layer} ${which === "ffn_out" ? "feed-forward" : "attention"} off` };
  }
  const layer = int("layer", 14);
  const squares = v("squares").split(/[\s,]+/).filter(Boolean).map(sq);
  const factor = Number(v("factor"));
  if (!squares.length) throw new Error("List at least one square.");
  if (!Number.isFinite(factor)) throw new Error("Factor must be a number.");
  return { spec: { site: { kind: "resid_post", layer }, select: { squares }, op: { op: "scale", factor } },
    label: `After L${layer}: ${squares.join(" ")} scaled by ${factor}` };
}

// ---------------------------------------------------------------- model loading
function setModelStatus(text: string, isError = false) {
  const s = $("model-status");
  s.textContent = text;
  s.style.color = isError ? "var(--final)" : "";
}
function showProgress(loaded: number, total: number, cached: boolean, parsing?: boolean) {
  const box = $("model");
  let bar = box.querySelector(".bar span") as HTMLElement | null;
  if (!bar) {
    const b = el("div", "bar");
    bar = el("span");
    b.append(bar);
    box.insertBefore(b, $("model-status"));
  }
  bar.style.width = `${total ? (100 * loaded) / total : 0}%`;
  setModelStatus(parsing ? "Preparing the network…" : cached ? "Loading from this browser's cache…" : `Downloading ${Math.round(loaded / 1e6)} of ${Math.round(total / 1e6)} MB`);
}
function onModelReady(ms: number) {
  state.model = "ready";
  $("model").querySelector(".bar")?.remove();
  $("load").remove();
  setModelStatus(`Model ready (loaded in ${(ms / 1000).toFixed(1)} s). Every position can now be analysed.`);
  refresh();
}

// ---------------------------------------------------------------- wiring
function choosePosition(value: string) {
  state.changes = [];
  renderChanges();
  state.tracked = null;
  state.selected = 15;
  const p = state.puzzles.find((x) => x.id === value) ?? null;
  state.puzzle = p;
  state.startFen = p ? p.start_fen : null;
  state.moves = p ? [...p.history] : [];
  state.sans = [];
  state.ply = state.moves.length;
  orientToTurn = true;
  refresh();
}

function editFen(fen: string, square: string, piece: string) {
  const parts = fen.trim().split(/\s+/);
  if (!parts[0] || !/^[a-h][1-8]$/.test(square)) throw new Error("Pick a square on the current board.");
  const rows = parts[0].split("/").map((rank) => {
    const squares: string[] = [];
    for (const ch of rank) {
      if (ch >= "1" && ch <= "8") for (let i = 0; i < Number(ch); i++) squares.push("");
      else squares.push(ch);
    }
    if (squares.length !== 8) throw new Error("That FEN could not be read.");
    return squares;
  });
  if (rows.length !== 8) throw new Error("That FEN could not be read.");
  const file = square.charCodeAt(0) - "a".charCodeAt(0);
  const rank = 8 - Number(square[1]);
  rows[rank][file] = piece;
  const placement = rows.map((row) => {
    let out = "";
    let empty = 0;
    for (const sq of row) {
      if (!sq) empty++;
      else {
        if (empty) { out += String(empty); empty = 0; }
        out += sq;
      }
    }
    if (empty) out += String(empty);
    return out || "8";
  }).join("/");
  const turn = parts[1] || "w";
  const castle = parts[2] || "-";
  const half = parts[4] || "0";
  const full = parts[5] || "1";
  // En passant is cleared: the edited square may be the pawn that could be captured.
  return `${placement} ${turn} ${castle} - ${half} ${full}`;
}

async function main() {
  const [puzzles, lens] = await Promise.all([
    fetch("/data/puzzles.json").then((r) => r.json() as Promise<Puzzle[]>),
    fetch("/data/lens.json").then((r) => r.json() as Promise<Record<string, Analysis>>),
  ]);
  state.puzzles = puzzles;
  state.lens = lens;

  const sel = $("puzzle") as HTMLSelectElement;
  sel.onchange = () => choosePosition(sel.value);
  $("puzzle-prev").onclick = () => stepPuzzle(-1);
  $("puzzle-next").onclick = () => stepPuzzle(1);
  $("set-forgotten").onclick = () => {
    if (state.puzzle?.set === "forgotten") return;
    const first = puzzlesInSet("forgotten")[0];
    if (first) choosePosition(first.id);
  };
  $("set-solved").onclick = () => {
    if (state.puzzle?.set === "solved") return;
    const first = puzzlesInSet("solved")[0];
    if (first) choosePosition(first.id);
  };
  $("set-start").onclick = () => { if (state.puzzle) choosePosition("start"); };
  window.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const t = e.target as HTMLElement | null;
    const tag = t?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || t?.isContentEditable) return;
    e.preventDefault();
    stepPuzzle(e.key === "ArrowLeft" ? -1 : 1);
  });

  $("load").onclick = () => {
    state.model = "loading";
    ($("load") as HTMLButtonElement).disabled = true;
    setModelStatus("Starting download…");
    send({ type: "load" });
    renderLadder();
  };
  $("back").onclick = () => goPly(state.ply - 1);
  $("forward").onclick = () => goPly(state.ply + 1);
  $("flip").onclick = () => { state.orientation = state.orientation === "white" ? "black" : "white"; ground.set({ orientation: state.orientation }); };
  ($("use-history") as HTMLInputElement).onchange = (e) => { state.useHistory = (e.target as HTMLInputElement).checked; refresh(); };
  const useCustomFen = (fen: string) => {
    state.puzzle = null;
    sel.value = "start";
    state.startFen = fen.trim() || null;
    state.moves = [];
    state.sans = [];
    state.ply = 0;
    state.tracked = null;
    refresh().catch((err) => { $("analysis-status").textContent = `That FEN was not accepted: ${err.message}`; });
  };
  $("fen-form").onsubmit = (e) => {
    e.preventDefault();
    useCustomFen(($("fen") as HTMLInputElement).value);
  };
  const squareSel = $("piece-square") as HTMLSelectElement;
  for (const rank of "12345678") {
    for (const file of "abcdefgh") squareSel.add(new Option(file + rank, file + rank));
  }
  $("piece-form").onsubmit = (e) => {
    e.preventDefault();
    const fen = ($("fen") as HTMLInputElement).value.trim() || state.info?.fen || "";
    const square = squareSel.value;
    const piece = ($("piece-kind") as HTMLSelectElement).value;
    try {
      const next = editFen(fen, square, piece);
      ($("fen") as HTMLInputElement).value = next;
      useCustomFen(next);
    } catch (err) {
      $("analysis-status").textContent = (err as Error).message;
    }
  };
  ($("kind") as HTMLSelectElement).onchange = renderFields;
  $("builder").onsubmit = (e) => {
    e.preventDefault();
    try { addChange(parseBuilder()); } catch (err) { $("analysis-status").textContent = (err as Error).message; }
  };
  renderFields();
  window.addEventListener("resize", () => renderLadder());
  choosePosition("ANklq");
}

main();
