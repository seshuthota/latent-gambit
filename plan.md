# Latent Gambit — Plan (v0.1)

An open, browser-first laboratory for the paper **"The Algorithm Is Not the Behavior: Learned
Priors Override Look-Ahead in a Chess-Playing Neural Network"** (Sandmann, Lapuschkin, Samek —
arXiv 2508.21380, NeurIPS 2026). Code: `leela-logit-lens/` (GPL-3.0).

## Goals

1. **Replicate the paper in the browser, with no setup.** Every experiment in the paper can be
   viewed (precomputed) or re-run live, with defaults that match the paper.
2. **Go beyond the paper.** Users can modify the network (forward interventions *and* gradient-based
   tools) on any position, not only the paper's recipes.
3. **Open to extension.** The paper's experiments are *recipes* built from general primitives.
   Anyone can fork a recipe in the UI, or clone the repo and add hook sites, operations, metrics,
   models or recipes.

Non-goals (for now): a competitive engine, MCTS as a core feature, training networks.

## Paper facts this plan relies on (verified in code unless noted)

- Model: Lc0 `T82-768x15x24h` — 15 post-LN encoder layers, d=768, 24 heads (d_head=32),
  DeepNorm alpha-scaling, Smolgen, 64 square tokens, 112 input planes incl. 7 history positions.
  Heads: policy (1858 logits, legal-masked), WDL, moves-left. File: `lc0-original.onnx` (~379 MB f32).
- **Post-LN logit lens** (`core/leela_logit_lens.py`): for readout at `layer_idx ∈ {0..15}`,
  every layer `j ≥ layer_idx` has its attention and FFN output (incl. biases) zeroed, keeps the
  alpha scaling and LN gains, and has LN biases removed. Each remaining layer therefore reduces to
  `x → γ₂·norm(γ₁·norm(x))`, so a full 16-layer lens ≈ one forward pass + 16 cheap head passes.
- Labels: `layer_idx 0` = "Input", `layer_idx i+1` = paper's "L*i*", `layer_idx 15` = "Full".
- Forgotten puzzle: correct move is top-1 at some intermediate readout but not at Full.
- Datasets (all present locally): 10k Lichess puzzles, 8,648 forgotten / 23,601 solved look-ahead
  positions, ECO openings, puzzle game histories, CCRL positions.

## Feature tiers

The split is by **what the user has to do**, not by hardware. WebGPU needs no permission.

| Tier | User action | Contents |
|---|---|---|
| **1 · Explore** | none (page load) | Every paper figure/table as interactive views over **precomputed** results. Browse forgotten puzzles with layer-by-layer move probabilities. Works on phones. |
| **2 · Live lab** (default) | one click: "Load model (~250 MB)" | All paper experiments live (sample scale) + forward interventions + backward pass. Runs on WebGPU, CPU/WASM fallback. |
| **3 · Enthusiast** | permission / install / opt-in | Local files (own networks, PGNs, datasets), persistent storage, scripting console & raw spec editor, full-dataset sweeps, native CLI (CUDA/Vulkan/Metal) for paper-scale runs, cloning and extending the engine. |

### Tier 2 contents

**Paper recipes** (presets, no configuration):
logit lens · solve rate by layer & rating · entropy / Kendall τ / JS by layer · forgotten-puzzle
finder · activation patching (add/remove a piece) · L12H12 attention-entry ablation · head
ablation · look-ahead probes · layer-13 gradient steering (α sweep + random baseline) · play
against layer N.

**Forward interventions beyond the paper:**
skip the final FFN (direct test of the paper's localisation) · zero / mean-ablate / scale any
sublayer, head, attention entry, FFN neuron · patch from an arbitrary other position ·
contrastive steering vectors from two user-chosen position sets · edit/remove game history ·
value-head lens across layers · simple weight edits (scale a head's output weights, remove a
neuron) · play against any bot = readout + interventions.

**Backward pass** (gradients w.r.t. activations only — no weight grads, no optimizer, memory ≈
forward): gradient steering for any concept and layer · per-square attribution maps ·
attribution patching (gradient approximation of all patches in one pass).

## Architecture

```
latent-gambit/
├─ plan.md
├─ reference/        Python: golden fixtures + full-scale precompute (uses leela-logit-lens)
├─ engine/           Rust core (crate `gambit-engine`)
│   ├─ model         T82 forward pass with named hook sites
│   ├─ hooks         operations: read, zero, mean-ablate, add, scale, replace, clamp (+ masks)
│   ├─ lens          post-LN logit lens (policy + value)
│   ├─ grad          hand-written backward for the fixed op set
│   ├─ chess         board → 112-plane encoding, move ↔ 1858-index map, legal masking
│   └─ backends      cpu (reference, tests) · wgpu (WebGPU in browser, Vulkan/Metal/DX12 native)
├─ engine-wasm/      wasm-bindgen wrapper → runs in a Web Worker
├─ cli/              native CLI: same engine, paper-scale sweeps
├─ web/              TypeScript UI (board, layer view, heatmaps, attention, recipes, results)
├─ recipes/          JSON experiment specs for every paper experiment
└─ fixtures/         golden tensors from Python for parity tests
```

### Core concepts

- **Hook sites** (per layer `L{i}`): `embed`, `L{i}.attn.pattern` (24×64×64),
  `L{i}.attn.head_out`, `L{i}.resid_mid`, `L{i}.ffn.hidden` (1024), `L{i}.ffn.out`,
  `L{i}.resid_post`; outputs `policy`, `wdl`, `mlh`.
- **Operations** at any site, with masks over squares / heads / neurons:
  `read · zero · mean_ablate · add(vec, α) · scale(k) · replace(from run) · clamp`.
- **Readouts**: logit lens at any layer, for policy and value.
- **Sets**: paper datasets, Lichess puzzle DB, uploaded PGNs, board positions.
- **Metrics**: solved, rank/prob of a move, entropy, Kendall τ, JS, Δlog-odds, filters.
- **Derived objects**: steering vectors (contrastive or gradient), probes (linear, bilinear).
- **Experiment spec** (JSON) = sets + interventions + readouts + metrics. Shareable by URL,
  forkable, runs the same in browser and CLI.

### Engineering rules

- Precompute and data conversion happen in Python **once**; the browser never loads pickles.
- Every engine operation is tested against Python fixtures (target: max abs error ≤ 1e-4 on
  logits; same argmax on all fixture positions).
- Tensors stay on the GPU inside the worker; only summaries go to the UI.
- Weights shipped as f16 (~190 MB) with f32 compute; must pass parity tests (else ship f32).

## Milestones

| # | Deliverable | Done when |
|---|---|---|
| **M0** | Python reference + fixtures | Figure 1/2 positions reproduced; fixtures exported (inputs, per-layer residuals, lens policies, WDL, an intervention or two); weights exported to a flat format. |
| **M1a** | Rust CPU forward pass + hooks + lens | Matches fixtures; `cargo test` green. |
| **M1b** | WebGPU backend + WASM worker | Same fixtures pass in the browser; timing measured. |
| **M1c** | Backward pass | Activation gradients match PyTorch on fixtures. |
| **M2** | Explore UI + forgotten puzzle viewer | Tier 1 live with precomputed paper results. |
| **M3** | Experiment engine + paper recipes | All forward recipes runnable in the browser. |
| **M4** | Vectors, probes, steering, Stockfish 8 (WASM) concepts | Steering recipe reproduces the paper on a sample. |
| **M5** | Enthusiast tier | Console, spec editor, local files, second model, CLI sweeps. |
| Later | MCTS under interventions, SAEs, community gallery | — |

Decision point after M1a: if writing the GPU kernels or backward pass looks too slow, switch the
compute layer to Burn without changing the engine API.

## Status (2026-11-27)

- **M0 done.** `reference/m0_reference.py` exports weights to `artifacts/t82/` and writes fixtures.
  Both paper examples reproduce exactly (62FeU: Ng3+ 26.7% at L6, Rh6 51.7% at L12, 87.5% Full;
  ANklq: Qxf1+ 88.3% at L12, 5.8% Full).
- **M1a done.** `engine/` (Rust): forward pass, 8 hook sites, interventions, logit lens, board
  encoding + policy indices (shakmaty), JSON experiment spec (`spec.rs`) and `analyze()`.
  7 parity tests vs PyTorch: policy logits within 1.5e-5, lens within 3.2e-5, encoding identical on
  1,545 positions (castling, en passant, promotions, repetitions), and the paper's L12H12 ablation
  (ANklq Qxf1+ 5.8% → 1.0%) reproduced through the spec.
- **M1b, CPU path done.** `engine-wasm/` + `web/` (Vite, TypeScript, chessground): the engine runs in
  a Web Worker; layer ladder, board arrows, puzzle picker (61 forgotten + 61 solved with game
  history), interventions (attention entry, heads, sublayers, residual scaling), Tier 1 precomputed
  readouts (`web/public/data/lens.json`). Measured in headless Chrome: model load ~2 s from localhost
  (cached after first load), ~0.57 s per analysis (forward + 16 readouts) on one CPU thread.
- **Next:** WebGPU backend (M1b), backward pass (M1c), f16 weights (~190 MB), then M2/M3 recipes.

## Open questions

- Hosting for the ~250 MB weights (static CDN / object storage) and licensing (GPL-3.0 weights and code → app is GPL-3.0).
- Stockfish 8 eval-term extraction in WASM (needed for concept preference).
- Exact concept-gradient definition for steering — confirm against `tools/concept_steering.py`.
