# Handover: Direction 1, Experiments 14–18 (multi-hour autonomous run)

You are taking over an ongoing mechanistic-interpretability project on the chess network Leela T82
(Direction 1: localize the late-layer "override" that demotes correct tactical moves in forgotten
puzzles). 13 experiments are done. This handover asks for five more, in priority order. Expected
total runtime is **3–5 hours** of wall clock, much of it GPU or Stockfish jobs running in the background.

Work autonomously. At the end, write a summary that the user will pass back to the researcher who
wrote this. Be careful, measured, and honest: a clear negative result, or "this earlier claim does not
survive", is worth more than an overstated positive one.

---------------------------------------------------------------------------------------------------

## 0. Ground rules (must follow)

- **Local only.** Do not publish, upload, share, commit, push, or create any web page or artifact. No
  external services.
- **The GPU may be shared.** Before starting, check what else is using it with `nvidia-smi` and
  `torch.cuda.mem_get_info()`. On 2026-12-07 it was free (~7.1 of 7.5 GiB available), but the
  unrelated training job seen in Exp 8 may come back. Do not try to fix the driver, reboot, or reload
  kernel modules if anything goes wrong. **Never kill, pause or touch any process you did not start.** Use
  batch 32–128, catch CUDA OOM and retry with half the batch. If the GPU is unusable, fall back to CPU
  on a subset and say so explicitly in the report.
- **Never use `pkill -f` / `killall`.** To stop your own job, kill its exact PID.
- **Don't modify existing files**, except for appending to `research/d1/RESULTS.md`. Don't edit
  `report/`, figures, `research/viz/`, `cache/`, `common.py`, earlier `run_exp*.py`, or earlier
  `results/` files. New code goes in new files (`run_exp14*.py` … `run_exp18*.py`). If you need a
  shared helper, put it in a new `run_exp14_common.py` and import it from there.
- Run every long job with `nohup … &`, stdout/stderr to `research/d1/results/logs/exp<N>_<part>.{log,err}`.
  Write each part's CSV as soon as it finishes, so partial progress survives a crash. Print elapsed
  time at the end of every script (`done in X min`), like earlier scripts do.
- **Eval halves only** for every reported number, unless a step explicitly says to use the selection
  half (e.g. for means or rankings). Never select anything on an eval half.
- Seeds: fix every random draw (`np.random.default_rng(seed)`), and log the seed.
- If a sanity check fails, **stop that experiment**, write down exactly what differs, and move on to the
  next experiment that doesn't depend on it.

## 1. Environment

- Project root: `/home/curious/Documents/hermes-projects/latent-gambit`
- Python: `leela-logit-lens/.venv/bin/python` (torch 2.15 cu132, RTX 5060 8 GB; the model uses
  ~0.44 GB). Run scripts from `research/d1/` so `from common import ...` works.
- Model: `common.load_model()` → `Lc0sight` on `leela-logit-lens/lc0-original.onnx`.
- CPU: 16 cores, 23 GB RAM. Stockfish: use `sf.py` (`score_jobs(jobs, depth=16, workers=7, threads=2)`).
  **Always send `chess.Board(b.fen())` to Stockfish**, never a `LeelaBoard.copy()` board (its move
  stack gets replayed on top of the FEN).

## 2. Read first (in this order)

1. `research/d1/RESULTS.md`: the full log. Read Exps 7–13 carefully; they define every quantity used
   below.
2. `research/d1/HANDOVER_exp8.md`, sections "Key facts and conventions" and "Method lessons". They
   are all still valid; this document does not repeat them all.
3. Code to reuse (import from these; do not copy-paste-modify their files):
   - `common.py`: `load_model`, `inner`, `site`, `load_group`, `interventions`, paths.
   - `run_exp2.py`: `SQR` (FFN14 neuron site), `subset`, `halves`, `NeuronOff`.
   - `run_exp7.py`: `prepare(gname, split, src)` (PV ≥ 3, distinct t1/t3 filter; sets `g["t1"]`,
     `g["t3"]`), `Run`, `head_attribution`.
   - `run_exp9.py`: `add_tfrom`, `masks`, `collect_ffn_outputs`, `Ablate` (token-restricted
     zero/mean/resample replacement).
   - `run_exp10.py`: `square_means`, `gap_of`, `attribute`, `replace_run`.
   - `run_exp12.py`: `DRIVERS`, `square_features`, `move_features`, `puzzle_boards`.
   - `run_exp13.py`: `sel_eval`, `t1_mean`, `brake_run` (modes `off_t1`, `off_all`, `swap`), `brake_grad`.
   - `run_exp3.py` / `run_exp4.py`: full-PV solve rate on the 10k puzzle set (`solve_rates`,
     `decide`, `puzzle_boards`) and the CCRL move-quality cost (`ccrl_boards`, `part_b`).

## 3. Key facts (short version)

- Naming: code block `encoder{j}`, j = 0..14. Paper "L{j}" = residual after encoder j. State both
  when reporting a layer.
- Post-LN blocks. Inside encoder14: `encoder14/alpha*input` (residual term) + attention
  (`encoder14/mha/out/dense`, also hooked as `attention_output[14]`) → `encoder14/mha/out/skip`
  (their sum) → `encoder14/ln1` → FFN (`encoder14/ffn/dense1/...`). So **FFN14's input at a square is
  `ln1(alpha·x13 + attn14)` at that square**, where x13 = encoder13 output (= `encoder13/ln2` output).
  encoder14 also has a **smolgen** module that adds a position-dependent bias to the attention logits.
  The final skip of encoder14 is dead; the policy is FFN14's output.
- Groups: `load_group("A"|"B"|"C"|"D")`. A = forgotten (T top-1 at L13, lost by the final layer);
  B = forgotten earlier (never used for any selection); C = solved; D = CCRL game positions.
  `D_means.pt` = per-square sublayer means over CCRL.
- Split: `torch.load(results/exp2_attr.pt, weights_only=False)["split"][group]` → (selection, eval).
- **Brake** = top-30 FFN14 neurons, `exp2_attr.pt["rank_A"][:30]`.
- **FFN13 brake drivers** = `run_exp12.DRIVERS` (top-10, Exp 10 OOS); the top-30 driver and
  supporter sets come from `results/exp10_oos.csv` / `exp10_ffn13_neurons.csv` exactly as
  `run_exp13.py` builds them. Reuse its code path.
- Brake effect = gap(brake off on all 64 squares) − gap, measured under whatever intervention is
  applied. gap = logit(T) − logit(Q). Flip = sign of the gap changes.

### Reference numbers (A eval n = 1,680, C eval n = 1,457 after `prepare`)

| quantity | A | C |
|---|---|---|
| mean gap | −0.743 | +2.566 |
| brake activation at t1 (sum of 30) | 1517.224 | 931.000 |
| brake effect, off on all squares | +1.201 | +0.541 |
| brake effect, off at t1 only | +1.094 | +0.334 |
| brake at t1 := other group's mean, dgap | +0.745 (55.3% flip) | −0.512 (1.9% flip) |
| FFN13 top-10 drivers mean-replaced at t1 (D_means), dgap / flips | +0.292 / 26.5% | +0.096 / 0.1% |

---------------------------------------------------------------------------------------------------

## Experiment 14: sanity gate and baseline robustness (≈30–40 min)

**Why.** Exp 9 showed that the choice of ablation baseline can reverse a conclusion (zero → mean
flipped FFN11/12). Exps 9–13 still use one baseline: per-square means over **CCRL game positions**
(D_means). That's off-distribution for puzzles. There was also one resample seed. Before building
further on Exps 9–13, check that their headline numbers survive a puzzle-based baseline and several
seeds.

**14a. Sanity (must pass before anything else).** Script `run_exp14_sanity.py`. Reproduce every row
of the reference table above to 3 decimals (the activation sums to 0.1). If any row is off, stop and
investigate (wrong split, wrong filter, wrong device dtype) before continuing. Log both expected and
obtained values.

**14b. Puzzle baseline.** Script `run_exp14.py`.
- Build `PZ_means`: per-square means of every sublayer output (use `common.collect_means`) over a
  **puzzle pool that contains no eval puzzle**: all of B plus the *selection* halves of A and C,
  each group weighted equally (subsample to equal sizes, seed 0). Save it to
  `results/exp14_pz_means.pt` (new file; don't write into `cache/`).
- Also build a resample pool from the same puzzles (store the FFN13 output on all 64 squares for
  ~2,000 pool positions, fp16 is fine).
- Re-run these with three baselines: **D_means mean**, **PZ mean**, **PZ resample with 5 seeds
  (0–4)**:
  1. Exp 9, FFN13 at t1 only: dgap and the change in the brake effect (A and C).
  2. Exp 9, FFN11 and FFN12 on all squares: dgap and change in the brake effect (A). The claim to
     test is that they do **not** specifically feed the brake (|d brake| ≤ 0.17).
  3. Exp 10, mean-replace at t1 the top-10 drivers, top-30 drivers, top-30 supporters, and 3 random
     30-sets: dgap, brake route, direct route, flips (A and C).
- For the resample rows, report the mean and the min–max over the 5 seeds.
- For every headline number, also give a **95% bootstrap CI over puzzles** (1,000 resamples). Write
  a small helper `boot_ci(x, n=1000, seed=0)` for this.

**Outputs.** `results/exp14_sanity.csv`, `exp14_baselines.csv` (columns: experiment, group,
condition, baseline, seed, n, dgap, d_brake, direct, flips, ci_lo, ci_hi).

**Decision rule (state it in the report).** A claim from Exps 9–10 "survives" if, under the PZ
baseline, the sign is the same and the magnitude is within a factor of 2 of the D_means value, with
the CI excluding 0. List each claim as survives / weakened / reversed:
- (i) FFN13@t1 drives ~36–40% of the brake.
- (ii) FFN11/12 do not specifically feed the brake.
- (iii) The top-10 drivers flip ~26% of A and ~0% of C.
- (iv) Supporters and drivers are separate populations. Recompute corr(support, brake route) across
  all 1,024 FFN13 neurons with `run_exp10.attribute` under the PZ baseline; Exp 10 found +0.03.

If (i) or (iii) reverses, say so prominently. Then run Exp 15 anyway; it doesn't depend on a baseline.

---------------------------------------------------------------------------------------------------

## Experiment 15: where does A's extra brake come from? (main question, ≈60–90 min)

**Why.** Exp 13's open question. The brake fires 1.6× harder at t1 in A than in C (1517 vs 931), and
its effect is 1.20 vs 0.54. Swapping all of FFN13 at t1 explains only +0.26 of that ~0.66
difference. The rest must enter at encoder14 (attention/smolgen), from other squares, or through the
residual stream at t1 from earlier layers. Find out which.

**Primary metric.** The **true brake effect** (gap with brake off on all squares − gap), under each
intervention, as in Exp 13. Report Δ(brake effect) and dgap, and the **fraction of the A−C
brake-effect difference closed**:

    closed = (brake_effect_A_clean − brake_effect_A_patched) / (1.201 − 0.541)

and the mirror quantity for C→A. Also log the brake activation at t1, but **do not use summed
activation as the outcome**. Exp 7 showed that it misleads.

**15a. First-order decomposition of the brake pre-activations at t1** (cheap, run first;
`run_exp15a.py`).
- For each brake neuron n, its pre-activation at t1 is `z_n = W1[n] · ln1(s) + b1[n]`, where
  `s = alpha·x13 + Σ_h head_h + b_out` at t1. Here head_h is head h's output pushed through its slice
  of `encoder14/mha/out/dense/w` (get per-head z from `encoder14/mha/QKV/matmul`, shape (B,24,64,32),
  and multiply by the right 32-row block of the out-dense weight; **verify that the 24 head
  contributions + bias sum to `attention_output[14]` to 1e-4 before using them**).
- Linearize `ln1` at the clean `s` (exact Jacobian-vector product, double precision, as in Exp 8b),
  and split Δz between the residual term `alpha·x13` and each of the 24 heads + bias.
- Weight each neuron by its effect weight w_n (mean −∂gap/∂a_n at t1 on the A selection half; Exp 8a
  method) and by the local d a/d z = 2·relu(z). This gives a per-component contribution to the
  effect-weighted brake readout M.
- Report, for A eval and C eval: mean contribution of each component, the A − C difference per
  component, and the top-10 components by |A − C|. Also report how well the summed decomposition
  matches the real A − C difference in M (it is first-order; give the residual).
- Add the attention picture for the top-5 encoder14 heads: where t1 attends (t1 itself, Tfrom, t3,
  opponent king, own king, other). Reuse the attention-category code from `run_exp11.py`. Also report
  how much of each head's t1 attention logit comes from **smolgen** vs QK, if the bias can be read
  from `encoder14/smolgen_weights` cleanly. If it can't, skip that and say so.

**15b. Causal swaps with the other group's mean** (`run_exp15b.py`). Same style as Exp 13: the
swap value is the other group's *selection-half* mean at t1 (or per square for multi-square swaps).
Effects are measured on eval halves. Conditions, A→C and C→A:

| # | what is replaced | where |
|---|---|---|
| 1 | x13 (encoder13 output = encoder14 input) | t1 only |
| 2 | x13 | all squares **except** t1 |
| 3 | x13 | all 64 squares (sanity: should close ≈100% of the brake difference and most of the gap) |
| 4 | attn14 output (whole) | t1 only |
| 5 | each encoder14 head's output, one at a time (24 runs) | t1 only |
| 6 | attn14 output + alpha·x13 together (i.e. `mha/out/skip`) | t1 only (≈ "FFN14 input") |
| 7 | encoder13 attention output | t1 only |
| 8 | FFN13 output | t1 only (should reproduce Exp 13: brake route +0.26 A→C) |
| 9 | x12 (encoder12 output) | t1 only |
| 10 | control: x13 at a random non-t1, non-Tfrom square (3 seeds) | 1 square |

For conditions 1–2, note that rows 1 and 2 only roughly partition row 3, because the network is
non-linear. Report the interaction (row3 − row1 − row2).

**15c. Matched-pair patching** (`run_exp15c.py`). Group-mean swaps put averaged, off-distribution
vectors in. Do the more in-distribution version:
- Pair each A eval puzzle with a C eval puzzle that has the **same t1 square**, the **same moving
  piece type**, the same capture/check flags for T (use `run_exp12.move_features`), and the closest
  rating. Use greedy matching without replacement; if no exact match exists, relax the piece type
  first. Report the match rate and the n of matched pairs. Expect several hundred.
- Patch C's actual activation into A at t1 (and the reverse) for conditions 1, 2, 4, 6, 7, 8 above.
  Report the same metrics.
- Because t1 is the same square in both puzzles, positional components line up. This is the
  cleanest test of "what at t1 differs".

**Outputs.** `results/exp15a_decomp.csv`, `exp15a_heads_attention.csv`, `exp15b_swaps.csv`,
`exp15c_pairs.csv` (the pairing itself, with puzzle ids), `exp15c_patch.csv`.

**What to conclude.** One sentence: "Of A's extra brake effect (0.66), X% enters via the residual
stream at t1 (row 1), Y% via encoder14 attention/other squares (rows 2, 4–5), of which head(s) …
carry most." Say whether 15a (first-order), 15b (mean swap) and 15c (matched pairs) agree. If they
disagree, trust 15c > 15b > 15a, and say so.

---------------------------------------------------------------------------------------------------

## Experiment 16: held-out replication on B, and the cost on normal play (≈40–60 min, Stockfish in background)

**Why.** Everything since Exp 7 was measured on A/C eval halves only. Group B (puzzles forgotten
*earlier* than L13, 4,867) has never been used for any selection. And no FFN13-level intervention has
been checked on normal play (D).

**16a. Group B** (`run_exp16a.py`). Apply `prepare` to **all** of B (no split needed; B was never
used for selection; pass a split dict that maps B → (empty, all indices)). Measure:
- clean gap, brake activation at t1, brake effect (off at t1, off on all squares)
- FFN13 top-10 / top-30 drivers mean-replaced at t1 (D_means and PZ baselines; **if PZ_means used B,
  rebuild a PZ variant without B for this step**, otherwise the baseline contains the test set):
  dgap, brake route, flips
- Exp 13 style swap: brake at t1 := C-selection mean
- Where B sits relative to A and C on each number

Question to answer: is the brake also the main override in B, or are B puzzles lost for an earlier
reason (no strong look-ahead/support at t1 to begin with)? Also give the L12H12 + L13H3 look-ahead
cut effect on B (reuse `run_exp7.Run`) for comparison with A's −1.04.

**16b. Normal-play cost of square-agnostic FFN13 interventions** (`run_exp16b.py`). At play time
t1 is unknown. So test the deployable versions: mean-replace (PZ baseline) the FFN13 top-10 and
top-30 drivers on **all 64 squares**, plus random-30 FFN13 (3 seeds) as control.
- On D (the 6,000 CCRL positions used in Exp 3b): top-1 agreement with clean, and Stockfish cp
  (depth 16) of new vs clean move where it changes. Use the same table columns as Exp 3b for direct
  comparison.
- On A/C/B eval: flips and top-1 solve (T becomes the argmax over legal moves) under the same
  all-squares intervention.
- Run Stockfish in the background (`nohup`) and start Exp 17's model-side work while it runs.

**Outputs.** `results/exp16a_B.csv`, `exp16b_ccrl.csv`, `exp16b_puzzles.csv`.

---------------------------------------------------------------------------------------------------

## Experiment 17: is an upstream lever a better trade-off? (≈45–75 min)

**Why.** Exp 3 put the FFN14 brake neurons and the paper's steering on a solve-rate vs normal-play
cost frontier. Exp 4 showed that a one-ply value check over the clean top 3 (95.2% solve, +0.8 cp)
beats all of them. Does the FFN13-driver intervention (more upstream, more specific to sacrifice-like
moves) sit at a better point than the FFN14 brake?

**Setup** (`run_exp17.py`). Reuse `run_exp4.solve_rates` (full-PV solve rate on the 10k general
puzzle set) and `run_exp4.decide` for gating. **First reproduce the clean 88.55–88.56% and the top-10
brake-off 90.37–90.38%** (sanity). Conditions:
- clean
- FFN13 top-10 drivers, all squares, PZ mean
- FFN13 top-30 drivers, all squares, PZ mean
- FFN13 random-30 (seed 0)
- FFN14 brake top-10 off (Exp 3 reference row)
- each of the above (except clean) gated by the value check at margin 0, as in Exp 4

Report solve rate, gained, lost, and cp per CCRL position (from 16b; for gated rows use the gate on
the CCRL positions too, as in `run_exp4b.py`). Put the Exp 3/4 rows (top-10/30/100 brake, steering,
value-best-of-top-3) in the same table, copied from `results/exp3a_solve_rates.csv`,
`exp4_solve_rates.csv`, `exp4b_*.csv`, and mark them "from Exp 3/4".

**Decision.** Is any FFN13 condition Pareto-better than the FFN14 brake at similar solve rate? Does
any gated version beat value-best-of-top-3 (95.2%, +0.8 cp)? Expect not. A clear "no" is a fine
result; say it plainly.

**Outputs.** `results/exp17_solve.csv`, `exp17_frontier.csv`. Optional: a scatter figure
`results/exp17_frontier.png` (solve rate vs cp/position, one point per condition, labeled). Save the
file locally only.

---------------------------------------------------------------------------------------------------

## Experiment 18: does "brake minus support at t1" predict forgetting? (≈20–30 min; do last, skip if out of time)

**Why.** Exp 13 says that a forgotten puzzle has both a stronger brake and weaker direct support at
t1. If that's the whole story, a few mechanistic quantities measured at L13-time should predict A
vs C membership out of sample, and better than board features do.

**Setup** (`run_exp18.py`). Per puzzle (A and C; fit on selection halves, test on eval halves; also
test on B as "forgotten" against C eval):
- Mechanistic features: brake activation at t1; brake effect at t1 (zero brake at t1, Δgap); M
  (Exp 8a readout); FFN13 driver readout R (Exp 11); FFN13 supporter summed activation at t1; L13
  lens gap (logit lens after encoder13, T vs Q); look-ahead attention t1→t3 in L12H12 and L13H3.
- Board/puzzle features: rating, PV length, T capture / check / piece value, Exp 12's square
  features at t1.
- Models: logistic regression (standardized), three variants: mechanistic only, board only, both.
  Report the test AUC with bootstrap CI, and the standardized coefficients of the mechanistic model.
- Careful: the brake effect and the clean final gap are close to definitional for A vs C (A is
  defined by the final gap). **Exclude the final gap and anything computed from final logits beyond
  the brake-at-t1 contrast**, and say which features are "circular-ish" in the report. The cleanest
  version uses only quantities from encoder13 or earlier plus brake *activation* (not effect).
  Report that version as the headline.

**Outputs.** `results/exp18_features.csv`, `exp18_auc.csv`, `exp18_coefs.csv`.

---------------------------------------------------------------------------------------------------

## Order, time budget, stopping

| order | experiment | est. time | depends on |
|---|---|---|---|
| 1 | 14a sanity | 5 min | — |
| 2 | 14b baselines | 25–35 min | 14a |
| 3 | 15a decomposition | 15–20 min | 14a |
| 4 | 15b swaps | 25–35 min | 14a |
| 5 | 15c matched pairs | 25–35 min | 14a |
| 6 | 16a B | 15–20 min | 14b (PZ means) |
| 7 | 16b normal play (Stockfish in background) | 30–45 min | 14b |
| 8 | 17 frontier | 45–75 min | 16b |
| 9 | 18 prediction | 20–30 min | 15a |

Priorities if time or GPU is short: **14 → 15 → 16a → 17 → 16b → 18.** Exp 15 is the main
scientific question; 14 protects everything else. Run independent CPU work (Stockfish) in parallel
with GPU work, but never run two GPU-heavy jobs at once on 8 GB.

---------------------------------------------------------------------------------------------------

## Reporting (what to hand back)

1. **Append to `research/d1/RESULTS.md`** one section per experiment, in the existing style:
   `## Experiment N — title (date)`, then **Why**, **Setup** (scripts, n, runtime, device), tables,
   **Findings** (numbered, each with the number that supports it), **Caveats**. Use code labels
   (`encoder14`, L13H1 = encoder13 head 1) and mention the paper's label where a layer matters.
2. **Write `research/d1/MORNING_exp14-18.md`**, at most ~1.5 pages, for the researcher. Contents:
   - One paragraph: what changed in the picture.
   - A table: each earlier claim from Exps 9–13 you re-tested → survives / weakened / reversed, with
     the number.
   - The answer to "where does A's extra brake come from" (Exp 15), in one or two sentences with %s.
   - B replication and the frontier result, one or two lines each.
   - Anything that failed, was skipped, or ran on CPU instead of the GPU, and why.
   - The 2–3 most promising next experiments, based on what you found.
3. **Final message to the user**: the content of `MORNING_exp14-18.md`, plus the list of new files you
   created. Don't paste whole CSVs.

Honesty checklist before you finish:
- Did every sanity check pass? If one didn't, is that the first thing the report says?
- Are all reported numbers from eval halves (or B), with n stated?
- Is every "X causes Y" claim backed by an intervention, not only attribution or activation?
- Did you avoid reading summed brake activation as brake effect?
- Is every caveat from the experiment sections reflected where it applies?
