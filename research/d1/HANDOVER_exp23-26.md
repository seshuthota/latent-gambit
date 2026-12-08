# Handover: Direction 1, Experiments 23–26 (multi-hour autonomous run)

You are continuing the Direction 1 project on Leela T82. Exps 1–22 are done. This handover asks for
four more, in priority order. Expected total runtime is **3–4 hours** of wall clock.

Work autonomously. At the end, write a summary the user will pass back to the researcher. Be
careful, measured, and honest: "this doesn't hold" is a good result if it's true.

---------------------------------------------------------------------------------------------------

## 0. Rules, environment, conventions

**Sections 0–3 of `research/d1/HANDOVER_exp14-18.md` still apply in full** (ground rules,
environment, reading list, key facts), as do the notes in section 0 of `HANDOVER_exp19-22.md`.
Read both first. In short:
- Local only.
- Never touch processes you didn't start, including the `research/site` server and its `cloudflared`
  tunnel.
- New files only, except for appending to `RESULTS.md`.
- Eval halves or held-out pairs only.
- Fix seeds; use nohup and log files.
- Report 95% bootstrap CIs.

Also read **Exps 19–22 in `RESULTS.md`** and `MORNING_exp19-22.md`. Reuse (import, don't edit):
`run_exp14_common.py`, `run_exp15b.py`, `run_exp15c.py` (`pair`, `capture_act`),
`run_exp19_common.py`, `run_exp19.py`, `run_exp20.py`, `run_exp21.py`, `run_exp22.py`,
`run_exp17.py` (`make_decide`, full-PV solve rate), `run_exp16b.py` (CCRL cost), `sf.py`.

**Two corrections to the Exp 19–22 summary.** Keep both in mind and don't repeat the errors:
1. Exp 21 does **not** correct Exp 13. Exp 13 already found that swapping the 30 drivers barely moves
   the brake (brake route −0.024 A→C). The +0.53 route from Exp 10 measures how much the drivers
   feed the brake *at all* (versus an average position), not an A-vs-C difference. Both stand: the
   drivers feed the brake, but not more in A than in C.
2. Exp 20's random-head control used b=2, while the head levers used b=4. Exp 26a reruns it at b=4.

**Matched pairs.** Use the 1,077 pairs in `results/exp15c_pairs.csv`. Where a step ranks or chooses
anything (neurons, directions, thresholds), split the pairs into **selection/eval halves by a fixed
seed (0)**. Choose on selection, report on eval, and save the split to
`results/exp23_pair_split.csv`.

**Sanity first** (`run_exp23_sanity.py`; stop if any value is off by more than 0.005):

| quantity | value |
|---|---|
| A eval brake effect, off on all squares (C) | +1.201 (+0.541) |
| 21a matched pairs, x12@t1 closed A→C / C→A | 0.549 / 0.548 |
| 21a ffn12@t1 closed A→C | 0.261 |
| 19a L14H1@t1 closed A→C | 0.235 |
| Exp 22 puzzle demotion rate / brake-wrong AUC | 0.214 / 0.822 |
| clean full-PV solve rate on the 10k set | 88.55% |

---------------------------------------------------------------------------------------------------

## Experiment 23: where does the x12-at-t1 difference come from? (≈60–75 min)

**Why.** Exp 21: patching encoder12's output (x12) at t1 from the matched partner closes 55% of A's
extra brake in both directions. That's the largest single carrier left. FFN12 at t1 closes 20–26%,
and the rest is unexplained.

**23a. Sublayer sweep at t1** (`run_exp23a.py`). Matched pairs, both directions, metrics as in
Exp 21 (dgap, d_brake, closed, flips, CIs). Patch at t1:
- x11, x10, x9 (`encoder{j}/ln2` outputs)
- encoder12 attention output (whole), and each of its 24 heads
- FFN12, FFN11, FFN10
- combined FFN12 + encoder12 attention; this should approach x12 if those two carry it

Also patch x12 on **all squares except t1**, and on all squares. That gives the share that arrives
through attention from other squares rather than being written at t1.

Report a "depth profile": closed at t1 for x9, x10, x11, x12, x13. Where does the A/C difference at
t1 first become large?

**23b. FFN12 neurons** (`run_exp23b.py`), only if FFN12@t1 closes ≥ 15% in 23a.
- Attribution per FFN12 neuron at t1 (paired activation difference × gradient of the brake effect)
  on the **selection pairs**.
- Patch the top-10 / top-30 / top-100 neurons with the partner's activations on **eval pairs**, plus
  random 30 (3 seeds).
- Report the cumulative closed fraction. Profile the top-10 with Exp 12's square-feature method
  (`run_exp12.square_features`): what do they detect at t1?

**Outputs.** `results/exp23a_sweep.csv`, `exp23b_ffn12_neurons.csv`, `exp23b_profiles.csv`.

---------------------------------------------------------------------------------------------------

## Experiment 24: what *is* the A/C difference at t1? A direction test (≈45–60 min)

**Why.** Patching whole vectors says *where* the difference is, not *what* it is. Test whether a
single direction carries it, and how that direction relates to the paper's steering vector.

**Setup** (`run_exp24.py`).
- For x12 and x13 at t1: d_L = mean over **selection pairs** of (x_C − x_A) at t1, for L = 12, 13.
  Also compute the top-3 principal components of the paired differences.
- **Rank-1 patch on eval pairs:** in A, replace only the component along d_L with the partner's
  (x_A + ((x_C − x_A)·d̂) d̂); do the reverse in C. Report closed and dgap, and compare with the full
  x_L patch from Exp 21/23. Also do rank-3 with the PCs.
- **Fixed steering along d_L** (no partner needed, but still applied at t1): add α·d_L at t1 in
  A eval, B and C eval, α ∈ {0.5, 1, 2}. Report d_brake, dgap, flips and T top-1. Control: a random
  direction with the same norm (3 seeds).
- **Relation to the paper:** cosine between d_13 and the paper's steering vector
  (`threats_opponent_ph` at `encoder13/ln2`; Exp 2 loaded it through its `Steer` class, so reuse
  that loading path). Also give the cosine with the mean FFN13 driver write and the mean FFN13
  supporter write at t1, and with the L12H12/L13H3 look-ahead writes into t1. Give null cosines from
  random directions for scale (in 768 dimensions a random cosine is about ±0.04).
- **What it tracks:** across all A/C eval puzzles, correlate the projection x_L(t1)·d̂ with rating,
  PV length, T capture/check/piece value, Exp 12 square features at t1, and the L13-lens gap.

**Outputs.** `results/exp24_directions.pt`, `exp24_rank_patch.csv`, `exp24_steer.csv`,
`exp24_cosines.csv`, `exp24_feature_corr.csv`.

**What to conclude.** Is the A/C difference low-rank? Is it close to the paper's opponent-threat
steering direction, to the look-ahead writes, or to neither? What board property does it track?

---------------------------------------------------------------------------------------------------

## Experiment 25: can the brake signal improve on the value check? (≈60–75 min)

**Why.** Value-best-of-top-3 solves 95.22% of the 10k puzzle set and is the best fix so far. Exp 22
found that, in puzzles, a strong brake on the overturned encoder13 favourite flags wrong overrides
(AUC 0.82), but not in normal games (0.49). Does that signal fix the puzzles the value check misses,
without hurting normal play?

**Setup** (`run_exp25.py`). Split the 10k puzzle set into selection/eval halves (seed 0). Use
selection only to choose thresholds. Report on eval, and on the 6,000 CCRL positions for cost.

1. **Failure analysis** on eval. Among puzzles where value-best-of-top-3 fails, at the first ply where
   it plays a wrong move:
   - Is the correct move m13 (the encoder13-lens favourite)?
   - Is the correct move in the clean top 3?
   - What is the brake effect at the correct move's target square, measured for the analysis only?
   This says which fix could help at all: a fifth, say, of failures may be "correct move not in top 3".
2. **Policies** (all blind: none uses the answer):
   - P0: value-best-of-top-3 (reproduce 95.22% on the full 10k set first, then report on eval)
   - P1: value-best-of-top-3 **plus m13** as a 4th candidate whenever m13 is demoted
   - P2: P1, but add m13 only when the brake effect at m13's target square > threshold τ (τ chosen on
     selection)
   - P3: value-best-of-top-k for k = 4 and 5 (controls for "just more candidates")
   - P4: P0 run on the brake-released policy (FFN14 top-10 off) instead of the clean policy
3. For each policy: full-PV solve rate on eval, gained/lost vs P0, and CCRL cp per position (Stockfish
   depth 16, only where the move differs from clean). Put them in one table with P0 as the reference.

**Outputs.** `results/exp25_failures.csv`, `exp25_policies.csv`, `exp25_ccrl.csv`, and an optional
local figure `exp25_frontier.png`.

**Decision rule.** Does any brake-aware policy beat P3 (more candidates without the brake signal) at
equal or lower cost? If not, the brake signal adds nothing beyond a wider search; say that plainly.

---------------------------------------------------------------------------------------------------

## Experiment 26: two loose ends (≈30–40 min)

**26a. Exp 20 control at matched strength.** Rerun the random-head boost control at **b = 4** (three
random encoder14 heads other than H1/H3, seeds 0–2; the same "boost to opponent king" and "boost to
self" edits). Measure:
- A/B/C eval flips and T top-1
- 10k full-PV solve rate, gated and ungated
- CCRL top-1 agreement (Stockfish only if more than 2% of moves change)

Restate Exp 20's lever gain against this control.

**26b. Brake-caused demotions only.** Exp 22 counted every demotion by the last two blocks. Restrict
to demotions that **the brake causes**: zeroing the 30 brake neurons at m13's target square makes
m13 the top move again. Report how many of Exp 22's demotions (D and puzzles) are brake-caused, and
the right/wrong/equal split for those alone, compared with the other demotions. Reuse Exp 22's
Stockfish scores (`results/exp22_demotions.csv`); no new Stockfish runs should be needed.

**Outputs.** `results/exp26a_controls.csv`, `exp26b_brake_caused.csv`.

---------------------------------------------------------------------------------------------------

## Order, time budget, stopping

| order | step | est. time | depends on |
|---|---|---|---|
| 1 | sanity | 5 min | — |
| 2 | 26b (cheap; reuses Exp 22) | 10 min | sanity |
| 3 | 23a, then 23b | 60–75 min | sanity |
| 4 | 24 | 45–60 min | 23a |
| 5 | 25 (Stockfish in background) | 60–75 min | sanity |
| 6 | 26a | 20–30 min | sanity |

If time or the GPU is short: **23a → 26b → 25 → 24 → 23b → 26a.** Run Stockfish on CPU in parallel
with GPU work, but never run two GPU-heavy jobs at once.

---------------------------------------------------------------------------------------------------

## Reporting

1. **Append to `research/d1/RESULTS.md`**, one section per experiment, in the existing format:
   `## Experiment N — title (date)`, then **Why**, **Setup**, tables, **Findings** (numbered, each
   with its number), **Caveats**.
2. **Write `research/d1/MORNING_exp23-26.md`** (≤ 1.5 pages): what changed in the picture; one
   paragraph per experiment with the key numbers; anything failed, skipped, or reduced; the 2–3 most
   promising next steps.
3. **Final message to the user**: the content of `MORNING_exp23-26.md`, plus the list of new files.

Honesty checklist before you finish:
- Did the sanity check pass? If not, is that the first thing the report says?
- Was anything chosen (neurons, directions, thresholds) on the same data it was reported on? It must
  not be.
- Is every causal claim backed by an intervention, not only attribution, cosines or correlations?
- Are overlapping "closed" fractions labelled as non-additive?
- Does every "correction" of an earlier result quote the earlier number, so it's clear whether it
  really contradicts it?
- For each method, did you say whether it needs the answer (t1) or is blind?
