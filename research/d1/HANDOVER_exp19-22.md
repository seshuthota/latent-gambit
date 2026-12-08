# Handover: Direction 1, Experiments 19–22 (multi-hour autonomous run)

You are continuing the Direction 1 project on Leela T82. Exps 1–18 are done. This handover asks for
four more, in priority order. Expected total runtime is **3–4 hours** of wall clock.

Work autonomously. At the end, write a summary the user will pass back to the researcher. Be
careful, measured, and honest: "this doesn't hold" is a good result if it's true.

---------------------------------------------------------------------------------------------------

## 0. Rules, environment, conventions

**Sections 0–3 of `research/d1/HANDOVER_exp14-18.md` still apply in full.** That covers ground rules
(local only, never touch other processes, new files only except appending to `RESULTS.md`, eval
halves only, seeds, nohup + logs), environment, reading list and key facts. Read them first. Changes
since then:

- The GPU was free on 2026-12-07. Still check with `nvidia-smi` and `torch.cuda.mem_get_info()`
  before starting.
- A read-only site (`research/site/server.py`) is serving the results folder. **Don't stop it or its
  `cloudflared` tunnel.** It only reads files, so it won't interfere.
- New code to reuse (import, don't edit):
  - `run_exp14_common.py`: `prepare_half`, `prepare_all`, `eval_groups`, `boot_ci`, `gap_of`,
    `site_run`, `sqr_run`, `brake_activation`, `brake_effect`, `resolve`, puzzle-baseline pools.
  - `run_exp15b.py`: `SITES`, `site_means_t1`, `head_z_means_t1`, `run_site`, `run_head` (per-head
    replacement at t1 via `encoder14/mha/QKV/matmul`).
  - `run_exp15c.py`: `SITES`, `capture_act`, **`pair`** (matched A↔C pairs: same t1, same moving
    piece, same capture/check flags, nearest rating). `results/exp15c_pairs.csv` holds the 1,077
    pairs. **Reuse those exact pairs** so results are comparable with Exp 15c.
  - `run_exp16b.py` / `run_exp17.py`: normal-play cost on CCRL (top-1 agreement, Stockfish cp) and
    full-PV solve rate on the 10k puzzle set, ungated and value-gated (`make_decide`).
  - `run_exp18.py`: `sqr_act_t1`, `lookahead_t1_t3`, `lens13_gap`, `board_feats`, `boot_auc`.
  - Baselines: `results/exp14_pz_means.pt` and `exp14_pz_means_noB.pt` (large; load once).

**Reference numbers to reproduce first** (sanity script `run_exp19_sanity.py`; stop if any is off by
more than 0.005):

| quantity | value |
|---|---|
| A eval brake effect, off on all squares | +1.201 (C +0.541) |
| 15c matched pairs, x13 @t1, A→C: closed / d_brake | 0.831 / −0.548 |
| 15c matched pairs, attn14 @t1, A→C: closed / d_brake | 0.517 / −0.341 |
| 15c matched pairs, ffn13 @t1, A→C: closed | 0.564 |
| Exp 17 clean full-PV solve rate | 88.55% |

"closed" is defined as in Exp 15: (brake effect change) ÷ (1.201 − 0.541), signed so that moving
toward the other group is positive.

---------------------------------------------------------------------------------------------------

## Experiment 19: how do heads L14H1 and L14H3 change the brake? (≈60–75 min)

**Why.** Exp 15 found two encoder14 heads that each account for ~20% of A's extra brake. Their
attention from t1 looks very different between groups (`results/exp15a_heads_attention.csv`):
- In solved puzzles (C), L14H1 attends mostly to the **opponent king** (argmax 84% of puzzles); in A
  only 34%, with most attention spread over "other" squares.
- In C, L14H3 attends mostly to **t1 itself** (argmax 88%); in A only 22%.

So in solved puzzles these heads are focused, and in forgotten ones they're diffuse. Is the
difference in *where they look* (the pattern) or *what they read* (the values)? And does smolgen
(the position-dependent attention bias, about half of these heads' logits) or QK drive it?

All of Exp 19 uses the **1,077 matched pairs from Exp 15c**, in both directions (A→C and C→A). For
every condition report n, dgap, d_brake (true brake effect change), closed, flips, and 95% bootstrap
CIs over pairs.

**19a. Head output patching at t1.** Patch the matched partner's head output at t1 for L14H1 alone,
L14H3 alone, both together, and 3 random pairs of other encoder14 heads (seeds 0–2) as control.
Report the interaction: both − (H1 + H3).

**19b. Pattern vs values.** For L14H1 and L14H3 (each, then both), at query t1:
- **pattern-only:** use the partner's attention row (64 weights after softmax) with the puzzle's own
  values. Since matched pairs share t1, square indices line up.
- **values-only:** keep the puzzle's own attention row, use the partner's value vectors (all 64 keys).
- Report both, and the interaction with the full head patch from 19a.

**19c. Smolgen vs QK.** For L14H1 and L14H3, at query t1, replace only the smolgen bias row with the
partner's, then only the QK logit row, and recompute the softmax. Find where smolgen enters the
logits: `encoder14/smolgen_weights` is added to the scaled QK scores before `encoder14/mha/QK/softmax`.
**First check that own-smolgen + own-QK reproduces the clean pattern to 1e-5.** If smolgen can't be
separated cleanly, skip 19c and say why.

**19d. Edge knockouts and boosts.** In the clean model, with no pairs, on A eval and C eval:
- C: remove L14H1's attention edge t1→opponent king (set that weight to 0 and renormalize), and
  L14H3's edge t1→t1. Does C's brake effect rise toward A's? Report d_brake, dgap and flips.
- A: boost the same edges. Add a logit bias b ∈ {1, 2, 4} to t1→opp-king for L14H1 and t1→t1 for
  L14H3, then renormalize. Does A's brake drop toward C's? Report d_brake, dgap, flips, and the
  resulting attention weight on the edge, so the boost size is interpretable.
- Control: the same edit on a random other key square (3 seeds).

**Outputs.** `results/exp19a_heads.csv`, `exp19b_pattern_values.csv`, `exp19c_smolgen.csv`,
`exp19d_edges.csv`.

**What to conclude.** One or two sentences: is the A/C difference in these heads mostly *where they
look* or *what they read*? Is it smolgen or QK? Can editing one attention edge move the brake?

---------------------------------------------------------------------------------------------------

## Experiment 20: a head-level lever without knowing the answer (≈60–75 min, Stockfish in background)

**Why.** Every intervention so far that reliably helps needs t1, the target square of the correct
move, which isn't known during play. If Exp 19d shows that boosting attention to the opponent king
(L14H1) or to the query's own square (L14H3) lowers the brake, the same edit can be applied to
**every query square** without knowing the answer. Test whether that's a usable lever.

**Do this even if 19d is weak**, but if 19d shows no brake reduction, run only the b = 2 condition and
the controls, and say so.

**Setup** (`run_exp20.py`). Conditions, all applied on all 64 query squares:
- L14H1: boost attention to the opponent king's square, b ∈ {1, 2, 4}
- L14H3: boost self-attention (diagonal), b ∈ {1, 2, 4}
- both, at the b that works best on A *selection* (choose on selection, report on eval)
- L14H1 + L14H3 outputs replaced by their per-square **C-selection mean** (a mean-swap version)
- controls: the same boost on 2 random other encoder14 heads (seeds 0–2); random key square boost

Measure:
1. A, B, C eval: d_brake, dgap, flips, T top-1 rate.
2. D (the 6,000 CCRL positions from Exp 3b/16b): top-1 agreement with clean, and Stockfish depth 16
   cp of new vs clean move where it changes (same columns as Exp 16b). Run Stockfish with `nohup` in
   the background while other GPU work continues.
3. 10k puzzle set: full-PV solve rate, ungated and value-gated (margin 0), as in Exp 17. **Reproduce
   clean 88.55% first.**

Put the results in one frontier table with the Exp 17 rows (FFN13 drivers, FFN14 brake top-10,
value-best-of-top-3) copied from `results/exp17_frontier.csv`, marked "from Exp 17".

**Outputs.** `results/exp20_puzzles.csv`, `exp20_ccrl.csv`, `exp20_solve.csv`,
`exp20_frontier.csv`, and an optional local figure `exp20_frontier.png`.

**Decision rule.** Is any head edit Pareto-better than FFN14 top-10 (90.49% gated at −0.04
cp/position) or than its own random-head control? Does anything approach value-best-of-top-3 (95.22%,
+0.77 cp)? A plain "no" is fine.

---------------------------------------------------------------------------------------------------

## Experiment 21: what else is in x13 at t1, and do the routes overlap? (≈45–60 min)

**Why.** Exp 15c: patching x13 at t1 closes 54–83% of A's extra brake, and FFN13 at t1 closes 38–56%.
The rest of x13's share is unexplained. Exp 15 also reported x13@t1 (~83%) and attn14@t1 (~52%)
separately, so they overlap and don't add up; the overlap was never measured.

**Setup** (`run_exp21.py`). Same 1,077 matched pairs, both directions, same metrics as Exp 19.

**21a. Localize the rest of x13@t1.** Patch at t1:
- x12 (encoder12 output, `encoder12/ln2`)
- FFN12 output; encoder13 attention output (whole); each of the 24 encoder13 heads, one at a time
- FFN13 split into: the 30 brake drivers only, the 20 pure supporters only, the remaining 974
  (neuron sets as in Exp 13; patch neuron activations at `encoder13/ffn/dense1/sqrrelu/sqr`)
- combined: FFN13 + encoder13 attention together (should approach x13@t1 if those two carry it)

**21b. Overlap of the x13 and attn14 routes.** Patch at t1: x13 alone, attn14 alone, both together.
Then also patch x13 on **all** squares while holding attn14@t1 at the puzzle's own clean value (this
removes the attention route from the full residual patch). Report the interaction term and a short
table: how much is "residual at t1 only", "attention only", and "shared".

**Outputs.** `results/exp21a_x13_parts.csv`, `exp21b_overlap.csv`.

**What to conclude.** A breakdown of the A−C brake difference that adds up, or an explicit statement
of how much doesn't (non-additivity), with numbers.

---------------------------------------------------------------------------------------------------

## Experiment 22: a blind test of the brake: when it overrides, is it right? (≈45–60 min)

**Why.** Exp 18's AUC of 0.90 uses features measured at t1, the correct move's target square, so it
needs the answer. Also, A is selected for cases where the override was *wrong*. Use a label-free
version on ordinary and puzzle positions: whenever the final layer **demotes** the encoder13
(L13-lens) top move, measure the brake at that move's target square and ask Stockfish who was right.

**Setup** (`run_exp22.py`).
- Positions: the 6,000 CCRL positions (D, both halves; no selection was made on them for this
  question) and a random 3,000 of the 10k general puzzle set (seed 0). Use first-move positions for
  puzzles.
- For each position: m13 = L13-lens top legal move (reuse the lens code from `run_exp18.lens13_gap`),
  mF = final top legal move. A **demotion** is m13 ≠ mF.
- Features at the target square of m13 (no answer needed): brake activation, brake effect at that
  square (zero the 30 brake neurons on that square only, Δ(logit m13 − logit mF)), FFN13 driver and
  supporter sums, L13-lens margin of m13.
- Outcomes:
  1. Is there a demotion? (predict from the features; AUC with bootstrap CI)
  2. For demotions only: Stockfish depth 16, cp of m13 vs mF from the mover's view. "Brake right" =
     mF better by ≥ 30 cp; "brake wrong" = m13 better by ≥ 30 cp; otherwise "equal".
- Report: demotion rate per set; among demotions, the share right/wrong/equal; that share by quintile
  of brake effect; and whether the brake-effect quintile predicts "brake wrong" (AUC). Do the
  forcing-move features from Exp 12 (capture, check, piece value, square attacked by them) separate
  right from wrong overrides?
- Stockfish only runs on demotions (expect a few hundred to ~1,500 positions); use `sf.py`, 7×2
  threads, `chess.Board(fen)`.

**Outputs.** `results/exp22_positions.csv`, `exp22_demotions.csv`, `exp22_summary.csv`.

**What to conclude.** How often the brake's overrides are right in normal positions and in puzzles,
and whether the brake's strength tells right overrides from wrong ones. This tests Exp 3's "prior
that is right on average" claim directly.

---------------------------------------------------------------------------------------------------

## Order, time budget, stopping

| order | step | est. time | depends on |
|---|---|---|---|
| 1 | 19 sanity | 5 min | — |
| 2 | 19a–19d | 60–75 min | sanity |
| 3 | 21a–21b | 45–60 min | sanity |
| 4 | 20 (Stockfish in background) | 60–75 min | 19d |
| 5 | 22 | 45–60 min | sanity |

If time or the GPU is short: **19 → 21 → 22 → 20.** Run Stockfish on CPU in parallel with GPU work,
but never run two GPU-heavy jobs at once.

---------------------------------------------------------------------------------------------------

## Reporting

1. **Append to `research/d1/RESULTS.md`**, one section per experiment, in the existing format:
   `## Experiment N — title (date)`, then **Why**, **Setup**, tables, **Findings** (numbered, each
   with its number), **Caveats**.
2. **Write `research/d1/MORNING_exp19-22.md`** (≤ 1.5 pages): what changed in the picture; one
   paragraph per experiment with the key numbers; anything failed, skipped, or reduced; the 2–3 most
   promising next steps.
3. **Final message to the user**: the content of `MORNING_exp19-22.md`, plus the list of new files.

Honesty checklist before you finish:
- Did the sanity check pass? If not, is that the first thing the report says?
- Are all numbers from eval halves, matched pairs or the stated position sets, with n and CIs?
- Is every causal claim backed by an intervention, not only attribution or attention weights?
- Are the "closed" fractions labelled as non-additive wherever they overlap?
- For Exps 20 and 22, did you say plainly which results need the answer (t1) and which don't?
