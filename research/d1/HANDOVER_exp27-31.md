# Handover: Direction 1, Experiments 27–31 (multi-hour autonomous run)

You are continuing the Direction 1 project on Leela T82. Exps 1–26 are done. This handover asks for
five more experiments, in priority order. Expected total runtime is **5–7 hours** of wall clock.
If time runs short, finish 27–29 properly and do 30 on as many networks as you can, not all five
experiments badly.

Work autonomously. At the end, write `MORNING_exp27-31.md`, a summary the user will pass back to the
researcher. Be careful, measured, and honest: "this doesn't hold" is a good result if it's true.

---------------------------------------------------------------------------------------------------

## Why this round matters (read this first)

The paper we build on (Sandmann et al., arXiv 2508.21380) is now at v5, retitled *"The Algorithm Is
Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network"*, and is a
NeurIPS 2026 oral. It already makes the high-level claim: "safety priors" in the last feed-forward
layer override look-ahead, mostly on sacrifices, and they "usually help". So that story is not new.

What the paper explicitly does **not** have, and we do or could:
- It does not locate the override in specific neurons; its appendix says so. We did (Exps 1–2).
- It gives **no evidence** that the prior helps in normal play ("presumably"). Our Exps 3 and 22
  are the first measurement.
- It reads the override as "own king safety / opponent threats". Our Exp 6/12 say instead that it's a
  check on **our own forcing moves landing on contested squares**.
- Its future work lists: **how the priors are implemented**, and **causal analyses on more than one
  network**. It says forgotten puzzles appear in all six Lc0 networks it tested.

So the two experiments that would make this a real contribution are **30 (does the same small brake
exist in other networks?)** and **31 (is the brake a calibrated prior, i.e. does its strength track
how often such moves actually work?)**. Experiments 27–29 are controls that close open caveats.

---------------------------------------------------------------------------------------------------

## 0. Rules, environment, conventions

**Sections 0–3 of `research/d1/HANDOVER_exp14-18.md` still apply in full**, as do section 0 of
`HANDOVER_exp19-22.md` and `HANDOVER_exp23-26.md`. Read all three first. In short:
- Local only. No uploads, no web posting.
- Never touch processes you didn't start, including the `research/site` server and its
  `cloudflared` tunnel. Never use `pkill -f` or `killall`.
- New files only, except for appending to `RESULTS.md`.
- Eval halves or held-out pairs only.
- Fix seeds; use nohup and log files.
- Report 95% bootstrap CIs. For paired solve-rate comparisons, report the discordant counts and an
  exact McNemar p.
- Check `nvidia-smi` and `torch.cuda.mem_get_info()` before starting. Do not try to fix the driver.

Also read **Exps 23–26 in `RESULTS.md`** and `MORNING_exp23-26.md`. Reuse (import, don't edit) the
existing `run_exp*.py` helpers, especially `run_exp14_common.py`, `run_exp15c.py` (`pair`,
`capture_act`), `run_exp17.py` (`make_decide`, full-PV solve rate), `run_exp18.py`, `run_exp22.py`,
`run_exp23_common.py`, `run_exp25.py`, `run_exp16b.py` (CCRL cost) and `sf.py`.

**Three caveats from the Exp 23–26 review, which this round addresses:**
1. Exp 23's "x9@t1 already closes 38%" may partly reflect that the paired puzzles are different
   positions. They are matched only on t1, the moving piece and capture/check flags. → Exp 27.
2. Exp 18's AUC 0.90 uses t1, i.e. it needs the answer. → Exp 28.
3. P4 (brake release + top-3 value check, 95.44%) beats P0 significantly (15 vs 3, p≈0.008), but
   was never tested against top-4/top-5, and was chosen on the same 5,000 puzzles. → Exp 29.

**Sanity first** (`run_exp27_sanity.py`; stop if any value is off by more than 0.005):

| quantity | value |
|---|---|
| A eval brake effect, off on all squares (C) | +1.201 (+0.541) |
| 23a x9@t1 closed A→C | 0.38 (use the exact value from `RESULTS.md`) |
| Exp 22 puzzle demotion rate / brake-wrong AUC | 0.214 / 0.822 |
| clean full-PV solve rate on the 10k set | 88.55% |
| P0 / P4 solve rate on the Exp 25 set | 95.20% / 95.44% (use the exact values from `RESULTS.md`) |

---------------------------------------------------------------------------------------------------

## Experiment 27: is the many-layer difference computed, or present from the start? (≈45–60 min)

**Question.** When we patch the solved partner's residual at t1 into the forgotten puzzle, how much
of the brake gap closes from the *input alone*?

**27a. Early-layer sweep** (`run_exp27a.py`). Same matched pairs, eval half, and metric as 23a
("closed" = change in brake effect ÷ A−C difference, both directions). Patch at t1:
- the input planes of the t1 square (all 112 planes for that square, swapped with the partner's), if
  the model's input tokenisation allows a per-square swap. If it doesn't, say so and skip.
- the residual after the input embedding (x0), and after encoder0, encoder1, encoder2, encoder5.
- Compare with the existing x9 and x12 values.

**27b. Board-difference covariates.** For each pair compute simple board differences at t1: the
captured piece, number of attackers and defenders of t1, the moving piece's value minus the captured
value, and whether the king is adjacent. Regress the per-pair "closed" at x9 on these. Report R².

**Reading it.**
- If x0/x1 already close most of the 38%, the "builds over many layers" story is mainly board
  content: report it as such.
- If x0–x2 close little and the curve rises through the middle layers, the difference is computed,
  and 23a stands.

---------------------------------------------------------------------------------------------------

## Experiment 28: an answer-free detector (≈45–60 min)

**Question.** Can we predict a forgotten puzzle without knowing the answer?

`run_exp28.py`. Redo Exp 18, but replace t1 with **t1′ = the target square of the move ranked #1
after encoder13** (the same "encoder13 favourite" as Exp 22). Everything else as in Exp 18: features,
CV and baselines.
- Report AUC for forgotten vs solved, and for forgotten vs *all* puzzles where the encoder13 favourite
  is a forcing move.
- Report AUC on group D (normal games) for "the final move differs from the encoder13 favourite AND
  Stockfish prefers the favourite by ≥50 cp", as the practical target.
- Compare with the Exp 18 answer-using AUC (0.90) and the board-only baseline (0.72).

A useful answer-free detector is a stand-alone result. If AUC drops to about the board baseline,
say so plainly.

---------------------------------------------------------------------------------------------------

## Experiment 29: confirm the one practical gain on fresh puzzles (≈60–90 min)

`run_exp29.py`. Build a **fresh** set of ≥5,000 puzzles that appear neither in the 10k set nor in the
Exp 25 set. Use `leela-logit-lens/unfiltered_puzzles.pkl` and filter as the paper does. Document the
filter, and stop to report if you can't get ≥3,000.

Freeze every Exp 25 setting before looking at the fresh results: brake set, release rule and top-k.
Report full-PV solve rate for P0 (top-3 value check), top-4, top-5, P4, and P4 with top-4. Give
paired McNemar tests (discordant counts + exact p) for P4 vs P0, **P4 vs top-4**, and **P4 vs
top-5**. Also give the CCRL normal-play cost (Exp 16b method) for P4 vs top-4.

---------------------------------------------------------------------------------------------------

## Experiment 30: does the same brake exist in other Leela networks? (≈2–3 h; the most important)

**Question.** Is "a small set of last-layer FFN neurons that override forcing moves on the target
square" a general feature of Lc0 networks, or something peculiar to T82?

Networks available locally in `leela-logit-lens/`:
- `BT3-768x15x24h.onnx`
- `t3-512x15x16h.onnx`
- `t1-512x15x8h.onnx`
- `t1-256x10.onnx`
- `LD2.onnx`

The paper says these show forgotten puzzles too.

**30a. Feasibility** (`run_exp30a.py`, ≤20 min). For each network:
- Load it with the same `Lc0sight` loader as `common.py` (`load_model` takes the T82 path; write a
  new loader function in your own file that takes a path).
- Check that you can hook the last block's FFN hidden activations and the residual at each layer.
- Record the architecture: blocks, width, heads, post-LN or not, and whether the skip around the last
  FFN is used.

Drop any network that doesn't load cleanly and say why. Don't modify the `leela_interp` package.

**30b. Groups.** For each surviving network, build that network's own A (forgotten at the
penultimate layer and lost by the output) and C (solved) from the same 10k puzzle set, using its own
logit lens as `build_groups.py` does. Report group sizes. Split A and C into selection/eval halves
(seed 0).

**30c. Find the brake.** On the selection half, rank last-FFN neurons the way Exp 2 did. Then on the
eval half, for k ∈ {10, 30, 100} and a random-k control (3 seeds, distinct neurons), report:
- % of A recovered, and % of C broken.
- How concentrated the effect is: the smallest k that reaches 50% of the full-FFN recovery.
- Normal-play move-change rate and centipawn cost on CCRL D (Exp 3 / 16b method, 1,000 positions
  is fine).

**30d. Is it the same kind of brake?** For the top-30 neurons of each network, repeat the Exp 6 /
Exp 12 characterisation:
- Where they fire: own forcing-move target squares vs opponent threats.
- Whether the effect concentrates at t1 (Exp 7).
- Whether the preceding FFN has a "heavy piece lands en prise" driver population (Exp 12 recipe,
  top 10).

Report one table, one row per network, with T82 as the reference row.

**Reading it.**
- A small brake in every network with the same trigger would be a general claim about how these
  networks implement the prior.
- A diffuse override in other networks, or a different trigger, is also a finding: then the T82 brake
  is one implementation among several.
- Either way, report it as found.

---------------------------------------------------------------------------------------------------

## Experiment 31: is the brake a calibrated prior? (≈60–90 min)

**Question.** The paper says the prior "usually helps" without evidence; Exps 3 and 22 showed the
override is usually right. Here we ask the sharper question: **does the brake's strength track how
often the move actually works?** If it does, the network has learned something like a base rate for
"forcing move onto a contested square", and puzzles are exactly the cases outside that base rate.

`run_exp31.py`, on T82.
1. **Candidate moves.** From CCRL D positions (≥5,000) and the 10k puzzles, take every legal move that
   is a capture or check by a rook or queen onto a square the opponent attacks (the Exp 12 sacrifice
   definition). Cap at ≤5 moves per position.
2. **For each move, record:**
   - the brake's contribution to that move's logit (brake on vs off, at the move's target square);
   - the Stockfish verdict: cp loss vs the best move at fixed depth, with "works" = cp loss ≤ 50;
   - the source (game vs puzzle).
3. **Calibration curve.** Bin moves by brake contribution (deciles) and plot P(works) per bin, for
   games and puzzles separately, with bootstrap CIs. Fit a logistic regression of "works" on brake
   contribution plus simple board covariates (piece values, attackers and defenders of the target).
   - Is the brake's coefficient significant beyond the covariates?
   - Is the relationship monotone?
4. **Puzzles vs games.** At equal brake strength, is P(works) much higher in puzzles? That would
   support "puzzles are out of distribution for a prior that is calibrated on games". Report the gap
   per bin.
5. **Compare with the value head.** For the same moves, compute the value head's one-move estimate
   (as in Exp 4). Which predicts "works" better (AUC): brake contribution, value estimate, or both?

**Reading it.**
- A monotone, significant curve in games, shifted upward in puzzles, would turn "the brake is usually
  right" into "the brake is a learned, calibrated base rate that puzzles violate". That would be new.
- A flat or non-monotone curve means the brake is a crude heuristic; say so.

---------------------------------------------------------------------------------------------------

## Deliverables

- New `run_exp27*.py` … `run_exp31*.py` scripts, results under `results/` (CSV plus figures named
  `exp27_*.png` … `exp31_*.png`), and one section per experiment appended to `RESULTS.md`, in the
  existing style.
- `MORNING_exp27-31.md`. Lead with Exp 30 and 31, then:
  - one line per experiment: what was asked, and the result with CIs;
  - what changed in our understanding;
  - anything that failed or was skipped, and why;
  - your honest view of which results are new relative to arXiv 2508.21380 v5.
