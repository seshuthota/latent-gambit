# D4 results (append-only)

## D4.0 Feasibility gate (2026-12-09), verdict: **PASS, with two caveats**

**Question.** Can we get at least 8 checkpoints from one training run, spanning training, in a format
the D1 pipeline loads?

**Answer.** Yes. Lc0 training **run 1 (`test80`)** has about 14,400 networks with the same 15-block,
768-wide, 24-head transformer (`768x15x24h-t80-*`): network numbers 811972 (2023-05-07) to 826344
(2025-08-20, the run's best net). The first is at **477,250** training steps and the last at
**10,513,500**, a 22× span. Every net can be downloaded by sha256 from `training.lczero.org`.

### What was checked

| check | result |
|---|---|
| Run listing | `training.lczero.org/networks?show_all=1&page=N`, 100 nets per page. Run 1 is 19x512 up to about #811971 and 15x768 from #811972 to #826344. |
| Download | `training.lczero.org/get_network?sha=<sha256>`, about 170–177 MB per `.pb.gz` |
| Format | `describenet`: attention body, mish default activation, swish smolgen, FFN = default (mish), DFF 1024, attention policy, WDL value, MLH |
| Converter | lc0 0.33 (commit d8ce482, the version in `install_lc0.sh`), built without backends into `research/d4/vendor/lc0` (git-ignored); `leela2onnx --onnx2pytorch` |
| Converter validated against D1 | `run_d4_0_validate.py`: `lc0-original.pb` converted and compared with `lc0-original.onnx` on 2,000 hard-pool puzzles. Top-1 agreement 100% (full policy) and 100% (penultimate lens); max logit difference 0.002; A1 and C1 groups identical (Jaccard 1.0, nA=195, nC=1490); last-FFN activation r = 0.999998. → `results/d4_0_validate.json` |
| Loading | `d4_common.load` wraps `run_exp30.load` unchanged. Needed fix: lc0 0.33 decomposes LayerNorm, so D1's lens silently skipped the LN-bias subtraction. Without the fix the penultimate lens changes 2.6% of top-1 moves and 7% of A1. `d4_common.install_hooks_d4` restores it. |

### Checkpoint endpoints (2,000 hard-pool puzzles, seed 0, same sample as the validation)

| net | steps | first-move solve | penultimate-lens solve | nA (forgotten) |
|---|---|---|---|---|
| run1 #811972 | 477,250 | 0.613 | 0.582 | 150 |
| run1 #826344 | 10,513,500 | 0.735 | 0.350 | 49 |
| `t82-swa-7464000` | 7,464,000 | 0.754 | 0.198 | 23 |
| D1 net `lc0-original` | 5,230,000 | 0.745 | 0.651 | 195 |

Top-1 agreement: run 1 early vs late 0.787; `t82-swa-7464000` vs run 1 late **0.950**; vs early 0.787.

### Caveat 1: the run does not start from scratch

The first 15x768 net already has 477k steps and plays at the run's earlier Elo level (Elo column
about 150 relative, vs about 205 at the end). The transformer was pretrained before it entered RL.
So D4 can measure how the brake **changes over 10M steps of RL**, but not its first appearance
from random init. For first appearance, the options are:
- run 3 (`test90`, a BT4 15x1024 debug run, nets #900000–#900434), whose Elo column falls from 0
  to about −3,900 by #900061 and recovers to −262 by #900434. This looks like a collapse and
  re-learning, possibly a "re-formation" experiment. Not yet downloaded or checked.
- D4.5 (fine-tuning), as in the plan.

### Caveat 2: the D1 network is not on this lineage (provenance correction)

- `lc0-original.onnx`/`.pb`, the network all of D1 ran on, has **5,230,000 steps and a ReLU² FFN**
  (`ACTIVATION_RELU_2`, hidden module `encoder14/ffn/dense1/sqrrelu/sqr`).
- `768x15x24h-t82-swa-7464000` has 7,464,000 steps and a **mish** FFN. It is the README's Elo
  anchor (Ruoss et al. 2024), not the D1 network.
- `research/d1/REPORT_direction1.md` line 46 names the model as `768x15x24h-t82-swa-7464000`, which
  is wrong; D1 is not edited here (new-files-only rule). Fix the report before the paper.
- The 7.46M net agrees 95% top-1 with run 1's final net and has the same format and file size. It
  is very likely an SWA snapshot of the T80/T82 transformer lineage. D1's ReLU² net is a different
  training lineage, and neither file's sha256 is on the training server.
- Consequence: D4 studies the brake in the run-1 lineage. D1's Exp 30 already showed the brake in
  five networks, so this is legitimate, but D4.1 should first re-find the brake in run 1's final net
  (and in `t82-swa-7464000`) before tracking it backwards.
- Practical issue: the late mish nets forget few puzzles (nA = 49 and 23 per 2,000). At D1's 12,000
  puzzles that is about 300 and 140, enough for A1 selection and evaluation halves but thin. Use the
  full 12k (or more) in D4.1.

### D4.3 data

Run 1 self-play training data is public: `storage.lczero.org/files/training_data/test80/`, about
13,000 hourly `training-run1-test80-YYYYMMDD-HHMM.tar` files from 2024-04 to now. Per-period
sacrifice base rates can come from the run's real games instead of local self-play. Size per tar is
not yet checked.

### Next (D4.1 plan)

- 12 checkpoints, evenly spaced in network number across #811972–#826344, plus `t82-swa-7464000` as
  an off-run reference. That is about 2.1 GB of `.pb.gz` plus 4.5 GB of ONNX; delete the ONNX once
  results are cached.
- Exp 30 recipe per checkpoint (via `d4_common.load`), with brake-unit identity matched to the final
  net's brake.

### Sources checked
- https://training.lczero.org/training_runs (runs 1 test80, 2 test91, 3 test90)
- https://training.lczero.org/networks?show_all=1&page=N (pages 1–41, 60, 100, 150, 175, 185, 195, 200)
- https://storage.lczero.org/files/networks/ (about 86k nets by sha256), https://storage.lczero.org/files/networks-contrib/ (only BT2/BT3/BT4 SWA nets)
- https://storage.lczero.org/files/training_data/test80/

---------------------------------------------------------------------------------------------------

## D4.1 Brake across training (`run_d4_1.py`, `analyze_d4.py`)

Run 1 (`test80`, 768x15x24h mish), 12 checkpoints #811972 (477k steps) → #826344 (10.5M), plus the
off-run reference `t82-swa-7464000`. Exp 30 recipe per checkpoint on the same 12,000 hard-pool
puzzles, each checkpoint with its **own** top-30 FFN14 units. Tables: `results/d4_1_table.csv`,
`results/d4_1_identity.csv`; figure `figs/d4_training_curves.png`.

| ckpt | steps | solve1 | nA | A1 rec. top-30 | rand-30 | C1 broken | CCRL changed | brake z on sac squares | top-30 overlap w/ final | same-index act. corr |
|---|---|---|---|---|---|---|---|---|---|---|
| 811972 | 0.48M | 0.626 | 819 | 0.57 | 0.05 | 0.005 | 0.033 | 0.67 | 14 | 0.45 |
| 813279 | 1.29M | 0.664 | 919 | 0.58 | 0.03 | 0.004 | 0.022 | 0.56 | 15 | 0.57 |
| 814585 | 2.14M | 0.686 | 1012 | 0.62 | 0.04 | 0.003 | 0.031 | 0.56 | 17 | 0.64 |
| 815892 | 3.69M | 0.716 | 811 | 0.53 | 0.03 | 0.004 | 0.047 | 0.47 | 20 | 0.79 |
| 817198 | 6.23M | 0.727 | 104 | 0.56 | 0.01 | 0.001 | 0.043 | 0.47 | 21 | 0.93 |
| 818505 | 8.55M | 0.745 | 199 | 0.52 | 0.02 | 0.004 | 0.054 | 0.24 | 27 | 0.97 |
| 819811 | 8.88M | 0.743 | 226 | 0.58 | 0.04 | 0.002 | 0.040 | 0.22 | 24 | 0.97 |
| 821118 | 9.21M | 0.750 | 209 | 0.59 | 0.04 | 0.005 | 0.052 | 0.24 | 25 | 0.97 |
| 822424 | 9.53M | 0.750 | 242 | 0.62 | 0.02 | 0.004 | 0.043 | 0.31 | 26 | 0.98 |
| 823731 | 9.86M | 0.746 | 219 | 0.61 | 0.03 | 0.009 | 0.068 | 0.21 | 23 | 0.98 |
| 825037 | 10.19M | 0.741 | 272 | 0.64 | 0.03 | 0.001 | 0.047 | 0.25 | 26 | 0.98 |
| 826344 | 10.51M | 0.746 | 308 | 0.63 | 0.04 | 0.002 | 0.051 | 0.28 | 30 | 1.00 |
| t82-swa | 7.46M | 0.755 | 178 | 0.64 | — | 0.002 | 0.058 | 0.28 | 26 | 0.96 |

**Findings.**
- The brake is present at every checkpoint, including the first (477k steps): own top-30 recovers
  52–64% of A1 vs 1–5% for random 30 units, while breaking <1% of C1. Its *functional size* does
  not grow over training. Note: run 1 started from a pretrained net (see D4.0), so "first
  checkpoint" is not "from scratch"; D4 cannot see the brake's first appearance.
- Its *unit identity* consolidates slowly: overlap with the final top-30 rises 14 → 30, and the
  activation correlation of the final brake units with the same index rises 0.45 → 0.97 (best match
  is the same index from 6.2M on). The function exists before its final carrier units settle.
- Its *trigger* gets less sacrifice-specific: mean z on sacrifice-target squares falls 0.67 → ~0.25,
  mostly between 3.7M and 8.5M.
- #817198 (6.2M) is an outlier: the penultimate-layer lens collapses (solve 0.08), so A1 (penultimate
  right, final wrong) shrinks to 104. A1 counts at that checkpoint measure the lens, not forgetting.
- A1 shrinks 819 → ~200–300 as the network strengthens (solve1 0.63 → 0.75).

## D4.2 Does the brake's knowledge track training? (`step_31b` in `run_d4_1.py`, `analyze_d4.py`, `analyze_d4_2_own.py`)

Exp 31b candidate sets rebuilt exactly (fen match 1.0000) with D1's Stockfish labels; each
checkpoint scored with its own top-30 brake (brake = log-prob gain of the move when the brake is
zeroed). **Pipeline check** (`run_d4_2_check.py`): on D1's net with D1's brake this code gives game
AUC 0.826 [0.803, 0.847], matching D1's Exp 31b 0.83.

AUC for flagging unsound sacrifices, on the candidates each checkpoint itself takes seriously
(own p_off ≥ 2%; `results/d4_2_auc_own.csv`; the full-set version in `d4_2_auc.csv` is the same shape):

| ckpt | steps | brake, games [95% CI] | value, games | brake, hard puzzles | value, hard puzzles |
|---|---|---|---|---|---|
| 811972 | 0.48M | **0.775** [0.748, 0.800] | 0.646 | 0.401 | 0.906 |
| 813279 | 1.29M | 0.785 [0.759, 0.811] | 0.626 | 0.434 | 0.921 |
| 814585 | 2.14M | 0.755 [0.728, 0.784] | 0.636 | 0.475 | 0.925 |
| 815892 | 3.69M | 0.782 [0.754, 0.806] | 0.648 | 0.459 | 0.931 |
| 817198 | 6.23M | 0.736 [0.707, 0.764] | 0.646 | 0.491 | 0.935 |
| 818505 | 8.55M | **0.611** [0.577, 0.646] | 0.642 | 0.535 | 0.935 |
| 819811 | 8.88M | 0.610 [0.572, 0.647] | 0.648 | 0.526 | 0.936 |
| 821118 | 9.21M | 0.653 [0.619, 0.688] | 0.647 | 0.586 | 0.935 |
| 822424 | 9.53M | 0.676 [0.643, 0.709] | 0.658 | 0.515 | 0.936 |
| 823731 | 9.86M | 0.629 [0.596, 0.664] | 0.647 | 0.531 | 0.938 |
| 825037 | 10.19M | 0.645 [0.609, 0.678] | 0.656 | 0.494 | 0.940 |
| 826344 | 10.51M | 0.717 [0.688, 0.745] | 0.656 | 0.571 | 0.940 |
| t82-swa | 7.46M | 0.656 [0.623, 0.689] | 0.655 | 0.559 | 0.938 |
| *D1 net (lc0-original)* | 5.23M | *0.826 [0.803, 0.847]* | *0.672* | *0.535* | *0.947* |

**Findings vs the plan's predictions.**
- "Game AUC rises as the brake forms": **not supported.** The brake is already a good unsound-sacrifice
  detector at 477k (0.78) and gets *worse* in mid-run (0.61 at 8.5–8.9M, CIs disjoint from the early
  ones), partly recovering to 0.72 by the end. Spearman vs steps ρ = −0.64 (p = 0.026, n = 12).
- Across checkpoints the game AUC tracks how sacrifice-specific the brake's trigger is (z on sac
  squares, ρ = +0.89, p = 0.0001), not its functional size (A1 recovered, ρ = −0.20, p = 0.54).
- "Puzzle AUC stays near 0.5": supported (0.40–0.59; it drifts up slightly, from below chance to just
  above).
- "Value puzzle AUC rises separately": supported but small (0.906 → 0.940), monotone; value game AUC
  flat (~0.65).
- The D1 network (different lineage) has a more sacrifice-selective brake (0.83) than any run-1
  checkpoint.

Caveat: the candidate moves were chosen by D1's net; restricting to each checkpoint's own p_off ≥ 2%
keeps 75–85% of game candidates and gives the same curve.

## D4.3 Does the brake follow the self-play base rate? (`run_d4_3.py`)

Local self-play (the plan's fallback; the run's real training tars are ~1.1 GB/hour and start only at
2024-04): 500 games per checkpoint, 1-node policy, temperature 0.9 for the first 30 plies then 0.3;
every played sacrifice (Exp 31 definition) checked with Stockfish depth 12 (works = loss ≤ 50 cp).
`results/d4_3_summary.csv`, `d4_3_merged.csv`, `d4_3_corr.csv`.

- Played sacrifices per checkpoint: 833–906; their success rate is 0.75–0.81 and flat across
  training (ρ with steps = 0.12, p = 0.71). Policy mass on sacrifice moves is ~3.7% throughout.
- No correlation with brake strength or selectivity: success rate vs A1 recovered ρ = −0.27, vs brake
  gap −0.11, vs game brake AUC −0.32 (all p > 0.28, n = 12).
- **Verdict:** H (brake strength follows the self-play base rate) is not supported, but this is a
  weak test: with a 1-node policy the network plays the sacrifices it already allows, and the base
  rate barely varies, so there is little to correlate with. The real run's search-based games would
  be the proper measure (data exist, see D4.0; not downloaded within the 15 GB budget).

## D4.4 Forming order (`run_d4_4.py`)

Gradient version of Exp 10–12 on run1_811972 (early), 819811 (middle), 826344 (late) and t82-swa:
FFN13 drivers = units whose activation × gradient most increases the brake readout at t1 on A1;
support = direct support of the correct move with the brake zeroed. Trigger profile = mean z on
1,000 CCRL positions by square category. `results/d4_4_summary.csv`, `d4_4_units.csv`.

| ckpt | top-10 driver share | drivers ∩ top-10 supporters | drivers: sac − quiet z | brake: sac − quiet z | A1 rec. |
|---|---|---|---|---|---|
| 811972 (0.48M) | 0.15 | 3 | 0.68 | 0.69 | 0.57 |
| 819811 (8.9M) | 0.20 | 2 | 0.23 | 0.23 | 0.58 |
| 826344 (10.5M) | 0.20 | 2 | 0.17 | 0.28 | 0.63 |
| t82-swa (7.5M) | 0.21 | 2 | 0.18 | 0.26 | 0.64 |

**Finding: order not resolvable on this run.** Both the FFN13 driver population and the FFN14 brake
are already present and sacrifice/capture-selective at the first checkpoint, and their selectivity
falls together (0.68 → ~0.2) later in training. Drivers become more concentrated (top-10 share
0.15 → 0.20) and stay mostly distinct from direct supporters of the correct move (2–3 of 10). Since
run 1 starts from a pretrained net, the formation order would need a from-scratch run (e.g. run 3
`test90`, D4.0 caveat 1).

## D4.5 Can fine-tuning move the brake? (`run_d4_5.py`, `analyze_d4_5.py`, `plot_d4_5.py`)

Base = the D1 network (lc0-original). Two fine-tunes, policy cross-entropy only, all float weights
trainable, Adam lr 1e-5, batch 32, 2,000 steps (`d4_train.make_trainable`):
- **puzzle:** 14,000 Lichess puzzles (history-bearing pool, excluding the Exp 30 12k, the Exp 31b 6k and
  the 10k set), target = first solution move, weight 2 for the 5,717 sacrifice targets; 6,000 held out.
  Leakage check: 1 of the Exp 30 12k start FENs and 0 source games are shared with the training set.
- **control:** 20,000 CCRL positions (seed 3), target = the engine's played move.
Train loss: puzzle 2.7 → 0.002 (memorised); control 1.39 → 0.70. Both trained stably.
`results/d4_5_summary.csv`, `results/d4_5_stats.csv`, `results/d4_5/`, `figs/d4_5_finetune.png`.

| | base | puzzle-FT | control-FT |
|---|---|---|---|
| solve, 10k set | 0.915 | **0.960** (Δ +0.045, McNemar p < 1e-5) | 0.862 (Δ −0.053, p < 1e-6) |
| solve, 6k held-out puzzles | 0.700 | **0.973** (Δ +0.273, p < 1e-90) | 0.541 (Δ −0.159, p < 1e-30) |
| solve, Exp 30 12k | 0.732 | 0.983 | 0.677 |
| A1 (forgotten, of 12k) | 1,397 | 71 | 726 |
| D1 brake units: A1 recovered / C1 broken | 0.72 / 0.000 | 0.22 / 0.001 | 0.66 / 0.002 |
| re-ranked top-30 overlap with D1 brake | 30 | **4** | 19 |
| D1 brake units, game AUC [95% CI] | **0.83** [0.81, 0.85] | 0.70 [0.67, 0.73] | 0.73 [0.70, 0.75] |
| D1 brake units, puzzle AUC | 0.52 [0.49, 0.54] | **0.94** [0.92, 0.95] | 0.63 [0.61, 0.64] |
| re-ranked brake, game AUC | 0.83 | **0.50** [0.47, 0.53] | 0.74 [0.71, 0.76] |
| re-ranked brake, puzzle AUC | 0.52 | 0.77 [0.75, 0.80] | 0.59 [0.57, 0.61] |
| value head: game / puzzle AUC | 0.67 / 0.95 | 0.72 / 0.92 | 0.65 / 0.95 |
| CCRL: top-1 changed vs base / SF d16 cost | — | 34.9% / **28.7 cp per position** | 30.9% / 3.9 cp |

McNemar p-values are upper bounds: per-puzzle predictions were not saved, and for a net difference
n·|Δ| the McNemar χ² is at least n·Δ² (attained when every puzzle is discordant).

**Findings vs the plan's predictions.**
- "Puzzle data weakens the brake's push on sound sacrifices": **supported.** Forgotten puzzles fall
  1,397 → 71, the D1 brake units recover only 22% of the remaining A1, and the re-ranked brake shares 4
  of 30 units with the original.
- "Its puzzle AUC may move above 0.5": **supported, strongly.** The same 30 units now flag unsound
  puzzle candidates at AUC 0.94, as well as the value head. The units are repurposed, not silenced.
- "Game AUC drops, normal play gets worse": **supported.** The brake's game AUC falls 0.83 → 0.70
  (same units) / 0.50 (re-ranked), and normal-play moves cost 28.7 cp per CCRL position, about 7× the
  control's 3.9 cp.
- The control shows that fine-tuning alone also degrades the brake (game AUC 0.73) and puzzle solving
  (held-out −16 pp), but it does not move the brake's puzzle AUC much (0.63) and costs far less in
  normal play. The puzzle-specific effects are the reversal of puzzle AUC (0.52 → 0.94) and the 7×
  normal-play cost.
- Reading: the brake's selectivity is set by the training distribution. 2,000 steps of puzzle data,
  where sacrifices nearly always work, turn the "sacrifices usually fail" prior into a "puzzle
  sacrifices work" detector and the network starts making speculative moves in normal play.

Caveats: one seed per condition; 2,000 steps memorise the 14k puzzles (loss 0.002), so this is a
strong push, not a gentle one; the control's targets (CCRL engine moves) also pull the net away from
its own policy (31% changed moves), so it is a "same amount of fine-tuning" control rather than a
null one.

---------------------------------------------------------------------------------------------------

## D4 verdict

- **Gate:** PASS with caveats (D4.0): 12 checkpoints of Lc0 run 1 (`test80`), but the run starts from
  a pretrained net, so it shows the brake's *development*, not its first appearance; the D1 network is
  from a different lineage.
- **When does it form?** Before 477k steps of run 1, and present at every checkpoint with about the
  same functional size. Its unit identity keeps consolidating to the end (D4.1). The FFN13 drivers and
  the brake are both already there, so their order is not resolvable here (D4.4).
- **Does its knowledge track training?** Not upwards: its game AUC is highest early (0.78) and falls
  mid-run (0.61), tracking how sacrifice-specific its trigger is (ρ = 0.89), and partly recovers
  (D4.2). It is never a puzzle-soundness detector (0.40–0.59), while the value head is (0.91 → 0.94).
- **Is it learned from data statistics?** Self-play base rates are flat and uncorrelated (D4.3, weak
  test). The causal test is clear: fine-tuning on puzzle data rewrites it, flipping its puzzle AUC
  from 0.52 to 0.94 and costing 29 cp per position in normal play (D4.5). That fits "a learned prior
  set by the training distribution".
- **Next if pursued:** from-scratch run 3 (`test90`) for first appearance; the run's real self-play
  data for D4.3; D4.5 with several seeds, smaller LR/steps and a dose curve (fraction of puzzle data).

---------------------------------------------------------------------------------------------------

## D4.5b — seeds and dose curve for the fine-tuning test (2026-12-09)

Scripts: `run_d4_5b.py` (one fine-tune per process via `logs/run_d4_5b_loop.sh`, because GPU memory
leaked across fine-tunes in one process), `analyze_d4_5b.py`. Same recipe as D4.5 (Adam 1e-5,
batch 32, 2,000 steps, D1 net `lc0-original`). Training set: 20k positions, a fraction f of them
puzzles (the D4.5 training puzzles) and the rest CCRL; f = 1.0 is all 14k puzzles (= the D4.5 puzzle
run), f = 0.0 is 20k CCRL (= the D4.5 control). Seeds 0, 1, 2 per f. Brake = the D1 top-30 FFN14 units
(fixed, not re-ranked). Results: `results/d4_5b_runs.csv` (per run), `d4_5b_byfrac.csv` (mean/SD),
`d4_5b_auc.csv` (bootstrap CIs), `d4_5b_mcnemar.csv` (exact paired McNemar from per-puzzle arrays).
Figure: `figs/d4_5b_dose.png`. The base and f = 0 / f = 1 seed-0 runs reproduce D4.5.

Mean (SD over 3 seeds):

| f | brake game AUC | brake puzzle AUC | value game AUC | held-out solve (6k) | 10k solve | CCRL changed | CCRL cost cp/pos |
|---|---|---|---|---|---|---|---|
| base | 0.828 | 0.517 | 0.672 | 0.700 | 0.915 | 0 | 0 |
| 0.0 | 0.734 (0.008) | 0.641 (0.021) | 0.657 | 0.554 (0.024) | 0.865 (0.007) | 0.31 | 4.5 (1.0) |
| 0.1 | 0.759 (0.002) | 0.929 (0.003) | 0.685 | 0.907 (0.003) | 0.932 (0.001) | 0.30 | 5.5 (0.5) |
| 0.3 | 0.757 (0.006) | 0.940 (0.003) | 0.690 | 0.940 (0.004) | 0.944 (0.003) | 0.29 | 6.5 (1.0) |
| 1.0 | 0.693 (0.010) | 0.939 (0.003) | 0.718 | 0.972 (0.001) | 0.958 (0.002) | 0.36 | 33.3 (3.0) |

Bootstrap 95% CI half-widths per run: about ±0.026 for game AUCs and ±0.014 for puzzle AUCs, so seed
spread (SD ≤ 0.02) is smaller than within-run sampling error. Every solve-rate comparison, both against
base and between adjacent doses at the same seed, is significant by exact McNemar (largest
p = 4.9e-6: 10k set, f 0.3 → 1.0, seed 1).

Findings:
- **Seeds:** D4.5's single-seed result holds; the three seeds agree to within 0.01–0.02 on every
  metric.
- **The brake's puzzle reversal saturates at a small dose.** 10% puzzles (2k of 20k) already moves
  its puzzle AUC 0.52 → 0.93 (f = 1.0: 0.94). Held-out solving 0.70 → 0.91 at f = 0.1, 0.94 at 0.3, 0.97 at
  1.0.
- **Its game AUC drop has two parts.** Fine-tuning at all (CCRL only) costs about 0.09 (0.83 → 0.73).
  Mixing puzzles in does not hurt further and slightly helps (0.76 at f = 0.1–0.3). Only puzzle-only
  training (f = 1.0) takes it lower (0.69). So the D4.5 drop to 0.70 is mostly generic drift plus the
  absence of normal-play data, not the puzzles themselves.
- **The normal-play cost is a threshold effect of removing CCRL, not of adding puzzles.** f ≤ 0.3 costs
  4.5–6.5 cp per position (the same scale as the CCRL-only control); f = 1.0 costs 33 cp. A 30% mix
  gets most of the puzzle gain (held-out 0.94 vs 0.97) at a fifth of the cost.
- The value head's game AUC rises steadily with f (0.66 → 0.72) while its puzzle AUC falls only at
  f = 1.0 (0.95 → 0.92).

Reading: the brake's sacrifice prior is very cheap to rewrite. A few thousand puzzle positions inside
a mostly normal-play mix flip it into a puzzle-soundness detector, while normal-play quality stays at
the control's level. That makes the D4.5 conclusion ("set by the training distribution") stronger and
shows the 29 cp cost in D4.5 came from dropping normal-play data, not from the brake rewrite itself.

Caveats: one learning rate and step count; f = 1.0 has 14k rather than 20k examples; the CCRL-only
control's own drift (held-out 0.70 → 0.55) means "base" and "f = 0" are different baselines. Cost uses
Stockfish depth 16 on the 20k CCRL evaluation positions, clipped at ±1000 cp.

Housekeeping (2026-12-09): the disk was full (it also killed the first D4.5b final pass at `to_csv`;
rerun cleanly). Regenerable caches were deleted: `nets/run1/*.pb.gz` (download again with
`fetch_d4.py`), `results/acts/`, D3 `acts_*.pt` and `d3_corr.pt`, D5 `d5_resid_*.pt`, D1
`exp14_pz_means*.pt`. Scripts that use them will rebuild them if rerun.

---------------------------------------------------------------------------------------------------

## D4.6 — first appearance in a from-scratch run: Lc0 run 3 (`test90`) (2026-12-09)

Scripts: `run_d4_6_gate.py`, `run_d4_6.py` (imports `run_d4_1` unchanged; results in `results/d4_6/`),
`analyze_d4_6.py`. Outputs: `results/d4_6/gate.csv`, `results/d4_6_table.csv`, `d4_6_identity.csv`,
`d4_6_auc.csv`, figure `figs/d4_6_scratch.png`. 15 nets downloaded (5.1 GB).

### Gate: run 3 is a re-initialisation

| net | weight corr with #900000 (median) | weight norm ratio | solve (2k) | penultimate lens | nA |
|---|---|---|---|---|---|
| #900000 (pretrained, 6.15M steps) | 1 | 1 | 0.900 | 0.060 | 8 |
| #900015 | −0.0001 | 0.13 | 0.073 | 0.075 | 10 |
| #900434 | −0.0001 | 0.22 | 0.399 | 0.278 | 137 |

Chance (a random legal move) is 0.032. From #900015 the weights are unrelated to #900000 (min
encoder-tensor corr −0.05) and much smaller, so the run restarts from random init; the listing's
Elo column (0 → −4,100 → −262) is relative to the pretrained net. All run 3 nets are BT4 15x1024,
32 heads, mish FFN with 1,536 units; they convert and load with `d4_common` unchanged. No step count
is stored after #900000, so "time" is the net number. Run 3 ends far from mature: final solve 0.40
on the 12k hard pool vs 0.90 for the pretrained net.

### Per checkpoint (Exp 30 on 12k hard-pool puzzles, own top-30 FFN14 units)

| net | Elo | solve | lens | nA | A1 rec. top-30 [95% CI] | random-30 | t1 enrich. | z sac / cap / quiet | identity corr with final | game AUC | puzzle AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 900000* | 0 | 0.90 | 0.06 | 48 | 0.38 [0.21, 0.57] | 0.01 | 3.25 | 0.19 / 0.33 / 0.06 | — | 0.76 | 0.74 |
| 900015 | −4106 | 0.08 | 0.08 | 51 | 0.04 [0.01, 0.19] | 0.00 | 0.93 | −0.04 / 0.10 / 0.01 | 0.12 | 0.54 | 0.50 |
| 900060 | −3781 | 0.13 | 0.08 | 366 | 0.04 [0.02, 0.08] | 0.00 | 0.92 | −0.01 / 0.06 / −0.01 | 0.24 | 0.43 | 0.56 |
| 900105 | −4288 | 0.12 | 0.11 | 82 | 0.15 [0.07, 0.28] | 0.00 | 1.01 | −0.01 / 0.28 / 0.01 | 0.15 | 0.51 | 0.49 |
| 900135 | −4050 | 0.26 | 0.25 | 414 | 0.32 [0.26, 0.39] | 0.02 | 1.02 | 0.16 / −0.01 / −0.07 | 0.26 | 0.49 | 0.46 |
| 900150 | −3569 | 0.29 | 0.29 | 100 | 0.24 [0.14, 0.37] | 0.03 | 1.02 | 0.07 / 0.15 / −0.01 | 0.15 | **0.67** | 0.42 |
| 900165 | −3264 | 0.27 | 0.25 | 141 | 0.44 [0.33, 0.55] | 0.04 | 0.98 | 0.05 / 0.04 / 0.02 | 0.19 | **0.72** | 0.38 |
| 900180 | −2721 | 0.20 | 0.21 | 285 | 0.27 [0.20, 0.34] | 0.01 | 1.10 | 0.36 / 0.43 / −0.04 | 0.24 | **0.69** | 0.37 |
| 900200 | −2383 | 0.15 | 0.19 | 628 | 0.12 [0.09, 0.17] | 0.01 | 1.11 | 0.57 / 0.58 / −0.16 | 0.27 | 0.64 | 0.31 |
| 900225 | −2212 | 0.12 | 0.18 | 740 | 0.11 [0.08, 0.14] | 0.01 | 1.54 | 0.75 / 0.73 / −0.28 | 0.30 | 0.50 | 0.37 |
| 900255 | −966 | 0.12 | 0.19 | 1198 | 0.11 [0.09, 0.14] | 0.01 | **3.33** | **1.16** / 0.30 / −0.21 | 0.43 | 0.49 | 0.37 |
| 900285 | −783 | 0.13 | 0.16 | 846 | 0.12 [0.09, 0.16] | 0.02 | 3.37 | 0.86 / 0.26 / −0.08 | 0.60 | 0.54 | 0.44 |
| 900320 | −475 | 0.28 | 0.20 | 861 | 0.21 [0.17, 0.25] | 0.02 | 3.49 | 0.90 / 0.36 / 0.00 | 0.74 | 0.58 | 0.38 |
| 900370 | −379 | 0.29 | 0.20 | 861 | 0.18 [0.15, 0.22] | 0.02 | 3.65 | 0.85 / 0.34 / −0.02 | 0.82 | 0.56 | 0.40 |
| 900434 | −262 | 0.40 | 0.27 | 787 | 0.21 [0.17, 0.25] | 0.02 | 3.72 | 0.93 / 0.41 / 0.00 | 1 | 0.54 | 0.39 |

\* pretrained reference, different weights. "A1 rec." is on the A1 evaluation half (Wilson CI);
top-30 beats random-30 by a one-sided binomial test at p < 0.001 for every net from #900060 on (#900015:
p = 0.64). "identity corr" is the mean best-match activation correlation of the final net's 30 brake
units on the 20k identity tokens. AUC CIs are about ±0.03 (game) and ±0.02 (puzzle).

### Findings: the brake forms in three stages

1. **Nothing at random init (#900015–#900105).** No unit set has a brake-like effect beyond what a
   near-random net gives (A1 recovery 0.04–0.15 with tiny A1 groups), no sacrifice trigger (z ≈ 0),
   no target-square localisation (t1 enrichment ≈ 1), game AUC 0.43–0.54.
2. **A generic "veto" stage (#900135–#900200).** Once play starts to improve (solve 0.08 → 0.29),
   a top-30 unit set suppresses lens-correct moves strongly (A1 recovery 0.24–0.44 vs random 0.01–0.04),
   and it already separates unsound from sound sacrifices in engine games (**game AUC 0.67–0.72**).
   But its effect is not localised on the target square (t1 enrichment ≈ 1.0–1.1) and its units are
   not the final ones (identity 0.15–0.27, overlap 0–4/30).
3. **The D1-type brake crystallises (#900225–#900285), then consolidates.** The trigger becomes
   sacrifice-selective (z_sac 0.75 → 1.16, quiet squares negative), the effect localises on the target
   square (t1 enrichment 1.5 → **3.3**, then 3.5–3.7, the range of run 1 and the D1 net: 3.3–5.9), and
   the final unit set appears and settles (identity 0.30 → 0.60 → 0.82 → 1; overlap 4 → 11 → 18 → 30).
   This coincides with an **over-braking dip**: A1 peaks (1,198 of 12k at #900255), first-move solve
   falls below the penultimate lens (0.12 vs 0.19), then output solving recovers (0.13 → 0.40) while the
   brake stays (A1 recovery 0.18–0.21).

Its knowledge does not improve with the mechanism: game AUC falls from 0.67–0.72 in the veto stage
to 0.49–0.58 once the localised brake forms, and puzzle AUC stays below 0.5 throughout (0.31–0.44:
it fires more on sound puzzle sacrifices than on unsound ones). The pretrained net (#900000) reaches
0.76 / 0.74, so these numbers keep improving with much more training. This matches D4.2: the brake's
game AUC tracks its trigger, not its mechanism.

Reading: from scratch the brake appears in about the first third of the run, after the net learns
basic play but before it is strong, and in two steps, a diffuse veto first and the sacrifice-selective,
target-square brake second. It is not present at initialisation, so it is learned. Its first form is a
better unsound-sacrifice detector in games than its mature form at this point in training.

Caveats: one run, one seed, and it stops at a weak net (solve 0.40; the pretrained BT4 is 0.90). No
step counts after #900000 (net number only; the games column has gaps). Near random play the A1 group
is small and partly chance disagreement between lens and output, so stage 1 numbers are noisy.
The lens is reliable here (lens ≈ output until #900180), unlike at #900000 (lens 0.06, nA 48),
whose numbers are only a rough reference. Run 3 is BT4 (1,536 FFN units, 32 heads), not the D1
ReLU² net; "brake" here means the D1 recipe applied to each net, not the same units.
