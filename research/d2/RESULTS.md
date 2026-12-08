# D2 results (append-only)

Network: the D1 net `lc0-original` (5.23M steps, ReLU² FFN; see D4 RESULTS for the provenance note) with the
D1 brake (Exp 2 top-30 FFN14 units). Value q is read from the WDL head's probabilities (W, D, L), *without*
the extra softmax that D1's `run_exp4.forward` / `run_exp31c` apply (found on 2026-12-09). That bug
squeezes q into ±0.36. Exp 31-type AUCs are unchanged by it (D2.3: value AUC 0.660 vs 0.660; D4.2: 0.651 vs
0.651), but D1 code that thresholds or adds q values (Exp 4 margins) should be rechecked.

## D2.3 Human-game Exp 31 (2026-12-09) — H2.3 supported, with a caveat

30,000 positions from the 44k human Lichess games (one per game, ply ≥ 10, excluding the puzzle
position and the 5 plies before it; seed 0). Exp 31 candidates with p_off ≥ 2%: **1,204** (690 sound, 514
unsound at depth 16, ≤ 50 cp). 312 of them were actually played by the human (263 sound, 49 unsound).
`results/d2_3_moves.csv`, `results/d2_3_auc.csv`. AUC for flagging unsound sacrifices, 95% bootstrap CI:

| subset | n (sound/unsound) | brake | policy without brake | clean policy | value |
|---|---|---|---|---|---|
| all human-game candidates | 690 / 514 | **0.850** [0.827, 0.870] | 0.850 [0.829, 0.870] | 0.874 [0.854, 0.893] | 0.660 [0.629, 0.690] |
| played by the human | 263 / 49 | **0.849** [0.783, 0.907] | 0.856 [0.801, 0.905] | 0.873 [0.819, 0.918] | 0.489 [0.390, 0.597] |
| not played | 427 / 465 | 0.814 [0.785, 0.839] | 0.812 | 0.842 | 0.668 |
| game rating < 1400 | 232 / 180 | 0.862 [0.825, 0.894] | 0.840 | 0.869 | 0.648 |
| 1400–1900 | 283 / 194 | 0.842 [0.804, 0.878] | 0.848 | 0.873 | 0.670 |
| ≥ 1900 | 175 / 140 | 0.844 [0.800, 0.883] | 0.864 | 0.879 | 0.662 |
| *D1 Exp 31b: CCRL engine games* | 551 / 454 | 0.833 [0.810, 0.856] | 0.733 | – | 0.630 |
| *D1 Exp 31b: hard puzzles* | 2534 / 573 | 0.497 [0.472, 0.523] | 0.887 | – | 0.931 |

- **The brake flags unsound sacrifices in human games as well as in engine games** (0.85 vs 0.83), and it
  does so on the sacrifices humans actually played (0.85, n = 312). On those, the value head is at chance
  (0.49), so the brake "knows human mistakes" that the value head misses.
- **Caveat: the brake is not uniquely informative here.** In human games the rest of the policy is as good
  (0.85) and the clean policy is better (0.87). In engine games the policy without the brake was much worse
  (0.73). Human unsound sacrifices are presumably easier to recognise (cruder blunders), so the whole policy
  sees them; the brake's *specific* contribution shows in engine games, where the unsound ones are subtle.
- The rating proxy (the game's puzzle rating) shows no trend.
- Only 1,204 supported candidates from 30k positions (vs 1,005 from 19.8k CCRL positions): human games have
  fewer sacrifices the network takes seriously.

## D2.4 Maia stretch (2026-12-09) — gate PASS, H2.4 not supported

**Gate.** Maia-1 1100/1500/1900 (`github.com/CSSLab/maia-chess`, `maia_weights/maia-*.pb.gz`; SE-ResNet 6×64,
classical 112-plane input, convolution policy) convert with lc0 0.33 `leela2onnx` and load in Lc0sight.
Validation: top-1 match with the human's next move on 2,000 human-game positions = 46.5% / 51.6% / 53.0%
(T82: 43.4%), in line with the published Maia accuracies. The pipeline is correct.

**Brake test** (`run_d2_4.py`, `results/d2_4_maia*.csv`). Units = the 64 channels of the last block output.
There is no logit lens, so the groups are F = first move failed and S = solved, on the Exp 30 12k sample. Rank
channels by attribution against T on F selection, then zero the top-k on all squares (or only at T's target
square). Mean over 3 random sets for the control:

| Maia | first-move solve | top-4 attribution share | F recovered top-2 / top-4 / top-8 | random-k | S broken top-4 (random) | t1-only top-4: F rec. |
|---|---|---|---|---|---|---|
| 1100 | 0.181 | 0.45 | 0.136 / 0.166 / 0.207 | 0.03 / 0.06 / 0.09 | 0.31 (0.35) | 0.009 |
| 1500 | 0.150 | 0.35 | 0.084 / 0.103 / 0.169 | 0.03 / 0.03 / 0.06 | 0.28 (0.22) | 0.013 |
| 1900 | 0.118 | 0.29 | 0.059 / 0.096 / 0.142 | 0.02 / 0.03 / 0.05 | 0.21 (0.23) | 0.009 |

- **No Leela-like brake.** The top channels recover more failures than random ones, but they break solved
  puzzles as often as random channels do (20–30%). They are generic channels, not a selective override.
  Zeroing them only at the solution's target square does nothing (≤ 1.3%), so the effect is not
  square-local.
- There is a monotone trend with imitated skill in concentration (attribution share 0.45 → 0.35 → 0.29;
  top-2 recovery 13.6% → 8.4% → 5.9%). Without selectivity, this is not evidence for H2.4.
- Brake on T (t1-only, top-4) vs puzzle rating: Spearman ρ = 0.00 / 0.03 / 0.04, against ρ = −0.25 / −0.24 /
  −0.17 for Maia's log p(T).
- Side observation: on this hard pool, *lower*-level Maia solves more first moves (18% vs 12%), presumably
  because weaker players more often play the forcing capture/check that hard-pool puzzles start with.
- Verdict: the channel definition differs (CNN channels are not FFN neurons on square tokens), so this is
  a weak test. Maia-3 (transformer) would be the proper follow-up; it is noted as future work.

## D2.1 Feature table (2026-12-09)

`run_d2_1.py` → `results/d2_puzzle_features.pkl` (44,026 puzzles × 70 columns: Lichess metadata, board features,
Leela policy/value/lens, brake on T, controls, FFN13 driver/supporter sums, Exp 24 projections, Stockfish
profile). Network pass 29 min, Stockfish 70 min.
- **Deviation from the plan:** Stockfish depth profile capped at depth 16 (not 20), with multipv 2. The
  plan's depth 20 would have taken about 4 h on the shared CPU. `first_depth_T` = first depth whose best move
  is T; `stable_depth_T` = depth from which it stays T.
- **Sanity check (passes):** mean brake on T is 0.859 for D1-forgotten puzzles and 0.082 for D1-solved
  puzzles (A > C ordering reproduced).

## D2.2 Does the brake predict human difficulty? (2026-12-09) — H2.1 weak, H2.2 not supported

Held-out (50% of puzzles, split by PuzzleId) R² for Lichess rating, weights 1/RD²:

| model | ridge R² | GBT R² |
|---|---|---|
| M0 board / puzzle | 0.373 | 0.470 |
| M1 + Stockfish depth | 0.414 | 0.497 |
| M2 + Leela policy / value / lens | 0.480 | 0.549 |
| **M3 = M2 + brake (brake_T, brake_act_t1)** | 0.484 | 0.551 |
| M4 = M3 + FFN13 drivers / supporters | 0.495 | 0.555 |

ΔR² with 1,000-sample bootstrap CI (`results/d2_2_delta.csv`):

| added to M2 | ridge | GBT |
|---|---|---|
| **brake** | **+0.0041 [0.0027, 0.0054]** | **+0.0022 [0.0003, 0.0042]** |
| 30 random FFN14 units on T (control) | +0.0016 [0.0009, 0.0023] | −0.0015 [−0.0034, 0.0003] |
| brake on a random legal move (control) | +0.0004 [0.0000, 0.0007] | −0.0008 [−0.0023, 0.0005] |
| Exp 24 projections (outcome-derived) | +0.0055 [0.0041, 0.0069] | +0.0050 [0.0025, 0.0073] |
| drivers / supporters, on top of M3 | +0.0115 [0.0099, 0.0132] | +0.0045 [0.0021, 0.0071] |

- **H2.1 is weak.** The brake adds a real but tiny amount: its CI excludes 0 in both models and it beats
  both controls. It is far below the 0.01 success bar. The formal stop rule (ΔR² < 0.005 *with a CI that
  includes 0*) is not triggered, since both CIs exclude 0, but the practical answer is that the brake
  is not a useful predictor of human difficulty once Leela's policy and value are known. Most of what it
  carries is already in log p(T).
- It is a property of the solution, not the position: the same units measured on a random legal move add
  nothing.
- **H2.2 not supported:** by theme (ridge), ΔR² is sacrifice +0.0033 [0.0010, 0.0055], non-sacrifice
  +0.0051 [0.0032, 0.0065], fork +0.0066, endgame +0.0044, mate +0.0037. The effect is not concentrated in
  sacrifices (`results/d2_2_theme.csv`).
- **Direction** (`figs/d2_rating_vs_brake.png`, `results/d2_2_partial.csv`): raw rating rises with brake
  strength (decile means about 1,390 → 1,790 for non-sacrifice puzzles), but that is explained by M2.
  *Beyond* M2, the top brake decile is rated lower than predicted (residual −97 ± 48 for non-sacrifice
  puzzles, −23 ± 12 for sacrifices). Puzzles whose solution the brake strongly suppresses are slightly
  *easier* for humans than Leela's own policy would suggest. That fits the brake encoding an engine prior
  ("unsound-looking forcing move") that humans do not share.
- FFN13 drivers / supporters add more than the brake (+0.011 ridge). They are T-specific network
  quantities too, so the policy and value features do not capture everything the network knows about
  difficulty.
- Secondary targets (log NbPlays, Popularity): no gain from the brake (all |ΔR²| < 0.003, CIs include 0 or
  negative).
