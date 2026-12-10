# D7 results (append-only)

Follow-ups after paper v0.3 (commit 6a758e7). D7.1: does search recover what the brake forgets (real Lc0, edited
weights)? D7.2: is the brake human-like?

Brake-off networks: `brake_net.py` zeroes the top-30 FFN14 brake units in the weights (second FFN matrix,
stored FLOAT32). Checked against the hooked model (E.Off) on 256 puzzle positions: max policy-logit difference
1.7e-3 (lc0-original; its ONNX comes from an older converter) and 2.5e-5 (t82-swa). Random control: 30 units
drawn outside the top-100 ranking (seed 0). Networks are git-ignored and are rebuilt by `python brake_net.py`.

## D7.2 Is the brake human-like? (2026-12-10, `run_d7_2_human.py`, `analyze_d7_2.py`)

15,000 puzzles (10k set and D5 fresh set), first solution move, CPU. pressure = log p(solution | brake off) -
log p(solution | brake on). Groups by final top-1: solved / brake-forgot (brake-off right) / other-fail.
Maia 1100/1500/1900 (CSSLab release v1.0, lc0 eigen backend, 1 node): probability that a human of that
rating plays the solution in a game. Lichess rating: puzzle-solver difficulty. 95% bootstrap CIs over
puzzles. Controls in T2/T4: z(log p brake-off), solution length, log #legal moves, set.

| test | lc0-original | t82-swa-7464000 |
|---|---|---|
| T1 Spearman(pressure, Lichess rating) | +0.24 [0.22, 0.26] | +0.23 [0.21, 0.24] |
| T2 same, with controls (std. coef.) | -0.01 [-0.03, 0.01] | -0.04 [-0.06, -0.03] |
| T3 rating gap brake-forgot - solved, adjusted | +91 [58, 123] pts | +34 [-5, 72] pts |
| T4 Spearman(pressure, log P_maia1500(sol)) | -0.55 [-0.56, -0.54] | -0.27 [-0.28, -0.25] |
| T4 same, with controls (std. coef.) | -0.25 [-0.27, -0.24] | -0.17 [-0.19, -0.15] |

(Maia 1100 and 1900 give the same picture: partial coefficients -0.23 to -0.25 for lc0-original, -0.15 to -0.16 for t82.)

| group (lc0-original) | n | Lichess rating | Maia-1500 top-1 | Maia-1500 P(sol) |
|---|---|---|---|---|
| solved | 12,845 | 1417 | 0.52 | 0.34 |
| brake-forgot | 1,093 | 1737 | 0.11 | 0.09 |
| other-fail | 1,062 | 1986 | 0.16 | 0.13 |

t82-swa: solved 1423 / 0.52; brake-forgot (n=502) 1699 / 0.15; other-fail (n=1558) 1889 / 0.13.

Themes, brake-forgot vs solved (selected on one half of puzzle ids at Fisher p<0.01; odds ratios on the held-out half):
- lc0-original: sacrifice 6.3, mateIn4 6.1, attraction 5.5, mateIn3 4.2, kingsideAttack 2.7, mate 1.9, long 1.8.
  Depleted: hangingPiece 0.10, pawnEndgame 0.18, backRankMate 0.41, short 0.48, endgame 0.60, fork 0.63.
- t82-swa: sacrifice 5.7, mateIn3 5.6, attraction 3.9, kingsideAttack 2.4, mate 2.4, long 1.7; short 0.51.

Reading:
- The brake pushes hardest on moves that humans would not play in a game. Maia's probability for the solution
  falls with brake pressure on both networks, and this holds after controlling for how likely the network finds
  the move without the brake. On lc0-original, brake-forgotten moves are rarer for Maia (top-1 11%) than the
  moves in puzzles the network fails for other reasons (16%), although those puzzles are rated 250 points
  harder. Brake-forgotten moves are game-unusual rather than merely hard.
- Puzzle rating (how hard solvers find it when they know a tactic exists) is only weakly tied to the brake.
  The raw correlation (+0.23) disappears with controls. Brake-forgotten puzzles are rated higher than solved ones
  after adjustment on lc0-original (+91 points); on t82 the CI includes 0.
- The forgotten puzzles are sacrifices, attraction and long mating attacks, the moves that rarely work in real
  games. Simple captures of hanging pieces and short tactics are almost never forgotten. This matches D6.1: the
  brake judges well on game positions and is at chance on puzzles. It encodes how unusual a move is in play,
  as human play does, not how hard the puzzle is.
- Caveat: Maia is trained on human games; sacrifices are rare in both human and engine games, so "human-like"
  here means "shares the game-statistics prior", not that the networks learned from humans.

## D7.1 — Does search recover what the brake forgets? (real Lc0, edited weights)

Setup: Lc0 0.33-dev (CUDA fp16), brake-off = top-30 FFN14 units zeroed in dense2 (verified vs hooked model, max err ≤1.7e-3);
control = 30 random units from rank[100:] (seed 0). Puzzles: 1-node on all 15k, then 16/64/256/1024 nodes on a random
subset (1000 from the 10k set, 1500 fresh) plus every puzzle failed by any variant. Paired McNemar exact, bootstrap 95% CIs.
Matches: 200 CCRL starts (SF d12 |eval|≤80), colour-swapped, 400 games (200 for rand@256), adjudication at 200 plies by SF d14.
Script `run_d7_1_search.py`, analysis `analyze_d7_1.py`, log `logs/d7_1.log`, figure `figs/d7_1_nodes.png`.

### Puzzle full-line solve rate, fresh 1500 (brake-off minus original; fixed/broken; McNemar p)

| nodes | lc0-original orig → brake-off | gain | t82-swa orig → brake-off | gain |
|---|---|---|---|---|
| 1 | 0.727 → 0.887 | +0.159 (239/0, p<1e-3) | 0.748 → 0.810 | +0.062 (98/5, p<1e-3) |
| 16 | 0.919 → 0.963 | +0.044 (67/1, p<1e-3) | 0.918 → 0.951 | +0.033 (51/1, p<1e-3) |
| 64 | 0.971 → 0.988 | +0.017 (25/0, p<1e-3) | 0.971 → 0.983 | +0.012 (19/1, p<1e-3) |
| 256 | 0.991 → 0.995 | +0.004 (7/1, p=0.07) | 0.991 → 0.994 | +0.003 (5/1, p=0.22) |
| 1024 | 0.999 → 0.998 | −0.001 | 0.999 → 0.999 | +0.001 |

Random-30 control: ≤ +0.03 at 1 node (lc0-original fresh), ≈0 elsewhere. On the 10k set (mostly solved at 1 node) brake-off gains +0.035 (lc0) / +0.011 (t82) at 1 node, nothing significant from 16 nodes.

Recovery by the original net with search: puzzles the brake makes it forget (fresh) are solved at 16 nodes 90% (lc0) / 96% (t82) and 100% at 64;
puzzles it fails for other reasons are solved 43% / 58% at 16 nodes and 92% / 95% at 256.

### Matches, brake-off (or rand30) vs original

| net | variant | nodes | W/D/L | Elo [95% CI] |
|---|---|---|---|---|
| lc0-original | brake-off | 1 | 116/144/140 | −21 [−49, +6] |
| lc0-original | brake-off | 32 | 75/262/63 | +10 [−9, +30] |
| lc0-original | brake-off | 256 | 40/318/42 | −2 [−16, +10] |
| lc0-original | rand30 | 1 | 113/169/118 | −4 [−26, +17] |
| lc0-original | rand30 | 256 | 19/162/19 | 0 [−19, +19] |
| t82-swa | brake-off | 1 | 102/185/113 | −10 [−32, +13] |
| t82-swa | brake-off | 32 | 78/250/72 | +5 [−13, +23] |
| t82-swa | brake-off | 256 | 45/320/35 | +9 [−4, +22] |
| t82-swa | rand30 | 1 | 110/186/104 | +5 [−10, +21] |
| t82-swa | rand30 | 256 | 18/166/16 | +3 [−10, +19] |

### Reading
The brake's puzzle cost is large without search (+16 / +6 points when removed) and is mostly recovered by modest search:
the forgotten puzzles are easy for search (all solved by 64 nodes), easier than the other failures. In games, removing the
brake is never significantly better or worse at any budget (all CIs include 0; point estimate −21 Elo at 1 node on lc0-original).
So the brake buys no measurable game strength at these budgets and costs none either; its cost is confined to unusual tactical
positions, which search repairs. Consistent with D6.4 (gate) and D7.2 (game-statistics prior). Caveat: 400 games resolve only ~±25 Elo.

### D7.1 reading — correction (2026-12-10)
"Removing it costs none" overstates the 1-node column. At 1 node the brake-off point estimate is negative on both networks
(−21 [−49, +6] lc0-original; −10 [−32, +13] t82-swa) while both random-30 controls sit near zero (−4, +5). This matches
Exp 3's ~50 cp loss on changed normal-game moves; 400 games cannot separate a ~10–20 Elo penalty from zero.
Corrected framing: at 1 node, point estimates are negative on both networks, consistent with Exp 3's centipawn cost, but the
test is underpowered to confirm a ~15 Elo effect. Under search (32–256 nodes), MCTS solves 100% of brake-forgotten puzzles by
64 nodes, and at 256 nodes the game-play Elo difference is bounded within roughly ±13–16 Elo of zero on both networks.

## D7.3 — reviewer-proofing batch (2026-12-10): six-node MCTS, k-sweep, test90 emergence

Script `run_d7_3_batch.py` (parts S, K, E). Outputs `results/d7_3_six.csv`, `results/d7_3_ksweep.csv`, `results/d7_3_emerge.csv`.
After this batch, experiments are frozen for paper v0.4.

### S. Gate vs a matched MCTS budget (same 1,500 fresh puzzles as D7.1; full-line solve)

| net | policy | MCTS 2 | MCTS 4 | MCTS 6 | MCTS 8 | MCTS 16 | gate (≤6 passes) |
|---|---|---|---|---|---|---|---|
| lc0-original | 72.7 | 85.9 | 86.5 | 86.7 [84.9, 88.5] | 87.3 | 91.9 | **95.6** [94.5, 96.6] |
| t82-swa | 74.8 | 85.7 | 85.7 | 85.8 [83.9, 87.6] | 87.0 | 91.5 | **96.1** [95.1, 97.0] |

McNemar, gate vs MCTS-6: lc0 145 gate-only / 11 MCTS-only (p ≈ 5e-31); t82 162 / 8 (p ≈ 2e-38).
Gate vs MCTS-16: lc0 71 / 15 (p ≈ 7e-10); t82 82 / 14 (p ≈ 7e-13).
Reading: the gate's gain is not "just more compute". At its own budget of up to 6 forward passes it beats 6-node MCTS by about 9–10 points,
and it still beats 16-node MCTS. Search spends its nodes on the policy's favourite; the gate spends them on the move the prior vetoed.

### K. k-sweep (zero top-k brake units vs k random units drawn from rank ≥ 200; 1 node)

| net | set | fresh solve gain (pts) | fixed/broken | CCRL moves changed | attribution share |
|---|---|---|---|---|---|
| lc0-original | top30 | +15.9 | 239/0 | 7.1% | 0.41 |
| lc0-original | top60 | +19.9 | 301/2 | 13.1% | 0.58 |
| lc0-original | top100 | +21.4 | 324/3 | 20.6% | 0.72 |
| lc0-original | top200 | +22.3 | 341/6 | 28.2% | 0.89 |
| lc0-original | rand30/60/100 | +0.1 / 0.0 / 0.0 | — | 4.2 / 7.3 / 8.3% | — |
| lc0-original | rand200 | −9.9 | 2/151 | 16.9% | — |
| t82-swa | top30 | +6.1 | 97/6 | 7.1% | 0.39 |
| t82-swa | top60 | +10.4 | 162/6 | 9.8% | 0.55 |
| t82-swa | top100 | +11.2 | 190/22 | 12.5% | 0.67 |
| t82-swa | top200 | +14.4 | 232/16 | 16.0% | 0.85 |
| t82-swa | rand30/60/100 | −0.7 / −1.1 / −1.5 | — | 2.7% (k=30) | — |
| t82-swa | rand200 | −7.8 | 0/117 | 10.4% | — |

Reading: on lc0-original the brake is concentrated (most of the gain at top 30, levelling off by 60–100). On t82-swa it is more spread
out: the gain keeps rising with k, and even top 200 (+14.4) does not reach lc0's top 30 (+15.9). At equal disturbance (7.1% of normal
moves changed at top 30) lc0 gains +16 vs t82 +6. Random sets never help; at k=200 they hurt. The t82 "smaller effect" of D6.3 is
partly a localization difference, not only a weaker brake.

### E. When does look-ahead appear relative to the brake? (test90 run 3, from scratch)

Look-ahead probe: per-square linear probe for the third move's target square (Jenner et al. style), trained md5-even, tested md5-odd;
the best layer is reported (prior/majority 0.059). Relay cut: D6.5 protocol, cutting t1→t3 relay heads after softmax vs cutting another
key; Δgap is the change in the logit gap to the solution move on puzzles the net solves first-move.

| checkpoint | D4.6 brake stage | solve (first) | probe best | relay Δgap | control Δgap | n |
|---|---|---|---|---|---|---|
| #900015 | none | 0.090 | 0.174 | 0.000 | 0.001 | 188 |
| #900060 | none | 0.136 | 0.199 | 0.003 | 0.016 | 283 |
| #900105 | none | 0.133 | 0.172 | −0.000 | 0.004 | 258 |
| #900135 | diffuse veto | 0.292 | 0.233 | −0.002 | −0.013 | 575 |
| #900150 | diffuse veto | 0.345 | 0.177 | −0.000 | −0.001 | 681 |
| #900165 | diffuse veto | 0.315 | 0.189 | 0.001 | 0.011 | 623 |
| #900180 | diffuse veto | 0.221 | 0.204 | 0.002 | 0.038 | 434 |
| #900200 | diffuse veto | 0.160 | 0.220 | 0.001 | 0.015 | 312 |
| #900225 | localized brake | 0.135 | 0.225 | 0.002 | 0.034 | 281 |
| #900255 | over-braking dip | 0.118 | 0.459 | −0.007 | 0.009 | 243 |
| #900285 | localized | 0.142 | 0.512 | −0.126 | −0.031 | 281 |
| #900320 | localized | 0.241 | 0.543 | −0.734 | −0.106 | 464 |
| #900370 | localized | 0.275 | 0.557 | −0.799 | −0.126 | 535 |
| #900434 | localized | 0.366 | 0.579 | −0.667 | −0.122 | 705 |
| #900000 (pretrained ref) | — | 0.889 | 0.926 | −1.207 | −0.055 | 1762 |
| lc0-original (ref) | — | 0.701 | 0.789 | −1.008 | −0.273 | 1358 |
| t82-swa (ref) | — | 0.723 | 0.826 | −1.266 | −0.200 | 1408 |

Reading:
1. The diffuse veto (#900135–#900200) appears before any look-ahead: the probe stays at its ~0.17–0.23 floor and the relay cut does nothing.
   The earliest brake cannot be suppressing look-ahead, because there is none to suppress; it acts on surface statistics.
2. The localized, sacrifice-selective brake (#900225) appears at about the same time as look-ahead. The probe jumps at #900255
   (0.23 → 0.46); the relay heads become causal at #900285 and reach about 6× the control by #900320. The over-braking dip (#900255)
   falls exactly at the probe jump. Checkpoint spacing (15–50k steps) cannot order these two events.
3. All three trained references show a strong probe (0.79–0.93) and a relay effect 4–20× the control, so the look-ahead signature
   is present in every network that carries the brake.
Interpretation: the brake begins as a game-statistics prior learned before the network can look ahead; it becomes localized
just as look-ahead arrives, consistent with the prior being re-expressed as a veto on candidate lines the new look-ahead proposes.
The batch stalled for ~75 min in its own GPU-memory wait before the last net (t82-swa); it was stopped and resumed with part E only
(the script skips finished nets). No results were affected.
