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
