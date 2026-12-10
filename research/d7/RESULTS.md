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
