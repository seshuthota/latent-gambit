# D1 fixes (append-only)

D1 code is not edited (new-files-only rule). Each fix imports the D1 module, patches the faulty function
in memory and writes to `research/d1_fix/results/`.

## Fix 1: value readout double softmax (Exp 4, Exp 4b)

**Bug.** `run_exp4.forward` (also used by Exp 4b, 17, 29b and others via `e4.forward`) returns
`softmax(v)`, but the WDL head of the loaded model already outputs probabilities. Check on one position:
raw `[0.203, 0.649, 0.148]` (sums to 1), after the extra softmax `[0.285, 0.445, 0.270]`; q = W − L
shrinks from 0.055 to 0.015 (×3.6). The sign of q(P) − q(Q) is almost always kept, so margin-0 and
argmax-based results barely move. Margins > 0 were effectively about 3× stricter than stated.

### Exp 4 rerun (`run_exp4_fixed.py`, log `logs/exp4_fixed.log`)

Full-PV solve rate on the 10k set (old → fixed). Margins −∞ and +∞ do not use the value head and are
identical (clean 88.55%):

| proposer | margin 0 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| top-10 off | 90.49 → 90.49 | 90.40 → 90.47 | 90.20 → 90.43 | 89.86 → 90.36 |
| top-30 off | 91.73 → 91.73 | 91.55 → 91.67 | 91.20 → 91.62 | 90.65 → 91.45 |
| top-100 off | 93.20 → 93.19 | 92.91 → 93.10 | 92.38 → 93.04 | 91.38 → 92.74 |
| steering | 93.21 → 93.20 | 92.87 → 93.18 | 92.39 → 93.04 | 91.45 → 92.73 |

CCRL cost (cp per position, Exp 3b Stockfish labels): margin 0 unchanged (e.g. top-100 −1.18 → −1.18);
at margins ≥ 0.05 the corrected gate accepts 2–30× more changes (top-100 at 0.05: 1.0% → 2.6% of
positions); for top-100 the change in Stockfish eval is −0.24 to −0.67 cp per position instead of −0.02 to −0.29 (steering: −0.09 to −0.38 instead of +0.03 to −0.16). Still well under 1 cp.

Forgotten-puzzle gate (first move): at margin 0.2 the gate now accepts T 93–96% of the times it is
proposed (old 75–83%); at margin 0 it is unchanged (97–99%).

**Effect on D1's conclusions.** None of the Exp 4 conclusions change:
- The margin-0 numbers D1 quotes are unchanged to ±1 puzzle.
- The gated proposers still trail the plain value check over the clean top 2–3 (95.2%, Exp 4b; rerun
  below).
- The corrected curves are flatter in margin: larger margins lose less of the gain than D1 reported.
  Any statement that "larger margins trade solve rate for safety" overstates that trade-off.

### Exp 4b rerun (`run_exp4b_fixed.py`, log `logs/exp4b_fixed.log`)

Value-check proposers (no neuron edits). Full-PV solve on the 10k set and CCRL change in Stockfish eval
per position (positive = better than the clean move; Exp 4b's own cost convention; 13,594 new SF evals):

| proposer | margin | solve old → fixed | changed old → fixed | cp/position old → fixed |
|---|---|---|---|---|
| value-best of top 3 | 0 | 95.22 → 95.24 | 33.3% → 33.0% | −0.42 → −0.36 |
| value-best of top 3 | 0.05 | 95.16 → **95.40** | 2.8% → 9.3% | +0.77 → **+1.20** |
| value-best of top 3 | 0.10 | 94.20 → **95.41** | 0.7% → 4.8% | +0.43 → **+1.35** |
| value-best of top 3 | 0.20 | 92.45 → 94.85 | 0.07% → 1.5% | +0.10 → +0.40 |
| runner-up | 0.05 | 93.80 → 93.96 | 2.0% → 7.5% | +1.09 → +1.65 |
| runner-up | 0.10 | 93.02 → 93.96 | 0.5% → 3.6% | +0.48 → +1.64 |
| random 30 / 100 off | 0–0.2 | 88.7–89.1 (unchanged within 0.2 pp) | | |

**Effect on D1's conclusions.**
- The qualitative conclusion stands: the value check, not the neurons, carries the gain.
- The best operating point changes. D1 quoted margin 0 (95.22%; +0.77 cp in Exp 17's table, which scores
  cost with Exp 16b's Stockfish labels, so its cp figure is not comparable with this table). With the corrected readout, margin 0.05–0.10 gives **95.4% solve and +1.2 to +1.35 cp per CCRL
  position**: it solves more puzzles and plays *better* than the clean net in normal games, changing only
  5–9% of moves. That agrees with D5.4's value-margin gate (threshold 0.052 on raw q).
- D1 tables that quote Exp 4/4b margins > 0 should cite these numbers instead. Exp 17
  uses margin 0 only and is unaffected. Margin-0 and argmax results can stay.
