# D5 results (append-only)

Network: the D1 net `lc0-original` with the D1 brake. P = policy top-1; V = value-best of the policy top-5 (one-move
check, q = W−L for the mover after the move, read from the WDL probabilities with no extra softmax). Positions with
fewer than 5 legal moves use all legal moves (a first run crashed on them; fixed in `d5_common.analyse`).

## D5.1 Disagreement census (2026-12-09)

50,000 positions: 20k CCRL (seed 11), 20k human-game positions (D2 sampler, seed 1), 10k hard-pool puzzles
(random_state 2, not in the 10k set). Disagreements scored with Stockfish depth 16 (P and V); winner if the
difference is > 30 cp, else a tie. `results/d5_census.pkl` (git-ignored), residuals in `d5_resid_*.pt`.

| source | n | P ≠ V | value wins | policy wins | tie | value share of decided | mean \|cp at stake\| | net cp (V − P) |
|---|---|---|---|---|---|---|---|---|
| CCRL | 20,000 | **36.9%** | 1,302 | 1,343 | 4,736 | 0.49 | 58 | −8.8 |
| human games | 20,000 | 27.4% | 1,087 | 906 | 3,493 | 0.55 | 43 | +2.0 |
| hard puzzles | 10,000 | 24.7% | **2,322** | 81 | 64 | **0.97** | 696 | +675 |

- On the hard puzzles the one-move value check lifts first-move accuracy from **73.0% to 95.5%**.
- In games the two heads disagree often (37% on CCRL, consistent with Exp 29b's ~33%), but most disagreements
  are ties, and decided ones split evenly. The value check is a puzzle tool, not a general improvement.

## D5.2 Map of blind spots (2026-12-09)

`results/d5_2_table.csv`, `d5_2_classifier.csv`, `d5_2_coefs.csv`. Share of decided disagreements won by value:

| P's move type → | capture | castling | check | pawn push | quiet | sacrifice |
|---|---|---|---|---|---|---|
| CCRL | 0.53 | 0.44 | **0.40** | 0.51 | 0.49 | 0.52 |
| human | 0.58 | 0.49 | **0.39** | 0.55 | 0.55 | 0.50 |
| puzzle | 0.98 | 0.91 | 0.94 | 0.98 | 0.97 | 0.93 |

By V's move type (all sources): when V is a **sacrifice** (Exp 31 definition), value wins 97% of decided cases
(n = 1,361 disagreements, mean +692 cp). When V is a **check**, 84% (+371 cp). When V is quiet or a pawn push,
it is a coin flip (53% / 52%, about 0 cp).

- **Where each head wins.** The value head's edge is concentrated in forcing moves it proposes (sacrifices, checks)
  and in positions where the mover is materially behind (75% value wins, +291 cp). The policy head wins when P
  is a check that V wants to replace (value share 0.39–0.40 in games), and when the mover is ahead (value share
  0.44, −16 cp). Policy also wins slightly on CCRL overall (−8.8 cp net).
- Disagreements are most frequent in quiet positions and endgames (P quiet: 41%; endgame: 39%) but are cheap
  there (mean |stake| 53–105 cp). They are rare but expensive when P is a sacrifice (6.6%, 381 cp).
- A classifier on these tags predicts "value right" at CV AUC 0.75 (logistic and GBT alike, base rate 0.67).
  Its largest coefficients are source (puzzle +0.89, CCRL −0.49) and V-is-sacrifice (+0.31). This is the
  same complementary blind spot D1 found: value is right about forcing sacrifices the policy suppresses.

## D5.3 Does the network know which head to trust? (2026-12-09) — stop rule triggered

7,041 decided disagreements; 60/20/20 split stratified by source × label. Logistic probes on encoder{5,9,12,13,14}/ln2,
at P's target square (tok) and square-averaged (avg). `results/d5_3_probes.csv`, `figs/d5_probe_layers.png`.

| predictor | test AUC | within CCRL | within human | within puzzle | same features → source AUC |
|---|---|---|---|---|---|
| residual probe, best (avg L14) | 0.746 | 0.546 | 0.586 | 0.669 | 0.979 |
| residual probe, tok L14 | 0.725 | 0.576 | 0.604 | 0.711 | 0.941 |
| residual probes, L5–L13 (range) | 0.68–0.74 | 0.57–0.63 | 0.49–0.55 | 0.42–0.56 | 0.86–0.97 |
| **value margin q_V − q_P** | **0.820** | **0.675** | **0.659** | **0.958** | – |
| policy margin (−(logp P − logp V)) | 0.583 | 0.653 | 0.647 | 0.531 | – |
| brake on P | 0.489 | 0.546 | 0.535 | 0.358 | – |
| margins + brake + source (logistic) | 0.838 | 0.717 | 0.693 | 0.927 | – |
| best residual + margins + source | 0.831 | 0.696 | 0.685 | 0.915 | – |

- **The arbiter probe is mostly a source detector.** The same residual features identify puzzle vs game at
  AUC 0.86–0.98. Within one source, the residual probes fall to 0.42–0.71 and lose to the value margin
  everywhere. Adding the residual to the cheap margins does not help (0.831 vs 0.838).
- So, beyond what the heads already output, the network has no separate linearly readable "trust value
  here" signal. The useful arbiter is the value head's own margin.
- **This triggers the plan's stop rule** ("the D5.3 probe is only a source detector"). D5.4 was still run,
  because it is cheap and answers the practical question, but with **source-free** gates (a value-margin
  threshold, and the best residual-only probe), not the planned mechanistic gate.

## D5.4 A gated decision rule (2026-12-09) — success, with the non-mechanistic gate

Fresh evaluation sets: the 10k puzzle set, 5,000 fresh hard-pool puzzles (not in the census or the 10k set), and
3,000 fresh CCRL positions (seed 21). Gates are source-free (D5.3 stop rule), with thresholds chosen on the D5.3
choose split to maximise total cp gain: value-margin gate = play V if P ≠ V and q_V − q_P > 0.052; residual gate =
play V if the square-averaged L14 probe > 0.475. P4 = D1 brake top-10 released on all squares, then the value-best
of the released top-5. `results/d5_4_summary.csv`, `d5_4_frontier.csv`, `figs/d5_gate_frontier.png`.

| rule | first-move solve, 10k set | fresh hard puzzles | CCRL moves changed vs P | CCRL cost (cp / position, vs P) |
|---|---|---|---|---|
| always P | 0.915 | 0.734 | 0 | 0 |
| always V (value top-5) | 0.972 | 0.963 | 35.5% | 3.82 |
| P4 (brake release + value top-5) | **0.973** | **0.976** | 35.6% | 4.31 |
| **gate: value margin > 0.052** | **0.972** | 0.961 | **9.1%** | **−0.24** |
| gate: residual probe (avg L14) | 0.971 | 0.961 | 22.3% | 1.25 |

McNemar (discordant pairs, gain vs loss):
- value-margin gate vs always-P: 634 vs 61 (10k), 1,145 vs 8 (fresh), p < 10⁻¹⁰⁰.
- value-margin gate vs always-V: 49 vs 41 (10k, p = 0.46); 4 vs 13 (fresh, p = 0.049).
- P4 vs always-V: 17 vs 1 (10k, p = 10⁻⁴); 68 vs 2 (fresh, p < 10⁻¹⁵). Brake release adds to the value check, as in D1 Exp 29.

- **Success criterion met.** The value-margin gate keeps essentially all of the value check's puzzle gain
  (97.2% vs 97.2% on the 10k set; 96.1% vs 96.3% on fresh hard puzzles, a 0.2 pp loss with p = 0.05). It
  removes all of its normal-play cost: −0.24 cp per CCRL position (no worse than the plain policy) instead of
  +3.8, changing only 9% of CCRL moves instead of 36%.
- The residual probe gate is worse on CCRL (1.25 cp), consistent with D5.3: the residual adds nothing beyond the
  value margin.
- P4 is the best puzzle solver (97.6% fresh) but the most expensive in normal play (4.3 cp). A value-margin gate
  on top of P4's release is the obvious next combination (not run).
- Always-V cost here is 3.8 cp/position vs Exp 29b's 2.0. Differences: a fresh CCRL draw, cost clipped at ±1,000
  cp, and q from the raw WDL probabilities (D1 used the double-softmax q).
