# D3 results (append-only)

Networks: T82 = D1 net `lc0-original` (ReLU² FFN), BT3-768x15x24h (mish), T3-512x15x16h (mish),
T1-512x15x8h (ReLU²), T1-256x10 (ReLU², 10 blocks). Last FFN = the last encoder's FFN hidden layer, post-activation
(1,024 units in every net).

## D3.1 Shared activation dataset (2026-12-09)

20,000 positions (10k CCRL seed 0, 5k human-game positions from the D2 sampler with seed 0, 5k hard-pool puzzles
seed 0). One fixed token sample of 13 squares per position = 260,000 (position, square) tokens, identical across
nets (the same `make_inputs` / side-to-move square indexing for all five). float16 activations,
`results/acts_<net>.pt` (0.53 GB each), plus square-summed activations per position. About 6 min per net.

## D3.2 Matching (2026-12-09) — H3.1 supported, above the rotation baseline

Pearson correlation of every unit pair over the 260k tokens. Universality of a unit = min over the 4 other nets of
its best-match r. Baselines: the other net's FFN space randomly rotated (Haar), and tokens shuffled across positions.
`results/d3_counts.csv`, `d3_pairs.csv`, `d3_unit_scores.csv`, `figs/d3_universality_hist.png`.

| net | units with r > 0.5 in all 4 others | > 0.7 | > 0.9 | median universality | rotation: > 0.5 | shuffled: > 0.5 |
|---|---|---|---|---|---|---|
| T82 | **266 (26%)** | 40 | 0 | 0.376 | 12 | 0 |
| BT3 | 197 (19%) | 34 | 1 | 0.339 | 1 | 0 |
| T3 | 212 (21%) | 36 | 0 | 0.348 | 1 | 0 |
| T1-512 | 262 (26%) | 51 | 1 | 0.380 | 4 | 0 |
| T1-256 | 232 (23%) | 34 | 0 | 0.351 | 25 | 0 |

One-to-one (Hungarian) matching, mean matched r: T82–T1-512 0.47 (438 pairs > 0.5), T1-512–T1-256 0.45,
T82–T1-256 0.40, T82–BT3 0.35, T82–T3 0.33, BT3–T3 0.36; rotation baselines 0.22–0.29; shuffled 0.006.

- **H3.1 supported, and larger than guessed.** About 20–26% of last-FFN units (not 5–15%) have a partner at r > 0.5 in
  *every* other network, against ≤ 2.5% after rotating the other network's space. The alignment is
  basis-specific: the networks share individual units, not just a subspace.
- The FFN activation function shapes similarity more than size or lineage. The ReLU² nets (T82, T1-512,
  T1-256) match each other best (T82–T1-512 0.47 > T1-512–T1-256 0.45), and the two mish nets (BT3, T3)
  are the least similar to the rest.

## D3.3 What do the universal units do? (2026-12-09) — H3.3 supported, H3.2 not supported

50 clusters: T82 units with best match r ≥ 0.6 in all four other nets (top 50 by min r, 0.69–0.88), plus 20
random alive T82 units with their best matches as controls. `results/d3_clusters.csv`,
`d3_cluster_effects.csv`, `d3_cluster_features.csv`, `d3_brake_univ.csv`, `d3_h33.csv`, `d3_attr_all.csv`.

**What they are.** Correlation with per-token chess features (side-to-move frame, averaged over the five
nets' matched units):

| label | clusters (of 50) | example (min r) | main correlate |
|---|---|---|---|
| own pawn on this square | 12 | u826 (0.86), u441, u603, u499 | own_P r ≈ +0.9; low on sacrifice / capture squares (enrichment 0.2–0.3×) |
| own bishop here | 5 | u817 (0.88), u769, u73, u998, u964 | own_B r ≈ +0.9 |
| own queen here | 4 | u933 (0.88), u363, u142, u686 | own_Q r ≈ +0.93 |
| own rook here | 4 | u539, u990, u605, u497 | own_R r ≈ +0.8 |
| own knight here | 3 | u895, u214, u500 | own_N r ≈ +0.9 |
| own king / king zone | 4 | u632 (0.83), u209, u760, u552 | own_K + own_kzone |
| enemy pawn on a capture target | 4 | u284, u793, u705, u419 | opp_P r ≈ +0.75, capture_target +0.3; sacrifice / capture enrichment 9–19× |
| empty squares we do not attack (low variance, no clear chess feature) | 11 | u454, u116, u892, u723, u420 … | r < 0.15 for every feature |
| mixed (move targets we attack, etc.) | 3 | u106, u792, u953 | move_target + att_us |

**Causal effect** (mean over the 5 nets; zero the matched unit on all squares):

| | KL on CCRL | top-1 changed on CCRL | Δ first-move solve on puzzles |
|---|---|---|---|
| universal clusters | 0.0005–0.0030 | **0.7–1.9%** | −0.03 … +0.09 pp |
| random units | 0.0001–0.0005 | 0.2–0.7% | ≈ 0 |

- **H3.3 supported:** per net, universality correlates with first-order causal size (mean |a·∂margin/∂a| over
  2,000 CCRL positions): Spearman ρ = 0.25 (T82), 0.16 (BT3), 0.19 (T3), 0.33 (T1-512), 0.43 (T1-256), all
  p < 10⁻⁶. Zeroing a universal unit changes 2–4× more top moves than a random unit. Single units are still
  small: no single universal unit moves puzzle solve rates.
- **H3.2 not supported: the brake is not among the most universal units.** Median universality of each net's
  D1 brake (top-30) vs all units: T82 0.33 vs 0.38 (median percentile 0.38), BT3 0.37 vs 0.34 (0.58), T3 0.34
  vs 0.35 (0.49), T1-512 0.38 vs 0.38 (0.50), T1-256 0.39 vs 0.35 (0.59). Only 1–4 brake units per net are in
  the top universality decile. Every net *has* a brake (D1 Exp 30), but the individual brake units are no more
  shared than typical units. The brake is a convergent function implemented by different units, while the
  most universal units are piece-occupancy detectors.
- Deflationary note: the universal vocabulary is dominated by "which own piece stands on this square"
  features. These are close to the input, which every network needs to carry into its last layer for the
  attention policy head (moves are scored from-square × to-square), so their universality may reflect the
  policy-head interface rather than shared chess *concepts*.
- Labels were written from the statistics above (`d3_cluster_features.csv`), not inspected position by position.
