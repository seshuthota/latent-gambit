# D3 morning summary (2026-12-09): universal last-layer units

**Bottom line.** About a quarter of last-FFN units are universal across five Lc0 networks (r > 0.5 with a partner in
every other net; ≤ 2.5% after a random rotation). Universal units have larger causal effects. The last-layer
representation transfers between networks through a linear map. But the most universal units are piece-occupancy
detectors, and the brake units are *not* among the most universal. Every net has a brake, built from different units.

| step | result | hypothesis |
|---|---|---|
| D3.1 dataset | 20k positions × 13 squares = 260k shared tokens, 5 nets | – |
| D3.2 matching | universal (r > 0.5 in all 4 others): T82 26%, BT3 19%, T3 21%, T1-512 26%, T1-256 23%; rotation baseline 0.1–2.4%; shuffled 0%. Hungarian mean r 0.33–0.47 vs rotation 0.22–0.29. ReLU² nets resemble each other most | H3.1 **supported** (more than the guessed 5–15%) |
| D3.3 labels | of the top 50 universal clusters, 32 are "own <piece> on this square" or "own king zone", 4 "enemy pawn on a capture target", 11 low-variance "empty square" units, 3 mixed | – |
| D3.3 brake | brake units' universality ≈ typical (median percentile 0.38–0.59; 1–4 of 30 in the top decile) | H3.2 **not supported** |
| D3.3 causal | universality vs first-order causal size, Spearman ρ 0.16–0.43, all p < 10⁻⁶; zeroing a universal unit changes 2–4× more CCRL moves than a random unit | H3.3 **supported** |
| D3.4 transfer | T82 → BT3 / T3 ridge map, token R² 0.68–0.69. Targets run on mapped T82 activations agree with their own policy 85–94% (per-square mean 57–92%, shuffled 32–83%) | function transfers |
| D3.4 brake transplant | mapped T82 brake values in BT3 / T3 brake units make them solve *more* of T82's forgotten puzzles (+3.0 / +5.8 pp); random-unit transplant: 0 | forgetting does **not** transfer |

**For the paper.** The brake is a convergent *function* (D1 Exp 30: present in all five nets) that is not
implemented by universal units. That makes it more interesting than if it were part of the shared vocabulary.
The shared vocabulary itself looks like the attention-policy interface (where each own piece stands), which every
net must carry to its last layer. A clean negative result for "universal concepts", and a positive one for
"universal representation geometry".

**Caveats.** Matching uses best single-unit correlation (no many-to-one or sparse-combination matching). The
causal size for H3.3 is first-order (gradient × activation); real zeroing was done only for the 50 + 20 clusters.
Labels come from correlations with simple square features, not from inspecting positions. The brake transplant uses
a ridge map that underpredicts sparse units.

**Next.** Calibrated (z-scored) transplant of brake units; matching with sparse linear combinations to find the
brake's counterpart across nets; include the run-1 checkpoints (D4) to see when universal units appear.
