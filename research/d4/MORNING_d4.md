# D4 morning summary (2026-12-09): where the brake comes from

**Bottom line.** The brake is a learned prior set by the training distribution. Along Lc0 run 1 it is
present from the first checkpoint (477k steps) with constant functional size, and its units settle
slowly. It is best at catching unsound sacrifices *early* (game AUC 0.78) and gets worse mid-run (0.61),
tracking how sacrifice-specific its trigger is. The causal test is clear: 2,000 steps of fine-tuning on
puzzles (where sacrifices work) turn the same 30 units into a puzzle-soundness detector (puzzle AUC
0.52 → 0.94), lift held-out solving 70% → 97%, and cost 29 cp per position in normal play (control: 4 cp). D4.5b: 3 seeds agree, 10% puzzles in the mix
is enough to flip the brake, and the 29 cp cost comes from dropping normal-play data (30% puzzles: 6.5 cp).

| step | result |
|---|---|
| D4.0 gate | PASS with caveats: 12 checkpoints of run 1 (`test80`, 0.48M–10.5M steps) convert and load. Run 1 starts from a pretrained net; the D1 net is another lineage |
| D4.1 brake across training | Own top-30 recovers 52–64% of A1 at every checkpoint (random 30: 1–5%). Overlap with final brake 14 → 30 units, activation corr 0.45 → 0.97. Trigger z on sac squares 0.67 → 0.25 |
| D4.2 knowledge vs training | Brake game AUC 0.78 (early) → 0.61 (8.5–8.9M) → 0.72 (end); ρ with trigger specificity 0.89. Puzzle AUC 0.40–0.59 throughout; value puzzle AUC 0.91 → 0.94. Pipeline reproduces D1's 0.83 on the D1 net |
| D4.3 self-play base rate | 500 local self-play games per checkpoint: sacrifices work 75–81% of the time, flat, uncorrelated with the brake (all p > 0.28). Weak test |
| D4.4 forming order | Drivers (FFN13) and brake (FFN14) both present and selective at 477k; their selectivity falls together. Order not resolvable on this run |
| D4.5 fine-tuning | Puzzle-FT: solve 10k 0.915 → 0.960, held-out 0.700 → 0.973; brake game AUC 0.83 → 0.70 (same units) / 0.50 (re-ranked); puzzle AUC 0.52 → **0.94**; CCRL cost **28.7 cp/position**. Control-FT: game AUC 0.73, puzzle AUC 0.63, held-out 0.54, 3.9 cp |
| D4.5b seeds + dose | 3 seeds agree within 0.02. 10% puzzles already gives puzzle AUC **0.93** and held-out 0.91; 30% gives 0.94 / 0.94 at **6.5 cp** (CCRL-only: 4.5 cp); only puzzle-only (f = 1) costs 33 cp and drops game AUC to 0.69. All McNemar p < 5e-6 (exact, per puzzle) |

Figures: `figs/d4_training_curves.png`, `figs/d4_5_finetune.png`, `figs/d4_5b_dose.png`.

**What it means for the paper.** It gives D1 an origin story: the brake encodes "sacrifices like this
usually fail" because that is true in the data the network learns from, and changing the data rewrites
it within 2,000 steps. The training-curve result is a twist: more training did not make the brake more
accurate in games; its accuracy follows how narrowly it fires on sacrifice squares.

**Caveats.** No from-scratch run (first appearance unseen). D4.3 uses 1-node local self-play, not the
run's real games. D4.5b settles D4.5's seed and dose questions, but only at one LR and step count. #817198's penultimate lens collapses, so its A1 numbers are
unreliable.

**Next.** Run 3 (`test90`, from scratch) for first appearance; real `test80` self-play tars for D4.3;
smaller LR / fewer steps for D4.5b.
