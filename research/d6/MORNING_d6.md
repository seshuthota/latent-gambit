# MORNING — D6 (2026-12-09)

**D6.1, sound or just shallow?**
- The brake's game AUC of 0.83 splits by how deep Stockfish must search to judge the sacrifice: shallow (J 1–2)
  0.96, medium (J 3–6) 0.85, deep (J 7–16) 0.77.
- So it is largely a "refuted at low depth" detector, but it stays well above chance on deep cases. It beats the
  value head in every stratum.
- On puzzles it is at chance in every stratum, and still 0.49 after reweighting to the games' depth mix. The
  puzzle blindness is not a depth artefact.
- Labels are stable: 94.7% agreement with D1 at depth 16, and 6% flip at depth 20 without changing the AUCs.

**D6.2, the confident-value gate on all five networks, full solutions.** The gate (margin 0.05, tuned on
lc0-original only) was applied unchanged to the other four networks.
- Full-PV solve rate rises by +5 to +11 pts on the 10k set and by +12 to +31 pts on fresh puzzles, on every
  network. McNemar p ≈ 0.
- CCRL cost is between −1.5 and +1.5 cp; every CI includes 0. Always taking the value-best move (V_5) costs up to
  +4.5 cp.
- Full-PV gains match first-move gains. The policy's error is a first-move error.
- lc0-original reproduces Exp 4 (88.55%) and D5.4 (73.4% → 96.1%).

Files: `RESULTS.md`, `results/d6_1_strata.csv`, `results/d6_2_ci.csv`, `figs/d6_1_depth.png`, `figs/d6_2_nets.png`.
Logs: `logs/`. Nothing was uploaded.
