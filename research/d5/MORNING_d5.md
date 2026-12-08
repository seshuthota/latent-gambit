# D5 morning summary (2026-12-09): policy vs value

**Bottom line.** The value head's one-move check fixes puzzles (first-move 73% → 96% on fresh hard puzzles) and
is a coin flip in games. The network has no separate internal "trust the value head here" signal: a residual
probe for it is mostly a puzzle-vs-game detector. But the value head's own margin is a good arbiter. Gating on
q_V − q_P > 0.05 keeps the whole puzzle gain at zero normal-play cost (−0.2 cp/position vs +3.8 for always-V).

| step | result |
|---|---|
| D5.1 census (50k positions) | P ≠ V in 37% of CCRL, 27% of human, 25% of puzzle positions. Decided cases: CCRL 49% value wins, human 55%, puzzles **97%** |
| D5.2 blind spots | Value wins when *its* move is a sacrifice (97%, +692 cp) or a check (84%); policy wins when it plays a check that V would replace, and when ahead in material. Tag classifier CV AUC 0.75, driven mostly by source |
| D5.3 arbiter probe | Residual probes AUC 0.68–0.75, but they detect the source at 0.86–0.98, and within one source they fall to 0.42–0.71. Value margin alone: 0.82 (0.68 / 0.66 / 0.96 within CCRL / human / puzzle). **Stop rule triggered.** |
| D5.4 gate | Value-margin gate: 97.2% (10k), 96.1% (fresh), −0.24 cp/CCRL position, 9% of CCRL moves changed. Always-V: 97.2% / 96.3% / +3.8 cp / 36% changed. P4 (brake release + value): best on puzzles (97.6%) but +4.3 cp |

**What it means for the paper.** It extends D1's "complementary blind spots": the value head is right exactly
on forcing moves the policy suppresses, and a confidence gate on the value head makes the combination free in
normal play. It is a clean, search-free improvement, but not a mechanistic arbiter.

**Caveats.** One network (the D1 net). First-move solve only, not full PV. The value check costs ≤ 5
extra forward passes per position. The always-V cost (3.8 cp) is higher than D1's Exp 29b (2.0); see RESULTS.

**Also found.** D1's value readout (`run_exp4.forward`, `run_exp31c`) applies softmax to the WDL head's
output, which is already probabilities. All new code reads raw probabilities. AUC-type results are unchanged
(checked), but D1's margin-based gates (Exp 4) should be rerun.

**Next.** Value-margin gate on top of P4; test on the other four nets; full-PV solve rates.
