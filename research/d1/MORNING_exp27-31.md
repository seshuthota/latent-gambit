# Exps 27–31 (run by Claude directly, 2026-12-08)

Context: arXiv 2508.21380 is now v5, a NeurIPS 2026 oral, titled "The Algorithm Is Not the Behavior:
Learned Priors Override Look-Ahead...". It already claims that safety priors in the last FFN
override look-ahead on sacrifices. It does not locate them, does not test whether they help, and
lists "how the priors are implemented" and "more than one network" as future work. This round
targets exactly that.

**Exp 30 — the brake in five networks.** T82, BT3, T3, T1-512 and T1-256 (10 blocks) all have one.
- In each, 30 of 1,024 last-layer FFN units recover 71–77% of first moves forgotten in the last
  block. Random 30: 2–10%.
- Almost no solved puzzles break (≤0.3%; 3.3% in the 10-block net).
- 77–95% of the effect is on the target square, and the units fire on capturable enemy pieces.

**Exp 31 — what the brake knows.** Among sacrifices Leela takes seriously (p ≥ 5% without the brake):
- In engine games the brake flags unsound ones at AUC 0.83 [0.81, 0.86]. Leela's value head reaches
  0.63, and the policy without the brake 0.73 (T82, fresh n = 1,005).
- On hard puzzles it is at chance (0.50), while the value head reaches 0.93.
- Replicated in T3 (0.78 vs 0.55) and BT3 (0.75 vs 0.43).
- So the policy brake and the value head have complementary blind spots. Puzzle sacrifices look
  like the ones that fail in games, yet work.

**Exp 29 — practical.** On 5,000 fresh, harder puzzles, releasing the brake (top-10 off) before the
value check helps at every k:
- k=3: 93.0% vs 89.4% (182 vs 1).
- k=4: 94.6% vs 92.8% (95 vs 2).
- k=5: 95.4% vs 94.2% (62 vs 1).
- It costs only 0.1–0.3 cp per position in normal play.
- Correction: on the 10k set, top-5 had already edged out P4 top-3.

**Exp 27 — correction.** The input planes on t1 alone close 36% of the A→C brake gap, about the same
as x9 (38%). So "builds up from encoder9" was mostly board content. The C→A direction is computed
(x5 0.11 → x12 0.51).

**Exp 28** was not run separately. Exp 22 is already the answer-free test, and Exp 31 gives a better
answer-free signal.

**What is new relative to the paper:**
- the implementation of the prior at the neuron level, in five networks;
- the first measurement that it is informative in games;
- the finding that it is uninformative exactly on puzzles, while the value head is the reverse;
- a fix built on that, which replicates on fresh data.

**Open:**
- human games;
- the FFN13 driver population in the other networks;
- why the brake is blind on puzzles (puzzle selection vs depth of tactic);
- a proper literature check.
