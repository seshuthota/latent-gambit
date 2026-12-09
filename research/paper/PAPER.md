---
title: "A Brake in the Last Layer: How a Chess Network's Safety Prior Is Built, When It Is Right, and Where It Comes From"
date: "Draft v0.1, 2026-12-09. Internal review copy. Not for distribution."
---

# A Brake in the Last Layer: How a Chess Network's Safety Prior Is Built, When It Is Right, and Where It Comes From

*Draft v0.1 (2026-12-09). Internal review copy; not for distribution. Authors: [to be added].*

## Abstract

Leela Chess Zero's transformer policy networks often hold the correct tactical move in their middle layers and
drop it in the last layer. Sandmann et al. call these positions *forgotten puzzles* and attribute them to learned
"safety priors", but they do not locate the priors or measure whether they help. We do both.

**The brake.** In a 768x15x24h Leela network, 30 of the 1,024 units in the last feed-forward layer carry most of
the override, which we call the *brake*.
- Switching them off recovers 75% of held-out forgotten puzzles and breaks none of the solved ones.
- The published steering fix acts mainly by silencing these units.
- The brake fires on the target square of the network's own forcing moves, not on opponent threats.
- It competes on that square with the look-ahead signal, which is largely independent of it.
- A functionally equivalent brake exists in all five Lc0 networks we tested, including the exact network used by
  Sandmann et al. Each network builds it from different units, which are not among the units shared across
  networks.

**When it is right.**
- Among sacrifices the network takes seriously, the brake flags unsound ones in engine games at AUC 0.83 (value
  head 0.63) and in human games at 0.85.
- On hard puzzles it is at chance (0.50), while the value head reaches 0.93.
- Stratifying by Stockfish search depth shows the brake is partly a shallow-refutation detector: AUC 0.96 when
  1–2 plies refute the sacrifice, 0.77 when a deep search is needed.
- On the Sandmann et al. network the brake exists but is weaker (game AUC 0.71).

**Where it comes from.**
- In a from-scratch training run the brake is absent at initialisation. It first appears as a diffuse veto, then
  as the target-square brake.
- Fine-tuning on 10% puzzle data for 2,000 steps turns the same units into a puzzle-soundness detector.
  Puzzle AUC rises from 0.52 to 0.93 and held-out solving from 70% to 91%.

**A fix.** The policy and value heads have complementary blind spots.
- A search-free gate plays the value head's preferred move from the policy's top 5 only when its value margin
  exceeds 0.05.
- It was tuned on one network and transfers unchanged to all five others.
- It raises full-solution puzzle accuracy by 5–11 points on a standard 10k set and by 12–31 points on fresh hard
  puzzles.
- Its cost in ordinary engine-game positions is indistinguishable from zero.

---

## 1. Introduction

Mechanistic interpretability has found learned algorithms inside game-playing networks. Leela Chess Zero (Lc0),
the strongest neural chess engine, represents future moves of the principal line and uses them causally (Jenner et
al., 2024). Sandmann et al. (2025, v5 2026) showed that this algorithm does not fully determine behaviour.

Applying a logit lens to Lc0's policy, they found many puzzles whose correct move is the top choice in the middle
layers but is overridden at the output. In these *forgotten puzzles* look-ahead still works. The final layers
shift toward "safe" play, and steering against a safety concept recovers 71.7% of them.

Their account leaves four questions open, which we answer:

1. **Which components implement the override, and what do they compute?** A small set of last-layer FFN units,
   the *brake*, that fires on the target square of the network's own forcing move (Sections 4–5).
2. **Is the mechanism specific to one network?** No. All five Lc0 networks we could load have one, each built
   from different units (Section 6).
3. **Does the prior "usually help", as Sandmann et al. assert?** In games, yes, measurably: it flags unsound
   sacrifices better than the value head. On puzzles it carries no information. We show how much of its game
   accuracy comes from easy, shallow refutations (Section 7).
4. **Where does it come from, and can its failure be fixed?**
   - It is a learned prior set by the training distribution, and changing the data rewrites it (Section 8).
   - The value head is right exactly where the brake is blind, and a confidence-gated value check fixes most
     forgotten puzzles at no measurable cost in normal play (Section 9).

We also report several negative results (Section 10). Every claim in this draft is backed by a script and a
results file in the accompanying repository (Appendix A).

## 2. Related work

**Look-ahead and its override in Lc0.**
- Jenner et al. (2024) found that Leela internally represents future optimal moves and that specific attention
  heads move information from the third move's square back to the first. Cruz (2025) extends this to longer
  horizons.
- Sandmann et al. (arXiv 2508.21380, v5) introduced forgotten puzzles and safety priors. That paper does not
  identify neurons, gives no centipawn evidence, and lists implementation and multi-network causal analysis as
  future work.
- We build directly on it. Unlike Sandmann et al., our main analyses use a different 768x15x24h network
  (`lc0-original`; Section 3). We repeat the central measurements on their exact network.

**Sparse decompositions of Lc0.** Lin et al. (arXiv 2604.10158) build transcoder and low-rank sparse attention
replacement layers for Lc0 and argue that individual neurons are uninterpretable. Our finding is a neuron-level
counterpoint: a fixed set of 30 last-layer units has a large, selective causal effect. We suspect this works
because the last FFN writes almost directly to the policy (Section 4).

**Concepts and training dynamics.** McGrath et al. (2022) tracked human chess concepts across AlphaZero's
training with linear probes. Section 8 is a mechanistic counterpart: one causally identified circuit followed
across checkpoints and through a from-scratch run.

**Suppression and universal neurons in language models.**
- Gurnee et al. (2024) describe late-layer *suppression neurons* and neurons universal across seeds.
- The brake is a suppression unit set in the final layer, and its function is universal across networks. Its
  units, however, are not among the universal ones (Section 6).

**Searchless chess.** Ruoss et al. (2024) showed that value-based move selection beats policy-only play. Our gate
(Section 9) sits between the two. It consults the value head only on the policy's top 5, and only acts when the
value head is confident.

## 3. Setup

**Networks.**
- Main network: `lc0-original`, a 768x15x24h Lc0 transformer with 5.23M training steps, squared-ReLU FFNs,
  15 post-LayerNorm encoder blocks, smolgen attention bias and an attention policy head.
  - The last block's skip connection is effectively unused, so the policy is computed by the last FFN
    (`encoder14`), which has 1,024 hidden units.
  - An earlier internal draft misnamed this network as `t82-swa-7464000`.
- Replication networks: BT3-768x15x24h, T3-512x15x16h, T1-512x15x8h and T1-256x10.
- Sandmann et al.'s network: `768x15x24h-t82-swa-7464000` (7.46M steps, mish FFN), converted with lc0's
  `leela2onnx`.

**Puzzle sets.** All from the Lichess puzzle database.
- *10k*: the 10,000-puzzle evaluation set of Sandmann et al.
- *Hard pool*: 12,000 hard puzzles used to build the forgotten sets.
- *Fresh*: 5,000 harder puzzles disjoint from both.
- *Group A*: forgotten puzzles, where the correct move is top-1 after `encoder13` but not at the output (3,781).
- *Group C*: solved puzzles (3,781, sampled).

**Normal play.** Positions sampled from CCRL engine games, with selection and evaluation halves. Human-game
positions come from Lichess.

**Move quality.** Stockfish at depth 16 unless stated otherwise. A move "works" if it loses at most 50 cp
against Stockfish's best move.

**Sacrifice candidates (Exp 31).**
- Source: 4,807 moves from games and hard puzzles, each a capture or check onto a square where the moving piece
  can be lost.
- Main set: moves the policy takes seriously once the brake is off (p ≥ 5%).
- Brake score: the gain in the move's log-probability when the brake units are zeroed.
- Value score: the negative of q = W − L after the move, from the mover's point of view.

**Protocol.**
- Units and thresholds are chosen on selection halves and reported on held-out halves.
- Intervals are 95% bootstrap. Paired solve rates use exact McNemar tests. Seeds are fixed.
- An error found mid-project and corrected throughout: the value readout in early experiments applied a second
  softmax to an output that was already probabilities. Rank-based results (AUCs, argmax rules, margin 0) were
  unaffected. Margin-based results were rerun (Appendix B).

## 4. Locating the override

**The last FFN computes the policy alone.** Zeroing all of FFN14 recovers 83% of group A but changes 39% of
normal-game moves, far too blunt an edit.

**Thirty units carry the override (Exp 2; Fig. 1).**
- Method: rank FFN14 units by attribution to the logit gap between the correct move T and the chosen move Q on
  group A's selection half.
- Zeroing the top 30 recovers 75% of held-out group A and 45% of a never-used group B (forgotten earlier than
  `encoder13`). It breaks 0 solved puzzles and changes 6% of normal-game moves.
- Thirty random units recover about 2%.
- First-order mediation of the published steering vector's effect concentrates on the same units.

![Fig. 1. Switching off the top-k override units vs random units. Left: forgotten puzzles recovered (A held-out, B never used for selection). Right: normal-play top moves changed.](figs/f1_topk.png)

**The override is usually right in normal play (Exp 3).**
- Switching the brake off raises the 10k full-solution solve rate from 88.6% to 90.4–91.9%.
- But the normal-game moves that change are about 50 cp worse on average.
- So the brake is not a bug to be removed. It is a prior that is right in the domain it was trained on.

## 5. What the brake responds to

**Where it fires (Exp 6; Fig. 2).**
- The strongest brake units fire on the target square of the tactical move, with 20–50× enrichment relative to
  area. They also fire on enemy pieces we attack and on the enemy king zone.
- They do not fire on our own king zone or on our attacked pieces.
- The correlation with Stockfish's "opponent threats" evaluation term, the concept used for steering by
  Sandmann et al., is −0.04. That concept is a proxy for the brake, not the mechanism.

![Fig. 2. Where the top-10 brake units fire on forgotten puzzles: activation share divided by area share, by square type.](figs/f2_squares.png)

**Where it acts (Exp 7).**
- Releasing the brake on the target-square token alone gives +1.09 of the full +1.20 logit gain for T.
- The effect is move-specific: +1.10 for T, +0.32 for other moves to the same square, and +0.04 for all other
  moves.

**Two independent signals on one token (Exp 7).**
- Cutting the look-ahead relay heads (L12H12 and L13H3, which carry information from the third move's square to
  the first) barely changes the brake.
- Holding the brake fixed removes only about 8% of the look-ahead effect.
- Look-ahead writes "this move works" and the brake writes "this kind of move fails" into the same square token,
  and the move survives if look-ahead wins.

**Its input is a sacrifice detector (Exps 10–12).**
- About 10 units in the previous layer's FFN (FFN13), at the target square, drive the brake. Switching them off
  flips 26.5% of group A and 0.1% of group C.
- They respond to a rook or queen landing, with capture or check, on a square the opponent controls and we do
  not defend.
- They are equally active in solved and forgotten puzzles.

**Why some puzzles are forgotten (Exps 13–27).**
- Forgotten puzzles have a 1.6× stronger brake at the target square and weaker direct support for T.
- In 1,077 matched forgotten/solved pairs, patching the solved partner's residual at the target square closes
  55% of the brake difference at `encoder12` and 82% at `encoder13`.
- 36% is already closed by the input planes alone, so part of the difference is board content (mainly the
  captured piece), not computation.

## 6. One function, five networks, different units

**Exp 30.** We repeated the Exp 2 procedure in four more networks on the same 12,000 puzzles, using first-move
definitions: A1 means T is top-1 at the penultimate lens readout but not at the output.

| | lc0-original | BT3 | T3 | T1-512 | T1-256 | t82-swa (Sandmann et al.) |
|---|---|---|---|---|---|---|
| top-30 off: A1 recovered | 72% | 72% | 77% | 75% | 71% | 64% |
| random 30 off | 9% | 10% | 8% | 2% | 9% | 1–3% |
| solved puzzles broken | 0.0% | 0.0% | 0.1% | 0.3% | 3.3% | 0.25% |
| normal moves changed (random 30) | 6.0% (5.2%) | 2.9% (3.2%) | 4.0% (2.8%) | 8.3% (4.0%) | 11.3% (5.9%) | 5.8% (3–5%) |
| share of effect at target square only | 91% | 77% | 88% | 95% | 82% | 87% |

In every network:
- 30 last-layer units recover most first-move forgotten puzzles and break almost nothing.
- The effect sits mostly on the target square.
- The units fire on capture targets far more than on quiet targets.

**Not built from universal units (D3).**
- Method: matched last-FFN units across the five networks by activation correlation on 260,000 shared square
  tokens.
- About a quarter of units (19–26%) have a partner with r > 0.5 in every other network. After a random rotation
  the figure is at most 2.5%.
- Universal units have larger causal effects (Spearman ρ 0.16–0.43 between universality and causal size).
- The most universal ones are bookkeeping units of the form "own piece X on this square".
- Brake units have typical universality: median percentile 0.38–0.59, with 1–4 of 30 in the top decile.
- The brake is therefore a *convergent function* implemented differently in each network.
- A ridge map transfers last-layer representations between networks (token R² 0.68–0.69). Transplanting
  lc0-original's brake values into BT3 or T3 makes them solve *more* of lc0-original's forgotten puzzles, not
  fewer, so the forgetting does not transfer.

## 7. Is the prior right?

**Exp 31: games vs puzzles.** AUC for flagging unsound sacrifices among those each network takes seriously
(p ≥ 5%):

| network | set | n sound / unsound | brake | value head |
|---|---|---|---|---|
| lc0-original | engine games | 551 / 454 | **0.83** [0.81, 0.86] | 0.63 |
| lc0-original | hard puzzles | 2,534 / 573 | 0.50 [0.47, 0.52] | **0.93** |
| T3 | engine games | 286 / 197 | **0.78** [0.74, 0.82] | 0.70 |
| T3 | hard puzzles | 1,674 / 335 | 0.55 [0.52, 0.58] | **0.94** |
| BT3 | engine games | 285 / 185 | 0.75 [0.70, 0.81] | 0.72 |
| BT3 | hard puzzles | 1,704 / 232 | 0.43 [0.38, 0.48] | **0.93** |
| t82-swa (Sandmann et al.) | engine games | 506 / 276 | 0.71 [0.67, 0.74] | 0.61 |
| t82-swa (Sandmann et al.) | hard puzzles | 2,501 / 494 | 0.56 [0.53, 0.58] | **0.93** |

Robustness of the lc0-original result:
- It holds at 100 and 200 cp thresholds (0.84, 0.82).
- It holds for true material sacrifices of at least 2 pawns (brake 0.81, value 0.56, n = 495).
- In a cross-validated logistic model on games, adding the brake raises AUC from 0.79 (board features, policy,
  value) to 0.84. On puzzles it adds nothing.
- The brake's advantage over the value head on games is network-dependent. It is large on lc0-original and T3,
  smaller on t82-swa, and within the confidence interval on BT3. With t82-swa's looser p ≥ 2% filter, the two
  tie (0.66 vs 0.66).

**Human games (D2.3).**
- Among 1,204 sacrifice candidates from Lichess games, the brake's AUC is 0.85 [0.83, 0.87].
- On the 312 sacrifices humans actually played it is 0.85, while the value head is at chance (0.49).
- The policy without the brake also reaches 0.85 here, so in human play the brake is accurate but not uniquely
  informative.

**Sound, or just shallow? (D6.1; Fig. 3).**
- Puzzle solutions might be deeper than game sacrifices, so we re-searched every candidate with Stockfish at
  depths 1–20.
- We define the *judgement depth* J as the shallowest depth from which Stockfish's verdict stays fixed through
  depth 16. Bins were fixed before looking at the results.
- Labels are stable: 94.7% agreement with the original labels, and 6% flip at depth 20 without changing the AUCs.

| lc0-original, engine games | n (unsound) | brake | value |
|---|---|---|---|
| J 1–2 (shallow) | 321 (217) | **0.96** [0.94, 0.98] | 0.73 |
| J 3–6 | 102 (29) | 0.85 [0.76, 0.91] | 0.77 |
| J 7–16 (deep) | 484 (165) | **0.77** [0.72, 0.81] | 0.60 |

![Fig. 3. Brake and value-head AUC for unsound sacrifices, by Stockfish judgement depth. Left: engine games; right: hard puzzles (lc0-original).](figs/f3_depth.png)

What the depth split shows:
- **Partly a shallow-refutation detector.** The brake is near-perfect when a 1–2 ply search already refutes the
  sacrifice, and it fires harder on sound sacrifices whose soundness needs a deep search (Spearman ρ = +0.27
  within sound moves).
- **But not only that.** On deep cases it is still well above chance, and it beats the value head in every
  stratum.
- **The puzzle blindness is not a depth effect.** The brake is at chance in every puzzle stratum. Reweighting
  puzzles to the games' depth × label mix leaves it at 0.49. Sandmann et al.'s network shows the same pattern:
  games 0.84 shallow vs 0.66 deep, puzzles 0.51–0.54 in every stratum.

**Interpretation.**
- The brake has learned which sacrifices fail in real games, especially those that fail quickly.
- Puzzles are selected precisely for sacrifices that resemble failing ones yet work, so the brake carries no
  information there.
- The value head, which effectively looks one move deeper, is excellent there.
- Forgotten puzzles are what happens when a prior fitted to game statistics meets positions selected against it,
  with no arbitration from the component that would get them right.

## 8. Where the brake comes from

**Along a training run (D4.1–D4.2).**
- We converted 12 checkpoints of Lc0 run 1 (`test80`, 0.48M–10.5M steps).
- The brake is present from the first checkpoint, recovering 52–64% of A1 against 1–5% for random units. Its
  functional size is constant.
- Its unit identity settles slowly: overlap with the final top 30 rises from 14 to 30 units.
- Its accuracy in games does *not* rise with training: 0.78 early, 0.61 at 8.5–8.9M steps, 0.72 at the end. It
  tracks how narrowly the brake fires on sacrifice squares (ρ = 0.89), not its size.
- Run 1 started from a pretrained network, so it cannot show the brake's first appearance.

**From scratch (D4.6; Fig. 5).** Run 3 (`test90`) re-initialises (weight correlation about 0 with its
predecessor). Over its first checkpoints:
1. There is no brake at initialisation.
2. A diffuse veto appears, with game AUC 0.67–0.72.
3. The D1-type brake then crystallises at #900225–#900285: sacrifice trigger z = 1.2, target-square enrichment
   rising from 1 to 3.3, and units that settle.
4. It crystallises together with an over-braking dip: A1 peaks at 1,198 of 12,000, and output solving falls below
   the lens.
5. Solving then recovers from 0.13 to 0.40.

This is one seed, ending at a weak network.

![Fig. 5. Brake formation in a from-scratch run (test90): A1 size, target-square enrichment, sacrifice selectivity and game AUC across early checkpoints.](figs/f5_scratch.png)

**The data sets the prior: fine-tuning (D4.5, D4.5b; Fig. 4).**
- Method: fine-tune lc0-original for 2,000 steps on a mix of CCRL positions and puzzle solutions. Three seeds;
  puzzle fraction f from 0 to 1.
- **The same 30 units become a puzzle-soundness detector.** Puzzle AUC rises from 0.52 to 0.93 at f = 0.1 and to
  0.94 at f ≥ 0.3. Held-out puzzle solving rises from 0.70 to 0.91–0.97.
- **The normal-play cost is small** unless normal-play data is dropped: 6.5 cp per position at f = 0.3 against
  4.5 cp for CCRL-only fine-tuning, but 33 cp at f = 1.
- Seeds agree within 0.02, and all McNemar p < 5×10⁻⁶.
- The brake encodes "sacrifices like this usually fail" because that is true in the data, and changing the data
  rewrites it within 2,000 steps.

![Fig. 4. Fine-tuning dose curve: brake puzzle/game AUC, held-out solving and normal-play cost vs puzzle fraction (3 seeds).](figs/f4_dose.png)

## 9. Arbitration: policy vs value, and a fix

**Complementary blind spots (D5.1–D5.2).**
- Method: in 50,000 positions, compare the policy's top move P with the value head's choice V among the policy's
  top 5.
- They disagree in 37% of CCRL positions, 27% of human positions and 25% of puzzle positions.
- In decided cases V is right 49% of the time in CCRL, 55% in human games and 97% in puzzles.
- V wins mainly when its move is a sacrifice (97%, +692 cp) or a check.

**No internal arbiter (D5.3).** Linear probes on the residual stream for "trust the value head here" reach AUC
0.68–0.75. But they mostly detect the *source* of the position (AUC 0.86–0.98), and within one source they fall
to 0.42–0.71. We found no internal signal beyond the value head's own margin.

**The confident-value gate (D5.4, D6.2; Fig. 6).**
- Rule: play V instead of P only when q(V) − q(P) > 0.05.
- The threshold was chosen on lc0-original (selection half) and applied unchanged to the other networks.
- On lc0-original's fresh puzzles, the first-move solve rate rises from 73.4% to 96.1%. It changes 9% of CCRL
  moves at −0.24 cp per position. Always playing V changes 36% of moves at +3.7 cp
  (D6.2's rerun; D5.4 measured +3.8 cp).

Full-solution (every move of the puzzle line) solve rates, policy → gate, and CCRL cost:

| network | 10k set | fresh hard puzzles | CCRL moves changed | CCRL cost, cp [95% CI] |
|---|---|---|---|---|
| lc0-original | 88.6 → 95.9% | 73.4 → 95.8% | 9.3% | −0.2 [−2.1, 1.7] |
| BT3-768x15x24h | 91.6 → 96.7% | 85.8 → 97.5% | 9.5% | −1.0 [−2.7, 0.7] |
| T3-512x15x16h | 89.8 → 96.3% | 80.6 → 96.5% | 9.1% | −1.0 [−2.7, 0.8] |
| T1-512x15x8h | 87.9 → 95.3% | 75.1 → 95.3% | 10.1% | −1.5 [−3.6, 0.6] |
| T1-256x10 | 80.4 → 91.6% | 53.5 → 84.5% | 13.4% | +1.5 [−0.9, 3.9] |
| t82-swa (Sandmann et al.) | 88.5 → 96.0% | 75.5 → 96.2% | 8.7% | +0.1 [−1.5, 1.9] |

How to read this table:
- Every gain over the policy is significant (McNemar p below float precision), including on Sandmann et al.'s
  network, where the gate was not tuned either.
- Full-solution and first-move gains are within 0.3 points of each other. The policy's failure is essentially a
  first-move failure.
- Against always playing V, the gate is tied or slightly better on the 10k set. It is slightly worse (−0.3 to
  −0.4 points) on fresh puzzles for the two T1 networks.
- For comparison, Sandmann et al.'s steering reaches 92.4% on the 10k set for lc0-original. A plain value check
  over the policy's top 3 reaches 95.2%.

![Fig. 6. Left: full-solution solve rate, policy vs gate, per network, on the 10k and fresh sets. Right: normal-play cost of always taking the value-best move vs the gate.](figs/f6_gate.png)

**Brake release helps a little more (Exp 29).** On fresh hard puzzles, zeroing the top-10 brake units before the
value check gains 3.6, 1.9 and 1.2 points at k = 3, 4 and 5. It gains 182, 95 and 62 puzzles while losing at
most 2, and costs 0.1–0.3 cp per position. Release combined with the value check is the best puzzle solver we
found (97.6% first move on the 10k set), but it costs +4.3 cp in normal play, so the gate is the better
trade-off.

## 10. Negative and null results

- **Human difficulty (D2.2).** Given board features, Stockfish and Leela's policy and value, the brake adds only
  ΔR² = +0.004 [0.003, 0.005] to predicting a puzzle's human rating. It is not stronger for sacrifice puzzles.
  Strongly braked solutions are, if anything, rated slightly *easier* than predicted.
- **Human-imitation networks (D2.4).** In Maia-1 we found no Leela-like brake. This is a weak test: Maia-1 uses
  CNN channels, not transformer FFN units.
- **Interventions that did not beat the value check (Exps 16, 17, 20, 25, 26).**
  - Ablating the FFN13 drivers: 89.3% vs 88.9% for random units.
  - An answer-free attention-head lever gains under 1 point, and so does a random head boosted equally.
- **No arbiter probe (D5.3)**; see Section 9.
- **Self-play base rate (D4.3).** In 500 local self-play games per checkpoint, sacrifices work 75–81% of the
  time with no trend and no correlation with the brake. This is a weak test: 1-node local self-play, not the run's
  real games.

## 11. Limitations

- **Network identity.** Most mechanistic analyses (Sections 4–5) were done on `lc0-original`, not on Sandmann et
  al.'s network. The headline brake measurements (Exp 30, Exp 31, depth split, gate) were repeated on their
  network: the brake is present there but less accurate in games.
- **Engine labels.** "Sound" means at most a 50 cp loss at Stockfish depth 16. The depth split shows this label
  is stable, but sound and unsound are engine-relative.
- **First-move definitions in Exp 30.** The cross-network forgotten sets use first-move rather than full-PV
  definitions.
- **Small sets.** BT3 has 107 held-out forgotten moves. The t82-swa A1 set has 178.
- **One from-scratch seed.** D4.6 is one run ending at a weak network. The fine-tuning results use one learning
  rate and one step count.
- **Partial mechanism.** The brake is measured at the move's target square. The FFN13 driver population was
  characterised only in lc0-original.
- **Stockfish noise.** Normal-play costs carry about 0.3 cp of run-to-run Stockfish noise.
- **Literature check.** Our literature check is a first pass (Appendix C).

## 12. Conclusion

The safety prior that makes Leela forget puzzles is a small, identifiable circuit:
- about 30 last-layer units;
- triggered by the network's own sacrifice-like forcing moves;
- acting on the target square;
- competing there with look-ahead.

Every Lc0 network we tested builds one, each from its own units. It is accurate in the games it was trained on,
partly because many unsound sacrifices fail quickly, and it is blind on puzzles, which are selected against it.
Training data, not architecture, sets it, and a little puzzle data rewrites it. The value head covers its blind
spot, and a one-line confidence gate gives most of the benefit of both at no measurable cost in normal play.
"Learned priors override look-ahead" is therefore not a failure of the network. It is a specialist working outside
its domain without a referee.

---

## Appendix A. Reproducibility map

All code and results are in the repository under `research/`.

| section | experiments | code | results |
|---|---|---|---|
| 4–5, 7 (Exp 31) | D1 Exps 1–31 | `d1/run_exp*.py` | `d1/RESULTS.md`, `d1/REPORT_direction1.md` |
| corrected value readout | D1 fix | `d1_fix/run_exp4*_fixed.py` | `d1_fix/RESULTS.md` |
| 6 (universality) | D3 | `d3/` | `d3/RESULTS.md` |
| 7 (human games), 10 | D2 | `d2/` | `d2/RESULTS.md` |
| 8 | D4.0–D4.6 | `d4/` | `d4/RESULTS.md` |
| 9 | D5, D6.2 | `d5/`, `d6/run_d6_2.py` | `d5/RESULTS.md`, `d6/RESULTS.md` |
| 7 (depth split) | D6.1 | `d6/run_d6_1.py`, `d6/analyze_d6_1.py` | `d6/RESULTS.md` |
| Sandmann et al. network | D4.1–D4.2, D6.3 | `d4/run_d4_1.py`, `d6/run_d6_3.py` | `d4/RESULTS.md`, `d6/RESULTS.md` |

## Appendix B. Corrections made during the project

- The value readout in D1 Exps 4/4b applied a double softmax. Margin-0 and argmax results are unchanged, and the
  corrected margin results are in `d1_fix/RESULTS.md`. All D5/D6 numbers use the correct readout.
- An earlier draft named the main network `t82-swa-7464000`. It is `lc0-original` (5.23M steps, squared ReLU).
- Exp 8's "FFN11/12 feed the brake" was a zero-ablation artefact and was withdrawn.
- Exp 23's "builds up from encoder9" was board content at the target square (Exp 27).
- Exp 20's random-head control was rerun at matched strength (Exp 26). The lever shows no specificity.

## Appendix C. Literature checked

See `research/LITREVIEW.md`. The closest prior works are Sandmann et al. (arXiv 2508.21380, v5), Lin et al. (arXiv
2604.10158), Jenner et al. (arXiv 2406.00877), McGrath et al. (arXiv 2111.09259), Gurnee et al. (arXiv
2401.12181) and Ruoss et al. (arXiv 2402.04494). Full texts of the first two still need a careful read for
overlap.

## Questions for reviewers

1. Is the central framing ("a specialist without a referee") supported, or does the depth result (Section 7)
   undercut the claim that the brake detects *soundness*?
2. Is the network-identity issue (main analyses on `lc0-original`, not Sandmann et al.'s network) handled well
   enough, or should Sections 4–5 be redone on their network?
3. Which results are weakest, and which should be cut for a workshop or conference length paper?
4. Are any claims stated more strongly than the tables support?
