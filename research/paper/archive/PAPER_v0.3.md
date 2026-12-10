---
title: "A Brake in the Last Layer: The Game-Statistics Prior Behind a Chess Network's Forgotten Tactics"
date: "Draft v0.3, 2026-12-10. Internal review copy. Not for distribution."
---

# A Brake in the Last Layer: The Game-Statistics Prior Behind a Chess Network's Forgotten Tactics

*Draft v0.3 (2026-12-10). Internal review copy; not for distribution. Authors: [to be added]. Changes from v0.1
and v0.2 are listed at the end.*

## Abstract

Leela Chess Zero's transformer policy networks often hold the correct tactical move in their middle layers and
drop it in the last layer. Sandmann et al. call these positions *forgotten puzzles* and attribute them to learned
safety priors, without locating the priors or measuring whether they help. We do both.

**The brake.** In a 768x15x24h Lc0 network, a concentrated minority of last-layer feed-forward units implements
the override. We call this the *brake*.
- Thirty of 1,024 units, holding 41% of the attribution, recover 72–75% of forgotten moves when switched off and
  break no solved puzzles.
- The brake fires on the target square of the network's own captures and checks, and acts on that move almost
  exclusively.
- The published steering fix works mainly by silencing it.

**Other networks.** Five other Lc0 networks, including the one Sandmann et al. used, have a functionally
equivalent brake: 30 units, mostly local to the target square, move-specific and capture-selective. Each network
builds it from different units, and its strength varies. On Sandmann et al.'s network we also replicate the brake's
causal drivers and its near-independence from look-ahead.

**What the brake knows.** It encodes the statistics of sacrifices that fail in real games, especially those that
fail *quickly*.
- Among sacrifices the network takes seriously in engine games, it flags those that fail by more than 50 cp at
  AUC 0.96 when 1–2 plies of search refute them, and 0.77 when a deep search is needed. The value head's
  figures are 0.73 and 0.60.
- On hard puzzles, which are selected for sacrifices that look like failures yet work, it is at chance at every
  depth.

**The data sets it.** Fine-tuning on 10% puzzle data for 2,000 steps rewrites the same units into a puzzle
detector: puzzle AUC rises from 0.52 to 0.93.

**A fix.** The value head is right where the brake is blind. A search-free gate plays the value head's preferred
move among the policy's top 5 only when its value margin exceeds 0.05.
- It was tuned on one network and transfers unchanged to five others.
- It raises full-solution puzzle accuracy by 5–11 points on a standard 10k set and by 12–31 points on fresh hard
  puzzles.
- It changes 9–13% of moves in engine-game positions, at a cost indistinguishable from zero.
- In 400 no-search games per network it beats the plain policy by +97 Elo [72, 123] on the main network and
  +70 Elo [47, 92] on Sandmann et al.'s.

---

## 1. Introduction

Lc0, the strongest neural chess engine, has learned look-ahead: it represents future moves of the principal line
and uses them causally (Jenner et al., 2024). Sandmann et al. (2025, v5 2026) showed that this algorithm does not
determine behaviour. In many puzzles the correct move is the policy's top choice in the middle layers and is then
overridden at the output, even though look-ahead runs normally. Steering against a "safety" concept recovers
71.7% of these forgotten puzzles.

Sandmann et al. leave open:
- which components implement the override;
- whether the prior "usually helps", as they assert;
- whether it is specific to one network;
- where it comes from.

Our contributions:

1. **Localisation (Section 4).** On one network we identify a concentrated set of 30 last-layer FFN units, the
   *brake*. It fires on the target square of the network's own forcing move and pushes down that move. It writes
   to the same token as the look-ahead signal, and the two look-ahead heads we tested hardly interact with it.
2. **Functional equivalence across networks (Section 5).** Five other Lc0 networks, including Sandmann et al.'s,
   have a brake with the same causal signature. It is built from different units and varies in strength. Our
   multi-network claim is about function. Beyond that, the causal drivers and the near-independence from
   look-ahead are replicated on Sandmann et al.'s network with an identical protocol. The finer analyses
   (why particular puzzles are forgotten) are on the main network only.
3. **What the prior encodes (Section 6).** The brake is a *game-statistics prior*, not a soundness oracle.
   - It is highly accurate on game sacrifices that fail quickly, less so on those that need deep search, and
     at chance on puzzles at every search depth.
   - In engine games it is more informative than the value head in every depth stratum on our main network.
     On Sandmann et al.'s network the advantage is smaller and depends on the candidate filter.
4. **The data sets it (Section 7).** A small amount of puzzle data in fine-tuning rewrites the same units into a
   puzzle detector at small cost in normal play.
5. **A transferable fix (Section 8).** A confidence-gated value check exploits the complementary blind spots of
   the policy brake and the value head. It transfers across six networks without retuning, and wins games
   against the plain policy.

Every number in this paper comes from a script and a results file in the accompanying repository (Appendix A).

## 2. Related work

**Look-ahead and its override.**
- Jenner et al. (2024) found that Lc0 represents future optimal moves, moved by specific attention heads; Cruz
  (2025) extends this.
- Sandmann et al. (arXiv 2508.21380) introduced forgotten puzzles and safety priors. They name no components,
  give no centipawn evidence, and list implementation and multi-network causal analysis as future work.

**Sparse decompositions.**
- Lin et al. (arXiv 2604.10158) decompose Lc0 with transcoders and sparse attention replacements, arguing that
  single neurons are uninterpretable.
- The brake shows that in the last FFN, which writes almost directly to the policy (Section 3), a small neuron
  set can carry a selective causal effect.

**Training dynamics.** McGrath et al. (2022) probed concept acquisition in AlphaZero. Our fine-tuning result is
a causal complement for one circuit.

**Suppression neurons.** Gurnee et al. (2024) describe late-layer suppression neurons in GPT-2 and neurons
universal across seeds. The brake is a suppression-like set whose *function*, not its units, recurs across
networks.

**Searchless play.** Ruoss et al. (2024) showed that value-based move selection can beat policy-only play. Our
contribution is not the idea of consulting the value head. It is a high-confidence gate, its cross-network
transfer, and its measured cost.

## 3. Setup

**Networks.**
- Main network: `lc0-original`, a 768x15x24h Lc0 transformer (5.23M steps, squared-ReLU FFN, 15 post-LayerNorm
  blocks, smolgen, attention policy head).
  - The last block's skip connection is effectively unused (Exp 1), so the policy is computed by the last FFN
    (1,024 units).
- Sandmann et al.'s network: `768x15x24h-t82-swa-7464000` (7.46M steps, mish FFN), "t82-swa" below.
- Others: BT3-768x15x24h, T3-512x15x16h, T1-512x15x8h, T1-256x10.

**Puzzles.** Lichess puzzles in four sets:
- the 10,000-puzzle evaluation set of Sandmann et al. ("10k");
- a 12,000-puzzle hard pool for the forgotten sets;
- 5,000 fresh harder puzzles ("fresh");
- 3,781 forgotten puzzles on the main network (group A: correct move top-1 after `encoder13`, not at the
  output) and 3,781 solved ones (group C).

**Normal play.** CCRL engine-game positions. Lichess human-game positions are used in Section 6.

**Labels.**
- A move *works* if it loses at most 50 cp to Stockfish's best move at depth 16.
- Section 6 tests 100 and 200 cp thresholds and depths up to 20.

**Sacrifice candidates.**
- 4,807 captures or checks onto squares where the moving piece can be lost, from engine games and hard puzzles.
- Main set: those the policy takes seriously with the brake off (p ≥ 5%).
- Brake score: the move's log-probability gain when the brake is zeroed.
- Value score: −q after the move.

**Protocol.**
- Units and thresholds are chosen on selection halves and reported on held-out halves.
- Intervals are 95% bootstrap. Paired solve rates use exact McNemar tests. Seeds are fixed.
- A double-softmax error in an early value readout was corrected. Rank-based results were unaffected, and margin
  results were rerun (Appendix F).

## 4. The brake (main network)

**A concentrated minority of units (Exp 2; Fig. 1).**
- Method: rank FFN14 units by attribution to logit(T) − logit(Q) on group A's selection half.
- The top 30 hold 41% of the total attribution. Zeroing them recovers 75% of held-out group A, and 45% of a
  group never used for selection (forgotten before `encoder13`).
- They break 0 solved puzzles and change 6% of normal-game moves.
- Thirty random units recover about 2%.
- The effect is graded, not all-or-nothing: about 52% with the top 10 and 88% with the top 100 (Fig. 1).
- First-order mediation of the published steering vector concentrates on the same units.
- Switching the brake off raises 10k solving from 88.6% to 90.4–91.9%, but the normal-game moves that change are
  about 50 cp worse on average (Exp 3). It is a prior that is usually right in normal play.

![Fig. 1. Switching off the top-k override units vs random units (main network). Left: forgotten puzzles recovered (A held-out; B never used for selection). Right: normal-play top moves changed.](figs/f1_topk.png)

**It fires on our own forcing move's target square (Exp 6; Fig. 2).**
- The strongest units fire 20–50× above area share on the tactical move's target square, and also on attacked
  enemy pieces and the enemy king zone. They do not fire on our own king zone or attacked pieces.
- Their correlation with Stockfish's "opponent threats" term, the concept Sandmann et al. steer with, is −0.04.

![Fig. 2. Where the top-10 brake units fire on forgotten puzzles: activation share / area share, by square type (main network).](figs/f2_squares.png)

**It acts on that move (Exp 7).**
- Releasing the brake on the target-square token alone gives +1.09 of the full +1.20 logit gain for T.
- It is move-specific: +1.10 for T, +0.32 for other moves to the same square, +0.04 for all other moves.

**Its input is a sacrifice detector (Exps 10–12).**
- About 10 FFN13 units at the target square drive the brake. Zeroing them flips 26.5% of group A and 0.1% of
  group C.
- They respond to a rook or queen landing with capture or check on a square the opponent controls and we do not
  defend.

**Look-ahead writes to the same token (Exp 7).**
- Cutting the two look-ahead relay heads we identified (L12H12 and L13H3, which carry information from the third
  move's target to the first) barely changes the brake.
- Holding the brake fixed removes only about 8% of their look-ahead effect.
- So these two pathways act largely independently on the same token.
- We did not test other look-ahead pathways, so "independent" is a claim about these heads only.
- Choosing the relay heads afresh on a selection half (D6.5) picks the same two heads and reproduces the 8%.

More mechanism (why particular puzzles are forgotten, Exps 13–27) is in Appendix B.

## 5. The same function in other networks

**Exp 30.** We repeated the localisation on the same 12,000 puzzles in five more networks with first-move
definitions: A1 means T is top-1 at the penultimate lens readout but not at the output. Units were ranked on a
selection half; results are on the held-out half.

| | lc0-original | BT3 | T3 | T1-512 | T1-256 | **t82-swa** |
|---|---|---|---|---|---|---|
| A1 held-out n | 699 | 107 | 207 | 455 | 218 | 89 |
| top-30 off: A1 recovered | 72% | 72% | 77% | 75% | 71% | 64% |
| random 30 off | 9% | 10% | 8% | 2% | 9% | 1–3% |
| top-100 off | 89% | — | — | — | — | 82% |
| solved puzzles broken | 0.0% | 0.0% | 0.1% | 0.3% | 3.3% | 0.25% |
| normal moves changed (random 30) | 6.0% (5.2%) | 2.9% (3.2%) | 4.0% (2.8%) | 8.3% (4.0%) | 11.3% (5.9%) | 5.8% (3–5%) |
| share of effect at target square | 91% | 77% | 88% | 95% | 82% | 87% |
| logit gain: T / same square / other | 1.08 / 0.32 / 0.03 | 0.65 / 0.56 / 0.01 | 0.78 / 0.30 / 0.14 | 1.32 / 0.89 / 0.16 | 1.07 / 0.55 / 0.05 | 0.54 / 0.05 / 0.007 |
| activation z: capture / quiet targets | 0.79 / 0.04 | 0.21 / −0.03 | 0.31 / 0.03 | 1.00 / 0.09 | 1.31 / 0.04 | 0.35 / 0.00 |

What the table shows:
- In every network, 30 last-layer units recover most first-move forgotten moves, break almost nothing, act
  mostly at the target square, push down the move itself far more than anything else, and fire on capture
  targets rather than quiet ones.
- On Sandmann et al.'s network the brake has the same signature at about half the logit strength.

**The mechanism on Sandmann et al.'s network (D6.5).** We used the same protocol on both networks. Every choice
was made on a selection half and evaluated on held-out puzzles.

| | main network | t82-swa |
|---|---|---|
| top-10 FFN13 drivers zeroed at the target square: brake drop | 29% (random: −2 to 2%) | 47% (random: −1 to 1%) |
| drivers zeroed: forgotten moves recovered | 9.2% (random 1.7–2.6%) | 12.4% (random 2.2–4.5%) |
| own look-ahead relay heads (chosen by t1→t3 attention) | L13H3, L12H12 | L12H9, L14H16 |
| cutting t1→t3 in those heads: Δ(logit T − logit Q) | −0.98 (control cut −0.15) | −0.77 (control cut −0.11) |
| share of that effect flowing through the brake | 8.1% | 6.7% |

- Both networks have causal FFN13 drivers of the brake.
- Both have their own look-ahead heads that act on T almost entirely outside the brake.
- The driver effect on behaviour is modest (3–5× random). Gradient selection on the matched protocol recovers
  less than the D1 driver analysis did on the main network (Exps 10–12), which used a different selection and
  population.
- The held-out sets on t82-swa are small (89 forgotten moves; 83 with a usable third move).

**Different units.**
- Across networks, about a quarter of last-layer units have a correlated partner in every other network (r > 0.5;
  at most 2.5% after a random rotation). These are mostly "own piece on this square" bookkeeping units.
- Brake units have only typical universality: a median percentile of 0.38–0.59.
- The brake is a convergent function built from network-specific units (details in Appendix C).

**First-move vs full-solution definitions (D6.6).**
- Exp 30 uses first-move definitions. To check that this choice does not drive the result, we built Sandmann
  et al.'s full-solution forgotten set on the 10k set: the penultimate readout plays the whole line but the
  output does not.
- The two definitions overlap heavily: 81% (main network) and 70% (t82-swa) of full-solution forgotten puzzles
  are also first-move forgotten.
- Zeroing the brake restores the *whole line* in:
  - 49% of full-solution forgotten puzzles on the main network (n = 306; random 30 units: 4–5%);
  - 28% on t82-swa (n = 53; random: 4–9%).
- It breaks 0.6% of solved puzzles.
- These rates are lower than on the hard pool, whose forgotten puzzles are selected harder.
- On t82-swa our penultimate readout solves only 21% of full lines, so that set is small.
- The held-out Exp 30 sets for BT3 (107) and t82-swa (89) are also small, so the recovery percentages there are
  approximate.

## 6. What the prior knows: game statistics, mostly fast refutations

**Sacrifices are judged at different depths (D6.1; Fig. 3).**
- Method: we searched every candidate with Stockfish at depths 1–20. We define the *judgement depth* J as the
  shallowest depth from which Stockfish's works/fails verdict stays fixed through depth 16. Bins were fixed before
  looking at results.
- Labels are stable: 94.7% agreement with the original labels, and 6% flip at depth 20 without changing the AUCs.

AUC for flagging sacrifices that fail (> 50 cp loss), among those the network takes seriously (p ≥ 5%). The n
column gives the main network first and t82-swa second:

| | n (fail) | **main network** brake | value | **t82-swa** brake | value |
|---|---|---|---|---|---|
| games, J 1–2 (refuted at once) | 321 (217) / 215 (111) | **0.96** [0.94, 0.98] | 0.73 | **0.84** [0.78, 0.89] | 0.70 |
| games, J 3–6 | 102 (29) / 87 (17) | 0.85 [0.76, 0.91] | 0.77 | 0.75 [0.57, 0.90] | 0.75 |
| games, J 7–16 (needs deep search) | 484 (165) / 401 (113) | 0.77 [0.72, 0.81] | 0.60 | 0.66 [0.60, 0.72] | 0.62 |
| games, all | 1005 (454) / 782 (276) | 0.83 [0.81, 0.86] | 0.63 | 0.71 [0.67, 0.74] | 0.61 |
| hard puzzles, all | 3107 (573) / 2995 (494) | 0.50 [0.47, 0.52] | **0.93** | 0.56 [0.53, 0.58] | **0.93** |
| hard puzzles, by stratum | | 0.44–0.48 | 0.85–0.99 | 0.51–0.54 | 0.85–0.99 |

![Fig. 3. Brake and value-head AUC for sacrifices that fail, by Stockfish judgement depth (main network). Left: engine games; right: hard puzzles.](figs/f3_depth.png)

**Reading.**
- **The brake encodes how game sacrifices fail, most of all how they fail quickly.**
  - It is near-perfect on sacrifices refuted within 1–2 plies, and weaker but above chance on those that need
    depth 7 or more.
  - Among sound sacrifices it fires harder on those whose soundness only a deep search reveals (Spearman ρ =
    +0.27). These are the ones a shallow look would condemn.
  - It is not a soundness oracle.
- **On games it beats the value head at every depth on the main network.** On t82-swa it leads in the shallow
  and deep strata but ties in the middle one, with wide intervals.
  - With t82-swa's own looser filter (p ≥ 2%), brake and value tie overall (0.66 vs 0.66).
  - "More informative than the value head" is therefore a main-network result, and a filter-dependent one on
    Sandmann et al.'s network.
- **On puzzles it is at chance at every depth.** Reweighting puzzles to the games' depth × label mix leaves it at
  0.49 on the main network, so its blindness on puzzles is not explained by how deep their refutations are.

**Label and population robustness (main network).**
- The game result holds at 100 and 200 cp thresholds (0.84 and 0.82), and on the depth-20 label (0.82).
- It holds for true material sacrifices of at least 2 pawns (brake 0.81, value 0.56, n = 495).
- It holds on 1,204 sacrifice candidates from Lichess human games (0.85 [0.83, 0.87]). There the brake-free
  policy reaches the same AUC, so the brake is accurate but not uniquely informative in human play.
- It replicates in T3 (games 0.78 vs value 0.70; puzzles 0.55 vs 0.94) and BT3 (0.75 vs 0.72; 0.43 vs 0.93).

**Interpretation.** Puzzles are selected precisely for sacrifices that resemble failing ones yet work, so a prior
fitted to game statistics carries no information there. The value head, which evaluates the position after the
move, is the component that is right in that regime. Forgotten puzzles are what this prior produces outside its
training distribution when nothing arbitrates between it and the value head.

## 7. The data sets the prior

**Fine-tuning rewrites the same units (D4.5, D4.5b; Fig. 4).**
- Method: fine-tune the main network for 2,000 steps on CCRL positions mixed with a puzzle fraction f. Three
  seeds; f from 0 to 1; policy loss only.
- With f = 0.1, the *same* 30 units become a puzzle detector: puzzle AUC rises from 0.52 to 0.93, and held-out
  puzzle solving from 0.70 to 0.91.
- Normal-play cost: 6.5 cp per position at f = 0.3, against 4.5 cp for CCRL-only fine-tuning. Dropping normal
  data entirely (f = 1) costs 33 cp and lowers the brake's game AUC to 0.69.
- Seeds agree within 0.02; all McNemar p < 5×10⁻⁶.
- The brake encodes "sacrifices like this usually fail" because that is true of the data, and a little
  different data rewrites it.

![Fig. 4. Fine-tuning dose curve (3 seeds): brake puzzle and game AUC, held-out solving and normal-play cost vs puzzle fraction.](figs/f4_dose.png)

**Along training (exploratory; Appendix D).**
- In a pretrained-start run (`test80`, 12 checkpoints) the brake is present throughout. Its game accuracy tracks
  how narrowly it fires on sacrifice squares, not training time.
- In the one public from-scratch run (`test90`) it is absent at initialisation and appears in two stages: a
  diffuse veto, then the target-square brake.
- That run is a single seed ending at a weak network. We report it as exploratory: Lc0 has published no second
  from-scratch run, and training one is beyond our compute.

## 8. A fix: a confidence-gated value check

**Complementary blind spots (D5).**
- In 50,000 positions, the policy's top move P and the value head's choice V among the policy's top 5 disagree in
  25–37% of positions.
- When they disagree, V is right 49% of the time in engine games, 55% in human games and 97% in puzzles. V wins
  mainly when its move is a sacrifice or a check.
- We found no internal "trust the value head" signal beyond the value margin itself: residual probes mostly detect
  where a position comes from (Appendix E).

**The gate.**
- Rule: play V instead of P only when q(V) − q(P) > 0.05.
- The threshold was chosen on the main network's selection half and applied unchanged to the other five.
- Scoring is full-solution: every move of the puzzle line must be right.

| network | 10k | fresh hard | CCRL changed | CCRL cost, cp [95% CI] |
|---|---|---|---|---|
| lc0-original | 88.6 → 95.9% | 73.4 → 95.8% | 9.3% | −0.2 [−2.1, 1.7] |
| BT3-768x15x24h | 91.6 → 96.7% | 85.8 → 97.5% | 9.5% | −1.0 [−2.7, 0.7] |
| T3-512x15x16h | 89.8 → 96.3% | 80.6 → 96.5% | 9.1% | −1.0 [−2.7, 0.8] |
| T1-512x15x8h | 87.9 → 95.3% | 75.1 → 95.3% | 10.1% | −1.5 [−3.6, 0.6] |
| T1-256x10 | 80.4 → 91.6% | 53.5 → 84.5% | 13.4% | +1.5 [−0.9, 3.9] |
| t82-swa | 88.5 → 96.0% | 75.5 → 96.2% | 8.7% | +0.1 [−1.5, 1.9] |

How to read the table:
- All gains over the policy are significant (exact McNemar, p below float precision).
- Full-solution and first-move gains agree within 0.3 points, so the policy's failure is a first-move failure.
- Always playing V gives the same puzzle gains but changes 35–40% of normal moves at +0.7 to +4.5 cp.
- For reference, on the main network Sandmann et al.'s steering reaches 92.4% on 10k.
- The costs are centipawn differences on fixed positions at depth 16, with about 0.3 cp of run-to-run noise.

**Playing strength (D6.4).**
- Setup: the gate player plays the plain policy of the same network, with no search on either side, from 200
  balanced CCRL starts with colours swapped (400 games per network). All games ended by rule; none needed
  adjudication.

| network | W / D / L for the gate | score [95% CI] | Elo [95% CI] | gate moves changed |
|---|---|---|---|---|
| lc0-original | 175 / 159 / 66 | 0.636 [0.603, 0.670] | **+97** [+72, +123] | 7.7% |
| t82-swa | 150 / 179 / 71 | 0.599 [0.568, 0.630] | **+70** [+47, +92] | 6.8% |

- The gate is not merely free in normal play: in games it is clearly stronger than the policy it corrects.
- Two caveats:
  - The gate spends up to 6 forward passes per move against 1.
  - Searchless self-play Elo says nothing about Lc0 with MCTS, where the policy is only a prior.

![Fig. 6. Full-solution solve rate, policy vs gate, and normal-play cost of always-V vs the gate, per network.](figs/f6_gate.png)

## 9. Limitations

- **Mechanism depth varies by network.** Units, square locality, move specificity and capture selectivity are
  measured in all six networks. Drivers and the look-ahead interaction are measured in two networks (main and
  t82-swa). The analyses of *why particular puzzles* are forgotten (Appendix B) are on the main network only.
- **Definitions.** Cross-network forgotten sets use first-move definitions. The full-solution check (D6.6) was
  run on two networks only.
- **Engine labels.** "Works" is relative to Stockfish at depth 16 and 50 cp. Section 6 tests depths 1–20 and 100
  and 200 cp, but the labels remain engine-relative.
- **Small sets.** The held-out forgotten sets for BT3 and t82-swa have 107 and 89 moves.
- **Training dynamics.** The from-scratch evidence is one seed. The fine-tuning uses one learning rate and step
  count.
- **Playing strength.** Strength is measured in searchless self-play with unequal compute, not under MCTS.

## 10. Conclusion

The safety prior behind forgotten puzzles is a small, identifiable last-layer circuit:
- fired by the network's own sacrifice-like forcing moves;
- acting on that move's target square;
- sharing the token with look-ahead.

Six Lc0 networks implement it, each with its own units. It encodes how sacrifices fail in real games, especially
how they fail quickly, which makes it useful in games and blind on puzzles that are selected against it. Data,
not architecture, sets it, and the value head covers its blind spot. "Learned priors override look-ahead" is less
a failure of the algorithm than a specialist working outside its domain without a referee, and a one-line
confidence gate provides that referee at no measurable cost on engine-game positions.

---

## Appendix A. Reproducibility map

All code and results are in the repository under `research/`.

| section | experiments | code | results |
|---|---|---|---|
| 4, App. B | D1 Exps 1–27 | `d1/run_exp*.py` | `d1/RESULTS.md`, `d1/REPORT_direction1.md` |
| 5 | D1 Exp 30; D4 (t82-swa) | `d1/run_exp30.py`, `d4/run_d4_1.py`, `d4/run_d4_4.py` | `d1/results/exp30_*`, `d4/results/exp30/`, `d4/RESULTS.md` |
| 5, App. C | D3 | `d3/` | `d3/RESULTS.md` |
| 6 | D1 Exp 31, D2.3, D6.1, D6.3a | `d1/run_exp31*.py`, `d2/`, `d6/run_d6_1.py`, `d6/run_d6_3.py` | `d1/RESULTS.md`, `d2/RESULTS.md`, `d6/RESULTS.md` |
| 7, App. D | D4.1–D4.6 | `d4/` | `d4/RESULTS.md` |
| 8, App. E | D5, D6.2, D6.3b, D6.4 | `d5/`, `d6/run_d6_2.py`, `d6/run_d6_3.py`, `d6/run_d6_4_match.py` | `d5/RESULTS.md`, `d6/RESULTS.md` |
| 5 (t82-swa mechanism, definitions) | D6.5, D6.6 | `d6/run_d6_5_mech.py`, `d6/run_d6_6_fullpv.py` | `d6/RESULTS.md` |
| App. F | D1 fix | `d1_fix/` | `d1_fix/RESULTS.md` |

## Appendix B. More mechanism on the main network (Exps 13–27)

- **Two causes of forgetting, in roughly equal shares.**
  - Forgotten puzzles have a 1.6× stronger brake at the target square.
  - They also have weaker direct support for T.
- **Where the extra brake comes from.** In 1,077 matched forgotten/solved pairs, patching the solved partner's
  residual at the target square closes 55% of the brake difference at `encoder12` and 82% at `encoder13`.
  - 36% is closed by the input planes alone, so part of the difference is board content (mainly the captured
    piece).
  - Last-block heads L14H1 and L14H3 add about 20% each.
- **Answer-free check.** When the last layers overturn the `encoder13` favourite, Stockfish agrees with the
  override 46% of the time in normal games against 8% for the overturned move. In puzzles the figures are 78% and
  19%.
- **Brake release with a value check (Exp 29).** On fresh hard puzzles, releasing the top-10 brake units before a
  value check over the top k gains 3.6, 1.9 and 1.2 points at k = 3, 4 and 5. It gains 182, 95 and 62 puzzles and
  loses at most 2, at a cost of 0.1–0.3 cp. It is the best puzzle solver we found (97.6% first move on 10k), but
  it costs 4.3 cp in normal play, so the gate is the better trade-off.

## Appendix C. Universality (D3)

- **Data.** 20,000 positions × 13 squares = 260,000 shared tokens across five networks.
- **Universal units.** The share of units with r > 0.5 to a partner in every other network is 19–26% (random
  rotation: 0.1–2.4%).
- **Causal size.** Universality correlates with causal size (Spearman ρ 0.16–0.43). Zeroing a universal unit
  changes 2–4× more normal moves than zeroing a random unit.
- **What the top universal clusters are.** Of the top 50 universal clusters, 32 are "own piece on this square" or
  "own king zone".
- **Transfer.** A ridge map transfers last-layer representations between networks (token R² 0.68–0.69).
  Transplanting the main network's brake values into BT3 or T3 makes them solve *more* of its forgotten puzzles
  (+3.0 and +5.8 points), so the forgetting does not transfer.

## Appendix D. Training dynamics (exploratory)

- **Pretrained-start run `test80`, 12 checkpoints from 0.48M to 10.5M steps.**
  - The brake is present at every checkpoint: the top 30 recover 52–64% of A1, against 1–5% for random units.
  - Its units settle slowly: overlap with the final brake rises from 14 to 30 units.
  - Its game AUC is 0.78 early, 0.61 at 8.5–8.9M steps and 0.72 at the end. It tracks trigger selectivity
    (ρ = 0.89), not training time.
- **From-scratch run `test90`, one seed.**
  1. There is no brake at initialisation.
  2. A diffuse veto appears, with game AUC 0.67–0.72.
  3. The target-square brake then crystallises (enrichment rising from 1 to 3.3), together with an over-braking
     dip.
  4. Solving then recovers from 0.13 to 0.40.

![Fig. D1. Brake formation in the from-scratch run (single seed; exploratory).](figs/f5_scratch.png)

## Appendix E. Negative and null results

- **Human difficulty (D2.2).** The brake adds ΔR² = +0.004 [0.003, 0.005] to predicting a puzzle's human rating,
  given board, engine, policy and value features.
- **Human-imitation networks (D2.4).** No Leela-like brake in Maia-1. This is a weak test: CNN channels are not
  transformer FFN units.
- **Arbiter probe (D5.3).** Residual probes for "trust the value head" reach AUC 0.68–0.75, but they detect the
  position's source at 0.86–0.98 and fall to 0.42–0.71 within one source.
- **Interventions (Exps 16, 17, 20, 25, 26).**
  - Ablating the FFN13 drivers barely beats random units on puzzles (89.3% vs 88.9%).
  - An answer-free head lever gains under 1 point, and so does a random head boosted equally.
- **Self-play base rate (D4.3).** In 1-node local self-play, sacrifices work 75–81% of the time, with no trend.

## Appendix F. Corrections

- An early value readout applied a double softmax. Corrected margin results are in `d1_fix/RESULTS.md`, and all
  gate numbers use the correct readout.
- An earlier internal draft misnamed the main network as `t82-swa-7464000`.
- Withdrawn or narrowed during the project:
  - Exp 8's "FFN11/12 feed the brake" (an ablation artefact);
  - Exp 23's "builds up from encoder9" (board content, Exp 27);
  - Exp 20's head lever (no specificity at matched strength, Exp 26).

## Appendix G. Literature

See `research/LITREVIEW.md`.

---

### Changes in v0.3

- New experiments from the review:
  - the gate's playing strength in games (D6.4; +97 and +70 Elo);
  - drivers and look-ahead independence on Sandmann et al.'s network with a matched protocol (D6.5);
  - first-move vs full-solution forgotten definitions (D6.6).
- Updated the abstract, contributions, Sections 4, 5 and 8, and the limitations accordingly.

### Changes from v0.1

- Reframed the brake as a game-statistics prior, strongest on fast refutations, and led Section 6 with the depth
  split, shown for both networks side by side.
- Replaced "most of the override" with a concentrated minority holding 41% of attribution, plus the top-10 and
  top-100 curve.
- Scoped look-ahead independence to the two tested heads.
- Scoped the multi-network claim to function, and added the t82-swa mechanism signature (locality, move
  specificity, capture selectivity, drivers) to the Exp 30 table.
- Moved label sensitivity into the main text.
- Marked the from-scratch result as exploratory and moved it to Appendix D.
- Moved universality details, extra mechanism and negative results to appendices.
- Cut the reviewer-questions block.
