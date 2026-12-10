---
title: "A Brake in the Last Layer: The Game-Statistics Prior Behind a Chess Network's Forgotten Tactics"
date: "Draft v0.4, 2026-12-10. Internal review copy. Not for distribution."
---

# A Brake in the Last Layer: The Game-Statistics Prior Behind a Chess Network's Forgotten Tactics

*Draft v0.4 (2026-12-10). Internal review copy; not for distribution. Authors: [to be added]. Changes from v0.1,
v0.2 and v0.3 are listed at the end.*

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
- The moves it suppresses are moves humans rarely play: brake pressure tracks how unlikely a human-imitation
  model finds the solution (partial coefficient −0.25), and forgotten puzzles are 6× enriched in sacrifices.

**The data sets it.** Fine-tuning on 10% puzzle data for 2,000 steps recalibrates the brake's output: on puzzles,
the same units' AUC rises from 0.52 to 0.93. In a from-scratch training run, a diffuse veto forms before any
look-ahead is detectable; the target-square brake localises when look-ahead appears.

**A fix.** The value head is right where the brake is blind. A search-free gate plays the value head's preferred
move among the policy's top 5 only when its value margin exceeds 0.05.
- It was tuned on one network and transfers unchanged to five others.
- It raises full-solution puzzle accuracy by 5–11 points on a standard 10k set and by 12–31 points on fresh hard
  puzzles.
- It changes 9–13% of moves in engine-game positions, at a cost indistinguishable from zero.
- In 400 no-search games per network it beats the plain policy by +97 Elo [72, 123] on the main network and
  +70 Elo [47, 92] on Sandmann et al.'s.
- At a matched budget it beats Lc0's own search: 95.6% vs 86.7% for 6-node MCTS on fresh hard puzzles.
- With search, the brake matters little: MCTS solves every brake-forgotten puzzle by 64 nodes, and removing the
  brake changes game strength by no more than about ±15 Elo at 32–256 nodes.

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
4. **The data sets it (Section 7).** The suppressed moves are the ones humans rarely play. A small amount of
   puzzle data in fine-tuning recalibrates the brake's output at small cost in normal play. In a from-scratch
   run a diffuse veto forms before look-ahead, and the brake localises as look-ahead appears.
5. **A transferable fix (Section 8).** A confidence-gated value check exploits the complementary blind spots of
   the policy brake and the value head. It transfers across six networks without retuning, wins games against
   the plain policy, and beats Lc0's MCTS at a matched budget. With modest search the brake's puzzle cost
   disappears.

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
a causal complement for one circuit, and our from-scratch timeline orders the circuit against the emergence of
look-ahead.

**Human-like play.** Maia (McIlroy-Young et al., 2020) imitates human moves at a given rating. We use it as a
behavioural yardstick for which moves are unusual in human play.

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

**How many units? (D7.3, k-sweep.)** We zeroed the top k units (k = 30, 60, 100, 200) and k random units
ranked below 200, and solved 1,500 fresh hard puzzles at 1 node in Lc0 itself (full line).

| k | main: solve gain (fixed/broken) | main: normal moves changed | t82-swa: solve gain (fixed/broken) | t82-swa: normal moves changed |
|---|---|---|---|---|
| 30 | +15.9 pts (239/0) | 7.1% | +6.1 pts (97/6) | 7.1% |
| 60 | +19.9 (301/2) | 13.1% | +10.4 (162/6) | 9.8% |
| 100 | +21.4 (324/3) | 20.6% | +11.2 (190/22) | 12.5% |
| 200 | +22.3 (341/6) | 28.2% | +14.4 (232/16) | 16.0% |
| random 30 / 200 | +0.1 / −9.9 | 4.2% / 16.9% | −0.7 / −7.8 | 2.7% / 10.4% |

- On the main network the brake is concentrated: most of the gain comes from the top 30 units and it levels off
  by 60–100.
- On t82-swa the gain keeps rising with k, but even 200 units (+14.4) do not reach the main network's top 30.
  At equal disturbance (7.1% of normal moves changed) the main network gains 16 points and t82-swa 6.
- The weaker t82-swa brake is therefore partly a matter of localisation: its brake is spread over more units.
- Random units never help, and at k = 200 they break about 150 solved puzzles.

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

**The suppressed moves are moves humans rarely play (D7.2).**
- Method: 15,000 puzzles, first solution move. *Brake pressure* is log p(solution | brake off) − log p(solution |
  brake on). We compare it with Maia (McIlroy-Young et al., 2020), a network trained to imitate human players of
  a given rating, and with the puzzle's Lichess rating. Controls: the brake-free policy's probability for the
  move, solution length, number of legal moves, and puzzle set. 95% bootstrap CIs over puzzles.

| | main network | t82-swa |
|---|---|---|
| Spearman(pressure, log P_Maia-1500(solution)) | −0.55 [−0.56, −0.54] | −0.27 [−0.28, −0.25] |
| same, with controls (std. coefficient) | −0.25 [−0.27, −0.24] | −0.17 [−0.19, −0.15] |
| Spearman(pressure, Lichess rating), raw / with controls | +0.24 / −0.01 | +0.23 / −0.04 |
| rating gap, brake-forgotten − solved (adjusted) | +91 [58, 123] | +34 [−5, 72] |

- The brake pushes hardest on moves that a human would not play in a game. This holds after controlling for how
  likely the network finds the move without the brake, and for Maia at 1100, 1500 and 1900 alike.
- Brake-forgotten moves are *game-unusual*, not merely hard. On the main network Maia-1500 plays them as its top
  choice 11% of the time, less often than the moves of puzzles the network fails for other reasons (16%), even
  though those puzzles are rated 250 points harder.
- Puzzle difficulty for solvers, who know a tactic exists, is only weakly tied to the brake: the raw correlation
  disappears with controls.
- Themes (selected on one half of the puzzles, odds ratios on the other): brake-forgotten puzzles are enriched in
  sacrifices (6.3× main / 5.7× t82-swa), attraction (5.5× / 3.9×) and mates in 3–4 (4–6×). They are depleted in
  hanging pieces (0.10×) and short tactics (0.48×).
- Maia learned from human games and Lc0 from self-play. "Human-like" here means that both share the same
  game-statistics prior, not that Lc0 learned from humans. This replaces our earlier weak null on Maia-1's CNN
  channels (v0.3, Appendix E), which compared components rather than behaviour.

**Fine-tuning recalibrates the brake's output (D4.5, D4.5b; Fig. 4).**
- Method: fine-tune the main network for 2,000 steps on CCRL positions mixed with a puzzle fraction f. Three
  seeds; f from 0 to 1; policy loss only.
- With f = 0.1, fine-tuning recalibrates the output of the *same* 30 units: their puzzle AUC rises from 0.52 to
  0.93, and held-out puzzle solving from 0.70 to 0.91.
- Normal-play cost: 6.5 cp per position at f = 0.3, against 4.5 cp for CCRL-only fine-tuning. Dropping normal
  data entirely (f = 1) costs 33 cp and lowers the brake's game AUC to 0.69.
- Seeds agree within 0.02; all McNemar p < 5×10⁻⁶.
- The brake encodes "sacrifices like this usually fail" because that is true of the data, and a little
  different data shifts it.

![Fig. 4. Fine-tuning dose curve (3 seeds): brake puzzle and game AUC, held-out solving and normal-play cost vs puzzle fraction.](figs/f4_dose.png)

**The brake forms before look-ahead, and localises as look-ahead appears (D4.6, D7.3; Fig. 5).**
- Run: `test90`, Lc0's one public from-scratch run (BT4, 15 layers), 14 checkpoints plus a pretrained reference.
- Brake stages (D4.6): none at initialisation (#900015–#900105); a diffuse veto with game AUC 0.67–0.72
  (#900135–#900200); a localised, target-square brake from #900225 (enrichment 1 → 3.3), with an over-braking
  dip at #900255.
- Look-ahead was measured at every checkpoint in two ways. A linear probe for the target square of the third
  move, in the style of Jenner et al. (per square, best layer, trained and tested on disjoint puzzles; majority
  baseline 0.06). And the relay-head protocol of Section 5: cutting t1→t3 attention in the checkpoint's own relay
  heads vs cutting another key.

| checkpoint | brake stage | first-move solve | look-ahead probe | relay cut Δgap | control cut |
|---|---|---|---|---|---|
| #900015–#900105 | none | 0.09–0.14 | 0.17–0.20 | 0.00 | 0.00–0.02 |
| #900135–#900200 | diffuse veto | 0.16–0.35 | 0.18–0.23 | 0.00 | −0.01–0.04 |
| #900225 | localised | 0.135 | 0.225 | 0.00 | 0.03 |
| #900255 | over-braking dip | 0.118 | **0.459** | −0.01 | 0.01 |
| #900285 | localised | 0.142 | 0.512 | −0.13 | −0.03 |
| #900320–#900434 | localised | 0.24–0.37 | 0.54–0.58 | **−0.67 to −0.80** | −0.11 to −0.13 |
| references: lc0-original / t82-swa / #900000 | | 0.70 / 0.72 / 0.89 | 0.79 / 0.83 / 0.93 | −1.01 / −1.27 / −1.21 | −0.27 / −0.20 / −0.06 |

- **The diffuse veto precedes look-ahead.** Through #900200 the probe stays at its early floor and cutting the
  relay heads does nothing. The first brake cannot be suppressing look-ahead, because there is none yet: it acts
  on surface statistics of the move.
- **The localised brake and look-ahead appear together.** The probe jumps at #900255, the relay heads become
  causal at #900285, and by #900320 their effect is about 6× the control. The over-braking dip falls exactly at
  the probe jump. Checkpoints are 15–50k steps apart, so we cannot say which comes first.
- Every trained reference network shows both a strong probe and a strong relay effect.
- A reading consistent with these data: the prior is learned first as a statistic about moves, then re-expressed
  at the target square once look-ahead begins to propose forcing lines for it to veto.
- In a pretrained-start run (`test80`, 12 checkpoints; Appendix D) the brake is present throughout, and its game
  accuracy tracks how narrowly it fires on sacrifice squares, not training time.
- This is one seed ending at a weak network (solve 0.37). Lc0 has published no second from-scratch run, and
  training one is beyond our compute.

![Fig. 5. From-scratch run test90: look-ahead probe and first-move solve (left), and the effect of cutting the relay heads vs a control cut (right), across checkpoints. Shading: diffuse veto (amber), localised brake (blue).](figs/f7_emerge.png)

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
- It spends up to 6 forward passes per move against 1; the next comparison matches that budget.

![Fig. 6. Full-solution solve rate, policy vs gate, and normal-play cost of always-V vs the gate, per network.](figs/f6_gate.png)

**The gate against search at a matched budget (D7.3).** Is the gain simply more compute? We ran Lc0's own MCTS
(Lc0 0.33, CUDA) on the same 1,500 fresh hard puzzles, full-solution scoring.

| network | policy | MCTS 2 | MCTS 4 | MCTS 6 | MCTS 8 | MCTS 16 | gate (≤ 6 passes) |
|---|---|---|---|---|---|---|---|
| lc0-original | 72.7% | 85.9% | 86.5% | 86.7% [84.9, 88.5] | 87.3% | 91.9% | **95.6%** [94.5, 96.6] |
| t82-swa | 74.8% | 85.7% | 85.7% | 85.8% [83.9, 87.6] | 87.0% | 91.5% | **96.1%** [95.1, 97.0] |

- Against 6-node MCTS the gate solves 145 puzzles that search misses and misses 11 that search solves on the main
  network (McNemar p ≈ 5×10⁻³¹); on t82-swa, 162 vs 8 (p ≈ 2×10⁻³⁸).
- It still beats 16-node MCTS: 71 vs 15 (p ≈ 7×10⁻¹⁰) and 82 vs 14 (p ≈ 7×10⁻¹³).
- Search spends its early nodes below the policy's favourite, the move the brake has left on top. The gate spends
  its passes on the value head's verdict for the move the brake pushed down.

**What search does with the brake (D7.1).** We removed the brake from the weights themselves (top-30 units zeroed
in the second FFN matrix; matches the hooked model to ≤ 1.7×10⁻³ in logits) and ran the edited networks in Lc0.

| nodes | main: original → brake off | t82-swa: original → brake off |
|---|---|---|
| 1 | 72.7 → 88.7% (+15.9; 239 fixed / 0 broken) | 74.8 → 81.0% (+6.2; 98 / 5) |
| 16 | 91.9 → 96.3% (+4.4) | 91.8 → 95.1% (+3.3) |
| 64 | 97.1 → 98.8% (+1.7) | 97.1 → 98.3% (+1.2) |
| 256 | 99.1 → 99.5% (+0.4, p = 0.07) | 99.1 → 99.4% (+0.3, p = 0.22) |

- Search repairs the brake's damage quickly. MCTS solves every brake-forgotten puzzle by 64 nodes: they are easier
  for search than the network's other failures.
- Games (brake-off vs original, 200 colour-swapped CCRL starts, 400 games, adjudication at 200 plies):

| network | 1 node | 32 nodes | 256 nodes | random-30 control, 1 / 256 nodes |
|---|---|---|---|---|
| lc0-original | −21 [−49, +6] | +10 [−9, +30] | −2 [−16, +10] | −4 [−26, +17] / 0 [−19, +19] |
| t82-swa | −10 [−32, +13] | +5 [−13, +23] | +9 [−4, +22] | +5 [−10, +21] / +3 [−10, +19] |

- At 1 node the point estimates are negative on both networks, consistent with the ~50 cp cost of removing the
  brake on normal moves (Exp 3), though 400 games are too few to confirm an effect of about 15 Elo.
- Under search (32–256 nodes) any game-play Elo difference is bounded within roughly ±15 Elo.
- So the brake is a searchless-policy phenomenon. Without search it may earn a little in play (removing it gives
  negative point estimates) and costs puzzles; once Lc0 searches it is nearly irrelevant. The gate is a fix for the policy, not for the engine.

## 9. Limitations

- **Mechanism depth varies by network.** Units, square locality, move specificity and capture selectivity are
  measured in all six networks. Drivers and the look-ahead interaction are measured in two networks (main and
  t82-swa). The analyses of *why particular puzzles* are forgotten (Appendix B) are on the main network only.
- **Definitions.** Cross-network forgotten sets use first-move definitions. The full-solution check (D6.6) was
  run on two networks only.
- **Engine labels.** "Works" is relative to Stockfish at depth 16 and 50 cp. Section 6 tests depths 1–20 and 100
  and 200 cp, but the labels remain engine-relative.
- **Small sets.** The held-out forgotten sets for BT3 and t82-swa have 107 and 89 moves.
- **Training dynamics.** The from-scratch evidence is one seed, at 15–50k-step checkpoint spacing, ending at a
  weak network. The fine-tuning uses one learning rate and step count.
- **Playing strength.** The gate's Elo is measured in searchless self-play. Its puzzle advantage over MCTS is
  measured at matched compute (2–16 nodes), but we did not play the gate inside MCTS. Brake removal under MCTS
  is tested in games only up to 256 nodes and 400 games per setting, which resolves about ±15 Elo.
- **Human comparison.** Maia is one family of human-imitation models, trained on Lichess games; the comparison is
  behavioural and says nothing about components.

## 10. Discussion and conclusion

**Capability present but unused.** On a forgotten puzzle the network already holds everything needed to
solve it:
- the middle layers rank the solution first;
- look-ahead representations of the line are present and causal (Section 5);
- the value head prefers the solution (97% of policy–value disagreements on puzzles);
- two nodes of search already add 13 points (72.7% → 85.9% on the main network).

What fails is arbitration. The last layer applies a prior about which moves work in games, and nothing in a
single forward pass asks whether this position is an exception. This changes what "the network can't see the
tactic" means. The tactic is computed and then overruled. Diagnostics that look only at outputs will
under-estimate what such networks know, and fixes are cheap when they route an existing signal (the value head)
rather than teach a new one. The training run fits the same picture. The veto is learned before the network can
look ahead, so it starts as a prior about moves rather than a reaction to computed lines. Once look-ahead
appears, the brake localises onto the squares that look-ahead points at.

**Conclusion.** The safety prior behind forgotten puzzles is a small, identifiable last-layer circuit:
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
| 5 (k-sweep), 7 (emergence), 8 (matched MCTS) | D7.3 | `d7/run_d7_3_batch.py` | `d7/results/d7_3_*.csv`, `d7/RESULTS.md` |
| 7 (human-likeness) | D7.2 | `d7/run_d7_2_human.py`, `d7/analyze_d7_2.py` | `d7/RESULTS.md` |
| 8 (search with the brake removed) | D7.1 | `d7/brake_net.py`, `d7/run_d7_1_search.py`, `d7/analyze_d7_1.py` | `d7/results/d7_1*`, `d7/RESULTS.md` |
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

## Appendix D. Training dynamics (supplementary)

- **Pretrained-start run `test80`, 12 checkpoints from 0.48M to 10.5M steps.**
  - The brake is present at every checkpoint: the top 30 recover 52–64% of A1, against 1–5% for random units.
  - Its units settle slowly: overlap with the final brake rises from 14 to 30 units.
  - Its game AUC is 0.78 early, 0.61 at 8.5–8.9M steps and 0.72 at the end. It tracks trigger selectivity
    (ρ = 0.89), not training time.
- **From-scratch run `test90`, one seed.** Brake stages as measured in D4.6 (the look-ahead timeline is in
  Section 7): no brake at initialisation; a diffuse veto with game AUC 0.67–0.72; then the target-square brake
  (enrichment rising from 1 to 3.3), together with an over-braking dip; solving then recovers from 0.13 to 0.40
  on the D4 puzzle set.

![Fig. D1. Brake formation in the from-scratch run (single seed).](figs/f5_scratch.png)

## Appendix E. Negative and null results

- **Human difficulty (D2.2).** The brake adds ΔR² = +0.004 [0.003, 0.005] to predicting a puzzle's human rating,
  given board, engine, policy and value features.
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

### Changes in v0.4

- New experiments (D7), after which experiments were frozen:
  - human-likeness of the brake with Maia (D7.2), folded into Section 7; it replaces the weak Maia-1 CNN null in
    Appendix E;
  - the from-scratch run promoted from Appendix D into Section 7, with a look-ahead timeline (probe and relay-head
    cut at every checkpoint, D7.3);
  - real Lc0 search on brake-off weights (D7.1) and the gate against matched-budget MCTS (D7.3), folded into
    Section 8;
  - a k-sweep of brake size on both networks (D7.3), in Section 5.
- Softened "rewrites the same units into a puzzle detector" to "recalibrates the brake's output".
- The 1-node brake-off Elo is reported as negative point estimates that 400 games cannot confirm, not as "no
  cost".
- Added a "capability present but unused" discussion to Section 10; updated the abstract, contributions and
  limitations.

### Changes in v0.3

- New experiments from the review:
  - the gate's playing strength in games (D6.4; +97 and +70 Elo);
  - drivers and look-ahead independence on Sandmann et al.'s network with a matched protocol (D6.5);
  - first-move vs full-solution forgotten definitions (D6.6).
- Updated the abstract, contributions, Sections 4, 5 and 8, and the limitations accordingly.

### Changes from v0.1,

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
