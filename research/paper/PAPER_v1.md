---
title: "A Brake in the Last Layer: The Game-Statistics Prior Behind a Chess Network's Forgotten Tactics"
date: "Submission draft v1.8.1, 2026-12-14."
---

# A Brake in the Last Layer: The Game-Statistics Prior Behind a Chess Network's Forgotten Tactics

*Authors: [to be added]*

## Abstract

Leela Chess Zero's transformer policy networks often rank the correct tactical move first in their middle layers
and drop it at the output; Sandmann et al. attribute these forgotten puzzles to learned safety priors, without
locating them or measuring when they help. In the network Sandmann et al. analysed, 30 of 1,024
last-layer feed-forward units, holding 40% of the positive attribution, implement most of the override: zeroing
them recovers 75% of held-out forgotten moves, against 2% for 30 random units, and these units act almost entirely
on the target square of the network's own forcing move. Five other Lc0 networks have a functionally similar brake, built
from different units (64–77% recovered). The brake is a game-statistics prior. On engine-game sacrifices it
flags failures at AUC 0.96 when Stockfish settles them at depth 1–2 and 0.77 when deep search is needed (value
head: 0.73 and 0.60). On puzzles it is much weaker than the value head (0.68 vs 0.92 on a puzzle set no network
selected) and points the wrong way on the puzzles the network itself forgets (0.29).
The moves it suppresses are moves humans rarely play; fine-tuning with 10% puzzle data raises the brake units'
puzzle AUC from 0.52 to 0.93; and in a from-scratch run a diffuse veto forms before any look-ahead is detectable.
A 1-ply confidence-gated value check (at most 6 forward passes) uses the value head where the brake is weak.
Without retuning it raises full-solution accuracy by 5–11 points on a 10k-puzzle benchmark and 12–31 points on
fresh hard puzzles enriched for the main network's own failures across six networks, solves 95.6% of them against
83.6% for Lc0's MCTS with the same six network evaluations (main network), and
beats the plain policy by +97 Elo (main network) and +70 Elo (t82-swa) over 400 games each.

---

## 1. Introduction

Leela Chess Zero (Lc0) has learned a form of look-ahead. Its transformer policy network represents future moves
of the principal line and uses them causally (Jenner et al., 2024). Sandmann et al. (2025) showed that this
algorithm does not fully determine behaviour. On many Lichess puzzles a logit lens finds the correct move ranked
first in the middle layers, yet the output ranks something else, even though look-ahead runs normally. Steering
against a "safety" concept recovers 71.7% of these forgotten puzzles. They also report that forgotten puzzles
are dominated by sacrifices, that the value head prefers the correct move in 97.0% of them, and that enough MCTS
recovers them. They state as limitations that they "do not provide a precise mechanistic description of how
these priors are implemented" and that their causal analyses use a single network. Four questions remain open:
which components implement the override, whether the prior behind it actually helps, whether it is specific to
one network, and where it comes from.

We answer these questions with causal interventions on six Lc0 networks, engine-labelled sacrifices from games
and puzzles, fine-tuning, a from-scratch training run, and games played with and without search. The override
turns out to be a small set of last-layer units, which we call the *brake*. It encodes how sacrifices fail in
real games and is useful there. On puzzles it is weak, and on the puzzles the network forgets, which were
selected by its own failures, it points the wrong way. The value head is accurate where the brake is weak, and a gate that consults it only when it is
confident fixes most forgotten puzzles.

We make five contributions. Contributions 1–3 establish the mechanism.
Contribution 4 asks where it comes from: fine-tuning shows that the training distribution sets its calibration,
and one from-scratch run adds exploratory evidence. Contribution 5 shows that the
failure can be fixed without removing the prior.

1. **Localisation (Section 4).** In the main network, the one Sandmann et al. analysed, 30 last-layer feed-forward units implement most of the
   override. They fire on the target square of the network's own forcing move, push down that move almost
   exclusively, and write to the same token as the look-ahead signal while barely interacting with the two
   look-ahead heads we tested.
2. **Functional similarity across networks (Section 5).** Five other Lc0 networks have a brake with a similar
   causal signature, built from different units and varying in strength and concentration. The drivers, and the
   brake's near-independence from the network's own two look-ahead relay heads, replicate on a second network
   under an identical protocol.
3. **What the prior encodes (Section 6).** The brake is a game-statistics prior, not a soundness oracle. On
   engine-game sacrifices it flags failures well, best when they fail quickly, and on the main network better
   than the value head and the rest of the policy. On puzzles it is much weaker than the value head, even on a set
   no network selected, and on the puzzles the network itself forgets it points the wrong way.
4. **Where it comes from (Section 7).** A little puzzle data in fine-tuning recalibrates the brake's output, and
   the moves it suppresses are moves humans rarely play. In a from-scratch run (one run; exploratory) a diffuse
   veto forms before look-ahead, and the brake localises as look-ahead appears.
5. **A transferable fix (Section 8).** Always consulting the value head fixes puzzles but changes 35–40% of
   normal moves, at 0.7–4.5 cp per position. A 1-ply value check gated on the value margin avoids that cost,
   transfers to six networks without retuning, and wins games against the plain policy. At a matched number of forward passes it beats Lc0's own
   MCTS on puzzles. Search, given 64 nodes, also repairs what the brake forgets, so the brake is primarily a
   property of the raw policy.

Every number in this paper comes from a script and a results file in the accompanying repository (Appendix A).

## 2. Related work

**Look-ahead and its override.** Jenner et al. (2024) showed that Lc0 represents the target squares of future
moves of the optimal line and that specific attention heads move this information between square tokens. Cruz
(2025) extends the analysis to other look-ahead heads and longer horizons. Sandmann et al. (2025) introduced
forgotten puzzles and the learned-prior account, measured layer-wise concept preferences, and showed that the
policy's own training target and enough search both favour the solution. They did not localise the prior or
test it causally beyond one network. We do both, and we measure when the prior is right.

**Sparse decompositions of chess networks.** Lin et al. (2026) decompose an Lc0 BT4 network with transcoders and
low-rank sparse attention and take the view that individual neurons are uninterpretable. Their case study traces
one ambiguous position to an over-evaluation of defensive dependencies, a feature-level observation related to
the prior we study. Poupart (2024) and Karvonen et al.
(2024) apply sparse dictionaries to Leela and to chess language models. Our result is at the neuron level, and
the location explains why that works here. The last feed-forward layer writes almost directly to the policy
(Section 3), so a small unit set can carry a large, selective causal effect.

**Suppression neurons.** Gurnee et al. (2024) describe late-layer suppression neurons in GPT-2 and neurons that
recur across training seeds. Lad et al. (2025) describe a final "residual sharpening" stage of inference in which
irrelevant features are suppressed to finalise the output. McDougall et al. (2023) describe an attention head that
suppresses tokens earlier layers predict, and Stolfo et al. (2024) find token-frequency neurons that push the
output toward or away from the unigram distribution, a frequency prior written in the last layers. The brake is a
suppression-like unit set of this kind in a chess policy, whose *function*, not its units, recurs across networks.

**Training dynamics.** McGrath et al. (2022) probed when human chess concepts appear during AlphaZero's
training. Our fine-tuning experiment is a causal complement for one circuit, and our checkpoint study orders that
circuit against the emergence of look-ahead.

**Human-like play.** Maia (McIlroy-Young et al., 2020) imitates human moves at a given rating. We use it as a
behavioural yardstick for how unusual a move is in human play. Recent work on skill-conditioned chess
transformers studies how skill is represented: Litman (2026) finds that higher skill conditioning in Maia-3
recruits deeper attention layers, and Jiao et al. (2026) find that Maia-2's weaker play at low skill settings
retains concept knowledge that a retrained output layer can recover. The latter parallels our finding that the
output can understate what a network computes.

**Searchless play and value arbitration.** Ruoss et al. (2024) trained searchless chess transformers on
Stockfish action values, state values and behavioural cloning, and showed that strong play is possible without
explicit search. Our gate is narrower. It consults the value head only over
the policy's top five moves and acts only when the value margin is large, which keeps most ordinary moves
unchanged. A one-step look-ahead with a value function is a classical policy-improvement step; what we add is a
margin over the policy's top five as a targeted fix for forgotten tactics.

## 3. Setup and definitions

**Networks.** The *main network* is `lc0-original`, a 768x15x24h Lc0 transformer (Monroe & Chalmers, 2024):
5.23M training steps, 15 post-LayerNorm encoder blocks with smolgen attention bias, a squared-ReLU feed-forward
network (FFN) with 1,024 hidden units, and an attention policy head. It is the network studied by Jenner et al.
(2024) and the network Sandmann et al. analyse (their Section 2.1; their released code uses it for all
experiments, including the construction of the forgotten-puzzle sets). We reproduce their clean and
steered solve rates on it exactly (88.56% and 92.46%). The second network studied in depth is
`768x15x24h-t82-swa-7464000` ("t82-swa"): 7.46M steps, Mish FFN, the T82-lineage policy network that Ruoss et
al. (2024) and Sandmann et al. use as their Elo anchor. Four more networks enter the cross-network comparison:
BT3-768x15x24h, T3-512x15x16h, T1-512x15x8h and T1-256x10.

**Why the last FFN.** In the main network the last block's skip connection carries almost nothing to the output.
Scaling its residual term by 0, 0.5 or 2 changes the top move in at most 0.2% of positions in each of our puzzle
groups and normal-play positions. The FFN's mean output norm per square is about 6,900, against about 8 for the
scaled residual. The final policy is therefore computed by the last FFN (we call it FFN14; blocks are numbered 0
to 14) from its input, and zeroing FFN14 is equivalent to reading the policy out after the last attention
sublayer (99.3% agreement with the lens readout on group A below).

**Lens readout and forgotten puzzles.** Following Sandmann et al., the *penultimate readout* applies the policy
head to the residual stream after block 13, which we implement by zeroing the last block's attention and FFN
outputs. For a puzzle with correct first move T:
- **Group A** (3,781 puzzles): Sandmann et al.'s forgotten puzzles in which T is top-1 at the penultimate readout
  but not at the output. Their forgotten set also requires the network to put more than 50% on every later move
  of the solution, so A is close to a full-solution definition.
- **Group B** (4,867): their remaining forgotten puzzles, in which T is lost before block 13. B is never used to
  select units.
- **Group C** (3,781): a sample of their solved puzzles.
- **A1 / C1**: first-move definitions used for cross-network comparison, applied identically to every network.
  A1 means T is top-1 at the penultimate readout but not at the output; C1 means T is top-1 at the output.
- We write Q for the network's actual top move and t1 for T's target square.

**Puzzle sets.** We use the following puzzle sets, all from Lichess:
- **10k**: the 10,000-puzzle evaluation set of Ruoss et al. (2024), as used by Sandmann et al.
- **Hard pool**: the union of Sandmann et al.'s forgotten and solved puzzle sets (32,249 puzzles), which passed
  their difficulty filter and come with game histories.
- **12k sample**: 12,000 puzzles drawn from the hard pool (seed 0). Used for A1/C1.
- **Fresh**: 5,000 puzzles drawn from the hard pool (seed 5), excluding the 10k set and the 10,000 hard-pool
  puzzles of the disagreement analysis on which the gate threshold was chosen (Section 8); median rating 1,527.
  Fresh is disjoint from the 10k set but not from the 12k sample: 1,800 Fresh puzzles are also in the 12k sample.

Sandmann et al.'s forgotten and solved sets were labelled by the main network's own output. The hard pool, and
with it Fresh, therefore over-represents the main network's failures: 1,332 Fresh puzzles (27%) come from the
forgotten set, and the main network's plain policy solves none of them and all 3,668 of the rest. The 10k set,
which no Lc0 network selected (53 of its puzzles are in the forgotten set), is the unselected benchmark, and we
report both.
- **Fresh-1,500**: 1,500 Fresh puzzles drawn at random (seed 0), used where Lc0's engine is run (Sections 5
  and 8). The engine runs of Section 8 also cover the whole 10k set at one node and, with search, every 10k
  puzzle that the original, brake-off or random-control variant of the network fails at one node.

Because Fresh overlaps the 12k sample, 30 puzzles of Fresh-1,500 lie in the main network's A1 selection half, on
which the brake units were ranked (5 for t82-swa). Section 5 reports the brake-removal results with them excluded.

Puzzles are always presented with their real game history, as Lc0 expects.

**Normal play.** Positions from CCRL engine games, sampled at random plies. Each experiment states its sample
size. The gate's cost is measured on 3,000 positions. Section 6 also uses Lichess human-game positions.

**Brake and value scores.** For a candidate move, the *brake score* is log p(move | brake off) − log p(move |
brake on): how much the brake suppresses it. In Sections 6 and 7 the brake is released only at the move's target
square, so the score isolates its effect on that move. The value head outputs win, draw and loss probabilities for the side
to move. For a move m, let q_after(m) = W − L of the position after m, which is from the opponent's side. We write
q(m) = −q_after(m) for the mover's expected outcome after m; the gate (Section 8) compares q across moves. For
AUCs, the *value failure score* of a move is −q(m) = q_after(m), so a higher score means a worse move for the
mover, like the brake score.

**Labels.** A move *works* if it loses at most 50 cp against Stockfish's best move at depth 16. Section 6 also
tests 100 and 200 cp thresholds and depths up to 20. A *sacrifice candidate* is a capture or check onto a square
where the moving piece can be lost. We have 4,807 such candidates from engine games and hard puzzles. The main
analysis keeps those the network takes seriously with the brake off (p ≥ 5%).

**Brake units.** On the main network the top 30 units come from one of two rankings, each made on a selection
half. Section 4 and the main-network columns of Table 4 rank units on group A. Every network-wide comparison
(Sections 5 and 7 and the brake-removal runs of Section 8) uses one protocol for all networks, ranking on
first-move A1 in the 12k sample. On the main network the two top-30 sets share 29 units.

**Protocol.** Units, thresholds and heads are always chosen on a selection half and reported on a held-out half.
Intervals are 95% bootstrap intervals. Paired solve rates use exact McNemar tests. Seeds are fixed.

## 4. The brake in the main network

**A concentrated minority of units.** We rank the 1,024 FFN14 units by their attribution to the logit gap
logit(T) − logit(Q) on group A's selection half. Attribution patching predicts real single-unit ablations almost
exactly (r = 0.998). The top 30 units hold 40% of the positive attribution. Zeroing them recovers 75% of held-out
group A and 45% of group B, which was never used for selection. Thirty random units recover about 2%. The top 30
break none of the 1,891 held-out solved puzzles in group C (one-sided 95% upper bound 0.16%) and change the top move
in 6% of 1,500 held-out CCRL positions. Group C is a weak control, since T is already the network's top move there
and removing a suppressor can only help it. The
effect is graded rather than all-or-nothing: 53% of group A is recovered with the top 10 units and 89% with the
top 100 (Fig. 1). A first-order decomposition of Sandmann et al.'s steering vector concentrates on the same
units: seven of its ten largest mediating units are among the top ten brake units, and the steering mostly
silences them.

The brake is usually right in normal play. Switching it off raises full-solution solving on the 10k set from
88.6% to 91.4% (top 30: 334 puzzles gained, 53 lost; 30 random units: 34 gained, 61 lost). But on 6,000 CCRL positions the moves that change are on average 44 cp worse by
Stockfish, and worse by at least 100 cp about five times as often as they are better (17.4% vs 3.2%).

![Fig. 1. Switching off the top-k brake units of the main network vs k random units. Left: share of forgotten puzzles recovered, on the held-out half of group A (solid) and on group B, which was never used for selection (dashed); grey, random units, group A. Right: share of normal-play top moves changed. The dotted line marks Sandmann et al.'s steering vector.](figs/f1_topk.png)

**It fires on the target square of the network's own forcing move.** On group A, the ten strongest brake units
concentrate their activation on the tactical move's target square at 3–50× its share of the board area. They also
fire on attacked enemy pieces and the enemy king zone, but not on the network's own king zone or attacked pieces
(Fig. 2). Their correlation with Stockfish's "opponent threats" term, the concept Sandmann et al. steer with, is
−0.04. The brake is a safety prior computed from the network's own forcing moves, not from the opponent's
threats.

![Fig. 2. Where the ten strongest brake units fire on forgotten puzzles (main network, group A): each unit's share of activation on a square type divided by that type's share of the board (log scale; 1 = proportional). Rows are square types relative to the side to move ("network's chosen move" is the output's top move Q); columns are unit indices.](figs/f2_squares.png)

**It acts on that move.** Releasing the brake on the target-square token alone gives +1.09 of the full +1.20
logit gain for T. The effect is move-specific: T gains +1.10, other moves to the same square +0.32, and all other
moves +0.04.

**Its input is a sacrifice detector.** About ten FFN13 units at the target square drive the brake. Replacing them by
their mean activation at the target square makes T outscore Q in 26.5% of held-out group A (30 random units: 6.4%)
and reverses the gap in 0.1% of group C. They respond to a rook or queen landing with a capture or check on a
square the opponent controls and the mover does not defend.

**Look-ahead writes to the same token, largely independently of the brake in the two heads we tested.** Two attention heads (L12H12 and L13H3) carry
information from the third move's target square to the first, the look-ahead relay of Jenner et al. Cutting that
attention entry in both heads lowers the logit gap by 1.04 (a control cut of another key: 0.14) but holding the brake fixed removes only about 8% of
the look-ahead effect. The cut also changes summed brake activation at t1 by only −2.4%, a rougher measure. Choosing relay heads afresh on a selection half picks the same two heads and reproduces the 8%. On solved puzzles the coupling is larger: cutting both heads raises the brake's activation by 15%, against 6% for the control cut, and holding the brake fixed removes 18% of the look-ahead effect (1,457 solved evaluation puzzles). There, look-ahead slightly suppresses the brake. Look-ahead and the brake thus act on the same token through largely separate pathways: the brake carries 8% of the look-ahead effect on forgotten puzzles and 18% on solved ones. We did not test other look-ahead pathways, so the
independence claim covers these two heads only. Appendix B gives further mechanism: why particular puzzles are
forgotten, and where the extra brake on them comes from.

## 5. The same function in other networks

We repeated the localisation in five more networks with the first-move definitions A1 and C1 on the 12k sample.
Units were ranked on the A1 selection half, and results are reported on the held-out half. Normal-play effects
use 2,000 CCRL positions (Table 1).

*Table 1. The brake in six networks: top-30 FFN14 units ranked on the A1 selection half of the 12k sample,
results on the held-out half; normal play on 2,000 CCRL positions.*

| | lc0-original | BT3 | T3 | T1-512 | T1-256 | t82-swa |
|---|---|---|---|---|---|---|
| FFN activation | sq. ReLU | Mish | Mish | sq. ReLU | sq. ReLU | Mish |
| penultimate first-move solve (12k) | 67% | 79% | 79% | 69% | 24% | 19% |
| A1 held-out n | 699 | 107 | 207 | 455 | 218 | 89 |
| top-30 off: A1 recovered | 72% | 72% | 77% | 75% | 71% | 64% |
| random 30 off (3-seed mean) | 9% | 10% | 8% | 2% | 9% | 2% |
| solved C1 broken by top 30 | 0.0% | 0.0% | 0.1% | 0.3% | 3.3% | 0.25% |
| normal moves: top 30 (random 30) | 6.0% (5.2%) | 2.9% (3.2%) | 4.0% (2.8%) | 8.3% (4.0%) | 11.3% (5.9%) | 5.8% (4.1%) |
| share of effect at t1 | 91% | 77% | 88% | 95% | 82% | 87% |
| logit: T / square / other | 1.08 / 0.32 / 0.03 | 0.65 / 0.55 / 0.01 | 0.78 / 0.30 / 0.14 | 1.32 / 0.89 / 0.16 | 1.07 / 0.55 / 0.05 | 0.54 / 0.05 / 0.007 |
| activation: capture / quiet | 0.79 / 0.04 | 0.21 / −0.03 | 0.31 / 0.03 | 1.00 / 0.09 | 1.31 / 0.04 | 0.35 / 0.00 |

*Notes.* T1-256 has 10 blocks. The A1 held-out sets for BT3 and t82-swa are small, so their recovery rates are
approximate. The penultimate readout is much weaker on T1-256 and t82-swa, so their A1 sets are smaller and
selected differently, and recovery rates are not strictly comparable across networks. The random-30 baseline for lc0-original (9%) is higher than the 2% of Section 4 because the
population differs (first-move A1 on the 12k sample vs Sandmann et al.'s full-solution group A) and because the
A1 baseline varies strongly across random draws (4–18% over three seeds).

In every network, 30 last-layer units recover most first-move forgotten moves, break almost no solved puzzles,
act mostly at the target square, push down the move itself far more than anything else, and fire on capture
targets rather than quiet squares. The networks differ in which units do this. About a quarter of last-layer
units have a correlated partner (r > 0.5) in every other network, against at most 2.5% after a random rotation,
but these are mostly "own piece on this square" bookkeeping units. Brake units are no more universal than typical
units (median percentile 0.38–0.59). The brake is a convergent function built from network-specific units
(Appendix C).

**How concentrated is it?** On the two networks we study in depth, we zeroed the top k units (k = 30, 60, 100,
200) and k random units ranked below 200. We then solved Fresh-1,500 at one node in Lc0 itself, scoring the full
solution, and recorded top-move changes on 1,000 CCRL positions (Table 2). Here and in Section 8, a move counts
as correct if it is the solution move or delivers mate.

*Table 2. Zeroing the top k vs k random FFN14 units: full-solution solve gain on Fresh-1,500 at one Lc0 node
(puzzles fixed / broken) and the share of top moves changed on 1,000 CCRL positions.*

| k | main: solve gain, pts (fixed / broken) | main: normal moves changed | t82-swa: solve gain, pts (fixed / broken) | t82-swa: normal moves changed |
|---|---|---|---|---|
| 30 | +15.9 (239 / 0) | 7.1% | +6.2 (98 / 5) | 7.1% |
| 60 | +19.9 (301 / 2) | 13.1% | +10.5 (163 / 5) | 9.8% |
| 100 | +21.4 (324 / 3) | 20.6% | +11.3 (191 / 21) | 12.5% |
| 200 | +22.5 (343 / 5) | 28.2% | +14.5 (233 / 15) | 16.0% |
| random 30 / 200 | +0.1 / −9.9 | 4.2% / 16.9% | −0.7 / −7.8 | 2.7% / 10.4% |

On the main network the brake is concentrated. Most of the gain comes from the top 30 units, and it levels off
by k = 60–100. On t82-swa the gain keeps rising with k, yet even 200 units (+14.5 points) fall short of the main
network's top 30 (+15.9). At equal disturbance, with 7.1% of normal moves changed at k = 30, the main network
gains 16 points and t82-swa 6. The weaker brake of t82-swa is therefore partly a matter of localisation. A
plausible architectural contributor is the activation function. Squared ReLU (main network) produces sparse,
peaked activations that favour concentration in few units, while the smooth Mish of t82-swa may spread the same
function across more of them. Table 1 does not settle this. The Mish networks BT3 and T3 recover
72% and 77% with 30 units, as many as the squared-ReLU networks, though their top-30 attribution shares (0.37)
lie at the low end of the squared-ReLU range (0.37–0.45). The networks also differ in lineage and training
length, so we offer the activation function as a hypothesis only. Zeroing is also not the same intervention in
both families: zero is a squared-ReLU unit's rest state but not a Mish unit's. On t82-swa, zeroing all 1,024 units
recovers fewer A1 moves (44%) than zeroing the top 30 (64%). Random units ranked below 200 never help here, and at
k = 200 they break 150 (main) and 117 (t82-swa) solved puzzles. Random units drawn from a wider pool can help a
little (Section 8).

Because Fresh overlaps the 12k sample (Section 3), 30 Fresh-1,500 puzzles were in the main network's A1 selection
half, and 22 of them are among the 239 fixed at k = 30. Excluding them, the top-30 gain is +14.8 points (217
fixed, 0 broken; n = 1,470). On t82-swa, excluding its 5 such puzzles gives +6.1 (96 / 5; n = 1,495). The
selection overlap changes the result little.

**The mechanism on t82-swa.** We repeated the driver and look-ahead analyses on t82-swa with one protocol for
both networks, every choice made on a selection half (Table 3).

*Table 3. Drivers and look-ahead under one protocol on both networks: first-move A1 on the 12k sample, choices on
the selection half, results on the held-out half.*

| | main network | t82-swa |
|---|---|---|
| top-10 FFN13 drivers zeroed at t1: brake drop | 29% (random −2 to 2%) | 47% (random −1 to 1%) |
| drivers zeroed: forgotten moves recovered | 9.2% (random 1.7–2.6%) | 12.4% (random 2.2–4.5%) |
| own look-ahead relay heads (by t1→t3 attention) | L13H3, L12H12 | L12H9, L14H16 |
| cutting t1→t3 in those heads: Δ(logit T − logit Q) | −0.98 (control −0.15) | −0.77 (control −0.11) |
| share of that effect flowing through the brake | 8.1% | 6.7% |

The main-network figures here (9.2% recovered, −0.98) differ from Section 4's (26.5%, −1.04) because this
protocol selects the drivers by gradient on the A1 selection half and evaluates on held-out first-move A1
puzzles, whereas Section 4 uses Sandmann et al.'s group A.

Both networks have causal FFN13 drivers of the brake, and both have their own look-ahead heads, which act on T
almost entirely outside the brake. The drivers' effect on behaviour is modest, 3–5× random. The held-out sets on
t82-swa are small (89 forgotten moves, 83 with a usable third move).

**First-move vs full-solution definitions.** We also built Sandmann et al.'s full-solution forgotten set on the
10k puzzles. The two definitions overlap heavily: 81% (main) and 70% (t82-swa) of full-solution forgotten puzzles
are also first-move forgotten. Zeroing the brake restores the whole solution line in 49% of full-solution
forgotten puzzles on the main network (n = 306; random 30 units 4–5%) and 28% on t82-swa (n = 53; random 4–9%).
It breaks 0.6% of solved puzzles (random units 0.3–0.5%). These rates are lower than on the 12k sample mainly
because the population differs: on the 10k set the brake restores the first move of only 52% of first-move
forgotten puzzles on the main network (42% on t82-swa), and requiring the rest of the line costs only about 2
points more (49%).

## 6. What the prior knows: game statistics, mostly fast refutations

Is the brake a detector of unsound sacrifices, or of sacrifices that merely look bad at shallow depth? We searched
every sacrifice candidate with Stockfish at depths 1 to 20. The *judgement depth* J of a candidate is the
shallowest depth from which Stockfish's works/fails verdict stays fixed through depth 16. Depth bins were fixed
before looking at results. The labels are stable: our depth-16 labels agree with the reference labels on 94.7%
of candidates (the rest is multi-threaded search nondeterminism), and the 6.1% of labels that flip at depth 20
leave the AUCs nearly unchanged. Sacrifice candidates come from three sources: CCRL engine games; the 10k set,
which no Lc0 network selected; and the hard pool, whose split into solved and forgotten puzzles was defined by the
main network's own output (Section 3). On the 1,584 10k candidates the depth-16 labels agree with the reference
labels on 93.1% and 6.3% flip at depth 20. Table 4 reports how well the brake score, the value score and the
brake-free policy's own probability flag the sacrifices that fail.

*Table 4. AUC for flagging sacrifices that fail (> 50 cp loss), among those the network takes seriously
(p ≥ 5% with the brake off), with 95% bootstrap CIs, by judgement depth J (J 1–2: decided at depth 1–2; J 7–16: needs
deep search). The n column gives candidates (failing) for the main network.
The policy column scores a move by −log p(move | brake off), the brake-free policy.*

| | n (fail) | main: brake | main: value | main: policy | t82-swa: brake | t82-swa: value |
|---|---|---|---|---|---|---|
| games, J 1–2 | 321 (217) | **0.96** [0.94, 0.98] | 0.73 [0.68, 0.79] | 0.84 | **0.83** [0.78, 0.89] | 0.70 |
| games, J 3–6 | 102 (29) | 0.85 [0.77, 0.91] | 0.77 [0.64, 0.89] | 0.79 | 0.75 [0.56, 0.90] | 0.75 |
| games, J 7–16 | 484 (165) | 0.77 [0.73, 0.81] | 0.60 [0.55, 0.65] | 0.70 | 0.66 [0.60, 0.72] | 0.62 |
| games, all | 1,005 (454) | 0.83 [0.81, 0.86] | 0.63 [0.59, 0.67] | 0.73 | 0.70 [0.66, 0.74] | 0.61 |
| 10k, J 1–2 | 632 (369) | 0.70 [0.65, 0.74] | 0.97 [0.96, 0.98] | 0.97 | 0.75 [0.70, 0.79] | 0.96 |
| 10k, J 3–6 | 127 (60) | 0.65 [0.55, 0.75] | 0.96 [0.93, 0.99] | 0.94 | 0.66 [0.56, 0.76] | 0.97 |
| 10k, J 7–16 | 448 (77) | 0.71 [0.65, 0.77] | 0.87 [0.82, 0.91] | 0.89 | 0.67 [0.60, 0.73] | 0.86 |
| 10k, all | 1,316 (555) | 0.68 [0.65, 0.71] | **0.92** [0.90, 0.93] | 0.92 | 0.71 [0.68, 0.74] | **0.90** |
| hard pool, all | 3,107 (573) | 0.50 [0.47, 0.52] | **0.93** [0.92, 0.94] | 0.89 | 0.56 [0.53, 0.58] | **0.93** |
| pool, solved set | 2,032 (349) | 0.57 [0.53, 0.61] | 0.94 [0.92, 0.96] | 0.95 | 0.70 [0.66, 0.73] | 0.94 |
| pool, forgotten set | 1,075 (224) | 0.29 [0.24, 0.33] | 0.91 [0.89, 0.93] | 0.65 | 0.26 [0.22, 0.31] | 0.90 |

*Notes.* Candidates for t82-swa, in row order: games 215 (111) / 87 (17) / 401 (113) / 782 (276); 10k 537 (277) / 121 (54) / 432 (64) / 1,198 (443); hard pool 2,995 (494) / 2,000 (319) / 995 (175). The depth strata exclude candidates whose
depth-16 verdict disagrees with the reference label (J = 17 by our definition, so no verdict stabilises before
depth 17): on the main network 98 game candidates (43 failing) and 109 10k candidates (49); on t82-swa 79 (35) and
108 (48). The "all" rows include them. The hard-pool rows split candidates by whether their puzzle comes from
Sandmann et al.'s solved or forgotten set, both defined by the main network's own output. Fig. 3's intervals come
from an earlier run with 1,000 resamples and differ from these in the second decimal.

![Fig. 3. Brake (blue, with 95% bootstrap CI) and value-head (orange) AUC for flagging sacrifices that fail, by Stockfish judgement depth, main network. Left: sacrifices from engine games. Right: sacrifices from the hard pool, which mixes puzzles the network solves and puzzles it forgets (Table 4 splits them). 0.5 is chance; n gives candidates (failing) per stratum.](figs/f3_depth.png)

The brake encodes how game sacrifices fail, most of all how they fail quickly (Fig. 3). It is near-perfect on
sacrifices that Stockfish settles at depth 1–2, and weaker but clearly above chance on those that need depth 7
or more. Part of this gradient is composition, since shallow strata hold far more failures. Measured against a
common reference, all sound game candidates, the three strata give 0.90, 0.82 and 0.80: the gradient persists
but flattens. Among sound game sacrifices it fires harder on those whose soundness only deep search reveals
(Spearman ρ = +0.27), which are exactly the ones a shallow look would condemn. It is not a soundness oracle.

On the main network a paired bootstrap puts the brake above the value head on games by +0.20 [0.16, 0.25] AUC
and above the brake-free policy by +0.10 [0.07, 0.13]. Both differences are significant at J 1–2 and J 7–16 but
not at J 3–6 (102 candidates, 29 failing). On t82-swa the brake beats the value head (+0.09 [0.03, 0.15]) but not
the brake-free policy (−0.03 [−0.08, 0.02]). With t82-swa's looser candidate filter (p ≥ 2%), brake and value tie
overall (0.66 vs 0.66). The brake's advantage over the rest of the policy is therefore a main-network result.

Puzzles look different. On the 10k set, which no Lc0 network selected, the brake flags failing sacrifices at
0.68 [0.65, 0.71] on the main network and 0.71 on t82-swa, with no depth gradient, while the value head reaches
0.92 and 0.90 and the brake-free policy 0.92 and 0.89. The paired gap to the value head is −0.24 [−0.26, −0.20]
on the main network. On the hard pool the main network's brake is at 0.50, but that figure mixes two populations
that the network itself defined. On puzzles from Sandmann et al.'s solved set the brake reaches 0.57 [0.53, 0.61].
On puzzles from their forgotten set it reaches 0.29 [0.24, 0.33], below chance: there it presses harder on the
sacrifices that work. t82-swa, which did not define these sets, shows the same split (0.70 and 0.26). The
forgotten set was selected for puzzles whose sound sacrifice the network suppresses, so part of its below-chance
AUC is selection. The 10k figure is the unbiased one, and it is weak rather than null. The value head, which
evaluates the position after the move, is accurate on every puzzle set (0.87–0.97 by stratum on the 10k set, 0.91
on the forgotten-set puzzles).

A failing sacrifice is not necessarily a losing one. On the main network 22% of failing game candidates, 25% on
the 10k set and 32% in the hard pool still leave the mover at 0 cp or better after the move. The label measures
the cost against the best move, which is what a policy should minimise.

The game result is robust on the main network:
- **Thresholds and labels.** It holds at 100 and 200 cp thresholds (0.84, 0.82) and on the depth-20 label (0.82).
- **True material sacrifices.** It holds for sacrifices of at least two pawns (brake 0.81, value 0.56, n = 495).
- **Human games.** On 1,204 sacrifice candidates from Lichess human games it reaches 0.85 [0.83, 0.87]. There,
  however, the brake-free policy reaches the same AUC, so in human play the brake is accurate but not uniquely
  informative.
- **Other networks.** The game-versus-puzzle pattern replicates in T3 (games 0.78 vs value 0.69; hard pool 0.55
  vs 0.94) and BT3 (0.75 vs 0.72; 0.43 vs 0.93). In both, however, the brake-free policy flags game failures about as
  well as the brake (0.75 and 0.75), so outside the main network the brake largely duplicates information the rest
  of the policy already carries, as on t82-swa.

Puzzles are selected for sacrifices that work although they resemble ones that fail, so a prior fitted to game
statistics carries little information on them, and on puzzles selected by the network's own failures it points
the wrong way by construction. Forgotten puzzles are what this prior produces outside its training distribution
when nothing arbitrates between it and the value head.

## 7. Where the prior comes from

**The suppressed moves are moves humans rarely play.** If the brake encodes game statistics, the moves it
suppresses should be rare in human games as well. On 15,000 puzzles (first solution move) we define *brake
pressure* as log p(solution | brake off) − log p(solution | brake on). We compare it with Maia (Table 5), which predicts
the probability that a human of a given rating plays a move, and with the puzzle's Lichess rating. Controls are
the brake-free policy's probability for the move, solution length, number of legal moves and puzzle set.

*Table 5. Brake pressure against human-play statistics (15,000 puzzles; 95% bootstrap CIs over puzzles).*

| | main network | t82-swa |
|---|---|---|
| Spearman(pressure, log P_Maia-1500(solution)) | −0.55 [−0.56, −0.54] | −0.27 [−0.28, −0.25] |
| same, with controls (standardised coefficient) | −0.25 [−0.27, −0.24] | −0.17 [−0.19, −0.15] |
| Spearman(pressure, Lichess rating): raw / with controls | +0.24 / −0.01 | +0.23 / −0.04 |
| rating gap, brake-forgotten − solved (adjusted) | +91 [58, 123] | +34 [−5, 72] |

The brake pushes hardest on moves a human would not play in a game. The relation holds after controlling for how
likely the network finds the move without the brake, and Maia at ratings 1100, 1500 and 1900 gives the same
picture. Brake-forgotten moves are game-unusual rather than merely hard. On the main network, Maia-1500 plays
them as its top choice 11% of the time. That is less often than it plays the solutions of puzzles the network
fails for other reasons (16%), although those puzzles are rated about 250 points harder. Puzzle difficulty for
solvers, who know a tactic exists, is only weakly tied to the brake: the raw correlation with rating largely disappears
under the controls (−0.01 [−0.03, 0.01] on the main network, −0.04 [−0.06, −0.03] on t82-swa).

The puzzle themes tell the same story. Themes were selected on one half of the puzzles, with odds ratios measured
on the other. Brake-forgotten puzzles are enriched in sacrifices (6.3× main, 5.7× t82-swa), attraction (5.5×,
3.9×) and mates in three or four moves (4–6×). They are depleted in captures of hanging pieces (0.10×) and short
tactics (0.48×). Maia learned from human games and Lc0 from self-play, so "human-like" here means that both
reflect the same statistics of which sacrifices work, not that Lc0 learned from people.

**Fine-tuning recalibrates the brake's output.** We fine-tuned the main network for 2,000 steps (policy
cross-entropy only, three seeds; puzzle targets that are sacrifice candidates by the Section 3 definition were
weighted 2×) on 20,000 positions of which a fraction f were puzzles and the rest CCRL positions (f = 1 uses
all 14,000 training puzzles). We track the 30 brake units of the A1 ranking (Section 3) through every fine-tune.
With f = 0.1 their output is recalibrated. Their AUC for unsound puzzle sacrifices rises from 0.52 to 0.93, and
held-out puzzle solving from 0.70 to 0.91 (Fig. 4). These AUCs use all 3,383 puzzle and 1,424 game candidates,
without Table 4's p ≥ 5% filter. Table 4's hard-pool AUC of 0.50 uses that filter and the group-A ranking. Across
both unit sets and both filters the base network's hard-pool AUC lies between 0.48 and 0.54. As in Table 4 this
is a mixture: for the A1 units without the filter it is 0.63 on solved-set and 0.29 on forgotten-set puzzles.
On 2,000 CCRL evaluation positions, f = 0.3 costs 6.5 cp per position against 4.5 cp for CCRL-only fine-tuning.
Dropping normal data entirely (f = 1) costs 33 cp. Every fine-tune, the CCRL-only control included, changes
29–37% of CCRL top moves and lowers the brake's game AUC from 0.83 to 0.68–0.76. Some of the game-side change is
therefore the generic drift of fine-tuning rather than the puzzle data. With puzzle data, seeds agree within 0.02 (CCRL-only:
within 0.04), and every solve-rate comparison is significant (exact McNemar, largest p = 4.9×10⁻⁶).

The change is not confined to the brake. CCRL-only fine-tuning already raises the brake units' puzzle AUC to
0.63–0.67, and with f = 0.1 the clean policy's puzzle AUC rises too (0.86 → 0.96). On puzzles from Sandmann et
al.'s forgotten set the brake units move from 0.29 to 0.86. Fine-tuning therefore shows that the brake's
calibration is set, and quickly reset, by the training distribution, together with the rest of the policy. It does
not show where the prior first came from.

![Fig. 4. Fine-tuning the main network with a fraction f of puzzle positions (three seeds; line = mean). Panels: brake AUC for unsound sacrifices in engine games and in hard puzzles; first-move solve rate on 6,000 held-out puzzles; normal-play cost in centipawns per CCRL position against the unfine-tuned network (dashed line = unfine-tuned value).](figs/f4_dose.png)

**The brake forms before look-ahead and localises as look-ahead appears (exploratory).** This analysis rests on
a single training run and is exploratory; the fine-tuning result above is the stronger evidence that the training
distribution sets the prior. Lc0 has published one from-scratch training run, `test90` (BT4 architecture, 15 blocks, 1,536 FFN units, Mish). We measured both the brake and
look-ahead along its 14 checkpoints, using two puzzle samples from Sandmann et al.'s pool: the 12k sample for the
brake, and an emergence set for look-ahead. The emergence set holds 4,000 puzzles with a solution of at least
four plies and distinct first and third target squares. The brake measurements, on the 12k sample, show three
stages:
- **Weak or no brake** early in training (#900015–#900105, after 0.3–3.4M self-play games). The top 30 recover
  0.04–0.15 of A1, above random from #900060 on (p < 0.001).
- **A diffuse veto** (#900135–#900200). A top-30 unit set suppresses lens-correct moves (A1 recovery 0.12–0.44
  vs 0.01–0.04 random) and already separates unsound from sound game sacrifices from #900150 on (game AUC 0.64–0.72, after 0.49 at
  #900135), but its
  effect is not concentrated on the target square (enrichment 1.0–1.1).
- **A localised, sacrifice-selective brake.** Localisation begins at #900225 (enrichment 1.5) and jumps to 3.3 at
  #900255, together with a dip in solving, the over-braking dip. The localised brake is causally weaker than the
  diffuse veto: the top 30 recover only 0.11–0.21 of A1, against 64–77% in mature networks.

Look-ahead was measured on the emergence set in two ways at every checkpoint (Table 6). The first is a linear probe for the
third move's target square, in the style of Jenner et al., trained and tested on disjoint halves; we report the
best layer, chosen on the test half, against a 0.06 majority baseline; the random-initialisation checkpoint
already reaches 0.17, which is the practical floor. The second is the relay-head intervention of Section 5: cutting
t1→t3 attention in each checkpoint's own relay heads, against cutting another key.

*Table 6. Brake stage and look-ahead along the from-scratch run. Solve is first-move on the emergence set. Δgap is
the change in logit(T) − logit(Q) on solved test-half puzzles (more negative = the heads matter more). Reference rows use the relay heads this protocol selects on solved puzzles: L12H12 and L13H12 for lc0-original (Section 4 uses L13H3, chosen on forgotten puzzles) and L14H16 and L12H9 for t82-swa.*

| checkpoint | brake stage | solve | look-ahead probe | relay cut Δgap | control cut Δgap |
|---|---|---|---|---|---|
| #900015–#900105 | weak or none | 0.09–0.14 | 0.17–0.20 | 0.00 | 0.00 to 0.02 |
| #900135–#900200 | diffuse veto | 0.16–0.35 | 0.18–0.23 | 0.00 | −0.01 to 0.04 |
| #900225 | localisation begins | 0.135 | 0.225 | 0.00 | 0.03 |
| #900255 | localised; over-braking dip | 0.118 | **0.459** | −0.01 | 0.01 |
| #900285 | localised | 0.142 | 0.512 | −0.13 | −0.03 |
| #900320 | localised | 0.241 | 0.543 | −0.73 | −0.11 |
| #900370 | localised | 0.275 | 0.557 | **−0.80** | −0.13 |
| #900434 | localised | 0.366 | 0.579 | −0.67 | −0.12 |
| references: lc0-original / t82-swa / #900000 | | 0.70 / 0.72 / 0.89 | 0.79 / 0.83 / 0.93 | −1.01 / −1.27 / −1.21 | −0.27 / −0.20 / −0.06 |

![Fig. 5. Brake and look-ahead along Lc0's from-scratch run test90. Left: best-layer linear probe accuracy for the third move's target square (blue; dotted line = 0.06 majority baseline) and first-move solve rate (grey) on the 4,000-puzzle emergence set. Right: drop in the logit gap to the solution when the checkpoint's own relay heads are cut (red) vs a control cut (grey). Shading marks the brake stages measured on the 12k sample: diffuse veto (amber) and localised brake (blue). Checkpoint labels give the last three digits of the network number.](figs/f7_emerge.png)

The sequence has three steps (Fig. 5):
1. **The diffuse veto comes first.** It forms while the probe is at its floor (0.18–0.23) and the relay cut has no
   effect. The first brake cannot be suppressing look-ahead, because there is none to suppress. It acts on
   surface statistics of the move.
2. **The linear look-ahead representation comes before causal routing.** At #900255 the probe jumps from 0.23 to
   0.46 while cutting the relay heads still does nothing (−0.01). This is the checkpoint where localisation
   completes and solving dips to its minimum (0.118).
3. **Routing follows.** The relay heads become causal at #900285 (−0.13), reach six times the control by #900320
   (−0.73 vs −0.11), and solving recovers (0.142 → 0.366 by #900434).

The over-braking dip therefore sits in a gap: the brake is localised and the line is linearly represented, but the
heads that carry it to the first move do not yet act. One reading, consistent with these data, is that the prior
is learned first as a statistic about moves and then re-expressed at the target square once look-ahead starts to
propose forcing lines for it to veto. The run also shows that localisation does not make the prior more accurate:
the localised brake's game AUC falls to 0.49–0.57, below the diffuse veto's. All three trained references show
both a strong probe and a strong relay effect.

These conclusions rest on a single seed with checkpoints 15–64 network numbers apart (0.3–3.2M self-play games
between consecutive checkpoints), ending at a weak network (solve 0.37
on the emergence set, 0.40 on the 12k sample). Lc0 has published no second from-scratch run, and training one is
beyond our compute. In a run started from a pretrained network (`test80`, Appendix D) the brake is present at
every checkpoint.

## 8. A fix: a confidence-gated value check

**Complementary strengths.** In 50,000 positions (20,000 CCRL, 20,000 human-game and 10,000 hard-puzzle), the
policy's top move P and the value head's choice V among the policy's top five disagree in 25–37% of positions. In
decided disagreements, V is right 49% of the time in engine games, 55% in human games and 97% in puzzles. V wins mainly when its move is a sacrifice (97% of decided cases) or a check (84%). Those pooled shares are almost all puzzles: 1,225 of the 1,287 decided sacrifice disagreements and 799 of the 1,112 decided check disagreements. On engine games V wins 38% of 39 decided sacrifice cases and 42% of 210 checks; on human games 61% of 23 and 49% of 103. Residual-stream probes for a
"trust the value head" signal mostly detect the position's source, so beyond the value margin itself we found no
such internal signal (Appendix E).

**The gate.** Play V instead of P only when q(V) − q(P) > 0.05. This is a 1-ply check: one policy pass plus up to
five value evaluations of the positions after the policy's top five moves, at most six forward passes, with no
tree. Here q is the mover's expected outcome defined in Section 3. Positions after a mating or stalemating move are
scored by the value head like any other; terminal positions are not special-cased. The threshold was chosen on the main
network's selection half and applied unchanged to the other five networks (Table 7).
Puzzles are scored on the full solution, so every move of the line must be right.

*Table 7. Full-solution solve rate of the policy → gate, and the gate's normal-play effect on 3,000 CCRL positions
(Stockfish depth 16, cp per position; positive = worse).*

| network | 10k (n = 10,000) | fresh (n = 5,000) | CCRL moves changed | CCRL cost, cp [95% CI] |
|---|---|---|---|---|
| lc0-original | 88.6 → 95.9% | 73.4 → 95.8% | 9.3% | −0.2 [−2.1, 1.7] |
| BT3-768x15x24h | 91.6 → 96.7% | 85.8 → 97.5% | 9.5% | −1.0 [−2.7, 0.7] |
| T3-512x15x16h | 89.8 → 96.3% | 80.6 → 96.5% | 9.1% | −1.0 [−2.7, 0.8] |
| T1-512x15x8h | 87.9 → 95.3% | 75.1 → 95.3% | 10.1% | −1.5 [−3.6, 0.6] |
| T1-256x10 | 80.4 → 91.6% | 53.5 → 84.5% | 13.4% | +1.5 [−0.9, 3.9] |
| t82-swa | 88.5 → 96.0% | 75.5 → 96.2% | 8.7% | +0.1 [−1.5, 1.9] |

*Notes.* Puzzles gained / lost by the gate relative to the policy (10k; fresh): lc0-original 813 / 81 and
1,139 / 16; BT3 606 / 99 and 601 / 17; T3 740 / 85 and 807 / 13; T1-512 856 / 119 and 1,024 / 11; T1-256
1,313 / 188 and 1,575 / 23; t82-swa 833 / 84 and 1,050 / 16. Fresh mixes 1,332 puzzles from Sandmann et al.'s
forgotten set, on which the main network goes from 0% to 85.5%, with 3,668 from their solved set (100% → 99.6%);
on the other five networks the gate gains 41–65 points on the forgotten part and 1.0–24.6 points on the solved
part. On the 10k set the main network goes from 0% to 84.9% on the 53 forgotten-set puzzles and from 89.0% to 95.9%
on the other 9,947.

Every gain over the policy is significant (exact McNemar; largest p = 1.0×10⁻⁸⁹, BT3 on the 10k set). On the fresh puzzles full-solution and
first-move gains agree within 0.3 points, but that holds by construction: Sandmann et al.'s sets require the
network to play every later move correctly. On the 10k set the full-solution gain exceeds the first-move gain by
1.2–2.3 points, so the gate also repairs later moves. No network shows a
statistically significant centipawn change in normal play: all six 95% intervals include zero. Always playing V
gives puzzle gains within 0.4 points of the gate's but changes 35–40% of normal moves, at +0.7 to +4.5 cp, a
significant cost on three of the six networks. For reference, Sandmann et
al.'s steering reaches 92.5% on the 10k set on the main network in our reproduction (519 puzzles gained and 129
lost, as they report; 92.4 ± 0.2% in their cross-validated protocol) (Fig. 6).

![Fig. 6. The gate on all six networks (main = lc0-original). Left: full-solution solve rate of the plain policy and the gate on the 10k set and on the 5,000 fresh puzzles. Right: normal-play cost per CCRL position (Stockfish depth 16, 95% CI) of always playing the value-best of the top five vs the gate.](figs/f6_gate.png)

**Playing strength.** The gate player played the plain policy of the same network from 200 balanced CCRL starts
with colours swapped, 400 games per network (Table 8). Neither side used tree search: the gate makes its 1-ply check, the
policy plays its top move. All games ended by rule.

*Table 8. The gate against the plain policy of the same network, 400 games per network from 200 colour-swapped
CCRL starts, no tree search. Elo is −400·log10(1/s − 1) for the mean score s. Its interval is a percentile bootstrap over the 200 starts (each start's two games averaged; 2,000 resamples, fixed seed), passed through the same formula. A pentanomial model of the paired games may give different intervals; we did not compute one.*

| network | W / D / L for the gate | score [95% CI] | Elo [95% CI] | gate moves changed |
|---|---|---|---|---|
| lc0-original | 175 / 159 / 66 | 0.636 [0.603, 0.670] | **+97** [+72, +123] | 7.7% |
| t82-swa | 150 / 179 / 71 | 0.599 [0.568, 0.630] | **+70** [+47, +92] | 6.8% |

The gate is stronger than the policy it corrects, not merely harmless. It spends up to six forward passes per
move against one, so the fair comparison is with search at the same budget.

**The gate against search at a matched budget.** We ran Lc0's own MCTS on Fresh-1,500, scoring the full solution (Table 9).
On this subset the main network's policy solves 72.7%, against 73.4% on all 5,000 fresh puzzles. As in Section 5,
a move counts as correct if it is the solution move or delivers mate. Lc0's default batching (minibatches of
32, prefetching, out-of-order evaluation) overshoots small node limits: a search limited to 6 nodes evaluated
about 31 nodes on average (at most 84 on the main network and 230 on t82-swa). We therefore ran search with a
minibatch of one, no prefetching and no out-of-order evaluation, which evaluates exactly the requested number of
nodes.

*Table 9. Full-solution solve rate on Fresh-1,500 (n = 1,500): plain policy, Lc0 MCTS at exactly 3–16 nodes, and
the gate, with 95% bootstrap CIs for MCTS 6 and the gate.*

| network | policy | MCTS 3 | MCTS 4 | MCTS 6 | MCTS 8 | MCTS 16 | gate (≤ 6 passes) |
|---|---|---|---|---|---|---|---|
| lc0-original | 72.7% | 79.5% | 79.9% | 83.6% [81.7, 85.4] | 86.3% | 91.9% | **95.6%** [94.5, 96.6] |
| t82-swa | 74.8% | 79.5% | 79.7% | 83.7% [81.7, 85.5] | 86.5% | 91.9% | **96.1%** [95.1, 97.0] |

*Notes.* Search with one or two nodes plays the policy's top move and equals the policy column. With Lc0's default
batching, nominal 2-, 6- and 16-node searches solve 85.9%, 86.7% and 91.9% on the main network (85.9%, 86.0% and
91.8% on t82-swa), because they evaluate far more nodes than their limit.

Against 6-node MCTS, the gate solves 188 puzzles that search misses and misses 8 that search solves on the main
network (McNemar p ≈ 1×10⁻⁴⁵), and 193 vs 7 on t82-swa (p ≈ 3×10⁻⁴⁸). It also beats 16-node MCTS: 71 vs 15 (p ≈
7×10⁻¹⁰) and 76 vs 13 (p ≈ 5×10⁻¹²). Search spends its first nodes below the policy's favourite, the move the
brake left on top. The gate spends its passes on the value head's verdict for the moves the brake pushed down.

**What search does with the brake.** Sandmann et al. show that, given enough search, the engine recovers
forgotten puzzles and that the last layer makes this more expensive. We ask the brake-specific version of that
question. We removed the brake from the weights themselves by zeroing the top 30 units' outgoing weights in the
second FFN matrix. The edited network matches the hooked model to within 1.7×10⁻³ in policy logits.
We then ran the original and edited networks in Lc0 on Fresh-1,500 (Table 10).

*Table 10. Full-solution solve rate on Fresh-1,500 of the original and brake-off networks in Lc0 (puzzles fixed /
broken at one node; exact McNemar p at 256 nodes). Searches above one node use Lc0's default batching, so their
node counts are nominal (Table 9).*

| nodes | main: original → brake off | t82-swa: original → brake off |
|---|---|---|
| 1 | 72.7 → 88.7% (+15.9; 239 fixed / 0 broken) | 74.8 → 81.0% (+6.2; 98 / 5) |
| 16 | 91.9 → 96.3% (+4.4) | 91.8 → 95.1% (+3.3) |
| 64 | 97.1 → 98.8% (+1.7) | 97.1 → 98.3% (+1.2) |
| 256 | 99.1 → 99.5% (+0.4, p = 0.07) | 99.1 → 99.4% (+0.3, p = 0.22) |

Zeroing 30 random units ranked below 100 changes the one-node solve rate by +3.1 points on the main network (51
fixed, 5 broken) and −0.3 on t82-swa (5 / 9). Search repairs the brake's damage quickly. The original networks solve every brake-forgotten puzzle of
Fresh-1,500 by 64 nodes (239 of 239 on the main network, 98 of 98 on t82-swa), and on the full 10k set 98.8%
(334 of 338) and 99.5% (191 of 192). Brake-forgotten puzzles are easier for search than the networks' other
failures. We also played brake-off against original networks (400 games, 200 colour-swapped starts; 200 games
for the random control at 256 nodes; Table 11):

*Table 11. Elo of the brake-off network against the original network [95% CI] at 1, 32 and 256 nodes (nominal,
default batching), with a control that zeroes 30 random units. Same Elo method as Table 8.*

| network | 1 node | 32 nodes | 256 nodes | random-30 control: 1 / 256 nodes |
|---|---|---|---|---|
| lc0-original | −21 [−49, +6] | +10 [−9, +30] | −2 [−16, +10] | −4 [−26, +17] / 0 [−19, +19] |
| t82-swa | −10 [−32, +13] | +5 [−13, +23] | +9 [−4, +22] | +5 [−10, +21] / +3 [−10, +19] |

At one node the point estimates are negative on both networks, consistent with the 44 cp cost of the moves the
brake's removal changes (Section 4; measured with the group-A units, which share 29 of 30 with these), though 400 games are too few to confirm an effect of about 15 Elo. Up to 7 games per setting reached the 200-ply limit and were adjudicated by Stockfish. No search
setting shows a significant difference, and at 256 nodes the intervals span −16 to +22 Elo. The brake is thus
mainly a property of the raw policy. Without search it may earn a little in play and it costs puzzles; with
search it hardly matters. The gate is a fix for the policy, not for the engine.

## 9. Limitations

- **Mechanism depth varies by network.** Units, square locality, move specificity and capture selectivity are
  measured in all six networks; drivers and the look-ahead interaction in two; the analyses of why particular
  puzzles are forgotten (Appendix B) on the main network only.
- **Definitions.** Cross-network forgotten sets use first-move definitions. The full-solution check was run on two
  networks.
- **Puzzle selection.** Sandmann et al.'s forgotten and solved sets, and so the hard pool and Fresh, were
  labelled by the main network's own output. Results on Fresh and the hard pool are therefore enriched for that
  network's failures; the 10k set is the unselected benchmark, and we report both.
- **Engine labels.** "Works" is relative to Stockfish at depth 16 and 50 cp. Section 6 varies depth (1–20) and
  threshold (100, 200 cp), but the labels remain engine-relative.
- **Small sets.** The held-out forgotten sets for BT3 and t82-swa have 107 and 89 moves.
- **Training dynamics.** The from-scratch evidence is one seed, with checkpoints 15–50k steps apart, ending at a
  weak network. Fine-tuning uses one learning rate and step count.
- **Playing strength.** The gate's Elo is measured against the plain policy without tree search. Its advantage
  over MCTS at a matched budget is measured on puzzles only: we did not play the gate against 6-node MCTS in full
  games, and we did not integrate the gate inside MCTS, for example as a correction to the search prior.
  Brake-removal matches go up to 256 nodes with 400 games per setting, which resolves only differences of about
  ±13–28 Elo. Tables 10 and 11 use Lc0's default batching, so their node counts above one are nominal.
- **What the brake computes.** We locate the brake and measure when it is right, but we have not separated its
  response to how a move looks (a capture or check, an undefended destination square) from its response to what
  the move leads to. Controlled positions that vary these features independently are the natural next test.
- **Human comparison.** Maia is one family of human-imitation models; the comparison is behavioural and says
  nothing about shared components.

## 10. Discussion and conclusion

**Capability present but unused.** On a forgotten puzzle the network already holds everything needed to solve
it. The middle layers rank the solution first. Look-ahead representations of the line are present and causal.
The value head prefers the solution in 97% of decided policy–value disagreements on puzzles. Six nodes of search
add 11 points (72.7% → 83.6% on the main network). What fails is arbitration. The last layer applies a prior
about which moves work in games, and nothing in a single forward pass asks whether this position is an exception.
This sharpens Sandmann et al.'s observation that models may possess capabilities their outputs do not reflect
(see also Jiao et al., 2026): we can name the component that overrules the computed tactic and measure when it is
right. Diagnostics that look only at outputs will underestimate what such networks know, and fixes are cheap when they
route an existing signal, here the value head, rather than teach a new one. The one from-scratch run we have fits
the same picture. In it, the veto is learned before the network can look ahead, so it starts as a prior about moves rather than
a reaction to computed lines. Once look-ahead appears, the brake localises on the squares that look-ahead points
at.

**Conclusion.** The safety prior behind forgotten puzzles is a small, identifiable last-layer circuit. It is fired
by the network's own sacrifice-like forcing moves, acts on that move's target square, and shares the token with
look-ahead. Six Lc0 networks implement it, each with its own units. It encodes how sacrifices fail in real games,
especially how they fail quickly, which makes it useful in games, weak on puzzles and wrong on the puzzles the network
forgets. The training distribution shapes it, and the value head covers where it fails. "Learned priors override look-ahead" is less a
failure of the algorithm than a specialist working outside its domain without a referee. A one-line confidence
gate supplies the referee, with no significant cost on engine-game positions and a clear gain in games.

---

## References

- Cruz, D. Understanding the learned look-ahead behavior of chess neural networks. *Transactions on Machine Learning Research*, 2025. arXiv:2505.21552.
- Gurnee, W., Horsley, T., Guo, Z. C., Kheirkhah, T. R., Sun, Q., Hathaway, W., Nanda, N., and Bertsimas, D. Universal neurons in GPT2 language models. Transactions on Machine Learning Research, 2024 (arXiv:2401.12181).
- Jenner, E., Kapur, S., Georgiev, V., Allen, C., Emmons, S., and Russell, S. Evidence of learned look-ahead in a chess-playing neural network. In *Advances in Neural Information Processing Systems*, 2024. arXiv:2406.00877.
- Jiao, D., Eilender, G., Tang, Z., and Anderson, A. Playing dumb: How a chess transformer simulates users across skill levels. arXiv:2611.03439, 2026.
- Karvonen, A., Wright, B., Rager, C., Angell, R., Brinkmann, J., Smith, L., Verdun, C. M., Bau, D., and Marks, S. Measuring progress in dictionary learning for language model interpretability with board game models. Advances in Neural Information Processing Systems, 2024 (arXiv:2408.00113).
- Lad, V., Lee, J. H., Gurnee, W., and Tegmark, M. The remarkable robustness of LLMs: Stages of inference? In *Advances in Neural Information Processing Systems*, 2025. arXiv:2406.19384.
- Lin, R., Jin, Z., Zhou, G., Ge, X., Shu, W., Wu, J., Wang, J., He, Z., Zhang, J., and Qiu, X. Tracing the thought of a grandmaster-level chess-playing transformer. arXiv:2604.10158, 2026.
- Litman, D. Increasing skill level recruits deeper attention layers in a frozen chess transformer. arXiv:2609.23917, 2026.
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., and Nanda, N. Copy suppression: Comprehensively understanding an attention head. arXiv:2310.04625, 2023.
- McGrath, T., Kapishnikov, A., Tomašev, N., Pearce, A., Wattenberg, M., Hassabis, D., Kim, B., Paquet, U., and Kramnik, V. Acquisition of chess knowledge in AlphaZero. *Proceedings of the National Academy of Sciences*, 119(47), 2022. doi:10.1073/pnas.2206625119.
- McIlroy-Young, R., Sen, S., Kleinberg, J., and Anderson, A. Aligning superhuman AI with human behavior: Chess as a model system. In *Proceedings of the 26th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, 2020. doi:10.1145/3394486.3403219.
- Monroe, D., and Chalmers, P. A. Mastering chess with a transformer model. arXiv:2409.12272, 2024.
- Poupart, Y. Contrastive sparse autoencoders for interpreting planning of chess-playing agents. arXiv:2406.04028, 2024.
- Ruoss, A., Delétang, G., Medapati, S., Grau-Moya, J., Wenliang, L. K., Catt, E., Reid, J., Lewis, C. A., Veness, J., and Genewein, T. Amortized planning with large-scale transformers: A case study on chess. In *Advances in Neural Information Processing Systems*, 2024. arXiv:2402.04494.
- Sandmann, E., Lapuschkin, S., and Samek, W. The algorithm is not the behavior: Learned priors override look-ahead in a chess-playing neural network. arXiv:2508.21380 (v5), 2025.
- Stolfo, A., Wu, B., Gurnee, W., Belinkov, Y., Song, X., Sachan, M., and Nanda, N. Confidence regulation neurons in language models. arXiv:2406.16254, 2024.

---

## Appendix A. Reproducibility map

All code and results are under `research/` in the accompanying repository (Table A1). Some early results files
(D1, D3) label the main network "T82"; this is `lc0-original`, not t82-swa.

*Table A1. Map from paper sections to experiment ids, code and results files.*

| paper section | experiment ids | code | results |
|---|---|---|---|
| 3 (skip connection), 4 | D1 Exps 1–7, 10–12 | `d1/run_exp1.py` … `d1/run_exp12.py` | `d1/RESULTS.md`, `d1/results/` |
| 4 (Figs. 1–2) | D1 Exps 2, 6 | `d1/make_figures.py` | `d1/results/exp2_*`, `exp6_*` |
| 5 (Table 1) | D1 Exp 30; D4.1–D4.4 (t82-swa) | `d1/run_exp30.py`, `d1/analyze_exp30.py`, `d4/run_d4_1.py`, `d4/run_d4_4.py` | `d1/results/exp30_*`, `d4/RESULTS.md` |
| 5 (Table 2) | D7.3 part K; any-mate rescoring | `d7/run_d7_3_batch.py`, `d7/brake_net.py`, `d7/analyze_d7_3_mate.py` | `d7/results/d7_3_ksweep_mate.csv` |
| 5 (Table 3, definitions) | D6.5, D6.6 | `d6/run_d6_5_mech.py`, `d6/run_d6_6_fullpv.py` | `d6/RESULTS.md`, `d6/results/d6_5_*`, `d6_6_fullpv.csv` |
| 5, App. C (universality) | D3 | `d3/` | `d3/RESULTS.md` |
| 6 (Fig. 3) | D1 Exp 31, D2.3, D6.1, D6.3a | `d1/run_exp31*.py`, `d2/`, `d6/run_d6_1.py`, `d6/analyze_d6_1.py`, `d6/run_d6_3.py` | `d6/results/d6_1_*`, `d6_3_strata.csv` |
| 6 (Table 4), 7 (mixture) | D8.2, D8.3, D8.5 | `d8/run_d8_2_ten.py`, `d8/analyze_d8_3.py`, `d8/analyze_d8_5_finetune.py` | `d8/results/d8_2_*`, `d8_3_auc.csv`, `d8_3_paired.csv`, `d8_5_finetune.csv` |
| 7 (Table 5) | D7.2 | `d7/run_d7_2_human.py`, `d7/analyze_d7_2.py` | `d7/RESULTS.md` |
| 7 (fine-tuning, Fig. 4) | D4.5, D4.5b | `d4/run_d4_5.py`, `d4/run_d4_5b.py`, `d4/analyze_d4_5b.py` | `d4/results/d4_5b_*` |
| 7 (Table 6, Fig. 5), App. D | D4.6, D7.3 part E | `d4/run_d4_6.py`, `d4/run_d4_6_gate.py`, `d7/run_d7_3_batch.py` | `d4/results/d4_6_table.csv`, `d7/results/d7_3_emerge.csv` |
| 8 (complementary strengths, Table 7, Fig. 6) | D5, D6.2, D6.3b | `d5/`, `d6/run_d6_2.py`, `d6/analyze_d6_2.py`, `d6/run_d6_3.py` | `d5/RESULTS.md`, `d6/results/d6_2_*`, `d6_3_*` |
| 8 (Table 8) | D6.4 | `d6/run_d6_4_match.py` | `d6/results/d6_4_elo.csv` |
| 8 (Table 9) | D8.1 (strict and default batching); gate from D7.3 | `d8/run_d8_1_mcts.py`, `d8/analyze_d8_1.py` | `d8/results/d8_1_*` |
| 3, 8 (Fresh split) | D8.4 | `d8/analyze_d8_4_split.py` | `d8/results/d8_4_split.csv` |
| 8 (Tables 10–11) | D7.1 | `d7/brake_net.py`, `d7/run_d7_1_search.py`, `d7/analyze_d7_1.py` | `d7/results/d7_1_*` |
| App. B | D1 Exps 13–29 | `d1/run_exp13.py` … `d1/run_exp29b.py` | `d1/RESULTS.md` |
| App. E | D2.2, D5.3, D4.3, D1 Exps 16–26 | `d2/`, `d5/`, `d4/`, `d1/` | respective `RESULTS.md` |

## Appendix B. More mechanism on the main network

**Two causes of forgetting, in roughly equal shares.** Forgotten puzzles have a 1.6× stronger brake at the target
square than solved ones, and they also have weaker direct support for T from earlier layers.

**Where the extra brake comes from.** In 1,077 matched forgotten/solved puzzle pairs, patching the solved partner's residual stream at the target square into the forgotten puzzle closes 55% of the brake difference at encoder12 and 83% at encoder13. Patching the other way, the forgotten partner's stream into the solved puzzle, closes 55% at encoder12 and 54% at encoder13, so encoder12 carries about half the difference in both directions. On 539 evaluation pairs, the input planes at t1 close 36% in the first direction and −9% in the second, so part of the forgotten puzzles' extra brake is set by board content, mainly the captured piece. Last-block heads are uneven: L14H1 closes 22–24% in either direction, while L14H3 closes 21% in the first direction and nothing in the second.

**An answer-free check.** We counted demotions: cases where the last block (attention and FFN together) changes
the top move relative to the penultimate readout. Stockfish at depth 16 then compares the final move (the
override) with the overturned lens move, with a 30 cp band.
- In 2,546 demotions on 6,000 CCRL positions, the override is better in 46.2%, the overturned move in 8.4%, and
  the two are equal in 45.5%.
- In 641 demotions on 3,000 puzzles from the 10k set, the override is better in 77.7%, the overturned move in
  18.6%, and they are equal in 3.7%.
- In puzzles, the wrong overrides concentrate where the brake effect at the demoted move's square is strongest
  (AUC 0.82 for predicting a wrong override). In normal play the brake effect does not separate right from wrong
  overrides (AUC 0.49).

**Brake release with a value check.** On a separate sample of 5,000 puzzles (from Sandmann et al.'s unfiltered
puzzle file, with game histories, not in the 10k set; seed 1, median rating 1,593; not the Fresh set of
Section 3), releasing the top 10 brake units before a value check over the top k moves gains 3.6, 1.9 and 1.2
points over the value check alone at k = 3, 4 and 5. It gains 182, 95 and 62 puzzles and loses at most 2. We
later re-evaluated the k = 5 combination on the 10k set and on Section 3's Fresh set, together with the gate.
- *Incremental cost (first evaluation).* Relative to the value check alone at the same k, brake release costs 0.1–0.3 cp per CCRL
  position.
- *Total cost (re-evaluation).* Relative to the plain policy, brake release plus a value check over the top five (k = 5) costs
  4.3 cp per position on 3,000 CCRL positions (always playing the value-best move: 3.8 cp; the gate: −0.2 cp).

In that re-evaluation it is the best puzzle solver we found (first-move 97.6% on Section 3's Fresh set and 97.3% on
the 10k set, against 96.1% and 97.2% for the gate), but its total cost in normal play is 4.3 cp per position, so
the gate is the better trade-off.

## Appendix C. Universality across networks

We compared last-layer representations on 20,000 positions × 13 squares = 260,000 shared tokens across five
networks. Between 19% and 26% of units have a partner with r > 0.5 in every other network, against 0.1–2.4% after
a random rotation. Universality correlates with causal size (Spearman ρ 0.16–0.43), and zeroing a universal unit
changes two to four times more normal moves than zeroing a random one. Of the 50 most universal unit clusters, 32
encode "own piece on this square" or "own king zone". A ridge map transfers last-layer representations between
networks (token R² 0.68–0.69). Transplanting the main network's brake values into BT3 or T3 makes them solve
*more* of its forgotten puzzles (+3.0 and +5.8 points), so the forgetting does not transfer with the
representation.

## Appendix D. Training dynamics: supplementary results

**Pretrained-start run `test80`** (12 checkpoints, 0.48M to 10.5M steps). The brake is present at every
checkpoint: the top 30 units recover 52–64% of A1, against 1–5% for random units. Its units settle slowly, with
overlap with the final brake rising from 14 to 30 units. Its game AUC is 0.78 early, 0.61 at 8.5–8.9M steps and
0.72 at the end, and it tracks how narrowly the brake fires on sacrifice squares (ρ = 0.89) rather than training
time.

**From-scratch run `test90`: brake measurements** (Fig. 7). On the 12k sample, first-move solving falls from 0.29
in the veto stage to 0.12 in the over-braking dip and recovers to 0.40 by #900434. The pretrained
reference #900000 solves 0.90. Sacrifice-square selectivity (z 0.75 → 1.16) and target-square enrichment (1.5 → 3.3) rise
together at #900225–#900255, and the final brake units appear and settle from #900255 on (activation-identity
correlation with the final units rises from 0.43 at #900255 to 1 at #900434).

![Fig. 7. Brake formation along the from-scratch run test90, measured on the 12k puzzle sample (single seed). Panels: first-move and penultimate-readout solve rate; number of first-move forgotten puzzles (A1); A1 recovered by zeroing each checkpoint's own top 30 last-layer units vs 30 random units; brake trigger z-score on sacrifice, capture and quiet target squares; identity of the final brake units across checkpoints; brake AUC for unsound sacrifices in games and puzzles (95% CI). x axis: checkpoint number minus 900000; dashed lines mark the pretrained reference #900000.](figs/f5_scratch.png)

## Appendix E. Negative and null results

- **Human difficulty.** The brake adds ΔR² = +0.004 [0.003, 0.005] to predicting a puzzle's Lichess rating,
  given board, engine, policy and value features.
- **An internal arbiter.** Residual-stream probes for "trust the value head" reach AUC 0.68–0.75 on the test split.
  But the same features identify the position's source (puzzle, CCRL or human game) at 0.86–0.98, and within one
  source the probes fall to 0.42–0.71, below the value margin everywhere.
- **Interventions upstream of the brake.** Ablating the FFN13 drivers barely beats random units on puzzles (89.3%
  vs 88.9%). An answer-free lever on attention heads gains under one point, and so does a random head boosted
  equally.
- **Self-play base rate.** In one-node local self-play, sacrifices work 75–81% of the time, with no trend.
