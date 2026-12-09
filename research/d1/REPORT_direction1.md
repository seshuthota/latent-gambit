# How Leela's safety prior is built: a small last-layer brake, accurate in games, blind on puzzles

*Direction 1 report. Experiments 1–31, 2026-12-01 to 2026-12-08.*
*Full log: `research/d1/RESULTS.md`. Code: `research/d1/run_exp*.py`. Browsable summary: `research/site`.*

> **Corrections (2026-12-09).**
> 1. *Model name.* The network all of D1 ran on is `lc0-original` (5,230,000 steps, squared-ReLU FFN), not
>    `768x15x24h-t82-swa-7464000` (7.46M steps, mish FFN) as an earlier version said. See
>    `research/d4/RESULTS.md`, "Caveat 2". "T82" in earlier drafts means `lc0-original`.
> 2. *Value readout.* Exp 4/4b applied a second softmax to the WDL head, which already outputs
>    probabilities, so margins above 0 were about 3× stricter than stated. Margin-0 and argmax results
>    (including Exps 17 and 29) are unchanged. Corrected Exp 4/4b numbers are in `research/d1_fix/RESULTS.md`.
>    Brake AUCs (Exp 31) do not use this readout's margins and are unaffected.

---

## Summary

Leela Chess Zero's transformer networks often find the correct tactical move in their middle layers
and then drop it in the last layer. Sandmann et al. (arXiv 2508.21380, v5, NeurIPS 2026 oral) call
these *forgotten puzzles*. They attribute them to learned "safety priors" in the final feed-forward
layer, but they do not locate those priors or test whether they help.

We locate them, characterise what they compute, measure when they are right, and show the same
mechanism in five networks. Main results:

1. **A small brake.**
   - In Leela `lc0-original` (768x15x24h), 30 of the 1,024 last-layer FFN neurons carry the override. Switching them off
     recovers 75% of forgotten puzzles and breaks no solved puzzles.
   - The paper's steering vector works mainly by silencing these neurons.
2. **It acts on one square.**
   - The brake fires on the target square of our own forcing moves (captures, checks, king attacks),
     not on opponent threats, and pushes hardest against the tactical move itself.
   - Look-ahead attention heads write "this move works" into the same square.
   - The outcome is a competition between two largely independent signals on one token.
3. **The same brake exists in every network tested.**
   - Networks: lc0-original, BT3, T3, T1-512 and T1-256 (10 blocks).
   - In each, 30 last-layer units recover 71–77% of last-block forgotten moves (random 30: 2–10%),
     break almost no solved puzzles, and act on the target square.
4. **It is an accurate unsound-sacrifice detector in games, and blind on puzzles.**
   - Among sacrifices Leela seriously considers in engine games, the brake separates unsound from
     sound ones at AUC 0.83, better than Leela's own value head (0.63).
   - On hard puzzles the same signal is at chance (0.50), while the value head reaches 0.93.
   - The pattern replicates in T3 and BT3. The policy's brake and the value head have complementary
     blind spots, and that explains forgotten puzzles.
5. **A fix that replicates.**
   - Releasing the brake before a one-move value check helps on 5,000 fresh, harder puzzles whether
     3, 4 or 5 moves are checked: +3.6, +1.9 and +1.2 points.
   - It gains 60–180 puzzles for each one lost and costs 0.1–0.3 cp per position in normal play.

---

## 1. Background and question

- **Model.** Leela `lc0-original` (768x15x24h, 5,230,000 training steps) is a post-LayerNorm transformer:
  - 15 encoder blocks (`encoder0..14`), 64 square tokens, 24 heads;
  - FFN 768 → 1,024 with squared ReLU;
  - smolgen attention bias and a bilinear (attention) policy head.
- **Labels.** The paper's "L*j*" is the residual after encoder *j*, so "L13" is the input to the last
  block.
- **Paper.** Sandmann et al. use a logit lens to show:
  - correct tactical moves often peak in the middle layers and are lost in the last block;
  - 63% of forgotten puzzles survive the last attention sublayer, so the override sits mainly in
    the last FFN;
  - a steering vector built from Stockfish's "opponent threats" concept recovers many of them.
- **What the paper leaves open.** Its current version says the prior "usually helps", without
  measuring it. It states that it does not identify the responsible neurons. It lists "how the priors
  are implemented" and "causal analyses on more than one network" as future work.
- **Our question.** Which components implement the override, what do they respond to, when are they
  right, and is this specific to one network?

### Data and notation

| | |
|---|---|
| A | forgotten puzzles: correct move top-1 after encoder13, lost at the output (3,781) |
| B | forgotten earlier than encoder13 (4,867); never used for selection |
| C | solved puzzles (3,781, sampled) |
| D | ordinary positions from CCRL engine games (6,000; half for means, half for evaluation) |
| T / Q | the correct move / the model's pick (runner-up in C) |
| gap | logit(T) − logit(Q) |
| t1, t3 | target squares of the 1st and 3rd moves of the solution line |
| brake | top-30 FFN14 neurons by attribution on A (selection half) |
| 10k set | the paper's general 10,000-puzzle evaluation set (full-PV solve rate) |

**Protocol.**
- Neuron and threshold choices are made on selection halves and reported on held-out halves.
- CIs are 95% bootstrap. Paired solve-rate comparisons use exact McNemar tests.
- Stockfish runs at depth 16. Move quality is scored in centipawns (cp).

---

## 2. Where the override happens (Exps 1–5)

- **FFN14 computes the final policy on its own.** The block's skip connection is effectively unused.
  Zeroing FFN14 recovers 83% of A but changes 39% of normal-game moves, which is far too blunt.
- **30 neurons carry the override (Exp 2).** Attribution predicted single-neuron ablations well.
  Zeroing the top 30 recovers 75% of A and breaks 0 solved puzzles; random sets do little.
- **The paper's steering acts through these neurons.** First-order mediation of the steering effect
  concentrates on the same units.
- **The brake is usually right in normal play (Exp 3).** Switching it off raises the paper's solve
  rate (88.6% → 90.4–91.9%), but the normal-game moves that change are about 50 cp worse on average.
- **A simple baseline beats every neuron edit (Exp 4).** A one-move value check over the policy's
  top 3 reaches 95.2%, versus 92.4% for the paper's best steering, and slightly improves normal play.
  With the corrected value readout (`research/d1_fix`), a margin of 0.05–0.10 gives 95.4% and
  +1.2 to +1.35 cp per normal-game position, changing only 5–9% of moves.
- **The brake acts on the policy, not the value head (Exp 5).** The value head gets these puzzles
  right because it looks one move deeper.

## 3. What the brake responds to (Exps 6–7, 12)

**Where it fires (Exp 6).**
- It fires on the **target square of the tactical move** (20–50× enrichment for the strongest
  neurons), on enemy pieces we attack, and on the enemy king zone.
- It does not fire on our own king zone or on our attacked pieces.
- Its correlation with Stockfish's "opponent threats" term is −0.04. The paper's concept is a proxy,
  not the mechanism.

**Where it acts (Exp 7).**
- Its effect is on the target-square token: brake off at t1 alone gives +1.09 of the full +1.20.
- It is move-specific: T +1.10, other moves to the same square +0.32, all other moves +0.04.

**Two independent signals (Exp 7).**
- Cutting the look-ahead relay (L12H12, L13H3: t1 → t3) barely changes the brake in A.
- Holding the brake fixed removes only about 8% of the look-ahead effect.
- Look-ahead and brake write into the same token independently, and the move survives if look-ahead
  wins.

**The input to the brake (Exps 10–12).**
- About 10 FFN13 neurons at t1 drive the brake: switching them off flips 26.5% of A and 0.1% of C.
- They detect **a rook or queen landing, with capture or check, on a square the opponent controls
  and we don't defend**: a sacrifice detector.
- They are equally active in solved and forgotten puzzles.

## 4. Why some puzzles are forgotten and others are not (Exps 13–27)

**Two causes, in roughly equal shares (Exps 13–14).**
- Forgotten puzzles have a **1.6× stronger brake** at t1.
- They also have **weaker direct support** for T, spread across FFN13.
- This holds under a puzzle-based baseline and 5 seeds.

**Where the extra brake comes from (Exps 15, 19, 21, 23, 27).**
- Patching the solved partner's residual at t1 (1,077 matched A↔C pairs) closes:
  - 55% of the difference at encoder12;
  - 82% at encoder13.
- Last-block heads L14H1 and L14H3 add about 20% each. The routes overlap, so the shares don't sum.
- **Correction (Exp 27).** Exp 23 found that encoder9 already closes 38% and read this as "builds up
  over many layers". Exp 27 shows that the **input planes on t1 alone close 36%**. That part is board
  content (mainly the captured piece and history), not computation.
- In the other direction (making a solved puzzle look forgotten), the input does nothing (−0.09). The
  difference is computed from encoder5 on (0.11 → 0.27 at x9 → 0.51 at x12).
- **Supported claim:** part of the extra brake is set by what stands on the target square, and the
  rest is computed in the last few blocks.

**A single direction (Exp 24).**
- About two-thirds of the A/C difference at t1 lies along one direction.
- It is not the paper's threat direction (cosine −0.20) and tracks puzzle difficulty.
- Adding it mostly helps T directly rather than releasing the brake. It needs the answer, so it is a
  probe, not a fix.

**Prediction (Exps 18, 22).**
- Mechanistic quantities at t1 predict forgotten vs solved at AUC 0.90 (board features: 0.72), but
  they need t1.
- An answer-free test (Exp 22): when the last layers overturn the encoder13 favourite, Stockfish
  agrees with the override 46% vs 8% in normal games and 78% vs 19% in puzzles.
- A strong brake flags wrong overrides in puzzles (AUC 0.82) but not in games (0.49).

**Interventions that did not beat the baseline (Exps 16, 17, 20, 25, 26).**
- FFN13 driver ablation is cheap in normal play but barely beats random neurons on puzzles
  (89.3% vs 88.9%).
- The L14H1 head lever that needs no answer gains under 1 point. A random head boosted equally hard
  does as well (Exp 26).
- Group B (forgotten earlier) has an equally strong brake, but releasing it fixes only 31% (A: 55%).
  Those puzzles are lost for other reasons too.

## 5. The same brake in five networks (Exp 30)

**Setup.**
- Five networks: lc0-original (768x15x24h), BT3-768x15x24h, T3-512x15x16h, T1-512x15x8h and T1-256x10 (10 blocks).
  LD2 is not a supported transformer architecture.
- The same 12,000 puzzles (hard candidate pool) and identical first-move definitions for every net:
  - A1 = T top-1 at the penultimate lens readout but not at the output;
  - C1 = T top-1 at the output.
- Units ranked by attribution on the A1 selection half; results on held-out halves; 3 random
  controls per k.

| | lc0-original | BT3 | T3 | T1-512 | T1-256 |
|---|---|---|---|---|---|
| A1 eval n | 699 | 107 | 207 | 455 | 218 |
| top-10 off: A1 recovered | 51% | 59% | 60% | 53% | 40% |
| **top-30 off: A1 recovered** | **72%** | **72%** | **77%** | **75%** | **71%** |
| random-30 off | 9% | 10% | 8% | 2% | 9% |
| top-30: solved puzzles broken | 0.0% | 0.0% | 0.1% | 0.3% | 3.3% |
| top-30: normal-game moves changed (random-30) | 6.0% (5.2%) | 2.9% (3.2%) | 4.0% (2.8%) | 8.3% (4.0%) | 11.3% (5.9%) |
| share of effect at t1 only | 91% | 77% | 88% | 95% | 82% |
| logit change: T / same square / other | 1.08 / 0.32 / 0.03 | 0.65 / 0.56 / 0.01 | 0.78 / 0.30 / 0.14 | 1.32 / 0.89 / 0.16 | 1.07 / 0.55 / 0.05 |
| activation z on normal games: capture targets / quiet targets | 0.79 / 0.04 | 0.21 / −0.03 | 0.31 / 0.03 | 1.00 / 0.09 | 1.31 / 0.04 |

**Reading.**
- Every network implements the override with a small set of last-layer units.
- In each, the units act on the target square of the move and fire on capturable enemy pieces.
- The implementation is shared across sizes, generations and training runs.
- BT3's brake is the least move-specific: it suppresses all moves to the square about equally.

## 6. What the brake knows (Exp 31)

**Question.** Does the brake's strength on a given sacrifice track whether that sacrifice works?

**Candidates.** Rook or queen captures or checks onto a square the opponent attacks and no other own
piece defends.

**Measures.**
- brake = the drop in log-probability caused by the 30 units at the move's target square.
- works = Stockfish loss ≤ 50 cp versus the best move.
- Only sacrifices Leela takes seriously without the brake (p ≥ 5%) are kept. Almost all others fail
  and are already rejected by the policy.

**Results.** AUC for flagging the unsound sacrifice:

| network | set | n sound / unsound | brake | policy without brake | value head |
|---|---|---|---|---|---|
| lc0-original | engine games (fresh, 19,781 positions) | 551 / 454 | **0.83** [0.81, 0.86] | 0.73 | 0.63 |
| lc0-original | hard puzzles | 2,534 / 573 | 0.50 [0.47, 0.52] | 0.89 | **0.93** |
| T3 | engine games | 286 / 197 | **0.78** [0.74, 0.82] | 0.76 | 0.70 |
| T3 | hard puzzles | 1,674 / 335 | 0.55 [0.52, 0.58] | 0.88 | **0.94** |
| BT3 | engine games | 285 / 185 | **0.75** [0.70, 0.81] | 0.75 | 0.72 |
| BT3 | hard puzzles | 1,704 / 232 | 0.43 [0.38, 0.48] | 0.86 | **0.93** |

**Supporting details (lc0-original).**
- In games, the mean brake is 0.75 on unsound vs 0.22 on sound sacrifices (difference 0.53
  [0.47, 0.59]). In hard puzzles it is 0.42 vs 0.43.
- The game result holds at 100 and 200 cp thresholds (AUC 0.84 and 0.82).
- It also holds for real sacrifices that give up at least 2 pawns of material: brake 0.81, value 0.56,
  n = 495.
- In a cross-validated logistic model on games, accuracy (AUC) rises from 0.71 (board features)
  → 0.78 (+ policy) → 0.79 (+ value) → **0.84 (+ brake)**. On hard puzzles the brake adds nothing.
- An initial smaller run (3,000 games, the 10k puzzles) gave the same picture: games 0.90, 10k
  puzzles 0.68.

**Interpretation.**
- The brake has learned what makes sacrifices fail in real games, and it knows this better than the
  value head.
- Puzzles are selected for sacrifices that look like failing ones yet work, so the brake carries no
  information there.
- The value head, looking one move deeper, is excellent there.
- Forgotten puzzles are what happens when a specialist trained on game statistics meets
  out-of-distribution positions, with no arbitration from the component that would get them right.
- This turns the paper's untested "the priors usually help" into a measured statement about a
  specific circuit, with known strengths and a known failure mode.

## 7. A practical fix (Exps 4, 25, 29)

**Method.** Value-best-of-top-k: take the policy's top k moves, evaluate each child with Leela's
value head, and play the best. "Brake release" = the same, on the policy with the top-10 brake units
off.

**10k set (Exp 25, eval half).**
- Plain check: 95.20% (top 3), 95.32% (top 4), 95.48% (top 5).
- Brake release + top 3: 95.44%, gaining 15 puzzles and losing 3 vs top 3 (p ≈ 0.008).
- Gains on this set are small, and top-5 alone is already as good.

**Fresh, harder puzzles (Exp 29).** 5,000 puzzles not in the 10k set; the clean policy solves 70.1%.

| k | value check | brake release + value check | gained / lost | p |
|---|---|---|---|---|
| 3 | 89.42% | **93.04%** | 182 / 1 | < 1e-50 |
| 4 | 92.78% | **94.64%** | 95 / 2 | < 1e-20 |
| 5 | 94.18% | **95.40%** | 62 / 1 | < 1e-16 |

**Normal-play cost (CCRL, 3,000 positions).** Brake release adds 0.1–0.3 cp per position at the same
k (e.g. −1.47 vs −1.14 at k=4).

**Reading.**
- On hard tactical positions, the brake release is worth about one extra candidate move, almost
  never loses, and is nearly free in normal play.
- It fits Section 6: the brake suppresses exactly the moves the value head is good at judging.

## 8. What is new

Relative to Sandmann et al. (v5) and to the other Leela interpretability work we found:
- Jenner et al. 2024 and arXiv 2505.21552 on look-ahead;
- arXiv 2604.10158, sparse features in BT4;
- arXiv 2605.19091, Chessformer.

| claim | status |
|---|---|
| override is in the last FFN | known (paper) |
| prior concerns sacrifices / safety | known (paper, at the concept level) |
| 30 specific neurons implement it; steering works through them | **new** |
| trigger is our own forcing move on the target square, not opponent threats | **new; corrects the concept reading** |
| look-ahead and brake compete on one token as independent signals | **new** |
| same implementation in five networks | **new**; answers the paper's open question |
| the prior is informative in games (measured) and uninformative on puzzles | **new**; the paper only asserts "usually helps" |
| policy brake and value head have complementary blind spots | **new** |
| brake release + value check replicates on fresh hard puzzles | **new** |
| value check beats the paper's steering fix (95.2% vs 92.4%) | **new** |

Look-ahead heads (L12H12) come from Jenner et al. and are not claimed as new. Our literature check
was a few targeted searches, not a systematic review.

## 9. Corrections made during the project

- **Exp 8 → 9.** FFN11/12 "feeding the brake" was an artifact of zero-ablation, and was withdrawn.
- **Exp 21 ≠ a correction of Exp 13.** Both stand: drivers feed the brake, but not more in A than C.
- **Exp 20.** The random-head control used a weaker boost (b=2) than the head lever (b=4). Re-run at
  b=4 in Exp 26: no specificity.
- **Exp 23 → 27.** The "builds up from encoder9" result was board content at t1.
- **Exp 25.** "P4 is the best so far" was true only against top-3; top-5 was already as good on the
  10k set.

## 10. Limitations

- **Engine games only.** "Games" are CCRL engine games; human games were not tested.
- **"Sound" may mean shallow.** Sound game sacrifices may be shallower than puzzle solutions, so the
  brake may detect *shallow* unsoundness.
- **Exp 30 uses first-move definitions.** These differ from the paper's full-PV "forgotten" set.
- **Small sets.** BT3 has only 107 held-out forgotten moves.
- **Drivers untested elsewhere.** The FFN13 driver population was characterised only in lc0-original.
- **Partial test.** The brake is measured at the move's target square only.
- **Noisy costs.** Normal-play costs carry about 0.3 cp of run-to-run Stockfish noise.
- **Different pools.** The fresh puzzle pool is harder than the 10k set (filtered by the paper's
  sparring model), so gains there are larger than on general puzzles.

## 11. Next steps

1. **Human games.** Repeat Exp 31 on Lichess game positions. The brake should be accurate there if it
   reflects "game sacrifices".
2. **Why it's blind on puzzles.** Split puzzle sacrifices by tactic depth and theme, and test whether
   the brake tracks depth-1 soundness. *Done in D6.1 (`research/d6`): by Stockfish judgement depth, game
   AUC is 0.96 (depth 1–2), 0.85 (3–6), 0.77 (7–16); puzzle AUC is at chance in every band.*
3. **Driver universality.** Find the FFN(L−2) sacrifice-detector units in the other four networks.
4. **Full-PV forgotten sets per network.** Rebuild the paper's definition for each network and
   confirm Exp 30.
5. **Fix on all networks.** Run brake release + value check on the other networks. *D6.2
   (`research/d6`) ran D5's value-margin gate, without brake release, unchanged on all five networks:
   +5 to +11 pts full-PV on the 10k set and +12 to +31 on fresh puzzles, at a CCRL cost whose CI includes 0.*
6. **Literature review.** A systematic search before drafting.
7. **Write-up.** Working title: *"How a chess network's safety prior is built: one small circuit in
   five networks, accurate in games, blind on puzzles."*

## Appendix: file map

- `RESULTS.md`: per-experiment setup, tables, findings and caveats (Exps 1–31).
- `HANDOVER_exp*.md`, `MORNING_exp*.md`: plans and run summaries.
- `run_exp1.py` … `run_exp31c.py`, `analyze_exp3*.py`: experiment code. Shared helpers are in
  `common.py`, `run_exp14_common.py`, `run_exp19_common.py`, `run_exp23_common.py` and `sf.py`.
- `results/`: CSV, JSON and PNG outputs (large `.pt` tensors are not committed).
- `cache/`: model inputs for groups A–D (not committed; rebuild with `build_groups.py`).
- `research/site/`: local browsing site (`server.py`, `content.py`).
- Environment: `leela-logit-lens/.venv` (torch 2.15, cu132; RTX 5060 8 GB). Stockfish binary in
  `leela-logit-lens/Stockfish/src/stockfish`.
