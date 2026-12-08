# Direction 1 — The override circuit in Leela T82 (internal draft)

*Local working draft, 2026-12-01. Not for distribution. Raw log: `../RESULTS.md`; code: `../run_exp*.py`;
figures: `../make_figures.py`.*

Follow-up to Sandmann, Lapuschkin & Samek, *The Algorithm Is Not the Behavior: Learned Priors Override
Look-Ahead in a Chess-Playing Neural Network* (arXiv 2508.21380). The paper shows that in "forgotten
puzzles" the network finds the correct tactical move by the penultimate layer and then demotes it in
the final layers. It restores the move with a steering vector built from Stockfish's "opponent
threats" concept. We asked **which components carry that override**, how they relate to the steering
vector, and what switching them off costs in normal play.

## Summary

1. **The override lives in FFN14, and in few neurons.** encoder14's skip connection is effectively
   dead, so the final policy is computed by FFN14 from its input. Switching off the top 30 of FFN14's
   1,024 neurons (ranked by attribution on a selection half) recovers **75%** of held-out forgotten
   puzzles. It also recovers **45%** of a forgotten group never used for selection, breaks **0%** of
   solved puzzles, and changes the top move in **6%** of ordinary positions. Random neurons do almost
   nothing.
2. **Steering acts through the same neurons.** 7 of the steering vector's top 10 mediating neurons are
   among the top 10 override neurons, and steering mostly silences them.
3. **The override encodes a prior that is right on average.** When removing it changes a move in
   normal play, the new move is ~45–55 cp worse on average (Stockfish 17.1). Worse-by-≥100cp moves
   outnumber better ones 4–5×. On the paper's puzzle metric, top 10 neurons off gives about half of
   steering's gain at 1/8 of its normal-play cost; top 30 gives ~¾ of the gain at ⅓ of the cost.
4. **A value-gated release works, but the value head does the work, not the neurons.** A one-ply value
   check over the clean policy's own top 3 moves beats every neuron or steering proposer on both axes:
   95.2% solve rate with slightly better normal play.
5. **The neurons are a brake on our own forcing moves, not an "opponent threat" detector.** They fire
   on the destination squares of captures and king attacks, 20–50× over chance on the tactical move's
   target square. Their correlation with Stockfish's opponent-threats term is ≈0.
6. **Look-ahead and brake are independent signals that meet at one token.** The look-ahead relay
   (L12H12, L13H3) writes "this move works" into the target-square token; the brake writes "don't"
   into the same token. Cutting the relay barely moves the brake, and the brake's whole effect on the
   decision sits at that square.

## Setup

**Model.** Leela T82-768x15x24h: post-LN (DeepNorm), 15 encoder blocks `encoder0..14`, 24 heads,
FFN 768→1024 with squared ReLU, 64 square tokens. The policy head is bilinear,
query(from-square)·key(to-square), over 1,858 moves. Label mapping: paper "L*i*" = residual after
`encoder{i}`; "Full" = after encoder14. The paper's steering "layer 13" hooks `encoder13/ln2`. L12H12 =
encoder12 head 12.

**Groups.**

| group | what | n |
|---|---|---|
| A | forgotten puzzles, correct move T top-1 after encoder13 (= paper's count) | 3,781 |
| B | forgotten earlier than encoder13 | 4,867 |
| C | solved puzzles, random sample | 3,781 |
| D | CCRL game positions (3,000 used only for means) | 3,000 |

From Exp 2 on, neurons are selected on random halves of A/C/D. All numbers are on the other halves,
plus all of B, which is never used for selection.

**Metrics.** T = correct move; Q = clean model's top move (runner-up for solved puzzles);
gap = logit(T) − logit(Q).
- A/B *flip*: T becomes top-1.
- C *break*: T stops being top-1.
- D *agree*: top move unchanged.
- *Solve rate*: the paper's full-PV metric on the 10k puzzle set; our evaluator reproduces the paper's
  clean and steering numbers exactly.
- *Move quality*: Stockfish 17.1, depth 16, cp from the mover's view.

**Sanity.** Hooked forward passes are bit-identical to the original model. A is 100% top-1 at L13. The
forgotten-puzzle top-1 after encoder14 attention is 63.39% (paper: 63.4%).

## Experiment 1 — which sublayer?

![fig1](figures/fig1_sublayers.png)

- **The final skip connection is dead.** Scaling encoder14's FFN residual term by 0, 0.5 or 2 changes
  the top move in ≤0.2% of positions. FFN14's output has norm ~6,900 per square, against ~8 for
  α·residual. Mean-ablating FFN14 therefore swaps in an average position (C break 99%) and is not a
  valid test. Zeroing it equals reading out after encoder14's attention.
- **FFN14 zeroed:** A flip 83%, B 48%, C break 6%, but the D top move changes 39% of the time. FFN14
  holds the override *and* much general policy. The paper's L13→Full gap is ~600 Elo.
- **encoder14 attention is a second, smaller override path.** 620 A puzzles (16%) already lose T
  there, and FFN14-zero does not recover them.
- Zeroing earlier FFNs (11–13) flips many A puzzles but also breaks C and D at similar rates. That is
  unspecific damage.

## Experiment 2 — FFN14 neurons

![fig2](figures/fig2_topk.png)

- **Attribution patching (−grad·activation) matches real single-neuron ablation at r = 0.998.** We use
  it for ranking.
- The effect is spread out but concentrated relative to chance. The top 10/30/100 neurons hold
  22/40/71% of the positive attribution, and pro-tactic neurons nearly cancel it at the sum level.
- Top neurons: **18, 680, 419, 331, 300, 548, 554, 426, 804, 588.**

| neurons off | A flip | B flip | C break | D agree |
|---|---|---|---|---|
| top 10 | 53% | 27% | 0 | 98.5% |
| top 30 | 75% | 45% | 0 | 94.0% |
| top 100 | 89% | 70% | 0.1% | 81.5% |
| random 100 | 3–16% | 2–7% | ≤0.3% | 92–93% |
| paper steering | 88% | 60% | 0 | 79.8% |

- **Steering mediation (first order).** The top 10 mediators carry 54% of steering's predicted gap
  gain. 7 of them overlap with the top 10 override neurons. Steering mostly silences them: 548 drops by
  949 of 1,525 and 588 by 1,284 of 1,314. Neurons 18 and 680 are exceptions; steering raises them.

## Experiment 3 — puzzle gain vs normal-play cost

![fig3](figures/fig3_tradeoff.png)

| condition | solve rate | gained / lost | moves changed (CCRL) | cp per position |
|---|---|---|---|---|
| clean | 88.56% | – | – | 0 |
| top 10 off | 90.38% | 201 / 19 | 1.9% | −1.1 |
| top 30 off | 91.37% | 334 / 53 | 6.8% | −3.0 |
| top 100 off | 91.92% | 498 / 162 | 18.5% | −10.0 |
| paper steering | 92.46% | 519 / 129 | 20.5% | −9.0 |
| random 30 / 100 off | 88.29% / 87.96% | – | 4.5% / 8.3% | −0.25 / +0.18 |

When override-neuron or steering changes alter a normal-play move, the new move is worse by ≥100 cp
17–28% of the time and better by ≥100 cp only 3–7% of the time. Random changes are neutral. **The
override is a learned prior that is mostly correct.** Forgotten puzzles are where it misfires.

## Experiment 4 — value-gated release (and why it is not about the neurons)

Gate: play the proposed move P instead of Q only if the clean value head rates the position after P
higher than the position after Q.

| proposer | gate margin | solve rate | lost | cp / position |
|---|---|---|---|---|
| top 30 off | 0 | 91.73% | 5 | −0.26 |
| top 100 off | 0 | 93.20% | 14 | −1.18 |
| paper steering | 0 | 93.21% | 11 | −0.90 |
| *clean runner-up* | 0.05 | 93.80% | 29 | +1.09 |
| *value-best of clean top 3* | 0.05 | **95.16%** | 37 | **+0.77** |
| *random 100 off* | 0 | 89.10% | 6 | +0.69 |

The gate is a good filter. But the controls (italic) show that the gain comes from the extra ply of
value look-ahead, not from the override neurons. This matches the paper's finding that search fixes
forgotten puzzles.

## Experiment 5 — policy vs value

![fig4](figures/fig4_policy_value.png)

- **At the root of A positions,** switching off the top 30 neurons moves the policy gap by +1.19
  (≈1.8 SD) and root q by +0.057 (≈0.35 SD). On D positions the value change is ≈0. Across all 1,024
  neurons, the override set sits at z = 3.07 for policy and 1.55 for value.
- **One ply deeper,** in the child positions after T and after Q, the neurons barely matter. The value
  head prefers T 96.1% of the time clean and 95.0% with the top 100 off.
- **Reading:** the neurons are a policy-dominant "danger here" signal that also makes the value head
  slightly cautious at the root. The policy/value asymmetry seen in Exp 4 is mainly a depth effect:
  after the sacrifice, the payoff is visible on the board.

## Experiment 6 — what the neurons respond to

![fig5](figures/fig5_squares.png)

- **Where they fire:** on the target square of the tactical move (T_to 20–50× over area for n680,
  n331, n426, n18, n804), on other opponent pieces we attack, and in the opponent king zone. They do
  not fire on our own king zone or on our attacked pieces.
- **What they correlate with (CCRL, Spearman):** king-danger terms 0.27–0.34, checks available 0.20,
  own mobility 0.25. They do **not** correlate with Stockfish's opponent-threats term (−0.04), the
  concept the steering vector was built from. Static features explain little overall (OLS R² 0.20).
- **Two families:** king-attack neurons (18, 554, 588) and capture neurons (419, 426, 804, 331, 300).
- Firing strength alone does not separate forgotten from solved puzzles. The 30-neuron index is
  0.52 SD for A and 0.63 SD for C, both relative to CCRL.

**Reading:** a learned brake on *our own forcing moves* into the opponent's camp. It is a safety prior,
but computed from our candidate move, not from the opponent's threats. The "opponent threats" concept
works for steering because it overlaps with the same neurons, not because it names their function.

## Experiment 7 — where look-ahead and brake meet

![fig6](figures/fig6_meeting_point.png)

Data: A positions with a PV of ≥3 plies and distinct first/third target squares (n = 1,680); C as a
contrast (n = 1,457). t1 = token of the first move's target square.

- **The brake acts only at t1.** Switching off the 30 neurons at T_to alone gives +1.09 of the +1.20
  gap gain from switching them off everywhere. Every other square tried gives ≤0.06. The effect is
  move-specific: T +1.10 logits, other moves to the same square +0.32, all other moves +0.04.
- **The brake ignores look-ahead.** Cutting the t1→t3 entries in L12H12 and L13H3 lowers the gap by
  1.04 (control cut: 0.14). The brake changes by only −2.4%. Holding the brake at its clean values,
  the cut still costs 0.95, so only ~8% of the look-ahead effect flows through the brake (C: ~18%).
- **What drives the brake.** Attribution on brake activation at t1 is dominated by encoder14 heads
  that *lower* it. Zeroing six of them raises summed activation by 72%, yet moves the gap by only
  −0.09. Raw activation is a poor proxy, because neurons differ in their per-unit effect. Zeroing
  **L13H1** alone flips 22% of A (gap +0.23): an upstream head that contributes to the override.

## The circuit, as far as we have it

```
 earlier layers ──► candidate tactical move found (T top-1 by encoder13)
                     │
 L12H12, L13H3 ──────┤ look-ahead: t1 attends to t3 ─► "this move works" written into token t1
                     │
 FFN14 brake neurons ┤ fire on destination squares of our forcing moves
 (18, 680, 419, …)   │   ─► "don't" written into token t1 (independent of look-ahead)
                     │
 L13H1, enc14 attn ──┘ further contributions (partly unexplained)
                     ▼
 policy head: query(T_from) · key(t1) ─► logit(T) falls below logit(Q)
```

The override is not a component that *reads* the look-ahead result and vetoes it. Two independent
signals are added into the same token, and in forgotten puzzles the prior wins.

## Caveats

- **C is a weak control** for neuron selection. T is strongly #1 in solved puzzles, so suppressing
  anti-tactic neurons can only help it. D agreement and Stockfish quality are the real cost measures.
- **D agreement ≠ quality.** Exp 3b measures quality only where the move changed, at depth 16.
- **Value-gate comparisons are confounded by depth.** The gate adds a ply, and Exp 5 shows the ply is
  what matters.
- **First-order attribution** is validated for single-neuron ablation (r 0.998). It is unreliable for
  large changes such as steering raising neurons 18 and 680.
- **The concept correlations** use static Stockfish 8 terms, side-to-move view. Most of the neurons'
  variance is unexplained.
- **Elo has not been measured.** The quality cost comes from single-move Stockfish scores, not
  tournament play.

## Next steps

1. **What writes the brake at t1?** Path-patch from encoder ≤13 components into the brake's *effect*
   (grad × act on the gap), not its raw activation. Start with L13H1.
2. **The second override path** in encoder14 attention (620 A puzzles lost there).
3. **Tournament check:** top 10/30 off vs clean vs steering, short time control, for Elo instead of cp.
4. **Optional:** an SAE or transcoder on the FFN14 input, to see whether the brake splits more cleanly
   into the king-attack and capture families.
