# Direction 1 — results log

Code labels: `encoder{j}`, j = 0..14. Paper "L{j}" = residual after encoder j; "Full" = after encoder14.

## Experiment 1 — sublayer ablation (2026-12-01)

Groups (`build_groups.py`): A = forgotten, correct move T top-1 at L13 (3,781, = paper's count);
B = forgotten earlier (4,867); C = solved sample (3,781); D = CCRL positions (3,000 eval; another
3,000 used only for the per-square sublayer means).
T = correct move, Q = clean model's pick (runner-up for C).

Sanity (`sanity.py`): no-op hooks and hooked-vs-original forward are bit-identical; A is 100% top-1 at
L13; forgotten puzzles top-1 after encoder14 attention = 63.39% (paper 63.4%).

Sweep (`run_exp1.py`, `results/exp1_summary.csv`), selected rows:

| condition | A flip | B flip | C break | D top-1 agree | D KL |
|---|---|---|---|---|---|
| ffn14 zero | **0.834** | 0.477 | **0.061** | 0.612 | 0.89 |
| ffn14 mean | 0.009 | 0.003 | 0.994 | 0.067 | 1.55 |
| attn14 mean | 0.249 | 0.057 | 0.077 | 0.806 | 0.12 |
| ffn13 mean | 0.132 | 0.033 | 0.179 | 0.796 | 0.10 |
| ffn13 zero | 0.308 | 0.159 | 0.370 | 0.623 | 0.30 |
| ffn12 zero | 0.504 | 0.358 | 0.458 | 0.432 | 0.83 |
| ffn11 zero | 0.488 | 0.324 | 0.391 | 0.428 | 0.85 |

Findings
1. **The final block's skip connection is effectively unused.** Scaling the residual term of
   encoder14's FFN skip by 0 / 0.5 / 2 changes the top move on ≤0.2% of A, C and D. The final policy is
   computed by FFN14 from its input; earlier layers reach the output only through FFN14.
   (FFN14's CCRL mean output has norm ~6,900 per square vs ~8 for α·residual.)
2. Hence **mean-ablating FFN14 is not a valid test**: it replaces the whole final representation with an
   average position (C break 99%, D agreement 7%). Zero-ablating FFN14 instead equals reading out after
   encoder14's attention (agrees with the lens readout on 99.3% of A).
3. **Without FFN14, 83% of A and 48% of B are solved and only 6% of solved puzzles break**, but the top
   move changes on 39% of ordinary positions. FFN14 carries both the override and a lot of general
   policy (the paper's L13→Full Elo gap is ~600). Sublayer-level ablation cannot separate the two.
4. Of A, 620 puzzles (16.4%) already lose T in encoder14's attention; FFN14-zero does not recover them
   (1.5%). Attention in encoder14 is a second, smaller override path (attn14 mean: A flip 25%, C break 8%).
5. Zeroing a mid-network FFN (ffn11/12/13) flips many A puzzles but breaks a similar share of C and
   ~40–57% of D top moves: unspecific damage, not evidence of an override there. Mean-ablations of
   encoder11–13 sublayers have small, unspecific effects.

Next: neuron level inside FFN14 (1024 squared-ReLU neurons; zero is their natural rest state).
Rank by attribution patching on A vs C, confirm top-k by ablation, require C/D to be preserved.

## Experiment 2 — FFN14 neurons (2026-12-01)

`run_exp2.py`; results in `results/exp2_*.{csv,pt}`. Neurons ranked on random selection halves of
A/C/D; numbers below are on the other halves (A 1,891, C 1,891, D 1,500) plus all of B (never used
for selection). "Off" = activation zeroed on all squares.

- Attribution patching (grad × activation) predicts real single-neuron ablation almost exactly:
  r = 0.998 on A, 0.996 on C (60 neurons, 600 puzzles each).
- Effects are spread out: the top neuron moves the gap by +0.13 logits; the top 10 / 30 / 100 hold 22% /
  40% / 71% of the positive attribution. Positive and negative attribution sums nearly cancel
  (+2.75 / −2.73), so there are pro-tactic neurons too.

| neurons off | A flip | B flip (held out) | C break | D top-1 agree |
|---|---|---|---|---|
| top 1 | 0.166 | 0.060 | 0 | 0.995 |
| top 3 | 0.302 | 0.114 | 0 | 0.992 |
| top 10 | 0.527 | 0.267 | 0 | 0.985 |
| top 30 | 0.745 | 0.450 | 0 | 0.940 |
| top 100 | 0.885 | 0.700 | 0.001 | 0.815 |
| top 300 | 0.938 | 0.836 | 0.010 | 0.602 |
| random 10 (3 seeds) | 0.009–0.012 | ≤0.006 | 0 | 0.98–0.99 |
| random 100 (3 seeds) | 0.03–0.16 | 0.02–0.07 | ≤0.003 | 0.92–0.93 |
| paper steering (threats_opponent_ph, enc13/ln2, α −0.5) | 0.876 | 0.601 | 0 | 0.798 |

- Ranking with a penalty for predicted C/D harm ("specific") gives nearly the same sets.
- Top neurons (18, 680, 419, 331, 300, 548, 554, 426, 804, 588) fire 1.5–4× more on A than on C; most
  are almost always active (squared-ReLU, > 0 on 97–100% of A).
- Steering mediation (first order): of the steering's predicted gap gain, the top-10 mediating neurons
  carry 54%; 7 of the top-10 mediators are among the top-10 override neurons (18/30, 66/100).
  Steering mostly *silences* them (548: −949 of 1525; 588: −1284 of 1314), except 18 and 680, whose
  activation it raises (first-order estimate unreliable for changes that large).
- Caveat: C is a weak control here (T is strongly #1 in solved puzzles, so suppressing anti-tactic
  neurons can only help it). D agreement counts changed moves, not worse moves; move quality still
  needs checking.

## Experiment 3 — paper metric and move quality (2026-12-01)

`run_exp3.py`. Neuron sets = top-k by Exp 2 ranking (chosen on the forgotten set's selection half).

3a, full-PV solve rate on the 10k general puzzle set (authors' `evaluate_steered`; clean and steering
reproduce the paper exactly):

| condition | solve rate | gained | lost |
|---|---|---|---|
| clean | 88.56% | – | – |
| paper steering | 92.46% | 519 | 129 |
| top 10 neurons off | 90.38% | 201 | 19 |
| top 30 neurons off | 91.37% | 334 | 53 |
| top 100 neurons off | 91.92% | 498 | 162 |
| random 30 off | 88.29% | 34 | 61 |
| random 100 off | 87.96% | 63 | 123 |

3b, move quality on 6,000 CCRL positions (none used for selection). Where the top move changes,
Stockfish 17.1 (depth 16) scores new vs clean move from the mover's view (cp, clipped ±1000).

| condition | moves changed | mean Δ when changed | median Δ | worse ≥100cp | better ≥100cp | cp per position (all) |
|---|---|---|---|---|---|---|
| random 30 | 4.5% | −5.5 | 0 | 7.4% | 4.8% | −0.25 |
| random 100 | 8.3% | +2.2 | 0 | 5.0% | 5.0% | +0.18 |
| top 10 | 1.9% | −56.7 | −9 | 28.4% | 6.9% | −1.1 |
| top 30 | 6.8% | −43.7 | −3 | 17.4% | 3.2% | −3.0 |
| top 100 | 18.5% | −53.8 | −10 | 19.2% | 3.2% | −10.0 |
| paper steering | 20.5% | −43.9 | −6 | 17.5% | 4.1% | −9.0 |

Findings
- Random neuron changes are quality-neutral. Override-neuron and steering changes are not: when they
  change a normal-play move, the new move is worse by ~45–55 cp on average, with worse ≥100cp 4–5× as
  often as better. The override neurons encode a prior that is mostly right in ordinary play —
  consistent with the paper's "learned prior" reading.
- The cost is concentrated in few positions. Per position overall: top 10 costs ~1 cp (1/8 of steering)
  for about half of steering's puzzle gain with 1/7 of its losses; top 30 costs ~3 cp (1/3 of
  steering) for ~3/4 of its gain. Steering reaches the highest solve rate at the highest cost.
- Stockfish run note: LeelaBoard copies keep a move stack that python-chess replays on top of the
  current FEN — always send `chess.Board(fen)` to engines. 7 engines × 2 threads: 5,672 evals in 283 s.

## Experiment 4 — value-gated release, and its controls (2026-12-01)

`run_exp4.py`, `run_exp4b.py`. Gate: play the proposed move P instead of the clean pick Q only if the
clean value head's q = W − L after P beats q after Q by > margin. Solve rate = full PV on the 10k set
(my evaluator reproduces Exp 3a per puzzle when ungated). Cost = Stockfish cp per CCRL position
(6,000 positions; + = better play than clean).

| proposer | margin | solve rate | lost | cp / position |
|---|---|---|---|---|
| clean | – | 88.55% | – | 0 |
| top 10 neurons | ungated / 0 | 90.37% / 90.49% | 19 / 1 | −1.10 / −0.04 |
| top 30 neurons | ungated / 0 | 91.36% / 91.73% | 53 / 5 | −2.97 / −0.26 |
| top 100 neurons | ungated / 0 | 91.92% / 93.20% | 161 / 14 | −9.96 / −1.18 |
| paper steering | ungated / 0 | 92.46% / 93.21% | 128 / 11 | −9.00 / −0.90 |
| **controls (no override neurons)** | | | | |
| clean runner-up | 0 / 0.05 | 93.81% / 93.80% | 94 / 29 | +0.54 / +1.09 |
| value-best of clean top 3 | 0 / 0.05 | **95.22% / 95.16%** | 116 / 37 | −0.42 / **+0.77** |
| random 30 neurons | 0 | 88.80% | 5 | +0.21 |
| random 100 neurons | 0 | 89.10% | 6 | +0.69 |

Findings
- The gate works as a filter (on CCRL, accepted changes −5 to −16 cp vs rejected −65 to −104 cp; on
  forgotten puzzles it accepts T 97–98% of the times it is proposed).
- **But the gain is the value head's, not the neurons'.** A one-ply value check over the clean
  policy's own top 2–3 moves beats every neuron/steering proposer on both axes: 95.2% solve rate and
  slightly *better* normal play (+0.8 cp), vs 93.2% / −1 cp for gated top-100 or gated steering.
  This is a tiny search; it matches the paper's finding that search corrects forgotten puzzles.
- So Exp 4 is not evidence for the override neurons as a practical lever. Exps 2–3 still stand as the
  mechanistic result (the override is concentrated in identifiable FFN14 neurons; steering acts through
  them; they encode a prior that is right on average in normal play).
- Open question raised: the value head (which reads the same FFN14-dominated final stream) is not
  fooled where the policy is. How do the override neurons affect value vs policy?

## Experiment 5 — policy vs value (2026-12-01)

`run_exp5.py`. Held-out halves (A 1,891, C 1,891, D 1,500). Root q = W − L of the side to move.

Part 1, root ablation (mean change; clean spread = std across positions):

| group | neurons off | Δ policy gap | Δ root q | spread: gap / q |
|---|---|---|---|---|
| A | top 10 / 30 / 100 | +0.66 / +1.19 / +1.89 | +0.019 / +0.057 / +0.065 | 0.67 / 0.155 |
| A | random 100 | −0.16 | −0.000 | |
| C | top 10 / 30 / 100 | +0.16 / +0.55 / +0.93 | +0.010 / +0.047 / +0.052 | 1.40 / 0.181 |
| D | top 10 / 30 / 100 | ≈0 / −0.03 / −0.17 (log p top) | +0.001 / +0.005 / +0.004 | 0.58 / 0.203 |

Part 2, per-neuron linearized effects (all 1024 neurons, root):
- A: top-30 override neurons z = 3.07 on policy, 1.55 on value; percentile of |effect| 97 (policy)
  vs 87 (value); they hold 21% of the policy effect but 8% of the value effect. Correlation of
  policy and value effects across neurons: 0.31 (A), 0.48 (C), 0.10 (D).

Part 3, value head's own lookahead (children after T and after Q, group A eval, neurons zeroed in the
child pass):

| neurons off | q after T | q after Q | gap | prefers T |
|---|---|---|---|---|
| none | 0.237 | −0.092 | 0.329 | 96.1% |
| top 30 | 0.219 | −0.104 | 0.322 | 95.5% |
| top 100 | 0.199 | −0.102 | 0.300 | 95.0% |
| random 100 | 0.233 | −0.088 | 0.321 | 97.0% |

Per-neuron attribution of the child value gap: top-30 override neurons hold 3.8% of it; correlation
with their root policy effect −0.11.

Findings
- The override neurons are **policy-dominant but not invisible to the value head**. At the root of
  tactical positions they push the policy gap by ~1.8 SD and root value down by ~0.35 SD (q −0.06);
  random neurons do neither. On ordinary positions (D) they barely touch value.
  Reading: they act like a "danger here" signal that makes both heads more cautious in sharp positions.
- **The value head's correct preference does not come from ignoring these neurons; it comes from the
  extra ply.** In the child positions the neurons hardly matter (preference for T 96.1% → 95.0% with
  100 off) and the attribution is unrelated to the root override. After the sacrifice, the payoff is
  visible; the root policy must anticipate it.
- So the policy/value asymmetry is mostly a depth effect, not a write direction only the policy reads.

## Experiment 6 — what makes the override neurons fire (2026-12-01)

`run_exp6.py`. Activations of the top-30 override neurons at the root; override index = mean per-neuron
z-score (z over CCRL). Features: Stockfish 8 static terms (authors' modified SF8, phased; read with a
faster reader verified identical to theirs) and python-chess board features, side-to-move view.
Positions: CCRL 6,000, A eval 1,891, C eval 1,891.

Where they fire (activation-mass enrichment over area, 1 = proportional):
- On the **target square of the tactical move**: T_to 20–50× for n18, n680, n331, n426, n804 (3–12× for
  the rest), in both A and C. Other attacked opponent pieces: 2–16×. Q_to: ~1–5×. T_from: < 1.
- Generally on opponent pieces we attack (CCRL 2–10×) and the opponent king zone (A/C 3–5×).
- Not on our own king zone (< 1) or our attacked pieces (mostly < 1).

What they correlate with (Spearman, CCRL):
- King-attack terms for both sides (opp king danger 0.34, own king danger 0.27), opponent-king-zone
  attacks 0.25, own mobility 0.25, checks available 0.20.
- **Not** Stockfish's opponent-threats term (−0.04) or own threats (−0.03) — the concept the best
  steering vector was built from. Static features explain little overall (OLS R² = 0.20).
- Two families: king-attack neurons (18, 554, 588: ρ 0.35–0.46 with king danger, 0.27–0.29 with checks
  available) and capture neurons (419, 426, 804, 331, 300: ρ 0.22–0.49 with captures available /
  pieces attacked, negative with king danger).
- The 30-neuron index is similar in A and C (0.52 vs 0.63 SD above CCRL): firing alone does not
  separate forgotten from solved puzzles.

Reading
- The override neurons are not an "opponent threatens me" detector. They sit on the destination
  squares of forcing moves into the opponent's camp (captures, king attacks), most strongly on the
  very square of the tactical move the network has found, and push against moves to it — a learned
  brake on forcing moves. In effect a safety prior, but computed from our own forcing moves, not from
  the opponent's threats; the paper's concept label is a proxy for this mechanism.
- Firing on T_to specifically (beyond other attacked pieces) suggests the brake engages on the
  candidate the earlier layers computed. Next: does it read the look-ahead signal (L12H12 / L13H3
  relay into the first-move target square) — and which encoder14 heads write into T_to?

## Experiment 7 — does the brake read look-ahead? (2026-12-01)

`run_exp7.py` + follow-up checks. A eval (1,680) and C eval (1,457) puzzles with PV ≥ 3 and distinct
first/third targets. t1 = first-move target token. Brake = top-30 override neurons.

Look-ahead cuts (entry t1 → t3 zeroed after softmax), A:

| cut | brake activation at t1 | gap change | gap change, brake held at clean values |
|---|---|---|---|
| L12H12 | −2.2% | −0.62 | |
| L13H3 | +1.6% | −0.34 | |
| both | −2.4% | −1.04 | −0.95 |
| control both (most-attended other key) | +0.3% | −0.14 | −0.12 |

C (solved): both cut → brake +15% (control +6%), gap −1.05, brake held −0.86.

Where the brake acts (A, zero the 30 neurons on chosen squares only):
T_to +1.09 · T_from +0.03 · Q_from +0.05 · Q_to +0.06 · either king ≈0 · all 64 squares +1.20.
Logit changes with brake off: T +1.10, other moves to the same square +0.32, all other moves +0.04.

Heads: per-head attribution of brake activation at t1 is dominated by encoder14 heads that *lower* it
(zeroing L14H4: +19%; six such heads: +72%) — yet those raise the gap by only −0.09 in total, so raw
summed activation is a poor proxy for the brake's effect (neurons differ in per-unit effect). Zeroing
L13H1 alone flips 22% of A (gap +0.23): an upstream head contributing to the override.

Findings
- **The brake does not read the look-ahead signal.** Cutting the L12H12/L13H3 relay barely moves it in
  forgotten puzzles; holding it fixed removes only ~8% of the look-ahead effect on the gap (A), ~18%
  (C, where look-ahead slightly suppresses the brake).
- **Both act at the same square.** The brake's entire effect is at the tactical move's target square
  and is mostly specific to that move (3.4× more than other moves to the square). Look-ahead writes
  "this move works" into that square via attention; the brake writes "don't" via FFN14. The override
  is the outcome of two independent signals meeting at one token.
- Method note: measure the brake by its effect (patching / grad × act), not by summed activation.

## Experiment 8 — what feeds the brake (2026-12-02)

`run_exp8_sanity.py`, `run_exp8a.py`, `run_exp8b.py`, `run_exp8c.py`, `run_exp8d.py`,
`run_exp8a_ctrl.py`. Positions are the Exp 7 set: A eval (n = 1,680) and C eval (n = 1,457) with
PV >= 3 and distinct first/third target squares; t1 = token of the first PV move's target square.

**The GPU was not usable.** The unrelated training job held 6.8–7.0 of 7.5 GiB for the whole run; our
model could not even be loaded (OOM at 58 MiB free). Everything below ran on CPU at batch 32. This is
a resource caveat, not a method change: the sanity numbers reproduce Exp 7 exactly.

**Sanity (reproduced first).** Clean brake at t1 = 1517.224 (Exp 7: 1517.2); "cut both" (L12H12 +
L13H3, entry t1 -> t3) gap change = −1.038 (Exp 7: −1.038); same cut with the brake held at clean
values = −0.952 (Exp 7: −0.952).

**Readout.** M(x) = sum_n w_n a_n(x, t1), with w_n = mean over A eval of −d gap / d a_n(t1) in the
clean model. 27 of 30 w_n are positive (mean 6.3e-4, range −6.6e-4 to +1.4e-3). w computed on C
correlates with w_A at r = 0.663 (cos 0.887), so the per-neuron effect direction is broadly shared.

M is a better proxy than raw summed activation, but not a perfect one. Per puzzle, M tracks the real
gap gain from zeroing the 30 brake neurons with r = 0.758 (slope 1.25); raw summed activation at t1
gives r = 0.670. Mean M = 0.927, mean real gap gain = +1.201.

### 8a. Upstream attribution of the brake's effect

Attribution is −grad·output for every attention head in encoders 10–14 (120), FFN outputs 10–13 (4),
and encoder14's attention output as a whole (1). Top A components (dM = predicted change in M if the
component is zeroed):

| component | dM (A) | dM (C) | note |
|---|---|---|---|
| ATTN14 | **+1.111** | +0.394 | M readout; true brake-effect change +0.27 A, −0.14 C (8c) |
| FFN13 | −0.494 | −0.294 | feeds the brake |
| FFN11 | −0.472 | −0.442 | feeds the brake |
| FFN12 | −0.288 | −0.287 | feeds the brake |
| L14H4 | +0.165 | +0.044 | suppresses |
| L12H4 | −0.105 | −0.078 | feeds |
| L14H7 | +0.089 | +0.027 | suppresses |
| L12H12 | +0.088 | +0.121 | suppress (but see ablation below) |
| L13H16 | −0.086 | −0.058 | feeds |
| L14H13 | +0.077 | +0.038 | suppresses |
| L13H1 | −0.076 | −0.054 | feeds |
| L14H11 | +0.076 | +0.014 | suppresses |

Per-layer sums (A): layers 10 / 11 / 12 / 13 / 14 heads = +0.077 / −0.086 / +0.061 / −0.205 /
+0.961; FFN10 / 11 / 12 / 13 = −0.073 / −0.472 / −0.288 / −0.494; ATTN14 = +1.111. In C the same
heads/attn sums are +0.035 / −0.076 / +0.136 / −0.223 / +0.330 and ATTN14 = +0.394. The A-vs-C
attribution pattern correlates at r = 0.899 (Spearman 0.873). The largest asymmetry is encoder14's
suppression in the M readout (+1.111 vs +0.394); 8c's true-effect check shows the true brake-effect
changes are much smaller (+0.271 A, −0.136 C), so M overstates this asymmetry.

Real ablation check (zero the component on all squares; A eval):

| component | dM pred | dM real | dgap real | A flip |
|---|---|---|---|---|
| ATTN14 | +1.111 | +2.770 | −0.157 | 0.136 |
| FFN13 | −0.494 | −0.624 | +0.478 | 0.311 |
| FFN11 | −0.472 | −0.740 | +1.158 | 0.511 |
| FFN12 | −0.288 | −0.779 | +1.294 | 0.518 |
| L14H4 | +0.165 | +0.173 | +0.003 | 0.049 |
| L12H4 | −0.105 | −0.136 | +0.066 | 0.180 |
| L14H7 | +0.089 | +0.081 | +0.015 | 0.054 |
| L12H12 | +0.087 | +0.023 | −0.775 | 0.028 |
| L13H16 | −0.086 | −0.110 | −0.008 | 0.071 |
| L14H13 | +0.077 | +0.064 | −0.045 | 0.061 |
| L13H1 | −0.076 | −0.098 | +0.227 | 0.220 |
| L14H11 | +0.076 | +0.078 | −0.122 | 0.026 |
| L11H12 (control) | −0.011 | −0.011 | +0.010 | 0.087 |
| L13H10 (control) | +0.001 | −0.039 | −0.084 | 0.040 |
| L11H2 (control) | −0.035 | −0.037 | −0.065 | 0.081 |

Attribution predicts the real change in M at r = 0.971 (Spearman 0.961) across these 15 components.
The three random controls are near zero. `L13H1` reproduces Exp 7: zeroing it flips 22.0% of A
(Exp 7: 22%), gap +0.227 (Exp 7: +0.23).

Two dissociations matter.
- **L12H12**: zeroing it costs 0.775 of gap (2.8% flip) but moves M by only +0.023. Its effect on the
  decision does not go through the brake. This is the same look-ahead head; the result agrees with
  Exp 7's ~8% brake-mediated share of the t1->t3 cut.
- **ATTN14**: zeroing it raises M by 2.77 (first-order predicts 1.11), so the local readout says
  encoder14 attention suppresses the brake, but the gap moves only −0.157. 8c's true-effect check
  shows M overstates this: the brake's actual effect rises only +0.271. The readout is local: a
  large intervention changes the neurons' per-unit effects, and M overstates the gap consequence.

Across the 12 non-control components, the sign of dM predicts the sign of the gap effect
(Spearman −0.74: components that feed the brake, when removed, lower M and raise the gap), but the
magnitudes are not proportional. The large FFN11/12/13 effects are broad, not dedicated to the
brake: Exp 1 already found that zeroing them breaks C and D at similar rates. They are upstream of
everything, the brake included; 8c asks how much of their A effect is brake-mediated.

**8a reading.** The brake is fed by FFN11–13 and weakly suppressed by encoder14 attention (the M
readout exaggerates this; true brake-effect change +0.27 A, −0.14 C) and by several L14 heads. But
only a few components are both upstream of the brake and causally specific to the decision: L13H1 is
the cleanest small example; L12H4 is weaker; L12H12 is the counterexample whose decision effect
bypasses the brake. Whether the big FFN11/12/13 effects are brake-mediated or generic is what 8c
tests.

**Specificity control.** Repeating the attribution with the same effect-weighted readout over 30
*random* FFN14 neurons (disjoint from the brake) gives no comparable structure: mean |dM| = 0.0026
(max 0.042), against mean |dM| = 0.040 (max 1.111) for the brake; ATTN14 +1.111 vs −0.042, FFN13
−0.494 vs +0.024, FFN11 −0.472 vs +0.023. The random-neuron effect weights are ~45x smaller (mean
1.4e-5 vs 6.3e-4), so this control is weak and noisy; it argues against "any FFN14 drive", not
against all generic explanations.

### 8b. Why the brake is move-specific: weights

The policy head is bilinear: logit(f -> t) = scale * q_f . k_t with scale = 1/sqrt(768) = 0.036084,
q and k both 768-d from a 768-d policy dense1 with Mish. The final LayerNorm is treated as a
first-order map (exact Jacobian-vector product; in double precision it matches finite differences to
1e-10 — the 0.31 self-check line in `exp8b.log` is from the initial float32 version of the check),
and Mish by its local derivative at the clean pre-activation. We push each brake
neuron's dense2 output direction (row of the (1024, 768) matrix) through LN -> policy dense1 ->
policy K at t1, multiply by its activation at t1, sum the 30, and predict the logit change when the
brake is switched off.

Aggregate over A eval (n = 1,680):

| move category | predicted dlogit | real dlogit | n moves |
|---|---|---|---|
| T | +1.053 | +1.099 | 1,680 |
| other moves to the same target t1 | +0.190 | +0.320 | 246 |
| all other moves | 0 (by construction) | +0.039 | 57,078 |

Per position, predicted dlogit(T) vs real: r = 0.892, slope 0.895, intercept 0.157. The linear model
gets T nearly right and is only 0.05 low on average, but it underpredicts other moves to t1 by ~40%
(ratio to T 0.18 predicted vs 0.29 real). The key change at t1 is shared by all moves to that square;
it is large (removing the brake changes ||k_t1|| by 46% on average) and strongly anti-aligned with
T's query (mean cos(q_T, dk) = −0.41, vs −0.09 for the average other query). The query dot product
ratio is 5.6 (predicted) vs ~3.4 (real, from the 0.29 other/T ratio).

**Answer.** The *key* explains why every move to t1 is penalized at all (0.32 vs 0.04 elsewhere).
The *query* at T's from-square explains why T is penalized about 3.4x more than other moves to the
same square. It is not the key alone: a pure key change would predict equal effects. The linear
model overstates the query's share, but the qualitative decomposition is clear. Per neuron, the
ratio varies: neuron 18 (king-attack family) is the extreme (its contribution suppresses T but
slightly helps other moves to t1; T/other ratio −7.1), capture neurons 331/426/300/419 are ~2–4.5x,
neuron 554 is ~2.8x, and a few neurons (663, 597, 855, 981) are non-specific or opposite. So the
shared key direction is itself a sum of neuron-specific directions with different query alignments.

There are no legal moves from t1 in this position set (t1 is the destination of the not-yet-played
first PV move, so no own piece stands there), so that category is empty by construction.

### 8c. Path patching, and the true brake route

Top six by real |dM| (ATTN14, FFN12, FFN11, FFN13, L14H4, L12H4) plus two random controls (L12H1,
L14H9). For each, zero the component on all squares, record the 30 brake activations, then run clean
but overwrite the brake at t1 with the ablated values. through = gap(patched) − gap(clean); total =
gap(ablated) − gap(clean); rest = total − through. The top three and the controls are repeated with
mean ablation over D_means. A eval:

| component | ablation | total dgap | through brake | rest | fraction |
|---|---|---|---|---|---|
| ATTN14 | zero | −0.157 | −1.787 | +1.630 | 11.3 |
| FFN12 | zero | +1.294 | +0.971 | +0.323 | 0.75 |
| FFN11 | zero | +1.158 | +0.954 | +0.204 | 0.82 |
| FFN13 | zero | +0.478 | +0.751 | −0.273 | 1.57 |
| L14H4 | zero | +0.003 | −0.186 | +0.190 | −56.9 |
| L12H4 | zero | +0.066 | +0.176 | −0.110 | 2.66 |
| L12H1 (control) | zero | −0.009 | −0.010 | +0.001 | 1.02 |
| ATTN14 | mean | +0.037 | +0.441 | −0.404 | 12.1 |
| FFN12 | mean | −0.152 | +0.200 | −0.352 | −1.32 |
| FFN11 | mean | −0.524 | +0.095 | −0.619 | −0.18 |

C eval:

| component | ablation | total dgap | through brake | rest | fraction |
|---|---|---|---|---|---|
| ATTN14 | zero | −1.557 | −1.354 | −0.203 | 0.87 |
| FFN12 | zero | −1.786 | +0.266 | −2.052 | −0.15 |
| FFN11 | zero | −1.841 | +0.261 | −2.102 | −0.14 |
| FFN13 | zero | −1.862 | +0.171 | −2.033 | −0.09 |
| L14H4 | zero | −0.010 | −0.063 | +0.054 | 6.47 |
| L12H4 | zero | +0.302 | +0.107 | +0.195 | 0.35 |
| L12H1 (control) | zero | −0.000 | −0.003 | +0.003 | 11.3 |
| ATTN14 | mean | −0.840 | +0.133 | −0.973 | −0.16 |
| FFN12 | mean | −1.151 | −0.121 | −1.030 | 0.11 |
| FFN11 | mean | −1.458 | −0.186 | −1.272 | 0.13 |

Activation patching transplants activations across network states, so the fractions alone are not
trustworthy. We therefore measured the brake's *true* effect directly: gap(brake off) − gap(brake on)
under the component ablation, minus the same quantity clean. The change is d; the gap contribution
of the brake is −d (the "brake route"). This costs one extra pass per component. A eval (clean brake
effect +1.201):

| component | net dgap | path-patch route | d(true brake effect) | true brake route | true fraction |
|---|---|---|---|---|---|
| FFN11 | +1.158 | +0.954 | −1.077 | +1.077 | 0.93 |
| FFN12 | +1.294 | +0.971 | −1.087 | +1.087 | 0.84 |
| FFN13 | +0.478 | +0.751 | −0.892 | +0.892 | 1.86 |
| L12H4 | +0.066 | +0.176 | −0.060 | +0.060 | 0.90 |
| ATTN14 | −0.157 | −1.787 | +0.271 | −0.271 | 1.72 |
| L14H4 | +0.003 | −0.186 | +0.056 | −0.056 | (net ~0) |
| L12H1 (control) | −0.009 | −0.010 | +0.007 | −0.007 | (net ~0) |
| L14H9 (control) | −0.039 | −0.051 | +0.023 | −0.023 | (net ~0) |

For FFN11, FFN12, FFN13 and L12H4 the path patch is confirmed: the true brake routes are 1.077,
1.087, 0.892 and 0.060, i.e. **93%, 84%, 186% and 90% of the net effect**. For FFN11/12/13 the patch
is 0.1–0.15 low (it touches only t1; Exp 7 found 91% of the brake's effect is at t1); for L12H4 it is
2.9x high (0.176 vs 0.060), but the true fraction is still 90%. These are the components that feed
the brake. For ATTN14 the path patch is wrong by 6.6x: the true brake effect rises only +0.271, not
+1.787. Encoder14 attention weakly suppresses the brake in A; its decision effect is mostly
elsewhere. L14H4's net is zero and its true route −0.056; the fraction is undefined.

C eval (clean brake effect +0.541, less than half of A):

| component | net dgap | path-patch route | d(true brake effect) | true brake route | true fraction |
|---|---|---|---|---|---|
| ATTN14 | −1.557 | −1.354 | −0.136 | +0.136 | −0.09 |
| FFN12 | −1.786 | +0.266 | −0.490 | +0.490 | −0.27 |
| FFN11 | −1.841 | +0.261 | −0.496 | +0.496 | −0.27 |
| FFN13 | −1.862 | +0.171 | −0.476 | +0.476 | −0.26 |
| L12H4 | +0.302 | +0.107 | −0.142 | +0.142 | 0.47 |
| L14H4 | −0.010 | −0.063 | −0.007 | +0.007 | (net ~0) |
| L12H1 (control) | −0.000 | −0.003 | −0.010 | +0.010 | (net ~0) |
| L14H9 (control) | +0.003 | −0.012 | −0.000 | +0.000 | (net ~0) |

**A/C contrast, corrected.** FFN11/12/13 feed the brake in both groups: zeroing them reduces the
brake's effect by 1.08/1.09/0.89 in A and 0.50/0.49/0.48 in C. What differs is the net. In A the
brake route is 84–186% of the net and has the same sign, so removing these FFNs helps T *by removing
the brake*. In C the brake route is +0.48 to +0.50 (it would help T by ~0.5) while the net is −1.79
to −1.86: a direct damage of ~2.3 dominates, and the brake route offsets only a quarter of it. So
the upstream→brake wiring is present in both groups; the brake is a stronger lever in A (clean
effect 1.20 vs 0.54), and only in A does it dominate the decision. ATTN14 is not a brake route in
either group (true routes +0.27 A, −0.14 C); its large path-patch numbers are artifacts. L12H4 is
90% brake-mediated in A and 47% in C. The earlier small fractions for the C path patch (−0.09 to
−0.15) were in the right direction but the wrong size; the true routes are ~+0.48 to +0.50.

The mean-ablation repeats do **not** preserve the zero-ablation effects: ATTN14 flips from −0.157
(zero) to +0.037 (mean) in A, FFN12 from +1.294 to −0.152, FFN11 from +1.158 to −0.524. In C the
signs are stable for FFN11/12 (both negative), but the mean-ablation path-patch route is again small.
Replacing a component by its CCRL per-square mean is a different intervention from deleting it, and
in this network (dead final skip) the two can change the sign. The zero-ablation result is the causal
"remove the component" test; the mean repeats show baseline sensitivity, not a second estimate of
the same quantity.

### 8d. Heterogeneity: is look-ahead coupled to the brake in some puzzles?

Cut both (L12H12 + L13H3, entry t1 -> t3) and measure dM = M_cut − M_clean per A eval puzzle.

Distribution of dM (n = 1,680): mean +0.042 (+4.5% of mean M = 0.90), sd 0.181, min −0.959,
q10 −0.114, q25 −0.018, median +0.005, q75 +0.105, q90 +0.256, max +1.204; skew +0.59, excess
kurtosis 5.17. 41% of puzzles are negative, 10.7% lose more than 10% of M, 3.0% lose more than 25%.
So on average the cut does **not** reduce the brake's effect (M slightly rises, while the raw
activation fell 2.4% in Exp 7); the true brake effect on the gap barely moves (+1.201 -> +1.182,
−1.5%). The per-puzzle readout is meaningful: corr(dM, change in the real brake effect) = 0.576.

"Coupled" = bottom quartile of dM (n = 420, the puzzles where the cut reduces the brake's effect
most); the rest n = 1,260.

| metric | coupled | rest | Cohen's d | Mann-Whitney p |
|---|---|---|---|---|
| rating | 1695 | 1787 | −0.23 | 1e-4 |
| PV length | 4.58 | 4.64 | −0.04 | 0.83 |
| M_clean | 1.120 | 0.863 | +0.68 | <1e-4 |
| clean gap | −0.913 | −0.687 | −0.34 | <1e-4 |
| dgap under cut | −1.492 | −0.886 | −0.51 | <1e-4 |
| change in real brake effect | −0.269 | +0.065 | −0.95 | <1e-4 |
| king-family share | 0.244 | 0.252 | −0.05 | 0.24 |
| capture-family share | 0.245 | 0.209 | +0.24 | <1e-4 |
| T is a capture | 88.3% | 75.9% | +0.31 | <1e-4 |
| T is a check | 73.1% | 65.2% | +0.17 | 0.003 |

Theme prevalence (coupled vs rest): sacrifice 77.9% vs 57.4% (+20.5 pp), mate 44.0% vs 30.1%
(+14.0), middlegame 58.8% vs 49.0% (+9.8), mateIn3 16.4% vs 10.4%, mateIn2 23.3% vs 17.7%.

Crude mixture check: BIC for 1 / 2 / 3 Gaussian components is −967 / −2043 / −2171. Two components
beat one by a wide margin, but three beat two as well, so the distribution is better described as a
skewed continuum than as exactly two mechanisms.

The decisive check is that dM and the cut's decision cost are almost independent: corr(dM, dgap) =
−0.062. Deciles of dM (1 = most negative):

| dM decile | mean dM | rating | M_clean | dgap | true d(brake effect) | T capture | T check |
|---|---|---|---|---|---|---|---|
| 1 | −0.259 | 1597 | 1.253 | −2.253 | −0.497 | 0.93 | 0.73 |
| 2 | −0.071 | 1745 | 1.083 | −1.098 | −0.149 | 0.87 | 0.76 |
| 4 | +0.002 | 1961 | 0.689 | −0.102 | −0.007 | 0.51 | 0.44 |
| 7 | +0.104 | 1701 | 1.000 | −1.238 | +0.009 | 0.86 | 0.72 |
| 10 | +0.416 | 1543 | 0.899 | −1.992 | +0.359 | 0.86 | 0.85 |

The cut's cost is large at *both* ends of dM and small in the middle. So dM does not order "how much
look-ahead matters"; it orders which route the cut takes. In the bottom decile the cut reduces the
brake (true effect −0.50) but hurts T even more through other routes; in the top decile it increases
the brake and also hurts T. The middle deciles have the smallest decision cost, the highest rating,
and the fewest captures. Family shares do not separate the groups (king share is flat; capture share
only +3.6 pp in the coupled quartile, and the robust trimmed means are 0.242 vs 0.205).

**Reading.** Not two mechanisms. The look-ahead cut has two partially independent consequences — a
change in the brake's effect at t1, and a direct change in T's representation — and both vary
continuously across puzzles. The coupled tail is real (3% of puzzles lose >25% of the brake's
effect), but it is not the tail where the cut costs the decision most, and it is not explained by
the king-vs-capture neuron families.


Findings
- **Effect-weighting is needed and works.** The fixed readout M = sum_n w_n a_n(t1), with w_n the
  clean per-neuron marginal effect on the gap, predicts the real gap gain from switching the 30
  brake neurons off at r = 0.758 per puzzle (raw summed activation: 0.670). Upstream attribution of
  M matches real ablation at r = 0.971 (Spearman 0.961) across 15 components. The A- and C-derived
  weight vectors agree (r = 0.663, cos 0.887).
- **The brake has a push-pull upstream, but only the feed is robust.** FFN11–13 feed it: zeroing
  them reduces the brake's *true* effect by 1.08/1.09/0.89 in A and 0.50/0.49/0.48 in C. Encoder14
  attention appears to suppress it in the local M readout (+1.11), but the true brake effect rises
  only +0.271 in A and falls 0.136 in C, so the suppression is weak/absent and M overstates it.
  Several L14 heads also move M with small gap effects. These are broad components: Exp 1 already
  showed that FFN11–13 ablation damages C and D, and a random-neuron readout shows no comparable
  upstream structure.
- **Only a few small heads are both upstream and decision-relevant.** L13H1: dM −0.098, dgap +0.227,
  22.0% of A flips (exactly Exp 7). L12H4: dM −0.136, dgap +0.066, 18.0% flips. **L12H12 is the
  counterexample**: dgap −0.775 (2.8% flip) with dM +0.023 — its decision effect bypasses the brake.
- **Move specificity is query-side.** Removing the brake changes the key at t1 by 46% of its norm,
  and that key change is shared by every move to the square: predicted +0.190 vs real +0.320 for
  other moves to t1, against +0.039 for all other moves. T's from-square query multiplies this:
  predicted T +1.053 vs real +1.099 (per-position r = 0.892). The query, not the key, produces the
  ~3.4x T/other ratio; the linear model overstates it (predicted ratio 0.18 vs real 0.29).
- **Where the decision effect flows (8c).** In A, 93%, 84% and 186% of FFN11/12/13's net effect is
  the brake route (measured as the true change in the brake's effect on the gap), and 90% of
  L12H4's. The activation path patch underestimates the FFN11/12/13 routes by 0.1–0.15, is 2.9x
  high for L12H4 (but still gives 90% from the true effect), and is 6.6x high for ATTN14. In C the
  same FFNs still feed the brake (~0.48–0.50) but a direct damage of ~2.3 dominates; the brake route
  offsets only about a quarter of it. So the upstream→brake wiring is present in both groups; the
  brake is a stronger lever in A (clean effect 1.20 vs 0.54) and only in A does it dominate the
  decision. Mean ablation over D_means flips the signs for ATTN14 and FFN12 in A, so these statements
  are conditional on the zero-ablation baseline.
- **Heterogeneity is a continuum, not two mechanisms.** Average coupling is tiny (mean dM +4.5%;
  true brake effect +1.201 -> +1.182), but 3% of puzzles lose >25% of the brake's effect. dM and the
  cut's gap cost are nearly independent (r = −0.06); the cost is large at both ends of dM and small
  in the middle. The coupled tail is enriched for sacrifices, mates, captures and checks, but so is
  the anti-coupled tail; the middle (least affected) has the highest rating and fewest captures.
  King- vs capture-family shares are nearly flat. The cut has two partially independent
  consequences (brake change and direct decision change), each varying continuously.

Caveats
- **M is local.** It is built from clean per-neuron derivatives. Large interventions change those
  derivatives: ATTN14 raises M by 2.77 but moves the gap by only −0.157. Do not read dM as a global
  prediction of dgap; the sign across components is informative (Spearman −0.74), the scale is not.
- **FFN11–13 are broad, not dedicated brake modules.** They are upstream of the whole final
  representation; their ablation damages C and D (Exp 1: C break 37–46%, D agreement 43–62%), yet in
  A 93%/84%/186% of their decision effect is routed through the brake (8c). So the attribution to M
  is real without being a claim that they do nothing else. The random-neuron control is weak (its
  effect weights are ~45x smaller), so it cannot rule out all generic explanations.
- **Activation path patching is only a screen.** It is 0.1–0.15 low for FFN11/12/13, 2.9x high for
  L12H4, and 6.6x high for ATTN14 (through/total 11.3). The true brake-effect change is the
  validated measure; do not read path-patch fractions as causal shares for large interventions.
  Replacing a component by its CCRL mean instead of zeroing also changes the sign for ATTN14 and
  FFN12 in A.
- **C is a weak control** (T is strongly #1 in solved puzzles). D and B were not re-run. All numbers
  are A/C eval halves only, on CPU at batch 32 because the GPU was occupied.
- **8b is a first-order weight argument.** It linearizes LayerNorm and Mish, ignores promotion moves
  (excluded), and ignores the rest of FFN14. It reproduces the T effect (1.05 vs 1.10) and the
  per-position ordering (r 0.892), but underpredicts other moves to t1 by ~40%.
- **8d's readout correlates 0.576** with the true per-puzzle change in the brake's effect. The
  quartile split is validated by the true effect, but individual puzzles should not be over-read.
  The Gaussian-mixture BIC prefers three components over two; treat "two mechanisms" as unsupported.

## Experiment 9 — do FFN11–13 feed the brake specifically? (2026-12-02)

**Why.** Exp 8c concluded that 84–93% of FFN11/12's effect on A runs through the brake, but that
rested on zeroing whole FFN sublayers, and mean ablation flipped the sign of the total effect. Here
the FFN output is replaced only on chosen squares, three ways: zero, the per-square mean over
D_means, and resampling the same square from a random D_means position (seed 0).

**Setup.** `run_exp9.py`, GPU, A eval n=1,680 and C eval n=1,457 (Exp 7 filter). Token sets: t1 (first
PV target), Tfrom (T's from-square), rest (the other 62), all. Brake effect = gap(brake off on all 64
squares) − gap, measured under the same ablation. Clean brake effect: A +1.201, C +0.541 (matches 8a).
Output `results/exp9_token_ablation.csv`.

Change in the brake's effect (d brake) and in the gap, A eval:

| FFN | set | zero: dgap / d brake | mean: dgap / d brake | resample: dgap / d brake |
|---|---|---|---|---|
| 11 | t1 | +0.74 / −0.96 | −0.37 / −0.05 | −0.45 / −0.09 |
| 11 | rest | +0.81 / −1.06 | −0.19 / +0.03 | −0.23 / +0.00 |
| 11 | all | +1.16 / −1.08 | −0.52 / −0.09 | −0.63 / −0.17 |
| 12 | t1 | −0.24 / −0.91 | −0.45 / −0.06 | −0.55 / −0.10 |
| 12 | rest | +0.27 / −1.05 | +0.19 / +0.07 | +0.31 / +0.02 |
| 12 | all | +1.29 / −1.09 | −0.15 / −0.03 | −0.12 / −0.12 |
| 13 | t1 | +0.14 / −0.73 | **−0.53 / −0.43** | **−0.77 / −0.48** |
| 13 | Tfrom | −0.21 / −0.21 | +0.04 / −0.05 | −0.00 / −0.08 |
| 13 | rest | −0.76 / −0.75 | +0.35 / +0.04 | +0.90 / −0.10 |
| 13 | all | +0.48 / −0.89 | +0.00 / −0.37 | +0.26 / −0.56 |

C eval, FFN13 at t1: mean −1.43 / −0.10, resample −1.67 / −0.10 (of a +0.54 brake effect).

**Findings.**
1. **The Exp 8c result for FFN11/12 is a zero-ablation artifact.** Zeroing FFN11 or FFN12 on *any*
   token set (even the 62 "rest" squares, which excludes both t1 and Tfrom) removes ~80–90% of the
   brake's effect. Zero is therefore not a localized test here; it pushes the residual stream off-
   distribution. With mean or resample replacement, FFN11 and FFN12 move the brake by only
   −0.05 to −0.17 on any set. They do not specifically feed the brake.
2. **FFN13 at t1 is a real, localized input to the brake.** Mean and resample replacement agree:
   −0.43 / −0.48 of the brake's 1.20 effect (36–40%), almost all of it at t1 (Tfrom and rest each
   ≤0.10; "all" ≈ "t1").
3. **The same FFN13 output also supports T directly, and more strongly.** Removing it at t1
   *lowers* the gap (−0.53 / −0.77) even though the brake weakens. Splitting: brake route ≈ +0.45,
   so the direct route ≈ −1.0 to −1.25. FFN13 at t1 writes something that helps T and also drives the
   brake that takes part of it back — consistent with a brake that is triggered by the model's own
   support for T at its target square, rather than by an independent "danger" signal.
4. In C the FFN13→brake route at t1 is weaker (−0.10 of +0.54, ~18%), while the direct support is
   large (−1.4 to −1.7).

**Caveats.** D_means are CCRL game positions, not puzzles, so mean/resample replacements are only
"typical" for game positions. Brake off is all 64 squares (Exp 7b: t1 carries ~1.09 of 1.20). One
resample seed. FFN10 and attention components were not re-tested with token-restricted mean
ablation, so the Exp 8a/8c rankings of heads still rest on zero ablation or attribution.

## Experiment 10 — FFN13 neurons at t1: who supports T, who drives the brake (2026-12-02)

**Why.** Exp 9: FFN13's output at t1 supports T directly (~−0.95 of gap when mean-replaced) and drives
the brake (~+0.43). Same neurons (brake as a counterweight to T's own support) or different ones?

**Setup.** `run_exp10.py` (+ `run_exp10_oos.py`), GPU. Per FFN13 neuron j at t1, mean-replacement
attribution (delta = per-square D_means mean − activation): total = delta·∇gap; direct = delta·∇gap with
the 30 FFN14 brake neurons off; brake route = total − direct; support = −direct. Validated by real
mean-replacement at t1 (gap with brake on and off). Outputs `results/exp10_ffn13_neurons.csv`,
`exp10_validation.csv`, `exp10_oos.csv`.

**Attribution vs real (single neurons, A).** Tight: e.g. n259 brake +0.086/+0.089, direct −0.081/−0.089;
n958 direct −0.142/−0.179; random neurons ~0. For large sets the brake route is non-additive: all 1,024
predicted +0.12, real +0.43 (real all-1,024 numbers reproduce Exp 9: total −0.527, brake +0.425,
direct −0.952).

**Mostly separate populations.** Across neurons corr(support, brake route) = +0.03 (Spearman +0.15).
27 neurons have brake route > 0.01, 16 have support > 0.02; only two (n259, n888) do both strongly, and
in those two the support is cancelled almost exactly by the brake (net ≈ 0). Roles are stable across
groups (corr A vs C: brake 0.78, support 0.57).

Real mean-replacement at t1 of neuron sets, ranked on A **selection** half, tested on eval halves:

| set | A: dgap | A: brake route | A: direct | A: flip | C: dgap | C: flip |
|---|---|---|---|---|---|---|
| top-10 brake drivers | +0.292 | +0.365 | −0.073 | 26.5% | +0.096 | 0.1% |
| top-30 brake drivers | +0.269 | +0.568 | −0.299 | 28.7% | −0.114 | 0.8% |
| top-30 supporters | −1.045 | +0.140 | −1.185 | 0.2% | −0.969 | 14.4% |
| random 30 | +0.026 | +0.120 | −0.093 | 6.4% | +0.013 | 0.0% |

(Ranking on selection vs eval: 9/10 and 29/30 of the top brake drivers are the same. Flip = sign of
T−Q gap changes; in A that means T now beats the model's pick, not necessarily that T is top-1.)

**Findings.**
1. **The strong "counterweight" hypothesis is not supported.** The neurons that drive the brake are
   mostly not the neurons that support T. FFN13 at t1 carries two largely separate signals that
   happen to share a square; a couple of neurons (n259, n888) are exact self-cancelling mixtures.
2. **A small, localized brake input.** Mean-replacing 10 FFN13 neurons on one square (t1) removes ~30%
   of the brake's effect and makes T beat the model's pick in 26.5% of held-out forgotten puzzles,
   while flipping 0.1% of solved puzzles. 30 neurons: 28.7% vs 0.8%. Random 30: 6.4% vs 0%.
3. Brake-driver neurons also carry some direct support for T (top-30: −0.30), so they are not pure.

**Caveats.** Mean over CCRL positions as baseline; one square only (t1); "flip" is T-vs-Q only.
Upstream of FFN13 (what makes these neurons fire at t1) is untested.

## Experiment 11 — what makes the FFN13 brake drivers fire at t1 (2026-12-02)

**Setup.** `run_exp11.py`, GPU, 5.5 min. Readout R = Σ_j w_j a_j(t1) over the 10 FFN13 brake-driver
neurons from Exp 10 (259 319 696 888 953 1017 760 881 604 780), w_j = mean (∂gap_off − ∂gap)/∂a_j
(all positive, 0.48–1.91). Clean R: A +0.337, C +0.366. Upstream components: all heads in encoders
0–13 and FFN0–12, mean-replacement attribution (D_means per-square means), split by token; top 12 +
4 random validated by real mean-replacement (all squares, and t1 only for the top 6). Outputs
`results/exp11_attr.csv`, `exp11_validation.csv`, `exp11_attention.csv`.

**Attribution vs real dR (A, 16 components): r = 0.823.** FFN11 is badly underpredicted (−0.03 vs
−0.15). Per-layer sums: almost everything is in FFN12 (−0.23) and encoder13 heads (−0.19); encoders
0–9 contribute < 0.02 each.

Real mean-replacement, A eval (dR of +0.337; d brake of +1.201):

| component | dR | dR @t1 only | d brake | dgap | where t1 attends (argmax) |
|---|---|---|---|---|---|
| FFN12 | −0.185 | −0.163 | −0.028 | −0.152 | — |
| FFN11 | −0.146 | −0.106 | −0.085 | −0.524 | — |
| L13H12 | −0.049 | −0.049 | +0.012 | −0.199 | t3 34%, opp. king 17% |
| L13H4 | −0.025 | −0.025 | −0.017 | −0.015 | opp. king 36% |
| L13H2 | −0.014 | — | −0.012 | −0.038 | T's from-square 97% |
| L13H3 | −0.010 | −0.010 | +0.059 | −0.377 | t3 58% |
| L13H19 | +0.019 | +0.019 | −0.019 | +0.026 | mixed |
| top 12 together | −0.300 | — | −0.327 | −1.009 | |
| random controls (4) | ≤0.009 | | ≤0.007 | | |

C eval, top 12 together: dR −0.327, d brake +0.03, dgap −3.12, 64% of solved puzzles flip.

**Findings.**
1. **The drivers are fed mostly at t1 itself, by FFN12 and a few encoder13 heads.** FFN12's t1 token
   carries ~90% of its effect on R. The heads bring in specific squares: L13H12 (t3 and the opponent
   king), L13H4 (opponent king), L13H2 (the moving piece's from-square), L13H3 (t3).
2. **No upstream component is a dedicated brake input.** Every component that feeds the drivers also
   supports T directly, so removing it lowers the gap even when the brake weakens (top 12: brake −0.33
   but gap −1.01; in C the gap collapses by −3.1). L13H3 (look-ahead) raises the brake's effect when
   removed and still lowers the gap. The split into "support T" vs "drive the brake" first appears at
   the FFN13 neurons themselves (Exp 10).
3. **R is again a local readout.** FFN12 removes 55% of R but only 0.03 of the brake's effect; only the
   joint top-12 replacement moves the brake as R predicts (−0.33, ≈ the Exp 10 top-10 driver
   contribution of 0.37).

**Caveats.** Attention "argmax" categories cover a minority of mass for some heads ("other" 25–75%).
D_means baseline; one random seed for controls.

## Experiment 12 — what the FFN13 brake drivers detect (2026-12-02)

Script `run_exp12.py`, log `results/logs/exp12.log`, 1.1 min on GPU.

**Setup.**
- Neurons: the 10 Exp 10 drivers (259 319 696 888 953 1017 760 881 604 780), plus 10 pure T-supporters for contrast (905 884 333 735 511 255 460 425 689 808). Activations are recorded post squared-ReLU.
- Data: all 64 squares of A eval (n=1,680), C eval (n=1,457) and 6,000 CCRL positions.
- Square labels, from the side-to-move's view:
  - occupant
  - attacker counts for each side, and the cheapest attacker on each side (king = 20)
  - legal moves landing there, and whether any of them capture or give check
  - cheapest piece that can move there
  - distance to each king, relative rank
  - "contested target": we can move there and they attack it
- Outputs:
  - `exp12_roles.csv`, `exp12_fits.csv`, `exp12_trees.txt`, `exp12_top_profiles.csv`
  - `exp12_examples.csv`, `exp12_t1.csv`, `exp12_t1_corr.csv`, `exp12_driver_corr.csv`
- Missing: the dense1 weight-cosine step silently found no matching parameter, so no input-weight comparison was produced.

**Where they fire.** All are very sparse. Mean activation on non-role squares is about 0.001–0.002.
- At t1, they are 10–40× above other squares.
- 888 has t1 as its single top square in 80–90% of puzzles (mean rank of t1: 0.20 in A, 0.11 in C).
- They are near zero on T's from-square and on the opponent king's square. They are mildly active on t3.

**What their top squares look like** (top 500 squares per neuron across all data, compared with all squares):

| Feature | All squares | Drivers' top-500 squares |
|---|---|---|
| contested target | 16% | 71–97% |
| a capture lands there | 3% | 48–88% |
| a check lands there | 2% | 37–96% |
| our own piece on it | — | never |
| cheapest piece that can move there | 1.9 | 4–7.7 (mostly rooks and queens) |
| cheapest opponent defender | 2.8 | 6–17 (often only the king) |
| distance to enemy king | 4.0 | 1.0–2.9 |

**Individual flavours** (top-500 profile, depth-3/6 trees, and Spearman correlation at t1):
- **881:** a queen moves to the square (T_val ρ=0.83).
- **780:** a heavy piece captures a rook or knight (T_val ρ=0.62; leaf with opponent rook and only heavy attackers = 0.04, the largest leaf).
- **953:** square next to the enemy king, contested (top-500 dist_ek = 1.00; ρ=−0.56).
- **888:** a checking square, often capturing a pawn (check 96% of top 500).
- **604, 1017, 259:** captures onto squares the opponent attacks.
- **319:** captures of a knight or bishop.
- **696:** unclear (R² 0.07).

Behavioural fits are only partial. Held-out R² is 0.04–0.41 (depth-6 tree) and 0.04–0.36 (linear), so these labels describe part of each neuron, not all of it. Pairwise activation correlations between drivers are mostly < 0.3. They are a family of related detectors, not one feature.

**At t1, versus properties of T** (A and C pooled, Spearman with the summed driver activation):
- Positive: T_val +0.46, captured value +0.43, capture +0.35, landing square attacked by them +0.27, face-value material loss +0.20, check +0.15.
- Negative: landing square defended by us −0.33.
- Supporters show the same signs, but weaker.

**A vs C at t1:**

| Group | Drivers (summed activation) | Supporters (summed activation) |
|---|---|---|
| A | 0.32 | 0.18 |
| C | 0.33 | 0.31 |

The drivers do not separate forgotten from solved puzzles. The supporters are about 40% weaker in A.

**Findings.**
1. The brake drivers detect, at the move's target square: "a valuable piece (R/Q) lands, capturing or checking, on a square the opponent controls (often only via the king) and that we do not defend". In other words, the move puts material en prise at face value, which is what a sacrifice looks like. This matches their Exp 11 inputs: target-square content (FFN12), the moving piece (L13H2 → Tfrom), the opponent king (L13H4/H12) and the follow-up square (L13H3/H12 → t3).
2. They fire as much in solved puzzles as in forgotten ones. "Is this a sacrifice?" is computed in both. What differs at t1 is that the T-supporting neurons are weaker in A. A forgotten puzzle would then be one where the brake input is normal but the counter-evidence for T is weaker.
   - Caveats: this is activation, not effect. The drivers are only ~30% of the brake's effect. The brake's effect is larger in A (1.20 vs 0.54), so A/C differences may also arise downstream (FFN14 context, other FFN13 neurons).
3. The drivers are not one neuron's worth of meaning. Different drivers specialise in piece type, captured piece, king proximity and checks. Their sum behaves like an "en-prise heavy-piece move" score.

**Caveats.**
- The features are hand-picked and there is no SEE, so "face loss" is crude. Attacks are counted on the pre-move board, except for T_land_*.
- R² is modest.
- Top-activation profiles pool CCRL and puzzles, and CCRL dominates by count.

## Experiment 13 — missing support or stronger brake? (2026-12-02)

Script `run_exp13.py`, log `results/logs/exp13.log`, 2.9 min on GPU.

**Setup.** Activations at t1 are swapped between groups. The swap values are the other group's mean at t1 on its *selection* half; effects are measured on the eval halves (Exp 7 filter), A n=1,680, C n=1,457.
- Neuron sets come from the Exp 10 out-of-sample ranking:
  - 30 brake drivers
  - 20 "pure" supporters (OOS top-30 supporters minus the drivers)
  - the remaining 974 neurons
  - all 1024
  - 3 random sets of 30 drawn from the remainder
- Brake route = change in the brake's effect (FFN14 brake off on all squares). Direct = dgap minus the brake route.

**Part 1: FFN13 at t1 set to the other group's mean**

| Swap | Set | dgap | Brake route | Direct | Flips |
|---|---|---|---|---|---|
| A→C | drivers30 | +0.158 | −0.024 | +0.182 | 18.7% |
| A→C | supporters_pure20 | +0.109 | +0.105 | +0.004 | 14.6% |
| A→C | rest (974) | +0.630 | +0.083 | +0.548 | 46.7% |
| A→C | all 1024 | +1.191 | +0.258 | +0.933 | 77.4% |
| A→C | random30 ×3 | +0.01 to +0.08 | ≈0 | — | 2–10% |
| C→A | drivers30 | −0.220 | −0.014 | −0.206 | 1.0% |
| C→A | supporters_pure20 | −0.163 | −0.144 | −0.019 | 2.5% |
| C→A | rest | −0.673 | −0.113 | −0.560 | 2.7% |
| C→A | all 1024 | −1.062 | −0.290 | −0.772 | 8.4% |

Few C puzzles flip because C gaps are large (mean +2.57 against A's −0.74). Linear attribution of the all-1024 swap agrees in sign and split:
- A: total +0.88, brake route +0.09
- C: total −0.45, brake route −0.29

**Part 2: the FFN14 brake at t1**

| | A | C |
|---|---|---|
| Brake activation at t1 (sum of 30) | 1517 | 931 |
| Attribution −g·a at t1 | +1.04 | +0.43 |
| Real effect: brake off at t1 | +1.09 | +0.33 |
| Real effect: brake off on all squares | +1.20 | +0.54 |
| Brake at t1 := other group's mean | +0.745 (55% flip) | −0.512 (1.9% flip) |
| Brake at t1 := own group's mean (control) | +0.118 | +0.040 |

−g·a from per-neuron mean activation and mean gradient:

| Activation from | Gradient from | −g·a |
|---|---|---|
| A | A | +0.93 |
| A | C | +0.83 |
| C | A | +0.34 |
| C | C | +0.35 |

So the brake's larger effect in A comes from **more brake activation** (1.6×), not a more sensitive readout.

**Findings.**
1. **Both, roughly in equal measure.** A forgotten puzzle has a stronger brake at t1 *and* weaker direct support for T at t1.
   - Giving A puzzles C's brake level alone (relative to the own-mean control) moves the gap by about +0.63 and flips 55%.
   - Giving them C's FFN13 content at t1 moves it by +1.19 (77% flips), of which +0.93 is direct and +0.26 goes through the brake.
2. **Corrects my reading of Exp 12.** The low "supporter" activation in A is not the main story. The 20 top supporters carry only +0.11, and that acts through the brake, not directly. The direct support deficit is spread across the bulk of FFN13 neurons: the 974 "rest" neurons give +0.55 direct, while random 30-neuron sets give ≈0.
3. The 30 drivers barely change the brake when swapped (−0.02), as expected from Exp 12 (equal activation in A and C). Their +0.16 is direct.
4. **The extra brake activation in A mostly does not come from FFN13 at t1.** The full swap accounts for +0.26 of the ~0.66 brake-effect difference. The rest must enter elsewhere: encoder14 attention, other squares, or the residual stream from earlier layers.

**Caveats.**
- A and C are defined by outcome, so T-supporting signals are expected to be lower in A by selection. The swaps show what moves the decision *given* the position, not why the positions differ.
- Mean swaps are themselves off-distribution. The own-mean control shows +0.12 (A) and +0.04 (C) from that alone.
- The direct and brake routes overlap and are not additive under large swaps.

## Experiment 14 — sanity gate and baseline robustness (2026-12-07)

**Why.** Exp 9 showed that the ablation baseline can reverse a conclusion (zero vs D_means mean for
FFN11/12). Exps 9–13 still used one baseline, per-square means over **CCRL game positions** (`D_means`),
off-distribution for puzzles, and one resample seed. Before building on those numbers, re-test them
with a puzzle pool and five resample seeds.

**Setup.** `run_exp14_sanity.py`, `run_exp14.py`, `run_exp14c_corr.py`; GPU (RTX 5060), then all
replacement values came from a puzzle pool containing **no eval puzzle**: all of B plus the selection
halves of A and C, equal group weight (1,459 positions per group, 4,377 total), seed 0. The no-B
variant (2,918 positions, 1,459 per group) was saved for Exp 16. Baselines: `D_means_mean`, `PZ_mean`,
and `PZ_resample` (same square from a random pool position; seeds 0–4). All numbers are eval halves
(A n = 1,680, C n = 1,457); 95% bootstrap CIs over puzzles (1,000 resamples).

14a reproduced every reference row to ≤ 0.0005 logits (activation sums to 0.0002): A gap −0.7432,
brake at t1 1517.224, brake effect all/t1 +1.2010/+1.0941, brake→C mean +0.7454 (55.30% flips), FFN13
top-10 +0.2916 (26.49%); C gap +2.5660, 931.000, +0.5413/+0.3336, −0.5124 (1.92%), +0.0955 (0.07%).
Sanity passed; `results/exp14_sanity.csv`.

**Claim (i): FFN13 at t1 drives ~36–40% of the brake.** `FFN13@t1`, dgap / change in brake effect:

| group | baseline | dgap | d_brake | flips |
|---|---|---|---|---|
| A | D_means mean | −0.527 | −0.425 | 0.031 |
| A | PZ mean | −0.546 | −0.390 | 0.031 |
| A | PZ resample (5 seeds) | −0.821 [−0.840, −0.800] | −0.468 [−0.473, −0.465] | 0.050 [0.046, 0.055] |
| C | D_means mean | −1.429 | −0.099 | 0.161 |
| C | PZ mean | −1.431 | −0.083 | 0.165 |
| C | PZ resample | −1.667 [−1.688, −1.641] | −0.083 [−0.088, −0.079] | 0.259 [0.253, 0.266] |

The brake route is 32–39% of the 1.201 effect in A under every baseline (CI excludes 0). **Survives.**
The direct dgap shifts by 1.6× under resampling, but stays the same sign and inside a factor of 2.

**Claim (ii): FFN11/12 do not specifically feed the brake (|d brake| ≤ 0.17).** A only:

| FFN | D_means dgap / d_brake | PZ mean | PZ resample |
|---|---|---|---|
| 11 | −0.524 / −0.085 | −0.451 / −0.080 | −0.546 / −0.158 [−0.161, −0.154] |
| 12 | −0.152 / −0.028 | −0.111 / −0.035 | −0.087 / −0.113 [−0.120, −0.105] |

All magnitudes stay below 0.17. **Survives**, but FFN11's resample value (−0.158, CI excludes 0) is at
93% of the bound, so the claim is now "small, not zero" rather than "negligible".

**Claim (iii): top-10 drivers flip ~26% of A and ~0% of C.** `run_exp10.attribute` sets at t1:

| group | set | D_means dgap / brake / flips | PZ mean | PZ resample |
|---|---|---|---|---|
| A | top-10 drivers | +0.292 / +0.365 / 0.265 | +0.268 / +0.339 / 0.244 | +0.265 / +0.341 / 0.249 |
| A | top-30 drivers | +0.269 / +0.568 / 0.287 | +0.264 / +0.527 / 0.277 | +0.251 / +0.525 / 0.275 |
| A | top-30 supporters | −1.045 / +0.140 / 0.002 | −0.958 / +0.116 / 0.002 | −0.979 / +0.132 / 0.009 |
| C | top-10 drivers | +0.096 / +0.223 / 0.001 | +0.085 / +0.211 / 0.001 | +0.079 / +0.211 / 0.002 |
| C | top-30 drivers | −0.114 / +0.321 / 0.008 | −0.097 / +0.298 / 0.007 | −0.116 / +0.296 / 0.009 |
| C | top-30 supporters | −0.969 / −0.024 / 0.144 | −0.899 / −0.034 / 0.127 | −0.908 / −0.029 / 0.134 |

A top-10 flips 24.4–25.2% (CI excludes 0); C stays at 0.1–0.2%. **Survives.** The A/C asymmetry is
the robust part; the exact 26% is baseline-dependent by ~2 pp.

**Claim (iv): supporters and drivers are separate populations.** Under the PZ baseline,
corr(support, brake route) across all 1,024 FFN13 neurons is **+0.026** (Pearson; Spearman +0.145) in
A, versus +0.03 originally; in C it is +0.189. **Survives** for A. `results/exp14_corr.csv`.

**Findings.**
1. The Exp 9/10 headlines are not artifacts of the CCRL baseline. All four re-tested claims survive
   the puzzle-based mean and five resample seeds.
2. The largest baseline sensitivity is the **direct** FFN13 effect (dgap −0.53 → −0.82 A, and flips
   3% → 5%); the brake route is stable. The claim "FFN13@t1 drives 36–40% of the brake" is robust.
3. FFN11's brake pull is small but real under resampling (−0.16, CI excludes 0). It is not a
   *dedicated* brake input, but it is not zero either.
4. The driver/supporter separation is reproducible out of baseline, including the near-zero
   correlation in A.

**Caveats.** The pool is 1,459 puzzles per group, so its per-square means are noisier than
`D_means`; the resample baseline is the more off-distribution of the two PZ variants. All numbers are
A/C eval halves; B is not in this table. The pool contains B, so Exp 16 rebuilds a no-B baseline for
the B test.

## Experiment 15 — where does A's extra brake come from? (2026-12-07)

**Why.** The brake fires 1.6× harder at t1 in A (1517 vs 931), and its effect is +1.20 vs +0.54.
Swapping all of FFN13 at t1 explains only +0.26 of the 0.66 difference (Exp 13). Find where the
rest enters.

**Setup.** `run_exp15a.py`, `run_exp15b.py`, `run_exp15c.py`; GPU. Primary metric is the **true brake
effect** (gap with the 30 FFN14 brake neurons off on all squares − gap), never summed activation.
`closed` = fraction of the A−C brake-effect difference (1.201 − 0.541 = 0.660) closed by an
intervention; positive means the swap moves the group toward the other group. Effects are on eval
halves unless stated.

### 15a. First-order decomposition of the brake pre-activations at t1

The 24 encoder14 head contributions + bias reproduce `attention_output[14]` to 1.7e−5. Linearizing
`encoder14/ln1` at the pooled A/C clean `s` (exact JVP, double precision) and weighting by the Exp 8a
effect weights gives a decomposition of the effect-weighted readout M. Real M: A +0.912, C +0.332,
A−C +0.580. The first-order decomposition sums to A−C +0.680; the residual is −0.100 (17% of the real
difference). Top components:

| component | contribution A | contribution C | A − C |
|---|---|---|---|
| residual `alpha*x13` | +0.272 | −0.153 | **+0.425** |
| L14H1 | +0.082 | −0.042 | +0.123 |
| L14H3 | +0.079 | −0.038 | +0.117 |
| L14H10 | −0.030 | +0.026 | −0.056 |
| L14H0 | +0.024 | −0.016 | +0.040 |
| L14H12 | +0.016 | −0.010 | +0.025 |

By this local readout, the residual stream at t1 accounts for +0.425 of the real +0.580 difference
(73%; 63% of the first-order sum), and the two largest heads are L14H1 and L14H3 (+0.123 and +0.117,
~20% each of the real difference). Attention from t1: L14H1 goes to the opponent king (A 0.068,
C 0.244) and t1 itself (0.010 vs 0.048); L14H3 goes to t1 itself much more in C (0.092 vs 0.279).
L14H10 goes to the opponent king (0.185 A, 0.089 C). For these heads, smolgen carries about half of
the t1 attention-logit magnitude (share 0.49–0.51); we did not attempt to attribute the smolgen and
QK parts separately beyond that.

### 15b. Causal swaps with the other group's selection mean

`x13` is `encoder13/ln2` (the encoder14 input); `skip14` is `encoder14/mha/out/skip` (attention + the
residual term, i.e. the FFN14 input); `attn13`/`ffn13` are encoder13's attention/FFN outputs. Values
are the other group's selection-half mean **conditional on t1** (per-square means for multi-square
swaps). Negative d_brake with positive `closed` means the swap reduced A's brake toward C.

| condition | A→C dgap | A→C d_brake | A→C closed | C→A dgap | C→A d_brake | C→A closed |
|---|---|---|---|---|---|---|
| x13 @ t1 | +1.157 | −0.588 | **0.89** | −2.578 | +0.404 | **0.61** |
| x13 all but t1 | +2.839 | −0.252 | 0.38 | +0.685 | −0.124 | −0.19 |
| x13 all 64 | +0.515 | −0.998 | 1.51 | −2.931 | −0.346 | −0.52 |
| attn14 @ t1 | +0.135 | −0.183 | 0.28 | −0.690 | +0.395 | 0.60 |
| skip14 @ t1 | +0.737 | −0.826 | 1.25 | −2.134 | +0.760 | 1.15 |
| attn13 @ t1 | +0.010 | −0.071 | 0.11 | −0.866 | +0.110 | 0.17 |
| ffn13 @ t1 | +1.191 | −0.258 | 0.39 | −1.062 | +0.290 | 0.44 |
| x12 @ t1 | +0.463 | −0.317 | 0.48 | −2.841 | +0.614 | 0.93 |
| control x13 @ random square (3 seeds) | +0.072 to +0.096 | −0.001 to 0.000 | ≈0 | +0.049 to +0.077 | −0.003 to +0.001 | ≈0 |

The 24 head swaps at t1 are small except L14H1 (closed +0.21 A→C / +0.22 C→A) and L14H3 (+0.20 A→C);
no other head exceeds 0.12. The x13 rows are strongly non-additive: row 3 − row 1 − row 2 is
−3.48 dgap and −0.16 d_brake in A, −1.04 / −0.63 in C, so x13 at t1 and x13 elsewhere do not
partition the all-square effect.

### 15c. Matched-pair patching

1,077 A/C eval pairs with the same t1 square, capture/check flags and (643 exact) the same moving
piece type; 434 pairs relaxed the piece type; closest rating, greedy without replacement. Patching the
paired puzzle's **actual** activation at t1:

| condition | A→C dgap [95% CI] | A→C closed | C→A dgap [95% CI] | C→A closed |
|---|---|---|---|---|
| x13 @ t1 | +0.906 [+0.798, +1.025] | **0.83** | −2.658 [−2.758, −2.566] | **0.54** |
| x13 all but t1 | +3.892 [+3.790, +3.989] | 0.85 | +1.026 [+0.906, +1.135] | −0.37 |
| attn14 @ t1 | +0.277 [+0.232, +0.323] | 0.52 | −0.580 [−0.615, −0.547] | 0.47 |
| skip14 @ t1 | +0.469 [+0.357, +0.585] | 1.26 | −2.250 [−2.324, −2.173] | 0.88 |
| attn13 @ t1 | +0.175 [+0.111, +0.240] | 0.20 | −0.807 [−0.858, −0.760] | 0.17 |
| ffn13 @ t1 | +0.896 [+0.837, +0.960] | 0.56 | −1.156 [−1.211, −1.104] | 0.38 |

Paired clean brake effect: A +1.241, C +0.556.

**Findings.**
1. **Most of A's extra brake effect is already in the residual stream at t1.** Swapping x13 at t1
   closes 89% (mean swap) / 83% (matched pair) of the A−C brake-effect difference A→C, and 61% / 54%
   C→A. Within that residual, FFN13 at t1 carries 39% / 56% A→C (44% / 38% C→A) and encoder13
   attention only 11% / 20%. So the earlier Exp 13 accounting was right that FFN13 is not the whole
   story, but the missing part is mostly *other earlier residual content at the same square*, not
   encoder14 attention.
2. **Encoder14 attention is a secondary, roughly 30–60% route.** attn14 at t1 closes 28% (mean swap)
   / 52% (matched pairs) A→C and 60% / 47% C→A; the largest single heads are L14H1 (~21% both
   directions) and L14H3 (~20% A→C). The full FFN14 input (`skip14`) closes 115–126% A→C and 88–115%
   C→A, i.e. it contains essentially all of the difference.
3. **Other squares matter for A→C but not symmetrically.** Replacing x13 on the other 63 squares with
   the other group's conditional mean closes 38% A→C but −19% C→A; with actual paired activations it
   closes 85% A→C and −37% C→A. This is a whole-board context patch, not a clean carrier, and it does
   not replicate in the C→A direction. Do not read it as "the brake lives elsewhere".
4. **15a, 15b and 15c broadly agree.** The first-order decomposition puts 63% in the t1 residual and
   ~24% in L14H1+L14H3; the mean swap puts 89% in x13@t1 and 28% in attn14; matched pairs put
   83% in x13@t1 and 52% in attn14. Following the stated precedence (15c > 15b > 15a), the answer is:

   > **Of A's extra brake effect (0.660), roughly 55–85% is already present in the encoder13 residual
   > at t1 (x13@t1: 83% A→C / 54% C→A with matched pairs; 89% / 61% with mean swaps). Within that
   > residual, FFN13 at t1 accounts for about half (38–56%) and encoder13 attention for ~15–20%.
   > Encoder14 attention at t1 adds roughly half of the difference (47–52%), with L14H1 and L14H3 the
   > largest single heads (~20% each); the rest of the board is not a stable carrier.**

**Caveats.** Group-mean swaps insert off-distribution averaged vectors; the own-mean control (Exp 13)
cost +0.12 A / +0.04 C by itself, and the x13 rows are strongly non-additive. `closed` can exceed 1
under nonlinear interventions and should be read as "at least this much", not a strict share. 15a is
local: it linearizes ln1 at the pooled clean s, and its first-order sum (0.680) is 17% above the real
M difference (0.580), with the residual −0.100; the head attention table is descriptive and
smolgen/QK were not separated. 15c has 1,077 of 1,680 A puzzles
matched, 60% exactly; the rest relaxed the piece type. The all-but-t1 rows are a board-context patch,
not a localized causal test.

## Experiment 16 — held-out replication on B and normal-play cost (2026-12-07)

**Why.** Everything since Exp 7 used A/C eval halves. B (puzzles forgotten earlier than L13) was never
used for selection, and no FFN13 intervention had been checked on normal play (D).

**Setup.** `run_exp16a.py`, `run_exp16b.py`; GPU for the model, Stockfish 17.1 (depth 16, 7 workers ×
2 threads) on CPU. B = 4,492 puzzles after the Exp 7 filter. For 16a the PZ baseline was rebuilt
without B (`exp14_pz_means_noB.pt`) so it contains no test puzzle.

### 16a. Group B

| quantity | B | A (reference) | C (reference) |
|---|---|---|---|
| mean gap | −1.600 | −0.743 | +2.566 |
| brake activation at t1 | 1485.3 | 1517.2 | 931.0 |
| brake effect off at t1 | +1.232 | +1.094 | +0.334 |
| brake effect off all squares | +1.246 | +1.201 | +0.541 |
| FFN13 top-10 @ t1, dgap / brake route / flips | +0.303 / +0.300 / 10.0% | +0.292 / +0.365 / 26.5% | +0.096 / +0.223 / 0.1% |
| FFN13 top-30 @ t1, dgap / brake route / flips | +0.070 / +0.530 / 8.9% | +0.269 / +0.568 / 28.7% | −0.114 / +0.321 / 0.8% |
| brake at t1 := C selection mean, dgap / flips | +0.892 / 31.2% | +0.745 / 55.3% | — |
| L12H12 + L13H3 look-ahead cut, gap change | −1.229 | −1.038 | −1.05 |

The PZ-no-B baseline gives top-10 +0.272 / +0.271 / 9.1% and top-30 +0.083 / +0.485 / 8.8%; the
look-ahead cut reduces B's brake activation by 7.7%.

**Finding.** B's brake is *not* weaker: activation (1485) and effect (+1.246) are at A's level, and
swapping it to C's level moves the gap by +0.89 (more than A's +0.75). But releasing the brake flips
far fewer B puzzles (31% vs 55%; top-10 drivers 10% vs 26%), and the look-ahead cut costs more
(−1.23 vs −1.04). B puzzles are therefore **lost earlier**: the final-layer brake is present and
strong, but there is less T-support / look-ahead at t1 to release. This is consistent with B's more
negative clean gap (−1.60).

### 16b. Normal-play cost of square-agnostic FFN13 interventions

Deployable version: mean-replace the selected FFN13 neurons on **all 64 squares** with the PZ-no-B
per-square mean. D = 6,000 CCRL positions; Stockfish depth 16. `cp per position` sums the cp delta
over all 6,000 positions (unchanged positions contribute 0).

| condition | D changed | D delta when changed | D worse ≥100cp | D cp/pos | A flips / solve | C flips / solve | B flips / solve |
|---|---|---|---|---|---|---|---|
| top-10 drivers | 1.8% | −6.4 | 7.5% | **−0.11** | 28.2% / 26.7% | 0.0% / 100% | 12.1% / 9.7% |
| top-30 drivers | 3.1% | +3.0 | 6.5% | **+0.09** | 31.0% / 29.1% | 0.5% / 99.5% | 12.2% / 8.6% |
| random 30, three seeds | 2.8–4.5% | −11.0 / +2.8 / +9.6 | 2.2–10.0% | −0.31 / +0.09 / +0.43 | 3.1–5.2% | 0.1% | 3.1–3.9% |

For comparison, Exp 3's FFN14 top-10 brake-off changed 1.9% of D moves, cost −1.10 cp/position, and
28.4% of changed moves were worse by ≥100 cp. **The FFN13 intervention changes a similar fraction of
normal-play moves but the changed moves are much less bad** (−6.4 vs −56.7 cp on average; cp/position
−0.11 vs −1.10). Its puzzle effect is also weaker and limited to A (28% flips vs the FFN14 brake's
53% at k=10), with almost no effect on B (12%).

**Caveats.** B evaluations for 16a use PZ-no-B means and all-squares interventions use PZ-no-B means
for every group (safe, but different from the exact Exp 9/10 baselines). `cp/position` is dominated by
the small number of changed positions and is noisy; the random-30 controls span −0.31 to +0.43
cp/position. 16b uses the same 6,000 CCRL positions as Exp 3, so the rows are directly comparable.

## Experiment 17 — is an upstream lever a better trade-off? (2026-12-07)

**Setup.** `run_exp17.py`; GPU. Full-PV solve rate on the 10k general puzzle set (Exp 4 evaluator) and
Stockfish cost on the 6,000 CCRL positions (Exp 16b scores for FFN13; Exp 3/4 rows copied). FFN13
conditions mean-replace the selected neurons on all 64 squares with the PZ-no-B mean. The gate is the
Exp 4 one-ply value check at margin 0. Clean 88.55% and FFN14 top-10 brake-off 90.37% reproduced.

| condition | gate | solve rate | gained / lost | cp / CCRL position | source |
|---|---|---|---|---|---|
| clean | — | 88.55% | — / — | 0 | Exp 17 |
| FFN13 top-10 drivers | ungated | 88.95% | 78 / 38 | −0.11 | Exp 17 |
| FFN13 top-10 drivers | gated 0 | 89.25% | 74 / 4 | +0.15 | Exp 17 |
| FFN13 top-30 drivers | ungated | 88.69% | 86 / 72 | +0.09 | Exp 17 |
| FFN13 top-30 drivers | gated 0 | 89.36% | 84 / 3 | +0.35 | Exp 17 |
| FFN13 random-30 (seed 0) | gated 0 | 88.90% | 36 / 1 | +0.20 | Exp 17 |
| FFN14 top-10 brake off | ungated | 90.37% | 201 / 19 | −1.10 | Exp 3/4 |
| FFN14 top-10 brake off | gated 0 | 90.49% | 195 / 1 | −0.04 | Exp 3/4 |
| FFN14 top-30 brake off | gated 0 | 91.73% | 323 / 5 | −0.26 | Exp 3/4 |
| FFN14 top-100 brake off | gated 0 | 93.20% | 479 / 14 | −1.18 | Exp 3/4 |
| paper steering | gated 0 | 93.21% | 477 / 11 | −0.90 | Exp 3/4 |
| value-best of clean top 3 | gated 0 | **95.22%** | 783 / 116 | **+0.77** | Exp 4 |

**Decision.** **No.** No FFN13 condition is Pareto-better than the FFN14 brake. FFN13 top-30 gated
reaches 89.36% at +0.35 cp/position; FFN14 top-10 gated reaches 90.49% at −0.04 cp/position — 1.1 pp
more solve rate for 0.39 cp/position more cost. FFN13 top-10 gated is cheaper (+0.15 vs −0.04) but
1.2 pp lower; the ungated FFN13 rows are strictly below the brake's ungated 90.37%. Nothing gated
beats value-best-of-top-3 (95.22%, +0.77 cp); the one-ply value check remains the best lever. A clear
negative result.

**Caveats.** The FFN13 rows replace only the selected neurons, leaving the rest of the FFN13 output
intact, whereas the FFN14 rows zero neurons (their natural rest state). The value gate and solve-rate
evaluator are the Exp 4 ones, so the comparison is internally consistent but not a test of other
gating rules. `cp/position` is noisy (see 16b).

## Experiment 18 — does "brake minus support at t1" predict forgetting? (2026-12-07)

**Why.** Exp 13 says a forgotten puzzle has both a stronger brake and weaker direct support at t1. If
that is the story, mechanistic quantities measured at L13-time should predict A vs C out of sample and
better than board features.

**Setup.** `run_exp18.py`; GPU. Logistic regression (standardized) fitted on the A and C selection
halves, tested on A/C eval and on B vs C eval. Features:
- mechanistic (headline, `mech_clean`): brake activation at t1, raw sum of the 10 FFN13 driver
  activations, raw sum of 10 pure supporters, look-ahead attention t1→t3 in L12H12 and L13H3.
- circular-ish additions (`mech_plus_circular`): the Exp 8a readout M, the Exp 11 driver readout R,
  the brake effect at t1 (zero at t1, Δgap), and the L13 lens gap (zero encoder14 attention and FFN).
- board: rating, PV length, T's piece/capture/check/landing features, and Exp 12's 13 square features
  at t1.
- `both` = mech_clean + board; `both_plus_circular` adds the circular set.

**Test AUC [95% bootstrap CI]**

| model | A eval vs C eval (n = 3,137) | B vs C eval (n = 5,949) |
|---|---|---|
| mech_clean | **0.901 [0.891, 0.911]** | **0.921 [0.914, 0.929]** |
| board | 0.718 [0.701, 0.736] | 0.735 [0.720, 0.752] |
| both | 0.916 [0.906, 0.924] | 0.931 [0.924, 0.939] |
| mech_plus_circular | 0.941 [0.933, 0.948] | 0.969 [0.965, 0.973] |
| both_plus_circular | 0.951 [0.944, 0.958] | 0.976 [0.973, 0.980] |

Standardized coefficients of the headline model: supporter sum **−2.00**, brake activation at t1
**+1.77**, driver sum **+0.70**, L12H12 look-ahead **−0.22**, L13H3 look-ahead −0.03. (Higher
supporter sum and look-ahead → C; higher brake activation and driver sum → A.)

**Findings.**
1. Mechanistic quantities at L13-time predict forgetting well out of sample: AUC 0.90 on A/C eval,
   and 0.92 on B (never used for selection) against C eval.
2. They beat board/puzzle features by a wide margin (0.90 vs 0.72; 0.92 vs 0.74). Adding board
   features to the mechanistic model raises AUC only ~0.01.
3. The two strongest directions are the ones Exp 13 named: **more brake activation at t1** and
   **less support at t1**. The look-ahead features add little once those are present.
4. Adding the final-logit-derived features raises AUC to 0.94/0.97. That is expected and partly
   circular; the headline is the `mech_clean` model.

**Caveats.** A vs C is defined by the final outcome, so the regime is selected; this is prediction of
membership, not a causal claim. `brake_effect_t1`, M, R and the lens gap all use final logits and are
"circular-ish"; they are reported separately. The clean model still uses brake *activation* (an FFN14
quantity) but no final-logit-derived feature. B is labeled "forgotten", but its puzzles differ from A
systematically (lost earlier), so the B AUC mixes a replication with a distribution shift.

## Experiment 19 — how do L14H1 and L14H3 change the brake? (2026-12-07)

**Why.** Exp 15 found two encoder14 heads that each account for ~20% of A's extra brake, with
different t1 attention in A and C: L14H1 attends to the opponent king in C (argmax 84%) but diffusely
in A (34%); L14H3 attends to t1 itself in C (88%) but only 22% in A. Is the difference where they look
or what they read, and is it smolgen or QK?

**Setup.** `run_exp19.py`, `run_exp19_common.py`; GPU. Exp 15c's exact 1,077 matched pairs, both
directions. All closures use the first-order full-set difference (1.201 − 0.541 = 0.660); CIs are
bootstrap over pairs (1,000). 19d uses full A/C eval (n = 1,680 / 1,457), no pairs. Sanity
(`run_exp19_sanity.py`) reproduced all five reference numbers — A/C brake effect +1.201/+0.541, the
three 15c closures 0.831 / 0.517 / 0.564, and clean solve 88.55% — to ≤0.0004.

### 19a. Head output patching at t1

| direction | head | dgap | d_brake | closed | flips |
|---|---|---|---|---|---|
| A→C | L14H1 | +0.219 | −0.155 | 0.235 | 0.218 |
| A→C | L14H3 | −0.098 | −0.136 | 0.206 | 0.045 |
| A→C | H1+H3 | +0.054 | −0.267 | 0.404 | 0.162 |
| A→C | 3 random head pairs | +0.033 / +0.102 / −0.031 | +0.006 / −0.033 / +0.006 | −0.01 / 0.05 / −0.01 | 0.08–0.17 |
| C→A | L14H1 | −0.180 | +0.146 | 0.221 | 0.006 |
| C→A | L14H3 | +0.103 | −0.002 | −0.003 | 0.000 |
| C→A | H1+H3 | −0.065 | +0.141 | 0.214 | 0.006 |

A→C interaction (both − H1 − H3) is −0.037 closed (slightly sub-additive). C→A H3 alone has no brake
effect at all; H1 carries that direction.

### 19b. Pattern vs values

| direction | head | pattern-only closed | values-only closed | full head closed |
|---|---|---|---|---|
| A→C | L14H1 | 0.031 | −0.082 | 0.235 |
| A→C | L14H3 | 0.039 | −0.048 | 0.206 |
| A→C | H1+H3 | 0.041 | −0.129 | 0.404 |
| C→A | L14H1 | 0.303 | 0.171 | 0.221 |
| C→A | L14H3 | −0.014 | −0.048 | −0.003 |
| C→A | H1+H3 | 0.314 | 0.102 | 0.214 |

For A→C the full effect is a large positive interaction: swapping only the attention row or only the
value vectors does little (values-only even has the wrong sign). The pattern and values must change
together. For C→A/L14H1 the pattern alone reproduces (and slightly exceeds) the full effect; for
L14H3 C→A there is nothing to explain.

### 19c. Smolgen vs QK

The clean check is exact: `encoder14/mha/QK/scale` + `encoder14/smolgen/out/reshape` equals the softmax
input and `softmax(input)` equals the recorded probabilities to 0.0. Replacing only the smolgen bias row
at t1 has a negligible effect (|closed| ≤ 0.001, dgap ≤ 0.002 in every condition). Replacing only the
scaled-QK row reproduces most of the head effect: A→C L14H1 0.029, L14H3 0.042, H1+H3 0.043; C→A
L14H1 0.303, L14H3 −0.015, H1+H3 0.314. **QK drives the A/C difference; the smolgen bias does not.**
The earlier "smolgen is about half of the logits" was a magnitude statement; its *variation* between
puzzles is small.

### 19d. Edge knockouts and boosts (full eval)

| group | condition | dgap | d_brake | closed | edge weight after |
|---|---|---|---|---|---|
| C | zero H1 t1→opp king | −0.092 | +0.061 | +0.092 | 0.000 |
| C | zero H3 t1→t1 | +0.074 | −0.023 | −0.035 | 0.000 |
| C | zero both | −0.008 | +0.038 | +0.058 | 0.000 |
| A | boost H1 opp king b=1 / 2 / 4 | +0.071 / +0.194 / +0.508 | −0.040 / −0.113 / −0.307 | 0.060 / 0.171 / 0.465 | 0.153 / 0.298 / 0.690 |
| A | boost H3 self b=1 / 2 / 4 | −0.069 / −0.148 / −0.235 | −0.036 / −0.122 / −0.389 | 0.054 / 0.184 / 0.590 | 0.207 / 0.397 / 0.804 |
| A | boost both b=4 | −0.143 | −0.532 | 0.807 | 0.690 |
| A/C | random-key controls (b=2) | −0.012 to +0.010 | −0.001 to +0.006 | ≈0 | 0.06–0.10 |

C knockouts barely move the brake (max +9%), and removing H3's self edge slightly *lowers* it. A
boosts do move the brake, but the gap effects disagree: H1 b=4 improves the gap (+0.51), H3 b=4
worsens it (−0.24). The edge weight after the b=4 boost is 0.69 / 0.80, so this is a large,
off-distribution edit, not a small nudge.

**Findings.**
1. L14H1 and L14H3 are real but partial levers at t1: 24% and 21% of the brake difference A→C, 22%
   and 0% C→A. Together they close 40% A→C, not the sum (45%).
2. The A→C effect requires changing **both** pattern and values: pattern-only 3–4%, values-only
   −5 to −13%, full 21–40%. For C→A/L14H1, pattern alone is enough (30%); H3 C→A does nothing.
3. The carrier is **QK, not smolgen**: smolgen-row replacement is ~0; QK-row replacement reproduces
   the effect (30% C→A H1, 4% A→C).
4. Editing one attention edge can move the brake (A boosts up to 47–59%, both 81%), but the gap
   consequence differs by head; the C knockouts do not reproduce A's brake. So the edge is a viable
   *lever* but not evidence that a single edge explains the A/C difference.

**Caveats.** `closed` is non-additive (the H1+H3 interaction is −4 to +1 pp). The pattern-only and
values-only interventions are themselves off-distribution. 19d boosts add logits, not probabilities;
the attention weight after the edit is reported so the size is interpretable. C knockouts could not
reduce the edge completely (softmax renormalizes over the other 63 keys).

## Experiment 20 — a head-level lever without knowing the answer (2026-12-07)

**Why.** Every intervention so far needs t1, the target square of the correct move. If Exp 19d's
boosts help, the same edit can be applied to every query square without knowing the answer.

**Setup.** `run_exp20.py`; GPU, Stockfish on CPU. All conditions are applied to **all 64 query
squares**. L14H1 boosts attention to the opponent king's square; L14H3 boosts self-attention; both use
the best b chosen on A **selection** (b=4 for all three, from d_brake −0.087 / −0.449 / −0.481).
Mean-swap replaces L14H1/L14H3 head outputs at every square by their C-selection per-square mean.
Controls: two random encoder14 heads (3 seeds, b=2) and random-key boosts for H1/H3 (3 seeds, b=2).
D = 6,000 CCRL positions; solve rate is the 10k full-PV evaluator.

### Eval halves (n = 1,680 A / 4,492 B / 1,457 C)

| group | condition | dgap | d_brake | flips | T top-1 (clean) |
|---|---|---|---|---|---|
| A | L14H1 opp-king b=4 | +0.178 | −0.088 | 0.229 | 0.194 (0.000) |
| A | L14H3 self b=4 | −0.087 | −0.441 | 0.049 | 0.045 (0.000) |
| A | both b=4 | −0.050 | −0.470 | 0.093 | 0.079 (0.000) |
| A | H1+H3 mean-swap | +0.257 | −0.219 | 0.255 | 0.254 (0.000) |
| B | L14H1 opp-king b=4 | +0.126 | −0.081 | 0.098 | 0.082 (0.000) |
| B | L14H3 self b=4 | −0.098 | −0.268 | 0.013 | 0.012 (0.000) |
| B | both b=4 | −0.088 | −0.287 | 0.033 | 0.028 (0.000) |
| B | H1+H3 mean-swap | +0.148 | −0.297 | 0.082 | 0.078 (0.000) |
| C | L14H1 opp-king b=4 | +0.302 | −0.137 | 0.000 | 0.999 (1.000) |
| C | L14H3 self b=4 | −0.781 | −0.275 | 0.060 | 0.940 (1.000) |
| C | both b=4 | −0.646 | −0.354 | 0.060 | 0.940 (1.000) |
| C | H1+H3 mean-swap | −0.181 | +0.050 | 0.005 | 0.995 (1.000) |
| A/B/C | random-head and random-key controls | −0.014 to +0.039 | −0.023 to +0.008 | 0.03–0.06 | 0.004–0.056 |

L14H1 is the only clean direction: it lowers the brake and improves the gap and T top-1 in A and B,
and does not hurt C. L14H3 moves the brake more but hurts the gap and T top-1 in both A and C; it is
not a useful lever despite reducing the brake.

### D (6,000 CCRL positions, Stockfish depth 16)

| condition | changed | delta when changed | worse ≥100cp | better ≥100cp | cp/position |
|---|---|---|---|---|---|
| L14H1 opp-king b=4 | 3.0% | +5.5 | 4.4% | 7.1% | **+0.168** |
| L14H3 self b=4 | 7.4% | +2.8 | 5.4% | 4.9% | +0.205 |
| both b=4 | 7.9% | +1.2 | 5.3% | 4.2% | +0.098 |
| H1+H3 mean-swap | 8.4% | +5.8 | 3.8% | 6.0% | +0.486 |
| random-head controls | 2.5–3.5% | −2.7 / +4.8 / +2.6 | 5.7–8.7% | 6.7–9.2% | −0.095 to +0.122 |

Unlike the FFN14 brake (−1.10 cp/position ungated), these head edits are quality-neutral to slightly
positive on normal play.

### Solve rate and frontier

| condition | gate | solve rate | gained / lost | cp/position |
|---|---|---|---|---|
| clean | — | 88.55% | — / — | 0 |
| L14H1 opp-king b=4 | ungated / gated 0 | 89.04% / **89.31%** | 80/31 / 77/1 | +0.17 / +0.28 |
| L14H3 self b=4 | ungated / gated 0 | 87.27% / 89.24% | 80/208 / 76/7 | +0.21 / +0.84 |
| both b=4 | ungated / gated 0 | 87.48% / 89.39% | 93/200 / 90/6 | +0.10 / +0.69 |
| H1+H3 mean-swap | ungated / gated 0 | 89.38% / **89.90%** | 150/67 / 141/6 | +0.49 / +0.71 |
| random head H20 b=2 | ungated / gated 0 | 88.58% / 88.75% | 22/19 / 21/1 | — |
| FFN14 top-10 brake off (Exp 17) | gated 0 | 90.49% | 195/1 | −0.04 |
| FFN13 top-30 drivers (Exp 17) | gated 0 | 89.36% | 84/3 | +0.35 |
| value-best-of-top-3 (Exp 17) | gated 0 | 95.22% | 783/116 | +0.77 |

**Decision.** **No.** No head edit is Pareto-better than FFN14 top-10 gated: the best head condition
(mean-swap) reaches 89.90% at +0.71 cp/position, and L14H1 b=4 reaches 89.31% at +0.28, against
90.49% at −0.04 for the FFN14 brake. The random-head control (88.75%) is clearly weaker, so the effect
is head-specific, but the lever is still far short of FFN14 and nowhere near value-best-of-top-3
(95.22%, +0.77). The useful news is that the head edit is **free on normal play** (cp/position ≥ 0),
whereas the FFN14 brake costs −1.10 ungated.

**Caveats.** The b=4 boost is large (edge attention 0.69–0.80 in Exp 19d) and was chosen on A
selection; a broad grid was not explored. Solve rate gains are small and the gated cp/position for
H3/both is based on few accepted changes (7/6 loses, small accepted sets), hence noisy. `T top-1` on
A/B is the final policy's argmax, not full-PV solve.

## Experiment 21 — what else is in x13 at t1, and do the routes overlap? (2026-12-07)

**Why.** Exp 15c: x13@t1 closes 54–83% of A's extra brake, FFN13@t1 38–56%. The rest was not
localized, and the x13@t1 / attn14@t1 routes were never measured for overlap.

**Setup.** `run_exp21.py`; GPU. Same 1,077 matched pairs and both directions. 21a patches actual
partner activations at t1; 21b patches x13/attn14 singly and together.

### 21a. Localizing x13@t1 (closed fraction of the 0.660 difference)

| condition @t1 | A→C closed | C→A closed |
|---|---|---|
| x12 (encoder12 output) | **0.549** | **0.548** |
| FFN12 output | 0.261 | 0.195 |
| encoder13 attention (whole) | 0.199 | 0.172 |
| FFN13 drivers 30 | 0.019 | 0.048 |
| FFN13 pure supporters 20 | 0.206 | 0.202 |
| FFN13 rest 974 | 0.243 | 0.137 |
| FFN13 all + encoder13 attention together | 0.626 | 0.415 |

The 24 individual encoder13 heads are all small: the largest are L13H12 (0.065 A→C, 0.083 C→A) and
L13H3 (−0.029 A→C, 0.076 C→A); no other head exceeds 0.043.

### 21b. x13 × attn14 overlap

| direction | x13@t1 | attn14@t1 | both | x13 all squares, attn14@t1 held clean |
|---|---|---|---|---|
| A→C closed | 0.831 | 0.517 | 0.990 | 1.208 |
| C→A closed | 0.539 | 0.473 | 0.706 | −0.068 |

Interaction (both − x13 − attn14): −0.358 closed A→C, −0.306 C→A. Decomposing at t1:

| direction | residual-only | attention-only | shared |
|---|---|---|---|
| A→C | 0.473 | 0.159 | 0.358 |
| C→A | 0.233 | 0.167 | 0.306 |

So for A→C the two routes
are largely shared: the sum of the individual closures is 1.35, the joint closure 0.99. The full-board
x13 patch with attn14@t1 held clean is asymmetric (1.21 A→C, −0.07 C→A); it is a whole-context patch,
not a clean route estimate.

**Findings.**
1. **The rest of x13 is earlier residual content, not one encoder13 head.** x12@t1 alone closes 55%
   in both directions; FFN12 20–26%, encoder13 attention 17–20%. Individual encoder13 heads are
   ≤8%. The FFN13 share is spread over supporters (20%) and the rest (14–24%), **not** the 30
   brake drivers (2–5%).
2. **This corrects the Exp 13 reading of the driver set.** The top-30 drivers' group-mean swap
   carried +0.53 of the brake route, but patching the actual paired driver activations at t1 does
   almost nothing (closed 2% A→C, 5% C→A). The drivers fire equally in A and C (Exp 12); the
   earlier number was an artifact of the off-distribution mean, not an A/C difference.
3. **x13 and attn14 overlap substantially.** At t1, x13 83% + attn14 52% but together 99%, so
   ~36% (A→C) is shared; the C→A shared part is ~31%. Roughly 47% / 24% is residual-only and
   16% / 17% attention-only.
4. The components do not add up exactly: FFN13 (56%) + encoder13 attention (20%) < x13 (83%), and
   drivers + supporters + rest (47%) < FFN13 (56%). State this as non-additivity, not additivity.

**Caveats.** `closed` values overlap by construction and are not additive. The all-but-t1 and
full-board patches are context replacements, not localized causal tests; their asymmetry is real and
is reported rather than smoothed over. All numbers are matched-pair means with per-pair CIs in the
CSV.

## Experiment 22 — a blind test of the brake: when it overrides, is it right? (2026-12-07)

**Why.** Exp 18's AUC 0.90 uses features at t1, the correct move's target square, so it needs the
answer. Here the label-free version: whenever the final layer demotes the L13-lens top move, measure
the brake at that move's target square and ask Stockfish who was right.

**Setup.** `run_exp22.py`; GPU + Stockfish. 6,000 CCRL positions (D, both halves) and a random 3,000
of the 10k general puzzle set (seed 0, first-move positions). m13 = L13-lens top legal move (zero
encoder14 attention + FFN), mF = final top legal move. A demotion is m13 ≠ mF. Features at m13's
target square: brake activation, brake effect at that square (zero the 30 brake neurons there,
Δ logit m13 − logit mF), FFN13 driver/supporter sums, lens margin. Stockfish depth 16 on demotions
only, cp from the mover's view.

**Demotions and outcomes.**

| set | n | demotion rate | n demotions | right (mF ≥30cp) | wrong (m13 ≥30cp) | equal |
|---|---|---|---|---|---|---|
| D (CCRL) | 6,000 | 42.4% | 2,546 | 46.2% | 8.4% | 45.5% |
| puzzles (10k sample) | 3,000 | 21.4% | 641 | 77.7% | 18.6% | 3.7% |

**By quintile of brake effect at m13's square** (q0 lowest, q4 highest):

| set | q | n | right | wrong | mean brake effect |
|---|---|---|---|---|---|
| D | 0 | 492 | 0.240 | 0.087 | −0.101 |
| D | 4 | 510 | 0.686 | 0.071 | +0.712 |
| puzzle | 0 | 146 | 0.945 | 0.034 | −0.185 |
| puzzle | 4 | 128 | 0.477 | 0.508 | +0.795 |

**Predicting "brake wrong".** Univariate AUC of the brake effect: D 0.494 [0.455, 0.532] (no signal);
puzzles 0.822 [0.786, 0.867]. A logistic model on all blind features, fit on half and tested on the
other half: D 0.595 [0.533, 0.646]; puzzles 0.858 [0.798, 0.906]. In puzzles, high brake effect and
check delivery separate wrong from right overrides; in D the sign reverses (right overrides have the
larger brake effect, 0.290 vs 0.158; wrong ones are lower-value moves). Forcing features: among
puzzle demotions, wrong m13 moves are checks more often (42.0% vs 18.3%) and have higher brake effect
(0.594 vs 0.088); capture and land-attacked are similar.

**Findings.**
1. **In normal play the brake's overrides are usually right**: 46% right vs 8% wrong on D (45.5%
   equal); the brake effect does not tell right from wrong there (AUC 0.49; the high-brake
   overrides are the *most* often right).
2. **In puzzles the brake is also usually right overall** (78% right vs 19% wrong among demotions),
   but the **wrong ones concentrate at high brake effect**: in the top quintile 51% are wrong vs 48%
   right, and brake effect predicts wrong at AUC 0.82 (multivariate 0.86). This is the first direct
   evidence that a strong brake at m13's square is a warning sign in puzzles, but not in normal play.
3. These features need **no answer**: m13 comes from the lens, and everything is measured at m13's
   target square. The result is a label-free diagnostic, not a correction (it does not tell us which
   move to play).

**Caveats.** "Right/wrong" is a Stockfish depth-16 judgement with a 30cp band; equal is a large
fraction on D (45.5%). D and the puzzle sample differ in position type and move distribution, so the
reversal of the brake-effect sign between sets should not be read as one mechanism. Demotions are
only 21–42% of positions, and the analysis conditions on a demotion. The 10k sample is 3,000 first-move
positions, not the full set.

## Experiment 23 — where does the x12-at-t1 difference come from? (2026-12-07)

**Why.** Exp 21: patching encoder12's output (x12) at t1 from the matched partner closes 55% of A's
extra brake in both directions. That is the largest single carrier left; FFN12 at t1 closes 20–26%,
and the rest was unexplained.

**Setup.** `run_exp23a.py`, `run_exp23b.py`; GPU. Exp 15c's 1,077 pairs split once by seed 0 into
538 selection / 539 eval (`results/exp23_pair_split.csv`); all 23a/23b patches are on the **eval**
pairs and both directions. Sanity (`run_exp23_sanity.py`) reproduced every reference number (A/C
brake effect +1.201/+0.541, x12 0.549/0.548, FFN12 0.261, L14H1 0.235, Exp 22 demotion/AUC
0.214/0.822, clean solve 88.55%) to ≤0.0004.

### 23a. Sublayer sweep at t1 (closed fraction of the 0.660 difference)

| condition @t1 | A→C closed | C→A closed |
|---|---|---|
| x9 (encoder9 output) | 0.378 | 0.272 |
| x10 | 0.336 | 0.446 |
| x11 | 0.285 | 0.494 |
| x12 | 0.533 | 0.511 |
| x13 | 0.815 | 0.521 |
| encoder12 attention (whole) | 0.071 | 0.410 |
| FFN12 | 0.256 | 0.184 |
| FFN11 | 0.034 | 0.198 |
| FFN10 | 0.056 | 0.157 |
| FFN12 + encoder12 attention | 0.208 | 0.380 |
| x12 all squares except t1 | 0.879 | −0.051 |
| x12 all 64 squares | 1.542 | 0.274 |

The L12 heads are mostly small; the only sizeable ones are C→A L12H17 (0.231) and L12H12 (0.205),
while their A→C values are −0.015 and 0.057. The FFN12+attn12 interaction is −0.119 (A→C) and −0.214
(C→A): the two together close less than the sum, i.e. the routes overlap.

### 23b. FFN12 neurons at t1

FFN12@t1 closes ≥15% in 23a, so the neuron test runs. Per-neuron attribution = paired SQR12
activation difference × gradient of the true brake effect on selection pairs; patches use the
partner's **actual** activations on eval pairs.

| set | A→C dgap / closed | C→A dgap / closed | flips (A→C) |
|---|---|---|---|
| top-10 | +0.127 / 0.13 | −0.034 / −0.04 | 0.124 |
| top-30 | +0.135 / 0.22 | −0.056 / −0.08 | 0.134 |
| top-100 | +0.061 / 0.32 | −0.311 / −0.07 | 0.143 |
| random 30 (3 seeds) | 0.00 / 0.18 / −0.02 | 0.01 / −0.14 / −0.02 | 0.02–0.05 |

The top-10 profiles at t1 (Spearman with Exp 12 square features) split into three flavours: neuron
648 tracks checks and king proximity (check_to 0.80, dist_ek −0.59); 311/998 track movable-piece and
landing-square value (min_mover_val 0.48–0.59, T_val 0.47–0.63); 963 tracks an opponent-attacked
square (min_att_them 0.62, dist_ek −0.53). They are a mixed "value lands on a contested square"
family, not one feature.

**Findings.**
1. **The x12 difference is present early and accumulates.** Patching x9 at t1 already closes 38%
   (A→C) / 27% (C→A), x10 34/45%, x11 29/49%, x12 53/51%, x13 82/52%. This is a *cumulative*
   profile: changing x9 also changes x12/x13 downstream, so it does not mean the difference is
   "written at x9".
2. **The mechanism differs by direction.** A→C is mostly FFN12 (26% vs attention 7%); C→A is mostly
   encoder12 attention (41% vs FFN12 18%). The combined patch is smaller than the sum in both
   directions (interaction −12 / −21 pp).
3. **Other squares carry a large A→C share but not C→A.** x12 on all-but-t1 closes 88% A→C but −5%
   C→A; all squares 154% / 27%. This is a context patch and is strongly non-additive; do not read it
   as a second localized route.
4. **The FFN12 neurons are a partial A→C carrier only.** Top-10/30/100 close 13/22/32% A→C and
   −4/−8/−7% C→A. The A→C curve keeps rising with k, so no small neuron set explains FFN12's 26%.
5. **Consistent with Exp 13, not a correction of it.** The FFN13 drivers feed the brake (Exp 10:
   +0.53 relative to an average position) but their A-versus-C difference is near zero (Exp 13:
   brake route −0.024; Exp 21a actual patches 2–5%). Both statements stand.

**Caveats.** Closed fractions overlap; 23a/23b are non-additive. The depth profile is cumulative, not
local writing. 23b's top sets were ranked on selection and tested on eval; C→A is negative for those
sets, as expected for a directionally ranked set. The random-30 control is noisy (one seed reaches
0.18 A→C).

## Experiment 24 — what *is* the A/C difference at t1? A direction test (2026-12-07)

**Why.** Patching whole vectors says where the difference is, not what it is. Test whether one
direction carries it, and how that direction relates to the paper's steering vector.

**Setup.** `run_exp24.py`; GPU. Directions d_L = mean over selection pairs of (x_C − x_A) at t1 for
L = 12, 13; rank-1/rank-3 patches on eval pairs; fixed steering α·d_L at t1 on A/B/C; cosines with
the paper vector and upstream writes; correlations with board features.

### Rank patches (closed fraction, eval pairs)

| patch | A→C | C→A |
|---|---|---|
| x12 rank-1 d12 | 0.35 | 0.32 |
| x12 rank-3 PC12 | 0.33 | 0.32 |
| x12 full | 0.53 | 0.51 |
| x13 rank-1 d13 | 0.50 | 0.39 |
| x13 rank-3 PC13 | 0.56 | 0.37 |
| x13 full | 0.81 | 0.52 |

The direction norms are 1.22 (d12) and 2.41 (d13). PC1 explains 10% of paired-difference variance for
x12 and 24% for x13, so the difference is **low-ish rank but not rank-1**.

### Fixed steering along d_L at t1 (no partner; still needs t1)

| group | condition | dgap | d_brake | T top-1 |
|---|---|---|---|---|
| A | d12 α=2 | +1.351 | −0.343 | **0.756** (clean 0.000) |
| A | d13 α=2 | +1.089 | −0.251 | **0.718** (clean 0.000) |
| B | d12 α=2 | +1.549 | −0.260 | **0.512** (clean 0.000) |
| B | d13 α=2 | +1.115 | −0.190 | **0.415** (clean 0.000) |
| C | d12 α=2 | +1.056 | −0.262 | 1.000 (clean 1.000) |
| C | d13 α=2 | +1.000 | −0.172 | 1.000 (clean 1.000) |
| A | random direction (3 seeds, α=2) | −0.311 to +0.068 | −0.095 to +0.049 | — |

α=0.5 and α=1 give monotone intermediate T top-1 (A d13: 24.5%, 45.5%, 71.8%; B d13: 9.1%, 20.3%,
41.5%). C never loses its top move.

### Cosines (768-d; null |cos| mean 0.029, q95 0.069)

| d | item | cosine |
|---|---|---|
| d13 | paper steering (threats_opponent_ph, L13) | −0.198 |
| d13 | FFN13 drivers, mean C−A | +0.207 |
| d13 | FFN13 supporters, mean C−A | **+0.434** |
| d13 | FFN13 supporters, mean C | +0.515 |
| d13 | L12H12 write, mean C−A | +0.093 |
| d13 | L13H3 write, mean C−A | +0.072 |
| d12 | paper steering | −0.098 |
| d12 | FFN13 supporters, mean C−A | +0.212 |
| d12 | FFN13 supporters, mean C | +0.390 |

The projection x_L·d̂ correlates most with **rating** (−0.36 for d13, −0.31 for d12), PV length
(−0.28/−0.21), T is a check (+0.18), and T is a capture (−0.17); square features are weaker.

**Findings.**
1. **The A/C difference is not rank-1.** A single direction carries ~2/3 of the x13 effect (50% vs
   81% A→C; 39% vs 52% C→A) and ~2/3 of x12; rank-3 PCs do not improve. Whole-vector patching is
   needed for the full effect.
2. **A fixed direction is a powerful t1 intervention, not a blind one.** Adding α=2·d13 at t1 lifts
   A's final T top-1 from 0% to 72% and B's from 0% to 42% (d12: 76% / 51%), while C stays 100%. This
   needs t1 (the correct move's target square), so it is a diagnostic/causal probe, not a play-time
   lever.
3. **The direction is more supporter-like than threat-like.** d13 is closest to the FFN13 supporter
   write (cos 0.43 difference, 0.52 mean C) and only −0.20 to the paper's opponent-threat steering
   vector; the look-ahead writes are ~0.07–0.09. It is not the paper's steering direction.
4. **It tracks difficulty, not just A/C.** Higher-rated and longer-PV puzzles have lower projections;
   checks and non-captures have higher projections. The direction is a mix of "support the tactical
   move" and position difficulty, not a pure outcome axis.

**Caveats.** Rank-1/3 patches replace only the projection, so interaction with the rest of x is
ignored. Steering is applied at t1 and can put the vector far off-distribution (α=2); C's top-1
saturates. Cosines are descriptive; the causal evidence is the patch/steering result. The paper
vector is in the encoder13/ln2 space; the d12 cosine is a cross-layer comparison and only a scale
reference.

## Experiment 25 — can the brake signal improve on the value check? (2026-12-07)

**Why.** Value-best-of-top-3 solves 95.22% of the 10k puzzle set. Exp 22 found that a strong brake on
the overturned L13 favourite flags wrong overrides in puzzles (AUC 0.82), not in normal games (0.49).
Does that signal fix failures the value check misses, without hurting normal play?

**Setup.** `run_exp25.py`; GPU + Stockfish. 10k puzzles split once by seed 0 into 5,000 selection /
5,000 eval; thresholds chosen on selection. P0 = value-best-of-top-3; P1 = P0 + m13 as a 4th
candidate when m13 is demoted; P2 = P1 only when the brake effect at m13's target square > τ; P3 =
value-best-of-top-k for k=4,5; P4 = P0 on the FFN14 top-10-off policy. All policies are blind.

### Solve rate (eval half, n=5,000) and CCRL cost

| policy | solve rate | gained / lost vs P0 | cp/position | changed |
|---|---|---|---|---|
| P0 value-top-3 | 95.20% | — | −0.35 | 33.2% |
| P1 + m13 | 95.28% | 7 / 3 | −1.27 | 33.7% |
| P2 + m13 & brake (τ=0.8) | 95.28% | 4 / 0 | −0.77 | 33.4% |
| P3 value-top-4 | 95.32% | 18 / 12 | −0.87 | 35.5% |
| P3 value-top-5 | 95.48% | 30 / 16 | — | — |
| P4 P0 on brake-off | **95.44%** | 15 / 3 | −0.64 | 33.2% |

P0 reproduced 95.22% on the full 10k set and 95.20% on eval. τ=0.8 was the best of
{0, 0.2, 0.4, 0.6, 0.8} on selection (95.42% vs P0 selection 95.24%).

### Failure analysis (P0 eval failures, n=240 / 5,000)

- Correct move **is m13** in **35.0%** of failures.
- Correct move is in the **clean top-3** in **73.8%** of failures.
- Mean brake effect at the correct move's target square: **+0.244**.

So only about a third of P0 failures are the case where m13 is the right move; three quarters are
fixable by a wider value search over the clean policy.

**Findings.**
1. **The m13/brake signal does not beat wider search.** P1 and P2 gain +0.08 pp; P2 costs −0.77
   cp/position vs P0, P3 top-4 gains +0.12 pp at −0.87. P2 is cheaper than P3 top-4 but not better on
   solve; it does not dominate it. P1 is both worse on cost and no better on solve.
2. **Brake release + value check (P4) does edge out P3 top-4.** P4 reaches 95.44% at −0.64 cp/position,
   vs P3 top-4 95.32% at −0.87; it is Pareto-better than P3 top-4 but still costs slightly more than
   P0 (−0.64 vs −0.35) for +0.24 pp. This is the *release* use of the brake, not the m13 candidate
   filter.
3. **Value-top-5 is the best solve rate (95.48%)** but was not costed; with 5 candidates it likely
   costs more than top-4. The main lesson is that the missing 4.8% is dominated by cases where the
   correct move is already in the clean top 3, not by cases the brake would flag.

**Caveats.** Solve rates differ by <0.3 pp and the eval n is 5,000, so the P1/P2/P3 comparisons are
within noise (no paired CI reported per policy). Cost is dominated by changed moves; P2's τ only
accepted 4 gains. P3-top-5 cost was not measured. All solve numbers are full-PV, not first-move.

## Experiment 26 — two loose ends (2026-12-07)

**26b. Brake-caused demotions only.** `run_exp26b.py`; reuses Exp 22's positions and Stockfish
scores. A demotion is brake-caused if zeroing the 30 brake neurons at m13's target square makes m13
the top legal move again.

| set | demotions | brake-caused | right | wrong | equal |
|---|---|---|---|---|---|
| D | 2,546 | 145 (5.7%) | 42.8% | 17.9% | 39.3% |
| D, other | 2,401 | — | 46.4% | 7.8% | 45.9% |
| puzzles | 641 | 78 (12.2%) | 17.9% | **79.5%** | 2.6% |
| puzzles, other | 563 | — | 86.0% | 10.1% | 3.9% |

Only a minority of demotions are caused by the brake at m13's square, but those are much more often
wrong: in puzzles 80% of brake-caused demotions are wrong, against 10% of other demotions. On D the
split is much weaker (18% vs 8% wrong).

**26a. Exp 20's control at matched strength (b=4).** `run_exp26a.py`; three random heads (seeds 0–2;
seeds 0 and 2 both drew H20, so only H20 and H12 are distinct), opponent-king and self boosts at b=4.

| condition | A T top-1 | B T top-1 | C T top-1 | 10k solve (gated 0) | CCRL cp/pos |
|---|---|---|---|---|---|
| H1 opp-king b=4 (Exp 20) | 19.4% | 8.2% | 99.9% | 89.31% | +0.28 |
| random H12 self b=4 | 13.0% | 2.7% | 99.4% | **89.33%** | **−0.78** |
| random H12 opp-king b=4 | 2.7% | 0.8% | 99.9% | 88.67% | +0.07 |
| random H20 self b=4 | 3.4% | 0.9% | 100% | 88.87% | −0.01 |
| random H20 opp-king b=4 | 3.4% | 1.0% | 99.9% | 88.84% | −0.21 |

**Findings.**
1. **At matched b=4, the solve-rate gain is not specific to H1.** A random head's self-boost (H12)
   reaches 89.33% gated, essentially the same as H1's 89.31%. The earlier b=2 control was too weak;
   the correction stands.
2. **H1's remaining advantage is cost and B.** H12 self costs −0.78 cp/position and gains only 2.7%
   T top-1 on B, against H1's +0.28 cp and 8.2%. So H1's lever is better on normal play and on B, but
   not uniquely better on the 10k solve set.
3. **Exp 20 should be restated**: the blind "boost to the opponent king at b=4" lever is a generic
   attention edit whose solve gain can be matched by a random head; the specific H1 choice buys a
   lower normal-play cost, not a unique puzzle gain.
4. **Brake-caused demotions are the wrong ones in puzzles.** The 12% of puzzle demotions that the
   brake actually causes are 80% wrong; the other 88% are mostly right. This sharpens Exp 22: the
   brake-effect signal is useful precisely when it is causal.

**Caveats.** In 26a seeds 0 and 2 drew the same head, so the "three random heads" are two; the H12
self result is one draw and could be lucky. The 26b criterion is one specific causal test (zero the
brake at m13's square); a demotion can be brake-caused by the brake at other squares too. Stockfish
scores and the ±30 cp band are Exp 22's.




## Experiment 27 — is the A/C difference at t1 in the input, or computed? (2026-12-08)

**Why.** Exp 23a: patching x9 at t1 from the matched partner already closes 38% of A's extra brake.
The pairs are matched only on t1, the moving piece and capture/check flags, so part of that may be
board content on t1, not computation.

**Setup.** `run_exp27.py`; GPU. Same 539 eval pairs, metric ("closed" of the 0.660 difference) and
directions as 23a. New sites at t1: the 112 input planes of the t1 cell, the embedding output
(`ip_add_gate`), x0, x1, x2, x5, x7; x9 and x12 re-run as anchors (they reproduce 23a: 0.38/0.27,
0.53/0.51).

| patch @t1 | A→C closed | C→A closed |
|---|---|---|
| input planes | **0.36** | −0.09 |
| embedding | 0.36 | −0.09 |
| x0 | 0.35 | −0.09 |
| x1 | 0.35 | −0.06 |
| x2 | 0.34 | −0.08 |
| x5 | 0.30 | 0.11 |
| x7 | 0.28 | 0.19 |
| x9 | 0.38 | 0.27 |
| x12 | 0.53 | 0.51 |

d_brake CIs are ±0.04; the input patch's A→C d_brake is −0.239 [−0.283, −0.198].

**Findings.**
1. **The 38% at encoder9 (A→C) is board content, not computation.** Giving the forgotten puzzle the
   solved partner's input planes on t1 alone closes 36%; nothing is added between the input and
   x9. What differs on t1 within a pair (mostly the piece being captured, and the history planes)
   is enough to lower the brake by a third.
2. **In the other direction the difference is computed.** Giving a solved puzzle the forgotten
   partner's t1 input does not raise its brake (−0.09). The C→A difference grows from x5 (0.11) to
   x9 (0.27) and x12 (0.51).
3. Both directions jump between x9 and x12/x13. That part is computed in the last few blocks.
4. **This revises the Exp 23 reading** ("builds up over many layers"). The A→C half was mostly
   inputs. The defensible statement: part of the extra brake is set by what is on the target
   square, and the rest is computed late, from encoder10 on.

**Caveat.** The board-difference regression planned as 27b was not run. Input and embedding patches
give identical numbers, as expected: the embedding is per-token.

## Experiment 29 — brake release + value check on fresh, harder puzzles (2026-12-08)

**Why.** Exp 25's P4 (value-best-of-top-k on the FFN14 top-10-off policy) beat P0 on the same set
used to choose it, by 0.24 pp. It was never tested against top-4/top-5 with paired tests.

**Setup.** `run_exp29.py`, `run_exp29b.py`; GPU + Stockfish.
- Fresh set: 5,000 puzzles (seed 1) from the history-bearing candidate pool (43,809 puzzles, not in
  the 10k set). It is **harder** than the 10k set: it passed the paper's sparring-model filter,
  median rating 1,593, and the clean policy solves 70.1% (88.6% on the 10k set).
- All settings frozen from Exp 25. Full-PV solve rate. Exact McNemar on discordant pairs.

| policy | solve rate |
|---|---|
| clean policy | 70.12% |
| P0 value top-3 | 89.42% |
| value top-4 | 92.78% |
| value top-5 | 94.18% |
| P4 brake-off + value top-3 | 93.04% |
| P4 brake-off + value top-4 | 94.64% |
| P4 brake-off + value top-5 | **95.40%** |

| comparison | only a / only b | p |
|---|---|---|
| P4 top-3 vs P0 top-3 | 182 / 1 | <1e-50 |
| P4 top-3 vs value top-4 | 63 / 50 | 0.26 |
| P4 top-3 vs value top-5 | 28 / 85 | <1e-7 |
| **P4 top-4 vs value top-4** | **95 / 2** | <1e-20 |
| **P4 top-5 vs value top-5** | **62 / 1** | <1e-16 |

**Findings.**
1. On hard puzzles, **releasing the brake before the value check helps at every candidate count**
   (+3.6, +1.9, +1.2 pp at k=3, 4, 5), and almost never loses a puzzle. The gain replicates on fresh
   data, at about 15× the size seen on the 10k set.
2. Brake release with k candidates is roughly as good as the plain check with k+1 candidates (P4
   top-3 vs top-4: n.s.). Part of what the release does is put the right move into the top-k.
3. **Correction to the Exp 25 summary:** on the 10k set, value top-5 (95.48%) was already slightly
   above P4 top-3 (95.44%). "P4 is the best so far" was true only at k=3.

Normal-play cost (CCRL, Exp 25 method): see 29b below.

## Experiment 30 — does the same brake exist in other Lc0 networks? (2026-12-08)

**Why.** The paper (arXiv 2508.21380 v5, NeurIPS 2026) reports forgotten puzzles in six Lc0
networks. Its future work asks how the priors are implemented, and for causal analysis on more than
one network.

**Setup.** `run_exp30a.py` (loading), `run_exp30.py`, `analyze_exp30.py`; GPU.
- Networks: T82 (`lc0-original`, reference), BT3-768x15x24h, T3-512x15x16h, T1-512x15x8h,
  T1-256x10 (10 blocks). LD2 is excluded: it is not a supported transformer architecture.
- Same 12,000 puzzles from the hard candidate pool (seed 0) for every network.
- First-move definitions, applied identically: A1 = T top-1 at the penultimate lens readout (all
  blocks but the last, the paper's lens recipe) but not at the output; C1 = T top-1 at the output.
- Last-block FFN hidden units (1,024 in every net; squared ReLU or Mish) ranked by attribution
  (−grad·act of logit T − logit Q, summed over squares) on the A1 selection half. Evaluated on the
  eval halves, against 3 random sets per k.
- Normal play: 2,000 CCRL positions, top-1 move changed.

| | T82 | BT3 | T3 | T1-512 | T1-256 (10 blocks) |
|---|---|---|---|---|---|
| A1 eval n | 699 | 107 | 207 | 455 | 218 |
| whole last FFN off: A1 recovered / CCRL moves changed | 84% / 38% | 90% / 17% | 94% / 20% | 82% / 31% | 67% / 33% |
| **top-10 off: A1 recovered** | 51% | 59% | 60% | 53% | 40% |
| **top-30 off: A1 recovered** | **72%** | **72%** | **77%** | **75%** | **71%** |
| random-30 off (mean of 3) | 9% | 10% | 8% | 2% | 9% |
| top-30: solved C1 broken | 0.0% | 0.0% | 0.1% | 0.3% | 3.3% |
| top-30: CCRL moves changed (random-30) | 6.0% (5.2%) | 2.9% (3.2%) | 4.0% (2.8%) | 8.3% (4.0%) | 11.3% (5.9%) |
| share of brake effect at t1 only | 91% | 77% | 88% | 95% | 82% |
| logit change T / other moves to t1 / all other | 1.08 / 0.32 / 0.03 | 0.65 / 0.56 / 0.01 | 0.78 / 0.30 / 0.14 | 1.32 / 0.89 / 0.16 | 1.07 / 0.55 / 0.05 |
| activation mass at t1 (× uniform) | 4.5 | 5.2 | 4.5 | 3.6 | 7.1 |
| brake index z on CCRL: capture targets / R-Q en-prise targets / quiet targets / other | 0.79 / 0.56 / 0.04 / −0.05 | 0.21 / 0.17 / −0.03 / 0.00 | 0.31 / 0.25 / 0.03 / −0.02 | 1.00 / 0.73 / 0.09 / −0.07 | 1.31 / 0.83 / 0.04 / −0.06 |

**Findings.**
1. **Every network has a small last-layer brake.** In all five, 30 of 1,024 last-block FFN units
   recover 71–77% of first moves forgotten in the last block. Random sets of 30 recover 2–10%.
   Almost no solved puzzles break, except 3.3% in the 10-block net.
2. **It works the same way everywhere.** 77–95% of the effect sits on the target square of the
   forgotten move. The units fire on squares holding enemy pieces we can capture, not on quiet
   squares. The demotion is strongest for the move itself.
   - BT3 is the least move-specific: it pushes all moves to that square about equally.
3. The cost to normal play is small but not zero (3–11% of moves change), similar to or somewhat
   above random sets.
4. So the T82 brake is not a quirk of one network. The same implementation shows up across sizes
   and training runs, including the 10-block net. That answers the paper's open question ("how are
   the priors implemented?") at the neuron level, for five networks.

**Caveats.**
- Neurons are chosen by their effect on A1 (eval halves held out). The C1, CCRL and location
  results are independent of the selection.
- BT3's A1 is small (107 eval). Its first-move solve rate is high, so few puzzles are forgotten.
- The trigger categories are a simple board definition, not the Exp 12 driver analysis. FFN13-level
  drivers were not characterised in the other networks.
- First-move A1 is not the paper's full-PV "forgotten" set; for T82 it overlaps heavily with A.

## Experiment 31 — what the brake knows: a detector of unsound sacrifices that works in games, not in puzzles (2026-12-08)

**Why.** The paper asserts the safety prior "usually helps", without evidence. Exps 3 and 22 showed
that overrides are mostly right. Here: does the brake's strength on a given sacrifice track whether
that sacrifice actually works?

**Setup.** `run_exp31.py` / `analyze_exp31*.py` (first run), `run_exp31b.py` / `analyze_exp31d.py`
(fresh, larger replication); GPU + Stockfish depth 16.
- Candidate moves: rook or queen captures or checks onto a square the opponent attacks and no other
  own piece defends (≤5 per position).
- brake = log p(move) with the 30 T82 brake units zeroed at the move's target square, minus the
  clean log p. lp_off = log p without the brake. vq = Leela's value after the move.
- works = Stockfish loss ≤ 50 cp vs the best move.
- 31: 3,000 CCRL positions + 4,000 of the 10k puzzles (7,987 candidates).
- 31b: 19,781 fresh CCRL positions + 6,000 hard-pool puzzles not in the 10k set. Only candidates
  Leela itself takes seriously without the brake are kept (p_off ≥ 2%).

**31, all candidates.** Almost no candidate sacrifice works (4% in games, 5.5% in puzzles: the
puzzle solutions). Policy log-prob predicts that almost perfectly (AUC 0.98–0.99). On its own the
brake looks weak (AUC 0.68 / 0.50), because it hardly touches moves the network already rejects.

**The informative case: sacrifices Leela takes seriously (p_off ≥ 5%).** AUC for flagging an
unsound one:

| set | n sound / unsound | brake | policy without brake | Leela value after move |
|---|---|---|---|---|
| CCRL games, 31 | 88 / 75 | **0.90** [0.84, 0.94] | 0.77 | 0.70 |
| **CCRL games, 31b (fresh)** | 551 / 454 | **0.83** [0.81, 0.86] | 0.73 | 0.63 |
| 10k puzzles, 31 | 293 / 216 | 0.68 [0.63, 0.73] | 0.91 | 0.90 |
| **hard puzzles, 31b** | 2,534 / 573 | **0.50** [0.47, 0.52] | 0.89 | 0.93 |

- Mean brake (log-prob) in games 31b: 0.75 on unsound vs 0.22 on sound sacrifices, difference 0.53
  [0.47, 0.59]. In hard puzzles: 0.42 vs 0.43.
- The game result holds at 100 and 200 cp thresholds (AUC 0.84, 0.82) and for real sacrifices
  giving up ≥2 pawns of material (n = 495: brake 0.81, value 0.56).
- Cross-validated logistic model (games 31b): board features 0.71 → + policy 0.78 → + value 0.79 →
  **+ brake 0.84**. In hard puzzles the brake adds nothing (0.951 → 0.951).
- With the brake, the policy ranks sacrifices better in games (AUC 0.80 vs 0.73 without it) and
  worse in hard puzzles (0.81 vs 0.89).

**Findings.**
1. **The brake is an accurate detector of unsound sacrifices in real games.** Among sacrifices Leela
   seriously considers, its 30 units separate sound from unsound at AUC 0.83 (replicated, n=1,005).
   That beats Leela's own value head (0.63) and the rest of its policy (0.73), and adds information
   beyond both.
2. **It is blind in puzzles.** On hard puzzles, the same signal is at chance (0.50). The value head
   is excellent there (0.93).
3. So the policy's brake and the value head have **complementary blind spots**. The brake learned
   what makes game sacrifices fail. Puzzle sacrifices are selected precisely because they look like
   those and still work, so on them the brake carries no information. The value head, looking one
   move deeper, does. This explains both why forgotten puzzles happen and why brake release +
   value check (Exp 29) works so well on hard puzzles.
4. This turns "the prior usually helps" into a measured statement: a specific 30-unit circuit, with
   known discrimination in games and known failure in puzzles.

**Caveats.**
- "Games" are CCRL engine games; human games were not tested.
- Sound game sacrifices are rarer and may be tactically shallower than puzzle solutions. The brake
  may detect shallow unsoundness rather than "sacrifice-ness".
- The brake is measured only at the move's target square.
- Only T82 was tested. Repeating 31b on the other Exp 30 networks is the obvious next check.

### 29b. Normal-play cost (CCRL 3,000 positions, Stockfish depth 16; `run_exp29b.py`)

| policy | moves changed vs clean | cp per position |
|---|---|---|
| value top-3 / P4 top-3 | 33.2% / 33.2% | −0.64 / −0.92 |
| value top-4 / P4 top-4 | 35.5% / 35.6% | −1.14 / −1.47 |
| value top-5 / P4 top-5 | 36.5% / 36.6% | −2.03 / −2.14 |

Brake release costs 0.1–0.3 cp per position over the plain check at the same k. That is tiny
next to its gain on hard puzzles. (Value top-3 measured −0.35 in Exp 25; the difference between
runs is Stockfish multithreading noise, which bounds how precisely these costs are known.)

### 31c. The same detector test on two other networks (`run_exp31c.py`, `analyze_exp31e.py`)

Exp 31b repeated with each network's own Exp 30 top-30 brake (12,000 fresh CCRL positions, 4,000
hard puzzles; candidates with p_off ≥ 5%). AUC for flagging unsound sacrifices:

| net | set | n sound / unsound | brake [95% CI] | policy w/o brake | value |
|---|---|---|---|---|---|
| T82 | games | 551 / 454 | **0.83** [0.81, 0.86] | 0.73 | 0.63 |
| T82 | hard puzzles | 2,534 / 573 | 0.50 [0.47, 0.52] | 0.89 | 0.93 |
| T3 | games | 286 / 197 | **0.78** [0.74, 0.82] | 0.76 | 0.70 |
| T3 | hard puzzles | 1,674 / 335 | 0.55 [0.52, 0.58] | 0.88 | 0.94 |
| BT3 | games | 285 / 185 | **0.75** [0.70, 0.81] | 0.75 | 0.72 |
| BT3 | hard puzzles | 1,704 / 232 | 0.43 [0.38, 0.48] | 0.86 | 0.93 |

**Finding.** The pattern holds in all three networks:
- In engine games the brake flags unsound sacrifices well (0.75–0.83), as well as or better than
  the value head.
- On hard puzzles it is at or below chance (0.43–0.55), while the value head is at 0.93.
- Only in T82 does the brake clearly beat the rest of the policy in games. In T3 and BT3 it matches
  it.
