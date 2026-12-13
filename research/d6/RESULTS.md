# Direction 6: follow-ups to D1 and D5 (append-only)

## D6.1 — Is the brake detecting unsound sacrifices, or just shallow ones? (2026-12-09)

**Question.** In engine games the brake (top-30 FFN14 units of `lc0-original`) separates unsound from sound
sacrifices with AUC 0.833. Is that because it understands soundness, or because the unsound ones it catches can
be refuted by a shallow search?

**Method.**
- Inputs: all 4,807 Exp 31b candidates. Stockfish ran to depth 20 on the root position and on the root restricted
  to the candidate move, 6 workers × 2 threads, about 70 min.
- Judgement depth J: the smallest depth d such that the works/fails verdict (loss ≤ 50 cp) at every depth from
  d to 16 agrees with D1's label. J = 17 means the depth-16 verdict disagrees with D1's label.
- Bins were fixed before looking at results: shallow (J 1–2), medium (3–6), deep (7–16).
- Main set: p_off ≥ 5%, which reproduces D1 (games n = 1,005, puzzles n = 3,107). AUCs have 95% bootstrap CIs.
- Script `run_d6_1.py` writes `results/d6_1_depths.csv`. Script `analyze_d6_1.py` writes
  `results/d6_1_strata.csv`, `results/d6_1_jdist.csv` and `figs/d6_1_depth.png`.

**Checks.**
- My depth-16 label agrees with D1's on 94.7% of candidates. The difference comes from multi-threaded Stockfish
  nondeterminism.
- 6.1% of D1 labels flip at depth 20.
- On the depth-20 label the overall AUCs barely move: games brake 0.819 (vs 0.833), puzzles 0.480 (vs 0.497).

**Results (p_off ≥ 5%).**

| set | stratum | n (unsound) | brake AUC [95% CI] | value AUC [95% CI] |
|---|---|---|---|---|
| games | all | 1005 (454) | 0.833 [0.809, 0.857] | 0.630 [0.594, 0.666] |
| games | shallow J 1–2 | 321 (217) | **0.963** [0.943, 0.979] | 0.734 [0.674, 0.792] |
| games | medium J 3–6 | 102 (29) | 0.846 [0.763, 0.914] | 0.772 [0.649, 0.886] |
| games | deep J 7–16 | 484 (165) | **0.770** [0.724, 0.812] | 0.599 [0.543, 0.653] |
| puzzles | all | 3107 (573) | 0.497 [0.468, 0.525] | 0.931 [0.918, 0.943] |
| puzzles | shallow | 1572 (357) | 0.481 [0.443, 0.514] | 0.989 |
| puzzles | medium | 333 (85) | 0.444 [0.373, 0.515] | 0.974 |
| puzzles | deep | 1073 (63) | 0.443 [0.364, 0.518] | 0.845 |
| puzzles | reweighted to games' J × label mix | 3107 | 0.492 [0.458, 0.530] | 0.895 |

Ninety-eight game candidates have J = 17 and fall outside the three bins. The full set (no p_off filter) gives
the same pattern: games 0.946 / 0.824 / 0.759.

Spearman correlation of brake activation with J, within each label, on games:
- unsound: ρ = −0.36 (p < 1e-3). The brake fires harder on sacrifices that are refuted quickly.
- sound: ρ = +0.27 (p < 1e-3). The brake also fires harder on good sacrifices whose soundness takes a deep search
  to see.

**Reading.**
1. **Mostly shallow, but not only.** The brake is near-perfect when a 1–2 ply search already refutes the
   sacrifice (0.96). It is much weaker, though still well above chance, when soundness needs depth 7 or more
   (0.77, CI excludes 0.5). Within each label it tracks how quickly a shallow search would condemn the move. Part
   of what D1 called a soundness detector is a "this looks bad at low depth" detector. The paper should frame it
   that way.
2. **It beats the value head at every depth.** Within every game stratum the brake's AUC is above the value
   head's, so the brake's advantage over value on games is not explained by depth composition.
3. **The puzzle failure is not a depth-mix artefact.** The brake is at chance or slightly below in every puzzle
   stratum, including shallow refutations, and reweighting puzzles to the games' depth × label mix leaves it at
   0.49. Its blindness on puzzles is about the positions (curated tactical motifs), not about how deep the
   refutations are. The value head stays strong on puzzles at all depths (0.85–0.99).

## D6.2 — The confident-value gate on all five networks, scored on full solutions (2026-12-09)

**Question.** D5 chose the gate on `lc0-original`: play the value-best of the policy's top 5 only if its
q = W − L exceeds the policy move's by more than 0.05. Does this rule transfer unchanged to the other four
networks, and does it hold when the whole puzzle solution must be played correctly (full-PV), not just the
first move?

**Method.**
- Networks: lc0-original, BT3-768x15x24h, t3-512x15x16h, t1-512x15x8h, t1-256x10. Rule `gate_5_0.05` applied
  without retuning. All four non-D1 networks are therefore pure held-out tests.
- Sets:
  - "ten": the 10k puzzle set from `data/puzzles.csv`.
  - "fresh": the 5,000 D5.4 fresh puzzles.
  - "CCRL": the D5 set of 3,000 positions, asserted identical by FEN.
- Full-PV scoring: every our-turn position on the solution line must be played correctly. "Correct" means the
  solution move or any mate, as in Exp 4.
- CCRL cost: Stockfish depth 16, cp(policy move) − cp(rule move), clipped to ±1000 and averaged over all 3,000
  positions. Positive means the rule plays worse moves.
- Statistics: exact McNemar tests (`results/d6_2_mcnemar.csv`) and a paired bootstrap with 2,000 resamples
  (`results/d6_2_ci.csv`, script `analyze_d6_2.py`).
- Other outputs: `results/d6_2_rules.csv` holds all nine rules, `figs/d6_2_nets.png` the figure.

**Check.** lc0-original reproduces earlier numbers:
- P full-PV on ten is 0.8855, the same as Exp 4 after the d1_fix (88.55%).
- On fresh, P first-move is 0.7336 and the gate is 0.9608, matching D5.4.

**Results, gate = `gate_5_0.05`, P = raw policy.**

| net | full ten: P → gate (Δ [CI]) | full fresh: P → gate (Δ [CI]) | CCRL moves changed | CCRL cost cp, gate [CI] | CCRL cost cp, V_5 [CI] |
|---|---|---|---|---|---|
| lc0-original | 0.886 → 0.959 (+7.3 [6.8, 7.9]) | 0.734 → 0.958 (+22.5 [21.3, 23.7]) | 9.3% | −0.2 [−2.1, 1.7] | +3.7 [0.8, 6.9] |
| BT3-768x15x24h | 0.916 → 0.967 (+5.1 [4.6, 5.6]) | 0.858 → 0.975 (+11.7 [10.8, 12.7]) | 9.5% | −1.0 [−2.7, 0.7] | +0.7 [−2.3, 3.5] |
| t3-512x15x16h | 0.898 → 0.963 (+6.6 [6.0, 7.1]) | 0.806 → 0.965 (+15.9 [14.9, 16.9]) | 9.1% | −1.0 [−2.7, 0.8] | +1.6 [−1.1, 4.6] |
| t1-512x15x8h | 0.879 → 0.953 (+7.4 [6.8, 8.0]) | 0.751 → 0.953 (+20.3 [19.2, 21.4]) | 10.1% | −1.5 [−3.6, 0.6] | +1.5 [−1.8, 4.6] |
| t1-256x10 | 0.804 → 0.916 (+11.3 [10.5, 12.0]) | 0.535 → 0.845 (+31.0 [29.7, 32.3]) | 13.4% | +1.5 [−0.9, 3.9] | +4.5 [1.0, 8.0] |

- McNemar gate vs P: p below float precision (printed as 0) in all 20 cells (5 nets × 2 sets × full/first).
- Full-PV and first-move gains are nearly the same size. Once the gate gets the first move right, it rarely loses
  the puzzle later on the line.

**Gate vs always taking the value-best of the top 5 (V_5), on puzzles:**
- Full ten: the gate is slightly *better* on every net (+0.1 to +0.3 pts). The CI excludes 0 for lc0-original,
  t3 and t1-256x10.
- Fresh: the gate is slightly *worse* on the two t1 nets (−0.3 and −0.4 pts, CIs exclude 0; McNemar p = 0.004
  and 0.0003) and on lc0-original's first move (−0.2). It is tied elsewhere.
- Overall the gate keeps essentially all of V_5's puzzle gain while changing about a quarter as many ordinary
  moves (9–13% vs 35–40%).

**Reading.**
1. **The fix transfers.** A gate tuned on one network lifts full-solution puzzle solving on all five networks by
   5–11 pts on the 10k set and 12–31 pts on fresh puzzles. The weakest network gains the most. After gating, all
   four large networks solve 95–97% of fresh puzzles to the end, against 73–86% raw.
2. **Free in ordinary play for four of five networks.** Gate CCRL cost is between −1.5 and −0.2 cp. Every CI
   includes 0, so none of these is a significant cost or a significant gain. Ungated V_5 costs +0.7 to +4.5 cp.
   On t1-256x10 the gate costs +1.5 cp [−0.9, 3.9], a third of V_5's +4.5 cp.
3. **Full-PV does not erode the effect.** On fresh puzzles the gains are within 0.3 pts of the first-move gains
   on every net. The policy's missed sacrifice is essentially a first-move failure.

Limitation: no network other than lc0-original had its margin tuned. A per-network selection/held-out split could
squeeze out the small fresh deficit against V_5 on the t1 nets, but the point of the test was no retuning.

## D6.3 — D6.1 and D6.2 on Sandmann et al.'s exact network, `768x15x24h-t82-swa-7464000` (2026-12-09)

> **Correction (2026-12-15).** Sandmann et al. analysed `lc0-original` (their §2.1 and released code; see
> `paper/AUDIT_LOG.md` §0). `t82-swa-7464000` is their Elo anchor. The results below are unchanged; only the
> description of the network is wrong.

**Why.** All of D1 ran on `lc0-original`, not on the network Sandmann et al. used. This section repeats the depth
split and the gate on their network.
- Script `run_d6_3.py`, log `logs/d6_3.log`.
- Outputs: `results/d6_3_strata.csv`, `results/d6_3_rules.csv`, `results/d6_3_mcnemar.csv`, `results/d6_3/`.
- The network was converted with D4's `leela2onnx` and loaded with D4's LayerNorm-hooked loader.
- Brake scores come from D4.2: t82's own top-30 brake, scored on the same 4,807 Exp 31b candidates (join check:
  labels identical).

**(a) Brake AUC by judgement depth** (t82's own p_off ≥ 5%):

| set | stratum | n (unsound) | brake [95% CI] | value [95% CI] |
|---|---|---|---|---|
| games | all | 782 (276) | 0.705 [0.665, 0.741] | 0.614 [0.568, 0.660] |
| games | J 1–2 | 215 (111) | **0.835** [0.781, 0.887] | 0.699 |
| games | J 3–6 | 87 (17) | 0.748 [0.568, 0.903] | 0.748 |
| games | J 7–16 | 401 (113) | **0.658** [0.602, 0.717] | 0.623 |
| puzzles | all | 2995 (494) | 0.555 [0.530, 0.580] | 0.929 |
| puzzles | J 1–2 / 3–6 / 7–16 | | 0.543 / 0.507 / 0.536 | 0.986 / 0.975 / 0.849 |

At p_off ≥ 2% (D4.2's filter) the game brake AUC is 0.656 and the value head's is 0.655, a tie. In the shallow
stratum the value head is ahead there (0.768 vs 0.715 for the brake).

**Reading.** The pattern is the same as on lc0-original but weaker:
- In games the brake is strongest on shallow refutations, and its edge over the value head shrinks with depth.
- On puzzles it is near chance at every depth.
- On Sandmann et al.'s network the claim "brake beats the value head in games" is filter-dependent. It holds at
  p ≥ 5% (0.71 vs 0.61, CIs barely overlapping) and is a tie at p ≥ 2%.

**(b) Gate (`gate_5_0.05`, untuned):**

| | P | gate | Δ [95% CI] | gained / lost | McNemar p |
|---|---|---|---|---|---|
| 10k, full-PV | 0.8848 | 0.9597 | +7.5 [6.9, 8.1] | 833 / 84 | ≈ 0 |
| fresh, full-PV | 0.7550 | 0.9618 | +20.7 [19.6, 21.8] | 1050 / 16 | ≈ 0 |
| fresh, first move | 0.7562 | 0.9638 | +20.8 | 1052 / 14 | ≈ 0 |

- The gate ties V_5 on every set (all p ≥ 0.46).
- CCRL: 8.7% of moves changed, cost +0.06 cp [−1.5, 1.9]. V_5 changes 35.4% at +3.8 cp [1.3, 6.5].
- The gate transfers to a sixth network: the same gains at no measurable cost in normal play.

## D6.4 — Playing strength of the gate (games, no search) (2026-12-10)

`run_d6_4_match.py`, log `logs/d6_4.log`, results `results/d6_4/*_games.csv` and `results/d6_4_elo.csv`.
- **Setup.** The gate player (`gate_5_0.05`) plays the plain policy of the same network, with no search on either
  side. 200 balanced CCRL starts (SF d12 |eval| ≤ 80 cp), each played with colours swapped: 400 games per network.
- **Endings.** All 800 games ended by rule (mate, repetition, insufficient material or stalemate); none needed
  adjudication.
- **Statistics.** CI from a bootstrap over starts.

| network | W / D / L (gate) | score [95% CI] | Elo [95% CI] | gate moves changed | mean plies |
|---|---|---|---|---|---|
| lc0-original | 175 / 159 / 66 | 0.636 [0.603, 0.670] | **+97** [+72, +123] | 7.7% | 84 |
| t82-swa-7464000 | 150 / 179 / 71 | 0.599 [0.568, 0.630] | **+70** [+47, +92] | 6.8% | 87 |

**Reading.**
- In actual games, not just fixed positions, the gate is clearly *stronger* than the plain policy on both
  networks, changing only about 7% of its moves.
- This settles the "centipawn cost on fixed positions is noisy" objection for the no-search setting. The small
  negative cp costs measured in D6.2 were real improvements, not noise.
- **Caveats.**
  - Compute is unequal: the gate uses up to 6 forward passes per move against 1 for the policy.
  - There is no search. In MCTS play the policy is only a prior, so this does not measure Lc0's real playing
    strength.
  - Both players come from the same network, so this is self-play Elo.

## D6.5 — Brake mechanism beyond the main network: drivers and look-ahead (2026-12-10)

`run_d6_5_mech.py`, log `logs/d6_5.log`, results `results/d6_5_mech.csv` and `results/d6_5_heads.csv`.
- **Protocol.** Identical on both networks. Every choice is made on the Exp 30 A1 selection half (A minus A_ev)
  and evaluated on A_ev and C_ev.
- **Drivers.** The top-10 FFN13 units by gradient drive of the brake at t1, zeroed at t1 only.
- **Relay heads.** The two heads (encoders 11–14) with the highest t1→t3 attention on the selection half.

**Drivers (causal).**

| network | A_ev n | drivers: A_ev recovered | random 10 (×3) | C_ev broken | brake(t1) drop: drivers / random |
|---|---|---|---|---|---|
| lc0-original | 699 | **9.2%** | 1.7–2.6% | 1.1% | **29%** / −2 to 2% |
| t82-swa | 89 | **12.4%** | 2.2–4.5% | 0.6% | **47%** / −1 to 1% |

- Both networks have an FFN13 driver population that causally feeds the brake: zeroing 10 units at one token cuts
  the brake by 29–47%. Its effect on behaviour is modest, 3–5× random.
- On lc0-original this gradient-selected set recovers less than D1 Exps 10–12 reported (26.5% of group A). Those
  experiments used a different selection (mean-replacement attribution) and D1's own group A, which is a different
  population. The paper should quote this matched protocol for the cross-network comparison.

**Look-ahead relay heads.**

| network | heads chosen (selection half) | n | Δgap from cutting t1→t3 | control cut (other key) | share of effect through brake | brake(t1) change |
|---|---|---|---|---|---|---|
| lc0-original | L13H3, L12H12 | 613 | −0.98 | −0.15 | **8.1%** | −1.9% |
| t82-swa | L12H9, L14H16 | 83 | −0.77 | −0.11 | **6.7%** | −6.7% |

- On lc0-original the selection-half procedure picks the same two heads D1 used, and reproduces D1's "about 8%
  through the brake".
- On t82-swa its own relay heads show the same pattern. Cutting them hurts T substantially (5–7× the control),
  and almost none of that effect passes through the brake.
- The "two independent signals on one token" finding therefore replicates on Sandmann et al.'s network, for the
  heads tested.

## D6.6 — First-move vs full-solution forgotten definitions (10k set) (2026-12-10)

`run_d6_6_fullpv.py`, log `logs/d6_6.log`, results `results/d6_6_fullpv.csv`.
- FP-forgotten (Sandmann-style): the penultimate lens plays the whole solution line but the output does not.
- FM-forgotten: first move only.
- Brake = each network's Exp 30 top 30, zeroed on all squares. Random: 3 sets of 30.

| network | lens full-solve | n FP | n FM | FP also FM | brake: FP recovered (full line) | random | brake: FM recovered (first move) | random | solved broken | 10k full solve, brake off |
|---|---|---|---|---|---|---|---|---|---|---|
| lc0-original | 70.7% | 306 | 341 | 81% | **48.7%** | 3.9–5.2% | **51.6%** | 3.8–4.7% | 0.6% | 88.6 → 91.4% |
| t82-swa | 21.3% | 53 | 95 | 70% | **28.3%** | 3.8–9.4% | **42.1%** | 4.2–8.4% | 0.6% | 88.5 → 89.9% |

**Reading.**
- The two definitions mostly pick the same puzzles: 70–81% of full-solution forgotten puzzles are also
  first-move forgotten.
- The brake recovers the full-solution set at about 10× the random rate on lc0-original (49% vs ~5%), close to
  its first-move rate. So the first-move definition used in Exp 30 is not inflating the cross-network claim on
  the main network.
- On t82-swa the full-solution set is small (n = 53) because our penultimate lens solves only 21% of full lines
  on that network. Recovery is lower (28%) but still 3–7× random.
- The 10k recovery rates are lower than the hard-pool Exp 30 rates (72% / 64%). The populations differ: the 10k
  forgotten puzzles are fewer and include ones forgotten for reasons other than the brake.
