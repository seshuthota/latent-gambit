# Morning note — Direction 1, Experiments 19–22 (2026-12-07)

## What changed
The head-level story is now sharper. L14H1 and L14H3 are real but partial t1 levers (~21–24% of A's
extra brake each), and their A→C effect requires changing **both** where they look and what they read;
the carrier is **QK, not smolgen**. More importantly, Exp 21 corrects the earlier FFN13-driver reading:
patching the **actual paired** top-30 driver activations at t1 does almost nothing (2–5% of the brake
difference), while x12 and the rest of FFN13 carry most of it. The earlier +0.53 driver brake route was
an artifact of the off-distribution group mean, not an A/C difference. Exp 20 finds a blind head lever
that is free on normal play but weaker than the FFN14 brake on puzzles; Exp 22 shows the brake's
overrides are usually right, with the wrong ones concentrated at high brake effect in puzzles, not in
normal play.

## Experiment 19 — L14H1/L14H3: where they look vs what they read
- Head output at t1, matched pairs: L14H1 closes **23.5%** (A→C) / **22.1%** (C→A); L14H3 **20.6%** /
  **−0.3%**; both **40.4%** / **21.4%** (interaction −3.7 pp A→C). Random head pairs close −1% to +5%.
- Pattern-only vs values-only: A→C full effects are 23.5/20.6/40.4%, but pattern-only is 3–4% and
  values-only is −5 to −13%. The effect is a joint pattern+value change. For C→A/L14H1 the pattern
  alone reproduces it (30%), and L14H3 does nothing in that direction.
- Smolgen-row replacement is ~0 (|closed| ≤ 0.1%); QK-row replacement reproduces the effect (C→A H1
  30%; A→C 3–4%). QK drives it; the smolgen *variation* between puzzles is small.
- Edge edits: zeroing C's H1→opp-king edge raises the brake only +6% (H3 self −2%); boosting A's edges
  lowers it (b=4: H1 47%, H3 59%, both 81%; edge weights 0.69/0.80). But H1 improves the gap (+0.51),
  H3 worsens it (−0.24). Controls ≈0.

## Experiment 21 — what else is in x13, and the x13/attn14 overlap
- x12@t1 closes **54.9%** (A→C) / **54.8%** (C→A); FFN12 26.1/19.5%; encoder13 attention 19.9/17.2%.
  Individual encoder13 heads are all ≤8% (largest L13H12 6.5/8.3%).
- FFN13 split at t1: drivers30 **1.9/4.8%**, pure supporters20 **20.6/20.2%**, rest974 **24.3/13.7%**.
  The brake drivers do **not** carry an A/C difference when their actual activations are patched; the
  supporters and the bulk do. (This is a correction to Exp 13's +0.53 driver brake route, which used
  group means.)
- x13@t1 83/54%, attn14@t1 52/47%, both 99/71%. Interaction −36/−31 pp; shared route 36/31%,
  residual-only 47/24%, attention-only 16/17%. The routes overlap substantially and do not add.

## Experiment 20 — a blind head lever (all 64 query squares)
- Best b on A selection is 4 for all. Eval A: L14H1 opp-king b=4 d_brake −0.088, dgap +0.178, T top-1
  **19.4%**; L14H3 self b=4 d_brake −0.441 but dgap −0.087 and T top-1 4.5%; both −0.470 / −0.050 /
  7.9%; H1+H3 mean-swap −0.219 / +0.257 / **25.4%**. Controls ≤5.6% T top-1.
- B: H1 −0.081 / +0.126 / 8.2%; mean-swap −0.297 / +0.148 / 7.8%. C: H1 +0.302 / −0.137 / 99.9%;
  H3 and both hurt C (T top-1 94%).
- D normal play is **free to slightly positive**: H1 b=4 changes 3.0% of moves at +0.17 cp/position;
  mean-swap 8.4% at +0.49; random-head controls −0.10 to +0.12. (FFN14 brake top-10 is −1.10.)
- 10k solve: clean 88.55%; H1 b=4 **89.31% gated** (77 gained/1 lost) at +0.28; H3 89.24%; both
  89.39%; mean-swap **89.90%** at +0.71; random head 88.75%. FFN14 top-10 gated is 90.49% at −0.04;
  value-best-of-top-3 is 95.22% at +0.77. **No Pareto improvement** — the head lever is cheaper on
  normal play but weaker on puzzles.

## Experiment 22 — is the brake right when it overrides? (no answer needed)
- Demotion (L13-lens top ≠ final top): **42.4%** of 6,000 CCRL positions (2,546) and **21.4%** of 3,000
  puzzle positions (641).
- Among demotions: D 46.2% right / 8.4% wrong / 45.5% equal; puzzles 77.7% right / 18.6% wrong /
  3.7% equal (Stockfish ±30 cp).
- Brake effect at m13's square predicts "wrong" only in puzzles: AUC **0.822** [0.786, 0.867]
  (multivariate 0.858); on D it is 0.494 [0.455, 0.532]. In the top brake quintile, puzzles are 50.8%
  wrong vs 47.7% right; on D the top quintile is the *most* right (68.6% right, 7.1% wrong).
- Blind forcing features: among puzzle demotions, wrong m13 moves are checks more often (42.0% vs
  18.3%) and have higher brake effect (0.594 vs 0.088); capture/land-attacked are similar.

## Failures, caveats, resources
- Sanity passed all five reference checks (≤0.0004). No GPU/CPU failures; all model work on the RTX
  5060, Stockfish on CPU (2,857 evals for Exp 20; 6,358 for Exp 22).
- `closed` is non-additive wherever routes overlap; 19–21 report interactions explicitly rather than
  summing them. The b=4 head boost is a large, off-distribution edit (edge weight up to 0.80). Exp 20's
  gated cp/position for H3/both rests on few accepted changes and is noisy. Exp 22 conditions on a
  demotion and uses a ±30 cp band; "equal" is 45.5% on D.

## Three most promising next steps
1. **Localize the x12 route.** x12@t1 closes 55% in both directions, more than FFN13 or attn13. Patch
   x12's parts (FFN12, encoder12 attention, individual heads, x11) in the matched-pair design; this is
   now the largest unexplained t1 carrier.
2. **Exploit the blind H1 edge lever where cost is free.** It is quality-neutral on D and gains ~0.8 pp
   full-PV solve without t1. Sweep b and the key definition, combine with the value gate, and test on
   B/other networks; even a small free gain may be deployable.
3. **Use "high brake effect at the lens top" as a puzzle diagnostic.** It flags wrong overrides in
   puzzles at AUC 0.82 without the answer; combine it with the one-ply value check to see whether it
   catches the cases the value gate misses.
