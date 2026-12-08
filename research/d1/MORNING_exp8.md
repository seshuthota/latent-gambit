# Morning summary — Experiment 8 (2026-12-02)

## What finished

All four parts ran to completion on **CPU**. The shared GPU was occupied by the other training job
for the whole night (6.8–7.0 of 7.5 GiB; our model could not even be loaded — OOM with 58 MiB free).
Batch size was 32; the full A eval (1,680) and C eval (1,457) were used, not a subset. Nothing in
8a–8d failed. B and D were not re-run (outside this handover's scope), so all conclusions are on the
A/C eval halves.

- `run_exp8_sanity.py` — reproduced Exp 7 exactly.
- `run_exp8a.py` — upstream attribution of the brake's effect + real-ablation check (+ `run_exp8a_ctrl.py`
  random-neuron readout control).
- `run_exp8b.py` — weight-level explanation of move specificity.
- `run_exp8c.py` — path patching; `run_exp8c_true.py` — the true brake-effect check on A and C.
- `run_exp8d.py` — per-puzzle heterogeneity of look-ahead → brake coupling.

## Headline numbers

- Sanity: brake at t1 1517.224 (ref 1517.2); cut-both dgap −1.038 (ref −1.038); brake held clean
  −0.952 (ref −0.952).
- 8a: the effect-weighted readout M is predicted by upstream attribution at **r = 0.971**
  (Spearman 0.961) across 15 components checked by real ablation; M tracks the real gain from
  zeroing the brake at r = 0.758 (raw activation: 0.670). FFN11–13 *feed* the brake (dM
  −0.47/−0.29/−0.49 predicted; real −0.74/−0.78/−0.62). Encoder14 attention appears to suppress it
  in the local readout (dM +1.11, real +2.77), but 8c's true-effect check shows the actual brake
  effect rises only +0.27 (A) and falls 0.14 (C), so the suppression is weak and M overstates it.
  L13H1 reproduces Exp 7 exactly: dM −0.098, dgap +0.227, 22.0% of A flips.
- 8b: the key change at t1 is large and shared (46% of ||k_t1||); the query at T's from-square
  explains most of the move specificity. Predicted dlogit T +1.053 vs real +1.099; other moves to
  t1 +0.190 vs real +0.320; all other moves 0 vs +0.039. Per-position r = 0.892. The linear model
  overstates specificity (other/T 0.18 predicted vs 0.29 real), but the decomposition is clear:
  key → all moves to the square are penalized; query → T is penalized ~3.4x more.
- 8c: zeroing FFN11 and FFN12, **the brake's actual effect falls by 1.08 and 1.09**, which is 93% and
  84% of their net effect on the gap; FFN13 is 186%, L12H4 90%. The activation path patch gives the
  same picture for FFN11/12/13 (82%/75%/157%) but underestimates by 0.1–0.15; it is 2.9x high for
  L12H4 and 6.6x high for ATTN14 (true brake effect +0.271, not +1.787), so encoder14 attention does
  not act through the brake in A. In C the same FFNs still feed the brake (0.48–0.50) but a direct
  damage of ~2.3 dominates; the brake route offsets only ~a quarter of it. Mean ablation over
  D_means flips the signs for ATTN14/FFN12 in A, so the zero-ablation result is the causal test; the
  mean repeats show baseline sensitivity.
- 8d: average coupling is tiny (mean dM +0.042, +4.5%; true brake effect +1.201 → +1.182, −1.5%),
  but there is a real tail: 3% of puzzles lose >25% of the brake's effect. The bottom quartile is
  enriched for sacrifice (77.9% vs 57.4%) and mate (44.0% vs 30.1%) themes, more captures/checks,
  a stronger clean brake (1.12 vs 0.86), and a much larger cost of the cut (dgap −1.49 vs −0.89).
  But dM and the cut's gap cost are almost uncorrelated (r = −0.06), and the gap cost is large at
  *both* ends of dM, small in the middle. King- vs capture-family shares barely differ. This is not
  two mechanisms: the cut has two partially independent consequences (brake change and direct
  decision change), each varying continuously.

## Surprising / doubtful

- M is a *local* readout. ATTN14 raises M by 2.77 when zeroed, yet the gap moves only −0.157 and the
  true brake effect rises only +0.271: the per-unit effects of the neurons change under a large
  intervention. Do not read dM as a global prediction of dgap; the sign across components is
  informative, the scale is not.
- FFN11/12/13 are broad components, but in A their decision effect is largely brake-mediated. Exp 1
  found their ablation damages C and D; 8c shows that in A 93%/84%/186% of their net effect is the
  brake route, while in C the same brake route is offset by a larger direct damage. "Broad" and
  "brake-mediated in A" are both true; the zero-ablation result is the causal test.
- Activation path patching is a good screen for FFN11/12/13 (0.1–0.15 low); it is 2.9x high for
  L12H4 and 6.6x high for ATTN14. The true-effect check was necessary; without it we would have
  concluded that encoder14 attention has a huge brake-mediated effect that is cancelled.
- L12H12 is the clean counterexample: zeroing it costs 0.775 of gap but moves M by +0.023. Its
  decision effect bypasses the brake, consistent with Exp 7's ~8% mediation.
- 8b is a first-order weight argument: LayerNorm and Mish are linearized, promotions are excluded,
  and the rest of FFN14 is ignored. It gets T right (1.05 vs 1.10) but underpredicts other moves to
  t1 by ~40%, so it overstates move specificity.
- 8d's mean dM is *positive* (+4.5%) while Exp 7's raw activation change was −2.4%; the true brake
  effect is −1.5%. Effect weighting changes the average sign, and dM only correlates 0.576 with the
  true per-puzzle change. The quartile comparison is nonetheless validated by the true effect
  (coupled −0.269 vs rest +0.065).
- The Gaussian-mixture BIC prefers 3 components over 2; treat "two mechanisms" as unsupported.
- C remains a weak control (T is strongly #1 there); D was not re-run.

## Suggested next steps

1. The true brake effect (gap with vs without the 30 neurons) is now the validated readout for the
   path question. Extend it from the top 6 to the remaining components and use it for the ranking;
   M is only a screen (it correlates 0.58 with the true per-puzzle change).
2. Ask what FFN11/12/13 actually supply: path-patch their output into the candidate-move token and
   into FFN14 separately, and test whether the brake-specific part survives controlling for their
   generic effect on the policy.
3. Re-examine the coupled tail (bottom quartile) — are these the puzzles where T is the only forcing
   move, and does the cut change the candidate (T's logit) directly rather than the brake?
4. If the GPU frees, repeat with mean ablation for all components and add D positions.
