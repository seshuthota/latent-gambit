# Morning note — Direction 1, Experiments 14–18 (2026-12-07)

## What changed
The Exp 9/10/13 story survives a puzzle-based baseline: the FFN13→brake route at t1, the absence of a
dedicated FFN11/12 brake input, the top-10 driver flip rate and the driver/supporter separation all
hold with puzzle means and five resample seeds. The main new result is about *where* A's extra brake
comes from. It is not mainly encoder14 attention and it is not mainly FFN13: **most of the A−C
brake-effect difference is already in the encoder13 residual at t1 (`x13` at the first-move target
square).** Within that residual FFN13@t1 carries roughly half, encoder13 attention ~15–20%; encoder14
attention at t1 adds about half of the difference (L14H1 and L14H3 ~20% each). The upstream FFN13
lever is **cheaper on normal play** than the FFN14 brake but weaker on puzzles, so it is not a better
frontier point; the value gate still dominates both.

## Earlier claims re-tested (Exp 14)

| claim from Exps 9–13 | verdict | number (D_means → PZ mean / PZ resample range) |
|---|---|---|
| (i) FFN13@t1 drives ~36–40% of the brake | **survives** | A d_brake −0.425 → −0.390 / −0.465…−0.473 (of 1.201); C −0.099 → −0.083 / −0.079…−0.088 |
| (ii) FFN11/12 do not specifically feed the brake (\|d brake\| ≤ 0.17) | **survives** | FFN11 −0.085 → −0.080 / −0.154…−0.161; FFN12 −0.028 → −0.035 / −0.105…−0.120 |
| (iii) top-10 drivers flip ~26% of A, ~0% of C | **survives** | A 26.5% → 24.4% / 24.8–25.2%; C 0.1% → 0.1% / 0.1–0.2% |
| (iv) supporters and drivers are separate (corr ≈ +0.03) | **survives** | A Pearson +0.026, Spearman +0.145 (C +0.189) |

No claim reversed. The largest baseline sensitivity is the *direct* FFN13 dgap (−0.53 → −0.82 A);
the brake route is stable. FFN11's resample pull (−0.16) is real and close to the 0.17 bound, so
"small, not zero" is the honest phrasing.

## Where A's extra brake comes from (Exp 15)
Of the 0.660 A−C brake-effect difference, **55–85% is in `x13` at t1** (matched pairs: 83% A→C / 54%
C→A; mean swaps: 89% / 61%). Inside that residual, **FFN13@t1** carries 38–56% and **encoder13
attention** ~15–20%. **Encoder14 attention at t1** adds **47–52%** (mean swap 28% A→C; matched pairs
52% / 47%), with **L14H1 ~21%** and **L14H3 ~20%** the largest heads. The full FFN14 input (`skip14`)
closes 115–126% A→C and 88–115% C→A. Other squares' actual activations close 85% A→C but −37% C→A, so
they are a context patch, not a stable carrier. First-order decomposition (15a) agrees qualitatively:
the t1 residual is +0.425 of the real +0.580 difference (73%); L14H1+L14H3 add +0.240 (~41%). The
three methods agree on ordering; 15c is the trusted number.

## B and the frontier
**B (n=4,492):** the brake is not weaker (activation 1,485 vs A 1,517; effect +1.246 vs +1.201), but
releasing it flips only 31% of B (A: 55%) and the top-10 drivers 10% (A: 27%). B's look-ahead cut
costs more (−1.23 vs −1.04). B puzzles are lost **earlier**, with less T-support to release at t1.
**Frontier (Exp 17):** FFN13 top-30 gated 89.36% at +0.35 cp/position vs FFN14 top-10 gated 90.49%
at −0.04 cp/position; value-best-of-top-3 remains 95.22% at +0.77 cp. **No Pareto improvement.** The
deployable FFN13 intervention is cheap on normal play (1.8% of D moves changed, −0.11 cp/position for
top-10) but too weak on the 10k puzzle set.

## Prediction (Exp 18)
A logistic model using only L13-time mechanistic quantities (brake activation, FFN13 driver/supporter
sums, L12H12/L13H3 look-ahead) reaches **AUC 0.901** on A/C eval and **0.921** on B vs C eval, versus
**0.718 / 0.735** for board features. The coefficients point the expected way: more brake activation
and more driver activation → forgotten; more supporter activation → solved. Adding final-logit-derived
features raises AUC to 0.941/0.969 but is partly circular and reported separately.

## Failures / caveats / resources
- All model work ran on the GPU (RTX 5060, 8 GB); Stockfish ran on CPU (1,710 evals, 82 s). No OOM, no
  shared-GPU interruption. 14a passed all reference rows (≤0.0005 logits).
- 14b/15b/16b use a PZ-no-B baseline (the pool for 16a must not contain B). Group-mean swaps are
  off-distribution; `closed` can exceed 100% under nonlinear interventions. 15c matched 1,077 of 1,680
  A puzzles (643 exact, 434 piece-relaxed). 15a is first-order and over-predicts the M difference by
  17%. 16b `cp/position` is dominated by a few changed moves and the random-30 controls span −0.31 to
  +0.43.
- New cache files are large: `results/exp14_pz_means.pt` (1.9 GB) and `_noB.pt` (1.3 GB).

## Three most promising next experiments
1. **Split `x13` at t1 into its FFN13 and non-FFN13 parts with matched pairs.** If FFN13 is really
   ~half and encoder13 attention ~20%, the remaining ~30% must be earlier residual content; patch
   x12, FFN12 and the L13 MLP output in the same paired design to localize it.
2. **Test whether the L14H1/L14H3 attention is causal on normal play.** Their t1 attention moves
   between A and C (L14H3: 0.09→0.28 to t1; L14H1: opponent king 0.07→0.24). Patch just those heads
   in the matched pairs and measure the brake effect and Stockfish cost; this is the cleanest
   candidate for a small, deployable lever.
3. **Use the Exp 18 score as a diagnostic on new puzzles.** It predicts A vs C at AUC 0.90 from
   L13-time quantities; check whether it ranks puzzles where the brake is the actual cause (large
   brake effect) versus puzzles lost earlier (B-like), and whether it transfers to other networks.
