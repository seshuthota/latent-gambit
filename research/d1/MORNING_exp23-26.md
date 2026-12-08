# Morning note — Direction 1, Experiments 23–26 (2026-12-07)

## What changed
The x12 carrier is real but not one sublayer: patching x9 at t1 already closes 38% of A's extra brake,
and the share grows to x13 (82%), so this is a cumulative residual effect, not a single late write.
At x12 the direction splits: A→C is mostly FFN12 (26% vs attention 7%); C→A is mostly encoder12
attention (41% vs FFN12 18%). A single direction carries only about two-thirds of the full x13 effect,
but applying α=2·d13 at t1 is a powerful **t1-dependent** intervention (A's final T top-1 0% → 72%,
B 0% → 42%, C stays 100%); it is closer to the FFN13 supporter write than to the paper's steering
vector. The m13/brake signal does **not** improve on wider value search: P2 gains +0.08 pp at
−0.77 cp/position, while value-top-4 gains +0.12 at −0.87 and top-5 +0.28. Brake release + value check
(P4) is the one brake policy that beats value-top-4 (95.44% at −0.64 vs 95.32% at −0.87). Finally, the
brake's overrides are mostly right, but the ones it actually **causes** in puzzles are 80% wrong.

## Experiment 23 — where x12's difference comes from
- Depth profile at t1 (closed A→C / C→A): x9 0.378/0.272, x10 0.336/0.446, x11 0.285/0.494, x12
  0.533/0.511, x13 0.815/0.521. This is cumulative (earlier patches change downstream), not local
  writing.
- At x12: A→C FFN12 0.256, encoder12 attention 0.071; C→A attention 0.410, FFN12 0.184. Combined is
  smaller than the sum (interaction −0.119 / −0.214).
- x12 on all-but-t1 closes **0.879 A→C** but −0.051 C→A; all squares 1.542/0.274. Other squares are a
  large, asymmetric context route.
- Only two L12 heads matter: L12H17 (0.231) and L12H12 (0.205), both C→A.
- FFN12 neurons: top-10/30/100 close 0.13/0.22/0.32 A→C and −0.04/−0.08/−0.07 C→A. Their t1 profiles
  are a mixed "value lands on a contested square" family (check/king, piece value, attacked square).

## Experiment 24 — what the difference is
- Rank-1 d12 closes 0.35/0.32, rank-3 0.33/0.32, full x12 0.53/0.51; d13 rank-1 0.50/0.39, rank-3
  0.56/0.37, full 0.81/0.52. PC1 explains 10% (x12) / 24% (x13) of the paired-difference variance:
  low-ish rank, not rank-1.
- Fixed steering at t1: A d13 α=2 gives T top-1 **71.8%**, d12 **75.6%**; B d13 41.5%, d12 51.2%;
  C stays 100%. Random directions are flat. **This needs t1**, so it is a causal probe, not a play-time
  lever.
- Cosines: d13 vs paper steering −0.20; vs FFN13 supporter write (C−A) **+0.43** and mean C +0.52;
  vs driver write +0.21; vs L12H12/L13H3 writes +0.09/+0.07. Null |cos| mean 0.029. It is not the
  paper's threat direction.
- The projection tracks difficulty: rating −0.36, PV length −0.28, T is a check +0.18, T is a capture
  −0.17.

## Experiment 25 — brake signal vs wider value search
- P0 value-top-3: 95.20% eval (95.22% full 10k reproduced). P1 +m13: 95.28% (7/3). P2 +m13 & brake
  (τ=0.8): 95.28% (4/0) at −0.77 cp/position. P3 top-4: 95.32% (18/12) at −0.87; top-5: 95.48%
  (30/16, not costed). P4 P0 on brake-off: **95.44%** (15/3) at −0.64.
- P2 does not beat P3 top-4 (same solve, slightly cheaper); P1 is worse on cost. P4 does beat P3
  top-4 on both solve and cost, but P4 is the **release** use of the brake, not the m13 candidate
  filter.
- Failure analysis: of 240 P0 failures (5,000 eval), the correct move is m13 in only **35%**, and is
  in the clean top 3 in **74%**. The missing 4.8% is mostly solvable by a wider value search.

## Experiment 26 — two loose ends
- **26b:** only 5.7% of D demotions and 12.2% of puzzle demotions are brake-caused. Brake-caused
  puzzle demotions are **79.5% wrong** (17.9% right), against 10.1% wrong for other demotions. On D
  the split is 17.9% vs 7.8% wrong. This sharpens Exp 22: the brake-effect signal is useful when the
  brake is actually causal.
- **26a (matched b=4 control):** a random head's self-boost (H12) reaches **89.33%** gated, essentially
  H1's 89.31%, but costs **−0.78 cp/position** and gains only 2.7% T top-1 on B, vs H1's +0.28 cp and
  8.2%. H1 opp-king's remaining advantage is normal-play cost and B, not unique A solve. This corrects
  the b=2 control in Exp 20 (which was too weak); it does not rescue the claim that the lever is
  H1-specific.

## Corrections / caveats
- **Exp 13 correction (retained):** the drivers feed the brake (Exp 10 +0.53 versus an average
  position) but do not differ A vs C (Exp 13 brake route −0.024; Exp 21/23 actual patches 2–5%). Both
  statements stand; Exp 21 did not "correct" Exp 13.
- 26a seeds 0 and 2 drew the same head, so only H20 and H12 are distinct; H12 self is one draw.
- Closed fractions overlap and are non-additive (23a combined < sum; x12 all-but-t1 asymmetry).
- All model work on the RTX 5060; Stockfish on CPU. Sanity passed all six reference checks (≤0.0004).
  No failed or skipped runs.

## Three most promising next steps
1. **Treat the d13 direction as a probe, not a play-time lever.** It lifts A/B T top-1 to 72%/42% at
   t1 and is closest to the supporter write. Test whether it predicts which puzzles need the brake or
   look-ahead, and whether a t1-free approximation (e.g. at candidate move targets) retains the gain.
2. **Use brake-caused demotion as the precise diagnostic.** The 12% of puzzle demotions the brake
   causes are 80% wrong; combine this test with the one-ply value check (P4) to target exactly those
   cases, and check the cost on D.
3. **Localize FFN12's A→C share with features rather than more neurons.** Top-100 still only reaches
   32%; the top neurons look like a value-on-contested-square family. Test whether a feature-matched
   set (check/king vs value vs attacked-square) separates better than the attribution ranking.
