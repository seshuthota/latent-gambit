# Two independent internal reviews of PAPER_v1.md v1.7: synthesis (2026-12-14)

Two Opus reviewers (A and B) worked separately and read-only. Each read the paper, traced numbers to the results
files through Appendix A, and reviewed the code. Neither ran any inference.

- **Verdict (both):** major revision, likely to be accepted once the claims are recalibrated. The localisation,
  held-out discipline, six-network replication, gate and reproducibility map were praised by both.
- **Tables that reproduced:** nearly every table cell. Both reviewers verified Tables 1–11 against source (Table 1
  partly; see item 12).
- **Where the problems are:** what the numbers are taken to mean, not the numbers themselves.
- **Fixability:** almost everything below can be fixed with text, or with re-analysis of saved results.

**Legend:**
- **A+B**: found by both reviewers independently.
- **✔ verified**: I re-checked it against the files myself.
- **Fix now**: text or re-analysis of saved files.
- **New exp**: needs new runs (experiments are currently frozen).

---

## Tier 1: found by both reviewers. These change claims in the abstract or the headline story.

### 1. "At chance on hard puzzles" is largely an effect of how the puzzle pool was built (A+B, ✔ verified)

**Where:** abstract, Contribution 3, §6, Table 4, conclusion.

**The pool is labelled by the main network.** Sandmann et al.'s pool (forgotten ∪ solved) was built with
`lc0-original` itself. Table 4's puzzle sample is 27.5% forgotten-set puzzles. Splitting it by source file:

| puzzles | brake AUC (main) | brake AUC (t82-swa) | value AUC (main) |
|---|---|---|---|
| from the solved set | 0.57 | 0.70 | 0.94 |
| from the forgotten set | **0.29** | **0.26** | 0.91 |
| pooled (Table 4) | 0.50 | 0.56 | 0.93 |

I re-ran reviewer A's script on the main network and reproduced 0.497 / 0.931 pooled and 0.287 / 0.570 split. The
t82-swa split is reviewer B's.

**An unselected puzzle result is omitted.** On the 10k set, which is not selected by the network, brake AUC is
**0.68 [0.63, 0.73]** against value 0.90 (`d1/RESULTS.md`, Exp 31 table). The pretrained #900000 has a puzzle AUC
of 0.74.

**Candidate composition.** All 2,534 sound puzzle candidates are solution moves, and all non-solution candidates
fail. So the puzzle AUC measures whether the brake separates the solution from other sacrifices.

**What survives:**
- On puzzles the brake is much weaker than the value head (0.68 vs 0.90 unselected).
- It is inverted on the network's own forgotten puzzles.
- The value head covers this gap.

**What doesn't survive:** "at chance / blind on puzzles at every depth", and the explanation "puzzles are selected
for sacrifices that look unsound yet work". The selection that drives the result is the forgotten/solved labelling
by this network.

**Fix now:**
- Add the split and the 10k-set AUC to §6 or Table 4.
- Rewrite the puzzle claims in the abstract, Contribution 3, §6 and §10.
- Apply the same caveat to the fine-tuning baseline (0.52) and to the T3/BT3/t82 puzzle AUCs, which use the same
  pool.

**New exp (optional):** a puzzle sample that does not depend on the network, for example Lichess puzzles stratified
by rating.

### 2. The Fresh set is also labelled by the main network (B in full, A as M1)

**Where:** §3, abstract, Tables 7 and 9.

- Fresh is about 27% forgotten-set puzzles.
- On Fresh, the main network's plain policy solves 0% of the forgotten-set part and 100% of the solved-set part
  (reviewer B, from `d6/results/d6_2/lc0-original.pkl`; not re-checked by me). Its 73.4% on Fresh is therefore
  fixed by construction.
- So "+12–31 points on fresh hard puzzles" and "95.6% vs 86.7% for MCTS" measure recovery on puzzles selected
  because this network forgets them.
- This is not leakage into the gate (its threshold was chosen elsewhere), but it must be disclosed.
- Cross-network comparisons on Fresh (Table 2: t82's 200 units vs main's 30) are biased toward the main network.

**Fix now:**
- Describe Fresh as a sample of Sandmann et al.'s forgotten ∪ solved sets, labelled by the main network.
- Reconsider calling it "hard".
- Give the 10k set equal weight.
- Optionally, report gate results separately on the forgotten and solved parts.

### 3. False statement: "full-solution and first-move gains agree within 0.3 points" (§8) (A+B, ✔ verified)

- On the 10k set they differ by 1.2–2.3 points; for example the main network gains 7.32 full vs 5.70 first-move.
- The claim holds only on Fresh, and there it holds by construction.
- "So the policy's failure is a first-move failure" doesn't follow.

**Fix now:** restrict the sentence to Fresh and give the 10k difference.

### 4. Wrong explanation of the lower full-solution recovery (§5) (A+B, ✔ data consistent)

- The 49% / 28% rates are attributed to "every later move must survive".
- But first-move recovery on the same 10k population is already only 51.6%; full-solution recovery is 49.3%.
- The drop comes from the change of population, not from later moves.

**Fix now:** attribute the drop to the population (one sentence).

### 5. Errors in the from-scratch run (§7, §9) (A+B, ✔ verified)

- **Wrong range.** The diffuse-veto range "A1 recovery 0.24–0.44" includes #900200, which is 0.12, so it should be
  0.12–0.44. The same error is in `d4/RESULTS.md`.
- **"No brake at initialisation (#900015–#900105)".** These checkpoints come after 0.3–3.4M self-play games, and
  top-30 beats random at #900060 and #900105 (p = 9e-6, 4.5e-4; recovery 0.04 and 0.15 vs 0.00).
- **"Checkpoints 15–50k steps apart" is unsupported.** No step counts are stored. The net-number gaps are 15–64; the
  cumulative games are in `d4_6_table.csv`.
- **Localised brake is weak (A).** After localisation, top-30 recovery is only 0.11–0.21. That is lower than the
  diffuse stage (up to 0.44) and far below mature networks (64–77%). The paper doesn't say so.

**Fix now:**
- Correct the range.
- Rename the first stage "early training: weak or near-absent brake".
- Describe the spacing in self-play games.
- Add the weak-localised-brake caveat.

### 6. "Random units never help" (§5) vs the D7.1 control (A+B, ✔ verified)

- D7.1's random-30 control (units ranked 100 and below) fixes 51 and breaks 5 Fresh-1,500 puzzles at one node:
  +3.1 points, p = 1.2×10⁻¹⁰. It is not reported.
- The sentence itself refers to Table 2's units ranked below 200, so this is a scoping issue, but a sceptical
  reader will find it.

**Fix now:** report the D7.1 control and state the two random pools.

### 7. "Breaks none of 1,891 held-out solved puzzles" rests on a weak control (A+B, ✔ verified)

- Random-30 also breaks 0 of group C, and D1's own notes call C a weak control.
- On the 10k full-solution set the top 30 lose 53 puzzles (334 gained), and break 0.6% of the full-solution set's
  solved puzzles, against 0.3–0.5% for random units.

**Fix now:** put the 10k gained/lost figures next to the bound, or drop the bound from the abstract.

### 8. Table 4 has no policy baseline; outside the main network the brake ≈ the rest of the policy (A+B)

- Brake-free policy AUC on the main network: games 0.73, puzzles 0.89.
- T3: brake 0.78 vs rest of policy 0.75. BT3: 0.75 vs 0.75. Human games: 0.85 vs 0.85.
- t82-swa unfiltered: brake 0.59 vs value 0.68 (B).
- D1's own notes say "Only in [the main network] does the brake clearly beat the rest of the policy".

**Fix now:**
- Add a brake-free-policy column to Table 4.
- Say the main network's brake adds information beyond the rest of the policy, and the other networks' brakes
  largely duplicate it.
- State the candidate filter everywhere: the human-game AUC uses p ≥ 2%, and t82's results depend on the filter.

### 9. "Functionally equivalent" overclaims (A+B)

t82-swa's same-square gain is 0.05 vs 0.32–0.89 elsewhere, it is far less concentrated, and T1-256 breaks 3.3%.

**Fix now:** use "functionally similar".

### 10. Fine-tuning shows the brake can be retrained, not where it comes from (A+B)

- The CCRL-only control also raises puzzle AUC, 0.52 → 0.64.
- The clean policy's puzzle AUC rises too (0.857 → 0.956 at f = 0.1).
- Units are not re-ranked.
- The direct base-rate test (D4.3, self-play sacrifices work 75–81%) is null, and §7 doesn't reconcile it.

**Fix now:**
- Reword to "the brake's calibration is set, and quickly reset, by the training distribution".
- Soften "because that is true of the training data".
- Report the policy and value AUCs per fine-tune from the saved CSVs.

This also weakens the v1.7 roadmap sentence "Contribution 4 explains where it comes from, with fine-tuning as the
main evidence".

### 11. The "matched budget" MCTS comparison: node accounting is unverified (A+B)

- Two nodes jump +13 points over the policy, then 2/4/6/8 nodes plateau.
- A literal "root + 1 playout" should return the policy's top move.
- Lc0 ran with minibatch 32 and default prefetch (32), so nodes may not equal network evaluations.
- Ties in visit count are broken by Q.

**Fix now:** say "Lc0 at N nodes (default settings)", not "matched forward passes", and soften "two nodes of search
add 13 points".

**New exp:** rerun with `--max-prefetch=0` (and minibatch 1), and log nodes and network evaluations. This is cheap:
1,500 puzzles at small node counts.

### 12. Small wrong numbers (✔ verified where marked)

- **Table 1, BT3 same-square gain:** 0.5548 is printed 0.56; should be 0.55 (A).
- **Table 1, t82 column:** gives ranges (1–3%, 3–5%) under a "mean of 3 seeds" header. The means are 2.2% and 4.0–4.1%
  (A+B).
- **§6, T3 value AUC:** 0.6948 is printed 0.70; should be 0.69 (A).
- **Table 3, t82 random range:** −1.4 to +1.5%, not "−1 to 1%" (B).
- **§7 fine-tuning ranges:**
  - moves changed are 28.8–36.6% (paper: 29–36%);
  - game AUC is 0.68–0.76 (paper: 0.69–0.76);
  - "seeds agree within 0.02" fails at f = 0, where the spread is up to 0.04 (B).
- **Abstract and §6, "refuted in 1–2 plies":** J is Stockfish search depth, so say "depth 1–2" (A+B).
- **§9, Elo resolution:** "±15–20 Elo" should be "±13–27" (A).
- **Housekeeping:** `d6/run_d6_3.py` and `d6/RESULTS.md:121` still call t82-swa "Sandmann's exact network".
  Several D1 files call `lc0-original` "T82" (A+B).

---

## Tier 2: found by one reviewer. Verified where marked.

### Method descriptions that don't match the code (B, ✔ verified)

13. **Fine-tuning weighted sacrifice targets 2×.** This is in `d4/run_d4_5.py:6–7`, and `run_d4_5b.py` uses
    `sac_weight`. §7 describes plain policy loss.
    - **Fix now:** disclose it.
    - **New exp (optional):** a rerun with unit weights.
14. **§4 driver result.** The paper says "Zeroing them flips 26.5% of group A". The source (Exp 10) used
    **mean-replacement at t1**, and "flip" means the T−Q gap changes sign. The random-30 baseline (6.4%) is omitted.
    - **Fix now:** correct the wording and add the baseline.

### Statistics and analysis gaps (fix now unless noted)

15. **Paired tests for brake vs value (A).** Paired bootstrap of the difference: J 1–2 [0.17, 0.29]; J 7–16
    [0.11, 0.24]; **J 3–6 [−0.07, +0.22], not significant.** Use paired tests (DeLong or paired bootstrap) for every
    brake-vs-value claim.
16. **Depth gradient against a common reference (B).** Each stratum compares failures against sound moves of the
    same depth. Against *all* sound moves the brake AUC is 0.90 / 0.83 / 0.81, instead of 0.96 / 0.85 / 0.77. The
    "mostly fast refutations" finding survives but is weaker. Report both versions.
17. **"Fail" is not the same as "unsound" (A).** A failure is more than 50 cp worse than best. 32% of failing puzzle
    candidates and 22% of failing game candidates still leave the mover at ≥ 0 cp. Add an absolute-outcome label
    (re-analysis), and avoid "unsound puzzle sacrifices".
18. **Penultimate-readout solve rate differs by network (B).** It is 18.9% (t82) and 24.2% (T1-256) against 67–79%
    for the others, so A1 is a different population per network. State this in Table 1.
19. **Zero-ablation is not a rest state for Mish networks (A).** On t82, zeroing *all* FFN14 units recovers less
    (44%) than the top 30 (64%).
    - **Fix now:** add a caveat.
    - **New exp:** mean-ablation.
20. **§8 "always playing V gives the same puzzle gains" (B).** The gate is significantly below always-V on Fresh for
    T1-512 and T1-256, and above it on the main network's 10k set. The always-V cost is significant for only 3 of 6
    networks, which weakens "the gate avoids that cost".
21. **§7 human comparison (B).** For t82-swa the controlled rating coefficient (−0.04 [−0.059, −0.027]) excludes
    zero, so "disappears under the controls" holds for the main network only.

### Smaller clarity points

22. **§3 brake-score definition** should say that §6/§7 release the brake at the move's target square only (A+B).
23. **Relay heads.** The emergence protocol picks different relay heads for `lc0-original` than §4 does (A).
24. **Look-ahead probe baseline (A+B).** The real floor is the random-init 0.17, not the 0.06 majority baseline.
    The best layer is chosen on the test half.
25. **§4 look-ahead modulation (A).** In solved puzzles look-ahead does modulate the brake (+15% vs +6%, 18%
    mediated). Mention it.
26. **Appendix B (A).** Report both patching directions: C→A is 52% at encoder13, and input planes are −9% C→A.
27. **Table 11 (A).** Up to 7 games per setting were adjudicated by Stockfish; say so.
28. **Gate implementation (A).** Mate and stalemate children are scored by the value head, not by the rules.
    Disclose this.
29. **Elo CI method (B).** It is unstated. With colour-swapped paired starts, a pentanomial model is appropriate.
30. **D5.2 win rates (B).** They are pooled across sources and dominated by puzzles. Stratify by source.
31. **§4 "−2.4%" (B).** It uses summed activation, which Exp 7 calls a poor proxy. Lead with the hold-fixed 8%.
32. **"44 cp" in §8 (B).** It uses group-A units, while Table 11 uses A1 units. Say so.
33. **Related work (A, not checked online).** Consider Stolfo et al. 2024 (confidence-regulation neurons),
    McDougall et al. 2023 (copy suppression) and Schut et al. 2023. Soften "no prior 1-ply check": 1-step value
    look-ahead is classical.
34. **Layout (A).**
    - Table 2's k column is too wide.
    - Table 1 row labels wrap onto three lines.
    - Fig. 6 says "main (lc0-original)".
35. **Clustering (B, no change needed).** Bootstrap over candidates vs over positions gives nearly identical CIs.
    Could be stated.

---

## Things that need new experiments (if the freeze is lifted)

| experiment | addresses | cost |
|---|---|---|
| MCTS rerun with `--max-prefetch=0`, minibatch 1, logged nodes/evals; Q-based final-move selection | 11 | low (Lc0, 1,500 puzzles) |
| Puzzle sample that does not depend on the network (Lichess, rating-stratified): brake/value AUC and gate | 1, 2 | low–medium (inference + Stockfish labels) |
| Gate vs 6-node MCTS in games | 11, §9 limitation | medium |
| Fine-tuning with unit weights; non-puzzle tactical-data control | 10, 13 | medium (GPU training) |
| Mean/resample ablation on Mish networks | 19 | low–medium |
| More from-scratch seeds; controlled "looks like vs leads to" positions | 5, FUTURE_WORK | high |

## Suggested plan

1. **v1.8 recalibration pass, from saved results only:**
   - items 1–10 and 12–14 (the claims and wrong numbers);
   - items 15–18 and 20–21 (statistics), as re-analyses with scripts saved under `research/`;
   - the clarity items as space allows.

   This rewrites the puzzle half of the story (abstract, Contribution 3, §6, §10) but keeps the paper's structure
   and title.
2. **Decide whether to lift the freeze for two cheap runs:** the MCTS accounting rerun (item 11) and a
   network-independent puzzle sample (item 1). Without them, the wording fixes above are the honest fallback.
