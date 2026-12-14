# Audit log for PAPER_v1.md (2026-12-10; v1.1 and v1.2 addenda below)

Scope: the v0.4 draft (`research/paper/PAPER.md`, commit fea825d) was converted into `PAPER_v1.md`. No experiments
were run. Every check below re-read an existing results file or recomputed a figure from a saved CSV or tensor.
Paths are relative to `research/`. Line numbers refer to the files as of this commit.

## 0. Finding outside the seven items: which network did Sandmann et al. analyse?

**This changes the framing of the paper, and the authors must confirm it before submission.**

- v0.4 calls `t82-swa-7464000` "Sandmann et al.'s network" and `lc0-original` "the main network", as if they
  differed (`d6/RESULTS.md:121–123`, D6.3: "All of D1 ran on `lc0-original`, not on the network Sandmann et al.
  used").
- Sandmann et al.'s own code repository says otherwise. `../leela-logit-lens/README.md` (upstream
  `hartigel/leela-logit-lens`, commit e5b4816, not modified locally):
  - line 72: "`lc0-original.onnx` — the network studied by Jenner et al. (2024) … We use `lc0-original.onnx`
    for all experiments";
  - line 74: `768x15x24h-t82-swa-7464000.pb.gz` is "the network Ruoss et al. (2024) … used as the Elo anchor in
    their tournaments; we use it as the anchor in ours";
  - line 92: the forgotten and solved puzzle sets were "built with … `lc0-original.onnx`".
- Independent support: `d1/RESULTS.md:84` (Exp 3a). With the authors' `evaluate_steered`, "clean and steering
  reproduce the paper exactly" on `lc0-original` (88.56% and 92.46%).
- The earlier provenance note (`d4/RESULTS.md:46–57`) was right that the two files differ (ReLU², 5.23M steps
  vs Mish, 7.46M steps). Its inference that t82-swa is the network Sandmann et al. analysed is contradicted by
  their README.
- **What PAPER_v1 does.** It names `lc0-original` as the network analysed by Jenner et al. and Sandmann et al.,
  citing their released code. It describes `t82-swa` as the T82-lineage Lc0 policy network that Ruoss et al. and
  Sandmann et al. use as their Elo anchor. All "Sandmann et al.'s network = t82-swa" wording is removed.
- **Resolved (2026-12-10, from the v5 full text at arxiv.org/html/2508.21380v5).** §2.1: "We analyze the
  T82-768x15x24h transformer model from Leela Chess Zero (Monroe et al., 2026), the network studied by Jenner et
  al. (2024)." §2.3: "We include the Leela policy network from Ruoss et al. (2024) as a fixed anchor." Together with
  their README, this confirms that the analysed network is `lc0-original` and that t82-swa is only the anchor.
  PAPER_v1 §3 cites their §2.1. The D6.3 heading in `d6/RESULTS.md` is wrong on this point; it is left as is,
  because the lab notebook is append-only.

## 1. Phase 1 items

### 1. "Search-free" gate
- The gate scores the policy's top-5 moves by the value head's q = W − L on the position after each move
  (`d6/RESULTS.md:62–64`, D6.2; D5.4 `d5/RESULTS.md:72–90`). That is one policy pass plus up to five child
  evaluations, so up to 6 forward passes and a 1-ply lookahead (`d6/RESULTS.md:181`: "the gate uses up to 6
  forward passes per move").
- PAPER_v1 calls it a "1-ply confidence-gated value check (≤ 6 forward passes)". It describes the D6.4 match as
  "1-ply gate vs 1-pass plain policy, no tree search on either side". It then motivates the matched-budget MCTS
  comparison as the fair-compute test (§8). No "search-free" remains.

### 2. Section 6 strata totals and the puzzle-stratum AUCs
- **Missing candidates.** `d6/RESULTS.md:12–13` defines J as the smallest depth d from which the verdict at every
  depth d…16 agrees with D1's label. J = 17 means the depth-16 verdict disagrees with that label: Stockfish's
  multi-threaded run did not reproduce the reference label at depth 16. `d6/RESULTS.md:40` says "Ninety-eight
  game candidates have J = 17 and fall outside the three bins". `d6/run_d6_3.py:53–54` bins t82-swa the same
  way (J 1–2, 3–6, 7–16).
- **Recomputed from `d6/results/d6_1_depths.csv` (p_off ≥ 5%)** and `d6/results/d6_3_strata.csv`:

  | network, source | all n (fail) | strata sum | excluded (J = 17) |
  |---|---|---|---|
  | lc0-original, games | 1,005 (454) | 907 (411) | 98 (43) |
  | lc0-original, puzzles | 3,107 (573) | 2,978 (505) | 129 (68) |
  | t82-swa, games | 782 (276) | 703 (241) | 79 (35) |
  | t82-swa, puzzles | 2,995 (494) | 2,869 (430) | 126 (64) |

- **Puzzle strata below the pooled AUC.** Recomputed from `d6_1_depths.csv`:

  | stratum | n | fail rate | mean brake, sound | mean brake, unsound | AUC |
  |---|---|---|---|---|---|
  | J 1–2 | 1,572 | 0.227 | 0.507 | 0.466 | 0.481 |
  | J 3–6 | 333 | 0.255 | 0.435 | 0.288 | 0.444 |
  | J 7–16 | 1,073 | 0.059 | 0.344 | 0.254 | 0.443 |
  | J = 17 | 129 | 0.527 | 0.355 | 0.513 | 0.567 |

  The pooled AUC excluding J = 17 is 0.490, higher than every stratum. That is a Simpson-type composition
  effect: shallow puzzles have both higher brake scores and a 4× higher failure rate than deep ones, so pooling
  pairs high-scoring shallow failures with low-scoring deep sound moves. Adding back the 129 J = 17 candidates
  (AUC 0.567) raises it to 0.497. The table footnote in PAPER_v1 §6 states both effects.

### 3. Appendix B "answer-free check"
- Source: `d1/RESULTS.md:1444–1498` (Exp 22). Of 641 puzzle demotions (L13-lens top move m13 ≠ final top move
  mF), Stockfish depth 16 prefers the **final move mF (the override)** by ≥ 30 cp in 77.7%, and the **overturned
  lens move m13** by ≥ 30 cp in 18.6% (3.7% equal). In CCRL: 46.2% override better, 8.4% overturned better,
  45.5% equal (n = 2,546 demotions of 6,000 positions).
- Note: a "demotion" is any change made by the whole last block (attention + FFN), not by the brake alone.
- PAPER_v1 Appendix B states that the 78% is agreement with the override, gives the 30 cp band and the
  "equal" share, and notes that demotions come from the whole last block.

### 4. CCRL sample sizes and cost wording
| measurement | n CCRL positions | source |
|---|---|---|
| gate cost, five networks | 3,000 (D5 set, seed 21; asserted identical by FEN) | `d6/RESULTS.md:73–77`; `d5/RESULTS.md:74–75` |
| gate cost, t82-swa | the same 3,000 | `d6/RESULTS.md:154`; `d6/results/d6_3/sf_ccrl.pkl` |
| brake-off move quality (≈ 50 cp) | 6,000 | `d1/RESULTS.md:98–110` (Exp 3b) |
| brake-off moves changed, main net | 1,500 held-out | `d1/RESULTS.md:47–51` (Exp 2) |
| cross-network moves changed | 2,000 | `d1/RESULTS.md:1845` (Exp 30) |
| k-sweep moves changed | 1,000 (D5.4 CCRL positions) | `d7/run_d7_3_batch.py:8` |
| fine-tuning cost | 2,000 (6,000 sampled, seed 0, shuffled, items 3,000–4,999) | `d4/run_d4_5b.py:34–35`; note `d4/RESULTS.md:326` wrongly says "20k" |
- Wording changed: no gate cost is statistically different from zero. All six 95% CIs include 0 (−1.5 to +1.5
  cp per position), which is consistent with the positive Elo in the 400-game matches. "No measurable cost" and
  "indistinguishable from zero" are removed.

### 5. Random-30 baseline: Section 4 (~2%) vs Section 5 (9%)
- Section 4: Exp 2 on group A (Sandmann et al.'s full-solution forgotten set, correct move top-1 after encoder13;
  held-out half n = 1,891). Random-30 A flip = 2.1%, 1.5%, 1.4% for seeds 0–2 (`d1/results/exp2_topk.csv`, rows
  random0–2, k = 30).
- Section 5: Exp 30 on A1 (first-move definition on the 12,000-puzzle candidate sample, eval half n = 699).
  Random-30 = 18.0%, 4.0%, 6.2% for seeds 0–2, mean 9.4% (`d1/results/exp30_topk_lc0-original.csv`, rows
  random0–2, k = 30; summary in `d1/results/exp30_summary.csv`, flip_rand30 = 0.0939).
- Reason: different populations and definitions (A vs A1). The A1 baseline also varies a lot by seed (4–18%).
  PAPER_v1 §5 adds a parenthetical.
- Related correction: v0.4 said "the top 30 hold 41% of the attribution" for the Exp 2 ranking. Recomputed from
  `d1/results/exp2_attr.pt` (group A, selection half): top 10/30/100 = 22.2% / **40.4%** / 70.9% of positive
  attribution, matching `d1/RESULTS.md:57–58` ("22% / 40% / 71%"). The 41% (41.4%) comes from the Exp 30 A1
  ranking (`d1/results/exp30_rank_lc0-original.pt`; also `attr_share` = 0.41 in `d7/results/d7_3_ksweep.csv`).
  PAPER_v1 uses 40% for the Exp 2 result and 41% only where the A1 ranking is meant.

### 6. Dataset subsets
- **1,500-puzzle subset.** `d7/run_d7_1_search.py:150–154`: `rng = np.random.default_rng(0)`, 1,500 fresh ids
  drawn without replacement from the 5,000 fresh puzzles (and 1,000 from the 10k set). The matched-budget MCTS
  comparison and the k-sweep reuse it (`d7/run_d7_3_batch.py`, `base_subset`). The policy is 72.7% on this
  subset (Lc0 engine, 1 node, full line) against 73.4% on all 5,000 fresh puzzles (python forward,
  `d6/RESULTS.md:84`). PAPER_v1 §8 says so.
- **test90 final solve, 0.37 vs 0.40.** Both are first-move solve rates on puzzles from Sandmann et al.'s
  forgotten ∪ solved pool, but on different samples:
  - 0.40 (0.396): the 12,000-puzzle candidate sample of the cross-network protocol (`d4/results/d4_6_table.csv`,
    `solve1` for #900434). The D4.6 gate's 2,000-puzzle sample gives 0.399 (`d4/RESULTS.md:346`).
  - 0.37 (0.366): the look-ahead emergence set, the first 4,000 puzzles of the shuffled pool (seed 0) with a
    solution of ≥ 4 plies and distinct first and third target squares (`d7/run_d7_3_batch.py:155–170`;
    `d7/logs/d7_3.log`: "E: 4000 puzzles, 2002 in the odd (test) half").
  - PAPER_v1 names both sets where the numbers appear.

### 7. Last-block skip connection
- Source: `d1/RESULTS.md:27–31` (Exp 1, finding 1). Scaling the residual term of the last block's FFN skip by
  0, 0.5 or 2 changes the top move on ≤ 0.2% of groups A, C and D. FFN14's mean CCRL output has norm about 6,900
  per square, against about 8 for the scaled residual. Zeroing FFN14 equals reading out after the last attention
  sublayer (99.3% agreement with the lens on A).
- PAPER_v1 §3 uses these numbers.

## 2. Phase 2 checks
- **k-sweep and activation function.** Squared ReLU for lc0-original and Mish for t82-swa: `d4/RESULTS.md:48–50`.
  Written as a hypothesis. **Caveat added:** the activation function is not the only difference. The two
  networks also differ in training lineage and step count. Activations from `d1/results/exp30_info_*.json`
  (`hidden` module name): lc0-original, T1-512x15x8h and T1-256x10 use squared ReLU; BT3-768x15x24h and
  T3-512x15x16h use Mish. **The cross-network data only weakly support the hypothesis.** The two Mish networks
  reach 72% and 77% A1 recovery with 30 units, as high as the squared-ReLU ones. Their top-30 attribution shares
  (0.37, 0.37) sit at the low end of the squared-ReLU range (0.37–0.45). The k-sweep was run only on lc0-original
  and t82-swa. PAPER_v1 states the hypothesis together with this counter-evidence.
- **test90 sequence: corrections to the numbers suggested in the task.**
  - The relay Δgap goes −0.126 (#900285), −0.734 (#900320), −0.799 (#900370), −0.667 (#900434). The
    "−0.13 → −0.80" step spans #900285 to #900370, not to #900320.
  - Solve on the emergence set goes 0.142 (#900285), 0.241 (#900320), 0.366 (#900434).
  - Localisation is gradual at #900225 (t1 enrichment 1.11 → 1.54, z_sac 0.57 → 0.75; `d4/results/d4_6_table.csv`).
    Most of it, 1.54 → 3.33, happens at #900255, the same checkpoint as the probe jump. PAPER_v1 says
    localisation *begins* before the probe rises and *completes* with it.
  - An additional fact from `d4/RESULTS.md:395–397` is now stated: the localised brake's game AUC falls to
    0.49–0.58, so in this run the localised brake is not yet an accurate game prior.

## 3. Abstract numbers against the body

| abstract claim | body / source | status |
|---|---|---|
| 30 of 1,024 units, 40% of positive attribution | §4; `d1/RESULTS.md:57` (40%), recomputed 40.4% | corrected from 41% |
| recover 75% of held-out forgotten moves, break 0 solved | §4; Exp 2 top 30: A 0.745, C break 0 | ok |
| ~91% of the effect at the target square | §5 table; `exp30_summary.csv` t1_share 0.908 | ok |
| 64–77% in five other networks | §5 table: BT3 72, T3 77, T1-512 75, T1-256 71, t82-swa 64 | ok |
| AUC 0.96 / 0.77, value 0.73 / 0.60 | §6 table; `d6/RESULTS.md:24–27` | ok |
| suppressed moves are rare in human play (−0.25) | §7; `d7/RESULTS.md` D7.2 T4 controlled −0.25 | ok |
| puzzle AUC 0.52 → 0.93 with 10% puzzle data | §7; `d4/RESULTS.md:292–294` (0.517 → 0.929) | ok |
| veto forms before look-ahead | §7 table; `d7/results/d7_3_emerge.csv` | ok |
| +5–11 pts on 10k, +12–31 on fresh, six networks | §8 table; `d6/RESULTS.md:86–90`, D6.3 (+7.5 / +20.7) | ok (11.7 rounds to 12) |
| 95.6% vs 86.7% for 6-node MCTS | §8; `d7/results/d7_3_six.csv`, `d7/RESULTS.md` D7.3 S | ok |
| +97 [72, 123] and +70 [47, 92] Elo | §8; `d6/RESULTS.md:172–173` | ok |
| gate changes 8.7–13.4% of moves | §8 table | corrected: v0.4 said "9–13%", but t82-swa is 8.7% |
| search: forgotten puzzles solved by 64 nodes | §8; `d7/results/d7_1_recovery.csv` | **narrowed**: 100% of brake-forgotten fresh-subset puzzles (239 main, 98 t82-swa) at 64 nodes; on the 10k subset 98.8% (334/338) and 99.5% (191/192) |
| Elo bound under search | §8; `d7/results/d7_1_elo.csv` | **narrowed**: v0.4 said "within about ±15 Elo at 32–256 nodes", but the 32-node CIs reach +30 and +23. PAPER_v1 says no search setting differs significantly from zero, and at 256 nodes the CIs span −16 to +22 Elo |

Body numbers carried over unchanged from v0.4 (D2, D3, D5, D6.5, D6.6, D4.1–D4.4, Exps 6, 7, 10–27) were not
all re-derived. Spot checks against `d1/RESULTS.md` (Exps 1, 2, 3, 6, 7, 22, 30), `d5/RESULTS.md` (D5.1, D5.3),
`d4/RESULTS.md` (D4.5b, D4.6) and `d6/RESULTS.md` (D6.1–D6.4) all matched.

New facts from the audit, now in PAPER_v1:
- Fine-tuning changes 29–36% of CCRL top moves at every dose, including the CCRL-only control. Game AUC falls
  from 0.83 to 0.73–0.76 for every fine-tune, the CCRL-only one included (`d4/RESULTS.md:290–294`).

## 4. Figures (regenerated 2026-12-10)

All seven figures are now built by one script, `paper/make_figs.py`, from saved results files only (sources
listed in its docstring); no model is run. The v0.4 copies are kept in `paper/archive/figs_v0.4/`.

| figure | change |
|---|---|
| `f1_topk` | "Exp 2" title removed; "override neurons" → "brake units"; "paper steering" → "Sandmann et al. steering"; groups described in words |
| `f2_squares` | "Exp 6" title removed; Q rows relabelled "network's chosen move" (Q is not always quiet); x axis names the network |
| `f3_depth` | counts print as integers; panel titles name the source; value-head CIs drawn |
| `f4_dose` | "20k FT set" / "6k" jargon replaced; legend "before fine-tuning" |
| `f5_scratch` | "Exp 31b", "run3_900434", "A1", "FFN14" removed from panel titles |
| `f6_gate` | **t82-swa added (six networks)**; lowercase names fixed; "ten" → "10k set" |
| `f7_emerge` | script moved from the scratchpad into `make_figs.py`; British spelling to match the text |

Checked visually after regeneration. The numbers plotted are unchanged: the same CSVs, and only the labels
differ. The one exception is f6, which adds the t82-swa bars from `d6/results/d6_3_rules.csv` (P and
gate_5_0.05: 10k 0.8848 → 0.9597, fresh 0.755 → 0.9618; cost +0.06 [−1.53, 1.85]; V_5 +3.82 [1.33, 6.45]).

## 5. References and prior-work overlap (updated 2026-12-10)

Every reference was checked against its arXiv abstract page or, for venues, against Sandmann et al.'s verified
bibliography (v5 HTML). The details:
- **Venues taken from Sandmann et al.'s bibliography:** Jenner et al. (NeurIPS 2024), Cruz (TMLR 2025), Lad et al.
  (NeurIPS 2025), Ruoss et al. (NeurIPS 2024; arXiv 2402.04494 is the same paper, retitled "Amortized Planning
  with Large-Scale Transformers: A Case Study on Chess"), McGrath et al. (PNAS 119(47), 2022).
- **Authors from arXiv pages:** Lin et al. (10 authors), Gurnee et al. (8), Karvonen et al. (9), Poupart, Monroe &
  Chalmers, Litman, and Jiao, Eilender, Tang & Anderson ("Playing Dumb").
- **Maia:** McIlroy-Young, Sen, Kleinberg & Anderson, KDD 2020, doi 10.1145/3394486.3403219 (arXiv 2006.01855).
- **Gurnee et al.:** cited as arXiv only. LITREVIEW's "TMLR 2024" was not confirmed.
- **Karvonen et al.:** cited as arXiv only.
- **Monroe & Chalmers:** cited by its arXiv version. Sandmann et al. cite a five-author ICLR 2026 "Chessformer"
  paper (Monroe, Eilender, Chalmers, Tang, Anderson). It is likely the published version, but this is not verified.

**Overlap with Sandmann et al. v5, read in full.** Each overlap is now credited in PAPER_v1 §1, §2, §8 and §10:
- forgotten puzzles are sacrifice-heavy (87.3% within their forgotten set; 57% vs 26% in the general set);
- the value head prefers the correct move in 97.0% of forgotten puzzles (their Appendix M). Our 97% is a different
  quantity: V's win rate in decided top-5 disagreements on puzzles;
- §3.4: their training target puts 93.1% on the solution, and given enough search the engine recovers forgotten
  puzzles, at greater cost than a penultimate-layer policy. Our search section is presented as the brake-specific
  version of this;
- their Impact section's "capabilities present in internal computations but not reflected in behavior". Our
  Discussion now builds on it explicitly;
- their stated limitations, quoted verbatim in §1: "we do not provide a precise mechanistic description of how
  these priors are implemented"; causal analyses on a single network;
- steering: 92.4 ± 0.2% cross-validated; 519 gained / 129 lost at α = −0.5, the same as our reproduction.

**Lin et al. (2604.10158), introduction and §2 read.** The paper states "individual neurons are uninterpretable".
It studies an Lc0 BT4 network, not ours. Its case study attributes one ambiguous position to "over-evaluation of
defensive dependencies", which is related to our prior, and it is now cited that way. We found no claim of a
last-layer brake-like feature. Their later sections (pathway metrics, appendices) were not read.

**Litman (2609.23917) and Jiao et al. (2611.03439):** abstracts read. They are cited only for what their
abstracts state.

## 6. Open [TODO] markers in PAPER_v1.md

None remain. Residual risks for the authors:
- Lin et al.'s later sections are unread.
- Gurnee et al. and Karvonen et al. may have published venues.
- Whether to cite the Chessformer ICLR 2026 version instead of the arXiv version.

## 7. Length and form
- Abstract: one paragraph, 262 words. Its first claim ("the network Sandmann et al. analysed") depends on item §0.
- Main text (Abstract through §10): about 6,100 words of prose, plus about 1,600 words in tables and figure
  captions.
- Appendix F (Corrections) and the version changelogs are removed. Appendix G (pointer to LITREVIEW) is replaced
  by the References section.
- Internal experiment ids appear only in Appendix A.
- `PAPER.md` (v0.4) is unchanged. `PAPER_v1.html` and `PAPER_v1.pdf` were built with a copy of `build_pdf.py`
  pointed at `PAPER_v1.md` (17 pages, all seven figures render).

---

# v1.1 Patch Log (2026-12-10)

Pre-LaTeX patch pass. No new inference, training, Stockfish or Lc0 runs. Every number below was read or
recomputed from saved CSVs, logs and pickles. One new analysis script, `d7/analyze_d7_3_mate.py`, rescores the
saved D7.3 per-move records (parts S and K) under the any-mate rule that D7.1 already used. It writes
`d7/results/d7_3_six_mate.csv` (with 95% bootstrap CIs: `default_rng(0)`, 2,000 resamples, the same as
`run_d7_3_batch.part_s`) and `d7/results/d7_3_ksweep_mate.csv`. Only Figure 3 was regenerated.

## P1. Phase 1 verifications

### 1. Value-score sign
- `d1/run_exp31b.py:42–43` and `d4/run_d4_1.py:146–157`: `vq = wdl[:, 2] − wdl[:, 0]` of the child position.
  The child's WDL is from the opponent's side, so vq = L − W (opponent) = W − L for the mover, i.e. vq = q(m) =
  −q_after(m). The AUCs use score `−vq` with label fail = 1 (`d6/analyze_d6_1.py:46`), so a higher score means a
  worse move for the mover. The sign is correct.
- The gate (`d6/run_d6_2.py`, `rule_move_idx`; `d5/run_d5_4.py`, `q_V − q_P`) compares the mover's q. Correct.
- Readout note: Exp 31b computed vq with a double-softmax forward (`run_exp4.forward`). AUCs recomputed with the
  corrected readout are identical to three decimals (main network: games 0.630, strata 0.734 / 0.772 / 0.599;
  puzzles 0.931, strata 0.989 / 0.974 / 0.845).
- **Paper change (§3):** q_after(m), q(m) = −q_after(m) (mover's expected outcome, used by the gate) and the
  value failure score −q(m) are now defined separately. §8 points back to the definition.

### 2. t82-swa 97 / 6 (k-sweep) vs 98 / 5 (brake-off search table)
- Per puzzle, the D7.1 one-node records (`d7/results/d7_1/a1_t82-swa-7464000_{orig,brakeoff}.csv`) and the D7.3
  k-sweep top-30 records give identical exact-move results (97 / 6 under the exact-solution rule).
- The difference was the scoring rule. D7.1 was analysed with `analyze_d7_1.mate_fix`, which also accepts any
  move that delivers mate. The gate/policy scorer (`run_d6_2.analyse`) does the same. D7.3's `S1.solved` (parts
  S and K) counted the exact solution move only. On t82-swa one puzzle has an alternative mating move.
- **Resolution:** parts S and K were rescored with `mate_fix`, so every Fresh-1,500 number in §5 and §8 now uses
  one rule (solution move or mate).
  - **Table 2 (k-sweep), main network:** top 30 +15.9 (239 / 0), top 60 +19.9 (301 / 2), top 100 +21.4 (324 / 3)
    are unchanged; top 200 is +22.3 (341 / 6) → +22.5 (343 / 5). Random 30 is +0.1 (3 / 2) and random 200 is
    −9.9 (2 / 150; the text said 151 broken, now 150).
  - **Table 2, t82-swa:** top 30 +6.1 (97 / 6) → +6.2 (98 / 5); top 60 +10.4 (162 / 6) → +10.5 (163 / 5); top 100
    +11.2 (190 / 22) → +11.3 (191 / 21); top 200 +14.4 (232 / 16) → +14.5 (233 / 15). Random 30 and random 200
    are unchanged (−0.7, −7.8).
  - **Table 9 (matched MCTS), main network:** unchanged. MCTS 6 86.7% [84.9, 88.5]; gate 95.6% [94.5, 96.6];
    145 vs 11 (p = 5.5×10⁻³¹); vs MCTS 16: 71 vs 15 (p = 7.1×10⁻¹⁰).
  - **Table 9, t82-swa:**
    - MCTS 2 / 4 / 6 / 8 / 16: 85.7 / 85.7 / 85.8 / 87.0 / 91.5 → 85.9 / 85.9 / 86.0 / 87.2 / 91.8.
    - MCTS 6 CI: [83.9, 87.6] → [84.1, 87.7].
    - Gate: 96.1% [95.1, 97.0], unchanged.
    - Gate vs MCTS 6: 162 vs 8 (p ≈ 2×10⁻³⁸) → 159 vs 8 (p = 1.4×10⁻³⁷).
    - Gate vs MCTS 16: 82 vs 14 → 78 vs 14 (p = 6.2×10⁻¹²).
    - t82-swa's 16-node rate now matches Table 10's original-network 91.8%.
  - CCRL "moves changed" columns are unaffected (no puzzle scoring involved).

### 3. Game AUC of the diffuse veto (test90), per checkpoint
- `d4/results/d4_6_auc.csv` (src = game, brake AUC on all 1,424 game candidates): #900135 0.49, #900150 0.67,
  #900165 0.72, #900180 0.69, #900200 0.64. The localised stage (#900225–#900434) gives 0.50, 0.49, 0.54, 0.57
  (0.575), 0.56, 0.54.
- v1 said "game AUC 0.67–0.72" for #900135–#900200 and "0.49–0.58" for the localised brake. Both were wrong.
- **Paper change (§7):** "from #900150 on (game AUC 0.64–0.72, after 0.49 at #900135)", and "0.49–0.57".

### 4. The "10k subset"
- `d7/run_d7_1_search.py:150–154`: in the same `np.random.default_rng(0)` call that draws Fresh-1,500, 1,000 ids
  are drawn without replacement from the 10k set. On it the brake-forgotten counts are 338 (main) and 192
  (t82-swa), the denominators of §8's "334 of 338" and "191 of 192".
- **Paper change (§3):** defined together with Fresh-1,500.

### 5. Puzzle AUC 0.52 (fine-tuning) vs 0.50 (Table 4)
- 0.52 is `d4/results/d4_5b_auc.csv`, row base / hardpuzzle / brake = 0.517 [0.492, 0.540]. It is computed by
  `d4/analyze_d4_5b.py:36–41` on **all** rows of `d4/results/d4_5b/d4_2/base.csv` (3,383 puzzle candidates, the
  ~2% candidate floor of `run_d4_1`), with **no** p ≥ 5% filter. Every fine-tuned run is scored the same way, so
  the 0.52 → 0.93 comparison is like for like.
- 0.50 (0.497) is D6.1's main analysis (`d6/analyze_d6_1.py:32`: `lp_off ≥ log 0.05`, n = 3,107).
- Cross-check: the original D4.2 file gives 0.535 unfiltered and 0.497 filtered. The difference from 0.517 was
  traced in v1.2 (see P6): different brake-unit sets, not a different pass.
- **Paper change (§7):** v1.1 added a parenthesis on the filter. v1.2 replaced it with a fuller statement (P6).

### 6. Is the 12k sample disjoint from Fresh? (**v1 definition of Fresh was wrong**)
- 12k sample: `d1/run_exp30.py:146–173`, `pool.sample(12000, random_state=0)`, where pool = Sandmann et al.'s
  forgotten ∪ solved files (32,249 unique puzzles).
- The paper's Fresh set is D5.4's (`d5/run_d5_4.py:64–70`; reused by D6.2, D6.3 and D7):
  `pool[~PuzzleId.isin(census ∪ 10k)].sample(5000, random_state=5)`, where census = the 10,000 hard-pool puzzles
  of D5.1 (the disagreement analysis that set the gate threshold). Median rating 1,527.
- v1 described Fresh as "seed 1 … median rating 1,593". That is Exp 29's fresh sample (`d1/run_exp29.py:18–27`:
  `unfiltered_puzzles.pkl` with histories, not in the 10k set, seed 1), which is used only in Appendix B.
- Overlaps: Fresh ∩ 12k sample = 1,800; Fresh ∩ 10k = 0.
- **Consequence: selection leakage check.** The brake units were ranked on the A1 selection half of the 12k
  sample (`run_exp30.py`: `rng = default_rng(0); pa = rng.permutation(A); A_sel = pa[:len(A)//2]`).
  - Main network: 30 Fresh-1,500 puzzles lie in its A1 selection half (698 puzzles); 22 of the 239 puzzles fixed
    at one node are among them. Excluding the 30 (n = 1,470), any-mate rule: 74.15% → 88.91%, +14.8 points, 217
    fixed / 0 broken (vs +15.9, 239 / 0 on all 1,500).
  - t82-swa: 5 Fresh-1,500 puzzles lie in its A1 selection half (89); 2 of the fixed are among them. Excluding
    them (n = 1,495): 75.05% → 81.14%, +6.1, 96 fixed / 5 broken (vs +6.2, 98 / 5).
  - The gate (Table 7) is unaffected. Its threshold was chosen on the census, which Fresh excludes, and it uses
    no brake units.
- **Paper changes:** §3 now defines the hard pool, the 12k sample, Fresh (seed 5, median 1,527, the exclusion
  rule, overlap 1,800 with the 12k sample, disjoint from the 10k set), Fresh-1,500 and the 10k subset, and flags
  the selection overlap. §5 reports the excluded-overlap gains. Appendix B names Exp 29's sample as a separate
  set.

### 7. Appendix B: 0.1–0.3 cp vs 4.3 cp
- 0.1–0.3 cp is **incremental**: the cost of brake release over the plain value check at the same k (Exp 29b,
  `d1/RESULTS.md:1940–1953`; 3,000 CCRL positions). That table reports eval change, so negative = worse: value
  top-k vs P4 top-k = −0.64 / −0.92, −1.14 / −1.47, −2.03 / −2.14.
- 4.3 cp is **total**: P4 (brake release + value check over the top five) against the plain policy (D5.4,
  `d5/RESULTS.md:79–84`; 3,000 CCRL positions, seed 21), with always-V at 3.82 and the gate at −0.24.
- **Additional error found:** v1 said P4 reaches "97.6% first-move on the 10k set". D5.4 gives 0.976 on Fresh
  and 0.973 on the 10k set.
- **Paper change:** Appendix B separates incremental and total cost in two labelled bullets, states that Exp 29's
  sample is separate from Fresh, and corrects 97.6% to "on Fresh (97.3% on the 10k set)".

### 8. Citation metadata
Checked against the arXiv abstract pages (fetched earlier in this session); the reference list matches:
- Sandmann, E., Lapuschkin, S., Samek, W., arXiv:2508.21380, v5 (2026-11-03). The year in the list (2025) is that
  of v1.
- Lin, R., Jin, Z., Zhou, G., Ge, X., Shu, W., Wu, J., Wang, J., He, Z., Zhang, J., Qiu, X., arXiv:2604.10158
  (2026-04-11).
- Litman, D., arXiv:2609.23917 (2026-09-20).
- Jiao, D., Eilender, G., Tang, Z., Anderson, A., arXiv:2611.03439 (2026-11-02).
- `research/LITREVIEW` lacks Jiao et al.'s author list and Litman's first initial. The arXiv pages are the source
  used.

## P2. Figure 3
- `make_figs.py` f3: x-label "refuted at depth 1–2" → "depth 1–2" on both panels. Regenerated with
  `m.f3_depth()` only. No other figure was touched. Checked visually: the labels read "depth 1–2 / 3–6 / 7–16" with
  n (fail) below.

## P3. Text edits in PAPER_v1.md
- **Abstract:** "…recovers 75% of held-out forgotten moves and breaks no solved puzzle; these units act almost
  entirely on…". The final sentence attributes the numbers: "86.7% for 6-node MCTS (main network)", "+97 Elo (main
  network) and +70 Elo (t82-swa)". The abstract is now 273 words.
- **§1:**
  - Contribution 1: "the main network, the one Sandmann et al. analysed".
  - Contribution 5: always consulting the value head changes 35–40% of normal moves at 0.7–4.5 cp per position;
    the margin gate avoids that cost and transfers to six networks.
- **§3:** q notation (P1.1); puzzle-set definitions and selection overlap (P1.4, P1.6).
- **§5:**
  - Table 2 uses the any-mate rule (P1.2).
  - "+14.4" → "+14.5" and "151" → "150".
  - New paragraph on the selection overlap (P1.6).
  - Bridge sentence after Table 3: its 9.2% and −0.98 differ from §4's 26.5% and −1.04 because the protocol
    selects drivers by gradient on the A1 selection half and evaluates on held-out first-move A1, not on group A.
- **§6:** row label "games, J 1–2 (decided at depth 1–2)".
- **§7:** 0.52 vs 0.50 parenthesis (P1.5); veto and localised game-AUC ranges (P1.3).
- **§8:** pointer to the q definition; any-mate note; Table 9 t82-swa row and McNemar counts (P1.2).
- **§10:** "The training data set it" → "The training distribution sets it".
- **Appendix A:** Table 2 and Table 9 rows point to `analyze_d7_3_mate.py` and the `_mate.csv` files.
- **Appendix B:** incremental vs total cost, sample identity, 97.6% fix (P1.7).

## P4. Table numbering (main text in order of appearance; all captions added or renumbered)

| new | content | v1 label |
|---|---|---|
| Table 1 | cross-network brake (§5) | unnumbered |
| Table 2 | top-k vs random-k sweep (§5) | unnumbered |
| Table 3 | drivers and look-ahead, both networks (§5) | unnumbered |
| Table 4 | AUC by judgement depth (§6) | Table 1 |
| Table 5 | brake pressure vs Maia (§7) | Table 2 |
| Table 6 | test90 brake stage and look-ahead (§7) | Table 3 |
| Table 7 | gate on six networks (§8) | Table 4 |
| Table 8 | gate vs policy games (§8) | unnumbered |
| Table 9 | gate vs MCTS at matched budget (§8) | unnumbered |
| Table 10 | search on brake-off weights (§8) | unnumbered |
| Table 11 | brake-off vs original games (§8) | unnumbered |
| Table A1 | reproducibility map (App. A) | unnumbered |

In-text references updated: "Table 1 reports" → "Table 4 reports"; "the cross-network table" → "Table 1"; §7's
filter reference points to Table 4; Appendix A's section column uses the new numbers.

## P5. Build
`PAPER_v1.html` and `PAPER_v1.pdf` were rebuilt with the same copy of `build_pdf.py` used for v1. `PAPER.md`
(v0.4), REVIEW_BRIEF, the explainer and the site are unchanged. Nothing was pushed.


# v1.2 addendum (2026-12-10): open item from v1.1 closed

## P6. Base puzzle AUC 0.517 (D4.5b) vs 0.535 (D4.2 check): different unit sets
- **Cause.** Both files come from the same function (`d4/run_d4_1.py: step_31b`), on the same network
  (`lc0-original.onnx`) and the same 4,807 candidate rows. They differ only in which 30 units are zeroed:
  - `d4/run_d4_2_check.py` → `d4/results/d4_2/lc0-original_d1brake.csv` uses the group-A ranking
    (`d1/results/exp2_attr.pt`, `rank_A[:30]`). This is the brake of §4, and of Exp 31b / D6.1 (Table 4).
  - `d4/run_d4_5b.py:29` → `d4/results/d4_5b/d4_2/base.csv` uses the cross-network A1 ranking
    (`d1/results/exp30_rank_lc0-original.pt`, `rank[:30]`).
  - The two top-30 sets share 29 units (unit 282 only in group A; unit 458 only in A1).
- **Evidence (row-wise comparison of the two saved CSVs).** Same `uci` in every row. `lp_clean` and `vq` agree
  exactly (max |Δ| = 0.0). Only `lp_off` differs (max |Δ| = 0.50), i.e. only the brake-off pass. No inference was
  re-run.
- **Full grid (main network, brake AUC):**

  | unit set | game, all (n = 1,424) | game, p ≥ 5% | puzzles, all (n = 3,383) | puzzles, p ≥ 5% |
  |---|---|---|---|---|
  | group A (§4; Table 4) | 0.826 | **0.833** (n = 1,005) | 0.535 | **0.497** (n = 3,107) |
  | A1 (cross-network; fine-tuning) | **0.828** | 0.828 (n = 964) | **0.517** | 0.478 (n = 3,095) |

  Bold marks what the paper quotes. The puzzle AUC is at chance (0.48–0.54) in every cell.
- **Which unit set each result uses** (code inspection):
  - Group A: §4; Table 4's main-network columns (`d1/run_exp31.py:84`, `run_exp31b.py:49`; D6.1 reads
    `exp31b_moves.csv`).
  - A1: Table 1 (Exp 30), Table 3 (`d6/run_d6_5_mech.py:46`), Table 2 and Tables 10–11 (`d7/brake_net.py:25`),
    Table 5 (`d7/run_d7_2_human.py` via `brake_net`), fine-tuning and Fig. 4 (`d4/run_d4_5b.py:29`,
    `run_d4_5.py:172`). t82-swa and the other networks have only the A1 ranking; test90 ranks per checkpoint.
- **Wording defects found and fixed.**
  - v1 / v1.1 said fine-tuning recalibrates "the same units" and "the same 30 units" as §4. They are the A1
    set, which shares 29 of 30.
  - `d4/RESULTS.md` calls the A1 set "D1 brake units" in the D4.5 / D4.5b tables. That file is unchanged
    (experiment record); this log is the correction.
  - The v1.1 report to the user said "neither figure appears in the paper". That was wrong: 0.517 appears,
    rounded to 0.52, in the abstract and §7.
- **Paper changes (v1.2):**
  - §3: new "Brake units" paragraph naming the two rankings, where each is used, and the 29/30 overlap.
  - Abstract: "the same units' puzzle AUC" → "the brake units' puzzle AUC".
  - §7: fine-tuning tracks "the 30 brake units of the A1 ranking (Section 3)". The v1.1 parenthesis is replaced
    by a statement that these AUCs use all candidates without the 5% filter, that Table 4's 0.50 uses the filter
    and the group-A ranking, and that the base puzzle AUC is 0.48–0.54 across both choices.
  - No other number in the paper changes.
- PDF and HTML rebuilt. Nothing pushed.

# v1.3 addendum (2026-12-10): external review of v1.2

## P7. "10k subset" vs 338 / 192 brake-forgotten (reviewer: arithmetically impossible): **confirmed, fixed**
- `d7/run_d7_1_search.py:150–162`: the A2 search set is a random base (1,000 of the 10k set plus Fresh-1,500,
  `default_rng(0)`) **plus every 10k puzzle failed at one node by any variant** (original, brake-off,
  random-30). For Fresh, only failures inside the random 1,500 are added.
- `d7/analyze_d7_1.py:115–130` defines brake-forgotten (original fails and brake-off solves at 1 node) over every
  10k puzzle, not over the random 1,000. Recount from `results/d7_1/a1_*` with `mate_fix`:
  - main network: 338 on the full 10k set (88.54% → 91.38% at 1 node), 35 within the random 1,000;
  - t82-swa: 192 on the full set, 21 within the random 1,000.
- v1.1's P1.4 wrongly stated that 338 and 192 are counts on the 10k subset. Corrected here.
- **Paper changes:** §3 no longer defines a "10k subset" (the paper uses no rate on it). Fresh-1,500 is defined
  alone, with a note that the Section 8 engine runs also cover the whole 10k set at one node and, with search,
  every 10k puzzle a variant fails at one node. §8: "on the 10k subset" → "on the full 10k set".

## P8. Appendix B: "97.6% … on Fresh" next to "not the Fresh set": wording, numbers correct
- 97.6% / 97.3% are D5.4 (`d5/RESULTS.md:79–84`, P4 row), whose fresh column is Section 3's Fresh
  (`d5/run_d5_4.py:64–70`, seed 5). The 3.6 / 1.9 / 1.2-point gains are Exp 29 on its own seed-1 sample. Both
  attributions in v1.2 were right, but the paragraph did not say that two evaluations were involved.
- **Paper change:** Appendix B now says the k = 5 combination was later re-evaluated on the 10k set and on
  Section 3's Fresh together with the gate. The cost bullets are labelled "(first evaluation)" and
  "(re-evaluation)". The closing sentence gives the gate's 96.1% / 97.2% from the same evaluation
  (`d5/RESULTS.md:85`).

## P9. Polishes
- §3: "We use four puzzle collections" → "We use the following puzzle sets".
- In-text calls added for Tables 5 (Maia), 6 (look-ahead), 7 (gate), 8 (games) and 9 (matched MCTS). Every
  table (1–11, A1) is now cited in the prose.
- Reviewer's LaTeX notes (template, math markup for q_after and P_Maia, author block, repository URL) are
  deferred to the LaTeX conversion. The 2026 arXiv references were already checked against arXiv (P1.8).
- Version label → v1.3. PDF and HTML rebuilt. Nothing pushed.

# v1.4 addendum (2026-12-10): second external review, wording only

The reviewer read the paper without the audit history. Their points were checked against the text:
- **Look-ahead independence.** The abstract makes no independence claim. Contribution 1 and the end of §4 were
  already scoped to the tested heads. Two places were unscoped and are fixed:
  - Contribution 2 now reads "the brake's near-independence from the network's own two look-ahead relay heads".
  - The §4 paragraph heading now reads "largely independently of the brake in the two heads we tested".
- **From-scratch evidence.** The single-seed caveats were already present in §7 and §9. §7's subsection is now
  labelled exploratory, and one sentence points to the fine-tuning result as the stronger evidence.
- **Not changed:**
  - Small held-out sets: already stated in the Table 1 notes, after Table 3, and in §9.
  - Gate vs MCTS in full games: needs a new experiment (frozen); already a stated limitation.
  - Length: depends on the venue, to be decided at LaTeX conversion.

No numbers changed. PDF and HTML rebuilt. Nothing pushed.

# v1.5 addendum (2026-12-11): LaTeX and TMLR compliance polish

Layout and wording only. No numbers changed, and experiments are still frozen. `tmlr.sty` is untouched; every
table adjustment is local to its `table` environment (`latex/md2tex.py`, `LAYOUT`).
- **Table wraps:**
  - Tables 1, 4, 7 and 9 use plain `c` data columns with a local `\footnotesize` and a tighter `\tabcolsep`.
    No estimate, CI or `a / b / c` cell breaks across lines. Table 1 uses thin spaces around its slashes.
  - Table 6's "references" row is split into three rows (lc0-original, t82-swa, #900000) below a rule. The values
    are those of the Markdown row, in the same order.
- **Floats and captions:**
  - Table A1's caption is above the table, as in Tables 1–11.
  - A `\FloatBarrier` before Appendix E keeps Figure 7 in Appendix D.
  - Figures are set at 0.92 `\linewidth`.
- **Text:**
  - §7: "that the data set the prior" → "that the training distribution sets the prior".
  - §10: the Jiao et al. citation now prints as "(see also Jiao et al., 2026)".
  - Checked: every possessive is "et al.'s"; spellings are only "Lc0" and "lc0-original".
- **Bibliography:** full author first names, checked on 2026-12-11 against each paper's arXiv abstract page. McGrath
  et al. was checked against the PNAS page, whose author list includes M. Wattenberg (the arXiv listing omits him).
  All entries are ASCII. arXiv ids use a single `arXiv preprint arXiv:NNNN.NNNNN` form; Sandmann et al. keeps
  "Version 5" in a note.
- **TMLR build (`\iftmlr`):**
  - `\tmlrtrue` in `main_tmlr.tex`, `\tmlrfalse` in `main_arxiv.tex`.
  - The TMLR PDF says "the accompanying supplementary material" (§1, App. A); the arXiv PDF says "the accompanying
    repository".
  - A two-sentence Broader Impact Statement appears before the References in the TMLR build only.
  - Both builds use `\bibliographystyle{tmlr}`.
  - Grep of the TMLR PDF text and metadata finds no names, affiliations, emails, URLs or local paths.
- **Length:** Sections 1–10 run to the top of page 15 in both builds (TMLR 19 pages in total, arXiv 18). Reaching
  12–13 pages would mean cutting content or shrinking figures below legibility, so neither was done.
- **Conversion check:** every number in the Markdown body (1,637 tokens) appears in `body.tex`.
- Version label → v1.5. Nothing pushed.

# v1.6 addendum (2026-12-14): third external review (of an older draft)

The review quoted the pre-v1 title and section numbers, so it was of an older draft. Its main concern, that the
analysis is not on Sandmann et al.'s network, is resolved by §0 above: their analysed network is `lc0-original`.
Most other points were already handled in v1.1–v1.4. Changes below use saved results files only; no new runs.
- **"Breaks no solved puzzle" now has a bound.** 0 broken of the 1,891 held-out group-C puzzles
  (`d1/results/exp2_topk.csv`, `by_A`, k = 30, `C_break` = 0). Group C has 3,781 puzzles, and the evaluation half
  is 3,781 − 1,890 (`run_exp2.py:39`). The one-sided 95% exact upper bound is 1 − 0.05^(1/1891) = 0.16%. Changed
  in the abstract ("breaks none of 1,891 held-out solved puzzles") and in §4.
- **Table 4: value-head 95% CIs added, and rounding corrected.** All cells now come from the unrounded CSVs
  (`d6/results/d6_1_strata.csv`, set p>=5%; `d6/results/d6_3_strata.csv`, p_off_min 0.05). Four cells had been
  rounded twice, via the 3-decimal values in `d6/RESULTS.md`:

  | cell | was | now | raw value |
  |---|---|---|---|
  | t82-swa brake, J 1–2 | 0.84 | 0.83 | 0.83497 |
  | t82-swa brake, games all | 0.71 [0.67, 0.74] | 0.70 [0.66, 0.74] | 0.70458 [0.66499, 0.74136] |
  | main brake, hard puzzles all, upper CI | 0.52 | 0.53 | 0.52532 |
  | main value, puzzle strata | 0.85–0.99 | 0.84–0.99 | deep stratum 0.84457 |

  §6's "(0.85–0.99)" became "(0.84–0.99)". §6 now notes that brake and value intervals overlap at J 3–6 on the
  main network. No conclusion changes.
- **Table 7: McNemar reporting.** "p below floating-point precision" was inaccurate: only a few p values underflow
  to zero. It now gives the largest p (1.0×10⁻⁸⁹, BT3 on the 10k set). A notes line lists gained / lost puzzles
  per network and set (`d6/results/d6_2_mcnemar.csv`, `d6_3_mcnemar.csv`, kind = full, against P). Check: P +
  (gained − lost)/n reproduces every gate rate exactly.
- **Wording:**
  - Conclusion: "The training distribution sets it" → "shapes it".
  - §10: "The training run fits the same picture. The veto is learned before…" → "The one from-scratch run we
    have fits the same picture. In it, the veto is learned before…".
- **§9:** a new bullet, "What the brake computes": how a move looks vs what it leads to, untested; controlled
  positions are the next test.
- **Markdown render fix.** A line in Appendix D started with "#900000" and rendered as a heading in the HTML and
  PDF built from the Markdown (the LaTeX build was unaffected). The line is reflowed.
  - `build_pdf.py` takes an optional file stem (`build_pdf.py PAPER_v1`), replacing the deleted scratch builder.
- **Out of scope:** the reviewer's new experiments, the 8–9 page cut and the title suggestion are recorded in
  `FUTURE_WORK.md`.
- **Checks:**
  - Number fidelity: all 1,697 Markdown body tokens are present in `body.tex`.
  - Both LaTeX builds: no overfull boxes or undefined references.
  - TMLR PDF anonymity grep is clean.
  - Both PDFs are 19 pages, with References starting on p15.
- Version label → v1.6. Nothing pushed.

# v1.7 addendum (2026-12-14): claim hierarchy in the introduction

This responds to the third reviewer's point that the paper makes two claims, a mechanism and its origin, with
evidence of different maturity. Wording only.
- **New roadmap before the contribution list:** "Contributions 1–3 establish the mechanism. Contribution 4
  explains where it comes from, with fine-tuning as the main evidence. Contribution 5 shows that the failure can
  be fixed without removing the prior." The list is deliberately not described as ordered by evidence strength:
  the gate (5) is better supported than the from-scratch part of 4.
- **Contribution 4:** now leads with fine-tuning. The from-scratch sentence is marked "(one run; exploratory)",
  matching §7 and §9.
- **Checks:**
  - Both LaTeX builds: no overfull boxes or undefined references.
  - Both PDFs are 19 pages, with References on p15.
  - TMLR anonymity grep is clean.
- Version label → v1.7. Nothing pushed.

# v1.8 addendum (2026-12-15): recalibration after two internal reviews, plus two approved runs

Source: `REVIEW_SYNTHESIS_v1.7.md` (two independent Opus reviews, merged and checked against the files). The user
lifted the experiment freeze for exactly two cheap runs, D8.1 and D8.2. Everything else comes from saved results;
the new analyses are scripts under `research/d8/`.

**New runs and analyses (`research/d8/`, logs in `d8/logs/`):**
- **D8.1** `run_d8_1_mcts.py`, `analyze_d8_1.py` → `results/d8_1_*`. This is Lc0 MCTS on Fresh-1,500 for lc0-original
  and t82-swa at 1–16 nodes, with node counts logged, run in two configurations.
  - Default batching reproduces v1.7 Table 9 exactly, but nominal 6-node searches evaluated 30.9 / 31.7 nodes on
    average (max 84 / 230).
  - Strict settings (`--minibatch-size=1 --max-prefetch=0 --no-out-of-order-eval`) evaluate exactly N nodes.
  - Strict MCTS 6 solves 83.6% [81.7, 85.4] (main) and 83.7% [81.7, 85.5] (t82). Gate vs strict MCTS 6:
    188/8 (p 9.7e-46) and 193/7 (p 2.9e-48). Gate vs MCTS 16: 71/15 and 76/13.
- **D8.2** `run_d8_2_ten.py`. Sacrifice candidates from the whole 10k set: 1,584 on 1,428 puzzles.
  - Stockfish labels at depth 16 and the depth-1–20 sweep: d16 agreement 93.06%, d20 flips 6.31%.
  - Scored on lc0-original (group-A units) and on t82-swa (its own A1 units).
- **D8.3** `analyze_d8_3.py` → `d8_3_auc.csv`, `d8_3_paired.csv`. Inputs: games, 10k set, and the hard pool split
  into solved and forgotten parts.
  - AUCs with bootstrap CIs (2,000 resamples, rng 0) for brake, value, brake-free policy and clean policy.
  - Paired bootstrap of brake − value and brake − policy.
  - A common-reference variant, and the share of failures still ≥ 0 cp.
  - AUC is rank-based Mann–Whitney, checked identical to sklearn.
- **D8.4** `analyze_d8_4_split.py` → `d8_4_split.csv`: the gate by set × forgotten/solved part for six networks.
- **D8.5** `analyze_d8_5_finetune.py` → `d8_5_finetune.csv`: fine-tune AUCs split by part, and for the clean
  policy.

**Puzzle story (abstract, §1, contribution 3, §6, §7, §10).**
- "At chance / blind on puzzles" is replaced by: weak on the unselected 10k set (main 0.68 [0.65, 0.71], t82 0.71,
  against value 0.92 / 0.90). On the hard pool the overall 0.50 mixes two parts:
  - solved-set puzzles: 0.57 (t82 0.70);
  - forgotten-set puzzles: 0.29 (t82 0.26), below chance.
- The reweighting sentence (pooled 0.49) is dropped, because the pool is a mixture.
- **Table 4 rebuilt programmatically from `d8_3_auc.csv`.**
  - New column: the brake-free policy.
  - New rows: the 10k set and the pool split.
  - The pool-by-stratum row is dropped.
  - t82 n's are in the notes.
  - Game cells change in the second decimal of some CIs only (different bootstrap seed/count); the point
    estimates are identical. Fig. 3 (D6.1, 1,000 resamples) is unchanged, and its caption is noted.
- **§6 additions:**
  - the paired test (J 3–6 not significant);
  - the common reference (0.90 / 0.82 / 0.80);
  - t82 brake vs brake-free policy −0.03 [−0.08, 0.02];
  - fail ≠ losing (22% / 25% / 32% still ≥ 0 cp).
- **§3:** Fresh is described as labelled by the main network (1,332 forgotten-set puzzles, solved 0%; 3,668
  solved-set puzzles, 100%), and the 10k set as the unselected benchmark.
- **§9:** new "Puzzle selection" bullet.

**MCTS accounting (§8, abstract, §10, §9).**
- Table 9 now uses strict search; its notes give the default numbers and explain 1–2 nodes = policy.
- Abstract: 83.6% (Lc0 MCTS with the same six network evaluations), replacing "86.7% for 6-node MCTS".
- §10: "Six nodes of search add 11 points (72.7% → 83.6%)".
- Tables 10–11 and §9 are marked as nominal node counts under default batching.

**Other fixes:**
- **Abstract:** "breaks none of 1,891" is replaced by "against 2% for 30 random units".
- **§4:**
  - group C is called a weak control;
  - 10k gained/lost: 334/53, random 30: 34/61 (`d1/RESULTS.md` Exp 3a);
  - the look-ahead sentence leads with the hold-fixed 8%, and summed activation is labelled rougher.
- **Table 7 notes:** the Fresh and 10k split by part (D8.4).
- **Table 10 notes:** the D7.1 random-30 control at one node (+3.1, 51/5; t82 −0.3, 5/9; rank[100:], seed 0).
- **§7:**
  - the base hard-pool AUC is described as a mixture (0.63 solved / 0.29 forgotten, A1 units, D8.5);
  - the human-rating coefficient with CIs (t82's excludes zero).
- **Part A (earlier in v1.8):** see `v18_a` items. They are functionally similar; §3 target-square release; §4
  drivers wording and baseline; Table 1 rounding and penultimate solve row; Mish caveat; §5 population
  explanation; fine-tune 2× weighting and ranges; test90 corrections; §8 full vs first, always-V, 44 cp units,
  adjudication, terminal scoring; Elo resolution; related work (McDougall 2023, Stolfo 2024) with a softened
  novelty claim.
- **Not done, from the synthesis:**
  - items 23 (relay heads in the emergence protocol), 25 (look-ahead modulation in solved puzzles) and 26
    (both patching directions);
  - 29 (Elo CI method);
  - 30 (D5.2 stratification);
  - 34 (Table 2 and Fig. 6 layout);
  - 35.
  These are clarity items, left for a later pass.

**Checks:**
- Numbers: 553 unique numeric tokens in the Markdown body. All are present in `body.tex` except 18 DOI/arXiv
  identifiers, which are in `references.bib`.
- Both LaTeX builds: no overfull boxes or undefined references. Table 4 and Table 9 checked visually.
- TMLR anonymity grep is clean.
- Version label → v1.8. Nothing pushed.

---

# v1.8.1 follow-up (2026-12-14): synthesis clarity items 23, 25, 26, 29, 30, 34

Branch `v1.8-clarity-fixes` (local, not pushed). No new inference, training or Stockfish runs. Every number was read
or recomputed from saved CSVs or pickles, as listed below.

- **Item 25 (look-ahead in solved puzzles).** Added to §4. Source: `d1/results/exp7_lookahead_cuts.csv`.
  - Group A (n = 1,680): both heads cut, gap −1.038; brake held at clean values, −0.952. Brake share 8.3%.
  - Group C (n = 1,457): both cut, brake activation +15.0% (control +6.0%); gap −1.050; brake held, −0.862. Brake share 17.9%.
  - "Largely separate pathways" now gives both shares (8% and 18%).
- **Item 26 (Appendix B, both directions).** Sources: `d1/results/exp15c_patch.csv` (1,077 pairs),
  `exp21a_x13_parts.csv`, `exp19a_heads.csv`, `exp27*.csv` (539 evaluation pairs; the set is the one `exp23a` used).
  - encoder12: A→C 0.549, C→A 0.548 → "55% in both directions".
  - encoder13: A→C 0.831, C→A 0.539 → **83% and 54%**.
  - L14H1: A→C 0.235, C→A 0.221. L14H3: A→C 0.206, C→A −0.003.
  - Input planes (539 evaluation pairs, exp27): A→C 0.362, C→A −0.093.
  - **Corrections.** v1.8 said "82% at encoder13": that is the 539-pair value (0.815 in `exp23a_sweep.csv`), while the
    1,077-pair value is 83%. The synthesis said 52% for C→A at encoder13; the saved 1,077-pair value is 54%.
  - The v1.8 claim that L14H1 and L14H3 "add about 20% each" held only in the forgotten→solved direction for L14H3.
    The text now states that.
- **Item 23 (relay heads).** The emergence protocol (`d7/run_d7_3_batch.py`, Part E; `d7/results/d7_3_emerge.csv`,
  solved-puzzle even half) selects **L12H12 and L13H12** for lc0-original and L14H16 and L12H9 for t82-swa. §4 and
  Table 3 use L13H3 and L12H12 for lc0-original, chosen on the forgotten-set selection half. The Table 6 caption
  now says which heads the reference rows use. The reference Δgap (−1.01) is unchanged.
- **Item 29 (Elo CI method).** Stated in the Table 8 and Table 11 captions. Formula: −400·log10(1/s − 1)
  (`d6/run_d6_4_match.py` lines 99–101; `d7/run_d7_1_search.py` lines 236–245, same formula). Interval: percentile
  bootstrap over the 200 starts (each start's two colour-swapped games averaged), 2,000 resamples, `default_rng(0)`,
  mapped through the formula. A pentanomial model was not computed, and the caption says so.
- **Item 30 (D5.2 pooled shares).** The §8 figures (97% of decided sacrifices, 84% of checks) are pooled over sources.
  Recomputed from `d5/results/d5_2_tags.pkl` (`disagree` flag; decided = winner ≠ tie):
  - sacrifices: 1,287 decided. CCRL 15/39 (38%), human 14/23 (61%), puzzles 1,218/1,225 (99%). Pooled 96.9%.
  - checks: 1,112 decided. CCRL 89/210 (42%), human 50/103 (49%), puzzles 792/799 (99%). Pooled 83.7%.
  - The decided totals agree with `d5/results/d5_2_table.csv` (n_disagree 1,361 × value_share_of_decided 0.969 → 1,287).
  - Sandmann et al.'s "97.0%" in the Introduction is their figure and was not changed.
- **Item 34 (layout).**
  - Table 1: label column widened to 3.0 cm with 1.5 pt column gaps. Row labels shortened (wording only):
    "penultimate first-move solve (12k)", "random 30 off (3-seed mean)", "normal moves: top 30 (random 30)",
    "logit: T / square / other", "activation: capture / quiet".
  - Table 2: row "random 30 / random 200" → "random 30 / 200". The first column now has a fixed width, where
    before the longest label set the k column's width (`md2tex.py` LAYOUT "2").
  - Fig. 6: labels now match Table 1 headers (lc0-original, BT3, T3-512, T1-512, T1-256, t82-swa). Caption says
    main = lc0-original. Regenerated with `make_figs.f6_gate()` only; no other figure was touched.
- **Item 35 (clustering).** No change, as the synthesis said.
- **Not touched:** anything outside the synthesis items above.

**Checks (v1.8.1):**
- `build_pdf.py PAPER_v1` (explainer venv): HTML and PDF rebuilt.
- `latex/build.sh`: both LaTeX builds. Overfull boxes: 0 in both logs. Undefined references: 0.
- Table 1 and Table 2 rendered (page 7) and checked by eye. Fig. 6 checked by eye.
- TMLR anonymity grep (body.tex, main_tmlr.tex, main_tmlr.bbl, and pdftotext of main_tmlr.pdf): no hits.
- `tmlr.sty` not modified.

---

# v1.8.1 front matter and reference check (2026-12-14)

- Front matter: "Submission draft v1.8.1, 2026-12-14." The "Not for distribution" line was removed on the user's instruction.
- Gurnee et al. (2024): venue updated to Transactions on Machine Learning Research (TMLR 2024); arXiv:2401.12181 kept as the note. Checked against the TMLR record (mlanthology).
- Karvonen et al. (2024): venue updated to NeurIPS 2024 (Advances in Neural Information Processing Systems); arXiv:2408.00113 kept as the note. Checked against the NeurIPS 2024 poster page.
- Lin et al. (2026): arXiv:2604.10158 (submitted 2026-04-11) read through §3. The §2 sentence is supported: the paper adapts Transcoders and Lorsas to LC0 BT4; the introduction says individual neurons are uninterpretable; the case study diagnoses over-evaluation of defensive constraints. §4 onward and the appendices were not read in full.
- Chessformer (Monroe, Eilender, Chalmers, Tang, Anderson; arXiv:2605.19091; ICLR 2026): not cited in the paper. The main network remains cited to Monroe & Chalmers (arXiv:2409.12272). No change.
- Both LaTeX PDFs rebuilt: 0 overfull boxes, 0 undefined references; TMLR anonymity grep clean.
