# Audit log for PAPER_v1.md (2026-12-10)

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
