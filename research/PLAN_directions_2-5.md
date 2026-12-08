# Plan: Directions 2–5 (follow-ups to the Direction 1 override circuit)

*Written 2026-12-09. Builds on `research/d1/REPORT_direction1.md`; read its summary first.*

Direction 1 found a 30-unit "brake" in the last FFN of five Lc0 networks. In engine games it flags
unsound sacrifices (AUC 0.83, better than the value head); on puzzles it is blind (0.50), where the
value head is excellent (0.93). Four follow-ups:

| | direction | question | cost | priority |
|---|---|---|---|---|
| D2 | human difficulty | does the brake predict which puzzles *humans* find hard? | low | **start now** |
| D3 | universality | which last-layer functions do all five networks share? | low | **start now** |
| D4 | origin | when and why does the brake form during training? | medium–high; depends on checkpoints | **1-hour feasibility gate first** |
| D5 | arbitration | where do the policy and value heads disagree, and can the network tell which is right? | medium | after the D1 write-up |

Suggested order:
1. D4 gate (1 h).
2. D2 and D3, interleaved: D2 is Stockfish-heavy and D3 GPU-heavy, so they share the machine well.
3. D4 if the gate passes.
4. D5.

---------------------------------------------------------------------------------------------------

## 0. Shared rules and setup (applies to every direction)

**Ground rules** (as in D1):
- Local only: no uploads, no publishing.
- Never touch processes you didn't start. That includes the `research/site` server, the cloudflared
  tunnel, and the user's other GPU jobs (an ASR feature extractor used 4.8 GB on 2026-12-08).
- Never use `pkill -f` or `killall`.
- New files only. Each direction gets its own folder (`research/d2/` … `research/d5/`) with its own
  `RESULTS.md` (append-only), `run_*.py`, `results/`, and a `MORNING_*.md` at the end of each run.
- Reuse D1 code by importing it, never by editing it: `research/d1/common.py`, `run_exp30.py`
  (multi-network loader, A1/C1 groups, brake finder), `run_exp31.py` / `run_exp31c.py` (sacrifice
  candidates, brake-at-square), `run_exp4.py` / `run_exp4b.py` (value check), `sf.py` (parallel
  Stockfish).
- Choose on selection halves and report on held-out halves. Report 95% bootstrap CIs, with McNemar
  tests for paired solve rates.
- Fix seeds; use nohup and log files.
- Commit to git at the end of each run (large `.pt`/`.npy` are git-ignored).

**Environment**
- Python: `leela-logit-lens/.venv/bin/python` (torch 2.15 cu132).
- GPU: RTX 5060, 8 GB, shared. Before starting, check `nvidia-smi` and `torch.cuda.mem_get_info()`.
  Use batch ≤ 64 for gradient passes and ≤ 128 for forward passes, and build inputs in chunks of ≤500
  positions (a 2,000-position chunk ran out of memory on 2026-12-08). If free memory < 2 GB, wait;
  don't kill anything.
- Stockfish: `sf.score_jobs(jobs, depth=16, workers=7, threads=2)`. Expect about 15 evals/s while the
  GPU is also busy.
- Disk: about 56 GB free (94% full). Keep downloads under 15 GB, and delete converted intermediates
  you created once they are cached as results.

**Data on hand** (no download needed)
- `leela-logit-lens/unfiltered_puzzles.pkl`: 901k Lichess puzzles with Rating, RatingDeviation,
  NbPlays, Popularity and Themes.
- `leela-logit-lens/data/puzzle_histories.csv`: **44,026 real human Lichess games** (PGN up to the
  puzzle position, median 26 moves). These double as a human-game corpus of roughly 1M positions;
  exclude the final position (the puzzle itself) and the 4 plies before it.
- Rating distribution of those 44k: mean 1,598, SD 469, range 400–3,084. Common themes: sacrifice
  23.7k, mate 17.9k, mateIn2 12.0k, fork 6.9k.
- `data/puzzles.csv` (10k general set), the forgotten/solved pickles (hard pool), and the CCRL engine
  games in `data/cclr/test`.
- Networks: T82 (`lc0-original.onnx`), BT3, T3, T1-512 and T1-256 load via `run_exp30.load`. LD2 does
  not.

---------------------------------------------------------------------------------------------------

## D2. Does the brake predict which puzzles humans find hard? (≈ 6–8 h of agent time)

**Why it matters.** Lichess puzzle ratings measure how hard *humans* find each puzzle. If the
network's brake on the solution predicts human difficulty beyond board features and engine depth,
then a specific circuit captures "this looks like a bad sacrifice" the way people perceive it. That
links mechanistic interpretability to human cognition. D1 already hints at it: Exp 24's direction
tracked puzzle difficulty. The human-game corpus also tests the main open caveat of D1 (engine games
only).

**Hypotheses**
- H2.1: on the solution move, the T82 brake predicts puzzle rating beyond board features, Leela's
  policy, value and search depth.
- H2.2: the effect is strongest for sacrifice-themed puzzles and weakest for quiet or endgame ones.
- H2.3: Exp 31's result holds in human games: among sacrifices Leela takes seriously, the brake flags
  unsound ones, at least as well as in engine games.
- H2.4 (stretch): human-like networks (Maia) have a brake-like unit set, and its strength varies with
  the skill level they imitate.

### D2.1 Feature table for 44k puzzles (`run_d2_1.py`, GPU ≈ 45 min, Stockfish ≈ 60 min)

For each of the 44,026 history-bearing puzzles (board after the setup move; T = the first solution
move):

**Network features (T82).**
- Brake on T: log p(T) with the 30 brake units zeroed at T's target square, minus clean log p(T)
  (Exp 31 definition). Also the brake activation sum at t1.
- Clean log p(T), and its rank among legal moves.
- Penultimate-lens log p(T): the encoder13 readout, the "found it, then lost it" signal.
- Value-head verdict on T: q after T minus q after the clean top move.
- Exp 24 direction projection at t1, if `results/exp24_*` holds the vector. Note it was fitted on
  A/C labels, so treat it as an outcome-derived feature and report it separately.
- FFN13 driver sum and supporter sum at t1 (Exp 18 definitions).

**Board / puzzle features.**
- PV length, mate flag, theme one-hots (top 30 themes), and the moving piece.
- Capture or check, material balance, and material given up by T.
- Number of legal moves, and attackers and defenders of t1.

**Engine depth features (Stockfish).** The smallest depth (1–20) at which Stockfish's best move
equals T, plus the eval gap between T and the second-best move at depth 16.

**Targets.** Rating (main), RatingDeviation (as weights), log NbPlays, Popularity.

Save `results/d2_puzzle_features.parquet`.

**Sanity.** Brake-on-T means for the puzzles in the D1 A and C groups should reproduce the D1
ordering (A > C).

### D2.2 Does the brake predict human difficulty? (`run_d2_2.py`, CPU, ≈ 20 min)

- Split by PuzzleId with seed 0 (selection 50% / eval 50%). Use ridge regression and gradient-boosted
  trees, with CV on selection and reporting on eval.
- Nested models:
  - M0: board/puzzle features;
  - M1: M0 + engine depth;
  - M2: M1 + Leela policy/value;
  - **M3: M2 + brake**;
  - M4: M3 + drivers/supporters.
- Report held-out R² and RMSE for each model, the ΔR² from adding the brake with a bootstrap CI, and
  the partial dependence of rating on brake strength.
- Split all of it by theme (sacrifice / mate / fork / endgame / quiet) for H2.2.
- Controls:
  - a random set of 30 last-layer units, through the same pipeline;
  - the brake measured on a random legal move instead of T (is it a property of the position or of
    the solution?).

**Success:** ΔR² for the brake > 0.01 with a CI excluding 0, and larger than for the random-unit
control. Report it regardless.

### D2.3 Human-game version of Exp 31 (`run_d2_3.py`, GPU ≈ 30 min, Stockfish ≈ 90 min)

- Sample 30,000 positions from the 44k human games: 1 per game (or up to 2 for short games), ply ≥ 10,
  excluding the last 5 plies before the puzzle. Seed 0.
- Run Exp 31b exactly as before: sacrifice candidates with p_off ≥ 2%, brake at the target square,
  Stockfish depth 16, works = loss ≤ 50 cp.
- Also record whether the human actually **played** the candidate in the game (the next move in the
  PGN), and the rating band of the game. The PGN has no ratings, so use the puzzle Rating as a weak
  proxy, or skip.

**Report** (in the Exp 31 table format):
- AUC for flagging unsound sacrifices: brake vs policy vs value, against engine games (0.83) and
  puzzles (0.50).
- Among sacrifices humans played: does the brake flag the unsound ones? This is a direct "the brake
  knows human mistakes" test.

### D2.4 Stretch: Maia (gate first, ≤1 h)

- Maia-1 networks are published in lc0 format (`maia-1100…1900.pb.gz`), as residual CNNs, not
  transformers. Our hooks expect the transformer modules, so Maia-1 needs a different unit
  definition: channels of the last residual block. It is feasible but different.
- Maia-3 (`UofTCSSLab/Maia3-79M` on Hugging Face) is a transformer in PyTorch, not lc0 format.
- **Gate:** if Maia-1 converts to ONNX and runs, find the last-block channels that demote the
  solution in Maia-1100 vs Maia-1900 (Exp 30 recipe on channels), and test whether the "brake"
  strength scales with the imitated skill level. Otherwise, note it as future work.

**Deliverables:** `research/d2/RESULTS.md` (D2.1–D2.4), `MORNING_d2.md`, and figures (rating vs brake
by theme; the human-game AUC table).

---------------------------------------------------------------------------------------------------

## D3. Which last-layer functions do all five networks share? (≈ 6–8 h)

**Why it matters.** The brake appeared in all five networks. Is that unusual, or are most last-layer
units universal? Universal-neuron studies exist for language models, but not for game networks.
Chess networks are unusually comparable, since all use 64 square tokens with the same meaning, so
units can be matched per square. A universal "vocabulary" of last-layer functions would generalise
the D1 result.

**Hypotheses**
- H3.1: a minority of last-FFN units (we guess 5–15%) have a strongly correlated partner in every
  other network.
- H3.2: the brake units are among the most universal.
- H3.3: universal units are disproportionately the ones with large causal effect on the policy.

### D3.1 Shared activation dataset (`run_d3_1.py`, GPU ≈ 60 min)

- 20,000 positions: 10k CCRL (D draw, seed 0), 5k human-game positions (D2.3 sampler), and 5k
  puzzles (hard pool).
- For each of the 5 networks, record the last-FFN hidden activations per square: 20k × 64 × 1,024
  floats ≈ 5 GB each in fp32.
- **Do not store all of that.** Store float16 for a fixed random 20% of square-tokens (256k tokens ×
  1,024 × 2 bytes ≈ 0.5 GB per network). Also store per-position square-summed activations
  (20k × 1,024).
- Keep the token sample identical across networks: the same positions and squares. All five use
  absolute squares in the side-to-move frame, which D1 verified by `idx2sq` for T82. Check it for
  each network by matching the `idx2sq` maps.

### D3.2 Matching (`run_d3_2.py`, GPU or CPU ≈ 30 min)

- For each network pair, compute the 1,024 × 1,024 Pearson correlation over sampled tokens, in
  chunks.
- Per unit, record its best-match correlation in each other network, and the minimum of those over
  the 4 others (the "universality score").
- Baselines:
  - correlations against a **random rotation** of the other network's FFN space, which tests
    whether the alignment is basis-specific;
  - the same network with shuffled positions (the noise floor);
  - the two T1 sizes against each other (expected to be the most similar).
- Report the distribution of universality scores per network, and the number of units above 0.5,
  0.7 and 0.9 in all 4 others.
- Also report **one-to-one matching** (Hungarian assignment on the correlation matrix) and the mean
  matched correlation. Map how much of the space is shared.

### D3.3 What do the universal units do? (`run_d3_3.py`, ≈ 90 min)

- Take the top 50 universal clusters (units matched across all 5 at r ≥ 0.6, with T82 as anchor).
  For each:
  - **Causal effect:** zero the cluster's unit in each network. Record the policy KL vs clean, the
    top-1 change rate on CCRL, and the effect on puzzle solve (first move).
  - **Where it fires:** enrichment by square category (Exp 6 categories: move targets, captures,
    king zones, own vs enemy pieces) and correlation with board features (Exp 12 square features,
    material, checks available).
  - **Label:** a short functional label (e.g. "brake / capture target", "king-zone attack",
    "promotion square", "pinned piece"), written from those statistics.
- Locate the 30 brake units of each network in this map (H3.2). Is their universality score in the
  top decile?
- H3.3: Spearman correlation between universality score and causal effect size, per network.

### D3.4 Cross-network transfer (`run_d3_4.py`, ≈ 45 min)

A strong test of shared function:
- Fit a linear map from T82's last-FFN activations to BT3's (and T3's) on the D3.1 tokens.
- Patch T82's mapped activations into BT3 and measure the policy agreement with BT3's clean output.
- Separately, transplant only the matched brake units: replace BT3's brake units with the mapped T82
  values on A1 puzzles. Does BT3 forget the same puzzles T82 forgets?

**Success:** a clear universal subset well above the rotation baseline, with interpretable labels.
Negative results, such as "only the brake is universal", are also publishable within the D1 paper.

**Deliverables:** `research/d3/RESULTS.md`, `MORNING_d3.md`, a universality histogram, and a table of
labelled universal clusters.

---------------------------------------------------------------------------------------------------

## D4. Where does the brake come from during training? (gate 1 h; then ≈ 8–12 h)

**Why it matters.** D1 shows *what* the brake is and *what it knows*. D4 tests *why it exists*: is it
learned because, in self-play, sacrifices like these usually fail? A circuit-level account of how a
learned prior emerges would be the strongest scientific result of the project and would complete the
D1 paper.

### D4.0 Feasibility gate (≤1 h, do first)

The question: can we get ≥ 8 checkpoints from **one** training run, at different training steps, in
a format we can load?
- The T82 net we use is `768x15x24h-t82-swa-7464000`. The suffix looks like a step count but is
  unconfirmed.
- The Lc0 wiki lists best nets, and some older nets are on `storage.lczero.org` /
  `training.lczero.org`. A T82 checkpoint history was not found in a quick search; look at the
  training-run pages and the Lc0 network listing for runs that have many intermediate nets (T80,
  T81, T82, BT-series).
- Conversion: `.pb.gz` → ONNX via lc0's `leela2onnx` (check whether `leela-logit-lens/scripts` or
  the README documents the converter). It must produce modules that `run_exp30.load` accepts.

Gate outcomes:
- **PASS:** ≥ 8 checkpoints of one run spanning early to late training, each converting and loading.
  Then run D4.1–D4.4 on that run.
- **PARTIAL:** only a few nets from different runs or stages. Use the 5 networks we have as a coarse
  "generations" comparison, plus D4.5.
- **FAIL:** go straight to D4.5, the fine-tuning test, which needs no checkpoints.

Budget: ≤ 12 checkpoints, each ≈ 170 MB (.pb.gz) + ≈ 400 MB (ONNX). Delete the ONNX files once
results are cached.

### D4.1 Brake across training (`run_d4_1.py`, ≈ 15 min per checkpoint)

For each checkpoint, the Exp 30 recipe:
- A1/C1 groups on the same 12,000 hard-pool puzzles;
- top-30 units by attribution;
- A1 recovered, C1 broken, CCRL change, t1 share, capture-target enrichment.

Also track:
- number of forgotten puzzles (A1 size) and first-move solve rate;
- the **identity** of the brake units: overlap with the final checkpoint's brake, and activation
  correlation of each final brake unit with its best match at each checkpoint.

Plot all of it against training step.

### D4.2 Does the brake's knowledge track training? (`run_d4_2.py`, Stockfish-heavy)

- At each checkpoint, rerun Exp 31b on fixed engine-game and puzzle candidate sets: reuse the
  Stockfish labels from D1's `exp31b_moves.csv`, so no new Stockfish calls are needed.
- Record the game AUC and puzzle AUC of the brake, and of the value head, against step.
- Predictions:
  - the game AUC rises as the brake forms;
  - the puzzle AUC stays near 0.5;
  - the value head's puzzle AUC rises separately.

### D4.3 Does the brake follow the self-play base rate?

- If the run's training data or match games are available for the corresponding periods (check
  during the gate), estimate per period how often the network's own sacrifices (Exp 31 definition)
  worked in its self-play games.
- Correlate that with brake strength. Otherwise, use the network's own self-play: generate 500 fast
  games per checkpoint with a 1-node policy plus temperature, entirely local. Measure the sacrifice
  success rate with Stockfish.

### D4.4 Forming order

Does the FFN13 driver population (sacrifice detector) appear before or after the FFN14 brake? Run the
Exp 10–12 recipe on early, middle and late checkpoints.

### D4.5 Fallback, or an addition: can fine-tuning move the brake? (≈ 4–6 h)

A causal test of "learned from data statistics" that needs no checkpoints.
- Fine-tune T82, policy head loss only, with a small LR and ≤ 2,000 steps at batch 32, which fits
  in 8 GB. Two conditions:
  - **puzzle-rich data:** 20k hard-pool puzzles with the solution as target (sound sacrifices
    upweighted);
  - **control:** 20k CCRL positions with the engine move as target.
- First check that onnx2torch modules train: gradients flow and the loss decreases on a tiny batch.
- Measure after fine-tuning:
  - the brake (Exp 30 metrics, same units, plus re-ranked units);
  - the Exp 31 game and puzzle AUCs;
  - solve rate on the 10k set and on fresh hard puzzles;
  - CCRL move quality (Exp 16b cost).
- Predictions:
  - puzzle data weakens the brake's push on sound sacrifices, and may move its puzzle AUC above 0.5;
  - game AUC drops, i.e. normal play gets worse on the moves the brake used to catch.
- Hold out 30% of puzzles from fine-tuning for evaluation.

**Deliverables:** `research/d4/RESULTS.md`, `MORNING_d4.md`, training-curve figures, and the gate
decision with links to the sources checked.

---------------------------------------------------------------------------------------------------

## D5. Policy vs value: where they disagree, who is right, and can the network tell? (≈ 8–10 h; start after the D1 write-up)

**Why it matters.** D1 found complementary blind spots for one move type. D5 maps them in general.
It is also a clean chess analogue of "the model knows but doesn't say": the value head often knows
better than the policy. An internal arbiter would be a search-free improvement.

### D5.1 Disagreement census (`run_d5_1.py`, GPU ≈ 40 min, Stockfish ≈ 2–3 h)

- 50,000 positions: 20k CCRL, 20k human games (D2 sampler), 10k hard puzzles.
- Per position:
  - P = the policy's top move;
  - V = the value-best of the policy's top-5 (one-move value check);
  - disagree = P ≠ V.
- For disagreements, score P and V with Stockfish depth 16 and label the winner (difference > 30 cp,
  else tie).
- Expect about 33% disagreement on CCRL, from Exp 29b's change rate.

### D5.2 Map of blind spots (`run_d5_2.py`, CPU)

- Tag each disagreement by:
  - the move type of P and V: capture, check, sacrifice (Exp 31 definition), quiet, castling,
    promotion, pawn push;
  - phase: opening, middlegame, endgame by material;
  - king safety, material imbalance, and source.
- Fit a classifier, "value right vs policy right", on these features.
- Report per category: the disagreement rate, who wins, and the cp at stake. The headline figure is a
  table of where each head wins.

### D5.3 Does the network know which head to trust? (`run_d5_3.py`, GPU ≈ 1 h)

- Linear probes on the residual at each layer (x5, x9, x12, x13, x14), at P's target square and
  square-averaged, predicting "value right" on disagreements.
- Fit on 60% of positions, choose on 20%, test on 20%, with splits grouped by source.
- **Important control:** a probe for *source* (puzzle vs game). If the arbiter probe is just a
  source detector, report that. Also evaluate the arbiter within each source separately.
- Compare against non-mechanistic baselines:
  - the policy margin (P vs V log-prob gap);
  - the value margin;
  - the brake on P.

### D5.4 A gated decision rule (`run_d5_4.py`)

- Use the best probe as a gate: play V only when the probe says "value right", else P.
- Evaluate:
  - solve rate on the 10k set and fresh hard puzzles;
  - CCRL cp cost;
  - comparison with always-V (value top-5), P4 brake-release, and always-P.
- Thresholds are chosen on the selection set. Paired McNemar for solve rates.

**Success:** a gate that keeps the puzzle gains of the value check while removing most of its
normal-play cost. Exp 29b's always-V costs 2.0 cp/position at k=5.

**Deliverables:** `research/d5/RESULTS.md`, `MORNING_d5.md`, the blind-spot table, probe curves by
layer, and the gate frontier figure.

---------------------------------------------------------------------------------------------------

## How these fit together

- **Into the D1 paper.** D2.3 (human games), D3 (where the brake sits among universal units) and D4
  (origin) all strengthen it. D4 PASS plus D2.3 would make it a substantially stronger submission.
- **Separate papers.** D2 (mechanistic predictors of human puzzle difficulty), D3 (universal units in
  chess transformers) and D5 (policy/value arbitration) can each stand alone.
- **Stop rules.** Stop and report rather than push on if:
  - D2.2 ΔR² < 0.005 with a CI including 0;
  - D3.2 shows no units above the rotation baseline;
  - D4.0 fails and D4.5 fine-tuning won't train stably;
  - the D5.3 probe is only a source detector.

## Paste-ready prompt for the agent (one direction per run)

```
Read research/PLAN_directions_2-5.md (section 0 and direction <D2|D3|D4|D5>) and
research/d1/REPORT_direction1.md. Execute that direction autonomously in research/<d2|d3|d4|d5>/,
following every rule in section 0: local only, new files only, never touch processes you didn't
start (including the site server, tunnel and the user's other GPU jobs), small batches on the shared
GPU, held-out evaluation, bootstrap CIs. For D4, do the D4.0 feasibility gate first and follow its
PASS/PARTIAL/FAIL branch. Respect the stop rules. Finish with RESULTS.md and MORNING_<dir>.md, then
commit to git.
```
