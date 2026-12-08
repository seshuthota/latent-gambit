# Handover: Direction 1, Experiment 8 — what feeds the brake (overnight run)

You are taking over an ongoing mechanistic-interpretability project on the chess network Leela T82. Work
autonomously overnight. In the morning the user will read your summary and pass it back to the
researcher who wrote this handover. Be careful, measured, and honest: a clear negative result is worth
more than an overstated positive one.

## Ground rules (must follow)

- **Local only.** Do not publish, upload, share, commit, push, or create any web page or artifact. No
  external services.
- **The GPU is shared.** An unrelated training job (`src/duplex/train.py`, from another project) is using
  ~6.9 of 8 GB. **Never kill, pause or touch it, or any process you did not start.** Use small batch
  sizes (start at 32–64). Catch CUDA OOM and retry with half the batch. If the GPU stays unusable, fall
  back to CPU on a subset and say so.
- **Never use `pkill -f` / `killall`.** To stop your own job, kill its exact PID.
- **Don't modify existing files** except for appending to `research/d1/RESULTS.md`. Don't edit
  `REPORT.md`, figures, `research/viz/`, `cache/`, or earlier `results/` files. Put new code in new
  files (`run_exp8*.py`).
- Run long jobs with `nohup`, sending stdout and stderr to `research/d1/results/logs/exp8_<part>.{log,err}`.
  Write each part's CSV as soon as it finishes, so partial progress survives a crash.

## Environment

- Project: `/home/curious/Documents/hermes-projects/latent-gambit`
- Python: `leela-logit-lens/.venv/bin/python` (torch, CUDA, RTX 5060 8 GB). Run scripts from
  `research/d1/` so `from common import ...` works.
- Model: `Lc0sight` on `leela-logit-lens/lc0-original.onnx`, via `common.load_model()`.

## Read first (in this order)

1. `research/d1/report/REPORT.md`: the story so far (Exps 1–7) and the circuit picture.
2. `research/d1/RESULTS.md`: the detailed log, including tables and the "Method note".
3. Code you will reuse:
   - `research/d1/common.py`: `load_model`, `inner`, `load_group`, paths.
   - `research/d1/run_exp2.py`: `SQR` (the FFN14 neuron hook site), `subset`, `halves`, `NeuronOff`.
   - `research/d1/run_exp7.py`: `prepare` (PV filter, t1/t3), `Run` (cuts, head zeroing, brake
     patching), `most_attended_other`, `head_attribution`. **Build on these.**
   - `research/d1/run_exp7b.py`: brake-off on chosen squares only.
   - `research/viz/extract_circuit.py`: a single-position `Probe` doing the same things.

## Key facts and conventions

- **Architecture:** 15 post-LN encoder blocks `encoder0..14`, 24 heads with d_head 32, d_model 768,
  FFN 768→1024 with squared ReLU, 64 square tokens. The policy head is bilinear:
  query(from-square) · key(to-square). "L12H12" = encoder12 head 12.
- **Hook modules** (on `inner(model)`):
  - `attention_output[j]`, `mlp_output[j]`: sublayer outputs, shape (B,64,768).
  - `encoder{j}/mha/QK/softmax`: attention pattern (B,24,64q,64k).
  - `encoder{j}/mha/QKV/matmul`: per-head z.
  - `encoder14/ffn/dense1/sqrrelu/sqr`: FFN14 neurons, shape (B·64,1024).
  - `encoder{j}/ln2`.
  - Find any other module names with `named_modules()`.
- **encoder14's skip connection is dead.** The final policy is FFN14's output; the residual term is
  negligible. Don't mean-ablate FFN14 as a whole.
- **Brake** = the top-30 FFN14 neurons:
  `torch.load(results/exp2_attr.pt, weights_only=False)["rank_A"][:30]`.
- **Data split:** `ex2["split"][group]` gives (selection, eval) halves. **Use the eval halves only.**
- **Groups:** load with `load_group("A"|"C"|"D")`. A = forgotten puzzles, C = solved puzzles,
  D = CCRL game positions.
- **Data on a puzzle:**
  - T = correct move.
  - Q = the model's pick (runner-up for C).
  - gap = logit(T) − logit(Q).
  - t1 = token of the target square of the first PV move. t3 = the same for the third PV move.
  - `prepare` keeps puzzles with PV ≥ 3 and distinct t1/t3. That gives A n=1,680, C n=1,457.
- **Method lessons already learned:**
  - Attribution (−grad·activation) matches single-neuron ablation (r=0.998). It is unreliable for
    large changes.
  - **Summed brake activation is a poor proxy for its effect.** Some encoder14 heads raise summed
    activation by 72% but move the gap by only −0.09. Always measure the brake by its effect on the
    gap.
- **Knight promotions** share a policy index with the plain move. Use `board.batch_uci2idx`.
- **Reference numbers to reproduce first** (sanity), for A eval with `prepare`:
  - clean brake activation at t1 = 1517.2
  - "cut both" (L12H12 + L13H3, entry t1→t3) gap change = −1.038
  - with the brake held clean = −0.952

  If you can't reproduce these, stop and report why.

## Tasks, in priority order

### 8a. Upstream attribution of the brake's *effect* at t1 (most important)

Define a fixed, effect-weighted brake readout:

- `M(x) = Σ_n w_n · a_n(x, t1)`, summed over the 30 brake neurons n.
- `w_n = mean over A eval of (−∂gap/∂a_n at t1)`. This is a fixed weight per neuron, computed once
  from the clean model.

Then attribute M to upstream components with −grad·output, averaged over A eval:

- every attention head in encoders 10–14, using per-head z as in `head_attribution`
- encoder10–13 FFN outputs (`mlp_output[j]`)
- encoder14's attention output as a whole

Validate the top ~12 components and 3 random controls by real ablation (zero the head or FFN; report
the change in M and the change in gap). Report:
- the attribution-vs-ablation correlation
- the per-layer attribution sums
- which components raise vs lower the brake's effect

Start with L13H1: zeroing it alone flips 22% of A, gap +0.23. Repeat the attribution on C eval for
contrast. Save `results/exp8a_upstream_attr.csv` and `results/exp8a_ablation_check.csv`.

### 8b. Weight-level check: why the brake is move-specific

From Exp 7 we know that with the brake off, T's logit rises by +1.10, other moves to the same square
by +0.32, and all other moves by +0.04.

1. Locate FFN14's output weights (`dense2`), the final LayerNorm, and the policy head's query/key
   projections.
2. For each brake neuron, push its output direction through the key projection at t1. This is a
   linear approximation that treats the LayerNorm as a fixed per-position scale; take that scale from
   the clean pass.
3. Compare its dot product with the query at T's from-square against the queries at other from-squares
   that also move to t1.
4. Check the approximation by comparing it with the real per-move logit changes from `NeuronOff`.

Is move specificity explained by the key alone (which would predict equal effects on all moves to
t1), or by the query at T's from-square? Save `results/exp8b_weights.csv`.

### 8c. Path patching for the top components from 8a

For the top ~6 components (plus 2 controls), split each component's total effect on the gap into two
parts: through the brake at t1, and everything else.

1. Run with the component zeroed and record the 30 brake activations at all squares.
2. Run clean, but patch in the ablated brake activations **at t1 only**. Use the `patch` mechanism in
   `Run`: copy the clean activations and replace the t1 slice.
3. Report the fraction of the effect that flows through the brake.

For the top 3, repeat with mean ablation (mean over `D_means`) instead of zeroing. Do A eval and
C eval. Save `results/exp8c_path_patch.csv`.

### 8d. Heterogeneity: does look-ahead feed the brake in some puzzles?

On average, cutting look-ahead barely moves the brake (−2.4%). But in puzzle ANklq the brake at t1
drops 24% under the cut. For each A eval puzzle:

1. Compute the change in brake *effect* at t1 under "cut both", using M from 8a, not raw activation.
2. Look at the distribution of that change.
3. Compare the top quartile ("coupled") with the rest on:
   - themes (`Themes` column in `leela-logit-lens/forgotten_puzzles_without_corruptions.pkl`)
   - rating and PV length
   - whether T is a capture or a check
   - the share of brake effect from the king-attack (18, 554, 588) vs capture (419, 426, 804, 331, 300)
     neuron families

Are there two mechanisms, or just a noisy continuum? Save `results/exp8d_coupling.csv` (per puzzle)
plus a summary CSV.

## Deliverables

1. `research/d1/run_exp8*.py`: clean, commented, re-runnable, and matching the style of the existing
   scripts.
2. `research/d1/results/exp8*.csv` and logs.
3. Append `## Experiment 8 — what feeds the brake (YYYY-MM-DD)` to `research/d1/RESULTS.md`, in the
   style of the existing sections: setup, tables, **Findings**, caveats.
4. `research/d1/MORNING_exp8.md`, a short summary for the user:
   - what finished, what didn't, and why
   - the headline numbers
   - anything surprising or doubtful, including sanity checks that failed or methods that may not be
     valid here
   - suggested next steps

   Keep claims proportional to the evidence. Name confounds explicitly.

If you finish everything early, do not start new directions. Instead, re-check your own numbers with
a second method (for example, zero vs mean ablation, or a different random seed for the controls) and
document that in the summary.
