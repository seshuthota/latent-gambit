# D4 results (append-only)

## D4.0 Feasibility gate (2026-12-09), verdict: **PASS, with two caveats**

**Question.** Can we get at least 8 checkpoints from one training run, spanning training, in a format
the D1 pipeline loads?

**Answer.** Yes. Lc0 training **run 1 (`test80`)** has about 14,400 networks with the same 15-block,
768-wide, 24-head transformer (`768x15x24h-t80-*`): network numbers 811972 (2023-05-07) to 826344
(2025-08-20, the run's best net). The first is at **477,250** training steps and the last at
**10,513,500**, a 22× span. Every net can be downloaded by sha256 from `training.lczero.org`.

### What was checked

| check | result |
|---|---|
| Run listing | `training.lczero.org/networks?show_all=1&page=N`, 100 nets per page. Run 1 is 19x512 up to about #811971 and 15x768 from #811972 to #826344. |
| Download | `training.lczero.org/get_network?sha=<sha256>`, about 170–177 MB per `.pb.gz` |
| Format | `describenet`: attention body, mish default activation, swish smolgen, FFN = default (mish), DFF 1024, attention policy, WDL value, MLH |
| Converter | lc0 0.33 (commit d8ce482, the version in `install_lc0.sh`), built without backends into `research/d4/vendor/lc0` (git-ignored); `leela2onnx --onnx2pytorch` |
| Converter validated against D1 | `run_d4_0_validate.py`: `lc0-original.pb` converted and compared with `lc0-original.onnx` on 2,000 hard-pool puzzles. Top-1 agreement 100% (full policy) and 100% (penultimate lens); max logit difference 0.002; A1 and C1 groups identical (Jaccard 1.0, nA=195, nC=1490); last-FFN activation r = 0.999998. → `results/d4_0_validate.json` |
| Loading | `d4_common.load` wraps `run_exp30.load` unchanged. Needed fix: lc0 0.33 decomposes LayerNorm, so D1's lens silently skipped the LN-bias subtraction. Without the fix the penultimate lens changes 2.6% of top-1 moves and 7% of A1. `d4_common.install_hooks_d4` restores it. |

### Checkpoint endpoints (2,000 hard-pool puzzles, seed 0, same sample as the validation)

| net | steps | first-move solve | penultimate-lens solve | nA (forgotten) |
|---|---|---|---|---|
| run1 #811972 | 477,250 | 0.613 | 0.582 | 150 |
| run1 #826344 | 10,513,500 | 0.735 | 0.350 | 49 |
| `t82-swa-7464000` | 7,464,000 | 0.754 | 0.198 | 23 |
| D1 net `lc0-original` | 5,230,000 | 0.745 | 0.651 | 195 |

Top-1 agreement: run 1 early vs late 0.787; `t82-swa-7464000` vs run 1 late **0.950**; vs early 0.787.

### Caveat 1: the run does not start from scratch

The first 15x768 net already has 477k steps and plays at the run's earlier Elo level (Elo column
about 150 relative, vs about 205 at the end). The transformer was pretrained before it entered RL.
So D4 can measure how the brake **changes over 10M steps of RL**, but not its first appearance
from random init. For first appearance, the options are:
- run 3 (`test90`, a BT4 15x1024 debug run, nets #900000–#900434), whose Elo column falls from 0
  to about −3,900 by #900061 and recovers to −262 by #900434. This looks like a collapse and
  re-learning, possibly a "re-formation" experiment. Not yet downloaded or checked.
- D4.5 (fine-tuning), as in the plan.

### Caveat 2: the D1 network is not on this lineage (provenance correction)

- `lc0-original.onnx`/`.pb`, the network all of D1 ran on, has **5,230,000 steps and a ReLU² FFN**
  (`ACTIVATION_RELU_2`, hidden module `encoder14/ffn/dense1/sqrrelu/sqr`).
- `768x15x24h-t82-swa-7464000` has 7,464,000 steps and a **mish** FFN. It is the README's Elo
  anchor (Ruoss et al. 2024), not the D1 network.
- `research/d1/REPORT_direction1.md` line 46 names the model as `768x15x24h-t82-swa-7464000`, which
  is wrong; D1 is not edited here (new-files-only rule). Fix the report before the paper.
- The 7.46M net agrees 95% top-1 with run 1's final net and has the same format and file size. It
  is very likely an SWA snapshot of the T80/T82 transformer lineage. D1's ReLU² net is a different
  training lineage, and neither file's sha256 is on the training server.
- Consequence: D4 studies the brake in the run-1 lineage. D1's Exp 30 already showed the brake in
  five networks, so this is legitimate, but D4.1 should first re-find the brake in run 1's final net
  (and in `t82-swa-7464000`) before tracking it backwards.
- Practical issue: the late mish nets forget few puzzles (nA = 49 and 23 per 2,000). At D1's 12,000
  puzzles that is about 300 and 140, enough for A1 selection and evaluation halves but thin. Use the
  full 12k (or more) in D4.1.

### D4.3 data

Run 1 self-play training data is public: `storage.lczero.org/files/training_data/test80/`, about
13,000 hourly `training-run1-test80-YYYYMMDD-HHMM.tar` files from 2024-04 to now. Per-period
sacrifice base rates can come from the run's real games instead of local self-play. Size per tar is
not yet checked.

### Next (D4.1 plan)

- 12 checkpoints, evenly spaced in network number across #811972–#826344, plus `t82-swa-7464000` as
  an off-run reference. That is about 2.1 GB of `.pb.gz` plus 4.5 GB of ONNX; delete the ONNX once
  results are cached.
- Exp 30 recipe per checkpoint (via `d4_common.load`), with brake-unit identity matched to the final
  net's brake.

### Sources checked
- https://training.lczero.org/training_runs (runs 1 test80, 2 test91, 3 test90)
- https://training.lczero.org/networks?show_all=1&page=N (pages 1–41, 60, 100, 150, 175, 185, 195, 200)
- https://storage.lczero.org/files/networks/ (about 86k nets by sha256), https://storage.lczero.org/files/networks-contrib/ (only BT2/BT3/BT4 SWA nets)
- https://storage.lczero.org/files/training_data/test80/
