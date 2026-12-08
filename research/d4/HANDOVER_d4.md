# D4 handover (2026-12-09, usage limit reached mid-run)

Running in background (nohup, will finish on their own):
- `run_d4_1.py` (log `logs/d4_1b.log`): 9 of 12 run-1 checkpoints + t82 reference done; caches in results/exp30, acts, d4_2.
  Re-running skips finished checkpoints.
- `run_d4_3.py` (log `logs/d4_3.log`): self-play sacrifice base rate per checkpoint.

Still to do, in order (run one GPU job at a time next to D4.1: the 23 GB machine OOM-killed D4.1 once):
1. `python analyze_d4.py` → d4_1_table, d4_1_identity, d4_2_auc, d4_3_corr, figs/d4_training_curves.png
2. `python run_d4_4.py` (forming order; needs exp30 results for run1_811972, 819811, 826344, t82)
3. `python run_d4_5.py` (fine-tune test; ~3 GB GPU; run alone)
4. Append D4.1-D4.5 to RESULTS.md, write MORNING_d4.md, commit.

Prefix runs with `OMP_NUM_THREADS=4`. Early observations: brake present already at 477k steps
(A1 recovered by top-30: 57%; game AUC 0.78, puzzle AUC 0.42); nA drops sharply between #815892 (811) and #817198 (104).
