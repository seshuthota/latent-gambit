# D4 handover (2026-12-09)

D4 is complete: D4.0–D4.5 results are in `RESULTS.md`, the summary in `MORNING_d4.md`.

Correction: an earlier version of this note (commit 1531591) said D4.1 had 9 of 12 checkpoints done at
the usage-limit stop; it actually had 7. Both background jobs (D4.1, D4.3) later finished on their own.

Kept on disk (git-ignored): `nets/run1/*.pb.gz` (2.0 GB, needed to rerun anything), `results/acts/`,
`results/exp30/*.pt`. Converted ONNX files were deleted after caching.
