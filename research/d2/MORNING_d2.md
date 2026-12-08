# D2 morning summary (2026-12-09): the brake and human difficulty

**Bottom line.** The brake knows when *human* sacrifices are unsound (AUC 0.85 on sacrifices humans actually
played, where the value head is at chance), but it barely predicts how hard humans find a puzzle once Leela's
policy and value are known (ΔR² = +0.004). A Leela-like brake does not appear in human-imitation nets (Maia-1).

| step | result | hypothesis |
|---|---|---|
| D2.1 features, 44,026 puzzles | done; sanity passes (brake on T: forgotten 0.86 vs solved 0.08) | – |
| D2.2 rating prediction | brake adds ΔR² **+0.0041 [0.0027, 0.0054]** (ridge), **+0.0022 [0.0003, 0.0042]** (GBT) to board + engine + policy/value (R² 0.48 / 0.55); beats random-unit (+0.0016 / −0.0015) and random-move (+0.0004 / −0.0008) controls | H2.1 **weak** (CI excludes 0, far below the 0.01 bar) |
| | not stronger for sacrifice puzzles (+0.0033) than others (+0.0051) | H2.2 **not supported** |
| | beyond M2, strongly braked solutions are rated *lower* than predicted (top decile −97 ± 48 Elo, non-sacrifice) | – |
| D2.3 human games | 1,204 supported sacrifice candidates. Brake AUC **0.850** [0.827, 0.870] (engine games 0.83); on the 312 the human played, 0.849 [0.78, 0.91] vs value 0.49. But policy-without-brake is also 0.85 | H2.3 **supported**; the brake is not uniquely informative in human play |
| D2.4 Maia | gate passes (Maia-1 converts; human-move match 46.5 / 51.6 / 53.0%). Top channels recover few failures and break as many solved puzzles as random channels do; no square-local effect | H2.4 **not supported** (weak test: CNN channels ≠ FFN neurons) |

**For the paper.** D2.3 closes D1's "engine games only" caveat: the brake's game-vs-puzzle split holds in human
play. D2.2 is a clean negative. Human difficulty is mostly explained by the policy's own probability for the
solution; the brake's residual contribution is tiny and points the "wrong" way (engine-suspicious solutions are
not extra-hard for people).

**Deviations.** Stockfish depth profile capped at 16 (plan: 20) for time. Value read without D1's extra softmax.

**Next (if pursued).** Maia-3 (transformer, Hugging Face) for a proper H2.4 test; a human-move-prediction
target (does the brake predict which sacrifices humans *avoid*?) using the D2.3 `played` column with more
positions.
