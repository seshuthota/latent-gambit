# Future work: reviewer suggestions outside the current paper

Collected 2026-12-14 from an external review of an earlier draft (the review quoted the pre-v1 title and section
numbers). Every item here needs new experiments or a different venue, so none went into PAPER_v1 (experiments are
frozen). The paper-side fixes from the same review are in `AUDIT_LOG.md`, v1.6 addendum.

## Experiments, in the reviewer's priority order

1. **What the brake actually computes.** The reviewer ranked this first, and we agree it is the sharpest open
   question. Build controlled positions that vary one property at a time:
   - whether the move is a capture or a check;
   - whether the destination square is defended;
   - whether the opponent can take the moving piece;
   - whether the sacrifice is sound;
   - whether the refutation is immediate or deep.

   Then measure brake activation and logit effect with the other properties held fixed. The question is whether
   the brake responds to how a sacrifice looks or to what it leads to.
   - Existing pieces to start from: §6 already splits by judgement depth, and Table 1 has capture vs quiet targets
     (activation z). A matched design would separate them.
   - The paper names this in §9 ("What the brake computes").
2. **Full circuit replication on Sandmann et al.'s network.** This is already done: the reviewer's concern rests on
   the v0.4 framing. Sandmann et al. analysed `lc0-original`, which is our main network (AUDIT_LOG §0). Still
   open: the same depth of mechanism on a second network. Only the units, square locality and capture selectivity
   are measured on all six networks. The drivers and the look-ahead interaction are measured on two networks, and
   Appendix B (why particular puzzles are forgotten) on the main network only. Next steps: the Appendix B analyses
   on t82-swa, and drivers and look-ahead interaction on the four remaining networks.
3. **Sparse-feature decomposition of the brake** (in the style of Lin et al., 2026). Does the 30-unit brake map to
   one sparse feature, a few interacting features, or a distributed code? Approach: run transcoders on FFN14, then
   check how the brake units' combined effect on the output projects onto the transcoder features.
4. **Controlled training-distribution interventions.** Train otherwise identical models with different data:

   | condition | question |
   |---|---|
   | ordinary engine games | baseline brake |
   | more sound sacrifices | does the brake become less conservative? |
   | more unsound sacrifices | does it become more conservative? |
   | sound and unsound examples matched for tactical configuration | does it learn consequences rather than looks? |
   | puzzle data | does it become puzzle-aware? (partly done: D4.5 fine-tuning, 3 seeds) |

   For each, measure whether the same units change function, whether new units appear, and whether the upstream
   drivers change. Also run more from-scratch seeds: the current developmental story rests on one run (`test90`).
5. **Other domains (separate project).** Do learned priors override internally computed solutions in other models?
   Examples: a maths heuristic suppressing a computed answer, a coding model's preference redirecting a correct
   implementation, later layers of a reasoning model suppressing a valid but unconventional solution.

## Other robustness checks the reviewer asked for (all need new engine runs)

- **Stronger reference labels** on a representative subset: Stockfish at depth 20–24, and agreement across
  several engines.
- **Separate classes of failure:** immediate tactical refutations vs strategic or material disadvantage.
- **Wider threshold sweep:** more centipawn thresholds than 50, 100 and 200.
- **Gate vs MCTS in full games, and the gate inside MCTS.** This is already a stated limitation in §9.

## Research programme beyond this paper

The paper finds that the network has no internal mechanism for deciding when its own prior should be overridden.
The value head can do that job from outside (§8), and residual-stream probes for "trust the value head" found
nothing beyond the position's source (Appendix E). Open questions:
- Could such arbitration emerge during training, and where?
- Can a model be trained to recognise when its own heuristics are unreliable, instead of relying on an external
  gate?
- Does the same pattern (a learned preference overriding valid internal reasoning) appear in language models?

## Presentation, if a page-limited venue is chosen

The reviewer suggested an 8–9 page version for a conference. Keep the introduction, the brake's identification
and localisation, its interaction with look-ahead, the cross-network replication, the depth analysis, fine-tuning
and a short gate section. Move the negative results, universality details, dose curves, probe failures, checkpoint
trajectories and secondary robustness checks to the supplement.

The reviewer's title suggestion ("When Learned Priors Override Look-Ahead: …") was not adopted. It is too close to
Sandmann et al.'s subtitle.

## Housekeeping

- Done in v1.8: `d6/RESULTS.md` (the D6.3 heading) now carries a correction note.

## Done in v1.8 (freeze lifted for these two runs only)

- MCTS accounting rerun with exact node counts (D8.1). Gate vs 6-node MCTS in full games remains open.
- A puzzle set not selected by the network: the existing 10k set (D8.2/D8.3). A fresh rating-stratified Lichess
  sample is still open, if the 10k set's origin is questioned.

## v1.8.1: synthesis items 23, 25, 26, 29, 30, 34 done (see AUDIT_LOG v1.8.1); 35 needed no change

## Still open from the v1.7 internal reviews (`REVIEW_SYNTHESIS_v1.7.md`)

- Fine-tuning with unit weights (no 2× sacrifice weighting), and a non-puzzle tactical-data control.
- Mean or resample ablation on Mish networks (zeroing is not a rest state there).
- Q-based final-move selection in MCTS.
