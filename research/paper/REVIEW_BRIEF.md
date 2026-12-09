# Review brief: "A Brake in the Last Layer" (draft v0.1)

You are reviewing a draft research paper on mechanistic interpretability of Leela Chess Zero. Please act as a
critical reviewer for a machine-learning venue such as NeurIPS, ICLR or a mechanistic-interpretability workshop.

## What to read

- **The paper:** `research/paper/PAPER.md` (Markdown with figures in `research/paper/figs/`). The same content is
  in `research/paper/PAPER.pdf` and in the self-contained `research/paper/PAPER.html`.
- **Evidence, if you want to check a claim:**
  - each `research/dN/RESULTS.md` (append-only experiment logs with tables and caveats);
  - `research/d1/REPORT_direction1.md` (the detailed Direction 1 report);
  - `research/LITREVIEW.md` (literature checked so far).
  - Appendix A of the paper maps each section to its code and results.
- **Closest prior work:** Sandmann et al., arXiv 2508.21380 (v5). The paper builds directly on it.

## What we want from you

1. **Main claims.** Are they supported by the evidence shown? Flag any sentence that overstates a table or figure.
2. **Novelty.** Compared with Sandmann et al. (2508.21380), Lin et al. (2604.10158) and Jenner et al.
   (2406.00877), what is genuinely new, and what is incremental?
3. **Methodological weaknesses.** Consider:
   - labels (Stockfish depth 16, 50 cp);
   - selection and held-out splits;
   - network identity: the main analyses use `lc0-original`, not Sandmann et al.'s `t82-swa-7464000`;
   - first-move vs full-PV definitions;
   - small sample sizes;
   - the single from-scratch seed.
4. **Framing.** Does the depth result (Section 7, "sound or just shallow?") undercut calling the brake an
   *unsound-sacrifice detector*? Suggest better framing if so.
5. **Missing experiments or controls** a reviewer would demand, ranked by importance.
6. **Structure.** What would you cut or move to an appendix for an 8–9 page conference paper?
7. **Score and verdict** (accept, weak accept, borderline, weak reject or reject), with the two or three changes
   that would most raise it.

## Ground rules

- Treat this as confidential, unpublished work. Do not upload it, post it or share it.
- Quote section numbers and exact sentences when you criticise. Separate "wrong" from "unclear" from "would be
  nice".
- If you check a number against a `RESULTS.md`, say which file and whether it matched.
