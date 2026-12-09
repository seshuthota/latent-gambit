# Literature review before drafting (2026-12-09)

This is a first pass from web search and abstracts. Read each paper's full text before citing specific numbers.
Items marked **(abstract only)** were checked against the arXiv abstract page and nothing more. Items marked
**(search snippet only)** were seen only in search results; verify their authors and claims.

## Closest prior work

**Sandmann, Lapuschkin, Samek: "The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a
Chess-Playing Neural Network"** (arXiv 2508.21380, v5 of 2026-11-03; earlier title "Iterative Inference in a
Chess-Playing Neural Network").
- Introduces *forgotten puzzles*.
- Shows look-ahead still runs on those positions.
- Shows late layers shift toward safe play.
- Steering against the safety preference recovers 71.7%.
- Model: T82-768x15x24h.
- What it leaves open, and what we add:
  - which components implement the override: the 30-unit FFN14 brake (D1 Exp 2);
  - what the brake responds to: our own forcing move's target square, not opponent threats (Exps 6, 7, 10–12);
  - whether the prior is *right*: AUC 0.83 in games, chance on puzzles (Exp 31), now split by Stockfish depth
    (D6.1);
  - whether it holds in more than one network: five networks (Exp 30, D2);
  - how it forms during training: D4;
  - a cheap fix that transfers across networks: D5, D6.2.
- **Our model differs from theirs.** D1 ran on `lc0-original` (5.23M steps, ReLU²), not on `t82-swa-7464000`
  (see the D4 caveat). The paper must say this, and should ideally report the headline brake numbers on their
  exact net as well.

**Lin et al.: "Tracing the Thought of a Grandmaster-level Chess-Playing Transformer"** (arXiv 2604.10158, Apr
2026) **(abstract only)**.
- Builds transcoders and low-rank sparse attention (Lorsa) replacement layers for LC0's MLP and attention
  modules.
- Traces "reasoning pathways" through them, with a case study and steering interventions. Code is at
  github.com/JacklE0niden/Leela-SAEs.
- Argues that individual neurons are uninterpretable and works at feature level.
- Contrast for us: the brake is a *neuron-level* finding. A small, fixed set of 30 units gives a large, selective
  causal effect, so we should explain why neuron-level analysis works here. A possible reason is that the effect
  lives in the last FFN, which feeds the policy directly (D1 Exp 1).
- It may be worth checking whether their transcoder features on the last FFN contain a brake-like feature. That
  check is optional.

**Jenner et al.: "Evidence of Learned Look-Ahead in a Chess-Playing Neural Network"** (NeurIPS 2024, arXiv
2406.00877).
- Leela represents future moves of the optimal line, and these representations are causally important.
- Specific attention heads move information from t3 to t1.
- Our Exp 7 relay heads (L12H12, L13H3) correspond to this mechanism. We show the brake is largely independent of
  it.

**Cruz: "Understanding the learned look-ahead behavior of chess neural networks"** (arXiv 2505.21552)
**(search snippet only)**. Extends look-ahead to up to about 7 plies and finds it context-dependent.

## Concept and training dynamics (relevant to D4)

- **McGrath et al.: "Acquisition of Chess Knowledge in AlphaZero"** (PNAS 2022, arXiv 2111.09259).
  - Uses sparse probes for human concepts across training and depth ("what-when-where").
  - Material is learned first; king safety and mobility come later.
  - Concepts were consistent across two runs.
  - D4 is the mechanistic counterpart: one circuit's emergence across checkpoints. D4.6 shows it absent at
    initialisation, then a diffuse veto, then the D1-type brake.
- **Schut et al.: "Bridging the Human–AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero"** (arXiv
  2310.16410) **(search snippet only)**. Finds novel concept vectors and teaches them to grandmasters. Background only.

## Neuron-level analogues in language models

- **Gurnee et al.: "Universal Neurons in GPT2 Language Models"** (arXiv 2401.12181, TMLR 2024).
  - Late-layer *suppression neurons* push down coherent sets of tokens and sit later than prediction neurons.
  - Some neurons are universal across seeds.
  - The brake is a suppression-style unit set in the final layer, and it is universal across five Lc0 networks.
    That is a natural analogy to draw.
- **Lad et al.: "The Remarkable Robustness of LLMs: Stages of Inference?"** (arXiv 2406.19384) **(search snippet only)**. Describes a final "residual sharpening" stage with more suppression than prediction neurons. This
  matches our "late layer overrides middle-layer answer" framing.
- Follow-up on universal-neuron persistence across checkpoints: arXiv 2508.00903 **(search snippet only)**. Relevant to
  D4.

## Sparse dictionary work on chess models (background)

- Poupart: contrastive SAEs on Leela planning (arXiv 2406.04028), preliminary.
- Karvonen et al.: "Measuring Progress in Dictionary Learning ... Board Game Models" (arXiv 2408.00113), on
  chess and Othello language models, not Leela.

## Searchless play and policy/value arbitration (relevant to D5, D6.2)

- **Ruoss et al.: "Grandmaster-Level Chess Without Search"** (arXiv 2402.04494).
  - Searchless transformers.
  - Playing by value (trying every move) beats playing by policy.
  - Our gate sits between the two. It uses the value head only to check the policy's top 5, and only acts when the
    value is confident, which keeps ordinary play unchanged.
- **Monroe & Chalmers: "Mastering Chess with a Transformer Model"** (arXiv 2409.12272). Lc0 transformer
  architecture (smolgen, attention policy). Cite it for the model description.
- I did not find prior work on a *margin-gated one-ply value check over the policy's top-k* as a puzzle fix, or
  on the policy/value complementary-blind-spot finding. Search more specifically (Lc0 dev blog and Discord
  write-ups, MCTS policy-prior calibration literature) before claiming novelty.

## Human-difficulty and skill (relevant to D2)

- Maia line: Maia-3 skill-conditioned work.
  - Litman: "Increasing Skill Level Recruits Deeper Attention Layers in a Frozen Chess Transformer" (arXiv
    2609.23917) **(search snippet only)**.
  - "Playing Dumb: How a Chess Transformer Simulates Users Across Skill Levels" (arXiv 2611.03439) **(not
    read)**.
- Check these before writing the D2 human-difficulty section.

## Novelty statement (draft)

No paper found so far does any of the following:
1. localise the forgotten-puzzle override to a small set of last-layer FFN units;
2. show that it fires on the tactical move's target square;
3. measure that it is right in games and blind on puzzles, with its game accuracy depending on refutation depth
   (D6.1);
4. show it in five networks and trace its emergence in a from-scratch run;
5. derive a cross-network, no-cost value gate from the policy/value complementarity.

The closest risk is Sandmann et al. v5's claim that priors "usually help". We supply the first measurement of
that claim.

## To do before drafting

- Read the full texts of 2508.21380 v5 and 2604.10158, and note any overlap with Exps 6–7, the target-square
  finding.
- Targeted searches:
  - "policy prior" with "sacrifice" and "MCTS" (calibration of the policy prior in AlphaZero-style engines);
  - Lc0 blog posts on tactics and puzzle performance;
  - "suppression neurons" in game-playing agents.
- Decide whether to rerun the headline brake numbers (Exps 2, 31) on `t82-swa-7464000` so the comparison with
  Sandmann et al. is on their exact network.

## Sources

- https://arxiv.org/abs/2508.21380
- https://arxiv.org/abs/2604.10158
- https://arxiv.org/abs/2406.00877
- https://arxiv.org/abs/2505.21552
- https://arxiv.org/abs/2111.09259
- https://arxiv.org/abs/2310.16410
- https://arxiv.org/abs/2401.12181
- https://arxiv.org/abs/2406.19384
- https://arxiv.org/abs/2508.00903
- https://arxiv.org/abs/2406.04028
- https://arxiv.org/abs/2408.00113
- https://arxiv.org/abs/2402.04494
- https://arxiv.org/abs/2409.12272
- https://arxiv.org/abs/2609.23917
- https://arxiv.org/abs/2611.03439
