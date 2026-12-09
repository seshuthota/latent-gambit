"""Hand-written explanations for the site. Experiments without an entry here still appear,
straight from RESULTS.md, marked as new."""

INTRO = """
<p class="lede">Leela (the D1 network, lc0-original) is a chess network that usually finds the right tactical move in its
second-to-last layer, then <b>talks itself out of it</b> in the last layer. Sandmann et al. (2025) call
these <i>forgotten puzzles</i>. They fixed many of them with a steering vector built from Stockfish's
"opponent threats" concept. <b>This project asks which parts of the network do the overriding, and
why.</b></p>
"""

STORY = [
    ("Where it happens",
     "The last block's feed-forward layer (FFN14) computes almost the entire final policy, because the "
     "block's skip connection is effectively unused. Inside it, about <b>30 of 1,024 neurons</b> carry the "
     "override. Switching them off recovers 75% of forgotten puzzles and breaks no solved ones. We call "
     "these neurons <b>the brake</b>. The paper's steering vector works mostly by silencing them."),
    ("It's a useful brake",
     "In ordinary games the brake is usually right. Where removing it changes a move, the new move is "
     "about 50 centipawns worse on average. A one-move look with the value head fixes more puzzles "
     "(95.2%) and slightly <i>improves</i> normal play, so the neurons are a finding, not a practical fix."),
    ("What it reacts to",
     "Not \"the opponent threatens me\". The brake fires on the <b>target square of our own forcing "
     "moves</b> (captures, checks, king attacks), most of all on the square of the tactical move. It "
     "pushes against moves to that square, and hardest against the specific tactical move."),
    ("Two signals, one square",
     "Look-ahead heads (L12H12, L13H3) write \"this move works\" into the target square's token. The "
     "brake writes \"don't\" into the same token. The two are largely independent; the decision depends "
     "on which one is stronger."),
    ("What feeds the brake",
     "About 10 neurons in FFN13, at the target square, act as a <b>sacrifice detector</b>: a rook or "
     "queen lands, capturing or checking, on a square the opponent controls and we don't defend. They "
     "drive about a third of the brake, in solved and forgotten puzzles alike, so they do <i>not</i> "
     "explain why some puzzles are forgotten (Exps 13, 21)."),
    ("Why some puzzles are forgotten",
     "Both effects, roughly equally: in forgotten puzzles the brake is about <b>1.6× more active</b> on "
     "the target square, <b>and</b> the direct support for the correct move is weaker, spread across "
     "most of FFN13. These results held up when re-tested with a puzzle-based baseline (Exp 14)."),
    ("Where the extra brake comes from",
     "Partly from what is on the target square itself. Giving a forgotten puzzle its solved partner's "
     "board input on that one square already lowers the brake by about a third (Exp 27). The rest is "
     "computed late, mostly in the last four blocks (encoder10 onward); an earlier reading that it "
     "\"builds up over many layers\" was mostly this board difference. Attention in the last block adds "
     "more, mainly heads <b>L14H1</b> and <b>L14H3</b>, about 20% each. The routes share a lot, so the "
     "percentages don't add up."),
    ("A practical fix, on hard puzzles",
     "Neuron and head edits alone never beat a simple value-head check of the top few moves. But "
     "<b>releasing the brake before the value check</b> helps on fresh, harder puzzles at every "
     "candidate count: 93.0% vs 89.4% (top 3), 94.6% vs 92.8% (top 4), 95.4% vs 94.2% (top 5). It "
     "gains about 60–180 puzzles for every one it loses (Exp 29). On the easier 10k set the gain is "
     "only 0.2 points."),
    ("Is the brake right?",
     "In real games, yes, and it knows something the rest of Leela doesn't. Among sacrifices Leela "
     "takes seriously, the brake's 30 neurons tell sound from unsound ones with AUC 0.83 in engine "
     "games, better than Leela's own value head (0.63). On hard puzzles the same signal is at chance "
     "(0.50), while the value head is excellent (0.93). The two have <b>complementary blind spots</b>: "
     "puzzles are exactly the sacrifices that look like the ones that fail in games, yet work (Exp 31). "
     "Without using the answer, overrides in the last layers are mostly right too: 46% vs 8% in normal "
     "games (Exp 22)."),
    ("Not just one network",
     "All five Leela networks we could load (lc0-original, BT3, T3, two T1 sizes including a 10-block one) "
     "have the same thing: 30 of 1,024 last-layer neurons whose removal restores 71–77% of first "
     "moves forgotten in the last block (random 30: 2–10%), almost no solved puzzles broken, 77–95% "
     "of the effect on the target square, firing on capturable enemy pieces (Exp 30). The paper "
     "behind this project lists \"how the priors are implemented\" and \"more than one network\" as "
     "open questions."),
]

GLOSSARY = [
    ("A", "Forgotten puzzles: correct move is #1 after encoder13, lost by the final layer (3,781)."),
    ("B", "Forgotten earlier, before encoder13. Never used to select neurons: a clean held-out test."),
    ("C", "Solved puzzles (control). Weak control: the correct move is already strongly #1."),
    ("D", "Ordinary positions from CCRL engine games, used for normal-play cost and baselines."),
    ("T / Q", "T = the correct move. Q = the move the model actually picks (runner-up, in C)."),
    ("gap", "logit(T) − logit(Q). Negative means the model prefers the wrong move. A <i>flip</i> = the sign changes."),
    ("t1, t3", "Target squares of the 1st and 3rd moves of the solution line. t1 is where everything meets."),
    ("the brake", "The top-30 FFN14 neurons that push the correct move down."),
    ("brake effect", "How much the gap rises when the brake is switched off. A: +1.20, C: +0.54."),
    ("drivers", "~10 FFN13 neurons at t1 that feed the brake (Exp 10–12)."),
    ("supporters", "FFN13 neurons that support T directly. Mostly different neurons from the drivers."),
    ("encoder j / L j", "Code block encoder<i>j</i>; the paper's L<i>j</i> = residual stream after encoder <i>j</i>. LxHy = layer x, head y."),
    ("zero / mean / resample", "Ways to remove a component: set it to 0, to its average, or to its value in a random other position. Zero can mislead here (Exp 9)."),
    ("attribution", "Gradient × activation: a fast linear estimate of an ablation. Good for small changes, unreliable for big ones."),
]

TAKEAWAYS = {
    1: "FFN14 alone computes the final policy (the skip is dead). Zeroing it solves 83% of A but changes 39% of normal moves: too blunt.",
    2: "30 of FFN14's 1,024 neurons carry the override: 75% of A recovered, 0 solved puzzles broken. Steering works through them.",
    3: "Brake off raises the paper's solve rate (88.6% → 90.4–91.9%), but the changed normal-play moves are ~50 cp worse: the brake is usually right.",
    4: "A one-move value check over the top 3 beats every neuron fix (95.2%, better normal play). The neurons are not a practical lever.",
    5: "The brake mostly hits the policy, not the value head. The value head is right because it looks one move deeper.",
    6: "The brake fires on target squares of our own captures and king attacks, not on opponent threats.",
    7: "Brake and look-ahead are independent signals that meet at the target square t1. The brake's whole effect is there.",
    8: "Upstream mapping with zero ablation: FFN11–13 seemed to feed the brake (partly revised in Exp 9). Move specificity comes from the query side.",
    9: "The FFN11/12 result was a zero-ablation artifact. FFN13 at t1 is a real input, ~36–40% of the brake.",
    10: "In FFN13, brake drivers and T-supporters are mostly separate neurons. 10 drivers at t1 flip 26.5% of A, 0.1% of C.",
    11: "Drivers are fed at t1 by FFN12 and encoder13 heads that look at the from-square, the enemy king, and t3. No dedicated upstream input.",
    12: "Drivers detect a heavy piece landing en prise (capture or check on a square the opponent controls): a sacrifice detector, equally active in A and C.",
    13: "Forgotten = stronger brake (1.6×) and weaker direct support, roughly equal shares. Most of the extra brake doesn't come from FFN13 at t1.",
    14: "Re-check with a puzzle-based baseline and 5 random seeds: every Exp 9–13 claim survives. FFN11's small pull on the brake is real but small.",
    15: "A's extra brake is mostly already on the target square before the last block (54–83%; FFN13 is the biggest part). Last-block heads L14H1 and L14H3 add more.",
    16: "Group B (never used for selection) has an equally strong brake, but releasing it fixes only 31% (A: 55%): B puzzles are lost earlier. FFN13 drivers cost little in normal play.",
    17: "FFN13 drivers as a fix: cheap, but barely better than random neurons on puzzles. No improvement on the FFN14 brake; the value check still wins.",
    18: "Brake, driver and supporter activations at t1 predict forgotten vs solved at AUC 0.90 (board features: 0.72). Needs t1, i.e. knowing the answer.",
    19: "L14H1 and L14H3 each account for ~20% of the extra brake. It takes both where they look and what they read; their query-key part drives it, not smolgen.",
    20: "A head edit applied on every square (no answer needed) costs nothing in normal play but gains under 1 point of solve rate. Still behind the FFN14 brake and the value check.",
    21: "The A/C difference is already in encoder12's output at t1 (55%). Brake drivers carry almost none of it; supporters and the rest of FFN13 do. Routes overlap heavily.",
    22: "Blind test: when the last layers overturn the encoder13 favourite, Stockfish agrees with the override far more often than not (normal games 46% vs 8%, puzzles 78% vs 19%).",
    23: "The A/C difference on the target square builds up over many layers: patching encoder9's output there already closes 38%, encoder12's 53%. FFN12 and encoder12 attention matter in opposite directions.",
    24: "One direction carries about two-thirds of it. Adding it at t1 makes Leela find 72% of forgotten moves, mostly by supporting the move directly. It's not the paper's threat direction.",
    25: "The brake signal adds nothing over checking more candidates. Releasing the brake plus the top-3 value check is best so far: 95.44% vs 95.20%.",
    27: "Swapping in the solved partner's board input on the target square alone closes 36% of the brake gap: the earlier \"builds up from encoder9\" result was mostly board content. The rest is computed late (encoder10 onward).",
    28: "Not run separately: Exp 22 already gives the answer-free test (puzzles AUC 0.82, games 0.49), and Exp 31 adds a better one.",
    29: "On 5,000 fresh, harder puzzles, releasing the brake before the value check helps at every k: +3.6, +1.9, +1.2 points (95 vs 2 at k=4). On the 10k set top-5 had already edged out P4.",
    30: "The same small brake exists in all five Lc0 networks tested: top-30 last-layer neurons recover 71–77% of last-block forgotten moves (random 2–10%), break ~0 solved, act on the target square.",
    31: "Among sacrifices Leela takes seriously, the brake flags unsound ones at AUC 0.83 in engine games (value head 0.63) but is at chance on hard puzzles (value head 0.93): complementary blind spots. Same pattern in T3 and BT3.",
    26: "Matched b=4 control: a random head boost solves as many puzzles as L14H1, so that lever isn't specific. Brake-caused overrides in puzzles are 80% wrong (n=78).",
}
