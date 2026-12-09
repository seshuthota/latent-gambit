"""Build research/EXPLAINER.html: a self-contained, plain-language explainer of Directions 1-5."""
import base64
from pathlib import Path

R = Path("/home/curious/Documents/hermes-projects/latent-gambit/research")


def img(p, alt, cap):
    b = base64.b64encode((R / p).read_bytes()).decode()
    return f'<figure><img alt="{alt}" src="data:image/png;base64,{b}"><figcaption>{cap}</figcaption></figure>'


def bars(title, rows, maxv=1.0, fmt="{:.2f}", legend=None, ref=None, unit=""):
    """rows: list of (group label, [(series idx, label, value)]). Horizontal grouped bars, CSS only."""
    h = [f'<div class="chart" role="figure" aria-label="{title}"><div class="ctitle">{title}</div>']
    if legend:
        h.append('<div class="legend">' + "".join(f'<span><i class="sw s{i}"></i>{l}</span>' for i, l in legend) + "</div>")
    for g, items in rows:
        h.append(f'<div class="grp"><div class="glab">{g}</div>')
        for i, lab, v in items:
            w = max(0.0, min(1.0, v / maxv)) * 100
            h.append(f'<div class="row" tabindex="0"><div class="track">'
                     f'<div class="bar s{i}" style="width:{w:.1f}%"></div>'
                     + (f'<div class="ref" style="left:{ref / maxv * 100:.1f}%"></div>' if ref is not None else "")
                     + f'</div><div class="val">{fmt.format(v)}{unit}</div>'
                     f'<div class="tip">{g} · {lab}: <b>{fmt.format(v)}{unit}</b></div></div>')
        h.append("</div>")
    if ref is not None:
        h.append(f'<div class="refnote">dashed line = {fmt.format(ref)}{unit} (coin flip)</div>' if ref == 0.5 else "")
    tbl = "".join(f"<tr><td>{g}</td><td>{lab}</td><td>{fmt.format(v)}{unit}</td></tr>" for g, it in rows for i, lab, v in it)
    h.append(f'<details><summary>Show as table</summary><table><tr><th>group</th><th>series</th><th>value</th></tr>{tbl}</table></details></div>')
    return "".join(h)


CSS = """
:root{--surface:#ffffff;--surface2:#f6f5f2;--text:#191919;--text2:#5e5e5e;--rule:#e3e1dc;--grid:#ecebe7;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--accent:#257de0;--good:#008a17;--warn:#b45309}
@media (prefers-color-scheme: dark){:root{--surface:#191919;--surface2:#232323;--text:#efefef;--text2:#a3a3a3;--rule:#383838;--grid:#2c2c2c;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--accent:#338ced;--good:#0aac23;--warn:#f59e0b}}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 22px 80px}
nav{position:sticky;top:0;background:var(--surface);border-bottom:1px solid var(--rule);z-index:5}
nav div{max-width:860px;margin:0 auto;padding:8px 22px;display:flex;gap:14px;flex-wrap:wrap;font-size:14px}
nav a{color:var(--text2);text-decoration:none}nav a:hover{color:var(--accent)}
h1{font-size:32px;line-height:1.2;margin:8px 0 6px}
h2{font-size:24px;margin:56px 0 8px;padding-top:12px;border-top:2px solid var(--text)}
h3{font-size:18px;margin:28px 0 6px}
.sub{color:var(--text2);margin:0 0 20px}
.kicker{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--text2)}
.box{background:var(--surface2);border-left:4px solid var(--accent);padding:14px 18px;margin:18px 0;border-radius:4px}
.box.warn{border-left-color:var(--warn)}
.box p{margin:6px 0}
.tldr li{margin:6px 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin:12px 0}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--rule);vertical-align:top}
th{color:var(--text2);font-weight:600}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
figure{margin:20px 0}figure img{width:100%;border:1px solid var(--rule);border-radius:4px;background:#fff}
figcaption{font-size:14px;color:var(--text2);margin-top:6px}
.chart{margin:20px 0;padding:14px 16px;border:1px solid var(--rule);border-radius:6px}
.ctitle{font-weight:600;margin-bottom:6px}
.legend{display:flex;gap:16px;font-size:13px;color:var(--text2);margin-bottom:8px;flex-wrap:wrap}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.grp{margin:10px 0}.glab{font-size:14px;margin-bottom:3px}
.row{display:flex;align-items:center;gap:8px;margin:3px 0;position:relative;outline:none}
.track{flex:1;height:16px;position:relative;background:linear-gradient(90deg,var(--grid) 1px,transparent 1px) 0 0/25% 100%}
.bar{height:100%;border-radius:0 4px 4px 0}
.s1{background:var(--s1)}.s2{background:var(--s2)}.s3{background:var(--s3)}
.ref{position:absolute;top:-3px;bottom:-3px;border-left:2px dashed var(--text2)}
.val{width:64px;font-size:13px;font-variant-numeric:tabular-nums;color:var(--text)}
.tip{display:none;position:absolute;left:0;top:-30px;background:var(--text);color:var(--surface);font-size:12px;padding:3px 8px;border-radius:4px;white-space:nowrap;z-index:3}
.row:hover .tip,.row:focus .tip{display:block}
.row:hover .bar,.row:focus .bar{filter:brightness(1.1)}
.refnote{font-size:12px;color:var(--text2)}
details{margin-top:8px;font-size:13px;color:var(--text2)}
.stages{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:16px 0}
.stage{border:1px solid var(--rule);border-radius:6px;padding:12px;font-size:14px}
.stage b{display:block;font-size:15px;margin-bottom:4px}
.stage .when{color:var(--text2);font-size:12px}
@media (max-width:640px){.stages{grid-template-columns:1fr}}
.gloss dt{font-weight:600;margin-top:10px}.gloss dd{margin:2px 0 0 0;color:var(--text)}
.verdict{display:inline-block;white-space:nowrap;font-size:12px;font-weight:600;padding:1px 8px;border-radius:10px;border:1px solid currentColor}
.yes{color:var(--good)}.no{color:var(--warn)}.mid{color:var(--text2)}
.vid video{width:100%;border-radius:6px;border:1px solid var(--rule);background:#191919}
footer{margin-top:60px;font-size:13px;color:var(--text2)}
code{font-size:13px;background:var(--surface2);padding:1px 4px;border-radius:3px}
"""

auc_chart = bars(
    "How well does each signal tell a bad sacrifice from a good one? (AUC: 0.5 = coin flip, 1.0 = perfect)",
    [("Engine games (CCRL)", [(1, "brake", 0.83), (2, "value head", 0.63)]),
     ("Human games (Lichess)", [(1, "brake", 0.85), (2, "value head", 0.49)]),
     ("Hard puzzles", [(1, "brake", 0.50), (2, "value head", 0.93)])],
    legend=[(1, "the brake (30 neurons)"), (2, "the value head")], ref=0.5)

five_chart = bars(
    "Forgotten puzzles recovered by switching off 30 neurons, in five different networks",
    [("lc0-original (D1 net)", [(1, "top-30 brake", 72), (2, "30 random", 9)]),
     ("BT3", [(1, "top-30 brake", 72), (2, "30 random", 10)]),
     ("T3", [(1, "top-30 brake", 77), (2, "30 random", 8)]),
     ("T1-512", [(1, "top-30 brake", 75), (2, "30 random", 2)]),
     ("T1-256", [(1, "top-30 brake", 71), (2, "30 random", 9)])],
    maxv=100, fmt="{:.0f}", unit="%", legend=[(1, "the 30 brake neurons"), (2, "30 random neurons")])

fix_chart = bars(
    "Fresh hard puzzles solved (5,000 puzzles; the network alone solves 70.1%)",
    [("check top 3 moves", [(2, "value check", 89.42), (1, "brake off + value check", 93.04)]),
     ("check top 4 moves", [(2, "value check", 92.78), (1, "brake off + value check", 94.64)]),
     ("check top 5 moves", [(2, "value check", 94.18), (1, "brake off + value check", 95.40)])],
    maxv=100, fmt="{:.1f}", unit="%", legend=[(2, "value check alone"), (1, "release the brake, then value check")])

gate_chart = bars(
    "D5: who should decide the move? Puzzle solving (fresh hard puzzles, first move)",
    [("Always trust the policy", [(1, "solve", 73.4)]),
     ("Always trust the value check", [(1, "solve", 96.3)]),
     ("Value check only when it is confident (gate)", [(1, "solve", 96.1)])],
    maxv=100, fmt="{:.1f}", unit="%")
gate_cost = """<table><tr><th>Who decides</th><th>Puzzles solved (fresh hard)</th><th>Normal-game cost per position</th><th>Normal-game moves changed</th></tr>
<tr><td>Always the policy</td><td class="n">73.4%</td><td class="n">0 (baseline)</td><td class="n">0%</td></tr>
<tr><td>Always the value check</td><td class="n">96.3%</td><td class="n">3.8 cp worse</td><td class="n">36%</td></tr>
<tr><td>Value check only when confident</td><td class="n"><b>96.1%</b></td><td class="n"><b>0.2 cp better</b></td><td class="n">9%</td></tr></table>"""
dose_chart = bars(
    "D4.5b: fine-tuning with different shares of puzzles (mean of 3 seeds)",
    [("Original network", [(1, "brake puzzle AUC", 0.52), (2, "held-out puzzles solved", 0.70)]),
     ("0% puzzles (normal games only)", [(1, "brake puzzle AUC", 0.64), (2, "held-out puzzles solved", 0.55)]),
     ("10% puzzles", [(1, "brake puzzle AUC", 0.93), (2, "held-out puzzles solved", 0.91)]),
     ("30% puzzles", [(1, "brake puzzle AUC", 0.94), (2, "held-out puzzles solved", 0.94)]),
     ("100% puzzles", [(1, "brake puzzle AUC", 0.94), (2, "held-out puzzles solved", 0.97)])],
    legend=[(1, "brake's skill at spotting bad puzzle sacrifices (AUC)"), (2, "share of new puzzles solved")])

dose_cost = bars(
    "…and the cost in normal games (centipawns lost per position vs the original)",
    [("0% puzzles", [(2, "cost", 4.5)]), ("10% puzzles", [(2, "cost", 5.5)]), ("30% puzzles", [(2, "cost", 6.5)]), ("100% puzzles", [(2, "cost", 33.3)])],
    maxv=40, fmt="{:.1f}", unit=" cp")

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>The brake inside Leela: a plain-language explainer</title><style>{CSS}</style></head><body>
<nav><div><a href="#top">Video</a><a href="#tldr">Summary</a><a href="#basics">Basics</a><a href="#d1">1 · The brake</a><a href="#d2">2 · Humans</a>
<a href="#d3">3 · Other networks</a><a href="#d4">4 · Where it comes from</a><a href="#d5">5 · Who decides</a><a href="#fixes">Fixes</a>
<a href="#limits">Limits</a><a href="#glossary">Glossary</a></div></nav>
<main id="top">
<div class="kicker">Research explainer · Directions 1–5 · 1–9 December 2026</div>
<h1>The brake inside Leela</h1>
<p class="sub">How a chess AI talks itself out of brilliant moves, why it usually is right to, and where that habit comes from.</p>

<figure class="vid"><video controls preload="metadata" src="explainer/explainer.mp4"></video>
<figcaption>3-minute video version (silent, with captions). If it doesn't play, open <code>research/explainer/explainer.mp4</code> directly.</figcaption></figure>
<section id="tldr">
<div class="box">
<p><b>The story in one paragraph.</b> Leela Chess Zero is a neural network that plays chess very well. Researchers noticed that it
often <i>finds</i> the winning move of a chess puzzle partway through its "thinking", then drops it at the very last step. We found
what does the dropping: a group of about <b>30 neurons in the last layer</b> that act like a <b>brake on sacrifices</b>. The brake is
usually right: in real games it spots bad sacrifices better than the network's own position evaluator. But puzzles are full of
sacrifices that <i>look</i> bad and actually work, so there the brake is clueless and costs Leela the puzzle. The brake is learned from
the games the network trains on: it isn't there at the start of training, it appears after the network learns basic play, and a few
thousand puzzle examples are enough to retrain it.</p></div>
<h3>The ten key findings</h3>
<ol class="tldr">
<li><b>A tiny brake causes the forgetting.</b> Switching off 30 of 1,024 last-layer neurons brings back 75% of "forgotten" puzzle moves and breaks no solved puzzles.</li>
<li><b>It acts on one square.</b> It fires on the target square of our own forcing move (a capture or check), not on the opponent's threats.</li>
<li><b>Every Leela network tested has one.</b> Five different networks each have their own 30-neuron brake (71–77% recovery; 30 random neurons: 2–10%).</li>
<li><b>It is right in games and blind on puzzles.</b> AUC 0.83 in engine games and 0.85 in human games, but 0.50 (coin flip) on puzzles. The value head shows the opposite pattern.</li>
<li><b>A cheap fix works.</b> Letting the value head double-check the top few moves solves 95–96% of puzzles at little or no cost in normal play.</li>
<li><b>Humans:</b> the brake knows when human sacrifices are unsound, but it barely predicts which puzzles humans find hard.</li>
<li><b>Other networks share a vocabulary but not the brake's neurons.</b> About a quarter of last-layer neurons have a twin in every network. The brake units aren't among them: each network builds its brake from different neurons.</li>
<li><b>It is learned from the training data.</b> Fine-tuning on puzzles rewires it within 2,000 steps, and 10% puzzles in the mix is enough.</li>
<li><b>It forms in stages.</b> In a run trained from scratch there is no brake at the start. A rough version appears first, then the sharp, sacrifice-specific brake forms.</li>
<li><b>No hidden referee.</b> The network has no internal signal for "trust the value head here", but the value head's own confidence works as a simple switch.</li>
</ol>
</section>

<section id="basics">
<h2>0 · The basics you need</h2>
<h3>How Leela picks a move</h3>
<p>Leela looks at a chess position and passes it through <b>15 layers</b> of computation (a "transformer"). Each of the 64 squares
of the board gets its own running summary that is updated layer by layer. At the end, two "heads" read the result:</p>
<ul>
<li>the <b>policy head</b> gives a score to every legal move ("how promising does this move look?");</li>
<li>the <b>value head</b> estimates who is winning ("how good is this position for me?").</li>
</ul>
<p>Each layer contains an <b>FFN</b> (feed-forward network): a bank of about 1,000–1,500 small units we call <b>neurons</b>. The last one is
called <b>FFN14</b> (layers are counted from 0).</p>

<h3>"Forgotten" puzzles</h3>
<p>A trick called the <b>logit lens</b> lets us read off which move the network would pick if it stopped one layer early.
In many puzzles the answer one layer before the end is the <b>right move</b>, but the final answer is <b>wrong</b>. A 2025 paper
(Sandmann et al.) called these <b>forgotten puzzles</b> and blamed "learned safety priors" in the last layer, without finding them.
Our starting question was: <b>what exactly does the forgetting, and is it a bug or a feature?</b></p>

<h3>How we test things</h3>
<ul>
<li><b>Switching off ("ablating") neurons:</b> set chosen neurons to zero and see what changes. If the right move comes back, those neurons were pushing it down.</li>
<li><b>Random control:</b> always compare with switching off the same number of <i>random</i> neurons.</li>
<li><b>Stockfish:</b> a strong chess engine used as the referee for whether a move is actually good, measured in <b>centipawns (cp)</b>; 100 cp ≈ one pawn.</li>
<li><b>AUC:</b> a score from 0.5 (coin flip) to 1.0 (perfect) for how well a signal separates two groups, e.g. bad from good sacrifices.</li>
<li><b>Honest splits:</b> we pick neurons on one half of the puzzles and report results on the other half, so we aren't grading our own homework.</li>
</ul>
</section>

<section id="d1">
<h2>1 · Direction 1: finding the brake</h2>
<p class="sub">31 experiments on one Leela network. Question: which parts of the network override the right move, what do they react to, and are they right?</p>

<h3>A small set of neurons does it</h3>
<p>We ranked the 1,024 last-layer neurons by how much each one pushes the right move down in forgotten puzzles. Switching off the
<b>top 30</b> brings back <b>75%</b> of forgotten moves and breaks <b>0</b> puzzles the network already solves. Thirty random neurons
bring back almost nothing. The paper's own fix (a "steering vector") turned out to work mainly by silencing these same neurons. We call them <b>the brake</b>.</p>
{img("d1/report/figures/fig2_topk.png", "Forgotten puzzles recovered vs number of neurons switched off", "Left: switching off more brake neurons (blue) recovers more forgotten puzzles; random neurons (grey) barely help. Right: the cost is changing the move in normal games; beyond about 30 neurons the cost climbs fast.")}

<h3>What the brake reacts to</h3>
<ul>
<li>It fires on the <b>target square of our own forcing move</b>: the square where our rook or queen would capture or give check, especially if that square is attacked by the opponent and not defended by us. In other words, <b>sacrifices</b>.</li>
<li>It does <b>not</b> track the opponent's threats (correlation −0.04 with the paper's "opponent threats" concept). The paper's explanation was a stand-in, not the real mechanism.</li>
<li>Its effect is focused: it pushes down that exact move (+1.10 logit), moves to the same square a little (+0.32), and other moves almost not at all (+0.04).</li>
<li>About 10 neurons one layer earlier (FFN13) work as a <b>sacrifice detector</b> that feeds the brake: "a rook or queen lands, with capture or check, on a square the opponent controls".</li>
</ul>
{img("d1/report/figures/fig6_meeting_point.png", "Brake acts on the tactical target square", "Left: releasing the brake only on the tactical move's target square gives almost the full effect (+1.09 of +1.20). Right: the network's look-ahead and the brake work independently; both write into that same square, and whichever is stronger wins.")}

<div class="box"><p><b>The picture:</b> two signals meet on one square. The network's <b>look-ahead</b> (attention heads that check what
happens a few moves later) says "this sacrifice works". The <b>brake</b> says "sacrifices like this usually fail". When the brake wins,
the puzzle is forgotten.</p></div>

<h3>Why some puzzles are forgotten and others are solved</h3>
<p>Forgotten puzzles have a <b>1.6× stronger brake</b> and <b>weaker support</b> for the right move, in roughly equal parts.
Part of the stronger brake comes simply from what is on the target square (e.g. which piece gets captured); the rest is computed in the last few layers.</p>

<h3>The same brake in five networks</h3>
<p>We repeated the search in five Leela networks of different sizes and generations. Every one has a 30-neuron last-layer brake
that acts on the target square.</p>
{five_chart}

<h3>Is the brake right?</h3>
<p>This is the central result. We collected positions where a sacrifice is a serious candidate, asked Stockfish whether it actually
works, and checked how well the brake's strength predicts "this sacrifice is bad".</p>
{auc_chart}
<ul>
<li><b>In real games the brake is a good judge</b>: better than Leela's own value head. It has learned what makes sacrifices fail in practice.</li>
<li><b>On puzzles it is a coin flip.</b> Puzzles are chosen precisely because the sacrifice looks bad but works, so the brake's experience is useless there.</li>
<li><b>The value head is the mirror image</b>: weak in games, excellent on puzzles (0.93), because it looks one move deeper.</li>
<li>The same pattern holds in two other networks (T3, BT3). The human-game bar comes from Direction 2.</li>
</ul>
<div class="box"><p><b>So forgetting isn't a bug.</b> Forgotten puzzles are what happens when a specialist trained on real-game statistics meets unusual
positions, and nothing in the network asks the component that would get them right.</p></div>
</section>

<section id="d2">
<h2>2 · Direction 2: the brake and human players</h2>
<p class="sub">Question: does the brake predict which puzzles <i>humans</i> find hard, and does it work on human games?</p>
<table>
<tr><th>Test</th><th>Result</th><th>Verdict</th></tr>
<tr><td>Does the brake predict a puzzle's human difficulty rating (44,026 Lichess puzzles)?</td><td>It adds almost nothing once Leela's policy and value are known (explained variance +0.4 percentage points; we hoped for ≥ 1).</td><td><span class="verdict no">weak</span></td></tr>
<tr><td>Is that effect stronger for sacrifice puzzles?</td><td>No (+0.33 vs +0.51 points).</td><td><span class="verdict no">no</span></td></tr>
<tr><td>Does the brake spot bad sacrifices in <b>human</b> games?</td><td>Yes: AUC <b>0.85</b>, same as engine games. On sacrifices humans actually played: 0.85 vs value head 0.49.</td><td><span class="verdict yes">yes</span></td></tr>
<tr><td>Do human-imitation networks (Maia) have a similar brake?</td><td>No sign of one (weak test: Maia-1 is a different kind of network).</td><td><span class="verdict mid">not found</span></td></tr>
</table>
<p><b>Takeaway:</b> the brake's "good in games, blind on puzzles" split holds in human play too. But what humans find hard is mostly explained by
how unlikely the network finds the solution, not by the brake.</p>
</section>

<section id="d3">
<h2>3 · Direction 3: what do different networks share?</h2>
<p class="sub">Question: are there last-layer neurons that every network has, and is the brake one of them?</p>
<ul>
<li><b>Yes, many shared neurons:</b> about <b>19–26%</b> of last-layer neurons in each network have a close twin (correlation &gt; 0.5) in all four other networks. Chance level after a random rotation: at most 2.5%.</li>
<li><b>What they are:</b> mostly simple bookkeeping, like "my knight is on this square", "my king's zone", or "empty square". It is the shared vocabulary that the move-scoring head needs.</li>
<li><b>Shared neurons matter more:</b> switching one off changes 2–4× more moves than a random neuron.</li>
<li><b>The brake is not shared:</b> brake neurons are only typically universal. Each network built <i>its own</i> brake from different neurons.</li>
<li><b>Translation works:</b> a simple linear map converts one network's last layer into another's well enough that the target network plays its own move 85–94% of the time. But transplanting one network's brake values into another made it <i>solve more</i> puzzles, not forget them.</li>
</ul>
<div class="box"><p><b>Takeaway:</b> the brake is a <b>convergent function</b>. Every network ends up with one, but each builds it from its own parts,
like different species evolving eyes separately.</p></div>
</section>

<section id="d4">
<h2>4 · Direction 4: where does the brake come from?</h2>
<p class="sub">Question: when does the brake form during training, and is it learned from the data?</p>

<h3>4a · Along a real training run (Lc0 run 1, 12 snapshots)</h3>
<ul>
<li>The brake is already there at the first snapshot (477k training steps) and stays about the same size; its neurons slowly settle into their final set.</li>
<li><b>More training did not make it a better judge.</b> Its skill at spotting bad game sacrifices was highest early (AUC 0.78), dropped mid-run (0.61) and partly recovered (0.72). It tracked how narrowly the brake fires on sacrifice squares (correlation 0.89).</li>
<li>Caveat: this run started from an already pretrained network, so it can't show the first appearance. That is what 4c is for.</li>
<li>Counting how often sacrifices worked in the network's own practice games did not explain anything (a weak test).</li>
</ul>

<h3>4b · Can we retrain the brake? (the causal test)</h3>
<p>We fine-tuned the network for 2,000 steps on puzzles, where sacrifices usually <i>work</i>. Result: the same 30 neurons turned from
"blind on puzzles" (AUC 0.52) into a <b>good puzzle judge (0.94)</b>, and held-out puzzle solving jumped from 70% to 97%. But normal-game play
got worse by 29 cp per position. A control fine-tune on normal games did none of this.</p>
<p>We then repeated it with <b>3 random seeds</b> and <b>different shares of puzzles</b> in the training mix:</p>
{dose_chart}
{dose_cost}
<ul>
<li><b>Seeds agree</b> to within 0.02, so the result is solid.</li>
<li><b>A little puzzle data is enough:</b> 10% puzzles already flips the brake to a puzzle judge (0.93).</li>
<li><b>The big cost came from leaving out normal games, not from the puzzles.</b> With 30% puzzles and 70% normal games, normal-play cost is only 6.5 cp; with puzzles only, it is 33 cp.</li>
</ul>
{img("d4/figs/d4_5b_dose.png", "Dose curve", "Each dot is one seed. From left: brake skill on engine games, brake skill on puzzles, share of new puzzles solved, and normal-game cost. The dashed line is the original network.")}

<h3>4c · Watching it form from scratch (Lc0 run 3)</h3>
<p>Run 3 restarts from random weights (we checked: its weights are unrelated to the earlier network). We followed 14 snapshots as the network
went from random play (solves 7% of puzzles; random moves: 3%) to decent play (40%).</p>
<div class="stages">
<div class="stage"><span class="when">Snapshots 900015–900105 · random play</span><b>1. No brake</b>No neurons act as a brake, nothing reacts to sacrifices, and it can't judge sacrifices (AUC ≈ 0.5).</div>
<div class="stage"><span class="when">Snapshots 900135–900200 · learning basics</span><b>2. A rough "veto"</b>A group of neurons starts blocking moves and already judges game sacrifices well (AUC 0.67–0.72), but it isn't aimed at the sacrifice square.</div>
<div class="stage"><span class="when">Snapshots 900225–900434 · getting stronger</span><b>3. The real brake</b>It becomes sacrifice-specific and aimed at the target square, like the D1 brake, and its final neurons appear. Brief over-braking at first; then play recovers.</div>
</div>
{img("d4/figs/d4_6_scratch.png", "From-scratch run", "Top: puzzle solving, size of the forgotten group, and how much switching off 30 neurons helps (blue) compared with 30 random neurons (orange). Bottom: how much the brake reacts to sacrifice squares, how similar its neurons are to the final ones, and its skill at judging sacrifices.")}
<div class="box"><p><b>Takeaway:</b> the brake is <b>learned, not built in</b>. It appears once the network can play a little, sharpens in two steps,
and is set by the kind of positions it trains on. Change the data and the brake changes within a few thousand examples.</p></div>
</section>

<section id="d5">
<h2>5 · Direction 5: policy vs value, and who should decide?</h2>
<p class="sub">Question: when the policy and value head disagree, who is right, and can the network tell?</p>
<ul>
<li><b>They disagree often:</b> in 37% of engine-game positions, 27% of human-game positions and 25% of puzzles.</li>
<li><b>Who wins depends on the setting:</b> in games it is about 50/50; in puzzles the value head is right <b>97%</b> of the time.</li>
<li><b>The value head wins on sacrifices and checks</b>, exactly the moves the brake suppresses.</li>
<li><b>No hidden referee:</b> we looked for a signal inside the network saying "trust the value head now". What we found mostly just detected "this is a puzzle" vs "this is a game". The search was stopped as planned.</li>
<li><b>A simple switch works instead:</b> use the value head's choice only when it is clearly more confident (margin &gt; 0.05).</li>
</ul>
{gate_chart}
{gate_cost}
<p>The confident-only switch keeps almost all of the puzzle gain and costs nothing in normal games (it slightly improves them: −0.2 cp).</p>
</section>

<section id="fixes">
<h2>Practical fixes we found</h2>
<p>All of these need no search, just a few extra network evaluations per move.</p>
{fix_chart}
<table>
<tr><th>Method</th><th>Puzzles</th><th>Normal-game cost</th></tr>
<tr><td>Network alone</td><td class="n">88.6% (10k set)</td><td class="n">—</td></tr>
<tr><td>The paper's steering fix</td><td class="n">92.4%</td><td class="n">changes 20% of moves</td></tr>
<tr><td>Value head checks top 3 moves, only when confident (margin 0.05–0.10)</td><td class="n"><b>95.4%</b></td><td class="n"><b>slightly better</b> than the network (+1.2 cp)</td></tr>
<tr><td>Release brake + value check (top 3), fresh hard puzzles</td><td class="n">93.0% (vs 89.4% without release)</td><td class="n">0.1–0.3 cp</td></tr>
</table>
<div class="box warn"><p><b>A bug we found and fixed along the way.</b> Some early code applied a "softmax" twice to the value head's output,
squashing its confidence about 3.6×. Results that only compared moves were unaffected. Results that used a confidence threshold were
rerun: the fixes got <i>better</i> (the 95.4% / +1.2 cp row above is the corrected number).</p></div>
</section>

<section id="limits">
<h2>What we are less sure about</h2>
<ul>
<li><b>Mostly one network in depth.</b> The detailed mechanism (Direction 1) was worked out on one network. The brake itself was confirmed in five.</li>
<li><b>Puzzles are a special world.</b> "Sound" game sacrifices may just be shallower than puzzle sacrifices, so the brake may be detecting <i>shallow</i> unsoundness.</li>
<li><b>One from-scratch run</b>, one seed, ending at a fairly weak network, with no record of exact training steps.</li>
<li><b>One fine-tuning recipe</b> (one learning rate and number of steps), although with 3 seeds and 4 doses.</li>
<li><b>Maia test was weak</b>, because Maia-1 is a different kind of network (convolutional, not a transformer).</li>
<li>Normal-play costs carry about ±0.3 cp of Stockfish noise.</li>
</ul>
<h3>Natural next steps</h3>
<ul>
<li>A longer from-scratch run with step counts, to see when the brake matures.</li>
<li>Test the confident-switch fix on all five networks and on full puzzle solutions (not just the first move).</li>
<li>A proper human-network test (Maia-3, a transformer).</li>
<li>Write the paper: <i>"How a chess network's safety prior is built: one small circuit in five networks, accurate in games, blind on puzzles."</i></li>
</ul>
</section>

<section id="glossary">
<h2>Glossary</h2>
<dl class="gloss">
<dt>Leela / Lc0</dt><dd>Leela Chess Zero, an open-source chess engine built around a neural network trained by playing itself.</dd>
<dt>Policy head / value head</dt><dd>The two outputs: "which moves look good" and "who is winning".</dd>
<dt>Layer, FFN, neuron</dt><dd>The network has 15 layers; each has a feed-forward bank of ~1,000 units ("neurons"). FFN14 is the last one.</dd>
<dt>Logit lens</dt><dd>Reading the network's preferred move from an earlier layer, as if it stopped thinking early.</dd>
<dt>Forgotten puzzle</dt><dd>The earlier layer has the right move, the final output does not.</dd>
<dt>The brake</dt><dd>The ~30 last-layer neurons that push the right move down in forgotten puzzles.</dd>
<dt>Ablation / switching off</dt><dd>Setting neurons to zero to see what they were doing.</dd>
<dt>Sacrifice</dt><dd>Moving a piece where it can be taken, giving up material for an attack. "Sound" = it works; "unsound" = it fails.</dd>
<dt>AUC</dt><dd>How well a score separates two groups: 0.5 = coin flip, 1.0 = perfect.</dd>
<dt>Centipawn (cp)</dt><dd>1/100 of a pawn: Stockfish's unit for how much a move loses.</dd>
<dt>Fine-tuning</dt><dd>Training an already-trained network a bit more on new data.</dd>
<dt>Seed</dt><dd>The random starting choice of a training run; repeating with several seeds checks the result isn't luck.</dd>
<dt>McNemar test / bootstrap CI</dt><dd>Standard statistics: the first checks whether two methods solve different puzzles more than chance would; the second gives a ±range for a number.</dd>
</dl>
</section>

<footer>Built locally from <code>research/d1</code>–<code>d5</code>, <code>d1_fix</code> (RESULTS.md and MORNING files). All numbers are held-out results from those files.
Detailed tables: <code>research/d1/REPORT_direction1.md</code>, <code>research/d4/RESULTS.md</code>.</footer>
</main></body></html>"""
(R / "EXPLAINER.html").write_text(html)
print(len(html) // 1024, "KB")
