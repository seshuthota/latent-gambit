"""Figures for the Direction 1 report (research/d1/report/figures/). Reads only results/ files.

Palette: reference data-viz palette (light). Blue = override neurons, orange = paper steering,
aqua = value-only controls, gray = baselines / everything else.
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import D1, RESULTS  # noqa: E402

OUT = D1 / "report" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHTGRAY, INK, INK2 = "#9c9c9c", "#d6d6d6", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": LIGHTGRAY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def fig1_sublayers():
    d = pd.read_csv(RESULTS / "exp1_summary.csv").set_index("condition")
    rows = [("FFN14 zeroed", "ffn14:zero"), ("FFN14 → CCRL mean", "ffn14:mean"), ("Attn14 → mean", "attn14:mean"),
            ("FFN13 → mean", "ffn13:mean"), ("FFN13 zeroed", "ffn13:zero"), ("FFN12 zeroed", "ffn12:zero"),
            ("FFN11 zeroed", "ffn11:zero")]
    series = [("Forgotten (A) recovered", lambda r: r.A_flip, BLUE),
              ("Solved (C) broken", lambda r: r.C_break, ORANGE),
              ("Normal-play top move changed", lambda r: 1 - r.D_top1_agree, AQUA)]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    y = np.arange(len(rows))
    h = 0.24
    for k, (lab, f, c) in enumerate(series):
        vals = [f(d.loc[key]) for _, key in rows]
        ax.barh(y + (k - 1) * h, vals, height=h - 0.03, color=c, label=lab)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.02), ncol=3, fontsize=8.2)
    ax.set_title("Exp 1 · Switching off one sublayer", pad=26)
    save(fig, "fig1_sublayers")


def fig2_topk():
    d = pd.read_csv(RESULTS / "exp2_topk.csv")
    st = d[d.ranking == "steering(paper)"].iloc[0]
    ov = d[d.ranking == "by_A"].sort_values("k")
    rnd = d[d.ranking.str.startswith("random")].groupby("k")[["A_flip", "B_flip", "D_top1_agree"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax = axs[0]
    ax.plot(ov.k, ov.A_flip, color=BLUE, lw=2, marker="o", ms=4, label="override neurons · A (held-out half)")
    ax.plot(ov.k, ov.B_flip, color=BLUE, lw=2, ls="--", marker="o", ms=4, label="override neurons · B (never used)")
    ax.plot(rnd.index, rnd.A_flip, color=GRAY, lw=2, marker="o", ms=4, label="random neurons · A (mean of 3)")
    ax.axhline(st.A_flip, color=ORANGE, lw=1.5, ls=":")
    ax.text(1.05, st.A_flip + 0.025, f"paper steering · A {st.A_flip:.0%}", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel("FFN14 neurons switched off (k)")
    ax.set_title("Forgotten puzzles recovered")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=1)
    ax = axs[1]
    ax.plot(ov.k, 1 - ov.D_top1_agree, color=BLUE, lw=2, marker="o", ms=4, label="override neurons")
    ax.plot(rnd.index, 1 - rnd.D_top1_agree, color=GRAY, lw=2, marker="o", ms=4, label="random neurons")
    ax.axhline(1 - st.D_top1_agree, color=ORANGE, lw=1.5, ls=":")
    ax.text(1.05, 1 - st.D_top1_agree + 0.015, f"paper steering {1 - st.D_top1_agree:.0%}", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.45)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("FFN14 neurons switched off (k)")
    ax.set_title("Normal-play top move changed")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=1)
    fig.suptitle("Exp 2 · Override neurons vs random neurons", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "fig2_topk")


def fig3_tradeoff():
    s3 = pd.read_csv(RESULTS / "exp3a_solve_rates.csv").set_index("condition")
    c3 = pd.read_csv(RESULTS / "exp3b_summary.csv").set_index("condition")
    s4 = pd.read_csv(RESULTS / "exp4_solve_rates.csv")
    c4 = pd.read_csv(RESULTS / "exp4_ccrl_cost.csv")
    s4b = pd.read_csv(RESULTS / "exp4b_solve_rates.csv")
    c4b = pd.read_csv(RESULTS / "exp4b_ccrl_cost.csv")

    def gated(s, c, prop, m=0.0):
        return (c[(c.proposer == prop) & (c.margin == m)].cp_per_position.iloc[0],
                s[(s.proposer == prop) & (s.margin == m)].solve_rate.iloc[0])

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.axvline(0, color=LIGHTGRAY, lw=1)
    ax.scatter([0], [s3.loc["clean", "solve_rate"]], s=60, color=GRAY, zorder=3)
    ax.annotate("clean", (0, s3.loc["clean", "solve_rate"]), xytext=(6, -12), textcoords="offset points", fontsize=8, color=INK2)
    ks = ["top10", "top30", "top100"]
    xs = [c3.loc[k, "cp_per_position"] for k in ks]
    ys = [s3.loc[k, "solve_rate"] for k in ks]
    ax.plot(xs, ys, color=BLUE, lw=1.5, marker="o", ms=7, label="override neurons off", zorder=3)
    for k, x, yv in zip(ks, xs, ys):
        ax.annotate(k.replace("top", "top "), (x, yv), xytext=(6, -12), textcoords="offset points", fontsize=8, color=INK2)
    gx, gy = zip(*[gated(s4, c4, k) for k in ks])
    ax.plot(gx, gy, color=BLUE, lw=1.5, ls="--", marker="o", ms=7, mfc="white", mew=2, label="override neurons off, value-gated", zorder=3)
    ax.scatter([c3.loc["steering", "cp_per_position"]], [s3.loc["steering", "solve_rate"]], s=60, color=ORANGE, zorder=3, label="paper steering")
    x, yv = gated(s4, c4, "steering")
    ax.scatter([x], [yv], s=60, facecolor="white", edgecolor=ORANGE, lw=2, zorder=3, label="paper steering, value-gated")
    for prop, lab in (("runnerup", "policy's 2nd move"), ("value_top3", "value-best of top 3")):
        x, yv = gated(s4b, c4b, prop, 0.05)
        ax.scatter([x], [yv], s=70, marker="D", color=AQUA, zorder=3,
                   label="value check only (no neurons), margin 0.05" if prop == "runnerup" else None)
        ax.annotate(lab, (x, yv), xytext=(-8, 8), textcoords="offset points", fontsize=8, color=INK2, ha="right")
    for k in ("random30", "random100"):
        ax.scatter([c3.loc[k, "cp_per_position"]], [s3.loc[k, "solve_rate"]], s=40, color=LIGHTGRAY, zorder=2,
                   label="random neurons off" if k == "random30" else None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Normal-play cost: Stockfish cp per position (right = better play)")
    ax.set_ylabel("Full-solution solve rate, 10k puzzles")
    ax.set_title("Exp 3–4 · Puzzle gain vs normal-play cost")
    ax.legend(fontsize=7.8, loc="lower left")
    save(fig, "fig3_tradeoff")


def fig4_policy_value():
    r = torch.load(RESULTS / "exp5_attr.pt", weights_only=False)
    rank = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    aP, aV = r["linearized"]["A"]
    zP, zV = (aP / aP.std()).numpy(), (aV / aV.std()).numpy()
    mask = np.zeros(len(zP), bool)
    mask[rank] = True
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.axhline(0, color=LIGHTGRAY, lw=1)
    ax.axvline(0, color=LIGHTGRAY, lw=1)
    ax.scatter(zP[~mask], zV[~mask], s=10, color=LIGHTGRAY, label="other 994 neurons")
    ax.scatter(zP[mask], zV[mask], s=28, color=BLUE, edgecolor="white", lw=0.8, label="top-30 override neurons")
    ax.set_xlabel("effect on policy gap if switched off (z)")
    ax.set_ylabel("effect on root value if switched off (z)")
    ax.set_title("Exp 5 · Policy vs value, per neuron (forgotten A)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "fig4_policy_value")


def fig5_squares():
    e = pd.read_csv(RESULTS / "exp6_square_enrichment.csv")
    a = e[e.set == "A"].set_index("category")
    cats = ["T_to", "opp_piece_attacked", "opp_king_zone", "opp_piece", "Q_to", "empty", "Q_from", "T_from",
            "own_king_zone", "own_piece_attacked", "own_piece"]
    labels = ["tactical move's target", "opp. piece we attack", "opp. king zone", "opp. piece", "quiet move's target",
              "empty", "quiet move's origin", "tactical move's origin", "own king zone", "own attacked piece", "own piece"]
    neu = [c for c in a.columns if c.startswith("n")]
    M = a.loc[cats, neu].values.astype(float)
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    norm = matplotlib.colors.LogNorm(vmin=0.1, vmax=50)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bl", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    im = ax.imshow(M, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(neu)), [n.replace("n", "#") for n in neu], fontsize=8)
    ax.set_yticks(range(len(cats)), labels, fontsize=8.5)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=6.8,
                    color="white" if v > 8 else INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("activation share ÷ area share (log)", color=INK2)
    ax.set_title("Exp 6 · Where the top-10 override neurons fire (forgotten A)")
    save(fig, "fig5_squares")


def fig6_meeting_point():
    sq = pd.read_csv(RESULTS / "exp7b_brake_by_square.csv")
    la = pd.read_csv(RESULTS / "exp7_lookahead_cuts.csv")
    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]
    names = {"T_to": "tactical target", "T_from": "tactical origin", "Q_from": "quiet origin", "Q_to": "quiet target",
             "own_king": "own king", "opp_king": "opp. king", "all 64": "all 64 squares"}
    sq = sq.iloc[::-1]
    cols = [BLUE if s in ("T_to", "all 64") else LIGHTGRAY for s in sq.squares]
    ax.barh([names[s] for s in sq.squares], sq.gap_change, color=cols, height=0.62)
    for yv, v in enumerate(sq.gap_change):
        ax.text(v + 0.02, yv, f"+{v:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("gain in logit(T) − logit(Q)")
    ax.set_title("Brake off on these squares only")
    ax = axs[1]
    A = la[la.group == "A"].set_index("condition")
    tot, held = -A.loc["cut both", "gap_change"], -A.loc["cut both | brake held clean", "gap_change"]
    ctot = -A.loc["control both", "gap_change"]
    ax.barh(["control cut"], [ctot], color=LIGHTGRAY, height=0.55, label="control (other attention entry)")
    ax.barh(["look-ahead cut"], [held], color=BLUE, height=0.55, label="not via the brake")
    ax.barh(["look-ahead cut"], [tot - held], left=[held + 0.01], color=ORANGE, height=0.55, label="via the brake")
    ax.text(tot + 0.03, 1, f"{tot:.2f} ({(tot - held) / tot:.0%} via brake)", va="center", fontsize=8, color=INK2)
    ax.text(ctot + 0.03, 0, f"{ctot:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_xlim(0, 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("loss in logit(T) − logit(Q)")
    ax.set_title("Cutting L12H12 + L13H3 look-ahead")
    ax.legend(fontsize=7.8, loc="lower right")
    fig.suptitle("Exp 7 · Look-ahead and brake meet at the tactical target square (forgotten A)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "fig6_meeting_point")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig1_sublayers, fig2_topk, fig3_tradeoff, fig4_policy_value, fig5_squares, fig6_meeting_point):
        f()
