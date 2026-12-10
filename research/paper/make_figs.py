"""Build the seven paper figures (research/paper/figs/*.png) from saved results files only. No model is run.

Run from anywhere with the leela-logit-lens venv:  ../leela-logit-lens/.venv/bin/python paper/make_figs.py
Sources (all under research/):
  f1_topk     d1/results/exp2_topk.csv
  f2_squares  d1/results/exp6_square_enrichment.csv
  f3_depth    d6/results/d6_1_strata.csv
  f4_dose     d4/results/d4_5b_runs.csv
  f5_scratch  d4/results/d4_6_table.csv, d4_6_identity.csv, d4_6_auc.csv
  f6_gate     d6/results/d6_2_ci.csv (five networks), d6/results/d6_3_rules.csv (t82-swa)
  f7_emerge   d7/results/d7_3_emerge.csv, d4/results/d4_6_table.csv (stage boundaries)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path(__file__).resolve().parent.parent
OUT = R / "paper" / "figs"
BLUE, ORANGE, GRAY, LIGHT, INK2 = "#257de0", "#f47230", "#8a8a8a", "#cfcfcf", "#555555"
AMBER, PALEBLUE = "#f2d9a6", "#c9dcef"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.bbox": "tight",
    "figure.dpi": 160,
})
pct = matplotlib.ticker.PercentFormatter(1, decimals=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def f1_topk():
    d = pd.read_csv(R / "d1/results/exp2_topk.csv")
    st = d[d.ranking == "steering(paper)"].iloc[0]
    ov = d[d.ranking == "by_A"].sort_values("k")
    rnd = d[d.ranking.str.startswith("random")].groupby("k")[["A_flip", "D_top1_agree"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    a = axs[0]
    a.plot(ov.k, ov.A_flip, "o-", color=BLUE, lw=2, ms=4, label="brake units, held-out forgotten set (A)")
    a.plot(ov.k, ov.B_flip, "o--", color=BLUE, lw=2, ms=4, label="brake units, never-selected set (B)")
    a.plot(rnd.index, rnd.A_flip, "o-", color=GRAY, lw=2, ms=4, label="random units, set A (mean of 3)")
    a.axhline(st.A_flip, color=ORANGE, ls=":", lw=1.5)
    a.text(1.05, st.A_flip + 0.025, f"Sandmann et al. steering: {st.A_flip:.0%}", color=INK2, fontsize=8)
    a.set_xscale("log"); a.set_ylim(0, 1); a.yaxis.set_major_formatter(pct)
    a.set_xlabel("last-layer FFN units zeroed (k)"); a.set_title("Forgotten puzzles recovered")
    a.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.22))
    a = axs[1]
    a.plot(ov.k, 1 - ov.D_top1_agree, "o-", color=BLUE, lw=2, ms=4, label="brake units")
    a.plot(rnd.index, 1 - rnd.D_top1_agree, "o-", color=GRAY, lw=2, ms=4, label="random units")
    a.axhline(1 - st.D_top1_agree, color=ORANGE, ls=":", lw=1.5)
    a.text(1.05, 1 - st.D_top1_agree + 0.015, f"Sandmann et al. steering: {1 - st.D_top1_agree:.0%}", color=INK2, fontsize=8)
    a.set_xscale("log"); a.set_ylim(0, 0.45); a.yaxis.set_major_formatter(pct)
    a.set_xlabel("last-layer FFN units zeroed (k)"); a.set_title("Normal-play top moves changed")
    a.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.22))
    fig.tight_layout(); save(fig, "f1_topk")


def f2_squares():
    e = pd.read_csv(R / "d1/results/exp6_square_enrichment.csv")
    a = e[e.set == "A"].set_index("category")
    cats = ["T_to", "opp_piece_attacked", "opp_king_zone", "opp_piece", "Q_to", "empty", "Q_from", "T_from",
            "own_king_zone", "own_piece_attacked", "own_piece"]
    labels = ["tactical move's target", "enemy piece we attack", "enemy king zone", "enemy piece",
              "network's chosen move's target", "empty square", "network's chosen move's origin", "tactical move's origin",
              "own king zone", "own attacked piece", "own piece"]
    neu = [c for c in a.columns if c.startswith("n")]
    M = a.loc[cats, neu].values.astype(float)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bl", ["#ffffff", "#cce3fd", "#6aabf1", BLUE, "#0e3d7e"])
    im = ax.imshow(M, aspect="auto", cmap=cmap, norm=matplotlib.colors.LogNorm(vmin=0.1, vmax=50))
    ax.set_xticks(range(len(neu)), [n.replace("n", "#") for n in neu], fontsize=8)
    ax.set_yticks(range(len(cats)), labels, fontsize=8.5); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=6.8,
                    color="white" if v > 8 else INK2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("activation share ÷ area share (log)", color=INK2)
    ax.set_xlabel("brake unit (main network)")
    ax.set_title("Where the ten strongest brake units fire (forgotten puzzles)")
    save(fig, "f2_squares")


def f3_depth():
    s = pd.read_csv(R / "d6/results/d6_1_strata.csv")
    s = s[s.set == "p>=5%"]
    strata = ["shallow (J 1-2)", "medium (J 3-6)", "deep (J 7-16)"]
    names = ["refuted at depth 1–2", "depth 3–6", "depth 7–16"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for a, src, title in ((axs[0], "game", "Sacrifices from engine games"), (axs[1], "puzzle", "Sacrifices from hard puzzles")):
        q = s[(s.src == src) & s.stratum.isin(strata)].set_index("stratum").loc[strata]
        x = np.arange(3)
        a.errorbar(x - 0.08, q.auc_brake, yerr=[q.auc_brake - q.lo_brake, q.hi_brake - q.auc_brake], fmt="o",
                   color=BLUE, capsize=3, label="brake")
        a.errorbar(x + 0.08, q.auc_value, yerr=[q.auc_value - q.lo_value, q.hi_value - q.auc_value], fmt="o",
                   color=ORANGE, capsize=3, label="value head")
        a.axhline(0.5, color="k", lw=0.8)
        a.set_xticks(x, [f"{nm}\nn = {int(r.n):,} ({int(r.n_unsound):,} fail)" for nm, (_, r) in zip(names, q.iterrows())],
                     fontsize=8)
        a.set_title(title)
    axs[0].set_ylabel("AUC for sacrifices that fail (0.5 = chance)"); axs[0].legend(loc="lower left", fontsize=8)
    axs[0].set_ylim(0.3, 1.02)
    fig.tight_layout(); save(fig, "f3_depth")


def f4_dose():
    runs = pd.read_csv(R / "d4/results/d4_5b_runs.csv")
    base = runs[runs.tag == "base"].iloc[0]; r = runs[runs.tag != "base"]
    fr = sorted(r.frac.unique()); xs = {f: i for i, f in enumerate(fr)}
    mean = r.groupby("frac").mean(numeric_only=True)
    panels = [("auc_brake_game", "Brake AUC, engine games", None), ("auc_brake_hardpuzzle", "Brake AUC, hard puzzles", None),
              ("solve1_heldout", "Held-out puzzles solved (first move)", pct),
              ("ccrl_cost_cp_per_pos", "Normal-play cost (cp per position)", None)]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.3))
    for a, (c, title, fmt) in zip(axs, panels):
        a.scatter([xs[f] + 0.07 * (sd - 1) for f, sd in zip(r.frac, r.seed)], r[c], color=BLUE, s=16, zorder=3, label="seed")
        a.plot(range(len(fr)), [mean.loc[f, c] for f in fr], color=BLUE, lw=1.2, label="mean of 3 seeds")
        a.axhline(base[c], color=GRAY, ls="--", lw=1, label="before fine-tuning")
        a.set_xticks(range(len(fr)), [f"{f:g}" for f in fr]); a.set_xlabel("puzzle fraction of fine-tuning data")
        a.set_title(title)
        if fmt: a.yaxis.set_major_formatter(fmt)
    axs[0].legend(fontsize=7.5)
    fig.tight_layout(); save(fig, "f4_dose")


def f5_scratch():
    T = pd.read_csv(R / "d4/results/d4_6_table.csv"); I = pd.read_csv(R / "d4/results/d4_6_identity.csv")
    A = pd.read_csv(R / "d4/results/d4_6_auc.csv")
    run = T[T.number > 900000]; ref = T[T.number == 900000]; x = run.number - 900000
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
    a = ax[0, 0]; a.plot(x, run.solve1, "o-", color=BLUE, label="output")
    a.plot(x, run.solve1_pen, "s--", color=ORANGE, label="penultimate readout")
    a.axhline(ref.solve1.iloc[0], color=GRAY, ls="--", lw=1, label="pretrained reference")
    a.set_title("First-move solve rate"); a.legend(fontsize=7.5)
    a = ax[0, 1]; a.plot(x, run.nA, "o-", color=BLUE); a.set_title("First-move forgotten puzzles (of 12,000)")
    a = ax[0, 2]
    a.errorbar(x, run.A1_rec_top30, yerr=[run.A1_rec_top30 - run.A1_rec_top30_lo, run.A1_rec_top30_hi - run.A1_rec_top30],
               fmt="o-", color=BLUE, capsize=2, label="own top-30 units")
    a.plot(x, run.A1_rec_rand30, "x:", color=GRAY, label="30 random units")
    a.axhline(ref.A1_rec_top30.iloc[0], color=GRAY, ls="--", lw=1, label="pretrained reference")
    a.set_title("Forgotten moves recovered by zeroing 30 units"); a.legend(fontsize=7.5)
    a = ax[1, 0]; a.plot(x, run.z_sac, "o-", color=BLUE, label="sacrifice targets")
    a.plot(x, run.z_cap, "s--", color=ORANGE, label="capture targets"); a.plot(x, run.z_quiet, "^:", color=GRAY, label="quiet targets")
    a.set_title("Brake activation by target type (z)"); a.legend(fontsize=7.5)
    a = ax[1, 1]; ii = I[I.number > 900000]
    a.plot(ii.number - 900000, ii.best_match_corr_mean, "o-", color=BLUE, label="best-match activation corr.")
    a.plot(ii.number - 900000, ii.top30_overlap_with_final / 30, "^:", color=ORANGE, label="top-30 overlap / 30")
    a.set_title("Similarity to the final checkpoint's brake units"); a.legend(fontsize=7.5)
    a = ax[1, 2]
    for src, mk, col, lab in (("game", "o-", BLUE, "engine games"), ("hardpuzzle", "s--", ORANGE, "hard puzzles")):
        q = A[(A.src == src) & (A.number > 900000)]
        a.errorbar(q.number - 900000, q.auc_brake, yerr=[q.auc_brake - q.lo_brake, q.hi_brake - q.auc_brake], fmt=mk,
                   color=col, capsize=2, label=lab)
    a.axhline(0.5, color="k", lw=0.6); a.set_title("Brake AUC for sacrifices that fail"); a.legend(fontsize=7.5)
    for a in ax.flat: a.set_xlabel("checkpoint (#900000 + x)")
    fig.tight_layout(); save(fig, "f5_scratch")


def f6_gate():
    C = pd.read_csv(R / "d6/results/d6_2_ci.csv"); t82 = pd.read_csv(R / "d6/results/d6_3_rules.csv").set_index("rule")
    nets = ["lc0-original", "BT3-768x15x24h", "t3-512x15x16h", "t1-512x15x8h", "t1-256x10"]
    labels = ["main (lc0-original)", "BT3-768x15x24h", "T3-512x15x16h", "T1-512x15x8h", "T1-256x10", "t82-swa"]
    rows = []
    for n in nets:
        g = C[C.net == n]
        f = lambda m, c: g[(g.measure == m) & (g.contrast == c)].iloc[0]  # noqa: E731
        rows.append(dict(p_ten=f("full_ten", "gate-P").ref, g_ten=f("full_ten", "gate-P").gate,
                         p_fr=f("full_fresh", "gate-P").ref, g_fr=f("full_fresh", "gate-P").gate,
                         v=f("ccrl_cost_cp", "V_5-P").est, vlo=f("ccrl_cost_cp", "V_5-P").lo, vhi=f("ccrl_cost_cp", "V_5-P").hi,
                         c=f("ccrl_cost_cp", "gate-P").est, clo=f("ccrl_cost_cp", "gate-P").lo, chi=f("ccrl_cost_cp", "gate-P").hi))
    P, G, V = t82.loc["P"], t82.loc["gate_5_0.05"], t82.loc["V_5"]
    rows.append(dict(p_ten=P.full_ten, g_ten=G.full_ten, p_fr=P.full_fresh, g_fr=G.full_fresh,
                     v=V.ccrl_cost_cp, vlo=V.ccrl_cost_lo, vhi=V.ccrl_cost_hi,
                     c=G.ccrl_cost_cp, clo=G.ccrl_cost_lo, chi=G.ccrl_cost_hi))
    D = pd.DataFrame(rows); x = np.arange(len(D)); w = 0.2
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    ax[0].bar(x - 1.5 * w, D.p_ten, w, color=GRAY, label="policy, 10k set")
    ax[0].bar(x - 0.5 * w, D.g_ten, w, color=BLUE, label="gate, 10k set")
    ax[0].bar(x + 0.5 * w, D.p_fr, w, color=LIGHT, label="policy, fresh set")
    ax[0].bar(x + 1.5 * w, D.g_fr, w, color="#8cc0f2", label="gate, fresh set")
    ax[0].set_xticks(x, labels, fontsize=7.5, rotation=25, ha="right"); ax[0].set_ylim(0.5, 1); ax[0].yaxis.set_major_formatter(pct)
    ax[0].set_ylabel("full-solution solve rate"); ax[0].legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    ax[0].set_title("Puzzles solved to the end")
    for j, (k, lo, hi, col, lab) in enumerate([("v", "vlo", "vhi", ORANGE, "always value-best of top 5"),
                                               ("c", "clo", "chi", BLUE, "gate (margin 0.05)")]):
        ax[1].bar(x + (j - 0.5) * 0.35, D[k], 0.35, yerr=[D[k] - D[lo], D[hi] - D[k]], color=col, capsize=3, label=lab)
    ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(x, labels, fontsize=7.5, rotation=25, ha="right")
    ax[1].set_ylabel("cp lost per CCRL position (Stockfish d16)"); ax[1].legend(fontsize=7.5)
    ax[1].set_title("Cost in normal play (3,000 positions, 95% CI)")
    fig.tight_layout(); save(fig, "f6_gate")


def f7_emerge():
    d = pd.read_csv(R / "d7/results/d7_3_emerge.csv")
    r = d[d.net.str.startswith("run3_") & (d.net != "run3_900000")]
    pr = r[r.kind == "probe"].groupby("net").value.max(); rl = r[r.kind == "relay"].set_index("net")
    nets = sorted(pr.index, key=lambda s: int(s.split("_")[1])); x = range(len(nets))
    lab = [n.split("_")[1][-3:] for n in nets]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a in ax:  # stage boundaries from d4_6_table: veto #900135-#900200 (idx 3-7), localised from #900225 (idx 8-13)
        a.axvspan(2.5, 7.5, color=AMBER, alpha=.6, lw=0); a.axvspan(7.5, 13.5, color=PALEBLUE, alpha=.6, lw=0)
        a.set_xticks(list(x), lab, fontsize=8); a.set_xlabel("checkpoint (#900xxx)")
    ax[0].plot(x, [pr[n] for n in nets], "o-", c=BLUE, label="look-ahead probe (best layer)")
    ax[0].plot(x, [rl.loc[n, "solve_first"] for n in nets], "s-", c=INK2, label="first-move solve")
    ax[0].axhline(0.059, ls=":", c=GRAY); ax[0].set_ylim(0, .7); ax[0].legend(fontsize=8, loc="lower right")
    ax[0].text(5, .64, "diffuse veto", ha="center", fontsize=8); ax[0].text(10.5, .64, "localised brake", ha="center", fontsize=8)
    ax[0].set_title("Look-ahead representation and solving")
    ax[1].plot(x, [-rl.loc[n, "value"] for n in nets], "o-", c="#c53030", label="relay-head cut")
    ax[1].plot(x, [-rl.loc[n, "ctrl"] for n in nets], "o--", c=GRAY, label="control cut")
    ax[1].axhline(0, c=GRAY, lw=.5); ax[1].set_ylabel("drop in logit gap to the solution")
    ax[1].legend(fontsize=8, loc="upper left"); ax[1].set_title("Causal use of the relay heads")
    fig.tight_layout(); save(fig, "f7_emerge")


if __name__ == "__main__":
    for f in (f1_topk, f2_squares, f3_depth, f4_dose, f5_scratch, f6_gate, f7_emerge):
        f()
