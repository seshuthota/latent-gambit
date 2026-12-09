"""D6.1 analysis: brake and value AUC for unsound sacrifices, stratified by judgement depth J.

Main set: D1's (policy without brake gives the move p >= 5%), i.e. 1,005 game / 3,107 hard-puzzle candidates.
Bins of J are fixed before looking at AUCs: shallow 1-2, medium 3-6, deep 7-16.
Also: depth-matched comparison of games and puzzles (puzzles reweighted to the games' J x label distribution),
Spearman of brake vs J within each label, and robustness to the depth-20 label.
Writes results/d6_1_strata.csv, d6_1_jdist.csv, figs/d6_1_depth.png
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from pathlib import Path

D6 = Path(__file__).resolve().parent; RES = D6 / "results"; FIG = D6 / "figs"; FIG.mkdir(exist_ok=True)
BINS = [(1, 2, "shallow (J 1-2)"), (3, 6, "medium (J 3-6)"), (7, 16, "deep (J 7-16)")]
rng = np.random.default_rng(0)


def auc_ci(y, s, w=None, B=1000):
    if y.min() == y.max(): return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s, sample_weight=w); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i], sample_weight=None if w is None else w[i]))
    return a, *np.percentile(bs, [2.5, 97.5])


def main():
    d = pd.read_csv(RES / "d6_1_depths.csv")
    d["src"] = d.src.replace({"hardpuzzle": "puzzle"})
    main_set = d[d.lp_off >= np.log(0.05)].copy()
    print(f"label agreement mine-d16 vs D1: {(d.works16_mine == d.works).mean():.3f}; d20 flips: {(d.works20 != d.works).mean():.3f}")
    jd = main_set.groupby(["src", "works"]).J.describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    jd.to_csv(RES / "d6_1_jdist.csv"); print(jd.round(2).to_string())
    print(pd.crosstab([main_set.src, main_set.works], pd.cut(main_set.J, [0, 2, 6, 16])).to_string())

    rows = []
    for setname, dd in (("p>=5%", main_set), ("all", d)):
        for src in ("game", "puzzle"):
            q = dd[dd.src == src]
            strata = [(0, 99, "all")] + BINS
            for lo, hi, lab in strata:
                x = q[(q.J >= lo) & (q.J <= hi)]; y = (1 - x.works).values
                r = {"set": setname, "src": src, "stratum": lab, "n": len(x), "n_unsound": int(y.sum()), "n_sound": int(len(y) - y.sum())}
                for k, s in (("brake", x.brake.values), ("value", -x.vq.values), ("policy_off", -x.lp_off.values)):
                    a, l, h = auc_ci(y, s) if len(x) > 10 else (np.nan,) * 3
                    r |= {f"auc_{k}": a, f"lo_{k}": l, f"hi_{k}": h}
                rows.append(r)
            # depth-20 label robustness (all strata collapsed)
            y20 = (1 - q.works20).values
            a, l, h = auc_ci(y20, q.brake.values)
            rows.append({"set": setname, "src": src, "stratum": "all, depth-20 label", "n": len(q), "n_unsound": int(y20.sum()),
                         "n_sound": int(len(y20) - y20.sum()), "auc_brake": a, "lo_brake": l, "hi_brake": h,
                         "auc_value": roc_auc_score(y20, -q.vq.values)})
        # puzzles reweighted to the games' (J bin x label) distribution
        g = dd[dd.src == "game"].copy(); p = dd[dd.src == "puzzle"].copy()
        for z in (g, p):
            z["cell"] = pd.cut(z.J, [0, 2, 6, 16]).astype(str) + "_" + z.works.astype(str)
        gw = g.cell.value_counts(normalize=True); pw = p.cell.value_counts(normalize=True)
        w = (p.cell.map(gw) / p.cell.map(pw)).fillna(0).values
        y = (1 - p.works).values
        a, l, h = auc_ci(y, p.brake.values, w)
        av = roc_auc_score(y, -p.vq.values, sample_weight=w)
        rows.append({"set": setname, "src": "puzzle", "stratum": "reweighted to games' depth x label mix", "n": len(p),
                     "auc_brake": a, "lo_brake": l, "hi_brake": h, "auc_value": av})
        # brake vs J within label
        for src in ("game", "puzzle"):
            for wv in (0, 1):
                x = dd[(dd.src == src) & (dd.works == wv)]
                rho, pv = spearmanr(x.brake, x.J)
                rows.append({"set": setname, "src": src, "stratum": f"spearman brake~J, works={wv}", "n": len(x), "rho": rho, "p": pv})
    S = pd.DataFrame(rows); S.to_csv(RES / "d6_1_strata.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    m = S[(S.set == "p>=5%") & S.stratum.isin([b[2] for b in BINS])]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for k, src in enumerate(("game", "puzzle")):
        q = m[m.src == src]; x = np.arange(len(q))
        for off, (sc, col, lab) in zip((-0.12, 0.12), (("brake", "#257de0", "brake"), ("value", "#f47230", "value head"))):
            ax[k].errorbar(x + off, q[f"auc_{sc}"], yerr=[q[f"auc_{sc}"] - q[f"lo_{sc}"], q[f"hi_{sc}"] - q[f"auc_{sc}"]] if sc == "brake" else None,
                           fmt="o", color=col, label=lab)
        ax[k].axhline(0.5, color="k", lw=0.6); ax[k].set_xticks(x)
        ax[k].set_xticklabels([f"{s}\nn={n} ({u} unsound)" for s, n, u in zip(q.stratum, q.n, q.n_unsound)], fontsize=8)
        ax[k].set_title(f"{'engine games' if src == 'game' else 'hard puzzles'}: AUC for unsound, by judgement depth")
    ax[0].legend(); ax[0].set_ylabel("AUC (0.5 = chance)")
    fig.tight_layout(); fig.savefig(FIG / "d6_1_depth.png", dpi=110)


if __name__ == "__main__":
    main()
