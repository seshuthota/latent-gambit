"""Analysis for D7.2 (is the brake human-like?).  Reads results/d7_2_positions.pkl.

Pre-specified tests (all puzzles, first move; 95% bootstrap CIs over puzzles, 2000 resamples):
  T1  Spearman(pressure, Lichess rating).
  T2  OLS: z(rating) ~ z(pressure) + z(logp_off) + solution length + log(#legal) + set.  logp_off holds fixed how
      likely the network finds the move before the brake acts.
  T3  Rating by group (solved / brake-forgot / other-fail), and the brake-forgot minus solved gap in the T2
      regression (group dummies instead of pressure).
  T4  Maia: Spearman(pressure, log P_maia(solution)) and the partial OLS coefficient as in T2, for 1100/1500/1900.
      Maia top-1 rate by group.
Theme enrichment (exploratory): themes chosen on the selection half (hash of puzzle id even) by Fisher p < 0.01
for brake-forgot vs solved; odds ratios reported on the held-out half.
Writes results/d7_2_tests.csv, results/d7_2_groups.csv, results/d7_2_themes.csv, figs/d7_2_rating.png.
"""
import hashlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import fisher_exact, spearmanr  # noqa: E402

D7 = Path(__file__).resolve().parent
RES, FIG = D7 / "results", D7 / "figs"
LLL = D7.parents[1] / "leela-logit-lens"
NETS = ["lc0-original", "t82-swa-7464000"]
MAIA = [1100, 1500, 1900]
B = 2000


def load():
    P = pd.read_pickle(RES / "d7_2_positions.pkl")
    r10 = pd.read_csv(LLL / "data/puzzles.csv").set_index("PuzzleId").Rating
    miss = P.Rating.isna() & (P.set == "ten")
    P.loc[miss, "Rating"] = P.loc[miss, "id"].map(r10)
    P["half"] = [int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in P.id]
    return P


def zs(x):
    x = np.asarray(x, float); return (x - x.mean()) / x.std()


def ols(y, X):
    X = np.column_stack([np.ones(len(y)), *X])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def boot_stat(f, n, seed=0):
    rng = np.random.default_rng(seed)
    v = [f(rng.integers(0, n, n)) for _ in range(B)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def main():
    P = load()
    tests, groups, themes = [], [], []
    fig, axes = plt.subplots(1, len(NETS), figsize=(10, 4), sharey=True)
    for net, ax in zip(NETS, axes):
        on, off = P[f"{net}:logp_on"].values, P[f"{net}:logp_off"].values
        ok = P[f"{net}:ok_on"].values; ok_off = P[f"{net}:ok_off"].values
        keep = np.isfinite(on) & np.isfinite(off) & P.Rating.notna().values
        D = P[keep].copy()
        D["pressure"] = off[keep] - on[keep]
        D["grp"] = np.where(ok[keep], "solved", np.where(ok_off[keep], "brake-forgot", "other-fail"))
        D["lens_forgot"] = ~ok[keep] & P[f"{net}:ok_lens"].values[keep]
        y = D.Rating.values; n = len(D)
        ctrl = [zs(D[f"{net}:logp_off"]), D.n_moves.values, np.log(D.n_legal.values), (D.set == "fresh").values.astype(float)]

        rho = spearmanr(D.pressure, y)[0]
        lo, hi = boot_stat(lambda i: spearmanr(D.pressure.values[i], y[i])[0], n)
        tests.append({"net": net, "test": "T1 spearman(pressure, rating)", "n": n, "est": rho, "lo": lo, "hi": hi})

        Xp = [zs(D.pressure)] + ctrl
        b = ols(zs(y), Xp)[1]
        lo, hi = boot_stat(lambda i: ols(zs(y[i]), [x[i] for x in Xp])[1], n)
        tests.append({"net": net, "test": "T2 OLS z(rating)~z(pressure)+controls", "n": n, "est": b, "lo": lo, "hi": hi})

        bf = (D.grp == "brake-forgot").values.astype(float); of = (D.grp == "other-fail").values.astype(float)
        Xg = [bf, of] + ctrl
        b = ols(y, Xg)
        lo, hi = boot_stat(lambda i: ols(y[i], [x[i] for x in Xg])[1], n)
        tests.append({"net": net, "test": "T3 rating gap brake-forgot - solved (adj., rating pts)", "n": n,
                      "est": b[1], "lo": lo, "hi": hi})
        lo2, hi2 = boot_stat(lambda i: ols(y[i], [x[i] for x in Xg])[2], n)
        tests.append({"net": net, "test": "T3 rating gap other-fail - solved (adj., rating pts)", "n": n,
                      "est": b[2], "lo": lo2, "hi": hi2})

        for g, d in D.groupby("grp"):
            row = {"net": net, "group": g, "n": len(d), "rating_mean": d.Rating.mean(), "pressure_mean": d.pressure.mean()}
            for r in MAIA:
                row[f"maia{r}_top1"] = d[f"maia{r}:ok"].mean(); row[f"maia{r}_psol"] = d[f"maia{r}:p_sol"].mean()
            groups.append(row)

        for r in MAIA:
            lm = np.log(np.clip(D[f"maia{r}:p_sol"].values, 1e-4, 1))
            rho = spearmanr(D.pressure, lm)[0]
            lo, hi = boot_stat(lambda i: spearmanr(D.pressure.values[i], lm[i])[0], n)
            tests.append({"net": net, "test": f"T4 spearman(pressure, log P_maia{r}(sol))", "n": n, "est": rho, "lo": lo, "hi": hi})
            b = ols(zs(lm), Xp)[1]
            lo, hi = boot_stat(lambda i: ols(zs(lm[i]), [x[i] for x in Xp])[1], n)
            tests.append({"net": net, "test": f"T4 OLS z(log P_maia{r})~z(pressure)+controls", "n": n, "est": b, "lo": lo, "hi": hi})

        # themes: select on half 0, report on half 1
        T = D[D.Themes.notna() & D.grp.isin(["solved", "brake-forgot"])]
        allt = sorted({t for s in T.Themes for t in s.split()})
        for t in allt:
            res = {}
            for h in (0, 1):
                d = T[T.half == h]; has = d.Themes.str.split().apply(lambda s: t in s)
                a = int((has & (d.grp == "brake-forgot")).sum()); bb = int((~has & (d.grp == "brake-forgot")).sum())
                c = int((has & (d.grp == "solved")).sum()); dd = int((~has & (d.grp == "solved")).sum())
                orr, p = fisher_exact([[a, bb], [c, dd]]) if min(a + c, bb + dd) > 0 else (np.nan, 1.0)
                res[h] = (a, a + bb, c, c + dd, orr, p)
            if res[0][4] == res[0][4] and res[0][5] < 0.01 and res[0][0] + res[0][2] >= 30:
                themes.append({"net": net, "theme": t, "sel_OR": res[0][4], "sel_p": res[0][5],
                               "held_bf_with": res[1][0], "held_bf_n": res[1][1], "held_solved_with": res[1][2],
                               "held_solved_n": res[1][3], "held_OR": res[1][4], "held_p": res[1][5]})

        for g, c in zip(["solved", "brake-forgot", "other-fail"], ["C0", "C3", "C7"]):
            ax.hist(D.Rating[D.grp == g], bins=40, density=True, histtype="step", color=c, label=f"{g} (n={(D.grp == g).sum()})")
        ax.set_title(net); ax.set_xlabel("Lichess puzzle rating"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "d7_2_rating.png", dpi=130)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    for name, x in (("tests", tests), ("groups", groups), ("themes", themes)):
        df = pd.DataFrame(x); df.to_csv(RES / f"d7_2_{name}.csv", index=False)
        print(df.round(3).to_string(index=False)); print()


if __name__ == "__main__":
    main()
