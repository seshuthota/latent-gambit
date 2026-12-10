"""Analysis for D7.1 (search vs the brake).  Reads results/d7_1/*.csv; writes results/d7_1_*.csv and figs/d7_1_*.png.

Correctness: the solution move, or any move that mates (as in D6.6).
Rates on the random subsets (10k: 1000, fresh: 1500) with 95% bootstrap CIs over puzzles; brakeoff vs orig and
rand30s0 vs orig at the same node count with exact McNemar tests (paired by puzzle).
Recovery curve: puzzles orig fails at 1 node, split into brake-forgotten (brakeoff solves at 1 node) and
other-failed (brakeoff also fails); the share orig solves at each node budget.
"""
import io
import sys
from pathlib import Path

import chess
import chess.pgn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

D7 = Path(__file__).resolve().parent
sys.path.insert(0, str(D7))
import run_d7_1_search as R  # noqa: E402

OUT, RES, FIG = R.OUT, D7 / "results", D7 / "figs"
VARS = ["orig", "brakeoff", "rand30s0"]


def mate_fix(d, P):
    """Mark a non-solution move correct if it mates."""
    bad = d[(d.move != d.sol) & d.move.notna()]
    if bad.empty:
        return d.assign(ok=d.move == d.sol)
    pz = P.set_index(["set", "id"])
    ok_alt = {}
    for (s, i), g in bad.groupby(["set", "id"]):
        st = R.steps(pz.loc[(s, i), "pgn"], pz.loc[(s, i), "moves"])
        for r in g.itertuples():
            b = st[r.step][0].copy()
            try:
                b.push_uci(r.move); ok_alt[r.Index] = b.is_checkmate()
            except ValueError:
                ok_alt[r.Index] = False
    ok = d.move == d.sol
    ok.loc[list(ok_alt)] = list(ok_alt.values())
    return d.assign(ok=ok)


def table(net, P):
    frames = []
    for v in VARS:
        for part in ("a1", "a2"):
            f = OUT / f"{part}_{net}_{v}.csv"
            if f.exists():
                frames.append(pd.read_csv(f).assign(variant=v))
    if not frames:
        return None
    d = mate_fix(pd.concat(frames, ignore_index=True), P)
    full = d.groupby(["variant", "set", "id", "nodes"]).ok.all().rename("full")
    first = d[d.step == 0].groupby(["variant", "set", "id", "nodes"]).ok.all().rename("first")
    return pd.concat([full, first], axis=1).reset_index()


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return n01, n10, (binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0)


def main():
    P = R.puzzle_sets()
    rates, rec = [], []
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ci, net in enumerate(R.NETS):
        T = table(net, P)
        if T is None:
            continue
        sub_f = OUT / f"a2_{net}_subset.csv"
        if not sub_f.exists():
            continue
        sub = pd.read_csv(sub_f)
        rand = set(sub.loc[sub.random, ["set", "id"]].itertuples(index=False, name=None))
        T["rand"] = [(s, i) in rand for s, i in zip(T.set, T.id)]
        W = T.pivot_table(index=["set", "id", "nodes"], columns="variant", values=["full", "first"]).dropna()
        for (s, ri), ax in zip([("ten", 0), ("fresh", 1)], axes[:, ci]):
            for v in VARS:
                ys = []
                for nd in R.NODES:
                    try:
                        w = W.xs((s, nd), level=("set", "nodes"))
                    except KeyError:
                        ys.append(np.nan); continue
                    w = w[[(s, i) in rand for i in w.index]]
                    if w.empty or ("full", v) not in w:
                        ys.append(np.nan); continue
                    m, lo, hi = boot(w[("full", v)])
                    ys.append(m)
                    row = {"net": net, "set": s, "variant": v, "nodes": nd, "n": len(w), "full": m, "lo": lo, "hi": hi,
                           "first": w[("first", v)].mean()}
                    if v != "orig":
                        n01, n10, p = mcnemar(w[("full", "orig")], w[("full", v)])
                        row |= {"gain_vs_orig": m - w[("full", "orig")].mean(), "n_fixed": n01, "n_broken": n10, "p_mcnemar": p}
                    rates.append(row)
                ax.plot(R.NODES, ys, marker="o", label=v)
            ax.set_xscale("log"); ax.set_title(f"{net} - {s} (random subset)"); ax.set_ylabel("full-solution rate")
            ax.grid(alpha=.3)
        # recovery of what the brake forgot, by search on the unedited net
        n1 = W.xs(1, level="nodes")
        for s in ("ten", "fresh"):
            x = n1.loc[s]
            bf = x.index[(x[("full", "orig")] == 0) & (x[("full", "brakeoff")] == 1)]
            of = x.index[(x[("full", "orig")] == 0) & (x[("full", "brakeoff")] == 0)]
            for grp, ids in (("brake-forgotten", bf), ("other-failed", of)):
                for nd in R.NODES:
                    try:
                        y = W.xs(nd, level="nodes").loc[s].reindex(ids).dropna()
                    except KeyError:
                        continue
                    if y.empty:
                        continue
                    m, lo, hi = boot(y[("full", "orig")])
                    rec.append({"net": net, "set": s, "group": grp, "nodes": nd, "n": len(y), "orig_solves": m,
                                "lo": lo, "hi": hi, "brakeoff_solves": y[("full", "brakeoff")].mean()})
    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("nodes per move")
    fig.tight_layout(); fig.savefig(FIG / "d7_1_nodes.png", dpi=130)
    pd.DataFrame(rates).to_csv(RES / "d7_1_rates.csv", index=False)
    pd.DataFrame(rec).to_csv(RES / "d7_1_recovery.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(pd.DataFrame(rates).round(3).to_string(index=False))
    print(pd.DataFrame(rec).round(3).to_string(index=False))
    if (RES / "d7_1_elo.csv").exists():
        print(pd.read_csv(RES / "d7_1_elo.csv").to_string(index=False))


if __name__ == "__main__":
    main()
