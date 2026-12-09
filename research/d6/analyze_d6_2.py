"""D6.2 analysis: 95% bootstrap CIs for the gate's solve-rate gains (full-PV and first move) and its CCRL cost,
per network, from the cached per-net pickles written by run_d6_2.py. Paired bootstrap over puzzles / positions,
2,000 resamples, seed 0. Writes results/d6_2_ci.csv and figs/d6_2_nets.png."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D6 = Path(__file__).resolve().parent
sys.path.insert(0, str(D6))
from run_d6_2 import NETS, PRIMARY, rule_move_idx, OUT, RES  # noqa: E402

B = 2000
rng = np.random.default_rng(0)


def boot(x):
    x = np.asarray(x, float); n = len(x)
    m = x[rng.integers(0, n, size=(B, n))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


sc = pickle.load(open(OUT / "sf_ccrl.pkl", "rb"))
rows = []
for net in NETS:
    D = pickle.load(open(OUT / f"{net}.pkl", "rb"))
    P, Cc = D["puzzles"], D["ccrl"]
    ok = {r: np.array([o[rule_move_idx(q, r)] for q, o in zip(P.q, P.ok)]) for r in ("P", "V_5", PRIMARY)}
    for s in ("ten", "fresh"):
        for kind in ("full", "first"):
            sel = (P.set == s) if kind == "full" else ((P.set == s) & (P.step == 0))
            g = {r: pd.Series(ok[r][sel.values]).groupby(P.id[sel].values).all().values.astype(float) for r in ok}
            for ref in ("P", "V_5"):
                m, lo, hi = boot(g[PRIMARY] - g[ref])
                rows.append(dict(net=net, measure=f"{kind}_{s}", contrast=f"gate-{ref}", est=m, lo=lo, hi=hi,
                                 gate=g[PRIMARY].mean(), ref=g[ref].mean()))
    p0 = [c[0] for c in Cc.cands]
    for r in ("V_5", PRIMARY):
        mv = [c[rule_move_idx(q, r)] for c, q in zip(Cc.cands, Cc.q)]
        cost = [np.clip(sc[(f, a)] - sc[(f, b)], -1000, 1000) for f, a, b in zip(Cc.fen, p0, mv)]
        m, lo, hi = boot(cost)
        rows.append(dict(net=net, measure="ccrl_cost_cp", contrast=f"{'gate' if r == PRIMARY else r}-P",
                         est=m, lo=lo, hi=hi))
R = pd.DataFrame(rows)
R.to_csv(RES / "d6_2_ci.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(4).to_string())

# figure: full-PV solve on fresh and ten, P vs gate, per net; CCRL cost of V_5 vs gate
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = np.arange(len(NETS)); w = 0.2
for i, (s, kind) in enumerate([("ten", "full"), ("fresh", "full")]):
    d = R[(R.measure == f"{kind}_{s}") & (R.contrast == "gate-P")].set_index("net").loc[NETS]
    ax[0].bar(x + (2 * i - 1.5) * w, d.ref, w, color="#999999" if i == 0 else "#cccccc", label=f"policy, {s}")
    ax[0].bar(x + (2 * i - 0.5) * w, d.gate, w, color="#338ced" if i == 0 else "#8cc0f2", label=f"gate, {s}")
ax[0].set_xticks(x, NETS, rotation=20, fontsize=8); ax[0].set_ylim(0.5, 1); ax[0].set_ylabel("full-solution solve rate")
ax[0].legend(fontsize=7, ncol=2); ax[0].set_title("Puzzles solved to the end")
for j, (c, col) in enumerate([("V_5-P", "#e76624"), ("gate-P", "#338ced")]):
    d = R[(R.measure == "ccrl_cost_cp") & (R.contrast == c)].set_index("net").loc[NETS]
    ax[1].bar(x + (j - 0.5) * 0.35, d.est, 0.35, yerr=[d.est - d.lo, d.hi - d.est], color=col, capsize=3,
              label="always value-best of top 5" if j == 0 else "gate (margin 0.05)")
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(x, NETS, rotation=20, fontsize=8)
ax[1].set_ylabel("cp lost per CCRL position (SF d16)"); ax[1].legend(fontsize=7); ax[1].set_title("Cost in ordinary games")
plt.tight_layout(); plt.savefig(D6 / "figs" / "d6_2_nets.png", dpi=130)
print("saved")
