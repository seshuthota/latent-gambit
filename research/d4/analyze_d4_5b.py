"""D4.5b analysis: seeds x puzzle-fraction dose curve for the fine-tuning test.

Per run: brake/value AUCs (D1 brake units, Exp 31b) with 95% bootstrap CIs; solve rates with exact
paired McNemar tests vs the base net (per-puzzle arrays saved by run_d4_5b.py) and between adjacent
doses at the same seed. Per fraction: mean and SD over the 3 seeds. CCRL cost comes from
results/d4_5b_runs.csv (final pass of run_d4_5b.py).
Outputs: results/d4_5b_auc.csv, d4_5b_mcnemar.csv, d4_5b_byfrac.csv, figs/d4_5b_dose.png"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from pathlib import Path

D = Path(__file__).parent; R = D / "results"; B = R / "d4_5b"
FRACS = [0.0, 0.1, 0.3, 1.0]; SEEDS = [0, 1, 2]
TAGS = ["base"] + [f"f{f}_s{s}" for f in FRACS for s in SEEDS]
rng = np.random.default_rng(0)


def auc_ci(y, s, n=1000):
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), *np.percentile(bs, [2.5, 97.5])


def mcnemar(a, b):
    """exact McNemar: a, b boolean solved arrays on the same puzzles. returns b-only, a-only, p"""
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


rows = []
for t in TAGS:
    d = pd.read_csv(B / "d4_2" / f"{t}.csv")
    for src in ("game", "hardpuzzle"):
        q = d[d.src == src]; y = (1 - q.works).values.astype(int)
        for name, s in (("brake", q.brake.values), ("value", -q.vq.values)):
            a, lo, hi = auc_ci(y, s)
            rows.append({"tag": t, "src": src, "score": name, "auc": a, "lo": lo, "hi": hi})
A = pd.DataFrame(rows); A.to_csv(R / "d4_5b_auc.csv", index=False)

mc = []
sol = {(t, k): np.load(B / f"solved_{k}_{t}.npy") for t in TAGS for k in ("ten", "heldout")}
for k in ("ten", "heldout"):
    for t in TAGS[1:]:
        n01, n10, p = mcnemar(sol[("base", k)], sol[(t, k)])
        mc.append({"set": k, "a": "base", "b": t, "solve_a": sol[("base", k)].mean(), "solve_b": sol[(t, k)].mean(),
                   "b_only": n01, "a_only": n10, "p": p})
    for s in SEEDS:
        for f0, f1 in zip(FRACS[:-1], FRACS[1:]):
            a, b = f"f{f0}_s{s}", f"f{f1}_s{s}"
            n01, n10, p = mcnemar(sol[(a, k)], sol[(b, k)])
            mc.append({"set": k, "a": a, "b": b, "solve_a": sol[(a, k)].mean(), "solve_b": sol[(b, k)].mean(),
                       "b_only": n01, "a_only": n10, "p": p})
M = pd.DataFrame(mc); M.to_csv(R / "d4_5b_mcnemar.csv", index=False)

runs = pd.read_csv(R / "d4_5b_runs.csv")
runs["frac"] = runs.frac.fillna(-1)
cols = ["auc_brake_game", "auc_brake_hardpuzzle", "auc_value_game", "auc_value_hardpuzzle",
        "solve1_ten", "solve1_heldout", "ccrl_changed", "ccrl_cost_cp_per_pos"]
G = runs.groupby("frac")[cols].agg(["mean", "std"])
G.columns = [f"{c}_{s}" for c, s in G.columns]; G.to_csv(R / "d4_5b_byfrac.csv")

pd.set_option("display.width", 250)
print(G.round(4).T.to_string())
print(M[M.a == "base"].round(5).to_string(index=False))
print(M[M.a != "base"].round(5).to_string(index=False))
print("seed spread of AUC CIs (mean half-width):", ((A.hi - A.lo) / 2).groupby([A.src, A.score]).mean().round(3).to_dict())

# figure
xs = {f: i for i, f in enumerate(FRACS)}; base = runs[runs.tag == "base"].iloc[0]
panels = [("auc_brake_game", "brake AUC: engine games"), ("auc_brake_hardpuzzle", "brake AUC: hard puzzles"),
          ("solve1_heldout", "held-out solve rate (6k)"), ("ccrl_cost_cp_per_pos", "CCRL cost vs base (cp/pos)")]
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for k, (c, title) in enumerate(panels):
    r = runs[runs.tag != "base"]
    ax[k].scatter([xs[f] + 0.06 * (s - 1) for f, s in zip(r.frac, r.seed)], r[c], color="#d95f02", s=18, zorder=3, label="seed")
    ax[k].plot(range(4), [G.loc[f, f"{c}_mean"] for f in FRACS], color="#d95f02", lw=1.2)
    ax[k].axhline(base[c], color="#555555", ls="--", lw=1, label="base net")
    ax[k].set_xticks(range(4)); ax[k].set_xticklabels([f"{f:g}" for f in FRACS]); ax[k].set_xlabel("puzzle fraction of 20k FT set")
    ax[k].set_title(title)
ax[0].legend()
fig.tight_layout(); fig.savefig(D / "figs/d4_5b_dose.png", dpi=110)
print("wrote figs/d4_5b_dose.png")
