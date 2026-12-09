"""D4.5 statistics: 95% bootstrap CIs for the Exp 31b AUCs (from the saved per-move CSVs), and a
conservative paired McNemar test for solve rates. Per-puzzle predictions were not saved, but the
McNemar chi2 = (b-c)^2/(b+c) is minimised for a given net difference |b-c| = n*|delta| when b+c = n,
so chi2 >= n*delta^2 gives an upper bound on the p-value. Output results/d4_5_stats.csv"""
import numpy as np, pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from pathlib import Path
OUT = Path(__file__).parent / "results"
rng = np.random.default_rng(0)
def ci(y, s, B=1000):
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), *np.percentile(bs, [2.5, 97.5])
rows = []
for tag in ("base", "puzzle", "control"):
    for units in ("own", "base"):
        d = pd.read_csv(OUT / "d4_5" / f"exp31b_{tag}_{units}.csv")
        for src in ("game", "hardpuzzle"):
            q = d[d.src == src]; y = (1 - q.works).values.astype(int)
            for name, s in (("brake", q.brake.values), ("value", -q.vq.values)):
                if name == "value" and units == "base": continue
                a, lo, hi = ci(y, s)
                rows.append({"kind": "auc", "tag": tag, "units": units, "src": src, "score": name, "val": a, "lo": lo, "hi": hi})
S = pd.read_csv(OUT / "d4_5_summary.csv", index_col=0)
S = S.T if "solve1_ten" not in S.columns else S
S = S.set_index("tag") if "tag" in S.columns else S
for col, n in (("solve1_ten", 10000), ("solve1_heldout", 6000), ("solve1_hardpool12k", 12000)):
    b = float(S.loc["base", col])
    for tag in ("puzzle", "control"):
        v = float(S.loc[tag, col]); dlt = v - b
        se = np.sqrt(v * (1 - v) / n)
        rows.append({"kind": "solve", "tag": tag, "src": col, "val": v, "lo": v - 1.96 * se, "hi": v + 1.96 * se,
                     "delta_vs_base": dlt, "mcnemar_chi2_min": n * dlt ** 2, "p_max": chi2.sf(n * dlt ** 2, 1)})
r = pd.DataFrame(rows); r.to_csv(OUT / "d4_5_stats.csv", index=False)
print(r.round(4).to_string(index=False))
