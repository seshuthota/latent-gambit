"""D4.2 robustness: the Exp 31b candidate set was chosen by D1's net (p_off >= 2%). Recompute each
checkpoint's AUCs on the candidates that checkpoint itself takes seriously (own p_off >= 2%), with
95% bootstrap CIs. Output results/d4_2_auc_own.csv"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from run_d4_1 import nets, RES

rng = np.random.default_rng(0)
def auc_ci(y, s, B=1000):
    a = roc_auc_score(y, s); n = len(y); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return a, *np.percentile(bs, [2.5, 97.5])
rows = []
tags = [t for t, _ in nets()] + ["lc0-original_d1brake"]
for tag in tags:
    d = pd.read_csv(RES / "d4_2" / f"{tag}.csv").dropna(subset=["works"])
    for src in ("game", "hardpuzzle"):
        s = d[(d.src == src) & (np.exp(d.lp_off) >= 0.02)]
        y = (~s.works.astype(bool)).values.astype(int)
        a, lo, hi = auc_ci(y, s.brake.values)
        rows.append({"tag": tag, "src": src, "n": len(s), "n_unsound": int(y.sum()), "auc_brake": a, "lo": lo, "hi": hi,
                     "auc_value": roc_auc_score(y, -s.vq.values), "auc_lp_off": roc_auc_score(y, -s.lp_off.values)})
r = pd.DataFrame(rows); r.to_csv(RES / "d4_2_auc_own.csv", index=False)
print(r.round(3).to_string(index=False))
