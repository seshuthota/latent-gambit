import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import RESULTS
rng = np.random.default_rng(0)
rows = []
for tag, f in [("T82", "exp31b_moves.csv"), ("T3", "exp31c_moves_t3-512x15x16h.csv"), ("BT3", "exp31c_moves_BT3-768x15x24h.csv")]:
    try: d = pd.read_csv(RESULTS / f)
    except FileNotFoundError: continue
    d = d[d.lp_off > np.log(0.05)]
    for src, g in d.groupby("src"):
        y = (g.cp_loss > 50).astype(int).values
        ba = []
        for _ in range(500):
            i = rng.integers(0, len(g), len(g))
            if y[i].min() != y[i].max(): ba.append(roc_auc_score(y[i], g.brake.values[i]))
        rows.append({"net": tag, "src": src, "n_sound": int((y == 0).sum()), "n_unsound": int(y.sum()),
                     "auc_brake": roc_auc_score(y, g.brake), "lo": np.percentile(ba, 2.5), "hi": np.percentile(ba, 97.5),
                     "auc_policy_wo_brake": roc_auc_score(y, -g.lp_off), "auc_value": roc_auc_score(y, -g.vq)})
r = pd.DataFrame(rows); r.to_csv(RESULTS / "exp31c_summary.csv", index=False); print(r.round(3).to_string(index=False))
