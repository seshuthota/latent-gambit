import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import RESULTS
df = pd.read_csv(RESULTS / "exp31b_moves.csv")
rng = np.random.default_rng(0)
rows = []
for thr in (0.02, 0.05, 0.20):
    for src, d in df.groupby("src"):
        d = d[d.lp_off > np.log(thr)]
        w, f = d[d.works == 1].brake.values, d[d.works == 0].brake.values
        bs = [rng.choice(f, len(f)).mean() - rng.choice(w, len(w)).mean() for _ in range(2000)]
        ba = []
        for _ in range(500):
            i = rng.integers(0, len(d), len(d)); yy = d.works.values[i]
            if yy.min() != yy.max(): ba.append(roc_auc_score(1 - yy, d.brake.values[i]))
        rows.append({"p_off_min": thr, "src": src, "n_work": len(w), "n_fail": len(f),
                     "brake_fail": f.mean(), "brake_work": w.mean(), "diff": f.mean() - w.mean(),
                     "diff_lo": np.percentile(bs, 2.5), "diff_hi": np.percentile(bs, 97.5),
                     "auc_brake_flags_fail": roc_auc_score(1 - d.works, d.brake), "auc_lo": np.percentile(ba, 2.5), "auc_hi": np.percentile(ba, 97.5),
                     "auc_lp_off_flags_fail": roc_auc_score(1 - d.works, -d.lp_off),
                     "auc_value_flags_fail": roc_auc_score(1 - d.works, -d.vq)})
r = pd.DataFrame(rows); print(r.round(3).to_string(index=False)); r.to_csv(RESULTS / "exp31b_supported.csv", index=False)
