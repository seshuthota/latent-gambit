import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import RESULTS
df = pd.read_csv(RESULTS / "exp31_moves.csv"); df["gid"] = df.src + "_" + df.pos.astype(str)
rng = np.random.default_rng(0)
out = []
for src, d in df.groupby("src"):
    gids = d.gid.unique(); grp = {g: np.flatnonzero(d.gid.values == g) for g in gids}
    y, a, b = d.works.values, d.lp_clean.values, d.lp_off.values
    base = roc_auc_score(y, a) - roc_auc_score(y, b)
    bs = []
    for _ in range(1000):
        idx = np.concatenate([grp[g] for g in rng.choice(gids, len(gids))])
        if y[idx].min() == y[idx].max(): continue
        bs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    # top-1 among candidates within position: does the brake change which candidate ranks first correctly?
    # pairwise within-position: among positions with >=1 working and >=1 failing candidate
    wins_c = wins_o = n = 0
    for g, ix in grp.items():
        yy = y[ix]
        if yy.min() == yy.max(): continue
        for i in ix[yy == 1]:
            for j in ix[yy == 0]:
                n += 1; wins_c += a[i] > a[j]; wins_o += b[i] > b[j]
    out.append({"src": src, "auc_clean": roc_auc_score(y, a), "auc_off": roc_auc_score(y, b), "diff": base,
                "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                "within_pos_pairs": n, "within_acc_clean": wins_c / max(n, 1), "within_acc_off": wins_o / max(n, 1)})
r = pd.DataFrame(out); print(r.round(4).to_string(index=False)); r.to_csv(RESULTS / "exp31_auc_diff.csv", index=False)
# games: does the brake demote good vs bad sacrifices differently?
g = df[df.src == "game"]
print("games: mean brake on working sacs", g[g.works == 1].brake.mean().round(3), "failing", g[g.works == 0].brake.mean().round(3))
print("games: mean lp_off working", g[g.works == 1].lp_off.mean().round(2), "failing", g[g.works == 0].lp_off.mean().round(2))
# matched on lp_off: within lp_off deciles, brake on working vs failing
g = g.assign(q=pd.qcut(g.lp_off, 5, labels=False))
print(g.groupby(["q", "works"]).brake.agg(["mean", "size"]).round(3).unstack())
p = df[df.src == "puzzle"].assign(q=lambda d: pd.qcut(d.lp_off, 5, labels=False))
print("puzzle"); print(p.groupby(["q", "works"]).brake.agg(["mean", "size"]).round(3).unstack())
