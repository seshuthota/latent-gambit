import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS

df = pd.read_csv(RESULTS / "exp31_moves.csv")
df["gid"] = df.src + "_" + df.pos.astype(str)
print(df.groupby("src").agg(n=("works", "size"), works=("works", "mean"), brake=("brake", "mean"),
                            brake_med=("brake", "median"), sol=("is_solution", "sum")).round(3))
rng = np.random.default_rng(0)
def boot(y, n=1000):
    y = np.asarray(y); m = [y[rng.integers(0, len(y), len(y))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])
# calibration: pooled brake deciles
df["bin"] = pd.qcut(df.brake, 10, labels=False, duplicates="drop")
rows = []
for (src, b), d in df.groupby(["src", "bin"]):
    lo, hi = boot(d.works)
    rows.append({"src": src, "bin": b, "brake_mid": d.brake.median(), "n": len(d), "p_works": d.works.mean(), "lo": lo, "hi": hi})
cal = pd.DataFrame(rows); cal.to_csv(RESULTS / "exp31_calib.csv", index=False)
print(cal.round(3).to_string(index=False))
from scipy.stats import spearmanr
for src, d in df.groupby("src"):
    print(src, "spearman(brake, works) =", round(spearmanr(d.brake, d.works)[0], 3), " (brake, cp_loss) =", round(spearmanr(d.brake, d.cp_loss)[0], 3))

cov = ["mover", "capture", "check", "victim", "n_att", "net_material"]
sets = {"board": cov, "brake": ["brake"], "lp_off": ["lp_off"], "lp_clean": ["lp_clean"], "value": ["vq"],
        "board+lp_off": cov + ["lp_off"], "board+lp_off+brake": cov + ["lp_off", "brake"],
        "value+brake": ["vq", "brake"], "board+lp_off+value": cov + ["lp_off", "vq"],
        "board+lp_off+value+brake": cov + ["lp_off", "vq", "brake"]}
mr = []
for src in ("game", "puzzle", "all"):
    d = df if src == "all" else df[df.src == src]
    for name, cols in sets.items():
        X = d[cols + (["is_puz"] if False else [])].values
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X, d.works.values,
                              cv=GroupKFold(5), groups=d.gid.values, method="predict_proba")[:, 1]
        auc = roc_auc_score(d.works, p)
        bs = []
        for _ in range(300):
            g = rng.choice(d.gid.unique(), d.gid.nunique())
            idx = np.concatenate([np.flatnonzero(d.gid.values == x) for x in g[:0]]) if False else None
        mr.append({"src": src, "model": name, "auc_cv": auc})
    # coefficient of brake in the full model (standardized), with bootstrap over positions
    cols = cov + ["lp_off", "vq", "brake"]
    co = []
    gids = d.gid.unique(); grp = {g: np.flatnonzero(d.gid.values == g) for g in gids}
    for b in range(200):
        idx = np.concatenate([grp[g] for g in rng.choice(gids, len(gids))])
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(d[cols].values[idx], d.works.values[idx])
        co.append(m[-1].coef_[0])
    co = np.array(co)
    print(src, "standardized coefs (median [2.5,97.5]):")
    for j, c in enumerate(cols):
        print(f"   {c:14s} {np.median(co[:, j]):+.3f} [{np.percentile(co[:, j], 2.5):+.3f}, {np.percentile(co[:, j], 97.5):+.3f}]")
mr = pd.DataFrame(mr); mr.to_csv(RESULTS / "exp31_models.csv", index=False)
print(mr.pivot(index="model", columns="src", values="auc_cv").round(3))

# puzzle vs game at equal brake: logistic on all with source indicator
d = df.assign(is_puz=(df.src == "puzzle").astype(int))
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(d[["brake", "is_puz"]], d.works)
print("all: works ~ brake + is_puz, std coefs", m[-1].coef_.round(3))
# excluding the puzzle solution moves themselves
d2 = df[df.is_solution == 0]
print("non-solution puzzle sac moves works rate:", round(d2[d2.src == "puzzle"].works.mean(), 3),
      " solution moves:", int(df.is_solution.sum()), "works", round(df[df.is_solution == 1].works.mean(), 3),
      "brake mean on solutions", round(df[df.is_solution == 1].brake.mean(), 3), "vs other puzzle sacs",
      round(d2[d2.src == "puzzle"].brake.mean(), 3))

fig, ax = plt.subplots(figsize=(6, 4))
for src, c in (("game", "#2a6f97"), ("puzzle", "#c1121f")):
    s = cal[cal.src == src]
    ax.errorbar(s.brake_mid, s.p_works, yerr=[s.p_works - s.lo, s.hi - s.p_works], marker="o", color=c, label=src, capsize=2)
ax.set_xlabel("brake push-down on the move (log-prob, decile median)"); ax.set_ylabel("P(move works: SF loss ≤ 50 cp)")
ax.set_title("Exp 31: brake strength vs how often the sacrifice works"); ax.legend(); fig.tight_layout()
fig.savefig(RESULTS / "exp31_calibration.png", dpi=130)
