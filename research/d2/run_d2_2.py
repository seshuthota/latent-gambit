"""D2.2: does the brake predict human puzzle difficulty (Lichess rating) beyond board, engine and policy/value?

Split by PuzzleId, seed 0: 50% selection / 50% eval. Ridge (alpha by 5-fold CV on selection) and
HistGradientBoosting (fixed settings, early stopping inside selection). Weights 1/RD^2 (normalised).
Nested: M0 board/puzzle; M1 +engine depth; M2 +Leela policy/value; M3 +brake; M4 +drivers/supporters.
Controls (each added to M2 instead of the brake): random 30 FFN14 units on T (rand), brake on a random
legal move (brakeR). Exp 24 projections (outcome-derived) added to M2 separately (d24).
Reports held-out R^2 / RMSE, Delta R^2 with 1,000-sample bootstrap CI on eval, by theme, and the binned
partial relation of rating residual (M2) vs brake. Secondary targets: log NbPlays, Popularity.
Outputs results/d2_2_models.csv, d2_2_delta.csv, d2_2_theme.csv, d2_2_partial.csv, figs/d2_rating_vs_brake.png
"""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import d2_common as C

RNG = np.random.default_rng(0)


def design(df):
    th = df.Themes.fillna("").str.split()
    top = pd.Series([t for ts in th for t in ts]).value_counts().index[:30]
    X = pd.DataFrame(index=df.index)
    for t in top:
        X[f"th_{t}"] = th.apply(lambda ts: int(t in ts))
    for p in "PNBRQK":
        X[f"pc_{p}"] = (df.piece == p).astype(int)
    board = ["pv_len", "is_capture", "is_check", "is_promo", "victim_val", "mover_val", "to_attacked", "to_defended",
             "give_up", "hanging_sac", "mat_balance", "mat_total", "att_t1", "def_t1", "n_legal_board", "in_check"]
    for c in board: X[c] = df[c]
    X["is_mate_theme"] = th.apply(lambda ts: int(any(t.startswith("mate") for t in ts)))
    M0 = list(X.columns)
    X["first_depth_T"] = df.first_depth_T.fillna(17); X["stable_depth_T"] = df.stable_depth_T.fillna(17)
    X["sf_gap16"] = df.sf_gap16.clip(-2000, 2000); X["sf_best_is_T"] = df.sf_best_is_T; X["sf_s1"] = df.s1.clip(-2000, 2000)
    eng = ["first_depth_T", "stable_depth_T", "sf_gap16", "sf_best_is_T", "sf_s1"]
    pv = ["lp_T", "rank_T", "lp_top", "top_is_T", "lp_pen_T", "pen_top_is_T", "v_T", "v_top", "v_gap"]
    for c in pv + ["brake_T", "brake_act_t1", "driver_sum", "supporter_sum", "brake_rand_T", "rand_act_t1",
                   "brake_R", "proj_d13", "proj_d12"]:
        X[c] = df[c]
    X["rank_T"] = np.log1p(X.rank_T)
    sets = {"M0": M0, "M1": M0 + eng, "M2": M0 + eng + pv}
    sets["M3"] = sets["M2"] + ["brake_T", "brake_act_t1"]
    sets["M4"] = sets["M3"] + ["driver_sum", "supporter_sum"]
    sets["M2+rand"] = sets["M2"] + ["brake_rand_T", "rand_act_t1"]
    sets["M2+brakeR"] = sets["M2"] + ["brake_R"]
    sets["M2+d24"] = sets["M2"] + ["proj_d13", "proj_d12"]
    sets["M2+brake_T_only"] = sets["M2"] + ["brake_T"]
    return X, sets


def r2(y, p, w=None):
    w = np.ones_like(y) if w is None else w
    return 1 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)


def fit_predict(kind, Xs, ys, ws, Xe):
    if kind == "ridge":
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15), cv=5))
        m.fit(Xs, ys, ridgecv__sample_weight=ws)
    else:
        m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                          n_iter_no_change=30, random_state=0)
        m.fit(Xs, ys, sample_weight=ws)
    return m.predict(Xe)


def boot_delta(y, pa, pb, w, B=1000):
    n = len(y); out = []
    for _ in range(B):
        i = RNG.integers(0, n, n)
        out.append(r2(y[i], pb[i], w[i]) - r2(y[i], pa[i], w[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    t0 = time.time()
    df = pd.read_pickle(C.RES / "d2_puzzle_features.pkl").reset_index(drop=True)
    X, sets = design(df)
    ids = np.sort(df.PuzzleId.unique()); rng = np.random.default_rng(0); rng.shuffle(ids)
    sel = df.PuzzleId.isin(set(ids[: len(ids) // 2])).values; ev = ~sel
    w_all = 1.0 / df.RatingDeviation.values ** 2; w_all = w_all / w_all.mean()
    targets = {"Rating": df.Rating.values.astype(float), "logNbPlays": np.log1p(df.NbPlays.values.astype(float)),
               "Popularity": df.Popularity.values.astype(float)}
    model_rows, delta_rows, theme_rows, preds = [], [], [], {}
    th = df.Themes.fillna("").str.split()
    themes = {"all": np.ones(len(df), bool), "sacrifice": th.apply(lambda t: "sacrifice" in t).values,
              "mate": th.apply(lambda t: any(x.startswith("mate") for x in t)).values,
              "fork": th.apply(lambda t: "fork" in t).values, "endgame": th.apply(lambda t: "endgame" in t).values,
              "quiet": th.apply(lambda t: "quietMove" in t).values,
              "non-sacrifice": th.apply(lambda t: "sacrifice" not in t).values}
    for tname, y in targets.items():
        w = w_all if tname == "Rating" else np.ones(len(y))
        for kind in ("ridge", "gbt"):
            for mname, cols in sets.items():
                if tname != "Rating" and mname not in ("M2", "M3", "M2+rand"):
                    continue
                p = fit_predict(kind, X.loc[sel, cols].values, y[sel], w[sel], X.loc[ev, cols].values)
                preds[(tname, kind, mname)] = p
                model_rows.append({"target": tname, "model": kind, "set": mname, "n_feat": len(cols),
                                   "R2_eval": r2(y[ev], p, w[ev]), "R2_eval_unweighted": r2(y[ev], p),
                                   "RMSE_eval": float(np.sqrt(np.mean((y[ev] - p) ** 2)))})
            for a, b in (("M2", "M3"), ("M2", "M2+brake_T_only"), ("M3", "M4"), ("M2", "M2+rand"), ("M2", "M2+brakeR"),
                         ("M2", "M2+d24"), ("M0", "M1"), ("M1", "M2")):
                if (tname, kind, b) not in preds or (tname, kind, a) not in preds:
                    continue
                pa, pb = preds[(tname, kind, a)], preds[(tname, kind, b)]
                d = r2(y[ev], pb, w[ev]) - r2(y[ev], pa, w[ev])
                lo, hi = boot_delta(y[ev], pa, pb, w[ev])
                delta_rows.append({"target": tname, "model": kind, "from": a, "to": b, "dR2": d, "lo": lo, "hi": hi})
                if tname == "Rating" and (a, b) in (("M2", "M3"), ("M2", "M2+rand"), ("M2", "M2+brakeR")):
                    for thn, m in themes.items():
                        mm = m[ev]
                        if mm.sum() < 200: continue
                        dd = r2(y[ev][mm], pb[mm], w[ev][mm]) - r2(y[ev][mm], pa[mm], w[ev][mm])
                        l2, h2 = boot_delta(y[ev][mm], pa[mm], pb[mm], w[ev][mm], B=500)
                        theme_rows.append({"model": kind, "from": a, "to": b, "theme": thn, "n_eval": int(mm.sum()),
                                           "R2_from": r2(y[ev][mm], pa[mm], w[ev][mm]), "dR2": dd, "lo": l2, "hi": h2})
            print(f"{tname} {kind} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    M = pd.DataFrame(model_rows); D = pd.DataFrame(delta_rows); T = pd.DataFrame(theme_rows)
    M.to_csv(C.RES / "d2_2_models.csv", index=False); D.to_csv(C.RES / "d2_2_delta.csv", index=False)
    T.to_csv(C.RES / "d2_2_theme.csv", index=False)
    print(M.round(4).to_string(index=False)); print(D.round(4).to_string(index=False)); print(T.round(4).to_string(index=False))

    # partial relation: rating residual of M2 (gbt) vs brake_T decile, eval half, by theme group
    y = targets["Rating"]; res = y[ev] - preds[("Rating", "gbt", "M2")]
    e = df[ev].assign(resid=res, rating=y[ev], sac=themes["sacrifice"][ev])
    e["brake_bin"] = pd.qcut(e.brake_T, 10, labels=False, duplicates="drop")
    P = e.groupby(["sac", "brake_bin"]).agg(n=("resid", "size"), brake_mean=("brake_T", "mean"), resid_mean=("resid", "mean"),
                                            resid_se=("resid", lambda r: r.std() / np.sqrt(len(r))), rating_mean=("rating", "mean")).reset_index()
    P.to_csv(C.RES / "d2_2_partial.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (C.D2 / "figs").mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for s, lab in ((True, "sacrifice theme"), (False, "other")):
        q = P[P.sac == s]
        ax[0].errorbar(q.brake_mean, q.rating_mean, fmt="o-", label=lab)
        ax[1].errorbar(q.brake_mean, q.resid_mean, yerr=1.96 * q.resid_se, fmt="o-", label=lab)
    ax[0].set_xlabel("brake on solution (logp_off - logp_clean)"); ax[0].set_ylabel("mean Lichess rating")
    ax[1].set_xlabel("brake on solution"); ax[1].set_ylabel("rating residual after M2 (GBT)"); ax[1].axhline(0, c="0.6", lw=0.8)
    ax[0].legend(); fig.tight_layout(); fig.savefig(C.D2 / "figs" / "d2_rating_vs_brake.png", dpi=120)
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
