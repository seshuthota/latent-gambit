"""D5.3: does the network know which head to trust?

Rows: decided (non-tie) disagreements of the D5.1 census; label = value right (V beats P by > 30 cp).
Split 60/20/20 stratified by source x label (seed 0): fit / choose (C) / test.
Probes: logistic regression on the residual (encoder{5,9,12,13,14}/ln2) at P's target token and averaged
over squares. Test AUC overall and within each source.
Control: the same features probing *source* (puzzle vs game). If the arbiter is a source detector, its
within-source AUCs fall to ~0.5.
Baselines: policy margin (logp P - logp V), value margin (q V - q P), brake on P, and a logistic on those
three plus source dummies.
Outputs results/d5_3_probes.csv, d5_3_best_probe.pkl (for D5.4), figs/d5_probe_layers.png
"""
import pickle
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import d5_common as C


def fit_probe(Xf, yf, Xc, yc):
    best = None
    for Cr in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=Cr, max_iter=3000)).fit(Xf, yf)
        a = roc_auc_score(yc, m.predict_proba(Xc)[:, 1])
        if best is None or a > best[0]:
            best = (a, Cr, m)
    return best


def auc_or_nan(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def main():
    df = pd.read_pickle(C.RES / "d5_census.pkl").reset_index(drop=True)
    rt = torch.load(C.RES / "d5_resid_tok.pt"); ra = torch.load(C.RES / "d5_resid_avg.pt")
    keep = np.where((df.disagree == 1) & df.winner.isin(["value", "policy"]))[0]
    d = df.iloc[keep].reset_index(drop=True)
    y = (d.winner == "value").astype(int).values
    strat = d.src + "_" + d.winner
    idx = np.arange(len(d))
    i_fit, i_rest = train_test_split(idx, test_size=0.4, stratify=strat, random_state=0)
    i_choose, i_test = train_test_split(i_rest, test_size=0.5, stratify=strat.iloc[i_rest], random_state=0)
    src_y = (d.src == "puzzle").astype(int).values
    rows, best = [], None
    for site, R in (("tok", rt), ("avg", ra)):
        for li, layer in enumerate(C.LAYERS):
            X = R[keep, li].float().numpy()
            a_ch, Cr, m = fit_probe(X[i_fit], y[i_fit], X[i_choose], y[i_choose])
            s_test = m.predict_proba(X[i_test])[:, 1]
            r = {"probe": "arbiter", "site": site, "layer": layer, "C": Cr, "auc_choose": a_ch, "auc_test": roc_auc_score(y[i_test], s_test)}
            for src in ("ccrl", "human", "puzzle"):
                mm = (d.src.values[i_test] == src)
                r[f"auc_test_{src}"] = auc_or_nan(y[i_test][mm], s_test[mm])
            a2, C2_, m2 = fit_probe(X[i_fit], src_y[i_fit], X[i_choose], src_y[i_choose])
            r["source_probe_auc_test"] = roc_auc_score(src_y[i_test], m2.predict_proba(X[i_test])[:, 1])
            rows.append(r); print(r, flush=True)
            if best is None or a_ch > best["auc_choose"]:
                best = {"site": site, "layer": layer, "li": li, "model": m, "auc_choose": a_ch}
    base = {"policy_margin": -(d.lp_P - d.lp_V).values, "value_margin": (d.q_V - d.q_P).values, "brake_P": d.brake_P.values}
    for k, s in base.items():
        r = {"probe": k, "site": "-", "layer": -1, "auc_test": roc_auc_score(y[i_test], s[i_test])}
        for src in ("ccrl", "human", "puzzle"):
            mm = (d.src.values[i_test] == src); r[f"auc_test_{src}"] = auc_or_nan(y[i_test][mm], s[i_test][mm])
        rows.append(r)
    Xb = np.column_stack([base["policy_margin"], base["value_margin"], base["brake_P"], pd.get_dummies(d.src).values.astype(float)])
    a_ch, Cr, m = fit_probe(Xb[i_fit], y[i_fit], Xb[i_choose], y[i_choose])
    s = m.predict_proba(Xb[i_test])[:, 1]
    r = {"probe": "margins+brake+source (logistic)", "site": "-", "layer": -1, "auc_choose": a_ch, "auc_test": roc_auc_score(y[i_test], s)}
    for src in ("ccrl", "human", "puzzle"):
        mm = (d.src.values[i_test] == src); r[f"auc_test_{src}"] = auc_or_nan(y[i_test][mm], s[mm])
    rows.append(r)
    # best residual probe + margins (does the residual add to the cheap baselines?)
    Xr = rt[keep, best["li"]].float().numpy() if best["site"] == "tok" else ra[keep, best["li"]].float().numpy()
    Xc = np.column_stack([Xr, Xb])
    a_ch, Cr, m = fit_probe(Xc[i_fit], y[i_fit], Xc[i_choose], y[i_choose])
    s = m.predict_proba(Xc[i_test])[:, 1]
    r = {"probe": f"residual {best['site']} L{best['layer']} + margins", "site": best["site"], "layer": best["layer"],
         "auc_choose": a_ch, "auc_test": roc_auc_score(y[i_test], s)}
    for src in ("ccrl", "human", "puzzle"):
        mm = (d.src.values[i_test] == src); r[f"auc_test_{src}"] = auc_or_nan(y[i_test][mm], s[mm])
    rows.append(r)
    P = pd.DataFrame(rows); P.to_csv(C.RES / "d5_3_probes.csv", index=False)
    print(P.round(3).to_string(index=False))
    # keep the gate model: best on the choose split between residual-only and residual+margins
    gate = {"site": best["site"], "li": best["li"], "layer": best["layer"], "kind": "resid", "model": best["model"],
            "auc_choose": best["auc_choose"]}
    if a_ch > best["auc_choose"]:
        gate = {"site": best["site"], "li": best["li"], "layer": best["layer"], "kind": "resid+margins", "model": m, "auc_choose": a_ch,
                "src_levels": sorted(d.src.unique())}
    gate["choose_idx"] = keep[i_choose]; gate["test_idx"] = keep[i_test]; gate["fit_idx"] = keep[i_fit]
    pickle.dump(gate, open(C.RES / "d5_3_best_probe.pkl", "wb"))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (C.D5 / "figs").mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    A = P[P.probe == "arbiter"]
    for site, mk in (("tok", "o-"), ("avg", "s--")):
        q = A[A.site == site]
        ax[0].plot(q.layer, q.auc_test, mk, label=f"{site}: all")
        for src in ("ccrl", "human", "puzzle"):
            ax[0].plot(q.layer, q[f"auc_test_{src}"], mk, alpha=0.4, label=f"{site}: {src}")
        ax[1].plot(q.layer, q.source_probe_auc_test, mk, label=site)
    for k in base:
        ax[0].axhline(P[P.probe == k].auc_test.iloc[0], lw=0.8, ls=":", c="0.4")
    ax[0].set_xlabel("layer"); ax[0].set_ylabel("test AUC: value right"); ax[0].legend(fontsize=6)
    ax[1].set_xlabel("layer"); ax[1].set_ylabel("test AUC: source = puzzle"); ax[1].legend()
    fig.tight_layout(); fig.savefig(C.D5 / "figs" / "d5_probe_layers.png", dpi=120)


if __name__ == "__main__":
    main()
