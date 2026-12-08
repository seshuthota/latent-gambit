"""Experiment 18: can mechanistic quantities at L13-time predict forgetting?

Per puzzle (A, B, C): brake activation and effect at t1, the Exp 8a readout M, the Exp 11 FFN13 driver
readout R and raw driver/supporter sums, the L13 lens gap, look-ahead attention t1->t3 in L12H12 and
L13H3, and board/square features.  Logistic regressions (standardized) are fit on A/C selection
halves; test AUCs are on the eval halves and on B vs C eval.

The headline model uses only encoder13-or-earlier quantities plus brake *activation* (no final-logit
derived features).  A second variant shows the circular-ish additions.

Outputs results/exp18_features.csv, exp18_auc.csv, exp18_coefs.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import LLL, RESULTS, inner, load_model
import run_exp2 as e2
import run_exp11 as e11
import run_exp12 as e12
import run_exp13 as e13
import run_exp14_common as c14


@torch.no_grad()
def sqr_act_t1(model, g, neurons, bs=64):
    mod = getattr(inner(model), c14.SQR13)
    dev = model._model.device
    idx = torch.as_tensor(list(neurons), dtype=torch.long, device=dev)
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec = {}
        h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("a", o.reshape(B, 64, -1)))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        r = torch.arange(B, device=dev)
        out.append(rec["a"][r, g["t1"][sl].to(dev)][:, idx].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def lookahead_t1_t3(model, g, heads=((12, 12), (13, 3)), bs=64):
    dev = model._model.device
    out = {h: [] for h in heads}
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        t3 = g["t3"][sl].to(dev)
        rec, hs = {}, []
        for (L, H) in heads:
            def keep(mm, i, o, L=L, H=H):
                rec[(L, H)] = o[r, H, t1, t3]
            hs.append(getattr(inner(model), f"encoder{L}/mha/QK/softmax").register_forward_hook(keep))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            for h in hs:
                h.remove()
        for h in heads:
            out[h].append(rec[h].float().cpu())
    return {h: torch.cat(v) for h, v in out.items()}


@torch.no_grad()
def lens13_gap(model, g, brake, bs=64):
    """Readout after encoder13: zero encoder14 attention and FFN, then the policy gap."""
    m = inner(model)
    dev = model._model.device
    gaps = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        hs = [m.attention_output[14].register_forward_hook(lambda mm, i, o: torch.zeros_like(o)),
              m.mlp_output[14].register_forward_hook(lambda mm, i, o: torch.zeros_like(o))]
        try:
            p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
        finally:
            for h in hs:
                h.remove()
        gaps.append(c14.gap_of(p, g, sl).cpu())
    return torch.cat(gaps)


def board_feats(g, src):
    boards, T = e12.puzzle_boards(g, src)
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    rows = []
    for b, t, pid in zip(boards, T, g["ids"]):
        mf = e12.move_features(b, t)
        sf = e12.square_features(b)[b.sq2idx(t[2:4])]
        pv = src.principal_variation[pid]
        rows.append({"pv_len": len(pv),
                     **{k: mf[k] for k in ("T_val", "T_capture", "T_check",
                                          "T_land_attacked", "T_land_defended",
                                          "T_face_loss", "T_dist_ek")},
                     "sf_att_us": sf[1], "sf_att_them": sf[2], "sf_min_att_us": sf[3],
                     "sf_min_att_them": sf[4], "sf_dist_ek": sf[5], "sf_dist_ok": sf[6],
                     "sf_n_moves_to": sf[7], "sf_capture_to": sf[8], "sf_check_to": sf[9],
                     "sf_min_mover_val": sf[10], "sf_rel_rank": sf[11], "sf_contested": sf[12]})
    for i, r in enumerate(g["rating"].tolist()):
        rows[i]["rating"] = r
    return pd.DataFrame(rows)


def build_features(model, g, name, src, brake, w, wR, drv, sup, do_grad_feats=True):
    act = c14.brake_activation(model, g, brake) / 30.0                 # mean brake activation at t1
    d = {"group": name, "id": g["ids"], "brake_act_t1": act.numpy()}
    # raw FFN13 driver / supporter sums
    a = sqr_act_t1(model, g, drv + sup)
    d["driver_sum"] = a[:, :len(drv)].sum(1).numpy()
    d["supporter_sum"] = a[:, len(drv):].sum(1).numpy()
    la = lookahead_t1_t3(model, g)
    d["la_L12H12"] = la[(12, 12)].numpy()
    d["la_L13H3"] = la[(13, 3)].numpy()
    if do_grad_feats:
        # M over the 30 brake neurons
        a30 = sqr_act_t1(model, g, brake)
        d["M"] = (a30.double() @ w).numpy()
        d["R"] = (a[:, :len(drv)].double() @ wR).numpy()
        d["brake_eff_t1"] = (e13.brake_run(model, g, brake, 64, "off_t1")
                             - e13.brake_run(model, g, brake, 64, None)).numpy()
        d["lens13_gap"] = lens13_gap(model, g, brake).numpy()
    bf = board_feats(g, src)
    for c in bf.columns:
        d[c] = bf[c].values
    return pd.DataFrame(d)


def std_fit(train, test_sets, feats):
    X = train[feats].values.astype(np.float64)
    y = train["y"].values
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(X), y)
    outs = {}
    for name, te in test_sets.items():
        p = clf.predict_proba(sc.transform(te[feats].values.astype(np.float64)))[:, 1]
        outs[name] = p
    coefs = pd.Series(clf.coef_[0], index=feats)
    return outs, coefs


def boot_auc(y, p, n=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp, sp = c14.puzzle_sources()
    srcs = {"A": fp, "C": sp}
    groups = {
        "A_sel": c14.prepare_half("A", split, fp, 0), "A_eval": c14.prepare_half("A", split, fp, 1),
        "C_sel": c14.prepare_half("C", split, sp, 0), "C_eval": c14.prepare_half("C", split, sp, 1),
        "B": c14.prepare_all("B", fp),
    }
    # weights from A selection
    _, gr = c14.brake_grad_t1(model, groups["A_sel"], brake, args.bs)
    w = (-gr).mean(0).double()
    drv = e12.DRIVERS
    sup = e12.pick_supporters(10)
    # Exp 11 driver readout weights
    wR = e11.driver_weights(model, groups["A_sel"], None, brake, args.bs).double()
    print(f"driver weights {dict(zip(drv, wR.numpy().round(3)))}", flush=True)

    frames = []
    for name, g in groups.items():
        src = srcs.get(name[0], fp) if name[0] in "ABC" else fp
        frames.append(build_features(model, g, name, src, brake, w, wR, drv, sup))
        print(f"[{name}] n={len(g['x'])} features done ({time.time() - t00:.0f}s)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df["y"] = df.group.isin(["A_sel", "A_eval", "B"]).astype(int)
    df.to_csv(RESULTS / "exp18_features.csv", index=False)

    train = df[df.group.isin(["A_sel", "C_sel"])]
    tests = {"A_eval_vs_C_eval": pd.concat([df[df.group == "A_eval"], df[df.group == "C_eval"]]),
             "B_vs_C_eval": pd.concat([df[df.group == "B"], df[df.group == "C_eval"]])}
    clean = ["brake_act_t1", "driver_sum", "supporter_sum", "la_L12H12", "la_L13H3"]
    circ = ["M", "R", "brake_eff_t1", "lens13_gap"]
    board = [c for c in df.columns if c.startswith("sf_")] + \
            ["rating", "pv_len", "T_val", "T_capture", "T_check", "T_land_attacked", "T_land_defended",
             "T_face_loss", "T_dist_ek"]
    variants = {"mech_clean": clean, "mech_plus_circular": clean + circ,
                "board": board, "both": clean + board, "both_plus_circular": clean + circ + board}
    arows, crows = [], []
    for vname, feats in variants.items():
        outs, coefs = std_fit(train, tests, feats)
        for tname, te in tests.items():
            y = te.y.values
            auc, lo, hi = boot_auc(y, outs[tname])
            arows.append({"variant": vname, "test": tname, "n": len(te), "auc": auc,
                          "ci_lo": lo, "ci_hi": hi, "n_features": len(feats)})
            print(f"[18] {vname:20s} {tname:18s} n={len(te)} AUC {auc:.3f} [{lo:.3f},{hi:.3f}]", flush=True)
        for f, c in coefs.items():
            crows.append({"variant": vname, "feature": f, "coef_std": c})
    pd.DataFrame(arows).to_csv(RESULTS / "exp18_auc.csv", index=False)
    coef = pd.DataFrame(crows)
    sub = coef[coef.variant.isin(["mech_clean", "mech_plus_circular"])].copy()
    sub["abs"] = sub.coef_std.abs()
    sub.sort_values(["variant", "abs"], ascending=[True, False]).drop(columns="abs").to_csv(
        RESULTS / "exp18_coefs.csv", index=False)
    print(coef[coef.variant == "mech_clean"].assign(abs=lambda d: d.coef_std.abs())
          .sort_values("abs", ascending=False).drop(columns="abs").round(3).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
