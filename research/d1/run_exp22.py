"""Experiment 22: a blind test of the brake. When the final layer demotes the L13 top move, is it right?

Positions: the 6,000 CCRL positions (D) and a random 3,000 of the 10k general puzzle set (seed 0,
first-move positions).  m13 = L13-lens top legal move (zero encoder14 attention + FFN), mF = final top
legal move.  A demotion is m13 != mF.  Features are measured at m13's target square (no answer needed).
On demotions only, Stockfish depth 16 scores m13 and mF.

Outputs results/exp22_positions.csv, exp22_demotions.csv, exp22_summary.csv.
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import LLL, RESULTS, inner, legal_mask, load_model, policy_logits
import run_exp3 as e3
import run_exp4 as e4
import run_exp12 as e12
import run_exp14_common as c14
import sf


@torch.no_grad()
def lens_logits(model, x, bs=128):
    m = inner(model)
    dev = model._model.device
    out = []
    for s in range(0, len(x), bs):
        hs = [m.attention_output[14].register_forward_hook(lambda mm, i, o: torch.zeros_like(o)),
              m.mlp_output[14].register_forward_hook(lambda mm, i, o: torch.zeros_like(o))]
        try:
            out.append(model._model(x[s:s + bs].to(dev, torch.float32))[0].float().cpu())
        finally:
            for h in hs:
                h.remove()
    return torch.cat(out)


@torch.no_grad()
def feature_pass(model, g, brake, bs=128):
    """At each position's square g['sq']: brake activation, SQR13 driver/supporter sums."""
    sqr14 = getattr(inner(model), c14.SQR)
    sqr13 = getattr(inner(model), c14.SQR13)
    dev = model._model.device
    bidx = torch.as_tensor(brake, dtype=torch.long, device=dev)
    drv = torch.as_tensor(e12.DRIVERS, dtype=torch.long, device=dev)
    sup = torch.as_tensor(e12.pick_supporters(10), dtype=torch.long, device=dev)
    out = {k: [] for k in ("brake_act", "driver_sum", "supporter_sum")}
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        sq = g["sq"][sl].to(dev)
        rec, hs = {}, []
        hs.append(sqr14.register_forward_hook(
            lambda mm, i, o, B=B, r=r, sq=sq: rec.__setitem__("a14", o.reshape(B, 64, -1)[r, sq].detach())))
        hs.append(sqr13.register_forward_hook(
            lambda mm, i, o, B=B, r=r, sq=sq: rec.__setitem__("a13", o.reshape(B, 64, -1)[r, sq].detach())))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            for h in hs:
                h.remove()
        out["brake_act"].append(rec["a14"][:, bidx].sum(1).float().cpu())
        out["driver_sum"].append(rec["a13"][:, drv].sum(1).float().cpu())
        out["supporter_sum"].append(rec["a13"][:, sup].sum(1).float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


@torch.no_grad()
def brake_effect_at(model, g, brake, bs=128):
    """Per position: gap(m13 vs mF) with the 30 brake neurons zeroed at g['sq'] minus clean gap."""
    mod = getattr(inner(model), c14.SQR)
    dev = model._model.device
    bidx = torch.as_tensor(brake, dtype=torch.long, device=dev)
    gaps = []

    def one(off):
        out = []
        for s in range(0, len(g["x"]), bs):
            sl = slice(s, s + bs)
            B = len(g["x"][sl])
            r = torch.arange(B, device=dev)
            sq = g["sq"][sl].to(dev)
            if off:
                def hook(mm, i, o):
                    o = o.clone().reshape(B, 64, -1)
                    o[r.unsqueeze(1), sq.unsqueeze(1), bidx.unsqueeze(0)] = 0
                    return o.reshape(i[0].shape if False else (B * 64, -1))
                h = mod.register_forward_hook(hook)
            else:
                h = mod.register_forward_hook(lambda mm, i, o: o)
            try:
                p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
            finally:
                h.remove()
            out.append(c14.gap_of(p, g, sl).cpu())
        return torch.cat(out)
    return (one(True) - one(False))


def boot_auc(y, p, n=500, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))


def main():
    t00 = time.time()
    model = load_model("cuda")
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()

    # ---- positions
    dboards, dx, dlegal = e3.ccrl_boards(model)
    df = pd.read_csv(LLL / "data/puzzles.csv").sample(n=3000, random_state=0).reset_index(drop=True)
    pboards = e4.puzzle_boards(df)
    px = model._model.make_inputs(pboards).cpu()
    ple = e4.legal_idx(model, pboards)
    boards = dboards + pboards
    x = torch.cat([dx.float(), px.float()])
    mask = torch.cat([legal_mask(dlegal), ple])
    src = ["D"] * len(dboards) + ["puzzle"] * len(pboards)
    print(f"positions D {len(dboards)} puzzle {len(pboards)}", flush=True)

    lc = policy_logits(model, x, 128).masked_fill(~mask, -float("inf"))
    ll = lens_logits(model, x, 128).masked_fill(~mask, -float("inf"))
    mF = lc.argmax(1)
    m13 = ll.argmax(1)
    top2 = ll.topk(2, dim=1).values
    margin = (top2[:, 0] - top2[:, 1]).numpy()
    print(f"lens/clean logits done ({time.time() - t00:.0f}s)", flush=True)

    u13 = [e4.to_uci(b, i) for b, i in zip(boards, m13)]
    uF = [e4.to_uci(b, i) for b, i in zip(boards, mF)]
    sq = torch.tensor([b.sq2idx(u[2:4]) for b, u in zip(boards, u13)])
    g = {"x": x, "legal": None, "T": m13, "Q": mF, "sq": sq}
    feats = feature_pass(model, g, brake)
    beff = brake_effect_at(model, g, brake).numpy()
    dem = (m13 != mF).numpy()
    print(f"features done, demotion rate {dem.mean():.3f} ({time.time() - t00:.0f}s)", flush=True)

    # forcing features of m13
    force = [e12.move_features(b, u) for b, u in zip(boards, u13)]
    pos = pd.DataFrame({"set": src, "fen": [b.fen() for b in boards], "m13": u13, "mF": uF,
                        "demotion": dem, "lens_margin": margin, "brake_act": feats["brake_act"],
                        "brake_eff": beff, "driver_sum": feats["driver_sum"],
                        "supporter_sum": feats["supporter_sum"],
                        **{f"m13_{k}": [f[k] for f in force] for k in
                           ("T_piece", "T_val", "T_capture", "T_check", "T_land_attacked",
                            "T_land_defended", "T_face_loss", "T_dist_ek")}})
    pos.to_csv(RESULTS / "exp22_positions.csv", index=False)

    # ---- Stockfish on demotions
    dm = pos[pos.demotion].copy()
    jobs = set()
    for r in dm.itertuples():
        jobs |= {(r.fen, r.m13), (r.fen, r.mF)}
    print(f"Stockfish: {len(jobs)} evals on {len(dm)} demotions", flush=True)
    sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
    clip = lambda s: max(-1000, min(1000, s))  # noqa: E731
    dm["cp_m13"] = [clip(sc[(r.fen, r.m13)]) for r in dm.itertuples()]
    dm["cp_mF"] = [clip(sc[(r.fen, r.mF)]) for r in dm.itertuples()]
    dm["delta_F_minus_13"] = dm.cp_mF - dm.cp_m13
    dm["outcome"] = np.where(dm.delta_F_minus_13 >= 30, "right",
                             np.where(dm.delta_F_minus_13 <= -30, "wrong", "equal"))
    dm.to_csv(RESULTS / "exp22_demotions.csv", index=False)

    # ---- summaries
    rows = []
    for s in ("D", "puzzle"):
        d = pos[pos.set == s]
        e = dm[dm.set == s]
        rows.append({"set": s, "n": len(d), "demotion_rate": d.demotion.mean(),
                     "n_demotions": len(e) if len(e) else np.nan})
        if len(e):
            for o in ("right", "wrong", "equal"):
                rows[-1][f"frac_{o}"] = (e.outcome == o).mean()
            auc, lo, hi = boot_auc((e.outcome == "wrong").astype(int), e.brake_eff)
            rows[-1].update({"auc_brake_wrong": auc, "auc_lo": lo, "auc_hi": hi})
    pd.DataFrame(rows).to_csv(RESULTS / "exp22_summary.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)

    # by quintile of brake effect
    if len(dm):
        dm["q"] = pd.qcut(dm.brake_eff, 5, labels=False, duplicates="drop")
        q = dm.groupby(["set", "q"]).agg(n=("outcome", "size"),
                                         right=("outcome", lambda s: (s == "right").mean()),
                                         wrong=("outcome", lambda s: (s == "wrong").mean()),
                                         brake_eff=("brake_eff", "mean")).reset_index()
        print(q.round(3).to_string(index=False), flush=True)
        q.to_csv(RESULTS / "exp22_quintiles.csv", index=False)

        # does a logistic model on the blind features predict "wrong"?
        feats_cols = ["brake_act", "brake_eff", "driver_sum", "supporter_sum", "lens_margin",
                      "m13_T_val", "m13_T_capture", "m13_T_check", "m13_T_land_attacked"]
        for s in ("D", "puzzle"):
            e = dm[dm.set == s]
            if len(e) < 50:
                continue
            y = (e.outcome == "wrong").astype(int).values
            if len(np.unique(y)) < 2:
                continue
            rng = np.random.default_rng(0)
            idx = rng.permutation(len(e))
            tr, te = idx[:len(idx) // 2], idx[len(idx) // 2:]
            sc = StandardScaler().fit(e[feats_cols].values[tr].astype(float))
            clf = LogisticRegression(max_iter=2000).fit(sc.transform(e[feats_cols].values[tr].astype(float)),
                                                       y[tr])
            p = clf.predict_proba(sc.transform(e[feats_cols].values[te].astype(float)))[:, 1]
            auc, lo, hi = boot_auc(y[te], p, n=300)
            print(f"[{s}] wrong-vs-not AUC {auc:.3f} [{lo:.3f},{hi:.3f}] on held-out demotions", flush=True)
            rows.append({"set": f"{s}_wrong_model", "n": len(te), "auc": auc, "auc_lo": lo, "auc_hi": hi})
    pd.DataFrame(rows).to_csv(RESULTS / "exp22_summary.csv", index=False)

    # forcing-feature separation right vs wrong
    if len(dm):
        sep = dm.groupby(["set", "outcome"])[["m13_T_val", "m13_T_capture", "m13_T_check",
                                             "m13_T_land_attacked", "m13_T_face_loss",
                                             "brake_eff", "brake_act"]].mean()
        print(sep.round(3).to_string(), flush=True)
        sep.to_csv(RESULTS / "exp22_forcing.csv")
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
