"""Experiment 24: what is the A/C difference at t1? A direction test.

d_L = mean selection-pair (x_C - x_A) at t1 for L = 12, 13, plus top-3 PCs. Rank-1/rank-3 patches on
eval pairs; fixed steering along d_L on A/B/C; cosines with the paper steering vector, FFN13 driver /
supporter writes and look-ahead writes; correlations of the projection with board features.

Outputs results/exp24_directions.pt, exp24_rank_patch.csv, exp24_steer.csv, exp24_cosines.csv,
exp24_feature_corr.csv.
"""
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from common import LLL, RESULTS, inner, legal_mask, load_model
import run_exp2 as e2
import run_exp11 as e11
import run_exp12 as e12
import run_exp14_common as c14
import run_exp15b as e15b
import run_exp15c as e15c
import run_exp18 as e18
import run_exp19_common as c19
import run_exp21 as e21
import run_exp23_common as c23

SITES = {12: "encoder12/ln2", 13: "encoder13/ln2"}


def init_index(model, node_name):
    for nd in inner(model).graph.nodes:
        if nd.name == node_name:
            return int(str(nd.args[1]).split("_")[-1])
    raise KeyError(node_name)


def init(model, idx):
    return getattr(inner(model).initializers, f"onnx_initializer_{idx}").float().cpu()


def subspace_maker(mod, partner, D):
    """Replace the component of x at t1 in span(D) with the partner's (D rows orthonormal)."""
    def maker(B, sl, r, t1):
        def hook(mm, i, o):
            o3 = o.reshape(B, 64, -1).clone()
            own = o3[r, t1]
            diff = partner[sl].to(o.device, o.dtype) - own
            o3[r, t1] = own + (diff @ D.T.to(o.device, o.dtype)) @ D.to(o.device, o.dtype)
            return o3.reshape(o.shape)
        return [("hook", mod, hook)]
    return maker


def steer_maker(mod, d, alpha):
    def maker(B, sl, r, t1):
        def hook(mm, i, o):
            o3 = o.reshape(B, 64, -1).clone()
            o3[r, t1] = o3[r, t1] + alpha * d.to(o.device, o.dtype)
            return o3.reshape(o.shape)
        return [("hook", mod, hook)]
    return maker


@torch.no_grad()
def logits_g(model, g, maker, bs=128):
    dev = model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        hs = []
        for kind, mod, fn in maker(B, sl, r, g["t1"][sl].to(dev)):
            hs.append(mod.register_forward_hook(fn))
        try:
            out.append(model._model(g["x"][sl].to(dev, torch.float32))[0].float().cpu())
        finally:
            for h in hs:
                h.remove()
    return torch.cat(out)


def main():
    t00 = time.time()
    model = load_model("cuda")
    brake, split, fp, sp, E, pairs, ai, ci, sub = c19.eval_groups_and_pairs()
    sel, ev, sub_sel, sub_ev = c23.load_split(ai, ci, sub)
    other = {"A": "C", "C": "A"}
    clean, clean_off = c19.clean_pair_metrics(model, sub_ev, brake, 64)
    eff = {g: (c14._brake_gap(model, E[g], brake, 64, "off_all")
               - c14._brake_gap(model, E[g], brake, 64, None)).mean().item() for g in E}
    diff0 = eff["A"] - eff["C"]
    print(f"sel {len(sel)} eval {len(ev)} diff0 {diff0:+.4f}", flush=True)

    mods = {L: c14.resolve(inner(model), SITES[L]) for L in SITES}
    cap = {g: {L: e15c.capture_act(model, E[g], mods[L], False, 64) for L in SITES} for g in E}
    dirs, pcs = {}, {}
    for L in SITES:
        dlt = (cap["C"][L][ci] - cap["A"][L][ai])[sel]
        d = dlt.mean(0)
        d = d / d.norm()
        U, S, Vt = torch.linalg.svd(dlt, full_matrices=False)
        P = Vt[:3].clone()
        for k in range(3):
            if P[k] @ d < 0:
                P[k] = -P[k]
        dirs[L], pcs[L] = d, P
        print(f"d{L} norm-before {dlt.mean(0).norm():.3f}; PC variance ratios "
              f"{(S[:5] ** 2 / (S ** 2).sum()).numpy().round(3)}", flush=True)

    # rank patches on eval pairs
    rows = []
    for L in SITES:
        for gname in ("A", "C"):
            og = other[gname]
            partner_ev = cap[og][L][c23.partner_idx(gname, ai, ci)[ev]]
            for cond, D in [(f"rank1_d{L}", dirs[L].unsqueeze(0)), (f"rank3_pc{L}", pcs[L]),
                            (f"full_x{L}", None)]:
                maker = (subspace_maker(mods[L], partner_ev, D) if D is not None
                         else e21.site_t1_maker(mods[L], partner_ev))
                gz = c19.run_edit(model, sub_ev[gname], brake, maker, 64, False)
                gzo = c19.run_edit(model, sub_ev[gname], brake, maker, 64, True)
                r = c19.summary_row(f"{gname}_to_{og}", cond, gname, gz, gzo,
                                    clean[gname], clean_off[gname], diff0)
                rows.append(r)
                print(f"[{gname}->{og}] {cond:10s} dgap {r['dgap']:+.3f}  d_brake {r['d_brake']:+.3f}"
                      f"  closed {r['closed']:+.2f}  flips {r['flips']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp24_rank_patch.csv", index=False)

    # fixed steering on A/B/C
    Bgrp = c14.prepare_all("B", fp)
    G = {"A": E["A"], "B": Bgrp, "C": E["C"]}
    srows = []
    rng = np.random.default_rng(0)
    for gname, g in G.items():
        g0 = c14._brake_gap(model, g, brake, 64, None)
        g0off = c14._brake_gap(model, g, brake, 64, "off_all")
        mask = legal_mask(g["legal"]) if "legal" in g else None
        for L in SITES:
            d = dirs[L]
            for alpha in (0.5, 1.0, 2.0):
                maker = steer_maker(mods[L], d, alpha)
                gz = c19.run_edit(model, g, brake, maker, 64, False)
                gzo = c19.run_edit(model, g, brake, maker, 64, True)
                dg = (gz - g0).numpy()
                db = ((gzo - gz) - (g0off - g0)).numpy()
                lo, hi = c14.boot_ci(dg)
                blo, bhi = c14.boot_ci(db)
                r = {"group": gname, "layer": L, "alpha": alpha, "condition": f"d{L}_a{alpha}",
                     "n": len(gz), "dgap": dg.mean(), "ci_lo": lo, "ci_hi": hi,
                     "d_brake": db.mean(), "db_ci_lo": blo, "db_ci_hi": bhi,
                     "flips": ((gz > 0) != (g0 > 0)).float().mean().item()}
                if mask is not None:
                    la = logits_g(model, g, maker).masked_fill(~mask, -float("inf")).argmax(1)
                    lc = logits_g(model, g, lambda *a: []).masked_fill(~mask, -float("inf")).argmax(1)
                    r["T_top1"] = (la == g["T"]).float().mean().item()
                    r["T_top1_clean"] = (lc == g["T"]).float().mean().item()
                srows.append(r)
                print(f"[steer {gname}] d{L} a{alpha}: dgap {r['dgap']:+.3f}  d_brake {r['d_brake']:+.3f}"
                      f"  T top1 {r.get('T_top1', np.nan):.3f}", flush=True)
        # random direction control (same norm) on A only
        if gname == "A":
            for L in SITES:
                for sd in range(3):
                    v = torch.tensor(rng.normal(size=768), dtype=torch.float32)
                    v = v / v.norm() * dirs[L].norm()
                    maker = steer_maker(mods[L], v, 2.0)
                    gz = c19.run_edit(model, g, brake, maker, 64, False)
                    gzo = c19.run_edit(model, g, brake, maker, 64, True)
                    dg = (gz - g0).numpy()
                    db = ((gzo - gz) - (g0off - g0)).numpy()
                    lo, hi = c14.boot_ci(dg)
                    blo, bhi = c14.boot_ci(db)
                    r = {"group": gname, "layer": L, "alpha": 2.0, "condition": f"random_{sd}_L{L}",
                         "n": len(gz), "dgap": dg.mean(), "ci_lo": lo, "ci_hi": hi,
                         "d_brake": db.mean(), "db_ci_lo": blo, "db_ci_hi": bhi,
                         "flips": ((gz > 0) != (g0 > 0)).float().mean().item()}
                    srows.append(r)
        pd.DataFrame(srows).to_csv(RESULTS / "exp24_steer.csv", index=False)

    # ---- cosines
    steer = e2.Steer()
    paper = steer.v.float().cpu()
    paper = paper / paper.norm()
    W2 = init(model, init_index(model, "encoder13_ffn_dense2_w"))  # (1024,768)
    offd = {"drivers": e12.DRIVERS,
            "supporters": [n for n in e11_drivers_supporters() if n not in e12.DRIVERS]}
    # SQR13 activations on selection pairs
    from run_exp18 import sqr_act_t1
    a13 = {g: sqr_act_t1(model, sub_sel[g], list(range(1024)), 64) for g in E}
    write = {g: {k: (a13[g][:, ns].float() @ W2[ns]) for k, ns in offd.items()} for g in E}

    def head_write(L, h):
        qkv = getattr(inner(model), f"encoder{L}/mha/QKV/matmul")
        W = init(model, init_index(model, f"encoder{L}_mha_out_dense_w"))
        zw = {}
        for g in E:
            vals = []
            dev = model._model.device
            for s in range(0, len(E[g]["x"]), 64):
                sl = slice(s, s + 64)
                B = len(E[g]["x"][sl])
                r = torch.arange(B, device=dev)
                rec = {}
                hh = qkv.register_forward_hook(
                    lambda mm, i, o: rec.__setitem__("z", o[r, :, E[g]["t1"][sl].to(o.device)].detach()))
                model._model(E[g]["x"][sl].to(dev, torch.float32))
                hh.remove()
                vals.append(rec["z"][:, h].float().cpu())
            zw[g] = torch.cat(vals) @ W[h * 32:(h + 1) * 32, :]
        return {g: zw[g] for g in E}

    lw = {(12, 12): head_write(12, 12), (13, 3): head_write(13, 3)}
    selA, selC = sel, sel
    cos_rows = []
    rng = np.random.default_rng(1)
    null = []
    for _ in range(1000):
        v = torch.tensor(rng.normal(size=768), dtype=torch.float32)
        null.append(abs(float(torch.nn.functional.cosine_similarity(v, dirs[13], dim=0))))
    null = np.array(null)
    for L in SITES:
        d = dirs[L]
        items = [("paper_steering(threats_opponent_ph,L13)", paper)]
        for k in ("drivers", "supporters"):
            wdiff = write["C"][k].mean(0) - write["A"][k].mean(0)
            items.append((f"FFN13_{k}_diff_C-A", wdiff))
            items.append((f"FFN13_{k}_mean_C", write["C"][k].mean(0)))
        for (La, h), wd in lw.items():
            wdiff = wd["C"][selC].mean(0) - wd["A"][selA].mean(0)
            items.append((f"L{La}H{h}_diff_C-A", wdiff))
            items.append((f"L{La}H{h}_mean_C", wd["C"][selC].mean(0)))
        for name, v in items:
            v = v.float()
            if v.norm() == 0:
                c = np.nan
            else:
                c = float(torch.nn.functional.cosine_similarity(v / v.norm(), d, dim=0))
            cos_rows.append({"d": f"d{L}", "item": name, "cosine": c})
    cos_rows.append({"d": "d13", "item": "null_abs_cos_mean", "cosine": float(null.mean())})
    cos_rows.append({"d": "d13", "item": "null_abs_cos_q95", "cosine": float(np.quantile(null, .95))})
    pd.DataFrame(cos_rows).to_csv(RESULTS / "exp24_cosines.csv", index=False)
    print(pd.DataFrame(cos_rows).round(3).to_string(index=False), flush=True)

    # ---- what the projection tracks
    lens = {g: e18.lens13_gap(model, E[g], brake, 64) for g in E}
    feats = []
    for L in SITES:
        X = torch.cat([cap["A"][L], cap["C"][L]])
        proj = (X @ dirs[L]).numpy()
        meta = []
        for g, src in (("A", fp), ("C", sp)):
            boards, T = e12.puzzle_boards(E[g], src)
            mf = pd.DataFrame([e12.move_features(b, t) for b, t in zip(boards, T)])
            F = np.asarray([e12.square_features(b)[int(t)] for b, t in zip(boards, E[g]["t1"])])
            meta.append(pd.DataFrame({"group": g, "rating": E[g]["rating"].numpy(),
                                      "pv_len": [len(src.principal_variation[p]) for p in E[g]["ids"]],
                                      "lens_gap": lens[g].numpy(),
                                      **{k: mf[k].values for k in ("T_val", "T_capture", "T_check",
                                                                  "T_land_attacked", "T_face_loss")},
                                      **{f"sf_{n}": F[:, j] for j, n in enumerate(e12.FEAT)}}))
        meta = pd.concat(meta, ignore_index=True)
        for f in meta.columns:
            if f == "group":
                continue
            rho = spearmanr(proj, meta[f].values).statistic
            feats.append({"layer": L, "feature": f, "spearman": float(rho)})
    pd.DataFrame(feats).to_csv(RESULTS / "exp24_feature_corr.csv", index=False)
    torch.save({"d12": dirs[12], "d13": dirs[13], "pc12": pcs[12], "pc13": pcs[13]},
               RESULTS / "exp24_directions.pt")
    print(f"done in {(time.time() - t00) / 60:.1f} min")


def e11_drivers_supporters():
    """Top-30 OOS supporters (used only to define the supporter write)."""
    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    return [int(v) for v in oos[(oos.group == "A") & (oos.set == "top30_support")].neurons.iloc[0].split()]


if __name__ == "__main__":
    main()
