"""Experiment 19: how do L14H1 and L14H3 change the brake?

19a  Patch the matched partner's head output at t1 (H1, H3, both, random head pairs).
19b  Pattern-only (partner attention row) vs values-only (partner V for all keys).
19c  Smolgen bias row vs scaled-QK row replacement.
19d  Edge knockouts (C) and logit boosts (A) on A/C eval, no pairs.

All matched-pair numbers use Exp 15c's exact 1,077 pairs, both directions.
Outputs results/exp19a_heads.csv, exp19b_pattern_values.csv, exp19c_smolgen.csv, exp19d_edges.csv.
"""
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner, load_model
import run_exp11 as e11
import run_exp14_common as c14
import run_exp19_common as c19

H1, H3 = 1, 3


@torch.no_grad()
def capture_z_t1(model, g, bs=64):
    m = inner(model)
    dev = model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        rec = {}
        h = getattr(m, c19.M_QKV).register_forward_hook(
            lambda mm, i, o, B=B, r=r: rec.__setitem__("z", o[r, :, g["t1"][sl].to(o.device)].detach()))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        out.append(rec["z"].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def verify_smolgen(model, g, bs=8):
    """Check qk + smolgen bias == softmax input, and softmax(input) == recorded probs."""
    m = inner(model)
    dev = model._model.device
    rec, hs = {}, []
    for key, name in (("qk", c19.M_QK), ("smol", c19.M_SMOL), ("probs", c19.M_PROBS)):
        hs.append(getattr(m, name).register_forward_hook(
            lambda mm, i, o, key=key: rec.__setitem__(key, o.detach())))
    sm = getattr(m, c19.M_PROBS)
    hs.append(sm.register_forward_pre_hook(lambda mm, args: rec.__setitem__("inp", args[0].detach())))
    try:
        model._model(g["x"][:bs].to(dev, torch.float32))
    finally:
        for h in hs:
            h.remove()
    e1 = (rec["qk"] + rec["smol"] - rec["inp"]).abs().max().item()
    e2 = (torch.softmax(rec["inp"], -1) - rec["probs"]).abs().max().item()
    return e1, e2


def heads_from(da, idx, heads, key):
    return {h: da[h][key][idx] for h in heads}


def run_pair(model, g, brake, maker, bs=64):
    return c19.run_edit(model, g, brake, maker, bs, False), c19.run_edit(model, g, brake, maker, bs, True)


def main():
    t00 = time.time()
    model = load_model("cuda")
    brake, split, fp, sp, E, pairs, ai, ci, sub = c19.eval_groups_and_pairs()
    E = {"A": e11.add_squares(E["A"], fp), "C": e11.add_squares(E["C"], sp)}
    # recompute sub after add_squares is unnecessary: ids/t1 unchanged
    clean, clean_off = c19.clean_pair_metrics(model, sub, brake, 64)
    eff_full = {g: (c14._brake_gap(model, E[g], brake, 64, "off_all")
                    - c14._brake_gap(model, E[g], brake, 64, None)).mean().item() for g in E}
    diff0 = eff_full["A"] - eff_full["C"]
    print(f"pairs {len(pairs)}  clean eff A {eff_full['A']:+.4f} C {eff_full['C']:+.4f}", flush=True)

    cap = {g: c19.capture_heads(model, E[g], [H1, H3], 64) for g in E}
    zall = {g: capture_z_t1(model, E[g], 64) for g in E}
    other = {"A": "C", "C": "A"}
    pidx = {"A": ci, "C": ai}          # partner index aligned with each patched group

    qkv = getattr(inner(model), c19.M_QKV)
    prob = getattr(inner(model), c19.M_PROBS)
    vmod = getattr(inner(model), c19.M_V)
    smol = getattr(inner(model), c19.M_SMOL)
    qkmod = getattr(inner(model), c19.M_QK)

    rowsA, rowsB, rowsC = [], [], []

    def go(table, direction, cond, gname, maker, extra=None):
        gz, gzo = run_pair(model, sub[gname], brake, maker)
        r = c19.summary_row(direction, cond, gname, gz, gzo, clean[gname], clean_off[gname], diff0, extra)
        table.append(r)
        print(f"[{direction}] {cond:22s} dgap {r['dgap']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]  "
              f"d_brake {r['d_brake']:+.3f} [{r['db_ci_lo']:+.3f},{r['db_ci_hi']:+.3f}]  "
              f"closed {r['closed']:+.2f}  flips {r['flips']:.3f}", flush=True)
        return r

    # ---------------- 19a head output patching at t1
    for gname in ("A", "C"):
        og = other[gname]
        for cond, heads in [("L14H1", [H1]), ("L14H3", [H3]), ("H1+H3", [H1, H3])]:
            partner = heads_from(cap[og], pidx[gname], heads, "z")
            go(rowsA, f"{gname}_to_{og}", cond, gname, c19.z_patch_maker(qkv, partner))
        for sd in range(3):
            rng = np.random.default_rng(sd)
            pool = [h for h in range(24) if h not in (H1, H3)]
            heads = rng.choice(pool, 2, replace=False).tolist()
            partner = {h: zall[og][pidx[gname], h] for h in heads}
            go(rowsA, f"{gname}_to_{og}", f"random_{sd}_H{heads[0]}H{heads[1]}", gname,
               c19.z_patch_maker(qkv, partner), {"heads": " ".join(map(str, heads))})
    # interaction both - (H1 + H3)
    for direction in sorted(set(r["direction"] for r in rowsA)):
        d = {r["condition"]: r for r in rowsA if r["direction"] == direction}
        if {"H1+H3", "L14H1", "L14H3"} <= set(d):
            for k in ("dgap", "d_brake", "closed"):
                d["H1+H3"][f"interaction_{k}"] = d["H1+H3"][k] - d["L14H1"][k] - d["L14H3"][k]
    pd.DataFrame(rowsA).to_csv(RESULTS / "exp19a_heads.csv", index=False)

    # ---------------- 19b pattern vs values
    for gname in ("A", "C"):
        og = other[gname]
        for cond, heads in [("L14H1", [H1]), ("L14H3", [H3]), ("H1+H3", [H1, H3])]:
            pp = heads_from(cap[og], pidx[gname], heads, "prob")
            pv = heads_from(cap[og], pidx[gname], heads, "v")
            zp = heads_from(cap[og], pidx[gname], heads, "z")
            go(rowsB, f"{gname}_to_{og}", f"{cond}_pattern", gname, c19.pattern_maker(prob, pp))
            go(rowsB, f"{gname}_to_{og}", f"{cond}_values", gname, c19.values_maker(vmod, pv))
            go(rowsB, f"{gname}_to_{og}", f"{cond}_full", gname, c19.z_patch_maker(qkv, zp))
    for direction in sorted(set(r["direction"] for r in rowsB)):
        d = {r["condition"]: r for r in rowsB if r["direction"] == direction}
        for cond in ("L14H1", "L14H3", "H1+H3"):
            if f"{cond}_full" in d:
                for k in ("dgap", "d_brake", "closed"):
                    d[f"{cond}_full"][f"interaction_{k}"] = (d[f"{cond}_full"][k]
                                                              - d[f"{cond}_pattern"][k] - d[f"{cond}_values"][k])
    pd.DataFrame(rowsB).to_csv(RESULTS / "exp19b_pattern_values.csv", index=False)

    # ---------------- 19c smolgen vs QK
    e1, e2 = verify_smolgen(model, E["A"], bs=8)
    print(f"smolgen separation: |qk+smol-softmax_in| {e1:.2e}  |softmax(in)-probs| {e2:.2e}", flush=True)
    for gname in ("A", "C"):
        og = other[gname]
        for cond, heads in [("L14H1", [H1]), ("L14H3", [H3]), ("H1+H3", [H1, H3])]:
            ps = heads_from(cap[og], pidx[gname], heads, "smol")
            pq = heads_from(cap[og], pidx[gname], heads, "qk")
            go(rowsC, f"{gname}_to_{og}", f"{cond}_smolgen", gname, c19.row_maker(smol, ps))
            go(rowsC, f"{gname}_to_{og}", f"{cond}_qk", gname, c19.row_maker(qkmod, pq))
    for r in rowsC:
        r["verify_qk_plus_smol"] = e1
        r["verify_softmax"] = e2
    pd.DataFrame(rowsC).to_csv(RESULTS / "exp19c_smolgen.csv", index=False)

    # ---------------- 19d edge knockouts and boosts (A/C eval, no pairs)
    rowsD = []
    smod = prob

    def go_full(table, gname, cond, edits, cap_edge, extra=None):
        sink = []
        maker = c19.edge_maker(smod, edits, cap=(cap_edge[0], cap_edge[1], sink))
        gz = c19.run_edit(model, E[gname], brake, maker, 64, False)
        gzo = c19.run_edit(model, E[gname], brake, maker, 64, True)
        g0 = c14._brake_gap(model, E[gname], brake, 64, None)
        g0off = c14._brake_gap(model, E[gname], brake, 64, "off_all")
        dg = (gz - g0).numpy()
        db = ((gzo - gz) - (g0off - g0)).numpy()
        lo, hi = c14.boot_ci(dg)
        blo, bhi = c14.boot_ci(db)
        deff = db.mean()
        closed = (-deff if gname == "A" else deff) / diff0
        w = torch.cat(sink).mean().item() if sink else np.nan
        row = {"group": gname, "condition": cond, "n": len(gz), "dgap": dg.mean(), "ci_lo": lo,
               "ci_hi": hi, "d_brake": deff, "db_ci_lo": blo, "db_ci_hi": bhi, "closed": closed,
               "flips": ((gz > 0) != (g0 > 0)).float().mean().item(), "edge_weight_after": w}
        if extra:
            row.update(extra)
        table.append(row)
        print(f"[19d {gname}] {cond:28s} dgap {dg.mean():+.3f}  d_brake {deff:+.3f}  closed {closed:+.2f}"
              f"  edge_w {w:.3f}", flush=True)

    # C knockouts
    for cond, edits, ce in [
            ("C_zero_H1_oppk", [(H1, E["C"]["oppk"], "zero", 0)], (H1, E["C"]["oppk"])),
            ("C_zero_H3_t1", [(H3, E["C"]["t1"], "zero", 0)], (H3, E["C"]["t1"])),
            ("C_zero_both", [(H1, E["C"]["oppk"], "zero", 0), (H3, E["C"]["t1"], "zero", 0)],
             (H1, E["C"]["oppk"]))]:
        go_full(rowsD, "C", cond, edits, ce)

    # A boosts
    for b in (1, 2, 4):
        go_full(rowsD, "A", f"A_H1_oppk_b{b}", [(H1, E["A"]["oppk"], "bias", b)],
                (H1, E["A"]["oppk"]), {"head": "L14H1", "b": b})
        go_full(rowsD, "A", f"A_H3_self_b{b}", [(H3, E["A"]["t1"], "bias", b)],
                (H3, E["A"]["t1"]), {"head": "L14H3", "b": b})
        go_full(rowsD, "A", f"A_both_b{b}", [(H1, E["A"]["oppk"], "bias", b), (H3, E["A"]["t1"], "bias", b)],
                (H1, E["A"]["oppk"]), {"head": "H1+H3", "b": b})

    # controls: boost a random other key, b=2
    for gname in ("A", "C"):
        for sd in range(3):
            rng = np.random.default_rng(sd)
            key = torch.tensor([int(rng.choice([k for k in range(64)
                                                if k not in (int(E[gname]["t1"][i]),
                                                             int(E[gname]["oppk"][i]))]))
                                for i in range(len(E[gname]["x"]))])
            for h in (H1, H3):
                go_full(rowsD, gname, f"{gname}_ctrl_H{h}_b2_s{sd}", [(h, key, "bias", 2)],
                        (h, key), {"head": f"L14H{h}", "b": 2})
    pd.DataFrame(rowsD).to_csv(RESULTS / "exp19d_edges.csv", index=False)

    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
