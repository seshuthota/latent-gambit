"""Experiment 23a: sublayer sweep at t1, localizing the x12 carrier.

Matched pairs (eval half), both directions. Patches x11/x10/x9, encoder12 attention (whole and per
head), FFN12/11/10, combined FFN12+attn12, and x12 on all-but-t1 / all squares. Reports the depth
profile x9..x13.

Output results/exp23a_sweep.csv.
"""
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner, load_model
import run_exp14_common as c14
import run_exp15c as e15c
import run_exp19_common as c19
import run_exp21 as e21
import run_exp23_common as c23

L12QKV = "encoder12/mha/QKV/matmul"


@torch.no_grad()
def capture_z_t1(model, g, layer, bs=64):
    m = inner(model)
    dev = model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        rec = {}
        h = getattr(m, f"encoder{layer}/mha/QKV/matmul").register_forward_hook(
            lambda mm, i, o: rec.__setitem__("z", o[r, :, g["t1"][sl].to(o.device)].detach()))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        out.append(rec["z"].float().cpu())
    return torch.cat(out)


def x12_all_maker(mod, partner, keep_t1):
    def maker(B, sl, r, t1):
        def hook(mm, i, o):
            o3 = o.reshape(B, 64, -1).clone()
            o3[:] = partner[sl].to(o.device, o.dtype)
            if keep_t1:
                o3[r, t1] = o.reshape(B, 64, -1)[r, t1]
            return o3.reshape(o.shape)
        return [("hook", mod, hook)]
    return maker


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
    print(f"pairs: selection {len(sel)} eval {len(ev)}; diff0 {diff0:+.4f}", flush=True)

    sites = {"x12": "encoder12/ln2", "x11": "encoder11/ln2", "x10": "encoder10/ln2",
             "x9": "encoder9/ln2", "x13": "encoder13/ln2"}
    ffn = {"ffn12": 12, "ffn11": 11, "ffn10": 10}
    mods = {k: c14.resolve(inner(model), v) for k, v in sites.items()}
    for k, L in ffn.items():
        mods[k] = inner(model).mlp_output[L]
    mods["attn12"] = inner(model).attention_output[12]

    cap, z12 = {}, {}
    for gname in ("A", "C"):
        g = E[gname]
        cap[gname] = {k: e15c.capture_act(model, g, mods[k], False, 64) for k in mods}
        cap[gname]["x12_all"] = e15c.capture_act(model, E[gname], mods["x12"], True, 64)
        z12[gname] = capture_z_t1(model, g, 12, 64)
        print(f"[{gname}] captures ({time.time() - t00:.0f}s)", flush=True)

    rows = []

    def go(direction, cond, gname, maker):
        gz = c19.run_edit(model, sub_ev[gname], brake, maker, 64, False)
        gzo = c19.run_edit(model, sub_ev[gname], brake, maker, 64, True)
        r = c19.summary_row(direction, cond, gname, gz, gzo, clean[gname], clean_off[gname], diff0)
        rows.append(r)
        print(f"[{direction}] {cond:26s} dgap {r['dgap']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]  "
              f"d_brake {r['d_brake']:+.3f}  closed {r['closed']:+.2f}  flips {r['flips']:.3f}", flush=True)

    for gname in ("A", "C"):
        og = other[gname]
        px = c23.partner_idx(gname, ai, ci)[ev]
        # depth profile
        for key in ("x9", "x10", "x11", "x12", "x13"):
            go(f"{gname}_to_{og}", f"{key}@t1", gname, e21.site_t1_maker(mods[key], cap[og][key][px]))
        for key in ("attn12", "ffn12", "ffn11", "ffn10"):
            go(f"{gname}_to_{og}", f"{key}@t1", gname, e21.site_t1_maker(mods[key], cap[og][key][px]))
        qkv12 = getattr(inner(model), L12QKV)
        for h in range(24):
            go(f"{gname}_to_{og}", f"L12H{h}@t1", gname,
               c19.z_patch_maker(qkv12, {h: z12[og][px, h]}))
        go(f"{gname}_to_{og}", "ffn12+attn12@t1", gname,
           e21.combine(e21.site_t1_maker(mods["ffn12"], cap[og]["ffn12"][px]),
                       e21.site_t1_maker(mods["attn12"], cap[og]["attn12"][px])))
        go(f"{gname}_to_{og}", "x12@all_but_t1", gname,
           x12_all_maker(mods["x12"], cap[og]["x12_all"][px], True))
        go(f"{gname}_to_{og}", "x12@all", gname,
           x12_all_maker(mods["x12"], cap[og]["x12_all"][px], False))
        pd.DataFrame(rows).to_csv(RESULTS / "exp23a_sweep.csv", index=False)

    # interaction of FFN12 + attn12 vs x12
    for direction in sorted(set(r["direction"] for r in rows)):
        d = {r["condition"]: r for r in rows if r["direction"] == direction}
        if {"ffn12@t1", "attn12@t1", "ffn12+attn12@t1"} <= set(d):
            for k in ("dgap", "d_brake", "closed"):
                d["ffn12+attn12@t1"][f"interaction_{k}"] = (d["ffn12+attn12@t1"][k]
                                                            - d["ffn12@t1"][k] - d["attn12@t1"][k])
    pd.DataFrame(rows).to_csv(RESULTS / "exp23a_sweep.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
