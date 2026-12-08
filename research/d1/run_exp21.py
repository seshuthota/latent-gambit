"""Experiment 21: what else is in x13 at t1, and how do the x13 and attn14 routes overlap?

Same 1,077 matched pairs and both directions as Exp 15c/19.
21a  Patch x12, FFN12, encoder13 attention (whole and per head), and FFN13 neuron sets at t1.
21b  Patch x13@t1, attn14@t1, both, and x13 on all squares with attn14@t1 held at the clean value.

Outputs results/exp21a_x13_parts.csv, exp21b_overlap.csv.
"""
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner, load_model
import run_exp2 as e2
import run_exp10 as e10
import run_exp14_common as c14
import run_exp15c as e15c
import run_exp19_common as c19

L13QKV = "encoder13/mha/QKV/matmul"


def combine(*makers):
    def maker(*args):
        out = []
        for m in makers:
            out += m(*args)
        return out
    return maker


def site_t1_maker(mod, partner):
    """Replace a module's output at t1 with partner[sl] (N,768), handling 2D outputs."""
    def maker(B, sl, r, t1):
        def hook(mm, i, o):
            o3 = o.reshape(B, 64, -1).clone()
            o3[r, t1] = partner[sl].to(o.device, o.dtype)
            return o3.reshape(o.shape)
        return [("hook", mod, hook)]
    return maker


def sqr_maker(idx, vals):
    def maker(B, sl, r, t1):
        m = getattr(inner_holder, c14.SQR13)
        ii = torch.as_tensor(idx, dtype=torch.long, device=t1.device).unsqueeze(0)
        def hook(mm, i, o):
            o3 = o.reshape(B, 64, -1).clone()
            o3[r.unsqueeze(1), t1.unsqueeze(1), ii] = vals[sl].to(o.device, o.dtype)
            return o3.reshape(o.shape)
        return [("hook", m, hook)]
    return maker


inner_holder = None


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


@torch.no_grad()
def capture_sqr_t1(model, g, bs=64):
    mod = getattr(inner(model), c14.SQR13)
    dev = model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        rec = {}
        h = mod.register_forward_hook(lambda mm, i, o: rec.__setitem__("a", o.reshape(B, 64, -1)))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        out.append(rec["a"][r, g["t1"][sl].to(dev)].float().cpu())
    return torch.cat(out)


def main():
    global inner_holder
    t00 = time.time()
    model = load_model("cuda")
    inner_holder = inner(model)
    brake, split, fp, sp, E, pairs, ai, ci, sub = c19.eval_groups_and_pairs()
    other = {"A": "C", "C": "A"}
    pidx = {"A": ci, "C": ai}
    clean, clean_off = c19.clean_pair_metrics(model, sub, brake, 64)
    eff_full = {g: (c14._brake_gap(model, E[g], brake, 64, "off_all")
                    - c14._brake_gap(model, E[g], brake, 64, None)).mean().item() for g in E}
    diff0 = eff_full["A"] - eff_full["C"]
    print(f"pairs {len(pairs)} diff0 {diff0:+.4f}", flush=True)

    rowsA, rowsB = [], []

    def go(table, direction, cond, gname, maker):
        gz = c19.run_edit(model, sub[gname], brake, maker, 64, False)
        gzo = c19.run_edit(model, sub[gname], brake, maker, 64, True)
        r = c19.summary_row(direction, cond, gname, gz, gzo, clean[gname], clean_off[gname], diff0)
        table.append(r)
        print(f"[{direction}] {cond:26s} dgap {r['dgap']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]  "
              f"d_brake {r['d_brake']:+.3f}  closed {r['closed']:+.2f}  flips {r['flips']:.3f}", flush=True)

    # ---- captures for E A/C
    cap = {}
    for gname in ("A", "C"):
        g = E[gname]
        cap[gname] = {
            "z13": capture_z_t1(model, g, 13, 64),
            "sqr13": capture_sqr_t1(model, g, 64),
            "x12": e15c.capture_act(model, g, c14.resolve(inner(model), "encoder12/ln2"), False, 64),
            "ffn12": e15c.capture_act(model, g, c14.inner(model).mlp_output[12], False, 64),
            "attn13": e15c.capture_act(model, g, c14.inner(model).attention_output[13], False, 64),
            "x13": e15c.capture_act(model, g, c14.resolve(inner(model), "encoder13/ln2"), False, 64),
            "attn14": e15c.capture_act(model, g, c14.inner(model).attention_output[14], False, 64),
        }
        print(f"[{gname}] captures done ({time.time() - t00:.0f}s)", flush=True)

    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    lst = lambda s: [int(v) for v in oos[(oos.group == "A") & (oos.set == s)].neurons.iloc[0].split()]  # noqa: E731
    drv = lst("top30_brake")
    sup = [n for n in lst("top30_support") if n not in drv]
    rest = [n for n in range(1024) if n not in set(drv) | set(sup)]
    print(f"drivers {len(drv)} pure supporters {len(sup)} rest {len(rest)}", flush=True)

    idx = {"x12": "encoder12/ln2", "ffn12": None, "attn13": None}
    for gname in ("A", "C"):
        og = other[gname]
        px = pidx[gname]
        # 21a: x12, FFN12, encoder13 attention
        mods = {"x12": c14.resolve(inner(model), "encoder12/ln2"),
                "ffn12": c14.inner(model).mlp_output[12],
                "attn13": c14.inner(model).attention_output[13]}
        for cond in ("x12", "ffn12", "attn13"):
            go(rowsA, f"{gname}_to_{og}", f"{cond}@t1", gname,
               site_t1_maker(mods[cond], cap[og][cond][px]))
        # encoder13 heads one at a time
        qkv13 = getattr(inner(model), L13QKV)
        for h in range(24):
            go(rowsA, f"{gname}_to_{og}", f"L13H{h}@t1", gname,
               c19.z_patch_maker(qkv13, {h: cap[og]["z13"][px, h]}))
        # FFN13 neuron sets at t1
        for cname, ns in [("ffn13_drivers30", drv), ("ffn13_supporters20", sup), ("ffn13_rest974", rest)]:
            vals = cap[og]["sqr13"][px][:, ns]
            go(rowsA, f"{gname}_to_{og}", f"{cname}@t1", gname, sqr_maker(ns, vals))
        # combined FFN13 + encoder13 attention
        all13 = list(range(1024))
        mk = combine(sqr_maker(all13, cap[og]["sqr13"][px]),
                     site_t1_maker(mods["attn13"], cap[og]["attn13"][px]))
        go(rowsA, f"{gname}_to_{og}", "ffn13_all+attn13@t1", gname, mk)

    pd.DataFrame(rowsA).to_csv(RESULTS / "exp21a_x13_parts.csv", index=False)

    # ---- 21b overlap
    for gname in ("A", "C"):
        og = other[gname]
        px = pidx[gname]
        x13mod = c14.resolve(inner(model), "encoder13/ln2")
        a14mod = c14.inner(model).attention_output[14]
        m_x13 = site_t1_maker(x13mod, cap[og]["x13"][px])
        m_a14 = site_t1_maker(a14mod, cap[og]["attn14"][px])
        go(rowsB, f"{gname}_to_{og}", "x13@t1", gname, m_x13)
        go(rowsB, f"{gname}_to_{og}", "attn14@t1", gname, m_a14)
        go(rowsB, f"{gname}_to_{og}", "both@t1", gname, combine(m_x13, m_a14))
        x13all = e15c.capture_act(model, E[og], x13mod, all_squares=True, bs=64)[px]
        own_a14 = cap[gname]["attn14"][ai if gname == "A" else ci]

        def m_all(B, sl, r, t1, x13all=x13all, own_a14=own_a14):

            def hx(mm, i, o):
                o3 = o.reshape(B, 64, -1).clone()
                o3[:] = x13all[sl].to(o.device, o.dtype)
                return o3.reshape(o.shape)

            def ha(mm, i, o):
                o3 = o.clone()
                o3[r, t1] = own_a14[sl].to(o.device, o.dtype)
                return o3
            return [("hook", x13mod, hx), ("hook", a14mod, ha)]
        go(rowsB, f"{gname}_to_{og}", "x13_all_hold_attn14@t1", gname, m_all)

    df = pd.DataFrame(rowsB)
    # interaction and share decomposition using the rows just written
    for direction in sorted(set(df.direction)):
        d = {r.condition: r for r in df[df.direction == direction].itertuples()}
        if {"x13@t1", "attn14@t1", "both@t1"} <= set(d):
            both = d["both@t1"]
            row = {k: getattr(both, k) for k in df.columns}
            row["condition"] = "interaction"
            row["interaction_dgap"] = both.dgap - d["x13@t1"].dgap - d["attn14@t1"].dgap
            row["interaction_dbrake"] = both.d_brake - d["x13@t1"].d_brake - d["attn14@t1"].d_brake
            row["interaction_closed"] = both.closed - d["x13@t1"].closed - d["attn14@t1"].closed
            rowsB.append(row)
    pd.DataFrame(rowsB).to_csv(RESULTS / "exp21b_overlap.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
