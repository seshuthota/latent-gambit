"""Exp 27: is the A/C difference at t1 present in the input, or computed in the middle layers?

Same pairs, eval half, metric and directions as 23a. New patch sites at t1 (partner's value at its t1):
  input planes (all 112 at the t1 cell), embedding output (ip_add_gate), x0, x1, x2, x5, x7
plus x9, x12 again as anchors. Saves per-pair brake-effect change at x9 (A->C).
Output results/exp27_sweep.csv, exp27_board.csv
"""
import time
import chess
import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner, load_model
import run_exp14_common as c14
import run_exp15c as e15c
import run_exp19_common as c19
import run_exp21 as e21
import run_exp23_common as c23
from run_exp2 import subset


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
    print(f"eval pairs {len(ev)}; diff0 {diff0:+.4f}", flush=True)
    m = inner(model)
    sites = {"emb": "ip_add_gate", "x0": "encoder0/ln2", "x1": "encoder1/ln2", "x2": "encoder2/ln2",
             "x5": "encoder5/ln2", "x7": "encoder7/ln2", "x9": "encoder9/ln2", "x12": "encoder12/ln2"}
    mods = {k: c14.resolve(m, v) for k, v in sites.items()}
    cap = {g: {k: e15c.capture_act(model, E[g], mods[k], False, 64) for k in mods} for g in ("A", "C")}
    print(f"captures ({time.time() - t00:.0f}s)", flush=True)
    t1_same = (E["A"]["t1"][ai] == E["C"]["t1"][ci]).float().mean().item()
    print(f"pairs with identical t1 token: {t1_same:.3f}", flush=True)

    rows = []
    def go(direction, cond, gname, maker, g=None):
        g = g or sub_ev[gname]
        gz = c19.run_edit(model, g, brake, maker, 64, False)
        gzo = c19.run_edit(model, g, brake, maker, 64, True)
        r = c19.summary_row(direction, cond, gname, gz, gzo, clean[gname], clean_off[gname], diff0)
        rows.append(r)
        print(f"[{direction}] {cond:12s} dgap {r['dgap']:+.3f}  d_brake {r['d_brake']:+.3f} "
              f"[{r['db_ci_lo']:+.3f},{r['db_ci_hi']:+.3f}]  closed {r['closed']:+.2f}  flips {r['flips']:.3f}", flush=True)
        return gz, gzo

    noop = lambda B, sl, r, t1: []
    per_pair = {}
    for gname in ("A", "C"):
        og = other[gname]
        px = c23.partner_idx(gname, ai, ci)[ev]
        d = f"{gname}_to_{og}"
        # input planes at t1
        g = dict(sub_ev[gname]); x = g["x"].clone()
        tp = E[og]["t1"][px]
        xo = E[og]["x"][px]
        t1 = g["t1"]
        for i in range(len(x)):
            r_, c_ = divmod(int(t1[i]), 8); ro, co = divmod(int(tp[i]), 8)
            x[i, :, r_, c_] = xo[i, :, ro, co]
        g["x"] = x
        go(d, "input@t1", gname, noop, g)
        for key in sites:
            gz, gzo = go(d, f"{key}@t1", gname, e21.site_t1_maker(mods[key], cap[og][key][px]))
            if key == "x9":
                per_pair[gname] = ((gzo - gz) - (clean_off[gname] - clean[gname])).numpy()
        pd.DataFrame(rows).to_csv(RESULTS / "exp27_sweep.csv", index=False)

    np.save(RESULTS / "exp27_perpair_x9.npy", per_pair["A"])
    print(f"done in {(time.time() - t00) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
