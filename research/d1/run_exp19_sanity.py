"""Experiment 19 sanity gate. Reproduce the Exp 14-18 reference numbers before anything else.

Reference:
  A eval brake effect off all squares +1.201 (C +0.541)
  15c matched pairs x13 @t1 A->C closed 0.831, d_brake -0.548
  15c matched pairs attn14 @t1 A->C closed 0.517, d_brake -0.341
  15c matched pairs ffn13 @t1 A->C closed 0.564
  Exp 17 clean full-PV solve rate 0.8855

Output results/exp19_sanity.csv. Exit 1 if any value is off by > 0.005.
"""
import math
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, load_model
from run_exp2 import subset
import run_exp4 as e4
import run_exp13 as e13
import run_exp14_common as c14
import run_exp15b as e15b
import run_exp15c as e15c

EXPECT = {"A_brake_eff": 1.201, "C_brake_eff": 0.541,
          "x13_closed": 0.831, "x13_d_brake": -0.548,
          "attn14_closed": 0.517, "attn14_d_brake": -0.341,
          "ffn13_closed": 0.564, "ffn13_d_brake": -0.372, "clean_solve": 0.8855}


def load_pairs(model, G):
    p = pd.read_csv(RESULTS / "exp15c_pairs.csv")
    ia = {pid: i for i, pid in enumerate(G["A"]["ids"])}
    ic = {pid: i for i, pid in enumerate(G["C"]["ids"])}
    ai = torch.as_tensor([ia[x] for x in p.a_id])
    ci = torch.as_tensor([ic[x] for x in p.c_id])
    return p, ai, ci, {"A": subset(G["A"], ai), "C": subset(G["C"], ci)}


def main():
    t00 = time.time()
    model = load_model("cuda")
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp, sp = c14.puzzle_sources()
    E = {"A": c14.prepare_half("A", split, fp, 1), "C": c14.prepare_half("C", split, sp, 1)}
    pairs, ai, ci, sub = load_pairs(model, E)
    print(f"pairs {len(pairs)}", flush=True)

    rows = []
    eff_full = {}
    for g in ("A", "C"):
        g0 = c14._brake_gap(model, E[g], brake, 64, None)
        g1 = c14._brake_gap(model, E[g], brake, 64, "off_all")
        eff_full[g] = (g1 - g0).mean().item()
        rows.append((f"{g}_brake_eff", eff_full[g]))
    diff0 = eff_full["A"] - eff_full["C"]
    print(f"brake effects A {eff_full['A']:+.4f} C {eff_full['C']:+.4f} diff {diff0:+.4f}", flush=True)

    clean = {g: c14._brake_gap(model, sub[g], brake, 64, None) for g in sub}
    clean_off = {g: c14._brake_gap(model, sub[g], brake, 64, "off_all") for g in sub}

    for key, ref in [("x13", "x13"), ("attn14", "attn14"), ("ffn13", "ffn13")]:
        mod = c14.resolve(c14.inner(model), e15c.SITES[key])
        act = e15c.capture_act(model, E["C"], mod, all_squares=False, bs=64)
        gz, gzo = e15b.run_site(model, sub["A"], mod, act[ci], brake, 64,
                                tokens=sub["A"]["t1"], per_position=True)
        d_b = (gzo - gz).mean().item() - (clean_off["A"] - clean["A"]).mean().item()
        closed = -d_b / diff0
        rows += [(f"{key}_closed", closed), (f"{key}_d_brake", d_b)]
        print(f"{key}@t1 A->C d_brake {d_b:+.4f} closed {closed:+.3f}", flush=True)

    # Exp 17 clean solve rate
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")
    base = e4.puzzle_boards(puzzles)
    e4.MARGINS = [math.inf]
    import run_exp17 as e17
    r = e4.solve_rates(model, puzzles, base, [], None, decide_fn=e17.make_decide())
    rows.append(("clean_solve", r[math.inf].mean()))
    print(f"clean solve {r[math.inf].mean():.4f}", flush=True)

    df = pd.DataFrame(rows, columns=["quantity", "obtained"])
    df["expected"] = [EXPECT[q] for q in df.quantity]
    df["abs_diff"] = (df.obtained - df.expected).abs()
    df["passed"] = df.abs_diff <= 0.005
    df.to_csv(RESULTS / "exp19_sanity.csv", index=False)
    print(df.round(5).to_string(index=False), flush=True)
    bad = df[~df.passed]
    print("SANITY PASSED" if not len(bad) else "SANITY FAILED", flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")
    raise SystemExit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
