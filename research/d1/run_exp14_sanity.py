"""Experiment 14a: sanity gate. Reproduce every row of the reference table before anything else.

Reference (A eval n=1,680, C eval n=1,457 after prepare):
  mean gap A -0.743, C +2.566
  brake activations at t1 A 1517.224, C 931.000
  brake effect off all squares A +1.201, C +0.541
  brake effect off at t1 only A +1.094, C +0.334
  brake at t1 := other group's selection mean: A +0.745 (55.3% flip), C -0.512 (1.9% flip)
  FFN13 top-10 drivers mean-replaced at t1 (D_means): A +0.292 (26.5% flip), C +0.096 (0.1% flip)

Output results/exp14_sanity.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, load_group, load_model
from run_exp2 import subset
import run_exp7 as e7
import run_exp10 as e10
import run_exp13 as e13
from run_exp14_common import prepare_half, puzzle_sources, SQR

EXPECT = {
    ("A", "mean_gap"): -0.743, ("C", "mean_gap"): 2.566,
    ("A", "brake_act_t1"): 1517.224, ("C", "brake_act_t1"): 931.000,
    ("A", "brake_eff_all"): 1.201, ("C", "brake_eff_all"): 0.541,
    ("A", "brake_eff_t1"): 1.094, ("C", "brake_eff_t1"): 0.334,
    ("A", "brake_swap_dgap"): 0.745, ("C", "brake_swap_dgap"): -0.512,
    ("A", "brake_swap_flip"): 0.553, ("C", "brake_swap_flip"): 0.019,
    ("A", "ffn13_top10_dgap"): 0.292, ("C", "ffn13_top10_dgap"): 0.096,
    ("A", "ffn13_top10_flip"): 0.265, ("C", "ffn13_top10_flip"): 0.001,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp, sp = puzzle_sources()
    S, E = {}, {}
    for gname, src in [("A", fp), ("C", sp)]:
        S[gname] = prepare_half(gname, split, src, 0)
        E[gname] = prepare_half(gname, split, src, 1)
        print(f"{gname}: selection n={len(S[gname]['x'])} eval n={len(E[gname]['x'])}", flush=True)

    rows = []
    objs = {}
    for gname, g in E.items():
        g0 = e13.brake_run(model, g, brake, args.bs)
        g1 = e13.brake_run(model, g, brake, args.bs, "off_t1")
        ga = e13.brake_run(model, g, brake, args.bs, "off_all")
        act = e13.brake_grad(model, g, brake, args.bs)[0].sum(1).mean().item()
        objs[gname] = {"clean": g0}
        rows += [(gname, "mean_gap", g0.mean().item()), (gname, "brake_act_t1", act),
                 (gname, "brake_eff_all", (ga - g0).mean().item()),
                 (gname, "brake_eff_t1", (g1 - g0).mean().item())]
        print(f"[{gname}] n={len(g0)} gap {g0.mean():+.4f}  act {act:.3f}  "
              f"eff_all {(ga - g0).mean():+.4f}  eff_t1 {(g1 - g0).mean():+.4f}", flush=True)

    muB = {gname: e13.t1_mean(model, S[gname], SQR, args.bs)[brake] for gname in S}
    other = {"A": "C", "C": "A"}
    for gname, g in E.items():
        gs = e13.brake_run(model, g, brake, args.bs, "swap", muB[other[gname]])
        g0 = objs[gname]["clean"]
        rows += [(gname, "brake_swap_dgap", (gs - g0).mean().item()),
                 (gname, "brake_swap_flip", ((gs > 0) != (g0 > 0)).float().mean().item())]
        print(f"[{gname}] brake->{other[gname]} mean dgap {(gs - g0).mean():+.4f} "
              f"flip {((gs > 0) != (g0 > 0)).float().mean():.4f}", flush=True)

    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    ns = [int(v) for v in oos[(oos.group == "A") & (oos.set == "top10_brake")].neurons.iloc[0].split()]
    mu = e10.square_means(model, load_group("D_means")["x"], 128)
    for gname, g in E.items():
        gz = e10.replace_run(model, g, mu, ns, brake, args.bs)
        g0 = objs[gname]["clean"]
        rows += [(gname, "ffn13_top10_dgap", (gz - g0).mean().item()),
                 (gname, "ffn13_top10_flip", ((gz > 0) != (g0 > 0)).float().mean().item())]
        print(f"[{gname}] FFN13 top10@t1 dgap {(gz - g0).mean():+.4f} "
              f"flip {((gz > 0) != (g0 > 0)).float().mean():.4f}", flush=True)

    df = pd.DataFrame(rows, columns=["group", "quantity", "obtained"])
    df["expected"] = [EXPECT[(r.group, r.quantity)] for r in df.itertuples()]
    df["abs_diff"] = (df.obtained - df.expected).abs()
    # tolerances: 3 decimals for logits, 0.1 for activation sums
    df["passed"] = np.where(df.quantity == "brake_act_t1", df.abs_diff <= 0.1, df.abs_diff <= 5e-4)
    df.to_csv(RESULTS / "exp14_sanity.csv", index=False)
    print("\n" + df.round(4).to_string(index=False), flush=True)
    bad = df[~df.passed]
    if len(bad):
        print("\nSANITY FAILED:", bad[["group", "quantity", "expected", "obtained"]].to_string(index=False))
    else:
        print("\nSANITY PASSED")
    print(f"done in {(time.time() - t00) / 60:.1f} min")
    raise SystemExit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
