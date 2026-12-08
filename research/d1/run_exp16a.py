"""Experiment 16a: held-out replication on group B.

B was never used for any selection.  Apply the Exp 7 filter to all of B and measure the clean gap,
brake activation/effect, FFN13 top-10/top-30 driver mean-replacement (D_means and a PZ baseline that
contains neither B nor any eval puzzle), the Exp 13 brake swap to C's selection mean, and the
L12H12+L13H3 look-ahead cut.

Output results/exp16a_B.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, load_model
import run_exp7 as e7
import run_exp10 as e10
import run_exp13 as e13
import run_exp14_common as c14

CONS = {
    "mean_gap": None, "brake_act_t1": None, "brake_off_t1": None, "brake_off_all": None,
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
    fp, sp = c14.puzzle_sources()
    B = c14.prepare_all("B", fp)
    N = len(B["x"])
    print(f"B n={N} after Exp 7 filter", flush=True)

    g0 = c14._brake_gap(model, B, brake, args.bs, None)
    g1 = c14._brake_gap(model, B, brake, args.bs, "off_t1")
    ga = c14._brake_gap(model, B, brake, args.bs, "off_all")
    act = c14.brake_activation(model, B, brake, args.bs)
    eff_all = (ga - g0).mean().item()
    eff_t1 = (g1 - g0).mean().item()
    print(f"[B] gap {g0.mean():+.4f}  act {act.mean():.1f}  eff_t1 {eff_t1:+.4f}  eff_all {eff_all:+.4f}",
          flush=True)

    rows = [{"group": "B", "condition": "clean", "n": N, "value": g0.mean().item()},
            {"group": "B", "condition": "brake_act_t1", "n": N, "value": act.mean().item()},
            {"group": "B", "condition": "brake_eff_off_t1", "n": N, "value": eff_t1},
            {"group": "B", "condition": "brake_eff_off_all", "n": N, "value": eff_all}]

    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    lst = lambda s: [int(v) for v in oos[(oos.group == "A") & (oos.set == s)].neurons.iloc[0].split()]  # noqa: E731
    pz = torch.load(RESULTS / "exp14_pz_means_noB.pt", weights_only=False)
    Dsqr = c14.d_means_sqr13(model, args.bs)
    for cname, ns in [("top10_drivers", lst("top10_brake")), ("top30_drivers", lst("top30_brake"))]:
        for bname, mu in [("D_means", Dsqr), ("PZ_noB_mean", pz["sqr13_mean"])]:
            gz = c14.sqr_run(model, B, ns, mu, brake, args.bs)
            gzo = c14.sqr_run(model, B, ns, mu, brake, args.bs, off=True)
            dgap = (gz - g0).mean().item()
            d_brake = (gzo - gz).mean().item() - eff_all
            fl = ((gz > 0) != (g0 > 0)).float().mean().item()
            rows.append({"group": "B", "condition": f"FFN13_{cname}@{bname}", "n": N,
                         "value": dgap, "d_brake": d_brake, "brake_route": -d_brake,
                         "direct": dgap + d_brake, "flips": fl})
            print(f"[B] {cname} {bname}: dgap {dgap:+.3f}  brake route {-d_brake:+.3f}  flips {fl:.3f}",
                  flush=True)

    # Exp 13 style brake swap: brake at t1 := C selection mean
    Csel = c14.prepare_half("C", split, sp, 0)
    muB = e13.t1_mean(model, Csel, c14.SQR, args.bs)[brake]
    gs = e13.brake_run(model, B, brake, args.bs, "swap", muB)
    rows.append({"group": "B", "condition": "brake@t1:=C_sel_mean", "n": N,
                 "value": (gs - g0).mean().item(), "flips": ((gs > 0) != (g0 > 0)).float().mean().item()})
    print(f"[B] brake->C sel mean: dgap {(gs - g0).mean():+.3f}  flips "
          f"{((gs > 0) != (g0 > 0)).float().mean():.3f}", flush=True)

    # look-ahead cut (Exp 7)
    run = e7.Run(model, brake)
    b0, cg0, _ = run(B, bs=args.bs)
    b1, cg1, _ = run(B, cuts={(12, 12): B["t3"], (13, 3): B["t3"]}, bs=args.bs)
    rows.append({"group": "B", "condition": "cut_L12H12_L13H3_gap_change", "n": N,
                 "value": (cg1 - cg0).mean().item(),
                 "brake_change_pct": 100 * ((b1 - b0).mean() / b0.mean()).item()})
    print(f"[B] look-ahead cut both: gap change {(cg1 - cg0).mean():+.3f}  brake "
          f"{100 * ((b1 - b0).mean() / b0.mean()).item():+.1f}%", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp16a_B.csv", index=False)
    print(df.round(4).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
