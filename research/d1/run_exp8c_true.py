"""Experiment 8c follow-up: check the path-patch split against the *true* brake effect.

The path patch in run_exp8c.py restores only the 30 brake neurons at t1. A stricter question is:
how much does each component change the brake's actual effect on the gap, gap(brake off) -
gap(brake on)? This script measures that for the same top components on A eval, using one extra
pass per component (brake off while the component is ablated). It is a second method for the same
question and a check on the local M readout.

Run after run_exp8c.py. Outputs results/exp8c_true.csv.
"""
import argparse
import time

import pandas as pd
import torch

from common import LLL, RESULTS, load_model
from run_exp2 import NeuronOff
from run_exp8c import pick_components
import run_exp8_common as c8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--group", default="A", choices=["A", "C"])
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    w = torch.load(RESULTS / "exp8a_attr.pt", weights_only=False)["w"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    g = c8.prepare(args.group, split, fp if args.group == "A" else sp)
    run = c8.BrakeRun(model, brake, w)

    top, ctrl = pick_components()
    specs = top + ctrl

    M0, g0, _ = run(g)
    with NeuronOff(model, brake):
        _, g_off, _ = run(g)
    clean_eff = (g_off - g0).mean().item()
    print(f"group {args.group}: clean brake effect {clean_eff:+.3f}", flush=True)

    pp = pd.read_csv(RESULTS / "exp8c_path_patch.csv")
    rows = []
    for spec in specs:
        name = c8.spec_name(spec)
        base = pp[(pp.group == args.group) & (pp.component == name) & (pp.ablation == "zero")].iloc[0]
        t0 = time.time()
        with NeuronOff(model, brake):
            _, g_off_c, _ = run(g, zero=[spec])
        gz_mean = g0.mean().item() + base.total_dgap
        true_eff = g_off_c.mean().item() - gz_mean
        rows.append(c8.row_for(spec, dM_total=base.total_dM, dgap_total=base.total_dgap,
                               through_path_patch=base.through_brake_dgap,
                               true_brake_effect=true_eff, d_true_brake_effect=true_eff - clean_eff,
                               random_control=bool(spec in ctrl)))
        print(f"{name:8s} dgap {base.total_dgap:+.3f} through {base.through_brake_dgap:+.3f}  "
              f"true effect {true_eff:+.3f} (d {true_eff - clean_eff:+.3f})  ({time.time() - t0:.0f}s)",
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"exp8c_true_{args.group}.csv", index=False)
    df["true_frac"] = -df.d_true_brake_effect / df.dgap_total
    print(df.round(3).to_string(index=False))
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
