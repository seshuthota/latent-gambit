"""Experiment 8c: path patching. How much of each top component's effect on the gap flows
through the brake at t1?

For a component C:
  1. zero (or mean-ablate) C and record the 30 brake activations.
  2. run clean but overwrite the brake at t1 with the values from step 1.
  through_brake = gap(step 2) - gap(clean)
  total         = gap(step 1) - gap(clean)
  fraction      = through_brake / total
The rest of the effect is everything that does not pass through the brake at t1.

Top components are taken from the real-ablation check in 8a (fallback: attribution). Two random
components are added as controls. The top three are repeated with mean ablation over D_means.

Outputs:
  results/exp8c_path_patch.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, load_group, load_model
import run_exp8_common as c8


def pick_components(n_top=6, n_ctrl=2, seed=9):
    p = RESULTS / "exp8a_ablation_check.csv"
    if p.exists():
        df = pd.read_csv(p)
        real = df[~df.random_control].copy()
        real["abs"] = real.dM_real.abs()
        top = [tuple(r) for r in real.sort_values("abs", ascending=False)
               [["kind", "layer", "head"]].head(n_top).itertuples(index=False)]
    else:
        df = pd.read_csv(RESULTS / "exp8a_upstream_attr.csv")
        real = df[df.group == "A"].copy()
        real["abs"] = real.dM_pred.abs()
        top = [tuple(r) for r in real.sort_values("abs", ascending=False)
               [["kind", "layer", "head"]].head(n_top).itertuples(index=False)]
    top = [("head", int(k[1]), int(k[2])) if k[0] == "head" else (k[0], int(k[1])) for k in top]
    rng = np.random.default_rng(seed)
    pool = [s for s in c8.all_components() if s not in top]
    ctrl = [pool[i] for i in rng.choice(len(pool), n_ctrl, replace=False)]
    return top, ctrl


def run_one(run, g, spec, mode, base, means=None):
    M0, g0, a0 = base
    if mode == "zero":
        Mz, gz, az = run(g, zero=[spec])
    else:
        Mz, gz, az = run(g, means={spec: means[spec]})
    r = torch.arange(len(g["x"]))
    pt = a0.clone()
    pt[r, g["t1"]] = az[r, g["t1"]]
    Mp, gp, _ = run(g, patch=pt)
    return {"M0": M0, "g0": g0, "Mz": Mz, "gz": gz, "Mp": Mp, "gp": gp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    w = torch.load(RESULTS / "exp8a_attr.pt", weights_only=False)["w"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    G = {"A": c8.prepare("A", split, fp), "C": c8.prepare("C", split, sp)}
    run = c8.BrakeRun(model, brake, w)

    top, ctrl = pick_components()
    specs = top + ctrl
    print("top:", [c8.spec_name(s) for s in top], "controls:", [c8.spec_name(s) for s in ctrl], flush=True)

    # per-square means for the mean-ablation repeat (top 3 + controls)
    mean_specs = top[:3] + ctrl
    t0 = time.time()
    means = c8.collect_component_means(model, load_group("D_means")["x"], mean_specs, args.bs)
    print(f"component means from D_means ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for gname, g in G.items():
        base = run(g)
        for i, spec in enumerate(specs):
            modes = ["zero"] + (["mean"] if spec in mean_specs else [])
            for mode in modes:
                r = run_one(run, g, spec, mode, base, means)
                total = (r["gz"] - r["g0"]).mean().item()
                through = (r["gp"] - r["g0"]).mean().item()
                totalM = (r["Mz"] - r["M0"]).mean().item()
                rows.append(c8.row_for(spec, group=gname, ablation=mode, n=len(g["x"]),
                                       total_dgap=total, through_brake_dgap=through,
                                       frac_through=through / total if total else np.nan,
                                       total_dM=totalM,
                                       random_control=bool(spec in ctrl)))
                print(f"[{gname}] {c8.spec_name(spec):8s} {mode:4s} total {total:+.3f}  through {through:+.3f}  "
                      f"frac {rows[-1]['frac_through'] if total else float('nan'):+.2f}  "
                      f"dM {totalM:+.3f}  ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "exp8c_path_patch.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
