"""Experiment 8 sanity check: reproduce the Experiment 7 reference numbers before building on them.

References (HANDOVER_exp8.md, from run_exp7.py on A eval, n=1680):
  clean brake activation at t1     1517.2
  "cut both" (L12H12 + L13H3, t1->t3 entry) gap change   -1.038
  same cut, brake patched to clean values                -0.952

The shared GPU is unusable (another job holds ~6.8/7.5 GiB), so this runs on CPU unless
--device cuda is passed and there is room.

Writes results/exp8_sanity.csv.
"""
import argparse
import time

import pandas as pd
import torch

from common import LLL, RESULTS, load_model
from run_exp2 import subset
import run_exp7 as e7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    t00 = time.time()
    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    g = e7.prepare("A", split, fp)
    run = e7.Run(model, brake)
    print(f"prepared A eval n={len(g['x'])} ({time.time() - t00:.0f}s)", flush=True)

    b0, g0, a0 = run(g)
    both = {(12, 12): g["t3"], (13, 3): g["t3"]}
    _, g1, _ = run(g, cuts=both)
    _, g2, _ = run(g, cuts=both, patch=a0)

    row = {"group": "A", "n": len(g["x"]), "clean_brake_t1": b0.mean().item(),
           "cut_both_dgap": (g1 - g0).mean().item(),
           "cut_both_held_clean_dgap": (g2 - g0).mean().item()}
    ref = {"clean_brake_t1": 1517.2, "cut_both_dgap": -1.038, "cut_both_held_clean_dgap": -0.952}
    row |= {f"ref_{k}": v for k, v in ref.items()}
    pd.DataFrame([row]).to_csv(RESULTS / "exp8_sanity.csv", index=False)
    for k, v in ref.items():
        got = row[k]
        print(f"{k:28s} got {got:9.3f}   ref {v:9.3f}   diff {got - v:+.3f}", flush=True)
    print(f"done in {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
