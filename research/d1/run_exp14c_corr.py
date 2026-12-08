"""Experiment 14c: corr(support, brake route) across all 1,024 FFN13 neurons under the PZ baseline.

Exp 10 found +0.03 with D_means.  This repeats run_exp10.attribute with the puzzle-based per-square
mean for FFN13 SQR13, on A eval (the same set as the original +0.03).

Output results/exp14_corr.csv.
"""
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, load_model
import run_exp10 as e10
import run_exp14_common as c14


def main():
    t00 = time.time()
    model = load_model("cuda")
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp, sp = c14.puzzle_sources()
    G = {"A": c14.prepare_half("A", split, fp, 1), "C": c14.prepare_half("C", split, sp, 1)}
    pz = torch.load(RESULTS / "exp14_pz_means.pt", weights_only=False)
    mu = pz["sqr13_mean"]
    rows = []
    for gname, g in G.items():
        tot, dirc = e10.attribute(model, g, mu, brake, 64)
        b = (tot - dirc).mean(0).numpy()
        s = -dirc.mean(0).numpy()
        r = np.corrcoef(s, b)[0, 1]
        rho = pd.Series(s).corr(pd.Series(b), method="spearman")
        rows.append({"group": gname, "n_neurons": 1024, "pearson": r, "spearman": rho,
                     "brake_route_sum": (tot - dirc).sum(1).mean().item(),
                     "support_sum": (-dirc).sum(1).mean().item(),
                     "n_brake_gt_.01": int((b > 0.01).sum()), "n_support_gt_.02": int((s > 0.02).sum())})
        print(f"[{gname}] corr(support, brake route) pearson {r:+.3f} spearman {rho:+.3f}  "
              f"brake sum {(tot - dirc).sum(1).mean():+.3f} support sum {(-dirc).sum(1).mean():+.3f}",
              flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "exp14_corr.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
