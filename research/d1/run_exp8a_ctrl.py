"""Experiment 8a control: is the upstream attribution specific to the brake, or generic FFN14 drive?

Repeat the M attribution with the same effect-weighted readout but over 30 random FFN14 neurons
(disjoint from the brake), on A eval. If upstream components affect both readouts similarly, their
attribution is generic; a brake-specific component shows a different pattern.

Outputs:
  results/exp8a_ctrl_attr.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, load_model
import run_exp8_common as c8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    stored = torch.load(RESULTS / "exp8a_attr.pt", weights_only=False)
    w = stored["w"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    g = c8.prepare("A", split, fp)
    comps = stored["specs"]

    pool = np.setdiff1d(np.arange(c8.N_NEU), np.asarray(brake))
    ctrl = np.random.default_rng(args.seed).choice(pool, 30, replace=False).tolist()
    wc, _ = c8.effect_weights(model, g, ctrl, args.bs)
    print(f"random control neurons: {sorted(ctrl)}", flush=True)
    print(f"w_ctrl: mean {wc.mean():.6f}  min {wc.min():.6f}  max {wc.max():.6f}", flush=True)

    t0 = time.time()
    attr = c8.attribute_M(model, g, wc, ctrl, comps, args.bs)
    print(f"control attribution done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame([c8.row_for(s, dM_pred_ctrl=attr[s].mean().item(), dM_pred_ctrl_sd=attr[s].std().item(),
                                  dM_pred_brake=stored["attrA"][s].mean().item())
                       for s in comps])
    df.to_csv(RESULTS / "exp8a_ctrl_attr.csv", index=False)
    r = np.corrcoef(df.dM_pred_brake, df.dM_pred_ctrl)[0, 1]
    rs = df.dM_pred_brake.corr(df.dM_pred_ctrl, method="spearman")
    print(f"brake vs random-neuron attribution: r={r:.3f}  spearman={rs:.3f}")
    df["absb"] = df.dM_pred_brake.abs()
    print(df.sort_values("absb", ascending=False).head(12).round(4).to_string(index=False))
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
