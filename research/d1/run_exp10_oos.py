"""Experiment 10 out-of-sample check: rank FFN13 brake-driver / supporter neurons on the A
*selection* half, then mean-replace them at t1 on A eval and C eval (which Exp 10 ranked in-sample).
Output results/exp10_oos.csv.
"""
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, load_group, load_model
import run_exp7 as e7
import run_exp10 as e10
from run_exp2 import subset


def prepare_half(gname, split, src, half):
    s = dict(split)
    s[gname] = (split[gname][0], split[gname][half])
    return e7.prepare(gname, s, src)


def main():
    model = load_model("cuda")
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sel = prepare_half("A", split, fp, 0)
    G = {"A": e7.prepare("A", split, fp), "C": e7.prepare("C", split, sp)}
    mu = e10.square_means(model, load_group("D_means")["x"], 128)
    tot, dirc = e10.attribute(model, sel, mu, brake, 64)
    b, s = (tot - dirc).mean(0).numpy(), -dirc.mean(0).numpy()
    print(f"A selection n={len(sel['x'])}")
    old = pd.read_csv(RESULTS / "exp10_ffn13_neurons.csv")
    for k in (10, 30):
        print(f"top-{k} brake overlap with in-sample ranking: "
              f"{len(set(np.argsort(-b)[:k]) & set(np.argsort(-old.A_brake.values)[:k]))}")
    rng = np.random.default_rng(1)
    sets = {"top10_brake": np.argsort(-b)[:10], "top30_brake": np.argsort(-b)[:30],
            "top30_support": np.argsort(-s)[:30], "random30": rng.choice(1024, 30, replace=False)}
    rows = []
    for gname, g in G.items():
        g0 = e10.replace_run(model, g, mu, [], brake, 128)
        g0off = e10.replace_run(model, g, mu, [], brake, 128, off=True)
        eff0 = (g0off - g0).mean().item()
        for name, ns in sets.items():
            ns = [int(j) for j in ns]
            gz = e10.replace_run(model, g, mu, ns, brake, 128)
            gzoff = e10.replace_run(model, g, mu, ns, brake, 128, off=True)
            d_eff = (gzoff - gz).mean().item() - eff0
            dgap = (gz - g0).mean().item()
            flip = ((gz > 0) != (g0 > 0)).float().mean().item()
            rows.append({"group": gname, "set": name, "real_total": dgap, "real_brake": -d_eff,
                         "real_direct": dgap + d_eff, "flip_frac": flip,
                         "neurons": " ".join(map(str, ns))})
            print(f"[{gname}] {name:14s} dgap {dgap:+.3f}  brake {-d_eff:+.3f}  direct {dgap + d_eff:+.3f}  flip {flip:.3f}")
    pd.DataFrame(rows).to_csv(RESULTS / "exp10_oos.csv", index=False)


if __name__ == "__main__":
    main()
