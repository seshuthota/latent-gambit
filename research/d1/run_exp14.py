"""Experiment 14b: do the Exp 9/10 headlines survive a puzzle-based baseline?

Baselines:
  D_means_mean    per-square mean over the CCRL positions used since Exp 9
  PZ_mean         per-square mean over the puzzle pool (B + A/C selection halves, equal group weight)
  PZ_resample     same-square values from a random pool position, seeds 0-4

Re-tested claims:
  (i)   FFN13 at t1 only (Exp 9):  dgap and change in the brake effect, A and C
  (ii)  FFN11 and FFN12 on all squares (Exp 9): |d brake| <= 0.17, A
  (iii) Exp 10 top-10/top-30 drivers, top-30 supporters and 3 random 30-sets at t1:
        dgap, brake route, direct route, flips, A and C

All replacement values come from the puzzle pool, which contains no eval puzzle.  Every headline
number gets a 95% bootstrap CI over puzzles (1,000 resamples, seed 0).

Outputs results/exp14_baselines.csv, results/exp14_pz_means.pt, results/exp14_pz_means_noB.pt.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, load_group, load_model
import run_exp10 as e10
import run_exp14_common as c14

SEEDS = range(5)


def pool_save(path, pz):
    torch.save({k: v for k, v in pz.items()}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp, sp = c14.puzzle_sources()
    G = {g: c14.prepare_half(g, split, src, 1) for g, src in (("A", fp), ("C", sp))}

    f1, f2 = RESULTS / "exp14_pz_means.pt", RESULTS / "exp14_pz_means_noB.pt"
    if f1.exists() and f2.exists() and not args.rebuild:
        pz = torch.load(f1, weights_only=False)
        pz_noB = torch.load(f2, weights_only=False)
    else:
        pz = c14.build_pool(model, split, fp, sp, include_B=True, seed=0, bs=args.bs)
        pz_noB = c14.build_pool(model, split, fp, sp, include_B=False, seed=0, bs=args.bs)
        pool_save(f1, pz)
        pool_save(f2, pz_noB)
    print(f"PZ pool: {len(pz['x'])} positions ({pz['n_per_group']} per group); "
          f"no-B pool {len(pz_noB['x'])} ({pz_noB['n_per_group']} per group) ({time.time() - t00:.0f}s)",
          flush=True)

    # clean and old baselines
    Dmu = c14.d_means_ffn(model, [11, 12, 13], args.bs)
    Dsqr = c14.d_means_sqr13(model, args.bs)
    clean, clean_off = {}, {}
    for gname, g in G.items():
        g0 = c14._brake_gap(model, g, brake, args.bs, None)
        g0off = c14._brake_gap(model, g, brake, args.bs, "off_all")
        clean[gname], clean_off[gname] = g0, g0off
        print(f"[{gname}] n={len(g0)} clean gap {g0.mean():+.4f}  brake effect "
              f"{(g0off - g0).mean():+.4f}", flush=True)

    rows = []

    def add(exp, gname, cond, baseline, seed, gz, gzoff):
        g0, g0off = clean[gname], clean_off[gname]
        dg = (gz - g0).numpy()
        db = ((gzoff - gz) - (g0off - g0)).numpy()
        fl = ((gz > 0) != (g0 > 0)).float().numpy()
        lo, hi = c14.boot_ci(dg)
        blo, bhi = c14.boot_ci(db)
        rows.append({"experiment": exp, "group": gname, "condition": cond, "baseline": baseline,
                     "seed": seed, "n": len(gz), "dgap": dg.mean(), "d_brake": db.mean(),
                     "direct": dg.mean() + db.mean(), "flips": fl.mean(),
                     "ci_lo": lo, "ci_hi": hi, "ci_lo_db": blo, "ci_hi_db": bhi})
        r = rows[-1]
        print(f"[{exp}] {gname} {cond:16s} {baseline:12s} s{seed}  dgap {r['dgap']:+.3f} "
              f"[{lo:+.3f},{hi:+.3f}]  d_brake {r['d_brake']:+.3f}  flips {r['flips']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp14_baselines.csv", index=False)

    def baselines_ffn(L):
        out = [("D_means_mean", 0, Dmu[L]), ("PZ_mean", 0, pz["means"][("ffn", L)])]
        for sd in SEEDS:
            out.append(("PZ_resample", sd, None))
        return out

    # ---- (i) FFN13 at t1 only
    for gname, g in G.items():
        N = len(g["x"])
        mask = torch.zeros(N, 64, dtype=torch.bool)
        mask[torch.arange(N), g["t1"]] = True
        for bname, sd, repl in baselines_ffn(13):
            if bname == "PZ_resample":
                v = pz["ffn_pool"][13][c14.resample_idx(len(pz["ffn_pool"][13]), N, sd)]
            else:
                v = repl
            gz = c14.ffn_run(model, g, 13, mask, v, brake, args.bs)
            gzo = c14.ffn_run(model, g, 13, mask, v, brake, args.bs, off=True)
            add("exp9_ffn13_t1", gname, "FFN13@t1", bname, sd, gz, gzo)

    # ---- (ii) FFN11 / FFN12 all squares, A only
    g = G["A"]
    N = len(g["x"])
    for L in (11, 12):
        for bname, sd, repl in baselines_ffn(L):
            if bname == "PZ_resample":
                v = pz["ffn_pool"][L][c14.resample_idx(len(pz["ffn_pool"][L]), N, sd)]
            else:
                v = repl
            gz = c14.ffn_run(model, g, L, None, v, brake, args.bs)
            gzo = c14.ffn_run(model, g, L, None, v, brake, args.bs, off=True)
            add("exp9_ffn_all", "A", f"FFN{L}@all", bname, sd, gz, gzo)

    # ---- (iii) Exp 10 neuron sets at t1
    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    lst = lambda s: [int(v) for v in oos[(oos.group == "A") & (oos.set == s)].neurons.iloc[0].split()]  # noqa: E731
    drv10, drv30, sup30 = lst("top10_brake"), lst("top30_brake"), lst("top30_support")
    rest = [n for n in range(1024) if n not in set(drv30) | set(sup30)]
    sets = {"top10_drivers": drv10, "top30_drivers": drv30, "top30_supporters": sup30}
    for sd in range(3):
        sets[f"random30_s{sd}"] = np.random.default_rng(sd).choice(rest, 30, replace=False).tolist()
    for gname, g in G.items():
        N = len(g["x"])
        for cname, ns in sets.items():
            for bname, sd, repl in [("D_means_mean", 0, Dsqr), ("PZ_mean", 0, pz["sqr13_mean"])] + \
                    [("PZ_resample", s, None) for s in SEEDS]:
                if bname == "PZ_resample":
                    rp = c14.resample_positions(pz["sqr13_pool"], N, sd)
                    v = rp[torch.arange(N), g["t1"]].float()  # (N,1024) at t1
                else:
                    v = repl
                gz = c14.sqr_run(model, g, ns, v, brake, args.bs, per_position=bname == "PZ_resample")
                gzo = c14.sqr_run(model, g, ns, v, brake, args.bs, off=True,
                                  per_position=bname == "PZ_resample")
                add("exp10_sets", gname, cname, bname, sd, gz, gzo)

    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
