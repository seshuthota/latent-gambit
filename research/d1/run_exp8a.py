"""Experiment 8a: which upstream components feed the brake's *effect* at t1?

M(x) = sum_n w_n a_n(x, t1), with w_n = mean over A eval of -d gap / d a_n(t1) in the clean model.
We attribute M to attention heads in encoders 10-14, FFN outputs 10-13, and encoder14's attention
output as a whole, with -grad * output. The top components (plus controls) are checked by zeroing
them for real and measuring dM and dgap.

Also validates M itself: per position, M should track the gap gain from switching the 30 brake
neurons off (better than the raw summed activation does).

Outputs:
  results/exp8a_upstream_attr.csv   attribution per component, A and C eval
  results/exp8a_ablation_check.csv  predicted vs real dM / dgap for top components + controls
  results/exp8a_layer_sums.csv      per-layer attribution sums
  results/exp8a_M_validation.csv    M vs real 30-neuron ablation
  results/exp8a_attr.pt             w, per-position attributions, clean M/gap
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, legal_mask, load_model, load_group
from run_exp2 import NeuronOff
import run_exp8_common as c8


def top1(logits, g):
    return logits.masked_fill(~legal_mask(g["legal"]), float("-inf")).argmax(1)


def summarize_M(model, g, run, w, brake):
    """Compare per-position M with the real gap gain from zeroing the 30 brake neurons."""
    M0, g0, a0 = run(g)
    with NeuronOff(model, brake):
        M1, g1, a1 = run(g)
    dgap = g1 - g0
    raw = a0[torch.arange(len(g["x"])), g["t1"]].sum(1)
    out = {"n": len(g["x"]), "M_mean": M0.mean().item(), "dgap_mean": dgap.mean().item(),
           "r_M_dgap": np.corrcoef(M0, dgap)[0, 1], "slope_M_dgap": np.polyfit(M0, dgap, 1)[0],
           "r_raw_dgap": np.corrcoef(raw, dgap)[0, 1], "slope_raw_dgap": np.polyfit(raw, dgap, 1)[0],
           "r_M_raw": np.corrcoef(M0, raw)[0, 1]}
    return out, (M0, g0, dgap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n_check", type=int, default=12)
    ap.add_argument("--seed", type=int, default=8)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    G = {"A": c8.prepare("A", split, fp), "C": c8.prepare("C", split, sp)}
    print(f"prepared A {len(G['A']['x'])}  C {len(G['C']['x'])} ({time.time() - t00:.0f}s)", flush=True)

    # ---- effect weights w on A eval (fixed for all attributions) ----
    t0 = time.time()
    w, gradA = c8.effect_weights(model, G["A"], brake, args.bs)
    wC, _ = c8.effect_weights(model, G["C"], brake, args.bs)
    print(f"[w] computed ({time.time() - t0:.0f}s). w: mean {w.mean():.6f}, min {w.min():.6f}, "
          f"max {w.max():.6f}, all>0 {bool((w > 0).all())}", flush=True)
    print(f"[w] corr(w_A, w_C) = {np.corrcoef(w, wC)[0, 1]:.3f}; "
          f"cos = {float((w @ wC) / (w.norm() * wC.norm())):.3f}", flush=True)

    run = c8.BrakeRun(model, brake, w)
    Mval, (M0A, gapA, dgapA) = summarize_M(model, G["A"], run, w, brake)
    print(f"[M] A: mean M {Mval['M_mean']:.3f}; r(M, dgap from brake off) {Mval['r_M_dgap']:.3f} "
          f"(slope {Mval['slope_M_dgap']:.3f}); raw activation r {Mval['r_raw_dgap']:.3f}", flush=True)

    # ---- attribution ----
    comps = c8.all_components()
    t0 = time.time()
    attrA = c8.attribute_M(model, G["A"], w, brake, comps, args.bs)
    print(f"[attr] A done ({time.time() - t0:.0f}s)", flush=True)
    t0 = time.time()
    attrC = c8.attribute_M(model, G["C"], w, brake, comps, args.bs)
    print(f"[attr] C done ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for grp, attr in (("A", attrA), ("C", attrC)):
        for s in comps:
            v = attr[s]
            rows.append(c8.row_for(s, group=grp, dM_pred=v.mean().item(), dM_pred_sd=v.std().item(),
                                   dM_pred_se=(v.std() / len(v) ** 0.5).item(), n=len(v)))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp8a_upstream_attr.csv", index=False)

    # per-layer sums, at the granularity that matters: heads plus ffn plus attn14
    ls = []
    for grp, attr in (("A", attrA), ("C", attrC)):
        for L in range(10, 15):
            heads = [attr[("head", L, H)].mean().item() for H in range(24)]
            ls.append({"group": grp, "layer": L, "kind": "heads", "dM_pred_sum": sum(heads),
                       "pos_sum": sum(v for v in heads if v > 0), "neg_sum": sum(v for v in heads if v < 0)})
            if L <= 13:
                v = attr[("ffn", L)].mean().item()
                ls.append({"group": grp, "layer": L, "kind": "ffn", "dM_pred_sum": v,
                           "pos_sum": max(v, 0), "neg_sum": min(v, 0)})
            if L == 14:
                v = attr[("attn", 14)].mean().item()
                ls.append({"group": grp, "layer": 14, "kind": "attn", "dM_pred_sum": v,
                           "pos_sum": max(v, 0), "neg_sum": min(v, 0)})
    pd.DataFrame(ls).to_csv(RESULTS / "exp8a_layer_sums.csv", index=False)

    # ---- real ablation check on A ----
    rank = sorted(comps, key=lambda s: -abs(attrA[s].mean().item()))
    checks = rank[:args.n_check]
    # always include L13H1 (called out in the handover) and three random controls
    l13h1 = ("head", 13, 1)
    if l13h1 not in checks:
        checks.append(l13h1)
    rng = np.random.default_rng(args.seed)
    pool = [s for s in comps if s not in checks]
    controls = [pool[i] for i in rng.choice(len(pool), 3, replace=False)]
    check_specs = checks + controls

    b0, g0, _ = run(G["A"])
    t0 = time.time()
    chk = []
    for s in check_specs:
        Mz, gz, _ = run(G["A"], zero=[s])
        dM = (Mz - b0).mean().item()
        dG = (gz - g0).mean().item()
        flip = (top1(run.last_logits, G["A"]) == G["A"]["T"]).float().mean().item()
        chk.append(c8.row_for(s, group="A", dM_pred=attrA[s].mean().item(), dM_real=dM,
                              dgap_real=dG, flip_frac=flip,
                              random_control=bool(s in controls)))
        print(f"[check] {c8.spec_name(s):8s} dM pred {attrA[s].mean():+.3f} real {dM:+.3f}  "
              f"dgap {dG:+.3f}  flip {flip:.3f}", flush=True)
    chk = pd.DataFrame(chk)
    chk.to_csv(RESULTS / "exp8a_ablation_check.csv", index=False)
    r = np.corrcoef(chk.dM_pred, chk.dM_real)[0, 1]
    rs = pd.Series(chk.dM_pred).corr(pd.Series(chk.dM_real), method="spearman")
    print(f"[check] attribution vs real dM: r={r:.3f}  spearman={rs:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame([Mval | {"group": "A"}]).to_csv(RESULTS / "exp8a_M_validation.csv", index=False)
    torch.save({"w": w, "wC": wC, "gradA": gradA, "specs": comps,
                "attrA": {s: attrA[s] for s in comps}, "attrC": {s: attrC[s] for s in comps},
                "M0A": M0A, "gapA": gapA, "dgapA": dgapA}, RESULTS / "exp8a_attr.pt")
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
