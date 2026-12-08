"""Experiment 10: which FFN13 neurons at t1 support T directly, and which drive the brake?

Exp 9 found that FFN13's output at t1 (first-PV target square) both supports T directly (~+1.0 to
+1.25 of gap) and drives the brake (~0.45 of its 1.20 effect). Are these the same neurons (a brake
that is a learned counterweight to T's own support) or different ones (two signals at one square)?

Per FFN13 neuron j at t1, mean-replacement attribution with delta_j = mu_j(t1) - a_j(t1), mu = per-
square mean over D_means:
  total_j  = delta_j . d gap / d a_j                 (brake on)
  direct_j = delta_j . d gap_off / d a_j             (FFN14 brake neurons off on all squares)
  brake_j  = total_j - direct_j                      (route through the brake; >0 = j drives brake)
  support_j = -direct_j                              (>0 = j supports T directly)
Then validate the top neurons by real mean-replacement at t1 (gap with brake on and off).

Outputs results/exp10_ffn13_neurons.csv (per neuron, A and C) and results/exp10_validation.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_group, load_model
from run_exp2 import NeuronOff
import run_exp7 as e7

SQR13 = "encoder13/ffn/dense1/sqrrelu/sqr"


@torch.no_grad()
def square_means(model, x, bs):
    mod = getattr(inner(model), SQR13)
    dev = model._model.device
    acc = torch.zeros(64, 1024, dtype=torch.float64)

    def keep(mm, i, o):
        acc.add_(o.reshape(-1, 64, o.shape[-1]).double().sum(0).cpu())
    h = mod.register_forward_hook(keep)
    try:
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(dev, torch.float32))
    finally:
        h.remove()
    return (acc / len(x)).float()


def gap_of(p, g, sl):
    r = torch.arange(len(p), device=p.device)
    return p[r, g["T"][sl].to(p.device)] - p[r, g["Q"][sl].to(p.device)]


def attribute(model, g, mu, brake, bs):
    """Per-position, per-neuron (N,1024) total and direct attributions at t1."""
    mod = getattr(inner(model), SQR13)
    dev = model._model.device
    tot, dirc = [], []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        out = []
        for off in (False, True):
            rec = {}

            def hook(mm, i, o):
                a = o.detach().requires_grad_(True)
                rec["a"] = a
                return a
            h = mod.register_forward_hook(hook)
            try:
                with torch.enable_grad():
                    if off:
                        with NeuronOff(model, brake):
                            p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
                    else:
                        p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
                    gap_of(p, g, sl).sum().backward()
            finally:
                h.remove()
            a = rec["a"].reshape(B, 64, -1)
            gr = rec["a"].grad.reshape(B, 64, -1)
            delta = mu.to(dev)[t1] - a[r, t1].detach()
            out.append((delta * gr[r, t1]).cpu())
        tot.append(out[0])
        dirc.append(out[1])
    return torch.cat(tot), torch.cat(dirc)


@torch.no_grad()
def replace_run(model, g, mu, neurons, brake, bs, off=False):
    """Gap with the given FFN13 neurons mean-replaced at t1 (optionally brake off)."""
    mod = getattr(inner(model), SQR13)
    dev = model._model.device
    idx = torch.as_tensor(list(neurons), dtype=torch.long, device=dev)
    gaps = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        t1 = g["t1"][sl].to(dev)

        def hook(mm, i, o):
            if len(idx) == 0:
                return o
            o4 = o.reshape(B, 64, -1).clone()
            rr = torch.arange(B, device=dev).unsqueeze(1)
            o4[rr, t1.unsqueeze(1), idx.unsqueeze(0)] = mu.to(dev)[t1][:, idx].to(o4.dtype)
            return o4.reshape(o.shape)
        h = mod.register_forward_hook(hook)
        try:
            if off:
                with NeuronOff(model, brake):
                    p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
            else:
                p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
        finally:
            h.remove()
        gaps.append(gap_of(p, g, sl).cpu())
    return torch.cat(gaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    G = {"A": e7.prepare("A", split, fp), "C": e7.prepare("C", split, sp)}
    mu = square_means(model, load_group("D_means")["x"], 128)
    print(f"FFN13 per-square means from D_means ({time.time() - t00:.0f}s)", flush=True)

    per = {"neuron": np.arange(1024)}
    att = {}
    for gname, g in G.items():
        tot, dirc = attribute(model, g, mu, brake, args.bs)
        att[gname] = (tot, dirc)
        per[f"{gname}_total"] = tot.mean(0).numpy()
        per[f"{gname}_direct"] = dirc.mean(0).numpy()
        per[f"{gname}_brake"] = (tot - dirc).mean(0).numpy()
        per[f"{gname}_support"] = -dirc.mean(0).numpy()
        print(f"[{gname}] summed over neurons: total {tot.sum(1).mean():+.3f}  direct {dirc.sum(1).mean():+.3f}"
              f"  brake route {(tot - dirc).sum(1).mean():+.3f}  ({time.time() - t00:.0f}s)", flush=True)
    df = pd.DataFrame(per)
    df.to_csv(RESULTS / "exp10_ffn13_neurons.csv", index=False)

    # how the two roles relate across neurons (A)
    s, b = df.A_support.values, df.A_brake.values
    print(f"[A] corr(support, brake) across neurons: pearson {np.corrcoef(s, b)[0, 1]:+.3f}  "
          f"spearman {pd.Series(s).corr(pd.Series(b), method='spearman'):+.3f}", flush=True)
    for k in (10, 20, 50):
        ts, tb = set(np.argsort(-s)[:k]), set(np.argsort(-b)[:k])
        print(f"[A] top-{k} supporters vs top-{k} brake drivers: overlap {len(ts & tb)}", flush=True)

    # validation by real mean-replacement at t1
    rng = np.random.default_rng(args.seed)
    top_b = list(np.argsort(-b)[:10])
    top_s = list(np.argsort(-s)[:10])
    rand = list(rng.choice(1024, 5, replace=False))
    singles = list(dict.fromkeys(top_b + top_s + rand))
    sets = {"top10_brake": top_b, "top10_support": top_s,
            "top30_brake": list(np.argsort(-b)[:30]), "top30_support": list(np.argsort(-s)[:30]),
            "all_1024": list(range(1024))}
    rows = []
    for gname, g in G.items():
        g0 = replace_run(model, g, mu, [], brake, args.bs)
        g0off = replace_run(model, g, mu, [], brake, args.bs, off=True)
        eff0 = (g0off - g0).mean().item()
        tot, dirc = att[gname]
        items = [(f"n{j}", [int(j)]) for j in singles] + list(sets.items())
        for name, ns in items:
            gz = replace_run(model, g, mu, ns, brake, args.bs)
            gzoff = replace_run(model, g, mu, ns, brake, args.bs, off=True)
            dgap = (gz - g0).mean().item()
            d_eff = (gzoff - gz).mean().item() - eff0
            # brake route on the gap = -d_eff ; direct = dgap - brake route
            rows.append({"group": gname, "item": name, "n_neurons": len(ns),
                         "is_random": name in {f"n{j}" for j in rand} and len(ns) == 1,
                         "pred_total": tot[:, ns].sum(1).mean().item(),
                         "pred_direct": dirc[:, ns].sum(1).mean().item(),
                         "pred_brake": (tot - dirc)[:, ns].sum(1).mean().item(),
                         "real_total": dgap, "real_brake": -d_eff, "real_direct": dgap + d_eff,
                         "flip_frac": ((gz > 0) != (g0 > 0)).float().mean().item()})
            r = rows[-1]
            print(f"[{gname}] {name:14s} total {r['pred_total']:+.3f}/{dgap:+.3f}  "
                  f"brake {r['pred_brake']:+.3f}/{-d_eff:+.3f}  direct {r['pred_direct']:+.3f}/{dgap + d_eff:+.3f}",
                  flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp10_validation.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
