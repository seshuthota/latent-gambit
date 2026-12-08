"""Experiment 13: is a forgotten puzzle a missing-support problem or a stronger-brake problem?

Exp 12: at t1 the FFN13 brake drivers fire equally in A (forgotten) and C (solved) (0.32 vs 0.33), while
the T-supporters are ~40% weaker in A (0.18 vs 0.31). But the brake's effect is ~2x larger in A (1.20
vs 0.54). Here we swap t1 activations between the groups, with swap values from the *selection* halves
and effects measured on the *eval* halves (Exp 7 filter):

Part 1, FFN13 at t1. In A, set a neuron group to its C-selection mean at t1 (A->C); in C, set it to
  the A-selection mean (C->A). Groups (ranked on A selection, Exp 10 OOS): top-30 brake drivers, pure
  supporters (Exp 10 OOS top-30 supporters minus drivers), the rest, all 1024, random 30 (3 seeds).
  Report dgap, flips, and the brake route (change of the brake's effect). Plus a per-neuron attribution
  of the all-1024 swap (delta . grad, brake on/off) summed by group: which neurons carry the A/C
  difference at t1, and does it act directly or through the brake?

Part 2, the FFN14 brake at t1. Per group: brake activation and gradient at t1, attribution -g.a, real
  effect of zeroing the brake at t1 only and on all squares. Then swap the 30 brake activations at t1
  to the other group's selection mean: is the larger effect in A due to more brake, or a more
  sensitive readout?

Caveat built into the design: A/C are defined by the outcome (T loses / wins), so any T-supporting
signal is expected to be lower in A by selection. The swaps are causal *given* the position, not a
claim about why the positions differ.

Outputs results/exp13_ffn13_swap.csv, exp13_ffn13_attr.csv, exp13_brake.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_model
from run_exp2 import SQR, NeuronOff
import run_exp7 as e7
import run_exp10 as e10


def sel_eval(gname, split, src):
    sw = {gname: (split[gname][1], split[gname][0])}
    return e7.prepare(gname, sw, src), e7.prepare(gname, split, src)


@torch.no_grad()
def t1_mean(model, g, site, bs):
    mod = getattr(inner(model), site)
    dev = model._model.device
    acc, n = 0, 0
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        t1 = g["t1"][sl].to(dev)
        rec = {}
        h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("a", o.reshape(B, 64, -1)))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        acc = acc + rec["a"][torch.arange(B, device=dev), t1].double().sum(0).cpu()
        n += B
    return (acc / n).float()


@torch.no_grad()
def brake_run(model, g, brake, bs, mode=None, mu=None):
    """mode: None | 'off_t1' (zero brake at t1) | 'off_all' | 'swap' (brake at t1 := mu (30,))."""
    mod = getattr(inner(model), SQR)
    dev = model._model.device
    bidx = torch.tensor(brake, device=dev)
    gaps = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        t1 = g["t1"][sl].to(dev)

        def hook(m, i, o):
            o4 = o.reshape(B, 64, -1).clone()
            rr = torch.arange(B, device=dev).unsqueeze(1)
            if mode == "off_t1":
                o4[rr, t1.unsqueeze(1), bidx.unsqueeze(0)] = 0
            elif mode == "off_all":
                o4[..., bidx] = 0
            elif mode == "swap":
                o4[rr, t1.unsqueeze(1), bidx.unsqueeze(0)] = mu.to(dev, o4.dtype).unsqueeze(0).expand(B, -1)
            return o4.reshape(o.shape)
        h = mod.register_forward_hook(hook) if mode else None
        try:
            p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
        finally:
            if h:
                h.remove()
        gaps.append(e10.gap_of(p, g, sl).cpu())
    return torch.cat(gaps)


def brake_grad(model, g, brake, bs):
    """Per-position brake activation and d gap / d a at t1, (N,30) each."""
    mod = getattr(inner(model), SQR)
    dev = model._model.device
    bidx = torch.tensor(brake, device=dev)
    A, G = [], []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        rec = {}

        def hook(m, i, o):
            a = o.detach().requires_grad_(True)
            rec["a"] = a
            return a
        h = mod.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
                e10.gap_of(p, g, sl).sum().backward()
        finally:
            h.remove()
        a = rec["a"].reshape(B, 64, -1)[r, t1][:, bidx]
        gr = rec["a"].grad.reshape(B, 64, -1)[r, t1][:, bidx]
        A.append(a.detach().float().cpu())
        G.append(gr.float().cpu())
    return torch.cat(A), torch.cat(G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    S, E = {}, {}
    for gname, src in [("A", fp), ("C", sp)]:
        S[gname], E[gname] = sel_eval(gname, split, src)
        print(f"{gname}: selection n={len(S[gname]['x'])}  eval n={len(E[gname]['x'])}", flush=True)

    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    lst = lambda name: [int(v) for v in oos[(oos.group == "A") & (oos.set == name)].neurons.iloc[0].split()]  # noqa: E731
    drv = lst("top30_brake")
    sup = [n for n in lst("top30_support") if n not in drv]
    rest = [n for n in range(1024) if n not in set(drv) | set(sup)]
    rng = np.random.default_rng(0)
    groups = {"drivers30": drv, f"supporters_pure{len(sup)}": sup, "rest": rest, "all1024": list(range(1024))}
    for k in range(3):
        groups[f"random30_s{k}"] = rng.choice(rest, 30, replace=False).tolist()
    print(f"drivers {len(drv)}, pure supporters {len(sup)}: {sup}", flush=True)

    # ---------------- Part 1: FFN13 at t1
    mu13 = {g: t1_mean(model, S[g], e10.SQR13, args.bs) for g in S}   # (1024,) each
    other = {"A": "C", "C": "A"}
    rows, arows = [], []
    for gname, g in E.items():
        mu = mu13[other[gname]].unsqueeze(0).expand(64, -1).contiguous()  # same value on every square
        g0 = e10.replace_run(model, g, mu, [], brake, args.bs)
        g0off = e10.replace_run(model, g, mu, [], brake, args.bs, off=True)
        eff0 = (g0off - g0).mean().item()
        print(f"[{gname}] clean gap {g0.mean():+.3f}  brake effect {eff0:+.3f}", flush=True)
        for name, ns in groups.items():
            gz = e10.replace_run(model, g, mu, ns, brake, args.bs)
            gzoff = e10.replace_run(model, g, mu, ns, brake, args.bs, off=True)
            d_eff = (gzoff - gz).mean().item() - eff0
            rows.append({"group": gname, "swap_to": other[gname], "set": name, "n_neurons": len(ns),
                         "dgap": (gz - g0).mean().item(), "brake_route": -d_eff,
                         "direct": (gz - g0).mean().item() + d_eff,
                         "flip_frac": ((gz > 0) != (g0 > 0)).float().mean().item()})
            r = rows[-1]
            print(f"[{gname}->{other[gname]}] {name:20s} dgap {r['dgap']:+.3f}  brake route {r['brake_route']:+.3f}"
                  f"  direct {r['direct']:+.3f}  flips {r['flip_frac']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp13_ffn13_swap.csv", index=False)
        tot, dirc = e10.attribute(model, g, mu, brake, args.bs)
        for name, ns in groups.items():
            if name.startswith("random"):
                continue
            arows.append({"group": gname, "set": name, "pred_total": tot[:, ns].sum(1).mean().item(),
                          "pred_direct": dirc[:, ns].sum(1).mean().item(),
                          "pred_brake": (tot - dirc)[:, ns].sum(1).mean().item()})
        pd.DataFrame(arows).to_csv(RESULTS / "exp13_ffn13_attr.csv", index=False)
        top = (tot - dirc).mean(0)
        print(f"[{gname}] attribution of the all-1024 swap: total {tot.sum(1).mean():+.3f}  "
              f"brake route {(tot - dirc).sum(1).mean():+.3f}; top brake-route neurons "
              f"{torch.argsort(-top.abs())[:10].tolist()} ({time.time() - t00:.0f}s)", flush=True)
    print(pd.DataFrame(arows).round(3).to_string(index=False), flush=True)

    # ---------------- Part 2: the FFN14 brake at t1
    muB = {g: t1_mean(model, S[g], SQR, args.bs)[brake] for g in S}
    brows = []
    for gname, g in E.items():
        a, gr = brake_grad(model, g, brake, args.bs)
        g0 = brake_run(model, g, brake, args.bs)
        r = {"group": gname, "n": len(g0), "gap": g0.mean().item(),
             "brake_act_t1": a.sum(1).mean().item(), "grad_mean": gr.mean().item(),
             "attr_t1": -(a * gr).sum(1).mean().item(),
             "eff_off_t1": (brake_run(model, g, brake, args.bs, "off_t1") - g0).mean().item(),
             "eff_off_all": (brake_run(model, g, brake, args.bs, "off_all") - g0).mean().item()}
        gs = brake_run(model, g, brake, args.bs, "swap", muB[other[gname]])
        r["swap_to_other_dgap"] = (gs - g0).mean().item()
        r["swap_to_other_flips"] = ((gs > 0) != (g0 > 0)).float().mean().item()
        gsel = brake_run(model, g, brake, args.bs, "swap", muB[gname])
        r["swap_to_own_mean_dgap"] = (gsel - g0).mean().item()
        # activation-vs-sensitivity: -g.a with own a and the other group's mean gradient, and vice versa
        r["_a"], r["_g"] = a.mean(0), gr.mean(0)
        brows.append(r)
        print(f"[{gname}] brake at t1: act {r['brake_act_t1']:.1f}  attr {r['attr_t1']:+.3f}  "
              f"off_t1 {r['eff_off_t1']:+.3f}  off_all {r['eff_off_all']:+.3f}  "
              f"swap->{other[gname]} mean {r['swap_to_other_dgap']:+.3f} (flips {r['swap_to_other_flips']:.3f})"
              f"  swap->own mean {r['swap_to_own_mean_dgap']:+.3f}", flush=True)
    aA, gA, aC, gC = brows[0]["_a"], brows[0]["_g"], brows[1]["_a"], brows[1]["_g"]
    print(f"\n-g.a with mean a and mean g per neuron:  A(a,g) {-(aA * gA).sum():+.3f}  C(a,g) {-(aC * gC).sum():+.3f}"
          f"  A-act/C-grad {-(aA * gC).sum():+.3f}  C-act/A-grad {-(aC * gA).sum():+.3f}")
    per = pd.DataFrame({"neuron": brake, "act_A": aA.numpy(), "act_C": aC.numpy(),
                        "grad_A": gA.numpy(), "grad_C": gC.numpy()})
    per.to_csv(RESULTS / "exp13_brake_neurons.csv", index=False)
    out = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in brows])
    out.to_csv(RESULTS / "exp13_brake.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
