"""Experiment 15b: causal swaps of upstream components with the other group's selection mean.

For A->C and C->A, replace x13 / attn14 / individual encoder14 heads / the whole FFN14 input at t1
(and x13 on the other squares) and measure the true brake effect (brake off all squares - gap) plus
dgap.  closed = fraction of the A-C brake-effect difference closed by the swap.

Output results/exp15b_swaps.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner, load_model
import run_exp14_common as c14

SITES = {
    "x13": "encoder13/ln2",
    "x12": "encoder12/ln2",
    "attn14": "attention_output.14",
    "attn13": "attention_output.13",
    "ffn13": "mlp_output.13",
    "skip14": "encoder14/mha/out/skip",
}
HD = 32
HEADS = 24


@torch.no_grad()
def site_means(model, g, module, bs=64):
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec = {}

        def keep(m, i, o, B=B):
            rec["o"] = o.reshape(B, 64, -1) if o.ndim == 2 else o
        h = module.register_forward_hook(keep)
        try:
            model._model(g["x"][sl].to(model._model.device, torch.float32))
        finally:
            h.remove()
        out.append(rec["o"].double().sum(0).cpu())
    return (torch.stack(out).sum(0) / len(g["x"])).float()


@torch.no_grad()
def site_means_t1(model, g, module, bs=64):
    """Other group's conditional mean at t1 (conditional on the puzzle's t1 square)."""
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec = {}

        def keep(m, i, o, B=B):
            rec["o"] = o.reshape(B, 64, -1) if o.ndim == 2 else o
        h = module.register_forward_hook(keep)
        try:
            model._model(g["x"][sl].to(model._model.device, torch.float32))
        finally:
            h.remove()
        r = torch.arange(B, device=model._model.device)
        out.append(rec["o"][r, g["t1"][sl].to(model._model.device)].double().cpu())
    return torch.cat(out).mean(0).float()


@torch.no_grad()
def head_z_means_t1(model, g, bs=64):
    mod = getattr(inner(model), "encoder14/mha/QKV/matmul")
    dev = model._model.device
    acc = torch.zeros(HEADS, HD, dtype=torch.float64)
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec = {}
        h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("z", o.reshape(B, HEADS, 64, HD)))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        acc += rec["z"][torch.arange(B, device=dev), :, g["t1"][sl].to(dev)].double().sum(0).cpu()
    return (acc / len(g["x"])).float()


@torch.no_grad()
def run_site(model, g, module, repl, brake, bs=64, tokens=None, except_t1=False, per_position=False):
    dev = model._model.device
    gaps = []

    def one(off):
        out = []
        for s in range(0, len(g["x"]), bs):
            sl = slice(s, s + bs)
            B = len(g["x"][sl])

            def hook(mm, i, o):
                o3 = o.reshape(B, 64, -1).clone()
                r = repl[sl].to(dev, o.dtype) if per_position else repl.to(dev, o.dtype)
                rr = torch.arange(B, device=dev)
                if except_t1:
                    o3[:] = r.expand(B, 64, -1) if r.dim() == 2 else r
                    o3[rr, g["t1"][sl].to(dev)] = o.reshape(B, 64, -1)[rr, g["t1"][sl].to(dev)]
                elif tokens is None:
                    if r.dim() == 1:
                        r = r.expand(64, -1)
                    elif r.dim() == 2:
                        r = r.reshape(1, 64, -1).expand(B, 64, -1)
                    return r.reshape(o.shape).contiguous()
                else:
                    tok = tokens[sl].to(dev)
                    if r.dim() == 3:
                        vals = r[rr, tok]
                    elif per_position:
                        vals = r
                    elif r.dim() == 1:
                        vals = r.unsqueeze(0).expand(B, -1)
                    else:
                        vals = r[tok]
                    o3[rr, tok] = vals
                return o3.reshape(o.shape)

            h = module.register_forward_hook(hook)
            try:
                if off:
                    with c14.NeuronOff(model, brake):
                        p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
                else:
                    p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
            finally:
                h.remove()
            out.append(c14.gap_of(p, g, sl).cpu())
        return torch.cat(out)

    return one(False), one(True)


@torch.no_grad()
def run_head(model, g, h, mu_z, brake, bs=64):
    mod = getattr(inner(model), "encoder14/mha/QKV/matmul")
    dev = model._model.device
    gaps = []

    def one(off):
        out = []
        for s in range(0, len(g["x"]), bs):
            sl = slice(s, s + bs)
            B = len(g["x"][sl])
            r = torch.arange(B, device=dev)
            t1 = g["t1"][sl].to(dev)

            def hook(mm, i, o):
                o = o.clone()
                o[r, h, t1] = mu_z.to(dev)
                return o

            hh = mod.register_forward_hook(hook)
            try:
                if off:
                    with c14.NeuronOff(model, brake):
                        p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
                else:
                    p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
            finally:
                hh.remove()
            out.append(c14.gap_of(p, g, sl).cpu())
        return torch.cat(out)

    return one(False), one(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp, sp = c14.puzzle_sources()
    srcs = {"A": fp, "C": sp}
    E = {g: c14.prepare_half(g, split, srcs[g], 1) for g in ("A", "C")}
    S = {g: c14.prepare_half(g, split, srcs[g], 0) for g in ("A", "C")}
    other = {"A": "C", "C": "A"}
    tfrom = {}
    for g in E:
        # tfrom for the control square: recompute exactly as exp9.add_tfrom
        import run_exp9 as e9
        tfrom[g] = e9.add_tfrom(E[g], g, split, srcs[g])["tfrom"]

    clean, clean_off = {}, {}
    for g, gg in E.items():
        clean[g] = c14._brake_gap(model, gg, brake, args.bs, None)
        clean_off[g] = c14._brake_gap(model, gg, brake, args.bs, "off_all")
    eff0 = {g: (clean_off[g] - clean[g]).mean().item() for g in E}
    diff0 = eff0["A"] - eff0["C"]
    print(f"clean brake effect A {eff0['A']:+.4f} C {eff0['C']:+.4f} (A-C {diff0:+.4f})", flush=True)

    rows = []

    def add(gname, cond, site, where, gz, gzo, extra=None):
        gg = E[gname]
        dg = (gz - clean[gname]).numpy()
        eff = (gzo - gz).mean().item()
        deff = eff - eff0[gname]
        if gname == "A":
            closed = -deff / diff0
        else:
            closed = deff / diff0
        fl = ((gz > 0) != (clean[gname] > 0)).float().mean().item()
        lo, hi = c14.boot_ci(dg)
        row = {"group": gname, "swap_to": other[gname], "condition": cond, "site": site,
               "where": where, "n": len(gz), "dgap": dg.mean(), "ci_lo": lo, "ci_hi": hi,
               "brake_effect": eff, "d_brake": deff, "closed": closed, "flips": fl}
        if extra:
            row.update(extra)
        rows.append(row)
        print(f"[{gname}->{other[gname]}] {cond:22s} dgap {dg.mean():+.3f}  d_brake {deff:+.3f}  "
              f"closed {closed:+.2f}  flips {fl:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp15b_swaps.csv", index=False)

    # precompute selection means
    mu = {}
    for g in ("A", "C"):
        mu[g] = {k: site_means(model, S[g], c14.resolve(inner(model), name)) for k, name in SITES.items()}
        mu[g].update({k + "_t1": site_means_t1(model, S[g], c14.resolve(inner(model), name))
                      for k, name in SITES.items()})
        mu[g]["headz"] = head_z_means_t1(model, S[g], args.bs)

    for gname, g in E.items():
        og = other[gname]
        row3 = None
        for num, (key, where) in enumerate([("x13", "t1"), ("x13", "all_but_t1"), ("x13", "all")], 1):
            mod = c14.resolve(inner(model), SITES[key])
            if where == "t1":
                gz, gzo = run_site(model, g, mod, mu[og][key + "_t1"], brake, args.bs, tokens=g["t1"])
            elif where == "all_but_t1":
                gz, gzo = run_site(model, g, mod, mu[og][key], brake, args.bs, except_t1=True)
            else:
                gz, gzo = run_site(model, g, mod, mu[og][key], brake, args.bs)
            extra = {}
            if num == 1:
                row1 = (gz, gzo)
            elif num == 2:
                row2 = (gz, gzo)
            else:
                row3 = (gz, gzo)
                extra = {"interaction_dgap": (gz - clean[gname]).mean().item()
                         - (row1[0] - clean[gname]).mean().item()
                         - (row2[0] - clean[gname]).mean().item(),
                         "interaction_dbrake": (gzo - gz).mean().item()
                         - (row1[1] - row1[0]).mean().item() - (row2[1] - row2[0]).mean().item()
                         + eff0[gname]}
            add(gname, f"x13_{where}", key, where, gz, gzo, extra)

        for num, (key, where) in enumerate([("attn14", "t1"), ("skip14", "t1"), ("attn13", "t1"),
                                            ("ffn13", "t1"), ("x12", "t1")], 1):
            mod = c14.resolve(inner(model), SITES[key])
            gz, gzo = run_site(model, g, mod, mu[og][key + "_t1"], brake, args.bs, tokens=g["t1"])
            add(gname, f"{key}_t1", key, where, gz, gzo)

        for h in range(HEADS):
            gz, gzo = run_head(model, g, h, mu[og]["headz"][h], brake, args.bs)
            add(gname, f"L14H{h}", "head", "t1", gz, gzo)

        # control: x13 at a random square that is neither t1 nor Tfrom
        mod = c14.resolve(inner(model), SITES["x13"])
        for sd in range(3):
            rng = np.random.default_rng(sd)
            sq = torch.tensor([int(rng.choice([s for s in range(64)
                                               if s != int(g["t1"][i]) and s != int(tfrom[gname][i])]))
                               for i in range(len(g["x"]))])
            repl = mu[og]["x13"][sq]
            gz, gzo = run_site(model, g, mod, repl, brake, args.bs, tokens=sq, per_position=True)
            add(gname, f"control_x13_s{sd}", "x13", "random_square", gz, gzo)

    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
