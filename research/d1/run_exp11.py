"""Experiment 11: what makes the FFN13 brake-driver neurons fire at t1?

Exp 10 found ~10 FFN13 neurons at t1 (first-PV target square) that drive the brake (ranked on A's
selection half): 259 319 696 888 953 1017 760 881 604 780. Here we trace their input.

Readout R(x) = sum_j w_j a_j(x, t1) over those 10 neurons, with fixed w_j = mean over A eval of
(d gap_off/d a_j - d gap/d a_j) at t1, i.e. how much a unit of a_j drives the brake route. R > 0 means
more brake drive.

Upstream components: every attention head in encoders 0-13 (per-head z) and FFN outputs 0-12.
Attribution of R by mean replacement (per-square means over D_means), split by token:
  attr_c = sum_tokens (mu_c - o_c) . dR/do_c ; at_t1 = the t1 token's share.
Top components (+ random controls) are validated by real mean replacement: dR, change in the brake's
effect on the gap, and dgap, on A eval and C eval. For the top heads we report where t1 attends.

Outputs results/exp11_attr.csv, results/exp11_validation.csv, results/exp11_attention.csv.
"""
import argparse
import time

import chess
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_group, load_model
from run_exp2 import NeuronOff
import run_exp7 as e7
import run_exp10 as e10

DRIVERS = [259, 319, 696, 888, 953, 1017, 760, 881, 604, 780]
HEAD_LAYERS = list(range(14))
FFN_LAYERS = list(range(13))


def specs():
    return [("head", L, H) for L in HEAD_LAYERS for H in range(24)] + [("ffn", L) for L in FFN_LAYERS]


def name(s):
    return f"L{s[1]}H{s[2]}" if s[0] == "head" else f"FFN{s[1]}"


def add_squares(g, src):
    """Tokens for T's from-square, t3 (already), own king and opponent king (side to move = solver)."""
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    tf, ok, ek = [], [], []
    for pid in g["ids"]:
        b = e7.LeelaBoard.from_pgn(hist[pid])
        mv = src.Moves[pid].split(" ")
        b.push_uci(mv[0])
        cb = chess.Board(b.fen())
        tf.append(b.sq2idx(mv[1][0:2]))
        ok.append(b.sq2idx(chess.square_name(cb.king(cb.turn))))
        ek.append(b.sq2idx(chess.square_name(cb.king(not cb.turn))))
    g["tfrom"], g["ownk"], g["oppk"] = torch.tensor(tf), torch.tensor(ok), torch.tensor(ek)
    return g


def module_for(m, s):
    return getattr(m, f"encoder{s[1]}/mha/QKV/matmul") if s[0] == "head" else m.mlp_output[s[1]]


@torch.no_grad()
def component_means(model, x, bs):
    m, dev = inner(model), model._model.device
    sums, hs = {}, []
    for L in HEAD_LAYERS:
        def keep(mm, i, o, L=L):
            v = o.double().sum(0).cpu()  # (24,64,32)
            sums[("z", L)] = sums.get(("z", L), 0) + v
        hs.append(getattr(m, f"encoder{L}/mha/QKV/matmul").register_forward_hook(keep))
    for L in FFN_LAYERS:
        def keep(mm, i, o, L=L):
            sums[("ffn", L)] = sums.get(("ffn", L), 0) + o.double().sum(0).cpu()
        hs.append(m.mlp_output[L].register_forward_hook(keep))
    try:
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(dev, torch.float32))
    finally:
        for h in hs:
            h.remove()
    return {k: (v / len(x)).float() for k, v in sums.items()}


def driver_weights(model, g, mu13, brake, bs):
    """w_j = mean over g of (d gap_off/d a_j - d gap/d a_j) at t1, for the driver neurons."""
    mod = getattr(inner(model), e10.SQR13)
    dev = model._model.device
    idx = torch.tensor(DRIVERS, device=dev)
    acc = torch.zeros(len(DRIVERS))
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        grads = []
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
                    e10.gap_of(p, g, sl).sum().backward()
            finally:
                h.remove()
            grads.append(rec["a"].grad.reshape(B, 64, -1)[r, t1][:, idx])
        acc += (grads[1] - grads[0]).sum(0).cpu()
    return acc / len(g["x"])


def attribute_R(model, g, w, means, bs):
    """Per-position attribution of R to each component, total and at the t1 token."""
    m, dev = inner(model), model._model.device
    idx = torch.tensor(DRIVERS, device=dev)
    wd = w.to(dev)
    S = specs()
    tot = {s: [] for s in S}
    at1 = {s: [] for s in S}
    for s0 in range(0, len(g["x"]), bs):
        sl = slice(s0, s0 + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        store, hs = {}, []
        for L in HEAD_LAYERS:
            def keep(mm, i, o, L=L):
                o.retain_grad()
                store[("z", L)] = o
            hs.append(getattr(m, f"encoder{L}/mha/QKV/matmul").register_forward_hook(keep))
        for L in FFN_LAYERS:
            def keep(mm, i, o, L=L):
                o.retain_grad()
                store[("ffn", L)] = o
            hs.append(m.mlp_output[L].register_forward_hook(keep))
        rec = {}

        def sqr(mm, i, o):
            rec["a"] = o
        hs.append(getattr(m, e10.SQR13).register_forward_hook(sqr))
        try:
            with torch.enable_grad():
                x = g["x"][sl].to(dev, torch.float32).requires_grad_(True)
                model._model(x)
                a = rec["a"].reshape(B, 64, -1)[r, t1][:, idx]
                (a * wd).sum().backward()
        finally:
            for h in hs:
                h.remove()
        for L in HEAD_LAYERS:
            z, gz = store[("z", L)], store[("z", L)].grad
            c = ((means[("z", L)].to(dev) - z) * gz).sum(-1)  # (B,24,64)
            for H in range(24):
                tot[("head", L, H)].append(c[:, H].sum(-1).detach().cpu())
                at1[("head", L, H)].append(c[r, H, t1].detach().cpu())
        for L in FFN_LAYERS:
            o, go = store[("ffn", L)], store[("ffn", L)].grad
            c = ((means[("ffn", L)].to(dev) - o) * go).sum(-1)  # (B,64)
            tot[("ffn", L)].append(c.sum(-1).detach().cpu())
            at1[("ffn", L)].append(c[r, t1].detach().cpu())
    return {s: torch.cat(v) for s, v in tot.items()}, {s: torch.cat(v) for s, v in at1.items()}


@torch.no_grad()
def run_with(model, g, w, means, brake, comps, bs, off=False, only_t1=False, attn_heads=()):
    """Mean-replace components; returns (R, gap, attention rows at t1 for attn_heads)."""
    m, dev = inner(model), model._model.device
    idx = torch.tensor(DRIVERS, device=dev)
    wd = w.to(dev)
    Rs, gaps, att = [], [], {h: [] for h in attn_heads}
    for s0 in range(0, len(g["x"]), bs):
        sl = slice(s0, s0 + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        hs, rec = [], {}
        for c in comps:
            mu = means[("z", c[1])][c[2]] if c[0] == "head" else means[("ffn", c[1])]

            def h(mm, i, o, c=c, mu=mu):
                o = o.clone()
                mu_ = mu.to(o.device, o.dtype)
                if c[0] == "head":
                    if only_t1:
                        o[r, c[2], t1] = mu_[t1]
                    else:
                        o[:, c[2]] = mu_
                else:
                    if only_t1:
                        o[r, t1] = mu_[t1]
                    else:
                        o = mu_.expand_as(o).contiguous()
                return o
            hs.append(module_for(m, c).register_forward_hook(h))
        for (L, H) in attn_heads:
            def ka(mm, i, o, L=L, H=H):
                att[(L, H)].append(o[r, H, t1].float().cpu())
            hs.append(getattr(m, f"encoder{L}/mha/QK/softmax").register_forward_hook(ka))

        def sqr(mm, i, o):
            rec["a"] = o
        hs.append(getattr(m, e10.SQR13).register_forward_hook(sqr))
        try:
            if off:
                with NeuronOff(model, brake):
                    p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
            else:
                p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
        finally:
            for h in hs:
                h.remove()
        a = rec["a"].reshape(B, 64, -1)[r, t1][:, idx]
        Rs.append((a * wd).sum(1).cpu())
        gaps.append(e10.gap_of(p, g, sl).cpu())
    return torch.cat(Rs), torch.cat(gaps), {k: torch.cat(v) for k, v in att.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    G = {"A": add_squares(e7.prepare("A", split, fp), fp), "C": add_squares(e7.prepare("C", split, sp), sp)}
    Dx = load_group("D_means")["x"]
    mu13 = e10.square_means(model, Dx, 128)
    means = component_means(model, Dx, 128)
    w = driver_weights(model, G["A"], mu13, brake, args.bs)
    print("driver weights:", dict(zip(DRIVERS, w.numpy().round(4))), f"({time.time() - t00:.0f}s)", flush=True)

    # attribution on A and C
    rows, att_A = [], None
    for gname, g in G.items():
        tot, at1 = attribute_R(model, g, w, means, args.bs)
        if gname == "A":
            att_A = tot
        for s in specs():
            rows.append({"group": gname, "component": name(s), "kind": s[0], "layer": s[1],
                         "head": s[2] if s[0] == "head" else -1,
                         "dR_pred": tot[s].mean().item(), "dR_pred_t1": at1[s].mean().item()})
        print(f"[{gname}] attribution done ({time.time() - t00:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp11_attr.csv", index=False)
    A = df[df.group == "A"].copy()
    A["abs"] = A.dR_pred.abs()
    print(A.sort_values("abs", ascending=False).head(20)[["component", "dR_pred", "dR_pred_t1"]]
          .round(4).to_string(index=False), flush=True)
    print("per-layer sums (A):\n" + A.groupby(["layer", "kind"]).dR_pred.sum().round(4).to_string(), flush=True)

    # validation by real mean replacement
    S = specs()
    lookup = {name(s): s for s in S}
    top = [lookup[c] for c in A.sort_values("abs", ascending=False).component.head(12)]
    rng = np.random.default_rng(args.seed)
    pool = [s for s in S if s not in top]
    ctrl = [pool[i] for i in rng.choice(len(pool), 4, replace=False)]
    top_heads = [(s[1], s[2]) for s in top if s[0] == "head"][:6]
    vrows, arows = [], []
    for gname, g in G.items():
        R0, g0, att = run_with(model, g, w, means, brake, [], args.bs, attn_heads=top_heads)
        _, g0off, _ = run_with(model, g, w, means, brake, [], args.bs, off=True)
        eff0 = (g0off - g0).mean().item()
        print(f"[{gname}] clean R {R0.mean():+.4f}  brake effect {eff0:+.3f}", flush=True)
        # where do the top heads look from t1?
        N = len(g["x"])
        r = torch.arange(N)
        for (L, H), P in att.items():
            d = {"group": gname, "head": f"L{L}H{H}"}
            for k in ["t1", "tfrom", "t3", "ownk", "oppk"]:
                d[f"to_{k}"] = P[r, g[k]].mean().item()
            top_k = P.argmax(1)
            d["argmax_is"] = pd.Series([next((k for k in ["t1", "tfrom", "t3", "oppk", "ownk"]
                                              if top_k[n] == g[k][n]), "other") for n in range(N)]
                                       ).value_counts(normalize=True).round(3).to_dict()
            arows.append(d)
        items = [(name(s), [s], False) for s in top + ctrl] + [(name(s) + "@t1", [s], True) for s in top[:6]]
        items.append(("top12_together", top, False))
        for label, comps, only in items:
            Rz, gz, _ = run_with(model, g, w, means, brake, comps, args.bs, only_t1=only)
            _, gzoff, _ = run_with(model, g, w, means, brake, comps, args.bs, off=True, only_t1=only)
            d_eff = (gzoff - gz).mean().item() - eff0
            pred = sum(df[(df.group == gname) & (df.component == name(c))]
                       ["dR_pred_t1" if only else "dR_pred"].item() for c in comps)
            vrows.append({"group": gname, "item": label, "only_t1": only,
                          "random_control": comps[0] in ctrl and len(comps) == 1,
                          "dR_pred": pred, "dR_real": (Rz - R0).mean().item(),
                          "d_brake_eff": d_eff, "dgap": (gz - g0).mean().item(),
                          "flip_frac": ((gz > 0) != (g0 > 0)).float().mean().item()})
            v = vrows[-1]
            print(f"[{gname}] {label:16s} dR {v['dR_pred']:+.4f}/{v['dR_real']:+.4f}  d brake {d_eff:+.3f}  "
                  f"dgap {v['dgap']:+.3f}  flip {v['flip_frac']:.3f}", flush=True)
        pd.DataFrame(vrows).to_csv(RESULTS / "exp11_validation.csv", index=False)
        pd.DataFrame(arows).to_csv(RESULTS / "exp11_attention.csv", index=False)
    v = pd.DataFrame(vrows)
    vA = v[(v.group == "A") & ~v.only_t1 & (v.item != "top12_together")]
    print(f"[A] attribution vs real dR: r = {np.corrcoef(vA.dR_pred, vA.dR_real)[0, 1]:.3f}")
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
