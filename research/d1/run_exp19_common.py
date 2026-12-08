"""Shared helpers for Experiments 19-22 (head/attention interventions and matched pairs)."""
import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner
from run_exp2 import subset
import run_exp14_common as c14

M_QKV = "encoder14/mha/QKV/matmul"
M_PROBS = "encoder14/mha/QK/softmax"
M_V = "encoder14/mha/V/transpose"
M_SMOL = "encoder14/smolgen/out/reshape"
M_QK = "encoder14/mha/QK/scale"


def load_pairs(G):
    """Exp 15c's exact 1,077 pairs, mapped back to indices in the prepared eval groups."""
    p = pd.read_csv(RESULTS / "exp15c_pairs.csv")
    ia = {pid: i for i, pid in enumerate(G["A"]["ids"])}
    ic = {pid: i for i, pid in enumerate(G["C"]["ids"])}
    ai = torch.as_tensor([ia[x] for x in p.a_id])
    ci = torch.as_tensor([ic[x] for x in p.c_id])
    return p, ai, ci, {"A": subset(G["A"], ai), "C": subset(G["C"], ci)}


def eval_groups_and_pairs():
    split = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["split"]
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    fp, sp = c14.puzzle_sources()
    E = {"A": c14.prepare_half("A", split, fp, 1), "C": c14.prepare_half("C", split, sp, 1)}
    pairs, ai, ci, sub = load_pairs(E)
    return brake, split, fp, sp, E, pairs, ai, ci, sub


@torch.no_grad()
def capture_heads(model, g, heads, bs=64):
    """Per-puzzle z/prob/smol/qk at t1 and V on all 64 keys for the requested heads."""
    m = inner(model)
    dev = model._model.device
    out = {h: {"z": [], "prob": [], "v": [], "smol": [], "qk": []} for h in heads}
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        rec, hs = {}, []
        for key, name in (("z", M_QKV), ("prob", M_PROBS), ("v", M_V), ("smol", M_SMOL), ("qk", M_QK)):
            def keep(mm, i, o, key=key, B=B, r=r, t1=t1):
                if key == "z":
                    rec[key] = o[r, :, t1].detach()
                elif key == "v":
                    rec[key] = o.detach()
                else:
                    rec[key] = o.reshape(B, 24, 64, 64)[r, :, t1].detach()
            hs.append(getattr(m, name).register_forward_hook(keep))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            for h in hs:
                h.remove()
        for h in heads:
            out[h]["z"].append(rec["z"][:, h].float().cpu())
            out[h]["prob"].append(rec["prob"][:, h].float().cpu())
            out[h]["v"].append(rec["v"][:, h].float().cpu())
            out[h]["smol"].append(rec["smol"][:, h].float().cpu())
            out[h]["qk"].append(rec["qk"][:, h].float().cpu())
    return {h: {k: torch.cat(v) for k, v in d.items()} for h, d in out.items()}


def run_edit(model, g, brake, hook_maker, bs=64, off=False):
    """Run the model with hooks produced per batch by hook_maker(B, sl, r, t1).

    hook_maker returns a list of (kind, module, fn) with kind in {"hook", "pre"}.
    """
    dev = model._model.device
    gaps = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        hs = []
        for kind, mod, fn in (hook_maker(B, sl, r, t1) if hook_maker else []):
            hs.append(mod.register_forward_pre_hook(fn) if kind == "pre" else mod.register_forward_hook(fn))
        try:
            if off:
                with c14.NeuronOff(model, brake):
                    p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
            else:
                p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
        finally:
            for h in hs:
                h.remove()
        gaps.append(c14.gap_of(p, g, sl).cpu())
    return torch.cat(gaps)


def clean_pair_metrics(model, sub, brake, bs=64):
    clean = {g: c14._brake_gap(model, sub[g], brake, bs, None) for g in sub}
    clean_off = {g: c14._brake_gap(model, sub[g], brake, bs, "off_all") for g in sub}
    return clean, clean_off


def summary_row(direction, condition, gname, gz, gzo, clean, clean_off, diff0, extra=None):
    dg = (gz - clean).numpy()
    db = ((gzo - gz) - (clean_off - clean)).numpy()
    lo, hi = c14.boot_ci(dg)
    blo, bhi = c14.boot_ci(db)
    deff = db.mean()
    closed = (-deff if gname == "A" else deff) / diff0
    fl = ((gz > 0) != (clean > 0)).float().mean().item()
    row = {"direction": direction, "condition": condition, "n": len(gz), "dgap": dg.mean(),
           "ci_lo": lo, "ci_hi": hi, "d_brake": deff, "db_ci_lo": blo, "db_ci_hi": bhi,
           "closed": closed, "flips": fl}
    if extra:
        row.update(extra)
    return row


def z_patch_maker(zmod, partner, t1_override=None, per_square=False):
    """Patch head z at t1 (or all squares when per_square) from partner[head] (N,32/64,32)."""
    def maker(B, sl, r, t1):
        hs = []
        for h, arr in partner.items():
            def hook(mm, i, o, h=h, arr=arr):
                o = o.clone()
                v = arr[sl].to(o.device, o.dtype)
                if per_square:
                    o[r, h] = v
                else:
                    o[r, h, t1] = v
                return o
            hs.append(("hook", zmod, hook))
        return hs
    return maker


def pattern_maker(probmod, partner):
    def maker(B, sl, r, t1):
        hs = []
        for h, arr in partner.items():
            def hook(mm, i, o, h=h, arr=arr):
                o = o.clone()
                o[r, h, t1] = arr[sl].to(o.device, o.dtype)
                return o
            hs.append(("hook", probmod, hook))
        return hs
    return maker


def values_maker(vmod, partner):
    def maker(B, sl, r, t1):
        hs = []
        for h, arr in partner.items():
            def hook(mm, i, o, h=h, arr=arr):
                o = o.clone()
                o[r, h] = arr[sl].to(o.device, o.dtype)
                return o
            hs.append(("hook", vmod, hook))
        return hs
    return maker


def row_maker(mod, partner):
    """Replace a (B,24,64,64) row at t1 (smolgen bias or scaled QK)."""
    def maker(B, sl, r, t1):
        hs = []
        for h, arr in partner.items():
            def hook(mm, i, o, h=h, arr=arr):
                o = o.clone()
                o[r, h, t1] = arr[sl].to(o.device, o.dtype)
                return o
            hs.append(("hook", mod, hook))
        return hs
    return maker


def edge_maker(sm, edits, cap=None):
    """edits: list of (head, key, kind, value); key is int or (N,) tensor. kind zero|bias.

    cap: (head, key, list) to record the resulting attention weight at t1.
    """
    def maker(B, sl, r, t1):
        def pre(mm, args):
            o = args[0].clone()
            o4 = o.reshape(B, 24, 64, 64)
            for h, key, kind, val in edits:
                k = key[sl].to(o.device) if torch.is_tensor(key) else key
                if kind == "zero":
                    o4[r, h, t1, k] = -1e9
                else:
                    o4[r, h, t1, k] += val
            return (o4.reshape(args[0].shape),)

        hs = [("pre", sm, pre)]
        if cap is not None:
            ch, ckey, sink = cap

            def post(mm, i, o, ch=ch, ckey=ckey):
                o4 = o.reshape(B, 24, 64, 64)
                k = ckey[sl].to(o.device) if torch.is_tensor(ckey) else ckey
                sink.append(o4[r, ch, t1, k].detach().float().cpu())
                return o
            hs.append(("hook", sm, post))
        return hs
    return maker
