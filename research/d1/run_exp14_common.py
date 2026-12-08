"""Shared helpers for Experiments 14-18.

Nothing here modifies earlier files.  Everything runs from research/d1 so `from common import ...`
works.  All replacement baselines are built from the puzzle pool, never from the eval halves.
"""
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, collect_means, inner, load_group, load_model  # noqa: F401
from run_exp2 import NeuronOff, subset
import run_exp7 as e7
import run_exp10 as e10

SQR13 = e10.SQR13
SQR = "encoder14/ffn/dense1/sqrrelu/sqr"
DEFAULT_BS = 64


# ----------------------------------------------------------------------------- data
def puzzle_sources():
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    return fp, sp


def prepare_half(gname, split, src, half):
    """half 0 = selection, 1 = eval (Exp 7 filter applied)."""
    s = dict(split)
    s[gname] = (split[gname][0], split[gname][half])
    return e7.prepare(gname, s, src)


def prepare_all(gname, src):
    """All of a group, no split (used for B)."""
    n = len(load_group(gname)["x"])
    return e7.prepare(gname, {gname: (np.arange(0), np.arange(n))}, src)


def eval_groups():
    split = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["split"]
    fp, sp = puzzle_sources()
    return {"A": prepare_half("A", split, fp, 1), "C": prepare_half("C", split, sp, 1)}, split


# ----------------------------------------------------------------------------- stats
def resolve(m, name):
    """Resolve a module name, allowing the attention_output/mlp_output ModuleLists."""
    for pre in ("attention_output.", "mlp_output."):
        if name.startswith(pre):
            return getattr(m, pre[:-1])[int(name.split(".")[1])]
    return getattr(m, name)


def boot_ci(x, n=1000, seed=0):
    """95% bootstrap CI of the mean over puzzles."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def gap_of(p, g, sl):
    r = torch.arange(len(p), device=p.device)
    return p[r, g["T"][sl].to(p.device)] - p[r, g["Q"][sl].to(p.device)]


# ----------------------------------------------------------------------------- puzzle pool
@torch.no_grad()
def record_sqr13(model, x, bs=DEFAULT_BS):
    mod = getattr(inner(model), SQR13)
    out = []

    def keep(mm, i, o):
        out.append(o.reshape(-1, 64, o.shape[-1]).detach().half().cpu())

    h = mod.register_forward_hook(keep)
    try:
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(model._model.device, torch.float32))
    finally:
        h.remove()
    return torch.cat(out)


@torch.no_grad()
def record_ffn_pools(model, x, layers, bs=DEFAULT_BS):
    """Per-position FFN outputs on the pool (fp16, CPU): dict L -> (N,64,768)."""
    m = inner(model)
    out = {L: [] for L in layers}
    hs = []
    for L in layers:
        def keep(mm, i, o, L=L):
            out[L].append(o.reshape(-1, 64, o.shape[-1]).detach().half().cpu())
        hs.append(m.mlp_output[L].register_forward_hook(keep))
    try:
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(model._model.device, torch.float32))
    finally:
        for h in hs:
            h.remove()
    return {L: torch.cat(v) for L, v in out.items()}


def resample_idx(pool_n, n, seed):
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.integers(0, pool_n, n), dtype=torch.long)


def build_pool(model, split, fp, sp, include_B=True, seed=0, bs=DEFAULT_BS, ffn_layers=(11, 12, 13)):
    """Equal-sized puzzle pool: selection halves of A and C, plus all of B if asked."""
    parts = {"A_sel": prepare_half("A", split, fp, 0), "C_sel": prepare_half("C", split, sp, 0)}
    if include_B:
        parts["B"] = prepare_all("B", fp)
    n = min(len(v["x"]) for v in parts.values())
    rng = np.random.default_rng(seed)
    xs, ids, tag = [], [], []
    for k, v in parts.items():
        perm = rng.permutation(len(v["x"]))[:n]
        xs.append(v["x"][perm])
        ids += [v["ids"][i] for i in perm]
        tag += [k] * n
    x = torch.cat(xs)
    means = collect_means(model, x, bs)
    sqr13_mean = e10.square_means(model, x, bs)
    sqr13_pool = record_sqr13(model, x, bs)
    ffn_pool = record_ffn_pools(model, x, ffn_layers, bs)
    return {"x": x, "ids": ids, "tag": np.array(tag), "means": means,
            "sqr13_mean": sqr13_mean, "sqr13_pool": sqr13_pool, "ffn_pool": ffn_pool,
            "n_per_group": n}


def d_means_ffn(model, layers, bs=DEFAULT_BS):
    """Per-square mean FFN outputs over the CCRL D_means positions (old baseline)."""
    x = load_group("D_means")["x"]
    mu = collect_means(model, x, bs)
    return {L: mu[("ffn", L)] for L in layers}


def d_means_sqr13(model, bs=DEFAULT_BS):
    return e10.square_means(model, load_group("D_means")["x"], bs)


def resample_positions(pool, n, seed):
    """(n, 64, 768)-style per-position resample from a pool tensor, same square."""
    rng = np.random.default_rng(seed)
    idx = torch.as_tensor(rng.integers(0, len(pool), n), dtype=torch.long)
    return pool[idx]


# ----------------------------------------------------------------------------- interventions
@torch.no_grad()
def ffn_run(model, g, L, mask, repl, brake, bs=DEFAULT_BS, off=False):
    """Gap under an FFN-output replacement.

    mask: (N,64) bool token mask, or None for all 64 squares.
    repl: None (zero), (64,D) per-square mean, or (N,64,D) per-position replacement.
    """
    mod = inner(model).mlp_output[L]
    dev = model._model.device
    gaps = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)

        def hook(mm, i, o, sl=sl):
            if repl is None:
                r = torch.zeros_like(o)
            elif repl.dim() == 2:
                r = repl.to(o.device, o.dtype).expand_as(o)
            else:
                r = repl[sl].to(o.device, o.dtype)
            if mask is None:
                return r.contiguous()
            return torch.where(mask[sl].to(o.device).unsqueeze(-1), r, o)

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


@torch.no_grad()
def sqr_run(model, g, neurons, repl, brake, bs=DEFAULT_BS, off=False, per_position=False):
    """Gap with SQR13 neurons replaced at t1.

    repl: (64,1024) per-square mean (indexed by t1) or (N,1024) per-position values.
    """
    mod = getattr(inner(model), SQR13)
    dev = model._model.device
    idx = torch.as_tensor(list(neurons), dtype=torch.long, device=dev)
    gaps = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        t1 = g["t1"][sl].to(dev)
        rr = torch.arange(B, device=dev).unsqueeze(1)

        def hook(mm, i, o):
            if len(idx) == 0:
                return o
            o4 = o.reshape(B, 64, -1).clone()
            v = repl[sl].to(dev)[:, idx] if per_position else repl.to(dev)[t1][:, idx]
            o4[rr, t1.unsqueeze(1), idx.unsqueeze(0)] = v.to(o4.dtype)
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


@torch.no_grad()
def site_run(model, g, module, repl, brake, bs=DEFAULT_BS, off=False, tokens=None):
    """Gap with an arbitrary sublayer output replaced.

    repl: (64,D) per-square mean or (N,64,D) per-position values.
    tokens: (N,) token index -> replace only that token; None -> all 64 squares.
    """
    dev = model._model.device
    gaps = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])

        def hook(mm, i, o):
            r = repl.to(o.device, o.dtype) if repl.dim() == 2 else repl[sl].to(o.device, o.dtype)
            if tokens is None:
                return r if r.dim() == o.dim() else r.expand_as(o).contiguous()
            o3 = o.reshape(B, 64, -1).clone()
            tok = tokens[sl].to(dev)
            o3[torch.arange(B, device=dev), tok] = r.reshape(B, 64, -1)[
                torch.arange(B, device=dev), tok] if r.dim() == 3 else r
            return o3.reshape(o.shape)

        h = module.register_forward_hook(hook)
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


# ----------------------------------------------------------------------------- brake pieces
@torch.no_grad()
def brake_activation(model, g, brake, bs=DEFAULT_BS):
    """Summed activation of the 30 brake neurons at t1, per puzzle."""
    import run_exp13 as e13
    mod = getattr(inner(model), SQR)
    dev = model._model.device
    bidx = torch.tensor(brake, device=dev)
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec = {}
        h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("a", o.reshape(B, 64, -1)))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        out.append(rec["a"][torch.arange(B, device=dev), g["t1"][sl].to(dev)][:, bidx].sum(1).float().cpu())
    return torch.cat(out)


def brake_grad_t1(model, g, brake, bs=DEFAULT_BS):
    """Per-puzzle brake activation and d gap / d a at t1, (N,30) each (Exp 8a / 13)."""
    import run_exp13 as e13
    return e13.brake_grad(model, g, brake, bs)


def brake_effect(model, g, brake, bs=DEFAULT_BS):
    """Per-puzzle true brake effect = gap(brake off all squares) - gap."""
    return _brake_gap(model, g, brake, bs, "off_all") - _brake_gap(model, g, brake, bs, None)


def _brake_gap(model, g, brake, bs, mode):
    import run_exp13 as e13
    return e13.brake_run(model, g, brake, bs, mode)
