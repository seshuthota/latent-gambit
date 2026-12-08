"""Shared machinery for Experiment 8 (what feeds the brake).

Conventions (same as Exp 7):
  * positions = eval halves of A/C, filtered to PV >= 3 with distinct first/third target squares;
    t1 = token of the first PV move's target square.
  * brake = the top-30 FFN14 neurons from Exp 2 (rank_A[:30]).
  * M(x) = sum_n w_n * a_n(x, t1): a fixed, effect-weighted readout of the brake, with
    w_n = mean_A[ -d gap / d a_n(t1) ] computed once on the clean model.

Components are tuples:
  ("head", L, H)  one attention head's per-head output z (encoder{L}/mha/QKV/matmul)
  ("ffn", L)      encoder{L} FFN sublayer output (mlp_output[L])
  ("attn", L)     encoder{L} attention sublayer output (attention_output[L])

The shared GPU is occupied by another job, so everything here defaults to CPU. Batch sizes are
kept small and the scripts accept --device cuda to try the GPU if it frees up.
"""
import contextlib

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_group
from run_exp2 import SQR, NeuronOff, subset  # noqa: F401
import run_exp7 as e7

N_NEU = 1024


# --------------------------------------------------------------------------------------
# positions / model
# --------------------------------------------------------------------------------------
def brake_index():
    return torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()


def prepare(gname, split, src):
    """Exp 7's position filter: PV >= 3, first target != third target."""
    return e7.prepare(gname, split, src)


def named(model):
    return dict(inner(model).named_modules())


def dev_of(model):
    return model._model.device


def spec_name(s):
    return {"head": lambda: f"L{s[1]}H{s[2]}", "ffn": lambda: f"FFN{s[1]}", "attn": lambda: f"ATTN{s[1]}"}[s[0]]()


# --------------------------------------------------------------------------------------
# readout M
# --------------------------------------------------------------------------------------
@torch.no_grad()
def brake_acts(model, g, brake, bs=32, cuts=None):
    """Brake activations (N, 64, 30) and clean gap, no interventions."""
    run = BrakeRun(model, brake)
    _, gap, act = run(g, cuts=cuts, bs=bs)
    return act, gap


def effect_weights(model, g, brake, bs=32):
    """w_n = mean over positions of -d gap / d a_n(t1), clean model.

    Returns (w, per_position_grad) where per_position_grad is (N, 30).
    """
    D = named(model)
    dev = dev_of(model)
    brake_t = torch.as_tensor(brake)
    wsum = torch.zeros(len(brake))
    grad_rows = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec, hs = {}, []

        def sqr(mm, i, o):
            a = o.detach().requires_grad_(True)
            rec["a"] = a
            return a

        hs.append(D[SQR].register_forward_hook(sqr))
        with torch.enable_grad():
            logits = model._model(g["x"][sl].to(dev, torch.float32))[0]
            r = torch.arange(B, device=dev)
            gap = logits[r, g["T"][sl].to(dev)] - logits[r, g["Q"][sl].to(dev)]
            gap.sum().backward()
        for h in hs:
            h.remove()
        ga = rec["a"].grad.detach().reshape(B, 64, -1)[r, g["t1"][sl].to(dev)][:, brake_t.to(dev)]
        grad_rows.append(ga.cpu())
        wsum += (-ga).sum(0).cpu()
    G = torch.cat(grad_rows)
    return wsum / len(g["x"]), -G


@torch.no_grad()
def measure_M(model, g, w, brake, zero=(), patch=None, cuts=None, bs=32):
    """Run with optional ablations / patches and return (M, gap, acts (N,64,30))."""
    run = BrakeRun(model, brake, w)
    return run(g, zero=zero, patch=patch, cuts=cuts, bs=bs)


# --------------------------------------------------------------------------------------
# forward runner
# --------------------------------------------------------------------------------------
class BrakeRun:
    """One forward pass with optional component ablation, attention cuts, brake patching.

    zero   : list of component tuples to replace by zero
    means  : dict spec -> per-square mean tensor (used by mean ablation); takes precedence
    patch  : (N, 64, 30) brake activations written into the FFN14 neurons
    cuts   : {(layer, head): key_token (N,)} attention-entry cuts after softmax (Exp 7)
    Returns (M (N,), gap (N,), act (N,64,30)) if w is set, else (None, gap, act).
    """

    def __init__(self, model, brake, w=None):
        self.model = model
        self.brake = torch.as_tensor(brake)
        self.w = None if w is None else torch.as_tensor(w, dtype=torch.float32)

    @torch.no_grad()
    def __call__(self, g, zero=(), means=None, patch=None, cuts=None, bs=32):
        D = named(self.model)
        m = inner(self.model)
        dev = dev_of(self.model)
        means = means or {}
        M_out, gap_out, act_out = [], [], []
        self.last_logits = None
        logits_out = []
        for s in range(0, len(g["x"]), bs):
            sl = slice(s, s + bs)
            B = len(g["x"][sl])
            hs, rec = [], {}

            for (L, H), keys in (cuts or {}).items():
                def cut(mm, i, o, H=H, keys=keys[sl], q=g["t1"][sl]):
                    o = o.clone()
                    o[torch.arange(B), H, q.to(o.device), keys.to(o.device)] = 0
                    return o
                hs.append(D[f"encoder{L}/mha/QK/softmax"].register_forward_hook(cut))

            for spec in list(zero) + [k for k in means if k not in zero]:
                mu = means.get(spec)
                if spec[0] == "head":
                    L, H = spec[1], spec[2]
                    def h(mm, i, o, H=H, mu=mu):
                        o = o.clone()
                        o[:, H] = 0 if mu is None else mu.to(o.device, o.dtype)
                        return o
                    hs.append(D[f"encoder{L}/mha/QKV/matmul"].register_forward_hook(h))
                elif spec[0] in ("ffn", "attn"):
                    L = spec[1]
                    mod = m.mlp_output[L] if spec[0] == "ffn" else m.attention_output[L]
                    def h(mm, i, o, mu=mu):
                        if mu is None:
                            return torch.zeros_like(o)
                        return mu.to(o.device, o.dtype).expand_as(o).contiguous()
                    hs.append(mod.register_forward_hook(h))
                else:
                    raise ValueError(spec)

            def sqr(mm, i, o):
                o4 = o.reshape(B, 64, -1)
                if patch is not None:
                    o4 = o4.clone()
                    o4[:, :, self.brake.to(o4.device)] = patch[sl].to(o4.device, o4.dtype)
                rec["a"] = o4
                return o4.reshape(o.shape)

            hs.append(D[SQR].register_forward_hook(sqr))
            try:
                p = self.model._model(g["x"][sl].to(dev, torch.float32))[0].float().cpu()
            finally:
                for h in hs:
                    h.remove()
            r = torch.arange(B)
            a = rec["a"][:, :, self.brake].float().cpu()  # (B,64,30)
            act_out.append(a)
            logits_out.append(p)
            gap_out.append(p[r, g["T"][sl]] - p[r, g["Q"][sl]])
            if self.w is not None:
                M_out.append((a[r, g["t1"][sl]] * self.w).sum(1))
        act = torch.cat(act_out)
        gap = torch.cat(gap_out)
        self.last_logits = torch.cat(logits_out)
        M = torch.cat(M_out) if self.w is not None else None
        return M, gap, act


# --------------------------------------------------------------------------------------
# attribution of M
# --------------------------------------------------------------------------------------
def all_components():
    """Every attention head in encoders 10-14, FFN outputs 10-13, and attention14 as a whole."""
    comps = [("head", L, H) for L in range(10, 15) for H in range(24)]
    comps += [("ffn", L) for L in range(10, 14)]
    comps += [("attn", 14)]
    return comps


def attribute_M(model, g, w, brake, specs, bs=32):
    """-grad . output for each component, i.e. first-order dM if that output were zeroed.

    Returns dict spec -> (N,) per-position attribution.
    """
    D = named(model)
    m = inner(model)
    dev = dev_of(model)
    w = torch.as_tensor(w, dtype=torch.float32, device=dev)
    brake_t = torch.as_tensor(brake, device=dev)
    head_layers = sorted({s[1] for s in specs if s[0] == "head"})
    acc = {s: [] for s in specs}
    for s0 in range(0, len(g["x"]), bs):
        sl = slice(s0, s0 + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        store, hs = {}, []
        # Seed the graph once, before encoder10. Every component below is downstream, so we
        # can retain_grad on each output without detaching and cutting off earlier components.
        def seed(mm, i, o):
            o = o.detach().requires_grad_(True)
            return o
        hs.append(m.post_mlp[9].register_forward_hook(seed))
        for L in head_layers:
            def keep(mm, i, o, L=L):
                if o.requires_grad:
                    o.retain_grad()
                store[("head", L)] = o
                return o
            hs.append(D[f"encoder{L}/mha/QKV/matmul"].register_forward_hook(keep))
        for spec in specs:
            if spec[0] in ("ffn", "attn"):
                L = spec[1]
                mod = m.mlp_output[L] if spec[0] == "ffn" else m.attention_output[L]
                def keep(mm, i, o, spec=spec):
                    if o.requires_grad:
                        o.retain_grad()
                    store[spec] = o
                    return o
                hs.append(mod.register_forward_hook(keep))
        rec = {}

        def sqr(mm, i, o):
            rec["a"] = o
            return o

        hs.append(D[SQR].register_forward_hook(sqr))
        try:
            with torch.enable_grad():
                model._model(g["x"][sl].to(dev, torch.float32))
            a = rec["a"].reshape(B, 64, -1)
            M = (a[r, g["t1"][sl].to(dev)][:, brake_t] * w).sum()
            M.backward()
            for spec in specs:
                if spec[0] == "head":
                    L, H = spec[1], spec[2]
                    z = store[("head", L)]
                    val = -(z.grad[:, H] * z[:, H]).reshape(B, -1).sum(1)
                else:
                    v = store[spec]
                    val = -(v.grad * v).reshape(B, -1).sum(1)
                acc[spec].append(val.detach().cpu())
        finally:
            for h in hs:
                h.remove()
    return {s: torch.cat(v) for s, v in acc.items()}


# --------------------------------------------------------------------------------------
# mean ablation over D_means
# --------------------------------------------------------------------------------------
@torch.no_grad()
def collect_component_means(model, x, specs, bs=32):
    """Per-square mean of each component's output over positions x (D_means)."""
    D = named(model)
    m = inner(model)
    dev = dev_of(model)
    sums = {s: torch.zeros(64, 32 if s[0] == "head" else 768, dtype=torch.float64) for s in specs}
    hs = []
    for spec in specs:
        if spec[0] == "head":
            L, H = spec[1], spec[2]
            def keep(mm, i, o, spec=spec, H=H):
                sums[spec] += o[:, H].float().double().sum(0).cpu()
            hs.append(D[f"encoder{L}/mha/QKV/matmul"].register_forward_hook(keep))
        else:
            L = spec[1]
            mod = m.mlp_output[L] if spec[0] == "ffn" else m.attention_output[L]
            def keep(mm, i, o, spec=spec):
                sums[spec] += o.float().double().sum(0).cpu()
            hs.append(mod.register_forward_hook(keep))
    try:
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(dev, torch.float32))
    finally:
        for h in hs:
            h.remove()
    return {s: (v / len(x)).float() for s, v in sums.items()}


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def row_for(spec, **kw):
    d = {"component": spec_name(spec), "kind": spec[0], "layer": spec[1],
         "head": spec[2] if spec[0] == "head" else -1}
    d.update(kw)
    return d


def sign_summary(df, col):
    """Aggregate per-layer / signed sums for a tidy report."""
    pos = df[df[col] > 0][col].sum()
    neg = df[df[col] < 0][col].sum()
    by_layer = df.groupby("layer")[col].sum()
    return pos, neg, by_layer
