"""Shared pieces for Direction 1 experiments.

Run everything with the authors' venv: leela-logit-lens/.venv/bin/python
Naming: code block `encoder{j}` (j = 0..14). Paper readout "L{j}" = residual after encoder j;
"Full" = after encoder14. Lens layer_idx = j + 1.
"""
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
LLL = ROOT / "leela-logit-lens"
D1 = Path(__file__).resolve().parent
CACHE = D1 / "cache"
RESULTS = D1 / "results"
sys.path.insert(0, str(LLL / "src"))

from leela_interp import Lc0sight  # noqa: E402

N_LAYERS, D_MODEL = 15, 768
MAX_LEGAL = 256


def load_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return Lc0sight(str(LLL / "lc0-original.onnx"), device=device)


def inner(model):
    """The onnx2torch graph with the Identity hook modules."""
    return model._model._lc0_model


def site(model, kind, j):
    m = inner(model)
    return {"attn": m.attention_output, "ffn": m.mlp_output}[kind][j]


@contextmanager
def interventions(model, spec, means=None):
    """spec: list of (kind, layer, how) with kind in {attn, ffn}, how in {zero, mean, noop}.

    Replaces the sublayer output (incl. its bias), before it is added to alpha*residual
    and LayerNorm'd. `means[(kind, j)]` is a (64, 768) per-square mean.
    """
    handles = []

    def make(kind, j, how):
        def hook(mod, inp, out):
            if how == "noop":
                return out
            if how == "zero":
                return torch.zeros_like(out)
            if how == "mean":
                mu = means[(kind, j)].to(out.device, out.dtype)  # (64, 768)
                # sublayer outputs are (B, 64, 768); the graph .view()s them next, so keep it contiguous
                return mu.reshape(-1, 64, D_MODEL).expand(out.shape[0], 64, D_MODEL).contiguous().reshape(out.shape) \
                    if out.ndim == 3 else mu.repeat(out.shape[0] // 64, 1)
            raise ValueError(how)
        return hook

    try:
        for kind, j, how in spec:
            handles.append(site(model, kind, j).register_forward_hook(make(kind, j, how)))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def policy_logits(model, x, batch_size=256):
    """x: (N, 112, 8, 8) float tensor on CPU. Returns (N, 1858) float32 logits on CPU."""
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(model._model.device, torch.float32)
        out.append(model._model(xb)[0].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def collect_means(model, x, batch_size=256):
    """Per-square mean of every attention/FFN sublayer output over positions x."""
    sums = {(k, j): torch.zeros(64, D_MODEL, dtype=torch.float64) for k in ("attn", "ffn") for j in range(N_LAYERS)}
    handles = []

    def make(key):
        def hook(mod, inp, out):
            sums[key] += out.reshape(-1, 64, D_MODEL).double().sum(0).cpu()
        return hook

    for key in sums:
        handles.append(site(model, *key).register_forward_hook(make(key)))
    try:
        policy_logits(model, x, batch_size)
    finally:
        for h in handles:
            h.remove()
    return {k: (v / len(x)).float() for k, v in sums.items()}


def legal_mask(legal):
    """legal: (N, MAX_LEGAL) int64 padded with -1 -> (N, 1858) bool."""
    m = torch.zeros(len(legal), 1858, dtype=torch.bool)
    rows = torch.arange(len(legal))[:, None].expand_as(legal)
    ok = legal >= 0
    m[rows[ok], legal[ok]] = True
    return m


def masked_log_softmax(logits, mask):
    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=1)


def load_group(name):
    return torch.load(CACHE / f"{name}.pt", weights_only=False)


def np_round(a, n=4):
    return np.round(np.asarray(a, dtype=np.float64), n)
