"""D4 shared helpers: convert Lc0 .pb.gz checkpoints to ONNX and load them with the D1 tooling.

Why an adapter is needed (found in the D4.0 gate, 2026-12-09):
- lc0 0.33's `leela2onnx` decomposes LayerNorm into primitive ops (`encoder{j}/ln1/mean`, ...,
  `encoder{j}/ln1/betas`), so there is no `encoder{j}/ln1` module. D1's logit lens
  (`multi_model_eval.install_hooks`) subtracts the LN1/LN2 biases through `ln.bias` and silently
  skips them when the module is missing. `install_hooks_d4` adds those subtractions on the
  `ln*/betas` Add nodes, using the beta vectors read from the ONNX initializers.
- The converter puts alpha on the sublayer branch (`alpha*input` multiplies the attention output)
  rather than on the residual. Because LayerNorm is scale invariant this is the same function, and
  D1's "alpha" hook path (zero `alpha*input` and `ffn/alpha`) is the right ablation for it.

D1 code is imported, never edited: `load()` wraps `run_exp30.load` and swaps `run_exp30.install_hooks`
for the D4 version, which is a strict superset (it only adds hooks when the LN modules are absent).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

D4 = Path(__file__).resolve().parent
ROOT = D4.parents[1]
sys.path.insert(0, str(ROOT / "research" / "d1"))

import run_exp30 as E  # noqa: E402
from leela_logit_lens.tools.multi_model_eval import install_hooks as _install_hooks_d1  # noqa: E402

LC0 = D4 / "vendor" / "lc0" / "build" / "release" / "lc0"
NETS = D4 / "nets"


def convert(pb_path, onnx_path=None):
    """lc0 leela2onnx (lc0 0.33, commit d8ce482) with the onnx2pytorch flag."""
    pb_path = Path(pb_path)
    onnx_path = Path(onnx_path) if onnx_path else NETS / (pb_path.name.replace(".pb.gz", "").replace(".pb", "") + ".onnx")
    if not onnx_path.exists():
        r = subprocess.run([str(LC0), "leela2onnx", f"--input={pb_path}", f"--output={onnx_path}", "--onnx2pytorch"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not onnx_path.exists():
            raise RuntimeError(f"leela2onnx failed on {pb_path}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return onnx_path


def describe(pb_path):
    """lc0 describenet as a dict of `key: value` lines."""
    r = subprocess.run([str(LC0), "describenet", f"--weights={pb_path}"], capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _ln_betas(onnx_path):
    g = onnx.load(str(onnx_path), load_external_data=False).graph
    return {i.name.strip("/").removesuffix("/w"): torch.from_numpy(numpy_helper.to_array(i).copy()).float()
            for i in g.initializer if i.name.endswith("/betas/w") and "/ln" in i.name}


def install_hooks_d4(model, arch, ablate_from, n_layers):
    hooks = _install_hooks_d1(model, arch, ablate_from, n_layers)
    m = model._lc0_model
    betas = getattr(model, "_d4_ln_betas", None)
    if not betas:
        return hooks
    for j in range(ablate_from, n_layers):
        for ln in ("ln1", "ln2"):
            if getattr(m, f"encoder{j}/{ln}", None) is not None:
                continue  # fused LN module: D1 already handled it
            name = f"encoder{j}/{ln}/betas"
            b = betas[name]

            def hook(mod, inp, out, b=b):
                return out - b.to(out.device, out.dtype)
            hooks.append(getattr(m, name).register_forward_hook(hook))
    return hooks


E.install_hooks = install_hooks_d4
_load_d1 = E.load  # keep the original: callers may monkeypatch E.load


def load(onnx_path):
    """run_exp30.load plus the LN-bias table the D4 lens hooks need."""
    m, arch, L, mod, hid = _load_d1(onnx_path)
    m._model._d4_ln_betas = _ln_betas(onnx_path)
    return m, arch, L, mod, hid
