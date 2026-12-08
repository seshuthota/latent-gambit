"""Exp 30a: which Lc0 networks load, and where are their last-block FFN hidden units?"""
import sys, re, json
import torch
from common import LLL, RESULTS
from leela_interp import Lc0sight
sys.path.insert(0, str(LLL / "src"))
from leela_logit_lens.tools.multi_model_eval import detect_arch_and_layers

NETS = ["lc0-original.onnx", "BT3-768x15x24h.onnx", "t3-512x15x16h.onnx", "t1-512x15x8h.onnx",
        "t1-256x10.onnx", "LD2.onnx"]
out = {}
for n in NETS:
    try:
        m = Lc0sight(str(LLL / n), device="cuda")
        lc = m._model._lc0_model
        arch, L = detect_arch_and_layers(m._model)
        names = [k for k, _ in lc.named_children()]
        last = [k for k in names if k.startswith(f"encoder{L-1}/ffn")]
        out[n] = {"arch": arch, "n_layers": L, "last_ffn_modules": last,
                  "smolgen": any("smol" in k for k in names), "n_modules": len(names)}
        print(n, arch, L, last, flush=True)
        del m; torch.cuda.empty_cache()
    except Exception as e:
        out[n] = {"error": repr(e)[:300]}
        print(n, "ERROR", repr(e)[:300], flush=True)
json.dump(out, open(RESULTS / "exp30a_nets.json", "w"), indent=1)
