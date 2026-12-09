"""Rerun D1 Exp 4 with the value readout fixed. D1's run_exp4.forward applies softmax to the WDL head
output, which is already probabilities ([W, D, L]); that compresses q = W - L to roughly a third of its
range, so the margin gates (0.05, 0.1, 0.2) were effectively ~3x stricter than stated. Margins -inf, +inf
are unaffected and margin 0 nearly so. D1 code is imported unchanged; only e4.forward is replaced and
outputs go to research/d1_fix/results (inputs exp2_attr.pt, exp3b_move_quality.csv copied there)."""
import shutil, sys
from pathlib import Path
import torch

HERE = Path(__file__).parent
D1 = HERE.parent / "d1"
sys.path.insert(0, str(D1))
import run_exp4 as e4
from run_exp2 import NeuronOff

OUT = HERE / "results"
for f in ("exp2_attr.pt", "exp3b_move_quality.csv"):
    if not (OUT / f).exists():
        shutil.copy(D1 / "results" / f, OUT / f)
e4.RESULTS = OUT


@torch.no_grad()
def forward(model, x, neurons=(), steer=None):
    out_p, out_v = [], []
    for s in range(0, len(x), e4.BS):
        h = steer.register(model) if steer else None
        with NeuronOff(model, neurons):
            p, v, _ = model._model(x[s:s + e4.BS].to(model._model.device, torch.float32))
        if h:
            h.remove()
        out_p.append(p.float().cpu())
        out_v.append(v.float().cpu())  # already probabilities: no softmax
    return torch.cat(out_p), torch.cat(out_v)


e4.forward = forward
if __name__ == "__main__":
    e4.main()
