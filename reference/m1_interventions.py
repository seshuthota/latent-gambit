"""Intervention fixtures: the paper's L12H12 attention-entry ablation on ANklq, and a
residual-stream addition at layer 13, computed with the reference nnsight model."""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "leela-logit-lens" / "src"))
from leela_interp import Lc0sight, LeelaBoard

model = Lc0sight(str(ROOT / "leela-logit-lens" / "lc0-original.onnx"), device="cuda")
meta = json.loads((ROOT / "fixtures" / "m0.json").read_text())
pos = next(p for p in meta["positions"] if p["id"] == "ANklq")
board = LeelaBoard.from_fen(pos["start_fen"])
for m in pos["history_uci"]:
    board.push_uci(m)
first, third = pos["solution"][0][2:4], pos["solution"][2][2:4]
q, k = board.sq2idx(first), board.sq2idx(third)
legal_idx = pos["legal_idx"]
correct = legal_idx[pos["legal_uci"].index(pos["solution"][0])]

def probs(logits):
    l = logits.float().cpu().numpy().reshape(-1)
    s = l[legal_idx]; e = np.exp(s - s.max()); p = e / e.sum()
    return l, float(p[legal_idx.index(correct)])

with model.trace(board):
    base = model.output[0].save()
with model.trace(board):
    model.attention_scores(12).output[0, 12, q, k] = 0
    abl = model.output[0].save()
rng = np.random.default_rng(0)
vec = rng.standard_normal(768).astype(np.float32)
with model.trace(board):
    out = model.layers[13]["ln2"]  # output rows = batch*64 + token
    out.output[q] = out.output[q] + 0.5 * torch.tensor(vec, device="cuda")
    add = model.output[0].save()

val = lambda x: x.value if hasattr(x, "value") else x
lb, pb = probs(val(base)); la, pa = probs(val(abl)); ld, pd = probs(val(add))
print(f"ANklq P({pos['solution'][0]}): base {pb:.3f}  L12H12[{first}->{third}] ablated {pa:.3f}  resid add {pd:.3f}")
(ROOT / "fixtures" / "interventions.json").write_text(json.dumps({
    "position": "ANklq", "first_target": first, "third_target": third,
    "base_logits": lb.tolist(), "l12h12_logits": la.tolist(),
    "add_vector": vec.tolist(), "add_square": first, "add_alpha": 0.5, "add_logits": ld.tolist()}))
