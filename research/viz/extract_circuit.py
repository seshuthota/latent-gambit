"""Per-puzzle data for the viewer's "Override circuit" tab (Direction 1, Exps 2-7).

Run with the authors' venv, after extract.py:
    leela-logit-lens/.venv/bin/python research/viz/extract_circuit.py [PUZZLE_ID ...]

Writes research/viz/data/<id>.circuit.json. Arrays indexed by token (same order as `squares` in <id>.json).
Brake = top-30 FFN14 override neurons from Exp 2 (ranked on the forgotten set's selection half).
gap = logit(T) - logit(Q); Q = model's pick (runner-up when the puzzle is solved).
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "d1"))

from common import RESULTS, inner, load_model  # noqa: E402
from run_exp2 import SQR  # noqa: E402
import extract as X  # noqa: E402

FAMILY = {18: "king attack", 554: "king attack", 588: "king attack",
          419: "capture", 426: "capture", 804: "capture", 331: "capture", 300: "capture"}
LOOKAHEAD = [(12, 12), (13, 3)]


class Probe:
    """Forward pass with optional brake zeroing on chosen tokens and attention-entry cuts."""
    def __init__(self, model, brake):
        self.model, self.m, self.brake = model, inner(model), torch.tensor(brake)

    def __call__(self, x, ti, qi, brake_off_tokens=None, cut=None, grad=False):
        rec, hs = {}, []

        def sqr(mod, i, o):
            o4 = o.reshape(-1, 64, o.shape[-1])
            if brake_off_tokens is not None:
                o4 = o4.clone()
                t = torch.tensor(brake_off_tokens, device=o.device)
                o4[:, t.unsqueeze(1), self.brake.to(o.device).unsqueeze(0)] = 0
            if grad:
                o4 = o4.detach().requires_grad_(True)
            rec["a"] = o4
            return o4.reshape(o.shape)
        hs.append(getattr(self.m, SQR).register_forward_hook(sqr))
        for (L, H), (q, k) in (cut or {}).items():
            def c(mod, i, o, H=H, q=q, k=k):
                o = o.clone()
                o[0, H, q, k] = 0
                return o
            hs.append(getattr(self.m, f"encoder{L}/mha/QK/softmax").register_forward_hook(c))
        try:
            with torch.set_grad_enabled(grad):
                p = self.model._model(x)[0][0].float()
                gap = p[ti] - p[qi]
                if grad:
                    gap.backward()
        finally:
            for h in hs:
                h.remove()
        a = rec["a"]
        return gap.item(), p.detach().cpu(), a[0], (a.grad[0] if grad else None)


def one(model, probe, brake, row, pgn):
    b = X.make_board(row, pgn)
    T = row.Moves.split(" ")[1]
    x = model._model.make_inputs([b])
    pc = probe.model
    p0 = pc._model(x)[0][0].float().detach().cpu()
    idx, ucis = pc.legal_moves(b)
    order = sorted(range(len(idx)), key=lambda n: -p0[idx[n]].item())
    top = ucis[order[0]].rstrip("n")
    Q = top if top[:4] != T[:4] else ucis[order[1]].rstrip("n")
    ti, qi = b.batch_uci2idx([T])[0], b.batch_uci2idx([Q])[0]
    t_to, t_from = b.sq2idx(T[2:4]), b.sq2idx(T[0:2])

    gap0, _, a, g = probe(x, ti, qi, grad=True)
    eff = -(g[:, brake] * a[:, brake]).detach().float().cpu()  # (64, 30): predicted gap change if zeroed
    act = a[:, brake].detach().float().cpu()

    def pick(p):
        n = max(range(len(idx)), key=lambda k: p[idx[k]].item())
        return ucis[n].rstrip("n")

    conds = [{"name": "clean", "gap": gap0, "top": pick(p0)}]
    for name, toks in [("brake off · all squares", list(range(64))), (f"brake off · {T[2:4]} only", [t_to])]:
        gp, p, _, _ = probe(x, ti, qi, brake_off_tokens=toks)
        conds.append({"name": name, "gap": gp, "top": pick(p)})

    pv = list(row.principal_variation)
    la = None
    if len(pv) >= 3 and pv[0][2:4] != pv[2][2:4] and pv[0][:4] == T[:4]:
        t1, t3 = b.sq2idx(pv[0][2:4]), b.sq2idx(pv[2][2:4])
        cut = {lh: (t1, t3) for lh in LOOKAHEAD}
        gp, p, a1, _ = probe(x, ti, qi, cut=cut)
        conds.append({"name": f"look-ahead cut ({pv[0][2:4]}→{pv[2][2:4]})", "gap": gp, "top": pick(p)})
        gp2, p2, _, _ = probe(x, ti, qi, cut=cut, brake_off_tokens=list(range(64)))
        conds.append({"name": "look-ahead cut + brake off", "gap": gp2, "top": pick(p2)})
        la = {"t1": t1, "t3": t3, "brake_t1_clean": act[t1].sum().item(),
              "brake_t1_cut": a1[t1, brake].float().sum().item()}

    per_neuron = sorted(([n, eff[t_to, k].item(), act[t_to, k].item()] for k, n in enumerate(brake)),
                        key=lambda r: -r[1])
    r4 = lambda v: round(float(v), 4)  # noqa: E731
    return {
        "id": row.PuzzleId, "T": T, "Q": Q, "brake": brake,
        "effect_by_square": [r4(v) for v in eff.sum(1)],
        "act_by_square": [r4(v) for v in act.sum(1)],
        "effect_total": r4(eff.sum()), "effect_at_T_to": r4(eff[t_to].sum()),
        "neurons_at_T_to": [{"n": n, "effect": r4(e), "act": r4(v), "family": FAMILY.get(n, "")}
                            for n, e, v in per_neuron],
        "conditions": [{**c, "gap": r4(c["gap"])} for c in conds],
        "lookahead": la,
    }


def main():
    df, pgn = X.load_sets()
    ids = sys.argv[1:] or [p["id"] for p in json.loads((X.OUT / "index.json").read_text())]
    model = load_model()
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    probe = Probe(model, brake)
    for pid in ids:
        row = df.loc[pid]
        row = row.iloc[0] if hasattr(row, "iloc") and row.ndim == 2 else row
        d = one(model, probe, brake, row, pgn)
        (X.OUT / f"{pid}.circuit.json").write_text(json.dumps(d, separators=(",", ":")))
        cs = " | ".join(f"{c['name']}: {c['gap']:+.2f} {c['top']}" for c in d["conditions"])
        print(f"{pid:6s} T={d['T']} Q={d['Q']} eff@T_to {d['effect_at_T_to']:+.2f}/{d['effect_total']:+.2f} :: {cs}")


if __name__ == "__main__":
    main()
