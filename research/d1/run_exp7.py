"""Experiment 7: does the brake read the look-ahead signal?

Positions: forgotten A eval half and solved C eval half, PV >= 3 plies, first-move target != third-move
target (as Jenner et al. / the paper). t1 = token of the first move's target square (T_to), t3 = token
of the third move's target square.
Brake = summed activation of the top-30 override neurons (Exp 2) at token t1 in encoder14's FFN.

Part 1  Cut attention entries (query t1, key t3) in L12H12, L13H3, both (zero after softmax, as the
        paper). Controls: cut each head's most-attended other key for query t1 instead.
        Measure brake at t1 and the final gap logit(T) - logit(Q). Mediation for "both": rerun the
        cut with the 30 brake neurons patched to their clean activations (all squares); the
        difference is the part of the look-ahead effect that flows through the brake.
Part 2  Which heads (encoders 11-14) drive the brake at t1? Attribution (-grad . z per head, all tokens),
        then confirm the top heads by zeroing their output.
"""
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_group, load_model
from leela_interp import LeelaBoard
from run_exp2 import SQR, subset

HEADS = [(12, 12), (13, 3)]
LAYERS2 = [11, 12, 13, 14]


def prepare(gname, split, src):
    g = subset(load_group(gname), split[gname][1])
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    keep, t1, t3 = [], [], []
    for n, pid in enumerate(g["ids"]):
        pv = src.principal_variation[pid]
        if len(pv) < 3 or pv[0][2:4] == pv[2][2:4]:
            continue
        b = LeelaBoard.from_pgn(hist[pid])
        b.push_uci(src.Moves[pid].split(" ")[0])
        keep.append(n)
        t1.append(b.sq2idx(pv[0][2:4]))
        t3.append(b.sq2idx(pv[2][2:4]))
    g = subset(g, keep)
    g["t1"], g["t3"] = torch.tensor(t1), torch.tensor(t3)
    return g


class Run:
    """One forward pass with optional attention-entry cuts, head zeroing and brake patching;
    records brake at t1 and the gap."""
    def __init__(self, model, brake):
        self.m, self.brake = model, torch.tensor(brake)

    @torch.no_grad()
    def __call__(self, g, cuts=None, zero_heads=(), patch=None, bs=256):
        """cuts: {(layer, head): key_tokens (N,)} ; zero_heads: [(layer, head)] ;
        patch: (N, 64, 30) clean brake activations to write back."""
        m = inner(self.m)
        out_b, out_g, out_act = [], [], []
        for s in range(0, len(g["x"]), bs):
            sl = slice(s, s + bs)
            B = len(g["x"][sl])
            hs, rec = [], {}
            for (L, H), keys in (cuts or {}).items():
                def cut(mod, i, o, H=H, keys=keys[sl], q=g["t1"][sl]):
                    o = o.clone()
                    o[torch.arange(B), H, q, keys] = 0
                    return o
                hs.append(getattr(m, f"encoder{L}/mha/QK/softmax").register_forward_hook(cut))
            for L, H in zero_heads:
                def zh(mod, i, o, H=H):
                    o = o.clone()
                    o[:, H] = 0
                    return o
                hs.append(getattr(m, f"encoder{L}/mha/QKV/matmul").register_forward_hook(zh))

            def sqr(mod, i, o, pt=None if patch is None else patch[sl]):
                o4 = o.reshape(B, 64, -1)
                if pt is not None:
                    o4 = o4.clone()
                    o4[:, :, self.brake] = pt.to(o.device, o.dtype)
                rec["a"] = o4
                return o4.reshape(o.shape)
            hs.append(getattr(m, SQR).register_forward_hook(sqr))
            try:
                p = self.m._model(g["x"][sl].to(self.m._model.device, torch.float32))[0].float().cpu()
            finally:
                for h in hs:
                    h.remove()
            a = rec["a"][:, :, self.brake].float().cpu()
            r = torch.arange(B)
            out_b.append(a[r, g["t1"][sl]].sum(1))
            out_g.append(p[r, g["T"][sl]] - p[r, g["Q"][sl]])
            out_act.append(a)
        return torch.cat(out_b), torch.cat(out_g), torch.cat(out_act)


@torch.no_grad()
def most_attended_other(model, g, L, H, bs=256):
    rec, out = {}, []
    h = getattr(inner(model), f"encoder{L}/mha/QK/softmax").register_forward_hook(lambda m, i, o: rec.__setitem__("a", o))
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        model._model(g["x"][sl].to(model._model.device, torch.float32))
        B = len(g["x"][sl])
        row = rec["a"][torch.arange(B), H, g["t1"][sl]].float().cpu()  # (B, 64 keys)
        row[torch.arange(B), g["t3"][sl]] = -1
        out.append(row.argmax(1))
    h.remove()
    return torch.cat(out)


def head_attribution(model, g, brake, layers, bs=64):
    """Predicted change of brake(t1) if each head's output z were zeroed: -sum(grad * z)."""
    m, mods = inner(model), {}
    res = torch.zeros(len(layers), 24)
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        store, hs = {}, []
        for li, L in enumerate(layers):
            def keep(mod, i, o, L=L):
                z = o.detach().requires_grad_(True)
                store[L] = z
                return z
            hs.append(getattr(m, f"encoder{L}/mha/QKV/matmul").register_forward_hook(keep))
        rec = {}
        hs.append(getattr(m, SQR).register_forward_hook(lambda mod, i, o: rec.__setitem__("a", o)))
        with torch.enable_grad():
            model._model(g["x"][sl].to(model._model.device, torch.float32))
            a = rec["a"].reshape(B, 64, -1)[:, :, brake]
            a[torch.arange(B), g["t1"][sl].to(a.device)].sum().backward()
        for h in hs:
            h.remove()
        for li, L in enumerate(layers):
            z = store[L]
            res[li] += -(z.grad * z).reshape(B, 24, -1).sum((0, 2)).cpu()
    return res / len(g["x"])


def main():
    model = load_model()
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    G = {"A": prepare("A", split, fp), "C": prepare("C", split, sp)}
    run = Run(model, brake)

    rows = []
    for gname, g in G.items():
        b0, g0, a0 = run(g)
        ctrl = {(L, H): most_attended_other(model, g, L, H) for L, H in HEADS}
        conds = {
            "cut L12H12": {(12, 12): g["t3"]}, "cut L13H3": {(13, 3): g["t3"]},
            "cut both": {(12, 12): g["t3"], (13, 3): g["t3"]},
            "control L12H12": {(12, 12): ctrl[(12, 12)]}, "control L13H3": {(13, 3): ctrl[(13, 3)]},
            "control both": {(12, 12): ctrl[(12, 12)], (13, 3): ctrl[(13, 3)]},
        }
        for name, cuts in conds.items():
            b1, g1, _ = run(g, cuts=cuts)
            rows.append({"group": gname, "n": len(g["x"]), "condition": name,
                         "brake_t1_change_%": 100 * ((b1 - b0).mean() / b0.mean()).item(),
                         "gap_change": (g1 - g0).mean().item()})
            if name in ("cut both", "control both"):
                _, g2, _ = run(g, cuts=cuts, patch=a0)  # brake held at clean values
                rows.append({"group": gname, "n": len(g["x"]), "condition": name + " | brake held clean",
                             "brake_t1_change_%": 0.0, "gap_change": (g2 - g0).mean().item()})
        print(f"{gname}: n={len(g['x'])}, clean brake at t1 {b0.mean():.1f}", flush=True)
    p1 = pd.DataFrame(rows)
    p1.to_csv(RESULTS / "exp7_lookahead_cuts.csv", index=False)

    # ---- Part 2 ----
    g = G["A"]
    attr = head_attribution(model, g, brake, LAYERS2)
    b0, _, _ = run(g)
    flat = [(attr[li, h].item(), LAYERS2[li], h) for li in range(len(LAYERS2)) for h in range(24)]
    flat.sort(key=lambda t: -abs(t[0]))
    rows2 = []
    for val, L, H in flat[:12]:
        b1, g1, _ = run(g, zero_heads=[(L, H)])
        rows2.append({"head": f"L{L}H{H}", "pred_brake_change": val, "real_brake_change": (b1 - b0).mean().item(),
                      "real_brake_change_%": 100 * ((b1 - b0).mean() / b0.mean()).item()})
    p2 = pd.DataFrame(rows2)
    p2.to_csv(RESULTS / "exp7_head_drivers.csv", index=False)
    torch.save({"attr": attr, "layers": LAYERS2}, RESULTS / "exp7_head_attr.pt")

    pd.set_option("display.width", 200)
    print("\nPART 1 look-ahead cuts (brake = top-30 override neurons at first-move target)\n",
          p1.round(3).to_string(index=False))
    print(f"\nPART 2 heads driving the brake at t1 (group A, clean brake mean {b0.mean():.1f})\n",
          p2.round(2).to_string(index=False))
    print("\nper-layer sum of attribution:", {L: round(attr[i].sum().item(), 1) for i, L in enumerate(LAYERS2)})


if __name__ == "__main__":
    main()
