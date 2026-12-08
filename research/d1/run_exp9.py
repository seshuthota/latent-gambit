"""Experiment 9: do FFN11-13 feed the brake *specifically*, or only by being broadly necessary?

Exp 8c zeroed whole FFN sublayers and found the brake's effect collapses (1.20 -> ~0.12 in A). But
zeroing a whole FFN is far off-distribution (in C it wrecks the decision, gap -1.8), and mean
ablation flipped the sign of the total effect. Here we restrict the ablation to token sets and use
three replacement methods:

  token sets : t1 (first-PV target square), Tfrom (T's from-square), rest (other 62), all (64)
  methods    : zero, mean (per-square mean over D_means), resample (same square, random D_means
               position; fixed seed)

For each (FFN, set, method) on A eval and C eval (Exp 7 filter):
  dgap           = mean gap(ablated) - gap(clean)
  brake_eff      = mean [gap(ablated, brake off) - gap(ablated)]      (brake off = all 64 squares)
  d_brake_eff    = brake_eff - clean brake_eff
  frac_via_brake = -d_brake_eff / dgap   (only meaningful when |dgap| is not tiny)

Outputs results/exp9_token_ablation.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_group, load_model
from run_exp2 import NeuronOff, subset  # noqa: F401
import run_exp7 as e7

FFNS = [11, 12, 13]
SETS = ["t1", "Tfrom", "rest", "all"]
METHODS = ["zero", "mean", "resample"]


def add_tfrom(g, gname, split, src):
    """Token of T's from-square, recomputed with the same board/orientation as prepare()."""
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    tf = []
    for pid in g["ids"]:
        b = e7.LeelaBoard.from_pgn(hist[pid])
        mv = src.Moves[pid].split(" ")
        b.push_uci(mv[0])
        tf.append(b.sq2idx(mv[1][0:2]))
    g["tfrom"] = torch.tensor(tf)
    return g


def masks(g):
    N = len(g["x"])
    r = torch.arange(N)
    t1 = torch.zeros(N, 64, dtype=torch.bool)
    t1[r, g["t1"]] = True
    tf = torch.zeros(N, 64, dtype=torch.bool)
    tf[r, g["tfrom"]] = True
    return {"t1": t1, "Tfrom": tf, "rest": ~(t1 | tf), "all": torch.ones(N, 64, dtype=torch.bool)}


@torch.no_grad()
def collect_ffn_outputs(model, x, layers, bs):
    """Per-position FFN outputs on D_means (fp16, CPU): dict L -> (N,64,768)."""
    m = inner(model)
    dev = model._model.device
    out = {L: [] for L in layers}
    hs = []
    for L in layers:
        def keep(mm, i, o, L=L):
            out[L].append(o.detach().half().cpu())
        hs.append(m.mlp_output[L].register_forward_hook(keep))
    try:
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(dev, torch.float32))
    finally:
        for h in hs:
            h.remove()
    return {L: torch.cat(v) for L, v in out.items()}


class Ablate:
    """Gap under an FFN-output replacement restricted to a token mask."""

    def __init__(self, model):
        self.model, self.m, self.dev = model, inner(model), model._model.device

    @torch.no_grad()
    def __call__(self, g, L=None, mask=None, repl=None, bs=128):
        """repl: None (zero), (64,768) mean, or (N,64,768) per-position replacement."""
        gaps = []
        for s in range(0, len(g["x"]), bs):
            sl = slice(s, s + bs)
            B = len(g["x"][sl])
            hs = []
            if L is not None:
                mk = mask[sl].to(self.dev)

                def h(mm, i, o, mk=mk, sl=sl):
                    if repl is None:
                        r = torch.zeros_like(o)
                    elif repl.dim() == 2:
                        r = repl.to(o.device, o.dtype).expand_as(o)
                    else:
                        r = repl[sl].to(o.device, o.dtype)
                    return torch.where(mk.unsqueeze(-1), r, o)
                hs.append(self.m.mlp_output[L].register_forward_hook(h))
            try:
                p = self.model._model(g["x"][sl].to(self.dev, torch.float32))[0].float()
            finally:
                for hk in hs:
                    hk.remove()
            r = torch.arange(B, device=p.device)
            gaps.append((p[r, g["T"][sl].to(p.device)] - p[r, g["Q"][sl].to(p.device)]).cpu())
        return torch.cat(gaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    G = {}
    for gname, src in [("A", fp), ("C", sp)]:
        G[gname] = add_tfrom(e7.prepare(gname, split, src), gname, split, src)
        assert (G[gname]["tfrom"] != G[gname]["t1"]).all()
        print(f"{gname}: n={len(G[gname]['x'])}", flush=True)

    Dx = load_group("D_means")["x"]
    Dout = collect_ffn_outputs(model, Dx, FFNS, args.bs)
    mu = {L: Dout[L].float().mean(0) for L in FFNS}
    print(f"D_means FFN outputs collected: {len(Dx)} positions ({time.time() - t00:.0f}s)", flush=True)

    run = Ablate(model)
    rows = []
    for gname, g in G.items():
        N = len(g["x"])
        rng = np.random.default_rng(args.seed)
        ridx = torch.as_tensor(rng.integers(0, len(Dx), N))
        mk = masks(g)
        g0 = run(g, bs=args.bs)
        with NeuronOff(model, brake):
            g0off = run(g, bs=args.bs)
        eff0 = (g0off - g0).mean().item()
        rows.append({"group": gname, "ffn": -1, "set": "none", "method": "clean", "n": N,
                     "dgap": 0.0, "brake_eff": eff0, "d_brake_eff": 0.0, "frac_via_brake": np.nan,
                     "flip_frac": 0.0})
        print(f"[{gname}] clean gap {g0.mean():+.3f}  brake effect {eff0:+.3f}", flush=True)
        for L in FFNS:
            for method in METHODS:
                repl = {"zero": None, "mean": mu[L], "resample": Dout[L][ridx]}[method]
                for sname in SETS:
                    t0 = time.time()
                    gz = run(g, L, mk[sname], repl, bs=args.bs)
                    with NeuronOff(model, brake):
                        gzoff = run(g, L, mk[sname], repl, bs=args.bs)
                    dgap = (gz - g0).mean().item()
                    eff = (gzoff - gz).mean().item()
                    # flips: for A (gap<0) the ablation makes T the top over Q; for C the reverse
                    flip = ((gz > 0) != (g0 > 0)).float().mean().item()
                    d = eff - eff0
                    rows.append({"group": gname, "ffn": L, "set": sname, "method": method, "n": N,
                                 "dgap": dgap, "brake_eff": eff, "d_brake_eff": d,
                                 "frac_via_brake": -d / dgap if abs(dgap) > 0.05 else np.nan,
                                 "flip_frac": flip})
                    print(f"[{gname}] FFN{L} {method:8s} {sname:5s} dgap {dgap:+.3f}  brake {eff:+.3f} "
                          f"(d {d:+.3f})  flip {flip:.3f}  ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(RESULTS / "exp9_token_ablation.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
