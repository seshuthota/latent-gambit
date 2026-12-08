"""Experiment 16b: normal-play cost of deployable, square-agnostic FFN13 interventions.

Conditions: mean-replace the FFN13 top-10 / top-30 brake drivers on all 64 squares (PZ baseline with
no B and no eval puzzle), plus random 30-neuron sets (3 seeds).

part model: CCRL top-1 agreement and the plan of changed moves; puzzle flips/top-1 solve on A/C/B.
part sf:    Stockfish cp of every changed CCRL move (run in the background).

Outputs results/exp16b_ccrl.csv, exp16b_puzzles.csv, exp16b_plan.csv.
"""
import argparse
import math
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, legal_mask, load_model, policy_logits
from run_exp2 import subset
import run_exp3 as e3
import run_exp14_common as c14
import sf

CONDS = None


def conds():
    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    lst = lambda s: [int(v) for v in oos[(oos.group == "A") & (oos.set == s)].neurons.iloc[0].split()]  # noqa: E731
    c = {"top10": lst("top10_brake"), "top30": lst("top30_brake")}
    rest = [n for n in range(1024) if n not in set(c["top30"]) | set(lst("top30_support"))]
    for sd in range(3):
        c[f"random30_s{sd}"] = np.random.default_rng(sd).choice(rest, 30, replace=False).tolist()
    return c


@torch.no_grad()
def ffn_logits(model, x, L, mu, bs=128):
    mod = c14.inner(model).mlp_output[L]
    dev = model._model.device
    out = []

    def hook(mm, i, o):
        return mu.to(o.device, o.dtype).expand_as(o).contiguous()

    h = mod.register_forward_hook(hook)
    try:
        for s in range(0, len(x), bs):
            out.append(model._model(x[s:s + bs].to(dev, torch.float32))[0].float().cpu())
    finally:
        h.remove()
    return torch.cat(out)


def legal_uci(b, i):
    u = b.idx2uci(int(i))
    legal = {m.uci() for m in b.pc_board.legal_moves}
    return u if u in legal else next(m for m in legal if m.startswith(u))


def part_model(model, bs):
    pz = torch.load(RESULTS / "exp14_pz_means_noB.pt", weights_only=False)
    mu = pz["sqr13_mean"]
    C = conds()
    boards, x, legal = e3.ccrl_boards(model)
    mask = legal_mask(legal)
    clean = policy_logits(model, x, 128).masked_fill(~mask, -math.inf).argmax(1)
    plan, summ = [], []
    for name, ns in C.items():
        key = torch.as_tensor(ns, dtype=torch.long)
        full = mu.clone()
        # mean-replace only the selected neurons: keep the rest at their forward value by masking
        mod = getattr(c14.inner(model), c14.SQR13)
        dev = model._model.device

        def hook(mm, i, o, key=key):
            B = o.shape[0] // 64 if o.ndim == 2 else o.shape[0]
            o3 = o.reshape(B, 64, -1).clone()
            o3[..., key.to(o.device)] = mu.to(o.device, o.dtype)[:, key].expand(B, 64, -1)
            return o3.reshape(o.shape)

        h = mod.register_forward_hook(hook)
        try:
            tops = []
            for s in range(0, len(x), 128):
                p = model._model(x[s:s + 128].to(dev, torch.float32))[0].float().cpu()
                tops.append(p.masked_fill(~mask[s:s + 128], -math.inf).argmax(1))
        finally:
            h.remove()
        new = torch.cat(tops)
        changed = (new != clean).nonzero().flatten().tolist()
        print(f"[D] {name}: changed {len(changed)} / {len(boards)} top moves", flush=True)
        for i in changed:
            plan.append({"condition": name, "pos": i, "fen": boards[i].fen(),
                         "clean_move": legal_uci(boards[i], clean[i]),
                         "new_move": legal_uci(boards[i], new[i])})
        summ.append({"condition": name, "changed": len(changed),
                     "changed_frac": len(changed) / len(boards),
                     "top1_agree": 1 - len(changed) / len(boards)})
    pd.DataFrame(plan).to_csv(RESULTS / "exp16b_plan.csv", index=False)
    pd.DataFrame(summ).to_csv(RESULTS / "exp16b_ccrl_model.csv", index=False)

    # puzzle groups
    fp, sp = c14.puzzle_sources()
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    split = ex2["split"]
    G = {"A": c14.prepare_half("A", split, fp, 1), "C": c14.prepare_half("C", split, sp, 1),
         "B": c14.prepare_all("B", fp)}
    rows = []
    for gname, g in G.items():
        mk = legal_mask(g["legal"])
        c0 = policy_logits(model, g["x"], 128).masked_fill(~mk, -math.inf).argmax(1)
        T = g["T"]
        rows.append({"group": gname, "condition": "clean", "n": len(g["x"]), "flips": 0.0,
                     "solve": (c0 == T).float().mean().item()})
        for name, ns in C.items():
            key = torch.as_tensor(ns, dtype=torch.long)
            mod = getattr(c14.inner(model), c14.SQR13)

            def hook(mm, i, o, key=key):
                B = o.shape[0] // 64 if o.ndim == 2 else o.shape[0]
                o3 = o.reshape(B, 64, -1).clone()
                o3[..., key.to(o.device)] = mu.to(o.device, o.dtype)[:, key].expand(B, 64, -1)
                return o3.reshape(o.shape)

            h = mod.register_forward_hook(hook)
            try:
                p = policy_logits(model, g["x"], 128)
            finally:
                h.remove()
            top = p.masked_fill(~mk, -math.inf).argmax(1)
            rows.append({"group": gname, "condition": name, "n": len(g["x"]),
                         "flips": (top != c0).float().mean().item(),
                         "solve": (top == T).float().mean().item()})
            print(f"[{gname}] {name}: flips {(top != c0).float().mean():.3f}  "
                  f"solve {(top == T).float().mean():.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "exp16b_puzzles.csv", index=False)


def part_sf(depth, workers, threads):
    plan = pd.read_csv(RESULTS / "exp16b_plan.csv")
    jobs = set()
    for r in plan.itertuples():
        jobs |= {(r.fen, None), (r.fen, r.clean_move), (r.fen, r.new_move)}
    print(f"Stockfish: {len(jobs)} unique evaluations", flush=True)
    scores = sf.score_jobs(jobs, depth=depth, workers=workers, threads=threads)
    clip = lambda s: max(-1000, min(1000, s))  # noqa: E731
    plan["best"] = [scores[(r.fen, None)] for r in plan.itertuples()]
    plan["clean"] = [scores[(r.fen, r.clean_move)] for r in plan.itertuples()]
    plan["new"] = [scores[(r.fen, r.new_move)] for r in plan.itertuples()]
    plan["delta"] = [clip(n) - clip(c) for n, c in zip(plan.new, plan.clean)]
    plan.to_csv(RESULTS / "exp16b_moves.csv", index=False)
    npos = 6000
    rows = []
    for name, d in plan.groupby("condition"):
        rows.append({"condition": name, "changed": len(d), "changed_frac": len(d) / npos,
                     "delta_mean": d.delta.mean(), "delta_median": d.delta.median(),
                     "worse_100cp_frac": (d.delta <= -100).mean(),
                     "better_100cp_frac": (d.delta >= 100).mean(),
                     "cp_per_position": d.delta.sum() / npos})
    pd.DataFrame(rows).to_csv(RESULTS / "exp16b_ccrl.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="model", choices=["model", "sf"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    t00 = time.time()
    if args.part == "model":
        part_model(load_model(args.device), args.bs)
    else:
        part_sf(args.depth, args.workers, args.threads)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
