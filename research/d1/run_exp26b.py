"""Experiment 26b: restrict Exp 22's demotions to those the brake causes.

A demotion is brake-caused if zeroing the 30 FFN14 brake neurons at m13's target square makes m13 the
top legal move again.  Reuses Exp 22's positions, outcomes and Stockfish scores.

Output results/exp26b_brake_caused.csv.
"""
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, legal_mask, load_model, policy_logits
from leela_interp import LeelaBoard
import run_exp3 as e3
import run_exp4 as e4
import run_exp14_common as c14

SQR = c14.SQR


@torch.no_grad()
def logits_brake_zero(model, x, sq, brake, bs=128):
    mod = getattr(inner(model), SQR)
    dev = model._model.device
    bidx = torch.as_tensor(brake, dtype=torch.long, device=dev)
    out = []
    for s in range(0, len(x), bs):
        sl = slice(s, s + bs)
        B = len(x[sl])
        r = torch.arange(B, device=dev)
        q = sq[sl].to(dev)

        def hook(mm, i, o):
            o4 = o.reshape(B, 64, -1).clone()
            o4[r.unsqueeze(1), q.unsqueeze(1), bidx.unsqueeze(0)] = 0
            return o4.reshape(o.shape)
        h = mod.register_forward_hook(hook)
        try:
            out.append(model._model(x[sl].to(dev, torch.float32))[0].float().cpu())
        finally:
            h.remove()
    return torch.cat(out)


def uci_index(model, board):
    idx, ucis = model.legal_moves(board)
    return {u: int(i) for i, u in zip(idx, ucis)}


def main():
    t00 = time.time()
    model = load_model("cuda")
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    pos = pd.read_csv(RESULTS / "exp22_positions.csv")
    dpos = pos[pos.set == "D"].reset_index(drop=True)
    ppos = pos[pos.set == "puzzle"].reset_index(drop=True)

    dboards, dx, dlegal = e3.ccrl_boards(model)
    assert [b.fen() for b in dboards] == dpos.fen.tolist(), "D FEN order mismatch"
    dfp = pd.read_csv(LLL / "data/puzzles.csv").sample(n=3000, random_state=0).reset_index(drop=True)
    pboards = e4.puzzle_boards(dfp)
    assert [b.fen() for b in pboards] == ppos.fen.tolist(), "puzzle FEN order mismatch"
    px = model._model.make_inputs(pboards).cpu()
    boards = dboards + pboards
    x = torch.cat([dx.float(), px.float()])
    mask = torch.cat([legal_mask(dlegal), e4.legal_idx(model, pboards)])
    sq = torch.tensor([b.sq2idx(u[2:4]) for b, u in zip(boards, pos.m13)])
    print(f"positions {len(boards)} ({len(dboards)} D + {len(pboards)} puzzle); demotions "
          f"{int(pos.demotion.sum())}", flush=True)

    # map the CSV UCI moves to policy indices
    m13i, mFi = [], []
    for b, r in zip(boards, pos.itertuples()):
        m = uci_index(model, b)
        m13i.append(m.get(r.m13, -1))
        mFi.append(m.get(r.mF, -1))
    m13i = torch.tensor(m13i)
    mFi = torch.tensor(mFi)
    assert (m13i >= 0).all() and (mFi >= 0).all(), "could not map a CSV move to a policy index"

    # verify the stored demotion flags against a clean forward
    lc = policy_logits(model, x, 128).masked_fill(~mask, -float("inf")).argmax(1)
    agree = (lc == mFi).float().mean().item()
    print(f"clean argmax agrees with stored mF on {agree:.4f}", flush=True)

    lz = logits_brake_zero(model, x, sq, brake, 128).masked_fill(~mask, -float("inf")).argmax(1)
    caused = (lz == m13i) & pos.demotion.values.astype(bool)
    pos = pos.copy()
    pos["brake_caused"] = caused.numpy()
    pos.to_csv(RESULTS / "exp26b_positions.csv", index=False)

    dm = pd.read_csv(RESULTS / "exp22_demotions.csv")
    key = dm.set + "|" + dm.fen + "|" + dm.m13
    pkey = pos.set + "|" + pos.fen + "|" + pos.m13
    cause = dict(zip(pkey, pos.brake_caused))
    dm["brake_caused"] = [cause.get(k, False) for k in key]
    dm.to_csv(RESULTS / "exp26b_demotions.csv", index=False)

    rows = []
    for s in ("D", "puzzle"):
        d = dm[dm.set == s]
        for flag, lab in [(True, "brake_caused"), (False, "other")]:
            e = d[d.brake_caused == flag]
            if len(e) == 0:
                continue
            rows.append({"set": s, "subset": lab, "n": len(e),
                         "frac_of_demotions": len(e) / len(d),
                         "right": (e.outcome == "right").mean(),
                         "wrong": (e.outcome == "wrong").mean(),
                         "equal": (e.outcome == "equal").mean(),
                         "mean_brake_eff": e.brake_eff.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp26b_brake_caused.csv", index=False)
    print(out.round(3).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
