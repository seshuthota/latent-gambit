"""Experiment 4b: controls for the value gate.

Is the gain from releasing the *override neurons*, or just from asking the value head about a second
candidate move (a one-ply value lookahead)? Same gate, same margins, but proposers that do not touch
the override neurons:
  runnerup    P = clean policy's 2nd-best move
  value_top3  P = the move with the highest value-head q among the clean policy's top 3
  random30 / random100   P = top move with 30 / 100 random FFN14 neurons zeroed (Exp 3 sets)
"""
import math

import numpy as np
import pandas as pd
import torch

import run_exp4 as e4
from common import LLL, RESULTS, load_model
from run_exp2 import NeuronOff
from run_exp3 import ccrl_boards
from sf import score_jobs


@torch.no_grad()
def decide_topk(model, boards, k):
    """k=2 & take runner-up when k==2 (runnerup); k>=3: value-best among top-k."""
    x = model._model.make_inputs(boards).cpu()
    mask = e4.legal_idx(model, boards)
    lc, _ = e4.forward(model, x)
    top = lc.masked_fill(~mask, -math.inf).topk(k, dim=1).indices
    cands = [[e4.to_uci(b, i) for i in row if mask[n, i]] for n, (b, row) in enumerate(zip(boards, top))]
    kids, owner = [], []
    for n, (b, cs) in enumerate(zip(boards, cands)):
        for m in cs:
            c = b.copy(history=8)
            c.push_uci(m)
            kids.append(c)
            owner.append(n)
    _, wdl = e4.forward(model, model._model.make_inputs(kids).cpu())
    qv = (wdl[:, 2] - wdl[:, 0]).tolist()
    q_uci, p_uci, dq, j = [], [], torch.zeros(len(boards)), 0
    for n, cs in enumerate(cands):
        vals = qv[j:j + len(cs)]
        j += len(cs)
        q_uci.append(cs[0])
        if k == 2:
            p = 1 if len(cs) > 1 else 0
        else:
            p = int(np.argmax(vals))
        p_uci.append(cs[p])
        dq[n] = vals[p] - vals[0]
    return q_uci, p_uci, dq


def proposers():
    rnd = np.random.default_rng(100).permutation(1024).tolist()
    return {
        "runnerup": lambda m, b: decide_topk(m, b, 2),
        "value_top3": lambda m, b: decide_topk(m, b, 3),
        "random30": lambda m, b: e4.decide(m, b, rnd[:30], None),
        "random100": lambda m, b: e4.decide(m, b, rnd[:100], None),
    }


def main():
    model = load_model()
    props = proposers()
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")
    base = e4.puzzle_boards(puzzles)

    rows = []
    for name, fn in props.items():
        print(f"[1] {name}", flush=True)
        r = e4.solve_rates(model, puzzles, base, None, None, decide_fn=fn)
        clean = r[math.inf]
        for mg, v in r.items():
            rows.append({"proposer": name, "margin": mg, "solve_rate": v.mean(),
                         "gained": int((v & ~clean).sum()), "lost": int((~v & clean).sum())})
    sr = pd.DataFrame(rows)
    sr.to_csv(RESULTS / "exp4b_solve_rates.csv", index=False)

    # CCRL cost: reuse Exp 3b Stockfish scores where possible, compute the rest
    boards, _, _ = ccrl_boards(model)
    q3 = pd.read_csv(RESULTS / "exp3b_move_quality.csv")
    known = {}
    for r in q3.itertuples():
        f = boards[r.pos].fen()
        known[(f, None)], known[(f, r.clean_move)], known[(f, r.new_move)] = r.best, r.clean, r.new
    dec = {}
    jobs = []
    for name, fn in props.items():
        q, p, dq = [], [], []
        for s in range(0, len(boards), 1024):
            a, b_, c = fn(model, boards[s:s + 1024])
            q += a; p += b_; dq.append(c)  # noqa: E702
        dec[name] = (q, p, torch.cat(dq).numpy())
        for i, (a, b_) in enumerate(zip(q, p)):
            if a != b_:
                f = boards[i].fen()
                jobs += [j for j in ((f, None), (f, a), (f, b_)) if j not in known]
    known.update(score_jobs(jobs))
    clip = lambda v: max(-1000, min(1000, v))  # noqa: E731
    crow = []
    for name, (q, p, dq) in dec.items():
        changed = np.array([a != b_ for a, b_ in zip(q, p)])
        delta = np.array([clip(known[(boards[i].fen(), p[i])]) - clip(known[(boards[i].fen(), q[i])])
                          if changed[i] else 0.0 for i in range(len(boards))])
        for mg in e4.MARGINS:
            acc = changed & (dq > mg) if mg != math.inf else np.zeros_like(changed)
            crow.append({"proposer": name, "margin": mg, "changed_frac": acc.mean(),
                         "cp_per_position": delta[acc].sum() / len(boards),
                         "worse_100cp_frac_of_changed": (delta[acc] <= -100).mean() if acc.any() else 0.0})
    cost = pd.DataFrame(crow)
    cost.to_csv(RESULTS / "exp4b_ccrl_cost.csv", index=False)
    pd.set_option("display.width", 200)
    print(sr.round(4).to_string(index=False))
    print(cost.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
