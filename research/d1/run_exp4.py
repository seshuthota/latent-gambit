"""Experiment 4: value-gated release of the override.

At each decision:
  Q = clean model's top move; P = top move under the intervention (override neurons off, or steering).
  If P != Q, ask the clean network's value head about both resulting positions
  (q = W - L from the mover's view) and play P only if q(P) - q(Q) > margin.

Evaluations (same sets and Stockfish scores as Exp 3, so costs are directly comparable):
  1. Full-PV solve rate on the 10k puzzle set, mirroring the authors' evaluate_steered().
     margin = -inf (always accept) must reproduce Exp 3a; margin = +inf is the clean model.
  2. CCRL 6,000 positions: which changed moves the gate lets through, and their Stockfish cost
     (looked up in results/exp3b_move_quality.csv; gated changes are a subset of ungated ones).
  3. Gate behaviour on forgotten puzzles A (eval half) and B: does it accept T when P == T?
"""
import math
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, legal_mask, load_group, load_model
from leela_interp import LeelaBoard
from run_exp2 import NeuronOff, Steer
from run_exp3 import ccrl_boards

MARGINS = [-math.inf, 0.0, 0.05, 0.1, 0.2, math.inf]
BS = 256


def proposers():
    rank = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"].tolist()
    return {"top10": (rank[:10], None), "top30": (rank[:30], None), "top100": (rank[:100], None),
            "steering": ([], Steer())}


def legal_idx(model, boards):
    legal = torch.full((len(boards), 256), -1, dtype=torch.long)
    for i, b in enumerate(boards):
        idx, _ = model.legal_moves(b)
        legal[i, :len(idx)] = torch.tensor(idx)
    return legal_mask(legal)


@torch.no_grad()
def forward(model, x, neurons=(), steer=None):
    out_p, out_v = [], []
    for s in range(0, len(x), BS):
        h = steer.register(model) if steer else None
        with NeuronOff(model, neurons):
            p, v, _ = model._model(x[s:s + BS].to(model._model.device, torch.float32))
        if h:
            h.remove()
        out_p.append(p.float().cpu())
        out_v.append(torch.softmax(v.float(), 1).cpu())
    return torch.cat(out_p), torch.cat(out_v)


def to_uci(b, idx):
    """Policy index -> legal UCI (knight promotions share the plain move's index)."""
    u = b.idx2uci(int(idx))
    legal = [m.uci() for m in b.pc_board.legal_moves]
    return u if u in legal else next(m for m in legal if m.startswith(u))


@torch.no_grad()
def decide(model, boards, neurons, steer):
    """Returns (q_uci, p_uci, dq) per board: clean move, proposed move, q(P) - q(Q) (0 if P == Q)."""
    x = model._model.make_inputs(boards).cpu()
    mask = legal_idx(model, boards)
    lc, _ = forward(model, x)
    la, _ = forward(model, x, neurons, steer)
    qi = lc.masked_fill(~mask, -math.inf).argmax(1)
    pi = la.masked_fill(~mask, -math.inf).argmax(1)
    q_uci = [to_uci(b, i) for b, i in zip(boards, qi)]
    p_uci = [to_uci(b, i) for b, i in zip(boards, pi)]
    dq = torch.zeros(len(boards))
    diff = [i for i in range(len(boards)) if q_uci[i] != p_uci[i]]
    if diff:
        kids = []
        for i in diff:
            for m in (q_uci[i], p_uci[i]):
                c = boards[i].copy(history=8)
                c.push_uci(m)
                kids.append(c)
        _, wdl = forward(model, model._model.make_inputs(kids).cpu())
        # after our move the opponent is to move: our W = their L (idx 2), our L = their W (idx 0)
        q = wdl[:, 2] - wdl[:, 0]
        dq[diff] = q[1::2] - q[0::2]
    return q_uci, p_uci, dq


def choose(q_uci, p_uci, dq, margin):
    return [p if (p != q and dq[i].item() > margin) else q for i, (q, p) in enumerate(zip(q_uci, p_uci))]


def puzzle_boards(df, pgn_col="PGN"):
    out = []
    for p in df.itertuples():
        b = LeelaBoard.from_pgn(getattr(p, pgn_col))
        b.push_uci(p.Moves.split(" ")[0])
        out.append(b)
    return out


def solve_rates(model, df, base, neurons, steer, decide_fn=None):
    """Full-PV solve rate for every margin at once is not possible (trajectories diverge), so run
    the puzzle loop once per margin, but cache decide() per (puzzle, ply) since the clean prefix is shared."""
    memo = {}
    res = {}
    for margin in MARGINS:
        t0 = time.time()
        boards = [b.copy(history=8) for b in base]
        sols = [p.Moves.split(" ")[1:] for p in df.itertuples()]
        alive = np.ones(len(df), bool)
        for step in range((max(len(s) for s in sols) + 1) // 2):
            mi = step * 2
            act = [i for i in range(len(df)) if alive[i] and mi < len(sols[i])]
            if not act:
                break
            need = [i for i in act if (i, step) not in memo]
            for s in range(0, len(need), 1024):
                chunk = need[s:s + 1024]
                chunk_b = [boards[i] for i in chunk]
                q, pmv, dq = decide_fn(model, chunk_b) if decide_fn else decide(model, chunk_b, neurons, steer)
                for j, i in enumerate(chunk):
                    memo[(i, step)] = (q[j], pmv[j], dq[j].item())
            for i in act:
                q, pmv, d = memo[(i, step)]
                mv = q if margin == math.inf else choose([q], [pmv], torch.tensor([d]), margin)[0]
                b = boards[i]
                ok = mv == sols[i][mi]
                if not ok:
                    c = b.copy(history=8)
                    c.push_uci(mv)
                    ok = c.pc_board.is_checkmate()
                if ok:
                    b.push_uci(sols[i][mi])
                    if mi + 1 < len(sols[i]):
                        b.push_uci(sols[i][mi + 1])
                else:
                    alive[i] = False
        # memo keys are only valid while the trajectory equals the one they were computed on:
        # positions are identical whenever the puzzle is still alive at that step (forced line),
        # because alive puzzles always follow the solution moves.
        res[margin] = alive.copy()
        print(f"    margin {margin:>5}: solve rate {alive.mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return res


def main():
    model = load_model()
    props = proposers()
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")

    # ---- 1. paper metric ----
    base = puzzle_boards(puzzles)
    rows = []
    pv = {}
    for name, (neurons, steer) in props.items():
        print(f"[1] {name}", flush=True)
        r = solve_rates(model, puzzles, base, neurons, steer)
        clean = r[math.inf]
        for m, v in r.items():
            pv[f"{name}|{m}"] = v
            rows.append({"proposer": name, "margin": m, "solve_rate": v.mean(),
                         "gained": int((v & ~clean).sum()), "lost": int((~v & clean).sum())})
    sr = pd.DataFrame(rows)
    sr.to_csv(RESULTS / "exp4_solve_rates.csv", index=False)

    # ---- 2. CCRL cost ----
    boards, _, _ = ccrl_boards(model)
    q3 = pd.read_csv(RESULTS / "exp3b_move_quality.csv")
    q3["delta"] = q3.new.clip(-1000, 1000) - q3.clean.clip(-1000, 1000)
    crow, gate_rows = [], []
    for name, (neurons, steer) in props.items():
        q, p, dq = [], [], []
        for s in range(0, len(boards), 1024):
            a, b_, c = decide(model, boards[s:s + 1024], neurons, steer)
            q += a; p += b_; dq.append(c)  # noqa: E702
        dq = torch.cat(dq)
        changed = np.array([a != b_ for a, b_ in zip(q, p)])
        look = q3[q3.condition == name].set_index("pos")
        for i in np.nonzero(changed)[0]:
            gate_rows.append({"proposer": name, "pos": int(i), "dq": dq[i].item(),
                              "delta": look.delta.get(int(i), np.nan)})
        for m in MARGINS:
            acc = changed & (dq.numpy() > m) if m != math.inf else np.zeros_like(changed)
            d = look.delta.reindex(np.nonzero(acc)[0])
            crow.append({"proposer": name, "margin": m, "changed_frac": acc.mean(),
                         "missing_sf": int(d.isna().sum()), "cp_per_position": d.fillna(0).sum() / len(boards),
                         "worse_100cp_frac_of_changed": (d <= -100).mean() if len(d) else 0.0})
    cost = pd.DataFrame(crow)
    cost.to_csv(RESULTS / "exp4_ccrl_cost.csv", index=False)
    gates = pd.DataFrame(gate_rows)
    gates.to_csv(RESULTS / "exp4_ccrl_gate.csv", index=False)

    # ---- 3. gate on forgotten puzzles (first move only) ----
    split = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    frow = []
    for gname, ids in [("A_eval", [load_group("A")["ids"][i] for i in split["A"][1]]), ("B", load_group("B")["ids"])]:
        bs = []
        for pid in ids:
            b = LeelaBoard.from_pgn(hist[pid])
            b.push_uci(fp.Moves[pid].split(" ")[0])
            bs.append(b)
        T = [fp.Moves[pid].split(" ")[1] for pid in ids]
        for name, (neurons, steer) in props.items():
            q, p, dq = [], [], []
            for s in range(0, len(bs), 1024):
                a, b_, c = decide(model, bs[s:s + 1024], neurons, steer)
                q += a; p += b_; dq.append(c)  # noqa: E702
            dq = torch.cat(dq).numpy()
            propT = np.array([pp == t for pp, t in zip(p, T)])
            for m in MARGINS[1:-1]:
                frow.append({"group": gname, "proposer": name, "margin": m,
                             "proposes_T": propT.mean(), "flip_gated": (propT & (dq > m)).mean(),
                             "gate_accepts_T": (dq[propT] > m).mean() if propT.any() else np.nan})
    fg = pd.DataFrame(frow)
    fg.to_csv(RESULTS / "exp4_forgotten_gate.csv", index=False)

    pd.set_option("display.width", 200)
    print(sr.round(4).to_string(index=False))
    print(cost.round(4).to_string(index=False))
    print(fg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
