"""Experiment 7 follow-ups, saved for the report.

1. Where the brake acts: zero the top-30 override neurons only on chosen squares (A eval, PV >= 3).
2. Move vs square: logit change of T, other moves to T's target square, all other moves (brake off).
3. Head zeroing: brake activation at t1 vs gap for the heads discussed in RESULTS.md.
"""
import chess
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, load_model, policy_logits
from leela_interp import LeelaBoard
from run_exp2 import NeuronOff
from run_exp4 import to_uci
import run_exp7 as e7


def main():
    m = load_model()
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake = ex2["rank_A"][:30].tolist()
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    g = e7.prepare("A", ex2["split"], fp)
    run = e7.Run(m, brake)
    b0, g0, a0 = run(g)
    N, r = len(g["x"]), torch.arange(len(g["x"]))

    boards, tok = [], {k: [] for k in ("T_from", "Q_from", "Q_to", "own_king", "opp_king")}
    for pid, q in zip(g["ids"], g["Q"]):
        b = LeelaBoard.from_pgn(hist[pid])
        b.push_uci(fp.Moves[pid].split(" ")[0])
        boards.append(b)
        T, Q = fp.Moves[pid].split(" ")[1], to_uci(b, q)
        pc = b.pc_board
        tok["T_from"].append(b.sq2idx(T[:2]))
        tok["Q_from"].append(b.sq2idx(Q[:2]))
        tok["Q_to"].append(b.sq2idx(Q[2:4]))
        tok["own_king"].append(b.sq2idx(chess.square_name(pc.king(pc.turn))))
        tok["opp_king"].append(b.sq2idx(chess.square_name(pc.king(not pc.turn))))
    tok = {"T_to": g["t1"], **{k: torch.tensor(v) for k, v in tok.items()}}

    def off_at(tokens):
        p, mask = a0.clone(), torch.zeros(N, 64, dtype=torch.bool)
        for t in tokens:
            mask[r, t] = True
        p[mask] = 0
        return p

    rows = [{"squares": k, "gap_change": (run(g, patch=off_at([t]))[1] - g0).mean().item()} for k, t in tok.items()]
    rows.append({"squares": "all 64", "gap_change": (run(g, patch=torch.zeros_like(a0))[1] - g0).mean().item()})
    pd.DataFrame(rows).to_csv(RESULTS / "exp7b_brake_by_square.csv", index=False)

    lc = policy_logits(m, g["x"])
    with NeuronOff(m, brake):
        la = policy_logits(m, g["x"])
    d = la - lc
    cat = {"T": [], "same target square": [], "all other moves": []}
    for n, (pid, b) in enumerate(zip(g["ids"], boards)):
        T = fp.Moves[pid].split(" ")[1]
        idx, ucis = m.legal_moves(b)
        for i, u in zip(idx, ucis):
            u = u.rstrip("n")
            k = "T" if u[:4] == T[:4] else "same target square" if u[2:4] == T[2:4] else "all other moves"
            cat[k].append(d[n, i].item())
    pd.DataFrame([{"moves": k, "logit_change": np.mean(v), "n": len(v)} for k, v in cat.items()]).to_csv(
        RESULTS / "exp7b_move_specificity.csv", index=False)

    rows = []
    for name, heads in [("L14H4", [(14, 4)]), ("six L14 brake-lowering heads", [(14, h) for h in (4, 7, 11, 17, 1, 8)]),
                        ("L13H1", [(13, 1)]), ("L14H10", [(14, 10)])]:
        b1, g1, _ = run(g, zero_heads=heads)
        rows.append({"heads_zeroed": name, "brake_t1_change_%": 100 * ((b1 - b0).mean() / b0.mean()).item(),
                     "gap_change": (g1 - g0).mean().item(), "flip_frac": (g1 > 0).float().mean().item()})
    pd.DataFrame(rows).to_csv(RESULTS / "exp7b_head_zeroing.csv", index=False)
    for f in ("exp7b_brake_by_square", "exp7b_move_specificity", "exp7b_head_zeroing"):
        print(pd.read_csv(RESULTS / f"{f}.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
