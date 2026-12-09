"""D6.4: playing strength of the confident-value gate. Games, not fixed positions.

For each network (lc0-original, t82-swa-7464000) the gate player (gate_5_0.05) plays the plain policy (argmax)
of the same network, with no search on either side.
- Starts: 200 balanced CCRL positions (Stockfish d12 |eval| <= 80 cp; fullmove 8-30), with game history.
  They exclude the D5 census and the D6.2 CCRL evaluation positions.
- Each start is played twice with colours swapped: 400 games per network.
- Games end by mate, stalemate, threefold repetition, the 50-move rule or insufficient material. Otherwise, at
  200 plies, Stockfish d14 adjudicates: more than 200 cp is a win for the side ahead, anything else a draw.
- Elo comes from the gate's score, with a 95% CI from a bootstrap over starts (pairs).

Resource limits (the GPU is shared): forward batches of 64; Stockfish 4 workers x 2 threads.
Seeds fixed. Outputs: results/d6_4/<net>_games.csv, results/d6_4_elo.csv."""
import math
import random
import sys
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch

D6 = Path(__file__).resolve().parent
sys.path.insert(0, str(D6))
import run_d6_2 as R2  # noqa: E402
from run_d6_2 import C4, E, PRIMARY, rule_move_idx, sf, sample_unique_positions  # noqa: E402

R2.fwd.__defaults__ = (64,)          # smaller forward batches: the GPU is shared
SFW, SFT = 4, 2                      # Stockfish workers x threads
NETS = {"lc0-original": E.LLL / "lc0-original.onnx",
        "t82-swa-7464000": E.LLL / "768x15x24h-t82-swa-7464000.pb.gz"}
N_START, MAX_PLY = 200, 200
OUT = D6 / "results" / "d6_4"; OUT.mkdir(parents=True, exist_ok=True)


def starts():
    f = OUT / "starts.pkl"
    if f.exists():
        return pd.read_pickle(f)
    census = set(pd.read_pickle(D6.parent / "d5/results/d5_census.pkl").fen)
    d5 = pd.read_pickle(D6.parent / "d5/results/d5_4_eval.pkl"); excl = census | set(d5.fen)
    random.seed(44)
    db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=3000, seed=44)
    cand = [b for b in db if b.pc_board.fen() not in excl and 8 <= b.pc_board.fullmove_number <= 30
            and not b.pc_board.is_game_over()]
    ev = sf.score_jobs([(b.pc_board.fen(), None) for b in cand[:900]], depth=12, workers=SFW, threads=SFT)
    keep = [b for b in cand[:900] if abs(ev[(b.pc_board.fen(), None)]) <= 80][:N_START]
    assert len(keep) == N_START, len(keep)
    pd.to_pickle(keep, f)
    return keep


def play(model, start_boards):
    """Two games per start: in game 2i the gate moves first (it plays the side to move), in 2i+1 the policy does."""
    games = []
    for i, b in enumerate(start_boards):
        for g_first in (True, False):
            games.append({"start": i, "gate_side": b.pc_board.turn if g_first else not b.pc_board.turn,
                          "board": b.copy(history=8), "cb": chess.Board(b.pc_board.fen()), "plies": 0, "result": None, "how": None, "changed": 0, "gate_moves": 0})
    t0 = time.time(); step = 0
    while True:
        step += 1
        act = [g for g in games if g["result"] is None]
        if not act:
            break
        rows, _ = R2.analyse(model, [g["board"] for g in act])
        for g, r in zip(act, rows):
            gate_to_move = g["board"].pc_board.turn == g["gate_side"]
            if gate_to_move:
                k = rule_move_idx(r["q"], PRIMARY); g["gate_moves"] += 1; g["changed"] += int(k != 0)
            else:
                k = 0
            g["board"].push_uci(r["cands"][k]); g["cb"].push_uci(r["cands"][k]); g["plies"] += 1
            pb = g["cb"]   # clean board for game-end rules (LeelaBoard copies have a partial move stack)
            if pb.is_game_over(claim_draw=True):
                o = pb.outcome(claim_draw=True)
                g["how"] = o.termination.name.lower()
                g["result"] = 0.5 if o.winner is None else float(o.winner == g["gate_side"])
            elif g["plies"] >= MAX_PLY:
                g["result"] = "adjudicate"
        done = sum(g["result"] is not None for g in games)
        if step % 20 == 0 or done == len(games):
            print(f"    active {len(act)}, done {done}/{len(games)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    adj = [g for g in games if g["result"] == "adjudicate"]
    if adj:
        ev = sf.score_jobs([(g["board"].pc_board.fen(), None) for g in adj], depth=14, workers=SFW, threads=SFT)
        for g in adj:
            s = ev[(g["board"].pc_board.fen(), None)]          # side to move's view
            pb = g["board"].pc_board
            win_side = pb.turn if s > 200 else (not pb.turn if s < -200 else None)
            g["result"] = 0.5 if win_side is None else float(win_side == g["gate_side"])
            g["how"] = f"adjudicated ({s:+d} cp)"
    return pd.DataFrame([{k: v for k, v in g.items() if k not in ("board", "cb")} | {"final_fen": g["board"].pc_board.fen()}
                         for g in games])


def elo(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / s - 1)


def main():
    t00 = time.time()
    sb = starts()
    print(f"{len(sb)} starts ({(time.time() - t00) / 60:.1f} min)", flush=True)
    rng = np.random.default_rng(0); rows = []
    for net, path in NETS.items():
        f = OUT / f"{net}_games.csv"
        if not f.exists():
            onnx = C4.convert(path) if str(path).endswith(".pb.gz") else path
            model, *_ = C4.load(onnx)
            t0 = time.time()
            G = play(model, sb); G.to_csv(f, index=False)
            del model; torch.cuda.empty_cache()
            print(f"{net}: {len(G)} games in {(time.time() - t0) / 60:.1f} min", flush=True)
        G = pd.read_csv(f)
        per_start = G.groupby("start").result.mean().values
        boots = [per_start[rng.integers(0, len(per_start), len(per_start))].mean() for _ in range(2000)]
        sc = G.result.mean(); lo, hi = np.percentile(boots, [2.5, 97.5])
        r = dict(net=net, games=len(G), gate_wins=int((G.result == 1).sum()), draws=int((G.result == 0.5).sum()),
                 gate_losses=int((G.result == 0).sum()), score=sc, score_lo=lo, score_hi=hi,
                 elo=elo(sc), elo_lo=elo(lo), elo_hi=elo(hi),
                 gate_moves_changed=G.changed.sum() / G.gate_moves.sum(), mean_plies=G.plies.mean(),
                 adjudicated=G.how.str.startswith("adjudicated").mean())
        rows.append(r); print(r, flush=True)
    pd.DataFrame(rows).to_csv(D6 / "results" / "d6_4_elo.csv", index=False)
    print(f"done {(time.time() - t00) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
