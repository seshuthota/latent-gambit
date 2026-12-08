"""D3.1: shared last-FFN activation dataset for the five D1 networks.

Positions (20,000, fixed): 10,000 CCRL (sample_unique_positions seed 0), 5,000 human-game positions
(D2 sampler, seed 0), 5,000 hard-pool puzzles (board after the setup move, seed 0).
Per network, last-FFN hidden activations (post-activation, what dense2 reads):
  results/acts_<net>.pt : float16 (n_tok, 1024) on a fixed 20% sample of (position, square) tokens
  results/possum_<net>.pt : float32 (20000, 1024) square-summed activations
Token squares are the side-to-move-frame token indices of leela_interp (same make_inputs for every net),
so a token means the same square in all networks.
Also saves results/d3_positions.pkl (source, fen, id) and results/d3_tokens.pt (pos, tok).
"""
import random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D3 = Path(__file__).resolve().parent
ROOT = D3.parents[1]
sys.path.insert(0, str(ROOT / "research" / "d2"))
import d2_common as C2  # noqa: E402  (also wires d1 + d4 helpers)
from d2_common import E, LeelaBoard  # noqa: E402
import d4_common as C4  # noqa: E402
from leela_logit_lens.tools.sample_positions import sample_unique_positions  # noqa: E402

RES = D3 / "results"; RES.mkdir(exist_ok=True)
NETS = ["lc0-original", "BT3-768x15x24h", "t3-512x15x16h", "t1-512x15x8h", "t1-256x10"]
SHORT = {"lc0-original": "T82", "BT3-768x15x24h": "BT3", "t3-512x15x16h": "T3", "t1-512x15x8h": "T1-512", "t1-256x10": "T1-256"}


def positions():
    """Deterministic list of (source, id, LeelaBoard)."""
    random.seed(0)
    db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=10000, seed=0)
    out = [("ccrl", i, b) for i, b in enumerate(db[:10000])]
    out += [("human", f"{pid}:{ply}", b) for pid, ply, b, _ in C2.human_positions(5000, seed=0)]
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pz = pool.sample(n=5000, random_state=0)
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); b.push_uci(p.Moves.split()[0]); out.append(("puzzle", p.PuzzleId, b))
    return out


def tokens(n_pos, frac=0.2, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = int(round(64 * frac))   # 13 squares per position = 20.3%
    sq = torch.stack([torch.randperm(64, generator=g)[:k] for _ in range(n_pos)])
    return sq


def main():
    t0 = time.time()
    P = positions()
    boards = [b for _, _, b in P]
    pd.DataFrame({"src": [s for s, _, _ in P], "id": [str(i) for _, i, _ in P],
                  "fen": [b.pc_board.fen() for b in boards]}).to_pickle(RES / "d3_positions.pkl")
    sq = tokens(len(boards))
    torch.save(sq, RES / "d3_tokens.pt")
    print(f"{len(boards)} positions ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for net in NETS:
        if (RES / f"acts_{net}.pt").exists():
            continue
        model, arch, L, mod, hid = C4.load(E.LLL / f"{net}.onnx")
        acts, sums = [], []
        for s in range(0, len(boards), 500):
            x, _ = E.rows(model, boards[s:s + 500])
            a = E.hidden_acts(model, mod, x, bs=64)                         # (n, 64, 1024) fp32 cpu
            sums.append(a.sum(1))
            acts.append(torch.gather(a, 1, sq[s:s + 500, :, None].expand(-1, -1, a.shape[-1])).half())
        torch.save(torch.cat(acts).reshape(-1, acts[0].shape[-1]), RES / f"acts_{net}.pt")
        torch.save(torch.cat(sums), RES / f"possum_{net}.pt")
        del model; torch.cuda.empty_cache()
        print(f"{net}: {hid} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
