"""D4.6 gate: is Lc0 run 3 (test90, BT4 15x1024, #900000-#900434) a from-scratch run?

#900000 is a pretrained net (6.15M steps); the Elo column then drops to about -4,100 by #900015. If the
later nets are re-initialised, their weights are uncorrelated with #900000's; if the run collapsed and
recovered, they stay correlated. Also checks that the nets convert and load with the D4 tooling, and
measures first-move solve, penultimate-lens solve and the A1 group size (nA) on 2,000 hard-pool puzzles.

Usage: python run_d4_6_gate.py 900000 900015 900434 ...   -> results/d4_6/gate.csv
"""
import sys, time

import numpy as np
import onnx
import pandas as pd
import torch
from onnx import numpy_helper

import d4_common as C
from d4_common import E
from leela_interp import LeelaBoard

OUT = C.D4 / "results" / "d4_6"
REF = 900000


def weights(onnx_path):
    g = onnx.load(str(onnx_path), load_external_data=False).graph
    return {i.name: numpy_helper.to_array(i).astype(np.float32).ravel() for i in g.initializer if i.dims and np.prod(i.dims) >= 4096}


def puzzles(n=2000):
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pz = pool.sample(n=n, random_state=0)
    boards, T = [], []
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); mv = p.Moves.split()
        b.push_uci(mv[0]); boards.append(b); T.append(b.batch_uci2idx([mv[1]])[0])
    return boards, torch.tensor(T)


@torch.no_grad()
def solve(path, boards, T):
    m, arch, L, mod, hid = C.load(path)
    x, legal = E.rows(m, [b.copy() for b in boards])
    full, pen = [], []
    for s in range(0, len(x), 500):
        full.append(E.masked(E.logits(m, x[s:s+500], bs=64), legal[s:s+500]))
        pen.append(E.masked(E.logits(m, x[s:s+500], bs=64, lens_from=L - 1, arch=arch, L=L), legal[s:s+500]))
    tf, tp = torch.cat(full).argmax(1), torch.cat(pen).argmax(1)
    nleg = (legal >= 0).sum(1).float()
    del m; torch.cuda.empty_cache()
    return dict(arch=arch, L=L, hidden=hid, solve1=(tf == T).float().mean().item(), solve_pen=(tp == T).float().mean().item(),
                nA=int(((tp == T) & (tf != T)).sum()), chance=float((1 / nleg).mean()))


def main(nums):
    OUT.mkdir(parents=True, exist_ok=True)
    boards, T = puzzles()
    ref_w = None
    rows = []
    for n in [REF] + [n for n in nums if n != REF]:
        t0 = time.time()
        p = C.convert(C.NETS / "run3" / f"{n}.pb.gz", C.NETS / f"run3_{n}.onnx")
        w = weights(p)
        if ref_w is None:
            ref_w = w
        common = [k for k in w if k in ref_w and w[k].shape == ref_w[k].shape]
        cors = [np.corrcoef(w[k], ref_w[k])[0, 1] for k in common]
        enc = [c for k, c in zip(common, cors) if "encoder" in k]
        r = {"number": n, "n_tensors": len(common), "w_corr_median": float(np.median(cors)), "w_corr_encoder_min": float(np.min(enc)),
             "w_norm_ratio": float(np.median([np.linalg.norm(w[k]) / np.linalg.norm(ref_w[k]) for k in common]))}
        r |= solve(p, boards, T)
        print(r, f"({time.time() - t0:.0f}s)", flush=True)
        rows.append(r)
        pd.DataFrame(rows).to_csv(OUT / "gate.csv", index=False)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
