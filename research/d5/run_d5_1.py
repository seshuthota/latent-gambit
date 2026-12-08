"""D5.1: policy-vs-value disagreement census.

50,000 positions: 20,000 CCRL (sample_unique_positions seed 11), 20,000 human-game positions (D2 sampler,
seed 1), 10,000 hard-pool puzzles (board after the setup move; excluding the 10k set; random_state 2).
Per position: P = policy top-1; V = value-best of the policy top-5 (one-move value check, q = W-L for the
mover after the move); disagree = P != V. Also brake on P, logp/q of P and V, and residual features
(encoder{5,9,12,13,14}/ln2 at P's target token and square-averaged) for D5.3.
Disagreements are scored with Stockfish depth 16 (both P and V); winner: |cp(V) - cp(P)| > 30, else tie.
Outputs results/d5_census.pkl, d5_resid_tok.pt, d5_resid_avg.pt (rows aligned with the census)
"""
import random, time
import numpy as np
import pandas as pd
import torch

import d5_common as C
from d5_common import E, LeelaBoard, C2
from leela_logit_lens.tools.sample_positions import sample_unique_positions
import sf


def positions():
    random.seed(11)
    db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=20000, seed=11)
    out = [("ccrl", f"c{i}", b) for i, b in enumerate(db[:20000])]
    out += [("human", f"{pid}:{ply}", b) for pid, ply, b, _ in C2.human_positions(20000, seed=1)]
    ten = set(pd.read_csv(E.LLL / "data/puzzles.csv").PuzzleId)
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pz = pool[~pool.PuzzleId.isin(ten)].sample(n=10000, random_state=2)
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); mv = p.Moves.split(); b.push_uci(mv[0])
        out.append(("puzzle", p.PuzzleId, b))
    return out


def main():
    t0 = time.time()
    out = C.RES / "d5_census.pkl"
    if not out.exists():
        P = positions()
        print(f"{len(P)} positions ({(time.time() - t0) / 60:.1f} min)", flush=True)
        model, arch, L, mod, hid = C2.load_d1_net()
        df, rt, ra = C.analyse(model, mod, [b for _, _, b in P], C2.d1_brake())
        df.insert(0, "src", [s for s, _, _ in P]); df.insert(1, "id", [i for _, i, _ in P])
        sols = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                          pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")]).set_index("PuzzleId").Moves
        df["solution"] = [sols[i].split()[1] if s == "puzzle" else None for s, i in zip(df.src, df.id)]
        torch.save(rt, C.RES / "d5_resid_tok.pt"); torch.save(ra, C.RES / "d5_resid_avg.pt")
        df.to_pickle(C.RES / "d5_census_net.pkl")
        del model; torch.cuda.empty_cache()
        print(f"network pass done ({(time.time() - t0) / 60:.1f} min)", flush=True)
        df["disagree"] = (df.P != df.V).astype(int)
        dis = df[df.disagree == 1]
        jobs = sorted({(r.fen, r.P) for r in dis.itertuples()} | {(r.fen, r.V) for r in dis.itertuples()})
        sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
        df["sf_P"] = [sc.get((r.fen, r.P), np.nan) if r.disagree else np.nan for r in df.itertuples()]
        df["sf_V"] = [sc.get((r.fen, r.V), np.nan) if r.disagree else np.nan for r in df.itertuples()]
        d = df.sf_V - df.sf_P
        df["winner"] = np.where(df.disagree == 0, "agree", np.where(d > 30, "value", np.where(d < -30, "policy", "tie")))
        df["cp_stake"] = d
        df.to_pickle(out)
    df = pd.read_pickle(out)
    s = df.groupby("src").agg(n=("disagree", "size"), disagree=("disagree", "mean"))
    w = df[df.disagree == 1].groupby(["src", "winner"]).size().unstack(fill_value=0)
    print(s.join(w).to_string())
    if "solution" in df:
        pz = df[df.src == "puzzle"]
        print("puzzle first-move: P correct %.3f, V correct %.3f" % ((pz.P == pz.solution).mean(), (pz.V == pz.solution).mean()))
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
