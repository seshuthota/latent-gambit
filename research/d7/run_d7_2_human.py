"""D7.2: is the brake human-like?  Does it press hardest on puzzles that people find hard?

Puzzles: the 10k set and the D5 fresh set (first solution move only), with Lichess metadata (Rating,
RatingDeviation, NbPlays, Popularity, Themes) joined from unfiltered_puzzles.pkl.
Per network (lc0-original, t82-swa-7464000), on CPU (the GPU is busy with D7.1 and shared):
  logp_on    log-probability of the solution move (softmax over legal moves) with the brake on
  logp_off   the same with the top-30 brake units zeroed
  logp_lens  the penultimate-layer lens (D4 loader)
  pressure = logp_off - logp_on   (how much the brake pushes the solution down)
Labels (first move; a mating alternative counts as correct, as in D6.6):
  solved         final top-1 correct
  brake_forgot   final wrong, brake-off right
  lens_forgot    final wrong, penultimate lens right (Sandmann-style FM)
  other_fail     final wrong and brake-off wrong
Maia 1100/1500/1900 (lc0 eigen backend, CPU, 1 node, VerboseMoveStats): P(solution move) and top-1.

Writes results/d7_2_positions.pkl.  Analysis: analyze_d7_2.py.
Threads: torch 6, Maia 1 lc0 thread.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch

D7 = Path(__file__).resolve().parent
sys.path.insert(0, str(D7.parent / "d6"))
sys.path.insert(0, str(D7))
import run_d6_2 as R2  # noqa: E402
from run_d6_2 import C4, E  # noqa: E402
from run_exp4 import to_uci  # noqa: E402
import brake_net as BN  # noqa: E402

torch.set_num_threads(6)
E.DEV = "cpu"
OUT = D7 / "results"
LC0 = D7.parent / "d4/vendor/lc0/build/cuda/lc0"
MAIA = {r: D7 / f"nets/maia/maia-{r}.pb.gz" for r in (1100, 1500, 1900)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def puzzles():
    ten = pd.read_csv(E.LLL / "data/puzzles.csv")
    d5 = pd.read_pickle(D7.parent / "d5/results/d5_4_eval.pkl")
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]] \
        .drop_duplicates("PuzzleId").set_index("PuzzleId")
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    fresh = d5[d5.set == "fresh"].id.tolist()
    rows = [("ten", p.PuzzleId, p.PGN, p.Moves) for p in ten.itertuples()]
    rows += [("fresh", i, pgn[i], pool.loc[i, "Moves"]) for i in fresh]
    P = pd.DataFrame(rows, columns=["set", "id", "pgn", "moves"])
    meta = pd.read_pickle(E.LLL / "unfiltered_puzzles.pkl")[
        ["PuzzleId", "Rating", "RatingDeviation", "NbPlays", "Popularity", "Themes"]].drop_duplicates("PuzzleId")
    P = P.merge(meta, left_on="id", right_on="PuzzleId", how="left").drop(columns="PuzzleId")
    P["n_moves"] = P.moves.str.split().str.len() // 2
    return P


def sol_logp(boards, lg, legal, sols):
    """Log-prob of the solution (or any mating) move among legal moves, and top-1 correctness."""
    lp = torch.log_softmax(lg, 1)
    out_lp, ok = [], []
    for i, (b, s) in enumerate(zip(boards, sols)):
        idx = legal[i][legal[i] >= 0]
        ucis = [to_uci(b, int(j)) for j in idx]
        good = []
        for j, u in zip(idx, ucis):
            if u == s:
                good.append(int(j)); continue
        out_lp.append(float(torch.logsumexp(lp[i, good], 0)) if good else float("-inf"))
        top = to_uci(b, int(lg[i].argmax()))
        if top == s:
            ok.append(True)
        else:
            c = b.copy(history=8); c.push_uci(top); ok.append(c.pc_board.is_checkmate())
    return np.array(out_lp), np.array(ok)


def net_measures(P, boards, sols):
    for net, (pb, _) in BN.SRC.items():
        log(f"{net}: forward passes on CPU")
        onnx = E.LLL / "lc0-original.onnx" if net == "lc0-original" else C4.convert(pb)
        model, arch, L, mod14, _ = C4.load(onnx)
        x, legal = E.rows(model, boards)
        on = E.masked(E.logits(model, x, bs=64), legal)
        lens = E.masked(E.logits(model, x, bs=64, lens_from=L - 1, arch=arch, L=L), legal)
        with E.Off(mod14, BN.brake_units(net)):
            off = E.masked(E.logits(model, x, bs=64), legal)
        for tag, lg in [("on", on), ("off", off), ("lens", lens)]:
            lp, ok = sol_logp(boards, lg, legal, sols)
            P[f"{net}:logp_{tag}"], P[f"{net}:ok_{tag}"] = lp, ok
        del model; log(f"{net}: done")
    return P


def maia_measures(P, hist_boards):
    for r, pb in MAIA.items():
        log(f"maia-{r}")
        p = subprocess.Popen([str(LC0), f"--weights={pb}", "--backend=eigen", "--threads=1",
                              "--verbose-move-stats", "--smart-pruning-factor=0"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        def send(s): p.stdin.write(s + "\n")
        send("uci"); send("isready")
        while p.stdout.readline().strip() != "readyok":
            pass
        psol, top = [], []
        for b, s in zip(hist_boards, P.sol):
            send("ucinewgame")
            send("position startpos moves " + " ".join(m.uci() for m in b.move_stack))
            send("go nodes 1")
            pol = {}
            while True:
                line = p.stdout.readline()
                m = re.match(r"info string (\S+)\s.*\(P:\s*([\d.]+)%\)", line)
                if m and m.group(1) != "node":
                    pol[m.group(1)] = float(m.group(2)) / 100
                if line.startswith("bestmove"):
                    best = line.split()[1]; break
            good = [u for u in pol if u == s]
            psol.append(sum(pol[u] for u in good) if good else 0.0)
            if best == s:
                top.append(True)
            else:
                c = b.copy(); c.push_uci(best); top.append(c.is_checkmate())
        send("quit"); p.wait()
        P[f"maia{r}:p_sol"], P[f"maia{r}:ok"] = psol, top
    return P


def main():
    t0 = time.time()
    P = puzzles()
    if len(sys.argv) > 1:   # smoke test: python run_d7_2_human.py N  (writes to the scratch name)
        P = P.groupby("set").head(int(sys.argv[1])).reset_index(drop=True)
        globals()["OUT"] = Path("/tmp/claude-1000/s/285761987015/scratchpad")
    from leela_interp import LeelaBoard
    import chess.pgn, io
    boards, hist = [], []
    for p in P.itertuples():
        mv = p.moves.split()
        b = LeelaBoard.from_pgn(p.pgn); b.push_uci(mv[0]); boards.append(b)
        g = chess.pgn.read_game(io.StringIO(p.pgn)).end().board(); g.push_uci(mv[0]); hist.append(g)
    P["sol"] = [m.split()[1] for m in P.moves]
    P["n_legal"] = [g.legal_moves.count() for g in hist]
    log(f"{len(P)} puzzles")
    P = maia_measures(P, hist)
    P.drop(columns=["pgn"]).to_pickle(OUT / "d7_2_positions.pkl")
    P = net_measures(P, boards, P.sol.tolist())
    P.drop(columns=["pgn"]).to_pickle(OUT / "d7_2_positions.pkl")
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
