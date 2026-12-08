"""D2 shared helpers: the D1 network (lc0-original, D1 brake), human-game position sampler, Stockfish
depth profile. Imports D1 code, never edits it."""
import io, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd
import torch

D2 = Path(__file__).resolve().parent
ROOT = D2.parents[1]
sys.path.insert(0, str(ROOT / "research" / "d1"))
sys.path.insert(0, str(ROOT / "research" / "d4"))

import d4_common as C4  # noqa: E402  (installs the LN-bias-safe lens hooks; harmless for lc0-original)
from d4_common import E  # noqa: E402
from leela_interp import LeelaBoard  # noqa: E402

LLL = E.LLL
D1R = ROOT / "research" / "d1" / "results"
RES = D2 / "results"
RES.mkdir(exist_ok=True)


def d1_brake():
    """The D1 T82 brake: top-30 FFN14 units of Exp 2 (the set Exp 31 used)."""
    return torch.load(D1R / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()


def load_d1_net():
    return C4.load(LLL / "lc0-original.onnx")


def puzzles():
    """The 44,026 puzzles that have a game history, with Lichess metadata."""
    h = pd.read_csv(LLL / "data/puzzle_histories.csv")
    u = pd.read_pickle(LLL / "unfiltered_puzzles.pkl")[["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation",
                                                        "Popularity", "NbPlays", "Themes"]]
    return h.merge(u, on="PuzzleId").reset_index(drop=True)


def game_ucis(pgn):
    g = chess.pgn.read_game(io.StringIO(pgn))
    return [m.uci() for m in g.mainline_moves()]


def human_positions(n=30000, seed=0, min_ply=10, skip_last=5, per_game=1, short=40):
    """Positions from the 44k human games (PGN up to the puzzle position), ply >= min_ply, excluding the
    final position and the `skip_last` plies before it. One random position per game; if that gives
    fewer than n, top up with a second position from some games. Seeded.
    Returns a list of (PuzzleId, ply, LeelaBoard with history, uci of the move the human played)."""
    h = pd.read_csv(LLL / "data/puzzle_histories.csv")
    rng = random.Random(seed)
    order = list(range(len(h))); rng.shuffle(order)
    out, second = [], []
    for i in order:
        ucis = game_ucis(h.PGN[i])
        hi = len(ucis) - skip_last - 1            # last allowed ply index (position before move ucis[ply])
        if hi < min_ply:
            continue
        plies = rng.sample(range(min_ply, hi + 1), min(2, hi + 1 - min_ply))
        out.append((h.PuzzleId[i], plies[0], ucis))
        if len(plies) > 1:
            second.append((h.PuzzleId[i], plies[1], ucis))
    out = out + second[: max(0, n - len(out))]
    out = out[:n]
    res = []
    for pid, ply, ucis in out:
        b = LeelaBoard()
        for u in ucis[:ply]:
            b.push_uci(u)
        res.append((pid, ply, b, ucis[ply]))
    return res


def sf_profile(fens_moves, depth=16, workers=7, threads=2):
    """Per (fen, target uci): Stockfish multipv=2 iterative deepening to `depth`.
    Returns dict fen -> {first_depth_T, stable_depth_T, best_d, s1, s2, mv2} where first_depth_T is the
    smallest depth whose best move is T, stable_depth_T the smallest d such that best == T at every
    depth >= d (np.nan if never), s1/s2 the depth-`depth` scores (cp, mover's view) of the top two."""
    local, engines, out = threading.local(), [], {}
    sfbin = str(LLL / "Stockfish/src/stockfish")

    def one(job):
        fen, T = job
        if not hasattr(local, "eng"):
            local.eng = chess.engine.SimpleEngine.popen_uci(sfbin)
            local.eng.configure({"Threads": threads, "Hash": 128})
            engines.append(local.eng)
        b = chess.Board(fen)
        best = {}
        last = {}
        with local.eng.analysis(b, chess.engine.Limit(depth=depth), multipv=2) as an:
            for info in an:
                if "pv" not in info or "depth" not in info:
                    continue
                k = info.get("multipv", 1)
                if k == 1:
                    best[info["depth"]] = info["pv"][0].uci()
                last[k] = info
        ds = sorted(best)
        hits = [d for d in ds if best[d] == T]
        stable = np.nan
        for d in ds:
            if all(best[e] == T for e in ds if e >= d):
                stable = d; break
        sc = lambda k: last[k]["score"].pov(b.turn).score(mate_score=10000) if k in last else np.nan
        return job, {"first_depth_T": hits[0] if hits else np.nan, "stable_depth_T": stable,
                     "sf_best": best[ds[-1]] if ds else None, "s1": sc(1), "s2": sc(2),
                     "mv2": last[2]["pv"][0].uci() if 2 in last else None}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, (job, r) in enumerate(ex.map(one, fens_moves)):
            out[job] = r
            if (k + 1) % 2000 == 0:
                print(f"    sf_profile {k + 1}/{len(fens_moves)} ({time.time() - t0:.0f}s)", flush=True)
    for e in engines:
        e.quit()
    return out
