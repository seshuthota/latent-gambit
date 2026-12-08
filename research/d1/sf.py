"""Parallel Stockfish scoring of (fen, move) jobs. move=None -> best-move eval. Scores in cp from the
mover's view (mate = +-10000). Always builds a fresh chess.Board(fen): LeelaBoard copies keep a move
stack that python-chess would replay."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

from common import LLL


def score_jobs(jobs, depth=16, workers=7, threads=2):
    local, engines, out = threading.local(), [], {}

    def one(job):
        if not hasattr(local, "eng"):
            local.eng = chess.engine.SimpleEngine.popen_uci(str(LLL / "Stockfish/src/stockfish"))
            local.eng.configure({"Threads": threads, "Hash": 256})
            engines.append(local.eng)
        fen, move = job
        b = chess.Board(fen)
        kw = {"root_moves": [chess.Move.from_uci(move)]} if move else {}
        info = local.eng.analyse(b, chess.engine.Limit(depth=depth), **kw)
        return job, info["score"].pov(b.turn).score(mate_score=10000)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for job, s in ex.map(one, sorted(set(jobs), key=lambda j: (j[0], j[1] or ""))):
            out[job] = s
    for e in engines:
        e.quit()
    print(f"    stockfish: {len(out)} evals in {time.time() - t0:.0f}s", flush=True)
    return out
