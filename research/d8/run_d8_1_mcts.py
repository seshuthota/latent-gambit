"""D8.1: is Table 9's "MCTS at N nodes" really N network evaluations?

Reviewers of v1.7 flagged an anomaly in D7.3 part S: 2 nodes add 13 points over the 1-node policy, then 2/4/6/8 nodes
plateau. D7.1/D7.3 ran Lc0 with --minibatch-size=32 and the default --max-prefetch=32 and out-of-order eval, so one
gathered batch may overshoot the node limit and prefetch performs evaluations that are not counted as nodes.

Same 1,500 Fresh puzzles and the same unedited networks as D7.3 part S, same per-step protocol (fresh tree per
solution step, full game history, node levels grown incrementally on one tree). Two engine configurations:
  default  the D7.3 settings (minibatch 32, prefetch 32 default, out-of-order eval default)  -> reproduces Table 9
  strict   --minibatch-size=1 --max-prefetch=0 --no-out-of-order-eval                       -> one evaluation per node
Node levels 1, 2, 3, 4, 6, 8, 16. For every search we log Lc0's own final `info nodes` (tree size reported by the
engine) next to the move, so the budget actually used is visible.

Outputs: results/d8_1_<net>_<cfg>.csv (set, id, step, nodes, sol, move, info_nodes); resumable.
    nohup ../../leela-logit-lens/.venv/bin/python run_d8_1_mcts.py > logs/d8_1.log 2>&1 &
"""
import sys
import time
from pathlib import Path

import chess
import chess.engine
import pandas as pd

D8 = Path(__file__).resolve().parent
sys.path.insert(0, str(D8.parent / "d7"))
import run_d7_1_search as S1  # noqa: E402

OUT = D8 / "results"; OUT.mkdir(parents=True, exist_ok=True)
LEVELS = [1, 2, 3, 4, 6, 8, 16]
BASE = ["--backend=cuda-fp16", "--backend-opts=max_batch=64", "--threads=1", "--smart-pruning-factor=0"]
CFG = {"default": BASE + ["--minibatch-size=32"],
       "strict": BASE + ["--minibatch-size=1", "--max-prefetch=0", "--no-out-of-order-eval"]}
log = S1.log


def fresh1500(net):
    d = pd.read_csv(S1.OUT / f"a2_{net}_subset.csv")
    return {i for s, i, r in d[["set", "id", "random"]].itertuples(index=False, name=None) if r and s == "fresh"}


def run(net, pb, cfg, P):
    f = OUT / f"d8_1_{net}_{cfg}.csv"
    done = set(pd.read_csv(f).id) if f.exists() else set()
    eng = chess.engine.SimpleEngine.popen_uci([str(S1.LC0), f"--weights={pb}", *CFG[cfg]])
    buf, t0, n = [], time.time(), 0
    try:
        for p in P.itertuples():
            if p.id in done:
                continue
            for k, (b, sol) in enumerate(S1.steps(p.pgn, p.moves)):
                key = object()
                for nd in LEVELS:
                    r = eng.play(b, chess.engine.Limit(nodes=nd), game=key, info=chess.engine.INFO_BASIC)
                    buf.append((p.set, p.id, k, nd, sol, r.move.uci() if r.move else "", r.info.get("nodes", -1)))
            n += 1
            if n % 100 == 0:
                pd.DataFrame(buf, columns=["set", "id", "step", "nodes", "sol", "move", "info_nodes"]).to_csv(
                    f, mode="a", header=not f.exists(), index=False); buf = []
                log(f"  {f.name}: {n} puzzles, {time.time() - t0:.0f}s")
    finally:
        if buf:
            pd.DataFrame(buf, columns=["set", "id", "step", "nodes", "sol", "move", "info_nodes"]).to_csv(
                f, mode="a", header=not f.exists(), index=False)
        eng.quit()


def main():
    P = S1.puzzle_sets()
    for net, var in S1.NETS.items():
        ids = fresh1500(net)
        Q = P[(P.set == "fresh") & P.id.isin(ids)]
        for cfg in CFG:
            S1.wait_gpu(2048)
            log(f"D8.1 {net} {cfg}: {len(Q)} puzzles at {LEVELS}")
            run(net, var["orig"], cfg, Q)
    log("done")


if __name__ == "__main__":
    main()
