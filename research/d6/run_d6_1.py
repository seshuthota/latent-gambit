"""D6.1: is the brake an unsoundness detector, or only a *shallow*-unsoundness detector?

Candidates: D1 Exp 31b sacrifice candidates (research/d1/results/exp31b_moves.csv; D1 net, D1 brake). For each
candidate (fen, uci) Stockfish is run to depth 20 twice, recording the score at every completed depth 1..20:
  root: best move (no restriction)       -> best_d
  move: root_moves=[uci]                 -> move_d
cp_loss_d = best_d - move_d (mover's view, mate = +-10000), works_d = cp_loss_d <= 50 (D1's threshold).

Judgement depth J (main measure): the smallest d such that works_d' equals the D1 label (depth 16) for every
d' in [d, 16]. J = 1 means even a 1-ply search gets it right; J = 12 means the verdict only settles at depth 12.
Robustness: label at depth 20 vs D1's depth-16 label (flip rate), and J relative to the depth-20 label.

Output: results/d6_1_depths.csv (one row per candidate, scores per depth)
Usage: python run_d6_1.py            (resumable: caches per-job results in results/d6_1_cache.jsonl)
"""
import json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess
import chess.engine
import numpy as np
import pandas as pd

D6 = Path(__file__).resolve().parent
ROOT = D6.parents[1]
LLL = ROOT / "leela-logit-lens"
RES = D6 / "results"; RES.mkdir(exist_ok=True)
CACHE = RES / "d6_1_cache.jsonl"
DMAX = 20


def per_depth(eng, fen, move):
    b = chess.Board(fen)
    kw = {"root_moves": [chess.Move.from_uci(move)]} if move else {}
    sc = {}
    with eng.analysis(b, chess.engine.Limit(depth=DMAX), **kw) as an:
        for info in an:
            if "depth" in info and "score" in info and "pv" in info and not info.get("lowerbound") and not info.get("upperbound"):
                sc[int(info["depth"])] = info["score"].pov(b.turn).score(mate_score=10000)
    # depths with only bound scores: carry the previous exact score
    out, last = [], None
    for d in range(1, DMAX + 1):
        last = sc.get(d, last)
        out.append(last)
    return out


def main():
    d = pd.read_csv(ROOT / "research/d1/results/exp31b_moves.csv")
    jobs = sorted({(f, None) for f in d.fen} | {(f, u) for f, u in zip(d.fen, d.uci)}, key=lambda j: (j[0], j[1] or ""))
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            r = json.loads(line); done[(r["fen"], r["move"])] = r["scores"]
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} jobs, {len(done)} cached, {len(todo)} to run", flush=True)
    local, engines, lock = threading.local(), [], threading.Lock()
    t0 = time.time(); n = [0]

    def one(job):
        if not hasattr(local, "eng"):
            local.eng = chess.engine.SimpleEngine.popen_uci(str(LLL / "Stockfish/src/stockfish"))
            local.eng.configure({"Threads": 2, "Hash": 256})
            engines.append(local.eng)
        s = per_depth(local.eng, *job)
        with lock:
            with CACHE.open("a") as f:
                f.write(json.dumps({"fen": job[0], "move": job[1], "scores": s}) + "\n")
            done[job] = s; n[0] += 1
            if n[0] % 250 == 0:
                el = time.time() - t0
                print(f"  {n[0]}/{len(todo)}  {el / 60:.1f} min  eta {el / n[0] * (len(todo) - n[0]) / 60:.0f} min", flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(one, todo))
    for e in engines:
        e.quit()

    best = np.array([done[(f, None)] for f in d.fen], dtype=float)
    mv = np.array([done[(f, u)] for f, u in zip(d.fen, d.uci)], dtype=float)
    loss = best - mv                                            # (n, 20), depth 1..20
    works = loss <= 50
    lab16, lab20 = d.works.values.astype(bool), works[:, DMAX - 1]

    def jdepth(lab, upto):
        J = np.full(len(d), upto, dtype=int)
        for i in range(len(d)):
            ok = works[i, :upto] == lab[i]
            # smallest d with ok[d-1:upto] all True
            bad = np.flatnonzero(~ok)
            J[i] = 1 if len(bad) == 0 else bad[-1] + 2
        return J
    out = d[["src", "pos", "uci", "fen", "is_solution", "lp_clean", "lp_off", "brake", "cp_loss", "works"]].copy()
    out["sf16_cp_loss_mine"] = loss[:, 15]; out["works16_mine"] = works[:, 15].astype(int); out["works20"] = lab20.astype(int)
    out["J"] = jdepth(lab16, 16); out["J20"] = jdepth(lab20, DMAX)
    for k in range(DMAX):
        out[f"loss_d{k + 1}"] = loss[:, k]
    v = pd.read_csv(ROOT / "research/d4/results/d4_2/lc0-original_d1brake.csv")   # same rows, raw-probability value
    assert (v.uci.values == out.uci.values).all()
    out["vq"] = v.vq.values
    out.to_csv(RES / "d6_1_depths.csv", index=False)
    print(f"agreement of my depth-16 label with D1's: {(out.works16_mine == out.works).mean():.4f}; "
          f"depth-20 flips vs D1 label: {(out.works20 != out.works).mean():.4f}", flush=True)
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
