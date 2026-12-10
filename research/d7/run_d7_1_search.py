"""D7.1: does search recover what the brake forgets?  Real Lc0 (0.33-dev, CUDA fp16) on edited weights.

Networks (brake_net.py; weight edit verified against the hooked model, max logit error < 2e-3):
  orig      the unedited network
  brakeoff  the top-30 FFN14 brake units zeroed (column of the second FFN matrix)
  rand30s0  30 units drawn outside the top-100 ranking zeroed (control)
for lc0-original and t82-swa-7464000.

Part A, puzzles (exact-match solution moves, as in D6):
  A1  1 node (= policy argmax) on every puzzle of the 10k set and the D5 fresh set.
  A2  16, 64, 256, 1024 nodes on: a fixed random 1000 of the 10k set (unbiased rates), all fresh puzzles
      (capped at 1500, fixed sample), and every puzzle that any of the three variants fails at 1 node.
      Node levels grow incrementally on one tree per position (lc0 counts reused visits; checked).
  Each step of the solution line is searched from a fresh tree (ucinewgame), with the full game history.
Part B, matches: variant vs orig of the same network, same node budget on both sides.
  200 balanced CCRL starts (Stockfish d12 |eval| <= 80 cp, fullmove 8-30, full game history), colours swapped:
  400 games per pairing.  Game-end rules as D6.4 (claim_draw); 200-ply adjudication by Stockfish d14 (>200 cp).
  Pairings: brakeoff at 1, 32, 256 nodes; rand30s0 at 1 node and (first 100 starts, 200 games) 256 nodes.

Engine: --threads=1 (deterministic), --minibatch-size=32, max_batch=64 (about 1.2 GB GPU per engine),
--smart-pruning-factor=0 (node budgets are exact).  Waits for >= 2 GB (puzzles) / 3 GB (matches) free GPU memory.
Stockfish 4 workers x 2 threads.  Outputs are written per unit of work so a restart resumes.

    nohup python run_d7_1_search.py > logs/d7_1.log 2>&1 &
"""
import io
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd

D7 = Path(__file__).resolve().parent
ROOT = D7.parents[1]
LLL = ROOT / "leela-logit-lens"
sys.path.insert(0, str(D7.parent / "d1"))
import sf  # noqa: E402  (D1 Stockfish helper)

LC0 = D7.parent / "d4/vendor/lc0/build/cuda/lc0"
LC0_ARGS = ["--backend=cuda-fp16", "--backend-opts=max_batch=64", "--minibatch-size=32", "--threads=1",
            "--smart-pruning-factor=0"]
NETS = {"lc0-original": {"orig": LLL / "lc0-original.pb",
                         "brakeoff": D7 / "nets/lc0-original-brakeoff.pb.gz",
                         "rand30s0": D7 / "nets/lc0-original-rand30s0.pb.gz"},
        "t82-swa-7464000": {"orig": LLL / "768x15x24h-t82-swa-7464000.pb.gz",
                            "brakeoff": D7 / "nets/t82-swa-7464000-brakeoff.pb.gz",
                            "rand30s0": D7 / "nets/t82-swa-7464000-rand30s0.pb.gz"}}
NODES = [1, 16, 64, 256, 1024]
PAIRINGS = [("brakeoff", 1, 200), ("brakeoff", 32, 200), ("brakeoff", 256, 200), ("rand30s0", 1, 200),
            ("rand30s0", 256, 100)]   # (variant, nodes, starts)
N_START, MAX_PLY, SFW, SFT = 200, 200, 4, 2
OUT = D7 / "results" / "d7_1"; OUT.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gpu_free():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.split()[0])


def wait_gpu(mb):
    while gpu_free() < mb:
        log(f"waiting for {mb} MB free GPU memory (now {gpu_free()})"); time.sleep(60)


def engine(pb):
    return chess.engine.SimpleEngine.popen_uci([str(LC0), f"--weights={pb}", *LC0_ARGS], stderr=subprocess.DEVNULL)


# ---------------------------------------------------------------- puzzles
def puzzle_sets():
    ten = pd.read_csv(LLL / "data/puzzles.csv")
    d5 = pd.read_pickle(D7.parent / "d5/results/d5_4_eval.pkl")
    pool = pd.concat([pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]] \
        .drop_duplicates("PuzzleId").set_index("PuzzleId")
    pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    fresh = [i for i in d5[d5.set == "fresh"].id.tolist()]
    rows = [("ten", p.PuzzleId, p.PGN, p.Moves) for p in ten.itertuples()]
    rows += [("fresh", i, pgn[i], pool.loc[i, "Moves"]) for i in fresh]
    return pd.DataFrame(rows, columns=["set", "id", "pgn", "moves"])


def steps(pgn_text, moves):
    """(board with full history, solution move) for each of our moves along the solution line."""
    g = chess.pgn.read_game(io.StringIO(pgn_text))
    b = g.end().board()
    mv = moves.split()
    b.push_uci(mv[0])
    out = []
    for mi in range(1, len(mv), 2):
        out.append((b.copy(), mv[mi]))
        b.push_uci(mv[mi])
        if mi + 1 < len(mv):
            b.push_uci(mv[mi + 1])
    return out


def run_puzzles(eng, P, levels, f):
    """One row per (puzzle, step, nodes): engine best move. Appends to f; skips puzzles already in f."""
    done = set(pd.read_csv(f)[["set", "id"]].itertuples(index=False, name=None)) if f.exists() else set()
    buf, t0, n = [], time.time(), 0
    for p in P.itertuples():
        if (p.set, p.id) in done:
            continue
        for k, (b, sol) in enumerate(steps(p.pgn, p.moves)):
            key = object()
            for nd in levels:
                r = eng.play(b, chess.engine.Limit(nodes=nd), game=key)
                buf.append((p.set, p.id, k, nd, sol, r.move.uci() if r.move else ""))
        n += 1
        if n % 200 == 0:
            pd.DataFrame(buf, columns=["set", "id", "step", "nodes", "sol", "move"]).to_csv(
                f, mode="a", header=not f.exists(), index=False); buf = []
            log(f"  {f.name}: {n} puzzles, {time.time() - t0:.0f}s")
    if buf:
        pd.DataFrame(buf, columns=["set", "id", "step", "nodes", "sol", "move"]).to_csv(
            f, mode="a", header=not f.exists(), index=False)


def solved(f):
    d = pd.read_csv(f)
    d["ok"] = d.sol == d.move
    full = d.groupby(["set", "id", "nodes"]).ok.all().rename("full")
    first = d[d.step == 0].set_index(["set", "id", "nodes"]).ok.rename("first")
    return pd.concat([full, first], axis=1).reset_index()


def part_a():
    P = puzzle_sets()
    log(f"Part A: {len(P)} puzzles ({(P.set == 'ten').sum()} ten, {(P.set == 'fresh').sum()} fresh)")
    for net, var in NETS.items():
        for v, pb in var.items():
            wait_gpu(2048)
            f = OUT / f"a1_{net}_{v}.csv"
            log(f"A1 {net} {v}")
            with engine(pb) as eng:
                run_puzzles(eng, P, [1], f)
    rng = np.random.default_rng(0)
    ten_ids = P[P.set == "ten"].id.tolist()
    fresh_ids = P[P.set == "fresh"].id.tolist()
    base = {("ten", i) for i in rng.choice(ten_ids, 1000, replace=False)}
    base |= {("fresh", i) for i in (rng.choice(fresh_ids, 1500, replace=False) if len(fresh_ids) > 1500 else fresh_ids)}
    for net, var in NETS.items():
        fails = set()
        for v in var:
            s = solved(OUT / f"a1_{net}_{v}.csv")
            fails |= {k for k in s.loc[~s.full, ["set", "id"]].itertuples(index=False, name=None)
                      if k[0] == "ten" or k in base}   # fresh: only within the random 1500
        sel = base | fails
        pd.DataFrame(sorted(sel), columns=["set", "id"]).assign(
            random=[x in base for x in sorted(sel)]).to_csv(OUT / f"a2_{net}_subset.csv", index=False)
        Q = P[[(s, i) in sel for s, i in zip(P.set, P.id)]]
        log(f"A2 {net}: {len(Q)} puzzles ({len(base)} random, {len(fails)} failed by a variant at 1 node)")
        for v, pb in var.items():
            wait_gpu(2048)
            log(f"A2 {net} {v}")
            with engine(pb) as eng:
                run_puzzles(eng, Q, NODES[1:], OUT / f"a2_{net}_{v}.csv")


# ---------------------------------------------------------------- matches
def starts():
    f = OUT / "starts.csv"
    if f.exists():
        return pd.read_csv(f)
    census = set(pd.read_pickle(D7.parent / "d5/results/d5_census.pkl").fen)
    excl = census | set(pd.read_pickle(D7.parent / "d5/results/d5_4_eval.pkl").fen)
    files = sorted((LLL / "data/cclr/test").glob("*.pgn"))
    rnd = random.Random(71)
    cand, seen = [], set()
    while len(cand) < 900:
        fp = rnd.choice(files)
        with open(fp) as fh:
            games = []
            while (g := chess.pgn.read_game(fh)) is not None:
                games.append(g)
        g = rnd.choice(games)
        mv = list(g.mainline_moves())
        if len(mv) < 40:
            continue
        ply = rnd.randint(14, min(58, len(mv) - 1))
        b = g.board()
        for m in mv[:ply]:
            b.push(m)
        if b.is_game_over() or b.fen() in excl or b.fen() in seen:
            continue
        seen.add(b.fen())
        cand.append((b.fen(), " ".join(m.uci() for m in mv[:ply])))
    ev = sf.score_jobs([(fen, None) for fen, _ in cand], depth=12, workers=SFW, threads=SFT)
    keep = [(fen, ms) for fen, ms in cand if abs(ev[(fen, None)]) <= 80][:N_START]
    assert len(keep) == N_START, len(keep)
    d = pd.DataFrame(keep, columns=["fen", "moves"])
    d.to_csv(f, index=False)
    return d


def board_from(moves):
    b = chess.Board()
    for m in moves.split():
        b.push_uci(m)
    return b


def play_game(engs, b, var_side, nodes):
    """engs = {True: engine playing var_side colour?}  Returns (score for variant, how, plies)."""
    key = object()
    plies = 0
    while True:
        if b.is_game_over(claim_draw=True):
            o = b.outcome(claim_draw=True)
            return (0.5 if o.winner is None else float(o.winner == var_side)), o.termination.name.lower(), plies
        if plies >= MAX_PLY:
            cp = sf.score_jobs([(b.fen(), None)], depth=14, workers=1, threads=SFT)[(b.fen(), None)]
            cp_white = cp if b.turn == chess.WHITE else -cp
            if abs(cp_white) <= 200:
                return 0.5, "adjudicated", plies
            return float((cp_white > 0) == (var_side == chess.WHITE)), "adjudicated", plies
        e = engs["var"] if b.turn == var_side else engs["orig"]
        r = e.play(b, chess.engine.Limit(nodes=nodes), game=key)
        b.push(r.move)
        plies += 1


def elo(scores_by_start):
    s = np.asarray(scores_by_start)  # per start: mean of the two games
    def e(p):
        p = min(max(p, 1e-3), 1 - 1e-3)
        return -400 * math.log10(1 / p - 1)
    rng = np.random.default_rng(0)
    bs = [e(s[rng.integers(0, len(s), len(s))].mean()) for _ in range(2000)]
    return e(s.mean()), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def part_b():
    S = starts()
    summ = []
    for net, var in NETS.items():
        for v, nodes, n_st in PAIRINGS:
            f = OUT / f"b_{net}_{v}_n{nodes}.csv"
            done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["start", "var_white"])
            todo = [(i, vw) for i in range(n_st) for vw in (True, False)
                    if not ((done.start == i) & (done.var_white == vw)).any()]
            if todo:
                wait_gpu(3072)
                log(f"B {net} {v} vs orig at {nodes} nodes: {len(todo)} games to play")
                t0 = time.time()
                with engine(var[v]) as ev, engine(var["orig"]) as eo:
                    rows = []
                    for j, (i, vw) in enumerate(todo):
                        res, how, pl = play_game({"var": ev, "orig": eo}, board_from(S.moves[i]),
                                                 chess.WHITE if vw else chess.BLACK, nodes)
                        rows.append((i, vw, res, how, pl))
                        if len(rows) == 20 or j == len(todo) - 1:
                            pd.DataFrame(rows, columns=["start", "var_white", "score", "how", "plies"]).to_csv(
                                f, mode="a", header=not f.exists(), index=False); rows = []
                            log(f"  {j + 1}/{len(todo)} games, {time.time() - t0:.0f}s")
            d = pd.read_csv(f)
            ps = d.groupby("start").score.mean()
            el, lo, hi = elo(ps.values)
            wdl = (int((d.score == 1).sum()), int((d.score == 0.5).sum()), int((d.score == 0).sum()))
            summ.append((net, v, nodes, len(d), *wdl, round(el, 1), round(lo, 1), round(hi, 1),
                         int((d.how == "adjudicated").sum())))
            log(f"  {net} {v}@{nodes}: W/D/L {wdl}  Elo {el:+.0f} [{lo:+.0f}, {hi:+.0f}]")
            pd.DataFrame(summ, columns=["net", "variant", "nodes", "games", "W", "D", "L", "elo", "lo", "hi",
                                        "adjudicated"]).to_csv(D7 / "results" / "d7_1_elo.csv", index=False)


if __name__ == "__main__":
    random.seed(0); np.random.seed(0)
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    if "a" in which:
        part_a()
    if "b" in which:
        part_b()
    log("done")
