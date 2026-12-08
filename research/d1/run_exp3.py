"""Experiment 3: is switching off FFN14 override neurons better than the paper's steering?

3a  The paper's metric: full-solution solve rate on the 10k general puzzle set (data/puzzles.csv),
    using the authors' own evaluate_steered(). Conditions: clean, paper steering (threats_opponent_ph,
    layer 13, strength -0.5), top-k override neurons off (ranking from Exp 2, chosen on the forgotten set),
    random neurons off.
3b  Move quality on ordinary positions: on the 6,000 CCRL positions (none used to choose neurons),
    wherever a condition changes the top move, Stockfish 17.1 scores the new move against the clean one.
"""
import argparse
import json
import pickle
import random
import time

import chess
import chess.engine
import numpy as np
import pandas as pd
import torch

from common import CACHE, LLL, RESULTS, legal_mask, load_group, load_model, policy_logits
from run_exp2 import NeuronOff, Steer
from leela_logit_lens.tools.concept_steering import evaluate_steered
from leela_logit_lens.tools.sample_positions import sample_unique_positions


def conditions():
    rank = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"].tolist()
    rnd = np.random.default_rng(100).permutation(1024).tolist()
    c = {"clean": ([], None), "steering": ([], Steer())}
    for k in (10, 30, 100):
        c[f"top{k}"] = (rank[:k], None)
    c["random30"] = (rnd[:30], None)
    c["random100"] = (rnd[:100], None)
    return c


def part_a(model, conds):
    df = pd.read_csv(LLL / "data/puzzles.csv")
    sv = Steer()
    out = {}
    for name, (neurons, steer) in conds.items():
        t0 = time.time()
        alpha = steer.alpha if steer else 0.0
        with NeuronOff(model, neurons):
            r = evaluate_steered(model._model, df, sv.v * sv.v.norm(), sv.layer, alpha)
        out[name] = r["pv"]
        print(f"[3a] {name:10s} full-PV solve rate {r['pv'].mean():.4f}  first move {r['fm'].mean():.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    clean = out["clean"]
    rows = [{"condition": n, "solve_rate": v.mean(), "gained": int((v & ~clean).sum()),
             "lost": int((~v & clean).sum())} for n, v in out.items()]
    pd.DataFrame(rows).to_csv(RESULTS / "exp3a_solve_rates.csv", index=False)
    np.savez(RESULTS / "exp3a_pv.npz", ids=df.PuzzleId.values, **out)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def ccrl_boards(model):
    """Rebuild the exact D_means + D positions (same seeds as build_groups.py) to get their FENs."""
    random.seed(0)
    boards = sample_unique_positions(str(LLL / "data/cclr/test"), total_samples=6000, seed=0)
    random.Random(0).shuffle(boards)
    x = model._model.make_inputs(boards).cpu().to(torch.float16)
    cached = torch.cat([load_group("D_means")["x"], load_group("D")["x"]])
    assert torch.equal(x, cached), "CCRL positions differ from the cached groups"
    legal = torch.cat([load_group("D_means")["legal"], load_group("D")["legal"]])
    return boards, x, legal


def part_b(model, conds, depth, threads, workers):
    boards, x, legal = ccrl_boards(model)
    mask = legal_mask(legal)
    tops = {}
    for name, (neurons, steer) in conds.items():
        h = steer.register(model) if steer else None
        with NeuronOff(model, neurons):
            tops[name] = policy_logits(model, x).masked_fill(~mask, float("-inf")).argmax(1)
        if h:
            h.remove()
    uci = lambda b, i: b.idx2uci(int(i))  # noqa: E731

    def legal_uci(b, i):
        """Policy index -> real UCI; knight promotions share the plain move's index (library convention)."""
        u = uci(b, i)
        legal = {m.uci() for m in b.pc_board.legal_moves}
        return u if u in legal else next(m for m in legal if m.startswith(u))

    # 1) collect every (position, move) evaluation needed, deduplicated
    plan, jobs = [], set()
    for name in conds:
        if name == "clean":
            continue
        changed = (tops[name] != tops["clean"]).nonzero().flatten().tolist()
        print(f"[3b] {name:10s} changed {len(changed)} / {len(boards)} top moves", flush=True)
        for i in changed:
            fen = boards[i].fen()  # FEN only: LeelaBoard copies keep a move stack that is not replayable
            mc, mn = legal_uci(boards[i], tops["clean"][i]), legal_uci(boards[i], tops[name][i])
            plan.append((name, i, fen, mc, mn))
            jobs |= {(fen, None), (fen, mc), (fen, mn)}
    jobs = sorted(jobs, key=lambda j: (j[0], j[1] or ""))

    # 2) evaluate with several single-search engines in parallel (scales far better than one
    #    engine with many threads at this depth)
    from concurrent.futures import ThreadPoolExecutor
    import threading
    local = threading.local()
    engines = []

    def score(job):
        if not hasattr(local, "eng"):
            local.eng = chess.engine.SimpleEngine.popen_uci(str(LLL / "Stockfish/src/stockfish"))
            local.eng.configure({"Threads": threads, "Hash": 256})
            engines.append(local.eng)
        fen, move = job
        board = chess.Board(fen)
        kw = {"root_moves": [chess.Move.from_uci(move)]} if move else {}
        info = local.eng.analyse(board, chess.engine.Limit(depth=depth), **kw)
        return job, info["score"].pov(board.turn).score(mate_score=10000)

    t0 = time.time()
    cache = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for n, (job, s) in enumerate(ex.map(score, jobs), 1):
            cache[job] = s
            if n % 500 == 0:
                print(f"[3b] {n}/{len(jobs)} evaluations ({time.time() - t0:.0f}s)", flush=True)
    for e in engines:
        e.quit()
    print(f"[3b] {len(jobs)} Stockfish evaluations in {time.time() - t0:.0f}s", flush=True)

    rows = [{"condition": name, "pos": i, "clean_move": mc, "new_move": mn, "best": cache[(fen, None)],
             "clean": cache[(fen, mc)], "new": cache[(fen, mn)]} for name, i, fen, mc, mn in plan]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp3b_move_quality.csv", index=False)
    clip = lambda s: s.clip(-1000, 1000)  # noqa: E731
    df["delta"] = clip(df.new) - clip(df.clean)            # + = new move better than clean move
    df["clean_loss"] = clip(df.best) - clip(df.clean)      # how far the clean move was from best
    df["new_loss"] = clip(df.best) - clip(df.new)
    summ = df.groupby("condition").agg(
        changed=("pos", "size"), delta_mean=("delta", "mean"), delta_median=("delta", "median"),
        worse_100cp=("delta", lambda d: (d <= -100).mean()), better_100cp=("delta", lambda d: (d >= 100).mean()),
        clean_loss_mean=("clean_loss", "mean"), new_loss_mean=("new_loss", "mean"))
    summ["changed_frac"] = summ.changed / len(boards)
    # expected cp lost per position over ALL positions (unchanged positions contribute 0)
    summ["cp_per_position"] = df.groupby("condition").delta.sum() / len(boards)
    summ.to_csv(RESULTS / "exp3b_summary.csv")
    print(summ.round(3).to_string())


def main(args):
    model = load_model()
    conds = conditions()
    if "a" in args.parts:
        part_a(model, conds)
    if "b" in args.parts:
        part_b(model, conds, args.depth, args.threads, args.workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="ab")
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2, help="threads per Stockfish engine")
    ap.add_argument("--workers", type=int, default=7, help="parallel Stockfish engines")
    main(ap.parse_args())
