"""D8.2: Table 4 on puzzles that were not selected by the network (the 10k set).

Reviewers of v1.7 found that Table 4's "hard puzzle" sample (Exp 31b) is drawn from Sandmann et al.'s forgotten U
solved sets, which were labelled by lc0-original itself (27.5% forgotten). Split by source the brake AUC is 0.57
(solved) / 0.29 (forgotten), so the pooled 0.50 is a mixture. The 10k set is not selected by the network (about 3%
first-move forgotten). Exp 31 measured it on 4,000 of its puzzles without depth strata; here we run the full
Exp 31b + D6.1 pipeline on all 10,000:

  1. candidates: every 10k puzzle position after the opponent's setup move, Exp 31 sacrifice candidates (rook/queen
     capture or check onto an attacked square the mover does not defend, cap 5 per position, rng seed 10),
     kept if p >= 2% with the brake released at the target square (D1 net, group-A brake) -- run_exp31b.network_pass;
     Stockfish 17.1 depth 16 label (cp loss <= 50 = works), as Exp 31b.
  2. per network (lc0-original with the group-A brake, as Table 4's main columns; t82-swa with its own A1 brake, as
     D4.2/D6.3), the D4.2 quantities on the same candidates: lp_clean, lp_off, brake, raw-probability value q.
  3. judgement depth: Stockfish depths 1..20 for each candidate and its position's best move (D6.1 per_depth).

Outputs results/d8_2_ten_moves.csv (step 1), results/d8_2_ten_<tag>.csv (step 2), results/d8_2_cache.jsonl and
results/d8_2_ten_depths.csv (step 3). Resumable.
    nohup ../../leela-logit-lens/.venv/bin/python run_d8_2_ten.py > logs/d8_2.log 2>&1 &
"""
import json
import math
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess.engine
import numpy as np
import pandas as pd
import torch

D8 = Path(__file__).resolve().parent
R = D8.parent
for p in ("d1", "d4", "d6"):
    sys.path.insert(0, str(R / p))
import d4_common as C  # noqa: E402
from d4_common import E  # noqa: E402
from common import legal_mask, load_model  # noqa: E402
from leela_interp import LeelaBoard  # noqa: E402
import run_exp31b as X  # noqa: E402
import run_d4_1 as D41  # noqa: E402
import run_d6_1 as D61  # noqa: E402
import sf  # noqa: E402

OUT = D8 / "results"; OUT.mkdir(parents=True, exist_ok=True)
MOVES = OUT / "d8_2_ten_moves.csv"
CACHE = OUT / "d8_2_cache.jsonl"
SF_WORKERS = 6


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ten_boards():
    pz = pd.read_csv(E.LLL / "data/puzzles.csv")
    boards, sols = [], []
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); boards.append(b); sols.append(mv[1])
    return pz.PuzzleId.tolist(), boards, sols


def step1(ids, boards, sols):
    if MOVES.exists():
        return pd.read_csv(MOVES)
    model = load_model()
    brake = torch.load(E.RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    d = X.network_pass(model, boards, brake, "tenpuzzle", random.Random(10), sols)
    del model; torch.cuda.empty_cache()
    d["puzzle_id"] = [ids[p] for p in d.pos]
    log(f"step 1: {len(d)} candidates (p_off >= 2%) on {d.pos.nunique()} positions; Stockfish d16 labels")
    jobs = [(f, None) for f in d.fen.unique()] + [(r.fen, r.uci) for r in d.itertuples()]
    sc = sf.score_jobs(jobs, depth=16, workers=SF_WORKERS, threads=2)
    d["sf_best"] = [sc[(f, None)] for f in d.fen]; d["sf_move"] = [sc[(r.fen, r.uci)] for r in d.itertuples()]
    d["cp_loss"] = (d.sf_best - d.sf_move).clip(lower=0); d["works"] = (d.cp_loss <= 50).astype(int)
    d.to_csv(MOVES, index=False)
    return d


def step2(tag, onnx_path, brake, boards, d):
    """D4.2 quantities (run_d4_1.step_31b, unchanged logic) for the given candidate rows."""
    out = OUT / f"d8_2_ten_{tag}.csv"
    if out.exists():
        return
    model, arch, L, mod, hid = C.load(str(onnx_path))
    res = []
    pos_ids = sorted(d.pos.unique())
    for s in range(0, len(pos_ids), 500):
        chunk = pos_ids[s:s + 500]; bs_ = [boards[i] for i in chunk]
        x, legal = E.rows(model, bs_); mask = legal_mask(legal)
        lg0, _ = D41.fwd(model, mod, x); lp0 = torch.log_softmax(lg0.masked_fill(~mask, -math.inf), 1)
        de = d[d.pos.isin(chunk)]; pairs = de[["pos", "tok"]].drop_duplicates()
        loc = {p: k for k, p in enumerate(chunk)}
        ri = torch.tensor([loc[p] for p in pairs.pos])
        lgo, _ = D41.fwd(model, mod, x[ri], tok=torch.tensor(pairs.tok.values), brake=brake)
        lpo = torch.log_softmax(lgo.masked_fill(~mask[ri], -math.inf), 1)
        key = {(p, t): k for k, (p, t) in enumerate(zip(pairs.pos, pairs.tok))}
        kids = []
        for r in de.itertuples():
            b = boards[r.pos]; mi = b.batch_uci2idx([r.uci])[0]
            l0 = lp0[loc[r.pos], mi].item(); lo = lpo[key[(r.pos, r.tok)], mi].item()
            res.append({"idx": r.Index, "lp_clean": l0, "lp_off": lo, "brake": lo - l0})
            c = b.copy(history=8); c.push_uci(r.uci); kids.append(c)
        xk = torch.cat([model._model.make_inputs(kids[i:i + 256]).cpu().float() for i in range(0, len(kids), 256)])
        _, wdl = D41.fwd(model, mod, xk)
        for j, q in enumerate((wdl[:, 2] - wdl[:, 0]).numpy()):
            res[-len(kids) + j]["vq"] = float(q)
    r = pd.DataFrame(res).set_index("idx")
    d[["src", "pos", "puzzle_id", "uci", "is_solution", "cp_loss", "works"]].join(r).to_csv(out, index=False)
    del model; torch.cuda.empty_cache()
    log(f"step 2 {tag}: {len(r)} rows")


def step3(d):
    jobs = sorted({(f, None) for f in d.fen} | {(f, u) for f, u in zip(d.fen, d.uci)}, key=lambda j: (j[0], j[1] or ""))
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            r = json.loads(line); done[(r["fen"], r["move"])] = r["scores"]
    todo = [j for j in jobs if j not in done]
    log(f"step 3: {len(jobs)} jobs, {len(done)} cached, {len(todo)} to run")
    local, engines, lock = threading.local(), [], threading.Lock()
    t0 = time.time(); n = [0]

    def one(job):
        if not hasattr(local, "eng"):
            local.eng = chess.engine.SimpleEngine.popen_uci(str(E.LLL / "Stockfish/src/stockfish"))
            local.eng.configure({"Threads": 2, "Hash": 256})
            engines.append(local.eng)
        s = D61.per_depth(local.eng, *job)
        with lock:
            with CACHE.open("a") as f:
                f.write(json.dumps({"fen": job[0], "move": job[1], "scores": s}) + "\n")
            done[job] = s; n[0] += 1
            if n[0] % 250 == 0:
                el = time.time() - t0
                log(f"  {n[0]}/{len(todo)}  {el / 60:.1f} min  eta {el / n[0] * (len(todo) - n[0]) / 60:.0f} min")

    with ThreadPoolExecutor(max_workers=SF_WORKERS) as ex:
        list(ex.map(one, todo))
    for e in engines:
        e.quit()
    best = np.array([done[(f, None)] for f in d.fen], dtype=float)
    mv = np.array([done[(f, u)] for f, u in zip(d.fen, d.uci)], dtype=float)
    loss = best - mv
    works = loss <= 50
    lab16, lab20 = d.works.values.astype(bool), works[:, D61.DMAX - 1]

    def jdepth(lab, upto):
        J = np.full(len(d), upto, dtype=int)
        for i in range(len(d)):
            bad = np.flatnonzero(works[i, :upto] != lab[i])
            J[i] = 1 if len(bad) == 0 else bad[-1] + 2
        return J
    out = d[["src", "pos", "puzzle_id", "uci", "fen", "is_solution", "cp_loss", "works"]].copy()
    out["works16_mine"] = works[:, 15].astype(int); out["works20"] = lab20.astype(int)
    out["J"] = jdepth(lab16, 16); out["J20"] = jdepth(lab20, D61.DMAX)
    for k in range(D61.DMAX):
        out[f"loss_d{k + 1}"] = loss[:, k]
    out.to_csv(OUT / "d8_2_ten_depths.csv", index=False)
    log(f"step 3 done: d16 label agreement {(out.works16_mine == out.works).mean():.4f}, "
        f"d20 flips {(out.works20 != out.works).mean():.4f}")


def main():
    t0 = time.time()
    ids, boards, sols = ten_boards()
    log(f"{len(boards)} 10k-set positions")
    d = step1(ids, boards, sols)
    brakeA = torch.load(E.RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    step2("lc0-original", E.LLL / "lc0-original.onnx", brakeA, boards, d)
    t82 = "t82-swa-7464000"
    rank = torch.load(C.D4 / "results/exp30" / f"exp30_rank_{t82}.pt", weights_only=False)["rank"][:30].tolist()
    onnx = C.convert(E.LLL / "768x15x24h-t82-swa-7464000.pb.gz", C.NETS / f"{t82}.onnx")
    step2(t82, onnx, rank, boards, d)
    step3(d)
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
