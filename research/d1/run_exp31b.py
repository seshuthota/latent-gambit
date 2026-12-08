"""Exp 31b: replicate 31 on a fresh, larger draw of CCRL game positions (seed 1, 20k positions), keeping only
candidate sacrifices the network takes seriously without the brake (p_off >= 2%), plus the same for the
hard puzzle pool (not the 10k set) for a second puzzle distribution. Output results/exp31b_moves.csv"""
import random, time
import numpy as np, pandas as pd, torch
from common import LLL, RESULTS, load_model
from leela_interp import LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions
import run_exp4 as e4
import run_exp31 as e31
import sf

def network_pass(model, boards, brake, src, rng, sols=None):
    rows = []
    for i, b in enumerate(boards):
        for c in e31.candidates(b, rng):
            rows.append(c | {"src": src, "pos": i, "fen": b.pc_board.fen(), "tok": b.sq2idx(c["uci"][2:4]),
                             "is_solution": int(sols is not None and c["uci"] == sols[i])})
    d = pd.DataFrame(rows)
    pos_ids = sorted(d.pos.unique()); row_of = {p: k for k, p in enumerate(pos_ids)}
    out = []
    for s in range(0, len(pos_ids), 2000):
        chunk = pos_ids[s:s + 2000]
        bs_ = [boards[i] for i in chunk]
        x = model._model.make_inputs(bs_).cpu(); mask = e4.legal_idx(model, bs_)
        lp0 = e31.run_lp(model, x, mask)
        dd = d[d.pos.isin(chunk)]
        pairs = dd[["pos", "tok"]].drop_duplicates()
        loc = {p: k for k, p in enumerate(chunk)}
        ri = torch.tensor([loc[p] for p in pairs.pos])
        lpo = e31.run_lp(model, x[ri], mask[ri], tok=torch.tensor(pairs.tok.values), brake=brake)
        key = {(p, t): k for k, (p, t) in enumerate(zip(pairs.pos, pairs.tok))}
        for r in dd.itertuples():
            mi = boards[r.pos].batch_uci2idx([r.uci])[0]
            l0 = lp0[loc[r.pos], mi].item(); lo = lpo[key[(r.pos, r.tok)], mi].item()
            out.append({"idx": r.Index, "lp_clean": l0, "lp_off": lo, "brake": lo - l0})
    d = d.join(pd.DataFrame(out).set_index("idx"))
    d = d[d.lp_off > np.log(0.02)].copy()
    kids = []
    for r in d.itertuples():
        c = boards[r.pos].copy(history=8); c.push_uci(r.uci); kids.append(c)
    _, wdl = e4.forward(model, model._model.make_inputs(kids).cpu())
    d["vq"] = (wdl[:, 2] - wdl[:, 0]).numpy()
    return d

def main():
    t00 = time.time()
    model = load_model()
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    rng = random.Random(1)
    random.seed(1)
    db = sample_unique_positions(str(LLL / "data/cclr/test"), total_samples=20000, seed=1)
    old = set()
    random.seed(0)
    o = sample_unique_positions(str(LLL / "data/cclr/test"), total_samples=6000, seed=0)
    old = {b.pc_board.fen() for b in o}
    db = [b for b in db if b.pc_board.fen() not in old]
    print(f"fresh game positions {len(db)}", flush=True)
    dg = network_pass(model, db, brake, "game", rng)
    ten = set(pd.read_csv(LLL / "data/puzzles.csv").PuzzleId)
    pool = pd.concat([pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pool = pool[~pool.PuzzleId.isin(ten)].sample(n=6000, random_state=1)
    pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pb, sols = [], []
    for p in pool.itertuples():
        b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); mv = p.Moves.split(); b.push_uci(mv[0]); pb.append(b); sols.append(mv[1])
    dp = network_pass(model, pb, brake, "hardpuzzle", rng, sols)
    d = pd.concat([dg, dp], ignore_index=True)
    print(f"supported candidates: {d.groupby('src').size().to_dict()} ({(time.time()-t00)/60:.1f} min)", flush=True)
    jobs = [(f, None) for f in d.fen.unique()] + [(r.fen, r.uci) for r in d.itertuples()]
    sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
    d["sf_best"] = [sc[(f, None)] for f in d.fen]; d["sf_move"] = [sc[(r.fen, r.uci)] for r in d.itertuples()]
    d["cp_loss"] = (d.sf_best - d.sf_move).clip(lower=0); d["works"] = (d.cp_loss <= 50).astype(int)
    d.to_csv(RESULTS / "exp31b_moves.csv", index=False)
    print(f"done in {(time.time()-t00)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
