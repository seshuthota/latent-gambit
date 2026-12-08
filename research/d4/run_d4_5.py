"""D4.5: can fine-tuning move the brake? (causal test of "learned from data statistics", no checkpoints)

Base: the D1 network (lc0-original). Two fine-tunes, policy cross-entropy only, Adam lr 1e-5, batch 32,
2,000 steps (all float weights trainable; onnx2torch initializers promoted to Parameters):
  puzzle : 20,000 Lichess puzzles from the 44k history-bearing pool, excluding the Exp 30 12k sample, the
           Exp 31b 6k puzzle sample and the 10k set; 70% train (14k), 30% held out. Target = first
           solution move; weight 2 when it is a sacrifice by the Exp 31 definition (sound by construction).
  control: 20,000 CCRL positions (random plies >= 10 of games in data/cclr/test, seed 3), target = the
           engine's played move.
Measured for base, puzzle-FT and control-FT:
  - Exp 30 recipe (run_exp30.main, re-ranked units) -> results/d4_5/exp30_*
  - the base brake units (D1 Exp 30 top-30) on the new model's own A1/C1: recovered / broken
  - Exp 31b AUCs (game, puzzle) with re-ranked and with base brake units (D1 Stockfish labels)
  - first-move solve on the 10k set and on the 6k held-out puzzles
  - CCRL normal play: share of changed top-1 moves vs base on 2,000 CCRL positions (Exp 30 D draw) and their
    Stockfish depth-16 cost (cp) per position
Outputs results/d4_5_summary.csv, results/d4_5/*
"""
import argparse, io, json, math, random, time
from pathlib import Path

import chess, chess.pgn
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import d4_common as C
from d4_common import E
import d4_train
from common import legal_mask
from leela_interp import LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions
import run_exp31 as e31
import run_d4_1 as R1
import sf

DEV = "cuda"
OUT = C.D4 / "results" / "d4_5"; OUT.mkdir(parents=True, exist_ok=True)
D1R = C.ROOT / "research/d1/results"


# ------------------------------------------------------------------ data
def puzzle_split():
    h = pd.read_csv(E.LLL / "data/puzzle_histories.csv")
    moves = pd.read_pickle(E.LLL / "unfiltered_puzzles.pkl").set_index("PuzzleId")[["Moves", "Themes", "Rating"]]
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    ex30 = set(pool.sample(n=12000, random_state=0).PuzzleId)
    ten = set(pd.read_csv(E.LLL / "data/puzzles.csv").PuzzleId)
    ex31 = set(pool[~pool.PuzzleId.isin(ten)].sample(n=6000, random_state=1).PuzzleId)
    cand = h[~h.PuzzleId.isin(ex30 | ten | ex31)].sample(n=20000, random_state=0).reset_index(drop=True)
    cand = cand.join(moves, on="PuzzleId")
    tr = cand.iloc[:14000]; ho = cand.iloc[14000:]
    return tr, ho


def puzzle_boards(df):
    bs, T = [], []
    for p in df.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); bs.append(b); T.append(mv[1])
    return bs, T


def ccrl_positions(n=20000, seed=3):
    rng = random.Random(seed)
    files = sorted((E.LLL / "data/cclr/test").glob("*.pgn")); rng.shuffle(files)
    out = []
    for f in files:
        with open(f) as fh:
            while len(out) < n:
                g = chess.pgn.read_game(fh)
                if g is None: break
                ucis = [m.uci() for m in g.mainline_moves()]
                if len(ucis) < 14 or rng.random() > 0.3: continue
                ply = rng.randrange(10, len(ucis) - 1)
                b = LeelaBoard()
                for u in ucis[:ply]: b.push_uci(u)
                out.append((b, ucis[ply]))
        if len(out) >= n: break
    return out


def sac_weight(b, uci):
    return 2.0 if uci in {c["uci"] for c in e31.candidates(b, random.Random(0), cap=99)} else 1.0


# ------------------------------------------------------------------ training
def finetune(model, boards, targets, weights, steps=2000, bs=32, lr=1e-5, seed=0, tag=""):
    net = model._model._lc0_model
    params = d4_train.make_trainable(net)
    opt = torch.optim.Adam(params, lr=lr)
    xs, ms, ts = [], [], []
    for s in range(0, len(boards), 500):
        x, legal = E.rows(model, boards[s:s + 500]); xs.append(x); ms.append(legal_mask(legal))
        ts.append(torch.tensor([b.batch_uci2idx([t])[0] for b, t in zip(boards[s:s + 500], targets[s:s + 500])]))
    X, M, Tt = torch.cat(xs), torch.cat(ms), torch.cat(ts); W = torch.tensor(weights, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed); log = []
    for step in range(steps):
        i = torch.randint(0, len(X), (bs,), generator=g)
        lg = model._model(X[i].to(DEV))[0].float().masked_fill(~M[i].to(DEV), -1e9)
        loss = (torch.nn.functional.cross_entropy(lg, Tt[i].to(DEV), reduction="none") * W[i].to(DEV)).sum() / W[i].sum()
        opt.zero_grad(); loss.backward(); opt.step()
        log.append(loss.item())
        if (step + 1) % 200 == 0:
            print(f"  [{tag}] step {step + 1} loss {np.mean(log[-200:]):.4f}", flush=True)
    for p in params: p.requires_grad_(False)
    del opt; torch.cuda.empty_cache()
    pd.DataFrame({"step": range(1, steps + 1), "loss": log}).to_csv(OUT / f"trainloss_{tag}.csv", index=False)
    return model


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def top1(model, boards, bs=128):
    out = []
    for s in range(0, len(boards), 500):
        x, legal = E.rows(model, boards[s:s + 500])
        out.append(E.masked(E.logits(model, x, bs=bs), legal).argmax(1))
    return torch.cat(out)


def evaluate(tag, model, mod, base_brake, sets):
    res = {"tag": tag}
    # Exp 30 recipe (re-ranked units)
    if not (OUT / f"exp30_info_{tag}.json").exists():
        E.RESULTS = OUT
        arch, L = E.detect_arch_and_layers(model._model)
        E.load = lambda p, _m=(model, arch, L, mod, "last_ffn"): _m
        E.main(argparse.Namespace(net=f"{tag}.onnx", n_ccrl=2000, n_puzzles=12000))
    info = json.loads((OUT / f"exp30_info_{tag}.json").read_text())
    rk = torch.load(OUT / f"exp30_rank_{tag}.pt", weights_only=False)
    topk = pd.read_csv(OUT / f"exp30_topk_{tag}.csv")
    res |= {"solve1_hardpool12k": info["solve1_full"], "nA": info["nA"], "nC": info["nC"],
            "A1_recovered_own_top30": topk[(topk.set == "top") & (topk.k == 30)].A_flip.iloc[0],
            "C1_broken_own_top30": topk[(topk.set == "top") & (topk.k == 30)].C_break.iloc[0],
            "brake_gap_all": info["brake_gap_all"], "own_top30_overlap_base": len(set(rk["rank"][:30].tolist()) & set(base_brake))}
    # base brake units on this model's own A1 eval / C1 eval
    pz, Tt, xx, legal = sets["exp30"]
    A_ev, C_ev = rk["A_ev"], rk["C_ev"]
    with E.Off(mod, base_brake):
        fa = E.masked(E.logits(model, xx[A_ev]), legal[A_ev]).argmax(1)
        fc = E.masked(E.logits(model, xx[C_ev]), legal[C_ev]).argmax(1)
    res |= {"A1_recovered_base_top30": (fa == Tt[A_ev]).float().mean().item(), "C1_broken_base_top30": (fc != Tt[C_ev]).float().mean().item()}
    # Exp 31b AUCs
    for unit_tag, units in (("own", rk["rank"][:30].tolist()), ("base", base_brake)):
        f = OUT / f"exp31b_{tag}_{unit_tag}.csv"
        R1.RES = OUT
        if not f.exists():
            tmp = OUT / "d4_2"; tmp.mkdir(exist_ok=True)
            R1.step_31b(f"{tag}_{unit_tag}", model, mod, units)
            (tmp / f"{tag}_{unit_tag}.csv").rename(f)
        d = pd.read_csv(f)
        for src in ("game", "hardpuzzle"):
            q = d[(d.src == src)]
            res[f"auc_brake_{unit_tag}_{src}"] = roc_auc_score(1 - q.works, q.brake)
            if unit_tag == "own":
                res[f"auc_value_{src}"] = roc_auc_score(1 - q.works, -q.vq)
                res[f"auc_lpoff_{src}"] = roc_auc_score(1 - q.works, -q.lp_off)
    # solve rates
    for name in ("ten", "heldout"):
        b, T = sets[name]
        res[f"solve1_{name}"] = (top1(model, b) == T).float().mean().item()
    # CCRL normal play vs base
    cb = sets["ccrl"]
    t = top1(model, cb); res["ccrl_top1"] = t
    return res


def main():
    t00 = time.time()
    base_brake = torch.load(D1R / "exp30_rank_lc0-original.pt", weights_only=False)["rank"][:30].tolist()
    tr, ho = puzzle_split()
    trb, trT = puzzle_boards(tr); hob, hoT = puzzle_boards(ho)
    ten = pd.read_csv(E.LLL / "data/puzzles.csv")
    tenb, tenT = puzzle_boards(ten)
    random.seed(0)
    db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=6000, seed=0)
    random.Random(0).shuffle(db); db = db[3000:5000]
    ctl = ccrl_positions()
    print(f"data: puzzle train {len(trb)}, held-out {len(hob)}, ten {len(tenb)}, ccrl-ft {len(ctl)} ({(time.time() - t00) / 60:.1f} min)", flush=True)
    rows, tops = [], {}
    for cond in ("base", "puzzle", "control"):
        if (OUT / f"summary_{cond}.json").exists():
            r = json.loads((OUT / f"summary_{cond}.json").read_text()); tops[cond] = torch.load(OUT / f"ccrl_top_{cond}.pt")
            rows.append(r); continue
        t0 = time.time()
        model, arch, L, mod, hid = C.load(E.LLL / "lc0-original.onnx")
        if cond == "puzzle":
            w = [sac_weight(b, t) for b, t in zip(trb, trT)]
            print(f"  puzzle FT: {int(sum(x > 1 for x in w))} sacrifice targets upweighted", flush=True)
            finetune(model, trb, trT, w, tag=cond)
        elif cond == "control":
            finetune(model, [b for b, _ in ctl], [u for _, u in ctl], [1.0] * len(ctl), tag=cond)
        model._model._lc0_model.eval()
        # exp30 sample inputs for base-unit evaluation
        pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                          pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
        pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
        pz = pool.sample(n=12000, random_state=0).assign(PGN=lambda d: pgn.loc[d.PuzzleId].values)
        bz, Tz = puzzle_boards(pz)
        xs, ls = [], []
        for s in range(0, len(bz), 500):
            x, l = E.rows(model, bz[s:s + 500]); xs.append(x); ls.append(l)
        Tz = torch.tensor([b.batch_uci2idx([t])[0] for b, t in zip(bz, Tz)])
        sets = {"exp30": (pz, Tz, torch.cat(xs), torch.cat(ls)),
                "ten": (tenb, torch.tensor([b.batch_uci2idx([t])[0] for b, t in zip(tenb, tenT)])),
                "heldout": (hob, torch.tensor([b.batch_uci2idx([t])[0] for b, t in zip(hob, hoT)])), "ccrl": db}
        r = evaluate(cond, model, mod, base_brake, sets)
        tops[cond] = r.pop("ccrl_top1"); torch.save(tops[cond], OUT / f"ccrl_top_{cond}.pt")
        (OUT / f"summary_{cond}.json").write_text(json.dumps(r, indent=1, default=float))
        rows.append(r)
        del model; torch.cuda.empty_cache()
        print(r, f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    # CCRL cost of changed moves vs base
    jobs = set()
    for cond in ("puzzle", "control"):
        ch = (tops[cond] != tops["base"]).nonzero().flatten().tolist()
        for i in ch:
            fen = db[i].pc_board.fen()
            jobs |= {(fen, db[i].idx2uci(int(tops["base"][i]))), (fen, db[i].idx2uci(int(tops[cond][i])))}
    sc = sf.score_jobs(sorted(jobs), depth=16, workers=7, threads=2) if jobs else {}
    for r in rows:
        cond = r["tag"]
        if cond == "base":
            r["ccrl_changed"] = 0.0; r["ccrl_cost_cp_per_pos"] = 0.0; continue
        ch = (tops[cond] != tops["base"]).nonzero().flatten().tolist()
        cost = [sc[(db[i].pc_board.fen(), db[i].idx2uci(int(tops["base"][i])))] - sc[(db[i].pc_board.fen(), db[i].idx2uci(int(tops[cond][i])))] for i in ch]
        r["ccrl_changed"] = len(ch) / len(db); r["ccrl_cost_cp_per_pos"] = float(np.sum(np.clip(cost, -1000, 1000)) / len(db))
    S = pd.DataFrame(rows); S.to_csv(C.D4 / "results" / "d4_5_summary.csv", index=False)
    print(S.T.to_string())
    print(f"done {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
