"""D2.1: feature table for the 44,026 history-bearing Lichess puzzles.

Position = board after the setup move; T = first solution move; t1 = T's target square.
Network: D1 net (lc0-original.onnx), D1 brake (Exp 2 top-30 FFN14 units).
  brake_T       = logp_off(T) - logp_clean(T), brake zeroed only at t1 (Exp 31 definition; >0 pushes T down)
  brake_R       = same for a random legal move R != T, at R's target (position-vs-solution control)
  brake_rand_T  = same as brake_T with 30 random non-brake FFN14 units (unit-set control)
  brake_act_t1  = sum of the 30 brake activations at t1;  rand_act_t1 likewise for the random units
  lp_T, rank_T, lp_pen_T (encoder13 lens), lp_top, v_T, v_top (q = W-L after the move), v_gap = v_T - v_top
  driver_sum / supporter_sum at t1 (FFN13, Exp 12 drivers / Exp 10 supporters), proj_d13 / proj_d12 at t1
  (Exp 24 directions; outcome-derived, report separately)
Board: PV length, mate, themes, piece, capture/check, material, SEE-like give-up, n_legal, attackers.
Stockfish: first / stable depth (1..16) at which the best move is T, top-two gap at depth 16.
Targets: Rating, RatingDeviation, NbPlays, Popularity.

Stages are cached: results/d2_net.pkl, d2_board.pkl, d2_sf.pkl -> d2_puzzle_features.pkl
"""
import math, random, sys, time

import chess
import numpy as np
import pandas as pd
import torch

import d2_common as C
from d2_common import E, LeelaBoard
from common import legal_mask

DEV = "cuda"
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def boards_of(pz):
    bs, T = [], []
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); bs.append(b); T.append(mv[1])
    return bs, T


# ------------------------------------------------------------------ network
@torch.no_grad()
def net_stage(pz, bs, Ts):
    out = C.RES / "d2_net.pkl"
    if out.exists():
        return pd.read_pickle(out)
    model, arch, L, mod14, hid = C.load_d1_net()
    lc = model._model._lc0_model
    mod13 = getattr(lc, "encoder13/ffn/dense1/sqrrelu/sqr")
    ln13, ln12 = getattr(lc, "encoder13/ln2"), getattr(lc, "encoder12/ln2")
    brake = C.d1_brake()
    rng = np.random.default_rng(0)
    rand_units = rng.choice(sorted(set(range(1024)) - set(brake)), 30, replace=False).tolist()
    import run_exp12 as e12
    drv, sup = e12.DRIVERS, e12.pick_supporters(10)
    dirs = torch.load(C.D1R / "exp24_directions.pt", weights_only=False)
    d13, d12 = dirs["d13"].float(), dirs["d12"].float()
    rows = []
    rr = random.Random(0)
    t0 = time.time()
    for s in range(0, len(bs), 500):
        cb = bs[s:s + 500]; cT = Ts[s:s + 500]; n = len(cb)
        x, legal = E.rows(model, cb); mask = legal_mask(legal)
        Ti = torch.tensor([b.batch_uci2idx([t])[0] for b, t in zip(cb, cT)])
        t1 = torch.tensor([b.sq2idx(t[2:4]) for b, t in zip(cb, cT)])
        # random legal move R != T
        Rs = []
        for b, t in zip(cb, cT):
            ms = [m.uci() for m in b.pc_board.legal_moves if m.uci() != t]
            Rs.append(rr.choice(ms) if ms else t)
        Ri = torch.tensor([b.batch_uci2idx([u])[0] for b, u in zip(cb, Rs)])
        r1 = torch.tensor([b.sq2idx(u[2:4]) for b, u in zip(cb, Rs)])
        rec = {}
        hs = [mod14.register_forward_hook(lambda m, i, o: rec.__setitem__("a14", o.detach())),
              mod13.register_forward_hook(lambda m, i, o: rec.__setitem__("a13", o.detach())),
              ln13.register_forward_hook(lambda m, i, o: rec.__setitem__("x13", o.detach())),
              ln12.register_forward_hook(lambda m, i, o: rec.__setitem__("x12", o.detach()))]
        lg, v, feats = [], [], {k: [] for k in ("bact", "ract", "drv", "sup", "p13", "p12")}
        for q in range(0, n, 128):
            out_ = model._model(x[q:q + 128].to(DEV)); B = len(x[q:q + 128])
            lg.append(out_[0].float().cpu()); v.append(out_[1].float().cpu())
            ar = torch.arange(B)
            tt = t1[q:q + 128]
            a14 = rec["a14"].reshape(B, 64, -1).float().cpu()[ar, tt]
            a13 = rec["a13"].reshape(B, 64, -1).float().cpu()[ar, tt]
            x13 = rec["x13"].reshape(B, 64, -1).float().cpu()[ar, tt]
            x12 = rec["x12"].reshape(B, 64, -1).float().cpu()[ar, tt]
            feats["bact"].append(a14[:, brake].sum(1)); feats["ract"].append(a14[:, rand_units].sum(1))
            feats["drv"].append(a13[:, drv].sum(1)); feats["sup"].append(a13[:, sup].sum(1))
            feats["p13"].append(x13 @ d13); feats["p12"].append(x12 @ d12)
        for h in hs: h.remove()
        lg = torch.cat(lg).masked_fill(~mask, -math.inf); lp = torch.log_softmax(lg, 1)
        feats = {k: torch.cat(vv) for k, vv in feats.items()}
        pen = E.masked(E.logits(model, x, bs=128, lens_from=L - 1, arch=arch, L=L), legal)
        lpp = torch.log_softmax(pen, 1)

        def off(units, tok):
            o = []
            for q in range(0, n, 64):
                B = len(x[q:q + 64]); r = torch.arange(B, device=DEV)[:, None]
                t = tok[q:q + 64].to(DEV)[:, None]; bi = torch.as_tensor(units, device=DEV)[None, :]
                def hook(m, i, oo):
                    o4 = oo.reshape(B, 64, -1).clone(); o4[r, t, bi] = 0; return o4.reshape(oo.shape)
                h = mod14.register_forward_hook(hook)
                try:
                    o.append(model._model(x[q:q + 64].to(DEV))[0].float().cpu())
                finally:
                    h.remove()
            return torch.log_softmax(torch.cat(o).masked_fill(~mask, -math.inf), 1)
        lp_offT, lp_offR, lp_randT = off(brake, t1), off(brake, r1), off(rand_units, t1)
        ar = torch.arange(n)
        top = lp.argmax(1)
        # value after T and after the clean top move
        kidsT, kidsTop = [], []
        for b, t, ti in zip(cb, cT, top.tolist()):
            c = b.copy(history=8); c.push_uci(t); kidsT.append(c)
            c = b.copy(history=8); c.push_uci(b.idx2uci(ti)); kidsTop.append(c)
        def val(kids):
            xs = torch.cat([model._model.make_inputs(kids[i:i + 250]).cpu().float() for i in range(0, len(kids), 250)])
            vv = []
            for q in range(0, len(xs), 128):
                w = model._model(xs[q:q + 128].to(DEV))[1].float().cpu()  # already probabilities [W, D, L]
                vv.append(w[:, 2] - w[:, 0])
            return torch.cat(vv)
        vT, vTop = val(kidsT), val(kidsTop)
        lpT = lp[ar, Ti]
        rank = (lp > lpT[:, None]).sum(1)
        for j in range(n):
            rows.append({"PuzzleId": pz.PuzzleId.iloc[s + j], "lp_T": lpT[j].item(), "rank_T": int(rank[j]),
                         "lp_top": lp[j, top[j]].item(), "top_is_T": int(top[j] == Ti[j]),
                         "lp_pen_T": lpp[j, Ti[j]].item(), "pen_top_is_T": int(lpp[j].argmax() == Ti[j]),
                         "brake_T": (lp_offT[j, Ti[j]] - lpT[j]).item(),
                         "brake_R": (lp_offR[j, Ri[j]] - lp[j, Ri[j]]).item(),
                         "brake_rand_T": (lp_randT[j, Ti[j]] - lpT[j]).item(),
                         "brake_act_t1": feats["bact"][j].item(), "rand_act_t1": feats["ract"][j].item(),
                         "driver_sum": feats["drv"][j].item(), "supporter_sum": feats["sup"][j].item(),
                         "proj_d13": feats["p13"][j].item(), "proj_d12": feats["p12"][j].item(),
                         "v_T": vT[j].item(), "v_top": vTop[j].item(), "v_gap": (vT[j] - vTop[j]).item(),
                         "n_legal": int(mask[j].sum())})
        print(f"  net {s + n}/{len(bs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(rows); df.to_pickle(out); return df


# ------------------------------------------------------------------ board
def material(b, color):
    return sum(VAL[p.piece_type] for p in b.piece_map().values() if p.color == color)


def board_stage(pz, bs, Ts):
    out = C.RES / "d2_board.pkl"
    if out.exists():
        return pd.read_pickle(out)
    rows = []
    for p, lb, t in zip(pz.itertuples(), bs, Ts):
        b = lb.pc_board; mv = chess.Move.from_uci(t)
        us, them = b.turn, not b.turn
        piece = b.piece_at(mv.from_square)
        victim = b.piece_at(mv.to_square)
        if b.is_en_passant(mv): vv = 1
        else: vv = VAL[victim.piece_type] if victim else 0
        att_before = len(b.attackers(them, mv.to_square)); def_before = len(b.attackers(us, mv.to_square))
        b2 = b.copy(stack=False); b2.push(mv)
        attacked = b2.is_attacked_by(them, mv.to_square)
        defended = len(b2.attackers(us, mv.to_square)) > 0
        mover = VAL[piece.piece_type] if piece.piece_type != chess.KING else 0
        rows.append({"PuzzleId": p.PuzzleId, "pv_len": (len(p.Moves.split()) - 1 + 1) // 2,
                     "piece": piece.symbol().upper(), "is_capture": int(b.is_capture(mv)), "is_check": int(b.gives_check(mv)),
                     "is_promo": int(mv.promotion is not None), "victim_val": vv, "mover_val": mover,
                     "to_attacked": int(attacked), "to_defended": int(defended),
                     "give_up": mover * int(attacked and not defended) - vv,
                     "hanging_sac": int(attacked and not defended and mover > vv),
                     "mat_balance": material(b, us) - material(b, them), "mat_total": material(b, us) + material(b, them),
                     "att_t1": att_before, "def_t1": def_before, "n_legal_board": b.legal_moves.count(),
                     "in_check": int(b.is_check())})
    df = pd.DataFrame(rows); df.to_pickle(out); return df


# ------------------------------------------------------------------ stockfish
def sf_stage(pz, bs, Ts):
    out = C.RES / "d2_sf.pkl"
    if out.exists():
        return pd.read_pickle(out)
    jobs = [(b.pc_board.fen(), t) for b, t in zip(bs, Ts)]
    t0 = time.time()
    prof = C.sf_profile(jobs, depth=16, workers=7, threads=2)
    rows = []
    for p, j in zip(pz.itertuples(), jobs):
        r = prof[j]
        rows.append({"PuzzleId": p.PuzzleId, **{k: r[k] for k in ("first_depth_T", "stable_depth_T", "s1", "s2")},
                     "sf_best_is_T": int(r["sf_best"] == j[1]), "sf_gap16": r["s1"] - r["s2"]})
    print(f"  sf done {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows); df.to_pickle(out); return df


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    pz = C.puzzles()
    import os
    if os.environ.get("D2_LIMIT"):
        pz = pz.iloc[: int(os.environ["D2_LIMIT"])]
        C.RES = C.RES / "debug"; C.RES.mkdir(exist_ok=True)
    bs, Ts = boards_of(pz)
    print(f"{len(pz)} puzzles, boards built {(time.time() - t0) / 60:.1f} min", flush=True)
    if stage in ("board", "all"): board_stage(pz, bs, Ts)
    if stage in ("net", "all"): net_stage(pz, bs, Ts)
    if stage in ("sf", "all"): sf_stage(pz, bs, Ts)
    parts = [C.RES / f for f in ("d2_board.pkl", "d2_net.pkl", "d2_sf.pkl")]
    if all(p.exists() for p in parts):
        df = pz.drop(columns=["PGN", "GameUrl"])
        for p in parts:
            df = df.merge(pd.read_pickle(p), on="PuzzleId")
        f = C.LLL / "forgotten_puzzles_without_corruptions.pkl"; s = C.LLL / "solved_puzzles_without_corruptions.pkl"
        df["d1_group"] = np.where(df.PuzzleId.isin(pd.read_pickle(f).PuzzleId), "forgotten",
                                  np.where(df.PuzzleId.isin(pd.read_pickle(s).PuzzleId), "solved", "other"))
        df.to_pickle(C.RES / "d2_puzzle_features.pkl")
        print(df.groupby("d1_group")[["brake_T", "brake_act_t1", "Rating"]].mean().round(3), flush=True)
    print(f"stage {stage} done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
