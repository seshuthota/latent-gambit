"""D2.3: Exp 31b on human games. Does the T82 brake flag unsound sacrifices in human play?

Positions: 30,000 from the 44k human Lichess games (d2_common.human_positions, seed 0; ply >= 10,
excluding the puzzle position and the 5 plies before it).
Candidates: Exp 31 sacrifice definition (R/Q capture-or-check onto an attacked square no other own piece
defends; <= 5 per position, seeded), kept if p_off >= 2% (taken seriously without the brake).
Per candidate: brake (D1 top-30, zeroed only at the target token), lp_clean, lp_off, vq (value after the
move, W-L for the mover, raw WDL probabilities), vq_d1 (D1's double-softmax value, for comparison),
played (the human played it next), game rating proxy (the game's puzzle Rating).
Stockfish depth 16: cp_loss = best - move; works = cp_loss <= 50.
Outputs results/d2_3_moves.csv, d2_3_auc.csv
"""
import math, random, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import d2_common as C
from d2_common import E
from common import legal_mask
import run_exp31 as e31
import sf

DEV = "cuda"


@torch.no_grad()
def fwd(model, mod, x, tok=None, brake=None, bs=64):
    lps, vs = [], []
    for s in range(0, len(x), bs):
        B = len(x[s:s + bs]); h = None
        if tok is not None:
            r = torch.arange(B, device=DEV)[:, None]; t = tok[s:s + bs].to(DEV)[:, None]
            bi = torch.as_tensor(brake, device=DEV)[None, :]
            def hook(m, i, o):
                o4 = o.reshape(B, 64, -1).clone(); o4[r, t, bi] = 0; return o4.reshape(o.shape)
            h = mod.register_forward_hook(hook)
        try:
            out = model._model(x[s:s + bs].to(DEV))
        finally:
            if h: h.remove()
        lps.append(out[0].float().cpu()); vs.append(out[1].float().cpu())
    return torch.cat(lps), torch.cat(vs)


def network_pass(model, mod, boards, brake, rng, meta):
    rows = []
    for i, b in enumerate(boards):
        for c in e31.candidates(b, rng):
            rows.append(c | {"pos": i, "fen": b.pc_board.fen(), "tok": b.sq2idx(c["uci"][2:4])} | meta[i])
    d = pd.DataFrame(rows); out = []
    pos_ids = sorted(d.pos.unique())
    for s in range(0, len(pos_ids), 500):
        chunk = pos_ids[s:s + 500]; bs_ = [boards[i] for i in chunk]
        x, legal = E.rows(model, bs_); mask = legal_mask(legal)
        lg0, _ = fwd(model, mod, x); lp0 = torch.log_softmax(lg0.masked_fill(~mask, -math.inf), 1)
        dd = d[d.pos.isin(chunk)]; pairs = dd[["pos", "tok"]].drop_duplicates(); loc = {p: k for k, p in enumerate(chunk)}
        ri = torch.tensor([loc[p] for p in pairs.pos])
        lgo, _ = fwd(model, mod, x[ri], tok=torch.tensor(pairs.tok.values), brake=brake)
        lpo = torch.log_softmax(lgo.masked_fill(~mask[ri], -math.inf), 1)
        key = {(p, t): k for k, (p, t) in enumerate(zip(pairs.pos, pairs.tok))}
        for r in dd.itertuples():
            mi = boards[r.pos].batch_uci2idx([r.uci])[0]
            l0 = lp0[loc[r.pos], mi].item(); lo = lpo[key[(r.pos, r.tok)], mi].item()
            out.append({"idx": r.Index, "lp_clean": l0, "lp_off": lo, "brake": lo - l0,
                        "top_clean": int(lp0[loc[r.pos]].argmax().item() == mi)})
    d = d.join(pd.DataFrame(out).set_index("idx")); d = d[d.lp_off > np.log(0.02)].copy()
    kids = []
    for r in d.itertuples():
        c = boards[r.pos].copy(history=8); c.push_uci(r.uci); kids.append(c)
    xk = torch.cat([model._model.make_inputs(kids[i:i + 256]).cpu().float() for i in range(0, len(kids), 256)])
    _, wdl = fwd(model, mod, xk)
    sm = torch.softmax(wdl, 1)
    d["vq"] = (wdl[:, 2] - wdl[:, 0]).numpy(); d["vq_d1"] = (sm[:, 2] - sm[:, 0]).numpy()
    return d


def auc_ci(y, s, B=1000, rng=np.random.default_rng(0)):
    a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    t0 = time.time()
    out = C.RES / "d2_3_moves.csv"
    if not out.exists():
        pos = C.human_positions(30000, seed=0)
        rating = C.puzzles().set_index("PuzzleId").Rating
        boards = [b for _, _, b, _ in pos]
        meta = [{"PuzzleId": pid, "ply": ply, "human_next": nxt, "game_rating": int(rating[pid])} for pid, ply, _, nxt in pos]
        print(f"{len(boards)} human positions ({(time.time() - t0) / 60:.1f} min)", flush=True)
        model, arch, L, mod, hid = C.load_d1_net()
        d = network_pass(model, mod, boards, C.d1_brake(), random.Random(0), meta)
        d["played"] = (d.uci == d.human_next).astype(int)
        del model; torch.cuda.empty_cache()
        print(f"supported candidates {len(d)}, played {d.played.sum()} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        jobs = [(f, None) for f in d.fen.unique()] + [(r.fen, r.uci) for r in d.itertuples()]
        sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
        d["sf_best"] = [sc[(f, None)] for f in d.fen]; d["sf_move"] = [sc[(r.fen, r.uci)] for r in d.itertuples()]
        d["cp_loss"] = (d.sf_best - d.sf_move).clip(lower=0); d["works"] = (d.cp_loss <= 50).astype(int)
        d.to_csv(out, index=False)
    d = pd.read_csv(out)
    rows = []
    subsets = {"all": d, "played_by_human": d[d.played == 1], "not_played": d[d.played == 0],
               "rating<1400": d[d.game_rating < 1400], "rating1400-1900": d[(d.game_rating >= 1400) & (d.game_rating < 1900)],
               "rating>=1900": d[d.game_rating >= 1900]}
    for name, s in subsets.items():
        y = 1 - s.works.values
        if len(s) < 30 or y.min() == y.max():
            continue
        r = {"subset": name, "n": len(s), "n_sound": int((y == 0).sum()), "n_unsound": int(y.sum())}
        for k, sc_ in (("brake", s.brake.values), ("policy_wo_brake", -s.lp_off.values), ("policy_clean", -s.lp_clean.values),
                       ("value", -s.vq.values), ("value_d1", -s.vq_d1.values)):
            a, lo, hi = auc_ci(y, sc_)
            r |= {f"auc_{k}": a, f"lo_{k}": lo, f"hi_{k}": hi}
        rows.append(r)
    A = pd.DataFrame(rows); A.to_csv(C.RES / "d2_3_auc.csv", index=False)
    print(A.round(3).to_string(index=False), flush=True)
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
