"""Exp 31: is the T82 brake a calibrated prior?

Candidates: every legal move by a rook or queen that captures or gives check, onto a square the opponent
attacks and no other own piece defends (the Exp 12 'sacrifice' definition); <=5 per position (seeded).
Positions: CCRL (the D draw, 3,000) and 4,000 of the 10k puzzles (seed 0).
Per candidate m:
  brake  = logp_clean(m) - logp_off(m), brake (top-30 FFN14) zeroed only at m's target token
           (>0: the brake pushes m down)
  lp_off = logp_off(m): what the rest of the network thinks of m without the brake
  vq     = Leela value after m (W-L, mover's view)
  cp_loss= SF(best) - SF(m), depth 16;  works = cp_loss <= 50
Outputs results/exp31_moves.csv, exp31_calib.csv, exp31_models.csv, exp31_calibration.png
"""
import math, random, time
import chess
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import LLL, RESULTS, inner, load_model
from leela_interp import LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions
import run_exp4 as e4
import sf

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
SQR = "encoder14/ffn/dense1/sqrrelu/sqr"


def candidates(lb, rng, cap=5):
    b = lb.pc_board
    us, them = b.turn, not b.turn
    out = []
    for mv in b.legal_moves:
        p = b.piece_at(mv.from_square)
        if p.piece_type not in (chess.ROOK, chess.QUEEN):
            continue
        cap_, chk = b.is_capture(mv), b.gives_check(mv)
        if not (cap_ or chk) or not b.is_attacked_by(them, mv.to_square):
            continue
        b2 = b.copy(stack=False); b2.push(mv)
        if len(b2.attackers(us, mv.to_square)) > 0:
            continue
        victim = b.piece_at(mv.to_square)
        out.append({"uci": mv.uci(), "mover": VAL[p.piece_type], "capture": int(cap_), "check": int(chk),
                    "victim": VAL[victim.piece_type] if victim else 0,
                    "n_att": len(b.attackers(them, mv.to_square)),
                    "net_material": (VAL[victim.piece_type] if victim else 0) - VAL[p.piece_type]})
    rng.shuffle(out)
    return out[:cap]


@torch.no_grad()
def run_lp(model, x, mask, tok=None, brake=None, bs=128):
    """log-softmax over legal moves; brake zeroed at token tok[i] (per row) if given."""
    mod = getattr(inner(model), SQR)
    dev = model._model.device
    out = []
    for s in range(0, len(x), bs):
        B = len(x[s:s + bs])
        h = None
        if tok is not None:
            r = torch.arange(B, device=dev)[:, None]
            t = tok[s:s + bs].to(dev)[:, None]
            bi = torch.as_tensor(brake, device=dev)[None, :]
            def hook(m, i, o):
                o4 = o.reshape(B, 64, -1).clone(); o4[r, t, bi] = 0; return o4.reshape(o.shape)
            h = mod.register_forward_hook(hook)
        try:
            lg = model._model(x[s:s + bs].to(dev, torch.float32))[0].float().cpu()
        finally:
            if h: h.remove()
        out.append(torch.log_softmax(lg.masked_fill(~mask[s:s + bs], -math.inf), 1))
    return torch.cat(out)


def main():
    t00 = time.time()
    model = load_model()
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    rng = random.Random(0)

    random.seed(0)
    db = sample_unique_positions(str(LLL / "data/cclr/test"), total_samples=6000, seed=0)
    random.Random(0).shuffle(db)
    db = db[3000:]
    pz = pd.read_csv(LLL / "data/puzzles.csv").sample(n=4000, random_state=0)
    pb, sol = [], []
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); pb.append(b); sol.append(mv[1])

    rows = []
    for src, boards, sols in (("game", db, [None] * len(db)), ("puzzle", pb, sol)):
        for i, b in enumerate(boards):
            for c in candidates(b, rng):
                rows.append(c | {"src": src, "pos": i, "fen": b.pc_board.fen(), "is_solution": int(c["uci"] == sols[i]),
                                 "tok": b.sq2idx(c["uci"][2:4])})
    df = pd.DataFrame(rows)
    print(f"candidates: {df.groupby('src').size().to_dict()}  positions with any: "
          f"{df.groupby('src').pos.nunique().to_dict()}", flush=True)

    # network quantities
    feats = []
    for src, boards in (("game", db), ("puzzle", pb)):
        d = df[df.src == src]
        pos_ids = sorted(d.pos.unique())
        bs_ = [boards[i] for i in pos_ids]
        x = model._model.make_inputs(bs_).cpu()
        mask = e4.legal_idx(model, bs_)
        lp0 = run_lp(model, x, mask)
        row_of = {p: k for k, p in enumerate(pos_ids)}
        pairs = d[["pos", "tok"]].drop_duplicates()
        ri = torch.tensor([row_of[p] for p in pairs.pos])
        lpo = run_lp(model, x[ri], mask[ri], tok=torch.tensor(pairs.tok.values), brake=brake)
        key = {(p, t): k for k, (p, t) in enumerate(zip(pairs.pos, pairs.tok))}
        kids = []
        for r in d.itertuples():
            b = boards[r.pos]
            mi = b.batch_uci2idx([r.uci])[0]
            k = key[(r.pos, r.tok)]
            l0 = lp0[row_of[r.pos], mi].item(); lo = lpo[k, mi].item()
            top0 = int(lp0[row_of[r.pos]].argmax() == mi)
            feats.append({"idx": r.Index, "lp_clean": l0, "lp_off": lo, "brake": lo - l0,
                          "top_clean": top0, "top_off": int(lpo[k].argmax() == mi)})
            c = b.copy(history=8); c.push_uci(r.uci); kids.append(c)
        _, wdl = e4.forward(model, model._model.make_inputs(kids).cpu())
        vq = (wdl[:, 2] - wdl[:, 0]).numpy()
        for j, r in enumerate(d.itertuples()):
            feats[-len(d) + j]["vq"] = float(vq[j])
    f = pd.DataFrame(feats).set_index("idx")
    df = df.join(f)
    # brake column: logp_off - logp_clean (>0 means the brake pushes the move down)
    print(f"network pass done ({(time.time() - t00) / 60:.1f} min)", flush=True)

    jobs = [(fen, None) for fen in df.fen.unique()] + [(r.fen, r.uci) for r in df.itertuples()]
    sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
    df["sf_best"] = [sc[(fen, None)] for fen in df.fen]
    df["sf_move"] = [sc[(r.fen, r.uci)] for r in df.itertuples()]
    df["cp_loss"] = (df.sf_best - df.sf_move).clip(lower=0)
    df["works"] = (df.cp_loss <= 50).astype(int)
    df.to_csv(RESULTS / "exp31_moves.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
