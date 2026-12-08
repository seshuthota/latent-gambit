"""D2.4 (stretch): a brake in Maia-1 (human-imitation SE-ResNets, 6 blocks x 64 channels)?

Gate (2026-12-09): Maia-1 1100/1500/1900 from github.com/CSSLab/maia-chess convert with lc0 0.33
leela2onnx and load in Lc0sight; policy uses the same 1858 move index.

Units = the 64 channels of the last residual block output (block5/conv2/relu), at each square.
No logit lens here (no residual stream readout comparable to the transformer's), so the Exp 30 recipe is
adapted: on 12,000 hard-pool puzzles (Exp 30 sample), F = failed (top-1 != T), S = solved.
  attribution per channel: -(a * d(gap)/da) summed over squares, gap = logit T - logit Q (Q = top move on F,
  runner-up on S), mean over F selection half -> rank channels (>0 = pushes T down)
  zero top-k channels (all squares), k = 2, 4, 8: recovered (F eval now top-1 T), broken (S eval no longer T),
  vs 3 random k-sets; also t1-only zeroing.
Then: is the brake channel set's strength ordered by the imitated rating? And does each Maia's brake on T
(t1-only zeroing of its top-4) correlate with the puzzle rating, like D2.2?
Outputs results/d2_4_maia.csv, d2_4_maia_rating_corr.csv
"""
import math, time, types
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import d2_common as C
from d2_common import E, LeelaBoard
from common import legal_mask
from leela_interp import Lc0sight
from leela_interp.core.lc0 import Lc0Model

DEV = "cuda"
LEVELS = [1100, 1500, 1900]


def load_maia(level):
    m = Lc0sight(str(C.D2 / "nets" / f"maia-{level}.onnx"), device=DEV)
    m._model._sparring_use_history = True
    orig = Lc0Model.forward
    m._model.forward = types.MethodType(lambda self, x, original_forward=False: orig(self, x, original_forward=True), m._model)
    return m, getattr(m._model._lc0_model, "block5/conv2/relu")


@torch.no_grad()
def logits(model, mod, x, legal, chans=None, tok=None, bs=128):
    out = []
    for s in range(0, len(x), bs):
        h = None
        if chans is not None:
            c = torch.as_tensor(chans, device=DEV)
            tt = None if tok is None else tok[s:s + bs].to(DEV)
            def hook(m, i, o, tt=tt):
                o = o.clone(); B = o.shape[0]; v = o.reshape(B, o.shape[1], 64)
                if tt is None: v[:, c, :] = 0
                else:
                    r = torch.arange(B, device=DEV)[:, None]
                    v[r, c[None, :], tt[:, None]] = 0
                return v.reshape(o.shape)
            h = mod.register_forward_hook(hook)
        try:
            out.append(model._model(x[s:s + bs].to(DEV))[0].float().cpu())
        finally:
            if h: h.remove()
    return torch.cat(out).masked_fill(~legal_mask(legal[: len(x)]), -math.inf)


def attribute(model, mod, x, T, Q, bs=64):
    out = []
    for s in range(0, len(x), bs):
        store = {}
        def keep(m, i, o):
            a = o.detach().requires_grad_(True); store["a"] = a; return a
        h = mod.register_forward_hook(keep)
        with torch.enable_grad():
            lg = model._model(x[s:s + bs].to(DEV))[0]
            r = torch.arange(len(lg), device=DEV)
            (lg[r, T[s:s + bs].to(DEV)] - lg[r, Q[s:s + bs].to(DEV)]).sum().backward()
        h.remove()
        a = store["a"]
        out.append(-(a.grad * a).reshape(len(lg), a.shape[1], 64).sum(2).cpu())
    return torch.cat(out)


def main():
    t0 = time.time()
    pool = pd.concat([pd.read_pickle(C.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(C.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pgn = pd.read_csv(C.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pz = pool.sample(n=12000, random_state=0).assign(PGN=lambda d: pgn.loc[d.PuzzleId].values)
    rating = C.puzzles().set_index("PuzzleId").Rating
    boards, T = [], []
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); boards.append(b); T.append(b.batch_uci2idx([mv[1]])[0])
    T = torch.tensor(T); t1 = torch.tensor([b.sq2idx(b.idx2uci(int(t))[2:4]) for b, t in zip(boards, T)])
    R = rating.loc[pz.PuzzleId].values
    rows, corr_rows = [], []
    for lv in LEVELS:
        model, mod = load_maia(lv)
        x, legal = E.rows(model, boards)
        full = logits(model, mod, x, legal); top = full.argmax(1)
        F = (top != T).nonzero().flatten(); S = (top == T).nonzero().flatten()
        rng = np.random.default_rng(0)
        pf, ps = rng.permutation(F.numpy()), rng.permutation(S.numpy())
        F_sel, F_ev = torch.tensor(pf[: len(pf) // 2]), torch.tensor(pf[len(pf) // 2:])
        S_ev = torch.tensor(ps[len(ps) // 2:][:3000])
        top2 = full.topk(2, 1).indices; Q = torch.where(top2[:, 0] == T, top2[:, 1], top2[:, 0])
        attr = attribute(model, mod, x[F_sel], T[F_sel], Q[F_sel]).mean(0)
        rank = torch.argsort(attr, descending=True)
        pos = attr.clamp(min=0)
        base = {"level": lv, "solve1": (top == T).float().mean().item(), "nF": len(F), "nS": len(S),
                "attr_share_top4": (pos[rank[:4]].sum() / pos.sum()).item(), "top_channels": rank[:8].tolist()}
        def ev(ch, tag, tok=False):
            fa = logits(model, mod, x[F_ev], legal[F_ev], ch, t1[F_ev] if tok else None).argmax(1)
            fs = logits(model, mod, x[S_ev], legal[S_ev], ch, t1[S_ev] if tok else None).argmax(1)
            return base | {"set": tag, "k": len(ch), "F_recovered": (fa == T[F_ev]).float().mean().item(),
                           "S_broken": (fs != T[S_ev]).float().mean().item()}
        for k in (2, 4, 8):
            rows.append(ev(rank[:k].tolist(), "top"))
            rows.append(ev(rank[:k].tolist(), "top_t1only", tok=True))
            for s in range(3):
                rows.append(ev(np.random.default_rng(100 + s).choice(64, k, replace=False).tolist(), f"random{s}"))
            print({k_: v for k_, v in rows[-5].items() if k_ != "top_channels"}, flush=True)
        # brake on T (t1-only, top-4 channels) for every puzzle, vs Lichess rating
        lp0 = torch.log_softmax(full, 1)
        lpo = torch.log_softmax(logits(model, mod, x, legal, rank[:4].tolist(), t1), 1)
        r_ = torch.arange(len(T))
        brakeT = (lpo[r_, T] - lp0[r_, T]).numpy()
        rho, p = spearmanr(brakeT, R)
        rho2, p2 = spearmanr(lp0[r_, T].numpy(), R)
        corr_rows.append({"level": lv, "rho_brakeT_rating": rho, "p": p, "rho_lpT_rating": rho2, "p_lp": p2,
                          "mean_brakeT": brakeT.mean()})
        print(corr_rows[-1], flush=True)
        del model; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(C.RES / "d2_4_maia.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(C.RES / "d2_4_maia_rating_corr.csv", index=False)
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
