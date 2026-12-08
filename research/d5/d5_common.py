"""D5 shared helpers: per-position policy top-k, one-move value check, brake on P, residual features.
D1 network (lc0-original) and D1 brake; WDL head read as probabilities [W, D, L] (no extra softmax)."""
import math, random, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D5 = Path(__file__).resolve().parent
ROOT = D5.parents[1]
sys.path.insert(0, str(ROOT / "research" / "d2"))
import d2_common as C2  # noqa: E402
from d2_common import E, LeelaBoard  # noqa: E402
from common import legal_mask  # noqa: E402

RES = D5 / "results"; RES.mkdir(exist_ok=True)
DEV = "cuda"
LAYERS = [5, 9, 12, 13, 14]


@torch.no_grad()
def analyse(model, mod14, boards, brake, k=5, release_units=None, want_resid=True, chunk=500):
    """For each board: policy logp over legal moves (top-k), values q(after move) for the top-k, P, V,
    brake on P (D1 brake zeroed at P's target token), and residual features: for each layer in LAYERS the
    encoder{j}/ln2 output at P's target token and averaged over squares (float16).
    If release_units is given, also the top-k under release (units zeroed on all squares) and its value-best."""
    lc = model._model._lc0_model
    lns = {j: getattr(lc, f"encoder{j}/ln2") for j in LAYERS}
    out_rows, feats_t, feats_a = [], [], []
    for s in range(0, len(boards), chunk):
        cb = boards[s:s + chunk]; n = len(cb)
        x, legal = E.rows(model, cb); mask = legal_mask(legal)
        rec = {}
        hs = [m.register_forward_hook(lambda mm, i, o, j=j: rec.__setitem__(j, o.detach())) for j, m in lns.items()] if want_resid else []
        lg, rt, ra = [], [], []
        for q in range(0, n, 128):
            B = len(x[q:q + 128])
            o = model._model(x[q:q + 128].to(DEV))[0].float()
            lgq = o.masked_fill(~mask[q:q + 128].to(DEV), -math.inf)
            lg.append(lgq.cpu())
            if want_resid:
                P = lgq.argmax(1).cpu()
                tok = torch.tensor([cb[q + i].sq2idx(cb[q + i].idx2uci(int(P[i]))[2:4]) for i in range(B)], device=DEV)
                r = torch.arange(B, device=DEV)
                rt.append(torch.stack([rec[j].reshape(B, 64, -1)[r, tok] for j in LAYERS], 1).half().cpu())
                ra.append(torch.stack([rec[j].reshape(B, 64, -1).mean(1) for j in LAYERS], 1).half().cpu())
        for h in hs: h.remove()
        lp = torch.log_softmax(torch.cat(lg), 1)
        topk = lp.topk(k, 1)
        P = topk.indices[:, 0]
        # brake on P at P's target token
        tokP = torch.tensor([b.sq2idx(b.idx2uci(int(p))[2:4]) for b, p in zip(cb, P)])
        lpo = []
        bi = torch.as_tensor(brake, device=DEV)[None, :]
        for q in range(0, n, 64):
            B = len(x[q:q + 64]); r = torch.arange(B, device=DEV)[:, None]; t = tokP[q:q + 64].to(DEV)[:, None]
            def hook(m, i, o):
                o4 = o.reshape(B, 64, -1).clone(); o4[r, t, bi] = 0; return o4.reshape(o.shape)
            h = mod14.register_forward_hook(hook)
            try:
                lpo.append(model._model(x[q:q + 64].to(DEV))[0].float().cpu())
            finally:
                h.remove()
        lpo = torch.log_softmax(torch.cat(lpo).masked_fill(~mask, -math.inf), 1)
        rel = None
        if release_units is not None:
            ri = torch.as_tensor(release_units, device=DEV)
            lr = []
            for q in range(0, n, 64):
                B = len(x[q:q + 64])
                def hook(m, i, o):
                    o4 = o.reshape(B, 64, -1).clone(); o4[..., ri] = 0; return o4.reshape(o.shape)
                h = mod14.register_forward_hook(hook)
                try:
                    lr.append(model._model(x[q:q + 64].to(DEV))[0].float().cpu())
                finally:
                    h.remove()
            rlg = torch.cat(lr).masked_fill(~mask, -math.inf)
            rt_ = rlg.topk(k, 1)
            rel = [[m for m, v in zip(ii.tolist(), vv.tolist()) if v > -math.inf] for ii, vv in zip(rt_.indices, rt_.values)]
        # values of children (policy top-k, plus release top-k)
        legal_top = [[m for m, v in zip(ii.tolist(), vv.tolist()) if v > -math.inf] for ii, vv in zip(topk.indices, topk.values)]
        need = []
        for i, b in enumerate(cb):
            cand = set(legal_top[i]) | (set(rel[i]) if rel is not None else set())
            for mi in cand:
                need.append((i, mi))
        kids = []
        for i, mi in need:
            c = cb[i].copy(history=8); c.push_uci(cb[i].idx2uci(int(mi))); kids.append(c)
        qs = []
        for q in range(0, len(kids), 250):
            xk = model._model.make_inputs(kids[q:q + 250]).cpu().float()
            for q2 in range(0, len(xk), 128):
                w = model._model(xk[q2:q2 + 128].to(DEV))[1].float().cpu(); qs.append(w[:, 2] - w[:, 0])
        qs = torch.cat(qs)
        val = {}
        for (i, mi), qv in zip(need, qs.tolist()):
            val[(i, mi)] = qv
        for i, b in enumerate(cb):
            tk = legal_top[i]
            vk = [val[(i, m)] for m in tk]
            V = tk[int(np.argmax(vk))]
            row = {"P": b.idx2uci(tk[0]), "V": b.idx2uci(V), "lp_P": topk.values[i, 0].item(),
                   "lp_V": lp[i, V].item(), "q_P": vk[0], "q_V": max(vk), "lp_2": topk.values[i, 1].item() if len(tk) > 1 else float("nan"),
                   "brake_P": (lpo[i, tk[0]] - lp[i, tk[0]]).item(), "fen": b.pc_board.fen(),
                   "rank_V": tk.index(V)}
            if rel is not None:
                rk = rel[i]; rv = [val[(i, m)] for m in rk]
                row["P4"] = b.idx2uci(rk[int(np.argmax(rv))]); row["rel_top"] = b.idx2uci(rk[0])
            out_rows.append(row)
        if want_resid:
            feats_t.append(torch.cat(rt)); feats_a.append(torch.cat(ra))
        print(f"    analyse {s + n}/{len(boards)}", flush=True)
    df = pd.DataFrame(out_rows)
    if want_resid:
        return df, torch.cat(feats_t), torch.cat(feats_a)
    return df, None, None
