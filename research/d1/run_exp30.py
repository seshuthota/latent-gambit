"""Exp 30: does a small last-layer FFN brake exist in other Lc0 networks?

Per network (first-move definitions, so every net is treated identically, T82 included):
  A1 = puzzles whose correct first move T is top-1 at the penultimate readout (all blocks but the last)
       but not at the output.  C1 = T top-1 at the output.  Q = output top move (runner-up in C1).
  Brake = last-block FFN hidden units ranked by attribution (-grad*act of gap=logit T - logit Q,
          summed over squares) on the A1 selection half. Evaluated on held-out halves.
Usage: python run_exp30.py <net.onnx> [--n_ccrl 2000]
"""
import argparse, json, random, sys, time, types
import chess
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, MAX_LEGAL, legal_mask
from leela_interp import Lc0sight, LeelaBoard
from leela_interp.core.lc0 import Lc0Model
sys.path.insert(0, str(LLL / "src"))
from leela_logit_lens.tools.multi_model_eval import detect_arch_and_layers, install_hooks
from leela_logit_lens.tools.sample_positions import sample_unique_positions

DEV = "cuda"
VAL = {"Q": 9, "R": 5, "B": 3, "N": 3, "P": 1}


def load(path):
    m = Lc0sight(str(path), device=DEV)
    m._model._sparring_use_history = True
    orig = Lc0Model.forward
    m._model.forward = types.MethodType(lambda self, x, original_forward=False: orig(self, x, original_forward=True), m._model)
    arch, L = detect_arch_and_layers(m._model)
    lc = m._model._lc0_model
    hid = f"encoder{L-1}/ffn/dense1/sqrrelu/sqr" if hasattr(lc, f"encoder{L-1}/ffn/dense1/sqrrelu/sqr") \
        else f"encoder{L-1}/ffn/dense1/mish"
    return m, arch, L, getattr(lc, hid), hid


def rows(model, boards):
    x = model._model.make_inputs(boards).cpu().float()
    legal = torch.full((len(boards), MAX_LEGAL), -1, dtype=torch.long)
    for i, b in enumerate(boards):
        idx, _ = model.legal_moves(b)
        legal[i, :len(idx)] = torch.tensor(idx)
    return x, legal


class Off:
    """Zero hidden units `idx` of the last FFN, on all squares or only on token `tok` (per row)."""
    def __init__(self, mod, idx, tok=None):
        self.mod, self.idx, self.tok = mod, torch.as_tensor(list(idx), dtype=torch.long), tok
    def __enter__(self):
        def hook(m, i, o):
            o = o.clone()
            B = o.shape[0] // 64 if o.ndim == 2 else o.shape[0]
            v = o.reshape(B, 64, -1)
            idx = self.idx.to(o.device)
            if self.tok is None:
                v[..., idx] = 0
            else:
                r = torch.arange(B, device=o.device)
                t = self.tok_cur.to(o.device)
                sub = v[r, t]
                sub[:, idx] = 0
                v[r, t] = sub
            return v.reshape(o.shape)
        self.h = self.mod.register_forward_hook(hook) if len(self.idx) else None
        return self
    def __exit__(self, *a):
        if self.h: self.h.remove()


@torch.no_grad()
def logits(model, x, bs=256, lens_from=None, arch=None, L=None, off=None):
    out = []
    for s in range(0, len(x), bs):
        hooks = install_hooks(model._model, arch, lens_from, L) if lens_from is not None else []
        if off is not None and off.tok is not None:
            off.tok_cur = off.tok[s:s + bs]
        try:
            out.append(model._model(x[s:s + bs].to(DEV))[0].float().cpu())
        finally:
            for h in hooks: h.remove()
    return torch.cat(out)


def masked(lg, legal):
    return lg.masked_fill(~legal_mask(legal), float("-inf"))


def attribute(model, mod, x, T, Q, bs=64):
    store = {}
    def keep(m, i, o):
        a = o.detach().requires_grad_(True); store["a"] = a; return a
    attr, act = [], []
    for s in range(0, len(x), bs):
        h = mod.register_forward_hook(keep)
        with torch.enable_grad():
            lg = model._model(x[s:s + bs].to(DEV))[0]
            r = torch.arange(len(lg), device=DEV)
            (lg[r, T[s:s+bs].to(DEV)] - lg[r, Q[s:s+bs].to(DEV)]).sum().backward()
        h.remove()
        a = store["a"]; B = len(lg)
        attr.append(-(a.grad * a).reshape(B, 64, -1).sum(1).cpu())
        act.append(a.detach().reshape(B, 64, -1).cpu())
    return torch.cat(attr), torch.cat(act)


def hidden_acts(model, mod, x, bs=128):
    rec, out = {}, []
    h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("a", o.detach()))
    with torch.no_grad():
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(DEV))
            out.append(rec["a"].reshape(len(x[s:s+bs]), 64, -1).float().cpu())
    h.remove()
    return torch.cat(out)


def sac_categories(lb):
    """Per token: 'sac' = target of a legal R/Q capture-or-check onto a square the opponent attacks and
    no other own piece defends; 'cap' = other capture target; 'quiet' = other legal target; 'none'."""
    b = lb.pc_board
    us, them = b.turn, not b.turn
    cat = {}
    for mv in b.legal_moves:
        to = mv.to_square
        p = b.piece_at(mv.from_square)
        is_cap, is_chk = b.is_capture(mv), b.gives_check(mv)
        heavy = p.piece_type in (chess.ROOK, chess.QUEEN)
        if heavy and (is_cap or is_chk) and b.is_attacked_by(them, to):
            b2 = b.copy(stack=False); b2.push(mv)
            defended = any(s != to for s in b2.attackers(us, to))
            if not defended:
                cat[to] = "sac"; continue
        if cat.get(to) == "sac": continue
        if is_cap: cat[to] = "cap"
        elif to not in cat: cat[to] = "quiet"
    return [cat.get(chess.parse_square(lb.idx2sq(i)), "none") for i in range(64)]


def main(a):
    t00 = time.time()
    net = a.net
    model, arch, L, mod, hid = load(LLL / net)
    print(f"{net}: arch={arch} L={L} hidden={hid}", flush=True)
    # the hard candidate pool the forgotten/solved sets were drawn from (sparring-model filter), 12k sample
    pool = pd.concat([pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pz = pool.sample(n=a.n_puzzles, random_state=0).assign(PGN=lambda d: pgn.loc[d.PuzzleId].values)
    boards, T = [], []
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split()
        b.push_uci(mv[0]); boards.append(b); T.append(b.batch_uci2idx([mv[1]])[0])
    T = torch.tensor(T)
    x, legal = rows(model, boards)
    full = masked(logits(model, x), legal)
    pen = masked(logits(model, x, lens_from=L - 1, arch=arch, L=L), legal)
    top_f, top_p = full.argmax(1), pen.argmax(1)
    A = ((top_p == T) & (top_f != T)).nonzero().flatten()
    C = (top_f == T).nonzero().flatten()
    top2 = full.topk(2, 1).indices
    Q = torch.where(top2[:, 0] == T, top2[:, 1], top2[:, 0])
    info = {"net": net, "arch": arch, "L": L, "hidden": hid, "n_hidden": None,
            "solve1_full": (top_f == T).float().mean().item(), "solve1_pen": (top_p == T).float().mean().item(),
            "nA": len(A), "nC": len(C)}
    print(info, flush=True)

    rng = np.random.default_rng(0)
    pa, pc = rng.permutation(A.numpy()), rng.permutation(C.numpy())
    A_sel, A_ev = torch.tensor(pa[: len(pa) // 2]), torch.tensor(pa[len(pa) // 2:])
    C_sel, C_ev = torch.tensor(pc[: len(pc) // 2]), torch.tensor(pc[len(pc) // 2:])
    C_ev = C_ev[:2000]

    # CCRL normal positions (the same draw as build_groups, second half)
    random.seed(0)
    db = sample_unique_positions(str(LLL / "data/cclr/test"), total_samples=6000, seed=0)
    random.Random(0).shuffle(db)
    db = db[3000:3000 + a.n_ccrl]
    xd, ld = rows(model, db)
    top_d = masked(logits(model, xd), ld).argmax(1)

    attrA, _ = attribute(model, mod, x[A_sel], T[A_sel], Q[A_sel])
    attrC, _ = attribute(model, mod, x[C_sel[:1500]], T[C_sel[:1500]], Q[C_sel[:1500]])
    NH = attrA.shape[1]; info["n_hidden"] = NH
    mA = attrA.mean(0)
    rank = torch.argsort(mA, descending=True)
    pos = mA.clamp(min=0)
    info["attr_share_top10"] = (pos[rank[:10]].sum() / pos.sum()).item()
    info["attr_share_top30"] = (pos[rank[:30]].sum() / pos.sum()).item()
    info["attr_share_top100"] = (pos[rank[:100]].sum() / pos.sum()).item()
    info["attr_top_mean_C"] = attrC.mean(0)[rank[:30]].sum().item()
    info["attr_top_mean_A"] = mA[rank[:30]].sum().item()

    def evaluate(idx, tag):
        with Off(mod, idx):
            fa = masked(logits(model, x[A_ev]), legal[A_ev]).argmax(1)
            fc = masked(logits(model, x[C_ev]), legal[C_ev]).argmax(1)
            fd = masked(logits(model, xd), ld).argmax(1)
        return {"set": tag, "k": len(idx), "A_flip": (fa == T[A_ev]).float().mean().item(),
                "C_break": (fc != T[C_ev]).float().mean().item(),
                "D_changed": (fd != top_d).float().mean().item()}

    res = [evaluate(list(range(NH)), "all_ffn")]
    for k in (10, 30, 100):
        res.append(evaluate(rank[:k].tolist(), "top"))
        for s in range(3):
            res.append(evaluate(np.random.default_rng(100 + s).choice(NH, k, replace=False).tolist(), f"random{s}"))
        print(res[-4], flush=True)
    pd.DataFrame(res).assign(net=net).to_csv(RESULTS / f"exp30_topk_{net[:-5]}.csv", index=False)

    # --- where it acts: top-30 zeroed only at t1 vs everywhere (gap change on A eval) ---
    brake = rank[:30].tolist()
    tok_t1 = torch.tensor([boards[i].sq2idx(boards[i].idx2uci(int(T[i]))[2:4]) for i in A_ev.tolist()])
    r = torch.arange(len(A_ev))
    def gap(lg): return lg[r, T[A_ev]] - lg[r, Q[A_ev]]
    g0 = gap(logits(model, x[A_ev]))
    with Off(mod, brake) as o:
        lg_all = logits(model, x[A_ev])
    o = Off(mod, brake, tok=tok_t1)
    with o:
        lg_t1 = logits(model, x[A_ev], off=o)
    lg0 = logits(model, x[A_ev])
    info["brake_gap_all"] = (gap(lg_all) - g0).mean().item()
    info["brake_gap_t1only"] = (gap(lg_t1) - g0).mean().item()
    # specificity: logit change for T, other moves to t1, all other legal moves
    d = lg_all - lg0
    dT, dsame, dother = [], [], []
    for n, i in enumerate(A_ev.tolist()):
        idx = legal[i][legal[i] >= 0]
        ucis = [boards[i].idx2uci(int(j)) for j in idx]
        tsq = boards[i].idx2uci(int(T[i]))[2:4]
        same = torch.tensor([u[2:4] == tsq for u in ucis])
        isT = idx == T[i]
        dT.append(d[n, T[i]].item())
        if (same & ~isT).any(): dsame.append(d[n, idx[same & ~isT]].mean().item())
        dother.append(d[n, idx[~same]].mean().item())
    info["dlogit_T"], info["dlogit_same_sq"], info["dlogit_other"] = np.mean(dT), np.mean(dsame), np.mean(dother)

    # --- what triggers it: brake index per square category on CCRL ---
    actd = hidden_acts(model, mod, xd)[..., brake]          # (N, 64, 30)
    mu, sd = actd.reshape(-1, 30).mean(0), actd.reshape(-1, 30).std(0) + 1e-6
    z = ((actd - mu) / sd).mean(-1)                           # (N, 64)
    cats = np.array([sac_categories(b) for b in db])          # (N, 64)
    trig = {c: float(z.numpy()[cats == c].mean()) for c in ("sac", "cap", "quiet", "none")}
    trig.update({f"n_{c}": int((cats == c).sum()) for c in ("sac", "cap", "quiet", "none")})
    info["trigger_z"] = trig
    # enrichment at T_to on A eval: activation mass share at t1 vs 1/64
    acta = hidden_acts(model, mod, x[A_ev])[..., brake].clamp(min=0).sum(-1)  # (N, 64)
    share = (acta[r, tok_t1] / acta.sum(1).clamp(min=1e-9))
    info["t1_mass_enrichment"] = (share.mean() * 64).item()
    info["minutes"] = (time.time() - t00) / 60
    print(json.dumps(info, indent=1, default=float), flush=True)
    json.dump(info, open(RESULTS / f"exp30_info_{net[:-5]}.json", "w"), indent=1, default=float)
    torch.save({"rank": rank, "mA": mA, "A_ev": A_ev, "C_ev": C_ev, "A": A, "C": C}, RESULTS / f"exp30_rank_{net[:-5]}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("net"); ap.add_argument("--n_ccrl", type=int, default=2000); ap.add_argument("--n_puzzles", type=int, default=12000)
    main(ap.parse_args())
