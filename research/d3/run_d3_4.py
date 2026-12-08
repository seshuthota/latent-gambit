"""D3.4: cross-network transfer of last-FFN activations (T82 -> BT3, T82 -> T3).

1. Fit a ridge map W: T82 last-FFN hidden (1024) -> target net last-FFN hidden (1024) on D3.1 tokens of
   80% of positions (split by position, seed 0); R^2 on the held-out 20% tokens.
2. Patch: on 1,000 held-out CCRL and 1,000 held-out puzzle positions, run T82, map its hidden at all
   64 squares, and replace the target's hidden with it. Top-1 agreement with the target's clean policy.
   Baselines: per-square mean of the target's hidden (train positions); mapped hidden from a different
   position (shuffled); and plain T82-vs-target top-1 agreement.
3. Brake transplant: on T82's A1 (forgotten, top-1 at L13) and C1 (solved) puzzles from D1 Exp 30,
   replace only the target's own brake units (its Exp 30 top-30) with the mapped T82 values. Does the
   target now fail where T82 fails? Control: 30 random target units transplanted the same way.
Outputs results/d3_4_transfer.csv, d3_4_transplant.csv
"""
import math, time
import numpy as np
import pandas as pd
import torch

from run_d3_1 import RES, positions, E, C4
from common import legal_mask
from leela_interp import LeelaBoard

DEV = "cuda"
D1R = C4.ROOT / "research/d1/results"
TARGETS = ["BT3-768x15x24h", "t3-512x15x16h"]


def fit_map(Xs, Ys, lam_rel=1e-3, chunk=20000):
    """Ridge with a bias column; normal equations accumulated in chunks (fits in little GPU memory)."""
    d = Xs.shape[1] + 1
    G = torch.zeros(d, d, dtype=torch.float64, device=DEV); B = torch.zeros(d, Ys.shape[1], dtype=torch.float64, device=DEV)
    for i in range(0, len(Xs), chunk):
        X = torch.cat([Xs[i:i + chunk], torch.ones(len(Xs[i:i + chunk]), 1)], 1).to(DEV).double()
        G += X.T @ X; B += X.T @ Ys[i:i + chunk].to(DEV).double()
    lam = lam_rel * torch.trace(G) / d
    W = torch.linalg.solve(G + lam * torch.eye(d, device=DEV, dtype=G.dtype), B)
    return W.float()


def apply_map(W, a):
    return torch.cat([a, torch.ones(*a.shape[:-1], 1, device=a.device)], -1) @ W


@torch.no_grad()
def hidden_full(model, mod, x, bs=64):
    rec, out = {}, []
    h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("a", o.detach()))
    for s in range(0, len(x), bs):
        model._model(x[s:s + bs].to(DEV)); out.append(rec["a"].reshape(len(x[s:s + bs]), 64, -1).float())
    h.remove()
    return torch.cat(out)  # on GPU


@torch.no_grad()
def run_with(model, mod, x, legal, repl=None, units=None, bs=64):
    """repl: (N, 64, 1024) replacement hidden (GPU); units: only replace these units (else all)."""
    out = []
    for s in range(0, len(x), bs):
        h = None
        if repl is not None:
            R = repl[s:s + bs]
            def hook(m, i, o, R=R):
                v = o.reshape(R.shape[0], 64, -1).clone()
                if units is None: v[:] = R.to(v.dtype)
                else: v[..., units] = R[..., units].to(v.dtype)
                return v.reshape(o.shape)
            h = mod.register_forward_hook(hook)
        try:
            out.append(model._model(x[s:s + bs].to(DEV))[0].float().cpu())
        finally:
            if h: h.remove()
    return torch.cat(out).masked_fill(~legal_mask(legal), -math.inf)


def main():
    t0 = time.time()
    P = positions(); n_pos = len(P)
    sq = torch.load(RES / "d3_tokens.pt"); k = sq.shape[1]
    g = torch.Generator().manual_seed(0); perm = torch.randperm(n_pos, generator=g)
    train = torch.zeros(n_pos, dtype=torch.bool); train[perm[: int(0.8 * n_pos)]] = True
    tok_train = train.repeat_interleave(k)
    Xa = torch.load(RES / "acts_lc0-original.pt").float()
    src = np.array([s for s, _, _ in P])
    held = (~train).nonzero().flatten().numpy()
    ev_c = [i for i in held if src[i] == "ccrl"][:1000]; ev_p = [i for i in held if src[i] == "puzzle"][:1000]

    # T82 A1/C1 puzzles (D1 Exp 30 sample)
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pz = pool.sample(n=12000, random_state=0).assign(PGN=lambda d: pgn.loc[d.PuzzleId].values)
    rk = torch.load(D1R / "exp30_rank_lc0-original.pt", weights_only=False)
    A = rk["A"].tolist(); Cc = rk["C"][torch.randperm(len(rk["C"]), generator=torch.Generator().manual_seed(1))[:len(A)]].tolist()
    def pboards(idx):
        bs, T = [], []
        for i in idx:
            p = pz.iloc[i]; b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); bs.append(b)
            T.append(b.batch_uci2idx([mv[1]])[0])
        return bs, torch.tensor(T)
    bA, TA = pboards(A); bC, TC = pboards(Cc)

    src_model, _, _, src_mod, _ = C4.load(E.LLL / "lc0-original.onnx")
    def src_hidden(boards):
        out = []
        for s in range(0, len(boards), 500):
            x, _ = E.rows(src_model, boards[s:s + 500]); out.append(hidden_full(src_model, src_mod, x).cpu())
        return torch.cat(out)
    Hc, Hp = src_hidden([P[i][2] for i in ev_c]), src_hidden([P[i][2] for i in ev_p])
    HA, HC = src_hidden(bA), src_hidden(bC)
    xc_s, lc_s = E.rows(src_model, [P[i][2] for i in ev_c]); xp_s, lp_s = E.rows(src_model, [P[i][2] for i in ev_p])
    t82_top_c = run_with(src_model, src_mod, xc_s, lc_s).argmax(1); t82_top_p = run_with(src_model, src_mod, xp_s, lp_s).argmax(1)
    del src_model; torch.cuda.empty_cache()
    print(f"source pass done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    f_tr, f_tp = RES / "d3_4_transfer.csv", RES / "d3_4_transplant.csv"
    tr_rows = pd.read_csv(f_tr).to_dict("records") if f_tr.exists() else []
    tp_rows = pd.read_csv(f_tp).to_dict("records") if f_tp.exists() else []
    for tgt in TARGETS:
        if any(r["target"] == tgt for r in tp_rows):
            continue
        Y = torch.load(RES / f"acts_{tgt}.pt").float()
        W = fit_map(Xa[tok_train], Y[tok_train])
        Xh = Xa[~tok_train]
        pred = torch.cat([apply_map(W, Xh[i:i + 20000].to(DEV)).cpu() for i in range(0, len(Xh), 20000)]); yt = Y[~tok_train]
        ss_res = ((pred - yt) ** 2).sum(0); ss_tot = ((yt - yt.mean(0)) ** 2).sum(0)
        r2_unit = 1 - ss_res / ss_tot.clamp(min=1e-9)
        r2_total = (1 - ss_res.sum() / ss_tot.sum()).item()
        model, _, _, mod, _ = C4.load(E.LLL / f"{tgt}.onnx")
        brake = torch.load(D1R / f"exp30_rank_{tgt}.pt", weights_only=False)["rank"][:30].tolist()
        rnd = np.random.default_rng(0).choice(sorted(set(range(1024)) - set(brake)), 30, replace=False).tolist()
        # per-square mean of target hidden on train positions (from a forward pass on 2,000 train positions)
        tr_idx = train.nonzero().flatten()[:2000].tolist()
        mu = torch.zeros(64, 1024, device=DEV)
        for s in range(0, len(tr_idx), 500):
            x, _ = E.rows(model, [P[i][2] for i in tr_idx[s:s + 500]]); mu += hidden_full(model, mod, x).sum(0)
        mu /= len(tr_idx)
        for name, idx, H, t82top in (("ccrl", ev_c, Hc, t82_top_c), ("puzzle", ev_p, Hp, t82_top_p)):
            x, legal = E.rows(model, [P[i][2] for i in idx])
            clean = run_with(model, mod, x, legal).argmax(1)
            mapped = apply_map(W, H.to(DEV))
            r = {"target": tgt, "set": name, "n": len(idx), "r2_tokens_total": r2_total,
                 "r2_unit_median": r2_unit.median().item(),
                 "agree_mapped": (run_with(model, mod, x, legal, repl=mapped).argmax(1) == clean).float().mean().item(),
                 "agree_mean": (run_with(model, mod, x, legal, repl=mu[None].expand(len(idx), -1, -1)).argmax(1) == clean).float().mean().item(),
                 "agree_shuffled": (run_with(model, mod, x, legal, repl=mapped[torch.roll(torch.arange(len(idx)), 1)]).argmax(1) == clean).float().mean().item(),
                 "agree_t82_policy": (t82top == clean).float().mean().item()}
            tr_rows.append(r); print(r, flush=True)
            del mapped
        for gname, bs_, H, T in (("T82_A1", bA, HA, TA), ("T82_C1", bC, HC, TC)):
            x, legal = E.rows(model, bs_)
            mapped = apply_map(W, H.to(DEV))
            sol = lambda lg: (lg.argmax(1) == T).float()
            s0 = sol(run_with(model, mod, x, legal))
            sb = sol(run_with(model, mod, x, legal, repl=mapped, units=brake))
            sr = sol(run_with(model, mod, x, legal, repl=mapped, units=rnd))
            sall = sol(run_with(model, mod, x, legal, repl=mapped))
            r = {"target": tgt, "group": gname, "n": len(bs_), "solve_clean": s0.mean().item(),
                 "solve_brake_transplant": sb.mean().item(), "solve_random30_transplant": sr.mean().item(),
                 "solve_full_mapped": sall.mean().item(), "t82_solve": 0.0 if gname == "T82_A1" else 1.0,
                 "lost_by_brake": ((s0 == 1) & (sb == 0)).sum().item(), "gained_by_brake": ((s0 == 0) & (sb == 1)).sum().item(),
                 "lost_by_random": ((s0 == 1) & (sr == 0)).sum().item(), "gained_by_random": ((s0 == 0) & (sr == 1)).sum().item()}
            tp_rows.append(r); print(r, flush=True)
            del mapped
        del model, W; torch.cuda.empty_cache()
        pd.DataFrame(tr_rows).to_csv(f_tr, index=False); pd.DataFrame(tp_rows).to_csv(f_tp, index=False)
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
