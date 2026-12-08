"""D3.3: what do the universal units do?

Clusters: T82 units whose best match is r >= 0.6 in all four other nets (the matched unit per net);
top 50 by min r. Plus 20 random alive T82 units with their best matches as controls.
Per cluster and network:
  causal: zero the unit on all squares; policy KL(clean || ablated) and top-1 change on 2,000 CCRL
          positions; change in first-move solve on 2,000 hard-pool puzzles.
  where:  correlation of the unit's activation with per-token chess features (D3.1 tokens), and mean
          activation per Exp 30 square category (sac / cap / quiet / none).
H3.2: universality percentile of each net's D1 brake units (Exp 30 top-30).
H3.3: first-order causal size of every unit (mean |a * d margin / d a| summed over squares, margin =
      top-1 minus top-2 logit, 2,000 CCRL positions), Spearman vs universality, per net.
Outputs results/d3_clusters.csv, d3_cluster_effects.csv, d3_cluster_features.csv, d3_brake_univ.csv,
d3_attr_all.csv, d3_h33.csv
"""
import math, time
import chess
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from run_d3_1 import RES, NETS, SHORT, positions, E, C4
from common import legal_mask
from leela_interp.core.leela_board import idx2sq
import run_exp30 as e30

DEV = "cuda"
VALS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def token_features(pos_df, sq):
    rows = []
    for i, fen in enumerate(pos_df.fen):
        b = chess.Board(fen); us, them = b.turn, not b.turn
        legal = list(b.legal_moves)
        tgt = {m.to_square for m in legal}
        capt = {m.to_square for m in legal if b.is_capture(m)}
        chk = {m.to_square for m in legal if b.gives_check(m)}
        ku, kt = b.king(us), b.king(them)
        for idx in sq[i].tolist():
            s = chess.parse_square(idx2sq(idx, b.turn))
            p = b.piece_at(s)
            r = {"own_" + chess.piece_symbol(t).upper(): 0 for t in range(1, 7)}
            r |= {"opp_" + chess.piece_symbol(t).upper(): 0 for t in range(1, 7)}
            r["empty"] = int(p is None)
            if p is not None:
                r[("own_" if p.color == us else "opp_") + p.symbol().upper()] = 1
            r |= {"att_us": len(b.attackers(us, s)), "att_them": len(b.attackers(them, s)),
                  "move_target": int(s in tgt), "capture_target": int(s in capt), "check_target": int(s in chk),
                  "own_kzone": int(ku is not None and chess.square_distance(s, ku) <= 1),
                  "opp_kzone": int(kt is not None and chess.square_distance(s, kt) <= 1),
                  "rel_rank": chess.square_rank(s) if us == chess.WHITE else 7 - chess.square_rank(s),
                  "src_puzzle": int(pos_df.src.iloc[i] == "puzzle")}
            rows.append(r)
    return pd.DataFrame(rows)


def cats_for(boards, sq):
    out = []
    for b, s in zip(boards, sq):
        c = e30.sac_categories(b)
        out.append([c[j] for j in s.tolist()])
    return np.array(out).reshape(-1)


@torch.no_grad()
def policy(model, mod, x, legal, units=None, bs=128):
    out = []
    for s in range(0, len(x), bs):
        h = None
        if units is not None:
            u = torch.as_tensor(units, device=DEV)
            def hook(m, i, o):
                o = o.clone(); B = o.shape[0] // 64 if o.ndim == 2 else o.shape[0]
                v = o.reshape(B, 64, -1); v[..., u] = 0; return v.reshape(o.shape)
            h = mod.register_forward_hook(hook)
        try:
            out.append(model._model(x[s:s + bs].to(DEV))[0].float().cpu())
        finally:
            if h: h.remove()
    return torch.log_softmax(torch.cat(out).masked_fill(~legal_mask(legal), -math.inf), 1)


def attr_all(model, mod, x, legal, bs=64):
    """first-order effect size per unit: mean over positions of |sum_squares a * d(margin)/da|"""
    acc = torch.zeros(1024); n = 0
    mask = legal_mask(legal)
    for s in range(0, len(x), bs):
        store = {}
        def keep(m, i, o):
            a = o.detach().requires_grad_(True); store["a"] = a; return a
        h = mod.register_forward_hook(keep)
        with torch.enable_grad():
            lg = model._model(x[s:s + bs].to(DEV))[0].float().masked_fill(~mask[s:s + bs].to(DEV), -1e9)
            t2 = lg.topk(2, 1)
            (t2.values[:, 0] - t2.values[:, 1]).sum().backward()
        h.remove()
        a = store["a"]; B = lg.shape[0]
        acc += (a.grad * a).detach().reshape(B, 64, -1).sum(1).abs().sum(0).float().cpu(); n += B
    return (acc / n).numpy()


def main():
    t0 = time.time()
    corr = torch.load(RES / "d3_corr.pt")
    U = pd.read_csv(RES / "d3_unit_scores.csv")
    others = [n for n in NETS if n != "lc0-original"]
    best = {b: corr[("lc0-original", b)].max(1) for b in others}
    rmin = torch.stack([best[b].values for b in others], 1).min(1).values
    alive = U[(U.net == "T82")].alive.values
    order = torch.argsort(rmin, descending=True)
    top = [int(u) for u in order if rmin[u] >= 0.6 and alive[u]][:50]
    rng = np.random.default_rng(0)
    pool_alive = [u for u in range(1024) if alive[u] and u not in top]
    rand = rng.choice(pool_alive, 20, replace=False).tolist()
    cl = []
    for kind, lst in (("universal", top), ("random", rand)):
        for u in lst:
            r = {"cluster": f"{kind[0]}{u}", "kind": kind, "T82": u, "rmin": rmin[u].item()}
            for b in others:
                r[SHORT[b]] = int(best[b].indices[u]); r[f"r_{SHORT[b]}"] = best[b].values[u].item()
            cl.append(r)
    CL = pd.DataFrame(cl); CL.to_csv(RES / "d3_clusters.csv", index=False)
    print(f"{len(top)} universal clusters (r>=0.6 in all 4)", flush=True)

    # ---- inputs
    P = positions()
    pos_df = pd.read_pickle(RES / "d3_positions.pkl")
    sq = torch.load(RES / "d3_tokens.pt")
    ccrl = [i for i, (s, _, _) in enumerate(P) if s == "ccrl"][:2000]
    puz = [i for i, (s, _, _) in enumerate(P) if s == "puzzle"][:2000]
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")]).set_index("PuzzleId")["Moves"]
    sol = [P[i][2].batch_uci2idx([pool[P[i][1]].split()[1]])[0] for i in puz]
    sol = torch.tensor(sol)

    # ---- where: token features (T82 anchor + each net's matched unit)
    tf = token_features(pos_df, sq)
    cats = cats_for([b for _, _, b in P], sq)
    feat_rows = []
    acts = {n: torch.load(RES / f"acts_{n}.pt") for n in NETS}
    F = tf.values.astype(np.float64); Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
    for r in CL.itertuples():
        for n in NETS:
            u = r.T82 if n == "lc0-original" else int(CL.loc[r.Index, SHORT[n]])
            a = acts[n][:, int(u)].float().numpy().astype(np.float64)
            az = (a - a.mean()) / (a.std() + 1e-9)
            cr = (Fz * az[:, None]).mean(0)
            row = {"cluster": r.cluster, "net": SHORT[n], "unit": int(u)}
            row |= {f"r_{c}": cr[j] for j, c in enumerate(tf.columns)}
            m = a.mean() + 1e-9
            row |= {f"enr_{c}": a[cats == c].mean() / m for c in ("sac", "cap", "quiet", "none")}
            feat_rows.append(row)
    FT = pd.DataFrame(feat_rows); FT.to_csv(RES / "d3_cluster_features.csv", index=False)
    del acts
    print(f"features done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    # ---- causal + attribution, per network
    eff, attrs = [], []
    for n in NETS:
        model, arch, L, mod, hid = C4.load(E.LLL / f"{n}.onnx")
        xc, lc = E.rows(model, [P[i][2] for i in ccrl])
        xp, lp_ = E.rows(model, [P[i][2] for i in puz])
        base_c = policy(model, mod, xc, lc); base_p = policy(model, mod, xp, lp_)
        top_c = base_c.argmax(1); solved0 = (base_p.argmax(1) == sol).float()
        for r in CL.itertuples():
            u = r.T82 if n == "lc0-original" else int(CL.loc[r.Index, SHORT[n]])
            ab_c = policy(model, mod, xc, lc, units=[u]); ab_p = policy(model, mod, xp, lp_, units=[u])
            pc = base_c.exp()
            kl = torch.where(pc > 0, pc * (base_c - ab_c), torch.zeros_like(pc)).sum(1)
            eff.append({"cluster": r.cluster, "kind": r.kind, "net": SHORT[n], "unit": u,
                        "kl_ccrl": kl.mean().item(), "top1_change_ccrl": (ab_c.argmax(1) != top_c).float().mean().item(),
                        "dsolve_puzzle": ((ab_p.argmax(1) == sol).float() - solved0).mean().item()})
        a = attr_all(model, mod, xc, lc)
        for u in range(1024):
            attrs.append({"net": SHORT[n], "unit": u, "attr_abs": float(a[u])})
        del model; torch.cuda.empty_cache()
        print(f"{n}: causal done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    EF = pd.DataFrame(eff); EF.to_csv(RES / "d3_cluster_effects.csv", index=False)
    AT = pd.DataFrame(attrs); AT.to_csv(RES / "d3_attr_all.csv", index=False)

    # ---- H3.2 brake universality, H3.3 spearman
    rows = []
    D1R = C4.ROOT / "research/d1/results"
    UA = U.merge(AT, on=["net", "unit"])
    h33 = []
    for n in NETS:
        u = UA[(UA.net == SHORT[n]) & UA.alive]
        brake = torch.load(D1R / f"exp30_rank_{n}.pt", weights_only=False)["rank"][:30].tolist()
        pct = u.univ_real.rank(pct=True)
        b = u[u.unit.isin(brake)]
        rows.append({"net": SHORT[n], "brake_univ_median": b.univ_real.median(), "all_univ_median": u.univ_real.median(),
                     "brake_pct_median": pct[b.index].median(), "brake_in_top_decile": int((pct[b.index] >= 0.9).sum()),
                     "brake_univ_rot_median": b.univ_rot.median()})
        rho, p = spearmanr(u.univ_real, u.attr_abs)
        rho2, p2 = spearmanr(u.meanbest_real, u.attr_abs)
        h33.append({"net": SHORT[n], "rho_univ_attr": rho, "p": p, "rho_meanbest_attr": rho2, "p2": p2, "n": len(u)})
    pd.DataFrame(rows).to_csv(RES / "d3_brake_univ.csv", index=False)
    pd.DataFrame(h33).to_csv(RES / "d3_h33.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print(pd.DataFrame(h33).round(3).to_string(index=False))
    print(EF.groupby(["kind", "net"])[["kl_ccrl", "top1_change_ccrl", "dsolve_puzzle"]].mean().round(4))
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
