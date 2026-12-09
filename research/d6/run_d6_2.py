"""D6.2: the value-margin gate (D5.4) on all five networks, scored on full puzzle solutions.

Networks: lc0-original (D1 net), BT3-768x15x24h, t3-512x15x16h, t1-512x15x8h, t1-256x10 (D1 Exp 30 set).
Sets (identical to D5.4): the 10k puzzle set; the 5,000 fresh hard-pool puzzles of D5.4 (ids from
d5_4_eval.pkl); the 3,000 fresh CCRL positions of D5.4 (sample_unique_positions seed 21, census FENs removed).

Per network, at every position where we are to move along each puzzle's solution line (and at each CCRL
position): policy top-5 legal moves, the value q = W - L after each (one-move value check, WDL read as
probabilities), and for puzzles whether each candidate is correct (= solution move, or any mate).
Rules, evaluated offline from these tables:
  P            policy top-1
  V_k          value-best of the policy top-k (k = 3, 5)
  gate_k_m     V_k if q(V_k) - q(P) > m else P   (m in 0, 0.05, 0.10)
Pre-registered primary rule: gate_5_0.05 (D5.4's rule; threshold chosen on the D1 net in D5.3 = 0.052),
applied unchanged to the other four nets (no tuning on them).
A puzzle is solved (full PV) if the rule's move is correct at every one of our moves; first-move solve uses
step 0 only. CCRL cost per network: Stockfish depth 16, cp of P minus cp of the rule's move, mean over the
3,000 positions (0 where the move is unchanged), clipped at +-1000.
Outputs: results/d6_2/<net>.pkl, results/d6_2_rules.csv, results/d6_2_mcnemar.csv
"""
import math, pickle, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D6 = Path(__file__).resolve().parent
ROOT = D6.parents[1]
for p in ("d1", "d4", "d5"):
    sys.path.insert(0, str(ROOT / "research" / p))
import d4_common as C4  # noqa: E402
from d4_common import E  # noqa: E402
from common import legal_mask  # noqa: E402
from leela_interp import LeelaBoard  # noqa: E402
from leela_logit_lens.tools.sample_positions import sample_unique_positions  # noqa: E402
from run_exp4 import to_uci  # noqa: E402
import sf  # noqa: E402

RES = D6 / "results"; OUT = RES / "d6_2"; OUT.mkdir(parents=True, exist_ok=True)
NETS = ["lc0-original", "BT3-768x15x24h", "t3-512x15x16h", "t1-512x15x8h", "t1-256x10"]
DEV = "cuda"; K = 5
RULES = ["P", "V_3", "V_5"] + [f"gate_{k}_{m}" for k in (3, 5) for m in (0.0, 0.05, 0.1)]
PRIMARY = "gate_5_0.05"


def build_sets():
    d5 = pd.read_pickle(ROOT / "research/d5/results/d5_4_eval.pkl")
    ten = pd.read_csv(E.LLL / "data/puzzles.csv")
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]].drop_duplicates("PuzzleId").set_index("PuzzleId")
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    fresh_ids = d5[d5.set == "fresh"].id.tolist()
    puz = [("ten", p.PuzzleId, p.PGN, p.Moves) for p in ten.itertuples()]
    puz += [("fresh", i, pgn[i], pool.loc[i, "Moves"]) for i in fresh_ids]
    census = pd.read_pickle(ROOT / "research/d5/results/d5_census.pkl")
    random.seed(21)
    db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=4000, seed=21)
    cf = set(census.fen)
    ccrl = [b for b in db if b.pc_board.fen() not in cf][:3000]   # LeelaBoards with game history, as in D5.4
    assert [b.pc_board.fen() for b in ccrl] == d5[d5.set == "ccrl"].fen.tolist(), "CCRL rebuild differs from D5.4"
    return puz, ccrl


def positions(puz):
    """All our-turn positions along each solution line: (set, id, step, board, solution move)."""
    out = []
    for s, pid, pg, moves in puz:
        mv = moves.split()
        b = LeelaBoard.from_pgn(pg); b.push_uci(mv[0])
        for step, mi in enumerate(range(1, len(mv), 2)):
            out.append((s, pid, step, b.copy(history=8), mv[mi]))
            b.push_uci(mv[mi])
            if mi + 1 < len(mv):
                b.push_uci(mv[mi + 1])
    return out


@torch.no_grad()
def fwd(model, x, bs=128):
    p, v = [], []
    for s in range(0, len(x), bs):
        o = model._model(x[s:s + bs].to(DEV))
        p.append(o[0].float().cpu()); v.append(o[1].float().cpu())
    return torch.cat(p), torch.cat(v)


def wdl_probs(v):
    ok = bool((v >= -1e-4).all() and torch.allclose(v.sum(1), torch.ones(len(v)), atol=1e-3))
    return v if ok else torch.softmax(v, 1), ok


@torch.no_grad()
def analyse(model, boards, sols=None, chunk=400):
    rows = []; probs_flag = []
    for s in range(0, len(boards), chunk):
        cb = boards[s:s + chunk]
        x, legal = E.rows(model, cb); mask = legal_mask(legal)
        lg, _ = fwd(model, x)
        lg = lg.masked_fill(~mask, -math.inf)
        nleg = mask.sum(1)
        top = lg.topk(K, 1).indices
        cands, kids, owner = [], [], []
        for i, b in enumerate(cb):
            ms = []
            for j in range(min(K, int(nleg[i]))):
                u = to_uci(b, top[i, j])
                if u in ms: continue
                ms.append(u)
            cands.append(ms)
            for u in ms:
                c = b.copy(history=8); c.push_uci(u); kids.append(c); owner.append(i)
        xk = torch.cat([model._model.make_inputs(kids[q:q + 256]).cpu().float() for q in range(0, len(kids), 256)])
        _, wv = fwd(model, xk)
        wv, ok = wdl_probs(wv); probs_flag.append(ok)
        q = (wv[:, 2] - wv[:, 0]).numpy()          # after our move the opponent is to move
        k = 0
        for i, b in enumerate(cb):
            qs = q[k:k + len(cands[i])]; k += len(cands[i])
            r = {"cands": cands[i], "q": qs.tolist()}
            if sols is not None:
                sol = sols[s + i]; okc = []
                for u in cands[i]:
                    good = u == sol
                    if not good:
                        c = b.copy(history=8); c.push_uci(u); good = c.pc_board.is_checkmate()
                    okc.append(bool(good))
                r["ok"] = okc
            rows.append(r)
    return rows, all(probs_flag)


def rule_move_idx(cands_q, rule):
    """index into the candidate list"""
    q = np.asarray(cands_q)
    if rule == "P": return 0
    parts = rule.split("_"); k = int(parts[1])
    v = int(np.argmax(q[:k]))
    if rule.startswith("V_"): return v
    m = float(parts[2])
    return v if (v != 0 and q[v] - q[0] > m) else 0


def main():
    t00 = time.time()
    puz, ccrl = build_sets()
    pos = positions(puz)
    print(f"{len(puz)} puzzles, {len(pos)} our-turn positions, {len(ccrl)} CCRL ({(time.time() - t00) / 60:.1f} min)", flush=True)
    for net in NETS:
        f = OUT / f"{net}.pkl"
        if f.exists():
            print(f"{net}: cached", flush=True); continue
        t0 = time.time()
        model, arch, L, mod, hid = C4.load(E.LLL / f"{net}.onnx")
        pr, okp = analyse(model, [p[3] for p in pos], [p[4] for p in pos])
        cr, okc = analyse(model, ccrl)
        P = pd.DataFrame({"set": [p[0] for p in pos], "id": [p[1] for p in pos], "step": [p[2] for p in pos], "sol": [p[4] for p in pos],
                          "cands": [r["cands"] for r in pr], "q": [r["q"] for r in pr], "ok": [r["ok"] for r in pr]})
        Cc = pd.DataFrame({"fen": [b.pc_board.fen() for b in ccrl], "cands": [r["cands"] for r in cr], "q": [r["q"] for r in cr]})
        pickle.dump({"puzzles": P, "ccrl": Cc, "wdl_is_prob": okp and okc}, open(f, "wb"))
        del model; torch.cuda.empty_cache()
        print(f"{net}: done in {(time.time() - t0) / 60:.1f} min (WDL already probabilities: {okp and okc})", flush=True)

    # CCRL Stockfish costs: every move any rule plays, for every net
    D = {net: pickle.load(open(OUT / f"{net}.pkl", "rb")) for net in NETS}
    jobs = set()
    for net in NETS:
        for r in D[net]["ccrl"].itertuples():
            for rule in RULES:
                jobs.add((r.fen, r.cands[rule_move_idx(r.q, rule)]))
    scf = OUT / "sf_ccrl.pkl"
    sc = pickle.load(open(scf, "rb")) if scf.exists() else {}
    todo = sorted(j for j in jobs if j not in sc)
    if todo:
        sc |= sf.score_jobs(todo, depth=16, workers=7, threads=2)
        pickle.dump(sc, open(scf, "wb"))

    rows, solved = [], {}
    for net in NETS:
        P, Cc = D[net]["puzzles"], D[net]["ccrl"]
        for rule in RULES:
            okm = np.array([ok[rule_move_idx(q, rule)] for q, ok in zip(P.q, P.ok)])
            Pm = P.assign(okm=okm)
            full = Pm.groupby(["set", "id"]).okm.all(); first = Pm[Pm.step == 0].set_index(["set", "id"]).okm
            r = {"net": net, "rule": rule}
            for s in ("ten", "fresh"):
                solved[(net, rule, s, "full")] = full.loc[s].values.astype(int)
                solved[(net, rule, s, "first")] = first.loc[s].values.astype(int)
                r[f"full_{s}"] = full.loc[s].mean(); r[f"first_{s}"] = first.loc[s].mean()
            mv = [c[rule_move_idx(q, rule)] for c, q in zip(Cc.cands, Cc.q)]
            p0 = [c[0] for c in Cc.cands]
            cost = [np.clip(sc[(f, a)] - sc[(f, b)], -1000, 1000) for f, a, b in zip(Cc.fen, p0, mv)]
            r["ccrl_changed"] = float(np.mean([a != b for a, b in zip(p0, mv)])); r["ccrl_cost_cp_per_pos"] = float(np.mean(cost))
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(RES / "d6_2_rules.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))

    from scipy.stats import binomtest
    mc = []
    for net in NETS:
        for s in ("ten", "fresh"):
            for kind in ("full", "first"):
                a, b = solved[(net, "P", s, kind)], solved[(net, PRIMARY, s, kind)]
                n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
                c, dd = solved[(net, "V_5", s, kind)], b
                m01, m10 = int(((c == 0) & (dd == 1)).sum()), int(((c == 1) & (dd == 0)).sum())
                mc.append({"net": net, "set": s, "kind": kind, "P": a.mean(), "gate": b.mean(), "V_5": c.mean(),
                           "gate_gained_vs_P": n01, "gate_lost_vs_P": n10, "p_vs_P": binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0,
                           "gate_gained_vs_V5": m01, "gate_lost_vs_V5": m10, "p_vs_V5": binomtest(m01, m01 + m10, 0.5).pvalue if m01 + m10 else 1.0})
    M = pd.DataFrame(mc); M.to_csv(RES / "d6_2_mcnemar.csv", index=False)
    print(M.round(4).to_string(index=False))
    print(f"done {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
