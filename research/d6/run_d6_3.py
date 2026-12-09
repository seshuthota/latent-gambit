"""D6.3: D6.1 and D6.2 on Sandmann et al.'s exact network, 768x15x24h-t82-swa-7464000 (mish FFN, 7.46M steps).

(a) Brake AUC by Stockfish judgement depth. Uses the t82 brake scores from D4.2 (results/d4_2/t82-swa-7464000.csv,
    its own top-30 brake, raw-probability value q) joined to D6.1's depths (same 4,807 Exp 31b candidates).
    Main set: t82's own p_off >= 5%, matching D6.1. Also reported at p_off >= 2%, D4.2's filter.
(b) The confident-value gate (gate_5_0.05, unchanged) on the 10k / fresh / CCRL sets of D6.2, scored on full PV and first move.

Reuses run_d6_2 by import. Outputs go to results/d6_3/ and results/d6_3_*.csv. Seeds fixed (bootstrap seed 0)."""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

D6 = Path(__file__).resolve().parent
sys.path.insert(0, str(D6))
import run_d6_2 as R2  # noqa: E402  (also sets up D1/D4 import paths)
from run_d6_2 import C4, E, RULES, PRIMARY, rule_move_idx, sf  # noqa: E402

NET = "t82-swa-7464000"
RES = D6 / "results"; OUT = RES / "d6_3"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def boot_mean(x, B=2000):
    x = np.asarray(x, float); m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def auc_ci(y, s, B=1000):
    a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return a, *np.percentile(bs, [2.5, 97.5])


def part_a():
    dep = pd.read_csv(RES / "d6_1_depths.csv")[["src", "pos", "uci", "J", "works"]]
    t = pd.read_csv(D6.parent / "d4" / "results" / "d4_2" / f"{NET}.csv")
    d = t.merge(dep, on=["src", "pos", "uci"], suffixes=("", "_d6"))
    assert len(d) == len(t) == 4807 and (d.works == d.works_d6).all()
    rows = []
    for thr in (0.05, 0.02):
        s = d[d.lp_off >= np.log(thr)]
        for src in ("game", "hardpuzzle"):
            x0 = s[s.src == src]
            for name, x in (("all", x0), ("shallow (J 1-2)", x0[x0.J.between(1, 2)]),
                            ("medium (J 3-6)", x0[x0.J.between(3, 6)]), ("deep (J 7-16)", x0[x0.J.between(7, 16)])):
                y = (x.works == 0).astype(int).values
                r = dict(p_off_min=thr, src=src, stratum=name, n=len(x), n_unsound=int(y.sum()))
                for k, sc in (("brake", x.brake.values), ("value", -x.vq.values)):
                    r[f"auc_{k}"], r[f"lo_{k}"], r[f"hi_{k}"] = auc_ci(y, sc)
                rows.append(r)
    A = pd.DataFrame(rows); A.to_csv(RES / "d6_3_strata.csv", index=False)
    print(A.round(3).to_string(), flush=True)


def part_b():
    f = OUT / f"{NET}.pkl"
    if not f.exists():
        t0 = time.time()
        puz, ccrl = R2.build_sets(); pos = R2.positions(puz)
        onnx = C4.convert(E.LLL / f"768x15x24h-{NET}.pb.gz")
        model, arch, L, mod, hid = C4.load(onnx)
        print(f"loaded {onnx.name} arch={arch} hidden={hid}", flush=True)
        pr, okp = R2.analyse(model, [p[3] for p in pos], [p[4] for p in pos])
        cr, okc = R2.analyse(model, ccrl)
        P = pd.DataFrame({"set": [p[0] for p in pos], "id": [p[1] for p in pos], "step": [p[2] for p in pos],
                          "sol": [p[4] for p in pos], "cands": [r["cands"] for r in pr], "q": [r["q"] for r in pr],
                          "ok": [r["ok"] for r in pr]})
        Cc = pd.DataFrame({"fen": [b.pc_board.fen() for b in ccrl], "cands": [r["cands"] for r in cr], "q": [r["q"] for r in cr]})
        pickle.dump({"puzzles": P, "ccrl": Cc, "wdl_is_prob": okp and okc}, open(f, "wb"))
        del model; torch.cuda.empty_cache()
        print(f"{NET}: analysed in {(time.time() - t0) / 60:.1f} min (WDL already probabilities: {okp and okc})", flush=True)
    D = pickle.load(open(f, "rb")); P, Cc = D["puzzles"], D["ccrl"]

    scf = OUT / "sf_ccrl.pkl"
    sc = pickle.load(open(R2.OUT / "sf_ccrl.pkl", "rb"))
    if scf.exists(): sc |= pickle.load(open(scf, "rb"))
    jobs = {(r.fen, r.cands[rule_move_idx(r.q, rule)]) for r in Cc.itertuples() for rule in RULES}
    todo = sorted(j for j in jobs if j not in sc)
    print(f"CCRL Stockfish jobs to run: {len(todo)}", flush=True)
    if todo:
        new = sf.score_jobs(todo, depth=16, workers=7, threads=2); sc |= new
        pickle.dump(new, open(scf, "wb"))

    rows, solved = [], {}
    p0 = [c[0] for c in Cc.cands]
    for rule in RULES:
        okm = np.array([o[rule_move_idx(q, rule)] for q, o in zip(P.q, P.ok)])
        Pm = P.assign(okm=okm)
        full = Pm.groupby(["set", "id"]).okm.all(); first = Pm[Pm.step == 0].set_index(["set", "id"]).okm
        r = {"net": NET, "rule": rule}
        for s in ("ten", "fresh"):
            solved[(rule, s, "full")] = full.loc[s].values.astype(int); solved[(rule, s, "first")] = first.loc[s].values.astype(int)
            r[f"full_{s}"] = full.loc[s].mean(); r[f"first_{s}"] = first.loc[s].mean()
        mv = [c[rule_move_idx(q, rule)] for c, q in zip(Cc.cands, Cc.q)]
        cost = [np.clip(sc[(fe, a)] - sc[(fe, b)], -1000, 1000) for fe, a, b in zip(Cc.fen, p0, mv)]
        r["ccrl_changed"] = float(np.mean([a != b for a, b in zip(p0, mv)]))
        r["ccrl_cost_cp"], r["ccrl_cost_lo"], r["ccrl_cost_hi"] = boot_mean(cost)
        rows.append(r)
    Rr = pd.DataFrame(rows); Rr.to_csv(RES / "d6_3_rules.csv", index=False)
    pd.set_option("display.width", 220); print(Rr.round(4).to_string(), flush=True)

    mc = []
    for s in ("ten", "fresh"):
        for kind in ("full", "first"):
            g = solved[(PRIMARY, s, kind)]
            for ref in ("P", "V_5"):
                b = solved[(ref, s, kind)]; gain, loss = int(((g == 1) & (b == 0)).sum()), int(((g == 0) & (b == 1)).sum())
                p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
                m, lo, hi = boot_mean(g - b)
                mc.append(dict(set=s, kind=kind, ref=ref, gate=g.mean(), ref_rate=b.mean(), diff=m, lo=lo, hi=hi,
                               gained=gain, lost=loss, p=p))
    M = pd.DataFrame(mc); M.to_csv(RES / "d6_3_mcnemar.csv", index=False); print(M.round(4).to_string(), flush=True)


if __name__ == "__main__":
    t = time.time()
    part_a()
    part_b()
    print(f"done {(time.time() - t) / 60:.1f} min", flush=True)
