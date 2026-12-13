"""D8.3: re-analysis of saved results for the v1.8 revision (no new inference), plus the D8.2 10k-set results.

For each candidate table (games and puzzles; main network with the group-A brake, t82-swa with its own brake; the
same p >= 5% brake-off filter as Table 4), per Stockfish judgement-depth stratum:
  - AUC for "fails" (cp loss > 50 at depth 16) of: brake, value (-q after the move), policy without the brake
    (-log p_off), clean policy (-log p_clean); 95% bootstrap CIs (2,000 resamples, seed 0);
  - paired bootstrap CIs of AUC(brake) - AUC(value) and AUC(brake) - AUC(policy without brake);
  - "common reference": failures of the stratum against all sound candidates of that source.
Puzzle sets:
  pool      Table 4's hard-pool sample (Exp 31b), split by Sandmann et al. source file (forgotten / solved);
  ten       the 10k set (D8.2), not selected by the network.
Also an absolute-outcome label: a failure whose position after the move is still >= 0 cp for the mover (depth 16).

Writes results/d8_3_auc.csv, results/d8_3_paired.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score  # noqa: F401  (reference implementation)

D8 = Path(__file__).resolve().parent
R = D8.parent
ROOT = R.parent
LLL = ROOT / "leela-logit-lens"
OUT = D8 / "results"
B = 2000
STRATA = [("all", 0, 99), ("J 1-2", 1, 2), ("J 3-6", 3, 6), ("J 7-16", 7, 16)]


def pool_forgotten_flags():
    """Rebuild the Exp 31b hard-pool sample (run_exp31b.main) and mark puzzles from the forgotten file."""
    ten = set(pd.read_csv(LLL / "data/puzzles.csv").PuzzleId)
    fg = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl")
    sv = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl")
    pool = pd.concat([fg, sv])[["PuzzleId", "Moves"]]
    pool = pool[~pool.PuzzleId.isin(ten)].sample(n=6000, random_state=1).reset_index(drop=True)
    return pool.PuzzleId.isin(set(fg.PuzzleId)).values, pool.PuzzleId.values


def tables():
    """name -> candidate DataFrame with columns src, works, J, brake, vq, lp_off, lp_clean, part, sf_move."""
    forg, _ = pool_forgotten_flags()
    dep = pd.read_csv(R / "d6/results/d6_1_depths.csv")
    x31 = pd.read_csv(R / "d1/results/exp31b_moves.csv")[["src", "pos", "uci", "sf_move"]]
    main = dep.merge(x31, on=["src", "pos", "uci"], how="left")
    assert len(main) == len(dep)
    t82 = pd.read_csv(R / "d4/results/d4_2/t82-swa-7464000.csv").merge(
        dep[["src", "pos", "uci", "J"]], on=["src", "pos", "uci"]).merge(x31, on=["src", "pos", "uci"], how="left")
    out = {}
    for name, d in (("main", main), ("t82", t82)):
        d = d.copy()
        d["src"] = d.src.replace({"hardpuzzle": "pool"})
        d["part"] = np.where(d.src == "pool", np.where(forg[d.pos.clip(upper=5999)], "forgotten", "solved"), "")
        out[name] = d
    ten_moves = OUT / "d8_2_ten_moves.csv"
    ten_dep = OUT / "d8_2_ten_depths.csv"
    if ten_dep.exists():
        mv = pd.read_csv(ten_moves)[["pos", "uci", "sf_move"]]
        J = pd.read_csv(ten_dep)[["pos", "uci", "J"]]
        fgids = set(pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").PuzzleId)
        for name, tag in (("main", "lc0-original"), ("t82", "t82-swa-7464000")):
            t = pd.read_csv(OUT / f"d8_2_ten_{tag}.csv").merge(J, on=["pos", "uci"]).merge(mv, on=["pos", "uci"])
            t["src"] = "ten"
            t["part"] = np.where(t.puzzle_id.isin(fgids), "forgotten", "solved")  # membership in Sandmann's forgotten file
            out[name] = pd.concat([out[name], t], ignore_index=True)
    return out


def fast_auc(y, s):
    """Mann-Whitney AUC with average ranks for ties (identical to sklearn's roc_auc_score)."""
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(y, s):
    return fast_auc(y, s) if 0 < y.sum() < len(y) else np.nan


def boot(y, scores, rng):
    """Point AUCs and bootstrap percentile CIs for several scores, plus paired differences, on shared resamples."""
    pts = {k: auc(y, s) for k, s in scores.items()}
    bs = {k: [] for k in scores}
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            for k, s in scores.items():
                bs[k].append(fast_auc(y[i], s[i]))
    bs = {k: np.array(v) for k, v in bs.items()}
    ci = {k: np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan) for k, v in bs.items()}
    return pts, ci, bs


def main():
    rng = np.random.default_rng(0)
    rows, prow = [], []
    for net, d in tables().items():
        d = d[d.lp_off >= np.log(0.05)]
        for src in d.src.unique():
            q = d[d.src == src]
            parts = [("all", q)] + ([(p, q[q.part == p]) for p in ("solved", "forgotten")] if src in ("pool", "ten") else [])
            for part, x0 in parts:
                for lab, lo, hi in STRATA:
                    for ref in (("stratum", "common") if lab != "all" else ("stratum",)):
                        if ref == "stratum":
                            x = x0[x0.J.between(lo, hi)]
                        else:   # failures of this stratum vs all sound candidates
                            x = x0[((x0.works == 0) & x0.J.between(lo, hi)) | (x0.works == 1)]
                        y = (1 - x.works).values
                        if len(x) < 20 or y.sum() < 5 or y.sum() > len(y) - 5:
                            continue
                        sc = {"brake": x.brake.values, "value": -x.vq.values, "policy_off": -x.lp_off.values,
                              "policy_clean": -x.lp_clean.values}
                        pts, ci, bs = boot(y, sc, rng)
                        r = dict(net=net, src=src, part=part, stratum=lab, ref=ref, n=len(x), n_fail=int(y.sum()))
                        for k in sc:
                            r |= {f"auc_{k}": pts[k], f"lo_{k}": ci[k][0], f"hi_{k}": ci[k][1]}
                        rows.append(r)
                        for other in ("value", "policy_off"):
                            dlt = bs["brake"] - bs[other]
                            prow.append(dict(net=net, src=src, part=part, stratum=lab, ref=ref, n=len(x),
                                             comparison=f"brake - {other}", diff=pts["brake"] - pts[other],
                                             lo=np.percentile(dlt, 2.5), hi=np.percentile(dlt, 97.5),
                                             p_le0=float((dlt <= 0).mean())))
            # absolute-outcome share among failures
            f = q[q.works == 0]
            if "sf_move" in f and f.sf_move.notna().any():
                rows.append(dict(net=net, src=src, part="all", stratum="failures still >= 0 cp after move",
                                 ref="share", n=len(f), n_fail=int((f.sf_move >= 0).sum())))
    A = pd.DataFrame(rows); P = pd.DataFrame(prow)
    A.to_csv(OUT / "d8_3_auc.csv", index=False); P.to_csv(OUT / "d8_3_paired.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    cols = ["net", "src", "part", "stratum", "ref", "n", "n_fail", "auc_brake", "lo_brake", "hi_brake", "auc_value",
            "lo_value", "hi_value", "auc_policy_off", "auc_policy_clean"]
    print(A[cols].round(3).to_string(index=False))
    print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
