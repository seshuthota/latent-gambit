"""Rescore the matched-budget table (D7.3 part S) and the k-sweep (part K) with one scoring rule: a move counts as
correct if it is the solution move or any checkmating move. That is the rule of the gate/policy scorer
(run_d6_2.analyse) and of analyze_d7_1.mate_fix. run_d7_3_batch.part_s/part_k scored engine moves by the exact
solution move only. Saved engine moves only; nothing is re-run.

Writes results/d7_3_six_mate.csv and results/d7_3_ksweep_mate.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from run_d7_3_batch import OUT, D7, R2  # sets sys.path for the d6 helpers
import analyze_d7_1 as A
import run_d7_1_search as S1

P = S1.puzzle_sets()


def solved_mate(f):
    d = A.mate_fix(pd.read_csv(f), P)
    full = d.groupby(["set", "id", "nodes"]).ok.all().rename("full")
    first = d[d.step == 0].set_index(["set", "id", "nodes"]).ok.rename("first")
    return pd.concat([full, first], axis=1).reset_index()


def six():
    rows = []
    for net in S1.NETS:
        s = solved_mate(OUT / f"s_{net}_orig.csv")
        ids = sorted(s.id.unique())
        for nd, d in s.groupby("nodes"):
            rows.append({"net": net, "method": f"MCTS {nd} nodes", "_full": d.set_index("id").full.loc[ids]})
        a1 = solved_mate(S1.OUT / f"a1_{net}_orig.csv"); a2 = solved_mate(S1.OUT / f"a2_{net}_orig.csv")
        for nd, src in ((1, a1), (16, a2)):
            d = src[(src.set == "fresh") & (src.nodes == nd)].set_index("id").loc[ids]
            rows.append({"net": net, "method": f"MCTS {nd} nodes", "_full": d.full})
        G = pd.read_pickle(OUT / f"s_{net}_gate.pkl")
        for rule, name in (("P", "policy (1 pass)"), ("gate_5_0.05", "gate (<= 6 passes)")):
            okm = np.array([o[R2.rule_move_idx(q, rule)] for q, o in zip(G.q, G.ok)])
            rows.append({"net": net, "method": name, "_full": G.assign(okm=okm).groupby("id").okm.all().loc[ids]})
    out = []; rng = np.random.default_rng(0)  # same bootstrap as run_d7_3_batch.part_s
    for net in S1.NETS:
        R = [r for r in rows if r["net"] == net]
        gate = next(r for r in R if r["method"].startswith("gate"))["_full"]
        for r in R:
            a = r["_full"].astype(int).values; b = gate.loc[r["_full"].index].astype(int).values
            bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
            n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
            out.append({"net": net, "method": r["method"], "n": len(a), "full": a.mean(),
                        "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "gate_only": n01, "method_only": n10,
                        "p_vs_gate": binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0})
    T = pd.DataFrame(out); T.to_csv(D7 / "results" / "d7_3_six_mate.csv", index=False)
    print(T.round(4).to_string())


def ksweep():
    out = []
    for net in S1.NETS:
        o = solved_mate(OUT / f"k_{net}_orig.csv").query("nodes == 1").set_index(["set", "id"])
        for k in (30, 60, 100, 200):
            for p in ("top", "rand"):
                s = solved_mate(OUT / f"k_{net}_{p}{k}.csv").query("nodes == 1").set_index(["set", "id"]).loc[o.index]
                a, b = o.loc["fresh"].full.values, s.loc["fresh"].full.values
                out.append({"net": net, "variant": f"{p}{k}", "gain": b.mean() - a.mean(),
                            "fixed": int((~a & b).sum()), "broken": int((a & ~b).sum())})
    T = pd.DataFrame(out); T.to_csv(D7 / "results" / "d7_3_ksweep_mate.csv", index=False)
    print(T.round(4).to_string())


if __name__ == "__main__":
    six(); ksweep()
