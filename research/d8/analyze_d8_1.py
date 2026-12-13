"""D8.1 analysis: Lc0 MCTS solve rates on Fresh-1,500 under default vs strict node accounting.

Full-solution solve (any-mate rule, as Table 9) per network x config x node level, with the mean and maximum of
Lc0's reported tree size (info nodes) per search and the share of searches that exceeded the requested budget;
95% bootstrap CIs (2,000 resamples, seed 0). Gate vs MCTS: exact McNemar of the gate (D7.3 part S per-step
results on the same puzzles, rule gate_5_0.05) against each MCTS level. Writes results/d8_1_table.csv.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

D8 = Path(__file__).resolve().parent
sys.path.insert(0, str(D8.parent / "d7"))
sys.path.insert(0, str(D8.parent / "d6"))
import analyze_d7_1 as A  # noqa: E402
import run_d7_1_search as S1  # noqa: E402
from run_d6_2 import rule_move_idx  # noqa: E402

OUT = D8 / "results"


def gate_solved(net):
    g = pd.read_pickle(D8.parent / f"d7/results/d7_3/s_{net}_gate.pkl")
    ok = [o[rule_move_idx(q, "gate_5_0.05")] for q, o in zip(g.q, g.ok)]
    return g.assign(okg=ok).groupby("id").okg.all()


def main():
    P = S1.puzzle_sets()
    rng = np.random.default_rng(0)
    rows = []
    for net in S1.NETS:
        gs = gate_solved(net)
        rows.append(dict(net=net, cfg="gate", nodes=6, n=len(gs), solve=gs.mean()))
        for cfg in ("default", "strict"):
            f = OUT / f"d8_1_{net}_{cfg}.csv"
            if not f.exists():
                continue
            d = A.mate_fix(pd.read_csv(f), P)
            full = d.groupby(["id", "nodes"]).ok.all().unstack()
            info = d.groupby("nodes").info_nodes.agg(["mean", "max"])
            over = d.assign(o=d.info_nodes > d.nodes).groupby("nodes").o.mean()
            for nd in full.columns:
                x = full[nd]
                v = x.values.astype(float)
                bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
                gg = gs.reindex(x.index)
                b, c = int((gg & ~x).sum()), int((~gg & x).sum())
                rows.append(dict(net=net, cfg=cfg, nodes=nd, n=len(v), solve=v.mean(), lo=np.percentile(bs, 2.5),
                                 hi=np.percentile(bs, 97.5), info_nodes_mean=info.loc[nd, "mean"],
                                 info_nodes_max=info.loc[nd, "max"], share_searches_over=over.loc[nd],
                                 gate_only=b, mcts_only=c, p_gate_vs=binomtest(b, b + c).pvalue if b + c else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "d8_1_table.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
