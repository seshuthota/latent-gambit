"""Exp 29: confirm brake release + value check on fresh puzzles, with paired tests.

Fresh set: puzzles with game histories (data/puzzle_histories.csv, i.e. the sparring-filtered candidate
pool) that are not in the 10k set; 5,000 sampled with seed 1. Settings frozen from Exp 25
(P4 = value-best-of-top-k on the FFN14 top-10-off policy). Note: this pool is harder than the 10k set.
Outputs results/exp29_solve.csv, exp29_mcnemar.csv.
"""
import math, time
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from common import LLL, RESULTS, load_model
import run_exp4b as e4b
import run_exp25 as e25

def main():
    t00 = time.time()
    model = load_model("cuda")
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    top10 = ex2["rank_A"][:10].tolist()
    ten = set(pd.read_csv(LLL / "data/puzzles.csv").PuzzleId)
    pool = pd.read_pickle(LLL / "unfiltered_puzzles.pkl")[["PuzzleId", "Moves", "Rating", "Themes"]]
    pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pool = pool[pool.PuzzleId.isin(pgn.index) & ~pool.PuzzleId.isin(ten)]
    df = pool.sample(n=5000, random_state=1).reset_index(drop=True)
    df["PGN"] = pgn.loc[df.PuzzleId].values
    print(f"fresh pool {len(pool)}, sample {len(df)}, median rating {df.Rating.median()}", flush=True)
    pols = {
        "P0_value_top3": lambda m, b: e4b.decide_topk(m, b, 3),
        "value_top4": lambda m, b: e4b.decide_topk(m, b, 4),
        "value_top5": lambda m, b: e4b.decide_topk(m, b, 5),
        "P4_off_top3": lambda m, b: e25.decide_topk_off(m, b, 3, top10),
        "P4_off_top4": lambda m, b: e25.decide_topk_off(m, b, 4, top10),
        "P4_off_top5": lambda m, b: e25.decide_topk_off(m, b, 5, top10),
        "clean_policy": lambda m, b: e4b.decide_topk(m, b, 1),
    }
    res = {}
    for name, fn in pols.items():
        res[name] = np.asarray(e25.solve(model, df, fn), bool)
        print(f"{name}: {res[name].mean():.4f} ({(time.time() - t00) / 60:.1f} min)", flush=True)
    pd.DataFrame(res).assign(PuzzleId=df.PuzzleId).to_csv(RESULTS / "exp29_solve.csv", index=False)
    rows = []
    for a, b in [("P4_off_top3", "P0_value_top3"), ("P4_off_top3", "value_top4"), ("P4_off_top3", "value_top5"),
                 ("value_top4", "P0_value_top3"), ("value_top5", "P0_value_top3"),
                 ("P4_off_top4", "value_top4"), ("P4_off_top5", "value_top5")]:
        g, l = int((res[a] & ~res[b]).sum()), int((~res[a] & res[b]).sum())
        p = binomtest(g, g + l, 0.5).pvalue if g + l else 1.0
        rows.append({"a": a, "b": b, "a_rate": res[a].mean(), "b_rate": res[b].mean(), "a_only": g, "b_only": l, "p_exact": p})
    m = pd.DataFrame(rows); m.to_csv(RESULTS / "exp29_mcnemar.csv", index=False)
    print(m.round(4).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")

if __name__ == "__main__":
    main()
