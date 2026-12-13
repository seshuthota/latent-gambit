"""D8.4: gate results (Table 7) split by Sandmann et al. source file, from saved D6.2 / D6.3 per-puzzle results.

Fresh is a sample of Sandmann et al.'s forgotten U solved sets, which were labelled by lc0-original. Reviewers asked
how much of the gate's gain on Fresh comes from the forgotten part. For each network and set (ten, fresh), full-
solution solve rate of the policy (P) and the gate (gate_5_0.05), on puzzles in the forgotten file vs not.
No new inference. Writes results/d8_4_split.csv.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D8 = Path(__file__).resolve().parent
R = D8.parent
LLL = R.parent / "leela-logit-lens"
sys.path.insert(0, str(R / "d6"))
from run_d6_2 import rule_move_idx  # noqa: E402

SRC = {n: R / f"d6/results/d6_2/{n}.pkl" for n in
       ("lc0-original", "BT3-768x15x24h", "t3-512x15x16h", "t1-512x15x8h", "t1-256x10")}
SRC["t82-swa-7464000"] = R / "d6/results/d6_3/t82-swa-7464000.pkl"


def main():
    fg = set(pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").PuzzleId)
    rows = []
    for net, f in SRC.items():
        P = pickle.load(open(f, "rb"))["puzzles"]
        for rule in ("P", "gate_5_0.05"):
            okm = np.array([ok[rule_move_idx(q, rule)] for q, ok in zip(P.q, P.ok)])
            full = P.assign(okm=okm).groupby(["set", "id"]).okm.all().reset_index()
            full["part"] = np.where(full.id.isin(fg), "forgotten", "solved")
            for (s, part), g in full.groupby(["set", "part"]):
                rows.append(dict(net=net, set=s, part=part, rule=rule, n=len(g), solve=g.okm.mean()))
            for s, g in full.groupby("set"):
                rows.append(dict(net=net, set=s, part="all", rule=rule, n=len(g), solve=g.okm.mean()))
    D = pd.DataFrame(rows)
    W = D.pivot_table(index=["net", "set", "part", "n"], columns="rule", values="solve").reset_index()
    W["gain"] = W["gate_5_0.05"] - W["P"]
    W.to_csv(D8 / "results/d8_4_split.csv", index=False)
    pd.set_option("display.width", 200)
    print(W.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
