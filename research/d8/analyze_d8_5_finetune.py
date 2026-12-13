"""D8.5: fine-tuning (D4.5b) re-analysis from saved per-candidate files (no new inference).

Reviewers asked whether fine-tuning changes the brake specifically or the whole policy. For the base network and
every fine-tune (results of d4/run_d4_5b.py in d4/results/d4_5b/d4_2/<tag>.csv; all 3,383 puzzle and 1,424 game
candidates, no p filter, as in Fig. 4), AUC for "fails" of the brake units, the clean policy (-log p), the policy
without the brake (-log p_off) and the value head (-q). Puzzle AUCs also split by Sandmann et al. source file.
Writes results/d8_5_finetune.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze_d8_3 import pool_forgotten_flags

D8 = Path(__file__).resolve().parent
SRC = D8.parent / "d4/results/d4_5b/d4_2"


def main():
    forg, _ = pool_forgotten_flags()
    rows = []
    for f in sorted(SRC.glob("*.csv")):
        d = pd.read_csv(f)
        tag = f.stem
        frac = "base" if tag == "base" else tag.split("_")[0][1:]
        for src in ("game", "hardpuzzle"):
            q = d[d.src == src]
            parts = [("all", q)]
            if src == "hardpuzzle":
                fl = forg[q.pos.values]
                parts += [("solved", q[~fl]), ("forgotten", q[fl])]
            for part, x in parts:
                y = (1 - x.works).values
                r = dict(tag=tag, frac=frac, src=src, part=part, n=len(x))
                for k, s in (("brake", x.brake), ("policy_clean", -x.lp_clean), ("policy_off", -x.lp_off), ("value", -x.vq)):
                    r[f"auc_{k}"] = roc_auc_score(y, s.values)
                rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(D8 / "results/d8_5_finetune.csv", index=False)
    g = D.groupby(["frac", "src", "part"])[[c for c in D if c.startswith("auc_")]].agg(["min", "max"])
    pd.set_option("display.width", 250)
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
