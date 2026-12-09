"""Figure for D4.5: brake AUCs, solve rates and CCRL cost for base / puzzle-FT / control-FT."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
D = Path(__file__).parent
st = pd.read_csv(D / "results/d4_5_stats.csv"); S = pd.read_csv(D / "results/d4_5_summary.csv").set_index("tag")
tags = ["base", "puzzle", "control"]; col = {"base": "#555555", "puzzle": "#d95f02", "control": "#1b9e77"}
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
a = st[(st.kind == "auc") & (st.units == "base") & (st.score == "brake")]
for j, src in enumerate(["game", "hardpuzzle"]):
    for i, t in enumerate(tags):
        r = a[(a.tag == t) & (a.src == src)].iloc[0]
        ax[0].bar(j * 4 + i, r.val, color=col[t], yerr=[[r.val - r.lo], [r.hi - r.val]], label=t if j == 0 else None)
ax[0].axhline(0.5, color="k", lw=0.6); ax[0].set_xticks([1, 5]); ax[0].set_xticklabels(["engine games", "hard puzzles"])
ax[0].set_ylim(0.4, 1); ax[0].set_title("D1 brake units: AUC flagging unsound sacrifices"); ax[0].legend()
for j, c in enumerate(["solve1_ten", "solve1_heldout"]):
    for i, t in enumerate(tags):
        ax[1].bar(j * 4 + i, S.loc[t, c], color=col[t])
ax[1].set_xticks([1, 5]); ax[1].set_xticklabels(["10k set", "6k held-out"]); ax[1].set_ylim(0.4, 1); ax[1].set_title("first-move solve rate")
for i, t in enumerate(tags):
    ax[2].bar(i, S.loc[t, "ccrl_cost_cp_per_pos"], color=col[t])
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(tags); ax[2].set_title("CCRL normal play: SF cost vs base (cp/position)")
fig.tight_layout(); fig.savefig(D / "figs/d4_5_finetune.png", dpi=110)
