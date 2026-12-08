"""D4 analysis: brake across run-1 training (D4.1), its knowledge (D4.2), self-play base rate (D4.3).

Reads results/exp30/*, results/acts/*, results/d4_2/*, results/d4_3_summary.csv, results/d4_checkpoints.csv.
Writes results/d4_1_table.csv, d4_1_identity.csv, d4_2_auc.csv, d4_3_corr.csv, figs/d4_*.png
"""
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import d4_common as C

RES = C.D4 / "results"; FIG = C.D4 / "figs"; FIG.mkdir(exist_ok=True)
FINAL = "run1_826344"


def auc_ci(y, s, B=1000, seed=0):
    rng = np.random.default_rng(seed); a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    ck = pd.read_csv(RES / "d4_checkpoints.csv")
    tags = [(f"run1_{r.number}", r.steps, r.elo, r.date) for r in ck.itertuples()] + [("t82-swa-7464000", 7464000, np.nan, "swa")]
    rows = []
    for tag, steps, elo, date in tags:
        f = RES / "exp30" / f"exp30_info_{tag}.json"
        if not f.exists(): continue
        info = json.loads(f.read_text()); tk = pd.read_csv(RES / "exp30" / f"exp30_topk_{tag}.csv")
        g = lambda s, k, col: tk[(tk.set == s) & (tk.k == k)][col].mean()
        rnd = tk[tk.set.str.startswith("random") & (tk.k == 30)]
        rows.append({"tag": tag, "steps": steps, "elo": elo, "date": date, "solve1": info["solve1_full"], "solve1_pen": info["solve1_pen"],
                     "nA": info["nA"], "nC": info["nC"], "A1_recovered_top30": g("top", 30, "A_flip"),
                     "A1_recovered_rand30": rnd.A_flip.mean(), "C1_broken_top30": g("top", 30, "C_break"),
                     "D_changed_top30": g("top", 30, "D_changed"), "A1_recovered_all": g("all_ffn", 1024, "A_flip"),
                     "attr_share_top30": info["attr_share_top30"], "brake_gap_all": info["brake_gap_all"],
                     "brake_gap_t1only": info["brake_gap_t1only"], "t1_enrichment": info["t1_mass_enrichment"],
                     "z_sac": info["trigger_z"]["sac"], "z_cap": info["trigger_z"]["cap"], "z_quiet": info["trigger_z"]["quiet"]})
    T = pd.DataFrame(rows); T.to_csv(RES / "d4_1_table.csv", index=False)
    print(T.round(3).to_string(index=False))

    # identity of the brake units across training
    fin_rank = torch.load(RES / "exp30" / f"exp30_rank_{FINAL}.pt", weights_only=False)["rank"][:30]
    fin = torch.load(RES / "acts" / f"{FINAL}.pt").float()
    fz = (fin - fin.mean(0)) / (fin.std(0) + 1e-6)
    idr = []
    for tag, steps, _, _ in tags:
        f = RES / "acts" / f"{tag}.pt"
        if not f.exists(): continue
        a = torch.load(f).float(); az = (a - a.mean(0)) / (a.std(0) + 1e-6)
        corr = (fz[:, fin_rank].T @ az) / len(az)          # (30, 1024)
        own = torch.load(RES / "exp30" / f"exp30_rank_{tag}.pt", weights_only=False)["rank"][:30]
        best = corr.max(1)
        idr.append({"tag": tag, "steps": steps, "top30_overlap_with_final": len(set(own.tolist()) & set(fin_rank.tolist())),
                    "same_index_corr_mean": corr[torch.arange(30), fin_rank].mean().item(),
                    "best_match_corr_mean": best.values.mean().item(),
                    "best_match_is_same_index": (best.indices == fin_rank).float().mean().item(),
                    "best_match_in_own_top30": float(np.mean([int(i) in set(own.tolist()) for i in best.indices]))})
    I = pd.DataFrame(idr); I.to_csv(RES / "d4_1_identity.csv", index=False)
    print(I.round(3).to_string(index=False))

    # D4.2 AUCs
    arows = []
    for tag, steps, _, _ in tags:
        f = RES / "d4_2" / f"{tag}.csv"
        if not f.exists(): continue
        d = pd.read_csv(f)
        for src in ("game", "hardpuzzle"):
            q = d[d.src == src]; y = (1 - q.works).values
            r = {"tag": tag, "steps": steps, "src": src, "n": len(q), "mean_brake": q.brake.mean(),
                 "mean_brake_unsound": q.brake[y == 1].mean(), "mean_brake_sound": q.brake[y == 0].mean()}
            for k, s in (("brake", q.brake.values), ("value", -q.vq.values), ("lp_off", -q.lp_off.values), ("lp_clean", -q.lp_clean.values)):
                a, lo, hi = auc_ci(y, s, B=500); r |= {f"auc_{k}": a, f"lo_{k}": lo, f"hi_{k}": hi}
            arows.append(r)
    A = pd.DataFrame(arows); A.to_csv(RES / "d4_2_auc.csv", index=False)
    print(A[["tag", "src", "n", "mean_brake", "auc_brake", "lo_brake", "hi_brake", "auc_value", "auc_lp_off"]].round(3).to_string(index=False))

    # D4.3 base rate vs brake strength
    f = RES / "d4_3_summary.csv"
    if f.exists():
        S = pd.read_csv(f).merge(T, on="tag")
        ag = A[A.src == "game"][["tag", "mean_brake", "auc_brake"]].rename(columns={"mean_brake": "game_mean_brake", "auc_brake": "game_auc_brake"})
        S = S.merge(ag, on="tag", how="left")
        S.to_csv(RES / "d4_3_merged.csv", index=False)
        run = S[S.tag.str.startswith("run1")]
        crows = []
        for x in ("sac_works_rate", "mean_sac_mass", "frac_pos_with_sac"):
            for yv in ("A1_recovered_top30", "brake_gap_all", "game_mean_brake", "game_auc_brake", "steps"):
                rho, p = spearmanr(run[x], run[yv]); crows.append({"x": x, "y": yv, "rho": rho, "p": p, "n": len(run)})
        Cc = pd.DataFrame(crows); Cc.to_csv(RES / "d4_3_corr.csv", index=False)
        print(S[["tag", "steps", "n_sac_played", "sac_works_rate", "mean_sac_mass", "game_mean_brake", "A1_recovered_top30"]].round(3).to_string(index=False))
        print(Cc.round(3).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    run = T[T.tag.str.startswith("run1")].sort_values("steps"); ref = T[~T.tag.str.startswith("run1")]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    def pl(a, col, lab, refcol=True):
        a.plot(run.steps / 1e6, run[col], "o-"); a.set_title(lab); a.set_xlabel("training steps (M)")
        if refcol and len(ref): a.plot(ref.steps / 1e6, ref[col], "r*", ms=10, label="t82-swa-7464000"); a.legend(fontsize=7)
    pl(ax[0, 0], "solve1", "first-move solve (12k hard pool)")
    ax[0, 0].plot(run.steps / 1e6, run.solve1_pen, "s--", label="penultimate lens"); ax[0, 0].legend(fontsize=7)
    pl(ax[0, 1], "nA", "forgotten puzzles A1 (of 12k)")
    pl(ax[0, 2], "A1_recovered_top30", "A1 recovered by zeroing own top-30")
    ax[0, 2].plot(run.steps / 1e6, run.A1_recovered_rand30, "x:", label="random 30"); ax[0, 2].legend(fontsize=7)
    pl(ax[1, 0], "brake_gap_all", "brake effect on gap (A1 eval)")
    if len(I):
        ii = I[I.tag.str.startswith("run1")].sort_values("steps")
        ax[1, 1].plot(ii.steps / 1e6, ii.same_index_corr_mean, "o-", label="same index")
        ax[1, 1].plot(ii.steps / 1e6, ii.best_match_corr_mean, "s--", label="best match")
        ax[1, 1].plot(ii.steps / 1e6, ii.top30_overlap_with_final / 30, "^:", label="top-30 overlap / 30")
        ax[1, 1].set_title("final brake units: identity across training"); ax[1, 1].legend(fontsize=7); ax[1, 1].set_xlabel("training steps (M)")
    if len(A):
        for src, mk in (("game", "o-"), ("hardpuzzle", "s--")):
            q = A[(A.src == src) & A.tag.str.startswith("run1")].sort_values("steps")
            ax[1, 2].plot(q.steps / 1e6, q.auc_brake, mk, label=f"brake {src}")
            ax[1, 2].plot(q.steps / 1e6, q.auc_value, mk, alpha=0.45, label=f"value {src}")
        ax[1, 2].axhline(0.5, c="0.6", lw=0.8); ax[1, 2].set_title("AUC flagging unsound sacrifices"); ax[1, 2].legend(fontsize=7)
        ax[1, 2].set_xlabel("training steps (M)")
    fig.tight_layout(); fig.savefig(FIG / "d4_training_curves.png", dpi=120)


if __name__ == "__main__":
    main()
