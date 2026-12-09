"""D4.6 analysis: the brake's first appearance in from-scratch Lc0 run 3 (test90).

Reads results/d4_6/{exp30,acts,d4_2}, gate.csv, run3_listing.csv. Per checkpoint: solve rates, A1 size,
A1 recovered by zeroing the own top-30 vs random-30 (Wilson 95% CI on the A1 evaluation half, n = nA - nA//2;
one-sided binomial test of top-30 against the mean random-30 rate), trigger z by square category,
identity of the final net's brake units, and Exp 31b brake/value AUCs with bootstrap CIs.
Writes results/d4_6_table.csv, d4_6_identity.csv, d4_6_auc.csv, figs/d4_6_scratch.png
"""
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


def proportion_confint(k, n, z=1.959964):
    """Wilson score interval"""
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

import d4_common as C

D = C.D4 / "results" / "d4_6"; OUT = C.D4 / "results"; FIG = C.D4 / "figs"
FINAL = "run3_900434"
L = pd.read_csv(D / "run3_listing.csv", names=["number", "run", "sha8", "elo", "games", "blocks", "filters", "date", "sha"]).set_index("number")
L["cum_games"] = L.games.where(L.index > 900000, 0).cumsum()   # self-play games since the re-initialisation


def auc_ci(y, s, B=500, seed=0):
    rng = np.random.default_rng(seed); a = roc_auc_score(y, s); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    tags = sorted(int(f.stem.split("_")[-1]) for f in (D / "exp30").glob("exp30_info_run3_*.json"))
    rows = []
    for n in tags:
        tag = f"run3_{n}"; info = json.loads((D / "exp30" / f"exp30_info_{tag}.json").read_text())
        tk = pd.read_csv(D / "exp30" / f"exp30_topk_{tag}.csv")
        g = lambda s, k, col: tk[(tk.set == s) & (tk.k == k)][col].mean()
        nev = info["nA"] - info["nA"] // 2; top = g("top", 30, "A_flip"); rnd = tk[tk.set.str.startswith("random") & (tk.k == 30)].A_flip.mean()
        k = int(round(top * nev)); lo, hi = proportion_confint(k, nev) if nev else (np.nan, np.nan)
        p = binomtest(k, nev, max(rnd, 1 / max(nev, 1)), alternative="greater").pvalue if nev else np.nan
        rows.append({"number": n, "elo": L.loc[n, "elo"], "cum_games": L.loc[n, "cum_games"], "date": L.loc[n, "date"],
                     "solve1": info["solve1_full"], "solve1_pen": info["solve1_pen"], "nA": info["nA"], "nC": info["nC"],
                     "A1_rec_top30": top, "A1_rec_top30_lo": lo, "A1_rec_top30_hi": hi, "A1_rec_rand30": rnd, "p_top_vs_rand": p,
                     "A1_rec_all_ffn": tk[tk.set == "all_ffn"].A_flip.mean(), "C1_broken_top30": g("top", 30, "C_break"),
                     "D_changed_top30": g("top", 30, "D_changed"), "attr_share_top30": info["attr_share_top30"],
                     "brake_gap_all": info["brake_gap_all"], "t1_enrichment": info["t1_mass_enrichment"],
                     "z_sac": info["trigger_z"]["sac"], "z_cap": info["trigger_z"]["cap"], "z_quiet": info["trigger_z"]["quiet"]})
    T = pd.DataFrame(rows); T.to_csv(OUT / "d4_6_table.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.drop(columns=["date"]).round(3).to_string(index=False))

    idr = []
    if (D / "acts" / f"{FINAL}.pt").exists():
        fin_rank = torch.load(D / "exp30" / f"exp30_rank_{FINAL}.pt", weights_only=False)["rank"][:30]
        fin = torch.load(D / "acts" / f"{FINAL}.pt").float(); fz = (fin - fin.mean(0)) / (fin.std(0) + 1e-6)
        for n in tags:
            tag = f"run3_{n}"; f = D / "acts" / f"{tag}.pt"
            if not f.exists(): continue
            a = torch.load(f).float(); az = (a - a.mean(0)) / (a.std(0) + 1e-6)
            corr = (fz[:, fin_rank].T @ az) / len(az)
            own = torch.load(D / "exp30" / f"exp30_rank_{tag}.pt", weights_only=False)["rank"][:30]
            idr.append({"number": n, "top30_overlap_with_final": len(set(own.tolist()) & set(fin_rank.tolist())),
                        "same_index_corr_mean": corr[torch.arange(30), fin_rank].mean().item(),
                        "best_match_corr_mean": corr.max(1).values.mean().item()})
    I = pd.DataFrame(idr); I.to_csv(OUT / "d4_6_identity.csv", index=False)
    print(I.round(3).to_string(index=False))

    arows = []
    for n in tags:
        f = D / "d4_2" / f"run3_{n}.csv"
        if not f.exists(): continue
        d = pd.read_csv(f)
        for src in ("game", "hardpuzzle"):
            q = d[d.src == src]; y = (1 - q.works).values
            r = {"number": n, "src": src, "n": len(q), "mean_brake": q.brake.mean()}
            for k, s in (("brake", q.brake.values), ("value", -q.vq.values)):
                a, lo, hi = auc_ci(y, s); r |= {f"auc_{k}": a, f"lo_{k}": lo, f"hi_{k}": hi}
            arows.append(r)
    A = pd.DataFrame(arows); A.to_csv(OUT / "d4_6_auc.csv", index=False)
    print(A.round(3).to_string(index=False))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    run = T[T.number > 900000]; ref = T[T.number == 900000]; x = run.number - 900000
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    def ref_line(a, col):
        if len(ref): a.axhline(ref[col].iloc[0], color="#888888", ls="--", lw=1, label="#900000 (pretrained)")
    a = ax[0, 0]; a.plot(x, run.solve1, "o-", label="first move"); a.plot(x, run.solve1_pen, "s--", label="penultimate lens")
    ref_line(a, "solve1"); a.set_title("solve rate (12k hard pool)"); a.legend(fontsize=7)
    a = ax[0, 1]; a.plot(x, run.nA, "o-"); a.set_title("A1 forgotten puzzles (of 12k)")
    a = ax[0, 2]; a.errorbar(x, run.A1_rec_top30, yerr=[run.A1_rec_top30 - run.A1_rec_top30_lo, run.A1_rec_top30_hi - run.A1_rec_top30], fmt="o-", label="own top-30")
    a.plot(x, run.A1_rec_rand30, "x:", label="random 30"); ref_line(a, "A1_rec_top30"); a.set_title("A1 recovered by zeroing 30 FFN14 units"); a.legend(fontsize=7)
    a = ax[1, 0]; a.plot(x, run.z_sac, "o-", label="sacrifice sq"); a.plot(x, run.z_cap, "s--", label="capture sq"); a.plot(x, run.z_quiet, "^:", label="quiet sq")
    a.set_title("brake trigger z by square"); a.legend(fontsize=7)
    a = ax[1, 1]
    if len(I):
        ii = I[I.number > 900000].merge(L[["cum_games"]], left_on="number", right_index=True)
        a.plot(ii.number - 900000, ii.best_match_corr_mean, "o-", label="best-match corr"); a.plot(ii.number - 900000, ii.top30_overlap_with_final / 30, "^:", label="top-30 overlap / 30")
    a.set_title(f"identity of final ({FINAL}) brake units"); a.legend(fontsize=7)
    a = ax[1, 2]
    if len(A):
        for src, mk in (("game", "o-"), ("hardpuzzle", "s--")):
            q = A[(A.src == src) & (A.number > 900000)].merge(L[["cum_games"]], left_on="number", right_index=True)
            a.errorbar(q.number - 900000, q.auc_brake, yerr=[q.auc_brake - q.lo_brake, q.hi_brake - q.auc_brake], fmt=mk, label=f"brake, {src}")
        a.axhline(0.5, color="k", lw=0.6)
    a.set_title("Exp 31b AUC: flags unsound sacrifices"); a.legend(fontsize=7)
    for a in ax.flat: a.set_xlabel("net number - 900000 (run 3)")
    fig.tight_layout(); fig.savefig(FIG / "d4_6_scratch.png", dpi=110)
    print("wrote figs/d4_6_scratch.png")


if __name__ == "__main__":
    main()
