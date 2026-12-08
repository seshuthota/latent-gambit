"""Experiment 8d: heterogeneity. Does look-ahead feed the brake in some puzzles?

For every A eval puzzle, switch off the L12H12 + L13H3 t1->t3 entries ("cut both") and measure
the change in the brake's effect readout M at t1. The average change is small (Exp 7), but that
could hide a coupled subgroup.

We describe the distribution of dM, split the most-coupled quartile from the rest, and compare
themes, rating, PV length, T being a capture/check, and the share of the brake effect carried by
the king-attack (18, 554, 588) vs capture (419, 426, 804, 331, 300) families. A one- vs
two-component Gaussian mixture BIC is reported as a crude bimodality check.

Outputs:
  results/exp8d_coupling.csv  per puzzle
  results/exp8d_summary.csv   distribution / group comparison / themes / mixture
  results/exp8d_themes.csv    theme prevalence in coupled vs rest
"""
import argparse
import time

import chess
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.mixture import GaussianMixture

from common import LLL, RESULTS, load_model
from leela_interp import LeelaBoard
from run_exp2 import NeuronOff
import run_exp8_common as c8

KING = (18, 554, 588)
CAPTURE = (419, 426, 804, 331, 300)


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s if s else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    w = torch.load(RESULTS / "exp8a_attr.pt", weights_only=False)["w"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    g = c8.prepare("A", split, fp)
    run = c8.BrakeRun(model, brake, w)
    N = len(g["x"])

    M0, gap0, a0 = run(g)
    cuts = {(12, 12): g["t3"], (13, 3): g["t3"]}
    M1, gap1, a1 = run(g, cuts=cuts, bs=args.bs)
    dM = (M1 - M0)
    dgap = (gap1 - gap0)
    print(f"n={N}  mean M {M0.mean():.1f}  dM {dM.mean():+.3f} ({100 * dM.mean() / M0.mean():+.1f}%)  "
          f"dgap {dgap.mean():+.3f}", flush=True)

    # Validate the readout per puzzle: the real brake effect is gap(brake off) - gap(brake on).
    # Its change under the cut should track dM if M is a good effect proxy.
    with NeuronOff(model, brake):
        _, gap_off, _ = run(g)
        _, gap_cut_off, _ = run(g, cuts=cuts)
    brake_effect = gap_off - gap0
    brake_effect_cut = gap_cut_off - gap1
    d_brake_effect = brake_effect_cut - brake_effect
    print(f"[validate] mean brake effect {brake_effect.mean():+.3f} -> {brake_effect_cut.mean():+.3f}; "
          f"corr(dM, d_brake_effect) = {np.corrcoef(dM, d_brake_effect)[0, 1]:.3f}", flush=True)

    # per-puzzle features
    r = torch.arange(N)
    a_t1 = a0[r, g["t1"]].numpy()
    w_np = w.numpy()
    fam = {"king": [brake.index(i) for i in KING if i in brake],
           "capture": [brake.index(i) for i in CAPTURE if i in brake]}
    fam["other"] = [j for j in range(len(brake)) if j not in fam["king"] + fam["capture"]]
    M_fam = {k: a_t1[:, v] @ w_np[v] for k, v in fam.items()}

    boards, pv_len, is_cap, is_check, T_uci = [], [], [], [], []
    for pid in g["ids"]:
        b = LeelaBoard.from_pgn(hist[pid])
        b.push_uci(fp.Moves[pid].split(" ")[0])
        T = fp.Moves[pid].split(" ")[1]
        mv = chess.Move.from_uci(T)
        is_cap.append(bool(b.pc_board.is_capture(mv)))
        is_check.append(bool(b.pc_board.gives_check(mv)))
        pv_len.append(len(fp.principal_variation[pid]))
        T_uci.append(T)

    df = pd.DataFrame({
        "PuzzleId": g["ids"], "themes": g["themes"], "rating": g["rating"].numpy(),
        "pv_len": pv_len, "T": T_uci, "is_capture": is_cap, "is_check": is_check,
        "M_clean": M0.numpy(), "M_cut": M1.numpy(), "dM": dM.numpy(),
        "dM_pct": 100 * dM.numpy() / M0.numpy(), "gap_clean": gap0.numpy(), "gap_cut": gap1.numpy(),
        "dgap": dgap.numpy(), "brake_effect": brake_effect.numpy(),
        "brake_effect_cut": brake_effect_cut.numpy(), "d_brake_effect": d_brake_effect.numpy(),
        "share_king": M_fam["king"] / (M0.numpy() + 1e-12),
        "share_capture": M_fam["capture"] / (M0.numpy() + 1e-12),
        "share_other": M_fam["other"] / (M0.numpy() + 1e-12),
    })
    q25 = df.dM.quantile(0.25)
    df["coupled"] = df.dM <= q25
    df.to_csv(RESULTS / "exp8d_coupling.csv", index=False)

    # distribution
    d = df.dM.values
    dist = [
        ("mean", np.mean(d)), ("sd", np.std(d, ddof=1)), ("min", np.min(d)), ("q10", np.quantile(d, .1)),
        ("q25", q25), ("median", np.median(d)), ("q75", np.quantile(d, .75)), ("q90", np.quantile(d, .9)),
        ("max", np.max(d)), ("skew", stats.skew(d)), ("excess_kurtosis", stats.kurtosis(d)),
        ("frac_negative", float((d < 0).mean())), ("frac_below_-10pct", float((df.dM_pct < -10).mean())),
        ("frac_below_-25pct", float((df.dM_pct < -25).mean())),
        ("corr_dM_Mclean", float(np.corrcoef(d, df.M_clean)[0, 1])),
        ("corr_dM_dgap", float(np.corrcoef(d, df.dgap)[0, 1])),
        ("mean_brake_effect_clean", float(brake_effect.mean())),
        ("mean_brake_effect_cut", float(brake_effect_cut.mean())),
        ("corr_dM_d_brake_effect", float(np.corrcoef(d, d_brake_effect)[0, 1])),
    ]
    rows = [{"section": "distribution", "item": k, "value": v} for k, v in dist]

    # coupled vs rest
    coupled, rest = df[df.coupled], df[~df.coupled]
    metrics = ["rating", "pv_len", "M_clean", "gap_clean", "dgap", "d_brake_effect", "share_king",
               "share_capture", "share_other", "is_capture", "is_check"]
    for m in metrics:
        a, b = coupled[m].astype(float), rest[m].astype(float)
        u = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"section": "compare", "item": m, "value": a.mean(), "coupled_mean": a.mean(),
                     "rest_mean": b.mean(), "difference": a.mean() - b.mean(), "cohen_d": cohen_d(a, b),
                     "mannwhitney_p": u.pvalue, "n_coupled": len(a), "n_rest": len(b)})

    # themes
    th_rows = []
    all_themes = sorted({t for s in df.themes for t in s.split()})
    for t in all_themes:
        in_c = df.themes.map(lambda s: t in s.split())
        nc, nr = int((in_c & df.coupled).sum()), int((in_c & ~df.coupled).sum())
        if nc + nr < 20:
            continue
        th_rows.append({"theme": t, "n_coupled": nc, "n_rest": nr,
                        "frac_coupled": nc / len(coupled), "frac_rest": nr / len(rest),
                        "difference": nc / len(coupled) - nr / len(rest)})
    th = pd.DataFrame(th_rows).sort_values("difference", ascending=False)
    th.to_csv(RESULTS / "exp8d_themes.csv", index=False)

    # crude bimodality check
    x = df.dM.values.reshape(-1, 1)
    bics = {}
    for k in (1, 2, 3):
        gm = GaussianMixture(n_components=k, random_state=0, n_init=3).fit(x)
        bics[k] = gm.bic(x)
        rows.append({"section": "gmm", "item": f"bic_{k}", "value": bics[k]})
    rows.append({"section": "gmm", "item": "delta_bic_2_minus_1", "value": bics[2] - bics[1]})

    pd.DataFrame(rows).to_csv(RESULTS / "exp8d_summary.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("\nthemes (largest coupled-vs-rest differences)\n", th.head(12).round(3).to_string(index=False))
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
