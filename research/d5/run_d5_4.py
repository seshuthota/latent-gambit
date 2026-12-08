"""D5.4: a gated decision rule: play V only when the D5.3 probe says "value right", else P.

Evaluation sets (fresh, not used in D5.1-D5.3): the 10k puzzle set (first-move solve), 5,000 fresh hard-pool
puzzles (not in the D5.1 census, not in the 10k set; random_state 5), and 3,000 fresh CCRL positions
(sample_unique_positions seed 21, FENs not in the census).
Policies: always-P; always-V (value-best of policy top-5); P4 (D1 brake top-10 released on all squares, then
value-best of the released top-5); gate(thr): V if P != V and probe score > thr else P.
Threshold: chosen on the D5.3 choose split to maximise mean cp gain of switching (Stockfish labels); the
whole frontier over thresholds is also reported.
Metrics: first-move solve on the two puzzle sets (McNemar vs always-P and vs always-V); CCRL cost in cp per
position relative to always-P (Stockfish depth 16 on changed moves).
Outputs results/d5_4_eval.pkl, d5_4_summary.csv, d5_4_frontier.csv, figs/d5_gate_frontier.png
"""
import pickle, random, time
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

import d5_common as C
from d5_common import E, LeelaBoard, C2
from leela_logit_lens.tools.sample_positions import sample_unique_positions
import sf


def mcnemar(a, b):
    n01 = int(((a == 0) & (b == 1)).sum()); n10 = int(((a == 1) & (b == 0)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def resid_probe(census, ra, fit_idx, layer_i=4, Cr=0.1):
    """Source-free residual probe: square-averaged encoder14/ln2 (best residual site on the D5.3 choose split)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = (census.winner.iloc[fit_idx] == "value").astype(int).values
    return make_pipeline(StandardScaler(), LogisticRegression(C=Cr, max_iter=3000)).fit(ra[fit_idx, layer_i].float().numpy(), y)


def scores(kind, model, ra, df):
    if kind == "value_margin":
        return (df.q_V - df.q_P).values
    return model.predict_proba(ra[:, 4].float().numpy())[:, 1]


def main():
    t0 = time.time()
    gate = pickle.load(open(C.RES / "d5_3_best_probe.pkl", "rb"))
    census = pd.read_pickle(C.RES / "d5_census.pkl").reset_index(drop=True)
    rt_c = torch.load(C.RES / "d5_resid_tok.pt"); ra_c = torch.load(C.RES / "d5_resid_avg.pt")
    # two source-free gates; thresholds on the D5.3 choose split (max total cp gain of switching to V)
    probe = resid_probe(census, ra_c, gate["fit_idx"])
    ch = census.iloc[gate["choose_idx"]]
    stake = ch.cp_stake.clip(-1000, 1000).values
    thr = {}
    for kind in ("value_margin", "resid"):
        s_ch = scores(kind, probe, ra_c[gate["choose_idx"]], ch)
        thrs = np.quantile(s_ch, np.linspace(0, 1, 41))
        gains = [stake[s_ch > t].sum() for t in thrs]
        thr[kind] = float(thrs[int(np.argmax(gains))])
        print(f"gate {kind}: threshold {thr[kind]:.4f} (choose-split gain {max(gains):.0f} cp)", flush=True)

    out = C.RES / "d5_4_eval.pkl"
    if not out.exists():
        ten = pd.read_csv(E.LLL / "data/puzzles.csv")
        pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                          pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
        used = set(census.id) | set(ten.PuzzleId)
        fresh = pool[~pool.PuzzleId.isin(used)].sample(n=5000, random_state=5)
        pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
        sets = []
        for p in ten.itertuples():
            b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); sets.append(("ten", p.PuzzleId, b, mv[1]))
        for p in fresh.itertuples():
            b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); mv = p.Moves.split(); b.push_uci(mv[0]); sets.append(("fresh", p.PuzzleId, b, mv[1]))
        random.seed(21)
        db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=4000, seed=21)
        cf = set(census.fen)
        db = [b for b in db if b.pc_board.fen() not in cf][:3000]
        sets += [("ccrl", f"c{i}", b, None) for i, b in enumerate(db)]
        model, arch, L, mod, hid = C2.load_d1_net()
        top10 = torch.load(C2.D1R / "exp2_attr.pt", weights_only=False)["rank_A"][:10].tolist()
        df, rt, ra = C.analyse(model, mod, [b for _, _, b, _ in sets], C2.d1_brake(), release_units=top10)
        df.insert(0, "set", [s for s, _, _, _ in sets]); df.insert(1, "id", [i for _, i, _, _ in sets])
        df["solution"] = [t for _, _, _, t in sets]
        df["src"] = np.where(df.set == "ccrl", "ccrl", "puzzle")
        df["score_value_margin"] = scores("value_margin", probe, ra, df)
        df["score_resid"] = scores("resid", probe, ra, df)
        del model; torch.cuda.empty_cache()
        cc = df[df.set == "ccrl"]
        jobs = set()
        for r in cc.itertuples():
            for m in {r.P, r.V, r.P4}:
                jobs.add((r.fen, m))
        sc = sf.score_jobs(sorted(jobs), depth=16, workers=7, threads=2)
        for col in ("P", "V", "P4"):
            df[f"sf_{col}"] = [sc.get((r.fen, getattr(r, col)), np.nan) if r.set == "ccrl" else np.nan for r in df.itertuples()]
        df.to_pickle(out)
    df = pd.read_pickle(out)
    print(f"eval rows {len(df)} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    def decide(rule, t=None):
        if rule == "always_P": return df.P.values
        if rule == "always_V": return df.V.values
        if rule == "P4": return df.P4.values
        kind = rule.replace("gate_", "")
        t = thr[kind] if t is None else t
        return np.where((df.P != df.V) & (df[f"score_{kind}"] > t), df.V, df.P)

    def cp_of(dec):
        # cp for the decided move on CCRL rows: decided move is one of P / V / P4
        return np.where(dec == df.P, df.sf_P, np.where(dec == df.V, df.sf_V, df.sf_P4))

    rows = []
    rules = ["always_P", "always_V", "P4", "gate_value_margin", "gate_resid"]
    solved = {}
    for rule in rules:
        dec = decide(rule)
        r = {"rule": rule}
        for s in ("ten", "fresh"):
            m = (df.set == s).values
            solved[(rule, s)] = (dec[m] == df.solution[m]).astype(int)
            r[f"solve_{s}"] = solved[(rule, s)].mean()
        m = (df.set == "ccrl").values
        r["ccrl_changed_vs_P"] = float((dec[m] != df.P[m]).mean())
        r["ccrl_cost_cp_per_pos"] = float(np.nanmean(np.clip(df.sf_P[m] - cp_of(dec)[m], -1000, 1000)))
        rows.append(r)
    for rule in ("always_V", "P4", "gate_value_margin", "gate_resid"):
        for s in ("ten", "fresh"):
            for ref in ("always_P", "always_V"):
                if ref == rule: continue
                n01, n10, p = mcnemar(solved[(ref, s)], solved[(rule, s)])
                rows.append({"rule": f"mcnemar {rule} vs {ref} [{s}]", "gain_cases": n01, "loss_cases": n10, "p": p})
    S = pd.DataFrame(rows); S.to_csv(C.RES / "d5_4_summary.csv", index=False)
    print(S.round(4).to_string(index=False))
    fr = []
    for kind in ("value_margin", "resid"):
      for t in np.quantile(df[f"score_{kind}"][df.P != df.V], np.linspace(0, 1, 21)):
        dec = decide(f"gate_{kind}", t)
        m = (df.set == "ccrl").values
        fr.append({"gate": kind, "thr": t, "solve_ten": (dec[df.set == "ten"] == df.solution[df.set == "ten"]).mean(),
                   "solve_fresh": (dec[df.set == "fresh"] == df.solution[df.set == "fresh"]).mean(),
                   "ccrl_cost": float(np.nanmean(np.clip(df.sf_P[m] - cp_of(dec)[m], -1000, 1000)))})
    F = pd.DataFrame(fr); F.to_csv(C.RES / "d5_4_frontier.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for kind in ("value_margin", "resid"):
        q = F[F.gate == kind]; ax.plot(q.ccrl_cost, q.solve_fresh, "o-", label=f"gate {kind} (sweep)", ms=3)
    for r in rows[:5]:
        ax.plot(r["ccrl_cost_cp_per_pos"], r["solve_fresh"], "s", label=r["rule"])
    ax.set_xlabel("CCRL cost vs always-P (cp / position)"); ax.set_ylabel("first-move solve, fresh hard puzzles")
    ax.legend(fontsize=7); fig.tight_layout(); (C.D5 / "figs").mkdir(exist_ok=True); fig.savefig(C.D5 / "figs" / "d5_gate_frontier.png", dpi=120)
    print(f"done {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
