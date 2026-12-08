"""Experiment 23b: FFN12 neurons at t1.

Attribution on selection pairs: paired SQR12 activation difference x gradient of the true brake effect
(d gap_off - d gap). Patch the top-10/30/100 neurons with the partner's actual activations on eval
pairs, plus random 30; profile the top 10 with Exp 12's square features.

Outputs results/exp23b_ffn12_neurons.csv, exp23b_sets.csv, exp23b_profiles.csv.
"""
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from common import LLL, RESULTS, inner, load_model
import run_exp7 as e7
import run_exp12 as e12
import run_exp14_common as c14
import run_exp15c as e15c
import run_exp19_common as c19
import run_exp23_common as c23

SQR12 = "encoder12/ffn/dense1/sqrrelu/sqr"


@torch.no_grad()
def sqr_act_t1(model, g, bs=64):
    mod = getattr(inner(model), SQR12)
    dev = model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        rec = {}
        h = mod.register_forward_hook(lambda mm, i, o: rec.__setitem__("a", o.reshape(B, 64, -1)))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        out.append(rec["a"][r, g["t1"][sl].to(dev)].float().cpu())
    return torch.cat(out)


def brake_eff_grad(model, g, brake, bs=32):
    """Per-puzzle d(gap_off - gap)/da at t1 for SQR12 neurons."""
    mod = getattr(inner(model), SQR12)
    dev = model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        rec = {}
        grads = []
        for off in (False, True):
            def hook(mm, i, o):
                a = o.detach().requires_grad_(True)
                rec["a"] = a
                return a
            h = mod.register_forward_hook(hook)
            try:
                with torch.enable_grad():
                    if off:
                        with c14.NeuronOff(model, brake):
                            p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
                    else:
                        p = model._model(g["x"][sl].to(dev, torch.float32))[0].float()
                    c14.gap_of(p, g, sl).sum().backward()
            finally:
                h.remove()
            grads.append(rec["a"].grad.reshape(B, 64, -1)[r, g["t1"][sl].to(dev)].detach().float().cpu())
        out.append((grads[1] - grads[0]))
    return torch.cat(out)


def patch_run(model, g, ns, vals_full, brake, bs=64):
    gz = c14.sqr_run(model, g, ns, vals_full, brake, bs, per_position=True)
    gzo = c14.sqr_run(model, g, ns, vals_full, brake, bs, per_position=True, off=True)
    return gz, gzo


def main():
    t00 = time.time()
    model = load_model("cuda")
    brake, split, fp, sp, E, pairs, ai, ci, sub = c19.eval_groups_and_pairs()
    sel, ev, sub_sel, sub_ev = c23.load_split(ai, ci, sub)
    other = {"A": "C", "C": "A"}
    clean, clean_off = c19.clean_pair_metrics(model, sub_ev, brake, 64)
    eff = {g: (c14._brake_gap(model, E[g], brake, 64, "off_all")
               - c14._brake_gap(model, E[g], brake, 64, None)).mean().item() for g in E}
    diff0 = eff["A"] - eff["C"]
    print(f"pairs sel {len(sel)} eval {len(ev)} diff0 {diff0:+.4f}", flush=True)

    a_sel = {g: sqr_act_t1(model, sub_sel[g], 64) for g in E}
    g_sel = {g: brake_eff_grad(model, sub_sel[g], brake, 32) for g in E}
    delta = a_sel["C"] - a_sel["A"]
    score_ac = (delta * g_sel["A"]).mean(0).numpy()
    score_ca = (-delta * g_sel["C"]).mean(0).numpy()
    score = 0.5 * (score_ac + score_ca)
    print(f"attribution done ({time.time() - t00:.0f}s)", flush=True)

    a_ev = {g: sqr_act_t1(model, E[g], 64) for g in E}
    px = {"A": ci[ev], "C": ai[ev]}

    def go(rows, direction, cond, gname, ns):
        vals_full = a_ev[other[gname]][px[gname]]
        gz, gzo = patch_run(model, sub_ev[gname], ns, vals_full, brake, 64)
        r = c19.summary_row(direction, cond, gname, gz, gzo, clean[gname], clean_off[gname], diff0,
                            {"n_neurons": len(ns)})
        rows.append(r)
        print(f"[{direction}] {cond:16s} n={len(ns):3d} dgap {r['dgap']:+.3f}  d_brake {r['d_brake']:+.3f}"
              f"  closed {r['closed']:+.2f}  flips {r['flips']:.3f}", flush=True)

    order = np.argsort(-score)
    top100 = set(order[:100].tolist())
    rest = [n for n in range(1024) if n not in top100]
    sets = {"top10": order[:10].tolist(), "top30": order[:30].tolist(), "top100": order[:100].tolist()}
    for sd in range(3):
        sets[f"random30_s{sd}"] = np.random.default_rng(sd).choice(rest, 30, replace=False).tolist()

    rows = []
    for gname in ("A", "C"):
        for name, ns in sets.items():
            go(rows, f"{gname}_to_{other[gname]}", name, gname, ns)
        pd.DataFrame(rows).to_csv(RESULTS / "exp23b_sets.csv", index=False)

    # per-neuron attribution table
    df = pd.DataFrame({"neuron": np.arange(1024), "score": score, "score_A_to_C": score_ac,
                       "score_C_to_A": score_ca,
                       "a_A_sel": a_sel["A"].mean(0).numpy(), "a_C_sel": a_sel["C"].mean(0).numpy(),
                       "delta_mean": delta.mean(0).numpy()})
    df["rank"] = df.score.rank(ascending=False, method="first").astype(int)
    df.sort_values("rank").to_csv(RESULTS / "exp23b_ffn12_neurons.csv", index=False)

    # profiles of the top 10 at t1 using Exp 12 square features
    boards, T = {}, {}
    for g, src in (("A", fp), ("C", sp)):
        boards[g], T[g] = e12.puzzle_boards(E[g], src)
    prof = []
    for g in ("A", "C"):
        F = np.asarray([e12.square_features(b)[int(t)] for b, t in zip(boards[g], E[g]["t1"])],
                       dtype=np.float32)
        mf = pd.DataFrame([e12.move_features(b, t) for b, t in zip(boards[g], T[g])])
        A = a_ev[g].numpy()
        for n in order[:10]:
            y = A[:, n]
            for j, fname in enumerate(e12.FEAT):
                rho = spearmanr(y, F[:, j]).statistic
                prof.append({"group": g, "neuron": int(n), "feature": fname, "spearman": float(rho)})
            for f in ("T_capture", "T_check", "T_val", "T_land_attacked", "T_face_loss"):
                prof.append({"group": g, "neuron": int(n), "feature": f"move_{f}",
                             "spearman": float(spearmanr(y, mf[f]).statistic)})
    pd.DataFrame(prof).to_csv(RESULTS / "exp23b_profiles.csv", index=False)
    print(df.sort_values("rank").head(10).round(4).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
