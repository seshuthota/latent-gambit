"""Experiment 23 sanity gate. Reference values from Exps 14-22; stop if any differs by > 0.005.

Output results/exp23_sanity.csv.
"""
import math
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_model
import run_exp4 as e4
import run_exp14_common as c14
import run_exp15b as e15b
import run_exp15c as e15c
import run_exp19_common as c19
import run_exp17 as e17

EXPECT = {"A_brake_eff": 1.201, "C_brake_eff": 0.541,
          "x12_A_to_C": 0.549, "x12_C_to_A": 0.548,
          "ffn12_A_to_C": 0.261, "L14H1_A_to_C": 0.235,
          "exp22_demotion": 0.214, "exp22_auc": 0.822,
          "clean_solve": 0.8855}


def main():
    t00 = time.time()
    model = load_model("cuda")
    brake, split, fp, sp, E, pairs, ai, ci, sub = c19.eval_groups_and_pairs()
    clean, clean_off = c19.clean_pair_metrics(model, sub, brake, 64)
    eff = {g: (c14._brake_gap(model, E[g], brake, 64, "off_all")
               - c14._brake_gap(model, E[g], brake, 64, None)).mean().item() for g in E}
    diff0 = eff["A"] - eff["C"]
    rows = [("A_brake_eff", eff["A"]), ("C_brake_eff", eff["C"])]
    print(f"A {eff['A']:+.4f} C {eff['C']:+.4f}", flush=True)

    # x12 and FFN12 at t1, matched pairs, both directions
    for key, modname in [("x12", "encoder12/ln2"), ("ffn12", None)]:
        mod = c14.resolve(inner(model), modname) if modname else c14.inner(model).mlp_output[12]
        act = {g: e15c.capture_act(model, E[g], mod, False, 64) for g in E}
        for gname, og, px in [("A", "C", ci), ("C", "A", ai)]:
            gz, gzo = e15b.run_site(model, sub[gname], mod, act[og][px], brake, 64,
                                    tokens=sub[gname]["t1"], per_position=True)
            db = (gzo - gz).mean().item() - (clean_off[gname] - clean[gname]).mean().item()
            closed = (-db if gname == "A" else db) / diff0
            if (key, gname) in (("x12", "A"), ("x12", "C"), ("ffn12", "A")):
                rows.append((f"{key}_{gname}_to_{og}", closed))
            print(f"{key} {gname}->{og}: d_brake {db:+.4f} closed {closed:+.3f}", flush=True)

    # L14H1 head output at t1, A->C
    cap = c19.capture_heads(model, E["C"], [1], 64)
    partner = {1: cap[1]["z"][ci]}
    qkv = getattr(inner(model), c19.M_QKV)
    gz = c19.run_edit(model, sub["A"], brake, c19.z_patch_maker(qkv, partner), 64, False)
    gzo = c19.run_edit(model, sub["A"], brake, c19.z_patch_maker(qkv, partner), 64, True)
    db = (gzo - gz).mean().item() - (clean_off["A"] - clean["A"]).mean().item()
    rows.append(("L14H1_A_to_C", -db / diff0))
    print(f"L14H1 A->C: d_brake {db:+.4f} closed {-db / diff0:+.3f}", flush=True)

    # Exp 22 stored summaries
    s22 = pd.read_csv(RESULTS / "exp22_summary.csv").set_index("set")
    rows.append(("exp22_demotion", s22.loc["puzzle", "demotion_rate"]))
    rows.append(("exp22_auc", s22.loc["puzzle", "auc_brake_wrong"]))
    print(f"Exp22 puzzle demotion {s22.loc['puzzle', 'demotion_rate']:.3f} AUC "
          f"{s22.loc['puzzle', 'auc_brake_wrong']:.3f}", flush=True)

    # clean solve rate
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")
    base = e4.puzzle_boards(puzzles)
    e4.MARGINS = [math.inf]
    r = e4.solve_rates(model, puzzles, base, [], None, decide_fn=e17.make_decide())
    rows.append(("clean_solve", r[math.inf].mean()))
    print(f"clean solve {r[math.inf].mean():.4f}", flush=True)

    df = pd.DataFrame(rows, columns=["quantity", "obtained"])
    df["expected"] = [EXPECT[q] for q in df.quantity]
    df["abs_diff"] = (df.obtained - df.expected).abs()
    df["passed"] = df.abs_diff <= 0.005
    df.to_csv(RESULTS / "exp23_sanity.csv", index=False)
    print(df.round(5).to_string(index=False), flush=True)
    bad = df[~df.passed]
    print("SANITY PASSED" if not len(bad) else "SANITY FAILED", flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")
    raise SystemExit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
