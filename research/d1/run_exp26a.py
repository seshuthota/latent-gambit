"""Experiment 26a: Exp 20's random-head control at matched strength (b = 4).

Three random encoder14 heads other than H1/H3 (seeds 0-2), each with the opponent-king boost and the
self-attention boost at b = 4.  Measures A/B/C eval flips and T top-1, 10k solve (gated/ungated), and
CCRL top-1 + Stockfish.

Output results/exp26a_controls.csv.
"""
import math
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, legal_mask, load_model, policy_logits
from run_exp2 import NeuronOff
import run_exp3 as e3
import run_exp4 as e4
import run_exp11 as e11
import run_exp14_common as c14
import run_exp19_common as c19
import run_exp20 as e20
import sf

H1, H3 = 1, 3


def main():
    t00 = time.time()
    model = load_model("cuda")
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    fp, sp = c14.puzzle_sources()
    split = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["split"]
    G = {"A": e11.add_squares(c14.prepare_half("A", split, fp, 1), fp),
         "C": e11.add_squares(c14.prepare_half("C", split, sp, 1), sp),
         "B": e11.add_squares(c14.prepare_all("B", fp), fp)}
    sm = getattr(inner(model), c19.M_PROBS)

    heads = []
    for sd in range(3):
        pool = [h for h in range(24) if h not in (H1, H3)]
        heads.append(int(np.random.default_rng(sd).choice(pool)))
    print("random heads:", heads, flush=True)
    conds = []
    for sd, h in enumerate(heads):
        conds.append((f"ctrl_s{sd}_H{h}_oppk_b4", h, "oppk"))
        conds.append((f"ctrl_s{sd}_H{h}_self_b4", h, "diag"))

    rows = []
    for gname, g in G.items():
        mask = legal_mask(g["legal"])
        lc = policy_logits(model, g["x"], 128).masked_fill(~mask, -math.inf).argmax(1)
        g0 = c14._brake_gap(model, g, brake, 64, None)
        g0off = c14._brake_gap(model, g, brake, 64, "off_all")
        for name, h, kind in conds:
            maker = (e20.boost_maker(sm, h, 4, key=g["oppk"]) if kind == "oppk"
                     else e20.boost_maker(sm, h, 4, diag=True))
            la = e20.logits_with(model, g["x"], maker).masked_fill(~mask, -math.inf).argmax(1)
            gz = c19.run_edit(model, g, brake, maker, 64, False)
            gzo = c19.run_edit(model, g, brake, maker, 64, True)
            rows.append({"group": gname, "condition": name, "n": len(g["x"]),
                         "flips": (la != lc).float().mean().item(),
                         "T_top1": (la == g["T"]).float().mean().item(),
                         "T_top1_clean": (lc == g["T"]).float().mean().item(),
                         "d_brake": (gzo - gz).mean().item() - (g0off - g0).mean().item()})
            print(f"[{gname}] {name}: flips {rows[-1]['flips']:.3f}  T top1 {rows[-1]['T_top1']:.3f}"
                  f"  d_brake {rows[-1]['d_brake']:+.3f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp26a_controls.csv", index=False)

    # 10k solve, ungated and value-gated
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")
    base = e4.puzzle_boards(puzzles)
    e4.MARGINS = [-math.inf, 0.0]
    srows = []
    for name, h, kind in conds:
        edit = ("oppk", h, 4) if kind == "oppk" else ("diag", h, 4)
        r = e4.solve_rates(model, puzzles, base, [], None, decide_fn=e20.make_decide(edit))
        for tag, m in [("ungated", -math.inf), ("gated_m0", 0.0)]:
            srows.append({"condition": name, "gate": tag, "solve_rate": r[m].mean()})
            print(f"[solve] {name:24s} {tag:9s} {r[m].mean():.4f}", flush=True)
        pd.DataFrame(srows).to_csv(RESULTS / "exp26a_solve.csv", index=False)

    # CCRL top-1 and Stockfish where >2% change
    boards, x, legal = e3.ccrl_boards(model)
    mask = legal_mask(legal)
    clean = policy_logits(model, x, 128).masked_fill(~mask, -math.inf).argmax(1)
    plan, summ = [], []
    for name, h, kind in conds:
        maker = (e20.boost_maker(sm, h, 4, key=e20.oppk_of(boards)) if kind == "oppk"
                 else e20.boost_maker(sm, h, 4, diag=True))
        la = e20.logits_with(model, x, maker).masked_fill(~mask, -math.inf).argmax(1)
        ch = (la != clean).nonzero().flatten().tolist()
        summ.append({"condition": name, "changed": len(ch), "changed_frac": len(ch) / len(boards)})
        for i in ch:
            plan.append({"condition": name, "pos": i, "fen": boards[i].fen(),
                         "clean_move": e4.to_uci(boards[i], clean[i]),
                         "new_move": e4.to_uci(boards[i], la[i])})
        print(f"[D] {name}: changed {len(ch)} / {len(boards)}", flush=True)
    pd.DataFrame(summ).to_csv(RESULTS / "exp26a_ccrl_model.csv", index=False)
    if len(plan):
        plan = pd.DataFrame(plan)
        jobs = set()
        for r in plan.itertuples():
            jobs |= {(r.fen, None), (r.fen, r.clean_move), (r.fen, r.new_move)}
        sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
        plan.to_csv(RESULTS / "exp26a_ccrl_moves_raw.csv", index=False)
        clip = lambda s: max(-1000, min(1000, s))  # noqa: E731
        plan["delta"] = [clip(sc[(r.fen, r.new_move)]) - clip(sc[(r.fen, r.clean_move)])
                         for r in plan.itertuples()]
        plan.to_csv(RESULTS / "exp26a_ccrl_moves.csv", index=False)
        out = []
        for name, d in plan.groupby("condition"):
            out.append({"condition": name, "cp_per_position": d.delta.sum() / len(boards),
                        "changed_frac": len(d) / len(boards)})
        pd.DataFrame(out).to_csv(RESULTS / "exp26a_ccrl.csv", index=False)
        print(pd.DataFrame(out).round(3).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
