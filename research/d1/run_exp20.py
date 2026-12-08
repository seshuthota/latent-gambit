"""Experiment 20: a head-level lever that does not need t1 (all 64 query squares).

Conditions (all queries): L14H1 boost to the opponent king, L14H3 boost to self, both at the best b
on A selection, and L14H1+H3 output mean-swap to their C-selection per-square mean; controls: random
other encoder14 heads and random key squares.  Measures A/B/C eval, D (CCRL) top-1 + Stockfish, and
the 10k full-PV solve rate (ungated and value-gated).

Outputs results/exp20_eval.csv, exp20_selection.csv, exp20_ccrl_plan.csv, exp20_ccrl.csv,
exp20_solve.csv, exp20_frontier.csv, exp20_frontier.png.
"""
import argparse
import math
import time

import chess
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, legal_mask, load_model, policy_logits
from run_exp2 import subset
import run_exp3 as e3
import run_exp4 as e4
import run_exp11 as e11
import run_exp14_common as c14
import run_exp17 as e17
import run_exp19_common as c19
import sf

H1, H3 = 1, 3


def oppk_of(boards):
    out = []
    for b in boards:
        cb = chess.Board(b.fen())
        out.append(b.sq2idx(chess.square_name(cb.king(not cb.turn))))
    return torch.tensor(out)


def boost_maker(sm, head, b, key=None, diag=False):
    def maker(B, sl, r, t1):
        def pre(mm, args):
            o = args[0].clone().reshape(B, 24, 64, 64)
            if diag:
                o[:, head] = o[:, head] + b * torch.eye(64, device=o.device, dtype=o.dtype)
            else:
                k = key[sl].to(o.device) if torch.is_tensor(key) else key
                o[:, head, :, k] = o[:, head, :, k] + b
            return (o.reshape(args[0].shape),)
        return [("pre", sm, pre)]
    return maker


def combine(*makers):
    def maker(*args):
        out = []
        for m in makers:
            out += m(*args)
        return out
    return maker


def meanswap_maker(qkv, zmeans):
    def maker(B, sl, r, t1):
        def hook(mm, i, o):
            o = o.clone()
            for h, z in zmeans.items():
                o[:, h] = z.to(o.device, o.dtype)
            return o
        return [("hook", qkv, hook)]
    return maker


@torch.no_grad()
def logits_with(model, x, maker=None, bs=128):
    m = inner(model)
    dev = model._model.device
    out = []
    for s in range(0, len(x), bs):
        sl = slice(s, s + bs)
        B = len(x[sl])
        r = torch.arange(B, device=dev)
        hs = []
        for kind, mod, fn in (maker(B, sl, r, None) if maker else []):
            hs.append(mod.register_forward_pre_hook(fn) if kind == "pre" else mod.register_forward_hook(fn))
        try:
            out.append(model._model(x[sl].to(dev, torch.float32))[0].float().cpu())
        finally:
            for h in hs:
                h.remove()
    return torch.cat(out)


@torch.no_grad()
def capture_z_all(model, g, bs=64):
    m, dev = inner(model), model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        rec = {}
        h = getattr(m, c19.M_QKV).register_forward_hook(lambda mm, i, o: rec.__setitem__("z", o.detach()))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        out.append(rec["z"].float().cpu())
    return torch.cat(out)


def eval_group(model, g, brake, conds, bs=64):
    """Returns clean and per-condition dgap/d_brake/flips/T-top1 for one group."""
    m = inner(model)
    clean = c14._brake_gap(model, g, brake, bs, None)
    clean_off = c14._brake_gap(model, g, brake, bs, "off_all")
    mask = legal_mask(g["legal"])
    lc = policy_logits(model, g["x"], 128).masked_fill(~mask, -math.inf).argmax(1)
    rows = []
    for name, maker in conds:
        gz = c19.run_edit(model, g, brake, maker, bs, False)
        gzo = c19.run_edit(model, g, brake, brake and maker, bs, True) if False else c19.run_edit(model, g, brake, maker, bs, True)
        la = logits_with(model, g["x"], maker).masked_fill(~mask, -math.inf).argmax(1)
        dg = (gz - clean).numpy()
        db = ((gzo - gz) - (clean_off - clean)).numpy()
        lo, hi = c14.boot_ci(dg)
        blo, bhi = c14.boot_ci(db)
        rows.append({"condition": name, "n": len(gz), "dgap": dg.mean(), "ci_lo": lo, "ci_hi": hi,
                     "d_brake": db.mean(), "db_ci_lo": blo, "db_ci_hi": bhi,
                     "flips": ((gz > 0) != (clean > 0)).float().mean().item(),
                     "T_top1": (la == g["T"]).float().mean().item(),
                     "T_top1_clean": (lc == g["T"]).float().mean().item()})
    return rows


def condition_list(oppk, rnd_keys, zmeans, qkv, sm, b_best, b_best_h1, b_best_h3):
    c = []
    for b in (1, 2, 4):
        c.append((f"L14H1_oppk_b{b}", boost_maker(sm, H1, b, key=oppk)))
        c.append((f"L14H3_self_b{b}", boost_maker(sm, H3, b, diag=True)))
        c.append((f"both_b{b}", combine(boost_maker(sm, H1, b, key=oppk),
                                        boost_maker(sm, H3, b, diag=True))))
    c.append(("H1H3_meanswap_Csel", meanswap_maker(qkv, zmeans)))
    for sd in range(3):
        rng = np.random.default_rng(sd)
        pool = [h for h in range(24) if h not in (H1, H3)]
        heads = rng.choice(pool, 2, replace=False).tolist()
        c.append((f"ctrl_heads_s{sd}_H{heads[0]}H{heads[1]}",
                  combine(boost_maker(sm, heads[0], 2, key=oppk),
                          boost_maker(sm, heads[1], 2, key=oppk))))
    for sd in range(3):
        rng = np.random.default_rng(100 + sd)
        key1 = rnd_keys["h1"][sd]
        key3 = rnd_keys["h3"][sd]
        c.append((f"ctrl_randkey_H1_b2_s{sd}", boost_maker(sm, H1, 2, key=key1)))
        c.append((f"ctrl_randkey_H3_b2_s{sd}", boost_maker(sm, H3, 2, key=key3)))
    return c


def rand_keys(g, seeds=3):
    t1 = g["t1"]
    oppk = g["oppk"]
    out = {"h1": [], "h3": []}
    for sd in range(seeds):
        rng = np.random.default_rng(100 + sd)
        k1, k3 = [], []
        for i in range(len(g["x"])):
            pool1 = [k for k in range(64) if k != int(oppk[i])]
            pool3 = [k for k in range(64) if k != int(t1[i])]
            k1.append(int(rng.choice(pool1)))
            k3.append(int(rng.choice(pool3)))
        out["h1"].append(torch.tensor(k1))
        out["h3"].append(torch.tensor(k3))
    return out


def make_decide(edit, zmeans=None):
    """edit: ('oppk',h,b) | ('diag',h,b) | ('both',b) | ('meanswap',) | ('randhead',h,b) | None."""
    def decide(model, boards):
        x = model._model.make_inputs(boards).cpu()
        mask = e4.legal_idx(model, boards)
        sm = getattr(inner(model), c19.M_PROBS)
        qkv = getattr(inner(model), c19.M_QKV)
        if edit is None:
            maker = None
        elif edit[0] == "meanswap":
            maker = meanswap_maker(qkv, zmeans)
        else:
            oppk = oppk_of(boards)
            if edit[0] == "oppk":
                maker = boost_maker(sm, edit[1], edit[2], key=oppk)
            elif edit[0] == "randhead":
                maker = boost_maker(sm, edit[1], edit[2], key=oppk)
            elif edit[0] == "diag":
                maker = boost_maker(sm, edit[1], edit[2], diag=True)
            else:  # both
                maker = combine(boost_maker(sm, H1, edit[1], key=oppk),
                                boost_maker(sm, H3, edit[1], diag=True))
        lc = logits_with(model, x, None)
        la = lc if maker is None else logits_with(model, x, maker)
        qi = lc.masked_fill(~mask, -math.inf).argmax(1)
        pi = la.masked_fill(~mask, -math.inf).argmax(1)
        q_uci = [e4.to_uci(b, i) for b, i in zip(boards, qi)]
        p_uci = [e4.to_uci(b, i) for b, i in zip(boards, pi)]
        dq = torch.zeros(len(boards))
        diff = [i for i in range(len(boards)) if q_uci[i] != p_uci[i]]
        if diff:
            kids = []
            for i in diff:
                for m in (q_uci[i], p_uci[i]):
                    c = boards[i].copy(history=8)
                    c.push_uci(m)
                    kids.append(c)
            _, wdl = e4.forward(model, model._model.make_inputs(kids).cpu())
            q = wdl[:, 2] - wdl[:, 0]
            dq[diff] = q[1::2] - q[0::2]
        return q_uci, p_uci, dq
    return decide


def part_eval(model, brake):
    fp, sp = c14.puzzle_sources()
    split = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["split"]
    G = {"A": e11.add_squares(c14.prepare_half("A", split, fp, 1), fp),
         "C": e11.add_squares(c14.prepare_half("C", split, sp, 1), sp),
         "B": e11.add_squares(c14.prepare_all("B", fp), fp)}
    A_sel = e11.add_squares(c14.prepare_half("A", split, fp, 0), fp)
    C_sel = c14.prepare_half("C", split, sp, 0)
    qkv = getattr(inner(model), c19.M_QKV)
    sm = getattr(inner(model), c19.M_PROBS)
    zc = capture_z_all(model, C_sel, 64)
    zmeans = {h: zc[:, h].mean(0) for h in (H1, H3)}
    print(f"zmeans ready; eval groups A {len(G['A']['x'])} C {len(G['C']['x'])} B {len(G['B']['x'])}",
          flush=True)

    # selection: choose best b on A selection
    sel_rows = []
    cleanA = c14._brake_gap(model, A_sel, brake, 64, None)
    cA_off = c14._brake_gap(model, A_sel, brake, 64, "off_all")
    for cond, maker in [("H1", lambda b: boost_maker(sm, H1, b, key=A_sel["oppk"])),
                        ("H3", lambda b: boost_maker(sm, H3, b, diag=True)),
                        ("both", lambda b: combine(boost_maker(sm, H1, b, key=A_sel["oppk"]),
                                                   boost_maker(sm, H3, b, diag=True)))]:
        for b in (1, 2, 4):
            gz = c19.run_edit(model, A_sel, brake, maker(b), 64, False)
            gzo = c19.run_edit(model, A_sel, brake, maker(b), 64, True)
            db = (gzo - gz).mean().item() - (cA_off - cleanA).mean().item()
            sel_rows.append({"head": cond, "b": b, "d_brake_A_sel": db})
    sd = pd.DataFrame(sel_rows)
    sd.to_csv(RESULTS / "exp20_selection.csv", index=False)
    best = {h: int(sd[sd["head"] == h].sort_values("d_brake_A_sel").b.iloc[0]) for h in ("H1", "H3", "both")}
    print(sd.round(3).to_string(index=False), "\nbest b:", best, flush=True)

    rows = []
    for gname, g in G.items():
        rk = rand_keys(g)
        conds = condition_list(g["oppk"], rk, zmeans, qkv, sm, best["both"], best["H1"], best["H3"])
        for r in eval_group(model, g, brake, conds):
            r["group"] = gname
            rows.append(r)
            print(f"[{gname}] {r['condition']:28s} dgap {r['dgap']:+.3f}  d_brake {r['d_brake']:+.3f}"
                  f"  T top1 {r['T_top1']:.3f} (clean {r['T_top1_clean']:.3f})", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp20_eval.csv", index=False)
    return best, zmeans


def part_ccrl(model, brake, zmeans, best):
    boards, x, legal = e3.ccrl_boards(model)
    mask = legal_mask(legal)
    sm = getattr(inner(model), c19.M_PROBS)
    qkv = getattr(inner(model), c19.M_QKV)
    oppk = oppk_of(boards)
    rk = rand_keys({"t1": torch.zeros(len(boards), dtype=torch.long), "oppk": oppk,
                    "x": torch.zeros(len(boards), 1)})
    conds = condition_list(oppk, rk, zmeans, qkv, sm, best["both"], best["H1"], best["H3"])
    clean = policy_logits(model, x, 128).masked_fill(~mask, -math.inf).argmax(1)
    plan, summ = [], []
    for name, maker in conds:
        la = logits_with(model, x, maker).masked_fill(~mask, -math.inf).argmax(1)
        changed = (la != clean).nonzero().flatten().tolist()
        print(f"[D] {name}: changed {len(changed)} / {len(boards)}", flush=True)
        for i in changed:
            plan.append({"condition": name, "pos": i, "fen": boards[i].fen(),
                         "clean_move": e3.part_b.__globals__["legal_uci"](boards[i], clean[i])
                         if False else e4.to_uci(boards[i], clean[i]),
                         "new_move": e4.to_uci(boards[i], la[i])})
        summ.append({"condition": name, "changed": len(changed),
                     "changed_frac": len(changed) / len(boards),
                     "top1_agree": 1 - len(changed) / len(boards)})
    pd.DataFrame(plan).to_csv(RESULTS / "exp20_ccrl_plan.csv", index=False)
    pd.DataFrame(summ).to_csv(RESULTS / "exp20_ccrl_model.csv", index=False)

    # value-gate dq on the changed positions (for the frontier)
    edits = {}
    for b in (1, 2, 4):
        edits[f"L14H1_oppk_b{b}"] = ("oppk", H1, b)
        edits[f"L14H3_self_b{b}"] = ("diag", H3, b)
        edits[f"both_b{b}"] = ("both", b)
    edits["H1H3_meanswap_Csel"] = ("meanswap",)
    grows = []
    for name, e in edits.items():
        ps = [p["pos"] for p in plan if p["condition"] == name]
        if not ps:
            continue
        dec = make_decide(e, zmeans)
        dq = []
        for s in range(0, len(ps), 512):
            chunk = [boards[i] for i in ps[s:s + 512]]
            _, _, d = dec(model, chunk)
            dq.append(d)
        dq = torch.cat(dq).numpy()
        grows += [{"condition": name, "pos": i, "dq": float(v)} for i, v in zip(ps, dq)]
    pd.DataFrame(grows).to_csv(RESULTS / "exp20_ccrl_gate.csv", index=False)


def part_sf():
    plan = pd.read_csv(RESULTS / "exp20_ccrl_plan.csv")
    jobs = set()
    for r in plan.itertuples():
        jobs |= {(r.fen, None), (r.fen, r.clean_move), (r.fen, r.new_move)}
    print(f"Stockfish: {len(jobs)} evals", flush=True)
    sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
    clip = lambda s: max(-1000, min(1000, s))  # noqa: E731
    plan["best"] = [sc[(r.fen, None)] for r in plan.itertuples()]
    plan["clean"] = [sc[(r.fen, r.clean_move)] for r in plan.itertuples()]
    plan["new"] = [sc[(r.fen, r.new_move)] for r in plan.itertuples()]
    plan["delta"] = [clip(n) - clip(c) for n, c in zip(plan.new, plan.clean)]
    plan.to_csv(RESULTS / "exp20_ccrl_moves.csv", index=False)
    rows = []
    for name, d in plan.groupby("condition"):
        rows.append({"condition": name, "changed": len(d), "changed_frac": len(d) / 6000,
                     "delta_mean": d.delta.mean(), "delta_median": d.delta.median(),
                     "worse_100cp_frac": (d.delta <= -100).mean(),
                     "better_100cp_frac": (d.delta >= 100).mean(),
                     "cp_per_position": d.delta.sum() / 6000})
    pd.DataFrame(rows).to_csv(RESULTS / "exp20_ccrl.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)


def part_solve(model, zmeans, best):
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")
    base = e4.puzzle_boards(puzzles)
    e4.MARGINS = [-math.inf, 0.0]
    conds = [("clean", None),
             (f"L14H1_oppk_b{best['H1']}", ("oppk", H1, best["H1"])),
             (f"L14H3_self_b{best['H3']}", ("diag", H3, best["H3"])),
             (f"both_b{best['both']}", ("both", best["both"])),
             ("H1H3_meanswap_Csel", ("meanswap",))]
    rng = np.random.default_rng(0)
    ctrl_head = int(rng.choice([h for h in range(24) if h not in (H1, H3)]))
    conds.append((f"ctrl_head_H{ctrl_head}_b2", ("randhead", ctrl_head, 2)))
    rows, clean_v = [], None
    for name, edit in conds:
        decide_fn = make_decide(edit, zmeans)
        r = e4.solve_rates(model, puzzles, base, [], None, decide_fn=decide_fn)
        v = r[-math.inf]
        if clean_v is None:
            clean_v = v
        for tag, arr in [("ungated", v), ("gated_m0", r[0.0])]:
            rows.append({"condition": name, "gate": tag, "solve_rate": arr.mean(),
                         "gained": int((arr & ~clean_v).sum()), "lost": int((~arr & clean_v).sum())})
            print(f"[solve] {name:24s} {tag:9s} {arr.mean():.4f}  "
                  f"gained {int((arr & ~clean_v).sum())} lost {int((~arr & clean_v).sum())}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp20_solve.csv", index=False)
    return rows


def part_frontier():
    sol = pd.read_csv(RESULTS / "exp20_solve.csv")
    cc = pd.read_csv(RESULTS / "exp20_ccrl.csv") if (RESULTS / "exp20_ccrl.csv").exists() else None
    f = sol.copy()
    if cc is not None:
        moves = pd.read_csv(RESULTS / "exp20_ccrl_moves.csv")
        gate = pd.read_csv(RESULTS / "exp20_ccrl_gate.csv") if (RESULTS / "exp20_ccrl_gate.csv").exists() else None
        cmap = {(r.condition, "ungated"): r.cp_per_position for r in cc.itertuples()}
        if gate is not None:
            mm = moves.merge(gate, on=["condition", "pos"], how="left")
            for name, d in mm.groupby("condition"):
                acc = d[(d.dq > 0) & d.dq.notna()]
                cmap[(name, "gated_m0")] = acc.delta.sum() / 6000
        f["cp_per_position"] = [cmap.get((r.condition, r.gate), np.nan) for r in f.itertuples()]
    f["source"] = "Exp 20"
    e17 = pd.read_csv(RESULTS / "exp17_frontier.csv")
    keep = e17[e17.condition.isin(["ffn13_top10", "ffn13_top30", "ffn14_brake_top10",
                                   "value-best-of-top-3", "clean"])].copy()
    keep["source"] = "Exp 17"
    f = pd.concat([f, keep], ignore_index=True)
    f.to_csv(RESULTS / "exp20_frontier.csv", index=False)
    print(f.round(4).to_string(index=False), flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        for src, d in f.groupby("source"):
            ax.scatter(d.solve_rate * 100, d.cp_per_position, label=src, s=40)
            for r in d.itertuples():
                ax.annotate(r.condition, (r.solve_rate * 100, r.cp_per_position), fontsize=6)
        ax.set_xlabel("full-PV solve rate (%)")
        ax.set_ylabel("cp per CCRL position")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "exp20_frontier.png", dpi=150)
    except Exception as ex:
        print(f"plot skipped: {ex}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="eval", choices=["eval", "ccrl", "sf", "solve", "frontier"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    brake = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
    if args.part == "eval":
        best, zmeans = part_eval(model, brake)
        torch.save({"best": best, "zmeans": zmeans}, RESULTS / "exp20_params.pt")
    elif args.part == "ccrl":
        p = torch.load(RESULTS / "exp20_params.pt", weights_only=False)
        part_ccrl(model, brake, p["zmeans"], p["best"])
    elif args.part == "sf":
        part_sf()
    elif args.part == "solve":
        p = torch.load(RESULTS / "exp20_params.pt", weights_only=False)
        part_solve(model, p["zmeans"], p["best"])
    else:
        part_frontier()
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
