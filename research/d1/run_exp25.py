"""Experiment 25: can the brake signal improve on the value check?

Split the 10k puzzles into selection/eval halves (seed 0); choose the brake-effect threshold on
selection. Policies P0-P4 as in the handover. All policies are blind (no answer).

Outputs results/exp25_failures.csv, exp25_policies.csv, exp25_ccrl.csv, exp25_frontier.png.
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
import run_exp4b as e4b
import run_exp14_common as c14
import run_exp22 as e22
import sf

BRAKE = None
TOP10 = None


@torch.no_grad()
def brake_logits_sq(model, x, sq, brake, bs=128):
    mod = getattr(inner(model), c14.SQR)
    dev = model._model.device
    bidx = torch.as_tensor(brake, dtype=torch.long, device=dev)
    out = []
    for s in range(0, len(x), bs):
        sl = slice(s, s + bs)
        B = len(x[sl])
        r = torch.arange(B, device=dev)
        q = sq[sl].to(dev)

        def hook(mm, i, o):
            o4 = o.reshape(B, 64, -1).clone()
            o4[r.unsqueeze(1), q.unsqueeze(1), bidx.unsqueeze(0)] = 0
            return o4.reshape(o.shape)
        h = mod.register_forward_hook(hook)
        try:
            out.append(model._model(x[sl].to(dev, torch.float32))[0].float().cpu())
        finally:
            h.remove()
    return torch.cat(out)


@torch.no_grad()
def decide_p1(model, boards, k=3, use_brake=False, tau=0.0):
    x = model._model.make_inputs(boards).cpu()
    mask = e4.legal_idx(model, boards)
    lc = policy_logits(model, x, 128)
    ll = e22.lens_logits(model, x, 128)
    q = lc.masked_fill(~mask, -math.inf).argmax(1)
    top = lc.masked_fill(~mask, -math.inf).topk(k, dim=1).indices
    m = ll.masked_fill(~mask, -math.inf).argmax(1)
    sq = torch.tensor([b.sq2idx(e4.to_uci(b, int(i))[2:4]) for b, i in zip(boards, m)])
    if use_brake:
        lz = brake_logits_sq(model, x, sq, BRAKE)
        beff = ((lz.gather(1, m[:, None]).squeeze(1) - lz.gather(1, q[:, None]).squeeze(1))
                - (lc.gather(1, m[:, None]).squeeze(1) - lc.gather(1, q[:, None]).squeeze(1)))
    cands, q_uci, p_uci, dq = [], [], [], torch.zeros(len(boards))
    for n, b in enumerate(boards):
        cs = [e4.to_uci(b, int(i)) for i in top[n] if mask[n, i]]
        mi = int(m[n])
        in_top = any(int(i) == mi for i in top[n])
        add = (mi != int(q[n])) and not in_top
        if use_brake:
            add = add and bool(beff[n] > tau)
        if add:
            mu = e4.to_uci(b, mi)
            if mu not in cs:
                cs.append(mu)
        cands.append(cs)
        q_uci.append(e4.to_uci(b, int(q[n])))
    kids, owner = [], []
    for n, (b, cs) in enumerate(zip(boards, cands)):
        for mm in cs:
            c = b.copy(history=8)
            c.push_uci(mm)
            kids.append(c)
            owner.append(n)
    _, wdl = e4.forward(model, model._model.make_inputs(kids).cpu())
    qv = (wdl[:, 2] - wdl[:, 0]).tolist()
    j = 0
    for n, cs in enumerate(cands):
        vals = qv[j:j + len(cs)]
        j += len(cs)
        p = int(np.argmax(vals))
        p_uci.append(cs[p])
        dq[n] = vals[p] - vals[0]
    return q_uci, p_uci, dq


@torch.no_grad()
def decide_topk_off(model, boards, k, neurons):
    x = model._model.make_inputs(boards).cpu()
    mask = e4.legal_idx(model, boards)
    with NeuronOff(model, neurons):
        lc = policy_logits(model, x, 128)
    top = lc.masked_fill(~mask, -math.inf).topk(k, dim=1).indices
    cands = [[e4.to_uci(b, i) for i in row if mask[n, i]] for n, (b, row) in enumerate(zip(boards, top))]
    kids = []
    for b, cs in zip(boards, cands):
        for m in cs:
            c = b.copy(history=8)
            c.push_uci(m)
            kids.append(c)
    _, wdl = e4.forward(model, model._model.make_inputs(kids).cpu())
    qv = (wdl[:, 2] - wdl[:, 0]).tolist()
    q_uci, p_uci, dq, j = [], [], torch.zeros(len(boards)), 0
    for n, cs in enumerate(cands):
        vals = qv[j:j + len(cs)]
        j += len(cs)
        p_uci.append(cs[int(np.argmax(vals))])
        q_uci.append(cs[0])
        dq[n] = vals[int(np.argmax(vals))] - vals[0]
    return q_uci, p_uci, dq


def solve(model, df, decide_fn):
    base = e4.puzzle_boards(df)
    e4.MARGINS = [-math.inf]
    r = e4.solve_rates(model, df, base, [], None, decide_fn=decide_fn)
    return r[-math.inf]


def failure_analysis(model, df, p0_decide, brake):
    base = [b.copy(history=8) for b in e4.puzzle_boards(df)]
    sols = [p.Moves.split(" ")[1:] for p in df.itertuples()]
    alive = np.ones(len(df), bool)
    fail = {}
    for step in range((max(len(s) for s in sols) + 1) // 2):
        mi = step * 2
        act = [i for i in range(len(df)) if alive[i] and mi < len(sols[i])]
        if not act:
            break
        for s in range(0, len(act), 1024):
            chunk = act[s:s + 1024]
            q, p, dq = p0_decide(model, [base[i] for i in chunk])
            for j, i in enumerate(chunk):
                if p[j] == sols[i][mi]:
                    continue
                c = base[i].copy(history=8)
                c.push_uci(p[j])
                if not c.pc_board.is_checkmate():
                    fail[i] = (base[i].copy(history=8), p[j], sols[i][mi], step)
                    alive[i] = False
        for i in act:
            if not alive[i]:
                continue
            if mi < len(sols[i]):
                base[i].push_uci(sols[i][mi])
                if mi + 1 < len(sols[i]):
                    base[i].push_uci(sols[i][mi + 1])
    print(f"P0 first failures: {len(fail)} / {len(df)}", flush=True)
    rows = []
    if not fail:
        return pd.DataFrame(rows)
    idxs = list(fail.keys())
    bs = [fail[i][0] for i in idxs]
    x = model._model.make_inputs(bs).cpu()
    mask = e4.legal_idx(model, bs)
    lc = policy_logits(model, x, 128)
    ll = e22.lens_logits(model, x, 128)
    top3 = lc.masked_fill(~mask, -math.inf).topk(3, dim=1).indices
    m13 = ll.masked_fill(~mask, -math.inf).argmax(1)
    ci = []
    for b, i in zip(bs, idxs):
        m = {u: int(k) for k, u in zip(*model.legal_moves(b))}
        ci.append(m.get(fail[i][2], -1))
    ci = torch.tensor(ci)
    sq = torch.tensor([b.sq2idx(fail[i][2][2:4]) for b, i in zip(bs, idxs)])
    lz = brake_logits_sq(model, x, sq, brake)
    beff = ((lz.gather(1, ci[:, None]).squeeze(1) - lz.gather(1, m13[:, None]).squeeze(1))
            - (lc.gather(1, ci[:, None]).squeeze(1) - lc.gather(1, m13[:, None]).squeeze(1)))
    for n, i in enumerate(idxs):
        rows.append({"puzzle": df.PuzzleId.iloc[i], "step": fail[i][3], "p0_move": fail[i][1],
                     "correct": fail[i][2], "correct_is_m13": int(m13[n] == ci[n]),
                     "correct_in_clean_top3": int(ci[n] in top3[n].tolist()),
                     "brake_eff_at_correct": float(beff[n])})
    return pd.DataFrame(rows)


def cost(model, boards, names_decides):
    """CCRL cost: always compare the policy move with the clean top move."""
    x = model._model.make_inputs(boards).cpu()
    mask = legal_mask(e3.ccrl_boards(model)[2])
    lc = policy_logits(model, x, 128).masked_fill(~mask, -math.inf)
    clean_idx = lc.argmax(1)
    clean = [e4.to_uci(b, int(i)) for b, i in zip(boards, clean_idx)]
    jobs = set()
    changed = {}
    for name, fn in names_decides.items():
        p = []
        for s in range(0, len(boards), 1024):
            _, b_, _ = fn(model, boards[s:s + 1024])
            p += b_
        ch = np.array([a != b_ for a, b_ in zip(clean, p)])
        changed[name] = (p, ch)
        for i in np.nonzero(ch)[0]:
            f = boards[i].fen()
            jobs |= {(f, None), (f, clean[i]), (f, p[i])}
    print(f"Cost: {len(jobs)} Stockfish evals", flush=True)
    sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
    clip = lambda s: max(-1000, min(1000, s))  # noqa: E731
    rows = []
    for name, (p, ch) in changed.items():
        delta = np.array([clip(sc[(boards[i].fen(), p[i])]) - clip(sc[(boards[i].fen(), clean[i])])
                          if ch[i] else 0.0 for i in range(len(boards))])
        rows.append({"policy": name, "changed_frac": ch.mean(), "cp_per_position": delta.sum() / len(boards),
                     "delta_mean_when_changed": delta[ch].mean() if ch.any() else 0.0})
    return pd.DataFrame(rows)


def main():
    global BRAKE, TOP10
    t00 = time.time()
    model = load_model("cuda")
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    BRAKE = ex2["rank_A"][:30].tolist()
    TOP10 = ex2["rank_A"][:10].tolist()
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(puzzles))
    half = len(puzzles) // 2
    sel = np.sort(perm[:half])
    ev = np.sort(perm[half:])
    ps, pe = puzzles.iloc[sel].reset_index(drop=True), puzzles.iloc[ev].reset_index(drop=True)
    print(f"selection {len(ps)} eval {len(pe)}", flush=True)

    p0 = lambda m, b: e4b.decide_topk(m, b, 3)
    # reproduce full 10k
    full = solve(model, puzzles, p0)
    print(f"P0 full 10k solve {full.mean():.4f} (expected 0.9522)", flush=True)

    p0_sel = solve(model, ps, p0)
    p0_ev = solve(model, pe, p0)
    print(f"P0 selection {p0_sel.mean():.4f} eval {p0_ev.mean():.4f}", flush=True)

    # choose tau on selection for P2
    taus = [0.0, 0.2, 0.4, 0.6, 0.8]
    tau_rows = []
    for t in taus:
        fn = lambda m, b, t=t: decide_p1(m, b, 3, True, t)
        v = solve(model, ps, fn)
        tau_rows.append({"tau": t, "solve_selection": v.mean()})
        print(f"P2 tau {t}: selection {v.mean():.4f}", flush=True)
    tau = float(pd.DataFrame(tau_rows).sort_values("solve_selection", ascending=False).tau.iloc[0])
    print(f"chosen tau {tau}", flush=True)

    policies = {
        "P0_value_top3": p0,
        "P1_plus_m13": lambda m, b: decide_p1(m, b, 3, False, 0.0),
        "P2_plus_m13_brake": lambda m, b: decide_p1(m, b, 3, True, tau),
        "P3_value_top4": lambda m, b: e4b.decide_topk(m, b, 4),
        "P3_value_top5": lambda m, b: e4b.decide_topk(m, b, 5),
        "P4_P0_on_brakeoff": lambda m, b: decide_topk_off(m, b, 3, TOP10),
    }
    rows = [{"policy": "P0_value_top3", "split": "eval", "solve_rate": p0_ev.mean(),
             "gained_vs_P0": 0, "lost_vs_P0": 0}]
    for name, fn in list(policies.items())[1:]:
        v = solve(model, pe, fn)
        rows.append({"policy": name, "split": "eval", "solve_rate": v.mean(),
                     "gained_vs_P0": int((v & ~p0_ev).sum()), "lost_vs_P0": int((~v & p0_ev).sum())})
        print(f"{name}: eval {v.mean():.4f} gained {int((v & ~p0_ev).sum())} "
              f"lost {int((~v & p0_ev).sum())}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "exp25_policies.csv", index=False)

    # failure analysis on eval
    fa = failure_analysis(model, pe, p0, BRAKE)
    fa.to_csv(RESULTS / "exp25_failures.csv", index=False)
    if len(fa):
        print(f"failures: correct==m13 {fa.correct_is_m13.mean():.3f}, "
              f"correct in clean top3 {fa.correct_in_clean_top3.mean():.3f}, "
              f"brake eff mean {fa.brake_eff_at_correct.mean():+.3f}", flush=True)

    # CCRL costs
    boards, _, _ = e3.ccrl_boards(model)
    crow = cost(model, boards, {"P0_value_top3": p0, "P1_plus_m13": policies["P1_plus_m13"],
                                "P2_plus_m13_brake": policies["P2_plus_m13_brake"],
                                "P3_value_top4": policies["P3_value_top4"],
                                "P4_P0_on_brakeoff": policies["P4_P0_on_brakeoff"]})
    crow.to_csv(RESULTS / "exp25_ccrl.csv", index=False)
    print(crow.round(3).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
