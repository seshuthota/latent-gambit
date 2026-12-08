"""Experiment 17: is the upstream FFN13-driver lever a better solve-rate / normal-play trade-off?

Full-PV solve rate on the 10k general puzzle set (Exp 4 evaluator) for FFN13 top-10/top-30 driver
mean-replacement on all squares, random-30 control, and the FFN14 top-10 brake, ungated and gated by
the one-ply value check (margin 0).  Costs come from Exp 16b's Stockfish scores and Exp 3/4 for the
brake rows.

First reproduces clean 88.55% and top-10 brake-off 90.37-90.38%.

Outputs results/exp17_solve.csv, exp17_frontier.csv.
"""
import argparse
import math
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, load_model
from run_exp2 import NeuronOff
import run_exp4 as e4
import run_exp14_common as c14

MARGINS = [-math.inf, 0.0]


@contextmanager
def ffn_ctx(model, key, mu):
    mod = getattr(c14.inner(model), c14.SQR13)

    def hook(mm, i, o):
        B = o.shape[0] // 64 if o.ndim == 2 else o.shape[0]
        o3 = o.reshape(B, 64, -1).clone()
        o3[..., key.to(o.device)] = mu.to(o.device, o.dtype)[:, key].expand(B, 64, -1)
        return o3.reshape(o.shape)

    h = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def logits(model, x, ffn=None, brake=()):
    out = []
    dev = model._model.device
    for s in range(0, len(x), 128):
        sl = slice(s, s + 128)
        if ffn is not None:
            with ffn_ctx(model, *ffn):
                with NeuronOff(model, brake):
                    p = model._model(x[sl].to(dev, torch.float32))[0].float().cpu()
        else:
            with NeuronOff(model, brake):
                p = model._model(x[sl].to(dev, torch.float32))[0].float().cpu()
        out.append(p)
    return torch.cat(out)


def make_decide(ffn=None, brake=()):
    def decide(model, boards):
        x = model._model.make_inputs(boards).cpu()
        mask = e4.legal_idx(model, boards)
        lc = logits(model, x)
        la = lc if (ffn is None and not len(brake)) else logits(model, x, ffn, brake)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    puzzles = pd.read_csv(LLL / "data/puzzles.csv")
    base = e4.puzzle_boards(puzzles)
    e4.MARGINS = list(MARGINS)

    oos = pd.read_csv(RESULTS / "exp10_oos.csv")
    lst = lambda s: [int(v) for v in oos[(oos.group == "A") & (oos.set == s)].neurons.iloc[0].split()]  # noqa: E731
    pz = torch.load(RESULTS / "exp14_pz_means_noB.pt", weights_only=False)
    mu13 = pz["sqr13_mean"]
    rest17 = [n for n in range(1024) if n not in set(lst("top30_brake")) | set(lst("top30_support"))]
    rnd30 = np.random.default_rng(0).choice(rest17, 30, replace=False)
    rank = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:10].tolist()
    conds = {
        "clean": (None, ()),
        "ffn13_top10": (("ffn", 13), torch.as_tensor(lst("top10_brake"))),
        "ffn13_top30": (("ffn", 13), torch.as_tensor(lst("top30_brake"))),
        "ffn13_random30_s0": (("ffn", 13), torch.as_tensor(rnd30)),
        "ffn14_brake_top10": (None, torch.as_tensor(rank)),
    }
    rows, clean_v = [], None
    for name, (ffn_mod, ns) in conds.items():
        if name == "clean":
            decide_fn, arm = make_decide(), ()
        elif ffn_mod is not None:
            decide_fn, arm = make_decide(ffn=(ns, mu13)), ("ffn13",)
        else:
            decide_fn, arm = make_decide(brake=ns.tolist()), ("brake",)
        r = e4.solve_rates(model, puzzles, base, [], None, decide_fn=decide_fn)
        v = r[-math.inf]
        if clean_v is None:
            clean_v = v
        gated = r[0.0]
        for tag, arr in [("ungated", v), ("gated_m0", gated)]:
            rows.append({"condition": name, "gate": tag, "solve_rate": arr.mean(),
                         "gained": int((arr & ~clean_v).sum()), "lost": int((~arr & clean_v).sum())})
            print(f"[17] {name:22s} {tag:9s} solve {arr.mean():.4f}  "
                  f"gained {int((arr & ~clean_v).sum())}  lost {int((~arr & clean_v).sum())}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "exp17_solve.csv", index=False)
    clean_rate = rows[0]["solve_rate"]
    print(f"clean reproduction: {clean_rate:.4f} (expected 0.8855)", flush=True)

    # ---- costs from Exp 16b (FFN13) and Exp 3/4 (FFN14 brake) ----
    moves = pd.read_csv(RESULTS / "exp16b_moves.csv")
    boards, _, _ = e4.ccrl_boards(model)
    cost = []
    for name, (ffn_mod, ns) in conds.items():
        if ffn_mod is None and name != "clean":
            c = pd.read_csv(RESULTS / "exp4_ccrl_cost.csv")
            for m, tag in [(-math.inf, "ungated"), (0.0, "gated_m0")]:
                row = c[(c.proposer == "top10") & (np.isclose(c.margin, m))].iloc[0]
                cost.append({"condition": name, "gate": tag, "cp_per_position": row.cp_per_position})
            continue
        if name == "clean":
            cost.append({"condition": "clean", "gate": "ungated", "cp_per_position": 0.0})
            continue
        key = {"ffn13_top10": "top10", "ffn13_top30": "top30", "ffn13_random30_s0": "random30_s0"}[name]
        decide_fn = make_decide(ffn=(ns, mu13))
        q, p, dq = [], [], []
        for s in range(0, len(boards), 1024):
            a, b_, d = decide_fn(model, boards[s:s + 1024])
            q += a; p += b_; dq.append(d)  # noqa: E702
        dq = torch.cat(dq)
        changed = np.array([a != b_ for a, b_ in zip(q, p)])
        d = moves[moves.condition == key].set_index("pos")
        for tag, acc in [("ungated", changed), ("gated_m0", changed & (dq.numpy() > 0))]:
            delta = d.delta.reindex(np.nonzero(acc)[0]).fillna(0)
            cost.append({"condition": name, "gate": tag, "cp_per_position": delta.sum() / len(boards),
                         "changed_frac": acc.mean()})
        print(f"[17] {name} cost ungated {cost[-2]['cp_per_position']:+.2f} "
              f"gated {cost[-1]['cp_per_position']:+.2f} cp/pos", flush=True)
    cdf = pd.DataFrame(cost)

    # ---- same table plus the Exp 3/4 reference rows ----
    s3 = pd.read_csv(RESULTS / "exp3a_solve_rates.csv").set_index("condition")
    s4 = pd.read_csv(RESULTS / "exp4_solve_rates.csv")
    s4b = pd.read_csv(RESULTS / "exp4b_solve_rates.csv")
    cst = pd.read_csv(RESULTS / "exp4_ccrl_cost.csv")
    ref = []
    for cond, label in [("top10", "Exp3 brake top-10 off"), ("top30", "Exp3 brake top-30 off"),
                        ("top100", "Exp3 brake top-100 off")]:
        ref.append({"condition": label, "gate": "ungated", "solve_rate": s3.loc[cond, "solve_rate"],
                    "cp_per_position": cst[(cst.proposer == cond) & (np.isclose(cst.margin, -math.inf))]
                    .cp_per_position.iloc[0], "source": "Exp 3"})
        ref.append({"condition": label, "gate": "gated_m0", "solve_rate": s4[(s4.proposer == cond) &
                    np.isclose(s4.margin, 0)].solve_rate.iloc[0],
                    "cp_per_position": cst[(cst.proposer == cond) & np.isclose(cst.margin, 0)]
                    .cp_per_position.iloc[0], "source": "Exp 3/4"})
    ref.append({"condition": "Exp3 steering", "gate": "ungated", "solve_rate": s3.loc["steering", "solve_rate"],
                "cp_per_position": cst[(cst.proposer == "steering") & np.isclose(cst.margin, -math.inf)]
                .cp_per_position.iloc[0], "source": "Exp 3"})
    ref.append({"condition": "Exp3 steering", "gate": "gated_m0", "solve_rate": s4[(s4.proposer == "steering") &
                np.isclose(s4.margin, 0)].solve_rate.iloc[0],
                "cp_per_position": cst[(cst.proposer == "steering") & np.isclose(cst.margin, 0)]
                .cp_per_position.iloc[0], "source": "Exp 3/4"})
    ref.append({"condition": "value-best-of-top-3", "gate": "gated_m0",
                "solve_rate": s4b[(s4b.proposer == "value_top3") & np.isclose(s4b.margin, 0)].solve_rate.iloc[0],
                "cp_per_position": 0.77, "source": "Exp 4 (cp from Exp 4 text)"})

    front = pd.DataFrame(rows).merge(cdf, on=["condition", "gate"], how="left")
    front["source"] = "Exp 17"
    front = pd.concat([front, pd.DataFrame(ref)], ignore_index=True)
    front.to_csv(RESULTS / "exp17_frontier.csv", index=False)
    print(front.round(4).to_string(index=False), flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        for src, d in front.groupby("source"):
            ax.scatter(d.solve_rate * 100, d.cp_per_position, label=src, s=40)
            for r in d.itertuples():
                ax.annotate(r.condition, (r.solve_rate * 100, r.cp_per_position), fontsize=6)
        ax.set_xlabel("full-PV solve rate (%)")
        ax.set_ylabel("cp per CCRL position")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "exp17_frontier.png", dpi=150)
    except Exception as ex:  # plotting is optional
        print(f"plot skipped: {ex}")
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
