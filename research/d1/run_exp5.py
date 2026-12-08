"""Experiment 5: do the override neurons affect the policy head but not the value head?

Root position = the position where the move is chosen. q = W - L from the side to move.
Positions: held-out halves from Exp 2 (A eval, C eval, D eval). Neuron sets: Exp 2 ranking.

Part 1  Root ablation: zero top-10/30/100 (and random-100) override neurons; change in the policy metric
        (A, C: gap = logit T - logit Q; D: log p of clean top move) and in root q.
Part 2  Per-neuron linearized effects at the root (attribution = -grad . activation, validated in Exp 2)
        for the policy metric and for root q, all 1024 neurons. Where do the override neurons sit?
Part 3  Value head's own lookahead: children after T and after Q (group A eval). Child q from our view,
        clean vs neurons zeroed *in the child pass*, plus per-neuron attribution of q(T) - q(Q).
"""
import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, legal_mask, load_group, load_model
from leela_interp import LeelaBoard
from run_exp2 import SQR, NeuronOff, subset
from run_exp4 import to_uci

N = 1024
BS = 128


def root_q(wdl_logits):
    p = torch.softmax(wdl_logits.float(), 1)
    return p[:, 0] - p[:, 2]


def child_q(wdl_logits):
    """Child position: opponent to move, so our q = their L - their W."""
    p = torch.softmax(wdl_logits.float(), 1)
    return p[:, 2] - p[:, 0]


def policy_metric(logits, g, sl, clean_top=None):
    r = torch.arange(len(logits), device=logits.device)
    if clean_top is None:
        return logits[r, g["T"][sl].to(logits.device)] - logits[r, g["Q"][sl].to(logits.device)]
    mask = legal_mask(g["legal"][sl]).to(logits.device)
    lp = torch.log_softmax(logits.masked_fill(~mask, float("-inf")), 1)
    return lp[r, clean_top[sl].to(logits.device)]


@torch.no_grad()
def run(model, x, neurons=()):
    P, V = [], []
    for s in range(0, len(x), 256):
        with NeuronOff(model, neurons):
            p, v, _ = model._model(x[s:s + 256].to(model._model.device, torch.float32))
        P.append(p.float().cpu())
        V.append(v.float().cpu())
    return torch.cat(P), torch.cat(V)


def attribute(model, x, metric_fn):
    """metric_fn(policy_logits, wdl_logits, slice) -> (B,) ; returns (N_pos, 1024) predicted change if zeroed."""
    mod = getattr(inner(model), SQR)
    store, out = {}, []

    def keep(m, i, o):
        a = o.detach().requires_grad_(True)
        store["a"] = a
        return a

    for s in range(0, len(x), BS):
        sl = slice(s, s + BS)
        h = mod.register_forward_hook(keep)
        with torch.enable_grad():
            p, v, _ = model._model(x[sl].to(model._model.device, torch.float32))
            metric_fn(p, v, sl).sum().backward()
        h.remove()
        a = store["a"]
        out.append(-(a.grad * a).reshape(-1, 64, N).sum(1).detach().cpu())
    return torch.cat(out)


def main():
    model = load_model()
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    rank, split = ex2["rank_A"].tolist(), ex2["split"]
    rnd = np.random.default_rng(100).permutation(N).tolist()
    sets = {"top10": rank[:10], "top30": rank[:30], "top100": rank[:100], "random100": rnd[:100]}
    G = {n: subset(load_group(n), split[n][1]) for n in ("A", "C", "D")}

    # clean top move for D (policy metric there)
    clean = {n: run(model, g["x"]) for n, g in G.items()}
    dtop = clean["D"][0].masked_fill(~legal_mask(G["D"]["legal"]), float("-inf")).argmax(1)

    def pol(n, logits, sl=slice(None)):
        return policy_metric(logits, G[n], sl, dtop if n == "D" else None)

    # ---- Part 1 ----
    rows = []
    for n, g in G.items():
        p0, v0 = clean[n]
        m0, q0 = pol(n, p0), root_q(v0)
        rows.append({"group": n, "set": "(clean spread)", "d_policy_mean": float("nan"),
                     "d_q_mean": float("nan"), "abs_d_q_mean": float("nan"),
                     "q_std": q0.std().item(), "policy_std": m0.std().item()})
        for name, ns in sets.items():
            p1, v1 = run(model, g["x"], ns)
            dm, dqv = pol(n, p1) - m0, root_q(v1) - q0
            rows.append({"group": n, "set": name, "d_policy_mean": dm.mean().item(),
                         "d_q_mean": dqv.mean().item(), "abs_d_q_mean": dqv.abs().mean().item(),
                         "q_std": q0.std().item(), "policy_std": m0.std().item()})
    p1 = pd.DataFrame(rows)
    p1.to_csv(RESULTS / "exp5_root_ablation.csv", index=False)

    # ---- Part 2 ----
    stats, keep = [], {}
    for n, g in G.items():
        aP = attribute(model, g["x"], lambda p, v, sl, n=n: pol(n, p, sl)).mean(0)
        aV = attribute(model, g["x"], lambda p, v, sl: root_q(v)).mean(0)
        keep[n] = (aP, aV)
        zP, zV = aP / aP.std(), aV / aV.std()
        top = torch.tensor(rank[:30])
        pct = lambda a, i: (a.abs() < a[i].abs()).float().mean().item()  # noqa: E731
        stats.append({"group": n, "corr_policy_value": np.corrcoef(aP, aV)[0, 1],
                      "top30_mean_z_policy": zP[top].mean().item(), "top30_mean_z_value": zV[top].mean().item(),
                      "top30_median_abs_value_pct": float(np.median([pct(aV, i) for i in rank[:30]])),
                      "top30_median_abs_policy_pct": float(np.median([pct(aP, i) for i in rank[:30]])),
                      "value_effect_share_top30": (aV[top].abs().sum() / aV.abs().sum()).item(),
                      "policy_effect_share_top30": (aP[top].abs().sum() / aP.abs().sum()).item()})
    p2 = pd.DataFrame(stats)
    p2.to_csv(RESULTS / "exp5_linearized.csv", index=False)

    # ---- Part 3: children after T and Q, group A eval ----
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    kT, kQ = [], []
    for pid, qi in zip(G["A"]["ids"], G["A"]["Q"]):
        b = LeelaBoard.from_pgn(hist[pid])
        b.push_uci(fp.Moves[pid].split(" ")[0])
        for lst, mv in ((kT, fp.Moves[pid].split(" ")[1]), (kQ, to_uci(b, qi))):
            c = b.copy(history=8)
            c.push_uci(mv)
            lst.append(c)
    xT, xQ = model._model.make_inputs(kT).cpu(), model._model.make_inputs(kQ).cpu()
    rows3 = []
    for name, ns in [("clean", [])] + list(sets.items()):
        qT, qQ = child_q(run(model, xT, ns)[1]), child_q(run(model, xQ, ns)[1])
        rows3.append({"set": name, "q_after_T": qT.mean().item(), "q_after_Q": qQ.mean().item(),
                      "gap_mean": (qT - qQ).mean().item(), "prefers_T": (qT > qQ).float().mean().item()})
    p3 = pd.DataFrame(rows3)
    p3.to_csv(RESULTS / "exp5_children.csv", index=False)
    aT = attribute(model, xT, lambda p, v, sl: child_q(v)).mean(0)
    aQ = attribute(model, xQ, lambda p, v, sl: child_q(v)).mean(0)
    aCh = aT - aQ  # predicted change of q(T) - q(Q) if each neuron is zeroed in the child passes
    aP_A = keep["A"][0]
    torch.save({"linearized": keep, "child_gap_attr": aCh, "sets": sets}, RESULTS / "exp5_attr.pt")

    pd.set_option("display.width", 220)
    print("PART 1 root ablation\n", p1.round(4).to_string(index=False))
    print("\nPART 2 linearized per-neuron effects\n", p2.round(3).to_string(index=False))
    print("\nPART 3 children (group A eval)\n", p3.round(4).to_string(index=False))
    top = torch.tensor(rank[:30])
    print(f"\nchild value-gap attribution: top-30 override neurons sum {aCh[top].sum():.4f} "
          f"(all 1024: {aCh.sum():.4f}; |.| share of top-30 {aCh[top].abs().sum() / aCh.abs().sum():.3f}); "
          f"corr with root policy-gap attribution across neurons {np.corrcoef(aCh, aP_A)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
