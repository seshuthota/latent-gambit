"""Experiment 2: which FFN14 neurons carry the override?

Neuron = one of the 1024 squared-ReLU units of encoder14's FFN; "off" = activation zeroed on all 64
squares (zero is the unit's natural rest state).

Part 1  Attribution patching. For every position, grad of a metric w.r.t. the neuron activations;
        predicted effect of zeroing neuron i = -sum_squares grad_i * a_i.
        Metrics: A, C -> gap = logit(T) - logit(Q);  D -> log p(clean top move).
Part 2  Check the attribution against real single-neuron ablations (top + random neurons).
Part 3  Zero the top-k neurons, for k in K, under two rankings + random sets.
        Neurons are ranked on the *selection* halves of A/C/D and scored on the other halves;
        B is never used for selection.
Part 4  Steering link: apply the paper's steering (threats_opponent_ph, encoder13/ln2, alpha -0.5)
        and attribute its effect on the gap to FFN14 neurons (first-order mediation).
"""
import pickle
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, interventions, legal_mask, load_group, load_model, policy_logits
from run_exp1 import run_group, summarize

K = [1, 3, 10, 30, 100, 300]
N_NEU = 1024
SQR = "encoder14/ffn/dense1/sqrrelu/sqr"


def subset(g, idx):
    idx = torch.as_tensor(idx)
    return {k: (v[idx] if torch.is_tensor(v) and len(v) == len(g["x"]) else
                [v[i] for i in idx.tolist()] if isinstance(v, list) else v) for k, v in g.items()}


def halves(n, seed=0):
    p = np.random.default_rng(seed).permutation(n)
    return np.sort(p[: n // 2]), np.sort(p[n // 2:])


class NeuronOff:
    """Zero the given FFN14 neurons on all squares."""
    def __init__(self, model, neurons):
        self.mod, self.idx = getattr(inner(model), SQR), torch.as_tensor(list(neurons), dtype=torch.long)

    def __enter__(self):
        def hook(m, i, o):
            o = o.clone()
            o[..., self.idx.to(o.device)] = 0
            return o
        self.h = self.mod.register_forward_hook(hook) if len(self.idx) else None

    def __exit__(self, *a):
        if self.h:
            self.h.remove()


def metric(logits, g, sl, clean_top=None):
    r = torch.arange(len(logits), device=logits.device)
    if clean_top is None:
        return logits[r, g["T"][sl].to(logits.device)] - logits[r, g["Q"][sl].to(logits.device)]
    mask = legal_mask(g["legal"][sl]).to(logits.device)
    lp = torch.log_softmax(logits.masked_fill(~mask, float("-inf")), 1)
    return lp[r, clean_top[sl].to(logits.device)]


def attribute(model, g, clean_top=None, steer=None, bs=128):
    """Returns attr (N, 1024) = predicted metric change from zeroing each neuron, act (N, 1024) summed
    over squares, and if steer is given, the activations under steering (N, 1024 summed)."""
    mod = getattr(inner(model), SQR)
    store = {}

    def keep(m, i, o):
        a = o.detach().requires_grad_(True)
        store["a"] = a
        return a

    attr, act, act_steer = [], [], []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        x = g["x"][sl].to(model._model.device, torch.float32)
        h = mod.register_forward_hook(keep)
        with torch.enable_grad():
            logits = model._model(x)[0]
            metric(logits, g, sl, clean_top).sum().backward()
        h.remove()
        a = store["a"]
        B = len(x)
        attr.append(-(a.grad * a).reshape(B, 64, N_NEU).sum(1).detach().cpu())
        act.append(a.detach().reshape(B, 64, N_NEU).sum(1).cpu())
        if steer is not None:
            rec = {}
            h1 = steer.register(model)
            h2 = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("a", o.detach()))
            with torch.no_grad():
                model._model(x)
            h1.remove(); h2.remove()  # noqa: E702
            act_steer.append(rec["a"].reshape(B, 64, N_NEU).sum(1).cpu())
            # first-order mediation: grad . (a_steer - a_clean), per neuron
            attr[-1] = (attr[-1], ((a.grad * (rec["a"] - a.detach())).reshape(B, 64, N_NEU).sum(1)).cpu())
    if steer is not None:
        return torch.cat([t[0] for t in attr]), torch.cat(act), torch.cat(act_steer), torch.cat([t[1] for t in attr])
    return torch.cat(attr), torch.cat(act)


class Steer:
    def __init__(self, concept="threats_opponent_ph", layer="13", strength=-0.5):
        vecs = pickle.load(open(LLL / "results/steering/gradient_vectors.pkl", "rb"))
        norms = pickle.load(open(LLL / "results/steering/layer_mean_norms.pkl", "rb"))
        v = vecs[(concept, layer)].float()
        self.v = v / v.norm()
        self.alpha = strength * norms[layer]
        self.layer = int(layer)

    def register(self, model):
        mod = getattr(inner(model), f"encoder{self.layer}/ln2")
        v, a = self.v, self.alpha
        return mod.register_forward_hook(lambda m, i, o: o + a * v.to(o.device, o.dtype))


def evaluate(model, groups, clean, neurons=(), steer=None):
    row = {}
    for n, g in groups.items():
        h = steer.register(model) if steer else None
        with NeuronOff(model, neurons):
            res = run_group(model, g, [], None)
        if h:
            h.remove()
        row.update(summarize(n, g, res, clean[n]))
    return row


def main():
    t00 = time.time()
    model = load_model()
    full = {n: load_group(n) for n in ("A", "B", "C", "D")}
    split = {n: halves(len(full[n]["x"])) for n in ("A", "C", "D")}
    sel = {n: subset(full[n], split[n][0]) for n in split}
    ev = {n: subset(full[n], split[n][1]) for n in split} | {"B": full["B"]}
    ev = {n: ev[n] for n in ("A", "B", "C", "D")}

    clean_ev = {n: run_group(model, g, [], None) for n, g in ev.items()}
    clean_sel_D = run_group(model, sel["D"], [], None)

    # ---- Part 1: attribution on the selection halves ----
    t0 = time.time()
    attr = {}
    for n in ("A", "C"):
        attr[n], _ = attribute(model, sel[n])
    attr["D"], actD = attribute(model, sel["D"], clean_top=clean_sel_D["top1"])
    mA, mC, mD = (attr[n].mean(0) for n in "ACD")
    print(f"[1] attribution done ({time.time() - t0:.0f}s). Predicted mean gap change on A if zeroed: "
          f"top neuron {mA.max():.3f}, 10th {mA.sort(descending=True).values[9]:.3f}, sum of positives "
          f"{mA.clamp(min=0).sum():.2f}, sum of negatives {mA.clamp(max=0).sum():.2f}", flush=True)

    rank_A = torch.argsort(mA, descending=True)
    spec = mA + mC.clamp(max=0) + mD.clamp(max=0)
    rank_spec = torch.argsort(spec, descending=True)

    # ---- Part 2: validate attribution with real single-neuron ablation (eval halves, 600 each) ----
    t0 = time.time()
    rng = np.random.default_rng(1)
    probe = list(rank_A[:30].tolist()) + list(rng.choice(N_NEU, 30, replace=False))
    vA, vC = subset(ev["A"], np.arange(600)), subset(ev["C"], np.arange(600))
    cA, cC = run_group(model, vA, [], None), run_group(model, vC, [], None)
    pa, pc = attribute(model, vA)[0].mean(0), attribute(model, vC)[0].mean(0)
    val = []
    for i in probe:
        with NeuronOff(model, [i]):
            ra, rc = run_group(model, vA, [], None), run_group(model, vC, [], None)
        val.append({"neuron": i, "pred_A": pa[i].item(), "real_A": (ra["gap"] - cA["gap"]).mean().item(),
                    "pred_C": pc[i].item(), "real_C": (rc["gap"] - cC["gap"]).mean().item()})
    val = pd.DataFrame(val)
    val.to_csv(RESULTS / "exp2_validation.csv", index=False)
    r_a = np.corrcoef(val.pred_A, val.real_A)[0, 1]
    r_c = np.corrcoef(val.pred_C, val.real_C)[0, 1]
    print(f"[2] attribution vs real single-neuron ablation (60 neurons): r_A={r_a:.3f} r_C={r_c:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---- Part 3: top-k sets on held-out halves ----
    rows = [{"ranking": "clean", "k": 0} | evaluate(model, ev, clean_ev)]
    sets = [("by_A", rank_A), ("specific", rank_spec)]
    sets += [(f"random{s}", torch.as_tensor(np.random.default_rng(100 + s).permutation(N_NEU))) for s in range(3)]
    for name, rank in sets:
        for k in K:
            t0 = time.time()
            r = {"ranking": name, "k": k} | evaluate(model, ev, clean_ev, rank[:k].tolist())
            rows.append(r)
            print(f"[3] {name:9s} k={k:4d}  A flip {r['A_flip']:.3f}  B flip {r['B_flip']:.3f}  "
                  f"C break {r['C_break']:.3f}  D agree {r['D_top1_agree']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- Part 4: steering, and which neurons mediate it ----
    steer = Steer()
    rows.append({"ranking": "steering(paper)", "k": 0} | evaluate(model, ev, clean_ev, steer=steer))
    r = rows[-1]
    print(f"[4] paper steering: A flip {r['A_flip']:.3f}  B flip {r['B_flip']:.3f}  C break {r['C_break']:.3f}  "
          f"D agree {r['D_top1_agree']:.3f}", flush=True)
    _, actA, actA_st, medA = attribute(model, sel["A"], steer=steer)
    pd.DataFrame(rows).to_csv(RESULTS / "exp2_topk.csv", index=False)

    med = medA.mean(0)  # predicted gap change via each neuron's steering-induced activation change
    top_med = torch.argsort(med, descending=True)
    overlap = {k: len(set(top_med[:k].tolist()) & set(rank_A[:k].tolist())) for k in (10, 30, 100)}
    print(f"[4] steering-mediated gap change, first-order: total {med.sum():.3f}, top-10 neurons carry "
          f"{med[top_med[:10]].sum():.3f}, top-100 {med[top_med[:100]].sum():.3f}. Overlap of top mediators with "
          f"top attribution neurons: {overlap}", flush=True)

    torch.save({"split": split, "attr": attr, "rank_A": rank_A, "rank_spec": rank_spec, "spec": spec,
                "actD": actD, "steer_act_clean": actA, "steer_act": actA_st, "steer_mediation": medA},
               RESULTS / "exp2_attr.pt")
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
