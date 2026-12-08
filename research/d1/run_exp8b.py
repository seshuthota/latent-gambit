"""Experiment 8b: why is the brake move-specific? A weight-level linearization.

With the brake off, T's logit rises by ~+1.10, other moves to the same target square by ~+0.32,
and all other moves by ~+0.04 (Exp 7). Here we push each brake neuron's output direction through
dense2 -> final LayerNorm -> policy dense1 (Mish, local derivative) -> policy K/Q, and compare the
predicted logit changes for moves that share the target square t1.

The key change at t1 is shared by every move to t1; only the query at the move's from-square
differs. So the T / other-move ratio isolates the query. We also compare with real NeuronOff logits.

Outputs:
  results/exp8b_weights.csv     category means (predicted vs real) + summary checks
  results/exp8b_per_neuron.csv  per-neuron key direction and query dot products
  results/exp8b_per_position.csv  per-position predicted vs real dlogit(T)
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import LLL, RESULTS, inner, load_model, policy_logits
from leela_interp import LeelaBoard
from run_exp2 import NeuronOff
import run_exp8_common as c8


def init(model, i):
    return getattr(inner(model).initializers, f"onnx_initializer_{i}")


def mish_prime(z):
    sp = torch.nn.functional.softplus(z)
    t = torch.tanh(sp)
    return t + z * (1 - t * t) * torch.sigmoid(z)


def ln_jvp(h, delta, gamma, eps):
    """First-order effect of perturbing the pre-LN vector h by delta (last dim = 768)."""
    mu = h.mean(-1, keepdim=True)
    hc = h - mu
    sig = torch.sqrt((hc * hc).mean(-1, keepdim=True) + eps)
    dm = delta.mean(-1, keepdim=True)
    dot = (hc * delta).sum(-1, keepdim=True)
    return gamma * ((delta - dm) / sig - hc * dot / (h.shape[-1] * sig ** 3))


def self_check(gamma, eps):
    torch.manual_seed(0)
    h = (torch.randn(5, 768) * 2).double()
    d = torch.randn(5, 768).double()
    gamma, eps = gamma.double(), float(eps)
    out = ln_jvp(h, d, gamma, eps)

    def ln(v):
        mu = v.mean(-1, keepdim=True)
        return gamma * (v - mu) / torch.sqrt(((v - mu) ** 2).mean(-1, keepdim=True) + eps)

    # forward-mode JVP by central finite difference (double precision avoids the float32
    # round-off that makes the naive check look inaccurate)
    e = 1e-6
    fd = (ln(h + e * d) - ln(h - e * d)) / (2 * e)
    return float((out - fd).abs().max())


@torch.no_grad()
def capture(model, g, brake, bs=32):
    """Per-position h (LN input), z1 (policy dense1 pre-activation), q, k, and brake activations."""
    D = c8.named(model)
    m = inner(model)
    dev = c8.dev_of(model)
    out = {k: [] for k in ("h", "z1", "q", "k", "a")}
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec, hs = {}, []

        def pre(mm, args, rec=rec):
            rec["h"] = args[0]

        hs.append(D["encoder14/ln2"].register_forward_pre_hook(pre))
        for name, key in (("policy/dense1/add", "z1"), ("policy/Q/add", "q"), ("policy/K/add", "k")):
            def keep(mm, i, o, key=key):
                rec[key] = o
            hs.append(D[name].register_forward_hook(keep))

        def sqr(mm, i, o):
            rec["a"] = o.reshape(B, 64, -1)
        hs.append(D[c8.SQR].register_forward_hook(sqr))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            for h in hs:
                h.remove()
        out["h"].append(rec["h"].reshape(B, 64, 768).float().cpu())
        for key in ("z1", "q", "k"):
            out[key].append(rec[key].reshape(B, 64, 768).float().cpu())
        out["a"].append(rec["a"][:, :, brake].float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t00 = time.time()

    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    g = c8.prepare("A", split, fp)
    if args.limit:
        g = c8.subset(g, np.arange(min(args.limit, len(g["x"]))))
    print(f"A eval n={len(g['x'])}", flush=True)

    # weights / constants
    W2 = init(model, 429).float()          # (1024, 768) dense2
    Wd1, bd1 = init(model, 432).float(), init(model, 433).float()
    WQ, WK = init(model, 434).float(), init(model, 437).float()
    scale = float(init(model, 440))
    ln = c8.named(model)["encoder14/ln2"]
    gamma, eps = ln.weight.float(), ln.eps
    print(f"dense2 {tuple(W2.shape)}  dense1 {tuple(Wd1.shape)}  Q/K {tuple(WQ.shape)}  scale {scale:.6f}",
          flush=True)
    print(f"[self-check] LN JVP max abs error vs autograd: {self_check(gamma, eps):.2e}", flush=True)
    # Mish derivative check
    zz = torch.randn(1000) * 3
    zz.requires_grad_(True)
    (gg,) = torch.autograd.grad((zz * torch.tanh(torch.nn.functional.softplus(zz))).sum(), zz)
    print(f"[self-check] Mish' max abs error: {float((mish_prime(zz.detach()) - gg).abs().max()):.2e}",
          flush=True)

    # clean capture + real logits
    t0 = time.time()
    cap = capture(model, g, brake, args.bs)
    lc = policy_logits(model, g["x"], batch_size=64)
    with NeuronOff(model, brake):
        la = policy_logits(model, g["x"], batch_size=64)
    dl = (la - lc)
    print(f"captured and ran clean/ablated logits ({time.time() - t0:.0f}s)", flush=True)

    rows = np.arange(len(g["x"]))
    a_t1 = cap["a"][rows, g["t1"]].numpy()               # (N,30)

    # boards and move bookkeeping
    boards, T_uci, moves = [], [], []
    for pid in g["ids"]:
        b = LeelaBoard.from_pgn(hist[pid])
        b.push_uci(fp.Moves[pid].split(" ")[0])
        boards.append(b)
        T_uci.append(fp.Moves[pid].split(" ")[1])
        idx, ucis = model.legal_moves(b)
        moves.append(list(zip(idx, ucis)))
    print(f"built {len(boards)} boards ({time.time() - t0:.0f}s)", flush=True)

    # per-position loop
    W2b = W2[brake]                                        # (30,768)
    pred_T, real_T = [], []
    has_other = []
    cat = {"T": ([], []), "same target square": ([], []), "moves from t1": ([], []), "all other moves": ([], [])}
    per_neuron = {"pred_T": [], "pred_other": []}
    key_stats = {"rel_dk": [], "cos_qT": [], "cos_qother": [], "q_ratio": []}
    for n in range(len(g["x"])):
        h = cap["h"][n]                                    # (64,768)
        z1 = cap["z1"][n]
        q = cap["q"][n]
        k = cap["k"][n]
        t1 = int(g["t1"][n])
        b = boards[n]
        T = T_uci[n].rstrip("n")
        T_from, T_to = b.sq2idx(T[:2]), b.sq2idx(T[2:4])
        assert T_to == t1
        # contributions of the 30 brake neurons at t1 (positive = brake-on contribution)
        dh = a_t1[n][:, None] * W2b.numpy()               # (30,768)
        dh = torch.from_numpy(dh).float()
        dy = ln_jvp(h[t1][None].expand(30, -1), dh, gamma, eps)
        dz = dy @ Wd1
        dhid = dz * mish_prime(z1[t1][None])
        dk = dhid @ WK                                    # (30,768) contribution to key at t1
        dq = dhid @ WQ                                    # (30,768) contribution to query at t1
        dk_tot, dq_tot = dk.sum(0), dq.sum(0)

        # legal move categories (skip promotions: the bilinear head has extra promotion terms)
        to_t1, from_t1, other = [], [], []
        for idx, uci in moves[n]:
            u = uci.rstrip("n")
            if len(u) > 4:
                continue
            f, t = b.sq2idx(u[:2]), b.sq2idx(u[2:4])
            if f == T_from and t == t1:
                continue
            (to_t1 if t == t1 else from_t1 if f == t1 else other).append((idx, f, t))

        # predicted change in logit when the brake is switched off = -(brake contribution)
        pT = float(-scale * (q[T_from] @ dk_tot))
        pOther = float(np.mean([-scale * (q[f] @ dk_tot) for _, f, _ in to_t1])) if to_t1 else np.nan
        pFrom = float(np.mean([-scale * (dq_tot @ k[t]) for _, _, t in from_t1])) if from_t1 else np.nan
        pred_T.append(pT)
        real_T.append(float(dl[n, g["T"][n]]))
        cat["T"][0].append(pT); cat["T"][1].append(float(dl[n, g["T"][n]]))
        if to_t1:
            cat["same target square"][0].extend([pOther] * len(to_t1))
            cat["same target square"][1].extend([float(dl[n, i]) for i, _, _ in to_t1])
        if from_t1:
            cat["moves from t1"][0].extend([pFrom] * len(from_t1))
            cat["moves from t1"][1].extend([float(dl[n, i]) for i, _, _ in from_t1])
        # by construction every remaining move is predicted 0
        cat["all other moves"][0].extend([0.0] * len(other))
        cat["all other moves"][1].extend([float(dl[n, i]) for i, _, _ in other])

        # per-neuron query-key dots (predicted brake-off change)
        qT = q[T_from]
        per_neuron["pred_T"].append([float(-scale * (qT @ dk[j])) for j in range(len(brake))])
        has_other.append(bool(to_t1))
        if to_t1:
            per_neuron["pred_other"].append(
                [float(np.mean([-scale * (q[f] @ dk[j]) for _, f, _ in to_t1])) for j in range(len(brake))])

        # key-only statistics: how big is dk and how aligned with q_T vs the other queries?
        key_stats["rel_dk"].append(float(dk_tot.norm() / k[t1].norm()))
        key_stats["cos_qT"].append(float(torch.nn.functional.cosine_similarity(qT, dk_tot, dim=0)))
        if to_t1:
            qo = torch.stack([q[f] for _, f, _ in to_t1]).mean(0)
            key_stats["cos_qother"].append(float(torch.nn.functional.cosine_similarity(qo, dk_tot, dim=0)))
            key_stats["q_ratio"].append(float((qT @ dk_tot) / (qo @ dk_tot)))

    pred_T, real_T = np.asarray(pred_T), np.asarray(real_T)
    print(f"[per-position] pred_T mean {pred_T.mean():+.3f}  real_T mean {real_T.mean():+.3f}  "
          f"r={np.corrcoef(pred_T, real_T)[0, 1]:.3f}  slope={np.polyfit(pred_T, real_T, 1)[0]:.3f}",
          flush=True)

    rows_csv = []
    for name, (pv, rv) in cat.items():
        rows_csv.append({"section": "category", "item": name, "n": len(rv),
                         "pred": float(np.mean(pv)), "real": float(np.mean(rv)),
                         "ratio_to_T": np.nan})
    base_p = np.mean(cat["T"][0])
    base_r = np.mean(cat["T"][1])
    for row in rows_csv:
        row["ratio_to_T"] = row["pred"] / base_p if base_p else np.nan
        row["real_ratio_to_T"] = row["real"] / base_r if base_r else np.nan
    summary = [
        ("per_position_corr_T", np.corrcoef(pred_T, real_T)[0, 1], pred_T.mean()),
        ("per_position_slope_T", np.polyfit(pred_T, real_T, 1)[0], np.polyfit(pred_T, real_T, 1)[1]),
        ("mean_rel_dk_norm", float(np.mean(key_stats["rel_dk"])), np.nan),
        ("mean_cos_qT_dk", float(np.mean(key_stats["cos_qT"])), np.nan),
        ("mean_cos_qOther_dk", float(np.nanmean(key_stats["cos_qother"])), np.nan),
        ("mean_q_ratio_T_over_other", float(np.nanmean(key_stats["q_ratio"])), np.nan),
    ]
    for name, pred, real in summary:
        rows_csv.append({"section": "summary", "item": name, "n": len(pred_T), "pred": pred, "real": real,
                         "ratio_to_T": np.nan})
    pd.DataFrame(rows_csv).to_csv(RESULTS / "exp8b_weights.csv", index=False)

    # per-neuron
    pT = np.asarray(per_neuron["pred_T"])                 # (N,30)
    pO = np.asarray(per_neuron["pred_other"])             # (N_other,30)
    mask = np.asarray(has_other)
    fam = {**{i: "king" for i in (18, 554, 588)}, **{i: "capture" for i in (419, 426, 804, 331, 300)}}
    rows_n = []
    for j, nid in enumerate(brake):
        mt, mo = pT[mask, j].mean(), pO[:, j].mean()
        rows_n.append({"neuron": int(nid), "family": fam.get(int(nid), "other"),
                       "a_t1_mean": float(a_t1[:, j].mean()),
                       "pred_T_mean": float(pT[:, j].mean()),
                       "pred_T_mean_matched": float(mt),
                       "pred_other_mean": float(mo),
                       "ratio_T_over_other": float(mt / mo) if mo else np.nan})
    pd.DataFrame(rows_n).to_csv(RESULTS / "exp8b_per_neuron.csv", index=False)
    pd.DataFrame({"pred_T": pred_T, "real_T": real_T}).to_csv(RESULTS / "exp8b_per_position.csv", index=False)
    for f in ("exp8b_weights", "exp8b_per_neuron"):
        print(pd.read_csv(RESULTS / f"{f}.csv").round(4).to_string(index=False), flush=True)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
