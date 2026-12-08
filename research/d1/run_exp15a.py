"""Experiment 15a: first-order decomposition of the FFN14 brake pre-activations at t1.

For each brake neuron n, z_n = W1[n] . ln1(s) + b1[n], with s = alpha*x13 + sum_h head_h + b_out at
t1.  We check that the 24 head contributions + bias reproduce attention_output[14], then linearize
ln1 at the pooled A/C clean s (exact JVP, double precision) and split the A-C difference in the
effect-weighted brake readout M over components (residual, 24 heads, bias).

Also: where the top encoder14 heads attend from t1 (exp11 categories) and whether smolgen dominates
their t1 attention logits.

Outputs results/exp15a_decomp.csv, exp15a_heads_attention.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner, load_model
import run_exp11 as e11
import run_exp14_common as c14

HEADS = 24
HD = 32


def init(model, i):
    return getattr(inner(model).initializers, f"onnx_initializer_{i}")


def ln_jvp(h, delta, gamma, eps):
    mu = h.mean(-1, keepdim=True)
    hc = h - mu
    sig = torch.sqrt((hc * hc).mean(-1, keepdim=True) + eps)
    dm = delta.mean(-1, keepdim=True)
    dot = (hc * delta).sum(-1, keepdim=True)
    return gamma * ((delta - dm) / sig - hc * dot / (h.shape[-1] * sig ** 3))


def ln_ref_jvp(s_ref, delta, gamma, eps):
    """Apply the LN Jacobian at s_ref to a batch of rows (delta: (K,768))."""
    return ln_jvp(s_ref.unsqueeze(0).expand(len(delta), -1), delta, gamma, eps)


@torch.no_grad()
def capture(model, g, brake, bs=64):
    m = inner(model)
    dev = model._model.device
    W_out = init(model, 424).float()
    out = {k: [] for k in ("resid", "attn", "heads", "x13", "z", "a", "probs", "smol", "qk")}
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        r = torch.arange(B, device=dev)
        t1 = g["t1"][sl].to(dev)
        rec, hs = {}, []
        for name, key in [("encoder14/alpha*input", "resid"), ("attention_output.14", "attn"),
                          ("encoder13/ln2", "x13"), ("encoder14/mha/QKV/matmul", "zhead"),
                          ("encoder14/mha/QK/softmax", "probs"), ("encoder14/smolgen_weights", "smol"),
                          ("encoder14/mha/QK/scale", "qk")]:
            mod = c14.resolve(m, name)

            def keep(mm, i, o, key=key, B=B, r=r, t1=t1):
                if key in ("resid", "attn", "x13"):
                    rec[key] = o.reshape(B, 64, -1)[r, t1]
                elif key == "zhead":
                    rec[key] = o[r, :, t1]                    # (B,24,32)
                elif key == "probs":
                    rec[key] = o[r, :, t1]                    # (B,24,64)
                elif key in ("smol", "qk"):
                    rec[key] = o.reshape(B, HEADS, 64, 64)[r, :, t1]
            hs.append(mod.register_forward_hook(keep))

        def pre(mm, args, rec=rec):
            rec["z"] = args[0].reshape(B, 64, -1)[r, t1]

        hs.append(getattr(m, "encoder14/ffn/dense1/sqrrelu/sqr").register_forward_pre_hook(pre))

        def sqr(mm, i, o):
            rec["a"] = o.reshape(B, 64, -1)[r, t1][:, brake]

        hs.append(getattr(m, c14.SQR).register_forward_hook(sqr))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            for h in hs:
                h.remove()
        out["resid"].append(rec["resid"].float().cpu())
        out["attn"].append(rec["attn"].float().cpu())
        out["x13"].append(rec["x13"].float().cpu())
        out["z"].append(rec["z"].float().cpu())
        out["a"].append(rec["a"].float().cpu())
        out["probs"].append(rec["probs"].float().cpu())
        out["smol"].append(rec["smol"].float().cpu())
        out["qk"].append(rec["qk"].float().cpu())
        # head contributions from the clean forward (same batch)
        z = rec["zhead"]
        contrib = torch.stack([z[:, h] @ W_out[h * HD:(h + 1) * HD, :].to(dev) for h in range(HEADS)], 1)
        out["heads"].append(contrib.float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    brake, split = ex2["rank_A"][:30].tolist(), ex2["split"]
    fp, sp = c14.puzzle_sources()
    srcs = {"A": fp, "C": sp}
    G = {g: e11.add_squares(c14.prepare_half(g, split, srcs[g], 1), srcs[g]) for g in ("A", "C")}
    SelA = c14.prepare_half("A", split, fp, 0)
    print(f"A eval n={len(G['A']['x'])}  C eval n={len(G['C']['x'])}", flush=True)

    m = inner(model)
    W_out, b_out = init(model, 424).float().cpu(), init(model, 425).float().cpu()
    W1, b1 = init(model, 427).float().cpu(), init(model, 428).float().cpu()
    ln = getattr(m, "encoder14/ln1")
    gamma, eps = ln.weight.detach().float().cpu(), float(ln.eps)
    alpha = float(init(model, 426))

    cap = {g: capture(model, G[g], brake, args.bs) for g in G}
    for gname, d in cap.items():
        err = (d["heads"].sum(1) + b_out - d["attn"]).abs().max().item()
        print(f"[{gname}] 24 heads + bias vs attention_output[14]: max abs err {err:.2e}", flush=True)
        assert err < 1e-4, f"head decomposition failed in {gname}: {err}"

    # effect weights w_n = mean -d gap / d a_n at t1 on the A *selection* half
    act, gr = c14.brake_grad_t1(model, SelA, brake, args.bs)
    w = (-gr).mean(0).double()
    print(f"w: mean {w.mean():.2e} range {w.min():.2e} .. {w.max():.2e}", flush=True)

    def group_components(d):
        return {"residual": d["resid"].double().mean(0),
                "heads": d["heads"].double().mean(0),          # (24,32)
                "bias": b_out.double()}

    comp = {g: group_components(cap[g]) for g in cap}
    nA, nC = len(G["A"]["x"]), len(G["C"]["x"])
    wA, wC = nA / (nA + nC), nC / (nA + nC)
    s_ref = (wA * (comp["A"]["residual"] + comp["A"]["heads"].sum(0) + comp["A"]["bias"])
             + wC * (comp["C"]["residual"] + comp["C"]["heads"].sum(0) + comp["C"]["bias"]))
    # sanity: s_ref equals the pooled mean of the recorded attention skip
    skip_pool = (wA * (cap["A"]["resid"].double() + cap["A"]["attn"].double()).mean(0)
                 + wC * (cap["C"]["resid"].double() + cap["C"]["attn"].double()).mean(0))
    print(f"pooled s_ref vs recorded skip+residual: max abs err "
          f"{(s_ref - skip_pool).abs().max().item():.2e}", flush=True)

    comp_ref = {"residual": wA * comp["A"]["residual"] + wC * comp["C"]["residual"],
                "heads": wA * comp["A"]["heads"] + wC * comp["C"]["heads"],
                "bias": b_out.double()}
    # J at pooled reference
    K = 1 + HEADS + 1
    deltas = torch.stack([comp_ref["residual"]] + [comp_ref["heads"][h] for h in range(HEADS)]
                         + [comp_ref["bias"]])
    # use group deviations from the pooled reference
    dev = {}
    for g in ("A", "C"):
        dev[g] = torch.stack([comp[g]["residual"] - comp_ref["residual"]]
                             + [comp[g]["heads"][h] - comp_ref["heads"][h] for h in range(HEADS)]
                             + [comp[g]["bias"] - comp_ref["bias"]])
    names = ["residual"] + [f"L14H{h}" for h in range(HEADS)] + ["bias"]
    yd = {g: ln_ref_jvp(s_ref, dev[g], gamma, eps) for g in dev}       # (K,768)
    bidx = torch.as_tensor(brake, dtype=torch.long)
    dz = {g: (yd[g] @ W1.double()[:, bidx]) for g in dev}              # (K,30)
    zbar = {g: cap[g]["z"].double().mean(0)[bidx] for g in cap}        # (30,)
    aref = {g: 2 * torch.relu(zbar[g]) for g in zbar}
    contrib = {g: (w[None, :] * aref[g][None, :] * dz[g]).sum(1) for g in dz}  # (K,)
    diff = contrib["A"] - contrib["C"]

    M_real = {g: (cap[g]["a"].double() * w).sum(1).mean().item() for g in cap}
    print(f"real M: A {M_real['A']:+.4f}  C {M_real['C']:+.4f}  diff {M_real['A'] - M_real['C']:+.4f}",
          flush=True)
    print(f"linear decomposition: A {contrib['A'].sum():+.4f}  C {contrib['C'].sum():+.4f}  "
          f"A-C {diff.sum():+.4f}  residual {M_real['A'] - M_real['C'] - diff.sum().item():+.4f}",
          flush=True)

    rows = []
    for k, nm in enumerate(names):
        rows.append({"component": nm, "kind": "residual" if nm == "residual" else
                     ("bias" if nm == "bias" else "head"),
                     "contrib_A": contrib["A"][k].item(), "contrib_C": contrib["C"][k].item(),
                     "diff_A_minus_C": diff[k].item()})
    df = pd.DataFrame(rows)
    df["abs_diff"] = df.diff_A_minus_C.abs()
    df = df.sort_values("abs_diff", ascending=False)
    df.to_csv(RESULTS / "exp15a_decomp.csv", index=False)
    print("\ntop-12 components by |A-C|:\n" + df.head(12).round(4).to_string(index=False), flush=True)

    # ---- attention picture for the top-5 encoder14 heads by |A-C|
    top_heads = [int(nm[4:]) for nm in df[df.kind == "head"].component.head(5) if nm.startswith("L14H")]
    arows = []
    for gname, d in cap.items():
        N = len(d["probs"])
        r = torch.arange(N)
        for H in top_heads:
            P = d["probs"][r, H]                                      # (N,64)
            row = {"group": gname, "head": f"L14H{H}"}
            for k in ["t1", "tfrom", "t3", "ownk", "oppk"]:
                row[f"to_{k}"] = P[r, G[gname][k]].mean().item()
            top = P.argmax(1)
            cats = [next((k for k in ["t1", "tfrom", "t3", "oppk", "ownk"] if top[i] == G[gname][k][i]),
                         "other") for i in range(N)]
            vc = pd.Series(cats).value_counts(normalize=True)
            row["argmax_is"] = str(vc.round(3).to_dict())
            # smolgen share of the t1 row's logit magnitude
            sm, qk = d["smol"][r, H], d["qk"][r, H]
            row["smol_abs_mean"] = sm.abs().mean().item()
            row["qk_abs_mean"] = qk.abs().mean().item()
            row["smol_share"] = (sm.abs().sum(1) / (sm.abs().sum(1) + qk.abs().sum(1))).mean().item()
            row["smol_dominates"] = (sm.abs().sum(1) > qk.abs().sum(1)).float().mean().item()
            arows.append(row)
            print(f"[{gname}] L14H{H} t1-> " + " ".join(f"{k} {row['to_' + k]:.3f}"
                                                       for k in ["t1", "tfrom", "t3", "oppk", "ownk"])
                  + f" | smolgen share {row['smol_share']:.2f}", flush=True)
    pd.DataFrame(arows).to_csv(RESULTS / "exp15a_heads_attention.csv", index=False)

    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
