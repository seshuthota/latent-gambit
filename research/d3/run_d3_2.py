"""D3.2: unit matching across the five networks.

For every network pair (a, b): the 1024 x 1024 Pearson correlation of last-FFN units over the shared
D3.1 tokens (~260k (position, square) tokens; same tokens in every net).
Baselines:
  rot     : b's FFN space randomly rotated (Haar orthogonal, seed 0): does alignment depend on the basis?
  shuffle : b's tokens permuted across positions (noise floor)
Per unit: best-match r in each other network; universality = min over the 4 others.
One-to-one matching: Hungarian assignment per pair, mean matched r.
Outputs results/d3_corr.pt (dict pair -> corr), d3_unit_scores.csv, d3_pairs.csv, d3_counts.csv,
figure figs/d3_universality_hist.png
"""
import itertools, time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from run_d3_1 import RES, NETS, SHORT, D3

DEV = "cuda"


def stats(A, chunk=32768):
    n, H = A.shape
    s = torch.zeros(H, dtype=torch.float64, device=DEV); ss = torch.zeros(H, H, dtype=torch.float64, device=DEV)
    for i in range(0, n, chunk):
        a = A[i:i + chunk].to(DEV).double(); s += a.sum(0); ss += a.T @ a
    mu = s / n
    cov = ss / n - torch.outer(mu, mu)
    return mu, cov


def cross_cov(A, B, mua, mub, chunk=32768, perm=None):
    n = A.shape[0]; acc = torch.zeros(A.shape[1], B.shape[1], dtype=torch.float64, device=DEV)
    for i in range(0, n, chunk):
        a = A[i:i + chunk].to(DEV).double()
        b = (B[perm[i:i + chunk]] if perm is not None else B[i:i + chunk]).to(DEV).double()
        acc += a.T @ b
    return acc / n - torch.outer(mua, mub)


def corr_from(cov_ab, va, vb):
    d = torch.outer(va.clamp(min=1e-12).sqrt(), vb.clamp(min=1e-12).sqrt())
    c = cov_ab / d
    c[va < 1e-10] = 0; c[:, vb < 1e-10] = 0
    return c


def main():
    t0 = time.time()
    acts = {n: torch.load(RES / f"acts_{n}.pt") for n in NETS}
    N = acts[NETS[0]].shape[0]
    print(f"tokens {N}", flush=True)
    st = {n: stats(acts[n]) for n in NETS}
    g = torch.Generator().manual_seed(0)
    Q, Rr = torch.linalg.qr(torch.randn(1024, 1024, generator=g, dtype=torch.float64))
    Rot = (Q * torch.sign(torch.diagonal(Rr))).to(DEV)
    perm = torch.randperm(N, generator=g)
    corr, rows = {}, []
    for a, b in itertools.permutations(NETS, 2):
        if (b, a) in corr:
            corr[(a, b)] = corr[(b, a)].T; continue
        mua, ca = st[a]; mub, cb = st[b]
        va, vb = torch.diagonal(ca), torch.diagonal(cb)
        cab = cross_cov(acts[a], acts[b], mua, mub)
        corr[(a, b)] = corr_from(cab, va, vb).float().cpu()
        # rotation baseline: units of b replaced by rotated directions of b's space
        vrot = torch.einsum("ij,ik,kj->j", Rot, cb, Rot)
        corr[("rot", a, b)] = corr_from(cab @ Rot, va, vrot).float().cpu()
        cabs = cross_cov(acts[a], acts[b], mua, mub, perm=perm)
        corr[("shuf", a, b)] = corr_from(cabs, va, vb).float().cpu()
        print(f"  {a} x {b} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for a, b in itertools.permutations(NETS, 2):
        if ("rot", a, b) not in corr:
            corr[("rot", a, b)] = None  # baselines computed for one direction of each pair
    torch.save({k: v for k, v in corr.items() if v is not None}, RES / "d3_corr.pt")

    # per-unit best match and universality
    units = []
    for a in NETS:
        alive = (torch.diagonal(st[a][1]) > 1e-10).cpu()
        best = {}
        for kind in ("real", "rot", "shuf"):
            per = []
            for b in NETS:
                if b == a: continue
                if kind == "real":
                    c = corr[(a, b)]
                else:
                    c = corr.get((kind, a, b))
                    if c is None:  # only one direction stored; use the reverse pair's baseline for a's units
                        c = corr[(kind, b, a)].T
                per.append(c.max(1).values)
            best[kind] = torch.stack(per, 1)    # (1024, 4)
        for u in range(1024):
            r = {"net": SHORT[a], "unit": u, "alive": bool(alive[u])}
            for j, b in enumerate([x for x in NETS if x != a]):
                r[f"best_{SHORT[b]}"] = best["real"][u, j].item()
            for kind in ("real", "rot", "shuf"):
                r[f"univ_{kind}"] = best[kind][u].min().item()
                r[f"meanbest_{kind}"] = best[kind][u].mean().item()
            units.append(r)
    U = pd.DataFrame(units)
    U.to_csv(RES / "d3_unit_scores.csv", index=False)

    counts = []
    for a in NETS:
        u = U[(U.net == SHORT[a]) & U.alive]
        for kind in ("real", "rot", "shuf"):
            counts.append({"net": SHORT[a], "kind": kind, "n_alive": len(u),
                           **{f"n_univ>{t}": int((u[f"univ_{kind}"] > t).sum()) for t in (0.3, 0.5, 0.7, 0.9)},
                           "median_univ": u[f"univ_{kind}"].median(), "median_meanbest": u[f"meanbest_{kind}"].median()})
    pd.DataFrame(counts).to_csv(RES / "d3_counts.csv", index=False)
    print(pd.DataFrame(counts).round(3).to_string(index=False), flush=True)

    pairs = []
    for a, b in itertools.combinations(NETS, 2):
        for kind in ("real", "rot", "shuf"):
            c = corr[(a, b)] if kind == "real" else corr[(kind, a, b)] if (kind, a, b) in corr else corr[(kind, b, a)].T
            ri, ci = linear_sum_assignment(-c.numpy())
            m = c.numpy()[ri, ci]
            pairs.append({"a": SHORT[a], "b": SHORT[b], "kind": kind, "hung_mean": m.mean(), "hung_median": np.median(m),
                          "hung_n>0.5": int((m > 0.5).sum()), "hung_n>0.7": int((m > 0.7).sum()),
                          "best_mean_a": c.max(1).values.mean().item()})
    P = pd.DataFrame(pairs); P.to_csv(RES / "d3_pairs.csv", index=False)
    print(P.round(3).to_string(index=False), flush=True)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (D3 / "figs").mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 5, figsize=(20, 3.6), sharey=True)
    for ax, a in zip(axs, NETS):
        u = U[(U.net == SHORT[a]) & U.alive]
        for kind, col in (("real", "C0"), ("rot", "C1"), ("shuf", "0.6")):
            ax.hist(u[f"univ_{kind}"], bins=40, range=(-0.1, 1), histtype="step", color=col, label=kind, lw=1.5)
        ax.set_title(SHORT[a]); ax.set_xlabel("universality (min best-match r over 4 nets)")
    axs[0].set_ylabel("units"); axs[0].legend()
    fig.tight_layout(); fig.savefig(D3 / "figs" / "d3_universality_hist.png", dpi=120)
    print(f"done {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
