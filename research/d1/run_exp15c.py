"""Experiment 15c: matched-pair patching (in-distribution version of 15b).

Pair A and C eval puzzles with the same t1 square, same moving piece type and the same capture/check
flags for T, and the closest rating (greedy, without replacement; relax piece type only if needed).
Then patch the *actual* C activation into A at t1 (and the reverse) for x13 (t1 and all-but-t1),
attn14, the whole FFN14 input, encoder13 attention and FFN13 output.

Outputs results/exp15c_pairs.csv, exp15c_patch.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import RESULTS, inner, load_model
from run_exp2 import subset
import run_exp12 as e12
import run_exp14_common as c14
import run_exp15b as e15b

SITES = {"x13": "encoder13/ln2", "attn14": "attention_output.14", "skip14": "encoder14/mha/out/skip",
         "attn13": "attention_output.13", "ffn13": "mlp_output.13"}
CONDS = [("x13", "t1"), ("x13", "all_but_t1"), ("attn14", "t1"), ("skip14", "t1"),
         ("attn13", "t1"), ("ffn13", "t1")]


@torch.no_grad()
def capture_act(model, g, module, all_squares=False, bs=64):
    dev = model._model.device
    out = []
    for s in range(0, len(g["x"]), bs):
        sl = slice(s, s + bs)
        B = len(g["x"][sl])
        rec = {}
        h = module.register_forward_hook(lambda m, i, o: rec.__setitem__("o", o.reshape(B, 64, -1)))
        try:
            model._model(g["x"][sl].to(dev, torch.float32))
        finally:
            h.remove()
        out.append((rec["o"] if all_squares else rec["o"][torch.arange(B, device=dev),
                                                         g["t1"][sl].to(dev)]).float().cpu())
    return torch.cat(out)


def pair(gA, gC, fA, fC):
    """Greedy matching. Returns list of (ia, ic, kind, rating diff)."""
    t1A, t1C = gA["t1"].tolist(), gC["t1"].tolist()
    rA, rC = gA["rating"].tolist(), gC["rating"].tolist()
    exact, relaxed = {}, {}
    for i, (t, mv) in enumerate(zip(t1C, fC)):
        key = (t, mv["T_piece"], mv["T_capture"], mv["T_check"])
        exact.setdefault(key, []).append(i)
        relaxed.setdefault((t, mv["T_capture"], mv["T_check"]), []).append(i)
    avail = set(range(len(gC["x"])))
    order = sorted(range(len(gA["x"])),
                   key=lambda i: (len(exact.get((t1A[i], fA[i]["T_piece"], fA[i]["T_capture"],
                                                 fA[i]["T_check"]), [])), abs(rA[i] - np.mean(rC))))
    pairs = []
    for i in order:
        mv = fA[i]
        cands = [j for j in exact.get((t1A[i], mv["T_piece"], mv["T_capture"], mv["T_check"]), [])
                 if j in avail]
        kind = "exact"
        if not cands:
            cands = [j for j in relaxed.get((t1A[i], mv["T_capture"], mv["T_check"]), []) if j in avail]
            kind = "relaxed_piece"
        if not cands:
            continue
        j = min(cands, key=lambda j: abs(rA[i] - rC[j]))
        avail.remove(j)
        pairs.append((i, j, kind, abs(rA[i] - rC[j])))
    return pairs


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
    E = {"A": c14.prepare_half("A", split, fp, 1), "C": c14.prepare_half("C", split, sp, 1)}
    boards, T = {}, {}
    feats = {}
    for g, src in (("A", fp), ("C", sp)):
        boards[g], T[g] = e12.puzzle_boards(E[g], src)
        feats[g] = [e12.move_features(b, t) for b, t in zip(boards[g], T[g])]
    pairs = pair(E["A"], E["C"], feats["A"], feats["C"])
    print(f"pairs: {len(pairs)} / {len(E['A']['x'])} A  "
          f"exact {sum(p[2] == 'exact' for p in pairs)} relaxed {sum(p[2] != 'exact' for p in pairs)}",
          flush=True)
    pdf = pd.DataFrame([{"a_id": E["A"]["ids"][i], "c_id": E["C"]["ids"][j], "t1": int(E["A"]["t1"][i]),
                         "piece": feats["A"][i]["T_piece"], "capture": feats["A"][i]["T_capture"],
                         "check": feats["A"][i]["T_check"], "rating_A": E["A"]["rating"][i].item(),
                         "rating_C": E["C"]["rating"][j].item(), "match": k, "rating_diff": d}
                        for i, j, k, d in pairs])
    pdf.to_csv(RESULTS / "exp15c_pairs.csv", index=False)

    ai = torch.as_tensor([p[0] for p in pairs])
    ci = torch.as_tensor([p[1] for p in pairs])
    sub = {"A": subset(E["A"], ai), "C": subset(E["C"], ci)}

    clean = {g: c14._brake_gap(model, sub[g], brake, args.bs, None) for g in sub}
    clean_off = {g: c14._brake_gap(model, sub[g], brake, args.bs, "off_all") for g in sub}
    eff0 = {g: (clean_off[g] - clean[g]).mean().item() for g in sub}
    eff_full = {g: (c14._brake_gap(model, E[g], brake, args.bs, "off_all")
                    - c14._brake_gap(model, E[g], brake, args.bs, None)).mean().item() for g in E}
    diff0 = eff_full["A"] - eff_full["C"]
    print(f"paired clean brake effect A {eff0['A']:+.4f} C {eff0['C']:+.4f}; full-set diff {diff0:+.4f}",
          flush=True)

    rows = []
    for key, where in CONDS:
        mod = c14.resolve(inner(model), SITES[key])
        allsq = where == "all_but_t1"
        act = {g: capture_act(model, E[g], mod, all_squares=allsq, bs=args.bs) for g in E}
        for direction, (patch_g, from_g) in {"A_to_C": ("A", "C"), "C_to_A": ("C", "A")}.items():
            g = sub[patch_g]
            src_idx = ci if from_g == "C" else ai
            repl = act[from_g][src_idx]
            gz, gzo = e15b.run_site(model, g, mod, repl, brake, args.bs,
                                    tokens=None if allsq else g["t1"],
                                    except_t1=allsq, per_position=True)
            dg = (gz - clean[patch_g]).numpy()
            db = ((gzo - gz) - (clean_off[patch_g] - clean[patch_g])).numpy()
            fl = ((gz > 0) != (clean[patch_g] > 0)).float().mean().item()
            deff = db.mean()
            closed = (-deff if patch_g == "A" else deff) / diff0
            lo, hi = c14.boot_ci(dg)
            blo, bhi = c14.boot_ci(db)
            rows.append({"direction": direction, "condition": key, "where": where, "n_pairs": len(gz),
                         "dgap": dg.mean(), "ci_lo": lo, "ci_hi": hi, "d_brake": deff,
                         "ci_lo_db": blo, "ci_hi_db": bhi, "closed": closed, "flips": fl,
                         "match_exact_frac": np.mean([p[2] == "exact" for p in pairs])})
            r = rows[-1]
            print(f"[{direction}] {key:8s} {where:10s} n={len(gz)}  dgap {r['dgap']:+.3f} "
                  f"[{lo:+.3f},{hi:+.3f}]  d_brake {deff:+.3f}  closed {closed:+.2f}  flips {fl:.3f}",
                  flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / "exp15c_patch.csv", index=False)
    print(f"done in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
