"""Experiment 1: which block / sublayer carries the override?

For each condition (a set of sublayers replaced by their CCRL per-square mean, or by zero),
run every group and record, per position:
  gap  = logit(T) - logit(Q)      T = correct move, Q = model's clean pick (runner-up for solved)
  top1 = argmax over legal moves
  lp   = log-softmax over legal moves (D only, for KL vs clean)

Summary per group:
  A, B (forgotten): mean/median change in gap, flip rate (T becomes #1)
  C (solved):       break rate (T no longer #1), mean change in gap
  D (CCRL):         top-1 agreement with clean, mean KL(clean || ablated)
"""
import json
import time

import numpy as np
import pandas as pd
import torch

from common import CACHE, RESULTS, collect_means, interventions, legal_mask, load_group, load_model, policy_logits

LAYERS = [11, 12, 13, 14]


def conditions():
    c = {"clean": []}
    for how in ("mean", "zero"):
        for j in LAYERS:
            for kind in ("attn", "ffn"):
                c[f"{kind}{j}:{how}"] = [(kind, j, how)]
    c["ffn13+ffn14:mean"] = [("ffn", 13, "mean"), ("ffn", 14, "mean")]
    c["attn13+attn14:mean"] = [("attn", 13, "mean"), ("attn", 14, "mean")]
    c["attn14+ffn14:mean"] = [("attn", 14, "mean"), ("ffn", 14, "mean")]
    c["ffn12+ffn13+ffn14:mean"] = [("ffn", j, "mean") for j in (12, 13, 14)]
    return c


def run_group(model, g, spec, means):
    with interventions(model, spec, means):
        logits = policy_logits(model, g["x"])
    mask = legal_mask(g["legal"])
    masked = logits.masked_fill(~mask, float("-inf"))
    out = {"top1": masked.argmax(1)}
    if "T" in g:
        r = torch.arange(len(logits))
        out["gap"] = logits[r, g["T"]] - logits[r, g["Q"]]
    else:
        out["lp"] = torch.log_softmax(masked, 1)
    return out


def summarize(name, g, res, clean):
    if name == "D":
        p = clean["lp"].exp()
        kl = torch.where(p > 0, p * (clean["lp"] - res["lp"]), torch.zeros_like(p)).sum(1)
        return {"D_top1_agree": (res["top1"] == clean["top1"]).float().mean().item(),
                "D_KL_mean": kl.mean().item(), "D_KL_median": kl.median().item()}
    d = res["gap"] - clean["gap"]
    hit = (res["top1"] == g["T"]).float()
    s = {f"{name}_dgap_mean": d.mean().item(), f"{name}_dgap_median": d.median().item()}
    if name == "C":
        s["C_break"] = 1 - hit.mean().item()
    else:
        s[f"{name}_flip"] = hit.mean().item()
    return s


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    model = load_model()
    t0 = time.time()
    means = collect_means(model, load_group("D_means")["x"])
    torch.save(means, CACHE / "sublayer_means_ccrl.pt")
    print(f"means from {len(load_group('D_means')['x'])} CCRL positions ({time.time() - t0:.0f}s)")

    groups = {n: load_group(n) for n in ("A", "B", "C", "D")}
    raw, rows = {}, []
    clean = {}
    for cname, spec in conditions().items():
        t0 = time.time()
        row = {"condition": cname}
        for n, g in groups.items():
            res = run_group(model, g, spec, means)
            if cname == "clean":
                clean[n] = res
            row.update(summarize(n, g, res, clean[n]))
            raw[(cname, n)] = {k: v for k, v in res.items() if k != "lp"}
        rows.append(row)
        print(f"{cname:24s} A flip {row['A_flip']:.3f}  B flip {row['B_flip']:.3f}  C break {row['C_break']:.3f}  "
              f"D agree {row['D_top1_agree']:.3f}  D KL {row['D_KL_mean']:.3f}   ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp1_summary.csv", index=False)
    torch.save(raw, RESULTS / "exp1_raw.pt")
    (RESULTS / "exp1_meta.json").write_text(json.dumps(
        {k: len(v["x"]) for k, v in groups.items()} | {"means_n": len(load_group("D_means")["x"])}, indent=1))
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
