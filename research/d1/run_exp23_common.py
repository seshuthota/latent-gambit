"""Shared helpers for Experiments 23-26: fixed pair split and small utilities."""
import numpy as np
import pandas as pd
import torch

from common import RESULTS
from run_exp2 import subset
import run_exp19_common as c19


def make_pair_split(force=False):
    path = RESULTS / "exp23_pair_split.csv"
    pairs = pd.read_csv(RESULTS / "exp15c_pairs.csv")
    n = len(pairs)
    if path.exists() and not force:
        sp = pd.read_csv(path)
        return sp
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    half = n // 2
    split = np.array(["selection"] * n, dtype=object)
    split[perm[half:]] = "eval"
    sp = pairs[["a_id", "c_id", "t1"]].copy()
    sp["split"] = split
    sp.to_csv(path, index=False)
    return sp


def load_split(ai, ci, sub):
    """Return (sel_idx, eval_idx, sub_sel, sub_eval) aligned with ai/ci order."""
    sp = make_pair_split()
    assert len(sp) == len(ai)
    sel = torch.as_tensor(np.nonzero(sp.split.values == "selection")[0])
    ev = torch.as_tensor(np.nonzero(sp.split.values == "eval")[0])
    sub_sel = {g: subset(sub[g], sel) for g in sub}
    sub_ev = {g: subset(sub[g], ev) for g in sub}
    return sel, ev, sub_sel, sub_ev


def partner_idx(gname, ai, ci):
    return ci if gname == "A" else ai


def add_interaction(rows, base_name, left_name, right_name, keys=("dgap", "d_brake", "closed")):
    for direction in sorted(set(r["direction"] for r in rows)):
        d = {r["condition"]: r for r in rows if r["direction"] == direction}
        if {base_name, left_name, right_name} <= set(d):
            for k in keys:
                d[base_name][f"interaction_{k}"] = d[base_name][k] - d[left_name][k] - d[right_name][k]
    return rows
