"""D4.0 gate: does an lc0-0.33-converted checkpoint reproduce the reference ONNX under the D1 pipeline?

Converts leela-logit-lens/lc0-original.pb (the D1 network, in lc0 format) with d4_common.convert and
compares it with leela-logit-lens/lc0-original.onnx on 2,000 hard-pool puzzles: full-policy and
penultimate-lens (lens_from=L-1) top-1 agreement, A1/C1 group agreement, and last-FFN activations.
Also checks the D4 LN-bias lens fix by running the converted net with and without it.

Usage: python run_d4_0_validate.py [--n 2000]
"""
import argparse, json, time

import pandas as pd
import torch

import d4_common as C
from d4_common import E
from leela_interp import LeelaBoard


def run(path, boards, T, lnfix=True):
    m, arch, L, mod, hid = C.load(path)
    if not lnfix:
        m._model._d4_ln_betas = {}
    x, legal = E.rows(m, [b.copy() for b in boards])
    full, pen = [], []
    for s in range(0, len(x), 500):
        full.append(E.masked(E.logits(m, x[s:s+500], bs=128), legal[s:s+500]))
        pen.append(E.masked(E.logits(m, x[s:s+500], bs=128, lens_from=L - 1, arch=arch, L=L), legal[s:s+500]))
    full, pen = torch.cat(full), torch.cat(pen)
    act = E.hidden_acts(m, mod, x[:256], bs=64)
    del m; torch.cuda.empty_cache()
    tf, tp = full.argmax(1), pen.argmax(1)
    return dict(arch=arch, full=full, pen=pen, tf=tf, tp=tp, act=act,
                A=(tp == T) & (tf != T), Cg=(tf == T))


def main(a):
    t0 = time.time()
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pz = pool.sample(n=a.n, random_state=0).assign(PGN=lambda d: pgn.loc[d.PuzzleId].values)
    boards, T = [], []
    for p in pz.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split()
        b.push_uci(mv[0]); boards.append(b); T.append(b.batch_uci2idx([mv[1]])[0])
    T = torch.tensor(T)

    conv = C.convert(E.LLL / "lc0-original.pb", C.NETS / "lc0-original_conv.onnx")
    ref = run(E.LLL / "lc0-original.onnx", boards, T)
    new = run(conv, boards, T)
    nofix = run(conv, boards, T, lnfix=False)

    def cmp(o):
        fin = torch.isfinite(ref["full"]) & torch.isfinite(o["full"])
        return {
            "arch": o["arch"],
            "top1_full_agree": (o["tf"] == ref["tf"]).float().mean().item(),
            "top1_pen_agree": (o["tp"] == ref["tp"]).float().mean().item(),
            "max_abs_full_logit_diff": (o["full"][fin] - ref["full"][fin]).abs().max().item(),
            "solve1_full": o["Cg"].float().mean().item(),
            "solve1_pen": (o["tp"] == T).float().mean().item(),
            "nA": int(o["A"].sum()), "nC": int(o["Cg"].sum()),
            "A_jaccard_vs_ref": ((o["A"] & ref["A"]).sum() / (o["A"] | ref["A"]).sum()).item(),
            "C_jaccard_vs_ref": ((o["Cg"] & ref["Cg"]).sum() / (o["Cg"] | ref["Cg"]).sum()).item(),
            "lastffn_act_corr": torch.corrcoef(torch.stack([o["act"].flatten(), ref["act"].flatten()]))[0, 1].item(),
        }

    out = {"n": a.n, "ref": {"arch": ref["arch"], "solve1_full": ref["Cg"].float().mean().item(),
                             "solve1_pen": (ref["tp"] == T).float().mean().item(),
                             "nA": int(ref["A"].sum()), "nC": int(ref["Cg"].sum())},
           "converted_with_lnfix": cmp(new), "converted_without_lnfix": cmp(nofix),
           "seconds": round(time.time() - t0)}
    print(json.dumps(out, indent=1))
    (C.D4 / "results").mkdir(exist_ok=True)
    (C.D4 / "results" / "d4_0_validate.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2000)
    main(ap.parse_args())
