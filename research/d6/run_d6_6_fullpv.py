"""D6.6: first-move vs full-solution forgotten-puzzle definitions (lc0-original and t82-swa-7464000).

Uses the 10k set (Sandmann et al.'s evaluation set, full solution lines) and every our-turn position on each line.
- FP-forgotten (Sandmann-style, full solution): the penultimate lens readout plays every solution move correctly
  (top-1, or a mate), but the output does not.
- FM-forgotten (our first-move A1): the lens has the first move top-1, the output does not.

Reported:
- the sizes and overlap of the two sets;
- the brake-off recovery on each set, with the network's own Exp 30 top-30 brake zeroed on all squares:
  FP recovery = the output now plays the whole line; FM recovery = the output now plays the first move;
- the same for 3 random 30-unit sets.

Lens: D4's LayerNorm-hooked loader with E.logits(lens_from=L-1). Forward batches of 64.
Output: results/d6_6_fullpv.csv."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D6 = Path(__file__).resolve().parent
sys.path.insert(0, str(D6))
import run_d6_2 as R2  # noqa: E402
from run_d6_2 import C4, E  # noqa: E402
from run_exp4 import to_uci  # noqa: E402

NETS = {"lc0-original": (E.LLL / "lc0-original.onnx", D6.parent / "d1/results/exp30_rank_lc0-original.pt"),
        "t82-swa-7464000": (E.LLL / "768x15x24h-t82-swa-7464000.pb.gz", D6.parent / "d4/results/exp30/exp30_rank_t82-swa-7464000.pt")}


def correct(boards, lg, sols):
    top = lg.argmax(1); ok = []
    for b, t, s in zip(boards, top, sols):
        u = to_uci(b, t)
        if u == s: ok.append(True); continue
        c = b.copy(history=8); c.push_uci(u); ok.append(c.pc_board.is_checkmate())
    return np.array(ok)


def main():
    t00 = time.time()
    ten = pd.read_csv(E.LLL / "data/puzzles.csv")
    pos = R2.positions([("ten", p.PuzzleId, p.PGN, p.Moves) for p in ten.itertuples()])
    ids = np.array([p[1] for p in pos]); step = np.array([p[2] for p in pos])
    boards = [p[3] for p in pos]; sols = [p[4] for p in pos]
    rows = []
    for net, (path, rkf) in NETS.items():
        t0 = time.time()
        onnx = C4.convert(path) if str(path).endswith(".pb.gz") else path
        model, arch, L, mod14, hid = C4.load(onnx)
        x, legal = E.rows(model, boards)
        out = E.masked(E.logits(model, x, bs=64), legal)
        lens = E.masked(E.logits(model, x, bs=64, lens_from=L - 1, arch=arch, L=L), legal)
        rk = torch.load(rkf, weights_only=False); rng = np.random.default_rng(0)
        sets = {"brake top-30": rk["rank"][:30]} | {f"random30_{i}": torch.tensor(rng.choice(1024, 30, replace=False)) for i in range(3)}
        ok_out, ok_lens = correct(boards, out, sols), correct(boards, lens, sols)
        df = pd.DataFrame({"id": ids, "step": step, "out": ok_out, "lens": ok_lens})
        full = df.groupby("id")[["out", "lens"]].all(); first = df[df.step == 0].set_index("id")[["out", "lens"]]
        FP = full.index[full.lens & ~full.out]; FM = first.index[first.lens & ~first.out]
        base = {"net": net, "n_puzzles": len(full), "solve_full_out": full.out.mean(), "solve_full_lens": full.lens.mean(),
                "n_FP": len(FP), "n_FM": len(FM), "n_both": len(set(FP) & set(FM)),
                "FP_share_also_FM": len(set(FP) & set(FM)) / max(len(FP), 1)}
        for name, u in sets.items():
            with E.Off(mod14, u.tolist()):
                off = E.masked(E.logits(model, x, bs=64), legal)
            ok_off = correct(boards, off, sols)
            d2 = df.assign(off=ok_off)
            full_off = d2.groupby("id").off.all(); first_off = d2[d2.step == 0].set_index("id").off
            r = base | {"set": name,
                        "FP_recovered_fullPV": full_off.loc[FP].mean(),
                        "FM_recovered_first": first_off.loc[FM].mean(),
                        "FM_recovered_fullPV": full_off.loc[FM].mean(),
                        "solved_full_broken": (~full_off.loc[full.index[full.out]]).mean(),
                        "solve_full_off": full_off.mean()}
            rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        del model; torch.cuda.empty_cache()
        print(f"{net}: {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(D6 / "results" / "d6_6_fullpv.csv", index=False)
    print(f"done {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
