"""D4.3: does the brake follow the self-play base rate of sacrifices?

Run 1's public training data (storage.lczero.org/files/training_data/test80/) starts in 2024-04 and
comes in ~1.1 GB hourly tars of v6 planes, so it misses the early checkpoints and is heavy to decode.
We use the plan's fallback: local self-play per checkpoint.

Per checkpoint: 500 games from the start position, 1-node policy (no search), sampled at temperature 0.9
for plies < 60 and 0.3 after, max 200 plies. Every played move that meets the Exp 31 sacrifice definition
(R/Q capture-or-check onto an opponent-attacked square that no other own piece defends) is scored with
Stockfish depth 12 (cp_loss = best - move, works = cp_loss <= 50). Also records how often such moves were
available and their mean policy mass.
Then the per-checkpoint sacrifice success rate is correlated (Spearman, n = 13 nets) with brake strength
from D4.1/D4.2 (A1 recovered by top-30, mean brake on game candidates, game AUC).
Outputs results/d4_3/<tag>_sacs.csv, results/d4_3_summary.csv
"""
import math, random, sys, time
import chess
import numpy as np
import pandas as pd
import torch

import d4_common as C
from d4_common import E
from common import legal_mask
from leela_interp import LeelaBoard
import run_exp31 as e31
import sf
from run_d4_1 import nets, RES

DEV = "cuda"


@torch.no_grad()
def selfplay(model, n_games=500, max_ply=200, seed=0, batch=250):
    rng = torch.Generator().manual_seed(seed)
    records = []   # (game, ply, fen, uci, p_move, is_sac, n_sac_available, sac_mass)
    results = []
    for g0 in range(0, n_games, batch):
        boards = [LeelaBoard() for _ in range(min(batch, n_games - g0))]
        alive = list(range(len(boards)))
        for ply in range(max_ply):
            if not alive: break
            bs = [boards[i] for i in alive]
            x, legal = E.rows(model, bs); mask = legal_mask(legal)
            lg = []
            for s in range(0, len(x), 128):
                lg.append(model._model(x[s:s + 128].to(DEV))[0].float().cpu())
            lg = torch.cat(lg).masked_fill(~mask, -math.inf)
            temp = 0.9 if ply < 60 else 0.3
            p = torch.softmax(lg / temp, 1); p0 = torch.softmax(lg, 1)
            pick = torch.multinomial(p, 1, generator=rng).flatten()
            still = []
            for k, i in enumerate(alive):
                b = boards[i]; uci = b.idx2uci(int(pick[k]))
                sacs = {c["uci"] for c in e31.candidates(b, random.Random(0), cap=99)}
                if sacs:
                    idx = b.batch_uci2idx(sorted(sacs))
                    mass = p0[k, idx].sum().item()
                else:
                    mass = 0.0
                records.append({"game": g0 + i, "ply": ply, "fen": b.pc_board.fen(), "uci": uci, "p_move": p0[k, pick[k]].item(),
                                "is_sac": int(uci in sacs), "n_sac_avail": len(sacs), "sac_mass": mass})
                b.push_uci(uci)
                if b.pc_board.is_game_over() or (ply > 8 and b.pc_board.is_repetition(3)):
                    results.append(b.pc_board.result(claim_draw=True))
                else:
                    still.append(i)
            alive = still
        results += ["*"] * len(alive)
    return pd.DataFrame(records), results


def main():
    out_dir = RES / "d4_3"; out_dir.mkdir(exist_ok=True)
    todo = nets()
    if len(sys.argv) > 1:
        todo = [t for t in todo if t[0] in sys.argv[1:]]
    for tag, pb in todo:
        f = out_dir / f"{tag}_sacs.csv"
        if f.exists():
            continue
        t0 = time.time()
        onnx_path = C.convert(pb, C.NETS / f"{tag}.onnx")
        model, arch, L, mod, hid = C.load(onnx_path)
        rec, res = selfplay(model)
        del model; torch.cuda.empty_cache(); onnx_path.unlink(missing_ok=True)
        sac = rec[rec.is_sac == 1].copy()
        jobs = [(fe, None) for fe in sac.fen.unique()] + [(r.fen, r.uci) for r in sac.itertuples()]
        sc = sf.score_jobs(jobs, depth=12, workers=7, threads=2) if jobs else {}
        sac["sf_best"] = [sc[(fe, None)] for fe in sac.fen]; sac["sf_move"] = [sc[(r.fen, r.uci)] for r in sac.itertuples()]
        sac["cp_loss"] = (sac.sf_best - sac.sf_move).clip(lower=0); sac["works"] = (sac.cp_loss <= 50).astype(int)
        sac.to_csv(f, index=False)
        summ = {"tag": tag, "plies": len(rec), "games": rec.game.nunique(), "decisive": float(np.mean([r in ("1-0", "0-1") for r in res])),
                "unfinished": float(np.mean([r == "*" for r in res])), "frac_pos_with_sac": float((rec.n_sac_avail > 0).mean()),
                "mean_sac_mass": float(rec.sac_mass[rec.n_sac_avail > 0].mean()), "n_sac_played": len(sac),
                "sac_works_rate": float(sac.works.mean()) if len(sac) else np.nan}
        pd.DataFrame([summ]).to_csv(out_dir / f"{tag}_summary.csv", index=False)
        print(summ, f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    S = pd.concat([pd.read_csv(p) for p in sorted(out_dir.glob("*_summary.csv"))])
    S.to_csv(RES / "d4_3_summary.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
