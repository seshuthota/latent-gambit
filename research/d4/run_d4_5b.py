"""D4.5b: seeds and dose curve for the fine-tuning test (D4.5 used one seed per condition).
Fine-tune the D1 net (lc0-original) exactly as D4.5 (policy CE, Adam 1e-5, batch 32, 2,000 steps) on a
20k-example mix with puzzle fraction f in {0, 0.1, 0.3, 1.0} (f=1: the 14k puzzle train set; f=0: the 20k
CCRL control), seeds 0-2 (seed picks the subsets and the batch order; seed 0 at f=0 / f=1 reproduces D4.5).
Measured per run (no Exp 30 re-ranking, to save time):
  - Exp 31b AUCs of the D1 brake units (game / hard puzzle) and of the value head
  - first-move solve on the 10k set and on the 6k held-out puzzles
  - CCRL top-1 changed vs base and its Stockfish d16 cost (cp per position)
Outputs results/d4_5b_runs.csv, results/d4_5b/*"""
import json, random, time
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

import d4_common as C
from d4_common import E
import run_d4_5 as F
import run_d4_1 as R1
import sf

OUT = C.D4 / "results" / "d4_5b"; OUT.mkdir(parents=True, exist_ok=True)
F.OUT = OUT; R1.RES = OUT
FRACS = [0.0, 0.1, 0.3, 1.0]; SEEDS = [0, 1, 2]
import sys
ONE = "--one" in sys.argv


def main():
    t00 = time.time()
    base_brake = torch.load(F.D1R / "exp30_rank_lc0-original.pt", weights_only=False)["rank"][:30].tolist()
    tr, ho = F.puzzle_split()
    trb, trT = F.puzzle_boards(tr); hob, hoT = F.puzzle_boards(ho)
    tenb, tenT = F.puzzle_boards(pd.read_csv(E.LLL / "data/puzzles.csv"))
    random.seed(0)
    db = F.sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=6000, seed=0)
    random.Random(0).shuffle(db); db = db[3000:5000]
    ctl = F.ccrl_positions()
    w_pz = [F.sac_weight(b, t) for b, t in zip(trb, trT)]
    print(f"data ready ({(time.time() - t00) / 60:.1f} min)", flush=True)
    runs = []; new_done = False
    conds = [("base", None, None)] + [(f"f{f}_s{s}", f, s) for f in FRACS for s in SEEDS]
    for tag, f, seed in conds:
        js = OUT / f"run_{tag}.json"
        if js.exists():
            runs.append(json.loads(js.read_text())); continue
        if ONE and new_done:  # one fine-tune per process (GPU memory leaks across fine-tunes)
            print("exit: one run per process", flush=True); return
        t0 = time.time()
        model, arch, L, mod, hid = C.load(E.LLL / "lc0-original.onnx")
        if f is not None:
            rng = random.Random(seed)
            if f == 1.0:
                ip, ic = list(range(len(trb))), []
            elif f == 0.0:
                ip, ic = [], list(range(len(ctl)))
            else:
                n = 20000; ip = rng.sample(range(len(trb)), round(f * n)); ic = rng.sample(range(len(ctl)), n - len(ip))
            bs = [trb[i] for i in ip] + [ctl[i][0] for i in ic]
            ts = [trT[i] for i in ip] + [ctl[i][1] for i in ic]
            ws = [w_pz[i] for i in ip] + [1.0] * len(ic)
            F.finetune(model, bs, ts, ws, seed=seed, tag=tag)
        model._model._lc0_model.eval()
        r = {"tag": tag, "frac": f, "seed": seed}
        R1.step_31b(tag, model, mod, base_brake)
        d = pd.read_csv(OUT / "d4_2" / f"{tag}.csv")
        for src in ("game", "hardpuzzle"):
            q = d[d.src == src]; y = 1 - q.works
            r[f"auc_brake_{src}"] = roc_auc_score(y, q.brake); r[f"auc_value_{src}"] = roc_auc_score(y, -q.vq)
        for name, (b, T) in (("ten", (tenb, tenT)), ("heldout", (hob, hoT))):
            Ti = torch.tensor([x.batch_uci2idx([t])[0] for x, t in zip(b, T)])
            ok = (F.top1(model, b) == Ti).numpy()
            np.save(OUT / f"solved_{name}_{tag}.npy", ok); r[f"solve1_{name}"] = float(ok.mean())
        top = F.top1(model, db); torch.save(top, OUT / f"ccrl_top_{tag}.pt")
        js.write_text(json.dumps(r, default=float)); runs.append(r); new_done = True
        del model; torch.cuda.empty_cache()
        print(r, f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    # CCRL cost vs base
    tops = {r["tag"]: torch.load(OUT / f"ccrl_top_{r['tag']}.pt") for r in runs}
    jobs = set()
    for t, top in tops.items():
        for i in (top != tops["base"]).nonzero().flatten().tolist():
            fen = db[i].pc_board.fen()
            jobs |= {(fen, db[i].idx2uci(int(tops["base"][i]))), (fen, db[i].idx2uci(int(top[i])))}
    sc = sf.score_jobs(sorted(jobs), depth=16, workers=7, threads=2) if jobs else {}
    for r in runs:
        ch = (tops[r["tag"]] != tops["base"]).nonzero().flatten().tolist()
        cost = [sc[(db[i].pc_board.fen(), db[i].idx2uci(int(tops["base"][i])))] - sc[(db[i].pc_board.fen(), db[i].idx2uci(int(tops[r["tag"]][i])))] for i in ch]
        r["ccrl_changed"] = len(ch) / len(db); r["ccrl_cost_cp_per_pos"] = float(np.sum(np.clip(cost, -1000, 1000)) / len(db)) if ch else 0.0
    S = pd.DataFrame(runs); S.to_csv(C.D4 / "results" / "d4_5b_runs.csv", index=False)
    print(S.round(3).to_string(index=False))
    print(f"done {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
