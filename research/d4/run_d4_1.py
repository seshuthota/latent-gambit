"""D4.1 + D4.2 per checkpoint (one process, nets in order, skips finished ones).

For each net:
  1. convert .pb.gz -> ONNX (d4_common.convert)
  2. Exp 30 recipe, unchanged (run_exp30.main with d4_common.load and results redirected to
     results/exp30/): A1/C1 on 12,000 hard-pool puzzles, top-30 brake by attribution, recovered /
     broken / CCRL-changed, t1 enrichment, trigger z by square category.
  3. identity tokens: last-FFN activations on a fixed 20,000-token sample (1,000 CCRL positions,
     seed 5, 20 random squares each), float16 -> results/acts/<tag>.pt
  4. D4.2: Exp 31b candidates (results/exp31b_moves.csv of D1, Stockfish labels reused), boards rebuilt
     with the exact Exp 31b sampling; per candidate the checkpoint's own brake at the target token,
     lp_off and value q -> results/d4_2/<tag>.csv
  5. delete the ONNX (results are cached)

Usage: python run_d4_1.py [tags...]   (default: all of results/d4_checkpoints.csv + t82-swa-7464000)
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import d4_common as C
from d4_common import E
from common import legal_mask
from leela_interp import LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions

RES = C.D4 / "results"
DEV = "cuda"


def nets():
    f = RES / "d4_checkpoints.csv"
    out = [(f"run1_{r.number}", C.D4 / r.file) for r in pd.read_csv(f).itertuples()] if f.exists() else []
    out.append(("t82-swa-7464000", E.LLL / "768x15x24h-t82-swa-7464000.pb.gz"))
    return out


# ---------- fixed inputs, built once ----------
_cache = {}


def identity_boards():
    if "id" not in _cache:
        random.seed(5)
        db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=1000, seed=5)
        g = torch.Generator().manual_seed(5)
        sq = torch.stack([torch.randperm(64, generator=g)[:20] for _ in db])   # (1000, 20)
        _cache["id"] = (db, sq)
    return _cache["id"]


def exp31b_boards():
    """Rebuild the Exp 31b position lists exactly (same seeds/filters as run_exp31b.main)."""
    if "b31" not in _cache:
        random.seed(1)
        db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=20000, seed=1)
        random.seed(0)
        o = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=6000, seed=0)
        old = {b.pc_board.fen() for b in o}
        db = [b for b in db if b.pc_board.fen() not in old]
        ten = set(pd.read_csv(E.LLL / "data/puzzles.csv").PuzzleId)
        pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                          pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
        pool = pool[~pool.PuzzleId.isin(ten)].sample(n=6000, random_state=1)
        pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
        pb = []
        for p in pool.itertuples():
            b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); b.push_uci(p.Moves.split()[0]); pb.append(b)
        d = pd.read_csv(C.ROOT / "research/d1/results/exp31b_moves.csv")
        boards = {"game": db, "hardpuzzle": pb}
        ok = np.mean([boards[r.src][r.pos].pc_board.fen() == r.fen for r in d.itertuples()])
        print(f"exp31b rebuild: {len(db)} game / {len(pb)} puzzle boards, fen match {ok:.4f}", flush=True)
        assert ok > 0.999, "Exp 31b board rebuild does not match"
        _cache["b31"] = (boards, d)
    return _cache["b31"]


# ---------- per-net steps ----------
@torch.no_grad()
def fwd(model, mod, x, tok=None, brake=None, bs=64):
    lps, vs = [], []
    for s in range(0, len(x), bs):
        B = len(x[s:s + bs]); h = None
        if tok is not None:
            r = torch.arange(B, device=DEV)[:, None]; t = tok[s:s + bs].to(DEV)[:, None]
            bi = torch.as_tensor(brake, device=DEV)[None, :]
            def hook(m, i, o):
                o4 = o.reshape(B, 64, -1).clone(); o4[r, t, bi] = 0; return o4.reshape(o.shape)
            h = mod.register_forward_hook(hook)
        try:
            out = model._model(x[s:s + bs].to(DEV))
        finally:
            if h: h.remove()
        lps.append(out[0].float().cpu()); vs.append(out[1].float().cpu())  # WDL head already outputs probabilities [W, D, L], side to move
    return torch.cat(lps), torch.cat(vs)


def step_exp30(tag, onnx_path):
    out = RES / "exp30" / f"exp30_info_{tag}.json"
    if out.exists():
        return json.loads(out.read_text())
    (RES / "exp30").mkdir(parents=True, exist_ok=True)
    E.RESULTS = RES / "exp30"
    E.load = lambda p, _o=onnx_path: C.load(_o)
    E.main(argparse.Namespace(net=f"{tag}.onnx", n_ccrl=2000, n_puzzles=12000))
    return json.loads(out.read_text())


def step_identity(tag, model, mod):
    out = RES / "acts" / f"{tag}.pt"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    db, sq = identity_boards()
    acts = []
    for s in range(0, len(db), 250):
        x, _ = E.rows(model, db[s:s + 250])
        a = E.hidden_acts(model, mod, x, bs=64)                      # (n, 64, H)
        acts.append(torch.gather(a, 1, sq[s:s + 250, :, None].expand(-1, -1, a.shape[-1])).half())
    torch.save(torch.cat(acts).reshape(-1, acts[0].shape[-1]), out)


def step_31b(tag, model, mod, brake):
    out = RES / "d4_2" / f"{tag}.csv"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    boards, d = exp31b_boards()
    res = []
    for src in ("game", "hardpuzzle"):
        dd = d[d.src == src]
        pos_ids = sorted(dd.pos.unique())
        for s in range(0, len(pos_ids), 500):
            chunk = pos_ids[s:s + 500]; bs_ = [boards[src][i] for i in chunk]
            x, legal = E.rows(model, bs_); mask = legal_mask(legal)
            lg0, _ = fwd(model, mod, x); lp0 = torch.log_softmax(lg0.masked_fill(~mask, -math.inf), 1)
            de = dd[dd.pos.isin(chunk)]; pairs = de[["pos", "tok"]].drop_duplicates()
            loc = {p: k for k, p in enumerate(chunk)}
            ri = torch.tensor([loc[p] for p in pairs.pos])
            lgo, _ = fwd(model, mod, x[ri], tok=torch.tensor(pairs.tok.values), brake=brake)
            lpo = torch.log_softmax(lgo.masked_fill(~mask[ri], -math.inf), 1)
            key = {(p, t): k for k, (p, t) in enumerate(zip(pairs.pos, pairs.tok))}
            kids, idx = [], []
            for r in de.itertuples():
                b = boards[src][r.pos]; mi = b.batch_uci2idx([r.uci])[0]
                l0 = lp0[loc[r.pos], mi].item(); lo = lpo[key[(r.pos, r.tok)], mi].item()
                res.append({"idx": r.Index, "lp_clean": l0, "lp_off": lo, "brake": lo - l0})
                c = b.copy(history=8); c.push_uci(r.uci); kids.append(c)
            xk = torch.cat([model._model.make_inputs(kids[i:i + 256]).cpu().float() for i in range(0, len(kids), 256)])
            _, wdl = fwd(model, mod, xk)
            sm = torch.softmax(wdl, 1)  # D1's (double-softmax) value, for comparability with D1 tables
            for j, (q, q2) in enumerate(zip((wdl[:, 2] - wdl[:, 0]).numpy(), (sm[:, 2] - sm[:, 0]).numpy())):
                res[-len(kids) + j]["vq"] = float(q); res[-len(kids) + j]["vq_d1"] = float(q2)
    r = pd.DataFrame(res).set_index("idx")
    d[["src", "pos", "uci", "is_solution", "cp_loss", "works"]].join(r).to_csv(out, index=False)


def main(a):
    todo = nets()
    if a.tags:
        todo = [t for t in todo if t[0] in a.tags]
    for tag, pb in todo:
        t0 = time.time()
        done = all((RES / p).exists() for p in (f"exp30/exp30_info_{tag}.json", f"acts/{tag}.pt", f"d4_2/{tag}.csv"))
        if done:
            print(f"{tag}: cached", flush=True); continue
        onnx_path = C.convert(pb, C.NETS / f"{tag}.onnx")
        info = step_exp30(tag, onnx_path)
        model, arch, L, mod, hid = C.load(onnx_path)
        step_identity(tag, model, mod)
        brake = torch.load(RES / "exp30" / f"exp30_rank_{tag}.pt", weights_only=False)["rank"][:30].tolist()
        step_31b(tag, model, mod, brake)
        del model; torch.cuda.empty_cache()
        if not a.keep_onnx:
            onnx_path.unlink(missing_ok=True)
        print(f"{tag}: done in {(time.time() - t0) / 60:.1f} min  nA={info['nA']} solve1={info['solve1_full']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tags", nargs="*"); ap.add_argument("--keep_onnx", action="store_true")
    main(ap.parse_args())
