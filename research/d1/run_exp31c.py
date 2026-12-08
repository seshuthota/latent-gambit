"""Exp 31c: Exp 31b on another network (its own Exp 30 top-30 brake). Usage: run_exp31c.py <net.onnx>"""
import math, random, sys, time
import numpy as np, pandas as pd, torch
from common import LLL, RESULTS, legal_mask, MAX_LEGAL
from leela_interp import LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions
import run_exp30 as e30, run_exp31 as e31
import sf
net = sys.argv[1]; tag = net[:-5]
model, arch, L, mod, hid = e30.load(LLL / net)
brake = torch.load(RESULTS / f"exp30_rank_{tag}.pt", weights_only=False)["rank"][:30].tolist()
dev = "cuda"

@torch.no_grad()
def fwd(x, tok=None, bs=32):
    lps, vs = [], []
    for s in range(0, len(x), bs):
        B = len(x[s:s + bs]); h = None
        if tok is not None:
            r = torch.arange(B, device=dev)[:, None]; t = tok[s:s + bs].to(dev)[:, None]; bi = torch.as_tensor(brake, device=dev)[None, :]
            def hook(m, i, o):
                o4 = o.reshape(B, 64, -1).clone(); o4[r, t, bi] = 0; return o4.reshape(o.shape)
            h = mod.register_forward_hook(hook)
        try:
            out = model._model(x[s:s + bs].to(dev))
        finally:
            if h: h.remove()
        lps.append(out[0].float().cpu()); vs.append(torch.softmax(out[1].float(), 1).cpu())
    return torch.cat(lps), torch.cat(vs)

def pass_(boards, src, rng, sols=None):
    rows = []
    for i, b in enumerate(boards):
        for c in e31.candidates(b, rng):
            rows.append(c | {"src": src, "pos": i, "fen": b.pc_board.fen(), "tok": b.sq2idx(c["uci"][2:4]),
                             "is_solution": int(sols is not None and c["uci"] == sols[i])})
    d = pd.DataFrame(rows); out = []
    pos_ids = sorted(d.pos.unique())
    for s in range(0, len(pos_ids), 500):
        chunk = pos_ids[s:s + 500]; bs_ = [boards[i] for i in chunk]
        x, legal = e30.rows(model, bs_); mask = legal_mask(legal)
        lg0, _ = fwd(x); lp0 = torch.log_softmax(lg0.masked_fill(~mask, -math.inf), 1)
        dd = d[d.pos.isin(chunk)]; pairs = dd[["pos", "tok"]].drop_duplicates(); loc = {p: k for k, p in enumerate(chunk)}
        ri = torch.tensor([loc[p] for p in pairs.pos])
        lgo, _ = fwd(x[ri], tok=torch.tensor(pairs.tok.values)); lpo = torch.log_softmax(lgo.masked_fill(~mask[ri], -math.inf), 1)
        key = {(p, t): k for k, (p, t) in enumerate(zip(pairs.pos, pairs.tok))}
        for r in dd.itertuples():
            mi = boards[r.pos].batch_uci2idx([r.uci])[0]
            l0 = lp0[loc[r.pos], mi].item(); lo = lpo[key[(r.pos, r.tok)], mi].item()
            out.append({"idx": r.Index, "lp_clean": l0, "lp_off": lo, "brake": lo - l0})
    d = d.join(pd.DataFrame(out).set_index("idx")); d = d[d.lp_off > np.log(0.02)].copy()
    kids = []
    for r in d.itertuples():
        c = boards[r.pos].copy(history=8); c.push_uci(r.uci); kids.append(c)
    xk = torch.cat([model._model.make_inputs(kids[i:i + 256]).cpu().float() for i in range(0, len(kids), 256)])
    _, wdl = fwd(xk)
    d["vq"] = (wdl[:, 2] - wdl[:, 0]).numpy()
    return d

t00 = time.time(); rng = random.Random(1)
random.seed(1); db = sample_unique_positions(str(LLL / "data/cclr/test"), total_samples=12000, seed=1)
dg = pass_(db, "game", rng)
ten = set(pd.read_csv(LLL / "data/puzzles.csv").PuzzleId)
pool = pd.concat([pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl"),
                  pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
pool = pool[~pool.PuzzleId.isin(ten)].sample(n=4000, random_state=1)
pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
pb, sols = [], []
for p in pool.itertuples():
    b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); mv = p.Moves.split(); b.push_uci(mv[0]); pb.append(b); sols.append(mv[1])
dp = pass_(pb, "hardpuzzle", rng, sols)
d = pd.concat([dg, dp], ignore_index=True)
print(f"{net}: supported {d.groupby('src').size().to_dict()} value sanity (solutions mean vq {d[d.is_solution==1].vq.mean():.2f}, others {d[(d.src=='hardpuzzle')&(d.is_solution==0)].vq.mean():.2f})", flush=True)
jobs = [(f, None) for f in d.fen.unique()] + [(r.fen, r.uci) for r in d.itertuples()]
sc = sf.score_jobs(jobs, depth=16, workers=7, threads=2)
d["sf_best"] = [sc[(f, None)] for f in d.fen]; d["sf_move"] = [sc[(r.fen, r.uci)] for r in d.itertuples()]
d["cp_loss"] = (d.sf_best - d.sf_move).clip(lower=0); d["works"] = (d.cp_loss <= 50).astype(int)
d.to_csv(RESULTS / f"exp31c_moves_{tag}.csv", index=False)
print(f"done in {(time.time()-t00)/60:.1f} min", flush=True)
