"""D7.3: three short reviewer-proofing checks before the v0.4 freeze.

Part S (six): searched Lc0 at 2/4/6/8 nodes on the same random 1,500 fresh puzzles as D7.1 (unedited nets), next to
    the gate_5_0.05 value check (1 root + 5 children = 6 forward passes) on the same 1,500 puzzles.
    The gate is recomputed here with run_d6_2.analyse (lc0-original also cross-checked against the D6.2 cache).
Part K (k-sweep): zero the top-k FFN14 brake units for k = 30, 60, 100, 200 (and k random units drawn from outside
    the top 200, seed 0) on both networks, in the weights (brake_net.write_ablated). Lc0 at 1 node on the D7.1 random
    subset (1,000 ten + 1,500 fresh), plus the 1-node move on 1,000 D5.4 CCRL positions (share changed vs orig).
    Edited nets are deleted after use.
Part E (emergence): brake vs look-ahead along test90 (Lc0 run 3, from scratch; 14 nets + pretrained #900000), with
    lc0-original and t82-swa as mature references. Brake columns are joined from D4.6. Look-ahead, per net:
    - probe: on 4,000 fixed pool puzzles with >= 4 plies and t3 != t1 (board after the opponent's setup move), a
      linear per-square probe on the residual stream after each encoder layer predicts t3, the square our next move
      lands on (softmax over the 64 squares; Jenner et al. 2024 style). Trained on the md5-even half, top-1 accuracy
      on the odd half. Baselines: the prior (most frequent t3 square) and the random-init checkpoint #900015.
    - relay heads (D6.5 protocol): among puzzles whose first move the net plays (output top-1 = T), choose the 2 heads
      (any layer) with highest mean attention t1 -> t3 on the even half; on the odd half zero those entries and
      measure the change of gap = logit T - logit Q (Q = best other move), against cutting each head's top other key.

Resource limits: forward batch 64, Lc0 max_batch 64, one job at a time, waits for >= 2 GB free GPU memory.
Seeds fixed (0).  Outputs: results/d7_3/*.csv.   nohup python run_d7_3_batch.py [SKE] > logs/d7_3.log 2>&1 &
"""
import hashlib
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import pandas as pd
import torch

D7 = Path(__file__).resolve().parent
sys.path.insert(0, str(D7.parent / "d6"))
import run_d6_2 as R2  # noqa: E402  (sets d1/d4/d5 import paths)
from run_d6_2 import C4, E  # noqa: E402
import run_d7_1_search as S1  # noqa: E402
import brake_net as BN  # noqa: E402
from leela_interp import LeelaBoard  # noqa: E402

OUT = D7 / "results" / "d7_3"; OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"
log = S1.log
md5odd = lambda s: int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 2 == 1  # noqa: E731


def base_subset(net):
    d = pd.read_csv(S1.OUT / f"a2_{net}_subset.csv")
    return {(s, i) for s, i, r in d[["set", "id", "random"]].itertuples(index=False, name=None) if r}


# ------------------------------------------------------------------ Part S
def part_s():
    P = S1.puzzle_sets()
    for net, var in S1.NETS.items():
        ids = {k for k in base_subset(net) if k[0] == "fresh"}
        Q = P[[(s, i) in ids for s, i in zip(P.set, P.id)]]
        f = OUT / f"s_{net}_orig.csv"
        S1.wait_gpu(2048); log(f"S {net}: {len(Q)} fresh puzzles at 2/4/6/8 nodes")
        with S1.engine(var["orig"]) as eng:
            S1.run_puzzles(eng, Q, [2, 4, 6, 8], f)
        # gate on the same puzzles
        g = OUT / f"s_{net}_gate.pkl"
        if not g.exists():
            puz = [("fresh", i, pg, mv) for i, pg, mv in Q[["id", "pgn", "moves"]].itertuples(index=False, name=None)]
            pos = R2.positions(puz)
            onnx = E.LLL / "lc0-original.onnx" if net == "lc0-original" else C4.convert(var["orig"])
            model, *_ = C4.load(onnx)
            pr, ok = R2.analyse(model, [p[3] for p in pos], [p[4] for p in pos])
            pd.DataFrame({"id": [p[1] for p in pos], "step": [p[2] for p in pos], "q": [r["q"] for r in pr],
                          "ok": [r["ok"] for r in pr]}).to_pickle(g)
            del model; torch.cuda.empty_cache()
    rows = []
    for net in S1.NETS:
        s = S1.solved(OUT / f"s_{net}_orig.csv")
        for nd, d in s.groupby("nodes"):
            rows.append({"net": net, "method": f"MCTS {nd} nodes", "n": len(d), "full": d.full.mean(), "first": d["first"].mean(),
                         "_full": d.set_index("id").full})
        a2 = S1.solved(S1.OUT / f"a2_{net}_orig.csv"); a1 = S1.solved(S1.OUT / f"a1_{net}_orig.csv")
        ids = sorted(rows[-1]["_full"].index)
        for nd, src in ((1, a1), (16, a2)):
            d = src[(src.set == "fresh") & (src.nodes == nd)].set_index("id").loc[ids]
            rows.append({"net": net, "method": f"MCTS {nd} nodes", "n": len(d), "full": d.full.mean(), "first": d["first"].mean(), "_full": d.full})
        G = pd.read_pickle(OUT / f"s_{net}_gate.pkl")
        for rule in ("P", "gate_5_0.05"):
            okm = np.array([o[R2.rule_move_idx(q, rule)] for q, o in zip(G.q, G.ok)])
            Gm = G.assign(okm=okm); full = Gm.groupby("id").okm.all().loc[ids]; first = Gm[Gm.step == 0].set_index("id").okm.loc[ids]
            rows.append({"net": net, "method": {"P": "policy (1 pass)", "gate_5_0.05": "gate (<= 6 passes)"}[rule],
                         "n": len(full), "full": full.mean(), "first": first.mean(), "_full": full})
    from scipy.stats import binomtest
    rng = np.random.default_rng(0); out = []
    for net in S1.NETS:
        R = [r for r in rows if r["net"] == net]
        gate = next(r for r in R if r["method"].startswith("gate"))["_full"]
        for r in R:
            a = r["_full"].astype(int).values; bs = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
            b = gate.loc[r["_full"].index].astype(int).values
            n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
            out.append({k: v for k, v in r.items() if k != "_full"} | {"lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                       "gate_only": n01, "method_only": n10, "p_vs_gate": binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0})
    T = pd.DataFrame(out); T.to_csv(D7 / "results" / "d7_3_six.csv", index=False); print(T.round(3).to_string(), flush=True)


# ------------------------------------------------------------------ Part K
KS = [30, 60, 100, 200]


def part_k():
    P = S1.puzzle_sets()
    ccrl = pd.read_pickle(D7.parent / "d6/results/d6_2/lc0-original.pkl")["ccrl"].fen.tolist()[:1000]
    for net, var in S1.NETS.items():
        ids = base_subset(net); Q = P[[(s, i) in ids for s, i in zip(P.set, P.id)]]
        rk = torch.load(BN.SRC[net][1], weights_only=False)["rank"]
        pool = [int(i) for i in rk[200:]]
        variants = [("orig", None)] + [(f"top{k}", [int(i) for i in rk[:k]]) for k in KS] + \
                   [(f"rand{k}", sorted(np.random.default_rng(0).choice(pool, size=k, replace=False).tolist())) for k in KS]
        for tag, units in variants:
            f, fc = OUT / f"k_{net}_{tag}.csv", OUT / f"k_{net}_{tag}_ccrl.csv"
            if f.exists() and fc.exists() and len(pd.read_csv(f).groupby(["set", "id"])) == len(Q):
                continue
            pb = var["orig"] if units is None else BN.write_ablated(net, units, BN.NETS_OUT / f"k_{net}_{tag}.pb.gz")
            S1.wait_gpu(2048); log(f"K {net} {tag}")
            with S1.engine(pb) as eng:
                S1.run_puzzles(eng, Q, [1], f)
                mv = [eng.play(chess.Board(fen), chess.engine.Limit(nodes=1)).move.uci() for fen in ccrl]
                pd.DataFrame({"fen": ccrl, "move": mv}).to_csv(fc, index=False)
            if units is not None:
                Path(pb).unlink()
    from scipy.stats import binomtest
    rows = []
    for net in S1.NETS:
        rk = torch.load(BN.SRC[net][1], weights_only=False); mA = rk["mA"].clamp(min=0)
        o = S1.solved(OUT / f"k_{net}_orig.csv").set_index(["set", "id"]); oc = pd.read_csv(OUT / f"k_{net}_orig_ccrl.csv").move
        for tag in ["orig"] + [f"{p}{k}" for k in KS for p in ("top", "rand")]:
            s = S1.solved(OUT / f"k_{net}_{tag}.csv").set_index(["set", "id"]).loc[o.index]
            mc = pd.read_csv(OUT / f"k_{net}_{tag}_ccrl.csv").move
            r = {"net": net, "variant": tag, "k": 0 if tag == "orig" else int(tag[3:] if tag.startswith("top") else tag[4:])}
            if tag.startswith("top"):
                r["attr_share"] = float(mA[rk["rank"][:r["k"]]].sum() / mA.sum())
            for st in ("fresh", "ten"):
                a, b = o.loc[st].full.values, s.loc[st].full.values
                n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
                r |= {f"{st}_full": b.mean(), f"{st}_gain": b.mean() - a.mean(), f"{st}_fixed": n01, f"{st}_broken": n10,
                      f"{st}_p": binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0}
            r["ccrl_changed"] = float((mc != oc).mean())
            rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(D7 / "results" / "d7_3_ksweep.csv", index=False); print(T.round(3).to_string(), flush=True)


# ------------------------------------------------------------------ Part E
RUN3 = [900000, 900015, 900060, 900105, 900135, 900150, 900165, 900180, 900200, 900225, 900255, 900285, 900320, 900370, 900434]


def emerge_set():
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]].drop_duplicates("PuzzleId")
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pool = pool.sample(frac=1, random_state=0)
    boards, T, t1, t3, odd = [], [], [], [], []
    for p in pool.itertuples():
        mv = p.Moves.split()
        if len(mv) < 4 or mv[1][2:4] == mv[3][2:4]:
            continue
        b = LeelaBoard.from_pgn(pgn[p.PuzzleId]); b.push_uci(mv[0])
        boards.append(b); T.append(b.batch_uci2idx([mv[1]])[0]); t1.append(b.sq2idx(mv[1][2:4])); t3.append(b.sq2idx(mv[3][2:4]))
        odd.append(md5odd(p.PuzzleId))
        if len(boards) == 4000:
            break
    return boards, torch.tensor(T), torch.tensor(t1), torch.tensor(t3), torch.tensor(odd)


def train_probe(Htr, ytr, Hte, yte, epochs=60, bs=256):
    """Shared linear score per square token + per-square bias, softmax over 64 squares."""
    mu, sd = Htr.float().mean((0, 1)), Htr.float().std((0, 1)) + 1e-4
    d = Htr.shape[-1]; torch.manual_seed(0)
    w = torch.zeros(d, device=DEV, requires_grad=True); b = torch.zeros(64, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=3e-3, weight_decay=1e-4)
    mu, sd = mu.to(DEV), sd.to(DEV)
    for _ in range(epochs):
        perm = torch.randperm(len(Htr))
        for s in range(0, len(Htr), bs):
            i = perm[s:s + bs]; h = (Htr[i].to(DEV).float() - mu) / sd
            loss = torch.nn.functional.cross_entropy(h @ w + b, ytr[i].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = []
        for s in range(0, len(Hte), bs):
            h = (Hte[s:s + bs].to(DEV).float() - mu) / sd
            acc.append(((h @ w + b).argmax(1).cpu() == yte[s:s + bs]).float())
    return torch.cat(acc)


def resid_mod(lc, l):
    m = getattr(lc, f"encoder{l}/ln2", None)
    return m if m is not None else getattr(lc, f"encoder{l}/ln2/betas")


def emerge_one(tag, onnx, data):
    boards, T, t1, t3, odd = data
    model, arch, L, mod14, hid = C4.load(onnx)
    lc = model._model._lc0_model
    x, legal = E.rows(model, boards)
    rows = []
    # forward once for logits + attention t1->t3 per head per layer
    sm = {l: getattr(lc, f"encoder{l}/mha/QK/softmax") for l in range(L)}
    att = {l: [] for l in range(L)}
    def rec(hk, sl, B):
        r = torch.arange(B, device=DEV); a1 = t1[sl].to(DEV); a3 = t3[sl].to(DEV)
        for l in range(L):
            hk.add(sm[l], lambda m, i, o, l=l: att[l].append(o.reshape(B, -1, 64, 64)[r, :, a1, a3].float().cpu()))
    from run_d6_5_mech import run
    lg0 = run(model, x, legal, T, rec)
    att = {l: torch.cat(v) for l, v in att.items()}            # (N, heads)
    solved = lg0.argmax(1) == T
    base = {"net": tag, "solve_first": solved.float().mean().item()}
    # ---- probe per layer (3 layer groups per forward to bound memory)
    ytr, yte = t3[~odd], t3[odd]
    prior = torch.bincount(ytr, minlength=64).argmax()
    base["probe_prior_acc"] = (yte == prior).float().mean().item()
    for grp in [list(range(L))[i:i + 5] for i in range(0, L, 5)]:
        H = {l: [] for l in grp}
        def grab(hk, sl, B):
            for l in grp:
                hk.add(resid_mod(lc, l), lambda m, i, o, l=l: H[l].append(o.reshape(B, 64, -1).half().cpu()))
        run(model, x, legal, T, grab)
        for l in grp:
            Hl = torch.cat(H[l]); acc = train_probe(Hl[~odd], ytr, Hl[odd], yte)
            rows.append(base | {"kind": "probe", "layer": l, "value": acc.mean().item(), "n": len(acc)})
            del Hl
        del H
    # ---- relay heads on solved puzzles
    sel = (solved & ~odd).nonzero().flatten(); ev = (solved & odd).nonzero().flatten()
    if len(sel) >= 30 and len(ev) >= 30:
        score = {(l, h): att[l][sel, h].mean().item() for l in range(L) for h in range(att[l].shape[1])}
        top = sorted(score, key=score.get, reverse=True)[:2]
        top2 = lg0[ev].topk(2, 1).indices; Te = T[ev]; Qe = torch.where(top2[:, 0] == Te, top2[:, 1], top2[:, 0])
        xe, le, t1e, t3e = x[ev], legal[ev], t1[ev], t3[ev]
        rr = torch.arange(len(ev))
        gap = lambda lg: (lg[rr, Te] - lg[rr, Qe])  # noqa: E731
        g0 = gap(lg0[ev])
        def other_key(l, h):
            rec_ = []
            def f(hk, sl, B):
                r = torch.arange(B, device=DEV); a1 = t1e[sl].to(DEV)
                hk.add(sm[l], lambda m, i, o: rec_.append(o.reshape(B, -1, 64, 64)[r, h, a1].float().cpu()))
            run(model, xe, le, Te, f)
            a = torch.cat(rec_); a[rr, t1e] = -1; a[rr, t3e] = -1
            return a.argmax(1)
        def cut(keys):
            def f(hk, sl, B):
                r = torch.arange(B, device=DEV); a1 = t1e[sl].to(DEV)
                for (l, h), kk in keys.items():
                    k_ = kk[sl].to(DEV)
                    def hc(m, i, o, h=h, k_=k_):
                        v = o.reshape(B, -1, 64, 64).clone(); v[r, h, a1, k_] = 0; return v.reshape(o.shape)
                    hk.add(sm[l], hc)
            return f
        d_relay = gap(run(model, xe, le, Te, cut({lh: t3e for lh in top}))) - g0
        d_ctrl = gap(run(model, xe, le, Te, cut({lh: other_key(*lh) for lh in top}))) - g0
        rng = np.random.default_rng(0)
        bs = [d_relay[rng.integers(0, len(ev), len(ev))].mean().item() for _ in range(1000)]
        rows.append(base | {"kind": "relay", "layer": -1, "value": d_relay.mean().item(), "lo": np.percentile(bs, 2.5),
                            "hi": np.percentile(bs, 97.5), "ctrl": d_ctrl.mean().item(), "n": len(ev),
                            "heads": str(top), "attn_t1_t3": score[top[0]], "gap0": g0.mean().item()})
    else:
        rows.append(base | {"kind": "relay", "layer": -1, "value": np.nan, "n": len(ev)})
    del model; torch.cuda.empty_cache()
    return rows


def part_e():
    data = emerge_set(); log(f"E: {len(data[0])} puzzles, {int(data[4].sum())} in the odd (test) half")
    nets = [(f"run3_{n}", C4.NETS / "run3" / f"{n}.pb.gz") for n in RUN3] + \
           [("lc0-original", E.LLL / "lc0-original.onnx"), ("t82-swa-7464000", E.LLL / "768x15x24h-t82-swa-7464000.pb.gz")]
    f = D7 / "results" / "d7_3_emerge.csv"
    done = set(pd.read_csv(f).net) if f.exists() else set()
    for tag, path in nets:
        if tag in done:
            continue
        S1.wait_gpu(2048); t0 = time.time()
        onnx = path if str(path).endswith(".onnx") else C4.convert(path, C4.NETS / f"{tag}.onnx")
        rows = emerge_one(tag, onnx, data)
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
        if tag.startswith("run3_"):
            Path(onnx).unlink(missing_ok=True)
        r = [x for x in rows if x["kind"] == "relay"][0]; pr = max(x["value"] for x in rows if x["kind"] == "probe")
        log(f"E {tag}: solve {r['solve_first']:.3f} probe best {pr:.3f} (prior {r['probe_prior_acc']:.3f}) "
            f"relay dgap {r['value']:.3f} ctrl {r.get('ctrl', np.nan):.3f} n={r['n']}  {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "SKE"
    torch.manual_seed(0); np.random.seed(0)
    if "S" in which: part_s()
    if "K" in which: part_k()
    if "E" in which: part_e()
    log("done")
