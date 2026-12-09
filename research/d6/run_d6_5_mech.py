"""D6.5: the brake's mechanism beyond the main network. The same protocol runs on lc0-original and on Sandmann et
al.'s t82-swa-7464000, so the two can be compared like for like.

Inputs per network:
- The Exp 30 sets and ranking: 12k hard-pool puzzles; A1 = T top-1 at the penultimate readout but not at the
  output; C1 = T top-1 at the output; the A held-out half A_ev; the brake = top-30 last-FFN units.
- The selection half is A_sel = A minus A_ev. Every choice below is made on A_sel and evaluated on A_ev and C_ev.

Part 1, drivers (causal version of Exps 10-12):
- drive_j = mean over A_sel of a13_j(t1) * d brake(t1) / d a13_j(t1), where brake(t1) is the summed brake
  activation at T's target token. The top 10 by drive are the drivers.
- Zero the drivers in FFN13 at t1 only, then measure:
  - the share of A_ev recovered (T becomes top-1);
  - the share of C_ev broken;
  - the relative drop in brake(t1).
- Control: 3 random sets of 10 FFN13 units.

Part 2, look-ahead relay heads (Exp 7 protocol):
- Puzzles with at least 4 plies (setup, T, reply, our next move) and t3 != t1.
- Pick the 2 heads in the last 4 blocks with the highest mean attention from query t1 to key t3 on A_sel.
- On A_ev, zero those attention entries after the softmax, then measure:
  - the change in brake(t1);
  - the change in gap = logit T - logit Q;
  - the gap change with the brake patched to its clean activations, so the share of the look-ahead effect
    that flows through the brake is 1 - (patched change / unpatched change).
- Control: cut each head's most-attended other key, which is neither t1 nor t3.

Resource limits: gradient batches of 32, forward batches of 64. Seeds fixed (0).
Outputs: results/d6_5_mech.csv, results/d6_5_heads.csv."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D6 = Path(__file__).resolve().parent
sys.path.insert(0, str(D6))
import run_d6_2 as R2  # noqa: E402,F401  (sets import paths)
from run_d6_2 import C4, E  # noqa: E402
from leela_interp import LeelaBoard  # noqa: E402

DEV = "cuda"
RES = D6 / "results"
NETS = {"lc0-original": (E.LLL / "lc0-original.onnx", D6.parent / "d1/results/exp30_rank_lc0-original.pt"),
        "t82-swa-7464000": (E.LLL / "768x15x24h-t82-swa-7464000.pb.gz", D6.parent / "d4/results/exp30/exp30_rank_t82-swa-7464000.pt")}
LAYERS = [11, 12, 13, 14]


def puzzles():
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    return pool.sample(n=12000, random_state=0).assign(PGN=lambda d: pgn.loc[d.PuzzleId].values)


def build(pz, idx):
    boards, T, t1, t3 = [], [], [], []
    for i in idx:
        p = pz.iloc[int(i)]; b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0])
        boards.append(b); T.append(b.batch_uci2idx([mv[1]])[0]); t1.append(b.sq2idx(mv[1][2:4]))
        t3.append(b.sq2idx(mv[3][2:4]) if len(mv) >= 4 else -1)
    return boards, torch.tensor(T), torch.tensor(t1), torch.tensor(t3)


class Hooks:
    def __init__(self): self.h = []
    def add(self, mod, fn): self.h.append(mod.register_forward_hook(fn))
    def clear(self):
        for h in self.h: h.remove()
        self.h = []


@torch.no_grad()
def run(model, x, legal, T, hooks_fn=None, rec=None, bs=64):
    """Masked output logits; hooks_fn(hk, sl, B) installs per-batch hooks; rec collects per-batch extras."""
    out = []
    for s in range(0, len(x), bs):
        sl = slice(s, s + bs); B = len(x[sl]); hk = Hooks()
        if hooks_fn: hooks_fn(hk, sl, B)
        try:
            out.append(model._model(x[sl].to(DEV))[0].float().cpu())
        finally:
            hk.clear()
    return E.masked(torch.cat(out), legal)


def main():
    t00 = time.time(); pz = puzzles(); rows, heads = [], []
    for net, (path, rkf) in NETS.items():
        t0 = time.time()
        rk = torch.load(rkf, weights_only=False)
        brake = rk["rank"][:30].to(DEV)
        A_ev = rk["A_ev"]; A_sel = torch.tensor(sorted(set(rk["A"].tolist()) - set(A_ev.tolist())))
        C_ev = rk["C_ev"][:1000]
        onnx = C4.convert(path) if str(path).endswith(".pb.gz") else path
        model, arch, L, mod14, hid = C4.load(onnx)
        lc = model._model._lc0_model; mod13 = getattr(lc, hid.replace("encoder14", "encoder13"))
        sm = {l: getattr(lc, f"encoder{l}/mha/QK/softmax") for l in LAYERS}
        sets = {k: build(pz, v) for k, v in (("sel", A_sel), ("ev", A_ev), ("C", C_ev))}
        X = {k: E.rows(model, v[0]) for k, v in sets.items()}
        full = {k: run(model, X[k][0], X[k][1], sets[k][1]) for k in sets}
        Q = {}
        for k in sets:
            top2 = full[k].topk(2, 1).indices; T = sets[k][1]
            Q[k] = torch.where(top2[:, 0] == T, top2[:, 1], top2[:, 0])

        # ---- Part 1: drivers, chosen on A_sel
        xs, _ = X["sel"]; t1s = sets["sel"][2]; drive = torch.zeros(1024)
        for s in range(0, len(xs), 32):
            B = len(xs[s:s + 32]); r = torch.arange(B, device=DEV); tt = t1s[s:s + 32].to(DEV); st = {}
            def keep(m, i, o):
                a = o.detach().requires_grad_(True); st["a"] = a; return a
            def rec14(m, i, o):
                st["b"] = o.reshape(B, 64, -1)[r, tt][:, brake].sum(); return o
            h1 = mod13.register_forward_hook(keep); h2 = mod14.register_forward_hook(rec14)
            with torch.enable_grad():
                model._model(xs[s:s + 32].to(DEV)); st["b"].backward()
            h1.remove(); h2.remove()
            a = st["a"]; drive += (a.grad * a).reshape(B, 64, -1)[r, tt].sum(0).float().cpu()
        drivers = torch.argsort(drive, descending=True)[:10]
        rng = np.random.default_rng(0)
        unit_sets = {"drivers": drivers} | {f"random{i}": torch.tensor(rng.choice(1024, 10, replace=False)) for i in range(3)}

        def zero13(units, t1):
            def f(hk, sl, B):
                tt = t1[sl].to(DEV); r = torch.arange(B, device=DEV); u = units.to(DEV)
                def h(m, i, o):
                    v = o.reshape(B, 64, -1).clone(); sub = v[r, tt]; sub[:, u] = 0; v[r, tt] = sub; return v.reshape(o.shape)
                hk.add(mod13, h)
            return f

        def brake_at_t1(k, hooks_fn=None):
            vals = []
            def f(hk, sl, B):
                if hooks_fn: hooks_fn(hk, sl, B)
                tt = sets[k][2][sl].to(DEV); r = torch.arange(B, device=DEV)
                hk.add(mod14, lambda m, i, o: vals.append(o.reshape(B, 64, -1)[r, tt][:, brake].sum(1).float().cpu()))
            run(model, X[k][0], X[k][1], sets[k][1], f)
            return torch.cat(vals)

        b0 = brake_at_t1("ev")
        for name, u in unit_sets.items():
            lgA = run(model, X["ev"][0], X["ev"][1], sets["ev"][1], zero13(u, sets["ev"][2]))
            lgC = run(model, X["C"][0], X["C"][1], sets["C"][1], zero13(u, sets["C"][2]))
            b1 = brake_at_t1("ev", zero13(u, sets["ev"][2]))
            rows.append({"net": net, "part": "drivers", "set": name, "n_A_ev": len(A_ev), "n_C_ev": len(C_ev),
                         "A_recovered": (lgA.argmax(1) == sets["ev"][1]).float().mean().item(),
                         "C_broken": (lgC.argmax(1) != sets["C"][1]).float().mean().item(),
                         "brake_t1_drop": (1 - b1.mean() / b0.mean()).item(),
                         "driver_top10_share": (drive.clamp(min=0)[drivers].sum() / drive.clamp(min=0).sum()).item()})
            print(rows[-1], flush=True)

        # ---- Part 2: look-ahead relay heads, chosen on A_sel
        def valid(k):
            t1, t3 = sets[k][2], sets[k][3]; return ((t3 >= 0) & (t3 != t1)).nonzero().flatten()
        vs = valid("sel"); att = {}
        def recatt(hk, sl, B, idx=vs):
            tt1 = sets["sel"][2][idx][sl].to(DEV); tt3 = sets["sel"][3][idx][sl].to(DEV); r = torch.arange(B, device=DEV)
            for l in LAYERS:
                hk.add(sm[l], lambda m, i, o, l=l: att.setdefault(l, []).append(o.reshape(B, -1, 64, 64)[r, :, tt1, tt3].float().cpu()))
        run(model, X["sel"][0][vs], X["sel"][1][vs], sets["sel"][1][vs], recatt)
        score = {(l, h): v for l in LAYERS for h, v in enumerate(torch.cat(att[l]).mean(0).tolist())}
        top_heads = sorted(score, key=score.get, reverse=True)[:2]
        for (l, h), v in sorted(score.items(), key=lambda kv: -kv[1])[:8]:
            heads.append({"net": net, "layer": l, "head": h, "attn_t1_to_t3_sel": v, "chosen": (l, h) in top_heads})
        ve = valid("ev"); xe, le, Te = X["ev"][0][ve], X["ev"][1][ve], sets["ev"][1][ve]
        t1e, t3e, Qe = sets["ev"][2][ve], sets["ev"][3][ve], Q["ev"][ve]

        def other_key(l, h):           # each head's most-attended key for query t1, excluding t1 and t3 (per position)
            rec = []
            def f(hk, sl, B):
                tt1 = t1e[sl].to(DEV); r = torch.arange(B, device=DEV)
                hk.add(sm[l], lambda m, i, o: rec.append(o.reshape(B, -1, 64, 64)[r, h, tt1].float().cpu()))
            run(model, xe, le, Te, f)
            a = torch.cat(rec); a[torch.arange(len(a)), t1e] = -1; a[torch.arange(len(a)), t3e] = -1
            return a.argmax(1)
        ctrl_keys = {(l, h): other_key(l, h) for (l, h) in top_heads}

        def cut(keysets, patch_brake=None):
            def f(hk, sl, B):
                tt1 = t1e[sl].to(DEV); r = torch.arange(B, device=DEV)
                for (l, h), keys in keysets.items():
                    kk = keys[sl].to(DEV)
                    def hcut(m, i, o, h=h, kk=kk):
                        v = o.reshape(B, -1, 64, 64).clone(); v[r, h, tt1, kk] = 0; return v.reshape(o.shape)
                    hk.add(sm[l], hcut)
                if patch_brake is not None:
                    pb = patch_brake[sl].to(DEV)
                    def hp(m, i, o):
                        v = o.reshape(B, 64, -1).clone(); v[..., brake] = pb.to(v.dtype); return v.reshape(o.shape)
                    hk.add(mod14, hp)
            return f

        clean14 = []
        def grab(hk, sl, B):
            hk.add(mod14, lambda m, i, o: clean14.append(o.reshape(B, 64, -1)[..., brake].detach().cpu()))
        lg0 = run(model, xe, le, Te, grab); clean14 = torch.cat(clean14)
        r_ = torch.arange(len(Te))
        gap = lambda lg: (lg[r_, Te] - lg[r_, Qe]).numpy()  # noqa: E731
        g0 = gap(lg0)
        def brake_vals(hooks_fn):
            vals = []
            def f(hk, sl, B):
                hooks_fn(hk, sl, B); tt = t1e[sl].to(DEV); r = torch.arange(B, device=DEV)
                hk.add(mod14, lambda m, i, o: vals.append(o.reshape(B, 64, -1)[r, tt][:, brake].sum(1).float().cpu()))
            run(model, xe, le, Te, f); return torch.cat(vals)
        bz = brake_vals(lambda hk, sl, B: None)
        for name, ks in (("relay t1->t3", {lh: t3e for lh in top_heads}), ("control: other key", ctrl_keys)):
            lg1 = run(model, xe, le, Te, cut(ks)); lg2 = run(model, xe, le, Te, cut(ks, patch_brake=clean14))
            b1 = brake_vals(cut(ks))
            d_gap = (gap(lg1) - g0).mean(); d_gap_patched = (gap(lg2) - g0).mean()
            rows.append({"net": net, "part": "lookahead", "set": name, "heads": str(top_heads), "n": len(Te),
                         "d_gap": d_gap, "d_gap_brake_patched": d_gap_patched,
                         "share_through_brake": 1 - d_gap_patched / d_gap if abs(d_gap) > 1e-6 else np.nan,
                         "brake_t1_rel_change": (b1.mean() / bz.mean() - 1).item(),
                         "T_top1_before": (lg0.argmax(1) == Te).float().mean().item(),
                         "T_top1_after": (lg1.argmax(1) == Te).float().mean().item()})
            print(rows[-1], flush=True)
        del model; torch.cuda.empty_cache()
        print(f"{net}: {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(RES / "d6_5_mech.csv", index=False)
    pd.DataFrame(heads).to_csv(RES / "d6_5_heads.csv", index=False)
    print(f"done {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
