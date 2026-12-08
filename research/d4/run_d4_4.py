"""D4.4: forming order of the FFN13 driver population vs the FFN14 brake, on early / middle / late
run-1 checkpoints (and the t82-swa-7464000 reference).

Exp 10 used mean-replacement attribution of the T-vs-Q gap; here a compact gradient version that needs
no D1-specific unit lists, per checkpoint (its own D4.1 brake = top-30 FFN14 units, its own A1/C1):
  brake readout B = sum of the 30 brake activations at t1 (T's target token)
  drive_j   = mean over A1 of a13_j(t1) * dB/da13_j(t1)          (FFN13 unit j drives the brake)
  support_j = mean over A1 of a13_j(t1) * d gap_off / d a13_j(t1) (direct support of T with the brake
              zeroed on all squares; gap = logit T - logit Q)
Reported: driver concentration (top-10 share of positive drive), drive/support overlap (are the top
drivers also supporters?), the drivers' square-category profile on 1,000 CCRL positions (mean z on
'sac' / 'cap' / 'quiet' / 'none' squares, Exp 30 categories), the brake's own trigger profile, and
the size of the brake effect (from D4.1). "Before/after" = which of the two shows its sacrifice-specific
profile at the earlier checkpoint.
Outputs results/d4_4_summary.csv, results/d4_4_units.csv
"""
import random, time
import numpy as np
import pandas as pd
import torch

import d4_common as C
from d4_common import E
from leela_interp import LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions
from run_d4_1 import nets, RES

DEV = "cuda"
PICK = ["run1_811972", "run1_819811", "run1_826344", "t82-swa-7464000"]


def main():
    t00 = time.time()
    pool = pd.concat([pd.read_pickle(E.LLL / "forgotten_puzzles_without_corruptions.pkl"),
                      pd.read_pickle(E.LLL / "solved_puzzles_without_corruptions.pkl")])[["PuzzleId", "Moves"]]
    pgn = pd.read_csv(E.LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    pz = pool.sample(n=12000, random_state=0).assign(PGN=lambda d: pgn.loc[d.PuzzleId].values)
    random.seed(7)
    db = sample_unique_positions(str(E.LLL / "data/cclr/test"), total_samples=1000, seed=7)
    cats = np.array([E.sac_categories(b) for b in db])
    summ, units = [], []
    lookup = dict(nets())
    for tag in PICK:
        t0 = time.time()
        rk = torch.load(RES / "exp30" / f"exp30_rank_{tag}.pt", weights_only=False)
        brake = rk["rank"][:30].tolist(); A = rk["A"].tolist()
        boards, T = [], []
        for i in A:
            p = pz.iloc[i]; b = LeelaBoard.from_pgn(p.PGN); mv = p.Moves.split(); b.push_uci(mv[0]); boards.append(b)
            T.append(b.batch_uci2idx([mv[1]])[0])
        T = torch.tensor(T); t1 = torch.tensor([b.sq2idx(b.idx2uci(int(t))[2:4]) for b, t in zip(boards, T)])
        onnx_path = C.convert(lookup[tag], C.NETS / f"{tag}.onnx")
        model, arch, L, mod14, hid = C.load(onnx_path)
        lc = model._model._lc0_model
        h13 = hid.replace("encoder14", "encoder13")
        mod13 = getattr(lc, h13)
        x, legal = E.rows(model, boards)
        full = E.masked(E.logits(model, x), legal)
        top2 = full.topk(2, 1).indices; Q = torch.where(top2[:, 0] == T, top2[:, 1], top2[:, 0])
        drive = torch.zeros(1024); support = torch.zeros(1024)
        bi = torch.as_tensor(brake, device=DEV)
        for s in range(0, len(x), 32):
            B = len(x[s:s + 32]); r = torch.arange(B, device=DEV); tt = t1[s:s + 32].to(DEV)
            for mode in ("drive", "support"):
                store = {}
                def keep(m, i, o):
                    a = o.detach().requires_grad_(True); store["a"] = a; return a
                hs = [mod13.register_forward_hook(keep)]
                if mode == "support":
                    def off(m, i, o):
                        v = o.reshape(B, 64, -1).clone(); v[..., bi] = 0; return v.reshape(o.shape)
                    hs.append(mod14.register_forward_hook(off))
                else:
                    def rec14(m, i, o):
                        store["b"] = o.reshape(B, 64, -1)[r, tt][:, bi].sum(); return o
                    hs.append(mod14.register_forward_hook(rec14))
                with torch.enable_grad():
                    lg = model._model(x[s:s + 32].to(DEV))[0]
                    obj = store["b"] if mode == "drive" else (lg[r, T[s:s + 32].to(DEV)] - lg[r, Q[s:s + 32].to(DEV)]).sum()
                    obj.backward()
                for h in hs: h.remove()
                a = store["a"]; g = (a.grad * a).reshape(B, 64, -1)[r, tt].sum(0).float().cpu()
                if mode == "drive": drive += g
                else: support += g
        drive /= len(x); support /= len(x)
        drv = torch.argsort(drive, descending=True)[:10].tolist()
        sup = torch.argsort(support, descending=True)[:10].tolist()
        posd = drive.clamp(min=0)
        # trigger profiles on CCRL
        xd, _ = E.rows(model, db)
        a13 = E.hidden_acts(model, mod13, xd)[..., drv]; a14 = E.hidden_acts(model, mod14, xd)[..., brake]
        def prof(a):
            mu, sd = a.reshape(-1, a.shape[-1]).mean(0), a.reshape(-1, a.shape[-1]).std(0) + 1e-6
            z = ((a - mu) / sd).mean(-1).numpy()
            return {c: float(z[cats == c].mean()) for c in ("sac", "cap", "quiet", "none")}
        pd_, pb_ = prof(a13), prof(a14)
        info = __import__("json").loads((RES / "exp30" / f"exp30_info_{tag}.json").read_text())
        topk = pd.read_csv(RES / "exp30" / f"exp30_topk_{tag}.csv")
        rec30 = topk[(topk.set == "top") & (topk.k == 30)].A_flip.iloc[0]
        summ.append({"tag": tag, "nA": len(A), "driver_top10_share": (posd[drv].sum() / posd.sum()).item(),
                     "drive_total_pos": posd.sum().item(), "support_top10": support[sup].sum().item(),
                     "driver_support_overlap": len(set(drv) & set(sup)),
                     "drivers_mean_support": support[drv].mean().item(),
                     **{f"drv_z_{k}": v for k, v in pd_.items()}, **{f"brk_z_{k}": v for k, v in pb_.items()},
                     "drv_sac_minus_quiet": pd_["sac"] - pd_["quiet"], "brk_sac_minus_quiet": pb_["sac"] - pb_["quiet"],
                     "brake_A1_recovered_top30": rec30, "brake_gap_all": info["brake_gap_all"]})
        for j in range(1024):
            units.append({"tag": tag, "unit13": j, "drive": drive[j].item(), "support": support[j].item()})
        print(summ[-1], f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        del model; torch.cuda.empty_cache(); onnx_path.unlink(missing_ok=True)
    pd.DataFrame(summ).to_csv(RES / "d4_4_summary.csv", index=False)
    pd.DataFrame(units).to_csv(RES / "d4_4_units.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(f"done {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
