"""Experiment 12: what do the FFN13 brake-driver neurons detect?

Exps 10-11 found ~10 FFN13 neurons at t1 (first-PV target square) that drive the FFN14 brake, and that
the split "support T" vs "drive the brake" first appears there. Here we describe them behaviourally:

  1. record the 10 drivers (and 10 pure T-supporters for contrast) at all 64 squares on A eval, C eval
     (Exp 7 filter) and 6,000 CCRL positions (D_means + D);
  2. label every (position, square) with side-to-move-relative chess features (occupant, attackers of
     each side, legal moves landing there and whether they capture / check, king distances, ...);
  3. per neuron: where it fires in puzzles (t1 / Tfrom / t3 / king squares / other), a shallow decision
     tree + linear fit on CCRL squares (R^2 on held-out half), and the feature profile of its top
     activations;
  4. at t1 in puzzles: relate driver activation to properties of T itself (piece, capture, check,
     landing square defended by the opponent, face-value material loss);
  5. how the drivers group: activation correlations and dense1 input-weight cosines.

Activations are post-squared-ReLU (SQR13), i.e. what dense2 reads.
Outputs results/exp12_*.csv ; log in results/logs/exp12.log.
"""
import argparse
import time

import chess
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor, export_text

from common import LLL, RESULTS, inner, load_model
import run_exp7 as e7
from run_exp3 import ccrl_boards

SQR13 = "encoder13/ffn/dense1/sqrrelu/sqr"
DRIVERS = [259, 319, 696, 888, 953, 1017, 760, 881, 604, 780]
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 20}
PNAME = {0: "-", 1: "P", 2: "N", 3: "B", 4: "R", 5: "Q", 6: "K"}


def pick_supporters(k=10):
    """Top direct T-supporters at t1 in A (Exp 10) that are not among the top-30 brake drivers."""
    df = pd.read_csv(RESULTS / "exp10_ffn13_neurons.csv")
    drv30 = set(df.sort_values("A_brake", ascending=False).neuron[:30])
    s = df[~df.neuron.isin(drv30)].sort_values("A_support", ascending=False)
    return s.neuron[:k].astype(int).tolist()


def puzzle_boards(g, src):
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    out, T = [], []
    for pid in g["ids"]:
        b = e7.LeelaBoard.from_pgn(hist[pid])
        mv = src.Moves[pid].split(" ")
        b.push_uci(mv[0])
        out.append(b)
        T.append(mv[1])
    return out, T


def square_features(lb):
    """(64, F) features per token for one LeelaBoard, from the side to move's point of view."""
    b = lb.pc_board
    us, them = b.turn, not b.turn
    ok, ek = b.king(us), b.king(them)
    moves_to = {}
    for m in b.legal_moves:
        d = moves_to.setdefault(m.to_square, [0, 0, 0, 99])
        d[0] += 1
        d[1] |= b.is_capture(m)
        d[2] |= b.gives_check(m)
        p = b.piece_at(m.from_square)
        d[3] = min(d[3], VAL[p.piece_type])
    rows = []
    for t in range(64):
        sq = chess.parse_square(lb.idx2sq(t))
        p = b.piece_at(sq)
        au, at = b.attackers(us, sq), b.attackers(them, sq)
        mu = min((VAL[b.piece_at(s).piece_type] for s in au), default=0)
        mt = min((VAL[b.piece_at(s).piece_type] for s in at), default=0)
        mv = moves_to.get(sq, [0, 0, 0, 0])
        rr = chess.square_rank(sq) if us == chess.WHITE else 7 - chess.square_rank(sq)
        rows.append([
            0 if p is None else (p.piece_type if p.color == us else -p.piece_type),
            len(au), len(at), mu, mt,
            chess.square_distance(sq, ek), chess.square_distance(sq, ok),
            mv[0], mv[1], mv[2], mv[3], rr,
            int(bool(b.attackers(them, sq)) and bool(mv[0])),  # we can move there and they control it
        ])
    return rows


FEAT = ["occ", "att_us", "att_them", "min_att_us", "min_att_them", "dist_ek", "dist_ok",
        "n_moves_to", "capture_to", "check_to", "min_mover_val", "rel_rank", "contested_target"]


def feature_table(boards):
    return np.asarray([square_features(b) for b in boards], dtype=np.float32)  # (N,64,F)


def design(F):
    """Expand to a model matrix: one-hot occupant + the numeric features."""
    occ = F[:, 0].astype(int)
    oh = np.stack([(occ == v) for v in range(-6, 7) if v != 0], 1).astype(np.float32)
    names = [f"occ_{'own' if v > 0 else 'opp'}{PNAME[abs(v)]}" for v in range(-6, 7) if v != 0]
    return np.concatenate([oh, F[:, 1:]], 1), names + FEAT[1:]


@torch.no_grad()
def record(model, x, neurons, bs):
    mod = getattr(inner(model), SQR13)
    dev = model._model.device
    idx = torch.tensor(neurons, device=dev)
    out = []

    def keep(mm, i, o):
        out.append(o.reshape(-1, 64, o.shape[-1])[..., idx].float().cpu())
    h = mod.register_forward_hook(keep)
    try:
        for s in range(0, len(x), bs):
            model._model(x[s:s + bs].to(dev, torch.float32))
    finally:
        h.remove()
    return torch.cat(out).numpy()  # (N,64,K)


def move_features(lb, uci):
    b = lb.pc_board
    m = chess.Move.from_uci(uci)
    if m not in b.legal_moves:  # knight-promotion convention etc.
        m = next(mm for mm in b.legal_moves if mm.uci().startswith(uci[:4]))
    p = b.piece_at(m.from_square)
    cap = b.piece_at(m.to_square)
    capv = VAL[cap.piece_type] if cap else (1 if b.is_en_passant(m) else 0)
    b2 = b.copy()
    b2.push(m)
    them_att = len(b2.attackers(b2.turn, m.to_square))   # opponent (now to move) attacks the landing square
    us_def = len(b2.attackers(not b2.turn, m.to_square))
    return {"T_piece": PNAME[p.piece_type], "T_val": VAL[p.piece_type], "T_capture": int(capv > 0),
            "T_cap_val": capv, "T_check": int(b.gives_check(m)), "T_promo": int(m.promotion is not None),
            "T_land_attacked": int(them_att > 0), "T_land_defended": int(us_def > 0),
            "T_face_loss": int(them_att > 0 and VAL[p.piece_type] > capv),   # piece can be taken for less
            "T_dist_ek": chess.square_distance(m.to_square, b.king(not b.turn))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    t00 = time.time()
    model = load_model(args.device)
    sup = pick_supporters()
    NEUR = DRIVERS + sup
    print("drivers:", DRIVERS, "\nsupporters (contrast):", sup, flush=True)

    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    split = ex2["split"]
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")

    # ---- puzzles
    P = {}
    for gname, src in [("A", fp), ("C", sp)]:
        g = e7.prepare(gname, split, src)
        bds, T = puzzle_boards(g, src)
        act = record(model, g["x"], NEUR, args.bs)
        F = feature_table(bds)
        tf = np.array([b.sq2idx(t[:2]) for b, t in zip(bds, T)])
        ekt = np.array([b.sq2idx(chess.square_name(b.pc_board.king(not b.turn))) for b in bds])
        mf = pd.DataFrame([move_features(b, t) for b, t in zip(bds, T)])
        P[gname] = dict(act=act, F=F, t1=g["t1"].numpy(), t3=g["t3"].numpy(), tf=tf, ek=ekt, mf=mf,
                        ids=g["ids"])
        print(f"[{gname}] n={len(bds)} recorded + features ({time.time() - t00:.0f}s)", flush=True)

    # ---- CCRL
    boards, x, _ = ccrl_boards(model)
    actD = record(model, x, NEUR, args.bs)
    FD = feature_table(boards)
    print(f"[CCRL] n={len(boards)} ({time.time() - t00:.0f}s)", flush=True)

    # 1. where they fire in puzzles, by square role
    rows = []
    for gname, d in P.items():
        N = len(d["t1"])
        r = np.arange(N)
        roles = {"t1": d["t1"], "Tfrom": d["tf"], "t3": d["t3"], "opp_king": d["ek"]}
        other = np.ones((N, 64), bool)
        for v in roles.values():
            other[r, v] = False
        for k, n in enumerate(NEUR):
            a = d["act"][..., k]
            row = {"group": gname, "neuron": n, "role": "driver" if n in DRIVERS else "supporter"}
            for rn, v in roles.items():
                row[rn] = a[r, v].mean()
            row["other"] = a[other].mean()
            row["t1_rank"] = (a > a[r, d["t1"]][:, None]).sum(1).mean()   # 0 = t1 is its top square
            rows.append(row)
    for k, n in enumerate(NEUR):
        rows.append({"group": "CCRL", "neuron": n, "role": "driver" if n in DRIVERS else "supporter",
                     "other": actD[..., k].mean()})
    roles_df = pd.DataFrame(rows)
    roles_df.to_csv(RESULTS / "exp12_roles.csv", index=False)
    print("\n== mean activation by square role ==")
    print(roles_df.round(3).to_string(index=False), flush=True)

    # 2. CCRL square-level fits (fit on first half of positions, R^2 on second half)
    X, names = design(FD.reshape(-1, FD.shape[-1]))
    half = (len(boards) // 2) * 64
    fits, trees = [], {}
    for k, n in enumerate(NEUR):
        y = actD[..., k].reshape(-1)
        tr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200).fit(X[:half], y[:half])
        lin = Ridge(alpha=1.0).fit(X[:half], y[:half])
        tr5 = DecisionTreeRegressor(max_depth=6, min_samples_leaf=100).fit(X[:half], y[:half])
        fits.append({"neuron": n, "role": "driver" if n in DRIVERS else "supporter",
                     "mean": y.mean(), "frac_active": (y > 0).mean(),
                     "R2_tree3": tr.score(X[half:], y[half:]), "R2_tree6": tr5.score(X[half:], y[half:]),
                     "R2_linear": lin.score(X[half:], y[half:]),
                     "top_features": ", ".join(names[i] for i in np.argsort(-tr5.feature_importances_)[:4])})
        trees[n] = export_text(tr, feature_names=names, decimals=2)
    fits_df = pd.DataFrame(fits)
    fits_df.to_csv(RESULTS / "exp12_fits.csv", index=False)
    print("\n== CCRL square-level fits (held-out R^2) ==")
    print(fits_df.round(3).to_string(index=False))
    with open(RESULTS / "exp12_trees.txt", "w") as fh:
        for n, t in trees.items():
            fh.write(f"### neuron {n} ({'driver' if n in DRIVERS else 'supporter'})\n{t}\n")
    for n in DRIVERS:
        print(f"\n-- tree for driver {n} --\n{trees[n]}", flush=True)

    # 3. top activations (CCRL + puzzles pooled): feature profile vs all squares
    allF = np.concatenate([FD.reshape(-1, FD.shape[-1])] + [d["F"].reshape(-1, FD.shape[-1]) for d in P.values()])
    allA = np.concatenate([actD.reshape(-1, len(NEUR))] + [d["act"].reshape(-1, len(NEUR)) for d in P.values()])
    Xall, _ = design(allF)
    prof = {"all_squares": Xall.mean(0)}
    for k, n in enumerate(NEUR):
        top = np.argsort(-allA[:, k])[:500]
        prof[f"top500_{n}"] = Xall[top].mean(0)
    prof_df = pd.DataFrame(prof, index=names)
    prof_df.to_csv(RESULTS / "exp12_top_profiles.csv")
    print("\n== feature means: all squares vs each driver's top-500 squares ==")
    print(prof_df[["all_squares"] + [f"top500_{n}" for n in DRIVERS]].round(2).to_string())

    # example positions for the strongest CCRL activations
    ex = []
    for k, n in enumerate(DRIVERS):
        a = actD[..., k]
        for flat in np.argsort(-a.reshape(-1))[:8]:
            i, t = divmod(int(flat), 64)
            ex.append({"neuron": n, "act": a[i, t], "fen": boards[i].pc_board.fen(), "square": boards[i].idx2sq(t)})
    pd.DataFrame(ex).to_csv(RESULTS / "exp12_examples.csv", index=False)

    # 4. at t1: drivers vs properties of T
    t1rows = []
    for gname, d in P.items():
        r = np.arange(len(d["t1"]))
        df = d["mf"].copy()
        df["group"] = gname
        df["id"] = d["ids"]
        for k, n in enumerate(NEUR):
            df[f"a{n}"] = d["act"][r, d["t1"], k]
        df["drivers_sum"] = d["act"][r, d["t1"], :len(DRIVERS)].sum(1)
        df["supporters_sum"] = d["act"][r, d["t1"], len(DRIVERS):].sum(1)
        t1rows.append(df)
    t1 = pd.concat(t1rows, ignore_index=True)
    t1.to_csv(RESULTS / "exp12_t1.csv", index=False)
    print("\n== at t1: mean activation by property of T (A and C pooled; n in brackets) ==")
    cols = ["drivers_sum", "supporters_sum"] + [f"a{n}" for n in DRIVERS]
    for f in ["T_piece", "T_capture", "T_check", "T_land_attacked", "T_face_loss", "T_land_defended",
              "T_promo", "group"]:
        tab = t1.groupby(f)[cols].mean()
        tab.insert(0, "n", t1.groupby(f).size())
        print(f"\n-- {f} --\n{tab.round(2).to_string()}")
    tab = t1.groupby(["group", "T_face_loss"])[["drivers_sum", "supporters_sum"]].agg(["mean", "size"])
    print(f"\n-- group x face_loss --\n{tab.round(2).to_string()}", flush=True)
    num = ["T_val", "T_cap_val", "T_capture", "T_check", "T_land_attacked", "T_land_defended",
           "T_face_loss", "T_dist_ek"]
    cor = pd.DataFrame({c: [t1[c].corr(t1[f], method="spearman") for f in num] for c in cols}, index=num)
    cor.to_csv(RESULTS / "exp12_t1_corr.csv")
    print(f"\n-- spearman, T property vs activation at t1 --\n{cor.round(2).to_string()}")

    # 5. how drivers group
    cc = np.corrcoef(actD.reshape(-1, len(NEUR))[:, :len(DRIVERS)].T)
    m = inner(model)
    W = None
    for nm, p in m.named_parameters():
        if "encoder13" in nm and "dense1" in nm and p.ndim == 2 and 1024 in p.shape:
            W = p.detach().float().cpu()
            W = W if W.shape[0] == 1024 else W.T
            print("\ndense1 weight:", nm, tuple(p.shape))
    out = pd.DataFrame(cc, index=DRIVERS, columns=DRIVERS)
    out.to_csv(RESULTS / "exp12_driver_corr.csv")
    print("\n== activation correlation between drivers (CCRL squares) ==")
    print(out.round(2).to_string())
    if W is not None:
        Wn = torch.nn.functional.normalize(W[NEUR], dim=1)
        cs = (Wn @ Wn.T).numpy()
        cs_df = pd.DataFrame(cs, index=NEUR, columns=NEUR)
        cs_df.to_csv(RESULTS / "exp12_weight_cos.csv")
        print("\n== dense1 input-weight cosine (drivers then supporters) ==")
        print(cs_df.round(2).to_string())
        rnd = torch.nn.functional.normalize(W, dim=1)
        allc = (rnd @ rnd.T).numpy()[np.triu_indices(1024, 1)]
        print(f"baseline |cos| over all neuron pairs: mean {np.abs(allc).mean():.3f}, 99th pct {np.quantile(np.abs(allc), .99):.3f}")
    print(f"\ndone in {(time.time() - t00) / 60:.1f} min")


if __name__ == "__main__":
    main()
