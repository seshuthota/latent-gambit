"""Experiment 6: what makes the override neurons fire?

Positions: CCRL 6,000 (never used to choose neurons) + forgotten A eval half + solved C eval half.
Neuron signal: activations of the top-30 override neurons (Exp 2 ranking) at the root, summed over
squares; "override index" = mean of the 30 per-neuron z-scores (z over CCRL).

Features (all from the side to move's view, larger = more of the named thing):
  Stockfish 8 static terms (authors' modified SF8 `eval`, phased): opponent threats, own threats,
  danger to own king, danger to opponent king, mobility, material, space, total eval.
  Board features (python-chess): in check, checks available, captures available, own pieces attacked
  (and attacked & undefended), opponent pieces attacked, attackers on own / opponent king zone,
  material balance.
Analyses
  1. Spearman correlation of the override index (and each top-10 neuron) with every feature, in CCRL
     and within the puzzles.
  2. Standardized OLS of the override index on all features (CCRL): which features carry unique signal.
  3. Where on the board the top-10 neurons fire: enrichment of activation mass on square categories.
"""
import chess
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from common import LLL, RESULTS, inner, load_group, load_model
from leela_interp import LeelaBoard
from leela_logit_lens.tools.concept_spec import convert_to_mine_opponent_perspective, extract_concept_values
from leela_logit_lens.tools.evaluate_concepts import StockfishEvaluator
from run_exp2 import SQR, subset
from run_exp3 import ccrl_boards
from run_exp4 import to_uci

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


class FastSF8:
    """Same `eval` output as the authors' StockfishEvaluator, read without its 10 ms sleep per blank line.
    Static eval only (no search), so no ucinewgame/isready round-trips are needed between positions."""
    def __init__(self, path):
        import subprocess
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.p.stdin.write("uci\nisready\n")
        while "readyok" not in self.p.stdout.readline():
            pass

    def evaluate_position(self, fen):
        self.p.stdin.write(f"position fen {fen}\neval\n")
        out = {}
        for line in self.p.stdout:
            line = line.strip()
            if line == "EVAL_END":
                return out
            if "=" in line:
                k, v = line.split("=", 1)
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    out[k.strip()] = v.strip()
        raise RuntimeError("stockfish 8 closed")

    def close(self):
        self.p.stdin.write("quit\n")
        self.p.wait()


def sf8_features(fens, white_to_move):
    sf = FastSF8(str(LLL / "stockfish-8-linux/src/stockfish"))
    ref = StockfishEvaluator(str(LLL / "stockfish-8-linux/src/stockfish"))
    for fen in fens[:20]:  # parity with the authors' wrapper
        assert sf.evaluate_position(fen) == ref.evaluate_position(fen), fen
    ref.close()
    rows = []
    for fen, wtm in zip(fens, white_to_move):
        c = convert_to_mine_opponent_perspective(extract_concept_values(sf.evaluate_position(fen)), wtm)
        rows.append({
            "sf_opp_threats": -c["threats_opponent_ph"],      # opponent's threat bonus
            "sf_own_threats": c["threats_mine_ph"],
            "sf_own_king_danger": -c["king_safety_mine_ph"],   # SF8 king safety is negative under attack
            "sf_opp_king_danger": c["king_safety_opponent_ph"],  # = -(opponent's king safety score)
            "sf_own_mobility": c["mobility_mine_ph"], "sf_opp_mobility": -c["mobility_opponent_ph"],
            "sf_material": c["material_t_ph"], "sf_space": c["space_t_ph"], "sf_total": c["total_eval"],
        })
    sf.close()
    return pd.DataFrame(rows)


def zone(sq):
    return chess.SquareSet(chess.BB_KING_ATTACKS[sq]) | chess.SquareSet.from_square(sq)


def board_features(b: chess.Board):
    us, them = b.turn, not b.turn
    moves = list(b.legal_moves)
    own_att = [s for s in chess.SquareSet(b.occupied_co[us]) if b.is_attacked_by(them, s) and b.piece_type_at(s) != chess.KING]
    own_hang = [s for s in own_att if not b.is_attacked_by(us, s)]
    opp_att = [s for s in chess.SquareSet(b.occupied_co[them]) if b.is_attacked_by(us, s) and b.piece_type_at(s) != chess.KING]
    ok, tk = b.king(us), b.king(them)
    mat = sum(VAL[p.piece_type] * (1 if p.color == us else -1) for p in b.piece_map().values())
    return {
        "in_check": int(b.is_check()),
        "checks_available": sum(b.gives_check(m) for m in moves),
        "captures_available": sum(b.is_capture(m) for m in moves),
        "own_attacked_value": sum(VAL[b.piece_type_at(s)] for s in own_att),
        "own_hanging_value": sum(VAL[b.piece_type_at(s)] for s in own_hang),
        "opp_attacked_value": sum(VAL[b.piece_type_at(s)] for s in opp_att),
        "own_king_zone_attacks": sum(len(b.attackers(them, s)) for s in zone(ok)),
        "opp_king_zone_attacks": sum(len(b.attackers(us, s)) for s in zone(tk)),
        "material_balance": mat,
    }


@torch.no_grad()
def activations(model, x, neurons):
    mod, out, rec = getattr(inner(model), SQR), [], {}
    h = mod.register_forward_hook(lambda m, i, o: rec.__setitem__("a", o))
    for s in range(0, len(x), 256):
        model._model(x[s:s + 256].to(model._model.device, torch.float32))
        out.append(rec["a"].reshape(-1, 64, 1024)[:, :, neurons].float().cpu())
    h.remove()
    return torch.cat(out)  # (N, 64 tokens, k)


def square_categories(lb: LeelaBoard, T=None, Q=None):
    """token index -> category flags, using the token->square map of this board."""
    b = lb.pc_board
    us, them = b.turn, not b.turn
    sq_of = [chess.parse_square(lb.idx2sq(i)) for i in range(64)]
    ok, tk = b.king(us), b.king(them)
    cats = {
        "own_king_zone": [s in zone(ok) for s in sq_of],
        "opp_king_zone": [s in zone(tk) for s in sq_of],
        "own_piece_attacked": [b.color_at(s) == us and b.is_attacked_by(them, s) for s in sq_of],
        "opp_piece_attacked": [b.color_at(s) == them and b.is_attacked_by(us, s) for s in sq_of],
        "own_piece": [b.color_at(s) == us for s in sq_of],
        "opp_piece": [b.color_at(s) == them for s in sq_of],
        "empty": [b.piece_at(s) is None for s in sq_of],
    }
    for name, mv in (("T_from", T and T[:2]), ("T_to", T and T[2:4]), ("Q_from", Q and Q[:2]), ("Q_to", Q and Q[2:4])):
        if mv:
            cats[name] = [s == chess.parse_square(mv) for s in sq_of]
    return {k: np.array(v) for k, v in cats.items()}


def main():
    model = load_model()
    ex2 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)
    top30, split = ex2["rank_A"][:30].tolist(), ex2["split"]

    # ---- positions ----
    ccrl, xD, _ = ccrl_boards(model)
    fp = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    sp = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl").set_index("PuzzleId")
    hist = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"]
    puz = {}
    for gname, src in (("A", fp), ("C", sp)):
        g = subset(load_group(gname), split[gname][1])
        bs = []
        for pid in g["ids"]:
            b = LeelaBoard.from_pgn(hist[pid])
            b.push_uci(src.Moves[pid].split(" ")[0])
            bs.append(b)
        T = [src.Moves[pid].split(" ")[1] for pid in g["ids"]]
        Q = [to_uci(b, q) for b, q in zip(bs, g["Q"])]
        puz[gname] = (bs, g["x"], T, Q)

    sets = {"CCRL": (ccrl, xD, None, None), "A": puz["A"], "C": puz["C"]}
    feats, acts = {}, {}
    for name, (bs, x, T, Q) in sets.items():
        fens = [b.fen() for b in bs]
        wtm = [b.pc_board.turn for b in bs]
        f = pd.concat([sf8_features(fens, wtm), pd.DataFrame([board_features(chess.Board(fn)) for fn in fens])], axis=1)
        feats[name] = f
        acts[name] = activations(model, x, top30)
        print(f"{name}: {len(bs)} positions, features done", flush=True)

    # override index: z-score each neuron's square-summed activation using CCRL stats
    tot = {n: a.sum(1) for n, a in acts.items()}  # (N, 30)
    mu, sd = tot["CCRL"].mean(0), tot["CCRL"].std(0)
    idx = {n: ((t - mu) / sd).mean(1).numpy() for n, t in tot.items()}

    # ---- 1. correlations ----
    fcols = list(feats["CCRL"].columns)
    rows = []
    for n in sets:
        for c in fcols:
            r, _ = spearmanr(idx[n], feats[n][c])
            rows.append({"set": n, "feature": c, "rho_override_index": r})
    for n in ("A", "C"):  # puzzles pooled too
        pass
    pooled_idx = np.concatenate([idx["A"], idx["C"]])
    pooled_f = pd.concat([feats["A"], feats["C"]], ignore_index=True)
    for c in fcols:
        rows.append({"set": "A+C", "feature": c, "rho_override_index": spearmanr(pooled_idx, pooled_f[c])[0]})
    corr = pd.DataFrame(rows).pivot(index="feature", columns="set", values="rho_override_index")
    corr = corr[["CCRL", "A+C", "A", "C"]].sort_values("CCRL", key=abs, ascending=False)
    corr.to_csv(RESULTS / "exp6_correlations.csv")

    per_neuron = pd.DataFrame({f"n{top30[i]}": [spearmanr(tot["CCRL"][:, i], feats["CCRL"][c])[0] for c in fcols]
                               for i in range(10)}, index=fcols)
    per_neuron.to_csv(RESULTS / "exp6_per_neuron_ccrl.csv")

    # ---- 2. OLS on CCRL ----
    F = feats["CCRL"][fcols].astype(float)
    Z = ((F - F.mean()) / F.std().replace(0, 1)).values
    y = (idx["CCRL"] - idx["CCRL"].mean()) / idx["CCRL"].std()
    X = np.c_[np.ones(len(Z)), Z]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - ((y - X @ beta) ** 2).sum() / (y ** 2).sum()
    ols = pd.Series(beta[1:], index=fcols).sort_values(key=abs, ascending=False)
    ols.to_csv(RESULTS / "exp6_ols_ccrl.csv")

    # ---- 3. where on the board (top-10 neurons) ----
    enr_rows = []
    for n, (bs, x, T, Q) in sets.items():
        a = acts[n][:, :, :10]  # (N, 64, 10)
        mass = a / a.sum(1, keepdim=True).clamp(min=1e-9)  # share of each neuron's activation per square
        cats_all = [square_categories(b, T and T[i], Q and Q[i]) for i, b in enumerate(bs)]
        for cat in cats_all[0]:
            m = torch.tensor(np.stack([c[cat] for c in cats_all]), dtype=torch.float32)  # (N, 64)
            share_sq = m.mean(1)  # fraction of squares in category
            ok = share_sq > 0
            got = (mass * m[:, :, None]).sum(1)[ok]  # (N_ok, 10) activation share in category
            base = share_sq[ok][:, None]
            enr_rows.append({"set": n, "category": cat, "squares_frac": share_sq[ok].mean().item(),
                             **{f"n{top30[i]}": (got[:, i].mean() / base.mean()).item() for i in range(10)}})
    enr = pd.DataFrame(enr_rows)
    enr.to_csv(RESULTS / "exp6_square_enrichment.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n1. Spearman rho, override index vs feature\n", corr.round(3).to_string())
    print(f"\n2. OLS on CCRL (standardized), R^2 = {r2:.3f}\n", ols.round(3).to_string())
    print("\n   per-neuron rho on CCRL (top-10 neurons)\n", per_neuron.round(2).to_string())
    print("\n3. activation enrichment by square category (1 = proportional to area)\n", enr.round(2).to_string(index=False))
    print("\nmean override index: CCRL 0 by construction; A", round(idx['A'].mean(), 3), " C", round(idx['C'].mean(), 3))


if __name__ == "__main__":
    main()
