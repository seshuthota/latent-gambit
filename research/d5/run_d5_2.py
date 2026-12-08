"""D5.2: map of blind spots: where does each head win when policy (P) and value (V, value-best of top-5)
disagree?

Tags per disagreement: move type of P and of V (capture, check, sacrifice [Exp 31 definition], promotion,
castling, pawn push, quiet), phase by non-pawn material (opening >= 2x(R+B+N+Q) start-ish, middlegame,
endgame), king safety (opponent pieces attacking the mover's king zone), material imbalance, source.
Table per category: n, disagreement rate, value-win / policy-win / tie shares, mean |cp at stake|.
Classifier (non-tie disagreements, 5-fold CV grouped by nothing; GBT and logistic): "value right" from the
tags; reports CV AUC and the top features.
Outputs results/d5_2_table.csv, d5_2_classifier.csv, d5_2_tags.pkl
"""
import random
import chess
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import d5_common as C

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def move_type(b, uci):
    m = chess.Move.from_uci(uci); p = b.piece_at(m.from_square)
    if b.is_castling(m): return "castling"
    if m.promotion: return "promotion"
    us, them = b.turn, not b.turn
    if p.piece_type in (chess.ROOK, chess.QUEEN) and (b.is_capture(m) or b.gives_check(m)) and b.is_attacked_by(them, m.to_square):
        b2 = b.copy(stack=False); b2.push(m)
        if len(b2.attackers(us, m.to_square)) == 0:
            return "sacrifice"
    if b.gives_check(m): return "check"
    if b.is_capture(m): return "capture"
    if p.piece_type == chess.PAWN: return "pawn_push"
    return "quiet"


def tags(fen, P, V):
    b = chess.Board(fen); us, them = b.turn, not b.turn
    npm = sum(VAL[p.piece_type] for p in b.piece_map().values() if p.piece_type not in (chess.PAWN, chess.KING))
    phase = "opening" if npm >= 56 else "middlegame" if npm >= 26 else "endgame"
    k = b.king(us)
    zone = [s for s in chess.SQUARES if chess.square_distance(s, k) <= 1] if k is not None else []
    kd = sum(len(b.attackers(them, s)) for s in zone)
    mat = sum((1 if p.color == us else -1) * VAL[p.piece_type] for p in b.piece_map().values())
    return {"type_P": move_type(b, P), "type_V": move_type(b, V), "phase": phase, "king_danger": kd,
            "king_danger_bin": "0" if kd == 0 else "1-2" if kd <= 2 else "3+",
            "mat_imb": mat, "mat_bin": "behind" if mat <= -2 else "ahead" if mat >= 2 else "level", "npm": npm,
            "n_legal": b.legal_moves.count(), "in_check": int(b.is_check())}


def main():
    df = pd.read_pickle(C.RES / "d5_census.pkl")
    T = pd.DataFrame([tags(r.fen, r.P, r.V) for r in df.itertuples()], index=df.index)
    df = df.join(T); df.to_pickle(C.RES / "d5_2_tags.pkl")
    rows = []
    for col in ("src", "type_P", "type_V", "phase", "king_danger_bin", "mat_bin"):
        for val, g in df.groupby(col):
            d = g[g.disagree == 1]
            if len(g) < 50: continue
            nt = d[d.winner != "tie"]
            rows.append({"factor": col, "level": val, "n": len(g), "disagree_rate": g.disagree.mean(), "n_disagree": len(d),
                         "value_wins": (d.winner == "value").mean() if len(d) else np.nan,
                         "policy_wins": (d.winner == "policy").mean() if len(d) else np.nan,
                         "tie": (d.winner == "tie").mean() if len(d) else np.nan,
                         "value_share_of_decided": (nt.winner == "value").mean() if len(nt) else np.nan,
                         "mean_abs_cp_stake": d.cp_stake.abs().clip(upper=1000).mean() if len(d) else np.nan,
                         "net_cp_value_minus_policy": d.cp_stake.clip(-1000, 1000).mean() if len(d) else np.nan})
    Tb = pd.DataFrame(rows); Tb.to_csv(C.RES / "d5_2_table.csv", index=False)
    print(Tb.round(3).to_string(index=False))
    # per source x type_P cross table (headline)
    d = df[df.disagree == 1]
    ct = d[d.winner != "tie"].groupby(["src", "type_P"]).winner.apply(lambda w: (w == "value").mean()).unstack()
    print("\nshare of decided disagreements won by value, by source x type of P:\n", ct.round(2).to_string())
    # classifier
    nt = d[d.winner != "tie"].copy(); y = (nt.winner == "value").astype(int).values
    X = pd.get_dummies(nt[["src", "type_P", "type_V", "phase"]]).astype(float)
    X = X.join(nt[["king_danger", "mat_imb", "npm", "n_legal", "in_check"]].astype(float))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    out = []
    for name, m in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))),
                    ("gbt", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0))):
        p = cross_val_predict(m, X.values, y, cv=cv, method="predict_proba")[:, 1]
        out.append({"model": name, "n": len(y), "base_rate_value": y.mean(), "cv_auc": roc_auc_score(y, p)})
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X.values, y)
    coefs = pd.Series(lr[-1].coef_[0], index=X.columns).sort_values()
    out = pd.DataFrame(out); out.to_csv(C.RES / "d5_2_classifier.csv", index=False)
    coefs.to_csv(C.RES / "d5_2_coefs.csv")
    print(out.round(3).to_string(index=False)); print(coefs.round(3).to_string())


if __name__ == "__main__":
    main()
