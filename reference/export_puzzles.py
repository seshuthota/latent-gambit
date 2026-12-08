"""Export puzzles (with game history) for the web app: web/public/data/puzzles.json.
Each entry: id, set, rating, themes, start_fen, history (UCI from start_fen up to the puzzle
position, incl. the opponent's setup move), solution (player's PV, UCI)."""
import json, random, sys
from pathlib import Path
import chess, chess.pgn, io
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LLL = ROOT / "leela-logit-lens"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60

hist = pd.read_csv(LLL / "data" / "puzzle_histories.csv", usecols=["PuzzleId", "PGN"]).set_index("PuzzleId")["PGN"]
out = []
rng = random.Random(0)
for name, featured in [("forgotten", ["ANklq"]), ("solved", ["62FeU"])]:
    df = pd.read_pickle(LLL / f"{name}_puzzles_without_corruptions.pkl")
    ids = featured + rng.sample([i for i in df["PuzzleId"] if i not in featured and i in hist.index], N)
    for pid in ids:
        row = df[df["PuzzleId"] == pid].iloc[0]
        moves = row["Moves"].split()
        pgn = hist.get(pid)
        if isinstance(pgn, str):
            game = chess.pgn.read_game(io.StringIO(pgn))
            start, history = chess.STARTING_FEN, [m.uci() for m in game.mainline_moves()]
        else:
            start, history = row["FEN"], []
        b = chess.Board(start)
        for m in history:
            b.push_uci(m)
        if not history:
            pass
        elif b.fen() != row["FEN"]:
            continue  # history does not lead to the puzzle position; skip
        out.append({"id": pid, "set": name, "rating": int(row["Rating"]), "themes": row["Themes"],
                    "start_fen": start, "history": history + [moves[0]], "solution": moves[1:]})
(ROOT / "web" / "public" / "data" / "puzzles.json").write_text(json.dumps(out))
print(len(out), "puzzles", sum(p["set"] == "forgotten" for p in out), "forgotten")
