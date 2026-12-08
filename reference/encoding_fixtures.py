"""Encoding fixtures: positions from random games (castling, en passant, promotions,
repetitions) with LeelaBoard's planes and legal-move indices. No model needed."""
import json, random
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from leela_interp import LeelaBoard

rng = random.Random(1)
out_planes, meta = [], []
stats = dict(castle=0, ep=0, promo=0, rep=0, black=0)
SCRIPTED = [
    "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 g1f3",                 # repetitions
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 e1g1 g8f6 d2d3 e8g8",              # O-O both sides
    "d2d4 d7d5 b1c3 b8c6 c1f4 c8f5 d1d2 d8d7 e1c1 e8c8",              # O-O-O both sides
    "e2e4 a7a6 e4e5 d7d5 e5d6 c7c5 a2a3 c5c4 b2b4 c4b3",              # en passant both sides
    "a2a4 b7b5 a4b5 a7a6 b5a6 c8b7 a6b7 b8c6 b7a8n",                 # knight underpromotion
    "h2h4 g7g5 h4g5 h7h5 g5g6 h5h4 g6g7 h4h3 g7h8q h3g2 b1c3 g2h1q",  # promotions both sides
    "e2e4 e7e5 e1e2 e8e7 e2e1 e7e8 e1e2",                              # lost rights + repetition
]
for line in SCRIPTED:
    b = LeelaBoard(); moves = []
    for u in line.split():
        assert u in [x.uci() for x in b.pc_board.legal_moves], (line, u)
        b.push_uci(u); moves.append(u)
        legal_uci = [x.uci() for x in b.pc_board.legal_moves]
        stats["rep"] += int(b.lcz_stack[-1].repetition)
        stats["castle"] += any(b.pc_board.is_castling(x) for x in b.pc_board.legal_moves)
        stats["ep"] += any(b.pc_board.is_en_passant(x) for x in b.pc_board.legal_moves)
        stats["promo"] += any(x.promotion for x in b.pc_board.legal_moves)
        out_planes.append(b.lcz_features().astype(np.uint8).reshape(112, 64))
        meta.append({"moves": list(moves), "legal_uci": legal_uci,
                     "legal_idx": [int(i) for i in b.batch_uci2idx(legal_uci)]})
for game in range(120):
    b = LeelaBoard()
    moves = []
    for ply in range(rng.randint(20, 160)):
        legal = list(b.pc_board.legal_moves)
        if not legal:
            break
        # Bias toward special moves and back-and-forth moves so they show up.
        special = [m for m in legal if b.pc_board.is_castling(m) or b.pc_board.is_en_passant(m) or m.promotion]
        m = rng.choice(special) if special and rng.random() < 0.7 else rng.choice(legal)
        b.push_uci(m.uci()); moves.append(m.uci())
        if rng.random() < 0.08 or ply % 17 == 0:
            legal_uci = [x.uci() for x in b.pc_board.legal_moves]
            if not legal_uci:
                continue
            stats["castle"] += any(b.pc_board.is_castling(x) for x in b.pc_board.legal_moves)
            stats["ep"] += any(b.pc_board.is_en_passant(x) for x in b.pc_board.legal_moves)
            stats["promo"] += any(x.promotion for x in b.pc_board.legal_moves)
            stats["rep"] += int(b.lcz_stack[-1].repetition)
            stats["black"] += int(not b.pc_board.turn)
            out_planes.append(b.lcz_features().astype(np.uint8).reshape(112, 64))
            meta.append({"moves": list(moves), "legal_uci": legal_uci,
                         "legal_idx": [int(i) for i in b.batch_uci2idx(legal_uci)]})
root = Path(__file__).resolve().parent.parent / "fixtures"
save_file({"planes": np.stack(out_planes)}, str(root / "encoding.safetensors"))
(root / "encoding.json").write_text(json.dumps(meta))
print(len(meta), "positions", stats)
