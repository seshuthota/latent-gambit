"""Build and cache the Experiment 1 position groups (inputs, legal moves, T and Q).

A: forgotten, correct move top-1 after encoder13 (lens layer_idx 14) -> override inside encoder14
B: forgotten, lost before that
C: solved control (random sample, same size as A)
D: ordinary CCRL positions (first half: estimate sublayer means; second half: evaluate)

T = the puzzle's correct first move. Q = the model's clean final top move
(for solved puzzles, where top = T, Q = the runner-up). Q is fixed here, from the clean model.
"""
import argparse
import random

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from common import CACHE, LLL, MAX_LEGAL, legal_mask, load_model, policy_logits
from leela_interp import LeelaBoard
from leela_logit_lens.tools.sample_positions import sample_unique_positions


def board_rows(boards, model):
    x = model._model.make_inputs(boards).cpu().to(torch.float16)
    legal = torch.full((len(boards), MAX_LEGAL), -1, dtype=torch.long)
    for i, b in enumerate(boards):
        idx, _ = model.legal_moves(b)
        legal[i, :len(idx)] = torch.tensor(idx)
    return x, legal


def build_puzzles(model, df, pgn, name):
    xs, legals, T = [], [], []
    for start in tqdm(range(0, len(df), 512), desc=name):
        boards = []
        for p in df.iloc[start:start + 512].itertuples():
            b = LeelaBoard.from_pgn(pgn[p.PuzzleId])
            b.push_uci(p.Moves.split(" ")[0])
            boards.append(b)
            T.append(b.batch_uci2idx([p.Moves.split(" ")[1]])[0])  # library maps knight promotions to the plain move
        x, legal = board_rows(boards, model)
        xs.append(x)
        legals.append(legal)
    x, legal = torch.cat(xs), torch.cat(legals)
    T = torch.tensor(T)
    logits = policy_logits(model, x).masked_fill(~legal_mask(legal), float("-inf"))
    top2 = logits.topk(2, dim=1).indices
    Q = torch.where(top2[:, 0] == T, top2[:, 1], top2[:, 0])
    g = {"name": name, "x": x, "legal": legal, "T": T, "Q": Q, "clean_top": top2[:, 0],
         "ids": list(df.PuzzleId), "last_top_layer": torch.tensor([max(s) for s in df.solved_layers]),
         "themes": list(df.Themes), "rating": torch.tensor(df.Rating.values)}
    torch.save(g, CACHE / f"{name}.pt")
    return g


def main(args):
    CACHE.mkdir(parents=True, exist_ok=True)
    model = load_model()
    pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"].to_dict()
    f = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl")
    s = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl")
    in_a = f.solved_layers.map(lambda x: 14 in x)
    groups = {"A": f[in_a], "B": f[~in_a], "C": s.sample(n=int(in_a.sum()), random_state=0)}
    for name, df in groups.items():
        g = build_puzzles(model, df, pgn, name)
        flips = (g["clean_top"] == g["T"]).float().mean().item()
        print(f"{name}: n={len(df)}  clean top1==T: {flips:.3f}")

    random.seed(0)
    boards = sample_unique_positions(str(LLL / "data/cclr/test"), total_samples=args.n_ccrl, seed=0)
    random.Random(0).shuffle(boards)
    half = len(boards) // 2
    for name, bs in [("D_means", boards[:half]), ("D", boards[half:])]:
        x, legal = board_rows(bs, model)
        torch.save({"name": name, "x": x, "legal": legal}, CACHE / f"{name}.pt")
        print(f"{name}: n={len(bs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_ccrl", type=int, default=6000)
    main(ap.parse_args())
