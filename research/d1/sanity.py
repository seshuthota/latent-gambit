"""Experiment 1 sanity checks.

1. No-op hooks on all 30 sublayer sites leave the logits bit-identical.
2. The hook-exposing forward equals the original ONNX forward.
3. Group A: correct move is top-1 at the L13 readout (lens layer_idx 14) for every puzzle.
4. Reproduce the paper's 63.4%: forgotten puzzles (A+B) whose correct move is still top-1
   after encoder14's attention sublayer (authors' lens, project_after_attention).
"""
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from common import LLL, N_LAYERS, interventions, legal_mask, load_group, load_model, policy_logits
from leela_interp import LeelaBoard
from leela_logit_lens.core.leela_logit_lens import LeelaLogitLens


@torch.no_grad()
def main():
    model = load_model()
    A, B = load_group("A"), load_group("B")

    x = A["x"][:512]
    clean = policy_logits(model, x)
    spec = [(k, j, "noop") for k in ("attn", "ffn") for j in range(N_LAYERS)]
    with interventions(model, spec):
        noop = policy_logits(model, x)
    print(f"[1] no-op hooks: max |diff| = {(clean - noop).abs().max().item():.3g}")

    orig = torch.cat([model._model(x[i:i + 256].to(model._model.device, torch.float32), original_forward=True)[0].cpu()
                      for i in range(0, len(x), 256)])
    print(f"[2] hooked vs original ONNX forward: max |diff| = {(clean - orig).abs().max().item():.3g}")

    lens = LeelaLogitLens(model)
    pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"].to_dict()
    moves = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl").set_index("PuzzleId").Moves

    def top1(g, **kw):
        hits = []
        for s in tqdm(range(0, len(g["ids"]), 256), desc=f"{g['name']} {kw}"):
            ids = g["ids"][s:s + 256]
            boards = []
            for pid in ids:
                b = LeelaBoard.from_pgn(pgn[pid])
                b.push_uci(moves[pid].split(" ")[0])
                boards.append(b)
            res = lens.forward_advanced(boards, output="policy", return_probs=False, **kw)
            logits = torch.stack([r["policy"].float().cpu() for r in res])
            m = legal_mask(g["legal"][s:s + 256])
            hits.append(logits.masked_fill(~m, float("-inf")).argmax(1) == g["T"][s:s + 256])
        return torch.cat(hits).numpy()

    a13 = top1(A, layer_idx=14)
    print(f"[3] group A top-1 at L13 readout: {a13.mean():.4f} (expect 1.0)")

    after_mha = np.concatenate([top1(A, layer_idx=14, project_after_attention=True),
                                top1(B, layer_idx=14, project_after_attention=True)])
    print(f"[4] forgotten puzzles top-1 after encoder14 attention: {after_mha.mean():.4f} (paper: 0.634)")
    print(f"    of which group A: {after_mha[:len(A['ids'])].mean():.4f}, group B: {after_mha[len(A['ids']):].mean():.4f}")
    np.save(__import__("common").CACHE / "A_top1_after_enc14_attn.npy", after_mha[:len(A["ids"])])


if __name__ == "__main__":
    main()
