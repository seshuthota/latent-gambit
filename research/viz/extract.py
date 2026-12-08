"""Dump everything the model visualizer shows for a handful of puzzles.

Run with the authors' venv:
    leela-logit-lens/.venv/bin/python research/viz/extract.py [PUZZLE_ID ...]

Writes research/viz/data/<id>.json plus research/viz/data/index.json.

Naming: code block `encoder{j}` == paper "L{j}" readout (residual after block j).
Lens layer_idx: 0 = Input, j+1 = after encoder j, 15 = Full.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
LLL = ROOT / "leela-logit-lens"
OUT = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(LLL / "src"))

from leela_interp import Lc0sight, LeelaBoard  # noqa: E402
from leela_logit_lens.core.leela_logit_lens import LeelaLogitLens  # noqa: E402

N_LAYERS, N_HEADS, D, D_HEAD = 15, 24, 768, 32
TOPK = 8


def b64_u8(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def load_sets():
    f = pd.read_pickle(LLL / "forgotten_puzzles_without_corruptions.pkl")
    s = pd.read_pickle(LLL / "solved_puzzles_without_corruptions.pkl")
    f = f.assign(group=np.where(f.solved_layers.map(lambda x: 14 in x), "A: forgotten in final block",
                                "B: forgotten earlier"))
    s = s.assign(group="C: solved")
    pgn = pd.read_csv(LLL / "data/puzzle_histories.csv").set_index("PuzzleId")["PGN"].to_dict()
    return pd.concat([f, s]).set_index("PuzzleId", drop=False), pgn


def default_ids(df):
    rng = np.random.default_rng(0)
    ids = ["ANklq", "62FeU"]
    for g, n in [("A: forgotten in final block", 4), ("B: forgotten earlier", 2), ("C: solved", 2)]:
        pool = df[(df.group == g) & ~df.PuzzleId.isin(ids)]
        if g.startswith("B"):  # lost in late-but-not-final blocks: the interesting part of B
            pool = pool[pool.solved_layers.map(lambda x: max(x) in (12, 13))]
        ids += list(rng.choice(pool.PuzzleId.values, n, replace=False))
    return ids


def make_board(row, pgn):
    b = LeelaBoard.from_pgn(pgn[row.PuzzleId])
    b.push_uci(row.Moves.split(" ")[0])
    return b


def readout(model, board, logits, wdl):
    probs = model.logits_to_probs(board, logits)[0]
    d = model.policy_as_dict(board, probs)
    top = sorted(d.items(), key=lambda kv: -kv[1])
    w = torch.softmax(wdl.float().flatten(), 0).tolist()
    return d, top, w


@torch.no_grad()
def capture(model, board):
    """One clean forward pass with plain torch hooks on the exposed Identity modules."""
    m = model._model._lc0_model
    acts, hooks = {}, []

    def keep(name, which="out"):
        def h(mod, inp, out):
            acts[name] = (inp if which == "in" else out)
        return h

    reg = lambda mod, name, which="out": hooks.append(mod.register_forward_hook(keep(name, which)))  # noqa: E731
    reg(getattr(m, "attn_body/ma_gating/rehape2"), "embed")
    for j in range(N_LAYERS):
        reg(m.attention_output[j], f"attn{j}")
        reg(m.mlp_output[j], f"ffn{j}")
        reg(m.post_attention[j], f"mid{j}")
        reg(m.post_mlp[j], f"post{j}")
        reg(getattr(m, f"encoder{j}/mha/QK/softmax"), f"pat{j}")
        reg(getattr(m, f"encoder{j}/mha/QKV/matmul"), f"z{j}")
        reg(getattr(m, f"encoder{j}/mha/out/dense/w"), f"wo{j}", "in")
        reg(getattr(m, f"encoder{j}/ffn/dense1/sqrrelu/sqr"), f"neu{j}")
        reg(getattr(m, f"encoder{j}/alpha*input"), f"alpha{j}", "in")
    try:
        x = model._model.make_inputs([board])
        out = model._model(x)
    finally:
        for h in hooks:
            h.remove()
    return x[0].cpu().numpy(), acts, out


def per_tok(t):
    return t.reshape(64, -1).float()


def extract(model, lens, row, pgn):
    board = make_board(row, pgn)
    planes, acts, out = capture(model, board)
    alpha = float(acts["alpha0"][1].flatten()[0])

    sq = [board.idx2sq(i) for i in range(64)]  # token index -> real square name
    T = row.Moves.split(" ")[1]
    pol_full, top_full, wdl_full = readout(model, board, out[0], out[1])
    Q = top_full[0][0] if top_full[0][0] != T else top_full[1][0]  # model's pick, or runner-up if solved

    # --- logit lens: 16 block-boundary readouts + 15 after-attention readouts (31 states) ---
    states = []

    def add_state(label, kind, block, res):
        d, top, w = readout(model, board, res["policy"], res["win_draw_lose"])
        states.append({"label": label, "kind": kind, "block": block,
                       "top": [[u, round(p, 5)] for u, p in top[:TOPK]],
                       "pT": round(d.get(T, 0.0), 5), "pQ": round(d.get(Q, 0.0), 5), "wdl": [round(v, 4) for v in w]})

    for li in range(16):
        if li >= 1:  # after attention of block li-1, before its FFN
            r = lens.forward_advanced([board], layer_idx=li - 1, project_after_attention=True,
                                      return_probs=False)[0]
            add_state(f"enc{li-1}.attn", "mid", li - 1, r)
        r = lens.forward([board], layer_idx=li, return_probs=False)[0]
        label = "Input" if li == 0 else ("Full" if li == 15 else f"L{li-1}")
        add_state(label, "post", li - 1, r)

    # --- per-square write strength of every sublayer: ||out|| / ||alpha * residual_in|| ---
    prev = per_tok(acts["embed"])
    attn_ratio, ffn_ratio, attn_norm, ffn_norm, resid_cos = [], [], [], [], []
    head_norm = np.zeros((N_LAYERS, N_HEADS, 64), np.float32)
    top_neurons = []
    for j in range(N_LAYERS):
        a, f = per_tok(acts[f"attn{j}"]), per_tok(acts[f"ffn{j}"])
        mid, post = per_tok(acts[f"mid{j}"]), per_tok(acts[f"post{j}"])
        # how much each sublayer turns the post-LN stream: 1 - cos(before, after)
        cos = torch.nn.functional.cosine_similarity
        attn_ratio.append((1 - cos(prev, mid, dim=1)).tolist())
        ffn_ratio.append((1 - cos(mid, post, dim=1)).tolist())
        attn_norm.append(a.norm(dim=1).tolist())
        ffn_norm.append(f.norm(dim=1).tolist())
        resid_cos.append(torch.nn.functional.cosine_similarity(prev, post, dim=1).tolist())
        # each head's own write into the residual: z_h @ W_O[h]
        z = acts[f"z{j}"].reshape(N_HEADS, 64, D_HEAD).float()
        wo = acts[f"wo{j}"][1].float()  # (768 in, 768 out)
        for h in range(N_HEADS):
            head_norm[j, h] = (z[h] @ wo[h * D_HEAD:(h + 1) * D_HEAD]).norm(dim=1).cpu().numpy()
        neu = per_tok(acts[f"neu{j}"])
        v, i = neu.topk(6, dim=1)
        top_neurons.append([[[int(ii), round(float(vv), 2)] for ii, vv in zip(ri, rv)] for ri, rv in zip(i, v)])
        prev = post

    # attention patterns, (15, 24, 64q, 64k), sqrt-scaled to uint8 so faint entries stay visible
    pats = np.stack([acts[f"pat{j}"].reshape(N_HEADS, 64, 64).float().cpu().numpy() for j in range(N_LAYERS)])
    pats_u8 = np.round(np.sqrt(np.clip(pats, 0, 1)) * 255)

    r = lambda a: np.round(np.asarray(a, dtype=np.float32), 4).tolist()  # noqa: E731
    return {
        "id": row.PuzzleId, "group": row.group, "rating": int(row.Rating), "themes": row.Themes,
        "fen": board.fen(), "flipped": not board.pc_board.turn,  # Leela sees the board from the mover's side
        "pv": list(row.principal_variation), "T": T, "Q": Q,
        "full_top": [[u, round(p, 5)] for u, p in top_full[:TOPK]], "wdl": wdl_full,
        "squares": sq, "alpha": alpha,
        "planes": b64_u8(np.clip(planes, 0, 255)), "rule50": float(planes[109].max()),
        "states": states,
        "attn_ratio": r(attn_ratio), "ffn_ratio": r(ffn_ratio),
        "attn_norm": r(attn_norm), "ffn_norm": r(ffn_norm), "resid_cos": r(resid_cos),
        "head_norm": np.round(head_norm, 3).tolist(),
        "top_neurons": top_neurons,
        "attn": b64_u8(pats_u8),
    }


def main():
    df, pgn = load_sets()
    ids = sys.argv[1:] or default_ids(df)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Lc0sight(str(LLL / "lc0-original.onnx"), device=dev)
    lens = LeelaLogitLens(model)
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for pid in ids:
        row = df.loc[pid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        d = extract(model, lens, row, pgn)
        (OUT / f"{pid}.json").write_text(json.dumps(d, separators=(",", ":")))
        index.append({k: d[k] for k in ("id", "group", "rating", "themes", "T", "Q")})
        st = {s["label"]: s for s in d["states"]}
        print(f"{pid:6s} {d['group']:28s} T={d['T']} Q={d['Q']}  pT: L12={st['L12']['pT']:.3f} "
              f"L13={st['L13']['pT']:.3f} enc14.attn={st['enc14.attn']['pT']:.3f} Full={st['Full']['pT']:.3f}")
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
