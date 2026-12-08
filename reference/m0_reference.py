"""M0: Python reference for Latent Gambit.

1. Exports T82 (`lc0-original.onnx`) initializers to `artifacts/t82/weights.safetensors`.
2. Reproduces the paper's two worked examples (Fig. 1: ANklq, forgotten; Fig. 2: 62FeU, solved)
   with the paper's post-LN logit lens and prints layer-by-layer tables.
3. Writes golden fixtures for the Rust engine to `fixtures/m0.safetensors` + `fixtures/m0.json`.

Run with the leela-logit-lens venv:
    leela-logit-lens/.venv/bin/python -I reference/m0_reference.py
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch
from onnx import numpy_helper
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parent.parent
LLL = ROOT / "leela-logit-lens"
MODEL = LLL / "lc0-original.onnx"
ART = ROOT / "artifacts" / "t82"
FIX = ROOT / "fixtures"
sys.path.insert(0, str(LLL / "src"))  # the venv's editable install points at an old repo path

from leela_interp import Lc0sight, LeelaBoard  # noqa: E402
from leela_logit_lens import LeelaLogitLens  # noqa: E402

N_LAYERS = 15
LENS_IDX = list(range(N_LAYERS + 1))  # 0 = Input, i+1 = "Layer i", 15 = Full


def layer_title(i: int) -> str:
    return "Input" if i == 0 else ("Full" if i == N_LAYERS else f"L{i - 1}")


# ---------------------------------------------------------------- 1. weights
def export_weights():
    out = ART / "weights.safetensors"
    if out.exists():
        print(f"[weights] exists: {out}")
        return
    ART.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(MODEL))
    tensors, index = {}, {}
    for init in m.graph.initializer:
        a = numpy_helper.to_array(init)
        name = init.name.lstrip("/")
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        tensors[name] = np.ascontiguousarray(a)
        index[name] = {"shape": list(a.shape), "dtype": str(a.dtype)}
    # LayerNorm epsilons, recorded per node so the engine does not hard-code them.
    eps = {}
    for n in m.graph.node:
        if n.op_type == "LayerNormalization":
            for a in n.attribute:
                if a.name == "epsilon":
                    eps[n.name.lstrip("/")] = a.f
    save_file(tensors, str(out))
    (ART / "model.json").write_text(json.dumps(
        {"source": "lc0-original.onnx", "n_layers": N_LAYERS, "d_model": 768, "n_heads": 24,
         "d_ffn": 1024, "ln_epsilon": eps, "tensors": index}, indent=1))
    print(f"[weights] wrote {len(tensors)} tensors -> {out} ({out.stat().st_size / 1e6:.0f} MB)")


# ---------------------------------------------------------------- helpers
def load_puzzles():
    hist = pd.read_csv(LLL / "data" / "puzzle_histories.csv", usecols=["PuzzleId", "PGN"])
    hist = hist.set_index("PuzzleId")["PGN"]
    sets = {}
    for name in ["forgotten", "solved"]:
        df = pd.read_pickle(LLL / f"{name}_puzzles_without_corruptions.pkl")
        df["PGN"] = df["PuzzleId"].map(hist)
        sets[name] = df
    return sets


def board_for(puzzle) -> tuple[LeelaBoard, list[str]]:
    moves = puzzle["Moves"].split()
    if isinstance(puzzle.get("PGN"), str):
        board = LeelaBoard.from_pgn(puzzle["PGN"])
    else:
        board = LeelaBoard.from_fen(puzzle["FEN"])
    board.push_uci(moves[0])
    return board, moves[1:]


def lens_all(lens: LeelaLogitLens, board: LeelaBoard):
    """Return (16, 1858) raw logits and (16, 3) WDL for every lens readout."""
    logits, wdl = [], []
    for i in LENS_IDX:
        r = lens(boards=board, layer_idx=i, return_probs=False)[0]
        logits.append(r["policy"].float().cpu().numpy().reshape(-1))
        wdl.append(r["win_draw_lose"].float().cpu().numpy().reshape(-1))
    return np.stack(logits), np.stack(wdl)


def masked_probs(logits: np.ndarray, legal_idx: list[int]) -> np.ndarray:
    out = np.zeros_like(logits)
    sub = logits[..., legal_idx]
    sub = np.exp(sub - sub.max(-1, keepdims=True))
    out[..., legal_idx] = sub / sub.sum(-1, keepdims=True)
    return out


# ---------------------------------------------------------------- 2. figures
def print_table(pid, board, solution, model, logits):
    legal_idx, legal_uci = model.legal_moves(board)
    probs = masked_probs(logits, legal_idx)
    target = solution[0]
    t_idx = legal_idx[legal_uci.index(target)]
    san = lambda u: board.pc_board.san(__import__("chess").Move.from_uci(u))  # noqa: E731
    print(f"\n=== {pid}  side={'white' if board.pc_board.turn else 'black'}  "
          f"solution={solution}  correct={san(target)}")
    print(f"{'layer':>6} {'P(correct)':>10}  {'top-1':<8} {'P(top)':>7}")
    for i in LENS_IDX:
        top = int(np.argmax(probs[i]))
        top_uci = legal_uci[legal_idx.index(top)]
        flag = "  <- correct is top-1" if top == t_idx else ""
        print(f"{layer_title(i):>6} {probs[i, t_idx]:10.3f}  {san(top_uci):<8} {probs[i, top]:7.3f}{flag}")


# ---------------------------------------------------------------- 3. fixtures
def capture(model: Lc0sight, board: LeelaBoard, names: list[str]) -> dict[str, np.ndarray]:
    raw = model._model  # plain Lc0Model (torch hooks), not the nnsight wrapper
    with raw.capturing(module_names=names) as acts:
        raw(raw.make_inputs([board]))
        return {k: v.float().cpu().numpy() for k, v in acts.items()}


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    export_weights()

    model = Lc0sight(str(MODEL), device=device)
    lens = LeelaLogitLens(model)
    sets = load_puzzles()

    chosen = [("ANklq", "forgotten"), ("62FeU", "solved")]
    rng = random.Random(0)
    for name, k in [("forgotten", 4), ("solved", 4)]:
        ids = sets[name]["PuzzleId"].tolist()
        chosen += [(pid, name) for pid in rng.sample(ids, k)]

    resid_names = ["attn_body/ma_gating/rehape2"] + [f"encoder{j}/ln2" for j in range(N_LAYERS)]
    extra_names = ["encoder0/mha/QK/softmax", "encoder12/mha/QK/softmax",
                   "encoder0/mha/out/skip", "encoder0/ln1", "encoder14/ffn/dense1/sqrrelu/sqr"]

    tensors, meta = {}, {"model": "lc0-original.onnx", "lens_index": "0=Input, i+1=Layer i, 15=Full",
                         "positions": []}

    # Start position, no history: exercises the input encoding on its own.
    start = LeelaBoard()
    entries = [("startpos", "none", start, [])]
    for pid, name in chosen:
        df = sets[name]
        row = df[df["PuzzleId"] == pid].iloc[0]
        b, sol = board_for(row)
        entries.append((pid, name, b, sol))

    for pid, name, board, sol in entries:
        planes = model.make_inputs([board]).float().cpu().numpy()[0]
        acts = capture(model, board, resid_names + extra_names)
        policy, wdl, mlh = model._model(model.make_inputs([board]))
        logits, lwdl = lens_all(lens, board)
        legal_idx, legal_uci = model.legal_moves(board)

        # Sanity: lens at Full must equal the unablated forward pass.
        full = policy.float().cpu().numpy()[0]
        assert np.allclose(logits[N_LAYERS], full, atol=1e-4), f"lens/full mismatch for {pid}"

        p = f"{pid}/"
        tensors[p + "planes"] = planes                                        # (112, 8, 8)
        tensors[p + "embed"] = acts["attn_body/ma_gating/rehape2"]            # (64, 768)
        tensors[p + "resid_post"] = np.stack(
            [acts[f"encoder{j}/ln2"] for j in range(N_LAYERS)])               # (15, 64, 768)
        tensors[p + "L0_attn_pattern"] = acts["encoder0/mha/QK/softmax"][0]   # (24, 64, 64)
        tensors[p + "L12_attn_pattern"] = acts["encoder12/mha/QK/softmax"][0]
        tensors[p + "L0_resid_mid_preln"] = acts["encoder0/mha/out/skip"]     # (64, 768)
        tensors[p + "L0_resid_mid"] = acts["encoder0/ln1"]                    # (64, 768)
        tensors[p + "L14_ffn_hidden"] = acts["encoder14/ffn/dense1/sqrrelu/sqr"]  # (64, 1024)
        tensors[p + "policy_logits"] = full                                   # (1858,)
        tensors[p + "wdl"] = wdl.float().cpu().numpy()[0]                     # (3,)
        tensors[p + "mlh"] = mlh.float().cpu().numpy().reshape(-1)            # (1,)
        tensors[p + "lens_logits"] = logits                                   # (16, 1858)
        tensors[p + "lens_wdl"] = lwdl                                        # (16, 3)
        meta["positions"].append({
            "id": pid, "set": name, "fen": board.pc_board.fen(),
            "start_fen": board.pc_board.root().fen(),
            "history_uci": [m.uci() for m in board.pc_board.move_stack],
            "solution": sol, "legal_uci": legal_uci, "legal_idx": [int(i) for i in legal_idx],
        })
        if pid in ("ANklq", "62FeU"):
            print_table(pid, board, sol, model, logits)

    FIX.mkdir(exist_ok=True)
    tensors = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()}
    save_file(tensors, str(FIX / "m0.safetensors"))
    (FIX / "m0.json").write_text(json.dumps(meta, indent=1))
    print(f"\n[fixtures] {len(entries)} positions, {len(tensors)} tensors -> {FIX / 'm0.safetensors'}")


if __name__ == "__main__":
    sys.exit(main())
