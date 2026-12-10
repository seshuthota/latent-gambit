"""Write Lc0 network files with chosen last-layer FFN hidden units removed in the weights.

Zeroing hidden unit i's column of the second dense matrix in the last encoder FFN is the same
intervention as E.Off (zero the unit's activation on every square).  The edited layer is stored as
FLOAT32 so the zeros are exact (LINEAR16 cannot represent 0 exactly).  `verify` converts the edited
net to ONNX and checks it against the hooked original.

    python brake_net.py            # writes and verifies the brake-off and random-control nets
"""
import gzip
import sys
from pathlib import Path

import numpy as np
import torch

D7 = Path(__file__).resolve().parent
sys.path.insert(0, str(D7 / "proto_gen"))
sys.path.insert(0, str(D7.parent / "d4"))
import net_pb2  # noqa: E402
import d4_common as C4  # noqa: E402

E = C4.E
NETS_OUT = D7 / "nets"
SRC = {"lc0-original": (E.LLL / "lc0-original.pb", D7.parent / "d1/results/exp30_rank_lc0-original.pt"),
       "t82-swa-7464000": (E.LLL / "768x15x24h-t82-swa-7464000.pb.gz",
                           D7.parent / "d4/results/exp30/exp30_rank_t82-swa-7464000.pt")}


def _read(path):
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    n = net_pb2.Net()
    n.ParseFromString(raw)
    return n


def _decode(L):
    enc = L.encoding
    if enc in (0, 1):  # LINEAR16
        q = np.frombuffer(L.params, dtype="<u2").astype(np.float64)
        return (L.min_val + q / 65535.0 * (L.max_val - L.min_val)).astype(np.float32)
    if enc == 2:
        return np.frombuffer(L.params, dtype="<f2").astype(np.float32)
    if enc == 4:
        return np.frombuffer(L.params, dtype="<f4").copy()
    raise ValueError(f"encoding {enc}")


def _encode_f32(L, w):
    L.params = np.asarray(w, dtype="<f4").tobytes()
    L.encoding = 4
    L.min_val, L.max_val = float(w.min()), float(w.max())


def write_ablated(name, units, out, layout="out_in"):
    """Zero hidden `units` of the last encoder FFN (second dense matrix) and save as .pb.gz."""
    pb, _ = SRC[name]
    n = _read(pb)
    f = n.weights.encoder[-1].ffn
    hid = len(_decode(f.dense1_b))
    w = _decode(f.dense2_w)
    d = w.size // hid
    W = w.reshape(hid, d) if layout == "in_out" else w.reshape(d, hid).T
    W = W.copy()
    W[list(units)] = 0.0
    _encode_f32(f.dense2_w, W.reshape(-1) if layout == "in_out" else W.T.reshape(-1))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(n.SerializeToString()))
    return out


def brake_units(name, k=30):
    return [int(i) for i in torch.load(SRC[name][1], weights_only=False)["rank"][:k]]


def random_units(name, k=30, seed=0):
    """k units drawn uniformly from the units outside the top-100 brake ranking (fixed seed)."""
    rk = torch.load(SRC[name][1], weights_only=False)["rank"]
    pool = [int(i) for i in rk[100:]]
    return sorted(np.random.default_rng(seed).choice(pool, size=k, replace=False).tolist())


@torch.no_grad()
def verify(name, edited_pb, units, n_pos=256):
    """Max |difference| of policy logits between the edited net and the hooked original."""
    pb, _ = SRC[name]
    orig_onnx = E.LLL / "lc0-original.onnx" if name == "lc0-original" else C4.convert(pb)
    m0, arch, L, mod14, _ = C4.load(orig_onnx)
    m1, *_ = C4.load(C4.convert(edited_pb, NETS_OUT / (Path(edited_pb).name.replace(".pb.gz", ".onnx"))))
    import pandas as pd
    from leela_interp import LeelaBoard
    ten = pd.read_csv(E.LLL / "data/puzzles.csv").sample(n=n_pos, random_state=0)
    boards = []
    for p in ten.itertuples():
        b = LeelaBoard.from_pgn(p.PGN); b.push_uci(p.Moves.split()[0]); boards.append(b)
    x, _ = E.rows(m0, boards)
    base = E.logits(m0, x, 64, None, arch, L)
    with E.Off(mod14, units):
        hooked = E.logits(m0, x, 64, None, arch, L)
    edited = E.logits(m1, x, 64, None, arch, L)
    return float((hooked - edited).abs().max()), float((base - hooked).abs().max())


if __name__ == "__main__":
    for name in SRC:
        for tag, units in [("brakeoff", brake_units(name)), ("rand30s0", random_units(name, seed=0))]:
            out = write_ablated(name, units, NETS_OUT / f"{name}-{tag}.pb.gz")
            err, effect = verify(name, out, units)
            print(f"{name} {tag}: max|edited-hooked|={err:.2e}  (ablation effect max {effect:.2f})", flush=True)
