"""D4.6: does the brake form from scratch? Lc0 run 3 (test90, BT4 15x1024).

Gate (run_d4_6_gate.py): #900015 onward are re-initialised (weight corr with the pretrained #900000
about 0, weight norm 1/8), #900015 plays near random (solve 7%, chance 3%) and #900434 has re-learned
(solve 40%). So run 3 shows the brake's first appearance.

Checkpoints: 14 nets, denser where the Elo column climbs (#900135-#900300), plus #900000 (pretrained,
reference only). Per net, the D4.1/D4.2 pipeline of run_d4_1 unchanged (imported, results redirected
to results/d4_6/): Exp 30 on 12,000 hard-pool puzzles (A1/C1, own top-30 brake, recovered vs random-30),
identity tokens, and the Exp 31b unsound-sacrifice AUC with the net's own brake.
A net that fails a step (e.g. too few A1 puzzles near random play) is logged and skipped.

Usage: python run_d4_6.py   (idempotent; downloads into nets/run3/, deletes ONNX after each net)
"""
import subprocess, sys, time, traceback

import pandas as pd

import d4_common as C
import run_d4_1 as R1

NUMS = [900000, 900015, 900060, 900105, 900135, 900150, 900165, 900180, 900200, 900225, 900255, 900285, 900320, 900370, 900434]
RES = C.D4 / "results" / "d4_6"
LIST = RES / "run3_listing.csv"
COLS = ["number", "run", "sha8", "elo", "games", "blocks", "filters", "date", "sha"]


def fetch():
    L = pd.read_csv(LIST, names=COLS).set_index("number")
    out = []
    for n in NUMS:
        f = C.NETS / "run3" / f"{n}.pb.gz"
        if not f.exists() or f.stat().st_size < 1e8:
            subprocess.run(["curl", "-sSL", "-m", "900", "-o", str(f), f"https://training.lczero.org/get_network?sha={L.loc[n, 'sha']}"], check=True)
        out.append((f"run3_{n}", f))
    return out


def main():
    R1.RES = RES
    nets = fetch()
    R1.nets = lambda: nets
    for tag, pb in nets:
        t0 = time.time()
        try:
            R1.main(type("A", (), {"tags": [tag], "keep_onnx": False})())
        except Exception:
            traceback.print_exc()
            print(f"{tag}: FAILED after {(time.time() - t0) / 60:.1f} min", flush=True)
            (C.NETS / f"{tag}.onnx").unlink(missing_ok=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
