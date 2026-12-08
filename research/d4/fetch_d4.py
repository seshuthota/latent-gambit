"""D4: pick 12 checkpoints evenly spaced in network number across run 1's 15x768 segment
(#811972..#826344), look up their sha256 on training.lczero.org, download the .pb.gz, record
training steps via describenet. Writes results/d4_checkpoints.csv. Idempotent."""
import re, subprocess, time
from pathlib import Path

import numpy as np
import pandas as pd

import d4_common as C

FIRST, LAST, N = 811972, 826344, 12
OUT = C.D4 / "results" / "d4_checkpoints.csv"
CACHE = C.D4 / "results" / "listing_pages"
ROW = re.compile(r"(\d{6})\s+(\d+)\s+([0-9a-f]{8})\s+(-?[\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(20[\d-]+)")


def page(p):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"p{p}.html"
    if not f.exists() or f.stat().st_size < 1000:
        subprocess.run(["curl", "-sL", "-m", "90", "-o", str(f),
                        f"https://training.lczero.org/networks?show_all=1&page={p}"], check=True)
        time.sleep(1)
    html = f.read_text(errors="ignore")
    text = re.sub(r"<[^>]*>", " ", html)
    rows = ROW.findall(re.sub(r"\s+", " ", text))
    shas = re.findall(r"get_network\?sha=([0-9a-f]{64})", html)
    return [dict(number=int(r[0]), run=int(r[1]), elo=float(r[3]), games=int(r[4]), blocks=int(r[5]),
                 filters=int(r[6]), date=r[7], sha=s) for r, s in zip(rows, shas) if s.startswith(r[2])]


def find(n):
    # listing is newest-first over all runs; estimate the page, then walk
    p = (3626 + 435 + (LAST - n)) // 100 + 1
    for _ in range(6):
        rows = page(p)
        nums = [r["number"] for r in rows]
        hit = [r for r in rows if r["number"] == n]
        if hit:
            return hit[0]
        if not nums:
            raise RuntimeError(f"empty page {p}")
        p += 1 if n < min(nums) else -1
    raise RuntimeError(f"net {n} not found")


def main():
    targets = np.linspace(FIRST, LAST, N).round().astype(int)
    rows = []
    for n in targets:
        r = find(int(n))
        assert r["run"] == 1 and r["filters"] == 768, r
        f = C.D4 / "nets" / "run1" / f"{n}.pb.gz"
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            subprocess.run(["curl", "-sL", "-m", "900", "-o", str(f),
                            f"https://training.lczero.org/get_network?sha={r['sha']}"], check=True)
        d = C.describe(f)
        r |= {"steps": int(d["Training steps"]), "ffn": d.get("FFN activation"), "policy_loss": float(d.get("Policy loss", "nan")),
              "accuracy": float(d.get("Accuracy", "nan")), "mse": float(d.get("MSE loss", "nan")), "file": str(f.relative_to(C.D4))}
        print(r, flush=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
