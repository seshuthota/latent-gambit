"""D4.2 sanity check: rerun the D4.2 pipeline (step_31b) on D1's own net (lc0-original) with D1's
brake (exp2_attr rank_A top-30). It should reproduce D1's Exp 31b game AUC (0.83) on the matching rows.
Output results/d4_2/lc0-original_d1brake.csv"""
import torch, pandas as pd
from sklearn.metrics import roc_auc_score
import d4_common as C
from d4_common import E
import run_d4_1 as R

brake = torch.load(E.RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:30].tolist()
model, arch, L, mod, hid = C.load(str(E.LLL / "lc0-original.onnx"))
tag = "lc0-original_d1brake"
R.step_31b(tag, model, mod, brake)
d = pd.read_csv(R.RES / "d4_2" / f"{tag}.csv")
d1 = pd.read_csv(E.RESULTS / "exp31b_moves.csv")
print("D1 csv cols", list(d1.columns)); print(len(d), len(d1))
for src in ("game", "hardpuzzle"):
    s = d[d.src == src].dropna(subset=["works"])
    print(src, len(s), "AUC brake", round(roc_auc_score(~s.works.astype(bool), s.brake), 3))
