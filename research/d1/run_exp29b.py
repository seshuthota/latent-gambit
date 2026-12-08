"""Exp 29b: CCRL normal-play cost of brake release + value check at k=4,5 vs the plain value check (Exp 25 method)."""
import time, torch
from common import RESULTS, load_model
import run_exp3 as e3, run_exp4b as e4b, run_exp25 as e25
model = load_model("cuda")
top10 = torch.load(RESULTS / "exp2_attr.pt", weights_only=False)["rank_A"][:10].tolist()
boards, _, _ = e3.ccrl_boards(model)
pols = {"value_top3": lambda m, b: e4b.decide_topk(m, b, 3), "value_top4": lambda m, b: e4b.decide_topk(m, b, 4),
        "value_top5": lambda m, b: e4b.decide_topk(m, b, 5), "P4_off_top3": lambda m, b: e25.decide_topk_off(m, b, 3, top10),
        "P4_off_top4": lambda m, b: e25.decide_topk_off(m, b, 4, top10), "P4_off_top5": lambda m, b: e25.decide_topk_off(m, b, 5, top10)}
t0 = time.time()
c = e25.cost(model, boards, pols); c.to_csv(RESULTS / "exp29b_ccrl.csv", index=False)
print(c.round(3).to_string(index=False)); print(f"done {(time.time()-t0)/60:.1f} min")
