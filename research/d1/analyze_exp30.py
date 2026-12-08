import json, pandas as pd
from common import RESULTS
nets = ["lc0-original", "BT3-768x15x24h", "t3-512x15x16h", "t1-512x15x8h", "t1-256x10"]
rows = []
for n in nets:
    i = json.load(open(RESULTS / f"exp30_info_{n}.json")); t = pd.read_csv(RESULTS / f"exp30_topk_{n}.csv")
    g = lambda s, k, c: t[(t.set == s) & (t.k == k)][c].mean()
    rnd = lambda k, c: t[(t.set.str.startswith("random")) & (t.k == k)][c].mean()
    tz = i["trigger_z"]
    rows.append({"net": n, "blocks": i["L"], "nA": i["nA"], "nA_eval": i["nA"] - i["nA"] // 2,
                 "flip_all_ffn": g("all_ffn", 1024, "A_flip"), "D_chg_all_ffn": g("all_ffn", 1024, "D_changed"),
                 "flip_top10": g("top", 10, "A_flip"), "flip_top30": g("top", 30, "A_flip"), "flip_rand30": rnd(30, "A_flip"),
                 "Cbreak_top30": g("top", 30, "C_break"), "D_chg_top30": g("top", 30, "D_changed"), "D_chg_rand30": rnd(30, "D_changed"),
                 "t1_share": i["brake_gap_t1only"] / i["brake_gap_all"], "brake_gap": i["brake_gap_all"],
                 "dT": i["dlogit_T"], "d_same_sq": i["dlogit_same_sq"], "d_other": i["dlogit_other"],
                 "z_capture": tz["cap"], "z_sac": tz["sac"], "z_quiet": tz["quiet"], "z_none": tz["none"],
                 "t1_enrich": i["t1_mass_enrichment"]})
r = pd.DataFrame(rows); r.to_csv(RESULTS / "exp30_summary.csv", index=False)
pd.set_option("display.width", 250); print(r.round(3).T.to_string())
