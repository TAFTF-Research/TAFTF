#!/usr/bin/env python3
"""Write the plotted points of Figs. 2-5 to figures/data/*.dat (space-separated tables)."""
from common import *
OUT = os.path.join(ROOT, "figures", "data"); os.makedirs(OUT, exist_ok=True)
MA = "main_anchorshield"
def put(n, head, rows):
    open(os.path.join(OUT, n + ".dat"), "w").write("\n".join([" ".join(head)] + [" ".join(str(x) for x in r) for r in rows]) + "\n")
# Fig. 2: factor-term rms on validation entries (five folds), rank sweep (held-out fold 0)
put("factor_rms", ["x", "flft", "noanchor", "ours"], [[i + 1 + .05 * (f - 2), val(d, f, "main_flft", "rms_trilinear"), val(d, f, "ab_no_anchor", "rms_trilinear"), val(d, f, MA, "rms_trilinear")] for i, d in enumerate(DS) for f in range(5)])
def rk(d, R): return val(d, 0, MA if R == 20 else f"sens_rank_R{R}")
put("rank", ["R"] + DS, [[R] + [round(100 * (rk(d, R) / rk(d, 1) - 1), 4) for d in DS] for R in (1, 5, 10, 20, 40, 75)])
# Fig. 3: per-fold paired change against FLFT, percent
for k, n in (("test_rmse", "pair_rmse"), ("test_mae", "pair_mae")):
    put(n, ["x", "pct"], [[i + 1 + .09 * (f - 2), round(100 * (val(d, f, MA, k) / val(d, f, "main_flft", k) - 1), 4)] for i, d in enumerate(DS) for f in range(5)])
    put(n + "_mean", ["x", "pct"], [[i + 1, round(100 * (mean(d, MA, k) / mean(d, "main_flft", k) - 1), 4)] for i, d in enumerate(DS)])
# Fig. 4: temporal statistic against period and noise (held-out fold 0); full-period model estimate
hp = {16: "sens_harm16", 24: "sens_harm24", 32: MA, 48: "sens_harm48"}; dp = {.10: "sens_dp10", .15: "sens_dp15", .22: MA, .30: "sens_dp30"}
put("period_measured", ["P"] + DS, [[p] + [val(d, 0, r, "ta_mia_auc") for d in DS] for p, r in hp.items()])
put("period_model", ["P"] + DS, [[p] + [round(period_auc(d, p), 5) for d in DS] for p in range(16, 129, 4)])
put("noise_auc", ["s"] + DS, [[s] + [val(d, 0, r, "ta_mia_auc") for d in DS] for s, r in dp.items()])
put("noise_rmse", ["s"] + DS, [[s] + [round(100 * (val(d, 0, r) / val(d, 0, "sens_dp10") - 1), 4) for d in DS] for s, r in dp.items()])
# Fig. 5: RMSE increase over the clean run, same engine and attack, fold 0 throughout
for d in DS:
    c = val(d, 0, MA)
    put("poison_" + d, ["a"] + [f"{a}_{m}" for a in ("signflip", "gauss", "targeted") for m in ("nodef", "tatca")],
        [[p] + [round(val(d, 0, f"byz_{a}_{p}_{m}") - c, 6) for a in ("signflip", "gauss", "targeted") for m in ("nodef", "tatca")] for p in (10, 20, 30)])
print("figure data written to", OUT)
