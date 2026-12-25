#!/usr/bin/env python3
"""Write every numeric table body from results/ into OUT (default ../tables)."""
import sys
from common import *
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)
def put(name, rows): open(os.path.join(OUT, name + ".tex"), "w").write("\n".join(rows) + "\n")
M = ("test_rmse", "test_mae"); MA = "main_anchorshield"
def sg(x):
    """Signed four-decimal change without a negative zero."""
    return "0.0000" if round(x, 4) == 0 else f"{x:+.4f}".replace("-", "$-$").replace("+", "$+$")
SD = lambda s: "$\\pm$" + f"{s:.4f}"[1:]
pm = lambda m, s: f"{m:.4f}" + SD(s)

# ---- accuracy
fed = [("main_fedmf", "Static MF"), ("main_dp_flft", "CP + Gaussian noise"),
       ("main_fedrecpp", "Zero-residual filling"),
       ("main_flft_med", "FLFT-style, median"), ("main_flft_cwtm", "FLFT-style, trimmed mean"),
       ("main_flft", "FLFT$^\\dagger$"), (MA, "AnchorShield-FT")]
best = {}
for d in DS:
    for k in M:
        o = sorted((round(mean(d, r, k), 4), r) for r, _ in fed); best[d, k] = (o[0][0], o[1][0])
def row(r, lab, mark=True):
    c = []
    for d in DS:
        for k in M:
            m, s = mean(d, r, k), sd(d, r, k); t = pm(m, s)
            if mark and round(m, 4) == best[d, k][0]: t = f"\\textbf{{{m:.4f}}}" + SD(s)
            elif mark and round(m, 4) == best[d, k][1]: t = f"\\underline{{{m:.4f}}}" + SD(s)
            c.append(t)
    return f"{lab} & " + " & ".join(c) + r" \\"
pubrow = lambda lab, t: f"{lab} & " + " & ".join(f"{v:.4f}" for d in DS for v in t[d]) + r" \\"
put("accuracy_published", [pubrow("MetaMF~\\cite{lin2020metamf}", PUB["table_IV"]["MetaMF"]),
    pubrow("FedPerGNN~\\cite{wu2022fedpergnn}", PUB["table_IV"]["FedPerGNN"]),
    pubrow("GLocal\\_K~\\cite{han2021glocal}", PUB["table_IV"]["GLocal_K"]),
    pubrow("FLFT, no activation", PUB["table_VI_Base+LB+HF"]), pubrow("FLFT, full", PUB["table_IV"]["FLFT"])])
put("accuracy_rerun", [row(r, l) for r, l in fed])
put("accuracy_central", [row("main_centralized", "Pooled, no noise or filter", False)])

# ---- leakage
def m3(d, r, k, folds=range(5)): return f"{mean(d, r, k, folds):.3f}"
rows = []
for d in DS:
    rows.append(f"{NAME[d]} & {m3(d,'main_flft','auc_bias')} & {m3(d,'main_flft','cs_mia_auc')} & "
        f"{m3(d,'ab_naive_hf','cs_mia_auc',[0])} & {m3(d,'ab_naive_hf','ta_mia_auc',[0])} & "
        + " & ".join(m3(d, MA, k) for k in ["auc_bias", "auc_fac", "auc_target", "auc_pop", "cs_mia_auc", "lag1_mia_auc"])
        + f" & {m3(d, MA, 'ta_mia_auc')} & {CLI[d]['oriented_level']['mean']:.3f}" + r" \\")
put("membership", rows)
rows = []
for d in DS:
    rows.append(f"{NAME[d]} & {CLI[d]['mean_guess']['rmse']:.2f} & {mean(d,'main_flft','dlg_rmse'):.2f} / {mean(d,'main_flft','dlg_mae'):.2f} & "
        f"{mean(d,MA,'dlg_rmse'):.2f} / {mean(d,MA,'dlg_mae'):.2f} & {val(d,0,'main_fedmf','dlg_fac_rmse'):.2f} & {val(d,0,MA,'dlg_fac_rmse'):.2f}" + r" \\")
put("inversion", rows)

# ---- poisoning, 30 %, matched folds 0-2
F3 = range(3); rows = []
fm = lambda v: "none" if v == math.inf else f"{v:.1f}" if v > 50 else f"{v:.4f}"
for i, d in enumerate(DS):
    if i: rows.append(r"\addlinespace[2pt]")
    c = mean(d, MA, folds=F3); cf = mean(d, "main_flft", folds=F3)
    for j, (a, lab) in enumerate([("signflip", "Sign flip"), ("gauss", "Gaussian"), ("targeted", "Directional")]):
        g = lambda m: mean(d, f"byz_{a}_30_{m}", folds=F3)
        q = "" if a == "signflip" else "$^\\ast$"; q2 = "$^\\ast$" if a == "targeted" else ""
        fl = g("flft"); dfl = "none" if fl == math.inf else sg(fl-cf)
        rows.append(f"{NAME[d] if j==0 else ''} & {lab} & {c:.4f} & {fm(g('nodef'))} & {fm(g('tatca'))} & {sg(g('nodef')-c)} & "
            f"{sg(g('tatca')-c)} & {fm(fl)}{q2} & {dfl} & {fm(g('cwtm'))}{q} & {fm(g('med'))}{q} & {fm(g('clip'))}{q}" + r" \\")
put("poisoning", rows)

# ---- ablation
ab = [("ab_no_anchor", "No temporal anchor"), ("ab_no_anova", "No pairwise slot terms"), ("ab_no_eb_ridge", "Uniform ridge and step gains"),
      ("ab_no_block_avg", "No block averaging"), ("ab_naive_hf", "FLFT-style filling, redrawn"), ("ab_fixed_cwtm", "Fixed trimming, no client scores")]
rows = ["Full model & " + " & ".join(f"{mean(d,MA,k):.4f}" for d in DS for k in M) + r" \\", r"\midrule"]
for r, l in ab: rows.append(l + " & " + " & ".join(sg(mean(d,r,k)-mean(d,MA,k)) for d in DS for k in M) + r" \\")
put("ablation", rows)

# ---- cost
rows = []
for d in DS:
    e = EFF["datasets"][d]; f0, f1, a0, a1 = (e[k]["total_20r_sec"] / EFF["rounds_bench"] for k in ("flft_cpp_rho0", "flft_cpp_rho1", "anchorshield_rho0", "anchorshield_rho1_full"))      # rounded once, from the measured total
    b = CLI[d]["upload"]
    J, K = {"yelp": (14437, 8), "cds": (18261, 8), "net6a": (17368, 7), "net7a": (5699, 20)}[d]
    down = 4 * (J * 21 + K * 61) / 2 ** 20
    rows.append(f"{NAME[d]} & {f0:.3f} & {a0:.3f} & {f1:.3f} & {a1:.3f} & {b['flft_kib']:.2f} & {b['ours_kib']:.2f} & {100*b['share_of_clients_sending_more']:.0f}\\% & {down:.2f}" + r" \\")
put("cost", rows)

# ---- supplement: per fold
rows = []
for d in DS:
    for r, l in [("main_flft", "FLFT$^\\dagger$"), (MA, "Ours"), ("main_centralized", "Pooled")]:
        rows.append(f"{NAME[d] if r=='main_flft' else ''} & {l} & " + " & ".join(f"{v:.4f}" for v in vals(d, r)) + " & " + " & ".join(f"{v:.4f}" for v in vals(d, r, M[1])) + r" \\")
    if d != DS[-1]: rows.append(r"\addlinespace[2pt]")
put("s_perfold", rows)
rows = []
for d in DS:
    t = []
    for k in M:
        md = abs(mean(d, MA, k) - mean(d, "main_centralized", k)); sr = sd(d, MA, k) + sd(d, "main_centralized", k)
        t.append(f"{md:.4f} & {sr:.4f} & {'yes' if md < sr else 'no'}")
    rows.append(f"{NAME[d]} & " + " & ".join(t) + r" \\")
put("s_mdstdr", rows)
sw = [(MA, "Default ($P{=}32,\\rho{=}1,\\sigma{=}.22$)"), ("sens_harm16", "$P=16$"), ("sens_harm24", "$P=24$"), ("sens_harm48", "$P=48$"), ("sens_ar90", "AR(1), $\\phi=0.9$"),
      ("sens_dp10", "$\\sigma=0.10$"), ("sens_dp15", "$\\sigma=0.15$"), ("sens_dp30", "$\\sigma=0.30$"), ("sens_rho5", "$\\rho=0.5$"), ("sens_rho20", "$\\rho=2$"), ("sens_rho30", "$\\rho=3$")]
for name, ks in (("s_sweep_error", ("test_rmse", "ta_mia_auc")), ("s_sweep_other", ("auc_pop", "dlg_rmse"))):
    dg = {"test_rmse": 4, "ta_mia_auc": 3, "auc_pop": 3, "dlg_rmse": 2}
    put(name, [l + " & " + " & ".join(f"{val(d, 0, r, k):.{dg[k]}f}" for d in DS for k in ks) + r" \\" for r, l in sw])
rows = []
for R in (1, 5, 10, 20, 40, 75):
    r = MA if R == 20 else f"sens_rank_R{R}"; g = lambda d: REF[f"up_{d}_na0_rho0" if R == 20 else f"rank_{d}_R{R}"]
    rows.append(f"{R} & " + " & ".join(f"{val(d,0,r):.4f}" for d in DS) + " & " + " & ".join(f"{float(g(d)['best_val_rmse']):.4f}" for d in DS) + r" \\")
put("s_rank", rows)
rows = []
for d in DS:
    for a, lab in [("signflip", "Sign flip"), ("gauss", "Gaussian"), ("targeted", "Directional")]:
        for p in (10, 20):
            g = lambda m: fm(val(d, 0, f"byz_{a}_{p}_{m}"))
            q = "" if a == "signflip" else "$^\\ast$"; q2 = "$^\\ast$" if a == "targeted" else ""
            rows.append(f"{NAME[d] if a=='signflip' and p==10 else ''} & {lab if p==10 else ''} & {p}\\% & {val(d,0,MA):.4f} & {g('nodef')} & {g('tatca')} & {g('flft')}{q2} & {g('cwtm')}{q} & {g('med')}{q} & {g('clip')}{q}" + r" \\")
    if d != DS[-1]: rows.append(r"\addlinespace[2pt]")
put("s_poison1020", rows)
rows = []
for a in (10, 20, 30, 40):
    c = CHK["theorem_4_tatca_quarantine"][f"alpha_{a}pct"]
    rows.append(f"{a}\\% & {100*c['byzantine_TP_rate']:.1f} & {100*c['honest_FP_rate']:.1f} & {100*c['tail_item_residual_poison_prob']:.1f}" + r" \\")
put("s_detection", rows)
rows = []
for d in DS:
    a, b = REF[f"up_{d}_na0_rho1"], REF[f"up_{d}_na1_rho1"]; p, q = PUB["table_VI_Base+LB+HF"][d], PUB["table_IV"]["FLFT"][d]
    rows.append(f"{NAME[d]} & {float(a['best_val_rmse']):.4f} / {float(a['best_val_mae']):.4f} & {p[0]:.4f} / {p[1]:.4f} & {float(b['best_val_rmse']):.4f} / {float(b['best_val_mae']):.4f} & {q[0]:.4f} / {q[1]:.4f}" + r" \\")
put("s_reference", rows)
rows = []
for d in DS:
    rows.append(f"{NAME[d]} & " + " & ".join(f"{period_auc(d,P):.3f}" for P in (16, 24, 32, 48)) + f" & {val(d,0,'sens_harm16','ta_mia_auc'):.3f}" + r" \\")
put("s_period", rows)

rows = []
for d in DS:
    rows.append(f"{NAME[d]} & {period_auc(d,16):.3f} & {val(d,0,'sens_harm16','ta_mia_auc'):.3f} & {period_auc(d,32):.3f} & {val(d,0,MA,'ta_mia_auc'):.3f}" + r" \\")
put("period", rows)

# ---- scalar facts quoted in the text
dr = [val(d, f, MA) - val(d, f, "main_flft") for d in DS for f in range(5)]; dm = [val(d, f, MA, M[1]) - val(d, f, "main_flft", M[1]) for d in DS for f in range(5)]
facts = {"wilcoxon_rmse": wilcoxon(dr), "wilcoxon_mae": wilcoxon(dm), "rmse_lower": sum(x < 0 for x in dr), "mae_lower": sum(x < 0 for x in dm)}
for d in DS:
    facts[d] = {"rmse_change_pct": 100 * (mean(d, MA) / mean(d, "main_flft") - 1), "mae_change_pct": 100 * (mean(d, MA, M[1]) / mean(d, "main_flft", M[1]) - 1),
        "flagged_clean": [min(vals(d, MA, "det_byz_frac")), max(vals(d, MA, "det_byz_frac"))],
        "flagged_30": [min(v for a in ("signflip", "gauss", "targeted") for v in vals(d, f"byz_{a}_30_tatca", "det_byz_frac", F3)), max(v for a in ("signflip", "gauss", "targeted") for v in vals(d, f"byz_{a}_30_tatca", "det_byz_frac", F3))],
        "factor_rms_flft": max(vals(d, "main_flft", "rms_trilinear")), "factor_rms_ours": mean(d, MA, "rms_trilinear"), "factor_rms_noanchor": mean(d, "ab_no_anchor", "rms_trilinear"),
        "best_round_cwtm": vals(d, "main_flft_cwtm", "best_round"), "best_round_med": vals(d, "main_flft_med", "best_round"),
        "removed_share": {a: 1 - (mean(d, f"byz_{a}_30_tatca", folds=F3) - mean(d, MA, folds=F3)) / (mean(d, f"byz_{a}_30_nodef", folds=F3) - mean(d, MA, folds=F3)) for a in ("signflip", "gauss", "targeted")}}
json.dump(facts, open(os.path.join(OUT, "facts.json"), "w"), indent=1)
print("tables written to", OUT)
