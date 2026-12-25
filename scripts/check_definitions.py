#!/usr/bin/env python3
"""Check what every table column means, independently of make_tables.py.   usage: check_definitions.py MAIN.tex TABLE_DIR [PLOT_DATA_DIR]

check_values.py regenerates the tables with the same code that wrote them, so it cannot notice that this code uses the wrong
statistic. Here every column is defined once more, as (run, field, folds, average), and every printed cell is recomputed from
the CSV and JSON records and compared by row and column. Plotted data must have the exact axis, shape, and finite values first. The headers in MAIN.tex must name the columns in the same order.
Conditions that a comparison needs (same folds, same decoy ratio, timed rounds, clean reference) are asserted as well."""
import csv, json, math, os, re, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(HERE, "results"); J = lambda n: json.load(open(os.path.join(R, n + ".json")))
main, tab = open(sys.argv[1]).read(), sys.argv[2]; NET = [("Yelp", "yelp"), ("CDs", "cds"), ("Network6a", "net6a"), ("Network7a", "net7a")]
rec = {(r["dataset"], int(r["fold"]), r["run"]): r for r in csv.DictReader(open(os.path.join(R, "runs.csv")))}; assert len(rec) == 748
eff, cli, pub, split, sim = J("efficiency"), J("client_statistics"), J("published_flft"), J("splits_manifest")["datasets"], J("numerical_checks")["theorem_4_tatca_quarantine"]
ref = {r["run"]: r for r in csv.DictReader(open(os.path.join(R, "reference_runs.csv")))}; ALL, THREE, ZERO = (0, 1, 2, 3, 4), (0, 1, 2), (0,); OUR, RM, MA = "main_anchorshield", "test_rmse", "test_mae"
bad = cells = 0
def one(d, f, run, field):
    x = rec[d, f, run][field]; return None if x == "diverged" else float(x)
def avg(d, run, field, folds):
    v = [one(d, f, run, field) for f in folds]; return None if None in v else sum(v) / len(v)
def sdev(d, run, field, folds):
    v = [one(d, f, run, field) for f in folds]; m = sum(v) / len(v); return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5
def read(name):
    out = []
    for line in open(os.path.join(tab, name + ".tex")):
        if "&" not in line: continue
        line = re.sub(r"\\(?:textbf|underline)\{([^{}]*)\}", r"\1", line.strip()[:-2]).replace("$-$", "-").replace("$+$", "+").replace("$\\pm$", "|"); out.append([c.strip() for c in line.split("&")])
    return out
def expect(name, rows):
    """rows: list of (label, [printed strings]); compares shape, labels, and cells."""
    global bad, cells
    got = read(name)
    if len(got) != len(rows): bad += 1; return print("SHAPE", name, len(got), len(rows))
    for g, (label, want) in zip(got, rows):
        lead = len(g) - len(want)
        if " / ".join(x for x in g[:lead] if x) != label: bad += 1; print("ROW", name, g[:lead], label)
        for k, (a, b) in enumerate(zip(g[lead:], want)):
            cells += 1
            if a != b: bad += 1; print(f"DEFINITION {name}: row {label}, column {k + 1}: printed {a}, defined value {b}")
def head(label, names):
    """The last header row of the table with this label, without markers, must be names."""
    global bad
    t = main[main.index("\\label{" + label + "}"):]; h = t[t.index("\\toprule") + 8:t.index("\\midrule")].strip().split("\\\\"); h = [x for x in h if x.strip()][-1]
    h = [re.sub(r"\\cmidrule(?:\([lr]+\))?\{[^}]*\}|\$\^\{?\\?(?:dagger|circ|S)\}?\$|\$\^\\S\$", "", c).strip() for c in h.split("&")]
    if h != names: bad += 1; print("HEADER", label, h, names)
f2, f3, f4 = (lambda x: "none" if x is None else f"{x:.2f}"), (lambda x: "none" if x is None else f"{x:.3f}"), (lambda x: "none" if x is None else f"{x:.1f}" if x > 50 else f"{x:.4f}")
def sg(x): return "none" if x is None else "0.0000" if abs(x) < 5e-5 else f"{x:+.4f}"
minus = lambda a, b: None if a is None or b is None else a - b

# prediction error: held-out folds, mean and standard deviation (n - 1) over the five folds
ms = lambda d, r, k: f"{avg(d, r, k, ALL):.4f}|" + f"{sdev(d, r, k, ALL):.4f}"[1:]
fed = [("Static MF", "main_fedmf"), ("CP + Gaussian noise", "main_dp_flft"), ("Zero-residual filling", "main_fedrecpp"), ("FLFT-style, median", "main_flft_med"), ("FLFT-style, trimmed mean", "main_flft_cwtm"), ("FLFT$^\\dagger$", "main_flft"), ("AnchorShield-FT", OUR)]
expect("accuracy_rerun", [(l, [ms(d, r, k) for _, d in NET for k in (RM, MA)]) for l, r in fed]); expect("accuracy_central", [("Pooled, no noise or filter", [ms(d, "main_centralized", k) for _, d in NET for k in (RM, MA)])])
expect("s_perfold", [(" / ".join(x for x in (n if i == 0 else "", l) if x), [f"{one(d, f, r, k):.4f}" for k in (RM, MA) for f in ALL]) for n, d in NET for i, (l, r) in enumerate((("FLFT$^\\dagger$", "main_flft"), ("Ours", OUR), ("Pooled", "main_centralized")))])
expect("s_mdstdr", [(n, [y for k in (RM, MA) for a, b in [(abs(avg(d, OUR, k, ALL) - avg(d, "main_centralized", k, ALL)), sdev(d, OUR, k, ALL) + sdev(d, "main_centralized", k, ALL))] for y in (f"{a:.4f}", f"{b:.4f}", "yes" if a < b else "no")]) for n, d in NET])
marks = open(os.path.join(tab, "accuracy_rerun.tex")).read().strip().split("\n")          # bold: lowest, underline: second lowest mean, per column
for c in range(8):
    d, k = NET[c // 2][1], (RM, MA)[c % 2]; m = [avg(d, r, k, ALL) for _, r in fed]; o = sorted(range(7), key=lambda i: m[i]); b = [("textbf" in x, "underline" in x) for x in (l.split("&")[c + 1] for l in marks)]
    if [i for i in range(7) if b[i][0]] != [o[0]] or [i for i in range(7) if b[i][1]] != [o[1]]: bad += 1; print("RANK MARKS, column", c + 1)
# membership: per-client AUC averaged over clients, then folds. FLFT and ours: five folds. Redrawn filling: fold 0. Level: no-leakage value of the oriented AUC
head("tab:membership", ["Network", "Residual", "Count", "Count", "Mean/energy", "Residual", "Factor", "Target", "Popularity", "Count", "Lag-1", "Mean/energy", "Level"])
expect("membership", [(n, [f3(avg(d, "main_flft", k, ALL)) for k in ("auc_bias", "cs_mia_auc")] + [f3(avg(d, "ab_naive_hf", k, ZERO)) for k in ("cs_mia_auc", "ta_mia_auc")] + [f3(avg(d, OUR, k, ALL)) for k in ("auc_bias", "auc_fac", "auc_target", "auc_pop", "cs_mia_auc", "lag1_mia_auc", "ta_mia_auc")] + [f3(cli[d]["oriented_level"]["mean"])]) for n, d in NET])
assert all(rec[d, f, OUR]["mia_last_round"] == "140" for _, d in NET for f in ALL)
# inversion: mean over clients of the per-client error. Stronger attack: five folds. Factor-only pair: both on fold 0. Yardstick: guessing the training mean, not the half range
head("tab:inversion", ["Network", "guess", "FLFT", "Ours", "Static MF", "Ours"])
expect("inversion", [(n, [f2(cli[d]["mean_guess"]["rmse"])] + [f2(avg(d, r, "dlg_rmse", ALL)) + " / " + f2(avg(d, r, "dlg_mae", ALL)) for r in ("main_flft", OUR)] + [f2(one(d, 0, r, "dlg_fac_rmse")) for r in ("main_fedmf", OUR)]) for n, d in NET])
# poisoning: folds 0-2 throughout; increases over the clean runs of the same engine on the same folds; marks where the attack differs from ours
head("tab:poisoning", ["Network", "Attack", "Clean", "Plain", "Defense", "$\\Delta$ plain", "$\\Delta$ defense", "RMSE", "$\\Delta$", "Trimmed", "Median", "Clipped"])
star = lambda s, a, engine: s + ("$^\\ast$" if a == "targeted" or (a == "gauss" and engine == "robust") else ""); att = [("Sign flip", "signflip"), ("Gaussian", "gauss"), ("Directional", "targeted")]; rows = []
for n, d in NET:
    c, cf = avg(d, OUR, RM, THREE), avg(d, "main_flft", RM, THREE)
    for i, (l, a) in enumerate(att):
        g = lambda m: avg(d, f"byz_{a}_30_{m}", RM, THREE); rows.append((" / ".join(x for x in (n if i == 0 else "", l) if x), [f4(c), f4(g("nodef")), f4(g("tatca")), sg(minus(g("nodef"), c)), sg(minus(g("tatca"), c)), star(f4(g("flft")), a, "flft"), sg(minus(g("flft"), cf))] + [star(f4(g(m)), a, "robust") for m in ("cwtm", "med", "clip")]))
expect("poisoning", rows); rows = []
for n, d in NET:
    for l, a in att:
        for p in (10, 20):
            g = lambda m: f4(one(d, 0, f"byz_{a}_{p}_{m}", RM)); rows.append((" / ".join(x for x in (n if a == "signflip" and p == 10 else "", l if p == 10 else "", f"{p}\\%") if x), [f4(one(d, 0, OUR, RM)), g("nodef"), g("tatca"), star(g("flft"), a, "flft")] + [star(g(m), a, "robust") for m in ("cwtm", "med", "clip")]))
expect("s_poison1020", rows)
# ablation: change against the full model, five folds, positive when the full model has the lower error
abl = [("No temporal anchor", "ab_no_anchor"), ("No pairwise slot terms", "ab_no_anova"), ("Uniform ridge and step gains", "ab_no_eb_ridge"), ("No block averaging", "ab_no_block_avg"), ("FLFT-style filling, redrawn", "ab_naive_hf"), ("Fixed trimming, no client scores", "ab_fixed_cwtm")]
expect("ablation", [("Full model", [f"{avg(d, OUR, k, ALL):.4f}" for _, d in NET for k in (RM, MA)])] + [(l, [sg(avg(d, r, k, ALL) - avg(d, OUR, k, ALL)) for _, d in NET for k in (RM, MA)]) for l, r in abl])
# cost: seconds per timed round = measured total of the 20-round process / 20, rounded once (not the rounded sec_per_round); both methods at the same decoy ratio; FLFT refines locally only after round 20, so all timed rounds are warm-up. Upload: mean over all clients with links
head("tab:cost", ["Network", "FLFT", "Ours", "FLFT", "Ours", "FLFT", "Ours", "More", "(MiB)"]); sec = lambda d, k: eff["datasets"][d][k]["total_20r_sec"] / eff["rounds_bench"]; assert eff["rounds_bench"] == 20
if "Rounds 1--20" not in main[main.index("\\caption{Cost."):main.index("\\label{tab:cost}")]: bad += 1; print("CAPTION: the cost table must name the timed rounds")
expect("cost", [(n, [f3(sec(d, k)) for k in ("flft_cpp_rho0", "anchorshield_rho0", "flft_cpp_rho1", "anchorshield_rho1_full")] + [f2(cli[d]["upload"]["flft_kib"]), f2(cli[d]["upload"]["ours_kib"]), f"{100 * cli[d]['upload']['share_of_clients_sending_more']:.0f}\\%", f2(4 * (split[d]["max_s"] * 21 + split[d]["max_t"] * 61) / 2 ** 20)]) for n, d in NET])
# sweeps and model estimates: fold 0; the estimate uses the five-fold RMSE of our model as the scale of real residuals
span = {d: split[d]["max_v"] - split[d]["min_v"] for _, d in NET}; est = lambda d, P: 2 / math.pi * math.atan(math.sqrt(1 + P * avg(d, OUR, RM, ALL) ** 2 / (.22 * span[d]) ** 2))
head("tab:period", ["Network", "Estimate", "Measured", "Estimate", "Measured"]); expect("period", [(n, [f3(est(d, 16)), f3(one(d, 0, "sens_harm16", "ta_mia_auc")), f3(est(d, 32)), f3(one(d, 0, OUR, "ta_mia_auc"))]) for n, d in NET])
expect("s_period", [(n, [f3(est(d, P)) for P in (16, 24, 32, 48)] + [f3(one(d, 0, "sens_harm16", "ta_mia_auc"))]) for n, d in NET])
sw = [("Default ($P{=}32,\\rho{=}1,\\sigma{=}.22$)", OUR), ("$P=16$", "sens_harm16"), ("$P=24$", "sens_harm24"), ("$P=48$", "sens_harm48"), ("AR(1), $\\phi=0.9$", "sens_ar90"), ("$\\sigma=0.10$", "sens_dp10"), ("$\\sigma=0.15$", "sens_dp15"), ("$\\sigma=0.30$", "sens_dp30"), ("$\\rho=0.5$", "sens_rho5"), ("$\\rho=2$", "sens_rho20"), ("$\\rho=3$", "sens_rho30")]
for _, r in sw:             # the run must have the setting its row names
    c = rec["yelp", 0, r]; assert (float(c["harm_period"]), float(c["dp_sigma"]), float(c["rho"])) == {"sens_harm16": (16, .22, 1), "sens_harm24": (24, .22, 1), "sens_harm48": (48, .22, 1), "sens_ar90": (0, .22, 1), "sens_dp10": (32, .1, 1), "sens_dp15": (32, .15, 1), "sens_dp30": (32, .3, 1), "sens_rho5": (32, .22, .5), "sens_rho20": (32, .22, 2), "sens_rho30": (32, .22, 3)}.get(r, (32, .22, 1))
expect("s_sweep_error", [(l, [y for _, d in NET for y in (f"{one(d, 0, r, RM):.4f}", f3(one(d, 0, r, "ta_mia_auc")))]) for l, r in sw]); expect("s_sweep_other", [(l, [y for _, d in NET for y in (f3(one(d, 0, r, "auc_pop")), f2(one(d, 0, r, "dlg_rmse")))]) for l, r in sw])
expect("s_rank", [(str(k), [f"{one(d, 0, OUR if k == 20 else f'sens_rank_R{k}', RM):.4f}" for _, d in NET] + [f"{float(ref[f'up_{d}_na0_rho0' if k == 20 else f'rank_{d}_R{k}']['best_val_rmse']):.4f}" for _, d in NET]) for k in (1, 5, 10, 20, 40, 75)])
assert all(float(ref[x]["rho"]) == 0 for x in ref if x.startswith("rank_"))        # FLFT rank runs have no filling
pr = lambda x, y: f"{float(x):.4f} / {float(y):.4f}"
expect("s_reference", [(n, [pr(ref[f"up_{d}_na0_rho1"]["best_val_rmse"], ref[f"up_{d}_na0_rho1"]["best_val_mae"]), pr(*pub["table_VI_Base+LB+HF"][d]), pr(ref[f"up_{d}_na1_rho1"]["best_val_rmse"], ref[f"up_{d}_na1_rho1"]["best_val_mae"]), pr(*pub["table_IV"]["FLFT"][d])]) for n, d in NET])
expect("s_detection", [(f"{a}\\%", [f"{100 * sim[f'alpha_{a}pct']['byzantine_TP_rate']:.1f}", f"{100 * sim[f'alpha_{a}pct']['honest_FP_rate']:.1f}", f"{a * (1 - sim[f'alpha_{a}pct']['byzantine_TP_rate']):.1f}"]) for a in (10, 20, 30, 40)])
expect("accuracy_published", [(l, [f"{x:.4f}" for _, d in NET for x in t[d]]) for l, t in (("MetaMF~\\cite{lin2020metamf}", pub["table_IV"]["MetaMF"]), ("FedPerGNN~\\cite{wu2022fedpergnn}", pub["table_IV"]["FedPerGNN"]), ("GLocal\\_K~\\cite{han2021glocal}", pub["table_IV"]["GLocal_K"]), ("FLFT, no activation", pub["table_VI_Base+LB+HF"]), ("FLFT, full", pub["table_IV"]["FLFT"]))])
# plotted points of Figs. 2-5. Each file is first checked as a whole: header, exact x values in order, number of cells per row, finite numbers.
# Only then are its values compared. A file that fails the first step counts as a problem and none of its points as checked.
points = 0; DATA = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "figures", "data"); D4 = [d for _, d in NET]; seen = set()
def dat(name, head, xs):
    """Rows of the plotted table NAME, or [] after a message if it is not exactly the table expected."""
    global bad
    seen.add(name + ".dat"); why, v = None, []; path = os.path.join(DATA, name + ".dat")
    got = [l.split() for l in open(path).read().rstrip("\n").split("\n")] if os.path.exists(path) else []
    if not got: why = "missing or empty"
    elif got[0] != head: why = f"header {got[0]} instead of {head}"
    elif any(len(r) != len(head) for r in got[1:]): why = f"a row without exactly {len(head)} values"
    else:
        try: v = [[float(x) for x in r] for r in got[1:]]
        except ValueError as e: why = str(e)
        if not why and not all(math.isfinite(x) for r in v for x in r): why = "a value that is not finite"
        x = [r[0] for r in v]
        if not why and len(set(x)) != len(x): why = "a repeated x value"
        if not why and len(v) != len(xs): why = f"{len(v)} rows instead of {len(xs)}"
        if not why and any(abs(a - b) > 1e-9 for a, b in zip(x, xs)): why = f"x values {x} instead of {list(xs)}"
    if why: bad += 1; print("PLOTTED DATA", name, "->", why); return []
    return v
def near(name, got, want, tol=6e-5):
    global bad, points
    points += 1
    if want is None or not abs(got - want) <= tol * max(1, abs(want)): bad += 1; print("PLOTTED POINT", name, got, want)      # also true for nan
fold_x = lambda step: [i + 1 + step * (f - 2) for i in range(4) for f in range(5)]
for i, r in enumerate(dat("factor_rms", ["x", "flft", "noanchor", "ours"], fold_x(.05))):
    for x, run in zip(r[1:], ("main_flft", "ab_no_anchor", OUR)): near(f"factor {D4[i // 5]} fold {i % 5} {run}", x / one(D4[i // 5], i % 5, run, "rms_trilinear"), 1)
for r in dat("rank", ["R"] + D4, (1, 5, 10, 20, 40, 75)):
    for d, x in zip(D4, r[1:]): near(f"rank {d} {r[0]}", x, 100 * (one(d, 0, OUR if r[0] == 20 else f"sens_rank_R{int(r[0])}", RM) / one(d, 0, "sens_rank_R1", RM) - 1))
for k, n in ((RM, "pair_rmse"), (MA, "pair_mae")):
    for i, r in enumerate(dat(n, ["x", "pct"], fold_x(.09))): d, q = D4[i // 5], i % 5; near(f"{n} {d} fold {q}", r[1], 100 * (one(d, q, OUR, k) / one(d, q, "main_flft", k) - 1))
    for d, r in zip(D4, dat(n + "_mean", ["x", "pct"], (1, 2, 3, 4))): near(f"{n} mean {d}", r[1], 100 * (avg(d, OUR, k, ALL) / avg(d, "main_flft", k, ALL) - 1))
for r in dat("period_measured", ["P"] + D4, (16, 24, 32, 48)):
    for d, x in zip(D4, r[1:]): near(f"period {d} {r[0]}", x, one(d, 0, {16: "sens_harm16", 24: "sens_harm24", 32: OUR, 48: "sens_harm48"}[int(r[0])], "ta_mia_auc"))
for r in dat("period_model", ["P"] + D4, range(16, 129, 4)):
    for d, x in zip(D4, r[1:]): near(f"model {d} {r[0]}", x, est(d, r[0]))
sd_ = {.1: "sens_dp10", .15: "sens_dp15", .22: OUR, .3: "sens_dp30"}
for r in dat("noise_auc", ["s"] + D4, tuple(sd_)):
    for d, x in zip(D4, r[1:]): near(f"noise AUC {d} {r[0]}", x, one(d, 0, sd_[r[0]], "ta_mia_auc"))
for r in dat("noise_rmse", ["s"] + D4, tuple(sd_)):
    for d, x in zip(D4, r[1:]): near(f"noise RMSE {d} {r[0]}", x, 100 * (one(d, 0, sd_[r[0]], RM) / one(d, 0, "sens_dp10", RM) - 1))
AM = [(a_, m) for a_ in ("signflip", "gauss", "targeted") for m in ("nodef", "tatca")]
for d in D4:
    for r in dat("poison_" + d, ["a"] + [f"{a_}_{m}" for a_, m in AM], (10, 20, 30)):
        for x, (a_, m) in zip(r[1:], AM): near(f"attack {d} {a_} {m} {r[0]}", x, one(d, 0, f"byz_{a_}_{int(r[0])}_{m}", RM) - one(d, 0, OUR, RM))
other = sorted(x for x in os.listdir(DATA) if x.endswith(".dat") and x not in seen)
if other: bad += 1; print("PLOTTED DATA not covered by a check:", other)
if points != 368: bad += 1; print(f"PLOTTED DATA: {points} of 368 points compared")
print(f"{cells} table cells and {points} plotted points checked against their definitions:", "OK" if not bad else f"{bad} problem(s)"); sys.exit(bad > 0)
