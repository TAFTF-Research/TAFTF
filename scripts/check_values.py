#!/usr/bin/env python3
"""Check a manuscript against results/.   usage: check_values.py MAIN.tex TABLE_DIR

1. Every table body is regenerated and compared byte for byte (means, standard deviations, signs).
2. Statements computed from the results must appear in the prose. The network table is compared cell by cell, by row and column.
3. Every number with a decimal point in the prose must be explained, either by a computed statement or by the
   list of settings and external values below, and must occur exactly as often as recorded in quoted_counts.json.
   A single altered copy of a repeated number therefore fails.
4. Maxima are derived from unrounded values together with the network they belong to. Every "at most", "below",
   "within", "above", ... followed by a number must be a true inequality for the unrounded value, or be listed as a definition.
Option --record rewrites quoted_counts.json after an intended change of the text."""
import collections, filecmp, re, subprocess, sys, tempfile
from common import *
args = [a for a in sys.argv[1:] if not a.startswith("--")]
raw = open(args[0]).read(); tex = " ".join(raw.split()); F = json.load(open(os.path.join(args[1], "facts.json")))
MA = "main_anchorshield"; F3 = range(3); bad = 0; n = 0; explained = set()
NUM = re.compile(r"(?<![\w.])\.?\d+(?:\.\d+)+|(?<![\w.])\d+\.\d+")
def need(what, s):
    global bad, n; n += 1; explained.update(NUM.findall(s))
    if s not in tex: bad += 1; print("MISSING", what, "->", s)
INEQ = re.compile(r"(at most|no more than|less than|lower than|smaller than|larger than|more than|below|under|within|above|exceeds?|at least|up to)\s+\$?(\d[\d.{},]*)(\\times10\^\{(-?\d+)\})?")
verified = []
def bound(what, phrase, *values):
    """The phrase must occur, and its inequality must hold for every unrounded value."""
    global bad
    need(what, phrase); verified.append(phrase); m = INEQ.search(phrase); lim = float(m[2].replace("{,}", "").rstrip(".,")) * 10 ** int(m[4] or 0)
    ok = {"at most": lambda v: v <= lim, "no more than": lambda v: v <= lim, "within": lambda v: v <= lim, "up to": lambda v: v <= lim, "at least": lambda v: v >= lim,
          "above": lambda v: v > lim, "exceed": lambda v: v > lim, "exceeds": lambda v: v > lim, "more than": lambda v: v > lim, "larger than": lambda v: v > lim}.get(m[1], lambda v: v < lim)
    for v in values:
        if not ok(v): bad += 1; print("FALSE BOUND", what, phrase, "value", v)
def largest(d2v):
    """(network, signed value) of the largest absolute entry."""
    d = max(d2v, key=lambda k: abs(d2v[k])); return NAME[d], d2v[d]
def unverified(defs):
    global bad
    for m in INEQ.finditer(tex):
        if not any(a <= m.start() < a + len(q) for q in verified + defs for a in [x.start() for x in re.finditer(re.escape(q), tex)]): bad += 1; print("UNVERIFIED BOUND", tex[max(0, m.start() - 50):m.end() + 20])
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_tables.py"), tmp], check=True, stdout=subprocess.DEVNULL)
    tabs = sorted(f for f in os.listdir(tmp))
    for f in tabs:
        q = os.path.join(args[1], f)
        if not os.path.exists(q) or not filecmp.cmp(os.path.join(tmp, f), q, shallow=False): bad += 1; print("TABLE DIFFERS", f)
    extra = sorted(set(x for x in os.listdir(args[1]) if x.endswith(".tex")) - set(tabs))
    if extra: bad += 1; print("UNKNOWN TABLES", extra)
rng = lambda v, f: f"{f(min(v))}--{f(max(v))}"
f2, f3, f4 = (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}"), (lambda x: f"{x:.4f}")
pc = lambda x, k=2: f"{abs(x):.{k}f}\\%"
r = [F[d]["rmse_change_pct"] for d in DS]; m = [F[d]["mae_change_pct"] for d in DS]
need("RMSE change range", f"{min(map(abs,r)):.2f}\\% to {max(map(abs,r)):.2f}\\% below that of FLFT")
fr = [100 * (1 - val(d, f, MA) / val(d, f, "main_flft")) for d in DS for f in range(5)]; need("fold range text", f"ranges from {min(fr):.2f}\\% to {max(fr):.2f}\\%"); assert max(r) < 0 and F["rmse_lower"] == 20 and F["mae_lower"] == 18
need("RMSE changes", f"{pc(r[0])} on Yelp, {pc(r[1])} on CDs, {pc(r[2])} on Network6a, and {pc(r[3])} on Network7a")
need("MAE changes", f"{pc(m[0])}, {pc(m[1])}, and {pc(m[3])} on Yelp, CDs, and Network7a, and is {pc(m[2])}")
assert f"{F['wilcoxon_rmse'][2]:.1e}" == "1.9e-06"
assert f"{F['wilcoxon_mae'][2]:.1e}" == "1.2e-03"
K1 = {"auc_bias": "residual", "auc_fac": "factor", "auc_target": "target", "auc_pop": "popularity"}; o1 = {(d, k): mean(d, MA, k) for d in DS for k in K1}; one = list(o1.values()); w = max(o1, key=o1.get)
need("rmse sign", "RMSE is lower than that of our FLFT re-run on every fold; MAE is higher on one network"); assert [x > 0 for x in m] == [False, False, True, False]; sf = max((float(a_[k]), a_["dataset"], k) for a_ in AUD if a_["run"] == MA for k in K1); assert sf[1:] == w; need("one-round max", f"the largest five-fold mean is {f3(o1[w])}, for {K1[w[1]]} on {NAME[w[0]]} ({f3(sf[0])} on one fold)"); bound("one-round abstract", "have mean AUCs of at most 0.532", *one, *[mean(d, MA, "cs_mia_auc") for d in DS])
K4 = ("auc_bias", "auc_fac", "auc_target", "auc_pop"); rd = {(d, t_, k): st.mean(float(a_[k]) for a_ in AUD if a_["run"] == MA and a_["dataset"] == d and int(a_["round"]) == t_) for d in DS for t_ in (5, 30, 80, 140) for k in K4}
need("one-round, all audited rounds", f"close to 0.5 at all four audited rounds; the largest five-fold mean is {max(rd.values()):.3f}"); assert all(abs(rd[d, 140, k] - mean(d, MA, k)) < 1e-9 for d in DS for k in K4) and len([a_ for a_ in AUD if a_["run"] == MA]) == 80; assert 1 - min(one) < max(one)
fl = [mean(d, "main_flft", "auc_bias") for d in DS]; need("FLFT residual", rng(fl, f3))
ta = [mean(d, MA, "ta_mia_auc") for d in DS]; need("temporal", f"{f3(ta[0])} on Yelp, {f3(ta[1])} on CDs, {f3(ta[2])} on Network6a, and {f3(ta[3])} on Network7a"); need("temporal range", rng(ta, f2))
assert min(val(d, 0, "ab_naive_hf", "ta_mia_auc") for d in DS) > .99
need("period estimates 32", ", ".join(f2(period_auc(d, 32)) for d in DS[:3]) + ", and " + f2(period_auc("net7a", 32)))
h = [val(d, 0, "sens_harm16", "ta_mia_auc") for d in DS]; need("measured 16", f"the value is {f3(h[0])} on Yelp and {f3(h[1])} on CDs"); dr = [f2(a_ - val(d, 0, "sens_harm48", "ta_mia_auc")) for a_, d in zip(h, DS)]; need("period drop", f"lower by {dr[0]} and {dr[1]}, by {dr[3]} on Network7a, and by only {dr[2]} on Network6a"); gap = [period_auc(d, 32) - val(d, 0, MA, "ta_mia_auc") for d in DS]; need("gap at 32", f"oriented values lie {min(gap):.2f} to {max(gap):.2f} below"); need("estimate range", rng([period_auc(d, 32) for d in DS], f2))
g16 = largest({d: period_auc(d, 16) - x for d, x in zip(DS, h)}); need("agreement", f"the largest difference is {abs(g16[1]):.4f}, on {g16[0]}")
need("noise Yelp", f"from {f3(val('yelp',0,'sens_dp10','ta_mia_auc'))} to {f3(val('yelp',0,'sens_dp30','ta_mia_auc'))}"); need("noise CDs", f"from {f3(val('cds',0,'sens_dp10','ta_mia_auc'))} to {f3(val('cds',0,'sens_dp30','ta_mia_auc'))}")
c = {d: 100 * (val(d, 0, "sens_dp30") / val(d, 0, "sens_dp10") - 1) for d in DS}; need("noise cost", f"{c['net6a']:.2f}\\% on Network6a"); bound("noise cost elsewhere", "below 0.05\\% on three networks", *[c[d] for d in DS if d != "net6a"])
ar = [100 * (val(d, 0, "sens_ar90") / val(d, 0, MA) - 1) for d in DS]; need("AR cost", f"{min(ar):.2f}\\% to {max(ar):.2f}\\%"); need("AR auc", rng([val(d, 0, "sens_ar90", "ta_mia_auc") for d in DS], f2))
q = [val("net6a", 0, x) for x in ("sens_rho5", MA, "sens_rho20", "sens_rho30")]; need("rho net6a", f"from {f4(q[0])} at $\\rho=0.5$ to {f4(q[3])} at $\\rho=3$, which is {q[3]-q[1]:.4f} above the default")
for d in ("yelp", "cds", "net7a"):
    z = [val(d, 0, x) for x in ("sens_rho5", MA, "sens_rho20", "sens_rho30")]; bound("rho elsewhere", "by less than 0.2\\%", 100 * (max(z) / min(z) - 1))
need("rho pop", f3(val("cds", 0, "sens_rho5", "auc_pop"))); need("rho pop inv", f3(1 - val("cds", 0, "sens_rho5", "auc_pop")))
iv = lambda run, k, folds=range(5): [mean(d, run, k, folds) for d in DS]
need("inv FLFT", rng(iv("main_flft", "dlg_rmse"), f2)); need("inv ours", rng(iv(MA, "dlg_rmse"), f2)); need("inv MF against ours, both on fold 0", f"yet its error is {rng(iv('main_fedmf', 'dlg_fac_rmse', [0]), f2)}, against {rng(iv(MA, 'dlg_fac_rmse', [0]), f2)} for our protocol (fold 0)")
SG = ("sens_dp10", "sens_dp15", MA, "sens_dp30"); sv = {d: [val(d, 0, x, "dlg_rmse") for x in SG] for d in DS}; fr2 = lambda d: f"from {f2(sv[d][0])} to {f2(sv[d][3])}"
need("inversion against noise", f"{fr2('yelp')} on Yelp, {fr2('net6a')} on Network6a, and {fr2('net7a')} on Network7a, but only {fr2('cds')} on CDs"); assert all(v == sorted(v) for v in sv.values()) and min(sv["cds"]) > SPAN["cds"] / 2
G5, G0 = ([CLI[d]["mean_guess"][k] for d in DS] for k in ("rmse", "rmse_fold0"))      # guessing the training mean for the audited clients
assert all(x < g for x, g in zip(iv("main_flft", "dlg_rmse"), G5)) and [x < g for x, g in zip(iv(MA, "dlg_rmse"), G5)] == [True, False, False, False] and 1 - iv(MA, "dlg_rmse")[0] / G5[0] < .04; need("inversion against the guess", "below that of guessing the public training mean, and 1.11--5.95 for our protocol, near the guess on Yelp and above it elsewhere, also on each audit's own clients (reconstructed for FLFT$^\\dagger$; Section~S8)")
GF, GS = ([CLI[d]["mean_guess"][k] for d in DS] for k in ("rmse_flft_draws", "rmse_static_fold0"))      # the same guess for the clients that the FLFT audit and the static audit used
assert all(x < g for x, g in zip(iv("main_flft", "dlg_rmse"), GF)) and all(val(d, 0, "main_fedmf", "dlg_fac_rmse") > g for d, g in zip(DS, GS)) and all(val(d, 0, MA, "dlg_fac_rmse") > g for d, g in zip(DS, G0)); need("cohort of the guess", "(Factor Only: Fold 0). Guess: Training Mean for Our Clients, Five Folds}")
assert all(val(d, 0, "main_fedmf", "dlg_fac_rmse") > g for d, g in zip(DS, G0)); need("control against the guess", "can miss without any defense: on all four networks it is worse than the guess")
lv = [CLI[d]["oriented_level"]["mean"] for d in DS]; need("level without leakage", f"Without leakage, {f3(lv[0])}, {f3(lv[1])}, {f3(lv[2])}, and {f3(lv[3])} would be expected"); need("level, abstract", f"measures {rng(ta, f2)}, where {rng(lv, f2)} is expected without leakage"); ex = [x - y for x, y in zip(ta, lv)]; assert min(ex[0], ex[1]) > .15 and .05 < ex[3] < .1 and 0 < ex[2] < .02
assert abs(val("net6a", 0, "sens_harm48", "ta_mia_auc") - CLI["net6a"]["oriented_level"]["fold0"]) < .002; need("Network6a at P = 48", "and by only 0.04 on Network6a, down to that level")
fl_ = {(d, x): 100 * val(d, 0, x, "det_byz_frac") for d in DS for x in ("sens_dp10", "sens_dp15", MA, "sens_dp30", "sens_rho5", "sens_rho20", "sens_rho30", "sens_harm16", "sens_harm24", "sens_harm48", "sens_ar90")}
assert {k for k, x in fl_.items() if x > 3} == {("net6a", "sens_dp10"), ("net6a", "sens_dp15"), ("net6a", "sens_rho30")}; need("trimming inside the noise sweep", f"where global trimming was also active in the last round at $\\sigma=0.10$ and 0.15 ({fl_['net6a', 'sens_dp10']:.1f}\\% and {fl_['net6a', 'sens_dp15']:.1f}\\% of clients flagged)")
br = {m_: [int(val(d, f, m_, "best_round")) for d in DS for f in range(5)] for m_ in ("main_flft_med", "main_flft_cwtm")}; assert all(x[:10] == [120] * 10 and x[15:] == [1] * 5 for x in br.values()); need("round limits", "Both hit the 120-round limit on Yelp and CDs and select round 1 on Network7a")
rb = {d: [int(val(d, f, f"byz_{a_}_30_{m_}", "best_round")) for a_ in ("signflip", "gauss", "targeted") for m_ in ("cwtm", "med", "clip") for f in F3] for d in DS}; rb5 = {d: sum(x <= 5 for x in v) for d, v in rb.items()}; assert min(rb5["net6a"], rb5["net7a"]) > 27 / 2; need("robust variants", "on Network6a and Network7a most are scored within five rounds")
assert all(int(val("net7a", f, "byz_targeted_30_flft", "best_round")) == 1 for f in F3); need("directional FLFT, round", "on Network7a, also in round 1")
OURS = [x for x in RUNS if x[2] in (MA, "main_centralized") or x[2].startswith(("ab_", "sens_")) or x[2].endswith(("_tatca", "_nodef"))]; assert len(OURS) == 388
def block_end(x):                                                   # last round of every complete averaging block
    P_ = int(RUNS[x]["harm_period"]) if x[2] != "main_centralized" else 32; s0 = 16 if x[2] == "sens_ar90" else 12; L_ = P_ or 16; return (int(RUNS[x]["best_round"]) - s0 + 1) % L_ == 0 and int(RUNS[x]["best_round"]) >= s0 + L_ - 1
early = {x: int(RUNS[x]["best_round"]) for x in OURS if x[2] != "ab_no_block_avg" and not block_end(x)}; assert len(early) == 40 and set(early) == {x for x in OURS if x[2].endswith("_nodef") and "gauss" not in x[2]} and max(early.values()) < 43
need("single iterates", f"Under both, plain averaging is scored at one iterate from rounds {min(early.values())}--{max(early.values())}"); need("selection rule", "Before the first block ends, single iterates are validated"); need("selection rule, algorithm", "\\RETURN validated model with the lowest RMSE")
dead = [x for x, r in RUNS.items() if r["test_rmse"] == "diverged"]; assert len(dead) == 14 and all(x[2] in ("byz_signflip_30_flft", "byz_signflip_20_flft") for x in dead)
sg6 = [val("net6a", f, f"byz_{a_}_{p_}_tatca") - val("net6a", f, MA) for a_ in ("signflip", "gauss", "targeted") for p_ in (10, 20) for f in F3]; bound("clean reference on Network6a", f"single defended runs beat it by up to {-min(sg6):.4f}", -min(sg6))
assert all(val(d, f, f"byz_{a_}_{p_}_tatca") > val(d, f, MA) for d in DS if d != "net6a" for a_ in ("signflip", "gauss", "targeted") for p_ in (10, 20, 30) for f in F3)
on = {x for x, r in RUNS.items() if r["dlg_rmse"] != ""}; assert on == {x for x in RUNS if x[2] in (MA, "main_flft") or (x[2].startswith("sens_") and "rank" not in x[2]) or (x[2] == "ab_no_anchor" and x[1] == "0")}      # runs whose inversion audit drew from the training generator
need("random numbers", "clean and attacked runs, and full and ablated models, not all random numbers"); need("random numbers, two servers", "the same engine, attack, malicious clients, and random numbers")
assert all(mean(d, MA, k) < mean(d, "main_centralized", k) for d in ("yelp", "cds") for k in ("test_rmse", "test_mae")); need("pooled, better", "On Yelp and CDs the federated run is slightly better")
def inc(a, m): return [mean(d, f"byz_{a}_30_{m}", folds=F3) - mean(d, MA, folds=F3) for d in DS]
need("signflip no filter", rng(inc("signflip", "nodef"), f3)); need("directional no filter", rng(inc("targeted", "nodef"), f3)); need("filter", rng(inc("signflip", "tatca"), f3)); assert rng(inc("targeted", "tatca"), f3) == rng(inc("signflip", "tatca"), f3)
sh = {a: [100 * F[d]["removed_share"][a] for d in DS] for a in ("signflip", "gauss", "targeted")}; p0 = lambda x: f"{x:.0f}\\%"
need("share sf", rng(sh["signflip"], p0)); need("share dir", rng(sh["targeted"], p0)); need("share gauss", rng(sh["gauss"], p0)); need("share both", rng(sh["signflip"] + sh["targeted"], p0))
need("flagged 30", rng([100 * x for d in DS for x in F[d]["flagged_30"]], lambda x: f"{x:.1f}\\%")); need("flagged clean", rng([100 * x for d in DS for x in F[d]["flagged_clean"]], lambda x: f"{x:.1f}\\%"))
need("gauss net6a", f"({mean('net6a','byz_gauss_30_flft',folds=F3)-mean('net6a','main_flft',folds=F3):.4f} against {inc('gauss','tatca')[2]:.4f})")
assert f4(mean("net7a", "byz_gauss_30_flft", folds=F3) - mean("net7a", "main_flft", folds=F3)) == f4(inc("gauss", "tatca")[3])      ; need("Gaussian, Network7a", "about equally on Network7a")      # equal at four decimals
a = lambda run, d, k="test_rmse": mean(d, run, k) - mean(d, MA, k)
need("ridge", rng([a("ab_no_eb_ridge", d) for d in DS], f4)); need("anchor", f"by {f4(a('ab_no_anchor','net6a'))} on Network6a and {f4(a('ab_no_anchor','net7a'))} on Network7a, by {f4(a('ab_no_anchor','cds'))} on CDs"); need("trim", rng([a("ab_fixed_cwtm", d) for d in DS], f4)); need("naive", f4(-a("ab_naive_hf", "net6a")))
q = largest({d: a("ab_no_anova", d) for d in DS}); need("pairwise terms", f"the largest RMSE change is {f4(abs(q[1]))}, a {'decrease' if q[1] < 0 else 'increase'} on {q[0]}"); assert abs(a("ab_no_block_avg", "cds")) < 5e-5 and f4(mean("cds", "ab_no_block_avg")) == f4(mean("cds", MA)) and min(a("ab_no_block_avg", d) for d in DS if d != "cds") > 5e-5; need("block averaging", "RMSE is higher on three networks and the same to four decimals on CDs")
assert f4(mean("cds", MA, "test_mae")) == f4(PUB["table_IV"]["FLFT"]["cds"][1]); need("equal MAE", "equal to four decimals in the eighth (MAE on CDs)")
ri, an = ({d: a(x, d) for d in DS} for x in ("ab_no_eb_ridge", "ab_no_anchor"))      # attribution stated in the conclusion
assert min(ri.values()) > .004 and 0 < an["net6a"] < ri["net6a"] and an["net7a"] > ri["net7a"] and 0 < an["cds"] < .0015 and abs(an["yelp"]) < 5e-5
need("attribution", "raises RMSE on all four networks; retraining without the temporal anchor raises it mainly where source--target pairs recur")
need("exclusion score", f"approx{3.8 + math.log(20) / 1.5:.3f}"); assert math.exp(-1.5 * (5.8 - 3.8)) < .05 < math.exp(-1.5 * (5.79 - 3.8))
need("error bound", "is 25 on Yelp, CDs, and Network7a and 125 on Network6a"); assert round(.1 / .004) == 25 and round(.5 / .004) == 125
assert mean("yelp", "ab_no_eb_ridge") > mean("yelp", "main_flft") and mean("cds", "ab_no_eb_ridge") > mean("cds", "main_flft")
rk = [100 * (1 - val(d, 0, "sens_rank_R75") / val(d, 0, "sens_rank_R1")) for d in DS]; need("rank low", f"{rk[0]:.2f}\\% and {rk[1]:.2f}\\%"); need("rank high", f"{rk[2]:.2f}\\% and {rk[3]:.2f}\\%")
for d in DS:
    z = [float(REF[f"up_{d}_na0_rho0" if R == 20 else f"rank_{d}_R{R}"]["best_val_rmse"]) for R in (1, 5, 10, 20, 40, 75)]
    bound("rank FLFT intro", "from 1 to 75 changes the error by at most 0.0003", max(z) - min(z)); bound("rank FLFT text", "The best score changes by at most 0.0003 on each network", max(z) - min(z))
cl = [val(d, f, "main_flft", "rms_trilinear") for d in DS for f in range(5)]; assert len(cl) == 20             # clean runs only
bound("collapse intro", "After clean training, the root-mean-square value of the three-way factor term is below $5\\times10^{-12}$ in every fold", *cl); bound("collapse text", "below $4.6\\times10^{-12}$ in all 20 clean runs", *cl)
for x in ("In all 20 clean re-runs, its regularized factor term", "collapses in all 20 clean re-runs", "ended as a bias model in all 20 of our runs"): need("scope of collapse", x)
at = {(d, f, x): float(v) for (d, f, x), v in ((k, r["rms_trilinear"]) for k, r in RUNS.items()) if x.startswith("byz_") and x.endswith("_flft") and v not in ("", "diverged")}
w = max(at, key=at.get); assert "targeted" in w[2]; over = [x for x, r in RUNS.items() if "targeted" in x[2] and x[2].endswith("_flft") and r["rms_trilinear"] == ""]; assert len(over) == 7      # no finite value at the end of training
need("factor term under attack", f"under directional attacks the term reaches {at[w]:.0f} or overflows")
need("factor", f"{F['yelp']['factor_rms_ours']:.3f} on Yelp, {F['cds']['factor_rms_ours']:.3f} on CDs, {F['net6a']['factor_rms_ours']:.2f} on Network6a, and {F['net7a']['factor_rms_ours']:.2f} on Network7a")
S_ = lambda d, k: EFF["datasets"][d][k]["total_20r_sec"] / EFF["rounds_bench"]          # one division of the measured total; sec_per_round in the file is already rounded
t = [S_(d, "anchorshield_rho1_full") / S_(d, "flft_cpp_rho1") for d in DS]; need("time", f"{min(t):.1f}--{max(t):.1f}")
WARM_UP = 20; assert EFF["rounds_bench"] <= WARM_UP      # FLFT refines a local copy only after round 20: the timing sees warm-up rounds only
b = [S_(d, "anchorshield_rho0") / S_(d, "flft_cpp_rho0") for d in DS]; need("time at rho = 0, both without filling", f"($\\rho=0$), our model already takes {min(b):.1f}--{max(b):.1f} times as long")
b = [S_(d, "anchorshield_rho1_full") / S_(d, "anchorshield_rho0") for d in DS]; need("cost of decoys, noise, and defense", f"all three add a factor of {min(b):.1f}--{max(b):.1f}")
SRC = {x: open(os.path.join(ROOT, "engines", x + ".cpp")).read() for x in ("anchorshield_ft", "flft_baseline", "fed_baselines")}
need("timed window", "times rounds 1--20, in which FLFT$^\\dagger$ still fills with client means. Later, its clients also refine a local copy in 20 passes, which we did not time."); need("timed window, abstract", "times as long as in our FLFT warm-up"); assert "if (byz_def == 2 && local_beta < 0.15 && max_abs_b >= 0.98 * srv_cap_b) local_beta = 0.25;" in SRC["anchorshield_ft"] and "if (last_det_byz_frac > 0.03) {" in SRC["anchorshield_ft"] and "if (byz_def == 0 || m <= 2) {" in SRC["anchorshield_ft"]      # two triggers of trimming; the local one is not logged
need("global trimming", "The global rate is $f=0$ if $\\hat\\alpha\\le0.03$ and $\\min(0.38,0.05+0.6\\hat\\alpha)$ otherwise"); need("local trimming", "if a target has more than two entries and a bias gradient reaches 98\\% of the cap, any $f<0.15$, also zero, becomes 0.25"); need("trimming, algorithm", "cap, trim (global or local $f$), average, scale by $1+\\rho$"); need("trimming on clean runs", "below the 3\\% that starts global trimming. Use of the local trigger was not recorded")
need("held-out scores", f"the {len(RUNS)} planned runs, {sum(r['test_rmse'] != 'diverged' for r in RUNS.values())} of which have a held-out score"); need("untimed rounds", "this says nothing about later rounds")
assert "int eff_iter = bug_iter ? iter : round;" in SRC["flft_baseline"] and "bug_iter = 0;" in SRC["flft_baseline"] and "start_hybrid = 20" in SRC["flft_baseline"] and "((rd > 20) ? pr : u_avr[u])" in SRC["fed_baselines"]      # filling switches with the outer round
need("filling schedule", "the released code switches its filling differently (Section~S4)"); need("zero residuals", "half of the uploads are virtual. Their residuals, zero after round 20, pull both rules toward zero")
up = {d: CLI[d]["upload"] for d in DS}; u = [100 * (1 - up[d]["ours_kib"] / up[d]["flft_kib"]) for d in DS]; need("upload over all clients", f"saves {rng(u, p0)} of the total"); need("traffic model", "follow a traffic model: means over clients with links in fold 0, with real and virtual entries and independent decoy slots"); mo = [100 * up[d]["share_of_clients_sending_more"] for d in DS]; need("clients that send more", f"but {rng(mo, p0)} of the clients, those with few links, send more")
for d in DS: x = up[d]; assert abs(x["flft_kib"] * 1024 / 4 - 4 * x["mean_links"] * 21) < .1 and abs(x["ours_kib"] * 1024 / 4 - 2 * x["mean_links"] * 21 - x["mean_slots"] * 61) < .1 and x["clients"] == REC[d]["sources_with_links"] - {"yelp": 3}.get(d, 0)
bc = [NET[d]["max_s"] * 21 / (up[d]["ours_kib"] * 256) for d in DS]; assert 45 < min(bc) < 55 and 350 < max(bc) < 365; need("broadcast", "roughly 50 to 360 times the average upload")
s = CHK["theorem_4_tatca_quarantine"]; need("detection", ", ".join(f"{100*s[f'alpha_{x}pct']['byzantine_TP_rate']:.1f}\\%" for x in (10, 20, 30)) + f", and {100*s['alpha_40pct']['byzantine_TP_rate']:.1f}\\%")
g = REF["up_cds_na0_rho1"], REF["up_cds_na1_rho1"]; need("activation", " to ".join(f"{float(x['best_val_rmse']):.4f}/{float(x['best_val_mae']):.4f}" for x in g))
rp = {d: float(REF[f"up_{d}_na0_rho1"]["best_val_rmse"]) - PUB["table_VI_Base+LB+HF"][d][0] for d in DS}; bound("reference match", "within 0.008 of the published one on every network", *map(abs, rp.values()))
need("mae noise", f"{val('net6a',0,'sens_dp10','test_mae'):.3f} at $\\sigma=0.10$ and {val('net6a',0,MA,'test_mae'):.3f}")
po = [largest({d: mean(d, MA, k) - mean(d, "main_centralized", k) for d in DS}) for k in ("test_rmse", "test_mae")]; assert po[0][0] == po[1][0] == "Network6a" and po[0][1] > 0 < po[1][1]
need("pooled", f"on {po[0][0]}: {f4(po[0][1])} in RMSE, and {mean('net6a',MA,'test_mae'):.4f} against {mean('net6a','main_centralized','test_mae'):.4f} in MAE")
e = val("net6a", 0, "byz_signflip_20_flft"), val("net7a", 0, "byz_signflip_20_flft"); need("finite extremes", f"RMSE of {e[0]:.1f} and {e[1]:.1f}")
assert val("yelp", 0, "byz_signflip_20_flft") == val("cds", 0, "byz_signflip_20_flft") == math.inf and all(val(d, f, "byz_signflip_30_flft") == math.inf for d in DS for f in F3)
need("directional FLFT", f"reaches {mean('net7a', 'byz_targeted_30_flft', folds=F3):.2f}"); need("no difference on MAE order", "FLFT$^\\dagger$ and four of the simplified comparators have a lower MAE on Network6a"); assert mean("net6a", "main_flft", "test_mae") < mean("net6a", MA, "test_mae"); assert sum(mean("net6a", x, "test_mae") < mean("net6a", MA, "test_mae") for x in ("main_fedmf", "main_dp_flft", "main_fedrecpp", "main_flft_med", "main_flft_cwtm")) == 4
sg = [.22 * SPAN[d] for d in DS]; need("noise sd", f"{sg[0]:.2f} on Yelp and CDs, {sg[2]:.2f} on Network6a, and {sg[3]:.2f} on Network7a"); need("scale share", "0.3\\%--0.4\\% of the weight range")
cs = [mean(d, "main_flft", "cs_mia_auc") for d in DS]; need("abstract AUC", f"{min(fl):.2f}--{max(cs):.2f}"); need("count AUC", f"by the number of appearances has {min(cs):.3f}"); assert min(val(d, 0, "ab_naive_hf", "cs_mia_auc") for d in DS) == 1
def share(part, whole): return "0\\%" if part == 0 else f"{100 * part / whole:.1f}\\%"      # "0 %" without a decimal only for an exact zero
def cells(label):
    """Header and body cells of the one table with this label, in printed order."""
    t = re.sub(r"(?<!\\)%.*", "", raw); assert t.count(f"\\label{{{label}}}") == 1; k = t.index(f"\\label{{{label}}}"); t = t[k:t.index("\\end{table", k)]
    row = lambda s: [[" ".join(c.split()) for c in r.split("&")] for r in s.split("\\\\") if r.strip()]
    return row(t[t.index("\\toprule") + 8:t.index("\\midrule")]), row(t[t.index("\\midrule") + 8:t.index("\\bottomrule")])
want = []
for d in DS:            # network table: sizes and weights from the split manifest, recurrence from the slot counts
    c, k = REC[d], NET[d]; h = {int(m): v for m, v in c["pairs_by_number_of_slots"].items()}; N, Q = sum(m * v for m, v in h.items()), sum(h.values())
    assert (N, Q, Q - h[1], 0) == (c["links"], c["pairs"], c["recurring_pairs"], c["rows_repeated_within_a_slot"]) and max(h) <= k["max_t"]
    assert N == k["total"] and all(c["files"][p]["links"] == k["upstream"][p + "_n"] for p in ("train", "test"))
    want.append([NAME[d], f"{k['max_u']:,}", f"{k['max_s']:,}", str(k["max_t"]), f"{N:,}", f"{k['min_v']:.0f}--{k['max_v']:.0f}", share(Q - h[1], Q)]); explained.update(NUM.findall(want[-1][-1]))
head, body = cells("tab:data"); n += 1; columns = ["Network", "$|I|$", "$|J|$", "$|K|$", "$|\\Lambda|$", "Weights", "Recur."]
if head != [columns] or [len(r) for r in body] != [7] * 4: bad += 1; print("NETWORK TABLE: header or shape differs")
else:                   # every cell by row and column, so exchanged entries fail although all numbers still occur
    for r, w in zip(body, want):
        for a_, b_, c in zip(r, w, columns): n += 1; bad += a_ != b_; a_ != b_ and print(f"NETWORK TABLE: row {w[0]}, column {c}: found {a_}, expected {b_}")
need("recurrence definition", "Complete Networks. Recurrence: Share of Distinct Source--Target Pairs with Links in at Least Two Slots")
ps = {d: REC[d]["recurring_pairs"] / REC[d]["pairs"] for d in DS}; assert ps["yelp"] == 0 < ps["cds"] < .005 and min(ps["net6a"], ps["net7a"]) > .2
need("recurrence in words", "Yelp and CDs contain ratings; few or no pairs recur. Network6a and Network7a have wider weight ranges and many recurring pairs."); need("recurrence order", f"Recurrence is most common on {NAME[max(ps, key=ps.get)]}, but")
z = REC["net6a"]; assert NET["net6a"]["max_u"] - z["sources_with_links"] == 1 and all(REC[d]["zero_weight_links"] == 0 for d in DS if d != "net6a") and all(REC[d]["sources_with_links"] == NET[d]["max_u"] for d in DS if d != "net6a") and all(REC[d]["targets_with_links"] == NET[d]["max_s"] for d in DS)
need("Network6a encoding", f"Network6a has one source index without links and {z['zero_weight_links']:,} observed links of weight 0")
unverified(["exceeds 0.5 even without leakage", "AUC exceeds 0.5 on average", "exceeds 1, the origin", "slot scores exceed 5.8", "AUC at least $1-q/2$", "at most $1/2+", "at most $2\\epsilon$"])
sup = os.path.join(os.path.dirname(os.path.abspath(args[0])), "supplement.tex")
if os.path.exists(sup):
    keep, tex, verified[:] = tex, " ".join(open(sup).read().split()), []
    pop = [val(d, 0, x, "auc_pop") for d in DS for x in (MA, "sens_rho20", "sens_rho30")]; need("S popularity", f"between {min(pop):.3f} and {max(pop):.3f}")
    need("S inverted", f"CDs ({val('cds', 0, 'sens_rho5', 'auc_pop'):.3f}) and Network7a ({val('net7a', 0, 'sens_rho5', 'auc_pop'):.3f})")
    need("S folds", f"range from {min(fr):.3f}\\% (CDs, fold 2) to {max(fr):.3f}\\% (Network7a, fold 4)"); assert fr.index(min(fr)) == 7 and fr.index(max(fr)) == 19
    lim = [10**7 // (x * y) for x, y in ((100, 10), (30, 50), (10, 10))]      # floor of 1/(eta lambda), step in 1e-5 and penalty in 1e-2
    need("S group limits", "up to {:,} entries on Yelp and CDs, {:,} on Network6a, and {:,} on Network7a".format(*lim).replace(",", "{,}").replace("CDs{,}", "CDs,").replace("Network6a{,}", "Network6a,"))
    import itertools
    au = [(sum(c) - 15) / 25 for c in itertools.combinations(range(1, 11), 5)]; assert len(au) == 252 and abs(sum(max(x, 1 - x) for x in au) / 252 - .6556) < 1e-4      # law behind client_statistics.level at 5 + 5
    need("S level", f"is {f3(lv[0])} on Yelp, {f3(lv[1])} on CDs, {f3(lv[2])} on Network6a, and {f3(lv[3])} on Network7a (five-fold means)")
    need("S trimming", f"at $\\sigma=0.10$, $\\sigma=0.15$, and $\\rho=3$, with {fl_['net6a', 'sens_dp10']:.1f}\\%, {fl_['net6a', 'sens_dp15']:.1f}\\%, and {fl_['net6a', 'sens_rho30']:.1f}\\% of the clients flagged"); need("S trimming, round", "On Network6a, global trimming was active in the last round at")
    ends = [12 + (n_ - 11) // p_ * p_ - 1 for n_, p_ in ((132, 24), (156, 48))]; need("S last blocks", f"The runs with $P=24$ and $P=48$ train for 132 and 156 rounds; their last blocks end at {ends[0]} and {ends[1]}"); assert all(int(val(d, 0, r_, "best_round")) <= e_ for d in DS for r_, e_ in zip(("sens_harm24", "sens_harm48"), ends))
    assert all(x in SRC["anchorshield_ft"] for x in ("ar_phi * decoys[dp].state_z + ar_innov * rng.normal01()", "std::max(-3.0, std::min(3.0, zn))", "(nd >= 2) ? (sum_z / nd) : 0.0")) and "(de.state_z - mean_z) * emp_sig" in SRC["anchorshield_ft"]; need("S autoregressive decoys", "clipped to $[-3,3]$, subtracts the client mean of two or more decoys, rescales in every round, and averages blocks of 16 rounds from round 16 on")
    ot = [x for (d, t_, k_), x in rd.items() if t_ != 140]; need("S other rounds", f"at rounds 5, 30, and 80, five-fold means also lie between {min(ot):.3f} and {max(ot):.3f}")
    L4 = lambda v: f"{f2(v[0])}, {f2(v[1])}, {f2(v[2])}, and {f2(v[3])}"; assert L4(G0) == L4(G5); need("S guess, three cohorts", f"gives {L4(G0)} for our clients (fold 0 and five folds), {L4(GF)} for the FLFT$^\\dagger$ draws, reconstructed from the seeds (five folds), and {L4(GS)} for the static ones (fold 0)"); SW = ("sens_dp10", "sens_dp15", MA, "sens_dp30", "sens_rho5", "sens_rho20", "sens_rho30", "sens_harm16", "sens_harm24", "sens_harm48", "sens_ar90")
    assert {(d, x) for d, g in zip(DS, G0) for x in SW if val(d, 0, x, "dlg_rmse") < g} == {("yelp", x) for x in SW if x != "sens_dp30"} | {("net7a", "sens_dp10")}; need("S guess, comparison", "the attack is below the guess only on Yelp for $\\sigma<0.30$ and on Network7a for $\\sigma=0.10$")
    need("S robust rounds", f"{rb5['net6a']} of 27 runs of the robust variants on Network6a and {rb5['net7a']} of 27 on Network7a are scored within five rounds")
    fr6 = [int(val("net6a", f, "main_flft", "best_round")) for f in range(5)]; need("S FLFT rounds", f"selects rounds {min(fr6)}--{max(fr6)} of 200 on Network6a"); need("S last block", f"its last block in {sum(int(val(d, f, MA, 'best_round')) == 139 for d in DS for f in range(5))} of 20 runs")
    bound("S better than clean", f"{sum(x < 0 for x in sg6)} of {len(sg6)} defended runs with 10\\% or 20\\% malicious clients beat the clean run of their fold, by up to {-min(sg6):.4f}", -min(sg6))
    need("S single iterates", f"The {len(early)} plain runs under sign flips or directional updates are scored at one iterate from rounds {min(early.values())}--{max(early.values())}, all other runs with block averaging at a block average")
    late = [x for x, r in RUNS.items() if x[2].startswith("byz_") and x[2].endswith("_flft") and r["rms_trilinear"] == ""]; assert set(dead) <= set(late) and all(RUNS[x]["best_round"] != "0" for x in set(late) - set(dead)) and len(late) - len(dead) == 9
    need("S failed runs", f"Under attack, {len(late)} runs of FLFT$^\\dagger$ end with a non-finite validation error. Nine are scored at an earlier round; {len(dead)}, all under sign flips ({sum('30' in x[2] for x in dead)} at 30\\%, two at 20\\% on Yelp and CDs), have no finite round and enter no mean"); need("S flagged share", "stored for the last round only and is no detection rate")
    dv = {x: r for x, r in REF.items() if x.startswith("dev0_")}; nf = [x for x, r in REF.items() if r["rms_trilinear"] == ""]; no = [x for x, r in REF.items() if r["best_round"] == "0"]; assert len(REF) == 100 and len(REF) - len(dv) == 48 and all("_byz_" in x for x in nf) and set(no) <= set(nf) and len(no) == 6
    need("S reference runs", f"{len(dv)} use the training and validation links of fold 0 and enter no result here; {len(nf)} of them, all under attack, end with a non-finite error, six without any finite round. The other {len(REF) - len(dv)} use the original FLFT split."); need("S stopping of the released code", "the released code stops on the test file after five rounds without progress and reports the lowest RMSE and MAE, each from its own round. Ours take all 200 rounds and report the one with the lowest test RMSE")
    need("S filling schedule", "Its filling uses client means through round 20, as published; the released code passes the number of the client draw instead and predicts from the 21st draw of every round on"); need("S assumptions of the level", "who upload as many decoys as links, the expected \\emph{level without leakage}"); need("S law of the level", "by the rank-sum law for exchangeable scores without ties; it is no empirical null and no test"); assert not any(x[2].startswith("byz_") for x in on); need("S audit switch", "the inversion audit, on in the clean main runs of both methods and off under attack, draws from the generator of the noise"); need("S matched runs", "Defended and plain runs of our engine with the same fold, attack, and share of malicious clients also share these clients and all random numbers; FLFT$^\\dagger$ has other malicious clients")
    assert "+ 99991ULL" in SRC["anchorshield_ft"] and "+ 99991ULL" in SRC["fed_baselines"] and "99991" not in SRC["flft_baseline"]      # generator of the malicious clients
    need("S held-out scores", f"Of the {len(RUNS)} planned runs, {len(RUNS) - len(dead)} have scores on \\emph{{held-out}} folds and {len(dead)} have no finite round")
    need("S timing process", "Each time is from one 20-round process on fold 0, with setup and validation, without audits. Our model uses a step decay of 0.994 there, not 0.995 (the step size of FLFT$^\\dagger$ is constant), and stops before its first averaging block ends."); assert "decay" not in SRC["flft_baseline"]
    need("S extremes", f"RMSE of {e[0]:.1f} and {e[1]:.1f}"); need("S rank tests", "$1.9\\times10^{-6}$ for RMSE and $1.2\\times10^{-3}$ for MAE")
    need("S reference", f"the largest RMSE difference is {max(map(abs, rp.values())):.4f}")
    bound("S collapse", "below $5\\times10^{-11}$", *[float(REF[f"up_{d}_na0_rho0" if R == 20 else f"rank_{d}_R{R}"]["rms_trilinear"]) for d in DS for R in (1, 5, 10, 20, 40, 75)])
    gd = [val("net7a", 0, f"byz_gauss_{x}_nodef") - val("net7a", 0, f"byz_gauss_{x}_tatca") for x in (10, 20)]; need("S gauss net7a", f"with plain averaging the error is lower by {f4(-gd[0])}"); assert f4(gd[0]) == f4(gd[1])
    k = CHK["theorem_3a_harmonic_exactness"]["P_32"]; ks = [CHK["theorem_3a_harmonic_exactness"][f"P_{p}"]["ks_pvalue"] for p in (16, 24, 32, 48)]; need("S KS, all periods", f"$p={ks[0]:.2f}$, {ks[1]:.2f}, {ks[2]:.2f}, and {ks[3]:.2f} at $P=16$, 24, 32, and 48"); bound("S decoy sums", "sum to less than $1.5\\times10^{-14}$ over 32 rounds", k["max_abs_period_sum_L2"], k["max_abs_period_sum_Huber"])
    unverified(["and is above 0.5 on average even if", "groups of up to 10{,}000 entries", "below 0.15 and a target bucket", "within 2\\% of the cap", "more than two entries"])
    tex = keep
SETTINGS = """0.45 0.18 0.75 0.22 0.06 0.08 0.09 0.03 0.995 0.3 3.8 5.8 2.2 0.65 0.35 1.5 0.05 0.5 0.6 0.4 0.38 0.15 1.4826 2.97 1.88
4.5 0.004 0.02 0.1 1.6 0.10 0.30 6.5 0.7 0.0 0.6 0.2""".split()     # Table 1, Section 5, worked constants
EXTERNAL = "2.46 2.98".split()                                                        # Table VIII of the FLFT paper
body = raw[raw.index("\\begin{abstract}"):raw.index("\\bibliographystyle")]
body = re.sub(r"\\(?:ref|eqref|label|cite|includegraphics|tablebody|setlength)(?:\[[^]]*\])?\{[^}]*\}(?:\{[^}]*\})?", " ", re.sub(r"(?<!\\)%.*", "", body))
body = re.sub(r"p\{[\d.]+cm\}", " ", body); count = collections.Counter(NUM.findall(body))
for k in sorted(count):
    if k not in explained and k not in SETTINGS and k not in EXTERNAL: bad += 1; print("UNEXPLAINED NUMBER", k, "x", count[k])
qc = os.path.join(RES, "quoted_counts.json")
if "--record" in sys.argv: json.dump(dict(sorted(count.items())), open(qc, "w"), indent=0)
want = json.load(open(qc)) if os.path.exists(qc) else {}
for k in sorted(set(want) | set(count)):
    if want.get(k, 0) != count.get(k, 0): bad += 1; print("COUNT CHANGED", k, "recorded", want.get(k, 0), "found", count.get(k, 0))
print(f"{len(tabs)} table files, {n} statements, {sum(count.values())} decimal numbers checked:", "OK" if not bad else f"{bad} problem(s)"); sys.exit(bad > 0)
