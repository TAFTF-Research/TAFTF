#!/usr/bin/env python3
"""Show that check_values.py and check_definitions.py notice small corruptions: valid numbers of the wrong statistic, altered
statements of the paper and its supplement, and damaged plot data.   usage: test_checks.py MAIN.tex TABLE_DIR
supplement.tex must lie beside MAIN.tex. All changes are made in temporary copies."""
import os, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); tex, tab = sys.argv[1:3]
SUP = os.path.join(os.path.dirname(os.path.abspath(tex)), "supplement.tex"); DATA = os.path.join(os.path.dirname(HERE), "figures", "data")
def run(edit=None, script="check_values.py"):
    with tempfile.TemporaryDirectory() as t:
        shutil.copy(tex, t + "/main.tex"); shutil.copy(SUP, t + "/supplement.tex"); shutil.copytree(tab, t + "/tables"); shutil.copytree(DATA, t + "/data")
        if edit: edit(t)
        r = subprocess.run([sys.executable, os.path.join(HERE, script), t + "/main.tex", t + "/tables"] + [t + "/data"] * (script == "check_definitions.py"), capture_output=True, text=True)
        return r.returncode, r.stdout.strip().splitlines()
def sub(path, pattern, new, which):
    def f(t):
        s = open(t + path).read(); m = list(re.finditer(pattern, s)); assert len(m) > which, (path, pattern)
        m = m[which]; open(t + path, "w").write(s[:m.start()] + new + s[m.end():])
    return f
def exchange(a, b):
    """Swap two strings that occur once each, or replace the one that occurs; no number is added or lost."""
    def f(t):
        s = open(t + "/main.tex").read(); assert s.count(a) == 1 and s.count(b) <= 1, (a, b)
        open(t + "/main.tex", "w").write(s.replace(a, "\0").replace(b, a).replace("\0", b))
    return f
def both(f, g): return lambda t: (f(t), g(t))
def rows(name, change):
    """Rewrite the plotted table NAME; change maps its list of lines, header first, to the new list."""
    def f(t):
        p = f"{t}/data/{name}.dat"; old = open(p).read().rstrip("\n").split("\n"); new = change(list(old)); assert new != old, name; open(p, "w").write("\n".join(new) + "\n")
    return f
cell = lambda i, k, v: (lambda L: L[:i] + [" ".join(L[i].split()[:k] + [v] * (v is not None) + L[i].split()[k + 1:])] + L[i + 1:])      # v None: drop the cell
cases = [("unaltered", None, 0),
    ("one of several copies of 0.532", sub("/main.tex", r"0\.532", "0.523", 1), 1),
    ("one copy replaced by another valid number", sub("/main.tex", r"0\.532", "0.784", 1), 1),
    ("one standard deviation in the accuracy table", sub("/accuracy_rerun.tex".replace("/", "/tables/", 1), r"\.0023", ".0032", 0), 1),
    ("one sign in the ablation table", sub("/tables/ablation.tex", r"\$\+\$0\.0126", "$-$0.0126", 0), 1),
    ("one supplement cell", sub("/tables/s_poison1020.tex", r"155\.3", "15.53", 0), 1),
    ("a rounded maximum restated as an inequality", sub("/main.tex", r"the largest difference is 0\.0354, on Network7a", "the values differ by at most 0.0354", 0), 1),
    ("an inequality that no record supports", sub("/main.tex", r"The reductions are largest where", "The reductions are above 1\\% where", 0), 1),
    ("one recurrence rate in the network table", sub("/main.tex", r"53\.4", "79.0", 0), 1),
    ("another measure in place of a recurrence rate", sub("/main.tex", r"53\.4", "83.4", 0), 1),
    ("the recurrence rates of two networks exchanged", exchange("24.6\\%", "53.4\\%"), 1),
    ("two cells of one row of the network table exchanged", exchange("1--5 & 0.4\\%", "0.4\\% & 1--5"), 1),
    ("an exact zero given as a rounded zero", sub("/main.tex", r"1--5 & 0\\%", r"1--5 & 0.0\%", 0), 1),
    ("the time ratio stated for all rounds of FLFT", sub("/main.tex", r"as long as in our FLFT warm-up", "as long as in FLFT", 0), 1),
    ("the scored model said to be a block average in every run", sub("/main.tex", r"validated model with the lowest RMSE", "block average with the lowest RMSE", 0), 1),
    ("the control said to fail on two networks only", sub("/main.tex", r"on all four networks it is worse", "on both rating networks it is worse", 0), 1),
    ("collapse claimed for all runs again", sub("/main.tex", r"In all 20 clean re-runs", "In every re-run", 0), 1),
    ("a five-fold mean restated as a bound on every AUC", sub("/main.tex", r"have mean AUCs of at most", "reach AUCs of at most", 0), 1),
    ("the time ratio extended to untimed rounds", sub("/main.tex", r"this says nothing about later rounds", "later rounds should differ less", 0), 1),
    ("the local trimming trigger left out", sub("/main.tex", r"A local trigger overrides it: .*? becomes 0\.25\. ", "", 0), 1),
    ("no trimming claimed for clean runs", sub("/main.tex", r"below the 3\\% that starts global trimming\. Use of the local trigger was not recorded", r"below the 3\% at which trimming starts", 0), 1),
    # statements of the supplement; the numbers in them, where there are any, also occur elsewhere or have no decimal point
    ("supplement: numbers of the two reference sets exchanged", both(sub("/supplement.tex", r"references: 52 use", "references: 48 use", 0), sub("/supplement.tex", r"The other 48 use", "The other 52 use", 0)), 1),
    ("supplement: held-out scores claimed for all planned runs", sub("/supplement.tex", r"734 have scores", "all have scores", 0), 1),
    ("supplement: malicious clients said to be shared with FLFT", sub("/supplement.tex", r"dagger\$ has other malicious clients", "dagger$ has the same", 0), 1),
    ("supplement: same stopping claimed for the released code and our runs", sub("/supplement.tex", r"Ours take all 200 rounds and report", "Ours do the same and report", 0), 1),
    ("supplement: same filling schedule claimed", sub("/supplement.tex", r"passes the number of the client draw instead", "passes the round as well", 0), 1),
    ("supplement: last blocks said to end with the budget", sub("/supplement.tex", r"their last blocks end at 131 and 155", "their last blocks end at 132 and 156", 0), 1),
    ("supplement: clipping of the autoregressive state left out", sub("/supplement.tex", r"clipped to \$\[-3,3\]\$, ", "", 0), 1),
    ("supplement: one cohort's guess given for another", sub("/supplement.tex", r"for the FLFT\$\^\\dagger\$ draws", "for our clients", 0), 1),
    ("supplement: folds of one guess exchanged", sub("/supplement.tex", r"for the static ones \(fold 0\)", "for the static ones (five folds)", 0), 1),
    ("supplement: runs without a score counted as all failures", sub("/supplement.tex", r"Under attack, 23 runs", "Under attack, 14 runs", 0), 1),
    ("supplement: assumption of the no-leakage level left out", sub("/supplement.tex", r" for exchangeable scores without ties", "", 0), 1),
    ("supplement: last-round share called a detection rate", sub("/supplement.tex", r"is no detection rate", "is the detection rate", 0), 1)]
wrong = [("tables as they are", None, 0),            # each value below is a correct number of another statistic
    ("upload of one client of average degree for the mean over clients", sub("/tables/cost.tex", r"4\.16", "4.88", 0), 1),
    ("a time rounded twice", sub("/tables/cost.tex", r"0\.125", "0.124", 0), 1),
    ("times at the two decoy ratios exchanged", sub("/tables/cost.tex", r"0\.050 & 0\.229 & 0\.150", "0.150 & 0.229 & 0.050", 0), 1),
    ("five-fold mean beside a fold-0 control", sub("/tables/inversion.tex", r"& 2\.63", "& 2.64", 0), 1),
    ("half range for the error of guessing the mean", sub("/tables/inversion.tex", r"Yelp & 1\.15", "Yelp & 2.00", 0), 1),
    ("oriented AUC and its level without leakage exchanged", sub("/tables/membership.tex", r"0\.784 & 0\.597", "0.597 & 0.784", 0), 1),
    ("five-fold clean error beside attacks on three folds", sub("/tables/poisoning.tex", r"0\.8497", "0.8481", 0), 1),
    ("two columns renamed", sub("/main.tex", r"Static MF & Ours\\\\\\midrule", r"Ours & Static MF\\\midrule", 0), 1),
    ("the timed rounds not named", sub("/main.tex", r"Mean of Rounds 1--20 with Setup", "Mean of 20 Rounds with Setup", 0), 1),
    ("plot data: last period missing", rows("period_measured", lambda L: L[:-1]), 1),
    ("plot data: one coordinate missing", rows("period_measured", cell(4, 4, None)), 1),
    ("plot data: one value nan", rows("period_measured", cell(4, 4, "nan")), 1),
    ("plot data: one value inf", rows("noise_auc", cell(2, 1, "inf")), 1),
    ("plot data: P = 16 twice, P = 48 missing, same number of rows", rows("period_measured", lambda L: L[:-1] + [L[1]]), 1),
    ("plot data: an extra copy of a row", rows("rank", lambda L: L + [L[-1]]), 1),
    ("plot data: a shifted axis value", rows("period_measured", cell(4, 0, "40")), 1),
    ("plot data: two rows exchanged", rows("poison_net7a", lambda L: [L[0], L[2], L[1], L[3]]), 1),
    ("plot data: two column names exchanged", rows("noise_auc", lambda L: [L[0].replace("yelp cds", "cds yelp")] + L[1:]), 1),
    ("plot data: folds cut off after three networks", rows("factor_rms", lambda L: L[:16]), 1),
    ("plot data: model curve cut off", rows("period_model", lambda L: L[:20]), 1),
    ("plot data: an extra value in a row", rows("pair_rmse", lambda L: L[:3] + [L[3] + " 0.1"] + L[4:]), 1),
    ("plot data: header only", rows("noise_rmse", lambda L: L[:1]), 1),
    ("plot data: a file missing", lambda t: os.remove(t + "/data/pair_mae_mean.dat"), 1),
    ("plot data: one altered value", rows("poison_yelp", lambda L: [L[0], " ".join([L[1].split()[0], "0.5"] + L[1].split()[2:])] + L[2:]), 1)]
ok = True
for name, edit, want in cases:
    rc, out = run(edit); good = (rc != 0) == bool(want); ok &= good
    print("PASS" if good else "FAIL", "|", name, "->", "accepted" if rc == 0 else "rejected: " + out[0])
for name, edit, want in wrong:
    rc, out = run(edit, "check_definitions.py"); good = (rc != 0) == bool(want); ok &= good
    print("PASS" if good else "FAIL", "| definitions:", name, "->", "accepted" if rc == 0 else "rejected: " + out[0])
print(sum(w for _, _, w in cases + wrong), "corruptions tested:", "all rejected" if ok else "AT LEAST ONE FAILURE"); sys.exit(not ok)
