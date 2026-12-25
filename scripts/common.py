"""Shared access to results/runs.csv (standard library only)."""
import csv, json, math, os, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
DS = ["yelp", "cds", "net6a", "net7a"]
NAME = {"yelp": "Yelp", "cds": "CDs", "net6a": "Network6a", "net7a": "Network7a"}
SPAN = {"yelp": 4.0, "cds": 4.0, "net6a": 20.0, "net7a": 19.0}   # x_max - x_min
_R = {(r["dataset"], r["fold"], r["run"]): r for r in csv.DictReader(open(os.path.join(RES, "runs.csv")))}
RUNS = _R
REF = {r["run"]: r for r in csv.DictReader(open(os.path.join(RES, "reference_runs.csv")))}
PUB = json.load(open(os.path.join(RES, "published_flft.json")))
EFF = json.load(open(os.path.join(RES, "efficiency.json")))
CHK = json.load(open(os.path.join(RES, "numerical_checks.json")))
REC = json.load(open(os.path.join(RES, "recurrence.json")))           # aggregate counts, from scripts/recurrence.py
NET = json.load(open(os.path.join(RES, "splits_manifest.json")))["datasets"]
CLI = json.load(open(os.path.join(RES, "client_statistics.json")))     # aggregates per network, from scripts/client_statistics.py
AUD = list(csv.DictReader(open(os.path.join(RES, "audit_rounds.csv"))))   # one-round AUCs of all audited rounds

def val(d, f, run, key="test_rmse"):
    """Value of one run; math.inf if no validation round was finite. Missing data is an error, never a default."""
    r = _R[(d, str(f), run)]
    if r[key] == "": raise KeyError(f"no {key} in {d} fold {f} {run}")
    return math.inf if r[key] == "diverged" else float(r[key])

def vals(d, run, key="test_rmse", folds=range(5)):
    return [val(d, f, run, key) for f in folds]

def mean(d, run, key="test_rmse", folds=range(5)):
    v = vals(d, run, key, folds); assert len(v) == len(list(folds)), (d, run, key, len(v))
    return math.inf if math.inf in v else st.mean(v)

def sd(d, run, key="test_rmse", folds=range(5)):
    return st.stdev(vals(d, run, key, folds))

def halfnormal_auc(ratio):
    """AUC of |Y| vs |X| for zero-mean Gaussians with sd ratio sd(Y)/sd(X)."""
    return 2 / math.pi * math.atan(ratio)

def period_auc(d, P, sigma=0.22):
    """Model estimate for a server that averages one full period (Section VI)."""
    s = mean(d, "main_anchorshield")          # held-out RMSE as residual-scale proxy
    sb = sigma * SPAN[d]
    return halfnormal_auc(math.sqrt(1 + P * s * s / (sb * sb)))

def wilcoxon(diff):
    """Exact signed-rank test, no ties/zeros: (W+, one-sided 'less' p, two-sided p)."""
    n = len(diff); order = sorted(range(n), key=lambda i: abs(diff[i])); W = 0
    for rk, i in enumerate(order, 1):
        if diff[i] > 0: W += rk
    M = n * (n + 1) // 2; c = [0] * (M + 1); c[0] = 1
    for i in range(1, n + 1):
        for s in range(M, i - 1, -1): c[s] += c[s - i]
    lo = sum(c[:W + 1]) / 2 ** n; hi = sum(c[W:]) / 2 ** n
    return W, lo, min(1.0, 2 * min(lo, hi))
