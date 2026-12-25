#!/usr/bin/env python3
"""Flatten per-run JSON receipts into results/runs.csv (standard library only).

usage: collect_runs.py RECEIPT_DIR OUT_CSV [reference|rounds]
With 'reference', RECEIPT_DIR holds the 100 reference runs of the C++ program for FLFT (several variants), written to a separate file: 48 on the
original split, selected on its test file, and 52 on the training and validation links of fold 0. Neither kind is a held-out result.
Non-finite values become empty cells, so an empty rms_trilinear marks an FLFT run that ended with non-finite values.
With 'rounds', OUT_CSV receives the one-round AUCs of every audited round of the two main methods, not only the last."""
import csv, glob, json, os, re, sys

NUM = ["test_rmse", "test_mae", "best_val_rmse", "best_val_mae", "best_round", "rms_trilinear",
       "det_byz_frac", "cs_mia_auc", "ta_mia_auc", "lag1_mia_auc", "dlg_rmse", "dlg_mae",
       "dlg_fac_rmse", "dlg_fac_mae", "gr_mia_bias", "gr_mia_fac"]
MIA = ["auc_bias", "auc_fac", "auc_target", "auc_pop", "auc_early", "auc_worst"]
CFG = ["rank", "rho", "harm_period", "dp_sigma", "na", "centralized", "seed"]

def load(p):
    txt = re.sub(r":\s*-?(?:inf|nan)\b", ": null", open(p).read(), flags=re.I)
    return json.loads(txt)

def rounds(src, out):
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dataset", "fold", "run", "round", "clients"] + MIA); n = 0
        for p in sorted(glob.glob(os.path.join(src, "*_main_anchorshield.json")) + glob.glob(os.path.join(src, "*_main_flft.json"))):
            d, k, run = re.match(r"(yelp|cds|net6a|net7a)_f(\d)_(.+)\.json$", os.path.basename(p)).groups()
            for m in load(p)["mia_rounds"]: w.writerow([d, k, run, m["round"], m["n"]] + [m.get(x, "") for x in MIA]); n += 1
    print(n, "audited rounds ->", out)

def main():
    src, out = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3 and sys.argv[3] == "rounds": return rounds(src, out)
    ref = len(sys.argv) > 3
    rows = []
    for p in sorted(glob.glob(os.path.join(src, "*.json"))):
        n = os.path.basename(p)[:-5]
        m = re.match(r"(yelp|cds|net6a|net7a)_f(\d)_(.+)$", n)
        if ref:
            if n.startswith("jobs"): continue
            m2 = re.search(r"(yelp|cds|net6a|net7a)", n)
            ds, fold, run = m2.group(1), "", n
        elif m: ds, fold, run = m.groups()
        else: continue
        j = load(p)
        r = {"dataset": ds, "fold": fold, "run": run}
        for k in CFG + NUM:
            v = j.get(k)
            r[k] = "" if v is None else v
        if r.get("test_rmse") == -1.0:      # engine code for "no finite validation round"
            r["test_rmse"] = r["test_mae"] = "diverged"
        mr = j.get("mia_rounds") or []
        if mr:
            r["mia_last_round"] = mr[-1]["round"]
            for k in MIA: r[k] = mr[-1].get(k, "")
        rows.append(r)
    cols = ["dataset", "fold", "run"] + CFG + NUM + ["mia_last_round"] + MIA
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, cols, restval=""); w.writeheader(); w.writerows(rows)
    print(len(rows), "runs ->", out)

if __name__ == "__main__": main()
