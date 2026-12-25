#!/usr/bin/env python3
"""Verify the release without data access, training or network connections."""
import csv
import hashlib
import json

import numpy as np

from shared_checkpoint import ROOT, DATA, RANK, load_shared, predict


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    reg = json.loads((ROOT / "results/test_plan.json").read_text())
    for part in ("anchorshield_ft", "flft_baseline", "fed_baselines"):
        path = ROOT / "engines" / (part + ".cpp")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == reg["sha256"]["src_" + part], part)
    split_file = ROOT / "results/splits_manifest.json"
    check(hashlib.sha256(split_file.read_bytes()).hexdigest() == reg["sha256"]["splits_manifest"], "splits")
    with (ROOT / "results/runs.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    check(len(runs) == reg["total_jobs"] == 748, "incorrect run count")
    rows = [r for r in runs if r["run"] == "main_anchorshield"]
    check(len(rows) == 20, "incorrect clean-model run count")
    checkpoints = ROOT / "checkpoints"
    meta = json.loads((checkpoints / "manifest.json").read_text())
    want = {f"{d}_f{i}.npz" for d in DATA for i in range(5)}
    check(set(meta["files"]) == want == {p.name for p in checkpoints.glob("*.npz")}, "file set")
    check({r["dataset"] + "_f" + r["fold"] + ".npz" for r in rows} == want, "incomplete run set")
    for row in rows:
        d, fold = row["dataset"], int(row["fold"])
        name = f"{d}_f{fold}.npz"
        entry = meta["files"][name]
        check((entry["dataset"], entry["fold"]) == (d, fold), name)
        check(entry["seed"] == reg["universal_hyperparams"]["seed"] + fold, name)
        check(entry["best_round"] in (43, 75, 107, 139), name)
        for k in ("seed", "best_round", "best_val_rmse", "best_val_mae"):
            check(float(row[k]) == entry[k], f"{name} mismatch in {k}")
        arrays = load_shared(d, fold)
        for k in ("tau", "P", "Q"):
            check(np.max(np.abs(arrays[k][1:].mean(axis=0))) < 1e-10, f"{name} slot centering")
        # This arithmetic check uses no client data. It is not an accuracy score.
        u = np.linspace(-0.41, 0.37, RANK)
        a, j, t = -0.17, DATA[d]["max_s"], 2
        result = predict(arrays, j, t, u, a)
        expected = float(arrays["mu"]) + a + arrays["b"][j] + arrays["c"][t]
        for r, v in enumerate(u):
            s = arrays["S"][j, r]
            expected += v * s * (1 + arrays["tau"][t, r]) + v * arrays["P"][t, r] + s * arrays["Q"][t, r]
        check(abs(expected - result) < 1e-11, f"{name} equation (3)")
    print("Verified 3 engines, split manifest, 748 run records, and 20 shared snapshots.")
    print("Shared arrays, SHA-256 sums, validation records, slot centering and scoring passed.")


if __name__ == "__main__":
    verify()
