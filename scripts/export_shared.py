#!/usr/bin/env python3
"""Rebuild validation-selected server parameters on the registered development splits.

The published engine remains unchanged. The build step instruments a temporary
copy for export. The private client vectors never leave the training process.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "results/test_plan.json").read_text())
DATA = json.loads((ROOT / "results/splits_manifest.json").read_text())["datasets"]
FLAGS = ["-O3", "-march=native", "-std=c++17", "-funroll-loops"]

# The original code only snapshots on validation improvement if a test file
# was supplied. Enable the same snapshot on validation-only runs, then write
# a positive list of *server* arrays. No test file is ever loaded.
EXPORT = r"""
    if (best_round < 1 || best_U.empty() || !anova || !anchor || imp_w != 0.0)
        throw std::runtime_error("No valid server snapshot");
    if (sizeof(double) != 8 || json_out.empty())
        throw std::runtime_error("Expected a binary64 platform and output path");
    const std::string path = json_out + ".shared";
    {
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(reinterpret_cast<const char*>(&mu), sizeof(mu));
        for (const auto* v : {&best_S, &best_b, &best_Tau, &best_P, &best_Q, &best_c})
            file.write(reinterpret_cast<const char*>(v->data()), v->size()*sizeof(double));
        file.close();
    }
    // Reload exactly the exported server arrays and verify with the original
    // in-memory clients. No client states or per-client scores are serialized.
    U = best_U;
    a = best_a;
    {
        std::ifstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.read(reinterpret_cast<char*>(&mu), sizeof(mu));
        for (auto* v : {&S, &b, &Tau, &P, &Q, &c})
            file.read(reinterpret_cast<char*>(v->data()), v->size()*sizeof(double));
    }
    double rr, mm, rc, mc, trms, brms;
    eval_ds(va, false, rr, mm, rc, mc, trms, brms);
    if (!std::isfinite(rr) || !std::isfinite(mm) ||
        std::abs(rr - best_val_rmse) > 1e-10 || std::abs(mm - best_val_mae) > 1e-10)
        throw std::runtime_error("Reloaded validation metrics differ");
"""

def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected engine source layout")
    return text.replace(old, new)

def build(binary):
    src = ROOT / "engines/anchorshield_ft.cpp"
    if digest(src) != PLAN["sha256"]["src_anchorshield_ft"]:
        raise ValueError("The reference engine has changed")
    code = src.read_text()
    code = replace_once(code, "if (has_te) te = load_bin(te_path);",
                        'if (has_te) throw std::runtime_error("Validation only");')
    code = replace_once(code, "if (has_te) {\n                best_U",
                        "{\n                best_U")
    marker = "    double te_rmse = "
    code = replace_once(code, marker, EXPORT + "\n" + marker)
    code = replace_once(code, "        bool need_eval = ",
                        '        if (round % 10 == 0) std::cerr << "round " << round << "\\n";\n'
                        "        bool need_eval = ")
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "export.cpp"
        f.write_text("#include <stdexcept>\n" + code)
        subprocess.run([os.environ.get("CXX", "g++"), *FLAGS, str(f), "-o", str(binary)], check=True)

def export(binary, dev, out, dataset, fold):
    if sys.byteorder != "little":
        raise RuntimeError("A little-endian platform is required")
    ds = DATA[dataset]
    split = ds["folds"][fold]
    if split["fold"] != fold:
        raise ValueError("Unexpected fold order")
    cfg = PLAN["universal_hyperparams"].copy()
    cfg["seed"] += fold
    stem = f"{dataset}_f{fold}"
    out.mkdir(exist_ok=True, parents=True)
    target = out / (stem + ".npz")
    if target.exists():
        raise FileExistsError(target)
    args = [str(binary.resolve())]
    for k, v in cfg.items():
        args.extend(["--" + k, str(v)])
    for part in ("train", "val"):
        path = dev / dataset / f"fold_{fold}_{part}.bin"
        if digest(path) != split[part + "_sha256"]:
            raise ValueError(f"Wrong split: {path.name} for {dataset}")
        args.extend(["--" + part, str(path)])
    with (ROOT / "results/runs.csv").open(newline="") as f:
        ref, = (r for r in csv.DictReader(f) if r["dataset"] == dataset
                and int(r["fold"]) == fold and r["run"] == "main_anchorshield")
    if int(ref["seed"]) != cfg["seed"]:
        raise ValueError("Seed mismatch")
    with tempfile.TemporaryDirectory(dir=out) as folder:
        meta = Path(folder) / "run.json"
        subprocess.run([*args, "--json_out", str(meta)], check=True)
        record = json.loads(meta.read_text())
        if any(k.startswith("test_") for k in record):
            raise RuntimeError("Unexpected evaluation split")
        val = {k: record[k] for k in ("best_round", "best_val_rmse", "best_val_mae")}
        print(stem, val, flush=True)
        if any(float(ref[k]) != v for k, v in val.items()):
            raise ValueError(f"{stem}: validation does not match archived precision")
        ns, nt, r = ds["max_s"]+1, ds["max_t"]+1, cfg["rank"]
        shapes = {"mu": (), "S": (ns,r), "b": (ns,), "tau": (nt,r),
                  "P": (nt,r), "Q": (nt,r), "c": (nt,)}
        params = {}
        with Path(str(meta) + ".shared").open("rb") as f:
            for key, shape in shapes.items():
                v = np.fromfile(f, dtype="<f8", count=int(np.prod(shape))).reshape(shape)
                if not np.isfinite(v).all():
                    raise ValueError(f"Nonfinite {key}")
                params[key] = v
            if f.read(1):
                raise ValueError("Unexpected data after shared arrays")
        tmp = Path(folder) / "verified.npz"
        np.savez_compressed(tmp, **params)
        with np.load(tmp, allow_pickle=False) as z:
            if set(z.files) != set(params) or any(z[k].tobytes() != v.tobytes() for k,v in params.items()):
                raise ValueError("NPZ verification failed")
        os.link(tmp, target)
    print(stem, digest(target), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="task", required=True)
    sub = subs.add_parser("build")
    sub.add_argument("binary", type=Path)
    sub = subs.add_parser("run")
    sub.add_argument("binary", type=Path)
    sub.add_argument("dev", type=Path)
    sub.add_argument("out", type=Path)
    sub.add_argument("dataset", choices=sorted(DATA))
    sub.add_argument("fold", choices=range(5), type=int)
    args = parser.parse_args()
    if args.task == "build":
        build(args.binary)
    else:
        export(args.binary, args.dev, args.out, args.dataset, args.fold)
