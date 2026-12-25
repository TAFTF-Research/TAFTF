"""Optional timing benchmark, Linux only (uses taskset and ps).   usage: cd WORK_DIR && python3 bench_efficiency.py

Not needed to reproduce the paper's tables: the recorded timings are in results/efficiency.json.
Expects compiled engines bin/flft_baseline_opt and bin/anchorshield_ft_v8 and the training and validation files of
fold 0 in data/dev. It never opens held-out files. Runs sequentially on one idle core. Writes efficiency.json in the
current directory and refuses to replace an existing one. The byte counts are computed, not measured."""
import json, os, shutil, subprocess, sys, time

OUT = "efficiency.json"
if not sys.platform.startswith("linux") or not shutil.which("taskset"): sys.exit("refused: this benchmark needs Linux with taskset")
if os.path.lexists(OUT): sys.exit(f"refused: {OUT} already exists here")
DS_META = {
    "yelp":  {"I": 24277, "J": 14437, "K": 8,  "edges_tr": 440571},
    "cds":   {"I": 23342, "J": 18261, "K": 8,  "edges_tr": 388077},
    "net6a": {"I": 12475, "J": 17368, "K": 7,  "edges_tr": 299626},
    "net7a": {"I": 46240, "J": 5699,  "K": 20, "edges_tr": 1493209},
}
FLFT_CFG = {
    "yelp":  (0.0010, 0.10, 0.001),
    "cds":   (0.0010, 0.10, 0.001),
    "net6a": (0.0003, 0.50, 0.010),
    "net7a": (0.0001, 0.10, 0.010),
}

def pick_idle_core():
    out = subprocess.check_output(["ps", "-eo", "psr,pcpu"], text=True)
    busy = set()
    for line in out.splitlines()[1:]:
        p = line.split()
        if len(p) == 2 and float(p[1]) > 20.0:
            busy.add(int(p[0]))
    for c in range(95, -1, -1):
        if c not in busy:
            return c
    return 95

core = pick_idle_core()
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
res = {"host": "single_host_cpu", "pinned_core": core, "rounds_bench": 20, "datasets": {}}

for ds, m in DS_META.items():
    tr = f"data/dev/{ds}/fold_0_train.bin"
    va = f"data/dev/{ds}/fold_0_val.bin"
    eta, lam, lam_b = FLFT_CFG[ds]
    entry = {}
    cmds = {
        "flft_cpp_rho0": f"./bin/flft_baseline_opt --train {tr} --val {va} --rank 20 --rounds 20 --eta {eta} --lam {lam} --lam_b {lam_b} --rho 0.0 --na 0 --seed 42 --patience 0",
        "flft_cpp_rho1": f"./bin/flft_baseline_opt --train {tr} --val {va} --rank 20 --rounds 20 --eta {eta} --lam {lam} --lam_b {lam_b} --rho 1.0 --na 0 --seed 42 --patience 0",
        "anchorshield_rho0": f"./bin/anchorshield_ft_v8 --train {tr} --val {va} --rank 20 --rounds 20 --patience 0 --deg_norm 1 --c_f 0.18 --prior_b 5.0 --loss_mode 1 --huber_d 1.8 --harm_period 32 --cover_mode 0 --rho 0.0 --dp_sigma 0.0 --byz_def 0 --seed 42",
        "anchorshield_rho1_full": f"./bin/anchorshield_ft_v8 --train {tr} --val {va} --rank 20 --rounds 20 --patience 0 --deg_norm 1 --c_f 0.18 --prior_b 5.0 --loss_mode 1 --huber_d 1.8 --harm_period 32 --cover_mode 2 --rho 1.0 --dp_sigma 0.22 --byz_def 2 --trust_thr 3.8 --trim_clean 0.0 --seed 42",
    }
    for k, c in cmds.items():
        t0 = time.perf_counter()
        subprocess.run(["taskset", "-c", str(core)] + c.split(), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dt = time.perf_counter() - t0
        entry[k] = {"total_20r_sec": round(dt, 4), "sec_per_round": round(dt / 20.0, 4)}
    # Analytical estimate, not a measurement. Bytes/client/round (float32 = 4 bytes; FLFT uploads (1+rho)*|Lambda_i|*(R+1) for S,b + (1+rho)*|Lambda_i|*(R+1) for T,c;
    # AnchorShield aggregates temporal grads per active time slice K_i <= |K| -> O(|Lambda_i|*(R+1) + |K_i|*(3R+1)))
    avg_deg = m["edges_tr"] / m["I"]
    R = 20
    # Up + Down bytes (float32)
    flft_up_bytes = (1.0 + 1.0) * avg_deg * (2 * R + 2) * 4.0
    as_up_bytes = (1.0 + 1.0) * avg_deg * (R + 1) * 4.0 + min(m["K"], avg_deg * 2.0) * (3 * R + 1) * 4.0
    entry["comm_bytes_per_client_round"] = {
        "avg_client_edges": round(avg_deg, 2),
        "flft_rho1_upload_bytes": round(flft_up_bytes, 1),
        "anchorshield_rho1_upload_bytes": round(as_up_bytes, 1),
        "upload_reduction_pct": round((1.0 - as_up_bytes / flft_up_bytes) * 100.0, 2),
    }
    res["datasets"][ds] = entry

# Reference Gate-1 Java original LinkedList.removeAll+shuffle timing on CDs (14.28 ms/user = 333.4s/round)
res["java_orig_cds_sec_per_round"] = 333.4
with open(OUT, "x") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
