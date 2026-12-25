#!/usr/bin/env python3
"""Prepare the five-fold splits in a NEW working directory.   usage: prepare_splits.py SOURCE_DIR NEW_WORK_DIR

SOURCE_DIR holds the public FLFT text files under upstream/extracted/FedLFT_SGD/Data/ and is only read.
NEW_WORK_DIR must not exist in any form (directory, file, or link, dangling or not); its parent must exist.
Everything is checked before anything is created, and no existing file is opened for writing, unlocked, or re-permissioned.

Written to NEW_WORK_DIR/data:
  upstream_bin/<ds>/{train,test}.bin       the original split, used only to check the FLFT re-implementation
  dev/<ds>/fold_{f}_{train,val}.bin        about 72 % and 8 % of the links
  sealed/<ds>/fold_{f}_test.bin            about 20 % of the links; the finished tree is set to mode 000
  splits_manifest.json                     counts and SHA-256 values
Links are divided per client. ID ranges and weight extrema in every file header come from the complete data before
splitting; means, degrees, and slot frequencies are computed by the engines from training links.

Binary format (little-endian): int32 magic=0x464C4654, n_records, max_u, max_s, max_t; float64 min_v, max_v;
then n_records packed records (int32 u, int32 s, int32 t, float64 v), 20 bytes each. Needs numpy."""
import hashlib, json, os, struct, sys
import numpy as np

SOURCE = ROOT = None      # set in main() after all checks
UPSTREAM = {
    "yelp": (
        "upstream/extracted/FedLFT_SGD/Data/yelp/Yelp_Ratings_tr.txt",
        "upstream/extracted/FedLFT_SGD/Data/yelp/Yelp_Ratings_ts.txt",
    ),
    "cds": (
        "upstream/extracted/FedLFT_SGD/Data/cds/CDs_and_Vinyl_O_Ratings_tr.txt",
        "upstream/extracted/FedLFT_SGD/Data/cds/CDs_and_Vinyl_O_Ratings_ts.txt",
    ),
    "net7a": (
        "upstream/extracted/FedLFT_SGD/Data/net7a/networkpackage7a_8_new_tr.txt",
        "upstream/extracted/FedLFT_SGD/Data/net7a/networkpackage7a_8_new_ts.txt",
    ),
    "net6a": (
        "upstream/extracted/FedLFT_SGD/Data/net6a/networkpackage6a_3_new_p70_tr.txt",
        "upstream/extracted/FedLFT_SGD/Data/net6a/networkpackage6a_3_new_p70_ts.txt",
    ),
}

REC_DTYPE = np.dtype([("u", "<i4"), ("s", "<i4"), ("t", "<i4"), ("v", "<f8")], align=False)

def load_txt(relpath):
    p = os.path.join(SOURCE, relpath)
    us, ss, ts, vs = [], [], [], []
    with open(p, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            a, b, c, d = line.split("::")
            us.append(int(a)); ss.append(int(b)); ts.append(int(c)); vs.append(float(d))
    arr = np.empty(len(us), dtype=REC_DTYPE)
    arr["u"] = us; arr["s"] = ss; arr["t"] = ts; arr["v"] = vs
    return arr

def write_bin(path, arr, max_u, max_s, max_t, min_v, max_v, sort_records=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if sort_records:
        order = np.lexsort((arr["t"], arr["s"], arr["u"]))
        arr = arr[order]
    header = struct.pack("<iiiiidd", 0x464C4654, len(arr), int(max_u), int(max_s), int(max_t), float(min_v), float(max_v))
    with open(path, "xb") as f:          # never replaces a file
        f.write(header)
        f.write(arr.tobytes())
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest(), len(arr)

def check_arguments():
    """Refuse anything that could touch existing output. Creates nothing until every check has passed."""
    if len(sys.argv) != 3:
        sys.exit("usage: prepare_splits.py SOURCE_DIR NEW_WORK_DIR")
    source, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    missing = [r for pair in UPSTREAM.values() for r in pair if not os.path.isfile(os.path.join(source, r))]
    if missing:
        sys.exit("refused: missing source files:\n  " + "\n  ".join(missing))
    if os.path.lexists(work):
        sys.exit(f"refused: {work} already exists (or is a link). Choose a new directory; nothing was changed.")
    if not os.path.isdir(os.path.dirname(work)):
        sys.exit("refused: the parent of NEW_WORK_DIR does not exist. Nothing was changed.")
    os.mkdir(work)                              # fails if something appeared in the meantime
    return source, work

def main():
    global SOURCE, ROOT
    SOURCE, ROOT = check_arguments()
    rng = np.random.default_rng(20261221)
    manifest = {"seed": 20261221, "datasets": {}}
    sealed_root = os.path.join(ROOT, "data", "sealed")

    for ds, (tr_rel, ts_rel) in UPSTREAM.items():
        tr = load_txt(tr_rel)
        ts = load_txt(ts_rel)
        all_arr = np.concatenate([tr, ts])
        max_u = int(all_arr["u"].max())
        max_s = int(all_arr["s"].max())
        max_t = int(all_arr["t"].max())
        min_v = float(all_arr["v"].min())
        max_v = float(all_arr["v"].max())

        ds_info = {
            "max_u": max_u, "max_s": max_s, "max_t": max_t,
            "min_v": min_v, "max_v": max_v,
            "total": len(all_arr),
            "upstream": {},
            "folds": [],
        }

        # 1) Upstream 1-fold (preserve exact file order for Java equivalence!)
        up_tr_p = os.path.join(ROOT, "data", "upstream_bin", ds, "train.bin")
        up_ts_p = os.path.join(ROOT, "data", "upstream_bin", ds, "test.bin")
        h_tr, n_tr = write_bin(up_tr_p, tr, max_u, max_s, max_t, min_v, max_v, sort_records=False)
        h_ts, n_ts = write_bin(up_ts_p, ts, max_u, max_s, max_t, min_v, max_v, sort_records=False)
        ds_info["upstream"] = {"train_n": n_tr, "train_sha256": h_tr, "test_n": n_ts, "test_sha256": h_ts}

        # 2) Stratified per-user 5-fold CV
        # Group indices by user
        order_u = np.argsort(all_arr["u"], kind="mergesort")
        u_sorted = all_arr["u"][order_u]
        uniq_u, start_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)
        fold_assign = np.empty(len(all_arr), dtype=np.int8)
        for st, cnt in zip(start_idx, counts):
            idxs = order_u[st:st+cnt].copy()
            rng.shuffle(idxs)
            offset = int(rng.integers(0, 5))
            for k_i, orig_idx in enumerate(idxs):
                fold_assign[orig_idx] = (k_i + offset) % 5

        for f in range(5):
            test_mask = (fold_assign == f)
            test_arr = all_arr[test_mask]
            non_test_arr = all_arr[~test_mask]

            # Inner 90/10 Train/Val stratified per user (always keep >=1 in train if user has >=1)
            ord_nt = np.argsort(non_test_arr["u"], kind="mergesort")
            u_nt = non_test_arr["u"][ord_nt]
            _, st_nt, cnt_nt = np.unique(u_nt, return_index=True, return_counts=True)
            is_val = np.zeros(len(non_test_arr), dtype=bool)
            for st, cnt in zip(st_nt, cnt_nt):
                if cnt <= 1:
                    continue
                idxs = ord_nt[st:st+cnt].copy()
                rng.shuffle(idxs)
                # Expected 10% val, at most cnt-1
                exact = 0.10 * cnt
                n_val = int(np.floor(exact)) + (1 if rng.random() < (exact - np.floor(exact)) else 0)
                n_val = min(n_val, cnt - 1)
                if n_val > 0:
                    is_val[idxs[:n_val]] = True

            val_arr = non_test_arr[is_val]
            train_arr = non_test_arr[~is_val]

            p_tr = os.path.join(ROOT, "data", "dev", ds, f"fold_{f}_train.bin")
            p_va = os.path.join(ROOT, "data", "dev", ds, f"fold_{f}_val.bin")
            p_te = os.path.join(ROOT, "data", "sealed", ds, f"fold_{f}_test.bin")
            ht, nt = write_bin(p_tr, train_arr, max_u, max_s, max_t, min_v, max_v, sort_records=True)
            hv, nv = write_bin(p_va, val_arr, max_u, max_s, max_t, min_v, max_v, sort_records=True)
            he, ne = write_bin(p_te, test_arr, max_u, max_s, max_t, min_v, max_v, sort_records=True)
            ds_info["folds"].append({
                "fold": f,
                "train_n": nt, "val_n": nv, "test_n": ne,
                "train_frac": round(nt / len(all_arr), 4),
                "val_frac": round(nv / len(all_arr), 4),
                "test_frac": round(ne / len(all_arr), 4),
                "train_sha256": ht, "val_sha256": hv, "test_sha256": he,
            })
        manifest["datasets"][ds] = ds_info
        f0 = ds_info["folds"][0]; print(f"[OK] {ds}: total={len(all_arr)}, fold0=({f0['train_n']}/{f0['val_n']}/{f0['test_n']})")

    mpath = os.path.join(ROOT, "data", "splits_manifest.json")
    with open(mpath, "x") as f:
        json.dump(manifest, f, indent=2)
    # Lock sealed test sets physically with chmod 000
    for dirpath, dirnames, filenames in os.walk(sealed_root, topdown=False):
        for fn in filenames:
            os.chmod(os.path.join(dirpath, fn), 0o000)
        os.chmod(dirpath, 0o000)
    print(f"[SEALED] Locked {sealed_root} with chmod 000. Manifest saved to {mpath}")

if __name__ == "__main__":
    main()
