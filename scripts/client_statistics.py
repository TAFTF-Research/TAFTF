#!/usr/bin/env python3
"""Statistics of the clients behind three displays of the paper.   usage: client_statistics.py WORK_DIR   (needs numpy)

WORK_DIR is a directory made by prepare_splits.py. Only data/dev/*/fold_*_train.bin is read; nothing is written.
The output must equal results/client_statistics.json. Per network:
  upload           a traffic model, not a measurement: fold 0, all clients with training links, rank 20, 32-bit values without indices, decoy ratio 1.
                   FLFT sends 2 (1+rho) d (R+1) numbers, ours (1+rho) d (R+1) + |K_i| (3R+1). |K_i| counts the slots of the
                   client's links and, in expectation, those hit by its d decoys, taken as independent draws from
                   the training slot frequencies (the engine redraws repeated entries and adds 0.1 to each slot count).
  mean_guess       mean over the audited clients of the per-client RMSE and MAE of guessing the training mean for each of the
                   client's training weights. rmse, mae, rmse_fold0: the clients of our inversion audit, the first 500 with at least 3 links.
                   rmse_flft_draws: the first 500 client draws of FLFT with at least 3 links (repeats possible), five folds. These draws
                   are reconstructed from the seed as the executed binary makes them; they are not logged IDs.
                   rmse_static_fold0: the first 400 clients with at least 3 links, fold 0, as in the audit of the static model.
  oriented_level   mean over the audited clients of E max(A, 1-A) for d real and d decoy entries with exchangeable, untied
                   scores; clients as in the 20-round audit: the first 500 with at least 5 links. Exact up to 40 links,
                   normal approximation above."""
import json, math, os, sys
import numpy as np
REC = np.dtype([("u", "<i4"), ("s", "<i4"), ("t", "<i4"), ("v", "<f8")]); RANK = 20; NETWORKS = ("yelp", "cds", "net6a", "net7a"); _LEVEL = {}

def flft_draws(d, n_u, n_s, n_t, seed, need=500):
    """Clients in the order in which flft_baseline.cpp draws them in round 1: java.util.Random after the initialization."""
    mask, a, c = (1 << 48) - 1, 0x5DEECE66D, 0xB; s = (seed ^ a) & mask; steps = (n_u + n_s + n_t + 3) * (RANK + 2); A, C = 1, 0
    while steps:                                            # skip the initialization: RANK + 2 numbers for every row
        if steps & 1: A, C = A * a & mask, (C * a + c) & mask
        a, c = a * a & mask, (a * c + c) & mask; steps >>= 1
    s = (A * s + C) & mask; out = []
    while len(out) < need:
        s = (s * 0x5DEECE66D + 0xB) & mask; b = s >> 17
        if n_u & (n_u - 1) == 0: u = (n_u * b) >> 31
        else:
            u = b % n_u
            if b - u + n_u - 1 >= 1 << 31: continue
        if d[u + 1] >= 3: out.append(u + 1)
    return out

def level(d):
    if d not in _LEVEL:
        if d > 40: _LEVEL[d] = 0.5 + math.sqrt((2 * d + 1) / (12 * d * d)) * math.sqrt(2 / math.pi)
        else:                                               # law of the rank sum of d out of 2d entries
            w = np.zeros((d + 1, 2 * d * d + 1)); w[0, 0] = 1.0
            for rank in range(1, 2 * d + 1):
                for j in range(min(d, rank), 0, -1): w[j, rank:] += w[j - 1, :w.shape[1] - rank]
            a = (np.arange(w.shape[1]) - d * (d + 1) / 2) / (d * d); _LEVEL[d] = float((w[d] * np.maximum(a, 1 - a)).sum() / w[d].sum())
    return _LEVEL[d]

def network(work, ds):
    guess, lev, draws = [], [], []
    for fold in range(5):
        with open(os.path.join(work, "data", "dev", ds, f"fold_{fold}_train.bin"), "rb") as f: head = np.frombuffer(f.read(20), "<i4"); f.seek(36); a = np.frombuffer(f.read(), REC)
        assert head[0] == 0x464C4654 and head[1] == len(a); n_u, n_t = int(head[2]), int(head[4])
        d = np.bincount(a["u"], minlength=n_u + 1); v = a["v"][np.argsort(a["u"], kind="stable")]; at = np.r_[0, np.cumsum(d)]; mu = a["v"].mean()
        rmse = lambda who: float(np.mean([math.sqrt(((v[at[i]:at[i] + d[i]] - mu) ** 2).mean()) for i in who]))
        draws.append(rmse(flft_draws(d, n_u, int(head[3]), n_t, 42 + fold)))
        if fold == 0: static = rmse(np.flatnonzero(d >= 3)[:400])
        e = [v[at[i]:at[i] + d[i]] - mu for i in np.flatnonzero(d >= 3)[:500]]
        guess.append((np.mean([math.sqrt((x * x).mean()) for x in e]), np.mean([np.abs(x).mean() for x in e])))
        lev.append(np.mean([level(int(x)) for x in d[np.flatnonzero(d >= 5)[:500]]]))
        if fold == 0:
            i = np.flatnonzero(d); x = d[i].astype(float); own = np.zeros((n_u + 1, n_t + 1), bool); own[a["u"], a["t"]] = True
            p = np.bincount(a["t"], minlength=n_t + 1) / len(a); slots = np.where(own[i, 1:], 1.0, 1 - (1 - p[1:]) ** x[:, None]).sum(1)
            flft = 4 * x * (RANK + 1); ours = 2 * x * (RANK + 1) + slots * (3 * RANK + 1); kib = 4 / 1024
            up = {"clients": len(i), "mean_links": round(float(x.mean()), 4), "median_links": float(np.median(x)), "mean_slots": round(float(slots.mean()), 4), "flft_kib": round(float(flft.mean() * kib), 4),
                  "ours_kib": round(float(ours.mean() * kib), 4), "share_of_clients_sending_more": round(float((ours > flft).mean()), 5)}
    g = np.array(guess)
    return {"upload": up, "mean_guess": {"rmse": round(float(g[:, 0].mean()), 5), "mae": round(float(g[:, 1].mean()), 5), "rmse_fold0": round(float(g[0, 0]), 5), "rmse_flft_draws": round(float(np.mean(draws)), 5), "rmse_static_fold0": round(static, 5)},
            "oriented_level": {"mean": round(float(np.mean(lev)), 5), "fold0": round(float(lev[0]), 5)}}

if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    want = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "client_statistics.json"))); got = {ds: network(sys.argv[1], ds) for ds in NETWORKS}
    print(json.dumps(got, indent=1)); print("equal to results/client_statistics.json" if got == want else "DIFFERS from results/client_statistics.json"); sys.exit(got != want)
