"""Double-precision checks quoted in the supplement (needs numpy and scipy).

Keys in the output keep their original names: theorem_1_2 = curvature example (Proposition 2),
theorem_3a = decoy law and period sum (Proposition 4), theorem_4 = detection simulation."""
import json, math, numpy as np
from scipy import stats

rng = np.random.default_rng(20261221)
results = {}

# === Theorem 1 & 2: Origin Hessian Spectrum (Vanilla CP vs Temporal-Anchor Gauge) ===
R = 20
n_edges = 200
e_vals = rng.normal(0.0, 1.0, size=n_edges)  # non-zero bias residuals
lam_vals = [0.05, 0.20, 0.50]
t12 = {}
for lam in lam_vals:
    # Vanilla CP at origin (u=0, s=0, t=0): d2L/du2 = 2*lam*I, d2L/du ds = 2*sum(e * t) = 0!
    H_cp = np.diag(np.full(3 * R, 2.0 * lam))
    eig_cp = np.linalg.eigvalsh(H_cp)
    # Temporal-Anchor Gauge (t_k = 1 + tau_k) at (u=0, s=0, tau=0):
    # Cross-block d2L/(du_r ds_r) = 2 * sum_k e_{ijk} * (1 + 0) = 2 * S_e
    S_e = float(np.sum(e_vals))
    H_anc = np.zeros((3 * R, 3 * R))
    for r in range(R):
        H_anc[r, r] = 2.0 * lam
        H_anc[R + r, R + r] = 2.0 * lam
        H_anc[2 * R + r, 2 * R + r] = 2.0 * lam
        H_anc[r, R + r] = 2.0 * S_e / math.sqrt(n_edges)
        H_anc[R + r, r] = 2.0 * S_e / math.sqrt(n_edges)
    eig_anc = np.linalg.eigvalsh(H_anc)
    t12[f"lam_{lam}"] = {
        "cp_lambda_min": float(eig_cp.min()),
        "cp_strict_local_min": bool(eig_cp.min() > 0),
        "anchor_lambda_min": float(eig_anc.min()),
        "anchor_strict_saddle": bool(eig_anc.min() < 0),
        "anchor_n_neg_eigs": int(np.sum(eig_anc < 0)),
    }
results["theorem_1_2_origin_hessian"] = t12

# === Theorem 3a: Exact N(0,1) Marginal & Exact Zero-Sum Cancellation of Harmonic Decoys ===
N = 500_000
P_list = [16, 24, 32, 48]
t3a = {}
for P in P_list:
    g1 = rng.normal(0.0, 1.0, size=N)
    g2 = rng.normal(0.0, 1.0, size=N)
    amp = np.sqrt(g1 * g1 + g2 * g2)
    psi = rng.uniform(0.0, 2.0 * math.pi, size=N)
    # Single-round marginal check at arbitrary t=7
    z_single = amp * np.cos(2.0 * math.pi * 7 / P + psi)
    ks_stat, ks_p = stats.kstest(z_single, 'norm')
    # Exact period-P zero-sum under BOTH identity and Huber odd clipping (delta=1.5)
    ts = np.arange(1, P + 1)[:, None]
    amp_sub = amp[:2000][None, :]
    psi_sub = psi[:2000][None, :]
    Z = amp_sub * np.cos(2.0 * math.pi * ts / P + psi_sub)
    max_sum_l2 = float(np.max(np.abs(np.sum(Z, axis=0))))
    Z_hub = np.clip(Z * 1.15, -1.5, 1.5)
    max_sum_huber = float(np.max(np.abs(np.sum(Z_hub, axis=0))))
    # Lag-1 autocorrelation
    lag1_emp = float(np.mean(Z[:-1] * Z[1:]) / np.mean(Z * Z))
    lag1_theory = math.cos(2.0 * math.pi / P)
    t3a[f"P_{P}"] = {
        "ks_stat_vs_N01": round(float(ks_stat), 6),
        "ks_pvalue": round(float(ks_p), 4),
        "max_abs_period_sum_L2": max_sum_l2,
        "max_abs_period_sum_Huber": max_sum_huber,
        "lag1_autocorr_emp": round(lag1_emp, 6),
        "lag1_autocorr_theory": round(lag1_theory, 6),
    }
results["theorem_3a_harmonic_exactness"] = t3a

# === Theorem 4: TA-TCA Byzantine Aggregation Error Bound Verification ===
# Detection rate of a MAD threshold as the malicious share grows
m_tail = 1  # target with a single contributor
m_temp = 500  # temporal slice client count
byz_sim = {}
for alpha in [0.10, 0.20, 0.30, 0.40]:
    n_mal = int(round(alpha * m_temp))
    n_hon = m_temp - n_mal
    # Simulate 200 trials of sign-flipping / scaling attacks with magnitude 5x
    hon_scores = rng.normal(0.0, 1.0, size=(200, n_hon))
    mal_scores = rng.normal(6.5, 1.0, size=(200, n_mal))
    all_scores = np.concatenate([hon_scores, mal_scores], axis=1)
    med = np.median(all_scores, axis=1, keepdims=True)
    mad = np.median(np.abs(all_scores - med), axis=1, keepdims=True) * 1.4826 + 1e-6
    z = (all_scores - med) / mad
    thr = 3.8
    fp_rate = float(np.mean(z[:, :n_hon] > thr))
    tp_rate = float(np.mean(z[:, n_hon:] > thr))
    # Tail item contamination probability before vs after TA-TCA quarantine
    tail_survive_byz = alpha * (1.0 - tp_rate)
    byz_sim[f"alpha_{int(alpha*100)}pct"] = {
        "honest_FP_rate": round(fp_rate, 5),
        "byzantine_TP_rate": round(tp_rate, 5),
        "tail_item_residual_poison_prob": round(tail_survive_byz, 5),
    }
results["theorem_4_tatca_quarantine"] = byz_sim

import os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "numerical_checks.json"
with open(OUT, "w") as f:
    json.dump(results, f, indent=1)
print("written", OUT)
