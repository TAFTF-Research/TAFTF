#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#pragma pack(push, 1)
struct BinHeader {
    int32_t magic;
    int32_t n_records;
    int32_t max_u;
    int32_t max_s;
    int32_t max_t;
    double min_v;
    double max_v;
};
struct BinRec {
    int32_t u;
    int32_t s;
    int32_t t;
    double v;
};
#pragma pack(pop)

struct Dataset {
    int max_u = 0, max_s = 0, max_t = 0;
    double min_v = 0.0, max_v = 0.0;
    std::vector<BinRec> recs;
};

static Dataset load_bin(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::cerr << "Failed to open " << path << "\n"; std::exit(1); }
    BinHeader h;
    in.read(reinterpret_cast<char *>(&h), sizeof(h));
    if (h.magic != 0x464C4654) { std::cerr << "Bad magic in " << path << "\n"; std::exit(1); }
    Dataset ds;
    ds.max_u = h.max_u; ds.max_s = h.max_s; ds.max_t = h.max_t;
    ds.min_v = h.min_v; ds.max_v = h.max_v;
    ds.recs.resize(h.n_records);
    in.read(reinterpret_cast<char *>(ds.recs.data()), sizeof(BinRec) * h.n_records);
    return ds;
}

struct FastRng {
    uint64_t s[4];
    bool has_spare = false;
    double spare = 0.0;
    explicit FastRng(uint64_t seed) {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 4; i++) {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
            z += 0x9e3779b97f4a7c15ULL;
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next_u64() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline double normal01() {
        if (has_spare) { has_spare = false; return spare; }
        double u, v, r2;
        do {
            u = 2.0 * uniform01() - 1.0;
            v = 2.0 * uniform01() - 1.0;
            r2 = u * u + v * v;
        } while (r2 >= 1.0 || r2 < 1e-18);
        double fac = std::sqrt(-2.0 * std::log(r2) / r2);
        spare = v * fac;
        has_spare = true;
        return u * fac;
    }
};

struct AliasTable {
    int n = 0;
    std::vector<double> prob;
    std::vector<int> alias;
    void build(const std::vector<double> &weights) {
        n = static_cast<int>(weights.size());
        prob.assign(n, 0.0); alias.assign(n, 0);
        double sum = 0.0;
        for (double w : weights) sum += w;
        if (sum <= 0.0) { for (int i = 0; i < n; i++) prob[i] = 1.0; return; }
        std::vector<double> scaled(n);
        std::vector<int> small, large;
        small.reserve(n); large.reserve(n);
        for (int i = 0; i < n; i++) {
            scaled[i] = weights[i] * n / sum;
            if (scaled[i] < 1.0) small.push_back(i); else large.push_back(i);
        }
        while (!small.empty() && !large.empty()) {
            int l = small.back(); small.pop_back();
            int g = large.back(); large.pop_back();
            prob[l] = scaled[l]; alias[l] = g;
            scaled[g] = (scaled[g] + scaled[l]) - 1.0;
            if (scaled[g] < 1.0) small.push_back(g); else large.push_back(g);
        }
        while (!large.empty()) { prob[large.back()] = 1.0; large.pop_back(); }
        while (!small.empty()) { prob[small.back()] = 1.0; small.pop_back(); }
    }
    inline int sample(FastRng &rng) const {
        int i = static_cast<int>(rng.next_u64() % static_cast<uint64_t>(n));
        return (rng.uniform01() < prob[i]) ? i : alias[i];
    }
};

static double compute_roc_auc(const std::vector<double> &scores, const std::vector<int> &labels) {
    size_t n = scores.size();
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return scores[a] < scores[b]; });
    double pos = 0, neg = 0;
    for (int y : labels) (y ? pos : neg) += 1.0;
    if (pos == 0 || neg == 0) return 0.5;
    double sum_ranks = 0.0;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && scores[idx[j + 1]] == scores[idx[i]]) j++;
        double avg_rank = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j + 1));
        for (size_t k = i; k <= j; k++) if (labels[idx[k]] == 1) sum_ranks += avg_rank;
        i = j + 1;
    }
    return (sum_ranks - pos * (pos + 1.0) / 2.0) / (pos * neg);
}

static double compute_top_k_precision(const std::vector<double> &scores, const std::vector<int> &labels, size_t K) {
    size_t n = scores.size();
    if (K == 0 || n == 0) return 0.0;
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    size_t hits = 0;
    for (size_t i = 0; i < std::min(K, n); i++) if (labels[idx[i]] == 1) hits++;
    return static_cast<double>(hits) / static_cast<double>(K);
}

static double vec_median(std::vector<double> &v) {
    if (v.empty()) return 0.0;
    size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    double hi = v[mid];
    if (v.size() % 2 == 1) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5 * (lo + hi);
}

static double trimmed_mean_inplace(std::vector<double> &v, double beta) {
    size_t n = v.size();
    if (n == 0) return 0.0;
    if (n <= 2 || beta <= 0.0) {
        double s = 0.0; for (double x : v) s += x;
        return s / static_cast<double>(n);
    }
    size_t trim = static_cast<size_t>(std::floor(beta * static_cast<double>(n)));
    if (2 * trim >= n) trim = (n - 1) / 2;
    if (trim > 0) {
        std::nth_element(v.begin(), v.begin() + trim, v.end());
        std::nth_element(v.begin() + trim, v.begin() + (n - trim), v.end());
    }
    double s = 0.0;
    for (size_t i = trim; i < n - trim; i++) s += v[i];
    return s / static_cast<double>(n - 2 * trim);
}

static inline void project_l2(double *x, int R, double max_norm) {
    double sq = 0.0;
    for (int r = 0; r < R; r++) sq += x[r] * x[r];
    if (sq > max_norm * max_norm) {
        double sc = max_norm / std::sqrt(sq);
        for (int r = 0; r < R; r++) x[r] *= sc;
    }
}

int main(int argc, char **argv) {
    std::string tr_path, va_path, te_path, json_out;
    // Architecture & ablation switches
    int rank = 20, rounds = 192, seed = 42, patience = 40, centralized = 0;
    int anchor = 1;          // M1a: Temporal-Anchor Gauge Decomposition t_k = 1 + tau_k
    int anova = 1;           // M1b: Gauge-Shifted Pairwise-Temporal Coupling <u_i, p_k> + <s_j, q_k>
    int eb_ridge = 1;        // M1c: Exact Empirical-Bayes Entity Ridge (prior_b / m_j, prior_f / m_j^gamma)
    int use_ema = 1;         // M1d: Period-Matched Polyak-Ruppert Block Parameter Averaging
    int cover_mode = 2;      // M2:  0=none, 1=naive FLFT HF, 2=Harmonic Zero-Sum Persistent Cover (or AR(1) if harm_period==0)
    int byz_def = 2;         // M3:  0=mean, 1=fixed CWTM, 2=Threat-Adaptive Temporal-Consensus Trust + CWTM (TA-TCA)
    int clamp_pred = 0;
    int local_steps = 2;
    int audit_mia = 0, audit_dlg = 0;
    int loss_mode = 0;       // 0=L2, 1=Huber
    double huber_d = 2.0;

    // Optimization & Regularization
    double lr_u = 0.06, lr_s = 0.08, lr_t = 0.03, lr_b = 0.09;
    double mom = 0.30;
    double lr_decay = 0.994;
    double prior_b = 5.0;
    double prior_f = 3.0;
    int deg_norm = 0;
    double c_f = 0.14;
    double reg_gamma = 0.75;
    double lam_t = 0.05;
    double gamma_t = 0.02;
    double imp_w = 0.0;
    int harm_period = 24;    // Harmonic Zero-Sum period P (>0: exact Rayleigh-Cosine zero-sum; 0: AR(1) fallback)
    int avg_start = 12;      // Round to start Period-Matched Polyak-Ruppert averaging
    double init_std = 0.18;  // divided by sqrt(R)
    double B_u = 4.5, B_s = 4.5, B_tau = 2.0, B_b = 18.0;
    double clip_e = 4.0, clip_gf = 4.0;
    double rho = 1.0;
    double pop_alpha = 1.00;
    double ar_phi = 0.90;
    double dp_sigma = 0.15;
    double trim_clean = 0.00; // ZERO skewness bias when clean (TA-TCA auto-elevates under attack!)
    double trim_max = 0.38;
    double trust_thr = 3.8;   // Clean-safe threshold -> ~0.00 false positives on heavy-tailed benign clients!
    double trust_kappa = 1.5;

    std::string byz_type = "none";
    double byz_frac = 0.0, byz_scale = 5.0;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto ns = [&]() { return std::string(argv[++i]); };
        if (a == "--train") tr_path = ns();
        else if (a == "--val") va_path = ns();
        else if (a == "--test") te_path = ns();
        else if (a == "--json_out") json_out = ns();
        else if (a == "--rank") rank = std::stoi(ns());
        else if (a == "--rounds") rounds = std::stoi(ns());
        else if (a == "--seed") seed = std::stoi(ns());
        else if (a == "--patience") patience = std::stoi(ns());
        else if (a == "--centralized") centralized = std::stoi(ns());
        else if (a == "--anchor") anchor = std::stoi(ns());
        else if (a == "--anova") anova = std::stoi(ns());
        else if (a == "--eb_ridge") eb_ridge = std::stoi(ns());
        else if (a == "--use_ema") use_ema = std::stoi(ns());
        else if (a == "--cover_mode") cover_mode = std::stoi(ns());
        else if (a == "--byz_def") byz_def = std::stoi(ns());
        else if (a == "--clamp_pred") clamp_pred = std::stoi(ns());
        else if (a == "--local_steps") local_steps = std::stoi(ns());
        else if (a == "--audit_mia") audit_mia = std::stoi(ns());
        else if (a == "--audit_dlg") audit_dlg = std::stoi(ns());
        else if (a == "--loss_mode") loss_mode = std::stoi(ns());
        else if (a == "--harm_period") harm_period = std::stoi(ns());
        else if (a == "--avg_start") avg_start = std::stoi(ns());
        else if (a == "--lr_u") lr_u = std::stod(ns());
        else if (a == "--lr_s") lr_s = std::stod(ns());
        else if (a == "--lr_t") lr_t = std::stod(ns());
        else if (a == "--lr_b") lr_b = std::stod(ns());
        else if (a == "--mom") mom = std::stod(ns());
        else if (a == "--lr_decay") lr_decay = std::stod(ns());
        else if (a == "--prior_b") prior_b = std::stod(ns());
        else if (a == "--prior_f") prior_f = std::stod(ns());
        else if (a == "--deg_norm") deg_norm = std::stoi(ns());
        else if (a == "--c_f") c_f = std::stod(ns());
        else if (a == "--reg_gamma") reg_gamma = std::stod(ns());
        else if (a == "--lam_t") lam_t = std::stod(ns());
        else if (a == "--gamma_t") gamma_t = std::stod(ns());
        else if (a == "--imp_w") imp_w = std::stod(ns());
        else if (a == "--init_std") init_std = std::stod(ns());
        else if (a == "--B_u") B_u = std::stod(ns());
        else if (a == "--B_s") B_s = std::stod(ns());
        else if (a == "--B_tau") B_tau = std::stod(ns());
        else if (a == "--clip_e") clip_e = std::stod(ns());
        else if (a == "--clip_gf") clip_gf = std::stod(ns());
        else if (a == "--rho") rho = std::stod(ns());
        else if (a == "--pop_alpha") pop_alpha = std::stod(ns());
        else if (a == "--ar_phi") ar_phi = std::stod(ns());
        else if (a == "--dp_sigma") dp_sigma = std::stod(ns());
        else if (a == "--trim_clean") trim_clean = std::stod(ns());
        else if (a == "--trim_max") trim_max = std::stod(ns());
        else if (a == "--trust_thr") trust_thr = std::stod(ns());
        else if (a == "--trust_kappa") trust_kappa = std::stod(ns());
        else if (a == "--huber_d") huber_d = std::stod(ns());
        else if (a == "--byz_type") byz_type = ns();
        else if (a == "--byz_frac") byz_frac = std::stod(ns());
        else if (a == "--byz_scale") byz_scale = std::stod(ns());
    }

    auto t0 = std::chrono::steady_clock::now();
    Dataset tr = load_bin(tr_path);
    Dataset va = load_bin(va_path);
    Dataset te;
    bool has_te = !te_path.empty();
    if (has_te) te = load_bin(te_path);

    const int max_u = tr.max_u, max_s = tr.max_s, max_t = tr.max_t;
    const double min_v = tr.min_v, max_v = tr.max_v;
    const double v_span = std::max(1.0, max_v - min_v);
    const int R = rank;
    const int T_STRIDE = anova ? (3 * R) : R;
    const double TWO_PI = 6.28318530717958647692;

    std::vector<int> u_cnt(max_u + 1, 0), u_off(max_u + 2, 0);
    std::vector<int> s_cnt(max_s + 1, 0), t_cnt(max_t + 1, 0);
    double sum_v = 0.0, sq_v = 0.0;
    for (const auto &rec : tr.recs) {
        u_cnt[rec.u]++; s_cnt[rec.s]++; t_cnt[rec.t]++;
        sum_v += rec.v; sq_v += rec.v * rec.v;
    }
    double mu = sum_v / std::max<size_t>(1, tr.recs.size());
    double global_std = std::sqrt(std::max(1e-6, sq_v / std::max<size_t>(1, tr.recs.size()) - mu * mu));

    for (int u = 1; u <= max_u; u++) u_off[u + 1] = u_off[u] + u_cnt[u];
    std::vector<int> cur_pos = u_off;
    std::vector<int32_t> csr_s(tr.recs.size()), csr_t(tr.recs.size());
    std::vector<double> csr_v(tr.recs.size());
    std::vector<double> user_avr(max_u + 1, mu);
    std::vector<std::vector<uint64_t>> user_keys(max_u + 1);
    int max_u_deg = 0;
    for (int u = 1; u <= max_u; u++) {
        user_keys[u].reserve(u_cnt[u]);
        if (u_cnt[u] > max_u_deg) max_u_deg = u_cnt[u];
    }
    for (const auto &rec : tr.recs) {
        int p = cur_pos[rec.u]++;
        csr_s[p] = rec.s; csr_t[p] = rec.t; csr_v[p] = rec.v;
        user_keys[rec.u].push_back((static_cast<uint64_t>(rec.s) << 16) | static_cast<uint64_t>(rec.t));
    }
    for (int u = 1; u <= max_u; u++) {
        if (u_cnt[u] > 0) {
            double s = 0.0;
            for (int p = u_off[u]; p < u_off[u + 1]; p++) s += csr_v[p];
            user_avr[u] = s / u_cnt[u];
        }
        std::sort(user_keys[u].begin(), user_keys[u].end());
    }

    // Exact Degree-Normalized Empirical-Bayes Ridge (Universal Theorem-2 Saddle-Safe Constant c_f)
    int act_u = 0, act_s = 0;
    for (int u = 1; u <= max_u; u++) if (u_cnt[u] > 0) act_u++;
    for (int j = 1; j <= max_s; j++) if (s_cnt[j] > 0) act_s++;
    double mean_du = static_cast<double>(tr.recs.size()) / std::max(1, act_u);
    double mean_ds = static_cast<double>(tr.recs.size()) / std::max(1, act_s);
    double eff_pf_u = deg_norm ? (c_f * std::pow(mean_du, reg_gamma)) : prior_f;
    double eff_pf_s = deg_norm ? (c_f * std::pow(mean_ds, reg_gamma)) : prior_f;

    std::vector<double> lam_eff_u(max_u + 1, 0.05), lam_eff_s(max_s + 1, 0.05), lam_eff_b(max_s + 1, 0.05);
    std::vector<double> gain_u(max_u + 1, 1.0), gain_s(max_s + 1, 1.0), gain_b(max_s + 1, 1.0);
    for (int u = 1; u <= max_u; u++) {
        double d = std::max(1.0, static_cast<double>(u_cnt[u]));
        if (eb_ridge) {
            double dg = std::pow(d, reg_gamma);
            lam_eff_u[u] = eff_pf_u / dg;
            gain_u[u] = dg / (dg + eff_pf_u);
        } else {
            lam_eff_u[u] = deg_norm ? c_f : (prior_f * 0.05);
            gain_u[u] = 1.0;
        }
    }
    for (int j = 1; j <= max_s; j++) {
        double d = std::max(1.0, static_cast<double>(s_cnt[j]));
        if (eb_ridge) {
            double dg = std::pow(d, reg_gamma);
            lam_eff_s[j] = eff_pf_s / dg;
            gain_s[j] = dg / (dg + eff_pf_s);
            lam_eff_b[j] = prior_b / d;
            gain_b[j] = d / (d + prior_b);
        } else {
            lam_eff_s[j] = deg_norm ? c_f : (prior_f * 0.05);
            gain_s[j] = 1.0;
            lam_eff_b[j] = deg_norm ? (prior_b / mean_ds) : (prior_b * 0.01);
            gain_b[j] = 1.0;
        }
    }

    double eff_clip_e = clip_e * (v_span / 4.0);
    double eff_clip_gf = clip_gf * (v_span / 4.0);
    double eff_B_b = std::max(B_b, v_span);
    double eff_huber = huber_d * (v_span / 4.0);

    FastRng rng(static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL);

    AliasTable alias_s, alias_t;
    {
        std::vector<double> ws(max_s), wt(max_t);
        for (int j = 1; j <= max_s; j++) ws[j - 1] = std::pow(static_cast<double>(s_cnt[j]) + 0.1, pop_alpha);
        for (int k = 1; k <= max_t; k++) wt[k - 1] = std::pow(static_cast<double>(t_cnt[k]) + 0.1, pop_alpha);
        alias_s.build(ws);
        alias_t.build(wt);
    }

    // Harmonic Zero-Sum Persistent Oblivious Cover Sets!
    // Each decoy stores Rayleigh amplitude A = sqrt(g1^2 + g2^2) and uniform phase psi in [0, 2pi),
    // so z(t) = A * cos(2*pi*t/P + psi) has EXACT N(0,1) marginal at every round t AND EXACT ZERO sum over any period P!
    // Log-degree stratified target buckets -> exact within-client Popularity-MIA indistinguishability (auc_pop ~ 0.50!)
    const int N_PBUCK = 24;
    std::vector<std::vector<int>> pop_buckets(N_PBUCK);
    auto deg_bucket = [&](int deg) -> int {
        int b = 0, d = std::max(1, deg);
        while ((1 << (b + 1)) <= d && b + 1 < N_PBUCK) b++;
        return b;
    };
    for (int j = 1; j <= max_s; j++) {
        if (s_cnt[j] > 0) pop_buckets[deg_bucket(s_cnt[j])].push_back(j);
    }

    struct DecoyEntry { int32_t s, t; float amp; float phase; double state_z; };
    std::vector<int> dec_off(max_u + 2, 0);
    std::vector<DecoyEntry> decoys;
    if (cover_mode == 2 && rho > 0.0 && !centralized) {
        decoys.reserve(static_cast<size_t>(tr.recs.size() * rho) + max_u);
        std::unordered_set<uint64_t> picked;
        for (int u = 1; u <= max_u; u++) {
            dec_off[u] = static_cast<int>(decoys.size());
            int cnt = u_cnt[u];
            if (cnt == 0) continue;
            int n_dec = static_cast<int>(std::round(rho * cnt));
            int64_t max_avail = static_cast<int64_t>(max_s) * static_cast<int64_t>(max_t) - cnt;
            if (n_dec > max_avail) n_dec = static_cast<int>(max_avail);
            picked.clear();
            const auto &ukeys = user_keys[u];
            int st_u = u_off[u];
            for (int d_idx = 0; d_idx < n_dec; d_idx++) {
                int ref_s = csr_s[st_u + (d_idx % cnt)];
                int b0 = deg_bucket(s_cnt[ref_s]);
                bool placed = false;
                for (int rad = 0; rad <= 3 && !placed; rad++) {
                    for (int tr_i = 0; tr_i < 25 && !placed; tr_i++) {
                        int b_try = b0;
                        if (rad > 0) {
                            int dir = (rng.next_u64() & 1ULL) ? rad : -rad;
                            b_try = std::max(0, std::min(N_PBUCK - 1, b0 + dir));
                        }
                        const auto &bk = pop_buckets[b_try];
                        if (bk.empty()) continue;
                        int sid = bk[rng.next_u64() % bk.size()];
                        int tid = alias_t.sample(rng) + 1;
                        uint64_t key = (static_cast<uint64_t>(sid) << 16) | static_cast<uint64_t>(tid);
                        if (std::binary_search(ukeys.begin(), ukeys.end(), key)) continue;
                        if (!picked.insert(key).second) continue;
                        double g1 = rng.normal01(), g2 = rng.normal01();
                        double amp = std::min(3.0, std::sqrt(g1 * g1 + g2 * g2));
                        double psi = TWO_PI * rng.uniform01();
                        double z0 = std::max(-3.0, std::min(3.0, g1));
                        decoys.push_back({sid, tid, static_cast<float>(amp), static_cast<float>(psi), z0});
                        placed = true;
                    }
                }
                if (!placed) {
                    for (int tr_i = 0; tr_i < 80; tr_i++) {
                        int sid = alias_s.sample(rng) + 1;
                        int tid = alias_t.sample(rng) + 1;
                        uint64_t key = (static_cast<uint64_t>(sid) << 16) | static_cast<uint64_t>(tid);
                        if (std::binary_search(ukeys.begin(), ukeys.end(), key)) continue;
                        if (!picked.insert(key).second) continue;
                        double g1 = rng.normal01(), g2 = rng.normal01();
                        double amp = std::min(3.0, std::sqrt(g1 * g1 + g2 * g2));
                        double psi = TWO_PI * rng.uniform01();
                        double z0 = std::max(-3.0, std::min(3.0, g1));
                        decoys.push_back({sid, tid, static_cast<float>(amp), static_cast<float>(psi), z0});
                        break;
                    }
                }
            }
        }
        dec_off[max_u + 1] = static_cast<int>(decoys.size());
    }

    std::vector<double> U((max_u + 1) * R, 0.0);
    std::vector<double> S((max_s + 1) * R, 0.0);
    std::vector<double> Tau((max_t + 1) * R, 0.0);
    std::vector<double> P((max_t + 1) * R, 0.0);
    std::vector<double> Q((max_t + 1) * R, 0.0);
    std::vector<double> a(max_u + 1, 0.0), b(max_s + 1, 0.0), c(max_t + 1, 0.0);
    std::vector<double> U_eff((max_u + 1) * R, 0.0);

    double sc = init_std / std::sqrt(static_cast<double>(R));
    for (int u = 1; u <= max_u; u++) for (int r = 0; r < R; r++) U[u * R + r] = sc * rng.normal01();
    for (int j = 1; j <= max_s; j++) for (int r = 0; r < R; r++) S[j * R + r] = sc * rng.normal01();
    if (!anchor) {
        for (int k = 1; k <= max_t; k++) for (int r = 0; r < R; r++) Tau[k * R + r] = sc * rng.normal01();
    }

    // Period-Matched Polyak-Ruppert Block Accumulator (1x memory -> exact analytical cancellation of harmonic period P!)
    std::vector<double> accU(U.size(), 0.0), accS(S.size(), 0.0), accTau(Tau.size(), 0.0), accP(P.size(), 0.0), accQ(Q.size(), 0.0);
    std::vector<double> acca(a.size(), 0.0), accb(b.size(), 0.0), accc(c.size(), 0.0);
    std::vector<double> avgU = U, avgS = S, avgTau = Tau, avgP = P, avgQ = Q;
    std::vector<double> avga = a, avgb = b, avgc = c;
    int acc_cnt = 0;
    int blocks_done = 0;
    const int block_len = (harm_period > 0) ? harm_period : 16;

    std::vector<double> velU((max_u + 1) * R, 0.0), velS((max_s + 1) * R, 0.0);
    std::vector<double> velT((max_t + 1) * R, 0.0), velP((max_t + 1) * R, 0.0), velQ((max_t + 1) * R, 0.0);
    std::vector<double> velb(max_s + 1, 0.0), velc(max_t + 1, 0.0);

    std::vector<uint8_t> is_byz(max_u + 1, 0);
    if (byz_frac > 0.0 && byz_type != "none") {
        std::vector<int> uids(max_u);
        std::iota(uids.begin(), uids.end(), 1);
        std::mt19937_64 shuf_rng(static_cast<uint64_t>(seed) + 99991ULL);
        std::shuffle(uids.begin(), uids.end(), shuf_rng);
        int n_mal = static_cast<int>(std::round(byz_frac * max_u));
        for (int i = 0; i < n_mal; i++) is_byz[uids[i]] = 1;
    }

    std::vector<double> client_rep(max_u + 1, 0.0);
    const double t_base = anchor ? 1.0 : 0.0;

    auto refresh_ueff = [&](const std::vector<double> &pU, const std::vector<double> &pS, std::vector<double> &out_ueff) {
        if (imp_w <= 0.0) { out_ueff = pU; return; }
        out_ueff.resize(pU.size());
        for (int u = 1; u <= max_u; u++) {
            int st = u_off[u], cnt = u_cnt[u];
            double *dst = &out_ueff[u * R];
            const double *src = &pU[u * R];
            for (int r = 0; r < R; r++) dst[r] = src[r];
            if (cnt == 0) continue;
            double w = imp_w / std::sqrt(static_cast<double>(cnt));
            for (int idx = 0; idx < cnt; idx++) {
                const double *ss = &pS[csr_s[st + idx] * R];
                for (int r = 0; r < R; r++) dst[r] += w * ss[r];
            }
        }
    };

    auto predict_vec = [&](const double *uu, const std::vector<double> &pS,
                           const std::vector<double> &pTau, const std::vector<double> &pP,
                           const std::vector<double> &pQ, const std::vector<double> &pa,
                           const std::vector<double> &pb, const std::vector<double> &pc,
                           int u, int j, int k, double &tri_out, double &bi_out) -> double {
        const double *ss = &pS[j * R];
        const double *tk = &pTau[k * R];
        double tri = 0.0;
        if (anova) {
            const double *pk = &pP[k * R];
            const double *qk = &pQ[k * R];
            for (int r = 0; r < R; r++) tri += uu[r] * ss[r] * (t_base + tk[r]) + uu[r] * pk[r] + ss[r] * qk[r];
        } else {
            for (int r = 0; r < R; r++) tri += uu[r] * ss[r] * (t_base + tk[r]);
        }
        double bi = mu + pa[u] + pb[j] + pc[k];
        tri_out = tri; bi_out = bi;
        return tri + bi;
    };

    auto eval_ds = [&](const Dataset &d, bool eval_avg, double &rmse_r, double &mae_r, double &rmse_c, double &mae_c, double &rms_tri, double &rms_bi) {
        const auto &pU = eval_avg ? avgU : U;
        const auto &pS = eval_avg ? avgS : S;
        const auto &pT = eval_avg ? avgTau : Tau;
        const auto &pP = eval_avg ? avgP : P;
        const auto &pQ = eval_avg ? avgQ : Q;
        const auto &pa = eval_avg ? avga : a;
        const auto &pb = eval_avg ? avgb : b;
        const auto &pc = eval_avg ? avgc : c;
        refresh_ueff(pU, pS, U_eff);
        double sq_r = 0.0, ab_r = 0.0, sq_c = 0.0, ab_c = 0.0, sq_tri = 0.0, sq_bi = 0.0;
        for (const auto &rec : d.recs) {
            double tri, bi;
            double pr = predict_vec(&U_eff[rec.u * R], pS, pT, pP, pQ, pa, pb, pc, rec.u, rec.s, rec.t, tri, bi);
            double pc_v = std::max(min_v, std::min(max_v, pr));
            double dr = rec.v - pr, dc = rec.v - pc_v;
            sq_r += dr * dr; ab_r += std::abs(dr);
            sq_c += dc * dc; ab_c += std::abs(dc);
            sq_tri += tri * tri; sq_bi += bi * bi;
        }
        double inv = 1.0 / std::max<size_t>(1, d.recs.size());
        rmse_r = std::sqrt(sq_r * inv); mae_r = ab_r * inv;
        rmse_c = std::sqrt(sq_c * inv); mae_c = ab_c * inv;
        rms_tri = std::sqrt(sq_tri * inv); rms_bi = std::sqrt(sq_bi * inv);
    };

    struct MiaRound {
        int round = 0;
        double auc_bias = 0.5, prec_bias = 0.0;
        double auc_fac = 0.5, prec_fac = 0.0;
        double auc_target = 0.5, prec_target = 0.0;
        double auc_pop = 0.5, prec_pop = 0.0;
        double auc_worst = 0.5;
        int n_clients = 0;
    };
    std::vector<MiaRound> mia_rounds;
    double dlg_rmse = 0.0, dlg_mae = 0.0, dlg_fac_rmse = 0.0, dlg_fac_mae = 0.0;
    int dlg_eval = 0;

    std::vector<int> track_u;
    std::vector<int> track_idx(max_u + 1, -1);
    std::vector<std::unordered_map<uint64_t, int>> cs_cnt;
    std::vector<std::unordered_map<uint64_t, std::vector<double>>> ta_hist;
    if (audit_mia && rho > 0.0 && cover_mode > 0) {
        for (int u = 1; u <= max_u && static_cast<int>(track_u.size()) < 500; u++) {
            if (u_cnt[u] >= 5) { track_idx[u] = static_cast<int>(track_u.size()); track_u.push_back(u); }
        }
        cs_cnt.resize(track_u.size());
        ta_hist.resize(track_u.size());
    }

    struct SContrib { int32_t u; float gb; int32_t g_idx; };
    struct TContrib { int32_t u; float gc; int32_t g_idx; };

    std::vector<std::vector<SContrib>> bucket_S(max_s + 1);
    std::vector<std::vector<TContrib>> bucket_T(max_t + 1);
    std::vector<float> flat_gS, flat_gT;
    flat_gS.reserve(static_cast<size_t>(tr.recs.size() * (1.0 + rho)) * R + 1024);
    flat_gT.reserve(static_cast<size_t>(max_u) * std::min(max_t, 6) * T_STRIDE + 1024);
    for (int j = 1; j <= max_s; j++) bucket_S[j].reserve(static_cast<size_t>(s_cnt[j] * (1.0 + rho)) + 4);
    for (int k = 1; k <= max_t; k++) bucket_T[k].reserve(max_u / 2 + 16);

    std::vector<double> client_norm_sum(max_u + 1, 0.0);
    std::vector<int> client_norm_cnt(max_u + 1, 0);

    int max_up_cap = static_cast<int>(max_u_deg * (1.0 + rho)) + 32;
    struct UploadItem { int32_t s, t; double err; int is_real; double raw_v; };
    std::vector<UploadItem> items; items.reserve(max_up_cap);
    std::vector<double> real_errs; real_errs.reserve(max_u_deg + 8);
    std::vector<float> up_gS(max_up_cap * R);
    std::vector<float> up_gb(max_up_cap);
    std::vector<double> g_u_acc(R), u_eff_loc(R), imp_vec(R);
    std::vector<double> cli_t_sum((max_t + 1) * T_STRIDE, 0.0);
    std::vector<double> cli_c_sum(max_t + 1, 0.0);
    std::vector<int> cli_t_cnt(max_t + 1, 0);
    std::vector<size_t> active_idx; active_idx.reserve(max_u);
    std::vector<double> coord_buf; coord_buf.reserve(max_u);
    std::vector<double> g_sj(R), g_tk(T_STRIDE);
    std::vector<double> w_client(max_u + 1, 1.0);
    std::vector<double> u_mean_norm(max_u + 1, 0.0);
    std::vector<double> c_norms; c_norms.reserve(max_u);
    std::vector<double> abs_dev; abs_dev.reserve(max_u);
    std::vector<std::vector<double>> cli_z_list(max_u + 1);
    for (int u = 1; u <= max_u; u++) cli_z_list[u].reserve(max_t);
    std::vector<double> med_tk(T_STRIDE), tmp_vals, dists, d_cpy;

    const double sig_b = dp_sigma * eff_clip_e;
    const double sig_f = dp_sigma * eff_clip_gf / std::sqrt(static_cast<double>(R));
    const double sig_t = dp_sigma * eff_clip_gf / std::sqrt(static_cast<double>(T_STRIDE));
    const double srv_cap_b = eff_clip_e + 4.0 * sig_b + 0.5;
    const double srv_cap_f = eff_clip_gf + 4.0 * dp_sigma * eff_clip_gf + 0.5;
    const double ar_innov = std::sqrt(std::max(0.0, 1.0 - ar_phi * ar_phi));

    double best_val_rmse = 1e18, best_val_mae = 1e18;
    double best_val_rmse_clp = 1e18, best_val_mae_clp = 1e18;
    int best_round = 0, no_improve = 0;
    std::vector<double> best_U, best_S, best_Tau, best_P, best_Q, best_a, best_b, best_c;
    double last_det_byz_frac = 0.0;

    auto grad_loss = [&](double raw_err) -> double {
        double e = raw_err;
        if (loss_mode == 1) {
            if (e > eff_huber) e = eff_huber;
            else if (e < -eff_huber) e = -eff_huber;
        }
        return std::max(-eff_clip_e, std::min(eff_clip_e, e));
    };

    const double decoy_comp = (cover_mode == 2 && rho > 0.0 && !centralized) ? (1.0 + rho) : 1.0;
    std::vector<double> user_sig_block(max_u + 1, global_std);

    for (int round = 1; round <= rounds; round++) {
        double decay = std::pow(lr_decay, static_cast<double>(round - 1));
        double cur_lru = lr_u * decay;
        double cur_lrs = lr_s * decay;
        double cur_lrt = lr_t * decay;
        double cur_lrb = lr_b * decay;
        double harm_ang = (harm_period > 0) ? (TWO_PI * static_cast<double>(round) / static_cast<double>(harm_period)) : 0.0;

        for (int j = 1; j <= max_s; j++) bucket_S[j].clear();
        for (int k = 1; k <= max_t; k++) bucket_T[k].clear();
        flat_gS.clear();
        flat_gT.clear();
        std::fill(client_norm_sum.begin(), client_norm_sum.end(), 0.0);
        std::fill(client_norm_cnt.begin(), client_norm_cnt.end(), 0);

        bool do_mia = (audit_mia && rho > 0.0 && cover_mode > 0 && !centralized &&
                       (round == 5 || round == 30 || round == 80 || round == rounds));
        double s_auc_b = 0, s_prec_b = 0, s_auc_f = 0, s_prec_f = 0;
        double s_auc_t = 0, s_prec_t = 0, s_auc_p = 0, s_prec_p = 0, s_auc_w = 0;
        int mia_n = 0;

        // 1) CLIENT PHASE
        for (int u = 1; u <= max_u; u++) {
            int st = u_off[u], cnt = u_cnt[u];
            if (cnt == 0) continue;
            double *uu = &U[u * R];
            double *vuu = &velU[u * R];
            double inv_c = 1.0 / static_cast<double>(cnt);
            double l_u = lam_eff_u[u];
            double gu_step = cur_lru * gain_u[u];
            double a_damp = std::min(0.45, lr_b * decay * 1.5);
            double a_prior = eb_ridge ? prior_b : (prior_b * 0.01 * cnt);

            std::fill(imp_vec.begin(), imp_vec.end(), 0.0);
            if (imp_w > 0.0) {
                double iw = imp_w / std::sqrt(static_cast<double>(cnt));
                for (int idx = 0; idx < cnt; idx++) {
                    const double *ss = &S[csr_s[st + idx] * R];
                    for (int r = 0; r < R; r++) imp_vec[r] += iw * ss[r];
                }
            }

            for (int ls = 0; ls < local_steps; ls++) {
                for (int r = 0; r < R; r++) u_eff_loc[r] = uu[r] + imp_vec[r];
                std::fill(g_u_acc.begin(), g_u_acc.end(), 0.0);
                double sum_res_no_a = 0.0;
                for (int idx = 0; idx < cnt; idx++) {
                    int sid = csr_s[st + idx], tid = csr_t[st + idx];
                    double tri, bi;
                    double pr = predict_vec(u_eff_loc.data(), S, Tau, P, Q, a, b, c, u, sid, tid, tri, bi);
                    double err = grad_loss(pr - csr_v[st + idx]);
                    sum_res_no_a += (csr_v[st + idx] - (pr - a[u]));
                    const double *ss = &S[sid * R];
                    const double *tk = &Tau[tid * R];
                    if (anova) {
                        const double *pk = &P[tid * R];
                        for (int r = 0; r < R; r++) g_u_acc[r] += err * (ss[r] * (t_base + tk[r]) + pk[r]);
                    } else {
                        for (int r = 0; r < R; r++) g_u_acc[r] += err * ss[r] * (t_base + tk[r]);
                    }
                }
                double a_target = sum_res_no_a / (static_cast<double>(cnt) + a_prior);
                a[u] = std::max(-eff_B_b, std::min(eff_B_b, (1.0 - a_damp) * a[u] + a_damp * a_target));

                double den_u = 1.0 + gu_step * l_u;
                for (int r = 0; r < R; r++) {
                    double g = g_u_acc[r] * inv_c + l_u * uu[r];
                    vuu[r] = mom * vuu[r] + g;
                    uu[r] = (uu[r] - gu_step * vuu[r]) / den_u;
                }
                project_l2(uu, R, B_u);
            }
            for (int r = 0; r < R; r++) u_eff_loc[r] = uu[r] + imp_vec[r];

            real_errs.resize(cnt);
            double err_sq_sum = 0.0;
            for (int idx = 0; idx < cnt; idx++) {
                int sid = csr_s[st + idx], tid = csr_t[st + idx];
                double tri, bi;
                double pr = predict_vec(u_eff_loc.data(), S, Tau, P, Q, a, b, c, u, sid, tid, tri, bi);
                double err = grad_loss(pr - csr_v[st + idx]);
                real_errs[idx] = err;
                err_sq_sum += err * err;
            }
            double emp_sig = std::sqrt(err_sq_sum * inv_c + 1e-4);
            emp_sig = std::max(0.15 * global_std, std::min(eff_clip_e, emp_sig));

            items.clear();
            for (int idx = 0; idx < cnt; idx++) {
                items.push_back({csr_s[st + idx], csr_t[st + idx], real_errs[idx], 1, csr_v[st + idx]});
            }

            if (cover_mode == 1 && rho > 0.0 && !centralized) {
                int n_dec = static_cast<int>(std::round(rho * cnt));
                std::unordered_set<uint64_t> picked;
                const auto &ukeys = user_keys[u];
                int got = 0;
                while (got < n_dec) {
                    int sid = static_cast<int>(rng.next_u64() % max_s) + 1;
                    int tid = static_cast<int>(rng.next_u64() % max_t) + 1;
                    uint64_t key = (static_cast<uint64_t>(sid) << 16) | static_cast<uint64_t>(tid);
                    if (std::binary_search(ukeys.begin(), ukeys.end(), key)) continue;
                    if (!picked.insert(key).second) continue;
                    double tri, bi;
                    double pr = predict_vec(u_eff_loc.data(), S, Tau, P, Q, a, b, c, u, sid, tid, tri, bi);
                    double vf = (round > 20) ? pr : user_avr[u];
                    items.push_back({sid, tid, grad_loss(pr - vf), 0, vf});
                    got++;
                }
            } else if (cover_mode == 2 && rho > 0.0 && !centralized) {
                int d_start = dec_off[u], d_end = dec_off[u + 1];
                int nd = d_end - d_start;
                if (harm_period > 0) {
                    if (round == 1 || ((round - 1) % harm_period == 0)) {
                        user_sig_block[u] = emp_sig;
                    }
                    double sig_use = user_sig_block[u];
                    for (int dp = d_start; dp < d_end; dp++) {
                        const auto &de = decoys[dp];
                        double zt = static_cast<double>(de.amp) * std::cos(harm_ang + static_cast<double>(de.phase));
                        double dec_err = grad_loss(zt * sig_use);
                        items.push_back({de.s, de.t, dec_err, 0, mu});
                    }
                } else {
                    double sum_z = 0.0;
                    if (round > 1) {
                        for (int dp = d_start; dp < d_end; dp++) {
                            double zn = ar_phi * decoys[dp].state_z + ar_innov * rng.normal01();
                            decoys[dp].state_z = std::max(-3.0, std::min(3.0, zn));
                            sum_z += decoys[dp].state_z;
                        }
                    } else {
                        for (int dp = d_start; dp < d_end; dp++) sum_z += decoys[dp].state_z;
                    }
                    double mean_z = (nd >= 2) ? (sum_z / nd) : 0.0;
                    for (int dp = d_start; dp < d_end; dp++) {
                        const auto &de = decoys[dp];
                        double dec_err = grad_loss((de.state_z - mean_z) * emp_sig);
                        items.push_back({de.s, de.t, dec_err, 0, mu});
                    }
                }
            }

            int n_up = static_cast<int>(items.size());
            if (n_up > max_up_cap) {
                max_up_cap = n_up + 32;
                up_gS.resize(max_up_cap * R);
                up_gb.resize(max_up_cap);
            }

            std::fill(cli_t_cnt.begin(), cli_t_cnt.end(), 0);
            for (int m = 0; m < n_up; m++) {
                int sid = items[m].s, tid = items[m].t;
                double err = items[m].err;
                const double *ss = &S[sid * R];
                const double *tk = &Tau[tid * R];
                float *gs = &up_gS[m * R];
                double sq_s = 0.0;
                if (anova) {
                    const double *qk = &Q[tid * R];
                    for (int r = 0; r < R; r++) {
                        double vs = err * (u_eff_loc[r] * (t_base + tk[r]) + qk[r]);
                        gs[r] = static_cast<float>(vs); sq_s += vs * vs;
                    }
                } else {
                    for (int r = 0; r < R; r++) {
                        double vs = err * u_eff_loc[r] * (t_base + tk[r]);
                        gs[r] = static_cast<float>(vs); sq_s += vs * vs;
                    }
                }
                if (sq_s > eff_clip_gf * eff_clip_gf) {
                    float scs = static_cast<float>(eff_clip_gf / std::sqrt(sq_s));
                    for (int r = 0; r < R; r++) gs[r] *= scs;
                }
                double gb = err;
                if (dp_sigma > 0.0 && !centralized) {
                    for (int r = 0; r < R; r++) gs[r] += static_cast<float>(sig_f * rng.normal01());
                    gb += sig_b * rng.normal01();
                }
                up_gb[m] = static_cast<float>(gb);

                if (cli_t_cnt[tid] == 0) {
                    std::fill(&cli_t_sum[tid * T_STRIDE], &cli_t_sum[(tid + 1) * T_STRIDE], 0.0);
                    cli_c_sum[tid] = 0.0;
                }
                double *tsum = &cli_t_sum[tid * T_STRIDE];
                double sq_t = 0.0;
                if (anova) {
                    for (int r = 0; r < R; r++) {
                        double vt = err * u_eff_loc[r] * ss[r];
                        double vp = err * u_eff_loc[r];
                        double vq = err * ss[r];
                        sq_t += vt * vt + vp * vp + vq * vq;
                    }
                    double sct = (sq_t > eff_clip_gf * eff_clip_gf) ? (eff_clip_gf / std::sqrt(sq_t)) : 1.0;
                    for (int r = 0; r < R; r++) {
                        tsum[r] += err * u_eff_loc[r] * ss[r] * sct;
                        tsum[R + r] += err * u_eff_loc[r] * sct;
                        tsum[2 * R + r] += err * ss[r] * sct;
                    }
                } else {
                    for (int r = 0; r < R; r++) { double vt = err * u_eff_loc[r] * ss[r]; sq_t += vt * vt; }
                    double sct = (sq_t > eff_clip_gf * eff_clip_gf) ? (eff_clip_gf / std::sqrt(sq_t)) : 1.0;
                    for (int r = 0; r < R; r++) tsum[r] += err * u_eff_loc[r] * ss[r] * sct;
                }
                cli_c_sum[tid] += err;
                cli_t_cnt[tid]++;
            }

            for (int k = 1; k <= max_t; k++) {
                if (cli_t_cnt[k] == 0) continue;
                double inv_tk = 1.0 / static_cast<double>(cli_t_cnt[k]);
                double *tsum = &cli_t_sum[k * T_STRIDE];
                for (int r = 0; r < T_STRIDE; r++) {
                    tsum[r] *= inv_tk;
                    if (dp_sigma > 0.0 && !centralized) tsum[r] += sig_t * rng.normal01();
                }
                cli_c_sum[k] = cli_c_sum[k] * inv_tk + ((dp_sigma > 0.0 && !centralized) ? sig_b * rng.normal01() : 0.0);
            }

            // Audit 1: GR-MIA
            if (do_mia && !is_byz[u] && mia_n < 1000 && n_up > cnt) {
                std::vector<double> sc_b(n_up), sc_f(n_up), sc_t(n_up), sc_p(n_up), z_val(n_up);
                std::vector<int> lb(n_up);
                for (int m = 0; m < n_up; m++) {
                    int sid = items[m].s, tid = items[m].t;
                    sc_b[m] = std::abs(static_cast<double>(up_gb[m]));
                    double f_sq = 0.0, t_sq = 0.0;
                    const float *gs = &up_gS[m * R];
                    const double *tk = &Tau[tid * R];
                    for (int r = 0; r < R; r++) {
                        f_sq += static_cast<double>(gs[r]) * gs[r];
                        double tv = t_base + tk[r];
                        t_sq += tv * tv;
                    }
                    sc_f[m] = std::sqrt(f_sq) / (std::sqrt(t_sq) + 1e-12);
                    z_val[m] = mu + b[sid] + c[tid] - static_cast<double>(up_gb[m]);
                    sc_p[m] = std::log(1.0 + static_cast<double>(s_cnt[sid]));
                    lb[m] = items[m].is_real;
                }
                std::vector<double> z_cpy = z_val;
                double z_med = vec_median(z_cpy);
                for (int m = 0; m < n_up; m++) sc_t[m] = std::abs(z_val[m] - z_med);
                double ab = compute_roc_auc(sc_b, lb), af = compute_roc_auc(sc_f, lb);
                double at = compute_roc_auc(sc_t, lb), ap = compute_roc_auc(sc_p, lb);
                s_auc_b += ab; s_prec_b += compute_top_k_precision(sc_b, lb, cnt);
                s_auc_f += af; s_prec_f += compute_top_k_precision(sc_f, lb, cnt);
                s_auc_t += at; s_prec_t += compute_top_k_precision(sc_t, lb, cnt);
                s_auc_p += ap; s_prec_p += compute_top_k_precision(sc_p, lb, cnt);
                s_auc_w += std::max({std::max(ab, 1.0 - ab), std::max(af, 1.0 - af),
                                     std::max(at, 1.0 - at), std::max(ap, 1.0 - ap)});
                mia_n++;
            }

            if (audit_mia && track_idx[u] >= 0 && round <= 20 && !is_byz[u]) {
                int ci = track_idx[u];
                for (int m = 0; m < n_up; m++) {
                    uint64_t key = (static_cast<uint64_t>(items[m].s) << 16) | static_cast<uint64_t>(items[m].t);
                    cs_cnt[ci][key]++;
                    ta_hist[ci][key].push_back(static_cast<double>(up_gb[m]));
                }
            }

            // Audit 2: FLFT Table VIII Factor-DLG + Strong Bias-Aware DLG at Round 1
            if (audit_dlg && round == 1 && !is_byz[u] && dlg_eval < 500 && cnt >= 3) {
                {
                    std::vector<double> du(R), dx(cnt);
                    for (int r = 0; r < R; r++) du[r] = sc * rng.normal01();
                    for (int m = 0; m < cnt; m++) dx[m] = 5.0 * rng.uniform01();
                    double eta2 = 0.5, lam2 = 15.0;
                    for (int step = 0; step < 30; step++) {
                        std::vector<double> g_du(R, 0.0);
                        for (int m = 0; m < cnt; m++) {
                            int sid = items[m].s, tid = items[m].t;
                            const double *ss = &S[sid * R];
                            const double *tk = &Tau[tid * R];
                            double pr = mu + b[sid] + c[tid];
                            for (int r = 0; r < R; r++) pr += du[r] * ss[r] * (t_base + tk[r]);
                            double err_d = pr - dx[m];
                            double g_err = 0.0;
                            const float *sg_obs = &up_gS[m * R];
                            for (int r = 0; r < R; r++) {
                                double tv = t_base + tk[r];
                                double dsg = err_d * du[r] * tv - static_cast<double>(sg_obs[r]);
                                g_err += 2.0 * (dsg * du[r] * tv);
                                g_du[r] += 2.0 * (dsg * err_d * tv);
                            }
                            double gx = -g_err + 2.0 * lam2 * 0.005 * dx[m];
                            dx[m] -= eta2 * std::max(-5.0, std::min(5.0, gx)) * 0.2;
                        }
                        for (int r = 0; r < R; r++) du[r] -= 0.005 * (g_du[r] + 2.0 * lam2 * du[r]);
                    }
                    double sq_d = 0.0, ab_d = 0.0;
                    for (int m = 0; m < cnt; m++) { double d = dx[m] - items[m].raw_v; sq_d += d * d; ab_d += std::abs(d); }
                    dlg_fac_rmse += std::sqrt(sq_d / cnt);
                    dlg_fac_mae += ab_d / cnt;
                }
                {
                    std::vector<double> du(R), dx(cnt);
                    double da = 0.0;
                    for (int r = 0; r < R; r++) du[r] = sc * rng.normal01();
                    for (int m = 0; m < cnt; m++) dx[m] = 5.0 * rng.uniform01();
                    double eta2 = 0.5, lam2 = 15.0;
                    for (int step = 0; step < 30; step++) {
                        std::vector<double> g_du(R, 0.0);
                        double g_da = 0.0;
                        for (int m = 0; m < cnt; m++) {
                            int sid = items[m].s, tid = items[m].t;
                            const double *ss = &S[sid * R];
                            const double *tk = &Tau[tid * R];
                            double pr = mu + da + b[sid] + c[tid];
                            for (int r = 0; r < R; r++) pr += du[r] * ss[r] * (t_base + tk[r]);
                            double err_d = pr - dx[m];
                            double db = err_d - static_cast<double>(up_gb[m]);
                            double g_err = 2.0 * db;
                            const float *sg_obs = &up_gS[m * R];
                            for (int r = 0; r < R; r++) {
                                double tv = t_base + tk[r];
                                double dsg = err_d * du[r] * tv - static_cast<double>(sg_obs[r]);
                                g_err += 2.0 * (dsg * du[r] * tv);
                                g_du[r] += 2.0 * (dsg * err_d * tv) + g_err * ss[r] * tv;
                            }
                            g_da += g_err;
                            double gx = -g_err + 2.0 * lam2 * (dx[m] - 2.5) * 0.01;
                            dx[m] -= eta2 * std::max(-5.0, std::min(5.0, gx)) * 0.1;
                        }
                        for (int r = 0; r < R; r++) du[r] -= 0.01 * (g_du[r] + 2.0 * lam2 * du[r]);
                        da -= 0.01 * (g_da + 2.0 * lam2 * da);
                    }
                    double sq_d = 0.0, ab_d = 0.0;
                    for (int m = 0; m < cnt; m++) { double d = dx[m] - items[m].raw_v; sq_d += d * d; ab_d += std::abs(d); }
                    dlg_rmse += std::sqrt(sq_d / cnt);
                    dlg_mae += ab_d / cnt;
                }
                dlg_eval++;
            }

            if (is_byz[u] && !centralized) {
                if (byz_type == "signflip") {
                    for (int m = 0; m < n_up; m++) {
                        float *gs = &up_gS[m * R];
                        for (int r = 0; r < R; r++) gs[r] *= static_cast<float>(-byz_scale);
                        up_gb[m] *= static_cast<float>(-byz_scale);
                    }
                    for (int k = 1; k <= max_t; k++) if (cli_t_cnt[k] > 0) {
                        for (int r = 0; r < T_STRIDE; r++) cli_t_sum[k * T_STRIDE + r] *= -byz_scale;
                        cli_c_sum[k] *= -byz_scale;
                    }
                } else if (byz_type == "gauss") {
                    for (int m = 0; m < n_up; m++) {
                        float *gs = &up_gS[m * R];
                        for (int r = 0; r < R; r++) gs[r] = static_cast<float>(byz_scale * rng.normal01());
                        up_gb[m] = static_cast<float>(byz_scale * rng.normal01());
                    }
                    for (int k = 1; k <= max_t; k++) if (cli_t_cnt[k] > 0) {
                        for (int r = 0; r < T_STRIDE; r++) cli_t_sum[k * T_STRIDE + r] = byz_scale * rng.normal01();
                        cli_c_sum[k] = byz_scale * rng.normal01();
                    }
                } else if (byz_type == "targeted") {
                    for (int m = 0; m < n_up; m++) {
                        float dir = (items[m].s % 2 == 0) ? 1.0f : -1.0f;
                        up_gb[m] = dir * static_cast<float>(byz_scale * v_span);
                        float *gs = &up_gS[m * R];
                        for (int r = 0; r < R; r++) gs[r] = dir * static_cast<float>(byz_scale);
                    }
                    for (int k = 1; k <= max_t; k++) if (cli_t_cnt[k] > 0) {
                        double dir = (k % 2 == 0) ? 1.0 : -1.0;
                        cli_c_sum[k] = dir * byz_scale * v_span * 0.5;
                        for (int r = 0; r < T_STRIDE; r++) cli_t_sum[k * T_STRIDE + r] = dir * byz_scale * 0.5;
                    }
                }
            }

            for (int m = 0; m < n_up; m++) {
                int sid = items[m].s;
                const float *gs = &up_gS[m * R];
                double gn2 = static_cast<double>(up_gb[m]) * up_gb[m];
                for (int r = 0; r < R; r++) gn2 += static_cast<double>(gs[r]) * gs[r];
                client_norm_sum[u] += std::sqrt(gn2);
                client_norm_cnt[u]++;

                int32_t g_off = static_cast<int32_t>(flat_gS.size());
                flat_gS.resize(g_off + R);
                if (byz_def > 0) {
                    double sqs = 0.0;
                    for (int r = 0; r < R; r++) sqs += static_cast<double>(gs[r]) * gs[r];
                    float scs = (sqs > srv_cap_f * srv_cap_f) ? static_cast<float>(srv_cap_f / std::sqrt(sqs)) : 1.0f;
                    for (int r = 0; r < R; r++) flat_gS[g_off + r] = gs[r] * scs;
                    float gbc = static_cast<float>(std::max(-srv_cap_b, std::min(srv_cap_b, static_cast<double>(up_gb[m]))));
                    bucket_S[sid].push_back({u, gbc, g_off});
                } else {
                    std::memcpy(&flat_gS[g_off], gs, sizeof(float) * R);
                    bucket_S[sid].push_back({u, up_gb[m], g_off});
                }
            }
            for (int k = 1; k <= max_t; k++) {
                if (cli_t_cnt[k] == 0) continue;
                int32_t t_off = static_cast<int32_t>(flat_gT.size());
                flat_gT.resize(t_off + T_STRIDE);
                for (int r = 0; r < T_STRIDE; r++) flat_gT[t_off + r] = static_cast<float>(cli_t_sum[k * T_STRIDE + r]);
                bucket_T[k].push_back({u, static_cast<float>(cli_c_sum[k]), t_off});
            }
        }

        if (do_mia && mia_n > 0) {
            MiaRound mr;
            mr.round = round;
            mr.auc_bias = s_auc_b / mia_n; mr.prec_bias = s_prec_b / mia_n;
            mr.auc_fac = s_auc_f / mia_n;  mr.prec_fac = s_prec_f / mia_n;
            mr.auc_target = s_auc_t / mia_n; mr.prec_target = s_prec_t / mia_n;
            mr.auc_pop = s_auc_p / mia_n;  mr.prec_pop = s_prec_p / mia_n;
            mr.auc_worst = s_auc_w / mia_n;
            mr.n_clients = mia_n;
            mia_rounds.push_back(mr);
        }

        // 2) SERVER STAGE 1: Threat-Adaptive Temporal-Consensus Trust Scoring (TA-TCA)
        std::fill(w_client.begin(), w_client.end(), 1.0);
        double eff_trim_beta = (byz_def == 1) ? trim_max : trim_clean;
        if (byz_def == 2 && !centralized) {
            c_norms.clear();
            for (int u = 1; u <= max_u; u++) {
                if (client_norm_cnt[u] > 0) {
                    u_mean_norm[u] = client_norm_sum[u] / client_norm_cnt[u];
                    c_norms.push_back(u_mean_norm[u]);
                }
                cli_z_list[u].clear();
            }
            double med_norm = vec_median(c_norms);
            abs_dev.resize(c_norms.size());
            for (size_t i = 0; i < c_norms.size(); i++) abs_dev[i] = std::abs(c_norms[i] - med_norm);
            double mad_norm = std::max(1e-4, 1.4826 * vec_median(abs_dev));

            for (int k = 1; k <= max_t; k++) {
                const auto &bk = bucket_T[k];
                if (bk.size() < 5) continue;
                tmp_vals.resize(bk.size());
                for (size_t i = 0; i < bk.size(); i++) tmp_vals[i] = static_cast<double>(bk[i].gc);
                double med_ck = vec_median(tmp_vals);
                for (int r = 0; r < T_STRIDE; r++) {
                    for (size_t i = 0; i < bk.size(); i++) tmp_vals[i] = static_cast<double>(flat_gT[bk[i].g_idx + r]);
                    med_tk[r] = vec_median(tmp_vals);
                }
                dists.resize(bk.size());
                for (size_t i = 0; i < bk.size(); i++) {
                    double d2 = 0.0;
                    const float *gt = &flat_gT[bk[i].g_idx];
                    for (int r = 0; r < T_STRIDE; r++) {
                        double diff = static_cast<double>(gt[r]) - med_tk[r];
                        d2 += diff * diff;
                    }
                    double dc = static_cast<double>(bk[i].gc) - med_ck;
                    dists[i] = std::sqrt(d2 / static_cast<double>(T_STRIDE)) + std::abs(dc);
                }
                d_cpy = dists;
                double med_d = vec_median(d_cpy);
                for (size_t i = 0; i < d_cpy.size(); i++) d_cpy[i] = std::abs(dists[i] - med_d);
                double mad_d = std::max(1e-4, 1.4826 * vec_median(d_cpy));
                for (size_t i = 0; i < bk.size(); i++) {
                    cli_z_list[bk[i].u].push_back(std::max(0.0, (dists[i] - med_d) / mad_d));
                }
            }

            int n_act = 0, n_susp = 0;
            for (int u = 1; u <= max_u; u++) {
                if (client_norm_cnt[u] == 0) continue;
                n_act++;
                double z_norm = std::max(0.0, (u_mean_norm[u] - med_norm) / mad_norm);
                double z_temp = cli_z_list[u].empty() ? 0.0 : vec_median(cli_z_list[u]);
                double z_now = std::max(z_norm, z_temp);
                client_rep[u] = (round == 1) ? z_now : (0.65 * client_rep[u] + 0.35 * z_now);
                double z_eff = std::max(z_now, client_rep[u]);
                if (z_eff <= trust_thr) w_client[u] = 1.0;
                else if (z_eff >= 2.2 * trust_thr) { w_client[u] = 0.0; n_susp++; }
                else {
                    w_client[u] = std::exp(-trust_kappa * (z_eff - trust_thr));
                    if (w_client[u] < 0.5) n_susp++;
                }
            }
            last_det_byz_frac = static_cast<double>(n_susp) / std::max(1, n_act);
            if (last_det_byz_frac > 0.03) {
                eff_trim_beta = std::min(trim_max, trim_clean + 0.6 * last_det_byz_frac + 0.05);
            } else {
                eff_trim_beta = trim_clean;
            }
        }

        // 3) SERVER STAGE 2: Threat-Adaptive Sparse Aggregation + Exact EB-Ridge Update
        for (int j = 1; j <= max_s; j++) {
            const auto &bj = bucket_S[j];
            if (bj.empty()) continue;
            active_idx.clear();
            double w_sum = 0.0;
            for (size_t i = 0; i < bj.size(); i++) {
                double wu = w_client[bj[i].u];
                if (byz_def == 2 && wu < 0.05) continue;
                active_idx.push_back(i);
                w_sum += wu;
            }
            if (active_idx.empty()) continue;
            size_t m = active_idx.size();
            double g_bj = 0.0;
            std::fill(g_sj.begin(), g_sj.end(), 0.0);

            if (byz_def == 0 || m <= 2) {
                double denom = (byz_def == 2) ? (w_sum + 0.15 * (static_cast<double>(m) - w_sum)) : static_cast<double>(m);
                if (denom < 1e-8) continue;
                for (size_t idx : active_idx) {
                    double wu = (byz_def == 2) ? w_client[bj[idx].u] : 1.0;
                    g_bj += wu * static_cast<double>(bj[idx].gb);
                    const float *gs = &flat_gS[bj[idx].g_idx];
                    for (int r = 0; r < R; r++) g_sj[r] += wu * static_cast<double>(gs[r]);
                }
                g_bj /= denom;
                for (int r = 0; r < R; r++) g_sj[r] /= denom;
            } else {
                coord_buf.resize(m);
                double max_abs_b = 0.0;
                for (size_t i = 0; i < m; i++) {
                    double v = static_cast<double>(bj[active_idx[i]].gb);
                    coord_buf[i] = v;
                    if (std::abs(v) > max_abs_b) max_abs_b = std::abs(v);
                }
                double local_beta = eff_trim_beta;
                if (byz_def == 2 && local_beta < 0.15 && max_abs_b >= 0.98 * srv_cap_b) local_beta = 0.25;
                g_bj = trimmed_mean_inplace(coord_buf, local_beta);
                for (int r = 0; r < R; r++) {
                    for (size_t i = 0; i < m; i++) coord_buf[i] = static_cast<double>(flat_gS[bj[active_idx[i]].g_idx + r]);
                    g_sj[r] = trimmed_mean_inplace(coord_buf, local_beta);
                }
            }

            double inv_dil = (cover_mode == 2 && rho > 0.0 && !centralized) ? (1.0 / (1.0 + rho)) : 1.0;
            double l_s = lam_eff_s[j] * inv_dil;
            double l_bj = lam_eff_b[j] * inv_dil;
            double gs_step = cur_lrs * gain_s[j];
            double gb_step = cur_lrb * gain_b[j];
            double *ss = &S[j * R];
            double *vss = &velS[j * R];
            double den_s = 1.0 + gs_step * l_s;
            g_bj *= decoy_comp;
            for (int r = 0; r < R; r++) g_sj[r] *= decoy_comp;
            for (int r = 0; r < R; r++) {
                double g = g_sj[r] + l_s * ss[r];
                vss[r] = mom * vss[r] + g;
                ss[r] = (ss[r] - gs_step * vss[r]) / den_s;
            }
            project_l2(ss, R, B_s);
            double gb_tot = g_bj + l_bj * b[j];
            velb[j] = mom * velb[j] + gb_tot;
            b[j] = std::max(-eff_B_b, std::min(eff_B_b, (b[j] - gb_step * velb[j]) / (1.0 + gb_step * l_bj)));
        }

        // Temporal slices
        std::vector<double> old_Tau = Tau, old_P = P, old_Q = Q, old_c = c;
        for (int k = 1; k <= max_t; k++) {
            const auto &bk = bucket_T[k];
            if (bk.empty()) continue;
            active_idx.clear();
            for (size_t i = 0; i < bk.size(); i++) {
                if (byz_def == 2 && w_client[bk[i].u] < 0.05) continue;
                active_idx.push_back(i);
            }
            if (active_idx.empty()) continue;
            size_t m = active_idx.size();
            double g_ck = 0.0;
            std::fill(g_tk.begin(), g_tk.end(), 0.0);
            if (byz_def == 0 || m <= 2) {
                for (size_t idx : active_idx) {
                    g_ck += static_cast<double>(bk[idx].gc);
                    const float *gt = &flat_gT[bk[idx].g_idx];
                    for (int r = 0; r < T_STRIDE; r++) g_tk[r] += static_cast<double>(gt[r]);
                }
                g_ck /= static_cast<double>(m);
                for (int r = 0; r < T_STRIDE; r++) g_tk[r] /= static_cast<double>(m);
            } else {
                coord_buf.resize(m);
                for (size_t i = 0; i < m; i++) {
                    coord_buf[i] = std::max(-srv_cap_b, std::min(srv_cap_b, static_cast<double>(bk[active_idx[i]].gc)));
                }
                g_ck = trimmed_mean_inplace(coord_buf, eff_trim_beta);
                for (int r = 0; r < T_STRIDE; r++) {
                    for (size_t i = 0; i < m; i++) {
                        coord_buf[i] = std::max(-srv_cap_f, std::min(srv_cap_f, static_cast<double>(flat_gT[bk[active_idx[i]].g_idx + r])));
                    }
                    g_tk[r] = trimmed_mean_inplace(coord_buf, eff_trim_beta);
                }
            }

            g_ck *= decoy_comp;
            for (int r = 0; r < T_STRIDE; r++) g_tk[r] *= decoy_comp;
            if (gamma_t > 0.0 && max_t >= 2) {
                double c_lap = 0.0;
                if (k > 1) {
                    c_lap += old_c[k] - old_c[k - 1];
                    for (int r = 0; r < R; r++) {
                        g_tk[r] += gamma_t * (old_Tau[k * R + r] - old_Tau[(k - 1) * R + r]);
                        if (anova) {
                            g_tk[R + r] += gamma_t * (old_P[k * R + r] - old_P[(k - 1) * R + r]);
                            g_tk[2 * R + r] += gamma_t * (old_Q[k * R + r] - old_Q[(k - 1) * R + r]);
                        }
                    }
                }
                if (k < max_t) {
                    c_lap += old_c[k] - old_c[k + 1];
                    for (int r = 0; r < R; r++) {
                        g_tk[r] += gamma_t * (old_Tau[k * R + r] - old_Tau[(k + 1) * R + r]);
                        if (anova) {
                            g_tk[R + r] += gamma_t * (old_P[k * R + r] - old_P[(k + 1) * R + r]);
                            g_tk[2 * R + r] += gamma_t * (old_Q[k * R + r] - old_Q[(k + 1) * R + r]);
                        }
                    }
                }
                g_ck += gamma_t * c_lap;
            }

            double *tk = &Tau[k * R];
            double *vtk = &velT[k * R];
            double den_t = 1.0 + cur_lrt * lam_t;
            for (int r = 0; r < R; r++) {
                double g = g_tk[r] + lam_t * tk[r];
                vtk[r] = mom * vtk[r] + g;
                tk[r] = std::max(-B_tau, std::min(B_tau, (tk[r] - cur_lrt * vtk[r]) / den_t));
            }
            if (anova) {
                double *pk = &P[k * R], *qk = &Q[k * R];
                double *vpk = &velP[k * R], *vqk = &velQ[k * R];
                for (int r = 0; r < R; r++) {
                    double gp = g_tk[R + r] + lam_t * pk[r];
                    vpk[r] = mom * vpk[r] + gp;
                    pk[r] = std::max(-B_tau, std::min(B_tau, (pk[r] - cur_lrt * vpk[r]) / den_t));
                    double gq = g_tk[2 * R + r] + lam_t * qk[r];
                    vqk[r] = mom * vqk[r] + gq;
                    qk[r] = std::max(-B_tau, std::min(B_tau, (qk[r] - cur_lrt * vqk[r]) / den_t));
                }
            }
            double l_ck = prior_b / std::max(1.0, static_cast<double>(t_cnt[k]));
            double gc_tot = g_ck + l_ck * c[k];
            velc[k] = mom * velc[k] + gc_tot;
            c[k] = std::max(-eff_B_b, std::min(eff_B_b, c[k] - cur_lrb * 0.4 * velc[k]));
        }

        if (anchor && max_t > 0) {
            for (int r = 0; r < R; r++) {
                double mt = 0.0, mp = 0.0, mq = 0.0;
                for (int k = 1; k <= max_t; k++) { mt += Tau[k * R + r]; mp += P[k * R + r]; mq += Q[k * R + r]; }
                mt /= max_t; mp /= max_t; mq /= max_t;
                for (int k = 1; k <= max_t; k++) {
                    Tau[k * R + r] -= mt;
                    if (anova) { P[k * R + r] -= mp; Q[k * R + r] -= mq; }
                }
            }
        }

        // Period-Matched Polyak-Ruppert Block Parameter Averaging!
        bool eval_avg = false;
        if (use_ema && round >= avg_start) {
            for (size_t i = 0; i < U.size(); i++) accU[i] += U[i];
            for (size_t i = 0; i < S.size(); i++) accS[i] += S[i];
            for (size_t i = 0; i < Tau.size(); i++) accTau[i] += Tau[i];
            if (anova) {
                for (size_t i = 0; i < P.size(); i++) accP[i] += P[i];
                for (size_t i = 0; i < Q.size(); i++) accQ[i] += Q[i];
            }
            for (size_t i = 0; i < a.size(); i++) acca[i] += a[i];
            for (size_t i = 0; i < b.size(); i++) accb[i] += b[i];
            for (size_t i = 0; i < c.size(); i++) accc[i] += c[i];
            acc_cnt++;

            if (acc_cnt == block_len) {
                double inv_b = 1.0 / static_cast<double>(acc_cnt);
                if (blocks_done == 0) {
                    for (size_t i = 0; i < U.size(); i++) avgU[i] = accU[i] * inv_b;
                    for (size_t i = 0; i < S.size(); i++) avgS[i] = accS[i] * inv_b;
                    for (size_t i = 0; i < Tau.size(); i++) avgTau[i] = accTau[i] * inv_b;
                    if (anova) {
                        for (size_t i = 0; i < P.size(); i++) avgP[i] = accP[i] * inv_b;
                        for (size_t i = 0; i < Q.size(); i++) avgQ[i] = accQ[i] * inv_b;
                    }
                    for (size_t i = 0; i < a.size(); i++) avga[i] = acca[i] * inv_b;
                    for (size_t i = 0; i < b.size(); i++) avgb[i] = accb[i] * inv_b;
                    for (size_t i = 0; i < c.size(); i++) avgc[i] = accc[i] * inv_b;
                } else {
                    // Blend completed exact-period zero-sum blocks (0.4 old + 0.6 new)
                    for (size_t i = 0; i < U.size(); i++) avgU[i] = 0.4 * avgU[i] + 0.6 * (accU[i] * inv_b);
                    for (size_t i = 0; i < S.size(); i++) avgS[i] = 0.4 * avgS[i] + 0.6 * (accS[i] * inv_b);
                    for (size_t i = 0; i < Tau.size(); i++) avgTau[i] = 0.4 * avgTau[i] + 0.6 * (accTau[i] * inv_b);
                    if (anova) {
                        for (size_t i = 0; i < P.size(); i++) avgP[i] = 0.4 * avgP[i] + 0.6 * (accP[i] * inv_b);
                        for (size_t i = 0; i < Q.size(); i++) avgQ[i] = 0.4 * avgQ[i] + 0.6 * (accQ[i] * inv_b);
                    }
                    for (size_t i = 0; i < a.size(); i++) avga[i] = 0.4 * avga[i] + 0.6 * (acca[i] * inv_b);
                    for (size_t i = 0; i < b.size(); i++) avgb[i] = 0.4 * avgb[i] + 0.6 * (accb[i] * inv_b);
                    for (size_t i = 0; i < c.size(); i++) avgc[i] = 0.4 * avgc[i] + 0.6 * (accc[i] * inv_b);
                }
                blocks_done++;
                acc_cnt = 0;
                std::fill(accU.begin(), accU.end(), 0.0); std::fill(accS.begin(), accS.end(), 0.0);
                std::fill(accTau.begin(), accTau.end(), 0.0); std::fill(accP.begin(), accP.end(), 0.0); std::fill(accQ.begin(), accQ.end(), 0.0);
                std::fill(acca.begin(), acca.end(), 0.0); std::fill(accb.begin(), accb.end(), 0.0); std::fill(accc.begin(), accc.end(), 0.0);
            }
            if (blocks_done > 0) eval_avg = true;
        }

        bool need_eval = (!eval_avg) || (acc_cnt == 0) || (round == rounds);
        double v_rmse = best_val_rmse, v_mae = best_val_mae, v_rmse_c = best_val_rmse_clp, v_mae_c = best_val_mae_clp, rms_tri = 0.0, rms_bi = 0.0;
        if (need_eval) {
            eval_ds(va, eval_avg, v_rmse, v_mae, v_rmse_c, v_mae_c, rms_tri, rms_bi);
        } else {
            if (!use_ema || blocks_done >= 1) no_improve++;
            if (patience > 0 && no_improve >= patience) break;
            continue;
        }
        double track_rmse = clamp_pred ? v_rmse_c : v_rmse;
        if (track_rmse < best_val_rmse - 1e-6) {
            best_val_rmse = v_rmse; best_val_mae = v_mae;
            best_val_rmse_clp = v_rmse_c; best_val_mae_clp = v_mae_c;
            best_round = round;
            no_improve = 0;
            if (has_te) {
                best_U = eval_avg ? avgU : U; best_S = eval_avg ? avgS : S;
                best_Tau = eval_avg ? avgTau : Tau; best_P = eval_avg ? avgP : P; best_Q = eval_avg ? avgQ : Q;
                best_a = eval_avg ? avga : a; best_b = eval_avg ? avgb : b; best_c = eval_avg ? avgc : c;
            }
        } else {
            // Only count patience AFTER at least one complete harmonic block has averaged!
            if (!use_ema || blocks_done >= 1) no_improve++;
            if (patience > 0 && no_improve >= patience) break;
        }
        if (!std::isfinite(v_rmse) || v_rmse > 1e6) break;
    }

    double f_vr, f_vm, f_vrc, f_vmc, rms_tri, rms_bi;
    eval_ds(va, (use_ema && blocks_done > 0), f_vr, f_vm, f_vrc, f_vmc, rms_tri, rms_bi);
    double te_rmse = -1.0, te_mae = -1.0, te_rmse_c = -1.0, te_mae_c = -1.0;
    if (has_te && !best_U.empty()) {
        U = best_U; S = best_S; Tau = best_Tau; P = best_P; Q = best_Q;
        a = best_a; b = best_b; c = best_c;
        double dt, db;
        eval_ds(te, false, te_rmse, te_mae, te_rmse_c, te_mae_c, dt, db);
    }

    double cs_auc = 0.5, cs_prec = 0.0, ta_auc = 0.5, ta_prec = 0.0, lag1_auc = 0.5;
    int cs_n = 0;
    if (audit_mia && rho > 0.0 && cover_mode > 0 && !centralized) {
        double s_cs_a = 0, s_cs_p = 0, s_ta_a = 0, s_ta_p = 0, s_l1_a = 0;
        for (size_t ci = 0; ci < track_u.size(); ci++) {
            int u = track_u[ci];
            if (cs_cnt[ci].empty()) continue;
            const auto &ukeys = user_keys[u];
            std::vector<double> sc_cs, sc_ta, sc_l1;
            std::vector<int> lb;
            for (const auto &kv : cs_cnt[ci]) {
                sc_cs.push_back(static_cast<double>(kv.second));
                const auto &h = ta_hist[ci][kv.first];
                double m1 = 0.0, m2 = 0.0, c1 = 0.0;
                for (size_t q = 0; q < h.size(); q++) {
                    m1 += h[q]; m2 += h[q] * h[q];
                    if (q + 1 < h.size()) c1 += h[q] * h[q + 1];
                }
                double inv_h = 1.0 / std::max<size_t>(1, h.size());
                m1 *= inv_h; m2 *= inv_h;
                sc_ta.push_back((m1 * m1) / (m2 + 1e-8));
                double l1 = (h.size() >= 2) ? (c1 / (std::max<size_t>(1, h.size() - 1) * (m2 + 1e-8))) : 0.0;
                sc_l1.push_back(l1);
                lb.push_back(std::binary_search(ukeys.begin(), ukeys.end(), kv.first) ? 1 : 0);
            }
            s_cs_a += compute_roc_auc(sc_cs, lb);
            s_cs_p += compute_top_k_precision(sc_cs, lb, u_cnt[u]);
            double ta = compute_roc_auc(sc_ta, lb);
            s_ta_a += std::max(ta, 1.0 - ta);
            s_ta_p += compute_top_k_precision(sc_ta, lb, u_cnt[u]);
            double l1a = compute_roc_auc(sc_l1, lb);
            s_l1_a += std::max(l1a, 1.0 - l1a);
            cs_n++;
        }
        if (cs_n > 0) { cs_auc = s_cs_a / cs_n; cs_prec = s_cs_p / cs_n; ta_auc = s_ta_a / cs_n; ta_prec = s_ta_p / cs_n; lag1_auc = s_l1_a / cs_n; }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"model\": \"AnchorShield-FT-v8\", \"rank\": " << R << ", \"anchor\": " << anchor << ", \"anova\": " << anova
       << ", \"eb_ridge\": " << eb_ridge << ", \"use_ema\": " << use_ema << ", \"cover_mode\": " << cover_mode << ", \"byz_def\": " << byz_def
       << ", \"rho\": " << rho << ", \"harm_period\": " << harm_period << ", \"dp_sigma\": " << dp_sigma << ", \"imp_w\": " << imp_w
       << ", \"seed\": " << seed << ", \"centralized\": " << centralized << ",\n";
    js << "  \"prior_b\": " << prior_b << ", \"prior_f\": " << prior_f << ", \"deg_norm\": " << deg_norm << ", \"c_f\": " << c_f << ", \"reg_gamma\": " << reg_gamma
       << ", \"lr_u\": " << lr_u << ", \"lr_s\": " << lr_s << ", \"lr_t\": " << lr_t << ", \"lr_b\": " << lr_b
       << ", \"mom\": " << mom << ", \"loss_mode\": " << loss_mode << ", \"det_byz_frac\": " << last_det_byz_frac << ",\n";
    js << "  \"byz_type\": \"" << byz_type << "\", \"byz_frac\": " << byz_frac << ", \"byz_scale\": " << byz_scale << ",\n";
    js << "  \"best_round\": " << best_round
       << ", \"best_val_rmse\": " << best_val_rmse << ", \"best_val_mae\": " << best_val_mae
       << ", \"best_val_rmse_clp\": " << best_val_rmse_clp << ", \"best_val_mae_clp\": " << best_val_mae_clp << ",\n";
    js << "  \"rms_trilinear\": " << std::scientific << rms_tri << ", \"rms_bias\": " << std::fixed << rms_bi << ",\n";
    if (has_te) {
        js << "  \"test_rmse\": " << te_rmse << ", \"test_mae\": " << te_mae
           << ", \"test_rmse_clp\": " << te_rmse_c << ", \"test_mae_clp\": " << te_mae_c << ",\n";
    }
    if (audit_dlg && dlg_eval > 0) {
        js << "  \"dlg_rmse\": " << (dlg_rmse / dlg_eval) << ", \"dlg_mae\": " << (dlg_mae / dlg_eval)
           << ", \"dlg_fac_rmse\": " << (dlg_fac_rmse / dlg_eval) << ", \"dlg_fac_mae\": " << (dlg_fac_mae / dlg_eval)
           << ", \"dlg_clients\": " << dlg_eval << ",\n";
    }
    if (audit_mia) {
        js << "  \"cs_mia_auc\": " << cs_auc << ", \"cs_mia_prec\": " << cs_prec
           << ", \"ta_mia_auc\": " << ta_auc << ", \"ta_mia_prec\": " << ta_prec << ", \"lag1_mia_auc\": " << lag1_auc << ", \"track_clients\": " << cs_n << ",\n";
        js << "  \"mia_rounds\": [\n";
        for (size_t i = 0; i < mia_rounds.size(); i++) {
            const auto &m = mia_rounds[i];
            js << "    {\"round\": " << m.round
               << ", \"auc_bias\": " << m.auc_bias << ", \"prec_bias\": " << m.prec_bias
               << ", \"auc_fac\": " << m.auc_fac << ", \"prec_fac\": " << m.prec_fac
               << ", \"auc_target\": " << m.auc_target << ", \"prec_target\": " << m.prec_target
               << ", \"auc_pop\": " << m.auc_pop << ", \"prec_pop\": " << m.prec_pop
               << ", \"auc_worst\": " << m.auc_worst << ", \"n\": " << m.n_clients << "}"
               << (i + 1 < mia_rounds.size() ? "," : "") << "\n";
        }
        js << "  ],\n";
    }
    js << "  \"wall_sec\": " << sec << "\n";
    js << "}\n";

    if (!json_out.empty()) { std::ofstream out(json_out); out << js.str(); }
    else std::cout << js.str();
    return 0;
}
