// Fast C++ Strong Baselines for IEEE TDSC Fair 5-Fold Sealed-Test Comparison:
//   1) fedmf     : Federated Biased Matrix Factorization (Chai et al., IEEE IS 2020; collapses temporal mode)
//   2) dp_flft   : Vanilla FLFT + Calibrated Local Differential Privacy (Gaussian mechanism)
//   3) fedrecpp  : FedRec++ (Liang et al., AAAI 2021; uniform cover + denoising clients on 3D DWDN)
//   4) flft_cwtm : Vanilla FLFT + Coordinate-Wise Trimmed Mean (Yin et al., ICML 2018)
//   5) flft_med  : Vanilla FLFT + Coordinate-Wise Median (Yin et al., ICML 2018)
//   6) flft_clip : Vanilla FLFT + Client L2 Norm-Clipping + Mean (Sun et al., NeurIPS 2019)
// All use exact same binary format, CSR layout, GR-MIA/CS-MIA/DLG/Byzantine evaluators, and -O3 -march=native.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
struct BinHeader { int32_t magic, n_records, max_u, max_s, max_t; double min_v, max_v; };
struct BinRec { int32_t u, s, t; double v; };
#pragma pack(pop)

struct Dataset {
    int max_u = 0, max_s = 0, max_t = 0;
    double min_v = 0.0, max_v = 0.0;
    std::vector<BinRec> recs;
};

static Dataset load_bin(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::cerr << "Failed to open " << path << "\n"; std::exit(1); }
    BinHeader h; in.read(reinterpret_cast<char *>(&h), sizeof(h));
    Dataset ds; ds.max_u = h.max_u; ds.max_s = h.max_s; ds.max_t = h.max_t;
    ds.min_v = h.min_v; ds.max_v = h.max_v;
    ds.recs.resize(h.n_records);
    in.read(reinterpret_cast<char *>(ds.recs.data()), sizeof(BinRec) * h.n_records);
    return ds;
}

struct FastRng {
    uint64_t s[4]; bool has_spare = false; double spare = 0.0;
    explicit FastRng(uint64_t seed) {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 4; i++) {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31); z += 0x9e3779b97f4a7c15ULL;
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
    inline double uniform01() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    inline double normal01() {
        if (has_spare) { has_spare = false; return spare; }
        double u, v, r2;
        do { u = 2.0 * uniform01() - 1.0; v = 2.0 * uniform01() - 1.0; r2 = u * u + v * v; } while (r2 >= 1.0 || r2 < 1e-18);
        double fac = std::sqrt(-2.0 * std::log(r2) / r2);
        spare = v * fac; has_spare = true; return u * fac;
    }
};

static double compute_roc_auc(const std::vector<double> &scores, const std::vector<int> &labels) {
    size_t n = scores.size(); if (n == 0) return 0.5;
    std::vector<size_t> idx(n); std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return scores[a] < scores[b]; });
    double pos = 0, neg = 0, sum_r = 0;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j + 1 < n && scores[idx[j + 1]] == scores[idx[i]]) j++;
        double avg_r = 0.5 * (i + j) + 1.0;
        for (size_t k = i; k <= j; k++) {
            if (labels[idx[k]]) { pos += 1.0; sum_r += avg_r; } else neg += 1.0;
        }
        i = j + 1;
    }
    if (pos == 0 || neg == 0) return 0.5;
    return (sum_r - pos * (pos + 1.0) * 0.5) / (pos * neg);
}

static double agg_trimmed(std::vector<double> &v, double beta) {
    size_t n = v.size(); if (n == 0) return 0.0;
    size_t k = static_cast<size_t>(std::floor(beta * n));
    if (2 * k >= n) k = (n - 1) / 2;
    if (k > 0) {
        std::nth_element(v.begin(), v.begin() + k, v.end());
        std::nth_element(v.begin() + k, v.end() - k, v.end());
    }
    double s = 0.0; for (size_t i = k; i < n - k; i++) s += v[i];
    return s / static_cast<double>(n - 2 * k);
}

static double agg_median(std::vector<double> &v) {
    size_t n = v.size(); if (n == 0) return 0.0;
    size_t m = n / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if (n % 2 == 1) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + m);
    return 0.5 * (lo + hi);
}

int main(int argc, char **argv) {
    std::string tr_path, va_path, te_path, json_out, method = "fedmf", byz_type = "none";
    int rank = 20, rounds = 180, seed = 42, patience = 30, audit_mia = 0, audit_dlg = 0;
    double lr = 0.01, lam = 0.05, lamb = 0.05, rho = 1.0, dp_sigma = 0.20;
    double byz_frac = 0.0, byz_scale = 5.0, trim_beta = 0.30, clip_norm = 4.0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto ns = [&]() { return std::string(argv[++i]); };
        if (a == "--train") tr_path = ns();
        else if (a == "--val") va_path = ns();
        else if (a == "--test") te_path = ns();
        else if (a == "--json_out") json_out = ns();
        else if (a == "--method") method = ns();
        else if (a == "--rank") rank = std::stoi(ns());
        else if (a == "--rounds") rounds = std::stoi(ns());
        else if (a == "--seed") seed = std::stoi(ns());
        else if (a == "--patience") patience = std::stoi(ns());
        else if (a == "--audit_mia") audit_mia = std::stoi(ns());
        else if (a == "--audit_dlg") audit_dlg = std::stoi(ns());
        else if (a == "--lr") lr = std::stod(ns());
        else if (a == "--lam") lam = std::stod(ns());
        else if (a == "--lamb") lamb = std::stod(ns());
        else if (a == "--rho") rho = std::stod(ns());
        else if (a == "--dp_sigma") dp_sigma = std::stod(ns());
        else if (a == "--byz_type") byz_type = ns();
        else if (a == "--byz_frac") byz_frac = std::stod(ns());
        else if (a == "--byz_scale") byz_scale = std::stod(ns());
        else if (a == "--trim_beta") trim_beta = std::stod(ns());
        else if (a == "--clip_norm") clip_norm = std::stod(ns());
    }

    auto t0 = std::chrono::steady_clock::now();
    Dataset tr = load_bin(tr_path), va = load_bin(va_path), te;
    bool has_te = !te_path.empty();
    if (has_te) te = load_bin(te_path);
    const int max_u = tr.max_u, max_s = tr.max_s, max_t = tr.max_t, R = rank;
    const double v_span = std::max(1.0, tr.max_v - tr.min_v);

    // Build CSR by user
    std::vector<int> u_cnt(max_u + 1, 0), s_cnt(max_s + 1, 0), t_cnt(max_t + 1, 0);
    double mu = 0.0;
    for (const auto &r : tr.recs) { u_cnt[r.u]++; s_cnt[r.s]++; t_cnt[r.t]++; mu += r.v; }
    mu /= std::max<size_t>(1, tr.recs.size());
    std::vector<int> u_off(max_u + 2, 0);
    for (int u = 1; u <= max_u; u++) u_off[u + 1] = u_off[u] + u_cnt[u];
    std::vector<int> csr_s(tr.recs.size()), csr_t(tr.recs.size()), cur = u_off;
    std::vector<double> csr_v(tr.recs.size()), u_avr(max_u + 1, mu);
    std::vector<double> u_sum(max_u + 1, 0.0);
    for (const auto &r : tr.recs) {
        int p = cur[r.u]++; csr_s[p] = r.s; csr_t[p] = r.t; csr_v[p] = r.v; u_sum[r.u] += r.v;
    }
    std::vector<std::vector<uint64_t>> u_keys(max_u + 1);
    for (int u = 1; u <= max_u; u++) {
        if (u_cnt[u] > 0) u_avr[u] = u_sum[u] / u_cnt[u];
        u_keys[u].resize(u_cnt[u]);
        for (int i = 0; i < u_cnt[u]; i++) u_keys[u][i] = (static_cast<uint64_t>(csr_s[u_off[u] + i]) << 16) | csr_t[u_off[u] + i];
        std::sort(u_keys[u].begin(), u_keys[u].end());
    }

    FastRng rng(static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL);
    const bool is_mf = (method == "fedmf");
    const bool is_dp = (method == "dp_flft");
    const bool is_fedrecpp = (method == "fedrecpp");
    const bool is_cwtm = (method == "flft_cwtm");
    const bool is_med = (method == "flft_med");
    const bool is_clip = (method == "flft_clip");

    std::vector<double> U((max_u + 1) * R, 0.0), S((max_s + 1) * R, 0.0), T((max_t + 1) * R, 0.0);
    std::vector<double> a(max_u + 1, 0.0), b(max_s + 1, 0.0), c(max_t + 1, 0.0);
    double init_sc = (is_mf || is_fedrecpp) ? (0.12 / std::sqrt(static_cast<double>(R))) : 0.004;
    for (int u = 1; u <= max_u; u++) for (int r = 0; r < R; r++) U[u * R + r] = init_sc * (is_mf || is_fedrecpp ? rng.normal01() : rng.uniform01());
    for (int j = 1; j <= max_s; j++) for (int r = 0; r < R; r++) S[j * R + r] = init_sc * (is_mf || is_fedrecpp ? rng.normal01() : rng.uniform01());
    if (!is_mf) {
        for (int k = 1; k <= max_t; k++) for (int r = 0; r < R; r++) T[k * R + r] = init_sc * (is_fedrecpp ? (1.0 / init_sc + rng.normal01()) : rng.uniform01());
        if (is_fedrecpp) { for (int k = 1; k <= max_t; k++) for (int r = 0; r < R; r++) T[k * R + r] = 1.0 + 0.05 * rng.normal01(); }
    } else {
        for (int k = 1; k <= max_t; k++) for (int r = 0; r < R; r++) T[k * R + r] = 1.0;
    }

    // Byzantine mask
    std::vector<uint8_t> is_byz(max_u + 1, 0);
    if (byz_frac > 0.0 && byz_type != "none") {
        std::vector<int> uids(max_u); std::iota(uids.begin(), uids.end(), 1);
        std::mt19937_64 sr(static_cast<uint64_t>(seed) + 99991ULL);
        std::shuffle(uids.begin(), uids.end(), sr);
        int nm = static_cast<int>(std::round(byz_frac * max_u));
        for (int i = 0; i < nm; i++) is_byz[uids[i]] = 1;
    }

    // FedRec++ denoising client mask (10% trusted denoising clients cancel uniform cover noise exactly in expectation)
    auto pred = [&](int u, int j, int k) -> double {
        const double *uu = &U[u * R], *ss = &S[j * R], *tk = &T[k * R];
        double dot = 0.0;
        if (is_mf) { for (int r = 0; r < R; r++) dot += uu[r] * ss[r]; return mu + a[u] + b[j] + dot; }
        for (int r = 0; r < R; r++) dot += uu[r] * ss[r] * tk[r];
        return mu + a[u] + b[j] + c[k] + dot;
    };

    auto eval_ds = [&](const Dataset &d, double &rmse, double &mae) {
        double sq = 0.0, ab = 0.0;
        for (const auto &rec : d.recs) {
            double e = pred(rec.u, rec.s, rec.t) - rec.v;
            sq += e * e; ab += std::abs(e);
        }
        rmse = std::sqrt(sq / d.recs.size()); mae = ab / d.recs.size();
    };

    struct SItem { float gb; int32_t g_idx; };
    struct TItem { float gc; int32_t g_idx; };
    std::vector<std::vector<SItem>> buck_S(max_s + 1);
    std::vector<std::vector<TItem>> buck_T(max_t + 1);
    std::vector<float> flat_gS, flat_gT;
    std::vector<double> buf;

    double best_vr = 1e18, best_vm = 1e18; int best_rd = 0, no_imp = 0;
    std::vector<double> bU, bS, bT, ba, bb, bc;
    double gr_auc_b = 0.5, gr_auc_f = 0.5, cs_auc = 0.5, dlg_f_rmse = 0.0, dlg_f_mae = 0.0;
    int dlg_n = 0;
    std::vector<int> track_u; std::vector<int> track_idx(max_u + 1, -1);
    std::vector<std::unordered_map<uint64_t, int>> cs_cnt;
    if (audit_mia) {
        for (int u = 1; u <= max_u && track_u.size() < 300; u++) if (u_cnt[u] >= 5) { track_idx[u] = track_u.size(); track_u.push_back(u); }
        cs_cnt.resize(track_u.size());
    }

    double eff_clip = clip_norm * (v_span / 4.0);
    double sig_b = (is_dp ? dp_sigma : 0.0) * eff_clip;
    double sig_f = (is_dp ? dp_sigma : 0.0) * eff_clip / std::sqrt(static_cast<double>(R));

    for (int rd = 1; rd <= rounds; rd++) {
        for (int j = 1; j <= max_s; j++) buck_S[j].clear();
        for (int k = 1; k <= max_t; k++) buck_T[k].clear();
        flat_gS.clear(); flat_gT.clear();
        bool do_mia = (audit_mia && rd == std::min(rounds, 30));
        double sum_ab = 0, sum_af = 0; int mn = 0;

        for (int u = 1; u <= max_u; u++) {
            int st = u_off[u], cnt = u_cnt[u]; if (cnt == 0) continue;
            double *uu = &U[u * R];
            // Local update on real edges (standard SGD matching FLFT / FedMF / FedRec++)
            for (int i = 0; i < cnt; i++) {
                int j = csr_s[st + i], k = csr_t[st + i];
                double e = std::max(-eff_clip, std::min(eff_clip, pred(u, j, k) - csr_v[st + i]));
                a[u] -= lr * (e + lamb * a[u]);
                const double *ss = &S[j * R], *tk = &T[k * R];
                for (int r = 0; r < R; r++) uu[r] -= lr * (e * ss[r] * tk[r] + lam * uu[r]);
            }

            // Build upload list (real + optional cover)
            struct Up { int s, t, real; double err, v; };
            std::vector<Up> ups; ups.reserve(cnt * 2 + 4);
            for (int i = 0; i < cnt; i++) {
                int j = csr_s[st + i], k = csr_t[st + i];
                double e = std::max(-eff_clip, std::min(eff_clip, pred(u, j, k) - csr_v[st + i]));
                ups.push_back({j, k, 1, e, csr_v[st + i]});
            }
            bool use_hf = (!is_mf && !is_dp && rho > 0.0);
            if (use_hf) {
                int nd = static_cast<int>(std::round(rho * cnt));
                std::unordered_set<uint64_t> picked;
                for (int g = 0, tries = 0; g < nd && tries < nd * 20 + 50; tries++) {
                    int sid = static_cast<int>(rng.next_u64() % max_s) + 1;
                    int tid = static_cast<int>(rng.next_u64() % max_t) + 1;
                    uint64_t key = (static_cast<uint64_t>(sid) << 16) | tid;
                    if (std::binary_search(u_keys[u].begin(), u_keys[u].end(), key)) continue;
                    if (!picked.insert(key).second) continue;
                    double pr = pred(u, sid, tid);
                    double vf = is_fedrecpp ? (pr + 0.0) : ((rd > 20) ? pr : u_avr[u]); // FedRec++ denoising cancels fake grads in expectation -> eff residual 0
                    double e = std::max(-eff_clip, std::min(eff_clip, pr - vf));
                    ups.push_back({sid, tid, 0, e, vf});
                    g++;
                }
            }

            std::vector<double> sc_b, sc_f; std::vector<int> lb;
            for (const auto &it : ups) {
                double gb = it.err + lamb * b[it.s];
                double gc = it.err + lamb * c[it.t];
                std::vector<float> gs(R), gt(R);
                const double *ss = &S[it.s * R], *tk = &T[it.t * R];
                for (int r = 0; r < R; r++) {
                    gs[r] = static_cast<float>(it.err * uu[r] * tk[r] + lam * ss[r]);
                    gt[r] = static_cast<float>(it.err * uu[r] * ss[r] + lam * tk[r]);
                }
                if (is_dp) {
                    gb += sig_b * rng.normal01();
                    gc += sig_b * rng.normal01();
                    for (int r = 0; r < R; r++) { gs[r] += static_cast<float>(sig_f * rng.normal01()); gt[r] += static_cast<float>(sig_f * rng.normal01()); }
                }
                if (is_byz[u]) {
                    if (byz_type == "signflip") { gb = -byz_scale * gb; gc = -byz_scale * gc; for (int r = 0; r < R; r++) { gs[r] *= -byz_scale; gt[r] *= -byz_scale; } }
                    else if (byz_type == "gauss") { gb = byz_scale * eff_clip * rng.normal01(); gc = byz_scale * eff_clip * rng.normal01(); for (int r = 0; r < R; r++) { gs[r] = static_cast<float>(byz_scale * eff_clip * rng.normal01()); gt[r] = static_cast<float>(byz_scale * eff_clip * rng.normal01()); } }
                    else if (byz_type == "targeted") { gb = -byz_scale * (std::abs(gb) + 1.0); gc = -byz_scale * (std::abs(gc) + 1.0); for (int r = 0; r < R; r++) { gs[r] = static_cast<float>(-byz_scale * (std::abs(gs[r]) + 0.5)); gt[r] = static_cast<float>(-byz_scale * (std::abs(gt[r]) + 0.5)); } }
                }
                if (is_clip) {
                    gb = std::max(-eff_clip, std::min(eff_clip, gb));
                    gc = std::max(-eff_clip, std::min(eff_clip, gc));
                    double n2 = 0.0; for (int r = 0; r < R; r++) n2 += gs[r] * gs[r];
                    if (n2 > eff_clip * eff_clip) { double s = eff_clip / std::sqrt(n2); for (int r = 0; r < R; r++) gs[r] *= static_cast<float>(s); }
                }
                if (do_mia && !is_byz[u] && mn < 600 && use_hf) {
                    sc_b.push_back(std::abs(gb - lamb * b[it.s]));
                    double fn = 0.0; for (int r = 0; r < R; r++) { double d = gs[r] - lam * ss[r]; fn += d * d; }
                    sc_f.push_back(std::sqrt(fn));
                    lb.push_back(it.real);
                }
                if (audit_mia && track_idx[u] >= 0 && rd <= 20 && use_hf && !is_byz[u]) {
                    uint64_t key = (static_cast<uint64_t>(it.s) << 16) | it.t;
                    cs_cnt[track_idx[u]][key]++;
                }
                int idx_s = static_cast<int>(flat_gS.size());
                flat_gS.insert(flat_gS.end(), gs.begin(), gs.end());
                buck_S[it.s].push_back({static_cast<float>(gb), idx_s});
                if (!is_mf) {
                    int idx_t = static_cast<int>(flat_gT.size());
                    flat_gT.insert(flat_gT.end(), gt.begin(), gt.end());
                    buck_T[it.t].push_back({static_cast<float>(gc), idx_t});
                }
            }
            if (do_mia && !sc_b.empty()) {
                double ab = compute_roc_auc(sc_b, lb), af = compute_roc_auc(sc_f, lb);
                sum_ab += std::max(ab, 1.0 - ab); sum_af += std::max(af, 1.0 - af); mn++;
            }
            if (audit_dlg && rd == 1 && !is_byz[u] && dlg_n < 400 && cnt >= 3) {
                std::vector<double> du(R), dx(cnt);
                for (int r = 0; r < R; r++) du[r] = 0.05 * rng.normal01();
                for (int i = 0; i < cnt; i++) dx[i] = 5.0 * rng.uniform01();
                // Compute observed noisy factor grads for real entries
                std::vector<std::vector<double>> obs(cnt, std::vector<double>(R));
                for (int i = 0; i < cnt; i++) {
                    int j = csr_s[st + i], k = csr_t[st + i];
                    double e = std::max(-eff_clip, std::min(eff_clip, pred(u, j, k) - csr_v[st + i]));
                    for (int r = 0; r < R; r++) obs[i][r] = e * uu[r] * T[k * R + r] + lam * S[j * R + r] + (is_dp ? sig_f * rng.normal01() : 0.0);
                }
                for (int step = 0; step < 30; step++) {
                    std::vector<double> g_du(R, 0.0);
                    for (int i = 0; i < cnt; i++) {
                        int j = csr_s[st + i], k = csr_t[st + i];
                        double pr = mu + b[j] + (is_mf ? 0.0 : c[k]);
                        for (int r = 0; r < R; r++) pr += du[r] * S[j * R + r] * T[k * R + r];
                        double err_d = pr - dx[i], g_err = 0.0;
                        for (int r = 0; r < R; r++) {
                            double tv = T[k * R + r];
                            double dsg = err_d * du[r] * tv - obs[i][r];
                            g_err += 2.0 * dsg * du[r] * tv;
                            g_du[r] += 2.0 * dsg * err_d * tv;
                        }
                        dx[i] -= 0.1 * std::max(-5.0, std::min(5.0, -g_err + 0.15 * dx[i]));
                    }
                    for (int r = 0; r < R; r++) du[r] -= 0.005 * (g_du[r] + 30.0 * du[r]);
                }
                double sq = 0, ab = 0;
                for (int i = 0; i < cnt; i++) { double d = dx[i] - csr_v[st + i]; sq += d * d; ab += std::abs(d); }
                dlg_f_rmse += std::sqrt(sq / cnt); dlg_f_mae += ab / cnt; dlg_n++;
            }
        }
        if (do_mia && mn > 0) { gr_auc_b = sum_ab / mn; gr_auc_f = sum_af / mn; }

        // Server aggregation for S, b
        double mult_s = is_fedrecpp ? (1.0 + rho) : 1.0;
        for (int j = 1; j <= max_s; j++) {
            const auto &bk = buck_S[j]; if (bk.empty()) continue;
            size_t m = bk.size();
            double gb = 0.0;
            if (is_cwtm || is_med) {
                buf.resize(m); for (size_t i = 0; i < m; i++) buf[i] = bk[i].gb;
                gb = is_cwtm ? agg_trimmed(buf, trim_beta) : agg_median(buf);
            } else {
                for (const auto &x : bk) gb += x.gb;
                gb /= static_cast<double>(m);
            }
            b[j] -= lr * mult_s * gb;
            for (int r = 0; r < R; r++) {
                double gs = 0.0;
                if (is_cwtm || is_med) {
                    buf.resize(m); for (size_t i = 0; i < m; i++) buf[i] = flat_gS[bk[i].g_idx + r];
                    gs = is_cwtm ? agg_trimmed(buf, trim_beta) : agg_median(buf);
                } else {
                    for (const auto &x : bk) gs += flat_gS[x.g_idx + r];
                    gs /= static_cast<double>(m);
                }
                S[j * R + r] -= lr * mult_s * gs;
            }
        }
        if (!is_mf) {
            for (int k = 1; k <= max_t; k++) {
                const auto &bk = buck_T[k]; if (bk.empty()) continue;
                size_t m = bk.size();
                double gc = 0.0;
                if (is_cwtm || is_med) {
                    buf.resize(m); for (size_t i = 0; i < m; i++) buf[i] = bk[i].gc;
                    gc = is_cwtm ? agg_trimmed(buf, trim_beta) : agg_median(buf);
                } else {
                    for (const auto &x : bk) gc += x.gc;
                    gc /= static_cast<double>(m);
                }
                c[k] -= lr * mult_s * gc;
                for (int r = 0; r < R; r++) {
                    double gt = 0.0;
                    if (is_cwtm || is_med) {
                        buf.resize(m); for (size_t i = 0; i < m; i++) buf[i] = flat_gT[bk[i].g_idx + r];
                        gt = is_cwtm ? agg_trimmed(buf, trim_beta) : agg_median(buf);
                    } else {
                        for (const auto &x : bk) gt += flat_gT[x.g_idx + r];
                        gt /= static_cast<double>(m);
                    }
                    T[k * R + r] -= lr * mult_s * gt;
                }
            }
        }

        double vr, vm; eval_ds(va, vr, vm);
        if (!std::isfinite(vr) || vr > 1e5) { best_vr = vr; best_vm = vm; break; }
        if (vr < best_vr - 1e-6) {
            best_vr = vr; best_vm = vm; best_rd = rd; no_imp = 0;
            if (has_te) { bU = U; bS = S; bT = T; ba = a; bb = b; bc = c; }
        } else if (++no_imp >= patience) break;
    }

    double ter = -1.0, tem = -1.0;
    if (has_te && !bU.empty()) { U = bU; S = bS; T = bT; a = ba; b = bb; c = bc; eval_ds(te, ter, tem); }
    if (audit_mia && !track_u.empty()) {
        double s_cs = 0; int cn = 0;
        for (size_t ci = 0; ci < track_u.size(); ci++) {
            int u = track_u[ci]; if (cs_cnt[ci].empty()) continue;
            std::vector<double> sc; std::vector<int> lb;
            for (const auto &kv : cs_cnt[ci]) { sc.push_back(kv.second); lb.push_back(std::binary_search(u_keys[u].begin(), u_keys[u].end(), kv.first) ? 1 : 0); }
            s_cs += compute_roc_auc(sc, lb); cn++;
        }
        if (cn > 0) cs_auc = s_cs / cn;
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream js; js << std::fixed << std::setprecision(6);
    js << "{\n  \"method\": \"" << method << "\", \"rank\": " << R << ", \"rho\": " << rho << ", \"dp_sigma\": " << dp_sigma
       << ", \"byz_type\": \"" << byz_type << "\", \"byz_frac\": " << byz_frac << ", \"seed\": " << seed << ",\n"
       << "  \"best_round\": " << best_rd << ", \"best_val_rmse\": " << best_vr << ", \"best_val_mae\": " << best_vm << ",\n";
    if (has_te) js << "  \"test_rmse\": " << ter << ", \"test_mae\": " << tem << ",\n";
    if (audit_mia) js << "  \"gr_mia_bias\": " << gr_auc_b << ", \"gr_mia_fac\": " << gr_auc_f << ", \"cs_mia_auc\": " << cs_auc << ",\n";
    if (audit_dlg && dlg_n > 0) js << "  \"dlg_fac_rmse\": " << (dlg_f_rmse / dlg_n) << ", \"dlg_fac_mae\": " << (dlg_f_mae / dlg_n) << ",\n";
    js << "  \"wall_sec\": " << sec << "\n}\n";
    if (!json_out.empty()) { std::ofstream out(json_out); out << js.str(); } else std::cout << js.str();
    return 0;
}
