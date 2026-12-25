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

struct JavaRandom {
    uint64_t seed;
    explicit JavaRandom(int64_t s) {
        seed = (static_cast<uint64_t>(s) ^ 0x5DEECE66DULL) & ((1ULL << 48) - 1);
    }
    int32_t next(int bits) {
        seed = (seed * 0x5DEECE66DULL + 0xBULL) & ((1ULL << 48) - 1);
        return static_cast<int32_t>(seed >> (48 - bits));
    }
    int32_t nextInt(int32_t bound) {
        if ((bound & -bound) == bound) {
            return static_cast<int32_t>((static_cast<int64_t>(bound) * static_cast<int64_t>(next(31))) >> 31);
        }
        int32_t bits, val;
        do {
            bits = next(31);
            val = bits % bound;
        } while (bits - val + (bound - 1) < 0);
        return val;
    }
};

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

Dataset load_bin(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "Failed to open " << path << "\n";
        std::exit(1);
    }
    BinHeader h;
    in.read(reinterpret_cast<char *>(&h), sizeof(h));
    if (h.magic != 0x464C4654) {
        std::cerr << "Bad magic in " << path << "\n";
        std::exit(1);
    }
    Dataset ds;
    ds.max_u = h.max_u;
    ds.max_s = h.max_s;
    ds.max_t = h.max_t;
    ds.min_v = h.min_v;
    ds.max_v = h.max_v;
    ds.recs.resize(h.n_records);
    in.read(reinterpret_cast<char *>(ds.recs.data()), sizeof(BinRec) * h.n_records);
    return ds;
}

inline double apply_phi(double z, int na_mode, double min_v, double max_v) {
    if (na_mode == 0) return z;
    double sig = 1.0 / (1.0 + std::exp(-z));
    if (z < min_v) return min_v + sig;
    if (z > max_v) return max_v * sig;
    return z * sig;
}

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
        for (size_t k = i; k <= j; k++) {
            if (labels[idx[k]] == 1) sum_ranks += avg_rank;
        }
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
    for (size_t i = 0; i < std::min(K, n); i++) {
        if (labels[idx[i]] == 1) hits++;
    }
    return static_cast<double>(hits) / static_cast<double>(K);
}

int main(int argc, char **argv) {
    std::string tr_path, va_path, te_path, json_out;
    int rank = 20, rounds = 200, seed = 42, na_mode = 0, bug_iter = 0;
    int start_hybrid = 20, local_iters = 20, patience = 0, centralized = 0;
    int audit_mia = 0, audit_dlg = 0, exact_java_order = 0;
    double eta = 0.001, lam = 0.1, lam_b = 0.01, rho = 0.0, initscale = 0.004;
    double byz_frac = 0.0, byz_scale = 5.0;
    std::string byz_type = "none";

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next_s = [&]() { return std::string(argv[++i]); };
        if (a == "--train") tr_path = next_s();
        else if (a == "--val") va_path = next_s();
        else if (a == "--test") te_path = next_s();
        else if (a == "--json_out") json_out = next_s();
        else if (a == "--rank") rank = std::stoi(next_s());
        else if (a == "--rounds") rounds = std::stoi(next_s());
        else if (a == "--seed") seed = std::stoi(next_s());
        else if (a == "--na") na_mode = std::stoi(next_s());
        else if (a == "--bug_iter") bug_iter = std::stoi(next_s());
        else if (a == "--start_hybrid") start_hybrid = std::stoi(next_s());
        else if (a == "--local_iters") local_iters = std::stoi(next_s());
        else if (a == "--patience") patience = std::stoi(next_s());
        else if (a == "--centralized") centralized = std::stoi(next_s());
        else if (a == "--audit_mia") audit_mia = std::stoi(next_s());
        else if (a == "--audit_dlg") audit_dlg = std::stoi(next_s());
        else if (a == "--exact_java") exact_java_order = std::stoi(next_s());
        else if (a == "--eta") eta = std::stod(next_s());
        else if (a == "--lam") lam = std::stod(next_s());
        else if (a == "--lam_b") lam_b = std::stod(next_s());
        else if (a == "--rho") rho = std::stod(next_s());
        else if (a == "--initscale") initscale = std::stod(next_s());
        else if (a == "--byz_frac") byz_frac = std::stod(next_s());
        else if (a == "--byz_scale") byz_scale = std::stod(next_s());
        else if (a == "--byz_type") byz_type = next_s();
    }

    auto t0 = std::chrono::steady_clock::now();
    Dataset tr = load_bin(tr_path);
    Dataset va = load_bin(va_path);
    Dataset te;
    bool has_te = !te_path.empty();
    if (has_te) te = load_bin(te_path);

    int max_u = tr.max_u, max_s = tr.max_s, max_t = tr.max_t;
    double min_v = tr.min_v, max_v = tr.max_v;

    std::vector<int> u_cnt(max_u + 1, 0), u_off(max_u + 2, 0);
    for (const auto &r : tr.recs) u_cnt[r.u]++;
    for (int u = 1; u <= max_u; u++) u_off[u + 1] = u_off[u] + u_cnt[u];
    std::vector<int> cur_pos = u_off;
    std::vector<int32_t> csr_s(tr.recs.size()), csr_t(tr.recs.size());
    std::vector<double> csr_v(tr.recs.size());
    std::vector<double> user_avr(max_u + 1, 0.0);
    std::vector<std::vector<uint64_t>> user_keys(max_u + 1);
    for (int u = 1; u <= max_u; u++) user_keys[u].reserve(u_cnt[u]);
    for (const auto &r : tr.recs) {
        int p = cur_pos[r.u]++;
        csr_s[p] = r.s;
        csr_t[p] = r.t;
        csr_v[p] = r.v;
        user_avr[r.u] += r.v;
        user_keys[r.u].push_back((static_cast<uint64_t>(r.s) << 16) | static_cast<uint64_t>(r.t));
    }
    int max_deg = 0;
    for (int u = 1; u <= max_u; u++) {
        if (u_cnt[u] > 0) user_avr[u] /= u_cnt[u];
        if (u_cnt[u] > max_deg) max_deg = u_cnt[u];
        std::sort(user_keys[u].begin(), user_keys[u].end());
    }

    int R = rank;
    int stride = R + 1;
    std::vector<double> U((max_u + 1) * stride, 0.0);
    std::vector<double> S((max_s + 1) * stride, 0.0);
    std::vector<double> T((max_t + 1) * stride, 0.0);
    std::vector<double> a(max_u + 1, 0.0), b(max_s + 1, 0.0), c(max_t + 1, 0.0);

    JavaRandom rng(seed);
    for (int i = 0; i <= max_u; i++) {
        for (int r = 0; r <= R; r++) U[i * stride + r] = initscale * rng.nextInt(1000) / 1000.0;
        a[i] = initscale * rng.nextInt(1000) / 1000.0;
    }
    for (int i = 0; i <= max_s; i++) {
        for (int r = 0; r <= R; r++) S[i * stride + r] = initscale * rng.nextInt(1000) / 1000.0;
        b[i] = initscale * rng.nextInt(1000) / 1000.0;
    }
    for (int i = 0; i <= max_t; i++) {
        for (int r = 0; r <= R; r++) T[i * stride + r] = initscale * rng.nextInt(1000) / 1000.0;
        c[i] = initscale * rng.nextInt(1000) / 1000.0;
    }

    std::vector<uint8_t> is_byz(max_u + 1, 0);
    std::mt19937_64 aux_rng(static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL);
    if (byz_frac > 0.0 && byz_type != "none") {
        std::vector<int> uids(max_u);
        std::iota(uids.begin(), uids.end(), 1);
        std::shuffle(uids.begin(), uids.end(), aux_rng);
        int n_mal = static_cast<int>(std::round(byz_frac * max_u));
        for (int i = 0; i < n_mal; i++) is_byz[uids[i]] = 1;
    }
    std::normal_distribution<double> norm01(0.0, 1.0);

    int max_total_upload = static_cast<int>(max_deg * (1.0 + rho)) + 16;
    std::vector<int32_t> buf_j(max_total_upload), buf_k(max_total_upload);
    std::vector<double> buf_sg(max_total_upload * R), buf_tg(max_total_upload * R);
    std::vector<double> buf_bg(max_total_upload), buf_cg(max_total_upload);
    std::vector<int> buf_is_real(max_total_upload);
    std::vector<double> u_grad(R + 1), temp_U(R + 1);

    auto eval_ds = [&](const Dataset &d, double &rmse, double &mae, double &rms_trilin, double &rms_bias) {
        double sq = 0.0, ab = 0.0, sq_tri = 0.0, sq_bi = 0.0;
        for (const auto &rec : d.recs) {
            const double *uu = &U[rec.u * stride];
            const double *ss = &S[rec.s * stride];
            const double *tt = &T[rec.t * stride];
            double tri = 0.0;
            for (int r = 1; r <= R; r++) tri += uu[r] * ss[r] * tt[r];
            double bi = a[rec.u] + b[rec.s] + c[rec.t];
            double pred = apply_phi(tri + bi, na_mode, min_v, max_v);
            double diff = rec.v - pred;
            sq += diff * diff;
            ab += std::abs(diff);
            sq_tri += tri * tri;
            sq_bi += bi * bi;
        }
        double inv = 1.0 / std::max<size_t>(1, d.recs.size());
        rmse = std::sqrt(sq * inv);
        mae = ab * inv;
        rms_trilin = std::sqrt(sq_tri * inv);
        rms_bias = std::sqrt(sq_bi * inv);
    };

    struct MiaResult {
        int round = 0;
        double auc_bias = 0.0, prec_bias = 0.0;
        double auc_fac = 0.0, prec_fac = 0.0;
        double auc_early = 0.0, prec_early = 0.0;
        double auc_adapt = 0.0, prec_adapt = 0.0;
        int n_clients = 0;
    };
    std::vector<MiaResult> mia_results;

    double dlg_rmse = 0.0, dlg_mae = 0.0;
    int dlg_clients_eval = 0;
    std::vector<int> cs_clients;
    std::vector<int> cs_client_idx(max_u + 1, -1);
    std::vector<std::unordered_map<uint64_t, int>> cs_counts;
    std::vector<int> cs_seen_rounds;
    if (audit_mia) {
        for (int u = 1; u <= max_u && static_cast<int>(cs_clients.size()) < 500; u++) {
            if (u_cnt[u] >= 5) {
                cs_client_idx[u] = static_cast<int>(cs_clients.size());
                cs_clients.push_back(u);
            }
        }
        cs_counts.resize(cs_clients.size());
        cs_seen_rounds.assign(cs_clients.size(), 0);
    }

    double best_val_rmse = 1e18, best_val_mae = 1e18;
    int best_round = 0, no_improve = 0;
    std::vector<double> best_U, best_S, best_T, best_a, best_b, best_c;

    std::vector<int> all_tr_idx;
    if (centralized) {
        all_tr_idx.resize(tr.recs.size());
        std::iota(all_tr_idx.begin(), all_tr_idx.end(), 0);
    }

    for (int round = 1; round <= rounds; round++) {
        bool do_mia_this_round = (audit_mia && rho > 0.0 && (round == 5 || round == 30 || round == 80 || round == rounds));
        double sum_auc_b = 0, sum_prec_b = 0, sum_auc_f = 0, sum_prec_f = 0;
        double sum_auc_e = 0, sum_prec_e = 0, sum_auc_a = 0, sum_prec_a = 0;
        int mia_cnt = 0;
        std::vector<uint8_t> mia_done;
        if (do_mia_this_round) mia_done.assign(max_u + 1, 0);

        if (centralized) {
            std::shuffle(all_tr_idx.begin(), all_tr_idx.end(), aux_rng);
            for (int idx : all_tr_idx) {
                const auto &rec = tr.recs[idx];
                int u = rec.u, sid = rec.s, tid = rec.t;
                double *uu = &U[u * stride];
                double *ss = &S[sid * stride];
                double *tt = &T[tid * stride];
                double pre = a[u] + b[sid] + c[tid];
                for (int r = 1; r <= R; r++) pre += uu[r] * ss[r] * tt[r];
                double pred = apply_phi(pre, na_mode, min_v, max_v);
                double err = pred - rec.v;
                for (int r = 1; r <= R; r++) {
                    double ur = uu[r], sr = ss[r], trv = tt[r];
                    uu[r] = ur - eta * (err * sr * trv + lam * ur);
                    ss[r] = sr - eta * (err * ur * trv + lam * sr);
                    tt[r] = trv - eta * (err * ur * sr + lam * trv);
                }
                a[u] -= eta * (err + lam_b * a[u]);
                b[sid] -= eta * (err + lam_b * b[sid]);
                c[tid] -= eta * (err + lam_b * c[tid]);
            }
        } else {
            for (int iter = 1; iter <= max_u; iter++) {
                int u = rng.nextInt(max_u) + 1;
                int st = u_off[u], cnt = u_cnt[u];
                if (cnt == 0) continue;
                int eff_iter = bug_iter ? iter : round;
                double *uu = &U[u * stride];
                int out_n = 0;

                for (int idx = 0; idx < cnt; idx++) {
                    int sid = csr_s[st + idx];
                    int tid = csr_t[st + idx];
                    double val = csr_v[st + idx];
                    const double *ss = &S[sid * stride];
                    const double *tt = &T[tid * stride];
                    double pre = a[u] + b[sid] + c[tid];
                    for (int r = 1; r <= R; r++) pre += uu[r] * ss[r] * tt[r];
                    double pred = apply_phi(pre, na_mode, min_v, max_v);
                    double err = pred - val;
                    double *sg = &buf_sg[out_n * R];
                    double *tg = &buf_tg[out_n * R];
                    for (int r = 1; r <= R; r++) {
                        u_grad[r] = err * ss[r] * tt[r] + lam * uu[r];
                        sg[r - 1] = err * uu[r] * tt[r] + lam * ss[r];
                        tg[r - 1] = err * uu[r] * ss[r] + lam * tt[r];
                    }
                    double a_grad = err + lam_b * a[u];
                    buf_bg[out_n] = err + lam_b * b[sid];
                    buf_cg[out_n] = err + lam_b * c[tid];
                    buf_j[out_n] = sid;
                    buf_k[out_n] = tid;
                    buf_is_real[out_n] = 1;
                    out_n++;
                    for (int r = 1; r <= R; r++) uu[r] -= eta * u_grad[r];
                    a[u] -= eta * a_grad;
                }

                int sample_num = static_cast<int>(rho * cnt);
                int64_t total_jk = static_cast<int64_t>(max_s) * static_cast<int64_t>(max_t);
                if (sample_num > total_jk - cnt) sample_num = static_cast<int>(total_jk - cnt);
                if (sample_num > 0) {
                    double temp_a = a[u];
                    if (eff_iter > start_hybrid) {
                        for (int r = 1; r <= R; r++) temp_U[r] = uu[r];
                        for (int li = 0; li < local_iters; li++) {
                            for (int idx = 0; idx < cnt; idx++) {
                                int sid = csr_s[st + idx];
                                int tid = csr_t[st + idx];
                                double val = csr_v[st + idx];
                                const double *ss = &S[sid * stride];
                                const double *tt = &T[tid * stride];
                                double pre = temp_a + b[sid] + c[tid];
                                for (int r = 1; r <= R; r++) pre += temp_U[r] * ss[r] * tt[r];
                                double pred = apply_phi(pre, na_mode, min_v, max_v);
                                double err = pred - val;
                                for (int r = 1; r <= R; r++) {
                                    temp_U[r] -= eta * (err * ss[r] * tt[r] + lam * temp_U[r]);
                                }
                                temp_a -= eta * (err + lam_b * temp_a);
                            }
                        }
                    }

                    std::unordered_set<uint64_t> picked;
                    picked.reserve(sample_num * 2 + 8);
                    const auto &ukeys = user_keys[u];
                    int got = 0;
                    while (got < sample_num) {
                        int sid = static_cast<int>(aux_rng() % max_s) + 1;
                        int tid = static_cast<int>(aux_rng() % max_t) + 1;
                        uint64_t key = (static_cast<uint64_t>(sid) << 16) | static_cast<uint64_t>(tid);
                        if (std::binary_search(ukeys.begin(), ukeys.end(), key)) continue;
                        if (!picked.insert(key).second) continue;
                        const double *ss = &S[sid * stride];
                        const double *tt = &T[tid * stride];
                        double val = user_avr[u];
                        if (eff_iter > start_hybrid) {
                            double vpre = temp_a + b[sid] + c[tid];
                            for (int r = 1; r <= R; r++) vpre += temp_U[r] * ss[r] * tt[r];
                            val = apply_phi(vpre, na_mode, min_v, max_v);
                        }
                        double pre = a[u] + b[sid] + c[tid];
                        for (int r = 1; r <= R; r++) pre += uu[r] * ss[r] * tt[r];
                        double pred = apply_phi(pre, na_mode, min_v, max_v);
                        double err = pred - val;
                        double *sg = &buf_sg[out_n * R];
                        double *tg = &buf_tg[out_n * R];
                        for (int r = 1; r <= R; r++) {
                            u_grad[r] = err * ss[r] * tt[r] + lam * uu[r];
                            sg[r - 1] = err * uu[r] * tt[r] + lam * ss[r];
                            tg[r - 1] = err * uu[r] * ss[r] + lam * tt[r];
                        }
                        double a_grad = err + lam_b * a[u];
                        buf_bg[out_n] = err + lam_b * b[sid];
                        buf_cg[out_n] = err + lam_b * c[tid];
                        buf_j[out_n] = sid;
                        buf_k[out_n] = tid;
                        buf_is_real[out_n] = 0;
                        out_n++;
                        for (int r = 1; r <= R; r++) uu[r] -= eta * u_grad[r];
                        a[u] -= eta * a_grad;
                        got++;
                    }
                }

                // Audit 1: Honest-but-curious Gradient-Residual Membership Inference Attack (GR-MIA)
                if (do_mia_this_round && !mia_done[u] && mia_cnt < 1000 && sample_num > 0) {
                    mia_done[u] = 1;
                    std::vector<double> sc_bias(out_n), sc_fac(out_n), z_val(out_n), sc_early(out_n), sc_adapt(out_n);
                    std::vector<int> labels(out_n);
                    for (int m = 0; m < out_n; m++) {
                        int sid = buf_j[m], tid = buf_k[m];
                        double r_b = buf_bg[m] - lam_b * b[sid];
                        sc_bias[m] = std::abs(r_b);
                        double f_sq = 0.0, t_sq = 0.0;
                        const double *sg = &buf_sg[m * R];
                        const double *ss = &S[sid * stride];
                        const double *tt = &T[tid * stride];
                        for (int r = 1; r <= R; r++) {
                            double d = sg[r - 1] - lam * ss[r];
                            f_sq += d * d;
                            t_sq += tt[r] * tt[r];
                        }
                        sc_fac[m] = std::sqrt(f_sq) / (std::sqrt(t_sq) + 1e-12);
                        z_val[m] = b[sid] + c[tid] - r_b;
                        labels[m] = buf_is_real[m];
                    }
                    std::vector<double> z_sorted = z_val;
                    std::sort(z_sorted.begin(), z_sorted.end());
                    double z_med = z_sorted[out_n / 2];
                    for (int m = 0; m < out_n; m++) {
                        sc_early[m] = std::abs(z_val[m] - z_med);
                        sc_adapt[m] = (eff_iter > start_hybrid) ? sc_bias[m] : sc_early[m];
                    }
                    sum_auc_b += compute_roc_auc(sc_bias, labels);
                    sum_prec_b += compute_top_k_precision(sc_bias, labels, cnt);
                    sum_auc_f += compute_roc_auc(sc_fac, labels);
                    sum_prec_f += compute_top_k_precision(sc_fac, labels, cnt);
                    sum_auc_e += compute_roc_auc(sc_early, labels);
                    sum_prec_e += compute_top_k_precision(sc_early, labels, cnt);
                    sum_auc_a += compute_roc_auc(sc_adapt, labels);
                    sum_prec_a += compute_top_k_precision(sc_adapt, labels, cnt);
                    mia_cnt++;
                }

                if (audit_mia && cs_client_idx[u] >= 0 && round <= 20) {
                    int ci = cs_client_idx[u];
                    cs_seen_rounds[ci]++;
                    for (int m = 0; m < out_n; m++) {
                        uint64_t key = (static_cast<uint64_t>(buf_j[m]) << 16) | static_cast<uint64_t>(buf_k[m]);
                        cs_counts[ci][key]++;
                    }
                }

                // Audit 2: DLG weight inversion at round 1 (Section V-E-2 protocol)
                if (audit_dlg && round == 1 && dlg_clients_eval < 500 && cnt >= 3) {
                    std::vector<double> du(R + 1), dx(cnt);
                    double da = initscale * 0.5;
                    for (int r = 1; r <= R; r++) du[r] = initscale * (aux_rng() % 1000) / 1000.0;
                    for (int m = 0; m < cnt; m++) dx[m] = 5.0 * (aux_rng() % 10000) / 10000.0;
                    double eta2 = 0.5, lam2 = 15.0;
                    for (int step = 0; step < 30; step++) {
                        std::vector<double> g_du(R + 1, 0.0);
                        double g_da = 0.0;
                        for (int m = 0; m < cnt; m++) {
                            int sid = buf_j[m], tid = buf_k[m];
                            const double *ss = &S[sid * stride];
                            const double *tt = &T[tid * stride];
                            double pre = da + b[sid] + c[tid];
                            for (int r = 1; r <= R; r++) pre += du[r] * ss[r] * tt[r];
                            double pred = apply_phi(pre, na_mode, min_v, max_v);
                            double err_d = pred - dx[m];
                            double diff_b = (err_d + lam_b * b[sid]) - buf_bg[m];
                            double diff_c = (err_d + lam_b * c[tid]) - buf_cg[m];
                            double g_err = 2.0 * (diff_b + diff_c);
                            const double *sg_obs = &buf_sg[m * R];
                            const double *tg_obs = &buf_tg[m * R];
                            for (int r = 1; r <= R; r++) {
                                double ds_g = (err_d * du[r] * tt[r] + lam * ss[r]) - sg_obs[r - 1];
                                double dt_g = (err_d * du[r] * ss[r] + lam * tt[r]) - tg_obs[r - 1];
                                g_err += 2.0 * (ds_g * du[r] * tt[r] + dt_g * du[r] * ss[r]);
                                g_du[r] += 2.0 * (ds_g * err_d * tt[r] + dt_g * err_d * ss[r]) + g_err * ss[r] * tt[r];
                            }
                            g_da += g_err;
                            double g_x = -g_err + 2.0 * lam2 * (dx[m] - 2.5) * 0.01;
                            dx[m] -= eta2 * std::max(-5.0, std::min(5.0, g_x)) * 0.1;
                        }
                        for (int r = 1; r <= R; r++) du[r] -= 0.01 * (g_du[r] + 2.0 * lam2 * du[r]);
                        da -= 0.01 * (g_da + 2.0 * lam2 * da);
                    }
                    double sq_d = 0.0, ab_d = 0.0;
                    for (int m = 0; m < cnt; m++) {
                        double d = dx[m] - csr_v[st + m];
                        sq_d += d * d;
                        ab_d += std::abs(d);
                    }
                    dlg_rmse += std::sqrt(sq_d / cnt);
                    dlg_mae += ab_d / cnt;
                    dlg_clients_eval++;
                }

                // Byzantine manipulation before server update
                if (is_byz[u]) {
                    if (byz_type == "signflip") {
                        for (int m = 0; m < out_n; m++) {
                            double *sg = &buf_sg[m * R];
                            double *tg = &buf_tg[m * R];
                            for (int r = 0; r < R; r++) {
                                sg[r] *= -byz_scale;
                                tg[r] *= -byz_scale;
                            }
                            buf_bg[m] *= -byz_scale;
                            buf_cg[m] *= -byz_scale;
                        }
                    } else if (byz_type == "gauss") {
                        for (int m = 0; m < out_n; m++) {
                            double *sg = &buf_sg[m * R];
                            double *tg = &buf_tg[m * R];
                            for (int r = 0; r < R; r++) {
                                sg[r] = byz_scale * norm01(aux_rng);
                                tg[r] = byz_scale * norm01(aux_rng);
                            }
                            buf_bg[m] = byz_scale * norm01(aux_rng);
                            buf_cg[m] = byz_scale * norm01(aux_rng);
                        }
                    } else if (byz_type == "targeted") {
                        for (int m = 0; m < out_n; m++) {
                            int sid = buf_j[m];
                            double dir = (sid % 2 == 0) ? 1.0 : -1.0;
                            buf_bg[m] = dir * byz_scale * (max_v - min_v);
                            buf_cg[m] = dir * byz_scale * (max_v - min_v) * 0.5;
                            double *sg = &buf_sg[m * R];
                            for (int r = 0; r < R; r++) sg[r] = dir * byz_scale;
                        }
                    }
                }

                for (int m = 0; m < out_n; m++) {
                    int sid = buf_j[m], tid = buf_k[m];
                    double *ss = &S[sid * stride];
                    double *tt = &T[tid * stride];
                    const double *sg = &buf_sg[m * R];
                    const double *tg = &buf_tg[m * R];
                    for (int r = 1; r <= R; r++) {
                        ss[r] -= eta * sg[r - 1];
                        tt[r] -= eta * tg[r - 1];
                    }
                    b[sid] -= eta * buf_bg[m];
                    c[tid] -= eta * buf_cg[m];
                }
            }
        }

        if (do_mia_this_round && mia_cnt > 0) {
            MiaResult mr;
            mr.round = round;
            mr.auc_bias = sum_auc_b / mia_cnt;
            mr.prec_bias = sum_prec_b / mia_cnt;
            mr.auc_fac = sum_auc_f / mia_cnt;
            mr.prec_fac = sum_prec_f / mia_cnt;
            mr.auc_early = sum_auc_e / mia_cnt;
            mr.prec_early = sum_prec_e / mia_cnt;
            mr.auc_adapt = sum_auc_a / mia_cnt;
            mr.prec_adapt = sum_prec_a / mia_cnt;
            mr.n_clients = mia_cnt;
            mia_results.push_back(mr);
        }

        double v_rmse, v_mae, rms_tri, rms_bi;
        eval_ds(va, v_rmse, v_mae, rms_tri, rms_bi);
        if (exact_java_order && (round <= 5 || round % 20 == 0 || round == rounds)) {
            std::printf("CPP  round=%d RMSE=%.12f MAE=%.12f rms_tri=%.6e rms_bi=%.6f\n",
                        round, v_rmse, v_mae, rms_tri, rms_bi);
        }
        if (v_rmse < best_val_rmse - 1e-6) {
            best_val_rmse = v_rmse;
            best_val_mae = v_mae;
            best_round = round;
            no_improve = 0;
            if (has_te) {
                best_U = U; best_S = S; best_T = T; best_a = a; best_b = b; best_c = c;
            }
        } else {
            no_improve++;
            if (patience > 0 && no_improve >= patience) break;
        }
        if (!std::isfinite(v_rmse) || v_rmse > 1e6) break;
    }

    double f_val_rmse, f_val_mae, rms_tri, rms_bi;
    eval_ds(va, f_val_rmse, f_val_mae, rms_tri, rms_bi);
    double te_rmse = -1.0, te_mae = -1.0;
    if (has_te && !best_U.empty()) {
        U = best_U; S = best_S; T = best_T; a = best_a; b = best_b; c = best_c;
        double dt, db;
        eval_ds(te, te_rmse, te_mae, dt, db);
    }

    double cs_auc = 0.0, cs_prec = 0.0;
    int cs_n = 0;
    if (audit_mia && rho > 0.0) {
        for (size_t ci = 0; ci < cs_clients.size(); ci++) {
            if (cs_seen_rounds[ci] < 3) continue;
            int u = cs_clients[ci];
            const auto &ukeys = user_keys[u];
            std::vector<double> sc;
            std::vector<int> lb;
            sc.reserve(cs_counts[ci].size());
            lb.reserve(cs_counts[ci].size());
            for (const auto &kv : cs_counts[ci]) {
                sc.push_back(static_cast<double>(kv.second));
                lb.push_back(std::binary_search(ukeys.begin(), ukeys.end(), kv.first) ? 1 : 0);
            }
            cs_auc += compute_roc_auc(sc, lb);
            cs_prec += compute_top_k_precision(sc, lb, u_cnt[u]);
            cs_n++;
        }
        if (cs_n > 0) { cs_auc /= cs_n; cs_prec /= cs_n; }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n";
    js << "  \"rank\": " << R << ", \"eta\": " << eta << ", \"lam\": " << lam << ", \"lam_b\": " << lam_b
       << ", \"rho\": " << rho << ", \"na\": " << na_mode << ", \"seed\": " << seed
       << ", \"centralized\": " << centralized << ", \"initscale\": " << initscale << ",\n";
    js << "  \"byz_type\": \"" << byz_type << "\", \"byz_frac\": " << byz_frac << ", \"byz_scale\": " << byz_scale << ",\n";
    js << "  \"best_round\": " << best_round << ", \"best_val_rmse\": " << best_val_rmse << ", \"best_val_mae\": " << best_val_mae << ",\n";
    js << "  \"final_val_rmse\": " << f_val_rmse << ", \"final_val_mae\": " << f_val_mae << ",\n";
    js << "  \"rms_trilinear\": " << std::scientific << rms_tri << ", \"rms_bias\": " << std::fixed << rms_bi << ",\n";
    if (has_te) js << "  \"test_rmse\": " << te_rmse << ", \"test_mae\": " << te_mae << ",\n";
    if (audit_dlg && dlg_clients_eval > 0) {
        js << "  \"dlg_rmse\": " << (dlg_rmse / dlg_clients_eval) << ", \"dlg_mae\": " << (dlg_mae / dlg_clients_eval)
           << ", \"dlg_clients\": " << dlg_clients_eval << ",\n";
    }
    if (audit_mia) {
        js << "  \"cs_mia_auc\": " << cs_auc << ", \"cs_mia_prec\": " << cs_prec << ", \"cs_mia_clients\": " << cs_n << ",\n";
        js << "  \"mia_rounds\": [\n";
        for (size_t i = 0; i < mia_results.size(); i++) {
            const auto &m = mia_results[i];
            js << "    {\"round\": " << m.round
               << ", \"auc_bias\": " << m.auc_bias << ", \"prec_bias\": " << m.prec_bias
               << ", \"auc_fac\": " << m.auc_fac << ", \"prec_fac\": " << m.prec_fac
               << ", \"auc_early\": " << m.auc_early << ", \"prec_early\": " << m.prec_early
               << ", \"auc_adapt\": " << m.auc_adapt << ", \"prec_adapt\": " << m.prec_adapt
               << ", \"n\": " << m.n_clients << "}" << (i + 1 < mia_results.size() ? "," : "") << "\n";
        }
        js << "  ],\n";
    }
    js << "  \"wall_sec\": " << sec << "\n";
    js << "}\n";

    if (!json_out.empty()) {
        std::ofstream out(json_out);
        out << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
