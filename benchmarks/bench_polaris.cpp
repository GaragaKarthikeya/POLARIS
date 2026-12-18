// Run time and memory of POLARIS's decision path in C++ (Section V of the paper).
// Times the per-kernel costs (Thompson sample and scoring of all 405 settings; rank-1 update) and the
// per-decode-step cost (refresh of the two 33x33 posteriors), and the resulting CPU time per token.
//
// build and run (benchmarks/run_timing.sh repeats it 5 times on one pinned core):
//   g++ -O3 -march=native -std=c++17 bench_polaris.cpp -o bench_polaris_native && ./bench_polaris_native

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static constexpr int FC = 17;          // 5 + 3 + 3 + 3 + 3 one-hot knob indicators
static constexpr int MAX_K = 16;       // kernel offset slots
static constexpr int F = FC + MAX_K;   // 33 total features
static constexpr int N_CFG = 405;      // 5 * 3 * 3 * 3 * 3 configs

struct ConfigIdx {
    uint8_t idx[5]; // exact 5 active one-hot indices in [0, 17)
};

static std::array<ConfigIdx, N_CFG> build_configs() {
    std::array<ConfigIdx, N_CFG> out{};
    const int sizes[5] = {5, 3, 3, 3, 3};
    const int offs[5] = {0, 5, 8, 11, 14};
    int c = 0;
    for (int a = 0; a < sizes[0]; ++a)
      for (int b = 0; b < sizes[1]; ++b)
        for (int d = 0; d < sizes[2]; ++d)
          for (int e = 0; e < sizes[3]; ++e)
            for (int g = 0; g < sizes[4]; ++g) {
                out[c].idx[0] = offs[0] + a;
                out[c].idx[1] = offs[1] + b;
                out[c].idx[2] = offs[2] + d;
                out[c].idx[3] = offs[3] + e;
                out[c].idx[4] = offs[4] + g;
                ++c;
            }
    return out;
}

// Cholesky factorization of symmetric positive-definite F x F matrix A = L * L^T
static void cholesky(const double A[F][F], double L[F][F]) {
    for (int i = 0; i < F; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i][j];
            for (int k = 0; k < j; ++k) sum -= L[i][k] * L[j][k];
            if (i == j) L[i][j] = std::sqrt(sum > 1e-15 ? sum : 1e-15);
            else        L[i][j] = sum / L[j][j];
        }
        for (int j = i + 1; j < F; ++j) L[i][j] = 0.0;
    }
}

// Invert SPD matrix A using its Cholesky factor L_A, producing cov = A^{-1},
// posterior mean = cov * b, and posterior sampling Cholesky factor L_cov (cov = L_cov * L_cov^T).
static void refresh_posterior(const double A[F][F], const double b[F],
                              double mean[F], double L_cov[F][F]) {
    double LA[F][F];
    cholesky(A, LA);

    // Solve LA * Y = I (lower triangular inverse)
    double Linv[F][F]{};
    for (int j = 0; j < F; ++j) {
        Linv[j][j] = 1.0 / LA[j][j];
        for (int i = j + 1; i < F; ++i) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s += LA[i][k] * Linv[k][j];
            Linv[i][j] = -s / LA[i][i];
        }
    }

    // cov = Linv^T * Linv
    double cov[F][F];
    for (int i = 0; i < F; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = i; k < F; ++k) s += Linv[k][i] * Linv[k][j];
            cov[i][j] = cov[j][i] = s;
        }
        cov[i][i] += 1e-12;
    }

    // mean = cov * b
    for (int i = 0; i < F; ++i) {
        double s = 0.0;
        for (int j = 0; j < F; ++j) s += cov[i][j] * b[j];
        mean[i] = s;
    }

    // Cholesky of cov for Thompson sampling
    cholesky(cov, L_cov);
}

// Posterior refresh with one Cholesky factorization and no matrix inverse. With A = LA * LA^T:
//   1. mean = A^{-1} b by a forward solve (LA y = b) and a back solve (LA^T mean = y);
//   2. a sample w ~ N(mean, A^{-1}) is mean + dw with LA^T dw = z, z ~ N(0, I),
//      since Cov(LA^{-T} z) = LA^{-T} LA^{-1} = (LA LA^T)^{-1} = A^{-1}.
static void refresh_posterior_chol_only(const double A[F][F], const double b[F],
                                        double LA[F][F], double mean[F]) {
    cholesky(A, LA);
    double y[F];
    for (int i = 0; i < F; ++i) {
        double s = b[i];
        for (int j = 0; j < i; ++j) s -= LA[i][j] * y[j];
        y[i] = s / LA[i][i];
    }
    for (int i = F - 1; i >= 0; --i) {
        double s = y[i];
        for (int j = i + 1; j < F; ++j) s -= LA[j][i] * mean[j];
        mean[i] = s / LA[i][i];
    }
}

struct PolarisState {
    double A[2][F][F];
    double b[2][F];
    double mean[2][F];
    double L_cov[2][F][F];
    double L_A[2][F][F];
    double mu = 5.0;
    double budget = 0.02;
    double ts_scale = 0.3;
    double cap = 0.25;      // settings with posterior-mean slowdown above (1 + cap) * budget are excluded

    void init() {
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < F; ++i) {
                b[m][i] = 0.0;
                for (int j = 0; j < F; ++j) A[m][i][j] = 0.0;
                A[m][i][i] = (i < FC) ? (1.0 / (0.3 * 0.3)) : 1e-4;
            }
            refresh_posterior(A[m], b[m], mean[m], L_cov[m]);
            refresh_posterior_chol_only(A[m], b[m], L_A[m], mean[m]);
        }
    }

    // Sparse rank-1 update: phi has exactly 6 ones (5 knob indices + 1 kernel index)
    void update_kernel(const ConfigIdx& cfg, int kern_idx, double log_lat, double slow) {
        int active[6] = {cfg.idx[0], cfg.idx[1], cfg.idx[2], cfg.idx[3], cfg.idx[4], FC + kern_idx};
        const double inv_var[2] = {1.0 / (0.10 * 0.10), 1.0 / (0.02 * 0.02)};
        const double ys[2] = {log_lat, slow};
        for (int m = 0; m < 2; ++m) {
            const double iv = inv_var[m];
            const double yiv = ys[m] * iv;
            for (int p = 0; p < 6; ++p) {
                int r = active[p];
                b[m][r] += yiv;
                for (int q = 0; q < 6; ++q) A[m][r][active[q]] += iv;
            }
        }
    }

    // Dense rank-1 update (unoptimized reference matching numpy np.outer)
    void update_kernel_dense(const ConfigIdx& cfg, int kern_idx, double log_lat, double slow) {
        double phi[F]{};
        for (int p = 0; p < 5; ++p) phi[cfg.idx[p]] = 1.0;
        phi[FC + kern_idx] = 1.0;
        const double inv_var[2] = {1.0 / (0.10 * 0.10), 1.0 / (0.02 * 0.02)};
        const double ys[2] = {log_lat, slow};
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < F; ++i) {
                b[m][i] += phi[i] * ys[m] * inv_var[m];
                for (int j = 0; j < F; ++j) A[m][i][j] += phi[i] * phi[j] * inv_var[m];
            }
        }
    }

    // Thompson sample + score all 405 candidates:
    // exp(b_k + sum_j w_j) = exp(b_k) * prod_j exp(w_j): exp(b_k) > 0 does not change the argmin,
    // so 17 exp() calls replace 405.
    int choose_kernel(const std::array<ConfigIdx, N_CFG>& cfgs, int kern_idx,
                      std::mt19937_64& rng, std::normal_distribution<double>& norm) {
        double w[2][F];
        for (int m = 0; m < 2; ++m) {
            double z[F];
            for (int i = 0; i < F; ++i) z[i] = norm(rng);
            for (int i = 0; i < F; ++i) {
                double s = 0.0;
                for (int j = 0; j <= i; ++j) s += L_cov[m][i][j] * z[j];
                w[m][i] = mean[m][i] + ts_scale * s;
            }
        }
        double ew[FC];
        for (int i = 0; i < FC; ++i) ew[i] = std::exp(w[0][i]);
        const double bk_sl_off = 1.0 + mu * (w[1][FC + kern_idx] - budget);
        // spike cap on the posterior-mean slowdown; with no setting under it, the lowest sampled slowdown
        const double cap_lim = (1.0 + cap) * budget - mean[1][FC + kern_idx];
        int best_c = -1, low_c = 0;
        double best_cost = 1e300, low_sl = 1e300;
        for (int c = 0; c < N_CFG; ++c) {
            const auto& ci = cfgs[c];
            double sl_sum  = w[1][ci.idx[0]] + w[1][ci.idx[1]] + w[1][ci.idx[2]] + w[1][ci.idx[3]] + w[1][ci.idx[4]];
            if (sl_sum < low_sl) { low_sl = sl_sum; low_c = c; }
            double mean_sl = mean[1][ci.idx[0]] + mean[1][ci.idx[1]] + mean[1][ci.idx[2]] + mean[1][ci.idx[3]] + mean[1][ci.idx[4]];
            if (mean_sl > cap_lim) continue;
            double lat_rel = ew[ci.idx[0]] * ew[ci.idx[1]] * ew[ci.idx[2]] * ew[ci.idx[3]] * ew[ci.idx[4]];
            double cost = lat_rel * (bk_sl_off + mu * sl_sum);
            if (cost < best_cost) { best_cost = cost; best_c = c; }
        }
        return best_c >= 0 ? best_c : low_c;
    }

    // Samples only the 17 knob weights and the active kernel offset (18 rows of L_cov instead of 33).
    int choose_kernel_fast(const std::array<ConfigIdx, N_CFG>& cfgs, int kern_idx,
                           std::mt19937_64& rng, std::normal_distribution<double>& norm) {
        double w0[FC], w1[FC], w1_k;
        // z is needed only up to FC + kern_idx
        const int krow = FC + kern_idx;
        double z[F];
        // latency model: indices 0..FC-1 only (the kernel offset does not change the argmin)
        for (int i = 0; i < FC; ++i) z[i] = norm(rng);
        double ew[FC];
        for (int i = 0; i < FC; ++i) {
            double s = 0.0;
            for (int j = 0; j <= i; ++j) s += L_cov[0][i][j] * z[j];
            ew[i] = std::exp(mean[0][i] + ts_scale * s);
        }
        // Model 1 (slowdown): need 0..FC-1 and row krow
        for (int i = 0; i <= krow; ++i) z[i] = norm(rng);
        for (int i = 0; i < FC; ++i) {
            double s = 0.0;
            for (int j = 0; j <= i; ++j) s += L_cov[1][i][j] * z[j];
            w1[i] = mean[1][i] + ts_scale * s;
        }
        {
            double s = 0.0;
            for (int j = 0; j <= krow; ++j) s += L_cov[1][krow][j] * z[j];
            w1_k = mean[1][krow] + ts_scale * s;
        }
        const double bk_sl_off = 1.0 + mu * (w1_k - budget);
        // spike cap on the posterior-mean slowdown; with no setting under it, the lowest sampled slowdown
        const double cap_lim = (1.0 + cap) * budget - mean[1][krow];
        int best_c = -1, low_c = 0;
        double best_cost = 1e300, low_sl = 1e300;
        for (int c = 0; c < N_CFG; ++c) {
            const auto& ci = cfgs[c];
            double sl_sum  = w1[ci.idx[0]] + w1[ci.idx[1]] + w1[ci.idx[2]] + w1[ci.idx[3]] + w1[ci.idx[4]];
            if (sl_sum < low_sl) { low_sl = sl_sum; low_c = c; }
            double mean_sl = mean[1][ci.idx[0]] + mean[1][ci.idx[1]] + mean[1][ci.idx[2]] + mean[1][ci.idx[3]] + mean[1][ci.idx[4]];
            if (mean_sl > cap_lim) continue;
            double lat_rel = ew[ci.idx[0]] * ew[ci.idx[1]] * ew[ci.idx[2]] * ew[ci.idx[3]] * ew[ci.idx[4]];
            double cost = lat_rel * (bk_sl_off + mu * sl_sum);
            if (cost < best_cost) { best_cost = cost; best_c = c; }
        }
        return best_c >= 0 ? best_c : low_c;
    }

    // Choice from the LA^T dw = z back solve (no matrix inverse).
    int choose_kernel_chol_solve(const std::array<ConfigIdx, N_CFG>& cfgs, int kern_idx,
                                 std::mt19937_64& rng, std::normal_distribution<double>& norm) {
        double w[2][F];
        for (int m = 0; m < 2; ++m) {
            double z[F], dw[F];
            for (int i = 0; i < F; ++i) z[i] = norm(rng);
            for (int i = F - 1; i >= 0; --i) {
                double s = z[i];
                for (int j = i + 1; j < F; ++j) s -= L_A[m][j][i] * dw[j];
                dw[i] = s / L_A[m][i][i];
                w[m][i] = mean[m][i] + ts_scale * dw[i];
            }
        }
        double ew[FC];
        for (int i = 0; i < FC; ++i) ew[i] = std::exp(w[0][i]);
        const double bk_sl_off = 1.0 + mu * (w[1][FC + kern_idx] - budget);
        // spike cap on the posterior-mean slowdown; with no setting under it, the lowest sampled slowdown
        const double cap_lim = (1.0 + cap) * budget - mean[1][FC + kern_idx];
        int best_c = -1, low_c = 0;
        double best_cost = 1e300, low_sl = 1e300;
        for (int c = 0; c < N_CFG; ++c) {
            const auto& ci = cfgs[c];
            double sl_sum  = w[1][ci.idx[0]] + w[1][ci.idx[1]] + w[1][ci.idx[2]] + w[1][ci.idx[3]] + w[1][ci.idx[4]];
            if (sl_sum < low_sl) { low_sl = sl_sum; low_c = c; }
            double mean_sl = mean[1][ci.idx[0]] + mean[1][ci.idx[1]] + mean[1][ci.idx[2]] + mean[1][ci.idx[3]] + mean[1][ci.idx[4]];
            if (mean_sl > cap_lim) continue;
            double lat_rel = ew[ci.idx[0]] * ew[ci.idx[1]] * ew[ci.idx[2]] * ew[ci.idx[3]] * ew[ci.idx[4]];
            double cost = lat_rel * (bk_sl_off + mu * sl_sum);
            if (cost < best_cost) { best_cost = cost; best_c = c; }
        }
        return best_c >= 0 ? best_c : low_c;
    }

    void end_decode() {
        for (int m = 0; m < 2; ++m) refresh_posterior(A[m], b[m], mean[m], L_cov[m]);
    }

    void end_decode_fast() {
        for (int m = 0; m < 2; ++m) refresh_posterior_chol_only(A[m], b[m], L_A[m], mean[m]);
    }
};

static double pct(std::vector<double>& v, double p) {
    std::sort(v.begin(), v.end());
    size_t idx = std::min(v.size() - 1, (size_t)(p * v.size()));
    return v[idx];
}

int main() {
    auto cfgs = build_configs();
    PolarisState st;
    st.init();
    std::mt19937_64 rng(42);
    std::normal_distribution<double> norm(0.0, 1.0);

    // Warm up with realistic data
    for (int i = 0; i < 60; ++i) {
        int c = i % N_CFG;
        st.update_kernel(cfgs[c], i % 6, -3.0 + 0.01 * (i % 7), 0.018);
    }
    st.end_decode();

    const int N_TRIALS = 5000;
    std::vector<double> t_choose(N_TRIALS), t_choose_fast(N_TRIALS), t_choose_chol(N_TRIALS),
                        t_upd_sp(N_TRIALS), t_upd_dn(N_TRIALS), t_refresh(N_TRIALS), t_refresh_fast(N_TRIALS);
    volatile int sink = 0;

    for (int i = 0; i < N_TRIALS; ++i) {
        int k = i % 6;
        auto t0 = std::chrono::steady_clock::now();
        int c = st.choose_kernel(cfgs, k, rng, norm);
        auto t1 = std::chrono::steady_clock::now();
        int cf = st.choose_kernel_fast(cfgs, k, rng, norm);
        auto t1b = std::chrono::steady_clock::now();
        int cc = st.choose_kernel_chol_solve(cfgs, k, rng, norm);
        auto t1c = std::chrono::steady_clock::now();
        st.update_kernel(cfgs[c], k, -3.1, 0.019);
        auto t2 = std::chrono::steady_clock::now();
        st.update_kernel_dense(cfgs[c], k, -3.1, 0.019);
        auto t3 = std::chrono::steady_clock::now();
        sink += c + cf + cc;
        t_choose[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        t_choose_fast[i] = std::chrono::duration<double, std::micro>(t1b - t1).count();
        t_choose_chol[i] = std::chrono::duration<double, std::micro>(t1c - t1b).count();
        t_upd_sp[i] = std::chrono::duration<double, std::micro>(t2 - t1c).count();
        t_upd_dn[i] = std::chrono::duration<double, std::micro>(t3 - t2).count();
    }

    for (int i = 0; i < N_TRIALS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        st.end_decode();
        auto t1 = std::chrono::steady_clock::now();
        st.end_decode_fast();
        auto t2 = std::chrono::steady_clock::now();
        t_refresh[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        t_refresh_fast[i] = std::chrono::duration<double, std::micro>(t2 - t1).count();
    }

    const size_t persist_bytes = sizeof(st.A) + sizeof(st.b);
    const size_t total_bytes = sizeof(st.A) + sizeof(st.b) + sizeof(st.mean) + sizeof(st.L_A);

    double med_choose   = pct(t_choose, 0.50),       p99_choose   = pct(t_choose, 0.99);
    double med_cfast    = pct(t_choose_fast, 0.50),  p99_cfast    = pct(t_choose_fast, 0.99);
    double med_cchol    = pct(t_choose_chol, 0.50),  p99_cchol    = pct(t_choose_chol, 0.99);
    double med_upd_sp   = pct(t_upd_sp, 0.50),       p99_upd_sp   = pct(t_upd_sp, 0.99);
    double med_upd_dn   = pct(t_upd_dn, 0.50),       p99_upd_dn   = pct(t_upd_dn, 0.99);
    double med_refresh  = pct(t_refresh, 0.50),      p99_refresh  = pct(t_refresh, 0.99);
    double med_ref_fast = pct(t_refresh_fast, 0.50), p99_ref_fast = pct(t_refresh_fast, 0.99);

    printf("POLARIS C++ Microbenchmark (F=%d, N_CFG=%d, trials=%d, sink=%d)\n", F, N_CFG, N_TRIALS, (int)sink);
    printf("  Persistent state (A[2] + b[2])      : %zu bytes (%.2f KB)\n", persist_bytes, persist_bytes / 1024.0);
    printf("  Working state (+ mean + L_A)        : %zu bytes (%.2f KB)\n", total_bytes, total_bytes / 1024.0);
    printf("  choose_kernel (17-exp, L_cov full)  : median = %.3f us, p99 = %.3f us\n", med_choose, p99_choose);
    printf("  choose_kernel_fast (17-exp, 18 rows): median = %.3f us, p99 = %.3f us\n", med_cfast, p99_cfast);
    printf("  choose_kernel_chol (LA^T solve)     : median = %.3f us, p99 = %.3f us\n", med_cchol, p99_cchol);
    printf("  update_kernel (sparse 6-nnz)        : median = %.3f us, p99 = %.3f us\n", med_upd_sp, p99_upd_sp);
    printf("  update_kernel (dense 33x33)         : median = %.3f us, p99 = %.3f us\n", med_upd_dn, p99_upd_dn);
    printf("  end_decode (inv + 2nd chol)         : median = %.3f us, p99 = %.3f us\n", med_refresh, p99_refresh);
    printf("  end_decode_fast (chol-only)         : median = %.3f us, p99 = %.3f us\n", med_ref_fast, p99_ref_fast);

    // Valid pairings only: choose_kernel_fast reads L_cov, which only end_decode() (inverse + 2nd Cholesky) refreshes;
    // end_decode_fast() refreshes L_A, which only choose_kernel_chol_solve() reads.
    //   per-type   : one decision per kernel TYPE per token (U decisions, reused across all layers) -- what the
    //                replay experiments in the paper do (replay.py / learner_comparison.py choose once per kernel type per step)
    //   per-launch : a fresh decision before every one of the K kernel launches of a token
    struct ModelRef { const char* name; int kernels; int unique_k; double lat_ms; };
    ModelRef mrefs[3] = {{"BLOOM-1B1", 81, 6, 5.4}, {"Qwen2-0.5B", 121, 6, 3.6}, {"DeepSeek-1.5B", 140, 5, 9.3}};
    struct Pair { const char* name; double choose, refresh; };
    Pair pairs[2] = {{"chol-solve choose + chol-only refresh", med_cchol, med_ref_fast},
                     {"L_cov choose (fast) + inverse refresh", med_cfast, med_refresh}};
    for (auto& p : pairs) {
        printf("\nFull-token CPU time [%s] (choose %.2f us, refresh %.2f us, sparse update %.3f us):\n",
               p.name, p.choose, p.refresh, med_upd_sp);
        for (auto& mr : mrefs) {
            double tot_type  = mr.unique_k * p.choose + mr.kernels * med_upd_sp + p.refresh;
            double tot_every = mr.kernels * (p.choose + med_upd_sp) + p.refresh;
            printf("  %-14s (K=%3d launches, U=%d types, ~%.1f ms/tok): per-type = %6.1f us (%.2f%% CPU) | per-launch = %6.1f us (%.2f%% CPU)\n",
                   mr.name, mr.kernels, mr.unique_k, mr.lat_ms,
                   tot_type, 100.0 * (tot_type / 1000.0) / mr.lat_ms,
                   tot_every, 100.0 * (tot_every / 1000.0) / mr.lat_ms);
        }
    }
    return 0;
}
