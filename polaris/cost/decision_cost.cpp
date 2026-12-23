// Time and memory that POLARIS needs per token next to one, two and three applications (Sec. III, Implementation cost).
// Same model as polaris/agents.py, with a sample drawn from the Cholesky factor of the precision matrix, so that no matrix has to
// be inverted.
//
//   g++ -O3 -std=c++17 -o decision_cost decision_cost.cpp && taskset -c 3 ./decision_cost
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

constexpr int WEIGHTS = 17, DIM = 33, SETTINGS = 405;       // one weight per parameter value, room for 16 kernel types
static uint8_t features[SETTINGS][5];                       // the five weights of every setting

struct Model {
  double A[DIM][DIM], b[DIM], mean[DIM], L[DIM][DIM];

  void refresh() {                                          // Cholesky factor of the precision matrix, and posterior mean
    for (int i = 0; i < DIM; ++i) {
      for (int j = 0; j <= i; ++j) {
        double s = A[i][j];
        for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
        L[i][j] = i == j ? std::sqrt(s > 1e-15 ? s : 1e-15) : s / L[j][j];
      }
      for (int j = i + 1; j < DIM; ++j) L[i][j] = 0;
    }
    double y[DIM];
    for (int i = 0; i < DIM; ++i) {
      double s = b[i];
      for (int j = 0; j < i; ++j) s -= L[i][j] * y[j];
      y[i] = s / L[i][i];
    }
    for (int i = DIM - 1; i >= 0; --i) {
      double s = y[i];
      for (int j = i + 1; j < DIM; ++j) s -= L[j][i] * mean[j];
      mean[i] = s / L[i][i];
    }
  }
};

template <int APPS>
struct Agent {
  Model models[APPS + 1];                                   // log latency, then the slowdown of every application
  double mu[APPS], budget[APPS];

  void init() {
    for (auto& m : models) {
      for (int i = 0; i < DIM; ++i) {
        m.b[i] = 0;
        for (int j = 0; j < DIM; ++j) m.A[i][j] = 0;
        m.A[i][i] = i < WEIGHTS ? 1 / .09 : 1e-4;
      }
      m.refresh();
    }
    for (int i = 0; i < APPS; ++i) mu[i] = 5, budget[i] = .02;
  }

  void update(int setting, int kernel, double log_latency, const double* slowdowns) {
    int active[6];
    for (int t = 0; t < 5; ++t) active[t] = features[setting][t];
    active[5] = WEIGHTS + kernel;
    for (int m = 0; m <= APPS; ++m) {
      const double precision = m ? 2500. : 100., y = (m ? slowdowns[m - 1] : log_latency) * precision;
      for (int i : active) {
        models[m].b[i] += y;
        for (int j : active) models[m].A[i][j] += precision;
      }
    }
  }

  int choose(int kernel, std::mt19937_64& rng, std::normal_distribution<double>& normal) {
    double sample[APPS + 1][DIM];
    for (int m = 0; m <= APPS; ++m) {
      double z[DIM], d[DIM];
      for (double& x : z) x = normal(rng);
      for (int i = DIM - 1; i >= 0; --i) {
        double s = z[i];
        for (int j = i + 1; j < DIM; ++j) s -= models[m].L[j][i] * d[j];
        d[i] = s / models[m].L[i][i];
        sample[m][i] = models[m].mean[i] + .3 * d[i];
      }
    }
    double factor[WEIGHTS];                                 // the latency of a setting is a product of five factors
    for (int i = 0; i < WEIGHTS; ++i) factor[i] = std::exp(sample[0][i]);
    int best = -1, gentlest = 0;
    double best_cost = 1e300, lowest = 1e300;
    for (int s = 0; s < SETTINGS; ++s) {
      const uint8_t* x = features[s];
      double penalty = 1, worst = -1e300;
      bool allowed = true;
      for (int m = 1; m <= APPS; ++m) {
        double drawn = sample[m][WEIGHTS + kernel], expected = models[m].mean[WEIGHTS + kernel];
        for (int t = 0; t < 5; ++t) drawn += sample[m][x[t]], expected += models[m].mean[x[t]];
        penalty += mu[m - 1] * (drawn - budget[m - 1]);
        worst = std::max(worst, drawn / budget[m - 1]);
        allowed &= expected <= 2 * budget[m - 1];
      }
      if (worst < lowest) lowest = worst, gentlest = s;
      if (!allowed) continue;
      const double cost = factor[x[0]] * factor[x[1]] * factor[x[2]] * factor[x[3]] * factor[x[4]] * penalty;
      if (cost < best_cost) best_cost = cost, best = s;
    }
    return best >= 0 ? best : gentlest;
  }

  void end_step() {
    for (auto& m : models) m.refresh();
  }
};

using Clock = std::chrono::steady_clock;

static double microseconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <int APPS>
void measure() {
  static Agent<APPS> agent;
  agent.init();
  std::mt19937_64 rng(42);
  std::normal_distribution<double> normal(0, 1);
  double slowdowns[APPS];
  for (double& s : slowdowns) s = .018;
  for (int i = 0; i < 60; ++i) agent.update(i % SETTINGS, i % 6, -3 + .01 * (i % 7), slowdowns);
  agent.end_step();
  const int N = 5000;
  std::vector<double> choose(N), update(N), refresh(N);
  volatile int sink = 0;
  for (int i = 0; i < N; ++i) {
    const auto t0 = Clock::now();
    const int setting = agent.choose(i % 6, rng, normal);
    const auto t1 = Clock::now();
    agent.update(setting, i % 6, -3.1, slowdowns);
    const auto t2 = Clock::now();
    sink = sink + setting;
    choose[i] = microseconds(t0, t1);
    update[i] = microseconds(t1, t2);
  }
  for (int i = 0; i < N; ++i) {
    const auto t0 = Clock::now();
    agent.end_step();
    refresh[i] = microseconds(t0, Clock::now());
  }
  const double c = median(choose), u = median(update), r = median(refresh);
  // Per token: one choice per kernel type, one update per launch, one refresh
  printf("%d application(s): choice %.2f us, update %.3f us, refresh %.2f us; per token BLOOM %.1f us (6 kernel types, 81 launches), "
         "Qwen2 %.1f us (6, 121), DeepSeek %.1f us (5, 140); saved model %.1f KB\n",
         APPS, c, u, r, 6 * c + 81 * u + r, 6 * c + 121 * u + r, 5 * c + 140 * u + r, (APPS + 1) * (sizeof(double) * DIM * (DIM + 1)) / 1024.);
}

int main() {
  const int first[5] = {0, 5, 8, 11, 14}, levels[5] = {5, 3, 3, 3, 3};
  int s = 0;
  for (int a = 0; a < levels[0]; ++a)
    for (int b = 0; b < levels[1]; ++b)
      for (int c = 0; c < levels[2]; ++c)
        for (int d = 0; d < levels[3]; ++d)
          for (int e = 0; e < levels[4]; ++e, ++s) {
            const int value[5] = {a, b, c, d, e};
            for (int t = 0; t < 5; ++t) features[s][t] = first[t] + value[t];
          }
  measure<1>();
  measure<2>();
  measure<3>();
}
