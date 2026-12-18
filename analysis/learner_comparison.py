"""Learner comparison and ablations: Table II of the paper (all rows in the response to reviewers).

Replays the sweep (data/sweep.json; 3 LLMs x 12 CPU applications) with every learner under the same 2% budget,
10 seeds x 200 decode steps unless a row says otherwise, and reports throughput relative to the Per-App Oracle
at step 2, over the first 10 steps and over the last 20 steps, mean CPU slowdown, and the number of pairs above
budget + 0.1 pp.
  Oracles   COSM-Default, Static-Shared, Per-App Oracle, Per-Kernel Oracle (exact, decode-level budget)
  POLARIS   One-Hot (as in the paper), Ordinal-Prior (rho = 0.5, 0.7), App-Only (one setting per decode step),
            constrained Thompson sampling, epsilon-greedy exploration on POLARIS's models
  Numeric   linear (5 log-scaled knob coordinates) and quadratic (10) features, plus per-kernel offsets
  GP-BO     exact GP with an RBF kernel (60 steps, O(N^3)); a GP over the 360 most recent observations (200 steps)
  RL        linear SARSA on POLARIS's 33 features and tabular Q-learning, each at gamma = 0.5 and 0
  Rewards   fixed Lagrange multiplier (mu = 5, 20, 100); fixed-interval reward with 80% noise (Fig. 1(b))
  Sensing   relative (10%, 20%) and absolute (0.2, 0.5 pp) error, and +/-0.2 pp bias, on the measured slowdown

usage: python3 analysis/learner_comparison.py                (writes data/learner_comparison.json)
       LEARNERS_ONLY='POLARIS (One-Hot)|...' python3 analysis/learner_comparison.py   (rerun only these rows)
"""
import json, math, os, random, statistics as st, sys, time
import multiprocessing as mp
import numpy as np
from scipy.linalg import solve_triangular

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'polaris'))
from polaris_agent import Agent, CONFIGS, IDX, LV, MAX_KERNELS, split_ctx
from sweepdata import Sweep, eff_budget, pick_single
from workloads import MODEL_NAMES, NAMES, WORKLOADS, COSM_DEFAULT

DATA_PATH = os.path.join(HERE, '..', 'data', 'sweep.json')
OUT_PATH = os.environ.get('LEARNERS_OUT') or os.path.join(HERE, '..', 'data', 'learner_comparison.json')

# ---------------------------------------------------------------------------
# Numeric feature coordinates for the 5 knobs (normalized to [-1, 1])
# ---------------------------------------------------------------------------
# n_PTL (16..256), pred_th (8..32), io_int (240..960) are geometric (powers of 2);
# bus_th (2,6,12) and idle_th (0,50,150) are near-linear / non-zero-start.
def _norm_level_coords(log_scale=True):
    coords = []
    for j, vals in enumerate(LV):
        arr = np.array(vals, dtype=float)
        if log_scale and j in (0, 1, 3):
            arr = np.log2(arr)
        lo, hi = arr.min(), arr.max()
        coords.append(2.0 * (arr - lo) / (hi - lo) - 1.0)
    return coords

COORDS_LOG = _norm_level_coords(log_scale=True)
COORDS_RAW = _norm_level_coords(log_scale=False)

def _cfg_indices(c):
    return [LV[j].index(int(x)) for j, x in enumerate(c.split(':'))]

CFG_IDX_MAT = np.array([_cfg_indices(c) for c in CONFIGS])  # 405 x 5

def build_numeric_X(degree=1, log_scale=True):
    C = COORDS_LOG if log_scale else COORDS_RAW
    cols = []
    for j in range(5):
        v = np.array([C[j][idx] for idx in CFG_IDX_MAT[:, j]])
        cols.append(v)
        if degree >= 2:
            cols.append(v ** 2)
    return np.column_stack(cols)  # 405 x (5*degree)

X_NUM_LIN = build_numeric_X(degree=1, log_scale=True)   # 405 x 5
X_NUM_QUAD = build_numeric_X(degree=2, log_scale=True)  # 405 x 10
X_ONEHOT = np.array([
    [1.0 if CFG_IDX_MAT[i, j] == k else 0.0 for j in range(5) for k in range(len(LV[j]))]
    for i in range(len(CONFIGS))
])  # 405 x 17

# ---------------------------------------------------------------------------
# Exact Per-Kernel Oracle (decode-level budget via exact Pareto frontier DP)
# ---------------------------------------------------------------------------
def compute_per_kernel_oracle(D_app, kernels, W, budget_pct):
    """Per-Kernel Oracle: the per-kernel setting assignment with the highest decode throughput whose decode-level
    slowdown is within budget_pct (or the lowest reachable slowdown if the budget cannot be met). Exact: 2D Pareto
    pruning and frontier convolution over the kernels.
    Constraint: 1 - sum(w*cl)/sum(w*l) <= b  <=>  sum(w*((1-b)*l - cl)) <= 0; minimize sum(w*l)."""
    per_k = []
    min_slow_num = 0.0
    min_slow_den = 0.0
    for k in kernels:
        pts = []
        for c, rots in D_app.items():
            l = W[k] * float(np.mean([rots[r]['L'][k][0] for r in rots]))
            cl = W[k] * float(np.mean([rots[r]['L'][k][1] for r in rots]))
            pts.append((l, cl, c))
        per_k.append(pts)
        # lowest-slowdown setting of this kernel
        best_s = min(pts, key=lambda p: 1.0 - p[1] / p[0])
        min_slow_num += best_s[0] - best_s[1]
        min_slow_den += best_s[0]

    # exact feasibility check for a given budget
    def solve_for_b(b):
        # point = (cost l, excess (1 - b)*l - cl); p1 dominates p2 if p1.l <= p2.l and p1.ex <= p2.ex
        def prune(items):
            items.sort(key=lambda x: (x[0], x[1]))
            out = []
            best_ex = float('inf')
            for l, ex, cfg in items:
                if ex < best_ex - 1e-15:
                    out.append((l, ex, cfg))
                    best_ex = ex
            return out

        frontier = [(0.0, 0.0, ())]
        for pts in per_k:
            k_front = prune([(l, (1.0 - b) * l - cl, c) for (l, cl, c) in pts])
            nxt = []
            for l0, ex0, cfgs0 in frontier:
                for l1, ex1, c1 in k_front:
                    nxt.append((l0 + l1, ex0 + ex1, cfgs0 + (c1,)))
            frontier = prune(nxt)   # exact Pareto frontier
        feas = [p for p in frontier if p[1] <= 1e-12]
        if not feas:
            # infeasible: the point closest to the budget
            best = min(frontier, key=lambda p: p[1])
            return None, best
        best = min(feas, key=lambda p: p[0])
        return best, best

    b = budget_pct / 100.0
    ans, closest = solve_for_b(b)
    if ans is None:
        # budget unreachable: binary search for the lowest reachable decode slowdown
        lo, hi = b, 0.15
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            a_mid, _ = solve_for_b(mid)
            if a_mid is not None:
                hi = mid
                ans = a_mid
            else:
                lo = mid
        b = hi
    best_cfgs = dict(zip(kernels, ans[2]))
    lat = sum(W[k] * float(np.mean([D_app[best_cfgs[k]][r]['L'][k][0] for r in D_app[best_cfgs[k]]])) for k in kernels)
    cl = sum(W[k] * float(np.mean([D_app[best_cfgs[k]][r]['L'][k][1] for r in D_app[best_cfgs[k]]])) for k in kernels)
    return 1000.0 / lat, 100.0 * (1.0 - cl / lat), best_cfgs

# ---------------------------------------------------------------------------
# Bayesian learners: POLARIS and its variants
# ---------------------------------------------------------------------------
class FlexibleBayesBandit:
    """POLARIS's Bayesian linear learner with interchangeable features and prior: onehot (diagonal prior, as in
    POLARIS), ordinal (AR(1) correlated prior), numeric_lin, numeric_quad; fixed_mu fixes the Lagrange
    multiplier; app_only uses one setting for all kernels of a decode step."""
    def __init__(self, kind='onehot', budget=0.02, seed=1, rho=0.6, mu0=5.0, eta=1.0,
                 fixed_mu=None, ts_scale=0.3, prior_sd=0.3, lat_noise=0.10, slow_noise=0.02,
                 app_only=False, constraint='lagrange', explore='ts', eps=0.08, cap=0.25):
        self.kind = kind
        self.explore = explore      # 'ts' = Thompson sampling; 'eps' = eps-greedy on the posterior mean (control)
        self.eps = eps
        self.budget = budget
        self.mu0 = mu0 if fixed_mu is None else fixed_mu
        self.eta = 0.0 if fixed_mu is not None else eta
        self.ts_scale = ts_scale
        self.prior_sd = prior_sd
        self.lat_noise = lat_noise
        self.slow_noise = slow_noise
        self.app_only = app_only
        self.constraint = constraint
        self.cap = cap              # Lagrangian: settings with posterior-mean slowdown above (1+cap)*b are excluded
        self.np_rng = np.random.default_rng(seed)

        if kind in ('onehot', 'ordinal'):
            self.X = X_ONEHOT
        elif kind == 'numeric_lin':
            self.X = X_NUM_LIN
        elif kind == 'numeric_quad':
            self.X = X_NUM_QUAD
        else:
            raise ValueError(kind)

        self.Fc = self.X.shape[1]
        self.F = self.Fc + MAX_KERNELS

        # Build prior precision matrix A0 (F x F)
        if kind == 'ordinal':
            # block-diagonal prior: AR(1) correlation rho between adjacent levels of each knob
            Sigma0 = np.zeros((self.F, self.F))
            off = 0
            for j, vals in enumerate(LV):
                m = len(vals)
                for u in range(m):
                    for v in range(m):
                        Sigma0[off + u, off + v] = (prior_sd ** 2) * (rho ** abs(u - v))
                off += m
            for k in range(self.Fc, self.F):
                Sigma0[k, k] = 1e4  # flat prior on kernel offsets (precision 1e-4)
            self.A0 = np.linalg.inv(Sigma0)
            self.A0 = 0.5 * (self.A0 + self.A0.T)
        else:
            prior = np.full(self.F, 1.0 / prior_sd ** 2)
            prior[self.Fc:] = 1e-4
            self.A0 = np.diag(prior)

        self.apps = {}

    def _model(self, app):
        if app not in self.apps:
            self.apps[app] = dict(
                A=[self.A0.copy(), self.A0.copy()],
                b=[np.zeros(self.F), np.zeros(self.F)],
                kern={}, mu=self.mu0, margin=0.0, dec=[0.0, 0.0], cache=None,
                step_cfg=None,
            )
        return self.apps[app]

    def _kidx(self, m, kernel):
        if kernel not in m['kern']:
            m['kern'][kernel] = len(m['kern'])
        return m['kern'][kernel]

    def _posterior(self, m):
        if m['cache'] is None:
            out = []
            for k in range(2):
                cov = np.linalg.inv(m['A'][k])
                cov = 0.5 * (cov + cov.T)
                L = np.linalg.cholesky(cov + 1e-12 * np.eye(self.F))
                out.append((cov @ m['b'][k], L))
            m['cache'] = out
        return m['cache']

    def choose(self, ctx):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        if self.app_only and m['step_cfg'] is not None:
            return m['step_cfg']
        k = self._kidx(m, kernel)
        post = self._posterior(m)
        if self.explore == 'eps':
            if self.np_rng.random() < self.eps:
                cfg = CONFIGS[int(self.np_rng.integers(len(CONFIGS)))]
                if self.app_only:
                    m['step_cfg'] = cfg
                return cfg
            ws = [mean for mean, _ in post]
        else:
            ws = [mean + self.ts_scale * (L @ self.np_rng.standard_normal(self.F)) for mean, L in post]
        lat = np.exp(self.X @ ws[0][:self.Fc] + ws[0][self.Fc + k])
        slow = self.X @ ws[1][:self.Fc] + ws[1][self.Fc + k]
        if self.constraint == 'ctsm_mean':
            slow_mean = self.X @ post[1][0][:self.Fc] + post[1][0][self.Fc + k]
            ok = slow_mean <= self.budget - m['margin']
            idx = int(np.argmin(np.where(ok, lat, np.inf))) if ok.any() else int(np.argmin(slow_mean))
        else:
            cost = lat * (1.0 + m['mu'] * (slow - self.budget))
            if self.cap > 0:
                slow_mean = self.X @ post[1][0][:self.Fc] + post[1][0][self.Fc + k]
                ok = slow_mean <= (1.0 + self.cap) * self.budget
                idx = int(np.argmin(np.where(ok, cost, np.inf))) if ok.any() else int(np.argmin(slow))
            else:
                idx = int(np.argmin(cost))
        cfg = CONFIGS[idx]
        if self.app_only:
            m['step_cfg'] = cfg
        return cfg

    def update(self, ctx, cfg, lat, cpu_lat, weight, slow_override=None):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        slow = slow_override if slow_override is not None else (1.0 - cpu_lat / lat)
        phi = np.zeros(self.F)
        phi[:self.Fc] = self.X[IDX[cfg]]
        phi[self.Fc + self._kidx(m, kernel)] = 1.0
        for j, (y, sd) in enumerate(((math.log(max(lat, 1e-9)), self.lat_noise), (slow, self.slow_noise))):
            m['A'][j] += np.outer(phi, phi) / (sd ** 2)
            m['b'][j] += phi * y / (sd ** 2)
        m['dec'][0] += weight * lat
        # with an injected slowdown error, cpu_lat is made consistent with the erroneous slowdown
        eff_cl = lat * (1.0 - slow)
        m['dec'][1] += weight * eff_cl

    def end_decode(self):
        for m in self.apps.values():
            m['cache'] = None
            m['step_cfg'] = None
            if m['dec'][0] > 0:
                slow = 1.0 - m['dec'][1] / m['dec'][0]
                m['mu'] = min(100.0, max(0.0, m['mu'] + self.eta * (slow - self.budget) / self.budget))
                m['margin'] = min(self.budget, max(-0.5 * self.budget, m['margin'] + 0.25 * (slow - self.budget)))
            m['dec'] = [0.0, 0.0]


class ExactGPBOAgent:
    """Exact Gaussian-process Bayesian optimization (RBF kernel over the 5 normalized knob coordinates
    + independent kernel indicator) with Thompson / LCB selection and dual ascent.
    Records the wall-clock solve time per decode step (O(N^3) in the number of observations N)."""
    def __init__(self, budget=0.02, seed=1, ls=1.2, lat_noise=0.10, slow_noise=0.02,
                 mu0=5.0, eta=1.0, beta=0.6, max_n=None):
        self.budget = budget
        self.ls = ls
        self.lat_noise = lat_noise
        self.slow_noise = slow_noise
        self.mu0 = mu0
        self.eta = eta
        self.beta = beta
        self.max_n = max_n
        self.np_rng = np.random.default_rng(seed)
        # Precompute 405x405 RBF kernel matrix over the 5 normalized numeric knobs
        diffs = X_NUM_LIN[:, None, :] - X_NUM_LIN[None, :, :]
        sq = np.sum(diffs ** 2, axis=-1)
        self.K_cfg = (0.3 ** 2) * np.exp(-0.5 * sq / (ls ** 2))  # 405 x 405
        self.apps = {}
        self.step_times_ms = []

    def _model(self, app):
        if app not in self.apps:
            self.apps[app] = dict(obs_c=[], obs_k=[], y_lat=[], y_slow=[],
                                  kern={}, mu=self.mu0, dec=[0.0, 0.0], cache=None)
        return self.apps[app]

    def _kidx(self, m, kernel):
        if kernel not in m['kern']:
            m['kern'][kernel] = len(m['kern'])
        return m['kern'][kernel]

    def _fit_cache(self, m):
        if m['cache'] is not None:
            return m['cache']
        n = len(m['obs_c'])
        if n == 0:
            m['cache'] = None
            return None
        t0 = time.perf_counter()
        c_idx = np.array(m['obs_c'], dtype=int)
        k_idx = np.array(m['obs_k'], dtype=int)
        # Fit the posterior once per decode step (as POLARIS's end_decode() does) and cache the per-kernel
        # predictive mean and std, so all kernels of the step reuse one Cholesky factorization; time the solve.
        K_oo = self.K_cfg[np.ix_(c_idx, c_idx)] + 10.0 * (k_idx[:, None] == k_idx[None, :])
        L_lat = np.linalg.cholesky(K_oo + (self.lat_noise ** 2 + 1e-6) * np.eye(n))
        L_sl = np.linalg.cholesky(K_oo + (self.slow_noise ** 2 + 1e-6) * np.eye(n))
        y_lat = np.array(m['y_lat'])
        y_slow = np.array(m['y_slow'])
        alpha_lat = solve_triangular(L_lat.T, solve_triangular(L_lat, y_lat, lower=True), lower=False)
        alpha_sl = solve_triangular(L_sl.T, solve_triangular(L_sl, y_slow, lower=True), lower=False)
        dt = (time.perf_counter() - t0) * 1000.0
        self.step_times_ms.append((n, dt))
        m['cache'] = (c_idx, k_idx, L_lat, L_sl, alpha_lat, alpha_sl)
        return m['cache']

    def choose(self, ctx):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        k = self._kidx(m, kernel)
        cache = self._fit_cache(m)
        if cache is None:
            return CONFIGS[int(self.np_rng.integers(len(CONFIGS)))]
        c_idx, k_idx, L_lat, L_sl, alpha_lat, alpha_sl = cache
        K_star = self.K_cfg[:, c_idx] + 10.0 * (k_idx[None, :] == k)  # 405 x n
        mu_lat = K_star @ alpha_lat
        mu_sl = K_star @ alpha_sl
        v_lat = solve_triangular(L_lat, K_star.T, lower=True)  # n x 405
        v_sl = solve_triangular(L_sl, K_star.T, lower=True)
        prior_diag = (0.3 ** 2) + 10.0
        var_lat = np.maximum(1e-9, prior_diag - np.sum(v_lat ** 2, axis=0))
        var_sl = np.maximum(1e-9, prior_diag - np.sum(v_sl ** 2, axis=0))
        lat_draw = np.exp(mu_lat - self.beta * np.sqrt(var_lat) * abs(self.np_rng.standard_normal()))
        sl_draw = mu_sl + 0.3 * np.sqrt(var_sl) * self.np_rng.standard_normal(len(CONFIGS))
        cost = lat_draw * (1.0 + m['mu'] * (sl_draw - self.budget))
        return CONFIGS[int(np.argmin(cost))]

    def update(self, ctx, cfg, lat, cpu_lat, weight, slow_override=None):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        slow = slow_override if slow_override is not None else (1.0 - cpu_lat / lat)
        m['obs_c'].append(IDX[cfg])
        m['obs_k'].append(self._kidx(m, kernel))
        m['y_lat'].append(math.log(max(lat, 1e-9)))
        m['y_slow'].append(slow)
        if self.max_n and len(m['obs_c']) > self.max_n:
            for key in ('obs_c', 'obs_k', 'y_lat', 'y_slow'):
                m[key] = m[key][-self.max_n:]
        m['dec'][0] += weight * lat
        m['dec'][1] += weight * lat * (1.0 - slow)

    def end_decode(self):
        for m in self.apps.values():
            m['cache'] = None
            if m['dec'][0] > 0:
                slow = 1.0 - m['dec'][1] / m['dec'][0]
                m['mu'] = min(100.0, max(0.0, m['mu'] + self.eta * (slow - self.budget) / self.budget))
            m['dec'] = [0.0, 0.0]


class LinearSARSAAgent:
    """Linear SARSA on POLARIS's 33 features with epsilon-greedy exploration. gamma = 0 removes the TD bootstrap,
    which separates bootstrapping from the rest of the difference to POLARIS."""
    def __init__(self, budget=0.02, seed=1, gamma=0.5, alpha=0.05, eps=0.08, mu0=5.0, eta=1.0):
        self.budget = budget
        self.gamma = gamma
        self.alpha = alpha
        self.eps = eps
        self.mu0 = mu0
        self.eta = eta
        self.X = X_ONEHOT
        self.Fc = self.X.shape[1]
        self.F = self.Fc + MAX_KERNELS
        self.np_rng = np.random.default_rng(seed)
        self.apps = {}

    def _model(self, app):
        if app not in self.apps:
            self.apps[app] = dict(w=np.zeros(self.F), kern={}, mu=self.mu0, dec=[0.0, 0.0],
                                  prev=None, ref_lat={})
        return self.apps[app]

    def _kidx(self, m, kernel):
        if kernel not in m['kern']:
            m['kern'][kernel] = len(m['kern'])
        return m['kern'][kernel]

    def _phi(self, m, cfg, kernel):
        phi = np.zeros(self.F)
        phi[:self.Fc] = self.X[IDX[cfg]]
        phi[self.Fc + self._kidx(m, kernel)] = 1.0
        return phi

    def choose(self, ctx):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        k = self._kidx(m, kernel)
        if self.np_rng.random() < self.eps:
            return CONFIGS[int(self.np_rng.integers(len(CONFIGS)))]
        q = self.X @ m['w'][:self.Fc] + m['w'][self.Fc + k]
        return CONFIGS[int(np.argmax(q))]

    def update(self, ctx, cfg, lat, cpu_lat, weight, slow_override=None):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        slow = slow_override if slow_override is not None else (1.0 - cpu_lat / lat)
        # reward = negative Lagrangian cost, as in POLARIS, normalized by scale
        if kernel not in m['ref_lat']:
            m['ref_lat'][kernel] = lat
        r = -(lat / m['ref_lat'][kernel]) * (1.0 + m['mu'] * (slow - self.budget))
        phi_cur = self._phi(m, cfg, kernel)
        if m['prev'] is not None:
            phi_prev, r_prev = m['prev']
            td_err = r_prev + self.gamma * float(phi_cur @ m['w']) - float(phi_prev @ m['w'])
            m['w'] += self.alpha * td_err * phi_prev
            m['w'] = np.clip(m['w'], -20.0, 20.0)
        m['prev'] = (phi_cur, r)
        m['dec'][0] += weight * lat
        m['dec'][1] += weight * lat * (1.0 - slow)

    def end_decode(self):
        for m in self.apps.values():
            if m['dec'][0] > 0:
                slow = 1.0 - m['dec'][1] / m['dec'][0]
                m['mu'] = min(100.0, max(0.0, m['mu'] + self.eta * (slow - self.budget) / self.budget))
            m['dec'] = [0.0, 0.0]


class TabularQLearningAgent:
    """Tabular Q-learning (epsilon-greedy) over the 405 settings per kernel."""
    def __init__(self, budget=0.02, seed=1, gamma=0.5, alpha=0.2, eps=0.1, mu0=5.0, eta=1.0):
        self.budget = budget
        self.gamma = gamma
        self.alpha = alpha
        self.eps = eps
        self.mu0 = mu0
        self.eta = eta
        self.np_rng = np.random.default_rng(seed)
        self.apps = {}

    def _model(self, app):
        if app not in self.apps:
            self.apps[app] = dict(Q={}, mu=self.mu0, dec=[0.0, 0.0], prev=None, ref_lat={})
        return self.apps[app]

    def choose(self, ctx):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        if kernel not in m['Q']:
            m['Q'][kernel] = np.zeros(len(CONFIGS))
        if self.np_rng.random() < self.eps:
            return CONFIGS[int(self.np_rng.integers(len(CONFIGS)))]
        q = m['Q'][kernel]
        best = q.max()
        cand = np.flatnonzero(q >= best - 1e-9)
        return CONFIGS[int(self.np_rng.choice(cand))]

    def update(self, ctx, cfg, lat, cpu_lat, weight, slow_override=None):
        app, kernel = split_ctx(ctx)
        m = self._model(app)
        if kernel not in m['Q']:
            m['Q'][kernel] = np.zeros(len(CONFIGS))
        slow = slow_override if slow_override is not None else (1.0 - cpu_lat / lat)
        if kernel not in m['ref_lat']:
            m['ref_lat'][kernel] = lat
        r = -(lat / m['ref_lat'][kernel]) * (1.0 + m['mu'] * (slow - self.budget))
        a_cur = IDX[cfg]
        if m['prev'] is not None:
            k_prev, a_prev, r_prev = m['prev']
            q_next_max = float(m['Q'][kernel].max())
            m['Q'][k_prev][a_prev] += self.alpha * (r_prev + self.gamma * q_next_max - m['Q'][k_prev][a_prev])
        m['prev'] = (kernel, a_cur, r)
        m['dec'][0] += weight * lat
        m['dec'][1] += weight * lat * (1.0 - slow)

    def end_decode(self):
        for m in self.apps.values():
            if m['dec'][0] > 0:
                slow = 1.0 - m['dec'][1] / m['dec'][0]
                m['mu'] = min(100.0, max(0.0, m['mu'] + self.eta * (slow - self.budget) / self.budget))
            m['dec'] = [0.0, 0.0]


# ---------------------------------------------------------------------------
# Replay of one (method, LLM, application) pair
# ---------------------------------------------------------------------------
SW = None

def _init_worker():
    global SW
    SW = Sweep(DATA_PATH)

def _eval_one_pair(args):
    model, app, method_name, method_spec, seeds, decodes, budget_pct = args
    D_app = SW.D[model][app]
    kernels = sorted(next(iter(next(iter(D_app.values())).values()))['L'])
    W = {k: SW.weight(model, k) for k in kernels}
    ROT = {c: sorted(v) for c, v in D_app.items()}

    # mean per-kernel (lat, cpu_lat) of every setting over the trace rotations
    E_L = {c: {k: float(np.mean([D_app[c][r]['L'][k][0] for r in ROT[c]])) for k in kernels} for c in ROT}
    E_C = {c: {k: float(np.mean([D_app[c][r]['L'][k][1] for r in ROT[c]])) for k in kernels} for c in ROT}

    # Per-App Oracle and effective budget: the budget, or the lowest reachable slowdown if that is higher
    T = SW.table(model, app)
    eb = eff_budget(T, budget_pct)
    per_app_best_cfg = max((c for c in T if T[c][1] <= eb), key=lambda c: T[c][0])
    per_app_oracle_thp = T[per_app_best_cfg][0]
    b_target = eb / 100.0

    kind = method_spec['kind']
    thp_2, thp_10, thp_last, thp_41_60, ms_last = [], [], [], [], []
    curve_thp, curve_slow = [], []
    slow_last, slow_all = [], []
    gp_times = []

    for seed in range(1, seeds + 1):
        env = random.Random(7919 * seed + 17)
        noise_rng = np.random.default_rng(31337 * seed + sum(map(ord, app)) % 997)   # hash() is salted per process

        if kind == 'bayes':
            ag = FlexibleBayesBandit(budget=b_target, seed=seed, **method_spec['kw'])
        elif kind == 'gp':
            ag = ExactGPBOAgent(budget=b_target, seed=seed, **method_spec['kw'])
        elif kind == 'lin_sarsa':
            ag = LinearSARSAAgent(budget=b_target, seed=seed, **method_spec['kw'])
        elif kind == 'tab_q':
            ag = TabularQLearningAgent(budget=b_target, seed=seed, **method_spec['kw'])
        else:
            raise ValueError(kind)

        lat_noise_cv = method_spec.get('lat_noise_cv', 0.0)
        slow_rel_err = method_spec.get('slow_rel_err', 0.0)
        slow_abs_err = method_spec.get('slow_abs_err', 0.0)
        slow_bias = method_spec.get('slow_bias', 0.0)

        step_thp = np.zeros(decodes)
        step_slow = np.zeros(decodes)

        step_ms = np.zeros(decodes)
        for step in range(decodes):
            t_step = time.perf_counter()
            choice = {}
            for k in kernels:
                ctx = f'{app}|{k}'
                c = ag.choose(ctx)
                r = env.choice(ROT[c])
                lat, cpu_lat = D_app[c][r]['L'][k]
                obs_lat = lat
                if lat_noise_cv > 0:
                    # multiplicative log-normal noise with the target CV (fixed-interval reward, Fig. 1(b))
                    s_ln = math.sqrt(math.log(1.0 + lat_noise_cv ** 2))
                    obs_lat = lat * float(noise_rng.lognormal(mean=-0.5 * s_ln ** 2, sigma=s_ln))
                true_s = 1.0 - cpu_lat / lat
                obs_s = None
                if slow_rel_err > 0 or slow_abs_err > 0 or slow_bias != 0.0:
                    s_noisy = true_s * (1.0 + float(noise_rng.normal(0.0, slow_rel_err))) \
                              + float(noise_rng.normal(slow_bias, slow_abs_err))
                    obs_s = max(0.0, min(0.5, s_noisy))
                elif lat_noise_cv > 0:
                    # the slowdown stays exact; only the latency reward is noisy
                    obs_s = true_s
                ag.update(ctx, c, obs_lat, cpu_lat, W[k], slow_override=obs_s)
                choice[k] = c
            ag.end_decode()
            step_ms[step] = (time.perf_counter() - t_step) * 1000.0
            el = sum(W[k] * E_L[choice[k]][k] for k in kernels)
            ec = sum(W[k] * E_C[choice[k]][k] for k in kernels)
            step_thp[step] = 1000.0 / el
            step_slow[step] = 100.0 * (1.0 - ec / el)

        thp_2.append(step_thp[1] / per_app_oracle_thp)          # step 2
        thp_10.append(step_thp[:10].mean() / per_app_oracle_thp)
        thp_last.append(step_thp[-20:].mean() / per_app_oracle_thp)
        slow_last.append(step_slow[-20:].mean())
        slow_all.append(step_slow.mean())
        if decodes >= 60:
            thp_41_60.append(step_thp[40:60].mean() / per_app_oracle_thp)
        ms_last.append(step_ms[-20:].mean())
        curve_thp.append(step_thp / per_app_oracle_thp)
        curve_slow.append(step_slow)
        if kind == 'gp' and ag.step_times_ms:
            gp_times.append(ag.step_times_ms[-1])

    return (method_name, model, app, dict(
        thp_2=float(np.mean(thp_2)),
        thp_10=float(np.mean(thp_10)),
        thp_last=float(np.mean(thp_last)),
        slow_last=float(np.mean(slow_last)),
        slow_all=float(np.mean(slow_all)),
        over_01=float(np.mean(slow_last)) > eb + 0.1,
        eb=eb,
        gp_last_ms=float(np.mean([x[1] for x in gp_times])) if gp_times else 0.0,
        gp_last_n=float(np.mean([x[0] for x in gp_times])) if gp_times else 0.0,
        thp_41_60=float(np.mean(thp_41_60)) if thp_41_60 else None,
        step_ms_last20=float(np.mean(ms_last)),
        curve_thp=np.mean(curve_thp, axis=0).tolist(),
        curve_slow=np.mean(curve_slow, axis=0).tolist(),
        seeds=seeds, decodes=decodes,
    ))


def main():
    t_start = time.time()
    sw = Sweep(DATA_PATH)
    models = ['bloom', 'deepseek', 'qwen2']
    budget_pct = 2.0

    # 1. Oracles
    print("Oracles (geometric mean over applications, relative to Per-App Oracle)")
    oracle_res = {}
    for m in models:
        apps = [t for t in WORKLOADS if t in sw.D[m]]
        T = {t: sw.table(m, t) for t in apps}
        EB = {t: eff_budget(T[t], budget_pct) for t in apps}
        best_app = {t: max((c for c in T[t] if T[t][c][1] <= EB[t]), key=lambda c: T[t][c][0]) for t in apps}
        single, _ = pick_single(T, EB, best_app)
        kernels = sorted(next(iter(next(iter(sw.D[m][apps[0]].values())).values()))['L'])
        W = {k: sw.weight(m, k) for k in kernels}

        ratios_pk, ratios_single, ratios_def = [], [], []
        oracle_res[m] = {}
        for t in apps:
            pk_thp, pk_slow, _ = compute_per_kernel_oracle(sw.D[m][t], kernels, W, EB[t])
            pa_thp, pa_slow = T[t][best_app[t]]
            s_thp, s_slow = T[t][single]
            d_thp, d_slow = T[t][COSM_DEFAULT]
            ratios_pk.append(pk_thp / pa_thp)
            ratios_single.append(s_thp / pa_thp)
            ratios_def.append(d_thp / pa_thp)
            oracle_res[m][t] = dict(
                pa_thp=pa_thp, pa_slow=pa_slow,
                pk_thp=pk_thp, pk_slow=pk_slow, pk_over_pa=pk_thp / pa_thp,
                single_thp=s_thp, single_slow=s_slow, single_over_pa=s_thp / pa_thp,
                def_thp=d_thp, def_slow=d_slow, def_over_pa=d_thp / pa_thp,
            )
        print(f"  {MODEL_NAMES[m]:17s}: Static-Shared={st.geometric_mean(ratios_single):.3%} | "
              f"Per-App Oracle=100.0% | Per-Kernel Oracle={st.geometric_mean(ratios_pk):.3%} "
              f"(max app gain {max(ratios_pk):.3%})")

    # 2. Methods: (name, learner, seeds, decode steps)
    methods = [
        ('POLARIS (One-Hot)',         dict(kind='bayes', kw=dict(kind='onehot')),                           10, 200),
        ('POLARIS (Ordinal rho=0.5)', dict(kind='bayes', kw=dict(kind='ordinal', rho=0.5)),                 10, 200),
        ('POLARIS (Ordinal rho=0.7)', dict(kind='bayes', kw=dict(kind='ordinal', rho=0.7)),                 10, 200),
        ('POLARIS (App-Only)',        dict(kind='bayes', kw=dict(kind='onehot', app_only=True)),            10, 200),
        ('POLARIS (CTSM-Mean)',       dict(kind='bayes', kw=dict(kind='onehot', constraint='ctsm_mean')),   10, 200),
        ('Numeric Linear',            dict(kind='bayes', kw=dict(kind='numeric_lin')),                      10, 200),
        ('Numeric Quadratic',         dict(kind='bayes', kw=dict(kind='numeric_quad')),                     10, 200),
        # The exact GP is O(N^3): 60 steps (N = 360 per application), compared with every learner over steps 41-60
        # (thp_41_60). The windowed GP runs all 200 steps on its 360 most recent observations.
        ('Exact GP-BO (RBF, 60 steps)', dict(kind='gp',  kw=dict(ls=1.2)),                                   5,  60),
        ('GP-BO (RBF, 360-obs window)', dict(kind='gp',  kw=dict(ls=1.2, max_n=360)),                       10, 200),
        # gamma = 0: same features, exploration and step size; only the TD bootstrap is removed
        ('Linear SARSA (g=0.5)',      dict(kind='lin_sarsa', kw=dict(gamma=0.5, alpha=0.05, eps=0.08)),     10, 200),
        ('Linear SARSA (g=0)',        dict(kind='lin_sarsa', kw=dict(gamma=0.0, alpha=0.05, eps=0.08)),     10, 200),
        # POLARIS's models and Lagrangian cost with SARSA's exploration (epsilon = 0.08 on the posterior mean)
        # instead of Thompson sampling: separates exploration from the estimator in the SARSA gap.
        ('POLARIS (eps-greedy)',      dict(kind='bayes', kw=dict(kind='onehot', explore='eps', eps=0.08)),  10, 200),
        ('Tabular Q-Learn (g=0.5)',   dict(kind='tab_q', kw=dict(gamma=0.5, alpha=0.2, eps=0.1)),           10, 200),
        ('Tabular Q-Learn (g=0)',     dict(kind='tab_q', kw=dict(gamma=0.0, alpha=0.2, eps=0.1)),           10, 200),
        ('Fixed-Penalty (mu=5)',      dict(kind='bayes', kw=dict(kind='onehot', fixed_mu=5.0)),             10, 200),
        ('Fixed-Penalty (mu=20)',     dict(kind='bayes', kw=dict(kind='onehot', fixed_mu=20.0)),            10, 200),
        ('Fixed-Penalty (mu=100)',    dict(kind='bayes', kw=dict(kind='onehot', fixed_mu=100.0)),           10, 200),
        # 80% CV: within the 40-179% fixed-window CV (median 91%) of Fig. 1(b) (analysis/window_noise.py);
        # observations.py gives the 2-13% CV at kernel boundaries.
        ('Fixed-Interval (80% CV)',   dict(kind='bayes', kw=dict(kind='onehot'), lat_noise_cv=0.80),        10, 200),
        # error in the measured slowdown
        ('POLARIS (s err +-10% rel)', dict(kind='bayes', kw=dict(kind='onehot'), slow_rel_err=0.10),        10, 200),
        ('POLARIS (s err +-20% rel)', dict(kind='bayes', kw=dict(kind='onehot'), slow_rel_err=0.20),        10, 200),
        ('POLARIS (s err +-0.2pp)',   dict(kind='bayes', kw=dict(kind='onehot'), slow_abs_err=0.002),       10, 200),
        ('POLARIS (s err +-0.5pp)',   dict(kind='bayes', kw=dict(kind='onehot'), slow_abs_err=0.005),       10, 200),
        ('POLARIS (s bias -0.2pp)',   dict(kind='bayes', kw=dict(kind='onehot'), slow_bias=-0.002),         10, 200),
        ('POLARIS (s bias +0.2pp)',   dict(kind='bayes', kw=dict(kind='onehot'), slow_bias=+0.002),         10, 200),
    ]

    only = os.environ.get('LEARNERS_ONLY', '')   # '|'-separated method names: rerun only these and merge
    if only:
        methods = [x for x in methods if x[0] in only.split('|')]
    jobs = []
    for name, spec, seeds, decodes in methods:
        for m in models:
            for t in WORKLOADS:
                if t in sw.D[m]:
                    jobs.append((m, t, name, spec, seeds, decodes, budget_pct))

    print(f"\nReplaying {len(jobs)} (method, LLM, application) pairs on {mp.cpu_count()} cores")
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    with mp.get_context('fork').Pool(min(24, mp.cpu_count()), initializer=_init_worker) as pool:
        results = pool.map(_eval_one_pair, jobs)

    # 3. Summary over the 36 pairs
    by_method = {}
    for mname, model, app, d in results:
        by_method.setdefault(mname, {}).setdefault(model, {})[app] = d

    print("\nAll 36 LLM/application pairs, 2% budget (throughput relative to Per-App Oracle)")
    hdr = f"{'Method':28s} | {'Step2':>6s} | {'First10':>7s} | {'Last20':>7s} | {'MeanCPU':>7s} | {'MaxCPU':>6s} | {'Over>0.1pp':>10s}"
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for name, _, _, _ in methods:
        all_rows = [by_method[name][m][t] for m in models for t in by_method[name][m]]
        g2 = st.geometric_mean([r['thp_2'] for r in all_rows])
        g10 = st.geometric_mean([r['thp_10'] for r in all_rows])
        glast = st.geometric_mean([r['thp_last'] for r in all_rows])
        mean_cpu = float(np.mean([r['slow_last'] for r in all_rows]))
        max_cpu = float(np.max([r['slow_last'] for r in all_rows]))
        n_over = sum(1 for r in all_rows if r['over_01'])
        per_model = {
            m: dict(
                thp_2=st.geometric_mean([r['thp_2'] for r in by_method[name][m].values()]),
                thp_last=st.geometric_mean([r['thp_last'] for r in by_method[name][m].values()]),
                mean_cpu=float(np.mean([r['slow_last'] for r in by_method[name][m].values()])),
                max_cpu=float(np.max([r['slow_last'] for r in by_method[name][m].values()])),
                tm_slow=by_method[name][m]['10']['slow_last'],
                tm_thp=by_method[name][m]['10']['thp_last'],
            )
            for m in models
        }
        gp_ms = float(np.mean([r['gp_last_ms'] for r in all_rows]))
        gp_n = float(np.mean([r['gp_last_n'] for r in all_rows]))
        g4160 = st.geometric_mean([r['thp_41_60'] for r in all_rows]) if all_rows[0]['thp_41_60'] else None
        step_ms = float(np.mean([r['step_ms_last20'] for r in all_rows]))
        summary[name] = dict(g2=g2, g10=g10, glast=glast, g41_60=g4160, mean_cpu=mean_cpu, max_cpu=max_cpu,
                             n_over=n_over, per_model=per_model, gp_last_ms=gp_ms, gp_last_n=gp_n,
                             py_step_ms=step_ms, seeds=all_rows[0]['seeds'], decodes=all_rows[0]['decodes'])
        extra = f" | steps41-60 {g4160:6.1%} | py {step_ms:6.2f} ms/step"
        if gp_ms > 0:
            extra += f" (GP fit {gp_ms:.2f} ms at N={gp_n:.0f})"
        print(f"{name:28s} | {g2:6.1%} | {g10:7.1%} | {glast:7.1%} | {mean_cpu:6.2f}% | {max_cpu:5.2f}% | {n_over:2d}/36{extra}")

    # 4. Per-LLM breakdown and TM
    print("\nPer LLM, and slowdown on TM")
    for name in [n for n, _, _, _ in methods if not n.startswith(('Fixed', 'POLARIS (s '))]:
        pm = summary[name]['per_model']
        s = " | ".join(f"{m}: {pm[m]['thp_last']:.1%} (TM {pm[m]['tm_slow']:.2f}%)" for m in models)
        print(f"  {name:26s} -> {s}")

    if only and os.path.exists(OUT_PATH):
        old = json.load(open(OUT_PATH))
        old['summary'].update(summary)
        old['detailed'].update(by_method)
        summary, by_method = old['summary'], old['detailed']
    json.dump(dict(oracles=oracle_res, summary=summary, detailed=by_method), open(OUT_PATH, 'w'), indent=2)
    print(f"\nwrote {OUT_PATH} ({time.time() - t_start:.0f} s)")

if __name__ == '__main__':
    main()
