"""POLARIS-MC over the 2-core simulations (Table III).

For per-core budgets of 2.0, 2.5 and 3.0% and each of the four mixes (data/two_core_runs.json, written by
simulation/run_two_core.py), compares COSM-Default, each core's single-core best setting, single-core
Static-Shared, the 2-core oracles under an average and a per-core (max) budget, and POLARIS-MC.

POLARIS-MC is replayed over the 56 simulated settings: each decision returns the simulated per-kernel latency and
CPU-alone latencies of both cores for the chosen setting. eval_polaris_mc_lagrange is the per-core Lagrangian
variant compared in the response to reviewers.
usage: python3 analysis/two_core.py   (writes data/two_core_summary.json)
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, '..', 'data', 'two_core_runs.json')
LV = [[16, 32, 64, 128, 256], [8, 16, 32], [2, 6, 12], [240, 480, 960], [0, 50, 150]]


def feat(c):
    v = [LV[j].index(int(x)) for j, x in enumerate(c.split(':'))]
    return np.array([1.0 if v[j] == k else 0.0 for j in range(5) for k in range(len(LV[j]))])


def eval_polaris_mc(cfgs, X, mix_data, budget_pct, seeds=10, steps=200, ts_scale=0.3, margin_eta=0.25, true_slow=False):
    """true_slow=True: diagnostic that replaces the learned per-kernel slowdown model in the check with the measured
    per-kernel slowdowns (analysis/two_core_diagnostic.py)."""
    kernels = list(next(iter(mix_data.values()))['kernels'].keys())
    W = {k: next(iter(mix_data.values()))['kernels'][k]['w'] for k in kernels}
    Fc = X.shape[1]
    F = Fc + len(kernels)
    B = budget_pct / 100.0
    if true_slow:
        S_true = [np.array([[1.0 - mix_data[c]['kernels'][k][ck] / mix_data[c]['kernels'][k]['lat'] for k in kernels]
                            for c in cfgs]) for ck in ('c0', 'c1')]
    thps, smaxs, savgs = [], [], []
    for sd in range(1, seeds + 1):
        rng = np.random.default_rng(sd)
        pr = np.full(F, 1.0 / 0.3 ** 2)
        pr[Fc:] = 1e-4
        A = [np.diag(pr.copy()) for _ in range(3)]  # [log_lat, s_core0, s_core1]
        bvec = [np.zeros(F) for _ in range(3)]
        margin = [0.0, 0.0]
        last_t, last_m, last_a = [], [], []
        for st in range(steps):
            mu_w, L = [], []
            for j in range(3):
                invA = np.linalg.inv(A[j])
                mu_w.append(invA @ bvec[j])
                L.append(np.linalg.cholesky(invA + 1e-12 * np.eye(F)))
            d_lat = d_c0 = d_c1 = 0.0
            for ki, k in enumerate(kernels):
                if st == 0:
                    ci = int(rng.integers(len(cfgs)))
                else:
                    w0 = mu_w[0] + ts_scale * (L[0] @ rng.standard_normal(F))
                    lpred = np.exp(X @ w0[:Fc] + w0[Fc + ki])
                    s0p = X @ mu_w[1][:Fc] + mu_w[1][Fc + ki]
                    s1p = X @ mu_w[2][:Fc] + mu_w[2][Fc + ki]
                    if true_slow:
                        s0p, s1p = S_true[0][:, ki], S_true[1][:, ki]
                    feas = np.where((s0p <= B - margin[0]) & (s1p <= B - margin[1]))[0]
                    if len(feas) > 0:
                        ci = int(feas[np.argmin(lpred[feas])])
                    else:
                        viol = np.maximum(0.0, s0p - (B - margin[0])) + np.maximum(0.0, s1p - (B - margin[1]))
                        ci = int(np.argmin(viol))
                c = cfgs[ci]
                kd = mix_data[c]['kernels'][k]
                lat, c0, c1 = kd['lat'], kd['c0'], kd['c1']
                s0, s1 = 1.0 - c0 / lat, 1.0 - c1 / lat
                phi = np.zeros(F)
                phi[:Fc] = X[ci]
                phi[Fc + ki] = 1.0
                for j, (y, sig) in enumerate(((math.log(lat), 0.10), (s0, 0.02), (s1, 0.02))):
                    A[j] += np.outer(phi, phi) / sig ** 2
                    bvec[j] += phi * y / sig ** 2
                d_lat += W[k] * lat
                d_c0 += W[k] * c0
                d_c1 += W[k] * c1
            s0_st, s1_st = 1.0 - d_c0 / d_lat, 1.0 - d_c1 / d_lat
            for ci_c, s_st in enumerate((s0_st, s1_st)):
                margin[ci_c] = min(B, max(-0.5 * B, margin[ci_c] + margin_eta * (s_st - B)))
            if st >= steps - 20:
                last_t.append(1000.0 / d_lat)
                last_m.append(100.0 * max(s0_st, s1_st))
                last_a.append(50.0 * (s0_st + s1_st))
        thps.append(float(np.mean(last_t)))
        smaxs.append(float(np.mean(last_m)))
        savgs.append(float(np.mean(last_a)))
    return float(np.mean(thps)), float(np.mean(smaxs)), float(np.mean(savgs))


def eval_polaris_mc_lagrange(cfgs, X, mix_data, budget_pct, seeds=10, steps=200, ts_scale=0.3, mu0=5.0, eta=1.0):
    """Per-core Lagrangian POLARIS-MC: the single-core cost l*(1 + mu*(s - b)) with one dual variable per core,
    cost = l * (1 + sum_i mu_i (s_i - b)), each mu_i updated by dual ascent on that core's DECODE-level slowdown.
    Unlike per-kernel CTS, a kernel may exceed b when the decode-level slowdown of every core stays within b."""
    kernels = list(next(iter(mix_data.values()))['kernels'].keys())
    W = {k: next(iter(mix_data.values()))['kernels'][k]['w'] for k in kernels}
    Fc = X.shape[1]
    F = Fc + len(kernels)
    B = budget_pct / 100.0
    thps, smaxs, savgs = [], [], []
    for sd in range(1, seeds + 1):
        rng = np.random.default_rng(sd)
        pr = np.full(F, 1.0 / 0.3 ** 2)
        pr[Fc:] = 1e-4
        A = [np.diag(pr.copy()) for _ in range(3)]
        bvec = [np.zeros(F) for _ in range(3)]
        mu = [mu0, mu0]
        last_t, last_m, last_a = [], [], []
        for st in range(steps):
            post = []
            for j in range(3):
                cov = np.linalg.inv(A[j]); cov = 0.5 * (cov + cov.T)
                post.append((cov @ bvec[j], np.linalg.cholesky(cov + 1e-12 * np.eye(F))))
            d_lat = d_c0 = d_c1 = 0.0
            for ki, k in enumerate(kernels):
                w = [m + ts_scale * (L @ rng.standard_normal(F)) for m, L in post]
                lpred = np.exp(X @ w[0][:Fc] + w[0][Fc + ki])
                s0p = X @ w[1][:Fc] + w[1][Fc + ki]
                s1p = X @ w[2][:Fc] + w[2][Fc + ki]
                ci = int(np.argmin(lpred * (1.0 + mu[0] * (s0p - B) + mu[1] * (s1p - B))))
                kd = mix_data[cfgs[ci]]['kernels'][k]
                lat, c0, c1 = kd['lat'], kd['c0'], kd['c1']
                phi = np.zeros(F); phi[:Fc] = X[ci]; phi[Fc + ki] = 1.0
                for j, (y, sig) in enumerate(((math.log(lat), 0.10), (1.0 - c0 / lat, 0.02), (1.0 - c1 / lat, 0.02))):
                    A[j] += np.outer(phi, phi) / sig ** 2
                    bvec[j] += phi * y / sig ** 2
                d_lat += W[k] * lat; d_c0 += W[k] * c0; d_c1 += W[k] * c1
            s_st = (1.0 - d_c0 / d_lat, 1.0 - d_c1 / d_lat)
            for i in range(2):
                mu[i] = min(100.0, max(0.0, mu[i] + eta * (s_st[i] - B) / B))
            if st >= steps - 20:
                last_t.append(1000.0 / d_lat)
                last_m.append(100.0 * max(s_st))
                last_a.append(50.0 * (s_st[0] + s_st[1]))
        thps.append(float(np.mean(last_t))); smaxs.append(float(np.mean(last_m))); savgs.append(float(np.mean(last_a)))
    return float(np.mean(thps)), float(np.mean(smaxs)), float(np.mean(savgs))


if __name__ == '__main__':
    mc = json.load(open(DATA_PATH))
    cfgs = mc['configs']
    X = np.array([feat(c) for c in cfgs])
    out = {}
    for B in (2.0, 2.5, 3.0):
        print(f'\n=== Per-Core Budget b = {B:.1f}% ===')
        out[str(B)] = {}
        for mix in ('lbm+TM', 'Browser+Vid', 'TM+Note', 'lbm+Browser'):
            d = mc['data'][mix]
            s = mc['summary'][mix]
            feas_max = [(c, v) for c, v in d.items() if v['s_max'] <= B]
            feas_avg = [(c, v) for c, v in d.items() if v['s_avg'] <= B]
            om_c, om_v = max(feas_max, key=lambda kv: kv[1]['thp']) if feas_max else min(d.items(), key=lambda kv: kv[1]['s_max'])
            oa_c, oa_v = max(feas_avg, key=lambda kv: kv[1]['thp']) if feas_avg else min(d.items(), key=lambda kv: kv[1]['s_avg'])
            thp, smax, savg = eval_polaris_mc(cfgs, X, d, B)
            thp_l, smax_l, savg_l = eval_polaris_mc_lagrange(cfgs, X, d, B)
            ref = om_v['thp']
            row = dict(
                n_feas=len(feas_max),
                default=(s['default']['thp'] / ref * 100, s['default']['s_max']),
                solo0=(s['solo0']['thp'] / ref * 100, s['solo0']['s_max']),
                solo1=(s['solo1']['thp'] / ref * 100, s['solo1']['s_max']),
                shared_1c=(s['shared_1c']['thp'] / ref * 100, s['shared_1c']['s_max']),
                avg_oracle=(oa_v['thp'] / ref * 100, oa_v['s_max']),
                max_oracle=(100.0, om_v['s_max']),
                polaris_mc=(thp / ref * 100, smax, savg),
                polaris_mc_lagrange=(thp_l / ref * 100, smax_l, savg_l),
            )
            out[str(B)][mix] = row
            print(f"  {mix:12s} (feas={len(feas_max):2d}) | Def={row['default'][0]:5.1f}%({row['default'][1]:.2f}%) "
                  f"| S0={row['solo0'][0]:5.1f}%({row['solo0'][1]:.2f}%) | S1={row['solo1'][0]:5.1f}%({row['solo1'][1]:.2f}%) "
                  f"| 1cSh={row['shared_1c'][0]:5.1f}%({row['shared_1c'][1]:.2f}%) "
                  f"| AvgO={row['avg_oracle'][0]:5.1f}%({row['avg_oracle'][1]:.2f}%) "
                  f"| MaxO=100.0%({row['max_oracle'][1]:.2f}%) "
                  f"| POL-MC={row['polaris_mc'][0]:5.1f}%({row['polaris_mc'][1]:.2f}%) "
                  f"| POL-MC-Lag={row['polaris_mc_lagrange'][0]:5.1f}%({row['polaris_mc_lagrange'][1]:.2f}%)")
    json.dump(out, open(os.path.join(HERE, '..', 'data', 'two_core_summary.json'), 'w'), indent=2)
