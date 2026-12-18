"""How POLARIS learns: observations per decode step, the mean learning curve, the early dip, and where the last
0.7% of throughput goes (budget left unused vs. exploration)."""
import os, sys, json
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'polaris'))
from sweepdata import Sweep, eff_budget
from workloads import NAMES, MODEL_NAMES
S = Sweep(os.path.join(H, '..', '..', 'data', 'sweep.json'))
R = json.load(open(os.path.join(H, '..', '..', 'data', 'learner_comparison.json')))['detailed']['POLARIS (One-Hot)']
for m in S.models():
    t0 = S.apps(m)[0]; c0 = next(iter(S.runs(m, t0).values())); r0 = next(iter(c0.values()))
    print(f'{MODEL_NAMES[m]}: kernel types per decode step = {len(r0["L"])} {sorted(r0["L"])}, layers = {S.layers[m]}')
print()
C = np.array([R[m][a]['curve_thp'] for m in R for a in R[m]]); Sl = np.array([R[m][a]['curve_slow'] for m in R for a in R[m]])
print('mean over 36 pairs, steps 1-12: thp ', np.round(C.mean(0)[:12], 3))
print('                                slow', np.round(Sl.mean(0)[:12], 2))
# split pairs: budget binds (max-throughput setting > budget) vs. not
bind, free = [], []
for m in R:
    for a in R[m]:
        T = S.table(m, a); top = max(T, key=lambda c: T[c][0])
        (bind if T[top][1] > R[m][a]['eb'] else free).append((m, a))
for name, grp in (('budget binds', bind), ('budget never binds', free)):
    c = np.array([R[m][a]['curve_thp'] for m, a in grp]); s = np.array([R[m][a]['curve_slow'] for m, a in grp])
    print(f'{name:20s} n={len(grp):2d} thp  ', np.round(c.mean(0)[:10], 3), ' last20', round(c[:, -20:].mean(), 3))
    print(f'{"":20s}      slow ', np.round(s.mean(0)[:10], 2), ' last20', round(s[:, -20:].mean(), 2))
print()
print('converged (last 20): thp vs Per-App Oracle, slowdown vs effective budget, per binding pair')
gap = []
for m, a in bind:
    r = R[m][a]; gap.append((r['thp_last'], r['slow_last'] - r['eb']))
    print(f'  {m:8s} {NAMES[a][:14]:14s} thp {r["thp_last"]:.3f}  slow {r["slow_last"]:.2f}  eb {r["eb"]:.2f}  unused {r["eb"]-r["slow_last"]:+.2f} pp')
g = np.array(gap); print(f'binding pairs: mean thp {g[:,0].mean():.3f}, mean unused budget {-g[:,1].mean():.2f} pp; corr(thp, unused) {np.corrcoef(g[:,0], -g[:,1])[0,1]:.2f}')
