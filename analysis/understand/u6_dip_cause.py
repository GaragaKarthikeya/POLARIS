"""Which part of POLARIS causes the dip at step 3? Mean throughput (vs. Per-App Oracle) over 36 pairs x 3 seeds for
steps 1-6, with parts of the agent switched off."""
import os, sys, random
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'polaris'))
from sweepdata import Sweep, eff_budget
from polaris_agent import Agent
S = Sweep(os.path.join(H, '..', '..', 'data', 'sweep.json'))
N = 6
def curve(**kw):
    thp = np.zeros(N); sl = np.zeros(N); n = 0
    for m in S.models():
        for t in S.apps(m):
            D = S.runs(m, t); T = S.table(m, t); eb = eff_budget(T, 2.0)
            best = max(T[c][0] for c in T if T[c][1] <= eb)
            K = sorted(next(iter(next(iter(D.values())).values()))['L'])
            EL = {}
            for seed in range(1, 4):
                ag = Agent(budget=eb / 100, seed=seed, **kw); env = random.Random(seed); n += 1
                for s in range(N):
                    el = ec = 0.0
                    for k in K:
                        ctx = f'{t}|{k}'; c = ag.choose(ctx); r = env.choice(sorted(D[c]))
                        lat, cpu = D[c][r]['L'][k]; ag.update(ctx, c, lat, cpu, S.weight(m, k))
                        if (c, k) not in EL:
                            EL[c, k] = (np.mean([D[c][q]['L'][k][0] for q in D[c]]), np.mean([D[c][q]['L'][k][1] for q in D[c]]))
                        el += S.weight(m, k) * EL[c, k][0]; ec += S.weight(m, k) * EL[c, k][1]
                    ag.end_decode()
                    thp[s] += (1000 / el) / best; sl[s] += 100 * (1 - ec / el)
    return thp / n, sl / n
for name, kw in [(f'mu0={v}', dict(mu0=v)) for v in map(float, os.environ.get('MU0', '').split(','))] if os.environ.get('MU0') else [('POLARIS', {}), ('no budget (mu=0)', dict(mu0=0, eta=0, cap=0)), ('no budget, ts 0.1', dict(mu0=0, eta=0, cap=0, ts_scale=0.1)),
                 ('prior sd 1.0', dict(prior_sd=1.0)), ('prior sd 0.1', dict(prior_sd=0.1))]:
    c, s = curve(**kw)
    print(f'{name:20s} thp', ' '.join(f'{x:.3f}' for x in c), '| slow', ' '.join(f'{x:.2f}' for x in s))
