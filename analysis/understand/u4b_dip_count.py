"""Share of kernel choices that use n_PTL=16 (the level that halves PIM throughput) at each early step, and whether
that level had been tried before."""
import os, sys, random
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'polaris'))
from sweepdata import Sweep, eff_budget
from polaris_agent import Agent
S = Sweep(os.path.join(H, '..', '..', 'data', 'sweep.json'))
N = 7; use16 = np.zeros(N); first16 = np.zeros(N); untried_lvls = np.zeros(N); tot = 0
for m in S.models():
    for t in S.apps(m):
        D = S.runs(m, t); T = S.table(m, t); eb = eff_budget(T, 2.0)
        K = sorted(next(iter(next(iter(D.values())).values()))['L'])
        for seed in range(1, 6):
            ag = Agent(budget=eb / 100, seed=seed, cap=float(os.environ.get('CAP', 0.25)), ts_scale=float(os.environ.get('TS', 0.3))); env = random.Random(seed); seen = set(); tot += 1
            for s in range(N):
                n16 = 0; new = 0; chosen = []
                for k in K:
                    ctx = f'{t}|{k}'; c = ag.choose(ctx); r = env.choice(sorted(D[c]))
                    lv = c.split(':'); n16 += lv[0] == '16'; chosen.append(c)
                    new += sum((j, x) not in seen for j, x in enumerate(lv))
                    lat, cpu = D[c][r]['L'][k]; ag.update(ctx, c, lat, cpu, S.weight(m, k))
                if n16 and not any(j == 0 and x == '16' for j, x in seen): first16[s] += 1
                seen |= {(j, x) for c2 in chosen for j, x in enumerate(c2.split(':'))}
                use16[s] += n16 / len(K); untried_lvls[s] += 17 - len(seen)
                ag.end_decode()
print('step                     ', ' '.join(f'{s+1:6d}' for s in range(N)))
print('share of kernels n_PTL=16', ' '.join(f'{100*use16[s]/tot:5.1f}%' for s in range(N)))
print('runs trying 16 first time', ' '.join(f'{100*first16[s]/tot:5.1f}%' for s in range(N)))
print('knob levels never tried  ', ' '.join(f'{untried_lvls[s]/tot:6.1f}' for s in range(N)))
