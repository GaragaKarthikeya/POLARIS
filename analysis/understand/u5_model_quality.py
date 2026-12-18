"""How good is POLARIS's latency model after each step? Rank correlation between predicted and true per-kernel
latency over the 405 settings, and the true throughput of the model's own best guess (no sampling, no budget)."""
import os, sys, random
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'polaris'))
from sweepdata import Sweep, eff_budget
from polaris_agent import Agent, CONFIGS
S = Sweep(os.path.join(H, '..', '..', 'data', 'sweep.json'))
def rank(x): return np.argsort(np.argsort(x))
N = 6; rho = np.zeros(N); guess = np.zeros(N); n = 0
for m in S.models():
    for t in S.apps(m):
        D = S.runs(m, t); T = S.table(m, t); eb = eff_budget(T, 2.0)
        K = sorted(next(iter(next(iter(D.values())).values()))['L'])
        ok = [c for c in CONFIGS if c in D]
        true = {k: np.array([np.mean([D[c][r]['L'][k][0] for r in D[c]]) for c in ok]) for k in K}
        top = max(T[c][0] for c in T)
        for seed in range(1, 4):
            ag = Agent(budget=eb / 100, seed=seed); env = random.Random(seed); n += 1
            for s in range(N):
                for k in K:
                    ctx = f'{t}|{k}'; c = ag.choose(ctx); r = env.choice(sorted(D[c]))
                    lat, cpu = D[c][r]['L'][k]; ag.update(ctx, c, lat, cpu, S.weight(m, k))
                ag.end_decode()
                # model after step s+1
                rs, gs = [], []
                lat_all = {}
                for k in K:
                    p = ag.predict(f'{t}|{k}')[0]; idx = [CONFIGS.index(c) for c in ok]; p = p[idx]
                    rs.append(np.corrcoef(rank(p), rank(true[k]))[0, 1])
                    lat_all[k] = p
                tot = sum(S.weight(m, k) * lat_all[k] for k in K); c = ok[int(np.argmin(tot))]
                rho[s] += np.mean(rs); guess[s] += T[c][0] / top
print('model after step         ', ' '.join(f'{s+1:6d}' for s in range(N)))
print('rank corr (pred vs true)  ', ' '.join(f'{rho[s]/n:6.2f}' for s in range(N)))
print('fastest-guess thp / best  ', ' '.join(f'{guess[s]/n:6.2f}' for s in range(N)))
