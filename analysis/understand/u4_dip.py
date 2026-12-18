"""What does POLARIS pick in its first steps? Per step: the settings chosen per kernel and their throughput,
to explain the dip at step 3."""
import os, sys, random, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'polaris'))
from sweepdata import Sweep, eff_budget
from polaris_agent import Agent
from workloads import NAMES, LEVELS
S = Sweep(os.path.join(H, '..', '..', 'data', 'sweep.json'))
m = sys.argv[1] if len(sys.argv) > 1 else 'qwen2'
lvl = collections.Counter()
for t in sys.argv[2:] or ['pa2', '51']:
    D = S.runs(m, t); T = S.table(m, t); eb = eff_budget(T, 2.0)
    best = max((c for c in T if T[c][1] <= eb), key=lambda c: T[c][0])
    K = sorted(next(iter(next(iter(D.values())).values()))['L'])
    print(f'== {NAMES[t]}  best {best}')
    for seed in (1, 2, 3):
        ag = Agent(budget=eb / 100, seed=seed); env = random.Random(seed)
        for step in range(1, 6):
            ch = {}
            for k in K:
                ctx = f'{t}|{k}'; c = ag.choose(ctx); r = env.choice(sorted(D[c]))
                lat, cpu = D[c][r]['L'][k]; ag.update(ctx, c, lat, cpu, S.weight(m, k)); ch[k] = c
            ag.end_decode()
            el = sum(S.weight(m, k) * np.mean([D[ch[k]][r]['L'][k][0] for r in D[ch[k]]]) for k in K)
            eo = sum(S.weight(m, k) * np.mean([D[best][r]['L'][k][0] for r in D[best]]) for k in K)
            npt = collections.Counter(c.split(':')[0] for c in ch.values())
            if step == 3: lvl.update(c.split(':')[0] for c in ch.values())
            print(f'  seed {seed} step {step}: thp {eo/el:.2f}  mu {ag.mu(ctx):5.2f}  nPTL used {dict(npt)}  e.g. {ch[K[0]]}')
print('step-3 nPTL levels over all runs:', dict(lvl))
