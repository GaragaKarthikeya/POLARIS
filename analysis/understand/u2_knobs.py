"""Which knobs matter to which application? Main effect of each knob (additive fit over the 405 settings):
spread of log PIM throughput (%) and of CPU slowdown (pp) across that knob's levels, and R^2 of the additive fit."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'polaris'))
from sweepdata import Sweep
from workloads import NAMES, MODEL_NAMES, LEVELS
S = Sweep(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'sweep.json'))
K = ['nPTL', 'pred', 'bus', 'io', 'idle']
def X(cs):
    rows = []
    for c in cs:
        v = [LEVELS[j].index(int(x)) for j, x in enumerate(c.split(':'))]
        f = [1.0]
        for j in range(5): f += [1.0 if v[j] == k else 0.0 for k in range(len(LEVELS[j]))]
        rows.append(f)
    return np.array(rows)
for m in ['qwen2']:
    print(f'===== {MODEL_NAMES[m]}: per-knob effect range, PIM thp % | CPU slowdown pp   (R2 thp, R2 slow)')
    print(f'{"app":12s} ' + ' '.join(f'{k:>11s}' for k in K))
    for t in S.apps(m):
        T = S.table(m, t); cs = sorted(T); A = X(cs)
        out = []
        for y in (np.log([T[c][0] for c in cs]), np.array([T[c][1] for c in cs])):
            w, *_ = np.linalg.lstsq(A, y, rcond=None); r2 = 1 - np.var(y - A @ w) / np.var(y)
            eff, i = [], 1
            for j in range(5):
                e = w[i:i + len(LEVELS[j])]; i += len(LEVELS[j]); eff.append(e)
            out.append((eff, r2))
        cells = []
        for j in range(5):
            dt = 100 * (np.exp(out[0][0][j].max() - out[0][0][j].min()) - 1); ds = out[1][0][j].max() - out[1][0][j].min()
            cells.append(f'{dt:5.0f}%|{ds:4.1f}')
        print(f'{NAMES[t][:12]:12s} ' + ' '.join(f'{c:>11s}' for c in cells) + f'   ({out[0][1]:.2f}, {out[1][1]:.2f})')
    # direction: per knob level, thp and slow for nPTL for two contrasting apps
    for t in ['10', 'sp70', '51']:
        T = S.table(m, t)
        print(f'  {NAMES[t]}: mean over other knobs, by nPTL level -> (thp rel. to nPTL=16, slowdown)')
        base = np.mean([T[c][0] for c in T if c.startswith('16:')])
        print('   ', '  '.join(f'{L}:({np.mean([T[c][0] for c in T if c.split(":")[0]==str(L)])/base:.2f},{np.mean([T[c][1] for c in T if c.split(":")[0]==str(L)]):.2f})' for L in LEVELS[0]))
        print(f'  {NAMES[t]}: by io_int level ->', '  '.join(f'{L}:({np.mean([T[c][0] for c in T if c.split(":")[3]==str(L)])/base:.2f},{np.mean([T[c][1] for c in T if c.split(":")[3]==str(L)]):.2f})' for L in LEVELS[3]))
