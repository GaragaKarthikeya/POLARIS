"""Why POLARIS-MC trails the 2-core Max-Oracle on some mixes: replay variants of POLARIS-MC
(data/two_core_runs.json).
  model         : as in Table III (learned additive slowdown model in the per-kernel check, adaptive margin)
  model, m=0    : same, margin fixed at 0
  true s        : measured per-kernel slowdowns in the check, adaptive margin
  true s, m=0   : measured per-kernel slowdowns, margin fixed at 0
  ceiling       : per kernel, the fastest setting whose own slowdown is within b on both cores (no learning)
Throughput in % of 2-core Max-Oracle; worst-core decode slowdown in parentheses.
usage: python3 analysis/two_core_diagnostic.py"""
import json
import numpy as np
from two_core import DATA_PATH, feat, eval_polaris_mc

mc = json.load(open(DATA_PATH))
cfgs = mc['configs']
X = np.array([feat(c) for c in cfgs])
VARIANTS = [('model', {}), ('model, m=0', dict(margin_eta=0.0)),
            ('true s', dict(true_slow=True)), ('true s, m=0', dict(true_slow=True, margin_eta=0.0))]


def ceiling(d, B):
    kernels = list(next(iter(d.values()))['kernels'])
    tot = c0 = c1 = 0.0
    for k in kernels:
        ok = [v['kernels'][k] for v in d.values()
              if 100 * (1 - v['kernels'][k]['c0'] / v['kernels'][k]['lat']) <= B
              and 100 * (1 - v['kernels'][k]['c1'] / v['kernels'][k]['lat']) <= B]
        if not ok:
            return None
        kv = min(ok, key=lambda x: x['lat'])
        tot += kv['w'] * kv['lat']; c0 += kv['w'] * kv['c0']; c1 += kv['w'] * kv['c1']
    return 1000.0 / tot, 100 * max(1 - c0 / tot, 1 - c1 / tot)


for B in (2.0, 2.5, 3.0):
    print(f'\n=== per-core budget {B:.1f}% ===')
    print(f'{"mix":12s} feas | ' + ' | '.join(f'{n:>15s}' for n, _ in VARIANTS) + ' |         ceiling')
    for mix in ('lbm+TM', 'Browser+Vid', 'TM+Note', 'lbm+Browser'):
        d = mc['data'][mix]
        feas = [v for v in d.values() if v['s_max'] <= B]
        ref = max(feas, key=lambda v: v['thp'])['thp'] if feas else min(d.values(), key=lambda v: v['s_max'])['thp']
        cells = []
        for _, kw in VARIANTS:
            thp, smax, _ = eval_polaris_mc(cfgs, X, d, B, **kw)
            cells.append(f'{100 * thp / ref:6.1f}% ({smax:.2f}%)')
        c = ceiling(d, B)
        cells.append(f'{100 * c[0] / ref:6.1f}% ({c[1]:.2f}%)' if c else '   no feasible')
        print(f'{mix:12s} {len(feas):4d} | ' + ' | '.join(cells))
