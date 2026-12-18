"""Why does a solo model not carry over to two cores? For each mix and each of the 56 simulated settings: each core's
slowdown alone (single-core sweep) vs. next to its co-runner, and how the two cores' best settings conflict."""
import os, sys, json
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'polaris'))
from sweepdata import Sweep
from workloads import NAMES
S = Sweep(os.path.join(H, '..', '..', 'data', 'sweep.json'))
d = json.load(open(os.path.join(H, '..', '..', 'data', 'two_core_runs.json')))
code = {'lbm': 'sp70', 'TM': '10', 'Browser': '22', 'Note': '40', 'Vid': '51'}
for mx, rows in d['data'].items():
    a, b = [code[x] for x in mx.split('+')]
    Ta, Tb = S.table('qwen2', a), S.table('qwen2', b)
    cs = [c for c in rows if c in Ta and c in Tb]
    sa = np.array([Ta[c][1] for c in cs]); sb = np.array([Tb[c][1] for c in cs])
    ma = np.array([rows[c]['s0'] for c in cs]); mb = np.array([rows[c]['s1'] for c in cs])
    print(f'== {mx} ({len(cs)} settings): core slowdown alone -> next to co-runner (mean over settings)')
    print(f'   {NAMES[a]:12s} {sa.mean():5.2f} -> {ma.mean():5.2f}   corr {np.corrcoef(sa, ma)[0,1]:.2f}')
    print(f'   {NAMES[b]:12s} {sb.mean():5.2f} -> {mb.mean():5.2f}   corr {np.corrcoef(sb, mb)[0,1]:.2f}')
    for t, s_alone in ((a, sa), (b, sb)):
        c = d['solo_best'][t]
        if c in rows:
            print(f'   {NAMES[t]} solo-best {c}: in mix s0={rows[c]["s0"]:.2f} s1={rows[c]["s1"]:.2f}  PIM thp {rows[c]["thp"]:.0f}')
    print(f'   settings with both cores <=2%: {int(((ma <= 2) & (mb <= 2)).sum())}, <=2.5%: {int(((ma <= 2.5) & (mb <= 2.5)).sum())}')
