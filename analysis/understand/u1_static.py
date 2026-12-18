"""Why does no single setting fit? Per application: how much PIM throughput a 2% budget allows, which knobs its best
setting uses, and which application decides the shared setting."""
import os, sys, statistics as st
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'polaris'))
from sweepdata import Sweep, eff_budget, pick_single
from workloads import NAMES, MODEL_NAMES, COSM_DEFAULT
S = Sweep(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'sweep.json'))
B = 2.0
for m in S.models():
    apps = S.apps(m); T = {t: S.table(m, t) for t in apps}
    EB = {t: eff_budget(T[t], B) for t in apps}
    best = {t: max((c for c in T[t] if T[t][c][1] <= EB[t]), key=lambda c: T[t][c][0]) for t in apps}
    single, over = pick_single(T, EB, best)
    print(f'===== {MODEL_NAMES[m]}   Static-Shared = {single}  (knobs nPTL:pred:bus:io:idle)')
    print(f'{"app":12s} {"best@2%":>18s} {"thp":>5s} {"s":>5s} | {"maxthp":>6s} {"s@max":>6s} | {"minslow":>7s} | {"SS thp":>6s} {"SS s":>5s} | {"dflt thp":>8s} {"dflt s":>6s}')
    for t in apps:
        tt = T[t]; top = max(tt, key=lambda c: tt[c][0]); lo = min(v[1] for v in tt.values())
        ref = tt[best[t]][0]
        print(f'{NAMES[t][:12]:12s} {best[t]:>18s} {1:5.2f} {tt[best[t]][1]:5.2f} | {tt[top][0]/ref:6.2f} {tt[top][1]:6.2f} | {lo:7.2f} | '
              f'{tt[single][0]/ref:6.2f} {tt[single][1]:5.2f} | {tt[COSM_DEFAULT][0]/ref:8.2f} {tt[COSM_DEFAULT][1]:6.2f}')
    # which app binds the shared setting: for each app, the best setting that keeps *that* app within budget
    # and the cost of the shared choice if that app were removed
    print('  binding: geomean thp of Static-Shared chosen without app X (higher = X is costly to share with)')
    base = st.geometric_mean([T[t][single][0] / T[t][best[t]][0] for t in apps])
    rows = []
    for x in apps:
        rest = [t for t in apps if t != x]
        c, _ = pick_single({t: T[t] for t in rest}, EB, best)
        rows.append((st.geometric_mean([T[t][c][0] / T[t][best[t]][0] for t in rest]) - st.geometric_mean([T[t][single][0] / T[t][best[t]][0] for t in rest]), x, c))
    for g, x, c in sorted(rows, reverse=True)[:3]:
        print(f'    without {NAMES[x]:16s} -> {c}  others gain {100*g:+.1f} pp')
