"""Starting penalty mu0: learning curve, budget while learning, and converged result over the 36 pairs."""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1]))
print(f'{"variant":20s} {"step2":>6s} {"step3":>6s} {"1st10":>6s} {">=95% from":>10s} {"slow 1-10":>9s} {"max step slow (1-10)":>20s} {"pairs over in 1-10":>18s} {"last20":>6s} {"over":>5s}')
for name in ['POLARIS (One-Hot)', 'POLARIS (mu0=2)', 'POLARIS (mu0=1)', 'POLARIS (mu0=0)', 'POLARIS (mu0=1, eta=2)', 'POLARIS (mu0=0, eta=2)']:
    R = d['detailed'][name]; S = d['summary'][name]
    rows = [R[m][a] for m in R for a in R[m]]
    C = np.array([r['curve_thp'] for r in rows]); L = np.array([r['curve_slow'] for r in rows]); eb = np.array([r['eb'] for r in rows])
    g = np.exp(np.log(C).mean(0))
    stay = next(i + 1 for i in range(len(g)) if (g[i:] >= 0.95).all())
    over10 = (L[:, :10].mean(1) > eb + 0.1).sum()
    print(f'{name[9:] or name:20s} {g[1]:6.3f} {g[2]:6.3f} {S["g10"]:6.3f} {stay:10d} {L[:, :10].mean():9.2f} {L[:, :10].mean(0).max():20.2f} {over10:18d} {S["glast"]:6.3f} {S["n_over"]:5d}')
