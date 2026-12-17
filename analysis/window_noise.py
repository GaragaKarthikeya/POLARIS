"""Fixed-window reward noise behind Fig. 1(b) (logs from simulation/run_window_noise.py).
For each LLM x application: CV of the PIM tasks issued per 4,000-cycle window, over all windows of the
decode step and within a single kernel, averaged over both memory channels. Each kernel's first two
windows (CPU warm-up, no PIM work yet) are dropped.
usage: python3 analysis/window_noise.py [data/window_noise]"""
import glob, os, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'window_noise')
APPS = ['10', '22', '30', '40', '51', '60', 'pa0', 'pa1', 'pa2', 'sp70', 'sp71', 'sp72']
MODELS = ['bloom', 'deepseek', 'qwen2']
cv = lambda x: x.std() / x.mean()
res = {}
for m in MODELS:
    for t in APPS:
        allw, within = [], []
        for f in sorted(glob.glob(os.path.join(D, f'{m}-{t}', 'window_ch*.txt'))):
            x = np.loadtxt(f, comments='#', ndmin=2)
            segs = np.split(x[:, 1], np.where(np.diff(x[:, 0]) < 0)[0] + 1)   # clock restarts at each kernel
            segs = [s[2:] for s in segs]
            allw.append(cv(np.concatenate(segs)))
            within += [cv(s) for s in segs if len(s) >= 10 and s.mean() > 0]
        if allw:
            res[m, t] = (np.mean(allw), np.median(within))

print(f'{"app":6s}' + ''.join(f'{m:>24s}' for m in MODELS))
for t in APPS:
    print(f'{t:6s}' + ''.join(f'   all {100*res[m, t][0]:5.0f}% | 1 kernel {100*res[m, t][1]:4.0f}%' for m in MODELS if (m, t) in res))
for m in MODELS:
    v = np.array([res[m, t][0] for t in APPS]); w = np.array([res[m, t][1] for t in APPS])
    print(f'{m:9s} all windows {100*v.min():.0f}-{100*v.max():.0f}% (median {100*np.median(v):.0f}%), within one kernel {100*w.min():.0f}-{100*w.max():.0f}%')
V = np.array([r[0] for r in res.values()])
print(f'all {len(V)} runs: {100*V.min():.0f}-{100*V.max():.0f}% (p10-p90 {100*np.percentile(V, 10):.0f}-{100*np.percentile(V, 90):.0f}%, median {100*np.median(V):.0f}%)')
