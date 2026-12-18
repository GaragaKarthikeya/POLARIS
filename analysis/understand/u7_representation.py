"""Why one-hot features? Offline, per LLM/app pair: fit each feature family to n random settings (application-level
log PIM throughput and CPU slowdown), then (1) R^2 on the other settings and (2) the true throughput, vs. Per-App
Oracle, of the setting the fit believes is best within the budget (and how often that pick breaks the budget)."""
import os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'polaris')); sys.path.insert(0, os.path.join(H, '..'))
from sweepdata import Sweep, eff_budget
from learner_comparison import X_NUM_LIN, X_NUM_QUAD, X_ONEHOT, CONFIGS
S = Sweep(os.path.join(H, '..', '..', 'data', 'sweep.json'))
def ridge(X, y, Xt, lam=1e-2):
    X1 = np.c_[np.ones(len(X)), X]; Xt1 = np.c_[np.ones(len(Xt)), Xt]
    w = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ y); return Xt1 @ w
def gp(X, y, Xt, ls=1.2, sn=0.1):
    k = lambda A, B: np.exp(-0.5 * ((A[:, None] - B[None]) ** 2).sum(-1) / ls ** 2)
    m = y.mean(); K = k(X, X) + sn ** 2 * np.eye(len(X)); return m + k(Xt, X) @ np.linalg.solve(K, y - m)
fam = {'one-hot (17)': lambda X, y, Xt: ridge(X, y, Xt), 'numeric linear (5)': ridge, 'numeric quad (20)': ridge, 'GP-RBF': gp}
feat = {'one-hot (17)': X_ONEHOT, 'numeric linear (5)': X_NUM_LIN, 'numeric quad (20)': X_NUM_QUAD, 'GP-RBF': X_NUM_LIN}
rng = np.random.default_rng(0)
print(f'{"n":>4s} {"family":20s} {"R2 log thp":>10s} {"R2 slow":>8s} {"pick thp":>8s} {"pick over b":>11s}')
for n in (12, 30, 60, 405):
    for name in fam:
        r2t, r2s, pick, over = [], [], [], []
        for m in S.models():
            for t in S.apps(m):
                T = S.table(m, t); eb = eff_budget(T, 2.0); idx = [i for i, c in enumerate(CONFIGS) if c in T]
                yt = np.log([T[CONFIGS[i]][0] for i in idx]); ys = np.array([T[CONFIGS[i]][1] for i in idx])
                best = max(T[c][0] for c in T if T[c][1] <= eb)
                X = feat[name][idx]
                for rep in range(5 if n < 405 else 1):
                    tr = rng.choice(len(idx), n, replace=False) if n < 405 else np.arange(len(idx))
                    te = np.setdiff1d(np.arange(len(idx)), tr) if n < 405 else tr
                    pt = fam[name](X[tr], yt[tr], X); ps = fam[name](X[tr], ys[tr], X)
                    r2t.append(1 - np.mean((pt[te] - yt[te]) ** 2) / np.var(yt[te])); r2s.append(1 - np.mean((ps[te] - ys[te]) ** 2) / np.var(ys[te]) if np.var(ys[te]) > 1e-3 else np.nan)
                    ok = ps <= eb; j = int(np.argmax(np.where(ok, pt, -np.inf))) if ok.any() else int(np.argmin(ps))
                    pick.append(np.exp(yt[j]) / best); over.append(ys[j] > eb + 0.1)
        print(f'{n:4d} {name:20s} {np.median(r2t):10.2f} {np.nanmedian(r2s):8.2f} {np.mean(pick):8.3f} {100*np.mean(over):10.0f}%')
