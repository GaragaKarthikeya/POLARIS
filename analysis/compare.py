"""POLARIS against fixed settings: the best one of every workload and the best one for all workloads.

  python -m analysis.compare            the results of Sec. IV for every budget
  python -m analysis.compare settings   writes experiments/best_settings.json (used by the switching experiment)

Definitions. The slowdown of an application is averaged over its runs. The excess of a workload is the largest slowdown minus
that application's own budget, and a workload is over budget if it exceeds it by more than 0.1 points.
Per-Workload Oracle: the fastest simulated setting that is not over budget. Static-Shared: the fastest setting simulated on all
workloads whose largest excess is no higher than that of POLARIS."""
import functools
import json
import sys

import numpy as np

from polaris.settings import DEFAULT, ONE_HOT, SETTINGS
from polaris.workloads import PAIRED, SINGLE, WORKLOADS
from .data import load

SEEDS = (1, 2, 3)
TOLERANCE = .1
FIRST_STEP = 3          # fixed settings: the first three steps, in which the cache is still filling, are left out


def geomean(x):
    return float(np.exp(np.mean(np.log(x))))


def interval(x, statistic=np.mean, draws=4000):
    """95% bootstrap interval over the workloads."""
    rng = np.random.default_rng(0)
    b = [statistic(rng.choice(x, len(x))) for _ in range(draws)]
    return np.quantile(b, .025), np.quantile(b, .975)


@functools.lru_cache(None)
def fixed(llm, apps):
    """Simulated fixed settings of a workload: setting -> tokens/s and slowdown of every application, mean of the runs made."""
    out = {}
    for (l, a, policy, _, _), run in load('fixed').items():
        if (l, a) == (llm, apps):
            out.setdefault(policy.split(':', 1)[1], []).append(run.window(FIRST_STEP))
    return {setting: np.mean(w, 0) for setting, w in out.items()}


def excess(window, budget):
    return float((window[1:] - np.array([float(b) for b in budget.split('-')])).max())


def oracle(llm, apps, budget='2'):
    """Per-Workload Oracle -> (setting, tokens/s)"""
    f = fixed(llm, apps)
    within = {s: w for s, w in f.items() if excess(w, budget) <= TOLERANCE}
    best = max(within, key=lambda s: within[s][0]) if within else min(f, key=lambda s: excess(f[s], budget))
    return best, f[best][0]


@functools.lru_cache(None)
def polaris(llm, apps, budget='2', seeds=SEEDS):
    """Tokens/s and slowdowns of POLARIS over its last 30 steps, mean of the runs."""
    return np.mean([load('polaris')[llm, apps, 'polaris', budget, s].window(-30) for s in seeds], 0)


def compare(budgets=('2',), workloads=WORKLOADS, seeds=SEEDS):
    """POLARIS, Per-Workload Oracle and three kinds of shared setting, over all given budgets together."""
    cases = [(l, a, b) for b in budgets for l, a in workloads if '-' not in b or '+' in a]
    runs = [polaris(*c, seeds) for c in cases]
    speed, over = np.array([r[0] for r in runs]), np.array([excess(r, c[2]) for r, c in zip(runs, cases)])
    best = np.array([oracle(*c)[1] for c in cases])
    out = dict(n=len(cases), cases=cases, speed=speed, oracle=best, share=100 * geomean(speed / best), slowdown=np.mean([r[1:].max() for r in runs]),
               over=int((over > TOLERANCE).sum()), excess=over.max(), shared={})
    common = [s for s in SETTINGS if all(s in fixed(l, a) for l, a, _ in cases)]
    tokens = {s: np.array([fixed(l, a)[s][0] for l, a, _ in cases]) for s in common}
    excesses = {s: np.array([excess(fixed(l, a)[s], b) for l, a, b in cases]) for s in common}
    rules = {'never over budget': lambda e: e.max() <= TOLERANCE, 'worst case no higher than POLARIS': lambda e: e.max() <= over.max(),
             'over budget no more often than POLARIS': lambda e: (e > TOLERANCE).sum() <= out['over']}
    for rule, admits in rules.items():
        allowed = [s for s in common if admits(excesses[s])]
        if not allowed:
            out['shared'][rule] = None
            continue
        s = max(allowed, key=lambda s: geomean(tokens[s]))
        g = np.log(speed / tokens[s])
        low, high = interval(g)
        out['shared'][rule] = dict(setting=s, gain=100 * (np.exp(g.mean()) - 1), low=100 * (np.exp(low) - 1), high=100 * (np.exp(high) - 1), share=100 * geomean(tokens[s] / best),
                                   over=int((excesses[s] > TOLERANCE).sum()), excess=excesses[s].max(), slowdown=np.mean([fixed(l, a)[s][1:].max() for l, a, _ in cases]))
    return out


SHARED = 'worst case no higher than POLARIS'       # the rule behind Static-Shared


@functools.lru_cache(None)
def additive_model(llm, apps):
    """Least-squares fit to the random run and the fixed settings simulated so far: one weight per parameter value and one offset per
    kernel type, for the log latency and the slowdown of every application. Returns (kernel types, weights)."""
    runs = [(load('random')[llm, apps, 'random', '2', 1], 1)] + [(r, 3) for (l, a, *_), r in load('fixed').items() if (l, a) == (llm, apps)]
    kernels = sorted(runs[0][0].kernels)
    k = len(kernels)
    X, Y = [], []
    for r, first in runs:
        used = slice(first * k, None)                                                # without the first steps
        kernel = np.array([kernels.index(x) for x in r.kernels])[r.kernel[used]]
        X.append(np.c_[ONE_HOT[r.setting[used]], np.eye(k)[kernel]])
        Y.append(np.c_[np.log(r.latency[used]), 1 - r.alone[used] / r.latency[used, None]])
    X, Y = np.concatenate(X), np.concatenate(Y)
    return kernels, np.linalg.solve(np.diag([1.] * 17 + [1e-6] * k) + X.T @ X, X.T @ Y)


def predict(llm, apps):
    """Tokens/s and slowdowns of all 405 settings according to the additive model. It chose which settings to simulate."""
    kernels, W = additive_model(llm, apps)
    r = load('random')[llm, apps, 'random', '2', 1]
    weight = dict(zip(r.kernels, r.weight))
    latency = np.array([weight[name] * np.exp(ONE_HOT @ W[:17, 0] + W[17 + j, 0]) for j, name in enumerate(kernels)])
    lost = sum(latency[j][:, None] * (ONE_HOT @ W[:17, 1:] + W[17 + j, 1:]) for j in range(len(kernels)))
    return 1000 / latency.sum(0), 100 * lost / latency.sum(0)[:, None]


def controller_list(llm, apps, other_llms=False):
    """Settings for the feedback controller, gentlest first, ordered on workloads without these applications: settings are taken by
    rising slowdown as long as each is at least 0.5% faster than the one before. The lists of the paper are in
    experiments/controller_lists.json. They were made when fewer fixed settings had been simulated, so they differ a little from what
    this returns now."""
    p = [predict(l, a) for l, a in WORKLOADS if (l != llm) == other_llms and not set(a.split('+')) & set(apps.split('+'))]
    speed, slowdown = np.mean([np.log(t) for t, _ in p], 0), np.mean([s.max(1) for _, s in p], 0)
    chosen, top = [], -np.inf
    for i in np.argsort(slowdown):
        if speed[i] > top + .005:
            chosen.append(SETTINGS[i])
            top = speed[i]
    return chosen


def report(title, r):
    print(f"\n{title}: {r['n']} workloads\n   POLARIS: {r['share']:.1f}% of Per-Workload Oracle at {r['slowdown']:.2f}% slowdown, over budget on {r['over']} (by at most {r['excess']:.2f} points)")
    for rule, s in r['shared'].items():
        print(f'   shared setting, {rule}: ' + ('none' if s is None else f"{s['setting']}, {s['share']:.1f}% of the oracle, over budget on {s['over']} (at most {s['excess']:.2f}); POLARIS is {s['gain']:.1f}% faster ({s['low']:.1f} to {s['high']:.1f})"))


if __name__ == '__main__':
    if sys.argv[1:] == ['settings']:
        from experiments.switching import BEST
        BEST.write_text(json.dumps({f'{l}_{a}': oracle(l, a)[0] for l, a in SINGLE}, indent=1) + '\n')
        sys.exit()
    d = np.array([excess(fixed(l, a)[DEFAULT], '2') for l, a in WORKLOADS])
    print(f"COSM's default exceeds a 2% budget on {(d > TOLERANCE).sum()} of {len(d)} workloads, by up to {d.max():.1f} points")
    for title, b in (('budget 1%', ['1']), ('budget 2%', ['2']), ('budget 3%', ['3']), ('budget 5%', ['5']), ('budgets 2% and 5% in a pair', ['2-5', '5-2'])):
        report(title, compare(b))
    report('budget 2%, one application', compare(workloads=SINGLE))
    report('budget 2%, pairs', compare(workloads=PAIRED))
