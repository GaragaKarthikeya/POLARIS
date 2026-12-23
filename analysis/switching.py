"""Application switching (Fig. 5): six applications take turns for three rounds in one simulation. Throughput is relative to a run
with the best fixed setting of each application on the same schedule; the launch that spans a switch is left out.

  python -m analysis.switching"""
import functools

import numpy as np

from polaris.settings import DEFAULT, STATIC_SHARED
from polaris.workloads import LLMS, PHONE, name
from .compare import SEEDS, TOLERANCE, geomean, interval
from .data import load

VISITS, STEPS = 18, 12
ROUND = [slice(0, 6), slice(6, 12), slice(12, 18)]
LATER = slice(6, 18)                                       # rounds 2 and 3
BEST_FOR_SINGLE = 'static:128:8:12:960:0'                  # the best shared setting for these six applications alone
CASES = [(llm, seed) for llm in LLMS for seed in SEEDS]


@functools.lru_cache(None)
def visits(llm, policy, seed):
    """For every visit: mean latency of a step, slowdown, and latency and slowdown of each complete step."""
    r = load('switching')[llm, '', policy, '2', seed]
    k, out = len(r.kernels), []
    for v in range(VISITS):
        chosen = (r.visit == v) & ~r.spans_switch
        kernel, weight, latency, alone, step = r.kernel[chosen], r.weight[chosen], r.latency[chosen], r.alone[chosen, 0], r.step[chosen]
        total = lambda x: sum(x[kernel == j].mean() * weight[kernel == j][0] for j in range(k))
        steps = []
        for n in np.unique(step):
            s = step == n
            if s.sum() == k:
                a, b = (weight[s] * latency[s]).sum(), (weight[s] * alone[s]).sum()
                steps.append((a, 100 * (1 - b / a)))
        out.append((total(latency), 100 * (1 - total(alone) / total(latency)), np.array(steps)))
    return out


def table(policy):
    """Arrays over (LLM and run, visit): throughput relative to the best fixed settings, slowdown, and both for the first steps."""
    speed, slowdown, first, first_slowdown = [], [], [], []
    for case in CASES:
        v, best = visits(case[0], policy, case[1]), visits(case[0], 'best', case[1])
        speed.append([b[0] / a[0] for a, b in zip(v, best)])
        slowdown.append([a[1] for a in v])
        first.append([[b[0] / a[2][n, 0] if n < len(a[2]) else np.nan for n in range(STEPS)] for a, b in zip(v, best)])
        first_slowdown.append([[a[2][n, 1] if n < len(a[2]) else np.nan for n in range(STEPS)] for a in v])
    return tuple(np.array(x) for x in (speed, slowdown, first, first_slowdown))


def per_workload(x):
    """(case, visit) -> (LLM, application): mean over the runs and over rounds 2 and 3."""
    m = np.array([x[[i for i, c in enumerate(CASES) if c[0] == llm]].mean(0) for llm in LLMS])
    return (m[:, ROUND[1]] + m[:, ROUND[2]]) / 2


def faster(other):
    """How much faster POLARIS is in rounds 2 and 3, in percent, with its 95% interval over the 18 workloads."""
    g = per_workload(np.log(table('polaris')[0] / table(other)[0])).ravel()
    return [100 * (np.exp(x) - 1) for x in (g.mean(), *interval(g))]


def first_step(policy):
    return 100 * np.exp(np.nanmean(np.log(table(policy)[2][:, LATER, :1])))


def summary():
    speed, slowdown, _, _ = table('polaris')
    e = per_workload(slowdown) - 2
    return dict(share=100 * geomean(speed[:, LATER]), slowdown=slowdown[:, LATER].mean(), over=int((e > TOLERANCE).sum()), excess=e.max(),
                steps=np.mean([len(v[2]) for c in CASES for v in visits(c[0], 'polaris', c[1])]))


if __name__ == '__main__':
    s = summary()
    print(f"rounds 2 and 3: POLARIS reaches {s['share']:.1f}% of the best fixed settings at {s['slowdown']:.1f}% slowdown, over budget on {s['over']} of 18 workloads (by at most {s['excess']:.2f} points); {s['steps']:.0f} steps per visit")
    print(f"first step after a switch: {first_step('polaris'):.1f}%, from an empty model {first_step('polaris-empty'):.1f}%")
    for title, other in (('Static-Shared', 'static:' + STATIC_SHARED), ('the best shared setting for single applications', BEST_FOR_SINGLE), ("COSM's default", 'static:' + DEFAULT)):
        print(f"POLARIS against {title}: {'%+.1f%% (%.1f to %.1f)' % tuple(faster(other))}")
    print('by application, rounds 2 and 3:', ', '.join(f"{name(a)} {100 * geomean(table('polaris')[0][:, [6 + i, 12 + i]]):.0f}%" for i, a in enumerate(PHONE)))
