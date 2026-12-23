"""Table II: POLARIS, its ablations and other learners at a 2% budget, on all 63 workloads.

  python -m analysis.learners"""
import numpy as np

from polaris.workloads import PAIRED, SINGLE, WORKLOADS
from .compare import SEEDS, TOLERANCE, geomean, interval, oracle
from .data import load

METHODS = {'polaris': 'POLARIS', 'polaris-empty': '   no saved models', 'app-only': 'App-Only (one setting for all kernels)', 'fixed-penalty': 'Fixed penalty (mu = 5)',
           'hill-climbing': 'Hill climbing', 'sarsa-0': 'SARSA, gamma = 0', 'sarsa-0.5': 'SARSA, gamma = 0.5', 'sarsa-0.95': 'SARSA, gamma = 0.95', 'gp-joint': 'GP-BO, joint covariance',
           'gp-per-parameter': 'GP-BO, one covariance per parameter', 'quadratic': 'Linear + quadratic features', 'controller': 'Feedback controller, profiled',
           'controller-other-llms': '   profiled on the other two LLMs'}


def run(method, llm, apps, seed):
    if method == 'polaris-empty' and '+' not in apps:
        method = 'polaris'                  # one application: POLARIS always starts from an empty model
    return load('polaris' if method.startswith('polaris') else 'learners')[llm, apps, method, '2', seed]


def table(method, workloads=WORKLOADS, seeds=SEEDS):
    """Per workload, mean of the runs: tokens/s relative to Per-Workload Oracle and slowdown of the most affected application, in
    steps 31-60 and in the first ten steps."""
    rows = []
    for llm, apps in workloads:
        runs = [run(method, llm, apps, s) for s in seeds]
        late, early = np.mean([r.window(30, 60) for r in runs], 0), np.mean([r.window(0, 10) for r in runs], 0)
        best = oracle(llm, apps)[1]
        rows.append((late[0] / best, late[1:].max(), early[0] / best, early[1:].max()))
    return np.array(rows)


def summary(method, workloads=WORKLOADS, seeds=SEEDS):
    t = table(method, workloads, seeds)
    return dict(first10=100 * geomean(t[:, 2]), share=100 * geomean(t[:, 0]), slowdown=t[:, 1].mean(), over=int((t[:, 1] > 2 + TOLERANCE).sum()))


def first10_per_run(method):
    return [100 * geomean(table(method, seeds=(s,))[:, 2]) for s in SEEDS]


def faster(method, workloads=WORKLOADS):
    """How much faster POLARIS is than this method in steps 31-60, in percent, with its 95% interval."""
    g = np.log(table('polaris', workloads)[:, 0] / table(method, workloads)[:, 0])
    return [100 * (np.exp(x) - 1) for x in (g.mean(), *interval(g))]


def curve(method, workloads, steps=60):
    """Mean over workloads for every step: tokens/s relative to the oracle, slowdown of the application most affected over the run."""
    speed, slowdown = [], []
    for llm, apps in workloads:
        runs = [run(method, llm, apps, s) for s in SEEDS]
        best = oracle(llm, apps)[1]
        speed.append(np.mean([np.log(r.steps[:steps, 0] / best) for r in runs], 0))
        slowdown.append(np.mean([r.steps[:steps, 1 + int(np.argmax(r.window(-30)[1:]))] for r in runs], 0))
    return np.exp(np.mean(speed, 0)), np.mean(slowdown, 0)


def reaches_95(method, workloads):
    """First step at which the throughput is within 5% of the oracle and stays there on average over the next ten steps."""
    t = curve(method, workloads)[0]
    return next(i + 1 for i in range(len(t)) if t[i] >= .95 and t[i:i + 10].mean() >= .95)


def multipliers():
    """Largest multiplier of POLARIS at the end of a run, mean of the runs, per workload."""
    return [np.mean([max(run('polaris', l, a, s).multipliers) for s in SEEDS]) for l, a in WORKLOADS]


def controller_slowdowns():
    """Feedback controller next to two applications: mean over steps of the larger slowdown, and larger of the two means."""
    s = [run('controller', l, a, k).steps[30:60, 1:] for l, a in PAIRED for k in SEEDS]
    return np.mean([x.max(1).mean() for x in s]), np.mean([x.mean(0).max() for x in s])


if __name__ == '__main__':
    print(f"{'Method':42s}first 10   steps 31-60   mean slowdown   over budget")
    for method, title in METHODS.items():
        s = summary(method)
        print(f"{title:42s}{s['first10']:7.1f}{s['share']:13.1f}{s['slowdown']:15.2f}{s['over']:13d}")
    for method in ('controller', 'controller-other-llms'):
        for title, w in (('one application', SINGLE), ('pairs', PAIRED)):
            print(f"POLARIS against {method}, {title}: {'%+.1f%% (%.1f to %.1f)' % tuple(faster(method, w))}")
    print('first ten steps, per run: App-Only %s, POLARIS without saved models %s' % tuple(' '.join(f'{x:.1f}' for x in first10_per_run(m)) for m in ('app-only', 'polaris-empty')))
    print('POLARIS within 5%% of the oracle from step %d next to one application; its multipliers end between %.0f and %.0f' % (reaches_95('polaris', SINGLE), min(multipliers()), max(multipliers())))
