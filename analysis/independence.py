"""Kernel independence (Sec. II): does the setting of a kernel change the latency or the slowdown of the next one?

The runs use a random setting for every launch, back to back in one simulation. For every run, least squares fits one offset per
kernel type and one weight per parameter value of the launch's own setting, and then adds the same weights for the setting of the
preceding launch. Its contribution is compared with that of settings shuffled among the launches of the run (200 times).

  python -m analysis.independence"""
import concurrent.futures

import numpy as np

from polaris.settings import ONE_HOT
from .data import load

SKIP = 7                                                        # launches
FREE = [j for j in range(17) if j not in (0, 5, 8, 11, 14)]     # one value per parameter is the reference


def one(key):
    """-> launches, total variation, unexplained after the own setting, explained by the previous one, and by shuffled ones"""
    r = load('random')[key]
    settings, kernels = ONE_HOT[r.setting][:, FREE], np.eye(len(r.kernels))[r.kernel][SKIP:]
    Y = np.c_[np.log(r.latency), 1 - r.alone / r.latency[:, None]][SKIP:]
    own, previous = np.c_[kernels, settings[SKIP:]], settings[SKIP - 1:-1]
    Q = np.linalg.qr(own)[0]
    rest = Y - Q @ (Q.T @ Y)

    def explained(P):
        q = np.linalg.qr(P - Q @ (Q.T @ P))[0]
        return ((q.T @ rest) ** 2).sum(0)

    total = ((Y - kernels @ np.linalg.lstsq(kernels, Y, rcond=None)[0]) ** 2).sum(0)
    rng = np.random.default_rng(1)
    return key, len(Y), total, (rest ** 2).sum(0), explained(previous), np.array([explained(previous[rng.permutation(len(previous))]) for _ in range(200)])


def study(select=lambda key: True):
    with concurrent.futures.ProcessPoolExecutor() as pool:
        runs = list(pool.map(one, [k for k in load('random') if select(k)], chunksize=3))
    return runs, summarize(runs)


def summarize(runs):
    """Shares of the variation in percent, over all runs together, for latency and slowdown."""
    out = dict(launches=sum(r[1] for r in runs))
    for name, column in (('latency', lambda v: v[..., 0]), ('slowdown', lambda v: v[..., 1:].sum(-1))):
        total = sum(column(r[2]) for r in runs)
        previous, shuffled = sum(column(r[4]) for r in runs) / total, sum(column(r[5]) for r in runs) / total
        out[name] = dict(own=100 * (1 - sum(column(r[3]) for r in runs) / total), previous=100 * previous, shuffled=100 * shuffled.mean(), p=(shuffled >= previous).mean())
    return out


if __name__ == '__main__':
    runs, everything = study()
    for title, chosen in [('all', runs)] + [(llm, [r for r in runs if r[0][0] == llm]) for llm in ('bloom', 'deepseek', 'qwen2')]:
        s = summarize(chosen)
        for y in ('latency', 'slowdown'):
            print(f"{title:9s}{s['launches']:6d} launches, {y:9s}: own setting explains {s[y]['own']:.1f}% of the variation, the previous one {s[y]['previous']:.2f}%, a shuffled one {s[y]['shuffled']:.2f}% (p = {s[y]['p']:.2f})")
