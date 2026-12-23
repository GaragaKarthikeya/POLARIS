"""Effect of COSM's parameters (Table I and Sec. II), from the launches with random settings on the 63 workloads. For every workload,
least squares fits one offset per kernel type and one weight per parameter value.

  python -m analysis.parameters"""
import numpy as np

from polaris.settings import LEVELS, NAMES, SETTINGS
from polaris.workloads import WORKLOADS
from .data import load

VALUES = np.array([[int(x) for x in s.split(':')] for s in SETTINGS])
SKIP = 7
BUS, IO = NAMES.index('bus_th'), NAMES.index('io_int')


def outcomes(llm, apps):
    r = load('random')[llm, apps, 'random', '2', 1]
    return np.eye(len(r.kernels))[r.kernel][SKIP:], VALUES[r.setting][SKIP:], np.c_[np.log(r.latency), 100 * (1 - r.alone / r.latency[:, None]).mean(1)][SKIP:]


def main_effects():
    """[workload][parameter] -> change of log latency and slowdown of each value against the lowest one"""
    out = []
    for w in WORKLOADS:
        kernels, values, Y = outcomes(*w)
        X = np.hstack([kernels] + [(values[:, [j]] == np.array(levels[1:])).astype(float) for j, levels in enumerate(LEVELS)])
        weights = np.linalg.lstsq(X, Y, rcond=None)[0][kernels.shape[1]:]
        effects, i = [], 0
        for levels in LEVELS:
            effects.append(np.vstack([[0, 0], weights[i:i + len(levels) - 1]]))
            i += len(levels) - 1
        out.append(effects)
    return out


def raising(effects, j, first=0, last=-1):
    """Throughput in percent and slowdown in points when parameter j goes from one value to another, mean over workloads."""
    d = np.array([e[j][last] - e[j][first] for e in effects])
    return 100 * (np.exp(-d[:, 0].mean()) - 1), d[:, 1].mean()


def bus_by_io():
    """Slowdown that bus_th = 2 adds against 12, for every value of io_int."""
    out = []
    for w in WORKLOADS:
        kernels, values, Y = outcomes(*w)
        X = [kernels] + [(values[:, [j]] == np.array(LEVELS[j][1:])).astype(float) for j in range(5) if j not in (BUS, IO)]
        X.append((values[:, [IO]] == np.array(LEVELS[IO][1:])).astype(float))
        X.append(np.array([[v[IO] == io and v[BUS] == b for io in LEVELS[IO] for b in LEVELS[BUS][:2]] for v in values], float))
        out.append(np.linalg.lstsq(np.hstack(X), Y, rcond=None)[0][-2 * len(LEVELS[IO]):, 1].reshape(len(LEVELS[IO]), 2)[:, 0])
    return dict(zip(LEVELS[IO], np.mean(out, 0)))


if __name__ == '__main__':
    e = main_effects()
    print('from the lowest to the highest value:')
    for j, name in enumerate(NAMES):
        print(f'   {name:8s}{LEVELS[j][0]:4d} -> {LEVELS[j][-1]:4d}: throughput {raising(e, j)[0]:+4.0f}%, slowdown {raising(e, j)[1]:+.1f} points')
    print('bus_th 12 -> 2: throughput %+.0f%%, slowdown %+.1f points' % raising(e, BUS, 2, 0))
    print('   by io_int:', ', '.join(f'{io}: {s:+.1f}' for io, s in bus_by_io().items()))
